#!/usr/bin/env python3
"""Unsloth LLM Tester — drives Unsloth. Loads no model of its own.

Finds the largest filled context whose decode speed stays at or above
90% of the filled-8k baseline. Each step is saved, including the first
step under the threshold and any out-of-memory failure.
"""

from __future__ import annotations

import json
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "1.0.0"
HOST = "127.0.0.1"
PORT = 8792
APP = "Unsloth LLM Tester"

STEPS = [8192, 16384, 32768, 65536, 131072, 262144, 524288]
STEP_LABEL = {
    8192: "8k",
    16384: "16k",
    32768: "32k",
    65536: "65k",
    131072: "128k",
    262144: "256k",
    524288: "512k",
}
KV_CHOICES = {"", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f32"}
QUANT_PREFIXES = ("Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "IQ", "F16", "F32", "BF16", "MXFP")
UNIT = "alpha bravo charlie delta echo foxtrot golf hotel india juliet. "

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()
JOB = {
    "status": "idle",
    "phase": "",
    "message": "",
    "run": None,
    "log": [],
    "stop": False,
    "conn": None,
}


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log_path() -> Path:
    return ROOT / "Unsloth-LLM-Tester.log"


def config_path() -> Path:
    return ROOT / "config.json"


def results_path() -> Path:
    return ROOT / "results.json"


def state_path() -> Path:
    return ROOT / "state.json"


def log(msg: str) -> None:
    line = f"{now_iso()}  {msg}"
    try:
        with log_path().open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass
    print(line, flush=True)
    with LOCK:
        JOB["log"].append(line)
        del JOB["log"][:-120]


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def default_config() -> dict:
    return {
        "unsloth_url": "http://127.0.0.1:8888",
        "api_key": "",
        "language": "de",
    }


def load_config() -> dict:
    cfg = default_config()
    cfg.update(read_json(config_path(), {}))
    return cfg


def save_config(cfg: dict) -> None:
    write_json(config_path(), cfg)


def load_results() -> dict:
    data = read_json(results_path(), {"runs": []})
    if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
        return {"runs": []}
    return data


def save_results(data: dict) -> None:
    write_json(results_path(), data)


def upsert_run(run: dict) -> None:
    data = load_results()
    runs = [r for r in data["runs"] if r.get("id") != run.get("id")]
    runs.append(run)
    runs.sort(key=lambda r: r.get("started") or "", reverse=True)
    save_results({"runs": runs})


def save_state() -> None:
    with LOCK:
        snap = {
            "status": JOB["status"],
            "phase": JOB["phase"],
            "message": JOB["message"],
            "run_id": (JOB["run"] or {}).get("id"),
            "saved": now_iso(),
        }
    try:
        write_json(state_path(), snap)
    except OSError as exc:
        log(f"state save failed: {exc}")


def recover_interrupted() -> None:
    state = read_json(state_path(), {})
    if state.get("status") != "running":
        return
    run_id = state.get("run_id")
    data = load_results()
    changed = False
    for run in data["runs"]:
        if run.get("id") == run_id and run.get("status") == "running":
            run["status"] = "interrupted"
            run["finished"] = now_iso()
            run["note"] = run.get("note") or "interrupted"
            changed = True
    if changed:
        save_results(data)
        log(f"recovered interrupted run {run_id}")
    try:
        write_json(state_path(), {"status": "idle", "saved": now_iso()})
    except OSError:
        pass


def median(values: list[float]) -> float | None:
    ys = sorted(v for v in values if v is not None)
    if not ys:
        return None
    mid = len(ys) // 2
    if len(ys) % 2:
        return float(ys[mid])
    return float(ys[mid - 1] + ys[mid]) / 2.0


def looks_quant(variant: str) -> bool:
    head = variant.strip().upper()
    return any(head.startswith(prefix) for prefix in QUANT_PREFIXES)


def split_model(model: str) -> tuple[str, str | None]:
    text = (model or "").strip()
    if len(text) >= 2 and text[1] == ":":
        return text, None
    if ":" not in text:
        return text, None
    repo, variant = text.rsplit(":", 1)
    if "/" in repo and looks_quant(variant):
        return repo, variant
    return text, None


def same_model(a: str, b: str) -> bool:
    left = (a or "").strip().lower()
    right = (b or "").strip().lower()
    if not left or not right:
        return False
    if left == right:
        return True
    lr, _ = split_model(left)
    rr, _ = split_model(right)
    return lr == rr or lr == right or rr == left


def clean_url(url: str) -> str:
    text = (url or "").strip().rstrip("/")
    parts = urllib.parse.urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("bad url")
    return text


def fmt_ctx(n: int) -> str:
    return STEP_LABEL.get(n, str(n))


def compute_knee(steps: list[dict], threshold: float) -> tuple[int | None, float | None]:
    measured = [
        step
        for step in steps
        if step.get("decode_tps") is not None and step.get("status") in ("ok", "below", "measured")
    ]
    measured.sort(key=lambda step: step["context"])
    if not measured:
        return None, None
    base = float(measured[0]["decode_tps"])
    knee = None
    for step in measured:
        pct = (100.0 * float(step["decode_tps"]) / base) if base else 0.0
        step["pct_of_baseline"] = round(pct, 1)
        if base > 0 and float(step["decode_tps"]) >= threshold * base:
            step["status"] = "ok"
            knee = int(step["context"])
        else:
            step["status"] = "below"
            break
    return knee, base


def is_oom(text: str) -> bool:
    low = (text or "").lower()
    keys = (
        "out of memory",
        "oom",
        "failed to allocate",
        "not enough memory",
        "insufficient memory",
        "cuda error",
        "hip out of memory",
        "cannot allocate",
    )
    return any(key in low for key in keys)


def is_context_overflow(text: str) -> bool:
    low = (text or "").lower()
    return "context" in low or "n_ctx" in low or "exceeds the available context" in low


def is_auth_failure(code: int, text: str) -> bool:
    low = (text or "").lower()
    return code in (401, 403) or "inference only" in low or "inference-only" in low


class Cancelled(Exception):
    pass


class UnslothError(Exception):
    def __init__(self, code: str, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail[:800]


class Unsloth:
    def __init__(self, base_url: str, api_key: str):
        self.base_url = clean_url(base_url)
        self.api_key = api_key or ""

    def _request(self, method: str, path: str, body: dict | None, timeout: float, stream: bool = False):
        parts = urllib.parse.urlsplit(self.base_url)
        if parts.scheme == "https":
            import http.client

            conn = http.client.HTTPSConnection(parts.hostname, parts.port or 443, timeout=timeout)
        else:
            import http.client

            conn = http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)
        prefix = parts.path or ""
        target = prefix + path
        headers = {
            "Accept": "application/json",
            "User-Agent": f"unsloth-llm-tester/{VERSION}",
        }
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        try:
            conn.request(method, target, body=data, headers=headers)
            resp = conn.getresponse()
        except TimeoutError as exc:
            conn.close()
            raise UnslothError("timeout", str(exc)) from exc
        except OSError as exc:
            conn.close()
            raise UnslothError("unreachable", str(exc)) from exc
        if stream:
            return conn, resp
        try:
            raw = resp.read()
        finally:
            conn.close()
        text = raw.decode("utf-8", errors="replace")
        parsed = None
        if text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
        return resp.status, parsed, text

    def get_json(self, path: str, timeout: float = 20):
        return self._request("GET", path, None, timeout, stream=False)

    def post_json(self, path: str, body: dict, timeout: float = 60):
        return self._request("POST", path, body, timeout, stream=False)

    def models(self) -> list[dict]:
        code, data, text = self.get_json("/v1/models", timeout=20)
        if code >= 400:
            if is_auth_failure(code, text):
                raise UnslothError("auth", text[:400])
            raise UnslothError("models", text[:400] or f"HTTP {code}")
        rows = []
        for item in (data or {}).get("data") or []:
            if isinstance(item, dict) and item.get("id"):
                rows.append(
                    {
                        "id": item.get("id"),
                        "loaded": bool(item.get("loaded")),
                        "owned_by": item.get("owned_by") or "",
                    }
                )
        return rows

    def props_n_ctx(self) -> int | None:
        for path in ("/v1/props", "/props"):
            try:
                code, data, _text = self.get_json(path, timeout=10)
            except UnslothError:
                continue
            if code >= 400 or not isinstance(data, dict):
                continue
            gen = data.get("default_generation_settings") or {}
            for key in ("n_ctx", "n_ctx_train"):
                value = gen.get(key) or data.get(key)
                if isinstance(value, int) and value > 0:
                    return value
        return None

    def tokenize(self, text: str) -> int | None:
        for path in ("/tokenize", "/v1/tokenize", "/v1/chat/count_tokens"):
            try:
                code, data, _text = self.post_json(path, {"content": text, "text": text}, timeout=120)
            except UnslothError:
                return None
            if code >= 400 or not isinstance(data, dict):
                continue
            tokens = data.get("tokens")
            if isinstance(tokens, list):
                return len(tokens)
            for key in ("count", "n_tokens", "token_count"):
                if isinstance(data.get(key), int):
                    return int(data[key])
        return None

    def load(self, model: str, context: int, cache_type_kv: str) -> None:
        repo, variant = split_model(model)
        body = {
            "model_path": repo,
            "max_seq_length": int(context),
            "force_reload": True,
            "load_in_4bit": True,
        }
        if variant:
            body["gguf_variant"] = variant
        if cache_type_kv in KV_CHOICES and cache_type_kv:
            body["cache_type_kv"] = cache_type_kv
        code, data, text = self.post_json("/api/inference/load", body, timeout=1200)
        detail = text[:800]
        if isinstance(data, dict) and data.get("error"):
            detail = str(data.get("error"))
        if code >= 400 or (isinstance(data, dict) and data.get("error")):
            if is_auth_failure(code, detail):
                raise UnslothError("inference_only", detail)
            if is_oom(detail):
                raise UnslothError("oom", detail)
            raise UnslothError("load", detail or f"HTTP {code}")

    def complete(self, model: str, prompt: str, max_tokens: int, timeout: float) -> dict:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        try:
            return self._complete_stream(body, timeout)
        except UnslothError as exc:
            if exc.code == "cancelled":
                raise
            body.pop("stream_options", None)
            return self._complete_stream(body, timeout)

    def _complete_stream(self, body: dict, timeout: float) -> dict:
        if stop_requested():
            raise Cancelled()
        conn, resp = self._request("POST", "/v1/chat/completions", body, timeout, stream=True)
        with LOCK:
            JOB["conn"] = conn
        t0 = time.perf_counter()
        t_first = None
        usage = {}
        timings = {}
        parts: list[str] = []
        buf = b""
        try:
            if resp.status >= 400:
                raw = resp.read().decode("utf-8", errors="replace")
                if is_context_overflow(raw):
                    raise UnslothError("overflow", raw[:400])
                if is_oom(raw):
                    raise UnslothError("oom", raw[:400])
                if is_auth_failure(resp.status, raw):
                    raise UnslothError("auth", raw[:400])
                raise UnslothError("chat", raw[:400] or f"HTTP {resp.status}")
            while True:
                if stop_requested():
                    raise Cancelled()
                chunk = resp.read(8192)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self._take_line(line, parts, usage, timings)
                    if t_first is None and parts:
                        t_first = time.perf_counter()
            if buf.strip():
                self._take_line(buf, parts, usage, timings)
                if t_first is None and parts:
                    t_first = time.perf_counter()
        except Cancelled:
            raise
        except UnslothError:
            raise
        except OSError as exc:
            if stop_requested():
                raise Cancelled() from exc
            raise UnslothError("unreachable", str(exc)) from exc
        finally:
            try:
                conn.close()
            except OSError:
                pass
            with LOCK:
                if JOB.get("conn") is conn:
                    JOB["conn"] = None
        t_end = time.perf_counter()
        prompt_tokens = _as_int(usage.get("prompt_tokens"))
        completion_tokens = _as_int(usage.get("completion_tokens"))
        decode = _as_float(timings.get("predicted_per_second"))
        prefill = _as_float(timings.get("prompt_per_second"))
        if t_first is None:
            t_first = t_end
        gen_s = max(t_end - t_first, 1e-6)
        pre_s = max(t_first - t0, 1e-6)
        if decode is None and completion_tokens:
            decode = completion_tokens / gen_s
        if prefill is None and prompt_tokens:
            prefill = prompt_tokens / pre_s
        ttft_ms = (t_first - t0) * 1000.0
        if not decode or decode <= 0:
            raise UnslothError("no_tokens", "completion returned no decode speed")
        return {
            "decode_tps": float(decode),
            "prefill_tps": float(prefill) if prefill else None,
            "ttft_ms": ttft_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }

    @staticmethod
    def _take_line(line: bytes, parts: list[str], usage: dict, timings: dict) -> None:
        text = line.strip()
        if not text.startswith(b"data:"):
            if text.startswith(b"{") and b"choices" in text:
                try:
                    ev = json.loads(text.decode("utf-8", errors="replace"))
                except json.JSONDecodeError:
                    return
            else:
                return
        else:
            data = text[5:].strip()
            if not data or data == b"[DONE]":
                return
            try:
                ev = json.loads(data.decode("utf-8", errors="replace"))
            except json.JSONDecodeError:
                return
        if not isinstance(ev, dict):
            return
        if isinstance(ev.get("timings"), dict):
            timings.update(ev["timings"])
        if isinstance(ev.get("usage"), dict):
            usage.update(ev["usage"])
        choices = ev.get("choices") or []
        if not choices:
            return
        choice = choices[0] or {}
        delta = choice.get("delta") or {}
        content = delta.get("content")
        if content is None and isinstance(choice.get("message"), dict):
            content = choice["message"].get("content")
        if content:
            parts.append(str(content))


def _as_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _as_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def stop_requested() -> bool:
    with LOCK:
        return bool(JOB["stop"])


def set_job(**fields) -> None:
    with LOCK:
        JOB.update(fields)
    save_state()


def request_stop() -> None:
    with LOCK:
        JOB["stop"] = True
        JOB["status"] = "stopping"
        conn = JOB.get("conn")
    if conn is not None:
        try:
            conn.close()
        except OSError:
            pass
    save_state()


def checked_steps(raw) -> list[int]:
    wanted = []
    for item in raw or []:
        try:
            value = int(item)
        except (TypeError, ValueError):
            continue
        if value in STEPS and value not in wanted:
            wanted.append(value)
    if not wanted:
        raise UnslothError("bad_request", "no context steps")
    if 8192 not in wanted:
        wanted.append(8192)
    wanted.sort()
    return wanted


def build_prompt(target_tokens: int, tokens_per_char: float) -> str:
    rate = tokens_per_char if tokens_per_char > 0 else 0.25
    chars = max(len(UNIT), int(target_tokens / rate))
    reps = chars // len(UNIT) + 1
    return (UNIT * reps)[:chars]


def calibrate(client: Unsloth) -> float:
    sample = UNIT * 80
    count = client.tokenize(sample)
    if not count or count <= 0:
        return 0.25
    return count / len(sample)


def wait_until_loaded(client: Unsloth, model: str, timeout: float = 1200) -> str:
    deadline = time.time() + timeout
    last = ""
    while time.time() < deadline:
        if stop_requested():
            raise Cancelled()
        try:
            rows = client.models()
        except UnslothError as exc:
            last = exc.detail
            time.sleep(2)
            continue
        for row in rows:
            if row.get("loaded") and same_model(row["id"], model):
                return row["id"]
        time.sleep(2)
    raise UnslothError("load", last or "model did not become ready")


def measure_filled(client: Unsloth, model_id: str, prompt: str, max_tokens: int) -> dict:
    try:
        return client.complete(model_id, prompt, max_tokens, timeout=3600)
    except UnslothError as exc:
        if exc.code != "overflow":
            raise
        shorter = prompt[: max(len(UNIT), int(len(prompt) * 0.7))]
        log("prompt overflowed context, retrying at 70% length")
        return client.complete(model_id, shorter, max_tokens, timeout=3600)


def run_job(settings: dict) -> None:
    cfg = load_config()
    model = (settings.get("model") or "").strip()
    if not model:
        raise UnslothError("bad_request", "model missing")
    threshold = float(settings.get("threshold") or 0.9)
    threshold = min(0.99, max(0.5, threshold))
    max_tokens = int(settings.get("max_tokens") or 128)
    max_tokens = min(512, max(16, max_tokens))
    repeats = int(settings.get("repeats") or 2)
    repeats = min(5, max(1, repeats))
    steps = checked_steps(settings.get("steps"))
    load_contexts = bool(settings.get("load_contexts"))
    cache_type_kv = settings.get("cache_type_kv") or ""
    if cache_type_kv not in KV_CHOICES:
        cache_type_kv = ""
    run = {
        "id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "model": model,
        "loaded_id": "",
        "started": now_iso(),
        "finished": "",
        "threshold": threshold,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "load_contexts": load_contexts,
        "cache_type_kv": cache_type_kv,
        "max_fit": None,
        "baseline_decode_tps": None,
        "knee_context": None,
        "status": "running",
        "note": "",
        "steps": [],
    }
    set_job(status="running", phase="connect", message=model, run=run, stop=False)
    upsert_run(run)
    client = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "")
    log(f"start {model} steps={','.join(fmt_ctx(s) for s in steps)} load={load_contexts}")
    try:
        client.models()
    except UnslothError as exc:
        fail_run(run, exc.code, exc.detail)
        return
    rate = calibrate(client)
    loaded_id = model
    max_fit = None
    if load_contexts:
        max_fit, loaded_id = probe_loads(client, run, model, steps, cache_type_kv)
        if max_fit is None:
            return
        run["max_fit"] = max_fit
        run["loaded_id"] = loaded_id
        fill_steps = [step for step in steps if step <= max_fit]
    else:
        n_ctx = client.props_n_ctx()
        run["max_fit"] = n_ctx
        fill_steps = [step for step in steps if n_ctx is None or step <= n_ctx]
        if n_ctx is not None:
            log(f"loaded context {fmt_ctx(n_ctx) if n_ctx in STEP_LABEL else n_ctx}")
            for step in steps:
                if step > n_ctx:
                    run["steps"].append(
                        {"context": step, "status": "skipped", "error": "above loaded context"}
                    )
        try:
            rows = client.models()
            for row in rows:
                if row.get("loaded") and same_model(row["id"], model):
                    loaded_id = row["id"]
                    break
        except UnslothError:
            pass
        run["loaded_id"] = loaded_id
    if not fill_steps:
        fail_run(run, "no_fit", "no context step fits")
        return
    set_job(phase="warmup", message="warmup", run=run)
    try:
        client.complete(loaded_id, "Say hi.", 16, timeout=300)
    except Cancelled:
        finish_cancelled(run)
        return
    except UnslothError as exc:
        log(f"warmup failed: {exc.code} {exc.detail[:180]}")
    for index, context in enumerate(fill_steps, start=1):
        if stop_requested():
            finish_cancelled(run)
            return
        set_job(
            phase="measure",
            message=f"{fmt_ctx(context)} {index}/{len(fill_steps)}",
            run=run,
        )
        target = max(64, context - max_tokens - 256)
        prompt = build_prompt(target, rate)
        samples = []
        prefill_samples = []
        last = None
        try:
            for _ in range(repeats):
                if stop_requested():
                    raise Cancelled()
                last = measure_filled(client, loaded_id, prompt, max_tokens)
                samples.append(last["decode_tps"])
                if last.get("prefill_tps"):
                    prefill_samples.append(last["prefill_tps"])
        except Cancelled:
            finish_cancelled(run)
            return
        except UnslothError as exc:
            status = "oom" if exc.code == "oom" else "error"
            run["steps"].append(
                {"context": context, "status": status, "error": exc.detail[:400]}
            )
            run["status"] = status
            run["note"] = exc.detail[:400]
            log(f"step {fmt_ctx(context)} {status}: {exc.detail[:180]}")
            break
        decode = median(samples)
        step = {
            "context": context,
            "status": "measured",
            "prompt_tokens": (last or {}).get("prompt_tokens"),
            "decode_tps": round(decode, 3) if decode is not None else None,
            "prefill_tps": round(median(prefill_samples) or 0, 3) if prefill_samples else None,
            "ttft_ms": round((last or {}).get("ttft_ms") or 0, 1),
            "samples": [round(v, 3) for v in samples],
            "error": "",
        }
        run["steps"].append(step)
        knee, base = compute_knee(run["steps"], threshold)
        run["knee_context"] = knee
        run["baseline_decode_tps"] = round(base, 3) if base is not None else None
        pct = step.get("pct_of_baseline")
        log(
            f"step {fmt_ctx(context)} decode {step['decode_tps']} t/s"
            + (f" ({pct}% of baseline)" if pct is not None else "")
        )
        upsert_run(run)
        save_state()
        if step.get("status") == "below":
            run["note"] = f"below {threshold:.0%} at {fmt_ctx(context)}"
            log(f"stop: {run['note']}")
            break
    else:
        run["note"] = "all checked steps held the threshold"
    if run["status"] == "running":
        run["status"] = "done"
    run["finished"] = now_iso()
    upsert_run(run)
    set_job(status=run["status"], phase="done", message=run.get("note") or "", run=run, stop=False)
    log(f"finish {run['status']} knee={fmt_ctx(run['knee_context']) if run.get('knee_context') else '-'}")


def probe_loads(client: Unsloth, run: dict, model: str, steps: list[int], cache_type_kv: str):
    max_fit = None
    loaded_id = model
    failed_higher = False
    for context in steps:
        if stop_requested():
            finish_cancelled(run)
            return None, loaded_id
        set_job(phase="load", message=f"load {fmt_ctx(context)}", run=run)
        log(f"load {fmt_ctx(context)}")
        try:
            client.load(model, context, cache_type_kv)
            loaded_id = wait_until_loaded(client, model)
            max_fit = context
            run["max_fit"] = max_fit
            run["loaded_id"] = loaded_id
            upsert_run(run)
        except Cancelled:
            finish_cancelled(run)
            return None, loaded_id
        except UnslothError as exc:
            status = "oom" if exc.code in ("oom",) or is_oom(exc.detail) else "error"
            if exc.code == "inference_only":
                status = "error"
            run["steps"].append({"context": context, "status": status, "error": exc.detail[:400]})
            run["note"] = exc.detail[:400]
            log(f"load {fmt_ctx(context)} {status}: {exc.detail[:180]}")
            upsert_run(run)
            if exc.code == "inference_only":
                fail_run(run, "inference_only", exc.detail)
                return None, loaded_id
            failed_higher = True
            break
    if max_fit is None:
        fail_run(run, "oom", run.get("note") or "no context loaded")
        return None, loaded_id
    if failed_higher:
        log(f"reload largest fit {fmt_ctx(max_fit)}")
        set_job(phase="load", message=f"reload {fmt_ctx(max_fit)}", run=run)
        try:
            client.load(model, max_fit, cache_type_kv)
            loaded_id = wait_until_loaded(client, model)
            run["loaded_id"] = loaded_id
        except Cancelled:
            finish_cancelled(run)
            return None, loaded_id
        except UnslothError as exc:
            fail_run(run, exc.code, exc.detail)
            return None, loaded_id
    return max_fit, loaded_id


def fail_run(run: dict, status: str, detail: str) -> None:
    run["status"] = "error" if status not in ("oom",) else "oom"
    if status == "oom":
        run["status"] = "oom"
    run["note"] = detail[:400]
    run["finished"] = now_iso()
    upsert_run(run)
    set_job(status=run["status"], phase="done", message=run["note"], run=run, stop=False)
    log(f"finish {run['status']}: {run['note'][:180]}")


def finish_cancelled(run: dict) -> None:
    run["status"] = "cancelled"
    run["finished"] = now_iso()
    run["note"] = run.get("note") or "cancelled"
    upsert_run(run)
    set_job(status="cancelled", phase="done", message="cancelled", run=run, stop=False)
    log("cancelled")


def job_thread(settings: dict) -> None:
    try:
        run_job(settings)
    except Cancelled:
        run = JOB.get("run") or {}
        if run:
            finish_cancelled(run)
    except Exception as exc:  # noqa: BLE001 — last-resort log for a background job
        detail = f"{exc}"
        log("job crashed: " + detail)
        log(traceback.format_exc(limit=8))
        run = JOB.get("run")
        if run is not None:
            fail_run(run, "error", detail)
        else:
            set_job(status="error", phase="done", message=detail, stop=False)


def start_job(settings: dict) -> None:
    with LOCK:
        if JOB["status"] in ("running", "stopping"):
            raise UnslothError("busy", "a test is already running")
        JOB["stop"] = False
        JOB["status"] = "running"
        JOB["log"] = []
    thread = threading.Thread(target=job_thread, args=(settings,), daemon=True)
    thread.start()


def public_job() -> dict:
    with LOCK:
        run = JOB["run"]
        return {
            "status": JOB["status"],
            "phase": JOB["phase"],
            "message": JOB["message"],
            "run": run,
            "log": list(JOB["log"][-40:]),
        }


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/", "/index.html"):
            self._file(ROOT / "index.html", "text/html; charset=utf-8")
            return
        if path == "/api/health":
            self._json({"ok": True, "version": VERSION, "port": PORT, "app": APP})
            return
        if path == "/api/config":
            cfg = load_config()
            self._json(
                {
                    "unsloth_url": cfg.get("unsloth_url"),
                    "api_key": cfg.get("api_key") or "",
                    "language": cfg.get("language") or "de",
                    "steps": STEPS,
                    "step_labels": {str(k): v for k, v in STEP_LABEL.items()},
                }
            )
            return
        if path == "/api/models":
            self._models()
            return
        if path == "/api/test/status":
            self._json(public_job())
            return
        if path == "/api/results":
            self._json(load_results())
            return
        self._json({"error": "not_found"}, 404)

    def do_POST(self) -> None:  # noqa: N802
        path = urllib.parse.urlsplit(self.path).path
        try:
            payload = self._body()
        except ValueError as exc:
            self._json({"error": "bad_request", "detail": str(exc)}, 400)
            return
        if path == "/api/config":
            self._save_config(payload)
            return
        if path == "/api/test/start":
            self._start(payload)
            return
        if path == "/api/test/stop":
            request_stop()
            self._json({"ok": True})
            return
        if path == "/api/results/delete":
            self._delete(payload)
            return
        self._json({"error": "not_found"}, 404)

    def _models(self) -> None:
        cfg = load_config()
        try:
            rows = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "").models()
        except UnslothError as exc:
            self._json({"error": exc.code, "detail": exc.detail, "models": []}, 502)
            return
        except ValueError as exc:
            self._json({"error": "bad_url", "detail": str(exc), "models": []}, 400)
            return
        self._json({"models": rows})

    def _save_config(self, payload: dict) -> None:
        cfg = load_config()
        if "unsloth_url" in payload:
            try:
                cfg["unsloth_url"] = clean_url(str(payload.get("unsloth_url") or ""))
            except ValueError:
                self._json({"error": "bad_url"}, 400)
                return
        if "api_key" in payload:
            cfg["api_key"] = str(payload.get("api_key") or "").strip()
        if payload.get("language") in ("de", "en"):
            cfg["language"] = payload["language"]
        try:
            save_config(cfg)
        except OSError as exc:
            self._json({"error": "disk", "detail": str(exc)}, 500)
            return
        log("config saved")
        self._json({"ok": True, "language": cfg["language"], "unsloth_url": cfg["unsloth_url"]})

    def _start(self, payload: dict) -> None:
        try:
            start_job(payload)
        except UnslothError as exc:
            self._json({"error": exc.code, "detail": exc.detail}, 409)
            return
        except (TypeError, ValueError) as exc:
            self._json({"error": "bad_request", "detail": str(exc)}, 400)
            return
        self._json({"ok": True})

    def _delete(self, payload: dict) -> None:
        run_id = str(payload.get("id") or "")
        data = load_results()
        data["runs"] = [r for r in data["runs"] if r.get("id") != run_id]
        save_results(data)
        self._json({"ok": True})

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1_000_000:
            raise ValueError("body too large")
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("expected object")
        return data

    def _file(self, path: Path, content_type: str) -> None:
        try:
            data = path.read_bytes()
        except OSError:
            self._json({"error": "missing"}, 404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


def serve() -> None:
    recover_interrupted()
    if not config_path().exists():
        try:
            save_config(default_config())
        except OSError as exc:
            log(f"config create failed: {exc}")
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    httpd.daemon_threads = True
    log(f"{APP} {VERSION} http://{HOST}:{PORT}/")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        log("stopped")
    finally:
        httpd.server_close()


def self_test() -> int:
    global ROOT
    import tempfile
    from http.server import ThreadingHTTPServer as TestServer

    assert median([3, 1, 2]) == 2
    assert median([4, 2]) == 3
    assert split_model("unsloth/Qwen3-1.7B-GGUF:Q4_K_M") == ("unsloth/Qwen3-1.7B-GGUF", "Q4_K_M")
    assert split_model(r"C:\models\foo.gguf")[1] is None
    assert same_model("unsloth/Qwen3-1.7B-GGUF:Q4_K_M", "unsloth/Qwen3-1.7B-GGUF")
    knee, base = compute_knee(
        [
            {"context": 8192, "decode_tps": 40, "status": "measured"},
            {"context": 32768, "decode_tps": 20, "status": "measured"},
        ],
        0.9,
    )
    assert knee == 8192 and base == 40

    class Fake(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/v1/models"):
                self._send(
                    {
                        "data": [
                            {
                                "id": "unsloth/Qwen3-1.7B-GGUF:Q4_K_M",
                                "loaded": Fake.loaded,
                            }
                        ]
                    }
                )
                return
            if self.path.startswith("/props") or self.path.startswith("/v1/props"):
                self._send({"default_generation_settings": {"n_ctx": 32768}})
                return
            self._send({"error": "nope"}, 404)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8") or "{}")
            if self.path.startswith("/api/inference/load"):
                ctx = int(data.get("max_seq_length") or 0)
                if ctx >= 262144:
                    self._send({"error": "cuda error: out of memory"}, 500)
                    return
                Fake.loaded = True
                Fake.ctx = ctx
                self._send({"ok": True})
                return
            if self.path.startswith("/tokenize"):
                text = data.get("content") or ""
                self._send({"tokens": [1] * max(1, len(text) // 4)})
                return
            if self.path.startswith("/v1/chat/completions"):
                prompt = (((data.get("messages") or [{}])[0]).get("content")) or ""
                tokens = max(1, len(prompt) // 4)
                decode = 40.0 if tokens <= 12000 else 20.0
                max_tokens = int(data.get("max_tokens") or 16)
                predicted_ms = max_tokens / decode * 1000.0
                payload = {
                    "choices": [{"delta": {"content": "ok"}, "message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": tokens, "completion_tokens": max_tokens},
                    "timings": {
                        "prompt_n": tokens,
                        "prompt_ms": 500.0,
                        "prompt_per_second": tokens / 0.5,
                        "predicted_n": max_tokens,
                        "predicted_ms": predicted_ms,
                        "predicted_per_second": decode,
                    },
                }
                body = (
                    "data: "
                    + json.dumps(payload)
                    + "\n\ndata: [DONE]\n"
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send({"error": "nope"}, 404)

        def _send(self, payload: dict, status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    Fake.loaded = False
    Fake.ctx = 0
    httpd = TestServer((HOST, 0), Fake)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    tmp = Path(tempfile.mkdtemp(prefix="unsloth-tester-"))
    old = ROOT
    ROOT = tmp
    try:
        save_config(
            {
                "unsloth_url": f"http://127.0.0.1:{port}",
                "api_key": "test",
                "language": "de",
            }
        )
        with LOCK:
            JOB.update(status="idle", phase="", message="", run=None, log=[], stop=False, conn=None)
        run_job(
            {
                "model": "unsloth/Qwen3-1.7B-GGUF:Q4_K_M",
                "steps": [8192, 32768, 65536, 262144],
                "threshold": 0.9,
                "max_tokens": 32,
                "repeats": 2,
                "load_contexts": True,
            }
        )
        run = load_results()["runs"][0]
        assert run["max_fit"] == 65536, run
        assert run["knee_context"] == 8192, run
        statuses = {step["context"]: step["status"] for step in run["steps"]}
        assert statuses[8192] == "ok", statuses
        assert statuses[32768] == "below", statuses
        assert statuses[262144] == "oom", statuses
        assert 65536 not in statuses, statuses
        assert run["status"] == "done", run["status"]
    finally:
        ROOT = old
        httpd.shutdown()
    print("self-test ok")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
