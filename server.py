#!/usr/bin/env python3
"""Unsloth LLM Tester — drives Unsloth. Loads no model of its own.

Compares installed engines and decode settings (MTP on/off, n_draft).
The knee is the largest filled context still at or above 50% of the
filled-8k baseline. Intelligence runs only for the fastest setting,
unless the user picks more rows. Engines that are not installed are skipped.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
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

VERSION = "1.2.5"
REPO = "kulimuh666/unsloth-llm-tester"
GITHUB_URL = f"https://github.com/{REPO}"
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
DRAFT_MODES = {"mtp", "mtp+ngram", "dspark", "dflash"}
SPEC_MODES = ("off", "mtp", "ngram", "mtp+ngram")
BENCH = [
    {"id": "mul", "prompt": "Reply with only the number. What is 17 times 19?", "ok": ["323"]},
    {"id": "sub", "prompt": "Reply with only the number. What is 100 minus 37?", "ok": ["63"]},
    {"id": "prec", "prompt": "Reply with only the number. What is 2+2*3?", "ok": ["8"]},
    {"id": "sq", "prompt": "Reply with only the number. What is 7 squared?", "ok": ["49"]},
    {"id": "pct", "prompt": "Reply with only the number. What is 15 percent of 80?", "ok": ["12"]},
    {"id": "div", "prompt": "Reply with only the number. What is 9/3+1?", "ok": ["4"]},
    {"id": "prime", "prompt": "Reply with only the number. What is the next prime after 13?", "ok": ["17"]},
    {"id": "first", "prompt": "Reply with only the number. What is the first prime number?", "ok": ["2"]},
    {"id": "tri", "prompt": "Reply with only the number. def f(n): return n*(n+1)//2. What is f(10)?", "ok": ["55"]},
    {"id": "letters", "prompt": "Reply with only the number. How many letters are in the word benchmark?", "ok": ["9"]},
    {"id": "logic", "prompt": "All bloops are razzes and all razzes are lazzes. Are all bloops lazzes? Reply yes or no.", "ok": ["yes"]},
    {"id": "and", "prompt": "Reply with only true or false. What is true and false?", "ok": ["false"]},
    {"id": "city", "prompt": "Reply with only the city name. What is the capital of France?", "ok": ["paris"]},
    {"id": "rev", "prompt": "Reply with only the reversed word. Reverse the word stop.", "ok": ["pots"]},
    {"id": "cmp", "prompt": "Reply with only the larger value. Which is larger, 0.5 or 0.45?", "ok": ["0.5", "0.50"]},
    {"id": "json", "prompt": "Reply with only the number. In {\"a\": 1}, what is a?", "ok": ["1"]},
]
QUANT_PREFIXES = ("Q2", "Q3", "Q4", "Q5", "Q6", "Q8", "IQ", "F16", "F32", "BF16", "MXFP")
KV_CHOICES = {"", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f32"}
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


def parse_version(text: str) -> tuple[int, int, int]:
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", text or "")
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


_UPDATE_CACHE = {"at": 0.0, "latest": "", "error": ""}


def fetch_remote_version() -> str:
    raw = subprocess.check_output(
        ["gh", "api", f"repos/{REPO}/contents/server.py?ref=main", "--jq", ".content"],
        text=True,
        timeout=20,
    )
    text = base64.b64decode("".join(raw.split())).decode("utf-8", "replace")
    match = re.search(r'(?m)^VERSION\s*=\s*"(\d+\.\d+\.\d+)"', text)
    if not match:
        raise RuntimeError("no version on main")
    return match.group(1)


def latest_version() -> tuple[str, str]:
    now = time.time()
    cached = _UPDATE_CACHE
    if now - float(cached["at"]) < 300 and (cached["latest"] or cached["error"]):
        return str(cached["latest"]), str(cached["error"])
    latest, error = "", ""
    try:
        latest = fetch_remote_version()
    except Exception as exc:
        error = type(exc).__name__
        log(f"update check failed: {error}")
    cached.update(at=now, latest=latest, error=error)
    return latest, error


def update_status() -> dict:
    latest, error = latest_version()
    remote = parse_version(latest)
    local = parse_version(VERSION)
    return {
        "ok": not error,
        "version": VERSION,
        "latest": latest,
        "update": bool(latest) and remote > local,
        "url": GITHUB_URL,
        "error": error,
    }


def job_busy() -> bool:
    with LOCK:
        return JOB.get("status") in ("running", "stopping")


def pull_main() -> None:
    token = subprocess.check_output(["gh", "auth", "token"], text=True, timeout=15).strip()
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    cmd = [
        "git",
        "-c",
        f"safe.directory={ROOT}",
        "-c",
        "credential.helper=",
        "-c",
        "http.version=HTTP/1.1",
        "-c",
        f"http.extraheader=AUTHORIZATION: Basic {basic}",
        "pull",
        "--ff-only",
        "origin",
        "main",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=90)
    if proc.returncode != 0:
        log("update pull failed")
        raise RuntimeError("pull failed")
    log("update pulled")


def schedule_restart() -> None:
    flags = 0
    if os.name == "nt":
        flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(
        ["cmd", "/c", "ping -n 3 127.0.0.1 >nul & py -3.15 server.py"],
        cwd=str(ROOT),
        creationflags=flags,
        close_fds=True,
    )
    threading.Timer(0.4, lambda: os._exit(0)).start()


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
    """Replace the row with the same model and settings. A retest updates it."""
    data = load_results()
    key = variant_key(run)
    run["key"] = key
    runs = []
    placed = False
    for old in data["runs"]:
        if variant_key(old) == key:
            if not placed:
                run["id"] = old.get("id") or run.get("id")
                runs.append(run)
                placed = True
            continue
        runs.append(old)
    if not placed:
        runs.append(run)
    runs.sort(key=lambda item: item.get("started") or "", reverse=True)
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


def weight_format(model_id: str) -> str:
    low = (model_id or "").lower()
    if "gguf" in low:
        return "gguf"
    if "exl3" in low:
        return "exl3"
    if ":" in (model_id or ""):
        variant = model_id.rsplit(":", 1)[-1]
        if looks_quant(variant):
            return "gguf"
    return "safetensors"


def canonical_engine(engine: str, model: str) -> str:
    eid = (engine or "").strip().lower()
    if weight_format(model) == "gguf" and eid in ("", "auto", "llama.cpp", "llamacpp"):
        return "llama.cpp"
    return eid or "auto"


def variant_key(run: dict) -> str:
    model = (run.get("model") or "").strip().lower()
    engine = canonical_engine(run.get("engine") or "", model)
    version = str(run.get("engine_version") or "").strip()
    spec = (run.get("speculative_type") or "off").strip().lower()
    draft = ""
    if spec in DRAFT_MODES and run.get("spec_draft_n_max") not in (None, ""):
        draft = str(int(run["spec_draft_n_max"]))
    kv = run.get("cache_type_kv") or ""
    parts = [model, engine, version, spec, draft, kv]
    if (run.get("gpu_memory_mode") or "") == "manual":
        try:
            layers = int(run.get("gpu_layers"))
        except (TypeError, ValueError):
            layers = -1
        try:
            moe = int(run.get("n_cpu_moe") or 0)
        except (TypeError, ValueError):
            moe = 0
        if layers >= 0:
            parts.append(f"g{layers}m{moe}")
    return "|".join(parts)


def setting_label(run: dict) -> str:
    spec = (run.get("speculative_type") or "off").strip().lower()
    if spec in DRAFT_MODES and run.get("spec_draft_n_max") not in (None, ""):
        spec = f"{spec} n={int(run['spec_draft_n_max'])}"
    name = run.get("engine_name") or run.get("engine") or "auto"
    version = str(run.get("engine_version") or "").strip()
    if version:
        name = f"{name} {version}"
    label = f"{name} · {spec}"
    if (run.get("gpu_memory_mode") or "") == "manual":
        try:
            layers = int(run.get("gpu_layers"))
        except (TypeError, ValueError):
            layers = -1
        if layers >= 0:
            label += f" · gpu {layers}"
            try:
                moe = int(run.get("n_cpu_moe") or 0)
            except (TypeError, ValueError):
                moe = 0
            if moe:
                label += f" · moe {moe}"
    return label


def classify_engines(catalog: list, model_id: str, llama_version: str = "") -> tuple[list[dict], list[dict]]:
    """Keep installed engines that can read this weight. Skip the rest."""
    fmt = weight_format(model_id)
    use: list[dict] = []
    skip: list[dict] = []
    seen: set[str] = set()
    if fmt == "gguf":
        use.append(
            {
                "engine": "llama.cpp",
                "name": "llama.cpp",
                "formats": ["gguf"],
                "installed": True,
                "version": str(llama_version or "").strip(),
                "current": True,
            }
        )
        seen.add("llama.cpp")
    for eng in catalog or []:
        eid = str(eng.get("engine") or "").strip().lower()
        if not eid or eid in seen or eid in ("auto", "default", "llamacpp"):
            continue
        seen.add(eid)
        brief = {
            "engine": eid,
            "name": eng.get("name") or eid,
            "formats": list(eng.get("formats") or []),
            "version": str(eng.get("installed_version") or eng.get("version") or "").strip(),
            "current": False,
        }
        formats = [str(item).lower() for item in brief["formats"]]
        if not eng.get("installed"):
            skip.append({**brief, "reason": "not_installed"})
            continue
        if fmt not in formats:
            skip.append({**brief, "reason": "format"})
            continue
        use.append({**brief, "installed": True})
    return use, skip


def build_variants(modes: list, drafts: list, engines: list, fmt: str) -> list[dict]:
    chosen = [m for m in modes if m in SPEC_MODES] or ["off"]
    draft_ns: list[int] = []
    for raw in drafts or []:
        try:
            n = int(raw)
        except (TypeError, ValueError):
            continue
        if 1 <= n <= 16 and n not in draft_ns:
            draft_ns.append(n)
    if not draft_ns:
        draft_ns = [2]
    out: list[dict] = []
    seen: set[tuple] = set()
    for eng in engines:
        eid = str(eng.get("engine") or "auto")
        speculative_ok = fmt == "gguf" and eid in ("strata", "auto", "", "llama.cpp")
        plan: list[tuple[str, int | None]] = []
        if speculative_ok:
            for mode in chosen:
                if mode in DRAFT_MODES:
                    for n in draft_ns:
                        plan.append((mode, n))
                else:
                    plan.append((mode, None))
        else:
            plan.append(("off", None))
        for mode, n in plan:
            marker = (eid, mode, n)
            if marker in seen:
                continue
            seen.add(marker)
            out.append({
                "engine": eid,
                "engine_name": eng.get("name") or eid,
                "engine_version": str(eng.get("version") or ""),
                "load_engine": "auto" if eid in ("llama.cpp", "auto", "") else (eid if eid in ("vllm", "sglang", "tabbyapi", "strata") else None),
                "speculative_type": mode,
                "spec_draft_n_max": n,
            })
    return out


_BPW = (
    ("IQ2", 2.2), ("IQ3", 3.4), ("IQ4", 4.3),
    ("Q2", 2.6), ("Q3", 3.5), ("Q4", 4.8), ("Q5", 5.5), ("Q6", 6.6), ("Q8", 8.5),
    ("F16", 16.0), ("BF16", 16.0),
)


def read_hardware() -> dict:
    """VRAM and RAM of this PC. Missing tools leave zeros, they do not raise."""
    info = {"gpu": "", "vram_mib": 0, "vram_free_mib": 0, "ram_mib": 0, "ram_free_mib": 0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            text=True, timeout=8, stderr=subprocess.DEVNULL,
        )
        name, total, free = [part.strip() for part in out.strip().splitlines()[0].split(",")]
        info["gpu"] = name
        info["vram_mib"] = int(float(total))
        info["vram_free_mib"] = int(float(free))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        pass
    try:
        import ctypes

        class _Mem(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _Mem()
        stat.dwLength = ctypes.sizeof(_Mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            info["ram_mib"] = int(stat.ullTotalPhys // (1024 * 1024))
            info["ram_free_mib"] = int(stat.ullAvailPhys // (1024 * 1024))
    except (AttributeError, OSError):
        pass
    return info


def estimate_weight_gib(model: str) -> float | None:
    """Rough GGUF weight size from the name. Active-param tags like A3B are ignored."""
    text = (model or "").upper()
    found = re.findall(r"(?<![A-Z])(\d+(?:\.\d+)?)B\b", text)
    if not found:
        return None
    params = float(found[0])
    bpw = next((bits for prefix, bits in _BPW if prefix in text), None)
    if not bpw or params <= 0:
        return None
    return params * bpw / 8.0


def _as_ctx(num: str, suffix: str | None) -> int | None:
    n = float(num)
    if suffix:
        n *= 1024
    n = int(n)
    if 2048 <= n <= 1_048_576:
        return n
    return None


def parse_context(text: str) -> int | None:
    rec = re.search(r"(?i)recommend\w{0,8}.{0,80}?(\d+(?:\.\d+)?)\s*([kK])?\s*context", text)
    if not rec:
        rec = re.search(r"(?i)(\d+(?:\.\d+)?)\s*([kK])?\s*context.{0,40}?recommend", text)
    if rec:
        n = _as_ctx(rec.group(1), rec.group(2))
        if n:
            return n
    m = re.search(
        r"(?i)(?:context(?:\s+length|\s+window)?|n_ctx(?:_train)?|max_position_embeddings|max_seq_len(?:gth)?)\D{0,16}(\d+(?:\.\d+)?)\s*([kK])?",
        text,
    )
    if m:
        return _as_ctx(m.group(1), m.group(2))
    m = re.search(r"(?i)(\d+)\s*([kK])\s*context", text)
    if m:
        return _as_ctx(m.group(1), m.group(2))
    return None


def snap_context(n: int | None) -> int | None:
    """Nearest ladder step. Above 128k stays at 128k; 256k and 512k stay off."""
    if not n:
        return None
    if n > 131072:
        return 131072
    for step in STEPS:
        if step <= 131072 and step >= n * 0.9:
            return step
    return 131072


def parse_settings_text(text: str) -> dict:
    kv = ""
    m = re.search(r"(?i)(?:\bkv\b|cache_type_kv).{0,40}\b(f16|bf16|q8_0|q4_0|q4_1|q5_0|q5_1|iq4_nl)\b", text)
    if m and m.group(1).lower() in KV_CHOICES:
        kv = m.group(1).lower()
    spec = None
    draft = None
    if re.search(r"(?i)\bmtp\b|multi[- ]token", text):
        spec = "mtp"
    elif re.search(r"(?i)\bngram\b", text):
        spec = "ngram"
    dm = re.search(r"(?i)(?:n_draft|draft(?:\s+tokens)?|spec_draft)\D{0,8}(\d+)", text)
    if dm and 1 <= int(dm.group(1)) <= 16:
        draft = int(dm.group(1))
    n_layers = None
    for pat in (r"(?i)num_hidden_layers\D{0,8}(\d+)", r"(?i)block_count\D{0,8}(\d+)"):
        hit = re.search(pat, text)
        if hit and 4 <= int(hit.group(1)) <= 256:
            n_layers = int(hit.group(1))
            break
    n_moe = None
    hit = re.search(r"(?i)moe_layer_count\D{0,8}(\d+)", text) or re.search(r"(?i)(\d+)\s+moe layers", text)
    if hit and 1 <= int(hit.group(1)) <= 256:
        n_moe = int(hit.group(1))
    gpu_layers = None
    hit = re.search(r"(?i)(?:gpu[-_ ]layers|--gpu-layers)\D{0,8}(\d+)", text)
    if hit and 0 <= int(hit.group(1)) <= 256:
        gpu_layers = int(hit.group(1))
    n_cpu_moe = None
    hit = re.search(r"(?i)(?:n[-_ ]cpu[-_ ]moe|--n-cpu-moe)\D{0,8}(\d+)", text)
    if hit and 0 <= int(hit.group(1)) <= 256:
        n_cpu_moe = int(hit.group(1))
    return {
        "context": parse_context(text),
        "cache_type_kv": kv,
        "speculative_type": spec,
        "draft": draft,
        "n_layers": n_layers,
        "n_moe_layers": n_moe,
        "gpu_layers": gpu_layers,
        "n_cpu_moe": n_cpu_moe,
    }


def fit_placement(vram_mib: int, weight_gib: float | None, n_layers: int | None, n_moe_layers: int) -> dict:
    """auto when the weights fit, or when the layer count is unknown. Otherwise pin layers."""
    auto = {"gpu_memory_mode": "auto", "gpu_layers": -1, "n_cpu_moe": 0}
    if not vram_mib or not weight_gib or not n_layers:
        return auto
    usable = vram_mib - 1536
    if usable <= 0:
        return auto
    weight_mib = weight_gib * 1024.0
    if weight_mib <= usable:
        return auto
    frac = max(0.0, min(1.0, usable / weight_mib))
    if n_moe_layers:
        on_cpu = int(round(n_moe_layers * (1.0 - frac)))
        on_cpu = max(0, min(int(n_moe_layers), on_cpu))
        if on_cpu <= 0:
            return auto
        return {"gpu_memory_mode": "manual", "gpu_layers": int(n_layers), "n_cpu_moe": on_cpu}
    layers = max(1, min(int(n_layers), int(n_layers * frac)))
    if layers >= n_layers:
        return auto
    return {"gpu_memory_mode": "manual", "gpu_layers": layers, "n_cpu_moe": 0}


def cloud_steps(ctx: int | None) -> list[int]:
    """From 8k through the advised context, plus one step, never 256k or 512k."""
    cap = min(ctx or 32768, 131072)
    out: list[int] = []
    for step in STEPS:
        if step > 131072:
            break
        out.append(step)
        if step >= cap:
            nxt = next((s for s in STEPS if s > step and s <= 131072), None)
            if nxt and nxt not in out:
                out.append(nxt)
            break
    return out or [8192]


def advise_settings(model: str, hardware: dict, text: str, llm: dict | None = None) -> dict:
    parsed = parse_settings_text(text or "")
    for key in ("context", "cache_type_kv", "speculative_type", "draft", "n_layers", "n_moe_layers"):
        if parsed.get(key) in (None, "") and llm and llm.get(key) not in (None, ""):
            parsed[key] = llm[key]
    weight = estimate_weight_gib(model)
    if parsed.get("gpu_layers") is not None:
        placement = {
            "gpu_memory_mode": "manual",
            "gpu_layers": int(parsed["gpu_layers"]),
            "n_cpu_moe": int(parsed.get("n_cpu_moe") or 0),
        }
    else:
        placement = fit_placement(
            int(hardware.get("vram_mib") or 0),
            weight,
            parsed.get("n_layers"),
            int(parsed.get("n_moe_layers") or 0),
        )
    ctx = snap_context(parsed.get("context"))
    spec = parsed.get("speculative_type") or "mtp"
    if spec not in SPEC_MODES:
        spec = "mtp"
    try:
        draft = int(parsed.get("draft") or 2)
    except (TypeError, ValueError):
        draft = 2
    draft = min(16, max(1, draft))
    kv = parsed.get("cache_type_kv") or ""
    if kv not in KV_CHOICES:
        kv = ""
    bits = []
    gpu = hardware.get("gpu") or ""
    vram = int(hardware.get("vram_mib") or 0)
    ram = int(hardware.get("ram_mib") or 0)
    if gpu and vram:
        bits.append(f"{gpu}, {round(vram / 1024)} GB VRAM")
    elif vram:
        bits.append(f"{round(vram / 1024)} GB VRAM")
    if ram:
        bits.append(f"{round(ram / 1024)} GB RAM")
    if parsed.get("context") and parsed["context"] > 131072:
        bits.append(f"Karte nennt {fmt_ctx(parsed['context'])}")
    elif ctx:
        bits.append(f"Kontext {fmt_ctx(ctx)}")
    else:
        bits.append("kein Kontext genannt")
    if weight:
        bits.append(f"Gewichte ca. {weight:.0f} GB")
    if placement["gpu_memory_mode"] == "manual":
        extra = f"GPU-Layer {placement['gpu_layers']}"
        if placement["n_cpu_moe"]:
            extra += f", MoE auf CPU {placement['n_cpu_moe']}"
        bits.append(extra)
    else:
        bits.append("Layer Auto")
    if llm:
        bits.append("mit dem geladenen Modell gelesen")
    bits.append("Sonden um diesen Punkt, Leiter nur für die schnellste")
    return {
        "model": model,
        "context": ctx,
        "cache_type_kv": kv,
        "speculative_type": spec,
        "draft": draft,
        "placement": placement,
        "steps": cloud_steps(ctx),
        "weight_gib": round(weight, 1) if weight else None,
        "n_layers": parsed.get("n_layers"),
        "n_moe_layers": parsed.get("n_moe_layers"),
        "hardware": hardware,
        "note": ". ".join(bits),
    }


def clean_advice(raw, model: str) -> dict | None:
    if not isinstance(raw, dict) or str(raw.get("model") or "") != model:
        return None
    steps = []
    for item in raw.get("steps") or []:
        try:
            n = int(item)
        except (TypeError, ValueError):
            continue
        if n in STEPS and n <= 131072 and n not in steps:
            steps.append(n)
    if not steps:
        return None
    place = raw.get("placement") if isinstance(raw.get("placement"), dict) else {}
    mode = place.get("gpu_memory_mode") or "auto"
    try:
        layers = int(place.get("gpu_layers")) if place.get("gpu_layers") is not None else -1
        moe = int(place.get("n_cpu_moe") or 0)
    except (TypeError, ValueError):
        mode, layers, moe = "auto", -1, 0
    if mode != "manual" or layers < 0 or layers > 256 or moe < 0 or moe > 256:
        mode, layers, moe = "auto", -1, 0
    spec = raw.get("speculative_type") or "mtp"
    if spec not in SPEC_MODES:
        spec = "mtp"
    try:
        draft = int(raw.get("draft") or 2)
    except (TypeError, ValueError):
        draft = 2
    kv = raw.get("cache_type_kv") or ""
    if kv not in KV_CHOICES:
        kv = ""
    return {
        "model": model,
        "speculative_type": spec,
        "draft": min(16, max(1, draft)),
        "cache_type_kv": kv,
        "placement": {"gpu_memory_mode": mode, "gpu_layers": layers, "n_cpu_moe": moe},
        "steps": steps,
        "note": str(raw.get("note") or "")[:400],
    }


def cloud_candidates(advice: dict, engines: list[dict], fmt: str) -> list[dict]:
    """Center, spec neighbor, memory neighbor, one draft neighbor. At most four loads."""
    if not engines:
        return []
    eng = next((item for item in engines if item.get("engine") == "llama.cpp"), engines[0])
    eid = str(eng.get("engine") or "llama.cpp")
    spec_ok = fmt == "gguf" and eid in ("llama.cpp", "strata", "auto", "")
    spec = advice.get("speculative_type") if spec_ok else "off"
    if spec not in SPEC_MODES:
        spec = "mtp" if spec_ok else "off"
    draft = int(advice.get("draft") or 2)
    kv = advice.get("cache_type_kv") or ""
    place = advice.get("placement") or {"gpu_memory_mode": "auto", "gpu_layers": -1, "n_cpu_moe": 0}
    if fmt != "gguf":
        place = {"gpu_memory_mode": "auto", "gpu_layers": -1, "n_cpu_moe": 0}
    rows: list[dict] = []
    seen: set[tuple] = set()

    def add(mode: str, n: int | None, placement: dict) -> None:
        if len(rows) >= 4:
            return
        if not spec_ok:
            mode, n = "off", None
        if mode not in DRAFT_MODES:
            n = None
        marker = (mode, n, placement.get("gpu_memory_mode"), placement.get("gpu_layers"), placement.get("n_cpu_moe"), kv)
        if marker in seen:
            return
        seen.add(marker)
        load_engine = "auto" if eid in ("llama.cpp", "auto", "") else (eid if eid in ("vllm", "sglang", "tabbyapi", "strata") else None)
        rows.append({
            "engine": eid,
            "engine_name": eng.get("name") or eid,
            "engine_version": str(eng.get("version") or ""),
            "load_engine": load_engine,
            "speculative_type": mode,
            "spec_draft_n_max": n,
            "cache_type_kv": kv,
            "gpu_memory_mode": placement.get("gpu_memory_mode") or "auto",
            "gpu_layers": int(placement.get("gpu_layers") if placement.get("gpu_layers") is not None else -1),
            "n_cpu_moe": int(placement.get("n_cpu_moe") or 0),
        })

    add(spec, draft if spec in DRAFT_MODES else None, place)
    if spec_ok and spec != "off":
        add("off", None, place)
    elif spec_ok:
        add("mtp", 2, place)
    if place.get("gpu_memory_mode") == "manual":
        add(spec, draft if spec in DRAFT_MODES else None, {"gpu_memory_mode": "auto", "gpu_layers": -1, "n_cpu_moe": 0})
    if spec_ok and spec in DRAFT_MODES:
        other = 4 if draft <= 2 else 2
        add(spec, other, place)
    return rows


def fetch_text(url: str, limit: int = 70000, timeout: float = 8) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "unsloth-llm-tester"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read(limit).decode("utf-8", "replace")
    except (OSError, urllib.error.URLError, TimeoutError):
        return ""


def web_snippets(query: str) -> str:
    url = "https://html.duckduckgo.com/html/?" + urllib.parse.urlencode({"q": query})
    html = fetch_text(url, limit=40000)
    if not html:
        return ""
    parts = re.findall(r'class="result__snippet"[^>]*>(.*?)</(?:a|td|span)>', html, re.S)
    lines = []
    for raw in parts[:6]:
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            lines.append(text)
    return "\n".join(lines)


def gather_sources(model: str, hardware: dict) -> tuple[str, list[str]]:
    repo, _variant = split_model(model)
    chunks: list[str] = []
    sources: list[str] = []
    if "/" in repo and "\\" not in repo and not re.match(r"^[A-Za-z]:", repo):
        readme = fetch_text(f"https://huggingface.co/{repo}/raw/main/README.md")
        if readme:
            sources.append("huggingface")
            chunks.append(readme[:20000])
        api = fetch_text(f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}")
        if api:
            if "huggingface" not in sources:
                sources.append("huggingface")
            chunks.append(api[:8000])
        cfg = fetch_text(f"https://huggingface.co/{repo}/raw/main/config.json", limit=20000)
        if cfg:
            chunks.append(cfg[:8000])
    vram = int(hardware.get("vram_mib") or 0)
    ram = int(hardware.get("ram_mib") or 0)
    query = f"{repo} llama.cpp recommended settings gpu layers moe {round(vram / 1024) if vram else ''}GB VRAM {round(ram / 1024) if ram else ''}GB RAM"
    web = web_snippets(" ".join(query.split()))
    if web:
        sources.append("web")
        chunks.append(web)
    return "\n".join(chunks), sources


def parse_llm_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return {}
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    out: dict = {}
    ctx = data.get("context")
    if isinstance(ctx, (int, float)) and 2048 <= int(ctx) <= 1_048_576:
        out["context"] = int(ctx)
    kv = str(data.get("cache_type_kv") or "").lower()
    if kv in KV_CHOICES:
        out["cache_type_kv"] = kv
    spec = str(data.get("speculative_type") or "").lower()
    if spec in SPEC_MODES:
        out["speculative_type"] = spec
    draft = data.get("draft")
    if isinstance(draft, (int, float)) and 1 <= int(draft) <= 16:
        out["draft"] = int(draft)
    for key, lo, hi in (("n_layers", 4, 256), ("n_moe_layers", 1, 256)):
        value = data.get(key)
        if isinstance(value, (int, float)) and lo <= int(value) <= hi:
            out[key] = int(value)
    return out


def ask_loaded(client: "Unsloth", hardware: dict, text: str) -> dict:
    if not text.strip():
        return {}
    try:
        loaded = client.loaded_id() or ""
    except UnslothError:
        return {}
    if not loaded:
        return {}
    prompt = (
        "Hardware JSON: " + json.dumps(hardware) + "\n\nNotes:\n" + text[:6000]
        + "\n\nExtract llama.cpp start settings. Reply with JSON only. "
        + "Use null when the notes do not say. Do not invent layer counts.\n"
        + '{"context":null,"cache_type_kv":null,"speculative_type":null,"draft":null,"n_layers":null,"n_moe_layers":null}'
    )
    try:
        row = client.complete(loaded, prompt, 180, timeout=120)
    except UnslothError:
        return {}
    return parse_llm_json(row.get("text") or "")


def fastest_runs(runs: list[dict]) -> list[dict]:
    """The fastest row, plus any other within 2% of it."""
    scored = []
    for run in runs:
        speed = run.get("baseline_decode_tps")
        if not isinstance(speed, (int, float)) or speed <= 0:
            continue
        if run.get("status") not in ("done", "ok"):
            continue
        scored.append(run)
    if not scored:
        return []
    best = max(float(run["baseline_decode_tps"]) for run in scored)
    return [run for run in scored if float(run["baseline_decode_tps"]) >= best * 0.98]


def answer_ok(text: str, expects: list[str]) -> bool:
    compact = re.sub(r"\s+", " ", (text or "").strip().lower().replace(",", "."))
    for exp in expects:
        token = exp.lower()
        if re.fullmatch(r"-?\d+(?:\.\d+)?", token):
            if re.search(rf"(?<![\d.]){re.escape(token)}(?!\d)(?!\.\d)", compact):
                return True
        elif token in compact:
            return True
    return False


def runs_for_keys(runs: list[dict], keys: list[str]) -> list[dict]:
    wanted = {str(key) for key in keys}
    return [run for run in runs if run.get("key") in wanted or run.get("id") in wanted]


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

    def llama_cpp_version(self) -> str:
        try:
            code, data, _text = self.get_json("/api/inference/status", timeout=8)
        except UnslothError:
            return ""
        if code >= 400 or not isinstance(data, dict):
            return ""
        return str(data.get("llama_cpp_installed_tag") or "").strip()

    def engines(self) -> list:
        try:
            code, data, text = self.get_json("/api/engines", timeout=20)
        except UnslothError:
            return []
        if code == 404:
            return []
        if code >= 400:
            raise UnslothError("engines", (text or "")[:300])
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return data.get("engines") or data.get("data") or []
        return []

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

    def load(
        self,
        model: str,
        context: int,
        cache_type_kv: str,
        speculative_type: str | None = None,
        spec_draft_n_max: int | None = None,
        engine: str | None = None,
        placement: dict | None = None,
    ) -> None:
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
        if engine in ("vllm", "sglang", "tabbyapi", "strata", "auto"):
            body["engine"] = engine
        if speculative_type:
            body["speculative_type"] = speculative_type
        if spec_draft_n_max and speculative_type in DRAFT_MODES:
            body["spec_draft_n_max"] = int(spec_draft_n_max)
        place = placement or {}
        if weight_format(model) == "gguf" and place.get("gpu_memory_mode") == "manual":
            try:
                layers = int(place.get("gpu_layers"))
            except (TypeError, ValueError):
                layers = -1
            if layers >= 0:
                body["gpu_memory_mode"] = "manual"
                body["gpu_layers"] = layers
                try:
                    body["n_cpu_moe"] = max(0, int(place.get("n_cpu_moe") or 0))
                except (TypeError, ValueError):
                    body["n_cpu_moe"] = 0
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
            "text": "".join(parts),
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


def load_watched(
    client: Unsloth,
    model: str,
    context: int,
    cache_type_kv: str,
    speculative_type: str | None,
    spec_draft_n_max: int | None,
    engine: str | None,
    label: str,
    placement: dict | None = None,
) -> str:
    stop_beat = threading.Event()
    started = time.time()

    def beat() -> None:
        while not stop_beat.wait(2):
            set_job(phase="load", message=f"{label}  {int(time.time() - started)}s")

    set_job(phase="load", message=label)
    log(label)
    threading.Thread(target=beat, daemon=True).start()
    try:
        client.load(model, context, cache_type_kv, speculative_type, spec_draft_n_max, engine, placement)
        return wait_until_loaded(client, model)
    finally:
        stop_beat.set()


def engine_for_load(run: dict) -> str | None:
    eid = str(run.get("load_engine") or run.get("engine") or "").lower()
    if eid in ("llama.cpp", "llamacpp", "auto"):
        return "auto"
    if eid in ("vllm", "sglang", "tabbyapi", "strata"):
        return eid
    return None


def placement_from(run: dict) -> dict:
    mode = run.get("gpu_memory_mode") or "auto"
    try:
        layers = int(run.get("gpu_layers")) if run.get("gpu_layers") is not None else -1
    except (TypeError, ValueError):
        layers = -1
    try:
        moe = int(run.get("n_cpu_moe") or 0)
    except (TypeError, ValueError):
        moe = 0
    if mode != "manual" or layers < 0:
        return {"gpu_memory_mode": "auto", "gpu_layers": -1, "n_cpu_moe": 0}
    return {"gpu_memory_mode": "manual", "gpu_layers": layers, "n_cpu_moe": max(0, moe)}


def score_intelligence(client: Unsloth, run: dict) -> None:
    label = f"Intelligenz {setting_label(run)}"
    loaded = load_watched(
        client,
        run["model"],
        8192,
        run.get("cache_type_kv") or "",
        run.get("speculative_type") or "off",
        run.get("spec_draft_n_max"),
        engine_for_load(run),
        f"{label} load",
        placement_from(run),
    )
    correct = 0
    items = []
    for index, question in enumerate(BENCH, start=1):
        if stop_requested():
            raise Cancelled()
        set_job(phase="intelligence", message=f"{label} {index}/{len(BENCH)}", run=run)
        ok = False
        try:
            row = client.complete(loaded, question["prompt"], 32, timeout=180)
            ok = answer_ok(row.get("text") or "", question["ok"])
        except UnslothError as exc:
            log(f"bench {question['id']}: {exc.detail[:120]}")
        correct += int(ok)
        items.append({"id": question["id"], "ok": ok})
    total = len(items)
    run["intelligence"] = {
        "correct": correct,
        "total": total,
        "pct": round(100.0 * correct / total, 1) if total else None,
        "at": now_iso(),
    }
    log(f"intelligence {setting_label(run)} {correct}/{total}")


def finish_variant(run: dict) -> None:
    knee, _base = compute_knee(run["steps"], float(run["threshold"]))
    run["knee_context"] = knee
    run["knee_decode_tps"] = next(
        (step.get("decode_tps") for step in run["steps"] if step.get("context") == knee),
        None,
    )
    if run.get("status") == "running":
        if not run.get("baseline_decode_tps") and any(step.get("status") == "oom" for step in run["steps"]):
            run["status"] = "oom"
        elif not run.get("baseline_decode_tps") and any(step.get("status") == "error" for step in run["steps"]):
            run["status"] = "error"
        else:
            run["status"] = "done"
    run["finished"] = now_iso()
    run["key"] = variant_key(run)
    upsert_run(run)


def walk_ladder(
    client: Unsloth,
    run: dict,
    steps: list[int],
    max_tokens: int,
    repeats: int,
    cache_type_kv: str,
    prefix: str,
    reload: bool = True,
) -> None:
    rate = calibrate(client)
    baseline = None
    loaded_id = run["model"]
    if not reload:
        try:
            loaded_id = client.loaded_id() or ""
        except UnslothError as exc:
            run["status"] = "error"
            run["note"] = exc.detail[:300]
            return
        if not loaded_id:
            run["status"] = "error"
            run["note"] = "kein Modell geladen"
            return
    for context in steps:
        if stop_requested():
            run["status"] = "cancelled"
            raise Cancelled()
        if reload:
            label = f"{prefix} load {fmt_ctx(context)}"
            try:
                loaded_id = load_watched(
                    client,
                    run["model"],
                    context,
                    cache_type_kv,
                    run.get("speculative_type") or "off",
                    run.get("spec_draft_n_max"),
                    engine_for_load(run),
                    label,
                    placement_from(run),
                )
            except UnslothError as exc:
                status = "oom" if is_oom(exc.detail) else "error"
                run["steps"].append({"context": context, "status": status, "error": exc.detail[:300]})
                run["note"] = exc.detail[:300]
                log(f"{fmt_ctx(context)} {status}")
                break
        run["max_fit"] = context
        run["loaded_id"] = loaded_id
        set_job(phase="measure", message=f"{prefix} {fmt_ctx(context)}", run=run)
        prompt = build_prompt(max(32, context - max_tokens - 256), rate)
        samples: list[float] = []
        last = None
        try:
            client.complete(loaded_id, "Say hi in one word.", 8, timeout=180)
            for _ in range(repeats):
                if stop_requested():
                    run["status"] = "cancelled"
                    raise Cancelled()
                last = client.complete(loaded_id, prompt, max_tokens, timeout=max(180, max_tokens * 3))
                if last.get("decode_tps") is not None:
                    samples.append(float(last["decode_tps"]))
        except UnslothError as exc:
            status = "oom" if is_oom(exc.detail) else "error"
            run["steps"].append({"context": context, "status": status, "error": exc.detail[:300]})
            run["note"] = exc.detail[:300]
            log(f"{fmt_ctx(context)} {status}")
            break
        if not samples or last is None:
            run["steps"].append({"context": context, "status": "error", "error": "no decode"})
            run["note"] = "no decode"
            break
        decode = median(samples)
        run["steps"].append(
            {
                "context": context,
                "status": "measured",
                "decode_tps": round(decode, 3),
                "samples": [round(item, 3) for item in samples],
                "prefill_tps": last.get("prefill_tps"),
                "ttft_ms": last.get("ttft_ms"),
                "prompt_tokens": last.get("prompt_tokens"),
            }
        )
        if baseline is None:
            baseline = decode
            run["baseline_decode_tps"] = round(baseline, 3)
            log(f"{fmt_ctx(context)} {decode:.2f} t/s baseline")
            continue
        if decode < float(run["threshold"]) * baseline:
            run["note"] = f"below {float(run['threshold']):.0%} at {fmt_ctx(context)}"
            log(run["note"])
            break
        log(f"{fmt_ctx(context)} {decode:.2f} t/s")


def run_selected_benchmark(settings: dict) -> None:
    keys = [str(key) for key in (settings.get("benchmark_keys") or [])]
    runs = runs_for_keys(load_results()["runs"], keys)
    if not runs:
        set_job(status="error", phase="error", message="keine Zeile gewählt")
        return
    cfg = load_config()
    client = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "")
    try:
        for index, run in enumerate(runs, start=1):
            if stop_requested():
                set_job(status="cancelled", phase="cancelled", message="stopped", run=run)
                return
            set_job(
                status="running",
                phase="intelligence",
                message=f"Intelligenz {index}/{len(runs)} {setting_label(run)}",
                run=run,
            )
            score_intelligence(client, run)
            upsert_run(run)
        set_job(status="done", phase="done", message="Intelligenztest fertig", run=runs[-1])
    except Cancelled:
        set_job(status="cancelled", phase="cancelled", message="stopped")
    except Exception as exc:  # noqa: BLE001
        log(traceback.format_exc().strip())
        set_job(status="error", phase="error", message=str(exc)[:200])


def blank_run(model: str, variant: dict, threshold: float, max_tokens: int, repeats: int, load_contexts: bool, index: int) -> dict:
    run = {
        "id": f"{time.strftime('%Y%m%d-%H%M%S')}-{index}",
        "model": model,
        "started": now_iso(),
        "status": "running",
        "threshold": threshold,
        "max_tokens": max_tokens,
        "repeats": repeats,
        "load_contexts": load_contexts,
        "cache_type_kv": variant.get("cache_type_kv") or "",
        "steps": [],
        "max_fit": None,
        "baseline_decode_tps": None,
        "knee_context": None,
        "knee_decode_tps": None,
        "note": "",
        "engine": variant.get("engine"),
        "engine_name": variant.get("engine_name"),
        "engine_version": variant.get("engine_version") or "",
        "load_engine": variant.get("load_engine"),
        "speculative_type": variant.get("speculative_type"),
        "spec_draft_n_max": variant.get("spec_draft_n_max"),
        "gpu_memory_mode": variant.get("gpu_memory_mode") or "auto",
        "gpu_layers": variant.get("gpu_layers", -1),
        "n_cpu_moe": variant.get("n_cpu_moe") or 0,
    }
    run["key"] = variant_key(run)
    return run


def run_cloud(settings, client, model, engines, threshold, max_tokens, repeats, load_contexts, cache_type_kv, want_iq, steps) -> None:
    """Probe a few neighbors at 8k, then climb the context ladder only for the fastest."""
    hardware = read_hardware()
    given = clean_advice(settings.get("advice"), model)
    if given is None:
        text, sources = gather_sources(model, hardware)
        advice = advise_settings(model, hardware, text, {})
        if sources:
            advice["note"] += ". Quellen: " + ", ".join(sources)
    else:
        advice = given
    if cache_type_kv:
        advice["cache_type_kv"] = cache_type_kv
    log(advice.get("note") or "wolke")
    cands = cloud_candidates(advice, engines, weight_format(model))
    if not cands:
        raise UnslothError("no_engine", "keine passende Engine")
    if cache_type_kv:
        for cand in cands:
            cand["cache_type_kv"] = cache_type_kv
    probes: list[dict] = []
    for index, variant in enumerate(cands, start=1):
        if stop_requested():
            set_job(status="cancelled", phase="cancelled", message="stopped")
            return
        run = blank_run(model, variant, threshold, max_tokens, repeats, load_contexts, index)
        run["note"] = "Sonde"
        prefix = f"Sonde {index}/{len(cands)} {setting_label(run)}"
        set_job(status="running", phase="load", message=prefix, run=run)
        walk_ladder(client, run, [8192], max_tokens, repeats, run.get("cache_type_kv") or "", prefix)
        finish_variant(run)
        probes.append(run)
    ranked = [
        item for item in probes
        if isinstance(item.get("baseline_decode_tps"), (int, float)) and item["baseline_decode_tps"] > 0
    ]
    ranked.sort(key=lambda item: float(item["baseline_decode_tps"]), reverse=True)
    if stop_requested():
        set_job(status="cancelled", phase="cancelled", message="stopped", run=probes[-1] if probes else None)
        return
    if not ranked:
        last = probes[-1] if probes else None
        set_job(status="error", phase="error", message=(last or {}).get("note") or "keine Sonde", run=last)
        return
    best = ranked[0]
    if not load_contexts:
        message = f"schnellste {setting_label(best)} {best.get('baseline_decode_tps')} t/s"
        set_job(status="done", phase="done", message=message, run=best)
        return
    winner = blank_run(model, best, threshold, max_tokens, repeats, load_contexts, 9)
    prefix = f"Leiter {setting_label(winner)}"
    set_job(status="running", phase="load", message=prefix, run=winner)
    ladder = [int(step) for step in steps if int(step) in STEPS] or advice["steps"]
    walk_ladder(client, winner, ladder, max_tokens, repeats, winner.get("cache_type_kv") or "", prefix)
    winner["note"] = advice.get("note") or ""
    finish_variant(winner)
    if want_iq and not stop_requested() and winner.get("baseline_decode_tps"):
        score_intelligence(client, winner)
        upsert_run(winner)
    message = f"schnellste {setting_label(winner)} {winner.get('baseline_decode_tps')} t/s"
    iq = winner.get("intelligence") or {}
    if iq:
        message += f", Intelligenz {iq.get('correct')}/{iq.get('total')}"
    set_job(status="done", phase="done", message=message, run=winner)


def run_job(settings: dict) -> None:
    if settings.get("benchmark_keys"):
        run_selected_benchmark(settings)
        return
    model = str(settings.get("model") or "").strip()
    if not model:
        set_job(status="error", phase="error", message="kein Modell")
        return
    raw_steps = settings.get("steps") or [8192, 16384, 32768, 65536, 131072]
    steps = sorted({int(step) for step in raw_steps if int(step) >= 512})
    if not steps:
        set_job(status="error", phase="error", message="keine Stufen")
        return
    threshold = min(0.99, max(0.2, float(settings.get("threshold") or 0.5)))
    max_tokens = min(512, max(16, int(settings.get("max_tokens") or 128)))
    repeats = min(5, max(1, int(settings.get("repeats") or 2)))
    load_contexts = bool(settings.get("load_contexts", True))
    cache_type_kv = str(settings.get("cache_type_kv") or "")
    if cache_type_kv not in KV_CHOICES:
        cache_type_kv = ""
    modes = settings.get("modes") or ["off"]
    drafts = settings.get("drafts") if "drafts" in settings else [2, 4, 8]
    want_iq = bool(settings.get("intelligence"))
    cfg = load_config()
    client = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "")
    produced: list[dict] = []
    try:
        catalog: list = []
        try:
            catalog = client.engines()
        except UnslothError as exc:
            log(f"engines nicht lesbar: {exc.detail[:160]}")
        use, skip = classify_engines(catalog, model, client.llama_cpp_version())
        requested = settings.get("engines")
        if isinstance(requested, list):
            wanted = {str(item).lower() for item in requested}
            chosen = [eng for eng in use if str(eng.get("engine") or "").lower() in wanted]
            if not chosen:
                raise UnslothError("no_engine", "keine passende Engine")
            use = chosen
        for item in skip:
            log(f"skip engine {item.get('engine')}: {item.get('reason')}")
        variants = build_variants(list(modes), list(drafts or []), use, weight_format(model))
        if not variants:
            raise UnslothError("no_engine", "keine passende Engine")
        if settings.get("cloud"):
            run_cloud(
                settings, client, model, use, threshold, max_tokens, repeats,
                load_contexts, cache_type_kv, want_iq, steps,
            )
            return
        log("plan " + ", ".join(setting_label(item) for item in variants))
        for index, variant in enumerate(variants, start=1):
            if stop_requested():
                set_job(status="cancelled", phase="cancelled", message="stopped")
                return
            run = {
                "id": f"{time.strftime('%Y%m%d-%H%M%S')}-{index}",
                "model": model,
                "started": now_iso(),
                "status": "running",
                "threshold": threshold,
                "max_tokens": max_tokens,
                "repeats": repeats,
                "load_contexts": load_contexts,
                "cache_type_kv": cache_type_kv,
                "steps": [],
                "max_fit": None,
                "baseline_decode_tps": None,
                "knee_context": None,
                "knee_decode_tps": None,
                "note": "",
                "engine": variant["engine"],
                "engine_name": variant["engine_name"],
                "engine_version": variant.get("engine_version") or "",
                "load_engine": variant.get("load_engine"),
                "speculative_type": variant["speculative_type"],
                "spec_draft_n_max": variant["spec_draft_n_max"],
            }
            run["key"] = variant_key(run)
            prefix = f"{index}/{len(variants)} {setting_label(run)}"
            set_job(status="running", phase="load", message=prefix, run=run)
            if load_contexts:
                walk_ladder(client, run, steps, max_tokens, repeats, cache_type_kv, prefix)
            else:
                run["note"] = "ohne Neuladen"
                walk_ladder(client, run, steps[:1], max_tokens, repeats, cache_type_kv, prefix, reload=False)
            finish_variant(run)
            produced.append(run)
        if want_iq and not stop_requested():
            for run in fastest_runs(produced):
                score_intelligence(client, run)
                upsert_run(run)
        best = fastest_runs(produced)
        if best:
            top = best[0]
            message = f"schnellste {setting_label(top)} {top.get('baseline_decode_tps')} t/s"
            iq = top.get("intelligence") or {}
            if iq:
                message += f", Intelligenz {iq.get('correct')}/{iq.get('total')}"
        else:
            message = produced[-1].get("note") if produced else "fertig"
        set_job(status="done", phase="done", message=message or "fertig", run=produced[-1] if produced else None)
    except Cancelled:
        if produced:
            produced[-1]["status"] = "cancelled"
            finish_variant(produced[-1])
        set_job(status="cancelled", phase="cancelled", message="stopped", run=produced[-1] if produced else None)
    except UnslothError as exc:
        log(f"{exc.code}: {exc.detail[:300]}")
        set_job(status="error", phase="error", message=exc.detail[:200])
    except Exception as exc:  # noqa: BLE001
        log(traceback.format_exc().strip())
        set_job(status="error", phase="error", message=str(exc)[:200])


def _legacy_run_job(settings: dict) -> None:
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
        if path == "/auswertung":
            self._file(ROOT / "auswertung.html", "text/html; charset=utf-8")
            return
        if path == "/app.css":
            self._file(ROOT / "app.css", "text/css; charset=utf-8")
            return
        if path == "/app.js":
            self._file(ROOT / "app.js", "text/javascript; charset=utf-8")
            return
        if path == "/api/health":
            self._json({"ok": True, "version": VERSION, "port": PORT, "app": APP, "url": GITHUB_URL})
            return
        if path == "/api/update":
            self._json(update_status())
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
        if path == "/api/engines":
            self._engines()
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
        if path == "/api/settings/search":
            self._search_settings(payload)
            return
        if path == "/api/test/start":
            self._start(payload)
            return
        if path == "/api/benchmark/start":
            keys = payload.get("keys") or []
            if not isinstance(keys, list) or not keys:
                self._json({"error": "bad_request", "detail": "keys missing"}, 400)
                return
            self._start({"benchmark_keys": [str(key) for key in keys]})
            return
        if path == "/api/test/stop":
            request_stop()
            self._json({"ok": True})
            return
        if path == "/api/results/delete":
            self._delete(payload)
            return
        if path == "/api/update":
            self._apply_update()
            return
        self._json({"error": "not_found"}, 404)

    def _apply_update(self) -> None:
        if job_busy():
            self._json({"error": "busy"}, 409)
            return
        try:
            pull_main()
        except Exception:
            self._json({"error": "pull_failed"}, 502)
            return
        _UPDATE_CACHE.update(at=0.0, latest="", error="")
        self._json({"ok": True, "restarting": True, "version": VERSION})
        schedule_restart()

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

    def _engines(self) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        model = (query.get("model") or [""])[0]
        cfg = load_config()
        try:
            client = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "")
            catalog = client.engines()
            tag = client.llama_cpp_version()
        except UnslothError as exc:
            self._json({"error": exc.code, "detail": exc.detail, "use": [], "skip": []}, 502)
            return
        use, skip = classify_engines(catalog, model, tag)
        self._json({"ok": True, "format": weight_format(model), "use": use, "skip": skip})

    def _search_settings(self, payload: dict) -> None:
        model = str(payload.get("model") or "").strip()
        if not model:
            self._json({"error": "bad_request", "detail": "model missing"}, 400)
            return
        hardware = read_hardware()
        text, sources = gather_sources(model, hardware)
        llm: dict = {}
        if text and not job_busy():
            try:
                cfg = load_config()
                client = Unsloth(cfg.get("unsloth_url") or "", cfg.get("api_key") or "")
                llm = ask_loaded(client, hardware, text)
            except Exception:  # noqa: BLE001
                llm = {}
        advice = advise_settings(model, hardware, text, llm)
        if sources:
            advice["note"] += ". Quellen: " + ", ".join(sources)
        advice["sources"] = sources
        self._json(advice)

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
        key = str(payload.get("key") or "")
        data = load_results()

        def keep(run: dict) -> bool:
            if run_id and run.get("id") == run_id:
                return False
            if key and run.get("key") == key:
                return False
            return True

        data["runs"] = [run for run in data["runs"] if keep(run)]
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
    ThreadingHTTPServer.allow_reuse_address = True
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
    use, skip = classify_engines(
        [
            {"engine": "vllm", "name": "vLLM", "installed": False, "formats": ["safetensors"]},
            {"engine": "sglang", "name": "SGLang", "installed": False, "formats": ["safetensors"]},
            {"engine": "strata", "name": "Strata", "installed": True, "formats": ["gguf"], "installed_version": "0.2.28", "current": True},
            {"engine": "tabbyapi", "name": "ExLlamaV3", "installed": False, "formats": ["exl3", "safetensors"]},
        ],
        "freak/Cyber-GGUF:Q6_K",
        "b13146",
    )
    assert [item["engine"] for item in use] == ["llama.cpp", "strata"], use
    assert {item["engine"] for item in skip} == {"vllm", "sglang", "tabbyapi"}
    assert all(item["reason"] == "not_installed" for item in skip)
    variants = build_variants(["off", "mtp"], [2, 4], use, "gguf")
    assert [(item["engine"], item["speculative_type"], item["spec_draft_n_max"], item["load_engine"]) for item in variants] == [
        ("llama.cpp", "off", None, "auto"),
        ("llama.cpp", "mtp", 2, "auto"),
        ("llama.cpp", "mtp", 4, "auto"),
        ("strata", "off", None, "strata"),
        ("strata", "mtp", 2, "strata"),
        ("strata", "mtp", 4, "strata"),
    ]
    assert variants[0]["engine_version"] == "b13146"
    assert variants[3]["engine_version"] == "0.2.28"
    assert setting_label(variants[0]) == "llama.cpp b13146 · off"
    assert setting_label(variants[3]) == "Strata 0.2.28 · off"
    safe_use, safe_skip = classify_engines(
        [
            {"engine": "vllm", "name": "vLLM", "installed": True, "formats": ["safetensors"]},
            {"engine": "strata", "name": "Strata", "installed": True, "formats": ["gguf"]},
        ],
        "org/model",
    )
    assert [item["engine"] for item in safe_use] == ["vllm"]
    assert safe_skip[0]["reason"] == "format"
    assert len(build_variants(["off", "mtp"], [2, 4], safe_use, "safetensors")) == 1
    assert answer_ok("The answer is 323.", ["323"])
    assert not answer_ok("3230", ["323"])
    picked = fastest_runs(
        [
            {"baseline_decode_tps": 40, "status": "done", "key": "a"},
            {"baseline_decode_tps": 39.5, "status": "done", "key": "b"},
            {"baseline_decode_tps": 20, "status": "done", "key": "c"},
        ]
    )
    assert [item["key"] for item in picked] == ["a", "b"]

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
        assert run["max_fit"] == 32768, run
        assert run["knee_context"] == 8192, run
        statuses = {step["context"]: step["status"] for step in run["steps"]}
        assert statuses[8192] == "ok", statuses
        assert statuses[32768] == "below", statuses
        assert 65536 not in statuses, statuses
        assert 262144 not in statuses, statuses
        assert run["status"] == "done", run["status"]
        assert run["speculative_type"] == "off"
        assert "intelligence" not in run
        first_id = run["id"]
        upsert_run({**run, "note": "replaced", "baseline_decode_tps": 41})
        again = load_results()["runs"]
        assert len(again) == 1, again
        assert again[0]["id"] == first_id
        assert again[0]["note"] == "replaced"
    finally:
        ROOT = old
        httpd.shutdown()
    assert parse_version("1.2.2") == (1, 2, 2)
    assert parse_version("1.10.0") > parse_version("1.2.2")
    assert not (parse_version("1.2.2") > parse_version("1.2.2"))
    card = "Recommended context length: 32k. KV cache q8_0. MTP draft tokens 2. num_hidden_layers: 40. 40 moe layers."
    parsed = parse_settings_text(card)
    assert parsed["context"] == 32768, parsed
    assert parsed["cache_type_kv"] == "q8_0"
    assert parsed["speculative_type"] == "mtp"
    assert parsed["draft"] == 2
    assert parsed["n_layers"] == 40 and parsed["n_moe_layers"] == 40
    hw = {"gpu": "RTX", "vram_mib": 12282, "ram_mib": 65536}
    advice = advise_settings("org/Foo-35B-GGUF:Q6_K", hw, card, {})
    assert advice["placement"]["gpu_memory_mode"] == "manual", advice["placement"]
    assert advice["placement"]["n_cpu_moe"] > 0
    assert advice["steps"] == [8192, 16384, 32768, 65536], advice["steps"]
    assert 262144 not in advice["steps"]
    assert fit_placement(12282, 4.2, 32, 0)["gpu_memory_mode"] == "auto"
    weight = estimate_weight_gib("org/Foo-35B-GGUF:Q6_K")
    assert weight and 25 < weight < 32, weight
    assert estimate_weight_gib("org/Foo-30B-A3B-GGUF:Q4_K_M") > 10
    cands = cloud_candidates(advice, [{"engine": "llama.cpp", "name": "llama.cpp", "version": "b1"}], "gguf")
    assert 2 <= len(cands) <= 4, len(cands)
    assert any(item["speculative_type"] == "off" for item in cands)
    assert any(item["gpu_memory_mode"] == "auto" for item in cands)
    manual = next(item for item in cands if item["gpu_memory_mode"] == "manual")
    auto = next(item for item in cands if item["gpu_memory_mode"] == "auto")
    assert variant_key({**manual, "model": "org/Foo-35B-GGUF:Q6_K"}) != variant_key({
        **auto, "model": "org/Foo-35B-GGUF:Q6_K",
        "speculative_type": manual["speculative_type"],
        "spec_draft_n_max": manual["spec_draft_n_max"],
    })
    assert clean_advice(
        {"model": "org/Foo", "steps": [262144, 8192], "placement": {"gpu_memory_mode": "manual", "gpu_layers": 999, "n_cpu_moe": 1}},
        "org/Foo",
    )["placement"]["gpu_memory_mode"] == "auto"
    kept = clean_advice({"model": "org/Foo", "steps": [262144, 8192], "speculative_type": "mtp", "draft": 2}, "org/Foo")
    assert kept["steps"] == [8192]
    assert parse_llm_json('{"context": 8192, "n_layers": 32, "n_moe_layers": null}')["n_layers"] == 32
    print("self-test ok")
    return 0


def main() -> int:
    if "--self-test" in sys.argv:
        return self_test()
    serve()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
