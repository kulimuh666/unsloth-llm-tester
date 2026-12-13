const I18N = {
  de: {
    tagline: "Kein eigenes Modell. Sucht die schnellste Engine- und MTP-Einstellung.",
    navTest: "Test",
    navEval: "Auswertung",
    connect: "Unsloth",
    url: "Adresse",
    key: "API-Key (voll, zum Laden)",
    save: "Speichern",
    refresh: "Modelle",
    setup: "Test",
    model: "Modell",
    modelManual: "oder Modell-ID",
    threshold: "Schwelle in % der 8k-Decode-Rate",
    kv: "KV-Cache beim Laden",
    loadContexts: "Kontexte laden (voller Key, ein Modell im Speicher)",
    start: "Test starten",
  search: "Einstellungen suchen",
  full: "voller Test",
  searching: "suche Karte, Web und Hardware…",
    stop: "Stopp",
    live: "Lauf",
    results: "Vergleich",
    helpTitle: "Hilfe",
    noModel: "kein Modell gewählt",
    saved: "gespeichert",
    unreachable: "Unsloth nicht erreichbar",
    empty: "noch keine Läufe",
    warn: "256k/512k können den PC per Speichermangel neu starten.",
    knee: "Knie",
    baseline: "Basis",
    status: "Status",
    del: "löschen",
    enginesTitle: "Engines",
    modesTitle: "MTP",
    draftsTitle: "n_draft",
    modeOff: "ohne MTP",
    bench: "Intelligenz für Auswahl",
    benchNote: "Automatisch nur die schnellste Einstellung. Weitere Zeilen unten anhaken.",
    chart: "Diagramm",
    iq: "IQ",
    setting: "Einstellung",
    skipped: "übersprungen",
    notInstalled: "nicht installiert",
    wrongFormat: "falsches Format",
    updateChecking: "prüfe Updates …",
    upToDate: "aktuell",
    updateOffer: "Update {version}",
    updateBtn: "Update",
    updateFailed: "Update-Prüfung fehlgeschlagen",
    updateBusy: "Test läuft noch",
    updateWorking: "aktualisiere …",
    updateRestart: "neu gestartet"
  },
  en: {
    tagline: "No model of its own. Finds the fastest engine and MTP setting.",
    navTest: "Test",
    navEval: "Results",
    connect: "Unsloth",
    url: "Address",
    key: "API key (full, required to load)",
    save: "Save",
    refresh: "Models",
    setup: "Test",
    model: "Model",
    modelManual: "or model id",
    threshold: "Threshold, % of 8k decode rate",
    kv: "KV cache when loading",
    loadContexts: "Load contexts (full key, one model in memory)",
    start: "Start test",
    search: "Find settings",
    full: "full test",
    searching: "reading the card, the web and this PC…",
    stop: "Stop",
    live: "Run",
    results: "Comparison",
    helpTitle: "Help",
    noModel: "no model selected",
    saved: "saved",
    unreachable: "Unsloth is not reachable",
    empty: "no runs yet",
    warn: "256k/512k can hard-reboot this PC if they do not fit.",
    knee: "Knee",
    baseline: "Baseline",
    status: "Status",
    del: "delete",
    enginesTitle: "Engines",
    modesTitle: "MTP",
    draftsTitle: "n_draft",
    modeOff: "no MTP",
    bench: "Intelligence for selection",
    benchNote: "Automatic only for the fastest setting. Tick more rows below.",
    chart: "Chart",
    iq: "IQ",
    setting: "Setting",
    skipped: "skipped",
    notInstalled: "not installed",
    wrongFormat: "wrong format",
    updateChecking: "checking for updates …",
    upToDate: "up to date",
    updateOffer: "Update {version}",
    updateBtn: "Update",
    updateFailed: "update check failed",
    updateBusy: "a test is still running",
    updateWorking: "updating …",
    updateRestart: "restarted"
  }
};
const STEP_ORDER = [8192, 16384, 32768, 65536, 131072, 262144, 524288];
const STEP_ON = new Set([8192, 16384, 32768, 65536, 131072]);
let LANG = "de";
let LABELS = {};
let foundAdvice = null;
let pollTimer = null;

function el(id) { return document.getElementById(id); }
function t(key) { return (I18N[LANG] && I18N[LANG][key]) || key; }
function on(id, event, fn) {
  const node = el(id);
  if (node) node.addEventListener(event, fn);
}

function applyLang() {
  document.documentElement.lang = LANG;
  document.querySelectorAll("[data-i18n]").forEach((node) => {
    node.textContent = t(node.getAttribute("data-i18n"));
  });
  const de = el("lang-de");
  const en = el("lang-en");
  if (de) de.setAttribute("aria-pressed", LANG === "de" ? "true" : "false");
  if (en) en.setAttribute("aria-pressed", LANG === "en" ? "true" : "false");
  const helpDe = el("help-de");
  const helpEn = el("help-en");
  if (helpDe) helpDe.hidden = LANG !== "de";
  if (helpEn) helpEn.hidden = LANG !== "en";
  oomWarn();
}

function fmtCtx(n) { return LABELS[String(n)] || String(n); }

function oomWarn() {
  const warn = el("oom-warn");
  if (!warn) return;
  const big = [...document.querySelectorAll("#steps input:checked")].some((node) => Number(node.value) >= 262144);
  warn.textContent = big ? t("warn") : "";
}

function fullTest() {
  const box = el("full");
  return !!(box && box.checked);
}

function selectedModel() {
  const manual = el("model-manual");
  if (manual && manual.value.trim()) return manual.value.trim();
  const model = el("model");
  return model ? (model.value || "") : "";
}

async function api(path, opts) {
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const err = new Error(data.detail || data.error || res.statusText);
    err.payload = data;
    throw err;
  }
  return data;
}

async function saveConfig(extra) {
  const body = Object.assign({ language: LANG }, extra || {});
  const url = el("url");
  const key = el("key");
  if (url) body.unsloth_url = url.value.trim();
  if (key) body.api_key = key.value;
  await api("/api/config", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  const status = el("conn-status");
  if (status) status.textContent = t("saved");
}

async function refreshModels() {
  const status = el("conn-status");
  if (!status) return;
  try {
    await saveConfig();
    const data = await api("/api/models");
    const sel = el("model");
    const current = sel.value;
    sel.replaceChildren();
    (data.models || []).forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.id + (m.loaded ? "  · loaded" : "");
      sel.appendChild(opt);
    });
    if (current) sel.value = current;
    const loaded = (data.models || []).filter((m) => m.loaded).length;
    status.textContent = (data.models || []).length + " models, " + loaded + " loaded";
    await loadEngines();
  } catch (err) {
    status.textContent = t("unreachable") + (err.message ? " — " + err.message : "");
  }
}

function buildSteps(labels) {
  const box = el("steps");
  if (!box) return;
  LABELS = labels || {};
  box.replaceChildren();
  STEP_ORDER.forEach((n) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = String(n);
    input.checked = STEP_ON.has(n);
    input.addEventListener("change", oomWarn);
    label.appendChild(input);
    label.appendChild(document.createTextNode(" " + (LABELS[String(n)] || n)));
    box.appendChild(label);
  });
  oomWarn();
}

function checkedValues(id) {
  return [...document.querySelectorAll("#" + id + " input:checked")].map((node) => node.value);
}

function settingText(run) {
  const spec = run.speculative_type || "off";
  const draftModes = { mtp: 1, "mtp+ngram": 1, dspark: 1, dflash: 1 };
  const mode = draftModes[spec] && run.spec_draft_n_max ? spec + " n=" + run.spec_draft_n_max : spec;
  const version = run.engine_version ? " " + run.engine_version : "";
  let text = (run.engine_name || run.engine || "auto") + version + " · " + mode;
  if (run.gpu_memory_mode === "manual" && Number(run.gpu_layers) >= 0) {
    text += " · gpu " + run.gpu_layers;
    if (run.n_cpu_moe) text += " · moe " + run.n_cpu_moe;
  }
  return text;
}

function chartSet() {
  const raw = localStorage.getItem("unsloth-chart");
  if (raw == null) return null;
  try { return new Set(JSON.parse(raw)); } catch (err) { return new Set(); }
}

function rowOnChart(run) {
  const set = chartSet();
  if (set == null) return true;
  return set.has(run.key || run.id);
}

async function loadEngines() {
  const box = el("engines");
  const skip = el("engine-skip");
  if (!box || !skip) return;
  const model = selectedModel();
  box.replaceChildren();
  skip.textContent = "";
  if (!model) return;
  const data = await api("/api/engines?model=" + encodeURIComponent(model));
  (data.use || []).forEach((eng) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = eng.engine;
    input.checked = true;
    label.appendChild(input);
    const version = eng.version ? " " + eng.version : "";
    const mark = eng.current ? " · Standard" : "";
    label.appendChild(document.createTextNode(" " + (eng.name || eng.engine) + version + mark));
    box.appendChild(label);
  });
  const reasons = { not_installed: t("notInstalled"), format: t("wrongFormat") };
  const lines = (data.skip || []).map((eng) => (eng.name || eng.engine) + " (" + (reasons[eng.reason] || eng.reason) + ")");
  skip.textContent = lines.length ? t("skipped") + ": " + lines.join(", ") : "";
}

function drawChart(runs) {
  const canvas = el("chart");
  const empty = el("chart-empty");
  const wrap = el("chart-wrap");
  if (!canvas || !wrap) return;
  const shown = runs.filter(rowOnChart);
  const series = shown.map((run) => ({
    label: settingText(run),
    points: (run.steps || []).filter((step) => step.decode_tps != null && (step.status === "ok" || step.status === "below" || step.status === "measured"))
      .map((step) => ({ x: step.context, y: step.decode_tps }))
  })).filter((item) => item.points.length);
  const css = getComputedStyle(document.body);
  const w = Math.max(320, wrap.clientWidth || 640);
  const h = 260;
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  canvas.style.width = w + "px";
  canvas.style.height = h + "px";
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  if (!series.length) {
    if (empty) empty.textContent = runs.length ? t("chart") : "";
    return;
  }
  if (empty) empty.textContent = "";
  const pad = { l: 44, r: 12, t: 28, b: 28 };
  const xs = series.flatMap((item) => item.points.map((p) => p.x));
  const ys = series.flatMap((item) => item.points.map((p) => p.y));
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const maxY = Math.max(...ys) * 1.1 || 1;
  const xOf = (x) => pad.l + (maxX === minX ? (w - pad.l - pad.r) / 2 : (x - minX) / (maxX - minX) * (w - pad.l - pad.r));
  const yOf = (y) => h - pad.b - (y / maxY) * (h - pad.t - pad.b);
  g.strokeStyle = css.getPropertyValue("--line").trim() || "#2a3140";
  g.fillStyle = css.getPropertyValue("--muted").trim() || "#9aa3b2";
  g.font = "11px Segoe UI, sans-serif";
  g.beginPath();
  g.moveTo(pad.l, pad.t);
  g.lineTo(pad.l, h - pad.b);
  g.lineTo(w - pad.r, h - pad.b);
  g.stroke();
  g.fillText("0", 8, h - pad.b);
  g.fillText(String(Math.round(maxY)), 4, pad.t + 8);
  const colors = ["#7aa2ff", "#7fd99a", "#e6c07b", "#f07178", "#c9a0dc", "#7fdbda"];
  series.forEach((item, index) => {
    g.strokeStyle = colors[index % colors.length];
    g.fillStyle = g.strokeStyle;
    g.beginPath();
    item.points.forEach((point, i) => {
      const x = xOf(point.x);
      const y = yOf(point.y);
      if (i === 0) g.moveTo(x, y); else g.lineTo(x, y);
    });
    g.stroke();
    item.points.forEach((point) => {
      g.beginPath();
      g.arc(xOf(point.x), yOf(point.y), 3, 0, Math.PI * 2);
      g.fill();
    });
    g.fillText(item.label, pad.l + (index % 4) * 160, 16 + Math.floor(index / 4) * 14);
  });
  const contexts = [...new Set(xs)].sort((a, b) => a - b);
  g.fillStyle = css.getPropertyValue("--muted").trim() || "#9aa3b2";
  contexts.forEach((ctx) => g.fillText(fmtCtx(ctx), xOf(ctx) - 10, h - 8));
}

function renderResults(data) {
  const wrap = el("table-wrap");
  if (!wrap) return;
  const runs = (data && data.runs) || [];
  drawChart(runs);
  if (!runs.length) {
    wrap.textContent = "";
    const p = document.createElement("p");
    p.className = "muted";
    p.textContent = t("empty");
    wrap.appendChild(p);
    return;
  }
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const hr = document.createElement("tr");
  [t("chart"), t("iq"), t("setting"), "Model", t("knee"), t("baseline"), "IQ"].concat(STEP_ORDER.map(fmtCtx)).concat([t("status"), ""]).forEach((name) => {
    const th = document.createElement("th");
    th.textContent = name;
    hr.appendChild(th);
  });
  thead.appendChild(hr);
  table.appendChild(thead);
  const tbody = document.createElement("tbody");
  runs.forEach((run) => {
    const byCtx = {};
    (run.steps || []).forEach((s) => { byCtx[s.context] = s; });
    const tr = document.createElement("tr");
    function cell(text, cls) {
      const td = document.createElement("td");
      td.textContent = text;
      if (cls) td.className = cls;
      tr.appendChild(td);
    }
    function boxCell(kind) {
      const td = document.createElement("td");
      const input = document.createElement("input");
      input.type = "checkbox";
      input.dataset.kind = kind;
      input.dataset.key = run.key || run.id || "";
      if (kind === "chart") input.checked = rowOnChart(run);
      input.addEventListener("change", () => {
        if (kind !== "chart") return;
        const set = chartSet() || new Set(runs.map((item) => item.key || item.id));
        const key = run.key || run.id;
        if (input.checked) set.add(key); else set.delete(key);
        localStorage.setItem("unsloth-chart", JSON.stringify([...set]));
        drawChart(runs);
      });
      td.appendChild(input);
      tr.appendChild(td);
    }
    boxCell("chart");
    boxCell("iq");
    cell(settingText(run));
    cell(run.model || "");
    cell(run.knee_context ? fmtCtx(run.knee_context) : "–");
    cell(run.baseline_decode_tps != null ? String(run.baseline_decode_tps) : "–");
    const iq = run.intelligence;
    cell(iq && iq.total ? iq.correct + "/" + iq.total : "–");
    STEP_ORDER.forEach((n) => {
      const s = byCtx[n];
      if (!s || s.decode_tps == null) cell(s ? s.status : "–", "muted");
      else cell(String(s.decode_tps), s.status === "ok" ? "ok" : (s.status === "below" ? "below" : ""));
    });
    cell(run.status || "");
    const td = document.createElement("td");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = t("del");
    btn.addEventListener("click", async () => {
      await api("/api/results/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: run.id, key: run.key || "" })
      });
      loadResults();
    });
    td.appendChild(btn);
    tr.appendChild(td);
    tbody.appendChild(tr);
  });
  table.appendChild(tbody);
  wrap.textContent = "";
  wrap.appendChild(table);
}

async function loadResults() {
  if (!el("table-wrap")) return;
  try { renderResults(await api("/api/results")); } catch (err) { /* keep the last table */ }
}

function showRun(job) {
  const run = job.run || {};
  const knee = el("knee");
  if (knee) {
    knee.textContent = run.knee_context
      ? t("knee") + ": " + fmtCtx(run.knee_context) + (run.baseline_decode_tps != null ? "   " + t("baseline") + " " + run.baseline_decode_tps + " t/s" : "")
      : "";
  }
  const progress = el("progress");
  if (progress) progress.textContent = [job.status, job.phase, job.message].filter(Boolean).join("  ·  ");
  const log = el("log");
  if (log) log.textContent = (job.log || []).join("\n");
  const running = job.status === "running" || job.status === "stopping";
  const start = el("start");
  const stop = el("stop");
  const bench = el("bench");
  if (start) start.disabled = running;
  if (stop) stop.disabled = !running;
  const search = el("search");
  if (search) search.disabled = running;
  if (bench) bench.disabled = running;
}

async function poll() {
  try {
    const job = await api("/api/test/status");
    showRun(job);
    if (job.status === "running" || job.status === "stopping") {
      pollTimer = setTimeout(poll, 1000);
    } else {
      loadResults();
    }
  } catch (err) {
    pollTimer = setTimeout(poll, 2000);
  }
}

async function searchSettings() {
  const model = selectedModel();
  const box = el("advice");
  if (!model) {
    if (box) box.textContent = t("noModel");
    return;
  }
  if (box) box.textContent = t("searching");
  const advice = await api("/api/settings/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model }),
  });
  advice.model = model;
  foundAdvice = advice;
  if (box) box.textContent = advice.note || "";
}

async function startTest() {
  const model = selectedModel();
  if (!model) {
    const status = el("conn-status");
    if (status) status.textContent = t("noModel");
    return;
  }
  const steps = [...document.querySelectorAll("#steps input:checked")].map((node) => Number(node.value));
  await saveConfig();
  await api("/api/test/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      steps,
      threshold: Number(el("threshold").value) / 100,
      max_tokens: 128,
      repeats: 2,
      load_contexts: el("load-contexts").checked,
      cache_type_kv: el("kv").value,
      modes: checkedValues("modes"),
      drafts: checkedValues("drafts").map(Number),
      engines: document.querySelector("#engines input") ? checkedValues("engines") : undefined,
      intelligence: true,
      cloud: !fullTest(),
      advice: (!fullTest() && foundAdvice && foundAdvice.model === model) ? foundAdvice : null,
      }),
  });
  if (pollTimer) clearTimeout(pollTimer);
  poll();
}

async function checkUpdate() {
  const note = el("update-note");
  const button = el("update");
  if (note) note.textContent = t("updateChecking");
  try {
    const data = await api("/api/update");
    const shown = el("app-ver");
    if (shown && data.version) shown.textContent = "v" + data.version;
    const link = el("github");
    if (link && data.url) link.href = data.url;
    if (data.update) {
      if (note) note.textContent = t("updateOffer").replace("{version}", data.latest || "");
      if (button) button.hidden = false;
    } else if (data.error) {
      if (note) note.textContent = t("updateFailed");
      if (button) button.hidden = true;
    } else {
      if (note) note.textContent = t("upToDate");
      if (button) button.hidden = true;
    }
  } catch (err) {
    if (note) note.textContent = t("updateFailed");
  }
}

async function init() {
  const health = await api("/api/health");
  const ver = el("ver");
  if (ver) ver.textContent = health.version || "";
  const bar = el("app-ver");
  if (bar) bar.textContent = "v" + (health.version || "");
  const cfg = await api("/api/config");
  LANG = cfg.language === "en" ? "en" : "de";
  LABELS = cfg.step_labels || {};
  if (el("url")) {
    el("url").value = cfg.unsloth_url || "http://127.0.0.1:8888";
    el("key").value = cfg.api_key || "";
    buildSteps(cfg.step_labels);
    applyLang();
    await refreshModels();
  } else {
    applyLang();
  }
  await loadResults();
  poll();
  checkUpdate();
}

on("update", "click", async () => {
  const note = el("update-note");
  const button = el("update");
  if (button) button.disabled = true;
  if (note) note.textContent = t("updateWorking");
  try {
    await api("/api/update", { method: "POST" });
    if (note) note.textContent = t("updateRestart");
    setTimeout(() => location.reload(), 2500);
  } catch (err) {
    if (button) button.disabled = false;
    const busy = err.payload && err.payload.error === "busy";
    if (note) note.textContent = busy ? t("updateBusy") : t("updateFailed");
  }
});
on("lang-de", "click", () => { LANG = "de"; applyLang(); saveConfig().catch(() => {}); });
on("lang-en", "click", () => { LANG = "en"; applyLang(); saveConfig().catch(() => {}); });
on("save", "click", () => saveConfig().catch((err) => {
  const status = el("conn-status");
  if (status) status.textContent = err.message;
}));
on("refresh", "click", refreshModels);
on("start", "click", () => startTest().catch((err) => {
  const progress = el("progress");
  if (progress) progress.textContent = err.message;
}));
on("search", "click", () => searchSettings().catch((err) => {
  const box = el("advice");
  if (box) box.textContent = err.message;
}));
on("stop", "click", () => api("/api/test/stop", { method: "POST" }).catch(() => {}));
on("model", "change", () => { foundAdvice = null; const box = el("advice"); if (box) box.textContent = ""; loadEngines().catch(() => {}); });
on("model-manual", "change", () => { foundAdvice = null; const box = el("advice"); if (box) box.textContent = ""; loadEngines().catch(() => {}); });
on("bench", "click", async () => {
  const keys = [...document.querySelectorAll("#table-wrap input[data-kind='iq']:checked")].map((node) => node.dataset.key).filter(Boolean);
  const status = el("bench-status");
  if (!keys.length) {
    if (status) status.textContent = t("benchNote");
    return;
  }
  if (status) status.textContent = "";
  await api("/api/benchmark/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ keys })
  });
  if (pollTimer) clearTimeout(pollTimer);
  poll();
});
init().catch((err) => {
  const status = el("conn-status") || el("bench-status");
  if (status) status.textContent = err.message;
});

function openNamed(url, name, features) {
  const win = window.open(url, name, features || "");
  if (win) win.focus();
  return win;
}

document.querySelectorAll("nav a").forEach((a) => {
  a.addEventListener("click", (event) => {
    const href = a.getAttribute("href");
    event.preventDefault();
    if (href === "/auswertung") {
      const win = openNamed("/auswertung", "unsloth-auswertung", "width=1200,height=900");
      if (!win) location.href = "/auswertung";
      return;
    }
    const win = openNamed("/", "unsloth-test");
    if (!win) location.href = "/";
  });
});

window.name = location.pathname === "/auswertung" ? "unsloth-auswertung" : "unsloth-test";
