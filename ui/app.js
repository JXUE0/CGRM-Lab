// CGRM-Lab v0.3 — Pure-Rust Tauri v2 Spatial Scientific Blackboard & Studio Frontend
// Security rule: NEVER pass untrusted LLM text into innerHTML. Always use createElement + textContent
// and KaTeX with { throwOnError: false, trust: false }.

const tauriCore = window.__TAURI__?.core;
const tauriEvent = window.__TAURI__?.event;

async function invokeCmd(cmd, args = {}) {
  if (!tauriCore?.invoke) {
    throw new Error("Tauri IPC bridge is unavailable.");
  }
  return tauriCore.invoke(cmd, args);
}

// ---------------------------------------------------------------------------
// Application State
// ---------------------------------------------------------------------------

const state = {
  version: "0.3.0",
  view: "board", // "board" | "chat"
  config: null,
  sessions: [],
  activeSessionId: null,
  presets: [],
  board: { nodes: [], edges: [] },
  customNodePos: {}, // { [sessionId]: { [nodeId]: { x, y } } }
  canvasCache: new Map(), // key -> { data_url, sha256, render_ms }
  discoveredModels: [],
  conn: { state: "probing", latencyMs: 0, error: "" },
  proxyRunning: false,
  proxyStats: { calls: 0, active: 0, prompt: 0, comp: 0, total: 0, kernelMs: 0, canvasMs: 0 },
  running: false,
  compareMode: false,
  cardContext: null, // { title, snippet }
  live: {
    prompt: "",
    status: "",
    steps: [],
    thinking: "",
    delta: "",
    compareOff: "",
    compareOn: "",
    math: null,
    canvas: null,
    figure: null,
    startedAt: 0,
    timerId: null,
  },
  panX: 30,
  panY: 20,
  zoom: 0.96,
};

// ---------------------------------------------------------------------------
// DOM Refs
// ---------------------------------------------------------------------------

const el = (id) => document.getElementById(id);

const dom = {
  versionTag: el("versionTag"),
  tabBoard: el("tabBoard"),
  tabChat: el("tabChat"),
  btnToggleSidebar: el("btnToggleSidebar"),
  btnToggleInspector: el("btnToggleInspector"),
  btnTheme: el("btnTheme"),
  themeIconSun: el("themeIconSun"),
  themeIconMoon: el("themeIconMoon"),
  pillSandbox: el("pillSandbox"),
  pillEndpoint: el("pillEndpoint"),
  endpointDot: el("endpointDot"),
  endpointPillText: el("endpointPillText"),

  leftSidebar: el("leftSidebar"),
  btnNewSession: el("btnNewSession"),
  sideConnDot: el("sideConnDot"),
  sideConnSummary: el("sideConnSummary"),
  sideConnHost: el("sideConnHost"),
  btnSideConfig: el("btnSideConfig"),
  btnSideRefresh: el("btnSideRefresh"),
  btnSidePerms: el("btnSidePerms"),
  sessionList: el("sessionList"),

  boardView: el("boardView"),
  boardViewport: el("boardViewport"),
  boardWorld: el("boardWorld"),
  boardEdgeGroup: el("boardEdgeGroup"),
  boardNodes: el("boardNodes"),
  boardEmpty: el("boardEmpty"),
  presetGrid: el("presetGrid"),
  boardLiveCard: el("boardLiveCard"),
  btnZoomOut: el("btnZoomOut"),
  btnZoomIn: el("btnZoomIn"),
  zoomReadout: el("zoomReadout"),
  btnBoardFit: el("btnBoardFit"),
  btnBoardReset: el("btnBoardReset"),
  btnBoardClear: el("btnBoardClear"),

  chatView: el("chatView"),
  chatScroll: el("chatScroll"),
  chatThread: el("chatThread"),
  chatLiveCard: el("chatLiveCard"),

  composerStatusLine: el("composerStatusLine"),
  cardContextChip: el("cardContextChip"),
  promptInput: el("promptInput"),
  btnCompSandbox: el("btnCompSandbox"),
  btnCompSci: el("btnCompSci"),
  btnCompCanvas: el("btnCompCanvas"),
  btnCompMode: el("btnCompMode"),
  modelSelect: el("modelSelect"),
  btnCompare: el("btnCompare"),
  btnSend: el("btnSend"),
  btnSendLabel: el("btnSendLabel"),

  rightInspector: el("rightInspector"),
  chkSci: el("chkSci"),
  chkCanvas: el("chkCanvas"),
  inspActiveTools: el("inspActiveTools"),
  telUiTurns: el("telUiTurns"),
  telProxyCalls: el("telProxyCalls"),
  telPromptTok: el("telPromptTok"),
  telCompTok: el("telCompTok"),
  telTotalTok: el("telTotalTok"),
  telKernelMs: el("telKernelMs"),
  telCanvasMs: el("telCanvasMs"),
  inputProxyPort: el("inputProxyPort"),
  btnProxyToggle: el("btnProxyToggle"),
  proxyUrlBadge: el("proxyUrlBadge"),

  modalEndpoint: el("modalEndpoint"),
  epBaseUrl: el("epBaseUrl"),
  epModel: el("epModel"),
  epDiscoveredWrap: el("epDiscoveredWrap"),
  epDiscoveredChips: el("epDiscoveredChips"),
  epApiKey: el("epApiKey"),
  epRememberKey: el("epRememberKey"),
  epTemp: el("epTemp"),
  epTempVal: el("epTempVal"),
  epProbeStatus: el("epProbeStatus"),
  btnEpProbe: el("btnEpProbe"),
  btnEpSave: el("btnEpSave"),

  modalSandbox: el("modalSandbox"),
  modalActiveTools: el("modalActiveTools"),
  toastStack: el("toastStack"),
};

// ---------------------------------------------------------------------------
// Safe Helpers & Formatters
// ---------------------------------------------------------------------------

function showToast(message, isError = false) {
  const t = document.createElement("div");
  t.className = isError ? "toast error" : "toast";
  t.textContent = message;
  dom.toastStack.appendChild(t);
  setTimeout(() => t.remove(), 3800);
}

function activeSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0] || null;
}

function endpointHostLabel(baseUrl) {
  try {
    const u = new URL(baseUrl);
    if (u.port === "1337") return "Foundry Local (:1337)";
    if (u.port === "11434") return "Ollama (:11434)";
    if (u.port === "8080") return "llama.cpp (:8080)";
    if (u.hostname.includes("opencode.ai")) return "OpenCode Zen";
    return u.host;
  } catch {
    return baseUrl || "Unconfigured";
  }
}

function extractCardSnippet(node) {
  if (node.kind === "verified_math" && node.verified_math) {
    const lines = (node.results || []).flatMap((c) => resultLines(c.code, c.result));
    const fmt = formatVerifiedMathSummary(node.verified_math);
    return (lines.length ? lines : [fmt.primary, ...fmt.details]).join(" | ").slice(0, 900);
  }
  if (node.kind === "figure" && node.figure) {
    return `Plot: ${node.figure[node.figure.length - 1].code}`;
  }
  if (node.kind === "equation" && node.equations?.length) {
    return node.equations.join(" ; ");
  }
  if (node.kind === "steps" && node.items?.length) {
    return node.items.slice(0, 8).join("\n");
  }
  if (node.kind === "diagram" && node.canvas_code) {
    return `CGRM-Canvas shader: ${node.canvas_code.slice(0, 260)}`;
  }
  return (node.body || node.title || "").slice(0, 420);
}

function setCardContext(node) {
  if (!node) {
    state.cardContext = null;
    dom.cardContextChip.classList.add("hidden");
    dom.cardContextChip.textContent = "";
    dom.promptInput.placeholder =
      "Ask a physics/math question, request a labeled diagram or schematic, or chat normally... (Enter to send, Shift+Enter newline)";
    return;
  }
  state.cardContext = {
    title: node.title,
    snippet: extractCardSnippet(node),
  };
  dom.cardContextChip.textContent = "";
  const lbl = document.createElement("span");
  lbl.textContent = `Asking about card: ${node.title}`;
  const closeBtn = document.createElement("button");
  closeBtn.type = "button";
  closeBtn.className = "context-chip-close";
  closeBtn.title = "Clear card context";
  closeBtn.textContent = "×";
  closeBtn.addEventListener("click", () => setCardContext(null));
  dom.cardContextChip.appendChild(lbl);
  dom.cardContextChip.appendChild(closeBtn);
  dom.cardContextChip.classList.remove("hidden");
  dom.promptInput.placeholder = `Ask a follow-up question about "${node.title}" (English or Spanish)...`;
  dom.promptInput.focus();
}

function formatSciNumber(v) {
  if (typeof v !== "number" || !Number.isFinite(v)) return String(v ?? "");
  const a = Math.abs(v);
  if (a !== 0 && (a < 1e-4 || a >= 1e7)) {
    return v.toExponential(6);
  }
  return Number(v.toPrecision(10)).toString();
}

function formatVerifiedMathSummary(vm) {
  if (!vm || typeof vm !== "object") return { primary: "", details: [] };
  const details = [];
  if ((vm.kind === "scalar" || vm.kind === "dual") && typeof vm.value === "number") {
    const valStr = formatSciNumber(vm.value);
    const errVal =
      typeof vm.err_rss === "number" && vm.err_rss > 0
        ? vm.err_rss
        : typeof vm.uncertainty === "number" && vm.uncertainty > 0
          ? vm.uncertainty
          : 0;
    const errStr = errVal > 0 ? ` ± ${formatSciNumber(errVal)}` : "";
    const unitStr = vm.unit ? ` ${vm.unit}` : "";

    let domSource = vm.dominant_source || "";
    if (!domSource && vm.error_budget && typeof vm.error_budget === "object") {
      const entries = Object.entries(vm.error_budget).filter(([, v]) => typeof v === "number" && v > 0);
      if (entries.length > 0) {
        entries.sort((a, b) => b[1] - a[1]);
        const [topVar, topErr] = entries[0];
        const sumSq = entries.reduce((acc, [, v]) => acc + v * v, 0);
        const sharePct = sumSq > 0 ? ((topErr * topErr) / sumSq) * 100 : 100;
        domSource = `${topVar} (±${formatSciNumber(topErr)}, ${sharePct.toFixed(1)}% of RSS variance)`;
      }
    }
    if (domSource) {
      details.push(`Dominant error source: ${domSource}`);
    }
    if (typeof vm.rel_err === "number" && vm.rel_err > 0) {
      details.push(`Relative uncertainty: ${(vm.rel_err * 100).toFixed(4)}%`);
    }
    if (vm.partials && typeof vm.partials === "object") {
      const entries = Object.entries(vm.partials);
      if (entries.length > 0) {
        details.push(
          "Partials: " + entries.map(([k, val]) => `∂/∂${k} = ${formatSciNumber(val)}`).join("  ·  ")
        );
      }
    }
    return { primary: `${valStr}${errStr}${unitStr}`, details };
  }
  if (vm.kind === "bool" && typeof vm.value === "boolean") {
    return { primary: vm.value ? "TRUE" : "FALSE", details: [] };
  }
  if (vm.kind === "fit" || vm.kind === "test" || vm.kind === "list") {
    return { primary: resultLines(vm.kind, vm).join("  ·  "), details: [] };
  }
  if (vm.kind === "vector" && Array.isArray(vm.values)) {
    return {
      primary: `[${vm.values.map(formatSciNumber).join(", ")}]`,
      details: vm.unit ? [`Unit: ${vm.unit}`] : [],
    };
  }
  if (vm.error) {
    return { primary: `Error: ${vm.error}`, details: [] };
  }
  return { primary: JSON.stringify(vm), details: [] };
}

// "T = 2.416 ± 0.0033 s", for a number of the engine: bare, or {value, err_rss, unit}
function formatQuantity(q) {
  if (typeof q !== "object" || q === null) return formatSciNumber(q);
  const err = q.err_rss > 0 ? ` ± ${formatSciNumber(q.err_rss)}` : "";
  return `${formatSciNumber(q.value)}${err}${q.unit ? ` ${q.unit}` : ""}`;
}

const RESULT_META = new Set(["ok", "kind", "latency_ms", "notes", "bound_vars", "iterations", "trace"]);

// The lines of one calculation: what each name is worth, or the result when it has no name.
function resultLines(code, result) {
  const bound = Object.entries(result.bound_vars || {});
  const line = ([name, q]) =>
    q && typeof q === "object" && !("value" in q) ? `${name}: ${q.n} values${q.unit ? ` in ${q.unit}` : ""}` : `${name} = ${formatQuantity(q)}`;
  if (bound.length) return bound.map(line);
  if (result.kind === "fit" || result.kind === "test") {
    return Object.entries(result).filter(([k]) => !RESULT_META.has(k)).map(line);
  }
  if (result.kind === "list") {
    const v = result.value;
    return [`${code}: ${v ? v.map(formatSciNumber).join(", ") : `${result.n} values`}${result.unit ? ` ${result.unit}` : ""}`];
  }
  return [`${code} = ${formatVerifiedMathSummary(result).primary}`];
}

// [{code, result}] of a stored turn. Sessions saved before 0.3 only have the last result.
function calculationsOf(turn) {
  return (turn.trace || []).flatMap((step) =>
    (step.commands || [])
      .map((c, i) => ({ code: c.code, op: c.op, result: step.results[i] }))
      .filter((r) => r.op === "eval" && r.result?.ok)
  );
}

function buildResultsBlock(calculations, last) {
  const wrap = document.createElement("div");
  wrap.className = "math-meta";
  const add = (text, className) => {
    const el = document.createElement("div");
    el.className = className;
    el.textContent = text;
    wrap.appendChild(el);
  };
  const lines = calculations.flatMap((c) => resultLines(c.code, c.result));
  if (!lines.length && last) add(formatVerifiedMathSummary(last).primary, "math-primary");
  lines.forEach((text, i) => add(text, i === lines.length - 1 && text.length < 44 ? "math-primary" : "math-line"));
  if (last && (last.kind === "scalar" || last.kind === "dual")) {
    formatVerifiedMathSummary(last).details.forEach((d) => add(d, "math-line"));
  }
  const notes = new Set(calculations.flatMap((c) => c.result.notes || []));
  notes.forEach((n) => add(n, "math-line"));
  return wrap;
}

// Which numbers of a text the engine calculated. It says nothing of the reasoning.
function buildNumberCheck(check) {
  const el = document.createElement("div");
  if (!check) return el;
  const good = check.from_engine + check.from_question;
  const total = good + check.unmatched.length;
  el.className = `number-check${check.unmatched.length ? " warn" : ""}`;
  const add = (text) => {
    const p = document.createElement("div");
    p.textContent = text;
    el.appendChild(p);
  };
  if (!total) {
    add("This text has no numbers to compare with the engine.");
  } else if (check.unmatched.length) {
    add(`${good} of ${total} numbers come from the engine or the conversation. Not from either: ${check.unmatched.join(", ")}.`);
  } else {
    add(`${total === 1 ? "The only number comes" : `All ${total} numbers come`} from the engine or the conversation.`);
  }
  if (check.assumed?.length) {
    add(`The model brought these values itself: ${check.assumed.join("; ")}.`);
  }
  add("The reasoning is the model's. CGRM doesn't check it.");
  return el;
}

function buildFigureBlock(payload, width) {
  const wrap = document.createElement("div");
  wrap.className = "figure-block";
  const frame = document.createElement("div");
  frame.className = "figure-frame";
  const footer = document.createElement("div");
  footer.className = "canvas-footer";
  const sha = document.createElement("span");
  sha.className = "canvas-sha";
  const save = document.createElement("button");
  save.className = "btn-ghost-xs";
  save.textContent = "Export SVG";
  save.addEventListener("click", async (e) => {
    e.stopPropagation();
    try {
      const res = await invokeCmd("export_figure_svg_cmd", { payload, width: 960 });
      if (!res.cancelled) showToast("Saved the plot as SVG.");
    } catch (err) {
      showToast(`SVG export failed: ${err}`, true);
    }
  });
  footer.append(sha, save);
  wrap.append(frame, footer);

  const key = JSON.stringify({ payload, width });
  const show = (res) => {
    const img = document.createElement("img");
    img.src = res.data_url;
    img.alt = res.description;
    img.addEventListener("load", () => state.view === "board" && drawBoardEdges());
    frame.replaceChildren(img);
    sha.textContent = `SHA-256 ${res.sha256.slice(0, 12)}…`;
  };
  if (state.canvasCache.has(key)) {
    show(state.canvasCache.get(key));
  } else {
    invokeCmd("render_figure_cmd", { payload, width })
      .then((res) => {
        state.canvasCache.set(key, res);
        show(res);
      })
      .catch((err) => {
        frame.textContent = `Plot error: ${err}`;
      });
  }
  return wrap;
}

function renderKatexSafe(expr, container, displayMode = true) {
  const cleaned = (expr || "").trim();
  if (window.katex && typeof window.katex.render === "function") {
    try {
      window.katex.render(cleaned, container, {
        displayMode,
        throwOnError: false,
        trust: false,
      });
      return;
    } catch {
      // Fall back to clean Unicode math below
    }
  }
  const span = document.createElement(displayMode ? "div" : "span");
  span.className = "mono";
  span.textContent = cleaned
    .replace(/\\cdot/g, "·")
    .replace(/\\times/g, "×")
    .replace(/\\pm/g, "±")
    .replace(/\\pi/g, "π")
    .replace(/\\tau/g, "τ")
    .replace(/\\omega/g, "ω")
    .replace(/\\Omega/g, "Ω")
    .replace(/\\mu/g, "µ")
    .replace(/\\Delta/g, "Δ")
    .replace(/\\lambda/g, "λ")
    .replace(/\\sqrt/g, "√");
  container.appendChild(span);
}

// Render inline prose with safe DOM nodes: **bold**, `code`, \(inline math\), $inline math$
function appendInlineFormatted(parent, text) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\\\([^\n]+?\\\)|\$[^$\n]+?\$)/g;
  let last = 0;
  let m;
  while ((m = pattern.exec(text)) !== null) {
    if (m.index > last) {
      parent.appendChild(document.createTextNode(text.slice(last, m.index)));
    }
    const tok = m[0];
    if (tok.startsWith("**") && tok.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = tok.slice(2, -2);
      parent.appendChild(strong);
    } else if (tok.startsWith("`") && tok.endsWith("`")) {
      const code = document.createElement("code");
      code.className = "mono";
      code.style.background = "var(--bg-code)";
      code.style.padding = "1px 5px";
      code.style.borderRadius = "5px";
      code.style.fontSize = "0.9em";
      code.textContent = tok.slice(1, -1);
      parent.appendChild(code);
    } else if (tok.startsWith("\\(") && tok.endsWith("\\)")) {
      const span = document.createElement("span");
      renderKatexSafe(tok.slice(2, -2), span, false);
      parent.appendChild(span);
    } else if (tok.startsWith("$") && tok.endsWith("$")) {
      const span = document.createElement("span");
      renderKatexSafe(tok.slice(1, -1), span, false);
      parent.appendChild(span);
    }
    last = m.index + tok.length;
  }
  if (last < text.length) {
    parent.appendChild(document.createTextNode(text.slice(last)));
  }
}

function buildRichReplyDom(reply) {
  const root = document.createElement("div");
  root.className = "rich-reply";
  if (!reply) return root;

  const lines = reply.split("\n");
  let inFence = false;
  let fenceLang = "";
  let fenceLines = [];
  let inMath = false;
  let mathLines = [];

  const flushCode = () => {
    const wrap = document.createElement("div");
    wrap.className = "code-block-wrap";
    const head = document.createElement("div");
    head.className = "code-block-head";
    const label = document.createElement("span");
    label.textContent = fenceLang || "schematic / code";
    const copyBtn = document.createElement("button");
    copyBtn.className = "btn-ghost-xs";
    copyBtn.textContent = "Copy";
    const codeText = fenceLines.join("\n");
    copyBtn.addEventListener("click", () => {
      navigator.clipboard?.writeText(codeText);
      showToast("Copied schematic/code to clipboard.");
    });
    head.appendChild(label);
    head.appendChild(copyBtn);
    const pre = document.createElement("pre");
    pre.className = "schematic-pre";
    pre.style.border = "none";
    pre.style.borderRadius = "0";
    pre.textContent = codeText;
    wrap.appendChild(head);
    wrap.appendChild(pre);
    root.appendChild(wrap);
  };

  for (const rawLine of lines) {
    const tr = rawLine.trim();
    if (tr.startsWith("```")) {
      if (inFence) {
        flushCode();
        fenceLines = [];
        fenceLang = "";
        inFence = false;
      } else {
        inFence = true;
        fenceLang = tr.slice(3).trim();
      }
      continue;
    }
    if (inFence) {
      fenceLines.push(rawLine);
      continue;
    }
    // Display math single-line \[ ... \] or $$ ... $$
    if ((tr.startsWith("\\[") && tr.endsWith("\\]") && tr.length > 4) ||
        (tr.startsWith("$$") && tr.endsWith("$$") && tr.length > 4)) {
      const box = document.createElement("div");
      box.className = "eq-box";
      renderKatexSafe(tr.slice(2, -2), box, true);
      root.appendChild(box);
      continue;
    }
    if (tr === "\\[" || tr === "$$") {
      if (inMath) {
        const box = document.createElement("div");
        box.className = "eq-box";
        renderKatexSafe(mathLines.join("\n"), box, true);
        root.appendChild(box);
        mathLines = [];
        inMath = false;
      } else {
        inMath = true;
      }
      continue;
    }
    if (tr === "\\]" && inMath) {
      const box = document.createElement("div");
      box.className = "eq-box";
      renderKatexSafe(mathLines.join("\n"), box, true);
      root.appendChild(box);
      mathLines = [];
      inMath = false;
      continue;
    }
    if (inMath) {
      mathLines.push(rawLine);
      continue;
    }
    if (!tr) continue;
    if (tr.startsWith("### ") || tr.startsWith("## ") || tr.startsWith("# ")) {
      const h = document.createElement("h4");
      h.textContent = tr.replace(/^#+\s*/, "");
      root.appendChild(h);
      continue;
    }
    const p = document.createElement("p");
    appendInlineFormatted(p, rawLine);
    root.appendChild(p);
  }
  if (inFence && fenceLines.length) flushCode();
  return root;
}

function buildStatusBadge(status) {
  const span = document.createElement("span");
  if (status && typeof status === "object" && status.CgrmUsed) {
    span.className = "status-badge used";
    span.textContent = `CGRM USED · ${status.CgrmUsed.join(" + ")}`;
  } else if (status === "PassiveBypassed") {
    span.className = "status-badge passive";
    span.textContent = "PASSIVE · CGRM Bypassed";
  } else if (status === "OffUnassisted") {
    span.className = "status-badge passive";
    span.textContent = "OFF · Unassisted";
  } else if (status && typeof status === "object" && status.CompilerTruncated) {
    span.className = "status-badge warn";
    span.textContent = "COMPILER TRUNCATED";
  } else {
    span.className = "status-badge passive";
    span.textContent = "CGRM";
  }
  return span;
}

function formatTokenLine(usage, llmMs, kernelMs) {
  if (!usage) return "";
  const t = usage.estimated ? "~" : "";
  return `${t}${usage.prompt_tokens} in / ${t}${usage.completion_tokens} out (${t}${usage.total_tokens} tot) · ${(llmMs / 1000).toFixed(2)}s · kernel ${kernelMs.toFixed(2)} ms`;
}

// ---------------------------------------------------------------------------
// Canvas Preview Cache & Export
// ---------------------------------------------------------------------------

function canvasCacheKey(code, scalars, labels) {
  return JSON.stringify({ code, scalars: scalars || {}, labels: labels || [] });
}

async function ensureCanvasImage(code, scalars, labels, frameEl, shaEl) {
  const key = canvasCacheKey(code, scalars, labels);
  const cached = state.canvasCache.get(key);
  if (cached) {
    frameEl.textContent = "";
    const img = document.createElement("img");
    img.src = cached.data_url;
    img.alt = "Deterministic CGRM-Canvas diagram";
    frameEl.appendChild(img);
    if (shaEl && cached.sha256) {
      shaEl.textContent = `SHA-256 ${cached.sha256.slice(0, 12)}… · ${cached.render_ms.toFixed(1)} ms`;
    }
    return;
  }

  frameEl.textContent = "";
  const sk = document.createElement("div");
  sk.className = "canvas-skeleton";
  sk.textContent = "Rendering float64 SDF canvas...";
  frameEl.appendChild(sk);

  try {
    const res = await invokeCmd("render_canvas_preview", {
      code,
      scalars: scalars || {},
      labels: labels || [],
      width: 640,
      height: 360,
    });
    state.canvasCache.set(key, res);
    frameEl.textContent = "";
    const img = document.createElement("img");
    img.src = res.data_url;
    img.alt = "Deterministic CGRM-Canvas diagram";
    frameEl.appendChild(img);
    if (shaEl && res.sha256) {
      shaEl.textContent = `SHA-256 ${res.sha256.slice(0, 12)}… · ${res.render_ms.toFixed(1)} ms`;
    }
  } catch (err) {
    frameEl.textContent = "";
    const errEl = document.createElement("div");
    errEl.className = "mono";
    errEl.style.color = "var(--danger)";
    errEl.style.padding = "12px";
    errEl.style.fontSize = "11.5px";
    errEl.textContent = `Canvas error: ${err}`;
    frameEl.appendChild(errEl);
  }
}

async function handleExportCanvas(code, scalars, labels, width, height) {
  try {
    showToast(`Rendering ${width}×${height} PNG...`);
    const res = await invokeCmd("export_canvas_png_cmd", {
      code,
      scalars: scalars || {},
      labels: labels || [],
      width,
      height,
    });
    if (!res.cancelled) {
      showToast(`Saved ${res.width}×${res.height} PNG (${res.render_ms.toFixed(1)} ms)`);
    }
  } catch (err) {
    showToast(`PNG export failed: ${err}`, true);
  }
}

function buildCanvasBlock(code, scalars, labels, sha256, canvasMs) {
  const wrap = document.createElement("div");
  wrap.style.display = "flex";
  wrap.style.flexDirection = "column";
  wrap.style.gap = "8px";

  const frame = document.createElement("div");
  frame.className = "canvas-frame";

  const footer = document.createElement("div");
  footer.className = "canvas-footer";

  const sha = document.createElement("span");
  sha.className = "canvas-sha";
  sha.textContent = sha256
    ? `SHA-256 ${sha256.slice(0, 12)}… · ${(canvasMs || 0).toFixed(1)} ms`
    : "Deterministic float64";

  const grp = document.createElement("div");
  grp.className = "canvas-export-group";
  for (const [label, w, h] of [
    ["480p", 480, 270],
    ["1080p", 1920, 1080],
    ["4K", 3840, 2160],
  ]) {
    const b = document.createElement("button");
    b.className = "btn-ghost-xs";
    b.textContent = `Export ${label}`;
    b.addEventListener("click", (e) => {
      e.stopPropagation();
      handleExportCanvas(code, scalars, labels, w, h);
    });
    grp.appendChild(b);
  }

  footer.appendChild(sha);
  footer.appendChild(grp);
  wrap.appendChild(frame);
  wrap.appendChild(footer);

  ensureCanvasImage(code, scalars, labels, frame, sha);
  return wrap;
}

// ---------------------------------------------------------------------------
// Spatial Blackboard Renderer + Pan / Zoom / Drag + Curved Bezier Edges
// ---------------------------------------------------------------------------

function applyBoardTransform() {
  dom.boardWorld.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.zoom})`;
  dom.zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
  const gridPx = Math.max(12, 24 * state.zoom);
  dom.boardViewport.style.backgroundSize = `${gridPx}px ${gridPx}px`;
  dom.boardViewport.style.backgroundPosition = `${state.panX}px ${state.panY}px`;
}

function getNodePosition(node) {
  const sid = state.activeSessionId;
  const custom = sid && state.customNodePos[sid]?.[node.id];
  return custom ? { x: custom.x, y: custom.y } : { x: node.x, y: node.y };
}

function drawBoardEdges() {
  const svgGroup = dom.boardEdgeGroup;
  svgGroup.textContent = "";
  const ns = "http://www.w3.org/2000/svg";

  const nodeEls = new Map();
  for (const child of dom.boardNodes.children) {
    if (child.dataset.nodeId) nodeEls.set(child.dataset.nodeId, child);
  }

  for (const edge of state.board.edges) {
    const fromEl = nodeEls.get(edge.from);
    const toEl = nodeEls.get(edge.to);
    if (!fromEl || !toEl) continue;

    const fx = parseFloat(fromEl.style.left) || 0;
    const fy = parseFloat(fromEl.style.top) || 0;
    const fw = fromEl.offsetWidth || 340;
    const fh = fromEl.offsetHeight || 150;

    const tx = parseFloat(toEl.style.left) || 0;
    const ty = parseFloat(toEl.style.top) || 0;
    const tw = toEl.offsetWidth || 340;
    const th = toEl.offsetHeight || 150;

    const fcx = fx + fw / 2;
    const fcy = fy + fh / 2;
    const tcx = tx + tw / 2;
    const tcy = ty + th / 2;

    const dx = tcx - fcx;
    const dy = tcy - fcy;

    let x1, y1, x2, y2, cx1, cy1, cx2, cy2;
    if (Math.abs(dx) > Math.abs(dy) * 1.1) {
      // Horizontal flow
      const goRight = dx >= 0;
      x1 = goRight ? fx + fw : fx;
      y1 = fcy;
      x2 = goRight ? tx - 4 : tx + tw + 4;
      y2 = tcy;
      const bend = Math.max(48, Math.abs(x2 - x1) * 0.45);
      cx1 = goRight ? x1 + bend : x1 - bend;
      cy1 = y1;
      cx2 = goRight ? x2 - bend : x2 + bend;
      cy2 = y2;
    } else {
      // Vertical flow
      const goDown = dy >= 0;
      x1 = fcx;
      y1 = goDown ? fy + fh : fy;
      x2 = tcx;
      y2 = goDown ? ty - 4 : ty + th + 4;
      const bend = Math.max(44, Math.abs(y2 - y1) * 0.45);
      cx1 = x1;
      cy1 = goDown ? y1 + bend : y1 - bend;
      cx2 = x2;
      cy2 = goDown ? y2 - bend : y2 + bend;
    }

    const path = document.createElementNS(ns, "path");
    path.setAttribute("class", "edge-path");
    path.setAttribute("d", `M ${x1} ${y1} C ${cx1} ${cy1}, ${cx2} ${cy2}, ${x2} ${y2}`);
    path.setAttribute("marker-end", "url(#edgeArrow)");
    svgGroup.appendChild(path);

    if (edge.label) {
      const mx = (x1 + 3 * cx1 + 3 * cx2 + x2) / 8;
      const my = (y1 + 3 * cy1 + 3 * cy2 + y2) / 8;
      const approxW = Math.max(46, edge.label.length * 6.8 + 14);
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", "edge-label-rect");
      rect.setAttribute("x", String(mx - approxW / 2));
      rect.setAttribute("y", String(my - 10));
      rect.setAttribute("width", String(approxW));
      rect.setAttribute("height", "20");
      svgGroup.appendChild(rect);

      const txt = document.createElementNS(ns, "text");
      txt.setAttribute("class", "edge-label-text");
      txt.setAttribute("x", String(mx));
      txt.setAttribute("y", String(my + 3.5));
      txt.setAttribute("text-anchor", "middle");
      txt.textContent = edge.label;
      svgGroup.appendChild(txt);
    }
  }
}

function renderBoard() {
  dom.boardNodes.textContent = "";
  const nodes = state.board?.nodes || [];
  dom.boardEmpty.classList.toggle("hidden", nodes.length > 0 || state.running);

  for (const node of nodes) {
    const pos = getNodePosition(node);
    const card = document.createElement("article");
    card.className = `board-card kind-${node.kind}`;
    card.dataset.nodeId = node.id;
    card.style.left = `${pos.x}px`;
    card.style.top = `${pos.y}px`;
    card.style.width = `${node.width || 360}px`;

    const accent = document.createElement("div");
    accent.className = "board-card-accent";
    card.appendChild(accent);

    const head = document.createElement("div");
    head.className = "board-card-head";
    const headLeft = document.createElement("div");
    const title = document.createElement("div");
    title.className = "board-card-title";
    title.textContent = node.title;
    const sub = document.createElement("div");
    sub.className = "board-card-sub";
    sub.textContent = node.subtitle;
    headLeft.appendChild(title);
    headLeft.appendChild(sub);
    head.appendChild(headLeft);

    const right = document.createElement("div");
    right.className = "card-head-right";
    if (node.kind === "prompt" && node.status) {
      right.appendChild(buildStatusBadge(node.status));
    }
    const askBtn = document.createElement("button");
    askBtn.className = "card-ask-btn";
    askBtn.title = "Ask a follow-up question about this card";
    askBtn.textContent = "Ask";
    askBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
    askBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      setCardContext(node);
    });
    right.appendChild(askBtn);

    if (node.kind === "prompt") {
      const rerunBtn = document.createElement("button");
      rerunBtn.className = "card-action-btn";
      rerunBtn.title = "Re-run this prompt";
      rerunBtn.textContent = "↻";
      rerunBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
      rerunBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        sendPrompt(node.body, false);
      });
      const delBtn = document.createElement("button");
      delBtn.className = "card-action-btn danger";
      delBtn.title = "Remove this lesson from the board";
      delBtn.textContent = "×";
      delBtn.addEventListener("pointerdown", (e) => e.stopPropagation());
      delBtn.addEventListener("click", async (e) => {
        e.stopPropagation();
        try {
          const res = await invokeCmd("delete_turn_cmd", {
            sessionId: state.activeSessionId,
            turnIndex: node.turn_index,
          });
          const idx = state.sessions.findIndex((s) => s.id === res.session.id);
          if (idx >= 0) state.sessions[idx] = res.session;
          state.board = res.board;
          renderSessionsList();
          syncTogglesAndTelemetry();
          renderBoard();
          renderChat();
        } catch (err) {
          showToast(`Failed to remove card: ${err}`, true);
        }
      });
      right.appendChild(rerunBtn);
      right.appendChild(delBtn);
    }
    head.appendChild(right);

    // Drag card by header
    head.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || e.target.closest("button")) return;
      e.stopPropagation();
      card.classList.add("dragging");
      head.setPointerCapture(e.pointerId);
      const startX = e.clientX;
      const startY = e.clientY;
      const origX = parseFloat(card.style.left) || 0;
      const origY = parseFloat(card.style.top) || 0;

      const onMove = (me) => {
        const nx = origX + (me.clientX - startX) / state.zoom;
        const ny = origY + (me.clientY - startY) / state.zoom;
        card.style.left = `${nx}px`;
        card.style.top = `${ny}px`;
        const sid = state.activeSessionId;
        if (sid) {
          state.customNodePos[sid] ||= {};
          state.customNodePos[sid][node.id] = { x: nx, y: ny };
        }
        drawBoardEdges();
      };
      const onUp = () => {
        card.classList.remove("dragging");
        head.removeEventListener("pointermove", onMove);
        head.removeEventListener("pointerup", onUp);
        head.removeEventListener("pointercancel", onUp);
        head.removeEventListener("lostpointercapture", onUp);
      };
      head.addEventListener("pointermove", onMove);
      head.addEventListener("pointerup", onUp);
      head.addEventListener("pointercancel", onUp);
      head.addEventListener("lostpointercapture", onUp);
    });

    card.appendChild(head);

    const body = document.createElement("div");
    body.className = "board-card-body";

    if (node.kind === "prompt") {
      const p = document.createElement("div");
      p.textContent = node.body;
      body.appendChild(p);
      if (node.items?.length) {
        const chips = document.createElement("div");
        chips.className = "given-chip-list";
        for (const it of node.items) {
          const c = document.createElement("span");
          c.className = "given-chip";
          c.textContent = it;
          chips.appendChild(c);
        }
        body.appendChild(chips);
      }
    } else if (node.kind === "verified_math" && node.verified_math) {
      body.appendChild(buildResultsBlock(node.results || [], node.verified_math));
    } else if (node.kind === "figure" && node.figure) {
      body.appendChild(buildFigureBlock(node.figure, 460));
    } else if (node.kind === "equation") {
      for (const eq of node.equations || []) {
        const box = document.createElement("div");
        box.className = "eq-box";
        renderKatexSafe(eq, box, true);
        body.appendChild(box);
      }
    } else if (node.kind === "diagram" && node.canvas_code) {
      body.appendChild(
        buildCanvasBlock(
          node.canvas_code,
          node.canvas_scalars,
          node.canvas_labels,
          node.canvas_sha256,
          node.canvas_ms
        )
      );
    } else if (node.kind === "steps") {
      const ul = document.createElement("ul");
      ul.className = "step-list";
      for (const s of node.items || []) {
        const li = document.createElement("li");
        appendInlineFormatted(li, s);
        ul.appendChild(li);
      }
      body.appendChild(ul);
    } else if (node.kind === "schematic") {
      const pre = document.createElement("pre");
      pre.className = "schematic-pre";
      pre.textContent = node.body;
      const copyRow = document.createElement("div");
      copyRow.style.display = "flex";
      copyRow.style.justifyContent = "flex-end";
      const copyBtn = document.createElement("button");
      copyBtn.className = "btn-ghost-xs";
      copyBtn.textContent = "Copy Schematic";
      copyBtn.addEventListener("click", () => {
        navigator.clipboard?.writeText(node.body);
        showToast("Copied schematic to clipboard.");
      });
      copyRow.appendChild(copyBtn);
      body.appendChild(pre);
      body.appendChild(copyRow);
    } else if (node.kind === "theory") {
      for (const para of (node.body || "").split("\n\n")) {
        if (!para.trim()) continue;
        const p = document.createElement("p");
        p.className = "theory-para";
        appendInlineFormatted(p, para);
        body.appendChild(p);
      }
      body.appendChild(buildNumberCheck(node.number_check));
    }

    card.appendChild(body);
    dom.boardNodes.appendChild(card);
  }

  requestAnimationFrame(() => {
    drawBoardEdges();
    applyBoardTransform();
  });
}

function fitBoardToView() {
  const cards = Array.from(dom.boardNodes.children);
  if (!cards.length) {
    state.panX = 30;
    state.panY = 20;
    state.zoom = 0.96;
    applyBoardTransform();
    return;
  }
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const c of cards) {
    const x = parseFloat(c.style.left) || 0;
    const y = parseFloat(c.style.top) || 0;
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x + (c.offsetWidth || 360));
    maxY = Math.max(maxY, y + (c.offsetHeight || 200));
  }
  const vw = dom.boardViewport.clientWidth || 900;
  const vh = (dom.boardViewport.clientHeight || 650) - 135;
  const bw = Math.max(100, maxX - minX + 90);
  const bh = Math.max(100, maxY - minY + 90);
  const z = Math.min(1.08, Math.max(0.38, Math.min(vw / bw, vh / bh)));
  state.zoom = z;
  state.panX = (vw - (maxX - minX) * z) / 2 - minX * z;
  state.panY = Math.max(24, (vh - (maxY - minY) * z) / 2 - minY * z);
  applyBoardTransform();
}

// ---------------------------------------------------------------------------
// Chat & A/B Linear View Renderer
// ---------------------------------------------------------------------------

function renderChat() {
  dom.chatThread.textContent = "";
  const sess = activeSession();
  if (!sess || !sess.turns.length) {
    if (!state.running) {
      const empty = document.createElement("div");
      empty.style.textAlign = "center";
      empty.style.padding = "72px 16px";
      empty.style.color = "var(--text-muted)";
      empty.textContent = "No turns yet. Ask a scientific question or pick a preset from the Blackboard view.";
      dom.chatThread.appendChild(empty);
    }
    return;
  }

  sess.turns.forEach((turn, idx) => {
    const block = document.createElement("div");
    block.className = "turn-block";

    const userBub = document.createElement("div");
    userBub.className = "user-bubble";
    userBub.textContent = turn.user_prompt;
    block.appendChild(userBub);

    const card = document.createElement("div");
    card.className = "assistant-card";

    // Meta bar
    const meta = document.createElement("div");
    meta.className = "turn-meta-bar";
    meta.appendChild(buildStatusBadge(turn.status));
    const tokSpan = document.createElement("span");
    tokSpan.className = "mono";
    tokSpan.textContent = formatTokenLine(turn.usage, turn.llm_ms, turn.kernel_ms);
    meta.appendChild(tokSpan);
    card.appendChild(meta);

    // Thinking & Process collapsible
    if ((turn.process_log && turn.process_log.length) || (turn.thinking && turn.thinking.trim())) {
      const det = document.createElement("details");
      det.className = "collapsible";
      const sum = document.createElement("summary");
      const stepN = turn.process_log?.length || 0;
      const thN = (turn.thinking || "").trim().length;
      sum.textContent = `Thinking & Process (${stepN} steps${thN ? ` · ${thN} chars reasoning` : ""})`;
      det.appendChild(sum);
      if (stepN) {
        const list = document.createElement("div");
        list.className = "process-steps";
        list.style.marginTop = "8px";
        for (const s of turn.process_log) {
          const row = document.createElement("div");
          row.className = "process-step-item";
          const dot = document.createElement("span");
          dot.className = "step-bullet";
          const txt = document.createElement("span");
          txt.textContent = s;
          row.appendChild(dot);
          row.appendChild(txt);
          list.appendChild(row);
        }
        det.appendChild(list);
      }
      if (thN) {
        const pre = document.createElement("pre");
        pre.className = "thinking-pre";
        pre.textContent = turn.thinking;
        det.appendChild(pre);
      }
      card.appendChild(det);
    }

    // Verified Math card
    if (turn.verified_math) {
      const mBox = document.createElement("div");
      mBox.style.padding = "11px 13px";
      mBox.style.borderRadius = "10px";
      mBox.style.background = "var(--math-soft)";
      mBox.style.border = "1px solid var(--math-border)";
      const label = document.createElement("div");
      label.className = "mono";
      label.style.fontSize = "10.5px";
      label.style.color = "var(--math-accent)";
      label.style.marginBottom = "4px";
      label.textContent = "ENGINE RESULT · CGRM-SCI FLOAT64";
      mBox.appendChild(label);
      mBox.appendChild(buildResultsBlock(calculationsOf(turn), turn.verified_math));
      card.appendChild(mBox);
    }

    if (turn.figure) {
      card.appendChild(buildFigureBlock(turn.figure, 640));
    }

    // CGRM-Canvas diagram
    if (turn.canvas_code) {
      card.appendChild(
        buildCanvasBlock(
          turn.canvas_code,
          turn.canvas_scalars,
          turn.canvas_labels,
          turn.canvas_sha256,
          turn.canvas_ms
        )
      );
    }

    // Compare A/B vs Standard Reply
    if (turn.compare_off_reply !== null && turn.compare_off_reply !== undefined) {
      const banner = document.createElement("div");
      banner.className = "compare-banner";
      const deltaTxt = document.createElement("span");
      const totD =
        typeof turn.compare_total_delta_pct === "number"
          ? `total tok ${turn.compare_total_delta_pct >= 0 ? "+" : ""}${turn.compare_total_delta_pct.toFixed(1)}%`
          : "total tok n/a";
      const outD =
        typeof turn.compare_out_delta_pct === "number"
          ? `out tok ${turn.compare_out_delta_pct >= 0 ? "+" : ""}${turn.compare_out_delta_pct.toFixed(1)}%`
          : "";
      deltaTxt.textContent = `A/B Compare · ${totD}${outD ? ` · ${outD}` : ""}`;

      const ctxBtn = document.createElement("button");
      ctxBtn.className = "btn-ghost-xs";
      ctxBtn.textContent = turn.compare_use_off_in_context
        ? "Context: Using Off (switch to On)"
        : "Context: Using On (switch to Off)";
      ctxBtn.addEventListener("click", async () => {
        const nextVal = !turn.compare_use_off_in_context;
        await invokeCmd("toggle_compare_context_cmd", {
          sessionId: sess.id,
          turnIndex: idx,
          useOff: nextVal,
        });
        turn.compare_use_off_in_context = nextVal;
        renderChat();
      });
      banner.appendChild(deltaTxt);
      banner.appendChild(ctxBtn);
      card.appendChild(banner);

      const grid = document.createElement("div");
      grid.className = "compare-grid";

      const colOff = document.createElement("div");
      colOff.className = "compare-col";
      const hOff = document.createElement("div");
      hOff.className = "mono muted";
      hOff.style.fontSize = "11px";
      hOff.textContent = `UNASSISTED (OFF) · ${
        turn.compare_off_usage ? `${turn.compare_off_usage.total_tokens} tot` : ""
      }`;
      colOff.appendChild(hOff);
      colOff.appendChild(buildRichReplyDom(turn.compare_off_reply));
      colOff.appendChild(buildNumberCheck(turn.compare_off_check));

      const colOn = document.createElement("div");
      colOn.className = "compare-col on";
      const hOn = document.createElement("div");
      hOn.className = "mono";
      hOn.style.fontSize = "11px";
      hOn.style.color = "var(--accent-bright)";
      hOn.textContent = `+ CGRM BACKPACK (ON) · ${turn.usage.total_tokens} tot`;
      colOn.appendChild(hOn);
      colOn.appendChild(buildRichReplyDom(turn.assistant_reply));
      colOn.appendChild(buildNumberCheck(turn.number_check));

      grid.appendChild(colOff);
      grid.appendChild(colOn);
      card.appendChild(grid);
    } else {
      card.appendChild(buildRichReplyDom(turn.assistant_reply));
      card.appendChild(buildNumberCheck(turn.number_check));
    }

    // Collapsible <cgrm> -> <res> Audit
    if (turn.trace && turn.trace.length) {
      const det = document.createElement("details");
      det.className = "collapsible";
      const sum = document.createElement("summary");
      sum.textContent = `Inspect <cgrm> → <res> Deterministic Audit (${turn.trace.length} round${turn.trace.length > 1 ? "s" : ""})`;
      det.appendChild(sum);
      const pre = document.createElement("pre");
      pre.className = "thinking-pre";
      pre.textContent = turn.trace
        .map(
          (st) =>
            `[Round ${st.round} · ${st.kernel_ms.toFixed(2)} ms]\n<cgrm>${st.raw_block}</cgrm>\n<res>${JSON.stringify(st.results, null, 2)}</res>`
        )
        .join("\n\n");
      det.appendChild(pre);
      card.appendChild(det);
    }

    block.appendChild(card);
    dom.chatThread.appendChild(block);
  });
}

// ---------------------------------------------------------------------------
// Live Thinking, Process & Animated Canvas Skeleton Card
// ---------------------------------------------------------------------------

function renderLiveCards() {
  const show = state.running;
  dom.boardLiveCard.classList.toggle("hidden", !show);
  dom.chatLiveCard.classList.toggle("hidden", !show);
  dom.composerStatusLine.classList.toggle("hidden", !show);

  if (!show) return;
  const elapsed = ((performance.now() - state.live.startedAt) / 1000).toFixed(1);
  const statusText = state.live.status || "Thinking & coordinating CGRM backpack...";
  dom.composerStatusLine.textContent = `${statusText}  ·  ${elapsed}s`;

  const buildContent = (container) => {
    container.textContent = "";
    const head = document.createElement("div");
    head.className = "live-header";
    const sp = document.createElement("span");
    sp.className = "spinner";
    const txt = document.createElement("span");
    txt.textContent = `${statusText} (${elapsed}s)`;
    head.appendChild(sp);
    head.appendChild(txt);
    container.appendChild(head);

    if (state.live.steps.length) {
      const stepsEl = document.createElement("div");
      stepsEl.className = "process-steps";
      for (const s of state.live.steps) {
        const row = document.createElement("div");
        row.className = "process-step-item";
        const b = document.createElement("span");
        b.className = "step-bullet";
        const t = document.createElement("span");
        t.textContent = s;
        row.appendChild(b);
        row.appendChild(t);
        stepsEl.appendChild(row);
      }
      container.appendChild(stepsEl);
    }

    // Animated 16:9 canvas shimmer skeleton when drawing/compiling canvas
    const isDrawing =
      !state.live.canvas &&
      (statusText.toLowerCase().includes("canvas") ||
        state.live.steps.some((s) => s.toLowerCase().includes("canvas")));
    if (state.live.figure) {
      const frame = document.createElement("div");
      frame.className = "figure-frame";
      const img = document.createElement("img");
      img.src = state.live.figure.data_url;
      img.alt = "Plot of this turn";
      frame.appendChild(img);
      container.appendChild(frame);
    }
    if (state.live.canvas) {
      const frame = document.createElement("div");
      frame.className = "canvas-frame";
      const img = document.createElement("img");
      img.src = state.live.canvas.data_url;
      img.alt = "Live CGRM-Canvas preview";
      frame.appendChild(img);
      container.appendChild(frame);
    } else if (isDrawing) {
      const frame = document.createElement("div");
      frame.className = "canvas-frame";
      const sk = document.createElement("div");
      sk.className = "canvas-skeleton";
      sk.textContent = "Compiling & rendering deterministic CGRM-Canvas...";
      frame.appendChild(sk);
      container.appendChild(frame);
    }

    if (state.live.math) {
      const fmt = formatVerifiedMathSummary(state.live.math);
      const m = document.createElement("div");
      m.style.padding = "8px 10px";
      m.style.borderRadius = "8px";
      m.style.background = "var(--math-soft)";
      m.style.border = "1px solid var(--math-border)";
      m.className = "mono";
      m.style.fontSize = "13px";
      m.style.color = "var(--math-accent)";
      m.textContent = `Engine: ${fmt.primary}`;
      container.appendChild(m);
    }

    if (state.live.thinking.trim()) {
      const pre = document.createElement("pre");
      pre.className = "thinking-pre";
      pre.style.maxHeight = "120px";
      const tail = state.live.thinking.slice(-900);
      pre.textContent = tail;
      container.appendChild(pre);
    }

    if (state.live.delta.trim()) {
      const d = document.createElement("div");
      d.style.fontSize = "12.5px";
      d.style.color = "var(--text-secondary)";
      d.style.whiteSpace = "pre-wrap";
      d.textContent = state.live.delta.slice(-600);
      container.appendChild(d);
    }
  };

  buildContent(dom.boardLiveCard);
  buildContent(dom.chatLiveCard);
}

// ---------------------------------------------------------------------------
// Sidebar, Inspector, Telemetry & Controls Sync
// ---------------------------------------------------------------------------

function renderSessionsList() {
  dom.sessionList.textContent = "";
  for (const s of state.sessions) {
    const row = document.createElement("div");
    row.className = `session-item${s.id === state.activeSessionId ? " active" : ""}`;
    row.addEventListener("click", () => selectSession(s.id));

    const title = document.createElement("span");
    title.className = "session-title";
    title.textContent = s.title || "Untitled board";
    row.appendChild(title);

    if (s.turns.length) {
      const cnt = document.createElement("span");
      cnt.className = "session-count";
      cnt.textContent = String(s.turns.length);
      row.appendChild(cnt);
    }

    const del = document.createElement("button");
    del.className = "session-del";
    del.title = "Delete board";
    del.textContent = "×";
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      const updated = await invokeCmd("delete_session_cmd", { id: s.id });
      state.sessions = updated;
      if (!state.sessions.some((x) => x.id === state.activeSessionId)) {
        state.activeSessionId = state.sessions[0]?.id || null;
      }
      await refreshActiveSessionViews();
    });
    row.appendChild(del);
    dom.sessionList.appendChild(row);
  }
}

function syncConnectionUi() {
  const ep = state.config?.endpoint;
  const host = endpointHostLabel(ep?.base_url || "");
  const model = ep?.model || "no-model";

  dom.endpointDot.className = `status-dot ${state.conn.state}`;
  dom.sideConnDot.className = `status-dot ${state.conn.state}`;
  dom.sideConnHost.textContent = host;

  if (state.conn.state === "online") {
    dom.endpointPillText.textContent = `${host} · ${model}`;
    dom.sideConnSummary.textContent = `Connected · ${state.discoveredModels.length} model(s) · ${state.conn.latencyMs} ms`;
  } else if (state.conn.state === "offline") {
    dom.endpointPillText.textContent = `Offline · ${host}`;
    dom.sideConnSummary.textContent = "Offline · Click Configure";
  } else {
    dom.endpointPillText.textContent = `Probing ${host}...`;
    dom.sideConnSummary.textContent = "Probing endpoint...";
  }

  // Sync model dropdown
  dom.modelSelect.textContent = "";
  const models = Array.from(new Set([model, ...state.discoveredModels].filter(Boolean)));
  for (const m of models) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    if (m === model) opt.selected = true;
    dom.modelSelect.appendChild(opt);
  }
}

function syncTogglesAndTelemetry() {
  if (!state.config) return;
  const t = state.config.toggles;
  dom.chkSci.checked = t.sci;
  dom.chkCanvas.checked = t.canvas;
  dom.btnCompSci.textContent = `Sci: ${t.sci ? "ON" : "OFF"}`;
  dom.btnCompSci.classList.toggle("active", t.sci);
  dom.btnCompCanvas.textContent = `Canvas: ${t.canvas ? "ON" : "OFF"}`;
  dom.btnCompCanvas.classList.toggle("active", t.canvas);
  dom.btnCompMode.textContent = `Mode: ${t.mode}`;

  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.mode === t.mode);
  });

  const activeNames = [t.sci ? "Sci" : null, t.canvas ? "Canvas" : null].filter(Boolean);
  const label = activeNames.length ? activeNames.join(" + ") : "None (Passive)";
  dom.inspActiveTools.textContent = label;
  dom.modalActiveTools.textContent = label.toUpperCase();

  // Telemetry for active session + proxy
  const sess = activeSession();
  let uiTurns = 0, uiActive = 0, pTok = 0, cTok = 0, totTok = 0, kMs = 0, cvMs = 0;
  if (sess) {
    uiTurns = sess.turns.length;
    for (const turn of sess.turns) {
      if (turn.status && typeof turn.status === "object" && turn.status.CgrmUsed) uiActive++;
      pTok += turn.usage?.prompt_tokens || 0;
      cTok += turn.usage?.completion_tokens || 0;
      totTok += turn.usage?.total_tokens || 0;
      kMs += turn.kernel_ms || 0;
      cvMs += turn.canvas_ms || 0;
    }
  }
  const px = state.proxyStats;
  dom.telUiTurns.textContent = `${uiActive} / ${uiTurns}`;
  dom.telProxyCalls.textContent = `${px.active} / ${px.calls}`;
  dom.telPromptTok.textContent = String(pTok + px.prompt);
  dom.telCompTok.textContent = String(cTok + px.comp);
  dom.telTotalTok.textContent = String(totTok + px.total);
  dom.telKernelMs.textContent = `${(kMs + px.kernelMs).toFixed(2)} ms`;
  dom.telCanvasMs.textContent = `${(cvMs + px.canvasMs).toFixed(1)} ms`;

  // Proxy button state
  dom.btnProxyToggle.textContent = state.proxyRunning ? "Stop Proxy" : "Start Proxy";
  dom.btnProxyToggle.classList.toggle("danger-active", state.proxyRunning);
  if (state.proxyRunning) {
    const url = `http://127.0.0.1:${state.config.proxy_port}/v1`;
    dom.proxyUrlBadge.textContent = `● ${url}`;
    dom.proxyUrlBadge.classList.remove("hidden");
  } else {
    dom.proxyUrlBadge.classList.add("hidden");
  }
}

function syncComposerRunning() {
  dom.btnSend.classList.toggle("stop", state.running);
  dom.btnSendLabel.textContent = state.running ? "Stop" : "Send";
  dom.btnCompare.disabled = state.running;
}

async function persistConfig() {
  if (!state.config) return;
  try {
    await invokeCmd("save_app_config", { config: state.config });
  } catch (err) {
    showToast(`Failed to save config: ${err}`, true);
  }
}

async function probeCurrentEndpoint(showFeedbackInModal = false) {
  if (!state.config) return;
  state.conn.state = "probing";
  syncConnectionUi();
  if (showFeedbackInModal) {
    dom.epProbeStatus.className = "probe-status";
    dom.epProbeStatus.textContent = "Probing /models ...";
  }

  const ep = showFeedbackInModal
    ? {
        base_url: dom.epBaseUrl.value.trim(),
        api_key: dom.epApiKey.value,
        model: dom.epModel.value.trim(),
        temperature: parseFloat(dom.epTemp.value) || 0,
      }
    : state.config.endpoint;

  try {
    const res = await invokeCmd("probe_llm", { endpoint: ep });
    if (res.ok) {
      state.conn = { state: "online", latencyMs: res.latency_ms, error: "" };
      state.discoveredModels = res.models || [];
      if (state.discoveredModels.length && !state.discoveredModels.includes(state.config.endpoint.model)) {
        // Keep user's explicit model unless empty
        if (!state.config.endpoint.model) {
          state.config.endpoint.model = state.discoveredModels[0];
        }
      }
      if (showFeedbackInModal) {
        dom.epProbeStatus.className = "probe-status ok";
        dom.epProbeStatus.textContent = `Connected in ${res.latency_ms} ms · ${state.discoveredModels.length} model(s) discovered.`;
        renderDiscoveredChips();
      }
    } else {
      state.conn = { state: "offline", latencyMs: 0, error: res.error || "Unreachable" };
      if (showFeedbackInModal) {
        dom.epProbeStatus.className = "probe-status err";
        dom.epProbeStatus.textContent = `Connection failed: ${res.error}`;
      }
    }
  } catch (err) {
    state.conn = { state: "offline", latencyMs: 0, error: String(err) };
    if (showFeedbackInModal) {
      dom.epProbeStatus.className = "probe-status err";
      dom.epProbeStatus.textContent = `Probe error: ${err}`;
    }
  }
  syncConnectionUi();
}

function renderDiscoveredChips() {
  dom.epDiscoveredChips.textContent = "";
  dom.epDiscoveredWrap.classList.toggle("hidden", state.discoveredModels.length === 0);
  for (const m of state.discoveredModels.slice(0, 14)) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip-btn";
    btn.textContent = m;
    btn.addEventListener("click", () => {
      dom.epModel.value = m;
    });
    dom.epDiscoveredChips.appendChild(btn);
  }
}

async function selectSession(id) {
  state.activeSessionId = id;
  await refreshActiveSessionViews();
}

async function refreshActiveSessionViews() {
  renderSessionsList();
  syncTogglesAndTelemetry();
  if (state.activeSessionId) {
    state.board = await invokeCmd("get_session_board", { sessionId: state.activeSessionId });
  } else {
    state.board = { nodes: [], edges: [] };
  }
  renderBoard();
  renderChat();
  if (state.board.nodes.length) {
    setTimeout(fitBoardToView, 60);
  }
}

// ---------------------------------------------------------------------------
// Turn Dispatch (Single or Compare A/B)
// ---------------------------------------------------------------------------

async function sendPrompt(promptOverride = null, compare = false) {
  if (state.running) {
    await invokeCmd("cancel_turn_cmd");
    showToast("Cancellation requested...");
    return;
  }
  const rawText = (promptOverride !== null ? promptOverride : dom.promptInput.value).trim();
  if (!rawText) return;
  const text =
    promptOverride === null && state.cardContext
      ? `[Referring to blackboard card "${state.cardContext.title}":\n${state.cardContext.snippet}]\n\n${rawText}`
      : rawText;
  if (promptOverride === null && state.cardContext) {
    setCardContext(null);
  }

  if (!state.activeSessionId && state.sessions[0]) {
    state.activeSessionId = state.sessions[0].id;
  }
  if (compare) {
    setView("chat");
  }

  dom.promptInput.value = "";
  autoGrowComposer();

  state.running = true;
  state.compareMode = compare;
  state.live = {
    prompt: text,
    status: compare ? "Running side-by-side A/B Compare (Off vs On)..." : "Routing prompt through CGRM backpack...",
    steps: [],
    thinking: "",
    delta: "",
    compareOff: "",
    compareOn: "",
    math: null,
    canvas: null,
    figure: null,
    startedAt: performance.now(),
    timerId: setInterval(() => renderLiveCards(), 180),
  };

  syncComposerRunning();
  dom.boardEmpty.classList.add("hidden");
  renderLiveCards();

  try {
    await invokeCmd("send_turn_cmd", {
      sessionId: state.activeSessionId,
      prompt: text,
      compare,
    });
  } catch (err) {
    finishLiveState();
    showToast(`Failed to send: ${err}`, true);
  }
}

function finishLiveState() {
  state.running = false;
  if (state.live.timerId) {
    clearInterval(state.live.timerId);
    state.live.timerId = null;
  }
  syncComposerRunning();
  renderLiveCards();
}

// ---------------------------------------------------------------------------
// View, Theme, Modals & Pan/Zoom Interactions
// ---------------------------------------------------------------------------

function setView(v) {
  state.view = v;
  const isBoard = v === "board";
  dom.boardView.classList.toggle("hidden", !isBoard);
  dom.chatView.classList.toggle("hidden", isBoard);
  dom.tabBoard.classList.toggle("active", isBoard);
  dom.tabChat.classList.toggle("active", !isBoard);
  if (isBoard) {
    requestAnimationFrame(() => drawBoardEdges());
  } else {
    dom.chatScroll.scrollTop = dom.chatScroll.scrollHeight;
  }
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("cgrm_lab_theme", theme);
  dom.themeIconSun.classList.toggle("hidden", theme === "light");
  dom.themeIconMoon.classList.toggle("hidden", theme !== "light");
}

function openEndpointModal() {
  if (!state.config) return;
  dom.epBaseUrl.value = state.config.endpoint.base_url;
  dom.epModel.value = state.config.endpoint.model;
  dom.epApiKey.value = state.config.endpoint.api_key;
  dom.epRememberKey.checked = !!state.config.remember_api_key;
  dom.epTemp.value = String(state.config.endpoint.temperature ?? 0);
  dom.epTempVal.textContent = Number(dom.epTemp.value).toFixed(2);
  dom.epProbeStatus.textContent = "";
  renderDiscoveredChips();
  dom.modalEndpoint.classList.remove("hidden");
}

function autoGrowComposer() {
  dom.promptInput.style.height = "auto";
  dom.promptInput.style.height = `${Math.min(132, dom.promptInput.scrollHeight)}px`;
}

function setupBoardPanZoom() {
  dom.boardViewport.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    if (e.target.closest(".board-card") || e.target.closest(".welcome-overlay") || e.target.closest(".live-floating-card")) {
      return;
    }
    dom.boardViewport.classList.add("panning");
    dom.boardViewport.setPointerCapture(e.pointerId);
    const sx = e.clientX;
    const sy = e.clientY;
    const ox = state.panX;
    const oy = state.panY;

    const onMove = (me) => {
      state.panX = ox + (me.clientX - sx);
      state.panY = oy + (me.clientY - sy);
      applyBoardTransform();
    };
    const onUp = () => {
      dom.boardViewport.classList.remove("panning");
      dom.boardViewport.removeEventListener("pointermove", onMove);
      dom.boardViewport.removeEventListener("pointerup", onUp);
      dom.boardViewport.removeEventListener("pointercancel", onUp);
      dom.boardViewport.removeEventListener("lostpointercapture", onUp);
    };
    dom.boardViewport.addEventListener("pointermove", onMove);
    dom.boardViewport.addEventListener("pointerup", onUp);
    dom.boardViewport.addEventListener("pointercancel", onUp);
    dom.boardViewport.addEventListener("lostpointercapture", onUp);
  });

  // Double-click empty blackboard to jump directly into typing
  dom.boardViewport.addEventListener("dblclick", (e) => {
    if (e.target.closest(".board-card")) return;
    dom.promptInput.focus();
  });

  dom.boardViewport.addEventListener(
    "wheel",
    (e) => {
      if (e.target.closest(".welcome-overlay") || e.target.closest(".live-floating-card") || e.target.closest(".schematic-pre")) {
        return;
      }
      e.preventDefault();
      const rect = dom.boardViewport.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.09 : 0.92;
      const nextZoom = Math.min(2.0, Math.max(0.32, state.zoom * factor));
      state.panX = mx - ((mx - state.panX) / state.zoom) * nextZoom;
      state.panY = my - ((my - state.panY) / state.zoom) * nextZoom;
      state.zoom = nextZoom;
      applyBoardTransform();
    },
    { passive: false }
  );
}

// ---------------------------------------------------------------------------
// Tauri Event Listeners
// ---------------------------------------------------------------------------

async function bindTauriEvents() {
  if (!tauriEvent?.listen) return;

  await tauriEvent.listen("turn:status", (ev) => {
    state.live.status = ev.payload?.text || "";
    renderLiveCards();
  });

  await tauriEvent.listen("turn:step", (ev) => {
    if (ev.payload?.text) {
      state.live.steps.push(ev.payload.text);
      renderLiveCards();
    }
  });

  await tauriEvent.listen("turn:thinking", (ev) => {
    if (ev.payload?.text) {
      state.live.thinking += ev.payload.text;
    }
  });

  await tauriEvent.listen("turn:delta", (ev) => {
    if (ev.payload?.text) {
      state.live.delta += ev.payload.text;
    }
  });

  await tauriEvent.listen("turn:compare_delta", (ev) => {
    if (ev.payload?.is_on) {
      state.live.compareOn += ev.payload.text || "";
    } else {
      state.live.compareOff += ev.payload.text || "";
    }
  });

  await tauriEvent.listen("turn:live_math", (ev) => {
    state.live.math = ev.payload;
    renderLiveCards();
  });

  await tauriEvent.listen("turn:live_canvas", (ev) => {
    state.live.canvas = ev.payload;
    renderLiveCards();
  });

  await tauriEvent.listen("turn:live_figure", (ev) => {
    state.live.figure = ev.payload;
    renderLiveCards();
  });

  await tauriEvent.listen("turn:done", (ev) => {
    const p = ev.payload || {};
    finishLiveState();
    if (!p.ok) {
      showToast(p.error || "Turn failed.", true);
      return;
    }
    if (p.session) {
      const idx = state.sessions.findIndex((s) => s.id === p.session.id);
      if (idx >= 0) state.sessions[idx] = p.session;
      else state.sessions.unshift(p.session);

      // Seed canvas cache with latest rendered image so it appears instantaneously
      const lastTurn = p.session.turns[p.session.turns.length - 1];
      if (p.latest_canvas_url && lastTurn?.canvas_code) {
        const key = canvasCacheKey(lastTurn.canvas_code, lastTurn.canvas_scalars, lastTurn.canvas_labels);
        state.canvasCache.set(key, {
          data_url: p.latest_canvas_url,
          sha256: lastTurn.canvas_sha256 || "",
          render_ms: lastTurn.canvas_ms || 0,
        });
      }
    }
    if (p.board) {
      state.board = p.board;
    }
    renderSessionsList();
    syncTogglesAndTelemetry();
    renderBoard();
    renderChat();
    if (state.view === "board") {
      setTimeout(fitBoardToView, 80);
    } else {
      dom.chatScroll.scrollTop = dom.chatScroll.scrollHeight;
    }
  });

  await tauriEvent.listen("proxy:telemetry", (ev) => {
    const p = ev.payload || {};
    state.proxyStats.calls += 1;
    if (p.cgrm_used) state.proxyStats.active += 1;
    state.proxyStats.prompt += p.prompt_tokens || 0;
    state.proxyStats.comp += p.completion_tokens || 0;
    state.proxyStats.total += p.total_tokens || 0;
    state.proxyStats.kernelMs += p.kernel_ms || 0;
    state.proxyStats.canvasMs += p.canvas_ms || 0;
    syncTogglesAndTelemetry();
  });
}

// ---------------------------------------------------------------------------
// Wire UI Handlers & Bootstrap
// ---------------------------------------------------------------------------

function wireEvents() {
  dom.tabBoard.addEventListener("click", () => setView("board"));
  dom.tabChat.addEventListener("click", () => setView("chat"));

  dom.btnToggleSidebar.addEventListener("click", () => {
    dom.leftSidebar.classList.toggle("collapsed");
  });
  dom.btnToggleInspector.addEventListener("click", () => {
    const collapsed = dom.rightInspector.classList.toggle("collapsed");
    dom.btnToggleInspector.classList.toggle("active", !collapsed);
  });

  dom.btnTheme.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "dark";
    setTheme(cur === "dark" ? "light" : "dark");
  });

  dom.pillSandbox.addEventListener("click", () => dom.modalSandbox.classList.remove("hidden"));
  dom.btnSidePerms.addEventListener("click", () => dom.modalSandbox.classList.remove("hidden"));
  dom.btnCompSandbox.addEventListener("click", () => dom.modalSandbox.classList.remove("hidden"));

  dom.pillEndpoint.addEventListener("click", openEndpointModal);
  dom.btnSideConfig.addEventListener("click", openEndpointModal);
  dom.btnSideRefresh.addEventListener("click", () => probeCurrentEndpoint(false));

  document.querySelectorAll("[data-close-modal]").forEach((btn) => {
    btn.addEventListener("click", () => {
      el(btn.dataset.closeModal)?.classList.add("hidden");
    });
  });

  dom.btnNewSession.addEventListener("click", async () => {
    const s = await invokeCmd("create_session_cmd");
    state.sessions.unshift(s);
    state.activeSessionId = s.id;
    await refreshActiveSessionViews();
    dom.promptInput.focus();
  });

  // Board zoom & layout controls
  dom.btnZoomIn.addEventListener("click", () => {
    state.zoom = Math.min(2.0, state.zoom * 1.15);
    applyBoardTransform();
  });
  dom.btnZoomOut.addEventListener("click", () => {
    state.zoom = Math.max(0.32, state.zoom * 0.87);
    applyBoardTransform();
  });
  dom.btnBoardFit.addEventListener("click", fitBoardToView);
  dom.btnBoardReset.addEventListener("click", () => {
    if (state.activeSessionId) delete state.customNodePos[state.activeSessionId];
    renderBoard();
    setTimeout(fitBoardToView, 60);
  });
  dom.btnBoardClear.addEventListener("click", async () => {
    if (!state.activeSessionId) return;
    try {
      const res = await invokeCmd("clear_session_cmd", { sessionId: state.activeSessionId });
      const idx = state.sessions.findIndex((s) => s.id === res.session.id);
      if (idx >= 0) state.sessions[idx] = res.session;
      state.board = res.board;
      renderSessionsList();
      syncTogglesAndTelemetry();
      renderBoard();
      renderChat();
      dom.promptInput.focus();
    } catch (err) {
      showToast(`Clear failed: ${err}`, true);
    }
  });

  // Click anywhere in composer box focuses the prompt textarea
  document.querySelector(".composer-box")?.addEventListener("click", (e) => {
    if (!e.target.closest("button, select, option")) {
      dom.promptInput.focus();
    }
  });

  // Composer & Coprocessor pills
  dom.promptInput.addEventListener("input", autoGrowComposer);
  dom.promptInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendPrompt(null, false);
    }
  });
  dom.btnSend.addEventListener("click", () => sendPrompt(null, false));
  dom.btnCompare.addEventListener("click", () => sendPrompt(null, true));

  const toggleSci = async () => {
    state.config.toggles.sci = !state.config.toggles.sci;
    syncTogglesAndTelemetry();
    await persistConfig();
  };
  const toggleCanvas = async () => {
    state.config.toggles.canvas = !state.config.toggles.canvas;
    syncTogglesAndTelemetry();
    await persistConfig();
  };
  dom.btnCompSci.addEventListener("click", toggleSci);
  dom.chkSci.addEventListener("change", () => {
    state.config.toggles.sci = dom.chkSci.checked;
    syncTogglesAndTelemetry();
    persistConfig();
  });
  dom.btnCompCanvas.addEventListener("click", toggleCanvas);
  dom.chkCanvas.addEventListener("change", () => {
    state.config.toggles.canvas = dom.chkCanvas.checked;
    syncTogglesAndTelemetry();
    persistConfig();
  });

  const cycleMode = async () => {
    const order = ["Auto", "Always", "Off"];
    const next = order[(order.indexOf(state.config.toggles.mode) + 1) % order.length];
    state.config.toggles.mode = next;
    syncTogglesAndTelemetry();
    await persistConfig();
  };
  dom.btnCompMode.addEventListener("click", cycleMode);
  document.querySelectorAll(".mode-btn").forEach((b) => {
    b.addEventListener("click", async () => {
      state.config.toggles.mode = b.dataset.mode;
      syncTogglesAndTelemetry();
      await persistConfig();
    });
  });

  dom.modelSelect.addEventListener("change", async () => {
    state.config.endpoint.model = dom.modelSelect.value;
    syncConnectionUi();
    await persistConfig();
  });

  // Endpoint modal controls
  document.querySelectorAll("[data-ep-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = btn.dataset.epPreset;
      if (p === "foundry") {
        dom.epBaseUrl.value = "http://127.0.0.1:1337/v1";
        dom.epModel.value = "qwen3.5-9b-generic-gpu";
      } else if (p === "ollama") {
        dom.epBaseUrl.value = "http://127.0.0.1:11434/v1";
        dom.epModel.value = "qwen2.5:7b";
      } else if (p === "llamacpp") {
        dom.epBaseUrl.value = "http://127.0.0.1:8080/v1";
        dom.epModel.value = "local-model";
      } else if (p === "opencode") {
        dom.epBaseUrl.value = "https://opencode.ai/zen/v1";
        dom.epModel.value = "";
      } else if (p === "openai") {
        dom.epBaseUrl.value = "https://api.openai.com/v1";
        dom.epModel.value = "gpt-4o-mini";
      }
    });
  });

  dom.epTemp.addEventListener("input", () => {
    dom.epTempVal.textContent = Number(dom.epTemp.value).toFixed(2);
  });

  dom.btnEpProbe.addEventListener("click", () => probeCurrentEndpoint(true));

  dom.btnEpSave.addEventListener("click", async () => {
    state.config.endpoint.base_url = dom.epBaseUrl.value.trim();
    state.config.endpoint.model = dom.epModel.value.trim();
    state.config.endpoint.api_key = dom.epApiKey.value;
    state.config.endpoint.temperature = parseFloat(dom.epTemp.value) || 0;
    state.config.remember_api_key = dom.epRememberKey.checked;
    await persistConfig();
    dom.modalEndpoint.classList.add("hidden");
    await probeCurrentEndpoint(false);
    showToast("Endpoint configuration saved.");
  });

  // Local Loopback Proxy
  dom.btnProxyToggle.addEventListener("click", async () => {
    const port = Math.min(65535, Math.max(1024, parseInt(dom.inputProxyPort.value, 10) || 8765));
    state.config.proxy_port = port;
    await persistConfig();
    try {
      const res = await invokeCmd("toggle_proxy_cmd", { enable: !state.proxyRunning, port });
      state.proxyRunning = !!res.running;
      if (res.port) state.config.proxy_port = res.port;
      syncTogglesAndTelemetry();
      showToast(state.proxyRunning ? `Loopback proxy listening on 127.0.0.1:${state.config.proxy_port}` : "Loopback proxy stopped.");
    } catch (err) {
      showToast(`Proxy error: ${err}`, true);
    }
  });

  dom.proxyUrlBadge.addEventListener("click", () => {
    const url = `http://127.0.0.1:${state.config.proxy_port}/v1`;
    navigator.clipboard?.writeText(url);
    showToast(`Copied ${url}`);
  });

  setupBoardPanZoom();
}

async function init() {
  const savedTheme = localStorage.getItem("cgrm_lab_theme") || "dark";
  setTheme(savedTheme);
  wireEvents();

  const boot = await invokeCmd("get_bootstrap");
  state.version = boot.version;
  state.config = boot.config;
  state.sessions = boot.sessions || [];
  state.presets = boot.presets || [];
  state.proxyRunning = !!boot.proxy_running;
  state.activeSessionId = state.sessions[0]?.id || null;

  dom.versionTag.textContent = `v${state.version}`;
  dom.inputProxyPort.value = String(state.config.proxy_port || 8765);

  // Render welcome preset cards
  dom.presetGrid.textContent = "";
  for (const p of state.presets) {
    const card = document.createElement("button");
    card.className = "preset-card";
    const t = document.createElement("div");
    t.className = "preset-card-title";
    t.textContent = p.label;
    const s = document.createElement("div");
    s.className = "preset-card-sub";
    s.textContent = p.subtitle;
    card.appendChild(t);
    card.appendChild(s);
    card.addEventListener("click", () => sendPrompt(p.prompt, false));
    dom.presetGrid.appendChild(card);
  }

  await bindTauriEvents();
  await refreshActiveSessionViews();
  syncConnectionUi();
  probeCurrentEndpoint(false);
  dom.promptInput.focus();
}

init().catch((err) => {
  console.error("Bootstrap error:", err);
  dom.endpointDot.className = "status-dot offline";
  dom.sideConnDot.className = "status-dot offline";
  dom.endpointPillText.textContent = "IPC Error";
  dom.sideConnSummary.textContent = String(err);
  showToast(`Startup error: ${err}`, true);
});
