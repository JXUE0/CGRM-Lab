// Opens the real app on Windows, answers it as a model would, and looks at what the window shows.
//   node tests/window.mjs path/to/cgrm-lab.exe folder-for-screenshots
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [exe, shots] = process.argv.slice(2).map((p) => resolve(p));
const DEBUG_PORT = 9333;
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// What a model writes for the first example: the commands, and then the explanation.
const COMMANDS = [
  { op: "assert", s: "L", r: "x", o: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], unit: "m" },
  { op: "assert", s: "T", r: "y", o: [1.2, 1.35, 1.47, 1.63, 1.74, 1.86, 1.97], unit: "s", err: 0.01 },
  { op: "eval", code: "f = fit_line(L, T**2); g = 4*pi**2/f_slope" },
  { op: "figure", code: 'title("Gravity from a pendulum"); plot(L, T**2, f); residuals(f); show(g)' },
];
const EXPLANATION = `For small swings the period follows
\\[ T = 2\\pi\\sqrt{\\frac{L}{g}} \\quad\\Rightarrow\\quad T^2 = \\frac{4\\pi^2}{g}\\,L \\]
so the slope of the line gives gravity.

1. Square each period.
2. Fit a line to T² against L.
3. Divide 4π² by the slope.

The result is **g = 9.71 ± 0.14 m/s²**, which is 1.0 % below the standard 9.81 m/s².`;

const requests = [];
const model = createServer((req, res) => {
  if (req.url.endsWith("/models")) {
    res.setHeader("Content-Type", "application/json");
    return res.end(JSON.stringify({ data: [{ id: "scripted-model" }] }));
  }
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", () => {
    const { messages } = JSON.parse(body);
    requests.push(messages);
    const answered = messages.at(-1).content.includes("<res>");
    const text = answered ? EXPLANATION : `<cgrm>${JSON.stringify(COMMANDS)}</cgrm>`;
    res.setHeader("Content-Type", "text/event-stream");
    res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`);
    const usage = { prompt_tokens: 700, completion_tokens: 200, total_tokens: 900 };
    res.end(`data: ${JSON.stringify({ choices: [], usage })}\n\ndata: [DONE]\n\n`);
  });
});
await new Promise((done) => model.listen(0, "127.0.0.1", done));

const home = mkdtempSync(join(tmpdir(), "cgrm-lab-"));
mkdirSync(join(home, "cgrm-lab"));
mkdirSync(shots, { recursive: true });
writeFileSync(
  join(home, "cgrm-lab", "config.json"),
  JSON.stringify({
    endpoint: { base_url: `http://127.0.0.1:${model.address().port}/v1`, api_key: "", model: "scripted-model", temperature: 0 },
    remember_api_key: false,
    toggles: { sci: true, canvas: true, mode: "Auto" },
    proxy_port: 8765,
  })
);
// Windows ignores the variable below when the app runs as administrator, as it does in CI, which sets the same
// flag in the registry.
const app = spawn(exe, {
  env: { ...process.env, APPDATA: home, WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS: `--remote-debugging-port=${DEBUG_PORT}` },
  stdio: "inherit",
});
app.on("exit", (code) => console.log(`The app ended with code ${code}.`));

async function connect() {
  for (let i = 0; i < 60; i++) {
    const pages = await fetch(`http://127.0.0.1:${DEBUG_PORT}/json`).then((r) => r.json(), () => []);
    const page = pages.find((p) => p.type === "page" && p.url.includes("tauri"));
    if (page) {
      const socket = new WebSocket(page.webSocketDebuggerUrl);
      await new Promise((done, fail) => ((socket.onopen = done), (socket.onerror = fail)));
      return socket;
    }
    await pause(1000);
  }
  const list = "Get-CimInstance Win32_Process | ? Name -match 'cgrm|webview' | % { $_.Name + ' ' + $_.CommandLine }";
  console.log(spawnSync("powershell", ["-NoProfile", "-Command", list], { encoding: "utf8" }).stdout);
  throw new Error("The window did not open, or it doesn't accept the test's connection.");
}

try {
  const socket = await connect();
  const waiting = new Map();
  const problems = [];
  let id = 0;
  socket.onmessage = ({ data }) => {
    const m = JSON.parse(data);
    if (m.id) waiting.get(m.id)(m);
    if (m.method === "Runtime.exceptionThrown") problems.push(m.params.exceptionDetails.exception?.description);
    if (m.method === "Log.entryAdded" && m.params.entry.level === "error") problems.push(m.params.entry.text);
  };
  const send = (method, params = {}) =>
    new Promise((done) => {
      waiting.set(++id, done);
      socket.send(JSON.stringify({ id, method, params }));
    });
  const evaluate = async (expression) => {
    const { result } = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (result.exceptionDetails) throw new Error(result.exceptionDetails.exception?.description);
    return result.result.value;
  };
  const until = async (what, expression) => {
    for (let i = 0; i < 100; i++) {
      if (await evaluate(expression)) return;
      await pause(200);
    }
    await shot("failed");
    throw new Error(`Waited too long for ${what}. The page says:\n${await evaluate("document.body.innerText")}`);
  };
  const shot = async (name) => {
    const { result } = await send("Page.captureScreenshot", { format: "png" });
    writeFileSync(join(shots, `${name}.png`), Buffer.from(result.data, "base64"));
  };
  await send("Runtime.enable");
  await send("Log.enable");

  await until("the examples", "document.querySelectorAll('.preset-card').length > 0");
  await until("the connection", "document.body.innerText.includes('scripted-model')");
  await shot("1-start");

  await evaluate("document.querySelector('.preset-card').click()");
  await until("the plot", "document.querySelector('.kind-figure .figure-frame img')?.naturalWidth > 0");
  await pause(600);
  await shot("2-board");
  const text = await evaluate("document.querySelector('#boardNodes').innerText");
  assert.match(text, /g = 9\.70\d* ± 0\.14\d* m\/s\^2/, "the engine's result");
  assert.match(text, /3 of 4 numbers come from the engine/, "the check of the reply");
  assert.match(text, /Not from either: 1\.0 %/);
  assert.match(text, /L: 7 values/, "the data of the question");
  assert.doesNotMatch(text, /Verified/i);

  await evaluate("document.querySelector('#tabChat').click()");
  await until("the plot in the chat", "document.querySelector('.chat-thread .figure-frame img')?.naturalWidth > 0");
  await shot("3-chat");

  assert.equal(requests.length, 2);
  assert.ok(requests[0][0].content.includes("fit_line"), "the model is told about fits");
  assert.ok(!requests[1].at(-1).content.includes("<svg"), "the model doesn't get the drawing");
  assert.deepEqual(problems, []);
  console.log("The window works.\n" + text);
} finally {
  app.kill();
  model.close();
}
