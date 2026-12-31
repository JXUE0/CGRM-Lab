// Opens the real app on Windows, answers it as a model would, and looks at what the window shows.
//   node tests/window.mjs path/to/cgrm-lab.exe folder-for-screenshots
import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [exe, shots] = process.argv.slice(2).map((p) => resolve(p));
const DEBUG_PORT = 9333;
const pause = (ms) => new Promise((done) => setTimeout(done, ms));

// What a model writes for each question: the commands, and then the explanation.
const SCRIPT = [
  {
    about: "pendulum",
    commands: [
      { op: "assert", s: "L", r: "x", o: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1], unit: "m" },
      { op: "assert", s: "T", r: "y", o: [1.2, 1.35, 1.47, 1.63, 1.74, 1.86, 1.97], unit: "s", err: 0.01 },
      { op: "eval", code: "f = fit_line(L, T**2); g = 4*pi**2/f_slope" },
      { op: "figure", code: 'title("Gravity from a pendulum"); plot(L, T**2, f); residuals(f); show(g)' },
    ],
    reply: `For small swings the period follows
\\[ T = 2\\pi\\sqrt{\\frac{L}{g}} \\quad\\Rightarrow\\quad T^2 = \\frac{4\\pi^2}{g}\\,L \\]
so the slope of the line gives gravity.

1. Square each period.
2. Fit a line to T² against L.
3. Divide 4π² by the slope.

The result is **g = 9.71 ± 0.14 m/s²**, which is 1.0 % below the standard 9.81 m/s².`,
  },
  {
    about: "rains",
    commands: [{ op: "entails", premises: ["rains -> wet", "wet"], conclusion: "rains" }],
    reply: "The argument is not valid. The rain is enough to wet the street, but it isn't the only way: someone may have cleaned it.\n\n- **What is given:** if it rains, the street gets wet.\n- **What is missing:** that nothing else wets it.",
  },
  {
    about: "talks",
    commands: [
      {
        op: "csp",
        variables: Object.fromEntries(["Math", "Design", "Physics", "Audio", "Rust"].map((v) => [v, [1, 2, 3, 4, 5]])),
        all_different: [["Math", "Design", "Physics", "Audio", "Rust"]],
        constraints: ["Math == 1", "Physics + 1 == Audio", "Rust > Audio", "Design == 2"],
      },
    ],
    reply: "Yes, there is only one order: Math, Design, Physics, Audio and Rust.",
  },
  {
    about: "filter",
    commands: [
      { op: "assert", s: "R", r: "v", o: 4.7, unit: "kohm" },
      { op: "assert", s: "C", r: "v", o: 100, unit: "uF" },
      { op: "eval", code: "tau = R*C" },
    ],
    reply: "The time constant is \\(\\tau = RC\\) = 0.47 s. After five of them, 2.35 s, the filter is full.",
  },
];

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
    const asked = messages.findLast((m) => m.role === "user" && !m.content.includes("<res>"))?.content || "";
    const script = SCRIPT.find((s) => asked.includes(s.about));
    const last = messages.at(-1).content;
    const alone = messages[0].role !== "system" && !last.includes("<res>");
    const text = last.includes("I changed the data")
      ? "With the new data the slope is different, so g changes too."
      : alone
        ? "I think it is about 0.5 s."
        : last.includes("<res>")
          ? script.reply
          : `<cgrm>${JSON.stringify(script.commands)}</cgrm>`;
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

const broken = []; // what looks wrong in each picture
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

  const audit = readFileSync(new URL("audit.js", import.meta.url), "utf8");
  // Where each part is, for whoever can only read the log.
  const OUTLINE = `[...document.querySelectorAll("dialog[open] section, #main h1, #main .result, #main .col, #main section, #main .text, #main .check, #main .picture, #main .pair")]
    .filter((e) => e.checkVisibility()).map((e) => { const r = e.getBoundingClientRect(); return "  " + [r.x, r.y, r.width, r.height].map(Math.round).join(" ") + " " + e.tagName.toLowerCase() + "." + e.className + " " + e.innerText.slice(0, 40).replaceAll("\\n", " / "); }).join("\\n")`;
  // Looks at the window as it is, wide and narrow, light and dark.
  const look = async (name) => {
    for (const [width, height, theme] of [[1380, 860, "light"], [1380, 860, "dark"], [900, 860, "light"], [500, 860, "light"]]) {
      await send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: 1, mobile: false });
      await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: theme }] });
      await pause(400);
      await shot(`${name}-${width}-${theme}`);
      if (width === 1380 && theme === "light") console.log(`${name}\n${await evaluate(OUTLINE)}`);
      broken.push(...(await evaluate(audit)).map((p) => `${name}, ${width} ${theme}: ${p}`));
    }
    await send("Emulation.clearDeviceMetricsOverride");
    await send("Emulation.setEmulatedMedia", { features: [] });
    await pause(200);
  };
  const click = (selector, text) =>
    evaluate(`[...document.querySelectorAll(${JSON.stringify(selector)})].find((e) => e.textContent.includes(${JSON.stringify(text)})).click()`);
  const type = (selector, value) =>
    evaluate(`(() => { const e = document.querySelector(${JSON.stringify(selector)}); e.value = ${JSON.stringify(value)}; e.dispatchEvent(new Event("input", { bubbles: true })); })()`);
  const sheet = () => evaluate("document.querySelector('#main').innerText");
  const answered = (what) => until(what, "!document.querySelector('#live') && !!document.querySelector('#main .result')");

  await until("the examples", "document.querySelectorAll('.example').length === 6");
  await until("the connection", "document.querySelector('#model').className === 'online'");
  await evaluate("document.fonts.ready.then(() => 1)");
  assert.ok(await evaluate("document.fonts.check('16px \"Host Grotesk\"') && document.fonts.check('16px \"GFS Neohellenic\"')"), "the fonts are in the app");
  await look("1-start");

  // An answer with data and a plot
  await click(".example", "Gravity");
  await answered("the answer");
  await until("the plot", "document.querySelector('.picture img')?.naturalWidth > 0");
  let text = await sheet();
  assert.match(text, /9\.7\d ± 0\.14\s*m\/s²/, "the engine's result");
  assert.match(text, /3 of 4 numbers match CGRM/, "the check of the text");
  assert.match(text, /on its own: 1\.0 %/);
  assert.equal(await evaluate("document.querySelectorAll('.data tbody tr').length"), 7, "the data of the question");
  assert.ok(await evaluate("!!document.querySelector('.formula .katex')"), "the formula");
  await look("2-answer");

  // A changed number is calculated again without the model
  const before = requests.length;
  const picture = await evaluate("document.querySelector('.picture img').src");
  await type("input[aria-label='T, row 7']", "2,10");
  await until("the new result", "document.querySelector('.n-stale')");
  await until("the new plot", `document.querySelector('.picture img').src !== ${JSON.stringify(picture)}`);
  assert.doesNotMatch(await evaluate("document.querySelector('.result').innerText"), /9\.7/);
  assert.match(await sheet(), /out of date/);
  assert.equal(requests.length, before, "the model isn't asked");
  await look("3-changed");
  await click(".check button", "rewrite");
  await until("the new explanation", "document.querySelector('.text')?.innerText.includes('With the new data')");
  assert.match(requests.at(-1).at(-1).content, /2\.1\b/, "the model gets the new data");
  await click(".tools button", "original");
  await until("the original data", "document.querySelector(\"input[aria-label='T, row 7']\").value === '1.97'");
  assert.match(await sheet(), /so the slope of the line gives gravity/, "the first explanation comes back too");

  // A calculation of the person, with the names of the sheet
  await type("#question", "= g/2");
  await click("#ask", "Ask");
  await until("the calculation", "document.querySelector('.own')");
  assert.match(await evaluate("document.querySelector('.own').innerText"), /4\.8\d+ ± 0\.07\d* m\/s²/);

  // An argument
  await click("#new", "New sheet");
  await until("the examples again", "document.querySelector('.example')");
  await click(".example", "Did it rain?");
  await answered("the verdict");
  text = await sheet();
  assert.match(text, /It doesn't follow/);
  assert.match(text, /The case that breaks it/);
  const guide = requests.at(-2)[0].content;
  assert.ok(guide.includes("entails") && !guide.includes("fit_line") && guide.length < 2600, `the model is told only about this backpack, in ${guide.length} letters`);
  await look("4-argument");
  await type(".step textarea, .step input", "rains <-> wet");
  await until("the new verdict", "document.querySelector('.result').innerText.includes('It follows')");
  assert.match(await sheet(), /out of date/, "the explanation speaks of the other verdict");
  await shot("5-argument-changed");
  await click(".tools button", "original");
  await until("the first verdict", "document.querySelector('.result').innerText.includes(\"It doesn't follow\")");
  assert.doesNotMatch(await sheet(), /out of date/);

  // A puzzle
  await click("#new", "New sheet");
  await until("the examples again", "document.querySelector('.example')");
  await click(".example", "Five talks");
  await answered("the order");
  assert.match(await sheet(), /There is only one solution/);
  await look("6-puzzle");

  // With and without CGRM
  await click("#new", "New sheet");
  await until("the examples again", "document.querySelector('.example')");
  await type("#question", "A filter has R = 4.7 kohm and C = 100 uF. Calculate its time constant.");
  await click("#compare", "Compare");
  await answered("the comparison");
  text = await sheet();
  assert.match(text, /Without CGRM/);
  assert.match(text, /0\.47\s*s/);
  await look("7-comparison");

  // The list, a sheet of before, and the settings
  assert.equal(await evaluate("document.querySelectorAll('#sheets li').length"), 4);
  await click("#sheets .open", "I timed one swing");
  await until("the first sheet", "document.querySelector('.own')");
  await evaluate("document.querySelector('#openSettings').click()");
  assert.ok(await evaluate("document.querySelector('#pack-logic').checked"));
  await look("8-settings");
  await evaluate("document.querySelector('#pack-logic').click()");
  await pause(300);
  assert.equal(JSON.parse(readFileSync(join(home, "cgrm-lab", "config.json"), "utf8")).toggles.packs.logic, false);
  await evaluate("(() => { const l = document.querySelector('#language'); l.value = 'es'; l.dispatchEvent(new Event('change')); document.querySelector('#closeSettings').click(); })()");
  await until("the window in Spanish", "document.querySelector('.check')?.innerText.includes('El razonamiento es del modelo')");
  await look("9-spanish");

  // What the engines answered, as text in the log, to draw the same sheets in a page for whoever can't open the app.
  const record = await evaluate(`(async () => {
    const { invoke } = window.__TAURI__.core;
    const { version, sessions, examples, backpacks } = await invoke("get_bootstrap");
    const sheets = {}, figures = [];
    for (const s of sessions) {
      sheets[s.id] = await Promise.all(s.turns.map((_, turnIndex) => invoke("open_turn_cmd", { sessionId: s.id, turnIndex })));
      for (const { figure } of sheets[s.id].filter((x) => x.figure)) {
        for (const width of [340, 460, 560]) figures.push({ width, ...(await invoke("render_figure_cmd", { payload: figure, width })) });
      }
    }
    return JSON.stringify({ version, sessions, examples, backpacks, sheets, figures });
  })()`);
  for (let i = 0; i < record.length; i += 4000) console.log(`RECORD ${record.slice(i, i + 4000)}`);

  assert.ok(requests.every((messages) => messages.every((m) => !m.content.includes("<svg"))), "the model doesn't get the drawing");
  assert.deepEqual(problems, []);
  assert.deepEqual(broken, [], "something looks broken");
  console.log("The window works.\n" + (await sheet()));
} finally {
  if (broken.length) console.log(`Looks broken:\n${broken.join("\n")}`);
  app.kill();
  model.close();
}
