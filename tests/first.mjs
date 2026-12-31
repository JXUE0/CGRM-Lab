// The first time of a person: the program opened from inside a ZIP, with no model on the computer.
//   node tests/first.mjs path/to/CGRM-Lab.exe folder-for-screenshots
import assert from "node:assert/strict";
import { copyFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { drive, open, pause } from "./driver.mjs";

const [exe, shots] = process.argv.slice(2).map((p) => resolve(p));
mkdirSync(shots, { recursive: true });

// Ollama as it answers: first with no model, then downloading one, then with it.
let models = null;
const asked = [];
const ollama = createServer((req, res) => {
  asked.push(req.url);
  if (req.url === "/v1/models") return res.end(JSON.stringify({ object: "list", data: models }));
  let body = "";
  req.on("data", (d) => (body += d));
  req.on("end", async () => {
    if (req.url === "/api/pull") {
      const { model } = JSON.parse(body);
      const line = (o) => res.write(JSON.stringify(o) + "\n");
      line({ status: "pulling manifest" });
      for (let i = 0; i <= 20; i++) {
        line({ status: "pulling 60e05f210007", digest: "sha256:60e05f210007", total: 4.7e9, completed: i * 2.35e8 });
        await pause(200);
        if (res.destroyed) return;
      }
      line({ status: "verifying sha256 digest" });
      models = [{ id: model }];
      line({ status: "success" });
      return res.end();
    }
    const first = !JSON.parse(body).messages.at(-1).content.includes("<res>");
    const text = first ? '<cgrm>[{"op":"entails","premises":["rains -> wet","wet"],"conclusion":"rains"}]</cgrm>' : "The street can be wet for another reason.";
    res.setHeader("Content-Type", "text/event-stream");
    res.end(`data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\ndata: [DONE]\n\n`);
  });
});

// WinRAR puts a program in a folder like this one, and deletes it when WinRAR closes.
const unpacked = mkdtempSync(join(tmpdir(), "Rar$EXa"));
const program = join(unpacked, basename(exe));
copyFileSync(exe, program);
const home = mkdtempSync(join(tmpdir(), "home-"));
const ended = (app) => new Promise((done) => (app.exitCode === null ? app.once("exit", done) : done()));

const broken = [];
let app = open(program, home);
try {
  let { evaluate, until, look, click, problems } = await drive(shots, broken);
  const page = () => evaluate("document.querySelector('#main').innerText");

  await until("what to do without a model", "document.querySelector('#setup')?.innerText.includes('Lab needs a model')");
  assert.match(await page(), /Save this program first/, "Lab says that this folder gets deleted");
  await look("20-first-time");
  const speak = (language) => evaluate(`(() => { const l = document.querySelector('#language'); l.value = '${language}'; l.dispatchEvent(new Event('change')); })()`);
  await speak("es");
  await until("the same in Spanish", "document.querySelector('#setup').innerText.includes('Lab necesita un modelo')");
  console.log(await evaluate("document.querySelector('#setup').innerText"));
  await look("20-first-time-spanish");
  await speak("en");
  await click("#setup button", "Calculate something");
  await until("a calculation with no model", "document.querySelector('.own')?.innerText.includes('10⁻¹⁴')");
  console.log(await evaluate("document.querySelector('.own').innerText"));
  await click("#new", "New sheet");

  // The person installs Ollama, and comes back
  await new Promise((done) => ollama.listen(11434, "127.0.0.1", done));
  await until("the offer of a model", "document.querySelector('#setup')?.innerText.includes('One download is left')");
  await look("21-offer");
  assert.ok(!asked.includes("/api/pull"), "nothing is downloaded without the button");
  await click("#setup button", "Download it");
  await until("how far it is", "/[1-9][\\d.]* of 4\\.7 GB/.test(document.querySelector('#progressText')?.textContent)");
  await look("22-download");
  await until("the model", "document.querySelector('#model').className === 'online' && document.querySelector('#modelText').textContent === 'qwen2.5-coder:7b'");
  assert.doesNotMatch(await page(), /Lab needs a model|One download|Downloading/);

  await click(".example", "Did it rain?");
  await until("the answer", "document.querySelector('#main .result')?.innerText.includes(\"It doesn't follow\") && !document.querySelector('#live')");
  assert.deepEqual(problems, []);

  // The person closes everything, and the folder goes away
  app.kill();
  await ended(app);
  for (let i = 0; i < 20 && existsSync(unpacked); i++) {
    try {
      rmSync(unpacked, { recursive: true });
    } catch {
      await pause(500);
    }
  }
  assert.ok(!existsSync(unpacked));
  console.log(`Kept: ${readdirSync(join(home, "cgrm-lab"))}`);
  assert.equal(JSON.parse(readFileSync(join(home, "cgrm-lab", "config.json"), "utf8")).endpoint.model, "qwen2.5-coder:7b");
  await pause(2000);

  app = open(exe, home);
  ({ evaluate, until, look, click, problems } = await drive(shots, broken));
  await until("the sheet of before", "[...document.querySelectorAll('#sheets .open')].some((e) => e.innerText.includes('street'))");
  await until("the same model", "document.querySelector('#model').className === 'online'");
  assert.doesNotMatch(await page(), /Save this program first/, "this copy is in a place of its own");
  assert.deepEqual(problems, []);
  assert.deepEqual(broken, [], "something looks broken");
  console.log("The first time works.");
} finally {
  if (broken.length) console.log(`Looks broken:\n${broken.join("\n")}`);
  app.kill();
  ollama.close();
}
