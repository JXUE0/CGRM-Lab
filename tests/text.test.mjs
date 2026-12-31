import assert from "node:assert/strict";
import { test } from "node:test";
import { readFileSync } from "node:fs";
import { engineText, modelError, setLanguage } from "../ui/i18n.js";
import { blocks, inline, markNumbers, orderModels, plain, quantity, readNumber, resultLines, unitText } from "../ui/text.js";

const sources = (text) => inline(text).filter((t) => t.number).map((t) => [t.number, t.source]);

test("each number of the text is painted by its source", () => {
  const reply = "# Case 9.71\nx2 = 2 and g = 9.71 m/s², 1.0 % less than 9.81.";
  const marks = [["2", "skipped"], ["9.71", "engine"], ["1.0", "model"], ["9.81", "question"]];
  const marked = markNumbers(reply, marks);
  assert.equal(plain(marked), reply);
  assert.equal(marked.split("\n")[0], "# Case 9.71");
  assert.deepEqual(sources(marked.split("\n")[1]), [["9.71", "engine"], ["1.0", "model"], ["9.81", "question"]]);
});

test("a number that the engine no longer gives is out of date", () => {
  const marked = markNumbers("It is 37.5 m, or 5 %.", [["37.5", "model"], ["5", "model"]], [["37.5", "engine"], ["5", "model"]]);
  assert.deepEqual(sources(marked), [["37.5", "stale"], ["5", "model"]]);
});

test("marks don't break bold, code or formulas", () => {
  const reply = "**g = 9.71** and `x = 9.71` and \\(g = 9.71\\)";
  const parts = inline(markNumbers(reply, [["9.71", "engine"], ["9.71", "engine"], ["9.71", "engine"]]));
  assert.deepEqual(parts[0].bold[1], { number: "9.71", source: "engine" });
  assert.equal(parts[2].code, "x = 9.71");
  assert.equal(parts[4].math, "g = 9.71");
});

test("money is not a formula", () => {
  assert.deepEqual(inline("from $5 to $10"), [{ text: "from $5 to $10" }]);
  assert.equal(inline("the angle $\\theta$ grows")[1].math, "\\theta");
});

test("a reply is read into blocks", () => {
  const reply = "### Steps\nOne\nparagraph.\n\\[\nT^2 = L\n\\]\n1. First\n2. Second\n\n- a\n- b\n\n| x | y |\n|---|---|\n| 1 | 2 |\n```text\nVin --- R\n```";
  assert.deepEqual(blocks(reply), [
    { h: "Steps" },
    { p: "One paragraph." },
    { math: "T^2 = L" },
    { ol: ["First", "Second"], start: 1 },
    { ul: ["a", "b"] },
    { table: { head: ["x", "y"], rows: [["1", "2"]] } },
    { code: "Vin --- R", lang: "text" },
  ]);
  assert.equal(blocks("\\[ a = b \\]")[0].math, "a = b");
});

test("quantities have the digits that their uncertainty allows", () => {
  assert.deepEqual(quantity({ value: 9.7068, err_rss: 0.1386, unit: "m/s^2" }), ["9.71 ± 0.14", "m/s²"]);
  assert.deepEqual(quantity({ value: 0.47, unit: "s" }), ["0.47", "s"]);
  assert.deepEqual(quantity({ value: true }), ["true", ""]);
  assert.equal(quantity({ value: 6.02214076e23, unit: "1" })[0], "6.02214 × 10²³");
  assert.equal(unitText("kg*m^2/s^-1"), "kg·m²/s⁻¹");
  assert.deepEqual(resultLines({ kind: "scalar", bound_vars: { d: { value: 60, unit: "m" } } }), [{ name: "d", text: "60", unit: "m" }]);
  assert.equal(resultLines({ kind: "list", value: [1, 2], unit: "s", n: 2 })[0].text, "1, 2");
});

test("numbers are read as people type them", () => {
  assert.equal(readNumber("1,5"), 1.5);
  assert.equal(readNumber(" −2e-3 "), -0.002);
  assert.ok(Number.isNaN(readNumber("1.5 m")) && Number.isNaN(readNumber("")));
});

test("what an engine says is told in Spanish, with its numbers", () => {
  setLanguage("es");
  const said = {
    "Track 'main': the formula divides by zero in 3 of 44100 samples, and a made-up value was used there.": "Pista «main»: la fórmula divide por cero en 3 de 44100 muestras, y ahí se puso un valor inventado.",
    "harmonic 2 of the note of 261.6 Hz": "el armónico 2 de la nota de 261.6 Hz",
    "Colors go from 0 to 1, and this program goes up to 220.000. All above 1 is drawn as 1.": "Los colores van de 0 a 1 y este dibujo llega a 220.000: lo que pasa de 1 se pinta como 1.",
    "'subtract' removes nothing with its piece 2 ('cylinder', centred at 48.0, 0.0, 0.0): it does not reach the 'box'. Check its translate and size.": "Un corte no quita nada: su pieza 2 (cylinder, con el centro en 48.0, 0.0, 0.0) no llega a la pieza. Mira su sitio y su tamaño.",
    "Something new.": "Something new.",
  };
  for (const [english, spanish] of Object.entries(said)) assert.equal(engineText(english), spanish);
  setLanguage("en");
  assert.equal(engineText("harmonic 2 of the note of 261.6 Hz"), "harmonic 2 of the note of 261.6 Hz");
});

test("every warning of a drawing has its Spanish words", () => {
  setLanguage("es");
  const source = readFileSync(new URL("../src/canvas_dsl.rs", import.meta.url), "utf8");
  const warnings = source.slice(source.indexOf("fn warnings_of"), source.indexOf("pub fn render_canvas_with_labels"));
  const texts = [...warnings.matchAll(/out\.push\((?:format!\()?"([^"]+)"/g)].map((m) => m[1].replace("#{:02X}{:02X}{:02X}", "#0A0B0C").replace(/\{[^}]*\}/g, "12"));
  assert.equal(texts.length, 10);
  for (const text of texts) {
    const real = text.replace("in 12 of the picture", "in 12% of the picture");
    assert.notEqual(engineText(real), real, real);
  }
  setLanguage("en");
});

test("a margin that isn't exact comes with its range", () => {
  const bent = resultLines({ kind: "scalar", value: 0, err_rss: 0.3533, err_max: null, unit: "m^2", nonlinear: { mean: 0.25, interval_95: [0.0002, 1.2555] } })[0];
  assert.equal(bent.text, "0.00 ± 0.35");
  assert.deepEqual(bent.bends, { range: ["0.0002", "1.26"], mean: "0.25" });
  const wild = resultLines({ kind: "scalar", value: 1, err_rss: 0.33, unit: "1", nonlinear: { interval_95: [0.63, 2.4] } })[0];
  assert.equal(wild.bends.mean, null);
  assert.ok(!("bends" in resultLines({ kind: "scalar", value: 1, err_rss: 0.1 })[0]));
});

test("models that were tried go first, and the others keep their order", () => {
  const list = ["b/x", "qwen2.5-coder:7b-base", "qwen3:4b", "a/y", "qwen2.5-coder:7b", "qwen3.5-9b-generic-gpu"];
  assert.deepEqual(orderModels(list).map((m) => m.id), ["qwen3.5-9b-generic-gpu", "qwen2.5-coder:7b", "qwen3:4b", "b/x", "qwen2.5-coder:7b-base", "a/y"]);
  assert.deepEqual(orderModels(list).filter((m) => m.tried).length, 3);
});

test("what a server answers is told in plain words", () => {
  const url = "http://127.0.0.1:1337/v1/chat/completions";
  const jan = `HTTP 404 from ${url}: {"error":{"code":"model_not_found","message":"No running session found for model ''","param":"model","type":"invalid_request_error"}}`;
  const cases = [
    [jan, /no está en marcha/],
    [`HTTP 404 from ${url}: {"error":{"message":"model \\"a\\" not found, try pulling it first"}}`, /no está en marcha/],
    [`HTTP 401 from ${url}: {"error":{"message":"Invalid API key"}}`, /clave de API/],
    [`HTTP 429 from ${url}: {"error":{"message":"Rate limit"}}`, /límite\. Rate limit$/],
    [`HTTP 400 from ${url}: {"error":{"message":"the request exceeds the available context size"}}`, /demasiado larga/],
    [`HTTP 502 from ${url}: <html>Bad gateway</html>`, /^127\.0\.0\.1:1337 contestó con el error 502\.$/],
    [`Network error calling ${url}: ${url}: Connection Failed: Connect error: refused`, /Nada contesta en 127\.0\.0\.1:1337/],
    [`Network error calling ${url}: timed out reading response`, /más de dos minutos/],
    ["No model is chosen.", /elige un modelo/],
  ];
  setLanguage("es");
  for (const [text, plainWords] of cases) {
    assert.match(modelError(text), plainWords, text);
    assert.doesNotMatch(modelError(text), /[{}]|HTTP|undefined/);
  }
  setLanguage("en");
  assert.match(modelError(jan), /isn't running/);
  assert.equal(modelError("The comparison stopped."), "The comparison stopped.");
});
