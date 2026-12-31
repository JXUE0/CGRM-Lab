import assert from "node:assert/strict";
import { test } from "node:test";
import { blocks, inline, markNumbers, plain, quantity, readNumber, resultLines, unitText } from "../ui/text.js";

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
