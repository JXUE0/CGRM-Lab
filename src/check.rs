//! What an answer is worth after the engine has run: which of its numbers come from a calculation.

use serde_json::Value;

use crate::numbers::{compare, is_in, literals, scan, Known, NumberCheck};
use crate::orchestrator::TraceStep;

/// Keys of a result that hold a quantity in the unit of that result.
const QUANTITIES: &[&str] = &["value", "err_rss", "uncertainty", "err", "min", "max", "err_max", "mean", "interval_95"];

/// Numbers of the engine about itself.
const NOT_RESULTS: &[&str] = &["latency_ms", "score", "similarity", "iterations"];

fn collect(result: &Value, unit: Option<&str>, out: &mut Vec<Known>) {
    match result {
        Value::Number(n) => out.extend(n.as_f64().map(|v| Known::engine(v, unit))),
        Value::Array(items) => items.iter().for_each(|v| collect(v, unit, out)),
        Value::Object(fields) => {
            let own = fields.get("unit").and_then(Value::as_str).or(unit);
            for (key, v) in fields.iter().filter(|(k, _)| !NOT_RESULTS.contains(&k.as_str())) {
                let nested = v.is_object();
                collect(v, if nested || QUANTITIES.contains(&key.as_str()) { own } else { None }, out);
            }
        }
        _ => {}
    }
}

/// Every number that the engine gave back in a turn.
pub fn engine_numbers(trace: &[TraceStep]) -> Vec<Known> {
    let mut out = Vec::new();
    for result in trace.iter().flat_map(|step| &step.results).filter(|r| r["ok"] == true) {
        collect(result, None, &mut out);
    }
    out
}

/// Values that the model gave to the engine and that `question` doesn't have.
fn assumed(trace: &[TraceStep], question: &str) -> Vec<String> {
    let known = scan(question);
    let mut out: Vec<String> = Vec::new();
    let mut add = |text: String| {
        if !out.contains(&text) {
            out.push(text);
        }
    };
    for step in trace {
        for (command, result) in step.commands.iter().zip(&step.results) {
            if result["ok"] != true {
                continue;
            }
            let unit = command["unit"].as_str();
            let written = |v: f64| format!("{v}{}", unit.map(|u| format!(" {u}")).unwrap_or_default());
            let missing = |v: &Value| v.as_f64().filter(|v| *v != 0.0 && !is_in(&known, *v, unit));
            match (&command["o"], command["s"].as_str()) {
                (Value::Array(values), Some(name)) => {
                    let new: Vec<String> = values.iter().filter_map(missing).map(written).collect();
                    if !new.is_empty() {
                        add(format!("{name}: {}", new.join(", ")));
                    }
                }
                (value, Some(name)) => {
                    if let Some(v) = missing(value) {
                        add(format!("{name} = {}", written(v)));
                    }
                }
                _ => {}
            }
            if let (Some(name), Some(v)) = (command["s"].as_str(), missing(&command["err"])) {
                add(format!("{name} ± {}", written(v)));
            }
            for (text, v) in command["code"].as_str().map(literals).unwrap_or_default() {
                if command["op"] == "eval" && !is_in(&known, v, None) {
                    add(text);
                }
            }
        }
    }
    out
}

/// Compares the numbers of a reply with the engine's results. `question` is the conversation so far.
pub fn check_reply(reply: &str, trace: &[TraceStep], question: &str) -> NumberCheck {
    let mut check = compare(reply, &engine_numbers(trace), &scan(question));
    check.assumed = assumed(trace, question);
    check
}

/// Whether a text speaks of a result of CGRM: its format, or words such as "CGRM measured it". In an answer with no
/// command behind it, that result doesn't exist.
pub fn claims_cgrm(text: &str) -> bool {
    const DONE: &[&str] = &[
        "procesó", "procesad", "calculó", "calculad", "midió", "medid", "verificó", "verificad", "confirmó", "confirmad", "generó", "generad", "simuló", "simulad",
        "processed", "calculated", "measured", "verified", "confirmed", "generated", "simulated",
    ];
    const NOT: &[&str] = &[" no ", "not ", "n't", "never", "nunca", "nada", "nothing", "puede", "podría", " can ", "could"];
    let low = text.to_lowercase();
    let claims = |s: &str| (s.contains("cgrm") || s.contains("el motor") || s.contains("the engine")) && DONE.iter().any(|w| s.contains(w)) && !NOT.iter().any(|w| s.contains(w));
    // A program can have an "ok" of its own.
    let shape = low.contains("(verdict)") || low.contains("<res>") || (low.contains("\"ok\"") && (low.contains("\"verdict\"") || low.contains("\"kind\"")));
    shape || low.split(['.', '\n', ';']).any(|s| claims(&format!(" {} ", s.trim())))
}

/// The outcome in one line, for the process log.
pub fn describe(check: &NumberCheck) -> String {
    let matched = check.from_engine + check.from_question;
    let total = matched + check.unmatched.len();
    match (total, check.unmatched.len()) {
        (0, _) => "The answer has no numbers to compare with the engine".into(),
        (_, 0) => format!("{matched} of {total} numbers in the answer come from the engine or the conversation"),
        _ => format!(
            "{matched} of {total} numbers in the answer come from the engine or the conversation. Not found: {}",
            check.unmatched.join(", ")
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn step(commands: Value) -> TraceStep {
        use cgrm::{engine::CgrmEngine, model::CgrmModel};
        let mut engine = CgrmEngine::new(CgrmModel::new(16));
        let commands = commands.as_array().unwrap().clone();
        let results = commands.iter().map(|c| engine.execute_json(&c.to_string())).collect();
        TraceStep { round: 1, raw_block: String::new(), commands, results, kernel_ms: 0.0 }
    }

    #[test]
    fn a_made_up_result_is_told_from_an_honest_answer() {
        for made_up in [
            "La sinfonía ha sido procesada como un \"sound\" (verdict), con 440 Hz.", "{\"ok\": true, \"verdict\": \"symphony\"}", "CGRM midió 440 Hz en tu sonido.",
            "The engine calculated a wavelength of 0.772 m.",
        ] {
            assert!(claims_cgrm(made_up), "{made_up}");
        }
        for honest in [
            "Mozart escribió 41 sinfonías.", "CGRM no calculó nada, así que te lo cuento yo.", "I can't tell what the engine measured.", "El motor del coche se calienta.",
            "CGRM puede hacer el sonido si lo pides, y queda medido.", "Her verdict was clear: the book is good.",
        ] {
            assert!(!claims_cgrm(honest), "{honest}");
        }
    }

    #[test]
    fn a_right_answer_and_a_wrong_one() {
        let trace = [step(json!([
            {"op": "assert", "s": "L", "r": "v", "o": 145, "err": 0.4, "unit": "cm"},
            {"op": "eval", "code": "T = 2*pi*sqrt(L/g_0)"}
        ]))];
        let question = "A pendulum of L = 145 +/- 0.4 cm. Period?";
        let right = check_reply("The period is T = 2.4160 ± 0.0033 s.", &trace, question);
        assert_eq!((right.from_engine, right.unmatched.len(), right.assumed.len()), (2, 0, 0), "{right:?}");
        let wrong = check_reply("The period is T = 2.46 s.", &trace, question);
        assert_eq!(wrong.unmatched, ["2.46 s"]);
        assert!(describe(&wrong).starts_with("0 of 1") && describe(&wrong).ends_with("2.46 s"));
    }

    #[test]
    fn values_that_the_model_brought_are_named() {
        let trace = [step(json!([
            {"op": "assert", "s": "T", "r": "v", "o": 25, "unit": "degC"},
            {"op": "assert", "s": "M", "r": "v", "o": 0.028, "unit": "kg/mol"},
            {"op": "eval", "code": "3*8.314*T/M"}
        ]))];
        assert_eq!(check_reply("", &trace, "RMS speed of N2 at 25 °C").assumed, ["M = 0.028 kg/mol", "8.314"]);
    }

    #[test]
    fn results_of_a_fit_are_known() {
        let trace = [step(json!([
            {"op": "assert", "s": "x", "r": "v", "o": [1, 2, 3, 4], "unit": "s"},
            {"op": "assert", "s": "y", "r": "v", "o": [2.1, 3.9, 6.2, 7.8], "unit": "m"},
            {"op": "eval", "code": "f = fit_line(x, y)"}
        ]))];
        let c = check_reply("The slope is 1.94 m/s.", &trace, "x = 1, 2, 3, 4 s; y = 2.1, 3.9, 6.2, 7.8 m. Fit a line.");
        assert_eq!((c.from_engine, c.unmatched.len(), c.assumed.len()), (1, 0, 0), "{c:?}");
    }
}
