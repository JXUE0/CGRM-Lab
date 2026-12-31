//! Asks a real model the questions of `tests/live.json`, with the same words and engines as the app, and says where it
//! fails to use a backpack. It needs a model, so it only runs when it is asked for:
//!
//! CGRM_LIVE_URL=http://127.0.0.1:8080/v1 cargo test --release -- --ignored --nocapture real_model

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::canvas_dsl::encode_png_rgba;
use crate::coprocessor::{ModuleRegistry, ModuleToggles};
use crate::llm_client::EndpointConfig;
use crate::orchestrator::run_turn_with;
use crate::picture_pack;

/// A small blue bar on the left and a large red disc on the right.
fn drawing() -> Value {
    let (w, h) = (320u32, 200u32);
    let mut rgba = Vec::new();
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let disc = (x - 220) * (x - 220) + (y - 100) * (y - 100) < 70 * 70;
            let bar = (30..90).contains(&x) && (80..120).contains(&y);
            rgba.extend(if disc { [200, 50, 30, 255] } else if bar { [30, 70, 180, 255] } else { [255u8; 4] });
        }
    }
    picture_pack::store(&encode_png_rgba(w, h, &rgba).unwrap()).unwrap()
}

fn is_right(q: &Value, command: &Value, result: &Value) -> bool {
    // For what the result can't show, such as notes that sound together.
    let written = command.to_string();
    if q["writes"].as_array().is_some_and(|w| w.iter().all(|w| !written.contains(w.as_str().unwrap_or("")))) {
        return false;
    }
    // A drawing can be accepted and lack half of what was asked.
    if q["op"] == "canvas" && !result["warnings"].is_null() {
        return false;
    }
    let Some(got) = q["where"].as_str().and_then(|p| result.pointer(p)) else { return false };
    match (q["near"].as_f64(), got.as_f64()) {
        (Some(want), Some(got)) => (got / want - 1.0).abs() <= q["within"].as_f64().unwrap_or(0.01),
        (Some(_), None) => false,
        _ => *got == q["is"] || got.to_string() == q["is"].as_str().unwrap_or(""),
    }
}

#[test]
#[ignore]
fn real_model() {
    let get = |name: &str, or: &str| std::env::var(name).unwrap_or_else(|_| or.into());
    let cfg = EndpointConfig { base_url: get("CGRM_LIVE_URL", "http://127.0.0.1:8080/v1"), model: get("CGRM_LIVE_MODEL", "local"), ..Default::default() };
    let part: usize = get("CGRM_LIVE_PART", "0").parse().unwrap();
    let parts: usize = get("CGRM_LIVE_PARTS", "1").parse().unwrap();
    let questions: Vec<Value> = serde_json::from_str(include_str!("../tests/live.json")).unwrap();
    let registry = ModuleRegistry::default_scientific();
    let toggles = ModuleToggles::default();

    // Operations or questions, joined by commas. Nothing means all.
    let only = get("CGRM_LIVE_ONLY", "");
    for q in questions.iter().filter(|q| only.is_empty() || only.split(',').any(|o| q["op"] == o || q["id"] == o)).skip(part).step_by(parts) {
        let (text, op) = (q["question"].as_str().unwrap(), q["op"].as_str().unwrap());
        let offered = registry.active_ids_for_prompt(text, &toggles);
        let given: Vec<Value> = if q["picture"] == true { vec![drawing()] } else { Vec::new() };
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn_with(&cfg, &[], text, &given, &toggles, &registry, &cancel, |_| {});
        let line = match out {
            Err(e) => json!({"id": q["id"], "right": false, "error": e}),
            Ok(out) => {
                let ran: Vec<(Value, Value)> =
                    out.trace.iter().flat_map(|s| s.commands.iter().cloned().zip(s.results.iter().cloned())).collect();
                let used = ran.iter().any(|(c, r)| c["op"] == op && is_right(q, c, r));
                let low = out.reply.to_lowercase();
                let says = q["reply"].as_array().is_none_or(|w| w.iter().any(|w| low.contains(w.as_str().unwrap_or(""))));
                let right = says && if op == "none" { ran.is_empty() } else { used };
                json!({
                    "id": q["id"], "right": right, "offered": offered, "rounds": out.rounds, "seconds": (out.llm_ms / 1000.0).round(),
                    "tokens": [out.usage.prompt_tokens, out.usage.completion_tokens],
                    "ran": ran.iter().map(|(c, r)| json!([c, r])).collect::<Vec<_>>(),
                    "log": out.process_log, "unreadable": out.trace.iter().filter(|s| s.commands.is_empty()).map(|s| json!([s.raw_block, s.results])).collect::<Vec<_>>(),
                    "reply": out.reply, "own_numbers": out.number_check.map(|c| c.unmatched),
                })
            }
        };
        println!("LIVE {line}");
    }
}
