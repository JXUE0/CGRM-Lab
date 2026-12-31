//! CGRM-Sci coprocessor module wrapping `cgrm::engine::CgrmEngine`.

use cgrm::guide::{needs_data_tools, COMMANDS, DATA_COMMANDS};
use cgrm::proxy::needs_cgrm_backpack;
use serde_json::Value;

use crate::coprocessor::{Coprocessor, TurnContext};

/// Mistakes that small models make when they write commands.
const RULES: &str = "\
Declare each quantity of the question with assert, then write one eval with its formula for each result that it asks for.\n\
- Copy numbers and units as the question gives them. CGRM converts them, so NEVER write a conversion factor such as 1000, 60 or 3600.\n\
- \"err\" only when the question gives an uncertainty. CGRM adds the uncertainty to every result, so NEVER write a formula for it.\n\
- \"unit\" only when the question gives one. Leave it out for plain numbers, counts and money.\n\
- Write the calculation even when the units do not match. CGRM refuses it with the reason.\n\
- A name has letters, digits and _, so write T_half and not t1/2. Powers are **, and ^ is the bitwise xor.";

/// Small models copy examples more than they follow rules, so each one shows a rule at work.
pub const WORKED: &[(&str, &str)] = &[
    (
        "A block of 20 +/- 0.5 g takes up 8 +/- 0.1 cm^3. Find its density in kg/m^3.",
        r#"[{"op":"assert","s":"m","r":"v","o":20,"err":0.5,"unit":"g"},{"op":"assert","s":"V","r":"v","o":8,"err":0.1,"unit":"cm^3"},{"op":"eval","code":"m/V"}]"#,
    ),
    (
        "A colony of 90 cells triples every 40 min. How many cells are there after 2 h?",
        r#"[{"op":"assert","s":"N0","r":"v","o":90},{"op":"assert","s":"step","r":"v","o":40,"unit":"min"},{"op":"assert","s":"t","r":"v","o":2,"unit":"h"},{"op":"eval","code":"N0*3**(t/step)"}]"#,
    ),
];

pub struct CgrmSciModule;

impl Coprocessor for CgrmSciModule {
    fn id(&self) -> &'static str {
        "sci"
    }

    fn display_name(&self) -> &'static str {
        "CGRM-Sci"
    }

    fn ops(&self) -> &'static [&'static str] {
        &["assert", "eval", "query", "state"]
    }

    fn matches_prompt(&self, prompt: &str) -> bool {
        needs_cgrm_backpack(prompt)
    }

    /// The engine's own words, so a function that it adds is known here without a change.
    fn system_spec(&self, prompt: &str) -> String {
        if needs_data_tools(prompt) {
            format!("{COMMANDS}\n{DATA_COMMANDS}\n{RULES}")
        } else {
            format!("{COMMANDS}\n{RULES}")
        }
    }

    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value> {
        let op = cmd.get("op").and_then(|v| v.as_str())?;
        if !self.ops().contains(&op) {
            return None;
        }
        let res = ctx.engine.execute_json(&cmd.to_string());
        if res["ok"].as_bool().unwrap_or(false) {
            // What a figure needs to repeat the calculation.
            if matches!(op, "assert" | "eval") {
                ctx.commands.push(cmd.clone());
            }
            if op == "assert" {
                if let (Some(s), Some(val)) = (
                    cmd.get("s").and_then(|v| v.as_str()),
                    res.get("value").and_then(|v| v.as_f64()),
                ) {
                    ctx.scalars.insert(s.to_string(), val);
                }
            } else if op == "eval" {
                if let Some(val) = res.get("value").and_then(|v| v.as_f64()) {
                    ctx.scalars.insert("ans".into(), val);
                }
                if let Some(obj) = res.get("bound_vars").and_then(|v| v.as_object()) {
                    for (k, v) in obj {
                        if let Some(f) = v
                            .as_f64()
                            .or_else(|| v.get("value").and_then(|x| x.as_f64()))
                        {
                            ctx.scalars.insert(k.clone(), f);
                        }
                    }
                }
            }
        }
        Some(res)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_worked_examples_give_the_right_answer() {
        for ((question, commands), (value, unit)) in WORKED.iter().zip([(2500.0, "kg/m^3"), (2430.0, "1")]) {
            let mut ctx = TurnContext::new();
            let commands: Vec<Value> = serde_json::from_str(commands).unwrap();
            let results: Vec<Value> = commands.iter().filter_map(|c| CgrmSciModule.execute_cmd(&mut ctx, c)).collect();
            assert!(results.iter().all(|r| r["ok"] == true), "{question}: {results:?}");
            let last = results.last().unwrap();
            assert!((last["value"].as_f64().unwrap() - value).abs() < 1e-6 * value, "{question}: {last}");
            assert_eq!(last["unit"].as_str().unwrap_or("1"), unit, "{question}: {last}");
        }
    }
}
