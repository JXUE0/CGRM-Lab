//! CGRM-Sci coprocessor module wrapping `cgrm::engine::CgrmEngine`.

use cgrm::guide::{needs_data_tools, COMMANDS, DATA_COMMANDS};
use cgrm::proxy::needs_cgrm_backpack;
use serde_json::Value;

use crate::coprocessor::{Coprocessor, TurnContext};

pub struct CgrmSciModule;

impl Coprocessor for CgrmSciModule {
    fn id(&self) -> &'static str {
        "sci"
    }

    fn display_name(&self) -> &'static str {
        "CGRM-Sci (SI + Cl(0,0,1))"
    }

    fn matches_prompt(&self, prompt: &str) -> bool {
        needs_cgrm_backpack(prompt)
    }

    /// The engine's own words, so a function that it adds is known here without a change.
    fn system_spec(&self, prompt: &str) -> String {
        if needs_data_tools(prompt) {
            format!("{COMMANDS}\n{DATA_COMMANDS}")
        } else {
            COMMANDS.to_string()
        }
    }

    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value> {
        let op = cmd.get("op").and_then(|v| v.as_str())?;
        if !matches!(op, "assert" | "eval" | "query" | "state") {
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
