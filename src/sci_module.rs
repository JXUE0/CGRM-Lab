//! CGRM-Sci coprocessor module wrapping `cgrm::engine::CgrmEngine`.

use cgrm::proxy::needs_cgrm_backpack;
use serde_json::Value;

use crate::coprocessor::{Coprocessor, TurnContext};

pub struct CgrmSciModule;

const SCI_SPEC: &str = "\
- Bind value with SI unit & optional +/- uncertainty: {\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"}\n\
- Evaluate in exact IEEE-754 float64 / SI / Cl(0,0,1) dual error theory: {\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}\n\
  Built-in CODATA 2022 SI constants: pi, c_0, h_planck, hbar, k_B, N_A, R_gas, e_charge, G_grav, g_0.\n\
  Built-in functions: molar_mass(N2), solve(expr,var,x0), integrate(expr,var,a,b), sqrt, sin, cos, tan, exp, log, log10, rotr32(x,n), add_mod32(a,b,...).";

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

    fn system_spec(&self) -> &'static str {
        SCI_SPEC
    }

    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value> {
        let op = cmd.get("op").and_then(|v| v.as_str())?;
        if !matches!(op, "assert" | "eval" | "query" | "state") {
            return None;
        }
        let res = ctx.engine.execute_json(&cmd.to_string());
        if res["ok"].as_bool().unwrap_or(false) {
            if op == "assert" {
                if let (Some(s), Some(val)) = (
                    cmd.get("s").and_then(|v| v.as_str()),
                    res.get("value").and_then(|v| v.as_f64()),
                ) {
                    ctx.scalars.insert(s.to_ascii_lowercase(), val);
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
                            ctx.scalars.insert(k.to_ascii_lowercase(), f);
                        }
                    }
                }
            }
        }
        Some(res)
    }
}
