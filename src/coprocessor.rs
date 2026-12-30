//! Modular Coprocessor trait, TurnContext, CgrmCanvasModule, and Auto/Always/Off routing registry.

use std::collections::HashMap;

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::canvas_dsl::{render_canvas_with_labels, CanvasLabel, CanvasRender};
use crate::sci_module::CgrmSciModule;

pub const PREVIEW_WIDTH: u32 = 480;
pub const PREVIEW_HEIGHT: u32 = 270;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoutingMode {
    Auto,
    Always,
    Off,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleToggles {
    pub sci: bool,
    pub canvas: bool,
    pub mode: RoutingMode,
}

impl Default for ModuleToggles {
    fn default() -> Self {
        Self {
            sci: true,
            canvas: true,
            mode: RoutingMode::Auto,
        }
    }
}

pub struct TurnContext {
    pub engine: CgrmEngine,
    pub scalars: HashMap<String, f64>,
    pub latest_canvas: Option<(String, Vec<CanvasLabel>, CanvasRender)>,
}

impl TurnContext {
    pub fn new() -> Self {
        Self {
            engine: CgrmEngine::new(CgrmModel::new(16)),
            scalars: HashMap::new(),
            latest_canvas: None,
        }
    }
}

pub trait Coprocessor: Send + Sync {
    fn id(&self) -> &'static str;
    fn display_name(&self) -> &'static str;
    fn matches_prompt(&self, prompt: &str) -> bool;
    fn system_spec(&self) -> &'static str;
    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value>;
}

const CANVAS_SPEC: &str = "\
- Render deterministic 16:9 float64 technical diagram or math plot: {\"op\":\"canvas\",\"code\":\"<shader DSL>\",\"labels\":[{\"text\":\"L=1.45m\",\"x\":0.2,\"y\":-0.1,\"color\":\"#5EEAD4\",\"scale\":1.0}]}\n\
  Coords: x in [-aspect, +aspect] (aspect~1.78), y in [-1, 1]; constants pi, tau, e; any scalar asserted via CGRM-Sci is also in scope.\n\
  Level-2 Vector/SDF primitives (return [0,1] masks): circle(x,y,cx,cy,r), ring(x,y,cx,cy,r,w), rect(x,y,cx,cy,hw,hh), ellipse(x,y,cx,cy,rx,ry), line(x,y,x1,y1,x2,y2,w), arrow(x,y,x1,y1,x2,y2,w), tri(x,y,x1,y1,x2,y2,x3,y3), grid(x,y,step,w), axes(x,y,w).\n\
  Math & procedural helpers: noise(x,y), fbm(x,y), sqrt, sin, cos, tan, exp, log, abs, min, max, atan2, hypot, mod, fract, clamp, smoothstep, mix.\n\
  Optional 'labels' array stamps crisp deterministic text/scientific symbols (±, π, °, µ, Ω, τ, Δ, λ, →, ², ³, √) at normalized (x,y) coordinates.\n\
  Assign RGB channels r, g, b in [0,1] separated by ';'. Keep code concise (<= 36 statements).";

pub struct CgrmCanvasModule;

impl Coprocessor for CgrmCanvasModule {
    fn id(&self) -> &'static str {
        "canvas"
    }

    fn display_name(&self) -> &'static str {
        "CGRM-Canvas (f64 Shader)"
    }

    fn matches_prompt(&self, prompt: &str) -> bool {
        let low = prompt.to_lowercase();
        const VISUAL_KEYWORDS: &[&str] = &[
            "draw", "plot", "visualize", "render", "diagram", "schematic", "illustrate",
            "canvas", "figure", "graph", "field plot", "interference pattern", "dipole field",
            "fractal", "mandala", "solar system", "orbit", "circuit diagram",
            "dibuja", "grafica", "gráfica", "visualiza", "representa", "representacion",
            "representación", "esquema", "diagrama", "imagen", "sistema solar", "orbita",
            "órbita", "campo electrico", "campo eléctrico", "onda", "interferencia",
        ];
        VISUAL_KEYWORDS.iter().any(|kw| low.contains(kw))
    }

    fn system_spec(&self) -> &'static str {
        CANVAS_SPEC
    }

    fn execute_cmd(&self, ctx: &mut TurnContext, cmd: &Value) -> Option<Value> {
        let op = cmd.get("op").and_then(|v| v.as_str())?;
        if op != "canvas" {
            return None;
        }
        let Some(code) = cmd.get("code").and_then(|v| v.as_str()).map(str::trim) else {
            return Some(json!({"ok": false, "code": "ERR_SYNTAX", "error": "canvas requires string 'code'."}));
        };
        let labels: Vec<CanvasLabel> = cmd
            .get("labels")
            .and_then(|v| serde_json::from_value::<Vec<CanvasLabel>>(v.clone()).ok())
            .unwrap_or_default();
        match render_canvas_with_labels(code, PREVIEW_WIDTH, PREVIEW_HEIGHT, &ctx.scalars, &labels) {
            Ok(rendered) => {
                let meta = json!({
                    "ok": true,
                    "kind": "canvas",
                    "width": rendered.width,
                    "height": rendered.height,
                    "sha256": rendered.sha256,
                    "render_ms": rendered.render_ms,
                    "bytes": rendered.code_bytes,
                    "labels": labels.len(),
                });
                ctx.latest_canvas = Some((code.to_string(), labels, rendered));
                Some(meta)
            }
            Err(err) => Some(json!({
                "ok": false,
                "code": "ERR_CANVAS_DSL",
                "error": err,
            })),
        }
    }
}

pub struct ModuleRegistry {
    modules: Vec<Box<dyn Coprocessor>>,
}

impl ModuleRegistry {
    pub fn default_scientific() -> Self {
        Self {
            modules: vec![Box::new(CgrmSciModule), Box::new(CgrmCanvasModule)],
        }
    }

    pub fn is_enabled(id: &str, toggles: &ModuleToggles) -> bool {
        match id {
            "sci" => toggles.sci,
            "canvas" => toggles.canvas,
            _ => true,
        }
    }

    pub fn active_ids_for_prompt(&self, prompt: &str, toggles: &ModuleToggles) -> Vec<&'static str> {
        if toggles.mode == RoutingMode::Off {
            return Vec::new();
        }
        self.modules
            .iter()
            .filter(|m| Self::is_enabled(m.id(), toggles))
            .filter(|m| toggles.mode == RoutingMode::Always || m.matches_prompt(prompt))
            .map(|m| m.id())
            .collect()
    }

    pub fn build_system_prompt(&self, active_ids: &[&'static str]) -> String {
        let mut specs = Vec::new();
        for m in &self.modules {
            if active_ids.contains(&m.id()) {
                specs.push(format!("[{}]\n{}", m.display_name(), m.system_spec()));
            }
        }
        let mut examples = Vec::new();
        if active_ids.contains(&"sci") {
            examples.push(
                "Example (math): <cgrm>[{\"op\":\"assert\",\"s\":\"L\",\"r\":\"v\",\"o\":145,\"err\":0.4,\"unit\":\"cm\"},{\"op\":\"eval\",\"code\":\"2*pi*sqrt(L/g_0)\"}]</cgrm>",
            );
        }
        if active_ids.contains(&"canvas") {
            examples.push(
                "Example (canvas): <cgrm>[{\"op\":\"canvas\",\"code\":\"rad=hypot(x,y); sun=circle(x,y,0,0,0.16); o1=ring(x,y,0,0,0.38,0.008); p1=circle(x,y,0.38,0,0.05); r=clamp(sun+0.25*o1+0.9*p1,0,1); g=clamp(0.78*sun+0.35*o1+0.55*p1,0,1); b=clamp(0.18*sun+0.6*o1+0.95*p1,0,1)\",\"labels\":[{\"text\":\"Sun\",\"x\":0,\"y\":-0.25,\"color\":\"#FDE047\",\"scale\":1.0}]}]</cgrm>",
            );
        }
        format!(
            "You have deterministic CGRM scientific coprocessors attached.\n\
             STRICT TURN-1 PROTOCOL:\n\
             - NEVER do mental arithmetic, NEVER output <res> or </res> tags (the runtime injects <res> automatically), and NEVER substitute ASCII art for CGRM-Canvas.\n\
             - Start your Turn-1 visible output IMMEDIATELY with <cgrm>[ and end with ]</cgrm>. No prose or markdown fences before/after.\n\
             - For CGRM-Canvas, 'labels' is a separate top-level JSON field on the canvas command object, NEVER inside the 'code' string.\n\
             - Keep any internal thinking brief so you emit <cgrm>[...]</cgrm> quickly.\n\
             Available commands:\n{}\n{}\n\
             After the runtime replies with <res>...</res>, write your clear, well-structured scientific answer \
             in the SAME language as the user's prompt (e.g., Spanish if asked in Spanish, English if asked in English) \
             using ONLY the verified numbers and SI units.",
            specs.join("\n"),
            examples.join("\n")
        )
    }

    pub fn dispatch_command(
        &self,
        ctx: &mut TurnContext,
        enabled_ids: &[&'static str],
        cmd: &Value,
    ) -> Value {
        let op = cmd.get("op").and_then(|v| v.as_str()).unwrap_or("");
        if op == "explain" {
            let txt = cmd.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
            return json!({"ok": true, "kind": "explain", "text": txt});
        }
        for m in &self.modules {
            if !enabled_ids.contains(&m.id()) {
                continue;
            }
            if let Some(res) = m.execute_cmd(ctx, cmd) {
                return res;
            }
        }
        json!({
            "ok": false,
            "code": "ERR_UNSUPPORTED_OP",
            "error": format!("Operation '{op}' is unsupported or its module is disabled.")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auto_router_passive_vs_math_vs_visual() {
        let reg = ModuleRegistry::default_scientific();
        let toggles = ModuleToggles::default();

        assert!(reg.active_ids_for_prompt("Explain what entropy is in one sentence", &toggles).is_empty());
        assert_eq!(reg.active_ids_for_prompt("Pendulum L = 145 +/- 0.4 cm", &toggles), vec!["sci"]);
        assert_eq!(reg.active_ids_for_prompt("dibuja el sistema solar con orbitas", &toggles), vec!["canvas"]);
        let both = reg.active_ids_for_prompt("Compute electric dipole potential at (0.2, 0.3) and draw the field", &toggles);
        assert!(both.contains(&"sci") && both.contains(&"canvas"));
    }

    #[test]
    fn test_mode_off_and_always() {
        let reg = ModuleRegistry::default_scientific();
        let off = ModuleToggles { sci: true, canvas: true, mode: RoutingMode::Off };
        assert!(reg.active_ids_for_prompt("Calculate 2 + 2 and draw a circle", &off).is_empty());

        let always = ModuleToggles { sci: true, canvas: true, mode: RoutingMode::Always };
        let ids = reg.active_ids_for_prompt("hello", &always);
        assert_eq!(ids, vec!["sci", "canvas"]);
    }

    #[test]
    fn test_sci_to_canvas_scalar_handoff() {
        let reg = ModuleRegistry::default_scientific();
        let mut ctx = TurnContext::new();
        let enabled = ["sci", "canvas"];
        let r1 = reg.dispatch_command(&mut ctx, &enabled, &json!({"op":"assert","s":"rad","r":"v","o":0.4}));
        assert_eq!(r1["ok"], true);
        assert!((ctx.scalars["rad"] - 0.4).abs() < 1e-12);

        let r2 = reg.dispatch_command(
            &mut ctx,
            &enabled,
            &json!({"op":"canvas","code":"c=circle(x,y,0,0,rad); r=c; g=c; b=c"}),
        );
        assert_eq!(r2["ok"], true);
        assert_eq!(r2["kind"], "canvas");
        assert!(ctx.latest_canvas.is_some());
    }

    #[test]
    fn test_explain_and_unknown_ops() {
        let reg = ModuleRegistry::default_scientific();
        let mut ctx = TurnContext::new();
        let enabled = ["sci", "canvas"];

        let ex = reg.dispatch_command(&mut ctx, &enabled, &json!({"op":"explain","text":"Brief theory."}));
        assert_eq!(ex["ok"], true);
        assert_eq!(ex["kind"], "explain");

        let unk = reg.dispatch_command(&mut ctx, &enabled, &json!({"op":"teleport"}));
        assert_eq!(unk["ok"], false);
    }

    #[test]
    fn test_sci_dual_bound_vars_exported_to_canvas_scalars() {
        let reg = ModuleRegistry::default_scientific();
        let mut ctx = TurnContext::new();
        let enabled = ["sci", "canvas"];
        let r1 = reg.dispatch_command(&mut ctx, &enabled, &json!({"op":"assert","s":"L","r":"v","o":40,"err":0.5,"unit":"cm"}));
        assert_eq!(r1["ok"], true);
        let r2 = reg.dispatch_command(&mut ctx, &enabled, &json!({"op":"eval","code":"rad = L * 1"}));
        assert_eq!(r2["ok"], true);
        assert!(
            ctx.scalars.get("rad").map(|v| (*v - 0.4).abs() < 1e-12).unwrap_or(false),
            "expected dimensional/dual bound var 'rad' in ctx.scalars, got {:?}",
            ctx.scalars
        );
    }
}
