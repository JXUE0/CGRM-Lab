//! Data plots and curves drawn by `cgrm-figure`, with every number from CGRM's engine.

use cgrm::engine::CgrmEngine;
use cgrm::model::CgrmModel;
use cgrm_figure::{Figure, FigureError};
use serde_json::Value;

/// Width of the drawing that the model's request is checked with. The window asks for its own.
pub const CARD_WIDTH: f64 = 460.0;

/// Steps for one turn or one figure. Nested integrals multiply their work, so a short line could run for years.
pub const STEP_LIMIT: u64 = 20_000_000;

pub fn new_engine() -> CgrmEngine {
    let mut engine = CgrmEngine::new(CgrmModel::new(16));
    engine.limit_steps(STEP_LIMIT);
    engine
}

/// Draws a payload: the commands with the data and the calculations, and one `figure` at the end.
///
/// It runs them again in an engine of its own, so a stored payload always gives the same figure.
pub fn render(payload: &Value, width: f64) -> Result<Figure, FigureError> {
    let mut engine = new_engine();
    cgrm_figure::render_with(&mut |command: &Value| engine.execute_json(&command.to_string()), payload, width)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pendulum() -> Value {
        json!([
            {"op": "assert", "s": "L", "r": "x", "o": [0.4, 0.6, 0.8, 1.0], "unit": "m"},
            {"op": "assert", "s": "T", "r": "y", "o": [1.2, 1.47, 1.74, 1.97], "unit": "s", "err": 0.01},
            {"op": "eval", "code": "f = fit_line(L, T**2); g = 4*pi**2/f_slope"},
            {"op": "figure", "code": "title(\"Gravity from a pendulum\"); plot(L, T**2, f); show(g)"}
        ])
    }

    #[test]
    fn a_plot_is_drawn_the_same_way_twice() {
        let a = render(&pendulum(), CARD_WIDTH).expect("figure");
        assert!(a.svg.starts_with("<svg"));
        assert_eq!(a.values.len(), 1);
        assert_eq!(a.sha256(), render(&pendulum(), CARD_WIDTH).expect("again").sha256());
    }

    #[test]
    fn a_refused_plot_says_why() {
        let mut payload = pendulum();
        payload[1]["o"] = json!([1.2, 1.47]);
        assert!(!render(&payload, CARD_WIDTH).expect_err("different lengths").message.is_empty());
    }

    #[test]
    fn endless_work_is_stopped() {
        let mut engine = new_engine();
        let code = "integrate(integrate(integrate(exp(-x*y*z), x, 0, 1), y, 0, 1), z, 0, 1)";
        let r = engine.execute_json(&json!({"op": "eval", "code": code}).to_string());
        assert_eq!(r["code"], "ERR_LIMIT", "{r}");
    }
}
