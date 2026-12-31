//! Spatial Scientific Blackboard segmenter: transforms any turn (prompt, verified math,
//! CGRM-Canvas diagram, LaTeX equations, schematics, steps, theory) into connected 2D board cards.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::canvas_dsl::CanvasLabel;
use crate::numbers::NumberCheck;
use crate::orchestrator::{TraceStep, TurnStatus};
use crate::storage::StoredTurn;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoardNodeKind {
    Prompt,
    VerifiedMath,
    Equation,
    Diagram,
    Figure,
    Schematic,
    Steps,
    Theory,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardNode {
    pub id: String,
    pub turn_index: usize,
    pub kind: BoardNodeKind,
    pub title: String,
    pub subtitle: String,
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub body: String,
    pub items: Vec<String>,
    pub equations: Vec<String>,
    pub verified_math: Option<Value>,
    /// Every calculation of the turn: `{code, result}`.
    pub results: Vec<Value>,
    /// The payload of a plot.
    pub figure: Option<Value>,
    pub number_check: Option<NumberCheck>,
    pub canvas_code: Option<String>,
    pub canvas_sha256: Option<String>,
    pub canvas_scalars: HashMap<String, f64>,
    pub canvas_labels: Vec<CanvasLabel>,
    pub canvas_ms: f64,
    pub status: Option<TurnStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BoardEdge {
    pub from: String,
    pub to: String,
    pub label: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BoardGraph {
    pub nodes: Vec<BoardNode>,
    pub edges: Vec<BoardEdge>,
}

fn empty_node(
    id: String,
    turn_index: usize,
    kind: BoardNodeKind,
    title: impl Into<String>,
    subtitle: impl Into<String>,
    x: f64,
    y: f64,
    width: f64,
) -> BoardNode {
    BoardNode {
        id,
        turn_index,
        kind,
        title: title.into(),
        subtitle: subtitle.into(),
        x,
        y,
        width,
        body: String::new(),
        items: Vec::new(),
        equations: Vec::new(),
        verified_math: None,
        results: Vec::new(),
        figure: None,
        number_check: None,
        canvas_code: None,
        canvas_sha256: None,
        canvas_scalars: HashMap::new(),
        canvas_labels: Vec::new(),
        canvas_ms: 0.0,
        status: None,
    }
}

/// The commands of a step. Sessions saved before 0.3 have them only as text.
fn commands(step: &TraceStep) -> Vec<Value> {
    if !step.commands.is_empty() {
        return step.commands.clone();
    }
    let text = step.raw_block.trim();
    let array = || text.get(text.find('[')?..=text.rfind(']')?);
    serde_json::from_str(text).ok().or_else(|| serde_json::from_str(array()?).ok()).unwrap_or_default()
}

/// The measurements that a turn gave to the engine, such as `L = 145 ± 0.4 cm`.
fn extract_given_variables(turn: &StoredTurn) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for cmd in turn.trace.iter().flat_map(commands).filter(|c| c["op"] == "assert") {
        let Some(name) = cmd["s"].as_str().filter(|s| !s.is_empty()) else { continue };
        let unit = cmd["unit"].as_str().map(|u| format!(" {u}")).unwrap_or_default();
        let err = cmd["err"].as_f64().map(|e| format!(" ± {e}")).unwrap_or_default();
        let text = match &cmd["o"] {
            Value::Array(values) => format!("{name}: {} values{err}{unit}", values.len()),
            o => match o.as_f64() {
                Some(v) => format!("{name} = {v}{err}{unit}"),
                None => continue,
            },
        };
        if !out.contains(&text) {
            out.push(text);
        }
    }
    out
}

/// The calculations that the engine accepted, with what it answered to each.
fn calculations(turn: &StoredTurn) -> Vec<Value> {
    turn.trace
        .iter()
        .flat_map(|step| step.commands.iter().zip(&step.results))
        .filter(|(command, result)| command["op"] == "eval" && result["ok"] == true)
        .map(|(command, result)| json!({ "code": command["code"], "result": result }))
        .collect()
}

/// Split an assistant reply into display LaTeX equations, fenced code/schematics,
/// numbered/bulleted steps, and clean theory paragraphs.
fn segment_reply(reply: &str) -> (Vec<String>, Vec<(String, String)>, Vec<String>, Vec<String>) {
    let mut equations = Vec::new();
    let mut schematics: Vec<(String, String)> = Vec::new();
    let mut steps = Vec::new();
    let mut theory = Vec::new();

    // First pull out multi-line fenced code blocks so they never confuse equation/step scanners
    let mut non_code_lines: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut fence_lang = String::new();
    let mut fence_buf: Vec<String> = Vec::new();

    for line in reply.lines() {
        let tr = line.trim();
        if let Some(rest) = tr.strip_prefix("```") {
            if in_fence {
                let code = fence_buf.join("\n");
                if !code.trim().is_empty() {
                    schematics.push((fence_lang.clone(), code));
                }
                fence_buf.clear();
                fence_lang.clear();
                in_fence = false;
            } else {
                in_fence = true;
                fence_lang = rest.trim().to_string();
            }
            continue;
        }
        if in_fence {
            fence_buf.push(line.to_string());
        } else {
            non_code_lines.push(line.to_string());
        }
    }
    if in_fence && !fence_buf.is_empty() {
        schematics.push((fence_lang, fence_buf.join("\n")));
    }

    // Extract display math blocks (\[ ... \] and $$ ... $$)
    let mut prose = non_code_lines.join("\n");
    while let Some(s) = prose.find(r"\[") {
        let after = s + 2;
        if let Some(rel_e) = prose[after..].find(r"\]") {
            let eq = prose[after..after + rel_e].trim().to_string();
            if !eq.is_empty() {
                equations.push(eq);
            }
            prose.replace_range(s..after + rel_e + 2, "");
        } else {
            break;
        }
    }
    while let Some(s) = prose.find("$$") {
        let after = s + 2;
        if let Some(rel_e) = prose[after..].find("$$") {
            let eq = prose[after..after + rel_e].trim().to_string();
            if !eq.is_empty() {
                equations.push(eq);
            }
            prose.replace_range(s..after + rel_e + 2, "");
        } else {
            break;
        }
    }

    // Separate numbered/bulleted steps from theory paragraphs
    let mut para_buf: Vec<String> = Vec::new();
    for line in prose.lines() {
        let tr = line.trim();
        if tr.is_empty() {
            if !para_buf.is_empty() {
                theory.push(para_buf.join(" "));
                para_buf.clear();
            }
            continue;
        }
        let is_numbered = tr
            .find(". ")
            .filter(|&d| d > 0 && d <= 3 && tr[..d].chars().all(|c| c.is_ascii_digit()))
            .is_some();
        if is_numbered {
            if !para_buf.is_empty() {
                theory.push(para_buf.join(" "));
                para_buf.clear();
            }
            steps.push(tr.to_string());
            continue;
        }
        if let Some(rest) = tr.strip_prefix("- ").or_else(|| tr.strip_prefix("* ")) {
            if !para_buf.is_empty() {
                theory.push(para_buf.join(" "));
                para_buf.clear();
            }
            steps.push(format!("• {}", rest.trim()));
            continue;
        }
        if tr.starts_with('#') {
            if !para_buf.is_empty() {
                theory.push(para_buf.join(" "));
                para_buf.clear();
            }
            let clean_h = tr.trim_start_matches('#').trim();
            if !clean_h.is_empty() {
                theory.push(format!("**{clean_h}**"));
            }
            continue;
        }
        para_buf.push(tr.to_string());
    }
    if !para_buf.is_empty() {
        theory.push(para_buf.join(" "));
    }

    (equations, schematics, steps, theory)
}

pub fn build_session_board(turns: &[StoredTurn]) -> BoardGraph {
    let mut graph = BoardGraph::default();
    let mut y_cursor = 60.0_f64;

    for (ti, turn) in turns.iter().enumerate() {
        let given = extract_given_variables(turn);
        let (equations, schematics, steps, theory) = segment_reply(&turn.assistant_reply);

        // 1. Prompt & Given Data (top-left anchor of this lesson cluster)
        let prompt_id = format!("t{ti}_prompt");
        let mut p_node = empty_node(
            prompt_id.clone(),
            ti,
            BoardNodeKind::Prompt,
            format!("Lesson {} · Problem & Given Data", ti + 1),
            if given.is_empty() { "Question" } else { "Question + SI Inputs" },
            60.0,
            y_cursor,
            340.0,
        );
        p_node.body = turn.user_prompt.clone();
        p_node.items = given;
        p_node.status = Some(turn.status.clone());
        graph.nodes.push(p_node);

        let mut top_right_anchor = prompt_id.clone();
        let mut col_x = 450.0_f64;

        // 2. Verified CGRM-Sci Card (top-center)
        let mut math_id_opt: Option<String> = None;
        if let Some(ref vm) = turn.verified_math {
            let mid = format!("t{ti}_math");
            let mut m_node = empty_node(
                mid.clone(),
                ti,
                BoardNodeKind::VerifiedMath,
                "Engine result",
                "Calculated by CGRM-Sci in float64",
                col_x,
                y_cursor,
                350.0,
            );
            m_node.verified_math = Some(vm.clone());
            m_node.results = calculations(turn);
            m_node.status = Some(turn.status.clone());
            graph.nodes.push(m_node);
            graph.edges.push(BoardEdge {
                from: prompt_id.clone(),
                to: mid.clone(),
                label: "CGRM-Sci".into(),
            });
            top_right_anchor = mid.clone();
            math_id_opt = Some(mid);
            col_x += 390.0;
        }

        // 3. Key Equations Card (KaTeX display math)
        let mut eq_id_opt: Option<String> = None;
        if !equations.is_empty() {
            let eid = format!("t{ti}_eq");
            let mut e_node = empty_node(
                eid.clone(),
                ti,
                BoardNodeKind::Equation,
                "Key Equations",
                "Symbolic Formulation (KaTeX)",
                col_x,
                y_cursor,
                360.0,
            );
            e_node.equations = equations;
            graph.nodes.push(e_node);
            graph.edges.push(BoardEdge {
                from: top_right_anchor.clone(),
                to: eid.clone(),
                label: "derivation".into(),
            });
            eq_id_opt = Some(eid);
        }

        // Row 2: Visual Diagram (CGRM-Canvas) + Steps / Theory / Schematic
        let row2_y = y_cursor + 235.0;
        let mut row2_x = 60.0_f64;
        let mut diagram_id_opt: Option<String> = None;

        if let Some(ref payload) = turn.figure {
            let fid = format!("t{ti}_figure");
            let mut f_node = empty_node(
                fid.clone(),
                ti,
                BoardNodeKind::Figure,
                "Plot",
                "CGRM-Canvas · every number from the engine",
                row2_x,
                row2_y,
                490.0,
            );
            f_node.figure = Some(payload.clone());
            graph.nodes.push(f_node);
            graph.edges.push(BoardEdge {
                from: math_id_opt.clone().unwrap_or_else(|| prompt_id.clone()),
                to: fid.clone(),
                label: "CGRM-Canvas".into(),
            });
            diagram_id_opt = Some(fid);
            row2_x += 530.0;
        }

        if let Some(ref code) = turn.canvas_code {
            let did = format!("t{ti}_canvas");
            let mut d_node = empty_node(
                did.clone(),
                ti,
                BoardNodeKind::Diagram,
                "Deterministic Visual Diagram",
                format!("CGRM-Canvas · {:.1} ms · 4K ready", turn.canvas_ms),
                row2_x,
                row2_y,
                490.0,
            );
            d_node.canvas_code = Some(code.clone());
            d_node.canvas_sha256 = turn.canvas_sha256.clone();
            d_node.canvas_scalars = turn.canvas_scalars.clone();
            d_node.canvas_labels = turn.canvas_labels.clone();
            d_node.canvas_ms = turn.canvas_ms;
            graph.nodes.push(d_node);
            graph.edges.push(BoardEdge {
                from: math_id_opt.clone().unwrap_or_else(|| prompt_id.clone()),
                to: did.clone(),
                label: "CGRM-Canvas".into(),
            });
            diagram_id_opt = Some(did);
            row2_x += 530.0;
        }

        if !steps.is_empty() {
            let sid = format!("t{ti}_steps");
            let mut s_node = empty_node(
                sid.clone(),
                ti,
                BoardNodeKind::Steps,
                "Step-by-Step Procedure",
                format!("{} items", steps.len()),
                row2_x,
                row2_y,
                380.0,
            );
            s_node.items = steps;
            graph.nodes.push(s_node);
            graph.edges.push(BoardEdge {
                from: eq_id_opt
                    .clone()
                    .or_else(|| math_id_opt.clone())
                    .unwrap_or_else(|| prompt_id.clone()),
                to: sid,
                label: "steps".into(),
            });
            row2_x += 420.0;
        }

        if !schematics.is_empty() {
            for (si, (lang, code)) in schematics.into_iter().enumerate() {
                let sc_id = format!("t{ti}_schem_{si}");
                let mut sc_node = empty_node(
                    sc_id.clone(),
                    ti,
                    BoardNodeKind::Schematic,
                    if lang.is_empty() {
                        "Technical Schematic / Code".to_string()
                    } else {
                        format!("Schematic ({lang})")
                    },
                    "Monospace Diagram",
                    row2_x,
                    row2_y,
                    400.0,
                );
                sc_node.body = code;
                graph.nodes.push(sc_node);
                graph.edges.push(BoardEdge {
                    from: diagram_id_opt
                        .clone()
                        .or_else(|| math_id_opt.clone())
                        .unwrap_or_else(|| prompt_id.clone()),
                    to: sc_id,
                    label: "schematic".into(),
                });
                row2_x += 440.0;
            }
        }

        // The check of the numbers belongs to the text, so a reply without prose still gets its card.
        if !theory.is_empty() || turn.number_check.is_some() {
            let tid = format!("t{ti}_theory");
            let mut th_node = empty_node(
                tid.clone(),
                ti,
                BoardNodeKind::Theory,
                "Explanation",
                "Written by the model",
                row2_x,
                row2_y,
                380.0,
            );
            th_node.body = theory.join("\n\n");
            th_node.number_check = turn.number_check.clone();
            graph.nodes.push(th_node);
            graph.edges.push(BoardEdge {
                from: eq_id_opt
                    .or(math_id_opt)
                    .or(diagram_id_opt)
                    .unwrap_or(prompt_id),
                to: tid,
                label: "notes".into(),
            });
        }

        y_cursor += if turn.figure.is_some() { 860.0 } else { 640.0 };
    }

    graph
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm_client::TokenUsage;

    #[test]
    fn test_board_segments_math_canvas_equations_steps_and_schematic() {
        let turn = StoredTurn {
            user_prompt: "Compute RC tau and draw labeled schematic".into(),
            assistant_reply: "### Overview\nAn RC low-pass filter attenuates high frequencies.\n\\[ \\tau = R \\cdot C \\]\n1. Connect resistor R in series.\n2. Measure Vout across C.\n```text\nVin ---[R]---+--- Vout\n             |\n            [C]\n```\n".into(),
            status: TurnStatus::CgrmUsed(vec!["sci".into(), "canvas".into()]),
            usage: TokenUsage { prompt_tokens: 100, completion_tokens: 50, total_tokens: 150, estimated: false },
            llm_ms: 420.0,
            kernel_ms: 0.2,
            canvas_ms: 12.4,
            rounds: 2,
            trace: vec![TraceStep {
                round: 1,
                raw_block: String::new(),
                commands: vec![json!({"op": "eval", "code": "R*C"}), json!({"op": "eval", "code": "R*Q"})],
                results: vec![json!({"ok": true, "kind": "scalar", "value": 0.47, "unit": "s"}), json!({"ok": false})],
                kernel_ms: 0.2,
            }, TraceStep {
                round: 2,
                raw_block: r#"[{"op":"assert","s":"R","r":"v","o":4700,"unit":"ohm"},{"op":"assert","s":"C","r":"v","o":0.0001,"unit":"F"}]"#.into(),
                commands: vec![],
                results: vec![],
                kernel_ms: 0.2,
            }],
            verified_math: Some(json!({"ok": true, "kind": "scalar", "value": 0.47, "unit": "s"})),
            canvas_code: Some("r=0.2; g=0.5; b=0.8".into()),
            canvas_sha256: Some("abc123".into()),
            canvas_scalars: HashMap::new(),
            canvas_labels: Vec::new(),
            figure: Some(json!([{"op": "figure", "code": "curve(t, t, 0, 1)"}])),
            number_check: Some(NumberCheck { from_engine: 1, ..Default::default() }),
            thinking: String::new(),
            process_log: Vec::new(),
            compare_off_reply: None,
            compare_off_usage: None,
            compare_total_delta_pct: None,
            compare_out_delta_pct: None,
            compare_use_off_in_context: false,
            compare_off_check: None,
        };

        let graph = build_session_board(&[turn]);
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Prompt && n.items.len() == 2));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::VerifiedMath));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Equation && n.equations[0].contains(r"\tau")));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Diagram));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Steps && n.items.len() == 2));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Schematic && n.body.contains("[R]")));
        assert!(graph.nodes.iter().any(|n| n.kind == BoardNodeKind::Theory));
        assert!(graph.edges.len() >= 5);
        let math = graph.nodes.iter().find(|n| n.kind == BoardNodeKind::VerifiedMath).unwrap();
        assert_eq!(math.results, [json!({"code": "R*C", "result": {"ok": true, "kind": "scalar", "value": 0.47, "unit": "s"}})]);
        let plot = graph.nodes.iter().find(|n| n.kind == BoardNodeKind::Figure).unwrap();
        assert!(plot.figure.is_some());
        let text = graph.nodes.iter().find(|n| n.kind == BoardNodeKind::Theory).unwrap();
        assert_eq!(text.number_check.as_ref().unwrap().from_engine, 1);
    }
}
