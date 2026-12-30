//! Multi-round CGRM backpack orchestrator and parallel A/B Compare runner.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use cgrm::proxy::extract_cgrm_blocks;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::canvas_dsl::{CanvasLabel, CanvasRender};
use crate::coprocessor::{ModuleRegistry, ModuleToggles, RoutingMode, TurnContext};
use crate::llm_client::{chat_completion_stream_ex, ChatMsg, EndpointConfig, TokenUsage};

const MAX_TOOL_ROUNDS: usize = 3;
const COMPILER_MAX_TOKENS: u32 = 2048;
const FINAL_MAX_TOKENS: u32 = 1600;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TurnStatus {
    CgrmUsed(Vec<String>),
    PassiveBypassed,
    OffUnassisted,
    CompilerTruncated(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TraceStep {
    pub round: usize,
    pub raw_block: String,
    pub results: Vec<Value>,
    pub kernel_ms: f64,
}

#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub reply: String,
    pub status: TurnStatus,
    pub usage: TokenUsage,
    pub llm_ms: f64,
    pub kernel_ms: f64,
    pub canvas_ms: f64,
    pub rounds: usize,
    pub trace: Vec<TraceStep>,
    pub verified_math: Option<Value>,
    pub canvas_code: Option<String>,
    pub canvas_labels: Vec<CanvasLabel>,
    pub canvas_render: Option<CanvasRender>,
    pub canvas_scalars: HashMap<String, f64>,
    pub thinking: String,
    pub process_log: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct CompareOutcome {
    pub off: TurnOutcome,
    pub on: TurnOutcome,
    pub total_token_delta_pct: Option<f64>,
    pub out_token_delta_pct: Option<f64>,
}

#[derive(Debug)]
pub enum ProgressEvent {
    StatusText(String),
    ProcessStep(String),
    ThinkingDelta(String),
    StreamDelta(String),
    LiveMath(Value),
    LiveCanvas {
        render: CanvasRender,
    },
    CompareDelta { is_on: bool, text: String },
    CompareDone(Result<CompareOutcome, String>),
}

fn sanitize_visible_reply(text: &str) -> String {
    text.replace("<res>", "")
        .replace("</res>", "")
        .trim()
        .to_string()
}

/// Fallback for base models that emit a raw or fenced JSON array of CGRM commands
/// on Turn 1 without wrapping it in `<cgrm>...</cgrm>`.
fn extract_fallback_json_commands(content: &str) -> Option<String> {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return None;
    }
    let start = trimmed.find('[')?;
    let end = trimmed.rfind(']')?;
    if end <= start {
        return None;
    }
    let slice = &trimmed[start..=end];
    let val: Value = serde_json::from_str(slice).ok()?;
    let arr = val.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let valid_ops = ["assert", "eval", "query", "state", "canvas", "explain"];
    let all_valid = arr.iter().all(|item| {
        item.get("op")
            .and_then(|v| v.as_str())
            .map(|op| valid_ops.contains(&op))
            .unwrap_or(false)
    });
    if all_valid {
        Some(slice.to_string())
    } else {
        None
    }
}

fn parse_cgrm_block_json(raw: &str) -> Result<Vec<Value>, String> {
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();
    if cleaned.is_empty() || cleaned == "[]" {
        return Ok(Vec::new());
    }
    if let Ok(val) = serde_json::from_str::<Value>(cleaned) {
        return match val {
            Value::Array(arr) => Ok(arr),
            Value::Object(_) => Ok(vec![val]),
            _ => Err("CGRM block JSON must be an array or command object.".into()),
        };
    }
    // Try extracting outermost [...] if trailing text slipped into block
    if let (Some(a), Some(b)) = (cleaned.find('['), cleaned.rfind(']')) {
        if a < b {
            if let Ok(Value::Array(arr)) = serde_json::from_str::<Value>(&cleaned[a..=b]) {
                return Ok(arr);
            }
        }
    }
    if cleaned.contains('[') && !cleaned.trim_end().ends_with(']') {
        Err("Compiler JSON truncated before closing ']' (max_tokens reached).".into())
    } else {
        Err("Compiler emitted invalid JSON inside <cgrm> block.".into())
    }
}

pub fn run_turn<F: FnMut(ProgressEvent)>(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    toggles: &ModuleToggles,
    registry: &ModuleRegistry,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) -> Result<TurnOutcome, String> {
    let active_ids = registry.active_ids_for_prompt(prompt, toggles);

    // Passive / Off fast-path: zero system injection, direct SSE streaming
    if active_ids.is_empty() {
        let mut msgs = history.to_vec();
        msgs.push(ChatMsg {
            role: "user".into(),
            content: prompt.to_string(),
        });
        let (status, step_msg) = if toggles.mode == RoutingMode::Off {
            (
                TurnStatus::OffUnassisted,
                "Router: OFF — running unassisted baseline LLM".to_string(),
            )
        } else {
            (
                TurnStatus::PassiveBypassed,
                "Router: Passive fast-path (no math/canvas needed, 0 overhead)".to_string(),
            )
        };
        on_event(ProgressEvent::StatusText(step_msg.clone()));
        on_event(ProgressEvent::ProcessStep(step_msg.clone()));
        let comp = chat_completion_stream_ex(cfg, &msgs, FINAL_MAX_TOKENS, None, cancel, |delta, is_r| {
            if is_r {
                on_event(ProgressEvent::ThinkingDelta(delta.to_string()));
            } else {
                on_event(ProgressEvent::StreamDelta(delta.to_string()));
            }
        })?;
        return Ok(TurnOutcome {
            reply: comp.content,
            status,
            usage: comp.usage,
            llm_ms: comp.latency_ms,
            kernel_ms: 0.0,
            canvas_ms: 0.0,
            rounds: 1,
            trace: Vec::new(),
            verified_math: None,
            canvas_code: None,
            canvas_labels: Vec::new(),
            canvas_render: None,
            canvas_scalars: HashMap::new(),
            thinking: comp.reasoning,
            process_log: vec![step_msg],
        });
    }

    // Active backpack loop
    let sys_prompt = registry.build_system_prompt(&active_ids);
    let mut conv = Vec::with_capacity(history.len() + 6);
    conv.push(ChatMsg {
        role: "system".into(),
        content: sys_prompt,
    });
    conv.extend_from_slice(history);
    conv.push(ChatMsg {
        role: "user".into(),
        content: prompt.to_string(),
    });

    let mut ctx = TurnContext::new();
    let mut total_usage = TokenUsage::default();
    let mut total_llm_ms = 0.0;
    let mut total_kernel_ms = 0.0;
    let mut total_canvas_ms = 0.0;
    let mut trace: Vec<TraceStep> = Vec::new();
    let mut verified_math: Option<Value> = None;
    let mut used_sci = false;
    let mut used_canvas = false;
    let mut rounds = 0usize;
    let mut all_thinking = String::new();
    let mut process_log: Vec<String> = Vec::new();

    let route_step = format!("Router matched active modules: {}", active_ids.join(" + "));
    process_log.push(route_step.clone());
    on_event(ProgressEvent::ProcessStep(route_step));

    for round in 1..=MAX_TOOL_ROUNDS {
        rounds = round;
        let step_lbl = format!(
            "Round {round}/{MAX_TOOL_ROUNDS}: thinking & compiling <cgrm> ({})...",
            active_ids.join("+")
        );
        process_log.push(step_lbl.clone());
        on_event(ProgressEvent::StatusText(step_lbl.clone()));
        on_event(ProgressEvent::ProcessStep(step_lbl));

        let comp = chat_completion_stream_ex(
            cfg,
            &conv,
            COMPILER_MAX_TOKENS,
            Some("</cgrm>"),
            cancel,
            |delta, is_r| {
                if is_r {
                    on_event(ProgressEvent::ThinkingDelta(delta.to_string()));
                } else {
                    on_event(ProgressEvent::ThinkingDelta(delta.to_string()));
                }
            },
        )?;
        if !comp.reasoning.is_empty() {
            if !all_thinking.is_empty() {
                all_thinking.push('\n');
            }
            all_thinking.push_str(&comp.reasoning);
        }
        total_usage.add(&comp.usage);
        total_llm_ms += comp.latency_ms;

        let mut blocks = extract_cgrm_blocks(&comp.content);
        if blocks.is_empty() && !comp.content.contains("<cgrm>") {
            if let Some(recovered) = extract_fallback_json_commands(&comp.content) {
                let rec_msg = "Recovered raw JSON CGRM command array (model omitted <cgrm> tags).".to_string();
                process_log.push(rec_msg.clone());
                on_event(ProgressEvent::ProcessStep(rec_msg));
                blocks.push(recovered);
            }
        }
        if blocks.is_empty() {
            if comp.content.contains("<cgrm>") {
                let err = "Compiler emitted an empty or truncated <cgrm> tag.".to_string();
                process_log.push(format!("Error: {err}"));
                trace.push(TraceStep {
                    round,
                    raw_block: comp.content.clone(),
                    results: vec![json!({"ok": false, "code": "ERR_PARSE", "error": err})],
                    kernel_ms: 0.0,
                });
                let (canvas_code, canvas_labels, canvas_render) = ctx
                    .latest_canvas
                    .take()
                    .map(|(c, l, r)| (Some(c), l, Some(r)))
                    .unwrap_or((None, Vec::new(), None));
                return Ok(TurnOutcome {
                    reply: format!("CGRM compiler output could not be parsed: {err}"),
                    status: TurnStatus::CompilerTruncated(err),
                    usage: total_usage,
                    llm_ms: total_llm_ms,
                    kernel_ms: total_kernel_ms,
                    canvas_ms: total_canvas_ms,
                    rounds,
                    trace,
                    verified_math,
                    canvas_code,
                    canvas_labels,
                    canvas_render,
                    canvas_scalars: ctx.scalars,
                    thinking: all_thinking,
                    process_log,
                });
            }
            let reply = if comp.content.trim().is_empty() {
                process_log.push("Finished · Model returned empty content (stopped during thinking).".into());
                "The model finished without emitting a visible answer or <cgrm> command (inspect Thinking & Process above).".to_string()
            } else {
                process_log.push("Finished · Direct response (no <cgrm> commands emitted).".into());
                let clean = sanitize_visible_reply(&comp.content);
                on_event(ProgressEvent::StreamDelta(clean.clone()));
                clean
            };
            let status = build_used_status(used_sci, used_canvas);
            let (canvas_code, canvas_labels, canvas_render) = ctx
                .latest_canvas
                .take()
                .map(|(c, l, r)| (Some(c), l, Some(r)))
                .unwrap_or((None, Vec::new(), None));
            return Ok(TurnOutcome {
                reply,
                status,
                usage: total_usage,
                llm_ms: total_llm_ms,
                kernel_ms: total_kernel_ms,
                canvas_ms: total_canvas_ms,
                rounds,
                trace,
                verified_math,
                canvas_code,
                canvas_labels,
                canvas_render,
                canvas_scalars: ctx.scalars,
                thinking: all_thinking,
                process_log,
            });
        }

        let mut all_cmds = Vec::new();
        for b in &blocks {
            match parse_cgrm_block_json(b) {
                Ok(mut cmds) => all_cmds.append(&mut cmds),
                Err(err) => {
                    process_log.push(format!("Error: {err}"));
                    trace.push(TraceStep {
                        round,
                        raw_block: b.clone(),
                        results: vec![json!({"ok": false, "code": "ERR_PARSE", "error": err})],
                        kernel_ms: 0.0,
                    });
                    let (canvas_code, canvas_labels, canvas_render) = ctx
                        .latest_canvas
                        .take()
                        .map(|(c, l, r)| (Some(c), l, Some(r)))
                        .unwrap_or((None, Vec::new(), None));
                    return Ok(TurnOutcome {
                        reply: format!("CGRM compiler output could not be parsed: {err}"),
                        status: TurnStatus::CompilerTruncated(err),
                        usage: total_usage,
                        llm_ms: total_llm_ms,
                        kernel_ms: total_kernel_ms,
                        canvas_ms: total_canvas_ms,
                        rounds,
                        trace,
                        verified_math,
                        canvas_code,
                        canvas_labels,
                        canvas_render,
                        canvas_scalars: ctx.scalars,
                        thinking: all_thinking,
                        process_log,
                    });
                }
            }
        }

        if all_cmds.is_empty() {
            let s = "Model emitted <cgrm>[]</cgrm> — switching to direct answer.".to_string();
            process_log.push(s.clone());
            on_event(ProgressEvent::ProcessStep(s));
            conv.push(ChatMsg {
                role: "assistant".into(),
                content: comp.content,
            });
            conv.push(ChatMsg {
                role: "user".into(),
                content: "No tool commands were needed. Please write your concise final answer directly.".into(),
            });
            break;
        }

        let t_exec = Instant::now();
        let mut step_results = Vec::with_capacity(all_cmds.len());
        let mut had_error = false;
        let mut round_canvas_ms = 0.0;
        for cmd in &all_cmds {
            let op_name = cmd.get("op").and_then(|o| o.as_str()).unwrap_or("");
            if op_name == "canvas" {
                let draw_msg = "Drawing deterministic 480x270 image on CGRM-Canvas...".to_string();
                on_event(ProgressEvent::StatusText(draw_msg.clone()));
                on_event(ProgressEvent::ProcessStep(draw_msg));
            } else if matches!(op_name, "assert" | "eval") {
                on_event(ProgressEvent::StatusText("Computing exact float64 / SI verification in CGRM-Sci...".into()));
            }
            let res = registry.dispatch_command(&mut ctx, &active_ids, cmd);
            let ok = res["ok"].as_bool().unwrap_or(false);
            if !ok {
                had_error = true;
            } else {
                let kind = res.get("kind").and_then(|k| k.as_str()).unwrap_or("");
                if kind == "canvas" {
                    used_canvas = true;
                    if let Some(ms) = res.get("render_ms").and_then(|m| m.as_f64()) {
                        round_canvas_ms += ms;
                        total_canvas_ms += ms;
                        let done_msg = format!("CGRM-Canvas rendered 480x270 in {ms:.1} ms");
                        process_log.push(done_msg.clone());
                        on_event(ProgressEvent::ProcessStep(done_msg));
                    }
                    if let Some((ref _c, ref _l, ref r)) = ctx.latest_canvas {
                        on_event(ProgressEvent::LiveCanvas {
                            render: r.clone(),
                        });
                    }
                } else if kind != "explain" && matches!(op_name, "assert" | "eval" | "query" | "state") {
                    used_sci = true;
                    if matches!(kind, "dual" | "scalar" | "bool") {
                        verified_math = Some(res.clone());
                        on_event(ProgressEvent::LiveMath(res.clone()));
                        let m_msg = format!("CGRM-Sci verified {kind} result");
                        process_log.push(m_msg.clone());
                        on_event(ProgressEvent::ProcessStep(m_msg));
                    }
                }
            }
            step_results.push(res);
        }
        let step_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        total_kernel_ms += (step_ms - round_canvas_ms).max(0.0);
        trace.push(TraceStep {
            round,
            raw_block: blocks.join("\n"),
            results: step_results.clone(),
            kernel_ms: (step_ms * 1000.0).round() / 1000.0,
        });

        conv.push(ChatMsg {
            role: "assistant".into(),
            content: comp.content,
        });
        let res_json = serde_json::to_string(&step_results).unwrap_or_else(|_| "[]".into());
        if had_error && round < MAX_TOOL_ROUNDS {
            let retry_msg = format!("Guardrail triggered in round {round} — requesting self-correction...");
            process_log.push(retry_msg.clone());
            on_event(ProgressEvent::ProcessStep(retry_msg));
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "<res>{res_json}</res>\nOne or more commands returned ok=false. Emit a corrected <cgrm>[...]</cgrm> JSON array and STOP."
                ),
            });
            continue;
        } else if had_error {
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "<res>{res_json}</res>\nThe final verification round returned an error (ok=false). Report the error honestly and do NOT fabricate verified results."
                ),
            });
            break;
        } else {
            conv.push(ChatMsg {
                role: "user".into(),
                content: format!(
                    "Verified CGRM results:\n<res>{res_json}</res>\nNow write your clear, well-structured scientific answer in the SAME language as the user's question (theory, equations, steps or schematics if requested) using ONLY the verified numbers and SI units above. Do NOT emit <cgrm> or <res> tags."
                ),
            });
            break;
        }
    }

    // Stream final synthesis turn
    let synth_msg = "Writing verified explanation & theory...".to_string();
    process_log.push(synth_msg.clone());
    on_event(ProgressEvent::StatusText(synth_msg.clone()));
    on_event(ProgressEvent::ProcessStep(synth_msg));
    rounds += 1;
    let final_comp = chat_completion_stream_ex(cfg, &conv, FINAL_MAX_TOKENS, None, cancel, |delta, is_r| {
        if is_r {
            on_event(ProgressEvent::ThinkingDelta(delta.to_string()));
        } else {
            on_event(ProgressEvent::StreamDelta(delta.to_string()));
        }
    })?;
    if !final_comp.reasoning.is_empty() {
        if !all_thinking.is_empty() {
            all_thinking.push('\n');
        }
        all_thinking.push_str(&final_comp.reasoning);
    }
    total_usage.add(&final_comp.usage);
    total_llm_ms += final_comp.latency_ms;
    process_log.push("Completed · Verified response ready.".into());

    let (canvas_code, canvas_labels, canvas_render) = ctx
        .latest_canvas
        .take()
        .map(|(c, l, r)| (Some(c), l, Some(r)))
        .unwrap_or((None, Vec::new(), None));

    let cleaned_final = sanitize_visible_reply(&final_comp.content);
    let final_reply = if cleaned_final.is_empty() && (used_sci || used_canvas) {
        "Verified deterministically by CGRM. Inspect the Verified Exact Result / Diagram cards on the board.".to_string()
    } else {
        cleaned_final
    };

    Ok(TurnOutcome {
        reply: final_reply,
        status: build_used_status(used_sci, used_canvas),
        usage: total_usage,
        llm_ms: total_llm_ms,
        kernel_ms: total_kernel_ms,
        canvas_ms: total_canvas_ms,
        rounds,
        trace,
        verified_math,
        canvas_code,
        canvas_labels,
        canvas_render,
        canvas_scalars: ctx.scalars,
        thinking: all_thinking,
        process_log,
    })
}

fn build_used_status(used_sci: bool, used_canvas: bool) -> TurnStatus {
    let mut ops = Vec::new();
    if used_sci {
        ops.push("sci".to_string());
    }
    if used_canvas {
        ops.push("canvas".to_string());
    }
    if ops.is_empty() {
        TurnStatus::PassiveBypassed
    } else {
        TurnStatus::CgrmUsed(ops)
    }
}

fn pct_delta(baseline: u64, with_cgrm: u64) -> Option<f64> {
    if baseline == 0 {
        return None;
    }
    let diff = (with_cgrm as f64 - baseline as f64) / (baseline as f64) * 100.0;
    Some((diff * 10.0).round() / 10.0)
}

pub fn run_compare(
    cfg: &EndpointConfig,
    history: &[ChatMsg],
    prompt: &str,
    toggles: &ModuleToggles,
    registry: &Arc<ModuleRegistry>,
    cancel: &Arc<AtomicBool>,
    tx: Sender<ProgressEvent>,
) {
    let cfg_off = cfg.clone();
    let hist_off = history.to_vec();
    let prompt_off = prompt.to_string();
    let reg_off = Arc::clone(registry);
    let cancel_off = Arc::clone(cancel);
    let tx_off = tx.clone();

    let t_off = thread::spawn(move || {
        let off_toggles = ModuleToggles {
            sci: false,
            canvas: false,
            mode: RoutingMode::Off,
        };
        let res = run_turn(&cfg_off, &hist_off, &prompt_off, &off_toggles, &reg_off, &cancel_off, |ev| {
            if let ProgressEvent::StreamDelta(d) = ev {
                let _ = tx_off.send(ProgressEvent::CompareDelta { is_on: false, text: d });
            }
        });
        if res.is_err() {
            cancel_off.store(true, Ordering::Relaxed);
        }
        res
    });

    let cfg_on = cfg.clone();
    let hist_on = history.to_vec();
    let prompt_on = prompt.to_string();
    let mut on_toggles = toggles.clone();
    if on_toggles.mode == RoutingMode::Off {
        on_toggles.mode = RoutingMode::Auto;
    }
    let reg_on = Arc::clone(registry);
    let cancel_on = Arc::clone(cancel);
    let tx_on = tx.clone();

    let t_on = thread::spawn(move || {
        let res = run_turn(&cfg_on, &hist_on, &prompt_on, &on_toggles, &reg_on, &cancel_on, |ev| {
            if let ProgressEvent::StreamDelta(d) = ev {
                let _ = tx_on.send(ProgressEvent::CompareDelta { is_on: true, text: d });
            }
        });
        if res.is_err() {
            cancel_on.store(true, Ordering::Relaxed);
        }
        res
    });

    let res_off = t_off.join().unwrap_or_else(|_| Err("Baseline thread panicked.".into()));
    let res_on = t_on.join().unwrap_or_else(|_| Err("Backpack thread panicked.".into()));

    let outcome = match (res_off, res_on) {
        (Ok(off), Ok(on)) => {
            let cgrm_used = matches!(on.status, TurnStatus::CgrmUsed(_));
            let total_delta = if cgrm_used {
                pct_delta(off.usage.total_tokens, on.usage.total_tokens)
            } else {
                None
            };
            let out_delta = if cgrm_used {
                pct_delta(off.usage.completion_tokens, on.usage.completion_tokens)
            } else {
                None
            };
            Ok(CompareOutcome {
                off,
                on,
                total_token_delta_pct: total_delta,
                out_token_delta_pct: out_delta,
            })
        }
        (Err(e), _) | (_, Err(e)) => Err(e),
    };
    let _ = tx.send(ProgressEvent::CompareDone(outcome));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::Mutex;

    fn spawn_scripted_server(responses: Vec<(bool, String, u64, u64)>) -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let reqs = Arc::new(Mutex::new(Vec::new()));
        let reqs_c = Arc::clone(&reqs);
        let queue = Arc::new(Mutex::new(responses));
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut s = stream;
                let mut raw = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut expected_total: Option<usize> = None;
                loop {
                    let n = s.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    raw.extend_from_slice(&tmp[..n]);
                    if expected_total.is_none() {
                        if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                            let hdr = String::from_utf8_lossy(&raw[..pos]);
                            let cl = hdr
                                .lines()
                                .find_map(|l| {
                                    let (k, v) = l.split_once(':')?;
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        v.trim().parse::<usize>().ok()
                                    } else {
                                        None
                                    }
                                })
                                .unwrap_or(0);
                            expected_total = Some(pos + 4 + cl);
                        }
                    }
                    if let Some(tot) = expected_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                }
                let req = String::from_utf8_lossy(&raw).to_string();
                reqs_c.lock().unwrap().push(req);
                let next = {
                    let mut q = queue.lock().unwrap();
                    if q.is_empty() {
                        (false, "done".to_string(), 10, 5)
                    } else {
                        q.remove(0)
                    }
                };
                let (as_sse, text, pt, ct) = next;
                let resp = if as_sse {
                    let c_json = serde_json::to_string(&text).unwrap();
                    let body = format!(
                        "data: {{\"choices\":[{{\"delta\":{{\"content\":{c_json}}}}}]}}\n\ndata: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{pt},\"completion_tokens\":{ct},\"total_tokens\":{}}}}}\n\ndata: [DONE]\n\n",
                        pt + ct
                    );
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    let body = json!({
                        "choices": [{"message": {"role": "assistant", "content": text}}],
                        "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
                    })
                    .to_string();
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                };
                let _ = s.write_all(resp.as_bytes());
                let _ = s.flush();
            }
        });
        (format!("http://{addr}/v1"), reqs)
    }

    #[test]
    fn test_passive_bypass_zero_system_injection() {
        let (base, reqs) = spawn_scripted_server(vec![(true, "Entropy measures disorder.".into(), 20, 6)]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "What is entropy in one sentence?", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("passive");
        assert_eq!(out.status, TurnStatus::PassiveBypassed);
        assert_eq!(out.usage.total_tokens, 26);
        let captured = reqs.lock().unwrap();
        assert!(!captured[0].contains("<cgrm>"));
    }

    #[test]
    fn test_multi_round_self_correction_and_token_sum() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"},{"op":"assert","s":"t","r":"v","o":2,"unit":"s"},{"op":"eval","code":"d+t"}]</cgrm>"#.into(), 50, 30),
            (false, r#"<cgrm>[{"op":"assert","s":"d","r":"v","o":10,"unit":"m"},{"op":"assert","s":"t","r":"v","o":2,"unit":"s"},{"op":"eval","code":"d/t"}]</cgrm>"#.into(), 90, 28),
            (true, "Verified velocity is 5 m/s.".into(), 130, 10),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute d = 10 m, t = 2 s velocity", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("self-correct");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into()]));
        assert_eq!(out.usage.prompt_tokens, 270);
        assert_eq!(out.usage.completion_tokens, 68);
        assert_eq!(out.usage.total_tokens, 338);
        assert_eq!(out.verified_math.as_ref().unwrap()["unit"], "m/s");
    }

    #[test]
    fn test_combined_sci_and_canvas_turn() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"rad","r":"v","o":0.35},{"op":"eval","code":"2*pi*rad"},{"op":"canvas","code":"c=circle(x,y,0,0,rad); r=c; g=c*0.8; b=0.2"}]</cgrm>"#.into(), 60, 40),
            (true, "Circumference computed and circle drawn.".into(), 110, 12),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute 2*pi*0.35 and draw the circle", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("combined");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into(), "canvas".into()]));
        assert!(out.verified_math.is_some());
        assert!(out.canvas_render.is_some());
    }

    #[test]
    fn test_truncated_cgrm_json_surfaces_error() {
        let (base, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"canvas","code":"r=x"#.into(), 60, 450),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Draw the solar system", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("trunc");
        assert!(matches!(out.status, TurnStatus::CompilerTruncated(_)));
        assert!(!out.trace.is_empty());
    }

    #[test]
    fn test_compare_honest_token_deltas() {
        let (base, _) = spawn_scripted_server(vec![
            (true, "Passive reply 1".into(), 20, 40),
            (true, "Passive reply 2".into(), 20, 40),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = Arc::new(ModuleRegistry::default_scientific());
        let cancel = Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let toggles = ModuleToggles { sci: true, canvas: true, mode: RoutingMode::Auto };
        run_compare(&cfg, &[], "What is entropy?", &toggles, &reg, &cancel, tx);
        let done = rx
            .into_iter()
            .find_map(|e| match e {
                ProgressEvent::CompareDone(r) => Some(r),
                _ => None,
            })
            .unwrap()
            .expect("compare");
        assert_eq!(done.on.status, TurnStatus::PassiveBypassed);
        assert!(done.total_token_delta_pct.is_none());
        assert!(done.out_token_delta_pct.is_none());
    }

    #[test]
    fn test_empty_cgrm_tag_is_truncated_and_canvas_scalars_returned() {
        // 1. Empty / unclosed <cgrm> tag must surface CompilerTruncated, not PassiveBypassed
        let (base1, _) = spawn_scripted_server(vec![(false, "<cgrm>".into(), 20, 5)]);
        let cfg1 = EndpointConfig { base_url: base1, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out1 = run_turn(&cfg1, &[], "Calculate 2+2", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("empty tag");
        assert!(matches!(out1.status, TurnStatus::CompilerTruncated(_)));

        // 2. Combined turn must return canvas_scalars so export/reload reproduces exact SHA-256
        let (base2, _) = spawn_scripted_server(vec![
            (false, r#"<cgrm>[{"op":"assert","s":"rad","r":"v","o":0.35},{"op":"canvas","code":"c=circle(x,y,0,0,rad); r=c; g=c; b=0.2"}]</cgrm>"#.into(), 40, 30),
            (true, "Done.".into(), 70, 5),
        ]);
        let cfg2 = EndpointConfig { base_url: base2, ..Default::default() };
        let out2 = run_turn(&cfg2, &[], "Compute 0.35 and draw circle", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("scalars");
        assert!((out2.canvas_scalars["rad"] - 0.35).abs() < 1e-12);
    }

    #[test]
    fn test_sanitize_res_tags_and_fallback_bare_json_recovery() {
        assert_eq!(sanitize_visible_reply("\n<res>\nHello\n</res>\n"), "Hello");

        // Bare fenced JSON without <cgrm> tags should still execute deterministically
        let (base, _) = spawn_scripted_server(vec![
            (false, "```json\n[{\"op\":\"eval\",\"code\":\"6 * 7\"}]\n```".into(), 30, 15),
            (true, "<res>The exact verified answer is 42.</res>".into(), 50, 10),
        ]);
        let cfg = EndpointConfig { base_url: base, ..Default::default() };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let out = run_turn(&cfg, &[], "Compute 6 * 7", &ModuleToggles::default(), &reg, &cancel, |_| {}).expect("fallback");
        assert_eq!(out.status, TurnStatus::CgrmUsed(vec!["sci".into()]));
        assert_eq!(out.reply, "The exact verified answer is 42.");
        assert_eq!(out.verified_math.unwrap()["value"].as_f64().unwrap(), 42.0);
    }

    #[test]
    #[ignore]
    fn live_e2e_smoke_test() {
        let base_url = std::env::var("CGRM_LIVE_URL").unwrap_or_else(|_| "http://127.0.0.1:1337/v1".into());
        let model = std::env::var("CGRM_LIVE_MODEL").unwrap_or_else(|_| "qwen3.5-9b-generic-gpu".into());
        let prompt = std::env::var("CGRM_LIVE_PROMPT").unwrap_or_else(|_| {
            "Un péndulo simple tiene longitud L = 145 +/- 0.4 cm bajo gravedad estándar g_0. Calcula su periodo exacto T en segundos SI con incertidumbre RSS y dibuja el péndulo en CGRM canvas con etiquetas.".into()
        });
        let out_png = std::env::var("CGRM_LIVE_PNG").ok();
        let cfg = EndpointConfig { base_url, api_key: String::new(), model: model.clone(), temperature: 0.0 };
        let reg = ModuleRegistry::default_scientific();
        let cancel = Arc::new(AtomicBool::new(false));
        let toggles = ModuleToggles::default();
        let out = run_turn(&cfg, &[], &prompt, &toggles, &reg, &cancel, |ev| {
            if let ProgressEvent::ProcessStep(s) = ev {
                println!("  [STEP] {s}");
            }
        }).expect("live run_turn");
        println!("=== MODEL: {model} ===");
        println!("STATUS: {:?}", out.status);
        println!("USAGE: in={} out={} tot={} est={}", out.usage.prompt_tokens, out.usage.completion_tokens, out.usage.total_tokens, out.usage.estimated);
        println!("TIMING: llm={:.1}ms kernel={:.2}ms canvas={:.1}ms rounds={}", out.llm_ms, out.kernel_ms, out.canvas_ms, out.rounds);
        println!("VERIFIED_MATH: {:?}", out.verified_math);
        println!("CANVAS_CODE: {:?}", out.canvas_code);
        println!("CANVAS_LABELS: {:?}", out.canvas_labels);
        if let (Some(path), Some(ref r)) = (out_png, &out.canvas_render) {
            let png = crate::canvas_dsl::encode_png_rgba(r.width, r.height, &r.rgba).expect("encode png");
            std::fs::write(&path, png).expect("write png");
            println!("SAVED_PNG: {path} ({}x{}, sha256={})", r.width, r.height, &r.sha256[..12]);
        }
        let stored = crate::storage::StoredTurn {
            user_prompt: prompt,
            assistant_reply: out.reply.clone(),
            status: out.status.clone(),
            usage: out.usage,
            llm_ms: out.llm_ms,
            kernel_ms: out.kernel_ms,
            canvas_ms: out.canvas_ms,
            rounds: out.rounds,
            trace: out.trace,
            verified_math: out.verified_math,
            canvas_code: out.canvas_code,
            canvas_sha256: out.canvas_render.map(|r| r.sha256),
            canvas_scalars: out.canvas_scalars,
            canvas_labels: out.canvas_labels,
            thinking: out.thinking.clone(),
            process_log: out.process_log,
            compare_off_reply: None,
            compare_off_usage: None,
            compare_total_delta_pct: None,
            compare_out_delta_pct: None,
            compare_use_off_in_context: false,
        };
        let board = crate::board::build_session_board(&[stored]);
        println!("BOARD_NODES ({}): {:?}", board.nodes.len(), board.nodes.iter().map(|n| (&n.kind, &n.title)).collect::<Vec<_>>());
        println!("BOARD_EDGES ({}): {}", board.edges.len(), board.edges.len());
        println!("THINKING_LEN: {}", out.thinking.len());
        println!("THINKING_TAIL:\n{}", out.thinking.chars().rev().take(400).collect::<String>().chars().rev().collect::<String>());
        println!("REPLY_PREVIEW:\n{}", out.reply.chars().take(600).collect::<String>());
    }
}
