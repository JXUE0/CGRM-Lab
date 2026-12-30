//! CGRM-Lab v0.2 — Tauri v2 + Pure-Rust Exact-Science Blackboard & Backpack Studio.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod board;
mod canvas_dsl;
mod coprocessor;
mod format;
mod llm_client;
mod orchestrator;
mod proxy_bridge;
mod sci_module;
mod storage;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use serde::Serialize;
use serde_json::{json, Value};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::board::{build_session_board, BoardGraph};
use crate::canvas_dsl::{encode_png_rgba, render_canvas_with_labels, CanvasLabel};
use crate::coprocessor::ModuleRegistry;
use crate::llm_client::{probe_endpoint, ChatMsg, EndpointConfig};
use crate::orchestrator::{run_compare, run_turn, ProgressEvent};
use crate::proxy_bridge::{ProxyHandle, ProxyTelemetryEvent, SharedProxyState};
use crate::storage::{
    delete_session, load_config, load_sessions, save_config, save_session, AppConfig, ChatSession,
    StoredTurn,
};

struct PresetDef {
    label: &'static str,
    subtitle: &'static str,
    prompt: &'static str,
}

const PRESETS: &[PresetDef] = &[
    PresetDef {
        label: "Pendulum ± Error (SI)",
        subtitle: "SI units + Cl(0,0,1) RSS uncertainty",
        prompt: "A simple pendulum has length L = 145 +/- 0.4 cm under standard gravity g_0. Compute its exact period T in SI seconds, RSS uncertainty, dominant error source, and briefly explain the small-angle approximation.",
    },
    PresetDef {
        label: "N2 Gas RMS Speed (25 °C)",
        subtitle: "CODATA 2022 + IUPAC molar_mass(N2)",
        prompt: "Compute the exact RMS speed of N2 gas at T = 25 degC in SI m/s using CODATA constants and IUPAC molar_mass(N2), and list the kinetic theory steps.",
    },
    PresetDef {
        label: "Dipole + Field Plot + Theory",
        subtitle: "Combined float64 math + CGRM-Canvas",
        prompt: "Compute the electric dipole potential at (0.2, 0.3) from +1 at (-0.55, 0) and -1 at (+0.55, 0), explain equipotential contours briefly, and draw the dipole field on CGRM canvas.",
    },
    PresetDef {
        label: "Solar System + Kepler Law",
        subtitle: "Concentric orbits SDF + labeled diagram",
        prompt: "Draw a clean solar system diagram with a central star, 3 concentric orbits and planets on CGRM canvas with labels, and explain Kepler's third law with a short structured summary.",
    },
    PresetDef {
        label: "RC Circuit Schematic + τ",
        subtitle: "Math + labeled Canvas diagram + lab guide",
        prompt: "Given R = 4700 ohm and C = 0.0001 F, compute the RC time constant tau = R * C in seconds, draw a labeled RC low-pass circuit diagram on CGRM canvas using grid/rect/line/arrow primitives and canvas labels ('Vin', 'R=4.7kΩ', 'C=100µF', 'Vout'), and write step-by-step lab measurement instructions with an ASCII schematic.",
    },
    PresetDef {
        label: "Kepler Root + Gaussian Integral",
        subtitle: "Dual Newton-Raphson + Gauss-Legendre",
        prompt: "Solve Kepler's equation x - 0.2*sin(x) - 1 = 0 near x0 = 1, and compute the exact Gaussian integral integrate(exp(-(x**2)), x, 0, 1).",
    },
];

struct AppState {
    config: Mutex<AppConfig>,
    sessions: Mutex<Vec<ChatSession>>,
    registry: Arc<ModuleRegistry>,
    cancel_flag: Mutex<Arc<AtomicBool>>,
    proxy_state: Arc<RwLock<SharedProxyState>>,
    proxy_handle: Mutex<Option<ProxyHandle>>,
}

fn new_session() -> ChatSession {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    ChatSession {
        id: format!("s_{ts}"),
        title: "New scientific board".into(),
        turns: Vec::new(),
    }
}

fn png_to_data_url(width: u32, height: u32, rgba: &[u8]) -> Result<String, String> {
    let bytes = encode_png_rgba(width, height, rgba)?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    Ok(format!("data:image/png;base64,{b64}"))
}

#[derive(Serialize)]
struct PresetDto {
    label: &'static str,
    subtitle: &'static str,
    prompt: &'static str,
}

#[tauri::command]
fn get_bootstrap(state: State<'_, AppState>) -> Value {
    let cfg = state.config.lock().unwrap().clone();
    let sessions = state.sessions.lock().unwrap().clone();
    let proxy_running = state.proxy_handle.lock().unwrap().is_some();
    let presets: Vec<PresetDto> = PRESETS
        .iter()
        .map(|p| PresetDto {
            label: p.label,
            subtitle: p.subtitle,
            prompt: p.prompt,
        })
        .collect();
    json!({
        "version": env!("CARGO_PKG_VERSION"),
        "config": cfg,
        "sessions": sessions,
        "presets": presets,
        "proxy_running": proxy_running,
    })
}

#[tauri::command]
async fn probe_llm(endpoint: EndpointConfig) -> Value {
    let res = tauri::async_runtime::spawn_blocking(move || probe_endpoint(&endpoint))
        .await
        .map_err(|e| format!("Join error: {e}"))
        .and_then(|r| r);
    match res {
        Ok((models, latency_ms)) => json!({
            "ok": true,
            "models": models,
            "latency_ms": (latency_ms * 10.0).round() / 10.0,
        }),
        Err(err) => json!({
            "ok": false,
            "error": err,
        }),
    }
}

#[tauri::command]
fn save_app_config(state: State<'_, AppState>, config: AppConfig) -> Result<(), String> {
    {
        let mut g = state.config.lock().unwrap();
        *g = config.clone();
    }
    if let Ok(mut pg) = state.proxy_state.write() {
        pg.endpoint = config.endpoint.clone();
        pg.toggles = config.toggles.clone();
    }
    save_config(&config)
}

#[tauri::command]
fn create_session_cmd(state: State<'_, AppState>) -> ChatSession {
    let s = new_session();
    let mut list = state.sessions.lock().unwrap();
    list.insert(0, s.clone());
    s
}

#[tauri::command]
fn delete_session_cmd(state: State<'_, AppState>, id: String) -> Vec<ChatSession> {
    delete_session(&id);
    let mut list = state.sessions.lock().unwrap();
    list.retain(|s| s.id != id);
    if list.is_empty() {
        list.push(new_session());
    }
    list.clone()
}

#[tauri::command]
fn delete_turn_cmd(
    state: State<'_, AppState>,
    session_id: String,
    turn_index: usize,
) -> Result<Value, String> {
    let mut list = state.sessions.lock().unwrap();
    if let Some(sess) = list.iter_mut().find(|s| s.id == session_id) {
        if turn_index < sess.turns.len() {
            sess.turns.remove(turn_index);
            if sess.turns.is_empty() {
                sess.title = "New scientific board".into();
                delete_session(&sess.id);
            } else {
                save_session(sess)?;
            }
            let board = build_session_board(&sess.turns);
            return Ok(json!({"session": sess.clone(), "board": board}));
        }
    }
    Err("Turn not found.".into())
}

#[tauri::command]
fn clear_session_cmd(state: State<'_, AppState>, session_id: String) -> Result<Value, String> {
    let mut list = state.sessions.lock().unwrap();
    if let Some(sess) = list.iter_mut().find(|s| s.id == session_id) {
        sess.turns.clear();
        sess.title = "New scientific board".into();
        delete_session(&sess.id);
        let board = build_session_board(&sess.turns);
        return Ok(json!({"session": sess.clone(), "board": board}));
    }
    Err("Session not found.".into())
}

#[tauri::command]
fn toggle_compare_context_cmd(
    state: State<'_, AppState>,
    session_id: String,
    turn_index: usize,
    use_off: bool,
) -> Result<(), String> {
    let mut list = state.sessions.lock().unwrap();
    if let Some(sess) = list.iter_mut().find(|s| s.id == session_id) {
        if let Some(t) = sess.turns.get_mut(turn_index) {
            t.compare_use_off_in_context = use_off;
            save_session(sess)?;
        }
    }
    Ok(())
}

#[tauri::command]
fn get_session_board(state: State<'_, AppState>, session_id: String) -> BoardGraph {
    let list = state.sessions.lock().unwrap();
    if let Some(sess) = list.iter().find(|s| s.id == session_id) {
        build_session_board(&sess.turns)
    } else {
        BoardGraph::default()
    }
}

#[tauri::command]
async fn render_canvas_preview(
    code: String,
    scalars: HashMap<String, f64>,
    labels: Vec<CanvasLabel>,
    width: u32,
    height: u32,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let r = render_canvas_with_labels(&code, width, height, &scalars, &labels)?;
        let data_url = png_to_data_url(r.width, r.height, &r.rgba)?;
        Ok(json!({
            "data_url": data_url,
            "sha256": r.sha256,
            "render_ms": r.render_ms,
            "width": r.width,
            "height": r.height,
        }))
    })
    .await
    .map_err(|e| format!("Render thread failed: {e}"))?
}

#[tauri::command]
async fn export_canvas_png_cmd(
    code: String,
    scalars: HashMap<String, f64>,
    labels: Vec<CanvasLabel>,
    width: u32,
    height: u32,
) -> Result<Value, String> {
    tauri::async_runtime::spawn_blocking(move || {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name(&format!("cgrm-canvas-{width}x{height}.png"))
            .save_file()
        else {
            return Ok(json!({"cancelled": true}));
        };
        let r = render_canvas_with_labels(&code, width, height, &scalars, &labels)?;
        let bytes = encode_png_rgba(r.width, r.height, &r.rgba)?;
        std::fs::write(&path, bytes).map_err(|e| format!("Write error: {e}"))?;
        Ok(json!({
            "cancelled": false,
            "path": path.display().to_string(),
            "width": r.width,
            "height": r.height,
            "render_ms": r.render_ms,
            "sha256": r.sha256,
        }))
    })
    .await
    .map_err(|e| format!("Export thread failed: {e}"))?
}

#[tauri::command]
fn cancel_turn_cmd(state: State<'_, AppState>) {
    if let Ok(g) = state.cancel_flag.lock() {
        g.store(true, Ordering::Relaxed);
    }
}

#[tauri::command]
fn toggle_proxy_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    enable: bool,
    port: u16,
) -> Result<Value, String> {
    let mut handle_guard = state.proxy_handle.lock().unwrap();
    if !enable {
        if let Some(mut h) = handle_guard.take() {
            h.stop();
        }
        return Ok(json!({"running": false}));
    }
    if let Some(ref h) = *handle_guard {
        return Ok(json!({"running": true, "port": h.port}));
    }
    let (tx, rx) = mpsc::channel::<ProxyTelemetryEvent>();
    let app_ev = app.clone();
    thread::spawn(move || {
        for ev in rx {
            let _ = app_ev.emit(
                "proxy:telemetry",
                json!({
                    "cgrm_used": ev.cgrm_used,
                    "ops": ev.ops,
                    "prompt_tokens": ev.prompt_tokens,
                    "completion_tokens": ev.completion_tokens,
                    "total_tokens": ev.total_tokens,
                    "kernel_ms": ev.kernel_ms,
                    "canvas_ms": ev.canvas_ms,
                }),
            );
        }
    });
    let h = ProxyHandle::start(
        port,
        Arc::clone(&state.proxy_state),
        Arc::clone(&state.registry),
        tx,
        None,
    )?;
    let bound = h.port;
    *handle_guard = Some(h);
    Ok(json!({"running": true, "port": bound}))
}

#[tauri::command]
fn send_turn_cmd(
    app: AppHandle,
    state: State<'_, AppState>,
    session_id: String,
    prompt: String,
    compare: bool,
) -> Result<(), String> {
    let prompt_trimmed = prompt.trim().to_string();
    if prompt_trimmed.is_empty() {
        return Err("Prompt is empty.".into());
    }
    let cfg = state.config.lock().unwrap().clone();
    let history: Vec<ChatMsg> = {
        let list = state.sessions.lock().unwrap();
        let mut msgs = Vec::new();
        if let Some(sess) = list.iter().find(|s| s.id == session_id) {
            for t in &sess.turns {
                msgs.push(ChatMsg {
                    role: "user".into(),
                    content: t.user_prompt.clone(),
                });
                let reply = if t.compare_use_off_in_context {
                    t.compare_off_reply
                        .clone()
                        .unwrap_or_else(|| t.assistant_reply.clone())
                } else {
                    t.assistant_reply.clone()
                };
                msgs.push(ChatMsg {
                    role: "assistant".into(),
                    content: reply,
                });
            }
        }
        msgs
    };

    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut cg = state.cancel_flag.lock().unwrap();
        cg.store(true, Ordering::Relaxed);
        *cg = Arc::clone(&cancel);
    }
    let registry = Arc::clone(&state.registry);
    let app_handle = app.clone();

    thread::spawn(move || {
        if compare {
            let (tx, rx) = mpsc::channel::<ProgressEvent>();
            let app_fwd = app_handle.clone();
            let sid_fwd = session_id.clone();
            let prompt_fwd = prompt_trimmed.clone();
            let fwd = thread::spawn(move || {
                for ev in rx {
                    match ev {
                        ProgressEvent::CompareDelta { is_on, text } => {
                            let _ = app_fwd.emit(
                                "turn:compare_delta",
                                json!({"is_on": is_on, "text": text}),
                            );
                        }
                        ProgressEvent::CompareDone(res) => match res {
                            Ok(cmp) => {
                                let canvas_url = cmp.on.canvas_render.as_ref().and_then(|r| {
                                    png_to_data_url(r.width, r.height, &r.rgba).ok()
                                });
                                let stored = StoredTurn {
                                    user_prompt: prompt_fwd.clone(),
                                    assistant_reply: cmp.on.reply,
                                    status: cmp.on.status,
                                    usage: cmp.on.usage,
                                    llm_ms: cmp.on.llm_ms,
                                    kernel_ms: cmp.on.kernel_ms,
                                    canvas_ms: cmp.on.canvas_ms,
                                    rounds: cmp.on.rounds,
                                    trace: cmp.on.trace,
                                    verified_math: cmp.on.verified_math,
                                    canvas_code: cmp.on.canvas_code,
                                    canvas_sha256: cmp.on.canvas_render.map(|r| r.sha256),
                                    canvas_scalars: cmp.on.canvas_scalars,
                                    canvas_labels: cmp.on.canvas_labels,
                                    thinking: cmp.on.thinking,
                                    process_log: cmp.on.process_log,
                                    compare_off_reply: Some(cmp.off.reply),
                                    compare_off_usage: Some(cmp.off.usage),
                                    compare_total_delta_pct: cmp.total_token_delta_pct,
                                    compare_out_delta_pct: cmp.out_token_delta_pct,
                                    compare_use_off_in_context: false,
                                };
                                let (updated_session, board) =
                                    persist_turn_to_state(&app_fwd, &sid_fwd, stored);
                                let _ = app_fwd.emit(
                                    "turn:done",
                                    json!({
                                        "ok": true,
                                        "session": updated_session,
                                        "board": board,
                                        "latest_canvas_url": canvas_url,
                                    }),
                                );
                            }
                            Err(e) => {
                                let _ = app_fwd.emit("turn:done", json!({"ok": false, "error": e}));
                            }
                        },
                        _ => {}
                    }
                }
            });
            run_compare(
                &cfg.endpoint,
                &history,
                &prompt_trimmed,
                &cfg.toggles,
                &registry,
                &cancel,
                tx,
            );
            let _ = fwd.join();
        } else {
            let app_ev = app_handle.clone();
            let res = run_turn(
                &cfg.endpoint,
                &history,
                &prompt_trimmed,
                &cfg.toggles,
                &registry,
                &cancel,
                |ev| match ev {
                    ProgressEvent::StatusText(s) => {
                        let _ = app_ev.emit("turn:status", json!({"text": s}));
                    }
                    ProgressEvent::ProcessStep(s) => {
                        let _ = app_ev.emit("turn:step", json!({"text": s}));
                    }
                    ProgressEvent::ThinkingDelta(d) => {
                        let _ = app_ev.emit("turn:thinking", json!({"text": d}));
                    }
                    ProgressEvent::StreamDelta(d) => {
                        let _ = app_ev.emit("turn:delta", json!({"text": d}));
                    }
                    ProgressEvent::LiveMath(v) => {
                        let _ = app_ev.emit("turn:live_math", v);
                    }
                    ProgressEvent::LiveCanvas { render } => {
                        if let Ok(url) = png_to_data_url(render.width, render.height, &render.rgba) {
                            let _ = app_ev.emit(
                                "turn:live_canvas",
                                json!({
                                    "data_url": url,
                                    "sha256": render.sha256,
                                    "render_ms": render.render_ms,
                                    "width": render.width,
                                    "height": render.height,
                                }),
                            );
                        }
                    }
                    _ => {}
                },
            );

            match res {
                Ok(out) => {
                    let canvas_url = out
                        .canvas_render
                        .as_ref()
                        .and_then(|r| png_to_data_url(r.width, r.height, &r.rgba).ok());
                    let stored = StoredTurn {
                        user_prompt: prompt_trimmed,
                        assistant_reply: out.reply,
                        status: out.status,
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
                        thinking: out.thinking,
                        process_log: out.process_log,
                        compare_off_reply: None,
                        compare_off_usage: None,
                        compare_total_delta_pct: None,
                        compare_out_delta_pct: None,
                        compare_use_off_in_context: false,
                    };
                    let (updated_session, board) =
                        persist_turn_to_state(&app_handle, &session_id, stored);
                    let _ = app_handle.emit(
                        "turn:done",
                        json!({
                            "ok": true,
                            "session": updated_session,
                            "board": board,
                            "latest_canvas_url": canvas_url,
                        }),
                    );
                }
                Err(e) => {
                    let _ = app_handle.emit("turn:done", json!({"ok": false, "error": e}));
                }
            }
        }
    });

    Ok(())
}

fn persist_turn_to_state(
    app: &AppHandle,
    session_id: &str,
    turn: StoredTurn,
) -> (Option<ChatSession>, BoardGraph) {
    let state = app.state::<AppState>();
    let mut list = state.sessions.lock().unwrap();
    if let Some(sess) = list.iter_mut().find(|s| s.id == session_id) {
        if sess.turns.is_empty() {
            let count = turn.user_prompt.chars().count();
            let short: String = turn.user_prompt.chars().take(36).collect();
            sess.title = if count > 36 {
                format!("{short}...")
            } else {
                short
            };
        }
        sess.turns.push(turn);
        let _ = save_session(sess);
        let board = build_session_board(&sess.turns);
        return (Some(sess.clone()), board);
    }
    (None, BoardGraph::default())
}

fn main() {
    let config = load_config();
    let mut sessions = load_sessions();
    if sessions.is_empty() || !sessions[0].turns.is_empty() {
        sessions.insert(0, new_session());
    }
    let proxy_state = Arc::new(RwLock::new(SharedProxyState {
        endpoint: config.endpoint.clone(),
        toggles: config.toggles.clone(),
    }));
    let app_state = AppState {
        config: Mutex::new(config),
        sessions: Mutex::new(sessions),
        registry: Arc::new(ModuleRegistry::default_scientific()),
        cancel_flag: Mutex::new(Arc::new(AtomicBool::new(false))),
        proxy_state,
        proxy_handle: Mutex::new(None),
    };

    tauri::Builder::default()
        .manage(app_state)
        .invoke_handler(tauri::generate_handler![
            get_bootstrap,
            probe_llm,
            save_app_config,
            create_session_cmd,
            delete_session_cmd,
            delete_turn_cmd,
            clear_session_cmd,
            toggle_compare_context_cmd,
            get_session_board,
            render_canvas_preview,
            export_canvas_png_cmd,
            cancel_turn_cmd,
            toggle_proxy_cmd,
            send_turn_cmd,
        ])
        .run(tauri::generate_context!())
        .expect("error while running CGRM-Lab Tauri application");
}
