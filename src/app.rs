//! 3-pane pure-Rust `egui` / `eframe` scientific chat & CGRM backpack studio UI.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use eframe::egui::{
    self, Color32, ColorImage, Context, Frame, Margin, RichText, Rounding, ScrollArea, Stroke,
    TextEdit, TextureHandle, TextureOptions, Ui, Vec2,
};

use crate::canvas_dsl::{encode_png_rgba, render_canvas_code};
use crate::coprocessor::{ModuleRegistry, RoutingMode};
use crate::format::render_rich_blocks;
use crate::llm_client::{fetch_models, ChatMsg};
use crate::orchestrator::{
    run_compare, run_turn, CompareOutcome, ProgressEvent, TurnOutcome, TurnStatus,
};
use crate::proxy_bridge::{ProxyHandle, ProxyTelemetryEvent, SharedProxyState};
use crate::storage::{
    delete_session, load_config, load_sessions, save_config, save_session, AppConfig, ChatSession,
    StoredTurn,
};

// Atomic Chat-inspired dark scientific editorial palette
const BG_APP: Color32 = Color32::from_rgb(17, 19, 23); // #111317
const BG_PANEL: Color32 = Color32::from_rgb(24, 27, 34); // #181B22
const BG_CARD: Color32 = Color32::from_rgb(30, 35, 45); // #1E232D
const BG_USER: Color32 = Color32::from_rgb(26, 36, 48);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(44, 51, 66);
const INK_PRIMARY: Color32 = Color32::from_rgb(236, 242, 248);
const INK_MUTED: Color32 = Color32::from_rgb(148, 163, 184);
const TEAL_ACCENT: Color32 = Color32::from_rgb(20, 184, 166); // #14B8A6
const TEAL_BG: Color32 = Color32::from_rgb(15, 45, 46);
const RED_ACCENT: Color32 = Color32::from_rgb(239, 68, 68); // #EF4444
const RED_BG: Color32 = Color32::from_rgb(56, 24, 28);
const AMBER_ACCENT: Color32 = Color32::from_rgb(245, 158, 11);

struct Preset {
    label: &'static str,
    prompt: &'static str,
}

const PRESETS: &[Preset] = &[
    Preset {
        label: "Pendulum ± Error (SI)",
        prompt: "A simple pendulum has length L = 145 +/- 0.4 cm under standard gravity g_0. Compute its exact period T in SI seconds, RSS uncertainty, dominant error source, and briefly explain the small-angle approximation.",
    },
    Preset {
        label: "N2 Gas RMS Speed (25 °C)",
        prompt: "Compute the exact RMS speed of N2 gas at T = 25 degC in SI m/s using CODATA constants and IUPAC molar_mass(N2), and list the kinetic theory steps.",
    },
    Preset {
        label: "Dipole + Plot + Theory",
        prompt: "Compute the electric dipole potential at (0.2, 0.3) from +1 at (-0.55, 0) and -1 at (+0.55, 0), explain equipotential contours briefly, and draw the dipole field on CGRM canvas.",
    },
    Preset {
        label: "Solar System + Kepler",
        prompt: "Draw a clean solar system diagram with a central star, 3 concentric orbits and planets on CGRM canvas, and explain Kepler's third law with a short structured summary.",
    },
    Preset {
        label: "RC Circuit Schematic + τ",
        prompt: "Given R = 4700 ohm and C = 0.0001 F, compute the RC time constant tau = R * C in seconds, draw a clean RC low-pass circuit diagram on CGRM canvas using rect/line primitives, and write step-by-step lab measurement instructions with an ASCII schematic.",
    },
    Preset {
        label: "Kepler Root + Integral",
        prompt: "Solve Kepler's equation x - 0.2*sin(x) - 1 = 0 near x0 = 1, and compute the exact Gaussian integral integrate(exp(-(x**2)), x, 0, 1).",
    },
    Preset {
        label: "Passive Chat (0 overhead)",
        prompt: "In two concise sentences, what is the difference between precision and accuracy in experimental physics?",
    },
];

struct TelemetryStats {
    ui_turns: usize,
    ui_cgrm_active: usize,
    proxy_calls: usize,
    proxy_cgrm_active: usize,
    ui_prompt_tokens: u64,
    ui_completion_tokens: u64,
    ui_total_tokens: u64,
    ui_kernel_ms_sum: f64,
    ui_canvas_ms_sum: f64,
    proxy_prompt_tokens: u64,
    proxy_completion_tokens: u64,
    proxy_total_tokens: u64,
    proxy_kernel_ms_sum: f64,
    proxy_canvas_ms_sum: f64,
    last_compare_total_delta: Option<f64>,
    last_compare_out_delta: Option<f64>,
}

impl Default for TelemetryStats {
    fn default() -> Self {
        Self {
            ui_turns: 0,
            ui_cgrm_active: 0,
            proxy_calls: 0,
            proxy_cgrm_active: 0,
            ui_prompt_tokens: 0,
            ui_completion_tokens: 0,
            ui_total_tokens: 0,
            ui_kernel_ms_sum: 0.0,
            ui_canvas_ms_sum: 0.0,
            proxy_prompt_tokens: 0,
            proxy_completion_tokens: 0,
            proxy_total_tokens: 0,
            proxy_kernel_ms_sum: 0.0,
            proxy_canvas_ms_sum: 0.0,
            last_compare_total_delta: None,
            last_compare_out_delta: None,
        }
    }
}

impl TelemetryStats {
    fn prompt_tokens(&self) -> u64 { self.ui_prompt_tokens + self.proxy_prompt_tokens }
    fn completion_tokens(&self) -> u64 { self.ui_completion_tokens + self.proxy_completion_tokens }
    fn total_tokens(&self) -> u64 { self.ui_total_tokens + self.proxy_total_tokens }
    fn kernel_ms(&self) -> f64 { self.ui_kernel_ms_sum + self.proxy_kernel_ms_sum }
    fn canvas_ms(&self) -> f64 { self.ui_canvas_ms_sum + self.proxy_canvas_ms_sum }
}

pub struct CgrmLabApp {
    config: AppConfig,
    sessions: Vec<ChatSession>,
    active_session_idx: usize,
    available_models: Vec<String>,
    model_status: String,
    model_rx: Option<Receiver<Result<Vec<String>, String>>>,

    prompt_input: String,
    show_left: bool,
    show_right: bool,

    registry: Arc<ModuleRegistry>,
    is_running: bool,
    status_banner: String,
    cancel_flag: Arc<AtomicBool>,
    turn_rx: Option<Receiver<ProgressEvent>>,
    streaming_user_prompt: String,
    streaming_reply: String,
    streaming_compare_mode: bool,
    streaming_compare_off: String,
    streaming_compare_on: String,

    textures: HashMap<String, TextureHandle>,
    export_status: String,
    export_rx: Option<Receiver<Result<String, String>>>,

    proxy_state: Arc<RwLock<SharedProxyState>>,
    proxy_handle: Option<ProxyHandle>,
    proxy_telemetry_tx: Sender<ProxyTelemetryEvent>,
    proxy_telemetry_rx: Receiver<ProxyTelemetryEvent>,
    proxy_error: String,
    stats: TelemetryStats,
}

fn new_session() -> ChatSession {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    ChatSession {
        id: format!("s_{ts}"),
        title: "New scientific session".into(),
        turns: Vec::new(),
    }
}

impl CgrmLabApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        apply_dark_scientific_theme(&cc.egui_ctx);
        let config = load_config();
        let mut sessions = load_sessions();
        if sessions.is_empty() {
            sessions.push(new_session());
        }
        let proxy_state = Arc::new(RwLock::new(SharedProxyState {
            endpoint: config.endpoint.clone(),
            toggles: config.toggles.clone(),
        }));
        let (ptx, prx) = mpsc::channel();
        let mut app = Self {
            config,
            sessions,
            active_session_idx: 0,
            available_models: Vec::new(),
            model_status: "Ready".into(),
            model_rx: None,
            prompt_input: String::new(),
            show_left: true,
            show_right: true,
            registry: Arc::new(ModuleRegistry::default_scientific()),
            is_running: false,
            status_banner: "Idle · Select an endpoint and ask a scientific or visual question.".into(),
            cancel_flag: Arc::new(AtomicBool::new(false)),
            turn_rx: None,
            streaming_user_prompt: String::new(),
            streaming_reply: String::new(),
            streaming_compare_mode: false,
            streaming_compare_off: String::new(),
            streaming_compare_on: String::new(),
            textures: HashMap::new(),
            export_status: String::new(),
            export_rx: None,
            proxy_state,
            proxy_handle: None,
            proxy_telemetry_tx: ptx,
            proxy_telemetry_rx: prx,
            proxy_error: String::new(),
            stats: TelemetryStats::default(),
        };
        app.recompute_session_stats();
        app
    }

    fn sync_proxy_state(&self) {
        if let Ok(mut g) = self.proxy_state.write() {
            g.endpoint = self.config.endpoint.clone();
            g.toggles = self.config.toggles.clone();
        }
        let _ = save_config(&self.config);
    }

    fn recompute_session_stats(&mut self) {
        self.stats.ui_turns = 0;
        self.stats.ui_cgrm_active = 0;
        self.stats.ui_prompt_tokens = 0;
        self.stats.ui_completion_tokens = 0;
        self.stats.ui_total_tokens = 0;
        self.stats.ui_kernel_ms_sum = 0.0;
        self.stats.ui_canvas_ms_sum = 0.0;
        self.stats.last_compare_total_delta = None;
        self.stats.last_compare_out_delta = None;
        if let Some(sess) = self.sessions.get(self.active_session_idx) {
            for t in &sess.turns {
                self.stats.ui_turns += 1;
                if matches!(t.status, TurnStatus::CgrmUsed(_)) {
                    self.stats.ui_cgrm_active += 1;
                }
                self.stats.ui_prompt_tokens += t.usage.prompt_tokens;
                self.stats.ui_completion_tokens += t.usage.completion_tokens;
                self.stats.ui_total_tokens += t.usage.total_tokens;
                self.stats.ui_kernel_ms_sum += t.kernel_ms;
                self.stats.ui_canvas_ms_sum += t.canvas_ms;
                if t.compare_total_delta_pct.is_some() {
                    self.stats.last_compare_total_delta = t.compare_total_delta_pct;
                    self.stats.last_compare_out_delta = t.compare_out_delta_pct;
                }
            }
        }
    }

    fn build_history(&self) -> Vec<ChatMsg> {
        let mut msgs = Vec::new();
        if let Some(sess) = self.sessions.get(self.active_session_idx) {
            for t in &sess.turns {
                msgs.push(ChatMsg {
                    role: "user".into(),
                    content: t.user_prompt.clone(),
                });
                let assistant_content = if t.compare_use_off_in_context {
                    t.compare_off_reply
                        .clone()
                        .unwrap_or_else(|| t.assistant_reply.clone())
                } else {
                    t.assistant_reply.clone()
                };
                msgs.push(ChatMsg {
                    role: "assistant".into(),
                    content: assistant_content,
                });
            }
        }
        msgs
    }

    fn trigger_model_refresh(&mut self, ctx: &Context) {
        let cfg = self.config.endpoint.clone();
        let (tx, rx) = mpsc::channel();
        let egui_ctx = ctx.clone();
        self.model_status = "Fetching /models...".into();
        self.model_rx = Some(rx);
        thread::spawn(move || {
            let res = fetch_models(&cfg);
            let _ = tx.send(res);
            egui_ctx.request_repaint();
        });
    }

    fn start_send(&mut self, compare: bool, ctx: &Context) {
        let prompt = self.prompt_input.trim().to_string();
        if prompt.is_empty() || self.is_running {
            return;
        }
        self.sync_proxy_state();
        self.prompt_input.clear();
        self.is_running = true;
        self.streaming_user_prompt = prompt.clone();
        self.streaming_reply.clear();
        self.streaming_compare_mode = compare;
        self.streaming_compare_off.clear();
        self.streaming_compare_on.clear();
        self.status_banner = if compare {
            "Running A/B Compare (Off vs Backpack On) in parallel...".into()
        } else {
            "Starting turn...".into()
        };

        let cancel = Arc::new(AtomicBool::new(false));
        self.cancel_flag = Arc::clone(&cancel);
        let (tx, rx) = mpsc::channel();
        self.turn_rx = Some(rx);

        let cfg = self.config.endpoint.clone();
        let history = self.build_history();
        let toggles = self.config.toggles.clone();
        let registry = Arc::clone(&self.registry);
        let egui_ctx = ctx.clone();

        if compare {
            thread::spawn(move || {
                let (inner_tx, inner_rx) = mpsc::channel();
                let egui_c = egui_ctx.clone();
                let fwd_tx = tx.clone();
                let fwd = thread::spawn(move || {
                    for ev in inner_rx {
                        let _ = fwd_tx.send(ev);
                        egui_c.request_repaint();
                    }
                });
                run_compare(&cfg, &history, &prompt, &toggles, &registry, &cancel, inner_tx);
                let _ = fwd.join();
                egui_ctx.request_repaint();
            });
        } else {
            thread::spawn(move || {
                let tx_ev = tx.clone();
                let egui_c = egui_ctx.clone();
                let res = run_turn(&cfg, &history, &prompt, &toggles, &registry, &cancel, |ev| {
                    let _ = tx_ev.send(ev);
                    egui_c.request_repaint();
                });
                let _ = tx.send(ProgressEvent::TurnDone(res));
                egui_ctx.request_repaint();
            });
        }
    }

    fn cancel_active(&mut self) {
        self.cancel_flag.store(true, Ordering::Relaxed);
        // Immediately unlock the UI so blocking upstream reads never freeze the composer
        self.is_running = false;
        self.turn_rx = None;
        self.streaming_user_prompt.clear();
        self.streaming_reply.clear();
        self.streaming_compare_off.clear();
        self.streaming_compare_on.clear();
        self.status_banner = "Request cancelled.".into();
    }

    fn export_canvas_png(
        &mut self,
        code: String,
        scalars: HashMap<String, f64>,
        width: u32,
        height: u32,
        ctx: &Context,
    ) {
        let Some(path) = rfd::FileDialog::new()
            .add_filter("PNG Image", &["png"])
            .set_file_name(&format!("cgrm-canvas-{width}x{height}.png"))
            .save_file()
        else {
            return;
        };
        let (tx, rx) = mpsc::channel();
        self.export_rx = Some(rx);
        self.export_status = format!("Rendering deterministic {width}×{height} PNG...");
        let egui_ctx = ctx.clone();
        thread::spawn(move || {
            let res = render_canvas_code(&code, width, height, &scalars)
                .and_then(|r| {
                    let bytes = encode_png_rgba(r.width, r.height, &r.rgba)?;
                    std::fs::write(&path, bytes).map_err(|e| format!("Write error: {e}"))?;
                    Ok(format!(
                        "Saved {} ({}×{}, {:.1} ms, SHA-256 {}...)",
                        path.display(),
                        r.width,
                        r.height,
                        r.render_ms,
                        &r.sha256[..12]
                    ))
                });
            let _ = tx.send(res);
            egui_ctx.request_repaint();
        });
    }

    fn ensure_canvas_texture(
        &mut self,
        ctx: &Context,
        code: &str,
        scalars: &HashMap<String, f64>,
        key: &str,
    ) -> Option<&TextureHandle> {
        if !self.textures.contains_key(key) {
            if let Ok(r) = render_canvas_code(code, 480, 270, scalars) {
                let img = ColorImage::from_rgba_unmultiplied(
                    [r.width as usize, r.height as usize],
                    &r.rgba,
                );
                let tex = ctx.load_texture(key, img, TextureOptions::LINEAR);
                self.textures.insert(key.to_string(), tex);
            }
        }
        self.textures.get(key)
    }

    fn poll_background(&mut self, ctx: &Context) {
        // Model fetch
        if let Some(rx) = &self.model_rx {
            match rx.try_recv() {
                Ok(res) => {
                    match res {
                        Ok(list) => {
                            self.model_status = format!("{} model(s) loaded", list.len());
                            if !list.is_empty() && self.config.endpoint.model.trim().is_empty() {
                                self.config.endpoint.model = list[0].clone();
                            }
                            self.available_models = list;
                        }
                        Err(e) => self.model_status = e,
                    }
                    self.model_rx = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.model_status = "Model fetch worker disconnected.".into();
                    self.model_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        // Export PNG status
        if let Some(rx) = &self.export_rx {
            match rx.try_recv() {
                Ok(res) => {
                    self.export_status = match res {
                        Ok(msg) => msg,
                        Err(e) => format!("Export failed: {e}"),
                    };
                    self.export_rx = None;
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.export_status = "PNG export worker disconnected.".into();
                    self.export_rx = None;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
        }

        // Proxy telemetry events (stored separately so session switches never wipe proxy stats)
        while let Ok(ev) = self.proxy_telemetry_rx.try_recv() {
            self.stats.proxy_calls += 1;
            if ev.cgrm_used {
                self.stats.proxy_cgrm_active += 1;
            }
            self.stats.proxy_prompt_tokens += ev.prompt_tokens;
            self.stats.proxy_completion_tokens += ev.completion_tokens;
            self.stats.proxy_total_tokens += ev.total_tokens;
            self.stats.proxy_kernel_ms_sum += ev.kernel_ms;
            self.stats.proxy_canvas_ms_sum += ev.canvas_ms;
            let _ = ev.ops;
        }

        // Active chat/compare events
        let mut finished = false;
        let mut disconnected_err = false;
        let mut turn_result: Option<Result<TurnOutcome, String>> = None;
        let mut compare_result: Option<Result<CompareOutcome, String>> = None;

        if let Some(rx) = &self.turn_rx {
            loop {
                match rx.try_recv() {
                    Ok(ev) => match ev {
                        ProgressEvent::StatusText(s) => self.status_banner = s,
                        ProgressEvent::StreamDelta(d) => self.streaming_reply.push_str(&d),
                        ProgressEvent::CompareDelta { is_on, text } => {
                            if is_on {
                                self.streaming_compare_on.push_str(&text);
                            } else {
                                self.streaming_compare_off.push_str(&text);
                            }
                        }
                        ProgressEvent::TurnDone(r) => {
                            turn_result = Some(r);
                            finished = true;
                            break;
                        }
                        ProgressEvent::CompareDone(r) => {
                            compare_result = Some(r);
                            finished = true;
                            break;
                        }
                    },
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        finished = true;
                        disconnected_err = true;
                        break;
                    }
                }
            }
        }

        if finished {
            self.is_running = false;
            self.turn_rx = None;
            if disconnected_err && turn_result.is_none() && compare_result.is_none() {
                self.status_banner = "Worker thread exited unexpectedly.".into();
            } else if let Some(res) = turn_result {
                match res {
                    Ok(out) => {
                        if let Some((ref code, ref render)) = out.canvas_code.as_ref().zip(out.canvas_render.as_ref()) {
                            let img = ColorImage::from_rgba_unmultiplied(
                                [render.width as usize, render.height as usize],
                                &render.rgba,
                            );
                            let key = format!("sha_{}", render.sha256);
                            let tex = ctx.load_texture(&key, img, TextureOptions::LINEAR);
                            self.textures.insert(key, tex);
                            let _ = code;
                        }
                        let stored = StoredTurn {
                            user_prompt: self.streaming_user_prompt.clone(),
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
                            compare_off_reply: None,
                            compare_off_usage: None,
                            compare_total_delta_pct: None,
                            compare_out_delta_pct: None,
                            compare_use_off_in_context: false,
                        };
                        self.push_turn(stored);
                        self.status_banner = "Completed.".into();
                    }
                    Err(e) => {
                        self.status_banner = format!("Error: {e}");
                    }
                }
            } else if let Some(res) = compare_result {
                match res {
                    Ok(cmp) => {
                        if let Some(ref render) = cmp.on.canvas_render {
                            let img = ColorImage::from_rgba_unmultiplied(
                                [render.width as usize, render.height as usize],
                                &render.rgba,
                            );
                            let key = format!("sha_{}", render.sha256);
                            let tex = ctx.load_texture(&key, img, TextureOptions::LINEAR);
                            self.textures.insert(key, tex);
                        }
                        let stored = StoredTurn {
                            user_prompt: self.streaming_user_prompt.clone(),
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
                            compare_off_reply: Some(cmp.off.reply),
                            compare_off_usage: Some(cmp.off.usage),
                            compare_total_delta_pct: cmp.total_token_delta_pct,
                            compare_out_delta_pct: cmp.out_token_delta_pct,
                            compare_use_off_in_context: false,
                        };
                        self.push_turn(stored);
                        self.status_banner = "A/B comparison completed.".into();
                    }
                    Err(e) => {
                        self.status_banner = format!("Compare error: {e}");
                    }
                }
            }
            self.streaming_user_prompt.clear();
            self.streaming_reply.clear();
            self.streaming_compare_off.clear();
            self.streaming_compare_on.clear();
        }
    }

    fn push_turn(&mut self, turn: StoredTurn) {
        if let Some(sess) = self.sessions.get_mut(self.active_session_idx) {
            if sess.turns.is_empty() {
                let short: String = turn.user_prompt.chars().take(34).collect();
                sess.title = if turn.user_prompt.len() > 34 {
                    format!("{short}...")
                } else {
                    short
                };
            }
            sess.turns.push(turn);
            let _ = save_session(sess);
        }
        self.recompute_session_stats();
    }

    fn toggle_proxy(&mut self, ctx: &Context) {
        if let Some(mut handle) = self.proxy_handle.take() {
            handle.stop();
            self.proxy_error.clear();
            return;
        }
        self.sync_proxy_state();
        let egui_ctx = ctx.clone();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            egui_ctx.request_repaint();
        });
        match ProxyHandle::start(
            self.config.proxy_port,
            Arc::clone(&self.proxy_state),
            Arc::clone(&self.registry),
            self.proxy_telemetry_tx.clone(),
            Some(wake),
        ) {
            Ok(h) => {
                self.proxy_handle = Some(h);
                self.proxy_error.clear();
            }
            Err(e) => {
                self.proxy_error = e;
            }
        }
    }
}

impl eframe::App for CgrmLabApp {
    fn update(&mut self, ctx: &Context, _frame: &mut eframe::Frame) {
        self.poll_background(ctx);
        if self.is_running {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }

        // Top thin header bar
        egui::TopBottomPanel::top("top_bar")
            .frame(
                Frame::none()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(12.0, 8.0)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    if ui.selectable_label(self.show_left, "☰").clicked() {
                        self.show_left = !self.show_left;
                    }
                    ui.label(
                        RichText::new("CGRM-Lab")
                            .strong()
                            .size(16.0)
                            .color(INK_PRIMARY),
                    );
                    ui.label(
                        RichText::new("v0.1 · Pure-Rust Exact-Science Studio")
                            .monospace()
                            .size(11.5)
                            .color(INK_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.selectable_label(self.show_right, "Telemetry").clicked() {
                            self.show_right = !self.show_right;
                        }
                        let mode_badge = match self.config.toggles.mode {
                            RoutingMode::Auto => ("Router: AUTO", TEAL_ACCENT),
                            RoutingMode::Always => ("Router: ALWAYS", AMBER_ACCENT),
                            RoutingMode::Off => ("Router: OFF", RED_ACCENT),
                        };
                        ui.label(RichText::new(mode_badge.0).monospace().size(11.5).color(mode_badge.1));
                        ui.label(
                            RichText::new(&self.config.endpoint.model)
                                .monospace()
                                .size(11.5)
                                .color(INK_MUTED),
                        );
                    });
                });
            });

        // Left Sidebar: Sessions, Endpoint, Presets
        if self.show_left {
            egui::SidePanel::left("left_sidebar")
                .default_width(248.0)
                .min_width(210.0)
                .max_width(320.0)
                .frame(
                    Frame::none()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .inner_margin(Margin::same(10.0)),
                )
                .show(ctx, |ui| {
                    if ui
                        .add_sized(
                            Vec2::new(ui.available_width(), 30.0),
                            egui::Button::new(RichText::new("+ New Chat").strong().color(INK_PRIMARY))
                                .fill(TEAL_BG)
                                .stroke(Stroke::new(1.0_f32, TEAL_ACCENT)),
                        )
                        .clicked()
                    {
                        self.sessions.insert(0, new_session());
                        self.active_session_idx = 0;
                        self.recompute_session_stats();
                    }
                    ui.add_space(8.0);

                    ScrollArea::vertical().id_salt("left_scroll").show(ui, |ui| {
                        // LLM Endpoint section
                        ui.collapsing(RichText::new("LLM Connection").strong().color(INK_PRIMARY), |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui.small_button("Foundry").clicked() {
                                    self.config.endpoint.base_url = "http://127.0.0.1:1337/v1".into();
                                    self.sync_proxy_state();
                                }
                                if ui.small_button("Ollama").clicked() {
                                    self.config.endpoint.base_url = "http://127.0.0.1:11434/v1".into();
                                    self.sync_proxy_state();
                                }
                                if ui.small_button("llama.cpp").clicked() {
                                    self.config.endpoint.base_url = "http://127.0.0.1:8080/v1".into();
                                    self.sync_proxy_state();
                                }
                            });
                            ui.label(RichText::new("Base URL").size(11.0).color(INK_MUTED));
                            if ui
                                .add(
                                    TextEdit::singleline(&mut self.config.endpoint.base_url)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            ui.label(RichText::new("API Key (optional)").size(11.0).color(INK_MUTED));
                            if ui
                                .add(
                                    TextEdit::singleline(&mut self.config.endpoint.api_key)
                                        .password(true)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            if ui
                                .checkbox(&mut self.config.remember_api_key, "Remember API key locally")
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Model").size(11.0).color(INK_MUTED));
                                if ui.small_button("Refresh").clicked() {
                                    self.trigger_model_refresh(ctx);
                                }
                            });
                            if ui
                                .add(
                                    TextEdit::singleline(&mut self.config.endpoint.model)
                                        .desired_width(f32::INFINITY),
                                )
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            if !self.available_models.is_empty() {
                                egui::ComboBox::from_id_salt("model_picker")
                                    .width(ui.available_width())
                                    .selected_text(&self.config.endpoint.model)
                                    .show_ui(ui, |ui| {
                                        for m in &self.available_models {
                                            if ui
                                                .selectable_value(&mut self.config.endpoint.model, m.clone(), m)
                                                .clicked()
                                            {
                                                self.sync_proxy_state();
                                            }
                                        }
                                    });
                            }
                            ui.label(RichText::new(&self.model_status).size(10.5).color(INK_MUTED));
                        });

                        ui.add_space(8.0);
                        ui.label(RichText::new("SCIENTIFIC & SCHEMATIC PRESETS").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        for p in PRESETS {
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 24.0),
                                    egui::Button::new(RichText::new(p.label).size(12.0).color(INK_PRIMARY))
                                        .fill(BG_CARD)
                                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
                                )
                                .clicked()
                            {
                                self.prompt_input = p.prompt.to_string();
                            }
                        }

                        ui.add_space(10.0);
                        ui.label(RichText::new("SESSIONS").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        let mut to_delete: Option<usize> = None;
                        for idx in 0..self.sessions.len() {
                            let active = idx == self.active_session_idx;
                            let title = self.sessions[idx].title.clone();
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_label(active, RichText::new(title).size(12.0))
                                    .clicked()
                                {
                                    self.active_session_idx = idx;
                                    self.recompute_session_stats();
                                }
                                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                    if self.sessions.len() > 1 && ui.small_button("×").clicked() {
                                        to_delete = Some(idx);
                                    }
                                });
                            });
                        }
                        if let Some(didx) = to_delete {
                            let id = self.sessions[didx].id.clone();
                            delete_session(&id);
                            self.sessions.remove(didx);
                            if self.active_session_idx >= self.sessions.len() {
                                self.active_session_idx = self.sessions.len().saturating_sub(1);
                            }
                            self.recompute_session_stats();
                        }
                    });
                });
        }

        // Right Inspector Panel: Backpack toggles, Telemetry, Kernel, Local Proxy
        if self.show_right {
            egui::SidePanel::right("right_panel")
                .default_width(272.0)
                .min_width(230.0)
                .max_width(340.0)
                .frame(
                    Frame::none()
                        .fill(BG_PANEL)
                        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                        .inner_margin(Margin::same(10.0)),
                )
                .show(ctx, |ui| {
                    ScrollArea::vertical().id_salt("right_scroll").show(ui, |ui| {
                        ui.label(RichText::new("BACKPACK COPROCESSORS").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        panel_card(ui, |ui| {
                            if ui
                                .checkbox(&mut self.config.toggles.sci, "CGRM-Sci (SI + Cl(0,0,1))")
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            if ui
                                .checkbox(&mut self.config.toggles.canvas, "CGRM-Canvas (f64 Shader)")
                                .changed()
                            {
                                self.sync_proxy_state();
                            }
                            ui.add_space(6.0);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("Mode:").size(12.0).color(INK_MUTED));
                                for (m, lbl) in [
                                    (RoutingMode::Auto, "Auto"),
                                    (RoutingMode::Always, "Always"),
                                    (RoutingMode::Off, "Off"),
                                ] {
                                    if ui
                                        .selectable_label(self.config.toggles.mode == m, lbl)
                                        .clicked()
                                    {
                                        self.config.toggles.mode = m;
                                        self.sync_proxy_state();
                                    }
                                }
                            });
                        });

                        ui.add_space(10.0);
                        ui.label(RichText::new("SESSION TELEMETRY").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        panel_card(ui, |ui| {
                            metric_row(ui, "UI Turns (CGRM active)", &format!("{} / {}", self.stats.ui_cgrm_active, self.stats.ui_turns));
                            metric_row(ui, "Proxy Calls (active)", &format!("{} / {}", self.stats.proxy_cgrm_active, self.stats.proxy_calls));
                            metric_row(ui, "Prompt Tokens", &format!("{}", self.stats.prompt_tokens()));
                            metric_row(ui, "Completion Tokens", &format!("{}", self.stats.completion_tokens()));
                            metric_row(ui, "Total Tokens", &format!("{}", self.stats.total_tokens()));
                            metric_row(ui, "Total Kernel Time", &format!("{:.2} ms", self.stats.kernel_ms()));
                            metric_row(ui, "Total Canvas Time", &format!("{:.1} ms", self.stats.canvas_ms()));
                            if let Some(td) = self.stats.last_compare_total_delta {
                                let od = self.stats.last_compare_out_delta.unwrap_or(0.0);
                                metric_row(ui, "Last A/B Total Δ", &format!("{td:+.1}% (out {od:+.1}%)"));
                            }
                        });

                        ui.add_space(10.0);
                        ui.label(RichText::new("DETERMINISTIC KERNEL").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        panel_card(ui, |ui| {
                            metric_row(ui, "SI Units Engine", "7-base dim");
                            metric_row(ui, "CODATA 2022", "17 const");
                            metric_row(ui, "IUPAC Periodic", "118 elem");
                            metric_row(ui, "Dual Cl(0,0,1)", "exact f64");
                            metric_row(ui, "Solvers", "solve / int");
                            metric_row(ui, "Canvas SDF", "f64 + rayon");
                        });

                        ui.add_space(10.0);
                        ui.label(RichText::new("LOCAL LOOPBACK PROXY").size(10.5).strong().color(INK_MUTED));
                        ui.add_space(4.0);
                        panel_card(ui, |ui| {
                            let running = self.proxy_handle.is_some();
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("127.0.0.1:").monospace().size(12.0));
                                ui.add_enabled(
                                    !running,
                                    egui::DragValue::new(&mut self.config.proxy_port).range(1024..=65535),
                                );
                            });
                            ui.add_space(4.0);
                            let btn_txt = if running { "Stop Proxy" } else { "Start Proxy" };
                            let btn_col = if running { RED_BG } else { TEAL_BG };
                            let btn_stroke = if running { RED_ACCENT } else { TEAL_ACCENT };
                            if ui
                                .add_sized(
                                    Vec2::new(ui.available_width(), 26.0),
                                    egui::Button::new(RichText::new(btn_txt).strong().color(INK_PRIMARY))
                                        .fill(btn_col)
                                        .stroke(Stroke::new(1.0_f32, btn_stroke)),
                                )
                                .clicked()
                            {
                                self.toggle_proxy(ctx);
                            }
                            if let Some(ref h) = self.proxy_handle {
                                ui.label(
                                    RichText::new(format!("Listening: http://127.0.0.1:{}/v1", h.port))
                                        .monospace()
                                        .size(11.0)
                                        .color(TEAL_ACCENT),
                                );
                            }
                            if !self.proxy_error.is_empty() {
                                ui.label(RichText::new(&self.proxy_error).size(11.0).color(RED_ACCENT));
                            }
                        });

                        if !self.export_status.is_empty() {
                            ui.add_space(8.0);
                            ui.label(RichText::new(&self.export_status).size(11.0).color(TEAL_ACCENT));
                        }
                    });
                });
        }

        // Bottom Composer Panel
        egui::TopBottomPanel::bottom("composer_bar")
            .frame(
                Frame::none()
                    .fill(BG_PANEL)
                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                    .inner_margin(Margin::symmetric(14.0, 10.0)),
            )
            .show(ctx, |ui| {
                ui.label(RichText::new(&self.status_banner).size(11.5).color(INK_MUTED));
                ui.add_space(4.0);
                let resp = ui.add(
                    TextEdit::multiline(&mut self.prompt_input)
                        .desired_rows(2)
                        .desired_width(f32::INFINITY)
                        .hint_text("Ask a physics/math question, request a diagram/schematic, or chat normally... (Ctrl+Enter to send)"),
                );
                let ctrl_enter = resp.has_focus()
                    && ui.input(|i| i.modifiers.ctrl && i.key_pressed(egui::Key::Enter));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if !self.is_running {
                        let send_clicked = ui
                            .add(
                                egui::Button::new(RichText::new("Send").strong().color(INK_PRIMARY))
                                    .fill(TEAL_BG)
                                    .stroke(Stroke::new(1.0_f32, TEAL_ACCENT)),
                            )
                            .clicked();
                        if send_clicked || ctrl_enter {
                            self.start_send(false, ctx);
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Compare (Off vs On)").color(INK_PRIMARY))
                                    .fill(BG_CARD)
                                    .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE)),
                            )
                            .clicked()
                        {
                            self.start_send(true, ctx);
                        }
                    } else if ui
                        .add(
                            egui::Button::new(RichText::new("Cancel").strong().color(INK_PRIMARY))
                                .fill(RED_BG)
                                .stroke(Stroke::new(1.0_f32, RED_ACCENT)),
                        )
                        .clicked()
                    {
                        self.cancel_active();
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new("Zero-eval float64 · Deterministic Canvas · OpenAI-compatible")
                                .size(11.0)
                                .color(INK_MUTED),
                        );
                    });
                });
            });

        // Center Chat Viewport
        egui::CentralPanel::default()
            .frame(Frame::none().fill(BG_APP).inner_margin(Margin::same(14.0)))
            .show(ctx, |ui| {
                let mut export_req: Option<(String, HashMap<String, f64>, u32, u32)> = None;
                let mut context_toggle: Option<(usize, bool)> = None;

                ScrollArea::vertical()
                    .id_salt("chat_scroll")
                    .auto_shrink([false, false])
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        let turns_snapshot: Vec<StoredTurn> = self
                            .sessions
                            .get(self.active_session_idx)
                            .map(|s| s.turns.clone())
                            .unwrap_or_default();

                        if turns_snapshot.is_empty() && !self.is_running {
                            ui.add_space(32.0);
                            ui.vertical_centered(|ui| {
                                ui.label(
                                    RichText::new("CGRM-Lab · Exact-Science Studio")
                                        .size(22.0)
                                        .strong()
                                        .color(INK_PRIMARY),
                                );
                                ui.add_space(6.0);
                                ui.label(
                                    RichText::new("Connect any local or cloud OpenAI-compatible model, toggle CGRM-Sci & CGRM-Canvas on/off,\nand inspect verified float64 math, diagrams, schematics, and real token usage.")
                                        .size(13.5)
                                        .color(INK_MUTED),
                                );
                            });
                        }

                        for (t_idx, turn) in turns_snapshot.iter().enumerate() {
                            // User bubble
                            Frame::none()
                                .fill(BG_USER)
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .rounding(Rounding::same(8.0))
                                .inner_margin(Margin::same(10.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(RichText::new("YOU").size(10.5).strong().color(TEAL_ACCENT));
                                    ui.label(RichText::new(&turn.user_prompt).size(14.0).color(INK_PRIMARY));
                                });
                            ui.add_space(6.0);

                            // Assistant card
                            Frame::none()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .rounding(Rounding::same(8.0))
                                .inner_margin(Margin::same(12.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());

                                    // Status badge + honest token bar
                                    ui.horizontal_wrapped(|ui| {
                                        render_status_badge(ui, &turn.status);
                                        let est = if turn.usage.estimated { "~" } else { "" };
                                        ui.label(
                                            RichText::new(format!(
                                                "{est}{} in / {est}{} out ({est}{} tot) · {:.2} s · kernel {:.2} ms",
                                                turn.usage.prompt_tokens,
                                                turn.usage.completion_tokens,
                                                turn.usage.total_tokens,
                                                turn.llm_ms / 1000.0,
                                                turn.kernel_ms,
                                            ))
                                            .monospace()
                                            .size(11.0)
                                            .color(INK_MUTED),
                                        );
                                    });
                                    ui.add_space(6.0);

                                    // Verified Math Callout Card
                                    if let Some(ref vm) = turn.verified_math {
                                        render_verified_math_card(ui, vm);
                                        ui.add_space(6.0);
                                    }

                                    // Inline deterministic CGRM-Canvas GPU Texture
                                    if let Some(ref code) = turn.canvas_code {
                                        let key = turn
                                            .canvas_sha256
                                            .as_ref()
                                            .map(|s| format!("sha_{s}"))
                                            .unwrap_or_else(|| format!("turn_{t_idx}"));
                                        let sha_short = turn
                                            .canvas_sha256
                                            .as_deref()
                                            .map(|s| &s[..s.len().min(14)])
                                            .unwrap_or("deterministic");
                                        if let Some(tex) = self.ensure_canvas_texture(ctx, code, &turn.canvas_scalars, &key) {
                                            let max_w = ui.available_width().min(540.0);
                                            let sz = Vec2::new(max_w, max_w * (270.0 / 480.0));
                                            Frame::none()
                                                .fill(Color32::from_rgb(10, 12, 16))
                                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                                .rounding(Rounding::same(6.0))
                                                .inner_margin(Margin::same(8.0))
                                                .show(ui, |ui| {
                                                    ui.image((tex.id(), sz));
                                                    ui.add_space(4.0);
                                                    ui.horizontal_wrapped(|ui| {
                                                        ui.label(
                                                            RichText::new(format!(
                                                                "CGRM-Canvas 480×270 · {:.1} ms · SHA-256 {}...",
                                                                turn.canvas_ms, sha_short
                                                            ))
                                                            .monospace()
                                                            .size(11.0)
                                                            .color(INK_MUTED),
                                                        );
                                                        if ui.small_button("Save 480p").clicked() {
                                                            export_req = Some((code.clone(), turn.canvas_scalars.clone(), 480, 270));
                                                        }
                                                        if ui.small_button("Export 1080p").clicked() {
                                                            export_req = Some((code.clone(), turn.canvas_scalars.clone(), 1920, 1080));
                                                        }
                                                        if ui.small_button("Export 4K").clicked() {
                                                            export_req = Some((code.clone(), turn.canvas_scalars.clone(), 3840, 2160));
                                                        }
                                                    });
                                                });
                                            ui.add_space(6.0);
                                        }
                                    }

                                    // A/B Compare Split View OR Standard Rich Reply
                                    if let Some(ref off_reply) = turn.compare_off_reply {
                                        ui.horizontal_wrapped(|ui| {
                                            let delta_str = match (turn.compare_total_delta_pct, turn.compare_out_delta_pct) {
                                                (Some(td), Some(od)) => format!("A/B Net Total Δ: {td:+.1}% · Out Δ: {od:+.1}%"),
                                                _ => "A/B Token Δ: N/A (CGRM not used)".to_string(),
                                            };
                                            ui.label(RichText::new(delta_str).monospace().strong().size(12.0).color(TEAL_ACCENT));
                                            let mut use_off = turn.compare_use_off_in_context;
                                            if ui.small_button(if use_off { "Context: OFF (switch to ON)" } else { "Context: ON (switch to OFF)" }).clicked() {
                                                use_off = !use_off;
                                                context_toggle = Some((t_idx, use_off));
                                            }
                                        });
                                        ui.add_space(4.0);
                                        ui.columns(2, |cols| {
                                            Frame::none()
                                                .fill(BG_PANEL)
                                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                                .rounding(Rounding::same(6.0))
                                                .inner_margin(Margin::same(8.0))
                                                .show(&mut cols[0], |ui| {
                                                    let u = turn.compare_off_usage.unwrap_or_default();
                                                    let est_off = if u.estimated { "~" } else { "" };
                                                    ui.label(
                                                        RichText::new(format!("UNASSISTED (OFF) · {est_off}{} tot ({est_off}{} out)", u.total_tokens, u.completion_tokens))
                                                            .monospace()
                                                            .size(11.0)
                                                            .color(INK_MUTED),
                                                    );
                                                    ui.separator();
                                                    render_rich_blocks(ui, off_reply, &format!("t{t_idx}_off"));
                                                });
                                            Frame::none()
                                                .fill(BG_PANEL)
                                                .stroke(Stroke::new(1.0_f32, TEAL_ACCENT))
                                                .rounding(Rounding::same(6.0))
                                                .inner_margin(Margin::same(8.0))
                                                .show(&mut cols[1], |ui| {
                                                    let est_on = if turn.usage.estimated { "~" } else { "" };
                                                    ui.label(
                                                        RichText::new(format!("WITH CGRM BACKPACK · {est_on}{} tot ({est_on}{} out)", turn.usage.total_tokens, turn.usage.completion_tokens))
                                                            .monospace()
                                                            .size(11.0)
                                                            .color(TEAL_ACCENT),
                                                    );
                                                    ui.separator();
                                                    render_rich_blocks(ui, &turn.assistant_reply, &format!("t{t_idx}_on"));
                                                });
                                        });
                                    } else {
                                        render_rich_blocks(ui, &turn.assistant_reply, &format!("t{t_idx}"));
                                    }

                                    // Collapsible <cgrm> -> <res> Trace Audit
                                    if !turn.trace.is_empty() {
                                        ui.add_space(4.0);
                                        egui::CollapsingHeader::new(
                                            RichText::new(format!("Inspect <cgrm> → <res> Audit ({} round(s))", turn.trace.len()))
                                                .monospace()
                                                .size(11.5)
                                                .color(INK_MUTED),
                                        )
                                        .id_salt(format!("trace_{t_idx}"))
                                        .show(ui, |ui| {
                                            for step in &turn.trace {
                                                let dump = serde_json::to_string_pretty(&step.results).unwrap_or_default();
                                                ui.label(
                                                    RichText::new(format!("Round {} ({:.2} ms):", step.round, step.kernel_ms))
                                                        .monospace()
                                                        .size(11.0)
                                                        .color(TEAL_ACCENT),
                                                );
                                                ui.label(RichText::new(&step.raw_block).monospace().size(11.0).color(INK_PRIMARY));
                                                ui.label(RichText::new(dump).monospace().size(11.0).color(INK_MUTED));
                                            }
                                        });
                                    }
                                });
                            ui.add_space(10.0);
                        }

                        // Live streaming preview
                        if self.is_running {
                            Frame::none()
                                .fill(BG_USER)
                                .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
                                .rounding(Rounding::same(8.0))
                                .inner_margin(Margin::same(10.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.label(RichText::new("YOU").size(10.5).strong().color(TEAL_ACCENT));
                                    ui.label(RichText::new(&self.streaming_user_prompt).size(14.0).color(INK_PRIMARY));
                                });
                            ui.add_space(6.0);
                            Frame::none()
                                .fill(BG_CARD)
                                .stroke(Stroke::new(1.0_f32, TEAL_ACCENT))
                                .rounding(Rounding::same(8.0))
                                .inner_margin(Margin::same(12.0))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        ui.label(RichText::new(&self.status_banner).monospace().size(11.5).color(TEAL_ACCENT));
                                    });
                                    ui.add_space(6.0);
                                    if self.streaming_compare_mode {
                                        ui.columns(2, |cols| {
                                            cols[0].label(RichText::new("UNASSISTED (OFF)").monospace().size(11.0).color(INK_MUTED));
                                            render_rich_blocks(&mut cols[0], &self.streaming_compare_off, "stream_off");
                                            cols[1].label(RichText::new("WITH CGRM BACKPACK").monospace().size(11.0).color(TEAL_ACCENT));
                                            render_rich_blocks(&mut cols[1], &self.streaming_compare_on, "stream_on");
                                        });
                                    } else if !self.streaming_reply.is_empty() {
                                        render_rich_blocks(ui, &self.streaming_reply, "stream_live");
                                    }
                                });
                        }
                    });

                if let Some((code, scalars, w, h)) = export_req {
                    self.export_canvas_png(code, scalars, w, h, ctx);
                }
                if let Some((t_idx, use_off)) = context_toggle {
                    if let Some(sess) = self.sessions.get_mut(self.active_session_idx) {
                        if let Some(t) = sess.turns.get_mut(t_idx) {
                            t.compare_use_off_in_context = use_off;
                        }
                        let _ = save_session(sess);
                    }
                }
            });
    }
}

fn render_status_badge(ui: &mut Ui, status: &TurnStatus) {
    let (txt, fg, bg) = match status {
        TurnStatus::CgrmUsed(ops) => {
            let label = ops
                .iter()
                .map(|o| match o.as_str() {
                    "sci" => "Math float64",
                    "canvas" => "CGRM-Canvas",
                    other => other,
                })
                .collect::<Vec<_>>()
                .join(" + ");
            (format!("CGRM USED · {label}"), TEAL_ACCENT, TEAL_BG)
        }
        TurnStatus::PassiveBypassed => ("PASSIVE · CGRM Bypassed".into(), INK_MUTED, BG_PANEL),
        TurnStatus::OffUnassisted => ("OFF · Unassisted".into(), AMBER_ACCENT, BG_PANEL),
        TurnStatus::CompilerTruncated(_) => ("CGRM ERROR · JSON Truncated".into(), RED_ACCENT, RED_BG),
    };
    Frame::none()
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, fg))
        .rounding(Rounding::same(4.0))
        .inner_margin(Margin::symmetric(6.0, 2.0))
        .show(ui, |ui| {
            ui.label(RichText::new(txt).monospace().strong().size(11.0).color(fg));
        });
}

pub fn format_sci_num(v: f64, sig_decimals: usize) -> String {
    if !v.is_finite() {
        return format!("{v}");
    }
    let av = v.abs();
    if av != 0.0 && (av < 1e-4 || av >= 1e9) {
        format!("{v:.6e}")
    } else {
        let s = format!("{v:.prec$}", prec = sig_decimals);
        if s.contains('.') {
            let trimmed = s.trim_end_matches('0').trim_end_matches('.');
            trimmed.to_string()
        } else {
            s
        }
    }
}

fn render_verified_math_card(ui: &mut Ui, vm: &serde_json::Value) {
    let kind = vm.get("kind").and_then(|v| v.as_str()).unwrap_or("scalar");
    let unit = vm.get("unit").and_then(|v| v.as_str()).unwrap_or("");
    let unit_sfx = if unit.is_empty() { String::new() } else { format!(" {unit}") };

    Frame::none()
        .fill(TEAL_BG)
        .stroke(Stroke::new(1.0_f32, TEAL_ACCENT))
        .rounding(Rounding::same(6.0))
        .inner_margin(Margin::same(10.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            if kind == "dual" {
                let val = vm.get("value").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let err = vm.get("err_rss").and_then(|v| v.as_f64()).unwrap_or(0.0);
                ui.label(
                    RichText::new("VERIFIED · Cl(0,0,1) DUAL ERROR THEORY")
                        .monospace()
                        .size(10.5)
                        .color(TEAL_ACCENT),
                );
                ui.label(
                    RichText::new(format!(
                        "{} ± {}{unit_sfx}",
                        format_sci_num(val, 10),
                        format_sci_num(err, 6)
                    ))
                    .monospace()
                    .strong()
                    .size(17.0)
                    .color(INK_PRIMARY),
                );
                let mut meta_parts = Vec::new();
                if let Some(rel) = vm.get("rel_err").and_then(|v| v.as_f64()) {
                    meta_parts.push(format!("Rel. err: {:.4}%", rel * 100.0));
                }
                if let Some(budget) = vm.get("error_budget").and_then(|v| v.as_object()) {
                    if let Some((dom_k, dom_v)) = budget
                        .iter()
                        .filter_map(|(k, v)| Some((k, v.as_f64()?)))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                    {
                        meta_parts.push(format!("Dominant source: {dom_k} (±{})", format_sci_num(dom_v, 5)));
                    }
                }
                if !meta_parts.is_empty() {
                    ui.label(
                        RichText::new(meta_parts.join(" · "))
                            .monospace()
                            .size(11.0)
                            .color(INK_MUTED),
                    );
                }
            } else if let Some(hex) = vm.get("hex").and_then(|v| v.as_str()) {
                ui.label(
                    RichText::new("VERIFIED · 32-BIT BITWISE")
                        .monospace()
                        .size(10.5)
                        .color(TEAL_ACCENT),
                );
                ui.label(
                    RichText::new(hex)
                        .monospace()
                        .strong()
                        .size(17.0)
                        .color(INK_PRIMARY),
                );
            } else if let Some(val) = vm.get("value").and_then(|v| v.as_f64()) {
                ui.label(
                    RichText::new("VERIFIED · IEEE-754 FLOAT64")
                        .monospace()
                        .size(10.5)
                        .color(TEAL_ACCENT),
                );
                ui.label(
                    RichText::new(format!("{}{unit_sfx}", format_sci_num(val, 12)))
                        .monospace()
                        .strong()
                        .size(17.0)
                        .color(INK_PRIMARY),
                );
            }
        });
}

#[cfg(test)]
mod tests {
    use super::format_sci_num;

    #[test]
    fn test_format_sci_num_handles_planck_and_normal_values() {
        assert!(format_sci_num(6.62607015e-34, 10).contains("e-34"));
        assert!(format_sci_num(2.99792458e9, 10).contains("e9"));
        assert_eq!(format_sci_num(2.416036726, 10), "2.416036726");
        assert_eq!(format_sci_num(0.0, 10), "0");
    }
}

fn panel_card(ui: &mut Ui, add_contents: impl FnOnce(&mut Ui)) {
    Frame::none()
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0_f32, BORDER_SUBTLE))
        .rounding(Rounding::same(6.0))
        .inner_margin(Margin::same(8.0))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add_contents(ui);
        });
}

fn metric_row(ui: &mut Ui, label: &str, value: &str) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).size(11.5).color(INK_MUTED));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(RichText::new(value).monospace().size(11.5).color(INK_PRIMARY));
        });
    });
}

fn apply_dark_scientific_theme(ctx: &Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_APP;
    visuals.panel_fill = BG_PANEL;
    visuals.extreme_bg_color = Color32::from_rgb(13, 16, 23);
    visuals.faint_bg_color = BG_CARD;
    visuals.widgets.noninteractive.bg_fill = BG_CARD;
    visuals.widgets.inactive.bg_fill = BG_CARD;
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 45, 58);
    visuals.widgets.active.bg_fill = TEAL_BG;
    visuals.selection.bg_fill = TEAL_BG;
    visuals.selection.stroke = Stroke::new(1.0_f32, TEAL_ACCENT);
    ctx.set_visuals(visuals);
}
