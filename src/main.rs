//! CGRM-Lab — Pure-Rust exact-science chat & deterministic CGRM backpack studio.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod canvas_dsl;
mod coprocessor;
mod format;
mod llm_client;
mod orchestrator;
mod proxy_bridge;
mod sci_module;
mod storage;

use eframe::egui::Vec2;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("CGRM-Lab — Pure-Rust Exact-Science Studio")
            .with_inner_size(Vec2::new(1320.0, 820.0))
            .with_min_inner_size(Vec2::new(920.0, 580.0)),
        ..Default::default()
    };
    eframe::run_native(
        "CGRM-Lab",
        options,
        Box::new(|cc| Ok(Box::new(app::CgrmLabApp::new(cc)))),
    )
}
