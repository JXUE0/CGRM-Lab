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

use std::sync::Arc;

use eframe::egui::{IconData, Vec2};

/// Generates a deterministic 64x64 RGBA geometric Clifford-rotor emblem for the native window icon.
fn build_app_icon() -> IconData {
    let size = 64u32;
    let mut rgba = Vec::with_capacity((size * size * 4) as usize);
    for py in 0..size {
        let y = (py as f64 / (size - 1) as f64) * 2.0 - 1.0;
        for px in 0..size {
            let x = (px as f64 / (size - 1) as f64) * 2.0 - 1.0;
            // Rounded square obsidian badge
            let bx = x.abs() - 0.78;
            let by = y.abs() - 0.78;
            let corner = bx.max(0.0).hypot(by.max(0.0)) + bx.max(by).min(0.0) - 0.16;
            if corner > 0.02 {
                rgba.extend_from_slice(&[0, 0, 0, 0]);
                continue;
            }
            let r_dist = x.hypot(y);
            // Outer diamond contour (Clifford bivector frame)
            let diamond = (x.abs() + y.abs() - 0.62).abs();
            let ring = (r_dist - 0.34).abs();
            let core = (r_dist - 0.11).max(0.0);

            let line_d = (-((diamond / 0.055).powi(2))).exp();
            let line_r = (-((ring / 0.048).powi(2))).exp();
            let dot_c = (-((core / 0.07).powi(2))).exp();
            let border = (-(((corner + 0.03) / 0.035).powi(2))).exp();

            let glow = (line_d * 0.95 + line_r * 0.8 + dot_c * 1.0).min(1.0);
            let cr = (15.0 + 18.0 * border + 30.0 * glow + 180.0 * dot_c).min(255.0) as u8;
            let cg = (22.0 + 60.0 * border + 178.0 * glow + 60.0 * dot_c).min(255.0) as u8;
            let cb = (30.0 + 58.0 * border + 162.0 * glow + 55.0 * dot_c).min(255.0) as u8;
            rgba.extend_from_slice(&[cr, cg, cb, 255]);
        }
    }
    IconData {
        rgba,
        width: size,
        height: size,
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("CGRM-Lab — Pure-Rust Exact-Science Studio")
            .with_inner_size(Vec2::new(1340.0, 840.0))
            .with_min_inner_size(Vec2::new(920.0, 580.0))
            .with_icon(Arc::new(build_app_icon())),
        ..Default::default()
    };
    eframe::run_native(
        "CGRM-Lab",
        options,
        Box::new(|cc| Ok(Box::new(app::CgrmLabApp::new(cc)))),
    )
}
