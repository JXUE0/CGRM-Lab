# CGRM-Lab — Pure-Rust Exact-Science Chat & Backpack Studio

[![Rust](https://img.shields.io/badge/Rust-egui%20%2F%20eframe-B43E2F?style=flat-square)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-12151C?style=flat-square)](LICENSE)

> **CGRM Ecosystem:** [`JXUE0/CGRM`](https://github.com/JXUE0/CGRM) (Headless Rust `cgrm` Engine & Crate) · [`JXUE0/CGRM-Canvas`](https://github.com/JXUE0/CGRM-Canvas) (Deterministic Math Image Synthesis) · [`JXUE0/CGRM-Sci-LoRA`](https://github.com/JXUE0/CGRM-Sci-LoRA) (3B Scientific LoRA Adapter)

**CGRM-Lab** is a lightweight, 100% native Rust desktop environment (`egui` / `eframe`) for exact science. It connects to **any OpenAI-compatible LLM** (Foundry Local, Ollama, `llama.cpp`, vLLM, OpenRouter, OpenAI) and acts as a transparent **CGRM backpack/harness**—keeping the core engine repos completely free of UI code.

---

## Key Capabilities

- **Zero Browser, Zero Python:** Single native Rust executable linking [`cgrm`](https://github.com/JXUE0/CGRM) in-process alongside a `rayon`-parallel `float64` `CGRM-Canvas` renderer (`< 1 ms` math verification, direct GPU texture upload).
- **Modular Coprocessor Switches:** Toggle **`CGRM-Sci`** (SI dimensional analysis, CODATA 2022, IUPAC 118-element `molar_mass`, `Cl(0,0,1)` dual error theory, `solve`, `integrate`) and **`CGRM-Canvas`** (Level-2 deterministic 16:9 vector/SDF engine with `circle`, `ring`, `rect`, `ellipse`, `line`, `arrow`, `tri`, `grid`, `axes`, `noise`, `fbm`, and crisp embedded scientific text `labels` supporting `±, π, °, µ, Ω, τ, Δ, λ, →, ², ³, √`) with **`Auto` / `Always` / `Off`** routing.
- **Honest Per-Turn Telemetry:** Every reply shows **`CGRM USED · ...`**, **`PASSIVE · CGRM Bypassed`**, **`OFF · Unassisted`**, or **`CGRM ERROR · JSON Truncated`** alongside cumulative `prompt / completion / total` token usage across all verification rounds.
- **On-Demand A/B Compare (`Compare Off vs On`):** Runs the same prompt in parallel with CGRM Off vs Enabled Modules to measure real accuracy gains and honest `total_tokens` + `out_tokens` deltas (never reporting savings when CGRM was bypassed).
- **Unbreakable Scientific Layout:** Clean pure-Rust rendering for theory, step-by-step instructions, ASCII/text schematics with copy buttons, Unicode math (`π`, `√`, `±`, `×`, `≈`, Greek symbols), verified math callout cards, and inline `CGRM-Canvas` previews with background **480p / 1080p / 4K PNG** export + `SHA-256` verification.
- **Optional Loopback Proxy (`127.0.0.1:8765/v1`):** Start/stop an OpenAI-compatible local proxy right inside the studio that shares your live module toggles, saves deterministic canvas PNGs, and updates the studio's telemetry panel in real time.

---

## Build & Run

```bash
cargo test
cargo build --release
./target/release/cgrm-lab   # or target\release\cgrm-lab.exe on Windows
```

## Architecture

| Module | Responsibility |
| :--- | :--- |
| `src/canvas_dsl.rs` | Zero-eval bounded `float64` shader AST compiler, `circle`/`ring`/`rect`/`line` SDF primitives, `rayon` parallel renderer, `SHA-256` & PNG encoder |
| `src/coprocessor.rs` & `src/sci_module.rs` | Pluggable `Coprocessor` trait, `TurnContext` (`sci → canvas` scalar handoff), English/Spanish `Auto/Always/Off` router |
| `src/llm_client.rs` | OpenAI-compatible HTTP client with SSE streaming, `stream_options` fallback, and immediate socket cancel |
| `src/orchestrator.rs` | Multi-round `<cgrm> → <res>` verification loop, truncated JSON detection, and parallel A/B Compare runner |
| `src/format.rs` | Unbreakable Markdown / Unicode math / instruction list / ASCII schematic block renderer |
| `src/storage.rs` | Local JSON config (opt-in API key storage), session history, and deterministic PNG render saver |
| `src/proxy_bridge.rs` | Stoppable `127.0.0.1` loopback proxy with shared telemetry and `x_cgrm_backpack` metadata |
| `src/app.rs` & `src/main.rs` | 3-pane Atomic Chat-inspired dark editorial `egui` / `eframe` desktop studio |
