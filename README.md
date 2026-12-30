<p align="left">
  <img src="icons/cgrm-lab-logo.svg" alt="CGRM-Lab Logo" width="56" height="56" align="left" style="margin-right: 14px;" />
</p>

# CGRM-Lab — Exact-Science Spatial Blackboard & Backpack Studio

[![Rust](https://img.shields.io/badge/Rust-Tauri%20v2%20%2B%20WebView2-0F766E?style=flat-square)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-12151C?style=flat-square)](LICENSE)

> **CGRM Ecosystem:** [`JXUE0/CGRM`](https://github.com/JXUE0/CGRM) (Headless Rust `cgrm` Engine & Crate) · [`JXUE0/CGRM-Canvas`](https://github.com/JXUE0/CGRM-Canvas) (Deterministic Math Image Synthesis) · [`JXUE0/CGRM-Sci-LoRA`](https://github.com/JXUE0/CGRM-Sci-LoRA) (3B Scientific LoRA Adapter)

**CGRM-Lab v0.3** is a lightweight desktop studio powered by **Tauri v2** and a **100% pure-Rust deterministic backend** (zero Python, zero Node bundler required). It connects to **any OpenAI-compatible LLM** (Foundry Local, Ollama, `llama.cpp`, OpenCode Zen, vLLM, OpenRouter, OpenAI) and acts as a transparent **CGRM backpack/harness**—keeping the core engine repos free of UI code.

> Looking for the ultra-minimal `egui/eframe` build (`v0.1.0`)? It is preserved on branch [`legacy/egui`](https://github.com/JXUE0/CGRM-Lab/tree/legacy/egui).

---

## Key Capabilities

- **Spatial Scientific Blackboard (`Blackboard ⇄ Chat & A/B`):** Automatically segments each turn like a science professor writing on a board—connecting **Problem & Given SI Inputs → `CGRM-Sci` Result → Key Equations (KaTeX) → Plot or `CGRM-Canvas` Diagram → Step-by-Step Procedure / Technical Schematics / Theory** with interactive zoom, pan, draggable cards, and live curved Bezier arrows. Switch to **`Chat & A/B`** at any time for a synchronized linear transcript and side-by-side comparison.
- **Dark Lab & Paper Notebook Themes:** Switch between the default dark laboratory interface and a warm paper-notebook light theme in one click.
- **Modular Coprocessor Switches:** Toggle **`CGRM-Sci`** (SI dimensional analysis, CODATA 2022, IUPAC 118-element `molar_mass`, `Cl(0,0,1)` dual error theory, `solve`, `integrate`) and **`CGRM-Canvas`** (Level-2 deterministic 16:9 vector/SDF engine with `circle`, `ring`, `rect`, `ellipse`, `line`, `arrow`, `tri`, `grid`, `axes`, `noise`, `fbm`, and crisp embedded scientific text `labels` supporting `±, π, °, µ, Ω, τ, Δ, λ, →, ², ³, √`) with **`Auto` / `Always` / `Off`** routing.
- **Live Thinking, Process Timeline & Drawing Skeleton:** Streams model reasoning (`reasoning_content` / `<think>`) and backend verification steps live with an elapsed timer, the engine's results as they arrive, and an animated 16:9 canvas shimmer while shaders render.
- **Strict Zero-Eval Sandbox & Permissions Inspector:** Click **`Sandbox: Strict`** in the top bar to inspect exact isolation boundaries (`Shell: BLOCKED`, `Dynamic eval(): BLOCKED`, `FS Read: NONE`, `FS Write: Manual PNG & local sessions only`).
- **Data, Fits & Plots:** Paste lists of measurements and ask for a mean, a test or a fit. The plot is drawn by [`cgrm-figure`](https://github.com/JXUE0/CGRM-Canvas/tree/main/figure), which takes every number from the engine and refuses units that don't match. Export it as SVG.
- **Which Numbers Come From the Engine:** Each answer says how many of its numbers match a calculation, a constant or the conversation, and names the ones that don't. It also names the values that the model brought itself. It doesn't check the model's reasoning, and it doesn't prove theorems.
- **Honest Per-Turn Telemetry & On-Demand A/B Compare:** Every reply shows **`CGRM USED · ...`**, **`PASSIVE · CGRM Bypassed`**, **`OFF · Unassisted`**, or **`COMPILER TRUNCATED`** alongside cumulative `prompt / completion / total` token usage across all rounds. Run **`Compare A/B`** to benchmark Unassisted vs CGRM side-by-side with honest token deltas.
- **Optional Loopback Proxy (`127.0.0.1:8765/v1`):** Start/stop an OpenAI-compatible local loopback proxy with strict `Host`/`Origin` checks, shared live module toggles, and real-time telemetry updates.

---

## A plot

![Period squared against the length of a pendulum, with its fitted line and residuals](https://raw.githubusercontent.com/JXUE0/CGRM-Canvas/main/figure/examples/pendulum-wide.svg)

The first example of the start screen gives this figure. The periods are from Manop et al. (2025), [Research Square preprint rs-5981143](https://doi.org/10.21203/rs.3.rs-5981143/v1), table 3, CC BY 4.0.

---

## Level-2 `CGRM-Canvas` Showcase (`1920×1080` · Pure-Rust `rayon` Engine)

The three Full HD (`1920×1080`) figures below were **compiled strictly as mathematical `<cgrm>` DSL by a frontier LLM (Antigravity / AGY — zero diffusion model)** and rendered directly by `CGRM-Lab`'s embedded Rust engine ([`src/canvas_dsl.rs`](src/canvas_dsl.rs)) with 100% bit-exact `SHA-256` parity:

| RC Low-Pass Filter + Exact `τ = 0.47 s` Curve (`1,556 BPE tok` · `677.6 ms`) |
| :---: |
| ![RC Low-Pass Filter 1080p](https://raw.githubusercontent.com/JXUE0/CGRM-Canvas/main/assets/level2_rc_circuit_1080p.png) |

| Solar System + Kepler 3rd Law (`1,029 BPE tok` · `499.8 ms`) | Procedural `fbm` Mountain & Ocean Horizon (`924 BPE tok` · `602.3 ms`) |
| :---: | :---: |
| ![Solar System Kepler 1080p](https://raw.githubusercontent.com/JXUE0/CGRM-Canvas/main/assets/level2_solar_kepler_1080p.png) | ![Procedural fbm Horizon 1080p](https://raw.githubusercontent.com/JXUE0/CGRM-Canvas/main/assets/level2_procedural_fbm_1080p.png) |

| Scene (`1920×1080`) | Compiler | Shader DSL (`Qwen2.5 BPE`) | Full `<cgrm>` JSON (incl. `labels` + `Sci`) | CPU `1080p` Time | Compression vs `1080p` / `4K` | `SHA-256` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. RC Filter + `τ = 0.47 s`** | AGY (Frontier LLM) | `1,043 tok` (`1,519 B`) | **`1,556 tok`** (`2,538 B`) | `677.6 ms` | `2,451×` / `9,804×` | `016e14ddf24bbd3a` |
| **2. Solar System + Kepler** | AGY (Frontier LLM) | `730 tok` (`1,010 B`) | **`1,029 tok`** (`1,591 B`) | `499.8 ms` | `3,910×` / `15,640×` | `d98d80412e32e01f` |
| **3. Procedural `fbm` Horizon** | AGY (Frontier LLM) | `810 tok` (`1,190 B`) | **`924 tok`** (`1,426 B`) | `602.3 ms` | `4,362×` / `17,450×` | `1f645fc0ac2fbf1e` |

To give fast local 7B models the same one-shot `Sci + Canvas` compilation capability, see **[`JXUE0/CGRM-Sci-LoRA`](https://github.com/JXUE0/CGRM-Sci-LoRA)** (`CGRM-Unified-LoRA v2` on `Qwen2.5-Coder-7B-Instruct`).

---

## Build & Run

Requires Rust (`cargo`) and the system WebView (WebView2 is pre-installed on Windows 10/11). No `npm` or `node_modules` required.

```bash
cargo test
cargo build --release
./target/release/cgrm-lab   # or target\release\cgrm-lab.exe on Windows
```

Every pull request builds the Windows app and opens it with a scripted model: see the `CGRM-Lab-windows` and `screenshots` artifacts of its CI run.

## Architecture

| Module | Responsibility |
| :--- | :--- |
| `src/board.rs` | Spatial Scientific Blackboard segmenter (`Prompt`, `VerifiedMath`, `Equation`, `Figure`, `Diagram`, `Steps`, `Schematic`, `Theory`) + graph edge generator |
| `src/canvas_dsl.rs` | Zero-eval bounded `float64` shader AST compiler, Level-2 SDF primitives, embedded 5×7 scientific bitmap labels, `rayon` parallel renderer, `SHA-256` & PNG encoder |
| `src/coprocessor.rs` & `src/sci_module.rs` | Pluggable `Coprocessor` trait, `TurnContext` (`sci → canvas` scalar handoff), English/Spanish `Auto/Always/Off` router |
| `src/figure.rs` | Data plots and curves, drawn by the `cgrm-figure` crate with Lab's engine |
| `src/numbers.rs` & `src/check.rs` | Finds the numbers of a reply, in either decimal style and any SI unit, and compares them with the engine's results |
| `src/llm_client.rs` | OpenAI-compatible HTTP client with SSE streaming, thinking-model `reasoning_content` / `<think>` separation, client-side `</cgrm>` stop, `stream_options` fallback, and socket cancel |
| `src/orchestrator.rs` | Multi-round `<cgrm> → <res>` loop, live `ProgressEvent` stream, and parallel A/B Compare runner |
| `src/format.rs` | Pure-Rust scientific math formatter and Markdown / schematic parser |
| `src/storage.rs` | Local JSON config (opt-in API key storage), session history, and deterministic PNG render saver |
| `src/proxy_bridge.rs` | Stoppable `127.0.0.1` loopback proxy with strict `Origin`/`Host` validation and shared telemetry |
| `src/main.rs` & `ui/` | Tauri v2 IPC command bridge + zero-bundler static HTML/CSS/ESM Spatial Blackboard & Chat/A/B UI |
