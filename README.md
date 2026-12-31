<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="icons/cgrm-lab-dark.svg" />
    <img src="icons/cgrm-lab.svg" alt="CGRM-Lab" width="72" height="72" />
  </picture>
</p>

# CGRM-Lab: try CGRM with your own model

A desktop app to ask your model a science question and see which part of the answer CGRM calculated.

![Period squared against the length of a pendulum, with its fitted line and residuals](https://raw.githubusercontent.com/Xue-Studios/CGRM-Canvas/main/figure/examples/pendulum-wide.svg)

*Seven lengths and seven periods, pasted in the question. CGRM fits the line, finds g with its uncertainty and draws the plot. It is the first example on the start screen.*

**[Download v0.2.0 for Windows](https://github.com/Xue-Studios/CGRM-Lab/releases/tag/v0.2.0)** | **[CGRM, the engine](https://github.com/Xue-Studios/CGRM)** | **[CGRM-Canvas, the figures](https://github.com/Xue-Studios/CGRM-Canvas)** | [Apache License 2.0](LICENSE)

> The v0.2.0 download has the old engine, and neither plots nor the number check. Until the next version, build from source to have them.

It works with any model that speaks the OpenAI API: Foundry Local, Ollama, `llama.cpp`, vLLM, OpenRouter, OpenAI and others.

---

## What you can do with it

| Task | What the app does |
| :--- | :--- |
| **Check an answer** | Says how many of its numbers match a calculation, a constant or the conversation, and names the ones that don't. |
| **Work with your data** | Takes lists of measurements with their units and uncertainties, and calculates means, tests and fits. |
| **Draw a plot** | Takes every number from the engine, refuses units that don't match, and exports to SVG. |
| **Compare** | Asks the same question with and without CGRM, side by side, with the tokens of each. |
| **Use CGRM in another app** | Starts a local proxy at `127.0.0.1:8765/v1` for any other chat client. |

**What it can't tell you.** CGRM checks numbers and units. It doesn't check the reasoning of the model, and it doesn't prove theorems: it can calculate the steps and try an equality on many values, which finds a mistake but proves nothing.

---

## Build and run

You need Rust and the WebView of your system, which Windows 10 and 11 already have. There is no `npm` step.

```bash
cargo test
cargo build --release
./target/release/cgrm-lab   # target\release\cgrm-lab.exe on Windows
```

Every pull request builds the Windows app and opens it with a scripted model. The run keeps the app (`CGRM-Lab-windows`) and pictures of its window (`screenshots`).

---

## More detail

<details>
<summary><strong>1. Which rules a calculation follows</strong></summary>

- The model writes short commands and the engine runs them. Shell commands and `eval()` are blocked, and the app writes only your settings, your sessions and the files that you export. **Sandbox: Strict**, in the top bar, lists the limits.
- `CGRM-Sci` has the units, the CODATA 2022 constants, the 118 elements, error propagation, `solve` and `integrate`. `CGRM-Canvas` has the drawings. Each one can be on, off or automatic.
- Each reply says whether CGRM was used, skipped or cut off, with the tokens of every round.

</details>

<details>
<summary><strong>2. Pictures written as formulas</strong></summary>

A frontier model wrote these three scenes as formulas, with no image model. The renderer in [`src/canvas_dsl.rs`](src/canvas_dsl.rs) draws them at 1920×1080.

| RC Low-Pass Filter + Exact `τ = 0.47 s` Curve (`1,556 BPE tok` · `677.6 ms`) |
| :---: |
| ![RC Low-Pass Filter 1080p](https://raw.githubusercontent.com/Xue-Studios/CGRM-Canvas/main/assets/level2_rc_circuit_1080p.png) |

| Solar System + Kepler 3rd Law (`1,029 BPE tok` · `499.8 ms`) | Procedural `fbm` Mountain & Ocean Horizon (`924 BPE tok` · `602.3 ms`) |
| :---: | :---: |
| ![Solar System Kepler 1080p](https://raw.githubusercontent.com/Xue-Studios/CGRM-Canvas/main/assets/level2_solar_kepler_1080p.png) | ![Procedural fbm Horizon 1080p](https://raw.githubusercontent.com/Xue-Studios/CGRM-Canvas/main/assets/level2_procedural_fbm_1080p.png) |

| Scene (`1920×1080`) | Compiler | Shader DSL (`Qwen2.5 BPE`) | Full `<cgrm>` JSON (incl. `labels` + `Sci`) | CPU `1080p` Time | Compression vs `1080p` / `4K` | `SHA-256` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. RC Filter + `τ = 0.47 s`** | AGY (Frontier LLM) | `1,043 tok` (`1,519 B`) | **`1,556 tok`** (`2,538 B`) | `677.6 ms` | `2,451×` / `9,804×` | `016e14ddf24bbd3a` |
| **2. Solar System + Kepler** | AGY (Frontier LLM) | `730 tok` (`1,010 B`) | **`1,029 tok`** (`1,591 B`) | `499.8 ms` | `3,910×` / `15,640×` | `d98d80412e32e01f` |
| **3. Procedural `fbm` Horizon** | AGY (Frontier LLM) | `810 tok` (`1,190 B`) | **`924 tok`** (`1,426 B`) | `602.3 ms` | `4,362×` / `17,450×` | `1f645fc0ac2fbf1e` |

[CGRM-Sci-LoRA](https://github.com/Xue-Studios/CGRM-Sci-LoRA) trains small models to write these commands.

</details>

<details>
<summary><strong>3. Repository layout</strong></summary>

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

The older `egui` version (`v0.1.0`) is on the branch [`legacy/egui`](https://github.com/Xue-Studios/CGRM-Lab/tree/legacy/egui).

</details>

---

## License

[Apache License 2.0](LICENSE), with a [notice](NOTICE). Versions 0.1.0 and 0.2.0 were published under the MIT License, and stay under it.

The periods of the plot are from Manop et al. (2025), [Research Square preprint rs-5981143](https://doi.org/10.21203/rs.3.rs-5981143/v1), table 3, CC BY 4.0. The fonts of the plots have [their own licenses](licenses/).
