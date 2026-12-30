# ampere-turbo v2 — AGENTS.md

## Goal
`ampere-turbo` v2 is a Rust + `llama.cpp` inference server and kernel platform targeting single-GPU 24 GB NVIDIA Ampere (`sm_86`, RTX 3090 / 3090 Ti / A6000) for **Muse-Glimmer-1.5-30B** and **Qwen4-35B-A3B** (plus general `llama.cpp` GGUF models).

## Renewal Roadmap (Branch: `v2`)
- **Phase 1 (Complete):** 4-crate Rust Cargo workspace (`ampere-turbo.exe`) replacing `serve/server.py` with 100% API/SSE/Web UI parity, embedded `serve/web` assets (`rust-embed`), native NVML telemetry (`nvml-wrapper` + `nvidia-smi` fallback), Win32 Job Object lifecycle management, GGUF v2/v3 header inspection, and `EngineBackend` trait abstraction.
- **Phase 2 (Pending):** Separate custom CUDA kernels from `patches/` into `kernels/sm86/` with minimal `llama.cpp` hooks, link `libllama` + `libmtmd` directly via `ampere-ffi` (zero HTTP proxy hop), add lazy `mmproj` vision loading, and add Glimmer `EOM Guard`.
- **Phase 3 (Pending):** Port high-value `sm_86` kernels (`W4A8` 1-shot INT8 unpack + `cuBLAS INT8` prefill, GPU Top-K / 1-pass LM-head argmax, DFlash-2 `SVD512` shortlist LM-head) with `ptxas -v` / `cuobjdump` `spill 0 B` audit gates.

## Repository Structure
- `Cargo.toml` — Workspace manifest (`ampere-core`, `ampere-engine`, `ampere-server`, `ampere-cli`)
- `crates/ampere-core/` — Config (`ampere_config.json`), GGUF header parser, `LogRing`, `RequestMonitor`, `Totals`, dynamic reasoning budget, FFmpeg detection & video URL normalization
- `crates/ampere-engine/` — `EngineBackend` trait, `LlamaServerBackend` subprocess manager, `WindowsJob` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), `HardwareSampler` (NVML + `nvidia-smi` fallback + Windows CPU/RAM)
- `crates/ampere-server/` — `axum` 0.7 router, embedded `serve/web` assets, SSE streams (`/api/state/stream`, `/api/logs/stream`), OpenAI/Anthropic reverse proxy with streaming telemetry capture
- `crates/ampere-cli/` — Single binary `ampere-turbo.exe` (`serve`, `doctor`, `models`)
- `build-v2.bat`, `run-v2-lazy.bat` — Windows build/launch scripts for v2 (v1 `.bat` files preserved on `v2` until Phase 2)
- `llama.cpp/` — Pinned upstream submodule (`2fead039fe2fd66454700420662ccb7132ef6f09`) with 9-patch stack (`patches/`)
- `serve/web/` — Web dashboard frontend assets (embedded into `ampere-turbo.exe` at compile time; overrideable via `AMPERE_WEB_DEV_DIR`)

## Tech Stack
- Rust `1.98.0` (`edition = 2021`, `lto = "thin"`, `strip = "symbols"`)
- `axum 0.7`, `tokio 1`, `reqwest 0.12` (`rustls-tls`), `nvml-wrapper 0.10`, `rust-embed 8`, `clap 4`, `windows-sys 0.59`
- C++/CUDA backend: `llama.cpp` (`CMAKE_CUDA_ARCHITECTURES=86`, CUDA 13.2, MSVC 2022)

## Build, Test, and Run Commands (Windows PowerShell 5.1)
- Unit tests: `cargo test --workspace`
- Release build: `cargo build --release -p ampere-cli` (or `.\build-v2.bat`)
- Diagnostics: `.\target\release\ampere-turbo.exe doctor --config ampere_config.json`
- Model summary: `.\target\release\ampere-turbo.exe models --config ampere_config.json`
- Lazy server: `.\target\release\ampere-turbo.exe serve --config ampere_config.json --lazy` (or `.\run-v2-lazy.bat`)
- Optional isolated totals file (for testing): `--totals-file <path>`

## Key Design Decisions
- Keep `llama.cpp` as the inference foundation (standard GGUF, LoRA, `mtmd` image+video, `qwen4exp` support).
- Isolate backend behind `EngineBackend` trait so Phase 2 FFI (`libllama` + `libmtmd`) swaps in without rewriting `ampere-server` or `ampere-cli`.
- Enforce Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) on every spawned `llama-server.exe` to prevent zombie VRAM leaks.
- Maintain 100% route and JSON schema parity with `serve/server.py` so existing `serve/web` JS works unmodified.

## Current Status & Remaining Work
- Phase 1 complete, unit-tested (7/7 PASS), release-built (`8.37 MiB`), verified via `doctor`, `models`, and live E2E test (`loyal-6gb-chips-q8`, non-stream + stream + `/api/monitor` + Job Object cleanup).
- Note: Local `Qwen4-35B-A3B` GGUF is not yet present in `C:\LLM\llama.cpp\models\`; GGUF header parser already supports `qwen4exp`.
- Next: Phase 2 (`kernels/sm86/` separation, `ampere-ffi` direct `libllama`/`libmtmd` link, lazy `mmproj`, Glimmer `EOM Guard`).
