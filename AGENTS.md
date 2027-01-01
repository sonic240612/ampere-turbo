# ampere-turbo v2 — AGENTS.md

## Goal
`ampere-turbo` v2 is a Rust + `llama.cpp` inference server and `sm_86` CUDA kernel platform targeting single-GPU 24 GB NVIDIA Ampere (RTX 3090 / 3090 Ti / A6000) for **Muse-Glimmer-1.5-30B** and **Qwen4-35B-A3B** (plus general `llama.cpp` GGUF models).

## Renewal Roadmap (Branch: `main`, v1 archived at tag `v1.0`)
- **Phase 1 (Complete):** 4-crate Rust Cargo workspace (`ampere-turbo.exe`) replacing `serve/server.py` with 100% API/SSE/Web UI parity, embedded `serve/web` assets (`rust-embed`), native NVML telemetry (`nvml-wrapper` + `nvidia-smi` fallback), Win32 Job Object lifecycle management, GGUF v2/v3 header inspection, and `EngineBackend` trait abstraction.
- **Phase 2 (Complete):**
  - Extracted 6 standalone Ampere CUDA kernel files (`iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, `t2.{cu,cuh}`) into `kernels/sm86/` hooked via `-DAMPERE_KERNELS_DIR` in `ggml-cuda/CMakeLists.txt`.
  - Added `tools/audit-ptxas.ps1` (`cuobjdump --dump-resource-usage`, `-Strict` gate for `STACK:0 LOCAL:0`).
  - Added `crates/ampere-ffi` + `ampere-bridge.dll` (thin C ABI v2 over `server-context` + `server_routes` + `llama-common` + `mtmd`) enabling true zero-HTTP-hop in-process Rust execution (`--backend auto|inproc|proc`).
  - Added `ampere_bridge_set_env` (`_putenv_s` on Windows) so per-model env vars (`AMPERE_LAZY_MMPROJ`, `AMPERE_GLIMMER_EOM_GUARD`, `AMPERE_PREFILL_BITS`, etc.) propagate reliably to `ucrtbase.dll` read by `ampere-bridge.dll` and `ggml-cuda.dll`.
  - Implemented Lazy `mmproj` vision loading (`AMPERE_LAZY_MMPROJ`, auto-trigger on media requests, `GET /api/mmproj/status`, `POST /api/mmproj/load`, `POST /api/mmproj/unload`).
  - Implemented Glimmer `EOM Guard` (`AMPERE_GLIMMER_EOM_GUARD`, max 6 premature `<|eot|>` -> `<|eom|>` rewrites inside `to=self`/`to=commentary`).
- **Phase 3 (Complete):**
  - Eliminated all 15 register spills in `kernels/sm86/iq3u4.cu` (`__launch_bounds__(..., 1)` on the 7 spilling kernel definitions); `audit-ptxas.ps1 -Strict` reports **379/379 kernels with 0 B STACK/LOCAL spill**.
  - Added `ModelFamily` / `RecommendedProfile` detection (`muse-glimmer`, `qwen4-moe`, `qwen-moe`, `dense`) and extra GGUF metadata parsing (`expert_used_count`, `head_count`, `head_count_kv`, `embedding_length`).
  - Added `lazy_mmproj`, `eom_guard`, `backend`, and `resolve_bridge_dll()` to `AmpereConfig` / `ModelConfig` (100% backward-compatible with Phase 1 configs).
  - Added `ampere-turbo bench` CLI subcommand and upgraded `doctor` / `models` / `build-v2.bat` / `run-v2-lazy.bat`.

## Repository Structure
- `Cargo.toml` — Workspace manifest (`ampere-core`, `ampere-ffi`, `ampere-engine`, `ampere-server`, `ampere-cli`)
- `kernels/sm86/` — Standalone Ampere `sm_86` CUDA kernels (`iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, `t2.{cu,cuh}`)
- `tools/audit-ptxas.ps1` — `cuobjdump` resource/spill audit script (`-Strict` fails on any `STACK > 0` or `LOCAL > 0`)
- `crates/ampere-core/` — Config (`ampere_config.json`), GGUF header parser + `ModelFamily`, `LogRing`, `RequestMonitor`, `Totals`, dynamic reasoning budget, FFmpeg detection & video URL normalization
- `crates/ampere-ffi/` — Dynamic C ABI loader (`libloading`) + `bridge/ampere_bridge.{h,cpp}` compiled into `ampere-bridge.dll`
- `crates/ampere-engine/` — `EngineBackend` trait, `args.rs`, `InProcessBackend` (0 HTTP hops), `LlamaServerBackend` subprocess fallback, `WindowsJob`, `HardwareSampler`
- `crates/ampere-server/` — `axum` 0.7 router, embedded `serve/web` assets, SSE streams, OpenAI/Anthropic handler forwarding via `EngineBackend::forward_request`, `/api/mmproj/{status,load,unload}`
- `crates/ampere-cli/` — Single binary `ampere-turbo.exe` (`serve`, `doctor`, `models`, `bench`)
- `build-ninja.bat` — CMake/Ninja build for `llama-server.exe`, `ggml-cuda.dll` (`AMPERE_KERNELS_DIR`), and `ampere-bridge.dll` (`AMPERE_BRIDGE_DIR`)
- `build-v2.bat` — Full v2 pipeline: `build-ninja.bat` -> `tools/audit-ptxas.ps1 -Strict` -> `cargo build --release -p ampere-cli`
- `run-v2-lazy.bat` — Launches `ampere-turbo.exe serve --lazy --backend auto`
- `patches/ampere-v2.patch` — 10th layer patch capturing v2 CMake hooks (`AMPERE_KERNELS_DIR`, `AMPERE_BRIDGE_DIR`), deduplication of extracted `kernels/sm86/` sources, Lazy `mmproj`, Glimmer `EOM Guard`, and Rank-1 LoRA `W4A8` prefill fusion
- `llama.cpp/` — Pinned upstream submodule (`2fead039fe2fd66454700420662ccb7132ef6f09`) with the 10-patch stack (`glimmer-turbo.patch` through `ampere-v2.patch`)

## Tech Stack
- Rust `1.98.0` (`edition = 2021`, `lto = "thin"`, `strip = "symbols"`)
- `axum 0.7`, `tokio 1`, `libloading 0.8`, `reqwest 0.12` (`rustls-tls`), `nvml-wrapper 0.10`, `rust-embed 8`, `clap 4`, `windows-sys 0.59`
- C++/CUDA backend: `llama.cpp` (`CMAKE_CUDA_ARCHITECTURES=86`, CUDA 13.2, MSVC 2022, Ninja)

## Build, Test, and Run Commands (Windows PowerShell 5.1)
- Full build + strict spill audit: `.\build-v2.bat`
- Unit tests: `cargo test --workspace`
- Spill audit: `powershell -ExecutionPolicy Bypass -File .\tools\audit-ptxas.ps1 -Strict`
- Diagnostics: `.\target\release\ampere-turbo.exe doctor --config ampere_config.json`
- Model summary: `.\target\release\ampere-turbo.exe models --config ampere_config.json`
- Benchmark: `.\target\release\ampere-turbo.exe bench --config ampere_config.json --model <id> --prompt-tokens 2048 --gen-tokens 64 --runs 1 --backend inproc`
- Lazy server: `.\target\release\ampere-turbo.exe serve --config ampere_config.json --lazy --backend auto` (or `.\run-v2-lazy.bat`)

## Key Design Decisions
- Wrap `server-context` + `server_routes` behind `ampere-bridge.dll` C ABI v2 rather than raw `llama.h`, preserving DFlash-2 32-node adaptive tree, Jinja chat templates, tool-call parsing, grammar, LoRA, and `mtmd` image+video without reimplementation.
- Propagate per-model env vars via `ampere_bridge_set_env` (`_putenv_s`) in addition to Rust `std::env::set_var` so `ucrtbase.dll` inside `ampere-bridge.dll` and `ggml-cuda.dll` always observes updated values.
- Retain `--backend proc` subprocess fallback alongside default `--backend inproc` (via `--backend auto`) to preserve crash isolation when desired.

## Current Status & Remaining Work
- Phase 1, Phase 2, Phase 3, Rank-1 LoRA `W4A8` prefill fusion, and the full 256K 6-config benchmark suite (`v2` vs. `Basalt-Ampere v0.12.0`) are complete and promoted to `main` (v1 archived at tag `v1.0`, remote/local `v2` branch removed after PR #1 merge).
- `patches/ampere-v2.patch` (`305,170 B`, 14 files: 6 extracted kernel deletions + 8 modified files) verified cleanly over `2fead039fe2fd66454700420662ccb7132ef6f09` + 9 base patches (`FILES_COMPARED=77`, `MISMATCH=0`).
- `build-v2.bat`: exit 0 (`381/381` `sm_86` kernels at `0 B` STACK/LOCAL spill; targeted `ampere_prefill_mul_mat|iq3u4_q4u_prefill_kernel` `18/18` at `0 B` spill).
- `cargo test --workspace`: 11/11 PASS (including real `ampere-bridge.dll` ABI v2 load test, real GGUF header parse, `accepts_large_4mib_request_body_without_413`, and `model_config_defaults_thinking_guards`).
- Thinking-only loop & codeblock guard ported into `common/reasoning-budget.{h,cpp}` + `common/sampling.cpp` (`AMPERE_THINKING_LOOP_TOKENS=256` single-token + 2–64-token periodic loop detection, `AMPERE_THINKING_MAX_CODEBLOCKS=8`), exposed via `ampere_engine_thinking_guard_stats` and `/v1/status` (`thinking_guard`), verified by 17/17 C++ tests and live `inproc` DFlash-2 E2E.
- Request body limit raised from axum's default 2 MiB to `256 MiB` (`MAX_REQUEST_BODY_BYTES` in `crates/ampere-server/src/routes.rs`), fixing HTTP `413` on large agent contexts and multimodal payloads.
- Dashboard model selector (`serve/web/app.css`) updated so long model IDs expand up to `min(640px, 100vw - 24px)` without ellipsis truncation.
- Full 256K benchmark (`245 W`, `cache_n=0`): `30/30` Cold-Prefix NIAH PASS, `24/24` Vision OCR PASS, `18/18` strict JSON PASS, Lazy `mmproj` auto-load + unload verified across all 5 `v2` configs (reclaiming ~3.2–3.6 GiB).
- Optional future work: benchmark a local `Qwen4-35B-A3B` GGUF once placed in `C:\LLM\llama.cpp\models\`, add end-to-end multimodal video trigger test for auto-loading deferred `mmproj`, and quiet tensor-loading logs in `ampere-turbo bench` (`--quiet` flag).
