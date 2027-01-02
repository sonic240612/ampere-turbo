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
  - Added `ampere-turbo bench` CLI subcommand and upgraded `doctor` / `models` / `build-v2.bat` / `run-v2.bat` / `run-v2-lazy.bat`.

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
- `run-v2.bat` — Launches `ampere-turbo.exe serve --backend auto` (auto-loads default model)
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
- Server (auto-load): `.\target\release\ampere-turbo.exe serve --config ampere_config.json --backend auto` (or `.\run-v2.bat`)
- Lazy server: `.\target\release\ampere-turbo.exe serve --config ampere_config.json --lazy --backend auto` (or `.\run-v2-lazy.bat`)

## Key Design Decisions
- Wrap `server-context` + `server_routes` behind `ampere-bridge.dll` C ABI v2 rather than raw `llama.h`, preserving DFlash-2 32-node adaptive tree, Jinja chat templates, tool-call parsing, grammar, LoRA, and `mtmd` image+video without reimplementation.
- Propagate per-model env vars via `ampere_bridge_set_env` (`_putenv_s`) in addition to Rust `std::env::set_var` so `ucrtbase.dll` inside `ampere-bridge.dll` and `ggml-cuda.dll` always observes updated values.
- Retain `--backend proc` subprocess fallback alongside default `--backend inproc` (via `--backend auto`) to preserve crash isolation when desired.

## Current Status & Remaining Work
- Phase 1, Phase 2, Phase 3, Rank-1 LoRA `W4A8` prefill fusion, and the full 256K 6-config benchmark suite (`v2` vs. `Basalt-Ampere v0.12.0`) are complete and promoted to `main` (v1 archived at tag `v1.0`, remote/local `v2` branch removed after PR #1 merge).
- `patches/ampere-v2.patch` (`380,416 B`, 23 files) verified cleanly over `2fead039fe2fd66454700420662ccb7132ef6f09` + 9 base patches (`FILES_COMPARED=80`, `MISMATCH=0`).
- **Auto Prefill/Sparse Variants & 0-ms Hot-Switch (Complete):**
  - `kernels/sm86/ampere-sparse-attn.cu`: `get_cfg()` reads `AMPERE_SPARSE_DECODE`, `AMPERE_SPARSE_PREFILL`, and `AMPERE_SPARSE_MIN_KV` live (logs on change).
  - `crates/ampere-core/src/config.rs`: Added `sparse_prefill`, `prefill_variants`, `sparse_prefill_variant` (`64`), `variant_of`, `AmpereConfig::expand_prefill_variants()`, and `ModelConfig::same_physical_model()`.
  - `crates/ampere-engine/src/{args,inproc}.rs`: Propagates `AMPERE_SPARSE_PREFILL` and performs 0-ms in-process hot-switch (no weight reload) when switching variants of the same physical model.
  - `crates/ampere-server/src/routes.rs`: Exposes `prefill_bits` / `sparse_prefill` on `/v1/status`; explicit variant API calls auto hot-switch while base ID requests (e.g. Pi Agent) preserve the active variant.
- **Multi-Host Loopback + Tailscale Binding (Complete):**
  - `crates/ampere-cli/src/main.rs`: Supports comma-separated `--host` / `cfg.host` (`localhost`, IPv4/IPv6 literals, dynamic `tailscale` via `tailscale ip -4` with loopback fallback if offline); spawns one `axum::serve` listener per bound address sharing `AppState` and a `watch` shutdown channel (never binds `0.0.0.0`). `doctor` validates all resolved ports.
- `build-v2.bat`: exit 0 (`381/381` `sm_86` kernels at `0 B` STACK/LOCAL spill; all 14 `ampere_prefill*`, 2 `u4_verify16_kernel<2,4,true,false,false/true>`, and 32 `u4_mul_mat<P=2>` instantiations verified `STACK:0 LOCAL:0` via `cuobjdump`, `TOTAL=48 SPILLS=0`).
- `cargo test --workspace`: 13/13 PASS (including `resolve_multi_host_and_dedup`, `expand_prefill_variants_and_same_physical_model`, real `ampere-bridge.dll` ABI v2 load test, real GGUF header parse, `accepts_large_4mib_request_body_without_413`, and `model_config_defaults_thinking_guards`).
- `test-reasoning-budget.cpp`: 17/17 PASS.
- Lossless speedup pass (RTX 3090, 245 W, `W4A8`, `SPEC_TREE_N=32`, LoRA ON):
  - Evaluated and rejected `cuBLAS`/`cuBLASLt` INT8 prefill (`u4-cublas-i8.cuh` reverted): pure GEMM burst hit `4,028–4,306 t/s` (`232.4 TOPS`), but stock GGUF `Q4_U`/`Q4_US` unpack + `i32->f32` epilogue DRAM round-trips (`+185 ms/1K tok`) made E2E slower (`1,510 t/s` NOH, `1,056 t/s` H128) than native fused `W4A8`.
  - Enabled `ubatch=2048` in `ampere_config.json` (`1,739.1 -> 1,925.1 t/s` at 16K, `2,662 t/s` at 0–8K; `262K` + DFlash-2 + LoRA fits at `20,322 MiB` `INT4` / `20,437 MiB` `UD-Q4`).
  - Added spill-free 4-warp x 2-tile `ampere_prefill_mul_mat_nt2` (`AMPERE_PREFILL_NT2`, auto-enabled for `Q4_US`/`has_s=true`, `lora=false`, bit-identical `64/64` `dlogp=0.000000`; `UD-Q4` `1,634.7 -> 1,692.0 t/s`).
  - Added 8-bit (`P=2`) verify path (`AMPERE_U4_VERIFY_BITS=8` default for `ncol >= 16`, partial logits kept on `P=3`, `AMPERE_U4_DRAFT_BITS=12` default) across `u4.{cuh,cu}`, `smallops.cu`, `dflash2-attn.cu`, and `dflash2-fuse.cu`: `INT4` `tgt 24.50 -> 23.21 ms` (`-5.3%`), `dft 3.26 -> 2.94 ms` (`-9.8%`), `UD-Q4` `tgt 25.14 -> 23.64 ms` (`-6.0%`), `96.3 -> 103.1 t/s` (`+7.1%`), `V8 vs AR` prefix parity `96/96` (`prefix_mean_dlogp=0.00511`), `64K NIAH` PASS on both models.
  - Optimized cold boot in `src/llama-q4u.h` (persistent `q4u_thread_pool` + 1-pass `q4u_classify` with 64-block serial fast-reject) and `src/llama-model-loader.cpp` (reusable `2 x 32 MiB` pinned host staging double-buffer overlapping CPU repack with PCIe DMA): `INT4` `13.79–15.05 s -> 11.41 s` (`80K`) / `12.30 s` (`262K` `inproc` + lazy `mmproj`), `UD-Q4` `14.38 s -> 11.44 s` (`80K`).
  - Live `ampere-turbo.exe` (`inproc`, `262K`, `ubatch=2048`): exact `"391"` answer (`241.2 t/s`), `20,731 / 24,576 MiB`, `/v1/status` reports `loaded: true`, `thinking_guard: {loop_tokens: 256, max_codeblocks: 8}`, `eom_guard.enabled: true`.
- 280 W zero-loss tuning pass (RTX 3090 `280.00 W`, `W4A8`, `SPEC_TREE_N=32`, LoRA ON, DFlash-2, `ub=2048`):
  - Evaluated and reverted `DS_SM86` C6-style direct-read `mma.sync.m16n8k32.s8.s8` (`u4-prefill-s8.cuh` `S8 v3`, `215.2 TOPS` standalone, `64/64` Top-1, `dl=0.00123–0.00130`): E2E regressed vs native fused `W4A8` (`INT4` `1,151.4` vs `1,830.4 t/s`; `UD-Q4` `1,444.3` vs `1,637.3 t/s`) due to per-128 metadata/IMAD overhead and un-fused Gate+Up DRAM round-trips.
  - Added `cudaFuncAttributePreferredSharedMemoryCarveout = 100` to `ampere_prefill_launch_kernel` and `ampere_prefill_launch_nt2` (`u4.cu`), unlocking `2 CTAs/SM` for `P=2` non-SwiGLU kernels (`33.5 KiB` SMEM x 2 <= `100 KiB`).
  - Added bank-conflict-free `[64][132]` SMEM transpose + coalesced `float4` global store epilogue in `ampere_prefill_mul_mat` (`P >= 2 && !lora`) and `ampere_prefill_mul_mat_nt2` (`P >= 2`, `0 B` extra SMEM, bit-identical `64/64` `dlogp=0.00157 / 0.00209`). Keeping scalar epilogue for `lora=true` holds both `has_s=false/true` at `128 REG, STACK:0`.
  - Eliminated 3 hidden register spills in `u4_mul_mat<P=2, ncg=4, swiglu=true>` (`nt=2, nw=2, nv=2` for `ncol > 32`; `nt=2, nw=2, nv=1` for `ncol <= 32`) -> `46/46` prefill and `P=2` decode kernels at `STACK:0 LOCAL:0`.
  - Kept `AMPERE_PREFILL_NT2` auto-default = `has_s`, `ubatch=2048` (`ub=4096` regressed 16K), `AMPERE_U4_DRAFT_BITS=12` (beat `8`), and original `ncg=2` `u4_select<2>` layout (`SEL=0` beat `SEL=1/2` by `-1.08 to -3.32 ms/step`).
  - Clean `280 W` (`-c 81920 -md`): `INT4` `PP16K 1,597.0 -> 1,620.4 t/s` (`0–8K 2,277.4 t/s`, `JSON384 125.5 -> 143.7 t/s`, `step 30.31 -> 29.52 ms`, `V8 vs AR 96/96 dl=0.00100`, `64K NIAH PASS`); `UD-Q4` `load 14.34 -> 10.83 s`, `PP16K 1,460.7 -> 1,582.0 t/s` (`+8.3%`, `0–8K 2,185.0 t/s`, `PP64K 1,434.8 t/s`, `V8 vs AR 96/96 dl=0.00148`, `64K NIAH PASS`). Without DFlash-2 (`-c 32768`): `UD-Q4` `16K log 1,867 -> 2,072.6 t/s (+11.0%)`, `8K 2,106.7 -> 2,461.8 t/s (+16.9%)`.
- Option A dedicated tile redesign (`280 W`, LoRA ON, `--spec-type draft-dflash --spec-draft-n-max 15`, `ub=2048`):
  - Added `u4_verify16_kernel<NW=2, NV=4, swiglu=true, lora=false, has_s>` (`AMPERE_U4_VERIFY16=1` default) in `u4-kernels.cuh` / `u4.cu` (`2-stage cp.async` SMEM activation staging shared across 4 row-tile warps, `REG:98/114, STACK:0`, down from `204–218 REG`; `V8 vs AR 96/96` `dl=0.00127` `INT4` / `0.00102` `UD-Q4`).
  - Rejected and reverted `ampere_prefill_swiglu_2d` (`4x2` `64x64`, `REG:127/128, STACK:0`: regressed prefill `INT4 1,803.6 -> 1,081.3`, `UD-Q4 1,635.4 -> 1,454.8 t/s`), `ffn_down` `nt=1, nw=6/4`, and `plain` `verify16`.
  - Updated `ampere_config.json` `spec_tree_n: 32 -> 16` for `muse-glimmer-1.5-int4` and `muse-glimmer-1.5-ud-q4` so 100% of verify rounds stay in the `M<=16` `u4_verify16_kernel` tile (zero `n=24` spillover).
  - Clean paired `N=16` A/B (`LEG -> SW1`): `INT4` `avg 191.7 -> 205.2 t/s (+7.0%)`, `step 30.96 -> 29.00 ms (-1.96 ms)`, `tgt 26.37 -> 24.65 ms (-1.72 ms)`; `UD-Q4` `avg 195.6 -> 210.2 t/s (+7.5%)`.
  - Final `280 W` checks (16% background desktop GPU load noted): `INT4` `vs12=64/64 dl=0.00068`, `64K NIAH PASS`, `8K 2,290.2 t/s`, `16K log 1,805.1 t/s`, `CLEAN avg=189.1 / LPROF2=200.6 t/s`; `UD-Q4` `vs12=64/64 dl=0.00133`, `64K NIAH PASS`, `load 11.12 s`, `8K 2,148.8 t/s`, `16K log 1,800.1 t/s`, `CLEAN avg=194.5 / LPROF2=203.2 t/s`; live `inproc 262K` `'391'` (`213.5 t/s`, `20,706 / 24,576 MiB`, `CUDA_GRAPH_ERRS=0`).
- Thinking-only loop & codeblock guard ported into `common/reasoning-budget.{h,cpp}` + `common/sampling.cpp` (`AMPERE_THINKING_LOOP_TOKENS=256` single-token + 2–64-token periodic loop detection, `AMPERE_THINKING_MAX_CODEBLOCKS=8`), exposed via `ampere_engine_thinking_guard_stats` and `/v1/status` (`thinking_guard`), verified by 17/17 C++ tests and live `inproc` DFlash-2 E2E.
- Request body limit raised from axum's default 2 MiB to `256 MiB` (`MAX_REQUEST_BODY_BYTES` in `crates/ampere-server/src/routes.rs`), fixing HTTP `413` on large agent contexts and multimodal payloads.
- Dashboard model selector (`serve/web/app.css`) updated so long model IDs expand up to `min(640px, 100vw - 24px)` without ellipsis truncation.
- Full 256K benchmark (`245 W`, `cache_n=0`): `30/30` Cold-Prefix NIAH PASS, `24/24` Vision OCR PASS, `18/18` strict JSON PASS, Lazy `mmproj` auto-load + unload verified across all 5 `v2` configs (reclaiming ~3.2–3.6 GiB).
- Optional future work: benchmark a local `Qwen4-35B-A3B` GGUF once placed in `C:\LLM\llama.cpp\models\`, add end-to-end multimodal video trigger test for auto-loading deferred `mmproj`, and quiet tensor-loading logs in `ampere-turbo bench` (`--quiet` flag).
