<div align="center">

<p>
  <img src="assets/banner.svg" alt="ampere-turbo" width="760">
</p>

<p>
  <strong>Hybrid GGUF inference engine for NVIDIA Ampere (<code>sm_86</code>) — combining <a href="https://github.com/NevermindNilas/glimmer-turbo">glimmer-turbo</a>, <a href="https://github.com/Artiik373/amperite">Amperite</a>, and <a href="https://github.com/jesdga95/basalt">Basalt</a> on <a href="https://github.com/ggml-org/llama.cpp">llama.cpp</a>.</strong>
</p>

<p>
  <a href="LICENSE"><img src="assets/badge-license.svg" alt="License: MIT"></a>
  <a href="#requirements"><img src="assets/badge-cuda.svg" alt="CUDA 13.x"></a>
  <a href="#requirements"><img src="assets/badge-arch.svg" alt="Arch: Ampere sm_86"></a>
  <a href="#quick-start"><img src="assets/badge-os.svg" alt="OS: Windows x64"></a>
</p>

<p>
  <a href="#quick-start">Quick Start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture--patch-stack">Patch Stack</a> ·
  <a href="#web-dashboard--proxy">Dashboard</a> ·
  <a href="#tuning-environment-variables">Tuning</a> ·
  <a href="#credits--license">Credits &amp; License</a>
</p>

<p>
  <strong>English</strong> · <a href="README_ko.md">한국어</a>
</p>

</div>

---

## Ampere Turbo v2

Ampere Turbo v2 is promoted as the default engine on `main` (v1 is archived at tag `v1.0`). It replaces the legacy Python proxy (`serve/server.py`) with a single Rust binary (`ampere-turbo.exe`) linked in-process to `llama.cpp` via `ampere-bridge.dll` (zero HTTP proxy hop):

- **Modular `sm_86` kernels (`kernels/sm86/`):** Standalone `iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, and `t2.{cu,cuh}` compiled via `-DAMPERE_KERNELS_DIR`, audited by `tools/audit-ptxas.ps1 -Strict` (**381/381 kernels, 0 B STACK/LOCAL spill**).
- **In-process FFI (`crates/ampere-ffi` + `ampere-bridge.dll`):** Preserves DFlash-2 32-node adaptive tree, Jinja chat templates, tool calls, grammar, LoRA, and `mtmd` image/video while keeping `--backend proc` subprocess fallback available (`--backend auto|inproc|proc`).
- **Fused Rank-1 LoRA `W4A8` prefill:** Fuses rank-1 `lora_a`/`lora_b` directly into `ampere_prefill_mul_mat`, `smallops_attn_combine_u4`, and `iq3u4_q4u_prefill_kernel`, eliminating the fallback penalty on LoRA-adapted models.
- **Lazy `mmproj` vision loading:** Defers `mmproj` until the first multimodal request (or `POST /api/mmproj/load`), saving **~3.9 GiB VRAM** on text-only runs and reclaiming **~3.5 GiB** on `POST /api/mmproj/unload`.
- **Glimmer `EOM Guard`:** Guards `to=self` / `to=commentary` messages against premature `<|eot|>` termination (rewriting to `<|eom|>` up to 6 times per request).
- **Thinking Loop & Codeblock Guard:** Monitors only the thinking block (`REASONING_BUDGET_COUNTING`) and forces a UTF-8-safe close when a single token or 2–64-token cycle repeats for `thinking_loop_tokens` (default `256`) or when `thinking_max_codeblocks` (default `8`) fenced code blocks complete. Final answer text is never modified.
- **First-class profiles & CLI:** `build-v2.bat` (build + strict spill audit + Rust release), `run-v2.bat`, `run-v2-lazy.bat`, `ampere-turbo doctor`, `ampere-turbo models`, and `ampere-turbo bench`.

---

> **Note:** Built and tuned specifically for single-GPU 24 GB NVIDIA Ampere (`sm_86`, RTX 3090 / 3090 Ti / A6000) running **Muse-Glimmer-1.5-30B** (both Unsloth `UD-Q4_K_XL` and Meta official `INT4-Q4_K`) with 256K `q8_0` KV cache, DFlash-2 speculative decoding, and multimodal image & video support (FFmpeg required for video).

## Why Ampere Turbo?

- **Fastest of both worlds (Hybrid Decode + Prefill):** Keeps `glimmer-turbo`'s low-latency decode path (`ncol <= 32`) untouched—`Q4_U` / `Q4_US` INT4 Tensor Core kernels (`mma.sync.aligned.m16n8k64`), L2 weight prefetch, DFlash-2 32-node adaptive draft tree, and `smallops` fusion—while routing prompt prefill (`ncol >= 64`) through an `Amperite`-ported shared-memory tiled W4A4/W4A8 GEMM (`ampere_prefill_mul_mat`).
- **Dramatic long-context prefill speedup:** Up to **2,670.0 t/s 16K cold prefill** (`6.31 s` TTFT) and **1,213.5 t/s 240K cold prefill** (`198.6 s` TTFT) on `INT4-Q4_K (W4A4)` — and flat **`O(1)` 1,841.3–1,889.3 t/s** across 16K–240K on `W4A8` with opt-in `AMPERE_SPARSE_PREFILL=64` (cutting 240K TTFT from `235.1 s` to **`130.6 s`**) — while preserving **5/5 NIAH** accuracy and **4/4 Vision OCR** (as fast as **2.02 s**).
- **Built-in Rust Server & Basalt-style Web Dashboard (`ampere-turbo.exe`):** Single native binary embedding `serve/web/` assets (`rust-embed`) with in-process `ampere-bridge.dll` FFI, model switching, live Decode/Prefill sparklines, native NVML GPU/CPU telemetry, OpenAI/Anthropic-compatible API, full request/reasoning/tool-call inspector (`/api-monitor`), Win32 Job Object lifecycle management, and built-in chat drawer.
- **Clean patch-over-upstream architecture:** Ships as 10 auditable layered patches applied cleanly over pinned `llama.cpp` commit `2fead039f`.

---

## Benchmarks

Single **RTX 3090 (24 GB)** at **245 W** power limit, Windows 11 x64, CUDA 13.2, 256K context, **Ampere Turbo v2 (in-process FFI, `u4_verify16_kernel`, `SPEC_TREE_N=16`, `ubatch=2048`, fused `OpenUncensored-LoRA`, resident `mmproj` with `image_max_tokens=2048`, `q8_0` KV, `AMPERE_BLOCK_KV=0` cold measurement)** vs. **`Basalt-Ampere v0.12.0` (`NVFP4` + native `--ablate`, `int8` KV, `spec=16`, dynamic vision)**:

<p align="center">
  <img src="assets/bench-overview.png" alt="Ampere Turbo v2 vs Basalt-Ampere Benchmark Overview" width="900">
</p>
<p align="center">
  <img src="assets/bench-rankings.png" alt="Ampere Turbo v2 vs Basalt-Ampere Speed Rankings" width="900">
</p>
<p align="center">
  <img src="assets/bench-lora-sparse.png" alt="Ampere Turbo v2 LoRA ON vs OFF and AMPERE_SPARSE_PREFILL=64 Scaling" width="900">
</p>

### Full 256K Matrix: `Ampere Turbo v2` vs. `Basalt-Ampere` (245 W, `LoRA ON`, Dense Prefill, `temp=0.0`, `seed=42`, `cached_tokens=0`)

| Engine / Model & Mode | Short Avg | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | 240K TTFT | Vision OCR | VRAM (Load / Peak) / Load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v2 INT4-Q4_K` (W4A4)** | 174.3 t/s | **2,670.0** / 298.6 | **2,479.8** / 342.6 | **2,128.8** / 308.0 | **1,725.5** / 141.2 | **1,213.5** / 127.7 | **198.6 s** | **4/4 (2.02 s)** | 21.29 / 22.06 GiB / 12.36 s |
| **`v2 INT4-Q4_K` (W4A8)** | 182.3 t/s | 1,884.3 / 255.4 | 1,797.8 / 330.2 | 1,603.5 / **402.5** | 1,365.0 / **161.5** | 1,024.6 / 139.5 | 235.1 s | 4/4 (2.31 s) | 21.33 / 22.10 GiB / 12.36 s |
| **`v2 UD-Q4_K_XL` (W4A4)** | 178.6 t/s | 2,596.8 / 249.1 | 2,411.2 / **346.4** | 2,083.0 / 337.2 | 1,695.5 / 142.0 | 1,196.4 / 109.2 | 201.4 s | 4/4 (2.06 s) | 21.44 / 22.17 GiB / 17.95 s |
| **`v2 UD-Q4_K_XL` (W4A8)** | **183.1 t/s** | 1,878.0 / **349.8** | 1,787.0 / 301.0 | 1,594.5 / 306.4 | 1,356.3 / 144.2 | 1,015.6 / **171.6** | 237.1 s | 4/4 (2.34 s) | 21.44 / 22.21 GiB / 11.80 s |
| **`Basalt-Ampere` (`NVFP4` + `--ablate`)** | 101.1 t/s | 1,811.0 / 112.0 | 1,752.7 / 149.4 | 1,634.2 / 138.5 | 1,460.2 / 133.8 | 1,102.5 / 98.6 | 218.0 s | 4/4 (3.58 s) | **18.93 / 20.76 GiB** / **7.46 s** |

### Short-Context 5-Workload Breakdown (`tok/s`, `temp=0.0`, `seed=42`)

| Engine / Model & Mode | Korean Chat | Python Code | Struct JSON | English Prose | Korean Think | Short Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`v2 INT4-Q4_K` (W4A4)** | **103.4** | 185.6 | 303.8 | 116.7 | 162.1 | 174.3 |
| **`v2 INT4-Q4_K` (W4A8)** | 103.3 | 205.3 | 299.4 | **121.6** | **181.9** | 182.3 |
| **`v2 UD-Q4_K_XL` (W4A4)** | 102.9 | 189.2 | **312.5** | 121.3 | 166.9 | 178.6 |
| **`v2 UD-Q4_K_XL` (W4A8)** | 97.7 | **212.9** | 309.6 | 117.0 | 178.4 | **183.1** |
| **`Basalt-Ampere` (`NVFP4` + `--ablate`)** | 60.5 | 107.0 | 167.4 | 69.2 | 101.2 | 101.1 |

### `LoRA ON` vs. `LoRA OFF` Speed Comparison (`W4A8`, 245 W, `temp=0.0`, `seed=42`)

| Model | Workload / Metric | LoRA ON (Fused) | LoRA OFF (Stock) | ON vs. OFF |
| --- | --- | ---: | ---: | ---: |
| **`INT4-Q4_K`** | Korean Chat (`tok/s`) | 103.3 | 94.0 | **+9.9%** |
| **`INT4-Q4_K`** | Python Code (`tok/s`) | 205.3 | 182.4 | **+12.6%** |
| **`INT4-Q4_K`** | Struct JSON (`tok/s`) | 299.4 | 298.1 | +0.4% |
| **`INT4-Q4_K`** | English Prose (`tok/s`) | 121.6 | 122.9 | -1.1% |
| **`INT4-Q4_K`** | Korean Think (`tok/s`) | 181.9 | 160.9 | **+13.1%** |
| **`INT4-Q4_K`** | **Short Avg (`tok/s`)** | **182.3** | 171.7 | **+6.2%** |
| **`INT4-Q4_K`** | **16K Cold Prefill (`tok/s`)** | **1,884.3** | 1,882.1 | +0.1% |
| **`UD-Q4_K_XL`** | Korean Chat (`tok/s`) | 97.7 | 95.3 | +2.5% |
| **`UD-Q4_K_XL`** | Python Code (`tok/s`) | 212.9 | 203.7 | +4.5% |
| **`UD-Q4_K_XL`** | Struct JSON (`tok/s`) | 309.6 | 311.2 | -0.5% |
| **`UD-Q4_K_XL`** | English Prose (`tok/s`) | 117.0 | 124.0 | -5.6% |
| **`UD-Q4_K_XL`** | Korean Think (`tok/s`) | 178.4 | 181.3 | -1.6% |
| **`UD-Q4_K_XL`** | **Short Avg (`tok/s`)** | **183.1** | **183.1** | 0.0% |
| **`UD-Q4_K_XL`** | **16K Cold Prefill (`tok/s`)** | 1,878.0 | **1,897.5** | -1.0% |

### `AMPERE_SPARSE_PREFILL=64` vs. Dense (`0`) Prefill Comparison (`W4A8`, `LoRA ON`, 245 W, `cached_tokens=0`)

`AMPERE_SPARSE_PREFILL=64` activates above `AMPERE_SPARSE_MIN_KV=24576` (32K–240K) while remaining 100% dense below threshold.

| Depth | `INT4` Dense (0) | `INT4` SP64 (`Δ`) | `INT4` TTFT (SP64 vs. Dense) | `UD-Q4` Dense (0) | `UD-Q4` SP64 (`Δ`) | `UD-Q4` TTFT (SP64 vs. Dense) | NIAH (I / U) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **16K** | 1,884.3 t/s | 1,885.4 t/s (+0.1%) | 8.9 s vs. 8.9 s | 1,878.0 t/s | 1,883.0 t/s (+0.3%) | 8.9 s vs. 8.9 s | PASS / PASS |
| **32K** | 1,797.8 t/s | 1,870.2 t/s (+4.0%) | 17.7 s vs. 18.5 s | 1,787.0 t/s | 1,863.2 t/s (+4.3%) | 17.8 s vs. 18.5 s | PASS / PASS |
| **64K** | 1,603.5 t/s | **1,889.0 t/s (+17.8%)** | 35.0 s vs. 41.2 s | 1,594.5 t/s | **1,889.3 t/s (+18.5%)** | 35.0 s vs. 41.4 s | PASS / PASS |
| **120K** | 1,365.0 t/s | **1,888.2 t/s (+38.3%)** | 64.0 s vs. 88.4 s | 1,356.3 t/s | **1,886.3 t/s (+39.1%)** | 64.1 s vs. 88.9 s | PASS / PASS |
| **240K** | 1,024.6 t/s | **1,848.2 t/s (+80.4%)** | **130.6 s** vs. 235.1 s | 1,015.6 t/s | **1,841.3 t/s (+81.3%)** | **131.1 s** vs. 237.1 s | PASS / PASS |

- **Decode dominance vs. `Basalt-Ampere`:** Every `Ampere Turbo v2` configuration leads `Basalt-Ampere` (`101.1 t/s` short avg) by **+72.4% to +81.1%** — `v2 UD-Q4_K_XL (W4A8)` reaches **183.1 t/s**, `v2 INT4-Q4_K (W4A8)` **182.3 t/s**, `v2 UD-Q4_K_XL (W4A4)` **178.6 t/s**, and `v2 INT4-Q4_K (W4A4)` **174.3 t/s**.
- **Prefill scaling (`W4A4` Dense & `W4A8` `SP64`):** `v2 INT4-Q4_K (W4A4)` hits **2,670.0 t/s** at 16K (**+47.4%** vs. `Basalt-Ampere`'s `1,811.0 t/s`) and **1,213.5 t/s** at 240K. With opt-in `AMPERE_SPARSE_PREFILL=64`, exact-weight `W4A8` holds near-constant **`O(1)` 1,841.3–1,889.3 t/s** from 16K all the way to 240K (**+80.4% / +81.3%** speedup, **104.5–106.0 s** faster TTFT at 240K) with **10/10 NIAH PASS**.
- **Negligible fused LoRA overhead:** Because rank-1 `lora_a`/`lora_b` is fused directly into the `W4A8` kernels, `16K` prefill delta is only **+0.1%** (`INT4-Q4_K`) / **-1.0%** (`UD-Q4_K_XL`). Short-context decode differences stem from task-level DFlash-2 draft acceptance variance (`UD-Q4_K_XL`: **183.1 vs. 183.1 t/s, 0.0%**; `INT4-Q4_K`: **182.3 vs. 171.7 t/s, +6.2%**).
- **Resident `mmproj` (`image_max_tokens=2048`) & stability:** Keeping all components (30B + DFlash-2 + LoRA + Vision) resident in VRAM finishes Vision OCR in **2.02–2.34 s** (`4/4` on all 4 full runs, vs. `3.58 s` on `Basalt-Ampere`) while staying at **22.06–22.21 GiB peak** at 240K (`~1.8–2.0 GiB` free headroom). All **32/32 NIAH** points (`cached_tokens=0`), **16/16 Vision OCR**, and **18/18 strict JSON** checks passed (`236.3–239.5 W avg`, `73–74 °C peak`). `Basalt-Ampere` retains faster cold loading (**7.46 s** vs. `11.80–17.95 s`) and lower peak VRAM (`20.76 GiB` vs. `22.06–22.21 GiB`).

---

## Architecture & Patch Stack

All engine modifications live in `patches/` and apply cleanly on top of pinned `llama.cpp` commit `2fead039fe2fd66454700420662ccb7132ef6f09` (see [`versions.env`](versions.env)):

| Order | Patch | Role |
| --- | --- | --- |
| 1 | `patches/glimmer-turbo.patch` | Upstream `Q4_U` INT4 Tensor Core kernels, DFlash-2 adaptive draft tree, and `smallops` fusion |
| 2 | `patches/glimmer-w8-attn.patch` | Optional `W=8` long-context attention path (`GLIMMER_ATTN_W8=1`) |
| 3 | `patches/q4-us.patch` | `GGML_TYPE_Q4_US` (`UD-Q4_K_XL` / `Q4_K_M`, 134 B/block) + DFlash-2 lattice & norm fusion |
| 4 | `patches/ampere-prefill.patch` | Amperite-ported shared-memory tiled `sm_86` W4A4/W4A8 prefill GEMM (`128 × 64` per 256-thread block, Q+K+V & fused SwiGLU) |
| 5 | `patches/prism-explicit-post.patch` | `explicit-post` Hadamard sign mode support for rotated quantized models |
| 6 | `patches/t2-ternary-sm86.patch` | Optional `GGML_TYPE_T2` (`T2G128_F16S`) lossless ternary repack of `TQ1_0` for `sm_86` |
| 7 | `patches/iq3-u4.patch` | 11-mode `GSQ-RCO-IQ3_XXS` engine v2+ (decode kernels, per-256 in-register INT8 scale folding, LDC-free FP32 reciprocal ALU, `Q80_U4`, `IQ4X_U4` shortlist, `smallops` fusion) plus 1-shot `IQ3_U4 -> Q4_U` (136 B/256) pool scratch unpack and unified 568 TOPS `m16n8k64.s4` prefill GEMM with fused SwiGLU (`AMPERE_IQ3_PREFILL_BITS=4\|8\|0`, default `4`) |
| 8 | `patches/ampere-longctx.patch` | `NoPE + SWA` dynamic Block-KV cache reassembly (`AMPERE_BLOCK_KV=1`) and `O(1)` near-sparse global attention inside `smallops` (`AMPERE_SPARSE_DECODE=160`, `AMPERE_SPARSE_PREFILL=0`) |
| 9 | `patches/ampere-prefill-v2.patch` | 2-stage `cp.async.cg.L2::128B` `ampere_prefill_mul_mat` pipeline, `smallops` prefill activation fusion (`AMPERE_PREFILL_SO_FUSE=1`), spill-free `W=8` exact `-INFINITY` mask-skipping FlashAttention (`GLIMMER_ATTN_W8=1`), and wave-quantization chunking (`AMPERE_ATTN_WAVE_CHUNKS=1`) |
| 10 | `patches/ampere-v2.patch` | Deduplicates extracted `kernels/sm86/` sources, adds `-DAMPERE_KERNELS_DIR` and `-DAMPERE_BRIDGE_DIR` CMake hooks, implements Lazy `mmproj` (`AMPERE_LAZY_MMPROJ`), Glimmer `EOM Guard` (`AMPERE_GLIMMER_EOM_GUARD`), thinking-only loop & codeblock breakers (`AMPERE_THINKING_LOOP_TOKENS=256`, `AMPERE_THINKING_MAX_CODEBLOCKS=8`), fuses Rank-1 LoRA into `W4A8` prefill (`u4`/`smallops`), and switches prefill env lookups to live `getenv()` |

---

## Quick Start

### Requirements
- **GPU:** NVIDIA Ampere `sm_86` with 24 GB VRAM (RTX 3090 / 3090 Ti / RTX A6000)
- **OS & Toolchain:** Windows 10/11 x64 · NVIDIA CUDA Toolkit 13.x · Visual Studio 2022 (Desktop development with C++, CMake & Ninja) · Rust (`cargo` / `rustc`, 2021 edition) · Git · Python 3.10+ *(optional, legacy fallback only)*

### 1. Clone and Patch `llama.cpp`
```powershell
git clone --recursive https://github.com/sonic240612/ampere-turbo.git
cd ampere-turbo

# If you already cloned without --recursive:
# git submodule update --init

cd llama.cpp
git apply ..\patches\glimmer-turbo.patch
git apply ..\patches\glimmer-w8-attn.patch
git apply ..\patches\q4-us.patch
git apply ..\patches\ampere-prefill.patch
git apply ..\patches\prism-explicit-post.patch
git apply ..\patches\t2-ternary-sm86.patch
git apply ..\patches\iq3-u4.patch
git apply ..\patches\ampere-longctx.patch
git apply ..\patches\ampere-prefill-v2.patch
git apply ..\patches\ampere-v2.patch
cd ..
```

### 2. Build `llama-server.exe`, `ampere-bridge.dll`, and `ampere-turbo.exe`
```cmd
build-v2.bat
```
This configures CMake + Ninja for `CMAKE_CUDA_ARCHITECTURES=86` (`-DAMPERE_KERNELS_DIR` and `-DAMPERE_BRIDGE_DIR`), runs the strict `sm_86` register-spill audit (`tools\audit-ptxas.ps1 -Strict`), and compiles `target\release\ampere-turbo.exe`. (Run `build-ninja.bat` alone if you only want to rebuild the C++/CUDA targets.)

### 3. Download Models
Place the GGUF model, DFlash-2 drafter, and optional vision projector (`mmproj`) in `models/` and `mmproj/` (or any directory configured in `ampere_config.json`):

- **Unsloth `UD-Q4_K_XL` preset (`ud`, recommended)** — Hugging Face repo `unsloth/Muse-Glimmer-1.5-30B-GGUF`:
  - `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  - `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` *(optional, for vision)*
- **Meta official `INT4-Q4_K` preset (`int4`)** — Hugging Face repo `meta-models/Muse-Glimmer-1.5-30B-GGUF` (see pinned SHA256 hashes in [`versions.env`](versions.env)):
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
- **ISTA-DASLab `GSQ-RCO-IQ3_XXS` preset (`iq3_xxs`)**:
  - `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`
  - `dflash-Muse-Glimmer-1.5-30B-GSQ-Q4_K.gguf`
  - `mmproj-Muse-Glimmer-1.5-30B-GSQ-Q8_0.gguf` *(optional, for vision/video)*

### 4. Configure & Launch
Copy the example config and adjust file paths if your models live outside `models/`:
```cmd
copy ampere_config.example.json ampere_config.json
run-v2.bat
```
*(Or use `run-v2-lazy.bat` for on-demand model loading from the dashboard.)*
Or run CLI diagnostics, model listing, benchmarks, and server modes directly:
```powershell
.\target\release\ampere-turbo.exe doctor --config ampere_config.json
.\target\release\ampere-turbo.exe models --config ampere_config.json
.\target\release\ampere-turbo.exe bench --config ampere_config.json --model muse-glimmer-1.5-ampere-turbo-ud --prompt-tokens 2048 --gen-tokens 64 --runs 1 --backend inproc
.\target\release\ampere-turbo.exe serve --config ampere_config.json --lazy --backend auto
```
Open `http://127.0.0.1:8080` in your browser, or send an OpenAI-compatible request:
```powershell
$body = '{"model":"muse-glimmer-1.5-ampere-turbo-ud","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

---

## Web Dashboard & Server

`ampere-turbo.exe` embeds the Basalt-style console UI (`serve/web/`) via `rust-embed` and serves OpenAI/Anthropic-compatible endpoints directly in-process via `ampere-bridge.dll` (with subprocess fallback via `--backend proc`):

| Launch Script / Command | Mode |
| --- | --- |
| `run-v2.bat` | Launches `ampere-turbo.exe serve --backend auto` (in-process FFI, auto-loads default model) |
| `run-v2-lazy.bat` | Launches `ampere-turbo.exe serve --lazy --backend auto` (in-process FFI, on-demand model loading) |
| `target\release\ampere-turbo.exe serve --config ampere_config.json --backend auto\|inproc\|proc` | Explicit backend selection (`auto` prefers in-process FFI and falls back to `llama-server.exe`) |
| `--host 127.0.0.1,::1,tailscale` *(or `"host"` in `ampere_config.json`)* | Multi-host binding: listens simultaneously on IPv4/IPv6 loopback (`localhost`, `127.0.0.1`, `[::1]`) and dynamic `tailscale ip -4` without opening `0.0.0.0` / LAN. If Tailscale is offline, logs a warning and continues on loopback |
| `target\release\ampere-turbo.exe doctor --config ampere_config.json` | Verifies NVML/GPU, `ampere-bridge.dll`, `kernels/sm86/`, FFmpeg, and GGUF metadata |
| `target\release\ampere-turbo.exe bench --config ampere_config.json --model <id>` | Built-in prefill/decode benchmark runner |

**Key Dashboard Features:**
- **Real-time Console:** Live Decode & Prefill `tok/s` sparklines, VRAM residency map, Slots / Stats / Hardware / Logs tabs, built-in Chat drawer, and cumulative token/session tracking.
- **Lazy `mmproj` Control:** `GET /api/mmproj/status`, `POST /api/mmproj/load`, and `POST /api/mmproj/unload` alongside automatic loading on the first multimodal request.
- **API Monitor (`/api-monitor`):** Inspect full prompts, `reasoning_content`, outputs, tool calls, TTFT, and KV cache hit rate with zero streaming overhead.
- **Hardware Telemetry:** Native 1 Hz NVML GPU utilization, temperature, power draw, VRAM, SM/memory clocks (`nvidia-smi` fallback), and host CPU/RAM charts.
- **Clean Windows Process Lifecycle:** Binds child processes (under `--backend proc`) to a Windows **Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)** so closing the console window immediately terminates the engine and releases VRAM, with mirrored terminal logs and crash diagnostics in `ampere_dashboard.log`.

---

## Tuning Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `AMPERE_PREFILL_BITS` | `4` | Prefill activation precision: `4` (W4A4, fastest), `8` (W4A8, higher precision), `0` (stock 12-bit). Also cascades to `IQ3_XXS` when `AMPERE_IQ3_PREFILL_BITS` is unset |
| `AMPERE_PREFILL_MIN_N` | `64` | Minimum token batch `ncol` to trigger tiled prefill GEMM (decode `<= 32` stays on `glimmer-turbo`) |
| `AMPERE_LAZY_MMPROJ` | `1` *(config `lazy_mmproj`)* | Defer `mmproj` initialization until the first multimodal request or `POST /api/mmproj/load` |
| `AMPERE_GLIMMER_EOM_GUARD` | `1` *(config `eom_guard`)* | Rewrite premature `<|eot|>` to `<|eom|>` inside `to=self`/`to=commentary` (up to `AMPERE_GLIMMER_EOM_GUARD_MAX=6` times per request) |
| `AMPERE_THINKING_LOOP_TOKENS` | `256` *(config `thinking_loop_tokens`)* | End thinking early when 1 token or a 2–64-token cycle repeats continuously across N tokens inside thinking (`0` = off; answers are never watched) |
| `AMPERE_THINKING_MAX_CODEBLOCKS` | `8` *(config `thinking_max_codeblocks`)* | End thinking early once N fenced markdown code blocks (` ``` `) complete inside thinking (`0` = off; answers are never watched) |
| `LLAMA_ARG_BATCH` / `LLAMA_ARG_UBATCH` | `2048` / `1024` | Logical batch / physical micro-batch sizes |
| `CTX` | `262144` | Context window length (`q8_0` KV cache) |
| `SPEC_TREE_N` / `SPEC_TREE_GROW` | `32` / `0.01,0.25,0.5` | DFlash-2 adaptive speculative draft tree size and growth thresholds |
| `GGML_CUDA_U4_PREFETCH` | `2048` | L2 weight prefetch budget (KiB) during decode |
| `LLAMA_IQ3_FOLD` | `1` | `IQ3_U4` v2 in-register INT8 scale folding (`1` = default v2 fast path, `0` = strict Phase 1 lossless fallback) |
| `LLAMA_IQ3_DEC_P256` | `1` | Per-256 folded decode path for `IQ3_U4` v2 (requires `LLAMA_IQ3_FOLD=1`) |
| `AMPERE_IQ3_PREFILL_BITS` | `4` | `IQ3_XXS` prefill mode: `4` (`W4A4` + SwiGLU, 568 TOPS), `8` (`W4A8` + SwiGLU, 284 TOPS), `0` (legacy `W8A8` `s8`) |
| `AMPERE_IQ3_PREFILL_MIN_N` | `64` | Minimum token batch `ncol` for `IQ3_XXS` tiled `s4` prefill |
| `AMPERE_BLOCK_KV` | `1` | Dynamic `NoPE + SWA` Block-KV cache reassembly (`4,096`-token blocks, `8 GiB` host RAM LRU) |
| `AMPERE_SPARSE_DECODE` | `160` | `O(1)` near-sparse global attention block budget during decode (`0` = dense) |
| `AMPERE_SPARSE_PREFILL` | `0` *(config `sparse_prefill`)* | Opt-in `O(1)` near-sparse global attention block budget during prefill (e.g., `64`). Read live in `ampere-sparse-attn.cu` for 0-ms in-process hot-switching |
| `prefill_variants` *(config JSON)* | `false` | Auto-expands a model into 4 variants (`<id>`, `<id>-w4a4` / `-w4a8`, `<id>-sp64`, `<id>-w4a4-sp64` / `-w4a8-sp64`) sharing the same physical weights with 0-ms in-process hot-switching. Base ID requests (e.g., from Pi Agent) preserve whichever variant is currently loaded |
| `AMPERE_SPARSE_MIN_KV` | `24576` | Minimum KV length before sparse attention activates (100% dense below threshold) |
| `GLIMMER_ATTN_W8` | `1` | `W=8` FlashAttention scheduling for long-context & prefill (`n_rows >= 256`; set `0` to force `W=4`) |
| `AMPERE_PREFILL_SO_FUSE` | `1` | Fuse prefill `RMSNorm -> u4_act` and `attn_combine -> u4_act` inside `smallops` (`0` = disable) |
| `AMPERE_ATTN_WAVE_CHUNKS` | `1` | Wave-quantization chunking (`1–4` chunks, max `96 MiB` scratch) for dense prefill FlashAttention |
| `VIDEO_FPS` | `2.0` | Target video frame sampling rate (`--video-fps`); accepts `video_url`, `input_video`, Anthropic `video`, and loopback local paths |
| `LLAMA_ARG_VIDEO_FFMPEG_DIR` / `VIDEO_FFMPEG_DIR` | *(auto-detect)* | Directory containing both `ffmpeg` and `ffprobe` (automatically searched in `PATH` when unset) |

### Video Input

When `mmproj_file` is configured and both `ffmpeg` and `ffprobe` are available, `ampere-turbo` enables native Muse Glimmer 1.5 video input (`MTMD_VIDEO=ON`, temporal patch `2`). The proxy accepts OpenAI `video_url`, `input_video`, Anthropic `video` (`base64` / `url`), and local file paths from loopback clients (automatically converted to `data:` URIs and sanitized in `/api-monitor`):

```json
{
  "model": "muse-glimmer-1.5-ampere-turbo-ud",
  "messages": [{
    "role": "user",
    "content": [
      { "type": "video_url", "video_url": { "url": "data:video/mp4;base64,..." } },
      { "type": "text", "text": "Describe what happens in this video." }
    ]
  }]
}
```

---

## Long-Context Optimizations (`patches/ampere-longctx.patch`)

Two long-context optimizations inspired by `DS_SM86` are integrated for `NoPE + SWA` hybrid models with `Q8_0` KV cache (`DKQ=128, DV=128, GQA 16:1`):

1. **Dynamic Block-KV Cache Reassembly (`AMPERE_BLOCK_KV`, default `1`):**
   - Stores position-independent Global NoPE KV blocks (`4,096` tokens, `27.62 MiB/block`, `8 GiB` host RAM LRU ceiling, `0 B` used until prompts of `>= 4,096` tokens complete).
   - Reuses matching blocks even on prefix misses (reordered documents, edited system prompts) via a 64-token rolling anchor index + exact token verification, keeping the final `>= max(n_swa, 2048)` tokens on the normal prefill path for SWA and DFlash-2 state.
   - Measured on `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`-c 98304`, DFlash-2 enabled):
     - Cold `A+B+C` (57,868 tok): `28.98 s -> 28.93 s` (`extract=79.0 ms`, `0.27%` overhead), `3/3` recall, exact match.
     - Reordered `C+A+B` (LCP=0): `29.04 s -> 5.32 s` (**`5.46x`**, `9.48x` when block-aligned), `3/3` recall, exact match.
     - Edited system prompt + `B+C` (LCP=0): `17.51 s -> 3.52 s` (**`4.98x`**, `5.97x` when block-aligned), `2/2` recall, exact match.
2. **`O(1)` Near-Sparse Global Attention (`AMPERE_SPARSE_DECODE`, default `160`; `AMPERE_SPARSE_PREFILL`, default `0`, opt-in `64`):**
   - Hooked directly inside `smallops.cu` / `smallops-fattn.cuh` so `m16n8k32.s8` / `m16n8k16.f16` Tensor Cores, `cp.async`, Hadamard V rotation, sigmoid gate, and `Q4_U`/`IQ3_U4` `out_proj` fusion remain intact.
   - Automatically skips SWA layers and contexts below `AMPERE_SPARSE_MIN_KV` (default `24576`), ensuring 100% identical dense behavior below 24K.
   - Uses CUDA-Graph-safe incremental `k_mean`/`k_rad` block bounds (64-token blocks), sinks `[0..4)`, tail 32 blocks, two-pass global histogram + `±1` neighbor expansion, and per-head round-robin selection.
   - `AMPERE_SPARSE_PREFILL` defaults to `0` conservatively (matching `QALT` / `DS_SM86` multi-needle caution on dense cross-reference workloads); set `AMPERE_SPARSE_PREFILL=64` for near-flat `O(1)` prefill throughput.

| Model | Context | Dense (`d0_p0`) PP / Dec | Sparse Dec (`d160_p0`) PP / Dec | Sparse Both (`d160_p64`) PP / Dec | NIAH / SP3 (64K, 120K) |
|---|---|---|---|---|---|
| `GSQ-RCO-IQ3_XXS` | 64K | 1,099.1 / 79.2 | 1,134.5 / 82.1 | **1,295.2 / 98.0** (+17.8% / +23.7%) | 4/4 / 3/3, 3/3 |
| `GSQ-RCO-IQ3_XXS` | 120K | 976.4 / 72.0 | 1,003.0 / 92.2 (+28.1%) | **1,298.7 / 106.5** (+33.0% / +47.9%) | 4/4 / 3/3, 3/3 |
| `GSQ-RCO-IQ3_XXS` | 224K | 796.5 / 57.4 | 835.1 / **94.1** (+63.9%) | **1,290.7** / 86.6 (+62.0% / +50.9%) | 4/4 / 3/3, 3/3 |
| `INT4-Q4_K` | 64K | 2,054.9 / 128.4 | 2,063.8 / 130.0 | **2,502.4 / 131.8** (+21.8% / +2.6%) | 3/3 / 3/3, 3/3 |
| `INT4-Q4_K` | 120K | 1,664.8 / 98.6 | 1,668.8 / 111.2 (+12.8%) | **2,521.4 / 130.7** (+51.5% / +32.6%) | 3/3 / 3/3, 3/3 |

---

## `GSQ-RCO-IQ3_XXS` 568 TOPS Prefill & Fused SwiGLU (`AMPERE_IQ3_PREFILL_BITS`)

<p align="center">
  <img src="assets/bench-iq3-longctx.png" alt="GSQ-RCO-IQ3_XXS 568 TOPS Prefill and Long-Context Acceleration" width="900">
</p>

Prefill (`ncol >= AMPERE_IQ3_PREFILL_MIN_N`, default `64`, including rank-1 LoRA single-matrix projections in v2) unpacks each compressed weight matrix (modes 0–9) **once** into temporary `ctx.pool()` scratch in `Q4_U` A-fragment format (`136 B` per 256 weights, `0 MiB` permanent weight VRAM) and executes a unified `mma.sync.aligned.m16n8k64.s4` GEMM (`iq3u4_q4u_prefill_kernel<P, swiglu, lora>`, `STACK:0 LOCAL:0`) with fused `gate + up + SiLU` sharing `sh[8]`. Decode kernels and `MODE 10` (`Q8_0` `attn_k`/`attn_v`) stay on their exact lossless paths.

- `AMPERE_IQ3_PREFILL_BITS=4` (default): `W4A4` (`P=1`, 568 TOPS peak, fastest prefill)
- `AMPERE_IQ3_PREFILL_BITS=8`: `W4A8` (`P=2`, 284 TOPS peak, tighter activation fidelity)
- `AMPERE_IQ3_PREFILL_BITS=0`: legacy `W8A8` `m16n8k32.s8` prefill (unfused SwiGLU)

Measured on RTX 3090 (245 W, `ctx=245,760`, DFlash-2, `-ctk q8_0 -ctv q8_0`, `AMPERE_SPARSE_DECODE=160`):

| Mode | 2K PP | 16K PP | 64K PP | 120K PP | 224K PP (TTFT) | 128-tok PPL (vs stock `5.87729`) | Top-1 | NIAH | SP3 (64K, 120K) | Vision OCR | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BITS=0` (v2 `W8A8`) | 1,262.5 | 1,199.1 | 1,074.8 | 950.1 | 779.8 (294.23 s) | 5.89009 (+0.01280) | 96.9% | 5/5 | 3/3, 3/3 | 4/4 (2.93 s) | 18,038 MiB |
| `BITS=8` (`W4A8` + SwiGLU) | 1,680.0 | 1,681.5 | 1,456.5 | 1,248.2 | 950.5 (241.40 s) | 5.93660 (+0.05931) | 93.0% | 5/5 | 3/3, 3/3 | 4/4 (2.72 s) | 18,201 MiB |
| **`BITS=4` (`W4A4` + SwiGLU)** | **2,161.8** | **2,136.0** | **1,684.4** | **1,384.4** | **1,081.0** (212.26 s) | 6.11092 (+0.23363) | 85.2% | **5/5** | **3/3, 3/3** | **4/4 (2.48 s)** | 18,238 MiB |
| `BITS=8` + `SP64` | — | — | 1,678.6 | 1,683.8 | 1,666.7 (137.66 s) | — | — | 3/3 | 3/3, 3/3 | — | 18,202 MiB |
| **`BITS=4` + `SP64`** | — | — | **2,197.7** | **2,208.5** | **2,176.3** (105.43 s) | — | — | **3/3** | **3/3, 3/3** | — | 18,183 MiB |

`INT4-Q4_K` non-regression spot check: `16K PP = 2,315.2 t/s`, `Dec = 215.7 t/s`, `NIAH = True`.

---

## Repository Structure

```text
ampere-turbo/
├── llama.cpp/                   # Git submodule pinned to ggml-org/llama.cpp @ 2fead039f
├── .gitmodules                  # Submodule definition (ignore = dirty for local patches)
├── Cargo.toml                   # Rust workspace manifest (5 crates)
├── crates/
│   ├── ampere-core/             # Config, GGUF header parser, logs, monitor, totals, media
│   ├── ampere-ffi/              # C ABI loader + bridge/ampere_bridge.{h,cpp} (ampere-bridge.dll)
│   ├── ampere-engine/           # EngineBackend trait, InProcessBackend, LlamaServerBackend, NVML
│   ├── ampere-server/           # axum 0.7 router, embedded web UI, SSE, /api/mmproj/*
│   └── ampere-cli/              # Single binary ampere-turbo.exe (serve, doctor, models, bench)
├── kernels/sm86/                # Extracted standalone Ampere CUDA kernels (iq3u4, sparse-attn, t2)
├── tools/
│   └── audit-ptxas.ps1          # Strict cuobjdump register-spill audit gate (0 B spill)
├── assets/
│   ├── bench-overview.png       # v2 vs Basalt-Ampere benchmark overview chart (245 W)
│   ├── bench-rankings.png       # Ranked decode & prefill bar charts (245 W)
│   ├── bench-lora-sparse.png    # LoRA ON vs OFF & AMPERE_SPARSE_PREFILL=64 chart (245 W)
│   └── bench-iq3-longctx.png    # IQ3_XXS 568 TOPS prefill, sparse attn & Block-KV chart
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core decode + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # Optional W=8 long-context attention
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) support
│   ├── ampere-prefill.patch     # Amperite-ported sm_86 W4A4/W4A8 tiled prefill GEMM
│   ├── prism-explicit-post.patch # explicit-post Hadamard sign mode
│   ├── t2-ternary-sm86.patch    # Optional GGML_TYPE_T2 ternary repack for sm_86
│   ├── iq3-u4.patch             # IQ3_U4 v2 + 568 TOPS prefill & fused SwiGLU for GSQ-RCO-IQ3_XXS
│   ├── ampere-longctx.patch     # NoPE+SWA Block-KV reassembly & Q8_0 sparse attention
│   ├── ampere-prefill-v2.patch  # 2-stage cp.async, smallops prefill fusion & exact W=8 FA
│   └── ampere-v2.patch          # sm86 kernel dedup, CMake hooks, lazy mmproj, EOM Guard, LoRA W4A8
├── serve/
│   ├── web/                     # Embedded Basalt-style console UI, i18n, marked.js, Geist fonts
│   └── server.py                # Legacy Python dashboard & proxy fallback
├── ampere_config.example.json   # Portable dashboard configuration template (ud, int4, iq3_xxs)
├── versions.env                 # Pinned llama.cpp commit & model metadata
├── build-v2.bat                 # Full v2 build (C++/CUDA + strict spill audit + Rust release)
├── build-ninja.bat              # Windows CUDA sm_86 Ninja build script (llama-server + bridge)
├── run-v2.bat                   # Default v2 launcher (ampere-turbo.exe --backend auto)
├── run-v2-lazy.bat              # v2 lazy-load launcher (ampere-turbo.exe --lazy --backend auto)
├── AGENTS.md                    # Engineering handoff & architecture notes
├── SUMMARY.md                   # Cumulative milestone & verification log
├── LICENSE                      # MIT License
├── LICENSE.llama.cpp            # Upstream llama.cpp MIT License
├── THIRD_PARTY_LICENSES.md      # Complete third-party attributions & licenses
├── README.md                    # English documentation
└── README_ko.md                 # Korean documentation
```

---

## Credits & License

`ampere-turbo` is released under the **MIT License** (see [`LICENSE`](LICENSE)).

This project stands on the shoulders of outstanding open-source work:
- **[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT) — Core inference runtime and CUDA backend ([`LICENSE.llama.cpp`](LICENSE.llama.cpp)).
- **[NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo)** (MIT) — `Q4_U` INT4 Tensor Core decode kernels, DFlash-2 tree, and `smallops` fusion.
- **[Artiik373/amperite](https://github.com/Artiik373/amperite)** (MIT) — `sm_86` shared-memory tiled INT4 prefill GEMM design ported into `patches/ampere-prefill.patch`.
- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (MIT) — Web console UI design, frontend assets, and dashboard architecture.
- **[marked](https://github.com/markedjs/marked)** (MIT) & **[Geist Font](https://github.com/vercel/geist-font)** (SIL OFL 1.1) — Bundled web UI Markdown renderer and fonts.

See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for full copyright notices and license details.
