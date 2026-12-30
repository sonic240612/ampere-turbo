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

## Ampere Turbo v2 (Branch: `v2`)

Ampere Turbo v2 replaces the Python proxy (`serve/server.py`) with a single Rust binary (`ampere-turbo.exe`) linked in-process to `llama.cpp` via `ampere-bridge.dll` (zero HTTP proxy hop):

- **Modular `sm_86` kernels (`kernels/sm86/`):** Standalone `iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, and `t2.{cu,cuh}` compiled via `-DAMPERE_KERNELS_DIR`, audited by `tools/audit-ptxas.ps1 -Strict` (**379/379 kernels, 0 B STACK/LOCAL spill**).
- **In-process FFI (`crates/ampere-ffi` + `ampere-bridge.dll`):** Preserves DFlash-2 32-node adaptive tree, Jinja chat templates, tool calls, grammar, LoRA, and `mtmd` image/video while keeping `--backend proc` subprocess fallback available (`--backend auto|inproc|proc`).
- **Lazy `mmproj` vision loading:** Defers `mmproj` until the first multimodal request (or `POST /api/mmproj/load`), saving **~3.9 GiB VRAM** on text-only runs and reclaiming **~3.5 GiB** on `POST /api/mmproj/unload`.
- **Glimmer `EOM Guard`:** Guards `to=self` / `to=commentary` messages against premature `<|eot|>` termination (rewriting to `<|eom|>` up to 6 times per request).
- **First-class profiles & CLI:** `build-v2.bat` (build + strict spill audit + Rust release), `run-v2-lazy.bat`, `ampere-turbo doctor`, `ampere-turbo models`, and `ampere-turbo bench`.

---

> **Note:** Built and tuned specifically for single-GPU 24 GB NVIDIA Ampere (`sm_86`, RTX 3090 / 3090 Ti / A6000) running **Muse-Glimmer-1.5-30B** (both Unsloth `UD-Q4_K_XL` and Meta official `INT4-Q4_K`) with 256K `q8_0` KV cache, DFlash-2 speculative decoding, and multimodal image & video support (FFmpeg required for video).

## Why Ampere Turbo?

- **Fastest of both worlds (Hybrid Decode + Prefill):** Keeps `glimmer-turbo`'s low-latency decode path (`ncol <= 32`) untouched—`Q4_U` / `Q4_US` INT4 Tensor Core kernels (`mma.sync.aligned.m16n8k64`), L2 weight prefetch, DFlash-2 32-node adaptive draft tree, and `smallops` fusion—while routing prompt prefill (`ncol >= 64`) through an `Amperite`-ported shared-memory tiled W4A4/W4A8 GEMM (`ampere_prefill_mul_mat`).
- **Dramatic long-context prefill speedup:** Up to **2,917.4 t/s 16K prefill** (`5.75 s` TTFT) and **1,308.9 t/s 240K prefill** (`184.2 s` TTFT) on `INT4-Q4_K (W4A4)` — and **2,062.4–2,063.8 t/s** on **exact dense `W4A8`** (`AMPERE_SPARSE_PREFILL=0`) via 2-stage `cp.async`, `smallops` prefill activation fusion, and `W=8` exact mask-skipping FlashAttention — while preserving **5/5 NIAH** accuracy and **4/4 Vision OCR** (as fast as **1.99 s**).
- **Built-in Basalt-style Web Dashboard & Proxy (`serve/`):** Pure Python standard-library server (no `pip install` required) with model switching, live Decode/Prefill sparklines, VRAM/GPU/CPU telemetry, OpenAI-compatible API proxy, full request/reasoning/tool-call inspector (`/api-monitor`), and built-in chat drawer.
- **Clean patch-over-upstream architecture:** Ships as auditable layered patches applied cleanly over pinned `llama.cpp` commit `4d2408ea`.

---

## Benchmarks

Single **RTX 3090 (24 GB)** at **245 W** power limit, Windows 11 x64, CUDA 13.2, 256K context (`q8_0` KV cache), `Muse-Glimmer-1.5-30B` + DFlash-2 32-node adaptive tree + Vision `mmproj`, **latest `llama.cpp @ 4d2408ea`** (no LoRA):

<p align="center">
  <img src="assets/bench-overview.png" alt="Ampere Turbo Benchmark Overview" width="900">
</p>
<p align="center">
  <img src="assets/bench-rankings.png" alt="Ampere Turbo Workload and Prefill Speed Rankings" width="900">
</p>

### 3-Model Quantization Speed Matrix (`ampere-turbo @ 4d2408ea`, 9-patch engine, 245 W)

| Model Quant / Mode | Short Avg | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | 240K TTFT | Vision OCR | Peak VRAM / Load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | 176.2 t/s | **2,917.4** / 258.1 | **2,667.3** / **319.3** | **2,301.4** / 247.8 | **1,866.7** / 277.6 | **1,308.9** / 227.7 | **184.2 s** | 4/4 (2.01 s) | 22,895 MiB / 19.87 s |
| **`INT4-Q4_K` (W4A8)** | 180.9 t/s | 2,063.8 / 231.2 | 1,939.7 / 251.5 | 1,735.0 / 250.5 | 1,476.8 / 267.7 | 1,103.1 / 223.2 | 218.4 s | 4/4 (2.31 s) | 22,918 MiB / **13.30 s** |
| **`UD-Q4_K_XL` (W4A4)** | 177.2 t/s | 2,891.5 / 256.9 | 2,634.2 / 278.9 | 2,285.7 / 271.2 | 1,858.1 / **312.0** | 1,304.3 / 252.8 | 185.0 s | **4/4 (1.99 s)** | 23,018 MiB / 18.92 s |
| **`UD-Q4_K_XL` (W4A8)** | **181.5 t/s** | 2,062.4 / **265.8** | 1,937.5 / 264.9 | 1,735.0 / **286.2** | 1,478.3 / 274.5 | 1,105.7 / **275.6** | 217.9 s | 4/4 (2.27 s) | 23,038 MiB / 16.96 s |
| **`GSQ-RCO-IQ3_XXS` (W4A8)** | 117.0 t/s | 1,747.4 / 233.3 | 1,660.0 / 189.9 | 1,513.4 / 188.7 | 1,314.1 / 223.5 | 1,009.6 / 195.9 | 238.7 s | 4/4 (2.52 s) | **22,082 MiB** / 18.99 s |

### Short-Context 5-Workload Breakdown (`tok/s`, `temp=0.0`, `seed=42`)

| Model Quant / Mode | Korean Chat | Python Code | Struct JSON | English Prose | Korean Think | Short Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | 93.4 | 174.5 | 287.0 | 159.5 | 166.7 | 176.2 |
| **`INT4-Q4_K` (W4A8)** | 95.2 | 186.4 | 286.1 | 157.7 | 179.3 | 180.9 |
| **`UD-Q4_K_XL` (W4A4)** | **98.9** | **188.4** | 283.3 | 155.7 | 159.8 | 177.2 |
| **`UD-Q4_K_XL` (W4A8)** | 92.1 | 178.8 | **293.6** | **161.9** | **181.1** | **181.5** |
| **`GSQ-RCO-IQ3_XXS` (W4A8)** | 66.3 | 126.3 | 193.4 | 89.9 | 109.0 | 117.0 |

- **Fastest prefill (`W4A4`):** `INT4-Q4_K (W4A4)` leads every depth from 16K (**2,917.4 t/s**, `5.75 s` TTFT) to 240K (**1,308.9 t/s**, **184.2 s** TTFT) — **+41.4%** faster at 16K and **+18.7%** faster at 240K than `INT4-Q4_K (W4A8)`. `UD-Q4_K_XL (W4A4)` nearly ties it at **2,891.5 t/s** (16K, **+13.5%** vs. 8-patch build) and **1,304.3 t/s** (240K, **+26.4%** / **-48.4 s** TTFT vs. 8-patch build), and hits **1.99 s** Vision OCR.
- **Exact dense `W4A8` passes 2,000+ t/s:** With `patches/ampere-prefill-v2.patch` (2-stage `cp.async`, `smallops` prefill activation fusion, `W=8` exact `-INFINITY` mask-skipping FlashAttention, and wave-quantization chunking; `AMPERE_SPARSE_PREFILL=0`), both `INT4-Q4_K (W4A8)` and `UD-Q4_K_XL (W4A8)` break 2,000 t/s at 16K (**2,063.8** / **2,062.4 t/s**, **+7.0% / +8.2%**) and exceed **1,100 t/s** at 240K (**1,103.1 / 1,105.7 t/s**, **+9.3% / +7.3%**), while topping short-context decode (**180.9 / 181.5 t/s**).
- **`GSQ-RCO-IQ3_XXS (W4A8)`:** Reaches **1,747.4 t/s** at 16K (**+41.1%** vs. v2 `W8A8` `1,238.3 t/s`), breaks **1,009.6 t/s** at 240K (**+30.6%**, cutting 240K TTFT by **72.8 s** from `311.5 s` to `238.7 s`, ~92% of `INT4-Q4_K W4A8`), **117.0 t/s** short avg (**+31.2%** vs. stock `89.2 t/s`), and **4/4 Vision OCR in 2.52 s**, while using only **11.76 GB** on disk and the lowest peak VRAM (**22,082 MiB**).
- **Accuracy, determinism & thermal stability:** All 5 configurations passed **5/5 Cold-Prefix NIAH (25/25 total)**, **4/4 Vision OCR (20/20 total)**, and **3/3 strict JSON (15/15 total)** at **235.9–239.4 W avg** and **75 °C peak**. On a 128-token KV-cached teacher-forced audit (`UD-Q4_K_XL`, `ctx=8192`, `n=121` shared targets), the 9-patch `W4A8` engine is **100.00% deterministic** (`on_r1` vs. `on_r2`: `ΔPPL = +0.00000`, `128/128` top-1, `max|Δlp| = 0.000000`) and matches `off_b8` (`ΔPPL = -0.00372`, `128/128` top-1) and 12-bit `off_b0` (`ΔPPL = +0.00460`, `126/128` top-1). For `IQ3_XXS W4A8`, `ΔPPL = +0.05931` (`93.0%` top-1) vs. stock `5.87729`.

---

## Architecture & Patch Stack

All engine modifications live in `patches/` and apply cleanly on top of pinned `llama.cpp` commit `4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009` (see [`versions.env`](versions.env)):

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

---

## Quick Start

### Requirements
- **GPU:** NVIDIA Ampere `sm_86` with 24 GB VRAM (RTX 3090 / 3090 Ti / RTX A6000)
- **OS & Toolchain:** Windows 10/11 x64 · NVIDIA CUDA Toolkit 13.x · Visual Studio 2022 (Desktop development with C++, CMake & Ninja) · Git · Python 3.10+ (standard library only, no third-party packages needed for the dashboard)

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
cd ..
```

### 2. Build `llama-server.exe`
```cmd
build-ninja.bat
```
This configures CMake + Ninja for `CMAKE_CUDA_ARCHITECTURES=86` with MSVC `/Z7` embedded debug info and outputs `llama.cpp\build-z7\bin\llama-server.exe`.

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
run-dashboard.bat
```
Open `http://127.0.0.1:8080` in your browser, or send an OpenAI-compatible request:
```powershell
$body = '{"model":"muse-glimmer-1.5-ampere-turbo-ud","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

---

## Web Dashboard & Proxy

`serve/server.py` wraps `llama-server.exe` with a zero-dependency HTTP/SSE proxy and console UI inspired by Basalt:

| Launch Script / Command | Mode |
| --- | --- |
| `run-dashboard.bat` | Starts dashboard (`127.0.0.1:8080`), auto-loads `default_model`, opens browser |
| `run-dashboard-lazy.bat` | Starts dashboard only; load/switch models on demand from the top bar |
| `run.bat` | Direct headless `llama-server.exe` launch without the Python dashboard |
| `python serve\server.py --attach http://127.0.0.1:8081` | Attach dashboard UI to an already running `llama-server` |

**Key Dashboard Features:**
- **Real-time Console:** Live Decode & Prefill `tok/s` sparklines, VRAM residency map, Slots / Stats / Hardware / Logs tabs, built-in Chat drawer, and cumulative token/session tracking.
- **API Monitor (`/api-monitor`):** Inspect full prompts, `reasoning_content`, outputs, tool calls, TTFT, and KV cache hit rate with zero streaming overhead.
- **Hardware Telemetry:** 1 Hz GPU utilization, temperature, power draw, VRAM, SM/memory clocks (`nvidia-smi`), and host CPU/RAM charts.
- **Clean Windows Process Lifecycle:** Binds `llama-server.exe` to a Windows **Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)** so closing the console window immediately terminates the engine and releases VRAM, with mirrored terminal logs and crash diagnostics in `ampere_dashboard.log`.

---

## Tuning Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `AMPERE_PREFILL_BITS` | `4` | Prefill activation precision: `4` (W4A4, fastest), `8` (W4A8, higher precision), `0` (stock 12-bit) |
| `AMPERE_PREFILL_MIN_N` | `64` | Minimum token batch `ncol` to trigger tiled prefill GEMM (decode `<= 32` stays on `glimmer-turbo`) |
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
| `AMPERE_SPARSE_PREFILL` | `0` | Opt-in `O(1)` near-sparse global attention block budget during prefill (e.g., `64`) |
| `AMPERE_SPARSE_MIN_KV` | `24576` | Minimum KV length before sparse attention activates (100% dense below threshold) |
| `GLIMMER_ATTN_W8` | `1` | `W=8` FlashAttention scheduling for long-context & prefill (`n_rows >= 256`; set `0` to force `W=4`) |
| `AMPERE_PREFILL_SO_FUSE` | `1` | Fuse prefill `RMSNorm -> u4_act` and `attn_combine -> u4_act` inside `smallops` (`0` = disable) |
| `AMPERE_ATTN_WAVE_CHUNKS` | `1` | Wave-quantization chunking (`1–4` chunks, max `96 MiB` scratch) for dense prefill FlashAttention |
| `MODELS` / `MMPROJ_DIR` | `./models` / `./mmproj` | Override model and vision projector directories for `run.bat` |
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

Prefill (`ncol >= AMPERE_IQ3_PREFILL_MIN_N`, default `64`, non-LoRA) unpacks each compressed weight matrix (modes 0–9) **once** into temporary `ctx.pool()` scratch in `Q4_U` A-fragment format (`136 B` per 256 weights, `0 MiB` permanent weight VRAM) and executes a unified `mma.sync.aligned.m16n8k64.s4` GEMM (`iq3u4_q4u_prefill_kernel<P, swiglu>`, 4 kernel instantiations total, `STACK:0 LOCAL:0` across all 18 kernels) with fused `gate + up + SiLU` sharing `sh[8]`. Decode kernels and `MODE 10` (`Q8_0` `attn_k`/`attn_v`) stay on their exact lossless paths.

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
├── llama.cpp/                   # Git submodule pinned to ggml-org/llama.cpp @ 4d2408ea
├── .gitmodules                  # Submodule definition (ignore = dirty for local patches)
├── assets/
│   ├── bench-overview.png       # 5-configuration benchmark overview chart (245 W)
│   ├── bench-rankings.png       # Ranked decode & prefill bar charts (245 W)
│   └── bench-iq3-longctx.png    # IQ3_XXS 568 TOPS prefill, sparse attn & Block-KV chart
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core decode + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # Optional W=8 long-context attention
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) support
│   ├── ampere-prefill.patch     # Amperite-ported sm_86 W4A4/W4A8 tiled prefill GEMM
│   ├── prism-explicit-post.patch # explicit-post Hadamard sign mode
│   ├── t2-ternary-sm86.patch    # Optional GGML_TYPE_T2 ternary repack for sm_86
│   ├── iq3-u4.patch             # IQ3_U4 v2 + 568 TOPS prefill & fused SwiGLU for GSQ-RCO-IQ3_XXS
│   └── ampere-longctx.patch     # NoPE+SWA Block-KV reassembly & Q8_0 sparse attention
│   └── ampere-prefill-v2.patch  # 2-stage cp.async, smallops prefill fusion & exact W=8 FA
├── serve/
│   ├── server.py                # Zero-dependency dashboard & OpenAI proxy server
│   └── web/                     # Basalt-inspired console UI, i18n, marked.js, Geist fonts
├── ampere_config.example.json   # Portable dashboard configuration template
├── versions.env                 # Pinned llama.cpp commit & model metadata
├── build-ninja.bat              # Windows CUDA sm_86 Ninja build script
├── run.bat                      # Direct llama-server launcher
├── run-dashboard.bat            # Dashboard + auto-load launcher
├── run-dashboard-lazy.bat       # Dashboard lazy-load launcher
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
