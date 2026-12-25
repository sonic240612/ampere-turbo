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

> **Note:** Built and tuned specifically for single-GPU 24 GB NVIDIA Ampere (`sm_86`, RTX 3090 / 3090 Ti / A6000) running **Muse-Glimmer-1.5-30B** (both Unsloth `UD-Q4_K_XL` and Meta official `INT4-Q4_K`) with 256K `q8_0` KV cache, DFlash-2 speculative decoding, and multimodal image & video support (FFmpeg required for video).

## Why Ampere Turbo?

- **Fastest of both worlds (Hybrid Decode + Prefill):** Keeps `glimmer-turbo`'s low-latency decode path (`ncol <= 32`) untouched—`Q4_U` / `Q4_US` INT4 Tensor Core kernels (`mma.sync.aligned.m16n8k64`), L2 weight prefetch, DFlash-2 32-node adaptive draft tree, and `smallops` fusion—while routing prompt prefill (`ncol >= 64`) through an `Amperite`-ported shared-memory tiled W4A4/W4A8 GEMM (`ampere_prefill_mul_mat`).
- **Dramatic long-context prefill speedup:** Up to **1.79× faster 16K prefill** (`2,623.8 t/s`) and **+38.1% faster 240K prefill** (`1,203.9 t/s`, cutting 240K TTFT by **76 seconds**) vs. stock `Q4_US` decode-only builds—while preserving **5/5 NIAH** accuracy and **4/4 Vision OCR**.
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

### 3-Model Quantization Speed Matrix (`ampere-turbo @ 4d2408ea`, 245 W)

| Model Quant / Mode | Short Avg | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | 240K TTFT | Vision OCR | Peak VRAM / Load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | 178.6 t/s | **2,597.6** / **274.1** | **2,411.2** / **276.7** | **2,089.2** / 264.5 | **1,699.7** / 245.2 | **1,190.0** / 210.6 | **202.5 s** | **4/4 (2.06 s)** | 22,815 MiB / 14.81 s |
| **`INT4-Q4_K` (W4A8)** | **179.4 t/s** | 1,928.4 / 258.0 | 1,813.3 / 250.2 | 1,594.0 / **286.4** | 1,337.3 / **269.6** | 1,008.8 / 179.7 | 238.7 s | 4/4 (2.37 s) | 22,811 MiB / 13.39 s |
| **`UD-Q4_K_XL` (W4A4)** | 165.4 t/s | 2,547.9 / 269.5 | 2,325.6 / 260.7 | 2,037.3 / 227.3 | 1,649.0 / 266.5 | 1,032.2 / 185.0 | 233.4 s | 4/4 (2.15 s) | 22,977 MiB / 28.82 s |
| **`UD-Q4_K_XL` (W4A8)** | 177.0 t/s | 1,905.8 / 255.4 | 1,788.0 / 236.0 | 1,612.2 / 283.7 | 1,376.4 / 230.1 | 1,030.3 / **216.1** | 233.8 s | 4/4 (2.63 s) | 22,959 MiB / **13.29 s** |
| **`GSQ-RCO-IQ3_XXS` (IQ3_U4 v2)** | 116.2 t/s | 1,238.3 / 233.3 | 1,173.5 / 209.5 | 1,079.6 / 204.9 | 982.5 / 164.9 | 773.3 / 164.3 | 311.5 s | 4/4 (2.81 s) | **21,921 MiB** / 18.49 s |

### Short-Context 5-Workload Breakdown (`tok/s`, `temp=0.0`, `seed=42`)

| Model Quant / Mode | Korean Chat | Python Code | Struct JSON | English Prose | Korean Think | Short Avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`INT4-Q4_K` (W4A4)** | **95.7** | **191.1** | 286.4 | 156.6 | 163.2 | 178.6 |
| **`INT4-Q4_K` (W4A8)** | 91.5 | 184.2 | **289.1** | 156.9 | 175.2 | **179.4** |
| **`UD-Q4_K_XL` (W4A4)** | 94.5 | 168.6 | 278.7 | 122.0 | 163.4 | 165.4 |
| **`UD-Q4_K_XL` (W4A8)** | 92.9 | 175.0 | 281.0 | **159.5** | **176.5** | 177.0 |
| **`GSQ-RCO-IQ3_XXS` (IQ3_U4 v2)** | 65.6 | 125.5 | 186.7 | 83.2 | 120.1 | 116.2 |

- **Fastest prefill (`W4A4`):** `INT4-Q4_K (W4A4)` leads every depth from 16K (**2,597.6 t/s**) to 240K (**1,190.0 t/s**, **202.5 s** TTFT) — **+34.7%** faster at 16K and **+18.0%** faster at 240K than `INT4-Q4_K (W4A8)`.
- **Best precision/speed balance (`W4A8`):** `W4A8` delivers ~329× lower activation quantization variance than `W4A4` (256-value blocks, `qmax=127`) while maintaining **1,905.8–1,928.4 t/s** at 16K, **1,008.8–1,030.3 t/s** at 240K, and **177.0–179.4 t/s** short-context decode.
- **`INT4-Q4_K` / `UD-Q4_K_XL` vs. `GSQ-RCO-IQ3_XXS`:** Both 4-bit Tensor Core models (`Q4_U` / `Q4_US`) run ~**1.5× faster** on decode and **1.3–2.1× faster** on prefill than `GSQ-RCO-IQ3_XXS` (`IQ3_U4 v2`). The v2 `GSQ-RCO-IQ3_XXS` kernel overhaul (in-register INT8 scale folding, LDC-free FP32 reciprocal ALU, `Q80_U4` repacking, single-grid heterogeneous dispatch, `NT=2, NW=3` preload, `NT=1, NW=3` for `IQ3X_U4`, and interleaved shared-activation SwiGLU) lifts `IQ3_XXS` to **116.2 t/s** short avg (**+16.4%** vs. v1 / **+30.3%** vs. stock), **1,238.3 t/s** 16K prefill (**+11.6%** vs. v1 / **+18.4%** vs. stock), **233.3 t/s** 16K decode (**+33.2%** vs. v1), **164.3 t/s** 240K decode (**+14.9%** vs. v1 / **+43.9%** vs. stock), and **4/4 Vision OCR in 2.81 s** (**-0.37 s** vs. v1), with peak VRAM **21,921 MiB** (**-840 MiB** vs. stock; model delta +24 MiB vs. v1).
- **Accuracy & thermal stability:** All 5 configurations passed **5/5 Cold-Prefix NIAH** (**25/25 total**) and **4/4 Vision OCR**, running at **234–240 W avg** and **74 °C peak**. On a 128-token KV-cached teacher-forced audit (118/128 shared target tokens), `IQ3_U4 v2` (`LLAMA_IQ3_FOLD=1`) measured `ΔPPL = +0.02409` (`+0.377%`) and **96.88%** top-1 agreement (`124/128`) vs. stock (`LLAMA_IQ3_U4=0`).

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
| 7 | `patches/iq3-u4.patch` | 11-mode `GSQ-RCO-IQ3_XXS` engine v2 (`IQ3_U4` + `Q80_U4` guarded to IQ models, single-grid hetero dispatch, `SwiGLU -> iq8` fusion, per-256 in-register INT8 scale folding, LDC-free FP32 reciprocal ALU & `__ldg` LUTs, `NT=2, NW=3` preload, `NT=1, NW=3` `IQ3X_U4`, interleaved shared-activation SwiGLU, `IQ4X_U4` DFlash-2 shortlist, and `smallops` fusion) |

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
| `GLIMMER_ATTN_W8` | `0` | Set `1` to enable optional `W=8` long-context FlashAttention scheduling |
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

## Repository Structure

```text
ampere-turbo/
├── llama.cpp/                   # Git submodule pinned to ggml-org/llama.cpp @ 4d2408ea
├── .gitmodules                  # Submodule definition (ignore = dirty for local patches)
├── assets/
│   ├── bench-overview.png       # 8-configuration benchmark overview chart (245 W)
│   └── bench-rankings.png       # Ranked decode & prefill bar charts (245 W)
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core decode + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # Optional W=8 long-context attention
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) support
│   ├── ampere-prefill.patch     # Amperite-ported sm_86 W4A4/W4A8 tiled prefill GEMM
│   ├── prism-explicit-post.patch # explicit-post Hadamard sign mode
│   ├── t2-ternary-sm86.patch    # Optional GGML_TYPE_T2 ternary repack for sm_86
│   └── iq3-u4.patch             # IQ3_U4 repack & mmq-few tuning for GSQ-RCO-IQ3_XXS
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
