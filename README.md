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

> **Note:** Built and tuned specifically for single-GPU 24 GB NVIDIA Ampere (`sm_86`, RTX 3090 / 3090 Ti / A6000) running **Muse-Glimmer-1.5-30B** (both Unsloth `UD-Q4_K_XL` and Meta official `INT4-Q4_K`) with 256K `q8_0` KV cache, DFlash-2 speculative decoding, and multimodal vision support.

## Why Ampere Turbo?

- **Fastest of both worlds (Hybrid Decode + Prefill):** Keeps `glimmer-turbo`'s low-latency decode path (`ncol <= 32`) untouched—`Q4_U` / `Q4_US` INT4 Tensor Core kernels (`mma.sync.aligned.m16n8k64`), L2 weight prefetch, DFlash-2 32-node adaptive draft tree, and `smallops` fusion—while routing prompt prefill (`ncol >= 64`) through an `Amperite`-ported shared-memory tiled W4A4/W4A8 GEMM (`ampere_prefill_mul_mat`).
- **Dramatic long-context prefill speedup:** Up to **1.79× faster 16K prefill** (`2,623.8 t/s`) and **+38.1% faster 240K prefill** (`1,203.9 t/s`, cutting 240K TTFT by **76 seconds**) vs. stock `Q4_US` decode-only builds—while preserving **5/5 NIAH** accuracy and **4/4 Vision OCR**.
- **Built-in Basalt-style Web Dashboard & Proxy (`serve/`):** Pure Python standard-library server (no `pip install` required) with model switching, live Decode/Prefill sparklines, VRAM/GPU/CPU telemetry, OpenAI-compatible API proxy, full request/reasoning/tool-call inspector (`/api-monitor`), built-in chat drawer, and Tailscale remote mode.
- **Clean patch-over-upstream architecture:** Ships as 4 small, auditable patches applied cleanly over pinned `llama.cpp` commit `e922afc`.

---

## Benchmarks

Single **RTX 3090 (24 GB)** at **245 W** power limit, Windows x64, CUDA 13, 256K context (`q8_0` KV cache for GGUF builds), `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` + DFlash-2 drafter + Vision `mmproj`:

| Metric | **Ampere Turbo (W4A4)** | Q4_US (`glimmer-turbo`, 245W) | Amperite NVFP4 (245W) | Amperite INT8 (245W) |
| --- | ---: | ---: | ---: | ---: |
| **Short 5-task avg Decode** | **175.7 t/s** | 179.5 t/s | 146.8 t/s | 107.0 t/s |
| **16K Prefill / Decode** | **2,623.8** / **328.6 t/s** | 1,462.7 / 265.3 t/s | 2,228.4 / 189.1 t/s | 1,727.1 / 146.4 t/s |
| **32K Prefill / Decode** | **2,439.3** / 238.3 t/s | 1,397.3 / 255.9 t/s | 1,946.2 / 123.7 t/s | 1,587.9 / 140.5 t/s |
| **64K Prefill / Decode** | **2,108.5** / **269.8 t/s** | 1,277.9 / 234.7 t/s | 1,635.1 / 143.2 t/s | 1,381.3 / 79.2 t/s |
| **120K Prefill / Decode** | **1,715.2** / **244.5 t/s** | 1,116.6 / 182.3 t/s | 945.5 / 66.8 t/s | 1,129.8 / 87.9 t/s |
| **240K Prefill / Decode** | **1,203.9** / **197.3 t/s** | 871.8 / 147.8 t/s | 602.7 / 44.0 t/s | 807.0 / 60.0 t/s |
| **240K TTFT** | **200.2 s** | 276.2 s | 398.9 s | 297.9 s |
| **Vision OCR (4/4)** | **2.03 s** | 2.58 s | 2.41 s | 3.02 s |
| **Peak VRAM / Model Load** | 22,374 MiB / 12.78 s | 22,421 MiB / 13.22 s | 19,319 MiB / 3.58 s | 19,861 MiB / 3.54 s |

- **Prefill leader at every depth (16K–240K):** 1.79× faster at 16K and +38.1% faster at 240K than `Q4_US`, reducing 240K TTFT from 276.2 s to **200.2 s**.
- **Long-context decode & accuracy:** Passes **5/5 Cold-Prefix NIAH** (16K–240K) and **4/4 Vision OCR** (`2.03 s`), reaching **197.3 t/s** decode at 240K (+33.5% over `Q4_US`).
- **Thermal & power stability:** Measured average **237.8 W** (peak 247.2 W), peak **73 °C**, peak VRAM **22,374 MiB**.

---

## Architecture & Patch Stack

All engine modifications live in `patches/` and apply cleanly on top of pinned `llama.cpp` commit `e922afc6eaafefa3aafe1ef5a806643171b46841` (see [`versions.env`](versions.env)):

| Order | Patch | Role |
| --- | --- | --- |
| 1 | `patches/glimmer-turbo.patch` | Upstream `Q4_U` INT4 Tensor Core kernels, DFlash-2 adaptive draft tree, and `smallops` fusion |
| 2 | `patches/glimmer-w8-attn.patch` | Optional `W=8` long-context attention path (`GLIMMER_ATTN_W8=1`) |
| 3 | `patches/q4-us.patch` | `GGML_TYPE_Q4_US` (`UD-Q4_K_XL` / `Q4_K_M`, 134 B/block) + DFlash-2 lattice & norm fusion |
| 4 | `patches/ampere-prefill.patch` | Amperite-ported shared-memory tiled `sm_86` W4A4/W4A8 prefill GEMM (`128 × 64` per 256-thread block, Q+K+V & fused SwiGLU) |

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
| `run-dashboard-tailscale.bat` | Dynamically binds to your Tailscale IPv4 (`tailscale ip -4`) for remote access |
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
| `GLIMMER_ATTN_W8` | `0` | Set `1` to enable optional `W=8` long-context FlashAttention scheduling |
| `MODELS` / `MMPROJ_DIR` | `./models` / `./mmproj` | Override model and vision projector directories for `run.bat` |

---

## Repository Structure

```text
ampere-turbo/
├── llama.cpp/                   # Git submodule pinned to ggml-org/llama.cpp @ e922afc
├── .gitmodules                  # Submodule definition (ignore = dirty for local patches)
├── patches/
│   ├── glimmer-turbo.patch      # Q4_U INT4 Tensor Core decode + DFlash-2 + smallops
│   ├── glimmer-w8-attn.patch    # Optional W=8 long-context attention
│   ├── q4-us.patch              # Q4_US (UD-Q4_K_XL / Q4_K_M) support
│   └── ampere-prefill.patch     # Amperite-ported sm_86 W4A4/W4A8 tiled prefill GEMM
├── serve/
│   ├── server.py                # Zero-dependency dashboard & OpenAI proxy server
│   └── web/                     # Basalt-inspired console UI, i18n, marked.js, Geist fonts
├── ampere_config.example.json   # Portable dashboard configuration template
├── versions.env                 # Pinned llama.cpp commit & model metadata
├── build-ninja.bat              # Windows CUDA sm_86 Ninja build script
├── run.bat                      # Direct llama-server launcher
├── run-dashboard.bat            # Dashboard + auto-load launcher
├── run-dashboard-lazy.bat       # Dashboard lazy-load launcher
├── run-dashboard-tailscale.bat  # Tailscale remote dashboard launcher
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
