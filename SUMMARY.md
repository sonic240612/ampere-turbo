# Summary: Dedicated `sm_86` Kernel Engine (`IQ3_U4` v2) for `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS`

## Goal
Close the decode and prefill gap between `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (paired with `dflash-Muse-Glimmer-1.5-30B-GSQ-Q4_K.gguf` and `mmproj-Muse-Glimmer-1.5-30B-GSQ-Q8_0.gguf`) and `INT4-Q4_K` on a single NVIDIA RTX 3090 (24 GB, `sm_86`, 245 W power limit) with ~0 MiB VRAM overhead over v1 `IQ3_U4`, 0 B register spills on hot decode/SwiGLU/prefill kernels, 5/5 Cold-Prefix NIAH, 4/4 Vision OCR, minimal perplexity/logprob delta, and zero regression on `INT4-Q4_K` / `UD-Q4_K_XL`.

## Architecture & Key Changes (v1 + v2)
1. **11-Mode Repacking & Guarded `Q80_U4` (`ggml.h`, `ggml.c`, `ggml-quants.c`, `llama-model-loader.cpp`):**
   - Retains v1 compact 2b/3b/4b repacks (`IQ1S_U4` type 55, `Q4K_U4` type 56) and adds `GGML_TYPE_Q80_U4 = 57` (272 B/256, identical size to `Q8_0`, zero-unpack `m16n8k32.s8` layout).
   - Default `LLAMA_IQ3_U4_MASK = 0x7FFu` with a per-model `has_iq` guard in `llama-model-loader.cpp` so `Q8_0 -> Q80_U4` triggers only on IQ models (`INT4-Q4_K`, `UD-Q4_K_XL`, `mmproj`, and drafter remain untouched).
2. **Phase 1 — Lossless Mixed-Quant Fusion (`iq3u4.cuh`, `iq3u4.cu`):**
   - Mode 10 (`Q80_U4`), single-grid multi-mode `iq3u4_decode_hetero_kernel<NCG>` (mode resolved once before the K-loop), union-smem `SwiGLU -> iq8_act -> ffn_down` zero-DRAM-round-trip epilogue (`LLAMA_IQ3_FUSED_DOWN`, default `1`), and `PRMT` LUT decoders.
3. **Phase 2 — In-Register INT8 Scale Folding & Zero-LDC ALU (`iq3u4.cuh`, `iq3u4.cu`, `smallops-kernels.cuh`, `smallops.cu`, `dflash2-fuse.cu`):**
   - Promoted `iq8_act_p256` (2,080 B) to `iq3u4.cuh` with runtime toggles `LLAMA_IQ3_FOLD` (default `1`; `0` = strict Phase 1 lossless fallback) and `LLAMA_IQ3_DEC_P256` (default `1`).
   - Added `smallops_norm_add_norm_iq8_p256`, `smallops_attn_combine_iq8_p256`, and `d2_conv_quantize_iq8_p256`.
   - Eliminated 8-way `__constant__` `LDC` serialization by replacing `d_iq3s_ro`/`d_iq3x_ro`/`d_q4k_inv` constant lookups with LDC-free FP32 `__frcp_rn` ALU, and moved `d_iq2_fold_lut` (1 KB) and `d_iq1_fold_lut` (512 B) to `__device__ const` read-only global memory accessed via `__ldg()`.
   - Added up-front weight preloading (`iq_preload_unit_w`, `MLP=4..8`), `iq3u4_decode_p256_kernel<NCG, MODE, NT, NW, NV>` (`NT=2, NW=3, NV=1` for `nu % 3 == 0 && nu >= 12`), and true interleaved shared-activation SwiGLU (`NT=1, NV=2` for `NCG=2`).
   - Scalarized `iq_pick_sb_words()` with constant subscripts and ternary selection; kept `#pragma unroll` on the `sb=0..7` loop to preserve cross-subblock `LDG`/`LDS`/`IMMA` pipelining (Phase 2C/2D confirmed `#pragma unroll 1` regressed speed due to local-memory spills or lost pipelining).
   - Reverted an emulated `__vcmpeq2` experiment (Phase 2E) back to shift/xor/and `e15/e0` arithmetic, and locked `MODE=1` (`iq3x_u4`) to `NT=1, NW=3, NV=1` (`REG=64, STK=0`), cutting `ffn_down iq3x_u4 x12` p50 latency from `3,154.9 us` to `2,921.5 us` (`-233.4 us`).
   - Removed unused `iq_cp_async_*` helpers and wrapped the `stride != 256` branch in `else` to eliminate `#128-D` warnings.
4. **Patch Export & Visualization:**
   - Exported `patches/iq3-u4.patch` (298,240 B, LF, 15 files, `+5,507 / -49`) over the 6-patch base on `llama.cpp @ 4d2408eae`.
   - Verified all 7 patches apply cleanly via `git apply --check` and `git apply` on a clean sparse worktree at `4d2408eae` with `mismatch=0` across all 15 files.
   - Regenerated `assets/bench-overview.png` and `assets/bench-rankings.png` and updated `README.md` and `README_ko.md`.

## Verification Results
- **CUDA Resource & Spill Audit (`cuobjdump --dump-resource-usage`, Phase 2F final build):**
  - Hot `decode_p256` kernels: `iq3_u4` `REG=128 STK=0`, `iq3x_u4` (`NT=1, NW=3`) `REG=64 STK=0`, `q4k_u4` `REG=168 STK=0`, `q80_u4` `REG=54 STK=0` (minor `STK=8` remains only on `iq2_u4` `NT=2, NW=3` and 14 cold/rt/hetero kernels).
  - Hot `SwiGLU` (`NCG=2, NT=1, NV=2`): `(1,0)` `REG=128 STK=0`, `(2,5)` `REG=140 STK=0`.
  - Hot `prefill_single` (`FOLD=true`): `MODE 0/1/2` `REG=119/127/124 STK=0`, `MODE 8` `REG=193 STK=0`.
- **128-Token KV-Cached Teacher-Forced Accuracy Audit (118/128 shared target tokens, 128/128 top-1 logprobs):**
  - `stock` (`LLAMA_IQ3_U4=0`): `shared_nll=1.854693`, `shared_ppl=6.38973`.
  - `fold0` (`LLAMA_IQ3_FOLD=0`): `shared_ppl=6.44498` (`ΔPPL=+0.05525`, `+0.865%`), top-1 agree **97.66%** (`125/128`), mean `|Δlogprob|=0.022288`.
  - `fold1` (`LLAMA_IQ3_FOLD=1`, v2 default): `shared_ppl=6.41382` (**`ΔPPL=+0.02409`, `+0.377%`**), top-1 agree **96.88%** (`124/128`), mean `|Δlogprob|=0.031898`, max `0.24892`.
  - `LLAMA_IQ3_FOLD=0` lossless fallback smoke test passed (`105.39 t/s`, `avg_acc=24.73%`, 2K PP `1,099.6 t/s`, VRAM `16,269 MiB`).
- **Full 245 W Benchmark (`ampere_turbo_iq3_xxs_latest.json` vs v1 backup / stock):**
  - Load time / VRAM delta (model+ctx): `17.45 s -> 18.49 s` | `20,204 -> 20,228 MiB` (**+24 MiB vs v1**, within noise; total `21,590 MiB` incl. desktop WDDM).
  - Peak VRAM (240K): `22,761 MiB` (stock) -> `21,846 MiB` (v1) -> **`21,921 MiB`** (v2, **-840 MiB vs stock**).
  - Host RAM RSS: `12.33 -> 12.33 GiB` (unchanged).
  - Power / Temp: `239.4 W avg`, `247.4 W peak`, `74 C peak`.
  - Short 5-task decode avg: `89.2` (stock) -> `99.9` (v1) -> **`116.2 t/s`** (**+16.4% vs v1**, **+30.3% vs stock**); draft acc avg `23.86% -> 22.64%` (`-1.22 pp`):
    - `conv_ko`: `50.2 -> 54.3 -> 65.6 t/s` (`+20.8%` vs v1)
    - `code_py`: `93.5 -> 107.5 -> 125.5 t/s` (`+16.7%` vs v1)
    - `struct_json`: `151.5 -> 161.1 -> 186.7 t/s` (`+15.9%` vs v1)
    - `prose_en`: `60.7 -> 82.2 -> 83.2 t/s` (`+1.2%` vs v1)
    - `thinking_ko`: `90.1 -> 94.2 -> 120.1 t/s` (`+27.5%` vs v1)
  - Vision OCR: **4/4** (`3.27 s -> 3.18 s -> 2.81 s`, `-0.37 s` vs v1).
  - Context ladder (PP / Dec, Cold-Prefix NIAH):
    - 16K: `1,045.5 / 206.2` -> `1,109.2 / 175.1` -> **`1,238.3 / 233.3`** (PP `+11.6%`, Dec `+33.2%` vs v1, TTFT `13.5 s`, NIAH pass)
    - 32K: `1,012.3 / 177.5` -> `1,071.5 / 185.9` -> **`1,173.5 / 209.5`** (PP `+9.5%`, Dec `+12.7%` vs v1, TTFT `28.2 s`, NIAH pass)
    - 64K: `950.7 / 153.6` -> `996.7 / 164.7` -> **`1,079.6 / 204.9`** (PP `+8.3%`, Dec `+24.4%` vs v1, TTFT `61.2 s`, NIAH pass)
    - 120K: `859.7 / 155.7` -> `897.2 / 155.5` -> **`982.5 / 164.9`** (PP `+9.5%`, Dec `+6.0%` vs v1, TTFT `122.8 s`, NIAH pass)
    - 240K: `705.9 / 114.2` -> `729.3 / 143.0` -> **`773.3 / 164.3`** (PP `+6.0%`, Dec `+14.9%` vs v1 / **`+43.9%` vs stock**, TTFT `311.5 s`, NIAH pass)
- **VRAM Note (no drafter):** `stock` (`LLAMA_IQ3_U4=0`) uses `11,413 MiB`, `fold0` uses `13,517 MiB`, and `fold1` uses `13,538 MiB` (`+2.1 GiB` vs stock is the existing v1 `IQ3_U4` 3b-to-4b aligned repack; v2 adds ~0 MiB over v1).
- **Non-Regression Spot-Check (`INT4-Q4_K`):** `q80_u4_log_hits=0`, `iq_u4_log_hits=0`, load `11.73 s`, VRAM `17,654 MiB` (incl. `1,344 MiB` desktop WDDM), short-5 avg `149.28 t/s` (`27.36-27.71 ms/step`, `struct_json=204.18 t/s`).

## Follow-up Work
- `IQ3_U4 v2` milestone was committed and pushed to `origin main` as `72c1aa8`.
- Optional future work: eliminate the minor `STK=8` spill on `iq2_u4` (`NT=2, NW=3`) and explore `m16n8k64.s4` W4A4/W4A8 prefill kernels for the remaining linear-grid modes (`IQ3_S`, `Q4K_U4`, `Q3K_U4`, `Q2K_U4`, `Q20_U4`, `IQ1S_U4`).

---

## Long-Context Optimization Milestone (`DS_SM86`-Inspired Tracks 1, 3, and 2)

### Goal
Evaluate and adopt only verified improvements from `DS_SM86` research on RTX 3090 (245 W, `sm_86`):
- **Track 1:** `GSQ-RCO-IQ3_XXS` Dequant-to-FP16 + cuBLAS (`CUBLAS_COMPUTE_16F`) prefill.
- **Track 3:** `NoPE + SWA` Dynamic Block-KV Cache Reassembly (`AMPERE_BLOCK_KV`).
- **Track 2:** Long-Context `O(1)` Near-Sparse Global Attention (`AMPERE_SPARSE_DECODE` / `AMPERE_SPARSE_PREFILL`) inside `smallops.cu` / `smallops-fattn.cuh`.

### Track 1 — `LLAMA_IQ3_CUBLAS_PREFILL` (DISCARDED & REVERTED)
- A/B (`ctx=81920`, `245 W`, `IQ3_XXS`):
  - `cb0` (fused `p256` INT32): 2K `1,225.4 t/s` (`1.77 s`) | 16K `1,228.3 t/s` (`13.43 s`) | 64K `1,047.8 t/s` (`62.66 s`) | VRAM `16,695 MiB` | NIAH `3/3`.
  - `cb1` (FP16 cuBLAS): 2K `842.9 t/s` (`-31.2%`) | 16K `1,052.6 t/s` (`-14.3%`) | 64K `968.5 t/s` (`-7.6%`) | VRAM `17,056 MiB` (`+361 MiB`) | NIAH `3/3`.
  - 128-step PPL: `2.59168 -> 2.59168` (`delta=0.0`, top-1 `128/128`).
- Root cause: RTX 3090 `FP16` Tensor Core peak is half of `INT8`, and `W_f16` write/read round-trips at `ubatch=1024` (~65 GB/chunk) exceed single-read `IQ3_U4` (~11.7 GB). Reverted cleanly from `iq3u4.cu` and rebuilt.

### Track 3 — `AMPERE_BLOCK_KV` (ADOPTED, DEFAULT `1`)
- Changes: `src/llama-kv-cache.{h,cpp}` (`block_kv_info/extract/inject`, compatible with position-independent Walsh-Hadamard `n_rot_k/v`), `src/llama-ext.h`, `src/llama-context.cpp` (clears `kv_swa` on inject), `tools/server/server-context.cpp` (`server_block_kv_store` with 64-token rolling anchor, exact token check, LRU eviction, `8 GiB` host RAM budget, `4,096`-token blocks, `tail_min=max(n_swa, 2048)`).
- A/B (`INT4-Q4_K`, `-c 98304`, DFlash-2 enabled, `/v1/chat/completions --jinja`):
  - `cold_ABC` (57,868 tok): `bkv0 28.98 s (3/3)` vs `bkv1 28.93 s (3/3)` (`extract=79.0 ms`, `0.27%` overhead), `exact_match=True`.
  - `reorder_CAB` (57,868 tok, LCP=0, unaligned gap `6,258`): `bkv0 29.04 s (3/3)` vs `bkv1 5.32 s (3/3, dec 307.9 t/s)` (`5.46x`; `9.48x` block-aligned raw), `exact_match=True`.
  - `shifted_sys_BC` (38,080 tok, LCP=0, gap `698`): `bkv0 17.51 s (2/2)` vs `bkv1 3.52 s (2/2, dec 260.3 t/s)` (`4.98x`; `5.97x` block-aligned raw), `exact_match=True`.
- Verdict: Default `AMPERE_BLOCK_KV=1` (overridable via `AMPERE_BLOCK_KV=0`).

### Track 2 — `AMPERE_SPARSE_DECODE` (ADOPTED, DEFAULT `160`) & `AMPERE_SPARSE_PREFILL` (OPT-IN, DEFAULT `0`)
- Key discovery: `Muse-Glimmer-1.5-30B` with `-ctk q8_0 -ctv q8_0` bypasses `fattn.cu` entirely and runs both prefill and decode through `smallops.cu::so_fuse_attn()`. Hooking sparse block indirection directly into `smallops-fattn.cuh` (`smallops_attn<W, SPARSE>`) preserves `m16n8k32.s8` / `m16n8k16.f16` Tensor Cores, `cp.async`, Hadamard V rotation, sigmoid gate, and `Q4_U`/`IQ3_U4` `out_proj` fusion.
- Bug fixes verified during smoke tests:
  - Removed `picks <= 6` cap in per-head round-robin selection.
  - Switched global histogram selection to two-pass (`bin > thr` first, then `bin == thr`) to prevent tie starvation on repetitive filler blocks.
  - Switched block bounds from bounding-box midpoint to arithmetic `k_mean` + `k_rad = max(kmax - mean, mean - kmin)` (fixed `SMOKE-9991` miss at `dk=160` -> `hit=True`, `150.3 -> 194.0 t/s` at 52K).
  - Kept CUDA-Graph-safe `b_start = max(0, n_batches - 16)` during capture.
- Resource audit (`cuobjdump --dump-resource-usage`):
  - `ampere_sparse_select_blocks_kernel`: `REG:38 STACK:0 SHARED:2136`
  - `ampere_sparse_screen_so_query_kernel`: `REG:48 STACK:0 SHARED:0`
  - `ampere_kv_block_bounds_q8_0_kernel`: `REG:40 STACK:0 SHARED:0`
  - `smallops_attn<4, true>`: `REG:255 STACK:0 SHARED:46080`
  - `smallops_attn<8, true>`: `REG:255 STACK:0 SHARED:46080`
- Full A/B Results (`245 W`, DFlash-2 enabled, `AMPERE_SPARSE_MIN_KV=24576`):
  - `GSQ-RCO-IQ3_XXS` (`ctx=245,760`):
    - Short parity: `d0_p0`, `d160_p0`, `d160_p64` all `exact_match=True`.
    - 16K: `1,220.2 / 98.1` | `1,277.1 / 84.6` | `1,286.8 / 93.7` (all `NIAH=True`).
    - 64K: `1,099.1 / 79.2` | `1,134.5 / 82.1` | `1,295.2 / 98.0` (`+17.8% / +23.7%`, `NIAH=True`).
    - 120K: `976.4 / 72.0` | `1,003.0 / 92.2 (+28.1%)` | `1,298.7 / 106.5` (`+33.0% / +47.9%`, `NIAH=True`).
    - 224K: `796.5 / 57.4` | `835.1 / 94.1 (+63.9%)` | `1,290.7 / 86.6` (`+62.0% / +50.9%`, `NIAH=True`).
    - `SP3` (3-needle 15%/50%/85%): `3/3` at 64K and `3/3` at 120K across all 3 modes.
    - VRAM: `17,917 MiB` -> `18,045 MiB` (`d160_p0`) / `17,998 MiB` (`d160_p64`).
  - `INT4-Q4_K` (`ctx=131,072`):
    - Short parity: `d0_p0`, `d160_p0`, `d160_p64` all `exact_match=True`.
    - 16K: `2,576.0 / 146.6` | `2,587.3 / 159.9` | `2,565.0 / 138.8` (all `NIAH=True`).
    - 64K: `2,054.9 / 128.4` | `2,063.8 / 130.0` | `2,502.4 / 131.8` (`+21.8% / +2.6%`, `NIAH=True`).
    - 120K: `1,664.8 / 98.6` | `1,668.8 / 111.2 (+12.8%)` | `2,521.4 / 130.7` (`+51.5% / +32.6%`, `NIAH=True`).
    - `SP3`: `3/3` at 64K and `3/3` at 120K across all 3 modes.
    - VRAM: `18,564 MiB` -> `18,582 MiB` (`d160_p0`) / `18,592 MiB` (`d160_p64`).
- Verdict: Default `AMPERE_SPARSE_DECODE=160`; keep `AMPERE_SPARSE_PREFILL=0` conservatively by default (opt-in `AMPERE_SPARSE_PREFILL=64` for `O(1)` long-context prefill).

### Patch Export & Verification
- Exported `patches/ampere-longctx.patch` (65,888 B, LF, 9 files) on top of the existing 7-patch stack at `4d2408eae`.
- Verified all 8 patches apply cleanly on a temporary sparse worktree of `4d2408eae` with `NORM_LF_MISMATCH=0`.
- Default-env startup check confirmed `[BLOCK-KV] enabled` and `[AMPERE-SPARSE] decode_topk=160, prefill_topk=0, min_kv=24576`.
- Local Track 2/3 changes and `patches/ampere-longctx.patch` are not yet committed or pushed pending user confirmation.

## `GSQ-RCO-IQ3_XXS` 568 TOPS `m16n8k64.s4` Prefill + Fused SwiGLU (`iq3-u4.patch` Update)

### Objective
Accelerate `GSQ-RCO-IQ3_XXS` prefill above `2,000 t/s` at 16K on RTX 3090 (245 W) using `mma.sync.aligned.m16n8k64.s4` (568 TOPS INT4 Tensor Core) with fused prefill SwiGLU (`gate + up + SiLU`), zero permanent extra weight VRAM, zero register spills, and preserved decode kernels.

### Key Architectural Discovery
- First prototype (in-GEMM `s4` unpacking per CTA) passed NIAH 2/2 but plateaued at `1,286.9 t/s` (`W4A4`) / `1,025.5 t/s` (`W4A8`) at 16K.
- `cuobjdump --dump-sass` comparison against `Q4_U` (`ampere_prefill_mul_mat`) revealed two root causes:
  1. 16x redundant weight unpacking at `-ub 1024` (`nsets=16` CTAs unpacking identical weight tiles independently).
  2. ~12x dynamic instruction bloat per 256-elem unit (`~3,000` insts vs `~250` insts in `Q4_U`).

### Implemented Solution (`ggml/src/ggml-cuda/iq3u4.cu`)
- Replaced in-GEMM `s4` unpacking with a **1-shot `IQ3_U4 -> Q4_U` pool scratch unpack** (`iq3u4_unpack_to_q4u_kernel<MODE>`, `136 B` per 256 weights: `int4 xq[128]` A-fragments + `float2 dm = {d, mn + 8*d}`, modes 0–9, temporary `ctx.pool()` memory reused across layers, `0 MiB` permanent weight VRAM).
- Added `iq3u4_quantize_u4_kernel<T, P>` (FP32 & BF16, reusing `u4_store<P>` from `u4-kernels.cuh`).
- Added unified `iq3u4_q4u_prefill_kernel<P, swiglu>` (only 4 instantiations covering all modes 0–9 and 52/52 heterogeneous SwiGLU pairs; `MODE 10` `Q8_0` KV projections remain on exact `m16n8k32.s8`).
- Env controls: `AMPERE_IQ3_PREFILL_BITS` (`4` default = `W4A4`, `8` = `W4A8`, `0` = legacy `W8A8` `s8`), `AMPERE_IQ3_PREFILL_MIN_N` (`64` default).

### Verification Results
- **Resource audit (`cuobjdump --dump-resource-usage`):** `0` spills across all 18/18 kernels (`iq3u4_q4u_prefill_kernel<1,false>` `REG:80`, `<2,false>` `REG:88`, `<1,true>` `REG:224`, `<2,true>` `REG:220`, `quantize_u4` `REG:28`, `unpack_to_q4u<0..9>` `REG:64–155`, all `STACK:0 LOCAL:0`).
- **Speed & Accuracy A/B (`245 W`, `ctx=245,760`, DFlash-2, `-ctk q8_0 -ctv q8_0`, `AMPERE_SPARSE_DECODE=160`):**
  - `BITS=0` (`W8A8` baseline): 2K `1,262.5` | 16K `1,199.1` | 64K `1,074.8` | 120K `950.1` | 224K `779.8` (`294.23s`) | PPL `5.89009` (`+0.01280` vs stock `5.87729`) | Top-1 `96.9%` (`124/128`) | NIAH `5/5` | SP3 `3/3, 3/3` | Vision OCR `4/4` (`2.93s`, `665.6 t/s` PP) | VRAM `18,038 MiB`.
  - `BITS=8` (`W4A8` + SwiGLU): 2K `1,680.0` | 16K `1,681.5` (`+40.2%`) | 64K `1,456.5` (`+35.5%`) | 120K `1,248.2` (`+31.4%`) | 224K `950.5` (`241.40s`, `+21.9%`) | PPL `5.93660` (`+0.05931`) | Top-1 `93.0%` (`119/128`) | NIAH `5/5` | SP3 `3/3, 3/3` | Vision OCR `4/4` (`2.72s`, `746.1 t/s` PP) | VRAM `18,201 MiB`.
  - `BITS=4` (`W4A4` + SwiGLU, default): 2K `2,161.8` (`+71.2%`) | 16K `2,136.0` (`+78.1%`) | 64K `1,684.4` (`+56.7%`) | 120K `1,384.4` (`+45.7%`) | 224K `1,081.0` (`212.26s`, `+38.6%`) | PPL `6.11092` (`+0.23363`) | Top-1 `85.2%` (`109/128`) | NIAH `5/5` | SP3 `3/3, 3/3` | Vision OCR `4/4` (`2.48s`, `821.9 t/s` PP) | VRAM `18,238 MiB`.
  - `BITS=8 + AMPERE_SPARSE_PREFILL=64`: 64K `1,678.6` | 120K `1,683.8` | 224K `1,666.7` (`137.66s`, `+113.7%`) | NIAH `3/3` | SP3 `3/3, 3/3` | VRAM `18,202 MiB`.
  - `BITS=4 + AMPERE_SPARSE_PREFILL=64`: 64K `2,197.7` | 120K `2,208.5` | 224K `2,176.3` (`105.43s`, `+179.1%`) | NIAH `3/3` | SP3 `3/3, 3/3` | VRAM `18,183 MiB`.
- **`INT4-Q4_K` non-regression:** `16K PP = 2,315.2 t/s`, `Dec = 215.7 t/s`, `NIAH = True`.
- **Patch export & verification:** Re-exported `patches/iq3-u4.patch` (`326,810 B`, LF, `4,235` lines in `iq3u4.cu`). Verified all 8 patches apply cleanly on a detached sparse worktree of `4d2408eae` (`FILES=80`, `NORM_LF_MISMATCH=0`).

- **Full 256K `GSQ-RCO-IQ3_XXS (W4A8)` Benchmark (`ampere_turbo_iq3_w4a8_latest.json`, RTX 3090 245 W, `AMPERE_IQ3_PREFILL_BITS=8`, `AMPERE_SPARSE_PREFILL=0`, `AMPERE_BLOCK_KV=0`, default `AMPERE_SPARSE_DECODE=160`):**
  - Load / Hardware: `load_s = 14.36 s`, `VRAM before = 1,183 MiB`, `loaded = 21,390 MiB`, `peak = 22,084 MiB`, `RAM RSS = 12.33 GiB`, `power avg = 239.1 W` (`peak = 246.7 W`), `temp peak = 73 C`.
  - Short-5 decode avg: **`121.0 t/s`** (`+4.1%` vs v2 `W8A8` `116.2 t/s`, `+35.7%` vs stock `89.2 t/s`):
    - `conv_ko`: `68.1 t/s` (`TTFT 0.325 s`, `draft_acc 10.2%`)
    - `code_py`: `134.6 t/s` (`TTFT 0.279 s`, `draft_acc 26.6%`)
    - `struct_json`: `200.1 t/s` (`TTFT 0.295 s`, `draft_acc 41.3%`, `json_valid 3/3`)
    - `prose_en`: `85.2 t/s` (`TTFT 0.278 s`, `draft_acc 14.5%`)
    - `thinking_ko`: `117.2 t/s` (`TTFT 0.312 s`, `draft_acc 22.3%`)
  - Vision OCR: **`4/4`** hits in **`2.56 s`** (`-0.25 s` vs v2 `W8A8` `2.81 s`).
  - Context ladder (Cold-Prefix NIAH **`5/5 PASS`**):
    - 16K (`16,533` tok): PP **`1,728.5 t/s`** (`+39.6%` vs v2 `W8A8`) | Dec **`240.5 t/s`** | TTFT `9.69 s`
    - 32K (`32,913` tok): PP **`1,646.9 t/s`** (`+40.3%`) | Dec **`195.5 t/s`** | TTFT `20.16 s`
    - 64K (`65,699` tok): PP **`1,493.3 t/s`** (`+38.3%`) | Dec **`244.4 t/s`** | TTFT `44.28 s`
    - 120K (`120,143` tok): PP **`1,285.6 t/s`** (`+30.8%`) | Dec **`221.2 t/s`** | TTFT `93.90 s`
    - 240K (`240,159` tok): PP **`976.2 t/s`** (`+26.2%`) | Dec **`209.7 t/s`** (`+27.6%`) | TTFT `246.86 s` (`-64.6 s`)
  - Note: An earlier throttled attempt (`task-1906`, caused by `chrome.exe` + `dwm.exe` 3D load) was aborted and discarded prior to this clean full-power run.
- **Charts & Docs:** Regenerated and visually verified 5-config `assets/bench-overview.png` and `assets/bench-rankings.png` (INT4-Q4_K & UD-Q4_K_XL W4A4/W4A8 + GSQ-RCO-IQ3_XXS W4A8) alongside Sheet 3 `assets/bench-iq3-longctx.png`; updated `README.md` and `README_ko.md` with the 5-config matrix, `W4A8` results, and tuning env vars.

### Follow-Up
- Optional future work: run the full 256K `ampere_turbo_iq3_w4a4_latest` benchmark suite if adding a 6th row (`IQ3_XXS W4A4`) to the overview/rankings charts is desired later.
