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

---

## Option A Lossless Speedup Pass (`W4A8` Prefill, `P=2` Verify, Cold Boot Repack)

### Goal
Close the gap toward `DS_SM86` on RTX 3090 (245 W, `sm_86`) without dropping GGUF compatibility, Rank-1 LoRA fusion, DFlash-2, `thinking_guard`, `EOM Guard`, or `0 B` register spills.

### Experiments & Adopted Changes
1. **`cuBLAS` / `cuBLASLt` INT8 Prefill (`u4-cublas-i8.cuh`) — Evaluated & Reverted:**
   - Standalone burst microbenchmark on exact Muse-Glimmer-1.5-30B shapes (52 layers, `d_model=6656`, `ffn=19968`) achieved `4,028–4,306 t/s` (`232.4 TOPS` on `FFN_GU M=2048`).
   - Accuracy vs baseline `W4A8` (64 greedy tokens, 2K prompt): `H128=1` `64/64` (`mean_abs_dlogp=0.0014`), `H128=0` `64/64` (`mean_abs_dlogp=0.0030`).
   - End-to-end 16K cold prefill (16,170 tokens, `245 W`, `SW Power Cap 0x4` sustained at `1,575 MHz`): `I8_GEMM_H128=1,056.0 t/s` (`2.6–5.0x` slower 2-pass unpack), `I8_GEMM_NOH=1,510.2 t/s` (`ub=1024`), `1,400.1 t/s` (`ub=2048, M_TILE=1024`). Mandatory DRAM round-trips (`unpack_w` + `i32->f32` epilogue + `quant_a` + lost `smallops` fusion = `~185 ms/1K tok`) exceeded native fused `W4A8` (`1,739.1 t/s` `ub=1024`, `1,925.1 t/s` `ub=2048`, `2,662 t/s` at 0–8K). Reverted cleanly.
2. **SwiGLU Single-Pass `ampere_prefill_mul_mat` — Evaluated & Reverted:**
   - Holding both `x0[4]` and `x1[4]` live raised `P=2, swiglu=true` registers to `238–240` (halving SM occupancy), regressing 16K prefill `1,925 -> 1,576 t/s`. Reverted cleanly (`205–229 REG`, `STACK:0 LOCAL:0`).
3. **Adopted Native Fused `W4A8` Prefill Upgrades (`u4-kernels.cuh`, `u4.cu`, `ampere_config.json`):**
   - `ubatch=2048` for `muse-glimmer-1.5-int4` and `muse-glimmer-1.5-ud-q4` (`16K: 1,739.1 -> 1,925.1 t/s`, `0–8K: 2,128 -> 2,662 t/s`). Verified `262K` + DFlash-2 + LoRA VRAM fit: `INT4` `20,322 / 24,576 MiB`, `UD-Q4` `20,437 / 24,576 MiB`.
   - Spill-free 4-warp x 2-tile `ampere_prefill_mul_mat_nt2` (`lora=false` only, `AMPERE_PREFILL_NT2` auto-enabled for `Q4_US`/`has_s=true`, disabled for `Q4_U`/`has_s=false`). Verified `64/64`, `dlogp=0.000000`, `UD-Q4` `+3.5%` (`1,634.7 -> 1,692.0 t/s`).
4. **Adopted 8-bit (`P=2`) Verify Path (`u4.cuh`, `u4.cu`, `smallops.cu`, `dflash2-attn.cu`, `dflash2-fuse.cu`):**
   - Runtime toggles: `AMPERE_U4_VERIFY_BITS` (default `8` for `ncol >= 16`, partial logits stay on `P=3`), `AMPERE_U4_DRAFT_BITS` (default `12`).
   - All 32 `u4_mul_mat<P=2>` instantiations verified `STACK:0 LOCAL:0`.
   - `SPEC_TREE_N=32` A/B (`245 W`): `INT4` `tgt 24.50 -> 23.21 ms` (`-5.3%`), `dft 3.26 -> 2.94 ms` (`-9.8%`), `mean len 3.27 -> 3.31`; `UD-Q4` `tgt 25.14 -> 23.64 ms` (`-6.0%`), `96.3 -> 103.1 t/s` (`+7.1%`), `mean len 3.29 -> 3.36`.
   - Same-prefix parity (96 tokens, `INT4`, `temp=0`): `V8 vs AR` `96/96` (`prefix_mean_dlogp=0.00511`), `V12 vs AR` `96/96` (`prefix_mean_dlogp=0.00136`), `V8=172.1 t/s` vs `V12=171.5 t/s` vs `AR=42.2 t/s`.
5. **Adopted Cold Boot Repacking Optimizations (`src/llama-q4u.h`, `src/llama-model-loader.cpp`):**
   - Persistent `q4u_thread_pool` replacing per-tensor/slice `std::thread` spawns.
   - Single-pass `q4u_classify()` with 64-block serial fast-reject (halves `UD-Q4_K_XL` pre-scan I/O).
   - Reusable `2 x 32 MiB` pinned host staging double-buffer with dedicated uploader thread overlapping CPU repacking and PCIe DMA (`q4u_double_uploader`).
   - Load time (`DFlash-2 + LoRA`): `INT4` `13.79–15.05 s -> 11.41 s` (`80K`) / `12.30 s` (`262K` `inproc` + lazy `mmproj`), `UD-Q4` `14.38 s -> 11.44 s` (`80K`).

### Verification & Patch Status
- `build-v2.bat`: exit 0 (`381/381` audited kernels `0 B` spill; 14/14 `ampere_prefill_mul_mat*` `0 B` spill; 32/32 `u4_mul_mat<P=2>` `0 B` spill).
- `cargo test --workspace`: 11/11 PASS. `test-reasoning-budget.cpp`: 17/17 PASS.
- `64K NIAH`: PASS on both `INT4` and `UD-Q4`.
- Live `ampere-turbo.exe` (`inproc`, `262K`, `ubatch=2048`): exact `"391"` answer (`134.0 t/s`), `/v1/status` reports `thinking_guard: 256/8`, `eom_guard.enabled: true`, `mmproj.lazy: true`.
- Re-exported `patches/ampere-v2.patch` (`362,737 B`, LF, UTF-8 no BOM, 23 files) and verified clean 10-patch apply on detached `llama.cpp @ 2fead039fe2fd66454700420662ccb7132ef6f09` (`FILES_COMPARED=86`, `MISMATCH=0`).
- Note: Final `final_bench_245w.py` ran with ~122 W desktop/overlay/Parsec background idle power draw on the 245 W board limit (`SW Power Cap 0x4`); clean idle conditions are recommended for absolute `t/s` chart regeneration.
- Not committed or pushed (awaiting user request).

---

## Option B Full-Stack Prefill Optimization (`UD-Q4_K_XL` / `INT4-Q4_K`, `W4A8`, `AMPERE_SPARSE_PREFILL=0`)

### Goal
Push `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (and shared `INT4-Q4_K`) prefill past `2,000 t/s` under **`W4A8` (`AMPERE_PREFILL_BITS=8`)** with **100% exact Dense attention (`AMPERE_SPARSE_PREFILL=0`)** on RTX 3090 (24 GB, `sm_86`, 245 W), preserving determinism, perplexity/top-1 parity, `5/5` NIAH, `3/3` SP3, and `4/4` Vision OCR.

### Key Architectural Changes (`patches/ampere-prefill-v2.patch`, 6 files, 32,615 B, LF)
1. **Stage 1 — `ampere_prefill_mul_mat` 2-Stage `cp.async` Pipeline (`u4-kernels.cuh`, `u4.cuh`, `u4.cu`):**
   - Kept `8x1` warp tiling (`128 x 64` per CTA) to maximize SMEM activation reuse (discarded `4x2` + `carveout=100` attempt `s1_ud_w4a8`, which regressed `-4.2%` to `1,855.6 t/s` at 16K due to 2x `act` traffic and starved L1).
   - Added 2-stage double-buffered `cp.async.cg.L2::128B` activation staging with a single `__syncthreads()` per K-unit overlapped with `run_tile` and streamlined `fmaf` dequantization.
   - Caught and fixed a 2-stage WAR shared-memory race condition revealed by the 128-token PPL determinism audit (`b8_r1` vs `b8_r2` drifted `ΔPPL=-0.04074`, `max|Δlp|=0.729389`): restructured loop to preload unit 0 -> `stage_act(nxt, u+1)` -> `run_tile(cur)` -> `cp_async_wait_all(); __syncthreads();` (restored `100.00%` determinism: `ΔPPL=+0.00000`, `max|Δlp|=0.000000`).
   - Exposed `ggml_cuda_u4_prefill_planes()`, `ggml_cuda_u4_prefill_min_n()`, and `ggml_cuda_u4_launch_prefill()` for `smallops` fusion.
2. **Stage 2 — `smallops` Prefill Activation Fusion (`smallops-kernels.cuh`, `smallops.cu`, toggle `AMPERE_PREFILL_SO_FUSE=1`):**
   - Added `so_plan_weights_prefill()` (including `plan = {};` reset to prevent stale `mats.n` reuse after `so_plan_weights()` returns `false`).
   - Extended `smallops_norm_add_norm_u4<P>` and `smallops_attn_combine_u4<P>` with `n_pad_rows` tail zeroing and multi-set `u4_act<1|2>` indexing so prefill `RMSNorm -> u4_act` and `attn_combine -> u4_act` bypass FP32 DRAM round-trips.
3. **Stage 3 — Exact Dense FlashAttention Overhaul (`smallops-fattn.cuh`, `smallops.cu`):**
   - Split `so_unpack_rows<W>` into sequential K and V passes to halve live registers, eliminating the `STACK:8` spill on `smallops_attn<8, false>` (`REG:255 STACK:0`).
   - Added 100% exact block-level `-INFINITY` (`0xFC00FC00u`) mask skip via `__syncthreads_or` for non-sparse attention (zero K/V DRAM loads, unpack, or MMAs on fully masked SWA/causal batches).
   - Enabled `GLIMMER_ATTN_W8=1` by default (broadened to `n_rows >= 256` in prefill) and added wave-quantization chunking (`AMPERE_ATTN_WAVE_CHUNKS=1`, `c in {1..4}` capped at `96 MiB` `parts` scratch).

### Resource & Spill Audit (`cuobjdump --dump-resource-usage`, final build)
- `ampere_prefill_mul_mat<1, false, {0,1}>`: `REG:98/100 STACK:0`
- `ampere_prefill_mul_mat<1, true,  {0,1}>`: `REG:197/199 STACK:0`
- `ampere_prefill_mul_mat<2, false, {0,1}>`: `REG:80/85 STACK:0`
- `ampere_prefill_mul_mat<2, true,  {0,1}>`: `REG:204/208 STACK:0`
- `smallops_norm_add_norm_u4<1..4>`: `REG:57 STACK:0 SHARED:256`
- `smallops_attn_combine_u4<1..4>`: `REG:86 STACK:0 SHARED:4096`
- `smallops_attn<4, false>`: `REG:254 STACK:0 SHARED:46080`
- `smallops_attn<8, false>`: `REG:255 STACK:0 SHARED:46080` (was `STACK:8`)
- `smallops_attn<{4,8}, true>`: `REG:255 STACK:0 SHARED:46080`

### Verification Results
- **Incremental A/B Probe (`UD-Q4_K_XL W4A8`, `-c 131072`, no `--mmproj`, `SPARSE_PREFILL=0`):**
  - Baseline (`base_ud_w4a8`): 16K `1,936.6` | 64K `1,629.3` | 120K `1,394.5 t/s`
  - Stage 1b (`s1b_ud_w4a8`, pre-WAR-fix): 16K `1,992.1` (+2.9%) | 64K `1,669.7` (+2.5%) | 120K `1,421.2` (+1.9%)
  - Stage 2 (`s2_ud_w4a8`, pre-WAR-fix): 16K `2,046.9` (+5.7%) | 64K `1,702.9` (+4.5%) | 120K `1,440.4` (+3.3%)
  - Stage 3 no-wave (`s3_ud_w4a8_nowave`, pre-WAR-fix): 64K `1,758.7` | 120K `1,467.1 t/s`
  - Stage 3 full (`s3_ud_w4a8`, pre-WAR-fix): 16K `2,117.2` (+9.3%) | 64K `1,768.5` (+8.5%) | 120K `1,504.7` (+7.9%)
  - Post-WAR-fix `nr_ud_w4a8_sp3`: 16K `2,065.3 t/s` (`Dec 314.7`, `NIAH=True`), `SP3 64K = 3/3` (`1,732.4 t/s`), `SP3 120K = 3/3` (`1,478.5 t/s`).
- **128-Token KV-Cached Determinism & PPL Parity Audit (post-WAR-fix, `UD-Q4_K_XL`, `ctx=8192`):**
  - `on_r1` vs `on_r2`: `n=121`, `ppl=7.09949` vs `7.09949` (`ΔPPL=+0.00000`), `top1=128/128 (100.00%)`, `mean=0.000000`, `max=0.000000`
  - `off_b8` vs `on_r1`: `n=121`, `ppl=7.10321` vs `7.09949` (`ΔPPL=-0.00372`), `top1=128/128 (100.00%)`, `mean=0.018438`, `max=0.271494`
  - `off_b0` (12-bit) vs `off_b8`: `n=121`, `ppl=7.09490` vs `7.10321` (`ΔPPL=+0.00832`), `top1=126/128 (98.44%)`
  - `off_b0` (12-bit) vs `on_r1`: `n=121`, `ppl=7.09490` vs `7.09949` (`ΔPPL=+0.00460`), `top1=126/128 (98.44%)`, `mean=0.018533`, `max=0.111295`
- **Full 256K Official Suite (`ampere_turbo_ud_w4a8_latest.json` vs `ampere_turbo_ud_w4a8_v1_backup.json`, RTX 3090 245 W, `--mmproj`, DFlash-2, `SPARSE_PREFILL=0`):**
  - Short-5 decode avg: `177.0` -> **`181.5 t/s`** (`+2.5%`: `conv_ko 92.1`, `code_py 178.8`, `struct_json 293.6`, `prose_en 161.9`, `thinking_ko 181.1`)
  - Vision OCR: **`4/4`** in **`2.27 s`** (was `2.63 s`, `-0.36 s` / `-13.7%`)
  - 16K (`16,532`): PP `1,905.8` -> **`2,062.4 t/s`** (`+8.2%`) | Dec `255.4` -> **`265.8 t/s`** | TTFT `8.76 s` -> **`8.09 s`** | NIAH `PASS`
  - 32K (`32,912`): PP `1,788.0` -> **`1,937.5 t/s`** (`+8.4%`) | Dec `236.0` -> **`264.9 t/s`** | TTFT `18.55 s` -> **`17.12 s`** | NIAH `PASS`
  - 64K (`65,698`): PP `1,612.2` -> **`1,735.0 t/s`** (`+7.6%`) | Dec `283.7` -> **`286.2 t/s`** | TTFT `40.96 s` -> **`38.09 s`** | NIAH `PASS`
  - 120K (`120,142`): PP `1,376.4` -> **`1,478.3 t/s`** (`+7.4%`) | Dec `230.1` -> **`274.5 t/s`** (`+19.3%`) | TTFT `87.65 s` -> **`81.70 s`** | NIAH `PASS`
  - 240K (`240,158`): PP `1,030.3` -> **`1,105.7 t/s`** (`+7.3%`) | Dec `216.1` -> **`275.6 t/s`** (`+27.5%`) | TTFT `233.79 s` -> **`217.87 s`** (`-15.9 s`) | NIAH `PASS`
  - Hardware: `load_s 16.96 s`, `VRAM peak 23,038 MiB` (`+79 MiB`), `power avg 238.1 W`, `temp peak 75 C`.
- **Cross-Model Non-Regression & Bonus Gains (`probe_ud_w4a8.py`, `-c 131072`, no `--mmproj`, `SPARSE_PREFILL=0`):**
  - `INT4-Q4_K (W4A8)`: 16K **`2,072.5 t/s`** (`+7.5%` vs v1 256K suite `1,928.4`, `NIAH=True`) | 64K **`1,738.9 t/s`** (`+9.1%`) | 120K **`1,480.3 t/s`** (`+10.7%`, `NIAH=True`)
  - `UD-Q4_K_XL (W4A4)`: 16K **`2,901.4 t/s`** (`+13.9%` vs v1 256K suite `2,547.9`, `NIAH=True`) | 64K **`2,281.0 t/s`** (`+12.0%`) | 120K **`1,854.2 t/s`** (`+12.4%`, `NIAH=True`)
  - `GSQ-RCO-IQ3_XXS (W4A8)`: 16K **`1,749.4 t/s`** (`+1.2%` vs v1 256K suite `1,728.5`, `NIAH=True`) | 64K **`1,514.5 t/s`** (`+1.4%`, `NIAH=True`)
- **Patch Stack Verification:** Exported `patches/ampere-prefill-v2.patch` (`32,615 B`, LF, 6 files) cleanly over the 8-patch base without altering patches 1–8. Verified all 9 patches apply cleanly on a detached sparse worktree of `4d2408eae` (`FILES=80 | NORM_LF_MISMATCH=0`).

### Full 5-Config Refreshed 256K Official Suite (9-Patch Engine, 245 W, `--mmproj`, DFlash-2, `SPARSE_PREFILL=0`)
All 5 configurations passed **25/25 NIAH**, **20/20 Vision OCR**, **15/15 strict JSON**, `235.9–239.4 W avg`, `75 C peak`, and `VRAM peak <= 23,038 MiB` (baselines preserved in `*_v1_backup.json`):

| Config | Short Avg (v1 → v2) | 16K PP (v1 → v2) | 32K PP (v1 → v2) | 64K PP (v1 → v2) | 120K PP (v1 → v2) | 240K PP (v1 → v2) | 240K TTFT (Δ) | OCR (s) | VRAM pk (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `INT4-Q4_K (W4A4)` | 178.6 → 176.2 | 2,597.6 → **2,917.4** (+12.3%) | 2,411.2 → **2,667.3** (+10.6%) | 2,089.2 → **2,301.4** (+10.2%) | 1,699.7 → **1,866.7** (+9.8%) | 1,190.0 → **1,308.9** (+10.0%) | **184.2 s** (-18.3 s) | 4/4 (2.01) | 22,895 |
| `INT4-Q4_K (W4A8)` | 179.4 → 180.9 | 1,928.4 → **2,063.8** (+7.0%) | 1,813.3 → **1,939.7** (+7.0%) | 1,594.0 → **1,735.0** (+8.8%) | 1,337.3 → **1,476.8** (+10.4%) | 1,008.8 → **1,103.1** (+9.3%) | 218.4 s (-20.3 s) | 4/4 (2.31) | 22,918 |
| `UD-Q4_K_XL (W4A4)` | 165.4 → 177.2 | 2,547.9 → **2,891.5** (+13.5%) | 2,325.6 → **2,634.2** (+13.3%) | 2,037.3 → **2,285.7** (+12.2%) | 1,649.0 → **1,858.1** (+12.7%) | 1,032.2 → **1,304.3** (+26.4%) | 185.0 s (-48.4 s) | **4/4 (1.99)** | 23,018 |
| `UD-Q4_K_XL (W4A8)` | 177.0 → **181.5** | 1,905.8 → **2,062.4** (+8.2%) | 1,788.0 → **1,937.5** (+8.4%) | 1,612.2 → **1,735.0** (+7.6%) | 1,376.4 → **1,478.3** (+7.4%) | 1,030.3 → **1,105.7** (+7.3%) | 217.9 s (-15.9 s) | 4/4 (2.27) | 23,038 |
| `GSQ-RCO-IQ3_XXS (W4A8)` | 121.0 → 117.0 | 1,728.5 → **1,747.4** (+1.1%) | 1,646.9 → **1,660.0** (+0.8%) | 1,493.3 → **1,513.4** (+1.3%) | 1,285.6 → **1,314.1** (+2.2%) | 976.2 → **1,009.6** (+3.4%) | 238.7 s (-8.2 s) | 4/4 (2.52) | **22,082** |

- **Charts & Docs Updated:** Regenerated and visually verified `assets/bench-overview.png` (`871,557 B`) and `assets/bench-rankings.png` (`427,051 B`); updated `README.md` and `README_ko.md` with the refreshed 5-config tables, Patch #9 (`patches/ampere-prefill-v2.patch`), and tuning environment variables (`GLIMMER_ATTN_W8=1`, `AMPERE_PREFILL_SO_FUSE=1`, `AMPERE_ATTN_WAVE_CHUNKS=1`).

### Follow-Up
- Pending explicit user confirmation to `git commit` and `git push` `README.md`, `README_ko.md`, `SUMMARY.md`, `assets/bench-overview.png`, `assets/bench-rankings.png`, and `patches/ampere-prefill-v2.patch` to `origin main`.


---

## `llama.cpp` Submodule Bump (`4d2408eae` -> `2fead039f`)

### Goal
Advance the pinned `ggml-org/llama.cpp` submodule from `4d2408eae12dd2c937c6ee5d3325f2fcbcd9b009` to `2fead039fe2fd66454700420662ccb7132ef6f09` (2026-12-30), rebase the 9-patch stack cleanly, rebuild `llama-server.exe` with video support (`MTMD_VIDEO=ON`), and verify runtime health.

### Changes
- Updated `versions.env` and `llama.cpp` submodule pointer to `2fead039fe2fd66454700420662ccb7132ef6f09`.
- Rebased and re-exported 4 patches (LF endings):
  - `patches/glimmer-turbo.patch` (`518,455 B`): resolved upstream context changes in `common/sampling.cpp` (preserving `fast_top_k()` / `set_logits_top_k()` alongside upstream `top_k` parameter on `set_logits`), `ggml/src/ggml-cuda/mm.cu` (kept `#include "mm-small-m.cuh"` with `dflash2.cuh`/`u4.cuh`), and `src/models/{models.h,dflash.cpp,dflash2.cpp}` (`build_layers(inp_tokens, inp_out_ids = nullptr, inp_embd = nullptr)`).
  - `patches/q4-us.patch` (`30,002 B`): updated `src/models/dflash2.cpp` `is_block` partial-logits guard to include `GGML_TYPE_Q4_US`.
  - `patches/t2-ternary-sm86.patch` (`46,842 B`): auto-merged cleanly via 3-way apply over updated `mm.cu` context.
  - `patches/iq3-u4.patch` (`327,854 B`): updated `src/models/dflash2.cpp` `is_block` partial-logits guard to include `GGML_TYPE_IQ4X_U4`.
- Unchanged patches (applied cleanly verbatim): `glimmer-w8-attn.patch`, `ampere-prefill.patch`, `prism-explicit-post.patch`, `ampere-longctx.patch`, `ampere-prefill-v2.patch`.

### Verification
- Fresh detached worktree verification at `2fead039f`: all 9 patches passed `git apply --check && git apply` sequentially with 0 errors.
- Rebuilt `llama.cpp/build-z7/bin/llama-server.exe` via Ninja + CUDA 13.2 + MSVC 19.44 (`CMAKE_CUDA_ARCHITECTURES=86`, `MTMD_VIDEO=ON`, 0 errors; OpenSSL not found in environment so HTTPS client disabled).
- `llama-server.exe --version`: `version: 1.2.0-dev (build 409, commit 2fead039f)`.
- Live smoke test (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`, `-c 8192 -ctk q8_0 -ctv q8_0`, `AMPERE_PREFILL_BITS=8`, `AMPERE_SPARSE_PREFILL=0`, `AMPERE_BLOCK_KV=1`): `/health` OK, prompt `"2 + 2 ="` returned `' 4\n2 + 2 = 4\n2 + 2 ='` (16 tokens), server exited cleanly.

---

## v2 Renewal — Phase 1: Rust Cargo Workspace & Single Binary (`v2` branch)

### Goal
- Execute Option A of the `ampere-turbo` v2 renewal on a dedicated `v2` branch: replace `serve/server.py` with a 4-crate Rust Cargo workspace compiling to a single native binary (`ampere-turbo.exe`) with 100% API/SSE/Web UI parity, native NVML telemetry, Win32 Job Object lifecycle enforcement, GGUF header inspection (`muse-glimmer` / `qwen4exp`), and an `EngineBackend` trait boundary for Phase 2 (`libllama`/`libmtmd` FFI).

### Changes
- Created branch `v2` from `main` (`a0fcedc`) and added `/target/` to `.gitignore`.
- Created workspace `Cargo.toml` and 4 crates:
  - `crates/ampere-core`: `AmpereConfig`/`ModelConfig` (forward-compatible `n_gpu_layers`, `extra_args`), pure-Rust GGUF v2/v3 header parser, `LogRing`, `RequestMonitor`, `Totals`, dynamic reasoning budget, FFmpeg detection & video request normalizer.
  - `crates/ampere-engine`: `EngineBackend` trait, `WindowsJob` (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), `HardwareSampler` (NVML primary via `nvml-wrapper`, `nvidia-smi` fallback, Windows CPU/RAM), `LlamaServerBackend` with dual stdout/stderr pipe readers and 1 Hz `/health`/`/props`/`/slots` poller.
  - `crates/ampere-server`: `axum` 0.7 router with all dashboard/API/SSE/proxy routes, `rust-embed` integration for `serve/web` (with `AMPERE_WEB_DEV_DIR` override), streaming SSE proxy with `Drop`-safe monitor finalization.
  - `crates/ampere-cli`: `ampere-turbo.exe` (`serve`, `doctor`, `models` subcommands).
- Added `build-v2.bat`, `run-v2-lazy.bat`, and `AGENTS.md`. Existing v1 `.bat` files and `serve/server.py` were left untouched.

### Verification Results
- `cargo test --workspace`: compiled with 0 errors and 0 warnings; **7/7 unit tests passed** (including real `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` header inspection).
- `cargo build --release -p ampere-cli`: succeeded (`target/release/ampere-turbo.exe`, `8,779,776` bytes).
- `ampere-turbo.exe doctor --config ampere_config.json`: exit code `0`, `telemetry: source=nvml driver=610.88 cuda=13.3`, `NVIDIA GeForce RTX 3090 (sm=8.6)`, `llama-server: OK`, `ffmpeg (video): OK`, all 4 configured GGUF headers parsed (`muse-glimmer` / `qwen35`), `doctor: no problems found`.
- `ampere-turbo.exe models --config ampere_config.json`: exit code `0`.
- Live E2E test (`127.0.0.1:18080`, backend `18081`, `--lazy`, isolated `--totals-file` in `%TEMP%`):
  - HTTP 200 on `/`, `/web/app.js`, `/api-monitor`, `/health`, `/v1/models`, `/metrics`, `/props`, `/api/logs`, `/api/monitor`.
  - `/metrics` reported live NVML telemetry (`source=nvml`, `NVIDIA GeForce RTX 3090`, `mem_total=25769803776`).
  - `/api/state/stream` and `/api/logs/stream` emitted valid SSE frames.
  - Loaded `loyal-6gb-chips-q8` via `POST /v1/load`; non-streaming chat returned `4` (`completion_tokens=2`), streaming chat returned HTTP 200 with `[DONE]`, `/api/monitor` captured 2/2 completed records (`in_flight=0`).
  - Forced termination (`Stop-Process -Force`) left `remaining_llama_server=0`, `remaining_ampere_turbo=0`, VRAM `1301 MiB` (Win32 Job Object cleanup verified).

### Next Steps
- Phase 2: Extract custom CUDA kernels from `patches/` into `kernels/sm86/`, build `ampere-ffi` direct `libllama`/`libmtmd` bindings, implement lazy `mmproj` vision loading, and add Glimmer `EOM Guard`.
- Phase 3: Integrate `W4A8` 1-shot INT8 unpack + `cuBLAS INT8` prefill, GPU Top-K / 1-pass argmax, and DFlash-2 `SVD512` shortlist LM-head with `spill 0 B` audits.


---

## Ampere Turbo v2 Renewal — Phase 2 & Phase 3 (Branch: `v2`)

### Goal
Complete Phase 2 (kernel extraction, strict `cuobjdump` spill audit, in-process C ABI bridge `ampere-bridge.dll` + `crates/ampere-ffi`, lazy `mmproj` vision loading, Glimmer `EOM Guard`) and Phase 3 (`iq3u4.cu` 0 B spill remediation, `ModelFamily` / `RecommendedProfile` metadata, `ampere-turbo bench` CLI, unified `build-v2.bat`).

### Changes Implemented
1. **Kernel Extraction & Audit Gate (`kernels/sm86/`, `tools/audit-ptxas.ps1`):**
   - Moved 6 standalone Ampere CUDA kernel files (`iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, `t2.{cu,cuh}`) from `llama.cpp/ggml/src/ggml-cuda/` into `kernels/sm86/`.
   - Added `-DAMPERE_KERNELS_DIR` hook in `llama.cpp/ggml/src/ggml-cuda/CMakeLists.txt` and fixed 2 `"ggml-cuda/..."` include lines in `ggml-cuda.cu`.
   - Added `tools/audit-ptxas.ps1` (case-sensitive `-cmatch "iq3u4|ampere_sparse|[0-9]+t2_"`, `-Strict` exits non-zero on any `STACK > 0` or `LOCAL > 0`).
2. **Lazy `mmproj` & Glimmer `EOM Guard` (`llama.cpp/tools/server/server-context.{h,cpp}`):**
   - Deferred `mtmd_init_from_file()` when `AMPERE_LAZY_MMPROJ` is enabled (saving VRAM on text-only workloads and accelerating startup), storing `lazy_media_marker` safely and populating `mtmd_cap` from `mtmd_get_cap_from_file()` (`inp_vision`/`inp_audio`).
   - Added `ensure_mmproj_loaded()`, `unload_mmproj()`, `is_mmproj_loaded()`, `has_lazy_mmproj()`, and automatic on-demand load trigger inside `server_routes::handle_completions_impl`.
   - Added Glimmer `EOM Guard` (`AMPERE_GLIMMER_EOM_GUARD`, default enabled for models with `<|eom|>` + `<|eot|>`, capped at `AMPERE_GLIMMER_EOM_GUARD_MAX=6`) converting premature `<|eot|>` inside `to=self`/`to=commentary` into `<|eom|>` before `process_token()` on both single-token and speculative decode paths.
3. **In-Process FFI Bridge (`crates/ampere-ffi/`, `crates/ampere-engine/`, `crates/ampere-server/`):**
   - Added `crates/ampere-ffi/bridge/ampere_bridge.{h,cpp}` exporting C ABI v2 over `server_context` + `server_routes` + `llama-common` + `mtmd` (linked with `cpp-httplib` into `ampere-bridge.dll` via `-DAMPERE_BRIDGE_DIR`).
   - Added `ampere_bridge_set_env` (`_putenv_s` on Windows) after live E2E caught that Rust `std::env::set_var` does not update the MSVC `ucrtbase.dll` `_environ` cache read by `std::getenv()` inside `ampere-bridge.dll` / `ggml-cuda.dll`.
   - Added `InProcessBackend` (`--backend auto|inproc|proc`), extracted shared `crates/ampere-engine/src/args.rs`, replaced direct `reqwest` forwarding in `ampere-server/src/routes.rs` with `EngineBackend::forward_request`, and added `GET /api/mmproj/status`, `POST /api/mmproj/load`, and `POST /api/mmproj/unload`.
4. **Register Spill Remediation (`kernels/sm86/iq3u4.cu`):**
   - Updated `__launch_bounds__(..., 1)` on the 7 spilling kernel definitions (`iq3u4_decode_kernel`, `iq3u4_decode_hetero_kernel`, `iq3u4_decode_swiglu_rt_kernel`, `iq3u4_decode_p256_kernel`, `iq3u4_decode_p256_hetero_kernel`, `iq3u4_decode_p256_swiglu_rt_kernel`, `iq3u4_prefill_single_kernel`), reducing register spills from **15 kernels (STACK 8–24 B)** to **0 kernels (0 B STACK/LOCAL spill)**.
5. **Model Profiles & Bench CLI (`crates/ampere-core/`, `crates/ampere-cli/`, `build-v2.bat`, `run-v2-lazy.bat`):**
   - Added `ModelFamily` / `RecommendedProfile` (`muse-glimmer`, `qwen4-moe`, `qwen-moe`, `dense`) and extra GGUF metadata keys (`expert_used_count`, `head_count`, `head_count_kv`, `embedding_length`).
   - Added `lazy_mmproj`, `eom_guard`, `backend`, and `resolve_bridge_dll()` to `AmpereConfig` / `ModelConfig`.
   - Added `ampere-turbo bench` CLI subcommand and updated `doctor`, `models`, `build-v2.bat` (build + strict spill audit + Rust release), and `run-v2-lazy.bat`.

### Verification Results (RTX 3090, 245 W, CUDA 13.2, `v2` branch)
- **Build & Spill Audit (`build-v2.bat`):** exit `0`.
  - `ampere-bridge.dll`, `llama-server-impl.dll`, `llama-server.exe`, `ggml-cuda.dll` linked cleanly.
  - `tools/audit-ptxas.ps1 -Strict`: **379/379** `iq3u4|ampere_sparse|[0-9]+t2_` kernels, `Max REG: 255`, `Max SHARED: 33024 B`, **`Spill count: 0` (was 15)**.
  - `target\release\ampere-turbo.exe` built cleanly with 0 warnings.
- **Unit Tests (`cargo test --workspace`):** exit `0`, **9/9 PASS** (`ampere_core` 8/8, `ampere_ffi` 1/1 loading `ampere-bridge.dll` ABI v2).
- **CLI Diagnostics:** `doctor` exit `0` (`ampere-bridge: OK (ABI v2)`, `kernels/sm86: 6 file(s)`, `ffmpeg (video): OK`, 4/4 GGUF models parsed, `no problems found`); `models` exit `0`.
- **Live In-Process E2E (`--lazy --backend inproc`, `muse-glimmer-1.5-ampere-turbo-iq3-xxs` + DFlash-2 + `mmproj` + LoRA):**
  - `llama-server.exe` process count: **`0`** throughout load, inference, and shutdown.
  - `/v1/status`: `backend_mode: "inproc"`, `mmproj: { lazy: true, loaded: false }`, `eom_guard: { enabled: true, triggers: 0 }`.
  - Idle VRAM: `1,325 MiB` | Loaded (lazy `mmproj` off): **`18,038 MiB`** (down from `21,538 MiB` eager; **`3,940 MiB` saved vs. loaded `21,978 MiB`**).
  - Non-streaming chat: `"4"` (exact). Streaming chat: `HTTP 200`, `HAS_DONE=True`.
  - `POST /api/mmproj/load` -> `loaded: true`, VRAM `21,978 MiB` (`+3,940 MiB`).
  - `POST /api/mmproj/unload` -> `loaded: false`, VRAM `18,478 MiB` (**`3,500 MiB` reclaimed**).
  - Cleanup: `0` stray `llama-server` or `ampere-turbo` processes.
- **Built-in `ampere-turbo bench` (`inproc`, `W4A8`, `lazy_mmproj=true`, `eom_guard=true`, LoRA active):**
  - `512`-target (`793` actual tokens): load `12,187.4 ms`, PP **`1,260.3 t/s`**, TG **`236.6 t/s`** (`57/106` draft accepted), wall `900.4 ms`.
  - `2048`-target (`2,718` actual tokens): load `12,325.4 ms`, PP **`1,642.4 t/s`**, TG **`233.9 t/s`** (`57/114` draft accepted), wall `1,932.3 ms`.

### Follow-Up
- Add a local `Qwen4-35B-A3B` GGUF benchmark once the model file is available in `C:\LLM\llama.cpp\models\`.
- Add an automated multimodal image/video E2E test confirming first-request auto-loading of deferred `mmproj`.
- Optionally add `--quiet` flag to `ampere-turbo bench` to suppress verbose `create_tensor` engine logs during CLI benchmark runs.


---

## Option A — Lossless `W4A8` Prefill Boost (Fused Rank-1 LoRA Prefill + `ubatch` A/B)

### Root Cause
In `ampere-turbo` v2 (`8ed01da`), `OpenUncensored-LoRA` (rank-1 adapters across all 52 layers of `attn_output` and `ffn_down`, ~30% of prefill compute) bypassed the fast `ampere_prefill_mul_mat` (`u4.cu`), `so_plan_weights_prefill` (`smallops.cu`), and `iq3u4_q4u_prefill_kernel` (`kernels/sm86/iq3u4.cu`) paths due to `!plan.lora_a` guards, falling back to 12-bit decode / legacy `W8A8` kernels. Additionally, `iq3u4.cu::ampere_iq3_prefill_planes()` only checked `AMPERE_IQ3_PREFILL_BITS` and ignored `AMPERE_PREFILL_BITS`, causing `GSQ-RCO-IQ3_XXS` to run `W4A4` even when `prefill_bits: 8` was configured.

### Changes Implemented
1. **`llama.cpp/ggml/src/ggml-cuda/u4-kernels.cuh` & `u4.cu`:**
   - Added `bool lora = false` template parameter plus `lora_b` / `lora_scale` epilogue `fmaf` fusion to `ampere_prefill_mul_mat<P, swiglu, has_s, lora>`, accumulating `sh[c].la[t]` in-register.
   - Forwarded `plan.lora_a` in `ampere_prefill_run<P>` and relaxed `u4_run` guard to `(!plan.lora_a || !plan.swiglu)`.
   - Changed `ggml_cuda_u4_prefill_planes()` / `ggml_cuda_u4_prefill_min_n()` from cached `static const` to live `getenv()` lookups for dynamic in-process model switching.
2. **`llama.cpp/ggml/src/ggml-cuda/smallops.cu`:**
   - Relaxed `so_plan_weights_prefill` guard to `(plan.lora_a != nullptr && plan.swiglu)`.
   - Passed `plan.lora_a` into `smallops_attn_combine_u4<1|2>` (fusing `FlashAttention + gate + quantize + LoRA A-dot + ampere_prefill_mul_mat + LoRA B-epilogue` across all 52 `attn_output` layers).
   - Guarded `so_fuse_norms` with `!plan.lora_a`.
3. **`kernels/sm86/iq3u4.cu` & `crates/ampere-engine/src/args.rs`:**
   - Added `lora_a` to `iq3u4_quantize_u4_kernel<T, P>` and `bool lora = false` + `lora_b` / `lora_scale` epilogue fusion to `iq3u4_q4u_prefill_kernel<P, swiglu, lora>`.
   - Relaxed `iq3u4_run_plan` to allow single-matrix non-mode-10 rank-1 LoRA projections on the `s4` prefill path.
   - Unified `ampere_iq3_prefill_planes()` / `ampere_iq3_prefill_min_n()` to fall back to `AMPERE_PREFILL_BITS` / `AMPERE_PREFILL_MIN_N` (live `getenv()`), and exported `AMPERE_IQ3_PREFILL_BITS` / `AMPERE_IQ3_PREFILL_MIN_N` from `args.rs`.

### Verification Results (RTX 3090, 245 W, `inproc`, `W4A8`, Dense Attention, LoRA ON)
- **Build & Strict Spill Audit:** `build-v2.bat` exit `0`; `tools/audit-ptxas.ps1 -Strict` reports **381/381** `iq3u4|ampere_sparse|[0-9]+t2_` kernels with **0 spills**, and targeted audit on `ampere_prefill_mul_mat|iq3u4_q4u_prefill_kernel` reports **18/18 kernels, Max REG 229, 0 B STACK/LOCAL spill**.
- **Unit Tests:** `cargo test --workspace` exit `0` (**9/9 PASS**, 0 warnings).
- **15,168-Token Prompt Comparison (Identical `synthetic_prompt(12000)`, `gt=128`, `0%` GPU idle):**
  - `INT4-Q4_K (W4A8, ub=1024, LoRA ON)`: `1,787.9` → **`2,029.8 t/s`** (**`+13.5%`**, wall `9,087.1` → **`8,175.4 ms`**) | TG `188.3 t/s` (`+54.2%` vs. `Basalt-Ampere` `122.1 t/s`; PP **`+10.1%`** vs. `Basalt-Ampere` `1,844.2 t/s`).
  - `UD-Q4_K_XL (W4A8, ub=1024, LoRA ON)`: `1,790.0` → **`1,963.2 t/s`** (**`+9.7%`**, wall `9,082.7` → **`8,381.6 ms`**) | TG `205.3 t/s` (`+68.1%` vs. `Basalt-Ampere`; PP **`+6.5%`** vs. `Basalt-Ampere`).
  - `GSQ-RCO-IQ3_XXS (genuine W4A8, ub=1024/2048, LoRA ON)`: **`1,680.0 t/s`** (`ub=1024`, 4% bg util) / **`1,761.4 t/s`** (`ub=2048`, 0% bg util, TG `174.9 t/s`, `+43.2%` vs. `Basalt-Ampere` decode).
- **`ubatch=2048` A/B Decision (kept `ubatch=1024` in `ampere_config.json`):**
  - `ub=2048` regressed `UD` (`1,963.2` → `1,813.9 t/s`, `-7.6%`) and `INT4` (`2,029.8` → `1,853.4 t/s`, `-8.7%`) and raised `UD` VRAM with `mmproj` loaded to `23,926 MiB` (only ~650 MiB headroom on 24 GiB). Default `ubatch=1024` is retained for safety and optimal `W4A8` throughput.
- **LoRA Zero-Overhead Check (back-to-back A/B, same transient load):** `UD` LoRA ON `1,725.3 t/s` vs. no-LoRA `1,636.2 t/s`; `IQ3` LoRA ON `1,682.4 t/s` vs. no-LoRA `1,580.5 t/s` (fallback overhead completely eliminated).
- **Greedy Output Parity (`UD-Q4_K_XL`, `inproc`, `temp=0`, LoRA ON):** Coherent, exact English response with zero artifacts or NaNs.
- **Optional `W4A4` Reference (measured at `0%` GPU idle):** `UD W4A4 ub=1024` **`2,366.7 t/s`** | `UD W4A4 ub=2048` **`2,551.9 t/s`** | `IQ3 W4A4 ub=2048` **`2,290.6 t/s`**.


---

## Full 256K Suite: `Ampere Turbo v2` (`21d851a`) vs. `Basalt-Ampere v0.12.0`

- **Conditions:** Single RTX 3090 (24 GB, `sm_86`, 245 W PL, CUDA 13.2, Windows 11 x64), 256K context, `temp=0.0`, `seed=42`, `cache_n=0`, 5 short workloads + 4-target Vision OCR + 5-point cold NIAH ladder (16K–240K).
- **Results JSON:** `C:\LLM\benchmark-results\benchmark_v2_vs_basalt\results\*.json`.
- **Charts regenerated:** `assets/bench-overview.png` (`858,107 B`), `assets/bench-rankings.png` (`442,583 B`).

| Engine / Model | Load (s) | Short Avg (t/s) | 16K PP / Dec | 32K PP / Dec | 64K PP / Dec | 120K PP / Dec | 240K PP / Dec | OCR (s) | VRAM Load / Peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2 INT4-Q4_K (W4A4)` | 14.41 | 165.8 | 2,776.6 / 209.1 | 2,557.1 / 334.7 | 2,222.1 / 296.3 | 1,815.6 / 124.2 | 1,273.4 / 132.2 | 4/4 (3.77) | 19.03 / 22.53 |
| `v2 INT4-Q4_K (W4A8)` | 13.43 | 168.4 | 2,064.3 / 282.0 | 1,937.2 / 278.8 | 1,737.4 / 266.1 | 1,482.6 / 152.2 | 1,107.4 / 132.9 | 4/4 (3.94) | 19.05 / 22.55 |
| `v2 UD-Q4_K_XL (W4A4)` | 14.35 | 168.0 | 2,758.6 / 305.1 | 2,526.1 / 282.2 | 2,200.6 / 271.0 | 1,802.6 / 142.4 | 1,277.8 / 122.3 | 4/4 (6.33) | 19.14 / 22.63 |
| `v2 UD-Q4_K_XL (W4A8)` | 12.43 | 169.0 | 1,999.9 / 327.7 | 1,892.0 / 283.9 | 1,695.0 / 389.9 | 1,448.0 / 146.9 | 1,075.9 / 124.4 | 4/4 (3.52) | 19.15 / 22.63 |
| `v2 GSQ-RCO-IQ3_XXS (W4A8)` | 14.71 | 122.2 | 1,738.2 / 255.1 | 1,646.2 / 229.0 | 1,502.6 / 250.5 | 1,296.8 / 86.1 | 1,003.1 / 83.9 | 4/4 (7.81) | 17.62 / 21.70 |
| `Basalt-Ampere (NVFP4)` | 7.46 | 101.1 | 1,811.0 / 112.0 | 1,752.7 / 149.4 | 1,634.2 / 138.5 | 1,460.2 / 133.8 | 1,102.5 / 98.6 | 4/4 (3.58) | 18.93 / 20.76 |

- **Verification:** `30/30` Cold-Prefix NIAH PASS, `24/24` Vision OCR PASS, `18/18` strict JSON PASS, Lazy `mmproj` auto-load + unload verified across all 5 `v2` configs (reclaiming ~3.2–3.6 GiB before the context ladder). Note: `Basalt-Ampere` RAM RSS was not included because `WorkingSet64` on the `basalt.exe` parent wrapper (`0.2 GiB`) excludes its child worker process.


---

## Promote `v2` as Canonical `main` (Tag `v1.0`, Export `patches/ampere-v2.patch`)

### Goal
Finalize the `v2` promotion onto `main` after PR #1 (`15725aa`) by archiving v1 at tag `v1.0`, exporting the missing `llama.cpp` v2 diff as `patches/ampere-v2.patch` for reproducible clean builds, aligning configuration templates and documentation to `main = v2`, and removing the merged `v2` branch.

### Changes
- Created annotated archive tag `v1.0` at `a0fcedc86abb38b3918bdf720c243b59d0f237ff`, fast-forwarded local `main` to `origin/main` (`15725aa`), and deleted local `v2` branch (`9240c40`).
- Exported `patches/ampere-v2.patch` (`305,170 B`, LF, UTF-8 no BOM, `14 files changed, 322 insertions(+), 5686 deletions(-)`):
  - Deleted 6 duplicated extracted kernel files from `ggml/src/ggml-cuda/` (`iq3u4.{cu,cuh}`, `ampere-sparse-attn.{cu,cuh}`, `t2.{cu,cuh}` — now owned by `kernels/sm86/`).
  - Captured v2 modifications across 8 files (`ggml/src/ggml-cuda/CMakeLists.txt`, `ggml-cuda.cu`, `smallops.cu`, `u4-kernels.cuh`, `u4.cu`, `tools/server/CMakeLists.txt`, `server-context.h`, `server-context.cpp`).
- Updated `ampere_config.example.json` (added `"backend": "auto"`, `"lazy_mmproj": true`, `"eom_guard": true`, and the `iq3-xxs` preset).
- Aligned `README.md`, `README_ko.md`, and `AGENTS.md` to `main = v2` (`2fead039f`, 10-patch stack, `build-v2.bat`, `run-v2-lazy.bat`, `381/381` kernels at `0 B` spill, `ampere-turbo.exe` dashboard/CLI with legacy `serve/server.py` fallback, and updated repository tree).

### Verification
- Clean detached worktree verification at `2fead039fe2fd66454700420662ccb7132ef6f09`: all 10 patches applied sequentially with exit `0`; `EXTRACTED_KERNELS_IN_WT=0`; LF-normalized SHA256 check across `77` non-build modified/untracked files reported `MISMATCH=0`.
- Local `llama.cpp` working tree and `build-z7` left untouched; `ampere_config.json` and `run-dashboard-tailscale.bat` excluded.
- `cargo test --workspace`, JSON validation, README image-link audit, and remote push (`main`, `v1.0`, delete `origin/v2`) verified immediately before closing.


---

## HTTP 413 Body Limit Fix, Dashboard Model Picker Width, and Local Tailscale Launchers

### Goal
- Fix HTTP `413 Failed to buffer the request body: length limit exceeded` encountered in `pi` agent on large contexts/tool histories.
- Stop long model IDs from truncating with ellipses in the web dashboard model selector popover.
- Provide Tailscale-only local launchers for `ampere-turbo.exe` while preventing any Tailscale/IP/secret files from entering Git.
- Sync `pi` agent `models.json` to current configured models without `v2` labels and remove legacy `glimmer-turbo` providers.

### Changes
- **`crates/ampere-server/src/routes.rs`**: Added `pub const MAX_REQUEST_BODY_BYTES: usize = 256 * 1024 * 1024;` and applied `.layer(DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES))` on `build_router()`. Added unit test `routes::tests::accepts_large_4mib_request_body_without_413`.
- **`serve/web/app.css`**: Updated `.pp.mdl` (`width: max-content; min-width: 320px; max-width: min(640px, calc(calc(100 * var(--vw)) - 24px))`), `.pp .mi.md` (`width: auto`), and `.pp .mi.md .tx > .nm` / `.nm > span` (`overflow: visible; text-overflow: clip; white-space: normal; overflow-wrap: anywhere;`).
- **`.gitignore`**: Added `run-v2*-tailscale.bat` and `*-tailscale.bat`.
- **Local-only untracked launchers** (gitignored, bound strictly to `tailscale ip -4`): `run-v2-tailscale.bat` and `run-v2-lazy-tailscale.bat`.
- **External `pi` agent config**: Removed `glimmer-turbo-tailscale` and refreshed `ampere-turbo-local` and `ampere-turbo-tailscale` with all 4 models from local `ampere_config.json`.

### Verification
- `cargo test --workspace`: **10/10 PASS** (0 failures, 0 warnings).
- `cargo build --release -p ampere-cli`: exit `0` (`target/release/ampere-turbo.exe` rebuilt with embedded CSS and 256 MiB body limit).
- Live E2E (`127.0.0.1:18089`, `--lazy --backend auto`): `GET /health` `200`, `GET /web/app.css` contains updated `.pp.mdl`/`.nm` rules, `GET /v1/models` matches all 4 `pi` agent model IDs, `4,194,401 B` `POST /v1/chat/completions` returned `503` (not `413`), `STRAY_PROCS=0`.
- Leak audit across all tracked and untracked-non-ignored files: `0` Tailscale IPs, `0` `.ts.net` hosts, `0` LAN IPs, `0` user home paths, `0` tokens/keys; all `*-tailscale.bat` files verified ignored by `.gitignore`.
- Changes remain local (not committed or pushed).


---

## Thinking Loop & Codeblock Breaker (`thinking_loop_tokens=256`, `thinking_max_codeblocks=8`)

### Goal
Port `Basalt-Ampere`-style thinking-only loop and fenced-codeblock breakers into `ampere-turbo`, adding 2–64-token periodic cycle detection alongside single-token repetition detection, with default `thinking_loop_tokens = 256` and `thinking_max_codeblocks = 8`.

### Changes
- **`llama.cpp/common/reasoning-budget.{h,cpp}`**: Added `common_reasoning_budget_set_loop_guard()`, `common_reasoning_budget_get_guard_stats()`, `common_reasoning_budget_reset_guard_stats()`, and `common_reasoning_budget_feed_codeblock_piece()`. Inside `REASONING_BUDGET_COUNTING` only (answers untouched), detects single-token repeats, 2–64-token periodic cycles across `loop_tokens`, and completed line-start fenced markdown code blocks (` ``` `). Forces UTF-8-safe close (`REASONING_BUDGET_WAITING_UTF8` -> `REASONING_BUDGET_FORCING`), falling back to `end_seqs.front()` when `forced_tokens` is empty.
- **`llama.cpp/common/sampling.cpp`**: Added live `getenv()` lookup for `AMPERE_THINKING_LOOP_TOKENS` (default `256`) and `AMPERE_THINKING_MAX_CODEBLOCKS` (default `8`), arming `rbudget` even when `reasoning_budget_tokens < 0` if either guard is active.
- **`llama.cpp/tests/test-reasoning-budget.cpp`**: Added 5 unit tests covering single-token loop, periodic cycle (`p=4`), answer-phase no-op (`DONE`), inline/unclosed fences vs 2 completed fences, and empty `forced_tokens` fallback.
- **`crates/ampere-ffi/bridge/ampere_bridge.{h,cpp}` & `crates/ampere-ffi/src/lib.rs`**: Exported `ampere_engine_thinking_guard_stats` and reset stats in `ampere_engine_create`.
- **`crates/ampere-core/src/config.rs`, `ampere-engine/src/{args,backend,inproc,llama_proc}.rs`, `ampere-server/src/routes.rs`, `ampere-cli/src/main.rs`**: Added `thinking_loop_tokens` (`256`) and `thinking_max_codeblocks` (`8`) config fields, live env propagation, `/v1/status` `thinking_guard` telemetry, `GUARD` column in `ampere-turbo models`, and config default unit test.
- **`ampere_config.json` & `ampere_config.example.json`**: Set explicit `"thinking_loop_tokens": 256` and `"thinking_max_codeblocks": 8` on all model entries (UTF-8 no BOM).
- **`patches/ampere-v2.patch`**: Re-exported (`326,288 B`, LF, no BOM, `18 files changed, 692 insertions(+), 5691 deletions(-)`).
- **`README.md`, `README_ko.md`, `AGENTS.md`**: Documented the thinking guard features, patch #10 update, and env vars.

### Verification
- `build-v2.bat`: exit `0`; `audit-ptxas.ps1 -Strict`: **381/381** `sm_86` kernels, `Max REG: 255`, `Spill count: 0`.
- C++ `test-reasoning-budget.cpp`: **17/17 PASS** + UTF-8 boundary detection OK.
- `cargo test --workspace`: **11/11 PASS** (0 warnings).
- Live `inproc` DFlash-2 E2E (`muse-glimmer-1.5-int4`, port `18089`):
  - Normal `256/8`: `17 * 23` -> `'391'`, `finish=stop`, `loop_triggers=0`, `codeblock_triggers=0`.
  - Trigger `256/1`: logged `[ampere-thinking-guard] triggered (reason=codeblocks, completed=1, limit=1) -> closing thinking block`, emitted clean final answer `'Both bubble sort and insertion sort are O(n²), but insertion sort is generally faster on nearly sorted data.'`, `codeblock_triggers=1`.
- Clean 10-patch detached worktree apply (`2fead039fe2fd66454700420662ccb7132ef6f09`): **10/10 OK**, `EXTRACTED_KERNELS_IN_WT=0`, `FILES_COMPARED=80`, `MISMATCH=0`.
- Changes remain local (not committed or pushed).

---

## 280 W Zero-Loss Acceleration Pass (`W4A8` Occupancy & Coalesced Epilogue, `P=2` Spill Elimination)

### Goal
Maximize stock GGUF `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`Q4_U`) and `Muse-Glimmer-1.5-30B-UD-Q4_K_XL` (`Q4_US`) prefill and decode throughput at `280 W` on RTX 3090 (`sm_86`) with zero weight quantization loss, `0 B` register spills, `0 MiB` permanent VRAM increase, and full LoRA + DFlash-2 + `thinking_guard` + `EOM Guard` preservation.

### Experiments & Root-Cause Findings
1. **Direct-Read `mma.sync.m16n8k32.s8.s8` (`u4-prefill-s8.cuh`, `S8 v3`) — Evaluated & Reverted:**
   - Achieved `215.2 TOPS` (`MT=128`) / `202.4 TOPS` (`MT=64`) standalone on `FFN_GU M=2048` (`0 B` spill, `REG:128` for `MT=64`, `REG:240–242` for `MT=128`) and exceeded legacy `W4A8` accuracy (`INT4`: `64/64`, `dl=0.00130` vs `0.00157`; `UD-Q4`: `64/64`, `dl=0.00123` vs `0.00209`).
   - E2E 16K prefill (`280 W`, `ub=2048`) regressed heavily against native fused `W4A8`: `INT4` `1,151.4` vs `1,830.4 t/s` (`8K` `1,539.3` vs `2,563.4 t/s`); `UD-Q4` `1,444.3` vs `1,637.3 t/s` (`8K` `1,994.7` vs `2,106.7 t/s`).
   - Root cause (confirmed via `LPROF=3`, SASS inspection, and GPU telemetry `ub=512` vs `2048`): `S8` was compute/issue-bound (`1,228.4` vs `1,242.1 t/s`) due to per-128 metadata/dequant SASS overhead (`278 IMAD / 132 FFMA / 68 FMUL / 68 I2FP`) plus un-fused Gate+Up DRAM round-trips (`~25.5 GB/chunk`), whereas native `W4A8` shares the same `284 TOPS` hardware peak with zero unpack instructions and 1-pass fused SwiGLU. Reverted cleanly.
2. **Adopted Native Fused `W4A8` Prefill Upgrades (`u4.cu`, `u4-kernels.cuh`):**
   - Added `cudaFuncAttributePreferredSharedMemoryCarveout = 100` to `ampere_prefill_launch_kernel` and `ampere_prefill_launch_nt2`, raising per-SM shared memory from `64 KiB` to `100 KiB` so `P=2` kernels (`33.5 KiB/CTA`) run at `2 CTAs/SM`.
   - Added a bank-conflict-free `[64][132]` FP32 SMEM staging tile (`33,792 B <= 34,304 B`, `0 B` extra SMEM) for 100% coalesced `float4` global stores in `ampere_prefill_mul_mat` (`P >= 2 && !lora`) and `ampere_prefill_mul_mat_nt2` (`P >= 2`). Keeping the scalar epilogue for `lora=true` eliminated an 8 B stack spill on `has_s=false` and kept both `has_s=false/true` at `REG:128, STACK:0` (`2 CTAs/SM`).
   - Evaluated `__launch_bounds__(256, 2)` on `swiglu=true` -> spilled `STACK:256/264`; reverted to `__launch_bounds__(256)` (`REG:225–231, STACK:0`).
   - No-DFlash `-c 32768` A/B (`280 W`, `ub=2048`, LoRA ON): `UD-Q4` `pp16k 1,637.3 -> 1,790.3 t/s` (`log16k 1,867.5 -> 2,072.6 t/s`, `+11.0%`), `log8k 2,106.7 -> 2,461.8 t/s` (`+16.9%`), `vs12 = 64/64 (100.0%) dl=0.00209`; `INT4` `log8k 2,570.2 t/s`, `log16k 2,069.8 t/s`, `vs12 = 64/64 (100.0%) dl=0.00157`.
   - Kept `AMPERE_PREFILL_NT2` auto-default = `has_s` and `ubatch = 2048` (`ub=4096` regressed 16K: `INT4 1,657.5`, `UD-Q4 1,575.5 t/s`).
3. **Decode Spill Elimination & Tuning (`u4.cu`):**
   - Eliminated 3 hidden spills in `u4_mul_mat<P=2, ncg=4, swiglu=true>` (`REG:255 STACK:8/32`) by switching `P=2, ncg=4, swiglu=true` to `(nt=2, nw=2, nv=2)` (`ncol > 32`) and `(nt=2, nw=2, nv=1)` (`ncol <= 32`).
   - A/B tested `AMPERE_U4_DRAFT_BITS=12` vs `8`: `12` won (`INT4` `111.4/140.7 step=29.58ms` vs `110.7/141.3 step=29.65ms`; `UD-Q4` `119.9/144.2 step=27.88ms` vs `118.5/138.1 step=28.56ms`). Kept default `12`.
   - A/B tested `ncg=2` `u4_select<2>` layouts (`SEL=0` original vs `SEL=1 (2,4)` vs `SEL=2 (4,4)/(2,4)/(4,2)`): `SEL=0` won decisively (`INT4` `step=27.83ms` vs `28.91/29.30ms`; `UD-Q4` `step=29.29ms` vs `31.36/32.61ms`). Removed temporary selector env var.

### Verification Results (`280 W` Clean Before vs After, `-c 81920`, DFlash-2 + LoRA, `SPEC_TREE_N=32`, `ub=2048`)
- **Build & Spill Audits:** `build-v2.bat` exit `0`; `audit-ptxas.ps1 -Strict`: **381/381** `0 B` spill; explicit `cuobjdump --dump-resource-usage` across all 14 `ampere_prefill_mul_mat*` + all 32 `u4_mul_matILi2*`: **`TOTAL=46 SPILLS=0`**.
- **Tests:** `cargo test --workspace`: **11/11 PASS**; `test-reasoning-budget.cpp`: **17/17 PASS** + UTF-8 boundary OK.
- **`INT4-Q4_K`:** `load 12.01 -> 11.63 s` | `PP16K 1,597.0 -> 1,620.4 t/s` (`log8k 2,277.4`, `log16k 1,888.7 t/s`) | `PP64K 1,452.2 t/s` | `CODE512 107.0 t/s` | `JSON384 125.5 -> 143.7 t/s` (`+14.5%`) | `LPROF2 step 30.31 -> 29.52 ms`, `tgt 25.49 -> 25.02 ms`, `dft 3.19 ms` | `V8 vs AR 96/96 (100.0%) dl=0.00100` | `64K NIAH PASS` (`'BLUE-FALCON-74921'`).
- **`UD-Q4_K_XL`:** `load 14.34 -> 10.83 s` (`-24.5%`) | `PP16K 1,460.7 -> 1,582.0 t/s` (`+8.3%`, `log8k 2,185.0`, `log16k 1,830.4 t/s`) | `PP64K 1,433.8 -> 1,434.8 t/s` | `CODE512 108.6 t/s` | `JSON384 141.5 t/s` | `LPROF2 step 29.08 ms`, `tgt 24.61 ms`, `dft 3.26 ms` | `V8 vs AR 96/96 (100.0%) dl=0.00148` | `64K NIAH PASS` (`'BLUE-FALCON-74921'`).
- **Live `ampere-turbo.exe` (`inproc`, `262K`):** exact `'391'` (`241.2 t/s`), `20,731 / 24,576 MiB`, `thinking_guard: {loop_tokens: 256, max_codeblocks: 8}`, `eom_guard.enabled: true`.
- **Patch Export:** Re-exported `patches/ampere-v2.patch` (`367,252 B`, LF, UTF-8 no BOM, 23 files). Clean 10-patch detached worktree apply over `2fead039fe2fd66454700420662ccb7132ef6f09`: **`FILES_COMPARED=80 MISMATCH=0`**.
- Changes remain local (not committed or pushed).

---

## Option A Dedicated Tile Redesign (`u4_verify16_kernel` + `SPEC_TREE_N=16`, LoRA ON, `280 W`)

### Goal
Redesign the prefill `SwiGLU` tile and decode `M <= 16` (`P=2, ncg=2`) verify kernel on RTX 3090 (`280 W`, zero weight quantization loss, LoRA ON, DFlash-2 `--spec-type draft-dflash --spec-draft-n-max 15`, `0 B` register spills, `0 MiB` permanent VRAM increase).

### Key Diagnostics & Experiments
1. **Corrected Benchmark Flag & Roofline Diagnosis:**
   - Earlier decode script omitted `--spec-type draft-dflash --spec-draft-n-max 15` (fell back to `n_max=3`, capping decode at `107–144 t/s`). With real `ampere-turbo` flags (`n_max=15`, LoRA ON): `INT4` `CODE 168.9 / JSON 206.0 / MATH 302.2 t/s` (`ml=3.87/5.25/7.10`); LoRA OFF: `CODE 159.6 / JSON 256.0 / MATH 333.2 t/s` (`ml=3.84/5.80/7.51`).
   - Verified `DS_SM86` (`Muse 3.8bpw`, `290 W`) runs `27.15–28.60 ms/step` (near parity with `ampere-turbo`); `405–498 t/s` on Thinking ON stems from higher `mean len` (`11–14`), whereas OpenUncensored LoRA drift lowers DFlash-2 acceptance by `10–20%`.
   - `LPROF=3` decode breakdown (`INT4`, `23.5 ms` verify): `SwiGLU` `11.81 ms` (`50.2%`), `ffn_down + LoRA` `6.19 ms` (`26.3%`), `QKV` `2.49 ms`, `attn_out + LoRA` `3.20 ms`, `drafter` `3.01 ms`.
2. **Prefill `ampere_prefill_swiglu_2d` (`4x2`, `64x64`) — Evaluated & Reverted:**
   - With sequential Gate/Up loading + `__launch_bounds__(256, 2)`, hit `REG:127/128 STACK:0` (`2 CTAs/SM`) and bit-identical accuracy (`INT4: 64/64 dl=0.00068`; `UD-Q4: 64/64 dl=0.00133`).
   - Regressed prefill vs `8x1` (`128x64`): `INT4 1,803.6 -> 1,081.3 t/s` (`8K 2,401.9 -> 1,744.8`), `UD-Q4 1,635.4 -> 1,454.8 t/s` (`8K 2,250.1 -> 1,945.2`) due to doubled `grid.y` (`156 -> 312`), doubled activation `cp.async` traffic, and serialized weight loads. Cleanly reverted.
3. **Decode `u4_verify16_kernel<NW, NV, swiglu, lora, has_s>` (`u4-kernels.cuh`, `u4.cu`) — Adopted for `SwiGLU`:**
   - Fixed `dim3(32, k.warps)` thread indexing (`lane=threadIdx.x`, `warp=threadIdx.y`, `tid=warp*32+lane`).
   - Added 2-stage `cp.async` SMEM activation staging (`17,152 B` for `NW=2, NV=4`) with `PreferredSharedMemoryCarveout=100` and fixed `u4_first` (`k_warps = NW`).
   - Cut `SwiGLU` (`P=2, ncg=2`) registers from `204–218` down to **`98` (`has_s=false`) / `114` (`has_s=true`), `STACK:0 LOCAL:0`**.
   - Rejected `DN1/DN2` (`nt=1, nw=6/4`), `DN3` (`verify16` on `lora`), and `PL1` (`verify16` on `plain`) after A/B regression; retained single `AMPERE_U4_VERIFY16` toggle (default `1` -> `u4_get_verify16<2, 4, true, false, has_s>()`).
4. **DFlash-2 Tree Sweep (`LoRA ON`, `SPEC_TREE_N` / `SPEC_TREE_GROW`):**
   - Swept `N=32 (0.01,0.25,0.5)`, `N=24 (0.02,0.30,0.55)`, `N=32 (0.05,0.35,0.65)`, and `N=16 (0.01,0.25,0.5)`.
   - `SPEC_TREE_N=16` guarantees 100% of verify rounds execute inside `M <= 16` (`u4_verify16_kernel`, zero `n=24` spillover). Updated `ampere_config.json` `spec_tree_n: 32 -> 16` on both `muse-glimmer-1.5-int4` and `muse-glimmer-1.5-ud-q4` (UTF-8 no BOM).
   - Isolated `N=16` paired A/B (`LEG -> SW1`, clean 9% idle GPU): `INT4` `avg 191.7 -> 205.2 t/s (+7.0%)`, `step 30.96 -> 29.00 ms (-1.96 ms)`, `tgt 26.37 -> 24.65 ms (-1.72 ms)`; `UD-Q4` `avg 195.6 -> 210.2 t/s (+7.5%)`.
   - `V8 vs AR` same-prefix parity (`SW1`): `INT4 96/96 (100.0%) dl=0.00127`, `UD-Q4 96/96 (100.0%) dl=0.00102`.

### Final Verification Results (`280 W`, `LoRA ON`, `SPEC_TREE_N=16`, `VERIFY16=1`)
- **Build & Spill Audits:** `build-v2.bat` exit `0`; `audit-ptxas.ps1 -Strict`: **381/381** `0 B` spill; explicit `cuobjdump --dump-resource-usage` across all 14 `ampere_prefill*` + 2 `u4_verify16_kernel` + 32 `u4_mul_matILi2*`: **`TOTAL=48 SPILLS=0`**.
- **Tests:** `cargo test --workspace`: **11/11 PASS**; `test-reasoning-budget.cpp`: **17/17 PASS** + UTF-8 boundary OK.
- **`INT4-Q4_K`** (16% desktop background GPU load noted during final sweep): `PF16K 1,543.3 t/s` (`8k 2,290.2`, `16k 1,805.1 t/s`, `vs12=64/64 dl=0.00068`) | `load 12.45 s` | `CLEAN avg=189.1 t/s` (`CODE 118.8 / JSON 169.1 / MATH 234.2 / REAS 234.3`) | `LPROF2 avg=200.6 t/s` (`step 31.04 ms, tgt 26.48 ms, dft 3.41 ms`) | `64K NIAH PASS` (`'BLUE-FALCON-74921'`).
- **`UD-Q4_K_XL`**: `PF16K 1,581.7 t/s` (`8k 2,148.8`, `16k 1,800.1 t/s`, `vs12=64/64 dl=0.00133`) | `load 11.12 s` | `CLEAN avg=194.5 t/s` (`CODE 129.5 / JSON 181.8 / MATH 250.2 / REAS 216.7`) | `LPROF2 avg=203.2 t/s` (`step 31.82 ms, tgt 27.14 ms, dft 3.57 ms`) | `64K NIAH PASS` (`'BLUE-FALCON-74921'`).
- **Live `ampere-turbo.exe` (`inproc`, `262K`):** exact `'391'` (`213.5 t/s`), `20,706 / 24,576 MiB`, `load=16.20 s`, `thinking_guard={loop_tokens:256, max_codeblocks:8}`, `eom_guard.enabled=true`, `CUDA_GRAPH_ERRS=0`.
- **Patch Export:** Re-exported `patches/ampere-v2.patch` (`380,416 B`, LF, UTF-8 no BOM, 23 files). Clean 10-patch detached worktree apply over `2fead039fe2fd66454700420662ccb7132ef6f09`: **`FILES_COMPARED=80 MISMATCH=0`**.
- Changes remain local (not committed or pushed).

---

## Option A VRAM Config Update (`image_max_tokens: 2048`, `lazy_mmproj: false`)

### Goal
Keep all model components (30B target + DFlash-2 drafter + OpenUncensored LoRA + vision `mmproj`) permanently resident in RTX 3090 24 GB VRAM at startup while eliminating late-load VRAM spikes and preserving full `262K` context, `q8_0` KV cache, and `ubatch=2048` text throughput.

### Changes
- **`ampere_config.json`** (local, gitignored, UTF-8 no BOM): Updated `muse-glimmer-1.5-ud-q4` and `muse-glimmer-1.5-int4` from `"image_max_tokens": 4096` (default `"lazy_mmproj": true`) to `"image_max_tokens": 2048` and `"lazy_mmproj": false`. `loyal-6gb-chips-q8` remains unchanged (no `mmproj_file`).
- No source code, CUDA kernel, or patch changes required.

### Verification
- JSON validation: valid UTF-8 without BOM; `muse-glimmer-1.5-ud-q4` and `muse-glimmer-1.5-int4` both report `(2048, False)`.
- Live `ampere-turbo.exe serve` (`inproc`, default `muse-glimmer-1.5-int4`, desktop WDDM baseline `1,360 MiB` included):
  - Ready in `13.4 s`; `/v1/status` and `/api/mmproj/status`: `mmproj: {loaded: true, lazy: false}`, `eom_guard.enabled=true`, `thinking_guard={loop_tokens: 256, max_codeblocks: 8}`.
  - Boot idle VRAM: **`22,373 / 24,576 MiB`** (`2,203 MiB` free; down from `23,670 MiB` after late `mmproj` load at `image_max_tokens=4096`).
  - Short request (`"What is 17 * 23?"`): `finish_reason=stop`, `'391'`, `211.09 t/s`, **`22,685 / 24,576 MiB`**.
  - 3K prefill containing `"image_url"` (`3,211` prompt tokens): `finish_reason=stop`, `'OK'`, `1,698.48 t/s`, **`22,744–22,810 / 24,576 MiB`** (`1,766–1,832 MiB` free, no secondary `mmproj` VRAM jump).
- `git status --short`: `ampere_config.json` remains gitignored; only `AGENTS.md`, `SUMMARY.md`, and `patches/ampere-v2.patch` are modified locally (not committed or pushed).

---

## Option A Full Benchmark Refresh (245 W, `LoRA ON/OFF`, `AMPERE_SPARSE_PREFILL=64`, `IQ3_XXS` Excluded)

### Goal
Re-benchmark the current `ampere-turbo.exe` (`inproc`, `u4_verify16_kernel`, `SPEC_TREE_N=16`, `ubatch=2048`, resident `mmproj` with `image_max_tokens=2048`, `245 W`, `AMPERE_BLOCK_KV=0` cold measurement) for `INT4-Q4_K` and `UD-Q4_K_XL` (excluding `IQ3_XXS`), add `LoRA ON` vs. `LoRA OFF` and `AMPERE_SPARSE_PREFILL=64` vs. Dense comparisons, regenerate README charts, and update `README.md` / `README_ko.md`.

### Results (`C:\LLM\benchmark-results\benchmark_v2_option_a\results\`, 38.7 min total)
- **Full 256K Matrix (`LoRA ON`, Dense Prefill, `cached_tokens=0`):**
  - `v2 INT4-Q4_K (W4A4)`: short `174.3 t/s` (`103.4 / 185.6 / 303.8 / 116.7 / 162.1`), `16K 2,670.0 / 298.6`, `32K 2,479.8 / 342.6`, `64K 2,128.8 / 308.0`, `120K 1,725.5 / 141.2`, `240K 1,213.5 / 127.7` (`TTFT 198.6 s`), Vision `4/4 (2.02 s)`, NIAH `5/5`, VRAM `21.29 / 22.06 GiB`, Load `12.36 s`.
  - `v2 INT4-Q4_K (W4A8)`: short `182.3 t/s` (`103.3 / 205.3 / 299.4 / 121.6 / 181.9`), `16K 1,884.3 / 255.4`, `32K 1,797.8 / 330.2`, `64K 1,603.5 / 402.5`, `120K 1,365.0 / 161.5`, `240K 1,024.6 / 139.5` (`TTFT 235.1 s`), Vision `4/4 (2.31 s)`, NIAH `5/5`, VRAM `21.33 / 22.10 GiB`, Load `12.36 s`.
  - `v2 UD-Q4_K_XL (W4A4)`: short `178.6 t/s` (`102.9 / 189.2 / 312.5 / 121.3 / 166.9`), `16K 2,596.8 / 249.1`, `32K 2,411.2 / 346.4`, `64K 2,083.0 / 337.2`, `120K 1,695.5 / 142.0`, `240K 1,196.4 / 109.2` (`TTFT 201.4 s`), Vision `4/4 (2.06 s)`, NIAH `5/5`, VRAM `21.44 / 22.17 GiB`, Load `17.95 s`.
  - `v2 UD-Q4_K_XL (W4A8)`: short `183.1 t/s` (`97.7 / 212.9 / 309.6 / 117.0 / 178.4`), `16K 1,878.0 / 349.8`, `32K 1,787.0 / 301.0`, `64K 1,594.5 / 306.4`, `120K 1,356.3 / 144.2`, `240K 1,015.6 / 171.6` (`TTFT 237.1 s`), Vision `4/4 (2.34 s)`, NIAH `5/5`, VRAM `21.44 / 22.21 GiB`, Load `11.80 s`.
- **`LoRA ON` vs. `LoRA OFF` (`W4A8`, 245 W):**
  - `INT4-Q4_K`: short avg `182.3 vs 171.7 t/s (+6.2%)`, `16K PP 1,884.3 vs 1,882.1 t/s (+0.1%)`, `NIAH 1/1`.
  - `UD-Q4_K_XL`: short avg `183.1 vs 183.1 t/s (0.0%)`, `16K PP 1,878.0 vs 1,897.5 t/s (-1.0%)`, `NIAH 1/1`.
- **`AMPERE_SPARSE_PREFILL=64` vs. Dense (`0`) (`W4A8`, `LoRA ON`, 245 W, `cached_tokens=0`):**
  - `INT4-Q4_K`: `16K 1,885.4 (+0.1%)` | `32K 1,870.2 (+4.0%)` | `64K 1,889.0 (+17.8%)` | `120K 1,888.2 (+38.3%)` | `240K 1,848.2 (+80.4%, 130.6 s vs 235.1 s)` | `NIAH 5/5`.
  - `UD-Q4_K_XL`: `16K 1,883.0 (+0.3%)` | `32K 1,863.2 (+4.3%)` | `64K 1,889.3 (+18.5%)` | `120K 1,886.3 (+39.1%)` | `240K 1,841.3 (+81.3%, 131.1 s vs 237.1 s)` | `NIAH 5/5`.
- **Integrity & Verification:** `32/32` NIAH PASS, `cached_tokens == 0` on all ladder points, `16/16` Vision OCR PASS, `18/18` strict JSON PASS, `236.3–239.5 W avg`, `73–74 C peak`, max VRAM `22,743 MiB`.

### Updated Artifacts & Docs
- Regenerated `assets/bench-overview.png` (`3294x2371`), `assets/bench-rankings.png` (`3294x2435`), and added `assets/bench-lora-sparse.png` (`3294x2400`) via `build_charts.py` (all visually verified, `IQ3_XXS` removed, Basalt card badge fixed).
- Updated `README.md` and `README_ko.md` with new tables, charts, `LoRA ON/OFF` breakdown, and `AMPERE_SPARSE_PREFILL=64` scaling table (`IQ3_XXS` removed from benchmark tables and summaries).
- Changes remain local (not committed or pushed).

---

## Option A Batch Launcher Cleanup (`v1` `.bat` Removed, `run-v2.bat` Added)

### Changes
- Removed legacy v1 batch launchers (archived at Git tag `v1.0`): `run-dashboard.bat`, `run-dashboard-lazy.bat`, `run.bat`, and local untracked `run-dashboard-tailscale.bat`.
- Added `run-v2.bat` (CRLF, UTF-8 no BOM) launching `target\release\ampere-turbo.exe serve --config "%~dp0ampere_config.json" --backend auto %*`.
- Kept `build-v2.bat`, `build-ninja.bat`, `run-v2-lazy.bat`, and local `run-v2*-tailscale.bat`.
- Synchronized `README.md`, `README_ko.md` (also fixed stale `serve/server.py` video proxy reference and listed `assets/bench-lora-sparse.png`), and `AGENTS.md`.

### Verification
- Remaining `.bat` files: `build-ninja.bat`, `build-v2.bat`, `run-v2.bat`, `run-v2-lazy.bat`, `run-v2-lazy-tailscale.bat`, `run-v2-tailscale.bat`.
- `cmd /c "C:\LLM\ampere-turbo\run-v2.bat --help"` exited cleanly with code `0` and forwarded `--help` to `ampere-turbo.exe serve`.
- Zero stale references to `run-dashboard.bat`, `run-dashboard-lazy.bat`, or `run.bat` remain in `README.md`, `README_ko.md`, and `AGENTS.md`.
- Changes remain local (not committed or pushed).

---

## Automatic Prefill/Sparse Variants & 0-ms In-Process Hot-Switch

### Goal
Allow selecting `W4A8` (default), `W4A4` (`-w4a4`), `W4A8 + SP64` (`-sp64`), and `W4A4 + SP64` (`-w4a4-sp64`) per Muse-Glimmer model with 0-ms in-process switching (no 15 GB reload) while leaving Pi Agent config untouched (base model ID requests preserve whichever variant is currently active).

### Changes
- **`kernels/sm86/ampere-sparse-attn.cu`**: Updated `get_cfg()` to read `AMPERE_SPARSE_DECODE`, `AMPERE_SPARSE_PREFILL`, and `AMPERE_SPARSE_MIN_KV` live on every call (logging only when values change).
- **`crates/ampere-core/src/config.rs`**: Added `sparse_prefill` (`0`), `prefill_variants` (`false`), `sparse_prefill_variant` (`64`), `variant_of`, `AmpereConfig::expand_prefill_variants()`, `ModelConfig::same_physical_model()`, and unit test `expand_prefill_variants_and_same_physical_model`.
- **`crates/ampere-engine/src/args.rs`**: Added `AMPERE_SPARSE_PREFILL` env propagation.
- **`crates/ampere-engine/src/inproc.rs`**: Added 0-ms hot-switch path in `InProcessBackend::load_model()` when switching between entries sharing `same_physical_model()` (updates both `std::env::set_var` and `bridge.set_env` without unloading).
- **`crates/ampere-server/src/routes.rs`**: Exposed `prefill_bits` and `sparse_prefill` on `/v1/status`; explicit variant requests auto hot-switch while base ID requests keep the active variant loaded.
- **`crates/ampere-cli/src/main.rs`**: Updated `models` table `PREF` column to show `W4A{bits}` / `W4A{bits}+sp{N}`.
- **`ampere_config.json`** (local gitignored, UTF-8 no BOM) & **`ampere_config.example.json`**: Enabled `"prefill_variants": true` on Muse-Glimmer models (`loyal-6gb-chips-q8` unchanged).

### Verification
- `build-v2.bat`: exit `0`; `audit-ptxas.ps1 -Strict`: **381/381** `sm_86` kernels, `0 B` STACK/LOCAL spill; Rust release compiled with 0 warnings.
- `cargo test --workspace`: **12/12 PASS**.
- `ampere-turbo.exe models --config ampere_config.json`: 9 entries (`loyal-6gb-chips-q8` + 4 `ud-q4` variants + 4 `int4` variants with `-w4a4`, `-sp64`, `-w4a4-sp64`).
- Live E2E (`ampere-turbo.exe serve`, port `18088`, `muse-glimmer-1.5-int4`):
  - Boot (`13.9 s`): `muse-glimmer-1.5-int4` (`bits=8, sp=0`), `[AMPERE-SPARSE] decode_topk=160, prefill_topk=0, min_kv=24576`.
  - `POST /v1/load` -> `muse-glimmer-1.5-int4-sp64`: **28.9 ms** hot-switch, log printed `[AMPERE-SPARSE] decode_topk=160, prefill_topk=64, min_kv=24576`.
  - 28.7K request sent with base `"model": "muse-glimmer-1.5-int4"`: stayed on `muse-glimmer-1.5-int4-sp64`, dispatched `FIRST DISPATCH (prefill): n_rows=2048 n_kv=25088 topk=64`, returned `'OK'` (`1,567.3 t/s`).
  - `POST /v1/load` -> `muse-glimmer-1.5-int4-w4a4-sp64`: **10.9 ms** hot-switch, 4K prefill returned `'OK'` at **`2,335.3 t/s`**.
  - Explicit API call with `"model": "muse-glimmer-1.5-int4-w4a4"`: auto hot-switched to `bits=4, sp=0`, log printed `prefill_topk=0`, returned `'YES'`.
- Changes remain local (not committed or pushed).

---

## Multi-Host Binding (`127.0.0.1,::1,tailscale`) in Single Process

### Goal
Serve `localhost`, `127.0.0.1`, `[::1]`, and the host's Tailscale IPv4 simultaneously from a single `ampere-turbo.exe` launch (`run-v2.bat` / `run-v2-lazy.bat`) without binding `0.0.0.0` or exposing LAN interfaces.

### Changes
- **`crates/ampere-cli/src/main.rs`**: Added `detect_tailscale_ipv4()`, `resolve_bind_addrs()` (supports comma-separated IPv4/IPv6 literals, `localhost`, and dynamic `tailscale` keyword with deduplication and loopback fallback warning when Tailscale is offline), multi-listener `axum::serve` loop with shared `tokio::sync::watch` graceful shutdown, updated `doctor` port checks, and unit test `resolve_multi_host_and_dedup`.
- **`ampere_config.json`** (local gitignored, UTF-8 no BOM): Set `"host": "127.0.0.1,::1,tailscale"`.
- Removed redundant local gitignored Tailscale launchers: `run-v2-tailscale.bat` and `run-v2-lazy-tailscale.bat` (only `build-ninja.bat`, `build-v2.bat`, `run-v2.bat`, and `run-v2-lazy.bat` remain).
- Restored automatic browser dashboard launch on `run-v2.bat` and `run-v2-lazy.bat` (polls `http://127.0.0.1:%PORT%/health`, skips on `--help`/`-h`/`--version`/`-V`, exits early if `ampere-turbo` terminates).
- **`README.md`**, **`README_ko.md`**, **`AGENTS.md`**: Documented multi-host binding without any hardcoded Tailscale IP.

### Verification
- `cargo test --workspace`: **13/13 PASS**.
- `cargo build --release -p ampere-cli`: exit `0` (0 warnings).
- `ampere-turbo.exe doctor --config ampere_config.json`: all 3 resolved ports (`127.0.0.1:8080`, `[::1]:8080`, Tailscale IPv4 `:8080`) reported free; `no problems found`.
- Live test (`--port 18088 --backend-port 18089 --lazy`):
  - `GET http://127.0.0.1:18088/health`: `200 OK` (`0.5 ms`)
  - `GET http://localhost:18088/health`: `200 OK` (`13.9 ms`)
  - `GET http://<tailscale-ip>:18088/health`: `200 OK` (`15.4 ms`)
  - `netstat -ano` confirmed ONLY `127.0.0.1:18088`, `[::1]:18088`, and `<tailscale-ip>:18088` listening (`0` wildcard `0.0.0.0` / `[::]` bindings).
- Changes remain local (not committed or pushed).
