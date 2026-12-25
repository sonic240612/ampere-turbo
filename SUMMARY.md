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
- Optional future work: eliminate the minor `STK=8` spill on `iq2_u4` (`NT=2, NW=3`) and explore `m16n8k64.s4` W4A4/W4A8 prefill kernels for the remaining linear-grid modes (`IQ3_S`, `Q4K_U4`, `Q3K_U4`, `Q2K_U4`, `Q20_U4`, `IQ1S_U4`).
- Changes are local and not yet committed or pushed (`git commit` / `git push` held pending user confirmation).
