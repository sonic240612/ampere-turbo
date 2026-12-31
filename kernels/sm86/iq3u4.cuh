#pragma once

#include "common-context.cuh"
#include "u4-kernels.cuh"

#include <cuda_fp16.h>
#include <cstdint>

// Unified 11-mode runtime-repacked sm_86 INT8 Tensor Core engine (100% bit-exact lossless when LLAMA_IQ3_FOLD=0):
//   Mode  0 (4b, k32): GGML_TYPE_IQ3_U4  (134 B/256) <- IQ3_S
//   Mode  1 (4b, k32): GGML_TYPE_IQ3X_U4 (134 B/256) <- IQ3_XXS
//   Mode  2 (3b, k16): GGML_TYPE_IQ2_U4  (106 B/256) <- IQ2_S/XS/XXS
//   Mode  3 (2b, k16): GGML_TYPE_IQ1M_U4 ( 78 B/256) <- IQ1_M
//   Mode  4 (3b, k32): GGML_TYPE_Q3K_U4  (114 B/256) <- Q3_K (folded k32, -32 fallback k16)
//   Mode  5 (2b, k32): GGML_TYPE_Q2K_U4  ( 84 B/256) <- Q2_K (folded k32)
//   Mode  6 (4b, k32): GGML_TYPE_IQ4X_U4 (138 B/256) <- IQ4_XS
//   Mode  7 (2b, k32): GGML_TYPE_Q20_U4  ( 72 B/256) <- Q2_0
//   Mode  8 (4b, k32): GGML_TYPE_Q4K_U4  (148 B/256) <- Q4_K (non-uniform 8x32)
//   Mode  9 (2b, k32): GGML_TYPE_IQ1S_U4 ( 70 B/256) <- IQ1_S
//   Mode 10 (8b, k32): GGML_TYPE_Q80_U4  (272 B/256) <- Q8_0 (native zero-unpack int8)

static inline bool ggml_iq3u4_is_type(enum ggml_type t) {
    return t >= GGML_TYPE_IQ3_U4 && t <= GGML_TYPE_Q80_U4;
}

static inline int ggml_iq3u4_mode(enum ggml_type t) {
    switch (t) {
        case GGML_TYPE_IQ3_U4:  return 0;
        case GGML_TYPE_IQ3X_U4: return 1;
        case GGML_TYPE_IQ2_U4:  return 2;
        case GGML_TYPE_IQ1M_U4: return 3;
        case GGML_TYPE_Q3K_U4:  return 4;
        case GGML_TYPE_Q2K_U4:  return 5;
        case GGML_TYPE_IQ4X_U4: return 6;
        case GGML_TYPE_Q20_U4:  return 7;
        case GGML_TYPE_Q4K_U4:  return 8;
        case GGML_TYPE_IQ1S_U4: return 9;
        case GGML_TYPE_Q80_U4:  return 10;
        default:                return -1;
    }
}

static inline bool ggml_iq3u4_mode_needs_sum(int mode) {
    return mode == 5 || mode == 8;
}

// Per-unit (256 K-elements) INT8 activation tile for 8 columns (2304 bytes, 16-byte aligned).
struct alignas(16) iq8_act {
    uint32_t b0[8][32]; // 1024 B: k = 0..15  per 32-element sub-block
    uint32_t b1[8][32]; // 1024 B: k = 16..31 per 32-element sub-block
    float2   d[8][4];   //  256 B: activation scale per sub-block for 8 cols (pairs)
};
static_assert(sizeof(iq8_act) == 2304, "iq8_act size");

// Optional per-unit FP16 sum16 tile (only allocated/written when plan contains Q2K_U4 or Q4K_U4).
struct alignas(16) iq8_sum {
    __half2 sum16[16][4]; // 256 B: exact FP16 sum of 16 input floats per 16-elem sub-block
};
static_assert(sizeof(iq8_sum) == 256, "iq8_sum size");

// Per-unit INT8 activation tile with ONE scale per 256-element unit (2080 B).
struct alignas(16) iq8_act_p256 {
    uint32_t b0[8][32]; // 1024 B: k = 0..15  per 32-element sub-block
    uint32_t b1[8][32]; // 1024 B: k = 16..31 per 32-element sub-block
    float2   d[4];      //   32 B: one activation scale per 256-element unit for 8 cols
};
static_assert(sizeof(iq8_act_p256) == 2080, "iq8_act_p256 size");

static constexpr int IQ3U4_MAX_MATS = 4;

struct iq3u4_mats {
    const char * w[IQ3U4_MAX_MATS];
    float      * dst[IQ3U4_MAX_MATS];
    int          tiles[IQ3U4_MAX_MATS];
    int64_t      dst_stride[IQ3U4_MAX_MATS];
    int          mode[IQ3U4_MAX_MATS];
    int          n;

    // DFlash-2 partial shortlist fields
    u4_max       * maxima;
    const u4_row * rows;
    const float  * coef;
    int            n_units;
    uint8_t        units[32];
};

// Prefetch descriptor for first weight matrices (per-matrix bytes/tile-unit can differ by mode).
struct iq3u4_first {
    const char * w[IQ3U4_MAX_MATS];
    int          tiles[IQ3U4_MAX_MATS];
    int          bytes_per_tu[IQ3U4_MAX_MATS]; // 1024 (2b), 1536 (3b), or 2048 (4b)
    int          n_mats;
    int          total_tiles;
    int          units;
    int          nu;
    int          lines_per_unit; // fixed 8 lines (1024 B) per unit for uniform indexing
};

static __device__ __forceinline__ void iq3u4_prefetch(const iq3u4_first & f, int line) {
    if (f.units <= 0 || f.n_mats <= 0) {
        return;
    }
    const int per = f.units * f.lines_per_unit;
    int tile = line / per;
    if (tile >= f.total_tiles) {
        return;
    }
    int im = 0;
    while (im < f.n_mats && tile >= f.tiles[im]) {
        tile -= f.tiles[im++];
    }
    if (im >= f.n_mats) {
        return;
    }
    const int in_tile = line % per;
    const int u = in_tile / f.lines_per_unit;
    const int l = in_tile % f.lines_per_unit;
    const int64_t off = ((int64_t) tile * f.nu + u) * f.bytes_per_tu[im] + l * 128;
    asm volatile("prefetch.global.L2 [%0];" :: "l"(f.w[im] + off));
}

struct ggml_cuda_iq3u4_plan {
    const ggml_tensor * x = nullptr;
    iq3u4_mats    mats    = {};
    const float * lora_a  = nullptr;
    const float * lora_b  = nullptr;
    float *       gate_dst = nullptr;
    float *       up_dst   = nullptr;
    float         lora_scale = 0.0f;
    bool          swiglu  = false;
    bool          fused_down = false;
    iq3u4_mats    down_mats = {};
    bool          down_need_sum = false;
    bool          need_sum = false;
    int           n_reads = 0;
    int           last    = 0;
    int           nu      = 0;
    int           ncol    = 0;
    int           ncg     = 0;
    int           nsets   = 0;
    int           ngroups = 0;
};

bool   ggml_cuda_iq3u4_supported(const ggml_tensor * op);
bool   ggml_cuda_iq3u4_is_mm(const ggml_tensor * t);
void   ggml_cuda_iq3u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
int    ggml_cuda_iq3u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
void   ggml_cuda_iq3u4_gather(ggml_cgraph * cgraph);

bool        ggml_cuda_iq3u4_fold_enabled();
bool        ggml_cuda_iq3u4_dec_p256();
bool        ggml_cuda_iq3u4_make_plan(const ggml_cgraph * cgraph, int i, ggml_cuda_iq3u4_plan & plan);
size_t      ggml_cuda_iq3u4_act_count(const ggml_cuda_iq3u4_plan & plan);
void        ggml_cuda_iq3u4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_iq3u4_plan & plan,
                                   const iq8_act * act, const iq8_sum * sum, const float * lora_ax);
void        ggml_cuda_iq3u4_launch_p256(ggml_backend_cuda_context & ctx, const ggml_cuda_iq3u4_plan & plan,
                                        const iq8_act_p256 * act, const iq8_sum * sum, const float * lora_ax);
iq3u4_first ggml_cuda_iq3u4_first(const ggml_cuda_iq3u4_plan & plan, int & lines);

// DFlash-2 shortlist helpers for GGML_TYPE_IQ4X_U4 (output.weight)
void ggml_cuda_iq3u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y);
void ggml_cuda_iq3u4_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                  uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima);
