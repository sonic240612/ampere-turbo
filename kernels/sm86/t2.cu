#include "t2.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace {

static constexpr int T2_GROUP_K    = 128;
static constexpr int T2_CODE_BYTES = 32; // 128 * 2 bits / 8

// ---------------------------------------------------------------------------
// Shared 2-bit -> int8 decode and permuted int8 activation quantizer.
// Used by BOTH the dp4a decode GEMV and the sm_86 INT8 Tensor Core prefill GEMM.
// One code word (16 two-bit two's-complement codes, lowest k lowest) -> 4 registers of s8:
//   d[0]: k={0,2,4,6}, d[1]: k={1,3,5,7}, d[2]: k={8,10,12,14}, d[3]: k={9,11,13,15}
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void t2_decode16_s8(const unsigned word, unsigned * d) {
    constexpr unsigned kTable = 0xFFFE0100u; // 00->0, 01->+1, 10->-2, 11->-1
    const unsigned even = word & 0x33333333u;
    const unsigned odd  = (word >> 2) & 0x33333333u;
    d[0] = __byte_perm(kTable, 0u, even);
    d[1] = __byte_perm(kTable, 0u, odd);
    d[2] = __byte_perm(kTable, 0u, even >> 16);
    d[3] = __byte_perm(kTable, 0u, odd >> 16);
}

static __device__ __forceinline__ int t2_dp4a(const unsigned a, const unsigned b, int c) {
    return __dp4a((int) a, (int) b, c);
}

// Fast multi-CTA quantizer for small-T / decode (1 warp per 128-k group, 4 warps/CTA).
// Grid: ((n_groups + 3) / 4, ncol). Output codes [ncol][k_cols], scales [ncol][n_groups].
static __global__ __launch_bounds__(128) void t2_quant_small_i8(
        const float * __restrict__ x,
        const int64_t x_stride,
        const int n_groups,
        int8_t * __restrict__ codes,
        __half * __restrict__ scales) {
    const int g = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (g >= n_groups) {
        return;
    }
    const int c = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int k_cols = n_groups * T2_GROUP_K;
    const float4 v = ((const float4 *) (x + (int64_t) c * x_stride + g * T2_GROUP_K))[lane];
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const __half hs = __float2half(amax / 127.0f);
    if (lane == 0) {
        scales[(int64_t) c * n_groups + g] = hs;
    }
    const float s   = __half2float(hs);
    const float inv = s > 0.0f ? 1.0f / s : 0.0f;
    const unsigned q0 = (unsigned) max(-127, min(127, __float2int_rn(v.x * inv))) & 0xffu;
    const unsigned q1 = (unsigned) max(-127, min(127, __float2int_rn(v.y * inv))) & 0xffu;
    const unsigned q2 = (unsigned) max(-127, min(127, __float2int_rn(v.z * inv))) & 0xffu;
    const unsigned q3 = (unsigned) max(-127, min(127, __float2int_rn(v.w * inv))) & 0xffu;
    const unsigned packed = q0 | (q2 << 8) | (q1 << 16) | (q3 << 24);
    const unsigned a = __shfl_sync(0xffffffffu, packed, lane & ~1);
    const unsigned b = __shfl_sync(0xffffffffu, packed, (lane & ~1) + 1);
    const int shift = (lane & 1) * 16;
    *((unsigned *) (codes + (int64_t) c * k_cols + g * T2_GROUP_K + lane * 4)) =
        ((a >> shift) & 0xffffu) | (((b >> shift) & 0xffffu) << 16);
}

// ---------------------------------------------------------------------------
// Decode / small-T GEMV (ncol in 1..8): 16-byte coalesced uint4 weight loads,
// PRMT 2-bit -> s8 decode, and __dp4a over permuted int8 activations.
// Each warp processes 16 groups (512 code bytes = 4 x 128B cache lines) per step
// and reuses loaded activations across ROWS_PER_WARP rows, and loaded weights across NCOL columns.
// ---------------------------------------------------------------------------
template <int WARPS_PER_CTA, int ROWS_PER_WARP, int NCOL>
static __global__ __launch_bounds__(WARPS_PER_CTA * 32) void t2_gemv_dp4a_16b(
        const uint8_t * __restrict__ codes,
        const __half  * __restrict__ scales,
        const int8_t  * __restrict__ xq,
        const __half  * __restrict__ xs,
        float         * __restrict__ dst,
        const int rows,
        const int n_groups,
        const int64_t dst_stride) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int row0 = (blockIdx.x * WARPS_PER_CTA + warp) * ROWS_PER_WARP;
    if (row0 >= rows) {
        return;
    }

    const int grp_in_step = lane >> 1; // 0..15
    const int half_in_grp = lane & 1;  // 0..1
    const int w_stride_u4 = n_groups * 2;
    const int x_stride_u4 = n_groups * 8;

    float acc[NCOL][ROWS_PER_WARP];
#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            acc[c][r] = 0.0f;
        }
    }

    const uint4  * w_base = (const uint4 *) codes + (int64_t) row0 * w_stride_u4 + half_in_grp;
    const __half * s_base = scales + (int64_t) row0 * n_groups;
    const uint4  * x_base = (const uint4 *) xq + half_in_grp * 4;

    for (int g0 = 0; g0 < n_groups; g0 += 16) {
        const int g = g0 + grp_in_step;
        if (g < n_groups) {
            uint4 pws[ROWS_PER_WARP];
            float wss[ROWS_PER_WARP];
#pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                pws[r] = __ldg(w_base + (int64_t) r * w_stride_u4 + g * 2);
                wss[r] = __half2float(__ldg(s_base + (int64_t) r * n_groups + g));
            }
#pragma unroll
            for (int c = 0; c < NCOL; ++c) {
                const uint4 * xp = x_base + (int64_t) c * x_stride_u4 + g * 8;
                const uint4 x0 = __ldg(xp + 0);
                const uint4 x1 = __ldg(xp + 1);
                const uint4 x2 = __ldg(xp + 2);
                const uint4 x3 = __ldg(xp + 3);
                const float x_s = __half2float(__ldg(&xs[(int64_t) c * n_groups + g]));
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    unsigned d[4];
                    int sumi = 0;
                    t2_decode16_s8(pws[r].x, d);
                    sumi = t2_dp4a(d[0], x0.x, sumi); sumi = t2_dp4a(d[1], x0.y, sumi);
                    sumi = t2_dp4a(d[2], x0.z, sumi); sumi = t2_dp4a(d[3], x0.w, sumi);
                    t2_decode16_s8(pws[r].y, d);
                    sumi = t2_dp4a(d[0], x1.x, sumi); sumi = t2_dp4a(d[1], x1.y, sumi);
                    sumi = t2_dp4a(d[2], x1.z, sumi); sumi = t2_dp4a(d[3], x1.w, sumi);
                    t2_decode16_s8(pws[r].z, d);
                    sumi = t2_dp4a(d[0], x2.x, sumi); sumi = t2_dp4a(d[1], x2.y, sumi);
                    sumi = t2_dp4a(d[2], x2.z, sumi); sumi = t2_dp4a(d[3], x2.w, sumi);
                    t2_decode16_s8(pws[r].w, d);
                    sumi = t2_dp4a(d[0], x3.x, sumi); sumi = t2_dp4a(d[1], x3.y, sumi);
                    sumi = t2_dp4a(d[2], x3.z, sumi); sumi = t2_dp4a(d[3], x3.w, sumi);
                    acc[c][r] = fmaf((float) sumi, wss[r] * x_s, acc[c][r]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < NCOL; ++c) {
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float v = acc[c][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_xor_sync(0xffffffffu, v, off);
            }
            if (lane == 0 && row0 + r < rows) {
                dst[(int64_t) c * dst_stride + row0 + r] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill GEMM (ncol >= 9): sm_86 INT8 Tensor Core mma.sync.aligned.m16n8k32
// Ported from ninfer t2_prefill_i8.cuh:
//   - 128 x 64 tile, 2-stage cp.async.cg pipeline, 3 blocks/SM target
//   - 9-instruction PRMT decode of 16 two-bit codes into 4 s8 registers
//   - Per-(token, 128-k) f16 activation scale with 1.5*2^23 magic-float conversion
// ---------------------------------------------------------------------------
struct t2_prefill_cfg {
    static constexpr int WARPS_M     = 2;
    static constexpr int WARPS_N     = 2;
    static constexpr int M_TILES     = 4;
    static constexpr int N_TILES     = 4;
    static constexpr int STAGES      = 2;
    static constexpr int MIN_BLOCKS  = 3;
    static constexpr int THREADS     = WARPS_M * WARPS_N * 32; // 128
    static constexpr int ROWS        = WARPS_M * M_TILES * 16; // 128
    static constexpr int COLS        = WARPS_N * N_TILES * 8;  // 64
    static constexpr int X_STRIDE    = 144;
    static constexpr int CODE_BYTES  = ROWS * T2_GROUP_K / 4;  // 4096
    static constexpr int X_BYTES     = COLS * X_STRIDE;        // 9216
    static constexpr int SCALE_BYTES = COLS * 2;               // 128
    static constexpr int STAGE_BYTES = CODE_BYTES + X_BYTES + SCALE_BYTES; // 13440
    static constexpr int RING        = 8;
    static constexpr int RING_BYTES  = ROWS * RING * 2;        // 2048
    static constexpr int SMEM_BYTES  = STAGES * STAGE_BYTES + 2 * RING_BYTES; // 30976
    static constexpr int QUANT_THREADS = 256;
};

static __device__ __forceinline__ unsigned t2_smem_addr(const void * p) {
    return (unsigned) __cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void t2_cp_async16_cg(void * dst, const void * src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(t2_smem_addr(dst)), "l"(src));
}

static __device__ __forceinline__ void t2_cp_commit() {
    asm volatile("cp.async.commit_group;\n");
}

template <int N>
static __device__ __forceinline__ void t2_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

static __device__ __forceinline__ void t2_mma_s8(
        int & c0, int & c1, int & c2, int & c3,
        unsigned a0, unsigned a1, unsigned a2, unsigned a3,
        unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __global__ __launch_bounds__(t2_prefill_cfg::QUANT_THREADS) void t2_prefill_quantize_f32(
        const float * __restrict__ x,
        const int64_t x_stride,
        const int k_cols,
        const int tokens,
        const int t_pad,
        int8_t * __restrict__ codes,
        __half * __restrict__ scales) {
    using C = t2_prefill_cfg;
    const int n_groups = k_cols / T2_GROUP_K;
    const int k_warps  = C::QUANT_THREADS / 32;
    const int t        = blockIdx.x;
    const int lane     = threadIdx.x & 31;
    const int warp     = threadIdx.x >> 5;
    int8_t * const dst = codes + (int64_t) t * k_cols;

    if (t >= tokens) {
        for (int i = threadIdx.x; i < k_cols / 16; i += C::QUANT_THREADS) {
            *((uint4 *) (dst + i * 16)) = make_uint4(0u, 0u, 0u, 0u);
        }
        for (int g = threadIdx.x; g < n_groups; g += C::QUANT_THREADS) {
            scales[(int64_t) g * t_pad + t] = __float2half(0.0f);
        }
        return;
    }

    const float * const src = x + (int64_t) t * x_stride;
    const int source = lane & ~1;
    const int shift  = (lane & 1) * 16;
    for (int g = warp; g < n_groups; g += k_warps) {
        const float4 v = ((const float4 *) (src + g * T2_GROUP_K))[lane];
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const __half scale = __float2half(amax / 127.0f);
        if (lane == 0) {
            scales[(int64_t) g * t_pad + t] = scale;
        }
        const float s   = __half2float(scale);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        const unsigned q0 = (unsigned) max(-127, min(127, __float2int_rn(v.x * inv))) & 0xffu;
        const unsigned q1 = (unsigned) max(-127, min(127, __float2int_rn(v.y * inv))) & 0xffu;
        const unsigned q2 = (unsigned) max(-127, min(127, __float2int_rn(v.z * inv))) & 0xffu;
        const unsigned q3 = (unsigned) max(-127, min(127, __float2int_rn(v.w * inv))) & 0xffu;
        const unsigned packed = q0 | (q2 << 8) | (q1 << 16) | (q3 << 24);
        const unsigned a = __shfl_sync(0xffffffffu, packed, source);
        const unsigned b = __shfl_sync(0xffffffffu, packed, source + 1);
        const unsigned word = ((a >> shift) & 0xffffu) | (((b >> shift) & 0xffffu) << 16);
        *((unsigned *) (dst + g * T2_GROUP_K + lane * 4)) = word;
    }
}

static __global__ __launch_bounds__(t2_prefill_cfg::THREADS, t2_prefill_cfg::MIN_BLOCKS) void t2_prefill_i8_f32(
        const uint8_t * __restrict__ w_codes,
        const __half  * __restrict__ w_scales,
        const int8_t  * __restrict__ x,
        const __half  * __restrict__ xs,
        float         * __restrict__ dst,
        const int k_cols,
        const int t_pad,
        const int tokens,
        const int64_t dst_stride,
        const bool rows_fast) {
    using C = t2_prefill_cfg;
    const int n_groups   = k_cols / T2_GROUP_K;
    const int k_rowbytes = k_cols / 4;

    __shared__ __align__(16) char smem[C::SMEM_BYTES];
    char * const s_ring = smem + C::STAGES * C::STAGE_BYTES;

    const int tid    = threadIdx.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int gid    = lane >> 2;
    const int tig    = lane & 3;
    const int warp_m = warp / C::WARPS_N;
    const int warp_n = warp % C::WARPS_N;
    const int col0   = (int) (rows_fast ? blockIdx.y : blockIdx.x) * C::COLS;
    const int row0   = (int) (rows_fast ? blockIdx.x : blockIdx.y) * C::ROWS;

    auto issue = [&](const int g, const int buf) {
        char * const s_w = smem + buf * C::STAGE_BYTES;
        char * const s_x = s_w + C::CODE_BYTES;
        char * const s_s = s_x + C::X_BYTES;
        for (int c = tid; c < C::ROWS * 2; c += C::THREADS) {
            const int r = c >> 1;
            t2_cp_async16_cg(s_w + r * 32 + (c & 1) * 16,
                             w_codes + (int64_t) (row0 + r) * k_rowbytes + g * 32 + (c & 1) * 16);
        }
        for (int c = tid; c < C::COLS * 8; c += C::THREADS) {
            const int col = c >> 3;
            t2_cp_async16_cg(s_x + col * C::X_STRIDE + (c & 7) * 16,
                             x + (int64_t) (col0 + col) * k_cols + g * T2_GROUP_K + (c & 7) * 16);
        }
        for (int c = tid; c < C::SCALE_BYTES / 16; c += C::THREADS) {
            t2_cp_async16_cg(s_s + c * 16, xs + (int64_t) g * t_pad + col0 + c * 8);
        }
        if ((g & (C::RING - 1)) == 0) {
            char * const ring = s_ring + ((g / C::RING) & 1) * C::RING_BYTES;
            for (int r = tid; r < C::ROWS; r += C::THREADS) {
                t2_cp_async16_cg(ring + r * 16, w_scales + (int64_t) (row0 + r) * n_groups + g);
            }
        }
        t2_cp_commit();
    };

    float acc[C::M_TILES][C::N_TILES][4];
#pragma unroll
    for (int m = 0; m < C::M_TILES; ++m) {
#pragma unroll
        for (int n = 0; n < C::N_TILES; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[m][n][j] = 0.0f;
            }
        }
    }

    issue(0, 0);

    for (int g = 0; g < n_groups; ++g) {
        t2_cp_wait<0>();
        __syncthreads();
        const int next = g + 1;
        if (next < n_groups) {
            issue(next, next & 1);
        } else {
            t2_cp_commit();
        }

        const char * const s_w   = smem + (g & 1) * C::STAGE_BYTES;
        const char * const s_x   = s_w + C::CODE_BYTES;
        const __half * const s_s = (const __half *) (s_x + C::X_BYTES);
        const __half * const ring = (const __half *) (s_ring + ((g / C::RING) & 1) * C::RING_BYTES);
        const int slot = g & (C::RING - 1);

        unsigned b[C::N_TILES][8];
        float xa[C::N_TILES][2];
#pragma unroll
        for (int n = 0; n < C::N_TILES; ++n) {
            const char * p = s_x + ((warp_n * C::N_TILES + n) * 8 + gid) * C::X_STRIDE + tig * 32;
            const uint4 v0 = *((const uint4 *) p);
            const uint4 v1 = *((const uint4 *) (p + 16));
            b[n][0] = v0.x; b[n][1] = v0.y; b[n][2] = v0.z; b[n][3] = v0.w;
            b[n][4] = v1.x; b[n][5] = v1.y; b[n][6] = v1.z; b[n][7] = v1.w;
            const int c = (warp_n * C::N_TILES + n) * 8 + tig * 2;
            xa[n][0] = __half2float(s_s[c]);
            xa[n][1] = __half2float(s_s[c + 1]);
        }

#pragma unroll
        for (int m = 0; m < C::M_TILES; ++m) {
            const int r0 = (warp_m * C::M_TILES + m) * 16 + gid;
            const uint2 w0 = *((const uint2 *) (s_w + r0 * 32 + tig * 8));
            const uint2 w1 = *((const uint2 *) (s_w + (r0 + 8) * 32 + tig * 8));
            unsigned d0[8], d1[8];
            t2_decode16_s8(w0.x, d0);
            t2_decode16_s8(w0.y, d0 + 4);
            t2_decode16_s8(w1.x, d1);
            t2_decode16_s8(w1.y, d1 + 4);
            const float ws0 = __half2float(ring[r0 * C::RING + slot]);
            const float ws1 = __half2float(ring[(r0 + 8) * C::RING + slot]);
#pragma unroll
            for (int n = 0; n < C::N_TILES; ++n) {
                constexpr int kMagicBits = 0x4B400000; // 1.5 * 2^23
                int c[4] = { kMagicBits, kMagicBits, kMagicBits, kMagicBits };
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    t2_mma_s8(c[0], c[1], c[2], c[3],
                              d0[2 * s], d1[2 * s], d0[2 * s + 1], d1[2 * s + 1],
                              b[n][2 * s], b[n][2 * s + 1]);
                }
                constexpr float kMagic = 12582912.0f;
                acc[m][n][0] = fmaf(__int_as_float(c[0]) - kMagic, ws0 * xa[n][0], acc[m][n][0]);
                acc[m][n][1] = fmaf(__int_as_float(c[1]) - kMagic, ws0 * xa[n][1], acc[m][n][1]);
                acc[m][n][2] = fmaf(__int_as_float(c[2]) - kMagic, ws1 * xa[n][0], acc[m][n][2]);
                acc[m][n][3] = fmaf(__int_as_float(c[3]) - kMagic, ws1 * xa[n][1], acc[m][n][3]);
            }
        }
    }

#pragma unroll
    for (int n = 0; n < C::N_TILES; ++n) {
        const int c0 = col0 + (warp_n * C::N_TILES + n) * 8 + tig * 2;
#pragma unroll
        for (int m = 0; m < C::M_TILES; ++m) {
            const int r0 = row0 + (warp_m * C::M_TILES + m) * 16 + gid;
            if (c0 < tokens) {
                dst[(int64_t) c0 * dst_stride + r0]     = acc[m][n][0];
                dst[(int64_t) c0 * dst_stride + r0 + 8] = acc[m][n][2];
            }
            if (c0 + 1 < tokens) {
                dst[(int64_t) (c0 + 1) * dst_stride + r0]     = acc[m][n][1];
                dst[(int64_t) (c0 + 1) * dst_stride + r0 + 8] = acc[m][n][3];
            }
        }
    }
}

} // namespace

bool ggml_cuda_t2_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT &&
           w->type == GGML_TYPE_T2 && w->view_src == nullptr &&
           w->ne[0] % 1024 == 0 && w->ne[1] % 128 == 0 && w->ne[2] * w->ne[3] == 1 &&
           op->src[2] == nullptr && op->src[3] == nullptr &&
           x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 &&
           (x->ne[2] * x->ne[3] == 1 || ggml_is_contiguous(x)) &&
           op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

static void ggml_cuda_t2_launch_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, const int n_mats) {
    const ggml_tensor * x = dsts[0]->src[1];
    const int k_cols   = (int) dsts[0]->src[0]->ne[0];
    const int n_groups = k_cols / T2_GROUP_K;
    const int ncol     = (int) (x->ne[1] * x->ne[2] * x->ne[3]);
    const int64_t x_stride = (x->ne[2] * x->ne[3] == 1) ? (int64_t) (x->nb[1] / sizeof(float)) : (int64_t) k_cols;
    const float * x_ptr = (const float *) x->data;
    cudaStream_t stream = ctx.stream();

    if (ncol <= 8) {
        ggml_cuda_pool_alloc<int8_t> act_q(ctx.pool(), (size_t) ncol * k_cols);
        ggml_cuda_pool_alloc<__half> act_s(ctx.pool(), (size_t) ncol * n_groups);
        t2_quant_small_i8<<<dim3((n_groups + 3) / 4, ncol), 128, 0, stream>>>(
            x_ptr, x_stride, n_groups, act_q.get(), act_s.get());

        for (int m = 0; m < n_mats; ++m) {
            ggml_tensor * dst = dsts[m];
            const ggml_tensor * w = dst->src[0];
            const int rows = (int) w->ne[1];
            const int64_t dst_stride = (dst->ne[2] * dst->ne[3] == 1) ? (int64_t) (dst->nb[1] / sizeof(float)) : (int64_t) rows;
            const uint8_t * codes  = (const uint8_t *) w->data;
            const __half  * scales = (const __half *) (codes + (int64_t) rows * n_groups * T2_CODE_BYTES);
            float         * d_ptr  = (float *) dst->data;

            if (ncol == 1) {
                if (n_groups >= 48) {
                    constexpr int W = 2, R = 2;
                    t2_gemv_dp4a_16b<W, R, 1><<<(rows + W * R - 1) / (W * R), dim3(32, W), 0, stream>>>(
                        codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride);
                } else {
                    constexpr int W = 4, R = 2;
                    t2_gemv_dp4a_16b<W, R, 1><<<(rows + W * R - 1) / (W * R), dim3(32, W), 0, stream>>>(
                        codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride);
                }
            } else {
                constexpr int W = 4, R = 2;
                const dim3 grid((rows + W * R - 1) / (W * R));
                const dim3 block(32, W);
                switch (ncol) {
                    case 2: t2_gemv_dp4a_16b<W, R, 2><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 3: t2_gemv_dp4a_16b<W, R, 3><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 4: t2_gemv_dp4a_16b<W, R, 4><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 5: t2_gemv_dp4a_16b<W, R, 5><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 6: t2_gemv_dp4a_16b<W, R, 6><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 7: t2_gemv_dp4a_16b<W, R, 7><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    case 8: t2_gemv_dp4a_16b<W, R, 8><<<grid, block, 0, stream>>>(codes, scales, act_q.get(), act_s.get(), d_ptr, rows, n_groups, dst_stride); break;
                    default: GGML_ABORT("t2_gemv_dp4a_16b: invalid ncol");
                }
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Prefill path (ncol >= 9): quantize activations ONCE and share across the group.
    using C = t2_prefill_cfg;
    const int t_pad = ((ncol + C::COLS - 1) / C::COLS) * C::COLS;
    ggml_cuda_pool_alloc<int8_t> act_q(ctx.pool(), (size_t) t_pad * k_cols);
    ggml_cuda_pool_alloc<__half> act_s(ctx.pool(), (size_t) n_groups * t_pad);

    t2_prefill_quantize_f32<<<t_pad, C::QUANT_THREADS, 0, stream>>>(
        x_ptr, x_stride, k_cols, ncol, t_pad, act_q.get(), act_s.get());

    const int col_blocks = t_pad / C::COLS;
    const bool rows_fast = (t_pad > 2048);
    for (int m = 0; m < n_mats; ++m) {
        ggml_tensor * dst = dsts[m];
        const ggml_tensor * w = dst->src[0];
        const int rows = (int) w->ne[1];
        const int64_t dst_stride = (dst->ne[2] * dst->ne[3] == 1) ? (int64_t) (dst->nb[1] / sizeof(float)) : (int64_t) rows;
        const uint8_t * codes  = (const uint8_t *) w->data;
        const __half  * scales = (const __half *) (codes + (int64_t) rows * n_groups * T2_CODE_BYTES);
        float         * d_ptr  = (float *) dst->data;

        const int row_blocks = rows / C::ROWS;
        const dim3 grid(rows_fast ? row_blocks : col_blocks, rows_fast ? col_blocks : row_blocks);
        t2_prefill_i8_f32<<<grid, C::THREADS, 0, stream>>>(
            codes, scales, act_q.get(), act_s.get(), d_ptr, k_cols, t_pad, ncol, dst_stride, rows_fast);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_t2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_t2_supported(dst));
    ggml_cuda_t2_launch_group(ctx, &dst, 1);
}

static bool t2_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (char *) a->data < (char *) b->data + ggml_nbytes(b) &&
           (char *) b->data < (char *) a->data + ggml_nbytes(a);
}

int ggml_cuda_t2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i) {
    ggml_tensor * dsts[3];
    if (i >= cgraph->n_nodes || !ggml_cuda_t2_supported(cgraph->nodes[i])) {
        return 0;
    }
    dsts[0] = cgraph->nodes[i];
    const ggml_tensor * x = dsts[0]->src[1];
    if (t2_overlap(dsts[0], x)) {
        return 0;
    }
    int n_mats = 1;
    while (n_mats < 3 && i + n_mats < cgraph->n_nodes) {
        ggml_tensor * cand = cgraph->nodes[i + n_mats];
        if (!ggml_cuda_t2_supported(cand) || cand->src[1] != x || t2_overlap(cand, x)) {
            break;
        }
        bool alias = false;
        for (int m = 0; m < n_mats; ++m) {
            if (t2_overlap(cand, dsts[m])) {
                alias = true;
                break;
            }
        }
        if (alias) {
            break;
        }
        dsts[n_mats++] = cand;
    }
    if (n_mats < 2) {
        return 0;
    }
    ggml_cuda_t2_launch_group(ctx, dsts, n_mats);
    return n_mats - 1;
}
