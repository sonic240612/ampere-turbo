#include "iq3u4.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>

namespace {

__device__ __constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

// Read-only global LUTs accessed via __ldg() (32-way L1 cache, ZERO __constant__ LDC serialization!).
__device__ const uint32_t d_iq2_fold_lut[16 * 16] = {
    0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x2A1E1206u, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x19120B03u, 0x4C37200Au, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x120D0802u, 0x36271707u, 0x5B41260Cu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x0E0A0602u, 0x2A1E1206u, 0x47331D09u, 0x6347290Du, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x0C080502u, 0x23190E05u, 0x3A291808u, 0x513A220Bu, 0x684A2B0Eu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x0A070401u, 0x1D150C04u, 0x31231407u, 0x44311C09u, 0x583F250Cu, 0x6B4D2D0Eu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x08060401u, 0x19120B03u, 0x2A1E1206u, 0x3B2A1908u, 0x4C37200Au, 0x5D43270Cu, 0x6E4F2E0Fu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x07050301u, 0x16100903u, 0x251B1005u, 0x34251607u, 0x43301C09u, 0x523B220Bu, 0x6146280Du, 0x70502F0Fu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x07050301u, 0x140E0803u, 0x21180E04u, 0x2F221306u, 0x3C2B1908u, 0x4A351F0Au, 0x573E240Cu, 0x64482A0Du, 0x72512F0Fu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x06040301u, 0x120D0802u, 0x1E160D04u, 0x2A1E1206u, 0x36271707u, 0x43301C09u, 0x4F38210Au, 0x5B41260Cu, 0x674A2B0Eu, 0x7352300Fu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x06040201u, 0x110C0702u, 0x1C140C04u, 0x271C1005u, 0x32241507u, 0x3D2C1908u, 0x48331E0Au, 0x533B230Bu, 0x5E43270Du, 0x694B2C0Eu, 0x7453300Fu, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x05040201u, 0x0F0B0602u, 0x19120B03u, 0x24190F05u, 0x2E211306u, 0x38281707u, 0x422F1C09u, 0x4C37200Au, 0x563E240Cu, 0x6145280Du, 0x6B4C2C0Eu, 0x75543110u, 0x7F5B3511u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x05030201u, 0x0E0A0602u, 0x18110A03u, 0x21180E04u, 0x2A1E1206u, 0x34251607u, 0x3D2C1908u, 0x47331D09u, 0x5039210Bu, 0x5940250Cu, 0x6347290Du, 0x6C4E2D0Eu, 0x76543110u, 0x7F5B3511u, 0x00000000u, 0x00000000u,
    0x04030201u, 0x0D090502u, 0x16100903u, 0x1F160D04u, 0x271C1005u, 0x30231406u, 0x39291808u, 0x422F1B09u, 0x4A351F0Au, 0x533C230Bu, 0x5C42260Cu, 0x65482A0Du, 0x6D4E2E0Fu, 0x76553110u, 0x7F5B3511u, 0x00000000u,
    0x04030201u, 0x0C090502u, 0x140F0903u, 0x1D150C04u, 0x251A0F05u, 0x2D201306u, 0x35261607u, 0x3D2C1A08u, 0x46321D09u, 0x4E38200Au, 0x563E240Bu, 0x5E44270Du, 0x66492B0Eu, 0x6F4F2E0Fu, 0x77553210u, 0x7F5B3511u,
};

__device__ const uint32_t d_iq1_fold_lut[8 * 8 * 2] = {
    0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x002A05DFu,0x0021FBD6u, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x001903ECu,0x0014FDE7u, 0x004C08C5u,0x003BF8B4u, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x001202F2u,0x000EFEEEu, 0x003606D6u,0x002AFACAu, 0x005B0AB9u,0x0047F6A5u, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x000E02F5u,0x000BFEF2u, 0x002A05DFu,0x0021FBD6u, 0x004708C9u,0x0037F8B9u, 0x00630BB3u,0x004DF59Du, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x000C01F7u,0x0009FFF4u, 0x002304E5u,0x001BFCDDu, 0x003A06D3u,0x002DFAC6u, 0x005109C1u,0x003FF7AFu, 0x00680CAFu,0x0051F498u, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u, 0x00000000u,0x00000000u,
    0x000A01F8u,0x0008FFF6u, 0x001D03E9u,0x0017FDE3u, 0x003105DAu,0x0026FBCFu, 0x004408CBu,0x0035F8BCu, 0x00580ABCu,0x0044F6A8u, 0x006B0CACu,0x0054F495u, 0x007F0E9Du,0x0063F281u, 0x00000000u,0x00000000u,
    0x000801F9u,0x0007FFF8u, 0x001903ECu,0x0014FDE7u, 0x002A05DFu,0x0021FBD6u, 0x003B07D2u,0x002EF9C5u, 0x004C08C5u,0x003BF8B4u, 0x005D0AB8u,0x0048F6A3u, 0x006E0CAAu,0x0056F492u, 0x007F0E9Du,0x0063F281u,
};

static __device__ __forceinline__ uint32_t iq_max_u4_8(uint32_t s) {
    uint32_t m = max(s & 0xFu, (s >> 4) & 0xFu);
    m = max(m, max((s >> 8) & 0xFu, (s >> 12) & 0xFu));
    m = max(m, max((s >> 16) & 0xFu, (s >> 20) & 0xFu));
    m = max(m, max((s >> 24) & 0xFu, (s >> 28) & 0xFu));
    return m;
}

static __device__ __forceinline__ uint32_t iq_max_u3_8(uint32_t s) {
    return iq_max_u4_8(s & 0x77777777u);
}

static __device__ __forceinline__ uint32_t iq_max_u4_16(uint32_t s0, uint32_t s1) {
    return max(iq_max_u4_8(s0), iq_max_u4_8(s1));
}

static __device__ __forceinline__ uint32_t iq_max_u8_8(uint32_t s0, uint32_t s1) {
    uint32_t m = max(s0 & 0xFFu, (s0 >> 8) & 0xFFu);
    m = max(m, max((s0 >> 16) & 0xFFu, (s0 >> 24) & 0xFFu));
    m = max(m, max(s1 & 0xFFu, (s1 >> 8) & 0xFFu));
    m = max(m, max((s1 >> 16) & 0xFFu, (s1 >> 24) & 0xFFu));
    return m;
}

static __device__ __forceinline__ uint32_t iq_decode4_iq3s_fold(uint32_t w16, uint32_t r2, uint32_t off32) {
    const uint32_t b_ev = (w16 & 0x000Fu) | ((w16 & 0x0F00u) << 8);
    const uint32_t b_od = ((w16 >> 4) & 0x000Fu) | ((w16 & 0xF000u) << 4);
    return __byte_perm(b_ev * r2 + off32, b_od * r2 + off32, 0x7351u) ^ 0x80808080u;
}

static __device__ __forceinline__ uint32_t iq_decode4_iq3x_fold(uint32_t w16, uint32_t r4, uint32_t off32) {
    const uint32_t r1 = (r4 + 2u) >> 2;
    const uint32_t b_ev = (w16 & 0x000Fu) | ((w16 & 0x0F00u) << 8);
    const uint32_t b_od = ((w16 >> 4) & 0x000Fu) | ((w16 & 0xF000u) << 4);
    const uint32_t e15 = ((b_ev + 0x00010001u) >> 4) & 0x00010001u;
    const uint32_t e0  = (((b_ev ^ 0x000F000Fu) + 0x00010001u) >> 4) & 0x00010001u;
    const uint32_t o15 = ((b_od + 0x00010001u) >> 4) & 0x00010001u;
    const uint32_t o0  = (((b_od ^ 0x000F000Fu) + 0x00010001u) >> 4) & 0x00010001u;
    return __byte_perm(b_ev * r4 + off32 + e15 * r1 - e0 * r1,
                       b_od * r4 + off32 + o15 * r1 - o0 * r1, 0x7351u) ^ 0x80808080u;
}

static __device__ __forceinline__ uint32_t iq_decode4_q4k_fold(uint32_t w16, uint32_t r) {
    const uint32_t b_ev = (w16 & 0x000Fu) | ((w16 & 0x0F00u) << 8);
    const uint32_t b_od = ((w16 >> 4) & 0x000Fu) | ((w16 & 0xF000u) << 4);
    return __byte_perm(b_ev * r + 0x00800080u, b_od * r + 0x00800080u, 0x7351u);
}

static __device__ __forceinline__ uint32_t iq_decode_iq2_fold(uint32_t v8, uint32_t h4, uint32_t lut) {
    const uint32_t sel = (v8 & 0x3u)
                       | (((v8 >> 2) & 0x3u) << 4)
                       | (((v8 >> 4) & 0x3u) << 8)
                       | (((v8 >> 6) & 0x3u) << 12);
    const uint32_t val = __byte_perm(lut, 0u, sel);
    const uint32_t sgn = ((h4 * 0x00204081u) & 0x01010101u);
    return (val ^ (sgn * 0xFFu)) + sgn;
}

static __device__ __forceinline__ uint32_t iq_decode_iq1_fold(uint32_t v8, uint32_t lut) {
    const uint32_t sel = (v8 & 0x3u)
                       | (((v8 >> 2) & 0x3u) << 4)
                       | (((v8 >> 4) & 0x3u) << 8)
                       | (((v8 >> 6) & 0x3u) << 12);
    return __byte_perm(lut, 0u, sel);
}

template <int MODE>
static __host__ __device__ constexpr int iq_xq_u4_per_tu() {
    if constexpr (MODE == 10) return 256;
    if constexpr (MODE == 3 || MODE == 5 || MODE == 7 || MODE == 9) return 64;
    if constexpr (MODE == 2 || MODE == 4) return 96;
    return 128;
}

static __host__ __device__ __forceinline__ int iq_xq_u4_per_tu_rt(int mode) {
    if (mode == 10) return 256;
    if (mode == 3 || mode == 5 || mode == 7 || mode == 9) return 64;
    if (mode == 2 || mode == 4) return 96;
    return 128;
}

// L1-bypassing 128-bit load so streaming weights do not evict reused activations.
static __device__ __forceinline__ uint4 iq3u4_ld_u4(const uint4 * p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

static __device__ __forceinline__ float iq3u4_silu(float x) {
    return x / (1.0f + __expf(-x));
}

template <typename T>
static __device__ __forceinline__ float iq3u4_load_val(const T * ptr, int idx);

template <>
__device__ __forceinline__ float iq3u4_load_val<float>(const float * ptr, int idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float iq3u4_load_val<__nv_bfloat16>(const __nv_bfloat16 * ptr, int idx) {
    return __bfloat162float(ptr[idx]);
}

// ---------------------------------------------------------------------------
// SWAR register decoders (100% bit-exact for all 10 modes)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ uint32_t iq_unpack_2b_4(uint32_t v8) {
    uint32_t x = (v8 & 0x0Fu) | ((v8 & 0xF0u) << 12);
    return (x & 0x00030003u) | ((x & 0x000C000Cu) << 6);
}

static __device__ __forceinline__ uint32_t iq_spread_4bits_to_bytes(uint32_t h4) {
    return (h4 * 0x00204081u) & 0x01010101u;
}

static __device__ __forceinline__ uint32_t iq_q3k_fold(uint32_t u, int sc) {
    if (sc >= 0) {
        return (u * (uint32_t) sc + (uint32_t) (128 - 4 * sc) * 0x01010101u) ^ 0x80808080u;
    } else {
        uint32_t abs_sc = (uint32_t) (-sc);
        uint32_t v = u ^ 0x07070707u;
        return (v * abs_sc + (128u - 3u * abs_sc) * 0x01010101u) ^ 0x80808080u;
    }
}

template <int MODE>
static __device__ __forceinline__ uint32_t iq_decode4_4b(uint32_t w16, int lut) {
    if constexpr (MODE == 6) {
        uint32_t r0 = (uint8_t) __shfl_sync(0xffffffffu, lut, (int) (w16 & 0xFu));
        uint32_t r1 = (uint8_t) __shfl_sync(0xffffffffu, lut, (int) ((w16 >> 4) & 0xFu));
        uint32_t r2 = (uint8_t) __shfl_sync(0xffffffffu, lut, (int) ((w16 >> 8) & 0xFu));
        uint32_t r3 = (uint8_t) __shfl_sync(0xffffffffu, lut, (int) ((w16 >> 12) & 0xFu));
        return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
    } else {
        uint32_t b = (w16 & 0x000Fu)
                   | ((w16 & 0x00F0u) << 4)
                   | ((w16 & 0x0F00u) << 8)
                   | ((w16 & 0xF000u) << 12);
        if constexpr (MODE == 0) {
            return ((b << 1) + 0x71717171u) ^ 0x80808080u;
        } else if constexpr (MODE == 1) {
            uint32_t val  = ((b << 2) + 0x62626262u) ^ 0x80808080u;
            uint32_t is15 = ((b + 0x01010101u) >> 4) & 0x01010101u;
            uint32_t is0  = (((b ^ 0x0F0F0F0Fu) + 0x01010101u) >> 4) & 0x01010101u;
            return val + is15 - is0;
        } else {
            return b;
        }
    }
}

static __device__ __forceinline__ uint32_t iq_decode_iq2_3b(uint32_t v8, uint32_t h4) {
    const uint32_t sel = (v8 & 0x3u)
                       | (((v8 >> 2) & 0x3u) << 4)
                       | (((v8 >> 4) & 0x3u) << 8)
                       | (((v8 >> 6) & 0x3u) << 12);
    const uint32_t val = __byte_perm(0x3C2B1908u, 0u, sel);
    const uint32_t sgn = iq_spread_4bits_to_bytes(h4);
    const uint32_t smask = sgn * 0xFFu;
    return (val ^ smask) + sgn;
}

static __device__ __forceinline__ uint32_t iq_decode_iq1_2b(uint32_t v8, uint32_t delta_neg) {
    const uint32_t sel = (v8 & 0x3u)
                       | (((v8 >> 2) & 0x3u) << 4)
                       | (((v8 >> 4) & 0x3u) << 8)
                       | (((v8 >> 6) & 0x3u) << 12);
    return __byte_perm(delta_neg ? 0x0007FFF7u : 0x000901F9u, 0u, sel);
}

static __device__ __forceinline__ void iq_mma_k32_s8(
        int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ void iq_mma_k16_s8(
        int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// ---------------------------------------------------------------------------
// Activation quantization: FP32/BF16 -> iq8_act (2304 B) + optional iq8_sum (256 B)
// ---------------------------------------------------------------------------
template <typename T, bool WRITE_SUM>
static __global__ void __launch_bounds__(256) iq3u4_quantize_act_kernel(
        const T * __restrict__ x,
        const int64_t x_stride,
        const float * __restrict__ lora_a,
        float * __restrict__ lora_ax,
        iq8_act * __restrict__ act,
        iq8_sum * __restrict__ sum_out,
        const int nu,
        const int ncg,
        const int ncol) {
    const int u     = blockIdx.x;
    const int g_idx = blockIdx.y;
    const int c     = threadIdx.y; // 0..7
    const int lane  = threadIdx.x; // 0..31

    const int col = g_idx * 8 + c;
    const bool valid = (col < ncol);
    const T * x_row = valid ? (x + (int64_t) col * x_stride + (int64_t) u * 256) : nullptr;
    const float * la_u = (lora_a && valid) ? (lora_a + (int64_t) u * 256) : nullptr;

    const int set  = g_idx / ncg;
    const int cgrp = g_idx % ncg;
    const int64_t a_idx = ((int64_t) set * nu + u) * ncg + cgrp;
    iq8_act & out = act[a_idx];

    const int half  = lane >> 4;
    const int t     = (lane >> 2) & 3;
    const int shift = (lane & 3) * 8;

    float lora_sum = 0.0f;

#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float v = valid ? iq3u4_load_val(x_row, b * 32 + lane) : 0.0f;
        if (la_u) {
            lora_sum = fmaf(v, __ldg(la_u + b * 32 + lane), lora_sum);
        }

        if constexpr (WRITE_SUM) {
            float s16 = v;
            s16 += __shfl_xor_sync(0xffffffffu, s16, 8);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 4);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
            if ((lane & 15) == 0) {
                __half * sp = (__half *) &sum_out[a_idx].sum16[b * 2 + half][c >> 1];
                sp[c & 1] = __float2half(s16);
            }
        }

        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d   = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int   q   = valid ? max(-127, min(127, __float2int_rn(v * inv))) : 0;

        uint32_t pk = ((uint32_t) (uint8_t) (int8_t) q) << shift;
        pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
        pk |= __shfl_xor_sync(0xffffffffu, pk, 2);

        if ((lane & 3) == 0) {
            if (half == 0) {
                out.b0[b][c * 4 + t] = pk;
            } else {
                out.b1[b][c * 4 + t] = pk;
            }
        }
        if (lane == 0) {
            float * d_ptr = (float *) &out.d[b][c >> 1];
            d_ptr[c & 1] = d;
        }
    }

    if (la_u) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lora_sum += __shfl_xor_sync(0xffffffffu, lora_sum, off);
        }
        if (lane == 0) {
            atomicAdd(lora_ax + col, lora_sum);
        }
    }
}

// Per-unit INT8 activation tile with ONE scale per 256-element unit is defined in iq3u4.cuh.

template <typename T, bool WRITE_SUM>
static __global__ void __launch_bounds__(256) iq3u4_quantize_p256_kernel(
        const T * __restrict__ x,
        const int64_t x_stride,
        const float * __restrict__ lora_a,
        float * __restrict__ lora_ax,
        iq8_act_p256 * __restrict__ act,
        iq8_sum * __restrict__ sum_out,
        const int nu,
        const int ncg,
        const int ncol) {
    const int u     = blockIdx.x;
    const int g_idx = blockIdx.y;
    const int c     = threadIdx.y; // 0..7
    const int lane  = threadIdx.x; // 0..31

    const int col = g_idx * 8 + c;
    const bool valid = (col < ncol);
    const T * x_row = valid ? (x + (int64_t) col * x_stride + (int64_t) u * 256) : nullptr;
    const float * la_u = (lora_a && valid) ? (lora_a + (int64_t) u * 256) : nullptr;

    const int set  = g_idx / ncg;
    const int cgrp = g_idx % ncg;
    const int64_t a_idx = ((int64_t) set * nu + u) * ncg + cgrp;
    iq8_act_p256 & out = act[a_idx];

    const int half  = lane >> 4;
    const int t     = (lane >> 2) & 3;
    const int shift = (lane & 3) * 8;

    float v[8];
    float amax = 0.0f;
    float lora_sum = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float vb = valid ? iq3u4_load_val(x_row, b * 32 + lane) : 0.0f;
        v[b] = vb;
        amax = fmaxf(amax, fabsf(vb));
        if (la_u) {
            lora_sum = fmaf(vb, __ldg(la_u + b * 32 + lane), lora_sum);
        }
        if constexpr (WRITE_SUM) {
            float s16 = vb;
            s16 += __shfl_xor_sync(0xffffffffu, s16, 8);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 4);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
            if ((lane & 15) == 0) {
                __half * sp = (__half *) &sum_out[a_idx].sum16[b * 2 + half][c >> 1];
                sp[c & 1] = __float2half(s16);
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    const float d   = amax * (1.0f / 127.0f);
    const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
    if (lane == 0) {
        float * d_ptr = (float *) &out.d[c >> 1];
        d_ptr[c & 1] = d;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int q = valid ? max(-127, min(127, __float2int_rn(v[b] * inv))) : 0;
        uint32_t pk = ((uint32_t) (uint8_t) (int8_t) q) << shift;
        pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
        pk |= __shfl_xor_sync(0xffffffffu, pk, 2);
        if ((lane & 3) == 0) {
            if (half == 0) {
                out.b0[b][c * 4 + t] = pk;
            } else {
                out.b1[b][c * 4 + t] = pk;
            }
        }
    }
    if (la_u) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lora_sum += __shfl_xor_sync(0xffffffffu, lora_sum, off);
        }
        if (lane == 0) {
            atomicAdd(lora_ax + col, lora_sum);
        }
    }
}

// Vectorized epilogue for unfused prefill SwiGLU: dst[i] = silu(gate[i]) * up[i]
static __global__ void __launch_bounds__(256) iq3u4_silu_mul_kernel(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        float * __restrict__ dst,
        const int64_t n) {
    const int64_t i4 = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i4 + 3 < n) {
        const float4 g = *(const float4 *) (gate + i4);
        const float4 u = *(const float4 *) (up + i4);
        *(float4 *) (dst + i4) = make_float4(
            iq3u4_silu(g.x) * u.x,
            iq3u4_silu(g.y) * u.y,
            iq3u4_silu(g.z) * u.z,
            iq3u4_silu(g.w) * u.w);
    } else {
        for (int64_t i = i4; i < n; ++i) {
            dst[i] = iq3u4_silu(gate[i]) * up[i];
        }
    }
}

// ---------------------------------------------------------------------------
// Per-unit metadata loaders
// ---------------------------------------------------------------------------
struct iq_unit_meta {
    float    d_lo, d_hi;
    float    dm_lo, dm_hi;
    uint2    d4_lo, d4_hi;
    uint4    s_lo, s_hi;
    uint32_t dm_lo_m, dm_hi_m;
};

template <int MODE>
static __device__ __forceinline__ iq_unit_meta iq_load_meta(const char * w, int64_t size, int64_t sc_idx) {
    iq_unit_meta m{};
    constexpr int64_t xq_b = iq_xq_u4_per_tu<MODE>();
    const char * xd_base = w + size * xq_b;
    if constexpr (MODE == 0 || MODE == 1 || MODE == 9) {
        const __half   * xd = (const __half *) xd_base;
        const uint32_t * xs = (const uint32_t *) (w + size * (xq_b + 2));
        m.d_lo   = __half2float(__ldg(xd + sc_idx));
        m.d_hi   = __half2float(__ldg(xd + sc_idx + 8));
        m.s_lo.x = __ldg(xs + sc_idx);
        m.s_hi.x = __ldg(xs + sc_idx + 8);
    } else if constexpr (MODE == 2 || MODE == 6) {
        const __half * xd = (const __half *) xd_base;
        const uint2  * xs = (const uint2 *) (w + size * (xq_b + 2));
        m.d_lo = __half2float(__ldg(xd + sc_idx));
        m.d_hi = __half2float(__ldg(xd + sc_idx + 8));
        uint2 v0 = __ldg(xs + sc_idx);
        uint2 v1 = __ldg(xs + sc_idx + 8);
        m.s_lo.x = v0.x; m.s_lo.y = v0.y;
        m.s_hi.x = v1.x; m.s_hi.y = v1.y;
    } else if constexpr (MODE == 3) {
        const __half   * xd = (const __half *) xd_base;
        const uint2    * xs = (const uint2 *) (w + size * (xq_b + 2));
        const uint32_t * xdlt = (const uint32_t *) (w + size * (xq_b + 10));
        m.d_lo = __half2float(__ldg(xd + sc_idx));
        m.d_hi = __half2float(__ldg(xd + sc_idx + 8));
        uint2 v0 = __ldg(xs + sc_idx);
        uint2 v1 = __ldg(xs + sc_idx + 8);
        m.s_lo.x = v0.x; m.s_lo.y = v0.y;
        m.s_hi.x = v1.x; m.s_hi.y = v1.y;
        m.dm_lo_m = __ldg(xdlt + sc_idx);
        m.dm_hi_m = __ldg(xdlt + sc_idx + 8);
    } else if constexpr (MODE == 4) {
        const __half * xd = (const __half *) xd_base;
        const uint4  * xs = (const uint4 *) (w + size * (xq_b + 2));
        m.d_lo = __half2float(__ldg(xd + sc_idx));
        m.d_hi = __half2float(__ldg(xd + sc_idx + 8));
        m.s_lo = __ldg(xs + sc_idx);
        m.s_hi = __ldg(xs + sc_idx + 8);
    } else if constexpr (MODE == 5 || MODE == 8) {
        const __half2 * xd = (const __half2 *) xd_base;
        const uint4   * xs = (const uint4 *) (w + size * (xq_b + 4));
        float2 f0 = __half22float2(__ldg(xd + sc_idx));
        float2 f1 = __half22float2(__ldg(xd + sc_idx + 8));
        m.d_lo = f0.x; m.dm_lo = f0.y;
        m.d_hi = f1.x; m.dm_hi = f1.y;
        m.s_lo = __ldg(xs + sc_idx);
        m.s_hi = __ldg(xs + sc_idx + 8);
    } else if constexpr (MODE == 10) {
        const uint4 * xd = (const uint4 *) xd_base;
        m.s_lo = __ldg(xd + sc_idx);
        m.s_hi = __ldg(xd + sc_idx + 8);
    } else {
        const uint2 * xd = (const uint2 *) xd_base;
        m.d4_lo = __ldg(xd + sc_idx);
        m.d4_hi = __ldg(xd + sc_idx + 8);
    }
    return m;
}

template <int NCG>
static __device__ __forceinline__ iq_unit_meta iq_load_meta_rt_any(int mode, const char * w, int64_t size, int64_t sc_idx) {
    switch (mode) {
        case 0: return iq_load_meta<0>(w, size, sc_idx);
        case 1: return iq_load_meta<1>(w, size, sc_idx);
        case 2: return iq_load_meta<2>(w, size, sc_idx);
        case 3: return iq_load_meta<3>(w, size, sc_idx);
        case 4: return iq_load_meta<4>(w, size, sc_idx);
        case 5: return iq_load_meta<5>(w, size, sc_idx);
        case 6: return iq_load_meta<6>(w, size, sc_idx);
        case 7: return iq_load_meta<7>(w, size, sc_idx);
        case 8: return iq_load_meta<8>(w, size, sc_idx);
        case 9: return iq_load_meta<9>(w, size, sc_idx);
        default: return iq_load_meta<10>(w, size, sc_idx);
    }
}

static __device__ __forceinline__ uint32_t u4_pick_word(const uint4 & v, int idx) {
    return (idx == 0) ? v.x : (idx == 1) ? v.y : (idx == 2) ? v.z : v.w;
}

static __device__ __forceinline__ float u4_pick_half(const uint4 & v, int idx) {
    uint32_t w = u4_pick_word(v, idx >> 1);
    uint16_t h = (idx & 1) ? (uint16_t) (w >> 16) : (uint16_t) (w & 0xFFFFu);
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ float u2_pick_half(const uint2 & v, int idx) {
    uint32_t w = (idx < 2) ? v.x : v.y;
    uint16_t h = (idx & 1) ? (uint16_t) (w >> 16) : (uint16_t) (w & 0xFFFFu);
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ uint32_t iq_pick_byte(const uint4 & v, int idx) {
    uint32_t w = u4_pick_word(v, idx >> 2);
    return (w >> (8 * (idx & 3))) & 0xFFu;
}

// ---------------------------------------------------------------------------
// Single-subblock MMA helper using register-cached activations
// ---------------------------------------------------------------------------
template <int MODE, int NCOLG>
static __device__ __forceinline__ void iq_sb_accum_reg(
        float (&acc)[NCOLG][4],
        uint32_t lo_w,
        uint32_t hi_w,
        const uint32_t (&ab0)[NCOLG],
        const uint32_t (&ab1)[NCOLG],
        const float2 (&da)[NCOLG],
        const float2 (&s0)[NCOLG],
        const float2 (&s1)[NCOLG],
        const iq_unit_meta & m,
        int sb,
        int t,
        int lut) {
    if constexpr (MODE == 0 || MODE == 1 || MODE == 6) {
        const uint32_t a0 = iq_decode4_4b<MODE>(lo_w & 0xFFFFu, lut);
        const uint32_t a2 = iq_decode4_4b<MODE>(lo_w >> 16, lut);
        const uint32_t a1 = iq_decode4_4b<MODE>(hi_w & 0xFFFFu, lut);
        const uint32_t a3 = iq_decode4_4b<MODE>(hi_w >> 16, lut);
        float sc_lo, sc_hi;
        if constexpr (MODE == 0 || MODE == 1) {
            sc_lo = m.d_lo * (float) (2 * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1);
            sc_hi = m.d_hi * (float) (2 * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1);
        } else {
            uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
            uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
            sc_lo = m.d_lo * (float) (int8_t) ((w0 >> (8 * (sb & 3))) & 0xFFu);
            sc_hi = m.d_hi * (float) (int8_t) ((w1 >> (8 * (sb & 3))) & 0xFFu);
        }
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += (sc_lo * da[cg].x) * (float) r[0];
            acc[cg][1] += (sc_lo * da[cg].y) * (float) r[1];
            acc[cg][2] += (sc_hi * da[cg].x) * (float) r[2];
            acc[cg][3] += (sc_hi * da[cg].y) * (float) r[3];
        }
    } else if constexpr (MODE == 8) {
        const uint32_t a0 = iq_decode4_4b<8>(lo_w & 0xFFFFu, 0);
        const uint32_t a2 = iq_decode4_4b<8>(lo_w >> 16, 0);
        const uint32_t a1 = iq_decode4_4b<8>(hi_w & 0xFFFFu, 0);
        const uint32_t a3 = iq_decode4_4b<8>(hi_w >> 16, 0);
        const float sc_lo = m.d_lo  * (float) iq_pick_byte(m.s_lo, sb);
        const float sc_hi = m.d_hi  * (float) iq_pick_byte(m.s_hi, sb);
        const float ml_lo = m.dm_lo * (float) iq_pick_byte(m.s_lo, 8 + sb);
        const float ml_hi = m.dm_hi * (float) iq_pick_byte(m.s_hi, 8 + sb);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            const float sx = s0[cg].x + s1[cg].x;
            const float sy = s0[cg].y + s1[cg].y;
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += (sc_lo * da[cg].x) * (float) r[0] - ml_lo * sx;
            acc[cg][1] += (sc_lo * da[cg].y) * (float) r[1] - ml_lo * sy;
            acc[cg][2] += (sc_hi * da[cg].x) * (float) r[2] - ml_hi * sx;
            acc[cg][3] += (sc_hi * da[cg].y) * (float) r[3] - ml_hi * sy;
        }
    } else if constexpr (MODE == 7) {
        const uint32_t a0 = (iq_unpack_2b_4( lo_w        & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a2 = (iq_unpack_2b_4((lo_w >>  8) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a1 = (iq_unpack_2b_4((lo_w >> 16) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a3 = (iq_unpack_2b_4((lo_w >> 24) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const float sc_lo = u2_pick_half(m.d4_lo, sb >> 1);
        const float sc_hi = u2_pick_half(m.d4_hi, sb >> 1);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += (sc_lo * da[cg].x) * (float) r[0];
            acc[cg][1] += (sc_lo * da[cg].y) * (float) r[1];
            acc[cg][2] += (sc_hi * da[cg].x) * (float) r[2];
            acc[cg][3] += (sc_hi * da[cg].y) * (float) r[3];
        }
    } else if constexpr (MODE == 9) {
        const uint32_t n_lo = (m.s_lo.x >> (4 * sb)) & 0xFu;
        const uint32_t n_hi = (m.s_hi.x >> (4 * sb)) & 0xFu;
        const uint32_t d_lo_neg = n_lo >> 3;
        const uint32_t d_hi_neg = n_hi >> 3;
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, d_lo_neg);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, d_lo_neg);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, d_hi_neg);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, d_hi_neg);
        const float sc_lo = m.d_lo * (float) (2 * (n_lo & 7u) + 1);
        const float sc_hi = m.d_hi * (float) (2 * (n_hi & 7u) + 1);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += (sc_lo * da[cg].x) * (float) r[0];
            acc[cg][1] += (sc_lo * da[cg].y) * (float) r[1];
            acc[cg][2] += (sc_hi * da[cg].x) * (float) r[2];
            acc[cg][3] += (sc_hi * da[cg].y) * (float) r[3];
        }
    } else if constexpr (MODE == 5) {
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int sh = (sb & 1) ? 16 : 0;
        const uint32_t b00 = (w0 >> (sh    )) & 0xFFu;
        const uint32_t b01 = (w0 >> (sh + 8)) & 0xFFu;
        const uint32_t b10 = (w1 >> (sh    )) & 0xFFu;
        const uint32_t b11 = (w1 >> (sh + 8)) & 0xFFu;
        const uint32_t a0 = iq_unpack_2b_4( lo_w        & 0xFFu) * (b00 & 0xFu);
        const uint32_t a2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) * (b01 & 0xFu);
        const uint32_t a1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) * (b10 & 0xFu);
        const uint32_t a3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) * (b11 & 0xFu);
        const float ml0_lo = m.dm_lo * (float) (b00 >> 4);
        const float ml1_lo = m.dm_lo * (float) (b01 >> 4);
        const float ml0_hi = m.dm_hi * (float) (b10 >> 4);
        const float ml1_hi = m.dm_hi * (float) (b11 >> 4);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += (m.d_lo * da[cg].x) * (float) r[0] - fmaf(ml0_lo, s0[cg].x, ml1_lo * s1[cg].x);
            acc[cg][1] += (m.d_lo * da[cg].y) * (float) r[1] - fmaf(ml0_lo, s0[cg].y, ml1_lo * s1[cg].y);
            acc[cg][2] += (m.d_hi * da[cg].x) * (float) r[2] - fmaf(ml0_hi, s0[cg].x, ml1_hi * s1[cg].x);
            acc[cg][3] += (m.d_hi * da[cg].y) * (float) r[3] - fmaf(ml0_hi, s0[cg].y, ml1_hi * s1[cg].y);
        }
    } else if constexpr (MODE == 4) {
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu) | (iq_spread_4bits_to_bytes( hi_w        & 0xFu) << 2);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  4) & 0xFu) << 2);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  8) & 0xFu) << 2);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >> 12) & 0xFu) << 2);
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int sh = (sb & 1) ? 16 : 0;
        const int s0_lo = (int) (int8_t) ((w0 >> (sh    )) & 0xFFu);
        const int s1_lo = (int) (int8_t) ((w0 >> (sh + 8)) & 0xFFu);
        const int s0_hi = (int) (int8_t) ((w1 >> (sh    )) & 0xFFu);
        const int s1_hi = (int) (int8_t) ((w1 >> (sh + 8)) & 0xFFu);
        const int has_m32 = __any_sync(0xffffffffu, (s0_lo == -32) || (s1_lo == -32) || (s0_hi == -32) || (s1_hi == -32));
        if (!has_m32) {
            const uint32_t a0 = iq_q3k_fold(u0, s0_lo);
            const uint32_t a2 = iq_q3k_fold(u2, s1_lo);
            const uint32_t a1 = iq_q3k_fold(u1, s0_hi);
            const uint32_t a3 = iq_q3k_fold(u3, s1_hi);
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                int r[4] = {0, 0, 0, 0};
                iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
                acc[cg][0] += (m.d_lo * da[cg].x) * (float) r[0];
                acc[cg][1] += (m.d_lo * da[cg].y) * (float) r[1];
                acc[cg][2] += (m.d_hi * da[cg].x) * (float) r[2];
                acc[cg][3] += (m.d_hi * da[cg].y) * (float) r[3];
            }
        } else {
            const uint32_t a0 = (u0 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a2 = (u2 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a1 = (u1 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a3 = (u3 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const float sc0_lo = m.d_lo * (float) s0_lo;
            const float sc1_lo = m.d_lo * (float) s1_lo;
            const float sc0_hi = m.d_hi * (float) s0_hi;
            const float sc1_hi = m.d_hi * (float) s1_hi;
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
                iq_mma_k16_s8(r0, a0, a1, ab0[cg]);
                iq_mma_k16_s8(r1, a2, a3, ab1[cg]);
                acc[cg][0] += da[cg].x * fmaf(sc0_lo, (float) r0[0], sc1_lo * (float) r1[0]);
                acc[cg][1] += da[cg].y * fmaf(sc0_lo, (float) r0[1], sc1_lo * (float) r1[1]);
                acc[cg][2] += da[cg].x * fmaf(sc0_hi, (float) r0[2], sc1_hi * (float) r1[2]);
                acc[cg][3] += da[cg].y * fmaf(sc0_hi, (float) r0[3], sc1_hi * (float) r1[3]);
            }
        }
    } else if constexpr (MODE == 2) {
        const uint32_t a0 = iq_decode_iq2_3b( lo_w        & 0xFFu,  hi_w        & 0xFu);
        const uint32_t a2 = iq_decode_iq2_3b((lo_w >>  8) & 0xFFu, (hi_w >>  4) & 0xFu);
        const uint32_t a1 = iq_decode_iq2_3b((lo_w >> 16) & 0xFFu, (hi_w >>  8) & 0xFu);
        const uint32_t a3 = iq_decode_iq2_3b((lo_w >> 24) & 0xFFu, (hi_w >> 12) & 0xFu);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int sh = 8 * (sb & 3);
        const float sc0_lo = m.d_lo * (float) (2 * ((w0 >> (sh    )) & 0xFu) + 1);
        const float sc1_lo = m.d_lo * (float) (2 * ((w0 >> (sh + 4)) & 0xFu) + 1);
        const float sc0_hi = m.d_hi * (float) (2 * ((w1 >> (sh    )) & 0xFu) + 1);
        const float sc1_hi = m.d_hi * (float) (2 * ((w1 >> (sh + 4)) & 0xFu) + 1);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
            iq_mma_k16_s8(r0, a0, a1, ab0[cg]);
            iq_mma_k16_s8(r1, a2, a3, ab1[cg]);
            acc[cg][0] += da[cg].x * fmaf(sc0_lo, (float) r0[0], sc1_lo * (float) r1[0]);
            acc[cg][1] += da[cg].y * fmaf(sc0_lo, (float) r0[1], sc1_lo * (float) r1[1]);
            acc[cg][2] += da[cg].x * fmaf(sc0_hi, (float) r0[2], sc1_hi * (float) r1[2]);
            acc[cg][3] += da[cg].y * fmaf(sc0_hi, (float) r0[3], sc1_hi * (float) r1[3]);
        }
    } else {
        const int bit0 = sb * 4 + (t >> 1);
        const int bit1 = sb * 4 + 2 + (t >> 1);
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, (m.dm_lo_m >> bit0) & 1u);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, (m.dm_lo_m >> bit1) & 1u);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, (m.dm_hi_m >> bit0) & 1u);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, (m.dm_hi_m >> bit1) & 1u);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int sh = 8 * (sb & 3);
        const float sc0_lo = m.d_lo * (float) (2 * ((w0 >> (sh    )) & 0xFu) + 1);
        const float sc1_lo = m.d_lo * (float) (2 * ((w0 >> (sh + 4)) & 0xFu) + 1);
        const float sc0_hi = m.d_hi * (float) (2 * ((w1 >> (sh    )) & 0xFu) + 1);
        const float sc1_hi = m.d_hi * (float) (2 * ((w1 >> (sh + 4)) & 0xFu) + 1);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
            iq_mma_k16_s8(r0, a0, a1, ab0[cg]);
            iq_mma_k16_s8(r1, a2, a3, ab1[cg]);
            acc[cg][0] += da[cg].x * fmaf(sc0_lo, (float) r0[0], sc1_lo * (float) r1[0]);
            acc[cg][1] += da[cg].y * fmaf(sc0_lo, (float) r0[1], sc1_lo * (float) r1[1]);
            acc[cg][2] += da[cg].x * fmaf(sc0_hi, (float) r0[2], sc1_hi * (float) r1[2]);
            acc[cg][3] += da[cg].y * fmaf(sc0_hi, (float) r0[3], sc1_hi * (float) r1[3]);
        }
    }
}

template <int MODE, int NCOLG>
static __device__ __forceinline__ void iq_load_sb_act(
        uint32_t (&ab0)[NCOLG],
        uint32_t (&ab1)[NCOLG],
        float2 (&da)[NCOLG],
        float2 (&s0)[NCOLG],
        float2 (&s1)[NCOLG],
        const iq8_act * __restrict__ act_arr,
        const iq8_sum * __restrict__ sum_arr,
        int sb,
        int lane,
        int t) {
#pragma unroll
    for (int cg = 0; cg < NCOLG; ++cg) {
        ab0[cg] = act_arr[cg].b0[sb][lane];
        ab1[cg] = act_arr[cg].b1[sb][lane];
        da[cg]  = act_arr[cg].d[sb][t];
        if constexpr (MODE == 5 || MODE == 8) {
            s0[cg] = __half22float2(sum_arr[cg].sum16[sb * 2    ][t]);
            s1[cg] = __half22float2(sum_arr[cg].sum16[sb * 2 + 1][t]);
        }
    }
}

// Streamed multi-tile processor: loads 1 pair / 1 chunk at a time to keep registers low & 0 spills!
template <int MODE, int NCOLG, int NT>
static __device__ __forceinline__ void iq_process_unit_mt(
        float (&acc)[NT][NCOLG][4],
        const uint4 * (&xq_base)[NT],
        int u,
        const iq8_act * __restrict__ act_arr,
        const iq8_sum * __restrict__ sum_arr,
        int lane,
        int t,
        const iq_unit_meta (&m)[NT],
        int lut) {
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    uint32_t ab0[NCOLG], ab1[NCOLG];
    float2   da[NCOLG], s0[NCOLG], s1[NCOLG];

    if constexpr (stride == 256) {
#pragma unroll 1
        for (int sb = 0; sb < 8; ++sb) {
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb, lane, t);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const uint4 w = iq3u4_ld_u4(xq_base[k] + (int64_t) u * 256 + sb * 32);
                const float sc_lo = u4_pick_half(m[k].s_lo, sb);
                const float sc_hi = u4_pick_half(m[k].s_hi, sb);
#pragma unroll
                for (int cg = 0; cg < NCOLG; ++cg) {
                    int r[4] = {0, 0, 0, 0};
                    iq_mma_k32_s8(r, w.x, w.y, w.z, w.w, ab0[cg], ab1[cg]);
                    acc[k][cg][0] += (sc_lo * da[cg].x) * (float) r[0];
                    acc[k][cg][1] += (sc_lo * da[cg].y) * (float) r[1];
                    acc[k][cg][2] += (sc_hi * da[cg].x) * (float) r[2];
                    acc[k][cg][3] += (sc_hi * da[cg].y) * (float) r[3];
                }
            }
        }
    } else if constexpr (stride == 128) {
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            uint4 pr[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                pr[k] = iq3u4_ld_u4(xq_base[k] + (int64_t) u * 128 + p * 32);
            }
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, p * 2, lane, t);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                iq_sb_accum_reg<MODE, NCOLG>(acc[k], pr[k].x, pr[k].y, ab0, ab1, da, s0, s1, m[k], p * 2, t, lut);
            }
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, p * 2 + 1, lane, t);
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                iq_sb_accum_reg<MODE, NCOLG>(acc[k], pr[k].z, pr[k].w, ab0, ab1, da, s0, s1, m[k], p * 2 + 1, t, lut);
            }
        }
    } else if constexpr (stride == 64) {
#pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            uint4 ch[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                ch[k] = iq3u4_ld_u4(xq_base[k] + (int64_t) u * 64 + c * 32);
            }
            const int sb0 = c * 4;
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 0, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].x, 0u, ab0, ab1, da, s0, s1, m[k], sb0 + 0, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 1, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].y, 0u, ab0, ab1, da, s0, s1, m[k], sb0 + 1, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 2, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].z, 0u, ab0, ab1, da, s0, s1, m[k], sb0 + 2, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 3, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].w, 0u, ab0, ab1, da, s0, s1, m[k], sb0 + 3, t, lut);
        }
    } else {
        uint4 hi[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            hi[k] = iq3u4_ld_u4(xq_base[k] + (int64_t) u * 96 + 64);
        }
#pragma unroll 1
        for (int c = 0; c < 2; ++c) {
            uint4 ch[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                ch[k] = iq3u4_ld_u4(xq_base[k] + (int64_t) u * 96 + c * 32);
            }
            const int sb0 = c * 4;
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 0, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].x, (c ? hi[k].z : hi[k].x) & 0xFFFFu, ab0, ab1, da, s0, s1, m[k], sb0 + 0, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 1, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].y, (c ? hi[k].z : hi[k].x) >> 16,     ab0, ab1, da, s0, s1, m[k], sb0 + 1, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 2, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].z, (c ? hi[k].w : hi[k].y) & 0xFFFFu, ab0, ab1, da, s0, s1, m[k], sb0 + 2, t, lut);
            iq_load_sb_act<MODE, NCOLG>(ab0, ab1, da, s0, s1, act_arr, sum_arr, sb0 + 3, lane, t);
            for (int k = 0; k < NT; ++k) iq_sb_accum_reg<MODE, NCOLG>(acc[k], ch[k].w, (c ? hi[k].w : hi[k].y) >> 16,     ab0, ab1, da, s0, s1, m[k], sb0 + 3, t, lut);
        }
    }
}

template <int NCOLG>
static __device__ __forceinline__ void iq_process_unit_1t_rt(
        int mode,
        float (&acc)[NCOLG][4],
        const uint4 * xq_base,
        int u,
        const iq8_act * __restrict__ act_arr,
        const iq8_sum * __restrict__ sum_arr,
        int lane,
        int t,
        const iq_unit_meta & m,
        int lut) {
    const uint4 * arr[1] = { xq_base };
    float a1[1][NCOLG][4];
    iq_unit_meta m1[1] = { m };
#pragma unroll
    for (int c = 0; c < NCOLG; ++c) {
        a1[0][c][0] = acc[c][0]; a1[0][c][1] = acc[c][1]; a1[0][c][2] = acc[c][2]; a1[0][c][3] = acc[c][3];
    }
    switch (mode) {
        case 0: iq_process_unit_mt<0, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 1: iq_process_unit_mt<1, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 2: iq_process_unit_mt<2, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 3: iq_process_unit_mt<3, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 4: iq_process_unit_mt<4, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 5: iq_process_unit_mt<5, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 6: iq_process_unit_mt<6, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 7: iq_process_unit_mt<7, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 8: iq_process_unit_mt<8, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        case 9: iq_process_unit_mt<9, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
        default: iq_process_unit_mt<10, NCOLG, 1>(a1, arr, u, act_arr, sum_arr, lane, t, m1, lut); break;
    }
#pragma unroll
    for (int c = 0; c < NCOLG; ++c) {
        acc[c][0] = a1[0][c][0]; acc[c][1] = a1[0][c][1]; acc[c][2] = a1[0][c][2]; acc[c][3] = a1[0][c][3];
    }
}

// ---------------------------------------------------------------------------
// Decode kernel: nw=2, nv=2 (0% imbalance on nu=26/16/52/68, 2x smaller shmem!)
// ---------------------------------------------------------------------------
template <int NCG, int MODE, int NT>
static __global__ void __launch_bounds__(128, 1) iq3u4_decode_kernel(
        const __grid_constant__ iq3u4_mats mats,
        const iq8_act * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        const float * __restrict__ lora_ax,
        const float * __restrict__ lora_b,
        const float lora_scale,
        const int nu,
        const int ncol) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;  // 0..1 (K-split)
    const int iv   = threadIdx.y >> 1; // 0..1 (vertical tile groups)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (MODE == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;

    int im = 0, b = blockIdx.x;
    if (mats.n > 1) {
        while (b >= (mats.tiles[im] + 2 * NT - 1) / (2 * NT)) {
            b -= (mats.tiles[im++] + 2 * NT - 1) / (2 * NT);
        }
    }
    const int tile0 = (b * 2 + iv) * NT;
    const char * w0 = mats.w[im];
    float * dst = mats.dst[im];
    const int tiles = mats.tiles[im];
    const int64_t dst_stride = mats.dst_stride[im];
    const int64_t size = (int64_t) tiles * nu * 16;
    constexpr int stride = iq_xq_u4_per_tu<MODE>();

    const uint4 * xq[NT];
    int tile_i[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        tile_i[k] = min(tile0 + k, tiles - 1);
        xq[k] = (const uint4 *) w0 + (int64_t) tile_i[k] * nu * stride + lane;
    }

    float acc[NT][NCG][4] = {};

    for (int u = iw; u < nu; u += 2) {
        iq_unit_meta m[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            m[k] = iq_load_meta<MODE>(w0, size, ((int64_t) tile_i[k] * nu + u) * 16 + g);
        }
        const iq8_act * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (MODE == 5 || MODE == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
        iq_process_unit_mt<MODE, NCG, NT>(acc, xq, u, act_u, sum_u, lane, t, m, lut);
    }

    __shared__ float sh[2][NT][NCG][4][32];
    if (iw == 1) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sh[iv][k][cg][i][lane] = acc[k][cg][i];
                }
            }
        }
    }
    __syncthreads();
    if (iw != 0) {
        return;
    }

#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (tile0 + k >= tiles) {
            continue;
        }
        const int r0 = (tile0 + k) * 16 + g;
        const int r1 = r0 + 8;
        const float b_lo = lora_b ? (__ldg(lora_b + r0) * lora_scale) : 0.0f;
        const float b_hi = lora_b ? (__ldg(lora_b + r1) * lora_scale) : 0.0f;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const int c0 = cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            float v0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v0[i] = acc[k][cg][i] + sh[iv][k][cg][i][lane];
            }
            if (c0 < ncol) {
                if (lora_b) {
                    const float ax0 = __ldg(lora_ax + c0);
                    v0[0] = fmaf(b_lo, ax0, v0[0]);
                    v0[2] = fmaf(b_hi, ax0, v0[2]);
                }
                dst[(int64_t) c0 * dst_stride + r0] = v0[0];
                dst[(int64_t) c0 * dst_stride + r1] = v0[2];
            }
            if (c1 < ncol) {
                if (lora_b) {
                    const float ax1 = __ldg(lora_ax + c1);
                    v0[1] = fmaf(b_lo, ax1, v0[1]);
                    v0[3] = fmaf(b_hi, ax1, v0[3]);
                }
                dst[(int64_t) c1 * dst_stride + r0] = v0[1];
                dst[(int64_t) c1 * dst_stride + r1] = v0[3];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// DFlash-2 partial shortlist for IQ4X_U4: nw=2, nv=2, NT=2 => 64 rows/CTA
// ---------------------------------------------------------------------------
template <int NCG>
static __global__ void __launch_bounds__(128) iq3u4_decode_part_iq4x_kernel(
        const __grid_constant__ iq3u4_mats mats,
        const iq8_act * __restrict__ act,
        const int nu,
        const int ncol) {
    constexpr int NT = 2;
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (int) d_kvalues_iq4nl[lane & 15];

    const char * w0 = mats.w[0];
    float * dst = mats.dst[0];
    const int tiles = mats.tiles[0];
    const int64_t dst_stride = mats.dst_stride[0];
    const int64_t size = (int64_t) tiles * nu * 16;
    const int tile0 = (blockIdx.x * 2 + iv) * NT;

    const uint4 * xq[NT];
    int tile_i[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        tile_i[k] = min(tile0 + k, tiles - 1);
        xq[k] = (const uint4 *) w0 + (int64_t) tile_i[k] * nu * 128 + lane;
    }

    float acc[NT][NCG][4] = {};

    for (int iu = iw; iu < mats.n_units; iu += 2) {
        const int u = (int) mats.units[iu];
        iq_unit_meta m[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            m[k] = iq_load_meta<6>(w0, size, ((int64_t) tile_i[k] * nu + u) * 16 + g);
        }
        iq_process_unit_mt<6, NCG, NT>(acc, xq, u, act + (int64_t) u * NCG, nullptr, lane, t, m, lut);
    }

    __shared__ float sh[2][NT][NCG][4][32];
    __shared__ u4_max sh_max[2][NCG][2][4];
    if (iw == 1) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sh[iv][k][cg][i][lane] = acc[k][cg][i];
                }
            }
        }
    }
    __syncthreads();

    if (iw == 0) {
        float sum[NT][NCG][4];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[k][cg][i] = acc[k][cg][i] + sh[iv][k][cg][i][lane];
                }
            }
        }

#pragma unroll
        for (int c = 0; c < NCG * 2; ++c) {
            const int col = min(c / 2 * 8 + 2 * t + (c & 1), ncol - 1);
            float coef[6];
            *(float4 *) coef       = *(const float4 *) (mats.coef + col * 8);
            *(float2 *) (coef + 4) = *(const float2 *) (mats.coef + col * 8 + 4);
#pragma unroll
            for (int k = 0; k < NT * 2; ++k) {
                const int row = min(tile0 + k / 2, tiles - 1) * 16 + g + 8 * (k & 1);
                sum[k / 2][c / 2][(k & 1) * 2 + (c & 1)] += u4_estimate(mats.rows[row], coef);
            }
        }

#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (tile0 + k >= tiles) {
                continue;
            }
            const int r0 = (tile0 + k) * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                const int c0 = cg * 8 + 2 * t;
                const int c1 = c0 + 1;
                if (c0 < ncol) {
                    dst[(int64_t) c0 * dst_stride + r0] = sum[k][cg][0];
                    dst[(int64_t) c0 * dst_stride + r1] = sum[k][cg][2];
                }
                if (c1 < ncol) {
                    dst[(int64_t) c1 * dst_stride + r0] = sum[k][cg][1];
                    dst[(int64_t) c1 * dst_stride + r1] = sum[k][cg][3];
                }
            }
        }

#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u4_max m = { -INFINITY, 0x7fffffff };
#pragma unroll
                for (int k = 0; k < 2 * NT; ++k) {
                    const u4_max x = { sum[k / 2][cg][(k & 1) * 2 + i], (tile0 + k / 2) * 16 + g + 8 * (k & 1) };
                    m = (tile0 + k / 2 < tiles && u4_greater(x, m)) ? x : m;
                }
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    const u4_max x = { __shfl_xor_sync(0xffffffffu, m.v, o), __shfl_xor_sync(0xffffffffu, m.id, o) };
                    m = u4_greater(x, m) ? x : m;
                }
                if (g == 0) {
                    sh_max[iv][cg][i][t] = m;
                }
            }
        }
    }
    __syncthreads();
    if (iv == 0 && iw == 0 && g == 0) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int col = cg * 8 + 2 * t + i;
                if (col < ncol) {
                    const u4_max a = sh_max[0][cg][i][t];
                    const u4_max b = sh_max[1][cg][i][t];
                    mats.maxima[(int64_t) col * gridDim.x + blockIdx.x] = u4_greater(a, b) ? a : b;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Heterogeneous Multi-Mode Single-Grid Decode Kernel (nw=2, nv=2, NT=1)
// Dispatches mode ONCE per CTA before the K-loop (0% warp divergence).
// ---------------------------------------------------------------------------
template <int NCG, int MODE>
static __device__ __forceinline__ void iq_decode_hetero_loop(
        float (&acc)[NCG][4],
        const char * __restrict__ w0,
        const iq8_act * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        const int64_t size,
        const int tile_i,
        const int nu,
        const int iw,
        const int lane,
        const int g,
        const int t,
        const int lut) {
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    const uint4 * xq[1] = { (const uint4 *) w0 + (int64_t) tile_i * nu * stride + lane };
    for (int u = iw; u < nu; u += 2) {
        iq_unit_meta m[1] = { iq_load_meta<MODE>(w0, size, ((int64_t) tile_i * nu + u) * 16 + g) };
        const iq8_act * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (MODE == 5 || MODE == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
        float a1[1][NCG][4];
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            a1[0][cg][0] = acc[cg][0]; a1[0][cg][1] = acc[cg][1];
            a1[0][cg][2] = acc[cg][2]; a1[0][cg][3] = acc[cg][3];
        }
        iq_process_unit_mt<MODE, NCG, 1>(a1, xq, u, act_u, sum_u, lane, t, m, lut);
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            acc[cg][0] = a1[0][cg][0]; acc[cg][1] = a1[0][cg][1];
            acc[cg][2] = a1[0][cg][2]; acc[cg][3] = a1[0][cg][3];
        }
    }
}

template <int NCG>
static __global__ void __launch_bounds__(128, 1) iq3u4_decode_hetero_kernel(
        const __grid_constant__ iq3u4_mats mats,
        const iq8_act * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        const int nu,
        const int ncol) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (int) d_kvalues_iq4nl[lane & 15];

    int im = 0, b = blockIdx.x;
    while (b >= (mats.tiles[im] + 1) / 2) {
        b -= (mats.tiles[im++] + 1) / 2;
    }
    const int tile0 = b * 2 + iv;
    const char * w0 = mats.w[im];
    float * dst = mats.dst[im];
    const int tiles = mats.tiles[im];
    const int64_t dst_stride = mats.dst_stride[im];
    const int mode = mats.mode[im];
    const int64_t size = (int64_t) tiles * nu * 16;
    const int tile_i = min(tile0, tiles - 1);

    float acc[NCG][4] = {};
    if (tile0 < tiles) {
        switch (mode) {
            case 0:  iq_decode_hetero_loop<NCG, 0 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 1:  iq_decode_hetero_loop<NCG, 1 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 2:  iq_decode_hetero_loop<NCG, 2 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 3:  iq_decode_hetero_loop<NCG, 3 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 4:  iq_decode_hetero_loop<NCG, 4 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 5:  iq_decode_hetero_loop<NCG, 5 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 6:  iq_decode_hetero_loop<NCG, 6 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 7:  iq_decode_hetero_loop<NCG, 7 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 8:  iq_decode_hetero_loop<NCG, 8 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 9:  iq_decode_hetero_loop<NCG, 9 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            default: iq_decode_hetero_loop<NCG, 10>(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
        }
    }

    __shared__ float sh[2][NCG][4][32];
    if (iw == 1) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sh[iv][cg][i][lane] = acc[cg][i];
            }
        }
    }
    __syncthreads();
    if (iw != 0 || tile0 >= tiles) {
        return;
    }
    const int r0 = tile0 * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int c0 = cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (c0 < ncol) {
            dst[(int64_t) c0 * dst_stride + r0] = acc[cg][0] + sh[iv][cg][0][lane];
            dst[(int64_t) c0 * dst_stride + r1] = acc[cg][2] + sh[iv][cg][2][lane];
        }
        if (c1 < ncol) {
            dst[(int64_t) c1 * dst_stride + r0] = acc[cg][1] + sh[iv][cg][1][lane];
            dst[(int64_t) c1 * dst_stride + r1] = acc[cg][3] + sh[iv][cg][3][lane];
        }
    }
}

// ---------------------------------------------------------------------------
// Direct iq8_act epilogue quantizer for fused SwiGLU -> ffn_down (32 rows/CTA)
// ---------------------------------------------------------------------------
template <int NCG, bool WRITE_SUM_OUT>
static __device__ __forceinline__ void iq3u4_epilogue_quant_iq8(
        const float (&s_out)[NCG * 8][32],
        iq8_act * __restrict__ down_act,
        iq8_sum * __restrict__ down_sum,
        const int ncol,
        const int wid,
        const int lane) {
    const int u_down  = blockIdx.x >> 3;
    const int sb_down = blockIdx.x & 7;
    const int half    = lane >> 4;
    const int tt      = (lane >> 2) & 3;
    const int shift   = (lane & 3) * 8;

    for (int c = wid; c < NCG * 8; c += 4) {
        const bool valid = (c < ncol);
        const float v = valid ? s_out[c][lane] : 0.0f;
        const int64_t a_idx = (int64_t) u_down * NCG + (c >> 3);
        const int c_in = c & 7;

        if constexpr (WRITE_SUM_OUT) {
            float s16 = v;
            s16 += __shfl_xor_sync(0xffffffffu, s16, 8);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 4);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
            s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
            if ((lane & 15) == 0) {
                __half * sp = (__half *) &down_sum[a_idx].sum16[sb_down * 2 + half][c_in >> 1];
                sp[c_in & 1] = __float2half(s16);
            }
        }

        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d   = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const int   q   = valid ? max(-127, min(127, __float2int_rn(v * inv))) : 0;

        uint32_t pk = ((uint32_t) (uint8_t) (int8_t) q) << shift;
        pk |= __shfl_xor_sync(0xffffffffu, pk, 1);
        pk |= __shfl_xor_sync(0xffffffffu, pk, 2);

        if ((lane & 3) == 0) {
            if (half == 0) {
                down_act[a_idx].b0[sb_down][c_in * 4 + tt] = pk;
            } else {
                down_act[a_idx].b1[sb_down][c_in * 4 + tt] = pk;
            }
        }
        if (lane == 0) {
            float * d_ptr = (float *) &down_act[a_idx].d[sb_down][c_in >> 1];
            d_ptr[c_in & 1] = d;
        }
    }
}

// ---------------------------------------------------------------------------
// Compile-time specialized SwiGLU Decode kernel (nw=2, nv=2) for hot pairs
// ---------------------------------------------------------------------------
template <int NCG, int M0, int M1, int NT, bool WRITE_IQ8 = false, bool WRITE_SUM_OUT = false>
static __global__ void __launch_bounds__(128) iq3u4_decode_swiglu_exact_kernel(
        const char * __restrict__ w0,
        const char * __restrict__ w1,
        const iq8_act * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        float * __restrict__ dst,
        iq8_act * __restrict__ down_act,
        iq8_sum * __restrict__ down_sum,
        const int tiles,
        const int nu,
        const int ncol,
        const int64_t dst_stride) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (M0 == 6 || M1 == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;

    const int tile0 = (blockIdx.x * 2 + iv) * NT;
    const int64_t size = (int64_t) tiles * nu * 16;
    const uint4 * xq0[NT];
    const uint4 * xq1[NT];
    int tile_i[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        tile_i[k] = min(tile0 + k, tiles - 1);
        xq0[k] = (const uint4 *) w0 + (int64_t) tile_i[k] * nu * iq_xq_u4_per_tu<M0>() + lane;
        xq1[k] = (const uint4 *) w1 + (int64_t) tile_i[k] * nu * iq_xq_u4_per_tu<M1>() + lane;
    }

    float acc0[NT][NCG][4] = {};
    float acc1[NT][NCG][4] = {};

    for (int u = iw; u < nu; u += 2) {
        const iq8_act * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (M0 == 5 || M0 == 8 || M1 == 5 || M1 == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
        iq_unit_meta m0[NT], m1[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int64_t sc_idx = ((int64_t) tile_i[k] * nu + u) * 16 + g;
            m0[k] = iq_load_meta<M0>(w0, size, sc_idx);
            m1[k] = iq_load_meta<M1>(w1, size, sc_idx);
        }
        iq_process_unit_mt<M0, NCG, NT>(acc0, xq0, u, act_u, (M0 == 5 || M0 == 8) ? sum_u : nullptr, lane, t, m0, lut);
        iq_process_unit_mt<M1, NCG, NT>(acc1, xq1, u, act_u, (M1 == 5 || M1 == 8) ? sum_u : nullptr, lane, t, m1, lut);
    }

    __shared__ union {
        struct {
            float sh0[2][NT][NCG][4][32];
            float sh1[2][NT][NCG][4][32];
        } red;
        float s_out[NCG * 8][32];
    } sm;

    if (iw == 1) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sm.red.sh0[iv][k][cg][i][lane] = acc0[k][cg][i];
                    sm.red.sh1[iv][k][cg][i][lane] = acc1[k][cg][i];
                }
            }
        }
    }
    __syncthreads();

    if constexpr (WRITE_IQ8) {
        static_assert(NT == 1, "WRITE_IQ8 requires NT==1 (32 rows/CTA)");
        float v_save[NCG][4];
        if (iw == 0) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float a = acc0[0][cg][i] + sm.red.sh0[iv][0][cg][i][lane];
                    float b = acc1[0][cg][i] + sm.red.sh1[iv][0][cg][i][lane];
                    v_save[cg][i] = iq3u4_silu(a) * b;
                }
            }
        }
        __syncthreads();
        if (iw == 0) {
            const int rl0 = iv * 16 + g;
            const int rl1 = rl0 + 8;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                const int c0 = cg * 8 + 2 * t;
                sm.s_out[c0    ][rl0] = v_save[cg][0];
                sm.s_out[c0 + 1][rl0] = v_save[cg][1];
                sm.s_out[c0    ][rl1] = v_save[cg][2];
                sm.s_out[c0 + 1][rl1] = v_save[cg][3];
            }
        }
        __syncthreads();
        iq3u4_epilogue_quant_iq8<NCG, WRITE_SUM_OUT>(sm.s_out, down_act, down_sum, ncol, threadIdx.y, lane);
        return;
    }

    if (iw != 0) {
        return;
    }

#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (tile0 + k >= tiles) {
            continue;
        }
        const int r0 = (tile0 + k) * 16 + g;
        const int r1 = r0 + 8;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const int c0 = cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            float v0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = acc0[k][cg][i] + sm.red.sh0[iv][k][cg][i][lane];
                float b = acc1[k][cg][i] + sm.red.sh1[iv][k][cg][i][lane];
                v0[i] = iq3u4_silu(a) * b;
            }
            if (c0 < ncol) {
                dst[(int64_t) c0 * dst_stride + r0] = v0[0];
                dst[(int64_t) c0 * dst_stride + r1] = v0[2];
            }
            if (c1 < ncol) {
                dst[(int64_t) c1 * dst_stride + r0] = v0[1];
                dst[(int64_t) c1 * dst_stride + r1] = v0[3];
            }
        }
    }
}

// Streamlined runtime fallback for rare SwiGLU pairs (nw=2, nv=2, NT=1)
template <int NCG, bool WRITE_IQ8 = false, bool WRITE_SUM_OUT = false>
static __global__ void __launch_bounds__(128, 1) iq3u4_decode_swiglu_rt_kernel(
        const char * __restrict__ w0,
        const char * __restrict__ w1,
        const int mode0,
        const int mode1,
        const iq8_act * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        float * __restrict__ dst,
        iq8_act * __restrict__ down_act,
        iq8_sum * __restrict__ down_sum,
        const int tiles,
        const int nu,
        const int ncol,
        const int64_t dst_stride) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (int) d_kvalues_iq4nl[lane & 15];

    const int tile = blockIdx.x * 2 + iv;
    const bool valid = (tile < tiles);
    const int64_t size = (int64_t) tiles * nu * 16;
    const uint4 * xq0  = (const uint4 *) w0 + (int64_t) min(tile, tiles - 1) * nu * iq_xq_u4_per_tu_rt(mode0) + lane;
    const uint4 * xq1  = (const uint4 *) w1 + (int64_t) min(tile, tiles - 1) * nu * iq_xq_u4_per_tu_rt(mode1) + lane;

    float acc0[NCG][4] = {};
    float acc1[NCG][4] = {};

    if (valid) {
        for (int u = iw; u < nu; u += 2) {
            const int64_t sc_idx = ((int64_t) tile * nu + u) * 16 + g;
            const iq_unit_meta m0 = iq_load_meta_rt_any<NCG>(mode0, w0, size, sc_idx);
            const iq_unit_meta m1 = iq_load_meta_rt_any<NCG>(mode1, w1, size, sc_idx);
            const iq8_act * act_u = act + (int64_t) u * NCG;
            const iq8_sum * sum_u = sum_in ? (sum_in + (int64_t) u * NCG) : nullptr;
            iq_process_unit_1t_rt<NCG>(mode0, acc0, xq0, u, act_u, sum_u, lane, t, m0, lut);
            iq_process_unit_1t_rt<NCG>(mode1, acc1, xq1, u, act_u, sum_u, lane, t, m1, lut);
        }
    }

    __shared__ union {
        struct {
            float sh0[2][NCG][4][32];
            float sh1[2][NCG][4][32];
        } red;
        float s_out[NCG * 8][32];
    } sm;

    if (iw == 1) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sm.red.sh0[iv][cg][i][lane] = acc0[cg][i];
                sm.red.sh1[iv][cg][i][lane] = acc1[cg][i];
            }
        }
    }
    __syncthreads();

    if constexpr (WRITE_IQ8) {
        float v_save[NCG][4];
        if (iw == 0) {
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v_save[cg][i] = iq3u4_silu(acc0[cg][i] + sm.red.sh0[iv][cg][i][lane]) * (acc1[cg][i] + sm.red.sh1[iv][cg][i][lane]);
                }
            }
        }
        __syncthreads();
        if (iw == 0) {
            const int rl0 = iv * 16 + g;
            const int rl1 = rl0 + 8;
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                const int c0 = cg * 8 + 2 * t;
                sm.s_out[c0    ][rl0] = v_save[cg][0];
                sm.s_out[c0 + 1][rl0] = v_save[cg][1];
                sm.s_out[c0    ][rl1] = v_save[cg][2];
                sm.s_out[c0 + 1][rl1] = v_save[cg][3];
            }
        }
        __syncthreads();
        iq3u4_epilogue_quant_iq8<NCG, WRITE_SUM_OUT>(sm.s_out, down_act, down_sum, ncol, threadIdx.y, lane);
        return;
    }

    if (iw != 0 || !valid) {
        return;
    }
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int c0 = cg * 8 + 2 * t;
        const int c1 = c0 + 1;
        float v0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v0[i] = iq3u4_silu(acc0[cg][i] + sm.red.sh0[iv][cg][i][lane]) * (acc1[cg][i] + sm.red.sh1[iv][cg][i][lane]);
        }
        if (c0 < ncol) {
            dst[(int64_t) c0 * dst_stride + r0] = v0[0];
            dst[(int64_t) c0 * dst_stride + r1] = v0[2];
        }
        if (c1 < ncol) {
            dst[(int64_t) c1 * dst_stride + r0] = v0[1];
            dst[(int64_t) c1 * dst_stride + r1] = v0[3];
        }
    }
}

// ---------------------------------------------------------------------------
// Per-256 Pure-INT32 Prefill GEMM (256 threads, 16.6 KB smem, 128x64/CTA)
// ---------------------------------------------------------------------------
template <int MODE>
static __device__ __forceinline__ void iq_p256_sb_accum(
        int (&q_acc)[8][4],
        float (&acc)[8][4],
        uint32_t lo_w,
        uint32_t hi_w,
        const iq8_act_p256 * __restrict__ sh,
        const iq8_sum * __restrict__ sh_sum,
        const iq_unit_meta & m,
        int sb,
        int lane,
        int t,
        int lut) {
    if constexpr (MODE == 0 || MODE == 1 || MODE == 6) {
        const uint32_t a0 = iq_decode4_4b<MODE>(lo_w & 0xFFFFu, lut);
        const uint32_t a2 = iq_decode4_4b<MODE>(lo_w >> 16, lut);
        const uint32_t a1 = iq_decode4_4b<MODE>(hi_w & 0xFFFFu, lut);
        const uint32_t a3 = iq_decode4_4b<MODE>(hi_w >> 16, lut);
        int sc_lo, sc_hi;
        if constexpr (MODE == 0 || MODE == 1) {
            sc_lo = (int) (2 * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1);
            sc_hi = (int) (2 * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1);
        } else {
            uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
            uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
            sc_lo = (int) (int8_t) ((w0 >> (8 * (sb & 3))) & 0xFFu);
            sc_hi = (int) (int8_t) ((w1 >> (8 * (sb & 3))) & 0xFFu);
        }
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            q_acc[cg][0] += sc_lo * r[0];
            q_acc[cg][1] += sc_lo * r[1];
            q_acc[cg][2] += sc_hi * r[2];
            q_acc[cg][3] += sc_hi * r[3];
        }
    } else if constexpr (MODE == 8) {
        const uint32_t a0 = iq_decode4_4b<8>(lo_w & 0xFFFFu, 0);
        const uint32_t a2 = iq_decode4_4b<8>(lo_w >> 16, 0);
        const uint32_t a1 = iq_decode4_4b<8>(hi_w & 0xFFFFu, 0);
        const uint32_t a3 = iq_decode4_4b<8>(hi_w >> 16, 0);
        const int sc_lo   = (int) iq_pick_byte(m.s_lo, sb);
        const int sc_hi   = (int) iq_pick_byte(m.s_hi, sb);
        const float ml_lo = m.dm_lo * (float) iq_pick_byte(m.s_lo, 8 + sb);
        const float ml_hi = m.dm_hi * (float) iq_pick_byte(m.s_hi, 8 + sb);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            q_acc[cg][0] += sc_lo * r[0];
            q_acc[cg][1] += sc_lo * r[1];
            q_acc[cg][2] += sc_hi * r[2];
            q_acc[cg][3] += sc_hi * r[3];
            const float2 s0 = __half22float2(sh_sum[cg].sum16[sb * 2    ][t]);
            const float2 s1 = __half22float2(sh_sum[cg].sum16[sb * 2 + 1][t]);
            const float  sx = s0.x + s1.x;
            const float  sy = s0.y + s1.y;
            acc[cg][0] -= ml_lo * sx;
            acc[cg][1] -= ml_lo * sy;
            acc[cg][2] -= ml_hi * sx;
            acc[cg][3] -= ml_hi * sy;
        }
    } else if constexpr (MODE == 5) {
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const uint32_t b00 = (w0 >> (shf    )) & 0xFFu;
        const uint32_t b01 = (w0 >> (shf + 8)) & 0xFFu;
        const uint32_t b10 = (w1 >> (shf    )) & 0xFFu;
        const uint32_t b11 = (w1 >> (shf + 8)) & 0xFFu;
        const uint32_t a0 = iq_unpack_2b_4( lo_w        & 0xFFu) * (b00 & 0xFu);
        const uint32_t a2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) * (b01 & 0xFu);
        const uint32_t a1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) * (b10 & 0xFu);
        const uint32_t a3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) * (b11 & 0xFu);
        const float ml0_lo = m.dm_lo * (float) (b00 >> 4);
        const float ml1_lo = m.dm_lo * (float) (b01 >> 4);
        const float ml0_hi = m.dm_hi * (float) (b10 >> 4);
        const float ml1_hi = m.dm_hi * (float) (b11 >> 4);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            const float2 s0 = __half22float2(sh_sum[cg].sum16[sb * 2    ][t]);
            const float2 s1 = __half22float2(sh_sum[cg].sum16[sb * 2 + 1][t]);
            acc[cg][0] -= fmaf(ml0_lo, s0.x, ml1_lo * s1.x);
            acc[cg][1] -= fmaf(ml0_lo, s0.y, ml1_lo * s1.y);
            acc[cg][2] -= fmaf(ml0_hi, s0.x, ml1_hi * s1.x);
            acc[cg][3] -= fmaf(ml0_hi, s0.y, ml1_hi * s1.y);
        }
    } else if constexpr (MODE == 4) {
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu) | (iq_spread_4bits_to_bytes( hi_w        & 0xFu) << 2);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  4) & 0xFu) << 2);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  8) & 0xFu) << 2);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >> 12) & 0xFu) << 2);
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const int s0_lo = (int) (int8_t) ((w0 >> (shf    )) & 0xFFu);
        const int s1_lo = (int) (int8_t) ((w0 >> (shf + 8)) & 0xFFu);
        const int s0_hi = (int) (int8_t) ((w1 >> (shf    )) & 0xFFu);
        const int s1_hi = (int) (int8_t) ((w1 >> (shf + 8)) & 0xFFu);
        const int has_m32 = __any_sync(0xffffffffu, (s0_lo == -32) || (s1_lo == -32) || (s0_hi == -32) || (s1_hi == -32));
        if (!has_m32) {
            const uint32_t a0 = iq_q3k_fold(u0, s0_lo);
            const uint32_t a2 = iq_q3k_fold(u2, s1_lo);
            const uint32_t a1 = iq_q3k_fold(u1, s0_hi);
            const uint32_t a3 = iq_q3k_fold(u3, s1_hi);
#pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            }
        } else {
            const uint32_t a0 = (u0 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a2 = (u2 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a1 = (u1 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a3 = (u3 + 0x7C7C7C7Cu) ^ 0x80808080u;
#pragma unroll
            for (int cg = 0; cg < 8; ++cg) {
                int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
                iq_mma_k16_s8(r0, a0, a1, sh[cg].b0[sb][lane]);
                iq_mma_k16_s8(r1, a2, a3, sh[cg].b1[sb][lane]);
                q_acc[cg][0] += s0_lo * r0[0] + s1_lo * r1[0];
                q_acc[cg][1] += s0_lo * r0[1] + s1_lo * r1[1];
                q_acc[cg][2] += s0_hi * r0[2] + s1_hi * r1[2];
                q_acc[cg][3] += s0_hi * r0[3] + s1_hi * r1[3];
            }
        }
    } else if constexpr (MODE == 9) {
        const uint32_t n_lo = (m.s_lo.x >> (4 * sb)) & 0xFu;
        const uint32_t n_hi = (m.s_hi.x >> (4 * sb)) & 0xFu;
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, n_lo >> 3);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, n_lo >> 3);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, n_hi >> 3);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, n_hi >> 3);
        const int sc_lo = (int) (2 * (n_lo & 7u) + 1);
        const int sc_hi = (int) (2 * (n_hi & 7u) + 1);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            q_acc[cg][0] += sc_lo * r[0];
            q_acc[cg][1] += sc_lo * r[1];
            q_acc[cg][2] += sc_hi * r[2];
            q_acc[cg][3] += sc_hi * r[3];
        }
    } else if constexpr (MODE == 2) {
        const uint32_t a0 = iq_decode_iq2_3b( lo_w        & 0xFFu,  hi_w        & 0xFu);
        const uint32_t a2 = iq_decode_iq2_3b((lo_w >>  8) & 0xFFu, (hi_w >>  4) & 0xFu);
        const uint32_t a1 = iq_decode_iq2_3b((lo_w >> 16) & 0xFFu, (hi_w >>  8) & 0xFu);
        const uint32_t a3 = iq_decode_iq2_3b((lo_w >> 24) & 0xFFu, (hi_w >> 12) & 0xFu);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const int sc0_lo = (int) (2 * ((w0 >> (shf    )) & 0xFu) + 1);
        const int sc1_lo = (int) (2 * ((w0 >> (shf + 4)) & 0xFu) + 1);
        const int sc0_hi = (int) (2 * ((w1 >> (shf    )) & 0xFu) + 1);
        const int sc1_hi = (int) (2 * ((w1 >> (shf + 4)) & 0xFu) + 1);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
            iq_mma_k16_s8(r0, a0, a1, sh[cg].b0[sb][lane]);
            iq_mma_k16_s8(r1, a2, a3, sh[cg].b1[sb][lane]);
            q_acc[cg][0] += sc0_lo * r0[0] + sc1_lo * r1[0];
            q_acc[cg][1] += sc0_lo * r0[1] + sc1_lo * r1[1];
            q_acc[cg][2] += sc0_hi * r0[2] + sc1_hi * r1[2];
            q_acc[cg][3] += sc0_hi * r0[3] + sc1_hi * r1[3];
        }
    } else if constexpr (MODE == 3) {
        const int bit0 = sb * 4 + (t >> 1);
        const int bit1 = sb * 4 + 2 + (t >> 1);
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, (m.dm_lo_m >> bit0) & 1u);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, (m.dm_lo_m >> bit1) & 1u);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, (m.dm_hi_m >> bit0) & 1u);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, (m.dm_hi_m >> bit1) & 1u);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const int sc0_lo = (int) (2 * ((w0 >> (shf    )) & 0xFu) + 1);
        const int sc1_lo = (int) (2 * ((w0 >> (shf + 4)) & 0xFu) + 1);
        const int sc0_hi = (int) (2 * ((w1 >> (shf    )) & 0xFu) + 1);
        const int sc1_hi = (int) (2 * ((w1 >> (shf + 4)) & 0xFu) + 1);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
            iq_mma_k16_s8(r0, a0, a1, sh[cg].b0[sb][lane]);
            iq_mma_k16_s8(r1, a2, a3, sh[cg].b1[sb][lane]);
            q_acc[cg][0] += sc0_lo * r0[0] + sc1_lo * r1[0];
            q_acc[cg][1] += sc0_lo * r0[1] + sc1_lo * r1[1];
            q_acc[cg][2] += sc0_hi * r0[2] + sc1_hi * r1[2];
            q_acc[cg][3] += sc0_hi * r0[3] + sc1_hi * r1[3];
        }
    } else {
        // MODE == 7: Q2_0 (4 distinct fp16 scales per 256-elem unit)
        const uint32_t a0 = (iq_unpack_2b_4( lo_w        & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a2 = (iq_unpack_2b_4((lo_w >>  8) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a1 = (iq_unpack_2b_4((lo_w >> 16) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a3 = (iq_unpack_2b_4((lo_w >> 24) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const float sc_lo = u2_pick_half(m.d4_lo, sb >> 1);
        const float sc_hi = u2_pick_half(m.d4_hi, sb >> 1);
#pragma unroll
        for (int cg = 0; cg < 8; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
            const float2 da = sh[cg].d[t];
            acc[cg][0] += (sc_lo * da.x) * (float) r[0];
            acc[cg][1] += (sc_lo * da.y) * (float) r[1];
            acc[cg][2] += (sc_hi * da.x) * (float) r[2];
            acc[cg][3] += (sc_hi * da.y) * (float) r[3];
        }
    }
}

static bool iq3u4_fold_enabled_host() {
    static const bool en = [] {
        const char * e = getenv("LLAMA_IQ3_FOLD");
        return !e || atoi(e) != 0;
    }();
    return en;
}

static bool iq3u4_dec_p256_host() {
    static const bool en = [] {
        const char * e = getenv("LLAMA_IQ3_DEC_P256");
        return (!e || atoi(e) != 0) && iq3u4_fold_enabled_host();
    }();
    return en;
}

// Compute max sub-block scale across 256 elements (8 x K32 or 16 x K16).
template <int MODE>
static __device__ __forceinline__ void iq_p256_max_scales(const iq_unit_meta & m, uint32_t & sm_lo, uint32_t & sm_hi) {
    if constexpr (MODE == 0 || MODE == 1) {
        sm_lo = iq_max_u4_8(m.s_lo.x);
        sm_hi = iq_max_u4_8(m.s_hi.x);
    } else if constexpr (MODE == 2 || MODE == 3) {
        sm_lo = iq_max_u4_16(m.s_lo.x, m.s_lo.y);
        sm_hi = iq_max_u4_16(m.s_hi.x, m.s_hi.y);
        if constexpr (MODE == 3) {
            sm_lo = min(sm_lo, 7u);
            sm_hi = min(sm_hi, 7u);
        }
    } else if constexpr (MODE == 9) {
        sm_lo = iq_max_u3_8(m.s_lo.x);
        sm_hi = iq_max_u3_8(m.s_hi.x);
    } else if constexpr (MODE == 8) {
        sm_lo = iq_max_u8_8(m.s_lo.x, m.s_lo.y);
        sm_hi = iq_max_u8_8(m.s_hi.x, m.s_hi.y);
    } else {
        sm_lo = 0u;
        sm_hi = 0u;
    }
}

template <int MODE>
static __device__ __forceinline__ void iq_p256_eff_scale(const iq_unit_meta & m, uint32_t sm_lo, uint32_t sm_hi, float & d_lo, float & d_hi) {
    if constexpr (MODE == 0) {
        d_lo = m.d_lo * (15.0f / 127.0f) * (float) (2u * sm_lo + 1u);
        d_hi = m.d_hi * (15.0f / 127.0f) * (float) (2u * sm_hi + 1u);
    } else if constexpr (MODE == 1) {
        d_lo = m.d_lo * (31.0f / 127.0f) * (float) (2u * sm_lo + 1u);
        d_hi = m.d_hi * (31.0f / 127.0f) * (float) (2u * sm_hi + 1u);
    } else if constexpr (MODE == 2) {
        d_lo = m.d_lo * (60.0f / 127.0f) * (float) (2u * sm_lo + 1u);
        d_hi = m.d_hi * (60.0f / 127.0f) * (float) (2u * sm_hi + 1u);
    } else if constexpr (MODE == 3 || MODE == 9) {
        d_lo = m.d_lo * (9.0f / 127.0f) * (float) (2u * sm_lo + 1u);
        d_hi = m.d_hi * (9.0f / 127.0f) * (float) (2u * sm_hi + 1u);
    } else if constexpr (MODE == 8) {
        d_lo = m.d_lo * (15.0f / 127.0f) * (float) sm_lo;
        d_hi = m.d_hi * (15.0f / 127.0f) * (float) sm_hi;
    } else {
        d_lo = m.d_lo;
        d_hi = m.d_hi;
    }
}

// Zero-LDC per-unit inverse scale factor (computed ONCE per 256-elem unit).
template <int MODE>
static __device__ __forceinline__ void iq_p256_inv_scale(uint32_t sm_lo, uint32_t sm_hi, float & inv_lo, float & inv_hi) {
    if constexpr (MODE == 0) {
        inv_lo = (127.0f / 15.0f * 512.0f) * __frcp_rn((float) (2u * sm_lo + 1u));
        inv_hi = (127.0f / 15.0f * 512.0f) * __frcp_rn((float) (2u * sm_hi + 1u));
    } else if constexpr (MODE == 1) {
        inv_lo = (127.0f / 31.0f * 1024.0f) * __frcp_rn((float) (2u * sm_lo + 1u));
        inv_hi = (127.0f / 31.0f * 1024.0f) * __frcp_rn((float) (2u * sm_hi + 1u));
    } else if constexpr (MODE == 8) {
        inv_lo = sm_lo ? ((127.0f / 15.0f * 256.0f) * __frcp_rn((float) sm_lo)) : 0.0f;
        inv_hi = sm_hi ? ((127.0f / 15.0f * 256.0f) * __frcp_rn((float) sm_hi)) : 0.0f;
    } else {
        inv_lo = 0.0f;
        inv_hi = 0.0f;
    }
}

// Extract (lo_w, hi_w) for sub-block sb from preloaded uint4 registers.
// Uses constant subscripts + ternary select so #pragma unroll 1 NEVER spills w[] to local memory!
template <int MODE>
static __device__ __forceinline__ void iq_pick_sb_words(const uint4 (&w)[iq_xq_u4_per_tu<MODE>() / 32], int sb, uint32_t & lo_w, uint32_t & hi_w) {
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    if constexpr (stride == 128) {
        const int idx = sb >> 1;
        const uint4 pr = (idx == 0) ? w[0] : (idx == 1) ? w[1] : (idx == 2) ? w[2] : w[3];
        lo_w = (sb & 1) ? pr.z : pr.x;
        hi_w = (sb & 1) ? pr.w : pr.y;
    } else if constexpr (stride == 64) {
        const uint4 ch = (sb < 4) ? w[0] : w[1];
        const int idx = sb & 3;
        lo_w = (idx == 0) ? ch.x : (idx == 1) ? ch.y : (idx == 2) ? ch.z : ch.w;
        hi_w = 0u;
    } else {
        const uint4 ch = (sb < 4) ? w[0] : w[1];
        const int idx = sb & 3;
        lo_w = (idx == 0) ? ch.x : (idx == 1) ? ch.y : (idx == 2) ? ch.z : ch.w;
        const uint32_t hw = (sb < 2) ? w[2].x : (sb < 4) ? w[2].y : (sb < 6) ? w[2].z : w[2].w;
        hi_w = (sb & 1) ? (hw >> 16) : (hw & 0xFFFFu);
    }
}

template <int MODE>
static __device__ __forceinline__ void iq_preload_unit_w(uint4 (&w)[iq_xq_u4_per_tu<MODE>() / 32], const uint4 * xq_u) {
    constexpr int NW4 = iq_xq_u4_per_tu<MODE>() / 32;
#pragma unroll
    for (int i = 0; i < NW4; ++i) {
        w[i] = iq3u4_ld_u4(xq_u + i * 32);
    }
}

// LDC-FREE sub-block accumulator taking pre-loaded activations (shared across all NT tiles & gate+up!).
template <int MODE, int NCOLG>
static __device__ __forceinline__ void iq_p256_sb_fold_reg(
        int (&q_acc)[NCOLG][4],
        float (&acc)[NCOLG][4],
        uint32_t lo_w,
        uint32_t hi_w,
        const uint32_t (&ab0)[NCOLG],
        const uint32_t (&ab1)[NCOLG],
        const iq8_sum * __restrict__ sum_arr,
        const iq_unit_meta & m,
        uint32_t sm_lo,
        uint32_t sm_hi,
        float inv_lo,
        float inv_hi,
        int sb,
        int t,
        int lut) {
    if constexpr (MODE == 0) {
        const uint32_t r2_lo = __float2uint_rn((float) (2u * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1u) * inv_lo);
        const uint32_t r2_hi = __float2uint_rn((float) (2u * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1u) * inv_hi);
        const uint32_t of_lo = 32896u - ((15u * r2_lo) >> 1);
        const uint32_t of_hi = 32896u - ((15u * r2_hi) >> 1);
        const uint32_t of32_lo = of_lo | (of_lo << 16);
        const uint32_t of32_hi = of_hi | (of_hi << 16);
        const uint32_t a0 = iq_decode4_iq3s_fold(lo_w & 0xFFFFu, r2_lo, of32_lo);
        const uint32_t a2 = iq_decode4_iq3s_fold(lo_w >> 16,     r2_lo, of32_lo);
        const uint32_t a1 = iq_decode4_iq3s_fold(hi_w & 0xFFFFu, r2_hi, of32_hi);
        const uint32_t a3 = iq_decode4_iq3s_fold(hi_w >> 16,     r2_hi, of32_hi);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
        }
    } else if constexpr (MODE == 1) {
        const uint32_t r4_lo = __float2uint_rn((float) (2u * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1u) * inv_lo);
        const uint32_t r4_hi = __float2uint_rn((float) (2u * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1u) * inv_hi);
        const uint32_t of_lo = 32896u - ((15u * r4_lo) >> 1);
        const uint32_t of_hi = 32896u - ((15u * r4_hi) >> 1);
        const uint32_t of32_lo = of_lo | (of_lo << 16);
        const uint32_t of32_hi = of_hi | (of_hi << 16);
        const uint32_t a0 = iq_decode4_iq3x_fold(lo_w & 0xFFFFu, r4_lo, of32_lo);
        const uint32_t a2 = iq_decode4_iq3x_fold(lo_w >> 16,     r4_lo, of32_lo);
        const uint32_t a1 = iq_decode4_iq3x_fold(hi_w & 0xFFFFu, r4_hi, of32_hi);
        const uint32_t a3 = iq_decode4_iq3x_fold(hi_w >> 16,     r4_hi, of32_hi);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
        }
    } else if constexpr (MODE == 2) {
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const uint32_t l0_lo = __ldg(d_iq2_fold_lut + (sm_lo << 4) + ((w0 >> (shf    )) & 0xFu));
        const uint32_t l1_lo = __ldg(d_iq2_fold_lut + (sm_lo << 4) + ((w0 >> (shf + 4)) & 0xFu));
        const uint32_t l0_hi = __ldg(d_iq2_fold_lut + (sm_hi << 4) + ((w1 >> (shf    )) & 0xFu));
        const uint32_t l1_hi = __ldg(d_iq2_fold_lut + (sm_hi << 4) + ((w1 >> (shf + 4)) & 0xFu));
        const uint32_t a0 = iq_decode_iq2_fold( lo_w        & 0xFFu,  hi_w        & 0xFu, l0_lo);
        const uint32_t a2 = iq_decode_iq2_fold((lo_w >>  8) & 0xFFu, (hi_w >>  4) & 0xFu, l1_lo);
        const uint32_t a1 = iq_decode_iq2_fold((lo_w >> 16) & 0xFFu, (hi_w >>  8) & 0xFu, l0_hi);
        const uint32_t a3 = iq_decode_iq2_fold((lo_w >> 24) & 0xFFu, (hi_w >> 12) & 0xFu, l1_hi);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
        }
    } else if constexpr (MODE == 3) {
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const int bit0 = sb * 4 + (t >> 1);
        const int bit1 = sb * 4 + 2 + (t >> 1);
        const uint32_t l0_lo = __ldg(d_iq1_fold_lut + ((sm_lo << 4) | (((w0 >> (shf    )) & 7u) << 1) | ((m.dm_lo_m >> bit0) & 1u)));
        const uint32_t l1_lo = __ldg(d_iq1_fold_lut + ((sm_lo << 4) | (((w0 >> (shf + 4)) & 7u) << 1) | ((m.dm_lo_m >> bit1) & 1u)));
        const uint32_t l0_hi = __ldg(d_iq1_fold_lut + ((sm_hi << 4) | (((w1 >> (shf    )) & 7u) << 1) | ((m.dm_hi_m >> bit0) & 1u)));
        const uint32_t l1_hi = __ldg(d_iq1_fold_lut + ((sm_hi << 4) | (((w1 >> (shf + 4)) & 7u) << 1) | ((m.dm_hi_m >> bit1) & 1u)));
        const uint32_t a0 = iq_decode_iq1_fold( lo_w        & 0xFFu, l0_lo);
        const uint32_t a2 = iq_decode_iq1_fold((lo_w >>  8) & 0xFFu, l1_lo);
        const uint32_t a1 = iq_decode_iq1_fold((lo_w >> 16) & 0xFFu, l0_hi);
        const uint32_t a3 = iq_decode_iq1_fold((lo_w >> 24) & 0xFFu, l1_hi);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
        }
    } else if constexpr (MODE == 9) {
        const uint32_t n_lo = (m.s_lo.x >> (4 * sb)) & 0xFu;
        const uint32_t n_hi = (m.s_hi.x >> (4 * sb)) & 0xFu;
        const uint32_t l_lo = __ldg(d_iq1_fold_lut + ((sm_lo << 4) | ((n_lo & 7u) << 1) | (n_lo >> 3)));
        const uint32_t l_hi = __ldg(d_iq1_fold_lut + ((sm_hi << 4) | ((n_hi & 7u) << 1) | (n_hi >> 3)));
        const uint32_t a0 = iq_decode_iq1_fold( lo_w        & 0xFFu, l_lo);
        const uint32_t a2 = iq_decode_iq1_fold((lo_w >>  8) & 0xFFu, l_lo);
        const uint32_t a1 = iq_decode_iq1_fold((lo_w >> 16) & 0xFFu, l_hi);
        const uint32_t a3 = iq_decode_iq1_fold((lo_w >> 24) & 0xFFu, l_hi);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
        }
    } else if constexpr (MODE == 8) {
        const uint32_t r_lo = __float2uint_rn((float) iq_pick_byte(m.s_lo, sb) * inv_lo);
        const uint32_t r_hi = __float2uint_rn((float) iq_pick_byte(m.s_hi, sb) * inv_hi);
        const uint32_t a0 = iq_decode4_q4k_fold(lo_w & 0xFFFFu, r_lo);
        const uint32_t a2 = iq_decode4_q4k_fold(lo_w >> 16,     r_lo);
        const uint32_t a1 = iq_decode4_q4k_fold(hi_w & 0xFFFFu, r_hi);
        const uint32_t a3 = iq_decode4_q4k_fold(hi_w >> 16,     r_hi);
        const float ml_lo = m.dm_lo * (float) iq_pick_byte(m.s_lo, 8 + sb);
        const float ml_hi = m.dm_hi * (float) iq_pick_byte(m.s_hi, 8 + sb);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
            const float2 s0 = __half22float2(sum_arr[cg].sum16[sb * 2    ][t]);
            const float2 s1 = __half22float2(sum_arr[cg].sum16[sb * 2 + 1][t]);
            const float sx = s0.x + s1.x;
            const float sy = s0.y + s1.y;
            acc[cg][0] -= ml_lo * sx;
            acc[cg][1] -= ml_lo * sy;
            acc[cg][2] -= ml_hi * sx;
            acc[cg][3] -= ml_hi * sy;
        }
    } else if constexpr (MODE == 6) {
        const uint32_t a0 = iq_decode4_4b<6>(lo_w & 0xFFFFu, lut);
        const uint32_t a2 = iq_decode4_4b<6>(lo_w >> 16,     lut);
        const uint32_t a1 = iq_decode4_4b<6>(hi_w & 0xFFFFu, lut);
        const uint32_t a3 = iq_decode4_4b<6>(hi_w >> 16,     lut);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int sc_lo = (int) (int8_t) ((w0 >> (8 * (sb & 3))) & 0xFFu);
        const int sc_hi = (int) (int8_t) ((w1 >> (8 * (sb & 3))) & 0xFFu);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            q_acc[cg][0] += sc_lo * r[0];
            q_acc[cg][1] += sc_lo * r[1];
            q_acc[cg][2] += sc_hi * r[2];
            q_acc[cg][3] += sc_hi * r[3];
        }
    } else if constexpr (MODE == 5) {
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const uint32_t b00 = (w0 >> (shf    )) & 0xFFu;
        const uint32_t b01 = (w0 >> (shf + 8)) & 0xFFu;
        const uint32_t b10 = (w1 >> (shf    )) & 0xFFu;
        const uint32_t b11 = (w1 >> (shf + 8)) & 0xFFu;
        const uint32_t a0 = iq_unpack_2b_4( lo_w        & 0xFFu) * (b00 & 0xFu);
        const uint32_t a2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) * (b01 & 0xFu);
        const uint32_t a1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) * (b10 & 0xFu);
        const uint32_t a3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) * (b11 & 0xFu);
        const float ml0_lo = m.dm_lo * (float) (b00 >> 4);
        const float ml1_lo = m.dm_lo * (float) (b01 >> 4);
        const float ml0_hi = m.dm_hi * (float) (b10 >> 4);
        const float ml1_hi = m.dm_hi * (float) (b11 >> 4);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
            const float2 s0 = __half22float2(sum_arr[cg].sum16[sb * 2    ][t]);
            const float2 s1 = __half22float2(sum_arr[cg].sum16[sb * 2 + 1][t]);
            acc[cg][0] -= fmaf(ml0_lo, s0.x, ml1_lo * s1.x);
            acc[cg][1] -= fmaf(ml0_lo, s0.y, ml1_lo * s1.y);
            acc[cg][2] -= fmaf(ml0_hi, s0.x, ml1_hi * s1.x);
            acc[cg][3] -= fmaf(ml0_hi, s0.y, ml1_hi * s1.y);
        }
    } else if constexpr (MODE == 4) {
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu) | (iq_spread_4bits_to_bytes( hi_w        & 0xFu) << 2);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  4) & 0xFu) << 2);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  8) & 0xFu) << 2);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >> 12) & 0xFu) << 2);
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const int s0_lo = (int) (int8_t) ((w0 >> (shf    )) & 0xFFu);
        const int s1_lo = (int) (int8_t) ((w0 >> (shf + 8)) & 0xFFu);
        const int s0_hi = (int) (int8_t) ((w1 >> (shf    )) & 0xFFu);
        const int s1_hi = (int) (int8_t) ((w1 >> (shf + 8)) & 0xFFu);
        const int has_m32 = __any_sync(0xffffffffu, (s0_lo == -32) || (s1_lo == -32) || (s0_hi == -32) || (s1_hi == -32));
        if (!has_m32) {
            const uint32_t a0 = iq_q3k_fold(u0, s0_lo);
            const uint32_t a2 = iq_q3k_fold(u2, s1_lo);
            const uint32_t a1 = iq_q3k_fold(u1, s0_hi);
            const uint32_t a3 = iq_q3k_fold(u3, s1_hi);
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                iq_mma_k32_s8(q_acc[cg], a0, a1, a2, a3, ab0[cg], ab1[cg]);
            }
        } else {
            const uint32_t a0 = (u0 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a2 = (u2 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a1 = (u1 + 0x7C7C7C7Cu) ^ 0x80808080u;
            const uint32_t a3 = (u3 + 0x7C7C7C7Cu) ^ 0x80808080u;
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                int r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
                iq_mma_k16_s8(r0, a0, a1, ab0[cg]);
                iq_mma_k16_s8(r1, a2, a3, ab1[cg]);
                q_acc[cg][0] += s0_lo * r0[0] + s1_lo * r1[0];
                q_acc[cg][1] += s0_lo * r0[1] + s1_lo * r1[1];
                q_acc[cg][2] += s0_hi * r0[2] + s1_hi * r1[2];
                q_acc[cg][3] += s0_hi * r0[3] + s1_hi * r1[3];
            }
        }
    } else {
        const uint32_t a0 = (iq_unpack_2b_4( lo_w        & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a2 = (iq_unpack_2b_4((lo_w >>  8) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a1 = (iq_unpack_2b_4((lo_w >> 16) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const uint32_t a3 = (iq_unpack_2b_4((lo_w >> 24) & 0xFFu) + 0x7F7F7F7Fu) ^ 0x80808080u;
        const float sc_lo = u2_pick_half(m.d4_lo, sb >> 1);
        const float sc_hi = u2_pick_half(m.d4_hi, sb >> 1);
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            int r[4] = {0, 0, 0, 0};
            iq_mma_k32_s8(r, a0, a1, a2, a3, ab0[cg], ab1[cg]);
            acc[cg][0] += sc_lo * (float) r[0];
            acc[cg][1] += sc_lo * (float) r[1];
            acc[cg][2] += sc_hi * (float) r[2];
            acc[cg][3] += sc_hi * (float) r[3];
        }
    }
}

// Multi-tile up-front preloaded folded processor (MLP = 4..8 concurrent 128-bit DRAM loads!).
template <int MODE, int NCOLG, int NT>
static __device__ __forceinline__ void iq_p256_process_unit_fold_mt(
        float (&acc)[NT][NCOLG][4],
        const uint4 * (&xq_u)[NT],
        const iq8_act_p256 * __restrict__ act_arr,
        const iq8_sum * __restrict__ sum_arr,
        const iq_unit_meta (&m)[NT],
        int lane,
        int t,
        int lut) {
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    if constexpr (stride == 256) {
        float2 da[NCOLG];
#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) da[cg] = act_arr[cg].d[t];
#pragma unroll 1
        for (int sb = 0; sb < 8; sb += 2) {
            uint4 w0[NT], w1[NT];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                w0[k] = iq3u4_ld_u4(xq_u[k] + (sb    ) * 32);
                w1[k] = iq3u4_ld_u4(xq_u[k] + (sb + 1) * 32);
            }
            uint32_t ab0[NCOLG], ab1[NCOLG];
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                ab0[cg] = act_arr[cg].b0[sb][lane];
                ab1[cg] = act_arr[cg].b1[sb][lane];
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float sc_lo = u4_pick_half(m[k].s_lo, sb);
                const float sc_hi = u4_pick_half(m[k].s_hi, sb);
#pragma unroll
                for (int cg = 0; cg < NCOLG; ++cg) {
                    int r[4] = {0, 0, 0, 0};
                    iq_mma_k32_s8(r, w0[k].x, w0[k].y, w0[k].z, w0[k].w, ab0[cg], ab1[cg]);
                    acc[k][cg][0] += (sc_lo * da[cg].x) * (float) r[0];
                    acc[k][cg][1] += (sc_lo * da[cg].y) * (float) r[1];
                    acc[k][cg][2] += (sc_hi * da[cg].x) * (float) r[2];
                    acc[k][cg][3] += (sc_hi * da[cg].y) * (float) r[3];
                }
            }
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                ab0[cg] = act_arr[cg].b0[sb + 1][lane];
                ab1[cg] = act_arr[cg].b1[sb + 1][lane];
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float sc_lo = u4_pick_half(m[k].s_lo, sb + 1);
                const float sc_hi = u4_pick_half(m[k].s_hi, sb + 1);
#pragma unroll
                for (int cg = 0; cg < NCOLG; ++cg) {
                    int r[4] = {0, 0, 0, 0};
                    iq_mma_k32_s8(r, w1[k].x, w1[k].y, w1[k].z, w1[k].w, ab0[cg], ab1[cg]);
                    acc[k][cg][0] += (sc_lo * da[cg].x) * (float) r[0];
                    acc[k][cg][1] += (sc_lo * da[cg].y) * (float) r[1];
                    acc[k][cg][2] += (sc_hi * da[cg].x) * (float) r[2];
                    acc[k][cg][3] += (sc_hi * da[cg].y) * (float) r[3];
                }
            }
        }
        return;
    } else {
        uint4 w[NT][stride / 32];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            iq_preload_unit_w<MODE>(w[k], xq_u[k]);
        }

        uint32_t sm_lo[NT], sm_hi[NT];
        float inv_lo[NT], inv_hi[NT];
        int q_acc[NT][NCOLG][4] = {};
        float u_acc[NT][NCOLG][4] = {};
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            iq_p256_max_scales<MODE>(m[k], sm_lo[k], sm_hi[k]);
            iq_p256_inv_scale<MODE>(sm_lo[k], sm_hi[k], inv_lo[k], inv_hi[k]);
        }

#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t ab0[NCOLG], ab1[NCOLG];
#pragma unroll
            for (int cg = 0; cg < NCOLG; ++cg) {
                ab0[cg] = act_arr[cg].b0[sb][lane];
                ab1[cg] = act_arr[cg].b1[sb][lane];
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                uint32_t lo_w, hi_w;
                iq_pick_sb_words<MODE>(w[k], sb, lo_w, hi_w);
                iq_p256_sb_fold_reg<MODE, NCOLG>(q_acc[k], u_acc[k], lo_w, hi_w, ab0, ab1, sum_arr, m[k], sm_lo[k], sm_hi[k], inv_lo[k], inv_hi[k], sb, t, lut);
            }
        }

#pragma unroll
        for (int cg = 0; cg < NCOLG; ++cg) {
            const float2 da = act_arr[cg].d[t];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if constexpr (MODE == 7) {
                    acc[k][cg][0] += da.x * u_acc[k][cg][0];
                    acc[k][cg][1] += da.y * u_acc[k][cg][1];
                    acc[k][cg][2] += da.x * u_acc[k][cg][2];
                    acc[k][cg][3] += da.y * u_acc[k][cg][3];
                } else {
                    float d_lo, d_hi;
                    iq_p256_eff_scale<MODE>(m[k], sm_lo[k], sm_hi[k], d_lo, d_hi);
                    acc[k][cg][0] += (d_lo * da.x) * (float) q_acc[k][cg][0] + u_acc[k][cg][0];
                    acc[k][cg][1] += (d_lo * da.y) * (float) q_acc[k][cg][1] + u_acc[k][cg][1];
                    acc[k][cg][2] += (d_hi * da.x) * (float) q_acc[k][cg][2] + u_acc[k][cg][2];
                    acc[k][cg][3] += (d_hi * da.y) * (float) q_acc[k][cg][3] + u_acc[k][cg][3];
                }
            }
        }
    }
}

template <int MODE, int NCOLG>
static __device__ __forceinline__ void iq_p256_process_unit_fold(
        float (&acc)[NCOLG][4],
        const uint4 * xq_u,
        const iq8_act_p256 * __restrict__ act_arr,
        const iq8_sum * __restrict__ sum_arr,
        const iq_unit_meta & m,
        int lane,
        int t,
        int lut) {
    float a1[1][NCOLG][4];
    const uint4 * x1[1] = { xq_u };
    iq_unit_meta m1[1] = { m };
#pragma unroll
    for (int cg = 0; cg < NCOLG; ++cg) {
        a1[0][cg][0] = acc[cg][0]; a1[0][cg][1] = acc[cg][1];
        a1[0][cg][2] = acc[cg][2]; a1[0][cg][3] = acc[cg][3];
    }
    iq_p256_process_unit_fold_mt<MODE, NCOLG, 1>(a1, x1, act_arr, sum_arr, m1, lane, t, lut);
#pragma unroll
    for (int cg = 0; cg < NCOLG; ++cg) {
        acc[cg][0] = a1[0][cg][0]; acc[cg][1] = a1[0][cg][1];
        acc[cg][2] = a1[0][cg][2]; acc[cg][3] = a1[0][cg][3];
    }
}

// Candidate D2 Decode kernel: LDC-free, up-front MLP=4..8, NT=2, NW=2 or 3 (0% imbalance on nu=78!).
template <int NCG, int MODE, int NT, int NW, int NV>
static __global__ void __launch_bounds__(NW * NV * 32, 1) iq3u4_decode_p256_kernel(
        const __grid_constant__ iq3u4_mats mats,
        const iq8_act_p256 * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        const float * __restrict__ lora_ax,
        const float * __restrict__ lora_b,
        const float lora_scale,
        const int nu,
        const int ncol) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y % NW;
    const int iv   = threadIdx.y / NW;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (MODE == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;

    int im = 0, b = blockIdx.x;
    if (mats.n > 1) {
        while (b >= (mats.tiles[im] + NV * NT - 1) / (NV * NT)) {
            b -= (mats.tiles[im++] + NV * NT - 1) / (NV * NT);
        }
    }
    const int tile0 = (b * NV + iv) * NT;
    const char * w0 = mats.w[im];
    float * dst = mats.dst[im];
    const int tiles = mats.tiles[im];
    const int64_t dst_stride = mats.dst_stride[im];
    const int64_t size = (int64_t) tiles * nu * 16;
    constexpr int stride = iq_xq_u4_per_tu<MODE>();

    int tile_i[NT];
    const uint4 * xq[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        tile_i[k] = min(tile0 + k, tiles - 1);
        xq[k] = (const uint4 *) w0 + (int64_t) tile_i[k] * nu * stride + lane;
    }

    float acc[NT][NCG][4] = {};
    for (int u = iw; u < nu; u += NW) {
        iq_unit_meta m[NT];
        const uint4 * xq_u[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            m[k] = iq_load_meta<MODE>(w0, size, ((int64_t) tile_i[k] * nu + u) * 16 + g);
            xq_u[k] = xq[k] + (int64_t) u * stride;
        }
        const iq8_act_p256 * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (MODE == 5 || MODE == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
        iq_p256_process_unit_fold_mt<MODE, NCG, NT>(acc, xq_u, act_u, sum_u, m, lane, t, lut);
    }

    __shared__ float sh[NV * (NW > 1 ? NW - 1 : 1)][NT][NCG][4][32];
    if (iw > 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k)
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sh[iv * (NW - 1) + (iw - 1)][k][cg][i][lane] = acc[k][cg][i];
    }
    if constexpr (NW > 1) __syncthreads();
    if (iw != 0) return;

#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (tile0 + k >= tiles) continue;
        const int r0 = (tile0 + k) * 16 + g;
        const int r1 = r0 + 8;
        const float b_lo = lora_b ? (__ldg(lora_b + r0) * lora_scale) : 0.0f;
        const float b_hi = lora_b ? (__ldg(lora_b + r1) * lora_scale) : 0.0f;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            float y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float v = acc[k][cg][i];
#pragma unroll
                for (int w = 0; w < NW - 1; ++w) v += sh[iv * (NW - 1) + w][k][cg][i][lane];
                y[i] = v;
            }
            const int c0 = cg * 8 + 2 * t;
            const int c1 = c0 + 1;
            if (c0 < ncol) {
                if (lora_b) { const float ax = __ldg(lora_ax + c0); y[0] = fmaf(b_lo, ax, y[0]); y[2] = fmaf(b_hi, ax, y[2]); }
                dst[(int64_t) c0 * dst_stride + r0] = y[0];
                dst[(int64_t) c0 * dst_stride + r1] = y[2];
            }
            if (c1 < ncol) {
                if (lora_b) { const float ax = __ldg(lora_ax + c1); y[1] = fmaf(b_lo, ax, y[1]); y[3] = fmaf(b_hi, ax, y[3]); }
                dst[(int64_t) c1 * dst_stride + r0] = y[1];
                dst[(int64_t) c1 * dst_stride + r1] = y[3];
            }
        }
    }
}

template <int NCG, int MODE>
static __device__ __forceinline__ void iq_decode_p256_hetero_loop(
        float (&acc)[NCG][4], const char * __restrict__ w0, const iq8_act_p256 * __restrict__ act, const iq8_sum * __restrict__ sum_in,
        int64_t size, int tile_i, int nu, int iw, int lane, int g, int t, int lut) {
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    const uint4 * xq0 = (const uint4 *) w0 + (int64_t) tile_i * nu * stride + lane;
    for (int u = iw; u < nu; u += 2) {
        const iq_unit_meta m = iq_load_meta<MODE>(w0, size, ((int64_t) tile_i * nu + u) * 16 + g);
        const iq8_act_p256 * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (MODE == 5 || MODE == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
        iq_p256_process_unit_fold<MODE, NCG>(acc, xq0 + (int64_t) u * stride, act_u, sum_u, m, lane, t, lut);
    }
}

template <int NCG>
static __global__ void __launch_bounds__(128, 1) iq3u4_decode_p256_hetero_kernel(
        const __grid_constant__ iq3u4_mats mats,
        const iq8_act_p256 * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        const int nu,
        const int ncol) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (int) d_kvalues_iq4nl[lane & 15];
    int im = 0, b = blockIdx.x;
    while (b >= (mats.tiles[im] + 1) / 2) b -= (mats.tiles[im++] + 1) / 2;
    const int tile = b * 2 + iv;
    const char * w0 = mats.w[im];
    float * dst = mats.dst[im];
    const int tiles = mats.tiles[im];
    const int64_t dst_stride = mats.dst_stride[im];
    const int mode = mats.mode[im];
    const int64_t size = (int64_t) tiles * nu * 16;
    const int tile_i = min(tile, tiles - 1);
    float acc[NCG][4] = {};
    if (tile < tiles) {
        switch (mode) {
            case 0:  iq_decode_p256_hetero_loop<NCG, 0 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 1:  iq_decode_p256_hetero_loop<NCG, 1 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 2:  iq_decode_p256_hetero_loop<NCG, 2 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 3:  iq_decode_p256_hetero_loop<NCG, 3 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 4:  iq_decode_p256_hetero_loop<NCG, 4 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 5:  iq_decode_p256_hetero_loop<NCG, 5 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 6:  iq_decode_p256_hetero_loop<NCG, 6 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 7:  iq_decode_p256_hetero_loop<NCG, 7 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 8:  iq_decode_p256_hetero_loop<NCG, 8 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 9:  iq_decode_p256_hetero_loop<NCG, 9 >(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            default: iq_decode_p256_hetero_loop<NCG, 10>(acc, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
        }
    }
    __shared__ float sh[2][NCG][4][32];
    if (iw == 1) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int i = 0; i < 4; ++i) sh[iv][cg][i][lane] = acc[cg][i];
    }
    __syncthreads();
    if (iw != 0 || tile >= tiles) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int c0 = cg * 8 + 2 * t, c1 = c0 + 1;
        if (c0 < ncol) {
            dst[(int64_t) c0 * dst_stride + r0] = acc[cg][0] + sh[iv][cg][0][lane];
            dst[(int64_t) c0 * dst_stride + r1] = acc[cg][2] + sh[iv][cg][2][lane];
        }
        if (c1 < ncol) {
            dst[(int64_t) c1 * dst_stride + r0] = acc[cg][1] + sh[iv][cg][1][lane];
            dst[(int64_t) c1 * dst_stride + r1] = acc[cg][3] + sh[iv][cg][3][lane];
        }
    }
}

// TRUE INTERLEAVED Shared-Activation SwiGLU (preloads BOTH gate & up weights, loads act ONCE!).
template <int NCG, int M0, int M1, int NT, int NV>
static __global__ void __launch_bounds__(NV * 2 * 32) iq3u4_decode_p256_swiglu_exact_kernel(
        const char * __restrict__ w0, const char * __restrict__ w1,
        const iq8_act_p256 * __restrict__ act, const iq8_sum * __restrict__ sum_in,
        float * __restrict__ dst, int tiles, int nu, int ncol, int64_t dst_stride) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (M0 == 6 || M1 == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;
    const int tile0 = (blockIdx.x * NV + iv) * NT;
    const int64_t size = (int64_t) tiles * nu * 16;

    int tile_i[NT];
    const uint4 * xq0[NT];
    const uint4 * xq1[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        tile_i[k] = min(tile0 + k, tiles - 1);
        xq0[k] = (const uint4 *) w0 + (int64_t) tile_i[k] * nu * iq_xq_u4_per_tu<M0>() + lane;
        xq1[k] = (const uint4 *) w1 + (int64_t) tile_i[k] * nu * iq_xq_u4_per_tu<M1>() + lane;
    }

    float acc0[NT][NCG][4] = {}, acc1[NT][NCG][4] = {};
    for (int u = iw; u < nu; u += 2) {
        iq_unit_meta m0[NT], m1[NT];
        uint4 wg[NT][iq_xq_u4_per_tu<M0>() / 32];
        uint4 wu[NT][iq_xq_u4_per_tu<M1>() / 32];
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const int64_t sc_idx = ((int64_t) tile_i[k] * nu + u) * 16 + g;
            m0[k] = iq_load_meta<M0>(w0, size, sc_idx);
            m1[k] = iq_load_meta<M1>(w1, size, sc_idx);
            iq_preload_unit_w<M0>(wg[k], xq0[k] + (int64_t) u * iq_xq_u4_per_tu<M0>());
            iq_preload_unit_w<M1>(wu[k], xq1[k] + (int64_t) u * iq_xq_u4_per_tu<M1>());
        }
        uint32_t sm0_lo[NT], sm0_hi[NT], sm1_lo[NT], sm1_hi[NT];
        float i0_lo[NT], i0_hi[NT], i1_lo[NT], i1_hi[NT];
        int q0[NT][NCG][4] = {}, q1[NT][NCG][4] = {};
        float u0[NT][NCG][4] = {}, u1[NT][NCG][4] = {};
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            iq_p256_max_scales<M0>(m0[k], sm0_lo[k], sm0_hi[k]);
            iq_p256_inv_scale<M0>(sm0_lo[k], sm0_hi[k], i0_lo[k], i0_hi[k]);
            iq_p256_max_scales<M1>(m1[k], sm1_lo[k], sm1_hi[k]);
            iq_p256_inv_scale<M1>(sm1_lo[k], sm1_hi[k], i1_lo[k], i1_hi[k]);
        }
        const iq8_act_p256 * act_u = act + (int64_t) u * NCG;
        const iq8_sum * sum_u = (M0 == 5 || M0 == 8 || M1 == 5 || M1 == 8) ? (sum_in + (int64_t) u * NCG) : nullptr;
#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            uint32_t ab0[NCG], ab1[NCG];
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg) {
                ab0[cg] = act_u[cg].b0[sb][lane];
                ab1[cg] = act_u[cg].b1[sb][lane];
            }
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                uint32_t lo_w, hi_w;
                iq_pick_sb_words<M0>(wg[k], sb, lo_w, hi_w);
                iq_p256_sb_fold_reg<M0, NCG>(q0[k], u0[k], lo_w, hi_w, ab0, ab1, (M0 == 5 || M0 == 8) ? sum_u : nullptr, m0[k], sm0_lo[k], sm0_hi[k], i0_lo[k], i0_hi[k], sb, t, lut);
                iq_pick_sb_words<M1>(wu[k], sb, lo_w, hi_w);
                iq_p256_sb_fold_reg<M1, NCG>(q1[k], u1[k], lo_w, hi_w, ab0, ab1, (M1 == 5 || M1 == 8) ? sum_u : nullptr, m1[k], sm1_lo[k], sm1_hi[k], i1_lo[k], i1_hi[k], sb, t, lut);
            }
        }
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const float2 da = act_u[cg].d[t];
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                float d0_lo, d0_hi, d1_lo, d1_hi;
                iq_p256_eff_scale<M0>(m0[k], sm0_lo[k], sm0_hi[k], d0_lo, d0_hi);
                iq_p256_eff_scale<M1>(m1[k], sm1_lo[k], sm1_hi[k], d1_lo, d1_hi);
                acc0[k][cg][0] += (d0_lo * da.x) * (float) q0[k][cg][0] + u0[k][cg][0];
                acc0[k][cg][1] += (d0_lo * da.y) * (float) q0[k][cg][1] + u0[k][cg][1];
                acc0[k][cg][2] += (d0_hi * da.x) * (float) q0[k][cg][2] + u0[k][cg][2];
                acc0[k][cg][3] += (d0_hi * da.y) * (float) q0[k][cg][3] + u0[k][cg][3];
                acc1[k][cg][0] += (d1_lo * da.x) * (float) q1[k][cg][0] + u1[k][cg][0];
                acc1[k][cg][1] += (d1_lo * da.y) * (float) q1[k][cg][1] + u1[k][cg][1];
                acc1[k][cg][2] += (d1_hi * da.x) * (float) q1[k][cg][2] + u1[k][cg][2];
                acc1[k][cg][3] += (d1_hi * da.y) * (float) q1[k][cg][3] + u1[k][cg][3];
            }
        }
    }
    __shared__ float sh0[NV][NT][NCG][4][32];
    __shared__ float sh1[NV][NT][NCG][4][32];
    if (iw == 1) {
#pragma unroll
        for (int k = 0; k < NT; ++k)
#pragma unroll
            for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sh0[iv][k][cg][i][lane] = acc0[k][cg][i];
                    sh1[iv][k][cg][i][lane] = acc1[k][cg][i];
                }
    }
    __syncthreads();
    if (iw != 0) return;
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (tile0 + k >= tiles) continue;
        const int r0 = (tile0 + k) * 16 + g, r1 = r0 + 8;
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg) {
            const int c0 = cg * 8 + 2 * t, c1 = c0 + 1;
            float v0[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v0[i] = iq3u4_silu(acc0[k][cg][i] + sh0[iv][k][cg][i][lane]) * (acc1[k][cg][i] + sh1[iv][k][cg][i][lane]);
            if (c0 < ncol) { dst[(int64_t) c0 * dst_stride + r0] = v0[0]; dst[(int64_t) c0 * dst_stride + r1] = v0[2]; }
            if (c1 < ncol) { dst[(int64_t) c1 * dst_stride + r0] = v0[1]; dst[(int64_t) c1 * dst_stride + r1] = v0[3]; }
        }
    }
}

template <int NCG>
static __global__ void __launch_bounds__(128, 1) iq3u4_decode_p256_swiglu_rt_kernel(
        const char * __restrict__ w0, const char * __restrict__ w1, int mode0, int mode1,
        const iq8_act_p256 * __restrict__ act, const iq8_sum * __restrict__ sum_in,
        float * __restrict__ dst, int tiles, int nu, int ncol, int64_t dst_stride) {
    const int lane = threadIdx.x;
    const int iw   = threadIdx.y & 1;
    const int iv   = threadIdx.y >> 1;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (int) d_kvalues_iq4nl[lane & 15];
    const int tile = blockIdx.x * 2 + iv;
    const int64_t size = (int64_t) tiles * nu * 16;
    const int tile_i = min(tile, tiles - 1);
    float acc0[NCG][4] = {}, acc1[NCG][4] = {};
    if (tile < tiles) {
        switch (mode0) {
            case 0:  iq_decode_p256_hetero_loop<NCG, 0 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 1:  iq_decode_p256_hetero_loop<NCG, 1 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 2:  iq_decode_p256_hetero_loop<NCG, 2 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 3:  iq_decode_p256_hetero_loop<NCG, 3 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 4:  iq_decode_p256_hetero_loop<NCG, 4 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 5:  iq_decode_p256_hetero_loop<NCG, 5 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 6:  iq_decode_p256_hetero_loop<NCG, 6 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 7:  iq_decode_p256_hetero_loop<NCG, 7 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 8:  iq_decode_p256_hetero_loop<NCG, 8 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 9:  iq_decode_p256_hetero_loop<NCG, 9 >(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            default: iq_decode_p256_hetero_loop<NCG, 10>(acc0, w0, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
        }
        switch (mode1) {
            case 0:  iq_decode_p256_hetero_loop<NCG, 0 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 1:  iq_decode_p256_hetero_loop<NCG, 1 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 2:  iq_decode_p256_hetero_loop<NCG, 2 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 3:  iq_decode_p256_hetero_loop<NCG, 3 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 4:  iq_decode_p256_hetero_loop<NCG, 4 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 5:  iq_decode_p256_hetero_loop<NCG, 5 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 6:  iq_decode_p256_hetero_loop<NCG, 6 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 7:  iq_decode_p256_hetero_loop<NCG, 7 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 8:  iq_decode_p256_hetero_loop<NCG, 8 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            case 9:  iq_decode_p256_hetero_loop<NCG, 9 >(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
            default: iq_decode_p256_hetero_loop<NCG, 10>(acc1, w1, act, sum_in, size, tile_i, nu, iw, lane, g, t, lut); break;
        }
    }
    __shared__ float sh0[2][NCG][4][32];
    __shared__ float sh1[2][NCG][4][32];
    if (iw == 1) {
#pragma unroll
        for (int cg = 0; cg < NCG; ++cg)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sh0[iv][cg][i][lane] = acc0[cg][i];
                sh1[iv][cg][i][lane] = acc1[cg][i];
            }
    }
    __syncthreads();
    if (iw != 0 || tile >= tiles) return;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int cg = 0; cg < NCG; ++cg) {
        const int c0 = cg * 8 + 2 * t, c1 = c0 + 1;
        float v0[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v0[i] = iq3u4_silu(acc0[cg][i] + sh0[iv][cg][i][lane]) * (acc1[cg][i] + sh1[iv][cg][i][lane]);
        if (c0 < ncol) { dst[(int64_t) c0 * dst_stride + r0] = v0[0]; dst[(int64_t) c0 * dst_stride + r1] = v0[2]; }
        if (c1 < ncol) { dst[(int64_t) c1 * dst_stride + r0] = v0[1]; dst[(int64_t) c1 * dst_stride + r1] = v0[3]; }
    }
}

// Folded Per-256 Pure-INT32 Prefill GEMM (256 threads, 16.6 KB smem, 128x64/CTA)
// ---------------------------------------------------------------------------
template <int MODE, bool FOLD>
static __global__ void __launch_bounds__(256, 1) iq3u4_prefill_single_kernel(
        const char * __restrict__ w0,
        const iq8_act_p256 * __restrict__ act,
        const iq8_sum * __restrict__ sum_in,
        float * __restrict__ dst,
        const float * __restrict__ lora_ax,
        const float * __restrict__ lora_b,
        const float lora_scale,
        const int tiles,
        const int nu,
        const int ncol,
        const int64_t dst_stride) {
    constexpr bool HAS_SUM = (MODE == 5 || MODE == 8);
    __shared__ iq8_act_p256 sh[8];
    __shared__ iq8_sum sh_sum[HAS_SUM ? 8 : 1];

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (MODE == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;

    const int tile = blockIdx.y * 8 + warp;
    const bool valid_tile = (tile < tiles);

    act += (int64_t) blockIdx.x * nu * 8;
    if constexpr (HAS_SUM) {
        sum_in += (int64_t) blockIdx.x * nu * 8;
    }

    const int64_t size = (int64_t) tiles * nu * 16;
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    const uint4 * xq0 = (const uint4 *) w0 + (int64_t) tile * nu * stride + lane;

    float acc[8][4] = {};

    constexpr int N4_ACT = 8 * (int) sizeof(iq8_act_p256) / 16; // 1040 int4s

    for (int u = 0; u < nu; ++u) {
        const int4 * src_a = (const int4 *) (act + (int64_t) u * 8);
        int4 * dst_a = (int4 *) sh;
#pragma unroll
        for (int i = tid; i < N4_ACT; i += 256) {
            dst_a[i] = src_a[i];
        }
        if constexpr (HAS_SUM) {
            if (tid < 128) {
                ((int4 *) sh_sum)[tid] = ((const int4 *) (sum_in + (int64_t) u * 8))[tid];
            }
        }
        __syncthreads();

        if (valid_tile) {
            const iq_unit_meta m = iq_load_meta<MODE>(w0, size, ((int64_t) tile * nu + u) * 16 + g);
            const iq8_sum * sptr = HAS_SUM ? sh_sum : nullptr;
            const uint4 * xq_u = xq0 + (int64_t) u * stride;

            if constexpr (FOLD) {
                iq_p256_process_unit_fold<MODE, 8>(acc, xq_u, sh, sptr, m, lane, t, lut);
            } else {
                int q_acc[8][4] = {};
                if constexpr (stride == 256) {
#pragma unroll 1
                    for (int sb = 0; sb < 8; ++sb) {
                        const uint4 w = iq3u4_ld_u4(xq_u + sb * 32);
                        const float sc_lo = u4_pick_half(m.s_lo, sb);
                        const float sc_hi = u4_pick_half(m.s_hi, sb);
#pragma unroll
                        for (int cg = 0; cg < 8; ++cg) {
                            int r[4] = {0, 0, 0, 0};
                            iq_mma_k32_s8(r, w.x, w.y, w.z, w.w, sh[cg].b0[sb][lane], sh[cg].b1[sb][lane]);
                            const float2 da = sh[cg].d[t];
                            acc[cg][0] += (sc_lo * da.x) * (float) r[0];
                            acc[cg][1] += (sc_lo * da.y) * (float) r[1];
                            acc[cg][2] += (sc_hi * da.x) * (float) r[2];
                            acc[cg][3] += (sc_hi * da.y) * (float) r[3];
                        }
                    }
                } else if constexpr (stride == 128) {
#pragma unroll 1
                    for (int p = 0; p < 4; ++p) {
                        const uint4 pr = iq3u4_ld_u4(xq_u + p * 32);
                        iq_p256_sb_accum<MODE>(q_acc, acc, pr.x, pr.y, sh, sptr, m, p * 2,     lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, pr.z, pr.w, sh, sptr, m, p * 2 + 1, lane, t, lut);
                    }
                } else if constexpr (stride == 64) {
#pragma unroll 1
                    for (int c = 0; c < 2; ++c) {
                        const uint4 ch = iq3u4_ld_u4(xq_u + c * 32);
                        const int sb0 = c * 4;
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.x, 0u, sh, sptr, m, sb0 + 0, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.y, 0u, sh, sptr, m, sb0 + 1, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.z, 0u, sh, sptr, m, sb0 + 2, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.w, 0u, sh, sptr, m, sb0 + 3, lane, t, lut);
                    }
                } else {
                    const uint4 hi = iq3u4_ld_u4(xq_u + 64);
#pragma unroll 1
                    for (int c = 0; c < 2; ++c) {
                        const uint4 ch = iq3u4_ld_u4(xq_u + c * 32);
                        const int sb0 = c * 4;
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.x, (c ? hi.z : hi.x) & 0xFFFFu, sh, sptr, m, sb0 + 0, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.y, (c ? hi.z : hi.x) >> 16,     sh, sptr, m, sb0 + 1, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.z, (c ? hi.w : hi.y) & 0xFFFFu, sh, sptr, m, sb0 + 2, lane, t, lut);
                        iq_p256_sb_accum<MODE>(q_acc, acc, ch.w, (c ? hi.w : hi.y) >> 16,     sh, sptr, m, sb0 + 3, lane, t, lut);
                    }
                }

                if constexpr (MODE != 7 && MODE != 10) {
#pragma unroll
                    for (int cg = 0; cg < 8; ++cg) {
                        const float2 da = sh[cg].d[t];
                        acc[cg][0] += (m.d_lo * da.x) * (float) q_acc[cg][0];
                        acc[cg][1] += (m.d_lo * da.y) * (float) q_acc[cg][1];
                        acc[cg][2] += (m.d_hi * da.x) * (float) q_acc[cg][2];
                        acc[cg][3] += (m.d_hi * da.y) * (float) q_acc[cg][3];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!valid_tile) {
        return;
    }
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const int col_base = blockIdx.x * 64;
    const float b_lo = lora_b ? (__ldg(lora_b + r0) * lora_scale) : 0.0f;
    const float b_hi = lora_b ? (__ldg(lora_b + r1) * lora_scale) : 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int c0 = col_base + c * 8 + 2 * t;
        const int c1 = c0 + 1;
        if (c0 < ncol) {
            float y0 = acc[c][0], y2 = acc[c][2];
            if (lora_b) {
                const float ax0 = __ldg(lora_ax + c0);
                y0 = fmaf(b_lo, ax0, y0);
                y2 = fmaf(b_hi, ax0, y2);
            }
            dst[(int64_t) c0 * dst_stride + r0] = y0;
            dst[(int64_t) c0 * dst_stride + r1] = y2;
        }
        if (c1 < ncol) {
            float y1 = acc[c][1], y3 = acc[c][3];
            if (lora_b) {
                const float ax1 = __ldg(lora_ax + c1);
                y1 = fmaf(b_lo, ax1, y1);
                y3 = fmaf(b_hi, ax1, y3);
            }
            dst[(int64_t) c1 * dst_stride + r0] = y1;
            dst[(int64_t) c1 * dst_stride + r1] = y3;
        }
    }
}

// ---------------------------------------------------------------------------
// 568 TOPS Prefill: 1-Shot IQ3_U4 -> Q4_U (136 B/256) Unpack + ampere_prefill
// ---------------------------------------------------------------------------
// Temporary pool layout (0 MiB permanent weight VRAM, decode stays lossless on IQ3_U4):
//   [0 .. size*128):       int4   xq[tile * nu * 128 + p * 32 + lane] (s4 = q - 8, Q4_U A-fragment)
//   [size*128 .. size*136): float2 dm[tile * nu * 16 + row]            (x = d, y = mn + 8*d)
//   Reconstructed weight:  w ~= d * s4 + dm.y

template <typename T, int P>
static __global__ void __launch_bounds__(256) iq3u4_quantize_u4_kernel(
        const T * __restrict__ x,
        const int64_t x_stride,
        const float * __restrict__ lora_a,
        u4_act<P> * __restrict__ act,
        const int nu,
        const int ncg,
        const int ncol) {
    const int u    = blockIdx.x;
    const int c    = blockIdx.y * 8 + threadIdx.y;
    const int lane = threadIdx.x;
    float v[8] = {};
    if (c < ncol) {
        const T * x_row = x + (int64_t) c * x_stride + (int64_t) u * 256 + u4_offset(lane);
        if constexpr (sizeof(T) == 4) {
            ((float4 *) v)[0] = *(const float4 *) x_row;
            ((float4 *) v)[1] = *(const float4 *) (x_row + 32);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v[i]     = iq3u4_load_val(x_row, i);
                v[i + 4] = iq3u4_load_val(x_row, 32 + i);
            }
        }
    }
    u4_store<P>(v, lora_a, act, u, c, nu, ncg);
}

template <int MODE>
static __device__ __forceinline__ void iq_decode_sb_f32(
        float (&lo)[8],
        float (&hi)[8],
        uint32_t lo_w,
        uint32_t hi_w,
        const iq_unit_meta & m,
        int sb,
        int t,
        int lut) {
    if constexpr (MODE == 0) {
        const float sc_lo = m.d_lo * (float) (2u * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1u);
        const float sc_hi = m.d_hi * (float) (2u * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n0l = (int) ((lo_w >> ( 4 * k)) & 0xFu);
            const int n1l = (int) ((lo_w >> (16 + 4 * k)) & 0xFu);
            const int n0h = (int) ((hi_w >> ( 4 * k)) & 0xFu);
            const int n1h = (int) ((hi_w >> (16 + 4 * k)) & 0xFu);
            lo[k]     = sc_lo * (float) (2 * n0l - 15);
            lo[k + 4] = sc_lo * (float) (2 * n1l - 15);
            hi[k]     = sc_hi * (float) (2 * n0h - 15);
            hi[k + 4] = sc_hi * (float) (2 * n1h - 15);
        }
    } else if constexpr (MODE == 1) {
        const float sc_lo = m.d_lo * (float) (2u * ((m.s_lo.x >> (4 * sb)) & 0xFu) + 1u);
        const float sc_hi = m.d_hi * (float) (2u * ((m.s_hi.x >> (4 * sb)) & 0xFu) + 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int n0l = (int) ((lo_w >> ( 4 * k)) & 0xFu);
            const int n1l = (int) ((lo_w >> (16 + 4 * k)) & 0xFu);
            const int n0h = (int) ((hi_w >> ( 4 * k)) & 0xFu);
            const int n1h = (int) ((hi_w >> (16 + 4 * k)) & 0xFu);
            lo[k]     = sc_lo * (float) (4 * n0l - 30 + (n0l == 15) - (n0l == 0));
            lo[k + 4] = sc_lo * (float) (4 * n1l - 30 + (n1l == 15) - (n1l == 0));
            hi[k]     = sc_hi * (float) (4 * n0h - 30 + (n0h == 15) - (n0h == 0));
            hi[k + 4] = sc_hi * (float) (4 * n1h - 30 + (n1h == 15) - (n1h == 0));
        }
    } else if constexpr (MODE == 2) {
        const uint32_t a0 = iq_decode_iq2_3b( lo_w        & 0xFFu,  hi_w        & 0xFu);
        const uint32_t a2 = iq_decode_iq2_3b((lo_w >>  8) & 0xFFu, (hi_w >>  4) & 0xFu);
        const uint32_t a1 = iq_decode_iq2_3b((lo_w >> 16) & 0xFFu, (hi_w >>  8) & 0xFu);
        const uint32_t a3 = iq_decode_iq2_3b((lo_w >> 24) & 0xFFu, (hi_w >> 12) & 0xFu);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const float sc0_lo = m.d_lo * (float) (2u * ((w0 >> (shf    )) & 0xFu) + 1u);
        const float sc1_lo = m.d_lo * (float) (2u * ((w0 >> (shf + 4)) & 0xFu) + 1u);
        const float sc0_hi = m.d_hi * (float) (2u * ((w1 >> (shf    )) & 0xFu) + 1u);
        const float sc1_hi = m.d_hi * (float) (2u * ((w1 >> (shf + 4)) & 0xFu) + 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = sc0_lo * (float) (int8_t) ((a0 >> (8 * k)) & 0xFFu);
            lo[k + 4] = sc1_lo * (float) (int8_t) ((a2 >> (8 * k)) & 0xFFu);
            hi[k]     = sc0_hi * (float) (int8_t) ((a1 >> (8 * k)) & 0xFFu);
            hi[k + 4] = sc1_hi * (float) (int8_t) ((a3 >> (8 * k)) & 0xFFu);
        }
    } else if constexpr (MODE == 3) {
        const int bit0 = sb * 4 + (t >> 1);
        const int bit1 = bit0 + 2;
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, (m.dm_lo_m >> bit0) & 1u);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, (m.dm_lo_m >> bit1) & 1u);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, (m.dm_hi_m >> bit0) & 1u);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, (m.dm_hi_m >> bit1) & 1u);
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const int shf = 8 * (sb & 3);
        const float sc0_lo = m.d_lo * (float) (2u * ((w0 >> (shf    )) & 0xFu) + 1u);
        const float sc1_lo = m.d_lo * (float) (2u * ((w0 >> (shf + 4)) & 0xFu) + 1u);
        const float sc0_hi = m.d_hi * (float) (2u * ((w1 >> (shf    )) & 0xFu) + 1u);
        const float sc1_hi = m.d_hi * (float) (2u * ((w1 >> (shf + 4)) & 0xFu) + 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = sc0_lo * (float) (int8_t) ((a0 >> (8 * k)) & 0xFFu);
            lo[k + 4] = sc1_lo * (float) (int8_t) ((a2 >> (8 * k)) & 0xFFu);
            hi[k]     = sc0_hi * (float) (int8_t) ((a1 >> (8 * k)) & 0xFFu);
            hi[k + 4] = sc1_hi * (float) (int8_t) ((a3 >> (8 * k)) & 0xFFu);
        }
    } else if constexpr (MODE == 4) {
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu) | (iq_spread_4bits_to_bytes( hi_w        & 0xFu) << 2);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  4) & 0xFu) << 2);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >>  8) & 0xFu) << 2);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu) | (iq_spread_4bits_to_bytes((hi_w >> 12) & 0xFu) << 2);
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const float s0_lo = m.d_lo * (float) (int8_t) ((w0 >> (shf    )) & 0xFFu);
        const float s1_lo = m.d_lo * (float) (int8_t) ((w0 >> (shf + 8)) & 0xFFu);
        const float s0_hi = m.d_hi * (float) (int8_t) ((w1 >> (shf    )) & 0xFFu);
        const float s1_hi = m.d_hi * (float) (int8_t) ((w1 >> (shf + 8)) & 0xFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = s0_lo * (float) ((int) ((u0 >> (8 * k)) & 0xFFu) - 4);
            lo[k + 4] = s1_lo * (float) ((int) ((u2 >> (8 * k)) & 0xFFu) - 4);
            hi[k]     = s0_hi * (float) ((int) ((u1 >> (8 * k)) & 0xFFu) - 4);
            hi[k + 4] = s1_hi * (float) ((int) ((u3 >> (8 * k)) & 0xFFu) - 4);
        }
    } else if constexpr (MODE == 5) {
        const uint32_t w0 = u4_pick_word(m.s_lo, sb >> 1);
        const uint32_t w1 = u4_pick_word(m.s_hi, sb >> 1);
        const int shf = (sb & 1) ? 16 : 0;
        const uint32_t b00 = (w0 >> (shf    )) & 0xFFu;
        const uint32_t b01 = (w0 >> (shf + 8)) & 0xFFu;
        const uint32_t b10 = (w1 >> (shf    )) & 0xFFu;
        const uint32_t b11 = (w1 >> (shf + 8)) & 0xFFu;
        const float dl0_lo = m.d_lo  * (float) (b00 & 0xFu), ml0_lo = m.dm_lo * (float) (b00 >> 4);
        const float dl1_lo = m.d_lo  * (float) (b01 & 0xFu), ml1_lo = m.dm_lo * (float) (b01 >> 4);
        const float dl0_hi = m.d_hi  * (float) (b10 & 0xFu), ml0_hi = m.dm_hi * (float) (b10 >> 4);
        const float dl1_hi = m.d_hi  * (float) (b11 & 0xFu), ml1_hi = m.dm_hi * (float) (b11 >> 4);
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = fmaf(dl0_lo, (float) ((u0 >> (8 * k)) & 0xFFu), -ml0_lo);
            lo[k + 4] = fmaf(dl1_lo, (float) ((u2 >> (8 * k)) & 0xFFu), -ml1_lo);
            hi[k]     = fmaf(dl0_hi, (float) ((u1 >> (8 * k)) & 0xFFu), -ml0_hi);
            hi[k + 4] = fmaf(dl1_hi, (float) ((u3 >> (8 * k)) & 0xFFu), -ml1_hi);
        }
    } else if constexpr (MODE == 6) {
        const uint32_t w0 = (sb < 4) ? m.s_lo.x : m.s_lo.y;
        const uint32_t w1 = (sb < 4) ? m.s_hi.x : m.s_hi.y;
        const float sc_lo = m.d_lo * (float) (int8_t) ((w0 >> (8 * (sb & 3))) & 0xFFu);
        const float sc_hi = m.d_hi * (float) (int8_t) ((w1 >> (8 * (sb & 3))) & 0xFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = sc_lo * (float) (int8_t) __shfl_sync(0xffffffffu, lut, (int) ((lo_w >> (     4 * k)) & 0xFu));
            lo[k + 4] = sc_lo * (float) (int8_t) __shfl_sync(0xffffffffu, lut, (int) ((lo_w >> (16 + 4 * k)) & 0xFu));
            hi[k]     = sc_hi * (float) (int8_t) __shfl_sync(0xffffffffu, lut, (int) ((hi_w >> (     4 * k)) & 0xFu));
            hi[k + 4] = sc_hi * (float) (int8_t) __shfl_sync(0xffffffffu, lut, (int) ((hi_w >> (16 + 4 * k)) & 0xFu));
        }
    } else if constexpr (MODE == 7) {
        const float sc_lo = u2_pick_half(m.d4_lo, sb >> 1);
        const float sc_hi = u2_pick_half(m.d4_hi, sb >> 1);
        const uint32_t u0 = iq_unpack_2b_4( lo_w        & 0xFFu);
        const uint32_t u2 = iq_unpack_2b_4((lo_w >>  8) & 0xFFu);
        const uint32_t u1 = iq_unpack_2b_4((lo_w >> 16) & 0xFFu);
        const uint32_t u3 = iq_unpack_2b_4((lo_w >> 24) & 0xFFu);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = sc_lo * (float) ((int) ((u0 >> (8 * k)) & 0xFFu) - 1);
            lo[k + 4] = sc_lo * (float) ((int) ((u2 >> (8 * k)) & 0xFFu) - 1);
            hi[k]     = sc_hi * (float) ((int) ((u1 >> (8 * k)) & 0xFFu) - 1);
            hi[k + 4] = sc_hi * (float) ((int) ((u3 >> (8 * k)) & 0xFFu) - 1);
        }
    } else if constexpr (MODE == 8) {
        const float dl_lo = m.d_lo  * (float) iq_pick_byte(m.s_lo, sb);
        const float ml_lo = m.dm_lo * (float) iq_pick_byte(m.s_lo, 8 + sb);
        const float dl_hi = m.d_hi  * (float) iq_pick_byte(m.s_hi, sb);
        const float ml_hi = m.dm_hi * (float) iq_pick_byte(m.s_hi, 8 + sb);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = fmaf(dl_lo, (float) ((lo_w >> (     4 * k)) & 0xFu), -ml_lo);
            lo[k + 4] = fmaf(dl_lo, (float) ((lo_w >> (16 + 4 * k)) & 0xFu), -ml_lo);
            hi[k]     = fmaf(dl_hi, (float) ((hi_w >> (     4 * k)) & 0xFu), -ml_hi);
            hi[k + 4] = fmaf(dl_hi, (float) ((hi_w >> (16 + 4 * k)) & 0xFu), -ml_hi);
        }
    } else {
        // MODE == 9 (IQ1_S)
        const uint32_t n_lo = (m.s_lo.x >> (4 * sb)) & 0xFu;
        const uint32_t n_hi = (m.s_hi.x >> (4 * sb)) & 0xFu;
        const uint32_t a0 = iq_decode_iq1_2b( lo_w        & 0xFFu, n_lo >> 3);
        const uint32_t a2 = iq_decode_iq1_2b((lo_w >>  8) & 0xFFu, n_lo >> 3);
        const uint32_t a1 = iq_decode_iq1_2b((lo_w >> 16) & 0xFFu, n_hi >> 3);
        const uint32_t a3 = iq_decode_iq1_2b((lo_w >> 24) & 0xFFu, n_hi >> 3);
        const float sc_lo = m.d_lo * (float) (2u * (n_lo & 7u) + 1u);
        const float sc_hi = m.d_hi * (float) (2u * (n_hi & 7u) + 1u);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo[k]     = sc_lo * (float) (int8_t) ((a0 >> (8 * k)) & 0xFFu);
            lo[k + 4] = sc_lo * (float) (int8_t) ((a2 >> (8 * k)) & 0xFFu);
            hi[k]     = sc_hi * (float) (int8_t) ((a1 >> (8 * k)) & 0xFFu);
            hi[k + 4] = sc_hi * (float) (int8_t) ((a3 >> (8 * k)) & 0xFFu);
        }
    }
}

template <int MODE>
static __global__ void __launch_bounds__(128) iq3u4_unpack_to_q4u_kernel(
        const char * __restrict__ w_src,
        char * __restrict__ w_dst,
        const int tiles,
        const int nu) {
    const int u    = blockIdx.x;
    const int tile = blockIdx.y * 4 + threadIdx.y;
    const int lane = threadIdx.x;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int lut  = (MODE == 6) ? (int) d_kvalues_iq4nl[lane & 15] : 0;

    if (tile >= tiles) {
        return;
    }

    const int64_t size = (int64_t) tiles * nu * 16;
    const int64_t tu   = (int64_t) tile * nu + u;
    constexpr int stride = iq_xq_u4_per_tu<MODE>();
    const uint4 * xq_u = (const uint4 *) w_src + tu * stride + lane;

    uint4 w[stride / 32];
    iq_preload_unit_w<MODE>(w, xq_u);
    const iq_unit_meta m = iq_load_meta<MODE>(w_src, size, tu * 16 + g);

    // Pass 1: exact per-256 affine range [mn, mx] across 8 subblocks (32*8 = 256 weights/row)
    float mn_lo =  INFINITY, mx_lo = -INFINITY;
    float mn_hi =  INFINITY, mx_hi = -INFINITY;
#pragma unroll
    for (int sb = 0; sb < 8; ++sb) {
        uint32_t lo_w, hi_w;
        iq_pick_sb_words<MODE>(w, sb, lo_w, hi_w);
        float fl[8], fh[8];
        iq_decode_sb_f32<MODE>(fl, fh, lo_w, hi_w, m, sb, t, lut);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            mn_lo = fminf(mn_lo, fl[k]);
            mx_lo = fmaxf(mx_lo, fl[k]);
            mn_hi = fminf(mn_hi, fh[k]);
            mx_hi = fmaxf(mx_hi, fh[k]);
        }
    }
    mn_lo = fminf(mn_lo, __shfl_xor_sync(0xffffffffu, mn_lo, 1));
    mn_lo = fminf(mn_lo, __shfl_xor_sync(0xffffffffu, mn_lo, 2));
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 1));
    mx_lo = fmaxf(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, 2));
    mn_hi = fminf(mn_hi, __shfl_xor_sync(0xffffffffu, mn_hi, 1));
    mn_hi = fminf(mn_hi, __shfl_xor_sync(0xffffffffu, mn_hi, 2));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 1));
    mx_hi = fmaxf(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, 2));

    const float d_lo   = (mx_lo > mn_lo) ? ((mx_lo - mn_lo) * (1.0f / 15.0f)) : 0.0f;
    const float inv_lo = (mx_lo > mn_lo) ? (15.0f / (mx_lo - mn_lo)) : 0.0f;
    const float m_lo   = fmaf(8.0f, d_lo, mn_lo);
    const float d_hi   = (mx_hi > mn_hi) ? ((mx_hi - mn_hi) * (1.0f / 15.0f)) : 0.0f;
    const float inv_hi = (mx_hi > mn_hi) ? (15.0f / (mx_hi - mn_hi)) : 0.0f;
    const float m_hi   = fmaf(8.0f, d_hi, mn_hi);

    // Pass 2: pack 4 Q4_U A-fragment int4s (sb0 = 2*p low nibbles, sb1 = 2*p+1 high nibbles)
    int4 * out_q = (int4 *) w_dst + tu * 128 + lane;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t lo0, hi0, lo1, hi1;
        iq_pick_sb_words<MODE>(w, p * 2,     lo0, hi0);
        iq_pick_sb_words<MODE>(w, p * 2 + 1, lo1, hi1);
        float f0l[8], f0h[8], f1l[8], f1h[8];
        iq_decode_sb_f32<MODE>(f0l, f0h, lo0, hi0, m, p * 2,     t, lut);
        iq_decode_sb_f32<MODE>(f1l, f1h, lo1, hi1, m, p * 2 + 1, t, lut);
        uint32_t ax = 0u, ay = 0u, az = 0u, aw = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t n0lx = (uint32_t) ((max(0, min(15, (int) rintf((f0l[k]     - mn_lo) * inv_lo)))) ^ 8) & 0xFu;
            const uint32_t n1lx = (uint32_t) ((max(0, min(15, (int) rintf((f1l[k]     - mn_lo) * inv_lo)))) ^ 8) & 0xFu;
            const uint32_t n0hx = (uint32_t) ((max(0, min(15, (int) rintf((f0h[k]     - mn_hi) * inv_hi)))) ^ 8) & 0xFu;
            const uint32_t n1hx = (uint32_t) ((max(0, min(15, (int) rintf((f1h[k]     - mn_hi) * inv_hi)))) ^ 8) & 0xFu;
            const uint32_t n0lz = (uint32_t) ((max(0, min(15, (int) rintf((f0l[k + 4] - mn_lo) * inv_lo)))) ^ 8) & 0xFu;
            const uint32_t n1lz = (uint32_t) ((max(0, min(15, (int) rintf((f1l[k + 4] - mn_lo) * inv_lo)))) ^ 8) & 0xFu;
            const uint32_t n0hz = (uint32_t) ((max(0, min(15, (int) rintf((f0h[k + 4] - mn_hi) * inv_hi)))) ^ 8) & 0xFu;
            const uint32_t n1hz = (uint32_t) ((max(0, min(15, (int) rintf((f1h[k + 4] - mn_hi) * inv_hi)))) ^ 8) & 0xFu;
            ax |= (n0lx | (n1lx << 4)) << (8 * k);
            ay |= (n0hx | (n1hx << 4)) << (8 * k);
            az |= (n0lz | (n1lz << 4)) << (8 * k);
            aw |= (n0hz | (n1hz << 4)) << (8 * k);
        }
        out_q[p * 32] = make_int4((int) ax, (int) ay, (int) az, (int) aw);
    }

    if (t == 0) {
        float2 * out_dm = (float2 *) (w_dst + size * 128);
        out_dm[tu * 16 + g]     = make_float2(d_lo, m_lo);
        out_dm[tu * 16 + g + 8] = make_float2(d_hi, m_hi);
    }
}

static void dispatch_unpack_to_q4u(
        int mode, const char * w_src, char * w_dst, int tiles, int nu, cudaStream_t stream) {
    const dim3 grid(nu, (tiles + 3) / 4), block(32, 4);
    switch (mode) {
        case 0: iq3u4_unpack_to_q4u_kernel<0><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 1: iq3u4_unpack_to_q4u_kernel<1><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 2: iq3u4_unpack_to_q4u_kernel<2><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 3: iq3u4_unpack_to_q4u_kernel<3><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 4: iq3u4_unpack_to_q4u_kernel<4><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 5: iq3u4_unpack_to_q4u_kernel<5><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 6: iq3u4_unpack_to_q4u_kernel<6><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 7: iq3u4_unpack_to_q4u_kernel<7><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 8: iq3u4_unpack_to_q4u_kernel<8><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        case 9: iq3u4_unpack_to_q4u_kernel<9><<<grid, block, 0, stream>>>(w_src, w_dst, tiles, nu); break;
        default: GGML_ABORT("iq3u4_unpack_to_q4u: invalid mode");
    }
}

// Unified Q4_U-format prefill GEMM (EXACT ampere_prefill_mul_mat inner loop).
template <int P, bool swiglu, bool lora = false>
static __global__ void __launch_bounds__(256) iq3u4_q4u_prefill_kernel(
        const char * __restrict__ w0,
        const char * __restrict__ w1,
        const u4_act<P> * __restrict__ act,
        float * __restrict__ dst,
        const float * __restrict__ lora_b,
        const float lora_scale,
        const int tiles,
        const int nu,
        const int ncol,
        const int64_t dst_stride) {
    __shared__ u4_act<P> sh[8];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int tile = blockIdx.y * 8 + warp;
    const bool valid_tile = (tile < tiles);

    act += (int64_t) blockIdx.x * nu * 8;

    const int64_t size    = (int64_t) tiles * nu * 16;
    const int64_t md_base = (int64_t) tile * nu * 16 + g;
    const int4   * xq0 = (const int4   *) w0 + (int64_t) tile * nu * 128 + lane;
    const float2 * xd0 = (const float2 *) (w0 + size * 128) + md_base;
    const int4   * xq1 = swiglu ? ((const int4   *) w1 + (int64_t) tile * nu * 128 + lane) : nullptr;
    const float2 * xd1 = swiglu ? ((const float2 *) (w1 + size * 128) + md_base) : nullptr;

    float acc[8][4] = {};
    float acc_up[8][4];
    if constexpr (swiglu) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_up[c][i] = 0.0f;
            }
        }
    }
    float2 la_acc[8];
    if constexpr (lora) {
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            la_acc[c] = make_float2(0.0f, 0.0f);
        }
    }

    auto run_tile = [&](const int4 * xq, const float2 * xd, const int u, float (&out)[8][4]) {
        int4 x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = u4_load(xq + (int64_t) u * 128 + j * 32);
        }
        const float2 dm0 = __ldg(xd + (int64_t) u * 16);
        const float2 dm1 = __ldg(xd + (int64_t) u * 16 + 8);
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            int q[4] = {0, 0, 0, 0};
#pragma unroll
            for (int p = P - 1; p >= 0; --p) {
                if constexpr (P > 1) {
                    if (p < P - 1) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            q[i] <<= 4;
                        }
                    }
                }
                const int4 ba = sh[c].q[p][0][lane];
                const int4 bb = sh[c].q[p][1][lane];
                if (p == P - 1) {
                    u4_mma<true >(q, x[0], ba.x, ba.y);
                    u4_mma<true >(q, x[1], ba.z, ba.w);
                    u4_mma<true >(q, x[2], bb.x, bb.y);
                    u4_mma<true >(q, x[3], bb.z, bb.w);
                } else {
                    u4_mma<false>(q, x[0], ba.x, ba.y);
                    u4_mma<false>(q, x[1], ba.z, ba.w);
                    u4_mma<false>(q, x[2], bb.x, bb.y);
                    u4_mma<false>(q, x[3], bb.z, bb.w);
                }
            }
            const float4 sv = sh[c].s[t];
            out[c][0] += fmaf(dm0.x * sv.x, (float) q[0], dm0.y * sv.z);
            out[c][1] += fmaf(dm0.x * sv.y, (float) q[1], dm0.y * sv.w);
            out[c][2] += fmaf(dm1.x * sv.x, (float) q[2], dm1.y * sv.z);
            out[c][3] += fmaf(dm1.x * sv.y, (float) q[3], dm1.y * sv.w);
        }
    };

    for (int u = 0; u < nu; ++u) {
        const int4 * src = (const int4 *) (act + (int64_t) u * 8);
        int4 * dst_sh = (int4 *) sh;
        constexpr int N4 = 8 * (int) sizeof(u4_act<P>) / 16;
        for (int i = tid; i < N4; i += 256) {
            dst_sh[i] = src[i];
        }
        __syncthreads();
        if (valid_tile) {
            run_tile(xq0, xd0, u, acc);
            if constexpr (swiglu) {
                run_tile(xq1, xd1, u, acc_up);
            }
            if constexpr (lora) {
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const float2 lv = sh[c].la[t];
                    la_acc[c].x += lv.x;
                    la_acc[c].y += lv.y;
                }
            }
        }
        __syncthreads();
    }

    if (!valid_tile) {
        return;
    }
    const int tok0 = blockIdx.x * 64;
    const float b0 = lora ? (__ldg(lora_b + tile * 16 + g) * lora_scale) : 0.0f;
    const float b1 = lora ? (__ldg(lora_b + tile * 16 + g + 8) * lora_scale) : 0.0f;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        const int col0 = tok0 + c * 8 + 2 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = col0 + (i & 1);
            if (col < ncol) {
                float f = acc[c][i];
                if constexpr (swiglu) {
                    f = iq3u4_silu(f) * acc_up[c][i];
                }
                if constexpr (lora) {
                    f = fmaf(i < 2 ? b0 : b1, (i & 1) ? la_acc[c].y : la_acc[c].x, f);
                }
                dst[(int64_t) col * dst_stride + tile * 16 + g + 8 * (i >> 1)] = f;
            }
        }
    }
}

static int ampere_iq3_prefill_planes() {
    const char * env = getenv("AMPERE_IQ3_PREFILL_BITS");
    if (!env || env[0] == '\0') {
        env = getenv("AMPERE_PREFILL_BITS");
    }
    if (!env || env[0] == '\0') {
        return 1; // default: W4A4 (568 TOPS m16n8k64.s4)
    }
    const int bits = atoi(env);
    if (bits == 4) return 1;
    if (bits == 8) return 2;
    return 0; // legacy W8A8 s8 prefill
}

static int ampere_iq3_prefill_min_n() {
    const char * env = getenv("AMPERE_IQ3_PREFILL_MIN_N");
    if (!env || env[0] == '\0') {
        env = getenv("AMPERE_PREFILL_MIN_N");
    }
    return env && env[0] != '\0' ? atoi(env) : 64;
}

template <int P>
static void iq3u4_quantize_u4_x(
        cudaStream_t stream,
        const ggml_tensor * x,
        const float * lora_a,
        u4_act<P> * act,
        int nu,
        int ncg,
        int ngroups,
        int ncol) {
    const dim3 qgrid(nu, ngroups), qblock(32, 8);
    if (x->type == GGML_TYPE_F32) {
        iq3u4_quantize_u4_kernel<float, P><<<qgrid, qblock, 0, stream>>>(
            (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), lora_a, act, nu, ncg, ncol);
    } else {
        iq3u4_quantize_u4_kernel<__nv_bfloat16, P><<<qgrid, qblock, 0, stream>>>(
            (const __nv_bfloat16 *) x->data, (int64_t) (x->nb[1] / sizeof(__nv_bfloat16)), lora_a, act, nu, ncg, ncol);
    }
}

static void dispatch_prefill_single(
        int mode, const char * w0, const iq8_act_p256 * act, const iq8_sum * sum_in, float * dst,
        const float * lora_ax, const float * lora_b, float lora_scale,
        int tiles, int nu, int ncol, int64_t dst_stride, dim3 pgrid, cudaStream_t stream);
static void iq3u4_quantize_p256_x(
        cudaStream_t stream,
        const ggml_tensor * x,
        const float * lora_a,
        float * lora_ax,
        iq8_act_p256 * act,
        iq8_sum * sum_out,
        bool need_sum,
        int nu,
        int ncg,
        int ngroups,
        int ncol);

template <int P>
static void iq3u4_run_prefill_s4(ggml_backend_cuda_context & ctx, const ggml_cuda_iq3u4_plan & plan) {
    cudaStream_t stream = ctx.stream();
    const iq3u4_mats & mats = plan.mats;
    const size_t cnt = ggml_cuda_iq3u4_act_count(plan);

    bool any_s4 = false;
    bool any_s8 = false;
    size_t max_bytes = 0;
    for (int k = 0; k < mats.n; ++k) {
        if (mats.mode[k] == 10) {
            any_s8 = true;
        } else {
            any_s4 = true;
            const size_t b = (size_t) mats.tiles[k] * (size_t) plan.nu * 16 * 136;
            if (b > max_bytes) max_bytes = b;
        }
    }

    if (plan.swiglu && !any_s8) {
        const int tiles = mats.tiles[0];
        const size_t bytes = (size_t) tiles * (size_t) plan.nu * 16 * 136;
        ggml_cuda_pool_alloc<u4_act<P>> act(ctx.pool(), cnt);
        ggml_cuda_pool_alloc<char> tmp0(ctx.pool(), bytes);
        ggml_cuda_pool_alloc<char> tmp1(ctx.pool(), bytes);
        iq3u4_quantize_u4_x<P>(stream, plan.x, nullptr, act.get(), plan.nu, plan.ncg, plan.ngroups, plan.ncol);
        dispatch_unpack_to_q4u(mats.mode[0], mats.w[0], tmp0.get(), tiles, plan.nu, stream);
        dispatch_unpack_to_q4u(mats.mode[1], mats.w[1], tmp1.get(), tiles, plan.nu, stream);
        const dim3 pgrid(plan.nsets, (tiles + 7) / 8);
        iq3u4_q4u_prefill_kernel<P, true, false><<<pgrid, 256, 0, stream>>>(
            tmp0.get(), tmp1.get(), act.get(), mats.dst[0], nullptr, 0.0f, tiles, plan.nu, plan.ncol, mats.dst_stride[0]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (any_s4) {
        ggml_cuda_pool_alloc<u4_act<P>> act(ctx.pool(), cnt);
        ggml_cuda_pool_alloc<char> tmp(ctx.pool(), max_bytes);
        iq3u4_quantize_u4_x<P>(stream, plan.x, plan.lora_a, act.get(), plan.nu, plan.ncg, plan.ngroups, plan.ncol);
        for (int k = 0; k < mats.n; ++k) {
            if (mats.mode[k] == 10) continue;
            const int tiles = mats.tiles[k];
            dispatch_unpack_to_q4u(mats.mode[k], mats.w[k], tmp.get(), tiles, plan.nu, stream);
            const dim3 pgrid(plan.nsets, (tiles + 7) / 8);
            if (plan.lora_a) {
                iq3u4_q4u_prefill_kernel<P, false, true><<<pgrid, 256, 0, stream>>>(
                    tmp.get(), nullptr, act.get(), mats.dst[k], plan.lora_b, plan.lora_scale, tiles, plan.nu, plan.ncol, mats.dst_stride[k]);
            } else {
                iq3u4_q4u_prefill_kernel<P, false, false><<<pgrid, 256, 0, stream>>>(
                    tmp.get(), nullptr, act.get(), mats.dst[k], nullptr, 0.0f, tiles, plan.nu, plan.ncol, mats.dst_stride[k]);
            }
        }
    }

    if (any_s8) {
        ggml_cuda_pool_alloc<iq8_act_p256> act8(ctx.pool(), cnt);
        iq3u4_quantize_p256_x(stream, plan.x, nullptr, nullptr, act8.get(), nullptr, false, plan.nu, plan.ncg, plan.ngroups, plan.ncol);
        for (int k = 0; k < mats.n; ++k) {
            if (mats.mode[k] != 10) continue;
            const dim3 pgrid(plan.nsets, (mats.tiles[k] + 7) / 8);
            dispatch_prefill_single(10, mats.w[k], act8.get(), nullptr, mats.dst[k],
                                    nullptr, nullptr, 0.0f,
                                    mats.tiles[k], plan.nu, plan.ncol, mats.dst_stride[k], pgrid, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// Dispatchers
// ---------------------------------------------------------------------------
template <int NCG, int NT>
static void dispatch_decode_mats(
        int mode, const iq3u4_mats & mats, const iq8_act * act, const iq8_sum * sum_in,
        const float * lora_ax, const float * lora_b, float lora_scale,
        int nu, int ncol, cudaStream_t stream) {
    int blocks = 0;
    for (int i = 0; i < mats.n; ++i) {
        blocks += (mats.tiles[i] + 2 * NT - 1) / (2 * NT);
    }
    const dim3 dgrid(blocks), dblock(32, 4);
    switch (mode) {
        case 0: iq3u4_decode_kernel<NCG, 0, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 1: iq3u4_decode_kernel<NCG, 1, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 2: iq3u4_decode_kernel<NCG, 2, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 3: iq3u4_decode_kernel<NCG, 3, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 4: iq3u4_decode_kernel<NCG, 4, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 5: iq3u4_decode_kernel<NCG, 5, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 6: iq3u4_decode_kernel<NCG, 6, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 7: iq3u4_decode_kernel<NCG, 7, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 8: iq3u4_decode_kernel<NCG, 8, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 9: iq3u4_decode_kernel<NCG, 9, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 10: iq3u4_decode_kernel<NCG, 10, NT><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        default: GGML_ABORT("iq3u4_decode: invalid mode");
    }
}

template <int NCG>
static void dispatch_decode_hetero(
        const iq3u4_mats & mats, const iq8_act * act, const iq8_sum * sum_in,
        int nu, int ncol, cudaStream_t stream) {
    int blocks = 0;
    for (int i = 0; i < mats.n; ++i) {
        blocks += (mats.tiles[i] + 1) / 2;
    }
    const dim3 dgrid(blocks), dblock(32, 4);
    iq3u4_decode_hetero_kernel<NCG><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, nu, ncol);
}

template <int NCG, int NT, bool WRITE_IQ8 = false, bool WRITE_SUM_OUT = false>
static void dispatch_decode_swiglu_nt(
        int m0, int m1, const char * w0, const char * w1, const iq8_act * act, const iq8_sum * sum_in,
        float * dst, iq8_act * down_act, iq8_sum * down_sum,
        int tiles, int nu, int ncol, int64_t dst_stride, cudaStream_t stream) {
    const dim3 dgrid((tiles + 2 * NT - 1) / (2 * NT)), dblock(32, 4);
    const int pair = m0 * 16 + m1;
    switch (pair) {
        case 2*16+5: iq3u4_decode_swiglu_exact_kernel<NCG, 2, 5, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 1*16+0: iq3u4_decode_swiglu_exact_kernel<NCG, 1, 0, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 1*16+1: iq3u4_decode_swiglu_exact_kernel<NCG, 1, 1, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 1*16+2: iq3u4_decode_swiglu_exact_kernel<NCG, 1, 2, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 2*16+1: iq3u4_decode_swiglu_exact_kernel<NCG, 2, 1, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 2*16+2: iq3u4_decode_swiglu_exact_kernel<NCG, 2, 2, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 0*16+2: iq3u4_decode_swiglu_exact_kernel<NCG, 0, 2, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 2*16+0: iq3u4_decode_swiglu_exact_kernel<NCG, 2, 0, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 0*16+0: iq3u4_decode_swiglu_exact_kernel<NCG, 0, 0, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        case 8*16+8: iq3u4_decode_swiglu_exact_kernel<NCG, 8, 8, NT, WRITE_IQ8, WRITE_SUM_OUT><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride); break;
        default: {
            const dim3 rgrid((tiles + 1) / 2);
            iq3u4_decode_swiglu_rt_kernel<NCG, WRITE_IQ8, WRITE_SUM_OUT><<<rgrid, dblock, 0, stream>>>(w0, w1, m0, m1, act, sum_in, dst, down_act, down_sum, tiles, nu, ncol, dst_stride);
            break;
        }
    }
}

template <int NCG>
static void dispatch_decode_p256_mats(
        int mode, const iq3u4_mats & mats, const iq8_act_p256 * act, const iq8_sum * sum_in,
        const float * lora_ax, const float * lora_b, float lora_scale, int nu, int ncol, cudaStream_t stream) {
    if constexpr (NCG <= 2) {
        if (mode == 1 && nu >= 12 && (nu % 3 == 0)) {
            int blocks = 0;
            for (int i = 0; i < mats.n; ++i) blocks += mats.tiles[i];
            const dim3 dgrid(blocks), dblock(32, 3);
            iq3u4_decode_p256_kernel<NCG, 1, 1, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol);
            return;
        }
        if (mode != 10 && nu >= 12 && (nu % 3 == 0)) {
            int blocks = 0;
            for (int i = 0; i < mats.n; ++i) blocks += (mats.tiles[i] + 1) / 2;
            const dim3 dgrid(blocks), dblock(32, 3);
            switch (mode) {
                case 0: iq3u4_decode_p256_kernel<NCG, 0, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 1: iq3u4_decode_p256_kernel<NCG, 1, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 2: iq3u4_decode_p256_kernel<NCG, 2, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 3: iq3u4_decode_p256_kernel<NCG, 3, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 4: iq3u4_decode_p256_kernel<NCG, 4, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 5: iq3u4_decode_p256_kernel<NCG, 5, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 6: iq3u4_decode_p256_kernel<NCG, 6, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 7: iq3u4_decode_p256_kernel<NCG, 7, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 8: iq3u4_decode_p256_kernel<NCG, 8, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 9: iq3u4_decode_p256_kernel<NCG, 9, 2, 3, 1><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                default: break;
            }
        }
        if (mode != 10) {
            int blocks = 0;
            for (int i = 0; i < mats.n; ++i) blocks += (mats.tiles[i] + 3) / 4;
            const dim3 dgrid(blocks), dblock(32, 4);
            switch (mode) {
                case 0: iq3u4_decode_p256_kernel<NCG, 0, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 1: iq3u4_decode_p256_kernel<NCG, 1, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 2: iq3u4_decode_p256_kernel<NCG, 2, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 3: iq3u4_decode_p256_kernel<NCG, 3, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 4: iq3u4_decode_p256_kernel<NCG, 4, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 5: iq3u4_decode_p256_kernel<NCG, 5, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 6: iq3u4_decode_p256_kernel<NCG, 6, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 7: iq3u4_decode_p256_kernel<NCG, 7, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 8: iq3u4_decode_p256_kernel<NCG, 8, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                case 9: iq3u4_decode_p256_kernel<NCG, 9, 2, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); return;
                default: break;
            }
        }
    }
    int blocks = 0;
    for (int i = 0; i < mats.n; ++i) blocks += (mats.tiles[i] + 1) / 2;
    const dim3 dgrid(blocks), dblock(32, 4);
    switch (mode) {
        case 0:  iq3u4_decode_p256_kernel<NCG, 0,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 1:  iq3u4_decode_p256_kernel<NCG, 1,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 2:  iq3u4_decode_p256_kernel<NCG, 2,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 3:  iq3u4_decode_p256_kernel<NCG, 3,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 4:  iq3u4_decode_p256_kernel<NCG, 4,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 5:  iq3u4_decode_p256_kernel<NCG, 5,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 6:  iq3u4_decode_p256_kernel<NCG, 6,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 7:  iq3u4_decode_p256_kernel<NCG, 7,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 8:  iq3u4_decode_p256_kernel<NCG, 8,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 9:  iq3u4_decode_p256_kernel<NCG, 9,  1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        case 10: iq3u4_decode_p256_kernel<NCG, 10, 1, 2, 2><<<dgrid, dblock, 0, stream>>>(mats, act, sum_in, lora_ax, lora_b, lora_scale, nu, ncol); break;
        default: GGML_ABORT("iq3u4_decode_p256: invalid mode");
    }
}

template <int NCG>
static void dispatch_decode_p256_hetero(
        const iq3u4_mats & mats, const iq8_act_p256 * act, const iq8_sum * sum_in, int nu, int ncol, cudaStream_t stream) {
    int blocks = 0;
    for (int i = 0; i < mats.n; ++i) blocks += (mats.tiles[i] + 1) / 2;
    iq3u4_decode_p256_hetero_kernel<NCG><<<dim3(blocks), dim3(32, 4), 0, stream>>>(mats, act, sum_in, nu, ncol);
}

template <int NCG>
static void dispatch_decode_p256_swiglu(
        int m0, int m1, const char * w0, const char * w1, const iq8_act_p256 * act, const iq8_sum * sum_in,
        float * dst, int tiles, int nu, int ncol, int64_t dst_stride, cudaStream_t stream) {
    const dim3 dgrid((tiles + 1) / 2), dblock(32, 4);
    switch (m0 * 16 + m1) {
        case 2*16+5: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 2, 5, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 1*16+0: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 1, 0, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 1*16+1: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 1, 1, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 1*16+2: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 1, 2, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 2*16+1: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 2, 1, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 2*16+2: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 2, 2, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 0*16+2: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 0, 2, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 2*16+0: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 2, 0, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 0*16+0: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 0, 0, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        case 8*16+8: iq3u4_decode_p256_swiglu_exact_kernel<NCG, 8, 8, 1, 2><<<dgrid, dblock, 0, stream>>>(w0, w1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
        default:     iq3u4_decode_p256_swiglu_rt_kernel<NCG><<<dgrid, dblock, 0, stream>>>(w0, w1, m0, m1, act, sum_in, dst, tiles, nu, ncol, dst_stride); break;
    }
}

static void dispatch_prefill_single(
        int mode, const char * w0, const iq8_act_p256 * act, const iq8_sum * sum_in, float * dst,
        const float * lora_ax, const float * lora_b, float lora_scale,
        int tiles, int nu, int ncol, int64_t dst_stride, dim3 pgrid, cudaStream_t stream) {
    const bool fold = iq3u4_fold_enabled_host();
    if (fold) {
        switch (mode) {
            case 0:  iq3u4_prefill_single_kernel<0,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 1:  iq3u4_prefill_single_kernel<1,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 2:  iq3u4_prefill_single_kernel<2,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 3:  iq3u4_prefill_single_kernel<3,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 4:  iq3u4_prefill_single_kernel<4,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 5:  iq3u4_prefill_single_kernel<5,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 6:  iq3u4_prefill_single_kernel<6,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 7:  iq3u4_prefill_single_kernel<7,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 8:  iq3u4_prefill_single_kernel<8,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 9:  iq3u4_prefill_single_kernel<9,  true><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 10: iq3u4_prefill_single_kernel<10, false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            default: GGML_ABORT("iq3u4_prefill: invalid mode");
        }
    } else {
        switch (mode) {
            case 0:  iq3u4_prefill_single_kernel<0,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 1:  iq3u4_prefill_single_kernel<1,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 2:  iq3u4_prefill_single_kernel<2,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 3:  iq3u4_prefill_single_kernel<3,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 4:  iq3u4_prefill_single_kernel<4,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 5:  iq3u4_prefill_single_kernel<5,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 6:  iq3u4_prefill_single_kernel<6,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 7:  iq3u4_prefill_single_kernel<7,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 8:  iq3u4_prefill_single_kernel<8,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 9:  iq3u4_prefill_single_kernel<9,  false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            case 10: iq3u4_prefill_single_kernel<10, false><<<pgrid, 256, 0, stream>>>(w0, act, sum_in, dst, lora_ax, lora_b, lora_scale, tiles, nu, ncol, dst_stride); break;
            default: GGML_ABORT("iq3u4_prefill: invalid mode");
        }
    }
}

static void iq3u4_quantize_p256_x(
        cudaStream_t stream,
        const ggml_tensor * x,
        const float * lora_a,
        float * lora_ax,
        iq8_act_p256 * act,
        iq8_sum * sum_out,
        bool need_sum,
        int nu,
        int ncg,
        int ngroups,
        int ncol) {
    if (lora_a) {
        CUDA_CHECK(cudaMemsetAsync(lora_ax, 0, (size_t) ncol * sizeof(float), stream));
    }
    const dim3 qgrid(nu, ngroups), qblock(32, 8);
    if (x->type == GGML_TYPE_F32) {
        if (need_sum) {
            iq3u4_quantize_p256_kernel<float, true ><<<qgrid, qblock, 0, stream>>>(
                (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), lora_a, lora_ax, act, sum_out, nu, ncg, ncol);
        } else {
            iq3u4_quantize_p256_kernel<float, false><<<qgrid, qblock, 0, stream>>>(
                (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), lora_a, lora_ax, act, nullptr, nu, ncg, ncol);
        }
    } else {
        if (need_sum) {
            iq3u4_quantize_p256_kernel<__nv_bfloat16, true ><<<qgrid, qblock, 0, stream>>>(
                (const __nv_bfloat16 *) x->data, (int64_t) (x->nb[1] / sizeof(__nv_bfloat16)), lora_a, lora_ax, act, sum_out, nu, ncg, ncol);
        } else {
            iq3u4_quantize_p256_kernel<__nv_bfloat16, false><<<qgrid, qblock, 0, stream>>>(
                (const __nv_bfloat16 *) x->data, (int64_t) (x->nb[1] / sizeof(__nv_bfloat16)), lora_a, lora_ax, act, nullptr, nu, ncg, ncol);
        }
    }
}

static void iq3u4_launch_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_iq3u4_plan & plan,
        const iq8_act_p256 * act,
        const iq8_sum * sum,
        const float * lora_ax) {
    cudaStream_t stream = ctx.stream();
    const iq3u4_mats & mats = plan.mats;
    if (plan.swiglu) {
        const int64_t n_rows = (int64_t) mats.tiles[0] * 16;
        const int64_t n_elem = n_rows * plan.ncol;
        const dim3 pgrid(plan.nsets, (mats.tiles[0] + 7) / 8);
        ggml_cuda_pool_alloc<float> g_tmp, u_tmp;
        float * g_buf = plan.gate_dst;
        float * u_buf = plan.up_dst;
        if (!g_buf || g_buf == mats.dst[0]) {
            g_tmp.alloc(ctx.pool(), (size_t) n_elem);
            g_buf = g_tmp.get();
        }
        if (!u_buf || u_buf == mats.dst[0] || u_buf == g_buf) {
            u_tmp.alloc(ctx.pool(), (size_t) n_elem);
            u_buf = u_tmp.get();
        }
        dispatch_prefill_single(mats.mode[0], mats.w[0], act, sum, g_buf, nullptr, nullptr, 0.0f, mats.tiles[0], plan.nu, plan.ncol, n_rows, pgrid, stream);
        dispatch_prefill_single(mats.mode[1], mats.w[1], act, sum, u_buf, nullptr, nullptr, 0.0f, mats.tiles[0], plan.nu, plan.ncol, n_rows, pgrid, stream);
        const int64_t blocks = ((n_elem + 3) / 4 + 255) / 256;
        iq3u4_silu_mul_kernel<<<(unsigned) blocks, 256, 0, stream>>>(g_buf, u_buf, mats.dst[0], n_elem);
    } else {
        for (int k = 0; k < mats.n; ++k) {
            const dim3 pgrid(plan.nsets, (mats.tiles[k] + 7) / 8);
            dispatch_prefill_single(mats.mode[k], mats.w[k], act, sum, mats.dst[k],
                                    lora_ax, plan.lora_b, plan.lora_scale,
                                    mats.tiles[k], plan.nu, plan.ncol, mats.dst_stride[k], pgrid, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

static void iq3u4_quantize_x(
        cudaStream_t stream,
        const ggml_tensor * x,
        const float * lora_a,
        float * lora_ax,
        iq8_act * act,
        iq8_sum * sum_out,
        bool need_sum,
        int nu,
        int ncg,
        int ngroups,
        int ncol) {
    if (lora_a) {
        CUDA_CHECK(cudaMemsetAsync(lora_ax, 0, (size_t) ncol * sizeof(float), stream));
    }
    const dim3 qgrid(nu, ngroups), qblock(32, 8);
    if (x->type == GGML_TYPE_F32) {
        if (need_sum) {
            iq3u4_quantize_act_kernel<float, true ><<<qgrid, qblock, 0, stream>>>(
                (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), lora_a, lora_ax, act, sum_out, nu, ncg, ncol);
        } else {
            iq3u4_quantize_act_kernel<float, false><<<qgrid, qblock, 0, stream>>>(
                (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)), lora_a, lora_ax, act, nullptr, nu, ncg, ncol);
        }
    } else {
        if (need_sum) {
            iq3u4_quantize_act_kernel<__nv_bfloat16, true ><<<qgrid, qblock, 0, stream>>>(
                (const __nv_bfloat16 *) x->data, (int64_t) (x->nb[1] / sizeof(__nv_bfloat16)), lora_a, lora_ax, act, sum_out, nu, ncg, ncol);
        } else {
            iq3u4_quantize_act_kernel<__nv_bfloat16, false><<<qgrid, qblock, 0, stream>>>(
                (const __nv_bfloat16 *) x->data, (int64_t) (x->nb[1] / sizeof(__nv_bfloat16)), lora_a, lora_ax, act, nullptr, nu, ncg, ncol);
        }
    }
}

static void iq3u4_add_mat(ggml_cuda_iq3u4_plan & plan, const ggml_tensor * mm, const ggml_tensor * dst) {
    iq3u4_mats & mats = plan.mats;
    const int idx = mats.n++;
    const int mode = ggml_iq3u4_mode(mm->src[0]->type);
    mats.w[idx]          = (const char *) mm->src[0]->data;
    mats.dst[idx]        = (float *) dst->data;
    mats.tiles[idx]      = (int) (mm->src[0]->ne[1] / 16);
    mats.dst_stride[idx] = (int64_t) (dst->nb[1] / sizeof(float));
    mats.mode[idx]       = mode;
    if (ggml_iq3u4_mode_needs_sum(mode)) {
        plan.need_sum = true;
    }
}

static void iq3u4_set_x(ggml_cuda_iq3u4_plan & plan, const ggml_tensor * x) {
    plan.x       = x;
    plan.nu      = (int) (x->ne[0] / 256);
    plan.ncol    = (int) ggml_nrows(x);
    plan.ncg     = (plan.ncol <= 32) ? ((plan.ncol + 7) / 8) : 8;
    plan.nsets   = (plan.ncol <= 32) ? 1 : ((plan.ncol + 63) / 64);
    plan.ngroups = plan.nsets * plan.ncg;
}

static bool iq3u4_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (const char *) a->data < (const char *) b->data + ggml_nbytes(b) &&
           (const char *) b->data < (const char *) a->data + ggml_nbytes(a);
}

static void iq3u4_run_plan(ggml_backend_cuda_context & ctx, const ggml_cuda_iq3u4_plan & plan) {
    if (plan.ncol <= 0 || plan.nu <= 0) {
        return;
    }
    bool lora_has_s8 = false;
    if (plan.lora_a) {
        for (int k = 0; k < plan.mats.n; ++k) {
            if (plan.mats.mode[k] == 10) {
                lora_has_s8 = true;
                break;
            }
        }
    }
    if ((!plan.lora_a || (!plan.swiglu && !lora_has_s8)) && plan.ncol >= ampere_iq3_prefill_min_n()) {
        const int p = ampere_iq3_prefill_planes();
        if (p == 1 && (!plan.swiglu || (plan.mats.mode[0] != 10 && plan.mats.mode[1] != 10))) {
            iq3u4_run_prefill_s4<1>(ctx, plan);
            return;
        }
        if (p == 2 && (!plan.swiglu || (plan.mats.mode[0] != 10 && plan.mats.mode[1] != 10))) {
            iq3u4_run_prefill_s4<2>(ctx, plan);
            return;
        }
    }
    const size_t cnt = ggml_cuda_iq3u4_act_count(plan);
    ggml_cuda_pool_alloc<iq8_sum> sum;
    if (plan.need_sum) {
        sum.alloc(ctx.pool(), cnt);
    }
    ggml_cuda_pool_alloc<float> lora_ax;
    if (plan.lora_a) {
        lora_ax.alloc(ctx.pool(), (size_t) plan.ncol);
    }
    if (plan.ncol > 32 || iq3u4_dec_p256_host()) {
        ggml_cuda_pool_alloc<iq8_act_p256> act(ctx.pool(), cnt);
        iq3u4_quantize_p256_x(ctx.stream(), plan.x, plan.lora_a, lora_ax.get(), act.get(), sum.get(),
                              plan.need_sum, plan.nu, plan.ncg, plan.ngroups, plan.ncol);
        if (plan.ncol > 32) {
            iq3u4_launch_prefill(ctx, plan, act.get(), sum.get(), lora_ax.get());
        } else {
            ggml_cuda_iq3u4_launch_p256(ctx, plan, act.get(), sum.get(), lora_ax.get());
        }
    } else {
        ggml_cuda_pool_alloc<iq8_act> act(ctx.pool(), cnt);
        iq3u4_quantize_x(ctx.stream(), plan.x, plan.lora_a, lora_ax.get(), act.get(), sum.get(),
                         plan.need_sum, plan.nu, plan.ncg, plan.ngroups, plan.ncol);
        ggml_cuda_iq3u4_launch(ctx, plan, act.get(), sum.get(), lora_ax.get());
    }
}

} // namespace

bool ggml_cuda_iq3u4_fold_enabled() {
    return iq3u4_fold_enabled_host();
}

bool ggml_cuda_iq3u4_dec_p256() {
    return iq3u4_dec_p256_host();
}

void ggml_cuda_iq3u4_launch_p256(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_iq3u4_plan & plan,
        const iq8_act_p256 * act,
        const iq8_sum * sum,
        const float * lora_ax) {
    cudaStream_t stream = ctx.stream();
    const iq3u4_mats & mats = plan.mats;
    if (plan.swiglu) {
        switch (plan.ncg) {
            case 1:  dispatch_decode_p256_swiglu<1>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
            case 2:  dispatch_decode_p256_swiglu<2>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
            case 3:  dispatch_decode_p256_swiglu<3>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
            default: dispatch_decode_p256_swiglu<4>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    bool same_mode = true;
    for (int k = 1; k < mats.n; ++k) {
        if (mats.mode[k] != mats.mode[0]) { same_mode = false; break; }
    }
    if (same_mode) {
        switch (plan.ncg) {
            case 1:  dispatch_decode_p256_mats<1>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
            case 2:  dispatch_decode_p256_mats<2>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
            case 3:  dispatch_decode_p256_mats<3>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
            default: dispatch_decode_p256_mats<4>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
        }
    } else if (!plan.lora_a) {
        switch (plan.ncg) {
            case 1:  dispatch_decode_p256_hetero<1>(mats, act, sum, plan.nu, plan.ncol, stream); break;
            case 2:  dispatch_decode_p256_hetero<2>(mats, act, sum, plan.nu, plan.ncol, stream); break;
            case 3:  dispatch_decode_p256_hetero<3>(mats, act, sum, plan.nu, plan.ncol, stream); break;
            default: dispatch_decode_p256_hetero<4>(mats, act, sum, plan.nu, plan.ncol, stream); break;
        }
    } else {
        for (int k = 0; k < mats.n; ++k) {
            iq3u4_mats one{};
            one.w[0] = mats.w[k]; one.dst[0] = mats.dst[k]; one.tiles[0] = mats.tiles[k];
            one.dst_stride[0] = mats.dst_stride[k]; one.mode[0] = mats.mode[k]; one.n = 1;
            switch (plan.ncg) {
                case 1:  dispatch_decode_p256_mats<1>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                case 2:  dispatch_decode_p256_mats<2>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                case 3:  dispatch_decode_p256_mats<3>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                default: dispatch_decode_p256_mats<4>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
            }
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_iq3u4_is_mm(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT &&
           ggml_iq3u4_is_type(t->src[0]->type) &&
           ggml_get_op_params_i32(t, 2) == 0;
}

bool ggml_cuda_iq3u4_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT &&
           ggml_iq3u4_is_type(w->type) &&
           w->ne[0] % 256 == 0 && w->ne[1] % 16 == 0 && w->ne[2] == 1 && w->ne[3] == 1 &&
           (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) &&
           x->ne[2] == 1 && x->ne[3] == 1 && ggml_is_contiguous(x) &&
           op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

size_t ggml_cuda_iq3u4_act_count(const ggml_cuda_iq3u4_plan & plan) {
    return (size_t) plan.nu * (size_t) plan.ngroups;
}

iq3u4_first ggml_cuda_iq3u4_first(const ggml_cuda_iq3u4_plan & plan, int & lines) {
    static const int prefetch_kib = [] {
        const char * env = getenv("GGML_CUDA_U4_PREFETCH");
        return env ? atoi(env) : 2048;
    }();
    iq3u4_first f{};
    lines = 0;
    if (prefetch_kib <= 0 || plan.nu <= 0 || plan.mats.n <= 0) {
        return f;
    }
    const int n_mats = plan.swiglu ? 2 : plan.mats.n;
    const int64_t budget = (int64_t) prefetch_kib * 1024;
    f.n_mats = n_mats;
    f.nu = plan.nu;
    f.lines_per_unit = 8; // 1024 B/unit
    int64_t used = 0;
    int total_tiles = 0;
    int avg_bytes = 0;
    for (int i = 0; i < n_mats; ++i) {
        f.w[i] = plan.mats.w[i];
        f.tiles[i] = plan.mats.tiles[i];
        f.bytes_per_tu[i] = iq_xq_u4_per_tu_rt(plan.mats.mode[i]) * 16;
        total_tiles += f.tiles[i];
        avg_bytes += f.bytes_per_tu[i];
    }
    avg_bytes /= std::max(1, n_mats);
    const int max_tiles = (int) std::min<int64_t>(total_tiles, std::max<int64_t>(1, budget / std::max(1, avg_bytes)));
    // Keep strictly within prefetch budget so smallops never launches bloated extra blocks
    if (total_tiles * (int64_t) avg_bytes > budget) {
        f.units = 1;
        f.total_tiles = max_tiles;
    } else {
        f.total_tiles = total_tiles;
        used = (int64_t) total_tiles * avg_bytes;
        f.units = std::min(plan.nu, (int) std::max<int64_t>(1, budget / std::max<int64_t>(1, used)));
    }
    lines = f.total_tiles * f.units * f.lines_per_unit;
    return f;
}

void ggml_cuda_iq3u4_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_iq3u4_plan & plan,
        const iq8_act * act,
        const iq8_sum * sum,
        const float * lora_ax) {
    cudaStream_t stream = ctx.stream();
    const iq3u4_mats & mats = plan.mats;

    if (plan.swiglu) {
        if (plan.ncol <= 32) {
            if (plan.fused_down) {
                const int down_nu = mats.tiles[0] / 16;
                const size_t dcnt = (size_t) down_nu * (size_t) plan.ncg;
                ggml_cuda_pool_alloc<iq8_act> d_act(ctx.pool(), dcnt);
                ggml_cuda_pool_alloc<iq8_sum> d_sum;
                if (plan.down_need_sum) {
                    d_sum.alloc(ctx.pool(), dcnt);
                    switch (plan.ncg) {
                        case 1:  dispatch_decode_swiglu_nt<1, 1, true, true>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), d_sum.get(), mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        case 2:  dispatch_decode_swiglu_nt<2, 1, true, true>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), d_sum.get(), mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        case 3:  dispatch_decode_swiglu_nt<3, 1, true, true>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), d_sum.get(), mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        default: dispatch_decode_swiglu_nt<4, 1, true, true>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), d_sum.get(), mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                    }
                } else {
                    switch (plan.ncg) {
                        case 1:  dispatch_decode_swiglu_nt<1, 1, true, false>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), nullptr, mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        case 2:  dispatch_decode_swiglu_nt<2, 1, true, false>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), nullptr, mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        case 3:  dispatch_decode_swiglu_nt<3, 1, true, false>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), nullptr, mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                        default: dispatch_decode_swiglu_nt<4, 1, true, false>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, nullptr, d_act.get(), nullptr, mats.tiles[0], plan.nu, plan.ncol, 0, stream); break;
                    }
                }
                const iq3u4_mats & dm = plan.down_mats;
                switch (plan.ncg) {
                    case 1:  dispatch_decode_mats<1, 2>(dm.mode[0], dm, d_act.get(), d_sum.get(), nullptr, nullptr, 0.0f, down_nu, plan.ncol, stream); break;
                    case 2:  dispatch_decode_mats<2, 2>(dm.mode[0], dm, d_act.get(), d_sum.get(), nullptr, nullptr, 0.0f, down_nu, plan.ncol, stream); break;
                    case 3:  dispatch_decode_mats<3, 1>(dm.mode[0], dm, d_act.get(), d_sum.get(), nullptr, nullptr, 0.0f, down_nu, plan.ncol, stream); break;
                    default: dispatch_decode_mats<4, 1>(dm.mode[0], dm, d_act.get(), d_sum.get(), nullptr, nullptr, 0.0f, down_nu, plan.ncol, stream); break;
                }
            } else {
                switch (plan.ncg) {
                    case 1:  dispatch_decode_swiglu_nt<1, 2>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], nullptr, nullptr, mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
                    case 2:  dispatch_decode_swiglu_nt<2, 1>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], nullptr, nullptr, mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
                    case 3:  dispatch_decode_swiglu_nt<3, 1>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], nullptr, nullptr, mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
                    default: dispatch_decode_swiglu_nt<4, 1>(mats.mode[0], mats.mode[1], mats.w[0], mats.w[1], act, sum, mats.dst[0], nullptr, nullptr, mats.tiles[0], plan.nu, plan.ncol, mats.dst_stride[0], stream); break;
                }
            }
        } else {
            GGML_ABORT("iq3u4_launch: prefill must use iq3u4_launch_prefill");
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (plan.ncol <= 32) {
        bool same_mode = true;
        for (int k = 1; k < mats.n; ++k) {
            if (mats.mode[k] != mats.mode[0]) {
                same_mode = false;
                break;
            }
        }
        if (same_mode) {
            switch (plan.ncg) {
                case 1: dispatch_decode_mats<1, 2>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                case 2: dispatch_decode_mats<2, 2>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                case 3: dispatch_decode_mats<3, 1>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                default: dispatch_decode_mats<4, 1>(mats.mode[0], mats, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
            }
        } else if (!plan.lora_a) {
            switch (plan.ncg) {
                case 1:  dispatch_decode_hetero<1>(mats, act, sum, plan.nu, plan.ncol, stream); break;
                case 2:  dispatch_decode_hetero<2>(mats, act, sum, plan.nu, plan.ncol, stream); break;
                case 3:  dispatch_decode_hetero<3>(mats, act, sum, plan.nu, plan.ncol, stream); break;
                default: dispatch_decode_hetero<4>(mats, act, sum, plan.nu, plan.ncol, stream); break;
            }
        } else {
            for (int k = 0; k < mats.n; ++k) {
                iq3u4_mats one{};
                one.w[0] = mats.w[k]; one.dst[0] = mats.dst[k]; one.tiles[0] = mats.tiles[k];
                one.dst_stride[0] = mats.dst_stride[k]; one.mode[0] = mats.mode[k]; one.n = 1;
                switch (plan.ncg) {
                    case 1: dispatch_decode_mats<1, 2>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                    case 2: dispatch_decode_mats<2, 2>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                    case 3: dispatch_decode_mats<3, 1>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                    default: dispatch_decode_mats<4, 1>(one.mode[0], one, act, sum, lora_ax, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol, stream); break;
                }
            }
        }
    } else {
        GGML_ABORT("iq3u4_launch: prefill must use iq3u4_launch_prefill");
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_iq3u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_get_op_params_i32(dst, 2) != 0) {
        return;
    }
    ggml_cuda_iq3u4_plan plan;
    iq3u4_add_mat(plan, dst, dst);
    iq3u4_set_x(plan, dst->src[1]);
    iq3u4_run_plan(ctx, plan);
}

void ggml_cuda_iq3u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y) {
    const int nu    = (int) (w->ne[0] / 256);
    const int tiles = (int) (w->ne[1] / 16);
    const int mode  = ggml_iq3u4_mode(w->type);
    const bool need_sum = ggml_iq3u4_mode_needs_sum(mode);

    iq3u4_mats mats{};
    mats.w[0] = (const char *) w->data;
    mats.dst[0] = y;
    mats.tiles[0] = tiles;
    mats.dst_stride[0] = w->ne[1];
    mats.mode[0] = mode;
    mats.n = 1;

    iq8_act * act = nullptr;
    iq8_sum * sum = nullptr;
    CUDA_CHECK(cudaMalloc(&act, (size_t) nu * sizeof(iq8_act)));
    if (need_sum) {
        CUDA_CHECK(cudaMalloc(&sum, (size_t) nu * sizeof(iq8_sum)));
    }
    const dim3 qgrid(nu, 1), qblock(32, 8);
    if (need_sum) {
        iq3u4_quantize_act_kernel<float, true ><<<qgrid, qblock, 0, stream>>>(x, w->ne[0], nullptr, nullptr, act, sum, nu, 1, 1);
    } else {
        iq3u4_quantize_act_kernel<float, false><<<qgrid, qblock, 0, stream>>>(x, w->ne[0], nullptr, nullptr, act, nullptr, nu, 1, 1);
    }
    dispatch_decode_mats<1, 2>(mode, mats, act, sum, nullptr, nullptr, 0.0f, nu, 1, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(act));
    if (sum) {
        CUDA_CHECK(cudaFree(sum));
    }
}

void ggml_cuda_iq3u4_mul_mat_part(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        const uint32_t units,
        const u4_row * rows,
        const float * coef,
        u4_max * maxima) {
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    GGML_ASSERT(w->type == GGML_TYPE_IQ4X_U4 && ggml_nrows(dst) <= 16);

    const int nu    = (int) (w->ne[0] / 256);
    const int tiles = (int) (w->ne[1] / 16);
    const int ncol  = (int) ggml_nrows(x);
    const int ncg   = (ncol + 7) / 8;

    iq3u4_mats mats{};
    mats.w[0]          = (const char *) w->data;
    mats.dst[0]        = (float *) dst->data;
    mats.tiles[0]      = tiles;
    mats.dst_stride[0] = (int64_t) (dst->nb[1] / sizeof(float));
    mats.mode[0]       = 6;
    mats.n             = 1;
    mats.maxima        = maxima;
    mats.rows          = rows;
    mats.coef          = coef;
    for (int u = 0; u < nu; ++u) {
        if (units >> u & 1) {
            mats.units[mats.n_units++] = (uint8_t) u;
        }
    }

    ggml_cuda_pool_alloc<iq8_act> act(ctx.pool(), (size_t) nu * (size_t) ncg);
    iq3u4_quantize_x(ctx.stream(), x, nullptr, nullptr, act.get(), nullptr, false, nu, ncg, ncg, ncol);

    const dim3 dgrid((tiles + 3) / 4), dblock(32, 4);
    if (ncg == 1) {
        iq3u4_decode_part_iq4x_kernel<1><<<dgrid, dblock, 0, ctx.stream()>>>(mats, act.get(), nu, ncol);
    } else {
        iq3u4_decode_part_iq4x_kernel<2><<<dgrid, dblock, 0, ctx.stream()>>>(mats, act.get(), nu, ncol);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_iq3u4_gather(ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!ggml_cuda_iq3u4_is_mm(mm)) {
            continue;
        }
        const ggml_tensor * x = mm->src[1];
        for (int j = i + 1, n = 1; j < std::min(cgraph->n_nodes, i + 64) && n < IQ3U4_MAX_MATS; ++j) {
            const ggml_tensor * node = cgraph->nodes[j];
            if (node->view_src != nullptr && (node->view_src == x || node->view_src == x->view_src) &&
                    node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
                break;
            }
            if (ggml_cuda_iq3u4_is_mm(node) && node->src[1] == x) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                i++, n++;
            }
        }
    }
}

bool ggml_cuda_iq3u4_make_plan(const ggml_cgraph * cgraph, int i, ggml_cuda_iq3u4_plan & plan) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_iq3u4_is_mm(mm)) {
        return false;
    }

    const ggml_op ops_glu[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int out_glu = i + 2;
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops_glu, &out_glu, 1)) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        if (up != nullptr && ggml_cuda_iq3u4_is_mm(gate) && ggml_cuda_iq3u4_is_mm(up) && gate != up &&
                gate->src[1] == up->src[1] && ggml_are_same_shape(gate, up) &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu)) {
            iq3u4_add_mat(plan, gate, glu);
            iq3u4_add_mat(plan, up,   glu);
            plan.gate_dst = (float *) gate->data;
            plan.up_dst   = (float *) up->data;
            plan.swiglu   = true;
            plan.n_reads  = 2;
            plan.last     = out_glu;
            iq3u4_set_x(plan, mm->src[1]);
            // Zero-DRAM-round-trip SwiGLU -> iq8_act -> ffn_down fusion for decode (ncol <= 32, K=32 path).
            static const bool fused_down_en = [] {
                const char * e = getenv("LLAMA_IQ3_FUSED_DOWN");
                return !e || atoi(e) != 0;
            }();
            if (!iq3u4_dec_p256_host() && fused_down_en && plan.ncol <= 32 && glu->ne[0] % 256 == 0 && !(glu->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    ggml_node_get_use_count(cgraph, out_glu) == 1) {
                int j_down = out_glu + 1;
                while (j_down < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j_down])) {
                    j_down++;
                }
                if (j_down < cgraph->n_nodes) {
                    const ggml_tensor * down = cgraph->nodes[j_down];
                    if (ggml_cuda_iq3u4_is_mm(down) && down->src[1] == glu &&
                            down->src[0]->ne[0] == glu->ne[0] && down->src[0]->ne[0] % 256 == 0 &&
                            down->src[0]->ne[1] % 16 == 0 && down->type == GGML_TYPE_F32 && ggml_is_contiguous(down)) {
                        const int dm = ggml_iq3u4_mode(down->src[0]->type);
                        plan.down_mats.w[0]          = (const char *) down->src[0]->data;
                        plan.down_mats.dst[0]        = (float *) down->data;
                        plan.down_mats.tiles[0]      = (int) (down->src[0]->ne[1] / 16);
                        plan.down_mats.dst_stride[0] = (int64_t) (down->nb[1] / sizeof(float));
                        plan.down_mats.mode[0]       = dm;
                        plan.down_mats.n             = 1;
                        plan.down_need_sum           = ggml_iq3u4_mode_needs_sum(dm);
                        plan.fused_down              = true;
                        plan.last                    = j_down;
                    }
                }
            }
            return true;
        }
    }

    const ggml_op ops_lora[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD };
    const int out_lora = i + 4;
    if (ggml_can_fuse_subgraph(cgraph, i, 5, ops_lora, &out_lora, 1)) {
        const ggml_tensor * ax    = cgraph->nodes[i + 1];
        const ggml_tensor * bax   = cgraph->nodes[i + 2];
        const ggml_tensor * scale = cgraph->nodes[i + 3];
        const ggml_tensor * add   = cgraph->nodes[i + 4];
        const ggml_tensor * a     = ax->src[0];
        const ggml_tensor * b     = bax->src[0];
        if (add->src[0] == mm && add->src[1] == scale && scale->src[0] == bax && bax->src[1] == ax && ax->src[1] == mm->src[1] &&
                ggml_get_op_params_f32(scale, 1) == 0.0f && ggml_are_same_shape(add, mm) && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 &&
                a->type == GGML_TYPE_F32 && a->ne[1] == 1 && ggml_is_contiguous(a) &&
                b->type == GGML_TYPE_F32 && b->ne[0] == 1 && ggml_is_contiguous(b)) {
            plan.lora_a     = (const float *) a->data;
            plan.lora_b     = (const float *) b->data;
            plan.lora_scale = ggml_get_op_params_f32(scale, 0);
            plan.n_reads    = 2;
            plan.last       = out_lora;
            iq3u4_add_mat(plan, mm, add);
            iq3u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    int last = i;
    const ggml_tensor * group[IQ3U4_MAX_MATS];
    for (int j = i; j < cgraph->n_nodes && plan.mats.n < IQ3U4_MAX_MATS; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!ggml_cuda_iq3u4_is_mm(node) || node->src[1] != mm->src[1]) {
            break;
        }
        bool ov = false;
        for (int k = 0; k < plan.mats.n; ++k) {
            if (iq3u4_overlap(group[k], node)) {
                ov = true;
                break;
            }
        }
        if (ov) {
            break;
        }
        group[plan.mats.n] = node;
        iq3u4_add_mat(plan, node, node);
        last = j;
    }
    plan.n_reads = plan.mats.n;
    plan.last    = last;
    iq3u4_set_x(plan, mm->src[1]);
    return true;
}

int ggml_cuda_iq3u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_cuda_iq3u4_plan plan;
    if (!ggml_cuda_iq3u4_make_plan(cgraph, i, plan) || plan.last == i) {
        return 0;
    }
    iq3u4_run_plan(ctx, plan);
    return plan.last - i;
}
