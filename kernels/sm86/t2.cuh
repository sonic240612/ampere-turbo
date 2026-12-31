#pragma once

#include "common-context.cuh"

// Runtime-only GGML_TYPE_T2 (T2G128_F16S) CUDA backend:
//   Exact lossless repack of TQ1_0 (each 256-trit block becomes two 128-trit groups sharing its f16 scale).
//   Storage layout inside one tensor buffer (rows = ne[1], cols = ne[0], ng = cols / 128):
//     [0, rows * ng * 32):            2-bit two's-complement codes (00 -> 0, 01 -> +1, 11 -> -1), 4 per byte, row-major
//     [rows * ng * 32, rows*ng*34):   f16 group scales, row-major [rows][ng]
//   Decode (ncol == 1):     PackedByte4 GEMV (8 rows/CTA, 1 warp/row, unrolled static groups for common K).
//   Small-T (ncol 2..8):    Multi-column GEMV reusing each loaded weight byte across all columns.
//   Prefill (ncol >= 9):    sm_86 INT8 Tensor Core GEMM (128x64 tile, 2-stage cp.async, PRMT decode, m16n8k32).

bool ggml_cuda_t2_supported(const ggml_tensor * op);
void ggml_cuda_t2_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
int  ggml_cuda_t2_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
