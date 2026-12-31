#pragma once

#include "common-context.cuh"
#include "common-launch.cuh"
#include "smallops-fattn.cuh"

#include <cstdint>

struct ampere_sparse_plan {
    bool active       = false;
    int  topk         = 0;
    int  q_group_size = 1;
    int  n_chunks     = 1;
    const int32_t * sel_list  = nullptr;
    const int32_t * sel_count = nullptr;
    ggml_cuda_pool_alloc<float>   scores_head;
    ggml_cuda_pool_alloc<float>   scores_glob;
    ggml_cuda_pool_alloc<int32_t> sel_list_buf;
    ggml_cuda_pool_alloc<int32_t> sel_count_buf;
};

void ggml_cuda_ampere_sparse_prepare_smallops(
    ggml_backend_cuda_context & ctx,
    const so_query * query,
    const ggml_tensor * K,
    const half * mask, int64_t mask_stride,
    int n_rows, int n_batches, float scale,
    ampere_sparse_plan & plan);
