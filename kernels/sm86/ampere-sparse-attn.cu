#include "ampere-sparse-attn.cuh"
#include "common-arch.cuh"
#include "common-launch.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

static constexpr int AS_D          = SO_D;     // 128
static constexpr int AS_GQA        = SO_HEADS; // 16
static constexpr int AS_BLOCK      = SO_NB;    // 64
static constexpr int AS_Q_GROUP    = 64;
static constexpr int AS_MAX_Q_DEC  = 32;
static constexpr int AS_SINK_BLKS  = 4;
static constexpr int AS_TAIL_BLKS  = 32;
static constexpr int AS_MAX_BLOCKS = 8192;     // up to 524,288 ctx tokens
static constexpr int AS_BIT_WORDS  = AS_MAX_BLOCKS / 32;
static constexpr float AS_RAD_ALPHA = 0.25f;

struct ampere_sparse_cfg {
    int  decode_topk  = 0;
    int  prefill_topk = 0;
    int  min_kv       = 24576;
    bool initialized  = false;
};

static ampere_sparse_cfg get_cfg() {
    ampere_sparse_cfg cfg;
    const char * e_dec = getenv("AMPERE_SPARSE_DECODE");
    const char * e_pre = getenv("AMPERE_SPARSE_PREFILL");
    const char * e_min = getenv("AMPERE_SPARSE_MIN_KV");
    cfg.decode_topk  = (e_dec && e_dec[0] != '\0') ? std::max(0, atoi(e_dec)) : 160;
    cfg.prefill_topk = (e_pre && e_pre[0] != '\0') ? std::max(0, atoi(e_pre)) : 0;
    cfg.min_kv       = (e_min && e_min[0] != '\0') ? std::max(2048, atoi(e_min)) : 24576;
    if (cfg.decode_topk > AS_MAX_BLOCKS)  cfg.decode_topk  = AS_MAX_BLOCKS;
    if (cfg.prefill_topk > AS_MAX_BLOCKS) cfg.prefill_topk = AS_MAX_BLOCKS;
    cfg.initialized = true;
    static int last_dec = -1;
    static int last_pre = -1;
    static int last_min = -1;
    if (cfg.decode_topk != last_dec || cfg.prefill_topk != last_pre || cfg.min_kv != last_min) {
        last_dec = cfg.decode_topk;
        last_pre = cfg.prefill_topk;
        last_min = cfg.min_kv;
        if (cfg.decode_topk > 0 || cfg.prefill_topk > 0) {
            fprintf(stderr, "[AMPERE-SPARSE] decode_topk=%d, prefill_topk=%d, min_kv=%d\n",
                    cfg.decode_topk, cfg.prefill_topk, cfg.min_kv);
            fflush(stderr);
        }
    }
    return cfg;
}

struct kv_bounds_entry {
    half * mid = nullptr; // [2, max_blocks, AS_D]
    half * rad = nullptr; // [2, max_blocks, AS_D]
    int max_blocks = 0;
    int last_n_kv  = 0;
    ~kv_bounds_entry() {
        if (mid) cudaFree(mid);
        if (rad) cudaFree(rad);
    }
};

static std::mutex g_bounds_mu;
static std::unordered_map<const void *, kv_bounds_entry *> g_bounds_map;

static kv_bounds_entry * find_bounds_entry(const void * k_base) {
    std::lock_guard<std::mutex> lock(g_bounds_mu);
    auto it = g_bounds_map.find(k_base);
    return it == g_bounds_map.end() ? nullptr : it->second;
}

static kv_bounds_entry * get_or_alloc_bounds_entry(const void * k_base, int need_blocks, int alloc_blocks) {
    std::lock_guard<std::mutex> lock(g_bounds_mu);
    auto it = g_bounds_map.find(k_base);
    if (it != g_bounds_map.end()) {
        kv_bounds_entry * e = it->second;
        if (e->max_blocks >= need_blocks) {
            return e;
        }
        delete e;
        g_bounds_map.erase(it);
    }
    auto * e = new kv_bounds_entry();
    e->max_blocks = std::min(AS_MAX_BLOCKS, std::max(need_blocks, alloc_blocks));
    e->last_n_kv  = 0;
    const size_t nbytes = (size_t) 2 * (size_t) e->max_blocks * AS_D * sizeof(half);
    CUDA_CHECK(cudaMalloc(&e->mid, nbytes));
    CUDA_CHECK(cudaMalloc(&e->rad, nbytes));
    g_bounds_map[k_base] = e;
    return e;
}

// Compute bounding-box midpoint and half-width radius for each 64-token block in Q8_0 K cache.
// K is in smallops layout: row stride SO_ROW (272 B), head stride SO_ROW/2 (136 B).
// Grid: (n_blocks_to_update, 2), Block: 128 threads (1 dim per thread).
__launch_bounds__(AS_D, 2)
static __global__ void ampere_kv_block_bounds_q8_0_kernel(
        const char * __restrict__ K_ptr,
        int64_t k_nb1, int64_t k_nb2,
        half * __restrict__ mid_ptr,
        half * __restrict__ rad_ptr,
        int n_kv, int max_blocks, int b_start) {
    const int b   = b_start + blockIdx.x;
    const int kvh = blockIdx.y;
    const int d   = threadIdx.x; // 0..127
    const int ib  = d >> 5;      // 0..3 (QK8_0 = 32)
    const int iq  = d & 31;

    const int t0 = b * AS_BLOCK;
    const int t1 = min(t0 + AS_BLOCK, n_kv);

    float kmin =  INFINITY;
    float kmax = -INFINITY;
    float ksum =  0.0f;

    const char * base = K_ptr + (int64_t) kvh * k_nb2;
    for (int t = t0; t < t1; ++t) {
        const block_q8_0 * blk = (const block_q8_0 *) (base + (int64_t) t * k_nb1) + ib;
        const float v = __half2float(blk->d) * (float) blk->qs[iq];
        kmin = fminf(kmin, v);
        kmax = fmaxf(kmax, v);
        ksum += v;
    }

    const int64_t out_idx = ((int64_t) kvh * max_blocks + b) * AS_D + d;
    if (t1 > t0) {
        const float mean = ksum / (float) (t1 - t0);
        const float rad  = fmaxf(kmax - mean, mean - kmin);
        mid_ptr[out_idx] = __float2half(mean);
        rad_ptr[out_idx] = __float2half(rad);
    } else {
        mid_ptr[out_idx] = __float2half(0.0f);
        rad_ptr[out_idx] = __float2half(0.0f);
    }
}

// Screen all blocks directly from smallops's rotated so_query buffer!
// Grid: (ceil(n_blocks / 4), n_groups * 2), Block: (32, 4) (1 warp per KV block).
__launch_bounds__(128, 2)
static __global__ void ampere_sparse_screen_so_query_kernel(
        const so_query * __restrict__ Q_ptr,
        const half * __restrict__ mask_ptr,
        int64_t mask_stride,
        const half * __restrict__ mid_ptr,
        const half * __restrict__ rad_ptr,
        float * __restrict__ scores_head, // [n_groups, 2, AS_GQA, n_blocks]
        float * __restrict__ scores_glob, // [n_groups, 2, n_blocks]
        int n_rows, int n_blocks, int max_blocks,
        int q_group_size, float scale) {
    const int warp = threadIdx.y; // 0..3
    const int lane = threadIdx.x; // 0..31
    const int b    = blockIdx.x * 4 + warp;
    if (b >= n_blocks) {
        return;
    }

    const int grp_kvh = blockIdx.y;
    const int kvh     = grp_kvh & 1;
    const int grp     = grp_kvh >> 1;

    const int q0 = grp * q_group_size;
    const int q1 = min(q0 + q_group_size, n_rows);
    if (q0 >= q1) {
        return;
    }

    // Check if block b is visible to the last (tail-aligned) query in this group.
    const int t0 = b * AS_BLOCK;
    const half * m_last = mask_ptr + (int64_t) (q1 - 1) * mask_stride + t0;
    const float2 mf = __half22float2(((const half2 *) m_last)[lane]);
    const bool any_vis = __any_sync(0xffffffff, isfinite(mf.x) || isfinite(mf.y));

    const int64_t glob_off  = (int64_t) grp_kvh * n_blocks + b;
    const int64_t head_base = (int64_t) grp_kvh * AS_GQA * n_blocks + b;

    if (!any_vis) {
        if (lane == 0) {
            scores_glob[glob_off] = -INFINITY;
        }
        if (lane < AS_GQA) {
            scores_head[head_base + (int64_t) lane * n_blocks] = -INFINITY;
        }
        return;
    }

    // Sample up to 3 query tokens in this group (tail, mid, start).
    int qs_idx[3];
    int n_qs = 1;
    qs_idx[0] = q1 - 1;
    if (q1 - q0 >= 4) {
        qs_idx[n_qs++] = (q0 + q1) >> 1;
        qs_idx[n_qs++] = q0;
    } else if (q1 - q0 >= 2) {
        qs_idx[n_qs++] = q0;
    }

    // Load mid and rad (4 half dims per lane = 128 dims total).
    const int64_t b_off = ((int64_t) kvh * max_blocks + b) * AS_D + lane * 4;
    const float2 fm01 = __half22float2(*(const half2 *) (mid_ptr + b_off));
    const float2 fm23 = __half22float2(*(const half2 *) (mid_ptr + b_off + 2));
    const float2 fr01 = __half22float2(*(const half2 *) (rad_ptr + b_off));
    const float2 fr23 = __half22float2(*(const half2 *) (rad_ptr + b_off + 2));

    const int k_grp  = lane >> 2;
    const int l_mod4 = lane & 3;
    const int k_half = k_grp >> 1;
    const int k_odd  = k_grp & 1;

    float g_best = -INFINITY;
    for (int h = 0; h < AS_GQA; ++h) {
        const int thread = (h & 7) * 4 + l_mod4;
        const int word   = 2 * k_odd + (h >> 3);
        float h_best = -INFINITY;
        for (int s = 0; s < n_qs; ++s) {
            const so_query & Qr = Q_ptr[qs_idx[s] * 2 + kvh];
            const uint32_t hi = ((const uint32_t *) &Qr.q[0][k_half][thread])[word];
            const uint32_t lo = ((const uint32_t *) &Qr.q[1][k_half][thread])[word];
            const float qs = Qr.s[h];

            const float q0f = qs * (float) (256 * (int) (int8_t) (hi        & 0xFFu) + (int) (int8_t) (lo        & 0xFFu));
            const float q1f = qs * (float) (256 * (int) (int8_t) ((hi >>  8) & 0xFFu) + (int) (int8_t) ((lo >>  8) & 0xFFu));
            const float q2f = qs * (float) (256 * (int) (int8_t) ((hi >> 16) & 0xFFu) + (int) (int8_t) ((lo >> 16) & 0xFFu));
            const float q3f = qs * (float) (256 * (int) (int8_t) ((hi >> 24) & 0xFFu) + (int) (int8_t) ((lo >> 24) & 0xFFu));

            float dot = q0f * fm01.x + q1f * fm01.y + q2f * fm23.x + q3f * fm23.y;
            float ub  = fabsf(q0f) * fr01.x + fabsf(q1f) * fr01.y + fabsf(q2f) * fr23.x + fabsf(q3f) * fr23.y;
            float sc  = (dot + AS_RAD_ALPHA * ub) * scale;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sc += __shfl_xor_sync(0xffffffff, sc, off);
            }
            h_best = fmaxf(h_best, sc);
        }
        if (lane == 0) {
            scores_head[head_base + (int64_t) h * n_blocks] = h_best;
        }
        g_best = fmaxf(g_best, h_best);
    }

    if (lane == 0) {
        scores_glob[glob_off] = g_best;
    }
}

static __device__ __forceinline__ bool test_bit(const uint32_t * bits, int b) {
    return (bits[b >> 5] >> (b & 31)) & 1u;
}

static __device__ __forceinline__ void set_bit_atomic(uint32_t * bits, int b) {
    atomicOr(&bits[b >> 5], 1u << (b & 31));
}

// DS_SM86 v2.1.1 selection:
// - Forced sinks [0..4) and recent tail 32 valid blocks
// - Half remaining budget by global max score (+-1 neighbor expansion)
// - Half remaining budget by per-head round-robin
// Output: sorted ascending block indices [n_groups, 2, topk] + count [n_groups, 2].
// Grid: (n_groups * 2), Block: 256 threads.
__launch_bounds__(256, 2)
static __global__ void ampere_sparse_select_blocks_kernel(
        const float * __restrict__ scores_head,
        const float * __restrict__ scores_glob,
        int32_t * __restrict__ sel_list,
        int32_t * __restrict__ sel_count,
        int n_blocks, int topk) {
    const int grp_kvh = blockIdx.x;
    const int tid     = threadIdx.x;
    const int n_words = (n_blocks + 31) >> 5;

    const float * g_sc = scores_glob + (int64_t) grp_kvh * n_blocks;
    const float * h_sc = scores_head + (int64_t) grp_kvh * AS_GQA * n_blocks;
    int32_t * out_list = sel_list + (int64_t) grp_kvh * topk;

    __shared__ uint32_t sel_bits[AS_BIT_WORDS];
    __shared__ int hist[256];
    __shared__ float s_minmax[2][8];
    __shared__ int s_valid_end;
    __shared__ int s_out_cnt;
    __shared__ int s_thresh_bin;
    __shared__ float s_lo, s_inv_scale;
    __shared__ int s_picked_glob;

    for (int i = tid; i < n_words; i += 256) {
        sel_bits[i] = 0u;
    }
    if (tid == 0) {
        s_valid_end = 0;
        s_out_cnt   = 0;
    }
    __syncthreads();

    int local_max_b = -1;
    for (int b = tid; b < n_blocks; b += 256) {
        if (isfinite(g_sc[b])) {
            local_max_b = b;
        }
    }
    if (local_max_b >= 0) {
        atomicMax(&s_valid_end, local_max_b + 1);
    }
    __syncthreads();

    const int valid_end = s_valid_end;
    if (valid_end <= topk) {
        for (int b = tid; b < valid_end; b += 256) {
            if (isfinite(g_sc[b])) {
                const int idx = atomicAdd(&s_out_cnt, 1);
                out_list[idx] = b;
            }
        }
        __syncthreads();
        if (tid == 0) {
            sel_count[grp_kvh] = s_out_cnt;
        }
        return;
    }

    const int n_sink     = min(AS_SINK_BLKS, valid_end);
    const int tail_start = max(0, valid_end - AS_TAIL_BLKS);
    for (int b = tid; b < n_sink; b += 256) {
        if (isfinite(g_sc[b])) {
            set_bit_atomic(sel_bits, b);
        }
    }
    for (int b = tail_start + tid; b < valid_end; b += 256) {
        if (isfinite(g_sc[b])) {
            set_bit_atomic(sel_bits, b);
        }
    }
    __syncthreads();

    int forced_cnt = 0;
    for (int w = tid; w < n_words; w += 256) {
        forced_cnt += __popc(sel_bits[w]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        forced_cnt += __shfl_xor_sync(0xffffffff, forced_cnt, o);
    }
    if ((tid & 31) == 0) hist[tid >> 5] = forced_cnt;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += hist[i];
        s_picked_glob = tot;
    }
    __syncthreads();

    const int budget_rem  = max(0, topk - s_picked_glob);
    const int target_glob = budget_rem / 2;

    if (target_glob > 0) {
        float lo = INFINITY, hi = -INFINITY;
        for (int b = tid; b < valid_end; b += 256) {
            if (!test_bit(sel_bits, b) && isfinite(g_sc[b])) {
                lo = fminf(lo, g_sc[b]);
                hi = fmaxf(hi, g_sc[b]);
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            lo = fminf(lo, __shfl_xor_sync(0xffffffff, lo, o));
            hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, o));
        }
        if ((tid & 31) == 0) {
            s_minmax[0][tid >> 5] = lo;
            s_minmax[1][tid >> 5] = hi;
        }
        hist[tid] = 0;
        __syncthreads();
        if (tid == 0) {
            float glo = INFINITY, ghi = -INFINITY;
            for (int w = 0; w < 8; ++w) {
                glo = fminf(glo, s_minmax[0][w]);
                ghi = fmaxf(ghi, s_minmax[1][w]);
            }
            s_lo = glo;
            s_inv_scale = (ghi > glo) ? (255.0f / (ghi - glo)) : 0.0f;
        }
        __syncthreads();

        const float glo = s_lo;
        const float inv = s_inv_scale;
        if (inv > 0.0f) {
            for (int b = tid; b < valid_end; b += 256) {
                if (!test_bit(sel_bits, b) && isfinite(g_sc[b])) {
                    int bin = max(0, min(255, __float2int_rd((g_sc[b] - glo) * inv)));
                    atomicAdd(&hist[bin], 1);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int thr = 0;
                for (int bin = 255; bin >= 0; --bin) {
                    cum += hist[bin];
                    thr = bin;
                    if (cum >= target_glob) break;
                }
                s_thresh_bin = thr;
                s_out_cnt = 0;
            }
            __syncthreads();

            const int thr = s_thresh_bin;
            // Pass A: always take blocks strictly above the threshold bin (never starved by ties).
            for (int b = tid; b < valid_end; b += 256) {
                if (!test_bit(sel_bits, b) && isfinite(g_sc[b])) {
                    int bin = max(0, min(255, __float2int_rd((g_sc[b] - glo) * inv)));
                    if (bin > thr) {
                        const int cur = atomicAdd(&s_out_cnt, 1);
                        if (cur < target_glob) {
                            set_bit_atomic(sel_bits, b);
                            if (cur < target_glob / 3) {
                                if (b > 0 && isfinite(g_sc[b - 1])) set_bit_atomic(sel_bits, b - 1);
                                if (b + 1 < valid_end && isfinite(g_sc[b + 1])) set_bit_atomic(sel_bits, b + 1);
                            }
                        }
                    }
                }
            }
            __syncthreads();
            // Pass B: fill remaining global budget from the threshold bin.
            for (int b = tid; b < valid_end; b += 256) {
                if (!test_bit(sel_bits, b) && isfinite(g_sc[b])) {
                    int bin = max(0, min(255, __float2int_rd((g_sc[b] - glo) * inv)));
                    if (bin == thr) {
                        const int cur = atomicAdd(&s_out_cnt, 1);
                        if (cur < target_glob) {
                            set_bit_atomic(sel_bits, b);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    int cur_cnt = 0;
    for (int w = tid; w < n_words; w += 256) {
        cur_cnt += __popc(sel_bits[w]);
    }
    for (int o = 16; o > 0; o >>= 1) {
        cur_cnt += __shfl_xor_sync(0xffffffff, cur_cnt, o);
    }
    if ((tid & 31) == 0) hist[tid >> 5] = cur_cnt;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int i = 0; i < 8; ++i) tot += hist[i];
        s_picked_glob = tot;
    }
    __syncthreads();

    const int rem_rr     = max(0, topk - s_picked_glob);
    const int k_per_head = (rem_rr + AS_GQA - 1) / AS_GQA;
    if (k_per_head > 0) {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int hp = 0; hp < 2; ++hp) {
            const int h = warp + hp * 8;
            const float * sc = h_sc + (int64_t) h * n_blocks;
            const int picks = min(k_per_head, 64);
            for (int p = 0; p < picks; ++p) {
                float best_v = -INFINITY;
                int   best_b = -1;
                for (int b = lane; b < valid_end; b += 32) {
                    if (!test_bit(sel_bits, b)) {
                        const float v = sc[b];
                        if (v > best_v) {
                            best_v = v;
                            best_b = b;
                        }
                    }
                }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffff, best_v, o);
                    const int   ob = __shfl_xor_sync(0xffffffff, best_b, o);
                    if (ov > best_v) {
                        best_v = ov;
                        best_b = ob;
                    }
                }
                if (lane == 0 && best_b >= 0 && isfinite(best_v)) {
                    set_bit_atomic(sel_bits, best_b);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int out_n = 0;
        for (int w = 0; w < n_words && out_n < topk; ++w) {
            uint32_t mask = sel_bits[w];
            while (mask != 0u && out_n < topk) {
                const int bit = __ffs(mask) - 1;
                out_list[out_n++] = (w << 5) + bit;
                mask &= (mask - 1u);
            }
        }
        sel_count[grp_kvh] = out_n;
    }
}

static void log_reject_once(const char * reason, int n_rows, int n_kv) {
    static std::mutex s_mu;
    static std::unordered_map<std::string, bool> s_seen;
    std::lock_guard<std::mutex> lock(s_mu);
    if (s_seen.count(reason)) {
        return;
    }
    s_seen[reason] = true;
    fprintf(stderr, "[AMPERE-SPARSE] REJECT (n_rows=%d n_kv=%d): reason=%s\n", n_rows, n_kv, reason);
    fflush(stderr);
}

} // namespace

void ggml_cuda_ampere_sparse_prepare_smallops(
        ggml_backend_cuda_context & ctx,
        const so_query * query,
        const ggml_tensor * K,
        const half * mask, int64_t mask_stride,
        int n_rows, int n_batches, float scale,
        ampere_sparse_plan & plan) {
    plan.active = false;
    const auto cfg = get_cfg();
    if (cfg.decode_topk <= 0 && cfg.prefill_topk <= 0) {
        return;
    }

    const int n_kv        = n_batches * AS_BLOCK;
    const int full_kv_ne1 = K->view_src ? (int) K->view_src->ne[1] : n_kv;
    if (full_kv_ne1 < cfg.min_kv || n_batches <= 0 || n_batches > AS_MAX_BLOCKS) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(stream, &cap);
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    const void * k_base      = K->view_src ? K->view_src->data : K->data;
    const int alloc_blocks   = std::min(AS_MAX_BLOCKS, (std::max(full_kv_ne1, n_kv) + AS_BLOCK - 1) / AS_BLOCK);
    kv_bounds_entry * entry  = nullptr;
    int b_start = 0;

    if (capturing) {
        entry = find_bounds_entry(k_base);
        if (!entry || entry->max_blocks < n_batches) {
            if (n_kv >= cfg.min_kv) {
                log_reject_once("capturing_no_entry", n_rows, n_kv);
            }
            return;
        }
        b_start = std::max(0, n_batches - 16);
    } else {
        entry = get_or_alloc_bounds_entry(k_base, n_batches, alloc_blocks);
        if (entry->last_n_kv == 0 || n_kv < entry->last_n_kv || n_kv > entry->last_n_kv + 2048) {
            b_start = 0;
            static bool s_logged_init = false;
            if (!s_logged_init) {
                s_logged_init = true;
                fprintf(stderr, "[AMPERE-SPARSE] BOUNDS INIT (smallops): n_rows=%d n_kv=%d full_kv=%d alloc_blocks=%d\n",
                        n_rows, n_kv, full_kv_ne1, entry->max_blocks);
                fflush(stderr);
            }
        } else {
            b_start = std::max(0, entry->last_n_kv / AS_BLOCK - 1);
        }
        entry->last_n_kv = n_kv;
    }

    const int n_upd = n_batches - b_start;
    if (n_upd > 0) {
        ampere_kv_block_bounds_q8_0_kernel<<<dim3(n_upd, 2), AS_D, 0, stream>>>(
                (const char *) K->data, (int64_t) K->nb[1], (int64_t) K->nb[2],
                entry->mid, entry->rad, n_kv, entry->max_blocks, b_start);
    }

    const bool is_decode = (n_rows <= AS_MAX_Q_DEC);
    const int  topk      = is_decode ? cfg.decode_topk : cfg.prefill_topk;
    if (topk <= 0 || n_kv < cfg.min_kv || n_batches <= topk) {
        return;
    }

    const int q_grp_sz = is_decode ? n_rows : AS_Q_GROUP;
    const int n_groups = (n_rows + q_grp_sz - 1) / q_grp_sz;
    const int n_gkvh   = n_groups * 2;

    plan.scores_head.alloc(ctx.pool(), (size_t) n_gkvh * AS_GQA * n_batches);
    plan.scores_glob.alloc(ctx.pool(), (size_t) n_gkvh * n_batches);
    plan.sel_list_buf.alloc(ctx.pool(), (size_t) n_gkvh * topk);
    plan.sel_count_buf.alloc(ctx.pool(), (size_t) n_gkvh);

    ampere_sparse_screen_so_query_kernel<<<dim3((n_batches + 3) / 4, n_gkvh), dim3(32, 4), 0, stream>>>(
            query, mask, mask_stride, entry->mid, entry->rad,
            plan.scores_head.get(), plan.scores_glob.get(),
            n_rows, n_batches, entry->max_blocks, q_grp_sz, scale);

    ampere_sparse_select_blocks_kernel<<<n_gkvh, 256, 0, stream>>>(
            plan.scores_head.get(), plan.scores_glob.get(),
            plan.sel_list_buf.get(), plan.sel_count_buf.get(),
            n_batches, topk);

    CUDA_CHECK(cudaGetLastError());

    plan.active       = true;
    plan.topk         = topk;
    plan.q_group_size = q_grp_sz;
    plan.n_chunks     = so_attn_chunks(n_rows, topk);
    plan.sel_list     = plan.sel_list_buf.get();
    plan.sel_count    = plan.sel_count_buf.get();

    {
        static bool s_logged_dec = false;
        static bool s_logged_pre = false;
        if (is_decode && !s_logged_dec) {
            s_logged_dec = true;
            fprintf(stderr, "[AMPERE-SPARSE] FIRST DISPATCH (decode): n_rows=%d n_kv=%d last_n_kv=%d n_batches=%d topk=%d n_chunks=%d capturing=%d\n",
                    n_rows, n_kv, entry->last_n_kv, n_batches, topk, plan.n_chunks, (int) capturing);
            fflush(stderr);
        } else if (!is_decode && !s_logged_pre) {
            s_logged_pre = true;
            fprintf(stderr, "[AMPERE-SPARSE] FIRST DISPATCH (prefill): n_rows=%d n_kv=%d last_n_kv=%d n_batches=%d topk=%d n_chunks=%d capturing=%d\n",
                    n_rows, n_kv, entry->last_n_kv, n_batches, topk, plan.n_chunks, (int) capturing);
            fflush(stderr);
        }
    }
}
