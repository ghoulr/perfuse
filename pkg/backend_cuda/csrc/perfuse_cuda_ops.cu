#include "perfuse_cuda_ops.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }
void clear_error() { g_last_error.clear(); }

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublasLt status " + std::to_string(static_cast<int>(st)));
    }
}

struct DeviceBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    void ensure(size_t need_bytes) {
        if (need_bytes <= bytes) return;
        reset();
        if (need_bytes > 0) {
            check_cuda(cudaMalloc(&ptr, need_bytes), "cudaMalloc");
            bytes = need_bytes;
        }
    }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

// ============================================================================
// Custom Fused CUDA Kernels (BF16 Tensor / FP32 Reductions)
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__global__ void embedding_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    int hidden_size
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;
    uint32_t tid = token_ids[t];
    const __nv_bfloat16* src = embed_table + static_cast<size_t>(tid) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * hidden_size;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[d]) * scale);
        out_row[d] = __hmul(normed, weight[d]);
    }
}

__global__ void gather_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const uint32_t* __restrict__ sample_indices,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_samples,
    int hidden_size,
    float eps
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    int row = static_cast<int>(sample_indices[s]);

    const __nv_bfloat16* x_row = hidden + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(s) * hidden_size;

    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        float v = __bfloat162float(x_row[d]);
        sum_sq += v * v;
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
        __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[d]) * scale);
        out_row[d] = __hmul(normed, weight[d]);
    }
}

// Fuses QK per-head RMSNorm + half-split RoPE + Paged KV-Cache scatter (K and V) in 1 kernel launch!
// Grid: (total_tokens, num_heads + num_kv_heads), Block: 32 threads (1 warp per head).
__global__ void fused_qk_norm_rope_cache_kernel(
    __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ k_buf,
    const __nv_bfloat16* __restrict__ v_buf,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_cache,
    const __nv_bfloat16* __restrict__ sin_cache,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    int half = head_dim >> 1;
    uint32_t pos = positions[t];

    const __nv_bfloat16* cos_row = cos_cache + static_cast<size_t>(pos) * half;
    const __nv_bfloat16* sin_row = sin_cache + static_cast<size_t>(pos) * half;

    if (h < num_heads) {
        __nv_bfloat16* q_head = q_buf + (static_cast<size_t>(t) * num_heads + h) * head_dim;
        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = __bfloat162float(q_head[j]);
            float b = __bfloat162float(q_head[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(__bfloat162float(q_head[j]) * inv_rms), q_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(__bfloat162float(q_head[j + half]) * inv_rms), q_norm_w[j + half]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            q_head[j] = __float2bfloat16(af * cf - bf * sf);
            q_head[j + half] = __float2bfloat16(bf * cf + af * sf);
        }
    } else {
        int kv_h = h - num_heads;
        const __nv_bfloat16* k_head = k_buf + (static_cast<size_t>(t) * num_kv_heads + kv_h) * head_dim;
        const __nv_bfloat16* v_head = v_buf + (static_cast<size_t>(t) * num_kv_heads + kv_h) * head_dim;

        int slot = slot_mapping[t];
        int phys_blk = slot / block_size;
        int blk_off = slot % block_size;
        // Physical KV cache layout: [num_blocks, num_kv_heads, block_size, head_dim]
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * head_dim;
        __nv_bfloat16* k_dst = k_cache + kv_base;
        __nv_bfloat16* v_dst = v_cache + kv_base;

        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = __bfloat162float(k_head[j]);
            float b = __bfloat162float(k_head[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(__bfloat162float(k_head[j]) * inv_rms), k_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(__bfloat162float(k_head[j + half]) * inv_rms), k_norm_w[j + half]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            k_dst[j] = __float2bfloat16(af * cf - bf * sf);
            k_dst[j + half] = __float2bfloat16(bf * cf + af * sf);

            v_dst[j] = v_head[j];
            v_dst[j + half] = v_head[j + half];
        }
    }
}

// Unified Online-Softmax PagedAttention for Decode + Prefill + Chunked Prefill + GQA.
// Grid: (total_tokens, num_heads), Block: 128 threads. Supports head_dim <= 512.
__global__ void paged_attention_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    __nv_bfloat16* __restrict__ attn_out,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    // Locate owning sequence `s` for token `t`.
    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) {
        ++s;
    }
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    // Exact causal attendance length for both prefill/chunked-prefill and decode.
    int attend_len = ctx_len - (q_end - 1 - t);

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    float scale = rsqrtf(static_cast<float>(head_dim));

    const __nv_bfloat16* q_ptr = q_buf + (static_cast<size_t>(t) * num_heads + head) * head_dim;

    // Keep query and output accumulator in registers (up to 4 elements/thread -> head_dim <= 512).
    float q_reg[4];
    float acc[4];
    int elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[elems] = __bfloat162float(q_ptr[d]) * scale;
        acc[elems] = 0.0f;
        ++elems;
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    __shared__ float warp_sums[8];
    __shared__ float shared_score;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) {
        int phys_blk = seq_blocks[kv_pos / block_size];
        int blk_off = kv_pos % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * head_dim;
        const __nv_bfloat16* k_ptr = k_cache + kv_base;
        const __nv_bfloat16* v_ptr = v_cache + kv_base;

        float dot = 0.0f;
        int idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += q_reg[idx++] * __bfloat162float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) warp_sums[wid] = dot;
        __syncthreads();

        if (wid == 0) {
            float s_tot = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            s_tot = warp_reduce_sum(s_tot);
            if (lane == 0) shared_score = s_tot;
        }
        __syncthreads();

        float score = shared_score;
        float m_new = fmaxf(m_max, score);
        float alpha = expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[idx] = acc[idx] * alpha + p * __bfloat162float(v_ptr[d]);
            ++idx;
        }
    }

    __nv_bfloat16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * head_dim;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int idx = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_ptr[d] = __float2bfloat16(acc[idx++] * inv_l);
    }
}

__global__ void fused_silu_mul_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = __bfloat162float(gate[i]);
    float silu = g / (1.0f + expf(-g));
    float u = __bfloat162float(up[i]);
    gate[i] = __float2bfloat16(silu * u);
}

// GPU-side batched argmax: 1 block of 256 threads per sample row, copies only 4 bytes/sample D2H.
__global__ void argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int num_samples,
    int vocab_size
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    const __nv_bfloat16* row = logits + static_cast<size_t>(s) * vocab_size;

    float best_val = -INFINITY;
    uint32_t best_idx = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = __bfloat162float(row[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = static_cast<uint32_t>(i);
        }
    }

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    s_vals[threadIdx.x] = best_val;
    s_idxs[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_vals[threadIdx.x + stride];
            uint32_t oi = s_idxs[threadIdx.x + stride];
            if (ov > s_vals[threadIdx.x] || (ov == s_vals[threadIdx.x] && oi < s_idxs[threadIdx.x])) {
                s_vals[threadIdx.x] = ov;
                s_idxs[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_ids[s] = s_idxs[0];
    }
}

// ============================================================================
// cuBLASLt BF16 GEMM Helper: Y[M, N] = X[M, K] @ W[N, K]^T (+ Y if accumulate)
// ============================================================================

void bf16_gemm(
    cudaStream_t stream,
    cublasLtHandle_t lt_handle,
    void* workspace,
    size_t workspace_size,
    int M,
    int N,
    int K,
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    bool accumulate
) {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    auto cleanup = [&]() {
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    };

    try {
        check_cublas(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate");
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        check_cublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "SetTransA");
        check_cublas(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "SetTransB");

        // Column-major view: A = W_col [K, N], B = X_col [K, M], C = D = Y_col [N, M]
        check_cublas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K), "LayoutA");
        check_cublas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K), "LayoutB");
        check_cublas(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N, M, N), "LayoutC");

        check_cublas(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)
        ), "PrefWorkspace");

        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(
            lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &heur, &returned
        ), "GetHeuristic");
        if (returned == 0) {
            throw std::runtime_error("cublasLt found no heuristic algorithm for BF16 GEMM");
        }

        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        check_cublas(cublasLtMatmul(
            lt_handle,
            op_desc,
            &alpha,
            W, a_desc,
            X, b_desc,
            &beta,
            Y, c_desc,
            Y, c_desc,
            &heur.algo,
            workspace,
            workspace_size,
            stream
        ), "cublasLtMatmul");
    } catch (...) {
        cleanup();
        throw;
    }
    cleanup();
}

struct CudaLayerWeights {
    DeviceBuf input_layernorm;
    DeviceBuf q_proj;
    DeviceBuf k_proj;
    DeviceBuf v_proj;
    DeviceBuf o_proj;
    DeviceBuf q_norm;
    DeviceBuf k_norm;
    DeviceBuf post_attention_layernorm;
    DeviceBuf gate_proj;
    DeviceBuf up_proj;
    DeviceBuf down_proj;
};

struct LoadedWeight {
    DeviceBuf buf;
    std::vector<int64_t> shape;
};

struct Qwen3CudaState {
    PerfuseCudaModelConfig cfg;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    DeviceBuf cublas_workspace;
    static constexpr size_t WORKSPACE_BYTES = 32ULL * 1024ULL * 1024ULL;

    std::unordered_map<std::string, LoadedWeight> raw_weights;

    DeviceBuf embed_tokens;
    DeviceBuf final_norm;
    DeviceBuf lm_head_owned;
    const __nv_bfloat16* lm_head_ptr = nullptr;
    std::vector<CudaLayerWeights> layers;

    // Precomputed RoPE cos/sin: [max_seq_len, head_dim / 2] (BF16)
    DeviceBuf cos_cache;
    DeviceBuf sin_cache;

    // Paged physical KV pool per layer: [num_blocks, num_kv_heads, block_size, head_dim] (BF16)
    uint32_t num_kv_blocks = 0;
    uint32_t block_size = 0;
    int64_t total_kv_slots = 0;
    std::vector<DeviceBuf> k_cache;
    std::vector<DeviceBuf> v_cache;

    // Persistent activation & metadata scratchpads (zero cudaMalloc in steady state).
    DeviceBuf hidden_buf;
    DeviceBuf normed_buf;
    DeviceBuf q_buf;
    DeviceBuf k_buf;
    DeviceBuf v_buf;
    DeviceBuf attn_out_buf;
    DeviceBuf gate_buf;
    DeviceBuf up_buf;
    DeviceBuf sample_hidden_buf;
    DeviceBuf logits_buf;
    DeviceBuf out_tokens_dev;

    DeviceBuf d_token_ids;
    DeviceBuf d_positions;
    DeviceBuf d_slot_mapping;
    DeviceBuf d_query_starts;
    DeviceBuf d_context_lens;
    DeviceBuf d_block_tables;
    DeviceBuf d_sample_indices;

    std::unordered_map<uint64_t, std::mt19937_64> seq_rngs;
    bool finalized = false;

    ~Qwen3CudaState() {
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (stream) cudaStreamDestroy(stream);
    }

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> expected_shape) {
        auto it = raw_weights.find(key);
        if (it == raw_weights.end()) {
            throw std::runtime_error("missing required weight: " + key);
        }
        std::vector<int64_t> want(expected_shape);
        if (it->second.shape != want) {
            throw std::runtime_error("unexpected shape for weight: " + key);
        }
        DeviceBuf buf = std::move(it->second.buf);
        raw_weights.erase(it);
        return buf;
    }

    void finalize(uint32_t n_blocks, uint32_t blk_size) {
        if (n_blocks == 0 || blk_size == 0) {
            throw std::runtime_error("num_kv_blocks and block_size must be > 0");
        }
        if (cfg.head_dim == 0 || cfg.head_dim > 512 || (cfg.head_dim & 1U) != 0) {
            throw std::runtime_error("unsupported head_dim for CUDA backend: " + std::to_string(cfg.head_dim));
        }
        uint64_t total_slots_u64 = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(blk_size);
        if (total_slots_u64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("num_kv_blocks * block_size exceeds INT32_MAX");
        }
        num_kv_blocks = n_blocks;
        block_size = blk_size;
        total_kv_slots = static_cast<int64_t>(total_slots_u64);

        const int64_t V = cfg.vocab_size;
        const int64_t H = cfg.hidden_size;
        const int64_t I = cfg.intermediate_size;
        const int64_t Q_DIM = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
        const int64_t KV_DIM = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const int64_t D = cfg.head_dim;

        embed_tokens = take_weight("model.embed_tokens.weight", {V, H});
        final_norm = take_weight("model.norm.weight", {H});

        auto lm_it = raw_weights.find("lm_head.weight");
        if (lm_it != raw_weights.end()) {
            lm_head_owned = take_weight("lm_head.weight", {V, H});
            lm_head_ptr = lm_head_owned.as<__nv_bfloat16>();
        } else if (cfg.tie_word_embeddings) {
            lm_head_ptr = embed_tokens.as<__nv_bfloat16>();
        } else {
            throw std::runtime_error("missing lm_head.weight and tie_word_embeddings is false");
        }

        layers.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            CudaLayerWeights& lw = layers[i];
            lw.input_layernorm = take_weight(p + "input_layernorm.weight", {H});
            lw.q_proj = take_weight(p + "self_attn.q_proj.weight", {Q_DIM, H});
            lw.k_proj = take_weight(p + "self_attn.k_proj.weight", {KV_DIM, H});
            lw.v_proj = take_weight(p + "self_attn.v_proj.weight", {KV_DIM, H});
            lw.o_proj = take_weight(p + "self_attn.o_proj.weight", {H, Q_DIM});
            lw.q_norm = take_weight(p + "self_attn.q_norm.weight", {D});
            lw.k_norm = take_weight(p + "self_attn.k_norm.weight", {D});
            lw.post_attention_layernorm = take_weight(p + "post_attention_layernorm.weight", {H});
            lw.gate_proj = take_weight(p + "mlp.gate_proj.weight", {I, H});
            lw.up_proj = take_weight(p + "mlp.up_proj.weight", {I, H});
            lw.down_proj = take_weight(p + "mlp.down_proj.weight", {H, I});
        }
        raw_weights.clear();

        // Precompute RoPE cos/sin in FP64/FP32 and upload as BF16 to match HF/Torch rounding.
        size_t half = cfg.head_dim / 2;
        size_t rope_elems = static_cast<size_t>(cfg.max_seq_len) * half;
        std::vector<double> inv_freq(half);
        for (size_t j = 0; j < half; ++j) {
            inv_freq[j] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * j) / static_cast<double>(cfg.head_dim));
        }
        std::vector<__nv_bfloat16> host_cos(rope_elems);
        std::vector<__nv_bfloat16> host_sin(rope_elems);
        for (uint32_t pos = 0; pos < cfg.max_seq_len; ++pos) {
            for (size_t j = 0; j < half; ++j) {
                float angle = static_cast<float>(static_cast<double>(pos) * inv_freq[j]);
                host_cos[static_cast<size_t>(pos) * half + j] = __float2bfloat16(std::cos(angle));
                host_sin[static_cast<size_t>(pos) * half + j] = __float2bfloat16(std::sin(angle));
            }
        }
        cos_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        sin_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        check_cuda(cudaMemcpy(cos_cache.ptr, host_cos.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload cos");
        check_cuda(cudaMemcpy(sin_cache.ptr, host_sin.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload sin");

        // Allocate paged physical KV pools per layer: [num_blocks, num_kv_heads, block_size, head_dim].
        size_t layer_kv_bytes = static_cast<size_t>(num_kv_blocks)
            * static_cast<size_t>(cfg.num_key_value_heads)
            * static_cast<size_t>(block_size)
            * static_cast<size_t>(cfg.head_dim)
            * sizeof(__nv_bfloat16);
        k_cache.resize(cfg.num_hidden_layers);
        v_cache.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            k_cache[i].ensure(layer_kv_bytes);
            v_cache[i].ensure(layer_kv_bytes);
        }

        cublas_workspace.ensure(WORKSPACE_BYTES);
        finalized = true;
    }

    uint32_t sample_non_greedy_host(const __nv_bfloat16* host_logits, uint64_t seq_id, const PerfuseCudaSamplingParams& sp) {
        size_t V = cfg.vocab_size;
        std::vector<float> logits(V);
        float max_logit = -INFINITY;
        for (size_t i = 0; i < V; ++i) {
            float v = __bfloat162float(host_logits[i]);
            logits[i] = v;
            if (v > max_logit) max_logit = v;
        }

        std::vector<uint32_t> idxs;
        if (sp.top_k > 0 && sp.top_k < V) {
            // Match LibTorch top-k tie semantics: keep all candidates >= k-th largest logit.
            std::vector<float> copy_logits = logits;
            size_t kth = sp.top_k - 1;
            std::nth_element(copy_logits.begin(), copy_logits.begin() + kth, copy_logits.end(), std::greater<float>());
            float threshold = copy_logits[kth];
            idxs.reserve(sp.top_k + 8);
            for (size_t i = 0; i < V; ++i) {
                if (logits[i] >= threshold) {
                    idxs.push_back(static_cast<uint32_t>(i));
                }
            }
        } else {
            idxs.resize(V);
            std::iota(idxs.begin(), idxs.end(), 0u);
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            std::sort(idxs.begin(), idxs.end(),
                [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        }

        // Subtract max_logit before dividing by temperature in FP64 so tiny temperatures never produce inf-inf NaN.
        double temp = static_cast<double>(sp.temperature);
        double sum = 0.0;
        std::vector<double> w(idxs.size());
        for (size_t i = 0; i < idxs.size(); ++i) {
            double diff = static_cast<double>(logits[idxs[i]] - max_logit) / temp;
            double e = std::exp(diff);
            w[i] = e;
            sum += e;
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = idxs.size();
            for (size_t i = 0; i < idxs.size(); ++i) {
                double p = w[i] / sum;
                if (i > 0 && cum >= static_cast<double>(sp.top_p)) {
                    cut = i;
                    break;
                }
                cum += p;
            }
            idxs.resize(cut);
            w.resize(cut);
        }

        std::mt19937_64* gen = nullptr;
        std::mt19937_64 local_gen;
        if (sp.seed != 0) {
            auto it = seq_rngs.find(seq_id);
            if (it == seq_rngs.end()) {
                it = seq_rngs.emplace(seq_id, std::mt19937_64(sp.seed)).first;
            }
            gen = &it->second;
        } else {
            std::random_device rd;
            local_gen.seed(rd());
            gen = &local_gen;
        }

        std::discrete_distribution<size_t> dist(w.begin(), w.end());
        return idxs[dist(*gen)];
    }

    void execute_step(
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
        const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
        const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
        uint32_t* out_tokens_ptr, size_t out_tokens_len
    ) {
        if (!finalized) throw std::runtime_error("model is not finalized");
        if (token_ids_len == 0) throw std::runtime_error("token_ids_len must be > 0");
        if (positions_len != token_ids_len || slot_mapping_len != token_ids_len) {
            throw std::runtime_error("positions/slot_mapping length mismatch");
        }
        if (query_starts_len < 2 || context_lens_len != query_starts_len - 1) {
            throw std::runtime_error("invalid query_starts or context_lens");
        }
        const size_t num_seqs = context_lens_len;
        if (query_starts_ptr[0] != 0 || query_starts_ptr[num_seqs] != token_ids_len) {
            throw std::runtime_error("query_starts must begin at 0 and end at token_ids_len");
        }
        if (block_tables_len != num_seqs * static_cast<size_t>(max_blocks_per_seq)) {
            throw std::runtime_error("block_tables length mismatch");
        }
        if (sample_seq_ids_len != sample_token_indices_len ||
            sampling_len != sample_token_indices_len ||
            out_tokens_len != sample_token_indices_len) {
            throw std::runtime_error("sampling arrays length mismatch");
        }

        // Fast host-side validation prevents any CUDA device-side out-of-bounds memory fault.
        for (size_t i = 0; i < token_ids_len; ++i) {
            if (token_ids_ptr[i] >= cfg.vocab_size) {
                throw std::runtime_error("token id out of range: " + std::to_string(token_ids_ptr[i]));
            }
            if (positions_ptr[i] >= cfg.max_seq_len) {
                throw std::runtime_error("position out of range: " + std::to_string(positions_ptr[i]));
            }
            if (slot_mapping_ptr[i] < 0 || static_cast<int64_t>(slot_mapping_ptr[i]) >= total_kv_slots) {
                throw std::runtime_error("kv slot out of range: " + std::to_string(slot_mapping_ptr[i]));
            }
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            if (qe <= qs || qe > token_ids_len) {
                throw std::runtime_error("invalid query_starts range");
            }
            uint32_t ctx_len = context_lens_ptr[s];
            if (ctx_len < q_len || ctx_len > cfg.max_seq_len) {
                throw std::runtime_error("invalid context_len");
            }
            uint32_t needed_blocks = (ctx_len + block_size - 1) / block_size;
            if (needed_blocks > max_blocks_per_seq) {
                throw std::runtime_error("block table too small for context_len");
            }
            const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
            for (uint32_t b = 0; b < needed_blocks; ++b) {
                if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= num_kv_blocks) {
                    throw std::runtime_error("invalid physical block id");
                }
            }
        }
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sample_token_indices_ptr[i] >= token_ids_len) {
                throw std::runtime_error("sample_token_index out of range");
            }
        }

        const int T = static_cast<int>(token_ids_len);
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int NH = static_cast<int>(cfg.num_attention_heads);
        const int NKV = static_cast<int>(cfg.num_key_value_heads);
        const int D = static_cast<int>(cfg.head_dim);
        const int Q_DIM = NH * D;
        const int KV_DIM = NKV * D;

        // Ensure persistent scratchpads (allocates only on high-water mark growth).
        hidden_buf.ensure(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16));
        normed_buf.ensure(static_cast<size_t>(T) * H * sizeof(__nv_bfloat16));
        q_buf.ensure(static_cast<size_t>(T) * Q_DIM * sizeof(__nv_bfloat16));
        k_buf.ensure(static_cast<size_t>(T) * KV_DIM * sizeof(__nv_bfloat16));
        v_buf.ensure(static_cast<size_t>(T) * KV_DIM * sizeof(__nv_bfloat16));
        attn_out_buf.ensure(static_cast<size_t>(T) * Q_DIM * sizeof(__nv_bfloat16));
        gate_buf.ensure(static_cast<size_t>(T) * I * sizeof(__nv_bfloat16));
        up_buf.ensure(static_cast<size_t>(T) * I * sizeof(__nv_bfloat16));

        d_token_ids.ensure(token_ids_len * sizeof(uint32_t));
        d_positions.ensure(positions_len * sizeof(uint32_t));
        d_slot_mapping.ensure(slot_mapping_len * sizeof(int32_t));
        d_query_starts.ensure(query_starts_len * sizeof(uint32_t));
        d_context_lens.ensure(context_lens_len * sizeof(uint32_t));
        d_block_tables.ensure(std::max<size_t>(block_tables_len, 1) * sizeof(int32_t));

        check_cuda(cudaMemcpyAsync(d_token_ids.ptr, token_ids_ptr, token_ids_len * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d token_ids");
        check_cuda(cudaMemcpyAsync(d_positions.ptr, positions_ptr, positions_len * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d positions");
        check_cuda(cudaMemcpyAsync(d_slot_mapping.ptr, slot_mapping_ptr, slot_mapping_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d slots");
        check_cuda(cudaMemcpyAsync(d_query_starts.ptr, query_starts_ptr, query_starts_len * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d qstarts");
        check_cuda(cudaMemcpyAsync(d_context_lens.ptr, context_lens_ptr, context_lens_len * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d ctxlens");
        if (block_tables_len > 0) {
            check_cuda(cudaMemcpyAsync(d_block_tables.ptr, block_tables_ptr, block_tables_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d blktbl");
        }

        // 1. Embedding lookup
        embedding_lookup_kernel<<<T, 256, 0, stream>>>(
            embed_tokens.as<__nv_bfloat16>(),
            d_token_ids.as<uint32_t>(),
            hidden_buf.as<__nv_bfloat16>(),
            T, H
        );
        check_cuda(cudaGetLastError(), "embedding_lookup_kernel");

        // 2. Transformer layers
        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const CudaLayerWeights& lw = layers[l];

            rmsnorm_kernel<<<T, 256, 0, stream>>>(
                hidden_buf.as<__nv_bfloat16>(),
                lw.input_layernorm.as<__nv_bfloat16>(),
                normed_buf.as<__nv_bfloat16>(),
                T, H, cfg.rms_norm_eps
            );
            check_cuda(cudaGetLastError(), "rmsnorm_kernel(input)");

            // Q, K, V projections via BF16 Tensor Core cuBLASLt
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, Q_DIM, H,
                normed_buf.as<__nv_bfloat16>(), lw.q_proj.as<__nv_bfloat16>(), q_buf.as<__nv_bfloat16>(), false);
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, KV_DIM, H,
                normed_buf.as<__nv_bfloat16>(), lw.k_proj.as<__nv_bfloat16>(), k_buf.as<__nv_bfloat16>(), false);
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, KV_DIM, H,
                normed_buf.as<__nv_bfloat16>(), lw.v_proj.as<__nv_bfloat16>(), v_buf.as<__nv_bfloat16>(), false);

            // Fused QK-Norm + RoPE + Paged KV-Cache write
            dim3 qk_grid(T, NH + NKV);
            fused_qk_norm_rope_cache_kernel<<<qk_grid, 32, 0, stream>>>(
                q_buf.as<__nv_bfloat16>(),
                k_buf.as<__nv_bfloat16>(),
                v_buf.as<__nv_bfloat16>(),
                lw.q_norm.as<__nv_bfloat16>(),
                lw.k_norm.as<__nv_bfloat16>(),
                cos_cache.as<__nv_bfloat16>(),
                sin_cache.as<__nv_bfloat16>(),
                d_positions.as<uint32_t>(),
                d_slot_mapping.as<int32_t>(),
                k_cache[l].as<__nv_bfloat16>(),
                v_cache[l].as<__nv_bfloat16>(),
                NH, NKV, D, static_cast<int>(block_size), cfg.rms_norm_eps
            );
            check_cuda(cudaGetLastError(), "fused_qk_norm_rope_cache_kernel");

            // Unified PagedAttention (online softmax, GQA, decode + chunked prefill)
            dim3 attn_grid(T, NH);
            paged_attention_kernel<<<attn_grid, 128, 0, stream>>>(
                q_buf.as<__nv_bfloat16>(),
                k_cache[l].as<__nv_bfloat16>(),
                v_cache[l].as<__nv_bfloat16>(),
                d_query_starts.as<uint32_t>(),
                d_context_lens.as<uint32_t>(),
                d_block_tables.as<int32_t>(),
                attn_out_buf.as<__nv_bfloat16>(),
                static_cast<int>(num_seqs), NH, NKV, D, static_cast<int>(block_size), static_cast<int>(max_blocks_per_seq)
            );
            check_cuda(cudaGetLastError(), "paged_attention_kernel");

            // O-proj with fused residual addition (beta = 1.0 directly into hidden_buf)
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, H, Q_DIM,
                attn_out_buf.as<__nv_bfloat16>(), lw.o_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);

            // SwiGLU MLP
            rmsnorm_kernel<<<T, 256, 0, stream>>>(
                hidden_buf.as<__nv_bfloat16>(),
                lw.post_attention_layernorm.as<__nv_bfloat16>(),
                normed_buf.as<__nv_bfloat16>(),
                T, H, cfg.rms_norm_eps
            );
            check_cuda(cudaGetLastError(), "rmsnorm_kernel(post_attn)");

            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, I, H,
                normed_buf.as<__nv_bfloat16>(), lw.gate_proj.as<__nv_bfloat16>(), gate_buf.as<__nv_bfloat16>(), false);
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, I, H,
                normed_buf.as<__nv_bfloat16>(), lw.up_proj.as<__nv_bfloat16>(), up_buf.as<__nv_bfloat16>(), false);

            size_t mlp_n = static_cast<size_t>(T) * I;
            int silu_blocks = static_cast<int>((mlp_n + 255) / 256);
            fused_silu_mul_kernel<<<silu_blocks, 256, 0, stream>>>(
                gate_buf.as<__nv_bfloat16>(), up_buf.as<__nv_bfloat16>(), mlp_n
            );
            check_cuda(cudaGetLastError(), "fused_silu_mul_kernel");

            // Down-proj with fused residual addition (beta = 1.0 directly into hidden_buf)
            bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, T, H, I,
                gate_buf.as<__nv_bfloat16>(), lw.down_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);
        }

        if (sample_token_indices_len == 0) {
            check_cuda(cudaStreamSynchronize(stream), "sync no-sample step");
            return;
        }

        // 3. Gather + Final RMSNorm + lm_head GEMM ONLY for sampled tokens
        const int NS = static_cast<int>(sample_token_indices_len);
        const int V = static_cast<int>(cfg.vocab_size);
        d_sample_indices.ensure(sample_token_indices_len * sizeof(uint32_t));
        sample_hidden_buf.ensure(sample_token_indices_len * H * sizeof(__nv_bfloat16));
        logits_buf.ensure(sample_token_indices_len * V * sizeof(__nv_bfloat16));
        out_tokens_dev.ensure(sample_token_indices_len * sizeof(uint32_t));

        check_cuda(cudaMemcpyAsync(
            d_sample_indices.ptr, sample_token_indices_ptr, sample_token_indices_len * sizeof(uint32_t),
            cudaMemcpyHostToDevice, stream
        ), "h2d sample_indices");

        gather_rmsnorm_kernel<<<NS, 256, 0, stream>>>(
            hidden_buf.as<__nv_bfloat16>(),
            d_sample_indices.as<uint32_t>(),
            final_norm.as<__nv_bfloat16>(),
            sample_hidden_buf.as<__nv_bfloat16>(),
            NS, H, cfg.rms_norm_eps
        );
        check_cuda(cudaGetLastError(), "gather_rmsnorm_kernel");

        bf16_gemm(stream, lt_handle, cublas_workspace.ptr, WORKSPACE_BYTES, NS, V, H,
            sample_hidden_buf.as<__nv_bfloat16>(), lm_head_ptr, logits_buf.as<__nv_bfloat16>(), false);

        // 4. Sampling: fast GPU-resident argmax for greedy; host top-k/top-p only if temperature > 0.
        bool all_greedy = true;
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sampling_ptr[i].temperature > 0.0f) {
                all_greedy = false;
                break;
            }
        }
        if (all_greedy) {
            argmax_bf16_kernel<<<NS, 256, 0, stream>>>(
                logits_buf.as<__nv_bfloat16>(), out_tokens_dev.as<uint32_t>(), NS, V
            );
            check_cuda(cudaGetLastError(), "argmax_bf16_kernel");
            check_cuda(cudaMemcpyAsync(
                out_tokens_ptr, out_tokens_dev.ptr, sample_token_indices_len * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream
            ), "d2h out_tokens");
            check_cuda(cudaStreamSynchronize(stream), "sync greedy step");
        } else {
            std::vector<__nv_bfloat16> host_logits(sample_token_indices_len * static_cast<size_t>(V));
            check_cuda(cudaMemcpyAsync(
                host_logits.data(), logits_buf.ptr, host_logits.size() * sizeof(__nv_bfloat16),
                cudaMemcpyDeviceToHost, stream
            ), "d2h logits");
            check_cuda(cudaStreamSynchronize(stream), "sync sampling step");
            for (size_t i = 0; i < sample_token_indices_len; ++i) {
                const __nv_bfloat16* row = host_logits.data() + i * static_cast<size_t>(V);
                if (sampling_ptr[i].temperature <= 0.0f) {
                    float best_v = -INFINITY;
                    uint32_t best_id = 0;
                    for (int j = 0; j < V; ++j) {
                        float v = __bfloat162float(row[j]);
                        if (v > best_v) { best_v = v; best_id = static_cast<uint32_t>(j); }
                    }
                    out_tokens_ptr[i] = best_id;
                } else {
                    out_tokens_ptr[i] = sample_non_greedy_host(row, sample_seq_ids_ptr[i], sampling_ptr[i]);
                }
            }
        }
    }
};

Qwen3CudaState* as_state(uint64_t handle) {
    if (handle == 0) throw std::runtime_error("null CUDA model handle");
    return reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
}

} // namespace

extern "C" {

uint64_t perfuse_cuda_last_error(uint8_t* out_buf, size_t out_cap) {
    if (out_buf == nullptr || out_cap == 0) {
        return static_cast<uint64_t>(g_last_error.size());
    }
    size_t n = std::min(g_last_error.size(), out_cap);
    if (n > 0) std::memcpy(out_buf, g_last_error.data(), n);
    return static_cast<uint64_t>(n);
}

int32_t perfuse_cuda_create(const PerfuseCudaModelConfig* cfg, uint64_t* out_handle) {
    clear_error();
    try {
        if (cfg == nullptr || out_handle == nullptr) {
            throw std::runtime_error("null argument to perfuse_cuda_create");
        }
        int dev_count = 0;
        check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
        if (dev_count <= 0) {
            throw std::runtime_error("no CUDA devices available");
        }
        check_cuda(cudaSetDevice(0), "cudaSetDevice");

        auto state = std::make_unique<Qwen3CudaState>();
        state->cfg = *cfg;
        check_cuda(cudaStreamCreate(&state->stream), "cudaStreamCreate");
        check_cublas(cublasLtCreate(&state->lt_handle), "cublasLtCreate");
        *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(state.release()));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in perfuse_cuda_create");
        return -1;
    }
}

int32_t perfuse_cuda_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr, size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr, size_t shape_len,
    const uint8_t* data_ptr, size_t data_len
) {
    clear_error();
    try {
        auto* state = as_state(handle);
        if (name_ptr == nullptr || data_ptr == nullptr || (shape_len > 0 && shape_ptr == nullptr)) {
            throw std::runtime_error("null pointer in perfuse_cuda_load_weight");
        }
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);
        uint64_t elem_size = 0;
        if (dtype_code == 0 || dtype_code == 1) elem_size = 2;
        else if (dtype_code == 2) elem_size = 4;
        else throw std::runtime_error("unsupported dtype_code: " + std::to_string(dtype_code));

        uint64_t numel = 1;
        for (size_t i = 0; i < shape_len; ++i) {
            if (shape_ptr[i] < 0) throw std::runtime_error("negative dimension in weight " + name);
            uint64_t d = static_cast<uint64_t>(shape_ptr[i]);
            if (d != 0 && numel > UINT64_MAX / d) throw std::runtime_error("numel overflow for " + name);
            numel *= d;
        }
        if (numel > UINT64_MAX / elem_size) throw std::runtime_error("byte size overflow for " + name);
        if (numel * elem_size != static_cast<uint64_t>(data_len)) {
            throw std::runtime_error("byte size mismatch for weight " + name);
        }

        DeviceBuf dev;
        size_t dst_bytes = static_cast<size_t>(numel) * sizeof(__nv_bfloat16);
        dev.ensure(dst_bytes);
        if (dtype_code == 0) {
            // Fast path: direct H2D zero-conversion copy from Blood mmap slice!
            check_cuda(cudaMemcpy(dev.ptr, data_ptr, dst_bytes, cudaMemcpyHostToDevice), "h2d bf16 weight");
        } else if (dtype_code == 2) {
            std::vector<__nv_bfloat16> tmp(static_cast<size_t>(numel));
            const float* src = reinterpret_cast<const float*>(data_ptr);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(src[i]);
            check_cuda(cudaMemcpy(dev.ptr, tmp.data(), dst_bytes, cudaMemcpyHostToDevice), "h2d f32->bf16 weight");
        } else {
            std::vector<__nv_bfloat16> tmp(static_cast<size_t>(numel));
            const __half* src = reinterpret_cast<const __half*>(data_ptr);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = __float2bfloat16(__half2float(src[i]));
            check_cuda(cudaMemcpy(dev.ptr, tmp.data(), dst_bytes, cudaMemcpyHostToDevice), "h2d f16->bf16 weight");
        }
        std::vector<int64_t> weight_shape(shape_ptr, shape_ptr + shape_len);
        state->raw_weights.emplace(std::move(name), LoadedWeight{std::move(dev), std::move(weight_shape)});
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in perfuse_cuda_load_weight");
        return -1;
    }
}

int32_t perfuse_cuda_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size) {
    clear_error();
    try {
        as_state(handle)->finalize(num_kv_blocks, block_size);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in perfuse_cuda_finalize");
        return -1;
    }
}

int32_t perfuse_cuda_execute_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
    uint32_t* out_tokens_ptr, size_t out_tokens_len
) {
    clear_error();
    try {
        as_state(handle)->execute_step(
            token_ids_ptr, token_ids_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            sample_token_indices_ptr, sample_token_indices_len,
            sample_seq_ids_ptr, sample_seq_ids_len,
            sampling_ptr, sampling_len,
            out_tokens_ptr, out_tokens_len
        );
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown exception in perfuse_cuda_execute_step");
        return -1;
    }
}

void perfuse_cuda_release_seq(uint64_t handle, uint64_t seq_id) {
    if (handle == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    state->seq_rngs.erase(seq_id);
}

void perfuse_cuda_destroy(uint64_t handle) {
    if (handle == 0) return;
    delete reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
}

} // extern "C"
