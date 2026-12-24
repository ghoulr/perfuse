#pragma once

namespace cohere {

namespace dec_detail {

constexpr int kLayers = 8;
constexpr int kModelDim = 1024;
constexpr int kHeads = 8;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 128;
constexpr int kKvDim = kKvHeads * kHeadDim;
constexpr int kFfnDim = 3072;
constexpr int kVocab = 16384;
constexpr int kMaxFrames = 438;
constexpr int kMaxSeq = 512; // The GGUF max_length includes the six prompt tokens.
constexpr float kRmsEps = 2.441406243836042e-10f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kAttnScale = 0.08838834764831845f; // 1 / sqrt(128)
constexpr int kArgmaxBlocks = 64;

static_assert(kMaxFrames <= kMaxSeq, "scores shared buffer must fit cross_frames");
static_assert(kModelDim == q5_k::kBlockElements * 4, "embed kernel assumes 4 Q5_K blocks per row");
static_assert(kHeads % kKvHeads == 0, "GQA heads must be divisible by kv heads");
static_assert(kFfnDim % 256 == 0, "SwiGLU grid assumes FFN dim divisible by 256");
static_assert(kVocab % (kArgmaxBlocks * 256) == 0, "argmax assumes vocab divisible by block coverage");

__device__ __forceinline__ float dec_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Shared device implementation for Q5_K embedding row dequantization.
__device__ __forceinline__ void dec_embed_q5k_impl(
    const q5_k::Block* __restrict__ blocks,
    int32_t tok,
    float* __restrict__ out) {
    constexpr int kBlocksPerRow = kModelDim / q5_k::kBlockElements;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base = warp * q5_k::kBlockElements;

    if (tok < 0 || tok >= kVocab) {
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            out[base + c * 64 + lane] = 0.0f;
            out[base + c * 64 + 32 + lane] = 0.0f;
        }
        return;
    }

    const q5_k::Block& blk = blocks[static_cast<size_t>(tok) * kBlocksPerRow + warp];
    float d = 0.0f;
    float dmin = 0.0f;
    uint32_t s0 = 0;
    uint32_t s1 = 0;
    uint32_t s2 = 0;
    q5_k::detail::load_block_header(blk, d, dmin, s0, s1, s2);

    const uint8_t qh_byte = blk.qh[lane];

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
        q5_k::detail::decode_subblock_scale_min(2 * c, d, dmin, s0, s1, s2, d0, m0);
        q5_k::detail::decode_subblock_scale_min(2 * c + 1, d, dmin, s0, s1, s2, d1, m1);

        const uint8_t qs_byte = blk.qs[c * 32 + lane];
        const int q0 = static_cast<int>(qs_byte & 0x0fu) |
                       (static_cast<int>((qh_byte >> (2 * c)) & 1u) << 4);
        const int q1 = static_cast<int>(qs_byte >> 4) |
                       (static_cast<int>((qh_byte >> (2 * c + 1)) & 1u) << 4);

        out[base + c * 64 + lane] = fmaf(d0, static_cast<float>(q0), -m0);
        out[base + c * 64 + 32 + lane] = fmaf(d1, static_cast<float>(q1), -m1);
    }
}

#if CUDART_VERSION >= 12040
struct LoopState {
    int32_t pos;          // Current sequence position [0, kMaxSeq - 1]
    int32_t cross_frames; // Active encoder frame count [1, kMaxFrames]
    int32_t prompt_end;   // Prompt prefix loop stop position (prompt_len - 1)
    int32_t max_pos;      // Decode loop stop position (prompt_len - 1 + limit)
    int32_t eos;          // EOS token ID
    int cancelled;        // Set from an independent stream even while the encoder is running
};
#endif

// Dequantizes row `*token` (caller must ensure 0 <= *token < kVocab) of the Q5_K
// embedding table [kVocab, kModelDim] into out[kModelDim].
// Launch: <<<1, 128>>> (4 warps, 1 warp per 256-element Q5_K block).
__global__ void dec_embed_q5k_kernel(
    const q5_k::Block* __restrict__ blocks,
    const int32_t* __restrict__ token,
    float* __restrict__ out) {
    dec_embed_q5k_impl(blocks, *token, out);
}

#if CUDART_VERSION >= 12040
// Graph-mode embedding lookup reading `ids[state->pos]`. Launch: <<<1, 128>>>.
__global__ void dec_embed_q5k_state_kernel(
    const q5_k::Block* __restrict__ blocks,
    const int32_t* __restrict__ ids,
    const LoopState* __restrict__ state,
    float* __restrict__ out) {
    dec_embed_q5k_impl(blocks, ids[state->pos], out);
}
#endif

// RMSNorm over a single kModelDim vector. Launch: <<<1, 256>>>.
__global__ void dec_rmsnorm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float eps) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float vals[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float v = x[tid + i * 256];
        vals[i] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = dec_warp_reduce_sum(sum_sq);

    __shared__ float warp_sums[8];
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += warp_sums[w];
    }
    const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kModelDim)) + eps);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        out[idx] = vals[i] * inv_rms * weight[idx];
    }
}

// In-place per-head RMSNorm over [rows, kHeadDim]. Launch: <<<rows, 128>>>.
__global__ void dec_head_rmsnorm_kernel(
    float* __restrict__ x,
    const float* __restrict__ weight,
    float eps) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* row = x + static_cast<size_t>(blockIdx.x) * kHeadDim;

    const float v = row[tid];
    const float sum_sq = dec_warp_reduce_sum(v * v);

    __shared__ float warp_sums[4];
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    const float total = warp_sums[0] + warp_sums[1] + warp_sums[2] + warp_sums[3];
    const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kHeadDim)) + eps);
    row[tid] = v * inv_rms * weight[tid];
}

__device__ __forceinline__ void dec_qk_norm_rope_head(
    const float* src,
    float* dst,
    const float* __restrict__ w,
    int pos,
    float eps,
    float rope_theta) {
    constexpr int kHalf = kHeadDim / 2;
    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;

    const float x0 = src[i];
    const float x1 = src[i + kHalf];
    const float sum_sq = dec_warp_reduce_sum(fmaf(x0, x0, x1 * x1));

    __shared__ float warp_sums[2];
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    const float inv_rms = rsqrtf((warp_sums[0] + warp_sums[1]) * (1.0f / static_cast<float>(kHeadDim)) + eps);
    const float u0 = x0 * inv_rms * w[i];
    const float u1 = x1 * inv_rms * w[i + kHalf];

    const float freq = powf(rope_theta, -static_cast<float>(2 * i) * (1.0f / static_cast<float>(kHeadDim)));
    const float angle = static_cast<float>(pos) * freq;
    float s = 0.0f;
    float c = 0.0f;
    sincosf(angle, &s, &c);

    dst[i] = fmaf(u0, c, -u1 * s);
    dst[i + kHalf] = fmaf(u0, s, u1 * c);
}

// Fused per-head QK-norm + NeoX (split-half) RoPE for self-attention.
// Launch: <<<kHeads + kKvHeads, 64>>>.
__global__ void dec_qk_norm_rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    int pos,
    float eps,
    float rope_theta) {
    const int blk = blockIdx.x;
    const bool is_q = blk < kHeads;
    float* vec = is_q ? (q + blk * kHeadDim) : (k + (blk - kHeads) * kHeadDim);
    const float* w = is_q ? q_norm : k_norm;
    dec_qk_norm_rope_head(vec, vec, w, pos, eps, rope_theta);
}

#if CUDART_VERSION >= 12040
// Graph-mode fused QK-norm + RoPE (Q in-place, K scattered from fixed scratch
// into k_cache[pos]) and V scatter (v_in -> v_cache[pos]).
// Launch: <<<kHeads + 2 * kKvHeads, 64>>>.
__global__ void dec_qk_norm_rope_scatter_kernel(
    float* __restrict__ q,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const LoopState* __restrict__ state,
    float eps,
    float rope_theta) {
    constexpr int kHalf = kHeadDim / 2;
    const int pos = state->pos;
    const int blk = blockIdx.x;
    if (blk >= kHeads + kKvHeads) {
        const int vh = blk - (kHeads + kKvHeads);
        const int i = threadIdx.x;
        const float* src = v_in + vh * kHeadDim;
        float* dst = v_cache + static_cast<size_t>(pos) * kKvDim + vh * kHeadDim;
        dst[i] = src[i];
        dst[i + kHalf] = src[i + kHalf];
        return;
    }
    const bool is_q = blk < kHeads;
    const float* src = is_q ? (q + blk * kHeadDim) : (k_in + (blk - kHeads) * kHeadDim);
    float* dst = is_q ? (q + blk * kHeadDim)
                      : (k_cache + static_cast<size_t>(pos) * kKvDim + (blk - kHeads) * kHeadDim);
    const float* w = is_q ? q_norm : k_norm;
    dec_qk_norm_rope_head(src, dst, w, pos, eps, rope_theta);
}
#endif

// Exact FP32 single-query multi-head attention (supports GQA via kv_group).
// Used for both self-attention (kv_len <= kMaxSeq, kv_group = 2) and
// cross-attention (kv_len <= kMaxFrames, kv_group = 1).
// When q_norm != nullptr, applies per-head RMSNorm to Q in registers with the
// same reduction order as dec_head_rmsnorm_kernel.
__device__ __forceinline__ void dec_attention_impl(
    const float* __restrict__ q,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len,
    int kv_group,
    int kv_stride_t,
    float scale) {
    const int h = blockIdx.x;
    const int kvh = h / kv_group;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* q_h = q + h * kHeadDim;
    float q0 = q_h[lane];
    float q1 = q_h[lane + 32];
    float q2 = q_h[lane + 64];
    float q3 = q_h[lane + 96];
    if (q_norm != nullptr) {
        const float s0 = dec_warp_reduce_sum(q0 * q0);
        const float s1 = dec_warp_reduce_sum(q1 * q1);
        const float s2 = dec_warp_reduce_sum(q2 * q2);
        const float s3 = dec_warp_reduce_sum(q3 * q3);
        const float total = s0 + s1 + s2 + s3;
        const float inv_rms = rsqrtf(total * (1.0f / static_cast<float>(kHeadDim)) + kRmsEps);
        q0 = q0 * inv_rms * q_norm[lane];
        q1 = q1 * inv_rms * q_norm[lane + 32];
        q2 = q2 * inv_rms * q_norm[lane + 64];
        q3 = q3 * inv_rms * q_norm[lane + 96];
    }

    __shared__ float scores[kMaxSeq];
    __shared__ float warp_max[8];
    __shared__ float warp_sum[8];
    __shared__ float s_acc[8][kHeadDim];

    const float* k_base = k_cache + kvh * kHeadDim;
    float local_max = -INFINITY;
    for (int t = warp; t < kv_len; t += 8) {
        const float* kt = k_base + static_cast<size_t>(t) * kv_stride_t;
        float dot = fmaf(q0, kt[lane],
                    fmaf(q1, kt[lane + 32],
                    fmaf(q2, kt[lane + 64], q3 * kt[lane + 96])));
        dot = dec_warp_reduce_sum(dot) * scale;
        if (lane == 0) {
            scores[t] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    if (lane == 0) {
        warp_max[warp] = local_max;
    }
    __syncthreads();

    float max_score = warp_max[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        max_score = fmaxf(max_score, warp_max[w]);
    }

    float local_sum = 0.0f;
    for (int t = tid; t < kv_len; t += 256) {
        const float e = expf(scores[t] - max_score);
        scores[t] = e;
        local_sum += e;
    }
    local_sum = dec_warp_reduce_sum(local_sum);
    if (lane == 0) {
        warp_sum[warp] = local_sum;
    }
    __syncthreads();

    float sum_exp = warp_sum[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) {
        sum_exp += warp_sum[w];
    }
    const float inv_sum = 1.0f / sum_exp;

    const float* v_base = v_cache + kvh * kHeadDim;
    float o0 = 0.0f;
    float o1 = 0.0f;
    float o2 = 0.0f;
    float o3 = 0.0f;
    for (int t = warp; t < kv_len; t += 8) {
        const float w = scores[t] * inv_sum;
        const float* vt = v_base + static_cast<size_t>(t) * kv_stride_t;
        o0 = fmaf(w, vt[lane], o0);
        o1 = fmaf(w, vt[lane + 32], o1);
        o2 = fmaf(w, vt[lane + 64], o2);
        o3 = fmaf(w, vt[lane + 96], o3);
    }

    s_acc[warp][lane] = o0;
    s_acc[warp][lane + 32] = o1;
    s_acc[warp][lane + 64] = o2;
    s_acc[warp][lane + 96] = o3;
    __syncthreads();

    if (tid < kHeadDim) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            acc += s_acc[w][tid];
        }
        out[h * kHeadDim + tid] = acc;
    }
}

// Launch: <<<kHeads, 256>>>.
__global__ void dec_attention_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    int kv_len,
    int kv_group,
    int kv_stride_t,
    float scale) {
    dec_attention_impl(q, nullptr, k_cache, v_cache, out, kv_len, kv_group, kv_stride_t, scale);
}

#if CUDART_VERSION >= 12040
// Graph-mode self-attention reading kv_len = state->pos + 1. Launch: <<<kHeads, 256>>>.
__global__ void dec_self_attention_state_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const LoopState* __restrict__ state) {
    dec_attention_impl(q, nullptr, k_cache, v_cache, out, state->pos + 1, kHeads / kKvHeads, kKvDim, kAttnScale);
}

// Graph-mode cross-attention with fused cross_q_norm reading kv_len = state->cross_frames.
// Launch: <<<kHeads, 256>>>.
__global__ void dec_cross_attention_state_kernel(
    const float* __restrict__ q,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const LoopState* __restrict__ state) {
    dec_attention_impl(q, q_norm, k_cache, v_cache, out, state->cross_frames, 1, kModelDim, kAttnScale);
}
#endif

// In-place SwiGLU: gate[i] = silu(gate[i]) * up[i]. Launch: <<<kFfnDim / 256, 256>>>.
__global__ void dec_swiglu_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__device__ __forceinline__ void dec_argmax_merge(float& best_val, int32_t& best_idx, float val, int32_t idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

__device__ __forceinline__ void dec_warp_reduce_argmax(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor_sync(0xffffffffu, val, offset);
        const int32_t other_idx = __shfl_xor_sync(0xffffffffu, idx, offset);
        dec_argmax_merge(val, idx, other_val, other_idx);
    }
}

// Stage 1 argmax over [0, n). Launch: <<<kArgmaxBlocks, 256>>>.
__global__ void dec_argmax_stage1_kernel(
    const float* __restrict__ logits,
    int n,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_idxs) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * blockDim.x;

    float best_val = -INFINITY;
    int32_t best_idx = INT_MAX;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        dec_argmax_merge(best_val, best_idx, logits[i], i);
    }
    dec_warp_reduce_argmax(best_val, best_idx);

    __shared__ float s_vals[8];
    __shared__ int32_t s_idxs[8];
    if (lane == 0) {
        s_vals[warp] = best_val;
        s_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float v = lane < 8 ? s_vals[lane] : -INFINITY;
        int32_t idx = lane < 8 ? s_idxs[lane] : INT_MAX;
        dec_warp_reduce_argmax(v, idx);
        if (lane == 0) {
            part_vals[blockIdx.x] = v;
            part_idxs[blockIdx.x] = idx;
        }
    }
}

__device__ __forceinline__ int32_t dec_argmax_stage2_reduce(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float val = part_vals[tid];
    int32_t idx = part_idxs[tid];
    dec_warp_reduce_argmax(val, idx);

    __shared__ float s_vals[2];
    __shared__ int32_t s_idxs[2];
    if (lane == 0) {
        s_vals[warp] = val;
        s_idxs[warp] = idx;
    }
    __syncthreads();

    if (tid == 0) {
        float best_val = s_vals[0];
        int32_t best_idx = s_idxs[0];
        dec_argmax_merge(best_val, best_idx, s_vals[1], s_idxs[1]);
        return best_idx == INT_MAX ? 0 : best_idx;
    }
    return 0;
}

// Stage 2 argmax over kArgmaxBlocks partial winners. Launch: <<<1, kArgmaxBlocks>>>.
__global__ void dec_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ out) {
    const int32_t tok = dec_argmax_stage2_reduce(part_vals, part_idxs);
    if (threadIdx.x == 0) {
        *out = tok;
    }
}

#if CUDART_VERSION >= 12040
__global__ void dec_set_cancel_kernel(LoopState* state, int value) {
    atomicExch(&state->cancelled, value);
}

__global__ void dec_init_state_kernel(
    LoopState* __restrict__ state,
    int32_t cross_frames,
    int32_t prompt_end,
    int32_t max_pos,
    int32_t eos) {
    state->pos = 0;
    state->cross_frames = cross_frames;
    state->prompt_end = prompt_end;
    state->max_pos = max_pos;
    state->eos = eos;
}

__global__ void dec_prompt_advance_kernel(
    LoopState* __restrict__ state,
    cudaGraphConditionalHandle cond) {
    const int32_t next_pos = state->pos + 1;
    state->pos = next_pos;
    cudaGraphSetConditional(cond, next_pos < state->prompt_end ? 1u : 0u);
}

// Stage 2 argmax + autoregressive loop update inside the CUDA Graph WHILE body.
// Writes generated token to ids[pos + 1], advances pos, and stops on EOS or max_pos.
// Launch: <<<1, kArgmaxBlocks>>>.
__global__ void dec_argmax_stage2_loop_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ ids,
    LoopState* __restrict__ state,
    cudaGraphConditionalHandle cond) {
    const int32_t tok = dec_argmax_stage2_reduce(part_vals, part_idxs);
    if (threadIdx.x == 0) {
        const int32_t next_pos = state->pos + 1;
        ids[next_pos] = tok;
        state->pos = next_pos;
        const bool keep_going = tok != state->eos && next_pos < state->max_pos &&
                                atomicAdd(&state->cancelled, 0) == 0;
        cudaGraphSetConditional(cond, keep_going ? 1u : 0u);
    }
}

struct GraphHandle {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    GraphHandle() = default;
    ~GraphHandle() { destroy(); }
    GraphHandle(const GraphHandle&) = delete;
    GraphHandle& operator=(const GraphHandle&) = delete;
    GraphHandle(GraphHandle&& o) noexcept : graph(o.graph), exec(o.exec) {
        o.graph = nullptr;
        o.exec = nullptr;
    }
    GraphHandle& operator=(GraphHandle&& o) noexcept {
        if (this != &o) {
            destroy();
            graph = o.graph;
            exec = o.exec;
            o.graph = nullptr;
            o.exec = nullptr;
        }
        return *this;
    }

    void destroy() noexcept {
        if (exec) {
            cudaGraphExecDestroy(exec);
            exec = nullptr;
        }
        if (graph) {
            cudaGraphDestroy(graph);
            graph = nullptr;
        }
    }
};

struct CaptureAux {
    cudaStream_t s1 = nullptr;
    cudaStream_t s2 = nullptr;
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join1 = nullptr;
    cudaEvent_t ev_join2 = nullptr;

    CaptureAux() {
        try {
            check_cuda(cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking), "create capture aux stream 1");
            check_cuda(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking), "create capture aux stream 2");
            check_cuda(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "create capture fork event");
            check_cuda(cudaEventCreateWithFlags(&ev_join1, cudaEventDisableTiming), "create capture join1 event");
            check_cuda(cudaEventCreateWithFlags(&ev_join2, cudaEventDisableTiming), "create capture join2 event");
        } catch (...) {
            destroy();
            throw;
        }
    }
    ~CaptureAux() { destroy(); }
    CaptureAux(const CaptureAux&) = delete;
    CaptureAux& operator=(const CaptureAux&) = delete;

    void destroy() noexcept {
        if (ev_join2) { cudaEventDestroy(ev_join2); ev_join2 = nullptr; }
        if (ev_join1) { cudaEventDestroy(ev_join1); ev_join1 = nullptr; }
        if (ev_fork) { cudaEventDestroy(ev_fork); ev_fork = nullptr; }
        if (s2) { cudaStreamDestroy(s2); s2 = nullptr; }
        if (s1) { cudaStreamDestroy(s1); s1 = nullptr; }
    }
};

template <class F>
void capture_to_graph(cudaStream_t stream, cudaGraph_t graph, F&& record) {
    check_cuda(cudaStreamBeginCaptureToGraph(
                   stream, graph, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal),
               "cohere decoder begin graph capture");
    try {
        record();
    } catch (...) {
        cudaGraph_t discarded = nullptr;
        cudaStreamEndCapture(stream, &discarded);
        throw;
    }
    check_cuda(cudaStreamEndCapture(stream, &graph), "cohere decoder end graph capture");
}

inline cudaGraphNode_t add_while_node(
    cudaGraph_t graph,
    const cudaGraphNode_t* deps,
    size_t num_deps,
    cudaGraphConditionalHandle handle,
    cudaGraph_t* out_body) {
    cudaGraphNode_t node = nullptr;
    cudaGraphNodeParams params{};
    params.type = cudaGraphNodeTypeConditional;
    params.conditional.handle = handle;
    params.conditional.type = cudaGraphCondTypeWhile;
    params.conditional.size = 1;
#if CUDART_VERSION >= 13000
    check_cuda(cudaGraphAddNode(&node, graph, deps, nullptr, num_deps, &params),
               "cohere decoder add while node");
#else
    check_cuda(cudaGraphAddNode(&node, graph, deps, num_deps, &params),
               "cohere decoder add while node");
#endif
    *out_body = params.conditional.phGraph_out[0];
    return node;
}
#endif

} // namespace dec_detail

struct Decoder {
    struct Layer {
        const float* attn_norm = nullptr;
        q5_k::MatrixView attn_q{};
        q5_k::MatrixView attn_k{};
        q5_k::MatrixView attn_v{};
        q5_k::MatrixView attn_o{};
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;

        const float* cross_norm = nullptr;
        q5_k::MatrixView cross_q{};
        q5_k::MatrixView cross_k{};
        q5_k::MatrixView cross_v{};
        q5_k::MatrixView cross_o{};
        const float* cross_q_norm = nullptr;
        const float* cross_k_norm = nullptr;

        const float* ffn_norm = nullptr;
        q5_k::MatrixView ffn_gate{};
        q5_k::MatrixView ffn_up{};
        q5_k::MatrixView ffn_down{};
    };

    q5_k::MatrixView emb{};
    const float* out_norm = nullptr;
    Layer layers[dec_detail::kLayers]{};

    DeviceBuf self_k;
    DeviceBuf self_v;
    DeviceBuf cross_k;
    DeviceBuf cross_v;
    DeviceBuf scratch;

    int cross_frames = 0;
    bool loaded = false;
#if CUDART_VERSION >= 12040
    dec_detail::GraphHandle decode_graph;
    int32_t* graph_ids = nullptr;
    int graph_prompt_len = 0;
#endif

    static constexpr size_t kScratchXOff = 0;
    static constexpr size_t kScratchHOff = kScratchXOff + dec_detail::kModelDim;
    static constexpr size_t kScratchQOff = kScratchHOff + dec_detail::kModelDim;
    static constexpr size_t kScratchKOff = kScratchQOff + dec_detail::kModelDim;
    static constexpr size_t kScratchVOff = kScratchKOff + dec_detail::kKvDim;
    static constexpr size_t kScratchAttnOff = kScratchVOff + dec_detail::kKvDim;
    static constexpr size_t kScratchGateOff = kScratchAttnOff + dec_detail::kModelDim;
    static constexpr size_t kScratchUpOff = kScratchGateOff + dec_detail::kFfnDim;
    static constexpr size_t kScratchLogitsOff = kScratchUpOff + dec_detail::kFfnDim;
    static constexpr size_t kScratchArgmaxValOff = kScratchLogitsOff + dec_detail::kVocab;
    static constexpr size_t kScratchArgmaxIdxOff = kScratchArgmaxValOff + dec_detail::kArgmaxBlocks;
#if CUDART_VERSION >= 12040
    static constexpr size_t kScratchLoopStateOff = kScratchArgmaxIdxOff + dec_detail::kArgmaxBlocks;
    static constexpr size_t kScratchLoopStateWords = 8;
    static constexpr size_t kScratchTotalWords = kScratchLoopStateOff + kScratchLoopStateWords;
    static_assert(sizeof(dec_detail::LoopState) <= kScratchLoopStateWords * sizeof(float),
                  "LoopState exceeds reserved scratch space");
#else
    static constexpr size_t kScratchTotalWords = kScratchArgmaxIdxOff + dec_detail::kArgmaxBlocks;
#endif

    template <class Weights>
    void load(const Weights& w) {
        loaded = false;
        cross_frames = 0;
#if CUDART_VERSION >= 12040
        decode_graph.destroy();
        graph_ids = nullptr;
        graph_prompt_len = 0;
#endif

        emb = w.q5("dec.emb.weight", dec_detail::kModelDim, dec_detail::kVocab);
        out_norm = w.f32("dec.out_norm.weight", {dec_detail::kModelDim});

        for (int i = 0; i < dec_detail::kLayers; ++i) {
            const std::string p = "dec.blk." + std::to_string(i) + ".";
            Layer& L = layers[i];
            L.attn_norm = w.f32(p + "attn_norm.weight", {dec_detail::kModelDim});
            L.attn_q = w.q5(p + "attn_q.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.attn_k = w.q5(p + "attn_k.weight", dec_detail::kModelDim, dec_detail::kKvDim);
            L.attn_v = w.q5(p + "attn_v.weight", dec_detail::kModelDim, dec_detail::kKvDim);
            L.attn_o = w.q5(p + "attn_o.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.attn_q_norm = w.f32(p + "attn_q_norm.weight", {dec_detail::kHeadDim});
            L.attn_k_norm = w.f32(p + "attn_k_norm.weight", {dec_detail::kHeadDim});

            L.cross_norm = w.f32(p + "cross_norm.weight", {dec_detail::kModelDim});
            L.cross_q = w.q5(p + "cross_q.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_k = w.q5(p + "cross_k.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_v = w.q5(p + "cross_v.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_o = w.q5(p + "cross_o.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_q_norm = w.f32(p + "cross_q_norm.weight", {dec_detail::kHeadDim});
            L.cross_k_norm = w.f32(p + "cross_k_norm.weight", {dec_detail::kHeadDim});

            L.ffn_norm = w.f32(p + "ffn_norm.weight", {dec_detail::kModelDim});
            L.ffn_gate = w.q5(p + "ffn_gate.weight", dec_detail::kModelDim, dec_detail::kFfnDim);
            L.ffn_up = w.q5(p + "ffn_up.weight", dec_detail::kModelDim, dec_detail::kFfnDim);
            L.ffn_down = w.q5(p + "ffn_down.weight", dec_detail::kFfnDim, dec_detail::kModelDim);
        }

        const size_t self_kv_bytes =
            static_cast<size_t>(dec_detail::kLayers) * dec_detail::kMaxSeq * dec_detail::kKvDim * sizeof(float);
        const size_t cross_kv_bytes =
            static_cast<size_t>(dec_detail::kLayers) * dec_detail::kMaxFrames * dec_detail::kModelDim * sizeof(float);
        const size_t scratch_bytes = kScratchTotalWords * sizeof(float);

        self_k.ensure(self_kv_bytes);
        self_v.ensure(self_kv_bytes);
        cross_k.ensure(cross_kv_bytes);
        cross_v.ensure(cross_kv_bytes);
        scratch.ensure(scratch_bytes);
#if CUDART_VERSION >= 12040
        // Load this kernel before the first request. Lazy loading during cancellation
        // would synchronize the context and wait for the whole decode to finish.
        dec_detail::dec_set_cancel_kernel<<<1, 1>>>(state_ptr(), 0);
        check_cuda(cudaGetLastError(), "initialize ASR cancellation");
#endif

        loaded = true;
    }

    // Precomputes per-layer cross-attention K (with cross_k_norm) and V from
    // bridge [frames, 1024] (1 <= frames <= 438) and resets the sequence for
    // sequential decoding starting at pos = 0.
    void prepare(cudaStream_t stream, const float* bridge, int frames, q5_k::WorkspaceView workspace) {
        if (!loaded) {
            throw std::runtime_error("cohere decoder prepare called before load");
        }
        if (bridge == nullptr) {
            throw std::runtime_error("cohere decoder prepare: null bridge pointer");
        }
        if (frames < 1 || frames > dec_detail::kMaxFrames) {
            throw std::runtime_error("cohere decoder prepare: frames out of range [1, 438]");
        }

        cross_frames = 0;

        q5_k::ProjectionOptions opts{};
        opts.workspace = workspace;
        opts.compute_mode = q5_k::ComputeMode::kTensorCore;

        constexpr size_t kCrossLayerStride =
            static_cast<size_t>(dec_detail::kMaxFrames) * dec_detail::kModelDim;

        for (int il = 0; il < dec_detail::kLayers; ++il) {
            const Layer& L = layers[il];
            float* ck = cross_k.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;
            float* cv = cross_v.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;

            check_cuda(q5_k::project(stream, L.cross_k, frames, bridge, ck, opts), "cohere decoder cross_k");
            dec_detail::dec_head_rmsnorm_kernel<<<frames * dec_detail::kHeads, dec_detail::kHeadDim, 0, stream>>>(
                ck, L.cross_k_norm, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder cross_k_norm");

            check_cuda(q5_k::project(stream, L.cross_v, frames, bridge, cv, opts), "cohere decoder cross_v");
        }

        cross_frames = frames;
    }

    // Runs one asynchronous greedy decode step on `stream` without allocations.
    // Callers must advance `pos` sequentially from 0 up to kMaxSeq - 1 after
    // each prepare(), with `*token` in [0, kVocab).
    void step(cudaStream_t stream, const int32_t* token, int pos, int32_t* next, q5_k::WorkspaceView workspace) {
        if (!loaded) {
            throw std::runtime_error("cohere decoder step called before load");
        }
        if (cross_frames < 1 || cross_frames > dec_detail::kMaxFrames) {
            throw std::runtime_error("cohere decoder step called before prepare");
        }
        if (token == nullptr) {
            throw std::runtime_error("cohere decoder step: null token pointer");
        }
        if (pos < 0 || pos >= dec_detail::kMaxSeq) {
            throw std::runtime_error("cohere decoder step: pos out of range");
        }

        float* base = scratch.as<float>();
        float* x = base + kScratchXOff;
        float* h = base + kScratchHOff;
        float* q = base + kScratchQOff;
        float* attn_out = base + kScratchAttnOff;
        float* gate = base + kScratchGateOff;
        float* up = base + kScratchUpOff;
        float* logits = base + kScratchLogitsOff;
        float* part_vals = base + kScratchArgmaxValOff;
        int32_t* part_idxs = reinterpret_cast<int32_t*>(base + kScratchArgmaxIdxOff);

        q5_k::ProjectionOptions opts{};
        opts.workspace = workspace;

        q5_k::ProjectionOptions opts_res{};
        opts_res.add_residual = true;
        opts_res.workspace = workspace;

        dec_detail::dec_embed_q5k_kernel<<<1, 128, 0, stream>>>(emb.blocks, token, x);
        check_cuda(cudaGetLastError(), "cohere decoder embed");

        constexpr size_t kSelfLayerStride =
            static_cast<size_t>(dec_detail::kMaxSeq) * dec_detail::kKvDim;
        constexpr size_t kCrossLayerStride =
            static_cast<size_t>(dec_detail::kMaxFrames) * dec_detail::kModelDim;

        for (int il = 0; il < dec_detail::kLayers; ++il) {
            const Layer& L = layers[il];

            // Self-attention
            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.attn_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder attn_norm");

            float* sk_layer = self_k.as<float>() + static_cast<size_t>(il) * kSelfLayerStride;
            float* sv_layer = self_v.as<float>() + static_cast<size_t>(il) * kSelfLayerStride;
            float* sk_pos = sk_layer + static_cast<size_t>(pos) * dec_detail::kKvDim;
            float* sv_pos = sv_layer + static_cast<size_t>(pos) * dec_detail::kKvDim;

            check_cuda(q5_k::project(stream, L.attn_q, 1, h, q, opts), "cohere decoder attn_q");
            check_cuda(q5_k::project(stream, L.attn_k, 1, h, sk_pos, opts), "cohere decoder attn_k");
            check_cuda(q5_k::project(stream, L.attn_v, 1, h, sv_pos, opts), "cohere decoder attn_v");

            dec_detail::dec_qk_norm_rope_kernel<<<dec_detail::kHeads + dec_detail::kKvHeads, dec_detail::kHeadDim / 2, 0, stream>>>(
                q, sk_pos, L.attn_q_norm, L.attn_k_norm, pos, dec_detail::kRmsEps, dec_detail::kRopeTheta);
            check_cuda(cudaGetLastError(), "cohere decoder qk_norm_rope");

            dec_detail::dec_attention_kernel<<<dec_detail::kHeads, 256, 0, stream>>>(
                q, sk_layer, sv_layer, attn_out, pos + 1,
                dec_detail::kHeads / dec_detail::kKvHeads, dec_detail::kKvDim, dec_detail::kAttnScale);
            check_cuda(cudaGetLastError(), "cohere decoder self_attn");

            check_cuda(q5_k::project(stream, L.attn_o, 1, attn_out, x, opts_res), "cohere decoder attn_o");

            // Cross-attention
            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.cross_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder cross_norm");

            check_cuda(q5_k::project(stream, L.cross_q, 1, h, q, opts), "cohere decoder cross_q");
            dec_detail::dec_head_rmsnorm_kernel<<<dec_detail::kHeads, dec_detail::kHeadDim, 0, stream>>>(
                q, L.cross_q_norm, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder cross_q_norm");

            const float* ck_layer = cross_k.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;
            const float* cv_layer = cross_v.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;
            dec_detail::dec_attention_kernel<<<dec_detail::kHeads, 256, 0, stream>>>(
                q, ck_layer, cv_layer, attn_out, cross_frames, 1, dec_detail::kModelDim, dec_detail::kAttnScale);
            check_cuda(cudaGetLastError(), "cohere decoder cross_attn");

            check_cuda(q5_k::project(stream, L.cross_o, 1, attn_out, x, opts_res), "cohere decoder cross_o");

            // SwiGLU FFN
            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.ffn_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder ffn_norm");

            check_cuda(q5_k::project(stream, L.ffn_gate, 1, h, gate, opts), "cohere decoder ffn_gate");
            check_cuda(q5_k::project(stream, L.ffn_up, 1, h, up, opts), "cohere decoder ffn_up");
            dec_detail::dec_swiglu_kernel<<<dec_detail::kFfnDim / 256, 256, 0, stream>>>(
                gate, up, dec_detail::kFfnDim);
            check_cuda(cudaGetLastError(), "cohere decoder swiglu");

            check_cuda(q5_k::project(stream, L.ffn_down, 1, gate, x, opts_res), "cohere decoder ffn_down");
        }

        if (!next) return; // Prompt prefix only needs to populate the self-attention cache.

        // Output norm + tied LM head + greedy argmax
        dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, out_norm, h, dec_detail::kRmsEps);
        check_cuda(cudaGetLastError(), "cohere decoder out_norm");

        check_cuda(q5_k::project(stream, emb, 1, h, logits, opts), "cohere decoder lm_head");

        dec_detail::dec_argmax_stage1_kernel<<<dec_detail::kArgmaxBlocks, 256, 0, stream>>>(
            logits, dec_detail::kVocab, part_vals, part_idxs);
        check_cuda(cudaGetLastError(), "cohere decoder argmax stage1");

        dec_detail::dec_argmax_stage2_kernel<<<1, dec_detail::kArgmaxBlocks, 0, stream>>>(
            part_vals, part_idxs, next);
        check_cuda(cudaGetLastError(), "cohere decoder argmax stage2");
    }

#if CUDART_VERSION >= 12040
    dec_detail::LoopState* state_ptr() const {
        return reinterpret_cast<dec_detail::LoopState*>(scratch.as<float>() + kScratchLoopStateOff);
    }

    // The compute stream is non-blocking. Only cancellation needs a second stream.
    void cancel(cudaStream_t stream) {
        auto* state = state_ptr();
        dec_detail::dec_set_cancel_kernel<<<1, 1, 0, cudaStreamPerThread>>>(state, 1);
        check_cuda(cudaGetLastError(), "cancel ASR decode");
        check_cuda(cudaStreamSynchronize(cudaStreamPerThread), "publish ASR cancellation");
        check_cuda(cudaStreamSynchronize(stream), "drain ASR submission");
        dec_detail::dec_set_cancel_kernel<<<1, 1, 0, stream>>>(state, 0);
        check_cuda(cudaGetLastError(), "reset ASR cancellation");
        check_cuda(cudaStreamSynchronize(stream), "finish ASR cancellation");
    }

    // Records one fixed-address decoder trunk step (embedding + 8 layers) using
    // device-resident LoopState for dynamic position and cross_frames.
    void launch_graph_trunk(cudaStream_t stream, const dec_detail::CaptureAux& aux, const int32_t* ids) const {
        float* base = scratch.as<float>();
        float* x = base + kScratchXOff;
        float* h = base + kScratchHOff;
        float* q = base + kScratchQOff;
        float* k_tmp = base + kScratchKOff;
        float* v_tmp = base + kScratchVOff;
        float* attn_out = base + kScratchAttnOff;
        float* gate = base + kScratchGateOff;
        float* up = base + kScratchUpOff;
        const dec_detail::LoopState* state = state_ptr();

        // rows == 1 Q5_K GEMV never touches split-K workspace.
        q5_k::ProjectionOptions opts{};
        q5_k::ProjectionOptions opts_res{};
        opts_res.add_residual = true;

        dec_detail::dec_embed_q5k_state_kernel<<<1, 128, 0, stream>>>(emb.blocks, ids, state, x);
        check_cuda(cudaGetLastError(), "cohere decoder graph embed");

        constexpr size_t kSelfLayerStride =
            static_cast<size_t>(dec_detail::kMaxSeq) * dec_detail::kKvDim;
        constexpr size_t kCrossLayerStride =
            static_cast<size_t>(dec_detail::kMaxFrames) * dec_detail::kModelDim;

        for (int il = 0; il < dec_detail::kLayers; ++il) {
            const Layer& L = layers[il];

            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.attn_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder graph attn_norm");

            float* sk_layer = self_k.as<float>() + static_cast<size_t>(il) * kSelfLayerStride;
            float* sv_layer = self_v.as<float>() + static_cast<size_t>(il) * kSelfLayerStride;

            // Fork Q/K/V projections as parallel sibling nodes in the captured graph.
            check_cuda(cudaEventRecord(aux.ev_fork, stream), "cohere decoder graph qkv fork");
            check_cuda(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0), "cohere decoder graph wait k");
            check_cuda(cudaStreamWaitEvent(aux.s2, aux.ev_fork, 0), "cohere decoder graph wait v");
            check_cuda(q5_k::project(stream, L.attn_q, 1, h, q, opts), "cohere decoder graph attn_q");
            check_cuda(q5_k::project(aux.s1, L.attn_k, 1, h, k_tmp, opts), "cohere decoder graph attn_k");
            check_cuda(q5_k::project(aux.s2, L.attn_v, 1, h, v_tmp, opts), "cohere decoder graph attn_v");
            check_cuda(cudaEventRecord(aux.ev_join1, aux.s1), "cohere decoder graph k join");
            check_cuda(cudaEventRecord(aux.ev_join2, aux.s2), "cohere decoder graph v join");
            check_cuda(cudaStreamWaitEvent(stream, aux.ev_join1, 0), "cohere decoder graph join k");
            check_cuda(cudaStreamWaitEvent(stream, aux.ev_join2, 0), "cohere decoder graph join v");

            dec_detail::dec_qk_norm_rope_scatter_kernel<<<dec_detail::kHeads + 2 * dec_detail::kKvHeads,
                                                          dec_detail::kHeadDim / 2, 0, stream>>>(
                q, k_tmp, v_tmp, sk_layer, sv_layer, L.attn_q_norm, L.attn_k_norm,
                state, dec_detail::kRmsEps, dec_detail::kRopeTheta);
            check_cuda(cudaGetLastError(), "cohere decoder graph qk_norm_rope");

            dec_detail::dec_self_attention_state_kernel<<<dec_detail::kHeads, 256, 0, stream>>>(
                q, sk_layer, sv_layer, attn_out, state);
            check_cuda(cudaGetLastError(), "cohere decoder graph self_attn");

            check_cuda(q5_k::project(stream, L.attn_o, 1, attn_out, x, opts_res), "cohere decoder graph attn_o");

            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.cross_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder graph cross_norm");

            check_cuda(q5_k::project(stream, L.cross_q, 1, h, q, opts), "cohere decoder graph cross_q");

            const float* ck_layer = cross_k.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;
            const float* cv_layer = cross_v.as<float>() + static_cast<size_t>(il) * kCrossLayerStride;
            dec_detail::dec_cross_attention_state_kernel<<<dec_detail::kHeads, 256, 0, stream>>>(
                q, L.cross_q_norm, ck_layer, cv_layer, attn_out, state);
            check_cuda(cudaGetLastError(), "cohere decoder graph cross_attn");

            check_cuda(q5_k::project(stream, L.cross_o, 1, attn_out, x, opts_res), "cohere decoder graph cross_o");

            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, L.ffn_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder graph ffn_norm");

            // Fork FFN gate/up projections as parallel sibling nodes in the captured graph.
            check_cuda(cudaEventRecord(aux.ev_fork, stream), "cohere decoder graph ffn fork");
            check_cuda(cudaStreamWaitEvent(aux.s1, aux.ev_fork, 0), "cohere decoder graph wait up");
            check_cuda(q5_k::project(stream, L.ffn_gate, 1, h, gate, opts), "cohere decoder graph ffn_gate");
            check_cuda(q5_k::project(aux.s1, L.ffn_up, 1, h, up, opts), "cohere decoder graph ffn_up");
            check_cuda(cudaEventRecord(aux.ev_join1, aux.s1), "cohere decoder graph up join");
            check_cuda(cudaStreamWaitEvent(stream, aux.ev_join1, 0), "cohere decoder graph join up");

            dec_detail::dec_swiglu_kernel<<<dec_detail::kFfnDim / 256, 256, 0, stream>>>(
                gate, up, dec_detail::kFfnDim);
            check_cuda(cudaGetLastError(), "cohere decoder graph swiglu");

            check_cuda(q5_k::project(stream, L.ffn_down, 1, gate, x, opts_res), "cohere decoder graph ffn_down");
        }
    }

    // Captures and instantiates a reusable conditional WHILE graph covering the
    // prompt prefix and full autoregressive decode loop up to EOS or max_pos.
    void ensure_graph(cudaStream_t stream, int32_t* ids, int prompt_len) {
        if (!loaded) {
            throw std::runtime_error("cohere decoder ensure_graph called before load");
        }
        if (ids == nullptr || prompt_len < 1 || prompt_len >= dec_detail::kMaxSeq) {
            throw std::invalid_argument("cohere decoder ensure_graph: invalid ids or prompt_len");
        }
        if (decode_graph.exec && graph_ids == ids && graph_prompt_len == prompt_len) {
            return;
        }
        if (decode_graph.exec) {
            check_cuda(cudaStreamSynchronize(stream), "cohere decoder drain old graph");
            decode_graph.destroy();
            graph_ids = nullptr;
            graph_prompt_len = 0;
        }

        dec_detail::GraphHandle built;
        dec_detail::CaptureAux aux;
        check_cuda(cudaGraphCreate(&built.graph, 0), "cohere decoder create graph");

        cudaGraphNode_t prompt_node = nullptr;
        if (prompt_len > 1) {
            cudaGraphConditionalHandle prompt_cond{};
            check_cuda(cudaGraphConditionalHandleCreate(
                           &prompt_cond, built.graph, 1, cudaGraphCondAssignDefault),
                       "cohere decoder create prompt condition");
            cudaGraph_t prompt_body = nullptr;
            prompt_node = dec_detail::add_while_node(built.graph, nullptr, 0, prompt_cond, &prompt_body);
            dec_detail::capture_to_graph(stream, prompt_body, [&] {
                launch_graph_trunk(stream, aux, ids);
                dec_detail::dec_prompt_advance_kernel<<<1, 1, 0, stream>>>(state_ptr(), prompt_cond);
                check_cuda(cudaGetLastError(), "cohere decoder graph prompt advance");
            });
        }

        cudaGraphConditionalHandle decode_cond{};
        check_cuda(cudaGraphConditionalHandleCreate(
                       &decode_cond, built.graph, 1, cudaGraphCondAssignDefault),
                   "cohere decoder create decode condition");
        cudaGraph_t decode_body = nullptr;
        dec_detail::add_while_node(
            built.graph, prompt_node ? &prompt_node : nullptr, prompt_node ? 1 : 0, decode_cond, &decode_body);

        float* base = scratch.as<float>();
        float* x = base + kScratchXOff;
        float* h = base + kScratchHOff;
        float* logits = base + kScratchLogitsOff;
        float* part_vals = base + kScratchArgmaxValOff;
        int32_t* part_idxs = reinterpret_cast<int32_t*>(base + kScratchArgmaxIdxOff);
        q5_k::ProjectionOptions opts{};

        dec_detail::capture_to_graph(stream, decode_body, [&] {
            launch_graph_trunk(stream, aux, ids);
            dec_detail::dec_rmsnorm_kernel<<<1, 256, 0, stream>>>(x, out_norm, h, dec_detail::kRmsEps);
            check_cuda(cudaGetLastError(), "cohere decoder graph out_norm");
            check_cuda(q5_k::project(stream, emb, 1, h, logits, opts), "cohere decoder graph lm_head");
            dec_detail::dec_argmax_stage1_kernel<<<dec_detail::kArgmaxBlocks, 256, 0, stream>>>(
                logits, dec_detail::kVocab, part_vals, part_idxs);
            check_cuda(cudaGetLastError(), "cohere decoder graph argmax stage1");
            dec_detail::dec_argmax_stage2_loop_kernel<<<1, dec_detail::kArgmaxBlocks, 0, stream>>>(
                part_vals, part_idxs, ids, state_ptr(), decode_cond);
            check_cuda(cudaGetLastError(), "cohere decoder graph argmax stage2");
        });

        check_cuda(cudaGraphInstantiate(&built.exec, built.graph, 0), "cohere decoder instantiate graph");
        decode_graph = std::move(built);
        graph_ids = ids;
        graph_prompt_len = prompt_len;
    }

    // Runs the full prompt prefix and greedy decode loop on GPU in one submission,
    // writing generated tokens into ids[prompt_len .. prompt_len + limit - 1]
    // until EOS (inclusive in ids) or limit tokens are produced.
    void decode(cudaStream_t stream, int32_t* ids, int prompt_len, int limit, int32_t eos) {
        if (!loaded) {
            throw std::runtime_error("cohere decoder decode called before load");
        }
        if (cross_frames < 1 || cross_frames > dec_detail::kMaxFrames) {
            throw std::runtime_error("cohere decoder decode called before prepare");
        }
        if (ids == nullptr || prompt_len < 1 || limit < 1 || prompt_len + limit > dec_detail::kMaxSeq ||
            eos < 0 || eos >= dec_detail::kVocab) {
            throw std::invalid_argument("cohere decoder decode: invalid sequence parameters");
        }
        ensure_graph(stream, ids, prompt_len);
        dec_detail::dec_init_state_kernel<<<1, 1, 0, stream>>>(
            state_ptr(), cross_frames, prompt_len - 1, prompt_len - 1 + limit, eos);
        check_cuda(cudaGetLastError(), "cohere decoder init state");
        check_cuda(cudaGraphLaunch(decode_graph.exec, stream), "cohere decoder launch graph");
    }
#endif
};

} // namespace cohere
