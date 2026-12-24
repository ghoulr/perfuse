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
constexpr int kMaxSeq = 518; // 6 prompt tokens + up to 512 generated tokens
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

// Dequantizes row `*token` (caller must ensure 0 <= *token < kVocab) of the Q5_K
// embedding table [kVocab, kModelDim] into out[kModelDim].
// Launch: <<<1, 128>>> (4 warps, 1 warp per 256-element Q5_K block).
__global__ void dec_embed_q5k_kernel(
    const q5_k::Block* __restrict__ blocks,
    const int32_t* __restrict__ token,
    float* __restrict__ out) {
    constexpr int kBlocksPerRow = kModelDim / q5_k::kBlockElements;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t tok = *token;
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
    constexpr int kHalf = kHeadDim / 2;
    const int blk = blockIdx.x;
    const bool is_q = blk < kHeads;
    float* vec = is_q ? (q + blk * kHeadDim) : (k + (blk - kHeads) * kHeadDim);
    const float* w = is_q ? q_norm : k_norm;

    const int i = threadIdx.x;
    const int warp = i >> 5;
    const int lane = i & 31;

    const float x0 = vec[i];
    const float x1 = vec[i + kHalf];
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

    vec[i] = fmaf(u0, c, -u1 * s);
    vec[i + kHalf] = fmaf(u0, s, u1 * c);
}

// Exact FP32 single-query multi-head attention (supports GQA via kv_group).
// Used for both self-attention (kv_len <= kMaxSeq, kv_group = 2) and
// cross-attention (kv_len <= kMaxFrames, kv_group = 1).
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
    const int h = blockIdx.x;
    const int kvh = h / kv_group;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* q_h = q + h * kHeadDim;
    const float q0 = q_h[lane];
    const float q1 = q_h[lane + 32];
    const float q2 = q_h[lane + 64];
    const float q3 = q_h[lane + 96];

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

// Stage 2 argmax over kArgmaxBlocks partial winners. Launch: <<<1, kArgmaxBlocks>>>.
__global__ void dec_argmax_stage2_kernel(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_idxs,
    int32_t* __restrict__ out) {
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
        *out = best_idx == INT_MAX ? 0 : best_idx;
    }
}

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

    static constexpr size_t kScratchXOff = 0;
    static constexpr size_t kScratchHOff = kScratchXOff + dec_detail::kModelDim;
    static constexpr size_t kScratchQOff = kScratchHOff + dec_detail::kModelDim;
    static constexpr size_t kScratchAttnOff = kScratchQOff + dec_detail::kModelDim;
    static constexpr size_t kScratchGateOff = kScratchAttnOff + dec_detail::kModelDim;
    static constexpr size_t kScratchUpOff = kScratchGateOff + dec_detail::kFfnDim;
    static constexpr size_t kScratchLogitsOff = kScratchUpOff + dec_detail::kFfnDim;
    static constexpr size_t kScratchArgmaxValOff = kScratchLogitsOff + dec_detail::kVocab;
    static constexpr size_t kScratchArgmaxIdxOff = kScratchArgmaxValOff + dec_detail::kArgmaxBlocks;
    static constexpr size_t kScratchTotalWords = kScratchArgmaxIdxOff + dec_detail::kArgmaxBlocks;

    const float* logits_device() const noexcept {
        return scratch.as<float>() + kScratchLogitsOff;
    }

    template <class Weights>
    void load(const Weights& w) {
        loaded = false;
        cross_frames = 0;

        auto req_f32 = [&](const std::string& name, std::initializer_list<int> dims) -> const float* {
            const float* ptr = w.f32(name, dims);
            if (ptr == nullptr) {
                throw std::runtime_error("cohere decoder missing f32 tensor: " + name);
            }
            return ptr;
        };
        auto req_q5 = [&](const std::string& name, int inputs, int outputs) -> q5_k::MatrixView {
            q5_k::MatrixView mv = w.q5(name, inputs, outputs);
            if (!mv.valid() || mv.inputs != inputs || mv.outputs != outputs) {
                throw std::runtime_error("cohere decoder invalid q5_k tensor: " + name);
            }
            return mv;
        };

        emb = req_q5("dec.emb.weight", dec_detail::kModelDim, dec_detail::kVocab);
        out_norm = req_f32("dec.out_norm.weight", {dec_detail::kModelDim});

        for (int i = 0; i < dec_detail::kLayers; ++i) {
            const std::string p = "dec.blk." + std::to_string(i) + ".";
            Layer& L = layers[i];
            L.attn_norm = req_f32(p + "attn_norm.weight", {dec_detail::kModelDim});
            L.attn_q = req_q5(p + "attn_q.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.attn_k = req_q5(p + "attn_k.weight", dec_detail::kModelDim, dec_detail::kKvDim);
            L.attn_v = req_q5(p + "attn_v.weight", dec_detail::kModelDim, dec_detail::kKvDim);
            L.attn_o = req_q5(p + "attn_o.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.attn_q_norm = req_f32(p + "attn_q_norm.weight", {dec_detail::kHeadDim});
            L.attn_k_norm = req_f32(p + "attn_k_norm.weight", {dec_detail::kHeadDim});

            L.cross_norm = req_f32(p + "cross_norm.weight", {dec_detail::kModelDim});
            L.cross_q = req_q5(p + "cross_q.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_k = req_q5(p + "cross_k.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_v = req_q5(p + "cross_v.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_o = req_q5(p + "cross_o.weight", dec_detail::kModelDim, dec_detail::kModelDim);
            L.cross_q_norm = req_f32(p + "cross_q_norm.weight", {dec_detail::kHeadDim});
            L.cross_k_norm = req_f32(p + "cross_k_norm.weight", {dec_detail::kHeadDim});

            L.ffn_norm = req_f32(p + "ffn_norm.weight", {dec_detail::kModelDim});
            L.ffn_gate = req_q5(p + "ffn_gate.weight", dec_detail::kModelDim, dec_detail::kFfnDim);
            L.ffn_up = req_q5(p + "ffn_up.weight", dec_detail::kModelDim, dec_detail::kFfnDim);
            L.ffn_down = req_q5(p + "ffn_down.weight", dec_detail::kFfnDim, dec_detail::kModelDim);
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
        if (token == nullptr || next == nullptr) {
            throw std::runtime_error("cohere decoder step: null token or next pointer");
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
};

} // namespace cohere
