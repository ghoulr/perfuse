#pragma once

#include "gpu_compat.cuh"

#include <climits>
#include <cmath>
#include <cstdint>

namespace xasr {

// Matrix storage differs between file transcription and live preview.
// (raw ONNX initializer row-major layout).
template<class T>
struct Decoder {
    const T* embedding_weight = nullptr;      // decoder.embedding.weight [5000, 512]
    const float* conv_weight = nullptr;           // decoder.conv.weight      [512, 4, 2]
    const T* decoder_proj_weight = nullptr;   // decoder_proj.weight      [512, 512]
    const float* decoder_proj_bias = nullptr;     // decoder_proj.bias        [512]
    const T* output_linear_weight = nullptr;  // output_linear.weight     [5000, 512]
    const float* output_linear_bias = nullptr;    // output_linear.bias       [5000]
};

namespace decoder_detail {

constexpr int kDim = 512;
constexpr int kVocab = 5000;
constexpr int kContextSize = 2;
constexpr int kConvGroups = 128;
constexpr int kConvInPerGroup = 4;
constexpr int kBlankId = 0;    // <blk>
constexpr int kUnkId = 4015;   // <unk>, treated as blank in sherpa-onnx greedy search

constexpr int kJoinerBlocks = 256;
constexpr int kJoinerThreads = 256;
constexpr int kDecoderBlocks = 16;
constexpr int kDecoderThreads = 256;

// Scratch layout in units of float (1026 floats reused from encoder workspace).
constexpr int kScratchDecoderOut = 0;    // float[512]
constexpr int kScratchPartVals = 512;    // float[kJoinerBlocks]
constexpr int kScratchPartIdxs = 768;    // int[kJoinerBlocks]
constexpr int kScratchLastTok = 1024;    // int[2] ping-pong previous emitted token

static_assert(kDim == kConvGroups * kConvInPerGroup, "grouped conv channel mismatch");
static_assert(kConvInPerGroup == 4 && kContextSize == 2, "conv kernel assumes [512, 4, 2]");
static_assert(kJoinerThreads % 32 == 0 && kDecoderThreads % 32 == 0, "block size must be warp-aligned");
static_assert(kJoinerBlocks <= kDecoderThreads && kJoinerBlocks % 32 == 0, "stage-2 reduce mismatch");
static_assert(sizeof(int) == sizeof(float), "scratch int/float packing assumes 32-bit int");

__device__ __forceinline__ void argmax_merge(
    float& best_val, int& best_idx, float val, int idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

// Warp-level dot product over kDim (512) floats. Lane 0 receives the full sum.
template<class T>
__device__ __forceinline__ float warp_dot_512(
    const T* __restrict__ row,
    const float* __restrict__ vec_sh,
    int lane) {
    float acc = 0.0f;
    const float4* __restrict__ v4 = reinterpret_cast<const float4*>(vec_sh);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = lane + k * 32;
        float4 rv;
        if constexpr (std::is_same_v<T, half>) {
            auto* h = reinterpret_cast<const half2*>(row) + 2 * idx;
            auto a = __half22float2(h[0]), b = __half22float2(h[1]);
            rv = make_float4(a.x, a.y, b.x, b.y);
        } else {
            rv = reinterpret_cast<const float4*>(row)[idx];
        }
        const float4 vv = v4[idx];
        acc = fmaf(rv.x, vv.x, acc);
        acc = fmaf(rv.y, vv.y, acc);
        acc = fmaf(rv.z, vv.z, acc);
        acc = fmaf(rv.w, vv.w, acc);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

// Evaluates decoder(ctx0, ctx1) -> decoder_out[512] across kDecoderBlocks blocks.
// Negative context tokens produce zero embeddings (matching ONNX Clip + (y >= 0) mask).
template<class T>
__device__ __forceinline__ void compute_decoder_out_block(
    const Decoder<T>& decoder,
    int ctx0,
    int ctx1,
    float* __restrict__ decoder_out) {
    __shared__ __align__(16) float h_sh[kDim];

    const int tid = threadIdx.x;
    const T* __restrict__ emb0 =
        ctx0 >= 0 ? decoder.embedding_weight + static_cast<size_t>(ctx0) * kDim : nullptr;
    const T* __restrict__ emb1 =
        ctx1 >= 0 ? decoder.embedding_weight + static_cast<size_t>(ctx1) * kDim : nullptr;

    #pragma unroll
    for (int oc = tid; oc < kDim; oc += kDecoderThreads) {
        const int ic_base = oc & ~3;
        const float* __restrict__ w = decoder.conv_weight + oc * 8;
        float acc = 0.0f;
        if (emb0) {
            #pragma unroll
            for (int j = 0; j < kConvInPerGroup; ++j) {
                acc = fmaf(w[j * 2 + 0], emb0[ic_base + j], acc);
            }
        }
        if (emb1) {
            #pragma unroll
            for (int j = 0; j < kConvInPerGroup; ++j) {
                acc = fmaf(w[j * 2 + 1], emb1[ic_base + j], acc);
            }
        }
        h_sh[oc] = acc > 0.0f ? acc : 0.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = blockIdx.x * (kDecoderThreads >> 5) + warp;
    const int num_warps = kDecoderBlocks * (kDecoderThreads >> 5);

    for (int row = global_warp; row < kDim; row += num_warps) {
        const float dot = warp_dot_512(
            decoder.decoder_proj_weight + static_cast<size_t>(row) * kDim, h_sh, lane);
        if (lane == 0) {
            decoder_out[row] = dot + decoder.decoder_proj_bias[row];
        }
    }
}

// Clears tokens[0], initializes context [-1, 0], and computes initial decoder_out.
template<class T>
__global__ void init_decoder_kernel(
    Decoder<T> decoder,
    int* __restrict__ tokens,
    int* __restrict__ last_tok,
    float* __restrict__ decoder_out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        tokens[0] = tokens[1] = 0;
        last_tok[0] = kBlankId;
    }
    compute_decoder_out_block(decoder, -1, kBlankId, decoder_out);
}

// Fused joiner activation (tanh(enc + dec)) + output_linear GEMV + stage-1 argmax.
template<class T>
__global__ void joiner_argmax_stage1_kernel(
    const float* __restrict__ encoder_frame,
    const float* __restrict__ decoder_out,
    const T* __restrict__ output_linear_weight,
    const float* __restrict__ output_linear_bias,
    float* __restrict__ part_vals,
    int* __restrict__ part_idxs, float* logits) {
    __shared__ __align__(16) float a_sh[kDim];
    __shared__ float s_vals[kJoinerThreads >> 5];
    __shared__ int s_idxs[kJoinerThreads >> 5];

    const int tid = threadIdx.x;
    #pragma unroll
    for (int i = tid; i < kDim; i += kJoinerThreads) {
        a_sh[i] = tanhf(encoder_frame[i] + decoder_out[i]);
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int global_warp = blockIdx.x * (kJoinerThreads >> 5) + warp;
    const int num_warps = kJoinerBlocks * (kJoinerThreads >> 5);

    float best_val = -INFINITY;
    int best_idx = INT_MAX;

    for (int row = global_warp; row < kVocab; row += num_warps) {
        const float dot = warp_dot_512(
            output_linear_weight + static_cast<size_t>(row) * kDim, a_sh, lane);
        if (lane == 0) {
            float score = dot + output_linear_bias[row];
            if (logits) logits[row] = score;
            argmax_merge(best_val, best_idx, score, row);
        }
    }

    if (lane == 0) {
        s_vals[warp] = best_val;
        s_idxs[warp] = best_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float b_val = s_vals[0];
        int b_idx = s_idxs[0];
        #pragma unroll
        for (int w = 1; w < (kJoinerThreads >> 5); ++w) {
            argmax_merge(b_val, b_idx, s_vals[w], s_idxs[w]);
        }
        part_vals[blockIdx.x] = b_val;
        part_idxs[blockIdx.x] = b_idx;
    }
}

// Stage-2 argmax + token emit + ping-pong context advance + conditional decoder recompute.
template<class T>
__global__ void step_and_decode_kernel(
    Decoder<T> decoder,
    const float* __restrict__ part_vals,
    const int* __restrict__ part_idxs,
    int* __restrict__ tokens,
    int* __restrict__ last_tok,
    float* __restrict__ decoder_out,
    int t_parity,
    bool update_decoder) {
    constexpr int kReduceWarps = kJoinerBlocks >> 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_vals[kReduceWarps];
    __shared__ int s_idxs[kReduceWarps];
    __shared__ int s_best_tok;

    if (tid < kJoinerBlocks) {
        float val = part_vals[tid];
        int idx = part_idxs[tid];
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, val, offset);
            const int oi = __shfl_down_sync(0xffffffffu, idx, offset);
            argmax_merge(val, idx, ov, oi);
        }
        if (lane == 0) {
            s_vals[warp] = val;
            s_idxs[warp] = idx;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float best_val = s_vals[0];
        int best_idx = s_idxs[0];
        #pragma unroll
        for (int w = 1; w < kReduceWarps; ++w) {
            argmax_merge(best_val, best_idx, s_vals[w], s_idxs[w]);
        }
        s_best_tok = best_idx == INT_MAX ? kBlankId : best_idx;
    }
    __syncthreads();

    const int tok = s_best_tok;
    const bool emitted = (tok != kBlankId && tok != kUnkId);
    const int prev_tok = last_tok[t_parity];

    if (blockIdx.x == 0 && tid == 0) {
        if (emitted) {
            const int len = tokens[0];
            tokens[1 + len] = tok;
            tokens[0] = len + 1;
            last_tok[t_parity ^ 1] = tok;
        } else {
            last_tok[t_parity ^ 1] = prev_tok;
        }
    }

    if (!emitted || !update_decoder) {
        return;
    }

    compute_decoder_out_block(decoder, prev_tok, tok, decoder_out);
}

// Mirror the CPU preview policy. A tentative word never changes the RNN-T state.
// Once the decoder emits, its first token replaces the temporary value in tokens[1].
__global__ void preview_candidate(const float* scores, int* tokens, const uint8_t* lexical) {
    if (tokens[0] || tokens[1]) return;
    __shared__ float best[256], second[256];
    __shared__ int ids[256], candidate;
    int lane = threadIdx.x;
    for (int t = 0; t < 2; ++t) {
        auto row = scores + t * kVocab;
        float a = -INFINITY, b = -INFINITY;
        int id = 0;
        for (int i = 2 + lane; i < kVocab; i += 256) {
            if (row[i] > a) {
                b = a;
                a = row[i];
                id = i;
            } else b = fmaxf(row[i], b);
        }
        best[lane] = a;
        second[lane] = b;
        ids[lane] = id;
        __syncthreads();
        for (int step = 128; step; step /= 2) {
            if (lane < step) {
                int next = lane + step;
                second[lane] = fmaxf(fmaxf(second[lane], second[next]), fminf(best[lane], best[next]));
                argmax_merge(best[lane], ids[lane], best[next], ids[next]);
            }
            __syncthreads();
        }
        if (!lane) {
            int top = best[0] - second[0] >= 3.f && ids[0] != kUnkId ? ids[0] : 0;
            if (!t) candidate = top;
            else if (top == candidate && lexical[top] && row[0] - best[0] <= 5.f) tokens[1] = top;
        }
        __syncthreads();
    }
}

}  // namespace decoder_detail

template<class T>
inline void decode(cudaStream_t stream, const Decoder<T>& decoder,
                   const float* encoder, int frames, int* tokens, float* scratch,
                   bool first = true, float* candidates = nullptr, const uint8_t* lexical = nullptr) {
    using namespace decoder_detail;

    float* decoder_out = scratch + kScratchDecoderOut;
    float* part_vals = scratch + kScratchPartVals;
    int* part_idxs = reinterpret_cast<int*>(scratch + kScratchPartIdxs);
    int* last_tok = reinterpret_cast<int*>(scratch + kScratchLastTok);

    if (first) init_decoder_kernel<<<kDecoderBlocks, kDecoderThreads, 0, stream>>>(
        decoder, tokens, last_tok, decoder_out);

    for (int t = 0; t < frames; ++t) {
        joiner_argmax_stage1_kernel<<<kJoinerBlocks, kJoinerThreads, 0, stream>>>(
            encoder + static_cast<size_t>(t) * kDim,
            decoder_out,
            decoder.output_linear_weight,
            decoder.output_linear_bias,
            part_vals,
            part_idxs, candidates && t >= 2 ? candidates + (t - 2) * kVocab : nullptr);

        const bool update_decoder = std::is_same_v<T, half> || t + 1 < frames;
        step_and_decode_kernel<<<update_decoder ? kDecoderBlocks : 1, kDecoderThreads, 0, stream>>>(
            decoder,
            part_vals,
            part_idxs,
            tokens,
            last_tok,
            decoder_out,
            t & 1,
            update_decoder);
    }
    if (candidates) preview_candidate<<<1, 256, 0, stream>>>(candidates, tokens, lexical);
}

}  // namespace xasr
