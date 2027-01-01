#pragma once

#include "qwen4_gdn_prefill.cuh"
#include "qwen4_hc_prefill.cuh"
#include "qwen4_int8_prefill.cuh"
#include "qwen4_moe_prefetch.cuh"
#include "qwen4_ple_table.cuh"

namespace qwen4 {

using fp16 = __half;
using qwen4_kv::QsaRopePos;


// ============================================================================
// HyperConnection (GatedResidual) kernels
// ============================================================================

__global__ void expand_streams_kernel(
    const fp16* __restrict__ embed_table,
    const uint32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ prev_tokens,
    float* __restrict__ streams, // [T, HC, H]
    int HC, int H,
    const uint8_t* __restrict__ embed_q = nullptr,
    const fp16* __restrict__ embed_scales = nullptr
) {
    int t = blockIdx.x;
    int32_t id = static_cast<int32_t>(token_ids[t]);
    uint32_t tid = id < 0 ? prev_tokens[~id] : static_cast<uint32_t>(id);
    float* dst = streams + static_cast<size_t>(t) * HC * H;
    if (embed_scales) {
        const uint8_t* src_q = embed_q + static_cast<size_t>(tid) * H;
        const float s = __half2float(embed_scales[tid]);
        for (int d = threadIdx.x; d < H; d += blockDim.x) {
            float v = __half2float(fitq::dequant_int8row(src_q[d], s));
            for (int h = 0; h < HC; ++h) {
                dst[static_cast<size_t>(h) * H + d] = v;
            }
        }
        return;
    }
    const fp16* src = embed_table + static_cast<size_t>(tid) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = __half2float(src[d]);
        for (int h = 0; h < HC; ++h) {
            dst[static_cast<size_t>(h) * H + d] = v;
        }
    }
}

__global__ void streams_f32_to_f16_kernel(
    const float* __restrict__ src,
    fp16* __restrict__ dst,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// Packs [T, H] fp16 sublayer_in into [T, num_taps * H] bf16 at slot `tap_slot` (H % 8 == 0, 16B-aligned).
__global__ void fp16_to_bf16_strided_pack_kernel(
    const fp16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int T,
    int H,
    int num_taps,
    int tap_slot
) {
    const size_t h_vecs = static_cast<size_t>(H >> 3);
    const size_t total_vecs = static_cast<size_t>(T) * h_vecs;
    const size_t dst_stride_vecs = static_cast<size_t>(num_taps) * h_vecs;
    const size_t tap_off_vecs = static_cast<size_t>(tap_slot) * h_vecs;
    const uint4* __restrict__ src_v = reinterpret_cast<const uint4*>(src);
    uint4* __restrict__ dst_v = reinterpret_cast<uint4*>(dst);
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total_vecs;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t t = idx / h_vecs;
        const size_t hv = idx - t * h_vecs;
        uint4 in_v = src_v[idx];
        const __half2* h2 = reinterpret_cast<const __half2*>(&in_v);
        uint4 out_v;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            b2[k] = __float22bfloat162_rn(__half22float2(h2[k]));
        }
        dst_v[t * dst_stride_vecs + tap_off_vecs + hv] = out_v;
    }
}

__global__ void gather_streams_kernel(
    const float* __restrict__ streams, // [T, HC, H]
    const uint32_t* __restrict__ indices, // [NS]
    float* __restrict__ out, // [NS, HC, H]
    int total_dim // HC * H
) {
    int s = blockIdx.x;
    int row = static_cast<int>(indices[s]);
    const float* src = streams + static_cast<size_t>(row) * total_dim;
    float* dst = out + static_cast<size_t>(s) * total_dim;
    for (int i = threadIdx.x; i < total_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__device__ __forceinline__ float hc_dot_vec8_unpacked(
    float4 x0, float4 x1, float2 f0, float2 f1, float2 f2, float2 f3
) {
    float acc = fmaf(x0.x, f0.x, 0.0f);
    acc = fmaf(x0.y, f0.y, acc);
    acc = fmaf(x0.z, f1.x, acc);
    acc = fmaf(x0.w, f1.y, acc);
    acc = fmaf(x1.x, f2.x, acc);
    acc = fmaf(x1.y, f2.y, acc);
    acc = fmaf(x1.z, f3.x, acc);
    acc = fmaf(x1.w, f3.y, acc);
    return acc;
}

__device__ __forceinline__ float hc_dot_vec8_u4(float4 x0, float4 x1, uint4 w) {
    const __half2* hw = reinterpret_cast<const __half2*>(&w);
    return hc_dot_vec8_unpacked(
        x0, x1,
        __half22float2(hw[0]), __half22float2(hw[1]),
        __half22float2(hw[2]), __half22float2(hw[3]));
}

// Grouped RMSNorm over [T, HC, H] with zero-init (1 + w) weight.
__global__ void gr_norm_kernel(
    const float* __restrict__ streams, // [T, HC, H]
    const fp16* __restrict__ norm_w,   // [HC * H]
    float* __restrict__ normed_f32,    // [T, HC, H]
    fp16* __restrict__ normed_f16,     // [T, HC * H]
    int HC, int H, float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    size_t row_off = (static_cast<size_t>(t) * HC + h) * H;
    const float* x = streams + row_off;
    const fp16* w = norm_w + static_cast<size_t>(h) * H;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float v = x[d];
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sums[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) sums[wid] = sq;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? sums[threadIdx.x] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);
    __syncthreads();

    float inv = inv_rms;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float y = x[d] * inv * (1.0f + __half2float(w[d]));
        normed_f32[row_off + d] = y;
        normed_f16[row_off + d] = __float2half(y);
    }
}

// Single-pass vectorized grouped RMSNorm for (H & 3) == 0 && H <= 2048 (blockDim.x = 512).
__global__ void gr_norm_vec4_kernel(
    const float* __restrict__ streams, // [T, HC, H]
    const fp16* __restrict__ norm_w,   // [HC * H]
    float* __restrict__ normed_f32,    // [T, HC, H]
    int HC, int H, float eps
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int vec_h = H >> 2;
    const size_t row_off = (static_cast<size_t>(t) * HC + h) * H;

    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float sq = 0.0f;
    if (tid < vec_h) {
        v = reinterpret_cast<const float4*>(streams + row_off)[tid];
        sq = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sums[16];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    if (lane == 0) sums[wid] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (wid == 0) {
        float tot = warp_reduce_sum(lane < 16 ? sums[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    if (tid < vec_h) {
        const float inv = inv_rms;
        const uint2 wv = reinterpret_cast<const uint2*>(norm_w + static_cast<size_t>(h) * H)[tid];
        const __half2* hw = reinterpret_cast<const __half2*>(&wv);
        float2 fw0 = __half22float2(hw[0]);
        float2 fw1 = __half22float2(hw[1]);
        float4 y = make_float4(
            v.x * inv * (1.0f + fw0.x),
            v.y * inv * (1.0f + fw0.y),
            v.z * inv * (1.0f + fw1.x),
            v.w * inv * (1.0f + fw1.y)
        );
        reinterpret_cast<float4*>(normed_f32 + row_off)[tid] = y;
    }
}

// Fused low-rank down projection + SiLU(/HC) and optional post-injection gate in FP32.
// Grid: (RANK + (do_inject ? HC : 0), ceil(T / MT)), Block: 128. Requires (flat_dim & 7) == 0.
template<int MT>
__global__ void gr_down_silu_inject_kernel(
    const float* __restrict__ normed_f32, // [T, flat_dim]
    const fp16* __restrict__ down_w,      // [RANK, flat_dim]
    const fp16* __restrict__ inject_w,    // [HC, flat_dim] or nullptr
    float* __restrict__ tmp_f32,          // [T, RANK]
    float* __restrict__ post,             // [T, HC] or nullptr
    int T, int RANK, int HC, int flat_dim
) {
    constexpr int BLOCK = 128;
    constexpr int NUM_WARPS = BLOCK / 32;
    const int row = blockIdx.x;
    const int t0 = blockIdx.y * MT;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const bool is_inject = (row >= RANK);
    const fp16* wr = is_inject
        ? (inject_w + static_cast<size_t>(row - RANK) * flat_dim)
        : (down_w + static_cast<size_t>(row) * flat_dim);
    const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
    const int vec_k = flat_dim >> 3;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int i = tid; i < vec_k; i += BLOCK) {
        const uint4 wv = wr4[i];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int t = t0 + m;
            if (MT == 1 || t < T) {
                const float4* xf4 = reinterpret_cast<const float4*>(normed_f32 + static_cast<size_t>(t) * flat_dim);
                acc[m] += hc_dot_vec8_u4(xf4[i * 2], xf4[i * 2 + 1], wv);
            }
        }
    }

    __shared__ float smem[MT][NUM_WARPS];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        const float inv_hc = 1.0f / static_cast<float>(HC);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int t = t0 + m;
            if (MT == 1 || t < T) {
                float v = warp_reduce_sum(lane < NUM_WARPS ? smem[m][lane] : 0.0f);
                if (lane == 0) {
                    float s = v * inv_hc;
                    if (is_inject) {
                        post[static_cast<size_t>(t) * HC + (row - RANK)] = 2.0f / (1.0f + expf(-s));
                    } else {
                        tmp_f32[static_cast<size_t>(t) * RANK + row] = s / (1.0f + expf(-s));
                    }
                }
            }
        }
    }
}

// Fused low-rank up projection (RANK == 256) + sigmoid-gated stream collapse into FP16 output.
// Grid: (ceil(H / (WARPS * D_PER_WARP)), ceil(T / MT)), Block: WARPS * 32.
template<int MT, int WARPS, int D_PER_WARP>
__global__ void gr_up_collapse_r256_kernel(
    const float* __restrict__ tmp_f32,    // [T, 256]
    const fp16* __restrict__ up_w,        // [HC * H, 256]
    const float* __restrict__ normed_f32, // [T, HC, H]
    fp16* __restrict__ out_mixed,         // [T, H]
    int T, int HC, int H
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int t0 = blockIdx.y * MT;
    const int d_base = (blockIdx.x * WARPS + wid) * D_PER_WARP;

    float4 tv[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        int t = t0 + m;
        if (MT == 1 || t < T) {
            const float4* tp = reinterpret_cast<const float4*>(tmp_f32 + static_cast<size_t>(t) * 256);
            tv[m][0] = tp[lane * 2];
            tv[m][1] = tp[lane * 2 + 1];
        }
    }

    const uint4* up4 = reinterpret_cast<const uint4*>(up_w);
    const float inv_hc = 1.0f / static_cast<float>(HC);

    #pragma unroll
    for (int di = 0; di < D_PER_WARP; ++di) {
        const int d = d_base + di;
        if (d >= H) break;

        if (HC == 4) {
            uint4 w0 = up4[(static_cast<size_t>(0 * H + d) << 5) + lane];
            uint4 w1 = up4[(static_cast<size_t>(1 * H + d) << 5) + lane];
            uint4 w2 = up4[(static_cast<size_t>(2 * H + d) << 5) + lane];
            uint4 w3 = up4[(static_cast<size_t>(3 * H + d) << 5) + lane];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int t = t0 + m;
                if (MT == 1 || t < T) {
                    float l0 = warp_reduce_sum(hc_dot_vec8_u4(tv[m][0], tv[m][1], w0));
                    float l1 = warp_reduce_sum(hc_dot_vec8_u4(tv[m][0], tv[m][1], w1));
                    float l2 = warp_reduce_sum(hc_dot_vec8_u4(tv[m][0], tv[m][1], w2));
                    float l3 = warp_reduce_sum(hc_dot_vec8_u4(tv[m][0], tv[m][1], w3));
                    if (lane == 0) {
                        size_t base = static_cast<size_t>(t) * 4 * H + d;
                        float g0 = 1.0f / (1.0f + expf(-l0));
                        float g1 = 1.0f / (1.0f + expf(-l1));
                        float g2 = 1.0f / (1.0f + expf(-l2));
                        float g3 = 1.0f / (1.0f + expf(-l3));
                        float sum = g0 * normed_f32[base]
                                  + g1 * normed_f32[base + H]
                                  + g2 * normed_f32[base + 2 * H]
                                  + g3 * normed_f32[base + 3 * H];
                        out_mixed[static_cast<size_t>(t) * H + d] = __float2half(sum * 0.25f);
                    }
                }
            }
        } else {
            float acc[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
            for (int h = 0; h < HC; ++h) {
                uint4 wh = up4[(static_cast<size_t>(h * H + d) << 5) + lane];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int t = t0 + m;
                    if (MT == 1 || t < T) {
                        float lh = warp_reduce_sum(hc_dot_vec8_u4(tv[m][0], tv[m][1], wh));
                        if (lane == 0) {
                            float gh = 1.0f / (1.0f + expf(-lh));
                            acc[m] += gh * normed_f32[(static_cast<size_t>(t) * HC + h) * H + d];
                        }
                    }
                }
            }
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int t = t0 + m;
                    if (MT == 1 || t < T) {
                        out_mixed[static_cast<size_t>(t) * H + d] = __float2half(acc[m] * inv_hc);
                    }
                }
            }
        }
    }
}

__global__ void gr_silu_div_kernel(fp16* __restrict__ x, int n, float inv_hc) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(x[i]) * inv_hc;
    x[i] = __float2half(v / (1.0f + expf(-v)));
}

__global__ void gr_collapse_kernel(
    const float* __restrict__ normed_f32, // [T, HC, H]
    const fp16* __restrict__ w_logits,    // [T, HC, H]
    fp16* __restrict__ mixed,             // [T, H]
    int T, int HC, int H
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * H;
    if (idx >= total) return;
    int t = static_cast<int>(idx / H);
    int d = static_cast<int>(idx % H);
    float acc = 0.0f;
    for (int h = 0; h < HC; ++h) {
        size_t pos = (static_cast<size_t>(t) * HC + h) * H + d;
        float g = 1.0f / (1.0f + expf(-__half2float(w_logits[pos])));
        acc += g * normed_f32[pos];
    }
    mixed[idx] = __float2half(acc / static_cast<float>(HC));
}

// Compute post[t, h] = 2 * sigmoid((normed_f16[t] . inject_w[h]) / HC)
__global__ void gr_inject_kernel(
    const fp16* __restrict__ normed_f16, // [T, HC * H]
    const fp16* __restrict__ inject_w,   // [HC, HC * H]
    float* __restrict__ post,            // [T, HC]
    int HC, int flat_dim
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    const fp16* x = normed_f16 + static_cast<size_t>(t) * flat_dim;
    const fp16* w = inject_w + static_cast<size_t>(h) * flat_dim;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
        dot += __half2float(x[i]) * __half2float(w[i]);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float sums[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) sums[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? sums[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) {
            float v = tot / static_cast<float>(HC);
            post[static_cast<size_t>(t) * HC + h] = 2.0f / (1.0f + expf(-v));
        }
    }
}

__device__ __forceinline__ float4 add_scaled(float4 v, float scale, float4 y) {
    return make_float4(fmaf(scale, y.x, v.x), fmaf(scale, y.y, v.y),
                       fmaf(scale, y.z, v.z), fmaf(scale, y.w, v.w));
}

// Complete a 32-way split-K output projection directly in the four residual streams.
__global__ void finish_attention_apply(
    const float* __restrict__ partial, const fp16* __restrict__ scale, float* __restrict__ streams,
    const float* __restrict__ post
) {
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.x * 128 + lane * 4;
    auto* dst = reinterpret_cast<float4*>(streams) + size_t(t) * 2048 + col / 4;
    float4 prev[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) prev[h] = dst[h * 512];
    const auto w = *reinterpret_cast<const exl3::Pack<fp16>*>(scale + col);
    const float* part = partial + (size_t(blockIdx.x) * gridDim.y + t) * 32 * 128 + lane * 4;
    float v[4] = {};
    exl3::reduce_ordered_f4<32, false>(part, 32, v);
    exl3::Pack<float> y;
    exl3::finish_column_group(v, w, y.v, lane, false);
    const auto result = make_float4(y.v[0], y.v[1], y.v[2], y.v[3]);
    #pragma unroll
    for (int h = 0; h < 4; ++h) dst[h * 512] = add_scaled(prev[h], post[t * 4 + h], result);
}

// Vectorized gr_apply across flattened [T, HC, H / 4] when (H & 3) == 0.
__global__ void gr_apply_vec4_kernel(
    float* __restrict__ streams,   // [T, HC, H]
    const float* __restrict__ y,   // [T, H]
    const float* __restrict__ post,// [T, HC]
    int T, int HC, int H
) {
    const int vec_h = H >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(T) * HC * vec_h;
    if (idx >= total) return;
    const int d4 = static_cast<int>(idx % vec_h);
    const size_t th = idx / vec_h;
    const int t = static_cast<int>(th / HC);
    const float p = post[th];
    const float4 yv = reinterpret_cast<const float4*>(y + static_cast<size_t>(t) * H)[d4];
    float4* sp = reinterpret_cast<float4*>(streams) + idx;
    *sp = add_scaled(*sp, p, yv);
}

// ============================================================================
// PLE (Per-Layer N-gram Embedding) kernels
// ============================================================================

__global__ void ple_dequant_kernel(
    const uint16_t* __restrict__ packed, // [T * num_heads, row_words]
    const fp16* __restrict__ head_bias,  // [num_heads, head_dim]
    fp16* __restrict__ out_emb,          // [T, num_heads * head_dim]
    int num_heads, int head_dim, int row_words, int bits_k
) {
    int row_idx = blockIdx.x; // 0 .. T * num_heads - 1
    int i = threadIdx.x;      // 0 .. head_dim - 1
    int head = row_idx % num_heads;
    const uint16_t* r = packed + static_cast<size_t>(row_idx) * row_words;
    float scale = __half2float(__ushort_as_half(r[0]));
    const uint16_t* stream = r + 1;
    const int words = row_words - 1;
    const uint32_t mask = (1u << bits_k) - 1u;

    auto read_sym = [&](int p) -> uint32_t {
        int bit = p * bits_k;
        int w0 = bit >> 4;
        int w1 = (w0 + 1 < words) ? (w0 + 1) : 0;
        uint32_t win = static_cast<uint32_t>(stream[w0]) | (static_cast<uint32_t>(stream[w1]) << 16);
        return (win >> (bit & 15)) & mask;
    };

    uint32_t state = 0;
    int steps = (15 + bits_k) / bits_k;
    for (int j = 0; j < steps; ++j) {
        int pos = i - j;
        if (pos < 0) pos += head_dim;
        state |= read_sym(pos) << (j * bits_k);
    }
    state &= 0xFFFFu;

    float decoded = __half2float(exl3::decode(static_cast<uint16_t>(state), 2));
    float val = decoded * scale + __half2float(head_bias[static_cast<size_t>(head) * head_dim + i]);
    out_emb[static_cast<size_t>(row_idx) * head_dim + i] = __float2half(val);
}

inline void launch_ple_decode(
    cudaStream_t stream,
    const uint16_t* ple_in,
    const NgramTable& ngram,
    fp16* out_emb,
    int T
) {
    if (T <= 0) return;
    if (ngram.is_bf16) {
        launch_ple_bf16_to_fp16(stream, ple_in, out_emb,
                                static_cast<size_t>(T) * ngram.num_heads * ngram.head_dim);
        return;
    }
    ple_dequant_kernel<<<T * ngram.num_heads, ngram.head_dim, 0, stream>>>(
        ple_in, ngram.head_bias.as<fp16>(), out_emb,
        ngram.num_heads, ngram.head_dim, ngram.row_words, ngram.bits_k);
    check_cuda(cudaGetLastError(), "ple_dequant_kernel");
}

// Read each weight row once for the whole verification round. A half-warp
// accumulates 16 interleaved FP32 sums in the same order for every row count.
template<int Rows>
__global__ void ple_project_2048_kernel(
    const fp16* __restrict__ emb, const fp16* __restrict__ key_w, const fp16* __restrict__ val_w,
    fp16* __restrict__ key, fp16* __restrict__ val, int rows
) {
    constexpr int H = 2048;
    constexpr int K = 4 * H;
    alignas(16) __shared__ fp16 x[Rows][H];
    const int tid = threadIdx.x;
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        auto* dst = reinterpret_cast<F16x8*>(x[r]);
        dst[tid] = r < rows ? reinterpret_cast<const F16x8*>(emb + r * H)[tid] : F16x8{};
    }
    __syncthreads();

    const int col = blockIdx.x * 16 + (tid >> 4);
    const int lane = tid & 15;
    const fp16* w = col < K ? key_w + col * H : val_w + (col - K) * H;
    float sums[Rows] = {};
    #pragma unroll 8
    for (int j = 0; j < H / 16; ++j) {
        const int i = 16 * j + lane;
        const float v = __half2float(w[i]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r) sums[r] += v * __half2float(x[r][i]);
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float v = half_warp_reduce_sum(sums[r], 0xffffffffu);
        if (lane == 0 && r < rows) {
            if (col < K) key[r * K + col] = __float2half(v);
            else val[r * H + col - K] = __float2half(v);
        }
    }
}

// Fused norm_key + norm_query + signed-sqrt gate * value + norm_conv.
// key_raw and normed_conv_out may alias because every thread finishes reading
// key_raw before the barriers preceding normed_conv_out stores.
__global__ void ple_norm_gate_kernel(
    const float* __restrict__ streams,     // [T, HC, H]
    const fp16* key_raw,                   // [T, HC, H]
    const fp16* __restrict__ value_raw,    // [T, H]
    const fp16* __restrict__ norm_key_w,   // [HC * H]
    const fp16* __restrict__ norm_query_w, // [HC * H]
    const fp16* __restrict__ norm_conv_w,  // [HC * H]
    float* __restrict__ gate_scalar_out,   // [T, HC]
    fp16* normed_conv_out,                 // [T, HC, H]
    int HC, int H, float eps, float gate_scale
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    size_t off = (static_cast<size_t>(t) * HC + h) * H;
    const float* qx = streams + off;
    const fp16* kx = key_raw + off;
    const fp16* vx = value_raw + static_cast<size_t>(t) * H;
    const fp16* nk = norm_key_w + static_cast<size_t>(h) * H;
    const fp16* nq = norm_query_w + static_cast<size_t>(h) * H;
    const fp16* nc = norm_conv_w + static_cast<size_t>(h) * H;

    float sq_k = 0.0f, sq_q = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float kv = __half2float(kx[d]);
        float qv = qx[d];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = warp_reduce_sum(sq_k);
    sq_q = warp_reduce_sum(sq_q);
    __shared__ float sk[8], sq[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) { sk[wid] = sq_k; sq[wid] = sq_q; }
    __syncthreads();
    __shared__ float inv_k, inv_q;
    if (wid == 0) {
        float tk = warp_reduce_sum(lane < 8 ? sk[lane] : 0.0f);
        float tq = warp_reduce_sum(lane < 8 ? sq[lane] : 0.0f);
        if (lane == 0) {
            inv_k = rsqrtf(tk / static_cast<float>(H) + eps);
            inv_q = rsqrtf(tq / static_cast<float>(H) + eps);
        }
    }
    __syncthreads();

    float dot = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float kn = __half2float(kx[d]) * inv_k * (1.0f + __half2float(nk[d]));
        float qn = qx[d] * inv_q * (1.0f + __half2float(nq[d]));
        dot += kn * qn;
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) sk[wid] = dot;
    __syncthreads();
    __shared__ float gate_val;
    if (wid == 0) {
        float gd = warp_reduce_sum(lane < 8 ? sk[lane] : 0.0f);
        if (lane == 0) {
            float g = gd * gate_scale;
            float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
            float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
            gate_val = 1.0f / (1.0f + expf(-ss));
        }
    }
    __syncthreads();

    float gv = gate_val;
    if (threadIdx.x == 0) {
        gate_scalar_out[static_cast<size_t>(t) * HC + h] = gv;
    }
    float sq_g = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float g_elem = __fmul_rn(gv, __half2float(vx[d]));
        sq_g += g_elem * g_elem;
    }
    sq_g = warp_reduce_sum(sq_g);
    if (lane == 0) sk[wid] = sq_g;
    __syncthreads();
    __shared__ float inv_g;
    if (wid == 0) {
        float tg = warp_reduce_sum(lane < 8 ? sk[lane] : 0.0f);
        if (lane == 0) inv_g = rsqrtf(tg / static_cast<float>(H) + eps);
    }
    __syncthreads();

    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float g_elem = __fmul_rn(gv, __half2float(vx[d]));
        float y = g_elem * inv_g * (1.0f + __half2float(nc[d]));
        normed_conv_out[off + d] = __float2half(y);
    }
}

// Dilated causal conv1d (k=4, dilation=3, state_len=9) + SiLU + add to streams.
constexpr int PLE_MAX_HISTORY = 16; // Covers the longest supported convolution history.

template <bool WriteState = true>
__global__ void ple_dilated_conv_add_kernel(
    float* __restrict__ streams,           // [T, CH]
    const float* __restrict__ gate_scalar, // [T, HC]
    const fp16* __restrict__ value_raw,    // [T, H]
    const fp16* __restrict__ normed_conv,  // [T, CH]
    const fp16* __restrict__ conv_w,       // [CH, 4]
    fp16* __restrict__ conv_state,         // [num_slots, CH, state_len]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int HC, int H, int ksize, int dilation
) {
    const int CH = HC * H;
    int s = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    int h = c / H;
    int d = c - h * H;
    int qs = static_cast<int>(query_starts[s]);
    int qe = static_cast<int>(query_starts[s + 1]);
    int q_len = qe - qs;
    // Only the first tile reads the previous state. It can commit the next
    // state while later tiles read all their taps from normed_conv.
    const int span = max(PLE_MAX_HISTORY, (q_len - 1) / static_cast<int>(gridDim.z) + 1);
    const int begin = blockIdx.z * span;
    if (begin >= q_len) return;
    const int end = min(q_len, begin + span);
    int slot = seq_slots[s];
    bool reset = seq_resets[s] != 0;
    int state_len = (ksize - 1) * dilation; // 9

    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;
    float old_st[PLE_MAX_HISTORY];
    if (begin == 0) {
        for (int j = 0; j < state_len; ++j) {
            old_st[j] = reset ? 0.0f : __half2float(st[j]);
        }
    }
    float w[8];
    for (int k = 0; k < ksize; ++k) {
        w[k] = __half2float(conv_w[static_cast<size_t>(c) * ksize + k]);
    }

    auto read_val = [&](int idx) -> float {
        if (idx < 0) return old_st[state_len + idx];
        return __half2float(normed_conv[static_cast<size_t>(qs + idx) * CH + c]);
    };

    for (int t = begin; t < end; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < ksize; ++k) {
            int idx = t - (ksize - 1 - k) * dilation;
            acc += w[k] * read_val(idx);
        }
        float conv_out = acc / (1.0f + expf(-acc));
        size_t tok = static_cast<size_t>(qs + t);
        size_t pos = tok * CH + c;
        float g_elem = __fmul_rn(gate_scalar[tok * HC + h], __half2float(value_raw[tok * H + d]));
        streams[pos] = __fadd_rn(streams[pos], __fadd_rn(g_elem, conv_out));
    }

    if (WriteState && begin == 0) {
        for (int j = 0; j < state_len; ++j) {
            int idx = q_len - state_len + j;
            st[j] = __float2half(read_val(idx));
        }
    }
}

// ============================================================================
// GatedDeltaNet (Linear Attention) kernels
// ============================================================================

// Fused in_proj_b + in_proj_a + sigmoid(b) + -softplus(a + dt_bias) * exp(A_log)
__global__ void gdn_ba_gate_kernel(
    const fp16* __restrict__ x,       // [T, H]
    const fp16* __restrict__ w_b,     // [NV, H]
    const fp16* __restrict__ w_a,     // [NV, H]
    const fp16* __restrict__ dt_bias, // [NV]
    const fp16* __restrict__ a_log,   // [NV]
    float* __restrict__ out_beta,     // [T, NV]
    float* __restrict__ out_g,        // [T, NV]
    int H, int NV
) {
    int t = blockIdx.x;
    int hv = blockIdx.y;
    const fp16* xr = x + static_cast<size_t>(t) * H;
    const fp16* br = w_b + static_cast<size_t>(hv) * H;
    const fp16* ar = w_a + static_cast<size_t>(hv) * H;

    float db = 0.0f, da = 0.0f;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        float xv = __half2float(xr[d]);
        db += xv * __half2float(br[d]);
        da += xv * __half2float(ar[d]);
    }
    db = warp_reduce_sum(db);
    da = warp_reduce_sum(da);
    __shared__ float sb[8], sa[8];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) { sb[wid] = db; sa[wid] = da; }
    __syncthreads();
    if (wid == 0) {
        float tb = warp_reduce_sum(lane < 8 ? sb[lane] : 0.0f);
        float ta = warp_reduce_sum(lane < 8 ? sa[lane] : 0.0f);
        if (lane == 0) {
            float beta = 1.0f / (1.0f + expf(-tb));
            float x_sp = ta + __half2float(dt_bias[hv]);
            float sp = x_sp > 20.0f ? x_sp : log1pf(expf(x_sp));
            float g = -sp * expf(__half2float(a_log[hv]));
            out_beta[static_cast<size_t>(t) * NV + hv] = beta;
            out_g[static_cast<size_t>(t) * NV + hv] = g;
        }
    }
}

// Single-CTA split gate dot product (Block: 256).
// Keeps exact FP32 reduction order identical to gdn_ba_gate_kernel across T = 1..8.
__device__ __forceinline__ void gdn_ba_gate_split_cta(
    const fp16* __restrict__ x, const fp16* __restrict__ w_b, const fp16* __restrict__ w_a,
    const fp16* __restrict__ dt_bias, const fp16* __restrict__ a_log,
    float* __restrict__ out_beta, float* __restrict__ out_g, int H, int NV, int row, int t
) {
    const bool is_a = (row >= NV);
    const int hv = is_a ? (row - NV) : row;
    const fp16* xr = x + static_cast<size_t>(t) * H;
    const fp16* wr = (is_a ? w_a : w_b) + static_cast<size_t>(hv) * H;

    float acc = 0.0f;
    for (int d = threadIdx.x; d < H; d += 256) {
        acc += __half2float(xr[d]) * __half2float(wr[d]);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        const float v = warp_reduce_sum(lane < 8 ? sm[lane] : 0.0f);
        if (lane == 0) {
            if (is_a) {
                const float x_sp = v + __half2float(dt_bias[hv]);
                const float sp = x_sp > 20.0f ? x_sp : log1pf(expf(x_sp));
                out_g[static_cast<size_t>(t) * NV + hv] = -sp * expf(__half2float(a_log[hv]));
            } else {
                out_beta[static_cast<size_t>(t) * NV + hv] = 1.0f / (1.0f + expf(-v));
            }
        }
    }
}

__global__ void gdn_ba_gate_split_kernel(
    const fp16* __restrict__ x, const fp16* __restrict__ w_b, const fp16* __restrict__ w_a,
    const fp16* __restrict__ dt_bias, const fp16* __restrict__ a_log,
    float* __restrict__ out_beta, float* __restrict__ out_g, int H, int NV
) {
    gdn_ba_gate_split_cta(x, w_b, w_a, dt_bias, a_log, out_beta, out_g, H, NV,
                          static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y));
}

// Fused SM 8.0+ Tensor Core (m16n8k16 FP16->FP32) dual-projection gate for long prompts.
// Computes both in_proj_b and in_proj_a in one pass over x, splitting K across 8 warps
// with no cross-warp barriers inside the K loop. Requires (H & 15) == 0 and 4-byte aligned inputs.
template <int MT_TILES>
__global__ void gdn_ba_gate_mma_kernel(
    const fp16* __restrict__ x,       // [T, H]
    const fp16* __restrict__ w_b,     // [NV, H]
    const fp16* __restrict__ w_a,     // [NV, H]
    const fp16* __restrict__ dt_bias, // [NV]
    const fp16* __restrict__ a_log,   // [NV]
    float* __restrict__ out_beta,     // [T, NV]
    float* __restrict__ out_g,        // [T, NV]
    int T, int H, int NV
) {
#if defined(__HIP_PLATFORM_AMD__)
    // Native RDNA 3.5 wave32 16x16x16 WMMA dual-projection gate.
    // Stages coalesced [BM, BK] tiles of x in LDS (XOR-swizzled for conflict-free
    // WMMA A loads) to avoid 4 KiB power-of-2 row-stride cache thrashing, while
    // keeping KW=8 split-K order + mma_exact bit-exact with the reference path.
    constexpr int BM = MT_TILES * 16;
    constexpr int NH_TILE = 16;
    constexpr int BK = (MT_TILES == 1) ? 1024 : 512;
    constexpr int KW = 8;
    const int h0 = static_cast<int>(blockIdx.x) * NH_TILE;
    const int t0 = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y) * BM;
    const int tid = threadIdx.x;
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int r16 = lane & 15;

    auto swiz8 = [](int r, int c) { return c ^ ((r & 7) << 3); };

    alignas(16) __shared__ union {
        fp16 x[BM][BK];             // 32 KiB (2 CTAs/CU)
        float red[KW][BM][NH_TILE]; // 8 KiB (MT=1) or 16 KiB (MT=2)
    } smem;

    amd_wmma::F32x8 acc_b[MT_TILES];
    amd_wmma::F32x8 acc_a[MT_TILES];
    #pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
        acc_b[mt] = {};
        acc_a[mt] = {};
    }

    const int hv_lane = h0 + r16;
    const bool valid_h = (hv_lane < NV);
    const fp16* br = valid_h ? (w_b + static_cast<size_t>(hv_lane) * H) : nullptr;
    const fp16* ar = valid_h ? (w_a + static_cast<size_t>(hv_lane) * H) : nullptr;

    constexpr int U4_PER_ROW = BK / 8;
    constexpr int TOTAL_U4 = BM * U4_PER_ROW;
    const amd_wmma::F16x16 zero_f16 = {};

    for (int k_blk = 0; k_blk < H; k_blk += BK) {
        #pragma unroll 1
        for (int idx = tid; idx < TOTAL_U4; idx += 256) {
            const int r = idx / U4_PER_ROW;
            const int c8 = (idx % U4_PER_ROW) * 8;
            const int row = t0 + r;
            *reinterpret_cast<uint4*>(&smem.x[r][swiz8(r, c8)]) =
                (row < T && k_blk + c8 < H)
                    ? *reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * H + k_blk + c8)
                    : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        #pragma unroll 1
        for (int ks = 0; ks < BK; ks += KW * 16) {
            const int k_local = ks + kw * 16;
            const int k0 = k_blk + k_local;
            if (k0 < H) {
                const int sc0 = swiz8(r16, k_local);
                const int sc1 = swiz8(r16, k_local + 8);
                amd_wmma::F16x16 ax[MT_TILES];
                #pragma unroll
                for (int mt = 0; mt < MT_TILES; ++mt) {
                    const int xr = mt * 16 + r16;
                    ax[mt] = amd_wmma::load_f16(&smem.x[xr][sc0], &smem.x[xr][sc1]);
                }

                const amd_wmma::F16x16 bb = valid_h ? amd_wmma::load_f16_32b(br + k0) : zero_f16;
                #pragma unroll
                for (int mt = 0; mt < MT_TILES; ++mt) {
                    acc_b[mt] = amd_wmma::mma_exact(ax[mt], bb, acc_b[mt]);
                }

                const amd_wmma::F16x16 ba = valid_h ? amd_wmma::load_f16_32b(ar + k0) : zero_f16;
                #pragma unroll
                for (int mt = 0; mt < MT_TILES; ++mt) {
                    acc_a[mt] = amd_wmma::mma_exact(ax[mt], ba, acc_a[mt]);
                }
            }
        }
        __syncthreads();
    }

    const int col_local = amd_wmma::acc_col(lane);
    constexpr int TOTAL = BM * NH_TILE;

    #pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.red[kw][mt * 16 + amd_wmma::acc_row(lane, i)][col_local] = acc_b[mt][i];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < TOTAL; idx += KW * 32) {
        const int m = idx >> 4;
        const int n = idx & 15;
        const int t = t0 + m;
        const int hv = h0 + n;
        if (t < T && hv < NV) {
            float sb = 0.0f;
            #pragma unroll
            for (int w = 0; w < KW; ++w) sb += smem.red[w][m][n];
            out_beta[static_cast<size_t>(t) * NV + hv] = 1.0f / (1.0f + expf(-sb));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            smem.red[kw][mt * 16 + amd_wmma::acc_row(lane, i)][col_local] = acc_a[mt][i];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < TOTAL; idx += KW * 32) {
        const int m = idx >> 4;
        const int n = idx & 15;
        const int t = t0 + m;
        const int hv = h0 + n;
        if (t < T && hv < NV) {
            float sa = 0.0f;
            #pragma unroll
            for (int w = 0; w < KW; ++w) sa += smem.red[w][m][n];
            const float x_sp = sa + __half2float(dt_bias[hv]);
            const float sp = x_sp > 20.0f ? x_sp : log1pf(expf(x_sp));
            out_g[static_cast<size_t>(t) * NV + hv] = -sp * expf(__half2float(a_log[hv]));
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = MT_TILES * 16;
    constexpr int NH_TILE = 8;
    constexpr int KW = 8;
    const int t0 = blockIdx.x * BM;
    const int h0 = blockIdx.y * NH_TILE;
    const int tid = threadIdx.x;
    const int kw = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int gtid = lane & 3;

    float acc_b[MT_TILES][4];
    float acc_a[MT_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_b[mt][j] = 0.0f;
            acc_a[mt][j] = 0.0f;
        }
    }

    const fp16* xr[MT_TILES * 2];
    bool vr[MT_TILES * 2];
    #pragma unroll
    for (int r = 0; r < MT_TILES * 2; ++r) {
        const int row = t0 + r * 8 + gid;
        vr[r] = (row < T);
        xr[r] = vr[r] ? (x + static_cast<size_t>(row) * H) : nullptr;
    }

    const int hv_lane = h0 + gid;
    const bool valid_h = (hv_lane < NV);
    const fp16* br = valid_h ? (w_b + static_cast<size_t>(hv_lane) * H) : nullptr;
    const fp16* ar = valid_h ? (w_a + static_cast<size_t>(hv_lane) * H) : nullptr;

    for (int k0 = kw * 16; k0 < H; k0 += KW * 16) {
        const int off0 = k0 + gtid * 2;
        const int off1 = off0 + 8;

        uint32_t ax[MT_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < MT_TILES; ++mt) {
            ax[mt][0] = vr[mt * 2]     ? *reinterpret_cast<const uint32_t*>(xr[mt * 2] + off0)     : 0u;
            ax[mt][2] = vr[mt * 2]     ? *reinterpret_cast<const uint32_t*>(xr[mt * 2] + off1)     : 0u;
            ax[mt][1] = vr[mt * 2 + 1] ? *reinterpret_cast<const uint32_t*>(xr[mt * 2 + 1] + off0) : 0u;
            ax[mt][3] = vr[mt * 2 + 1] ? *reinterpret_cast<const uint32_t*>(xr[mt * 2 + 1] + off1) : 0u;
        }

        const uint32_t bb0 = valid_h ? *reinterpret_cast<const uint32_t*>(br + off0) : 0u;
        const uint32_t bb1 = valid_h ? *reinterpret_cast<const uint32_t*>(br + off1) : 0u;
        #pragma unroll
        for (int mt = 0; mt < MT_TILES; ++mt) {
            mma_m16n8k16_f16(
                acc_b[mt][0], acc_b[mt][1], acc_b[mt][2], acc_b[mt][3],
                ax[mt][0], ax[mt][1], ax[mt][2], ax[mt][3], bb0, bb1);
        }

        const uint32_t ba0 = valid_h ? *reinterpret_cast<const uint32_t*>(ar + off0) : 0u;
        const uint32_t ba1 = valid_h ? *reinterpret_cast<const uint32_t*>(ar + off1) : 0u;
        #pragma unroll
        for (int mt = 0; mt < MT_TILES; ++mt) {
            mma_m16n8k16_f16(
                acc_a[mt][0], acc_a[mt][1], acc_a[mt][2], acc_a[mt][3],
                ax[mt][0], ax[mt][1], ax[mt][2], ax[mt][3], ba0, ba1);
        }
    }

    __shared__ float sh_b[KW][BM][NH_TILE];
    __shared__ float sh_a[KW][BM][NH_TILE];
    #pragma unroll
    for (int mt = 0; mt < MT_TILES; ++mt) {
        const int r0 = mt * 16 + gid;
        const int c0 = gtid * 2;
        sh_b[kw][r0][c0]         = acc_b[mt][0];
        sh_b[kw][r0][c0 + 1]     = acc_b[mt][1];
        sh_b[kw][r0 + 8][c0]     = acc_b[mt][2];
        sh_b[kw][r0 + 8][c0 + 1] = acc_b[mt][3];
        sh_a[kw][r0][c0]         = acc_a[mt][0];
        sh_a[kw][r0][c0 + 1]     = acc_a[mt][1];
        sh_a[kw][r0 + 8][c0]     = acc_a[mt][2];
        sh_a[kw][r0 + 8][c0 + 1] = acc_a[mt][3];
    }
    __syncthreads();

    constexpr int TOTAL = BM * NH_TILE;
    for (int idx = tid; idx < TOTAL; idx += KW * 32) {
        const int m = idx >> 3;
        const int n = idx & 7;
        const int t = t0 + m;
        const int hv = h0 + n;
        if (t < T && hv < NV) {
            float sb = 0.0f;
            float sa = 0.0f;
            #pragma unroll
            for (int w = 0; w < KW; ++w) {
                sb += sh_b[w][m][n];
                sa += sh_a[w][m][n];
            }
            const float beta = 1.0f / (1.0f + expf(-sb));
            const float x_sp = sa + __half2float(dt_bias[hv]);
            const float sp = x_sp > 20.0f ? x_sp : log1pf(expf(x_sp));
            out_beta[static_cast<size_t>(t) * NV + hv] = beta;
            out_g[static_cast<size_t>(t) * NV + hv] = -sp * expf(__half2float(a_log[hv]));
        }
    }
#else
    (void)x; (void)w_b; (void)w_a; (void)dt_bias; (void)a_log;
    (void)out_beta; (void)out_g; (void)T; (void)H; (void)NV;
    __trap();
#endif
}

inline bool gdn_ba_gate_mma_supported() {
    static const bool supported = []() {
        cudaFuncAttributes attr{};
        check_cuda(cudaFuncGetAttributes(&attr, gdn_ba_gate_mma_kernel<1>),
                   "gdn_ba_gate_mma_kernel attributes");
        return (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
    }();
    return supported;
}

inline void launch_gdn_ba_gate(
    cudaStream_t stream,
    const fp16* x,
    const fp16* w_b,
    const fp16* w_a,
    const fp16* dt_bias,
    const fp16* a_log,
    float* out_beta,
    float* out_g,
    int T, int H, int NV
) {
    if (T <= 0 || NV <= 0) return;
    if (T <= 8) {
        gdn_ba_gate_split_kernel<<<dim3(2 * NV, T), 256, 0, stream>>>(
            x, w_b, w_a, dt_bias, a_log, out_beta, out_g, H, NV);
        check_cuda(cudaGetLastError(), "gdn_ba_gate_split_kernel");
        return;
    }
#if defined(__HIP_PLATFORM_AMD__)
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_b) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_a) & 15) == 0);
    // Keep the original reduction order on short prompts, where MMA saves little time.
    if (T >= 128 && (H & 15) == 0 && aligned && gdn_ba_gate_mma_supported()) {
        const int n_blocks = (NV + 15) / 16;
        const int m_blocks = (T + 15) / 16;
        const dim3 grid(n_blocks, std::min(m_blocks, 65535), (m_blocks + 65534) / 65535);
        gdn_ba_gate_mma_kernel<1><<<grid, 256, 0, stream>>>(
            x, w_b, w_a, dt_bias, a_log, out_beta, out_g, T, H, NV);
        check_cuda(cudaGetLastError(), "gdn_ba_gate_mma_kernel<1>");
        return;
    }
#else
    const bool aligned4 =
        ((reinterpret_cast<uintptr_t>(x) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_b) & 3) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_a) & 3) == 0);
    // Keep the original reduction order on short prompts, where MMA saves little time.
    if (T >= 128 && (H & 15) == 0 && aligned4 && gdn_ba_gate_mma_supported()) {
        const int n_blocks = (NV + 7) / 8;
        if (T >= 512) {
            gdn_ba_gate_mma_kernel<2><<<dim3((T + 31) / 32, n_blocks), 256, 0, stream>>>(
                x, w_b, w_a, dt_bias, a_log, out_beta, out_g, T, H, NV);
            check_cuda(cudaGetLastError(), "gdn_ba_gate_mma_kernel<2>");
        } else {
            gdn_ba_gate_mma_kernel<1><<<dim3((T + 15) / 16, n_blocks), 256, 0, stream>>>(
                x, w_b, w_a, dt_bias, a_log, out_beta, out_g, T, H, NV);
            check_cuda(cudaGetLastError(), "gdn_ba_gate_mma_kernel<1>");
        }
        return;
    }
#endif
    gdn_ba_gate_kernel<<<dim3(T, NV), 256, 0, stream>>>(
        x, w_b, w_a, dt_bias, a_log, out_beta, out_g, H, NV);
    check_cuda(cudaGetLastError(), "gdn_ba_gate_kernel");
}

// Register-only ksize=4 causal depthwise conv1d + SiLU for one (seq, channel).
// Preserves exact FP32 FMA order while avoiding dynamic local memory arrays.
template <bool WriteState>
__device__ __forceinline__ void gdn_conv1d_silu_k4_channel(
    const fp16* __restrict__ qkv_in, const fp16* __restrict__ conv_w,
    fp16* __restrict__ qkv_out, fp16* __restrict__ conv_state,
    const uint32_t* __restrict__ query_starts, const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets, int s, int c, int CH
) {
    if (c >= CH) return;
    const int qs = static_cast<int>(query_starts[s]);
    const int q_len = static_cast<int>(query_starts[s + 1]) - qs;
    const int slot = seq_slots[s];
    const bool reset = seq_resets[s] != 0;

    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * 3;
    float s0 = reset ? 0.0f : __half2float(st[0]);
    float s1 = reset ? 0.0f : __half2float(st[1]);
    float s2 = reset ? 0.0f : __half2float(st[2]);
    const fp16* cw = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = __half2float(cw[0]), w1 = __half2float(cw[1]);
    const float w2 = __half2float(cw[2]), w3 = __half2float(cw[3]);

    for (int t = 0; t < q_len; ++t) {
        const size_t pos = static_cast<size_t>(qs + t) * CH + c;
        const float x = __half2float(qkv_in[pos]);
        float acc = fmaf(w0, s0, 0.0f);
        acc = fmaf(w1, s1, acc);
        acc = fmaf(w2, s2, acc);
        acc = fmaf(w3, x, acc);
        qkv_out[pos] = __float2half(acc / (1.0f + expf(-acc)));
        s0 = s1; s1 = s2; s2 = x;
    }
    if constexpr (WriteState) {
        st[0] = __float2half(s0);
        st[1] = __float2half(s1);
        st[2] = __float2half(s2);
    }
}

template <bool WriteState = true>
__global__ void gdn_conv1d_silu_kernel(
    const fp16* __restrict__ qkv_in, // [T, CH]
    const fp16* __restrict__ conv_w, // [CH, ksize]
    fp16* __restrict__ qkv_out,      // [T, CH]
    fp16* __restrict__ conv_state,   // [num_slots, CH, state_len]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int CH, int ksize
) {
    int s = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (ksize == 4) {
        gdn_conv1d_silu_k4_channel<WriteState>(
            qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets, s, c, CH);
        return;
    }
    if (c >= CH) return;

    int qs = static_cast<int>(query_starts[s]);
    int qe = static_cast<int>(query_starts[s + 1]);
    int q_len = qe - qs;
    int slot = seq_slots[s];
    bool reset = seq_resets[s] != 0;
    int state_len = ksize - 1;

    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;
    float old_st[8];
    for (int j = 0; j < state_len; ++j) {
        old_st[j] = reset ? 0.0f : __half2float(st[j]);
    }
    float w[8];
    for (int k = 0; k < ksize; ++k) {
        w[k] = __half2float(conv_w[static_cast<size_t>(c) * ksize + k]);
    }

    auto read_val = [&](int idx) -> float {
        if (idx < 0) return old_st[state_len + idx];
        return __half2float(qkv_in[static_cast<size_t>(qs + idx) * CH + c]);
    };

    for (int t = 0; t < q_len; ++t) {
        float acc = 0.0f;
        for (int k = 0; k < ksize; ++k) {
            acc += w[k] * read_val(t - (ksize - 1 - k));
        }
        float y = acc / (1.0f + expf(-acc));
        qkv_out[static_cast<size_t>(qs + t) * CH + c] = __float2half(y);
    }

    if constexpr (WriteState) {
        for (int j = 0; j < state_len; ++j) {
            int idx = q_len - state_len + j;
            st[j] = __float2half(read_val(idx));
        }
    }
}

// Single-grid small-batch (T <= 8, ksize == 4) kernel running conv1d+SiLU CTAs
// and split b/a gate CTAs concurrently without local memory stack frames.
template <bool WriteState>
__global__ void gdn_ba_gate_conv1d_k4_kernel(
    const fp16* __restrict__ x, const fp16* __restrict__ w_b, const fp16* __restrict__ w_a,
    const fp16* __restrict__ dt_bias, const fp16* __restrict__ a_log,
    float* __restrict__ out_beta, float* __restrict__ out_g,
    const fp16* __restrict__ qkv_in, const fp16* __restrict__ conv_w,
    fp16* __restrict__ qkv_out, fp16* __restrict__ conv_state,
    const uint32_t* __restrict__ query_starts, const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int H, int NV, int CH, int conv_c_blocks, int conv_blocks
) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < conv_blocks) {
        const int s = bid / conv_c_blocks;
        const int cb = bid - s * conv_c_blocks;
        gdn_conv1d_silu_k4_channel<WriteState>(
            qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets,
            s, cb * 256 + static_cast<int>(threadIdx.x), CH);
    } else {
        const int gid = bid - conv_blocks;
        const int two_nv = 2 * NV;
        const int t = gid / two_nv;
        gdn_ba_gate_split_cta(x, w_b, w_a, dt_bias, a_log, out_beta, out_g, H, NV, gid - t * two_nv, t);
    }
}

inline void launch_gdn_ba_gate_conv1d(
    cudaStream_t stream,
    const fp16* x, const fp16* w_b, const fp16* w_a, const fp16* dt_bias, const fp16* a_log,
    float* out_beta, float* out_g,
    const fp16* qkv_in, const fp16* conv_w, fp16* qkv_out, fp16* conv_state,
    const uint32_t* query_starts, const int32_t* seq_slots, const uint8_t* seq_resets,
    int T, int num_seqs, int H, int NV, int CH, int ksize, bool write_state, bool use_prefill_conv
) {
    if (T <= 0) return;
    if ((T <= 8 || !write_state) && ksize == 4 && num_seqs > 0 && CH > 0 && NV > 0) {
        const int conv_c_blocks = (CH + 255) / 256;
        const int conv_blocks = num_seqs * conv_c_blocks;
        auto kernel = write_state ? gdn_ba_gate_conv1d_k4_kernel<true> : gdn_ba_gate_conv1d_k4_kernel<false>;
        kernel<<<conv_blocks + 2 * NV * T, 256, 0, stream>>>(
            x, w_b, w_a, dt_bias, a_log, out_beta, out_g,
            qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets,
            H, NV, CH, conv_c_blocks, conv_blocks);
        check_cuda(cudaGetLastError(), "gdn_ba_gate_conv1d_k4_kernel");
        return;
    }

    launch_gdn_ba_gate(stream, x, w_b, w_a, dt_bias, a_log, out_beta, out_g, T, H, NV);
    if (write_state && use_prefill_conv) {
        check_cuda(gdn_prefill::launch_conv1d_silu(
            stream, qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets,
            T, num_seqs, CH, ksize), "gdn_prefill::launch_conv1d_silu");
        return;
    }
    if (num_seqs > 0 && CH > 0) {
        auto kernel = write_state ? gdn_conv1d_silu_kernel<true> : gdn_conv1d_silu_kernel<false>;
        kernel<<<dim3(num_seqs, (CH + 255) / 256), 256, 0, stream>>>(
            qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets, CH, ksize);
        check_cuda(cudaGetLastError(), "gdn_conv1d_silu_kernel");
    }
}

// Keep the four 32-element reductions and their original sum order.
template<bool ScaleQ>
__device__ __forceinline__ void gdn_warp_l2norm_d128(const fp16* src, float* dst, int lane) {
    float v[4], sums[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = __half2float(src[32 * i + lane]);
        sums[i] = warp_reduce_sum(v[i] * v[i]);
    }
    const float inv = rsqrtf(sums[0] + sums[1] + sums[2] + sums[3] + 1e-6f);
    constexpr float scale = ScaleQ ? 0.08838834764831845f : 1.0f; // 1 / sqrt(128) for Q
    #pragma unroll
    for (int i = 0; i < 4; ++i) dst[32 * i + lane] = v[i] * inv * scale;
}

__device__ __forceinline__ void gdn_load_slice(float (&v)[32], const float* p) {
    #pragma unroll
    for (int i = 0; i < 32; i += 4) {
        __builtin_memcpy(v + i, __builtin_assume_aligned(p + i, 16), 4 * sizeof(float));
    }
}

// FP32 GDN scan. Each warp handles a 32-element K slice; each lane owns
// one V column. Verification leaves state unchanged. Replay omits the output.
template<bool WriteState, bool Output>
__device__ __forceinline__ void gdn_scan_d128(
    const fp16* __restrict__ qkv, const float* __restrict__ beta_buf, const float* __restrict__ g_buf,
    float* __restrict__ state_pool, float* __restrict__ core_out, int start, int end,
    int slot, bool reset, int chunk, int NK, int NV
) {
    constexpr int TILE = 8;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int hv = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int dv = chunk * 32 + tx;
    const int stride = (2 * NK + NV) * 128;
    float* state = state_pool + ((size_t(slot) * NV + hv) * 128 + ty * 32) * 128 + dv;
    float st[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) st[i] = reset ? 0.0f : state[i * 128];

    __shared__ alignas(16) float sh_q[TILE][128];
    __shared__ alignas(16) float sh_k[TILE][128];
    __shared__ float sh_v[TILE][32];
    __shared__ float sh_decay[TILE];
    __shared__ float sh_beta[TILE];
    __shared__ float sh_dot[2][4][32];
    __shared__ float sh_out[TILE][4][32];

    for (int base = start; base < end;) {
        const int n = min(TILE, end - base);
        for (int i = ty; i < n; i += 4) {
            const int t = base + i;
            const fp16* row = qkv + size_t(t) * stride;
            if constexpr (Output) gdn_warp_l2norm_d128<true>(row + hk * 128, sh_q[i], tx);
            gdn_warp_l2norm_d128<false>(row + (NK + hk) * 128, sh_k[i], tx);
            sh_v[i][tx] = __half2float(row[(2 * NK + hv) * 128 + dv]);
            if (tx == 0) {
                sh_decay[i] = expf(g_buf[size_t(t) * NV + hv]);
                sh_beta[i] = beta_buf[size_t(t) * NV + hv];
            }
        }
        __syncthreads();

        for (int i = 0; i < n; ++i) {
            // Alternate reductions so reads can overlap the next step's writes.
            auto& dot = sh_dot[i & 1];
            float k[32];
            gdn_load_slice(k, sh_k[i] + ty * 32);
            float kv_part = 0.0f;
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                st[e] *= sh_decay[i];
                kv_part += st[e] * k[e];
            }
            dot[ty][tx] = kv_part;
            __syncthreads();
            const float kv = dot[0][tx] + dot[1][tx] + dot[2][tx] + dot[3][tx];
            const float delta = (sh_v[i][tx] - kv) * sh_beta[i];
            float q[32];
            if constexpr (Output) gdn_load_slice(q, sh_q[i] + ty * 32);
            float out_part = 0.0f;
            #pragma unroll
            for (int e = 0; e < 32; ++e) {
                st[e] += k[e] * delta;
                if constexpr (Output) out_part += st[e] * q[e];
            }
            if constexpr (Output) sh_out[i][ty][tx] = out_part;
        }
        if constexpr (Output) {
            __syncthreads();
            for (int i = ty; i < n; i += 4) {
                const auto& out = sh_out[i];
                core_out[(size_t(base + i) * NV + hv) * 128 + dv] =
                    out[0][tx] + out[1][tx] + out[2][tx] + out[3][tx];
            }
        }
        base += n;
        if (base < end) __syncthreads();
    }
    if constexpr (WriteState) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) state[i * 128] = st[i];
    }
}

// Grid: (num_seqs, NV, 4), Block: (32, 4).
template<bool WriteState>
__global__ void gdn_recurrent_scan_d128_kernel(
    const fp16* qkv, const float* beta_buf, const float* g_buf, float* state_pool, float* core_out,
    const uint32_t* query_starts, const int32_t* seq_slots, const uint8_t* seq_resets, int NK, int NV
) {
    const int s = blockIdx.x;
    gdn_scan_d128<WriteState, true>(qkv, beta_buf, g_buf, state_pool, core_out,
        query_starts[s], query_starts[s + 1], seq_slots[s], seq_resets[s], blockIdx.z, NK, NV);
}


// Per-head GatedRMSNorm (no +1 bias!) with sigmoid or silu gate.
__global__ void gdn_gated_rmsnorm_kernel(
    const float* __restrict__ core_out, // [T, NV, DV]
    const fp16* __restrict__ z_buf,     // [T, NV, DV]
    const fp16* __restrict__ norm_w,    // [DV]
    fp16* __restrict__ out,             // [T, NV * DV]
    int NV, int DV, float eps, bool use_sigmoid
) {
    int t = blockIdx.x;
    int hv = blockIdx.y;
    int d = threadIdx.x;
    size_t idx = (static_cast<size_t>(t) * NV + hv) * DV + d;
    float x = core_out[idx];
    float sq = warp_reduce_sum(x * x);
    __shared__ float sums[8];
    int lane = d & 31;
    int wid = d >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    if (lane == 0) sums[wid] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (wid == 0) {
        float tot = warp_reduce_sum(lane < num_warps ? sums[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(DV) + eps);
    }
    __syncthreads();
    float h = x * inv_rms * __half2float(norm_w[d]);
    float zv = __half2float(z_buf[idx]);
    float g = use_sigmoid ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
    out[idx] = __float2half(h * g);
}

// Warp-per-head GatedRMSNorm specialized for DV == 128; bit-exact with gdn_gated_rmsnorm_kernel.
__global__ void gdn_gated_rmsnorm_warp_d128_kernel(
    const float* __restrict__ core_out, // [T, NV, 128]
    const fp16* __restrict__ z_buf,     // [T, NV, 128]
    const fp16* __restrict__ norm_w,    // [128]
    fp16* __restrict__ out,             // [T, NV * 128]
    size_t total_heads, float eps, bool use_sigmoid
) {
    const size_t warp_idx = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (warp_idx >= total_heads) return;
    const int lane = threadIdx.x & 31;
    const size_t base = warp_idx * 128;

    const float x0 = core_out[base + lane];
    const float x1 = core_out[base + lane + 32];
    const float x2 = core_out[base + lane + 64];
    const float x3 = core_out[base + lane + 96];

    const float s0 = warp_reduce_sum(x0 * x0);
    const float s1 = warp_reduce_sum(x1 * x1);
    const float s2 = warp_reduce_sum(x2 * x2);
    const float s3 = warp_reduce_sum(x3 * x3);

    float inv_rms = 0.0f;
    if (lane == 0) {
        // Match 4-warp xor-shuffle reduction order: (s0 + s2) + (s1 + s3).
        const float tot = (s0 + s2) + (s1 + s3);
        inv_rms = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / 128.0f), eps));
    }
    inv_rms = __shfl_sync(0xffffffff, inv_rms, 0);

    const float xs[4] = {x0, x1, x2, x3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int d = lane + k * 32;
        const float h = xs[k] * inv_rms * __half2float(norm_w[d]);
        const float zv = __half2float(z_buf[base + d]);
        const float g = use_sigmoid ? (1.0f / (1.0f + expf(-zv))) : (zv / (1.0f + expf(-zv)));
        out[base + d] = __float2half(h * g);
    }
}

// ============================================================================
// Full Attention (Interleaved Q/Gate, +1 QK-Norm, Partial MRoPE, Output Gate)
// ============================================================================

template<bool HeadFast = false>
__global__ void qwen4_qk_norm_rope_cache_kernel(
    const fp16* __restrict__ qg_buf, // [T, NH * 2 * D]
    const fp16* __restrict__ k_raw,  // [T, NKV * D]
    const fp16* __restrict__ v_raw,  // [T, NKV * D]
    fp16* __restrict__ q_out,        // [T, NH * D]
    fp16* __restrict__ gate_out,     // [T, NH * D]
    const fp16* __restrict__ q_norm, // [D] (+1 bias)
    const fp16* __restrict__ k_norm, // [D] (+1 bias)
    const fp16* __restrict__ cos_c,  // [max_seq, rotary_dim / 2]
    const fp16* __restrict__ sin_c,  // [max_seq, rotary_dim / 2]
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    fp16* __restrict__ k_cache,
    fp16* __restrict__ v_cache,
    int NH, int NKV, int D, int rotary_dim, int block_size, float eps,
    const ushort2* __restrict__ image_grid, uint8_t mrope_h, uint8_t mrope_w
) {
    const int t = HeadFast ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int h = HeadFast ? static_cast<int>(blockIdx.x) : static_cast<int>(blockIdx.y); // 0..NH-1 -> Q/Gate, NH..NH+NKV-1 -> K/V
    int d = threadIdx.x;
    const bool active = (d < D);

    int half_r = rotary_dim >> 1;
    uint32_t pos = positions[t];
    ushort2 hw = image_grid ? image_grid[t] : make_ushort2(0, 0);
    __shared__ float sh_x[512];
    __shared__ float sums[16];
    int lane = d & 31;
    int wid = d >> 5;
    int num_warps = (D + 31) >> 5;

    if (h < NH) {
        size_t qg_base = (static_cast<size_t>(t) * NH + h) * (2 * D);
        float qv = active ? __half2float(qg_buf[qg_base + d]) : 0.0f;
        if (active) {
            gate_out[(static_cast<size_t>(t) * NH + h) * D + d] = qg_buf[qg_base + D + d];
        }

        float sq = warp_reduce_sum(qv * qv);
        if (lane == 0) sums[wid] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (wid == 0) {
            float tot = warp_reduce_sum(lane < num_warps ? sums[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        float normed = 0.0f;
        if (active) {
            normed = qv * inv_rms * (1.0f + __half2float(q_norm[d]));
            sh_x[d] = normed;
        }
        __syncthreads();

        if (active) {
            float out_v = normed;
            if (d < rotary_dim) {
                int j = d < half_r ? d : (d - half_r);
                uint32_t rpos = image_grid ? qwen4_kv::mrope_pos(pos, hw, j, mrope_h, mrope_w) : pos;
                float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
                float s = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
                float x0 = sh_x[j];
                float x1 = sh_x[j + half_r];
                out_v = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }
            q_out[(static_cast<size_t>(t) * NH + h) * D + d] = __float2half(out_v);
        }
    } else {
        int kh = h - NH;
        size_t kv_in = (static_cast<size_t>(t) * NKV + kh) * D + d;
        float kv = active ? __half2float(k_raw[kv_in]) : 0.0f;
        float sq = warp_reduce_sum(kv * kv);
        if (lane == 0) sums[wid] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (wid == 0) {
            float tot = warp_reduce_sum(lane < num_warps ? sums[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();

        float normed = 0.0f;
        if (active) {
            normed = kv * inv_rms * (1.0f + __half2float(k_norm[d]));
            sh_x[d] = normed;
        }
        __syncthreads();

        if (active) {
            float out_k = normed;
            if (d < rotary_dim) {
                int j = d < half_r ? d : (d - half_r);
                uint32_t rpos = image_grid ? qwen4_kv::mrope_pos(pos, hw, j, mrope_h, mrope_w) : pos;
                float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
                float s = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
                float x0 = sh_x[j];
                float x1 = sh_x[j + half_r];
                out_k = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
            }

            int slot = slot_mapping[t];
            int blk = slot / block_size;
            int off = slot % block_size;
            size_t dst = ((static_cast<size_t>(blk) * NKV + kh) * block_size + off) * D + d;
            k_cache[dst] = __float2half(out_k);
            v_cache[dst] = v_raw[kv_in];
        }
    }
}

__global__ void mul_sigmoid_fp16_kernel(fp16* __restrict__ o, const fp16* __restrict__ g, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __half2float(g[i]);
    o[i] = __float2half(__half2float(o[i]) / (1.0f + expf(-gv)));
}

// ============================================================================
// QSA Sparse Indexer kernels (for contexts > 4 * block_topk + 3 = 2051)
// ============================================================================

// Stages normed+roped Q [T, H_idx, DK] from index_qk [T, (H_idx + 1) * DK].
__global__ void qsa_stage_rope_q_kernel(
    const fp16* __restrict__ idx_qk, // [T, (H_idx + 1) * DK]
    const fp16* __restrict__ q_norm, // [DK] (+1 bias)
    const fp16* __restrict__ cos_c,  // [max_seq, rotary_dim / 2]
    const fp16* __restrict__ sin_c,  // [max_seq, rotary_dim / 2]
    const uint32_t* __restrict__ positions,
    fp16* __restrict__ q_out,        // [T, H_idx, DK]
    int H_idx, int DK, int rotary_dim, float eps,
    const ushort2* __restrict__ image_grid, uint8_t mrope_h, uint8_t mrope_w
) {
    int t = blockIdx.x;
    int h = blockIdx.y; // 0..H_idx-1 -> Q
    int d = threadIdx.x;

    const fp16* row = idx_qk + static_cast<size_t>(t) * (H_idx + 1) * DK;
    ushort2 hw = image_grid ? image_grid[t] : make_ushort2(0, 0);
    float qv = __half2float(row[static_cast<size_t>(h) * DK + d]);
    float sq = warp_reduce_sum(qv * qv);
    __shared__ float sums[8];
    __shared__ float sh_x[256];
    int lane = d & 31;
    int wid = d >> 5;
    int num_warps = (DK + 31) >> 5;
    if (lane == 0) sums[wid] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (wid == 0) {
        float tot = warp_reduce_sum(lane < num_warps ? sums[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(DK) + eps);
    }
    __syncthreads();

    float normed = qv * inv_rms * (1.0f + __half2float(q_norm[d]));
    sh_x[d] = normed;
    __syncthreads();

    float out_v = normed;
    int half_r = rotary_dim >> 1;
    if (d < rotary_dim) {
        uint32_t pos = positions[t];
        int j = d < half_r ? d : (d - half_r);
        uint32_t rpos = image_grid ? qwen4_kv::mrope_pos(pos, hw, j, mrope_h, mrope_w) : pos;
        float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
        float s = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
        float x0 = sh_x[j];
        float x1 = sh_x[j + half_r];
        out_v = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    q_out[(static_cast<size_t>(t) * H_idx + h) * DK + d] = __float2half(out_v);
}

// QSA scoring kernels (qsa_score_pools_d128_h4_mma_kernel, qsa_score_pools_d128_h4_kernel,
// qsa_select_blocks_kernel) live in sparse_index.cuh.

using qwen4_kv::Partial256;

// Vectorized GQA-8 Split-K paged attention for head_dim=256 (supports both dense and QSA sparse).
// Each block has 8 warps (256 threads) serving 8 query heads sharing one KV head.
// The 8 warps cooperatively stage 8-token KV tiles into double-buffered shared memory via cp.async,
// giving 8x KV reuse and zero cross-warp reduction overhead.
// Grid: (T, num_heads / 8, partitions), Block: 256.
// Graph-safe: reads sequence context_lens and sel_counts on device.
template<bool Sparse, bool Split>
__global__ void qwen4_paged_attention_d256_gqa8_kernel(
    const fp16* __restrict__ q_buf,
    const fp16* __restrict__ k_cache,
    const fp16* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    fp16* __restrict__ attn_out,
    Partial256* __restrict__ partials,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq, int cr, int block_topk
) {
    int t = blockIdx.x;
    int grp = blockIdx.y;
    int part = Split ? static_cast<int>(blockIdx.z) : 0;
    int partitions = Split ? static_cast<int>(gridDim.z) : 1;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);

    int head = grp * 8 + wid;
    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = (grp * 8) / gqa_ratio;

    bool use_sparse = false;
    int start = 0;
    int b_start = 0;
    int tok_count = 0;
    int tail_start = 0;
    int total_part_toks = 0;

    if (attend_len <= 0) {
        if (part > 0) return;
    } else if constexpr (Sparse) {
        int n_sel = sel_counts[t];
        if (n_sel < 0) {
            int chunk = qwen4_kv::dense_chunk_size(attend_len, partitions);
            int active_parts = (attend_len + chunk - 1) / chunk;
            if (part >= active_parts) return;
            start = part * chunk;
            total_part_toks = min(chunk, attend_len - start);
        } else {
            use_sparse = true;
            int blk_chunk = qwen4_kv::sparse_block_chunk(n_sel, partitions);
            int active_parts = max(1, (n_sel + blk_chunk - 1) / blk_chunk);
            if (part >= active_parts) return;
            b_start = part * blk_chunk;
            int b_end = min(b_start + blk_chunk, n_sel);
            tok_count = (b_end > b_start) ? ((b_end - b_start) * cr) : 0;
            tail_start = (attend_len / cr) * cr;
            int tail_len = (part == active_parts - 1) ? (attend_len - tail_start) : 0;
            total_part_toks = tok_count + tail_len;
        }
    } else {
        int chunk = qwen4_kv::dense_chunk_size(attend_len, partitions);
        int active_parts = (attend_len + chunk - 1) / chunk;
        if (part >= active_parts) return;
        start = part * chunk;
        total_part_toks = min(chunk, attend_len - start);
    }

    constexpr float scale = 0.0625f; // exact 1 / sqrt(256)
    const Pack8<fp16>* q_vec = reinterpret_cast<const Pack8<fp16>*>(
        q_buf + (static_cast<size_t>(t) * num_heads + head) * 256);
    Pack8<fp16> q_pack = q_vec[lane];
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = unpack2(q_pack.v[k]);
        q_reg[2 * k] = f.x * scale;
        q_reg[2 * k + 1] = f.y * scale;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int32_t* sb = use_sparse ? (sel_blocks + static_cast<size_t>(t) * block_topk) : nullptr;

    __shared__ Pack8<fp16> smem_k[2][8][32];
    __shared__ Pack8<fp16> smem_v[2][8][32];

    auto load_tile = [&](int tile_idx, int buf) {
        int local_i = tile_idx * 8 + wid;
        if (local_i < total_part_toks) {
            int kv_pos;
            if (use_sparse) {
                if (local_i < tok_count) {
                    int b = (cr == 4) ? (b_start + (local_i >> 2)) : (b_start + local_i / cr);
                    int off = (cr == 4) ? (local_i & 3) : (local_i % cr);
                    kv_pos = sb[b] * cr + off;
                } else {
                    kv_pos = tail_start + (local_i - tok_count);
                }
            } else {
                kv_pos = start + local_i;
            }
            int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
            int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
            size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * 256;
            attention::cp_async_cg(&smem_k[buf][wid][lane], k_cache + kv_base + lane * 8);
            attention::cp_async_cg(&smem_v[buf][wid][lane], v_cache + kv_base + lane * 8);
        }
        attention::cp_async_commit();
    };

    const int num_tiles = (total_part_toks + 7) >> 3;
    if (num_tiles > 0) {
        load_tile(0, 0);
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        int cur = tile & 1;
        if (tile + 1 < num_tiles) {
            load_tile(tile + 1, cur ^ 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        int valid = min(8, total_part_toks - tile * 8);
        auto attend_smem = [&](int i) {
            Pack8<fp16> k_pack = smem_k[cur][i][lane];
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 kf = unpack2(k_pack.v[k]);
                dot += q_reg[2 * k] * kf.x + q_reg[2 * k + 1] * kf.y;
            }
            float score = warp_reduce_sum(dot);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            float p = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            Pack8<fp16> v_pack = smem_v[cur][i][lane];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 vf = unpack2(v_pack.v[k]);
                acc[2 * k] = acc[2 * k] * alpha + p * vf.x;
                acc[2 * k + 1] = acc[2 * k + 1] * alpha + p * vf.y;
            }
        };
        if (valid == 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) attend_smem(i);
        } else {
            for (int i = 0; i < valid; ++i) attend_smem(i);
        }
        if (tile + 2 < num_tiles) {
            __syncthreads();
        }
    }

    if constexpr (Split) {
        Partial256& dst = partials[(static_cast<size_t>(t) * num_heads + head) * partitions + part];
        float4* dst4 = reinterpret_cast<float4*>(dst.values + lane * 8);
        dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            dst.maximum = m_max;
            dst.sum = l_sum;
        }
        return;
    }

    fp16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * 256;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    Pack8<fp16> out_pack;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_pack.v[k] = pack2<fp16>(acc[2 * k] * inv_l, acc[2 * k + 1] * inv_l);
    }
    reinterpret_cast<Pack8<fp16>*>(out_ptr)[lane] = out_pack;
}

// Sparse/dense unified paged GQA attention over QSA selected blocks + tail block.
__global__ void qsa_paged_attention_kernel(
    const fp16* __restrict__ q_buf,
    const fp16* __restrict__ k_cache,
    const fp16* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    fp16* __restrict__ attn_out,
    int num_seqs, int num_heads, int num_kv_heads, int head_dim,
    int block_size, int max_blocks_per_seq, int cr, int block_topk
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    float scale = rsqrtf(static_cast<float>(head_dim));

    const fp16* q_ptr = q_buf + (static_cast<size_t>(t) * num_heads + head) * head_dim;
    float q_reg[4];
    float acc[4];
    int elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[elems] = __half2float(q_ptr[d]) * scale;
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

    auto attend_pos = [&](int kv_pos) {
        int phys_blk = seq_blocks[kv_pos / block_size];
        int blk_off = kv_pos % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * head_dim;
        const fp16* k_ptr = k_cache + kv_base;
        const fp16* v_ptr = v_cache + kv_base;

        float dot = 0.0f;
        int idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += q_reg[idx++] * __half2float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) warp_sums[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float s_tot = warp_reduce_sum(lane < num_warps ? warp_sums[lane] : 0.0f);
            if (lane == 0) shared_score = s_tot;
        }
        __syncthreads();

        float score = shared_score;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[idx] = acc[idx] * alpha + p * __half2float(v_ptr[d]);
            ++idx;
        }
    };

    int n_sel = sel_counts[t];
    if (n_sel < 0) {
        for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) {
            attend_pos(kv_pos);
        }
    } else {
        const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
        for (int i = 0; i < n_sel; ++i) {
            int base = sb[i] * cr;
            for (int off = 0; off < cr; ++off) {
                attend_pos(base + off);
            }
        }
        int tail_start = (attend_len / cr) * cr;
        for (int kv_pos = tail_start; kv_pos < attend_len; ++kv_pos) {
            attend_pos(kv_pos);
        }
    }

    fp16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * head_dim;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int idx = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_ptr[d] = __float2half(acc[idx++] * inv_l);
    }
}

// ============================================================================
// MoE (FP32 Router + GPU-Indexed EXL3 Experts + Shared Expert) kernels
// ============================================================================

__device__ __forceinline__ void moe_warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffff, val, offset);
        int oi = __shfl_xor_sync(0xffffffff, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float moe_dot_vec8(uint4 xv, uint4 wv) {
    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
    const __half2* hw = reinterpret_cast<const __half2*>(&wv);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __half22float2(hx[i]);
        float2 fw = __half22float2(hw[i]);
        acc = fmaf(fx.x, fw.x, acc);
        acc = fmaf(fx.y, fw.y, acc);
    }
    return acc;
}

__device__ __forceinline__ uint64_t moe_topk_key(float v, int idx) {
    // Map NaN -> -INF and -0.0f -> +0.0f so unsigned 64-bit comparison matches
    // (val > bv || (val == bv && idx < bi)) bitwise for all IEEE-754 floats.
    float c = isnan(v) ? -INFINITY : (v + 0.0f);
    uint32_t u = __float_as_uint(c);
    uint32_t ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    uint32_t inv_idx = 0xffffffffu - static_cast<uint32_t>(idx);
    return (static_cast<uint64_t>(ordered) << 32) | inv_idx;
}

__device__ __forceinline__ uint64_t moe_bitonic_cas(uint64_t val, int stride, bool keep_max) {
    uint64_t other = __shfl_xor_sync(0xffffffff, val, stride);
    return keep_max ? max(val, other) : min(val, other);
}

__device__ __forceinline__ uint64_t moe_bitonic_sort8_desc(uint64_t k, int lane) {
    k = moe_bitonic_cas(k, 4, (lane & 4) == 0);
    k = moe_bitonic_cas(k, 2, (lane & 2) == 0);
    k = moe_bitonic_cas(k, 1, (lane & 1) == 0);
    return k;
}

// Computes FP32 router logits [T, E] with 1 CTA (4 warps) per (expert, token_tile).
// Uses 128-bit coalesced vector loads across H and reuses loaded gate_w across MT tokens.
// EXACT_H2048 specializes exact T == MT and H == 2048 (blockIdx.y == 0) with identical FP order.
template<int MT, bool EXACT_H2048 = false>
__global__ void moe_router_logits_kernel(
    const fp16* __restrict__ x,      // [T, H]
    const fp16* __restrict__ gate_w, // [E, H]
    float* __restrict__ logits,      // [T, E]
    int T, int H, int E
) {
    constexpr int BLOCK = 128;
    constexpr int NUM_WARPS = BLOCK / 32;
    const int e = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const fp16* wr = gate_w + static_cast<size_t>(e) * H;
    __shared__ float smem[MT][NUM_WARPS];

    if constexpr (EXACT_H2048) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        const uint4 w0 = __ldcs(wr4 + tid);
        const uint4 w1 = __ldcs(wr4 + tid + BLOCK);
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * 2048);
            acc[m] = 0.0f;
            acc[m] += moe_dot_vec8(xr4[tid], w0);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const uint4* xr4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * 2048);
            acc[m] += moe_dot_vec8(xr4[tid + BLOCK], w1);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float s = warp_reduce_sum(acc[m]);
            if (lane == 0) smem[m][wid] = s;
        }
        __syncthreads();
        if (wid == 0 && lane < MT) {
            // Matches warp_reduce_sum((lane < 4) ? smem[m][lane] : 0.0f) bitwise.
            float s0 = smem[lane][0] + 0.0f;
            float s1 = smem[lane][1] + 0.0f;
            float s2 = smem[lane][2] + 0.0f;
            float s3 = smem[lane][3] + 0.0f;
            logits[static_cast<size_t>(lane) * E + e] = (s0 + s2) + (s1 + s3);
        }
        return;
    }

    const int t0 = blockIdx.y * MT;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int vec_h = H >> 3;
    const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
    for (int i = tid; i < vec_h; i += BLOCK) {
        uint4 wv = wr4[i];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int t = t0 + m;
            if (t < T) {
                uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H)[i];
                acc[m] += moe_dot_vec8(xv, wv);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int t = t0 + m;
            if (t < T) {
                float v = warp_reduce_sum((lane < NUM_WARPS) ? smem[m][lane] : 0.0f);
                if (lane == 0) logits[static_cast<size_t>(t) * E + e] = v;
            }
        }
    }
}

// Single-barrier warp-parallel Top-K selection and softmax normalization over router logits [T, E].
// Supports E <= 512, K <= 16 with deterministic smaller-index tie-breaking.
// FAST_E256_K8 uses a branchless 64-bit bitonic Top-8 merge when E <= 256 and K <= 8.
template<bool FAST_E256_K8 = false>
__global__ void moe_router_topk_softmax_kernel(
    const float* __restrict__ logits, // [T, E]
    int32_t* __restrict__ topk_idx,   // [T, K]
    float* __restrict__ topk_w,       // [T, K]
    int E, int K
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(t) * E;

    if constexpr (FAST_E256_K8) {
        float v = (tid < E) ? row[tid] : -INFINITY;
        int idx = (tid < E) ? tid : INT_MAX;
        uint64_t k = moe_topk_key(v, idx);

        // Full 32-lane warp bitonic sort descending (lane 0..7 holds warp top-8).
        #pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            bool asc = (size < 32) && ((lane & size) != 0);
            #pragma unroll
            for (int stride = size >> 1; stride >= 1; stride >>= 1) {
                bool lo = ((lane & stride) == 0);
                k = moe_bitonic_cas(k, stride, lo != asc);
            }
        }

        __shared__ uint64_t sh_key[64];
        if (lane < 8) sh_key[wid * 8 + lane] = k;
        __syncthreads();

        if (wid == 0) {
            // Merge 8 sorted descending runs of 8 -> 4 -> 2 -> 1 bitonic top-8.
            const int g = lane >> 3;
            const int i = lane & 7;
            uint64_t a = sh_key[g * 8 + i];
            uint64_t b = sh_key[(g + 4) * 8 + (7 - i)];
            k = moe_bitonic_sort8_desc(max(a, b), lane);
            k = moe_bitonic_sort8_desc(max(k, __shfl_xor_sync(0xffffffff, k, 15)), lane);
            k = moe_bitonic_sort8_desc(max(k, __shfl_xor_sync(0xffffffff, k, 23)), lane);

            uint32_t ordered = static_cast<uint32_t>(k >> 32);
            uint32_t u = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
            float my_val = __uint_as_float(u);
            int my_idx = static_cast<int>(0xffffffffu - static_cast<uint32_t>(k));
            float max_v = __shfl_sync(0xffffffff, my_val, 0);
            float diff = (my_val == max_v) ? 0.0f : (my_val - max_v);
            float w = (lane < K) ? expf(diff) : 0.0f;
            float sum = w;
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            if (lane < K) {
                topk_idx[static_cast<size_t>(t) * K + lane] = my_idx;
                topk_w[static_cast<size_t>(t) * K + lane] = w / (sum + 1e-20f);
            }
        }
        return;
    }

    auto load_logit = [&](int e) -> float {
        if (e >= E) return -INFINITY;
        float v = row[e];
        return isnan(v) ? -INFINITY : v;
    };
    int e0 = tid;
    int e1 = tid + 256;
    float v0 = load_logit(e0);
    int i0 = (e0 < E) ? e0 : INT_MAX;
    float v1 = load_logit(e1);
    int i1 = (e1 < E) ? e1 : INT_MAX;

    __shared__ float sh_val[128];
    __shared__ int sh_idx[128];

    for (int k = 0; k < K; ++k) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) {
            bv = v1;
            bi = i1;
        }
        moe_warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            sh_val[wid * K + k] = bv;
            sh_idx[wid * K + k] = bi;
        }
        if (i0 == bi) { v0 = -INFINITY; i0 = INT_MAX; }
        if (i1 == bi) { v1 = -INFINITY; i1 = INT_MAX; }
    }
    __syncthreads();

    if (wid == 0) {
        const int n_cand = 8 * K;
        float cv[4];
        int ci[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int pos = lane + j * 32;
            cv[j] = (pos < n_cand) ? sh_val[pos] : -INFINITY;
            ci[j] = (pos < n_cand) ? sh_idx[pos] : INT_MAX;
        }

        int my_idx = 0;
        float my_val = -INFINITY;
        float max_v = -INFINITY;
        for (int k = 0; k < K; ++k) {
            float bv = cv[0];
            int bi = ci[0];
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) {
                    bv = cv[j];
                    bi = ci[j];
                }
            }
            moe_warp_reduce_argmax(bv, bi);
            if (k == 0) max_v = bv;
            if (lane == k) {
                my_idx = bi;
                my_val = bv;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ci[j] == bi) { cv[j] = -INFINITY; ci[j] = INT_MAX; }
            }
        }

        float diff = (my_val == max_v) ? 0.0f : (my_val - max_v);
        float w = (lane < K) ? expf(diff) : 0.0f;
        float sum = warp_reduce_sum(w);
        if (lane < K) {
            topk_idx[static_cast<size_t>(t) * K + lane] = my_idx;
            topk_w[static_cast<size_t>(t) * K + lane] = w / (sum + 1e-20f);
        }
    }
}

struct ExpertPtrTable {
    DeviceBuf trellis; // const uint32_t*[E]
    DeviceBuf suh;     // const fp16*[E]
    DeviceBuf svh;     // const fp16*[E]
    DeviceBuf suh_rms; // float[E] (opt-in INT8 gate/up prefill)
#if defined(__HIP_PLATFORM_AMD__)
    DeviceBuf int8_wmma; // optional pre-packed [E, k16, n16, 16, 16] int8_t for --int8-prefill
#endif
    DeviceBuf rate2;   // int32_t[E]
    DeviceBuf book;    // int32_t[E]
    bool uniform = false;
    bool all_resident = false;
    int uniform_rate2 = 0;
    int uniform_book = 0;
};

} // namespace qwen4
#include "qwen4_attn.cuh"
#include "qwen4_moe.cuh"
#include "qwen4_moe_int8.cuh"
#include "qwen4_moe_small.cuh"
#include "qwen4_moe_wide.cuh"
#include "qwen4_hc_small.cuh"
#include "fitq_grouped.cuh"
#include "fitq_routed_small.cuh"
namespace qwen4 {

__global__ void moe_exl3_transform_kernel(
    const fp16* __restrict__ x,          // [T, inputs] if input_per_item==false, else [M, inputs]
    const int32_t* __restrict__ topk_idx,// [total_M]
    const fp16* const* __restrict__ suhs,// [E]
    fp16* __restrict__ y,                // [chunk_M, inputs]
    int inputs, int K, int m_offset, bool input_per_item
) {
    int col = blockIdx.x * 128 + threadIdx.x * 4;
    int local_m = blockIdx.y;
    int global_m = m_offset + local_m;
    int e = topk_idx[global_m];
    int src_row = input_per_item ? local_m : (global_m / K);
    const fp16* xr = x + static_cast<size_t>(src_row) * inputs + col;
    const fp16* sc = suhs[e] + col;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(xr[j], sc[j]));
    exl3::had128(v, threadIdx.x);
    fp16* yr = y + static_cast<size_t>(local_m) * inputs + col;
    #pragma unroll
    for (int j = 0; j < 4; ++j) yr[j] = __float2half(v[j]);
}

template<int Rate, int Book>
__global__ void moe_exl3_product_kernel(
    const fp16* __restrict__ x_rot,            // [chunk_M, inputs]
    const int32_t* __restrict__ topk_idx,      // [total_M]
    const uint32_t* const* __restrict__ trs,   // [E]
    const int32_t* __restrict__ rates,         // [E]
    const int32_t* __restrict__ books,         // [E]
    float* __restrict__ partial,               // [splits, chunk_M, outputs]
    int chunk_M, int inputs, int outputs, int m_offset
) {
    const int lane = threadIdx.x;
    const int local_m = blockIdx.y;
    const int e = topk_idx[m_offset + local_m];
    const int rate = Rate > 0 ? Rate : rates[e];
    const int book = Book >= 0 ? Book : books[e];
    const int step = 4 * rate;
    const int cols = outputs / 16;
    const int col = (lane & 3) * 2;
    const int first = (inputs / 16 * blockIdx.z) / gridDim.z;
    const int last = (inputs / 16 * (blockIdx.z + 1)) / gridDim.z;
    const uint32_t* trellis = trs[e];
    const fp16* xr = x_rot + static_cast<size_t>(local_m) * inputs;

    float sum[2][4] = {};
    for (int k = first; k < last; ++k) {
        const uint32_t* tile = trellis + (static_cast<size_t>(k) * cols + blockIdx.x) * step;
        uint32_t b[4];
        exl3::fragment<Rate, Book>(tile, lane, rate, book, b);
        const uint32_t* a = reinterpret_cast<const uint32_t*>(xr + k * 16 + col);
        const uint32_t frag[4] = {a[0], a[0], a[4], a[4]};
        mma_m16n8k16<fp16>(sum[0], frag, b[0], b[1]);
        mma_m16n8k16<fp16>(sum[1], frag, b[2], b[3]);
    }
    if (lane < 4) {
        size_t offset = (static_cast<size_t>(blockIdx.z) * chunk_M + local_m) * outputs + blockIdx.x * 16 + col;
        *reinterpret_cast<float2*>(partial + offset) = make_float2(sum[0][0], sum[0][1]);
        *reinterpret_cast<float2*>(partial + offset + 8) = make_float2(sum[1][0], sum[1][1]);
    }
}

__global__ void moe_exl3_finish_silu_mul_kernel(
    const float* __restrict__ partial_g,
    const float* __restrict__ partial_u,
    const int32_t* __restrict__ topk_idx,
    const fp16* const* __restrict__ svh_g,
    const fp16* const* __restrict__ svh_u,
    fp16* __restrict__ act_out, // [chunk_M, outputs]
    int chunk_M, int outputs, int splits, int m_offset
) {
    const int col = blockIdx.x * 128 + threadIdx.x * 4;
    const int local_m = blockIdx.y;
    const int e = topk_idx[m_offset + local_m];
    float vg[4] = {}, vu[4] = {};
    for (int k = 0; k < splits; ++k) {
        size_t off = (static_cast<size_t>(k) * chunk_M + local_m) * outputs + col;
        float4 pg = *reinterpret_cast<const float4*>(partial_g + off);
        float4 pu = *reinterpret_cast<const float4*>(partial_u + off);
        vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
        vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
    }
    exl3::had128(vg, threadIdx.x);
    exl3::had128(vu, threadIdx.x);
    const fp16* sg = svh_g[e] + col;
    const fp16* su = svh_u[e] + col;
    fp16* dst = act_out + static_cast<size_t>(local_m) * outputs + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float g = vg[i] * __half2float(sg[i]);
        float u = vu[i] * __half2float(su[i]);
        dst[i] = __float2half((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void moe_exl3_finish_f32_kernel(
    const float* __restrict__ partial,
    const int32_t* __restrict__ topk_idx,
    const fp16* const* __restrict__ svhs,
    float* __restrict__ dst, // [chunk_M, outputs]
    int chunk_M, int outputs, int splits, int m_offset
) {
    const int col = blockIdx.x * 128 + threadIdx.x * 4;
    const int local_m = blockIdx.y;
    const int e = topk_idx[m_offset + local_m];
    float v[4] = {};
    for (int k = 0; k < splits; ++k) {
        float4 p = *reinterpret_cast<const float4*>(partial + (static_cast<size_t>(k) * chunk_M + local_m) * outputs + col);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    exl3::had128(v, threadIdx.x);
    const fp16* sc = svhs[e] + col;
    float* out = dst + static_cast<size_t>(local_m) * outputs + col;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[i] = v[i] * __half2float(sc[i]);
    }
}

__global__ void moe_weighted_reduce_kernel(
    const float* __restrict__ down_out, // [chunk_T * K, H]
    const float* __restrict__ topk_w,   // [T, K]
    float* __restrict__ out,            // [T, H]
    int chunk_T, int t_offset, int K, int H
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(chunk_T) * H;
    if (idx >= total) return;
    int lt = static_cast<int>(idx / H);
    int d = static_cast<int>(idx % H);
    int gt = t_offset + lt;
    float acc = 0.0f;
    const float* wt = topk_w + static_cast<size_t>(gt) * K;
    for (int k = 0; k < K; ++k) {
        acc += wt[k] * down_out[(static_cast<size_t>(lt) * K + k) * H + d];
    }
    out[static_cast<size_t>(gt) * H + d] = acc;
}

__global__ void silu_mul_2buf_fp16_kernel(
    const fp16* __restrict__ g,
    const fp16* __restrict__ u,
    fp16* __restrict__ out,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __half2float(g[i]);
    out[i] = __float2half((gv / (1.0f + expf(-gv))) * __half2float(u[i]));
}

// Fused SiLU(gate) * up on contiguous [rows, 2 * inter] FP32 rows -> [rows, inter] FP16.
__global__ void silu_mul_halves_f32_to_fp16_kernel(
    const float* __restrict__ gate_up,
    fp16* __restrict__ act,
    int rows, int inter
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(inter);
    const size_t col = idx % static_cast<size_t>(inter);
    const size_t base = row * (static_cast<size_t>(inter) * 2u);
    const float g = gate_up[base + col];
    act[idx] = __float2half((g / (1.0f + expf(-g))) * gate_up[base + inter + col]);
}

// out[t, d] += sigmoid(dot(x[t], gate_w)) * sh_out[t, d]
// FAST_H2048 specializes aligned H == 2048 (blockDim == 256) with single-barrier
// reduction and overlapped float4 output update while preserving exact FP order.
// For short batches one block per stream and half-row also applies the residual.
template<bool FAST_H2048, bool Apply = false>
__global__ void moe_add_shared_gate_kernel(
    const fp16* __restrict__ x,      // [T, H]
    const fp16* __restrict__ gate_w, // [H]
    const float* __restrict__ sh_out,// [T, H]
    float* __restrict__ out,         // [T, H]
    int H, float* __restrict__ streams, const float* __restrict__ post
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const fp16* xr = x + static_cast<size_t>(t) * H;
    const size_t base = static_cast<size_t>(t) * H;

    if constexpr (FAST_H2048) {
        fp16 wv[8], xv[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            wv[k] = __ldg(gate_w + tid + k * 256);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            xv[k] = xr[tid + k * 256];
        }
        const float4* sh4 = reinterpret_cast<const float4*>(sh_out + base);
        float4* out4 = reinterpret_cast<float4*>(out + base);
        const int off = tid + (blockIdx.y & 1) * 256;
        const float4 sv = sh4[off], ov = out4[off];
        const size_t h = size_t(t) * 4 + (blockIdx.y >> 1);
        const size_t idx = h * 512 + off;
        float4 v, sv1, ov1;
        if constexpr (Apply) {
            v = reinterpret_cast<const float4*>(streams)[idx];
        } else {
            sv1 = sh4[tid + 256];
            ov1 = out4[tid + 256];
        }

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot += __half2float(xv[k]) * __half2float(wv[k]);
        }
        dot = warp_reduce_sum(dot);
        __shared__ float sums[8];
        if (lane == 0) sums[wid] = dot;
        __syncthreads();

        // Matches warp_reduce_sum(lane < 8 ? sums[lane] : 0.0f) bitwise without a 2nd barrier.
        float s0 = sums[0] + 0.0f, s1 = sums[1] + 0.0f, s2 = sums[2] + 0.0f, s3 = sums[3] + 0.0f;
        float s4 = sums[4] + 0.0f, s5 = sums[5] + 0.0f, s6 = sums[6] + 0.0f, s7 = sums[7] + 0.0f;
        float tot = ((s0 + s4) + (s2 + s6)) + ((s1 + s5) + (s3 + s7));
        float g = 1.0f / (1.0f + expf(-tot));

        const float4 y = add_scaled(ov, g, sv);
        if constexpr (Apply) {
            reinterpret_cast<float4*>(streams)[idx] = add_scaled(v, post[h], y);
        } else {
            out4[tid] = y;
            out4[tid + 256] = add_scaled(ov1, g, sv1);
        }
        return;
    }

    float dot = 0.0f;
    for (int d = tid; d < H; d += blockDim.x) {
        dot += __half2float(xr[d]) * __half2float(gate_w[d]);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float sums[8];
    if (lane == 0) sums[wid] = dot;
    __syncthreads();
    __shared__ float gate;
    if (wid == 0) {
        float tot = warp_reduce_sum(lane < 8 ? sums[lane] : 0.0f);
        if (lane == 0) gate = 1.0f / (1.0f + expf(-tot));
    }
    __syncthreads();
    float g = gate;
    for (int d = tid; d < H; d += blockDim.x) {
        out[base + d] += g * sh_out[base + d];
    }
}

// ============================================================================
// Qwen4 Model Weights, Recurrent Slot Pool, and Execution Engine
// ============================================================================

struct GatedResidualWeights {
    DeviceBuf hc_norm; // [HC * H] fp16
    DeviceBuf down;    // [rank, HC * H] fp16
    DeviceBuf up;      // [HC * H, rank] fp16
    DeviceBuf inject;  // [HC, HC * H] fp16 (empty for final mixer)
};

struct PleWeights {
    DeviceBuf key_proj;   // [HC * H, ple_dim] fp16
    DeviceBuf value_proj; // [H, ple_dim] fp16
    DeviceBuf norm_key;   // [HC * H] fp16
    DeviceBuf norm_query; // [HC * H] fp16
    DeviceBuf norm_conv;  // [HC * H] fp16
    DeviceBuf conv1d;     // [HC * H, ksize] fp16
};

struct RoutedExperts {
    ExpertPtrTable gate, up, down;
};

struct Qwen4Layer {
    bool is_full = false;
    int full_idx = -1;
    int gdn_idx = -1;

    GatedResidualWeights attn_hc;
    GatedResidualWeights mlp_hc;

    // Linear attention (GDN)
    exl3::Matrix gdn_qkv;
    exl3::Matrix gdn_z;
    exl3::Matrix gdn_out;
    DeviceBuf gdn_b;       // [NV, H] fp16
    DeviceBuf gdn_a;       // [NV, H] fp16
    DeviceBuf gdn_conv1d;  // [fdim_qkv, ksize] fp16
    DeviceBuf gdn_a_log;   // [NV] fp16
    DeviceBuf gdn_dt_bias; // [NV] fp16
    DeviceBuf gdn_norm;    // [DV] fp16

    // Full attention (QSA)
    exl3::Matrix q_proj; // H -> NH * 2 * D
    exl3::Matrix k_proj; // H -> NKV * D
    exl3::Matrix v_proj; // H -> NKV * D
    exl3::Matrix o_proj; // NH * D -> H
    DeviceBuf q_norm;    // [D] fp16 (+1)
    DeviceBuf k_norm;    // [D] fp16 (+1)
    // QSA sparse indexer
    bool has_indexer = false;
    exl3::Matrix idx_qk_proj; // H -> (indexer_n_heads + 1) * indexer_head_dim
    DeviceBuf idx_q_norm;     // [indexer_head_dim] fp16 (+1)
    DeviceBuf idx_k_norm;     // [indexer_head_dim] fp16 (+1)

    // MoE MLP
    DeviceBuf router_gate; // [E, H] fp16
    DeviceBuf shared_gate; // [H] fp16
    exl3::Matrix sh_gate_proj;
    exl3::Matrix sh_up_proj;
    exl3::Matrix sh_down_proj;
    std::vector<exl3::Matrix> exp_gate;
    std::vector<exl3::Matrix> exp_up;
    std::vector<exl3::Matrix> exp_down;
    RoutedExperts direct, staged;
    qwen4_moe_cache::MoeExpertCacheLayer expert_cache;
    DeviceBuf fitq_gate_up; // fitq::View[E]
    DeviceBuf fitq_down;    // fitq::View[E]
    const uint32_t* fitq_gu_uniform_in_signs = nullptr;
    uint32_t fitq_gu_w_mask = 0;
    uint32_t fitq_dn_w_mask = 0;
};

struct SeqRecurrentSlot {
    int slot_idx = -1;
    bool has_vision = false;
    uint32_t committed_len = 0;
};

struct PleWorkItem {
    const NgramTable* ngram = nullptr;
    std::vector<std::vector<int64_t>>* ple_hists = nullptr;
    int64_t eos_id = 0;
    int ctx_len = 0;
    const uint32_t* prev_tokens = nullptr;
    uint16_t* dst_packed = nullptr;
    std::vector<uint32_t> tokens;
    std::vector<int32_t> prev_slots;
    std::vector<uint32_t> query_starts;
    std::vector<int32_t> seq_slots;
    std::vector<uint8_t> seq_resets;
};

inline void CUDART_CB ple_gather_host_cb(void* userdata) {
    auto* w = static_cast<PleWorkItem*>(userdata);
    const size_t num_seqs = w->seq_slots.size();
    const size_t T = w->tokens.size();
    std::vector<uint32_t> resolved(T);
    for (size_t i = 0; i < T; ++i) {
        int32_t prev = w->prev_slots[i];
        resolved[i] = (prev >= 0 && w->prev_tokens) ? w->prev_tokens[prev] : w->tokens[i];
    }
    for (size_t s = 0; s < num_seqs; ++s) {
        int slot = w->seq_slots[s];
        uint32_t qs = w->query_starts[s];
        uint32_t qe = w->query_starts[s + 1];
        auto& hist = (*w->ple_hists)[slot];
        if (w->seq_resets[s]) {
            hist.assign(w->ctx_len, w->eos_id);
        }
        w->ngram->hash_and_gather_seq(
            resolved.data() + qs,
            static_cast<int>(qe - qs),
            hist,
            w->dst_packed + static_cast<size_t>(qs) * w->ngram->num_heads * w->ngram->row_words
        );
    }
}

struct VerifyCapture {
    int max_k = 0;
    const uint32_t* draft_tokens = nullptr;
    const uint16_t* ple_packed = nullptr;
    cudaEvent_t ple_ready_event = nullptr;
    const int32_t* seq_slots = nullptr;
    const uint8_t* seq_resets = nullptr;
    fp16* saved_gdn_qkv_raw = nullptr;  // [num_gdn_layers, max_k, fdim_qkv]
    fp16* saved_gdn_qkv_conv = nullptr; // [num_gdn_layers, max_k, fdim_qkv]
    float* saved_gdn_beta = nullptr;    // [num_gdn_layers, max_k, NV]
    float* saved_gdn_g = nullptr;       // [num_gdn_layers, max_k, NV]
    StepMetadata meta{};
    bool positions_recorded = false;
};

struct Engine {
    PerfuseCudaModelConfig model_cfg{};
    PerfuseCudaQwen4Config cfg{};
    std::string model_dir;

    int num_full_layers = 0;
    int num_gdn_layers = 0;
    int fdim_qkv = 0;
    int v_dim = 0;
    int ple_conv_state_len = 0;
    bool use_int4_kv = false;
    uint32_t tiered_kv_blocks = 0;
    tiered_cache::TieredKvGpuPool tiered_kv_pool;       // unified contiguous GPU KV pool (0 extra VRAM)
    std::vector<tiered_cache::TieredKvLayer> tiered_kv; // [num_full_layers] when tiered_kv_active()
    tiered_cache::TieredPromoteScratch tiered_promote_scratch;
    tiered_prefetch::TieredPrefetchEngine tiered_prefetch;

    bool tiered_kv_active() const {
        return use_int4_kv && tiered_kv_blocks > 0;
    }

    uint32_t tiered_slot_tokens(uint32_t block_size) const {
        return (qsa_active && cfg.indexer_compress_ratio > 0 &&
                (block_size % cfg.indexer_compress_ratio) == 0)
            ? cfg.indexer_compress_ratio
            : block_size;
    }

    size_t kv_layer_bytes(uint32_t num_kv_blocks, uint32_t block_size) const {
        return qwen4_kv::kv_layer_bytes(
            num_kv_blocks, model_cfg.num_key_value_heads, block_size, model_cfg.head_dim, use_int4_kv);
    }

    void append_planes(KvLayout& layout, const std::vector<DeviceBuf>& keys,
                       const std::vector<DeviceBuf>& values) const {
        const auto page = kv_layer_bytes(1, layout.block_size);
        if (tiered_kv_active()) {
            for (const auto& layer : tiered_kv) layout.add_tiered(layer, page);
        } else {
            layout.add_attention(keys, values, page);
        }
        if (!qsa_active) return;
        const auto pools = layout.block_size / cfg.indexer_compress_ratio;
        for (const auto& index : qsa_pooled_k) index.append_planes(layout.planes, pools);
        if (qsa_pos_cache.ptr) layout.add(qsa_pos_cache, pools * sizeof(QsaRopePos));
    }

    template <typename Visit>
    void checkpoint_segments(Visit visit) {
        for (int g = 0; g < num_gdn_layers; ++g) {
            visit(gdn_rec_states[g], gdn_rec_slot_bytes());
            visit(gdn_conv_states[g], gdn_conv_slot_bytes());
        }
        if (has_ple) visit(ple_conv_state, ple_conv_slot_bytes());
        if (qsa_active) {
            for (auto& pool : qsa_raw_k_hist) visit(pool, qsa_raw_k_slot_bytes());
        }
    }

    std::vector<Qwen4Layer> layers;
    GatedResidualWeights final_mixer;
    bool has_ple = false;
    PleWeights ple_w;
    NgramTable ngram;

    // Lazily captured pure-decode graphs keyed by [B - 1][sparse][skip_sample][ple_slot].
    static constexpr int MAX_DECODE_GRAPH_BATCH = 16;
    GraphEntry decode[MAX_DECODE_GRAPH_BATCH][2][2][2];
    uint64_t graph_gen = 0;

    void invalidate_decode() {
        ++graph_gen;
        for (auto& by_sparse : decode) {
            for (auto& by_skip : by_sparse) {
                for (auto& slots : by_skip) {
                    for (auto& entry : slots) entry.destroy();
                }
            }
        }
    }

    // Recurrent state pool (dynamically grows by sequence slots as needed).
    int pool_capacity = 0;
    std::vector<int> free_slots;
    std::unordered_map<uint64_t, SeqRecurrentSlot> seq_map;
    std::vector<std::vector<int64_t>> ple_hist_pool;
    std::vector<DeviceBuf> gdn_conv_states; // [num_gdn_layers] each [cap, fdim_qkv, k-1] fp16
    std::vector<DeviceBuf> gdn_rec_states;  // [num_gdn_layers] each [cap, NV, DK, DV] fp32
    DeviceBuf ple_conv_state;               // [cap, HC * H, ple_conv_state_len] fp16

    size_t gdn_conv_slot_bytes() const {
        return static_cast<size_t>(fdim_qkv) * (cfg.linear_conv_kernel_dim - 1) * sizeof(fp16);
    }

    size_t gdn_rec_slot_bytes() const {
        return static_cast<size_t>(cfg.linear_num_value_heads) *
            cfg.linear_key_head_dim * cfg.linear_value_head_dim * sizeof(float);
    }

    size_t ple_conv_slot_bytes() const {
        return has_ple
            ? static_cast<size_t>(cfg.hc_count) * model_cfg.hidden_size * ple_conv_state_len * sizeof(fp16)
            : 0;
    }

    static int next_pool_capacity(int cur, int needed) {
        if (needed <= cur) return cur;
        const int stepped = (cur == 0) ? 1
            : (cur < 4 ? cur * 2
                       : (cur >= INT_MAX - 2 ? INT_MAX : cur + 2));
        return std::max(needed, stepped);
    }

    size_t qsa_raw_k_slot_bytes() const {
        return qsa_active
            ? static_cast<size_t>(qsa_hist_len) * cfg.indexer_head_dim * sizeof(fp16)
            : 0;
    }

    size_t recurrent_slot_bytes() const {
        return static_cast<size_t>(num_gdn_layers) * (gdn_conv_slot_bytes() + gdn_rec_slot_bytes())
             + ple_conv_slot_bytes()
             + static_cast<size_t>(num_full_layers) * qsa_raw_k_slot_bytes()
             + tiered_prefetch.pool_slot_bytes();
    }

    size_t grow_transient_bytes(int target_cap) const {
        if (target_cap <= 0) return 0;
        const size_t cap = static_cast<size_t>(target_cap);
        size_t peak = 0;
        if (num_gdn_layers > 0) {
            peak = std::max(peak, cap * (gdn_conv_slot_bytes() + gdn_rec_slot_bytes()));
        }
        if (has_ple) {
            peak = std::max(peak, cap * ple_conv_slot_bytes());
        }
        if (qsa_active && num_full_layers > 0) {
            peak = std::max(peak, cap * qsa_raw_k_slot_bytes());
        }
        if (tiered_prefetch.active()) {
            peak = std::max(peak, cap * tiered_prefetch.pool_slot_bytes());
        }
        return peak;
    }

    // Dedicated async stream for PLE host gather + H2D upload overlapping layer 0.
    cudaStream_t ple_stream = nullptr;
    cudaEvent_t ple_ready[2] = {nullptr, nullptr};
    PleWorkItem ple_work[2];

    // Per-step host/device staging for recurrent slots + PLE packed rows (double-buffered per StepSlot).
    PinnedBuf h_seq_slots[2];
    PinnedBuf h_seq_resets[2];
    PinnedBuf h_ple_packed[2];
    DeviceBuf d_seq_slots;
    DeviceBuf d_seq_resets;
    DeviceBuf d_ple_packed[2];

    Engine() {
        std::fill_n(dflash_tap_slot, 64, -1);
    }

    ~Engine() {
        tiered_prefetch.destroy();
        if (ple_stream) {
            cudaStreamSynchronize(ple_stream);
            cudaStreamDestroy(ple_stream);
            ple_stream = nullptr;
        }
        for (int i = 0; i < 2; ++i) {
            if (ple_ready[i]) { cudaEventDestroy(ple_ready[i]); ple_ready[i] = nullptr; }
        }
    }

    // Optional pre-collapse stream stack export for Qwen4 MTP drafting.
    // Disabled by default so the main path incurs zero extra VRAM or kernel launches.
    bool capture_mtp_hidden = false;
    DeviceBuf mtp_target_hidden; // [T, HC * H] fp16
    int mtp_target_hidden_rows = 0;

    // Optional multi-layer pre-collapse stream export (e.g. for DFlash2 parallel block drafters).
    // Bit i of export_layer_mask exports post-layer-i streams_buf into exported_layer_hidden
    // laid out as [export_layers.size(), T, HC * H] fp16. Zero overhead when mask == 0.
    uint64_t export_layer_mask = 0;
    std::vector<uint32_t> export_layers;
    DeviceBuf exported_layer_hidden; // [export_layers.size(), T, HC * H] fp16
    int exported_layer_hidden_rows = 0;

    void configure_layer_hidden_export(uint64_t mask) {
        if (model_cfg.num_hidden_layers < 64 && (mask >> model_cfg.num_hidden_layers) != 0) {
            throw std::runtime_error("export layer mask references layer >= num_hidden_layers");
        }
        export_layer_mask = mask;
        export_layers.clear();
        for (uint32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
            if ((mask >> l) & 1ULL) export_layers.push_back(l);
        }
        exported_layer_hidden_rows = 0;
        if (export_layers.empty()) exported_layer_hidden.reset();
        invalidate_decode();
    }

    // Optional DFlash2 target aux hidden state tap (captures post-attn_hc sublayer_in
    // into [T, dflash_num_taps * H] bf16; capture index == num_hidden_layers taps final_mixer,
    // matching SGLang Qwen4ExpModel.set_dflash_layers_to_capture). Zero overhead when disabled.
    static constexpr int MAX_DFLASH_TAPS = 8;
    int dflash_num_taps = 0;
    int dflash_tap_slot[64];
    int dflash_final_tap_slot = -1;
    DeviceBuf dflash_aux_hidden; // [cap_rows, dflash_num_taps * H] __nv_bfloat16
    int dflash_aux_hidden_rows = 0;

    void configure_dflash_taps(const uint32_t* layer_ids, int count) {
        if (count < 0 || count > MAX_DFLASH_TAPS) {
            throw std::runtime_error("dflash tap count must be in [0, MAX_DFLASH_TAPS]");
        }
        if (count == 0) {
            dflash_num_taps = 0;
            std::fill_n(dflash_tap_slot, 64, -1);
            dflash_final_tap_slot = -1;
            dflash_aux_hidden_rows = 0;
            dflash_aux_hidden.reset();
            invalidate_decode();
            return;
        }
        if (!layer_ids) {
            throw std::runtime_error("dflash tap layer_ids pointer is null");
        }
        if ((model_cfg.hidden_size & 7u) != 0u) {
            throw std::runtime_error("dflash taps require hidden_size % 8 == 0");
        }
        int new_slots[64];
        std::fill_n(new_slots, 64, -1);
        int new_final_slot = -1;
        for (int i = 0; i < count; ++i) {
            const uint32_t lid = layer_ids[i];
            if (lid == model_cfg.num_hidden_layers) {
                if (new_final_slot >= 0) {
                    throw std::runtime_error("duplicate layer_id in dflash taps");
                }
                new_final_slot = i;
                continue;
            }
            if (lid > model_cfg.num_hidden_layers || lid >= 64u) {
                throw std::runtime_error("dflash tap layer_id out of range");
            }
            if (new_slots[lid] >= 0) {
                throw std::runtime_error("duplicate layer_id in dflash taps");
            }
            new_slots[lid] = i;
        }
        dflash_num_taps = count;
        std::copy_n(new_slots, 64, dflash_tap_slot);
        dflash_final_tap_slot = new_final_slot;
        dflash_aux_hidden_rows = 0;
        invalidate_decode();
    }

    void ensure_dflash_aux_capacity(int rows) {
        if (dflash_num_taps <= 0 || rows <= 0) return;
        const size_t bytes = static_cast<size_t>(rows) *
            static_cast<size_t>(dflash_num_taps) *
            static_cast<size_t>(model_cfg.hidden_size) * sizeof(__nv_bfloat16);
        if (dflash_aux_hidden.ensure(bytes)) {
            invalidate_decode();
        }
    }

    void capture_dflash_tap(cudaStream_t stream, int T, int tap_slot, const fp16* src = nullptr) {
        if (tap_slot < 0 || dflash_num_taps <= 0 || T <= 0) return;
        const int H = static_cast<int>(model_cfg.hidden_size);
        const size_t work = static_cast<size_t>(T) * static_cast<size_t>(H >> 3);
        const unsigned int blocks = static_cast<unsigned int>(std::max<size_t>(1, (work + 255) / 256));
        fp16_to_bf16_strided_pack_kernel<<<blocks, 256, 0, stream>>>(
            src ? src : sublayer_in.as<fp16>(), dflash_aux_hidden.as<__nv_bfloat16>(),
            T, H, dflash_num_taps, tap_slot);
        check_cuda(cudaGetLastError(), "fp16_to_bf16_strided_pack_kernel");
    }

    // Scratchpads
    static constexpr int HC_FAST_MAX_ROWS = 8;
    static constexpr int SUFFIX_ROWS = MOE_WIDE_ROWS;
    // Persistent across layers / sublayer boundaries within a forward step.
    DeviceBuf streams_buf;      // [T, HC, H] fp32 (reused by MTP after target export)
    DeviceBuf sample_streams;   // [NS, HC, H] fp32
    DeviceBuf hc_tmp_f32;       // [SUFFIX_ROWS, rank] fp32
    DeviceBuf hc_post;          // [T, HC] fp32
    DeviceBuf hc_inv_rms;       // [max(T, NS), HC] fp32
    DeviceBuf sublayer_in;      // [T, H] fp16
    DeviceBuf sublayer_out;     // [T, H] fp32
    // Reserved small PLE conv buffer kept live across layers during MTP verify capture.
    DeviceBuf ple_normed_conv;  // [<= SUFFIX_ROWS, HC * H] fp16 (verify-only)

    // Single-stream shared temporary scratchpad reused across mutually exclusive stages:
    // HC mix, PLE, GDN, Full Attention + QSA, MoE + Shared Expert, and MTP input projections.
    DeviceBuf stage_scratch;

    // Full attention scratch
    static constexpr int MAX_ATTN_PARTITIONS = 64;
    // Upper bound on T * NH * partitions when partitions > 1:
    // base_blocks = T * (NH / 8) <= 63 => base_blocks * ceil(128 / base_blocks) <= 190 => <= 1520 partials.
    static constexpr size_t MAX_ATTN_PARTIALS = 190 * 8;
    static_assert(MAX_ATTN_PARTIALS * sizeof(Partial256) <= exl3::extra_partials * sizeof(float));
    bool attn_tc_prefill_ok = false;
    bool hc_fused_up_ok = false;

    bool uses_d256_gqa8() const {
        const auto heads = model_cfg.num_attention_heads;
        const auto kv = model_cfg.num_key_value_heads;
        return model_cfg.head_dim == 256 && kv && heads % kv == 0 && (heads / kv) % 8 == 0;
    }

    static int attn_d256_partitions(int T, int num_groups) {
        if (T <= 0 || num_groups <= 0) return 1;
        if (static_cast<int64_t>(T) * num_groups >= 64) return 1;
        const int base_blocks = T * num_groups;
        int p = (128 + base_blocks - 1) / base_blocks;
        return std::max(1, std::min(p, MAX_ATTN_PARTITIONS));
    }

    // QSA indexer side planes (persistent paged KV state).
    static constexpr int QSA_MAX_ROLLBACK = SUFFIX_ROWS - 1;
    static int next_pow2_int(int n) {
        int p = 1;
        while (p < n) p <<= 1;
        return p;
    }
    bool has_qsa = false;
    bool qsa_active = false;
    int qsa_block_topk = 0;
    int qsa_sparse_threshold = 0;
    uint32_t qsa_effective_cap = 0;
    int qsa_hist_len = 0;
    int qsa_chunk_tokens() const {
        const size_t max_pools = std::max<size_t>(1, qsa_effective_cap / cfg.indexer_compress_ratio);
        return qwen4_kv::qsa_chunk_tokens(tiered_kv_active(), max_pools);
    }
    sparse_index::LayerTopologyDesc topology{};
    std::vector<DeviceBuf> qsa_raw_k_hist;                 // [num_full_layers] each [pool_capacity, qsa_hist_len, idx_dk] fp16
    std::vector<sparse_index::SparseIndexStore> qsa_pooled_k; // [num_full_layers] each [num_kv_blocks * (block_size/cr), idx_dk] int8 + fp16 scales
    DeviceBuf qsa_pos_cache;                               // [num_kv_blocks * (block_size / cr)] QsaRopePos (only when vision enabled)

    // MoE bounded metadata scratchpads.
    static constexpr int MOE_CHUNK_TOKENS = 64;
    static_assert(SUFFIX_ROWS == exl3::wide_verify::ROWS && SUFFIX_ROWS <= MOE_CHUNK_TOKENS);
    MoeGroupedScratch moe_grouped;
    MoeSmallScratch moe_small;
    // Hybrid sink unifying T1 dynamic Clock-LRU hot-slot pools with T2 cross-layer L-1 prefetch:
    // - Layers with an active T1 `MoeExpertCacheLayer` promote L-1 predicted cold experts directly
    //   into their Clock-LRU hot slots on `prefetch_stream` (zero extra staging VRAM).
    // - Layers with cold experts but no T1 hot-slot pool (e.g. 100%-offloaded layers) fall back
    //   to T2's double-buffered `StagingPrefetchSink`.
    struct HybridCacheStagingSink {
        std::vector<qwen4_moe_cache::MoeExpertCacheLayerView> cache_views;
        bool has_any_cache = false;
        bool need_fallback = false;
        bool prefetch_cached_layers = false;
        mutable qwen4_moe_cache::MoeExpertCacheScratch cache_scratch[2];
        moe_prefetch::detail::DevBuf dyn_resident_mask[2];
        moe_prefetch::detail::DevBuf layer0_bonus_mask;
        moe_prefetch::StagingPrefetchSink fallback;
        size_t total_vram_bytes = 0;

        void configure(const std::vector<Qwen4Layer>& layers,
                       const std::vector<moe_prefetch::LayerExpertSpec>& specs,
                       bool enable_cached_layer_prefetch) {
            cache_views.resize(layers.size());
            has_any_cache = false;
            need_fallback = false;
            prefetch_cached_layers = enable_cached_layer_prefetch;
            for (size_t l = 0; l < layers.size(); ++l) {
                if (layers[l].expert_cache.active()) {
                    cache_views[l] = layers[l].expert_cache.view();
                    has_any_cache = true;
                } else {
                    cache_views[l] = {};
                    if (l > 0) {
                        for (uint8_t r : specs[l].static_resident) {
                            if (r == 0u) { need_fallback = true; break; }
                        }
                    }
                }
            }
        }

        bool should_prefetch_layer(int layer_idx) const {
            if (layer_idx <= 0 || static_cast<size_t>(layer_idx) >= cache_views.size()) return false;
            return layer_uses_cache(layer_idx) ? prefetch_cached_layers : need_fallback;
        }

        void ensure_bonus_mask(int E) {
            if (has_any_cache && E > 0) {
                layer0_bonus_mask.ensure(static_cast<size_t>(E) * sizeof(uint8_t));
            }
        }

        bool layer_uses_cache(int layer_idx) const {
            return layer_idx >= 0 && static_cast<size_t>(layer_idx) < cache_views.size() &&
                cache_views[layer_idx].valid();
        }

        size_t fallback_vram_bytes() const {
            return need_fallback ? fallback.total_vram_bytes : 0u;
        }

        void reset() {
            cache_scratch[0].reset();
            cache_scratch[1].reset();
            dyn_resident_mask[0].reset();
            dyn_resident_mask[1].reset();
            layer0_bonus_mask.reset();
            fallback.reset();
            total_vram_bytes = 0;
        }

        void init(int E, int slots, size_t max_gate_bytes, size_t max_up_bytes, size_t max_down_bytes) {
            reset();
            if (has_any_cache && prefetch_cached_layers) {
                for (int b = 0; b < 2; ++b) {
                    cache_scratch[b].ensure(qwen4_moe_cache::MAX_EXPERTS);
                    dyn_resident_mask[b].ensure(static_cast<size_t>(E) * sizeof(uint8_t));
                    total_vram_bytes += dyn_resident_mask[b].bytes;
                }
            }
            if (need_fallback) {
                fallback.init(E, slots, max_gate_bytes, max_up_bytes, max_down_bytes);
                total_vram_bytes += fallback.total_vram_bytes;
            }
        }

        void enqueue_stage(
            cudaStream_t stream,
            int target_layer,
            int buf_idx,
            const moe_prefetch::LayerExpertMeta& meta,
            const int32_t* pred_topk_idx,
            int num_routes,
            int E
        ) const {
            if (layer_uses_cache(target_layer)) {
                const auto& view = cache_views[target_layer];
                qwen4_moe_cache::launch_promote_experts(
                    stream, view, cache_scratch[buf_idx], pred_topk_idx, num_routes);
                qwen4_moe_cache::launch_export_resident_mask(
                    stream, view, dyn_resident_mask[buf_idx].as<uint8_t>());
                return;
            }
            if (need_fallback) {
                fallback.enqueue_stage(stream, target_layer, buf_idx, meta, pred_topk_idx, num_routes, E);
            }
        }

        moe_prefetch::EffectiveExpertView effective_view(int layer_idx, int buf_idx) const {
            if (layer_uses_cache(layer_idx)) {
                const auto& v = cache_views[layer_idx];
                return moe_prefetch::EffectiveExpertView{
                    v.ptr_gate, v.ptr_up, v.ptr_down, dyn_resident_mask[buf_idx].as<uint8_t>()
                };
            }
            return fallback.effective_view(layer_idx, buf_idx);
        }

        const uint32_t* staged_count_ptr(int buf_idx) const {
            if (has_any_cache && !need_fallback) return cache_scratch[buf_idx].d_count;
            if (!has_any_cache && need_fallback) return fallback.staged_count_ptr(buf_idx);
            return nullptr;
        }
    };

    qwen4_moe_cache::MoeExpertCacheScratch moe_cache_scratch;
    moe_prefetch::PrefetchCoordinator<HybridCacheStagingSink> moe_prefetch;
    bool moe_int8_supported = false;

    struct ScratchArena {
        uint8_t* base = nullptr;
        size_t offset = 0;

        static constexpr size_t align256(size_t n) {
            return (n + 255) & ~static_cast<size_t>(255);
        }

        template <typename T>
        T* alloc(size_t count) {
            const size_t pos = align256(offset);
            offset = pos + count * sizeof(T);
            return base ? reinterpret_cast<T*>(base + pos) : nullptr;
        }

        size_t bytes() const { return align256(offset); }
    };

    bool hc_prefill_geom_ok() const {
        return cfg.hc_count == static_cast<uint32_t>(hc_prefill::HC) &&
               model_cfg.hidden_size == static_cast<uint32_t>(hc_prefill::H) &&
               cfg.hc_lowrank > 0 && (cfg.hc_lowrank & 7U) == 0;
    }

    struct HcView {
        fp16* work = nullptr;        // [rows, HC_H] (normed_f16 -> w_logits)
        fp16* tmp = nullptr;         // [rows, RANK]
        float* normed_f32 = nullptr; // [rows, HC_H] (small-T or non-prefill fallback only)
        size_t bytes = 0;
    };

    HcView hc_view(size_t rows, void* base, bool verify = false) const {
        const size_t HC_H = static_cast<size_t>(cfg.hc_count) * model_cfg.hidden_size;
        const size_t RANK = cfg.hc_lowrank;
        const bool need_f32 = (rows <= static_cast<size_t>(SUFFIX_ROWS)) || verify || !hc_prefill_geom_ok();
        ScratchArena a{static_cast<uint8_t*>(base), 0};
        HcView v;
        v.work = a.alloc<fp16>(rows * HC_H);
        v.tmp = a.alloc<fp16>(rows * RANK);
        if (need_f32) {
            v.normed_f32 = a.alloc<float>(rows * HC_H);
        }
        v.bytes = a.bytes();
        return v;
    }

    struct PleView {
        fp16* key = nullptr;         // [T_pad, HC_H] (aliased in-place as normed_conv on non-verify)
        fp16* val = nullptr;         // [T_pad, H]
        fp16* emb = nullptr;         // [T_pad, ple_embed_dim] (dead after key/val proj)
        float* gate_scalar = nullptr;// [T_pad, HC] (reuses emb after key/val proj)
        size_t bytes = 0;
    };

    PleView ple_view(size_t T, void* base) const {
        const size_t H = model_cfg.hidden_size;
        const size_t HC = cfg.hc_count;
        const size_t HC_H = HC * H;
        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        ScratchArena a{static_cast<uint8_t*>(base), 0};
        PleView v;
        v.key = a.alloc<fp16>(T_pad * HC_H);
        v.val = a.alloc<fp16>(T_pad * H);
        ScratchArena a_emb = a;
        ScratchArena a_gate = a;
        v.emb = a_emb.alloc<fp16>(T_pad * cfg.ple_embed_dim);
        v.gate_scalar = a_gate.alloc<float>(T_pad * HC);
        v.bytes = std::max(a_emb.bytes(), a_gate.bytes());
        return v;
    }

    template <typename State>
    void run_ple_projections(State& st, const PleView& ple, int rows, bool verify) {
        const int embed = static_cast<int>(cfg.ple_embed_dim);
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC_H = static_cast<int>(cfg.hc_count) * H;
        const fp16* key = ple_w.key_proj.as<fp16>();
        const fp16* val = ple_w.value_proj.as<fp16>();
        if ((verify || rows == 1) && embed == 2048 && H == 2048 && HC_H == 8192) {
            auto kernel = rows <= 4 ? ple_project_2048_kernel<4> : ple_project_2048_kernel<8>;
            for (int i = 0; i < rows; i += 8) {
                kernel<<<(HC_H + H) / 16, 256, 0, st.stream>>>(
                    ple.emb + i * embed, key, val, ple.key + i * HC_H, ple.val + i * H, std::min(rows - i, 8));
            }
            check_cuda(cudaGetLastError(), "ple_project_2048_kernel");
            return;
        }
        // Batched cuBLASLt plans can round PLE differently from a single decode.
        const int step = verify ? 1 : rows;
        for (int t = 0; t < rows; t += step) {
            const fp16* src = ple.emb + size_t(t) * embed;
            st.run_cublas_gemm(step, HC_H, embed, src, key, ple.key + size_t(t) * HC_H, false);
            st.run_cublas_gemm(step, H, embed, src, val, ple.val + size_t(t) * H, false);
        }
    }

    struct GdnView {
        fp16* qkv_raw = nullptr;     // [T_pad, fdim_qkv] (dead after conv1d_silu)
        float* core_out = nullptr;   // [T_pad, v_dim] (reuses qkv_raw after conv1d_silu)
        fp16* qkv_conv = nullptr;    // [T_pad, fdim_qkv] (dead after scan)
        float* beta = nullptr;       // [T_pad, NV] (dead after scan)
        float* g = nullptr;          // [T_pad, NV] (dead after scan)
        gdn_prefill::ScratchView prefill;
        fp16* z = nullptr;           // [T_pad, v_dim] (reuses qkv_conv branch after scan)
        fp16* normed_out = nullptr;  // [T_pad, v_dim] (reuses qkv_conv branch after scan)
        size_t bytes = 0;
    };

    GdnView gdn_view(size_t T, size_t num_seqs, void* base) const {
        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        const size_t NK = cfg.linear_num_key_heads;
        const size_t NV = cfg.linear_num_value_heads;
        ScratchArena a{static_cast<uint8_t*>(base), 0};
        GdnView v;
        const size_t slot_a_bytes = std::max(
            T_pad * static_cast<size_t>(fdim_qkv) * sizeof(fp16),
            T_pad * static_cast<size_t>(v_dim) * sizeof(float));
        void* slot_a = a.alloc<uint8_t>(slot_a_bytes);
        v.qkv_raw = static_cast<fp16*>(slot_a);
        v.core_out = static_cast<float*>(slot_a);

        ScratchArena a_scan = a;
        v.qkv_conv = a_scan.alloc<fp16>(T_pad * static_cast<size_t>(fdim_qkv));
        v.beta = a_scan.alloc<float>(T_pad * NV);
        v.g = a_scan.alloc<float>(T_pad * NV);
        if (T >= static_cast<size_t>(gdn_prefill::CHUNK_SIZE)) {
            v.prefill = gdn_prefill::ScratchView::allocate(a_scan, T, num_seqs, NK, NV);
        }

        ScratchArena a_post = a;
        v.z = a_post.alloc<fp16>(T_pad * static_cast<size_t>(v_dim));
        v.normed_out = a_post.alloc<fp16>(T_pad * static_cast<size_t>(v_dim));

        v.bytes = std::max(a_scan.bytes(), a_post.bytes());
        return v;
    }

    struct FaView {
        fp16* q_buf = nullptr;         // [T_pad, Q_DIM]
        fp16* gate = nullptr;          // [T_pad, Q_DIM]
        fp16* qg = nullptr;            // [T_pad, 2 * Q_DIM] (dead after write_attention_cache)
        fp16* k = nullptr;             // [T_pad, KV_DIM] (dead after write_attention_cache)
        fp16* v = nullptr;             // [T_pad, KV_DIM] (dead after write_attention_cache)
        int32_t* qsa_sel_blocks = nullptr; // [T, qsa_block_topk] (reuses qg/k/v)
        int32_t* qsa_sel_counts = nullptr; // [T] (reuses qg/k/v)
        fp16* qsa_qk = nullptr;        // [T_pad, (idx_h + 1) * idx_dk] (dead before attention)
        fp16* qsa_q = nullptr;         // [T_pad, idx_h * idx_dk] (dead before attention)
        uint32_t* qsa_score = nullptr; // [min(T, QSA_CHUNK_TOKENS), max_pools]
        fp16* attn_out = nullptr;      // [T_pad, Q_DIM] (reuses qsa_qk/qsa_q/qsa_score)
        size_t bytes = 0;
    };

    FaView fa_view(size_t T, void* base) const {
        const size_t Q_DIM = static_cast<size_t>(model_cfg.num_attention_heads) * model_cfg.head_dim;
        const size_t KV_DIM = static_cast<size_t>(model_cfg.num_key_value_heads) * model_cfg.head_dim;
        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        ScratchArena a{static_cast<uint8_t*>(base), 0};
        FaView v;
        v.q_buf = a.alloc<fp16>(T_pad * Q_DIM);
        v.gate = a.alloc<fp16>(T_pad * Q_DIM);

        ScratchArena a_proj = a;
        v.qg = a_proj.alloc<fp16>(T_pad * 2 * Q_DIM);
        v.k = a_proj.alloc<fp16>(T_pad * KV_DIM);
        v.v = a_proj.alloc<fp16>(T_pad * KV_DIM);

        ScratchArena a_attn = a;
        if (qsa_active) {
            v.qsa_sel_blocks = a_attn.alloc<int32_t>(T * static_cast<size_t>(qsa_block_topk));
            v.qsa_sel_counts = a_attn.alloc<int32_t>(T);
        }
        ScratchArena a_qsa = a_attn;
        if (qsa_active) {
            const size_t idx_h = cfg.indexer_n_heads;
            const size_t idx_dk = cfg.indexer_head_dim;
            const size_t max_pools = std::max<size_t>(1, qsa_effective_cap / cfg.indexer_compress_ratio);
            v.qsa_qk = a_qsa.alloc<fp16>(T_pad * (idx_h + 1) * idx_dk);
            v.qsa_q = a_qsa.alloc<fp16>(T_pad * idx_h * idx_dk);
            v.qsa_score = a_qsa.alloc<uint32_t>(std::min<size_t>(T, static_cast<size_t>(qsa_chunk_tokens())) * max_pools);
        }
        ScratchArena a_out = a_attn;
        v.attn_out = a_out.alloc<fp16>(T_pad * Q_DIM);

        v.bytes = std::max({a_proj.bytes(), a_qsa.bytes(), a_out.bytes()});
        return v;
    }

    struct MoeView {
        int32_t* topk_idx = nullptr;      // [T, K]
        float* topk_w = nullptr;          // [T, K]
        float* router_logits = nullptr;   // [T, E] (dead after router)
        float* down_out_grouped = nullptr;// H13 sliced grouped output
        size_t down_out_grouped_bytes = 0;
        fp16* x_rot_g = nullptr;          // [chunk_m, max(H, MOE_I)]
        fp16* x_rot_u = nullptr;          // [chunk_m, H]
        float* partial_g = nullptr;       // [max_part_elems]
        size_t partial_g_bytes = 0;
        float* partial_u = nullptr;       // [max_part_elems]
        MoeWideScratch* wide = nullptr;  // Replaces partial_u during suffix verification.
        fp16* act = nullptr;              // [chunk_m, MOE_I]
        float* down_out_ungrouped = nullptr; // [chunk_m, H]
        // Small and wide routed kernels leave space beside the bucket metadata.
        bool separate_shared = false;
        fp16* sh_gate = nullptr;          // [T_pad, SH_I]
        fp16* sh_up = nullptr;            // [T_pad, SH_I]
        fp16* sh_act = nullptr;           // [T_pad, SH_I]
        float* sh_out = nullptr;          // [T_pad, H]
        size_t bytes = 0;
    };

    MoeView moe_view(size_t T, size_t exl_partial_bytes, void* base) const {
        const size_t H = model_cfg.hidden_size;
        const size_t E = cfg.num_experts;
        const size_t K = cfg.num_experts_per_tok;
        const size_t MOE_I = cfg.moe_intermediate_size;
        const size_t SH_I = cfg.shared_expert_intermediate_size;
        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        const size_t chunk_m = static_cast<size_t>(MOE_CHUNK_TOKENS) * K;
        const size_t max_part_elems = std::max(
            chunk_m * std::max(H, MOE_I), static_cast<size_t>(32) * 32 * std::max(H, MOE_I));
        const size_t grouped_t = moe_grouped_chunk_tokens(T, K, MOE_I, exl_partial_bytes);

        MoeView v;
        ScratchArena a_routed{static_cast<uint8_t*>(base), 0};
        v.topk_idx = a_routed.alloc<int32_t>(T * K);
        v.topk_w = a_routed.alloc<float>(T * K);

        ScratchArena a_router = a_routed;
        v.router_logits = a_router.alloc<float>(T * E);

        ScratchArena a_grp = a_routed;
        v.down_out_grouped_bytes = moe_grouped_down_bytes(grouped_t * K, H);
        v.down_out_grouped = reinterpret_cast<float*>(
            a_grp.alloc<uint8_t>(v.down_out_grouped_bytes));

        ScratchArena a_ungrp = a_routed;
        v.x_rot_g = a_ungrp.alloc<fp16>(chunk_m * std::max(H, MOE_I));
        v.x_rot_u = a_ungrp.alloc<fp16>(chunk_m * H);
        v.partial_g = a_ungrp.alloc<float>(max_part_elems);
        v.partial_g_bytes = max_part_elems * sizeof(float);
        ScratchArena a_wide = a_ungrp;
        v.wide = a_wide.alloc<MoeWideScratch>(1);
        v.partial_u = a_ungrp.alloc<float>(max_part_elems);
        const size_t partial_u_end = a_ungrp.bytes();
        v.act = a_ungrp.alloc<fp16>(chunk_m * MOE_I);
        v.down_out_ungrouped = a_ungrp.alloc<float>(chunk_m * H);

        ScratchArena a_sh = T <= SUFFIX_ROWS ? a_wide : ScratchArena{static_cast<uint8_t*>(base), 0};
        v.sh_gate = a_sh.alloc<fp16>(T_pad * SH_I);
        v.sh_up = a_sh.alloc<fp16>(T_pad * SH_I);
        v.sh_act = a_sh.alloc<fp16>(T_pad * SH_I);
        v.sh_out = a_sh.alloc<float>(T_pad * H);
        v.separate_shared = T <= SUFFIX_ROWS && a_router.bytes() <= a_wide.bytes() &&
            a_sh.bytes() <= partial_u_end;

        v.bytes = std::max({a_router.bytes(), a_grp.bytes(), a_ungrp.bytes(), a_wide.bytes(), a_sh.bytes()});
        return v;
    }

    struct MtpInputView {
        fp16* fc_hidden_out = nullptr; // [T_pad, HC_H]
        fp16* fc_emb_out = nullptr;    // [T_pad, H]
        size_t bytes = 0;
    };

    MtpInputView mtp_input_view(size_t T, void* base) const {
        const size_t H = model_cfg.hidden_size;
        const size_t HC_H = static_cast<size_t>(cfg.hc_count) * H;
        const size_t T_pad = (std::max<size_t>(T, 1) + 15) & ~static_cast<size_t>(15);
        ScratchArena a{static_cast<uint8_t*>(base), 0};
        MtpInputView v;
        v.fc_hidden_out = a.alloc<fp16>(T_pad * HC_H);
        v.fc_emb_out = a.alloc<fp16>(T_pad * H);
        v.bytes = a.bytes();
        return v;
    }

    static void build_ptr_table(const std::vector<exl3::Matrix>& mats, ExpertPtrTable& tab,
                                ExpertPtrTable& staged, const OffloadPool::ExpertLayer* stage,
                                cudaStream_t stream, bool compute_suh_rms,
                                const std::vector<uint8_t>* is_staged_expert = nullptr) {
        size_t n = mats.size();
        std::vector<const uint32_t*> tr(n);
        std::vector<const fp16*> su(n), sv(n);
        std::vector<int32_t> r2(n), bk(n);
        tab.uniform = (n > 0);
        tab.all_resident = (n > 0);
        bool all_single_part = (n > 0);
        if (n > 0) {
            tab.uniform_rate2 = mats[0].rate2;
            tab.uniform_book = mats[0].codebook;
        }
        for (size_t i = 0; i < n; ++i) {
            tr[i] = mats[i].trellis.as<uint32_t>();
            su[i] = mats[i].suh.as<fp16>();
            sv[i] = mats[i].svh.as<fp16>();
            r2[i] = mats[i].rate2;
            bk[i] = mats[i].codebook;
            if (r2[i] != tab.uniform_rate2 || bk[i] != tab.uniform_book) tab.uniform = false;
            if (mats[i].parts() != 1) all_single_part = false;
            if (!mats[i].trellis.owned || mats[i].parts() != 1) tab.all_resident = false;
            if (mats[i].suh.bytes != 2048 * sizeof(fp16)) compute_suh_rms = false;
        }
        tab.trellis.ensure(n * sizeof(const uint32_t*));
        tab.suh.ensure(n * sizeof(const fp16*));
        tab.svh.ensure(n * sizeof(const fp16*));
        tab.rate2.ensure(n * sizeof(int32_t));
        tab.book.ensure(n * sizeof(int32_t));
        check_cuda(cudaMemcpy(tab.trellis.ptr, tr.data(), n * sizeof(const uint32_t*), cudaMemcpyHostToDevice), "upload expert trellis ptrs");
        check_cuda(cudaMemcpy(tab.suh.ptr, su.data(), n * sizeof(const fp16*), cudaMemcpyHostToDevice), "upload expert suh ptrs");
        check_cuda(cudaMemcpy(tab.svh.ptr, sv.data(), n * sizeof(const fp16*), cudaMemcpyHostToDevice), "upload expert svh ptrs");
        check_cuda(cudaMemcpy(tab.rate2.ptr, r2.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), "upload expert rates");
        check_cuda(cudaMemcpy(tab.book.ptr, bk.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice), "upload expert books");
        const bool staged_resident = (stage != nullptr) && all_single_part;
        const bool int8_shape_ok = tab.uniform && exl3::is_mul1_sub4(tab.uniform_rate2) && tab.uniform_book == 2;
        if (compute_suh_rms && int8_shape_ok && (tab.all_resident || staged_resident)) {
            tab.suh_rms.ensure(n * sizeof(float));
            moe_int8_suh_rms_kernel<<<static_cast<unsigned>(n), 256, 0, stream>>>(
                tab.suh.as<const fp16*>(), tab.suh_rms.as<float>(), 2048);
            check_cuda(cudaGetLastError(), "moe_int8_suh_rms_kernel");
        }

        if (!stage) return;
        // Only the trellis addresses differ. Borrow all other tables from direct.
        for (size_t i = 0; i < n; ++i) {
            if (!mats[i].trellis.owned) {
                if (is_staged_expert && !is_staged_expert->empty() && (*is_staged_expert)[i] == 0u) {
                    continue; // Dynamic hot-slot expert keeps its read-only mapped host pointer.
                }
                const auto off = uintptr_t(tr[i]) - uintptr_t(stage->base.device);
                if (off > stage->bytes || mats[i].trellis.bytes > stage->bytes - off) {
                    throw std::runtime_error("expert outside its prefetch layer");
                }
                tr[i] = reinterpret_cast<const uint32_t*>(stage->staged + off);
            }
        }
        staged.trellis.ensure(tab.trellis.bytes);
        check_cuda(cudaMemcpy(staged.trellis.ptr, tr.data(), tab.trellis.bytes, cudaMemcpyHostToDevice),
                   "upload staged expert trellis ptrs");
        staged.suh = DeviceBuf::view(tab.suh.ptr, tab.suh.bytes);
        staged.svh = DeviceBuf::view(tab.svh.ptr, tab.svh.bytes);
        staged.rate2 = DeviceBuf::view(tab.rate2.ptr, tab.rate2.bytes);
        staged.book = DeviceBuf::view(tab.book.ptr, tab.book.bytes);
        if (tab.suh_rms.ptr) {
            staged.suh_rms = DeviceBuf::view(tab.suh_rms.ptr, tab.suh_rms.bytes);
        }
        staged.uniform = tab.uniform;
        staged.all_resident = staged_resident;
        staged.uniform_rate2 = tab.uniform_rate2;
        staged.uniform_book = tab.uniform_book;
    }

    void grow_recurrent_pool(int needed, cudaStream_t stream) {
        if (needed <= pool_capacity) return;
        invalidate_decode();
        if (ple_stream) check_cuda(cudaStreamSynchronize(ple_stream), "sync ple before pool grow");
        if (tiered_prefetch.active()) {
            check_cuda(cudaStreamSynchronize(tiered_prefetch.prefetch_stream), "sync prefetch before pool grow");
        }
        int new_cap = next_pool_capacity(pool_capacity, needed);
        // Reserve full capacity upfront so slot pushes during growth and release_seq never allocate.
        free_slots.reserve(static_cast<size_t>(new_cap));
        const size_t conv_slot_bytes = gdn_conv_slot_bytes();
        const size_t rec_slot_bytes = gdn_rec_slot_bytes();

        for (int g = 0; g < num_gdn_layers; ++g) {
            DeviceBuf nc, nr;
            nc.ensure(static_cast<size_t>(new_cap) * conv_slot_bytes);
            nr.ensure(static_cast<size_t>(new_cap) * rec_slot_bytes);
            if (pool_capacity > 0) {
                check_cuda(cudaMemcpyAsync(nc.ptr, gdn_conv_states[g].ptr,
                                           static_cast<size_t>(pool_capacity) * conv_slot_bytes,
                                           cudaMemcpyDeviceToDevice, stream), "grow gdn conv state");
                check_cuda(cudaMemcpyAsync(nr.ptr, gdn_rec_states[g].ptr,
                                           static_cast<size_t>(pool_capacity) * rec_slot_bytes,
                                           cudaMemcpyDeviceToDevice, stream), "grow gdn rec state");
            }
            check_cuda(cudaMemsetAsync(nc.as<uint8_t>() + static_cast<size_t>(pool_capacity) * conv_slot_bytes,
                                       0, static_cast<size_t>(new_cap - pool_capacity) * conv_slot_bytes, stream), "zero gdn conv");
            check_cuda(cudaMemsetAsync(nr.as<uint8_t>() + static_cast<size_t>(pool_capacity) * rec_slot_bytes,
                                       0, static_cast<size_t>(new_cap - pool_capacity) * rec_slot_bytes, stream), "zero gdn rec");
            gdn_conv_states[g] = std::move(nc);
            gdn_rec_states[g] = std::move(nr);
        }
        if (has_ple) {
            const size_t ple_slot_bytes = ple_conv_slot_bytes();
            DeviceBuf np;
            np.ensure(static_cast<size_t>(new_cap) * ple_slot_bytes);
            if (pool_capacity > 0) {
                check_cuda(cudaMemcpyAsync(np.ptr, ple_conv_state.ptr,
                                           static_cast<size_t>(pool_capacity) * ple_slot_bytes,
                                           cudaMemcpyDeviceToDevice, stream), "grow ple conv state");
            }
            check_cuda(cudaMemsetAsync(np.as<uint8_t>() + static_cast<size_t>(pool_capacity) * ple_slot_bytes,
                                       0, static_cast<size_t>(new_cap - pool_capacity) * ple_slot_bytes, stream), "zero ple conv");
            ple_conv_state = std::move(np);
            ple_hist_pool.resize(new_cap, std::vector<int64_t>(cfg.ngram_size - 1, static_cast<int64_t>(cfg.ple_eos_token_id)));
        }
        if (qsa_active) {
            const size_t qsa_slot_bytes = qsa_raw_k_slot_bytes();
            for (int i = 0; i < num_full_layers; ++i) {
                DeviceBuf nq;
                nq.ensure(static_cast<size_t>(new_cap) * qsa_slot_bytes);
                if (pool_capacity > 0) {
                    check_cuda(cudaMemcpyAsync(nq.ptr, qsa_raw_k_hist[i].ptr,
                                               static_cast<size_t>(pool_capacity) * qsa_slot_bytes,
                                               cudaMemcpyDeviceToDevice, stream), "grow qsa raw_k hist");
                }
                check_cuda(cudaMemsetAsync(nq.as<uint8_t>() + static_cast<size_t>(pool_capacity) * qsa_slot_bytes,
                                           0, static_cast<size_t>(new_cap - pool_capacity) * qsa_slot_bytes, stream), "zero qsa raw_k hist");
                qsa_raw_k_hist[i] = std::move(nq);
            }
        }
        if (tiered_prefetch.active()) {
            tiered_prefetch.grow_pool(new_cap, stream);
        }
        for (int i = new_cap - 1; i >= pool_capacity; --i) {
            free_slots.push_back(i);
        }
        pool_capacity = new_cap;
    }

    // Frees all recurrent pool device buffers before any reallocation to avoid a peak VRAM spike.
    // Caller must verify seq_map.empty() and synchronize compute stream + ple_stream.
    void reset_recurrent_pool_if_idle() {
        invalidate_decode();
        for (auto& buf : gdn_conv_states) buf.reset();
        for (auto& buf : gdn_rec_states) buf.reset();
        ple_conv_state.reset();
        for (auto& buf : qsa_raw_k_hist) buf.reset();
        tiered_prefetch.reset_pool();
        ple_hist_pool.clear();
        free_slots.clear();
        pool_capacity = 0;
    }

    void trim_recurrent_pool_if_idle(int keep_slots, cudaStream_t stream) {
        if (!seq_map.empty() || pool_capacity <= keep_slots) return;
        check_cuda(cudaStreamSynchronize(stream), "sync stream before recurrent pool trim");
        if (ple_stream) check_cuda(cudaStreamSynchronize(ple_stream), "sync ple stream before recurrent pool trim");
        if (tiered_prefetch.active()) {
            check_cuda(cudaStreamSynchronize(tiered_prefetch.prefetch_stream), "sync prefetch stream before recurrent pool trim");
        }
        reset_recurrent_pool_if_idle();
        if (keep_slots > 0) {
            grow_recurrent_pool(keep_slots, stream);
        }
    }

    SeqRecurrentSlot& get_or_alloc_seq(uint64_t seq_id, cudaStream_t stream) {
        auto it = seq_map.find(seq_id);
        if (it != seq_map.end()) return it->second;
        if (free_slots.empty()) {
            grow_recurrent_pool(pool_capacity + 1, stream);
        }
        int slot = free_slots.back();
        // Clear any stale predictor state before reusing a sequence slot (new seq, prefix or checkpoint restore).
        tiered_prefetch.invalidate_slot(slot, stream);
        SeqRecurrentSlot s;
        s.slot_idx = slot;
        auto [inserted, _] = seq_map.emplace(seq_id, std::move(s));
        free_slots.pop_back();
        return inserted->second;
    }

    int find_seq_slot(uint64_t seq_id) const {
        auto it = seq_map.find(seq_id);
        return (it == seq_map.end()) ? -1 : it->second.slot_idx;
    }

    void set_committed_len(uint64_t seq_id, uint32_t len) noexcept {
        auto it = seq_map.find(seq_id);
        if (it != seq_map.end()) it->second.committed_len = len;
    }

    uint32_t committed_len(uint64_t seq_id) const noexcept {
        auto it = seq_map.find(seq_id);
        return (it == seq_map.end()) ? 0u : it->second.committed_len;
    }

    bool seq_has_vision(uint64_t seq_id) const {
        auto it = seq_map.find(seq_id);
        return it != seq_map.end() && it->second.has_vision;
    }

    void release_seq(uint64_t seq_id) {
        auto it = seq_map.find(seq_id);
        if (it == seq_map.end()) return;
        if (ple_stream) cudaStreamSynchronize(ple_stream);
        free_slots.push_back(it->second.slot_idx);
        seq_map.erase(it);
    }

    template <typename State>
    static GatedResidualWeights load_hc_weights(State& st, const std::string& prefix, bool with_inject,
                                                int64_t hc, int64_t hc_h, int64_t rank) {
        GatedResidualWeights w;
        w.hc_norm = st.take_weight(prefix + ".hc_norm.weight", {hc_h});
        w.down = st.take_weight(prefix + ".input_mix_weight_down.weight", {rank, hc_h});
        w.up = st.take_weight(prefix + ".input_mix_weight_up.weight", {hc_h, rank});
        if (with_inject) {
            w.inject = st.take_weight(prefix + ".block_inject_weight.weight", {hc, hc_h});
        }
        return w;
    }

    template <typename State>
    void load_moe_weights(State& st, const std::string& p, Qwen4Layer& ly,
                          const OffloadPool::ExpertLayer* stage, bool allow_int8 = true,
                          int layer_idx = -1) {
        const int64_t H = model_cfg.hidden_size;
        const int64_t MOE_I = cfg.moe_intermediate_size;
        const int64_t SH_I = cfg.shared_expert_intermediate_size;
        const int64_t E = cfg.num_experts;
        ly.router_gate = st.take_weight(p + "mlp.gate.weight", {E, H});
        ly.shared_gate = st.take_weight(p + "mlp.shared_expert_gate.weight", {1, H});
        ly.sh_gate_proj = st.load_exl3({p + "mlp.shared_expert.gate_proj", SH_I}, static_cast<int>(H));
        ly.sh_up_proj = st.load_exl3({p + "mlp.shared_expert.up_proj", SH_I}, static_cast<int>(H));
        ly.sh_down_proj = st.load_exl3({p + "mlp.shared_expert.down_proj", H}, static_cast<int>(SH_I));

        if (st.use_fitq) {
            if (stage != nullptr) {
                throw std::runtime_error("FITQ routed MoE does not support staged expert offload");
            }
            std::vector<fitq::View> gu(static_cast<size_t>(E)), dn(static_cast<size_t>(E));
            ly.fitq_gu_w_mask = ly.fitq_dn_w_mask = 0;
            for (int64_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                gu[e] = st.load_exl3({ep + "gate_up", 2 * MOE_I}, static_cast<int>(H)).fitq;
                dn[e] = st.load_exl3({ep + "down", H}, static_cast<int>(MOE_I)).fitq;
                if (!gu[e].data || !dn[e].data ||
                    gu[e].rot_in != 128 || gu[e].rot_out != 128 ||
                    dn[e].rot_in != 128 || dn[e].rot_out != 128) {
                    throw std::runtime_error("FITQ routed expert requires rot_in=rot_out=128: " + ep);
                }
                ly.fitq_gu_w_mask |= fitq::grouped::code_bit(gu[e].words);
                ly.fitq_dn_w_mask |= fitq::grouped::code_bit(dn[e].words);
                if (e == 0) ly.fitq_gu_uniform_in_signs = gu[e].in_signs;
                else if (gu[e].in_signs != gu[0].in_signs) ly.fitq_gu_uniform_in_signs = nullptr;
            }
            const size_t bytes = static_cast<size_t>(E) * sizeof(fitq::View);
            ly.fitq_gate_up.ensure(bytes);
            ly.fitq_down.ensure(bytes);
            check_cuda(cudaMemcpyAsync(ly.fitq_gate_up.ptr, gu.data(), bytes, cudaMemcpyHostToDevice, st.stream),
                       "upload FITQ gate_up expert views");
            check_cuda(cudaMemcpyAsync(ly.fitq_down.ptr, dn.data(), bytes, cudaMemcpyHostToDevice, st.stream),
                       "upload FITQ down expert views");
            check_cuda(cudaStreamSynchronize(st.stream), "sync FITQ expert views");
            return;
        }

        ly.exp_gate.reserve(E);
        ly.exp_up.reserve(E);
        ly.exp_down.reserve(E);
        for (int64_t e = 0; e < E; ++e) {
            std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            ly.exp_gate.push_back(st.load_exl3({ep + "gate_proj", MOE_I}, static_cast<int>(H)));
            ly.exp_up.push_back(st.load_exl3({ep + "up_proj", MOE_I}, static_cast<int>(H)));
            ly.exp_down.push_back(st.load_exl3({ep + "down_proj", H}, static_cast<int>(MOE_I)));
        }
        // If this layer has both offloaded cold experts and GPU-resident experts,
        // carve a fixed-budget dynamic Clock-LRU hot-slot pool strictly from the
        // coldest GPU-resident experts' VRAM budget.
        uint32_t dyn_num_slots = 0;
        uint64_t dyn_budget_bytes = 0;
        std::vector<uint32_t> dyn_initial_hot;
        std::vector<uint8_t> is_staged_expert;
        if (layer_idx >= 0 && st.qwen4_offload &&
            static_cast<size_t>(layer_idx) < st.qwen4_offload->layer_cold_counts.size()) {
            const uint32_t c = st.qwen4_offload->layer_cold_counts[layer_idx];
            const uint32_t r = static_cast<uint32_t>(E) - c;
            const uint32_t* layer_order =
                st.qwen4_offload->expert_order.data() + static_cast<size_t>(layer_idx) * static_cast<size_t>(E);
            if (stage) {
                is_staged_expert.assign(static_cast<size_t>(E), 0u);
                for (uint32_t rank = 0; rank < c; ++rank) is_staged_expert[layer_order[rank]] = 1u;
            }
            if (c > 0 && r > 0) {
                const uint32_t k_tok = cfg.num_experts_per_tok;
                const uint32_t target_h = std::min<uint32_t>(
                    r, std::min<uint32_t>(qwen4_moe_cache::MAX_DYNAMIC_HOT_SLOTS,
                                          std::max<uint32_t>(k_tok, std::min<uint32_t>(c, r / 2u))));
                uint64_t budget_l = 0;
                size_t slot_stride = 0;
                auto aligned_expert_slot = [&](uint32_t e) {
                    return qwen4_moe_cache::align_up_256(ly.exp_gate[e].trellis.bytes) +
                           qwen4_moe_cache::align_up_256(ly.exp_up[e].trellis.bytes) +
                           qwen4_moe_cache::align_up_256(ly.exp_down[e].trellis.bytes);
                };
                for (uint32_t rank = 0; rank < c; ++rank) {
                    slot_stride = std::max(slot_stride, aligned_expert_slot(layer_order[rank]));
                }
                for (uint32_t rank = c; rank < c + target_h; ++rank) {
                    const uint32_t e = layer_order[rank];
                    budget_l += ly.exp_gate[e].trellis.bytes +
                                ly.exp_up[e].trellis.bytes +
                                ly.exp_down[e].trellis.bytes;
                    slot_stride = std::max(slot_stride, aligned_expert_slot(e));
                }
                const size_t scratch_vram = (moe_cache_scratch.capacity > 0) ? 0u : (
                    static_cast<size_t>(qwen4_moe_cache::MAX_EXPERTS) *
                        (sizeof(qwen4_moe_cache::ExpertPromoteDesc) + sizeof(uint32_t)) +
                    sizeof(uint32_t));
                const size_t meta_bytes = qwen4_moe_cache::MoeExpertCacheLayer::metadata_bytes(
                    static_cast<int>(E), static_cast<int>(target_h)) + scratch_vram;
                if (slot_stride > 0 && budget_l > meta_bytes &&
                    st.qwen4_offload->can_pin_dynamic_host(budget_l)) {
                    // For uniform-bitrate layers (`budget_l >= target_h * slot_stride`), give
                    // every migrated dynamic expert its own hot slot so prefill has zero
                    // orphaned host-read experts (metadata overhead is only ~10 KiB/layer).
                    const uint32_t raw_slots = static_cast<uint32_t>(budget_l / slot_stride);
                    const uint32_t n_slots = (raw_slots >= target_h)
                        ? target_h
                        : std::min<uint32_t>(target_h, static_cast<uint32_t>((budget_l - meta_bytes) / slot_stride));
                    if (n_slots > 0) {
                        uint64_t rem_host = budget_l;
                        auto migrate_to_host = [&](exl3::Matrix& m) {
                            const size_t nb = m.trellis.bytes;
                            auto alloc = st.qwen4_offload->allocate_dynamic_host(nb, rem_host);
                            check_cuda(cudaMemcpy(alloc.host, m.trellis.ptr, nb, cudaMemcpyDeviceToHost),
                                       "migrate dynamic MoE expert trellis to mapped host");
                            m.trellis = DeviceBuf::view(alloc.device, nb);
                        };
                        dyn_initial_hot.reserve(n_slots);
                        for (uint32_t rank = c; rank < c + target_h; ++rank) {
                            const uint32_t e = layer_order[rank];
                            migrate_to_host(ly.exp_gate[e]);
                            migrate_to_host(ly.exp_up[e]);
                            migrate_to_host(ly.exp_down[e]);
                            if (rank >= c + target_h - n_slots) {
                                dyn_initial_hot.push_back(e);
                            }
                        }
                        dyn_num_slots = n_slots;
                        const size_t layer_meta = qwen4_moe_cache::MoeExpertCacheLayer::metadata_bytes(
                            static_cast<int>(E), static_cast<int>(n_slots));
                        dyn_budget_bytes = (raw_slots >= target_h)
                            ? (static_cast<uint64_t>(n_slots) * slot_stride + layer_meta)
                            : (budget_l - scratch_vram);
                    }
                }
            }
        }

        const bool want_int8_rms = allow_int8 && moe_int8_supported &&
            H == 2048 && MOE_I == 512 && cfg.num_experts_per_tok == 8;
        build_ptr_table(ly.exp_gate, ly.direct.gate, ly.staged.gate, stage, st.stream, want_int8_rms,
                        stage ? &is_staged_expert : nullptr);
        build_ptr_table(ly.exp_up, ly.direct.up, ly.staged.up, stage, st.stream, want_int8_rms,
                        stage ? &is_staged_expert : nullptr);
        build_ptr_table(ly.exp_down, ly.direct.down, ly.staged.down, stage, st.stream, false,
                        stage ? &is_staged_expert : nullptr);

        if (dyn_num_slots > 0) {
            std::vector<const uint32_t*> h_gate(E, nullptr), h_up(E, nullptr), h_down(E, nullptr);
            std::vector<uint32_t> g_bytes(E, 0), u_bytes(E, 0), d_bytes(E, 0);
            for (int64_t e = 0; e < E; ++e) {
                const bool is_dyn = !ly.exp_gate[e].trellis.owned;
                if (!is_dyn) continue;
                if (ly.exp_up[e].trellis.owned || ly.exp_down[e].trellis.owned) {
                    throw std::runtime_error("inconsistent offload ownership across expert projections");
                }
                if (ly.exp_gate[e].trellis.bytes > UINT32_MAX ||
                    ly.exp_up[e].trellis.bytes > UINT32_MAX ||
                    ly.exp_down[e].trellis.bytes > UINT32_MAX) {
                    throw std::runtime_error("expert trellis byte size exceeds uint32_t");
                }
                h_gate[e] = ly.exp_gate[e].trellis.as<uint32_t>();
                h_up[e]   = ly.exp_up[e].trellis.as<uint32_t>();
                h_down[e] = ly.exp_down[e].trellis.as<uint32_t>();
                g_bytes[e] = static_cast<uint32_t>(ly.exp_gate[e].trellis.bytes);
                u_bytes[e] = static_cast<uint32_t>(ly.exp_up[e].trellis.bytes);
                d_bytes[e] = static_cast<uint32_t>(ly.exp_down[e].trellis.bytes);
            }
            // Ensure default-stream pointer table uploads from build_ptr_table have landed
            // before warmfill mutates `ly.direct.*.trellis` on non-blocking `st.stream`.
            check_cuda(cudaStreamSynchronize(0), "sync expert ptr tables before cache warmfill");
            ly.expert_cache.init(
                static_cast<int>(E), static_cast<int>(dyn_num_slots),
                h_gate, h_up, h_down, g_bytes, u_bytes, d_bytes,
                ly.direct.gate.trellis.as<const uint32_t*>(),
                ly.direct.up.trellis.as<const uint32_t*>(),
                ly.direct.down.trellis.as<const uint32_t*>(),
                dyn_initial_hot,
                static_cast<size_t>(dyn_budget_bytes),
                st.stream);
            moe_cache_scratch.ensure(qwen4_moe_cache::MAX_EXPERTS);

            // Point column-major staged prefill tables (`ly.staged`) at T1's GPU hot slots
            // for initial-hot dynamic experts so staged prefill never reads them over PCIe.
            if (stage) {
                auto rebind_staged = [&](const std::vector<exl3::Matrix>& mats,
                                         ExpertPtrTable& staged_tab, size_t proj_idx) {
                    std::vector<const uint32_t*> tr(static_cast<size_t>(E));
                    for (int64_t e = 0; e < E; ++e) {
                        if (mats[e].trellis.owned) {
                            tr[e] = mats[e].trellis.as<uint32_t>();
                        } else if (!is_staged_expert.empty() && is_staged_expert[e] != 0u) {
                            const auto off = uintptr_t(mats[e].trellis.ptr) - uintptr_t(stage->base.device);
                            tr[e] = reinterpret_cast<const uint32_t*>(stage->staged + off);
                        } else if (ly.expert_cache.initial_slot_of(static_cast<int>(e)) >= 0) {
                            tr[e] = ly.expert_cache.initial_slot_ptr(static_cast<int>(e), proj_idx);
                        } else {
                            tr[e] = mats[e].trellis.as<uint32_t>();
                        }
                    }
                    check_cuda(cudaMemcpy(staged_tab.trellis.ptr, tr.data(), staged_tab.trellis.bytes,
                                          cudaMemcpyHostToDevice),
                               "rebind staged expert trellis ptrs to GPU hot slots");
                };
                rebind_staged(ly.exp_gate, ly.staged.gate, 0);
                rebind_staged(ly.exp_up, ly.staged.up, 1);
                rebind_staged(ly.exp_down, ly.staged.down, 2);
            }
        }
    }

    template <typename State>
    void load_full_layer_weights(State& st, const std::string& p, Qwen4Layer& ly, bool& saw_indexer,
                                 const OffloadPool::ExpertLayer* stage = nullptr,
                                 bool allow_int8_moe = false,
                                 int layer_idx = -1) {
        const int64_t H = model_cfg.hidden_size;
        const int64_t HC = cfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = cfg.hc_lowrank;
        const int64_t NH = model_cfg.num_attention_heads;
        const int64_t NKV = model_cfg.num_key_value_heads;
        const int64_t D = model_cfg.head_dim;

        ly.is_full = true;
        ly.attn_hc = load_hc_weights(st, p + "attn_hyper_connection", true, HC, HC_H, RANK);
        ly.mlp_hc = load_hc_weights(st, p + "mlp_hyper_connection", true, HC, HC_H, RANK);

        ly.q_norm = st.take_weight(p + "self_attn.q_norm.weight", {D});
        ly.k_norm = st.take_weight(p + "self_attn.k_norm.weight", {D});
        ly.q_proj = st.load_exl3({p + "self_attn.q_proj", NH * 2 * D}, static_cast<int>(H));
        ly.k_proj = st.load_exl3({p + "self_attn.k_proj", NKV * D}, static_cast<int>(H));
        ly.v_proj = st.load_exl3({p + "self_attn.v_proj", NKV * D}, static_cast<int>(H));
        ly.o_proj = st.load_exl3({p + "self_attn.o_proj", H}, static_cast<int>(NH * D));
        std::string ip = p + "self_attn.indexer.";
        if (st.use_fitq ? st.has_fitq_matrix(ip + "index_qk_proj.weight")
                        : (st.raw_weights.count(ip + "index_qk_proj.trellis") != 0)) {
            int64_t idx_dk = cfg.indexer_head_dim;
            int64_t idx_out = (static_cast<int64_t>(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * idx_dk;
            ly.idx_qk_proj = st.load_exl3({ip + "index_qk_proj", idx_out}, static_cast<int>(H));
            ly.idx_q_norm = st.take_weight(ip + "q_layernorm.weight", {idx_dk});
            ly.idx_k_norm = st.take_weight(ip + "k_layernorm.weight", {idx_dk});
            ly.has_indexer = true;
            saw_indexer = true;
        }

        load_moe_weights(st, p, ly, stage, allow_int8_moe, layer_idx);
    }

    template <typename State>
    void finalize(State& st, uint32_t num_kv_blocks, uint32_t block_size,
                  bool enable_vision, bool has_mtp = false) {
        model_cfg = st.cfg;
        if (!st.use_exl3 && !st.use_fitq) {
            throw std::runtime_error("Qwen4-35B-A3B currently requires an EXL3 or FITQ quantized checkpoint");
        }
        if (cfg.linear_key_head_dim != 128 || cfg.linear_value_head_dim != 128) {
            throw std::runtime_error("Qwen4 GDN requires 128-dim linear attention heads");
        }
        if (cfg.linear_conv_kernel_dim == 0 || cfg.linear_conv_kernel_dim > 8) {
            throw std::runtime_error("Qwen4 GDN linear_conv_kernel_dim must be in 1..8");
        }
        if (cfg.ple_layer_idx >= 0) {
            if (cfg.ple_conv_kernel_size == 0 || cfg.ple_conv_kernel_size > 8 ||
                (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size > PLE_MAX_HISTORY) {
                throw std::runtime_error("Qwen4 PLE conv dimensions exceed kernel limits");
            }
        }
        if (cfg.num_experts == 0 || cfg.num_experts > 512 ||
            cfg.num_experts_per_tok == 0 || cfg.num_experts_per_tok > 16 ||
            cfg.num_experts_per_tok > cfg.num_experts) {
            throw std::runtime_error("unsupported Qwen4 MoE expert counts");
        }
        if (cfg.rotary_dim == 0 || (cfg.rotary_dim & 1U) != 0 || cfg.rotary_dim > model_cfg.head_dim) {
            throw std::runtime_error("unsupported Qwen4 rotary_dim");
        }

        // Fast-fail host pinned RAM check before uploading weights or allocating any tiered layer.
        if (tiered_kv_active()) {
            size_t planned_full = 0;
            for (uint32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
                if ((cfg.layer_is_full_mask >> l) & 1ULL) ++planned_full;
            }
            const size_t total_layers = planned_full + (has_mtp ? 1u : 0u);
            const size_t total_host_bytes = total_layers * 2u * kv_layer_bytes(num_kv_blocks, block_size);
            tiered_cache::check_host_pinned_budget(total_host_bytes);
        }

        const int64_t V = model_cfg.vocab_size;
        const int64_t H = model_cfg.hidden_size;
        const int64_t HC = cfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = cfg.hc_lowrank;
        const int64_t NH = model_cfg.num_attention_heads;
        const int64_t NKV = model_cfg.num_key_value_heads;
        const int64_t D = model_cfg.head_dim;
        const int64_t NK = cfg.linear_num_key_heads;
        const int64_t NV = cfg.linear_num_value_heads;
        const int64_t DK = cfg.linear_key_head_dim;
        const int64_t DV = cfg.linear_value_head_dim;

        fdim_qkv = static_cast<int>(2 * NK * DK + NV * DV);
        v_dim = static_cast<int>(NV * DV);

        st.load_qwen4_embed_tokens(V, H);
        st.lm_head = st.load_linear(H, {{"lm_head", V}}, nullptr);

        final_mixer = load_hc_weights(st, "model.hyper_connection_mixer", false, HC, HC_H, RANK);

        if (cfg.ple_layer_idx >= 0) {
            std::string ple_pfx = "model.layers." + std::to_string(cfg.ple_layer_idx) + ".ple";
            ple_w.key_proj = st.take_weight(ple_pfx + ".key_proj.weight", {HC_H, static_cast<int64_t>(cfg.ple_embed_dim)});
            ple_w.value_proj = st.take_weight(ple_pfx + ".value_proj.weight", {H, static_cast<int64_t>(cfg.ple_embed_dim)});
            ple_w.norm_key = st.take_weight(ple_pfx + ".norm_key.weight", {HC_H});
            ple_w.norm_query = st.take_weight(ple_pfx + ".norm_query.weight", {HC_H});
            ple_w.norm_conv = st.take_weight(ple_pfx + ".norm_conv.weight", {HC_H});
            ple_w.conv1d = st.take_weight(ple_pfx + ".conv1d.weight", {HC_H, 1, static_cast<int64_t>(cfg.ple_conv_kernel_size)});
            ple_conv_state_len = static_cast<int>((cfg.ple_conv_kernel_size - 1) * cfg.ngram_size);

            if (st.use_fitq) {
                ngram.open_fitq(static_cast<int>(cfg.ple_layer_idx),
                                static_cast<int>(cfg.ngram_size),
                                static_cast<int>(cfg.heads_per_ngram),
                                static_cast<int>(cfg.ple_embed_dim),
                                static_cast<int64_t>(cfg.ple_eos_token_id));
            } else {
                std::string ngram_path = model_dir + "/ngram_embedding.safetensors";
                ngram.open(ngram_path, static_cast<int>(cfg.ngram_size), static_cast<int>(cfg.heads_per_ngram),
                           static_cast<int>(cfg.ple_embed_dim), static_cast<int64_t>(cfg.ple_eos_token_id));
            }
            check_cuda(cudaStreamCreateWithFlags(&ple_stream, cudaStreamNonBlocking), "create ple stream");
            for (int i = 0; i < 2; ++i) {
                check_cuda(cudaEventCreateWithFlags(&ple_ready[i], cudaEventDisableTiming), "create ple ready event");
            }
            has_ple = true;
        } else if (st.use_fitq && ngram.has_fitq_files()) {
            throw std::runtime_error("FITQ ngram table files registered for model without PLE layer");
        }

        num_full_layers = 0;
        num_gdn_layers = 0;
        topology = sparse_index::LayerTopologyDesc::from_mask(
            cfg.layer_is_full_mask,
            static_cast<int>(model_cfg.num_hidden_layers),
            static_cast<uint32_t>(HC_H * sizeof(float)));
        moe_int8_supported = model_cfg.int8_prefill && moe_grouped_int8_device_supported();
        layers.resize(model_cfg.num_hidden_layers);
        for (uint32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            Qwen4Layer& ly = layers[l];
            ly.is_full = ((cfg.layer_is_full_mask >> l) & 1ULL) != 0;

            const auto* stage = st.qwen4_offload && !st.qwen4_offload->layers.empty()
                ? &st.qwen4_offload->layers[l] : nullptr;
            if (ly.is_full) {
                ly.full_idx = num_full_layers++;
                load_full_layer_weights(st, p, ly, has_qsa, stage, true, static_cast<int>(l));
                continue;
            }

            ly.attn_hc = load_hc_weights(st, p + "attn_hyper_connection", true, HC, HC_H, RANK);
            ly.mlp_hc = load_hc_weights(st, p + "mlp_hyper_connection", true, HC, HC_H, RANK);
            ly.gdn_idx = num_gdn_layers++;
            ly.gdn_qkv = st.load_exl3({p + "linear_attn.in_proj_qkv", fdim_qkv}, static_cast<int>(H));
            ly.gdn_z = st.load_exl3({p + "linear_attn.in_proj_z", v_dim}, static_cast<int>(H));
            ly.gdn_out = st.load_exl3({p + "linear_attn.out_proj", H}, v_dim);
            ly.gdn_b = st.take_weight(p + "linear_attn.in_proj_b.weight", {NV, H});
            ly.gdn_a = st.take_weight(p + "linear_attn.in_proj_a.weight", {NV, H});
            ly.gdn_conv1d = st.take_weight(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(cfg.linear_conv_kernel_dim)});
            ly.gdn_a_log = st.take_weight(p + "linear_attn.A_log", {NV});
            ly.gdn_dt_bias = st.take_weight(p + "linear_attn.dt_bias", {NV});
            ly.gdn_norm = st.take_weight(p + "linear_attn.norm.weight", {DV});

            load_moe_weights(st, p, ly, stage, true, static_cast<int>(l));
        }
        check_cuda(cudaStreamSynchronize(st.stream), "finalize qwen4 weights");
        if (!st.use_fitq && st.qwen4_offload && st.qwen4_offload->placement.experts > 0) {
            const int E_cnt = static_cast<int>(cfg.num_experts);
            std::vector<moe_prefetch::LayerExpertSpec> specs(model_cfg.num_hidden_layers);
            for (uint32_t l = 0; l < model_cfg.num_hidden_layers; ++l) {
                const Qwen4Layer& ly = layers[l];
                auto& sp = specs[l];
                sp.base_gate_ptrs = ly.direct.gate.trellis.as<const uint32_t*>();
                sp.base_up_ptrs = ly.direct.up.trellis.as<const uint32_t*>();
                sp.base_down_ptrs = ly.direct.down.trellis.as<const uint32_t*>();
                sp.static_resident.resize(static_cast<size_t>(E_cnt));
                sp.gate_bytes.resize(static_cast<size_t>(E_cnt));
                sp.up_bytes.resize(static_cast<size_t>(E_cnt));
                sp.down_bytes.resize(static_cast<size_t>(E_cnt));
                for (int e = 0; e < E_cnt; ++e) {
                    const bool res = ly.exp_gate[e].trellis.owned &&
                                     ly.exp_up[e].trellis.owned &&
                                     ly.exp_down[e].trellis.owned;
                    sp.static_resident[e] = res ? 1u : 0u;
                    sp.gate_bytes[e] = static_cast<uint32_t>(ly.exp_gate[e].trellis.bytes);
                    sp.up_bytes[e] = static_cast<uint32_t>(ly.exp_up[e].trellis.bytes);
                    sp.down_bytes[e] = static_cast<uint32_t>(ly.exp_down[e].trellis.bytes);
                }
            }
            // Auto-policy: avoid polluting active T1 Clock-LRU hot slots with un-tuned
            // L-1 false positives unless explicitly requested via PERFUSE_MOE_PREFETCH=1.
            // Layers without T1 hot slots (e.g. 100%-offloaded layers) always use L-1
            // staging prefetch by default.
            moe_prefetch::PrefetchConfig pcfg{};
            moe_prefetch::BonusConfig bcfg{};
            moe_prefetch::load_config_from_env(pcfg, bcfg);
            const char* env_pref = std::getenv("PERFUSE_MOE_PREFETCH");
            const bool explicit_prefetch = (env_pref && *env_pref);
            const bool enable_cached_prefetch = explicit_prefetch && pcfg.enable_prefetch;
            moe_prefetch.sink.configure(layers, specs, enable_cached_prefetch);
            if (!explicit_prefetch) {
                pcfg.enable_prefetch = moe_prefetch.sink.need_fallback;
            }
            moe_prefetch.init(
                static_cast<int>(model_cfg.num_hidden_layers),
                static_cast<int>(model_cfg.hidden_size),
                E_cnt,
                static_cast<int>(cfg.num_experts_per_tok),
                specs, st.stream, &pcfg, &bcfg);
            if (moe_prefetch.bonus_enabled()) {
                moe_prefetch.sink.ensure_bonus_mask(E_cnt);
            }
        }
        if (model_cfg.int8_prefill && std::none_of(layers.begin(), layers.end(), [&](const auto& ly) {
                return ly.is_full
                    ? int8_prefill::supported(ly.q_proj, H) || int8_prefill::supported(ly.o_proj, NH * D)
                    : int8_prefill::supported(ly.gdn_qkv, H) || int8_prefill::supported(ly.gdn_z, H) ||
                      int8_prefill::supported(ly.gdn_out, v_dim);
            })) {
            throw std::runtime_error("--int8-prefill requires compatible 4/5/6-bit mul1 attention projections");
        }

        // Partial RoPE cos/sin cache (rotary_dim / 2 frequencies).
        size_t half_r = cfg.rotary_dim / 2;
        size_t rope_elems = static_cast<size_t>(model_cfg.max_seq_len) * half_r;
        std::vector<double> inv_freq(half_r);
        for (size_t j = 0; j < half_r; ++j) {
            inv_freq[j] = 1.0 / std::pow(static_cast<double>(model_cfg.rope_theta),
                                         static_cast<double>(2 * j) / static_cast<double>(cfg.rotary_dim));
        }
        std::vector<fp16> host_cos(rope_elems), host_sin(rope_elems);
        for (uint32_t pos = 0; pos < model_cfg.max_seq_len; ++pos) {
            for (size_t j = 0; j < half_r; ++j) {
                float angle = static_cast<float>(static_cast<double>(pos) * inv_freq[j]);
                host_cos[static_cast<size_t>(pos) * half_r + j] = __float2half(std::cos(angle));
                host_sin[static_cast<size_t>(pos) * half_r + j] = __float2half(std::sin(angle));
            }
        }
        st.cos_cache.ensure(rope_elems * sizeof(fp16));
        st.sin_cache.ensure(rope_elems * sizeof(fp16));
        check_cuda(cudaMemcpy(st.cos_cache.ptr, host_cos.data(), rope_elems * sizeof(fp16), cudaMemcpyHostToDevice), "upload qwen4 cos");
        check_cuda(cudaMemcpy(st.sin_cache.ptr, host_sin.data(), rope_elems * sizeof(fp16), cudaMemcpyHostToDevice), "upload qwen4 sin");

        if (cfg.indexer_compress_ratio == 0 || cfg.indexer_budget < cfg.indexer_compress_ratio) {
            throw std::runtime_error("invalid QSA indexer budget/compress_ratio");
        }
        qsa_block_topk = static_cast<int>(cfg.indexer_budget / cfg.indexer_compress_ratio);
        qsa_sparse_threshold = static_cast<int>(cfg.indexer_compress_ratio * qsa_block_topk + cfg.indexer_compress_ratio - 1);
        uint64_t kv_cap = static_cast<uint64_t>(num_kv_blocks) * static_cast<uint64_t>(block_size);
        qsa_effective_cap = static_cast<uint32_t>(std::min<uint64_t>(model_cfg.max_seq_len, kv_cap));
        qsa_active = (num_full_layers > 0) && (qsa_effective_cap > static_cast<uint32_t>(qsa_sparse_threshold));

        // KV cache only for full_attention layers!
        if (tiered_kv_active()) {
            st.k_cache.clear();
            st.v_cache.clear();
            tiered_kv.clear();
            tiered_kv_pool.reset();
            const uint32_t slot_tokens = tiered_slot_tokens(block_size);
            const uint32_t sub_per_block = block_size / slot_tokens;
            if (num_full_layers > 0) {
                tiered_kv_pool.init(num_full_layers, tiered_kv_blocks,
                                    model_cfg.num_key_value_heads, block_size, slot_tokens);
                tiered_kv.resize(num_full_layers);
                for (int i = 0; i < num_full_layers; ++i) {
                    tiered_kv[i].init_with_gpu_slices(
                        num_kv_blocks, tiered_kv_blocks,
                        model_cfg.num_key_value_heads, block_size, st.stream,
                        tiered_kv_pool.slice_k(i), tiered_kv_pool.slice_v(i),
                        slot_tokens);
                }
            }
            const int max_gpu_slots = (num_full_layers > 0)
                ? tiered_kv_pool.total_gpu_slots
                : static_cast<int>(tiered_kv_blocks * sub_per_block);
            tiered_promote_scratch.ensure(std::min<int>(max_gpu_slots, tiered_cache::PROMOTE_MAX_COLD_QUEUE));
        } else {
            tiered_kv.clear();
            tiered_kv_pool.reset();
            tiered_promote_scratch.reset();
            size_t layer_kv_bytes = kv_layer_bytes(num_kv_blocks, block_size);
            st.k_cache.resize(num_full_layers);
            st.v_cache.resize(num_full_layers);
            for (int i = 0; i < num_full_layers; ++i) {
                st.k_cache[i].ensure(layer_kv_bytes);
                st.v_cache[i].ensure(layer_kv_bytes);
            }
        }

        if (qsa_active) {
            if (!has_qsa) {
                throw std::runtime_error("long-context Qwen4 (> " + std::to_string(qsa_sparse_threshold) +
                                         " tokens) requires QSA indexer weights");
            }
            if (cfg.indexer_kv_heads != 1 || cfg.indexer_n_heads == 0 ||
                cfg.indexer_head_dim == 0 || cfg.indexer_head_dim > 256 ||
                (cfg.indexer_head_dim % 32) != 0 ||
                cfg.indexer_n_heads * cfg.indexer_head_dim > 1024 ||
                cfg.rotary_dim > cfg.indexer_head_dim ||
                (block_size % cfg.indexer_compress_ratio) != 0) {
                throw std::runtime_error("unsupported QSA indexer geometry for block_size");
            }
            for (const auto& ly : layers) {
                if (ly.is_full && !ly.has_indexer) {
                    throw std::runtime_error("incomplete QSA indexer weights across full_attention layers");
                }
            }
            qsa_hist_len = next_pow2_int(QSA_MAX_ROLLBACK + static_cast<int>(cfg.indexer_compress_ratio));
            const size_t num_pools = static_cast<size_t>(num_kv_blocks) * (block_size / cfg.indexer_compress_ratio);
            qsa_raw_k_hist.resize(num_full_layers);
            qsa_pooled_k.resize(num_full_layers);
            for (int i = 0; i < num_full_layers; ++i) {
                qsa_pooled_k[i].alloc(num_pools, static_cast<int>(cfg.indexer_head_dim));
            }
            if (enable_vision) {
                qsa_pos_cache.ensure(num_pools * sizeof(QsaRopePos));
                check_cuda(cudaMemsetAsync(qsa_pos_cache.ptr, 0, qsa_pos_cache.bytes, st.stream),
                           "zero qsa_pos_cache");
            }
        }
        if (enable_vision) {
            const size_t half_r = cfg.rotary_dim / 2;
            if (size_t(cfg.mrope_t) + cfg.mrope_h + cfg.mrope_w != half_r ||
                3 * size_t(cfg.mrope_h) > half_r + 1 || 3 * size_t(cfg.mrope_w) > half_r) {
                throw std::runtime_error("unsupported Qwen4 interleaved MRoPE section");
            }
        }

        if (tiered_kv_active() && qsa_active) {
            const uint32_t slot_tokens = tiered_slot_tokens(block_size);
            const int max_gpu_slots = static_cast<int>(tiered_kv_blocks * (block_size / slot_tokens));
            tiered_prefetch.init(
                topology,
                static_cast<int>(cfg.indexer_n_heads),
                static_cast<int>(cfg.indexer_head_dim),
                qsa_block_topk,
                qsa_sparse_threshold,
                max_gpu_slots);
        } else {
            tiered_prefetch.destroy();
        }

        if (num_gdn_layers > 0) {
            check_cuda(gdn_prefill::configure_chunk_scan_d128(), "configure GDN chunk scan shared memory");
        }
        gdn_conv_states.resize(num_gdn_layers);
        gdn_rec_states.resize(num_gdn_layers);
        grow_recurrent_pool(1, st.stream);

        if (hc_prefill_geom_ok() && RANK == hc_prefill::FUSED_UP_RANK) {
            check_cuda(hc_prefill::configure_fused_up_collapse(hc_fused_up_ok),
                       "configure fused HC up projection");
        }
        st.cublas_workspace.ensure(st.WORKSPACE_BYTES);
        if (uses_d256_gqa8()) {
            bool tc_ok = false;
            const auto query = use_int4_kv
                ? (tiered_kv_active() ? qwen4_attn::query_tc_prefill_supported<true, true>
                                      : qwen4_attn::query_tc_prefill_supported<true, false>)
                : qwen4_attn::query_tc_prefill_supported<false, false>;
            check_cuda(query(tc_ok), "query qwen4 TC prefill support");
            const uint64_t kv_slots = static_cast<uint64_t>(num_kv_blocks) * NKV * block_size;
            attn_tc_prefill_ok = tc_ok && kv_slots <= static_cast<uint64_t>(INT_MAX);
        }
        ensure_scratchpads(st, 64, 1, 1, static_cast<size_t>(st.graph_max_blocks));
        for (auto& slot : st.slots) {
            slot.init();
            slot.metadata.ensure(st.d_meta_packed.bytes);
            slot.snapshot.ensure(st.out_tokens_dev.bytes);
            slot.tokens.ensure(st.out_tokens_dev.bytes);
        }
#if defined(__HIP_PLATFORM_AMD__)
        if (model_cfg.int8_prefill && !st.use_fitq) {
            const int H_i = static_cast<int>(H);
            const int Q_in = static_cast<int>(NH * D);
            const int SH_I_i = static_cast<int>(cfg.shared_expert_intermediate_size);
            const int KV_out = static_cast<int>(model_cfg.num_key_value_heads * D);
            const bool has_offload = st.qwen4_offload != nullptr;
            const bool has_expert_offload = st.qwen4_offload && st.qwen4_offload->placement.experts > 0;

            size_t free_b = 0, total_b = 0;
            check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo(AMD INT8 DualView)");

            // Priority 1: Allocate MoE INT8 DualView (~30 GiB on 35B) first so
            // optional dense W_eff views can never crowd out MoE INT8 prepacking.
            const int E_i = static_cast<int>(cfg.num_experts);
            const int MOE_I_i = static_cast<int>(cfg.moe_intermediate_size);
            const int K_i = static_cast<int>(cfg.num_experts_per_tok);
            if (moe_int8_supported && !has_expert_offload && H_i == 2048 && MOE_I_i == 512 && K_i == 8) {
                size_t moe_need = 0;
                for (auto& ly : layers) {
                    if (moe_int8_compatible(ly.direct.gate) &&
                        moe_int8_compatible(ly.direct.up) &&
                        moe_int8_compatible(ly.direct.down) &&
                        ly.direct.gate.uniform_rate2 == ly.direct.up.uniform_rate2 &&
                        ly.direct.gate.suh_rms.ptr && ly.direct.up.suh_rms.ptr) {
                        moe_need += moe_int8_prepack_bytes(ly.direct.gate, E_i, H_i, MOE_I_i);
                        moe_need += moe_int8_prepack_bytes(ly.direct.up, E_i, H_i, MOE_I_i);
                        moe_need += moe_int8_prepack_bytes(ly.direct.down, E_i, MOE_I_i, H_i);
                    }
                }
                constexpr size_t kMoeHeadroom = 8ULL << 30;
                if (moe_need > 0 && free_b >= moe_need + kMoeHeadroom) {
                    for (auto& ly : layers) {
                        if (moe_int8_compatible(ly.direct.gate) &&
                            moe_int8_compatible(ly.direct.up) &&
                            moe_int8_compatible(ly.direct.down) &&
                            ly.direct.gate.uniform_rate2 == ly.direct.up.uniform_rate2 &&
                            ly.direct.gate.suh_rms.ptr && ly.direct.up.suh_rms.ptr) {
                            prepack_moe_int8_table(st.stream, ly.direct.gate, E_i, H_i, MOE_I_i);
                            prepack_moe_int8_table(st.stream, ly.direct.up, E_i, H_i, MOE_I_i);
                            prepack_moe_int8_table(st.stream, ly.direct.down, E_i, MOE_I_i, H_i);
                        }
                    }
                    check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo(post-MoE INT8)");
                }
            }

            // Priority 2: Prepack dense INT8 DualViews.
            auto for_each_dense = [&](auto&& fn) {
                for (auto& ly : layers) {
                    if (ly.is_full) {
                        fn(ly.q_proj, H_i);
                        fn(ly.o_proj, Q_in);
                    } else {
                        fn(ly.gdn_qkv, H_i);
                        fn(ly.gdn_z, H_i);
                        fn(ly.gdn_out, v_dim);
                    }
                    fn(ly.sh_gate_proj, H_i);
                    fn(ly.sh_up_proj, H_i);
                }
            };
            size_t dense_need = 0;
            for_each_dense([&](exl3::Matrix& m, int in_dim) {
                dense_need += int8_prefill::prepack_dense_bytes(m, in_dim);
            });
            constexpr size_t kDenseHeadroom = 4ULL << 30;
            if (dense_need > 0 && free_b >= dense_need + kDenseHeadroom) {
                for_each_dense([&](exl3::Matrix& m, int in_dim) {
                    int8_prefill::prepack_dense_matrix(st.stream, m, in_dim);
                });
                check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo(post-dense INT8)");
            }

            // Priority 3: Selective folded FP16 W_eff companion views (~120 MiB on 35B)
            // for narrow projections that otherwise fall back to online EXL3 (sh_down,
            // k_proj, v_proj), gated on zero-offload, full-model shape, and 8 GiB headroom.
            if (!has_offload && H_i == 2048 && SH_I_i == 512) {
                const bool kv_weff_shape_ok = KV_out > 0 && KV_out <= 512 && (KV_out & 127) == 0;
                size_t weff_need = 0;
                for (auto& ly : layers) {
                    if (int8_prefill::weff_supported(ly.sh_down_proj, SH_I_i) &&
                        ly.sh_down_proj.outputs == H_i) {
                        weff_need += int8_prefill::weff_bytes(ly.sh_down_proj, SH_I_i);
                    }
                    if (ly.is_full && kv_weff_shape_ok &&
                        int8_prefill::weff_supported(ly.k_proj, H_i) &&
                        int8_prefill::weff_supported(ly.v_proj, H_i) &&
                        ly.k_proj.outputs == KV_out && ly.v_proj.outputs == KV_out) {
                        weff_need += int8_prefill::weff_bytes(ly.k_proj, H_i);
                        weff_need += int8_prefill::weff_bytes(ly.v_proj, H_i);
                    }
                }
                constexpr size_t kWeffHeadroom = 8ULL << 30;
                if (weff_need > 0 && free_b >= weff_need + kWeffHeadroom) {
                    for (auto& ly : layers) {
                        if (int8_prefill::weff_supported(ly.sh_down_proj, SH_I_i) &&
                            ly.sh_down_proj.outputs == H_i) {
                            int8_prefill::prepack_weff_matrix(st.stream, ly.sh_down_proj, SH_I_i);
                        }
                        if (ly.is_full && kv_weff_shape_ok &&
                            int8_prefill::weff_supported(ly.k_proj, H_i) &&
                            int8_prefill::weff_supported(ly.v_proj, H_i) &&
                            ly.k_proj.outputs == KV_out && ly.v_proj.outputs == KV_out) {
                            int8_prefill::prepack_weff_matrix(st.stream, ly.k_proj, H_i);
                            int8_prefill::prepack_weff_matrix(st.stream, ly.v_proj, H_i);
                        }
                    }
                }
            }
        }
#endif
        check_cuda(cudaStreamSynchronize(st.stream), "sync qwen4 init");
    }

    template <typename State>
    void ensure_scratchpads(State& st, size_t T, size_t NS, size_t num_seqs, size_t bt_elems,
                            VerifyCapture* verify = nullptr, size_t full_T = 0) try {
        const size_t meta_T = full_T > T ? full_T : T;
        const size_t H = model_cfg.hidden_size;
        const size_t HC = cfg.hc_count;
        const size_t HC_H = HC * H;
        const size_t RANK = cfg.hc_lowrank;
        const size_t NH = model_cfg.num_attention_heads;
        const size_t NKV = model_cfg.num_key_value_heads;
        const size_t D = model_cfg.head_dim;
        const size_t Q_DIM = NH * D;
        const size_t KV_DIM = NKV * D;
        const size_t V = model_cfg.vocab_size;
        const size_t K = cfg.num_experts_per_tok;
        const size_t MOE_I = cfg.moe_intermediate_size;
        const size_t SH_I = cfg.shared_expert_intermediate_size;

        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        const size_t NS_pad = (std::max<size_t>(NS, 1) + 15) & ~static_cast<size_t>(15);
        const size_t max_in_k = std::max<size_t>({H, Q_DIM, static_cast<size_t>(v_dim), MOE_I, SH_I});
        const size_t idx_out = qsa_active ? (size_t(cfg.indexer_n_heads) + cfg.indexer_kv_heads) * cfg.indexer_head_dim : 0;
        const size_t max_out_n = std::max<size_t>({static_cast<size_t>(fdim_qkv), 2 * Q_DIM, KV_DIM, idx_out, H, SH_I});

        const size_t rows = std::min<size_t>(T_pad, exl3::chunk_rows);
        const size_t samples = std::min<size_t>(NS_pad, exl3::chunk_rows);
        // The MTP hidden projection processes HC rows per token on the same workspace.
        const size_t mtp_elems = capture_mtp_hidden ? std::min((T * HC + 15) & ~size_t(15), size_t(exl3::chunk_rows)) * H : 0;
        const size_t projection = std::max({rows * max_out_n, samples * V, mtp_elems});
        bool moved = false;
        moved |= st.exl_scratch.ensure(st.stream, std::max({rows * max_in_k, samples * H, mtp_elems}), projection);

        moved |= streams_buf.ensure(T_pad * HC_H * sizeof(float));
        moved |= sample_streams.ensure(NS_pad * HC_H * sizeof(float));
        const bool decode_math = verify || T == num_seqs;
        const size_t hc_tmp_rows = decode_math ? std::max<size_t>(SUFFIX_ROWS, T) : static_cast<size_t>(SUFFIX_ROWS);
        moved |= hc_tmp_f32.ensure(hc_tmp_rows * RANK * sizeof(float));
        moved |= hc_post.ensure(T_pad * HC * sizeof(float));
        moved |= hc_inv_rms.ensure(std::max(T_pad, NS_pad) * HC * sizeof(float));
        moved |= sublayer_in.ensure(T_pad * H * sizeof(fp16));
        moved |= sublayer_out.ensure(T_pad * H * sizeof(float));

        if (export_layer_mask != 0 && !export_layers.empty()) {
            moved |= exported_layer_hidden.ensure(export_layers.size() * T * HC_H * sizeof(fp16));
        }
        ensure_dflash_aux_capacity(static_cast<int>(T));

        if (has_ple) {
            size_t ple_bytes = meta_T * ngram.num_heads * ngram.row_words * sizeof(uint16_t);
            if (ple_stream && (ple_bytes > d_ple_packed[0].bytes || ple_bytes > d_ple_packed[1].bytes)) {
                check_cuda(cudaStreamSynchronize(ple_stream), "sync ple before ple_packed grow");
            }
            moved |= d_ple_packed[0].ensure(ple_bytes);
            moved |= d_ple_packed[1].ensure(ple_bytes);
            if (capture_mtp_hidden || verify) {
                // Keep a dedicated buffer live across layers for speculative verify PLE commit.
                const size_t ple_verify_rows = verify ? std::max<size_t>(SUFFIX_ROWS, T) : static_cast<size_t>(SUFFIX_ROWS);
                moved |= ple_normed_conv.ensure(ple_verify_rows * HC_H * sizeof(fp16));
            }
        }

        if (decode_math && uses_d256_gqa8()) {
            const size_t parts = static_cast<size_t>(attn_d256_partitions(1, static_cast<int>(NH / 8)));
            moved |= st.exl_scratch.partial.ensure(T * parts * NH * sizeof(Partial256));
        }

        // Compute watermark across mutually exclusive single-stream stages.
        const size_t hc_rows = std::max(T_pad, NS_pad);
        size_t stage_need = std::max(
            hc_view(hc_rows, nullptr, decode_math).bytes,
            hc_view(static_cast<size_t>(SUFFIX_ROWS), nullptr, verify != nullptr).bytes);
        if (has_ple) {
            stage_need = std::max(stage_need, ple_view(T, nullptr).bytes);
        }
        if (num_gdn_layers > 0) {
            stage_need = std::max(stage_need, gdn_view(T, num_seqs, nullptr).bytes);
        }
        if (num_full_layers > 0 || capture_mtp_hidden) {
            stage_need = std::max(stage_need, fa_view(T, nullptr).bytes);
        }
        stage_need = std::max(stage_need, moe_view(T, st.exl_scratch.partial.bytes, nullptr).bytes);
        if (capture_mtp_hidden) {
            stage_need = std::max(stage_need, mtp_input_view(T, nullptr).bytes);
        }
        // GDN replay inputs survive the entire verification pass. Put them
        // above the live stage views, sharing the allocation with long prefill.
        if (verify && num_gdn_layers > 0) {
            const size_t rows = size_t(num_gdn_layers) * verify->max_k;
            auto reserve = [&](uint8_t* base) {
                ScratchArena saved{base, stage_need};
                verify->saved_gdn_qkv_raw = saved.alloc<fp16>(rows * fdim_qkv);
                verify->saved_gdn_qkv_conv = saved.alloc<fp16>(rows * fdim_qkv);
                verify->saved_gdn_beta = saved.alloc<float>(rows * cfg.linear_num_value_heads);
                verify->saved_gdn_g = saved.alloc<float>(rows * cfg.linear_num_value_heads);
                return saved.bytes();
            };
            moved |= stage_scratch.ensure(reserve(nullptr));
            reserve(stage_scratch.as<uint8_t>());
        } else {
            moved |= stage_scratch.ensure(stage_need);
        }

        // Preallocate bounded bucketing metadata (~145 KiB for E=256, K=8) once to avoid
        // reallocations and decode-graph invalidation as T grows across steps.
        moved |= moe_grouped.ensure(cfg.num_experts, static_cast<size_t>(MOE_GROUPED_MAX_CHUNK_TOKENS) * K);
        moved |= moe_small.ensure(K, H, MOE_I, st.stream);

        moved |= st.sample_hidden_buf.ensure(NS_pad * H * sizeof(fp16));
        moved |= st.logits_buf.ensure(NS_pad * V * sizeof(fp16));
        if (NS * sizeof(uint32_t) > st.out_tokens_dev.bytes) {
            DeviceBuf larger;
            larger.ensure(NS * sizeof(uint32_t));
            if (st.last_count) {
                check_cuda(cudaMemcpyAsync(larger.ptr, st.out_tokens_dev.ptr, st.last_count * sizeof(uint32_t),
                                           cudaMemcpyDeviceToDevice, st.stream), "grow qwen4 token relay");
            }
            st.out_tokens_dev = std::move(larger);
            moved = true;
        }
        moved |= d_seq_slots.ensure(num_seqs * sizeof(int32_t));
        moved |= d_seq_resets.ensure(num_seqs * sizeof(uint8_t));
        moved |= st.d_meta_packed.ensure(StepMetadata::bytes(meta_T, NS, num_seqs, bt_elems));
        if (tiered_prefetch.active() && num_seqs > 0) {
            const int max_pools = static_cast<int>(std::max<size_t>(1, qsa_effective_cap / cfg.indexer_compress_ratio));
            const int pf_seqs = std::min<int>(static_cast<int>(num_seqs), tiered_prefetch::MAX_PREFETCH_TOKENS);
            moved |= tiered_prefetch.ensure_step_scratch(pf_seqs, max_pools);
        }
        if (moved) invalidate_decode();
    } catch (...) {
        // Target and MTP share buffers. A failed allocation can free a captured pointer.
        invalidate_decode();
        throw;
    }

    // Prepares per-sequence recurrent slot mappings and schedules async PLE host gather + H2D upload.
    void prepare_step_host(
        uint32_t slot_idx,
        const uint32_t* raw_tokens,
        const int32_t* prev_sample_slots,
        size_t prev_sample_slots_len,
        const uint32_t* prev_host_tokens,
        cudaEvent_t prev_copied_event,
        size_t T,
        const uint32_t* query_starts,
        const uint32_t* context_lens,
        const uint64_t* seq_ids,
        size_t num_seqs,
        const std::vector<uint8_t>& vision_seqs,
        cudaStream_t stream
    ) {
        h_seq_slots[slot_idx].ensure(num_seqs * sizeof(int32_t));
        h_seq_resets[slot_idx].ensure(num_seqs * sizeof(uint8_t));
        int32_t* s_slots = h_seq_slots[slot_idx].as<int32_t>();
        uint8_t* s_resets = h_seq_resets[slot_idx].as<uint8_t>();

        for (size_t s = 0; s < num_seqs; ++s) {
            uint64_t sid = seq_ids[s];
            SeqRecurrentSlot& rec = get_or_alloc_seq(sid, stream);
            uint32_t q_len = query_starts[s + 1] - query_starts[s];
            bool reset = (context_lens[s] == q_len);
            rec.has_vision = !vision_seqs.empty() && vision_seqs[s];
            s_slots[s] = rec.slot_idx;
            s_resets[s] = reset ? 1 : 0;
        }

        check_cuda(cudaMemcpyAsync(d_seq_slots.ptr, s_slots, num_seqs * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream), "upload qwen4 seq_slots");
        check_cuda(cudaMemcpyAsync(d_seq_resets.ptr, s_resets, num_seqs * sizeof(uint8_t),
                                   cudaMemcpyHostToDevice, stream), "upload qwen4 seq_resets");

        if (has_ple) {
            size_t ple_bytes = T * ngram.num_heads * ngram.row_words * sizeof(uint16_t);
            h_ple_packed[slot_idx].ensure(ple_bytes);
            bool need_prev = false;
            if (prev_sample_slots_len) {
                for (size_t i = 0; i < T; ++i) {
                    if (prev_sample_slots[i] >= 0) { need_prev = true; break; }
                }
            }
            PleWorkItem& w = ple_work[slot_idx];
            w.ngram = &ngram;
            w.ple_hists = &ple_hist_pool;
            w.eos_id = static_cast<int64_t>(cfg.ple_eos_token_id);
            w.ctx_len = static_cast<int>(cfg.ngram_size - 1);
            w.prev_tokens = need_prev ? prev_host_tokens : nullptr;
            w.dst_packed = h_ple_packed[slot_idx].as<uint16_t>();
            w.tokens.assign(raw_tokens, raw_tokens + T);
            w.prev_slots.resize(T);
            for (size_t i = 0; i < T; ++i) {
                w.prev_slots[i] = prev_sample_slots_len ? prev_sample_slots[i] : -1;
            }
            w.query_starts.assign(query_starts, query_starts + num_seqs + 1);
            w.seq_slots.assign(s_slots, s_slots + num_seqs);
            w.seq_resets.assign(s_resets, s_resets + num_seqs);

            if (need_prev && prev_copied_event) {
                check_cuda(cudaStreamWaitEvent(ple_stream, prev_copied_event, 0), "ple wait prev token D2H");
            }
            check_cuda(cudaLaunchHostFunc(ple_stream, ple_gather_host_cb, &w), "launch async ple gather");
            check_cuda(cudaMemcpyAsync(d_ple_packed[slot_idx].ptr, w.dst_packed, ple_bytes,
                                       cudaMemcpyHostToDevice, ple_stream), "upload qwen4 ple_packed");
            check_cuda(cudaEventRecord(ple_ready[slot_idx], ple_stream), "record ple ready");
        }
    }

    template <typename State>
    void run_hc_mix_impl(State& st, const GatedResidualWeights& hc, float* mut_streams,
                         const float* in_streams, int rows, fp16* out_mixed, float* out_post,
                         const float* prev_y, hc_prefill::ResidualLayout layout = {}, bool verify = false) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        const int HC_H = HC * H;
        const int RANK = static_cast<int>(cfg.hc_lowrank);
        const float eps = model_cfg.rms_norm_eps;
        const bool vec4_norm = (H & 3) == 0 && H <= 2048 &&
            (reinterpret_cast<uintptr_t>(in_streams) & 15) == 0;
        const bool fast_small_t =
            rows >= 1 && (rows <= HC_FAST_MAX_ROWS || verify) &&
            HC > 0 && H > 0 && RANK == 256 &&
            vec4_norm && (HC_H & 7) == 0;

        const HcView hcv = hc_view(static_cast<size_t>(rows), stage_scratch.ptr, verify);

        if (fast_small_t) {
            const bool do_inject = (out_post != nullptr) && (hc.inject.ptr != nullptr);
            const bool aligned_weights =
                (reinterpret_cast<uintptr_t>(hc.hc_norm.ptr) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(hc.down.ptr) & 15) == 0 &&
                (reinterpret_cast<uintptr_t>(hc.up.ptr) & 15) == 0 &&
                (!do_inject || (reinterpret_cast<uintptr_t>(hc.inject.ptr) & 15) == 0);
            if (HC == 4 && H == 2048 && aligned_weights &&
                in_streams != hcv.normed_f32) {
                launch_hc_small_h2048_hc4_r256(
                    st.stream, in_streams,
                    hc.hc_norm.as<fp16>(), hc.down.as<fp16>(),
                    do_inject ? hc.inject.as<fp16>() : nullptr,
                    hc.up.as<fp16>(),
                    hcv.normed_f32, hc_tmp_f32.as<float>(),
                    out_mixed, do_inject ? out_post : nullptr,
                    rows, eps);
                return;
            }

            gr_norm_vec4_kernel<<<dim3(rows, HC), 512, 0, st.stream>>>(
                in_streams, hc.hc_norm.as<fp16>(),
                hcv.normed_f32, HC, H, eps);
            check_cuda(cudaGetLastError(), "gr_norm_vec4_kernel");

            const int down_rows = RANK + (do_inject ? HC : 0);
            const fp16* inj_w = do_inject ? hc.inject.as<fp16>() : nullptr;
            float* post_ptr = do_inject ? out_post : nullptr;

            if (rows == 1) {
                gr_down_silu_inject_kernel<1><<<dim3(down_rows, 1), 128, 0, st.stream>>>(
                    hcv.normed_f32, hc.down.as<fp16>(), inj_w,
                    hc_tmp_f32.as<float>(), post_ptr, 1, RANK, HC, HC_H);
                check_cuda(cudaGetLastError(), "gr_down_silu_inject_kernel<1>");

                gr_up_collapse_r256_kernel<1, 8, 2><<<dim3((H + 15) / 16, 1), 256, 0, st.stream>>>(
                    hc_tmp_f32.as<float>(), hc.up.as<fp16>(), hcv.normed_f32,
                    out_mixed, 1, HC, H);
                check_cuda(cudaGetLastError(), "gr_up_collapse_r256_kernel<1>");
            } else {
                const int t_tiles = (rows + 3) / 4;
                gr_down_silu_inject_kernel<4><<<dim3(down_rows, t_tiles), 128, 0, st.stream>>>(
                    hcv.normed_f32, hc.down.as<fp16>(), inj_w,
                    hc_tmp_f32.as<float>(), post_ptr, rows, RANK, HC, HC_H);
                check_cuda(cudaGetLastError(), "gr_down_silu_inject_kernel<4>");

                gr_up_collapse_r256_kernel<4, 4, 2><<<dim3((H + 7) / 8, t_tiles), 128, 0, st.stream>>>(
                    hc_tmp_f32.as<float>(), hc.up.as<fp16>(), hcv.normed_f32,
                    out_mixed, rows, HC, H);
                check_cuda(cudaGetLastError(), "gr_up_collapse_r256_kernel<4>");
            }
            return;
        }

#if defined(__HIP_PLATFORM_AMD__)
        if (!verify && hc_prefill::can_use(rows, HC_FAST_MAX_ROWS, HC, H, RANK,
                                           in_streams, hc.hc_norm.as<fp16>(), hcv.work,
                                           out_mixed, hcv.tmp)) {
#else
        if (hc_prefill::can_use(rows, HC_FAST_MAX_ROWS, HC, H, RANK,
                                in_streams, hc.hc_norm.as<fp16>(), hcv.work,
                                out_mixed, hcv.tmp)) {
#endif
            const bool do_apply = (prev_y != nullptr);
            const bool do_inject = (out_post != nullptr) && (hc.inject.ptr != nullptr);
            check_cuda(hc_prefill::launch_apply_norm_inject(
                st.stream, do_apply, do_inject,
                mut_streams, in_streams, prev_y,
                hc.hc_norm.as<fp16>(), do_inject ? hc.inject.as<fp16>() : nullptr,
                hc_inv_rms.as<float>(), hcv.work, out_post, rows, eps, layout
            ), "hc_prefill::launch_apply_norm_inject");

            // down: [rows, HC_H] @ [RANK, HC_H]^T -> [rows, RANK]
            st.run_cublas_gemm(rows, RANK, HC_H,
                               reinterpret_cast<const __nv_bfloat16*>(hcv.work), hc.down.as<__nv_bfloat16>(),
                               reinterpret_cast<__nv_bfloat16*>(hcv.tmp), false);
            check_cuda(hc_prefill::launch_silu_div_vec8(
                st.stream, hcv.tmp, static_cast<size_t>(rows) * RANK,
                1.0f / static_cast<float>(HC)
            ), "hc_prefill::launch_silu_div_vec8");

            if (hc_fused_up_ok && rows >= hc_prefill::FUSED_UP_MIN_ROWS &&
                hc.hc_norm.ptr && hc.up.ptr && hc_prefill::is_aligned16(hc.up.ptr)) {
                check_cuda(hc_prefill::launch_fused_up_collapse(
                    st.stream, hcv.tmp, hc.up.as<fp16>(), in_streams,
                    hc_inv_rms.as<float>(), hc.hc_norm.as<fp16>(), out_mixed, rows,
                    layout.write_half ? hcv.work : nullptr
                ), "hc_prefill::launch_fused_up_collapse");
            } else {
                // up: [rows, RANK] @ [HC_H, RANK]^T -> [rows, HC_H] (reuses hcv.work)
                st.run_cublas_gemm(rows, HC_H, RANK,
                                   reinterpret_cast<const __nv_bfloat16*>(hcv.tmp), hc.up.as<__nv_bfloat16>(),
                                   reinterpret_cast<__nv_bfloat16*>(hcv.work), false);

                check_cuda(hc_prefill::launch_collapse_from_streams(
                    st.stream, in_streams, hc_inv_rms.as<float>(),
                    hc.hc_norm.as<fp16>(), hcv.work, out_mixed, rows
                ), "hc_prefill::launch_collapse_from_streams");
            }
            return;
        }

        if (!hcv.normed_f32) {
            throw std::runtime_error("HC prefill fallback requires 16-byte aligned stream buffers");
        }

        if (prev_y != nullptr) {
            run_gr_apply(st.stream, mut_streams, prev_y, out_post, rows, HC, H, "gr_apply_kernel(fallback)");
        }

        gr_norm_kernel<<<dim3(rows, HC), 256, 0, st.stream>>>(
            in_streams, hc.hc_norm.as<fp16>(),
            hcv.normed_f32, hcv.work, HC, H, eps);
        check_cuda(cudaGetLastError(), "gr_norm_kernel");

        // Run inject before up GEMM overwrites hcv.work.
        if (out_post && hc.inject.ptr) {
            gr_inject_kernel<<<dim3(rows, HC), 256, 0, st.stream>>>(
                hcv.work, hc.inject.as<fp16>(), out_post, HC, HC_H);
            check_cuda(cudaGetLastError(), "gr_inject_kernel");
        }

#if defined(__HIP_PLATFORM_AMD__)
        // Batched hipBLASLt plans can round differently from a single decode.
        const int step = verify ? 1 : rows;
#else
        const int step = rows;
#endif
        // down: [rows, HC_H] @ [RANK, HC_H]^T -> [rows, RANK]
        for (int t = 0; t < rows; t += step) {
            st.run_cublas_gemm(step, RANK, HC_H,
                               reinterpret_cast<const __nv_bfloat16*>(hcv.work + static_cast<size_t>(t) * HC_H),
                               hc.down.as<__nv_bfloat16>(),
                               reinterpret_cast<__nv_bfloat16*>(hcv.tmp + static_cast<size_t>(t) * RANK), false);
        }
        int tmp_n = rows * RANK;
        gr_silu_div_kernel<<<(tmp_n + 255) / 256, 256, 0, st.stream>>>(
            hcv.tmp, tmp_n, 1.0f / static_cast<float>(HC));
        check_cuda(cudaGetLastError(), "gr_silu_div_kernel");

        // up: [rows, RANK] @ [HC_H, RANK]^T -> [rows, HC_H] (reuses hcv.work)
        for (int t = 0; t < rows; t += step) {
            st.run_cublas_gemm(step, HC_H, RANK,
                               reinterpret_cast<const __nv_bfloat16*>(hcv.tmp + static_cast<size_t>(t) * RANK),
                               hc.up.as<__nv_bfloat16>(),
                               reinterpret_cast<__nv_bfloat16*>(hcv.work + static_cast<size_t>(t) * HC_H), false);
        }

        size_t total = static_cast<size_t>(rows) * H;
        gr_collapse_kernel<<<(total + 255) / 256, 256, 0, st.stream>>>(
            hcv.normed_f32, hcv.work, out_mixed, rows, HC, H);
        check_cuda(cudaGetLastError(), "gr_collapse_kernel");
    }

    template <typename State>
    void run_hc_mix(State& st, const GatedResidualWeights& hc, const float* in_streams, int rows,
                    fp16* out_mixed, float* out_post, bool verify = false) {
        run_hc_mix_impl(st, hc, nullptr, in_streams, rows, out_mixed, out_post, nullptr, {}, verify);
    }

    template <typename State>
    void run_hc_apply_and_mix(State& st, const GatedResidualWeights& hc, float* streams,
                              const float* prev_y, int rows, fp16* out_mixed, float* post,
                              hc_prefill::ResidualLayout layout) {
        run_hc_mix_impl(st, hc, streams, streams, rows, out_mixed, post, prev_y, layout);
    }

    void run_gr_apply(cudaStream_t stream, float* streams, const float* y, const float* post,
                      int T, int HC, int H, const char* tag) {
        size_t total = static_cast<size_t>(T) * HC * (H >> 2);
        gr_apply_vec4_kernel<<<(total + 127) / 128, 128, 0, stream>>>(streams, y, post, T, HC, H);
        check_cuda(cudaGetLastError(), tag);
    }

    template <typename State>
    void run_moe_router(State& st, const fp16* x, const fp16* gate_w,
                        const MoeView& mv, int T, int H, int E, int K, bool verify,
                        const uint8_t* bonus_resident = nullptr,
                        float* layer_bonus = nullptr,
                        const moe_prefetch::BonusConfig* bonus_cfg = nullptr) {
        const bool exact_h2048 = (H == 2048) &&
            ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(gate_w)) & 15) == 0;
        if (!verify && T >= 8 && (H & 7) == 0 && (E & 7) == 0) {
            const auto& plan = dense_plan(st.gemm_cache, st.lt_handle, st.WORKSPACE_BYTES, CUDA_R_16F,
                                          {T, E, H, false, GemmKey::FloatOutput});
            const float alpha = 1.0f;
            const float beta = 0.0f;
            check_cublas(cublasLtMatmul(
                st.lt_handle, plan.op_desc, &alpha,
                gate_w, plan.a_desc, x, plan.b_desc, &beta,
                mv.router_logits, plan.c_desc, mv.router_logits, plan.c_desc,
                &plan.algo, st.cublas_workspace.ptr, st.WORKSPACE_BYTES, st.stream
            ), "moe router cublasLtMatmul");
        } else if (exact_h2048 && T >= 1 && T <= 8) {
            // Keep the T=1 reduction order through the widest MTP verification.
            auto launch_exact = [&](auto tag) {
                constexpr int MT = decltype(tag)::value;
                moe_router_logits_kernel<MT, true><<<dim3(E, 1), 128, 0, st.stream>>>(
                    x, gate_w, mv.router_logits, T, H, E);
            };
            switch (T) {
                case 1: launch_exact(std::integral_constant<int, 1>{}); break;
                case 2: launch_exact(std::integral_constant<int, 2>{}); break;
                case 3: launch_exact(std::integral_constant<int, 3>{}); break;
                case 4: launch_exact(std::integral_constant<int, 4>{}); break;
                case 5: launch_exact(std::integral_constant<int, 5>{}); break;
                case 6: launch_exact(std::integral_constant<int, 6>{}); break;
                case 7: launch_exact(std::integral_constant<int, 7>{}); break;
                case 8: launch_exact(std::integral_constant<int, 8>{}); break;
            }
            check_cuda(cudaGetLastError(), "moe_router_logits_kernel<exact>");
        } else if (T == 1) {
            moe_router_logits_kernel<1><<<dim3(E, 1), 128, 0, st.stream>>>(
                x, gate_w, mv.router_logits, T, H, E);
            check_cuda(cudaGetLastError(), "moe_router_logits_kernel<1>");
        } else {
            // Keep the T=1 reduction order through the widest MTP verification.
            moe_router_logits_kernel<8><<<dim3(E, (T + 7) / 8), 128, 0, st.stream>>>(
                x, gate_w, mv.router_logits, T, H, E);
            check_cuda(cudaGetLastError(), "moe_router_logits_kernel<8>");
        }
        if (bonus_cfg && bonus_cfg->enabled && bonus_resident && layer_bonus) {
            moe_prefetch::launch_router_topk_softmax_bonus(
                st.stream, mv.router_logits, bonus_resident, layer_bonus,
                mv.topk_idx, mv.topk_w, T, E, K, *bonus_cfg);
        } else if (E <= 256 && K <= 8) {
            moe_router_topk_softmax_kernel<true><<<T, 256, 0, st.stream>>>(
                mv.router_logits, mv.topk_idx, mv.topk_w, E, K);
            check_cuda(cudaGetLastError(), "moe_router_topk_softmax_kernel");
        } else {
            moe_router_topk_softmax_kernel<false><<<T, 256, 0, st.stream>>>(
                mv.router_logits, mv.topk_idx, mv.topk_w, E, K);
            check_cuda(cudaGetLastError(), "moe_router_topk_softmax_kernel");
        }
    }

    void launch_moe_product(cudaStream_t stream, const ExpertPtrTable& tab, const fp16* x_rot,
                            const int32_t* topk_idx, float* partial, int chunk_m, int inputs,
                            int outputs, int splits, int m_offset) {
        dim3 grid(outputs / 16, chunk_m, splits);
        moe_exl3_product_kernel<0, -1><<<grid, 32, 0, stream>>>(
            x_rot, topk_idx, tab.trellis.as<const uint32_t*>(), tab.rate2.as<int32_t>(),
            tab.book.as<int32_t>(), partial, chunk_m, inputs, outputs, m_offset);
        check_cuda(cudaGetLastError(), "moe_exl3_product_kernel");
    }

    static int moe_splits(int chunk_m, int inputs, int outputs) {
        size_t tiles = static_cast<size_t>(chunk_m) * (outputs / 16);
        int target = static_cast<int>((2048 + tiles - 1) / tiles);
        int max_s = (chunk_m <= 32) ? 32 : 1;
        return std::max(1, std::min({target, max_s, inputs / 16}));
    }

    // Zero query heads writes only K/V for MTP priming and refill.
    template <typename State>
    void write_attention_cache(State& st, const Qwen4Layer& ly, const StepMetadata& meta,
                               const FaView& fa, void* layer_k_cache, void* layer_v_cache, int T, int NH,
                               const ushort2* image_grid = nullptr,
                               const tiered_cache::TieredKvLayerView* tiered = nullptr) {
        const int NKV = static_cast<int>(model_cfg.num_key_value_heads);
        const int D = static_cast<int>(model_cfg.head_dim);
        const float eps = model_cfg.rms_norm_eps;
        if (use_int4_kv) {
            if (tiered && tiered->valid()) {
                auto kern = (tiered->sub_per_block == 4 && st.block_size == 16)
                    ? qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4>
                    : ((tiered->sub_per_block == 1)
                           ? qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 1>
                           : qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 0>);
                kern<<<dim3(T, NH + NKV), qwen4_kv::HEAD_DIM, 0, st.stream>>>(
                    fa.qg, fa.k, fa.v,
                    fa.q_buf, fa.gate,
                    ly.q_norm.as<fp16>(), ly.k_norm.as<fp16>(),
                    st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                    meta.positions, meta.slots,
                    tiered->gpu_k, tiered->gpu_v,
                    NH, NKV, static_cast<int>(cfg.rotary_dim), static_cast<int>(st.block_size), eps,
                    image_grid, cfg.mrope_h, cfg.mrope_w,
                    tiered->host_k, tiered->host_v, tiered->virt_to_gpu, tiered->slot_tokens);
                check_cuda(cudaGetLastError(), "qwen4_kv::qk_norm_rope_cache_int4_kernel<tiered>");
            } else {
                auto* k_int4 = static_cast<qwen4_kv::QuantTileD256*>(layer_k_cache);
                auto* v_int4 = static_cast<qwen4_kv::QuantTileD256*>(layer_v_cache);
                qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(T, NH + NKV), qwen4_kv::HEAD_DIM, 0, st.stream>>>(
                    fa.qg, fa.k, fa.v,
                    fa.q_buf, fa.gate,
                    ly.q_norm.as<fp16>(), ly.k_norm.as<fp16>(),
                    st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                    meta.positions, meta.slots,
                    k_int4, v_int4,
                    NH, NKV, static_cast<int>(cfg.rotary_dim), static_cast<int>(st.block_size), eps,
                    image_grid, cfg.mrope_h, cfg.mrope_w);
                check_cuda(cudaGetLastError(), "qwen4_kv::qk_norm_rope_cache_int4_kernel");
            }
        } else {
            auto* k_fp16 = static_cast<fp16*>(layer_k_cache);
            auto* v_fp16 = static_cast<fp16*>(layer_v_cache);
            // Round up to a whole warp count so every lane participates in warp_reduce_sum.
            const int threads = (D + 31) & ~31;
#if defined(__HIP_PLATFORM_AMD__)
            // Head-fast grid keeps adjacent blocks within the same 16 KiB token row
            // of qg_buf and shares cos/sin/position cache lines across heads (bit-exact).
            if (T <= 65535) {
                qwen4_qk_norm_rope_cache_kernel<true><<<dim3(NH + NKV, T), threads, 0, st.stream>>>(
                    fa.qg, fa.k, fa.v,
                    fa.q_buf, fa.gate,
                    ly.q_norm.as<fp16>(), ly.k_norm.as<fp16>(),
                    st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                    meta.positions, meta.slots,
                    k_fp16, v_fp16,
                    NH, NKV, D, static_cast<int>(cfg.rotary_dim), static_cast<int>(st.block_size), eps,
                    image_grid, cfg.mrope_h, cfg.mrope_w);
            } else {
                qwen4_qk_norm_rope_cache_kernel<false><<<dim3(T, NH + NKV), threads, 0, st.stream>>>(
                    fa.qg, fa.k, fa.v,
                    fa.q_buf, fa.gate,
                    ly.q_norm.as<fp16>(), ly.k_norm.as<fp16>(),
                    st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                    meta.positions, meta.slots,
                    k_fp16, v_fp16,
                    NH, NKV, D, static_cast<int>(cfg.rotary_dim), static_cast<int>(st.block_size), eps,
                    image_grid, cfg.mrope_h, cfg.mrope_w);
            }
#else
            qwen4_qk_norm_rope_cache_kernel<false><<<dim3(T, NH + NKV), threads, 0, st.stream>>>(
                fa.qg, fa.k, fa.v,
                fa.q_buf, fa.gate,
                ly.q_norm.as<fp16>(), ly.k_norm.as<fp16>(),
                st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                meta.positions, meta.slots,
                k_fp16, v_fp16,
                NH, NKV, D, static_cast<int>(cfg.rotary_dim), static_cast<int>(st.block_size), eps,
                image_grid, cfg.mrope_h, cfg.mrope_w);
#endif
            check_cuda(cudaGetLastError(), "qwen4_qk_norm_rope_cache_kernel");
        }
    }

    enum class AttentionPass { Target, Draft, Verify };

    template <typename State>
    void run_qsa_pool_and_history(
        State& st, const FaView& fa,
        const Qwen4Layer& ly,
        fp16* layer_qsa_raw_k_hist,
        int layer_qsa_hist_len,
        sparse_index::SparseIndexView layer_qsa_pooled_k,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        int num_seqs,
        int max_blocks_stride,
        uint32_t max_q_len,
        const QsaRopePos* qsa_pos_ptr = nullptr
    ) {
        const int idx_h = static_cast<int>(cfg.indexer_n_heads);
        const int idx_dk = static_cast<int>(cfg.indexer_head_dim);
        const int cr = static_cast<int>(cfg.indexer_compress_ratio);
        const float eps = model_cfg.rms_norm_eps;
        const int max_new_pools = static_cast<int>(max_q_len / cr + 1);
        qwen4_kv::qsa_pool_update_kernel<<<dim3(max_new_pools, num_seqs), idx_dk, 0, st.stream>>>(
            fa.qsa_qk, layer_qsa_raw_k_hist,
            layer_qsa_pooled_k.data, layer_qsa_pooled_k.scales, qsa_pos_ptr,
            ly.idx_k_norm.as<fp16>(),
            st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
            meta.starts, meta.contexts, meta.tables, seq_slots_dev,
            max_blocks_stride, static_cast<int>(st.block_size), cr, idx_h, idx_dk,
            static_cast<int>(cfg.rotary_dim), layer_qsa_hist_len, eps, cfg.mrope_h, cfg.mrope_w);
        check_cuda(cudaGetLastError(), "qsa_pool_update_kernel");
    }

    // Wide greedy verification uses the decode reduction order, even though
    // its row count would normally select a prefill kernel.
    template <typename State, class Out>
    static void project_rows(State& st, const exl3::Matrix& m, int rows, int inputs,
                             const fp16* x, Out* y, bool int8, bool verify) {
        if (verify && rows > HC_FAST_MAX_ROWS) {
            exl3::project_wide_exact(st.stream, m, rows, inputs, x, y, st.exl_scratch);
        } else {
            int8_prefill::project(st, m, rows, inputs, x, y, int8);
        }
    }

    template <typename State>
    void project_kv(State& st, const Qwen4Layer& ly, const FaView& fa, int rows, int h,
                    bool verify = false, bool int8 = false) {
        const auto* x = sublayer_in.as<fp16>();
        if (exl3::project_pair(st.stream, ly.k_proj, ly.v_proj, rows, h, x, st.exl_scratch, fa.k, fa.v, verify)) return;
#if defined(__HIP_PLATFORM_AMD__)
        const bool kv_weff = int8 && !verify &&
            ly.k_proj.fp16_eff.ptr != nullptr && ly.v_proj.fp16_eff.ptr != nullptr;
        project_rows(st, ly.k_proj, rows, h, x, fa.k, kv_weff, verify);
        project_rows(st, ly.v_proj, rows, h, x, fa.v, kv_weff, verify);
#else
        (void)int8;
        project_rows(st, ly.k_proj, rows, h, x, fa.k, false, verify);
        project_rows(st, ly.v_proj, rows, h, x, fa.v, false, verify);
#endif
    }

    template <typename State>
    void project_attention_output(State& st, const exl3::Matrix& m, const fp16* x, float* streams,
                                  int T, int inputs, bool defer_apply, bool int8, bool verify) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        // 4/5/6-bit 4096 -> 2048 projections all split into 32 consecutive 128-element products.
        if (!defer_apply && (T <= HC_FAST_MAX_ROWS || (verify && T <= exl3::wide_verify::ROWS)) &&
            HC == 4 && inputs == 4096 && H == 2048 &&
            m.codebook == 2 && m.parts() == 1 && exl3::is_mul1_dense(m.rate2)) {
            static_assert(exl3::extra_partials >= exl3::wide_verify::ROWS * 2048 * 32);
            float* p = st.exl_scratch.partial.template as<float>();
            if (T > HC_FAST_MAX_ROWS) {
                exl3::wide_verify::project_4096_2048_partial(st.stream, m, T, x, st.exl_scratch);
            } else {
                dim3 grid(16, 1, 32);
                if (m.rate2 == 8) {
                    exl3::project_mul1_4bit<8, false><<<grid, 256, 0, st.stream>>>(x, {m, p}, T, inputs);
                } else if (m.rate2 == 10) {
                    exl3::fused_splitk_product<10, false, 4, 1, 2, float, 1, 32, true>
                        <<<grid, 128, 0, st.stream>>>(x, {m, p}, nullptr, nullptr, T, inputs, H, H, false, nullptr);
                } else {
                    exl3::fused_splitk_product<12, false, 4, 1, 2, float, 1, 32, true>
                        <<<grid, 128, 0, st.stream>>>(x, {m, p}, nullptr, nullptr, T, inputs, H, H, false, nullptr);
                }
            }
            finish_attention_apply<<<dim3(16, T), 32, 0, st.stream>>>(p, m.svh.as<fp16>(), streams, hc_post.as<float>());
        } else {
            project_rows(st, m, T, inputs, x, sublayer_out.as<float>(), int8, verify);
            if (!defer_apply) {
                run_gr_apply(st.stream, streams, sublayer_out.as<float>(), hc_post.as<float>(),
                             T, HC, H, "gr_apply_kernel(attn)");
            }
        }
        check_cuda(cudaGetLastError(), "qwen4 attention output");
    }

    template <typename State>
    void run_full_attention_sublayer(
        State& st,
        const Qwen4Layer& ly,
        void* layer_k_cache,
        void* layer_v_cache,
        fp16* layer_qsa_raw_k_hist,
        int layer_qsa_hist_len,
        sparse_index::SparseIndexView layer_qsa_pooled_k,
        float* streams,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        int T,
        int num_seqs,
        int max_blocks_stride,
        bool use_qsa_sparse,
        uint32_t max_q_len,
        AttentionPass pass,
        const ushort2* image_grid = nullptr,
        const QsaRopePos* qsa_pos_ptr = nullptr,
        bool apply_prev = false,
        bool defer_apply = false,
        bool int8 = false,
        bool compact = false,
        const tiered_cache::TieredKvLayerView* tiered = nullptr,
        int dflash_tap_slot_idx = -1,
        bool async_prefetched = false,
        int kv_layer_idx = -1,
        bool grouped_preclaimed = false,
        bool grouped_preclaim_chunk = false
    ) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int NH = static_cast<int>(model_cfg.num_attention_heads);
        const int NKV = static_cast<int>(model_cfg.num_key_value_heads);
        const int D = static_cast<int>(model_cfg.head_dim);
        const int Q_DIM = NH * D;
        const float eps = model_cfg.rms_norm_eps;

        const bool verify = pass == AttentionPass::Verify;
        if (apply_prev) {
            run_hc_apply_and_mix(st, ly.attn_hc, streams, sublayer_out.as<float>(), T,
                                 sublayer_in.as<fp16>(), hc_post.as<float>(), {compact, compact});
        } else {
            run_hc_mix(st, ly.attn_hc, streams, T, sublayer_in.as<fp16>(), hc_post.as<float>(), verify);
        }
        if (dflash_tap_slot_idx >= 0) {
            capture_dflash_tap(st.stream, T, dflash_tap_slot_idx);
        }

        const FaView fa = fa_view(static_cast<size_t>(T), stage_scratch.ptr);

        project_rows(st, ly.q_proj, T, H, sublayer_in.as<fp16>(), fa.qg, int8, verify);
        project_kv(st, ly, fa, T, H, verify, int8);

        const bool is_tiered = use_int4_kv && tiered != nullptr && tiered->valid();
        if (async_prefetched && kv_layer_idx >= 0) {
            // Join cross-layer async prefetch before write_attention_cache reads virt_to_gpu
            // and writes to gpu_k/gpu_v (zero hazard with prefetch_stream promotions).
            tiered_prefetch.wait_ready(st.stream, kv_layer_idx);
        }
        if (is_tiered && grouped_preclaim_chunk) {
            // Overflow grouped prefill: pre-claim newly written chunk sub-slots via Clock-LRU
            // before write_attention_cache so write-through mirrors directly to GPU HBM.
            ::grouped_prefill::launch_claim_chunk_slots(
                st.stream, *tiered, meta.starts, meta.contexts, meta.tables, max_blocks_stride);
        }

        write_attention_cache(st, ly, meta, fa, layer_k_cache, layer_v_cache, T, NH, image_grid, tiered);

        int qsa_max_pools = 0;
        int qsa_score_t_offset = 0;
        if (qsa_active) {
            const int idx_h = static_cast<int>(cfg.indexer_n_heads);
            const int idx_dk = static_cast<int>(cfg.indexer_head_dim);
            const int cr = static_cast<int>(cfg.indexer_compress_ratio);
            project_rows(st, ly.idx_qk_proj, T, H, sublayer_in.as<fp16>(), fa.qsa_qk, false, verify);
            run_qsa_pool_and_history(
                st, fa, ly, layer_qsa_raw_k_hist, layer_qsa_hist_len, layer_qsa_pooled_k,
                meta, seq_slots_dev, num_seqs, max_blocks_stride, max_q_len, qsa_pos_ptr);

            if (use_qsa_sparse) {
                qsa_stage_rope_q_kernel<<<dim3(T, idx_h), idx_dk, 0, st.stream>>>(
                    fa.qsa_qk, ly.idx_q_norm.as<fp16>(),
                    st.cos_cache.template as<fp16>(), st.sin_cache.template as<fp16>(),
                    meta.positions, fa.qsa_q,
                    idx_h, idx_dk, static_cast<int>(cfg.rotary_dim), eps, image_grid, cfg.mrope_h, cfg.mrope_w);
                check_cuda(cudaGetLastError(), "qsa_stage_rope_q_kernel");

                if (kv_layer_idx >= 0 && tiered_prefetch.active()) {
                    // Save a representative roped indexer Q for the next step's L_trigger async prefetch:
                    // on speculative verify, save q_start (the guaranteed-accepted anchor token) rather than
                    // q_end - 1 (the tail draft token, which is frequently rejected); on prefill/target, save q_end - 1.
                    tiered_prefetch.save_prev_idx_q(
                        st.stream, kv_layer_idx, fa.qsa_q, meta.starts, seq_slots_dev, num_seqs,
                        /*use_first_row=*/verify);
                }

                qsa_max_pools = static_cast<int>(std::max<size_t>(1, qsa_effective_cap / cr));
                const int qsa_chunk = qsa_chunk_tokens();
                qsa_score_t_offset = (T > 0) ? (((T - 1) / qsa_chunk) * qsa_chunk) : 0;
                const bool use_qsa_mma = attn_tc_prefill_ok && max_q_len >= 4 && T >= 8;
                // Formal attention always selects exact un-biased Top-K pools (WithCacheBonus=false).
                // Adaptive cache_bonus throttling applies solely to cold-slot promotion in launch_promote_kv
                // (and async prefetch in Phase 4), keeping attention 100% lossless via Mapped Host fallback.
                sparse_index::QsaIndexedSelector::select(
                    st.stream, fa.qsa_q, layer_qsa_pooled_k,
                    meta.starts, meta.contexts, meta.tables,
                    fa.qsa_score, fa.qsa_sel_blocks, fa.qsa_sel_counts,
                    T, num_seqs, max_blocks_stride,
                    qsa_max_pools, static_cast<int>(st.block_size), cr,
                    idx_h, idx_dk, qsa_block_topk,
                    qsa_chunk, use_qsa_mma);
            }
        }

        // When async L1 prefetch ran:
        // - For multi-sequence batches (`num_seqs > 1`), skip synchronous promote completely to keep
        //   the critical path 100% overlapped with non-KV layers (avoiding multi-row scan overhead).
        // - For single-sequence decode (`num_seqs == 1`), run a lightweight residual catch-up promote
        //   (~15 us when warm) so multi-row speculative union misses or cold post-grouped-prefill
        //   starts never stall GQA attention on uncoalesced PCIe Mapped Host reads.
        if (is_tiered && !grouped_preclaimed && (!async_prefetched || num_seqs == 1)) {
            tiered_cache::launch_promote_kv(
                st.stream, *tiered, tiered_promote_scratch,
                meta.starts, meta.contexts, meta.tables,
                use_qsa_sparse ? fa.qsa_sel_blocks : nullptr,
                use_qsa_sparse ? fa.qsa_sel_counts : nullptr,
                T, num_seqs, max_blocks_stride,
                NKV, static_cast<int>(st.block_size),
                static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk,
                use_qsa_sparse,
                use_qsa_sparse ? fa.qsa_score : nullptr,
                qsa_max_pools,
                qsa_score_t_offset);
        }

        const auto* k_int4 = static_cast<const qwen4_kv::QuantTileD256*>(layer_k_cache);
        const auto* v_int4 = static_cast<const qwen4_kv::QuantTileD256*>(layer_v_cache);
        const auto* k_fp16 = static_cast<const fp16*>(layer_k_cache);
        const auto* v_fp16 = static_cast<const fp16*>(layer_v_cache);
        if (uses_d256_gqa8()) {
            const int num_groups = NH / 8;
            // Match the token-by-token attention reduction during greedy verification.
            const int partitions = attn_d256_partitions(pass == AttentionPass::Verify ? 1 : T, num_groups);
            const bool split = partitions > 1;
            // Projection and attention partials never overlap on the compute stream.
            auto* partials = st.exl_scratch.partial.template as<Partial256>();
            // Keep short prompts on the same reduction as small prefill chunks.
            const bool use_tc_prefill = pass == AttentionPass::Target && attn_tc_prefill_ok && !split &&
                max_q_len >= 128 && num_seqs > 0 &&
                static_cast<size_t>(T) + static_cast<size_t>(num_seqs) * 3 <= static_cast<size_t>(INT_MAX) * 4;
            if (use_tc_prefill) {
                if (is_tiered) {
                    check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, true>(
                        st.stream,
                        fa.q_buf, tiered->gpu_k, tiered->gpu_v,
                        meta.starts, meta.contexts, meta.tables,
                        fa.qsa_sel_blocks, fa.qsa_sel_counts,
                        fa.attn_out,
                        T, num_seqs, NH, NKV, static_cast<int>(st.block_size), max_blocks_stride,
                        static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk, use_qsa_sparse,
                        tiered->host_k, tiered->host_v, tiered->virt_to_gpu, tiered->slot_tokens),
                        "qwen4_prefill_d256_gqa8<tiered>");
                } else {
                    const auto launch = use_int4_kv ? qwen4_attn::launch_d256_gqa8_prefill<true, false>
                                                    : qwen4_attn::launch_d256_gqa8_prefill<false, false>;
                    check_cuda(launch(
                        st.stream,
                        fa.q_buf, layer_k_cache, layer_v_cache,
                        meta.starts, meta.contexts, meta.tables,
                        fa.qsa_sel_blocks, fa.qsa_sel_counts,
                        fa.attn_out,
                        T, num_seqs, NH, NKV, static_cast<int>(st.block_size), max_blocks_stride,
                        static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk, use_qsa_sparse,
                        nullptr, nullptr, nullptr, 0),
                        "qwen4_prefill_d256_gqa8");
                }
            } else if (use_int4_kv) {
                if (is_tiered) {
                    auto launch_gqa8_tiered = [&](auto sub_tag) {
                        constexpr int SPB = decltype(sub_tag)::value;
                        auto attention = use_qsa_sparse
                            ? (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, SPB>
                                     : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, true, SPB>)
                            : (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true, true, SPB>
                                     : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, false, true, SPB>);
                        attention<<<dim3(T, num_groups, partitions), 256, 0, st.stream>>>(
                            fa.q_buf, tiered->gpu_k, tiered->gpu_v,
                            meta.starts, meta.contexts, meta.tables,
                            fa.qsa_sel_blocks, fa.qsa_sel_counts,
                            fa.attn_out, partials,
                            num_seqs, NH, NKV, static_cast<int>(st.block_size), max_blocks_stride,
                            static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk,
                            tiered->host_k, tiered->host_v, tiered->virt_to_gpu, tiered->slot_tokens);
                    };
                    if (tiered->sub_per_block == 4 && st.block_size == 16) {
                        launch_gqa8_tiered(std::integral_constant<int, 4>{});
                    } else if (tiered->sub_per_block == 1) {
                        launch_gqa8_tiered(std::integral_constant<int, 1>{});
                    } else {
                        launch_gqa8_tiered(std::integral_constant<int, 0>{});
                    }
                    check_cuda(cudaGetLastError(), "qwen4_kv::paged_attention_d256_gqa8_int4_kernel<tiered>");
                } else {
                    auto attention = use_qsa_sparse
                        ? (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, false>
                                 : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, false>)
                        : (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true, false>
                                 : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, false, false>);
                    attention<<<dim3(T, num_groups, partitions), 256, 0, st.stream>>>(
                        fa.q_buf, k_int4, v_int4,
                        meta.starts, meta.contexts, meta.tables,
                        fa.qsa_sel_blocks, fa.qsa_sel_counts,
                        fa.attn_out, partials,
                        num_seqs, NH, NKV, static_cast<int>(st.block_size), max_blocks_stride,
                        static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk,
                        nullptr, nullptr, nullptr, 0);
                    check_cuda(cudaGetLastError(), "qwen4_kv::paged_attention_d256_gqa8_int4_kernel");
                }
            } else {
                auto attention = use_qsa_sparse
                    ? (split ? qwen4_paged_attention_d256_gqa8_kernel<true, true> : qwen4_paged_attention_d256_gqa8_kernel<true, false>)
                    : (split ? qwen4_paged_attention_d256_gqa8_kernel<false, true> : qwen4_paged_attention_d256_gqa8_kernel<false, false>);
                attention<<<dim3(T, num_groups, partitions), 256, 0, st.stream>>>(
                    fa.q_buf, k_fp16, v_fp16,
                    meta.starts, meta.contexts, meta.tables,
                    fa.qsa_sel_blocks, fa.qsa_sel_counts,
                    fa.attn_out, partials,
                    num_seqs, NH, NKV, static_cast<int>(st.block_size), max_blocks_stride,
                    static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk);
                check_cuda(cudaGetLastError(), "qwen4_paged_attention_d256_gqa8_kernel");
            }
            if (split) {
                auto merge = use_int4_kv
                    ? (use_qsa_sparse ? qwen4_kv::merge_d256_kernel<true, true>
                                      : qwen4_kv::merge_d256_kernel<false, true>)
                    : (use_qsa_sparse ? qwen4_kv::merge_d256_kernel<true, false>
                                      : qwen4_kv::merge_d256_kernel<false, false>);
                merge<<<dim3(NH, T), 256, 0, st.stream>>>(
                    partials, meta.starts, meta.contexts,
                    fa.qsa_sel_counts, fa.attn_out,
                    num_seqs, partitions);
                check_cuda(cudaGetLastError(), "qwen4_kv::merge_d256_kernel");
            }
        } else if (use_int4_kv) {
            if (is_tiered) {
                auto launch_generic_tiered = [&](auto sub_tag) {
                    constexpr int SPB = decltype(sub_tag)::value;
                    auto attention = use_qsa_sparse
                        ? qwen4_kv::paged_attention_d256_generic_int4_kernel<true, true, SPB>
                        : qwen4_kv::paged_attention_d256_generic_int4_kernel<false, true, SPB>;
                    attention<<<dim3(T, NH), 32, 0, st.stream>>>(
                        fa.q_buf, tiered->gpu_k, tiered->gpu_v,
                        meta.starts, meta.contexts, meta.tables,
                        fa.qsa_sel_blocks, fa.qsa_sel_counts,
                        fa.attn_out, num_seqs, NH, NKV,
                        static_cast<int>(st.block_size), max_blocks_stride,
                        static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk,
                        tiered->host_k, tiered->host_v, tiered->virt_to_gpu, tiered->slot_tokens);
                };
                if (tiered->sub_per_block == 4 && st.block_size == 16) {
                    launch_generic_tiered(std::integral_constant<int, 4>{});
                } else if (tiered->sub_per_block == 1) {
                    launch_generic_tiered(std::integral_constant<int, 1>{});
                } else {
                    launch_generic_tiered(std::integral_constant<int, 0>{});
                }
                check_cuda(cudaGetLastError(), "qwen4_kv::paged_attention_d256_generic_int4_kernel<tiered>");
            } else {
                auto attention = use_qsa_sparse
                    ? qwen4_kv::paged_attention_d256_generic_int4_kernel<true, false>
                    : qwen4_kv::paged_attention_d256_generic_int4_kernel<false, false>;
                attention<<<dim3(T, NH), 32, 0, st.stream>>>(
                    fa.q_buf, k_int4, v_int4,
                    meta.starts, meta.contexts, meta.tables,
                    fa.qsa_sel_blocks, fa.qsa_sel_counts,
                    fa.attn_out, num_seqs, NH, NKV,
                    static_cast<int>(st.block_size), max_blocks_stride,
                    static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk,
                    nullptr, nullptr, nullptr, 0);
                check_cuda(cudaGetLastError(), "qwen4_kv::paged_attention_d256_generic_int4_kernel");
            }
        } else if (use_qsa_sparse) {
            qsa_paged_attention_kernel<<<dim3(T, NH), 128, 0, st.stream>>>(
                fa.q_buf, k_fp16, v_fp16,
                meta.starts, meta.contexts, meta.tables,
                fa.qsa_sel_blocks, fa.qsa_sel_counts,
                fa.attn_out, num_seqs, NH, NKV, D,
                static_cast<int>(st.block_size), max_blocks_stride,
                static_cast<int>(cfg.indexer_compress_ratio), qsa_block_topk);
            check_cuda(cudaGetLastError(), "qsa_paged_attention_kernel");
        } else {
            paged_attention_generic_kernel<<<dim3(T, NH), 128, 0, st.stream>>>(
                fa.q_buf, k_fp16, v_fp16,
                meta.starts, meta.contexts, meta.tables,
                fa.attn_out, num_seqs, NH, NKV, D,
                static_cast<int>(st.block_size), max_blocks_stride);
            check_cuda(cudaGetLastError(), "paged_attention_generic_kernel(qwen4)");
        }

        size_t qn = static_cast<size_t>(T) * Q_DIM;
        mul_sigmoid_fp16_kernel<<<(qn + 255) / 256, 256, 0, st.stream>>>(
            fa.attn_out, fa.gate, qn);
        check_cuda(cudaGetLastError(), "mul_sigmoid_fp16_kernel");

        project_attention_output(st, ly.o_proj, fa.attn_out, streams, T, Q_DIM, defer_apply, int8, verify);
    }

    template <typename State>
    bool run_moe_fitq(State& st, const Qwen4Layer& ly, const MoeView& mv,
                      int T, int H, int MOE_I, int E, int K, bool verify) {
        if (T <= 0) return false;
        const auto* gu_views = ly.fitq_gate_up.as<fitq::View>();
        const auto* dn_views = ly.fitq_down.as<fitq::View>();
        const auto* x = sublayer_in.as<fp16>();
        const size_t scratch_bytes = static_cast<size_t>(MOE_CHUNK_TOKENS) * K *
            std::max(H, MOE_I) * sizeof(fp16);
        int t0 = 0;
        bool used_grouped = false;
        // Short verification batches can overlap their shared expert with the routed kernels.
        const int group_threshold = verify ? 24 : fitq::grouped::kMinTokens;
        if (T >= group_threshold && (H & 127) == 0 && (MOE_I & 127) == 0 &&
            st.exl_scratch.partial.ptr && mv.down_out_grouped) {
            const int grouped_cap = moe_grouped_chunk_tokens(T, K, MOE_I, st.exl_scratch.partial.bytes);
            const int cap = fitq::grouped::max_chunk_tokens(
                T, K, H, MOE_I, ly.fitq_gu_uniform_in_signs != nullptr,
                st.exl_scratch.partial.bytes, mv.down_out_grouped_bytes,
                grouped_cap);
            if (cap >= fitq::grouped::kMinTokens) {
                const fitq::grouped::TileView tiles{
                    moe_grouped.sorted_m.as<int32_t>(),
                    moe_grouped.tile_expert.as<int32_t>(),
                    moe_grouped.tile_start.as<int32_t>(),
                    moe_grouped.tile_count.as<int32_t>(),
                    moe_grouped.num_tiles.as<int32_t>(),
                };
                while (T - t0 >= fitq::grouped::kMinTokens) {
                    const int ct = std::min(cap, T - t0);
                    const int cm = ct * K;
                    const int m_off = t0 * K;
                    const int max_tiles = moe_grouped_max_tiles(cm, E);
                    launch_moe_buckets(st.stream, moe_grouped, mv.topk_idx, cm, m_off, E);
                    fitq::grouped::launch_gate_up_silu_a8(
                        st.stream, x + static_cast<size_t>(t0) * H, mv.topk_idx + m_off,
                        tiles, gu_views, dn_views,
                        mv.down_out_grouped, mv.down_out_grouped_bytes,
                        st.exl_scratch.partial.ptr, st.exl_scratch.partial.bytes,
                        max_tiles, ct, H, MOE_I, K, ly.fitq_gu_uniform_in_signs,
                        ly.fitq_gu_w_mask);
                    launch_moe_grouped_down_reduce_loop(
                        st.stream, mv.down_out_grouped, mv.topk_w, sublayer_out.as<float>(),
                        ct, t0, K, H,
                        [&](int h0, int hs) {
                            fitq::grouped::launch_down_slice(
                                st.stream, st.exl_scratch.partial.ptr, tiles, dn_views,
                                mv.down_out_grouped, max_tiles, cm, MOE_I, H, h0 >> 7, hs,
                                ly.fitq_dn_w_mask);
                        });
                    t0 += ct;
                    used_grouped = true;
                }
            }
        }
        // Keep the shared expert's projection scratch independent during graph verification.
        const bool trellis_only = !((ly.fitq_gu_w_mask | ly.fitq_dn_w_mask) & fitq::grouped::code_bit(64));
        while (trellis_only && t0 < T) {
            const int ct = std::min(fitq::routed_small::kMaxT, T - t0);
            if (!fitq::routed_small::try_run_moe(
                    st.stream, x + t0 * H, mv.topk_idx + t0 * K, mv.topk_w + t0 * K, gu_views, dn_views,
                    mv.partial_g, mv.partial_g_bytes, mv.x_rot_g, scratch_bytes,
                    mv.down_out_ungrouped, sublayer_out.as<float>() + t0 * H,
                    moe_small.gu_counters.as<int32_t>(), moe_small.gu_counters.bytes,
                    moe_small.down_counters.as<int32_t>(), moe_small.down_counters.bytes,
                    ct, H, MOE_I, K, ly.fitq_gu_uniform_in_signs)) break;
            t0 += ct;
        }
        if (t0 < T) {
            const int max_ct = std::min(
                MOE_CHUNK_TOKENS,
                static_cast<int>(mv.partial_g_bytes / (static_cast<size_t>(K) * 2 * MOE_I * sizeof(float))));
            if (max_ct < 1) {
                throw std::runtime_error("FITQ routed MoE scratch too small for one token");
            }
            for (; t0 < T; t0 += max_ct) {
                const int ct = std::min(max_ct, T - t0);
                const int cm = ct * K;
                const int m_off = t0 * K;
                fitq::project_routed<float>(
                    st.stream, gu_views, mv.topk_idx + m_off, cm, K, H, 2 * MOE_I,
                    x + static_cast<size_t>(t0) * H, mv.partial_g, mv.x_rot_g, scratch_bytes);
                const size_t act_n = static_cast<size_t>(cm) * MOE_I;
                silu_mul_halves_f32_to_fp16_kernel<<<(act_n + 255) / 256, 256, 0, st.stream>>>(
                    mv.partial_g, mv.act, cm, MOE_I);
                check_cuda(cudaGetLastError(), "silu_mul_halves_f32_to_fp16_kernel");
                fitq::project_routed<float>(
                    st.stream, dn_views, mv.topk_idx + m_off, cm, 1, MOE_I, H,
                    mv.act, mv.down_out_ungrouped, mv.x_rot_g, scratch_bytes);
                const size_t red_n = static_cast<size_t>(ct) * H;
                moe_weighted_reduce_kernel<<<(red_n + 255) / 256, 256, 0, st.stream>>>(
                    mv.down_out_ungrouped, mv.topk_w, sublayer_out.as<float>(), ct, t0, K, H);
                check_cuda(cudaGetLastError(), "moe_weighted_reduce_kernel");
            }
        }
        return !used_grouped && mv.separate_shared;
    }

    template <typename State>
    void run_moe_ungrouped(State& st, const RoutedExperts& experts, const MoeView& mv,
                           int cm, int m_off, int H, int MOE_I, int K) {
        moe_exl3_transform_kernel<<<dim3(H / 128, cm), 32, 0, st.stream>>>(
            sublayer_in.as<fp16>(), mv.topk_idx,
            experts.gate.suh.as<const fp16*>(), mv.x_rot_g, H, K, m_off, false);
        moe_exl3_transform_kernel<<<dim3(H / 128, cm), 32, 0, st.stream>>>(
            sublayer_in.as<fp16>(), mv.topk_idx,
            experts.up.suh.as<const fp16*>(), mv.x_rot_u, H, K, m_off, false);

        int sp_gu = moe_splits(cm, H, MOE_I);
        launch_moe_product(st.stream, experts.gate, mv.x_rot_g,
                           mv.topk_idx, mv.partial_g, cm, H, MOE_I, sp_gu, m_off);
        launch_moe_product(st.stream, experts.up, mv.x_rot_u,
                           mv.topk_idx, mv.partial_u, cm, H, MOE_I, sp_gu, m_off);

        moe_exl3_finish_silu_mul_kernel<<<dim3(MOE_I / 128, cm), 32, 0, st.stream>>>(
            mv.partial_g, mv.partial_u, mv.topk_idx,
            experts.gate.svh.as<const fp16*>(), experts.up.svh.as<const fp16*>(),
            mv.act, cm, MOE_I, sp_gu, m_off);
        check_cuda(cudaGetLastError(), "moe_exl3_finish_silu_mul_kernel");

        moe_exl3_transform_kernel<<<dim3(MOE_I / 128, cm), 32, 0, st.stream>>>(
            mv.act, mv.topk_idx,
            experts.down.suh.as<const fp16*>(), mv.x_rot_g, MOE_I, K, m_off, true);

        int sp_d = moe_splits(cm, MOE_I, H);
        launch_moe_product(st.stream, experts.down, mv.x_rot_g,
                           mv.topk_idx, mv.partial_g, cm, MOE_I, H, sp_d, m_off);

        moe_exl3_finish_f32_kernel<<<dim3(H / 128, cm), 32, 0, st.stream>>>(
            mv.partial_g, mv.topk_idx,
            experts.down.svh.as<const fp16*>(), mv.down_out_ungrouped, cm, H, sp_d, m_off);
        check_cuda(cudaGetLastError(), "moe_exl3_finish_f32_kernel");
    }

    // Only the decode kernels leave the space after the wide buckets and
    // the EXL3 projection workspace free for the shared expert.
    template <typename State>
    bool run_moe_routed_experts(State& st, const RoutedExperts& experts, const MoeView& mv,
                                int T, int H, int MOE_I, int E, int K, bool verify, bool int8) {
        // Reuse the bounded decode workspaces for every verification width.
        if (verify || T <= 5) {
            int offset = 0;
            while (offset < T) {
                int rows = std::min(T - offset, MOE_WIDE_ROWS);
                const auto* x = sublayer_in.as<fp16>() + offset * H;
                const auto* idx = mv.topk_idx + offset * K;
                const auto* weights = mv.topk_w + offset * K;
                auto* out = sublayer_out.as<float>() + offset * H;
                bool done = rows > MOE_SMALL_MAX_T && launch_moe_wide_routed_experts(
                    st.stream, x, idx, weights, experts.gate, experts.up, experts.down, mv.wide,
                    mv.partial_g, mv.partial_g_bytes, mv.x_rot_g, mv.down_out_ungrouped, out,
                    rows, H, MOE_I, E, K);
                if (!done) {
                    rows = std::min(T - offset, MOE_SMALL_MAX_T);
                    done = launch_moe_small_routed_experts(
                        st.stream, x, idx, weights, experts.gate, experts.up, experts.down, moe_small,
                        mv.partial_g, mv.partial_g_bytes, mv.x_rot_g, mv.down_out_ungrouped, out,
                        rows, H, MOE_I, K);
                }
                if (!done) break;
                offset += rows;
            }
            if (offset == T) return true;
        }

        const int capacity = moe_grouped_chunk_tokens(T, K, MOE_I, st.exl_scratch.partial.bytes);
        int grouped_end = 0;
        if (capacity >= MOE_GROUPED_MIN_TOKENS && H % 128 == 0 && MOE_I % 128 == 0 && E <= 512) {
            // Preserve the split-K reduction order of a short final chunk.
            const int tail = T % MOE_CHUNK_TOKENS;
            const bool split = tail && (moe_splits(tail * K, H, MOE_I) > 1 || moe_splits(tail * K, MOE_I, H) > 1);
            grouped_end = split ? T - tail : T;
        }
        for (int t0 = 0; t0 < T;) {
            const bool grouped = t0 < grouped_end;
            const int ct = grouped ? std::min(capacity, grouped_end - t0) : std::min(MOE_CHUNK_TOKENS, T - t0);
            const int cm = ct * K;
            const int m_off = t0 * K;
            if (grouped) {
                fp16* x_rot_down = st.exl_scratch.partial.template as<fp16>();
                const int max_tiles = moe_grouped_max_tiles(cm, E);
                launch_moe_buckets(st.stream, moe_grouped, mv.topk_idx, cm, m_off, E);
                const bool done = int8 && moe_int8_supported && launch_moe_grouped_int8(
                    st.stream, sublayer_in.as<fp16>(), moe_grouped,
                    experts.gate, experts.up, experts.down,
                    x_rot_down, st.exl_scratch.partial.bytes,
                    mv.down_out_grouped, mv.topk_w, sublayer_out.as<float>(),
                    max_tiles, ct, t0, K, H, MOE_I);
                if (!done) {
                    launch_moe_grouped_gate_up(
                        st.stream, sublayer_in.as<fp16>(), moe_grouped,
                        experts.gate, experts.up, experts.down,
                        x_rot_down, max_tiles, H, MOE_I, K, t0, cm, E);
                    launch_moe_grouped_down_reduce(
                        st.stream, x_rot_down, moe_grouped, experts.down,
                        mv.down_out_grouped, mv.topk_w, sublayer_out.as<float>(),
                        max_tiles, ct, t0, K, MOE_I, H);
                }
            } else {
                run_moe_ungrouped(st, experts, mv, cm, m_off, H, MOE_I, K);
                size_t red_n = static_cast<size_t>(ct) * H;
                moe_weighted_reduce_kernel<<<(red_n + 255) / 256, 256, 0, st.stream>>>(
                    mv.down_out_ungrouped, mv.topk_w, sublayer_out.as<float>(), ct, t0, K, H);
                check_cuda(cudaGetLastError(), "moe_weighted_reduce_kernel");
            }
            t0 += ct;
        }
        return false;
    }

    // Populates paged KV cache and QSA indexer planes without running Q/attention/O/MoE.
    template <typename State>
    void run_full_attention_kv_only(
        State& st,
        const Qwen4Layer& experts,
        void* layer_k_cache,
        void* layer_v_cache,
        fp16* layer_qsa_raw_k_hist,
        int layer_qsa_hist_len,
        sparse_index::SparseIndexView layer_qsa_pooled_k,
        const float* streams,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        int T,
        int num_seqs,
        int max_blocks_stride,
        uint32_t max_q_len,
        const ushort2* image_grid = nullptr,
        const QsaRopePos* qsa_pos_ptr = nullptr,
        const tiered_cache::TieredKvLayerView* tiered = nullptr
    ) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        run_hc_mix(st, experts.attn_hc, streams, T, sublayer_in.as<fp16>(), nullptr);

        const FaView fa = fa_view(static_cast<size_t>(T), stage_scratch.ptr);

        project_kv(st, experts, fa, T, H);

        write_attention_cache(st, experts, meta, fa, layer_k_cache, layer_v_cache, T, 0, image_grid, tiered);

        if (qsa_active) {
            const int idx_h = static_cast<int>(cfg.indexer_n_heads);
            const int idx_dk = static_cast<int>(cfg.indexer_head_dim);
            exl3::project(st.stream, experts.idx_qk_proj, T, H, (idx_h + 1) * idx_dk, sublayer_in.as<fp16>(),
                          fa.qsa_qk, st.exl_scratch, false);
            run_qsa_pool_and_history(
                st, fa, experts, layer_qsa_raw_k_hist, layer_qsa_hist_len, layer_qsa_pooled_k,
                meta, seq_slots_dev, num_seqs, max_blocks_stride, max_q_len, qsa_pos_ptr);
        }
    }

    template <typename State>
    void run_moe_sublayer(State& st, const Qwen4Layer& ly, float* streams, int T,
                          bool apply_prev = false, bool defer_apply = false, bool verify = false,
                          cudaEvent_t prefetched = nullptr, hc_prefill::ResidualLayout layout = {},
                          bool int8 = false, const RoutedExperts* routed_override = nullptr,
                          int layer_idx = -1, bool use_l1_prefetch = false,
                          bool allow_bonus = false) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        const int MOE_I = static_cast<int>(cfg.moe_intermediate_size);
        const int SH_I = static_cast<int>(cfg.shared_expert_intermediate_size);
        const int E = static_cast<int>(cfg.num_experts);
        const int K = static_cast<int>(cfg.num_experts_per_tok);

        if (apply_prev) {
            run_hc_apply_and_mix(st, ly.mlp_hc, streams, sublayer_out.as<float>(), T,
                                 sublayer_in.as<fp16>(), hc_post.as<float>(), layout);
        } else {
            run_hc_mix(st, ly.mlp_hc, streams, T, sublayer_in.as<fp16>(), hc_post.as<float>(), verify);
        }

        const bool staged_path = (prefetched != nullptr) || (routed_override != nullptr);
        const bool valid_layer = !staged_path && layer_idx >= 0 &&
            static_cast<size_t>(layer_idx) < layers.size();
        const bool launch_next_l1 = use_l1_prefetch && valid_layer &&
            static_cast<size_t>(layer_idx + 1) < layers.size() &&
            moe_prefetch.layer_has_cold(layer_idx + 1) &&
            moe_prefetch.sink.should_prefetch_layer(layer_idx + 1);
        const bool consume_l1 = use_l1_prefetch && valid_layer && layer_idx > 0 &&
            moe_prefetch.layer_has_cold(layer_idx) &&
            moe_prefetch.sink.should_prefetch_layer(layer_idx);
        const bool use_bonus = allow_bonus && valid_layer &&
            moe_prefetch.bonus_enabled() && moe_prefetch.layer_has_cold(layer_idx);

        const MoeView mv = moe_view(static_cast<size_t>(T), st.exl_scratch.partial.bytes, stage_scratch.ptr);
        const auto* x = sublayer_in.as<fp16>();

        if (launch_next_l1) {
            moe_prefetch.enqueue_next_layer(
                st.stream, layer_idx + 1, x,
                layers[layer_idx + 1].router_gate.as<fp16>(), T);
        }

        const auto fork = mv.separate_shared && !staged_path && (verify || T == 1)
            ? GraphEntry::capture_tail(st.stream) : nullptr;

        if (consume_l1 && use_bonus) {
            moe_prefetch.wait_layer_ready(st.stream, layer_idx);
        }
        const uint8_t* bonus_resident = nullptr;
        float* layer_bonus_ptr = nullptr;
        if (use_bonus) {
            if (consume_l1) {
                bonus_resident = moe_prefetch.effective_view(layer_idx).resident;
            } else if (ly.expert_cache.active()) {
                uint8_t* mask_ptr = moe_prefetch.sink.layer0_bonus_mask.as<uint8_t>();
                qwen4_moe_cache::launch_export_resident_mask(st.stream, ly.expert_cache.view(), mask_ptr);
                bonus_resident = mask_ptr;
            } else {
                bonus_resident = moe_prefetch.static_resident_ptr(layer_idx);
            }
            layer_bonus_ptr = moe_prefetch.layer_bonus_ptr(layer_idx);
        }
        run_moe_router(st, x, ly.router_gate.as<fp16>(), mv, T, H, E, K, verify,
                       bonus_resident, layer_bonus_ptr,
                       use_bonus ? &moe_prefetch.bonus_config() : nullptr);

        if (prefetched) {
            check_cuda(cudaStreamWaitEvent(st.stream, prefetched, 0), "wait for expert prefetch");
        } else if (consume_l1 && !use_bonus) {
            moe_prefetch.wait_layer_ready(st.stream, layer_idx);
        }
        if (consume_l1 && moe_prefetch.stats_enabled()) {
            moe_prefetch.record_stats(st.stream, layer_idx, mv.topk_idx, T);
        }
        if (!staged_path && ly.expert_cache.active()) {
            // Promotes any true-routed misses not already resident in Clock-LRU hot slots
            // (including those just prefetched asynchronously on prefetch_stream).
            qwen4_moe_cache::launch_promote_experts(
                st.stream, ly.expert_cache.view(), moe_cache_scratch, mv.topk_idx, T * K);
        }

        RoutedExperts l1_experts;
        const RoutedExperts* active_experts = routed_override
            ? routed_override
            : (prefetched ? &ly.staged : &ly.direct);
        if (consume_l1 && !ly.expert_cache.active()) {
            const auto eff = moe_prefetch.effective_view(layer_idx);
            auto bind_view = [](const ExpertPtrTable& src, const uint32_t* const* eff_tr) {
                ExpertPtrTable dst;
                dst.trellis = DeviceBuf::view(const_cast<uint32_t**>(eff_tr), src.trellis.bytes);
                dst.suh = DeviceBuf::view(src.suh.ptr, src.suh.bytes);
                dst.svh = DeviceBuf::view(src.svh.ptr, src.svh.bytes);
                dst.rate2 = DeviceBuf::view(src.rate2.ptr, src.rate2.bytes);
                dst.book = DeviceBuf::view(src.book.ptr, src.book.bytes);
                dst.uniform = src.uniform;
                dst.all_resident = false;
                dst.uniform_rate2 = src.uniform_rate2;
                dst.uniform_book = src.uniform_book;
                return dst;
            };
            l1_experts.gate = bind_view(ly.direct.gate, eff.gate_ptrs);
            l1_experts.up = bind_view(ly.direct.up, eff.up_ptrs);
            l1_experts.down = bind_view(ly.direct.down, eff.down_ptrs);
            active_experts = &l1_experts;
        }
        const bool independent = ly.fitq_gate_up.ptr
            ? run_moe_fitq(st, ly, mv, T, H, MOE_I, E, K, verify)
            : run_moe_routed_experts(
                  st, *active_experts, mv, T, H, MOE_I, E, K, verify, int8 && !consume_l1);

        GraphEntry::capture_sibling(st.stream, independent ? fork : nullptr, [&] {
            if (!exl3::project_pair(st.stream, ly.sh_gate_proj, ly.sh_up_proj, T, H, x, st.exl_scratch, mv.sh_act, nullptr, verify)) {
                project_rows(st, ly.sh_gate_proj, T, H, x, mv.sh_gate, int8, verify);
                project_rows(st, ly.sh_up_proj, T, H, x, mv.sh_up, int8, verify);
                size_t sh_n = static_cast<size_t>(T) * SH_I;
                silu_mul_2buf_fp16_kernel<<<(sh_n + 255) / 256, 256, 0, st.stream>>>(
                    mv.sh_gate, mv.sh_up, mv.sh_act, sh_n);
            }
#if defined(__HIP_PLATFORM_AMD__)
            const bool sh_down_weff = int8 && !verify && ly.sh_down_proj.fp16_eff.ptr != nullptr;
            project_rows(st, ly.sh_down_proj, T, SH_I, mv.sh_act, mv.sh_out, sh_down_weff, verify);
#else
            project_rows(st, ly.sh_down_proj, T, SH_I, mv.sh_act, mv.sh_out, false, verify);
#endif
        });
        const bool fast = H == 2048 &&
            ((reinterpret_cast<uintptr_t>(mv.sh_out) | reinterpret_cast<uintptr_t>(sublayer_out.as<float>())) & 15) == 0;
        const bool apply = fast && !defer_apply && HC == 4 && (T <= HC_FAST_MAX_ROWS || verify);
        auto kernel = apply ? moe_add_shared_gate_kernel<true, true>
                            : fast ? moe_add_shared_gate_kernel<true> : moe_add_shared_gate_kernel<false>;
        kernel<<<dim3(T, apply ? 8 : 1), 256, 0, st.stream>>>(
            x, ly.shared_gate.as<fp16>(), mv.sh_out, sublayer_out.as<float>(), H, streams, hc_post.as<float>());
        check_cuda(cudaGetLastError(), "moe_add_shared_gate_kernel");

        if (!defer_apply && !apply) {
            run_gr_apply(st.stream, streams, sublayer_out.as<float>(), hc_post.as<float>(),
                         T, HC, H, "gr_apply_kernel(mlp)");
        }
    }

    template <typename State>
    void warm_decode_gemm_plans(State& st, int B) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        const int HC_H = HC * H;
        const int RANK = static_cast<int>(cfg.hc_lowrank);
        const int E = static_cast<int>(cfg.num_experts);
        const int V = static_cast<int>(model_cfg.vocab_size);
        if (has_ple) {
            const int embed = static_cast<int>(cfg.ple_embed_dim);
            if (!(B == 1 && embed == 2048 && H == 2048 && HC_H == 8192)) {
                (void)st.get_or_create_plan(B, HC_H, embed, false);
                (void)st.get_or_create_plan(B, H, embed, false);
#if defined(__HIP_PLATFORM_AMD__)
                if (B != 1 && !(embed == 2048 && H == 2048 && HC_H == 8192)) {
                    (void)st.get_or_create_plan(1, HC_H, embed, false);
                    (void)st.get_or_create_plan(1, H, embed, false);
                }
#endif
            }
        }
        const bool fast_hc = (B <= HC_FAST_MAX_ROWS) && HC > 0 && H > 0 && RANK == 256 &&
            (H & 3) == 0 && H <= 2048 && (HC_H & 7) == 0;
        if (!fast_hc) {
            (void)st.get_or_create_plan(B, RANK, HC_H, false);
            (void)st.get_or_create_plan(B, HC_H, RANK, false);
#if defined(__HIP_PLATFORM_AMD__)
            if (B != 1) {
                (void)st.get_or_create_plan(1, RANK, HC_H, false);
                (void)st.get_or_create_plan(1, HC_H, RANK, false);
            }
#endif
        }
        if (B >= 8 && (H & 7) == 0 && (E & 7) == 0) {
            (void)dense_plan(st.gemm_cache, st.lt_handle, st.WORKSPACE_BYTES, CUDA_R_16F,
                             {B, E, H, false, GemmKey::FloatOutput});
        }
        if (st.lm_head.quantized.empty()) {
            (void)st.get_or_create_plan(B, V, H, false);
        }
    }

    template <typename State>
    void run_decoder_layer_attn_gdn(
        State& st,
        const Qwen4Layer& ly,
        float* streams,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        const uint8_t* seq_resets_dev,
        int T,
        int num_seqs,
        int max_blocks_stride,
        bool use_qsa_sparse,
        uint32_t max_q_len,
        bool capture,
        const VerifyCapture* verify,
        const vision::Batch* media,
        bool pending_apply,
        bool fuse_hc_apply,
        bool int8,
        bool compact,
        bool decode_math,
        int tap_slot,
        bool layer_async_prefetched = false,
        bool grouped_preclaimed = false,
        bool grouped_preclaim_chunk = false
    ) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int NK = static_cast<int>(cfg.linear_num_key_heads);
        const int NV = static_cast<int>(cfg.linear_num_value_heads);
        const int DV = static_cast<int>(cfg.linear_value_head_dim);
        const float eps = model_cfg.rms_norm_eps;

        if (ly.is_full) {
            const bool is_tiered = tiered_kv_active();
            const auto tiered_view = is_tiered ? tiered_kv[ly.full_idx].view() : tiered_cache::TieredKvLayerView{};
            run_full_attention_sublayer(
                st, ly,
                is_tiered ? static_cast<void*>(tiered_view.gpu_k) : st.k_cache[ly.full_idx].ptr,
                is_tiered ? static_cast<void*>(tiered_view.gpu_v) : st.v_cache[ly.full_idx].ptr,
                qsa_active ? qsa_raw_k_hist[ly.full_idx].as<fp16>() : nullptr,
                qsa_hist_len,
                qsa_active ? qsa_pooled_k[ly.full_idx].view() : sparse_index::SparseIndexView{},
                streams, meta, seq_slots_dev, T, num_seqs, max_blocks_stride, use_qsa_sparse, max_q_len,
                decode_math ? AttentionPass::Verify : AttentionPass::Target,
                media ? media->grid : nullptr, qsa_pos_cache.as<QsaRopePos>(),
                pending_apply, fuse_hc_apply, int8, compact,
                is_tiered ? &tiered_view : nullptr, tap_slot,
                layer_async_prefetched, ly.full_idx,
                grouped_preclaimed, grouped_preclaim_chunk);
            return;
        }

        if (pending_apply) {
            run_hc_apply_and_mix(st, ly.attn_hc, streams, sublayer_out.as<float>(),
                                 T, sublayer_in.as<fp16>(), hc_post.as<float>(), {compact, compact});
        } else {
            run_hc_mix(st, ly.attn_hc, streams, T, sublayer_in.as<fp16>(), hc_post.as<float>(), decode_math);
        }
        if (tap_slot >= 0) {
            capture_dflash_tap(st.stream, T, tap_slot);
        }

        const GdnView gdn = gdn_view(static_cast<size_t>(T), static_cast<size_t>(num_seqs), stage_scratch.ptr);

        fp16* qkv_raw_dst = verify
            ? (verify->saved_gdn_qkv_raw + static_cast<size_t>(ly.gdn_idx) * verify->max_k * fdim_qkv)
            : gdn.qkv_raw;
        fp16* qkv_conv_dst = verify
            ? (verify->saved_gdn_qkv_conv + static_cast<size_t>(ly.gdn_idx) * verify->max_k * fdim_qkv)
            : gdn.qkv_conv;
        float* beta_dst = verify
            ? (verify->saved_gdn_beta + static_cast<size_t>(ly.gdn_idx) * verify->max_k * NV)
            : gdn.beta;
        float* g_dst = verify
            ? (verify->saved_gdn_g + static_cast<size_t>(ly.gdn_idx) * verify->max_k * NV)
            : gdn.g;

        project_rows(st, ly.gdn_qkv, T, H, sublayer_in.as<fp16>(), qkv_raw_dst, int8, decode_math);

        const int gdn_ksize = static_cast<int>(cfg.linear_conv_kernel_dim);
        const bool use_prefill_conv = !verify && !capture && T >= gdn_prefill::PREFILL_THRESHOLD &&
            max_q_len >= 24 && gdn_ksize == 4 && (fdim_qkv & 3) == 0;
        auto project_z = [&] {
            project_rows(st, ly.gdn_z, T, H, sublayer_in.as<fp16>(), gdn.z, int8, decode_math);
        };
        auto convolve = [&] {
            launch_gdn_ba_gate_conv1d(
                st.stream, sublayer_in.as<fp16>(), ly.gdn_b.as<fp16>(), ly.gdn_a.as<fp16>(),
                ly.gdn_dt_bias.as<fp16>(), ly.gdn_a_log.as<fp16>(), beta_dst, g_dst,
                qkv_raw_dst, ly.gdn_conv1d.as<fp16>(), qkv_conv_dst,
                gdn_conv_states[ly.gdn_idx].as<fp16>(),
                meta.starts, seq_slots_dev, seq_resets_dev,
                T, num_seqs, H, NV, fdim_qkv, gdn_ksize, !verify, use_prefill_conv);
        };

        if (verify) {
            // Replay inputs live outside the stage workspace, so Z can run alongside the scan.
            auto fork = GraphEntry::capture_tail(st.stream);
            project_z();
            GraphEntry::capture_sibling(st.stream, fork, [&] {
                convolve();
                gdn_recurrent_scan_d128_kernel<false><<<dim3(num_seqs, NV, 4), dim3(32, 4), 0, st.stream>>>(
                    qkv_conv_dst, beta_dst, g_dst,
                    gdn_rec_states[ly.gdn_idx].as<float>(), gdn.core_out,
                    meta.starts, seq_slots_dev, seq_resets_dev, NK, NV);
                check_cuda(cudaGetLastError(), "gdn_recurrent_scan_d128_kernel");
            });
        } else {
            convolve();
            // Image features amplify rounding in the FP16 chunk factors.
            // Use the FP32 recurrence while a batch contains image rows.
            if (!capture && !media && max_q_len >= gdn_prefill::CHUNK_SIZE &&
                NK > 0 && (NV % NK) == 0) {
                check_cuda(gdn_prefill::launch_chunk_scan_d128(
                    st.stream, gdn.prefill,
                    qkv_conv_dst, beta_dst, g_dst,
                    gdn_rec_states[ly.gdn_idx].as<float>(), gdn.core_out,
                    meta.starts, seq_slots_dev, seq_resets_dev,
                    T, num_seqs, NK, NV), "gdn_prefill::launch_chunk_scan_d128");
            } else {
                gdn_recurrent_scan_d128_kernel<true><<<dim3(num_seqs, NV, 4), dim3(32, 4), 0, st.stream>>>(
                    qkv_conv_dst, beta_dst, g_dst,
                    gdn_rec_states[ly.gdn_idx].as<float>(), gdn.core_out,
                    meta.starts, seq_slots_dev, seq_resets_dev, NK, NV);
                check_cuda(cudaGetLastError(), "gdn_recurrent_scan_d128_kernel");
            }
            // Z reuses the convolution scratch after the scan.
            project_z();
        }

        if (T >= 32 && DV == 128) {
            const size_t total_heads = static_cast<size_t>(T) * static_cast<size_t>(NV);
            const unsigned int blocks = static_cast<unsigned int>((total_heads + 3) / 4);
            gdn_gated_rmsnorm_warp_d128_kernel<<<blocks, 128, 0, st.stream>>>(
                gdn.core_out, gdn.z, ly.gdn_norm.as<fp16>(),
                gdn.normed_out, total_heads, eps, cfg.output_gate_sigmoid != 0);
            check_cuda(cudaGetLastError(), "gdn_gated_rmsnorm_warp_d128_kernel");
        } else {
            gdn_gated_rmsnorm_kernel<<<dim3(T, NV), DV, 0, st.stream>>>(
                gdn.core_out, gdn.z, ly.gdn_norm.as<fp16>(),
                gdn.normed_out, NV, DV, eps, cfg.output_gate_sigmoid != 0);
            check_cuda(cudaGetLastError(), "gdn_gated_rmsnorm_kernel");
        }

        project_attention_output(st, ly.gdn_out, gdn.normed_out, streams,
                                 T, v_dim, fuse_hc_apply, int8, decode_math);
    }

    template <typename State>
    void forward(State& st, uint32_t slot_idx, int T, int num_seqs, int max_blocks_stride, int NS,
                 uint32_t max_ctx_len, uint32_t max_q_len, const vision::Batch& media,
                 bool skip_sample = false) {
        const bool sparse = qsa_active && max_ctx_len > static_cast<uint32_t>(qsa_sparse_threshold);
        const bool can_graph = T == num_seqs && NS == num_seqs && media.count == 0 &&
            T >= 1 && T <= MAX_DECODE_GRAPH_BATCH && max_blocks_stride == st.graph_max_blocks;
        if (!can_graph) {
            launch(st, slot_idx, T, num_seqs, max_blocks_stride, NS, sparse, max_q_len, false, nullptr,
                   media.count ? &media : nullptr, skip_sample);
            return;
        }
        const int B = T;
        auto& entry = decode[B - 1][sparse ? 1 : 0][skip_sample ? 1 : 0][has_ple ? slot_idx : 0];
        if (!entry.exec) {
            warm_decode_gemm_plans(st, B);
            entry = GraphEntry::capture(st.stream, [&] {
                launch(st, slot_idx, B, B, st.graph_max_blocks, B, sparse, 1, true, nullptr, nullptr, skip_sample);
            });
        }
        check_cuda(cudaGraphLaunch(entry.exec, st.stream), "launch Qwen4 decode graph");
        if (export_layer_mask != 0) exported_layer_hidden_rows = B;
        if (dflash_num_taps > 0) dflash_aux_hidden_rows = B;
    }

    template <typename State>
    void launch_layer_range(
        State& st,
        uint32_t slot_idx,
        int T,
        int num_seqs,
        int max_blocks_stride,
        bool use_qsa_sparse,
        uint32_t max_q_len,
        bool capture,
        uint32_t l_start,
        uint32_t l_end,
        bool& pending_apply,
        size_t& export_slot,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        const uint8_t* seq_resets_dev,
        const VerifyCapture* verify = nullptr,
        const vision::Batch* media = nullptr,
        bool allow_async_prefetch = true,
        bool grouped_preclaimed = false,
        bool grouped_preclaim_chunk = false
    ) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        const int HC_H = HC * H;
        const int NK = static_cast<int>(cfg.linear_num_key_heads);
        const int NV = static_cast<int>(cfg.linear_num_value_heads);
        const int DV = static_cast<int>(cfg.linear_value_head_dim);
        const float eps = model_cfg.rms_norm_eps;

        const bool int8 = model_cfg.int8_prefill && T >= 256 && max_q_len > 1 && !verify && !media;
        const HcView hcv_check = hc_view(static_cast<size_t>(T), stage_scratch.ptr);
        // Decode and verification must use the same reductions regardless of batch width.
        const bool decode_math = verify || T == num_seqs;
        const bool fuse_hc_apply = !decode_math && hc_prefill::can_use(
            T, HC_FAST_MAX_ROWS, HC, H, static_cast<int>(cfg.hc_lowrank),
            streams_buf.as<float>(), nullptr, hcv_check.work,
            sublayer_in.as<fp16>(), hcv_check.tmp);
#if defined(__HIP_PLATFORM_AMD__)
        // Enable compact FP16 HC residuals for zero-offload INT8 prefill; keep
        // FP32 residuals whenever Qwen4 offload is active so layer-grouped
        // prefill boundaries stay bit-exact.
        const bool compact = int8 && fuse_hc_apply && hc_fused_up_ok &&
            T >= hc_prefill::FUSED_UP_MIN_ROWS &&
            export_layer_mask == 0 && !st.qwen4_offload;
#else
        const bool compact = int8 && fuse_hc_apply && hc_fused_up_ok && T >= hc_prefill::FUSED_UP_MIN_ROWS &&
            export_layer_mask == 0;
#endif
        const auto* offload = !capture && !verify && T >= OffloadPool::PREFETCH_ROWS &&
            st.qwen4_offload && !st.qwen4_offload->layers.empty() ? st.qwen4_offload.get() : nullptr;
        const bool use_l1_prefetch = allow_async_prefetch && !offload && moe_prefetch.active() &&
            T >= 1 && T <= moe_prefetch::MAX_PREFETCH_T;
        // Restrict adaptive tail cache bonus to pure autoregressive decode steps
        // (no multi-token causal prefill and no speculative verification drafts).
        const bool allow_bonus = !offload && !verify && (T == num_seqs) && moe_prefetch.bonus_enabled();
        auto prefetch_staged_layer = [&](size_t layer_idx) {
            if (!offload || layer_idx >= offload->layers.size()) return;
            const auto& ol = offload->layers[layer_idx];
            cudaEvent_t ev = offload->ready[layer_idx % 2];
            check_cuda(cudaEventRecord(ev, st.stream), "release expert staging buffer");
            check_cuda(cudaStreamWaitEvent(st.copy_stream, ev, 0), "wait for expert staging buffer");
            check_cuda(cudaMemcpyAsync(ol.staged, ol.base.host, ol.bytes,
                                       cudaMemcpyHostToDevice, st.copy_stream),
                       "prefetch Qwen4 experts");
            if (layers[layer_idx].expert_cache.active()) {
                layers[layer_idx].expert_cache.restore_initial_async(st.copy_stream, moe_cache_scratch);
            }
            check_cuda(cudaEventRecord(ev, st.copy_stream), "record expert prefetch");
            offload->standard_prefetch_h2d_bytes += ol.bytes;
        };
        if (offload && l_start < l_end) prefetch_staged_layer(l_start);

        const bool run_async_prefetch = allow_async_prefetch && tiered_prefetch.active() &&
            tiered_prefetch::TieredPrefetchEngine::eligible_for_step(T, max_q_len, num_seqs, use_qsa_sparse);
        const int prefetch_max_pools = run_async_prefetch
            ? static_cast<int>(std::max<size_t>(1, qsa_effective_cap / cfg.indexer_compress_ratio))
            : 0;

        LaunchWindow window;
        // Concurrent media kernels share the driver submission queue.
        bool competing = false;
#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
        competing = st.text_priority;
#endif
        for (uint32_t l = l_start; l < l_end; ++l) {
            if (!capture && !decode_math && (competing || (T >= 256 && (l - l_start) % 4 == 0))) window.advance(st.stream);
            if (offload && l + 1 < l_end) prefetch_staged_layer(l + 1);
            if (run_async_prefetch) {
                const int trig_kv = tiered_prefetch.trigger_kv_for_layer(static_cast<int>(l));
                if (trig_kv >= 0) {
                    const auto pf_tiered_view = tiered_kv[trig_kv].view();
                    tiered_prefetch.trigger_async_prefetch(
                        st.stream, trig_kv,
                        pf_tiered_view, qsa_pooled_k[trig_kv].view(),
                        meta.starts, meta.contexts, meta.tables,
                        seq_slots_dev, seq_resets_dev,
                        num_seqs, max_blocks_stride, prefetch_max_pools,
                        static_cast<int>(model_cfg.num_key_value_heads),
                        static_cast<int>(st.block_size),
                        static_cast<int>(cfg.indexer_compress_ratio),
                        attn_tc_prefill_ok);
                }
            }
            // PLE injection ahead of ple_layer_idx
            if (has_ple && static_cast<int32_t>(l) == cfg.ple_layer_idx) {
                cudaEvent_t ready_ev = verify ? verify->ple_ready_event : ple_ready[slot_idx];
                const uint16_t* ple_in = verify ? verify->ple_packed : d_ple_packed[slot_idx].as<uint16_t>();
                const PleView ple = ple_view(static_cast<size_t>(T), stage_scratch.ptr);
                fp16* ple_conv_dst = verify ? ple_normed_conv.as<fp16>() : ple.key;
                if (verify && static_cast<size_t>(T) * HC_H * sizeof(fp16) > ple_normed_conv.bytes) {
                    throw std::runtime_error("verify PLE batch exceeds reserved ple_normed_conv buffer");
                }
                // A replay must wait for this step's host gather, not the record at capture time.
                check_cuda(cudaStreamWaitEvent(st.stream, ready_ev, capture ? cudaEventWaitExternal : 0),
                           "wait ple ready");
                launch_ple_decode(st.stream, ple_in, ngram, ple.emb, T);

                run_ple_projections(st, ple, T, decode_math);

                ple_norm_gate_kernel<<<dim3(T, HC), 256, 0, st.stream>>>(
                    streams_buf.as<float>(), ple.key, ple.val,
                    ple_w.norm_key.as<fp16>(), ple_w.norm_query.as<fp16>(), ple_w.norm_conv.as<fp16>(),
                    ple.gate_scalar, ple_conv_dst,
                    HC, H, eps, 1.0f / std::sqrt(static_cast<float>(H)));
                check_cuda(cudaGetLastError(), "ple_norm_gate_kernel");

                if (verify) {
                    ple_dilated_conv_add_kernel<false><<<dim3(num_seqs, (HC_H + 255) / 256), 256, 0, st.stream>>>(
                        streams_buf.as<float>(), ple.gate_scalar, ple.val, ple_conv_dst,
                        ple_w.conv1d.as<fp16>(), ple_conv_state.as<fp16>(),
                        meta.starts, seq_slots_dev, seq_resets_dev,
                        HC, H, static_cast<int>(cfg.ple_conv_kernel_size), static_cast<int>(cfg.ngram_size));
                } else {
                    const unsigned tiles = std::min(128u, (max_q_len + PLE_MAX_HISTORY - 1) / PLE_MAX_HISTORY);
                    ple_dilated_conv_add_kernel<true><<<dim3(num_seqs, (HC_H + 255) / 256, tiles), 256, 0, st.stream>>>(
                        streams_buf.as<float>(), ple.gate_scalar, ple.val, ple_conv_dst,
                        ple_w.conv1d.as<fp16>(), ple_conv_state.as<fp16>(),
                        meta.starts, seq_slots_dev, seq_resets_dev,
                        HC, H, static_cast<int>(cfg.ple_conv_kernel_size), static_cast<int>(cfg.ngram_size));
                }
                check_cuda(cudaGetLastError(), "ple_dilated_conv_add_kernel");
            }

            const Qwen4Layer& ly = layers[l];
            const int tap_slot = (dflash_num_taps > 0 && l < 64u) ? dflash_tap_slot[l] : -1;

            // --- Attention / GDN sublayer ---
            const bool layer_async_prefetched =
                run_async_prefetch && ly.is_full && tiered_prefetch.has_async_trigger_for_kv(ly.full_idx);
            run_decoder_layer_attn_gdn(
                st, ly, streams_buf.as<float>(), meta, seq_slots_dev, seq_resets_dev,
                T, num_seqs, max_blocks_stride, use_qsa_sparse, max_q_len,
                capture, verify, media, pending_apply, fuse_hc_apply,
                int8, compact, decode_math, tap_slot, layer_async_prefetched,
                grouped_preclaimed, grouped_preclaim_chunk);

            // --- MoE MLP sublayer ---
            const bool export_this_layer = (export_layer_mask != 0) && (((export_layer_mask >> l) & 1ULL) != 0);
            const bool defer_mlp_apply = fuse_hc_apply && !export_this_layer &&
                (l + 1 < l_end) &&
                !(has_ple && static_cast<int32_t>(l + 1) == cfg.ple_layer_idx);
            // Only the deferred residual between layers may stay compact. PLE,
            // group boundaries, the final mixer and MTP/layer export always consume FP32 streams.
            run_moe_sublayer(st, ly, streams_buf.as<float>(), T, fuse_hc_apply, defer_mlp_apply,
                             decode_math, offload ? offload->ready[l % 2] : nullptr,
                             {compact && pending_apply, compact && defer_mlp_apply}, int8,
                             nullptr, static_cast<int>(l), use_l1_prefetch, allow_bonus);
            pending_apply = defer_mlp_apply;
            if (export_this_layer) {
                size_t n = static_cast<size_t>(T) * HC_H;
                fp16* dst = exported_layer_hidden.as<fp16>() + export_slot * n;
                streams_f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, st.stream>>>(
                    streams_buf.as<float>(), dst, n);
                check_cuda(cudaGetLastError(), "streams_f32_to_f16_kernel(export)");
                ++export_slot;
            }
        }
    }

    template <typename State>
    void launch_final_collapse_and_lm_head(
        State& st,
        const StepMetadata& meta,
        int NS,
        bool decode_math,
        bool is_verify,
        bool reuse_final_mix
    ) {
        if (NS <= 0) return;
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC_H = static_cast<int>(cfg.hc_count) * H;
        if (!reuse_final_mix) {
            const float* final_in = streams_buf.as<float>();
            if (!is_verify) {
                gather_streams_kernel<<<NS, 256, 0, st.stream>>>(
                    streams_buf.as<float>(), meta.indices, sample_streams.as<float>(), HC_H);
                check_cuda(cudaGetLastError(), "gather_streams_kernel");
                final_in = sample_streams.as<float>();
            }
            run_hc_mix(st, final_mixer, final_in, NS,
                       st.sample_hidden_buf.template as<fp16>(), nullptr, decode_math);
        }

        if (decode_math && NS > HC_FAST_MAX_ROWS && st.lm_head.quantized.size() == 1) {
            project_rows(st, st.lm_head.quantized[0], NS, H, st.sample_hidden_buf.template as<fp16>(),
                         st.logits_buf.template as<fp16>(), false, true);
        } else {
            st.project(st.lm_head, NS, st.sample_hidden_buf, st.logits_buf, false, false);
        }
    }

    template <typename State>
    void launch(State& st, uint32_t slot_idx, int T, int num_seqs, int max_blocks_stride, int NS,
                bool use_qsa_sparse, uint32_t max_q_len, bool capture,
                const VerifyCapture* verify = nullptr, const vision::Batch* media = nullptr,
                bool skip_sample = false) {
        const int H = static_cast<int>(model_cfg.hidden_size);
        const int HC = static_cast<int>(cfg.hc_count);
        const int HC_H = HC * H;
        const int V = static_cast<int>(model_cfg.vocab_size);

        StepMetadata meta = verify ? verify->meta : StepMetadata(st.d_meta_packed.ptr, T, NS, num_seqs);
        const uint32_t* prev_tokens_dev = verify ? verify->draft_tokens : st.out_tokens_dev.template as<uint32_t>();
        const int32_t* seq_slots_dev = verify ? verify->seq_slots : d_seq_slots.as<int32_t>();
        const uint8_t* seq_resets_dev = verify ? verify->seq_resets : d_seq_resets.as<uint8_t>();

        // 1. Token embedding -> expand into HC FP32 streams (and replace image placeholders)
        expand_streams_kernel<<<T, 256, 0, st.stream>>>(
            st.embed_tokens.template as<fp16>(), meta.tokens, prev_tokens_dev,
            streams_buf.as<float>(), HC, H,
            st.embed_tokens_q.template as<uint8_t>(), st.embed_tokens_scales.template as<fp16>());
        check_cuda(cudaGetLastError(), "expand_streams_kernel");
        if (media) {
            media->apply_streams(st.stream, streams_buf.as<float>(), HC, H);
            check_cuda(cudaGetLastError(), "vision inject_streams");
        }

        if (qsa_pos_cache.ptr && !(verify && verify->positions_recorded)) {
            qwen4_kv::qsa_record_positions_kernel<<<(T + 255) / 256, 256, 0, st.stream>>>(
                qsa_pos_cache.as<QsaRopePos>(), meta.slots, meta.positions,
                media ? media->grid : nullptr, T, static_cast<int>(cfg.indexer_compress_ratio));
            check_cuda(cudaGetLastError(), "qsa_record_positions_kernel");
        }

        if (tiered_prefetch.active()) {
            tiered_prefetch.clear_reset_slots(st.stream, seq_slots_dev, seq_resets_dev, num_seqs);
        }

        // 2. Decoder layers
        const bool decode_math = verify || T == num_seqs;
        bool pending_apply = false;
        size_t export_slot = 0;
        launch_layer_range(
            st, slot_idx, T, num_seqs, max_blocks_stride, use_qsa_sparse, max_q_len, capture,
            0u, model_cfg.num_hidden_layers, pending_apply, export_slot,
            meta, seq_slots_dev, seq_resets_dev, verify, media,
            true, false, false);

        if (export_layer_mask != 0) {
            exported_layer_hidden_rows = T;
        }
        const bool reuse_final_mix = (dflash_final_tap_slot >= 0) && verify && (NS == T);
        if (dflash_final_tap_slot >= 0) {
            fp16* mix_dst = reuse_final_mix ? st.sample_hidden_buf.template as<fp16>() : sublayer_in.as<fp16>();
            run_hc_mix(st, final_mixer, streams_buf.as<float>(), T,
                       mix_dst, nullptr, decode_math);
            capture_dflash_tap(st.stream, T, dflash_final_tap_slot, mix_dst);
        }
        if (dflash_num_taps > 0) {
            dflash_aux_hidden_rows = T;
        }

        // Export pre-collapse stream stack in FP16 when Qwen4 MTP is enabled.
        if (capture_mtp_hidden) {
            size_t n = static_cast<size_t>(T) * HC_H;
            streams_f32_to_f16_kernel<<<(n + 255) / 256, 256, 0, st.stream>>>(
                streams_buf.as<float>(), mtp_target_hidden.as<fp16>(), n);
            check_cuda(cudaGetLastError(), "streams_f32_to_f16_kernel");
        }

        if (NS <= 0) return;

        // 3. Final hyper-connection collapse + LM head + sampling
        launch_final_collapse_and_lm_head(st, meta, NS, decode_math, verify != nullptr, reuse_final_mix);

        // MTP rounds select exact greedy tokens and retain block maxima for drafting.
        // Constrained steps mask logits first and run sample_logits_kernel once in submit_step.
        if (verify || skip_sample) return;
        sample_logits_kernel<<<NS, 256, 0, st.stream>>>(
            st.logits_buf.template as<fp16>(), meta.sampling, st.out_tokens_dev.template as<uint32_t>(), NS, V);
        check_cuda(cudaGetLastError(), "sample_logits_kernel(qwen4)");
    }
};

} // namespace qwen4
