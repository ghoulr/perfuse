#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qwen4 {
namespace hc_prefill {

using fp16 = __half;

static constexpr int HC = 4;
static constexpr int H = 2048;
static constexpr int HC_H = HC * H;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

inline bool is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

inline bool can_use(
    int rows, int min_rows_exclusive, int hc, int h, int rank,
    const void* streams, const void* norm_w, const void* w_logits,
    const void* out_mixed, const void* tmp
) {
    return rows > min_rows_exclusive &&
           hc == HC && h == H && rank > 0 && (rank & 7) == 0 &&
           is_aligned16(streams) &&
           (norm_w == nullptr || is_aligned16(norm_w)) &&
           is_aligned16(w_logits) &&
           is_aligned16(out_mixed) &&
           is_aligned16(tmp);
}

// Fused residual apply (optional) + grouped RMSNorm + post-injection gate (optional)
// for HC=4, H=2048. Preserves the exact 256-thread summation order and rounding of
// gr_apply_vec4_kernel + gr_norm_kernel + gr_inject_kernel while avoiding materializing
// normed_f32 by emitting inv_rms[T, 4] for gr_collapse_from_streams_hc4_h2048_kernel.
template<bool APPLY, bool INJECT>
__global__ void gr_apply_norm_inject_hc4_h2048_kernel(
    float* __restrict__ mut_streams,       // [T, 4, 2048] (when APPLY)
    const float* __restrict__ in_streams,  // [T, 4, 2048]
    const float* __restrict__ prev_y,      // [T, 2048] (when APPLY)
    const fp16* __restrict__ norm_w,       // [4, 2048]
    const fp16* __restrict__ inject_w,     // [4, 8192] (when INJECT)
    float* __restrict__ inv_rms_out,       // [T, 4]
    fp16* __restrict__ normed_f16,         // [T, 8192]
    float* __restrict__ post,              // [T, 4] (read when APPLY, write when INJECT)
    float eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int t = blockIdx.x;

    float yv[8];
    float prev_p[HC];
    if constexpr (APPLY) {
        const float* yp = prev_y + static_cast<size_t>(t) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yv[k] = yp[k * 256 + tid];
        }
        const float* pp = post + static_cast<size_t>(t) * HC;
        #pragma unroll
        for (int h = 0; h < HC; ++h) {
            prev_p[h] = pp[h];
        }
    }

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    __shared__ float smem[8];
    __shared__ float s_inv;

    #pragma unroll
    for (int h_in = 0; h_in < HC; ++h_in) {
        float v[8];
        float sq = 0.0f;
        const size_t row_off = (static_cast<size_t>(t) * HC + h_in) * H;
        if constexpr (APPLY) {
            float* sp = mut_streams + row_off;
            const float p = prev_p[h_in];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = k * 256 + tid;
                const float x = fmaf(p, yv[k], sp[d]);
                sp[d] = x;
                v[k] = x;
                sq = __fmaf_rn(x, x, sq);
            }
        } else {
            const float* sp = in_streams + row_off;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = k * 256 + tid;
                const float x = sp[d];
                v[k] = x;
                sq = __fmaf_rn(x, x, sq);
            }
        }

        sq = warp_reduce_sum(sq);
        if (lane == 0) smem[wid] = sq;
        __syncthreads();

        if (wid == 0) {
            float tot = warp_reduce_sum((lane < 8) ? smem[lane] : 0.0f);
            if (lane == 0) {
                // Match gr_norm_kernel's non-contracted (tot / float(H)) + eps.
                const float mean_sq = __fmul_rn(tot, 1.0f / static_cast<float>(H));
                const float inv = rsqrtf(__fadd_rn(mean_sq, eps));
                s_inv = inv;
                inv_rms_out[static_cast<size_t>(t) * HC + h_in] = inv;
            }
        }
        __syncthreads();

        const float inv = s_inv;
        const fp16* nw = norm_w + static_cast<size_t>(h_in) * H;
        const size_t inj_base = static_cast<size_t>(h_in) * H;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = k * 256 + tid;
            const float y = v[k] * inv * (1.0f + __half2float(nw[d]));
            const fp16 yh = __float2half(y);
            normed_f16[row_off + d] = yh;
            if constexpr (INJECT) {
                const float xf = __half2float(yh);
                const size_t ioff = inj_base + d;
                const float iw0 = __half2float(inject_w[0 * HC_H + ioff]);
                const float iw1 = __half2float(inject_w[1 * HC_H + ioff]);
                const float iw2 = __half2float(inject_w[2 * HC_H + ioff]);
                const float iw3 = __half2float(inject_w[3 * HC_H + ioff]);
                dot0 = __fmaf_rn(xf, iw0, dot0);
                dot1 = __fmaf_rn(xf, iw1, dot1);
                dot2 = __fmaf_rn(xf, iw2, dot2);
                dot3 = __fmaf_rn(xf, iw3, dot3);
            }
        }
    }

    if constexpr (INJECT) {
        __shared__ float dot_smem[HC][8];
        const float s0 = warp_reduce_sum(dot0);
        const float s1 = warp_reduce_sum(dot1);
        const float s2 = warp_reduce_sum(dot2);
        const float s3 = warp_reduce_sum(dot3);
        if (lane == 0) {
            dot_smem[0][wid] = s0;
            dot_smem[1][wid] = s1;
            dot_smem[2][wid] = s2;
            dot_smem[3][wid] = s3;
        }
        __syncthreads();

        if (wid < HC) {
            float tot = warp_reduce_sum((lane < 8) ? dot_smem[wid][lane] : 0.0f);
            if (lane == 0) {
                const float val = tot / static_cast<float>(HC);
                post[static_cast<size_t>(t) * HC + wid] = 2.0f / (1.0f + expf(-val));
            }
        }
    }
}

// Vectorized 8x FP16 SiLU(/HC) matching gr_silu_div_kernel bit-for-bit.
__global__ void gr_silu_div_vec8_kernel(fp16* __restrict__ x, size_t n_vec8, float inv_hc) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;
    uint4 raw = reinterpret_cast<const uint4*>(x)[i];
    __half2* h2 = reinterpret_cast<__half2*>(&raw);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        const float v0 = f.x * inv_hc;
        const float v1 = f.y * inv_hc;
        h2[j] = __halves2half2(
            __float2half(v0 / (1.0f + expf(-v0))),
            __float2half(v1 / (1.0f + expf(-v1)))
        );
    }
    reinterpret_cast<uint4*>(x)[i] = raw;
}

// Vectorized 8-wide stream collapse for HC=4, H=2048 that reconstructs normed_f32
// on the fly from streams + inv_rms + norm_w, bit-exact with gr_collapse_kernel.
__global__ void gr_collapse_from_streams_hc4_h2048_kernel(
    const float* __restrict__ streams,  // [T, 4, 2048]
    const float* __restrict__ inv_rms,  // [T, 4]
    const fp16* __restrict__ norm_w,    // [4, 2048]
    const fp16* __restrict__ w_logits,  // [T, 4, 2048]
    fp16* __restrict__ mixed            // [T, 2048]
) {
    const int d8 = threadIdx.x; // 0..255 -> 8 consecutive elements
    const int t = blockIdx.x;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int h = 0; h < HC; ++h) {
        const size_t row_off = (static_cast<size_t>(t) * HC + h) * H;
        const float4* sp4 = reinterpret_cast<const float4*>(streams + row_off);
        const float4 x0 = sp4[d8 * 2];
        const float4 x1 = sp4[d8 * 2 + 1];
        const uint4 nw = reinterpret_cast<const uint4*>(norm_w + static_cast<size_t>(h) * H)[d8];
        const uint4 wl = reinterpret_cast<const uint4*>(w_logits + row_off)[d8];
        const __half2* nh = reinterpret_cast<const __half2*>(&nw);
        const __half2* wh = reinterpret_cast<const __half2*>(&wl);
        const float inv = inv_rms[static_cast<size_t>(t) * HC + h];
        const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 nf = __half22float2(nh[j]);
            const float2 wf = __half22float2(wh[j]);
            const float g0 = 1.0f / (1.0f + expf(-wf.x));
            const float g1 = 1.0f / (1.0f + expf(-wf.y));
            const float y0 = xv[j * 2] * inv * (1.0f + nf.x);
            const float y1 = xv[j * 2 + 1] * inv * (1.0f + nf.y);
            acc[j * 2] = __fmaf_rn(g0, y0, acc[j * 2]);
            acc[j * 2 + 1] = __fmaf_rn(g1, y1, acc[j * 2 + 1]);
        }
    }

    uint4 out_v;
    __half2* oh = reinterpret_cast<__half2*>(&out_v);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        oh[j] = __halves2half2(
            __float2half(acc[j * 2] / static_cast<float>(HC)),
            __float2half(acc[j * 2 + 1] / static_cast<float>(HC))
        );
    }
    reinterpret_cast<uint4*>(mixed + static_cast<size_t>(t) * H)[d8] = out_v;
}

inline cudaError_t launch_apply_norm_inject(
    cudaStream_t stream,
    bool do_apply,
    bool do_inject,
    float* mut_streams,
    const float* in_streams,
    const float* prev_y,
    const fp16* norm_w,
    const fp16* inject_w,
    float* inv_rms_out,
    fp16* normed_f16,
    float* post,
    int rows,
    float eps
) {
    if (do_apply && do_inject) {
        gr_apply_norm_inject_hc4_h2048_kernel<true, true><<<rows, 256, 0, stream>>>(
            mut_streams, nullptr, prev_y, norm_w, inject_w, inv_rms_out, normed_f16, post, eps);
    } else if (do_apply && !do_inject) {
        gr_apply_norm_inject_hc4_h2048_kernel<true, false><<<rows, 256, 0, stream>>>(
            mut_streams, nullptr, prev_y, norm_w, nullptr, inv_rms_out, normed_f16, post, eps);
    } else if (!do_apply && do_inject) {
        gr_apply_norm_inject_hc4_h2048_kernel<false, true><<<rows, 256, 0, stream>>>(
            nullptr, in_streams, nullptr, norm_w, inject_w, inv_rms_out, normed_f16, post, eps);
    } else {
        gr_apply_norm_inject_hc4_h2048_kernel<false, false><<<rows, 256, 0, stream>>>(
            nullptr, in_streams, nullptr, norm_w, nullptr, inv_rms_out, normed_f16, nullptr, eps);
    }
    return cudaGetLastError();
}

inline cudaError_t launch_silu_div_vec8(
    cudaStream_t stream, fp16* x, size_t n_elems, float inv_hc
) {
    const size_t n_vec8 = n_elems >> 3;
    gr_silu_div_vec8_kernel<<<(n_vec8 + 255) / 256, 256, 0, stream>>>(x, n_vec8, inv_hc);
    return cudaGetLastError();
}

inline cudaError_t launch_collapse_from_streams(
    cudaStream_t stream,
    const float* streams,
    const float* inv_rms,
    const fp16* norm_w,
    const fp16* w_logits,
    fp16* mixed,
    int rows
) {
    gr_collapse_from_streams_hc4_h2048_kernel<<<rows, 256, 0, stream>>>(
        streams, inv_rms, norm_w, w_logits, mixed);
    return cudaGetLastError();
}

} // namespace hc_prefill
} // namespace qwen4
