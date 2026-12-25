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
static constexpr int FUSED_UP_RANK = 256;
static constexpr int FUSED_UP_MIN_ROWS = 512;
// Bias up to 1024 tokens (32 MiB of FP32 streams) toward L2::evict_last so
// streams stay preferred in L2 across down/up and between sublayers without
// crowding normed_f16 (32 MiB at T=2048) out of the 72 MiB L2.
static constexpr int L2_PIN_ROWS = 1024;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t l2_policy_evict_normal() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t l2_policy_evict_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ float ld_cs_f32(const float* p) {
    float v;
    asm("ld.global.cs.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float ld_l2hint_f32(const float* p, uint64_t hint) {
    float v;
    asm("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(hint));
    return v;
}

__device__ __forceinline__ void st_l2hint_f32(float* p, float v, uint64_t hint) {
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;"
                 :: "l"(p), "f"(v), "l"(hint) : "memory");
}

__device__ __forceinline__ float4 ld_l2hint_f4(const float4* p, uint64_t hint) {
    float4 v;
    asm("ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(p), "l"(hint));
    return v;
}

__device__ __forceinline__ float2 ld_l2hint_f2(const float2* p, uint64_t hint) {
    float2 v;
    asm("ld.global.L2::cache_hint.v2.f32 {%0, %1}, [%2], %3;"
        : "=f"(v.x), "=f"(v.y)
        : "l"(p), "l"(hint));
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_l2hint_u2(uint2* p, uint2 v, uint64_t hint) {
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(hint) : "memory");
}

__device__ __forceinline__ void st_l2hint_u4(uint4* p, uint4 v, uint64_t hint) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(hint) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ uint64_t l2_policy_evict_first() { return 0; }
__device__ __forceinline__ uint64_t l2_policy_evict_normal() { return 0; }
__device__ __forceinline__ uint64_t l2_policy_evict_last() { return 0; }
__device__ __forceinline__ float ld_cs_f32(const float* p) { return *p; }
__device__ __forceinline__ float ld_l2hint_f32(const float* p, uint64_t) { return *p; }
__device__ __forceinline__ void st_l2hint_f32(float* p, float v, uint64_t) { *p = v; }
__device__ __forceinline__ float4 ld_l2hint_f4(const float4* p, uint64_t) { return *p; }
__device__ __forceinline__ float2 ld_l2hint_f2(const float2* p, uint64_t) { return *p; }
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) { return *p; }
__device__ __forceinline__ void st_l2hint_u2(uint2* p, uint2 v, uint64_t) { *p = v; }
__device__ __forceinline__ void st_l2hint_u4(uint4* p, uint4 v, uint64_t) { *p = v; }
#endif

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
// gr_apply_vec4_kernel + gr_norm_kernel + gr_inject_kernel while reducing barriers
// across all 4 streams (3 total vs 9) and biasing up to L2_PIN_ROWS of streams toward L2.
template<bool APPLY, bool INJECT>
__global__ __launch_bounds__(256, 4)
void gr_apply_norm_inject_hc4_h2048_kernel(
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
    const uint64_t s_hint = (t < L2_PIN_ROWS) ? l2_policy_evict_last() : l2_policy_evict_normal();

    float v[HC][8];
    __shared__ float smem[HC][8];
    __shared__ float s_inv[HC];

    if constexpr (APPLY) {
        float yv[8];
        const float* yp = prev_y + static_cast<size_t>(t) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yv[k] = ld_cs_f32(yp + k * 256 + tid);
        }
        const float* pp = post + static_cast<size_t>(t) * HC;
        #pragma unroll
        for (int h_in = 0; h_in < HC; ++h_in) {
            const float p = pp[h_in];
            float* sp = mut_streams + (static_cast<size_t>(t) * HC + h_in) * H;
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = k * 256 + tid;
                const float x = fmaf(p, yv[k], ld_l2hint_f32(sp + d, s_hint));
                st_l2hint_f32(sp + d, x, s_hint);
                v[h_in][k] = x;
                sq = __fmaf_rn(x, x, sq);
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) smem[h_in][wid] = sq;
        }
    } else {
        #pragma unroll
        for (int h_in = 0; h_in < HC; ++h_in) {
            const float* sp = in_streams + (static_cast<size_t>(t) * HC + h_in) * H;
            float sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = k * 256 + tid;
                const float x = ld_l2hint_f32(sp + d, s_hint);
                v[h_in][k] = x;
                sq = __fmaf_rn(x, x, sq);
            }
            sq = warp_reduce_sum(sq);
            if (lane == 0) smem[h_in][wid] = sq;
        }
    }
    __syncthreads();

    if (wid < HC) {
        float tot = warp_reduce_sum((lane < 8) ? smem[wid][lane] : 0.0f);
        if (lane == 0) {
            // Match gr_norm_kernel's non-contracted (tot / float(H)) + eps.
            const float mean_sq = __fmul_rn(tot, 1.0f / static_cast<float>(H));
            const float inv = rsqrtf(__fadd_rn(mean_sq, eps));
            s_inv[wid] = inv;
            inv_rms_out[static_cast<size_t>(t) * HC + wid] = inv;
        }
    }
    __syncthreads();

    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    #pragma unroll
    for (int h_in = 0; h_in < HC; ++h_in) {
        const float inv = s_inv[h_in];
        const size_t row_off = (static_cast<size_t>(t) * HC + h_in) * H;
        const fp16* nw = norm_w + static_cast<size_t>(h_in) * H;
        const size_t inj_base = static_cast<size_t>(h_in) * H;

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = k * 256 + tid;
            const float y = v[h_in][k] * inv * (1.0f + __half2float(__ldg(nw + d)));
            const fp16 yh = __float2half(y);
            normed_f16[row_off + d] = yh;
            if constexpr (INJECT) {
                const float xf = __half2float(yh);
                const size_t ioff = inj_base + d;
                const float iw0 = __half2float(__ldg(inject_w + 0 * HC_H + ioff));
                const float iw1 = __half2float(__ldg(inject_w + 1 * HC_H + ioff));
                const float iw2 = __half2float(__ldg(inject_w + 2 * HC_H + ioff));
                const float iw3 = __half2float(__ldg(inject_w + 3 * HC_H + ioff));
                dot0 = __fmaf_rn(xf, iw0, dot0);
                dot1 = __fmaf_rn(xf, iw1, dot1);
                dot2 = __fmaf_rn(xf, iw2, dot2);
                dot3 = __fmaf_rn(xf, iw3, dot3);
            }
        }
    }

    if constexpr (INJECT) {
        const float s0 = warp_reduce_sum(dot0);
        const float s1 = warp_reduce_sum(dot1);
        const float s2 = warp_reduce_sum(dot2);
        const float s3 = warp_reduce_sum(dot3);
        if (lane == 0) {
            smem[0][wid] = s0;
            smem[1][wid] = s1;
            smem[2][wid] = s2;
            smem[3][wid] = s3;
        }
        __syncthreads();

        if (wid < HC) {
            float tot = warp_reduce_sum((lane < 8) ? smem[wid][lane] : 0.0f);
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

// Coalesced 2x4-wide stream collapse for HC=4, H=2048 that reconstructs normed_f32
// on the fly from streams + inv_rms + norm_w, bit-exact with gr_collapse_kernel.
// Traverses rows in reverse (MRU for w_logits from up GEMM), streams unpinned
// streams and dead w_logits with L2::evict_first, and keeps pinned streams and
// mixed output hot with L2::evict_last.
__global__ void gr_collapse_from_streams_hc4_h2048_kernel(
    const float* __restrict__ streams,  // [T, 4, 2048]
    const float* __restrict__ inv_rms,  // [T, 4]
    const fp16* __restrict__ norm_w,    // [4, 2048]
    const fp16* __restrict__ w_logits,  // [T, 4, 2048]
    fp16* __restrict__ mixed,           // [T, 2048]
    int rows
) {
    const int tid = threadIdx.x;
    const int t = rows - 1 - static_cast<int>(blockIdx.x);
    const uint64_t p_last = l2_policy_evict_last();
    const uint64_t s_hint = (t < L2_PIN_ROWS) ? p_last : l2_policy_evict_first();

    float inv_arr[HC];
    #pragma unroll
    for (int h = 0; h < HC; ++h) {
        inv_arr[h] = inv_rms[static_cast<size_t>(t) * HC + h];
    }

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int d4 = tid + half * 256;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        #pragma unroll
        for (int h = 0; h < HC; ++h) {
            const size_t row_off = (static_cast<size_t>(t) * HC + h) * H;
            const float4 xv = ld_l2hint_f4(
                reinterpret_cast<const float4*>(streams + row_off) + d4, s_hint);
            const uint2 nw = __ldg(
                reinterpret_cast<const uint2*>(norm_w + static_cast<size_t>(h) * H) + d4);
            const uint2 wl = ld_cs_u2(
                reinterpret_cast<const uint2*>(w_logits + row_off) + d4);
            const __half2* nh = reinterpret_cast<const __half2*>(&nw);
            const __half2* wh = reinterpret_cast<const __half2*>(&wl);
            const float inv = inv_arr[h];
            const float2 nf0 = __half22float2(nh[0]);
            const float2 nf1 = __half22float2(nh[1]);
            const float2 wf0 = __half22float2(wh[0]);
            const float2 wf1 = __half22float2(wh[1]);
            const float g0 = 1.0f / (1.0f + expf(-wf0.x));
            const float g1 = 1.0f / (1.0f + expf(-wf0.y));
            const float g2 = 1.0f / (1.0f + expf(-wf1.x));
            const float g3 = 1.0f / (1.0f + expf(-wf1.y));
            acc0 = __fmaf_rn(g0, xv.x * inv * (1.0f + nf0.x), acc0);
            acc1 = __fmaf_rn(g1, xv.y * inv * (1.0f + nf0.y), acc1);
            acc2 = __fmaf_rn(g2, xv.z * inv * (1.0f + nf1.x), acc2);
            acc3 = __fmaf_rn(g3, xv.w * inv * (1.0f + nf1.y), acc3);
        }

        uint2 out_v;
        __half2* oh = reinterpret_cast<__half2*>(&out_v);
        oh[0] = __halves2half2(
            __float2half(acc0 / static_cast<float>(HC)),
            __float2half(acc1 / static_cast<float>(HC))
        );
        oh[1] = __halves2half2(
            __float2half(acc2 / static_cast<float>(HC)),
            __float2half(acc3 / static_cast<float>(HC))
        );
        st_l2hint_u2(
            reinterpret_cast<uint2*>(mixed + static_cast<size_t>(t) * H) + d4,
            out_v, p_last);
    }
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
        streams, inv_rms, norm_w, w_logits, mixed, rows);
    return cudaGetLastError();
}

__device__ __forceinline__ int swz32(int row, int chunk8) {
    return row * 32 + (chunk8 ^ (row & 3)) * 8;
}

// Fused up GEMM (RANK=256 -> HC*H=8192) + stream collapse for HC=4, H=2048, RANK=256.
// Eliminates the [rows, 8192] FP16 w_logits global round-trip while keeping FP32 MMA
// accumulation, FP16 logit rounding, and per-stream collapse order aligned with the
// SM 8.0+ cuBLASLt up + gr_collapse_from_streams path.
__global__ __launch_bounds__(256, 2)
void gr_fused_up_collapse_hc4_h2048_r256_kernel(
    const fp16* __restrict__ tmp_act,    // [rows, 256] (post-SiLU)
    const fp16* __restrict__ up_w,       // [4, 2048, 256]
    const float* __restrict__ streams,   // [rows, 4, 2048]
    const float* __restrict__ inv_rms,   // [rows, 4]
    const fp16* __restrict__ norm_w,     // [4, 2048]
    fp16* __restrict__ mixed,            // [rows, 2048]
    int rows
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int RANK = FUSED_UP_RANK;
    constexpr int KSTEP = 32;
    constexpr int STAGES = 3;
    constexpr int A_STAGE_ELEMS = BM * KSTEP;
    constexpr int B_STAGE_ELEMS = BN * KSTEP;

    const int t0 = static_cast<int>(blockIdx.x) * BM;
    const int d0 = static_cast<int>(blockIdx.y) * BN;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1; // 0..3 -> 32 rows per warp
    const int wn = wid & 1;  // 0..1 -> 32 cols per warp

    __shared__ alignas(16) fp16 s_a[STAGES * A_STAGE_ELEMS]; // 24 KiB (reused as 16 KiB output staging)
    __shared__ alignas(16) fp16 s_b[STAGES * B_STAGE_ELEMS]; // 12 KiB (total 36 KiB)

    const int group = lane >> 2;
    const int tg = lane & 3;
    const uint64_t p_last = l2_policy_evict_last();
    const uint64_t p_first = l2_policy_evict_first();

    float acc[2][4][4] = {};

    const int a_r0 = tid >> 2;
    const int a_r1 = a_r0 + 64;
    const int a_c8 = tid & 3;
    const int a_swz0 = swz32(a_r0, a_c8);
    const int a_swz1 = swz32(a_r1, a_c8);
    const int a_row0 = (t0 + a_r0 < rows) ? (t0 + a_r0) : (rows - 1);
    const int a_row1 = (t0 + a_r1 < rows) ? (t0 + a_r1) : (rows - 1);
    const fp16* a_ptr0 = tmp_act + static_cast<size_t>(a_row0) * RANK + a_c8 * 8;
    const fp16* a_ptr1 = tmp_act + static_cast<size_t>(a_row1) * RANK + a_c8 * 8;

    const int b_r = tid >> 2;
    const int b_c8 = tid & 3;
    const int b_swz = swz32(b_r, b_c8);
    const fp16* b_base = up_w + static_cast<size_t>(d0 + b_r) * RANK + b_c8 * 8;

    auto issue_step = [&](int step, int stg) {
        const int sh = step >> 3;
        const int sk = (step & 7) * KSTEP;
        fp16* da = s_a + stg * A_STAGE_ELEMS;
        fp16* db = s_b + stg * B_STAGE_ELEMS;
        cp_async_cg_16(da + a_swz0, a_ptr0 + sk);
        cp_async_cg_16(da + a_swz1, a_ptr1 + sk);
        cp_async_cg_16(db + b_swz, b_base + static_cast<size_t>(sh) * H * RANK + sk);
        cp_async_commit();
    };

    issue_step(0, 0);
    issue_step(1, 1);

    int ring_rd = 0;
    int ring_wr = 2;

    #pragma unroll
    for (int h = 0; h < HC; ++h) {
        float w[2][4][4] = {};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int step = h * 8 + ks;
            if (step + 1 < 32) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            if (step + 2 < 32) {
                issue_step(step + 2, ring_wr);
            }

            const fp16* ca = s_a + ring_rd * A_STAGE_ELEMS;
            const fp16* cb = s_b + ring_rd * B_STAGE_ELEMS;

            #pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int a_ck = kk * 2 + (lane >> 4);
                const int a_r_m0 = wm * 32 + (lane & 15);
                const int a_r_m1 = a_r_m0 + 16;
                uint32_t a00, a01, a02, a03;
                uint32_t a10, a11, a12, a13;
                ldmatrix_x4(a00, a01, a02, a03, ca + swz32(a_r_m0, a_ck));
                ldmatrix_x4(a10, a11, a12, a13, ca + swz32(a_r_m1, a_ck));

                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int b_ld_r = wn * 32 + ni * 8 + (lane & 7);
                    const int b_ck = kk * 2 + ((lane >> 3) & 1);
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, cb + swz32(b_ld_r, b_ck));
                    mma_m16n8k16(w[0][ni][0], w[0][ni][1], w[0][ni][2], w[0][ni][3], a00, a01, a02, a03, b0, b1);
                    mma_m16n8k16(w[1][ni][0], w[1][ni][1], w[1][ni][2], w[1][ni][3], a10, a11, a12, a13, b0, b1);
                }
            }

            ring_rd = (ring_rd == 2) ? 0 : (ring_rd + 1);
            ring_wr = (ring_wr == 2) ? 0 : (ring_wr + 1);
        }

        const fp16* nw_h = norm_w + static_cast<size_t>(h) * H;
        float2 nf[4];
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = d0 + wn * 32 + ni * 8 + tg * 2;
            nf[ni] = __half22float2(__ldg(reinterpret_cast<const __half2*>(nw_h + col)));
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                const int r = t0 + wm * 32 + mi * 16 + half_r * 8 + group;
                if (r < rows) {
                    const float inv = inv_rms[static_cast<size_t>(r) * HC + h];
                    const uint64_t sh = (r < L2_PIN_ROWS) ? p_last : p_first;
                    const size_t sb = (static_cast<size_t>(r) * HC + h) * H;
                    float2 xv[4];
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int col = d0 + wn * 32 + ni * 8 + tg * 2;
                        xv[ni] = ld_l2hint_f2(reinterpret_cast<const float2*>(streams + sb + col), sh);
                    }
                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int slot = half_r * 2;
                        const float g0 = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot]))));
                        const float g1 = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot + 1]))));
                        acc[mi][ni][slot] = __fmaf_rn(g0, xv[ni].x * inv * (1.0f + nf[ni].x), acc[mi][ni][slot]);
                        acc[mi][ni][slot + 1] = __fmaf_rn(g1, xv[ni].y * inv * (1.0f + nf[ni].y), acc[mi][ni][slot + 1]);
                    }
                }
            }
        }
    }

    __syncthreads();
    // Reuse flat s_a (24 KiB >= 16 KiB) for coalesced 16-byte stores to mixed.
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int lr0 = wm * 32 + mi * 16 + group;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int lc = wn * 32 + ni * 8 + tg * 2;
            *reinterpret_cast<__half2*>(s_a + lr0 * BN + lc) =
                __halves2half2(__float2half(acc[mi][ni][0] / static_cast<float>(HC)),
                               __float2half(acc[mi][ni][1] / static_cast<float>(HC)));
            *reinterpret_cast<__half2*>(s_a + lr1 * BN + lc) =
                __halves2half2(__float2half(acc[mi][ni][2] / static_cast<float>(HC)),
                               __float2half(acc[mi][ni][3] / static_cast<float>(HC)));
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int lr = idx >> 3;
        const int lc8 = idx & 7;
        if (t0 + lr < rows) {
            const uint4 v = reinterpret_cast<const uint4*>(s_a + lr * BN)[lc8];
            st_l2hint_u4(reinterpret_cast<uint4*>(mixed + static_cast<size_t>(t0 + lr) * H + d0) + lc8, v, p_last);
        }
    }
#else
    (void)tmp_act; (void)up_w; (void)streams; (void)inv_rms; (void)norm_w; (void)mixed; (void)rows;
    __trap();
#endif
}

inline cudaError_t check_fused_up_collapse_supported(bool& supported) noexcept {
    supported = false;
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return err;

    static int8_t cached[32]{}; // 0=uninitialized, 1=unsupported, 2=supported
    if (dev >= 0 && dev < 32) {
        const int8_t state = __atomic_load_n(&cached[dev], __ATOMIC_ACQUIRE);
        if (state != 0) {
            supported = (state == 2);
            return cudaSuccess;
        }
    }

    cudaFuncAttributes attr{};
    err = cudaFuncGetAttributes(&attr, gr_fused_up_collapse_hc4_h2048_r256_kernel);
    if (err != cudaSuccess) return err;
    const bool ok = (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
    if (ok) {
        // Prefer max shared memory per SM so two 36 KiB blocks can reside per SM on SM 8.0+.
        err = cudaFuncSetAttribute(
            gr_fused_up_collapse_hc4_h2048_r256_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        if (err != cudaSuccess) return err;
    }
    if (dev >= 0 && dev < 32) {
        __atomic_store_n(&cached[dev], static_cast<int8_t>(ok ? 2 : 1), __ATOMIC_RELEASE);
    }
    supported = ok;
    return cudaSuccess;
}

inline bool fused_up_collapse_geom_ok(
    int rows, int hc, int h, int rank, const void* norm_w, const void* up_w
) noexcept {
    return rows >= FUSED_UP_MIN_ROWS &&
           hc == HC && h == H && rank == FUSED_UP_RANK &&
           norm_w != nullptr && is_aligned16(norm_w) &&
           up_w != nullptr && is_aligned16(up_w);
}

inline cudaError_t launch_fused_up_collapse(
    cudaStream_t stream,
    const fp16* tmp_act,
    const fp16* up_w,
    const float* streams,
    const float* inv_rms,
    const fp16* norm_w,
    fp16* mixed,
    int rows
) {
    if (rows <= 0) return cudaSuccess;
    const unsigned int m_tiles = (static_cast<unsigned int>(rows) + 127u) / 128u;
    const dim3 grid(m_tiles, static_cast<unsigned int>(H / 64));
    gr_fused_up_collapse_hc4_h2048_r256_kernel<<<grid, 256, 0, stream>>>(
        tmp_act, up_w, streams, inv_rms, norm_w, mixed, rows);
    return cudaGetLastError();
}

} // namespace hc_prefill
} // namespace qwen4
