#pragma once

#include "gpu_compat.cuh"
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "qwen4_mma.cuh"

namespace qwen4 {
namespace hc_prefill {

using fp16 = __half;

static constexpr int HC = 4;
static constexpr int H = 2048;
static constexpr int HC_H = HC * H;
static constexpr int FUSED_UP_RANK = 256;
static constexpr int FUSED_UP_MIN_ROWS = 512;
// Bias up to 1024 tokens (32 MiB of FP32 streams) toward L2::evict_last in
// apply+norm while streaming unpinned rows with L2::evict_first so normed_f16
// (32 MiB at T=2048) stays hot for down GEMM inside the 72 MiB L2.
// On AMD (32 MiB MALL on gfx1151), stream all FP32 residuals non-temporally so
// the entire 32 MiB MALL remains available for normed_f16.
#if defined(__HIP_PLATFORM_AMD__)
static constexpr int L2_PIN_ROWS = 0;
#else
static constexpr int L2_PIN_ROWS = 1024;
#endif
#if defined(__HIP_PLATFORM_AMD__)
static constexpr int FUSED_UP_BM = 64;
#else
static constexpr int FUSED_UP_BM = 128;
#endif
static constexpr int FUSED_UP_BN = 64;

__device__ __forceinline__ float warp_reduce_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    // Exact 16 -> 8 -> 4 -> 2 -> 1 XOR butterfly reduction via RDNA 3/3.5
    // VALU lane-permute and DPP16 instructions (zero ds_bpermute / LDS traffic).
    uint32_t u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x168, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x164, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true));
    u = __float_as_uint(v);
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true));
    return v;
#else
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
#endif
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

__device__ __forceinline__ uint32_t ld_l2hint_u32(const uint32_t* p, uint64_t hint) {
    uint32_t v;
    asm("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p), "l"(hint));
    return v;
}

__device__ __forceinline__ float ld_l2hint_f32_volatile(const float* p, uint64_t hint) {
    float v;
    asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(hint) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_l2hint_u4(const uint4* p, uint64_t hint) {
    uint4 v;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p), "l"(hint) : "memory");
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

__device__ __forceinline__ void prefetch_l1(const void* p) {
    asm volatile("prefetch.global.L1 [%0];" :: "l"(p));
}
#elif defined(__HIP_PLATFORM_AMD__)
// Map evict_first hints to non-temporal (slc/dlc) accesses on gfx11 so
// streaming prev_y and mut_streams do not evict normed_f16 from the 32 MiB MALL.
__device__ __forceinline__ uint64_t l2_policy_evict_first() { return 1; }
__device__ __forceinline__ uint64_t l2_policy_evict_normal() { return 0; }
__device__ __forceinline__ uint64_t l2_policy_evict_last() { return 0; }
__device__ __forceinline__ float ld_cs_f32(const float* p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ float ld_l2hint_f32(const float* p, uint64_t hint) {
    return hint ? __builtin_nontemporal_load(p) : *p;
}
__device__ __forceinline__ void st_l2hint_f32(float* p, float v, uint64_t hint) {
    if (hint) __builtin_nontemporal_store(v, p);
    else *p = v;
}
__device__ __forceinline__ float4 ld_l2hint_f4(const float4* p, uint64_t) { return *p; }
__device__ __forceinline__ float2 ld_l2hint_f2(const float2* p, uint64_t) { return *p; }
__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) { return *p; }
__device__ __forceinline__ uint32_t ld_l2hint_u32(const uint32_t* p, uint64_t) { return *p; }
__device__ __forceinline__ float ld_l2hint_f32_volatile(const float* p, uint64_t hint) {
    return ld_l2hint_f32(p, hint);
}
__device__ __forceinline__ uint4 ld_l2hint_u4(const uint4* p, uint64_t hint) {
    if (hint) {
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    }
    return *p;
}
__device__ __forceinline__ void st_l2hint_u2(uint2* p, uint2 v, uint64_t) { *p = v; }
__device__ __forceinline__ void st_l2hint_u4(uint4* p, uint4 v, uint64_t hint) {
    if (hint) {
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const u32x4 vec = {v.x, v.y, v.z, v.w};
        __builtin_nontemporal_store(vec, reinterpret_cast<u32x4*>(p));
    } else {
        *p = v;
    }
}
__device__ __forceinline__ void prefetch_l1(const void*) {}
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
__device__ __forceinline__ uint32_t ld_l2hint_u32(const uint32_t* p, uint64_t) { return *p; }
__device__ __forceinline__ float ld_l2hint_f32_volatile(const float* p, uint64_t) { return *p; }
__device__ __forceinline__ uint4 ld_l2hint_u4(const uint4* p, uint64_t) { return *p; }
__device__ __forceinline__ void st_l2hint_u2(uint2* p, uint2 v, uint64_t) { *p = v; }
__device__ __forceinline__ void st_l2hint_u4(uint4* p, uint4 v, uint64_t) { *p = v; }
__device__ __forceinline__ void prefetch_l1(const void*) {}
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

// A compact residual occupies the first half of each FP32 row. One block owns
// the whole row, including transitions at PLE and the end of the decoder.
struct ResidualLayout {
    bool read_half = false;
    bool write_half = false;
};

// Fused residual apply (optional) + grouped RMSNorm + post-injection gate (optional)
// for HC=4, H=2048. Preserves the exact 256-thread summation order and rounding of
// gr_apply_vec4_kernel + gr_norm_kernel + gr_inject_kernel while reducing barriers
// across all 4 streams (3 total vs 9), indexing rows in reverse to favor MRU prev_y
// reuse and help keep pinned streams and normed_f16 warm in L2 for down GEMM and fused up.
template<bool APPLY, bool INJECT, bool ReadHalf = false, bool WriteHalf = false>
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
    const int t = static_cast<int>(gridDim.x - 1 - blockIdx.x);
#if defined(__HIP_PLATFORM_AMD__)
    const uint64_t s_hint = (L2_PIN_ROWS > 0 && t < L2_PIN_ROWS) ? l2_policy_evict_last() : l2_policy_evict_first();
#else
    const uint64_t s_hint = (t < L2_PIN_ROWS) ? l2_policy_evict_last() : l2_policy_evict_first();
#endif

    float v[HC][8];
    __shared__ float smem[HC][8];
    __shared__ float s_inv[HC];
    __shared__ alignas(16) fp16 s_nh[WriteHalf ? 8 : 1][WriteHalf ? 8 : 1][WriteHalf ? 32 : 1];

    if constexpr (APPLY) {
        float yv[8];
        const float* yp = prev_y + static_cast<size_t>(t) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            yv[k] = ld_cs_f32(yp + k * 256 + tid);
        }
        float pa[HC];
        const float* pp = post + static_cast<size_t>(t) * HC;
        #pragma unroll
        for (int h_in = 0; h_in < HC; ++h_in) pa[h_in] = pp[h_in];
        if constexpr (ReadHalf || WriteHalf) {
            // Compact residuals pack thread tid's 8 strided elements (k*256+tid)
            // into one 16-byte uint4 inside the first half of each FP32 row.
            const uint64_t p_first = l2_policy_evict_first();
            uint4 s_raw[HC];
            #pragma unroll
            for (int h_in = 0; h_in < HC; ++h_in) {
                const float* sp = mut_streams + (static_cast<size_t>(t) * HC + h_in) * H;
                if constexpr (ReadHalf) {
                    s_raw[h_in] = ld_l2hint_u4(reinterpret_cast<const uint4*>(sp) + tid, p_first);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int d = k * 256 + tid;
                        v[h_in][k] = ld_l2hint_f32_volatile(sp + d, p_first);
                    }
                }
            }
            if constexpr (ReadHalf != WriteHalf) __syncthreads();
            #pragma unroll
            for (int h_in = 0; h_in < HC; ++h_in) {
                const float p = pa[h_in];
                float* sp = mut_streams + (static_cast<size_t>(t) * HC + h_in) * H;
                float sq = 0.0f;
                if constexpr (WriteHalf) {
                    uint4 out_raw;
                    __half2* w2 = reinterpret_cast<__half2*>(&out_raw);
                    const __half2* r2 = reinterpret_cast<const __half2*>(&s_raw[h_in]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float a0, a1;
                        if constexpr (ReadHalf) {
                            const float2 fv = __half22float2(r2[j]);
                            a0 = fv.x;
                            a1 = fv.y;
                        } else {
                            a0 = v[h_in][2 * j];
                            a1 = v[h_in][2 * j + 1];
                        }
                        const float x0 = fmaf(p, yv[2 * j], a0);
                        const float x1 = fmaf(p, yv[2 * j + 1], a1);
                        v[h_in][2 * j] = x0;
                        v[h_in][2 * j + 1] = x1;
                        sq = __fmaf_rn(x0, x0, sq);
                        sq = __fmaf_rn(x1, x1, sq);
                        w2[j] = __halves2half2(__float2half(x0), __float2half(x1));
                    }
                    st_l2hint_u4(reinterpret_cast<uint4*>(sp) + tid, out_raw, p_first);
                } else {
                    const __half2* r2 = reinterpret_cast<const __half2*>(&s_raw[h_in]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fv = __half22float2(r2[j]);
                        const int d0 = (2 * j) * 256 + tid;
                        const int d1 = (2 * j + 1) * 256 + tid;
                        const float x0 = fmaf(p, yv[2 * j], fv.x);
                        const float x1 = fmaf(p, yv[2 * j + 1], fv.y);
                        v[h_in][2 * j] = x0;
                        v[h_in][2 * j + 1] = x1;
                        sq = __fmaf_rn(x0, x0, sq);
                        sq = __fmaf_rn(x1, x1, sq);
                        st_l2hint_f32(sp + d0, x0, s_hint);
                        st_l2hint_f32(sp + d1, x1, s_hint);
                    }
                }
                sq = warp_reduce_sum(sq);
                if (lane == 0) smem[h_in][wid] = sq;
            }
        } else {
            #pragma unroll
            for (int h_in = 0; h_in < HC; ++h_in) {
                const float* sp = mut_streams + (static_cast<size_t>(t) * HC + h_in) * H;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = k * 256 + tid;
                    v[h_in][k] = ld_l2hint_f32(sp + d, s_hint);
                }
            }
            #pragma unroll
            for (int h_in = 0; h_in < HC; ++h_in) {
                const float p = pa[h_in];
                float* sp = mut_streams + (static_cast<size_t>(t) * HC + h_in) * H;
                float sq = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int d = k * 256 + tid;
                    const float x = fmaf(p, yv[k], v[h_in][k]);
                    v[h_in][k] = x;
                    sq = __fmaf_rn(x, x, sq);
                    st_l2hint_f32(sp + d, x, s_hint);
                }
                sq = warp_reduce_sum(sq);
                if (lane == 0) smem[h_in][wid] = sq;
            }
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
            if constexpr (WriteHalf) {
                s_nh[wid][k][lane] = yh;
            } else {
                normed_f16[row_off + d] = yh;
            }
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
        if constexpr (WriteHalf) {
            __syncwarp();
            const int g = lane >> 2;
            const int j = lane & 3;
            const uint4 pv = reinterpret_cast<const uint4*>(s_nh[wid][g])[j];
            st_l2hint_u4(
                reinterpret_cast<uint4*>(normed_f16 + row_off + g * 256 + wid * 32) + j,
                pv, l2_policy_evict_last());
            __syncwarp();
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
    float eps,
    ResidualLayout layout
) {
    if (rows <= 0) return cudaSuccess;
    if (do_apply) {
        if (!do_inject) return cudaErrorInvalidValue;
        auto kernel = layout.read_half
            ? (layout.write_half ? gr_apply_norm_inject_hc4_h2048_kernel<true, true, true, true>
                                 : gr_apply_norm_inject_hc4_h2048_kernel<true, true, true, false>)
            : (layout.write_half ? gr_apply_norm_inject_hc4_h2048_kernel<true, true, false, true>
                                 : gr_apply_norm_inject_hc4_h2048_kernel<true, true>);
        kernel<<<rows, 256, 0, stream>>>(
            mut_streams, nullptr, prev_y, norm_w, inject_w, inv_rms_out, normed_f16, post, eps);
    } else if (do_inject) {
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

#if defined(__HIP_PLATFORM_AMD__)
// Bank-conflict-free 16-byte chunk swizzle for 32-FP16 (64B) rows across RDNA 3.5's 32 LDS banks.
__device__ __forceinline__ int swz32_amd(int row, int chunk8) {
    return row * 32 + ((chunk8 ^ ((row >> 1) & 3)) * 8);
}
#else
__device__ __forceinline__ int swz32(int row, int chunk8) {
    return row * 32 + (chunk8 ^ (row & 3)) * 8;
}
#endif

// Fused up GEMM (RANK=256 -> HC*H=8192) + stream collapse for HC=4, H=2048, RANK=256.
// Eliminates the [rows, 8192] FP16 w_logits global round-trip while keeping FP32 MMA
// accumulation, FP16 logit rounding, and per-stream collapse order aligned with the
// SM 8.0+ cuBLASLt up + gr_collapse_from_streams path.
template<typename T>
__global__ __launch_bounds__(256, 2)
void gr_fused_up_collapse_hc4_h2048_r256_kernel(
    const fp16* __restrict__ tmp_act,    // [rows, 256] (post-SiLU)
    const fp16* __restrict__ up_w,       // [4, 2048, 256]
    const T* __restrict__ streams,       // FP32 residuals or already-normalized FP16
    const float* __restrict__ inv_rms,   // [rows, 4]
    const fp16* __restrict__ norm_w,     // [4, 2048]
    fp16* __restrict__ mixed,            // [rows, 2048]
    int rows
) {
#if defined(__HIP_PLATFORM_AMD__)
    // Native RDNA 3.5 wave32 16x16x16 WMMA path: 64x64 tile (4x2 waves, 1x2 WMMA per wave),
    // 16 KiB KSTEP=64 XOR-swizzled LDS (4 K-steps/stream -> half CTA barriers & 2x load MLP),
    // non-temporal streaming residual loads in collapse, zero spills and zero ds_bpermute.
    constexpr bool normalized = std::is_same_v<T, fp16>;
    constexpr int BM = FUSED_UP_BM;
    constexpr int BN = FUSED_UP_BN;
    constexpr int RANK = FUSED_UP_RANK;
    constexpr int KSTEP = 64;
    constexpr int STEPS = RANK / KSTEP;
    static_assert(BM == 64 && BN == 64 && RANK == 256 && KSTEP == 64 && (H % BN) == 0);

    const int d0 = static_cast<int>(blockIdx.x) * BN;
    const int t0 = static_cast<int>(blockIdx.y) * BM;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;
    const int r16 = lane & 15;

    union SharedMem {
        struct {
            alignas(16) fp16 a[2][BM * 32];
            alignas(16) fp16 b[2][BN * 32];
        } tile;
        alignas(16) fp16 out[BM * BN];
    };
    __shared__ SharedMem smem;

    amd_wmma::F32x8 acc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    amd_wmma::F32x8 acc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int lr = tid >> 2;
    const int c8 = tid & 3;
    const int swz = swz32_amd(lr, c8);
    const int a_row = (t0 + lr < rows) ? (t0 + lr) : (rows - 1);
    const fp16* a_ptr = tmp_act + static_cast<size_t>(a_row) * RANK + c8 * 8;
    const fp16* b_base = up_w + static_cast<size_t>(d0 + lr) * RANK + c8 * 8;

    const int col0 = d0 + wn * 32 + amd_wmma::acc_col(lane);
    const int col1 = col0 + 16;

    #pragma unroll 1
    for (int h = 0; h < HC; ++h) {
        amd_wmma::F32x8 w0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        amd_wmma::F32x8 w1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const fp16* b_ptr = b_base + static_cast<size_t>(h) * H * RANK;

        #pragma unroll 1
        for (int ks = 0; ks < STEPS; ++ks) {
            const int k = ks * KSTEP;
            *reinterpret_cast<uint4*>(smem.tile.a[0] + swz) = *reinterpret_cast<const uint4*>(a_ptr + k);
            *reinterpret_cast<uint4*>(smem.tile.a[1] + swz) = *reinterpret_cast<const uint4*>(a_ptr + k + 32);
            *reinterpret_cast<uint4*>(smem.tile.b[0] + swz) = *reinterpret_cast<const uint4*>(b_ptr + k);
            *reinterpret_cast<uint4*>(smem.tile.b[1] + swz) = *reinterpret_cast<const uint4*>(b_ptr + k + 32);
            __syncthreads();

            #pragma unroll 1
            for (int q = 0; q < 2; ++q) {
                #pragma unroll 1
                for (int kk = 0; kk < 2; ++kk) {
                    const int c_lo = kk * 2;
                    const int c_hi = c_lo + 1;
                    const int ar = wm * 16 + r16;
                    const int bc0 = wn * 32 + r16;
                    const int bc1 = bc0 + 16;

                    const amd_wmma::F16x16 a = amd_wmma::load_f16(
                        smem.tile.a[q] + swz32_amd(ar, c_lo),
                        smem.tile.a[q] + swz32_amd(ar, c_hi));
                    const amd_wmma::F16x16 b0 = amd_wmma::load_f16(
                        smem.tile.b[q] + swz32_amd(bc0, c_lo),
                        smem.tile.b[q] + swz32_amd(bc0, c_hi));
                    w0 = amd_wmma::mma_exact(a, b0, w0);
                    const amd_wmma::F16x16 b1 = amd_wmma::load_f16(
                        smem.tile.b[q] + swz32_amd(bc1, c_lo),
                        smem.tile.b[q] + swz32_amd(bc1, c_hi));
                    w1 = amd_wmma::mma_exact(a, b1, w1);
                }
            }
            __syncthreads();
        }

        float one_plus_nw0 = 0.0f, one_plus_nw1 = 0.0f;
        if constexpr (!normalized) {
            const fp16* nw_h = norm_w + static_cast<size_t>(h) * H;
            one_plus_nw0 = 1.0f + __half2float(nw_h[col0]);
            one_plus_nw1 = 1.0f + __half2float(nw_h[col1]);
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = t0 + wm * 16 + amd_wmma::acc_row(lane, i);
            if (r < rows) {
                const size_t sb = (static_cast<size_t>(r) * HC + h) * H;
                if constexpr (normalized) {
                    const uint16_t raw0 = __builtin_nontemporal_load(
                        reinterpret_cast<const uint16_t*>(streams + sb + col0));
                    const uint16_t raw1 = __builtin_nontemporal_load(
                        reinterpret_cast<const uint16_t*>(streams + sb + col1));
                    fp16 xh0, xh1;
                    __builtin_memcpy(&xh0, &raw0, sizeof(fp16));
                    __builtin_memcpy(&xh1, &raw1, sizeof(fp16));
                    const float g0 = 1.0f / (1.0f + expf(-__half2float(__float2half(w0[i]))));
                    const float g1 = 1.0f / (1.0f + expf(-__half2float(__float2half(w1[i]))));
                    acc0[i] = __fmaf_rn(g0, __half2float(xh0), acc0[i]);
                    acc1[i] = __fmaf_rn(g1, __half2float(xh1), acc1[i]);
                } else {
                    const float inv = inv_rms[static_cast<size_t>(r) * HC + h];
                    const float x0 = __builtin_nontemporal_load(streams + sb + col0);
                    const float x1 = __builtin_nontemporal_load(streams + sb + col1);
                    const float g0 = 1.0f / (1.0f + expf(-__half2float(__float2half(w0[i]))));
                    const float g1 = 1.0f / (1.0f + expf(-__half2float(__float2half(w1[i]))));
                    acc0[i] = __fmaf_rn(g0, x0 * inv * one_plus_nw0, acc0[i]);
                    acc1[i] = __fmaf_rn(g1, x1 * inv * one_plus_nw1, acc1[i]);
                }
            }
        }
    }

    // Reuse the 8 KiB shared tile buffer for coalesced 16-byte stores to mixed.
    const int lc0 = wn * 32 + amd_wmma::acc_col(lane);
    const int lc1 = lc0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r_loc = wm * 16 + amd_wmma::acc_row(lane, i);
        smem.out[r_loc * BN + lc0] = __float2half(acc0[i] / static_cast<float>(HC));
        smem.out[r_loc * BN + lc1] = __float2half(acc1[i] / static_cast<float>(HC));
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r_loc = idx >> 3;
        const int lc8 = idx & 7;
        if (t0 + r_loc < rows) {
            const uint4 v = reinterpret_cast<const uint4*>(smem.out + r_loc * BN)[lc8];
            reinterpret_cast<uint4*>(mixed + static_cast<size_t>(t0 + r_loc) * H + d0)[lc8] = v;
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr bool normalized = std::is_same_v<T, fp16>;
    constexpr int BM = FUSED_UP_BM;
    constexpr int BN = FUSED_UP_BN;
    constexpr int RANK = FUSED_UP_RANK;
    constexpr int KSTEP = normalized ? 32 : 64;
    constexpr int STEPS = RANK / KSTEP;
    constexpr int K_HALVES = KSTEP / 32;
    constexpr int STAGES = normalized ? 3 : 2;
    constexpr int A_HALF_ELEMS = BM * 32;
    constexpr int B_HALF_ELEMS = BN * 32;

    const int t0 = static_cast<int>(normalized ? blockIdx.y : blockIdx.x) * BM;
    const int d0 = static_cast<int>(normalized ? blockIdx.x : blockIdx.y) * BN;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wm = wid >> 1;
    const int wn = wid & 1;

    __shared__ alignas(16) fp16 s_a[STAGES * K_HALVES * A_HALF_ELEMS]; // 24 KiB (norm) / 32 KiB
    __shared__ alignas(16) fp16 s_b[STAGES * K_HALVES * B_HALF_ELEMS]; // 12 KiB (norm) / 16 KiB

    const int group = lane >> 2;
    const int tg = lane & 3;
    const uint64_t p_pin = (rows <= L2_PIN_ROWS) ? l2_policy_evict_last() : l2_policy_evict_normal();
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
        const int sh = step / STEPS;
        const int sk = (step % STEPS) * KSTEP;
        const auto* b_row = b_base + static_cast<size_t>(sh) * H * RANK;
        #pragma unroll
        for (int kh = 0; kh < K_HALVES; ++kh) {
            const int tile = stg * K_HALVES + kh;
            const int k = sk + kh * 32;
            fp16* da = s_a + tile * A_HALF_ELEMS;
            cp_async_cg_16(da + a_swz0, a_ptr0 + k);
            cp_async_cg_16(da + a_swz1, a_ptr1 + k);
            cp_async_cg_16(s_b + tile * B_HALF_ELEMS + b_swz, b_row + k);
        }
        cp_async_commit();
    };

    issue_step(0, 0);
    if constexpr (normalized) issue_step(1, 1);
    #pragma unroll
    for (int h = 0; h < HC; ++h) {
        float w[2][4][4] = {};

        #pragma unroll
        for (int ks = 0; ks < STEPS; ++ks) {
            const int step = h * STEPS + ks;
            const int stg = normalized ? (step % STAGES) : (step & 1);
            if constexpr (normalized) cp_async_wait<1>();
            else cp_async_wait<0>();
            __syncthreads();
            const int next_step = step + (STAGES - 1);
            if (next_step < HC * STEPS) {
                issue_step(next_step, normalized ? ((stg + 2) % STAGES) : (next_step & 1));
            } else if constexpr (normalized) {
                cp_async_commit();
            }

            if (tg == 0 && ks < 4) {
                const int r = t0 + wm * 32 + ks * 8 + group;
                if (r < rows) {
                    prefetch_l1(streams + (static_cast<size_t>(r) * HC + h) * H + d0 + wn * 32);
                }
            }

            #pragma unroll
            for (int kh = 0; kh < K_HALVES; ++kh) {
                const int tile = stg * K_HALVES + kh;
                const fp16* ca = s_a + tile * A_HALF_ELEMS;
                const fp16* cb = s_b + tile * B_HALF_ELEMS;

                #pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int a_ck = kk * 2 + (lane >> 4);
                    const int a_r_m0 = wm * 32 + (lane & 15);
                    const int a_r_m1 = a_r_m0 + 16;
                    uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
                    ldmatrix_x4(a00, a01, a02, a03, ca + swz32(a_r_m0, a_ck));
                    ldmatrix_x4(a10, a11, a12, a13, ca + swz32(a_r_m1, a_ck));

                    #pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int b_ld_r = wn * 32 + ni * 8 + (lane & 7);
                        const int b_ck = kk * 2 + ((lane >> 3) & 1);
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, cb + swz32(b_ld_r, b_ck));
                        mma_m16n8k16_f16(w[0][ni][0], w[0][ni][1], w[0][ni][2], w[0][ni][3], a00, a01, a02, a03, b0, b1);
                        mma_m16n8k16_f16(w[1][ni][0], w[1][ni][1], w[1][ni][2], w[1][ni][3], a10, a11, a12, a13, b0, b1);
                    }
                }
            }
        }

        const fp16* nw_h = norm_w + static_cast<size_t>(h) * H;
        float2 nf[4] = {};
        if constexpr (!normalized) {
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int col = d0 + wn * 32 + ni * 8 + tg * 2;
                nf[ni] = __half22float2(__ldg(reinterpret_cast<const __half2*>(nw_h + col)));
            }
        }

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            #pragma unroll
            for (int half_r = 0; half_r < 2; ++half_r) {
                const int r = t0 + wm * 32 + mi * 16 + half_r * 8 + group;
                if (r < rows) {
                    const size_t sb = (static_cast<size_t>(r) * HC + h) * H;
                    const int slot = half_r * 2;
                    if constexpr (normalized) {
                        uint32_t raw[4];
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int col = d0 + wn * 32 + ni * 8 + tg * 2;
                            raw[ni] = ld_l2hint_u32(
                                reinterpret_cast<const uint32_t*>(streams + sb + col), p_first);
                        }
                        float g0[4], g1[4];
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            g0[ni] = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot]))));
                            g1[ni] = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot + 1]))));
                        }
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const float2 xv = __half22float2(*reinterpret_cast<const __half2*>(&raw[ni]));
                            acc[mi][ni][slot] = __fmaf_rn(g0[ni], xv.x, acc[mi][ni][slot]);
                            acc[mi][ni][slot + 1] = __fmaf_rn(g1[ni], xv.y, acc[mi][ni][slot + 1]);
                        }
                    } else {
                        const float inv = inv_rms[static_cast<size_t>(r) * HC + h];
                        const uint64_t sh = (r < L2_PIN_ROWS) ? p_pin : p_first;
                        float2 xv[4];
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int col = d0 + wn * 32 + ni * 8 + tg * 2;
                            xv[ni] = ld_l2hint_f2(reinterpret_cast<const float2*>(streams + sb + col), sh);
                        }
                        float g0[4], g1[4];
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            g0[ni] = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot]))));
                            g1[ni] = 1.0f / (1.0f + expf(-__half2float(__float2half(w[mi][ni][slot + 1]))));
                        }
                        #pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            acc[mi][ni][slot] = __fmaf_rn(g0[ni], xv[ni].x * inv * (1.0f + nf[ni].x), acc[mi][ni][slot]);
                            acc[mi][ni][slot + 1] = __fmaf_rn(g1[ni], xv[ni].y * inv * (1.0f + nf[ni].y), acc[mi][ni][slot + 1]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (normalized) cp_async_wait<0>();
    __syncthreads();
    // Reuse flat s_a (24 KiB / 32 KiB >= 16 KiB) for coalesced 16-byte stores to mixed.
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

    const uint64_t p_last = l2_policy_evict_last();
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

inline cudaError_t configure_fused_up_collapse(bool& supported) {
    cudaFuncAttributes attr{};
    auto err = cudaFuncGetAttributes(&attr, gr_fused_up_collapse_hc4_h2048_r256_kernel<float>);
    if (err != cudaSuccess) return err;
#if defined(__HIP_PLATFORM_AMD__)
    cudaFuncAttributes attr_fp16{};
    err = cudaFuncGetAttributes(&attr_fp16, gr_fused_up_collapse_hc4_h2048_r256_kernel<fp16>);
    if (err != cudaSuccess) return err;
    supported = true;
    return cudaSuccess;
#else
    supported = (attr.ptxVersion ? attr.ptxVersion : attr.binaryVersion) >= 80;
    if (!supported) return cudaSuccess;
    // Allow two blocks on each SM.
    err = cudaFuncSetAttribute(gr_fused_up_collapse_hc4_h2048_r256_kernel<float>,
                               cudaFuncAttributePreferredSharedMemoryCarveout,
                               cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) return err;
    return cudaFuncSetAttribute(gr_fused_up_collapse_hc4_h2048_r256_kernel<fp16>,
                                cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
#endif
}

inline cudaError_t launch_fused_up_collapse(
    cudaStream_t stream,
    const fp16* tmp_act,
    const fp16* up_w,
    const float* streams,
    const float* inv_rms,
    const fp16* norm_w,
    fp16* mixed,
    int rows,
    const fp16* normalized
) {
    if (rows <= 0) return cudaSuccess;
    const unsigned m_tiles = (static_cast<unsigned>(rows) + FUSED_UP_BM - 1) / FUSED_UP_BM;
    if (normalized) {
        const dim3 grid(H / FUSED_UP_BN, m_tiles);
        gr_fused_up_collapse_hc4_h2048_r256_kernel<<<grid, 256, 0, stream>>>(
            tmp_act, up_w, normalized, inv_rms, norm_w, mixed, rows);
    } else {
#if defined(__HIP_PLATFORM_AMD__)
        const dim3 grid(H / FUSED_UP_BN, m_tiles);
#else
        const dim3 grid(m_tiles, H / FUSED_UP_BN);
#endif
        gr_fused_up_collapse_hc4_h2048_r256_kernel<<<grid, 256, 0, stream>>>(
            tmp_act, up_w, streams, inv_rms, norm_w, mixed, rows);
    }
    return cudaGetLastError();
}

} // namespace hc_prefill
} // namespace qwen4
