#pragma once

#include "gpu_compat.cuh"
#include <cstdint>

// Shared tensor-core and cache-streaming primitives for Qwen4 kernels.
#if defined(__HIP_PLATFORM_AMD__)
#include "qwen4_mma_amd.cuh"
#endif

namespace qwen4 {

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* p) {
    return perfuse_ld_global_cs_u4(p);
}

#if !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
#endif

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :
        : "r"(addr), "l"(gmem_ptr)
        : "memory"
    );
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_cg_16_zfill(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__HIP_PLATFORM_AMD__)
    if (src_bytes >= 16) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else if (src_bytes <= 0) {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    } else {
        auto* dst = reinterpret_cast<uint8_t*>(smem_ptr);
        const auto* src = reinterpret_cast<const uint8_t*>(gmem_ptr);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            dst[i] = (i < src_bytes) ? src[i] : 0u;
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = smem_u32(smem_ptr);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(addr), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    (void)src_bytes;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__HIP_PLATFORM_AMD__)
    // Synchronous copy on HIP; callers synchronize with __syncthreads().
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
    __trap();
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__HIP_PLATFORM_AMD__)
    // Synchronous copy on HIP; no outstanding async copy groups.
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#else
    __trap();
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
namespace detail {

__device__ __forceinline__ uint32_t shfl_word4(uint4 v, int src_lane, int word_idx) {
    uint32_t w0 = __shfl(v.x, src_lane, 32);
    uint32_t w1 = __shfl(v.y, src_lane, 32);
    uint32_t w2 = __shfl(v.z, src_lane, 32);
    uint32_t w3 = __shfl(v.w, src_lane, 32);
    return (word_idx == 0) ? w0 : (word_idx == 1) ? w1 : (word_idx == 2) ? w2 : w3;
}

__device__ __forceinline__ uint32_t shfl_u16_from_u4(uint4 v, int src_lane, int elem_idx) {
    uint32_t word = shfl_word4(v, src_lane, elem_idx >> 1);
    return (elem_idx & 1) ? (word >> 16) : (word & 0xFFFFu);
}

} // namespace detail
#endif

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint4 row = *reinterpret_cast<const uint4*>(ptr);
    const int grp = lane >> 2;
    const int tid = lane & 3;
    r0 = detail::shfl_word4(row, grp,      tid);
    r1 = detail::shfl_word4(row, grp + 8,  tid);
    r2 = detail::shfl_word4(row, grp + 16, tid);
    r3 = detail::shfl_word4(row, grp + 24, tid);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)ptr;
    r0 = r1 = r2 = r3 = 0u;
    __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint4 row = *reinterpret_cast<const uint4*>(ptr);
    const int col = lane >> 2;
    const int r_even = (lane & 3) * 2;
    const int r_odd = r_even + 1;
    auto gather_t = [&](int base) -> uint32_t {
        uint32_t lo = detail::shfl_u16_from_u4(row, base + r_even, col);
        uint32_t hi = detail::shfl_u16_from_u4(row, base + r_odd,  col);
        return lo | (hi << 16);
    };
    r0 = gather_t(0);
    r1 = gather_t(8);
    r2 = gather_t(16);
    r3 = gather_t(24);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
#else
    (void)ptr;
    r0 = r1 = r2 = r3 = 0u;
    __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const uint4 row = (lane < 16) ? *reinterpret_cast<const uint4*>(ptr) : make_uint4(0u, 0u, 0u, 0u);
    const int grp = lane >> 2;
    const int tid = lane & 3;
    r0 = detail::shfl_word4(row, grp,     tid);
    r1 = detail::shfl_word4(row, grp + 8, tid);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
#else
    (void)ptr;
    r0 = r1 = 0u;
    __trap();
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
namespace detail {

template <bool IsBf16>
__device__ __forceinline__ void mma_m16n8k16_amd(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    using half16 = _Float16 __attribute__((ext_vector_type(16)));
    using short16 = short __attribute__((ext_vector_type(16)));
    using float8 = float __attribute__((ext_vector_type(8)));
    using Frag = std::conditional_t<IsBf16, short16, half16>;

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int r16 = lane & 15;
    const int base_grp = r16 & 7;
    const bool hi_row = (r16 >= 8);

    uint32_t a_words[8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = base_grp * 4 + t;
        const uint32_t lo0 = __shfl(a0, src, 32);
        const uint32_t lo1 = __shfl(a1, src, 32);
        const uint32_t hi0 = __shfl(a2, src, 32);
        const uint32_t hi1 = __shfl(a3, src, 32);
        a_words[t]     = hi_row ? lo1 : lo0;
        a_words[t + 4] = hi_row ? hi1 : hi0;
    }
    Frag a_frag;
    __builtin_memcpy(&a_frag, a_words, sizeof(a_frag));

    uint32_t b_words[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = (r16 & 7) * 4 + t;
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        if (r16 < 8) {
            b_words[t]     = v0;
            b_words[t + 4] = v1;
        }
    }
    Frag b_frag;
    __builtin_memcpy(&b_frag, b_words, sizeof(b_frag));

    const float8 zero_c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float8 out;
    if constexpr (IsBf16) {
        out = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, zero_c);
    } else {
        out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, zero_c);
    }

    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const int half_sel = (grp & 1) * 16;
    const int idx_lo = grp >> 1;
    const int idx_hi = (grp + 8) >> 1;

    const float lo_vals[4] = { out[0], out[1], out[2], out[3] };
    const float hi_vals[4] = { out[4], out[5], out[6], out[7] };

    float s_lo0 = 0.0f, s_lo1 = 0.0f, s_hi0 = 0.0f, s_hi1 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v_lo0 = __shfl(lo_vals[k], half_sel + col0, 32);
        const float v_lo1 = __shfl(lo_vals[k], half_sel + col1, 32);
        const float v_hi0 = __shfl(hi_vals[k], half_sel + col0, 32);
        const float v_hi1 = __shfl(hi_vals[k], half_sel + col1, 32);
        if (idx_lo == k) { s_lo0 = v_lo0; s_lo1 = v_lo1; }
        if (idx_hi == k + 4) { s_hi0 = v_hi0; s_hi1 = v_hi1; }
    }
    d0 += s_lo0;
    d1 += s_lo1;
    d2 += s_hi0;
    d3 += s_hi1;
}

} // namespace detail
#endif

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__HIP_PLATFORM_AMD__)
    detail::mma_m16n8k16_amd<false>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
    __trap();
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__HIP_PLATFORM_AMD__)
    detail::mma_m16n8k16_amd<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
    __trap();
#endif
}

} // namespace qwen4
