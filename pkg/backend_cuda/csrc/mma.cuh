#pragma once

#include "gpu_compat.cuh"
#include <cstdint>

namespace cuda_mma {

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

} // namespace cuda_mma
