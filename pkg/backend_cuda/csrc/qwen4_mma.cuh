#pragma once

#include <cuda_runtime.h>
#include <cstdint>

// Shared tensor-core and cache-streaming primitives for Qwen4 kernels.
namespace qwen4 {

__device__ __forceinline__ uint4 ld_global_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#else
    __trap();
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

} // namespace qwen4
