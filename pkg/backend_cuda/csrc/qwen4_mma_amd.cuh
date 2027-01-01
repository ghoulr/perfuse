#pragma once

// Native RDNA 3 / 3.5 (wave32) 16x16x16 WMMA primitives for ROCm/HIP.
//
// Layout contract (wave32):
//   - A fragment: lane `l` holds row `l & 15`, contiguous k = 0..15 (lanes 0..15 and 16..31 duplicate).
//   - B fragment: lane `l` holds col `l & 15`, contiguous k = 0..15 (lanes 0..15 and 16..31 duplicate).
//   - C/D accumulator: each lane holds 8 FP32 elements at
//       row = 2 * i + (lane >> 4)  (i = 0..7),
//       col = lane & 15.
//
// Kept intentionally minimal: fragment loads, EXL3 mul1 B-tile packing, exact
// WMMA(A, B, 0) + FP32 accumulation, and lane-index helpers. Callers retain
// full control over LDS swizzling, transposes, and epilogues.

#if defined(__HIP_PLATFORM_AMD__)

#include <cstdint>

namespace qwen4 {
namespace amd_wmma {

using F16x16  = _Float16 __attribute__((ext_vector_type(16)));
using F32x8   = float    __attribute__((ext_vector_type(8)));

// Load 16 contiguous K elements from two 16-byte-aligned pointers (lo = k[0..7], hi = k[8..15]).
// Accepting separate halves lets callers pass independently XOR-swizzled 16-byte LDS addresses.
__device__ __forceinline__ F16x16 load_f16(const void* lo, const void* hi) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(lo);
    const uint4 v1 = *reinterpret_cast<const uint4*>(hi);
    uint4 raw[2] = {v0, v1};
    F16x16 frag;
    __builtin_memcpy(&frag, raw, sizeof(frag));
    return frag;
}

// Convenience load when k[0..15] is contiguous and 16-byte aligned (32 bytes total).
__device__ __forceinline__ F16x16 load_f16_32b(const void* ptr) {
    const auto* p = reinterpret_cast<const uint4*>(ptr);
    return load_f16(p, p + 1);
}

// Pack two adjacent CUDA m16n8k16 B-fragments (cols 0..7 in b0/b1, cols 8..15 in b2/b3)
// into one native wave32 16x16x16 FP16 WMMA B-fragment. Done once per 16x16 weight tile
// and reused across all M-tiles.
__device__ __forceinline__ F16x16 pack_mul1_b16(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, int lane
) {
    const int r16 = lane & 15;
    const bool hi_col = (r16 >= 8);
    const int base = (r16 & 7) << 2;
    uint32_t w[8];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = base + t;
        const uint32_t lo0 = __shfl(b0, src, 32);
        const uint32_t hi0 = __shfl(b1, src, 32);
        const uint32_t lo1 = __shfl(b2, src, 32);
        const uint32_t hi1 = __shfl(b3, src, 32);
        w[t]     = hi_col ? lo1 : lo0;
        w[t + 4] = hi_col ? hi1 : hi0;
    }
    F16x16 frag;
    __builtin_memcpy(&frag, w, sizeof(frag));
    return frag;
}

// Direct hardware WMMA(A, B, acc) — fastest path (zero extra VGPRs / v_add_f32).
// Use for self-contained kernels and once decode+verify share native WMMA.
__device__ __forceinline__ F32x8 mma_fused(F16x16 a, F16x16 b, F32x8 acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}

// Exact WMMA(A, B, 0) + separate FP32 accumulation to match the existing ROCm
// mma_m16n8k16_amd emulation rounding semantics bit-for-bit across K16 steps.
// The empty asm barrier prevents AMDGPU ISel from folding acc into WMMA C.
__device__ __forceinline__ F32x8 mma_exact(F16x16 a, F16x16 b, F32x8 acc) {
    const F32x8 zero_c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const F32x8 prod = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, zero_c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float pi = prod[i];
        asm volatile("" : "+v"(pi));
        acc[i] = __fadd_rn(acc[i], pi);
    }
    return acc;
}

__device__ __forceinline__ int acc_row(int lane, int i) { return (i << 1) | (lane >> 4); }
__device__ __forceinline__ int acc_col(int lane) { return lane & 15; }

} // namespace amd_wmma
} // namespace qwen4

#endif // defined(__HIP_PLATFORM_AMD__)
