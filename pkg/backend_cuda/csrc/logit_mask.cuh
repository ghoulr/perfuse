#pragma once

#include "gpu_compat.cuh"
#include <cstdint>
#include <type_traits>

namespace perfuse_logit_mask {

template <class T>
__device__ __forceinline__ T neg_inf_val() {
    if constexpr (std::is_same_v<T, __half>) {
        return __ushort_as_half(0xFC00u);
    } else {
        return __ushort_as_bfloat16(0xFF80u);
    }
}

// Applies optional per-sample uint32 bitmasks in-place to [num_samples, vocab_size] FP16/BF16 logits.
// - seq_mask_offsets[s] < 0: sample row s is unconstrained (skipped immediately).
// - seq_mask_offsets[s] >= 0: word offset into `masks` for sample row s; bit (v & 31) of word (v >> 5)
//   is 1 if token v is allowed, 0 if forbidden (overwritten with -inf).
// Never silently falls back to unconstrained logits on an all-zero mask; callers reject empty masks
// on host before launch, and sample_logits_kernel handles all -inf rows without producing NaN.
template <class T>
__global__ void apply_logit_mask_kernel(
    T* __restrict__ logits,
    const uint32_t* __restrict__ masks,
    const int32_t* __restrict__ seq_mask_offsets,
    int num_samples,
    int vocab_size
) {
    const int s = blockIdx.x;
    if (s >= num_samples || vocab_size <= 0) return;

    const int32_t off = seq_mask_offsets ? seq_mask_offsets[s] : s * ((vocab_size + 31) / 32);
    if (off < 0) return;

    const uint32_t* row_mask = masks + static_cast<size_t>(off);
    T* row = logits + static_cast<size_t>(s) * vocab_size;
    const T neg_inf = neg_inf_val<T>();

    // Split wide rows across blocks without changing the packed mask stride.
    for (unsigned i = blockIdx.y * blockDim.x + threadIdx.x; i < unsigned(vocab_size); i += gridDim.y * blockDim.x) {
        const uint32_t word = row_mask[i >> 5];
        if (((word >> (i & 31)) & 1u) == 0u) {
            row[i] = neg_inf;
        }
    }
}

} // namespace perfuse_logit_mask
