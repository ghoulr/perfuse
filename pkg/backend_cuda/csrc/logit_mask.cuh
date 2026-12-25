#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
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
// - All-zero guard: if a masked row has zero allowed bits in [0, vocab_size), logits are left
//   untouched so downstream sampling never sees all -inf or produces NaN.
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

    const int32_t off = seq_mask_offsets[s];
    if (off < 0) return;

    const uint32_t* row_mask = masks + static_cast<size_t>(off);

    // Pass 1: check whether at least one token in [0, vocab_size) is permitted.
    const int full_words = vocab_size >> 5;
    const int tail_bits = vocab_size & 31;
    uint32_t any_valid = 0u;
    for (int w = threadIdx.x; w < full_words; w += blockDim.x) {
        any_valid |= row_mask[w];
    }
    if (threadIdx.x == 0 && tail_bits > 0) {
        const uint32_t tail_mask = (1u << tail_bits) - 1u;
        any_valid |= (row_mask[full_words] & tail_mask);
    }

    // Warp-level then block-level OR reduction (blockDim.x == 256).
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        any_valid |= __shfl_down_sync(0xFFFFFFFFu, any_valid, delta);
    }
    __shared__ uint32_t warp_or[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) warp_or[warp] = any_valid;
    __syncthreads();

    __shared__ uint32_t row_has_valid;
    if (threadIdx.x == 0) {
        uint32_t total = 0u;
        const int num_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < num_warps; ++w) total |= warp_or[w];
        row_has_valid = total;
    }
    __syncthreads();

    if (row_has_valid == 0u) return;

    // Pass 2: overwrite disallowed logits with -inf in coalesced order.
    T* row = logits + static_cast<size_t>(s) * vocab_size;
    const T neg_inf = neg_inf_val<T>();
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        const uint32_t word = row_mask[i >> 5];
        if (((word >> (i & 31)) & 1u) == 0u) {
            row[i] = neg_inf;
        }
    }
}

} // namespace perfuse_logit_mask
