#pragma once

// FITQ 2.0 dynamic vocabulary-block subset draft head for Qwen4 MTP rounds.
// Evaluates only `active_blocks` selected 128-token output blocks per row using
// exact block-128 dynamic INT8 activations (A8) fused into CTA shared memory,
// with either fused block-level FP16 argmax (zero logits write) or compact FP16
// subset logits for stochastic / penalized speculative drafting.

#include "fitq.cuh"
#include "gpu_compat.cuh"
#include "ordered_float.cuh"

#include <cstdint>

namespace fitq_mtp_head {

using fp16 = __half;

static constexpr int kMaxInputs = 2048;

inline bool is_supported_head(const fitq::View& fm, int inputs, int outputs) {
    return fm.data != nullptr
        && (reinterpret_cast<uintptr_t>(fm.data) & 7u) == 0u
        && fm.scales != nullptr
        && fm.in_signs != nullptr
        && fitq::centre(fm.words) > 0.0f
        && fm.rot_in == 128
        && (fm.rot_out == 1 || (fm.rot_out == 128 && fm.out_signs != nullptr))
        && fm.inputs == inputs
        && fm.outputs == outputs
        && inputs > 0 && inputs <= kMaxInputs
        && (inputs & 127) == 0
        && outputs > 0 && (outputs & 127) == 0;
}

namespace detail {

__device__ __forceinline__ uint32_t argmax_key(float value, int offset) {
    const uint32_t ord = to_ordered(__float2half(value));
    return (ord << 7) | (127u - static_cast<uint32_t>(offset));
}

__device__ __forceinline__ void store_argmax(uint32_t key, int block, size_t idx, float* values, uint32_t* ids) {
    key = __reduce_max_sync(0xffffffffu, key);
    if (threadIdx.x == 0) {
        values[idx] = ordered_to_float<fp16>(static_cast<uint16_t>(key >> 7));
        ids[idx] = static_cast<uint32_t>(block * 128) + (127u - (key & 127u));
    }
}

template<int FixedW, bool WriteLogits>
__global__ __launch_bounds__(256, 4)
void fitq_subset_head_kernel(
    const fp16* __restrict__ x,
    fitq::View m,
    const uint16_t* __restrict__ active_blocks_pool,
    const int32_t* __restrict__ seq_slot_ptr,
    float* __restrict__ blk_max_val,
    uint32_t* __restrict__ blk_max_idx,
    fp16* __restrict__ out_logits,
    int active_blocks,
    bool single_seq_slot
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.y;
    const int seq_slot = seq_slot_ptr[single_seq_slot ? 0 : row];
    const int block_col128 = static_cast<int>(
        active_blocks_pool[static_cast<size_t>(seq_slot) * active_blocks + blockIdx.x]);

    const int n_tiles = m.outputs >> 4;
    const int n_tile = block_col128 * 8 + wid;
    const int n_blocks = m.inputs >> 7;
    const int words = FixedW > 0 ? FixedW : m.words;

    const int ln = lane >> 1;
    const int lk_half = lane & 1;
    const int base_i = ln * 16 + lk_half * 8;
    const int out_n = n_tile * 16 + ln;

    alignas(16) __shared__ uint32_t s_a[kMaxInputs / 128][32];
    alignas(16) __shared__ float2 s_meta[kMaxInputs / 128];
    alignas(16) __shared__ union {
        uint32_t tile[FixedW == 64 ? 1 : 8][2][FixedW == 64 ? 1 : 48];
        float y[128];
    } s_work;
    __shared__ uint32_t s_warp_best[8];

    const fp16* x_row = x + static_cast<size_t>(row) * m.inputs;
    for (int b = wid; b < n_blocks; b += 8) {
        const float2 meta = fitq::proj_detail::quantize_a8_warp(x_row, m.in_signs, b, lane, s_a[b]);
        if (lane == 0) s_meta[b] = meta;
    }
    __syncthreads();

    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    float dot = 0.0f;
    float bias = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < n_blocks; ++b) {
        int32_t acc[1] = {0};
        if (words == 64) {
            const uint8_t* plain_w = static_cast<const uint8_t*>(m.data) + static_cast<size_t>(out_n) * m.inputs;
            fitq::proj_detail::accum_k128_plain8(plain_w + b * 128, lk_half, &s_a[b], acc);
        } else if constexpr (FixedW != 64) {
            fitq::proj_detail::accum_k128_packed<1, FixedW>(
                streams, n_tiles, n_tile, b, words, lane, base_i, lk_half, s_work.tile[wid], &s_a[b], acc);
        }
        const int32_t blk_dot = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
        const float2 bm = s_meta[b];
        dot = fmaf(bm.x, static_cast<float>(blk_dot), dot);
        bias += bm.y;
    }

    const float c_eff = words >= 40 ? (fitq::centre(words) - 128.0f) : fitq::centre(words);
    const float val = (m.scales[out_n] * m.unit) * fmaf(-c_eff, bias, dot);
    const size_t out_idx = static_cast<size_t>(row) * active_blocks + blockIdx.x;
    const size_t block_out_base = out_idx * 128;

    if (m.rot_out == 1) {
        if constexpr (WriteLogits) {
            if (lk_half == 0) {
                out_logits[block_out_base + wid * 16 + ln] = __float2half(val);
            }
        } else {
            uint32_t key = lk_half == 0 ? argmax_key(val, wid * 16 + ln) : 0u;
            key = __reduce_max_sync(0xffffffffu, key);
            if (lane == 0) s_warp_best[wid] = key;
            __syncthreads();
            if (wid == 0) {
                store_argmax(lane < 8 ? s_warp_best[lane] : 0u, block_col128, out_idx, blk_max_val, blk_max_idx);
            }
        }
        return;
    }

    // rot_out == 128: gather block outputs, apply inverse FWHT + output signs.
    __syncthreads();
    if (lk_half == 0) {
        s_work.y[wid * 16 + ln] = val;
    }
    __syncthreads();

    if (wid == 0) {
        const float4 p = *reinterpret_cast<const float4*>(&s_work.y[lane * 4]);
        float v[4] = {p.x, p.y, p.z, p.w};
        fitq::proj_detail::had128(v, lane);
        const int col = block_col128 * 128 + lane * 4;
        fitq::proj_detail::apply_signs4(v, m.out_signs, col);

        if constexpr (WriteLogits) {
            fitq::proj_detail::store_out4<fp16>(out_logits + block_out_base + lane * 4, v, false);
        } else {
            uint32_t best = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                best = max(best, argmax_key(v[j], lane * 4 + j));
            }
            store_argmax(best, block_col128, out_idx, blk_max_val, blk_max_idx);
        }
    }
}

} // namespace detail

inline void launch_subset_head_argmax(
    cudaStream_t stream,
    const fitq::View& m,
    const fp16* hidden,
    const uint16_t* active_blocks_pool,
    const int32_t* seq_slot_ptr,
    float* blk_max_val,
    uint32_t* blk_max_idx,
    int active_blocks,
    int num_rows,
    bool single_seq_slot
) {
    if (!fitq::proj_detail::aligned4(hidden)) {
        throw std::runtime_error("FITQ subset head input must be aligned to four elements");
    }
    fitq::proj_detail::dispatch_dense_words(m.words, [&](auto w_tag) {
        detail::fitq_subset_head_kernel<decltype(w_tag)::value, false>
            <<<dim3(active_blocks, num_rows), 256, 0, stream>>>(
                hidden, m, active_blocks_pool, seq_slot_ptr,
                blk_max_val, blk_max_idx, nullptr, active_blocks, single_seq_slot);
    });
}

inline void launch_subset_head_logits(
    cudaStream_t stream,
    const fitq::View& m,
    const fp16* hidden,
    const uint16_t* active_blocks_pool,
    const int32_t* seq_slot_ptr,
    fp16* out_logits,
    int active_blocks,
    int num_rows,
    bool single_seq_slot
) {
    if (!fitq::proj_detail::aligned4(hidden) || (m.rot_out == 128 && !fitq::proj_detail::aligned4(out_logits))) {
        throw std::runtime_error("FITQ subset head input and rotated output must be aligned to four elements");
    }
    fitq::proj_detail::dispatch_dense_words(m.words, [&](auto w_tag) {
        detail::fitq_subset_head_kernel<decltype(w_tag)::value, true>
            <<<dim3(active_blocks, num_rows), 256, 0, stream>>>(
                hidden, m, active_blocks_pool, seq_slot_ptr,
                nullptr, nullptr, out_logits, active_blocks, single_seq_slot);
    });
}

} // namespace fitq_mtp_head
