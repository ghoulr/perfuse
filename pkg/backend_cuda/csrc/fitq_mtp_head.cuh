#pragma once

// FITQ 2.0 dynamic vocabulary-block subset draft head for Qwen4 MTP rounds.
// Evaluates only `active_blocks` selected 128-token output blocks per row using
// exact block-128 dynamic INT8 activations (A8) fused into CTA shared memory,
// with either fused block-level FP16 argmax (zero logits write) or compact FP16
// subset logits for stochastic / penalized speculative drafting.
//
// Directly reuses fitq.cuh shared primitives (had128, load_half4_f32,
// apply_signs4, dp4a_s8, store_out4, accum_k128_packed, dispatch_dense_words).

#include "fitq.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

__device__ __forceinline__ uint16_t to_ordered_f16(fp16 x) {
    uint16_t raw = __half_as_ushort(x);
    if ((raw & 0x7FFFu) > 0x7c00u) {
        raw = 0x8000u | 0x7c00u; // map NaN to -inf
    } else if (raw == 0x8000u) {
        raw = 0x0000u; // normalize -0.0 to +0.0
    }
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __forceinline__ float ordered_to_f32_f16(uint16_t ord) {
    uint16_t raw = (ord & 0x8000u) ? static_cast<uint16_t>(ord & 0x7FFFu) : static_cast<uint16_t>(~ord);
    return __half2float(__ushort_as_half(raw));
}

// Block-128 dynamic INT8 activation quantization into CTA shared memory (0-ULP identical to fitq.cuh).
__device__ __forceinline__ void quantize_a8_to_smem(
    const fp16* __restrict__ x_row,
    const uint32_t* __restrict__ in_signs,
    int n_blocks,
    int wid,
    int lane,
    uint32_t (*s_a)[32],
    float2* s_meta
) {
    for (int b = wid; b < n_blocks; b += 8) {
        const int col = b * 128 + lane * 4;
        float v[4];
        fitq::proj_detail::load_half4_f32(x_row + col, v);
        float2 meta;
        fitq::proj_detail::quantize_block128(v, in_signs, col, lane, s_a[b][lane], meta);
        if (lane == 0) s_meta[b] = meta;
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
    const bool is_plain8 = (FixedW == 64) || (FixedW == 0 && words == 64);
    const bool needs_xor = (FixedW > 0) ? (FixedW >= 40) : (words >= 40);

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

    quantize_a8_to_smem(x + static_cast<size_t>(row) * m.inputs, m.in_signs,
                        n_blocks, wid, lane, s_a, s_meta);
    __syncthreads();

    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    float dot = 0.0f;
    float bias = 0.0f;

    #pragma unroll 1
    for (int b = 0; b < n_blocks; ++b) {
        int32_t acc[1] = {0};
        if (is_plain8) {
            const uint8_t* plain_w = static_cast<const uint8_t*>(m.data) + static_cast<size_t>(out_n) * m.inputs;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint2 w2 = *reinterpret_cast<const uint2*>(plain_w + (b * 8 + j) * 16 + lk_half * 8);
                const int a_off = j * 4 + lk_half * 2;
                acc[0] = fitq::proj_detail::dp4a_s8(w2.x ^ 0x80808080u, s_a[b][a_off], acc[0]);
                acc[0] = fitq::proj_detail::dp4a_s8(w2.y ^ 0x80808080u, s_a[b][a_off + 1], acc[0]);
            }
        } else if constexpr (FixedW != 64) {
            fitq::proj_detail::accum_k128_packed<false, 1, FixedW>(
                streams, n_tiles, n_tile, b, words, lane, base_i, lk_half,
                s_work.tile[wid], reinterpret_cast<const uint32_t (&)[1][32]>(s_a[b]), acc);
        }
        const int32_t blk_dot = acc[0] + __shfl_xor_sync(0xffffffffu, acc[0], 1);
        const float2 bm = s_meta[b];
        dot = fmaf(bm.x, static_cast<float>(blk_dot), dot);
        bias += bm.y;
    }

    const float c_eff = needs_xor ? (fitq::centre(words) - 128.0f) : fitq::centre(words);
    const float val = (m.scales[out_n] * m.unit) * fmaf(-c_eff, bias, dot);
    const size_t block_out_base = (static_cast<size_t>(row) * active_blocks + blockIdx.x) * 128;

    if (m.rot_out == 1) {
        if constexpr (WriteLogits) {
            if (lk_half == 0) {
                out_logits[block_out_base + wid * 16 + ln] = __float2half(val);
            }
        } else {
            uint32_t key = 0u;
            if (lk_half == 0) {
                const uint32_t ord = to_ordered_f16(__float2half(val));
                key = (ord << 7) | (127u - static_cast<uint32_t>(wid * 16 + ln));
            }
            key = __reduce_max_sync(0xffffffffu, key);
            if (lane == 0) s_warp_best[wid] = key;
            __syncthreads();
            if (wid == 0) {
                uint32_t bkey = (lane < 8) ? s_warp_best[lane] : 0u;
                bkey = __reduce_max_sync(0xffffffffu, bkey);
                if (lane == 0) {
                    const size_t out_idx = static_cast<size_t>(row) * active_blocks + blockIdx.x;
                    blk_max_val[out_idx] = ordered_to_f32_f16(static_cast<uint16_t>(bkey >> 7));
                    blk_max_idx[out_idx] = static_cast<uint32_t>(block_col128 * 128) + (127u - (bkey & 127u));
                }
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
                const uint32_t key = (static_cast<uint32_t>(to_ordered_f16(__float2half(v[j]))) << 7)
                                   | (127u - static_cast<uint32_t>(lane * 4 + j));
                best = max(best, key);
            }
            best = __reduce_max_sync(0xffffffffu, best);
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(row) * active_blocks + blockIdx.x;
                blk_max_val[out_idx] = ordered_to_f32_f16(static_cast<uint16_t>(best >> 7));
                blk_max_idx[out_idx] = static_cast<uint32_t>(block_col128 * 128) + (127u - (best & 127u));
            }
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
    fitq::proj_detail::dispatch_dense_words(m.words, [&](auto w_tag) {
        detail::fitq_subset_head_kernel<decltype(w_tag)::value, true>
            <<<dim3(active_blocks, num_rows), 256, 0, stream>>>(
                hidden, m, active_blocks_pool, seq_slot_ptr,
                nullptr, nullptr, out_logits, active_blocks, single_seq_slot);
    });
}

} // namespace fitq_mtp_head
