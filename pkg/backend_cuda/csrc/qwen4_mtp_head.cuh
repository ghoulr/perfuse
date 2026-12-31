#pragma once

#include "fitq_mtp_head.cuh"

namespace qwen4_mtp {

using fp16 = __half;

// ============================================================================
// Dynamic Vocab-Block EXL3 / FITQ Draft Head (MTP Rounds Only)
// ============================================================================
//
// Accelerates autoregressive MTP draft candidate generation by evaluating only
// a dynamically selected subset of 128-token output blocks (`M` of `N128`)
// ranked per sequence on GPU from recent exact target verification logits and
// prompt token blocks. Supports EXL3 4/5/6-bit mul1 and FITQ 2.0 heads.
//
// Target verification always runs full-vocab `lm_head` and exact greedy
// acceptance, preserving token-for-token identical greedy output. Standalone
// `perfuse_cuda_qwen4_mtp_draft` does not pass a DraftHeadView and stays exact.

static constexpr int HEAD_MAX_INPUTS = 2048;
static constexpr int HEAD_MAX_BLOCKS = 2048;
static constexpr int HEAD_ACTIVE_BLOCKS = 192; // 24,576 tokens (~36 MiB trellis, L2-resident on 4090)
static constexpr float HEAD_EMA_DECAY = 0.92f;
static constexpr float HEAD_LOGIT_TAU = 3.5f;
static constexpr float HEAD_PROMPT_BONUS = 0.015f;

struct DraftHeadView {
    const uint16_t* active_blocks_pool = nullptr; // [cap, active_blocks]
    const int32_t* seq_slot_ptr = nullptr;        // [1] if single_seq_slot, else [num_rows]
    float* blk_max_val = nullptr;                 // [num_rows, active_blocks]
    uint32_t* blk_max_idx = nullptr;              // [num_rows, active_blocks]
    int active_blocks = 0;                        // 0 => exact full-vocab fallback
    bool single_seq_slot = true;                  // true => seq_slot_ptr[0]; false => seq_slot_ptr[row]
};

// Maps any finite float32 to a monotonic uint16 (BF16 precision, full float32 exponent range).
__device__ __forceinline__ uint16_t float_to_ord16(float x) {
    if (isnan(x)) return 0u;
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return static_cast<uint16_t>(ord >> 16);
}

// Shared intra-block split-K EXL3 4/5/6-bit mul1 body over per-row selected 128-column blocks.
template<int Rate, int WK, bool WriteLogits>
__device__ __forceinline__ void mtp_subset_head_mul1_body(
    const fp16* __restrict__ x,
    const fp16* __restrict__ suh,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    const uint16_t* __restrict__ active_blocks_pool,
    const int32_t* __restrict__ seq_slot_ptr,
    float* __restrict__ blk_max_val,
    uint32_t* __restrict__ blk_max_idx,
    fp16* __restrict__ out_logits,
    int inputs,
    int outputs,
    int active_blocks,
    bool single_seq_slot
) {
    constexpr int WN = 4;
    constexpr int NT = 2;
    constexpr int STEP = 4 * Rate;
    constexpr int TOTAL_W = WN * WK;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id & 3;
    const int wk = warp_id >> 2;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int row = blockIdx.y;

    const fp16* x_row = x + static_cast<size_t>(row) * inputs;
    const int seq_slot = seq_slot_ptr[single_seq_slot ? 0 : row];
    const uint16_t* block_ids = active_blocks_pool + static_cast<size_t>(seq_slot) * active_blocks;
    const int block_col128 = static_cast<int>(block_ids[blockIdx.x]);
    const int first_col = block_col128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const int num_k128 = inputs >> 7;

    alignas(16) __shared__ union {
        fp16 x[HEAD_MAX_INPUTS];
        float out[WK][128];
    } smem;

    for (int c = warp_id; c < num_k128; c += TOTAL_W) {
        exl3::transform_to_smem(x_row + c * 128, suh + c * 128, smem.x + c * 128, lane);
    }
    __syncthreads();

    const int k_tiles = inputs >> 4;
#if defined(__HIP_PLATFORM_AMD__)
    // Native RDNA 3.5 wave32 16x16x16 WMMA path with software trellis prefetch.
    // When WK == 1 (4 waves/CTA for high 40-CU occupancy), 4-chunk K accumulation
    // preserves the exact WK == 4 FP32 reduction order bit-for-bit with zero extra LDS.
    using RawTile = std::conditional_t<Rate == 8, uint32_t, exl3::RawWords3>;
    auto load_tile = [&](int k_tile, int n) __attribute__((always_inline)) -> RawTile {
        const auto* tile = trellis + (static_cast<size_t>(k_tile) * cols + first_col + n) * STEP;
        if constexpr (Rate == 8) return __ldg(tile + lane);
        else return exl3::load_raw3<Rate>(tile, lane);
    };
    const qwen4::amd_wmma::F32x8 zero_c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    constexpr int CHUNKS = (WK == 1) ? 4 : 1;
    float total[NT] = {};

    for (int ch = 0; ch < CHUNKS; ++ch) {
        const int k_first = (WK == 1) ? ((k_tiles * ch) / 4) : ((k_tiles * wk) / WK);
        const int k_last = (WK == 1) ? ((k_tiles * (ch + 1)) / 4) : ((k_tiles * (wk + 1)) / WK);
        float sub[NT] = {};
        if (k_first < k_last) {
            RawTile pre[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) pre[n] = load_tile(k_first, n);
            #pragma unroll 1
            for (int k = k_first; k < k_last; ++k) {
                const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16_32b(smem.x + k * 16);
                RawTile cur[NT];
                #pragma unroll
                for (int n = 0; n < NT; ++n) cur[n] = pre[n];
                if (k + 1 < k_last) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) pre[n] = load_tile(k + 1, n);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    if constexpr (Rate == 8) exl3::decode_mul1_sub4_warp<8>(cur[n], lane, b);
                    else exl3::decode_raw3<Rate>(cur[n], lane, b);
                    const qwen4::amd_wmma::F16x16 b_frag =
                        qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                    const qwen4::amd_wmma::F32x8 prod =
                        __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, zero_c);
                    float p0 = prod[0];
                    asm volatile("" : "+v"(p0));
                    sub[n] = __fadd_rn(sub[n], p0);
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) total[n] = __fadd_rn(total[n], sub[n]);
    }

    __syncthreads();
    if (lane < 16) {
        float* row_out = smem.out[wk] + wn * NT * 16 + lane;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            row_out[n * 16] = total[n];
        }
    }
    __syncthreads();
#else
    const int k_first = (k_tiles * wk) / WK;
    const int k_last = (k_tiles * (wk + 1)) / WK;

    float sum[NT][2][4] = {};
    for (int k = k_first; k < k_last; ++k) {
        const auto* p = reinterpret_cast<const uint32_t*>(smem.x + k * 16 + col);
        uint32_t a[4] = {p[0], p[0], p[4], p[4]};
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint32_t b[4];
            const auto* tile = trellis + (static_cast<size_t>(k) * cols + first_col + n) * STEP;
            exl3::decode_mul1_dense_gmem<Rate>(tile, lane, b);
            mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
        }
    }

    __syncthreads();
    if (lane < 4) {
        float* row_out = smem.out[wk] + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(row_out + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(row_out + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
    __syncthreads();
#endif

    if (warp_id == 0) {
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            auto p = *reinterpret_cast<const float4*>(smem.out[w] + lane * 4);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
        exl3::had128(v, lane);
        const int out_col = block_col128 * 128 + lane * 4;
        const auto sv = *reinterpret_cast<const exl3::Pack<fp16>*>(svh + out_col);

        if constexpr (WriteLogits) {
            exl3::Pack<fp16> y;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y.v[i] = fp16(v[i] * __half2float(sv.v[i]));
            }
            *reinterpret_cast<exl3::Pack<fp16>*>(
                out_logits + (static_cast<size_t>(row) * active_blocks + blockIdx.x) * 128 + lane * 4) = y;
        } else {
            float best_v = -INFINITY;
            uint32_t best_i = static_cast<uint32_t>(out_col);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = __half2float(fp16(v[i] * __half2float(sv.v[i])));
                uint32_t idx = static_cast<uint32_t>(out_col + i);
                if (val > best_v) {
                    best_v = val;
                    best_i = idx;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffff, best_v, off);
                uint32_t oi = __shfl_down_sync(0xffffffff, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                const size_t out_idx = static_cast<size_t>(row) * active_blocks + blockIdx.x;
                blk_max_val[out_idx] = best_v;
                blk_max_idx[out_idx] = best_i;
            }
        }
    }
}

// Intra-block split-K EXL3 4/5/6-bit mul1 projection over per-row selected
// 128-column blocks, with fused block-level FP16 argmax (no logits write).
// Grid: dim3(active_blocks, num_rows), Block: 128 * WK.
template<int Rate, int WK>
#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(128 * WK, WK == 1 ? 8 : (WK == 4 ? 2 : 4))
#else
__global__ __launch_bounds__(128 * WK, WK == 4 ? 2 : 4)
#endif
void mtp_subset_head_mul1_kernel(
    const fp16* __restrict__ x,
    const fp16* __restrict__ suh,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    const uint16_t* __restrict__ active_blocks_pool,
    const int32_t* __restrict__ seq_slot_ptr,
    float* __restrict__ blk_max_val,
    uint32_t* __restrict__ blk_max_idx,
    int inputs,
    int outputs,
    int active_blocks,
    bool single_seq_slot = true
) {
    mtp_subset_head_mul1_body<Rate, WK, false>(
        x, suh, trellis, svh, active_blocks_pool, seq_slot_ptr,
        blk_max_val, blk_max_idx, nullptr, inputs, outputs, active_blocks, single_seq_slot);
}

// Intra-block split-K EXL3 4/5/6-bit mul1 projection over per-row selected
// 128-column blocks, writing compact FP16 subset logits [num_rows, active_blocks * 128]
// for lossless stochastic (T > 0) or penalized speculative drafting.
// Grid: dim3(active_blocks, num_rows), Block: 128 * WK.
template<int Rate, int WK>
#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(128 * WK, WK == 1 ? 8 : (WK == 4 ? 2 : 4))
#else
__global__ __launch_bounds__(128 * WK, WK == 4 ? 2 : 4)
#endif
void mtp_subset_head_mul1_logits_kernel(
    const fp16* __restrict__ x,
    const fp16* __restrict__ suh,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    const uint16_t* __restrict__ active_blocks_pool,
    const int32_t* __restrict__ seq_slot_ptr,
    fp16* __restrict__ out_logits,
    int inputs,
    int outputs,
    int active_blocks,
    bool single_seq_slot = true
) {
    mtp_subset_head_mul1_body<Rate, WK, true>(
        x, suh, trellis, svh, active_blocks_pool, seq_slot_ptr,
        nullptr, nullptr, out_logits, inputs, outputs, active_blocks, single_seq_slot);
}

__global__ void mtp_head_reduce_argmax_kernel(
    const float* __restrict__ vals,
    const uint32_t* __restrict__ idxs,
    uint32_t* __restrict__ out_token,
    int n
) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x * n;
    float best = -INFINITY;
    uint32_t token = UINT32_MAX;
    for (int i = tid; i < n; i += 256) {
        const float v = vals[row + i];
        const uint32_t id = idxs[row + i];
        if (v > best || (v == best && id < token)) {
            best = v;
            token = id;
        }
    }

    __shared__ float maxima[8];
    __shared__ uint32_t tokens[8];
    const float m = warp_reduce_max(best);
    const uint32_t idx = __reduce_min_sync(0xffffffffu, best == m ? token : UINT32_MAX);
    if ((tid & 31) == 0) {
        maxima[tid >> 5] = m;
        tokens[tid >> 5] = idx;
    }
    __syncthreads();
    if (tid < 32) {
        const float v = tid < 8 ? maxima[tid] : -INFINITY;
        const float maximum = warp_reduce_max(v);
        const uint32_t winner = __reduce_min_sync(0xffffffffu, tid < 8 && v == maximum ? tokens[tid] : UINT32_MAX);
        if (tid == 0) out_token[blockIdx.x] = winner;
    }
}

// Marks 128-token blocks seen in prompt/prefill tokens for one sequence slot (bitmask).
__global__ void mtp_head_mark_tokens_kernel(
    const uint32_t* __restrict__ tokens,
    uint32_t q_start,
    uint32_t q_end,
    uint32_t* __restrict__ prompt_mask,
    int n128,
    const uint32_t* __restrict__ prev_tokens = nullptr,
    const uint8_t* __restrict__ skip_mask = nullptr
) {
    uint32_t i = q_start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q_end) return;
    if (skip_mask && skip_mask[i]) return;
    int32_t id = static_cast<int32_t>(tokens[i]);
    uint32_t tok = (id < 0 && prev_tokens) ? prev_tokens[~id] : static_cast<uint32_t>(id);
    int b = static_cast<int>(tok >> 7);
    if (b >= 0 && b < n128) {
        atomicOr(&prompt_mask[b >> 5], 1u << (b & 31));
    }
}

// One warp per 128-token block. Ordered FP16 keys rank NaN as -inf and
// canonicalize signed zero. The inverted offset breaks ties by lowest ID.
__global__ void mtp_head_extract_block_max_kernel(
    const fp16* __restrict__ logits,
    float* __restrict__ values,
    uint32_t* __restrict__ indices,
    int n128
) {
    const int b = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n128) return;
    const int lane = threadIdx.x & 31;
    const size_t i = static_cast<size_t>(blockIdx.y) * n128 + b;
    const auto pack = reinterpret_cast<const exl3::Pack<fp16>*>(logits)[i * 32 + lane];
    uint32_t best = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t key = to_ordered(pack.v[j]);
        best = max(best, (key << 7) | (127u - (lane * 4 + j)));
    }
    best = __reduce_max_sync(0xffffffffu, best);
    if (lane == 0) {
        values[i] = ordered_to_float<fp16>(best >> 7);
        indices[i] = b * 128 + (127u - (best & 127u));
    }
}

// Start with prompt blocks, then update scores only from verified rows.
// Grid: B blocks (B == 1 uses result_buf; B >= 1 uses out_counts + query_starts).
__global__ void mtp_head_update_select_blocks_kernel(
    const float* __restrict__ row_blk_max,         // [total_rows, n128]
    const uint32_t* __restrict__ result_buf,       // B == 1: [A, tokens...] or null before first verify
    const int32_t* __restrict__ seq_slot_ptr,      // [B]
    float* __restrict__ seq_scores_pool,           // [cap, n128]
    const uint32_t* __restrict__ prompt_mask_pool, // [cap, mask_words]
    uint16_t* __restrict__ active_blocks_pool,     // [cap, active_blocks]
    int n128,
    int mask_words,
    int max_k,
    int active_blocks,
    const uint32_t* __restrict__ out_counts = nullptr,  // B >= 1: [B] accepted counts
    const uint32_t* __restrict__ query_starts = nullptr // B >= 1: [B + 1] row offsets
) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int seq_slot = seq_slot_ptr[s];
    const uint32_t qs = query_starts ? query_starts[s] : 0u;
    const int seq_max_k = query_starts ? static_cast<int>(query_starts[s + 1] - qs) : max_k;
    int A = 0;
    if (out_counts) {
        A = min(static_cast<int>(out_counts[s]), seq_max_k);
    } else if (result_buf) {
        A = min(static_cast<int>(result_buf[0]), seq_max_k);
    }
    constexpr int MAX_ROW_CACHE = 64;
    if (A > MAX_ROW_CACHE) A = MAX_ROW_CACHE;

    float* seq_scores = seq_scores_pool + static_cast<size_t>(seq_slot) * n128;
    const uint32_t* pmask = prompt_mask_pool + static_cast<size_t>(seq_slot) * mask_words;
    uint16_t* out_blocks = active_blocks_pool + static_cast<size_t>(seq_slot) * active_blocks;

    // Compute true per-row maximum across all n128 blocks (exact for both greedy and T > 0 stochastic).
    __shared__ float s_row_max[MAX_ROW_CACHE];
    __shared__ float s_warp_max[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    for (int r = 0; r < A; ++r) {
        float local_max = -INFINITY;
        const size_t row_off = static_cast<size_t>(qs + r) * n128;
        for (int b = tid; b < n128; b += blockDim.x) {
            float v = row_blk_max[row_off + b];
            if (v > local_max) local_max = v;
        }
        float wm = warp_reduce_max(local_max);
        if (lane == 0) s_warp_max[warp] = wm;
        __syncthreads();
        if (warp == 0) {
            float v = lane < 8 ? s_warp_max[lane] : -INFINITY;
            float rm = warp_reduce_max(v);
            if (lane == 0) s_row_max[r] = rm;
        }
        __syncthreads();
    }

    __shared__ uint16_t s_ord[HEAD_MAX_BLOCKS];
    for (int b = tid; b < n128; b += blockDim.x) {
        float sc = seq_scores[b];
        for (int r = 0; r < A; ++r) {
            float rm = s_row_max[r];
            float bm = row_blk_max[static_cast<size_t>(qs + r) * n128 + b];
            float margin = (isfinite(rm) && isfinite(bm)) ? (bm - rm) : -60.0f;
            if (margin < -60.0f) margin = -60.0f;
            if (margin > 0.0f) margin = 0.0f;
            float p = expf(margin / HEAD_LOGIT_TAU);
            sc = sc * HEAD_EMA_DECAY + (1.0f - HEAD_EMA_DECAY) * p;
        }
        seq_scores[b] = sc;
        const bool in_prompt = ((pmask[b >> 5] >> (b & 31)) & 1u) != 0u;
        float key = sc + (in_prompt ? HEAD_PROMPT_BONUS : 0.0f);
        s_ord[b] = float_to_ord16(key);
    }
    __syncthreads();

    qwen4_kv::select_topk(s_ord, n128, out_blocks, active_blocks);
}

struct DraftHeadState {
    template <typename Visit>
    void checkpoint_segments(Visit visit) {
        if (!enabled) return;
        visit(seq_prompt_mask, mask_words * sizeof(uint32_t));
        visit(seq_scores, n128 * sizeof(float));
        visit(seq_active_blocks, active_blocks * sizeof(uint16_t));
    }

    bool enabled = false;
    int vocab_size = 0;
    int n128 = 0;
    int mask_words = 0;
    int active_blocks = HEAD_ACTIVE_BLOCKS;

    int capacity = 0;
    uint64_t buf_gen = 0;

    DeviceBuf seq_scores;        // [cap, n128] float
    DeviceBuf seq_prompt_mask;   // [cap, mask_words] uint32 bitmask
    DeviceBuf seq_active_blocks; // [cap, active_blocks] uint16
    // Draft and target projections use the same storage on the compute stream.
    DeviceBuf blk_max_val;       // [MAX_ROUND_VERIFY, n128] float
    DeviceBuf blk_max_idx;       // [MAX_ROUND_VERIFY, n128] uint32

    std::vector<uint8_t> seq_ready; // 1 once at least one verify round populated seq_active_blocks

    template <typename State>
    void finalize(State& st, int max_verify_k, int init_cap) {
        vocab_size = st.lm_head.outputs;
        n128 = vocab_size >> 7;
        mask_words = (n128 + 31) >> 5;
        const bool exl3_ok = !st.lm_head.quantized.empty()
            && st.lm_head.quantized.size() == 1
            && st.lm_head.quantized[0].parts() == 1
            && st.lm_head.quantized[0].codebook == 2
            && exl3::is_mul1_dense(st.lm_head.quantized[0].rate2);
        const bool fitq_ok = !st.lm_head.quantized.empty()
            && st.lm_head.quantized.size() == 1
            && fitq_mtp_head::is_supported_head(
                st.lm_head.quantized[0].fitq, st.lm_head.inputs, vocab_size);
        enabled = (exl3_ok || fitq_ok)
            && st.lm_head.inputs > 0 && st.lm_head.inputs <= HEAD_MAX_INPUTS
            && (st.lm_head.inputs & 127) == 0
            && vocab_size > 0 && (vocab_size & 127) == 0
            && n128 <= HEAD_MAX_BLOCKS
            && active_blocks > 0 && active_blocks < n128;
        if (!enabled) return;

        const size_t blocks = static_cast<size_t>(max_verify_k) * n128;
        blk_max_val.ensure(blocks * sizeof(float));
        blk_max_idx.ensure(blocks * sizeof(uint32_t));
        // Pre-allocate 16 slots (~134 KiB) so 1->2 Solo transitions never reallocate or sync.
        ensure_capacity(std::max(16, init_cap), st.stream);
    }

    size_t slot_bytes() const {
        if (!enabled) return 0;
        return static_cast<size_t>(n128) * sizeof(float)
             + static_cast<size_t>(mask_words) * sizeof(uint32_t)
             + static_cast<size_t>(active_blocks) * sizeof(uint16_t);
    }

    void reset_slot_gpu(int slot, cudaStream_t stream) {
        if (!enabled || slot < 0 || slot >= capacity) return;
        const size_t sc_bytes = static_cast<size_t>(n128) * sizeof(float);
        const size_t pm_bytes = static_cast<size_t>(mask_words) * sizeof(uint32_t);
        check_cuda(cudaMemsetAsync(seq_scores.as<uint8_t>() + static_cast<size_t>(slot) * sc_bytes,
                                   0, sc_bytes, stream), "zero mtp head seq_scores");
        check_cuda(cudaMemsetAsync(seq_prompt_mask.as<uint8_t>() + static_cast<size_t>(slot) * pm_bytes,
                                   0, pm_bytes, stream), "zero mtp head prompt_mask");
        if (static_cast<size_t>(slot) < seq_ready.size()) seq_ready[slot] = 0;
    }

    void invalidate_seq(int slot) {
        if (slot >= 0 && static_cast<size_t>(slot) < seq_ready.size()) {
            seq_ready[slot] = 0;
        }
    }

    void ensure_capacity(int needed, cudaStream_t stream) {
        if (!enabled || needed <= capacity) return;
        const size_t sc_slot = static_cast<size_t>(n128) * sizeof(float);
        const size_t pm_slot = static_cast<size_t>(mask_words) * sizeof(uint32_t);
        const size_t ab_slot = static_cast<size_t>(active_blocks) * sizeof(uint16_t);

        DeviceBuf next_sc, next_pm, next_ab;
        next_sc.ensure(static_cast<size_t>(needed) * sc_slot);
        next_pm.ensure(static_cast<size_t>(needed) * pm_slot);
        next_ab.ensure(static_cast<size_t>(needed) * ab_slot);

        if (capacity > 0) {
            check_cuda(cudaMemcpyAsync(next_sc.ptr, seq_scores.ptr, static_cast<size_t>(capacity) * sc_slot,
                                       cudaMemcpyDeviceToDevice, stream), "grow mtp head scores");
            check_cuda(cudaMemcpyAsync(next_pm.ptr, seq_prompt_mask.ptr, static_cast<size_t>(capacity) * pm_slot,
                                       cudaMemcpyDeviceToDevice, stream), "grow mtp head pmask");
            check_cuda(cudaMemcpyAsync(next_ab.ptr, seq_active_blocks.ptr, static_cast<size_t>(capacity) * ab_slot,
                                       cudaMemcpyDeviceToDevice, stream), "grow mtp head active");
        }
        check_cuda(cudaMemsetAsync(next_sc.as<uint8_t>() + static_cast<size_t>(capacity) * sc_slot,
                                   0, static_cast<size_t>(needed - capacity) * sc_slot, stream),
                   "zero new mtp head scores");
        check_cuda(cudaMemsetAsync(next_pm.as<uint8_t>() + static_cast<size_t>(capacity) * pm_slot,
                                   0, static_cast<size_t>(needed - capacity) * pm_slot, stream),
                   "zero new mtp head pmask");
        check_cuda(cudaMemsetAsync(next_ab.as<uint8_t>() + static_cast<size_t>(capacity) * ab_slot,
                                   0, static_cast<size_t>(needed - capacity) * ab_slot, stream),
                   "zero new mtp head active");

        seq_scores = std::move(next_sc);
        seq_prompt_mask = std::move(next_pm);
        seq_active_blocks = std::move(next_ab);
        seq_ready.resize(static_cast<size_t>(needed), 0);
        capacity = needed;
        ++buf_gen;
    }

    void ensure_rows(int rows) {
        if (!enabled || rows <= 0) return;
        const size_t needed = static_cast<size_t>(rows) * n128;
        const size_t val_bytes = needed * sizeof(float);
        const size_t idx_bytes = needed * sizeof(uint32_t);
        if (!(blk_max_val.owned && val_bytes <= blk_max_val.bytes) ||
            !(blk_max_idx.owned && idx_bytes <= blk_max_idx.bytes)) {
            ++buf_gen;
            blk_max_val.ensure(val_bytes);
            blk_max_idx.ensure(idx_bytes);
        }
    }

    DraftHeadView make_view(const int32_t* seq_slot_ptr, bool single_seq_slot = true) const {
        DraftHeadView v;
        if (!enabled) return v;
        v.active_blocks_pool = seq_active_blocks.as<uint16_t>();
        v.seq_slot_ptr = seq_slot_ptr;
        v.blk_max_val = blk_max_val.as<float>();
        v.blk_max_idx = blk_max_idx.as<uint32_t>();
        v.active_blocks = active_blocks;
        v.single_seq_slot = single_seq_slot;
        return v;
    }

    void record_prefill_tokens(
        const uint32_t* d_tokens,
        int seq_slot,
        uint32_t q_start,
        uint32_t q_end,
        bool is_pos_zero,
        cudaStream_t stream,
        const uint32_t* prev_tokens_dev = nullptr,
        const uint8_t* skip_mask_dev = nullptr
    ) {
        if (!enabled || seq_slot < 0 || seq_slot >= capacity) return;
        if (is_pos_zero) {
            reset_slot_gpu(seq_slot, stream);
        }
        const uint32_t len = q_end - q_start;
        if (len > 0) {
            mtp_head_mark_tokens_kernel<<<(len + 255) / 256, 256, 0, stream>>>(
                d_tokens, q_start, q_end,
                seq_prompt_mask.as<uint32_t>() + static_cast<size_t>(seq_slot) * mask_words,
                n128, prev_tokens_dev, skip_mask_dev);
            check_cuda(cudaGetLastError(), "mtp_head_mark_tokens_kernel");
        }
    }

    void extract_block_max(
        const fp16* logits,
        int rows,
        cudaStream_t stream
    ) const {
        if (!enabled) return;
        mtp_head_extract_block_max_kernel<<<dim3((n128 + 7) / 8, rows), 256, 0, stream>>>(
            logits, blk_max_val.as<float>(), blk_max_idx.as<uint32_t>(), n128);
        check_cuda(cudaGetLastError(), "mtp_head_extract_block_max_kernel");
    }

    void launch_verify(
        const fp16* logits, const GpuSamplingParams* params, uint32_t* tokens,
        int rows, cudaStream_t stream
    ) const {
        if (!enabled) {
            sample_logits_kernel<<<rows, 256, 0, stream>>>(logits, params, tokens, rows, vocab_size);
            check_cuda(cudaGetLastError(), "sample_logits_kernel(verify)");
            return;
        }
        extract_block_max(logits, rows, stream);
        mtp_head_reduce_argmax_kernel<<<rows, 256, 0, stream>>>(
            blk_max_val.as<float>(), blk_max_idx.as<uint32_t>(), tokens, n128);
        check_cuda(cudaGetLastError(), "mtp_head_reduce_argmax_kernel(verify)");
    }

    void select_blocks(
        const uint32_t* result_buf_dev,
        const int32_t* seq_slot_dev,
        int max_k,
        cudaStream_t stream
    ) const {
        if (!enabled) return;
        mtp_head_update_select_blocks_kernel<<<1, 256, 0, stream>>>(
            blk_max_val.as<float>(), result_buf_dev, seq_slot_dev,
            seq_scores.as<float>(), seq_prompt_mask.as<uint32_t>(),
            seq_active_blocks.as<uint16_t>(),
            n128, mask_words, max_k, active_blocks);
        check_cuda(cudaGetLastError(), "mtp_head_update_select_blocks_kernel");
    }

    void select_blocks_batch(
        const uint32_t* out_counts_dev,
        const uint32_t* query_starts_dev,
        const int32_t* seq_slots_dev,
        int num_seqs,
        cudaStream_t stream
    ) const {
        if (!enabled || num_seqs <= 0) return;
        mtp_head_update_select_blocks_kernel<<<static_cast<unsigned>(num_seqs), 256, 0, stream>>>(
            blk_max_val.as<float>(), nullptr, seq_slots_dev,
            seq_scores.as<float>(), seq_prompt_mask.as<uint32_t>(),
            seq_active_blocks.as<uint16_t>(),
            n128, mask_words, 0, active_blocks, out_counts_dev, query_starts_dev);
        check_cuda(cudaGetLastError(), "mtp_head_update_select_blocks_kernel(batch)");
    }

    static void launch_draft_head(
        cudaStream_t stream,
        const exl3::Matrix& lm_head,
        int inputs,
        const fp16* hidden,
        const DraftHeadView& view,
        uint32_t* out_token,
        int num_rows = 1
    ) {
        const int M = view.active_blocks;
        if (lm_head.fitq.data) {
            fitq_mtp_head::launch_subset_head_argmax(
                stream, lm_head.fitq, hidden,
                view.active_blocks_pool, view.seq_slot_ptr,
                view.blk_max_val, view.blk_max_idx,
                M, num_rows, view.single_seq_slot);
            check_cuda(cudaGetLastError(), "fitq_subset_head_kernel");
        } else {
            exl3::dispatch_mul1_dense(lm_head.rate2, [&](auto rate_tag) {
#if defined(__HIP_PLATFORM_AMD__)
                mtp_subset_head_mul1_kernel<decltype(rate_tag)::value, 1><<<dim3(M, num_rows), 128, 0, stream>>>(
#else
                mtp_subset_head_mul1_kernel<decltype(rate_tag)::value, 4><<<dim3(M, num_rows), 512, 0, stream>>>(
#endif
                    hidden, lm_head.suh.as<fp16>(), lm_head.trellis.as<uint32_t>(),
                    lm_head.svh.as<fp16>(), view.active_blocks_pool, view.seq_slot_ptr,
                    view.blk_max_val, view.blk_max_idx, inputs, lm_head.outputs, M, view.single_seq_slot);
            });
            check_cuda(cudaGetLastError(), "mtp_subset_head_mul1_kernel");
        }

        mtp_head_reduce_argmax_kernel<<<num_rows, 256, 0, stream>>>(
            view.blk_max_val, view.blk_max_idx, out_token, M);
        check_cuda(cudaGetLastError(), "mtp_head_reduce_argmax_kernel");
    }

    static void launch_draft_head_logits(
        cudaStream_t stream,
        const exl3::Matrix& lm_head,
        int inputs,
        const fp16* hidden,
        const DraftHeadView& view,
        fp16* out_logits,
        int num_rows = 1
    ) {
        const int M = view.active_blocks;
        if (lm_head.fitq.data) {
            fitq_mtp_head::launch_subset_head_logits(
                stream, lm_head.fitq, hidden,
                view.active_blocks_pool, view.seq_slot_ptr,
                out_logits, M, num_rows, view.single_seq_slot);
            check_cuda(cudaGetLastError(), "fitq_subset_head_kernel(logits)");
            return;
        }
        exl3::dispatch_mul1_dense(lm_head.rate2, [&](auto rate_tag) {
#if defined(__HIP_PLATFORM_AMD__)
            mtp_subset_head_mul1_logits_kernel<decltype(rate_tag)::value, 1><<<dim3(M, num_rows), 128, 0, stream>>>(
#else
            mtp_subset_head_mul1_logits_kernel<decltype(rate_tag)::value, 4><<<dim3(M, num_rows), 512, 0, stream>>>(
#endif
                hidden, lm_head.suh.as<fp16>(), lm_head.trellis.as<uint32_t>(),
                lm_head.svh.as<fp16>(), view.active_blocks_pool, view.seq_slot_ptr,
                out_logits, inputs, lm_head.outputs, M, view.single_seq_slot);
        });
        check_cuda(cudaGetLastError(), "mtp_subset_head_mul1_logits_kernel");
    }
};

} // namespace qwen4_mtp
