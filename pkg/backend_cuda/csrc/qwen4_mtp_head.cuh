#pragma once

namespace qwen4_mtp {

using fp16 = __half;

// ============================================================================
// Dynamic Vocab-Block EXL3 6-bit Draft Head (MTP Rounds Only)
// ============================================================================
//
// Accelerates autoregressive MTP draft candidate generation by evaluating only
// a dynamically selected subset of 128-token EXL3 output blocks (`M` of `N128`)
// ranked per sequence on GPU from recent exact target verification logits and
// prompt token blocks.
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
    const int32_t* seq_slot_ptr = nullptr;        // [1]
    float* blk_max_val = nullptr;                 // [active_blocks]
    uint32_t* blk_max_idx = nullptr;              // [active_blocks]
    int active_blocks = 0;                        // 0 => exact full-vocab fallback
};

// Maps any finite float32 to a monotonic uint16 (BF16 precision, full float32 exponent range).
__device__ __forceinline__ uint16_t float_to_ord16(float x) {
    if (isnan(x)) return 0u;
    uint32_t u = __float_as_uint(x);
    if (u == 0x80000000u) u = 0u;
    uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return static_cast<uint16_t>(ord >> 16);
}

// Intra-block split-K EXL3 6-bit mul1 single-row projection over selected
// 128-column blocks, with fused block-level FP16 argmax (no logits write).
template<int WK>
__global__ __launch_bounds__(128 * WK, WK == 4 ? 2 : 4)
void mtp_subset_head_6bit_mul1_kernel(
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
    int active_blocks
) {
    constexpr int WN = 4;
    constexpr int NT = 2;
    constexpr int STEP = 48; // 4 * rate2 (rate2 == 12)
    constexpr int TOTAL_W = WN * WK;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id & 3;
    const int wk = warp_id >> 2;
    const int col = (lane & 3) * 2;

    const int seq_slot = seq_slot_ptr[0];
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
        exl3::transform_to_smem(x + c * 128, suh + c * 128, smem.x + c * 128, lane);
    }
    __syncthreads();

    const int k_tiles = inputs >> 4;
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
            exl3::fragment<12, 2>(tile, lane, 12, 2, b);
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
            blk_max_val[blockIdx.x] = best_v;
            blk_max_idx[blockIdx.x] = best_i;
        }
    }
}

__global__ void mtp_head_reduce_argmax_kernel(
    const float* __restrict__ vals,
    const uint32_t* __restrict__ idxs,
    uint32_t* __restrict__ out_token,
    int n
) {
    float best_v = -INFINITY;
    uint32_t best_i = 0u;
    bool has_any = false;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = vals[i];
        uint32_t idx = idxs[i];
        if (!has_any || v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
            has_any = true;
        }
    }
    __shared__ float sv[256];
    __shared__ uint32_t si[256];
    __shared__ uint8_t sh[256];
    sv[threadIdx.x] = best_v;
    si[threadIdx.x] = best_i;
    sh[threadIdx.x] = has_any ? 1u : 0u;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sh[threadIdx.x + s]) {
            float ov = sv[threadIdx.x + s];
            uint32_t oi = si[threadIdx.x + s];
            if (!sh[threadIdx.x] || ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
                sh[threadIdx.x] = 1u;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out_token[0] = si[0];
}

// Marks 128-token blocks seen in prompt/prefill tokens for one sequence slot (bitmask).
__global__ void mtp_head_mark_tokens_kernel(
    const uint32_t* __restrict__ tokens,
    uint32_t q_start,
    uint32_t q_end,
    uint32_t* __restrict__ prompt_mask,
    int n128
) {
    uint32_t i = q_start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q_end) return;
    int b = static_cast<int>(tokens[i] >> 7);
    if (b >= 0 && b < n128) {
        atomicOr(&prompt_mask[b >> 5], 1u << (b & 31));
    }
}

// Extracts per-128-token-block max logit for each accepted verify row r in [0, A).
// Grid: (n128, 1, 1), Block: 32 (one warp per 128-token block, 4 FP16 per lane).
__global__ void mtp_head_extract_block_max_kernel(
    const fp16* __restrict__ logits,         // [K, V]
    const uint32_t* __restrict__ result_buf, // result_buf[0] = A
    float* __restrict__ row_blk_max,         // [max_k, n128]
    int vocab_size,
    int n128,
    int max_k
) {
    int b = blockIdx.x;
    int lane = threadIdx.x;
    int A = static_cast<int>(result_buf[0]);
    if (A > max_k) A = max_k;
    int base = b * 128 + lane * 4;
    for (int r = 0; r < A; ++r) {
        const auto pack = *reinterpret_cast<const exl3::Pack<fp16>*>(
            logits + static_cast<size_t>(r) * vocab_size + base);
        float m = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float v = __half2float(pack.v[i]);
            if (v > m) m = v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, m, off);
            if (o > m) m = o;
        }
        if (lane == 0) {
            row_blk_max[static_cast<size_t>(r) * n128 + b] = m;
        }
    }
}

// Updates per-sequence block relevance EMA from accepted verify rows [0..A-1]
// and selects exact top-M blocks into seq_active_blocks[seq_slot][0..M-1] via
// a 2-pass 256-bin radix histogram in shared memory.
// Grid: 1, Block: 256.
__global__ void mtp_head_update_select_blocks_kernel(
    const float* __restrict__ row_blk_max,        // [max_k, n128]
    const uint32_t* __restrict__ result_buf,      // result_buf[0] = A
    const int32_t* __restrict__ seq_slot_ptr,
    float* __restrict__ seq_scores_pool,           // [cap, n128]
    const uint32_t* __restrict__ prompt_mask_pool, // [cap, mask_words]
    uint16_t* __restrict__ active_blocks_pool,     // [cap, active_blocks]
    int n128,
    int mask_words,
    int max_k,
    int active_blocks
) {
    const int tid = threadIdx.x;
    const int seq_slot = seq_slot_ptr[0];
    int A = static_cast<int>(result_buf[0]);
    if (A <= 0) return;
    if (A > max_k) A = max_k;

    float* seq_scores = seq_scores_pool + static_cast<size_t>(seq_slot) * n128;
    const uint32_t* pmask = prompt_mask_pool + static_cast<size_t>(seq_slot) * mask_words;
    uint16_t* out_blocks = active_blocks_pool + static_cast<size_t>(seq_slot) * active_blocks;

    __shared__ float s_row_max[8];
    __shared__ float s_red[256];
    __shared__ uint16_t s_ord[HEAD_MAX_BLOCKS];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_eq[256];
    __shared__ uint32_t s_meta[5]; // 0: thresh, 1: target_hi, 2: need_hi, 3: keep_eq, 4: gt_total

    // 1. Global row_max[r] across all n128 blocks for accepted steps r in [0, A).
    for (int r = 0; r < A; ++r) {
        const float* rb = row_blk_max + static_cast<size_t>(r) * n128;
        float rm = -INFINITY;
        for (int b = tid; b < n128; b += blockDim.x) {
            float v = rb[b];
            if (v > rm) rm = v;
        }
        s_red[tid] = rm;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                float o = s_red[tid + s];
                if (o > s_red[tid]) s_red[tid] = o;
            }
            __syncthreads();
        }
        if (tid == 0) s_row_max[r] = s_red[0];
        __syncthreads();
    }

    // 2. Update per-block normalized probability EMA and map selection key to uint16.
    for (int b = tid; b < n128; b += blockDim.x) {
        float sc = seq_scores[b];
        for (int r = 0; r < A; ++r) {
            float rm = s_row_max[r];
            float bm = row_blk_max[static_cast<size_t>(r) * n128 + b];
            float margin = (isfinite(rm) && isfinite(bm)) ? (bm - rm) : -60.0f;
            if (margin < -60.0f) margin = -60.0f;
            float p = expf(margin / HEAD_LOGIT_TAU);
            sc = sc * HEAD_EMA_DECAY + (1.0f - HEAD_EMA_DECAY) * p;
        }
        seq_scores[b] = sc;
        const bool in_prompt = ((pmask[b >> 5] >> (b & 31)) & 1u) != 0u;
        float key = sc + (in_prompt ? HEAD_PROMPT_BONUS : 0.0f);
        s_ord[b] = float_to_ord16(key);
    }
    __syncthreads();

    // 3. Exact 2-pass 256-bin radix selection for top `active_blocks` out of `n128`.
    s_hist[tid] = 0u;
    __syncthreads();
    for (int b = tid; b < n128; b += blockDim.x) {
        atomicAdd(&s_hist[s_ord[b] >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0u, thi = 0u, need = static_cast<uint32_t>(active_blocks);
        for (int hi = 255; hi >= 0; --hi) {
            if (cum + s_hist[hi] >= static_cast<uint32_t>(active_blocks)) {
                thi = static_cast<uint32_t>(hi);
                need = static_cast<uint32_t>(active_blocks) - cum;
                break;
            }
            cum += s_hist[hi];
        }
        s_meta[1] = thi;
        s_meta[2] = need;
    }
    __syncthreads();

    const uint32_t target_hi = s_meta[1];
    s_hist[tid] = 0u;
    __syncthreads();
    for (int b = tid; b < n128; b += blockDim.x) {
        if ((s_ord[b] >> 8) == target_hi) {
            atomicAdd(&s_hist[s_ord[b] & 0xFFu], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = 0u, tlo = 0u;
        const uint32_t need = s_meta[2];
        for (int lo = 255; lo >= 0; --lo) {
            if (cum + s_hist[lo] >= need) {
                tlo = static_cast<uint32_t>(lo);
                break;
            }
            cum += s_hist[lo];
        }
        const uint32_t gt_in_hi = cum;
        const uint32_t gt_above = static_cast<uint32_t>(active_blocks) - need;
        s_meta[0] = (target_hi << 8) | tlo;
        s_meta[3] = need - gt_in_hi;
        s_meta[4] = gt_above + gt_in_hi;
    }
    __syncthreads();

    // 4. Compact winning block indices in ascending block ID order for memory locality.
    const uint32_t thresh = s_meta[0];
    const uint32_t keep_eq = s_meta[3];
    const uint32_t gt_total = s_meta[4];
    const int chunk = (n128 + blockDim.x - 1) / blockDim.x;
    const int b0 = tid * chunk;
    const int b1 = min(b0 + chunk, n128);

    uint32_t my_gt = 0u, my_eq = 0u;
    for (int b = b0; b < b1; ++b) {
        uint32_t o = s_ord[b];
        if (o > thresh) ++my_gt;
        else if (o == thresh) ++my_eq;
    }
    s_hist[tid] = my_gt;
    s_eq[tid] = my_eq;
    __syncthreads();
    if (tid == 0) {
        uint32_t acc_gt = 0u, acc_eq = 0u;
        for (int t = 0; t < 256; ++t) {
            uint32_t g = s_hist[t], e = s_eq[t];
            s_hist[t] = acc_gt;
            s_eq[t] = acc_eq;
            acc_gt += g;
            acc_eq += e;
        }
    }
    __syncthreads();

    uint32_t pos_gt = s_hist[tid];
    uint32_t pos_eq = s_eq[tid];
    for (int b = b0; b < b1; ++b) {
        uint32_t o = s_ord[b];
        if (o > thresh) {
            out_blocks[pos_gt++] = static_cast<uint16_t>(b);
        } else if (o == thresh) {
            if (pos_eq < keep_eq) {
                out_blocks[gt_total + pos_eq] = static_cast<uint16_t>(b);
            }
            ++pos_eq;
        }
    }
}

struct DraftHeadState {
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
    DeviceBuf row_blk_max;       // [MAX_ROUND_VERIFY, n128] float
    DeviceBuf blk_max_val;       // [active_blocks] float
    DeviceBuf blk_max_idx;       // [active_blocks] uint32

    std::vector<uint8_t> seq_ready; // 1 once at least one verify round populated seq_active_blocks

    template <typename State>
    void finalize(State& st, int max_verify_k, int init_cap) {
        vocab_size = st.lm_head.outputs;
        n128 = vocab_size >> 7;
        mask_words = (n128 + 31) >> 5;
        enabled = !st.lm_head.quantized.empty()
            && st.lm_head.quantized.size() == 1
            && st.lm_head.quantized[0].parts() == 1
            && st.lm_head.quantized[0].codebook == 2
            && st.lm_head.quantized[0].rate2 == 12
            && st.lm_head.inputs > 0 && st.lm_head.inputs <= HEAD_MAX_INPUTS
            && (st.lm_head.inputs & 127) == 0
            && vocab_size > 0 && (vocab_size & 127) == 0
            && n128 <= HEAD_MAX_BLOCKS
            && active_blocks > 0 && active_blocks < n128;
        if (!enabled) return;

        row_blk_max.ensure(static_cast<size_t>(max_verify_k) * n128 * sizeof(float));
        blk_max_val.ensure(static_cast<size_t>(active_blocks) * sizeof(float));
        blk_max_idx.ensure(static_cast<size_t>(active_blocks) * sizeof(uint32_t));
        // Pre-allocate 16 slots (~134 KiB) so 1->2 Solo transitions never reallocate or sync.
        ensure_capacity(std::max(16, init_cap), st.stream);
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

    DraftHeadView make_view(const int32_t* seq_slot_ptr) const {
        DraftHeadView v;
        if (!enabled) return v;
        v.active_blocks_pool = seq_active_blocks.as<uint16_t>();
        v.seq_slot_ptr = seq_slot_ptr;
        v.blk_max_val = blk_max_val.as<float>();
        v.blk_max_idx = blk_max_idx.as<uint32_t>();
        v.active_blocks = active_blocks;
        return v;
    }

    void record_prefill_tokens(
        const uint32_t* d_tokens,
        int seq_slot,
        uint32_t q_start,
        uint32_t q_end,
        bool is_pos_zero,
        cudaStream_t stream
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
                n128);
            check_cuda(cudaGetLastError(), "mtp_head_mark_tokens_kernel");
        }
    }

    void launch_update_from_verify(
        const fp16* logits_dev,
        const uint32_t* result_buf_dev,
        const int32_t* seq_slot_dev,
        int max_k,
        cudaStream_t stream
    ) const {
        if (!enabled) return;
        mtp_head_extract_block_max_kernel<<<n128, 32, 0, stream>>>(
            logits_dev, result_buf_dev, row_blk_max.as<float>(),
            vocab_size, n128, max_k);
        check_cuda(cudaGetLastError(), "mtp_head_extract_block_max_kernel");

        mtp_head_update_select_blocks_kernel<<<1, 256, 0, stream>>>(
            row_blk_max.as<float>(), result_buf_dev, seq_slot_dev,
            seq_scores.as<float>(), seq_prompt_mask.as<uint32_t>(),
            seq_active_blocks.as<uint16_t>(),
            n128, mask_words, max_k, active_blocks);
        check_cuda(cudaGetLastError(), "mtp_head_update_select_blocks_kernel");
    }

    static void launch_draft_head(
        cudaStream_t stream,
        const exl3::Matrix& lm_head,
        int inputs,
        const fp16* hidden,
        const DraftHeadView& view,
        uint32_t* out_token
    ) {
        const int M = view.active_blocks;
        mtp_subset_head_6bit_mul1_kernel<4><<<M, 512, 0, stream>>>(
            hidden, lm_head.suh.as<fp16>(), lm_head.trellis.as<uint32_t>(),
            lm_head.svh.as<fp16>(), view.active_blocks_pool, view.seq_slot_ptr,
            view.blk_max_val, view.blk_max_idx, inputs, lm_head.outputs, M);
        check_cuda(cudaGetLastError(), "mtp_subset_head_6bit_mul1_kernel");

        mtp_head_reduce_argmax_kernel<<<1, 256, 0, stream>>>(
            view.blk_max_val, view.blk_max_idx, out_token, M);
        check_cuda(cudaGetLastError(), "mtp_head_reduce_argmax_kernel");
    }
};

} // namespace qwen4_mtp
