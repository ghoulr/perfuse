#pragma once

struct alignas(8) GpuSamplingParams {
    uint64_t seed;
    uint64_t step;
    float temperature;
    float top_p;
    uint32_t top_k;
    float presence_penalty;
    float frequency_penalty;
    float repetition_penalty;

    __host__ __device__ __forceinline__ bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f;
    }
};
static_assert(sizeof(GpuSamplingParams) == 40, "GpuSamplingParams must be 40 bytes");

struct StopTokenSet {
    static constexpr uint32_t MAX_EOS = 8u;
    uint32_t ids[MAX_EOS] = {};
    uint32_t count = 0u;

    __host__ __device__ __forceinline__ bool contains(uint32_t tok) const {
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == tok) return true;
        }
        return false;
    }
};

static constexpr uint32_t FAST_TOPK_MAX = 64u;
static constexpr uint32_t FAST_CAND_CAP = 128u;
static constexpr int SAMPLING_MULTISM_MAX_GROUPS = 32;
static constexpr int SAMPLING_MAX_SUBSET_BLOCKS = 2048;

struct alignas(8) TopKCand {
    uint32_t idx;
    uint16_t ord;
    uint16_t _pad;
};
static_assert(sizeof(TopKCand) == 8, "TopKCand must be 8 bytes");

struct alignas(8) BlockTopKHeader {
    float max_val;
    uint32_t max_idx;
    uint16_t k_thresh_ord;
    uint16_t count;
    uint32_t overflow;
};
static_assert(sizeof(BlockTopKHeader) == 16, "BlockTopKHeader must be 16 bytes");

struct SamplingWorkspaceView {
    BlockTopKHeader* headers = nullptr; // [max_rows, max_groups]
    TopKCand* cands = nullptr;          // [max_rows, max_groups, FAST_TOPK_MAX]
    int max_rows = 0;
    int max_groups = 0;
};

struct UniformPairF64 {
    double u0;
    double u1;
};

__device__ __forceinline__ UniformPairF64 philox_uniform_f64_pair_domain(
    uint64_t seed, uint64_t step, uint32_t domain_and_slot
) {
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = domain_and_slot;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    constexpr double inv2p53 = 1.0 / 9007199254740992.0;
    uint64_t u53_0 = (static_cast<uint64_t>(c0) << 21) | (c1 >> 11);
    uint64_t u53_1 = (static_cast<uint64_t>(c2) << 21) | (c3 >> 11);
    return {static_cast<double>(u53_0) * inv2p53, static_cast<double>(u53_1) * inv2p53};
}

__device__ __forceinline__ UniformPairF64 philox_uniform_f64_pair(uint64_t seed, uint64_t step) {
    return philox_uniform_f64_pair_domain(seed, step, 0x9E3779B9u);
}

__device__ __forceinline__ double philox_uniform_f64(uint64_t seed, uint64_t step) {
    return philox_uniform_f64_pair(seed, step).u0;
}

template<class T>
__device__ __forceinline__ uint16_t to_ordered(T x) {
    constexpr bool half = std::is_same_v<T, __half>;
    constexpr uint16_t inf = half ? 0x7c00u : 0x7f80u;
    uint16_t raw;
    if constexpr (half) raw = __half_as_ushort(x);
    else raw = __bfloat16_as_ushort(x);
    if ((raw & 0x7FFFu) > inf) {
        raw = 0x8000u | inf; // map NaN to -inf
    } else if (raw == 0x8000u) {
        raw = 0x0000u; // normalize -0.0 to +0.0
    }
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

template<class T>
__device__ __forceinline__ float ordered_to_float(uint16_t ord) {
    uint16_t raw = (ord & 0x8000u) ? static_cast<uint16_t>(ord & 0x7FFFu) : static_cast<uint16_t>(~ord);
    if constexpr (std::is_same_v<T, __half>) return __half2float(__ushort_as_half(raw));
    else return __bfloat162float(__ushort_as_bfloat16(raw));
}

__device__ __forceinline__ bool is_greedy_temperature(float temperature) {
    return !(temperature > 0.0f);
}

__device__ __forceinline__ float eval_logit_weight_f32(
    float v, float max_f, float inv_temp, bool tiny_pos_t
) {
    if (tiny_pos_t) return (v == max_f) ? 1.0f : 0.0f;
    float w = __expf((v - max_f) * inv_temp);
    return isfinite(w) ? w : 0.0f;
}

template<class T>
__device__ __forceinline__ uint16_t compute_min_nz_ord(float max_f, float temperature, bool tiny_pos_t) {
    if (tiny_pos_t) return to_ordered(T(max_f));
    constexpr float MIN_FINITE = std::is_same_v<T, __half> ? -65504.0f : -3.3895313892515355e38f;
    double cutoff_d = static_cast<double>(max_f) - 30.0 * static_cast<double>(temperature);
    float cutoff_f = (cutoff_d > static_cast<double>(MIN_FINITE))
        ? static_cast<float>(cutoff_d)
        : MIN_FINITE;
    return to_ordered(T(cutoff_f));
}

template<class T>
__device__ __forceinline__ bool is_pack8_aligned(const T* ptr, int count) {
    return ((reinterpret_cast<uintptr_t>(ptr) & (alignof(Pack8<T>) - 1u)) == 0u) && ((count & 7) == 0);
}

// Deterministic 40-bit unsigned fixed-point quantization of exp((x - max) / T) in [0, 1].
__device__ __forceinline__ uint64_t quantize_weight_u40(float w) {
    if (!(w > 0.0f)) return 0ULL;
    if (w >= 1.0f) return (1ULL << 40);
    return static_cast<uint64_t>(__float2ull_rn(w * 1099511627776.0f));
}

// ============================================================================
// GPU-Resident Sampling Penalty State Kernels
// ============================================================================

template<class T>
__device__ __forceinline__ T apply_penalty_to_logit(
    T raw_val,
    bool pseen,
    uint32_t total_cnt,
    float pres_p,
    float freq_p,
    float rep_p
) {
    float raw_f = float(raw_val);
    if (!isfinite(raw_f)) return raw_val;
    double logit = static_cast<double>(raw_f);
    if (rep_p != 1.0f && (pseen || total_cnt > 0u)) {
        double rp = static_cast<double>(rep_p);
        logit = (logit > 0.0) ? (logit / rp) : (logit * rp);
    }
    if (total_cnt > 0u) {
        logit -= static_cast<double>(pres_p) + static_cast<double>(freq_p) * static_cast<double>(total_cnt);
    }
    constexpr double MAX_FINITE = std::is_same_v<T, __half> ? 65504.0 : 3.3895313892515355e38;
    if (logit > MAX_FINITE) logit = MAX_FINITE;
    if (logit < -MAX_FINITE) logit = -MAX_FINITE;
    return T(static_cast<float>(logit));
}

// Marks prompt tokens [q_start, q_end) in prompt_seen bitset for one sequence slot.
__global__ void penalty_mark_prompt_kernel(
    const uint32_t* __restrict__ tokens,
    uint32_t q_start,
    uint32_t q_end,
    uint32_t* __restrict__ prompt_seen,
    int vocab_size,
    const uint32_t* __restrict__ prev_tokens = nullptr,
    const uint8_t* __restrict__ skip_mask = nullptr
) {
    uint32_t i = q_start + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= q_end) return;
    if (skip_mask && skip_mask[i]) return;
    int32_t id = static_cast<int32_t>(tokens[i]);
    uint32_t tok = (id < 0 && prev_tokens) ? prev_tokens[~id] : static_cast<uint32_t>(id);
    if (tok < static_cast<uint32_t>(vocab_size)) {
        atomicOr(&prompt_seen[tok >> 5], 1u << (tok & 31u));
    }
}

// Adds seeded generated tokens into uint32 gen_counts (saturating, parallel).
__global__ void penalty_add_gen_tokens_kernel(
    const uint32_t* __restrict__ tokens,
    uint32_t count,
    uint32_t* __restrict__ gen_counts,
    int vocab_size
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    uint32_t tok = tokens[i];
    if (tok < static_cast<uint32_t>(vocab_size)) {
        uint32_t old = atomicCAS(&gen_counts[tok], 0u, 0u);
        while (old < UINT32_MAX) {
            uint32_t prev = atomicCAS(&gen_counts[tok], old, old + 1u);
            if (prev == old) break;
            old = prev;
        }
    }
}

// Increments saturating uint32 gen_counts for sampled tokens from an ordinary step.
__global__ void penalty_commit_samples_kernel(
    const uint32_t* __restrict__ out_tokens,
    const int32_t* __restrict__ sample_slots,
    uint32_t* __restrict__ gen_counts_pool,
    int num_samples,
    int vocab_size
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_samples) return;
    int slot = sample_slots[i];
    if (slot < 0) return;
    uint32_t tok = out_tokens[i];
    if (tok >= static_cast<uint32_t>(vocab_size)) return;
    uint32_t* cell = gen_counts_pool + static_cast<size_t>(slot) * vocab_size + tok;
    uint32_t cur = *cell;
    if (cur < UINT32_MAX) *cell = cur + 1u;
}

// Commits A confirmed tokens from a B == 1 speculative round (sequential to avoid intra-round races):
// - Increments gen_counts for all A newly generated tokens result_buf[1..A].
// - Marks the A tokens entering KV (anchor = verify_tokens[0] plus A-1 accepted drafts result_buf[1..A-1])
//   into prompt_seen so Exact-End checkpoints retain complete S_kv without including un-entered result_buf[A].
__global__ void penalty_commit_round_single_kernel(
    const uint32_t* __restrict__ result_buf,
    const uint32_t* __restrict__ verify_tokens,
    const int32_t* __restrict__ seq_slot_ptr,
    uint32_t* __restrict__ gen_counts_pool,
    uint32_t* __restrict__ prompt_seen_pool,
    int max_k,
    int vocab_size,
    int mask_words
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int slot = seq_slot_ptr[0];
    if (slot < 0) return;
    int A = min(static_cast<int>(result_buf[0]), max_k);
    uint32_t* counts = gen_counts_pool + static_cast<size_t>(slot) * vocab_size;
    uint32_t* pseen = prompt_seen_pool + static_cast<size_t>(slot) * mask_words;
    if (verify_tokens) {
        uint32_t anchor = verify_tokens[0];
        if (anchor < static_cast<uint32_t>(vocab_size)) {
            pseen[anchor >> 5] |= (1u << (anchor & 31u));
        }
    }
    for (int i = 0; i < A; ++i) {
        uint32_t tok = result_buf[1 + i];
        if (tok < static_cast<uint32_t>(vocab_size)) {
            uint32_t cur = counts[tok];
            if (cur < UINT32_MAX) counts[tok] = cur + 1u;
            if (i + 1 < A) {
                pseen[tok >> 5] |= (1u << (tok & 31u));
            }
        }
    }
}

// Commits A_s confirmed tokens per sequence from a B >= 1 speculative round:
// - Increments gen_counts for out_tokens[qs..qs+A-1].
// - Marks anchor (verify_tokens[qs]) and accepted drafts out_tokens[qs..qs+A-2] into prompt_seen.
__global__ void penalty_commit_round_batch_kernel(
    const uint32_t* __restrict__ out_tokens,
    const uint32_t* __restrict__ out_counts,
    const uint32_t* __restrict__ verify_tokens,
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    uint32_t* __restrict__ gen_counts_pool,
    uint32_t* __restrict__ prompt_seen_pool,
    int vocab_size,
    int mask_words
) {
    int s = blockIdx.x;
    if (threadIdx.x != 0) return;
    int slot = seq_slots[s];
    if (slot < 0) return;
    uint32_t qs = query_starts[s];
    uint32_t A = out_counts[s];
    uint32_t* counts = gen_counts_pool + static_cast<size_t>(slot) * vocab_size;
    uint32_t* pseen = prompt_seen_pool + static_cast<size_t>(slot) * mask_words;
    if (verify_tokens) {
        uint32_t anchor = verify_tokens[qs];
        if (anchor < static_cast<uint32_t>(vocab_size)) {
            pseen[anchor >> 5] |= (1u << (anchor & 31u));
        }
    }
    for (uint32_t i = 0u; i < A; ++i) {
        uint32_t tok = out_tokens[qs + i];
        if (tok < static_cast<uint32_t>(vocab_size)) {
            uint32_t cur = counts[tok];
            if (cur < UINT32_MAX) counts[tok] = cur + 1u;
            if (i + 1u < A) {
                pseen[tok >> 5] |= (1u << (tok & 31u));
            }
        }
    }
}

// High-occupancy multi-SM in-place penalty kernel (zero-op when penalties are inactive).
// Supports full-vocab and compact subset-vocab rows, plus up to 32 inline draft tokens
// per row with zero race across parallel speculative verify rows.
// Grid: dim3((row_stride + 1023) / 1024, num_rows), Block: 256.
template<class T>
__global__ void apply_penalties_kernel(
    T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ params,
    const uint32_t* __restrict__ gen_counts_pool,
    const uint32_t* __restrict__ prompt_seen_pool,
    const int32_t* __restrict__ row_seq_slots,
    const uint32_t* __restrict__ inline_tokens,
    const uint32_t* __restrict__ row_inline_offsets,
    const uint32_t* __restrict__ row_inline_counts,
    const uint16_t* __restrict__ subset_block_ids_pool,
    int num_rows,
    int row_stride,
    int vocab_size,
    int mask_words,
    bool single_seq_slot,
    int single_inline_count,
    int inline_stride,
    int subset_active_blocks
) {
    const int r = blockIdx.y;
    if (r >= num_rows) return;
    const GpuSamplingParams sp = params[r];
    if (!sp.has_penalties()) return;

    const int slot = single_seq_slot ? row_seq_slots[0] : row_seq_slots[r];
    if (slot < 0) return;

    uint32_t inline_cnt = 0u;
    uint32_t inline_off = 0u;
    if (inline_tokens) {
        if (row_inline_counts) {
            inline_cnt = row_inline_counts[r];
            inline_off = row_inline_offsets ? row_inline_offsets[r] : 0u;
        } else {
            inline_cnt = static_cast<uint32_t>(single_inline_count >= 0 ? single_inline_count : r);
            inline_off = row_inline_offsets ? row_inline_offsets[r] : 0u;
        }
        if (inline_cnt > 32u) inline_cnt = 32u;
    }

    __shared__ uint32_t s_inline[32];
    __shared__ uint32_t s_bloom[8];
    if (inline_cnt > 0u) {
        if (threadIdx.x < 8u) s_bloom[threadIdx.x] = 0u;
        __syncthreads();
        if (threadIdx.x < inline_cnt) {
            uint32_t tok = inline_tokens[inline_off + threadIdx.x * static_cast<uint32_t>(inline_stride)];
            s_inline[threadIdx.x] = tok;
            atomicOr(&s_bloom[(tok >> 5) & 7u], 1u << (tok & 31u));
        }
        __syncthreads();
    }

    const uint32_t* gen_counts = gen_counts_pool + static_cast<size_t>(slot) * vocab_size;
    const uint32_t* prompt_seen = prompt_seen_pool + static_cast<size_t>(slot) * mask_words;
    const uint16_t* block_ids = (subset_block_ids_pool && subset_active_blocks > 0)
        ? (subset_block_ids_pool + static_cast<size_t>(slot) * subset_active_blocks)
        : nullptr;
    T* row = logits + static_cast<size_t>(r) * row_stride;

    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = base + k;
        if (idx >= row_stride) break;
        const uint32_t tok = block_ids
            ? ((static_cast<uint32_t>(block_ids[idx >> 7]) << 7) | static_cast<uint32_t>(idx & 127))
            : static_cast<uint32_t>(idx);
        if (tok >= static_cast<uint32_t>(vocab_size)) continue;

        uint32_t cnt = gen_counts[tok];
        const bool pseen = ((prompt_seen[tok >> 5] >> (tok & 31u)) & 1u) != 0u;
        if (inline_cnt > 0u && ((s_bloom[(tok >> 5) & 7u] >> (tok & 31u)) & 1u) != 0u) {
            for (uint32_t j = 0u; j < inline_cnt; ++j) {
                if (s_inline[j] == tok && cnt < UINT32_MAX) ++cnt;
            }
        }
        if (cnt == 0u && !pseen) continue;
        row[idx] = apply_penalty_to_logit<T>(
            row[idx], pseen, cnt, sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty);
    }
}

// ============================================================================
// Warp-Aggregated Histogram, Coalesced Reduction & Exact Candidate Helpers
// ============================================================================

__device__ __forceinline__ void warp_hist_add(uint32_t* s_hist, uint32_t bin, bool active) {
    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
    uint32_t same = __match_any_sync(active_mask, bin);
    int leader = __ffs(same) - 1;
    if ((static_cast<int>(threadIdx.x) & 31) == leader) {
        atomicAdd(&s_hist[bin], static_cast<uint32_t>(__popc(same)));
    }
}

__device__ __forceinline__ void warp_qsum_add(
    unsigned long long* s_qsum, uint32_t bin, uint64_t q, bool active
) {
    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, active);
    if (!active) return;
    uint32_t same = __match_any_sync(active_mask, bin);
    int lane = static_cast<int>(threadIdx.x) & 31;
    int leader = __ffs(same) - 1;
    uint64_t sum = q;
    uint32_t rem = same & ~(1u << leader);
    while (rem) {
        int src = __ffs(rem) - 1;
        uint32_t lo = __shfl_sync(same, static_cast<uint32_t>(q), src);
        uint32_t hi = __shfl_sync(same, static_cast<uint32_t>(q >> 32), src);
        if (lane == leader) sum += (static_cast<uint64_t>(hi) << 32) | lo;
        rem &= (rem - 1u);
    }
    if (lane == leader) {
        atomicAdd(&s_qsum[bin], static_cast<unsigned long long>(sum));
    }
}

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint64_t cand_sort_key(const TopKCand& c) {
    return (static_cast<uint64_t>(c.ord) << 32) | (0xFFFFFFFFu - c.idx);
}

// Parallel 128-element descending Bitonic sort by (ord desc, idx asc).
__device__ __forceinline__ void bitonic_sort_cands_128(TopKCand* s_cands) {
    for (int k = 2; k <= 128; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (threadIdx.x < 128) {
                int i = static_cast<int>(threadIdx.x);
                int ixj = i ^ j;
                if (ixj > i) {
                    uint64_t ki = cand_sort_key(s_cands[i]);
                    uint64_t kj = cand_sort_key(s_cands[ixj]);
                    bool asc = ((i & k) == 0);
                    if (asc ? (ki < kj) : (ki > kj)) {
                        TopKCand tmp = s_cands[i];
                        s_cands[i] = s_cands[ixj];
                        s_cands[ixj] = tmp;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Builds exact normalized candidate probabilities using identical weight & U40 Top-P semantics
// as `prepare_filtered_dist` so fast and general paths are bit-for-bit identical across all G.
template<class T>
__device__ __forceinline__ int finalize_candidate_dist(
    TopKCand* s_cands,
    double* s_probs,
    int count,
    const GpuSamplingParams& sp,
    uint32_t* s_meta
) {
    if (threadIdx.x >= static_cast<unsigned>(count) && threadIdx.x < 128u) {
        s_cands[threadIdx.x] = {UINT32_MAX, 0u, 0u};
    }
    __syncthreads();
    bitonic_sort_cands_128(s_cands);

    const float max_f = ordered_to_float<T>(s_cands[0].ord);
    if (!isfinite(max_f)) {
        return 0;
    }
    const float inv_temp = 1.0f / sp.temperature;
    const bool tiny_pos_t = !isfinite(inv_temp);
    const uint16_t min_nz_ord = compute_min_nz_ord<T>(max_f, sp.temperature, tiny_pos_t);
    if (threadIdx.x < static_cast<unsigned>(count)) {
        uint16_t ord = s_cands[threadIdx.x].ord;
        float wf = (ord >= min_nz_ord)
            ? eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_temp, tiny_pos_t)
            : 0.0f;
        s_probs[threadIdx.x] = static_cast<double>(wf);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int kept = count;
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            uint64_t total_q = 0ULL;
            for (int i = 0; i < count; ++i) {
                total_q += quantize_weight_u40(static_cast<float>(s_probs[i]));
            }
            if (total_q > 0ULL) {
                double cutoff_d = static_cast<double>(sp.top_p) * static_cast<double>(total_q);
                uint64_t cutoff_q = static_cast<uint64_t>(ceil(cutoff_d));
                if (cutoff_q == 0ULL) cutoff_q = 1ULL;
                if (cutoff_q > total_q) cutoff_q = total_q;
                uint64_t cum_q = 0ULL;
                int last_nz = 0;
                bool found = false;
                for (int i = 0; i < count; ++i) {
                    uint64_t q = quantize_weight_u40(static_cast<float>(s_probs[i]));
                    if (q == 0ULL) continue;
                    last_nz = i + 1;
                    cum_q += q;
                    if (cum_q >= cutoff_q) {
                        kept = i + 1;
                        found = true;
                        break;
                    }
                }
                if (!found && last_nz > 0) kept = last_nz;
            }
        }
        double total = 0.0;
        for (int i = 0; i < kept; ++i) total += s_probs[i];
        if (total > 0.0 && isfinite(total)) {
            double inv = 1.0 / total;
            for (int i = 0; i < kept; ++i) s_probs[i] *= inv;
            s_meta[7] = static_cast<uint32_t>(kept);
        } else {
            s_meta[7] = 0u;
        }
    }
    __syncthreads();
    int kept_ret = static_cast<int>(s_meta[7]);
    __syncthreads();
    return kept_ret;
}

__device__ __forceinline__ uint32_t sample_from_candidates_t0(
    const TopKCand* s_cands,
    const double* s_probs,
    int count,
    double u,
    uint32_t exclude_idx = UINT32_MAX
) {
    double total = 0.0;
    for (int i = 0; i < count; ++i) {
        if (s_cands[i].idx != exclude_idx) total += s_probs[i];
    }
    if (!(total > 0.0)) return s_cands[0].idx;
    double target = u * total;
    double acc = 0.0;
    uint32_t picked = s_cands[0].idx;
    for (int i = 0; i < count; ++i) {
        if (s_cands[i].idx == exclude_idx) continue;
        double p = s_probs[i];
        if (p > 0.0) {
            picked = s_cands[i].idx;
            acc += p;
            if (acc > target) break;
        }
    }
    return picked;
}

// ============================================================================
// General Filtered Distribution State (Coalesced Warp-per-Chunk + O(1) Lookup)
// ============================================================================

struct FilteredDistState {
    double max_logit;
    double total_mass;
    uint32_t fallback_id;
    uint32_t p_thresh_ord;
    uint32_t keep_eq;
    uint32_t eq_cutoff_idx;
    bool finite;
};

__device__ __forceinline__ bool dist_keeps(uint16_t ord, uint32_t idx, const FilteredDistState& d) {
    return (ord > d.p_thresh_ord) || (ord == d.p_thresh_ord && idx <= d.eq_cutoff_idx);
}

template<class T>
__device__ __forceinline__ void row_argmax_256(
    const T* __restrict__ row,
    int vocab_size,
    float* s_vals,
    uint32_t* s_idxs
) {
    float best_val = -INFINITY;
    uint32_t best_idx = 0;

    if (is_pack8_aligned(row, vocab_size)) {
        int vecs = vocab_size >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Pack8<T> pack = rv[i];
            uint32_t base = static_cast<uint32_t>(i << 3);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = unpack2(pack.v[k]);
                uint32_t idx0 = base + static_cast<uint32_t>(2 * k);
                if (f.x > best_val) { best_val = f.x; best_idx = idx0; }
                if (f.y > best_val) { best_val = f.y; best_idx = idx0 + 1u; }
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = float(row[i]);
            if (v > best_val) { best_val = v; best_idx = static_cast<uint32_t>(i); }
        }
    }

    s_vals[threadIdx.x] = best_val;
    s_idxs[threadIdx.x] = best_idx;
    __syncthreads();

    for (unsigned stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_vals[threadIdx.x + stride];
            uint32_t oi = s_idxs[threadIdx.x + stride];
            if (ov > s_vals[threadIdx.x] || (ov == s_vals[threadIdx.x] && oi < s_idxs[threadIdx.x])) {
                s_vals[threadIdx.x] = ov;
                s_idxs[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
}

// Attempts exact fast Top-K candidate extraction (1 <= top_k <= FAST_TOPK_MAX) in a single block.
// Returns candidate count (1..FAST_CAND_CAP) on success, or 0 to signal fallback to general path
// (e.g. > FAST_CAND_CAP ties at K-th threshold or top_k outside [1, FAST_TOPK_MAX]).
template<class T>
__device__ __forceinline__ int extract_block_topk_cands(
    const T* __restrict__ row,
    int row_len,
    uint32_t top_k,
    uint32_t* s_hist,
    uint32_t* s_meta,
    TopKCand* s_cands
) {
    if (top_k == 0u || top_k > FAST_TOPK_MAX || top_k >= static_cast<uint32_t>(row_len)) {
        return 0;
    }

    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    if (is_pack8_aligned(row, row_len)) {
        const int vecs = row_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
        const int limit = ((vecs + 31) & ~31);
        for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
            const bool valid = vi < vecs;
            Pack8<T> pack{};
            if (valid) pack = rv[vi];
            const T* elems = reinterpret_cast<const T*>(&pack);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(elems[k]) >> 8) : 0u;
                warp_hist_add(s_hist, bin, valid);
            }
        }
    } else {
        const int limit = ((row_len + 31) & ~31);
        for (int i = threadIdx.x; i < limit; i += blockDim.x) {
            const bool valid = i < row_len;
            uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(row[i]) >> 8) : 0u;
            warp_hist_add(s_hist, bin, valid);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t thi = 0u;
        uint32_t need = top_k;
        for (int hi = 255; hi >= 0; --hi) {
            if (cum + s_hist[hi] >= top_k) {
                thi = static_cast<uint32_t>(hi);
                need = top_k - cum;
                break;
            }
            cum += s_hist[hi];
        }
        s_meta[0] = thi;
        s_meta[1] = need;
        s_meta[2] = cum;
    }
    __syncthreads();

    const uint32_t target_hi = s_meta[0];
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    if (is_pack8_aligned(row, row_len)) {
        const int vecs = row_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
        const int limit = ((vecs + 31) & ~31);
        for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
            const bool valid = vi < vecs;
            Pack8<T> pack{};
            if (valid) pack = rv[vi];
            const T* elems = reinterpret_cast<const T*>(&pack);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t ord = valid ? to_ordered(elems[k]) : 0u;
                bool hit = valid && ((ord >> 8) == target_hi);
                warp_hist_add(s_hist, ord & 0xFFu, hit);
            }
        }
    } else {
        const int limit = ((row_len + 31) & ~31);
        for (int i = threadIdx.x; i < limit; i += blockDim.x) {
            const bool valid = i < row_len;
            uint16_t ord = valid ? to_ordered(row[i]) : 0u;
            bool hit = valid && ((ord >> 8) == target_hi);
            warp_hist_add(s_hist, ord & 0xFFu, hit);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t need = s_meta[1];
        uint32_t tlo = 0u;
        for (int lo = 255; lo >= 0; --lo) {
            if (cum + s_hist[lo] >= need) {
                tlo = static_cast<uint32_t>(lo);
                break;
            }
            cum += s_hist[lo];
        }
        uint32_t total_ge = s_meta[2] + cum + s_hist[tlo];
        s_meta[3] = (target_hi << 8) | tlo;
        s_meta[4] = total_ge;
        s_meta[5] = 0u; // write cursor
    }
    __syncthreads();

    const uint32_t k_thresh = s_meta[3];
    const uint32_t total_ge = s_meta[4];
    if (total_ge == 0u || total_ge > FAST_CAND_CAP) {
        __syncthreads();
        return 0;
    }

    if (is_pack8_aligned(row, row_len)) {
        const int vecs = row_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
        for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
            Pack8<T> pack = rv[vi];
            const T* elems = reinterpret_cast<const T*>(&pack);
            const uint32_t base = static_cast<uint32_t>(vi << 3);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t ord = to_ordered(elems[k]);
                if (ord >= k_thresh) {
                    uint32_t pos = atomicAdd(&s_meta[5], 1u);
                    if (pos < FAST_CAND_CAP) {
                        s_cands[pos] = {base + static_cast<uint32_t>(k), ord, 0u};
                    }
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < row_len; i += blockDim.x) {
            uint16_t ord = to_ordered(row[i]);
            if (ord >= k_thresh) {
                uint32_t pos = atomicAdd(&s_meta[5], 1u);
                if (pos < FAST_CAND_CAP) {
                    s_cands[pos] = {static_cast<uint32_t>(i), ord, 0u};
                }
            }
        }
    }
    __syncthreads();
    int out_cnt = static_cast<int>(min(s_meta[5], FAST_CAND_CAP));
    __syncthreads();
    return out_cnt;
}

// Coalesced warp-per-chunk general filtered distribution (handles any top_k / top_p / arbitrary ties).
template<class T>
__device__ __forceinline__ FilteredDistState prepare_filtered_dist(
    const T* __restrict__ row,
    const GpuSamplingParams& sp,
    int vocab_size,
    float* s_vals,
    uint32_t* s_idxs,
    uint32_t* s_hist,
    double* s_dsum,
    uint32_t* s_meta,
    double* s_dmeta,
    bool argmax_ready
) {
    if (!argmax_ready) {
        row_argmax_256<T>(row, vocab_size, s_vals, s_idxs);
    }

    if (threadIdx.x == 0) {
        s_dmeta[0] = static_cast<double>(s_vals[0]);
        s_meta[0] = 0u; // k_thresh_ord
    }
    __syncthreads();

    FilteredDistState st{};
    st.max_logit = s_dmeta[0];
    st.fallback_id = s_idxs[0];
    st.finite = isfinite(st.max_logit);
    if (!st.finite) {
        return st;
    }

    const float max_f = static_cast<float>(st.max_logit);
    const float inv_temp = 1.0f / sp.temperature;
    const bool tiny_pos_t = !isfinite(inv_temp);
    const uint16_t min_nz_ord = compute_min_nz_ord<T>(max_f, sp.temperature, tiny_pos_t);

    // 2. Exact Top-K threshold via 2-pass warp-aggregated 256-bin 16-bit radix histogram.
    if (sp.top_k > 0u && sp.top_k < static_cast<uint32_t>(vocab_size)) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        if (is_pack8_aligned(row, vocab_size)) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            const int limit = (vecs + 31) & ~31;
            for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
                const bool valid = vi < vecs;
                Pack8<T> pack{};
                if (valid) pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(elems[k]) >> 8) : 0u;
                    warp_hist_add(s_hist, bin, valid);
                }
            }
        } else {
            const int limit = (vocab_size + 31) & ~31;
            for (int i = threadIdx.x; i < limit; i += blockDim.x) {
                const bool valid = i < vocab_size;
                uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(row[i]) >> 8) : 0u;
                warp_hist_add(s_hist, bin, valid);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t cum = 0u;
            uint32_t thi = 0u;
            uint32_t need = sp.top_k;
            for (int hi = 255; hi >= 0; --hi) {
                if (cum + s_hist[hi] >= sp.top_k) {
                    thi = static_cast<uint32_t>(hi);
                    need = sp.top_k - cum;
                    break;
                }
                cum += s_hist[hi];
            }
            s_meta[1] = thi;
            s_meta[2] = need;
        }
        __syncthreads();
        uint32_t target_hi = s_meta[1];
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        if (is_pack8_aligned(row, vocab_size)) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            const int limit = (vecs + 31) & ~31;
            for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
                const bool valid = vi < vecs;
                Pack8<T> pack{};
                if (valid) pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ord = valid ? to_ordered(elems[k]) : 0u;
                    bool hit = valid && ((ord >> 8) == target_hi);
                    warp_hist_add(s_hist, ord & 0xFFu, hit);
                }
            }
        } else {
            const int limit = (vocab_size + 31) & ~31;
            for (int i = threadIdx.x; i < limit; i += blockDim.x) {
                const bool valid = i < vocab_size;
                uint16_t ord = valid ? to_ordered(row[i]) : 0u;
                bool hit = valid && ((ord >> 8) == target_hi);
                warp_hist_add(s_hist, ord & 0xFFu, hit);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t cum = 0u;
            uint32_t need = s_meta[2];
            uint32_t tlo = 0u;
            for (int lo = 255; lo >= 0; --lo) {
                if (cum + s_hist[lo] >= need) {
                    tlo = static_cast<uint32_t>(lo);
                    break;
                }
                cum += s_hist[lo];
            }
            s_meta[0] = (target_hi << 8) | tlo;
        }
        __syncthreads();
    }
    const uint32_t k_thresh_ord = s_meta[0];
    const uint32_t eff_k_thresh = max(k_thresh_ord, static_cast<uint32_t>(min_nz_ord));

    // 3. Exact deterministic Top-P cutoff using warp-aggregated 64-bit fixed-point bins.
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        unsigned long long* s_qsum = reinterpret_cast<unsigned long long*>(s_dsum);
        s_qsum[threadIdx.x] = 0ULL;
        __syncthreads();
        if (is_pack8_aligned(row, vocab_size)) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            const int limit = (vecs + 31) & ~31;
            for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
                const bool valid = vi < vecs;
                Pack8<T> pack{};
                if (valid) pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ord = valid ? to_ordered(elems[k]) : 0u;
                    bool keep = valid && (ord >= eff_k_thresh);
                    uint64_t q = 0ULL;
                    if (keep) {
                        float w = eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_temp, tiny_pos_t);
                        q = quantize_weight_u40(w);
                    }
                    warp_qsum_add(s_qsum, ord >> 8, q, q > 0ULL);
                }
            }
        } else {
            const int limit = (vocab_size + 31) & ~31;
            for (int i = threadIdx.x; i < limit; i += blockDim.x) {
                const bool valid = i < vocab_size;
                uint16_t ord = valid ? to_ordered(row[i]) : 0u;
                bool keep = valid && (ord >= eff_k_thresh);
                uint64_t q = 0ULL;
                if (keep) {
                    float w = eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_temp, tiny_pos_t);
                    q = quantize_weight_u40(w);
                }
                warp_qsum_add(s_qsum, ord >> 8, q, q > 0ULL);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t total_q = 0ULL;
            for (int hi = 0; hi < 256; ++hi) total_q += static_cast<uint64_t>(s_qsum[hi]);
            uint64_t cutoff_q = 1ULL;
            if (total_q > 0ULL) {
                double cutoff_d = static_cast<double>(sp.top_p) * static_cast<double>(total_q);
                cutoff_q = static_cast<uint64_t>(ceil(cutoff_d));
                if (cutoff_q == 0ULL) cutoff_q = 1ULL;
                if (cutoff_q > total_q) cutoff_q = total_q;
            }
            uint64_t cum_q = 0ULL;
            uint32_t phi = 0u;
            uint32_t last_nz_hi = 0u;
            uint64_t cum_before_last_nz = 0ULL;
            bool found_hi = false;
            for (int hi = 255; hi >= 0; --hi) {
                uint64_t bin_q = static_cast<uint64_t>(s_qsum[hi]);
                if (bin_q == 0ULL) continue;
                last_nz_hi = static_cast<uint32_t>(hi);
                cum_before_last_nz = cum_q;
                if (cum_q + bin_q >= cutoff_q) {
                    phi = static_cast<uint32_t>(hi);
                    found_hi = true;
                    break;
                }
                cum_q += bin_q;
            }
            if (!found_hi) {
                phi = last_nz_hi;
                cum_q = cum_before_last_nz;
            }
            uint64_t* s_qmeta = reinterpret_cast<uint64_t*>(s_dmeta);
            s_meta[1] = phi;
            s_qmeta[1] = cum_q;
            s_qmeta[2] = cutoff_q;
        }
        __syncthreads();
        uint32_t p_hi = s_meta[1];
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        if (is_pack8_aligned(row, vocab_size)) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            const int limit = (vecs + 31) & ~31;
            for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
                const bool valid = vi < vecs;
                Pack8<T> pack{};
                if (valid) pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ord = valid ? to_ordered(elems[k]) : 0u;
                    bool hit = valid && (ord >= eff_k_thresh) && ((ord >> 8) == p_hi);
                    warp_hist_add(s_hist, ord & 0xFFu, hit);
                }
            }
        } else {
            const int limit = (vocab_size + 31) & ~31;
            for (int i = threadIdx.x; i < limit; i += blockDim.x) {
                const bool valid = i < vocab_size;
                uint16_t ord = valid ? to_ordered(row[i]) : 0u;
                bool hit = valid && (ord >= eff_k_thresh) && ((ord >> 8) == p_hi);
                warp_hist_add(s_hist, ord & 0xFFu, hit);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint64_t* s_qmeta = reinterpret_cast<const uint64_t*>(s_dmeta);
            uint64_t cum_q = s_qmeta[1];
            const uint64_t cutoff_q = s_qmeta[2];
            uint32_t p_thresh = eff_k_thresh;
            uint32_t keep_eq = 0xFFFFFFFFu;
            uint32_t last_nz_ord = eff_k_thresh;
            uint32_t last_nz_cnt = 0u;
            bool found = false;
            for (int lo = 255; lo >= 0; --lo) {
                uint32_t cnt = s_hist[lo];
                if (cnt == 0u) continue;
                uint16_t ord = static_cast<uint16_t>((p_hi << 8) | lo);
                float wf = eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_temp, tiny_pos_t);
                uint64_t q = quantize_weight_u40(wf);
                last_nz_ord = ord;
                last_nz_cnt = cnt;
                if (q > 0ULL) {
                    uint64_t bin_q = static_cast<uint64_t>(cnt) * q;
                    if (cum_q + bin_q >= cutoff_q) {
                        uint64_t need_q = (cutoff_q > cum_q) ? (cutoff_q - cum_q) : 1ULL;
                        uint64_t keep = (need_q + q - 1ULL) / q;
                        p_thresh = ord;
                        keep_eq = min(cnt, max(1u, static_cast<uint32_t>(keep)));
                        found = true;
                        break;
                    }
                    cum_q += bin_q;
                }
            }
            if (!found && last_nz_cnt > 0u) {
                p_thresh = last_nz_ord;
                keep_eq = last_nz_cnt;
            }
            s_meta[3] = p_thresh;
            s_meta[4] = keep_eq;
        }
    } else if (threadIdx.x == 0) {
        s_meta[3] = k_thresh_ord;
        s_meta[4] = 0xFFFFFFFFu;
    }
    __syncthreads();

    st.p_thresh_ord = s_meta[3];
    st.keep_eq = s_meta[4];

    // 4. Coalesced warp-per-chunk eq_cutoff_idx and chunk probability masses in s_dsum[0..255].
    const int chunk = (vocab_size + 255) / 256;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;

    if (st.keep_eq == 0xFFFFFFFFu) {
        st.eq_cutoff_idx = UINT32_MAX;
    } else {
        for (int c = warp_id; c < 256; c += 8) {
            int c_start = c * chunk;
            int c_end = min(c_start + chunk, vocab_size);
            uint32_t cnt = 0u;
            for (int i = c_start + lane; i < c_end; i += 32) {
                if (to_ordered(row[i]) == st.p_thresh_ord) ++cnt;
            }
            cnt = warp_reduce_sum_u32(cnt);
            if (lane == 0) s_hist[c] = cnt;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0u;
            uint32_t cutoff_idx = UINT32_MAX;
            for (int c = 0; c < 256; ++c) {
                if (acc + s_hist[c] >= st.keep_eq) {
                    uint32_t need = st.keep_eq - acc;
                    int c_start = c * chunk;
                    int c_end = min(c_start + chunk, vocab_size);
                    uint32_t seen = 0u;
                    for (int i = c_start; i < c_end; ++i) {
                        if (to_ordered(row[i]) == st.p_thresh_ord) {
                            ++seen;
                            if (seen == need) {
                                cutoff_idx = static_cast<uint32_t>(i);
                                break;
                            }
                        }
                    }
                    break;
                }
                acc += s_hist[c];
            }
            s_meta[6] = cutoff_idx;
        }
        __syncthreads();
        st.eq_cutoff_idx = s_meta[6];
    }

    for (int c = warp_id; c < 256; c += 8) {
        int c_start = c * chunk;
        int c_end = min(c_start + chunk, vocab_size);
        double cmass = 0.0;
        for (int i = c_start + lane; i < c_end; i += 32) {
            uint16_t ord = to_ordered(row[i]);
            if (ord >= min_nz_ord && dist_keeps(ord, static_cast<uint32_t>(i), st)) {
                cmass += static_cast<double>(eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_temp, tiny_pos_t));
            }
        }
        cmass = warp_reduce_sum_f64(cmass);
        if (lane == 0) s_dsum[c] = cmass;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int t = 0; t < 256; ++t) total += s_dsum[t];
        s_dmeta[3] = total;
    }
    __syncthreads();
    st.total_mass = s_dmeta[3];
    __syncthreads();
    return st;
}

// O(1) evaluation of exact unnormalized weight of `token_idx` under `dist`.
template<class T>
__device__ __forceinline__ double eval_filtered_token_weight_o1(
    const T* __restrict__ row,
    uint32_t token_idx,
    int row_len,
    const FilteredDistState& dist,
    double temp
) {
    if (token_idx >= static_cast<uint32_t>(row_len)) return 0.0;
    uint16_t ord = to_ordered(row[token_idx]);
    if (!dist_keeps(ord, token_idx, dist)) return 0.0;
    const float max_f = static_cast<float>(dist.max_logit);
    const float inv_t = 1.0f / static_cast<float>(temp);
    const bool tiny_pos_t = !isfinite(inv_t);
    const uint16_t min_nz_ord = compute_min_nz_ord<T>(max_f, static_cast<float>(temp), tiny_pos_t);
    if (ord < min_nz_ord) return 0.0;
    return static_cast<double>(eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_t, tiny_pos_t));
}

// Selects winning chunk from s_dsum[0..255] for uniform u in [0, 1).
__device__ __forceinline__ void select_chunk_from_dsum(
    double u, double total, const double* s_dsum, uint32_t* s_meta, double* s_dmeta
) {
    if (threadIdx.x == 0) {
        double target = u * total;
        double acc = 0.0;
        uint32_t win = 256u;
        double rem = 0.0;
        uint32_t last_nz = 0u;
        for (int t = 0; t < 256; ++t) {
            if (s_dsum[t] > 0.0) last_nz = static_cast<uint32_t>(t);
            if (acc + s_dsum[t] > target) {
                win = static_cast<uint32_t>(t);
                rem = target - acc;
                break;
            }
            acc += s_dsum[t];
        }
        if (win == 256u) {
            win = last_nz;
            rem = s_dsum[last_nz];
        }
        s_meta[5] = win;
        s_dmeta[2] = rem;
    }
    __syncthreads();
}

// Samples a token index from `dist` using chunk masses already loaded into `s_dsum[0..255]`.
template<class T>
__device__ __forceinline__ uint32_t sample_from_dist_dsum_t0(
    const T* __restrict__ row,
    int row_len,
    const FilteredDistState& dist,
    double temp,
    double u,
    double total,
    uint32_t exclude_id,
    const double* s_dsum,
    uint32_t* s_meta,
    double* s_dmeta
) {
    select_chunk_from_dsum(u, total, s_dsum, s_meta, s_dmeta);
    uint32_t picked = dist.fallback_id;
    if (threadIdx.x == 0) {
        const int chunk = (row_len + 255) / 256;
        const int c_start = static_cast<int>(s_meta[5]) * chunk;
        const int c_end = min(c_start + chunk, row_len);
        const double rem = s_dmeta[2];
        double acc = 0.0;
        const float max_f = static_cast<float>(dist.max_logit);
        const float inv_t = 1.0f / static_cast<float>(temp);
        const bool tiny_pos_t = !isfinite(inv_t);
        const uint16_t min_nz_ord = compute_min_nz_ord<T>(max_f, static_cast<float>(temp), tiny_pos_t);
        for (int i = c_start; i < c_end; ++i) {
            uint16_t ord = to_ordered(row[i]);
            if (static_cast<uint32_t>(i) != exclude_id && ord >= min_nz_ord &&
                dist_keeps(ord, static_cast<uint32_t>(i), dist)) {
                double w = static_cast<double>(eval_logit_weight_f32(ordered_to_float<T>(ord), max_f, inv_t, tiny_pos_t));
                if (w > 0.0) {
                    picked = static_cast<uint32_t>(i);
                    acc += w;
                    if (acc > rem) break;
                }
            }
        }
    }
    return picked;
}

__device__ __forceinline__ uint32_t map_subset_token(
    uint32_t idx,
    const uint16_t* subset_block_ids_pool,
    const int32_t* subset_seq_slots,
    int subset_active_blocks,
    int slot_idx = 0
) {
    if (!subset_block_ids_pool || subset_active_blocks <= 0) return idx;
    const int slot = subset_seq_slots ? subset_seq_slots[slot_idx] : 0;
    const uint16_t* bids = subset_block_ids_pool + static_cast<size_t>(slot) * subset_active_blocks;
    return (static_cast<uint32_t>(bids[idx >> 7]) << 7) | (idx & 127u);
}

// ============================================================================
// Multi-SM Stage 1 Top-K Extraction Kernel (Grid: (G, num_rows), Block: 256)
// When SKIP_GREEDY is true (used for draft q rows in speculative verification),
// rows with temperature <= 0 (greedy or ragged-batch hole slots) return early
// without reading potentially uninitialized draft logits.
// ============================================================================

template<class T, bool SKIP_GREEDY = false>
__global__ void topk_multism_stage1_kernel(
    const T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ params,
    BlockTopKHeader* __restrict__ headers, // [num_rows, G]
    TopKCand* __restrict__ cands,          // [num_rows, G, FAST_TOPK_MAX]
    int num_rows,
    int row_len,
    int G,
    int rows_per_seq = 1
) {
    const int g = blockIdx.x;
    const int r = blockIdx.y;
    if (r >= num_rows || g >= G) return;

    BlockTopKHeader* out_hdr = headers + static_cast<size_t>(r) * G + g;
    const GpuSamplingParams sp = params[rows_per_seq > 1 ? (r / rows_per_seq) : r];
    if constexpr (SKIP_GREEDY) {
        if (is_greedy_temperature(sp.temperature)) {
            if (threadIdx.x == 0) *out_hdr = {-INFINITY, UINT32_MAX, 0u, 0u, 0u};
            return;
        }
    }

    const int slice = (((row_len + G - 1) / G) + 7) & ~7;
    const int s_start = g * slice;
    const int s_end = min(s_start + slice, row_len);
    const int s_len = max(0, s_end - s_start);

    if (s_len == 0) {
        if (threadIdx.x == 0) *out_hdr = {-INFINITY, UINT32_MAX, 0u, 0u, 0u};
        return;
    }

    const T* row = logits + static_cast<size_t>(r) * row_len;
    const bool want_topk = !is_greedy_temperature(sp.temperature) &&
                           sp.top_k > 0u && sp.top_k <= FAST_TOPK_MAX &&
                           sp.top_k < static_cast<uint32_t>(row_len);

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[8];

    if (want_topk) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
    }

    float best_val = -INFINITY;
    uint32_t best_idx = static_cast<uint32_t>(s_start);

    if (is_pack8_aligned(row + s_start, s_len)) {
        const int vecs = s_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row + s_start);
        const int limit = (vecs + 31) & ~31;
        for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
            const bool valid = vi < vecs;
            Pack8<T> pack{};
            if (valid) {
                pack = rv[vi];
                const uint32_t base = static_cast<uint32_t>(s_start + (vi << 3));
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = unpack2(pack.v[k]);
                    uint32_t idx0 = base + static_cast<uint32_t>(2 * k);
                    if (f.x > best_val) { best_val = f.x; best_idx = idx0; }
                    if (f.y > best_val) { best_val = f.y; best_idx = idx0 + 1u; }
                }
            }
            if (want_topk) {
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(elems[k]) >> 8) : 0u;
                    warp_hist_add(s_hist, bin, valid);
                }
            }
        }
    } else {
        const int limit = (s_len + 31) & ~31;
        for (int off = threadIdx.x; off < limit; off += blockDim.x) {
            const bool valid = off < s_len;
            T v_raw{};
            if (valid) {
                v_raw = row[s_start + off];
                float v = float(v_raw);
                if (v > best_val) { best_val = v; best_idx = static_cast<uint32_t>(s_start + off); }
            }
            if (want_topk) {
                uint32_t bin = valid ? static_cast<uint32_t>(to_ordered(v_raw) >> 8) : 0u;
                warp_hist_add(s_hist, bin, valid);
            }
        }
    }

    s_vals[threadIdx.x] = best_val;
    s_idxs[threadIdx.x] = best_idx;
    __syncthreads();

    for (unsigned stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_vals[threadIdx.x + stride];
            uint32_t oi = s_idxs[threadIdx.x + stride];
            if (ov > s_vals[threadIdx.x] || (ov == s_vals[threadIdx.x] && oi < s_idxs[threadIdx.x])) {
                s_vals[threadIdx.x] = ov;
                s_idxs[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    if (!want_topk) {
        if (threadIdx.x == 0) *out_hdr = {s_vals[0], s_idxs[0], 0u, 0u, 0u};
        return;
    }

    const uint32_t K = min(sp.top_k, static_cast<uint32_t>(s_len));
    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t thi = 0u;
        uint32_t need = K;
        for (int hi = 255; hi >= 0; --hi) {
            if (cum + s_hist[hi] >= K) {
                thi = static_cast<uint32_t>(hi);
                need = K - cum;
                break;
            }
            cum += s_hist[hi];
        }
        s_meta[0] = thi;
        s_meta[1] = need;
        s_meta[2] = cum; // strict_hi
    }
    __syncthreads();

    const uint32_t target_hi = s_meta[0];
    s_hist[threadIdx.x] = 0u;
    __syncthreads();

    if (is_pack8_aligned(row + s_start, s_len)) {
        const int vecs = s_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row + s_start);
        const int limit = (vecs + 31) & ~31;
        for (int vi = threadIdx.x; vi < limit; vi += blockDim.x) {
            const bool valid = vi < vecs;
            Pack8<T> pack{};
            if (valid) pack = rv[vi];
            const T* elems = reinterpret_cast<const T*>(&pack);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t ord = valid ? to_ordered(elems[k]) : 0u;
                bool hit = valid && ((ord >> 8) == target_hi);
                warp_hist_add(s_hist, ord & 0xFFu, hit);
            }
        }
    } else {
        const int limit = (s_len + 31) & ~31;
        for (int off = threadIdx.x; off < limit; off += blockDim.x) {
            const bool valid = off < s_len;
            uint16_t ord = valid ? to_ordered(row[s_start + off]) : 0u;
            bool hit = valid && ((ord >> 8) == target_hi);
            warp_hist_add(s_hist, ord & 0xFFu, hit);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t need = s_meta[1];
        uint32_t tlo = 0u;
        for (int lo = 255; lo >= 0; --lo) {
            if (cum + s_hist[lo] >= need) {
                tlo = static_cast<uint32_t>(lo);
                break;
            }
            cum += s_hist[lo];
        }
        uint32_t strict_above = s_meta[2] + cum;
        uint32_t eq_cnt = s_hist[tlo];
        uint32_t total_ge = strict_above + eq_cnt;
        s_meta[3] = (target_hi << 8) | tlo;
        s_meta[4] = strict_above;
        s_meta[5] = 0u;           // strict cursor [0 .. strict_above)
        s_meta[6] = strict_above; // eq cursor [strict_above .. min(total_ge, FAST_TOPK_MAX))
        s_meta[7] = (total_ge > FAST_TOPK_MAX) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t k_thresh = s_meta[3];
    TopKCand* out_cands = cands + (static_cast<size_t>(r) * G + g) * FAST_TOPK_MAX;

    if (is_pack8_aligned(row + s_start, s_len)) {
        const int vecs = s_len >> 3;
        const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row + s_start);
        for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
            Pack8<T> pack = rv[vi];
            const T* elems = reinterpret_cast<const T*>(&pack);
            const uint32_t base = static_cast<uint32_t>(s_start + (vi << 3));
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint16_t ord = to_ordered(elems[k]);
                if (ord > k_thresh) {
                    uint32_t pos = atomicAdd(&s_meta[5], 1u);
                    if (pos < FAST_TOPK_MAX) out_cands[pos] = {base + static_cast<uint32_t>(k), ord, 0u};
                } else if (ord == k_thresh) {
                    uint32_t pos = atomicAdd(&s_meta[6], 1u);
                    if (pos < FAST_TOPK_MAX) out_cands[pos] = {base + static_cast<uint32_t>(k), ord, 0u};
                }
            }
        }
    } else {
        for (int off = threadIdx.x; off < s_len; off += blockDim.x) {
            uint16_t ord = to_ordered(row[s_start + off]);
            if (ord > k_thresh) {
                uint32_t pos = atomicAdd(&s_meta[5], 1u);
                if (pos < FAST_TOPK_MAX) out_cands[pos] = {static_cast<uint32_t>(s_start + off), ord, 0u};
            } else if (ord == k_thresh) {
                uint32_t pos = atomicAdd(&s_meta[6], 1u);
                if (pos < FAST_TOPK_MAX) out_cands[pos] = {static_cast<uint32_t>(s_start + off), ord, 0u};
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t written = min(s_meta[6], FAST_TOPK_MAX);
        *out_hdr = {
            s_vals[0],
            s_idxs[0],
            static_cast<uint16_t>(k_thresh),
            static_cast<uint16_t>(written),
            s_meta[7]
        };
    }
}

// Merges Stage 1 per-group Top-K headers & candidates into `s_cands[0..count-1]` (1..FAST_CAND_CAP)
// and sets global argmax in `s_vals[0], s_idxs[0]`. Returns merged candidate count (>0) if exact
// Top-K fit without tie overflow, or 0 to fall back to general coalesced path (with argmax ready!).
__device__ __forceinline__ int merge_stage1_topk(
    const BlockTopKHeader* __restrict__ row_headers,
    const TopKCand* __restrict__ row_cands,
    int G,
    uint32_t top_k,
    int row_len,
    bool greedy,
    float* s_vals,
    uint32_t* s_idxs,
    uint32_t* s_hist,
    uint32_t* s_meta,
    TopKCand* s_out_cands
) {
    // 1. Reduce global (max_val, max_idx) across G headers.
    if (threadIdx.x == 0) {
        float bv = -INFINITY;
        uint32_t bi = 0u;
        uint32_t total_in = 0u;
        for (int g = 0; g < G; ++g) {
            const BlockTopKHeader h = row_headers[g];
            if (h.max_idx != UINT32_MAX) {
                if (h.max_val > bv || (h.max_val == bv && h.max_idx < bi)) {
                    bv = h.max_val;
                    bi = h.max_idx;
                }
            }
            total_in += h.count;
        }
        s_vals[0] = bv;
        s_idxs[0] = bi;
        s_meta[0] = total_in;
    }
    __syncthreads();

    if (greedy || top_k == 0u || top_k > FAST_TOPK_MAX || top_k >= static_cast<uint32_t>(row_len)) {
        return 0;
    }

    // 2. Find exact global K-th threshold across all M <= G * 64 input candidates.
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    const int slots = G * static_cast<int>(FAST_TOPK_MAX);
    for (int idx = threadIdx.x; idx < slots; idx += blockDim.x) {
        int g = idx / static_cast<int>(FAST_TOPK_MAX);
        int local = idx - g * static_cast<int>(FAST_TOPK_MAX);
        if (local < static_cast<int>(row_headers[g].count)) {
            atomicAdd(&s_hist[row_cands[idx].ord >> 8], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t thi = 0u;
        uint32_t need = top_k;
        for (int hi = 255; hi >= 0; --hi) {
            if (cum + s_hist[hi] >= top_k) {
                thi = static_cast<uint32_t>(hi);
                need = top_k - cum;
                break;
            }
            cum += s_hist[hi];
        }
        s_meta[1] = thi;
        s_meta[2] = need;
        s_meta[3] = cum;
    }
    __syncthreads();

    const uint32_t target_hi = s_meta[1];
    s_hist[threadIdx.x] = 0u;
    __syncthreads();
    for (int idx = threadIdx.x; idx < slots; idx += blockDim.x) {
        int g = idx / static_cast<int>(FAST_TOPK_MAX);
        int local = idx - g * static_cast<int>(FAST_TOPK_MAX);
        if (local < static_cast<int>(row_headers[g].count)) {
            uint16_t ord = row_cands[idx].ord;
            if ((ord >> 8) == target_hi) atomicAdd(&s_hist[ord & 0xFFu], 1u);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        uint32_t cum = 0u;
        uint32_t need = s_meta[2];
        uint32_t tlo = 0u;
        for (int lo = 255; lo >= 0; --lo) {
            if (cum + s_hist[lo] >= need) {
                tlo = static_cast<uint32_t>(lo);
                break;
            }
            cum += s_hist[lo];
        }
        uint32_t global_k_thresh = (target_hi << 8) | tlo;
        uint32_t total_ge = s_meta[3] + cum + s_hist[tlo];
        uint32_t any_overflow = 0u;
        for (int g = 0; g < G; ++g) {
            if (row_headers[g].overflow != 0u && row_headers[g].k_thresh_ord >= global_k_thresh) {
                any_overflow = 1u;
                break;
            }
        }
        s_meta[4] = global_k_thresh;
        s_meta[5] = (any_overflow == 0u && total_ge > 0u && total_ge <= FAST_CAND_CAP) ? total_ge : 0u;
        s_meta[6] = 0u; // write cursor
    }
    __syncthreads();

    const uint32_t global_k_thresh = s_meta[4];
    const uint32_t total_ge = s_meta[5];
    if (total_ge == 0u) return 0;

    for (int idx = threadIdx.x; idx < slots; idx += blockDim.x) {
        int g = idx / static_cast<int>(FAST_TOPK_MAX);
        int local = idx - g * static_cast<int>(FAST_TOPK_MAX);
        if (local < static_cast<int>(row_headers[g].count)) {
            TopKCand c = row_cands[idx];
            if (c.ord >= global_k_thresh) {
                uint32_t pos = atomicAdd(&s_meta[6], 1u);
                if (pos < FAST_CAND_CAP) s_out_cands[pos] = c;
            }
        }
    }
    __syncthreads();
    int out_cnt = static_cast<int>(min(s_meta[6], FAST_CAND_CAP));
    __syncthreads();
    return out_cnt;
}

// ============================================================================
// Sampling Kernels (Single-Block & Multi-SM Stage 2)
// ============================================================================

template<class T>
__global__ void sample_logits_kernel(
    const T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ params,
    uint32_t* __restrict__ out_ids,
    int num_samples,
    int vocab_size,
    const uint16_t* __restrict__ subset_block_ids_pool = nullptr,
    const int32_t* __restrict__ subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    const T* row = logits + static_cast<size_t>(s) * vocab_size;
    const GpuSamplingParams sp = params[s];
    const int sub_slot_idx = subset_single_slot ? 0 : s;

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];

    if (is_greedy_temperature(sp.temperature)) {
        row_argmax_256<T>(row, vocab_size, s_vals, s_idxs);
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(s_idxs[0], subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];
    __shared__ TopKCand s_cands[FAST_CAND_CAP];
    __shared__ double s_probs[FAST_CAND_CAP];

    // Fast exact Top-K candidate path (1 <= top_k <= 64, no tie overflow).
    int cand_cnt = extract_block_topk_cands<T>(row, vocab_size, sp.top_k, s_hist, s_meta, s_cands);
    if (cand_cnt > 0) {
        int kept = finalize_candidate_dist<T>(s_cands, s_probs, cand_cnt, sp, s_meta);
        if (kept > 0) {
            if (threadIdx.x == 0) {
                double u = philox_uniform_f64(sp.seed, sp.step);
                uint32_t picked = sample_from_candidates_t0(s_cands, s_probs, kept, u);
                out_ids[s] = map_subset_token(picked, subset_block_ids_pool, subset_seq_slots,
                                              subset_active_blocks, sub_slot_idx);
            }
            return;
        }
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(s_cands[0].idx, subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    FilteredDistState dist = prepare_filtered_dist<T>(
        row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, false);
    if (!dist.finite || !(dist.total_mass > 0.0) || !isfinite(dist.total_mass)) {
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(dist.fallback_id, subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    double u = philox_uniform_f64(sp.seed, sp.step);
    uint32_t picked = sample_from_dist_dsum_t0<T>(
        row, vocab_size, dist, static_cast<double>(sp.temperature), u, dist.total_mass,
        UINT32_MAX, s_dsum, s_meta, s_dmeta);
    if (threadIdx.x == 0) {
        out_ids[s] = map_subset_token(picked, subset_block_ids_pool, subset_seq_slots,
                                      subset_active_blocks, sub_slot_idx);
    }
}

template<class T>
__global__ void sample_logits_stage2_kernel(
    const T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ params,
    const BlockTopKHeader* __restrict__ headers,
    const TopKCand* __restrict__ cands,
    uint32_t* __restrict__ out_ids,
    int num_samples,
    int vocab_size,
    int G,
    const uint16_t* __restrict__ subset_block_ids_pool = nullptr,
    const int32_t* __restrict__ subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    const T* row = logits + static_cast<size_t>(s) * vocab_size;
    const GpuSamplingParams sp = params[s];
    const bool greedy = is_greedy_temperature(sp.temperature);
    const int sub_slot_idx = subset_single_slot ? 0 : s;

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];
    __shared__ TopKCand s_cands[FAST_CAND_CAP];
    __shared__ double s_probs[FAST_CAND_CAP];

    int cand_cnt = merge_stage1_topk(
        headers + static_cast<size_t>(s) * G,
        cands + static_cast<size_t>(s) * G * FAST_TOPK_MAX,
        G, sp.top_k, vocab_size, greedy, s_vals, s_idxs, s_hist, s_meta, s_cands);

    if (greedy) {
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(s_idxs[0], subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    if (cand_cnt > 0) {
        int kept = finalize_candidate_dist<T>(s_cands, s_probs, cand_cnt, sp, s_meta);
        if (kept > 0) {
            if (threadIdx.x == 0) {
                double u = philox_uniform_f64(sp.seed, sp.step);
                uint32_t picked = sample_from_candidates_t0(s_cands, s_probs, kept, u);
                out_ids[s] = map_subset_token(picked, subset_block_ids_pool, subset_seq_slots,
                                              subset_active_blocks, sub_slot_idx);
            }
            return;
        }
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(s_cands[0].idx, subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    FilteredDistState dist = prepare_filtered_dist<T>(
        row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, true);
    if (!dist.finite || !(dist.total_mass > 0.0) || !isfinite(dist.total_mass)) {
        if (threadIdx.x == 0) {
            out_ids[s] = map_subset_token(dist.fallback_id, subset_block_ids_pool, subset_seq_slots,
                                          subset_active_blocks, sub_slot_idx);
        }
        return;
    }

    double u = philox_uniform_f64(sp.seed, sp.step);
    uint32_t picked = sample_from_dist_dsum_t0<T>(
        row, vocab_size, dist, static_cast<double>(sp.temperature), u, dist.total_mass,
        UINT32_MAX, s_dsum, s_meta, s_dmeta);
    if (threadIdx.x == 0) {
        out_ids[s] = map_subset_token(picked, subset_block_ids_pool, subset_seq_slots,
                                      subset_active_blocks, sub_slot_idx);
    }
}

// ============================================================================
// GPU-Resident Lossless Speculative Rejection Sampling & Residual Resampling
// ============================================================================

struct alignas(16) SpecVerifyRowDesc {
    int32_t seq_idx;          // 0 .. B - 1
    int32_t draft_slot;       // >= 0: index into draft_tokens; < 0: bonus row (k == W_s)
    int32_t draft_logit_slot; // >= 0: index into draft_logits/draft_params; < 0: one-hot q
    int32_t _pad;
};

// Shared implementation for both single-block speculative_verify_row_kernel and multi-SM Stage 2.
template<class T, bool USE_STAGE1>
__device__ __forceinline__ void speculative_verify_row_impl(
    const T* __restrict__ target_logits,
    const GpuSamplingParams* __restrict__ params,
    const SpecVerifyRowDesc* __restrict__ descs,
    const uint32_t* __restrict__ draft_tokens,
    const T* __restrict__ draft_logits,
    const GpuSamplingParams* __restrict__ draft_params,
    const uint8_t* __restrict__ seq_onehot_flags,
    uint32_t* __restrict__ out_row_tokens,
    uint8_t* __restrict__ out_accepted,
    int total_rows,
    int vocab_size,
    const uint16_t* __restrict__ subset_block_ids_pool,
    const int32_t* __restrict__ subset_seq_slots,
    int subset_active_blocks,
    bool subset_single_slot,
    const BlockTopKHeader* __restrict__ p_headers,
    const TopKCand* __restrict__ p_cands,
    int Gp,
    const BlockTopKHeader* __restrict__ q_headers,
    const TopKCand* __restrict__ q_cands,
    int Gq
) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const T* t_row = target_logits + static_cast<size_t>(r) * vocab_size;
    const GpuSamplingParams sp = params[r];
    const SpecVerifyRowDesc desc = descs[r];
    const bool greedy = is_greedy_temperature(sp.temperature);

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];
    __shared__ TopKCand s_cands_p[FAST_CAND_CAP];
    __shared__ double s_probs_p[FAST_CAND_CAP];
    __shared__ TopKCand s_cands_q[FAST_CAND_CAP];
    __shared__ double s_probs_q[FAST_CAND_CAP];
    __shared__ int16_t s_blk_to_sub[SAMPLING_MAX_SUBSET_BLOCKS];

    int p_cnt = 0;
    bool p_argmax_ready = false;
    if constexpr (USE_STAGE1) {
        p_cnt = merge_stage1_topk(
            p_headers + static_cast<size_t>(r) * Gp,
            p_cands + static_cast<size_t>(r) * Gp * FAST_TOPK_MAX,
            Gp, sp.top_k, vocab_size, greedy, s_vals, s_idxs, s_hist, s_meta, s_cands_p);
        p_argmax_ready = true;
    } else if (greedy) {
        row_argmax_256<T>(t_row, vocab_size, s_vals, s_idxs);
        p_argmax_ready = true;
    } else {
        p_cnt = extract_block_topk_cands<T>(t_row, vocab_size, sp.top_k, s_hist, s_meta, s_cands_p);
    }

    if (greedy) {
        if (threadIdx.x == 0) {
            uint32_t tok = s_idxs[0];
            out_row_tokens[r] = tok;
            out_accepted[r] = (desc.draft_slot >= 0 && tok == draft_tokens[desc.draft_slot]) ? 1u : 0u;
        }
        return;
    }

    const double temp_p = static_cast<double>(sp.temperature);
    bool p_fast = false;
    int p_kept = 0;
    FilteredDistState dist_p{};

    if (p_cnt > 0) {
        p_kept = finalize_candidate_dist<T>(s_cands_p, s_probs_p, p_cnt, sp, s_meta);
        if (p_kept > 0) {
            p_fast = true;
        } else {
            if (threadIdx.x == 0) {
                uint32_t tok = s_cands_p[0].idx;
                out_row_tokens[r] = tok;
                out_accepted[r] = (desc.draft_slot >= 0 && tok == draft_tokens[desc.draft_slot]) ? 1u : 0u;
            }
            return;
        }
    } else {
        dist_p = prepare_filtered_dist<T>(
            t_row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, p_argmax_ready);
        if (!dist_p.finite || !(dist_p.total_mass > 0.0) || !isfinite(dist_p.total_mass)) {
            if (threadIdx.x == 0) {
                uint32_t tok = dist_p.fallback_id;
                out_row_tokens[r] = tok;
                out_accepted[r] = (desc.draft_slot >= 0 && tok == draft_tokens[desc.draft_slot]) ? 1u : 0u;
            }
            return;
        }
    }

    const UniformPairF64 uv = philox_uniform_f64_pair(sp.seed, sp.step);

    // Bonus row (k == W_s): sample directly from p(x).
    if (desc.draft_slot < 0) {
        if (threadIdx.x == 0) out_accepted[r] = 0u;
        if (p_fast) {
            if (threadIdx.x == 0) {
                out_row_tokens[r] = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, uv.u1);
            }
        } else {
            uint32_t picked = sample_from_dist_dsum_t0<T>(
                t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
                UINT32_MAX, s_dsum, s_meta, s_dmeta);
            if (threadIdx.x == 0) out_row_tokens[r] = picked;
        }
        return;
    }

    const uint32_t d = draft_tokens[desc.draft_slot];

    // Evaluate p(d) (and w_p_d when !p_fast).
    double p_d = 0.0;
    double w_p_d = 0.0;
    if (p_fast) {
        for (int i = 0; i < p_kept; ++i) {
            if (s_cands_p[i].idx == d) { p_d = s_probs_p[i]; break; }
        }
    } else {
        w_p_d = eval_filtered_token_weight_o1<T>(t_row, d, vocab_size, dist_p, temp_p);
        p_d = w_p_d / dist_p.total_mass;
    }

    const GpuSamplingParams sp_q = (draft_params && desc.draft_logit_slot >= 0)
        ? draft_params[desc.draft_logit_slot] : sp;
    const bool is_onehot = (!draft_logits) || (desc.draft_logit_slot < 0) ||
        (seq_onehot_flags && seq_onehot_flags[desc.seq_idx] != 0u) ||
        is_greedy_temperature(sp_q.temperature);

    if (is_onehot) {
        if (uv.u0 < p_d) {
            if (threadIdx.x == 0) {
                out_row_tokens[r] = d;
                out_accepted[r] = 1u;
            }
            return;
        }
        if (threadIdx.x == 0) out_accepted[r] = 0u;
        if (p_fast) {
            if (threadIdx.x == 0) {
                out_row_tokens[r] = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, uv.u1, d);
            }
            return;
        }
        // General one-hot rejection: subtract w_p_d from d's chunk mass in s_dsum.
        if (threadIdx.x == 0) {
            const int chunk = (vocab_size + 255) / 256;
            if (d < static_cast<uint32_t>(vocab_size)) {
                int c = static_cast<int>(d) / chunk;
                s_dsum[c] = s_dsum[c] > w_p_d ? (s_dsum[c] - w_p_d) : 0.0;
            }
            double tot = 0.0;
            for (int t = 0; t < 256; ++t) tot += s_dsum[t];
            s_dmeta[3] = tot;
        }
        __syncthreads();
        const double total_res = s_dmeta[3];
        __syncthreads();
        if (!(total_res > 0.0) || !isfinite(total_res)) {
            if (threadIdx.x == 0) {
                const int chunk = (vocab_size + 255) / 256;
                if (d < static_cast<uint32_t>(vocab_size)) s_dsum[static_cast<int>(d) / chunk] += w_p_d;
            }
            __syncthreads();
            uint32_t picked = sample_from_dist_dsum_t0<T>(
                t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
                UINT32_MAX, s_dsum, s_meta, s_dmeta);
            if (threadIdx.x == 0) out_row_tokens[r] = picked;
            return;
        }
        uint32_t picked = sample_from_dist_dsum_t0<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, total_res,
            d, s_dsum, s_meta, s_dmeta);
        if (threadIdx.x == 0) out_row_tokens[r] = picked;
        return;
    }

    // Stochastic draft distribution q(x) (either compact subset S or full vocab V).
    const bool use_subset = (subset_block_ids_pool != nullptr && subset_active_blocks > 0);
    const int sub_slot_idx = subset_single_slot ? 0 : desc.seq_idx;
    const int q_len = use_subset ? (subset_active_blocks * 128) : vocab_size;
    const T* q_row = draft_logits + static_cast<size_t>(desc.draft_logit_slot) * q_len;
    const double temp_q = static_cast<double>(sp_q.temperature);

    // Build q's distribution (fast candidate path if 1 <= sp_q.top_k <= 64, else general coalesced).
    int q_cnt = 0;
    bool q_argmax_ready = false;
    if constexpr (USE_STAGE1) {
        if (q_headers && Gq > 0) {
            q_cnt = merge_stage1_topk(
                q_headers + static_cast<size_t>(desc.draft_logit_slot) * Gq,
                q_cands + static_cast<size_t>(desc.draft_logit_slot) * Gq * FAST_TOPK_MAX,
                Gq, sp_q.top_k, q_len, false, s_vals, s_idxs, s_hist, s_meta, s_cands_q);
            q_argmax_ready = true;
        } else {
            q_cnt = extract_block_topk_cands<T>(q_row, q_len, sp_q.top_k, s_hist, s_meta, s_cands_q);
        }
    } else {
        q_cnt = extract_block_topk_cands<T>(q_row, q_len, sp_q.top_k, s_hist, s_meta, s_cands_q);
    }

    bool q_fast = false;
    int q_kept = 0;
    bool q_valid = false;
    FilteredDistState dist_q{};

    if (q_cnt > 0) {
        q_kept = finalize_candidate_dist<T>(s_cands_q, s_probs_q, q_cnt, sp_q, s_meta);
        if (q_kept > 0) {
            q_fast = true;
            q_valid = true;
            // Remap compact subset indices in s_cands_q to real vocab token IDs.
            if (use_subset && threadIdx.x < static_cast<unsigned>(q_kept)) {
                s_cands_q[threadIdx.x].idx = map_subset_token(
                    s_cands_q[threadIdx.x].idx, subset_block_ids_pool, subset_seq_slots,
                    subset_active_blocks, sub_slot_idx);
            }
            __syncthreads();
        }
    } else {
        // Only save/restore p's chunk masses when p used general FilteredDistState (!p_fast).
        double saved_p_dsum = (!p_fast) ? s_dsum[threadIdx.x] : 0.0;
        dist_q = prepare_filtered_dist<T>(
            q_row, sp_q, q_len, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, q_argmax_ready);
        q_valid = dist_q.finite && (dist_q.total_mass > 0.0) && isfinite(dist_q.total_mass);
        if (!p_fast) {
            s_dsum[threadIdx.x] = saved_p_dsum;
            __syncthreads();
        }
    }

    // Build O(1) vocab-block -> subset-block lookup table when subset q uses general FilteredDistState.
    if (use_subset && !q_fast && q_valid) {
        const int n128 = min((vocab_size + 127) >> 7, SAMPLING_MAX_SUBSET_BLOCKS);
        for (int b = threadIdx.x; b < n128; b += blockDim.x) s_blk_to_sub[b] = -1;
        __syncthreads();
        const int slot = subset_seq_slots ? subset_seq_slots[sub_slot_idx] : 0;
        const uint16_t* bids = subset_block_ids_pool + static_cast<size_t>(slot) * subset_active_blocks;
        for (int m = threadIdx.x; m < subset_active_blocks; m += blockDim.x) {
            int blk = static_cast<int>(bids[m]);
            if (blk < SAMPLING_MAX_SUBSET_BLOCKS) s_blk_to_sub[blk] = static_cast<int16_t>(m);
        }
        __syncthreads();
    }

    auto eval_q_prob = [&](uint32_t tok) -> double {
        if (!q_valid) return 0.0;
        if (q_fast) {
            for (int j = 0; j < q_kept; ++j) {
                if (s_cands_q[j].idx == tok) return s_probs_q[j];
            }
            return 0.0;
        }
        uint32_t q_idx = tok;
        if (use_subset) {
            int blk = static_cast<int>(tok >> 7);
            if (blk >= SAMPLING_MAX_SUBSET_BLOCKS) return 0.0;
            int16_t sb = s_blk_to_sub[blk];
            if (sb < 0) return 0.0;
            q_idx = (static_cast<uint32_t>(sb) << 7) | (tok & 127u);
        }
        return eval_filtered_token_weight_o1<T>(q_row, q_idx, q_len, dist_q, temp_q) / dist_q.total_mass;
    };

    const double q_d = eval_q_prob(d);

    // Accept iff q(d) > 0 and u_acc * q(d) < p(d).
    if (q_d > 0.0 && uv.u0 * q_d < p_d) {
        if (threadIdx.x == 0) {
            out_row_tokens[r] = d;
            out_accepted[r] = 1u;
        }
        return;
    }

    // Rejected: sample from normalized residual norm(max(0, p(x) - q(x))).
    if (threadIdx.x == 0) out_accepted[r] = 0u;

    // Fast residual path whenever target p has <= 128 candidates (independent of whether q is fast/subset/general!).
    // Because p(x) == 0 outside p's candidates, max(0, p(x) - q(x)) == 0 outside p's candidates.
    if (p_fast) {
        if (!q_valid || q_d <= 0.0) {
            if (threadIdx.x == 0) {
                out_row_tokens[r] = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, uv.u1);
            }
            return;
        }
        if (threadIdx.x < static_cast<unsigned>(p_kept)) {
            double px = s_probs_p[threadIdx.x];
            double qx = eval_q_prob(s_cands_p[threadIdx.x].idx);
            s_probs_p[threadIdx.x] = (px > qx) ? (px - qx) : 0.0;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            double total_res = 0.0;
            for (int i = 0; i < p_kept; ++i) total_res += s_probs_p[i];
            if (!(total_res > 0.0) || !isfinite(total_res)) {
                // Degenerate rounding guard: fallback to highest-prob candidate.
                out_row_tokens[r] = s_cands_p[0].idx;
            } else {
                out_row_tokens[r] = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, uv.u1);
            }
        }
        return;
    }

    // General residual path (!p_fast): coalesced warp-per-chunk scan over [0, vocab_size).
    if (!q_valid || q_d <= 0.0) {
        uint32_t picked = sample_from_dist_dsum_t0<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
            UINT32_MAX, s_dsum, s_meta, s_dmeta);
        if (threadIdx.x == 0) out_row_tokens[r] = picked;
        return;
    }

    const int chunk = (vocab_size + 255) / 256;
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const double inv_total_p = 1.0 / dist_p.total_mass;
    const float max_p_f = static_cast<float>(dist_p.max_logit);
    const float inv_temp_p = 1.0f / static_cast<float>(temp_p);
    const bool tiny_pos_p = !isfinite(inv_temp_p);
    const uint16_t min_nz_ord_p = compute_min_nz_ord<T>(max_p_f, static_cast<float>(temp_p), tiny_pos_p);

    // Save p's original chunk mass in register in case total_res == 0 degenerate guard triggers.
    const double saved_p_dsum = s_dsum[threadIdx.x];
    __syncthreads();

    for (int c = warp_id; c < 256; c += 8) {
        int c_start = c * chunk;
        int c_end = min(c_start + chunk, vocab_size);
        double cres = 0.0;
        for (int i = c_start + lane; i < c_end; i += 32) {
            uint16_t ord_p = to_ordered(t_row[i]);
            if (ord_p >= min_nz_ord_p && dist_keeps(ord_p, static_cast<uint32_t>(i), dist_p)) {
                double px = static_cast<double>(eval_logit_weight_f32(ordered_to_float<T>(ord_p), max_p_f, inv_temp_p, tiny_pos_p)) * inv_total_p;
                if (px > 0.0) {
                    double qx = eval_q_prob(static_cast<uint32_t>(i));
                    if (px > qx) cres += (px - qx);
                }
            }
        }
        cres = warp_reduce_sum_f64(cres);
        if (lane == 0) s_dsum[c] = cres;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int t = 0; t < 256; ++t) tot += s_dsum[t];
        s_dmeta[3] = tot;
    }
    __syncthreads();

    const double total_res = s_dmeta[3];
    __syncthreads();
    if (!(total_res > 0.0) || !isfinite(total_res)) {
        s_dsum[threadIdx.x] = saved_p_dsum;
        __syncthreads();
        uint32_t picked = sample_from_dist_dsum_t0<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
            UINT32_MAX, s_dsum, s_meta, s_dmeta);
        if (threadIdx.x == 0) out_row_tokens[r] = picked;
        return;
    }

    select_chunk_from_dsum(uv.u1, total_res, s_dsum, s_meta, s_dmeta);
    if (threadIdx.x == 0) {
        const int c_start = static_cast<int>(s_meta[5]) * chunk;
        const int c_end = min(c_start + chunk, vocab_size);
        const double rem = s_dmeta[2];
        double acc = 0.0;
        uint32_t picked = dist_p.fallback_id;
        for (int i = c_start; i < c_end; ++i) {
            uint16_t ord_p = to_ordered(t_row[i]);
            if (ord_p >= min_nz_ord_p && dist_keeps(ord_p, static_cast<uint32_t>(i), dist_p)) {
                double px = static_cast<double>(eval_logit_weight_f32(ordered_to_float<T>(ord_p), max_p_f, inv_temp_p, tiny_pos_p)) * inv_total_p;
                if (px > 0.0) {
                    double qx = eval_q_prob(static_cast<uint32_t>(i));
                    if (px > qx) {
                        picked = static_cast<uint32_t>(i);
                        acc += (px - qx);
                        if (acc > rem) break;
                    }
                }
            }
        }
        out_row_tokens[r] = picked;
    }
}

template<class T>
__global__ void speculative_verify_row_kernel(
    const T* __restrict__ target_logits,
    const GpuSamplingParams* __restrict__ params,
    const SpecVerifyRowDesc* __restrict__ descs,
    const uint32_t* __restrict__ draft_tokens,
    const T* __restrict__ draft_logits,
    const GpuSamplingParams* __restrict__ draft_params,
    const uint8_t* __restrict__ seq_onehot_flags,
    uint32_t* __restrict__ out_row_tokens,
    uint8_t* __restrict__ out_accepted,
    int total_rows,
    int vocab_size,
    const uint16_t* __restrict__ subset_block_ids_pool = nullptr,
    const int32_t* __restrict__ subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    speculative_verify_row_impl<T, false>(
        target_logits, params, descs, draft_tokens, draft_logits, draft_params,
        seq_onehot_flags, out_row_tokens, out_accepted, total_rows, vocab_size,
        subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot,
        nullptr, nullptr, 0, nullptr, nullptr, 0);
}

template<class T>
__global__ void speculative_verify_stage2_kernel(
    const T* __restrict__ target_logits,
    const GpuSamplingParams* __restrict__ params,
    const SpecVerifyRowDesc* __restrict__ descs,
    const uint32_t* __restrict__ draft_tokens,
    const T* __restrict__ draft_logits,
    const GpuSamplingParams* __restrict__ draft_params,
    const uint8_t* __restrict__ seq_onehot_flags,
    uint32_t* __restrict__ out_row_tokens,
    uint8_t* __restrict__ out_accepted,
    int total_rows,
    int vocab_size,
    const BlockTopKHeader* __restrict__ p_headers,
    const TopKCand* __restrict__ p_cands,
    int Gp,
    const BlockTopKHeader* __restrict__ q_headers,
    const TopKCand* __restrict__ q_cands,
    int Gq,
    const uint16_t* __restrict__ subset_block_ids_pool = nullptr,
    const int32_t* __restrict__ subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    speculative_verify_row_impl<T, true>(
        target_logits, params, descs, draft_tokens, draft_logits, draft_params,
        seq_onehot_flags, out_row_tokens, out_accepted, total_rows, vocab_size,
        subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot,
        p_headers, p_cands, Gp, q_headers, q_cands, Gq);
}

// ============================================================================
// Multi-SM Host Launch Helpers (CUDA-Graph Safe)
// ============================================================================

inline int choose_sampling_groups(int num_rows, int row_len, int max_groups) {
    if (max_groups <= 1 || row_len < 8192 || num_rows <= 0) return 1;
    int g = 1;
    if (row_len >= 65536) {
        g = (num_rows <= 2) ? 32 : (num_rows <= 8 ? 16 : (num_rows <= 16 ? 8 : 4));
    } else {
        g = (num_rows <= 2) ? 8 : (num_rows <= 8 ? 4 : 2);
    }
    return g > max_groups ? max_groups : g;
}

template<class T>
inline cudaError_t launch_sample_logits(
    cudaStream_t stream,
    const T* logits,
    const GpuSamplingParams* params,
    uint32_t* out_ids,
    int num_samples,
    int row_len,
    const SamplingWorkspaceView* ws = nullptr,
    const uint16_t* subset_block_ids_pool = nullptr,
    const int32_t* subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    if (num_samples <= 0) return cudaSuccess;
    int G = (ws && ws->headers && ws->cands && num_samples <= ws->max_rows)
        ? choose_sampling_groups(num_samples, row_len, ws->max_groups) : 1;
    if (G > 1) {
        topk_multism_stage1_kernel<T><<<dim3(G, num_samples), 256, 0, stream>>>(
            logits, params, ws->headers, ws->cands, num_samples, row_len, G);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
        sample_logits_stage2_kernel<T><<<num_samples, 256, 0, stream>>>(
            logits, params, ws->headers, ws->cands, out_ids, num_samples, row_len, G,
            subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot);
        return cudaGetLastError();
    }
    sample_logits_kernel<T><<<num_samples, 256, 0, stream>>>(
        logits, params, out_ids, num_samples, row_len,
        subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot);
    return cudaGetLastError();
}

template<class T>
inline cudaError_t launch_speculative_verify(
    cudaStream_t stream,
    const T* target_logits,
    const GpuSamplingParams* params,
    const SpecVerifyRowDesc* descs,
    const uint32_t* draft_tokens,
    const T* draft_logits,
    const GpuSamplingParams* draft_params,
    const uint8_t* seq_onehot_flags,
    uint32_t* out_row_tokens,
    uint8_t* out_accepted,
    int total_rows,
    int vocab_size,
    int num_draft_logit_rows = 0,
    const SamplingWorkspaceView* p_ws = nullptr,
    const SamplingWorkspaceView* q_ws = nullptr,
    const uint16_t* subset_block_ids_pool = nullptr,
    const int32_t* subset_seq_slots = nullptr,
    int subset_active_blocks = 0,
    bool subset_single_slot = true
) {
    if (total_rows <= 0) return cudaSuccess;
    const int Gp = (p_ws && p_ws->headers && p_ws->cands && total_rows <= p_ws->max_rows)
        ? choose_sampling_groups(total_rows, vocab_size, p_ws->max_groups) : 1;
    if (Gp > 1) {
        topk_multism_stage1_kernel<T><<<dim3(Gp, total_rows), 256, 0, stream>>>(
            target_logits, params, p_ws->headers, p_ws->cands, total_rows, vocab_size, Gp);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;

        const bool use_subset = (subset_block_ids_pool != nullptr && subset_active_blocks > 0);
        const int q_len = use_subset ? (subset_active_blocks * 128) : vocab_size;
        int Gq = 0;
        if (draft_logits && draft_params && num_draft_logit_rows > 0 &&
            q_ws && q_ws->headers && q_ws->cands && num_draft_logit_rows <= q_ws->max_rows) {
            Gq = choose_sampling_groups(num_draft_logit_rows, q_len, q_ws->max_groups);
            if (Gq > 1) {
                topk_multism_stage1_kernel<T, true><<<dim3(Gq, num_draft_logit_rows), 256, 0, stream>>>(
                    draft_logits, draft_params, q_ws->headers, q_ws->cands, num_draft_logit_rows, q_len, Gq);
                rc = cudaGetLastError();
                if (rc != cudaSuccess) return rc;
            } else {
                Gq = 0;
            }
        }
        speculative_verify_stage2_kernel<T><<<total_rows, 256, 0, stream>>>(
            target_logits, params, descs, draft_tokens, draft_logits, draft_params,
            seq_onehot_flags, out_row_tokens, out_accepted, total_rows, vocab_size,
            p_ws->headers, p_ws->cands, Gp,
            Gq > 0 ? q_ws->headers : nullptr, Gq > 0 ? q_ws->cands : nullptr, Gq,
            subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot);
        return cudaGetLastError();
    }
    speculative_verify_row_kernel<T><<<total_rows, 256, 0, stream>>>(
        target_logits, params, descs, draft_tokens, draft_logits, draft_params,
        seq_onehot_flags, out_row_tokens, out_accepted, total_rows, vocab_size,
        subset_block_ids_pool, subset_seq_slots, subset_active_blocks, subset_single_slot);
    return cudaGetLastError();
}

// Collapses per-row accept flags into prefix acceptance counts A_s (1..W_s+1),
// confirmed token slices, and carry_src indices for B >= 1 sequences.
// Grid: B blocks, Block: 1 thread.
__global__ void speculative_accept_batch_kernel(
    const uint32_t* __restrict__ row_tokens,
    const uint8_t* __restrict__ row_accepted,
    const uint32_t* __restrict__ query_starts,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_counts,
    int32_t* __restrict__ carry_src_out,
    uint32_t* __restrict__ single_result_buf = nullptr,
    StopTokenSet stop_eos = {}
) {
    const int s = blockIdx.x;
    const uint32_t qs = query_starts[s];
    const uint32_t qe = query_starts[s + 1];
    const uint32_t W = qe - qs - 1u;

    uint32_t accepted = 0u;
    for (uint32_t k = 0u; k < W; ++k) {
        uint32_t tok = row_tokens[qs + k];
        if (out_tokens) out_tokens[qs + k] = tok;
        if (single_result_buf && s == 0) single_result_buf[1u + k] = tok;
        if (stop_eos.contains(tok)) {
            break;
        }
        if (row_accepted[qs + k] != 0u) {
            ++accepted;
        } else {
            break;
        }
    }
    if (accepted == W) {
        uint32_t bonus = row_tokens[qs + W];
        if (out_tokens) out_tokens[qs + W] = bonus;
        if (single_result_buf && s == 0) single_result_buf[1u + W] = bonus;
    }
    const uint32_t A = accepted + 1u;
    for (uint32_t k = A; k <= W; ++k) {
        if (out_tokens) out_tokens[qs + k] = 0u;
        if (single_result_buf && s == 0) single_result_buf[1u + k] = 0u;
    }
    if (out_counts) out_counts[s] = A;
    if (single_result_buf && s == 0) single_result_buf[0] = A;
    if (carry_src_out) carry_src_out[s] = static_cast<int32_t>(qs + A - 1u);
}

// ============================================================================
// GPU-Resident 16-Sparse Lossless Rejection & Block Verifier (DFlash2)
// Zero [B, W, V] dense probability buffer; reuses exact U40 Top-K / Top-P and
// penalty pipelines from sampling.cuh; 100% CUDA-Graph-capturable.
// ============================================================================

static constexpr int SPARSE_VERIFY_MAX_W = 32;
static constexpr int SPARSE_VERIFY_MAX_K = 32;
// Orthogonal Philox c2 domain tags for sparse verification.
// Putting the round's 64-bit rng_step intact in (c0, c1) and (domain | slot) in c2
// guarantees strictly disjoint RNG streams across all rounds (regardless of variable W or A >= 1)
// and across all slots and draw types within a round.
static constexpr uint32_t SPARSE_RNG_DOMAIN_ACCEPT = 0x51A50000u;
static constexpr uint32_t SPARSE_RNG_DOMAIN_FINAL  = 0x51A60000u;

struct SparseVerifyRowState {
    double p_draft;                         // p_e(draft_tokens[b, e]) for e < W
    double q_draft;                         // q_e(draft_tokens[b, e]) for e < W
    double p_cands[SPARSE_VERIFY_MAX_K];    // p_e(cand_ids[j]) for j < num_cands
    double q_cands[SPARSE_VERIFY_MAX_K];    // deduplicated positive q_e(cand_ids[j])
    uint32_t cand_ids[SPARSE_VERIFY_MAX_K]; // deduplicated candidate token IDs in [0, V)
    uint32_t num_cands;
    uint32_t greedy_tok;                    // argmax (greedy), fallback (invalid), or bonus token (e == W)
    uint8_t valid_dist;
    uint8_t p_fast;
    uint8_t _pad[2];
    FilteredDistState dist_p;
};

struct SparseVerifyWorkspaceView {
    SparseVerifyRowState* row_states = nullptr; // [max_rows], requires max_rows >= B * (W + 1)
    int max_rows = 0;
};

// In-place penalty kernel for fixed-width [B, W + 1, V] sparse verify logits.
// Assumes the round's anchor token is already counted in gen_counts_pool (matching
// apply_penalties_kernel), and seq_slots[0..B-1] are distinct across sequences in a batch.
// Row e (0 <= e <= W) of sequence b sees committed gen_counts plus inline draft_tokens[b, 0..e-1].
// Grid: dim3((vocab_size + 1023) / 1024, B * (W + 1)), Block: 256.
template<class T>
__global__ void apply_penalties_sparse_verify_kernel(
    T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ seq_params,
    const uint32_t* __restrict__ gen_counts_pool,
    const uint32_t* __restrict__ prompt_seen_pool,
    const int32_t* __restrict__ seq_slots,
    const uint32_t* __restrict__ draft_tokens,
    int B,
    int W,
    int vocab_size,
    int mask_words
) {
    const int stride_rows = W + 1;
    const int r = blockIdx.y;
    if (r >= B * stride_rows) return;
    const int b = r / stride_rows;
    const int e = r - b * stride_rows;

    const GpuSamplingParams sp = seq_params[b];
    if (!sp.has_penalties()) return;
    const int slot = seq_slots[b];
    if (slot < 0) return;

    const uint32_t inline_cnt = static_cast<uint32_t>(min(e, 32));
    __shared__ uint32_t s_inline[32];
    __shared__ uint32_t s_bloom[8];
    if (inline_cnt > 0u) {
        if (threadIdx.x < 8u) s_bloom[threadIdx.x] = 0u;
        __syncthreads();
        if (threadIdx.x < inline_cnt) {
            uint32_t tok = draft_tokens[static_cast<size_t>(b) * W + threadIdx.x];
            s_inline[threadIdx.x] = tok;
            atomicOr(&s_bloom[(tok >> 5) & 7u], 1u << (tok & 31u));
        }
        __syncthreads();
    }

    const uint32_t* gen_counts = gen_counts_pool + static_cast<size_t>(slot) * vocab_size;
    const uint32_t* prompt_seen = prompt_seen_pool + static_cast<size_t>(slot) * mask_words;
    T* row = logits + static_cast<size_t>(r) * vocab_size;

    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = base + k;
        if (idx >= vocab_size) break;
        const uint32_t tok = static_cast<uint32_t>(idx);
        uint32_t cnt = gen_counts[tok];
        const bool pseen = ((prompt_seen[tok >> 5] >> (tok & 31u)) & 1u) != 0u;
        if (inline_cnt > 0u && ((s_bloom[(tok >> 5) & 7u] >> (tok & 31u)) & 1u) != 0u) {
            for (uint32_t j = 0u; j < inline_cnt; ++j) {
                if (s_inline[j] == tok && cnt < UINT32_MAX) ++cnt;
            }
        }
        if (cnt == 0u && !pseen) continue;
        row[idx] = apply_penalty_to_logit<T>(
            row[idx], pseen, cnt, sp.presence_penalty, sp.frequency_penalty, sp.repetition_penalty);
    }
}

// Commits A = out_counts[b] confirmed tokens from a fixed-width [B, W + 1] sparse verify round:
// - Increments saturating gen_counts for all A emitted tokens out_tokens[b*(W+1) + 0..A-1].
// - Marks anchor_tokens[b] (if provided) and accepted drafts out_tokens[b*(W+1) + 0..A-2] into prompt_seen.
// Grid: B blocks, Block: 1 thread.
__global__ void penalty_commit_sparse_verify_kernel(
    const uint32_t* __restrict__ out_tokens,
    const uint32_t* __restrict__ out_counts,
    const uint32_t* __restrict__ anchor_tokens,
    const int32_t* __restrict__ seq_slots,
    uint32_t* __restrict__ gen_counts_pool,
    uint32_t* __restrict__ prompt_seen_pool,
    int B,
    int W,
    int vocab_size,
    int mask_words
) {
    const int b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    const int slot = seq_slots[b];
    if (slot < 0) return;
    const uint32_t stride = static_cast<uint32_t>(W + 1);
    const uint32_t A = min(out_counts[b], stride);
    uint32_t* counts = gen_counts_pool + static_cast<size_t>(slot) * vocab_size;
    uint32_t* pseen = prompt_seen_pool + static_cast<size_t>(slot) * mask_words;
    if (anchor_tokens) {
        uint32_t anchor = anchor_tokens[b];
        if (anchor < static_cast<uint32_t>(vocab_size)) {
            pseen[anchor >> 5] |= (1u << (anchor & 31u));
        }
    }
    const size_t base = static_cast<size_t>(b) * stride;
    for (uint32_t i = 0u; i < A; ++i) {
        uint32_t tok = out_tokens[base + i];
        if (tok < static_cast<uint32_t>(vocab_size)) {
            uint32_t cur = counts[tok];
            if (cur < UINT32_MAX) counts[tok] = cur + 1u;
            if (i + 1u < A) {
                pseen[tok >> 5] |= (1u << (tok & 31u));
            }
        }
    }
}

// Stage 1: Per-row exact target distribution extraction for [B, W + 1, V].
// Evaluates p_e(d_e) and p_e(cand_ids[j]) for e < W, and samples bonus token from p_W for e == W.
// Grid: B * (W + 1) blocks, Block: 256.
template<class T, bool USE_STAGE1>
__global__ void sparse_verify_row_stats_kernel(
    const T* __restrict__ target_logits,
    const GpuSamplingParams* __restrict__ seq_params,
    const uint32_t* __restrict__ draft_tokens,
    const uint32_t* __restrict__ candidate_ids,
    const float* __restrict__ q_rows,
    SparseVerifyRowState* __restrict__ row_states,
    int B,
    int W,
    int K,
    int vocab_size,
    const BlockTopKHeader* __restrict__ p_headers,
    const TopKCand* __restrict__ p_cands,
    int Gp
) {
    const int stride_rows = W + 1;
    const int r = blockIdx.x;
    if (r >= B * stride_rows) return;
    const int b = r / stride_rows;
    const int e = r - b * stride_rows;

    const T* t_row = target_logits + static_cast<size_t>(r) * vocab_size;
    const GpuSamplingParams sp = seq_params[b];
    const bool greedy = is_greedy_temperature(sp.temperature);
    SparseVerifyRowState& rs = row_states[r];

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];
    __shared__ TopKCand s_cands_p[FAST_CAND_CAP];
    __shared__ double s_probs_p[FAST_CAND_CAP];

    int p_cnt = 0;
    bool p_argmax_ready = false;
    if constexpr (USE_STAGE1) {
        p_cnt = merge_stage1_topk(
            p_headers + static_cast<size_t>(r) * Gp,
            p_cands + static_cast<size_t>(r) * Gp * FAST_TOPK_MAX,
            Gp, sp.top_k, vocab_size, greedy, s_vals, s_idxs, s_hist, s_meta, s_cands_p);
        p_argmax_ready = true;
    } else if (greedy) {
        row_argmax_256<T>(t_row, vocab_size, s_vals, s_idxs);
        p_argmax_ready = true;
    } else {
        p_cnt = extract_block_topk_cands<T>(t_row, vocab_size, sp.top_k, s_hist, s_meta, s_cands_p);
    }

    if (greedy) {
        if (threadIdx.x == 0) {
            rs.p_draft = 0.0;
            rs.q_draft = 0.0;
            rs.num_cands = 0u;
            rs.greedy_tok = s_idxs[0];
            rs.valid_dist = 0u;
            rs.p_fast = 0u;
        }
        return;
    }

    const double temp_p = static_cast<double>(sp.temperature);
    bool p_fast = false;
    int p_kept = 0;
    uint32_t fallback_tok = 0u;
    FilteredDistState dist_p{};

    if (p_cnt > 0) {
        p_kept = finalize_candidate_dist<T>(s_cands_p, s_probs_p, p_cnt, sp, s_meta);
        fallback_tok = (s_cands_p[0].idx < static_cast<uint32_t>(vocab_size)) ? s_cands_p[0].idx : 0u;
        if (p_kept > 0) {
            p_fast = true;
        } else {
            if (threadIdx.x == 0) {
                rs.p_draft = 0.0;
                rs.q_draft = 0.0;
                rs.num_cands = 0u;
                rs.greedy_tok = fallback_tok;
                rs.valid_dist = 0u;
                rs.p_fast = 0u;
            }
            return;
        }
    } else {
        dist_p = prepare_filtered_dist<T>(
            t_row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, p_argmax_ready);
        fallback_tok = dist_p.fallback_id;
        if (!dist_p.finite || !(dist_p.total_mass > 0.0) || !isfinite(dist_p.total_mass)) {
            if (threadIdx.x == 0) {
                rs.p_draft = 0.0;
                rs.q_draft = 0.0;
                rs.num_cands = 0u;
                rs.greedy_tok = fallback_tok;
                rs.valid_dist = 0u;
                rs.p_fast = 0u;
            }
            return;
        }
    }

    // Bonus row (e == W): sample bonus token directly from p_W while p_W is hot in shared memory.
    if (e == W) {
        const double u_bonus = philox_uniform_f64_pair_domain(
            sp.seed, sp.step, SPARSE_RNG_DOMAIN_FINAL).u0;
        uint32_t bonus_tok = fallback_tok;
        if (p_fast) {
            if (threadIdx.x == 0) {
                bonus_tok = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, u_bonus);
            }
        } else {
            bonus_tok = sample_from_dist_dsum_t0<T>(
                t_row, vocab_size, dist_p, temp_p, u_bonus, dist_p.total_mass,
                UINT32_MAX, s_dsum, s_meta, s_dmeta);
        }
        if (threadIdx.x == 0) {
            rs.p_draft = 0.0;
            rs.q_draft = 0.0;
            rs.num_cands = 0u;
            rs.greedy_tok = bonus_tok;
            rs.valid_dist = 1u;
            rs.p_fast = p_fast ? 1u : 0u;
            rs.dist_p = dist_p;
        }
        return;
    }

    // Draft slot row (0 <= e < W): evaluate p_e on draft token and K sparse candidates.
    // Callers must pass the exact normalized proposal distribution q_rows that draft_tokens were
    // sampled from (sum q_j == 1 within FP32 rounding slack). If q_rows is invalid or unnormalized
    // (|q_sum - 1| > 1e-4, NaN, negative, OOB positive id) or q_e(d_e) <= 0, fall back losslessly
    // to immediate rejection with q = 0 (residual == exact p_e).
    if (threadIdx.x == 0) {
        const size_t slot_idx = static_cast<size_t>(b) * static_cast<size_t>(W) + static_cast<size_t>(e);
        const uint32_t d = draft_tokens[slot_idx];
        const size_t q_off = slot_idx * static_cast<size_t>(K);

        uint32_t uniq_n = 0u;
        double q_sum = 0.0;
        bool q_ok = true;
        for (int j = 0; j < K; ++j) {
            const uint32_t cid = candidate_ids[q_off + j];
            const float qf = q_rows[q_off + j];
            if (!isfinite(qf) || qf < 0.0f) {
                q_ok = false;
                break;
            }
            if (!(qf > 0.0f)) continue;
            if (cid >= static_cast<uint32_t>(vocab_size)) {
                q_ok = false;
                break;
            }
            const double qd = static_cast<double>(qf);
            q_sum += qd;
            bool merged = false;
            for (uint32_t u = 0u; u < uniq_n; ++u) {
                if (rs.cand_ids[u] == cid) {
                    rs.q_cands[u] += qd;
                    merged = true;
                    break;
                }
            }
            if (!merged && uniq_n < static_cast<uint32_t>(SPARSE_VERIFY_MAX_K)) {
                rs.cand_ids[uniq_n] = cid;
                rs.q_cands[uniq_n] = qd;
                ++uniq_n;
            }
        }

        auto eval_p = [&](uint32_t tok) -> double {
            if (tok >= static_cast<uint32_t>(vocab_size)) return 0.0;
            if (p_fast) {
                for (int i = 0; i < p_kept; ++i) {
                    if (s_cands_p[i].idx == tok) return s_probs_p[i];
                }
                return 0.0;
            }
            return eval_filtered_token_weight_o1<T>(t_row, tok, vocab_size, dist_p, temp_p) / dist_p.total_mass;
        };

        constexpr double Q_SUM_TOL = 1e-4;
        const bool q_norm_ok = q_ok && isfinite(q_sum) && fabs(q_sum - 1.0) <= Q_SUM_TOL;
        double q_d = 0.0;
        if (q_norm_ok) {
            for (uint32_t u = 0u; u < uniq_n; ++u) {
                if (rs.cand_ids[u] == d) { q_d = rs.q_cands[u]; break; }
            }
        }

        if (!q_norm_ok || !(q_d > 0.0)) {
            // Graceful lossless fallback: treat slot as q = 0 -> immediate rejection, residual = exact p_e.
            rs.num_cands = 0u;
            rs.q_draft = 0.0;
        } else {
            for (uint32_t u = 0u; u < uniq_n; ++u) {
                rs.p_cands[u] = eval_p(rs.cand_ids[u]);
            }
            rs.num_cands = uniq_n;
            rs.q_draft = q_d;
        }
        rs.p_draft = eval_p(d);
        rs.greedy_tok = fallback_tok;
        rs.valid_dist = 1u;
        rs.p_fast = p_fast ? 1u : 0u;
        rs.dist_p = dist_p;
    }
}

// Stage 2: Exact prefix acceptance decision (greedy, token-wise lossless rejection, or
// Sun et al. 2024 Algorithm 2 lossless block verification) + sparse residual resampling.
// Grid: B blocks, Block: 256.
template<class T, bool USE_STAGE1>
__global__ void sparse_verify_decide_and_sample_kernel(
    const T* __restrict__ target_logits,
    const GpuSamplingParams* __restrict__ seq_params,
    const uint32_t* __restrict__ draft_tokens,
    const SparseVerifyRowState* __restrict__ row_states,
    uint32_t* __restrict__ out_tokens,
    uint32_t* __restrict__ out_counts,
    uint32_t* __restrict__ out_accepted,
    int B,
    int W,
    int vocab_size,
    bool block_verification,
    const BlockTopKHeader* __restrict__ p_headers,
    const TopKCand* __restrict__ p_cands,
    int Gp,
    StopTokenSet stop_eos = {}
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const GpuSamplingParams sp = seq_params[b];
    const size_t stride_rows = static_cast<size_t>(W + 1);
    const size_t row_base = static_cast<size_t>(b) * stride_rows;
    const size_t draft_base = static_cast<size_t>(b) * static_cast<size_t>(W);

    __shared__ int s_acc;
    __shared__ double s_res_scale;
    __shared__ uint32_t s_done_tok;
    __shared__ int s_need_residual;
    __shared__ int s_eos_cut;

    if (threadIdx.x == 0) {
        int acc = 0;
        double residual_scale = 1.0;
        uint32_t done_tok = 0u;
        int need_residual = 0;

        if (is_greedy_temperature(sp.temperature)) {
            for (int e = 0; e < W; ++e) {
                if (row_states[row_base + e].greedy_tok == draft_tokens[draft_base + e]) {
                    ++acc;
                } else {
                    break;
                }
            }
            done_tok = row_states[row_base + acc].greedy_tok;
        } else if (!block_verification) {
            // Mode 1: Exact token-wise lossless rejection sampling.
            for (int e = 0; e < W; ++e) {
                const SparseVerifyRowState& rs = row_states[row_base + e];
                if (!rs.valid_dist) {
                    if (rs.greedy_tok == draft_tokens[draft_base + e]) {
                        ++acc;
                        continue;
                    }
                    break;
                }
                const double u = philox_uniform_f64_pair_domain(
                    sp.seed, sp.step, SPARSE_RNG_DOMAIN_ACCEPT | static_cast<uint32_t>(e)).u0;
                if (rs.q_draft > 0.0 && u * rs.q_draft < rs.p_draft) {
                    ++acc;
                } else {
                    break;
                }
            }
            if (acc == W) {
                done_tok = row_states[row_base + W].greedy_tok;
            } else if (!row_states[row_base + acc].valid_dist) {
                done_tok = row_states[row_base + acc].greedy_tok;
            } else {
                need_residual = 1;
            }
        } else {
            // Mode 2: Exact lossless Block Verification (Sun et al., ICLR 2025, Algorithm 2).
            double r_prefix[SPARSE_VERIFY_MAX_W + 1];
            r_prefix[0] = 1.0;
            for (int e = 0; e < W; ++e) {
                const SparseVerifyRowState& rs = row_states[row_base + e];
                if (rs.valid_dist && rs.q_draft > 0.0 && r_prefix[e] > 0.0) {
                    const double ratio = r_prefix[e] * (rs.p_draft / rs.q_draft);
                    r_prefix[e + 1] = (ratio < 1.0) ? ratio : 1.0;
                } else {
                    r_prefix[e + 1] = 0.0;
                }
            }

            for (int step = W; step >= 1; --step) {
                const double rp = r_prefix[step];
                if (!(rp > 0.0)) continue;
                const double coin = philox_uniform_f64_pair_domain(
                    sp.seed, sp.step, SPARSE_RNG_DOMAIN_ACCEPT | static_cast<uint32_t>(step - 1)).u0;
                // Exact upper-bound short-circuit: h_step <= r_prefix[step].
                if (!(coin < rp)) continue;

                double accept_prob = rp;
                if (step < W && rp < 1.0) {
                    const SparseVerifyRowState& next_rs = row_states[row_base + step];
                    if (next_rs.valid_dist) {
                        // Sparse support identity:
                        //   M_step = sum_x max(rp * p_step(x) - q_step(x), 0)
                        //          = rp - sum_{j in supp(q_step)} min(rp * p_step(c_j), q_step(c_j))
                        double overlap = 0.0;
                        for (uint32_t j = 0u; j < next_rs.num_cands; ++j) {
                            const double sp_j = rp * next_rs.p_cands[j];
                            const double q_j = next_rs.q_cands[j];
                            overlap += (sp_j < q_j) ? sp_j : q_j;
                        }
                        double residual_mass = rp - overlap;
                        if (residual_mass < 0.0) residual_mass = 0.0;
                        const double denom = residual_mass + (1.0 - rp);
                        accept_prob = (denom > 0.0) ? (residual_mass / denom) : 0.0;
                    }
                }
                if (coin < accept_prob) {
                    acc = step;
                    residual_scale = rp;
                    break;
                }
            }

            if (acc == W) {
                done_tok = row_states[row_base + W].greedy_tok;
            } else if (!row_states[row_base + acc].valid_dist) {
                done_tok = row_states[row_base + acc].greedy_tok;
            } else {
                need_residual = 1;
            }
        }

        int eos_cut = -1;
        if (stop_eos.count > 0u) {
            for (int k = 0; k < acc; ++k) {
                if (stop_eos.contains(draft_tokens[draft_base + k])) {
                    eos_cut = k;
                    need_residual = 0;
                    break;
                }
            }
        }

        s_acc = acc;
        s_res_scale = residual_scale;
        s_done_tok = done_tok;
        s_need_residual = need_residual;
        s_eos_cut = eos_cut;
    }
    __syncthreads();

    if (s_need_residual != 0) {
        const int acc = s_acc;
        const double res_scale = s_res_scale;
        const size_t r = row_base + static_cast<size_t>(acc);
        const SparseVerifyRowState& rs = row_states[r];
        const T* t_row = target_logits + r * static_cast<size_t>(vocab_size);
        const double u_final = philox_uniform_f64_pair_domain(
            sp.seed, sp.step, SPARSE_RNG_DOMAIN_FINAL).u0;

        __shared__ uint32_t s_q_ids[SPARSE_VERIFY_MAX_K];
        __shared__ double s_q_vals[SPARSE_VERIFY_MAX_K];
        const uint32_t num_cands = rs.num_cands;
        if (threadIdx.x < num_cands) {
            s_q_ids[threadIdx.x] = rs.cand_ids[threadIdx.x];
            s_q_vals[threadIdx.x] = rs.q_cands[threadIdx.x];
        }
        __syncthreads();

        __shared__ float s_vals[256];
        __shared__ uint32_t s_idxs[256];
        __shared__ uint32_t s_hist[256];
        __shared__ double s_dsum[256];
        __shared__ double s_p_dsum[256];
        __shared__ uint32_t s_meta[8];
        __shared__ double s_dmeta[4];
        __shared__ TopKCand s_cands_p[FAST_CAND_CAP];
        __shared__ double s_probs_p[FAST_CAND_CAP];
        __shared__ uint32_t s_chunk_mask[8];
        __shared__ int s_fallback_p;

        if (rs.p_fast != 0u) {
            int p_cnt = 0;
            if constexpr (USE_STAGE1) {
                p_cnt = merge_stage1_topk(
                    p_headers + r * static_cast<size_t>(Gp),
                    p_cands + r * static_cast<size_t>(Gp) * FAST_TOPK_MAX,
                    Gp, sp.top_k, vocab_size, false, s_vals, s_idxs, s_hist, s_meta, s_cands_p);
            } else {
                p_cnt = extract_block_topk_cands<T>(t_row, vocab_size, sp.top_k, s_hist, s_meta, s_cands_p);
            }
            const int p_kept = (p_cnt > 0) ? finalize_candidate_dist<T>(s_cands_p, s_probs_p, p_cnt, sp, s_meta) : 0;
            if (p_kept > 0) {
                const double orig_p = (threadIdx.x < static_cast<unsigned>(p_kept)) ? s_probs_p[threadIdx.x] : 0.0;
                if (threadIdx.x < static_cast<unsigned>(p_kept)) {
                    const uint32_t tok = s_cands_p[threadIdx.x].idx;
                    double qx = 0.0;
                    for (uint32_t j = 0u; j < num_cands; ++j) {
                        if (s_q_ids[j] == tok) { qx = s_q_vals[j]; break; }
                    }
                    const double diff = res_scale * orig_p - qx;
                    s_probs_p[threadIdx.x] = (diff > 0.0) ? diff : 0.0;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    double total_res = 0.0;
                    for (int i = 0; i < p_kept; ++i) total_res += s_probs_p[i];
                    if (total_res > 0.0 && isfinite(total_res)) {
                        s_done_tok = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, u_final);
                        s_fallback_p = 0;
                    } else {
                        s_fallback_p = 1;
                    }
                }
                __syncthreads();
                if (s_fallback_p != 0) {
                    if (threadIdx.x < static_cast<unsigned>(p_kept)) s_probs_p[threadIdx.x] = orig_p;
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        s_done_tok = sample_from_candidates_t0(s_cands_p, s_probs_p, p_kept, u_final);
                    }
                }
            } else if (threadIdx.x == 0) {
                s_done_tok = rs.greedy_tok;
            }
        } else {
            // General FilteredDistState residual sampling: single coalesced warp-per-chunk pass
            // reusing saved `rs.dist_p` (no radix histogram recomputation).
            const FilteredDistState dist_p = rs.dist_p;
            const int chunk = (vocab_size + 255) / 256;
            const int warp_id = static_cast<int>(threadIdx.x) >> 5;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const double temp_p = static_cast<double>(sp.temperature);
            const double inv_total_p = 1.0 / dist_p.total_mass;
            const double scale_p = res_scale * inv_total_p;
            const float max_p_f = static_cast<float>(dist_p.max_logit);
            const float inv_temp_p = 1.0f / static_cast<float>(temp_p);
            const bool tiny_pos_p = !isfinite(inv_temp_p);
            const uint16_t min_nz_ord_p = compute_min_nz_ord<T>(max_p_f, static_cast<float>(temp_p), tiny_pos_p);

            if (threadIdx.x < 8u) s_chunk_mask[threadIdx.x] = 0u;
            __syncthreads();
            if (threadIdx.x < num_cands) {
                int c = static_cast<int>(s_q_ids[threadIdx.x]) / chunk;
                atomicOr(&s_chunk_mask[c >> 5], 1u << (c & 31));
            }
            __syncthreads();

            for (int c = warp_id; c < 256; c += 8) {
                const int c_start = c * chunk;
                const int c_end = min(c_start + chunk, vocab_size);
                const bool has_q = ((s_chunk_mask[c >> 5] >> (c & 31)) & 1u) != 0u;
                double cmass_p = 0.0;
                double cmass_res = 0.0;
                for (int i = c_start + lane; i < c_end; i += 32) {
                    const uint16_t ord_p = to_ordered(t_row[i]);
                    if (ord_p >= min_nz_ord_p && dist_keeps(ord_p, static_cast<uint32_t>(i), dist_p)) {
                        const double wp = static_cast<double>(
                            eval_logit_weight_f32(ordered_to_float<T>(ord_p), max_p_f, inv_temp_p, tiny_pos_p));
                        cmass_p += wp;
                        if (has_q && wp > 0.0) {
                            double qx = 0.0;
                            const uint32_t tok = static_cast<uint32_t>(i);
                            for (uint32_t j = 0u; j < num_cands; ++j) {
                                if (s_q_ids[j] == tok) { qx = s_q_vals[j]; break; }
                            }
                            const double diff = wp * scale_p - qx;
                            if (diff > 0.0) cmass_res += diff;
                        }
                    }
                }
                cmass_p = warp_reduce_sum_f64(cmass_p);
                cmass_res = has_q ? warp_reduce_sum_f64(cmass_res) : (cmass_p * scale_p);
                if (lane == 0) {
                    s_p_dsum[c] = cmass_p;
                    s_dsum[c] = cmass_res;
                }
            }
            __syncthreads();

            if (threadIdx.x == 0) {
                double tot_res = 0.0;
                for (int t = 0; t < 256; ++t) tot_res += s_dsum[t];
                s_dmeta[3] = tot_res;
            }
            __syncthreads();

            const double total_res = s_dmeta[3];
            __syncthreads();
            if (!(total_res > 0.0) || !isfinite(total_res)) {
                // Degenerate residual mass <= 0 due to FP rounding: fall back cleanly to p_c(x).
                uint32_t picked = sample_from_dist_dsum_t0<T>(
                    t_row, vocab_size, dist_p, temp_p, u_final, dist_p.total_mass,
                    UINT32_MAX, s_p_dsum, s_meta, s_dmeta);
                if (threadIdx.x == 0) s_done_tok = picked;
            } else {
                select_chunk_from_dsum(u_final, total_res, s_dsum, s_meta, s_dmeta);
                if (threadIdx.x == 0) {
                    const int win_c = static_cast<int>(s_meta[5]);
                    const int c_start = win_c * chunk;
                    const int c_end = min(c_start + chunk, vocab_size);
                    const bool has_q = ((s_chunk_mask[win_c >> 5] >> (win_c & 31)) & 1u) != 0u;
                    const double rem = s_dmeta[2];
                    double acc_mass = 0.0;
                    uint32_t picked = dist_p.fallback_id;
                    for (int i = c_start; i < c_end; ++i) {
                        const uint16_t ord_p = to_ordered(t_row[i]);
                        if (ord_p >= min_nz_ord_p && dist_keeps(ord_p, static_cast<uint32_t>(i), dist_p)) {
                            const double wp = static_cast<double>(
                                eval_logit_weight_f32(ordered_to_float<T>(ord_p), max_p_f, inv_temp_p, tiny_pos_p));
                            if (wp > 0.0) {
                                double rmass = wp * scale_p;
                                if (has_q) {
                                    double qx = 0.0;
                                    const uint32_t tok = static_cast<uint32_t>(i);
                                    for (uint32_t j = 0u; j < num_cands; ++j) {
                                        if (s_q_ids[j] == tok) { qx = s_q_vals[j]; break; }
                                    }
                                    rmass = (rmass > qx) ? (rmass - qx) : 0.0;
                                }
                                if (rmass > 0.0) {
                                    picked = static_cast<uint32_t>(i);
                                    acc_mass += rmass;
                                    if (acc_mass > rem) break;
                                }
                            }
                        }
                    }
                    s_done_tok = picked;
                }
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const int acc = s_acc;
        const int eos_cut = s_eos_cut;
        uint32_t A = 0u;
        if (eos_cut >= 0) {
            for (int k = 0; k <= eos_cut; ++k) {
                out_tokens[row_base + k] = draft_tokens[draft_base + k];
            }
            A = static_cast<uint32_t>(eos_cut + 1);
        } else {
            for (int k = 0; k < acc; ++k) {
                out_tokens[row_base + k] = draft_tokens[draft_base + k];
            }
            out_tokens[row_base + acc] = s_done_tok;
            A = static_cast<uint32_t>(acc + 1);
        }
        for (uint32_t k = A; k <= static_cast<uint32_t>(W); ++k) {
            out_tokens[row_base + k] = 0u;
        }
        out_counts[b] = A;
        if (out_accepted) out_accepted[b] = A - 1u;
    }
}

// Host launcher for the 16-Sparse Lossless Rejection / Block Verifier (CUDA-Graph-capturable).
// Callers must pass the exact normalized proposal probabilities `q_rows` from which `draft_tokens`
// were sampled, and distinct `seq_slots` per sequence when penalties are enabled (with anchor
// tokens already counted in `gen_counts_pool`). Advance `seq_params[b].step += out_counts[b]`
// between rounds for strictly disjoint Philox streams across arbitrary W and A >= 1.
template<class T>
inline cudaError_t launch_sparse_draft_verify(
    cudaStream_t stream,
    T* target_logits,                         // [B * (W + 1), vocab_size] (modified in-place iff penalties active)
    const GpuSamplingParams* seq_params,      // [B]
    const uint32_t* draft_tokens,             // [B * W]
    const uint32_t* candidate_ids,            // [B * W * K]
    const float* q_rows,                      // [B * W * K]
    uint32_t* out_tokens,                     // [B * (W + 1)]
    uint32_t* out_counts,                     // [B] (1 .. W + 1)
    uint32_t* out_accepted,                   // [B] optional (0 .. W)
    int B,
    int W,
    int K,
    int vocab_size,
    bool block_verification,
    const SparseVerifyWorkspaceView* sv_ws,
    const SamplingWorkspaceView* p_ws = nullptr,
    uint32_t* gen_counts_pool = nullptr,
    uint32_t* prompt_seen_pool = nullptr,
    const int32_t* seq_slots = nullptr,
    int mask_words = 0,
    const uint32_t* anchor_tokens = nullptr,
    StopTokenSet stop_eos = {}
) {
    if (B <= 0) return cudaSuccess;
    if (W < 0 || W > SPARSE_VERIFY_MAX_W || K <= 0 || K > SPARSE_VERIFY_MAX_K || vocab_size <= 0) {
        return cudaErrorInvalidValue;
    }
    const int total_rows = B * (W + 1);
    if (!sv_ws || !sv_ws->row_states || sv_ws->max_rows < total_rows) {
        return cudaErrorInvalidValue;
    }

    const bool use_penalties = (gen_counts_pool != nullptr && prompt_seen_pool != nullptr &&
                                seq_slots != nullptr && mask_words > 0);
    if (use_penalties) {
        const int blocks_x = (vocab_size + 1023) / 1024;
        apply_penalties_sparse_verify_kernel<T><<<dim3(blocks_x, total_rows), 256, 0, stream>>>(
            target_logits, seq_params, gen_counts_pool, prompt_seen_pool, seq_slots,
            draft_tokens, B, W, vocab_size, mask_words);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
    }

    const int Gp = (p_ws && p_ws->headers && p_ws->cands && total_rows <= p_ws->max_rows)
        ? choose_sampling_groups(total_rows, vocab_size, p_ws->max_groups) : 1;
    if (Gp > 1) {
        topk_multism_stage1_kernel<T><<<dim3(Gp, total_rows), 256, 0, stream>>>(
            target_logits, seq_params, p_ws->headers, p_ws->cands, total_rows, vocab_size, Gp, W + 1);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
        sparse_verify_row_stats_kernel<T, true><<<total_rows, 256, 0, stream>>>(
            target_logits, seq_params, draft_tokens, candidate_ids, q_rows,
            sv_ws->row_states, B, W, K, vocab_size, p_ws->headers, p_ws->cands, Gp);
        rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
        sparse_verify_decide_and_sample_kernel<T, true><<<B, 256, 0, stream>>>(
            target_logits, seq_params, draft_tokens, sv_ws->row_states,
            out_tokens, out_counts, out_accepted, B, W, vocab_size, block_verification,
            p_ws->headers, p_ws->cands, Gp, stop_eos);
        rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
    } else {
        sparse_verify_row_stats_kernel<T, false><<<total_rows, 256, 0, stream>>>(
            target_logits, seq_params, draft_tokens, candidate_ids, q_rows,
            sv_ws->row_states, B, W, K, vocab_size, nullptr, nullptr, 0);
        cudaError_t rc = cudaGetLastError();
        if (rc != cudaSuccess) return rc;
        sparse_verify_decide_and_sample_kernel<T, false><<<B, 256, 0, stream>>>(
            target_logits, seq_params, draft_tokens, sv_ws->row_states,
            out_tokens, out_counts, out_accepted, B, W, vocab_size, block_verification,
            nullptr, nullptr, 0, stop_eos);
        cudaError_t rc2 = cudaGetLastError();
        if (rc2 != cudaSuccess) return rc2;
    }

    if (use_penalties) {
        penalty_commit_sparse_verify_kernel<<<B, 1, 0, stream>>>(
            out_tokens, out_counts, anchor_tokens, seq_slots,
            gen_counts_pool, prompt_seen_pool, B, W, vocab_size, mask_words);
        return cudaGetLastError();
    }
    return cudaSuccess;
}
