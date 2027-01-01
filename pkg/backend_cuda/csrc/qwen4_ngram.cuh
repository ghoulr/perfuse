#pragma once

#if CUDART_VERSION >= 12080
namespace qwen4_ngram {

static constexpr uint32_t INVALID_TOKEN = UINT32_MAX;

__global__ void record_step_history_kernel(
    const uint32_t* __restrict__ tokens, const int32_t* __restrict__ slots,
    int rows, uint32_t* __restrict__ history,
    const uint32_t* __restrict__ prev_tokens = nullptr,
    const uint8_t* __restrict__ skip_mask = nullptr
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    if (skip_mask && skip_mask[i]) {
        history[slots[i]] = INVALID_TOKEN;
        return;
    }
    int32_t id = static_cast<int32_t>(tokens[i]);
    uint32_t tok = (id < 0 && prev_tokens) ? prev_tokens[~id] : static_cast<uint32_t>(id);
    history[slots[i]] = tok;
}

struct History {
    const uint32_t* tokens;
    const int32_t* block_table;
    int block_size;

    __device__ uint32_t at(int64_t pos) const {
        const size_t page = block_table[pos / block_size];
        return tokens[page * block_size + pos % block_size];
    }

    // The anchor may be just beyond the last allocated page. Only read older tokens.
    // Never match across INVALID_TOKEN (image placeholder slots), and ensure proposed
    // continuation tokens contain no INVALID_TOKEN when check_drafts > 0.
    __device__ uint32_t match(int64_t last, uint32_t anchor, int suffix_len, int window,
                              int check_drafts = 0) const {
        if (last < suffix_len || anchor == INVALID_TOKEN) return 0;
        const int tid = threadIdx.x;
        __shared__ uint32_t suffix[PERFUSE_CUDA_MTP_MAX_SUFFIX];
        __shared__ uint32_t latest;
        __shared__ uint32_t suffix_invalid;
        if (tid == 0) {
            latest = 0;
            suffix_invalid = 0;
        }
        __syncthreads();
        if (tid < suffix_len) {
            uint32_t v = tid == 0 ? anchor : at(last - tid);
            suffix[tid] = v;
            if (v == INVALID_TOKEN) atomicOr(&suffix_invalid, 1u);
        }
        __syncthreads();
        if (suffix_invalid) return 0;

        const int64_t start = last - window > suffix_len - 1 ? last - window : suffix_len - 1;
        for (int64_t end = last - 1 - tid; end >= start; end -= blockDim.x) {
            if (at(end) != anchor) continue;
            int n = 1;
            while (n < suffix_len && at(end - n) == suffix[n]) ++n;
            if (n == suffix_len) {
                bool valid_cont = true;
                if (check_drafts > 0) {
                    const int64_t period = last - end;
                    for (int j = 0; j < check_drafts; ++j) {
                        const int64_t src = end + 1 + (j % period);
                        if (src != last && at(src) == INVALID_TOKEN) {
                            valid_cont = false;
                            break;
                        }
                    }
                }
                if (valid_cont) {
                    atomicMax(&latest, static_cast<uint32_t>(end + 1));
                    break;
                }
            }
        }
        __syncthreads();
        return latest ? static_cast<uint32_t>(last + 1 - latest) : 0;
    }
};

// A wide round reuses the match found at the previous commit. The target
// verifies every proposal, including copies that overlap the current suffix.
// `kv_positions[0]` is the logical KV index of the anchor (distinct from MRoPE
// position on post-image decode sequences).
__global__ void propose_kernel(
    cudaGraphConditionalHandle handle, uint32_t* __restrict__ history,
    const int32_t* __restrict__ block_table, const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens, const uint32_t* __restrict__ kv_positions,
    uint32_t* __restrict__ draft_tokens, int block_size, int drafts, int suffix_len, int window,
    const uint32_t* known_period, uint8_t* __restrict__ used_suffix_out = nullptr
) {
    const int tid = threadIdx.x;
    const int64_t last = kv_positions[0];
    const uint32_t anchor = verify_tokens[0];
    const History h{history, block_table, block_size};
    const uint32_t period = known_period
        ? *known_period
        : h.match(last, anchor, suffix_len, window, drafts);
    if (tid == 0) {
        history[verify_slots[0]] = anchor;
        if (used_suffix_out) *used_suffix_out = period != 0 ? 1u : 0u;
        if (!known_period) cudaGraphSetConditional(handle, period != 0);
    }
    if (period && tid < drafts) {
        const int64_t src = last + 1 - period + tid % period;
        draft_tokens[tid] = src == last ? anchor : h.at(src);
    }
}

// Batched suffix proposal for B >= 1 sequences (non-graph path).
// Grid: B blocks, Block: 256 threads.
__global__ void propose_batch_kernel(
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ block_offsets,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ kv_positions,
    const uint32_t* __restrict__ draft_offsets,
    const uint32_t* __restrict__ draft_widths,
    const uint8_t* __restrict__ allow_suffix,
    uint32_t* __restrict__ draft_tokens,
    uint8_t* __restrict__ seq_used_suffix,
    int block_size, int suffix_len, int window
) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t qs = query_starts[s];
    const int64_t last = kv_positions[s];
    const uint32_t anchor = verify_tokens[qs];
    const uint32_t drafts = draft_widths[s];
    const uint32_t d_off = draft_offsets[s];

    if (tid == 0) {
        history[verify_slots[qs]] = anchor;
    }
    __syncthreads();

    uint32_t period = 0;
    if (suffix_len > 0 && allow_suffix[s]) {
        const History h{history, block_tables + block_offsets[s], block_size};
        period = h.match(last, anchor, suffix_len, window, static_cast<int>(drafts));
        if (period && tid < static_cast<int>(drafts)) {
            const int64_t src = last + 1 - period + tid % period;
            draft_tokens[d_off + tid] = src == last ? anchor : h.at(src);
        }
    }
    if (tid == 0) {
        seq_used_suffix[s] = period != 0 ? 1u : 0u;
    }
}

// The correction or bonus becomes the next anchor and has no KV entry yet.
// Return the next match with the accepted tokens, without another host wait.
__global__ void commit_kernel(
    uint32_t* __restrict__ history, const int32_t* __restrict__ slots, uint32_t* __restrict__ result,
    const int32_t* __restrict__ block_table, const uint32_t* __restrict__ kv_positions,
    int block_size, int suffix_len, int window, int rows, int next_drafts = 0
) {
    const uint32_t count = result[0];
    const uint32_t i = threadIdx.x + 1;
    if (i < count) history[slots[i]] = result[i];
    if (!suffix_len) return;
    __syncthreads();
    const History h{history, block_table, block_size};
    const int check_drafts = next_drafts > 0 ? next_drafts : (rows > 1 ? rows - 1 : 0);
    const auto period = h.match(int64_t(kv_positions[0]) + count, result[count], suffix_len, window,
                                check_drafts);
    if (threadIdx.x == 0) result[rows + 1] = period;
}

// MTP writes anchors during proposal. DFlash2 must also write them here on non-suffix rounds.
template <bool WriteAnchor = false>
__global__ void commit_batch_kernel(
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ kv_positions,
    const uint32_t* __restrict__ result_tokens,
    const uint32_t* __restrict__ accept_counts,
    const int32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ next_periods,
    int block_size, int suffix_len, int window, int wide_drafts,
    const uint32_t* __restrict__ verify_tokens = nullptr
) {
    const int s = blockIdx.x;
    const uint32_t qs = query_starts[s];
    const uint32_t count = accept_counts[s];
    if (!count) return;
    if constexpr (WriteAnchor) {
        if (!threadIdx.x) history[verify_slots[qs]] = verify_tokens[qs];
    }
    const uint32_t i = threadIdx.x + 1;
    if (i < count) {
        history[verify_slots[qs + i]] = result_tokens[qs + i - 1];
    }
    if (!suffix_len || !next_periods) return;
    __syncthreads();
    const History h{history, block_tables + block_offsets[s], block_size};
    const uint32_t next_anchor = result_tokens[qs + count - 1];
    const uint32_t period = h.match(int64_t(kv_positions[s]) + count, next_anchor,
                                    suffix_len, window, wide_drafts);
    if (threadIdx.x == 0) next_periods[s] = period;
}

} // namespace qwen4_ngram
#endif
