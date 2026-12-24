#pragma once

namespace qwen4_ngram {

static constexpr int LOOKBACK = 32;
static constexpr int MAX_DRAFTS = 4;
static constexpr int BASE_THRESHOLD = 6;
static constexpr int STREAK_THRESHOLD = 3;
static constexpr int64_t MAX_SEARCH_WINDOW = 32768;
static constexpr uint8_t MAX_COOLDOWN = 4;

struct alignas(8) SeqState {
    uint8_t last_was_ngram; // 1 if current round proposed via n-gram lookup
    uint8_t streak;         // 1 if previous n-gram round achieved strong acceptance
    uint8_t cooldown;       // MTP rounds to wait after a zero-draft n-gram miss
    uint8_t miss_count;     // consecutive zero-draft n-gram misses
    uint8_t _pad[4];
};

// Records explicit step tokens into physical-slot GPU history.
__global__ void record_step_history_kernel(
    const uint32_t* __restrict__ tokens,
    const int32_t* __restrict__ slots,
    int T,
    uint32_t* __restrict__ history
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T) return;
    history[static_cast<size_t>(slots[i])] = tokens[i];
}

#if CUDART_VERSION >= 12080

// Records the round anchor into physical-slot history, searches recent history for
// an unambiguous longest suffix match (newest on tie), and either fills `drafts`
// proposals (conditional arm 1: KV-only MTP anchor) or falls back to MTP (arm 0).
__global__ void propose_kernel(
    cudaGraphConditionalHandle handle,
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens,
    const uint32_t* __restrict__ verify_positions,
    const int32_t* __restrict__ seq_slot_ptr,
    const uint8_t* __restrict__ ngram_reset_ptr,
    SeqState* __restrict__ seq_states,
    uint32_t* __restrict__ draft_tokens,
    int block_size,
    int drafts
) {
    const int lane = threadIdx.x;
    const int64_t last = static_cast<int64_t>(verify_positions[0]);
    const uint32_t anchor = verify_tokens[0];
    const int seq_slot = seq_slot_ptr[0];

    __shared__ uint32_t sh_suffix[LOOKBACK];
    __shared__ uint32_t sh_prop[MAX_DRAFTS];
    __shared__ int sh_threshold;
    __shared__ int sh_skip;
    __shared__ unsigned long long sh_match;
    __shared__ unsigned int sh_ambiguous;

    if (lane == 0) {
        history[static_cast<size_t>(verify_slots[0])] = anchor;
        SeqState st = seq_states[seq_slot];
        if (ngram_reset_ptr[0]) {
            st.last_was_ngram = 0;
            st.streak = 0;
            st.cooldown = 0;
            st.miss_count = 0;
        }
        if (st.cooldown > 0) {
            st.cooldown -= 1;
            st.last_was_ngram = 0;
            seq_states[seq_slot] = st;
            sh_skip = 1;
        } else {
            seq_states[seq_slot] = st;
            sh_skip = 0;
            sh_threshold = st.streak ? STREAK_THRESHOLD : BASE_THRESHOLD;
        }
        sh_match = 0ULL;
        sh_ambiguous = 0U;
    }
    __syncthreads();

    if (sh_skip) {
        if (lane == 0) {
            cudaGraphSetConditional(handle, 0);
        }
        return;
    }

    const int64_t bs = static_cast<int64_t>(block_size);
    auto at = [&](int64_t p) -> uint32_t {
        size_t blk = static_cast<size_t>(block_table[p / bs]);
        return history[blk * static_cast<size_t>(block_size) + static_cast<size_t>(p % bs)];
    };

    const int threshold = sh_threshold;
    if (last < threshold) {
        if (lane == 0) {
            seq_states[seq_slot].last_was_ngram = 0;
            cudaGraphSetConditional(handle, 0);
        }
        return;
    }

    const int max_len = (last + 1 < LOOKBACK) ? static_cast<int>(last + 1) : LOOKBACK;
    if (lane < max_len) {
        sh_suffix[lane] = (lane == 0) ? anchor : at(last - lane);
    }
    __syncthreads();

    const int64_t min_end = (last > MAX_SEARCH_WINDOW) ? (last - MAX_SEARCH_WINDOW) : 0;
    const int64_t start_end = (min_end > threshold - 1) ? min_end : static_cast<int64_t>(threshold - 1);

    // Pass 1: scan backward so the first match of a given length per thread is newest.
    unsigned long long best = 0ULL;
    int best_size_local = threshold - 1;
    const uint32_t prev1 = sh_suffix[1];
    for (int64_t end = last - 1 - static_cast<int64_t>(lane); end >= start_end; end -= blockDim.x) {
        if (end < best_size_local) break;
        if (at(end) != anchor) continue;
        if (at(end - 1) != prev1) continue;
        if (best_size_local >= threshold && at(end - best_size_local) != sh_suffix[best_size_local]) continue;
        int size = 2;
        while (size < max_len && size <= end && at(end - size) == sh_suffix[size]) {
            ++size;
        }
        if (size > best_size_local) {
            best_size_local = size;
            best = (static_cast<unsigned long long>(size) << 32) |
                   static_cast<unsigned long long>(static_cast<uint32_t>(end));
            if (size == max_len) break;
        }
    }

    if (best != 0ULL) {
        atomicMax(&sh_match, best);
    }
    __syncthreads();

    const unsigned long long match = sh_match;
    if (match == 0ULL) {
        if (lane == 0) {
            seq_states[seq_slot].last_was_ngram = 0;
            cudaGraphSetConditional(handle, 0);
        }
        return;
    }

    const int best_size = static_cast<int>(match >> 32);
    const int64_t best_end = static_cast<int64_t>(static_cast<uint32_t>(match));
    const int64_t period = last - best_end;
    if (lane < drafts) {
        int64_t src_pos = best_end + 1 + (static_cast<int64_t>(lane) % period);
        sh_prop[lane] = at(src_pos);
    }
    __syncthreads();

    // Pass 2: unless the full lookback matched, reject if an earlier maximal-length
    // match disagrees on the proposed continuation (e.g., repeated structured records).
    if (best_size < LOOKBACK) {
        const int64_t p2_start = (min_end > best_size - 1) ? min_end : static_cast<int64_t>(best_size - 1);
        for (int64_t end = best_end - 1 - static_cast<int64_t>(lane); end >= p2_start; end -= blockDim.x) {
            if (atomicAdd(&sh_ambiguous, 0U) != 0U) break;
            if (at(end) != anchor) continue;
            if (at(end - 1) != prev1) continue;
            int size = 2;
            while (size < best_size && at(end - size) == sh_suffix[size]) {
                ++size;
            }
            if (size == best_size) {
                const int64_t alt_period = last - end;
                for (int k = 0; k < drafts; ++k) {
                    if (at(end + 1 + (static_cast<int64_t>(k) % alt_period)) != sh_prop[k]) {
                        atomicOr(&sh_ambiguous, 1U);
                        break;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (sh_ambiguous != 0U) {
        if (lane == 0) {
            seq_states[seq_slot].last_was_ngram = 0;
            cudaGraphSetConditional(handle, 0);
        }
        return;
    }

    if (lane < drafts) {
        draft_tokens[lane] = sh_prop[lane];
    }
    if (lane == 0) {
        seq_states[seq_slot].last_was_ngram = 1;
        cudaGraphSetConditional(handle, 1);
    }
}

// Commits accepted draft tokens (positions L+1 .. L+A-1) into physical-slot
// history and updates per-sequence streak and backoff state for the next round.
__global__ void commit_kernel(
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ result_buf,
    const int32_t* __restrict__ seq_slot_ptr,
    SeqState* __restrict__ seq_states,
    int drafts
) {
    const int A = static_cast<int>(result_buf[0]);
    for (int i = 1; i < A; ++i) {
        history[static_cast<size_t>(verify_slots[i])] = result_buf[i];
    }
    const int seq_slot = seq_slot_ptr[0];
    SeqState st = seq_states[seq_slot];
    if (st.last_was_ngram) {
        if (A >= 2 && A >= drafts) {
            st.streak = 1;
            st.miss_count = 0;
            st.cooldown = 0;
        } else if (A == 1) {
            st.streak = 0;
            if (st.miss_count < 3) st.miss_count += 1;
            st.cooldown = (st.miss_count == 1) ? 1 : ((st.miss_count == 2) ? 2 : MAX_COOLDOWN);
        } else {
            st.streak = 0;
            st.miss_count = 0;
            st.cooldown = 0;
        }
    } else {
        st.streak = 0;
    }
    st.last_was_ngram = 0;
    seq_states[seq_slot] = st;
}

#endif // CUDART_VERSION >= 12080

} // namespace qwen4_ngram
