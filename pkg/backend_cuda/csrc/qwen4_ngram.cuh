#pragma once

#if CUDART_VERSION >= 12080
namespace qwen4_ngram {

__global__ void record_step_history_kernel(
    const uint32_t* __restrict__ tokens, const int32_t* __restrict__ slots,
    int rows, uint32_t* __restrict__ history
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) history[slots[i]] = tokens[i];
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
    __device__ uint32_t match(int64_t last, uint32_t anchor, int suffix_len, int window) const {
        if (last < suffix_len) return 0;
        const int tid = threadIdx.x;
        __shared__ uint32_t suffix[PERFUSE_CUDA_MTP_MAX_SUFFIX];
        __shared__ uint32_t latest;
        if (tid == 0) latest = 0;
        if (tid < suffix_len) suffix[tid] = tid == 0 ? anchor : at(last - tid);
        __syncthreads();

        const int64_t start = last - window > suffix_len - 1 ? last - window : suffix_len - 1;
        for (int64_t end = last - 1 - tid; end >= start; end -= blockDim.x) {
            if (at(end) != anchor) continue;
            int n = 1;
            while (n < suffix_len && at(end - n) == suffix[n]) ++n;
            if (n == suffix_len) {
                atomicMax(&latest, static_cast<uint32_t>(end + 1));
                break;
            }
        }
        __syncthreads();
        return latest ? static_cast<uint32_t>(last + 1 - latest) : 0;
    }
};

// A wide round reuses the match found at the previous commit. The target
// verifies every proposal, including copies that overlap the current suffix.
__global__ void propose_kernel(
    cudaGraphConditionalHandle handle, uint32_t* __restrict__ history,
    const int32_t* __restrict__ block_table, const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens, const uint32_t* __restrict__ verify_positions,
    uint32_t* __restrict__ draft_tokens, int block_size, int drafts, int suffix_len, int window,
    const uint32_t* known_period
) {
    const int tid = threadIdx.x;
    const int64_t last = verify_positions[0];
    const uint32_t anchor = verify_tokens[0];
    const History h{history, block_table, block_size};
    const uint32_t period = known_period ? *known_period : h.match(last, anchor, suffix_len, window);
    if (tid == 0) {
        history[verify_slots[0]] = anchor;
        if (!known_period) cudaGraphSetConditional(handle, period != 0);
    }
    if (period && tid < drafts) {
        const int64_t src = last + 1 - period + tid % period;
        draft_tokens[tid] = src == last ? anchor : h.at(src);
    }
}

// The correction or bonus becomes the next anchor and has no KV entry yet.
// Return the next match with the accepted tokens, without another host wait.
__global__ void commit_kernel(
    uint32_t* __restrict__ history, const int32_t* __restrict__ slots, uint32_t* __restrict__ result,
    const int32_t* __restrict__ block_table, const uint32_t* __restrict__ positions,
    int block_size, int suffix_len, int window, int rows
) {
    const uint32_t count = result[0];
    const uint32_t i = threadIdx.x + 1;
    if (i < count) history[slots[i]] = result[i];
    if (!suffix_len) return;
    __syncthreads();
    const History h{history, block_table, block_size};
    const auto period = h.match(int64_t(positions[0]) + count, result[count], suffix_len, window);
    if (threadIdx.x == 0) result[rows + 1] = period;
}

} // namespace qwen4_ngram
#endif
