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

// Look for an exact copy of the current suffix. Prefer the latest match, even
// when it overlaps the suffix itself. The target model still checks every token.
__global__ void propose_kernel(
    cudaGraphConditionalHandle handle,
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens,
    const uint32_t* __restrict__ verify_positions,
    uint32_t* __restrict__ draft_tokens,
    int block_size, int drafts, int suffix_len, int window
) {
    const int tid = threadIdx.x;
    const int64_t last = verify_positions[0];
    const uint32_t anchor = verify_tokens[0];
    __shared__ uint32_t suffix[PERFUSE_CUDA_MTP_MAX_SUFFIX];
    // Store end + 1 so even a single-token match at position zero is a hit.
    __shared__ uint32_t latest;
    if (tid == 0) {
        history[verify_slots[0]] = anchor;
        latest = 0;
    }
    if (last < suffix_len) {
        if (tid == 0) cudaGraphSetConditional(handle, 0);
        return;
    }
    auto at = [&](int64_t pos) {
        const size_t page = block_table[pos / block_size];
        return history[page * block_size + pos % block_size];
    };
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
    if (latest && tid < drafts) {
        const int64_t period = last + 1 - latest;
        draft_tokens[tid] = at(latest + tid % period);
    }
    if (tid == 0) cudaGraphSetConditional(handle, latest != 0);
}

// The correction or bonus token becomes the next anchor and has no KV entry yet.
__global__ void commit_kernel(
    uint32_t* __restrict__ history, const int32_t* __restrict__ slots,
    const uint32_t* __restrict__ result
) {
    for (uint32_t i = 1; i < result[0]; ++i) history[slots[i]] = result[i];
}

} // namespace qwen4_ngram
#endif
