#pragma once

// One verified tree per sequence on the compute stream. The scheduler owns
// all real KV pages and receives exactly one token per requested decode.
namespace speculative {
constexpr int nodes = attention::TreePath::capacity;
constexpr int max_batch = 32, max_rows = 64;
// Leave one extra private page for an unaligned prefix.
constexpr int chain = 96, chain_pages = 1 + chain/16;
constexpr int sample_rows = std::max(max_rows, chain);
static_assert(chain > nodes && chain % 16 == 0 && chain <= 256);
constexpr int partials_per_head = nodes*16;

struct Tree {
    // Pending verified outputs may span several trees.
    int pending, slots[chain];
    int period; // Zero unless the previous proposal was a copy.
    uint32_t tokens[chain];
    int parent[nodes];
    // Only the newest path needs a draft state update.
    int count;
    int selected[chain];
    uint32_t result[chain];
};

// Key the token history by physical slot, just like the KV cache. This
// automatically follows shared prefixes, page reuse and prompt chunking.
__global__ void remember(StepMetadata meta, int rows, const uint32_t* relay, uint32_t* history) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int id = int(meta.tokens[i]);
    history[meta.slots[i]] = id < 0 ? relay[~id] : uint32_t(id);
}

#if CUDART_VERSION >= 12080
// A batch verifies when any queue empties. A single sequence can also
// choose a copy proposal instead of running the learned draft or ordinary decode.
__global__ void route(cudaGraphConditionalHandle handle, Tree* tree, StepMetadata real,
                      uint32_t* short_copy, uint32_t* long_copy, const uint32_t* relay,
                      uint32_t* history, int batch, bool learned) {
    int lane = threadIdx.x;
    if (lane < batch) history[real.slots[lane]] = relay[lane];
    if (batch > 1) {
        int verify = __syncthreads_or(lane < batch && !tree[lane].pending);
        if (!lane) cudaGraphSetConditional(handle, verify);
        return;
    }
    if (tree->pending) {
        if (!lane) cudaGraphSetConditional(handle, 3);
        return;
    }

    // Require a stronger match to switch away from the learned draft.
    // After a successful copy, allow short matches across small edits.
    int threshold = learned && !(tree->period && tree->count > 1) ? 4 : 2;
    int last = int(real.contexts[0])-1;
    __syncthreads();
    auto at = [&](int p) { return history[real.tables[p/16]*16 + p%16]; };
    // Prefer the newest equal-length match and allow periodic continuations.
    constexpr int lookback = 32;
    unsigned long long best = 0;
    for (int end = lane+1; end < last; end += blockDim.x) {
        if (at(end) != relay[0]) continue;
        int size = 1;
        while (size < lookback && size <= end && at(end-size) == at(last-size)) ++size;
        if (size >= threshold) best = max(best, (static_cast<unsigned long long>(size)<<32) | uint32_t(end));
    }
    __shared__ unsigned long long match;
    if (!lane) match = 0;
    __syncthreads();
    if (best) atomicMax(&match, best);
    __syncthreads();
    // Expand only after copying a full page from the same source and
    // matching the entire lookback. Short edits keep the cheaper tree.
    int period = match ? last-int(uint32_t(match)) : 0;
    bool extend = (match >> 32) == lookback && tree->count >= nodes && period == tree->period;
    __syncthreads();
    if (!lane) {
        tree->period = period;
        cudaGraphSetConditional(handle, extend ? 2 : match ? 1 : 0);
    }
    if (match && lane < (extend ? chain : nodes)) {
        auto* proposal = extend ? long_copy : short_copy;
        proposal[lane] = lane ? at(last-period+1+(lane-1)%period) : relay[0];
        if (!extend) tree->parent[lane] = lane-1;
    }
}

// A long continuation has no branches. Reuse ordinary causal prefill
// over a private page table, copying just the unfinished prefix page.
__global__ void prepare_chain(StepMetadata real, StepMetadata check, int scratch, int max_pos,
                              uint4* const* caches, int heads) {
    int lane = threadIdx.x;
    int past = int(real.contexts[0])-1, pages = past/16, tail = past%16;
    if (!blockIdx.x) {
        if (!lane) {
            check.starts[0] = 0;
            check.starts[1] = chain;
            check.contexts[0] = past+chain;
        }
        if (lane < chain) {
            check.positions[lane] = min(max_pos-1, int(real.positions[0])+lane);
            check.indices[lane] = lane;
            check.sampling[lane] = {};
            check.slots[lane] = scratch+tail+lane;
        }
        for (int i = lane; i < pages; i += blockDim.x) check.tables[i] = real.tables[i];
        if (lane < chain_pages) check.tables[pages+lane] = scratch/16+lane;
    }
    if (!tail) return;
    auto* cache = caches[blockIdx.x];
    size_t src = size_t(real.tables[pages])*heads*256, dst = size_t(scratch/16)*heads*256;
    for (int i = lane; i < heads*tail*16; i += blockDim.x) {
        int idx = i/(tail*16)*256 + i%(tail*16);
        cache[dst+idx] = cache[src+idx];
    }
}

__global__ void accept_chain(Tree* tree, StepMetadata check, const uint32_t* verified,
                             const uint32_t* draft_length, int draft_capacity) {
    __shared__ int stop;
    int i = threadIdx.x;
    if (!i) stop = chain;
    __syncthreads();
    if (i+1 < chain && check.tokens[i+1] != verified[i]) atomicMin(&stop, i+1);
    __syncthreads();
    if (!i) tree->count = tree->pending = stop;
    if (i < stop) {
        tree->slots[i] = check.slots[i];
        tree->tokens[i] = tree->result[i] = verified[i];
        tree->selected[i] = i;
    }
    // The regular proposer will process the last page on its next turn.
    // Reuse the target slot map to insert only the earlier accepted rows.
    if (draft_length) {
        int slot = int(*draft_length)-1+i;
        check.slots[i] = i+nodes < stop && slot < draft_capacity ? slot : -1;
    }
}

// Keep a private page per sequence. Its occupied slots hold the pending
// verified prefix. Other slots are available for the next verification.
__global__ void prepare(Tree* trees, StepMetadata real, StepMetadata check, int scratch, int max_pos,
                        attention::TreePath* paths, int width) {
    int seq = blockIdx.x, i = threadIdx.x;
    if (i >= width) return;
    auto* tree = trees+seq;
    int row = seq*width+i;
    auto& path = paths[row];
    int base = scratch+seq*nodes;
    int queued = tree->pending;
    uint32_t free = (1u << nodes)-1;
    for (int j = 0; j < queued; ++j) {
        int slot = tree->slots[j];
        path.slots[j] = slot;
        free &= ~(1u << (slot-base));
    }
    uint32_t mask = ((1u << nodes)-1) ^ free;
    __shared__ int slots[nodes];
    int slot = base+i;
    if (queued) {
        for (int j = 0; j < i; ++j) free &= free-1;
        slot = base+__ffs(free)-1;
    }
    slots[i] = slot;
    __syncwarp((1u << width)-1);
    int count = queued;
    for (int j = i; j >= 0; j = tree->parent[j]) ++count;
    path.length = count;
    check.positions[row] = real.positions[seq] + min(count - 1, max_pos - 1 - int(real.positions[seq]));
    check.slots[row] = slot;
    check.indices[row] = row;
    check.sampling[row] = {};
    for (int j = i; j >= 0; j = tree->parent[j]) {
        mask |= 1u << (slots[j]-base);
        path.slots[--count] = slots[j];
    }
    path.mask = mask;
}

// Append a verified path behind any pending tokens. Leave enough slots for
// the next tree after the current token is delivered to the scheduler.
__global__ void accept(Tree* trees, StepMetadata check, const uint32_t* verified, int width) {
    int seq = blockIdx.x, base = seq*width;
    auto* tree = trees+seq;
    int limit = gridDim.x == 1 ? nodes : nodes-width+1;
    int count = 0, i = 0;
    while (i < width && tree->pending < limit) {
        int row = base+i;
        tree->selected[count] = row;
        tree->result[count++] = verified[row];
        tree->slots[tree->pending] = check.slots[row];
        tree->tokens[tree->pending++] = verified[row];
        int child = i+1;
        while (child < width && (tree->parent[child] != i || check.tokens[base+child] != verified[row])) ++child;
        i = child;
    }
    tree->count = count;
}

__global__ void commit(const Tree* trees, uint4* const* caches, const int32_t* slots, int heads) {
    const auto* tree = trees+blockIdx.y;
    if (!tree->pending) return;
    int front = gridDim.y == 1 ? tree->count-tree->pending : 0;
    int dst = slots[blockIdx.y], source = tree->slots[front];
    auto* cache = caches[blockIdx.x];
    for (int i = threadIdx.x; i < heads*16; i += blockDim.x) {
        size_t src = (size_t(source/16)*heads + i/16)*16 + source%16;
        size_t pos = (size_t(dst/16)*heads + i/16)*16 + dst%16;
        cache[pos*16+i%16] = cache[src*16+i%16];
    }
}

__global__ void advance(Tree* trees, uint32_t* relay) {
    auto* tree = trees+blockIdx.x;
    if (!tree->pending) return;
    int front = gridDim.x == 1 ? tree->count-tree->pending : 0;
    relay[blockIdx.x] = tree->tokens[front];
    --tree->pending;
    if (gridDim.x == 1) return;
    for (int i = 0; i < tree->pending; ++i) {
        tree->slots[i] = tree->slots[i+1];
        tree->tokens[i] = tree->tokens[i+1];
    }
}

template<class F>
void capture(cudaStream_t stream, cudaGraph_t graph, F record, cudaGraphNode_t* after = nullptr) {
    check_cuda(cudaStreamBeginCaptureToGraph(stream, graph, after, nullptr, after ? 1 : 0,
                                              cudaStreamCaptureModeThreadLocal), "begin speculative capture");
    try {
        record();
    } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        throw;
    }
    check_cuda(cudaStreamEndCapture(stream, &graph), "end speculative capture");
}
#endif

struct Decoder {
    DeviceBuf tree, metadata, history, caches, paths;
    int active = 0;
    struct Owner {
        uint64_t id;
        uint32_t context, position;
    } owners[max_batch];

    void init(size_t slots, int pages, const std::vector<DeviceBuf>& k, const std::vector<DeviceBuf>& v) {
        tree.ensure(max_batch*sizeof(Tree));
        paths.ensure(max_rows*sizeof(attention::TreePath));
        metadata.ensure(StepMetadata::bytes(sample_rows, sample_rows, max_batch, pages+chain_pages));
        history.ensure(slots*sizeof(uint32_t));
        std::vector<void*> buffers;
        for (const auto& buf : k) buffers.push_back(buf.ptr);
        for (const auto& buf : v) buffers.push_back(buf.ptr);
        caches.ensure(buffers.size()*sizeof(void*));
        check_cuda(cudaMemcpy(caches.ptr, buffers.data(), caches.bytes, cudaMemcpyHostToDevice), "cache pointers");
    }
};
} // namespace speculative
