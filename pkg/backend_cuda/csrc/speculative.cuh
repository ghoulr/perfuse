#pragma once

// One verified tree per sequence on the compute stream. The scheduler owns
// all real KV pages and receives exactly one token per requested decode.
namespace speculative {
constexpr int nodes = attention::TreePath::capacity;
constexpr int max_batch = 32, max_rows = 64;
constexpr int partials_per_head = nodes*16;

struct Tree {
    // Pending verified outputs may span several trees.
    int pending, slots[nodes];
    bool copied;
    uint32_t tokens[nodes];
    int parent[nodes];
    // Only the newest path needs a draft state update.
    int count;
    int selected[nodes];
    uint32_t result[nodes];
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
                      StepMetadata check, const uint32_t* relay, uint32_t* history, int batch, bool learned) {
    int lane = threadIdx.x;
    if (lane < batch) history[real.slots[lane]] = relay[lane];
    if (batch > 1) {
        int verify = __syncthreads_or(lane < batch && !tree[lane].pending);
        if (!lane) cudaGraphSetConditional(handle, verify);
        return;
    }
    if (tree->pending) {
        if (!lane) cudaGraphSetConditional(handle, 2);
        return;
    }

    // Require a stronger match to switch away from the learned draft.
    // After a successful copy, allow short matches across small edits.
    int threshold = learned && !(tree->copied && tree->count > 1) ? 4 : 2;
    int last = int(real.contexts[0])-1;
    __syncthreads();
    auto at = [&](int p) { return history[real.tables[p/16]*16 + p%16]; };
    // Prefer the newest equal-length match and allow periodic continuations.
    unsigned long long best = 0;
    for (int end = lane+1; end < last; end += blockDim.x) {
        if (at(end) != relay[0]) continue;
        int size = 1;
        while (size < 32 && size <= end && at(end-size) == at(last-size)) ++size;
        if (size >= threshold) best = max(best, (static_cast<unsigned long long>(size)<<32) | uint32_t(end));
    }
    __shared__ unsigned long long match;
    if (!lane) match = 0;
    __syncthreads();
    if (best) atomicMax(&match, best);
    __syncthreads();
    if (!lane) {
        tree->copied = match != 0;
        cudaGraphSetConditional(handle, match ? 1 : 0);
    }
    if (match && lane < nodes) {
        int period = last-int(uint32_t(match));
        check.tokens[lane] = lane ? at(last-period+1+(lane-1)%period) : relay[0];
        tree->parent[lane] = lane-1;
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
    int dst = slots[blockIdx.y], source = tree->slots[0];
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
    relay[blockIdx.x] = tree->tokens[0];
    --tree->pending;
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

    void init(size_t slots, const std::vector<DeviceBuf>& k, const std::vector<DeviceBuf>& v) {
        tree.ensure(max_batch*sizeof(Tree));
        paths.ensure(max_rows*sizeof(attention::TreePath));
        metadata.ensure(StepMetadata::bytes(max_rows, max_rows, max_batch, 0));
        history.ensure(slots*sizeof(uint32_t));
        std::vector<void*> buffers;
        for (const auto& buf : k) buffers.push_back(buf.ptr);
        for (const auto& buf : v) buffers.push_back(buf.ptr);
        caches.ensure(buffers.size()*sizeof(void*));
        check_cuda(cudaMemcpy(caches.ptr, buffers.data(), caches.bytes, cudaMemcpyHostToDevice), "cache pointers");
    }
};
} // namespace speculative
