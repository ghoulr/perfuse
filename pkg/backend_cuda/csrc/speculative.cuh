#pragma once

// One verified tree lives on the compute stream. The scheduler still owns
// all real KV pages and receives exactly one token per requested decode.
namespace speculative {
constexpr int nodes = attention::TreePath::capacity;

struct Tree {
    attention::TreePath paths[nodes];
    int parent[nodes];
    int cursor, count;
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
// Route to ordinary decode (0), verification (1), or consume a pending
// prediction (2). No branch decision or draft token crosses the PCIe bus.
__global__ void lookup(cudaGraphConditionalHandle route, Tree* tree, StepMetadata real,
                       StepMetadata check, const uint32_t* relay, uint32_t* history) {
    int lane = threadIdx.x;
    if (tree->cursor < tree->count) {
        if (!lane) cudaGraphSetConditional(route, 2);
        return;
    }

    int last = int(real.contexts[0])-1;
    if (!lane) history[real.slots[0]] = relay[0];
    __syncthreads();
    auto at = [&](int p) { return history[real.tables[p/16]*16 + p%16]; };
    // Find a matching suffix of at least two tokens. Prefer the newest
    // equal-length match and allow the continuation to repeat periodically.
    unsigned long long best = 0;
    for (int end = lane+1; end < last; end += blockDim.x) {
        if (at(end) != relay[0]) continue;
        int size = 1;
        while (size < 8 && size <= end && at(end-size) == at(last-size)) ++size;
        if (size >= 2) best = max(best, (static_cast<unsigned long long>(size)<<32) | uint32_t(end));
    }
    __shared__ unsigned long long match;
    if (!lane) match = 0;
    __syncthreads();
    if (best) atomicMax(&match, best);
    __syncthreads();
    if (!lane) {
        tree->cursor = tree->count = 0;
        cudaGraphSetConditional(route, match ? 1 : 0);
    }
    if (match && lane < nodes) {
        int period = last-int(uint32_t(match));
        check.tokens[lane] = lane ? at(last-period+1+(lane-1)%period) : relay[0];
        tree->parent[lane] = lane-1;
    }
}

// Position and attention visibility follow the branch, not the layout of
// its siblings. All tentative K/V writes land in one private scratch page.
__global__ void prepare(Tree* tree, StepMetadata real, StepMetadata check, int scratch, int max_pos) {
    int i = threadIdx.x;
    if (i >= nodes) return;
    auto& path = tree->paths[i];
    int count = 0;
    for (int j = i; j >= 0; j = tree->parent[j]) ++count;
    path.length = count;
    check.positions[i] = real.positions[0] + min(count - 1, max_pos - 1 - int(real.positions[0]));
    check.slots[i] = scratch+i;
    check.indices[i] = i;
    check.sampling[i] = {};
    uint32_t mask = 0;
    for (int j = i; j >= 0; j = tree->parent[j]) {
        mask |= 1u << j;
        path.slots[--count] = scratch+j;
    }
    path.mask = mask;
}

// Follow the target argmax. The first disagreement is itself a valid next
// token, and the K/V for its input (the last accepted node) is retained.
__global__ void accept(Tree* tree, const uint32_t* proposed, const uint32_t* verified) {
    int count = 0;
    int row = 0;
    while (row < nodes) {
        tree->selected[count] = row;
        tree->result[count++] = verified[row];
        int child = row+1;
        while (child < nodes && (tree->parent[child] != row || proposed[child] != verified[row])) ++child;
        row = child;
    }
    tree->cursor = 0;
    tree->count = count;
}

__global__ void commit(const Tree* tree, uint4* const* caches, const int32_t* slots,
                       int heads, int scratch) {
    if (tree->cursor >= tree->count) return;
    int dst = slots[0], row = tree->selected[tree->cursor];
    auto* cache = caches[blockIdx.x];
    for (int i = threadIdx.x; i < heads*16; i += blockDim.x) {
        size_t src = (size_t(scratch/16)*heads + i/16)*16 + row;
        size_t pos = (size_t(dst/16)*heads + i/16)*16 + dst%16;
        cache[pos*16+i%16] = cache[src*16+i%16];
    }
}

__global__ void advance(Tree* tree, StepMetadata real, StepMetadata check,
                        uint32_t* history, uint32_t* relay) {
    if (tree->cursor >= tree->count) return;
    int i = tree->cursor++;
    if (history) history[real.slots[0]] = check.tokens[tree->selected[i]];
    relay[0] = tree->result[i];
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
    DeviceBuf tree, metadata, history, caches;
    bool active = false;
    uint64_t owner = 0;
    uint32_t context = 0, position = 0;

    void init(size_t slots, const std::vector<DeviceBuf>& k, const std::vector<DeviceBuf>& v) {
        tree.ensure(sizeof(Tree));
        metadata.ensure(StepMetadata::bytes(nodes, nodes, 1, 0));
        history.ensure(slots*sizeof(uint32_t));
        std::vector<void*> buffers;
        for (const auto& buf : k) buffers.push_back(buf.ptr);
        for (const auto& buf : v) buffers.push_back(buf.ptr);
        caches.ensure(buffers.size()*sizeof(void*));
        check_cuda(cudaMemcpy(caches.ptr, buffers.data(), caches.bytes, cudaMemcpyHostToDevice), "cache pointers");
    }
};
} // namespace speculative
