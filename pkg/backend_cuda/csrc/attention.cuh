#pragma once

namespace attention {
struct TreePath {
    static constexpr int capacity = 16;
    int length, slots[capacity];
    uint32_t mask; // Physical slots visible to this query in its private page.
};

__device__ __forceinline__ uint32_t transpose(uint32_t v) {
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v));
    return r;
}

// Keep each partition aligned to a 32-byte sector. Merging reads FP32
// numerators and softmax statistics, so only the final result is rounded.
struct alignas(32) Partial {
    float values[128], maximum, sum;
};

// One warp owns 16 queries. Stream 16 keys per iteration, applying the
// causal mask before the online softmax. Vision uses a dense, unmasked tile.
template<int D, bool Verify = false, int Group = 1, class T>
__device__ __forceinline__ void tile(const T* query, const T* keys, const T* values, T* out,
                                     int base, int end, int past, int limit, int stride, int out_stride,
                                     const int32_t* table = nullptr, int kv_heads = 0,
                                     const TreePath* paths = nullptr, Partial* partials = nullptr) {
    constexpr int fragments = D/8;
    constexpr float scale = 1.44269504089f * (D == 128 ? 0.08838834764831845f : 0.125f);
    const int row = threadIdx.x / 4, col = (threadIdx.x & 3)*2;
    const int kv_stride = table ? D : stride;
    int count = min(16, (end-base)*Group);
    query += size_t(base)*stride;
    if constexpr (!Verify) out += size_t(base)*out_stride;
    uint32_t q[fragments/2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int t = min(count-1, row + 8*r);
        const auto* x = reinterpret_cast<const uint32_t*>(query + size_t(t/Group)*stride + (t%Group)*D + col);
        #pragma unroll
        for (int j = 0; j < fragments; ++j) q[j/2][r+2*(j%2)] = x[j*4];
    }
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[fragments][4] = {};
    // Verification partitions the shared prefix across warps. A final
    // private page exposes exactly the ancestors of each query.
    int pages = (unsigned(limit)+15)/16;
    int step = Verify ? int(gridDim.y) : 1;
    for (int page = Verify ? int(blockIdx.y) : 0; page < pages + int(Verify); page += step) {
        bool extra = Verify && page == pages;
        int block = extra ? paths[0].slots[0]/16 : table ? table[page] : page;
        size_t kv = size_t(block)*16*(table ? size_t(kv_heads)*D : stride);
        kv += col;
        int last = extra ? 15 : limit-1-page*16;
        // A private page can contain pending outputs, new candidates and
        // holes. Clamp loads from the holes even though their logits are masked.
        uint32_t live = 0xffffu;
        if (extra && count/Group < 16) {
            live = __reduce_or_sync(0xffffffff, paths[min(int(threadIdx.x), count/Group-1)].mask);
        }
        auto safe = [&](int pos) {
            return extra && !(live & (1u << pos)) ? __ffs(live)-1 : min(pos, last);
        };
        float scores[2][4] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int kr = safe(row+8*h);
            const auto* k = reinterpret_cast<const uint32_t*>(keys + kv + kr*kv_stride);
            #pragma unroll
            for (int j = 0; j < fragments/2; ++j) mma_m16n8k16<T>(scores[h], q[j], k[8*j], k[8*j+4]);
        }
        uint32_t p[4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int visible = table ? past + min(count, row+8*r+1) : limit;
            float maximum = maxima[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float& a = scores[j/2][2*r+j%2];
                int pos = page*16 + col + 8*(j/2) + j%2;
                bool active = Verify ? pos < limit : pos < visible;
                if (extra) active = (paths[min(row+8*r, count-1)/Group].mask >> (pos%16)) & 1u;
                a = active ? a*scale : -INFINITY;
                maximum = fmaxf(maximum, a);
            }
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
            float factor = exp2f(maxima[r] - maximum);
            maxima[r] = maximum;
            float sum = 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float a = exp2f(scores[h][2*r] - maximum);
                float b = exp2f(scores[h][2*r+1] - maximum);
                sum += a+b;
                p[2*h+r] = pair_bits(T(a), T(b));
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sums[r] = factor*sums[r] + sum;
            #pragma unroll
            for (int j = 0; j < fragments; ++j) {
                acc[j][2*r] *= factor;
                acc[j][2*r+1] *= factor;
            }
        }
        // Transpose each 8x8 V fragment in registers for the column-major MMA operand.
        const auto* v0 = reinterpret_cast<const uint32_t*>(values + kv + safe(row)*kv_stride);
        const auto* v1 = reinterpret_cast<const uint32_t*>(values + kv + safe(row+8)*kv_stride);
        #pragma unroll
        for (int j = 0; j < fragments; ++j) mma_m16n8k16<T>(acc[j], p, transpose(v0[4*j]), transpose(v1[4*j]));
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int t = row + r*8;
        if (t >= count) continue;
        if constexpr (Verify) {
            size_t head = (size_t(t/Group)*gridDim.x+blockIdx.x)*Group + t%Group;
            size_t index = head*gridDim.y+blockIdx.y;
            auto& block = partials[index];
            if (!col) {
                block.maximum = maxima[r]*0.69314718056f;
                block.sum = sums[r];
            }
            #pragma unroll
            for (int j = 0; j < fragments; ++j) {
                block.values[j*8+col] = acc[j][2*r];
                block.values[j*8+col+1] = acc[j][2*r+1];
            }
            continue;
        }
        float inv = 1.f / sums[r];
        auto* dst = reinterpret_cast<uint32_t*>(out + size_t(t)*out_stride + col);
        #pragma unroll
        for (int j = 0; j < fragments; ++j) {
            dst[j*4] = pair_bits(T(acc[j][2*r]*inv), T(acc[j][2*r+1]*inv));
        }
    }
}

// Pad by 15 virtual positions per sequence before dividing by 16. Each
// sequence gets enough whole tiles even when the previous one ends mid-tile.
template<class T>
__global__ void prefill(const T* __restrict__ query, const T* __restrict__ keys, const T* __restrict__ values,
                        const uint32_t* __restrict__ starts, const uint32_t* __restrict__ contexts,
                        const int32_t* __restrict__ tables, T* __restrict__ out, int seqs, int kv_heads, int stride) {
    const int head = blockIdx.y, heads = gridDim.y;
    const int index = blockIdx.x;
    int s = 0;
    while (s + 1 < seqs && (starts[s+1] + size_t(s+1)*15) / 16 <= index) ++s;
    int first = int((starts[s] + size_t(s)*15) / 16);
    size_t offset = starts[s] + size_t(index - first)*16;
    int end = starts[s+1];
    if (offset >= size_t(end)) return;
    int base = int(offset);
    int past = int(contexts[s]) - (end - base);
    int limit = past + min(16, end - base);
    int kv_head = head / (heads/kv_heads);
    const int32_t* table = tables + size_t(s)*stride;
    tile<128>(query + head*128, keys + kv_head*16*128, values + kv_head*16*128,
              out + head*128, base, end, past, limit, heads*128, heads*128, table, kv_heads);
}

__device__ __forceinline__ int chunk_size(int length, int partitions) {
    return max(32, ((length-1)/partitions + 16) & ~15);
}

// Pack neighboring query heads sharing a K/V head into the same
// 16-row tile when a single sequence has fewer than 16 candidates.
template<int Group, class T>
__global__ void verify(const T* q, const T* k, const T* v, const uint32_t* contexts, const int32_t* table,
                       Partial* partials, int kv_heads, const TreePath* paths, int width, int stride) {
    int seq = blockIdx.z;
    int prefix = int(contexts[seq])-1;
    if (blockIdx.y > (prefix+15)/16) return;
    int head = blockIdx.x*Group, heads = gridDim.x*Group;
    size_t offset = size_t(head/(heads/kv_heads))*16*128;
    static_assert(TreePath::capacity == 16);
    size_t base = size_t(seq)*width*heads;
    tile<128, true, Group>(q + (base+head)*128, k + offset, v + offset, static_cast<T*>(nullptr),
                           0, width, 0, prefix, heads*128, 0, table + size_t(seq)*stride, kv_heads,
                           paths + seq*width, partials + base*gridDim.y);
}

template<class T, bool Verify = false>
__global__ void merge(const Partial* partials, const uint32_t* contexts, T* out, int partitions, int width = 1) {
    int tid = threadIdx.x;
    int length = contexts[Verify ? blockIdx.y/width : blockIdx.y];
    int count = Verify ? min(partitions, (length+14)/16+1) : (length-1)/chunk_size(length, partitions) + 1;
    size_t head = size_t(blockIdx.y)*gridDim.x + blockIdx.x;
    const Partial* blocks = partials + head*partitions;
    __shared__ float weights[32];
    __shared__ float denominator;
    if (tid < 32) {
        float x = tid < count ? blocks[tid].maximum : -INFINITY;
        float sum = tid < count ? blocks[tid].sum : 0.f;
        float maximum = x;
        #pragma unroll
        for (int d = 16; d; d >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        float weight = __expf(x - maximum);
        weights[tid] = weight;
        sum = warp_reduce_sum(weight*sum);
        if (!tid) denominator = sum;
    }
    __syncthreads();
    float value = 0;
    #pragma unroll 4
    for (int i = 0; i < count; ++i) value += weights[i]*blocks[i].values[tid];
    out[head*128 + tid] = T(value / denominator);
}
} // namespace attention
