#pragma once

namespace glm5 {
namespace mla {

constexpr int heads = 64, dim = 256, latent = 512, rank = 1536;
constexpr int idx_heads = 32, idx_dim = 128, group = 4, budget = 512;
constexpr int chunk = 128, history = 256, page = 16;
constexpr size_t recent_bytes = history * 2 * idx_dim * sizeof(__half);
constexpr int stride = (group * budget + group - 1 + 15) & ~15;

template<int Rows>
__device__ __forceinline__ int physical(const int32_t* tables, int i) {
    return tables ? tables[i / Rows] * Rows + i % Rows : i;
}

// Keep copies and releases on the inference stream.
inline void reserve(DeviceBuf& buf, size_t bytes, cudaStream_t stream, size_t keep = 0) {
    if (buf.bytes >= bytes) return;
    DeviceBuf next;
    // On gfx1151 an async pool allocation can lose the copied prefix during growth.
    // Use ordinary device storage only when moving live contiguous KV.
#if defined(__HIP_PLATFORM_AMD__)
    if (keep) next.ensure(bytes);
    else
#endif
    {
        check_cuda(cudaMallocAsync(&next.ptr, bytes, stream), "allocate GLM MLA buffer");
        next.bytes = bytes;
    }
    if (keep) check_cuda(cudaMemcpyAsync(next.ptr, buf.ptr, keep, cudaMemcpyDeviceToDevice, stream),
                         "grow GLM MLA cache");
    if (buf.ptr) check_cuda(cudaFreeAsync(buf.ptr, stream), "release GLM MLA buffer");
    buf.ptr = nullptr;
    buf = std::move(next);
}

struct Cache {
    DeviceBuf kv, pools, recent;

    // Short requests reuse their initial allocation. Give larger buffers back
    // to the stream pool before a different slot consumes the same KV budget.
    bool release(cudaStream_t stream) {
        if (kv.bytes <= 2048 * latent * sizeof(__half)) return true;
        for (DeviceBuf* buf : {&kv, &pools}) {
            if (cudaFreeAsync(buf->ptr, stream) != cudaSuccess) return false;
            buf->ptr = nullptr;
            buf->bytes = 0;
        }
        return true;
    }

    void ensure(int pos, int rows, int limit, cudaStream_t stream, int layer = 0) {
        if (kv.bytes >= size_t(pos + rows) * latent * 2) return;
        int cap = 2048;
        while (cap < pos + rows && cap < 32768) cap *= 2;
        // Stagger large copies by one prefill batch per MLA layer so old and
        // new buffers do not coexist for the entire stack on the same stream.
        if (cap < pos + rows) {
            cap += layer * 2048;
            while (cap < pos + rows) cap += 32768;
        }
        cap = std::min(cap, limit);
        reserve(recent, recent_bytes, stream);
        reserve(pools, size_t(cap / group) * idx_dim * 2, stream, size_t(pos / group) * idx_dim * 2);
        reserve(kv, size_t(cap) * latent * 2, stream, size_t(pos) * latent * 2);
    }
};

template<bool Maximum = false>
__device__ __forceinline__ float reduce(float v) {
    __shared__ float tmp[8];
    unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int i = 16; i; i >>= 1) {
            float other = __shfl_xor_sync(0xffffffff, v, i);
            v = Maximum ? fmaxf(v, other) : v + other;
        }
        if (pass == 0) {
            if (!lane) tmp[warp] = v;
            __syncthreads();
            v = lane < blockDim.x / 32 ? tmp[lane] : (Maximum ? -INFINITY : 0.0f);
            __syncthreads();
        }
    }
    return v;
}

template<int D>
__global__ void rms(__half* data, const __nv_bfloat16* weight, __half* kv = nullptr,
                    const int32_t* tables = nullptr, int pos = 0) {
    static_assert(D % 256 == 0);
    data += blockIdx.x * D + threadIdx.x;
    weight += threadIdx.x;
    auto* dst = tables ? kv + size_t(physical<page>(tables, pos + blockIdx.x)) * D + threadIdx.x : data;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < D; j += 256) {
        float x = __half2float(data[j]);
        sum += x * x;
    }
    float inv = rsqrtf(reduce(sum) / D + 1.e-5f);
    #pragma unroll
    for (int j = 0; j < D; j += 256)
        dst[j] = __float2half(__half2float(data[j]) * inv * __bfloat162float(weight[j]));
}

// Retain uncompressed index keys and gates across chunk boundaries and speculative rewinds.
__global__ void append_index(const __half* k, const __half* gate, const __half* weight,
                             const __half* bias, __half* recent, int pos) {
    int d = threadIdx.x, i = blockIdx.x * idx_dim + d;
    float x = __half2float(k[i]);
    x -= reduce(x) / idx_dim;
    x *= rsqrtf(reduce(x * x) / idx_dim + 1.e-6f);
    recent += ((pos + blockIdx.x) % history) * (2 * idx_dim);
    recent[d] = __float2half(x * __half2float(weight[d]) + __half2float(bias[d]));
    recent[d + idx_dim] = gate[i];
}

__global__ void compress(const __half* recent, const float* ape, __half* pools, int first,
                         const int32_t* tables, int shift) {
    int g = first + blockIdx.x, d = threadIdx.x;
    recent += (g * group % history) * (2 * idx_dim) + d;
    float score[group], maximum = -INFINITY;
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        score[j] = __half2float(recent[(2 * j + 1) * idx_dim]) + ape[j * idx_dim + d];
        maximum = fmaxf(maximum, score[j]);
    }
    float sum = 0, value = 0;
    #pragma unroll
    for (int j = 0; j < group; ++j) {
        float a = expf(score[j] - maximum);
        sum += a;
        value += a * __half2float(recent[2 * j * idx_dim]);
    }
    pools[size_t(physical<page / group>(tables, g + shift)) * idx_dim + d] = __float2half(value / sum);
}

// A wave computes 16 rows by 16 columns. Each half-wave owns alternating output rows.
#if defined(__HIP_PLATFORM_AMD__)
using namespace qwen4::amd_wmma;
#else
struct F16x16 { __half data[16]; __device__ __half& operator[](int i) { return data[i]; } };
struct F32x8 { float data[8]; __device__ float& operator[](int i) { return data[i]; } };
__device__ inline F16x16 load_f16_32b(const __half* p) {
    return *reinterpret_cast<const F16x16*>(p);
}
__device__ inline F32x8 mma_fused(F16x16 a, F16x16 b, F32x8 c) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int k = 0; k < 16; ++k)
            c[i] += __shfl_sync(0xffffffff, __half2float(a[k]), 2 * i + ((threadIdx.x >> 4) & 1))
                    * __half2float(b[k]);
    }
    return c;
}
#endif

__device__ __forceinline__ int tile_row(int i) { return 2 * i + ((threadIdx.x >> 4) & 1); }

// Interleave adjacent queries over the same K tile, and reuse each Q fragment across pools.
template<int Tiles>
__global__ void score_index(const __half* q, const __half* w, const __half* pools,
                            uint32_t* scores, int pos, int pitch, const int32_t* tables, int shift = 0) {
    int row = Tiles == 1 ? blockIdx.y : blockIdx.x;
    int block = Tiles == 1 ? blockIdx.x : blockIdx.y;
    int lane = threadIdx.x & 31, col = lane & 15;
    int g = (block * 64 + (threadIdx.x >> 5) * 16) * Tiles + col;
    int count = (pos + row + 1) / group;
    if (count <= budget || g - col >= count) return;
    q += row * idx_heads * idx_dim;
    const __half* keys[Tiles];
    #pragma unroll
    for (int t = 0; t < Tiles; ++t)
        keys[t] = pools + size_t(physical<page / group>(tables, min(g + t * 16, count - 1) + shift)) * idx_dim;
    F32x8 lo[Tiles]{}, hi[Tiles]{};
    #pragma unroll
    for (int d = 0; d < idx_dim; d += 16) {
        auto a = load_f16_32b(q + col * idx_dim + d);
        auto b = load_f16_32b(q + (col + 16) * idx_dim + d);
        #pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            auto k = load_f16_32b(keys[t] + d);
            lo[t] = mma_fused(a, k, lo[t]);
            hi[t] = mma_fused(b, k, hi[t]);
        }
    }
    // Both positive score scales are constant across pools and cancel in top-k.
    #pragma unroll
    for (int t = 0; t < Tiles; ++t) {
        float s = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int j = row * idx_heads + tile_row(i);
            s += fmaxf(lo[t][i], 0.f) * __half2float(w[j]);
            s += fmaxf(hi[t][i], 0.f) * __half2float(w[j + 16]);
        }
        s += __shfl_xor_sync(0xffffffff, s, 16);
        uint32_t bits = __float_as_uint(s);
        if (lane < 16 && g + t * 16 < count)
            scores[row * pitch + g + t * 16] = bits ^ (bits >> 31 ? 0xffffffffu : 0x80000000u);
    }
}

inline void score_pools(const __half* q, const __half* w, const __half* pools, uint32_t* scores,
                        int pos, int pitch, int rows, const int32_t* tables, cudaStream_t stream, int shift = 0) {
#if defined(__HIP_PLATFORM_AMD__)
    if (rows >= 16) {
        score_index<4><<<dim3(rows, (pitch + 255) / 256), 128, 0, stream>>>(
            q, w, pools, scores, pos, pitch, tables, shift);
        return;
    }
#endif
    score_index<1><<<dim3((pitch + 63) / 64, rows), 128, 0, stream>>>(
        q, w, pools, scores, pos, pitch, tables, shift);
}

__global__ void select(const uint32_t* scores, int* ids, int pos, int pitch, const int32_t* tables) {
    int row = blockIdx.x, count = (pos + row + 1) / group;
    if (count <= budget) return;
    ids += row * budget;
    sparse_index::select_topk(scores + row * pitch, count, ids, budget);
    // Preserve logical tie order, then resolve each selected group once for all heads.
    if (tables) {
        __syncthreads();
        for (int i = threadIdx.x; i < budget; i += blockDim.x)
            ids[i] = physical<page / group>(tables, ids[i]);
    }
}

__device__ __forceinline__ int length(int n) {
    return min(n / group, budget) * group + n % group;
}

template<bool Paired>
__device__ __forceinline__ int token(const int* ids, int n, int i, const int32_t* tables) {
    if (n / group <= budget) return physical<page>(tables, i + Paired);
    int g = i / group;
    if (g == budget) return physical<page>(tables, n / group * group + i % group + Paired);
    if constexpr (Paired) return physical<page>(tables, ids[g] * group + i % group + 1);
    return ids[g] * group + i % group;
}

// Prepack the K half as Wk^T so the two per-head projections have the same layout.
__global__ void pack_kv(const __half* src, __half* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int h = i / (dim * latent), j = i % (dim * latent);
    int base = h * (2 * dim * latent);
    dst[base + j % latent * dim + j / latent] = src[base + j];
    dst[base + dim * latent + j] = src[base + dim * latent + j];
}

template<int In, int Out>
__global__ void project(const __half* x, const __half* w, __half* y, int rows) {
    int head = blockIdx.y, lane = threadIdx.x & 31, col = lane & 15;
    int out = blockIdx.x * 64 + (threadIdx.x >> 5) * 16 + col;
    int row = blockIdx.z * 16;
    x += (min(row + col, rows - 1) * heads + head) * In;
    w += head * (2 * dim * latent) + out * In;
    F32x8 acc{};
    #pragma unroll 4
    for (int d = 0; d < In; d += 16)
        acc = mma_fused(load_f16_32b(x + d), load_f16_32b(w + d), acc);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = row + tile_row(i);
        if (r < rows) y[(r * heads + head) * Out + out] = __float2half(acc[i]);
    }
}

template<int In, int Out>
__global__ void project_one(const __half* x, const __half* w, __half* y) {
    int h = blockIdx.y, lane = threadIdx.x & 31;
    int out = blockIdx.x * 8 + (threadIdx.x >> 5);
    x += (blockIdx.z * heads + h) * In;
    w += h * (2 * dim * latent) + out * In;
    float acc = 0.f;
    #pragma unroll
    for (int j = lane * 8; j < In; j += 256) {
        struct alignas(16) Vec { __half v[8]; };
        auto a = *reinterpret_cast<const Vec*>(x + j);
        auto b = *reinterpret_cast<const Vec*>(w + j);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc += __half2float(a.v[i]) * __half2float(b.v[i]);
    }
    #pragma unroll
    for (int i = 16; i; i >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, i);
    if (!lane) y[(blockIdx.z * heads + h) * Out + out] = __float2half(acc);
}

template<int In, int Out>
inline void per_head(const __half* x, const __half* w, __half* y, int rows, cudaStream_t stream) {
    if (rows <= 4) project_one<In, Out><<<dim3(Out / 8, heads, rows), 256, 0, stream>>>(x, w, y);
    else project<In, Out><<<dim3(Out / 64, heads, (rows + 15) / 16), 128, 0, stream>>>(x, w, y, rows);
    check_cuda(cudaGetLastError(), "GLM MLA head projection");
}

// NoPE permits absorbing Wk into Q and applying Wv after the weighted latent sum.
// The attention scale still uses the original 256-channel head.
template<bool Paired>
__global__ void logits(const __half* q, const __half* kv, const int* ids, float* scores, int pos,
                       const int32_t* tables) {
    int row = blockIdx.y, n = pos + row + 1, len = length(n);
    int h = (threadIdx.x >> 5) * 16, col = threadIdx.x & 15, i = blockIdx.x * 16 + col;
    if (i - col >= len) return;
    q += (row * heads + h + col) * latent;
    kv += size_t(token<Paired>(ids + row * budget, n, min(i, len - 1), tables)) * latent;
    F32x8 acc{};
    #pragma unroll 4
    for (int j = 0; j < latent; j += 16)
        acc = mma_fused(load_f16_32b(q + j), load_f16_32b(kv + j), acc);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        if (i < len) scores[(row * heads + h + tile_row(j)) * stride + i] = acc[j] * 0.0625f;
}

template<int Batches>
__global__ void softmax(const float* scores, __half* probs, int pos) {
    int len = length(pos + blockIdx.x / heads + 1);
    scores += blockIdx.x * stride;
    probs += blockIdx.x * stride;
    float values[Batches], maximum = -INFINITY;
    #pragma unroll
    for (int j = 0; j < Batches; ++j) {
        int i = threadIdx.x + j * 256;
        float s = i < len ? scores[i] : -INFINITY;
        values[j] = s;
        maximum = fmaxf(maximum, s);
    }
    maximum = reduce<true>(maximum);
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < Batches; ++j) {
        float a = expf(values[j] - maximum);
        values[j] = a;
        sum += a;
    }
    float inv = 1.f / reduce(sum);
    #pragma unroll
    for (int j = 0; j < Batches; ++j) {
        int i = threadIdx.x + j * 256;
        if (i < ((len + 15) & ~15)) probs[i] = __float2half(values[j] * inv);
    }
}

template<int Waves, int Cols, bool Paired>
__global__ void weighted_sum(const __half* probs, const __half* kv, const int* ids, __half* out,
                             int pos, const int32_t* tables) {
    int row = blockIdx.z, n = pos + row + 1, len = length(n);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = lane & 15;
    // Prefill loads adjacent V channels together and reuses each probability tile for both.
    // Decode splits K over waves, keeping the original single-channel reduction.
    constexpr int tiles = Waves == 1 ? heads / 16 : 1;
    struct alignas(Cols * sizeof(__half)) Vec { __half x[Cols]; };
    int d = (blockIdx.x * 16 + col) * Cols, h = blockIdx.y * 16;
    probs += (row * heads + h + col) * stride;
    ids += row * budget;
    F32x8 acc[tiles * Cols]{};
    auto accumulate = [&](int i, bool tail) {
        F16x16 v[Cols]{};
        #pragma unroll
        for (int g = 0; g < 16; g += group) {
            if (tail && i + g >= len) break;
            size_t t = token<Paired>(ids, n, i + g, tables);
            #pragma unroll
            for (int j = 0; j < group; ++j) {
                if (tail && i + g + j >= len) break;
                // The last token of a shifted NextN group can be on a different page.
                size_t row = Paired && j == group - 1 ? token<true>(ids, n, i + g + j, tables) : t + j;
                auto val = *reinterpret_cast<const Vec*>(kv + row * latent + d);
                #pragma unroll
                for (int c = 0; c < Cols; ++c) v[c][g + j] = __half2float(val.x[c]);
            }
        }
        #pragma unroll
        for (int t = 0; t < tiles; ++t) {
            auto p = load_f16_32b(probs + t * 16 * stride + i);
            #pragma unroll
            for (int c = 0; c < Cols; ++c) acc[t * Cols + c] = mma_fused(p, v[c], acc[t * Cols + c]);
        }
    };
    int i = warp * 16;
    for (; i + 16 <= len; i += Waves * 16) accumulate(i, false);
    if (i < len) accumulate(i, true);
    if constexpr (Waves > 1) {
        __shared__ F32x8 partial[Waves * 32];
        partial[threadIdx.x] = acc[0];
        __syncthreads();
        if (warp) return;
        #pragma unroll
        for (int w = 1; w < Waves; ++w) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[0][j] += partial[32 * w + lane][j];
        }
    }
    #pragma unroll
    for (int t = 0; t < tiles; ++t) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int base = (row * heads + h + t * 16 + tile_row(j)) * latent + d;
            #pragma unroll
            for (int c = 0; c < Cols; ++c) out[base + c] = __float2half(acc[t * Cols + c][j]);
        }
    }
}

} // namespace mla

struct MlaScratch {
    DeviceBuf data, scores;
    __half *qa, *q, *absorbed, *values, *k, *gate, *idx_q, *weights, *probs;
    int* ids;

    void ensure(int rows, int pitch, cudaStream_t stream) {
        using namespace mla;
        constexpr int width = rank + heads * (dim + 2 * latent + stride)
                            + 2 * idx_dim + idx_heads * (idx_dim + 1) + 2 * budget;
        reserve(data, size_t(rows) * width * sizeof(__half), stream);
        reserve(scores, size_t(rows) * std::max(heads * stride, pitch) * sizeof(float), stream);
        qa = data.as<__half>();
        q = qa + rows * rank;
        absorbed = q + rows * heads * dim;
        values = absorbed + rows * heads * latent;
        k = values + rows * heads * latent;
        gate = k + rows * idx_dim;
        idx_q = gate + rows * idx_dim;
        weights = idx_q + rows * idx_heads * idx_dim;
        probs = weights + rows * idx_heads;
        ids = reinterpret_cast<int*>(probs + rows * heads * stride);
    }
};

struct Mla {
    Linear q_a, q_b, kv_a, o, idx_q;
    DeviceBuf q_norm, kv_norm, kv_b, idx_k, idx_weight, gate, ape, k_norm, k_bias;
    DeviceBuf paged_kv, paged_pools, paged_recent;
    static constexpr size_t recent_bytes = mla::recent_bytes;
    mla::Cache slots[4];
    int ordinal = 0;

    template<class Layout>
    void init_pages(Layout& layout, int blocks) {
        constexpr size_t kv_bytes = mla::page * mla::latent * sizeof(__half);
        constexpr size_t pool_bytes = mla::page / mla::group * mla::idx_dim * sizeof(__half);
        paged_kv.ensure(blocks * kv_bytes);
        paged_pools.ensure(blocks * pool_bytes);
        paged_recent.ensure(std::size(slots) * recent_bytes);
        layout.add(paged_kv, kv_bytes);
        layout.add(paged_pools, pool_bytes);
    }

    template<class S>
    void load(S& st, const std::string& p, int layer = 0) {
        ordinal = layer;
        using namespace mla;
        const auto a = p + "self_attn.", ix = a + "indexer.";
        q_a = st.load_linear(4096, {{a + "q_a_proj", rank}});
        q_b = st.load_linear(rank, {{a + "q_b_proj", heads * dim}});
        kv_a = st.load_linear(4096, {{a + "kv_a_proj_with_mqa", latent}});
        o = st.load_linear(heads * dim, {{a + "o_proj", 4096}});
        idx_q = st.load_linear(rank, {{ix + "wq_b", idx_heads * idx_dim}});
        q_norm = st.take_weight(a + "q_a_layernorm.weight", {rank}, 0);
        kv_norm = st.take_weight(a + "kv_a_layernorm.weight", {latent}, 0);
        idx_k = st.take_weight(ix + "wk.weight", {idx_dim, 4096}, 1);
        idx_weight = st.take_weight(ix + "weights_proj.weight", {idx_heads, 4096}, 1);
        gate = st.take_weight(ix + "index_kpool_compress_gate", {idx_dim, 4096}, 1);
        ape = st.take_weight(ix + "index_kpool_compress_ape", {group, idx_dim}, 2);
        k_norm = st.take_weight(ix + "k_norm.weight", {idx_dim}, 1);
        k_bias = st.take_weight(ix + "k_norm.bias", {idx_dim}, 1);
        DeviceBuf raw = st.take_weight(a + "kv_b_proj.weight", {heads * dim * 2, latent}, 1);
        kv_b.ensure(raw.bytes);
        pack_kv<<<heads * dim * latent / 256, 256, 0, st.stream>>>(raw.as<__half>(), kv_b.as<__half>());
        check_cuda(cudaGetLastError(), "pack GLM MLA projection");
    }

    template<class S>
    void index(S& st, const __half* x, MlaScratch& ws, int slot, int rows, int pos,
               bool kv_only, const int32_t* tables, int shift) {
        using namespace mla;
        int first = pos / group, pitch = (pos + rows) / group;
        auto* recent = tables ? paged_recent.as<__half>() + slot * recent_bytes / sizeof(__half)
                              : slots[slot].recent.as<__half>();
        auto* pools = (tables ? paged_pools : slots[slot].pools).as<__half>();
        st.glm_dense(idx_k.as<__half>(), x, ws.k, rows, 4096, idx_dim);
        st.glm_dense(gate.as<__half>(), x, ws.gate, rows, 4096, idx_dim);
        append_index<<<rows, idx_dim, 0, st.stream>>>(ws.k, ws.gate, k_norm.as<__half>(),
            k_bias.as<__half>(), recent, pos);
        if (pitch > first)
            compress<<<pitch - first, idx_dim, 0, st.stream>>>(recent, ape.as<float>(), pools, first, tables, shift);
        check_cuda(cudaGetLastError(), "compress GLM index keys");
        if (kv_only || pitch <= budget) return;
        st.glm_linear(idx_q, ws.qa, ws.idx_q, rows);
        st.glm_dense(idx_weight.as<__half>(), x, ws.weights, rows, 4096, idx_heads);
        score_pools(ws.idx_q, ws.weights, pools, ws.scores.as<uint32_t>(),
                    pos, pitch, rows, tables, st.stream, shift);
        // Keep split groups logical until each selected latent's address is known.
        select<<<rows, 256, 0, st.stream>>>(ws.scores.as<uint32_t>(), ws.ids, pos, pitch, shift ? nullptr : tables);
        check_cuda(cudaGetLastError(), "select GLM index pools");
    }

    template<bool Decode, bool Paired = false>
    static void attend(MlaScratch& ws, const __half* kv, int count, int start, cudaStream_t stream,
                       const int32_t* tables) {
        using namespace mla;
        constexpr int waves = Decode ? 8 : 1, groups = Decode ? heads / 16 : 1;
        int blocks = (std::min(start + count, stride) + 15) / 16;
        logits<Paired><<<dim3(blocks, count), (heads / 16) * 32, 0, stream>>>(
            ws.absorbed, kv, ws.ids, ws.scores.as<float>(), start, tables);
        if (start + count <= 256)
            softmax<1><<<count * heads, 256, 0, stream>>>(ws.scores.as<float>(), ws.probs, start);
        else
            softmax<(stride + 255) / 256><<<count * heads, 256, 0, stream>>>(ws.scores.as<float>(), ws.probs, start);
        constexpr int cols = Decode ? 1 : 2;
        weighted_sum<waves, cols, Paired><<<dim3(latent / (16 * cols), groups, count), waves * 32, 0, stream>>>(
            ws.probs, kv, ws.ids, ws.values, start, tables);
        check_cuda(cudaGetLastError(), "GLM latent attention");
    }

    template<bool NextN = false, class S>
    void forward(S& st, const __half* x, __half* y, int rows, int slot, int pos,
                 bool kv_only = false, const int32_t* tables = nullptr) {
        using namespace mla;
        MlaScratch& ws = st.glm.mla_scratch;
        auto& cache = slots[slot];
        const int limit = static_cast<int>(st.cfg.max_seq_len);
        // Pair i uses token i+1. Store it and each completed pool on the page of
        // its last token so a fork never modifies a shared full page.
        const int shift = NextN && tables;
        if (pos + rows + shift > limit) throw std::runtime_error("GLM MLA sequence exceeds cache limit");
        if (!tables) cache.ensure(pos, rows, limit, st.stream, ordinal);
        ws.ensure(std::min(rows, chunk), (pos + rows) / group, st.stream);
        auto* kv = (tables ? paged_kv : cache.kv).as<__half>();
        for (int off = 0; off < rows; off += chunk) {
            int count = std::min(rows - off, chunk), start = pos + off;
            auto* src = x + size_t(off) * 4096;
            if (!kv_only) st.glm_linear(q_a, src, ws.qa, count);
            // Q is unused until after normalization, so the projection can stay contiguous.
            auto* raw = tables ? ws.q : kv + start * latent;
            st.glm_linear(kv_a, src, raw, count);
            if (!kv_only) rms<rank><<<count, 256, 0, st.stream>>>(ws.qa, q_norm.as<__nv_bfloat16>());
            rms<latent><<<count, 256, 0, st.stream>>>(raw, kv_norm.as<__nv_bfloat16>(), kv, tables, start + shift);
            check_cuda(cudaGetLastError(), "normalize GLM MLA latents");
            index(st, src, ws, slot, count, start, kv_only, tables, shift);
            if (kv_only) continue;
            st.glm_linear(q_b, ws.qa, ws.q, count);
            per_head<dim, latent>(ws.q, kv_b.as<__half>(), ws.absorbed, count, st.stream);
            if (shift) attend<true, true>(ws, kv, count, start, st.stream, tables);
            else if (count <= 8) attend<true>(ws, kv, count, start, st.stream, tables);
            else attend<false>(ws, kv, count, start, st.stream, tables);
            per_head<latent, dim>(ws.values, kv_b.as<__half>() + dim * latent, ws.q, count, st.stream);
            st.glm_linear(o, ws.q, y + size_t(off) * 4096, count);
        }
    }
};

} // namespace glm5
