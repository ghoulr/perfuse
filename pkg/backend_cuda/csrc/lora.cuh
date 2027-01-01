#pragma once

namespace lora {
using BF = __nv_bfloat16;

struct Matrix {
    int rows = 0, cols = 0;
    std::vector<float> data;
};

struct Pair {
    Matrix a, b;
    float scale = 0;

    void validate(const std::string& name, int out, int in) const {
        if (!a.rows || a.cols != in || b.rows != out || b.cols != a.rows)
            throw std::runtime_error("missing or incompatible LoRA pair: " + name);
    }
};

#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
// Vision is encoded one image at a time. Only materialize the matrices changed
// by this adapter, and keep the original weights immutable.
__global__ void merge_kernel(const BF* base, const float* a, const float* b, BF* dst,
                             int in, int rank, float scale, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float sum = 0;
    for (int r = 0; r < rank; ++r)
        sum = fmaf(b[i / in * rank + r], a[size_t(r) * in + i % in], sum);
    dst[i] = BF(fmaf(scale, sum, float(base[i])));
}
#endif

template<class T>
DeviceBuf upload(const std::vector<T>& host) {
    DeviceBuf buf;
    buf.ensure(host.size() * sizeof(T));
    check_cuda(cudaMemcpy(buf.ptr, host.data(), buf.bytes, cudaMemcpyHostToDevice), "upload LoRA");
    return buf;
}

struct Factors {
    const BF* a = nullptr;
    const BF* bt = nullptr;
    int rank = 0;
    float scale = 0;
};

// Packed QKV and gate/up share the input and launch one pair of kernels.
// Each slice owns a disjoint range of columns and scratch components.
struct Slice {
    const Factors* weights;
    int offset, width, first;
};

struct Group {
    Slice slices[3]{};
    int count = 0, pitch = 0, width = 0, rank = 0;
    bool aligned = true;
    bool empty() const { return !count; }

    int expand_width(int rows, int out) const {
        // Short batches benefit from more warps with fewer output columns per thread.
        if (!aligned || out % 8) return 1;
        return rows <= 32 ? 2 : 8;
    }
};

__device__ __forceinline__ float load_bf16(const BF* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return float(*p);
#else
    return float(__ldg(p));
#endif
}

__global__ void shrink_small(Group group, const uint32_t* __restrict__ ids,
                             const BF* __restrict__ x, float* __restrict__ low, int in) {
    const int row = blockIdx.x;
    const auto id = ids[row];
    if (!id) return;
    const Slice s = group.slices[blockIdx.z];
    const Factors f = s.weights[id];
    const BF* __restrict__ xr = x + size_t(row) * in;
    for (int r = blockIdx.y * blockDim.y + threadIdx.y; r < f.rank; r += gridDim.y * blockDim.y) {
        const BF* __restrict__ a = f.a + size_t(r) * in;
        float sum = 0.0f;
        int j = threadIdx.x;
        // Load the next stripe while accumulating the current one. Keep each
        // lane's FP32 FMA chain and the final warp reduction in the same order.
        constexpr int stripe = 16;
        if (j + (stripe - 1) * 32 < in) {
            float xv[stripe], av[stripe];
            #pragma unroll
            for (int k = 0; k < stripe; ++k) {
                xv[k] = load_bf16(xr + j + k * 32);
                av[k] = load_bf16(a + j + k * 32);
            }
            for (j += stripe * 32; j + (stripe - 1) * 32 < in; j += stripe * 32) {
                #pragma unroll
                for (int k = 0; k < stripe; ++k) {
                    const float next_x = load_bf16(xr + j + k * 32);
                    const float next_a = load_bf16(a + j + k * 32);
                    sum = fmaf(xv[k], av[k], sum);
                    xv[k] = next_x;
                    av[k] = next_a;
                }
            }
            #pragma unroll
            for (int k = 0; k < stripe; ++k) sum = fmaf(xv[k], av[k], sum);
        }
        for (; j + 7 * 32 < in; j += 8 * 32) {
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sum = fmaf(load_bf16(xr + j + k * 32), load_bf16(a + j + k * 32), sum);
        }
        for (; j < in; j += 32) sum = fmaf(load_bf16(xr + j), load_bf16(a + j), sum);
        sum = warp_reduce_sum(sum);
        if (!threadIdx.x) low[size_t(row) * group.pitch + s.first + r] = sum;
    }
}

// Reuse each input across four ranks and each factor across four prompt rows.
// The tile is local to one adapter. Mixed tiles use the same reduction per row.
template<int Rows, int Ranks>
__device__ __forceinline__ void shrink_tile(const BF* x, const BF* a, float* low, int in, int pitch) {
    float sums[Rows][Ranks] = {};
    auto accumulate = [&](int j) {
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const float v = float(x[size_t(m) * in + j]);
            #pragma unroll
            for (int r = 0; r < Ranks; ++r)
                sums[m][r] = fmaf(v, float(a[r * in + j]), sums[m][r]);
        }
    };
    int j = threadIdx.x;
    for (; j + 3 * 32 < in; j += 4 * 32) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) accumulate(j + k * 32);
    }
    for (; j < in; j += 32) accumulate(j);
    #pragma unroll
    for (int m = 0; m < Rows; ++m) {
        #pragma unroll
        for (int r = 0; r < Ranks; ++r) {
            float sum = warp_reduce_sum(sums[m][r]);
            if (!threadIdx.x) low[size_t(m) * pitch + r] = sum;
        }
    }
}

__global__ void shrink_tiled(Group g, const uint32_t* ids, const BF* __restrict__ x,
                             float* __restrict__ low, int rows, int in) {
    const Slice s = g.slices[blockIdx.z];
    const int row = blockIdx.x, first = row & ~3;
    const int r = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    const Factors f = s.weights[ids[row]];
    if (r >= f.rank) return;
    const BF* src = x + size_t(row) * in;
    float* dst = low + size_t(row) * g.pitch + s.first + r;
    const BF* a = f.a + size_t(r) * in;
    // Only the first row computes a shared tile. Mixed rows run independently
    // so a single adapter boundary cannot serialize the end of the grid.
    if (r + 4 > f.rank) {
        for (int k = 0; k < f.rank - r; ++k)
            shrink_tile<1, 1>(src, a + k * in, dst + k, in, g.pitch);
    } else if (first + 4 <= rows && ids[first] == ids[first+1] &&
               ids[first] == ids[first+2] && ids[first] == ids[first+3]) {
        if (row == first) shrink_tile<4, 4>(src, a, dst, in, g.pitch);
    } else {
        shrink_tile<1, 4>(src, a, dst, in, g.pitch);
    }
}

template<int Width>
struct alignas(Width * sizeof(BF)) Pack {
    BF values[Width];
};

template<int Width>
__device__ __forceinline__ void apply_delta(Pack<Width>& result, const Factors& f,
                                            const float* __restrict__ low, int width, int col) {
    float sum[Width] = {};
    auto accumulate = [&](int r) {
        const auto b = *reinterpret_cast<const Pack<Width>*>(f.bt + size_t(r) * width + col);
        #pragma unroll
        for (int k = 0; k < Width; ++k) sum[k] = fmaf(low[r], float(b.values[k]), sum[k]);
    };
    int r = 0;
    for (; r + 7 < f.rank; r += 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) accumulate(r + k);
    }
    for (; r < f.rank; ++r) accumulate(r);
    #pragma unroll
    for (int k = 0; k < Width; ++k)
        result.values[k] = BF(fmaf(sum[k], f.scale, float(result.values[k])));
}

template<int Width>
__global__ void expand(Group group, const uint32_t* __restrict__ ids, const float* __restrict__ low,
                       BF* __restrict__ y, int stride) {
    const int row = blockIdx.x;
    const int col = (blockIdx.y * blockDim.x + threadIdx.x) * Width;
    const Slice s = group.slices[blockIdx.z];
    if (col >= s.width) return;
    const auto id = ids[row];
    if (!id) return;
    const Factors f = s.weights[id];
    if (!f.rank) return;
    auto* dst = reinterpret_cast<Pack<Width>*>(y + size_t(row) * stride + s.offset + col);
    Pack<Width> result = *dst;
    apply_delta<Width>(result, f, low + size_t(row) * group.pitch + s.first, s.width, col);
    *dst = result;
}

// Fuses FP8 row-scale restore, optional residual add, and LoRA expand across
// the full output width while keeping the intermediate BF16 rounding unchanged.
template<int Width, bool Residual>
__global__ void restore_expand_kernel(Group group, const uint32_t* __restrict__ ids,
                                      const float* __restrict__ low, const BF* raw,
                                      const float* __restrict__ scales, BF* y, int out) {
    const int row = blockIdx.x;
    const int col = (blockIdx.y * blockDim.x + threadIdx.x) * Width;
    if (col >= out) return;
    const size_t idx = size_t(row) * out + col;
    Pack<Width> result = *reinterpret_cast<const Pack<Width>*>(raw + idx);
    const float scale = scales[row];
    Pack<Width> add{};
    if constexpr (Residual) add = *reinterpret_cast<const Pack<Width>*>(y + idx);
    #pragma unroll
    for (int k = 0; k < Width; ++k)
        result.values[k] = BF(fmaf(float(result.values[k]), scale, float(add.values[k])));

    const auto id = ids[row];
    for (int i = 0; id && i < group.count; ++i) {
        const Slice s = group.slices[i];
        if (col < s.offset || col >= s.offset + s.width) continue;
        const Factors f = s.weights[id];
        if (f.rank)
            apply_delta<Width>(result, f, low + size_t(row) * group.pitch + s.first,
                               s.width, col - s.offset);
        break;
    }
    *reinterpret_cast<Pack<Width>*>(y + idx) = result;
}

struct Adapters {
    std::vector<std::unordered_map<std::string, Pair>> pending;
    std::vector<DeviceBuf> factors;
    DeviceBuf ids, low;
    int max_rank = 0;

    void load(uint32_t id, std::string name, const uint8_t* data, size_t bytes,
              uint32_t rows, uint32_t cols, uint32_t dtype, float scale) {
        const auto suffix = name.rfind(".lora_");
        if (!id || id > pending.size()+1 || suffix == std::string::npos ||
            (name.substr(suffix) != ".lora_A.weight" && name.substr(suffix) != ".lora_B.weight") ||
            !rows || !cols || dtype > 2 || !std::isfinite(scale) || scale <= 0 ||
            uint64_t(rows)*cols > INT_MAX || !data || bytes != uint64_t(rows)*cols*(dtype == 2 ? 4 : 2))
            throw std::runtime_error("invalid LoRA tensor: " + name);
        if (id > pending.size()) pending.emplace_back();
        const bool is_a = name[suffix+6] == 'A';
        name.resize(suffix);
        if (name.rfind("model.language_model.layers.", 0) == 0)
            name.erase(6, sizeof("language_model.") - 1);
        auto& pair = pending[id-1][name];
        auto& matrix = is_a ? pair.a : pair.b;
        if (matrix.rows || (pair.scale && scale != pair.scale))
            throw std::runtime_error("duplicate LoRA tensor or inconsistent scale: " + name);
        pair.scale = scale;
        matrix.rows = rows;
        matrix.cols = cols;
        size_t n = size_t(rows)*cols;
        matrix.data.resize(n);
        if (dtype == 2) {
            std::memcpy(matrix.data.data(), data, bytes);
        } else {
            auto decode = [&](auto value) {
                for (size_t i = 0; i < n; ++i) {
                    std::memcpy(&value, data + i * sizeof(value), sizeof(value));
                    matrix.data[i] = float(value);
                }
            };
            if (dtype == 0) decode(BF{});
            else decode(__half{});
        }
        for (float v : matrix.data)
            if (!std::isfinite(v)) throw std::runtime_error("non-finite LoRA weight: " + name);
    }

#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)
    template<class Encoder>
    void install_vision(Encoder& encoder, cudaStream_t stream) {
        for (size_t i = 0; i < pending.size(); ++i) {
            auto& entries = pending[i];
            for (auto it = entries.begin(); it != entries.end();) {
                const auto& name = it->first;
                const auto& pair = it->second;
                if (name.rfind("model.visual.", 0) != 0) { ++it; continue; }
                encoder.install_lora(i+1, name, [&](const DeviceBuf& base, int out, int in) {
                    pair.validate(name, out, in);
                    auto a = upload(pair.a.data), b = upload(pair.b.data);
                    DeviceBuf merged;
                    size_t n = size_t(in)*out;
                    merged.ensure(n*sizeof(BF));
                    merge_kernel<<<(n+255)/256, 256, 0, stream>>>(base.as<BF>(), a.as<float>(), b.as<float>(),
                        merged.as<BF>(), in, pair.a.rows, pair.scale, n);
                    check_cuda(cudaStreamSynchronize(stream), "merge vision LoRA");
                    return merged;
                });
                it = entries.erase(it);
            }
        }
    }

#endif

    // Keep the packed base projection. Each LoRA pair targets its original
    // output slice, so Q, K and V may have different weights or be absent.
    void bind(Group& group, const std::string& name, int in, int out, int offset) {
        std::vector<Factors> slots(pending.size()+1);
        int pitch = 0;
        for (size_t i = 0; i < pending.size(); ++i) {
            auto& entries = pending[i];
            auto it = entries.find(name);
            if (it == entries.end()) continue;
            const auto& pair = it->second;
            pair.validate(name, out, in);
            const int rank = pair.a.rows;
            std::vector<BF> a(pair.a.data.begin(), pair.a.data.end()), bt(pair.b.data.size());
            for (int j = 0; j < out; ++j)
                for (int r = 0; r < rank; ++r)
                    bt[r*out+j] = BF(pair.b.data[j*rank+r]);
            auto da = upload(a), db = upload(bt);
            slots[i+1] = {da.as<BF>(), db.as<BF>(), rank, pair.scale};
            factors.emplace_back(std::move(da));
            factors.emplace_back(std::move(db));
            pitch = std::max(pitch, rank);
            entries.erase(it);
        }
        if (!pitch) return;
        if (group.count == 3) throw std::runtime_error("too many packed LoRA projections");
        factors.emplace_back(upload(slots));
        group.slices[group.count++] = {factors.back().as<Factors>(), offset, out, group.pitch};
        group.pitch += pitch;
        group.width = std::max(group.width, out);
        group.aligned &= (out | offset) % 8 == 0;
        group.rank = std::max(group.rank, pitch);
        max_rank = std::max(max_rank, group.pitch);
    }

    void shrink(cudaStream_t stream, const Group& g, int rows, int in, const BF* x,
                bool parallel) const {
        // Leave room for the base GEMM when both kernels run concurrently.
        const bool tiled = rows > 32 && (parallel || int64_t(rows) * g.rank > 4096);
        if (tiled && g.rank >= 4 && g.rank <= 65535 * 8) {
            shrink_tiled<<<dim3(rows, (g.rank+7)/8, g.count), dim3(32, 2), 0, stream>>>(
                g, ids.as<uint32_t>(), x, low.as<float>(), rows, in);
        } else {
            const int warps = parallel ? 1 : std::min(g.rank, 8);
            const int blocks = std::min((g.rank - 1) / warps + 1, 65535);
            shrink_small<<<dim3(rows, blocks, g.count), dim3(32, warps), 0, stream>>>(
                g, ids.as<uint32_t>(), x, low.as<float>(), in);
        }
        check_cuda(cudaGetLastError(), "LoRA shrink");
    }

    void restore_expand(cudaStream_t stream, const Group& g, int rows, int out,
                        const BF* raw, const float* scales, BF* y, bool residual) const {
        const int width = g.expand_width(rows, out);
        constexpr int threads = 128;
        const int tile = threads * width;
        const dim3 grid(rows, (out + tile - 1) / tile);
        auto kernel = residual ? restore_expand_kernel<1, true> : restore_expand_kernel<1, false>;
        if (width == 2) kernel = residual ? restore_expand_kernel<2, true> : restore_expand_kernel<2, false>;
        if (width == 8) kernel = residual ? restore_expand_kernel<8, true> : restore_expand_kernel<8, false>;
        kernel<<<grid, threads, 0, stream>>>(g, ids.as<uint32_t>(), low.as<float>(), raw, scales, y, out);
        check_cuda(cudaGetLastError(), "FP8 LoRA restore/expand");
    }

    void expand_into(cudaStream_t stream, const Group& g, int rows, int out, DeviceBuf& y) const {
        const int width = g.expand_width(rows, out);
        constexpr int threads = 128;
        const int tile = threads * width;
        auto kernel = width == 2 ? expand<2> : width == 8 ? expand<8> : expand<1>;
        kernel<<<dim3(rows, (g.width+tile-1)/tile, g.count), threads, 0, stream>>>(
            g, ids.as<uint32_t>(), low.as<float>(), y.as<BF>(), out);
        check_cuda(cudaGetLastError(), "LoRA projection");
    }
};
} // namespace lora
