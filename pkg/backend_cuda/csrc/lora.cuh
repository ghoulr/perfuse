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
    bool empty() const { return !count; }
};

__global__ void shrink(Group group, const uint32_t* ids, const BF* x, float* low, int in) {
    int row = blockIdx.x;
    const Slice s = group.slices[blockIdx.z];
    const Factors f = s.weights[ids[row]];
    x += size_t(row) * in;
    for (int r = blockIdx.y; r < f.rank; r += gridDim.y) {
        const BF* a = f.a + r * in;
        float sum = 0;
        int j = threadIdx.x;
        // Issue independent loads in groups without changing the FP32 reduction order.
        for (; j + 7 * 32 < in; j += 8 * 32) {
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                sum = fmaf(float(x[j + k * 32]), float(a[j + k * 32]), sum);
        }
        for (; j < in; j += 32) sum = fmaf(float(x[j]), float(a[j]), sum);
        sum = warp_reduce_sum(sum);
        if (!threadIdx.x) low[size_t(row) * group.pitch + s.first + r] = sum;
    }
}

__global__ void expand(Group group, const uint32_t* ids, const float* low, BF* y, int stride) {
    int row = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    const Slice s = group.slices[blockIdx.z];
    if (col >= s.width) return;
    const Factors f = s.weights[ids[row]];
    if (!f.rank) return;
    low += size_t(row) * group.pitch + s.first;
    float sum = 0;
    int r = 0;
    for (; r + 7 < f.rank; r += 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            sum = fmaf(low[r+k], float(f.bt[(r+k)*s.width + col]), sum);
    }
    for (; r < f.rank; ++r) sum = fmaf(low[r], float(f.bt[r*s.width + col]), sum);
    BF& dst = y[size_t(row) * stride + s.offset + col];
    dst = BF(fmaf(sum, f.scale, float(dst)));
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
            std::vector<uint16_t> bits(n);
            std::memcpy(bits.data(), data, bytes);
            for (size_t i = 0; i < n; ++i)
                matrix.data[i] = dtype == 0 ? float(BF(__nv_bfloat16_raw{bits[i]}))
                                            : float(__half(__half_raw{bits[i]}));
        }
        for (float v : matrix.data)
            if (!std::isfinite(v)) throw std::runtime_error("non-finite LoRA weight: " + name);
    }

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
        group.rank = std::max(group.rank, pitch);
        max_rank = std::max(max_rank, group.pitch);
    }

    void apply(cudaStream_t stream, const Group& g, int rows, int in, int out,
               const DeviceBuf& x, DeviceBuf& y) const {
        shrink<<<dim3(rows, std::min(g.rank, 65535), g.count), 32, 0, stream>>>(
            g, ids.as<uint32_t>(), x.as<BF>(), low.as<float>(), in);
        expand<<<dim3(rows, (g.width+255)/256, g.count), 256, 0, stream>>>(
            g, ids.as<uint32_t>(), low.as<float>(), y.as<BF>(), out);
        check_cuda(cudaGetLastError(), "LoRA projection");
    }
};
} // namespace lora
