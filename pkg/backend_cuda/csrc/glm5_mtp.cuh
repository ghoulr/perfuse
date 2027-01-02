#pragma once

namespace glm5 {
namespace nextn {

using Bf = __nv_bfloat16;

__global__ void expand_ape(const Bf* src, float* dst) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = __bfloat162float(src[i]);
}

// Adapt the unquantized NextN layer to the existing MLA projection layout.
template<class S>
struct Loader {
    S& st;
    cudaStream_t stream;

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> shape, uint32_t dtype) {
        auto w = st.take_weight(key, shape, 0);
        if (dtype == 1) {
            convert_16bit_weight_inplace_kernel<true><<<256, 256, 0, stream>>>(
                w.template as<uint16_t>(), w.bytes / 2);
        } else if (dtype == 2) {
            DeviceBuf out;
            out.ensure(w.bytes * 2);
            expand_ape<<<mla::group, mla::idx_dim, 0, stream>>>(w.template as<Bf>(), out.as<float>());
            return out;
        }
        return w;
    }

    Linear load_linear(int inputs, std::initializer_list<Projection> group) {
        if (group.size() != 1) throw std::runtime_error("expected one GLM NextN projection");
        const auto& p = *group.begin();
        Linear w;
        w.inputs = inputs;
        w.outputs = p.outputs;
        w.weight = take_weight(p.name + ".weight", {p.outputs, inputs}, 1);
        return w;
    }
};

__global__ void pair_inputs(const Bf* table, const uint32_t* ids, const __half* hidden,
                            const Bf* enorm, const Bf* hnorm, __half* out) {
    const int row = blockIdx.x / 2;
    const bool h = blockIdx.x % 2;
    const Bf* norm = h ? hnorm : enorm;
    table += size_t(ids[row]) * width;
    hidden += row * width;
    out += blockIdx.x * width;
    float values[width / 256], sum = 0;
    #pragma unroll
    for (int j = 0; j < width / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        float v = h ? __half2float(hidden[i]) : __bfloat162float(table[i]);
        values[j] = v;
        sum += v * v;
    }
    float inv = rsqrtf(mla::reduce(sum) / width + 1e-5f);
    #pragma unroll
    for (int j = 0; j < width / 256; ++j) {
        int i = j * 256 + threadIdx.x;
        out[i] = __float2half(values[j] * inv * __bfloat162float(norm[i]));
    }
}

// E4M3FN weights with one FP32 scale per output row. Keep the scale vector
// after the packed matrix so each projection has one allocation.
__global__ void pack_expert(const Bf* src, uint8_t* dst, int inputs) {
    int row = blockIdx.x;
    float* scales = reinterpret_cast<float*>(dst + gridDim.x * inputs);
    src += row * inputs;
    dst += row * inputs;
    float amax = 0;
    for (int i = threadIdx.x; i < inputs; i += blockDim.x)
        amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
    amax = mla::reduce<true>(amax);
    float scale = amax > 0 ? amax / 448.0f : 1.0f;
    if (!threadIdx.x) scales[row] = scale;
    for (int i = threadIdx.x; i < inputs; i += blockDim.x)
        dst[i] = __nv_cvt_float_to_fp8(__bfloat162float(src[i]) / scale, __NV_SATFINITE, __NV_E4M3);
}

template<bool FP8>
using WeightPack = std::conditional_t<FP8, uint2, uint4>;

template<bool FP8>
__device__ __forceinline__ float unpack(const WeightPack<FP8>& pack, int k) {
    if constexpr (FP8) {
        // Finite E4M3 values embed exactly into FP16 with exponent bias shifted by 8.
        unsigned v = reinterpret_cast<const uint8_t*>(&pack)[k];
        return __half2float(__ushort_as_half(((v & 128) << 8) | ((v & 127) << 7)));
    } else {
        return __bfloat162float(reinterpret_cast<const Bf*>(&pack)[k]);
    }
}

__device__ __forceinline__ float row_scale(const void* w, int row) {
    auto* scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w) + width * moe::I);
    return scales[row] * 256.f;
}

struct Expert {
    const void *gate, *up, *down;
};

template<bool Down, bool FP8>
__global__ void project(const Expert* table, const int* ids, const __half* x, __half* gate, float* down) {
    constexpr int inputs = Down ? moe::I : width;
    const int route = blockIdx.y;
    const Expert e = table[route == moe::K ? moe::E : ids[route]];
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if constexpr (Down) x = gate + route * inputs;
    using Pack = WeightPack<FP8>;
    const auto* matrix = static_cast<const Pack*>(Down ? e.down : e.gate);
    float a = 0, b = 0;
    for (int i = threadIdx.x % 32; i < inputs / 8; i += 32) {
        const int j = col * (inputs / 8) + i;
        Pack w = matrix[j];
        uint4 v = reinterpret_cast<const uint4*>(x)[i];
        Pack u;
        if constexpr (!Down) u = static_cast<const Pack*>(e.up)[j];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float val = __half2float(reinterpret_cast<const __half*>(&v)[k]);
            a = fmaf(unpack<FP8>(w, k), val, a);
            if constexpr (!Down) b = fmaf(unpack<FP8>(u, k), val, b);
        }
    }
    a = warp_reduce_sum(a);
    if constexpr (!Down) b = warp_reduce_sum(b);
    if (threadIdx.x % 32 == 0) {
        if constexpr (FP8) {
            a *= row_scale(matrix, col);
            if constexpr (!Down) b *= row_scale(e.up, col);
        }
        if constexpr (Down) down[route * width + col] = a;
        else gate[route * moe::I + col] = moe::swiglu(a, b);
    }
}

__global__ void residual(__half* input, __half* skip) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    input[i] = skip[i] = __hadd(input[i], skip[i]);
}

__global__ void merge(const float* down, const float* scores, const __half* skip, __half* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = down[moe::K * width + i] + __half2float(skip[i]);
    for (int k = 0; k < moe::K; ++k) sum += scores[k] * down[k * width + i];
    out[i] = __float2half(sum);
}

__global__ void propose(const __half* logits, uint32_t* id) {
    __shared__ float values[256];
    __shared__ uint32_t ids[256];
    row_argmax_256(logits, token_count, values, ids);
    if (!threadIdx.x) *id = ids[0];
}

__global__ void set_anchor(uint32_t* dst, uint32_t id) {
    *dst = id;
}

__global__ void save_hidden(const __half* target, const int* count, __half* last) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    last[i] = target[(*count - 1) * width + i];
}

} // namespace nextn

struct Mtp {
    Mla attention;
    const bool fp8 = [] {
        const char* value = std::getenv("PERFUSE_GLM5_MTP_FP8");
        if (!value || std::strcmp(value, "1") == 0) return true;
        if (std::strcmp(value, "0") == 0) return false;
        throw std::runtime_error("PERFUSE_GLM5_MTP_FP8 must be 0 or 1");
    }();
    DeviceBuf staging;
    WeightArena packed;

    DeviceBuf upload_fp8(const uint8_t* data, const std::vector<int64_t>& shape, cudaStream_t stream) {
        if (shape.size() != 2 || !((shape[0] == width && shape[1] == moe::I) ||
                                  (shape[0] == moe::I && shape[1] == width)))
            throw std::runtime_error("unexpected GLM MTP expert shape");
        constexpr size_t elems = width * moe::I;
        staging.ensure(elems * sizeof(nextn::Bf));
        // Fit 17 matrices per slab, including the largest scale vector (867 matrices total).
        constexpr size_t slab = 17 * (elems + width * sizeof(float));
        auto buf = packed.try_alloc(elems + shape[0] * sizeof(float), slab);
        if (!buf.ptr) throw std::runtime_error("insufficient device memory for GLM MTP FP8 experts");
        check_cuda(cudaMemcpyAsync(staging.ptr, data, staging.bytes, cudaMemcpyHostToDevice, stream),
                   "stage GLM MTP weights");
        nextn::pack_expert<<<shape[0], 256, 0, stream>>>(staging.as<nextn::Bf>(), buf.as<uint8_t>(), shape[1]);
        check_cuda(cudaStreamSynchronize(stream), "pack GLM MTP FP8 expert");
        return buf;
    }

    DeviceBuf enorm, hnorm, eh, pre, post, norm, router, bias, table;
    std::vector<DeviceBuf> weights;
    DeviceBuf previous, pairs, projected, hidden, skip, routed, intermediate, down;
    PinnedBuf host_pages;
    DeviceBuf pages;

    template<class S>
    const int32_t* upload_tables(S& st, const PerfuseCudaSpecSeq& s, const int32_t* tables, size_t len) {
        const size_t blocks = (size_t(s.kv_position) + s.drafts) / mla::page + 1;
        if (!tables || size_t(s.block_offset) + s.block_count > len ||
            s.block_count < blocks || blocks > st.num_kv_blocks)
            throw std::runtime_error("invalid GLM round block table");
        tables += s.block_offset;
        for (size_t i = 0; i < blocks; ++i)
            if (uint32_t(tables[i]) >= st.num_kv_blocks)
                throw std::runtime_error("invalid GLM round physical block id");
        const size_t bytes = blocks * sizeof(int32_t);
        // Only one round can be pending. Reserve the full table on the first round.
        host_pages.ensure(st.num_kv_blocks * sizeof(int32_t));
        pages.ensure(host_pages.bytes);
        std::memcpy(host_pages.ptr, tables, bytes);
        check_cuda(cudaMemcpyAsync(pages.ptr, host_pages.ptr, bytes, cudaMemcpyHostToDevice, st.stream),
                   "upload GLM round block table");
        return pages.as<int32_t>();
    }

    template<class S>
    void load(S& st) {
        using namespace nextn;
        staging.reset();
        const std::string p = "model.layers.45.";
        Loader<S> loader{st, st.stream};
        attention.load(loader, p);
        enorm = st.take_weight(p + "enorm.weight", {width});
        hnorm = st.take_weight(p + "hnorm.weight", {width});
        pre = st.take_weight(p + "input_layernorm.weight", {width});
        post = st.take_weight(p + "post_attention_layernorm.weight", {width});
        norm = st.take_weight(p + "shared_head.norm.weight", {width});
        eh = loader.take_weight(p + "eh_proj.weight", {width, 2 * width}, 1);
        router = loader.take_weight(p + "mlp.gate.weight", {moe::E, width}, 1);
        bias = st.take_weight(p + "mlp.gate.e_score_correction_bias", {moe::E}, 2);
        Expert experts[moe::E + 1];
        for (int i = 0; i <= moe::E; ++i) {
            const auto name = p + "mlp." + (i == moe::E ? "shared_experts." : "experts." + std::to_string(i) + ".");
            auto take = [&](const char* key, int out, int in) {
                weights.push_back(st.take_weight(name + key, {out, in}));
                return weights.back().ptr;
            };
            experts[i] = {take("gate_proj.weight", moe::I, width), take("up_proj.weight", moe::I, width),
                          take("down_proj.weight", width, moe::I)};
        }
        table.ensure(sizeof(experts));
        check_cuda(cudaMemcpy(table.ptr, experts, sizeof(experts), cudaMemcpyHostToDevice), "GLM MTP experts");
        previous.ensure(max_sequences * width * sizeof(__half));
        pairs.ensure(mla::chunk * 2 * width * sizeof(__half));
        projected.ensure(mla::chunk * width * sizeof(__half));
        hidden.ensure((mla::chunk + 1) * width * sizeof(__half));
        skip.ensure(width * sizeof(__half));
        routed.ensure((moe::E + moe::K * 2) * sizeof(float));
        intermediate.ensure((moe::K + 1) * moe::I * sizeof(__half));
        down.ensure((moe::K + 1) * width * sizeof(float));
    }

    __half* last(int slot) { return previous.as<__half>() + slot * width; }

    template<class S>
    void run(S& st, const uint32_t* ids, const __half* target, int rows, int slot, int pos,
             const int32_t* tables, __half* logits = nullptr) {
        using namespace nextn;
        auto stream = st.stream;
        auto* x = projected.as<__half>();
        auto* y = hidden.as<__half>();
        pair_inputs<<<2 * rows, 256, 0, stream>>>(st.embed_tokens.template as<Bf>(), ids, target,
            enorm.as<Bf>(), hnorm.as<Bf>(), pairs.as<__half>());
        st.glm_dense(eh.as<__half>(), pairs.as<__half>(), x, rows, 2 * width, width);
        if (logits) check_cuda(cudaMemcpyAsync(skip.ptr, x, skip.bytes, cudaMemcpyDeviceToDevice, stream),
                               "save GLM MTP residual");
        mla::rms<width><<<rows, 256, 0, stream>>>(x, pre.as<Bf>());
        attention.forward<true>(st, x, y, rows, slot, pos, !logits, tables);
        if (!logits) return;

        residual<<<width / 256, 256, 0, stream>>>(y, skip.as<__half>());
        mla::rms<width><<<1, 256, 0, stream>>>(y, post.as<Bf>());
        auto* scores = routed.as<float>();
        auto* routes = scores + moe::E;
        auto* indices = routed.as<int>() + moe::E + moe::K;
        qwen4::moe_router_logits_kernel<1><<<moe::E, 128, 0, stream>>>(y, router.as<__half>(), scores, 1, width, moe::E);
        moe::route<<<1, 32, 0, stream>>>(scores, bias.as<float>(), indices, routes);
        auto* act = intermediate.as<__half>();
        auto up = fp8 ? project<false, true> : project<false, false>;
        auto reduce = fp8 ? project<true, true> : project<true, false>;
        up<<<dim3(moe::I / 8, moe::K + 1), 256, 0, stream>>>(table.as<Expert>(), indices, y, act, nullptr);
        reduce<<<dim3(width / 8, moe::K + 1), 256, 0, stream>>>(table.as<Expert>(), indices, y, act, down.as<float>());
        merge<<<width / 256, 256, 0, stream>>>(down.as<float>(), routes, skip.as<__half>(), y);
        mla::rms<width><<<1, 256, 0, stream>>>(y, norm.as<Bf>());
        st.glm_linear(st.lm_head, y, logits, 1);
        check_cuda(cudaGetLastError(), "compute GLM MTP logits");
    }

    // Pair target hidden state i with token i+1, carrying one row across prompt chunks.
    template<class S>
    void prefill(S& st, const Segment& s, const uint32_t* history) {
        const auto* ids = history + size_t(s.slot) * st.cfg.max_seq_len + s.pos;
        auto* h = hidden.as<__half>();
        auto copy = [&](const __half* src, __half* dst) {
            check_cuda(cudaMemcpyAsync(dst, src, width * sizeof(__half), cudaMemcpyDeviceToDevice, st.stream),
                       "carry GLM MTP hidden state");
        };
        if (s.pos) copy(last(s.slot), h);
        for (int i = 0; i < s.rows; i += mla::chunk) {
            int n = std::min(mla::chunk, s.rows - i);
            const auto* streams = st.glm.streams_buf.template as<float>() + size_t(s.start + i) * streams_per_token * width;
            st.glm.head.forward(st, streams, h + width, n);
            int start = (s.pos + i == 0);
            if (n > start)
                run(st, ids + i + start, h + start * width, n - start, s.slot, s.pos + i + start - 1, s.tables);
            copy(h + n * width, i + n == s.rows ? last(s.slot) : h);
        }
    }
};

} // namespace glm5
