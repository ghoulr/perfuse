#pragma once

#include "glm5_hc.cuh"
#include "glm5_kda.cuh"
#include "glm5_mla.cuh"
#include "glm5_moe.cuh"

namespace glm5 {

constexpr int width = 4096, streams_per_token = 4, vocab = 154880, token_count = 154856;
constexpr int layer_count = 45, max_sequences = 4;

__global__ void expand(const __nv_bfloat16* table, const uint32_t* ids, const uint32_t* previous,
                       float* streams) {
    const int row = blockIdx.x;
    const int id = static_cast<int>(ids[row]);
    const uint32_t token = id < 0 ? previous[~id] : ids[row];
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = __bfloat162float(table[size_t(token) * width + j]);
        for (int s = 0; s < streams_per_token; ++s)
            streams[(size_t(row) * streams_per_token + s) * width + j] = v;
    }
}

// The EXL3 head includes padding to the next multiple of 128.
__global__ void mask_padding(__half* logits) {
    if (threadIdx.x < vocab - token_count)
        logits[size_t(blockIdx.x) * vocab + token_count + threadIdx.x] = __float2half(-INFINITY);
}

// KDA and MLA index projections. The K traversal and reduction tree are independent of Rows.
template<int Rows, int K>
__global__ void dense_gemv(const __half* __restrict__ w, const __half* __restrict__ x,
                         __half* __restrict__ y, int outputs) {
    constexpr int group = K == 4096 ? 256 : 32;
    constexpr int width = K == 4096 ? 8 : 4;
    using Pack = std::conditional_t<K == 4096, uint4, uint2>;
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / group;
    const int lane = threadIdx.x % group;
    float sums[Rows] = {};
    #pragma unroll
    for (int i = lane; i < K / width; i += group) {
        const auto wi = reinterpret_cast<const Pack*>(w)[col * (K / width) + i];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto xi = reinterpret_cast<const Pack*>(x)[r * (K / width) + i];
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                const float a = __half2float(reinterpret_cast<const __half*>(&wi)[j]);
                const float b = __half2float(reinterpret_cast<const __half*>(&xi)[j]);
                sums[r] = fmaf(a, b, sums[r]);
            }
        }
    }
    __shared__ float partial[Rows][8];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float s = warp_reduce_sum(sums[r]);
        if constexpr (K == 128) {
            if (!lane) y[r * outputs + col] = __float2half(s);
        } else {
            if (!(lane & 31)) partial[r][lane >> 5] = s;
        }
    }
    if constexpr (K == 4096) {
        __syncthreads();
        if (lane < 32) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float v = lane < 8 ? partial[r][lane] : 0.0f;
                #pragma unroll
                for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                if (!lane) y[r * outputs + col] = __float2half(v);
            }
        }
    }
}

inline bool try_dense_gemv(cudaStream_t stream, const __half* w, const __half* x,
                         __half* y, int rows, int inputs, int outputs) {
    if (!((inputs == 4096 && (outputs == 32 || outputs == 64 || outputs == 128)) ||
          (inputs == 128 && outputs == 8192))) return false;
    auto launch = [&](auto count) {
        constexpr int M = decltype(count)::value;
        if (inputs == 4096)
            dense_gemv<M, 4096><<<outputs, 256, 0, stream>>>(w, x, y, outputs);
        else
            dense_gemv<M, 128><<<outputs / 4, 128, 0, stream>>>(w, x, y, outputs);
    };
    switch (rows) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        default: return false;
    }
    check_cuda(cudaGetLastError(), "GLM dense GEMV");
    return true;
}

struct Layer {
    Hc attention, mlp;
    Kda kda;
    Mla mla;
    Ffn ffn;
};

struct Segment {
    int slot, pos, start, rows;
    const int32_t* tables = nullptr;
};

struct Engine {
    std::vector<Layer> layers;
    HcHead head;
    HcScratch hc_scratch;
    KdaScratch kda_scratch;
    MlaScratch mla_scratch;
    FfnScratch ffn_scratch;
    DeviceBuf streams_buf, input, output, selected;
    int length[max_sequences]{};

    template<class Layout>
    void init_pages(Layout& layout, int blocks, int block_size) {
        if (block_size != mla::page)
            throw std::runtime_error("GLM MLA requires 16-token pages");
        for (int i = 3; i < layer_count; i += 4)
            layers[i].mla.init_pages(layout, blocks);
    }

    bool release(int slot, cudaStream_t stream) {
        length[slot] = 0;
        for (int i = 3; i < layer_count; i += 4)
            if (!layers[i].mla.slots[slot].release(stream)) return false;
        return true;
    }

    template<class S>
    void load(S& st) {
        st.embed_tokens = st.take_weight("model.embed_tokens.weight", {vocab, width}, 0);
        layers.resize(layer_count);
        for (int i = 0; i < layer_count; ++i) {
            auto& l = layers[i];
            const auto p = "model.layers." + std::to_string(i) + ".";
            l.attention.load(st, p, false);
            l.mlp.load(st, p, true);
            if (i % 4 == 3) l.mla.load(st, p, i / 4 + 1);
            else l.kda.load(st, p);
            l.ffn.load(st, p, i);
        }
        head.load(st);
        st.lm_head = st.load_linear(width, {{"lm_head", vocab}});
        if (!st.raw_weights.empty())
            throw std::runtime_error("unexpected GLM weight: " + st.raw_weights.begin()->first);
    }

    template<class S>
    void ensure(S& st, size_t rows, size_t samples) {
        const size_t n = (rows + 15) & ~size_t(15);
        const size_t m = (samples + 15) & ~size_t(15);
        streams_buf.ensure(n * streams_per_token * width * sizeof(float));
        input.ensure(std::max(n, m) * width * sizeof(__half));
        output.ensure(n * width * sizeof(__half));
        selected.ensure(m * streams_per_token * width * sizeof(float));
        const size_t tile = std::min<size_t>(n, exl3::chunk_rows);
        const size_t head_tile = std::min<size_t>(m, exl3::chunk_rows);
        st.exl_scratch.ensure(st.stream, std::max(tile * 16384, head_tile * width),
                             std::max(tile * 24576, head_tile * vocab));
    }

    template<class S>
    void forward(S& st, const uint32_t* tokens, int rows, const Segment* segments, int count,
                 const uint32_t* indices, int samples, __half* logits) {
        ensure(st, rows, samples);
        auto* streams = streams_buf.as<float>();
        auto* x = input.as<__half>();
        auto* y = output.as<__half>();
        expand<<<rows, 256, 0, st.stream>>>(st.embed_tokens.template as<__nv_bfloat16>(), tokens,
                                           st.out_tokens_dev.template as<uint32_t>(), streams);
        for (int i = 0; i < layer_count; ++i) {
            auto& l = layers[i];
            l.attention.pre(st, streams, x, rows);
            for (int j = 0; j < count; ++j) {
                const auto& s = segments[j];
                const size_t off = size_t(s.start) * width;
                if (i % 4 == 3) l.mla.forward(st, x + off, y + off, s.rows, s.slot, s.pos, false, s.tables);
                else l.kda.forward(st, x + off, y + off, s.rows, s.slot, s.pos);
            }
            l.attention.post(st, streams, y, rows);
            l.mlp.pre(st, streams, x, rows);
            l.ffn.forward(st, x, y, rows, 0, 0);
            l.mlp.post(st, streams, y, rows);
        }
        if (samples) {
            if (indices) {
                qwen4::gather_streams_kernel<<<samples, 256, 0, st.stream>>>(
                    streams, indices, selected.as<float>(), streams_per_token * width);
                streams = selected.as<float>();
            }
            head.forward(st, streams, x, samples);
            st.glm_linear(st.lm_head, x, logits, samples);
            mask_padding<<<samples, 32, 0, st.stream>>>(logits);
        }
        check_cuda(cudaGetLastError(), "GLM forward");
    }
};

} // namespace glm5
