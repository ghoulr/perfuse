#pragma once

namespace glm5 {

constexpr int HC_DIM = 4096;
constexpr int HC_SPLITS = 16;
constexpr int HC_TILE = 2;
constexpr int HC_BLOCKS = (24 / HC_TILE) * (HC_SPLITS / 4);
constexpr float HC_EPS = 1e-6f;
constexpr float HC_RMS_EPS = 1e-5f;

struct HcRow {
    float partial[HC_SPLITS][25]; // 24 dot products and the squared stream norm
    float post[4];
    float comb[4][4]; // [source, destination]
};

struct HcScratch {
    DeviceBuf storage;

    HcRow* ensure(int rows) {
        storage.ensure(rows * sizeof(HcRow));
        return storage.as<HcRow>();
    }
};

__device__ __forceinline__ float hc_dot(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// One warp per K split, four warps per block. Consecutive blocks reuse
// the same pair of input rows across all 24 projections.
__global__ void hc_project(
    const float4* __restrict__ streams, const float4* __restrict__ fn,
    HcRow* __restrict__ scratch, int rows
) {
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x % HC_BLOCKS;
    const int split = (group % (HC_SPLITS / 4)) * 4 + (threadIdx.x >> 5);
    const int col = (group / (HC_SPLITS / 4)) * HC_TILE;
    const int row = blockIdx.x / HC_BLOCKS * HC_TILE;
    float dot[HC_TILE][HC_TILE] = {};
    float sq[HC_TILE] = {};
    #pragma unroll
    for (int k = 0; k < HC_DIM / HC_SPLITS; k += 32) {
        const int i = split * (HC_DIM / HC_SPLITS) + k + lane;
        float4 w[HC_TILE];
        #pragma unroll
        for (int j = 0; j < HC_TILE; ++j) w[j] = fn[(col + j) * HC_DIM + i];
        #pragma unroll
        for (int r = 0; r < HC_TILE; ++r) {
            const float4 x = streams[size_t(min(row + r, rows - 1)) * HC_DIM + i];
            #pragma unroll
            for (int j = 0; j < HC_TILE; ++j) dot[r][j] += hc_dot(x, w[j]);
            if (col == 0) sq[r] += hc_dot(x, x);
        }
    }
    #pragma unroll
    for (int r = 0; r < HC_TILE; ++r) {
        if (row + r >= rows) break;
        float* out = scratch[row + r].partial[split];
        #pragma unroll
        for (int j = 0; j < HC_TILE; ++j) {
            const float sum = warp_reduce_sum(dot[r][j]);
            if (lane == 0) out[col + j] = sum;
        }
        if (col == 0) {
            const float sum = warp_reduce_sum(sq[r]);
            if (lane == 0) out[24] = sum;
        }
    }
}

template<int Mask>
__device__ __forceinline__ float hc_xor(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    // The 4x4 Sinkhorn matrix fits in one DPP row. Keep its 40 reductions off LDS.
    constexpr int op = Mask == 1 ? 0xb1 : Mask == 2 ? 0x4e : 0x160 + Mask;
    return __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), op, 0xf, 0xf, true));
#else
    return __shfl_xor_sync(0xffffffff, v, Mask);
#endif
}

template<int Stride>
__device__ __forceinline__ float hc_sum4(float v) {
    v += hc_xor<Stride>(v);
    return v + hc_xor<2 * Stride>(v);
}

// The first 16 lanes hold a row-major 4x4 matrix. The initial row
// normalization is softmax + epsilon, followed by 20 column passes.
__device__ __forceinline__ float hc_sinkhorn(float logit) {
    float peak = fmaxf(logit, hc_xor<1>(logit));
    peak = fmaxf(peak, hc_xor<2>(peak));
    float v = expf(logit - peak);
    v = v / hc_sum4<1>(v) + HC_EPS;
    v /= hc_sum4<4>(v) + HC_EPS;
    for (int i = 1; i < 20; ++i) {
        v /= hc_sum4<1>(v) + HC_EPS;
        v /= hc_sum4<4>(v) + HC_EPS;
    }
    return v;
}

template<bool Head>
__global__ void hc_collapse(
    const float* __restrict__ streams, const __nv_bfloat16* __restrict__ norm,
    __half* __restrict__ x, HcRow* __restrict__ scratch,
    const float* __restrict__ base, const float* __restrict__ scale
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const size_t row = blockIdx.x;
    __shared__ float pre[4], sums[8];
    float logit = 0;
    if constexpr (!Head) {
        // The ninth warp handles gates and runs Sinkhorn alongside the collapse.
        if (tid >= 256) {
            const int c = lane < 16 ? 8 + lane : lane < 24 ? lane - 16 : 24;
            float sum = 0;
            #pragma unroll
            for (int s = 0; s < HC_SPLITS; ++s) sum += scratch[row].partial[s][c];
            const float sq = __shfl_sync(0xffffffff, sum, 24);
            const float inv = rsqrtf(sq / (4 * HC_DIM) + HC_RMS_EPS);
            if (lane < 24) logit = sum * inv * scale[c < 4 ? 0 : c < 8 ? 1 : 2] + base[c];
            if (lane >= 16 && lane < 20) pre[c] = 1.f / (1.f + expf(-logit)) + HC_EPS;
            if (lane >= 20 && lane < 24) scratch[row].post[c - 4] = 2.f / (1.f + expf(-logit));
        }
        __syncthreads();
    }

    float values[HC_DIM / 256];
    if (tid < 256) {
        const float* src = streams + row * 4 * HC_DIM;
        float sq = 0;
        #pragma unroll
        for (int i = 0; i < HC_DIM / 256; ++i) {
            const int d = tid + i * 256;
            float v = 0;
            #pragma unroll
            for (int h = 0; h < 4; ++h) v += src[h * HC_DIM + d] * (Head ? 0.25f : pre[h]);
            values[i] = v;
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) sums[tid >> 5] = sq;
    } else if constexpr (!Head) {
        const float v = hc_sinkhorn(logit);
        if (lane < 16) scratch[row].comb[lane / 4][lane % 4] = v;
    }
    __syncthreads();
    if (tid >= 256) return;
    const float sq = warp_reduce_sum(lane < 8 ? sums[lane] : 0.f);
    const float inv = rsqrtf(sq / HC_DIM + HC_RMS_EPS);
    #pragma unroll
    for (int i = 0; i < HC_DIM / 256; ++i) {
        const int d = tid + i * 256;
        x[row * HC_DIM + d] = __float2half(values[i] * inv * __bfloat162float(norm[d]));
    }
}

__global__ void hc_update(float* streams, const __half* y, const HcRow* scratch) {
    const size_t row = blockIdx.x / (HC_DIM / 256);
    const int d = blockIdx.x % (HC_DIM / 256) * 256 + threadIdx.x;
    float* dst = streams + row * 4 * HC_DIM + d;
    const float v = __half2float(y[row * HC_DIM + d]);
    float residual[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) residual[i] = dst[i * HC_DIM];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float z = scratch[row].post[j] * v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) z += scratch[row].comb[i][j] * residual[i];
        dst[j * HC_DIM] = z;
    }
}

struct Hc {
    DeviceBuf fn, base, scale, norm;

    template<class S>
    void load(S& st, const std::string& p, bool ffn) {
        const std::string key = p + (ffn ? "hc_ffn_" : "hc_attn_");
        fn = st.take_weight(key + "fn", {24, 4 * HC_DIM}, 2);
        base = st.take_weight(key + "base", {24}, 2);
        scale = st.take_weight(key + "scale", {3}, 2);
        norm = st.take_weight(p + (ffn ? "post_attention_layernorm.weight" : "input_layernorm.weight"),
                              {HC_DIM}, 0);
    }

    template<class S>
    void pre(S& st, const float* streams, __half* x, int rows) {
        HcRow* ws = st.glm.hc_scratch.ensure(rows);
        const auto* src = reinterpret_cast<const float4*>(streams);
        const int blocks = ((rows + HC_TILE - 1) / HC_TILE) * HC_BLOCKS;
        hc_project<<<blocks, 128, 0, st.stream>>>(src, fn.as<float4>(), ws, rows);
        hc_collapse<false><<<rows, 288, 0, st.stream>>>(
            streams, norm.as<__nv_bfloat16>(), x, ws, base.as<float>(), scale.as<float>());
    }

    template<class S>
    void post(S& st, float* streams, const __half* y, int rows) {
        hc_update<<<rows * (HC_DIM / 256), 256, 0, st.stream>>>(
            streams, y, st.glm.hc_scratch.storage.template as<HcRow>());
    }
};

struct HcHead {
    DeviceBuf norm;

    template<class S>
    void load(S& st) {
        norm = st.take_weight("model.norm.weight", {HC_DIM}, 0);
    }

    template<class S>
    void forward(S& st, const float* streams, __half* x, int rows) {
        hc_collapse<true><<<rows, 256, 0, st.stream>>>(
            streams, norm.as<__nv_bfloat16>(), x, nullptr, nullptr, nullptr);
    }
};

} // namespace glm5
