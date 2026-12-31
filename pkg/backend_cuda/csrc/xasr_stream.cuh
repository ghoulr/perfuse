#pragma once
namespace xasr {
__device__ inline float swoosh(float x, bool left);
__device__ inline void store_result(Linear w, float* y, int r, int j, float v) {
    float val = fmaf(v, w.scale[j], w.bias[j]);
    auto& target = y[r * w.out + j];
    target = w.residual ? target + val : w.activate ? swoosh(val, true) : val;
}
template <int R> __global__ void fp8_dot(Linear w, const float* __restrict__ x, float* __restrict__ y) {
    int j = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (j >= w.out)
        return;
    int lane = threadIdx.x % 32;
    float acc[R] = {};
    for (int k = lane; k < w.in / 4; k += 32) {
        int i = j * (w.in / 4) + k;
        unsigned v = reinterpret_cast<const unsigned*>(w.weight)[i];
        float2 lo = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(v & 65535, __NV_E4M3)));
        float2 hi = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(v >> 16, __NV_E4M3)));

#pragma unroll
        for (int r = 0; r < R; ++r) {
            auto a = reinterpret_cast<const float4*>(x)[r * (w.in / 4) + k];
            acc[r] = fmaf(a.w, hi.y, fmaf(a.z, hi.x, fmaf(a.y, lo.y, fmaf(a.x, lo.x, acc[r]))));
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off; off /= 2)
            acc[r] += __shfl_down_sync(0xffffffff, acc[r], off);
        if (!lane)
            store_result(w, y, r, j, acc[r]);
    }
}
// Each block owns 16 columns. Read all old rows before overwriting the window.
template <int N>
__global__ void shift_history(float* p, const float* input, int left, int rows, int d, int step) {
    int col = blockIdx.x * 16 + threadIdx.x % 16;
    int start = threadIdx.x / 16;

    float r[N];
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int t = start + i * 16;
        if (t < left + rows)
            r[i] = t < left ? p[(t + step) * d + col] : input[(t - left) * d + col];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < N; ++i) {
        int t = start + i * 16;
        if (t < left + rows)
            p[t * d + col] = r[i];
    }
}

// Each warp consumes 32 columns of prepacked FP8 weights. Preserve the input
// dynamic range in FP16 and accumulate two m16n8k16 products in FP32.
__device__ inline unsigned fp8_pair(unsigned bits) {
    auto h = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
#if defined(__HIP_PLATFORM_AMD__)
    return unsigned(h.x.x) | (unsigned(h.y.x) << 16);
#else
    return unsigned(h.x) | (unsigned(h.y) << 16);
#endif
}

__global__ void tensor_project(Linear w, const float* x, float* y, int rows) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int group = lane / 4, pair = lane % 4;
    float z[4] = {};
    if (warp < w.in / 32) {
        int offset = (blockIdx.x * (w.in / 32) + warp) * 32 + lane;
        uint4 q = reinterpret_cast<const uint4*>(w.weight)[offset];
        const unsigned data[4] = {q.x, q.y, q.z, q.w};
        const float* input = x + (group & (rows - 1)) * w.in + warp * 32 + pair * 2;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            unsigned lo = data[t * 2], hi = data[t * 2 + 1];
            unsigned a[4] = {fp8_pair(lo), fp8_pair(lo >> 16), fp8_pair(hi), fp8_pair(hi >> 16)};
            auto p = input + t * 16;
            mma_m16n8k16<half>(z, a, pair_bits<half>(p[0], p[1]), pair_bits<half>(p[8], p[9]));
        }
    }
    __shared__ float4 sums[8][32];
    sums[warp][lane] = make_float4(z[0], z[1], z[2], z[3]);
    __syncthreads();
    if (warp != 0)
        return;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        auto v = sums[i][lane];
        z[0] += v.x;
        z[1] += v.y;
        z[2] += v.z;
        z[3] += v.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = pair * 2 + i % 2;
        if (r < rows)
            store_result(w, y, r, blockIdx.x * 16 + group + i / 2 * 8, z[i]);
    }
}

inline void project_fp8(cudaStream_t stream, Linear w, int rows, const float* x, float* y) {
    if (w.in <= 256 && w.in % 32 == 0 && w.out % 16 == 0) {
        tensor_project<<<w.out / 16, 256, 0, stream>>>(w, x, y, rows);
        return;
    }
    // Narrow frame batches with long reductions benefit from one warp per output.
    int blocks = (w.out + 3) / 4;
    switch (rows) {
    case 1:
        fp8_dot<1><<<blocks, 128, 0, stream>>>(w, x, y);
        break;
    case 2:
        fp8_dot<2><<<blocks, 128, 0, stream>>>(w, x, y);
        break;
    case 4:
        fp8_dot<4><<<blocks, 128, 0, stream>>>(w, x, y);
        break;
    case 8:
        fp8_dot<8><<<blocks, 128, 0, stream>>>(w, x, y);
        break;
    default:
        throw std::runtime_error("invalid streaming projection");
    }
}

struct StreamCache {
    DeviceBuf data;
    size_t used = 0;
    void allocate() { data.ensure(5 << 20); }
    bool enabled() const { return data.ptr != nullptr; }
    int* index() { return data.as<int>(); }

    const float* slide(const float* input, int left, int rows, int width, int step, cudaStream_t stream) {
        if (!enabled())
            return input;
        auto* p = data.as<float>() + 16 + used;
        used += (left + rows) * width;
        if ((used + 16) * sizeof(float) > data.bytes || width % 16 || left + rows > 112)
            throw std::runtime_error("invalid streaming cache layout");
        if (left + rows <= 16)
            shift_history<1><<<width / 16, 256, 0, stream>>>(p, input, left, rows, width, step);
        else if (left + rows <= 32)
            shift_history<2><<<width / 16, 256, 0, stream>>>(p, input, left, rows, width, step);
        else
            shift_history<7><<<width / 16, 256, 0, stream>>>(p, input, left, rows, width, step);
        return p + left * width;
    }
};

} // namespace xasr
