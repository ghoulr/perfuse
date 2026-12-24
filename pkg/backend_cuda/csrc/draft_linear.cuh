#pragma once

// Group-wise INT4 weights for the proposer only. Target projections and
// verification keep the checkpoint's precision.
namespace eagle {
// Each warp owns 16 rows and 128 consecutive weights per row.
// Keep four pairs in the lane order of an m16n8k16 MMA instruction.
template<class T>
__global__ void compress(const T* w, uint32_t* packed, float2* scales, int width) {
    int n = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (n >= width / 16) return;
    int row = n * 16 + lane / 4, col = blockIdx.y * 128 + (lane % 4) * 2;
    float v[8][4][2], maxv[2] = {};
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        #pragma unroll
        for (int f = 0; f < 4; f++) {
            auto p = w + size_t(row + (f % 2) * 8) * gridDim.y * 128 + col + k * 16 + (f / 2) * 8;
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                float x = float(p[i]);
                v[k][f][i] = x;
                maxv[f % 2] = fmaxf(maxv[f % 2], fabsf(x));
            }
        }
    }
    #pragma unroll
    for (int f = 0; f < 2; f++) {
        maxv[f] = fmaxf(maxv[f], __shfl_xor_sync(0xffffffff, maxv[f], 1));
        maxv[f] = fmaxf(maxv[f], __shfl_xor_sync(0xffffffff, maxv[f], 2));
    }
    size_t tile = size_t(n) * gridDim.y + blockIdx.y;
    if (!(lane & 3)) scales[tile * 8 + lane / 4] = make_float2(maxv[0] / 7.f, maxv[1] / 7.f);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        uint32_t code = 0;
        #pragma unroll
        for (int f = 0; f < 4; f++) {
            #pragma unroll
            for (int i = 0; i < 2; i++) {
                // Multiply first to preserve exact half-integer ties.
                float q = maxv[f % 2] ? (v[k][f][i] * 7.f) / maxv[f % 2] : 0;
                code |= uint32_t(max(-8, min(7, __float2int_rn(q))) + 8) << (4 * f + 16 * i);
            }
        }
        packed[tile * 256 + (k / 4) * 128 + lane * 4 + k % 4] = code;
    }
}

template<class T>
__device__ __forceinline__ uint32_t nibbles(uint32_t code) {
    constexpr bool fp16 = std::is_same_v<T, __half>;
    // At 1024 in FP16 and 128 in BF16 the spacing is exactly one.
    // Set the low four mantissa bits, then remove the base and zero point.
    uint32_t bits = (code & 0x000f000fu) | (fp16 ? 0x64006400u : 0x43004300u);
    if constexpr (fp16) {
        __half2 raw(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
        auto result = __hsub2(raw, pack2<T>(1032, 1032));
        return pair_bits(result.x, result.y);
    } else {
        __nv_bfloat162 raw(__ushort_as_bfloat16(bits), __ushort_as_bfloat16(bits >> 16));
        auto result = __hsub2(raw, pack2<T>(136, 136));
        return pair_bits(result.x, result.y);
    }
}

// The transposed product puts 16 weight rows in operand A and up to
// eight draft rows in B. Scale each 128-weight dot product in FP32.
template<class T, int Warps>
__global__ void mul4(const T* x, const uint32_t* packed, const float2* scales, T* y, int rows, int groups, bool add) {
    x += size_t(blockIdx.y)*8*groups*128;
    y += size_t(blockIdx.y)*8*gridDim.x*16;
    rows -= blockIdx.y*8;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, i = lane / 4;
    int col = blockIdx.x * 16 + i;
    float acc[4] = {};
    const uint32_t* act = reinterpret_cast<const uint32_t*>(x) + min(i, rows - 1) * groups * 64 + lane % 4;
    for (int g = warp; g < groups; g += Warps) {
        size_t tile = size_t(blockIdx.x) * groups + g;
        auto scale = scales[tile * 8 + i];
        const uint4* w = reinterpret_cast<const uint4*>(packed) + tile * 64 + lane;
        uint4 lo = w[0], hi = w[32];
        uint32_t bits[] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        float dot[4] = {};
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            uint32_t pair = bits[k];
            uint32_t a[4];
            #pragma unroll
            for (int f = 0; f < 4; f++) a[f] = nibbles<T>(pair >> (4 * f));
            mma_m16n8k16<T>(dot, a, act[g * 64 + k * 8], act[g * 64 + k * 8 + 4]);
        }
        #pragma unroll
        for (int j = 0; j < 4; j++) acc[j] += dot[j] * (j < 2 ? scale.x : scale.y);
    }
    __shared__ float4 tmp[Warps - 1][32];
    if (warp > 0) tmp[warp - 1][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (warp) return;
    #pragma unroll
    for (int w = 0; w < Warps - 1; w++) {
        float4 p = tmp[w][lane];
        acc[0] += p.x;
        acc[1] += p.y;
        acc[2] += p.z;
        acc[3] += p.w;
    }
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        int row = (lane % 4) * 2 + j % 2;
        if (row < rows) {
            size_t index = size_t(row) * (gridDim.x * 16) + col + j / 2 * 8;
            y[index] = T(acc[j] + (add ? float(y[index]) : 0.f));
        }
    }
}

struct DraftLinear {
    int inputs, outputs;
    DeviceBuf dense, packed, scales;

    template<class M>
    void load(M& model, Linear op, bool prefill = false) {
        inputs = op.inputs;
        outputs = op.outputs;
        if (inputs % 128 == 0 && inputs / 128 <= 65535 && outputs % 16 == 0) {
            size_t size = size_t(inputs) * outputs;
            packed.ensure(size / 2);
            scales.ensure(size / 128 * sizeof(float));
            auto pack = [&](auto* w) {
                compress<<<dim3((outputs + 63) / 64, inputs / 128), 128, 0, model.stream>>>(
                    w, packed.as<uint32_t>(), scales.as<float2>(), outputs);
            };
            if (model.use_exl3) pack(op.weight.as<__half>());
            else pack(op.weight.as<__nv_bfloat16>());
            check_cuda(cudaGetLastError(), "pack EAGLE3 weights");
        }
        // Only the two prompt projections need a large GEMM.
        if (prefill || !packed.ptr) dense = std::move(op.weight);
    }

    template<class T, class M>
    void project(M& model, int rows, const T* x, T* y, bool add = false, bool prefill = false) const {
        if ((prefill && rows > 8) || !packed.ptr) {
            model.run_cublas_gemm(rows, outputs, inputs, x, dense.ptr, y, add);
            return;
        }
        auto kernel = outputs < 8192 ? mul4<T, 16> : mul4<T, 4>;
        int threads = outputs < 8192 ? 512 : 128;
        kernel<<<dim3(outputs / 16, (rows+7)/8), threads, 0, model.stream>>>(
            x, packed.as<uint32_t>(), scales.as<float2>(), y, rows, inputs / 128, add);
    }
};
} // namespace eagle
