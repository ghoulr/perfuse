#pragma once

// Format reference: ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
// See LICENSE.exllamav3 for the upstream attribution and terms.

// EXL3 stores a cyclic bitstream per 16x16 tensor-core tile. The bitstream
// stays packed in VRAM. Each warp expands just the fragments it consumes.
namespace exl3 {
using fp16 = __half;

__global__ void embed(const fp16* table, const uint32_t* tokens, float* hidden, int width,
                      const uint32_t* previous) {
    int32_t id = static_cast<int32_t>(tokens[blockIdx.x]);
    uint32_t token = id < 0 ? previous[~id] : static_cast<uint32_t>(id);
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        hidden[size_t(blockIdx.x)*width+j] = float(table[size_t(token)*width+j]);
    }
}

// EXL3 keeps the residual in FP32. Only round after normalization and scaling.
__global__ void normalize(const float* hidden, const fp16* weight, fp16* output, int width, float eps,
                          const uint32_t* indices = nullptr) {
    int row = indices ? indices[blockIdx.x] : blockIdx.x;
    const auto* x = hidden + size_t(row) * width;
    float squares = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) squares += x[i]*x[i];
    __shared__ float sums[8];
    squares = warp_reduce_sum(squares);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = squares;
    __syncthreads();
    int lane = threadIdx.x & 31;
    float inv = rsqrtf(warp_reduce_sum(lane < 8 ? sums[lane] : 0.f) / width + eps);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        output[size_t(blockIdx.x)*width+i] = __float2half(x[i] * inv * float(weight[i]));
    }
}

__global__ void unpack_signs(const uint16_t* packed, fp16* scale, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) scale[i] = (packed[i/16] >> (i%16) & 1) ? __float2half(-1.f) : __float2half(1.f);
}

struct Matrix {
    DeviceBuf trellis, suh, svh;
    int outputs, rate2, codebook;
};

__device__ __forceinline__ uint32_t pack(fp16 a, fp16 b) {
    return __half_as_ushort(a) | (uint32_t(__half_as_ushort(b)) << 16);
}

__device__ __forceinline__ fp16 decode(uint16_t index, int book) {
    if (book == 2) {
        // mul1 maps the unsigned byte sum into a centered half-precision value.
        uint32_t product = uint32_t(index) * 0x83dcd12du;
        uint32_t bits = __dp4a(product, 0x01010101u, 0x6400u);
        return __hfma(__ushort_as_half(bits), __ushort_as_half(0x1eee), __ushort_as_half(0xc931));
    }
    uint32_t product = book == 1 ? uint32_t(index) * 0xcbac1fedu
                                 : uint32_t(index) * 89226354u + 64248484u;
    uint32_t bits = (product & 0x8fff8fffu) ^ 0x3b603b60u;
    return __hadd(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
}

// Positions consume floor(rate2/2), ceil(rate2/2) bits alternately. Each
// codebook index is the last 16 bits ending at the corresponding position.
template<int Rate, int Book>
__device__ __forceinline__ void fragment(const uint32_t* tile, int lane, int rate, int book, uint32_t (&b)[4]) {
    if constexpr (Book >= 0) book = Book;
    if constexpr (Rate > 0) rate = Rate;
    if constexpr (Rate == 8) {
        uint32_t word = tile[lane];
        uint32_t prev = __shfl_sync(0xffffffff, word, (lane + 31) & 31);
        uint64_t pair = (uint64_t(prev) << 32) | word;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            b[i] = pack(decode(pair >> (28 - i*8), book), decode(pair >> (24 - i*8), book));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int end = (4*lane + i + 1) * rate;
            int hi = (end - 1) >> 5;
            int lo = hi ? hi - 1 : 4*rate - 1;
            uint32_t pair = __funnelshift_r(tile[hi], tile[lo], (-end) & 31);
            b[i] = pack(decode(pair >> ((rate + 1)/2), book), decode(pair, book));
        }
    }
}

__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    // Two local butterfly stages, then five stages between lanes.
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a+c; v[1] = b+d; v[2] = a-c; v[3] = b-d;
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float other = __shfl_xor_sync(0xffffffff, v[i], bit);
            v[i] = (lane & bit) ? other - v[i] : v[i] + other;
        }
    }
    #pragma unroll
    for (float& x : v) x *= 0.08838834764831845f;
}

__global__ void transform(const fp16* x, const fp16* scale, fp16* y, int width) {
    int col = blockIdx.x * 128 + threadIdx.x * 4;
    size_t i = size_t(blockIdx.y) * width + col;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(x[i+j], scale[col+j]));
    had128(v, threadIdx.x);
    #pragma unroll
    for (int j = 0; j < 4; ++j) y[i+j] = __float2half(v[j]);
}

__device__ __forceinline__ void mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template<int Rate, int Book, bool Single>
__global__ void product(const fp16* x, const uint32_t* trellis, float* partial,
                        int rows, int inputs, int outputs, int rate, int book) {
    const int lane = threadIdx.x, row = blockIdx.y * 16 + lane / 4, col = (lane & 3)*2;
    const int cols = outputs / 16;
    const int r0 = Single ? 0 : min(row, rows-1);
    const int r1 = Single ? 0 : min(row+8, rows-1);
    const int step = Rate > 0 ? 4*Rate : 4*rate;
    const int first = (inputs / 16 * blockIdx.z) / gridDim.z;
    const int last = (inputs / 16 * (blockIdx.z + 1)) / gridDim.z;
    float sum[2][4] = {};
    for (int k = first; k < last; ++k) {
        const auto* tile = trellis + (size_t(k)*cols + blockIdx.x) * step;
        uint32_t b[4];
        fragment<Rate, Book>(tile, lane, rate, book, b);
        const auto* a0 = reinterpret_cast<const uint32_t*>(x + size_t(r0)*inputs + k*16 + col);
        const auto* a1 = reinterpret_cast<const uint32_t*>(x + size_t(r1)*inputs + k*16 + col);
        mma(sum[0], a0[0], a1[0], a0[4], a1[4], b[0], b[1]);
        mma(sum[1], a0[0], a1[0], a0[4], a1[4], b[2], b[3]);
    }
    #pragma unroll
    for (int r = 0; r < (Single ? 1 : 2); ++r) {
        if (row + r*8 < rows) {
            size_t offset = (size_t(blockIdx.z)*rows + row + r*8)*outputs + blockIdx.x*16 + col;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                *reinterpret_cast<float2*>(partial + offset + j*8) = make_float2(sum[j][r*2], sum[j][r*2+1]);
            }
        }
    }
}

template<class Output>
__global__ void finish(const float* partial, const fp16* scale, Output* dst, int outputs,
                       int stride, int splits, bool residual) {
    const int col = blockIdx.x * 128 + threadIdx.x * 4;
    const int row = blockIdx.y;
    float v[4] = {};
    for (int k = 0; k < splits; ++k) {
        auto p = *reinterpret_cast<const float4*>(partial + (size_t(k)*gridDim.y + row)*outputs + col);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    had128(v, threadIdx.x);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float y = v[i] * __half2float(scale[col+i]);
        size_t pos = size_t(row)*stride + col+i;
        dst[pos] = Output(residual ? float(dst[pos]) + y : y);
    }
}

inline int splits(int rows, int inputs, int outputs) {
    size_t tiles = size_t((rows + 15)/16) * (outputs/16);
    int target = int((2048 + tiles - 1) / tiles);
    return std::min({target, 32, inputs/16});
}

template<int Rate, int Book>
void launch(cudaStream_t stream, dim3 grid, const fp16* x, const Matrix& m, float* partial, int rows, int inputs) {
    auto kernel = rows == 1 ? product<Rate, Book, true> : product<Rate, Book, false>;
    kernel<<<grid, 32, 0, stream>>>(x, m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs, m.rate2, m.codebook);
}

template<class Output>
void project(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride, const fp16* x,
             Output* y, fp16* transformed, float* partial, bool residual) {
    // CUDA grid.y is 16-bit. Keep full tiles except in the final chunk.
    while (total) {
        int rows = std::min(total, 65520);
        transform<<<dim3(inputs / 128, rows), 32, 0, stream>>>(x, m.suh.as<fp16>(), transformed, inputs);
        int count = splits(rows, inputs, m.outputs);
        dim3 grid(m.outputs/16, (rows+15)/16, count);
        if (m.rate2 == 8 && m.codebook == 1) {
            launch<8, 1>(stream, grid, transformed, m, partial, rows, inputs);
        } else if (m.rate2 == 8 && m.codebook == 2) {
            launch<8, 2>(stream, grid, transformed, m, partial, rows, inputs);
        } else if (m.rate2 == 10 && m.codebook == 2) {
            launch<10, 2>(stream, grid, transformed, m, partial, rows, inputs);
        } else if (m.rate2 == 12 && m.codebook == 1) {
            launch<12, 1>(stream, grid, transformed, m, partial, rows, inputs);
        } else if (m.rate2 == 12 && m.codebook == 2) {
            launch<12, 2>(stream, grid, transformed, m, partial, rows, inputs);
        } else {
            launch<0, -1>(stream, grid, transformed, m, partial, rows, inputs);
        }
        finish<<<dim3(m.outputs/128, rows), 32, 0, stream>>>(partial, m.svh.as<fp16>(), y, m.outputs,
                                                            stride, count, residual);
        total -= rows;
        if (!total) break;
        x += size_t(rows) * inputs;
        y += size_t(rows) * stride;
    }
}
} // namespace exl3
