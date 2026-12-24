#pragma once

// Format reference: ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
// See LICENSE.exllamav3 for the upstream attribution and terms.

// EXL3 stores a cyclic bitstream per 16x16 tensor-core tile. The bitstream
// stays packed in VRAM. Each warp expands just the fragments it consumes.
namespace exl3 {
using fp16 = __half;

template<class T>
struct alignas(4*sizeof(T)) Pack { T v[4]; };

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
    // Every EXL3 width is a multiple of 128. Retain the first pack
    // across the reduction so typical widths need only one read.
    const auto* x = reinterpret_cast<const Pack<float>*>(hidden + size_t(row)*width);
    const auto* w = reinterpret_cast<const Pack<fp16>*>(weight);
    auto* y = reinterpret_cast<Pack<fp16>*>(output + size_t(blockIdx.x)*width);
    auto first = x[threadIdx.x];
    float squares = 0.f;
    for (int i = threadIdx.x; i < width/4; i += blockDim.x) {
        auto a = i == threadIdx.x ? first : x[i];
        #pragma unroll
        for (float v : a.v) squares += v*v;
    }
    __shared__ float sums[32];
    squares = warp_reduce_sum(squares);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = squares;
    __syncthreads();
    int lane = threadIdx.x & 31;
    float inv = rsqrtf(warp_reduce_sum(lane < (blockDim.x >> 5) ? sums[lane] : 0.f) / width + eps);
    for (int i = threadIdx.x; i < width/4; i += blockDim.x) {
        auto a = i == threadIdx.x ? first : x[i];
        auto scale = w[i];
        Pack<fp16> result;
        #pragma unroll
        for (int j = 0; j < 4; ++j) result.v[j] = fp16(a.v[j]*inv*float(scale.v[j]));
        y[i] = result;
    }
}

__global__ void unpack_signs(const uint16_t* packed, fp16* scale, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) scale[i] = (packed[i/16] >> (i%16) & 1) ? __float2half(-1.f) : __float2half(1.f);
}

struct Matrix {
    DeviceBuf trellis, suh, svh;
    int outputs, rate2, codebook;
    int first_end = INT_MAX, second_end = INT_MAX;

    int parts() const { return 1 + (first_end < outputs) + (second_end < outputs); }
};

// Pack compatible Q/K/V or gate/up trellises horizontally. Their input
// scales stay separate, so every original Hadamard transform is preserved.
inline void combine(cudaStream_t stream, std::vector<Matrix>& source, int inputs, int outputs) {
    if (source.size() < 2 || source.size() > 3) return;
    const auto& first = source.front();
    for (const auto& m : source) {
        if (m.codebook != first.codebook || m.rate2 != first.rate2) return;
    }
    Matrix packed;
    packed.outputs = outputs;
    packed.rate2 = first.rate2;
    packed.codebook = first.codebook;
    packed.first_end = first.outputs;
    packed.second_end = first.outputs + source[1].outputs;
    size_t pitch = size_t(outputs)*packed.rate2;
    packed.trellis.ensure(pitch*(inputs/16));
    packed.suh.ensure(size_t(inputs)*source.size()*sizeof(fp16));
    packed.svh.ensure(size_t(outputs)*sizeof(fp16));
    size_t offset = 0;
    for (size_t i = 0; i < source.size(); ++i) {
        const auto& m = source[i];
        size_t width = size_t(m.outputs)*m.rate2;
        check_cuda(cudaMemcpy2DAsync(packed.trellis.as<uint8_t>() + offset*m.rate2, pitch,
                                    m.trellis.ptr, width, width, inputs/16, cudaMemcpyDeviceToDevice, stream),
                   "pack EXL3 trellises");
        check_cuda(cudaMemcpyAsync(packed.suh.as<fp16>() + i*inputs, m.suh.ptr, m.suh.bytes,
                                   cudaMemcpyDeviceToDevice, stream), "pack EXL3 input scales");
        check_cuda(cudaMemcpyAsync(packed.svh.as<fp16>() + offset, m.svh.ptr, m.svh.bytes,
                                   cudaMemcpyDeviceToDevice, stream), "pack EXL3 output scales");
        offset += m.outputs;
    }
    source.clear();
    source.push_back(std::move(packed));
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
            b[i] = pair_bits(decode(pair >> (28 - i*8), book), decode(pair >> (24 - i*8), book));
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int end = (4*lane + i + 1) * rate;
            int hi = (end - 1) >> 5;
            int lo = hi ? hi - 1 : 4*rate - 1;
            uint32_t pair = __funnelshift_r(tile[hi], tile[lo], (-end) & 31);
            b[i] = pair_bits(decode(pair >> ((rate + 1)/2), book), decode(pair, book));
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

// Store a transformed activation tile in MMA operand order. Each lane then
// loads all four FP16 pairs in one vector transaction. Pad only the last tile.
__device__ __forceinline__ void write_tile(Pack<fp16> a, const fp16* scale, fp16* y,
                                           int width, int rows, int col, int row) {
    auto w = *reinterpret_cast<const Pack<fp16>*>(scale+col);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], w.v[j]));
    had128(v, threadIdx.x);
    if (rows == 1) {
        Pack<fp16> result;
        #pragma unroll
        for (int j = 0; j < 4; ++j) result.v[j] = fp16(v[j]);
        *reinterpret_cast<Pack<fp16>*>(y+col) = result;
        return;
    }
    size_t tile = size_t(row/16)*(width/16) + col/16;
    int lane = (row%8)*4 + (col%8)/2;
    int pair = (row%16)/8 + (col%16)/8*2;
    auto* dst = reinterpret_cast<uint32_t*>(y) + (tile*32 + lane)*4 + pair;
    dst[0] = pair_bits(fp16(v[0]), fp16(v[1]));
    dst[4] = pair_bits(fp16(v[2]), fp16(v[3]));
}

__global__ void transform(const fp16* x, const fp16* scale, fp16* y, int width, int rows) {
    int col = blockIdx.x*128 + threadIdx.x*4;
    int row = blockIdx.y;
    scale += size_t(blockIdx.z)*width;
    y += size_t(blockIdx.z)*gridDim.y*width;
    size_t i = size_t(min(row, rows-1))*width + col;
    auto a = *reinterpret_cast<const Pack<fp16>*>(x+i);
    write_tile(a, scale, y, width, rows, col, row);
}

// For up to 16 rows each warp reuses one activation tile over up to four output
// tiles. Larger inputs also reuse each trellis fragment across two row tiles.
template<int Rate, int Book, int MT, bool Single, int NT = 4/MT>
__global__ void product(const fp16* __restrict__ x, const uint32_t* __restrict__ trellis, float* partial,
                        int rows, int inputs, int outputs, int rate, int book, int first_end, int second_end) {
    const int lane = threadIdx.x%32, row = blockIdx.y*16*MT + lane/4, col = (lane%4)*2;
    const int first_col = (blockIdx.x*(blockDim.x/32) + threadIdx.x/32)*NT;
    const int cols = outputs/16;
    if (first_col >= cols) return;
    // All projection boundaries are multiples of 128 columns.
    int part = (first_col*16 >= first_end) + (first_col*16 >= second_end);
    x += size_t(part)*(Single ? 1 : (rows+15)&~15)*inputs;
    const int step = Rate > 0 ? 4*Rate : 4*rate;
    const int first = (inputs/16 * blockIdx.z) / gridDim.z;
    const int last = (inputs/16 * (blockIdx.z+1)) / gridDim.z;
    float sum[MT][NT][2][4] = {};
    for (int k = first; k < last; ++k) {
        uint32_t a[MT][4];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if constexpr (Single) {
                const auto* p = reinterpret_cast<const uint32_t*>(x + k*16 + col);
                a[m][0] = a[m][1] = p[0];
                a[m][2] = a[m][3] = p[4];
            } else {
                int group = min(int(blockIdx.y*MT + m), (rows-1)/16);
                size_t tile = size_t(group)*(inputs/16) + k;
                auto p = reinterpret_cast<const uint4*>(x)[tile*32 + lane];
                a[m][0] = p.x; a[m][1] = p.y; a[m][2] = p.z; a[m][3] = p.w;
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint32_t b[4];
            const auto* tile = trellis + (size_t(k)*cols + first_col + n)*step;
            fragment<Rate, Book>(tile, lane, rate, book, b);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                mma_m16n8k16<fp16>(sum[m][n][0], a[m], b[0], b[1]);
                mma_m16n8k16<fp16>(sum[m][n][1], a[m], b[2], b[3]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int r = 0; r < (Single ? 1 : 2); ++r) {
            int t = row + m*16 + r*8;
            if (t >= rows) continue;
            size_t offset = (size_t(blockIdx.z)*rows + t)*outputs + first_col*16 + col;
            #pragma unroll
            for (int j = 0; j < 2*NT; ++j) {
                auto& v = sum[m][j/2][j%2];
                *reinterpret_cast<float2*>(partial + offset + j*8) = make_float2(v[r*2], v[r*2+1]);
            }
        }
    }
}

__device__ __forceinline__ void read_tile(const float* partial, const fp16* scale, int outputs, int splits,
                                          int col, int row, int rows, float (&v)[4]) {
    #pragma unroll 8
    for (int k = 0; k < splits; ++k) {
        auto p = *reinterpret_cast<const float4*>(partial + (size_t(k)*rows + row)*outputs + col);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    had128(v, threadIdx.x);
    auto w = *reinterpret_cast<const Pack<fp16>*>(scale+col);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= float(w.v[j]);
}

// The merged gate and up projection already has both halves in registers.
// Preserve the individual FP16 roundings of the unfused path.
__global__ void activate(const float* partial, const fp16* scale, const fp16* down, fp16* dst,
                         int rows, int width, int splits) {
    int col = blockIdx.x*128 + threadIdx.x*4;
    int row = min(int(blockIdx.y), rows-1);
    float gate[4] = {}, up[4] = {};
    read_tile(partial, scale, 2*width, splits, col, row, rows, gate);
    read_tile(partial, scale, 2*width, splits, col+width, row, rows, up);
    Pack<fp16> act;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = float(fp16(gate[i]));
        act.v[i] = fp16((x / (1.f + expf(-x))) * float(fp16(up[i])));
    }
    write_tile(act, down, dst, width, rows, col, blockIdx.y);
}

template<class Output>
__global__ void finish(const float* partial, const fp16* scale, Output* dst, int outputs,
                       int stride, int splits, bool residual) {
    const int col = blockIdx.x * 128 + threadIdx.x * 4;
    const int row = blockIdx.y;
    float v[4] = {};
    read_tile(partial, scale, outputs, splits, col, row, gridDim.y, v);
    auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(row)*stride + col);
    Pack<Output> result;
    if (residual) result = *out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) result.v[i] = Output(residual ? float(result.v[i]) + v[i] : v[i]);
    *out = result;
}

// Bound the temporary FP32 partials even for a long prefill.
constexpr int chunk_rows = 1024;
constexpr size_t target_warps = 2048;
// Each warp writes at most four 16x16 FP32 tiles per partition.
constexpr size_t extra_partials = target_warps * 4 * 16 * 16;

// Near a full row tile, smaller projections benefit from more warps
// with just one output tile each. Their partials still fit the same bound.
inline bool narrow(int rows, int outputs) {
    return rows > 8 && rows <= 16 && outputs/16 <= target_warps;
}

inline int splits(int rows, int inputs, int outputs) {
    bool small = narrow(rows, outputs);
    size_t tiles = small ? outputs/16 : rows <= 16 ? outputs/64 : size_t((rows+31)/32)*(outputs/32);
    size_t warps = small ? 2*target_warps : target_warps;
    int target = int((warps + tiles - 1)/tiles);
    return std::min({target, 32, inputs/16});
}

template<int Rate, int Book>
void launch(cudaStream_t stream, int count, const fp16* x, const Matrix& m, float* partial, int rows, int inputs) {
    bool small = narrow(rows, m.outputs);
    auto kernel = small ? product<Rate, Book, 1, false, 1> :
                  rows == 1 ? product<Rate, Book, 1, true> :
                  rows <= 16 ? product<Rate, Book, 1, false> : product<Rate, Book, 2, false>;
    int cols = small ? 64 : rows <= 16 ? 256 : 32;
    dim3 grid((m.outputs-1)/cols + 1, (rows+31)/32, count);
    kernel<<<grid, rows <= 16 ? 128 : 32, 0, stream>>>(
        x, m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs, m.rate2, m.codebook, m.first_end, m.second_end);
}

inline int multiply(cudaStream_t stream, const Matrix& m, int rows, int inputs, fp16* transformed, float* partial) {
    int count = splits(rows, inputs, m.outputs);
    if (m.rate2 == 8 && m.codebook == 1) {
        launch<8, 1>(stream, count, transformed, m, partial, rows, inputs);
    } else if (m.rate2 == 8 && m.codebook == 2) {
        launch<8, 2>(stream, count, transformed, m, partial, rows, inputs);
    } else if (m.rate2 == 10 && m.codebook == 2) {
        launch<10, 2>(stream, count, transformed, m, partial, rows, inputs);
    } else if (m.rate2 == 12 && m.codebook == 2) {
        launch<12, 2>(stream, count, transformed, m, partial, rows, inputs);
    } else if (m.rate2 == 12 && m.codebook == 1) {
        launch<12, 1>(stream, count, transformed, m, partial, rows, inputs);
    } else {
        launch<0, -1>(stream, count, transformed, m, partial, rows, inputs);
    }
    return count;
}

template<class Output>
void project(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride, const fp16* x,
             Output* y, fp16* transformed, float* partial, bool residual, const Matrix* gate = nullptr) {
    const Matrix& first = gate ? *gate : m;
    int width = gate ? m.outputs : inputs;
    while (total) {
        int rows = std::min(total, chunk_rows);
        int padded = rows == 1 ? 1 : (rows+15) & ~15;
        transform<<<dim3(width/128, padded, first.parts()), 32, 0, stream>>>(
            x, first.suh.as<fp16>(), transformed, width, rows);
        if (gate) {
            int splits = multiply(stream, *gate, rows, width, transformed, partial);
            activate<<<dim3(inputs/128, padded), 32, 0, stream>>>(
                partial, gate->svh.as<fp16>(), m.suh.as<fp16>(), transformed, rows, inputs, splits);
        }
        int count = multiply(stream, m, rows, inputs, transformed, partial);
        finish<<<dim3(m.outputs/128, rows), 32, 0, stream>>>(partial, m.svh.as<fp16>(), y, m.outputs,
                                                            stride, count, residual);
        total -= rows;
        if (!total) break;
        x += size_t(rows) * width;
        y += size_t(rows) * stride;
    }
}
} // namespace exl3
