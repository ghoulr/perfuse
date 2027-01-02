#pragma once

// Format reference: ExLlamaV3 (MIT, Copyright (c) 2025 Turboderp).
// See LICENSE.exllamav3 for the upstream attribution and terms.

#include "gpu_compat.cuh"
#include "qwen4_mma.cuh"
#include "fitq.cuh"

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
    const int tid = threadIdx.x;
    const int threads = blockDim.x;
    auto first = x[tid];
    float squares = 0.f;
    for (int i = tid; i < width/4; i += threads) {
        auto a = i == tid ? first : x[i];
        #pragma unroll
        for (float v : a.v) squares += v*v;
    }
    __shared__ float sums[32];
    squares = warp_reduce_sum(squares);
    if ((tid & 31) == 0) sums[tid >> 5] = squares;
    __syncthreads();
    int lane = tid & 31;
    float inv = rsqrtf(warp_reduce_sum(lane < (threads >> 5) ? sums[lane] : 0.f) / width + eps);
    for (int i = tid; i < width/4; i += threads) {
        auto a = i == tid ? first : x[i];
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
#if defined(__HIP_PLATFORM_AMD__)
    DeviceBuf int8_dual; // optional pre-expanded [outputs, inputs] int8_t for --int8-prefill
    DeviceBuf fp16_eff;  // optional folded [outputs, inputs] fp16 W_eff for zero-offload --int8-prefill
#endif
    int outputs = 0, rate2 = 0, codebook = -1;
    int first_end = INT_MAX, second_end = INT_MAX;
    fitq::View fitq{};

    int parts() const { return 1 + (first_end < outputs) + (second_end < outputs); }
};

// Pack compatible Q/K/V or gate/up trellises horizontally. Their input
// scales stay separate, so every original Hadamard transform is preserved.
inline void combine(cudaStream_t stream, std::vector<Matrix>& source, int inputs, int outputs) {
    if (source.size() < 2 || source.size() > 3) return;
    const auto& first = source.front();
    for (const auto& m : source) {
        if (m.fitq.data != nullptr || m.codebook != first.codebook || m.rate2 != first.rate2) return;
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

__device__ __forceinline__ uint32_t mul1_byte_sum(uint32_t product) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_udot4(product, 0x01010101u, 0x6400u, false);
#else
    return __dp4a(product, 0x01010101u, 0x6400u);
#endif
}

__device__ __forceinline__ fp16 decode(uint16_t index, int book) {
    if (book == 2) {
        // mul1 maps the unsigned byte sum into a centered half-precision value.
        uint32_t product = uint32_t(index) * 0x83dcd12du;
        uint32_t bits = mul1_byte_sum(product);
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
#if defined(__HIP_PLATFORM_AMD__)
            uint32_t u = __float_as_uint(v[i]);
            uint32_t r;
            if (bit == 1)      r = __builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true);
            else if (bit == 2) r = __builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true);
            else if (bit == 4) r = __builtin_amdgcn_ds_swizzle(u, (0x04 << 10) | 0x1f);
            else if (bit == 8) r = __builtin_amdgcn_ds_swizzle(u, (0x08 << 10) | 0x1f);
            else               r = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
            float other = __uint_as_float(r);
#else
            float other = __shfl_xor_sync(0xffffffff, v[i], bit);
#endif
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
constexpr int target_warps = 2048;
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

template<bool RoundHad = false>
__device__ __forceinline__ void transform_to_smem(const fp16* __restrict__ x_row,
                                                  const fp16* __restrict__ suh_k,
                                                  fp16* dst, int lane) {
    auto a = *reinterpret_cast<const Pack<fp16>*>(x_row + lane * 4);
    auto w = *reinterpret_cast<const Pack<fp16>*>(suh_k + lane * 4);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], w.v[j]));
    had128(v, lane);
#if defined(__HIP_PLATFORM_AMD__)
    // Keep the FP32 Hadamard scale rounding before conversion to FP16, as in write_tile.
    if constexpr (RoundHad) {
        #pragma unroll
        for (float& a : v) asm volatile("" : "+v"(a));
    }
#endif
    Pack<fp16> result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) result.v[j] = fp16(v[j]);
    *reinterpret_cast<Pack<fp16>*>(dst + lane * 4) = result;
}

template<int WN, int Pitch, class Output>
__device__ __forceinline__ void finish_single_rows(const float (*values)[Pitch], const fp16* svh,
                                                    Output* dst, int rows, int stride, bool residual) {
    const int lane = threadIdx.x & 31;
    const int col = blockIdx.x * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + col);
    for (int r = threadIdx.x >> 5; r < rows; r += WN) {
        const auto p = *reinterpret_cast<const float4*>(values[r] + lane * 4);
        float v[4] = {p.x, p.y, p.z, p.w};
        had128(v, lane);
        auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(r) * stride + col);
        Pack<Output> result;
        if (residual) result = *out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float val = v[i] * float(w.v[i]);
            result.v[i] = Output(residual ? float(result.v[i]) + val : val);
        }
        *out = result;
    }
}

#if !defined(__HIP_PLATFORM_AMD__)
// Fully fused single-kernel projection for small row counts (1..8) on single-part
// 4/5/6-bit mul1 matrices when outputs/128 saturates SMs without cross-block split-K.
template<int Rate, bool Single, class Output>
__global__ __launch_bounds__(128, Single ? 6 : 8)
void fused_single_project(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                          const uint32_t* __restrict__ trellis, const fp16* __restrict__ svh,
                          Output* __restrict__ dst, int rows, int inputs, int outputs, int stride,
                          bool residual) {
    constexpr int WN = 4;
    constexpr int NT = 2;
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int step = 4 * Rate;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (lane & 3) * 2;
    const int block_col128 = blockIdx.x;
    const int first_col = block_col128 * 8 + warp_id * NT;
    const int cols = outputs >> 4;

    alignas(16) __shared__ union {
        fp16 x[2][MAX_R][128];
        float out[MAX_R][128];
    } smem;

    const int num_k128 = inputs >> 7;
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);
    float sum[NT][2][4] = {};

    #pragma unroll 1
    for (int k128 = 0; k128 < num_k128; ++k128) {
        const int slot = k128 & 1;
        for (int r = warp_id; r < (Single ? 1 : rows); r += WN) {
            transform_to_smem(x + size_t(r) * inputs + k128 * 128,
                              suh + k128 * 128, smem.x[slot][r], lane);
        }
        __syncthreads();
        const fp16* sx = smem.x[slot][r_idx];
        #pragma unroll 2
        for (int j = 0; j < 8; ++j) {
            const int k = k128 * 8 + j;
            const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                const auto* tile = trellis + (size_t(k) * cols + first_col + n) * step;
                fragment<Rate, 2>(tile, lane, Rate, 2, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
        }
    }

    __syncthreads();
    const int r_out = lane >> 2;
    if (Single ? (lane < 4) : (r_out < rows)) {
        float* row_out = smem.out[Single ? 0 : r_out] + warp_id * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(row_out + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(row_out + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
    __syncthreads();

    finish_single_rows<WN>(smem.out, svh, dst, Single ? 1 : rows, stride, residual);
}
#endif // !defined(__HIP_PLATFORM_AMD__)

// Compact 3-word register-window decoder for 5-bit (rate2=10) and 6-bit (rate2=12)
// mul1 tiles. Cuts global loads from 8 to 3 per tile and packs HFMA2 across pairs.
struct RawWords3 {
    uint32_t u0, u1, u2;
};

__device__ __forceinline__ uint32_t decode_pair_mul1(uint32_t pair, int shift) {
    uint32_t idx_a = (pair >> shift) & 0xffffu;
    uint32_t idx_b = pair & 0xffffu;
    uint32_t bits_a = mul1_byte_sum(idx_a * 0x83dcd12du);
    uint32_t bits_b = mul1_byte_sum(idx_b * 0x83dcd12du);
    uint32_t packed = __byte_perm(bits_a, bits_b, 0x5410u);
    __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                        __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
                        __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Unified register-window decoders for 2.0..4.0 bpw mul1 tiles (rate2 in 4..8).
// Each tile has 4 * Rate2 <= 32 words, so one 32-bit word per lane covers the whole tile.
constexpr bool is_mul1_sub4(int rate2) {
    return rate2 >= 4 && rate2 <= 8;
}

template<class Fn>
inline void dispatch_mul1_sub4(int rate2, Fn&& fn) {
    switch (rate2) {
        case 4: fn(std::integral_constant<int, 4>{}); return;
        case 5: fn(std::integral_constant<int, 5>{}); return;
        case 6: fn(std::integral_constant<int, 6>{}); return;
        case 7: fn(std::integral_constant<int, 7>{}); return;
        case 8: fn(std::integral_constant<int, 8>{}); return;
    }
}

template<int Rate2>
__device__ __forceinline__ int mul1_sub4_word(int lane) {
    static_assert(Rate2 >= 4 && Rate2 <= 8);
    return ((4 * lane + 4) * Rate2 - 1) >> 5;
}

// Extract the 4 aligned 32-bit pair windows from up to 3 consecutive words (w0, w1, w2),
// where w2 holds the highest word touched by this lane.
template<int Rate2>
__device__ __forceinline__ void mul1_sub4_pair_windows(
    uint32_t w0, uint32_t w1, uint32_t w2, int lane, uint32_t (&p)[4]
) {
    static_assert(Rate2 >= 4 && Rate2 <= 8);
    if constexpr (Rate2 == 4) {
        const int shift = ((lane & 1) ^ 1) * 16;
        const uint32_t lo = __funnelshift_r(w2, w1, shift);
        p[0] = lo >> 12;
        p[1] = lo >> 8;
        p[2] = lo >> 4;
        p[3] = lo;
    } else if constexpr (Rate2 == 5) {
        const int shift = (-(4 * lane + 4) * 5) & 31;
        const uint32_t lo = __funnelshift_r(w2, w1, shift);
        const uint32_t hi = w1 >> shift;
        p[0] = __funnelshift_r(lo, hi, 15);
        p[1] = lo >> 10;
        p[2] = lo >> 5;
        p[3] = lo;
    } else if constexpr (Rate2 == 6) {
        const int shift = ((lane + 1) & 3) * 8;
        const uint32_t lo = __funnelshift_r(w2, w1, shift);
        const uint32_t hi = w1 >> shift;
        p[0] = __funnelshift_r(lo, hi, 18);
        p[1] = lo >> 12;
        p[2] = lo >> 6;
        p[3] = lo;
    } else if constexpr (Rate2 == 7) {
        const int shift = (-(4 * lane + 4) * 7) & 31;
        const uint32_t lo = __funnelshift_r(w2, w1, shift);
        const uint32_t hi = __funnelshift_r(w1, w0, shift);
        p[0] = __funnelshift_r(lo, hi, 21);
        p[1] = __funnelshift_r(lo, hi, 14);
        p[2] = lo >> 7;
        p[3] = lo;
    } else {
        p[0] = __funnelshift_r(w2, w1, 24);
        p[1] = __funnelshift_r(w2, w1, 16);
        p[2] = w2 >> 8;
        p[3] = w2;
    }
}

// Each lane holds tile[mul1_sub4_word<Rate2>(lane)]. Fetch preceding words via warp shuffle.
template<int Rate2>
__device__ __forceinline__ void mul1_sub4_warp_windows(uint32_t word, int lane, uint32_t (&p)[4]) {
    static_assert(Rate2 >= 4 && Rate2 <= 8);
    int src1;
    if constexpr (Rate2 == 4) src1 = (lane - 2) & 31;
    else if constexpr (Rate2 == 5) src1 = (lane - 1 - ((0xa4u >> (lane & 7)) & 1u)) & 31;
    else if constexpr (Rate2 == 6) src1 = (lane - 1 - ((lane & 3) == 3)) & 31;
    else if constexpr (Rate2 == 7) src1 = (lane - 1 - ((lane & 7) == 7)) & 31;
    else src1 = (lane - 1) & 31;
    const uint32_t w1 = __shfl_sync(0xffffffffu, word, src1);
    uint32_t w0 = 0u;
    if constexpr (Rate2 == 7) {
        const int src2 = (lane - 2 - ((0x81u >> (lane & 7)) & 1u)) & 31;
        w0 = __shfl_sync(0xffffffffu, word, src2);
    }
    mul1_sub4_pair_windows<Rate2>(w0, w1, word, lane, p);
}

template<int Rate2>
__device__ __forceinline__ void decode_mul1_sub4_warp(uint32_t word, int lane, uint32_t (&b)[4]) {
    constexpr int ps = (Rate2 + 1) / 2;
    uint32_t p[4];
    mul1_sub4_warp_windows<Rate2>(word, lane, p);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = decode_pair_mul1(p[i], ps);
}

// Lanes 0..(4*Rate2-1) hold contiguous tile[lane]. Gather needed words via warp shuffle.
template<int Rate2>
__device__ __forceinline__ void decode_mul1_sub4_contig(uint32_t word, int lane, uint32_t (&b)[4]) {
    if constexpr (Rate2 == 8) {
        decode_mul1_sub4_warp<8>(word, lane, b);
    } else {
        constexpr int step = 4 * Rate2;
        constexpr int ps = (Rate2 + 1) / 2;
        const int hi = mul1_sub4_word<Rate2>(lane);
        const int lo1 = hi ? (hi - 1) : (step - 1);
        const uint32_t w2 = __shfl_sync(0xffffffffu, word, hi);
        const uint32_t w1 = __shfl_sync(0xffffffffu, word, lo1);
        uint32_t w0 = 0u;
        if constexpr (Rate2 == 7) {
            const int lo2 = lo1 ? (lo1 - 1) : (step - 1);
            w0 = __shfl_sync(0xffffffffu, word, lo2);
        }
        uint32_t p[4];
        mul1_sub4_pair_windows<Rate2>(w0, w1, w2, lane, p);
        #pragma unroll
        for (int i = 0; i < 4; ++i) b[i] = decode_pair_mul1(p[i], ps);
    }
}

constexpr bool is_mul1_dense(int rate2) {
    return rate2 == 8 || rate2 == 10 || rate2 == 12;
}

template<class Fn>
inline void dispatch_mul1_dense(int rate2, Fn&& fn) {
    switch (rate2) {
        case 8:  fn(std::integral_constant<int, 8>{});  return;
        case 10: fn(std::integral_constant<int, 10>{}); return;
        case 12: fn(std::integral_constant<int, 12>{}); return;
    }
}

template<int Rate>
__device__ __forceinline__ int raw3_word(int lane) {
    static_assert(Rate == 10 || Rate == 12);
    return Rate == 10 ? ((5 * lane) >> 2) : ((3 * lane) >> 1);
}

template<int Rate>
__device__ __forceinline__ RawWords3 load_raw3(const uint32_t* __restrict__ tile, int lane) {
    constexpr int step = 4 * Rate;
    const int base = raw3_word<Rate>(lane);
    return {__ldg(tile + (base ? base - 1 : step - 1)), __ldg(tile + base), __ldg(tile + base + 1)};
}

template<int Rate>
__device__ __forceinline__ RawWords3 load_smem_raw3(const uint32_t* smem_tile, int lane) {
    constexpr int step = 4 * Rate;
    const int base = raw3_word<Rate>(lane);
    return {smem_tile[base ? base - 1 : step - 1], smem_tile[base], smem_tile[base + 1]};
}

template<int Rate>
__device__ __forceinline__ void decode_raw3(RawWords3 r, int lane, uint32_t (&b)[4]) {
    if constexpr (Rate == 10) {
        const int rem = (lane & 3) * 8;
        uint32_t w0 = __funnelshift_l(r.u1, r.u0, rem);
        uint32_t w1 = __funnelshift_l(r.u2, r.u1, rem);
        uint32_t w2 = r.u2 << rem;
        b[0] = decode_pair_mul1(__funnelshift_r(w1, w0, 22), 5);
        b[1] = decode_pair_mul1(__funnelshift_r(w1, w0, 12), 5);
        b[2] = decode_pair_mul1(__funnelshift_r(w1, w0, 2), 5);
        b[3] = decode_pair_mul1(__funnelshift_r(w2, w1, 24), 5);
    } else {
        const int rem = (lane & 1) * 16;
        uint32_t w0 = __funnelshift_l(r.u1, r.u0, rem);
        uint32_t w1 = __funnelshift_l(r.u2, r.u1, rem);
        uint32_t w2 = r.u2 << rem;
        b[0] = decode_pair_mul1(__funnelshift_r(w1, w0, 20), 6);
        b[1] = decode_pair_mul1(__funnelshift_r(w1, w0, 8), 6);
        b[2] = decode_pair_mul1(__funnelshift_r(w2, w1, 28), 6);
        b[3] = decode_pair_mul1(__funnelshift_r(w2, w1, 16), 6);
    }
}

template<int Rate>
__device__ __forceinline__ void decode_mul1_dense_gmem(
    const uint32_t* __restrict__ tile, int lane, uint32_t (&b)[4]
) {
    if constexpr (Rate == 8) decode_mul1_sub4_warp<8>(__ldg(tile + lane), lane, b);
    else decode_raw3<Rate>(load_raw3<Rate>(tile, lane), lane, b);
}

template<int Rate>
__device__ __forceinline__ void decode_mul1_dense_smem(
    const uint32_t* smem_tile, int lane, uint32_t (&b)[4]
) {
    if constexpr (Rate == 8) decode_mul1_sub4_warp<8>(smem_tile[lane], lane, b);
    else decode_raw3<Rate>(load_smem_raw3<Rate>(smem_tile, lane), lane, b);
}

#if defined(__HIP_PLATFORM_AMD__)
// Fully fused single-kernel projection for small row counts (1..8) on AMD wave32 WMMA.
// Uses the compact 3-word mul1 decoder for 5/6-bit (and 1-word warp decoder for 4-bit)
// with native 16x16x16 WMMA instead of 2x emulated m16n8k16.
template<int Rate, bool Single, class Output>
__global__ __launch_bounds__(128, Single ? 6 : 8)
void fused_single_project(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                          const uint32_t* __restrict__ trellis, const fp16* __restrict__ svh,
                          Output* __restrict__ dst, int rows, int inputs, int outputs, int stride,
                          bool residual) {
    constexpr int WN = 4;
    constexpr int NT = 2;
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int SX_STRIDE = Single ? 128 : 136;
    constexpr int SOUT_STRIDE = Single ? 128 : 144;
    constexpr int step = 4 * Rate;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int block_col128 = blockIdx.x;
    const int first_col = block_col128 * 8 + warp_id * NT;
    const int cols = outputs >> 4;
    const int r_idx = Single ? 0 : min(lane & 15, rows - 1);

    alignas(16) __shared__ union {
        fp16 x[2][MAX_R][SX_STRIDE];
        float out[MAX_R][SOUT_STRIDE];
    } smem;

    const int num_k128 = inputs >> 7;
    qwen4::amd_wmma::F32x8 sum_w[NT] = {};

    #pragma unroll 1
    for (int k128 = 0; k128 < num_k128; ++k128) {
        const int slot = k128 & 1;
        // Overlap the first weight fetch with the input Hadamard and its barrier.
        RawWords3 pre[NT];
        if constexpr (Rate == 10 || Rate == 12) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                pre[n] = load_raw3<Rate>(trellis + (size_t(k128 * 8) * cols + first_col + n) * step, lane);
            }
        }
        for (int r = warp_id; r < (Single ? 1 : rows); r += WN) {
            transform_to_smem(x + size_t(r) * inputs + k128 * 128,
                              suh + k128 * 128, smem.x[slot][r], lane);
        }
        __syncthreads();
        const fp16* sx = smem.x[slot][r_idx];
        if constexpr (Rate == 10 || Rate == 12) {
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16_32b(sx + j * 16);
                RawWords3 cur[NT];
                #pragma unroll
                for (int n = 0; n < NT; ++n) cur[n] = pre[n];
                if (j < 7) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        pre[n] = load_raw3<Rate>(trellis + (size_t(k128 * 8 + j + 1) * cols + first_col + n) * step, lane);
                    }
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    decode_raw3<Rate>(cur[n], lane, b);
                    const qwen4::amd_wmma::F16x16 b_frag =
                        qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                    sum_w[n] = qwen4::amd_wmma::mma_exact(a_frag, b_frag, sum_w[n]);
                }
            }
        } else {
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                const int k = k128 * 8 + j;
                const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16_32b(sx + j * 16);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    const auto* tile = trellis + (size_t(k) * cols + first_col + n) * step;
                    static_assert(Rate == 8);
                    decode_mul1_dense_gmem<8>(tile, lane, b);
                    const qwen4::amd_wmma::F16x16 b_frag =
                        qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                    sum_w[n] = qwen4::amd_wmma::mma_exact(a_frag, b_frag, sum_w[n]);
                }
            }
        }
    }

    __syncthreads();
    const int col_off = qwen4::amd_wmma::acc_col(lane);
    if constexpr (Single) {
        if (lane < 16) {
            float* row_out = smem.out[0] + warp_id * NT * 16 + col_off;
            #pragma unroll
            for (int n = 0; n < NT; ++n) row_out[n * 16] = sum_w[n][0];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r_out = qwen4::amd_wmma::acc_row(lane, i);
            if (r_out < rows) {
                float* row_out = smem.out[r_out] + warp_id * NT * 16 + col_off;
                #pragma unroll
                for (int n = 0; n < NT; ++n) row_out[n * 16] = sum_w[n][i];
            }
        }
    }
    __syncthreads();

    finish_single_rows<WN>(smem.out, svh, dst, Single ? 1 : rows, stride, residual);
}
#endif // defined(__HIP_PLATFORM_AMD__)

// Each compute stream owns its scratch and one padded counter per output group.
// The last CTA resets its counter before the next projection on that stream.
struct alignas(128) SplitkCounter {
    uint32_t value;
};
constexpr int kMaxCounterGroups = 128;

struct Workspace {
    DeviceBuf input, partial, counters;

    bool ensure(cudaStream_t stream, size_t input_elems, size_t output_elems) {
        bool moved = input.ensure(input_elems * sizeof(fp16));
        moved |= partial.ensure((output_elems + extra_partials) * sizeof(float));
        if (counters.ensure(kMaxCounterGroups * sizeof(SplitkCounter))) {
            check_cuda(cudaMemsetAsync(counters.ptr, 0, counters.bytes, stream), "initialize EXL3 split-K counters");
            moved = true;
        }
        return moved;
    }
};

__device__ __forceinline__ uint32_t atomic_inc_acq_rel(uint32_t* addr) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_fetch_add(addr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(addr) : "memory");
    return old;
#endif
}

__device__ __forceinline__ void store_release_u32(uint32_t* addr, uint32_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(addr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                 :: "l"(addr), "r"(val) : "memory");
#endif
}

// Split producers may be other CTAs in this kernel, so use coherent L2 reads.
// Load a group of partials before accumulating in ascending order.
template<int Splits, bool Coherent = true>
__device__ __forceinline__ void reduce_ordered_f4(const float* __restrict__ base, int count,
                                                  float (&v)[4]) {
#if defined(__HIP_PLATFORM_AMD__)
    // Cap batch size on AMD to keep Splits=16/32 reductions from inflating VGPR count.
    constexpr int Group = (Splits && Splits <= 8) ? Splits : 8;
#else
    constexpr int Group = Splits ? Splits : 8;
#endif
    int s = 0;
    const int end = Splits ? Splits : count;
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (Splits > 0 && Splits <= 8) {
        float4 values[Splits];
        #pragma unroll
        for (int j = 0; j < Splits; ++j) {
            const float4* p = reinterpret_cast<const float4*>(base + j * 128);
            values[j] = Coherent ? __ldcg(p) : __ldg(p);
        }
        #pragma unroll
        for (int j = 0; j < Splits; ++j) {
            v[0] += values[j].x; v[1] += values[j].y;
            v[2] += values[j].z; v[3] += values[j].w;
        }
        return;
    }
    #pragma unroll 1
#endif
    for (; s + Group <= end; s += Group) {
        float4 values[Group];
        #pragma unroll
        for (int j = 0; j < Group; ++j) {
            const float4* p = reinterpret_cast<const float4*>(base + (s + j) * 128);
            values[j] = Coherent ? __ldcg(p) : __ldg(p);
        }
        #pragma unroll
        for (int j = 0; j < Group; ++j) {
            v[0] += values[j].x; v[1] += values[j].y;
            v[2] += values[j].z; v[3] += values[j].w;
        }
    }
    for (; s < end; ++s) {
        float4 p = __ldcg(reinterpret_cast<const float4*>(base + s * 128));
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
}

template<bool RoundScale = false, class Output>
__device__ __forceinline__ void finish_column_group(float (&v)[4], Pack<fp16> w, Output* dst,
                                                    int lane, bool residual) {
    had128(v, lane);
    auto* out = reinterpret_cast<Pack<Output>*>(dst);
    Pack<Output> result;
    if (residual) result = *out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = __fmul_rn(v[i], float(w.v[i]));
#if defined(__HIP_PLATFORM_AMD__)
        // Match the separate projection's FP32 multiply before conversion to FP16.
        if constexpr (RoundScale) asm volatile("" : "+v"(val));
#endif
        result.v[i] = Output(residual ? float(result.v[i]) + val : val);
    }
    *out = result;
}

// One warp per row and output group. An independent kernel avoids serializing
// the final reduction behind the last CTA on deep multi-row splits.
template<int Splits, class Output>
__global__ __launch_bounds__(32, 16)
void finish_splitk(const float* __restrict__ partial, const fp16* __restrict__ svh,
                   Output* __restrict__ dst, int stride, bool residual) {
    const int lane = threadIdx.x;
    const int r = blockIdx.y;
    const int out_col = blockIdx.x * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);
    const float* p = partial + (size_t(blockIdx.x) * gridDim.y + r) * Splits * 128 + lane * 4;
    float v[4] = {};
    reduce_ordered_f4<Splits, false>(p, Splits, v);
    finish_column_group(v, w, dst + size_t(r) * stride + out_col, lane, residual);
}

// A second grid plane can project the same rows with independent scales.
struct SplitProduct {
    const fp16* suh;
    const uint32_t* trellis;
    float* partial;

    SplitProduct(const Matrix& m, float* p) : suh(m.suh.as<fp16>()), trellis(m.trellis.as<uint32_t>()), partial(p) {}

    __device__ SplitProduct select() const { return *this; }
};

struct SplitPair {
    SplitProduct a, b;

    __device__ SplitProduct select() const { return blockIdx.y ? b : a; }
};

// Match the generic product's split boundaries (16, 64 or 128 inputs).
// Eight warps share the input Hadamard and emit a contiguous 128-column group.
template<int Tiles, bool Single, int Stack = 0, class Product = SplitProduct>
__global__ void project_mul1_4bit(const fp16* __restrict__ x, Product product, int rows, int inputs) {
    const auto w = product.select();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int first = blockIdx.z * Tiles;
    int active = Single ? 1 : rows;
    int first_row = 0;
    int total = active;
    if constexpr (Stack) {
        // Pre-transformed inputs are [stack, embedding]. Plane zero projects the
        // embedding and each remaining plane takes up to eight stacked rows.
        total = (Stack + 1) * rows;
        first_row = blockIdx.y ? (int(blockIdx.y) - 1) * 8 : Stack * rows;
        if (blockIdx.y) active = min(Stack * rows - first_row, 8);
    }
    uint32_t words[Tiles];
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) {
        size_t tile = (size_t(first + j) * gridDim.x + blockIdx.x) * 8 + warp;
        words[j] = __ldg(w.trellis + tile * 32 + lane);
    }
#if defined(__HIP_PLATFORM_AMD__)
    const int r = Single ? 0 : min(lane & 15, active - 1);
    constexpr int SX_STRIDE = Single ? 128 : 136;
    alignas(16) __shared__ fp16 sx[Single ? 1 : 8][SX_STRIDE];
    const fp16* data;
    if constexpr (Stack) {
        data = x + size_t(first_row + r) * inputs + first * 16;
    } else {
        const int k128 = (first >> 3) * 128;
        if (warp < active) {
            transform_to_smem(x + size_t(warp) * inputs + k128, w.suh + k128, sx[warp], lane);
        }
        __syncthreads();
        data = sx[r] + (first & 7) * 16;
    }
    qwen4::amd_wmma::F32x8 sum_w = {};
    constexpr int TILE_UNROLL = (Tiles <= 4) ? Tiles : 2;
    #pragma unroll TILE_UNROLL
    for (int j = 0; j < Tiles; ++j) {
        const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16_32b(data + j * 16);
        uint32_t b[4];
        decode_mul1_sub4_warp<8>(words[j], lane, b);
        const qwen4::amd_wmma::F16x16 b_frag =
            qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
        sum_w = qwen4::amd_wmma::mma_exact(a_frag, b_frag, sum_w);
    }
    const int col_off = qwen4::amd_wmma::acc_col(lane);
    if constexpr (Single) {
        if (lane < 16) {
            const size_t group = size_t(blockIdx.x) * total + first_row;
            float* out = w.partial + (group * gridDim.z + blockIdx.z) * 128 + warp * 16 + col_off;
            *out = sum_w[0];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = qwen4::amd_wmma::acc_row(lane, i);
            if (row < active) {
                const size_t group = size_t(blockIdx.x) * total + first_row + row;
                float* out = w.partial + (group * gridDim.z + blockIdx.z) * 128 + warp * 16 + col_off;
                *out = sum_w[i];
            }
        }
    }
#else
    const int row = lane >> 2;
    const int col = (lane & 3) * 2;
    const int r = min(row, active - 1);
    alignas(16) __shared__ fp16 sx[Single ? 1 : 8][128];
    const fp16* data;
    if constexpr (Stack) {
        data = x + size_t(first_row + r) * inputs + first * 16 + col;
    } else {
        const int k128 = (first >> 3) * 128;
        if (warp < active) {
            transform_to_smem(x + size_t(warp) * inputs + k128, w.suh + k128, sx[warp], lane);
        }
        __syncthreads();
        data = sx[r] + (first & 7) * 16 + col;
    }
    float lo[4] = {}, hi[4] = {};
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) {
        const auto* p = reinterpret_cast<const uint32_t*>(data + j * 16);
        uint32_t a[4] = {p[0], p[0], p[4], p[4]}, b[4];
        decode_mul1_sub4_warp<8>(words[j], lane, b);
        mma_m16n8k16<fp16>(lo, a, b[0], b[1]);
        mma_m16n8k16<fp16>(hi, a, b[2], b[3]);
    }
    if (row < active) {
        const size_t group = size_t(blockIdx.x) * total + first_row + row;
        float* out = w.partial + (group * gridDim.z + blockIdx.z) * 128 + warp * 16 + col;
        *reinterpret_cast<float2*>(out) = make_float2(lo[0], lo[1]);
        *reinterpret_cast<float2*>(out + 8) = make_float2(hi[0], hi[1]);
    }
#endif
}

// Transform and project 1..8 rows of a single-part 5/6-bit mul1 matrix.
// KBlocks counts 128-element input groups per split (0 for dynamic bounds).
// Unless PartialOnly, the last CTA per output group also runs the reduction.
template<int Rate, bool Single, int WN, int WK, int NT, class Output,
         int KBlocks, int FixedSplits, bool PartialOnly, class Product = SplitProduct>
__global__ __launch_bounds__(WN * WK * 32, (PartialOnly && WK == 1) ? 6 : 4)
void fused_splitk_product(const fp16* __restrict__ x, Product product, const fp16* __restrict__ svh,
                          Output* __restrict__ dst, int rows, int inputs, int outputs, int stride,
                          bool residual, SplitkCounter* __restrict__ counters) {
    const auto weights = product.select();
    const fp16* __restrict__ suh = weights.suh;
    const uint32_t* __restrict__ trellis = weights.trellis;
    float* __restrict__ partial = weights.partial;
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int J_PER_W = 8 / WK;
    constexpr int step = 4 * Rate;
    constexpr int COLS_PER_BLK = WN * NT * 16;
    constexpr int BX_PER_128 = 128 / COLS_PER_BLK;
    constexpr int WARPS = WN * WK;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int SX_STRIDE = Single ? 128 : 136;
#else
    constexpr int SX_STRIDE = (!Single && WK > 1) ? 136 : 128;
#endif

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = (WN == 1) ? 0 : (warp_id % WN);
    const int wk = (WK == 1) ? 0 : (warp_id / WN);
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int first_col = (blockIdx.x * WN + wn) * NT;
    const int cols = outputs >> 4;

    alignas(16) __shared__ fp16 s_x[KBlocks == 1 ? 1 : 2][MAX_R][SX_STRIDE];

    const int num_k128 = inputs >> 7;
    const int k_first = KBlocks ? KBlocks * int(blockIdx.z) : (num_k128 * int(blockIdx.z)) / int(gridDim.z);
    const int k_last = KBlocks ? k_first + KBlocks : (num_k128 * int(blockIdx.z + 1)) / int(gridDim.z);
#if defined(__HIP_PLATFORM_AMD__)
    const int r_idx = Single ? 0 : min(lane & 15, rows - 1);
#else
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);
#endif
    const int active_rows = Single ? 1 : rows;

#if defined(__HIP_PLATFORM_AMD__)
    qwen4::amd_wmma::F32x8 sum_w[NT] = {};
#else
    float sum[NT][2][4] = {};
#endif

    auto preload_k = [&](int k_tile, RawWords3 (&out)[NT]) __attribute__((always_inline)) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            out[n] = load_raw3<Rate>(trellis + (size_t(k_tile) * cols + first_col + n) * step, lane);
        }
    };
    auto mma_step = [&](const fp16* sx, int j, bool has_next, int next_k,
                        RawWords3 (&pre)[NT]) __attribute__((always_inline)) {
#if defined(__HIP_PLATFORM_AMD__)
        const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16_32b(sx + j * 16);
        RawWords3 cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) cur[n] = pre[n];
        if (has_next) preload_k(next_k, pre);
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint32_t b[4];
            decode_raw3<Rate>(cur[n], lane, b);
            const qwen4::amd_wmma::F16x16 b_frag =
                qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
            sum_w[n] = qwen4::amd_wmma::mma_exact(a_frag, b_frag, sum_w[n]);
        }
#else
        const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
        uint32_t a[4] = {p[0], p[0], p[4], p[4]};
        RawWords3 cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) cur[n] = pre[n];
        if (has_next) preload_k(next_k, pre);
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint32_t b[4];
            decode_raw3<Rate>(cur[n], lane, b);
            mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
        }
#endif
    };

    auto transform_pair = [&] {
        for (int r = warp_id; r < 2 * active_rows; r += WARPS) {
            int k128 = k_first + (r & 1);
            transform_to_smem(x + size_t(r >> 1) * inputs + k128 * 128, suh + k128 * 128,
                              s_x[r & 1][r >> 1], lane);
        }
    };

#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (KBlocks == 2 && !Single && WN == 8 && WK == 1 && NT == 1) {
        // Five K-tiles in flight. The sixth buffer keeps the next write disjoint
        // from the current read until the following block-wide barrier.
        constexpr int stages = 6;
        alignas(16) __shared__ uint32_t s_tiles[stages][8 * step];
        const size_t blk_col_off = size_t(blockIdx.x) * 8 * step;
        const size_t row_words = size_t(cols) * step;
        auto issue_stage = [&](int j) __attribute__((always_inline)) {
            if (threadIdx.x < 2 * step) {
                uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(&s_tiles[j % stages][threadIdx.x * 4]));
                const uint32_t* gmem = trellis + size_t(k_first * 8 + j) * row_words + blk_col_off + threadIdx.x * 4;
                asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n"
                             :: "r"(smem_addr), "l"(gmem) : "memory");
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        };
        #pragma unroll
        for (int p = 0; p < stages - 1; ++p) issue_stage(p);
        transform_pair();
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int rem = 15 - j;
            if (rem >= stages - 2) asm volatile("cp.async.wait_group %0;\n" :: "n"(stages - 2) : "memory");
            else if (rem == 3) asm volatile("cp.async.wait_group 3;\n" ::: "memory");
            else if (rem == 2) asm volatile("cp.async.wait_group 2;\n" ::: "memory");
            else if (rem == 1) asm volatile("cp.async.wait_group 1;\n" ::: "memory");
            else asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
            if (j + stages - 1 < 16) issue_stage(j + stages - 1);
            RawWords3 cur[NT] = {load_smem_raw3<Rate>(&s_tiles[j % stages][warp_id * step], lane)};
            mma_step(s_x[j >> 3][r_idx], j & 7, false, 0, cur);
        }
    } else
#endif
    if constexpr (KBlocks == 2) {
        // Transform both input groups before the barrier, then stream all 16 tiles.
        static_assert(WK == 1);
        RawWords3 pre[NT];
        preload_k(k_first * 8, pre);
        transform_pair();
        __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
        // Keep KBlocks==2 loop rolled on AMD to stay <= 96 VGPRs (max wave occupancy).
        #pragma unroll 1
#else
        #pragma unroll
#endif
        for (int j = 0; j < 16; ++j) {
            mma_step(s_x[j / 8][r_idx], j % 8, j < 15, k_first * 8 + j + 1, pre);
        }
#if !defined(__HIP_PLATFORM_AMD__)
    } else if constexpr (KBlocks == 1 && WK == 1 && PartialOnly) {
        // Two-ahead weight prefetch overlaps DRAM latency across all 8 K-tiles.
        RawWords3 pre0[NT], pre1[NT];
        preload_k(k_first * 8, pre0);
        preload_k(k_first * 8 + 1, pre1);
        for (int r = warp_id; r < active_rows; r += WARPS) {
            transform_to_smem(x + size_t(r) * inputs + k_first * 128,
                              suh + k_first * 128, s_x[0][r], lane);
        }
        __syncthreads();
        const fp16* sx = s_x[0][r_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            mma_step(sx, j, j + 2 < 8, k_first * 8 + j + 2, (j & 1) ? pre1 : pre0);
        }
#endif
    } else {
        #pragma unroll 1
        for (int k128 = k_first; k128 < k_last; ++k128) {
            const int slot = KBlocks == 1 ? 0 : ((k128 - k_first) & 1);
            RawWords3 pre[NT];
            preload_k(k128 * 8 + wk * J_PER_W, pre);
            for (int r = warp_id; r < MAX_R; r += WARPS) {
                if (r >= active_rows) break;
                transform_to_smem(x + size_t(r) * inputs + k128 * 128,
                                  suh + k128 * 128, s_x[slot][r], lane);
            }
            __syncthreads();
            const fp16* sx = s_x[slot][r_idx];
#if defined(__HIP_PLATFORM_AMD__)
            // Keep WK == 1 (8 K-tiles) rolled to avoid VGPR spilling on AMD; WK > 1 has <= 2 tiles.
            constexpr int JJ_UNROLL = (WK == 1) ? 1 : J_PER_W;
            #pragma unroll JJ_UNROLL
#else
            #pragma unroll
#endif
            for (int jj = 0; jj < J_PER_W; ++jj) {
                const int j = wk * J_PER_W + jj;
                mma_step(sx, j, jj + 1 < J_PER_W, k128 * 8 + j + 1, pre);
            }
        }
    }

    // With one warp along K the MMA accumulators are already the partials.
    // For WK > 1, warp wk == 0 keeps its own sum in registers and reads only wk = 1..WK-1.
#if defined(__HIP_PLATFORM_AMD__)
    const int col_off = qwen4::amd_wmma::acc_col(lane);
    constexpr int SOUT_STRIDE = Single ? (WN * NT * 16) : (WN * NT * 16 + 16);
    alignas(16) __shared__ float s_out[WK > 1 ? (WK - 1) : 1][MAX_R][SOUT_STRIDE];
    if constexpr (WK > 1) {
        if (wk > 0) {
            if constexpr (Single) {
                if (lane < 16) {
                    float* dst_p = s_out[wk - 1][0] + wn * NT * 16 + col_off;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) dst_p[n * 16] = sum_w[n][0];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r_out = qwen4::amd_wmma::acc_row(lane, i);
                    if (r_out < active_rows) {
                        float* dst_p = s_out[wk - 1][r_out] + wn * NT * 16 + col_off;
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) dst_p[n * 16] = sum_w[n][i];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wk == 0) {
        if constexpr (Single) {
            if (lane < 16) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    float acc = 0.0f;
                    acc += sum_w[n][0];
                    if constexpr (WK > 1) {
                        #pragma unroll
                        for (int w = 0; w < WK - 1; ++w) {
                            acc += s_out[w][0][wn * NT * 16 + n * 16 + col_off];
                        }
                    }
                    const int out_c = (first_col + n) * 16 + col_off;
                    const int g128 = out_c >> 7;
                    const int local = out_c & 127;
                    const size_t offset = (size_t(g128) * gridDim.z + blockIdx.z) * 128 + local;
                    __stcg(partial + offset, acc);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r_out = qwen4::amd_wmma::acc_row(lane, i);
                if (r_out < active_rows) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        float acc = 0.0f;
                        acc += sum_w[n][i];
                        if constexpr (WK > 1) {
                            #pragma unroll
                            for (int w = 0; w < WK - 1; ++w) {
                                acc += s_out[w][r_out][wn * NT * 16 + n * 16 + col_off];
                            }
                        }
                        const int out_c = (first_col + n) * 16 + col_off;
                        const int g128 = out_c >> 7;
                        const int local = out_c & 127;
                        const size_t group = size_t(g128) * active_rows + r_out;
                        const size_t offset = (group * gridDim.z + blockIdx.z) * 128 + local;
                        __stcg(partial + offset, acc);
                    }
                }
            }
        }
    }
#else
    const int r_out = lane >> 2;
    const bool active = r_out < active_rows;
    constexpr int SOUT_STRIDE = Single ? (WN * NT * 16) : (WN * NT * 16 + 8);
    alignas(16) __shared__ float s_out[WK > 1 ? (WK - 1) : 1][MAX_R][SOUT_STRIDE];
    if constexpr (WK > 1) {
        if (wk > 0 && active) {
            float* dst_p = s_out[wk - 1][r_out] + wn * NT * 16 + col;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                *reinterpret_cast<float2*>(dst_p + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
                *reinterpret_cast<float2*>(dst_p + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
            }
        }
        __syncthreads();
    }

    if (wk == 0 && active) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            float2 acc0 = {}, acc1 = {};
            acc0.x += sum[n][0][0]; acc0.y += sum[n][0][1];
            acc1.x += sum[n][1][0]; acc1.y += sum[n][1][1];
            if constexpr (WK > 1) {
                #pragma unroll
                for (int w = 0; w < WK - 1; ++w) {
                    const float* sp = s_out[w][r_out] + wn * NT * 16 + n * 16 + col;
                    float2 v0 = *reinterpret_cast<const float2*>(sp);
                    float2 v1 = *reinterpret_cast<const float2*>(sp + 8);
                    acc0.x += v0.x; acc0.y += v0.y;
                    acc1.x += v1.x; acc1.y += v1.y;
                }
            }
            const int out_c = (first_col + n) * 16 + col;
            const int g128 = out_c >> 7;
            const int local = out_c & 127;
            // Keep the rows of one output group adjacent in L2.
            const size_t group = size_t(g128) * active_rows + r_out;
            const size_t offset = (group * gridDim.z + blockIdx.z) * 128 + local;
            __stcg(reinterpret_cast<float2*>(partial + offset), acc0);
            __stcg(reinterpret_cast<float2*>(partial + offset + 8), acc1);
        }
    }
#endif
    if constexpr (PartialOnly) return;

    __syncthreads();
    __shared__ int is_last;
    const int g128 = int(blockIdx.x) / BX_PER_128;
    if (threadIdx.x == 0) {
        const uint32_t total_ctas = uint32_t(BX_PER_128) * gridDim.z;
        uint32_t* cnt = &counters[g128].value;
        uint32_t prev = atomic_inc_acq_rel(cnt);
        if (prev + 1u == total_ctas) {
            store_release_u32(cnt, 0u);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (is_last) {
        const int sp = int(gridDim.z);
        const int out_col = g128 * 128 + lane * 4;
        const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);
        for (int r = warp_id; r < MAX_R; r += WARPS) {
            if (r >= active_rows) break;
            const float* base_p = partial + (size_t(g128) * active_rows + r) * sp * 128 + lane * 4;
            float v[4] = {};
            reduce_ordered_f4<FixedSplits>(base_p, sp, v);
            finish_column_group(v, w, dst + size_t(r) * stride + out_col, lane, residual);
        }
    }
}

template<int Rate, bool Single, class Output>
void launch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                       const fp16* x, Output* y, const Workspace& scratch, bool residual) {
    const int n128 = m.outputs >> 7;
    const int k128 = inputs >> 7;
    if (n128 >= kMaxCounterGroups) {
        fused_single_project<Rate, Single, Output><<<dim3(n128, 1, 1), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), y,
            rows, inputs, m.outputs, stride, residual);
        return;
    }

    const int max_scratch_splits = int(extra_partials / (size_t(rows) * m.outputs)) + 1;
    const int max_sp = std::min({k128, max_scratch_splits, 32});
    const bool small_proj = size_t(inputs) * m.outputs <= 2048ULL * 2048ULL;
    float* partial = scratch.partial.as<float>();
    auto* counters = scratch.counters.as<SplitkCounter>();

    // Keep split boundaries and the reduction order independent of row count.
    const int grid_x = small_proj ? (m.outputs >> 5) : n128;
    const int target_blocks = small_proj ? 256 : 512;
    int sp = (target_blocks + grid_x - 1) / grid_x;
    if (small_proj && grid_x < 32) sp = std::max(sp, k128);
    sp = std::min(sp, max_sp);

    auto run = [&](auto blocks_tag, auto splits_tag) {
        constexpr int KBlocks = decltype(blocks_tag)::value;
        constexpr int Splits = decltype(splits_tag)::value;
        constexpr bool PartialOnly = !Single && Splits >= 16;
        auto launch = [&](auto kernel, int threads) {
            kernel<<<dim3(grid_x, 1, sp), threads, 0, stream>>>(
                x, {m, partial}, m.svh.as<fp16>(), y, rows, inputs, m.outputs, stride, residual, counters);
        };
        if constexpr (KBlocks == 2) {
#if defined(__HIP_PLATFORM_AMD__)
            // Without CUDA cp.async, WN=4 (NT=2) reuses LDS activations across 2 N-tiles.
            constexpr int WN = 4;
#else
            constexpr int WN = Single ? 4 : 8;
#endif
            launch(fused_splitk_product<Rate, Single, WN, 1, 8 / WN, Output, KBlocks, Splits, PartialOnly>, WN * 32);
        } else if (small_proj) {
            launch(fused_splitk_product<Rate, Single, 2, 4, 1, Output, KBlocks, Splits, PartialOnly>, 256);
        } else {
            launch(fused_splitk_product<Rate, Single, 4, 1, 2, Output, KBlocks, Splits, PartialOnly>, 128);
        }
        if constexpr (PartialOnly) {
            finish_splitk<Splits><<<dim3(n128, rows), 32, 0, stream>>>(partial, m.svh.as<fp16>(), y, stride, residual);
        }
    };
    using One = std::integral_constant<int, 1>;
    if (sp == k128) {
        if (sp == 16) return run(One{}, std::integral_constant<int, 16>{});
        if (sp == 32) return run(One{}, std::integral_constant<int, 32>{});
        if (sp == 4) return run(One{}, std::integral_constant<int, 4>{});
    }
    if (!small_proj && sp == 8 && k128 == 16) {
        return run(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
    }
    run(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
}

template<bool Single, class Output>
void dispatch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                         const fp16* x, Output* y, const Workspace& scratch, bool residual) {
    if (m.rate2 == 10) {
        launch_small_rows<10, Single>(stream, m, rows, inputs, stride, x, y, scratch, residual);
    } else {
        launch_small_rows<12, Single>(stream, m, rows, inputs, stride, x, y, scratch, residual);
    }
}

// Pair 2048 x 512 projections without repacking their weights. Preserve the
// independent split order and round both operands to FP16 before SiLU.
template<int Splits>
__global__ void finish_pair(const float* partial, const fp16* svh0, const fp16* svh1,
                            fp16* dst0, fp16* dst1) {
    const int lane = threadIdx.x;
    const int col = blockIdx.x * 128 + lane * 4;
    const int out = blockIdx.y * 512 + col;
    const int group = (blockIdx.x * gridDim.y + blockIdx.y) * Splits * 128 + lane * 4;
    auto project_one = [&](int index, const fp16* scale) {
        float v[4] = {};
        reduce_ordered_f4<Splits, false>(partial + index * gridDim.y * 512 * Splits + group, Splits, v);
        Pack<fp16> result;
        finish_column_group(v, *reinterpret_cast<const Pack<fp16>*>(scale + col), result.v, lane, false);
        return result;
    };
    if (!dst1) {
        auto gate = project_one(0, svh0);
        auto up = project_one(1, svh1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g = float(gate.v[i]);
            gate.v[i] = fp16((g / (1.0f + expf(-g))) * float(up.v[i]));
        }
        *reinterpret_cast<Pack<fp16>*>(dst0 + out) = gate;
    } else {
        auto value = project_one(blockIdx.z, blockIdx.z ? svh1 : svh0);
        *reinterpret_cast<Pack<fp16>*>((blockIdx.z ? dst1 : dst0) + out) = value;
    }
}

#include "exl3_prefill.cuh"

template<int PrefillRows = 33, class Output>
void project(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride, const fp16* x,
             Output* y, const Workspace& scratch, bool residual, const Matrix* gate = nullptr) {
    if (m.fitq.data) {
        if (gate) {
            throw std::runtime_error("FITQ projection does not support fused EXL3 gate");
        }
        if (m.fitq.inputs != inputs || m.fitq.outputs != m.outputs) {
            throw std::runtime_error("FITQ projection dimension mismatch");
        }
        fitq::project(stream, m.fitq, total, stride, x, y,
                      scratch.input.ptr, scratch.input.bytes, residual,
                      scratch.partial.ptr, scratch.partial.bytes);
        return;
    }
    fp16* transformed = scratch.input.as<fp16>();
    float* partial = scratch.partial.as<float>();
    const bool mul1 = !gate && m.parts() == 1 && m.codebook == 2 &&
        inputs > 0 && m.outputs > 0 && (inputs & 127) == 0 && (m.outputs & 127) == 0;
    if (mul1 && total > 0 && total <= 8 && m.rate2 == 8) {
        const int n128 = m.outputs >> 7;
        if (n128 >= kMaxCounterGroups) {
            auto kernel = total == 1
                ? fused_single_project<8, true, Output>
                : fused_single_project<8, false, Output>;
            kernel<<<dim3(n128, 1, 1), 128, 0, stream>>>(
                x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), y,
                total, inputs, m.outputs, stride, residual);
            return;
        }
        const int sp = splits(total, inputs, m.outputs);
        if (sp == 16 || sp == 32) {
            auto launch = [&](auto kernel) {
                kernel<<<dim3(n128, 1, sp), 256, 0, stream>>>(x, {m, partial}, total, inputs);
                auto reduce = sp == 16 ? finish_splitk<16, Output> : finish_splitk<32, Output>;
                reduce<<<dim3(n128, total), 32, 0, stream>>>(partial, m.svh.as<fp16>(), y, stride, residual);
            };
            if (inputs == 128 * sp) return launch(total == 1 ? project_mul1_4bit<8, true> : project_mul1_4bit<8, false>);
            if (inputs == 64 * sp) return launch(total == 1 ? project_mul1_4bit<4, true> : project_mul1_4bit<4, false>);
            if (inputs == 16 * sp) return launch(total == 1 ? project_mul1_4bit<1, true> : project_mul1_4bit<1, false>);
        }
    }
    if (mul1 && total > 0 && total <= 8 && (m.rate2 == 10 || m.rate2 == 12)) {
        if (total == 1) {
            dispatch_small_rows<true>(stream, m, 1, inputs, stride, x, y, scratch, residual);
        } else {
            dispatch_small_rows<false>(stream, m, total, inputs, stride, x, y, scratch, residual);
        }
        return;
    }
    if (mul1 && total >= PrefillRows && is_mul1_dense(m.rate2)) {
        dispatch_mul1_dense(m.rate2, [&](auto rate_tag) {
            prefill::project_prefill_mul1<decltype(rate_tag)::value>(
                stream, m, total, inputs, stride, x, y, transformed, partial, residual);
        });
        return;
    }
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
#include "exl3_wide_verify.cuh"

// Pass only one destination for the shared expert's gated activation.
inline bool project_pair(cudaStream_t stream, const Matrix& a, const Matrix& b, int rows, int inputs,
                         const fp16* x, const Workspace& scratch, fp16* dst0, fp16* dst1 = nullptr,
                         bool verify = false) {
    if (a.fitq.data || b.fitq.data) {
        if (!a.fitq.data || !b.fitq.data) return false;
        if (a.fitq.inputs != inputs || b.fitq.inputs != inputs ||
            a.fitq.outputs != a.outputs || b.fitq.outputs != b.outputs) return false;
        return fitq::project_pair(stream, a.fitq, b.fitq, rows, a.outputs, x, dst0, dst1,
                                  scratch.input.ptr, scratch.input.bytes,
                                  scratch.partial.ptr, scratch.partial.bytes);
    }
    if (rows < 1 || (rows > 8 && !verify) || inputs != 2048 || a.outputs != 512 || b.outputs != 512 ||
        a.parts() != 1 || b.parts() != 1 || a.codebook != 2 || b.codebook != 2 ||
        a.rate2 != b.rate2 || !is_mul1_dense(a.rate2)) return false;
    static_assert(extra_partials >= 8 * 512 * 2 * 32);
    static_assert(extra_partials >= wide_verify::ROWS * 512 * 2 * 16);
    const int sp = a.rate2 == 8 ? 32 : 16;
    const bool wide = verify && rows > 8 && (a.rate2 == 10 || a.rate2 == 12);
    const int step = wide ? wide_verify::ROWS : 8;
    float* p = scratch.partial.as<float>();
    auto reduce = sp == 16 ? finish_pair<16> : finish_pair<32>;
    for (int i = 0; i < rows; i += step) {
        const int n = std::min(rows - i, step);
        const auto* src = x + size_t(i) * inputs;
        if (wide && n > 8) {
            if (a.rate2 == 10) wide_verify::project_pair_512<10>(stream, a, b, n, src, p);
            else wide_verify::project_pair_512<12>(stream, a, b, n, src, p);
        } else {
            SplitPair pair{{a, p}, {b, p + size_t(n) * 512 * sp}};
            if (a.rate2 == 8) {
                project_mul1_4bit<4, false><<<dim3(4, 2, sp), 256, 0, stream>>>(src, pair, n, inputs);
            } else if (a.rate2 == 10) {
                fused_splitk_product<10, false, 2, 4, 1, fp16, 1, 16, true>
                    <<<dim3(16, 2, sp), 256, 0, stream>>>(src, pair, nullptr, nullptr, n, inputs, 512, 512, false, nullptr);
            } else {
                fused_splitk_product<12, false, 2, 4, 1, fp16, 1, 16, true>
                    <<<dim3(16, 2, sp), 256, 0, stream>>>(src, pair, nullptr, nullptr, n, inputs, 512, 512, false, nullptr);
            }
        }
        reduce<<<dim3(4, n, dst1 ? 2 : 1), 32, 0, stream>>>(
            p, a.svh.as<fp16>(), b.svh.as<fp16>(),
            dst0 + size_t(i) * 512, dst1 ? dst1 + size_t(i) * 512 : nullptr);
    }
    return true;
}

} // namespace exl3
