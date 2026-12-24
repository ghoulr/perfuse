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

__device__ __forceinline__ void transform_to_smem(const fp16* __restrict__ x_row,
                                                  const fp16* __restrict__ suh_k,
                                                  fp16* dst, int lane) {
    auto a = *reinterpret_cast<const Pack<fp16>*>(x_row + lane * 4);
    auto w = *reinterpret_cast<const Pack<fp16>*>(suh_k + lane * 4);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], w.v[j]));
    had128(v, lane);
    Pack<fp16> result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) result.v[j] = fp16(v[j]);
    *reinterpret_cast<Pack<fp16>*>(dst + lane * 4) = result;
}

// Fully fused single-kernel projection for small row counts (1..8) on single-part
// 5/6-bit mul1 matrices when outputs/128 saturates SMs without cross-block split-K.
template<int Rate, int Book, bool Single, class Output>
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
                fragment<Rate, Book>(tile, lane, Rate, Book, b);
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

    const int out_col = block_col128 * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);
    for (int r = warp_id; r < (Single ? 1 : rows); r += WN) {
        auto p = *reinterpret_cast<const float4*>(smem.out[r] + lane * 4);
        float v[4] = {p.x, p.y, p.z, p.w};
        had128(v, lane);
        auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(r) * stride + out_col);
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

// Compact 3-word register-window decoder for 5-bit (rate2=10) and 6-bit (rate2=12)
// mul1 tiles. Cuts global loads from 8 to 3 per tile and packs HFMA2 across pairs.
struct RawWords3 {
    uint32_t u0, u1, u2;
};

__device__ __forceinline__ uint32_t decode_pair_mul1(uint32_t pair, int shift) {
    uint32_t idx_a = (pair >> shift) & 0xffffu;
    uint32_t idx_b = pair & 0xffffu;
    uint32_t bits_a = __dp4a(idx_a * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t bits_b = __dp4a(idx_b * 0x83dcd12du, 0x01010101u, 0x6400u);
    uint32_t packed = __byte_perm(bits_a, bits_b, 0x5410u);
    __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                        __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
                        __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template<int Rate>
__device__ __forceinline__ RawWords3 load_raw3(const uint32_t* __restrict__ tile, int lane) {
    if constexpr (Rate == 10) {
        const int base = (5 * lane) >> 2;
        return {__ldg(tile + (base ? base - 1 : 39)), __ldg(tile + base), __ldg(tile + base + 1)};
    } else {
        const int base = (3 * lane) >> 1;
        return {__ldg(tile + (base ? base - 1 : 47)), __ldg(tile + base), __ldg(tile + base + 1)};
    }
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
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;"
                 : "=r"(old) : "l"(addr) : "memory");
    return old;
}

__device__ __forceinline__ void store_release_u32(uint32_t* addr, uint32_t val) {
    asm volatile("st.global.release.gpu.u32 [%0], %1;"
                 :: "l"(addr), "r"(val) : "memory");
}

// Pipelined ordered FP32 reduction across splits 0..sp-1 with L2-coherent loads.
__device__ __forceinline__ void reduce_ordered_f4(const float* __restrict__ base_p, int sp, float (&v)[4]) {
    int s = 0;
    for (; s + 8 <= sp; s += 8) {
        float4 p0 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 0) * 128));
        float4 p1 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 1) * 128));
        float4 p2 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 2) * 128));
        float4 p3 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 3) * 128));
        float4 p4 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 4) * 128));
        float4 p5 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 5) * 128));
        float4 p6 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 6) * 128));
        float4 p7 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 7) * 128));
        v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
        v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
        v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
        v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
        v[0] += p4.x; v[1] += p4.y; v[2] += p4.z; v[3] += p4.w;
        v[0] += p5.x; v[1] += p5.y; v[2] += p5.z; v[3] += p5.w;
        v[0] += p6.x; v[1] += p6.y; v[2] += p6.z; v[3] += p6.w;
        v[0] += p7.x; v[1] += p7.y; v[2] += p7.z; v[3] += p7.w;
    }
    for (; s + 4 <= sp; s += 4) {
        float4 p0 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 0) * 128));
        float4 p1 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 1) * 128));
        float4 p2 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 2) * 128));
        float4 p3 = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s + 3) * 128));
        v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
        v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
        v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
        v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
    }
    for (; s < sp; ++s) {
        float4 p = __ldcg(reinterpret_cast<const float4*>(base_p + size_t(s) * 128));
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
}

// Fused inline-transform + intra-k128 split-K product + last-CTA ordered reduction
// for small row counts (1..8) on single-part 5/6-bit mul1 matrices.
// The last CTA finishing each 128-column group runs the
// ordered FP32 reduction, Hadamard transform, and output store in-place.
template<int Rate, int Book, bool Single, int WN, int WK, int NT, class Output>
__global__ __launch_bounds__(WN * WK * 32, 4)
void fused_splitk_product(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                          const uint32_t* __restrict__ trellis, const fp16* __restrict__ svh,
                          float* __restrict__ partial, Output* __restrict__ dst,
                          int rows, int inputs, int outputs, int stride, bool residual,
                          SplitkCounter* __restrict__ counters) {
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int J_PER_W = 8 / WK;
    constexpr int step = 4 * Rate;
    constexpr int COLS_PER_BLK = WN * NT * 16;
    constexpr int BX_PER_128 = 128 / COLS_PER_BLK;
    constexpr int WARPS = WN * WK;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = (WN == 1) ? 0 : (warp_id % WN);
    const int wk = (WK == 1) ? 0 : (warp_id / WN);
    const int col = (lane & 3) * 2;
    const int first_col = (blockIdx.x * WN + wn) * NT;
    const int cols = outputs >> 4;
    const int n128 = outputs >> 7;

    alignas(16) __shared__ fp16 s_x[2][MAX_R][128];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * int(blockIdx.z)) / int(gridDim.z);
    const int k_last = (num_k128 * int(blockIdx.z + 1)) / int(gridDim.z);
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);
    const int active_rows = Single ? 1 : rows;

    float sum[NT][2][4] = {};

    auto preload_k = [&](int k_tile, RawWords3 (&out)[NT]) __attribute__((always_inline)) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            out[n] = load_raw3<Rate>(trellis + (size_t(k_tile) * cols + first_col + n) * step, lane);
        }
    };
    auto mma_step = [&](const fp16* sx, int j, bool has_next, int next_k,
                        RawWords3 (&pre)[NT]) __attribute__((always_inline)) {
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
    };

    #pragma unroll 1
    for (int k128 = k_first; k128 < k_last; ++k128) {
        const int slot = (k128 - k_first) & 1;
        RawWords3 pre[NT];
        preload_k(k128 * 8 + wk * J_PER_W, pre);
        for (int r = warp_id; r < active_rows; r += WARPS) {
            transform_to_smem(x + size_t(r) * inputs + k128 * 128,
                              suh + k128 * 128, s_x[slot][r], lane);
        }
        __syncthreads();
        const fp16* sx = s_x[slot][r_idx];
        #pragma unroll
        for (int jj = 0; jj < J_PER_W; ++jj) {
            const int j = wk * J_PER_W + jj;
            mma_step(sx, j, jj + 1 < J_PER_W, k128 * 8 + j + 1, pre);
        }
    }


    const int r_out = lane >> 2;
    alignas(16) __shared__ float s_out[WK][MAX_R][WN * NT * 16];
    if (Single ? (lane < 4) : (r_out < rows)) {
        float* dst_p = s_out[wk][Single ? 0 : r_out] + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst_p + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst_p + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
    __syncthreads();

    if (wk == 0 && (Single ? (lane < 4) : (r_out < rows))) {
        const int t = Single ? 0 : r_out;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            float2 acc0 = make_float2(0.f, 0.f);
            float2 acc1 = make_float2(0.f, 0.f);
            #pragma unroll
            for (int w = 0; w < WK; ++w) {
                const float* sp = s_out[w][t] + wn * NT * 16 + n * 16 + col;
                float2 v0 = *reinterpret_cast<const float2*>(sp);
                float2 v1 = *reinterpret_cast<const float2*>(sp + 8);
                acc0.x += v0.x; acc0.y += v0.y;
                acc1.x += v1.x; acc1.y += v1.y;
            }
            const int out_c = (first_col + n) * 16 + col;
            const int g128 = out_c >> 7;
            const int local = out_c & 127;
            const size_t offset = ((size_t(t) * n128 + g128) * gridDim.z + blockIdx.z) * 128 + local;
            *reinterpret_cast<float2*>(partial + offset) = acc0;
            *reinterpret_cast<float2*>(partial + offset + 8) = acc1;
        }
    }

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
        for (int r = warp_id; r < active_rows; r += WARPS) {
            const float* base_p = partial + (size_t(r) * n128 + g128) * sp * 128 + lane * 4;
            float v[4] = {};
            reduce_ordered_f4(base_p, sp, v);
            had128(v, lane);
            auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(r) * stride + out_col);
            Pack<Output> result;
            if (residual) result = *out;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float val = __fmul_rn(v[i], float(w.v[i]));
                result.v[i] = Output(residual ? float(result.v[i]) + val : val);
            }
            *out = result;
        }
    }
}

__device__ __forceinline__ void stcg_f2(float* addr, float2 v) {
    asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};"
                 :: "l"(addr), "f"(v.x), "f"(v.y) : "memory");
}

__device__ __forceinline__ float4 ldcg_l2_f4(const float* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.cg.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(addr));
    return v;
#else
    return __ldcg(reinterpret_cast<const float4*>(addr));
#endif
}

__device__ __forceinline__ float2 ldcg_l2_f2(const float* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float2 v;
    asm volatile("ld.global.cg.L2::256B.v2.f32 {%0, %1}, [%2];"
                 : "=f"(v.x), "=f"(v.y) : "l"(addr));
    return v;
#else
    return __ldcg(reinterpret_cast<const float2*>(addr));
#endif
}

__device__ __forceinline__ float4 ldnc_l2_f4(const float* addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.nc.L2::256B.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(addr));
    return v;
#else
    return __ldg(reinterpret_cast<const float4*>(addr));
#endif
}

__device__ __forceinline__ RawWords3 load_raw3_r10_l2(const uint32_t* __restrict__ tile, int lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int base = (5 * lane) >> 2;
    uint32_t u0, u1, u2;
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(u0) : "l"(tile + (base ? base - 1 : 39)));
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(u1) : "l"(tile + base));
    asm("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(u2) : "l"(tile + base + 1));
    return {u0, u1, u2};
#else
    return load_raw3<10>(tile, lane);
#endif
}

template<bool Coherent, int FixedSp>
__device__ __forceinline__ void reduce_ordered_r10_f4(const float* __restrict__ base_p,
                                                      size_t split_stride, int sp_arg,
                                                      float (&v)[4]) {
    auto load4 = [&](int s) __attribute__((always_inline)) -> float4 {
        const float* p = base_p + size_t(s) * split_stride;
        if constexpr (Coherent) return ldcg_l2_f4(p);
        else return ldnc_l2_f4(p);
    };
    if constexpr (FixedSp > 0) {
        constexpr int G = FixedSp / 8;
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const int s = g * 8;
            float4 p0 = load4(s + 0), p1 = load4(s + 1), p2 = load4(s + 2), p3 = load4(s + 3);
            float4 p4 = load4(s + 4), p5 = load4(s + 5), p6 = load4(s + 6), p7 = load4(s + 7);
            v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
            v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
            v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
            v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
            v[0] += p4.x; v[1] += p4.y; v[2] += p4.z; v[3] += p4.w;
            v[0] += p5.x; v[1] += p5.y; v[2] += p5.z; v[3] += p5.w;
            v[0] += p6.x; v[1] += p6.y; v[2] += p6.z; v[3] += p6.w;
            v[0] += p7.x; v[1] += p7.y; v[2] += p7.z; v[3] += p7.w;
        }
        constexpr int REM = FixedSp % 8;
        if constexpr (REM > 0) {
            float4 ps[REM];
            #pragma unroll
            for (int i = 0; i < REM; ++i) ps[i] = load4(G * 8 + i);
            #pragma unroll
            for (int i = 0; i < REM; ++i) {
                v[0] += ps[i].x; v[1] += ps[i].y; v[2] += ps[i].z; v[3] += ps[i].w;
            }
        }
    } else {
        int s = 0;
        for (; s + 8 <= sp_arg; s += 8) {
            float4 p0 = load4(s + 0), p1 = load4(s + 1), p2 = load4(s + 2), p3 = load4(s + 3);
            float4 p4 = load4(s + 4), p5 = load4(s + 5), p6 = load4(s + 6), p7 = load4(s + 7);
            v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
            v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
            v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
            v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
            v[0] += p4.x; v[1] += p4.y; v[2] += p4.z; v[3] += p4.w;
            v[0] += p5.x; v[1] += p5.y; v[2] += p5.z; v[3] += p5.w;
            v[0] += p6.x; v[1] += p6.y; v[2] += p6.z; v[3] += p6.w;
            v[0] += p7.x; v[1] += p7.y; v[2] += p7.z; v[3] += p7.w;
        }
        for (; s + 4 <= sp_arg; s += 4) {
            float4 p0 = load4(s + 0), p1 = load4(s + 1), p2 = load4(s + 2), p3 = load4(s + 3);
            v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
            v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
            v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
            v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
        }
        for (; s < sp_arg; ++s) {
            float4 p = load4(s);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
    }
}

template<class Output>
__device__ __forceinline__ void had_scale_store_r10(float (&v)[4], Pack<fp16> w, Output* __restrict__ dst,
                                                    int r, int stride, int out_col, int lane, bool residual) {
    had128(v, lane);
    auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(r) * stride + out_col);
    Pack<Output> result;
    if (residual) result = *out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = __fmul_rn(v[i], float(w.v[i]));
        result.v[i] = Output(residual ? float(result.v[i]) + val : val);
    }
    *out = result;
}

template<bool Single, int WN, int WK, int NT, bool RowMajorSplit>
__device__ __forceinline__ void r10_sk1_compute_store(
    const fp16* __restrict__ x, const fp16* __restrict__ suh,
    const uint32_t* __restrict__ trellis, float* __restrict__ partial,
    int rows, int inputs, int outputs, int sp, int k128,
    int warp_id, int lane, int g128) {
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int J_PER_W = 8 / WK;
    constexpr int step = 40;
    constexpr int WARPS = WN * WK;

    const int wn = (WN == 1) ? 0 : (warp_id % WN);
    const int wk = (WK == 1) ? 0 : (warp_id / WN);
    const int col = (lane & 3) * 2;
    const int first_col = (int(blockIdx.x) * WN + wn) * NT;
    const int cols = outputs >> 4;
    const int active_rows = Single ? 1 : rows;
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);

    alignas(16) __shared__ fp16 s_x[MAX_R][128];

    const size_t base_tile = size_t(k128 * 8 + wk * J_PER_W) * cols + first_col;
    RawWords3 pre[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) pre[n] = load_raw3_r10_l2(trellis + (base_tile + n) * step, lane);
    for (int r = warp_id; r < active_rows; r += WARPS) {
        transform_to_smem(x + size_t(r) * inputs + k128 * 128, suh + k128 * 128, s_x[r], lane);
    }
    __syncthreads();

    const fp16* sx = s_x[r_idx];
    float sum[NT][2][4] = {};
    #pragma unroll
    for (int jj = 0; jj < J_PER_W; ++jj) {
        const int j = wk * J_PER_W + jj;
        const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
        uint32_t a[4] = {p[0], p[0], p[4], p[4]};
        RawWords3 cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) cur[n] = pre[n];
        if (jj + 1 < J_PER_W) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                pre[n] = load_raw3_r10_l2(trellis + (base_tile + size_t(jj + 1) * cols + n) * step, lane);
            }
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            uint32_t b[4];
            decode_raw3<10>(cur[n], lane, b);
            mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
        }
    }

    auto write_pair = [&](int t, int n, float2 v0, float2 v1) __attribute__((always_inline)) {
        const int local = ((first_col + n) * 16 + col) & 127;
        const size_t offset = RowMajorSplit
            ? (((size_t(g128) * active_rows + t) * sp + k128) * 128 + local)
            : (((size_t(g128) * sp + k128) * active_rows + t) * 128 + local);
        stcg_f2(partial + offset, v0);
        stcg_f2(partial + offset + 8, v1);
    };

    const int r_out = lane >> 2;
    if constexpr (WK == 1) {
        if (Single ? (lane < 4) : (r_out < rows)) {
            const int t = Single ? 0 : r_out;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                write_pair(t, n, make_float2(0.f + sum[n][0][0], 0.f + sum[n][0][1]),
                           make_float2(0.f + sum[n][1][0], 0.f + sum[n][1][1]));
            }
        }
    } else {
        alignas(16) __shared__ float s_out[WK][MAX_R][WN * NT * 16];
        if (Single ? (lane < 4) : (r_out < rows)) {
            float* dst_p = s_out[wk][Single ? 0 : r_out] + wn * NT * 16 + col;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                *reinterpret_cast<float2*>(dst_p + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
                *reinterpret_cast<float2*>(dst_p + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
            }
        }
        __syncthreads();
        if (wk == 0 && (Single ? (lane < 4) : (r_out < rows))) {
            const int t = Single ? 0 : r_out;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                float2 acc0 = make_float2(0.f, 0.f);
                float2 acc1 = make_float2(0.f, 0.f);
                #pragma unroll
                for (int w = 0; w < WK; ++w) {
                    const float* sp_p = s_out[w][t] + wn * NT * 16 + n * 16 + col;
                    float2 v0 = *reinterpret_cast<const float2*>(sp_p);
                    float2 v1 = *reinterpret_cast<const float2*>(sp_p + 8);
                    acc0.x += v0.x; acc0.y += v0.y;
                    acc1.x += v1.x; acc1.y += v1.y;
                }
                write_pair(t, n, acc0, acc1);
            }
        }
    }
}

// Stage 1 for 5-bit mul1 (Rate 10, Book 2) multi-row deep split-K (sp == k128, sp >= 16):
// writes ordered per-split partials directly without atomic counters or last-CTA tail stalls.
template<int WN, int WK, int NT, int MinBlks>
__global__ __launch_bounds__(WN * WK * 32, MinBlks)
void r10_part_sk1(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                  const uint32_t* __restrict__ trellis, float* __restrict__ partial,
                  int rows, int inputs, int outputs) {
    constexpr int BX_PER_128 = 128 / (WN * NT * 16);
    const int g128 = int(blockIdx.x) / BX_PER_128;
    r10_sk1_compute_store<false, WN, WK, NT, true>(
        x, suh, trellis, partial, rows, inputs, outputs,
        int(gridDim.z), int(blockIdx.z), threadIdx.x >> 5, threadIdx.x & 31, g128);
}

// Stage 2 for 5-bit mul1 multi-row deep split-K: 1 warp per (128-col group, row),
// zero shared memory, exact ascending split-K order, Hadamard + output scale + store.
template<int FixedSp, class Output>
__global__ __launch_bounds__(32, 16)
void r10_finish_ordered(const float* __restrict__ partial, const fp16* __restrict__ svh,
                        Output* __restrict__ dst, int rows, int stride, int sp_arg, bool residual) {
    const int sp = FixedSp > 0 ? FixedSp : sp_arg;
    const int g128 = int(blockIdx.x);
    const int r = int(blockIdx.y);
    const int lane = threadIdx.x;
    const float* base_p = partial + (size_t(g128) * rows + r) * sp * 128 + lane * 4;
    float v[4] = {};
    reduce_ordered_r10_f4<false, FixedSp>(base_p, 128, sp, v);
    const int out_col = g128 * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);
    had_scale_store_r10(v, w, dst, r, stride, out_col, lane, residual);
}

// Fused single-kernel 5-bit mul1 path when sp * 2 == k128 and !small_proj (e.g. 2048 -> 8192):
// transforms both k128 slices up front so all 16 k-tiles pipeline without mid-loop barriers.
template<bool Single, int WN, int NT, class Output>
__global__ __launch_bounds__(WN * 32, 4)
void r10_fused_dblk128(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                       const uint32_t* __restrict__ trellis, const fp16* __restrict__ svh,
                       float* __restrict__ partial, Output* __restrict__ dst,
                       int rows, int inputs, int outputs, int stride, bool residual,
                       SplitkCounter* __restrict__ counters) {
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int step = 40;
    constexpr int WARPS = WN;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col = (lane & 3) * 2;
    const int first_col = (int(blockIdx.x) * WN + warp_id) * NT;
    const int cols = outputs >> 4;
    const int sp = int(gridDim.z);
    const int active_rows = Single ? 1 : rows;
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);

    alignas(16) __shared__ union {
        fp16 x[2][MAX_R][128];
        float red[MAX_R][128];
    } smem;

    const int k_first = int(blockIdx.z) * 2;
    const size_t base0 = size_t(k_first * 8) * cols + first_col;
    RawWords3 pre[NT];
    #pragma unroll
    for (int n = 0; n < NT; ++n) pre[n] = load_raw3_r10_l2(trellis + (base0 + n) * step, lane);

    const int total_slices = 2 * active_rows;
    for (int t = warp_id; t < total_slices; t += WARPS) {
        const int dk = Single ? t : (t / active_rows);
        const int r = Single ? 0 : (t % active_rows);
        transform_to_smem(x + size_t(r) * inputs + (k_first + dk) * 128,
                          suh + (k_first + dk) * 128, smem.x[dk][r], lane);
    }
    __syncthreads();

    float sum[NT][2][4] = {};
    #pragma unroll
    for (int dk = 0; dk < 2; ++dk) {
        const fp16* sx = smem.x[dk][r_idx];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kt = dk * 8 + j;
            const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            RawWords3 cur[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) cur[n] = pre[n];
            if (kt + 1 < 16) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    pre[n] = load_raw3_r10_l2(trellis + (base0 + size_t(kt + 1) * cols + n) * step, lane);
                }
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                decode_raw3<10>(cur[n], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
        }
    }

    const int r_out = lane >> 2;
    const int g128 = int(blockIdx.x);
    if (Single ? (lane < 4) : (r_out < rows)) {
        const int t = Single ? 0 : r_out;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int local = (warp_id * NT + n) * 16 + col;
            const size_t offset = ((size_t(g128) * sp + blockIdx.z) * active_rows + t) * 128 + local;
            stcg_f2(partial + offset, make_float2(0.f + sum[n][0][0], 0.f + sum[n][0][1]));
            stcg_f2(partial + offset + 8, make_float2(0.f + sum[n][1][0], 0.f + sum[n][1][1]));
        }
    }

    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        uint32_t* cnt = &counters[g128].value;
        uint32_t prev = atomic_inc_acq_rel(cnt);
        if (prev + 1u == uint32_t(sp)) {
            store_release_u32(cnt, 0u);
            is_last = 1;
        } else {
            is_last = 0;
        }
    }
    __syncthreads();
    if (!is_last) return;

    const size_t split_stride = size_t(active_rows) * 128;
    const int out_col = g128 * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);

    if constexpr (!Single && WARPS == 8) {
        if (active_rows * 2 <= WARPS) {
            const int r = warp_id >> 1;
            const int half_id = warp_id & 1;
            if (r < active_rows) {
                const int col_off = half_id * 64 + lane * 2;
                const float* base_p = partial + (size_t(g128) * sp * active_rows + r) * 128 + col_off;
                float v0 = 0.f, v1 = 0.f;
                int s = 0;
                for (; s + 8 <= sp; s += 8) {
                    float2 p0 = ldcg_l2_f2(base_p + size_t(s + 0) * split_stride);
                    float2 p1 = ldcg_l2_f2(base_p + size_t(s + 1) * split_stride);
                    float2 p2 = ldcg_l2_f2(base_p + size_t(s + 2) * split_stride);
                    float2 p3 = ldcg_l2_f2(base_p + size_t(s + 3) * split_stride);
                    float2 p4 = ldcg_l2_f2(base_p + size_t(s + 4) * split_stride);
                    float2 p5 = ldcg_l2_f2(base_p + size_t(s + 5) * split_stride);
                    float2 p6 = ldcg_l2_f2(base_p + size_t(s + 6) * split_stride);
                    float2 p7 = ldcg_l2_f2(base_p + size_t(s + 7) * split_stride);
                    v0 += p0.x; v1 += p0.y; v0 += p1.x; v1 += p1.y;
                    v0 += p2.x; v1 += p2.y; v0 += p3.x; v1 += p3.y;
                    v0 += p4.x; v1 += p4.y; v0 += p5.x; v1 += p5.y;
                    v0 += p6.x; v1 += p6.y; v0 += p7.x; v1 += p7.y;
                }
                for (; s < sp; ++s) {
                    float2 p = ldcg_l2_f2(base_p + size_t(s) * split_stride);
                    v0 += p.x; v1 += p.y;
                }
                *reinterpret_cast<float2*>(smem.red[r] + col_off) = make_float2(v0, v1);
            }
            __syncthreads();
            if (warp_id < active_rows) {
                float4 p = *reinterpret_cast<const float4*>(smem.red[warp_id] + lane * 4);
                float v[4] = {p.x, p.y, p.z, p.w};
                had_scale_store_r10(v, w, dst, warp_id, stride, out_col, lane, residual);
            }
            return;
        }
    }

    for (int r = warp_id; r < active_rows; r += WARPS) {
        const float* base_p = partial + (size_t(g128) * sp * active_rows + r) * 128 + lane * 4;
        float v[4] = {};
        reduce_ordered_r10_f4<true, 0>(base_p, split_stride, sp, v);
        had_scale_store_r10(v, w, dst, r, stride, out_col, lane, residual);
    }
}

// Fused single-kernel 5-bit mul1 path when sp == k128 (Single=true or shallow split-K):
// drops outer k128 loop, skips s_out when WK == 1, uses compact per-group partials and FixedSp unroll.
template<bool Single, int WN, int WK, int NT, int FixedSp, class Output>
__global__ __launch_bounds__(WN * WK * 32, 4)
void r10_fused_sk1(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                   const uint32_t* __restrict__ trellis, const fp16* __restrict__ svh,
                   float* __restrict__ partial, Output* __restrict__ dst,
                   int rows, int inputs, int outputs, int stride, bool residual,
                   SplitkCounter* __restrict__ counters) {
    constexpr int BX_PER_128 = 128 / (WN * NT * 16);
    constexpr int WARPS = WN * WK;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sp = FixedSp > 0 ? FixedSp : int(gridDim.z);
    const int g128 = int(blockIdx.x) / BX_PER_128;
    const int active_rows = Single ? 1 : rows;

    r10_sk1_compute_store<Single, WN, WK, NT, false>(
        x, suh, trellis, partial, rows, inputs, outputs,
        sp, int(blockIdx.z), warp_id, lane, g128);

    __syncthreads();
    __shared__ int is_last;
    if (threadIdx.x == 0) {
        const uint32_t total_ctas = uint32_t(BX_PER_128) * sp;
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
    if (!is_last) return;

    const size_t split_stride = size_t(active_rows) * 128;
    const int out_col = g128 * 128 + lane * 4;
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);
    for (int r = warp_id; r < active_rows; r += WARPS) {
        const float* base_p = partial + (size_t(g128) * sp * active_rows + r) * 128 + lane * 4;
        float v[4] = {};
        reduce_ordered_r10_f4<true, FixedSp>(base_p, split_stride, sp, v);
        had_scale_store_r10(v, w, dst, r, stride, out_col, lane, residual);
    }
}

template<bool Single, int WN, int WK, int NT, class Output>
inline void launch_r10_fused_sk1(cudaStream_t stream, int grid_x, int sp, const fp16* x,
                                 const Matrix& m, float* partial, Output* y, int rows,
                                 int inputs, int stride, bool residual, SplitkCounter* counters) {
    const int threads = WN * WK * 32;
    auto go = [&](auto fixed_sp_tag) {
        constexpr int F = decltype(fixed_sp_tag)::value;
        r10_fused_sk1<Single, WN, WK, NT, F, Output><<<dim3(grid_x, 1, sp), threads, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), partial, y,
            rows, inputs, m.outputs, stride, residual, counters);
    };
    if (sp == 4) {
        go(std::integral_constant<int, 4>{});
    } else if constexpr (Single) {
        if (sp == 16) go(std::integral_constant<int, 16>{});
        else if (sp == 32) go(std::integral_constant<int, 32>{});
        else go(std::integral_constant<int, 0>{});
    } else {
        go(std::integral_constant<int, 0>{});
    }
}

template<class Output>
inline void launch_r10_finish(cudaStream_t stream, int n128, int rows, int sp,
                              const float* partial, const fp16* svh, Output* y,
                              int stride, bool residual) {
    auto go = [&](auto fixed_sp_tag) {
        constexpr int F = decltype(fixed_sp_tag)::value;
        r10_finish_ordered<F, Output><<<dim3(n128, rows), 32, 0, stream>>>(
            partial, svh, y, rows, stride, sp, residual);
    };
    if (sp == 16) go(std::integral_constant<int, 16>{});
    else if (sp == 32) go(std::integral_constant<int, 32>{});
    else go(std::integral_constant<int, 0>{});
}

template<int Rate, int Book, bool Single, class Output>
void launch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                       const fp16* x, Output* y, const Workspace& scratch, bool residual) {
    const int n128 = m.outputs >> 7;
    const int k128 = inputs >> 7;
    if (n128 >= kMaxCounterGroups) {
        fused_single_project<Rate, Book, Single, Output><<<dim3(n128, 1, 1), 128, 0, stream>>>(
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

    if constexpr (Rate == 10 && Book == 2) {
        if (sp == k128) {
            if constexpr (!Single) {
                if (sp >= 16) {
                    if (small_proj) {
                        r10_part_sk1<2, 4, 1, 4><<<dim3(grid_x, 1, sp), 256, 0, stream>>>(
                            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs);
                    } else {
                        r10_part_sk1<4, 1, 2, 6><<<dim3(grid_x, 1, sp), 128, 0, stream>>>(
                            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs);
                    }
                    launch_r10_finish(stream, n128, rows, sp, partial, m.svh.as<fp16>(), y, stride, residual);
                    return;
                }
            }
            if (small_proj) {
                launch_r10_fused_sk1<Single, 2, 4, 1>(
                    stream, grid_x, sp, x, m, partial, y, rows, inputs, stride, residual, counters);
            } else {
                launch_r10_fused_sk1<Single, 4, 1, 2>(
                    stream, grid_x, sp, x, m, partial, y, rows, inputs, stride, residual, counters);
            }
            return;
        }
        if (!small_proj && sp * 2 == k128) {
            if constexpr (Single) {
                r10_fused_dblk128<true, 4, 2, Output><<<dim3(grid_x, 1, sp), 128, 0, stream>>>(
                    x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), partial, y,
                    rows, inputs, m.outputs, stride, residual, counters);
            } else {
                r10_fused_dblk128<false, 8, 1, Output><<<dim3(grid_x, 1, sp), 256, 0, stream>>>(
                    x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), partial, y,
                    rows, inputs, m.outputs, stride, residual, counters);
            }
            return;
        }
    }

    if (small_proj) {
        fused_splitk_product<Rate, Book, Single, 2, 4, 1, Output><<<dim3(grid_x, 1, sp), 256, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), partial, y,
            rows, inputs, m.outputs, stride, residual, counters);
    } else {
        fused_splitk_product<Rate, Book, Single, 4, 1, 2, Output><<<dim3(grid_x, 1, sp), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), partial, y,
            rows, inputs, m.outputs, stride, residual, counters);
    }
}

template<bool Single, class Output>
void dispatch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                         const fp16* x, Output* y, const Workspace& scratch, bool residual) {
    if (m.rate2 == 10) {
        launch_small_rows<10, 2, Single>(stream, m, rows, inputs, stride, x, y, scratch, residual);
    } else {
        launch_small_rows<12, 2, Single>(stream, m, rows, inputs, stride, x, y, scratch, residual);
    }
}

#include "exl3_prefill.cuh"

template<class Output>
void project(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride, const fp16* x,
             Output* y, const Workspace& scratch, bool residual, const Matrix* gate = nullptr) {
    fp16* transformed = scratch.input.as<fp16>();
    float* partial = scratch.partial.as<float>();
    if (!gate && m.parts() == 1 && m.codebook == 2 && (m.rate2 == 10 || m.rate2 == 12) &&
        total > 0 && total <= 8 && inputs > 0 && m.outputs > 0 &&
        (inputs & 127) == 0 && (m.outputs & 127) == 0) {
        if (total == 1) {
            dispatch_small_rows<true>(stream, m, 1, inputs, stride, x, y, scratch, residual);
        } else {
            dispatch_small_rows<false>(stream, m, total, inputs, stride, x, y, scratch, residual);
        }
        return;
    }
    if (!gate && m.parts() == 1 && m.codebook == 2 && m.rate2 == 10 &&
        total > 32 && inputs > 0 && m.outputs > 0 &&
        (inputs & 127) == 0 && (m.outputs & 127) == 0) {
        prefill::project_prefill_10_2(stream, m, total, inputs, stride, x, y, transformed, partial, residual);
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
} // namespace exl3
