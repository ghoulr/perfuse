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

// Fused inline-transform + intra-k128 split-K product for small row counts (1..8)
// on single-part 5/6-bit mul1 matrices. WK warps split the 8 k-tiles inside each
// 128-element Hadamard block in parallel while sharing one transformed input slice.
// Partials are stored contiguously per (row, 128-col output group) for fast reduction.
template<int Rate, int Book, bool Single, int WN, int WK, int NT>
__global__ void fused_splitk_product(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                                     const uint32_t* __restrict__ trellis, float* __restrict__ partial,
                                     int rows, int inputs, int outputs) {
    constexpr int MAX_R = Single ? 1 : 8;
    constexpr int J_PER_W = 8 / WK;
    constexpr int step = 4 * Rate;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id % WN;
    const int wk = warp_id / WN;
    const int col = (lane & 3) * 2;
    const int first_col = (blockIdx.x * WN + wn) * NT;
    const int cols = outputs >> 4;
    const int n128 = outputs >> 7;

    alignas(16) __shared__ fp16 s_x[2][MAX_R][128];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * int(blockIdx.z)) / int(gridDim.z);
    const int k_last = (num_k128 * int(blockIdx.z + 1)) / int(gridDim.z);
    const int r_idx = Single ? 0 : min(lane >> 2, rows - 1);

    float sum[NT][2][4] = {};
    #pragma unroll 1
    for (int k128 = k_first; k128 < k_last; ++k128) {
        const int slot = (k128 - k_first) & 1;
        for (int r = warp_id; r < (Single ? 1 : rows); r += WN * WK) {
            transform_to_smem(x + size_t(r) * inputs + k128 * 128,
                              suh + k128 * 128, s_x[slot][r], lane);
        }
        __syncthreads();
        const fp16* sx = s_x[slot][r_idx];
        #pragma unroll 2
        for (int jj = 0; jj < J_PER_W; ++jj) {
            const int j = wk * J_PER_W + jj;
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

    const int r_out = lane >> 2;
    if constexpr (WK == 1) {
        if (Single ? (lane < 4) : (r_out < rows)) {
            const int t = Single ? 0 : r_out;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int out_c = (first_col + n) * 16 + col;
                const int g128 = out_c >> 7;
                const int local = out_c & 127;
                const size_t offset = ((size_t(t) * n128 + g128) * gridDim.z + blockIdx.z) * 128 + local;
                *reinterpret_cast<float2*>(partial + offset) = make_float2(sum[n][0][0], sum[n][0][1]);
                *reinterpret_cast<float2*>(partial + offset + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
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
    }
}

template<class Output, int FW>
__global__ void finish_contig(const float* __restrict__ partial, const fp16* __restrict__ scale,
                              Output* __restrict__ dst, int stride, int splits, bool residual) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g128 = blockIdx.x;
    const int row = blockIdx.y;
    const int out_col = g128 * 128 + lane * 4;
    const size_t base = (size_t(row) * gridDim.x + g128) * splits * 128 + lane * 4;

    float v[4] = {};
    for (int s = warp_id; s < splits; s += FW) {
        auto p = *reinterpret_cast<const float4*>(partial + base + size_t(s) * 128);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    if constexpr (FW > 1) {
        alignas(16) __shared__ float sm[FW][128];
        *reinterpret_cast<float4*>(sm[warp_id] + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
        __syncthreads();
        if (warp_id != 0) return;
        #pragma unroll
        for (int w = 1; w < FW; ++w) {
            auto p = *reinterpret_cast<const float4*>(sm[w] + lane * 4);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
    }
    had128(v, lane);
    auto sc = *reinterpret_cast<const Pack<fp16>*>(scale + out_col);
    auto* out = reinterpret_cast<Pack<Output>*>(dst + size_t(row) * stride + out_col);
    Pack<Output> result;
    if (residual) result = *out;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float val = v[i] * float(sc.v[i]);
        result.v[i] = Output(residual ? float(result.v[i]) + val : val);
    }
    *out = result;
}

template<int Rate, int Book, bool Single, class Output>
void launch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                       const fp16* x, Output* y, float* partial, bool residual) {
    const int n128 = m.outputs >> 7;
    const int k128 = inputs >> 7;
    if (n128 >= 128) {
        fused_single_project<Rate, Book, Single, Output><<<dim3(n128, 1, 1), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), m.svh.as<fp16>(), y,
            rows, inputs, m.outputs, stride, residual);
        return;
    }

    const int max_scratch_splits = int(extra_partials / (size_t(rows) * m.outputs)) + 1;
    const bool small_proj = size_t(inputs) * m.outputs <= 2048ULL * 2048ULL;
    const int grid_x = small_proj ? (m.outputs >> 5) : n128;
    const int target_blocks = small_proj ? 256 : 512;
    int sp = std::max(1, (target_blocks + grid_x - 1) / grid_x);
    if (small_proj && grid_x < 32) sp = std::max(sp, k128);
    sp = std::min({sp, k128, max_scratch_splits, 32});

    if (small_proj) {
        fused_splitk_product<Rate, Book, Single, 2, 4, 1><<<dim3(grid_x, 1, sp), 256, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs);
    } else {
        fused_splitk_product<Rate, Book, Single, 4, 1, 2><<<dim3(grid_x, 1, sp), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), m.trellis.as<uint32_t>(), partial, rows, inputs, m.outputs);
    }

    if (sp >= 4) {
        finish_contig<Output, 4><<<dim3(n128, rows), 128, 0, stream>>>(
            partial, m.svh.as<fp16>(), y, stride, sp, residual);
    } else {
        finish_contig<Output, 1><<<dim3(n128, rows), 32, 0, stream>>>(
            partial, m.svh.as<fp16>(), y, stride, sp, residual);
    }
}

template<bool Single, class Output>
void dispatch_small_rows(cudaStream_t stream, const Matrix& m, int rows, int inputs, int stride,
                         const fp16* x, Output* y, float* partial, bool residual) {
    if (m.rate2 == 10) {
        launch_small_rows<10, 2, Single>(stream, m, rows, inputs, stride, x, y, partial, residual);
    } else {
        launch_small_rows<12, 2, Single>(stream, m, rows, inputs, stride, x, y, partial, residual);
    }
}

template<class Output>
void project(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride, const fp16* x,
             Output* y, fp16* transformed, float* partial, bool residual, const Matrix* gate = nullptr) {
    if (!gate && m.parts() == 1 && m.codebook == 2 && (m.rate2 == 10 || m.rate2 == 12) &&
        total > 0 && total <= 8 && inputs > 0 && m.outputs > 0 &&
        (inputs & 127) == 0 && (m.outputs & 127) == 0) {
        if (total == 1) {
            dispatch_small_rows<true>(stream, m, 1, inputs, stride, x, y, partial, residual);
        } else {
            dispatch_small_rows<false>(stream, m, total, inputs, stride, x, y, partial, residual);
        }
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
