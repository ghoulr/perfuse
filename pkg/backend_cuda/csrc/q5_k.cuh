#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// Native CUDA Q5_K (GGML type 13) matrix projection.
//
// Weights stay compressed in GPU memory in standard GGUF Q5_K super-blocks
// (256 weights per 176-byte block, never expanded to a full dense matrix).
//
// Matrix layout:
//   W: [outputs, inputs] row-major, with (inputs / 256) Block structs per row.
//      In GGUF dimension order this corresponds to ne0 = inputs, ne1 = outputs.
//   X: [rows, inputs] row-major (optional row stride x_stride >= inputs).
//   Y: [rows, outputs] row-major (optional row stride y_stride >= outputs).
//
// Operation:
//   Y = X * W^T (+ bias) (+ Y if add_residual)
//   Default mode (ComputeMode::kExactF32) runs all dequantization and dot-product
//   accumulation in IEEE FP32. Opt-in ComputeMode::kTensorCore rounds activations
//   and dequantized weights to BF16 for SM 8.0+ m16n8k16 MMA with FP32
//   accumulation (falling back to kExactF32 on targets compiled below SM 8.0).
//
// Concurrency and aliasing contract:
//   - All async operations (Matrix::upload, project, dequantize_rows) follow
//     standard CUDA stream ordering. Cross-stream reads/writes to the same
//     Matrix or Workspace require caller-managed CUDA events or stream sync.
//   - X, Y, bias, and workspace buffers must not overlap (add_residual reads
//     and updates Y in place).
//   - Reallocating Matrix or Workspace invalidates prior MatrixView /
//     WorkspaceView handles and any captured CUDA Graph references to them.
namespace q5_k {

constexpr uint32_t kGgmlTypeQ5K = 13u;
constexpr int kBlockElements = 256;
constexpr int kSubBlocks = 8;
constexpr int kSubBlockElements = 32;
constexpr size_t kBlockBytes = 176;
constexpr int kSmallBatchMaxRows = 8;
constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitKChunkRows = 64;

struct alignas(4) Block {
    uint16_t d;           // binary16 super-block scale for quantized scales
    uint16_t dmin;        // binary16 super-block scale for quantized mins
    uint8_t scales[12];   // 8 x 6-bit scales and 8 x 6-bit mins
    uint8_t qh[32];       // high bit (bit 4) for 256 5-bit quants
    uint8_t qs[128];      // low 4 bits for 256 5-bit quants
};
static_assert(sizeof(Block) == kBlockBytes, "Q5_K block must be exactly 176 bytes");

inline constexpr bool valid_shape(int inputs, int outputs) noexcept {
    return inputs > 0 && outputs > 0 && (inputs % kBlockElements) == 0;
}

inline constexpr size_t row_bytes(int inputs) noexcept {
    return static_cast<size_t>(inputs / kBlockElements) * kBlockBytes;
}

inline constexpr size_t matrix_bytes(int inputs, int outputs) noexcept {
    return static_cast<size_t>(outputs) * row_bytes(inputs);
}

// Non-owning view of a GPU-resident Q5_K weight matrix.
struct MatrixView {
    const Block* blocks = nullptr;
    int inputs = 0;
    int outputs = 0;

    bool valid() const noexcept {
        return blocks != nullptr &&
               (reinterpret_cast<uintptr_t>(blocks) % alignof(Block)) == 0 &&
               valid_shape(inputs, outputs);
    }

    int blocks_per_row() const noexcept { return inputs / kBlockElements; }
    size_t bytes() const noexcept { return valid_shape(inputs, outputs) ? matrix_bytes(inputs, outputs) : 0; }
};

// Owning RAII wrapper for a GPU-resident compressed Q5_K weight matrix.
struct Matrix {
    Block* blocks = nullptr;
    int inputs = 0;
    int outputs = 0;
    size_t capacity_bytes = 0;

    Matrix() = default;
    ~Matrix() { reset(); }
    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    Matrix(Matrix&& other) noexcept
        : blocks(other.blocks),
          inputs(other.inputs),
          outputs(other.outputs),
          capacity_bytes(other.capacity_bytes) {
        other.blocks = nullptr;
        other.inputs = 0;
        other.outputs = 0;
        other.capacity_bytes = 0;
    }

    Matrix& operator=(Matrix&& other) noexcept {
        if (this != &other) {
            reset();
            blocks = other.blocks;
            inputs = other.inputs;
            outputs = other.outputs;
            capacity_bytes = other.capacity_bytes;
            other.blocks = nullptr;
            other.inputs = 0;
            other.outputs = 0;
            other.capacity_bytes = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (blocks != nullptr) {
            cudaFree(blocks);
            blocks = nullptr;
        }
        inputs = 0;
        outputs = 0;
        capacity_bytes = 0;
    }

    // Uploads raw compressed Q5_K bytes from host memory into GPU memory.
    // Reuses the existing allocation when capacity is sufficient.
    // Caller must keep `host_blocks` alive until `stream` completes the copy,
    // synchronize any prior readers before overwriting or reallocating, and
    // treat reallocation as invalidating prior views and CUDA Graphs.
    cudaError_t upload(
        cudaStream_t stream,
        const void* host_blocks,
        size_t byte_len,
        int in_features,
        int out_features) noexcept {
        if (host_blocks == nullptr || !valid_shape(in_features, out_features)) {
            return cudaErrorInvalidValue;
        }
        const size_t need = matrix_bytes(in_features, out_features);
        if (byte_len != need) {
            return cudaErrorInvalidValue;
        }
        if (need > capacity_bytes) {
            Block* next = nullptr;
            cudaError_t err = cudaMalloc(&next, need);
            if (err != cudaSuccess) {
                return err;
            }
            if (blocks != nullptr) {
                cudaFree(blocks);
            }
            blocks = next;
            capacity_bytes = need;
            inputs = 0;
            outputs = 0;
        }
        cudaError_t err = cudaMemcpyAsync(blocks, host_blocks, need, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            inputs = 0;
            outputs = 0;
            return err;
        }
        inputs = in_features;
        outputs = out_features;
        return cudaSuccess;
    }

    MatrixView view() const noexcept { return MatrixView{blocks, inputs, outputs}; }
    size_t bytes() const noexcept { return view().bytes(); }
};

// Non-owning view of an optional bounded FP32 scratch workspace used only for
// split-K partial sums on medium-row projections. Zero workspace is always valid.
// A WorkspaceView must be used exclusively by one in-flight projection at a time
// (or ordered on the same CUDA stream).
struct WorkspaceView {
    void* ptr = nullptr;
    size_t bytes = 0;
};

// Owning RAII bounded scratch workspace.
struct Workspace {
    void* ptr = nullptr;
    size_t bytes = 0;

    Workspace() = default;
    ~Workspace() { reset(); }
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr;
        other.bytes = 0;
    }

    Workspace& operator=(Workspace&& other) noexcept {
        if (this != &other) {
            reset();
            ptr = other.ptr;
            bytes = other.bytes;
            other.ptr = nullptr;
            other.bytes = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        bytes = 0;
    }

    // Ensures at least `need_bytes` of device scratch memory. Reallocation
    // invalidates prior WorkspaceView pointers and captured CUDA Graphs.
    cudaError_t ensure(size_t need_bytes) noexcept {
        if (need_bytes <= bytes) {
            return cudaSuccess;
        }
        void* next = nullptr;
        cudaError_t err = cudaMalloc(&next, need_bytes);
        if (err != cudaSuccess) {
            return err;
        }
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
        ptr = next;
        bytes = need_bytes;
        return cudaSuccess;
    }

    WorkspaceView view() const noexcept { return WorkspaceView{ptr, bytes}; }
};

enum class ComputeMode : uint8_t {
    kExactF32 = 0,   // IEEE FP32 dequantization and FMA accumulation (default)
    kTensorCore = 1, // Opt-in SM 8.0+ BF16 Tensor Core MMA with FP32 accumulators (falls back to kExactF32 < sm_80)
};

struct ProjectionOptions {
    const float* bias = nullptr;   // Optional [outputs] FP32 bias vector
    bool add_residual = false;     // Accumulate into existing Y instead of overwriting
    int x_stride = 0;              // Row stride of X in elements (0 => weight.inputs)
    int y_stride = 0;              // Row stride of Y in elements (0 => weight.outputs)
    WorkspaceView workspace{};     // Optional bounded workspace for split-K prefill
    ComputeMode compute_mode = ComputeMode::kExactF32;
};

namespace detail {

template <typename T>
struct is_supported_type
    : std::bool_constant<
          std::is_same_v<T, float> ||
          std::is_same_v<T, __half> ||
          std::is_same_v<T, __nv_bfloat16>> {};

template <typename T>
__device__ __forceinline__ float to_float(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else {
        return __bfloat162float(v);
    }
}

template <typename T>
__device__ __forceinline__ T from_float(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void load_block_header(
    const Block& blk,
    float& d,
    float& dmin,
    uint32_t& s0,
    uint32_t& s1,
    uint32_t& s2) {
    d = __half2float(__ushort_as_half(blk.d));
    dmin = __half2float(__ushort_as_half(blk.dmin));
    std::memcpy(&s0, blk.scales + 0, sizeof(uint32_t));
    std::memcpy(&s1, blk.scales + 4, sizeof(uint32_t));
    std::memcpy(&s2, blk.scales + 8, sizeof(uint32_t));
}

__device__ __forceinline__ void decode_subblock_scale_min(
    int sb,
    float d,
    float dmin,
    uint32_t s0,
    uint32_t s1,
    uint32_t s2,
    float& d_sc,
    float& dmin_mn) {
    uint32_t sc = 0;
    uint32_t mn = 0;
    if (sb < 4) {
        const int shift = sb * 8;
        sc = (s0 >> shift) & 0x3fu;
        mn = (s1 >> shift) & 0x3fu;
    } else {
        const int shift = (sb - 4) * 8;
        const uint32_t b2 = (s2 >> shift) & 0xffu;
        const uint32_t b0_hi = (s0 >> (shift + 6)) & 0x03u;
        const uint32_t b1_hi = (s1 >> (shift + 6)) & 0x03u;
        sc = (b2 & 0x0fu) | (b0_hi << 4);
        mn = (b2 >> 4) | (b1_hi << 4);
    }
    d_sc = d * static_cast<float>(sc);
    dmin_mn = dmin * static_cast<float>(mn);
}

inline constexpr int ceil_div(int a, int b) noexcept {
    return 1 + (a - 1) / b;
}

inline int choose_gemm_bm(int rows) noexcept {
    return rows <= 48 ? 32 : 64;
}

inline int desired_split_k(int rows, int nb, int outputs) noexcept {
    if (rows <= kSmallBatchMaxRows || rows > kMaxSplitKChunkRows || nb < 2) {
        return 1;
    }
    const int bm = choose_gemm_bm(rows);
    constexpr int bn = 64;
    const size_t tiles =
        static_cast<size_t>(ceil_div(rows, bm)) *
        static_cast<size_t>(ceil_div(outputs, bn));
    constexpr size_t kTargetCtas = 256;
    if (tiles >= kTargetCtas) {
        return 1;
    }
    const int needed = static_cast<int>((kTargetCtas + tiles - 1) / tiles);
    return std::min({needed, kMaxSplitK, nb});
}

// Small-batch decode kernel (1 <= rows <= BM, where BM in {1, 2, 4, 8}).
// Each warp lane owns element `lane` across all 8 sub-blocks of a Q5_K block,
// yielding coalesced 32-byte qh/qs reads and coalesced activation loads.
template <typename InT, typename OutT, int BM, int WarpsPerRow>
__global__ void q5k_gemv_kernel(
    const Block* __restrict__ blocks,
    int nb,
    int outputs,
    int rows,
    const InT* __restrict__ x,
    int x_stride,
    OutT* __restrict__ y,
    int y_stride,
    const float* __restrict__ bias,
    bool add_residual) {
    static_assert(WarpsPerRow == 1 || WarpsPerRow == 2 || WarpsPerRow == 4);
    constexpr int kWarpsPerBlock = 4;
    constexpr int kRowsPerBlock = kWarpsPerBlock / WarpsPerRow;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int local_row = warp / WarpsPerRow;
    const int k_warp = warp % WarpsPerRow;
    const int out_col = blockIdx.x * kRowsPerBlock + local_row;

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = 0.0f;
    }

    if (out_col < outputs) {
        const Block* row_blocks = blocks + static_cast<size_t>(out_col) * nb;
        for (int b = k_warp; b < nb; b += WarpsPerRow) {
            const Block& blk = row_blocks[b];
            float d = 0.0f;
            float dmin = 0.0f;
            uint32_t s0 = 0;
            uint32_t s1 = 0;
            uint32_t s2 = 0;
            load_block_header(blk, d, dmin, s0, s1, s2);

            const uint8_t qh_byte = blk.qh[lane];
            const int k_block_base = b * kBlockElements;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
                decode_subblock_scale_min(2 * c, d, dmin, s0, s1, s2, d0, m0);
                decode_subblock_scale_min(2 * c + 1, d, dmin, s0, s1, s2, d1, m1);

                const uint8_t qs_byte = blk.qs[c * 32 + lane];
                const int q0 = static_cast<int>(qs_byte & 0x0fu) |
                               (static_cast<int>((qh_byte >> (2 * c)) & 1u) << 4);
                const int q1 = static_cast<int>(qs_byte >> 4) |
                               (static_cast<int>((qh_byte >> (2 * c + 1)) & 1u) << 4);
                const float w0 = fmaf(d0, static_cast<float>(q0), -m0);
                const float w1 = fmaf(d1, static_cast<float>(q1), -m1);

                const int k0 = k_block_base + c * 64 + lane;
                const int k1 = k0 + 32;

                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < rows) {
                        const InT* xm = x + static_cast<size_t>(m) * x_stride;
                        acc[m] = fmaf(w0, to_float(xm[k0]), acc[m]);
                        acc[m] = fmaf(w1, to_float(xm[k1]), acc[m]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        acc[m] = warp_reduce_sum(acc[m]);
    }

    if constexpr (WarpsPerRow > 1) {
        __shared__ float partial[kRowsPerBlock][WarpsPerRow][BM];
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                partial[local_row][k_warp][m] = acc[m];
            }
        }
        __syncthreads();
        if (k_warp != 0 || lane != 0 || out_col >= outputs) {
            return;
        }
        #pragma unroll
        for (int w = 1; w < WarpsPerRow; ++w) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                acc[m] += partial[local_row][w][m];
            }
        }
    } else {
        if (lane != 0 || out_col >= outputs) {
            return;
        }
    }

    const float b_val = bias != nullptr ? bias[out_col] : 0.0f;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < rows) {
            float v = acc[m] + b_val;
            const size_t idx = static_cast<size_t>(m) * y_stride + out_col;
            if (add_residual) {
                v += to_float(y[idx]);
            }
            y[idx] = from_float<OutT>(v);
        }
    }
}

// Multi-row fused Q5_K GEMM kernel (dequantizes directly into shared memory
// sub-block tiles of BK=32; never materializes full dense weights in VRAM).
// Stages compressed Q5_K blocks once per super-block in shared memory to avoid
// redundant global reloads of headers, scales, and qh across the 8 sub-blocks.
// Block configuration: 128 threads (4 warps), tile BM x 64 (BM in {32, 64}).
template <typename InT, typename OutT, int BM, bool SplitK>
__global__ void q5k_gemm_kernel(
    const Block* __restrict__ blocks,
    int nb,
    int outputs,
    int rows,
    const InT* __restrict__ x,
    int x_stride,
    OutT* __restrict__ y,
    int y_stride,
    float* __restrict__ split_partial,
    const float* __restrict__ bias,
    bool add_residual) {
    static_assert(BM == 32 || BM == 64);
    constexpr int kBN = 64;
    constexpr int kBK = 32;
    constexpr int kWarps = 4;
    constexpr int kTM = BM / 8;  // 4 or 8 rows per thread
    constexpr int kTN = kBN / 16;  // 4 cols per thread

    // Pad inner stride by +1 float to avoid shared-memory bank conflicts on
    // both strided-k warp writes and contiguous-m/n inner-loop reads.
    __shared__ float sA[kBK][BM + 1];
    __shared__ float sB[kBK][kBN + 1];
    __shared__ Block sBlk[kBN];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty = tid >> 4;   // 0..7
    const int tx = tid & 15;   // 0..15

    const int block_n = blockIdx.x * kBN;
    const int block_m = blockIdx.y * BM;

    const int b_start = SplitK
        ? static_cast<int>((static_cast<int64_t>(nb) * blockIdx.z) / gridDim.z)
        : 0;
    const int b_end = SplitK
        ? static_cast<int>((static_cast<int64_t>(nb) * (blockIdx.z + 1)) / gridDim.z)
        : nb;

    float acc[kTM][kTN];
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    constexpr int kARowsPerWarp = BM / kWarps;  // 8 or 16
    constexpr int kBRowsPerWarp = kBN / kWarps; // 16

    for (int b = b_start; b < b_end; ++b) {
        // Stage compressed Q5_K blocks for this warp's N-rows once per super-block.
        #pragma unroll
        for (int r = 0; r < kBRowsPerWarp; ++r) {
            const int n_local = warp * kBRowsPerWarp + r;
            const int global_n = block_n + n_local;
            uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sBlk[n_local]);
            if (global_n < outputs) {
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(
                    blocks + static_cast<size_t>(global_n) * nb + b);
                dst_u32[lane] = src_u32[lane];
                if (lane < 12) {
                    dst_u32[32 + lane] = src_u32[32 + lane];
                }
            } else {
                dst_u32[lane] = 0u;
                if (lane < 12) {
                    dst_u32[32 + lane] = 0u;
                }
            }
        }
        __syncwarp();

        const int k_block_base = b * kBlockElements;
        for (int sb = 0; sb < kSubBlocks; ++sb) {
            const int k_sub_base = k_block_base + sb * kSubBlockElements;
            const int chunk = sb >> 1;
            const bool hi_nibble = (sb & 1) != 0;

            // Load A tile [BM, 32] -> sA[32][BM+1] (coalesced along K).
            #pragma unroll
            for (int r = 0; r < kARowsPerWarp; ++r) {
                const int m_local = warp * kARowsPerWarp + r;
                const int global_m = block_m + m_local;
                float val = 0.0f;
                if (global_m < rows) {
                    val = to_float(x[static_cast<size_t>(global_m) * x_stride + k_sub_base + lane]);
                }
                sA[lane][m_local] = val;
            }

            // Dequantize B tile [64, 32] -> sB[32][65] from staged shared blocks.
            #pragma unroll
            for (int r = 0; r < kBRowsPerWarp; ++r) {
                const int n_local = warp * kBRowsPerWarp + r;
                const Block& blk = sBlk[n_local];
                float d = 0.0f;
                float dmin = 0.0f;
                uint32_t s0 = 0;
                uint32_t s1 = 0;
                uint32_t s2 = 0;
                load_block_header(blk, d, dmin, s0, s1, s2);

                float d_sc = 0.0f;
                float dmin_mn = 0.0f;
                decode_subblock_scale_min(sb, d, dmin, s0, s1, s2, d_sc, dmin_mn);

                const uint8_t qs_byte = blk.qs[chunk * 32 + lane];
                const uint8_t qh_byte = blk.qh[lane];
                const int q_lo = hi_nibble ? static_cast<int>(qs_byte >> 4)
                                           : static_cast<int>(qs_byte & 0x0fu);
                const int q_hi = static_cast<int>((qh_byte >> sb) & 1u) << 4;
                sB[lane][n_local] = fmaf(d_sc, static_cast<float>(q_lo | q_hi), -dmin_mn);
            }

            __syncthreads();

            #pragma unroll
            for (int k = 0; k < kBK; ++k) {
                float a_reg[kTM];
                #pragma unroll
                for (int i = 0; i < kTM; ++i) {
                    a_reg[i] = sA[k][ty + i * 8];
                }
                float b_reg[kTN];
                #pragma unroll
                for (int j = 0; j < kTN; ++j) {
                    b_reg[j] = sB[k][tx + j * 16];
                }
                #pragma unroll
                for (int i = 0; i < kTM; ++i) {
                    #pragma unroll
                    for (int j = 0; j < kTN; ++j) {
                        acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                    }
                }
            }

            __syncthreads();
        }
    }

    if constexpr (SplitK) {
        const size_t z_base = static_cast<size_t>(blockIdx.z) * rows * outputs;
        #pragma unroll
        for (int i = 0; i < kTM; ++i) {
            const int global_m = block_m + ty + i * 8;
            if (global_m >= rows) {
                continue;
            }
            const size_t row_off = z_base + static_cast<size_t>(global_m) * outputs;
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                const int global_n = block_n + tx + j * 16;
                if (global_n < outputs) {
                    split_partial[row_off + global_n] = acc[i][j];
                }
            }
        }
    } else {
        float b_reg[kTN];
        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
            const int global_n = block_n + tx + j * 16;
            b_reg[j] = (bias != nullptr && global_n < outputs) ? bias[global_n] : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < kTM; ++i) {
            const int global_m = block_m + ty + i * 8;
            if (global_m >= rows) {
                continue;
            }
            const size_t row_off = static_cast<size_t>(global_m) * y_stride;
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                const int global_n = block_n + tx + j * 16;
                if (global_n < outputs) {
                    float v = acc[i][j] + b_reg[j];
                    const size_t idx = row_off + global_n;
                    if (add_residual) {
                        v += to_float(y[idx]);
                    }
                    y[idx] = from_float<OutT>(v);
                }
            }
        }
    }
}

template <typename MmaT>
__device__ __forceinline__ uint32_t pack_mma2(float a, float b) {
    if constexpr (std::is_same_v<MmaT, __nv_bfloat16>) {
        __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
        uint32_t out = 0;
        std::memcpy(&out, &v, sizeof(out));
        return out;
    } else {
        __half2 v = __floats2half2_rn(a, b);
        uint32_t out = 0;
        std::memcpy(&out, &v, sizeof(out));
        return out;
    }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

template <typename MmaT>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float* c,
    const uint32_t* a,
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (std::is_same_v<MmaT, __nv_bfloat16>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
#else
    (void)c;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ float q5_to_float(uint32_t q) {
    // Exact conversion for 5-bit unsigned integer q in [0, 31] on the FP32 ALU
    // pipe without invoking I2F: 0x4b000000 is 2^23 (8388608.0f, ULP = 1.0).
    return __uint_as_float(0x4b000000u | q) - 8388608.0f;
}

// Multi-row fused Q5_K Tensor Core GEMM kernel (SM 8.0+ m16n8k16 BF16 MMA with
// FP32 accumulators). Pre-decodes sub-block scales and caches qh in registers
// (4 blocks in parallel per warp) once per 256-element K super-block, then
// dequantizes BK=64 (2 sub-blocks, 8 weights/lane via 32-bit qs loads) into
// shared memory (kStride=72 for bank-conflict-free ldmatrix reads); never
// materializes dense weights in VRAM.
template <typename InT, typename OutT, typename MmaT, int BM, int BN, int WarpsM, int WarpsN, bool SplitK, bool Vec4X>
__global__ __launch_bounds__(WarpsM * WarpsN * 32, (WarpsM * WarpsN == 8) ? 2 : 4)
void q5k_gemm_tc_kernel(
    const Block* __restrict__ blocks,
    int nb,
    int outputs,
    int rows,
    const InT* __restrict__ x,
    int x_stride,
    OutT* __restrict__ y,
    int y_stride,
    float* __restrict__ split_partial,
    const float* __restrict__ bias,
    bool add_residual) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)blocks;
    (void)nb;
    (void)outputs;
    (void)rows;
    (void)x;
    (void)x_stride;
    (void)y;
    (void)y_stride;
    (void)split_partial;
    (void)bias;
    (void)add_residual;
    __trap();
    return;
#else
    constexpr int kWarps = WarpsM * WarpsN;
    static_assert(kWarps == 4 || kWarps == 8, "q5k_gemm_tc_kernel supports 4 or 8 warps");
    static_assert(BM % (WarpsM * 16) == 0 && BN % (WarpsN * 16) == 0);
    static_assert(BM % kWarps == 0 && BN % kWarps == 0);
    constexpr int kBK = 64;     // 2 Q5_K sub-blocks (1 qs chunk)
    constexpr int kStride = 72; // 144 bytes/row: 16B aligned, bank-conflict-free for ldmatrix reads
    constexpr int kWarpM = BM / WarpsM;
    constexpr int kWarpN = BN / WarpsN;
    constexpr int kMmaM = kWarpM / 16;
    constexpr int kMmaN = kWarpN / 8;
    constexpr int kARowsPerWarp = BM / kWarps;
    constexpr int kBlocksPerWarp = BN / kWarps;
    static_assert((kARowsPerWarp % 2) == 0, "kARowsPerWarp must be even for float4 dual-row loads");
    static_assert((kBlocksPerWarp % 4) == 0, "kBlocksPerWarp must be a multiple of 4");

    alignas(16) __shared__ MmaT sA[BM][kStride];
    alignas(16) __shared__ MmaT sB[BN][kStride];
    __shared__ float sScale[BN][kSubBlocks];
    __shared__ float sNegMin[BN][kSubBlocks];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp / WarpsN;
    const int warp_n = warp % WarpsN;

    const int block_n = static_cast<int>(blockIdx.x) * BN;
    const int block_m = static_cast<int>(blockIdx.y) * BM;

    const int b_start = SplitK
        ? static_cast<int>((static_cast<int64_t>(nb) * blockIdx.z) / gridDim.z)
        : 0;
    const int b_end = SplitK
        ? static_cast<int>((static_cast<int64_t>(nb) * (blockIdx.z + 1)) / gridDim.z)
        : nb;

    float acc[kMmaM][kMmaN][4];
    #pragma unroll
    for (int mi = 0; mi < kMmaM; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < kMmaN; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    const int hi = lane >> 4; // 0..1: dual-row float4 selector for sA
    const int p = lane & 15;  // 0..15: float4 index along BK=64
    const int r4 = lane >> 3; // 0..3: 4 weight rows processed concurrently per warp
    const int g = lane & 7;   // 0..7: sub-block index (scale decode) and uint32_t word index (qs/qh)

    for (int b = b_start; b < b_end; ++b) {
        // Pre-decode all 8 sub-block scales and cache qh4 (4 blocks concurrently per warp).
        uint32_t qh4_reg[kBlocksPerWarp / 4];
        #pragma unroll 1
        for (int r = 0; r < kBlocksPerWarp; r += 4) {
            const int n_local = warp * kBlocksPerWarp + r + r4;
            const int global_n = block_n + n_local;
            if (global_n < outputs) {
                const Block& blk = blocks[static_cast<size_t>(global_n) * nb + b];
                float d = 0.0f;
                float dmin = 0.0f;
                uint32_t s0 = 0;
                uint32_t s1 = 0;
                uint32_t s2 = 0;
                load_block_header(blk, d, dmin, s0, s1, s2);
                float d_sc = 0.0f;
                float dmin_mn = 0.0f;
                decode_subblock_scale_min(g, d, dmin, s0, s1, s2, d_sc, dmin_mn);
                sScale[n_local][g] = d_sc;
                sNegMin[n_local][g] = -dmin_mn;
                qh4_reg[r >> 2] = reinterpret_cast<const uint32_t*>(blk.qh)[g];
            } else {
                sScale[n_local][g] = 0.0f;
                sNegMin[n_local][g] = 0.0f;
                qh4_reg[r >> 2] = 0u;
            }
        }
        __syncwarp();

        const int k_block_base = b * kBlockElements;

        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int k_chunk = k_block_base + c * kBK;

            // Load A tile [BM, 64] -> sA[BM][kStride].
            if constexpr (Vec4X && std::is_same_v<InT, float>) {
                #pragma unroll 4
                for (int r = 0; r < kARowsPerWarp; r += 2) {
                    const int m_local = warp * kARowsPerWarp + r + hi;
                    const int global_m = block_m + m_local;
                    uint2 packed{0u, 0u};
                    if (global_m < rows) {
                        const float4 xv = reinterpret_cast<const float4*>(
                            x + static_cast<size_t>(global_m) * x_stride + k_chunk)[p];
                        packed.x = pack_mma2<MmaT>(xv.x, xv.y);
                        packed.y = pack_mma2<MmaT>(xv.z, xv.w);
                    }
                    reinterpret_cast<uint2*>(sA[m_local])[p] = packed;
                }
            } else {
                #pragma unroll 1
                for (int r = 0; r < kARowsPerWarp; ++r) {
                    const int m_local = warp * kARowsPerWarp + r;
                    const int global_m = block_m + m_local;
                    uint32_t packed = 0u;
                    if (global_m < rows) {
                        const InT* x_row = x + static_cast<size_t>(global_m) * x_stride + k_chunk;
                        packed = pack_mma2<MmaT>(to_float(x_row[lane * 2]), to_float(x_row[lane * 2 + 1]));
                    }
                    reinterpret_cast<uint32_t*>(sA[m_local])[lane] = packed;
                }
            }

            // Dequantize B chunk [BN, 64]: 4 rows concurrently, 8 lanes/row, 1 uint32_t qs4 -> 8 weights.
            const int sb0 = c << 1;
            const int sb1 = sb0 | 1;
            #pragma unroll
            for (int r = 0; r < kBlocksPerWarp; r += 4) {
                const int n_local = warp * kBlocksPerWarp + r + r4;
                const int global_n = block_n + n_local;
                uint2 lo_pk{0u, 0u};
                uint2 hi_pk{0u, 0u};
                if (global_n < outputs) {
                    const uint32_t qs4 = reinterpret_cast<const uint32_t*>(
                        blocks[static_cast<size_t>(global_n) * nb + b].qs)[(c << 3) + g];
                    const uint32_t qh4 = qh4_reg[r >> 2];
                    const float d0 = sScale[n_local][sb0];
                    const float m0 = sNegMin[n_local][sb0];
                    const float d1 = sScale[n_local][sb1];
                    const float m1 = sNegMin[n_local][sb1];

                    const uint32_t h0 = qh4 >> sb0;
                    const uint32_t h1 = qh4 >> sb1;

                    const uint32_t q00 = (qs4 & 0x0fu) | ((h0 & 1u) << 4);
                    const uint32_t q01 = ((qs4 >> 8) & 0x0fu) | (((h0 >> 8) & 1u) << 4);
                    const uint32_t q02 = ((qs4 >> 16) & 0x0fu) | (((h0 >> 16) & 1u) << 4);
                    const uint32_t q03 = ((qs4 >> 24) & 0x0fu) | (((h0 >> 24) & 1u) << 4);
                    lo_pk.x = pack_mma2<MmaT>(fmaf(d0, q5_to_float(q00), m0), fmaf(d0, q5_to_float(q01), m0));
                    lo_pk.y = pack_mma2<MmaT>(fmaf(d0, q5_to_float(q02), m0), fmaf(d0, q5_to_float(q03), m0));

                    const uint32_t qs_hi = qs4 >> 4;
                    const uint32_t q10 = (qs_hi & 0x0fu) | ((h1 & 1u) << 4);
                    const uint32_t q11 = ((qs_hi >> 8) & 0x0fu) | (((h1 >> 8) & 1u) << 4);
                    const uint32_t q12 = ((qs_hi >> 16) & 0x0fu) | (((h1 >> 16) & 1u) << 4);
                    const uint32_t q13 = ((qs_hi >> 24) & 0x0fu) | (((h1 >> 24) & 1u) << 4);
                    hi_pk.x = pack_mma2<MmaT>(fmaf(d1, q5_to_float(q10), m1), fmaf(d1, q5_to_float(q11), m1));
                    hi_pk.y = pack_mma2<MmaT>(fmaf(d1, q5_to_float(q12), m1), fmaf(d1, q5_to_float(q13), m1));
                }
                reinterpret_cast<uint2*>(sB[n_local])[g] = lo_pk;
                reinterpret_cast<uint2*>(sB[n_local])[8 + g] = hi_pk;
            }

            __syncthreads();

            // 4 Tensor Core K-steps (4 x 16 = 64 = kBK).
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = ks * 16;
                uint32_t a_frag[kMmaM][4];
                #pragma unroll
                for (int mi = 0; mi < kMmaM; ++mi) {
                    const int a_row = warp_m * kWarpM + mi * 16 + (lane & 15);
                    const int a_col = k_base + ((lane >> 4) * 8);
                    ldmatrix_x4(
                        a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                        &sA[a_row][a_col]);
                }

                #pragma unroll
                for (int np = 0; np < kMmaN / 2; ++np) {
                    const int b_row = warp_n * kWarpN + np * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int b_col = k_base + (((lane >> 3) & 1) * 8);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &sB[b_row][b_col]);
                    #pragma unroll
                    for (int mi = 0; mi < kMmaM; ++mi) {
                        mma_m16n8k16_f32<MmaT>(acc[mi][np * 2],     a_frag[mi], b0, b1);
                        mma_m16n8k16_f32<MmaT>(acc[mi][np * 2 + 1], a_frag[mi], b2, b3);
                    }
                }
            }

            __syncthreads();
        }
    }

    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    if constexpr (SplitK) {
        const size_t z_base = static_cast<size_t>(blockIdx.z) * rows * outputs;
        #pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int row0 = block_m + warp_m * kWarpM + mi * 16 + group_id;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int col0 = block_n + warp_n * kWarpN + ni * 8 + tid_in_group * 2;
                const int col1 = col0 + 1;
                if (row0 < rows) {
                    const size_t r0_off = z_base + static_cast<size_t>(row0) * outputs;
                    if (col0 < outputs) split_partial[r0_off + col0] = acc[mi][ni][0];
                    if (col1 < outputs) split_partial[r0_off + col1] = acc[mi][ni][1];
                }
                if (row1 < rows) {
                    const size_t r1_off = z_base + static_cast<size_t>(row1) * outputs;
                    if (col0 < outputs) split_partial[r1_off + col0] = acc[mi][ni][2];
                    if (col1 < outputs) split_partial[r1_off + col1] = acc[mi][ni][3];
                }
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < kMmaM; ++mi) {
            const int row0 = block_m + warp_m * kWarpM + mi * 16 + group_id;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int ni = 0; ni < kMmaN; ++ni) {
                const int col0 = block_n + warp_n * kWarpN + ni * 8 + tid_in_group * 2;
                const int col1 = col0 + 1;
                const float b0 = (bias != nullptr && col0 < outputs) ? bias[col0] : 0.0f;
                const float b1 = (bias != nullptr && col1 < outputs) ? bias[col1] : 0.0f;
                if (row0 < rows) {
                    const size_t r0_off = static_cast<size_t>(row0) * y_stride;
                    if (col0 < outputs) {
                        float v = acc[mi][ni][0] + b0;
                        if (add_residual) v += to_float(y[r0_off + col0]);
                        y[r0_off + col0] = from_float<OutT>(v);
                    }
                    if (col1 < outputs) {
                        float v = acc[mi][ni][1] + b1;
                        if (add_residual) v += to_float(y[r0_off + col1]);
                        y[r0_off + col1] = from_float<OutT>(v);
                    }
                }
                if (row1 < rows) {
                    const size_t r1_off = static_cast<size_t>(row1) * y_stride;
                    if (col0 < outputs) {
                        float v = acc[mi][ni][2] + b0;
                        if (add_residual) v += to_float(y[r1_off + col0]);
                        y[r1_off + col0] = from_float<OutT>(v);
                    }
                    if (col1 < outputs) {
                        float v = acc[mi][ni][3] + b1;
                        if (add_residual) v += to_float(y[r1_off + col1]);
                        y[r1_off + col1] = from_float<OutT>(v);
                    }
                }
            }
        }
    }
#endif
}

template <typename OutT>
__global__ void q5k_reduce_split_k_kernel(
    const float* __restrict__ split_partial,
    int split_k,
    int rows,
    int outputs,
    OutT* __restrict__ y,
    int y_stride,
    const float* __restrict__ bias,
    bool add_residual) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= rows || col >= outputs) {
        return;
    }
    float sum = 0.0f;
    const size_t plane = static_cast<size_t>(rows) * outputs;
    const size_t off = static_cast<size_t>(row) * outputs + col;
    for (int z = 0; z < split_k; ++z) {
        sum += split_partial[static_cast<size_t>(z) * plane + off];
    }
    if (bias != nullptr) {
        sum += bias[col];
    }
    const size_t y_idx = static_cast<size_t>(row) * y_stride + col;
    if (add_residual) {
        sum += to_float(y[y_idx]);
    }
    y[y_idx] = from_float<OutT>(sum);
}

template <typename OutT>
__global__ void q5k_dequantize_rows_kernel(
    const Block* __restrict__ blocks,
    int nb,
    int row_offset,
    int num_rows,
    OutT* __restrict__ out,
    int out_stride) {
    constexpr int kWarpsPerBlock = 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const size_t block_linear = static_cast<size_t>(blockIdx.x) * kWarpsPerBlock + warp;
    const size_t total_blocks = static_cast<size_t>(num_rows) * nb;
    if (block_linear >= total_blocks) {
        return;
    }
    const int local_row = static_cast<int>(block_linear / nb);
    const int b = static_cast<int>(block_linear % nb);
    const Block& blk = blocks[static_cast<size_t>(row_offset + local_row) * nb + b];

    float d = 0.0f;
    float dmin = 0.0f;
    uint32_t s0 = 0;
    uint32_t s1 = 0;
    uint32_t s2 = 0;
    load_block_header(blk, d, dmin, s0, s1, s2);

    const uint8_t qh_byte = blk.qh[lane];
    OutT* dst = out + static_cast<size_t>(local_row) * out_stride + b * kBlockElements;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float d0 = 0.0f, m0 = 0.0f, d1 = 0.0f, m1 = 0.0f;
        decode_subblock_scale_min(2 * c, d, dmin, s0, s1, s2, d0, m0);
        decode_subblock_scale_min(2 * c + 1, d, dmin, s0, s1, s2, d1, m1);

        const uint8_t qs_byte = blk.qs[c * 32 + lane];
        const int q0 = static_cast<int>(qs_byte & 0x0fu) |
                       (static_cast<int>((qh_byte >> (2 * c)) & 1u) << 4);
        const int q1 = static_cast<int>(qs_byte >> 4) |
                       (static_cast<int>((qh_byte >> (2 * c + 1)) & 1u) << 4);

        dst[c * 64 + lane] = from_float<OutT>(fmaf(d0, static_cast<float>(q0), -m0));
        dst[c * 64 + 32 + lane] = from_float<OutT>(fmaf(d1, static_cast<float>(q1), -m1));
    }
}

template <typename InT, typename OutT, int BM>
cudaError_t launch_gemv(
    cudaStream_t stream,
    const MatrixView& weight,
    int rows,
    const InT* x,
    int x_stride,
    OutT* y,
    int y_stride,
    const float* bias,
    bool add_residual) noexcept {
    const int nb = weight.blocks_per_row();
    const int outputs = weight.outputs;
    constexpr int kThreads = 128;

    if (nb >= 8 && outputs <= 256) {
        constexpr int kWarpsPerRow = 4;
        const dim3 grid(outputs, 1, 1);
        q5k_gemv_kernel<InT, OutT, BM, kWarpsPerRow><<<grid, kThreads, 0, stream>>>(
            weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, bias, add_residual);
    } else if (nb >= 4 && outputs <= 1280) {
        constexpr int kWarpsPerRow = 2;
        const dim3 grid(ceil_div(outputs, 2), 1, 1);
        q5k_gemv_kernel<InT, OutT, BM, kWarpsPerRow><<<grid, kThreads, 0, stream>>>(
            weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, bias, add_residual);
    } else {
        constexpr int kWarpsPerRow = 1;
        const dim3 grid(ceil_div(outputs, 4), 1, 1);
        q5k_gemv_kernel<InT, OutT, BM, kWarpsPerRow><<<grid, kThreads, 0, stream>>>(
            weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, bias, add_residual);
    }
    return cudaGetLastError();
}

template <typename InT, typename OutT, int BM>
cudaError_t launch_gemm_chunk(
    cudaStream_t stream,
    const MatrixView& weight,
    int rows,
    const InT* x,
    int x_stride,
    OutT* y,
    int y_stride,
    int split_k,
    float* split_partial,
    const float* bias,
    bool add_residual) noexcept {
    constexpr int kBN = 64;
    constexpr int kThreads = 128;
    const int nb = weight.blocks_per_row();
    const int outputs = weight.outputs;
    const dim3 grid(ceil_div(outputs, kBN), ceil_div(rows, BM), split_k);

    if (split_k > 1) {
        q5k_gemm_kernel<InT, OutT, BM, true><<<grid, kThreads, 0, stream>>>(
            weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, split_partial, bias, add_residual);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
        const dim3 red_grid(ceil_div(outputs, 256), rows, 1);
        q5k_reduce_split_k_kernel<OutT><<<red_grid, 256, 0, stream>>>(
            split_partial, split_k, rows, outputs, y, y_stride, bias, add_residual);
    } else {
        q5k_gemm_kernel<InT, OutT, BM, false><<<grid, kThreads, 0, stream>>>(
            weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, nullptr, bias, add_residual);
    }
    return cudaGetLastError();
}

template <typename InT, typename OutT, typename MmaT>
inline cudaError_t query_tc_kernel_supported(bool& supported) noexcept {
    supported = false;
    cudaFuncAttributes attr{};
    const cudaError_t err = cudaFuncGetAttributes(
        &attr,
        q5k_gemm_tc_kernel<InT, OutT, MmaT, 32, 64, 2, 4, false, false>);
    if (err != cudaSuccess) {
        return err;
    }
    // Require the compiled device code itself to target SM 8.0+ (not pre-SM 8.0
    // PTX JIT-compiled on a newer GPU, whose __CUDA_ARCH__ was < 800).
    supported = (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
    return cudaSuccess;
}

template <typename InT, typename OutT, typename MmaT, int BM, int BN, int WarpsM, int WarpsN>
cudaError_t launch_gemm_tc_chunk(
    cudaStream_t stream,
    const MatrixView& weight,
    int rows,
    const InT* x,
    int x_stride,
    OutT* y,
    int y_stride,
    int split_k,
    float* split_partial,
    const float* bias,
    bool add_residual) noexcept {
    constexpr int kThreads = WarpsM * WarpsN * 32;
    const int nb = weight.blocks_per_row();
    const int outputs = weight.outputs;
    const dim3 grid(ceil_div(outputs, BN), ceil_div(rows, BM), split_k);
    const bool vec4_x =
        std::is_same_v<InT, float> &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((x_stride & 3) == 0);

    if (split_k > 1) {
        if (vec4_x) {
            q5k_gemm_tc_kernel<InT, OutT, MmaT, BM, BN, WarpsM, WarpsN, true, true><<<grid, kThreads, 0, stream>>>(
                weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, split_partial, bias, add_residual);
        } else {
            q5k_gemm_tc_kernel<InT, OutT, MmaT, BM, BN, WarpsM, WarpsN, true, false><<<grid, kThreads, 0, stream>>>(
                weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, split_partial, bias, add_residual);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) {
            return err;
        }
        const dim3 red_grid(ceil_div(outputs, 256), rows, 1);
        q5k_reduce_split_k_kernel<OutT><<<red_grid, 256, 0, stream>>>(
            split_partial, split_k, rows, outputs, y, y_stride, bias, add_residual);
    } else {
        if (vec4_x) {
            q5k_gemm_tc_kernel<InT, OutT, MmaT, BM, BN, WarpsM, WarpsN, false, true><<<grid, kThreads, 0, stream>>>(
                weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, nullptr, bias, add_residual);
        } else {
            q5k_gemm_tc_kernel<InT, OutT, MmaT, BM, BN, WarpsM, WarpsN, false, false><<<grid, kThreads, 0, stream>>>(
                weight.blocks, nb, outputs, rows, x, x_stride, y, y_stride, nullptr, bias, add_residual);
        }
    }
    return cudaGetLastError();
}

inline void choose_tc_tile(int rows, int outputs, int& bm, int& bn) noexcept {
    (void)outputs;
    bn = 64;
    if (rows <= 192) {
        bm = 32;
    } else {
        bm = 128;
    }
}

inline int snap_split_k(int nb, int sk) noexcept {
    if (sk <= 1) {
        return 1;
    }
    const int max_b = ceil_div(nb, sk);
    return ceil_div(nb, max_b);
}

inline int desired_tc_split_k(int rows, int nb, int outputs, int bm, int bn) noexcept {
    if (nb < 2) {
        return 1;
    }
    const size_t tiles =
        static_cast<size_t>(ceil_div(rows, bm)) *
        static_cast<size_t>(ceil_div(outputs, bn));
    // Target >= 256 CTAs (2 waves on 128-SM RTX 4090), or >= 384 when K is deep (nb >= 10).
    const size_t target_ctas = (nb >= 10) ? 384u : 256u;
    if (tiles >= 120u && nb <= 6) {
        return 1;
    }
    if (tiles >= target_ctas) {
        return 1;
    }
    const int needed = static_cast<int>((target_ctas + tiles - 1) / tiles);
    return snap_split_k(nb, std::min({needed, kMaxSplitK, nb}));
}

} // namespace detail

// Returns the recommended bounded scratch workspace size in bytes for
// project(..., rows, ...). Returns 0 for small-batch decode and large prefill.
inline size_t recommended_workspace_bytes(int rows, int inputs, int outputs) noexcept {
    if (rows <= kSmallBatchMaxRows || !valid_shape(inputs, outputs)) {
        return 0;
    }
    const int nb = inputs / kBlockElements;
    const int split_k = detail::desired_split_k(rows, nb, outputs);
    if (split_k <= 1) {
        return 0;
    }
    const int chunk_rows = std::min(rows, kMaxSplitKChunkRows);
    return static_cast<size_t>(split_k) * static_cast<size_t>(chunk_rows) *
           static_cast<size_t>(outputs) * sizeof(float);
}

// Projects X[rows, inputs] by GPU-resident Q5_K weight W[outputs, inputs]^T.
// Supports float, __half, and __nv_bfloat16 inputs and outputs with FP32 accumulation.
template <typename InT, typename OutT = InT>
cudaError_t project(
    cudaStream_t stream,
    const MatrixView& weight,
    int rows,
    const InT* x,
    OutT* y,
    const ProjectionOptions& opts = {}) noexcept {
    static_assert(detail::is_supported_type<InT>::value, "Unsupported input type for q5_k::project");
    static_assert(detail::is_supported_type<OutT>::value, "Unsupported output type for q5_k::project");

    if (rows < 0 || !weight.valid()) {
        return cudaErrorInvalidValue;
    }
    if (rows == 0) {
        return cudaSuccess;
    }
    if (x == nullptr || y == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int x_stride = opts.x_stride == 0 ? weight.inputs : opts.x_stride;
    const int y_stride = opts.y_stride == 0 ? weight.outputs : opts.y_stride;
    if (x_stride < weight.inputs || y_stride < weight.outputs) {
        return cudaErrorInvalidValue;
    }
    if (opts.workspace.bytes > 0 &&
        (opts.workspace.ptr == nullptr ||
         (reinterpret_cast<uintptr_t>(opts.workspace.ptr) % alignof(float)) != 0)) {
        return cudaErrorInvalidValue;
    }
    if (opts.compute_mode != ComputeMode::kExactF32 &&
        opts.compute_mode != ComputeMode::kTensorCore) {
        return cudaErrorInvalidValue;
    }

    if (rows <= kSmallBatchMaxRows) {
        if (rows == 1) {
            return detail::launch_gemv<InT, OutT, 1>(
                stream, weight, rows, x, x_stride, y, y_stride, opts.bias, opts.add_residual);
        }
        if (rows == 2) {
            return detail::launch_gemv<InT, OutT, 2>(
                stream, weight, rows, x, x_stride, y, y_stride, opts.bias, opts.add_residual);
        }
        if (rows <= 4) {
            return detail::launch_gemv<InT, OutT, 4>(
                stream, weight, rows, x, x_stride, y, y_stride, opts.bias, opts.add_residual);
        }
        return detail::launch_gemv<InT, OutT, 8>(
            stream, weight, rows, x, x_stride, y, y_stride, opts.bias, opts.add_residual);
    }

    const int nb = weight.blocks_per_row();

    bool use_tensor_core = false;
    if (opts.compute_mode == ComputeMode::kTensorCore) {
        cudaError_t err = detail::query_tc_kernel_supported<InT, OutT, __nv_bfloat16>(use_tensor_core);
        if (err != cudaSuccess) {
            return err;
        }
    }

    if (use_tensor_core) {
        using MmaT = __nv_bfloat16;
        int bm = 64;
        int bn = 32;
        detail::choose_tc_tile(rows, weight.outputs, bm, bn);
        int split_k = detail::desired_tc_split_k(rows, nb, weight.outputs, bm, bn);
        int chunk_limit = 65535 * bm;

        if (split_k > 1) {
            const size_t one_split_bytes =
                static_cast<size_t>(rows) * static_cast<size_t>(weight.outputs) * sizeof(float);
            if (opts.workspace.ptr == nullptr || opts.workspace.bytes < one_split_bytes * 2) {
                split_k = 1;
            } else {
                const int max_fit = static_cast<int>(
                    std::min<size_t>(static_cast<size_t>(split_k), opts.workspace.bytes / one_split_bytes));
                split_k = max_fit >= 2 ? detail::snap_split_k(nb, max_fit) : 1;
            }
        }

        int row_offset = 0;
        while (row_offset < rows) {
            const int chunk_rows = std::min(rows - row_offset, chunk_limit);
            const InT* x_chunk = x + static_cast<size_t>(row_offset) * x_stride;
            OutT* y_chunk = y + static_cast<size_t>(row_offset) * y_stride;
            auto* partial = split_k > 1 ? reinterpret_cast<float*>(opts.workspace.ptr) : nullptr;

            int c_bm = bm;
            int c_bn = bn;
            detail::choose_tc_tile(chunk_rows, weight.outputs, c_bm, c_bn);

            cudaError_t err = cudaSuccess;
            if (c_bm == 32) {
                err = detail::launch_gemm_tc_chunk<InT, OutT, MmaT, 32, 64, 2, 4>(
                    stream, weight, chunk_rows, x_chunk, x_stride, y_chunk, y_stride,
                    split_k, partial, opts.bias, opts.add_residual);
            } else {
                err = detail::launch_gemm_tc_chunk<InT, OutT, MmaT, 128, 64, 4, 2>(
                    stream, weight, chunk_rows, x_chunk, x_stride, y_chunk, y_stride,
                    split_k, partial, opts.bias, opts.add_residual);
            }
            if (err != cudaSuccess) {
                return err;
            }
            row_offset += chunk_rows;
        }
        return cudaSuccess;
    }

    int split_k = detail::desired_split_k(rows, nb, weight.outputs);
    int chunk_limit = 65535 * detail::choose_gemm_bm(rows);

    if (split_k > 1) {
        const int target_chunk = std::min(rows, kMaxSplitKChunkRows);
        const size_t one_split_bytes =
            static_cast<size_t>(target_chunk) * static_cast<size_t>(weight.outputs) * sizeof(float);
        if (opts.workspace.ptr == nullptr || opts.workspace.bytes < one_split_bytes * 2) {
            split_k = 1;
        } else {
            const int max_fit = static_cast<int>(
                std::min<size_t>(static_cast<size_t>(split_k), opts.workspace.bytes / one_split_bytes));
            split_k = max_fit >= 2 ? max_fit : 1;
        }
    }

    if (split_k > 1) {
        chunk_limit = kMaxSplitKChunkRows;
    }

    int row_offset = 0;
    while (row_offset < rows) {
        const int chunk_rows = std::min(rows - row_offset, chunk_limit);
        const InT* x_chunk = x + static_cast<size_t>(row_offset) * x_stride;
        OutT* y_chunk = y + static_cast<size_t>(row_offset) * y_stride;
        auto* partial = split_k > 1 ? reinterpret_cast<float*>(opts.workspace.ptr) : nullptr;

        cudaError_t err = cudaSuccess;
        if (detail::choose_gemm_bm(chunk_rows) == 32) {
            err = detail::launch_gemm_chunk<InT, OutT, 32>(
                stream, weight, chunk_rows, x_chunk, x_stride, y_chunk, y_stride,
                split_k, partial, opts.bias, opts.add_residual);
        } else {
            err = detail::launch_gemm_chunk<InT, OutT, 64>(
                stream, weight, chunk_rows, x_chunk, x_stride, y_chunk, y_stride,
                split_k, partial, opts.bias, opts.add_residual);
        }
        if (err != cudaSuccess) {
            return err;
        }
        row_offset += chunk_rows;
    }
    return cudaSuccess;
}

template <typename InT, typename OutT = InT>
cudaError_t project(
    cudaStream_t stream,
    const Matrix& weight,
    int rows,
    const InT* x,
    OutT* y,
    const ProjectionOptions& opts = {}) noexcept {
    return project<InT, OutT>(stream, weight.view(), rows, x, y, opts);
}

// Dequantizes a contiguous slice of rows [row_offset, row_offset + num_rows)
// without expanding the entire matrix. Useful for verification and row gathers.
template <typename OutT = float>
cudaError_t dequantize_rows(
    cudaStream_t stream,
    const MatrixView& weight,
    int row_offset,
    int num_rows,
    OutT* out,
    int out_stride = 0) noexcept {
    static_assert(detail::is_supported_type<OutT>::value, "Unsupported output type for q5_k::dequantize_rows");

    if (!weight.valid() || row_offset < 0 || num_rows < 0 ||
        row_offset > weight.outputs || num_rows > weight.outputs - row_offset) {
        return cudaErrorInvalidValue;
    }
    if (num_rows == 0) {
        return cudaSuccess;
    }
    if (out == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int stride = out_stride == 0 ? weight.inputs : out_stride;
    if (stride < weight.inputs) {
        return cudaErrorInvalidValue;
    }

    const int nb = weight.blocks_per_row();
    const size_t total_blocks = static_cast<size_t>(num_rows) * nb;
    constexpr int kWarpsPerBlock = 4;
    const size_t grid_x = (total_blocks + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (grid_x > 2147483647u) {
        return cudaErrorInvalidValue;
    }

    detail::q5k_dequantize_rows_kernel<OutT><<<static_cast<unsigned int>(grid_x), 128, 0, stream>>>(
        weight.blocks, nb, row_offset, num_rows, out, stride);
    return cudaGetLastError();
}

template <typename OutT = float>
cudaError_t dequantize_rows(
    cudaStream_t stream,
    const Matrix& weight,
    int row_offset,
    int num_rows,
    OutT* out,
    int out_stride = 0) noexcept {
    return dequantize_rows<OutT>(stream, weight.view(), row_offset, num_rows, out, out_stride);
}

} // namespace q5_k
