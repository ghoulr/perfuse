#include "perfuse_cuda_ops.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) { g_last_error = msg; }
void clear_error() { g_last_error.clear(); }

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublasLt status " + std::to_string(static_cast<int>(st)));
    }
}

struct DeviceBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    DeviceBuf() = default;
    ~DeviceBuf() { reset(); }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    DeviceBuf(DeviceBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DeviceBuf& operator=(DeviceBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            bytes = o.bytes;
            o.ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void reset() {
        if (ptr != nullptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    // Returns true if underlying pointer was reallocated (invalidating captured CUDA graphs).
    bool ensure(size_t need_bytes) {
        if (need_bytes <= bytes) return false;
        reset();
        if (need_bytes > 0) {
            check_cuda(cudaMalloc(&ptr, need_bytes), "cudaMalloc");
            bytes = need_bytes;
        }
        return true;
    }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

struct PinnedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void reset() {
        if (ptr != nullptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    void ensure(size_t need_bytes) {
        if (need_bytes <= bytes) return;
        reset();
        if (need_bytes > 0) {
            check_cuda(cudaMallocHost(&ptr, need_bytes), "cudaMallocHost");
            bytes = need_bytes;
        }
    }

    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

struct GemmKey {
    int m;
    int n;
    int k;
    int accum;
    int fp8;

    bool operator==(const GemmKey& o) const {
        return m == o.m && n == o.n && k == o.k && accum == o.accum && fp8 == o.fp8;
    }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const {
        size_t h = static_cast<size_t>(k.m);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.n);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.k);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.accum);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.fp8);
        return h;
    }
};

struct GemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};

    GemmPlan() = default;
    ~GemmPlan() { destroy(); }
    GemmPlan(const GemmPlan&) = delete;
    GemmPlan& operator=(const GemmPlan&) = delete;
    GemmPlan(GemmPlan&& o) noexcept
        : op_desc(o.op_desc), a_desc(o.a_desc), b_desc(o.b_desc), c_desc(o.c_desc), algo(o.algo) {
        o.op_desc = nullptr;
        o.a_desc = nullptr;
        o.b_desc = nullptr;
        o.c_desc = nullptr;
    }
    GemmPlan& operator=(GemmPlan&& o) noexcept {
        if (this != &o) {
            destroy();
            op_desc = o.op_desc;
            a_desc = o.a_desc;
            b_desc = o.b_desc;
            c_desc = o.c_desc;
            algo = o.algo;
            o.op_desc = nullptr;
            o.a_desc = nullptr;
            o.b_desc = nullptr;
            o.c_desc = nullptr;
        }
        return *this;
    }

    void destroy() {
        if (c_desc) { cublasLtMatrixLayoutDestroy(c_desc); c_desc = nullptr; }
        if (b_desc) { cublasLtMatrixLayoutDestroy(b_desc); b_desc = nullptr; }
        if (a_desc) { cublasLtMatrixLayoutDestroy(a_desc); a_desc = nullptr; }
        if (op_desc) { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
    }
};

// ============================================================================
// High-Bandwidth Vectorized + SM 8.9 Tensor Core Custom CUDA Kernels
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float half_warp_reduce_sum(float v, unsigned mask) {
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(mask, v, offset);
    }
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

struct alignas(16) Bf16x8 {
    __nv_bfloat162 v[4];
};

__global__ void embedding_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const uint32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    int hidden_size,
    uint32_t* __restrict__ amax_slots = nullptr,
    int num_amax_slots = 0
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;
    if (t == 0 && amax_slots != nullptr) {
        for (int s = threadIdx.x; s < num_amax_slots; s += blockDim.x) {
            amax_slots[s] = 0u;
        }
    }
    uint32_t tid = token_ids[t];
    const __nv_bfloat16* src = embed_table + static_cast<size_t>(tid) * hidden_size;
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * hidden_size;

    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

// Zero-barrier 1-warp register-resident RMSNorm for H == 1024 (Qwen3-0.6B).
__global__ void rmsnorm_h1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int lane = threadIdx.x; // 0..31

    const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * 1024);
    const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);
    Bf16x8* ov = reinterpret_cast<Bf16x8*>(out + static_cast<size_t>(row) * 1024);

    Bf16x8 xp[4];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int vi = lane + v * 32;
        xp[v] = xv[vi];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[v].v[k]);
            sum_sq += f.x * f.x + f.y * f.y;
        }
    }
    sum_sq = warp_reduce_sum(sum_sq);
    float scale = rsqrtf(sum_sq * (1.0f / 1024.0f) + eps);

    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        int vi = lane + v * 32;
        Bf16x8 wp = wv[vi];
        Bf16x8 op;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp[v].v[k]);
            __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
            op.v[k] = __hmul2(n2, wp.v[k]);
        }
        ov[vi] = op;
    }
}

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int hidden_size,
    float eps
) {
    int row = blockIdx.x;
    if (row >= rows) return;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(row) * hidden_size;

    float sum_sq = 0.0f;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 pack = xv[i];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(pack.v[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            float v = __bfloat162float(x_row[d]);
            sum_sq += v * v;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);
        Bf16x8* ov = reinterpret_cast<Bf16x8*>(out_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 xp = xv[i];
            Bf16x8 wp = wv[i];
            Bf16x8 op;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp.v[k]);
                __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
                op.v[k] = __hmul2(n2, wp.v[k]);
            }
            ov[i] = op;
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[d]) * scale);
            out_row[d] = __hmul(normed, weight[d]);
        }
    }
}

// Coalesced float4 Fused Split-K Reduction + Residual Add + RMSNorm!
// Reduces `partial[GRID_SK, B, H]` (FP32 from Grid-Split-K o_proj / down_proj),
// adds to `hidden[B, H]` (BF16 in/out), and writes RMSNormed output to `normed[B, H]`.
// Grid: B blocks, Block: 128 threads (4 warps). Requires H % 8 == 0.
template <int GRID_SK>
__global__ void fused_splitk_add_rmsnorm_kernel(
    const float* __restrict__ partial,   // [GRID_SK, B, H]
    __nv_bfloat16* __restrict__ hidden,  // [B, H] (in/out)
    const __nv_bfloat16* __restrict__ w, // [H]
    __nv_bfloat16* __restrict__ normed,  // [B, H] (out)
    int B, int H, float eps
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    int vecs = H >> 3; // number of 8-element groups (each is 2 x float4 = 1 x Bf16x8)

    Bf16x8* h_vec = reinterpret_cast<Bf16x8*>(hidden + static_cast<size_t>(row) * H);
    const Bf16x8* w_vec = reinterpret_cast<const Bf16x8*>(w);
    Bf16x8* n_vec = reinterpret_cast<Bf16x8*>(normed + static_cast<size_t>(row) * H);

    float sum_sq = 0.0f;
    for (int vi = tid; vi < vecs; vi += blockDim.x) {
        Bf16x8 hp = h_vec[vi];
        float2 f0 = __bfloat1622float2(hp.v[0]);
        float2 f1 = __bfloat1622float2(hp.v[1]);
        float2 f2 = __bfloat1622float2(hp.v[2]);
        float2 f3 = __bfloat1622float2(hp.v[3]);
        float s0 = f0.x, s1 = f0.y, s2 = f1.x, s3 = f1.y;
        float s4 = f2.x, s5 = f2.y, s6 = f3.x, s7 = f3.y;

        #pragma unroll
        for (int g = 0; g < GRID_SK; ++g) {
            const float4* p4 = reinterpret_cast<const float4*>(
                partial + ((static_cast<size_t>(g) * B + row) * H)
            );
            float4 a = p4[vi * 2];
            float4 b = p4[vi * 2 + 1];
            s0 += a.x; s1 += a.y; s2 += a.z; s3 += a.w;
            s4 += b.x; s5 += b.y; s6 += b.z; s7 += b.w;
        }

        Bf16x8 out_h;
        out_h.v[0] = __floats2bfloat162_rn(s0, s1);
        out_h.v[1] = __floats2bfloat162_rn(s2, s3);
        out_h.v[2] = __floats2bfloat162_rn(s4, s5);
        out_h.v[3] = __floats2bfloat162_rn(s6, s7);
        h_vec[vi] = out_h;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 rf = __bfloat1622float2(out_h.v[k]);
            sum_sq += rf.x * rf.x + rf.y * rf.y;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[4];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    float total = (tid < 4) ? warp_sums[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(H) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    for (int vi = tid; vi < vecs; vi += blockDim.x) {
        Bf16x8 xp = h_vec[vi];
        Bf16x8 wp = w_vec[vi];
        Bf16x8 op;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(xp.v[k]);
            __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
            op.v[k] = __hmul2(n2, wp.v[k]);
        }
        n_vec[vi] = op;
    }
}

__global__ void gather_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const uint32_t* __restrict__ sample_indices,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_samples,
    int hidden_size,
    float eps
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    int row = static_cast<int>(sample_indices[s]);

    const __nv_bfloat16* x_row = hidden + static_cast<size_t>(row) * hidden_size;
    __nv_bfloat16* out_row = out + static_cast<size_t>(s) * hidden_size;

    float sum_sq = 0.0f;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 pack = xv[i];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(pack.v[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            float v = __bfloat162float(x_row[d]);
            sum_sq += v * v;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) warp_sums[wid] = sum_sq;
    __syncthreads();

    int num_warps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    __shared__ float inv_rms;
    if (threadIdx.x == 0) {
        inv_rms = rsqrtf(total / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    float scale = inv_rms;
    if ((hidden_size & 7) == 0) {
        int vecs = hidden_size >> 3;
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x_row);
        const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);
        Bf16x8* ov = reinterpret_cast<Bf16x8*>(out_row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 xp = xv[i];
            Bf16x8 wp = wv[i];
            Bf16x8 op;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp.v[k]);
                __nv_bfloat162 n2 = __floats2bfloat162_rn(f.x * scale, f.y * scale);
                op.v[k] = __hmul2(n2, wp.v[k]);
            }
            ov[i] = op;
        }
    } else {
        for (int d = threadIdx.x; d < hidden_size; d += blockDim.x) {
            __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[d]) * scale);
            out_row[d] = __hmul(normed, weight[d]);
        }
    }
}

// High-bandwidth vectorized uint4 BF16 small-M GEMV (M in 1..4, K % 8 == 0).
template <int M_VAL, bool ACCUM>
__global__ void gemv_bf16_vec8_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int k_vecs = K >> 3;
    const Bf16x8* w_row = reinterpret_cast<const Bf16x8*>(W + static_cast<size_t>(n) * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_vecs; i += 32) {
        Bf16x8 w8 = w_row[i];
        float2 wf0 = __bfloat1622float2(w8.v[0]);
        float2 wf1 = __bfloat1622float2(w8.v[1]);
        float2 wf2 = __bfloat1622float2(w8.v[2]);
        float2 wf3 = __bfloat1622float2(w8.v[3]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 x8 = x_row[i];
            float2 xf0 = __bfloat1622float2(x8.v[0]);
            float2 xf1 = __bfloat1622float2(x8.v[1]);
            float2 xf2 = __bfloat1622float2(x8.v[2]);
            float2 xf3 = __bfloat1622float2(x8.v[3]);
            acc[m] += xf0.x * wf0.x + xf0.y * wf0.y
                    + xf1.x * wf1.x + xf1.y * wf1.y
                    + xf2.x * wf2.x + xf2.y * wf2.y
                    + xf3.x * wf3.x + xf3.y * wf3.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if (ACCUM) {
                sum += __bfloat162float(Y[out_idx]);
            }
            Y[out_idx] = __float2bfloat16(sum);
        }
    }
}

// Fused Gate+Up GEMV + SiLU*Up for M in 1..4 (eliminates separate silu kernel & gate_up HBM writes).
template <int M_VAL>
__global__ void fused_gate_up_silu_gemv_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate_up, // [2*I, K]
    __nv_bfloat16* __restrict__ Y,               // [M, I]
    int I,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= I) return;

    int k_vecs = K >> 3;
    const Bf16x8* wg_row = reinterpret_cast<const Bf16x8*>(W_gate_up + static_cast<size_t>(n) * K);
    const Bf16x8* wu_row = reinterpret_cast<const Bf16x8*>(W_gate_up + static_cast<size_t>(I + n) * K);

    float g_acc[M_VAL];
    float u_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int i = lane; i < k_vecs; i += 32) {
        Bf16x8 wg8 = wg_row[i];
        Bf16x8 wu8 = wu_row[i];
        float2 gf0 = __bfloat1622float2(wg8.v[0]), gf1 = __bfloat1622float2(wg8.v[1]);
        float2 gf2 = __bfloat1622float2(wg8.v[2]), gf3 = __bfloat1622float2(wg8.v[3]);
        float2 uf0 = __bfloat1622float2(wu8.v[0]), uf1 = __bfloat1622float2(wu8.v[1]);
        float2 uf2 = __bfloat1622float2(wu8.v[2]), uf3 = __bfloat1622float2(wu8.v[3]);

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 x8 = x_row[i];
            float2 xf0 = __bfloat1622float2(x8.v[0]), xf1 = __bfloat1622float2(x8.v[1]);
            float2 xf2 = __bfloat1622float2(x8.v[2]), xf3 = __bfloat1622float2(x8.v[3]);
            g_acc[m] += xf0.x * gf0.x + xf0.y * gf0.y + xf1.x * gf1.x + xf1.y * gf1.y
                      + xf2.x * gf2.x + xf2.y * gf2.y + xf3.x * gf3.x + xf3.y * gf3.y;
            u_acc[m] += xf0.x * uf0.x + xf0.y * uf0.y + xf1.x * uf1.x + xf1.y * uf1.y
                      + xf2.x * uf2.x + xf2.y * uf2.y + xf3.x * uf3.x + xf3.y * uf3.y;
        }
    }

    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float g = warp_reduce_sum(g_acc[m]);
        float u = warp_reduce_sum(u_acc[m]);
        if (lane == 0) {
            float gf = __bfloat162float(__float2bfloat16(g));
            float uf = __bfloat162float(__float2bfloat16(u));
            float silu_g = gf / (1.0f + expf(-gf));
            Y[static_cast<size_t>(m) * I + n] = __float2bfloat16(silu_g * uf);
        }
    }
}

// High-bandwidth SM 8.9 Tensor Core Grid-Split-K BF16 GEMM for M in 5..32.
// Computes Y[M, N] = X[M, K] @ W[N, K]^T (writes BF16 if !WRITE_PARTIAL, else FP32 partial [GRID_SK, M, N]).
// Requires N % 8 == 0, K % 32 == 0, M <= M_TILES * 16.
template <int M_TILES, int WARPS, int GRID_SK, bool WRITE_PARTIAL>
__global__ void mma_small_m_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ OUT,
    int M, int N, int K
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int n_base = blockIdx.x * 8;
    const int gsk = blockIdx.y;
    if (n_base >= N) return;

    float d0[M_TILES], d1[M_TILES], d2[M_TILES], d3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d0[mt] = d1[mt] = d2[mt] = d3[mt] = 0.0f;
    }

    const int k_chunks = K >> 5;
    const int total_workers = GRID_SK * WARPS;
    const int worker_id = gsk * WARPS + warp_id;
    const int chunks_per_worker = (k_chunks + total_workers - 1) / total_workers;
    const int c_start = worker_id * chunks_per_worker;
    const int c_end = min(c_start + chunks_per_worker, k_chunks);

    __shared__ uint32_t sw[WARPS][8][16];
    const int n_row = n_base + group;

    for (int c = c_start; c < c_end; ++c) {
        int k = c << 5;
        uint4 wv = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(n_row) * K + k + tg * 8);
        sw[warp_id][group][tg * 4 + 0] = wv.x;
        sw[warp_id][group][tg * 4 + 1] = wv.y;
        sw[warp_id][group][tg * 4 + 2] = wv.z;
        sw[warp_id][group][tg * 4 + 3] = wv.w;
        __syncwarp();

        uint32_t b0 = sw[warp_id][group][tg],     b1 = sw[warp_id][group][tg + 4];
        uint32_t b2 = sw[warp_id][group][tg + 8], b3 = sw[warp_id][group][tg + 12];

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int row0 = mt * 16 + group;
            int row1 = row0 + 8;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (row0 < M) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row0) * K + k);
                a0 = xp0[tg]; a2 = xp0[tg + 4];
            }
            if (row1 < M) {
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row1) * K + k);
                a1 = xp1[tg]; a3 = xp1[tg + 4];
            }
            mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1);

            a0 = a1 = a2 = a3 = 0;
            if (row0 < M) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row0) * K + k + 16);
                a0 = xp0[tg]; a2 = xp0[tg + 4];
            }
            if (row1 < M) {
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row1) * K + k + 16);
                a1 = xp1[tg]; a3 = xp1[tg + 4];
            }
            mma_m16n8k16_bf16(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b2, b3);
        }
    }

    __shared__ float smem[WARPS][M_TILES * 16][8];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        smem[warp_id][r0][tg * 2]     = d0[mt];
        smem[warp_id][r0][tg * 2 + 1] = d1[mt];
        smem[warp_id][r1][tg * 2]     = d2[mt];
        smem[warp_id][r1][tg * 2 + 1] = d3[mt];
    }
    __syncthreads();

    const int total_out = M * 8;
    for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        int m = idx >> 3;
        int col = idx & 7;
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) sum += smem[w][m][col];
        if constexpr (WRITE_PARTIAL) {
            float* pout = reinterpret_cast<float*>(OUT) + (static_cast<size_t>(gsk) * M + m) * N + (n_base + col);
            *pout = sum;
        } else {
            __nv_bfloat16* bout = reinterpret_cast<__nv_bfloat16*>(OUT) + static_cast<size_t>(m) * N + (n_base + col);
            *bout = __float2bfloat16(sum);
        }
    }
}

// Fused Gate+Up Tensor Core MMA + SiLU*Up for M in 5..32 (I % 8 == 0, H % 32 == 0).
template <int M_TILES, int WARPS>
__global__ void fused_gate_up_silu_mma_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_gate_up,
    __nv_bfloat16* __restrict__ Y,
    int M, int I, int H
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tg = lane & 3;
    const int n_base = blockIdx.x * 8;
    if (n_base >= I) return;

    const __nv_bfloat16* W_gate = W_gate_up;
    const __nv_bfloat16* W_up   = W_gate_up + static_cast<size_t>(I) * H;

    float g0[M_TILES], g1[M_TILES], g2[M_TILES], g3[M_TILES];
    float u0[M_TILES], u1[M_TILES], u2[M_TILES], u3[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        g0[mt] = g1[mt] = g2[mt] = g3[mt] = 0.0f;
        u0[mt] = u1[mt] = u2[mt] = u3[mt] = 0.0f;
    }

    const int k_chunks = H >> 5;
    const int chunks_per_warp = (k_chunks + WARPS - 1) / WARPS;
    const int c_start = warp_id * chunks_per_warp;
    const int c_end = min(c_start + chunks_per_warp, k_chunks);

    __shared__ uint32_t sw_g[WARPS][8][16];
    __shared__ uint32_t sw_u[WARPS][8][16];
    const int n_row = n_base + group;

    for (int c = c_start; c < c_end; ++c) {
        int k = c << 5;
        uint4 wgv = *reinterpret_cast<const uint4*>(W_gate + static_cast<size_t>(n_row) * H + k + tg * 8);
        uint4 wuv = *reinterpret_cast<const uint4*>(W_up   + static_cast<size_t>(n_row) * H + k + tg * 8);
        sw_g[warp_id][group][tg * 4 + 0] = wgv.x;
        sw_g[warp_id][group][tg * 4 + 1] = wgv.y;
        sw_g[warp_id][group][tg * 4 + 2] = wgv.z;
        sw_g[warp_id][group][tg * 4 + 3] = wgv.w;
        sw_u[warp_id][group][tg * 4 + 0] = wuv.x;
        sw_u[warp_id][group][tg * 4 + 1] = wuv.y;
        sw_u[warp_id][group][tg * 4 + 2] = wuv.z;
        sw_u[warp_id][group][tg * 4 + 3] = wuv.w;
        __syncwarp();

        uint32_t bg0 = sw_g[warp_id][group][tg],     bg1 = sw_g[warp_id][group][tg + 4];
        uint32_t bu0 = sw_u[warp_id][group][tg],     bu1 = sw_u[warp_id][group][tg + 4];
        uint32_t bg2 = sw_g[warp_id][group][tg + 8], bg3 = sw_g[warp_id][group][tg + 12];
        uint32_t bu2 = sw_u[warp_id][group][tg + 8], bu3 = sw_u[warp_id][group][tg + 12];

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int row0 = mt * 16 + group;
            int row1 = row0 + 8;
            uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            if (row0 < M) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row0) * H + k);
                a0 = xp0[tg]; a2 = xp0[tg + 4];
            }
            if (row1 < M) {
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row1) * H + k);
                a1 = xp1[tg]; a3 = xp1[tg + 4];
            }
            mma_m16n8k16_bf16(g0[mt], g1[mt], g2[mt], g3[mt], a0, a1, a2, a3, bg0, bg1);
            mma_m16n8k16_bf16(u0[mt], u1[mt], u2[mt], u3[mt], a0, a1, a2, a3, bu0, bu1);

            a0 = a1 = a2 = a3 = 0;
            if (row0 < M) {
                const uint32_t* xp0 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row0) * H + k + 16);
                a0 = xp0[tg]; a2 = xp0[tg + 4];
            }
            if (row1 < M) {
                const uint32_t* xp1 = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(row1) * H + k + 16);
                a1 = xp1[tg]; a3 = xp1[tg + 4];
            }
            mma_m16n8k16_bf16(g0[mt], g1[mt], g2[mt], g3[mt], a0, a1, a2, a3, bg2, bg3);
            mma_m16n8k16_bf16(u0[mt], u1[mt], u2[mt], u3[mt], a0, a1, a2, a3, bu2, bu3);
        }
    }

    __shared__ float sm_g[WARPS][M_TILES * 16][8];
    __shared__ float sm_u[WARPS][M_TILES * 16][8];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int r0 = mt * 16 + group;
        int r1 = r0 + 8;
        sm_g[warp_id][r0][tg * 2]     = g0[mt];
        sm_g[warp_id][r0][tg * 2 + 1] = g1[mt];
        sm_g[warp_id][r1][tg * 2]     = g2[mt];
        sm_g[warp_id][r1][tg * 2 + 1] = g3[mt];
        sm_u[warp_id][r0][tg * 2]     = u0[mt];
        sm_u[warp_id][r0][tg * 2 + 1] = u1[mt];
        sm_u[warp_id][r1][tg * 2]     = u2[mt];
        sm_u[warp_id][r1][tg * 2 + 1] = u3[mt];
    }
    __syncthreads();

    const int total_out = M * 8;
    for (int idx = threadIdx.x; idx < total_out; idx += blockDim.x) {
        int m = idx >> 3;
        int col = idx & 7;
        float gs = 0.0f, us = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) {
            gs += sm_g[w][m][col];
            us += sm_u[w][m][col];
        }
        float gf = __bfloat162float(__float2bfloat16(gs));
        float uf = __bfloat162float(__float2bfloat16(us));
        float silu_g = gf / (1.0f + expf(-gf));
        Y[static_cast<size_t>(m) * I + (n_base + col)] = __float2bfloat16(silu_g * uf);
    }
}

// Fused Decode QK-Norm + RoPE + Paged KV Scatter + GQA-Grouped PagedAttention (head_dim == 128).
// Eliminates separate rope_cache kernel launch, halves KV cache reads by sharing K/V across GQA heads,
// uses compile-time bitshift for block_size==16, branch-free past-KV loop, and low-register on-the-fly unpack.
// Grid: (B, num_kv_heads), Block: NUM_HW * 16 threads (16 lanes/half-warp x 8 dims/lane = 128).
template <int NUM_HW, int GQA_RATIO, int BLK_SHIFT>
__global__ void fused_rope_gqa_decode_d128_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_cache,
    const __nv_bfloat16* __restrict__ sin_cache,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int max_blocks_per_seq,
    float eps,
    uint32_t* __restrict__ amax_out = nullptr
) {
    const int s = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int tid = threadIdx.x;
    const int sw = tid >> 4;       // 0 .. NUM_HW-1
    const int slane = tid & 15;    // 0 .. 15
    const unsigned half_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;

    const int q_dim = num_heads * 128;
    const int kv_dim = num_kv_heads * 128;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const uint32_t pos = positions[s];
    const int ctx_len = static_cast<int>(context_lens[s]);

    const __nv_bfloat16* qkv_row = qkv_buf + static_cast<size_t>(s) * qkv_stride;
    const __nv_bfloat16* cos_row = cos_cache + static_cast<size_t>(pos) * 64;
    const __nv_bfloat16* sin_row = sin_cache + static_cast<size_t>(pos) * 64;

    __shared__ float s_q[GQA_RATIO][128];
    __shared__ alignas(16) __nv_bfloat16 s_k_cur[128];
    __shared__ alignas(16) __nv_bfloat16 s_v_cur[128];
    constexpr float attn_scale = 0.08838834764831845f; // 1 / sqrt(128)

    // Phase 1: Parallel QK-Norm + RoPE + KV Cache scatter across the first (GQA_RATIO + 2) half-warps.
    if (sw < GQA_RATIO) {
        int qh = kv_h * GQA_RATIO + sw;
        const __nv_bfloat16* q_src = qkv_row + qh * 128;
        float a_vals[4], b_vals[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            a_vals[k] = __bfloat162float(q_src[j]);
            b_vals[k] = __bfloat162float(q_src[j + 64]);
            sum_sq += a_vals[k] * a_vals[k] + b_vals[k] * b_vals[k];
        }
        sum_sq = half_warp_reduce_sum(sum_sq, half_mask);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(a_vals[k] * inv_rms), q_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(b_vals[k] * inv_rms), q_norm_w[j + 64]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            float qr0 = __bfloat162float(__float2bfloat16(af * cf - bf * sf));
            float qr1 = __bfloat162float(__float2bfloat16(bf * cf + af * sf));
            s_q[sw][j]      = qr0 * attn_scale;
            s_q[sw][j + 64] = qr1 * attn_scale;
        }
    } else if (sw == GQA_RATIO) {
        const __nv_bfloat16* k_src = qkv_row + q_dim + kv_h * 128;
        int slot = slot_mapping[s];
        int phys_blk = (BLK_SHIFT > 0) ? (slot >> BLK_SHIFT) : (slot / block_size);
        int blk_off  = (BLK_SHIFT > 0) ? (slot & ((1 << BLK_SHIFT) - 1)) : (slot % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        __nv_bfloat16* k_dst = k_cache + kv_base;

        float a_vals[4], b_vals[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            a_vals[k] = __bfloat162float(k_src[j]);
            b_vals[k] = __bfloat162float(k_src[j + 64]);
            sum_sq += a_vals[k] * a_vals[k] + b_vals[k] * b_vals[k];
        }
        sum_sq = half_warp_reduce_sum(sum_sq, half_mask);
        float inv_rms = rsqrtf(sum_sq * (1.0f / 128.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int j = slane + k * 16;
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(a_vals[k] * inv_rms), k_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(b_vals[k] * inv_rms), k_norm_w[j + 64]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            __nv_bfloat16 kr0 = __float2bfloat16(af * cf - bf * sf);
            __nv_bfloat16 kr1 = __float2bfloat16(bf * cf + af * sf);
            k_dst[j]        = kr0;
            k_dst[j + 64]   = kr1;
            s_k_cur[j]      = kr0;
            s_k_cur[j + 64] = kr1;
        }
    } else if (sw == GQA_RATIO + 1) {
        const __nv_bfloat16* v_src = qkv_row + q_dim + kv_dim + kv_h * 128;
        int slot = slot_mapping[s];
        int phys_blk = (BLK_SHIFT > 0) ? (slot >> BLK_SHIFT) : (slot / block_size);
        int blk_off  = (BLK_SHIFT > 0) ? (slot & ((1 << BLK_SHIFT) - 1)) : (slot % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        Bf16x8 vp = reinterpret_cast<const Bf16x8*>(v_src)[slane];
        reinterpret_cast<Bf16x8*>(v_cache + kv_base)[slane] = vp;
        reinterpret_cast<Bf16x8*>(s_v_cur)[slane] = vp;
    }
    __syncthreads();

    // Phase 2: All NUM_HW half-warps attend over 0..ctx_len-1 for ALL GQA_RATIO heads, sharing K/V loads!
    float q_reg[GQA_RATIO][8];
    float acc[GQA_RATIO][8];
    float m_max[GQA_RATIO];
    float l_sum[GQA_RATIO];
    #pragma unroll
    for (int g = 0; g < GQA_RATIO; ++g) {
        m_max[g] = -INFINITY;
        l_sum[g] = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_reg[g][i] = s_q[g][slane * 8 + i];
            acc[g][i] = 0.0f;
        }
    }

    auto attend_one = [&](const Bf16x8& k_pack, const Bf16x8& v_pack) {
        #pragma unroll
        for (int g = 0; g < GQA_RATIO; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 k2 = __bfloat1622float2(k_pack.v[k]);
                dot = fmaf(q_reg[g][2 * k], k2.x, dot);
                dot = fmaf(q_reg[g][2 * k + 1], k2.y, dot);
            }
            float score = half_warp_reduce_sum(dot, half_mask);
            float m_new = fmaxf(m_max[g], score);
            float alpha = (m_max[g] == -INFINITY) ? 0.0f : __expf(m_max[g] - m_new);
            float p = __expf(score - m_new);
            l_sum[g] = l_sum[g] * alpha + p;
            m_max[g] = m_new;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 v2 = __bfloat1622float2(v_pack.v[k]);
                acc[g][2 * k]     = fmaf(acc[g][2 * k], alpha, p * v2.x);
                acc[g][2 * k + 1] = fmaf(acc[g][2 * k + 1], alpha, p * v2.y);
            }
        }
    };

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int past_len = ctx_len - 1;
    for (int kv_pos = sw; kv_pos < past_len; kv_pos += NUM_HW) {
        int phys_blk = (BLK_SHIFT > 0) ? seq_blocks[kv_pos >> BLK_SHIFT] : seq_blocks[kv_pos / block_size];
        int blk_off  = (BLK_SHIFT > 0) ? (kv_pos & ((1 << BLK_SHIFT) - 1)) : (kv_pos % block_size);
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * 128;
        Bf16x8 k_pack = reinterpret_cast<const Bf16x8*>(k_cache + kv_base)[slane];
        Bf16x8 v_pack = reinterpret_cast<const Bf16x8*>(v_cache + kv_base)[slane];
        attend_one(k_pack, v_pack);
    }
    if (sw == 0) {
        Bf16x8 k_pack = reinterpret_cast<const Bf16x8*>(s_k_cur)[slane];
        Bf16x8 v_pack = reinterpret_cast<const Bf16x8*>(s_v_cur)[slane];
        attend_one(k_pack, v_pack);
    }

    // Phase 3: Merge across NUM_HW half-warps one head at a time to keep shared memory tiny.
    __shared__ float s_m[NUM_HW];
    __shared__ float s_l[NUM_HW];
    __shared__ float s_acc[NUM_HW][128];

    float blk_amax = 0.0f;
    #pragma unroll
    for (int g = 0; g < GQA_RATIO; ++g) {
        if (slane == 0) {
            s_m[sw] = m_max[g];
            s_l[sw] = l_sum[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_acc[sw][slane * 8 + i] = acc[g][i];
        }
        __syncthreads();

        if (tid < 128) {
            float g_max = -INFINITY;
            #pragma unroll
            for (int i = 0; i < NUM_HW; ++i) g_max = fmaxf(g_max, s_m[i]);
            float g_l = 0.0f;
            float g_val = 0.0f;
            #pragma unroll
            for (int i = 0; i < NUM_HW; ++i) {
                if (s_l[i] > 0.0f) {
                    float w = __expf(s_m[i] - g_max);
                    g_l += s_l[i] * w;
                    g_val += s_acc[i][tid] * w;
                }
            }
            float out_f = (g_l > 0.0f) ? (g_val / g_l) : 0.0f;
            __nv_bfloat16 out_bf = __float2bfloat16(out_f);
            int qh = kv_h * GQA_RATIO + g;
            __nv_bfloat16* out_ptr = attn_out + (static_cast<size_t>(s) * num_heads + qh) * 128;
            out_ptr[tid] = out_bf;
            if (amax_out != nullptr) {
                blk_amax = fmaxf(blk_amax, fabsf(__bfloat162float(out_bf)));
            }
        }
        if (g + 1 < GQA_RATIO) {
            __syncthreads();
        }
    }
    if (amax_out != nullptr) {
        // Reduce blk_amax across threads 0..127 (4 warps) and issue 1 atomicMax per block!
        __shared__ float s_amax[4];
        if (tid < 128) {
            float wm = blk_amax;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) wm = fmaxf(wm, __shfl_xor_sync(0xffffffff, wm, o));
            if ((tid & 31) == 0) s_amax[tid >> 5] = wm;
        }
        __syncthreads();
        if (tid == 0) {
            float m = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
            atomicMax(amax_out, __float_as_uint(m));
        }
    }
}

// General Prefill/Mixed-Batch QK-Norm + RoPE + KV-Scatter kernel.
__global__ void fused_qkv_norm_rope_cache_kernel(
    const __nv_bfloat16* __restrict__ qkv_buf,
    __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ cos_cache,
    const __nv_bfloat16* __restrict__ sin_cache,
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int lane = threadIdx.x;
    int half = head_dim >> 1;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int qkv_stride = q_dim + 2 * kv_dim;
    uint32_t pos = positions[t];

    const __nv_bfloat16* qkv_row = qkv_buf + static_cast<size_t>(t) * qkv_stride;
    const __nv_bfloat16* cos_row = cos_cache + static_cast<size_t>(pos) * half;
    const __nv_bfloat16* sin_row = sin_cache + static_cast<size_t>(pos) * half;

    if (h < num_heads) {
        const __nv_bfloat16* q_src = qkv_row + h * head_dim;
        __nv_bfloat16* q_dst = q_buf + (static_cast<size_t>(t) * num_heads + h) * head_dim;

        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = __bfloat162float(q_src[j]);
            float b = __bfloat162float(q_src[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(__bfloat162float(q_src[j]) * inv_rms), q_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(__bfloat162float(q_src[j + half]) * inv_rms), q_norm_w[j + half]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            q_dst[j] = __float2bfloat16(af * cf - bf * sf);
            q_dst[j + half] = __float2bfloat16(bf * cf + af * sf);
        }
    } else {
        int kv_h = h - num_heads;
        const __nv_bfloat16* k_src = qkv_row + q_dim + kv_h * head_dim;
        const __nv_bfloat16* v_src = qkv_row + q_dim + kv_dim + kv_h * head_dim;

        int slot = slot_mapping[t];
        int phys_blk = slot / block_size;
        int blk_off = slot % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_h) * block_size + blk_off) * head_dim;
        __nv_bfloat16* k_dst = k_cache + kv_base;
        __nv_bfloat16* v_dst = v_cache + kv_base;

        float sum_sq = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float a = __bfloat162float(k_src[j]);
            float b = __bfloat162float(k_src[j + half]);
            sum_sq += a * a + b * b;
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float inv_rms = rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);

        for (int j = lane; j < half; j += 32) {
            __nv_bfloat16 a_n = __hmul(__float2bfloat16(__bfloat162float(k_src[j]) * inv_rms), k_norm_w[j]);
            __nv_bfloat16 b_n = __hmul(__float2bfloat16(__bfloat162float(k_src[j + half]) * inv_rms), k_norm_w[j + half]);
            float af = __bfloat162float(a_n);
            float bf = __bfloat162float(b_n);
            float cf = __bfloat162float(cos_row[j]);
            float sf = __bfloat162float(sin_row[j]);
            k_dst[j] = __float2bfloat16(af * cf - bf * sf);
            k_dst[j + half] = __float2bfloat16(bf * cf + af * sf);

            v_dst[j] = v_src[j];
            v_dst[j + half] = v_src[j + half];
        }
    }
}

// Prefill / Mixed-Batch Specialized PagedAttention for head_dim == 128.
__global__ void paged_attention_d128_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    __nv_bfloat16* __restrict__ attn_out,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int max_blocks_per_seq
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;
    int sw = tid >> 4;
    int slane = tid & 15;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) {
        ++s;
    }
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    constexpr float scale = 0.08838834764831845f;

    const Bf16x8* q_vec = reinterpret_cast<const Bf16x8*>(q_buf + (static_cast<size_t>(t) * num_heads + head) * 128);
    Bf16x8 q_pack = q_vec[slane];
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(q_pack.v[k]);
        q_reg[2 * k] = f.x * scale;
        q_reg[2 * k + 1] = f.y * scale;
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const unsigned half_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;

    for (int kv_pos = sw; kv_pos < attend_len; kv_pos += 8) {
        int phys_blk = seq_blocks[kv_pos / block_size];
        int blk_off = kv_pos % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * 128;

        const Bf16x8* k_vec = reinterpret_cast<const Bf16x8*>(k_cache + kv_base);
        const Bf16x8* v_vec = reinterpret_cast<const Bf16x8*>(v_cache + kv_base);
        Bf16x8 k_pack = k_vec[slane];
        Bf16x8 v_pack = v_vec[slane];

        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 kf = __bfloat1622float2(k_pack.v[k]);
            dot += q_reg[2 * k] * kf.x + q_reg[2 * k + 1] * kf.y;
        }
        float score = half_warp_reduce_sum(dot, half_mask);

        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 vf = __bfloat1622float2(v_pack.v[k]);
            acc[2 * k] = acc[2 * k] * alpha + p * vf.x;
            acc[2 * k + 1] = acc[2 * k + 1] * alpha + p * vf.y;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

    if (slane == 0) {
        s_m[sw] = m_max;
        s_l[sw] = l_sum;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_acc[sw][slane * 8 + i] = acc[i];
    }
    __syncthreads();

    float g_max = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        g_max = fmaxf(g_max, s_m[i]);
    }
    float g_l = 0.0f;
    float g_val = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (s_l[i] > 0.0f) {
            float w = expf(s_m[i] - g_max);
            g_l += s_l[i] * w;
            g_val += s_acc[i][tid] * w;
        }
    }
    __nv_bfloat16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * 128;
    out_ptr[tid] = __float2bfloat16((g_l > 0.0f) ? (g_val / g_l) : 0.0f);
}

// Generic fallback PagedAttention for any head_dim != 128 (head_dim <= 512).
__global__ void paged_attention_generic_kernel(
    const __nv_bfloat16* __restrict__ q_buf,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    __nv_bfloat16* __restrict__ attn_out,
    int num_seqs,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int max_blocks_per_seq
) {
    int t = blockIdx.x;
    int head = blockIdx.y;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) {
        ++s;
    }
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);

    int gqa_ratio = num_heads / num_kv_heads;
    int kv_head = head / gqa_ratio;
    float scale = rsqrtf(static_cast<float>(head_dim));

    const __nv_bfloat16* q_ptr = q_buf + (static_cast<size_t>(t) * num_heads + head) * head_dim;

    float q_reg[4];
    float acc[4];
    int elems = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        q_reg[elems] = __bfloat162float(q_ptr[d]) * scale;
        acc[elems] = 0.0f;
        ++elems;
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    __shared__ float warp_sums[8];
    __shared__ float shared_score;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;

    float m_max = -INFINITY;
    float l_sum = 0.0f;

    for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) {
        int phys_blk = seq_blocks[kv_pos / block_size];
        int blk_off = kv_pos % block_size;
        size_t kv_base = ((static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off) * head_dim;
        const __nv_bfloat16* k_ptr = k_cache + kv_base;
        const __nv_bfloat16* v_ptr = v_cache + kv_base;

        float dot = 0.0f;
        int idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            dot += q_reg[idx++] * __bfloat162float(k_ptr[d]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) warp_sums[wid] = dot;
        __syncthreads();

        if (wid == 0) {
            float s_tot = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            s_tot = warp_reduce_sum(s_tot);
            if (lane == 0) shared_score = s_tot;
        }
        __syncthreads();

        float score = shared_score;
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        idx = 0;
        for (int d = tid; d < head_dim; d += blockDim.x) {
            acc[idx] = acc[idx] * alpha + p * __bfloat162float(v_ptr[d]);
            ++idx;
        }
    }

    __nv_bfloat16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * head_dim;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    int idx = 0;
    for (int d = tid; d < head_dim; d += blockDim.x) {
        out_ptr[d] = __float2bfloat16(acc[idx++] * inv_l);
    }
}

// Vectorized Fused SiLU * Up reading directly from fused gate_up_buf [T, 2*I] -> out [T, I].
// Grid: (total_tokens, (work + 255) / 256) so total_tokens uses grid.x (up to 2^31 - 1).
// When `amax_out != nullptr`, also records per-tensor absmax via 1 atomicMax/block (zero extra launch!).
__global__ void fused_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int total_tokens,
    int inter_size,
    uint32_t* __restrict__ amax_out = nullptr
) {
    int t = blockIdx.x;
    if (t >= total_tokens) return;

    const __nv_bfloat16* row_in = gate_up + static_cast<size_t>(t) * (2 * inter_size);
    __nv_bfloat16* row_out = out + static_cast<size_t>(t) * inter_size;

    float lamax = 0.0f;
    if ((inter_size & 7) == 0) {
        int vecs = inter_size >> 3;
        int i = blockIdx.y * blockDim.x + threadIdx.x;
        if (i < vecs) {
            const Bf16x8* g_vec = reinterpret_cast<const Bf16x8*>(row_in);
            const Bf16x8* u_vec = reinterpret_cast<const Bf16x8*>(row_in + inter_size);
            Bf16x8* o_vec = reinterpret_cast<Bf16x8*>(row_out);

            Bf16x8 gp = g_vec[i];
            Bf16x8 up = u_vec[i];
            Bf16x8 op;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 gf = __bfloat1622float2(gp.v[k]);
                float2 uf = __bfloat1622float2(up.v[k]);
                float rx = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
                float ry = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
                op.v[k] = __floats2bfloat162_rn(rx, ry);
                if (amax_out != nullptr) {
                    float2 rf = __bfloat1622float2(op.v[k]);
                    lamax = fmaxf(lamax, fmaxf(fabsf(rf.x), fabsf(rf.y)));
                }
            }
            o_vec[i] = op;
        }
    } else {
        int d = blockIdx.y * blockDim.x + threadIdx.x;
        if (d < inter_size) {
            float g = __bfloat162float(row_in[d]);
            float u = __bfloat162float(row_in[inter_size + d]);
            __nv_bfloat16 o = __float2bfloat16((g / (1.0f + expf(-g))) * u);
            row_out[d] = o;
            if (amax_out != nullptr) {
                lamax = fmaxf(lamax, fabsf(__bfloat162float(o)));
            }
        }
    }

    if (amax_out != nullptr) {
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lamax = fmaxf(lamax, __shfl_xor_sync(0xffffffff, lamax, o));
        __shared__ float sm[8];
        if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = lamax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float m = 0.0f;
            int nw = (blockDim.x + 31) >> 5;
            for (int w = 0; w < nw; ++w) m = fmaxf(m, sm[w]);
            atomicMax(amax_out, __float_as_uint(m));
        }
    }
}

// Vectorized GPU argmax over BF16 logits [num_samples, vocab_size].
__global__ void argmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ logits,
    uint32_t* __restrict__ out_ids,
    int num_samples,
    int vocab_size
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    const __nv_bfloat16* row = logits + static_cast<size_t>(s) * vocab_size;

    float best_val = -INFINITY;
    uint32_t best_idx = 0;

    if ((vocab_size & 7) == 0) {
        int vecs = vocab_size >> 3;
        const Bf16x8* rv = reinterpret_cast<const Bf16x8*>(row);
        for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
            Bf16x8 pack = rv[i];
            uint32_t base = static_cast<uint32_t>(i << 3);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(pack.v[k]);
                uint32_t idx0 = base + static_cast<uint32_t>(2 * k);
                if (f.x > best_val) { best_val = f.x; best_idx = idx0; }
                if (f.y > best_val) { best_val = f.y; best_idx = idx0 + 1u; }
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            if (v > best_val) { best_val = v; best_idx = static_cast<uint32_t>(i); }
        }
    }

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];
    s_vals[threadIdx.x] = best_val;
    s_idxs[threadIdx.x] = best_idx;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_vals[threadIdx.x + stride];
            uint32_t oi = s_idxs[threadIdx.x + stride];
            if (ov > s_vals[threadIdx.x] || (ov == s_vals[threadIdx.x] && oi < s_idxs[threadIdx.x])) {
                s_vals[threadIdx.x] = ov;
                s_idxs[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_ids[s] = s_idxs[0];
    }
}

struct Fp8Matrix {
    DeviceBuf data;  // [N, K] uint8_t (__nv_fp8_e4m3)
    DeviceBuf scale; // [1] float (per-tensor scale = amax / 448.0f)
};

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ float2 e4m3x2_to_float2(uint16_t raw) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Pass 1 of per-tensor absmax reduction over `total` BF16 elements.
__global__ void reduce_absmax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ block_max,
    size_t total
) {
    float amax = 0.0f;
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t vecs = total >> 3;
    const Bf16x8* sv = reinterpret_cast<const Bf16x8*>(src);
    for (size_t i = tid; i < vecs; i += stride) {
        Bf16x8 p = sv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p.v[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    if (tid == 0) {
        for (size_t i = vecs << 3; i < total; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float m = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, sm[w]);
        block_max[blockIdx.x] = m;
    }
}

__global__ void finalize_fp8_scale_kernel(
    const float* __restrict__ block_max,
    float* __restrict__ scale_out,
    int num_blocks
) {
    float m = 0.0f;
    for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
        m = fmaxf(m, block_max[i]);
    }
    m = warp_reduce_max(m);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) g = fmaxf(g, sm[w]);
        scale_out[0] = (g > 0.0f) ? (g / 448.0f) : 1.0f;
    }
}

// Pass 2 of per-tensor BF16 -> FP8 quantization with optional zero-padding from [M, K] to [M_pad, K].
__global__ void quantize_bf16_to_fp8_pad_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ scale_ptr,
    uint8_t* __restrict__ dst,
    size_t active_elems,
    size_t padded_elems
) {
    float inv_s = 1.0f / scale_ptr[0];
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < padded_elems; i += stride) {
        if (i < active_elems) {
            float v = __bfloat162float(src[i]) * inv_s;
            dst[i] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
        } else {
            dst[i] = 0u;
        }
    }
}

// Ultra-fast 1-block dynamic per-tensor activation quantizer for decode (M_pad * K <= 131072).
__global__ void quantize_act_fp8_1blk_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst,
    float* __restrict__ scale_out,
    int active_elems,
    int padded_elems
) {
    float amax = 0.0f;
    int vecs = active_elems >> 3;
    const Bf16x8* sv = reinterpret_cast<const Bf16x8*>(src);
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
        Bf16x8 p = sv[i];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(p.v[k]);
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    if (threadIdx.x == 0) {
        for (int i = vecs << 3; i < active_elems; ++i) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
    }
    amax = warp_reduce_max(amax);
    __shared__ float sm[16];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sm[wid] = amax;
    __syncthreads();
    if (threadIdx.x == 0) {
        float g = 0.0f;
        int nw = (blockDim.x + 31) >> 5;
        for (int w = 0; w < nw; ++w) g = fmaxf(g, sm[w]);
        float s = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        sm[0] = 1.0f / s;
        scale_out[0] = s;
    }
    __syncthreads();

    float inv_s = sm[0];
    int pad_vecs = padded_elems >> 3;
    uint2* dv = reinterpret_cast<uint2*>(dst);
    for (int i = threadIdx.x; i < pad_vecs; i += blockDim.x) {
        if (i < vecs) {
            Bf16x8 p = sv[i];
            uint32_t lo = 0, hi = 0;
            float2 f0 = __bfloat1622float2(p.v[0]);
            float2 f1 = __bfloat1622float2(p.v[1]);
            float2 f2 = __bfloat1622float2(p.v[2]);
            float2 f3 = __bfloat1622float2(p.v[3]);
            uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3));
            lo = static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16);
            hi = static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16);
            dv[i] = make_uint2(lo, hi);
        } else {
            dv[i] = make_uint2(0u, 0u);
        }
    }
}

// Fused 1-block RMSNorm + dynamic per-tensor FP8 quantizer for H == 1024, B <= 32!
// Grid: 1 block, Block: B * 32 threads (1 warp per row). Zero HBM round-trip of normed_buf!
__global__ void rmsnorm_quant_fp8_h1024_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ scale_out,
    int B, int B_pad, float eps
) {
    int row = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    const Bf16x8* wv = reinterpret_cast<const Bf16x8*>(weight);

    float reg[32];
    float row_amax = 0.0f;

    if (row < B) {
        const Bf16x8* xv = reinterpret_cast<const Bf16x8*>(x + static_cast<size_t>(row) * 1024);
        Bf16x8 xp[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            xp[v] = xv[vi];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp[v].v[k]);
                sum_sq += f.x * f.x + f.y * f.y;
            }
        }
        sum_sq = warp_reduce_sum(sum_sq);
        float rms_scale = rsqrtf(sum_sq * (1.0f / 1024.0f) + eps);

        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            Bf16x8 wp = wv[vi];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __bfloat1622float2(xp[v].v[k]);
                __nv_bfloat162 n2 = __hmul2(__floats2bfloat162_rn(f.x * rms_scale, f.y * rms_scale), wp.v[k]);
                float2 nf = __bfloat1622float2(n2);
                reg[v * 8 + 2 * k]     = nf.x;
                reg[v * 8 + 2 * k + 1] = nf.y;
                row_amax = fmaxf(row_amax, fmaxf(fabsf(nf.x), fabsf(nf.y)));
            }
        }
        row_amax = warp_reduce_max(row_amax);
    }

    __shared__ float sm[32];
    if (lane == 0) sm[row] = row_amax;
    __syncthreads();

    if (threadIdx.x == 0) {
        float g = 0.0f;
        for (int r = 0; r < B; ++r) g = fmaxf(g, sm[r]);
        float s = (g > 0.0f) ? (g / 448.0f) : 1.0f;
        sm[0] = 1.0f / s;
        scale_out[0] = s;
    }
    __syncthreads();

    float inv_s = sm[0];
    if (row < B) {
        uint2* dst_v = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * 1024);
        #pragma unroll
        for (int v = 0; v < 4; ++v) {
            int vi = lane + v * 32;
            uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 0] * inv_s, reg[v * 8 + 1] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 2] * inv_s, reg[v * 8 + 3] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 4] * inv_s, reg[v * 8 + 5] * inv_s), __NV_SATFINITE, __NV_E4M3));
            uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(reg[v * 8 + 6] * inv_s, reg[v * 8 + 7] * inv_s), __NV_SATFINITE, __NV_E4M3));
            dst_v[vi] = make_uint2(
                static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
                static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16)
            );
        }
    }
    // Zero-pad rows B .. B_pad-1 for cuBLASLt FP8 alignment.
    if (B_pad > B) {
        int pad_vecs = (B_pad - B) * 128; // 1024 / 8 = 128 uint2 per row
        uint2* pad_dst = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(B) * 1024);
        for (int i = threadIdx.x; i < pad_vecs; i += blockDim.x) {
            pad_dst[i] = make_uint2(0u, 0u);
        }
    }
}

// Multi-SM 1-pass vectorized BF16 -> FP8 quantizer reading pre-reduced uint32 absmax from `amax_slot`.
// Sweeps across ALL SMs in 8-element Bf16x8 -> uint2 bursts (~2 us per call!).
__global__ void quantize_from_amax_fp8_kernel(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ amax_slot,
    uint8_t* __restrict__ dst,
    float* __restrict__ scale_out,
    int active_vecs,
    int padded_vecs
) {
    float amax = __uint_as_float(amax_slot[0]);
    float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        scale_out[0] = scale;
    }
    float inv_s = 1.0f / scale;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= padded_vecs) return;

    uint2* dv = reinterpret_cast<uint2*>(dst);
    if (idx < active_vecs) {
        Bf16x8 p = reinterpret_cast<const Bf16x8*>(src)[idx];
        float2 f0 = __bfloat1622float2(p.v[0]);
        float2 f1 = __bfloat1622float2(p.v[1]);
        float2 f2 = __bfloat1622float2(p.v[2]);
        float2 f3 = __bfloat1622float2(p.v[3]);
        uint16_t a0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv_s, f0.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv_s, f1.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv_s, f2.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        uint16_t a3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv_s, f3.y * inv_s), __NV_SATFINITE, __NV_E4M3));
        dv[idx] = make_uint2(
            static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16),
            static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16)
        );
    } else {
        dv[idx] = make_uint2(0u, 0u);
    }
}

// High-bandwidth 128-bit uint4 (16 FP8 weights/lane) W8A16 GEMV for M in 1..2 (K % 16 == 0).
template <int M_VAL, bool ACCUM>
__global__ void gemv_fp8_vec16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int k_vecs = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * K);

    float acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int i = lane; i < k_vecs; i += 32) {
        uint4 w16 = w_row[i];
        float2 wf[8];
        wf[0] = e4m3x2_to_float2(static_cast<uint16_t>(w16.x));
        wf[1] = e4m3x2_to_float2(static_cast<uint16_t>(w16.x >> 16));
        wf[2] = e4m3x2_to_float2(static_cast<uint16_t>(w16.y));
        wf[3] = e4m3x2_to_float2(static_cast<uint16_t>(w16.y >> 16));
        wf[4] = e4m3x2_to_float2(static_cast<uint16_t>(w16.z));
        wf[5] = e4m3x2_to_float2(static_cast<uint16_t>(w16.z >> 16));
        wf[6] = e4m3x2_to_float2(static_cast<uint16_t>(w16.w));
        wf[7] = e4m3x2_to_float2(static_cast<uint16_t>(w16.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 xa = x_row[i * 2];
            Bf16x8 xb = x_row[i * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xfa = __bfloat1622float2(xa.v[k]);
                float2 xfb = __bfloat1622float2(xb.v[k]);
                acc[m] = fmaf(xfa.x, wf[k].x, acc[m]);
                acc[m] = fmaf(xfa.y, wf[k].y, acc[m]);
                acc[m] = fmaf(xfb.x, wf[k + 4].x, acc[m]);
                acc[m] = fmaf(xfb.y, wf[k + 4].y, acc[m]);
            }
        }
    }

    float sc = scale_ptr[0];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float sum = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            size_t out_idx = static_cast<size_t>(m) * N + n;
            if constexpr (ACCUM) sum += __bfloat162float(Y[out_idx]);
            Y[out_idx] = __float2bfloat16(sum);
        }
    }
}

// Fused Gate+Up FP8 W8A16 GEMV + SiLU*Up for M in 1..2 (K % 16 == 0).
template <int M_VAL>
__global__ void fused_gate_up_silu_fp8_vec16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_gate_up, // [2*I, K]
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,         // [M, I]
    int I, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= I) return;

    int k_vecs = K >> 4;
    const uint4* wg_row = reinterpret_cast<const uint4*>(W_gate_up + static_cast<size_t>(n) * K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(W_gate_up + static_cast<size_t>(I + n) * K);

    float g_acc[M_VAL], u_acc[M_VAL];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) { g_acc[m] = 0.0f; u_acc[m] = 0.0f; }

    for (int i = lane; i < k_vecs; i += 32) {
        uint4 wg16 = wg_row[i];
        uint4 wu16 = wu_row[i];
        float2 gf[8], uf[8];
        gf[0] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.x));
        gf[1] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.x >> 16));
        gf[2] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.y));
        gf[3] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.y >> 16));
        gf[4] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.z));
        gf[5] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.z >> 16));
        gf[6] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.w));
        gf[7] = e4m3x2_to_float2(static_cast<uint16_t>(wg16.w >> 16));

        uf[0] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.x));
        uf[1] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.x >> 16));
        uf[2] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.y));
        uf[3] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.y >> 16));
        uf[4] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.z));
        uf[5] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.z >> 16));
        uf[6] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.w));
        uf[7] = e4m3x2_to_float2(static_cast<uint16_t>(wu16.w >> 16));

        #pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const Bf16x8* x_row = reinterpret_cast<const Bf16x8*>(X + static_cast<size_t>(m) * K);
            Bf16x8 xa = x_row[i * 2];
            Bf16x8 xb = x_row[i * 2 + 1];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 xfa = __bfloat1622float2(xa.v[k]);
                float2 xfb = __bfloat1622float2(xb.v[k]);
                g_acc[m] = fmaf(xfa.x, gf[k].x, g_acc[m]);
                g_acc[m] = fmaf(xfa.y, gf[k].y, g_acc[m]);
                g_acc[m] = fmaf(xfb.x, gf[k + 4].x, g_acc[m]);
                g_acc[m] = fmaf(xfb.y, gf[k + 4].y, g_acc[m]);
                u_acc[m] = fmaf(xfa.x, uf[k].x, u_acc[m]);
                u_acc[m] = fmaf(xfa.y, uf[k].y, u_acc[m]);
                u_acc[m] = fmaf(xfb.x, uf[k + 4].x, u_acc[m]);
                u_acc[m] = fmaf(xfb.y, uf[k + 4].y, u_acc[m]);
            }
        }
    }

    float sc = scale_ptr[0];
    #pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float g = warp_reduce_sum(g_acc[m]) * sc;
        float u = warp_reduce_sum(u_acc[m]) * sc;
        if (lane == 0) {
            float g_bf = __bfloat162float(__float2bfloat16(g));
            float u_bf = __bfloat162float(__float2bfloat16(u));
            float silu_g = g_bf / (1.0f + expf(-g_bf));
            Y[static_cast<size_t>(m) * I + n] = __float2bfloat16(silu_g * u_bf);
        }
    }
}

// Generic flattened 1D-grid W8A16 FP8 GEMM fallback for any unaligned (M, N, K).
template <bool ACCUM>
__global__ void fp8_w8a16_generic_gemm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (idx >= total) return;
    int m = static_cast<int>(idx / N);
    int n = static_cast<int>(idx % N);
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* x_row = X + static_cast<size_t>(m) * K;
    const uint8_t* w_row = W + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        __half_raw hr = __nv_cvt_fp8_to_halfraw(w_row[k], __NV_E4M3);
        float wv = __half2float(*reinterpret_cast<const __half*>(&hr));
        acc = fmaf(__bfloat162float(x_row[k]), wv, acc);
    }
    float sum = warp_reduce_sum(acc) * scale_ptr[0];
    if (lane == 0) {
        if constexpr (ACCUM) sum += __bfloat162float(Y[idx]);
        Y[idx] = __float2bfloat16(sum);
    }
}

struct CudaLayerWeights {
    DeviceBuf input_layernorm;
    DeviceBuf qkv_proj;   // BF16 fused [Q_DIM + 2*KV_DIM, H] (empty in FP8 mode)
    DeviceBuf o_proj;     // BF16 [H, Q_DIM]
    DeviceBuf q_norm;     // [D]
    DeviceBuf k_norm;     // [D]
    DeviceBuf post_attention_layernorm;
    DeviceBuf gate_up_proj; // BF16 fused [2*I, H]
    DeviceBuf down_proj;    // BF16 [H, I]

    Fp8Matrix qkv_fp8;
    Fp8Matrix o_fp8;
    Fp8Matrix gate_up_fp8;
    Fp8Matrix down_fp8;
};

struct LoadedWeight {
    DeviceBuf buf;
    std::vector<int64_t> shape;
};

struct DecodeGraphEntry {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;

    DecodeGraphEntry() = default;
    ~DecodeGraphEntry() { destroy(); }
    DecodeGraphEntry(const DecodeGraphEntry&) = delete;
    DecodeGraphEntry& operator=(const DecodeGraphEntry&) = delete;
    DecodeGraphEntry(DecodeGraphEntry&& o) noexcept : graph(o.graph), exec(o.exec) {
        o.graph = nullptr;
        o.exec = nullptr;
    }
    DecodeGraphEntry& operator=(DecodeGraphEntry&& o) noexcept {
        if (this != &o) {
            destroy();
            graph = o.graph;
            exec = o.exec;
            o.graph = nullptr;
            o.exec = nullptr;
        }
        return *this;
    }

    void destroy() {
        if (exec) { cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { cudaGraphDestroy(graph); graph = nullptr; }
    }
};

struct Qwen3CudaState {
    PerfuseCudaModelConfig cfg;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt_handle = nullptr;
    DeviceBuf cublas_workspace;
    static constexpr size_t WORKSPACE_BYTES = 32ULL * 1024ULL * 1024ULL;
    static constexpr int GRAPH_MAX_BATCH = 32;
    static constexpr int SPLIT_K_GRID = 4;
    static constexpr int MAX_SPLIT_K_GRID = 8;

    std::unordered_map<GemmKey, GemmPlan, GemmKeyHash> gemm_cache;
    std::unordered_map<int, DecodeGraphEntry> decode_graphs;

    std::unordered_map<std::string, LoadedWeight> raw_weights;

    DeviceBuf embed_tokens;
    DeviceBuf final_norm;
    DeviceBuf lm_head_owned;
    const __nv_bfloat16* lm_head_ptr = nullptr;
    Fp8Matrix lm_head_fp8;
    std::vector<CudaLayerWeights> layers;

    DeviceBuf cos_cache;
    DeviceBuf sin_cache;

    uint32_t num_kv_blocks = 0;
    uint32_t block_size = 0;
    int64_t total_kv_slots = 0;
    int graph_max_blocks = 0;
    std::vector<DeviceBuf> k_cache;
    std::vector<DeviceBuf> v_cache;

    // Persistent activation & metadata scratchpads.
    DeviceBuf hidden_buf;
    DeviceBuf normed_buf;
    DeviceBuf qkv_buf;
    DeviceBuf q_buf;
    DeviceBuf attn_out_buf;
    DeviceBuf gate_up_buf;
    DeviceBuf mlp_act_buf;
    DeviceBuf splitk_buf; // FP32 [SPLIT_K_GRID, GRAPH_MAX_BATCH, H]
    DeviceBuf act_fp8_buf; // E4M3 quantized activations for SM 8.9 cuBLASLt FP8
    DeviceBuf d_act_scale; // [1] float dynamic activation scale
    DeviceBuf d_amax_scratch; // [1024] float per-block absmax scratchpad
    DeviceBuf d_amax_slots;   // [2 * num_layers] uint32 per-layer fused absmax slots
    DeviceBuf sample_hidden_buf;
    DeviceBuf logits_buf;
    DeviceBuf out_tokens_dev;

    // Single contiguous packed metadata buffer for 1-DMA decode graph replay!
    // Layout (uint32/int32 units, for max GRAPH_MAX_BATCH):
    //   [0..B): token_ids
    //   [B..2B): positions
    //   [2B..3B): slot_mapping
    //   [3B..4B): context_lens
    //   [4B..4B + B*graph_max_blocks): block_tables
    DeviceBuf d_meta_packed;
    PinnedBuf h_meta_packed;
    // Immutable [0, 1, ..., GRAPH_MAX_BATCH] for canonical decode fallback attention (never overwritten by prefill).
    DeviceBuf d_decode_query_starts;

    // Separate metadata buffers for general (prefill / mixed) path + fallback decode attention.
    DeviceBuf d_token_ids;
    DeviceBuf d_positions;
    DeviceBuf d_slot_mapping;
    DeviceBuf d_query_starts;
    DeviceBuf d_context_lens;
    DeviceBuf d_block_tables;
    DeviceBuf d_sample_indices;

    PinnedBuf h_token_ids;
    PinnedBuf h_positions;
    PinnedBuf h_slot_mapping;
    PinnedBuf h_query_starts;
    PinnedBuf h_context_lens;
    PinnedBuf h_block_tables;
    PinnedBuf h_sample_indices;
    PinnedBuf h_out_tokens;

    std::unordered_map<uint64_t, std::mt19937_64> seq_rngs;
    bool finalized = false;

    ~Qwen3CudaState() {
        decode_graphs.clear();
        gemm_cache.clear();
        if (lt_handle) cublasLtDestroy(lt_handle);
        if (stream) cudaStreamDestroy(stream);
    }

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> expected_shape) {
        auto it = raw_weights.find(key);
        if (it == raw_weights.end()) {
            throw std::runtime_error("missing required weight: " + key);
        }
        std::vector<int64_t> want(expected_shape);
        if (it->second.shape != want) {
            throw std::runtime_error("unexpected shape for weight: " + key);
        }
        DeviceBuf buf = std::move(it->second.buf);
        raw_weights.erase(it);
        return buf;
    }

    DeviceBuf concat_weights_2(const DeviceBuf& a, const DeviceBuf& b) {
        DeviceBuf out;
        out.ensure(a.bytes + b.bytes);
        check_cuda(cudaMemcpyAsync(out.ptr, a.ptr, a.bytes, cudaMemcpyDeviceToDevice, stream), "d2d concat a");
        check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(out.ptr) + a.bytes, b.ptr, b.bytes, cudaMemcpyDeviceToDevice, stream), "d2d concat b");
        return out;
    }

    DeviceBuf concat_weights_3(const DeviceBuf& a, const DeviceBuf& b, const DeviceBuf& c) {
        DeviceBuf out;
        out.ensure(a.bytes + b.bytes + c.bytes);
        check_cuda(cudaMemcpyAsync(out.ptr, a.ptr, a.bytes, cudaMemcpyDeviceToDevice, stream), "d2d concat a");
        check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(out.ptr) + a.bytes, b.ptr, b.bytes, cudaMemcpyDeviceToDevice, stream), "d2d concat b");
        check_cuda(cudaMemcpyAsync(static_cast<uint8_t*>(out.ptr) + a.bytes + b.bytes, c.ptr, c.bytes, cudaMemcpyDeviceToDevice, stream), "d2d concat c");
        return out;
    }

    // Auto-tunes cuBLASLt across top-16 heuristic algorithms ONCE per (M, N, K, accum) when
    // sample tensors are provided (outside CUDA Graph capture).
    const GemmPlan& get_or_create_plan(
        int M, int N, int K, bool accumulate,
        const __nv_bfloat16* tune_X = nullptr,
        const __nv_bfloat16* tune_W = nullptr,
        __nv_bfloat16* tune_Y = nullptr
    ) {
        GemmKey key{M, N, K, accumulate ? 1 : 0, 0};
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) {
            return it->second;
        }
        GemmPlan plan;
        cublasLtMatmulPreference_t pref = nullptr;
        try {
            check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "MatmulDescCreate");
            cublasOperation_t trans_a = CUBLAS_OP_T;
            cublasOperation_t trans_b = CUBLAS_OP_N;
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "SetTransA");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "SetTransB");

            check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K), "LayoutA");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K), "LayoutB");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M, N), "LayoutC");

            size_t ws = WORKSPACE_BYTES;
            check_cublas(cublasLtMatmulPreferenceCreate(&pref), "PrefCreate");
            check_cublas(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)
            ), "PrefWorkspace");

            constexpr int MAX_HEURS = 16;
            cublasLtMatmulHeuristicResult_t heurs[MAX_HEURS]{};
            int returned = 0;
            check_cublas(cublasLtMatmulAlgoGetHeuristic(
                lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, MAX_HEURS, heurs, &returned
            ), "GetHeuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            pref = nullptr;
            if (returned == 0) {
                throw std::runtime_error("cublasLt found no heuristic algorithm for BF16 GEMM");
            }

            plan.algo = heurs[0].algo;
            if (returned > 1 && tune_X != nullptr && tune_W != nullptr && tune_Y != nullptr) {
                // Only auto-tune outside stream capture.
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    const float alpha = 1.0f;
                    const float beta = accumulate ? 1.0f : 0.0f;
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    float best_ms = 1e30f;
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
                        cublasStatus_t st = cublasLtMatmul(
                            lt_handle, plan.op_desc, &alpha,
                            tune_W, plan.a_desc, tune_X, plan.b_desc, &beta,
                            tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                            &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                        );
                        if (st != CUBLAS_STATUS_SUCCESS) continue;
                        cudaStreamSynchronize(stream);
                        cudaEventRecord(e0, stream);
                        for (int it_n = 0; it_n < 5; ++it_n) {
                            cublasLtMatmul(
                                lt_handle, plan.op_desc, &alpha,
                                tune_W, plan.a_desc, tune_X, plan.b_desc, &beta,
                                tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                                &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                            );
                        }
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        if (ms < best_ms) {
                            best_ms = ms;
                            plan.algo = heurs[i].algo;
                        }
                    }
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                }
            }
        } catch (...) {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            throw;
        }
        return gemm_cache.emplace(key, std::move(plan)).first->second;
    }

    void run_cublas_gemm(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const __nv_bfloat16* W,
        __nv_bfloat16* Y,
        bool accumulate
    ) {
        const GemmPlan& plan = get_or_create_plan(M, N, K, accumulate);
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        check_cublas(cublasLtMatmul(
            lt_handle,
            plan.op_desc,
            &alpha,
            W, plan.a_desc,
            X, plan.b_desc,
            &beta,
            Y, plan.c_desc,
            Y, plan.c_desc,
            &plan.algo,
            cublas_workspace.ptr,
            WORKSPACE_BYTES,
            stream
        ), "cublasLtMatmul");
    }

    void run_gemm(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const __nv_bfloat16* W,
        __nv_bfloat16* Y,
        bool accumulate,
        bool allow_gemv = true
    ) {
        // Custom vectorized uint4 BF16 GEMV saturates GDDR6X bandwidth for small M (1..4).
        if (allow_gemv && M >= 1 && M <= 4 && (K & 7) == 0) {
            int blocks = (N + 3) >> 2;
            if (!accumulate) {
                switch (M) {
                    case 1: gemv_bf16_vec8_kernel<1, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 2: gemv_bf16_vec8_kernel<2, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 3: gemv_bf16_vec8_kernel<3, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 4: gemv_bf16_vec8_kernel<4, false><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                }
            } else {
                switch (M) {
                    case 1: gemv_bf16_vec8_kernel<1, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 2: gemv_bf16_vec8_kernel<2, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 3: gemv_bf16_vec8_kernel<3, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                    case 4: gemv_bf16_vec8_kernel<4, true><<<blocks, 128, 0, stream>>>(X, W, Y, N, K); break;
                }
            }
            check_cuda(cudaGetLastError(), "gemv_bf16_vec8_kernel");
            return;
        }
        run_cublas_gemm(M, N, K, X, W, Y, accumulate);
    }

    // Cached SM 8.9 native FP8 cuBLASLt plan (W[N,K] E4M3 x X[M_pad,K] E4M3 -> Y[M_pad,N] BF16).
    GemmPlan& get_or_create_fp8_plan(
        int M_pad, int N, int K, bool accumulate,
        const uint8_t* tune_X = nullptr,
        const Fp8Matrix* tune_W = nullptr,
        __nv_bfloat16* tune_Y = nullptr
    ) {
        GemmKey key{M_pad, N, K, accumulate ? 1 : 0, 1};
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) {
            return it->second;
        }
        GemmPlan plan;
        cublasLtMatmulPreference_t pref = nullptr;
        try {
            check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "Fp8MatmulDescCreate");
            cublasOperation_t trans_a = CUBLAS_OP_T;
            cublasOperation_t trans_b = CUBLAS_OP_N;
            int8_t fast_accum = 1;
            const float* scale_b_ptr = d_act_scale.as<float>();
            const float* init_scale_a = tune_W ? tune_W->scale.as<float>() : scale_b_ptr;
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)), "Fp8TransA");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)), "Fp8TransB");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)), "Fp8FastAccum");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &init_scale_a, sizeof(init_scale_a)), "Fp8ScaleA");
            check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)), "Fp8ScaleB");

            check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_8F_E4M3, K, N, K), "Fp8LayoutA");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_8F_E4M3, K, M_pad, K), "Fp8LayoutB");
            check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, N, M_pad, N), "Fp8LayoutC");

            size_t ws = WORKSPACE_BYTES;
            check_cublas(cublasLtMatmulPreferenceCreate(&pref), "Fp8PrefCreate");
            check_cublas(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)
            ), "Fp8PrefWorkspace");

            constexpr int MAX_HEURS = 16;
            cublasLtMatmulHeuristicResult_t heurs[MAX_HEURS]{};
            int returned = 0;
            check_cublas(cublasLtMatmulAlgoGetHeuristic(
                lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                pref, MAX_HEURS, heurs, &returned
            ), "Fp8GetHeuristic");
            cublasLtMatmulPreferenceDestroy(pref);
            pref = nullptr;
            if (returned == 0) {
                throw std::runtime_error("cublasLt found no heuristic algorithm for SM 8.9 FP8 GEMM");
            }

            plan.algo = heurs[0].algo;
            if (returned > 1 && tune_X != nullptr && tune_W != nullptr && tune_Y != nullptr) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
                    const float alpha = 1.0f;
                    const float beta = accumulate ? 1.0f : 0.0f;
                    cudaEvent_t e0 = nullptr, e1 = nullptr;
                    cudaEventCreate(&e0);
                    cudaEventCreate(&e1);
                    float best_ms = 1e30f;
                    for (int i = 0; i < returned; ++i) {
                        if (heurs[i].state != CUBLAS_STATUS_SUCCESS) continue;
                        cublasStatus_t st = cublasLtMatmul(
                            lt_handle, plan.op_desc, &alpha,
                            tune_W->data.ptr, plan.a_desc, tune_X, plan.b_desc, &beta,
                            tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                            &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                        );
                        if (st != CUBLAS_STATUS_SUCCESS) continue;
                        cudaStreamSynchronize(stream);
                        cudaEventRecord(e0, stream);
                        for (int it_n = 0; it_n < 5; ++it_n) {
                            cublasLtMatmul(
                                lt_handle, plan.op_desc, &alpha,
                                tune_W->data.ptr, plan.a_desc, tune_X, plan.b_desc, &beta,
                                tune_Y, plan.c_desc, tune_Y, plan.c_desc,
                                &heurs[i].algo, cublas_workspace.ptr, WORKSPACE_BYTES, stream
                            );
                        }
                        cudaEventRecord(e1, stream);
                        cudaEventSynchronize(e1);
                        float ms = 0.0f;
                        cudaEventElapsedTime(&ms, e0, e1);
                        if (ms < best_ms) {
                            best_ms = ms;
                            plan.algo = heurs[i].algo;
                        }
                    }
                    cudaEventDestroy(e0);
                    cudaEventDestroy(e1);
                }
            }
        } catch (...) {
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            throw;
        }
        return gemm_cache.emplace(key, std::move(plan)).first->second;
    }

    Fp8Matrix quantize_to_fp8(const __nv_bfloat16* src, int N, int K) {
        Fp8Matrix out;
        size_t total = static_cast<size_t>(N) * static_cast<size_t>(K);
        out.data.ensure(total);
        out.scale.ensure(sizeof(float));
        d_amax_scratch.ensure(1024 * sizeof(float));

        int reduce_blocks = static_cast<int>(std::min<size_t>(1024, (total + 2047) / 2048));
        if (reduce_blocks < 1) reduce_blocks = 1;
        reduce_absmax_bf16_kernel<<<reduce_blocks, 256, 0, stream>>>(src, d_amax_scratch.as<float>(), total);
        check_cuda(cudaGetLastError(), "reduce_absmax_bf16_kernel");
        finalize_fp8_scale_kernel<<<1, 256, 0, stream>>>(d_amax_scratch.as<float>(), out.scale.as<float>(), reduce_blocks);
        check_cuda(cudaGetLastError(), "finalize_fp8_scale_kernel");

        int q_blocks = static_cast<int>(std::min<size_t>(4096, (total + 255) / 256));
        if (q_blocks < 1) q_blocks = 1;
        quantize_bf16_to_fp8_pad_kernel<<<q_blocks, 256, 0, stream>>>(src, out.scale.as<float>(), out.data.as<uint8_t>(), total, total);
        check_cuda(cudaGetLastError(), "quantize_bf16_to_fp8_pad_kernel");
        return out;
    }

    void quantize_act_bf16_to_fp8(const __nv_bfloat16* src, int M, int M_pad, int K) {
        size_t active_elems = static_cast<size_t>(M) * static_cast<size_t>(K);
        size_t padded_elems = static_cast<size_t>(M_pad) * static_cast<size_t>(K);
        if (padded_elems <= 131072 && (active_elems & 7) == 0 && (padded_elems & 7) == 0) {
            quantize_act_fp8_1blk_kernel<<<1, 512, 0, stream>>>(
                src, act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(),
                static_cast<int>(active_elems), static_cast<int>(padded_elems));
            check_cuda(cudaGetLastError(), "quantize_act_fp8_1blk_kernel");
            return;
        }
        int reduce_blocks = static_cast<int>(std::min<size_t>(1024, (active_elems + 2047) / 2048));
        if (reduce_blocks < 1) reduce_blocks = 1;
        reduce_absmax_bf16_kernel<<<reduce_blocks, 256, 0, stream>>>(src, d_amax_scratch.as<float>(), active_elems);
        check_cuda(cudaGetLastError(), "reduce_absmax_bf16_kernel(act)");
        finalize_fp8_scale_kernel<<<1, 256, 0, stream>>>(d_amax_scratch.as<float>(), d_act_scale.as<float>(), reduce_blocks);
        check_cuda(cudaGetLastError(), "finalize_fp8_scale_kernel(act)");
        int q_blocks = static_cast<int>(std::min<size_t>(4096, (padded_elems + 255) / 256));
        if (q_blocks < 1) q_blocks = 1;
        quantize_bf16_to_fp8_pad_kernel<<<q_blocks, 256, 0, stream>>>(
            src, d_act_scale.as<float>(), act_fp8_buf.as<uint8_t>(), active_elems, padded_elems);
        check_cuda(cudaGetLastError(), "quantize_bf16_to_fp8_pad_kernel(act)");
    }

    // Runs cuBLASLt SM 8.9 FP8 GEMM using already-quantized `act_fp8_buf` and `d_act_scale`.
    void run_cublas_fp8_prequant(
        int M_pad, int N, int K,
        const Fp8Matrix& W,
        __nv_bfloat16* Y,
        bool accumulate
    ) {
        GemmPlan& plan = get_or_create_fp8_plan(M_pad, N, K, accumulate);
        const float* scale_a_ptr = W.scale.as<float>();
        const float* scale_b_ptr = d_act_scale.as<float>();
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr)), "SetFp8ScaleA");
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)), "SetFp8ScaleB");
        const float alpha = 1.0f;
        const float beta = accumulate ? 1.0f : 0.0f;
        check_cublas(cublasLtMatmul(
            lt_handle,
            plan.op_desc,
            &alpha,
            W.data.ptr, plan.a_desc,
            act_fp8_buf.ptr, plan.b_desc,
            &beta,
            Y, plan.c_desc,
            Y, plan.c_desc,
            &plan.algo,
            cublas_workspace.ptr,
            WORKSPACE_BYTES,
            stream
        ), "cublasLtMatmul(fp8)");
    }

    void run_fp8_linear(
        int M, int N, int K,
        const __nv_bfloat16* X,
        const Fp8Matrix& W,
        __nv_bfloat16* Y,
        bool accumulate
    ) {
        if (M >= 1 && M <= 2 && (K & 15) == 0) {
            int blocks = (N + 3) >> 2;
            if (!accumulate) {
                if (M == 1) gemv_fp8_vec16_kernel<1, false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
                else        gemv_fp8_vec16_kernel<2, false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
            } else {
                if (M == 1) gemv_fp8_vec16_kernel<1, true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
                else        gemv_fp8_vec16_kernel<2, true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, N, K);
            }
            check_cuda(cudaGetLastError(), "gemv_fp8_vec16_kernel");
            return;
        }

        if ((N & 15) == 0 && (K & 15) == 0) {
            int M_pad = (M + 15) & ~15;
            quantize_act_bf16_to_fp8(X, M, M_pad, K);
            run_cublas_fp8_prequant(M_pad, N, K, W, Y, accumulate);
            return;
        }

        size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        int blocks = static_cast<int>((total + 3) / 4);
        if (!accumulate) {
            fp8_w8a16_generic_gemm_kernel<false><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, M, N, K);
        } else {
            fp8_w8a16_generic_gemm_kernel<true><<<blocks, 128, 0, stream>>>(X, W.data.as<uint8_t>(), W.scale.as<float>(), Y, M, N, K);
        }
        check_cuda(cudaGetLastError(), "fp8_w8a16_generic_gemm_kernel");
    }

    void launch_rmsnorm(
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        __nv_bfloat16* out,
        int rows
    ) {
        const int H = static_cast<int>(cfg.hidden_size);
        if (H == 1024) {
            rmsnorm_h1024_kernel<<<rows, 32, 0, stream>>>(x, w, out, rows, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_h1024_kernel");
        } else {
            rmsnorm_kernel<<<rows, 256, 0, stream>>>(x, w, out, rows, H, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_kernel");
        }
    }

    void ensure_scratchpads(size_t T, size_t NS, size_t num_seqs, size_t bt_elems) {
        const size_t H = cfg.hidden_size;
        const size_t I = cfg.intermediate_size;
        const size_t Q_DIM = static_cast<size_t>(cfg.num_attention_heads) * cfg.head_dim;
        const size_t KV_DIM = static_cast<size_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const size_t QKV_DIM = Q_DIM + 2 * KV_DIM;
        const size_t V = cfg.vocab_size;

        const size_t T_pad = (T + 15) & ~static_cast<size_t>(15);
        const size_t NS_pad = (std::max<size_t>(NS, 1) + 15) & ~static_cast<size_t>(15);
        const size_t max_act_k = std::max(H, std::max(Q_DIM, I));

        bool moved = false;
        moved |= hidden_buf.ensure(T_pad * H * sizeof(__nv_bfloat16));
        moved |= normed_buf.ensure(T_pad * H * sizeof(__nv_bfloat16));
        moved |= qkv_buf.ensure(T_pad * QKV_DIM * sizeof(__nv_bfloat16));
        moved |= q_buf.ensure(T_pad * Q_DIM * sizeof(__nv_bfloat16));
        moved |= attn_out_buf.ensure(T_pad * Q_DIM * sizeof(__nv_bfloat16));
        moved |= gate_up_buf.ensure(T_pad * (2 * I) * sizeof(__nv_bfloat16));
        moved |= mlp_act_buf.ensure(T_pad * I * sizeof(__nv_bfloat16));
        moved |= splitk_buf.ensure(static_cast<size_t>(SPLIT_K_GRID) * GRAPH_MAX_BATCH * H * sizeof(float));
        if (cfg.use_fp8 != 0) {
            moved |= act_fp8_buf.ensure(std::max<size_t>(T_pad, NS_pad) * max_act_k);
            moved |= d_act_scale.ensure(sizeof(float));
            moved |= d_amax_scratch.ensure(1024 * sizeof(float));
            moved |= d_amax_slots.ensure(static_cast<size_t>(cfg.num_hidden_layers) * 2 * sizeof(uint32_t));
        }
        moved |= sample_hidden_buf.ensure(NS_pad * H * sizeof(__nv_bfloat16));
        moved |= logits_buf.ensure(NS_pad * V * sizeof(__nv_bfloat16));
        moved |= out_tokens_dev.ensure(std::max<size_t>(NS, 1) * sizeof(uint32_t));

        size_t packed_ints = static_cast<size_t>(GRAPH_MAX_BATCH) * (4 + static_cast<size_t>(graph_max_blocks));
        moved |= d_meta_packed.ensure(packed_ints * sizeof(uint32_t));
        h_meta_packed.ensure(packed_ints * sizeof(uint32_t));

        moved |= d_token_ids.ensure(T * sizeof(uint32_t));
        moved |= d_positions.ensure(T * sizeof(uint32_t));
        moved |= d_slot_mapping.ensure(T * sizeof(int32_t));
        moved |= d_query_starts.ensure((num_seqs + 1) * sizeof(uint32_t));
        moved |= d_context_lens.ensure(num_seqs * sizeof(uint32_t));
        moved |= d_block_tables.ensure(std::max<size_t>(bt_elems, 1) * sizeof(int32_t));
        moved |= d_sample_indices.ensure(std::max<size_t>(NS, 1) * sizeof(uint32_t));

        h_token_ids.ensure(T * sizeof(uint32_t));
        h_positions.ensure(T * sizeof(uint32_t));
        h_slot_mapping.ensure(T * sizeof(int32_t));
        h_query_starts.ensure((num_seqs + 1) * sizeof(uint32_t));
        h_context_lens.ensure(num_seqs * sizeof(uint32_t));
        h_block_tables.ensure(std::max<size_t>(bt_elems, 1) * sizeof(int32_t));
        h_sample_indices.ensure(std::max<size_t>(NS, 1) * sizeof(uint32_t));
        h_out_tokens.ensure(std::max<size_t>(NS, 1) * sizeof(uint32_t));

        if (moved && !decode_graphs.empty()) {
            decode_graphs.clear();
        }
    }

    // Ultra-optimized Pure Decode Forward (100% CUDA Graph capturable, B in 1..GRAPH_MAX_BATCH).
    // Uses packed metadata pointers, fused QK-Norm+RoPE+KV+GQA-PagedAttention,
    // SM89 Tensor Core Grid-Split-K GEMM + coalesced fused_splitk_add_rmsnorm,
    // and fused Gate+Up+SiLU*Up!
    void launch_decode_forward(int B, bool do_gpu_argmax) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int NH = static_cast<int>(cfg.num_attention_heads);
        const int NKV = static_cast<int>(cfg.num_key_value_heads);
        const int D = static_cast<int>(cfg.head_dim);
        const int Q_DIM = NH * D;
        const int KV_DIM = NKV * D;
        const int QKV_DIM = Q_DIM + 2 * KV_DIM;
        const int V = static_cast<int>(cfg.vocab_size);
        const int gqa_ratio = NH / NKV;

        uint32_t* meta_base = d_meta_packed.as<uint32_t>();
        const uint32_t* p_token_ids    = meta_base;
        const uint32_t* p_positions    = meta_base + B;
        const int32_t*  p_slot_mapping = reinterpret_cast<const int32_t*>(meta_base + 2 * B);
        const uint32_t* p_context_lens = meta_base + 3 * B;
        const int32_t*  p_block_tables = reinterpret_cast<const int32_t*>(meta_base + 4 * B);

        const bool use_fused_gqa_d128 = (D == 128) && (gqa_ratio == 1 || gqa_ratio == 2 || gqa_ratio == 4);
        const bool fp8 = (cfg.use_fp8 != 0);
        const int B_pad = (B + 15) & ~15;
        // BF16 path: B=5..16 uses custom SM89 Grid-Split-K MMA; B=17..32 uses cuBLASLt + fused MLP MMA.
        // FP8 path: B=1..2 uses 128-bit vec16 W8A16 GEMV; B=3..32 uses SM 8.9 660-TFLOPS cuBLASLt FP8
        // with fused RMSNorm+Quant and fused SiLU+Quant!
        const bool use_mma_16 = (!fp8) && (B >= 5 && B <= 16)
            && ((H & 31) == 0) && ((I & 31) == 0) && ((Q_DIM & 31) == 0) && ((QKV_DIM & 7) == 0);
        const bool use_fused_mlp_32 = (!fp8) && (B >= 5 && B <= GRAPH_MAX_BATCH)
            && ((H & 31) == 0) && ((I & 7) == 0);
        const bool use_gemv_decode = (!fp8) && (B >= 1 && B <= 4) && ((H & 7) == 0) && ((I & 7) == 0) && ((Q_DIM & 7) == 0);

        const bool use_fp8_cublas = fp8 && (B >= 3 && B <= GRAPH_MAX_BATCH)
            && ((H & 15) == 0) && ((I & 15) == 0) && ((Q_DIM & 15) == 0) && ((QKV_DIM & 15) == 0) && ((V & 15) == 0);
        const bool use_fp8_fused_norm = use_fp8_cublas && (H == 1024);
        const bool use_fp8_fast_amax = use_fp8_cublas && ((Q_DIM & 7) == 0) && ((I & 7) == 0);
        const bool use_fp8_gemv_mlp = fp8 && (B >= 1 && B <= 2) && ((H & 15) == 0);
        uint32_t* amax_base = use_fp8_fast_amax ? d_amax_slots.as<uint32_t>() : nullptr;
        int num_amax_slots = use_fp8_fast_amax ? static_cast<int>(cfg.num_hidden_layers * 2) : 0;

        embedding_lookup_kernel<<<B, 256, 0, stream>>>(
            embed_tokens.as<__nv_bfloat16>(), p_token_ids, hidden_buf.as<__nv_bfloat16>(), B, H, amax_base, num_amax_slots
        );
        check_cuda(cudaGetLastError(), "embedding_lookup_kernel");

        // Layer 0 input layernorm (when fused, writes directly to act_fp8_buf + d_act_scale!).
        if (use_fp8_fused_norm) {
            rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                hidden_buf.as<__nv_bfloat16>(), layers[0].input_layernorm.as<__nv_bfloat16>(),
                act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(l0)");
        } else {
            launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), layers[0].input_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
        }

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const CudaLayerWeights& lw = layers[l];

            // 1. Fused QKV Projection
            if (use_fp8_fused_norm) {
                run_cublas_fp8_prequant(B_pad, QKV_DIM, H, lw.qkv_fp8, qkv_buf.as<__nv_bfloat16>(), false);
            } else if (fp8) {
                run_fp8_linear(B, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv_fp8, qkv_buf.as<__nv_bfloat16>(), false);
            } else if (use_mma_16) {
                mma_small_m_bf16_kernel<1, 4, 1, false><<<dim3(QKV_DIM / 8, 1), 128, 0, stream>>>(
                    normed_buf.as<__nv_bfloat16>(), lw.qkv_proj.as<__nv_bfloat16>(), qkv_buf.ptr, B, QKV_DIM, H);
                check_cuda(cudaGetLastError(), "mma_qkv");
            } else {
                run_gemm(B, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv_proj.as<__nv_bfloat16>(), qkv_buf.as<__nv_bfloat16>(), false);
            }

            // 2. Fused QK-Norm + RoPE + KV-Scatter + GQA PagedAttention
            uint32_t* attn_amax_ptr = (use_fp8_fast_amax && use_fused_gqa_d128) ? (amax_base + l) : nullptr;
            if (use_fused_gqa_d128) {
                dim3 gqa_grid(B, NKV);
                const bool bs16 = (block_size == 16);
                if (B <= 16) {
                    if (gqa_ratio == 2) {
                        if (bs16) fused_rope_gqa_decode_d128_kernel<16, 2, 4><<<gqa_grid, 256, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                        else fused_rope_gqa_decode_d128_kernel<16, 2, 0><<<gqa_grid, 256, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    } else if (gqa_ratio == 1) {
                        fused_rope_gqa_decode_d128_kernel<16, 1, 0><<<gqa_grid, 256, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    } else {
                        fused_rope_gqa_decode_d128_kernel<16, 4, 0><<<gqa_grid, 256, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    }
                } else {
                    if (gqa_ratio == 2) {
                        if (bs16) fused_rope_gqa_decode_d128_kernel<8, 2, 4><<<gqa_grid, 128, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                        else fused_rope_gqa_decode_d128_kernel<8, 2, 0><<<gqa_grid, 128, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    } else if (gqa_ratio == 1) {
                        fused_rope_gqa_decode_d128_kernel<8, 1, 0><<<gqa_grid, 128, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    } else {
                        fused_rope_gqa_decode_d128_kernel<8, 4, 0><<<gqa_grid, 128, 0, stream>>>(
                            qkv_buf.as<__nv_bfloat16>(), lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                            cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                            p_positions, p_slot_mapping, p_context_lens, p_block_tables,
                            k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                            attn_out_buf.as<__nv_bfloat16>(), NH, NKV, static_cast<int>(block_size), graph_max_blocks, cfg.rms_norm_eps, attn_amax_ptr);
                    }
                }
                check_cuda(cudaGetLastError(), "fused_rope_gqa_decode_d128_kernel");
            } else {
                dim3 qk_grid(B, NH + NKV);
                fused_qkv_norm_rope_cache_kernel<<<qk_grid, 32, 0, stream>>>(
                    qkv_buf.as<__nv_bfloat16>(), q_buf.as<__nv_bfloat16>(),
                    lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                    cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                    p_positions, p_slot_mapping,
                    k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                    NH, NKV, D, static_cast<int>(block_size), cfg.rms_norm_eps);
                check_cuda(cudaGetLastError(), "fused_qkv_norm_rope_cache_kernel");

                dim3 attn_grid(B, NH);
                if (D == 128) {
                    paged_attention_d128_kernel<<<attn_grid, 128, 0, stream>>>(
                        q_buf.as<__nv_bfloat16>(), k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                        d_decode_query_starts.as<uint32_t>(), p_context_lens, p_block_tables,
                        attn_out_buf.as<__nv_bfloat16>(), B, NH, NKV, static_cast<int>(block_size), graph_max_blocks);
                } else {
                    paged_attention_generic_kernel<<<attn_grid, 128, 0, stream>>>(
                        q_buf.as<__nv_bfloat16>(), k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                        d_decode_query_starts.as<uint32_t>(), p_context_lens, p_block_tables,
                        attn_out_buf.as<__nv_bfloat16>(), B, NH, NKV, D, static_cast<int>(block_size), graph_max_blocks);
                }
                check_cuda(cudaGetLastError(), "paged_attention_kernel");
            }

            // 3. O-proj + Residual Add + Post-Attention RMSNorm
            if (fp8) {
                if (attn_amax_ptr != nullptr) {
                    int active_v = (B * Q_DIM) >> 3;
                    int padded_v = (B_pad * Q_DIM) >> 3;
                    quantize_from_amax_fp8_kernel<<<(padded_v + 255) / 256, 256, 0, stream>>>(
                        attn_out_buf.as<__nv_bfloat16>(), attn_amax_ptr, act_fp8_buf.as<uint8_t>(),
                        d_act_scale.as<float>(), active_v, padded_v);
                    check_cuda(cudaGetLastError(), "quantize_from_amax_fp8_kernel(attn)");
                    run_cublas_fp8_prequant(B_pad, H, Q_DIM, lw.o_fp8, hidden_buf.as<__nv_bfloat16>(), true);
                } else {
                    run_fp8_linear(B, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o_fp8, hidden_buf.as<__nv_bfloat16>(), true);
                }
                if (use_fp8_fused_norm) {
                    rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                        hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(),
                        act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
                    check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(post_attn)");
                } else {
                    launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
                }
            } else if (use_mma_16) {
                mma_small_m_bf16_kernel<1, 4, SPLIT_K_GRID, true><<<dim3(H / 8, SPLIT_K_GRID), 128, 0, stream>>>(
                    attn_out_buf.as<__nv_bfloat16>(), lw.o_proj.as<__nv_bfloat16>(), splitk_buf.ptr, B, H, Q_DIM);
                check_cuda(cudaGetLastError(), "mma_o_proj");

                fused_splitk_add_rmsnorm_kernel<SPLIT_K_GRID><<<B, 128, 0, stream>>>(
                    splitk_buf.as<float>(), hidden_buf.as<__nv_bfloat16>(),
                    lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(),
                    B, H, cfg.rms_norm_eps);
                check_cuda(cudaGetLastError(), "fused_splitk_add_rmsnorm(post_attn)");
            } else {
                run_gemm(B, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);
                launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), B);
            }

            // 4. Gate+Up GEMM + SiLU*Up
            if (use_fp8_gemv_mlp) {
                int blocks = (I + 3) >> 2;
                if (B == 1) fused_gate_up_silu_fp8_vec16_kernel<1><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_fp8.data.as<uint8_t>(), lw.gate_up_fp8.scale.as<float>(), mlp_act_buf.as<__nv_bfloat16>(), I, H);
                else        fused_gate_up_silu_fp8_vec16_kernel<2><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_fp8.data.as<uint8_t>(), lw.gate_up_fp8.scale.as<float>(), mlp_act_buf.as<__nv_bfloat16>(), I, H);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_fp8_vec16_kernel");
            } else if (fp8) {
                if (use_fp8_fused_norm) {
                    run_cublas_fp8_prequant(B_pad, 2 * I, H, lw.gate_up_fp8, gate_up_buf.as<__nv_bfloat16>(), false);
                } else {
                    run_fp8_linear(B, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up_fp8, gate_up_buf.as<__nv_bfloat16>(), false);
                }
                uint32_t* silu_amax_ptr = use_fp8_fast_amax ? (amax_base + cfg.num_hidden_layers + l) : nullptr;
                int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
                dim3 silu_grid(B, (silu_work + 255) / 256);
                fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(
                    gate_up_buf.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I, silu_amax_ptr);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel(fp8)");
                if (silu_amax_ptr != nullptr) {
                    int active_v = (B * I) >> 3;
                    int padded_v = (B_pad * I) >> 3;
                    quantize_from_amax_fp8_kernel<<<(padded_v + 255) / 256, 256, 0, stream>>>(
                        mlp_act_buf.as<__nv_bfloat16>(), silu_amax_ptr, act_fp8_buf.as<uint8_t>(),
                        d_act_scale.as<float>(), active_v, padded_v);
                    check_cuda(cudaGetLastError(), "quantize_from_amax_fp8_kernel(mlp)");
                }
            } else if (use_fused_mlp_32) {
                if (B <= 16) {
                    fused_gate_up_silu_mma_kernel<1, 4><<<I / 8, 128, 0, stream>>>(
                        normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I, H);
                } else {
                    fused_gate_up_silu_mma_kernel<2, 4><<<I / 8, 128, 0, stream>>>(
                        normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I, H);
                }
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_mma_kernel");
            } else if (use_gemv_decode) {
                int blocks = (I + 3) >> 2;
                switch (B) {
                    case 1: fused_gate_up_silu_gemv_kernel<1><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 2: fused_gate_up_silu_gemv_kernel<2><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 3: fused_gate_up_silu_gemv_kernel<3><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                    case 4: fused_gate_up_silu_gemv_kernel<4><<<blocks, 128, 0, stream>>>(normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), I, H); break;
                }
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_gemv_kernel");
            } else {
                run_gemm(B, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), gate_up_buf.as<__nv_bfloat16>(), false);
                int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
                dim3 silu_grid(B, (silu_work + 255) / 256);
                fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(gate_up_buf.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), B, I);
                check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel");
            }

            // 5. Down-proj + Residual Add + Next Layer Input RMSNorm (or Final Norm on last layer!)
            const __nv_bfloat16* next_norm_w = (l + 1 < cfg.num_hidden_layers)
                ? layers[l + 1].input_layernorm.as<__nv_bfloat16>()
                : final_norm.as<__nv_bfloat16>();
            __nv_bfloat16* next_norm_out = (l + 1 < cfg.num_hidden_layers)
                ? normed_buf.as<__nv_bfloat16>()
                : sample_hidden_buf.as<__nv_bfloat16>();

            if (fp8) {
                if (use_fp8_fast_amax) {
                    run_cublas_fp8_prequant(B_pad, H, I, lw.down_fp8, hidden_buf.as<__nv_bfloat16>(), true);
                } else {
                    run_fp8_linear(B, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down_fp8, hidden_buf.as<__nv_bfloat16>(), true);
                }
                if (use_fp8_fused_norm) {
                    rmsnorm_quant_fp8_h1024_kernel<<<1, B * 32, 0, stream>>>(
                        hidden_buf.as<__nv_bfloat16>(), next_norm_w,
                        act_fp8_buf.as<uint8_t>(), d_act_scale.as<float>(), B, B_pad, cfg.rms_norm_eps);
                    check_cuda(cudaGetLastError(), "rmsnorm_quant_fp8_h1024_kernel(next_in)");
                } else {
                    launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), next_norm_w, next_norm_out, B);
                }
            } else if (use_mma_16) {
                mma_small_m_bf16_kernel<1, 4, SPLIT_K_GRID, true><<<dim3(H / 8, SPLIT_K_GRID), 128, 0, stream>>>(
                    mlp_act_buf.as<__nv_bfloat16>(), lw.down_proj.as<__nv_bfloat16>(), splitk_buf.ptr, B, H, I);
                check_cuda(cudaGetLastError(), "mma_down_proj");

                fused_splitk_add_rmsnorm_kernel<SPLIT_K_GRID><<<B, 128, 0, stream>>>(
                    splitk_buf.as<float>(), hidden_buf.as<__nv_bfloat16>(),
                    next_norm_w, next_norm_out, B, H, cfg.rms_norm_eps);
                check_cuda(cudaGetLastError(), "fused_splitk_add_rmsnorm(next_in)");
            } else {
                run_gemm(B, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);
                launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), next_norm_w, next_norm_out, B);
            }
        }

        // 6. LM Head + Argmax
        if (use_fp8_fused_norm) {
            run_cublas_fp8_prequant(B_pad, V, H, lm_head_fp8, logits_buf.as<__nv_bfloat16>(), false);
        } else if (fp8) {
            run_fp8_linear(B, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head_fp8, logits_buf.as<__nv_bfloat16>(), false);
        } else {
            run_cublas_gemm(B, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head_ptr, logits_buf.as<__nv_bfloat16>(), false);
        }

        if (do_gpu_argmax) {
            argmax_bf16_kernel<<<B, 256, 0, stream>>>(
                logits_buf.as<__nv_bfloat16>(), out_tokens_dev.as<uint32_t>(), B, V);
            check_cuda(cudaGetLastError(), "argmax_bf16_kernel");
        }
    }

    // General Forward for Prefill, Chunked Prefill, Mixed Batches, or Non-Greedy Sampling.
    void launch_general_forward(int T, int num_seqs, int max_blocks_stride, int NS, bool do_gpu_argmax) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int NH = static_cast<int>(cfg.num_attention_heads);
        const int NKV = static_cast<int>(cfg.num_key_value_heads);
        const int D = static_cast<int>(cfg.head_dim);
        const int Q_DIM = NH * D;
        const int KV_DIM = NKV * D;
        const int QKV_DIM = Q_DIM + 2 * KV_DIM;
        const int V = static_cast<int>(cfg.vocab_size);

        const bool fp8 = (cfg.use_fp8 != 0);

        embedding_lookup_kernel<<<T, 256, 0, stream>>>(
            embed_tokens.as<__nv_bfloat16>(), d_token_ids.as<uint32_t>(), hidden_buf.as<__nv_bfloat16>(), T, H);
        check_cuda(cudaGetLastError(), "embedding_lookup_kernel");

        for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
            const CudaLayerWeights& lw = layers[l];

            launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.input_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), T);

            if (fp8) run_fp8_linear(T, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv_fp8, qkv_buf.as<__nv_bfloat16>(), false);
            else     run_gemm(T, QKV_DIM, H, normed_buf.as<__nv_bfloat16>(), lw.qkv_proj.as<__nv_bfloat16>(), qkv_buf.as<__nv_bfloat16>(), false);

            dim3 qk_grid(T, NH + NKV);
            fused_qkv_norm_rope_cache_kernel<<<qk_grid, 32, 0, stream>>>(
                qkv_buf.as<__nv_bfloat16>(), q_buf.as<__nv_bfloat16>(),
                lw.q_norm.as<__nv_bfloat16>(), lw.k_norm.as<__nv_bfloat16>(),
                cos_cache.as<__nv_bfloat16>(), sin_cache.as<__nv_bfloat16>(),
                d_positions.as<uint32_t>(), d_slot_mapping.as<int32_t>(),
                k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                NH, NKV, D, static_cast<int>(block_size), cfg.rms_norm_eps);
            check_cuda(cudaGetLastError(), "fused_qkv_norm_rope_cache_kernel");

            dim3 attn_grid(T, NH);
            if (D == 128) {
                paged_attention_d128_kernel<<<attn_grid, 128, 0, stream>>>(
                    q_buf.as<__nv_bfloat16>(), k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                    d_query_starts.as<uint32_t>(), d_context_lens.as<uint32_t>(), d_block_tables.as<int32_t>(),
                    attn_out_buf.as<__nv_bfloat16>(), num_seqs, NH, NKV, static_cast<int>(block_size), max_blocks_stride);
            } else {
                paged_attention_generic_kernel<<<attn_grid, 128, 0, stream>>>(
                    q_buf.as<__nv_bfloat16>(), k_cache[l].as<__nv_bfloat16>(), v_cache[l].as<__nv_bfloat16>(),
                    d_query_starts.as<uint32_t>(), d_context_lens.as<uint32_t>(), d_block_tables.as<int32_t>(),
                    attn_out_buf.as<__nv_bfloat16>(), num_seqs, NH, NKV, D, static_cast<int>(block_size), max_blocks_stride);
            }
            check_cuda(cudaGetLastError(), "paged_attention_kernel");

            if (fp8) run_fp8_linear(T, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o_fp8, hidden_buf.as<__nv_bfloat16>(), true);
            else     run_gemm(T, H, Q_DIM, attn_out_buf.as<__nv_bfloat16>(), lw.o_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);

            launch_rmsnorm(hidden_buf.as<__nv_bfloat16>(), lw.post_attention_layernorm.as<__nv_bfloat16>(), normed_buf.as<__nv_bfloat16>(), T);

            if (fp8) run_fp8_linear(T, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up_fp8, gate_up_buf.as<__nv_bfloat16>(), false);
            else     run_gemm(T, 2 * I, H, normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), gate_up_buf.as<__nv_bfloat16>(), false);

            int silu_work = ((I & 7) == 0) ? (I >> 3) : I;
            dim3 silu_grid(T, (silu_work + 255) / 256);
            fused_gate_up_silu_kernel<<<silu_grid, 256, 0, stream>>>(
                gate_up_buf.as<__nv_bfloat16>(), mlp_act_buf.as<__nv_bfloat16>(), T, I);
            check_cuda(cudaGetLastError(), "fused_gate_up_silu_kernel");

            if (fp8) run_fp8_linear(T, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down_fp8, hidden_buf.as<__nv_bfloat16>(), true);
            else     run_gemm(T, H, I, mlp_act_buf.as<__nv_bfloat16>(), lw.down_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>(), true);
        }

        if (NS <= 0) return;

        gather_rmsnorm_kernel<<<NS, 256, 0, stream>>>(
            hidden_buf.as<__nv_bfloat16>(), d_sample_indices.as<uint32_t>(),
            final_norm.as<__nv_bfloat16>(), sample_hidden_buf.as<__nv_bfloat16>(),
            NS, H, cfg.rms_norm_eps);
        check_cuda(cudaGetLastError(), "gather_rmsnorm_kernel");

        if (fp8) run_fp8_linear(NS, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head_fp8, logits_buf.as<__nv_bfloat16>(), false);
        else     run_cublas_gemm(NS, V, H, sample_hidden_buf.as<__nv_bfloat16>(), lm_head_ptr, logits_buf.as<__nv_bfloat16>(), false);

        if (do_gpu_argmax) {
            argmax_bf16_kernel<<<NS, 256, 0, stream>>>(
                logits_buf.as<__nv_bfloat16>(), out_tokens_dev.as<uint32_t>(), NS, V);
            check_cuda(cudaGetLastError(), "argmax_bf16_kernel");
        }
    }

    void capture_decode_graph(int B, bool tune_lm_head) {
        if (decode_graphs.find(B) != decode_graphs.end()) return;
        const int H = static_cast<int>(cfg.hidden_size);
        const int V = static_cast<int>(cfg.vocab_size);

        if (cfg.use_fp8 == 0) {
            if (tune_lm_head) {
                (void)get_or_create_plan(B, V, H, false, sample_hidden_buf.as<__nv_bfloat16>(), lm_head_ptr, logits_buf.as<__nv_bfloat16>());
            } else {
                (void)get_or_create_plan(B, V, H, false);
            }
            prewarm_decode_plans(B, false, tune_lm_head);
        } else if (B >= 3 && !layers.empty()) {
            const int I = static_cast<int>(cfg.intermediate_size);
            const int Q_DIM = static_cast<int>(cfg.num_attention_heads * cfg.head_dim);
            const int KV_DIM = static_cast<int>(cfg.num_key_value_heads * cfg.head_dim);
            const int QKV_DIM = Q_DIM + 2 * KV_DIM;
            const int B_pad = (B + 15) & ~15;
            if ((H & 15) == 0 && (I & 15) == 0 && (Q_DIM & 15) == 0 && (QKV_DIM & 15) == 0 && (V & 15) == 0) {
                const CudaLayerWeights& lw = layers[0];
                const uint8_t* tx = act_fp8_buf.as<uint8_t>();
                // All B in 3..16 share M_pad=16; B in 17..32 share M_pad=32 -> auto-tunes ONLY twice total!
                (void)get_or_create_fp8_plan(B_pad, QKV_DIM, H, false, tx, &lw.qkv_fp8, qkv_buf.as<__nv_bfloat16>());
                (void)get_or_create_fp8_plan(B_pad, H, Q_DIM, true, tx, &lw.o_fp8, hidden_buf.as<__nv_bfloat16>());
                (void)get_or_create_fp8_plan(B_pad, 2 * I, H, false, tx, &lw.gate_up_fp8, gate_up_buf.as<__nv_bfloat16>());
                (void)get_or_create_fp8_plan(B_pad, H, I, true, tx, &lw.down_fp8, hidden_buf.as<__nv_bfloat16>());
                (void)get_or_create_fp8_plan(B_pad, V, H, false, tx, &lm_head_fp8, logits_buf.as<__nv_bfloat16>());
            }
        }

        DecodeGraphEntry entry;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
        try {
            launch_decode_forward(B, true);
        } catch (...) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(stream, &discarded);
            if (discarded) cudaGraphDestroy(discarded);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &entry.graph), "EndCapture");
        check_cuda(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0), "GraphInstantiate");
        decode_graphs.emplace(B, std::move(entry));
    }

    void prewarm_decode_plans(int B, bool include_lm_head = true, bool tune_layer_gemms = false) {
        const int H = static_cast<int>(cfg.hidden_size);
        const int I = static_cast<int>(cfg.intermediate_size);
        const int Q_DIM = static_cast<int>(cfg.num_attention_heads * cfg.head_dim);
        const int KV_DIM = static_cast<int>(cfg.num_key_value_heads * cfg.head_dim);
        const int QKV_DIM = Q_DIM + 2 * KV_DIM;
        const int V = static_cast<int>(cfg.vocab_size);

        if (include_lm_head) {
            (void)get_or_create_plan(B, V, H, false);
        }

        const bool use_mma_16 = (B >= 5 && B <= 16)
            && ((H & 31) == 0) && ((I & 31) == 0) && ((Q_DIM & 31) == 0) && ((QKV_DIM & 7) == 0);
        const bool use_fused_mlp_32 = (B >= 5 && B <= GRAPH_MAX_BATCH)
            && ((H & 31) == 0) && ((I & 7) == 0);
        const bool use_gemv = (B >= 1 && B <= 4) && ((H & 7) == 0) && ((I & 7) == 0) && ((Q_DIM & 7) == 0);
        if (!use_mma_16 && !use_gemv && !layers.empty()) {
            const CudaLayerWeights& lw = layers[0];
            if (tune_layer_gemms) {
                (void)get_or_create_plan(B, QKV_DIM, H, false, normed_buf.as<__nv_bfloat16>(), lw.qkv_proj.as<__nv_bfloat16>(), qkv_buf.as<__nv_bfloat16>());
                (void)get_or_create_plan(B, H, Q_DIM, true, attn_out_buf.as<__nv_bfloat16>(), lw.o_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>());
                (void)get_or_create_plan(B, H, I, true, mlp_act_buf.as<__nv_bfloat16>(), lw.down_proj.as<__nv_bfloat16>(), hidden_buf.as<__nv_bfloat16>());
                if (!use_fused_mlp_32) {
                    (void)get_or_create_plan(B, 2 * I, H, false, normed_buf.as<__nv_bfloat16>(), lw.gate_up_proj.as<__nv_bfloat16>(), gate_up_buf.as<__nv_bfloat16>());
                }
            } else {
                (void)get_or_create_plan(B, QKV_DIM, H, false);
                (void)get_or_create_plan(B, H, Q_DIM, true);
                (void)get_or_create_plan(B, H, I, true);
                if (!use_fused_mlp_32) {
                    (void)get_or_create_plan(B, 2 * I, H, false);
                }
            }
        }
    }

    void finalize(uint32_t n_blocks, uint32_t blk_size) {
        if (n_blocks == 0 || blk_size == 0) {
            throw std::runtime_error("num_kv_blocks and block_size must be > 0");
        }
        if (cfg.head_dim == 0 || cfg.head_dim > 512 || (cfg.head_dim & 1U) != 0) {
            throw std::runtime_error("unsupported head_dim for CUDA backend: " + std::to_string(cfg.head_dim));
        }
        uint64_t total_slots_u64 = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(blk_size);
        if (total_slots_u64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("num_kv_blocks * block_size exceeds INT32_MAX");
        }
        num_kv_blocks = n_blocks;
        block_size = blk_size;
        total_kv_slots = static_cast<int64_t>(total_slots_u64);
        graph_max_blocks = static_cast<int>((cfg.max_seq_len + blk_size - 1) / blk_size);

        const int64_t V = cfg.vocab_size;
        const int64_t H = cfg.hidden_size;
        const int64_t I = cfg.intermediate_size;
        const int64_t Q_DIM = static_cast<int64_t>(cfg.num_attention_heads) * cfg.head_dim;
        const int64_t KV_DIM = static_cast<int64_t>(cfg.num_key_value_heads) * cfg.head_dim;
        const int64_t D = cfg.head_dim;

        embed_tokens = take_weight("model.embed_tokens.weight", {V, H});
        final_norm = take_weight("model.norm.weight", {H});

        auto lm_it = raw_weights.find("lm_head.weight");
        if (lm_it != raw_weights.end()) {
            lm_head_owned = take_weight("lm_head.weight", {V, H});
            lm_head_ptr = lm_head_owned.as<__nv_bfloat16>();
        } else if (cfg.tie_word_embeddings) {
            lm_head_ptr = embed_tokens.as<__nv_bfloat16>();
        } else {
            throw std::runtime_error("missing lm_head.weight and tie_word_embeddings is false");
        }

        const bool fp8 = (cfg.use_fp8 != 0);
        if (fp8) {
            lm_head_fp8 = quantize_to_fp8(lm_head_ptr, static_cast<int>(V), static_cast<int>(H));
            check_cuda(cudaStreamSynchronize(stream), "sync fp8 lm_head quant");
            lm_head_owned.reset();
            lm_head_ptr = nullptr;
        }

        layers.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            CudaLayerWeights& lw = layers[i];
            lw.input_layernorm = take_weight(p + "input_layernorm.weight", {H});
            DeviceBuf q_w = take_weight(p + "self_attn.q_proj.weight", {Q_DIM, H});
            DeviceBuf k_w = take_weight(p + "self_attn.k_proj.weight", {KV_DIM, H});
            DeviceBuf v_w = take_weight(p + "self_attn.v_proj.weight", {KV_DIM, H});
            DeviceBuf qkv_bf16 = concat_weights_3(q_w, k_w, v_w);

            DeviceBuf o_bf16 = take_weight(p + "self_attn.o_proj.weight", {H, Q_DIM});
            lw.q_norm = take_weight(p + "self_attn.q_norm.weight", {D});
            lw.k_norm = take_weight(p + "self_attn.k_norm.weight", {D});
            lw.post_attention_layernorm = take_weight(p + "post_attention_layernorm.weight", {H});

            DeviceBuf gate_w = take_weight(p + "mlp.gate_proj.weight", {I, H});
            DeviceBuf up_w = take_weight(p + "mlp.up_proj.weight", {I, H});
            DeviceBuf gu_bf16 = concat_weights_2(gate_w, up_w);

            DeviceBuf down_bf16 = take_weight(p + "mlp.down_proj.weight", {H, I});

            if (fp8) {
                lw.qkv_fp8 = quantize_to_fp8(qkv_bf16.as<__nv_bfloat16>(), static_cast<int>(Q_DIM + 2 * KV_DIM), static_cast<int>(H));
                lw.o_fp8 = quantize_to_fp8(o_bf16.as<__nv_bfloat16>(), static_cast<int>(H), static_cast<int>(Q_DIM));
                lw.gate_up_fp8 = quantize_to_fp8(gu_bf16.as<__nv_bfloat16>(), static_cast<int>(2 * I), static_cast<int>(H));
                lw.down_fp8 = quantize_to_fp8(down_bf16.as<__nv_bfloat16>(), static_cast<int>(H), static_cast<int>(I));
            } else {
                lw.qkv_proj = std::move(qkv_bf16);
                lw.o_proj = std::move(o_bf16);
                lw.gate_up_proj = std::move(gu_bf16);
                lw.down_proj = std::move(down_bf16);
            }
            check_cuda(cudaStreamSynchronize(stream), "sync layer weights");
        }
        raw_weights.clear();

        size_t half = cfg.head_dim / 2;
        size_t rope_elems = static_cast<size_t>(cfg.max_seq_len) * half;
        std::vector<double> inv_freq(half);
        for (size_t j = 0; j < half; ++j) {
            inv_freq[j] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * j) / static_cast<double>(cfg.head_dim));
        }
        std::vector<__nv_bfloat16> host_cos(rope_elems);
        std::vector<__nv_bfloat16> host_sin(rope_elems);
        for (uint32_t pos = 0; pos < cfg.max_seq_len; ++pos) {
            for (size_t j = 0; j < half; ++j) {
                float angle = static_cast<float>(static_cast<double>(pos) * inv_freq[j]);
                host_cos[static_cast<size_t>(pos) * half + j] = __float2bfloat16(std::cos(angle));
                host_sin[static_cast<size_t>(pos) * half + j] = __float2bfloat16(std::sin(angle));
            }
        }
        cos_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        sin_cache.ensure(rope_elems * sizeof(__nv_bfloat16));
        check_cuda(cudaMemcpy(cos_cache.ptr, host_cos.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload cos");
        check_cuda(cudaMemcpy(sin_cache.ptr, host_sin.data(), rope_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice), "upload sin");

        size_t layer_kv_bytes = static_cast<size_t>(num_kv_blocks)
            * static_cast<size_t>(cfg.num_key_value_heads)
            * static_cast<size_t>(block_size)
            * static_cast<size_t>(cfg.head_dim)
            * sizeof(__nv_bfloat16);
        k_cache.resize(cfg.num_hidden_layers);
        v_cache.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            k_cache[i].ensure(layer_kv_bytes);
            v_cache[i].ensure(layer_kv_bytes);
        }

        cublas_workspace.ensure(WORKSPACE_BYTES);
        ensure_scratchpads(1024, GRAPH_MAX_BATCH, GRAPH_MAX_BATCH, static_cast<size_t>(GRAPH_MAX_BATCH) * graph_max_blocks);
        if (fp8) {
            float one = 1.0f;
            check_cuda(cudaMemcpy(d_act_scale.ptr, &one, sizeof(float), cudaMemcpyHostToDevice), "init act_scale");
            check_cuda(cudaMemsetAsync(act_fp8_buf.ptr, 0, act_fp8_buf.bytes, stream), "zero act_fp8");
        }
        // Initialize immutable [0, 1, ..., GRAPH_MAX_BATCH] query_starts for decode fallback attention.
        std::vector<uint32_t> host_dec_qs(GRAPH_MAX_BATCH + 1);
        std::iota(host_dec_qs.begin(), host_dec_qs.end(), 0u);
        d_decode_query_starts.ensure(host_dec_qs.size() * sizeof(uint32_t));
        check_cuda(cudaMemcpy(d_decode_query_starts.ptr, host_dec_qs.data(), host_dec_qs.size() * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload decode_qs");

        // Zero-initialize packed metadata and pre-capture Decode CUDA Graphs for B=1..GRAPH_MAX_BATCH
        // so live inference NEVER incurs graph-capture or cuBLASLt plan-creation stalls!
        check_cuda(cudaMemsetAsync(d_meta_packed.ptr, 0, d_meta_packed.bytes, stream), "zero meta_packed");
        check_cuda(cudaMemsetAsync(sample_hidden_buf.ptr, 0, sample_hidden_buf.bytes, stream), "zero sample_hidden");
        check_cuda(cudaStreamSynchronize(stream), "sync zero scratchpads");
        for (int b = 1; b <= GRAPH_MAX_BATCH; ++b) {
            bool tune_lm = (b == 1 || b == 8 || b == 16 || b == 32);
            capture_decode_graph(b, tune_lm);
        }
        finalized = true;
    }

    uint32_t sample_non_greedy_host(const __nv_bfloat16* host_logits, uint64_t seq_id, const PerfuseCudaSamplingParams& sp) {
        size_t V = cfg.vocab_size;
        std::vector<float> logits(V);
        float max_logit = -INFINITY;
        for (size_t i = 0; i < V; ++i) {
            float v = __bfloat162float(host_logits[i]);
            logits[i] = v;
            if (v > max_logit) max_logit = v;
        }

        std::vector<uint32_t> idxs;
        if (sp.top_k > 0 && sp.top_k < V) {
            std::vector<float> copy_logits = logits;
            size_t kth = sp.top_k - 1;
            std::nth_element(copy_logits.begin(), copy_logits.begin() + kth, copy_logits.end(), std::greater<float>());
            float threshold = copy_logits[kth];
            idxs.reserve(sp.top_k + 8);
            for (size_t i = 0; i < V; ++i) {
                if (logits[i] >= threshold) {
                    idxs.push_back(static_cast<uint32_t>(i));
                }
            }
        } else {
            idxs.resize(V);
            std::iota(idxs.begin(), idxs.end(), 0u);
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            std::sort(idxs.begin(), idxs.end(),
                [&](uint32_t a, uint32_t b) { return logits[a] > logits[b]; });
        }

        double temp = static_cast<double>(sp.temperature);
        double sum = 0.0;
        std::vector<double> w(idxs.size());
        for (size_t i = 0; i < idxs.size(); ++i) {
            double diff = static_cast<double>(logits[idxs[i]] - max_logit) / temp;
            double e = std::exp(diff);
            w[i] = e;
            sum += e;
        }

        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            double cum = 0.0;
            size_t cut = idxs.size();
            for (size_t i = 0; i < idxs.size(); ++i) {
                double p = w[i] / sum;
                if (i > 0 && cum >= static_cast<double>(sp.top_p)) {
                    cut = i;
                    break;
                }
                cum += p;
            }
            idxs.resize(cut);
            w.resize(cut);
        }

        std::mt19937_64* gen = nullptr;
        std::mt19937_64 local_gen;
        if (sp.seed != 0) {
            auto it = seq_rngs.find(seq_id);
            if (it == seq_rngs.end()) {
                it = seq_rngs.emplace(seq_id, std::mt19937_64(sp.seed)).first;
            }
            gen = &it->second;
        } else {
            std::random_device rd;
            local_gen.seed(rd());
            gen = &local_gen;
        }

        std::discrete_distribution<size_t> dist(w.begin(), w.end());
        return idxs[dist(*gen)];
    }

    void execute_step(
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
        const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
        const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
        uint32_t* out_tokens_ptr, size_t out_tokens_len
    ) {
        if (!finalized) throw std::runtime_error("model is not finalized");
        if (token_ids_len == 0) throw std::runtime_error("token_ids_len must be > 0");
        if (positions_len != token_ids_len || slot_mapping_len != token_ids_len) {
            throw std::runtime_error("positions/slot_mapping length mismatch");
        }
        if (query_starts_len < 2 || context_lens_len != query_starts_len - 1) {
            throw std::runtime_error("invalid query_starts or context_lens");
        }
        const size_t num_seqs = context_lens_len;
        if (query_starts_ptr[0] != 0 || query_starts_ptr[num_seqs] != token_ids_len) {
            throw std::runtime_error("query_starts must begin at 0 and end at token_ids_len");
        }
        if (block_tables_len != num_seqs * static_cast<size_t>(max_blocks_per_seq)) {
            throw std::runtime_error("block_tables length mismatch");
        }
        if (sample_seq_ids_len != sample_token_indices_len ||
            sampling_len != sample_token_indices_len ||
            out_tokens_len != sample_token_indices_len) {
            throw std::runtime_error("sampling arrays length mismatch");
        }

        for (size_t i = 0; i < token_ids_len; ++i) {
            if (token_ids_ptr[i] >= cfg.vocab_size) {
                throw std::runtime_error("token id out of range: " + std::to_string(token_ids_ptr[i]));
            }
            if (positions_ptr[i] >= cfg.max_seq_len) {
                throw std::runtime_error("position out of range: " + std::to_string(positions_ptr[i]));
            }
            if (slot_mapping_ptr[i] < 0 || static_cast<int64_t>(slot_mapping_ptr[i]) >= total_kv_slots) {
                throw std::runtime_error("kv slot out of range: " + std::to_string(slot_mapping_ptr[i]));
            }
        }
        bool is_canonical_decode = (token_ids_len == num_seqs)
            && (sample_token_indices_len == num_seqs)
            && (num_seqs <= static_cast<size_t>(GRAPH_MAX_BATCH))
            && (static_cast<int>(max_blocks_per_seq) <= graph_max_blocks);

        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            if (qe <= qs || qe > token_ids_len) {
                throw std::runtime_error("invalid query_starts range");
            }
            uint32_t ctx_len = context_lens_ptr[s];
            if (ctx_len < q_len || ctx_len > cfg.max_seq_len) {
                throw std::runtime_error("invalid context_len");
            }
            uint32_t needed_blocks = (ctx_len + block_size - 1) / block_size;
            if (needed_blocks > max_blocks_per_seq) {
                throw std::runtime_error("block table too small for context_len");
            }
            const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
            for (uint32_t b = 0; b < needed_blocks; ++b) {
                if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= num_kv_blocks) {
                    throw std::runtime_error("invalid physical block id");
                }
            }
            if (is_canonical_decode) {
                if (qs != s || qe != s + 1 || sample_token_indices_ptr[s] != s || positions_ptr[s] + 1 != ctx_len) {
                    is_canonical_decode = false;
                } else {
                    uint32_t p = positions_ptr[s];
                    int32_t expected_slot = row[p / block_size] * static_cast<int32_t>(block_size) + static_cast<int32_t>(p % block_size);
                    if (slot_mapping_ptr[s] != expected_slot) {
                        is_canonical_decode = false;
                    }
                }
            }
        }
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sample_token_indices_ptr[i] >= token_ids_len) {
                throw std::runtime_error("sample_token_index out of range");
            }
        }

        bool all_greedy = true;
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sampling_ptr[i].temperature > 0.0f) {
                all_greedy = false;
                break;
            }
        }

        // Fast Path: Zero-launch-overhead CUDA Graph Replay with Single Packed H2D DMA!
        if (is_canonical_decode && all_greedy) {
            const int B = static_cast<int>(num_seqs);
            const size_t bt_stride = static_cast<size_t>(graph_max_blocks);
            ensure_scratchpads(static_cast<size_t>(B), static_cast<size_t>(B), static_cast<size_t>(B), static_cast<size_t>(B) * bt_stride);

            // Pack all decode metadata into ONE contiguous pinned host buffer -> ONE cudaMemcpyAsync!
            uint32_t* hp = h_meta_packed.as<uint32_t>();
            std::memcpy(hp, token_ids_ptr, static_cast<size_t>(B) * sizeof(uint32_t));
            std::memcpy(hp + B, positions_ptr, static_cast<size_t>(B) * sizeof(uint32_t));
            std::memcpy(hp + 2 * B, slot_mapping_ptr, static_cast<size_t>(B) * sizeof(int32_t));
            std::memcpy(hp + 3 * B, context_lens_ptr, static_cast<size_t>(B) * sizeof(uint32_t));

            int32_t* h_bt = reinterpret_cast<int32_t*>(hp + 4 * B);
            for (int s = 0; s < B; ++s) {
                if (max_blocks_per_seq > 0) {
                    std::memcpy(
                        h_bt + static_cast<size_t>(s) * bt_stride,
                        block_tables_ptr + static_cast<size_t>(s) * static_cast<size_t>(max_blocks_per_seq),
                        static_cast<size_t>(max_blocks_per_seq) * sizeof(int32_t)
                    );
                }
            }

            // Copy up through the last active block entry of the last sequence!
            size_t copy_ints = static_cast<size_t>(4 * B) + (B > 0 ? static_cast<size_t>(B - 1) * bt_stride + max_blocks_per_seq : 0);
            check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, h_meta_packed.ptr, copy_ints * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d meta_packed");

            auto it = decode_graphs.find(B);
            if (it == decode_graphs.end()) {
                capture_decode_graph(B, false);
                it = decode_graphs.find(B);
            }

            check_cuda(cudaGraphLaunch(it->second.exec, stream), "cudaGraphLaunch");
            check_cuda(cudaMemcpyAsync(h_out_tokens.ptr, out_tokens_dev.ptr, static_cast<size_t>(B) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h out");
            check_cuda(cudaStreamSynchronize(stream), "sync decode graph");
            std::memcpy(out_tokens_ptr, h_out_tokens.ptr, static_cast<size_t>(B) * sizeof(uint32_t));
            return;
        }

        // General path: Prefill, Chunked Prefill, Mixed Batches, or Non-Greedy Sampling.
        const size_t T = token_ids_len;
        const size_t NS = sample_token_indices_len;
        ensure_scratchpads(T, NS, num_seqs, block_tables_len);

        std::memcpy(h_token_ids.ptr, token_ids_ptr, T * sizeof(uint32_t));
        std::memcpy(h_positions.ptr, positions_ptr, T * sizeof(uint32_t));
        std::memcpy(h_slot_mapping.ptr, slot_mapping_ptr, T * sizeof(int32_t));
        std::memcpy(h_query_starts.ptr, query_starts_ptr, (num_seqs + 1) * sizeof(uint32_t));
        std::memcpy(h_context_lens.ptr, context_lens_ptr, num_seqs * sizeof(uint32_t));
        if (block_tables_len > 0) {
            std::memcpy(h_block_tables.ptr, block_tables_ptr, block_tables_len * sizeof(int32_t));
        }
        if (NS > 0) {
            std::memcpy(h_sample_indices.ptr, sample_token_indices_ptr, NS * sizeof(uint32_t));
        }

        check_cuda(cudaMemcpyAsync(d_token_ids.ptr, h_token_ids.ptr, T * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d tids");
        check_cuda(cudaMemcpyAsync(d_positions.ptr, h_positions.ptr, T * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d pos");
        check_cuda(cudaMemcpyAsync(d_slot_mapping.ptr, h_slot_mapping.ptr, T * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d slot");
        check_cuda(cudaMemcpyAsync(d_query_starts.ptr, h_query_starts.ptr, (num_seqs + 1) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d qs");
        check_cuda(cudaMemcpyAsync(d_context_lens.ptr, h_context_lens.ptr, num_seqs * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d ctx");
        if (block_tables_len > 0) {
            check_cuda(cudaMemcpyAsync(d_block_tables.ptr, h_block_tables.ptr, block_tables_len * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "h2d bt");
        }
        if (NS > 0) {
            check_cuda(cudaMemcpyAsync(d_sample_indices.ptr, h_sample_indices.ptr, NS * sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "h2d sidx");
        }

        launch_general_forward(static_cast<int>(T), static_cast<int>(num_seqs), static_cast<int>(max_blocks_per_seq), static_cast<int>(NS), all_greedy);

        if (NS == 0) {
            check_cuda(cudaStreamSynchronize(stream), "sync step(no sample)");
            return;
        }

        if (all_greedy) {
            check_cuda(cudaMemcpyAsync(h_out_tokens.ptr, out_tokens_dev.ptr, NS * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "d2h out");
            check_cuda(cudaStreamSynchronize(stream), "sync greedy");
            std::memcpy(out_tokens_ptr, h_out_tokens.ptr, NS * sizeof(uint32_t));
        } else {
            const size_t V = cfg.vocab_size;
            std::vector<__nv_bfloat16> host_logits(NS * V);
            check_cuda(cudaMemcpyAsync(host_logits.data(), logits_buf.ptr, NS * V * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream), "d2h logits");
            check_cuda(cudaStreamSynchronize(stream), "sync non-greedy");
            for (size_t s = 0; s < NS; ++s) {
                if (sampling_ptr[s].temperature <= 0.0f) {
                    const __nv_bfloat16* row = host_logits.data() + s * V;
                    float best = -INFINITY;
                    uint32_t best_id = 0;
                    for (size_t i = 0; i < V; ++i) {
                        float v = __bfloat162float(row[i]);
                        if (v > best) { best = v; best_id = static_cast<uint32_t>(i); }
                    }
                    out_tokens_ptr[s] = best_id;
                } else {
                    out_tokens_ptr[s] = sample_non_greedy_host(host_logits.data() + s * V, sample_seq_ids_ptr[s], sampling_ptr[s]);
                }
            }
        }
    }
};

bool validate_config(const PerfuseCudaModelConfig* cfg) {
    if (!cfg) { set_error("null model config"); return false; }
    if (cfg->vocab_size == 0 || cfg->hidden_size == 0 || cfg->intermediate_size == 0 ||
        cfg->num_hidden_layers == 0 || cfg->num_attention_heads == 0 ||
        cfg->num_key_value_heads == 0 || cfg->head_dim == 0 || cfg->max_seq_len == 0) {
        set_error("model config dimensions must be > 0");
        return false;
    }
    if (cfg->num_attention_heads % cfg->num_key_value_heads != 0) {
        set_error("num_attention_heads must be divisible by num_key_value_heads");
        return false;
    }
    if ((cfg->head_dim & 1U) != 0 || cfg->head_dim > 512) {
        set_error("head_dim must be even and <= 512");
        return false;
    }
    if (cfg->rms_norm_eps <= 0.0f || cfg->rope_theta <= 0.0f) {
        set_error("rms_norm_eps and rope_theta must be > 0");
        return false;
    }
    return true;
}

} // namespace

extern "C" {

uint64_t perfuse_cuda_last_error(uint8_t* out_buf, size_t out_cap) {
    if (!out_buf || out_cap == 0) return g_last_error.size();
    size_t n = std::min(g_last_error.size(), out_cap);
    std::memcpy(out_buf, g_last_error.data(), n);
    return n;
}

int32_t perfuse_cuda_create(const PerfuseCudaModelConfig* cfg, uint64_t* out_handle) {
    clear_error();
    if (!out_handle) { set_error("out_handle is null"); return -1; }
    if (!validate_config(cfg)) return -1;
    try {
        int dev_count = 0;
        check_cuda(cudaGetDeviceCount(&dev_count), "cudaGetDeviceCount");
        if (dev_count <= 0) {
            throw std::runtime_error("no CUDA device available");
        }
        if (cfg->use_fp8 != 0) {
            int dev = 0, major = 0, minor = 0;
            check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
            check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc major");
            check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "cc minor");
            if (major < 8 || (major == 8 && minor < 9)) {
                throw std::runtime_error("--fp8 requires an NVIDIA SM 8.9+ GPU (got SM " + std::to_string(major) + "." + std::to_string(minor) + ")");
            }
        }
        auto state = std::make_unique<Qwen3CudaState>();
        state->cfg = *cfg;
        check_cuda(cudaStreamCreateWithFlags(&state->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
        check_cublas(cublasLtCreate(&state->lt_handle), "cublasLtCreate");
        *out_handle = reinterpret_cast<uint64_t>(state.release());
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int32_t perfuse_cuda_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr, size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr, size_t shape_len,
    const uint8_t* data_ptr, size_t data_len
) {
    clear_error();
    if (handle == 0) { set_error("invalid model handle"); return -1; }
    if (!name_ptr || name_len == 0) { set_error("empty weight name"); return -1; }
    if (shape_len > 0 && !shape_ptr) { set_error("null shape_ptr"); return -1; }
    if (data_len > 0 && !data_ptr) { set_error("null data_ptr"); return -1; }
    try {
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);

        uint64_t numel = 1;
        std::vector<int64_t> shape(shape_len);
        for (size_t i = 0; i < shape_len; ++i) {
            if (shape_ptr[i] < 0) {
                throw std::runtime_error("negative dimension in weight: " + name);
            }
            shape[i] = shape_ptr[i];
            uint64_t d = static_cast<uint64_t>(shape_ptr[i]);
            if (d != 0 && numel > (UINT64_MAX / d)) {
                throw std::runtime_error("shape overflow in weight: " + name);
            }
            numel *= d;
        }

        size_t elem_bytes = 0;
        if (dtype_code == 0 || dtype_code == 1) elem_bytes = 2; // BF16 or F16
        else if (dtype_code == 2) elem_bytes = 4;               // F32
        else throw std::runtime_error("unsupported weight dtype_code: " + std::to_string(dtype_code));

        if (numel > (UINT64_MAX / elem_bytes)) {
            throw std::runtime_error("byte size overflow in weight: " + name);
        }
        uint64_t expected_bytes = numel * elem_bytes;
        if (expected_bytes != data_len) {
            throw std::runtime_error("weight byte length mismatch for: " + name);
        }

        DeviceBuf buf;
        size_t dst_bytes = static_cast<size_t>(numel) * sizeof(__nv_bfloat16);
        buf.ensure(dst_bytes);

        if (dtype_code == 0) {
            check_cuda(cudaMemcpy(buf.ptr, data_ptr, dst_bytes, cudaMemcpyHostToDevice), "upload bf16 weight");
        } else if (dtype_code == 2) {
            const float* src = reinterpret_cast<const float*>(data_ptr);
            std::vector<__nv_bfloat16> tmp(numel);
            for (uint64_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(src[i]);
            check_cuda(cudaMemcpy(buf.ptr, tmp.data(), dst_bytes, cudaMemcpyHostToDevice), "upload f32->bf16 weight");
        } else {
            const __half* src = reinterpret_cast<const __half*>(data_ptr);
            std::vector<__nv_bfloat16> tmp(numel);
            for (uint64_t i = 0; i < numel; ++i) tmp[i] = __float2bfloat16(__half2float(src[i]));
            check_cuda(cudaMemcpy(buf.ptr, tmp.data(), dst_bytes, cudaMemcpyHostToDevice), "upload f16->bf16 weight");
        }

        LoadedWeight lw;
        lw.buf = std::move(buf);
        lw.shape = std::move(shape);
        state->raw_weights[std::move(name)] = std::move(lw);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int32_t perfuse_cuda_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size) {
    clear_error();
    if (handle == 0) { set_error("invalid model handle"); return -1; }
    try {
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->finalize(num_kv_blocks, block_size);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

int32_t perfuse_cuda_execute_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr, size_t sampling_len,
    uint32_t* out_tokens_ptr, size_t out_tokens_len
) {
    clear_error();
    if (handle == 0) { set_error("invalid model handle"); return -1; }
    try {
        auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
        state->execute_step(
            token_ids_ptr, token_ids_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            sample_token_indices_ptr, sample_token_indices_len,
            sample_seq_ids_ptr, sample_seq_ids_len,
            sampling_ptr, sampling_len,
            out_tokens_ptr, out_tokens_len
        );
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

void perfuse_cuda_release_seq(uint64_t handle, uint64_t seq_id) {
    if (handle == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    state->seq_rngs.erase(seq_id);
}

void perfuse_cuda_destroy(uint64_t handle) {
    if (handle == 0) return;
    auto* state = reinterpret_cast<Qwen3CudaState*>(static_cast<uintptr_t>(handle));
    delete state;
}

} // extern "C"
