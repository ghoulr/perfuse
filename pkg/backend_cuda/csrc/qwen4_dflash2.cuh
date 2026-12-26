#pragma once

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace qwen4_dflash2 {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline void check_cublas(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + ": cublasLt status " + std::to_string(static_cast<int>(st)));
    }
}

// Minimal self-contained RAII GPU buffer so qwen4_dflash2.cuh can be included standalone.
struct DFlash2Buf {
    void* ptr = nullptr;
    size_t bytes = 0;

    DFlash2Buf() = default;
    ~DFlash2Buf() { reset(); }
    DFlash2Buf(const DFlash2Buf&) = delete;
    DFlash2Buf& operator=(const DFlash2Buf&) = delete;
    DFlash2Buf(DFlash2Buf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DFlash2Buf& operator=(DFlash2Buf&& o) noexcept {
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
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            bytes = 0;
        }
    }

    void ensure(size_t n) {
        if (n <= bytes) return;
        reset();
        if (n == 0) return;
        check_cuda(cudaMalloc(&ptr, n), "DFlash2Buf::ensure cudaMalloc");
        bytes = n;
    }

    void alloc_exact(size_t n) {
        if (n == bytes) return;
        reset();
        if (n == 0) return;
        check_cuda(cudaMalloc(&ptr, n), "DFlash2Buf::alloc_exact cudaMalloc");
        bytes = n;
    }

    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(ptr);
    }
};

// Host IEEE-754 conversion helpers (portable across host compilers and CUDA versions).
inline uint16_t host_f32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        // Preserve NaN as quiet NaN in BF16.
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

inline float host_bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float host_f16_bits_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct DFlash2Config {
    int hidden_size = 2048;
    int intermediate_size = 6144;
    int num_hidden_layers = 5;
    int vocab_size = 248320;
    int num_attention_heads = 16;
    int num_key_value_heads = 2;
    int head_dim = 128;
    int sliding_window = 2048;
    int block_size = 8;
    int mask_token_id = 248077;
    int num_context_features = 5;
    int conv_kernel_size = 2;
    int conv_group_size = 16;
    int selector_rank = 256;
    int selector_top_k = 16;
    float rope_theta = 10000000.0f;
    float rms_norm_eps = 1e-6f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f; // Disabled when <= 0
    bool is_causal = true;
    bool use_gemma_norm = false;
    int max_batch = 16;

    int q_dim() const { return num_attention_heads * head_dim; }
    int kv_dim() const { return num_key_value_heads * head_dim; }
    int num_conv_groups() const { return hidden_size / conv_group_size; }
    int conv_proj_out() const { return 2 * conv_kernel_size * num_conv_groups(); }
    int pred_slots() const { return block_size - 1; }

    void validate() const {
        if (hidden_size <= 0 || intermediate_size <= 0 || num_hidden_layers <= 0 || vocab_size <= 0) {
            throw std::runtime_error("DFlash2Config: core model dimensions must be positive");
        }
        if (hidden_size > 8192) {
            throw std::runtime_error("DFlash2Config: hidden_size > 8192 unsupported");
        }
        if (num_attention_heads <= 0 || num_key_value_heads <= 0 ||
            (num_attention_heads % num_key_value_heads) != 0) {
            throw std::runtime_error("DFlash2Config: invalid GQA head counts");
        }
        if (head_dim <= 0 || (head_dim & 1) != 0 || head_dim > 256) {
            throw std::runtime_error("DFlash2Config: head_dim must be even and <= 256");
        }
        if (sliding_window <= 0 || sliding_window < block_size) {
            throw std::runtime_error("DFlash2Config: sliding_window must be >= block_size");
        }
        if (block_size < 2) {
            throw std::runtime_error("DFlash2Config: block_size must be >= 2");
        }
        if (mask_token_id < 0 || mask_token_id >= vocab_size) {
            throw std::runtime_error("DFlash2Config: mask_token_id out of vocab_size range");
        }
        if (num_context_features <= 0) {
            throw std::runtime_error("DFlash2Config: num_context_features must be positive");
        }
        if (conv_kernel_size < 1 || conv_kernel_size > block_size) {
            throw std::runtime_error("DFlash2Config: conv_kernel_size must be in [1, block_size]");
        }
        if (conv_group_size <= 0 || (hidden_size % conv_group_size) != 0) {
            throw std::runtime_error("DFlash2Config: conv_group_size must divide hidden_size");
        }
        if (selector_rank <= 0 || selector_top_k <= 0 || selector_top_k > 32 || selector_top_k > vocab_size) {
            throw std::runtime_error("DFlash2Config: invalid selector_rank or selector_top_k");
        }
        if (rope_theta <= 0.0f || rms_norm_eps <= 0.0f) {
            throw std::runtime_error("DFlash2Config: rope_theta and rms_norm_eps must be positive");
        }
        if (max_batch <= 0) {
            throw std::runtime_error("DFlash2Config: max_batch must be positive");
        }
        const int64_t q64 = static_cast<int64_t>(num_attention_heads) * static_cast<int64_t>(head_dim);
        const int64_t kv64 = static_cast<int64_t>(num_key_value_heads) * static_cast<int64_t>(head_dim);
        if (q64 <= 0 || kv64 <= 0 || q64 > INT_MAX || kv64 > INT_MAX ||
            kv64 > INT_MAX / 2 || q64 + 2 * kv64 > INT_MAX) {
            throw std::runtime_error("DFlash2Config: attention QKV dimensions overflow int32");
        }
        if (intermediate_size > INT_MAX / 2) {
            throw std::runtime_error("DFlash2Config: 2 * intermediate_size overflows int32");
        }
        if (static_cast<int64_t>(num_context_features) * static_cast<int64_t>(hidden_size) > INT_MAX) {
            throw std::runtime_error("DFlash2Config: num_context_features * hidden_size overflows int32");
        }
        const int64_t num_groups64 = static_cast<int64_t>(hidden_size) / static_cast<int64_t>(conv_group_size);
        if (2 * static_cast<int64_t>(conv_kernel_size) * num_groups64 > INT_MAX) {
            throw std::runtime_error("DFlash2Config: conv_proj_out overflows int32");
        }
        if (static_cast<int64_t>(max_batch) * static_cast<int64_t>(block_size) > INT_MAX) {
            throw std::runtime_error("DFlash2Config: max_batch * block_size overflows int32");
        }
    }
};

// ============================================================================
// Device Math & RNG Helpers
// ============================================================================

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float warp_sums[32];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + 31) >> 5;
    v = warp_reduce_sum(v);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    float out = (lane < num_warps) ? warp_sums[lane] : 0.0f;
    if (warp == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) warp_sums[0] = out;
    }
    __syncthreads();
    return warp_sums[0];
}

// Philox4x32-10 uniform in [0, 1) keyed by (seed, step, slot).
__device__ __forceinline__ float philox4x32_uniform_f32(uint64_t seed, uint64_t step, uint32_t slot) {
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = slot ^ 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    constexpr double inv2p53 = 1.0 / 9007199254740992.0;
    uint64_t u53 = (static_cast<uint64_t>(c0) << 21) | (c1 >> 11);
    float u = static_cast<float>(static_cast<double>(u53) * inv2p53);
    return (u >= 1.0f) ? 0.99999994f : u;
}

template <typename T>
__device__ __forceinline__ float load_as_f32(T v);

template <>
__device__ __forceinline__ float load_as_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float load_as_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

// ============================================================================
// CUDA Kernels
// ============================================================================

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* y,
    int H,
    float eps,
    bool gemma_norm
) {
    const int t = blockIdx.x;
    const __nv_bfloat16* x_row = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* y_row = y + static_cast<size_t>(t) * H;
    float sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        sq += v * v;
    }
    float total_sq = block_reduce_sum(sq);
    float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = __bfloat162float(x_row[i]);
        float wi = __bfloat162float(w[i]);
        if (gemma_norm) wi += 1.0f;
        y_row[i] = __float2bfloat16(v * rstd * wi);
    }
}

// Side-0 grouped dynamic convolution across each draft block.
// C has layout [M, 2, taps, G] (side 0 at [0, j, g], side 1 at [1, j, g]).
// base0 has layout [taps, H].
__global__ void conv_prepare_kernel(
    const __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ base0,
    __nv_bfloat16* __restrict__ Y,
    int H,
    int block_size,
    int taps,
    int num_groups,
    int group_size
) {
    const int t = blockIdx.x;
    const int pos = t % block_size;
    const int nc = 2 * taps * num_groups;
    const __nv_bfloat16* c_row = C + static_cast<size_t>(t) * nc;
    __nv_bfloat16* y_row = Y + static_cast<size_t>(t) * H;

    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        const int g = col / group_size;
        float acc = 0.0f;
        for (int j = 0; j < taps; ++j) {
            if (pos >= j) {
                float coef = __bfloat162float(base0[static_cast<size_t>(j) * H + col]) +
                             __bfloat162float(c_row[j * num_groups + g]);
                float xv = __bfloat162float(X[static_cast<size_t>(t - j) * H + col]);
                acc += coef * xv;
            }
        }
        y_row[col] = __float2bfloat16(acc);
    }
}

// Side-1 grouped dynamic convolution + BF16-rounded residual add + RMSNorm.
// Matches SGLang dflash_grouped_conv.py exact rounding:
//   s = acc.to(bf16).to(fp32) + res_in.to(fp32)
//   res_out = s.to(bf16)
//   y_out = (s * rstd * w).to(bf16)
// res_out may alias res_in.
__global__ void conv_finish_add_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ C,
    const __nv_bfloat16* __restrict__ base1,
    const __nv_bfloat16* res_in,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* res_out,
    __nv_bfloat16* __restrict__ y_out,
    int H,
    int block_size,
    int taps,
    int num_groups,
    int group_size,
    float eps,
    bool gemma_norm
) {
    extern __shared__ float sh_s[];
    const int t = blockIdx.x;
    const int pos = t % block_size;
    const int nc = 2 * taps * num_groups;
    const __nv_bfloat16* c_row = C + static_cast<size_t>(t) * nc;
    const __nv_bfloat16* r_in_row = res_in + static_cast<size_t>(t) * H;
    __nv_bfloat16* r_out_row = res_out ? (res_out + static_cast<size_t>(t) * H) : nullptr;
    __nv_bfloat16* y_row = y_out + static_cast<size_t>(t) * H;

    float sq = 0.0f;
    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        const int g = col / group_size;
        float acc = 0.0f;
        for (int j = 0; j < taps; ++j) {
            if (pos >= j) {
                float coef = __bfloat162float(base1[static_cast<size_t>(j) * H + col]) +
                             __bfloat162float(c_row[(taps + j) * num_groups + g]);
                float xv = __bfloat162float(X[static_cast<size_t>(t - j) * H + col]);
                acc += coef * xv;
            }
        }
        float conv_bf16_f32 = __bfloat162float(__float2bfloat16(acc));
        float s = conv_bf16_f32 + __bfloat162float(r_in_row[col]);
        if (r_out_row) r_out_row[col] = __float2bfloat16(s);
        sh_s[col] = s;
        sq += s * s;
    }

    float total_sq = block_reduce_sum(sq);
    float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);

    for (int col = threadIdx.x; col < H; col += blockDim.x) {
        float wi = __bfloat162float(norm_w[col]);
        if (gemma_norm) wi += 1.0f;
        y_row[col] = __float2bfloat16(sh_s[col] * rstd * wi);
    }
}

// Per-head QK RMSNorm + full NeoX RoPE for block forward.
// Grid: (num_heads + num_kv_heads, M), Block: (32).
__global__ void qkv_norm_rope_block_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const double* __restrict__ inv_freq,
    const int32_t* __restrict__ d_anchor_positions,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    float eps,
    bool gemma_norm
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int half = head_dim >> 1;
    const int q_dim = num_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    const int qkv_stride = q_dim + 2 * kv_dim;
    const int b = t / block_size;
    const int j = t % block_size;
    const int anchor = d_anchor_positions[b];
    const int64_t pos = static_cast<int64_t>(anchor >= 0 ? anchor : 0) + static_cast<int64_t>(j);
    const __nv_bfloat16* row = qkv + static_cast<size_t>(t) * qkv_stride;

    if (h < num_heads) {
        const __nv_bfloat16* src = row + h * head_dim;
        __nv_bfloat16* dst = q_out + (static_cast<size_t>(t) * num_heads + h) * head_dim;
        float sq = 0.0f;
        for (int i = lane; i < half; i += 32) {
            float a = __bfloat162float(src[i]);
            float b_v = __bfloat162float(src[i + half]);
            sq += a * a + b_v * b_v;
        }
        float rstd = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);
        for (int i = lane; i < half; i += 32) {
            float w0 = __bfloat162float(q_norm_w[i]) + (gemma_norm ? 1.0f : 0.0f);
            float w1 = __bfloat162float(q_norm_w[i + half]) + (gemma_norm ? 1.0f : 0.0f);
            float a = __bfloat162float(__float2bfloat16(__bfloat162float(src[i]) * rstd * w0));
            float b_v = __bfloat162float(__float2bfloat16(__bfloat162float(src[i + half]) * rstd * w1));
            double s_d = 0.0, c_d = 0.0;
            sincos(static_cast<double>(pos) * inv_freq[i], &s_d, &c_d);
            float cf = static_cast<float>(c_d);
            float sf = static_cast<float>(s_d);
            dst[i] = __float2bfloat16(a * cf - b_v * sf);
            dst[i + half] = __float2bfloat16(b_v * cf + a * sf);
        }
    } else {
        const int kvh = h - num_heads;
        const __nv_bfloat16* k_src = row + q_dim + kvh * head_dim;
        const __nv_bfloat16* v_src = row + q_dim + kv_dim + kvh * head_dim;
        __nv_bfloat16* k_dst = k_out + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;
        __nv_bfloat16* v_dst = v_out + (static_cast<size_t>(t) * num_kv_heads + kvh) * head_dim;

        float sq = 0.0f;
        for (int i = lane; i < half; i += 32) {
            float a = __bfloat162float(k_src[i]);
            float b_v = __bfloat162float(k_src[i + half]);
            sq += a * a + b_v * b_v;
        }
        float rstd = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);
        for (int i = lane; i < half; i += 32) {
            float w0 = __bfloat162float(k_norm_w[i]) + (gemma_norm ? 1.0f : 0.0f);
            float w1 = __bfloat162float(k_norm_w[i + half]) + (gemma_norm ? 1.0f : 0.0f);
            float a = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i]) * rstd * w0));
            float b_v = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i + half]) * rstd * w1));
            double s_d = 0.0, c_d = 0.0;
            sincos(static_cast<double>(pos) * inv_freq[i], &s_d, &c_d);
            float cf = static_cast<float>(c_d);
            float sf = static_cast<float>(s_d);
            k_dst[i] = __float2bfloat16(a * cf - b_v * sf);
            k_dst[i + half] = __float2bfloat16(b_v * cf + a * sf);
            v_dst[i] = v_src[i];
            v_dst[i + half] = v_src[i + half];
        }
    }
}

// Fast specialized D=128 causal sliding-window GQA attention over ring ctx KV + local block KV.
// Grid: (num_heads, M), Block: (256) = 8 warps of 32 lanes (4 contiguous BF16s per lane via uint2).
__global__ void swa_causal_attn_d128_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_local,
    const __nv_bfloat16* __restrict__ V_local,
    const __nv_bfloat16* __restrict__ K_ring,
    const __nv_bfloat16* __restrict__ V_ring,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_anchor_positions,
    const int32_t* __restrict__ d_ring_valid_start,
    const int32_t* __restrict__ d_ring_valid_end,
    __nv_bfloat16* __restrict__ O,
    int pool_capacity,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int sliding_window,
    bool is_causal
) {
    constexpr int D = 128;
    constexpr int NUM_WARPS = 8;
    const int q_h = blockIdx.x;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = t / block_size;
    const int j = t % block_size;
    const int gqa = num_heads / num_kv_heads;
    const int kv_h = q_h / gqa;
    const float scale = rsqrtf(static_cast<float>(D));

    const int slot = d_seq_slots[b];
    const int anchor_pos = d_anchor_positions[b];
    const int64_t q_pos = static_cast<int64_t>(anchor_pos) + static_cast<int64_t>(j);

    int ctx_start = 0;
    int ctx_end = 0;
    if (slot >= 0 && slot < pool_capacity && anchor_pos >= 0 &&
        K_ring && V_ring && d_ring_valid_start && d_ring_valid_end) {
        int v_start = d_ring_valid_start[slot];
        int v_end = d_ring_valid_end[slot];
        if (v_start < 0) v_start = 0;
        if (v_end == anchor_pos && v_end > v_start) {
            int64_t win_lo64 = (q_pos >= static_cast<int64_t>(sliding_window - 1))
                ? (q_pos - static_cast<int64_t>(sliding_window - 1)) : 0;
            int win_lo = (win_lo64 > static_cast<int64_t>(anchor_pos)) ? anchor_pos : static_cast<int>(win_lo64);
            ctx_start = (v_start > win_lo) ? v_start : win_lo;
            ctx_end = anchor_pos;
            if (ctx_start > ctx_end) ctx_start = ctx_end;
        }
    }
    const int ctx_len = ctx_end - ctx_start;
    const int local_len = is_causal ? (j + 1) : block_size;
    const int total_kv = ctx_len + local_len;

    const __nv_bfloat16* q_ptr = Q + (static_cast<size_t>(t) * num_heads + q_h) * D + lane * 4;
    uint2 q_pack = *reinterpret_cast<const uint2*>(q_ptr);
    const __nv_bfloat16* q_b = reinterpret_cast<const __nv_bfloat16*>(&q_pack);
    float q_reg[4] = {
        __bfloat162float(q_b[0]) * scale,
        __bfloat162float(q_b[1]) * scale,
        __bfloat162float(q_b[2]) * scale,
        __bfloat162float(q_b[3]) * scale,
    };

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_w[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t ring_slot_base = (slot >= 0 && slot < pool_capacity)
        ? (static_cast<size_t>(slot) * sliding_window) : 0;
    const size_t local_b_base = static_cast<size_t>(b) * block_size;
    const bool pow2_w = (sliding_window & (sliding_window - 1)) == 0;
    const int w_mask = sliding_window - 1;

    for (int idx = warp; idx < total_kv; idx += NUM_WARPS) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (idx < ctx_len) {
            int p = ctx_start + idx;
            int ring_pos = pow2_w ? (p & w_mask) : (p % sliding_window);
            size_t off = ((ring_slot_base + static_cast<size_t>(ring_pos)) * num_kv_heads + kv_h) * D + lane * 4;
            k_ptr = K_ring + off;
            v_ptr = V_ring + off;
        } else {
            int s = idx - ctx_len;
            size_t off = ((local_b_base + static_cast<size_t>(s)) * num_kv_heads + kv_h) * D + lane * 4;
            k_ptr = K_local + off;
            v_ptr = V_local + off;
        }

        uint2 k_pack = *reinterpret_cast<const uint2*>(k_ptr);
        const __nv_bfloat16* k_b = reinterpret_cast<const __nv_bfloat16*>(&k_pack);
        float dot = q_reg[0] * __bfloat162float(k_b[0]) +
                    q_reg[1] * __bfloat162float(k_b[1]) +
                    q_reg[2] * __bfloat162float(k_b[2]) +
                    q_reg[3] * __bfloat162float(k_b[3]);
        float score = warp_reduce_sum(dot);

        uint2 v_pack = *reinterpret_cast<const uint2*>(v_ptr);
        const __nv_bfloat16* v_b = reinterpret_cast<const __nv_bfloat16*>(&v_pack);

        if (score > m_w) {
            float alpha = (l_w == 0.0f) ? 0.0f : __expf(m_w - score);
            l_w = l_w * alpha + 1.0f;
            o_w[0] = o_w[0] * alpha + __bfloat162float(v_b[0]);
            o_w[1] = o_w[1] * alpha + __bfloat162float(v_b[1]);
            o_w[2] = o_w[2] * alpha + __bfloat162float(v_b[2]);
            o_w[3] = o_w[3] * alpha + __bfloat162float(v_b[3]);
            m_w = score;
        } else if (score > -INFINITY) {
            float p_val = __expf(score - m_w);
            l_w += p_val;
            o_w[0] += p_val * __bfloat162float(v_b[0]);
            o_w[1] += p_val * __bfloat162float(v_b[1]);
            o_w[2] += p_val * __bfloat162float(v_b[2]);
            o_w[3] += p_val * __bfloat162float(v_b[3]);
        }
    }

    __shared__ float sh_m[NUM_WARPS];
    __shared__ float sh_l[NUM_WARPS];
    __shared__ float sh_o[NUM_WARPS][D];

    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        sh_o[warp][lane * 4 + k] = o_w[k];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
        }
        float l_all = 0.0f;
        float o_all[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (sh_l[w] > 0.0f) {
                float sw = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * sw;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    o_all[k] += sh_o[w][lane * 4 + k] * sw;
                }
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* o_ptr = O + (static_cast<size_t>(t) * num_heads + q_h) * D + lane * 4;
        uint2 o_pack;
        __nv_bfloat16* o_b = reinterpret_cast<__nv_bfloat16*>(&o_pack);
        o_b[0] = __float2bfloat16(o_all[0] * inv_l);
        o_b[1] = __float2bfloat16(o_all[1] * inv_l);
        o_b[2] = __float2bfloat16(o_all[2] * inv_l);
        o_b[3] = __float2bfloat16(o_all[3] * inv_l);
        *reinterpret_cast<uint2*>(o_ptr) = o_pack;
    }
}

// General head_dim <= 256 fallback causal sliding-window GQA attention kernel.
__global__ void swa_causal_attn_generic_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K_local,
    const __nv_bfloat16* __restrict__ V_local,
    const __nv_bfloat16* __restrict__ K_ring,
    const __nv_bfloat16* __restrict__ V_ring,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_anchor_positions,
    const int32_t* __restrict__ d_ring_valid_start,
    const int32_t* __restrict__ d_ring_valid_end,
    __nv_bfloat16* __restrict__ O,
    int pool_capacity,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    int block_size,
    int sliding_window,
    bool is_causal
) {
    constexpr int MAX_E = 8; // Supports head_dim <= 256
    const int q_h = blockIdx.x;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = t / block_size;
    const int j = t % block_size;
    const int gqa = num_heads / num_kv_heads;
    const int kv_h = q_h / gqa;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const int slot = d_seq_slots[b];
    const int anchor_pos = d_anchor_positions[b];
    const int64_t q_pos = static_cast<int64_t>(anchor_pos) + static_cast<int64_t>(j);

    int ctx_start = 0;
    int ctx_end = 0;
    if (slot >= 0 && slot < pool_capacity && anchor_pos >= 0 &&
        K_ring && V_ring && d_ring_valid_start && d_ring_valid_end) {
        int v_start = d_ring_valid_start[slot];
        int v_end = d_ring_valid_end[slot];
        if (v_start < 0) v_start = 0;
        if (v_end == anchor_pos && v_end > v_start) {
            int64_t win_lo64 = (q_pos >= static_cast<int64_t>(sliding_window - 1))
                ? (q_pos - static_cast<int64_t>(sliding_window - 1)) : 0;
            int win_lo = (win_lo64 > static_cast<int64_t>(anchor_pos)) ? anchor_pos : static_cast<int>(win_lo64);
            ctx_start = (v_start > win_lo) ? v_start : win_lo;
            ctx_end = anchor_pos;
            if (ctx_start > ctx_end) ctx_start = ctx_end;
        }
    }
    const int ctx_len = ctx_end - ctx_start;
    const int local_len = is_causal ? (j + 1) : block_size;
    const int total_kv = ctx_len + local_len;

    const __nv_bfloat16* q_base = Q + (static_cast<size_t>(t) * num_heads + q_h) * head_dim;
    float q_reg[MAX_E];
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        int d = lane + e * 32;
        q_reg[e] = (d < head_dim) ? __bfloat162float(q_base[d]) : 0.0f;
    }

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_w[MAX_E] = {};

    const size_t ring_slot_base = (slot >= 0 && slot < pool_capacity)
        ? (static_cast<size_t>(slot) * sliding_window) : 0;
    const size_t local_b_base = static_cast<size_t>(b) * block_size;

    for (int idx = warp; idx < total_kv; idx += 4) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (idx < ctx_len) {
            int p = ctx_start + idx;
            int ring_pos = p % sliding_window;
            size_t off = ((ring_slot_base + static_cast<size_t>(ring_pos)) * num_kv_heads + kv_h) * head_dim;
            k_ptr = K_ring + off;
            v_ptr = V_ring + off;
        } else {
            int s = idx - ctx_len;
            size_t off = ((local_b_base + static_cast<size_t>(s)) * num_kv_heads + kv_h) * head_dim;
            k_ptr = K_local + off;
            v_ptr = V_local + off;
        }

        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) dot += q_reg[e] * __bfloat162float(k_ptr[d]);
        }
        float score = warp_reduce_sum(dot) * scale;
        if (score > m_w) {
            float alpha = (l_w == 0.0f) ? 0.0f : expf(m_w - score);
            l_w = l_w * alpha + 1.0f;
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                int d = lane + e * 32;
                if (d < head_dim) {
                    o_w[e] = o_w[e] * alpha + __bfloat162float(v_ptr[d]);
                }
            }
            m_w = score;
        } else if (score > -INFINITY) {
            float p_val = expf(score - m_w);
            l_w += p_val;
            #pragma unroll
            for (int e = 0; e < MAX_E; ++e) {
                int d = lane + e * 32;
                if (d < head_dim) {
                    o_w[e] += p_val * __bfloat162float(v_ptr[d]);
                }
            }
        }
    }

    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_o[4][256];

    if (lane == 0) {
        sh_m[warp] = m_w;
        sh_l[warp] = l_w;
    }
    #pragma unroll
    for (int e = 0; e < MAX_E; ++e) {
        int d = lane + e * 32;
        if (d < head_dim) sh_o[warp][d] = o_w[e];
    }
    __syncthreads();

    if (warp == 0) {
        float m_all = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f) m_all = fmaxf(m_all, sh_m[w]);
        }
        float l_all = 0.0f;
        float o_all[MAX_E] = {};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f) {
                float sw = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * sw;
                #pragma unroll
                for (int e = 0; e < MAX_E; ++e) {
                    int d = lane + e * 32;
                    if (d < head_dim) o_all[e] += sh_o[w][d] * sw;
                }
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        __nv_bfloat16* o_ptr = O + (static_cast<size_t>(t) * num_heads + q_h) * head_dim;
        #pragma unroll
        for (int e = 0; e < MAX_E; ++e) {
            int d = lane + e * 32;
            if (d < head_dim) o_ptr[d] = __float2bfloat16(o_all[e] * inv_l);
        }
    }
}

__global__ void silu_mul_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int M,
    int I
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * I;
    if (idx >= total) return;
    size_t row = idx / static_cast<size_t>(I);
    size_t col = idx % static_cast<size_t>(I);
    const __nv_bfloat16* src = gate_up + row * (2 * static_cast<size_t>(I));
    float g = __bfloat162float(src[col]);
    float u = __bfloat162float(src[col + I]);
    float silu_g = g / (1.0f + expf(-g));
    out[idx] = __float2bfloat16(silu_g * u);
}

// Writes a contiguous range of projected context KV rows [0, count) for one slot starting at start_pos.
// Grid: (num_kv_heads, count), Block: (32).
__global__ void ctx_kv_write_run_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const double* __restrict__ inv_freq,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int slot,
    int start_pos,
    int num_kv_heads,
    int head_dim,
    int sliding_window,
    float eps,
    bool gemma_norm
) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const int half = head_dim >> 1;
    const int kv_dim = num_kv_heads * head_dim;
    const int pos = start_pos + t;
    const int ring_pos = pos % sliding_window;

    const __nv_bfloat16* row = kv_proj_out + static_cast<size_t>(t) * (2 * kv_dim);
    const __nv_bfloat16* k_src = row + kvh * head_dim;
    const __nv_bfloat16* v_src = row + kv_dim + kvh * head_dim;

    size_t dst_off = ((static_cast<size_t>(slot) * sliding_window + ring_pos) * num_kv_heads + kvh) * head_dim;
    __nv_bfloat16* k_dst = k_ring + dst_off;
    __nv_bfloat16* v_dst = v_ring + dst_off;

    float sq = 0.0f;
    for (int i = lane; i < half; i += 32) {
        float a = __bfloat162float(k_src[i]);
        float b_v = __bfloat162float(k_src[i + half]);
        sq += a * a + b_v * b_v;
    }
    float rstd = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);
    for (int i = lane; i < half; i += 32) {
        float w0 = __bfloat162float(k_norm_w[i]) + (gemma_norm ? 1.0f : 0.0f);
        float w1 = __bfloat162float(k_norm_w[i + half]) + (gemma_norm ? 1.0f : 0.0f);
        float a = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i]) * rstd * w0));
        float b_v = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i + half]) * rstd * w1));
        double s_d = 0.0, c_d = 0.0;
        sincos(static_cast<double>(pos) * inv_freq[i], &s_d, &c_d);
        float cf = static_cast<float>(c_d);
        float sf = static_cast<float>(s_d);
        k_dst[i] = __float2bfloat16(a * cf - b_v * sf);
        k_dst[i + half] = __float2bfloat16(b_v * cf + a * sf);
        v_dst[i] = v_src[i];
        v_dst[i + half] = v_src[i + half];
    }
}

__global__ void update_ring_state_run_kernel(
    int32_t* __restrict__ d_ring_valid_start,
    int32_t* __restrict__ d_ring_valid_end,
    int slot,
    int orig_first_pos,
    int kept_first_pos,
    int end_pos,
    int sliding_window
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int old_start = d_ring_valid_start[slot];
    int old_end = d_ring_valid_end[slot];
    int start = (old_end == orig_first_pos) ? old_start : kept_first_pos;
    int min_valid = (end_pos > sliding_window) ? (end_pos - sliding_window) : 0;
    if (start < min_valid) start = min_valid;
    if (start > end_pos) start = end_pos;
    d_ring_valid_start[slot] = start;
    d_ring_valid_end[slot] = end_pos;
}

__global__ void reset_slot_kernel(
    int32_t* __restrict__ d_ring_valid_start,
    int32_t* __restrict__ d_ring_valid_end,
    int slot,
    int32_t start_pos
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    d_ring_valid_start[slot] = start_pos;
    d_ring_valid_end[slot] = start_pos;
}

// GPU-resident conditional verify-batch KV write: writes ONLY lanes j < d_accept_counts[b].
// Grid: (num_kv_heads, B * verify_stride), Block: (32).
__global__ void ctx_kv_write_verify_batch_kernel(
    const __nv_bfloat16* __restrict__ kv_proj_out,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const double* __restrict__ inv_freq,
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_anchor_positions,
    const uint32_t* __restrict__ d_accept_counts,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int pool_capacity,
    int num_kv_heads,
    int head_dim,
    int verify_stride,
    int sliding_window,
    float eps,
    bool gemma_norm
) {
    const int kvh = blockIdx.x;
    const int t = blockIdx.y;
    const int b = t / verify_stride;
    const int j = t % verify_stride;
    const int slot = d_seq_slots[b];
    if (slot < 0 || slot >= pool_capacity) return;
    const int anchor = d_anchor_positions[b];
    if (anchor < 0) return;
    uint32_t acc = d_accept_counts[b];
    if (acc > static_cast<uint32_t>(verify_stride)) acc = static_cast<uint32_t>(verify_stride);
    if (anchor > INT_MAX - static_cast<int>(acc)) return;
    if (static_cast<uint32_t>(j) >= acc) return;
    if (acc > static_cast<uint32_t>(sliding_window) &&
        static_cast<uint32_t>(j) < acc - static_cast<uint32_t>(sliding_window)) {
        return;
    }

    const int lane = threadIdx.x;
    const int half = head_dim >> 1;
    const int kv_dim = num_kv_heads * head_dim;
    const int64_t pos = static_cast<int64_t>(anchor) + static_cast<int64_t>(j);
    const int ring_pos = static_cast<int>(pos % static_cast<int64_t>(sliding_window));

    const __nv_bfloat16* row = kv_proj_out + static_cast<size_t>(t) * (2 * kv_dim);
    const __nv_bfloat16* k_src = row + kvh * head_dim;
    const __nv_bfloat16* v_src = row + kv_dim + kvh * head_dim;

    size_t dst_off = ((static_cast<size_t>(slot) * sliding_window + ring_pos) * num_kv_heads + kvh) * head_dim;
    __nv_bfloat16* k_dst = k_ring + dst_off;
    __nv_bfloat16* v_dst = v_ring + dst_off;

    float sq = 0.0f;
    for (int i = lane; i < half; i += 32) {
        float a = __bfloat162float(k_src[i]);
        float b_v = __bfloat162float(k_src[i + half]);
        sq += a * a + b_v * b_v;
    }
    float rstd = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);
    for (int i = lane; i < half; i += 32) {
        float w0 = __bfloat162float(k_norm_w[i]) + (gemma_norm ? 1.0f : 0.0f);
        float w1 = __bfloat162float(k_norm_w[i + half]) + (gemma_norm ? 1.0f : 0.0f);
        float a = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i]) * rstd * w0));
        float b_v = __bfloat162float(__float2bfloat16(__bfloat162float(k_src[i + half]) * rstd * w1));
        double s_d = 0.0, c_d = 0.0;
        sincos(static_cast<double>(pos) * inv_freq[i], &s_d, &c_d);
        float cf = static_cast<float>(c_d);
        float sf = static_cast<float>(s_d);
        k_dst[i] = __float2bfloat16(a * cf - b_v * sf);
        k_dst[i + half] = __float2bfloat16(b_v * cf + a * sf);
        v_dst[i] = v_src[i];
        v_dst[i + half] = v_src[i + half];
    }
}

__global__ void update_ring_state_verify_batch_kernel(
    const int32_t* __restrict__ d_seq_slots,
    const int32_t* __restrict__ d_anchor_positions,
    const uint32_t* __restrict__ d_accept_counts,
    int32_t* __restrict__ d_ring_valid_start,
    int32_t* __restrict__ d_ring_valid_end,
    int B,
    int pool_capacity,
    int verify_stride,
    int sliding_window
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    int slot = d_seq_slots[b];
    if (slot < 0 || slot >= pool_capacity) return;
    int anchor = d_anchor_positions[b];
    if (anchor < 0) return;
    uint32_t acc_u = d_accept_counts[b];
    if (acc_u > static_cast<uint32_t>(verify_stride)) acc_u = static_cast<uint32_t>(verify_stride);
    int acc = static_cast<int>(acc_u);
    if (anchor > INT_MAX - acc) return;

    int old_start = d_ring_valid_start[slot];
    int old_end = d_ring_valid_end[slot];
    if (old_start < 0) old_start = 0;
    int start = (old_end == anchor) ? old_start : anchor;
    int end = anchor + acc;
    int min_valid = (end > sliding_window) ? (end - sliding_window) : 0;
    if (start < min_valid) start = min_valid;
    if (start > end) start = end;
    d_ring_valid_start[slot] = start;
    d_ring_valid_end[slot] = end;
}

__global__ void extract_pred_rows_kernel(
    const __nv_bfloat16* __restrict__ final_hidden,
    __nv_bfloat16* __restrict__ out_bf16,
    __half* __restrict__ out_fp16,
    int B,
    int block_size,
    int H
) {
    const int slots = block_size - 1;
    const int dst_row = blockIdx.x;
    const int b = dst_row / slots;
    const int e = dst_row % slots;
    if (b >= B) return;
    const int src_row = b * block_size + (e + 1);
    const __nv_bfloat16* src = final_hidden + static_cast<size_t>(src_row) * H;
    __nv_bfloat16* dst_b = out_bf16 ? (out_bf16 + static_cast<size_t>(dst_row) * H) : nullptr;
    __half* dst_h = out_fp16 ? (out_fp16 + static_cast<size_t>(dst_row) * H) : nullptr;

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        __nv_bfloat16 v = src[i];
        if (dst_b) dst_b[i] = v;
        if (dst_h) dst_h[i] = __float2half(__bfloat162float(v));
    }
}

template <typename T>
__global__ void gather_block_embeds_kernel(
    const T* __restrict__ embed_table,
    const uint32_t* __restrict__ d_anchor_tokens,
    uint32_t mask_token_id,
    __nv_bfloat16* __restrict__ out_embeds,
    int B,
    int block_size,
    int H,
    int vocab_size
) {
    const int row = blockIdx.x;
    const int b = row / block_size;
    const int j = row % block_size;
    if (b >= B) return;
    const uint32_t tok = (j == 0) ? d_anchor_tokens[b] : mask_token_id;
    __nv_bfloat16* dst = out_embeds + static_cast<size_t>(row) * H;
    if (tok >= static_cast<uint32_t>(vocab_size)) {
        for (int i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = __float2bfloat16(0.0f);
        }
        return;
    }
    const T* src = embed_table + static_cast<size_t>(tok) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            dst[i] = src[i];
        } else {
            dst[i] = __float2bfloat16(__half2float(src[i]));
        }
    }
}

// Helper for exact Top-K tie-breaking: larger value wins; on equal values, lower id wins.
__device__ __forceinline__ bool cand_better(float av, uint32_t ai, float bv, uint32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void warp_reduce_best(float& val, uint32_t& id) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, val, offset);
        uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, id, offset);
        if (cand_better(ov, oi, val, id)) {
            val = ov;
            id = oi;
        }
    }
}

// 2-Stage Exact Top-K Extraction (K <= 32, descending, ties to lowest token id).
// Stage 1: Each CTA covers CHUNK_ELEMS = 4096 columns (16 register elements per thread, 256 threads).
// Single global read pass over logits!
static constexpr int TOPK_CHUNK_ELEMS = 4096;
static constexpr int TOPK_STAGE1_THREADS = 256;
static constexpr int TOPK_ELEMS_PER_THREAD = TOPK_CHUNK_ELEMS / TOPK_STAGE1_THREADS; // 16

template <typename T>
__global__ void topk_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ stage1_vals,
    uint32_t* __restrict__ stage1_ids,
    int row_stride,
    int scan_v,
    int K,
    int num_chunks
) {
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base_col = chunk * TOPK_CHUNK_ELEMS;
    const T* row_ptr = logits + static_cast<size_t>(row) * row_stride;

    float rv[TOPK_ELEMS_PER_THREAD];
    uint16_t alive_mask = 0u;
    #pragma unroll
    for (int e = 0; e < TOPK_ELEMS_PER_THREAD; ++e) {
        int col = base_col + tid + e * TOPK_STAGE1_THREADS;
        if (col < scan_v) {
            float v = load_as_f32(row_ptr[col]);
            rv[e] = isnan(v) ? -INFINITY : v;
            alive_mask |= static_cast<uint16_t>(1u << e);
        } else {
            rv[e] = -INFINITY;
        }
    }

    __shared__ float sh_val[8];
    __shared__ uint32_t sh_id[8];
    __shared__ uint32_t sh_picked;

    const size_t out_base = (static_cast<size_t>(row) * num_chunks + chunk) * K;
    for (int t = 0; t < K; ++t) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        int best_e = -1;
        #pragma unroll
        for (int e = 0; e < TOPK_ELEMS_PER_THREAD; ++e) {
            if (alive_mask & static_cast<uint16_t>(1u << e)) {
                uint32_t col = static_cast<uint32_t>(base_col + tid + e * TOPK_STAGE1_THREADS);
                if (cand_better(rv[e], col, bv, bi)) {
                    bv = rv[e];
                    bi = col;
                    best_e = e;
                }
            }
        }
        warp_reduce_best(bv, bi);
        if (lane == 0) {
            sh_val[warp] = bv;
            sh_id[warp] = bi;
        }
        __syncthreads();

        if (warp == 0) {
            float wv = (lane < 8) ? sh_val[lane] : -INFINITY;
            uint32_t wi = (lane < 8) ? sh_id[lane] : 0xFFFFFFFFu;
            warp_reduce_best(wv, wi);
            if (lane == 0) {
                stage1_vals[out_base + t] = wv;
                stage1_ids[out_base + t] = wi;
                sh_picked = wi;
            }
        }
        __syncthreads();

        uint32_t picked = sh_picked;
        if (best_e >= 0 && static_cast<uint32_t>(base_col + tid + best_e * TOPK_STAGE1_THREADS) == picked) {
            alive_mask &= static_cast<uint16_t>(~(1u << best_e));
            rv[best_e] = -INFINITY;
        }
    }
}

// Stage 2: Merge num_chunks * K candidates per row into final descending Top-K with unary transform.
// Fast register path when num_chunks * K <= 4096 (covers V up to 1,048,576 at K=16), with exact global fallback.
__global__ void topk_stage2_kernel(
    const float* __restrict__ stage1_vals,
    const uint32_t* __restrict__ stage1_ids,
    uint32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int total_cands,
    int K,
    float output_multiplier,
    float softcap
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float* in_v = stage1_vals + static_cast<size_t>(row) * total_cands;
    const uint32_t* in_i = stage1_ids + static_cast<size_t>(row) * total_cands;
    uint32_t* dst_i = out_ids + static_cast<size_t>(row) * K;
    float* dst_v = out_vals + static_cast<size_t>(row) * K;

    __shared__ float sh_val[8];
    __shared__ uint32_t sh_id[8];
    __shared__ uint32_t sh_picked[32];

    if (total_cands <= TOPK_CHUNK_ELEMS) {
        float rv[TOPK_ELEMS_PER_THREAD];
        uint32_t ri[TOPK_ELEMS_PER_THREAD];
        #pragma unroll
        for (int e = 0; e < TOPK_ELEMS_PER_THREAD; ++e) {
            int idx = tid + e * TOPK_STAGE1_THREADS;
            if (idx < total_cands) {
                rv[e] = in_v[idx];
                ri[e] = in_i[idx];
            } else {
                rv[e] = -INFINITY;
                ri[e] = 0xFFFFFFFFu;
            }
        }
        for (int t = 0; t < K; ++t) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            int best_e = -1;
            #pragma unroll
            for (int e = 0; e < TOPK_ELEMS_PER_THREAD; ++e) {
                if (ri[e] != 0xFFFFFFFFu && cand_better(rv[e], ri[e], bv, bi)) {
                    bv = rv[e];
                    bi = ri[e];
                    best_e = e;
                }
            }
            warp_reduce_best(bv, bi);
            if (lane == 0) {
                sh_val[warp] = bv;
                sh_id[warp] = bi;
            }
            __syncthreads();
            if (warp == 0) {
                float wv = (lane < 8) ? sh_val[lane] : -INFINITY;
                uint32_t wi = (lane < 8) ? sh_id[lane] : 0xFFFFFFFFu;
                warp_reduce_best(wv, wi);
                if (lane == 0) {
                    float x = wv * output_multiplier;
                    if (softcap > 0.0f) x = tanhf(x / softcap) * softcap;
                    dst_i[t] = wi;
                    dst_v[t] = x;
                    sh_picked[0] = wi;
                }
            }
            __syncthreads();
            if (best_e >= 0 && ri[best_e] == sh_picked[0]) {
                rv[best_e] = -INFINITY;
                ri[best_e] = 0xFFFFFFFFu;
            }
        }
    } else {
        for (int t = 0; t < K; ++t) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (int idx = tid; idx < total_cands; idx += TOPK_STAGE1_THREADS) {
                uint32_t id = in_i[idx];
                if (id == 0xFFFFFFFFu) continue;
                bool used = false;
                for (int p = 0; p < t; ++p) {
                    if (sh_picked[p] == id) { used = true; break; }
                }
                if (used) continue;
                float v = in_v[idx];
                if (cand_better(v, id, bv, bi)) {
                    bv = v;
                    bi = id;
                }
            }
            warp_reduce_best(bv, bi);
            if (lane == 0) {
                sh_val[warp] = bv;
                sh_id[warp] = bi;
            }
            __syncthreads();
            if (warp == 0) {
                float wv = (lane < 8) ? sh_val[lane] : -INFINITY;
                uint32_t wi = (lane < 8) ? sh_id[lane] : 0xFFFFFFFFu;
                warp_reduce_best(wv, wi);
                if (lane == 0) {
                    float x = wv * output_multiplier;
                    if (softcap > 0.0f) x = tanhf(x / softcap) * softcap;
                    dst_i[t] = wi;
                    dst_v[t] = x;
                    sh_picked[t] = wi;
                }
            }
            __syncthreads();
        }
    }
}

// Lattice scoring kernel:
//   score[b, e, p, c] = unary[b, e, c] + sum_{r=0..R-1} pred_cb[pred_id, r] * proj_h[b, e, r] * succ_cb[cand_id, r]
// Grid: (S, B), Block: (256). Tiles rank dimension R in chunks of TILE_R = 64 in shared memory.
__global__ void selector_score_lattice_kernel(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ proj_h,
    const uint32_t* __restrict__ d_anchor_tokens,
    const uint32_t* __restrict__ d_cand_ids,
    const float* __restrict__ d_unary_vals,
    float* __restrict__ d_scores,
    int S,
    int K,
    int R,
    int vocab_size
) {
    constexpr int TILE_R = 64;
    const int e = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    const int num_p = (e == 0) ? 1 : K;
    const int total_pairs = num_p * K;
    const size_t be_idx = static_cast<size_t>(b) * S + e;
    const uint32_t* cand_row = d_cand_ids + be_idx * K;
    const float* unary_row = d_unary_vals + be_idx * K;
    const __nv_bfloat16* h_row = proj_h + be_idx * R;

    __shared__ uint32_t sh_pred_ids[32];
    __shared__ uint32_t sh_succ_ids[32];
    __shared__ float sh_h[TILE_R];
    __shared__ float sh_pred_h[32][TILE_R];
    __shared__ __nv_bfloat16 sh_succ[32][TILE_R];

    if (tid < K) {
        sh_succ_ids[tid] = cand_row[tid];
    }
    if (tid < num_p) {
        sh_pred_ids[tid] = (e == 0) ? d_anchor_tokens[b] : d_cand_ids[(be_idx - 1) * K + tid];
    }
    __syncthreads();

    // Up to 4 (p, c) pairs per thread when K <= 32 (for K = 16, 1 pair per thread!).
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint32_t vocab_u = static_cast<uint32_t>(vocab_size);
    for (int r0 = 0; r0 < R; r0 += TILE_R) {
        int r_len = (R - r0 < TILE_R) ? (R - r0) : TILE_R;
        if (tid < r_len) {
            sh_h[tid] = __bfloat162float(h_row[r0 + tid]);
        }
        __syncthreads();

        for (int idx = tid; idx < num_p * r_len; idx += blockDim.x) {
            int p = idx / r_len;
            int rl = idx % r_len;
            uint32_t pid = sh_pred_ids[p];
            float pv = (pid < vocab_u)
                ? __bfloat162float(pred_cb[static_cast<size_t>(pid) * R + (r0 + rl)])
                : 0.0f;
            sh_pred_h[p][rl] = pv * sh_h[rl];
        }
        for (int idx = tid; idx < K * r_len; idx += blockDim.x) {
            int c = idx / r_len;
            int rl = idx % r_len;
            uint32_t cid = sh_succ_ids[c];
            sh_succ[c][rl] = (cid < vocab_u)
                ? succ_cb[static_cast<size_t>(cid) * R + (r0 + rl)]
                : __float2bfloat16(0.0f);
        }
        __syncthreads();

        int slot_idx = 0;
        for (int pc = tid; pc < total_pairs; pc += blockDim.x) {
            int p = pc / K;
            int c = pc % K;
            float sum = acc[slot_idx];
            for (int rl = 0; rl < r_len; ++rl) {
                sum += sh_pred_h[p][rl] * __bfloat162float(sh_succ[c][rl]);
            }
            acc[slot_idx] = sum;
            ++slot_idx;
        }
        __syncthreads();
    }

    float* out_base = d_scores + (be_idx * K) * K;
    int slot_idx = 0;
    for (int pc = tid; pc < total_pairs; pc += blockDim.x) {
        int p = pc / K;
        int c = pc % K;
        out_base[p * K + c] = unary_row[c] + acc[slot_idx];
        ++slot_idx;
    }
}

// 7-step (S-step) path walk over scored lattice.
// 1 warp per sequence: Grid (B), Block (32).
__global__ void selector_walk_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_cand_ids,
    const float* __restrict__ d_temperatures,
    const uint8_t* __restrict__ d_greedy_mask,
    const uint64_t* __restrict__ d_rng_seeds,
    const uint64_t* __restrict__ d_rng_steps,
    const float* __restrict__ d_uniforms, // Optional [B, S]; if null uses Philox4x32-10
    uint32_t* __restrict__ d_out_draft_tokens,
    float* __restrict__ d_out_q_rows,
    int S,
    int K
) {
    const int b = blockIdx.x;
    const int lane = threadIdx.x;
    const bool active = (lane < K);
    const float temp = d_temperatures ? d_temperatures[b] : 0.0f;
    const bool greedy = (d_greedy_mask ? (d_greedy_mask[b] != 0) : true) || (temp <= 0.0f);
    const uint64_t seed = d_rng_seeds ? d_rng_seeds[b] : 0ULL;
    const uint64_t step = d_rng_steps ? d_rng_steps[b] : 0ULL;

    int prev = 0;
    for (int e = 0; e < S; ++e) {
        const size_t base = (static_cast<size_t>(b) * S + e) * K;
        const float score = active ? d_scores[(base + prev) * K + lane] : -INFINITY;

        int chosen = 0;
        float q_prob = 0.0f;

        if (greedy) {
            float bv = (active && !isnan(score)) ? score : -INFINITY;
            uint32_t bi = active ? static_cast<uint32_t>(lane) : 0xFFFFFFFFu;
            warp_reduce_best(bv, bi);
            chosen = static_cast<int>(bi);
            q_prob = (lane == chosen) ? 1.0f : 0.0f;
        } else {
            // Subtract row max_raw BEFORE dividing by clamped temperature to prevent exp overflow/underflow.
            float s_clean = (active && !isnan(score)) ? score : -INFINITY;
            float max_raw = warp_reduce_max(s_clean);
            float prob = 0.0f;
            if (isfinite(max_raw)) {
                float inv_t = 1.0f / fmaxf(temp, 1e-5f);
                float ex = (active && isfinite(s_clean)) ? expf((s_clean - max_raw) * inv_t) : 0.0f;
                float sum_ex = warp_reduce_sum(ex);
                prob = (active && sum_ex > 0.0f) ? (ex / sum_ex) : 0.0f;
            } else {
                prob = active ? (1.0f / static_cast<float>(K)) : 0.0f;
            }

            // Inclusive prefix sum across warp lanes 0..K-1.
            float cdf = prob;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                float up = __shfl_up_sync(0xFFFFFFFFu, cdf, offset);
                if (lane >= offset) cdf += up;
            }

            float u = d_uniforms
                ? d_uniforms[static_cast<size_t>(b) * S + e]
                : philox4x32_uniform_f32(seed, step, static_cast<uint32_t>(e));
            // Pick the first positive-probability candidate with u < cdf, or fall back to
            // the last positive-probability candidate (never selecting a q == 0 tail candidate).
            uint32_t pos_mask = __ballot_sync(0xFFFFFFFFu, active && (prob > 0.0f));
            int last_pos = (pos_mask != 0u) ? (31 - __clz(pos_mask)) : 0;
            uint32_t hit_mask = __ballot_sync(0xFFFFFFFFu, active && (prob > 0.0f) && (u < cdf));
            chosen = (hit_mask != 0u) ? (__ffs(hit_mask) - 1) : last_pos;
            q_prob = prob;
        }

        if (active && d_out_q_rows) {
            d_out_q_rows[base + lane] = q_prob;
        }
        if (lane == 0) {
            d_out_draft_tokens[static_cast<size_t>(b) * S + e] = d_cand_ids[base + chosen];
        }
        prev = chosen;
    }
}

// ============================================================================
// cuBLASLt BF16 GEMM Planner (CUDA-Graph Capturable)
// ============================================================================

struct GemmKey {
    int m = 0;
    int n = 0;
    int k = 0;
    bool operator==(const GemmKey& o) const { return m == o.m && n == o.n && k == o.k; }
};

struct GemmKeyHash {
    size_t operator()(const GemmKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.m);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.n);
        h = h * 1315423911ULL ^ static_cast<size_t>(k.k);
        return h;
    }
};

struct Bf16GemmPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};

    Bf16GemmPlan() = default;
    ~Bf16GemmPlan() { destroy(); }
    Bf16GemmPlan(const Bf16GemmPlan&) = delete;
    Bf16GemmPlan& operator=(const Bf16GemmPlan&) = delete;
    Bf16GemmPlan(Bf16GemmPlan&& o) noexcept
        : op_desc(o.op_desc), a_desc(o.a_desc), b_desc(o.b_desc), c_desc(o.c_desc), algo(o.algo) {
        o.op_desc = nullptr;
        o.a_desc = nullptr;
        o.b_desc = nullptr;
        o.c_desc = nullptr;
    }
    Bf16GemmPlan& operator=(Bf16GemmPlan&& o) noexcept {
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

struct Bf16GemmCache {
    std::unordered_map<GemmKey, Bf16GemmPlan, GemmKeyHash> plans;

    const Bf16GemmPlan& get_or_create(cublasLtHandle_t lt, size_t ws_bytes, int m, int n, int k) {
        GemmKey key{m, n, k};
        auto it = plans.find(key);
        if (it != plans.end()) return it->second;

        if (plans.size() > 512) {
            plans.clear();
        }

        Bf16GemmPlan plan;
        check_cublas(cublasLtMatmulDescCreate(&plan.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                     "dflash2 MatmulDescCreate");
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA,
                                                    &trans_a, sizeof(trans_a)), "dflash2 TransA");
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB,
                                                    &trans_b, sizeof(trans_b)), "dflash2 TransB");

        // Row-major Y[m, n] = X[m, k] @ W[n, k]^T -> Col-major Y^T[n, m] = W[k, n]^T @ X^T[k, m]
        check_cublas(cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, k, n, k), "dflash2 LayoutA");
        check_cublas(cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, k, m, k), "dflash2 LayoutB");
        check_cublas(cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_16BF, n, m, n), "dflash2 LayoutC");

        cublasLtMatmulPreference_t pref = nullptr;
        check_cublas(cublasLtMatmulPreferenceCreate(&pref), "dflash2 PrefCreate");
        std::unique_ptr<std::remove_pointer_t<cublasLtMatmulPreference_t>,
                        decltype(&cublasLtMatmulPreferenceDestroy)>
            guard(pref, cublasLtMatmulPreferenceDestroy);
        check_cublas(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)), "dflash2 PrefWs");

        cublasLtMatmulHeuristicResult_t best{};
        int returned = 0;
        check_cublas(cublasLtMatmulAlgoGetHeuristic(
            lt, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
            pref, 1, &best, &returned), "dflash2 GetHeuristic");
        if (returned == 0 || best.state != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("dflash2 cublasLt found no heuristic algorithm for BF16 GEMM");
        }
        plan.algo = best.algo;
        return plans.emplace(key, std::move(plan)).first->second;
    }

    void run(
        cublasLtHandle_t lt,
        cudaStream_t stream,
        void* workspace,
        size_t ws_bytes,
        int m,
        int n,
        int k,
        const __nv_bfloat16* x,
        const __nv_bfloat16* w,
        __nv_bfloat16* y
    ) {
        const auto& plan = get_or_create(lt, ws_bytes, m, n, k);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        check_cublas(cublasLtMatmul(
            lt,
            plan.op_desc,
            &alpha,
            w, plan.a_desc,
            x, plan.b_desc,
            &beta,
            y, plan.c_desc,
            y, plan.c_desc,
            &plan.algo,
            workspace,
            ws_bytes,
            stream
        ), "dflash2 cublasLtMatmul");
    }
};

// ============================================================================
// DFlash2 Native CUDA Engine
// ============================================================================

struct DFlash2LayerWeights {
    DFlash2Buf input_layernorm;         // [H] BF16
    DFlash2Buf post_attention_layernorm;// [H] BF16
    DFlash2Buf attn_conv_base;          // [2, taps, H] BF16
    DFlash2Buf attn_conv_proj;          // [2 * taps * G, H] BF16
    DFlash2Buf mlp_conv_base;           // [2, taps, H] BF16
    DFlash2Buf mlp_conv_proj;           // [2 * taps * G, H] BF16
    DFlash2Buf qkv_proj;                // [Q_dim + 2 * KV_dim, H] BF16 (fused [q; k; v])
    DFlash2Buf o_proj;                  // [H, Q_dim] BF16
    DFlash2Buf q_norm;                  // [head_dim] BF16
    DFlash2Buf k_norm;                  // [head_dim] BF16
    DFlash2Buf gate_up_proj;            // [2 * I, H] BF16 (fused [gate; up])
    DFlash2Buf down_proj;               // [H, I] BF16
};

struct DFlash2Engine {
    static constexpr size_t CUBLASLT_WS_BYTES = 4ULL * 1024ULL * 1024ULL;
    static constexpr int CTX_CHUNK_CAP = 256;

    DFlash2Config cfg{};
    bool initialized = false;
    bool finalized = false;

    // Global weights (BF16 on GPU)
    DFlash2Buf fc_weight;               // [H, K * H]
    DFlash2Buf hidden_norm;             // [H]
    DFlash2Buf norm;                    // [H]
    DFlash2Buf sel_hidden_proj;         // [rank, H]
    DFlash2Buf sel_pred_codebook;       // [vocab, rank]
    DFlash2Buf sel_succ_codebook;       // [vocab, rank]
    std::vector<DFlash2LayerWeights> layers;
    std::unordered_set<std::string> loaded_names;

    // Precomputed RoPE inverse frequencies (double [head_dim / 2])
    DFlash2Buf d_inv_freq;

    // Sliding-window ring KV pool (per-sequence slots)
    int pool_capacity = 0;
    uint64_t buf_gen = 0;
    std::vector<DFlash2Buf> k_ring;     // [num_layers] each [cap, W, NKV, D] BF16
    std::vector<DFlash2Buf> v_ring;     // [num_layers] each [cap, W, NKV, D] BF16
    DFlash2Buf d_ring_valid_start;      // [cap] int32
    DFlash2Buf d_ring_valid_end;        // [cap] int32

    // Scratch workspace (allocated once in finalize for up to max_batch)
    int ctx_chunk_rows = CTX_CHUNK_CAP;
    DFlash2Buf ws_res;                  // [M_max, H] BF16
    DFlash2Buf ws_h;                    // [M_max, H] BF16
    DFlash2Buf ws_h_conv;               // [M_max, H] BF16
    DFlash2Buf ws_sub_out;              // [M_max, H] BF16
    DFlash2Buf ws_conv_c;               // [M_max, 2 * taps * G] BF16
    DFlash2Buf ws_qkv;                  // [M_max, Q_dim + 2 * KV_dim] BF16
    DFlash2Buf ws_q;                    // [M_max, Q_dim] BF16
    DFlash2Buf ws_k;                    // [M_max, KV_dim] BF16
    DFlash2Buf ws_v;                    // [M_max, KV_dim] BF16
    DFlash2Buf ws_attn_o;               // [M_max, Q_dim] BF16
    DFlash2Buf ws_gate_up;              // [M_max, 2 * I] BF16
    DFlash2Buf ws_mlp_act;              // [M_max, I] BF16
    DFlash2Buf ws_ctx_hidden;           // [ctx_chunk_rows, H] BF16
    DFlash2Buf ws_ctx_kv;               // [ctx_chunk_rows, 2 * KV_dim] BF16
    DFlash2Buf ws_sel_proj_h;           // [S_max, rank] BF16
    DFlash2Buf ws_sel_scores;           // [S_max, K, K] float32
    DFlash2Buf ws_topk_vals;            // [S_max, num_chunks, K] float32
    DFlash2Buf ws_topk_ids;             // [S_max, num_chunks, K] uint32
    int ws_topk_max_rows = 0;
    int ws_topk_max_chunks = 0;
    DFlash2Buf ws_cublaslt;             // CUBLASLT_WS_BYTES
    Bf16GemmCache gemm_cache;

    void init(const DFlash2Config& config) {
        config.validate();
        cfg = config;
        finalized = false;
        loaded_names.clear();
        layers.clear();
        layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
        k_ring.clear();
        v_ring.clear();
        k_ring.resize(static_cast<size_t>(cfg.num_hidden_layers));
        v_ring.resize(static_cast<size_t>(cfg.num_hidden_layers));
        d_ring_valid_start.reset();
        d_ring_valid_end.reset();
        pool_capacity = 0;
        ++buf_gen;
        gemm_cache.plans.clear();
        initialized = true;
    }

    size_t expected_weight_count() const {
        return 6ULL + 15ULL * static_cast<size_t>(cfg.num_hidden_layers);
    }

    static std::string canonical_name(const std::string& raw) {
        if (raw.rfind("model.", 0) == 0) {
            return raw.substr(6);
        }
        return raw;
    }

    static void validate_shape(const std::string& name, const std::vector<int64_t>& got,
                               const std::vector<int64_t>& expected) {
        if (got != expected) {
            auto fmt = [](const std::vector<int64_t>& s) {
                std::string out = "[";
                for (size_t i = 0; i < s.size(); ++i) {
                    if (i) out += ", ";
                    out += std::to_string(s[i]);
                }
                out += "]";
                return out;
            };
            throw std::runtime_error("DFlash2 weight shape mismatch for '" + name +
                                     "': expected " + fmt(expected) + ", got " + fmt(got));
        }
    }

    static void upload_bf16_slice(
        DFlash2Buf& dst,
        size_t total_elems,
        size_t offset_elems,
        size_t slice_elems,
        uint32_t dtype_code,
        const void* data,
        size_t data_bytes
    ) {
        size_t elem_bytes = 0;
        if (dtype_code == 0 || dtype_code == 1) elem_bytes = 2; // BF16 or F16
        else if (dtype_code == 2) elem_bytes = 4;               // F32
        else {
            throw std::runtime_error("DFlash2 unsupported weight dtype_code: " + std::to_string(dtype_code));
        }
        if (data_bytes != slice_elems * elem_bytes) {
            throw std::runtime_error("DFlash2 weight byte size mismatch: expected " +
                                     std::to_string(slice_elems * elem_bytes) + ", got " +
                                     std::to_string(data_bytes));
        }
        if (!data && data_bytes > 0) {
            throw std::runtime_error("DFlash2 null weight data pointer");
        }
        dst.ensure(total_elems * sizeof(__nv_bfloat16));
        __nv_bfloat16* target = dst.as<__nv_bfloat16>() + offset_elems;
        if (dtype_code == 0) {
            check_cuda(cudaMemcpy(target, data, slice_elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                       "DFlash2 upload BF16 weight");
        } else if (dtype_code == 1) {
            std::vector<uint16_t> tmp(slice_elems);
            const auto* src = reinterpret_cast<const uint16_t*>(data);
            for (size_t i = 0; i < slice_elems; ++i) {
                tmp[i] = host_f32_to_bf16_bits(host_f16_bits_to_f32(src[i]));
            }
            check_cuda(cudaMemcpy(target, tmp.data(), slice_elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                       "DFlash2 upload F16->BF16 weight");
        } else {
            std::vector<uint16_t> tmp(slice_elems);
            const auto* src = reinterpret_cast<const float*>(data);
            for (size_t i = 0; i < slice_elems; ++i) {
                tmp[i] = host_f32_to_bf16_bits(src[i]);
            }
            check_cuda(cudaMemcpy(target, tmp.data(), slice_elems * sizeof(uint16_t), cudaMemcpyHostToDevice),
                       "DFlash2 upload F32->BF16 weight");
        }
    }

    // dtype_code: 0 = BF16, 1 = F16, 2 = F32.
    void load_weight(
        const std::string& raw_name,
        uint32_t dtype_code,
        const std::vector<int64_t>& shape,
        const void* data,
        size_t data_bytes
    ) {
        if (!initialized) {
            throw std::runtime_error("DFlash2Engine::load_weight called before init()");
        }
        const std::string name = canonical_name(raw_name);
        if (loaded_names.count(name)) {
            throw std::runtime_error("DFlash2 duplicate weight: " + name);
        }

        const int64_t H = cfg.hidden_size;
        const int64_t I = cfg.intermediate_size;
        const int64_t V = cfg.vocab_size;
        const int64_t Q = cfg.q_dim();
        const int64_t KV = cfg.kv_dim();
        const int64_t D = cfg.head_dim;
        const int64_t K_ctx = cfg.num_context_features;
        const int64_t taps = cfg.conv_kernel_size;
        const int64_t conv_out = cfg.conv_proj_out();
        const int64_t R = cfg.selector_rank;

        auto load_full = [&](DFlash2Buf& buf, const std::vector<int64_t>& exp_shape) {
            validate_shape(name, shape, exp_shape);
            size_t numel = 1;
            for (int64_t d : exp_shape) numel *= static_cast<size_t>(d);
            upload_bf16_slice(buf, numel, 0, numel, dtype_code, data, data_bytes);
        };

        if (name == "fc.weight") {
            load_full(fc_weight, {H, K_ctx * H});
        } else if (name == "hidden_norm.weight") {
            load_full(hidden_norm, {H});
        } else if (name == "norm.weight") {
            load_full(norm, {H});
        } else if (name == "candidate_selector.hidden_projection.weight") {
            load_full(sel_hidden_proj, {R, H});
        } else if (name == "candidate_selector.predecessor_codebook") {
            load_full(sel_pred_codebook, {V, R});
        } else if (name == "candidate_selector.successor_codebook") {
            load_full(sel_succ_codebook, {V, R});
        } else if (name.rfind("layers.", 0) == 0) {
            size_t dot2 = name.find('.', 7);
            if (dot2 == std::string::npos) {
                throw std::runtime_error("DFlash2 unknown weight: " + name);
            }
            const std::string idx_str = name.substr(7, dot2 - 7);
            if (idx_str.empty()) {
                throw std::runtime_error("DFlash2 empty layer index in weight: " + name);
            }
            int layer_idx = 0;
            for (char ch : idx_str) {
                if (ch < '0' || ch > '9') {
                    throw std::runtime_error("DFlash2 invalid layer index in weight: " + name);
                }
                if (layer_idx > (INT_MAX - 9) / 10) {
                    throw std::runtime_error("DFlash2 layer index overflow in weight: " + name);
                }
                layer_idx = layer_idx * 10 + (ch - '0');
            }
            if (layer_idx < 0 || layer_idx >= cfg.num_hidden_layers) {
                throw std::runtime_error("DFlash2 layer index out of range in weight: " + name);
            }
            const std::string sub = name.substr(dot2 + 1);
            auto& lw = layers[static_cast<size_t>(layer_idx)];
            if (sub == "input_layernorm.weight") {
                load_full(lw.input_layernorm, {H});
            } else if (sub == "post_attention_layernorm.weight") {
                load_full(lw.post_attention_layernorm, {H});
            } else if (sub == "attention_conv.base_kernel") {
                load_full(lw.attn_conv_base, {2, taps, H});
            } else if (sub == "attention_conv.kernel_projection.weight") {
                load_full(lw.attn_conv_proj, {conv_out, H});
            } else if (sub == "mlp_conv.base_kernel") {
                load_full(lw.mlp_conv_base, {2, taps, H});
            } else if (sub == "mlp_conv.kernel_projection.weight") {
                load_full(lw.mlp_conv_proj, {conv_out, H});
            } else if (sub == "self_attn.q_proj.weight") {
                validate_shape(name, shape, {Q, H});
                upload_bf16_slice(lw.qkv_proj, static_cast<size_t>(Q + 2 * KV) * H,
                                  0, static_cast<size_t>(Q) * H, dtype_code, data, data_bytes);
            } else if (sub == "self_attn.k_proj.weight") {
                validate_shape(name, shape, {KV, H});
                upload_bf16_slice(lw.qkv_proj, static_cast<size_t>(Q + 2 * KV) * H,
                                  static_cast<size_t>(Q) * H, static_cast<size_t>(KV) * H,
                                  dtype_code, data, data_bytes);
            } else if (sub == "self_attn.v_proj.weight") {
                validate_shape(name, shape, {KV, H});
                upload_bf16_slice(lw.qkv_proj, static_cast<size_t>(Q + 2 * KV) * H,
                                  static_cast<size_t>(Q + KV) * H, static_cast<size_t>(KV) * H,
                                  dtype_code, data, data_bytes);
            } else if (sub == "self_attn.o_proj.weight") {
                load_full(lw.o_proj, {H, Q});
            } else if (sub == "self_attn.q_norm.weight") {
                load_full(lw.q_norm, {D});
            } else if (sub == "self_attn.k_norm.weight") {
                load_full(lw.k_norm, {D});
            } else if (sub == "mlp.gate_proj.weight") {
                validate_shape(name, shape, {I, H});
                upload_bf16_slice(lw.gate_up_proj, static_cast<size_t>(2 * I) * H,
                                  0, static_cast<size_t>(I) * H, dtype_code, data, data_bytes);
            } else if (sub == "mlp.up_proj.weight") {
                validate_shape(name, shape, {I, H});
                upload_bf16_slice(lw.gate_up_proj, static_cast<size_t>(2 * I) * H,
                                  static_cast<size_t>(I) * H, static_cast<size_t>(I) * H,
                                  dtype_code, data, data_bytes);
            } else if (sub == "mlp.down_proj.weight") {
                load_full(lw.down_proj, {H, I});
            } else {
                throw std::runtime_error("DFlash2 unknown layer weight: " + name);
            }
        } else {
            throw std::runtime_error("DFlash2 unknown weight: " + name);
        }

        loaded_names.insert(name);
    }

    // Validates all required weights, precomputes RoPE inv_freq, allocates scratch workspace,
    // and optionally pre-warms cuBLASLt plans (when lt != nullptr) for CUDA-Graph capture safety.
    void finalize(cudaStream_t stream, cublasLtHandle_t lt = nullptr) {
        if (!initialized) {
            throw std::runtime_error("DFlash2Engine::finalize called before init()");
        }
        std::vector<std::string> required = {
            "fc.weight",
            "hidden_norm.weight",
            "norm.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
            "candidate_selector.successor_codebook",
        };
        for (int i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string p = "layers." + std::to_string(i) + ".";
            required.push_back(p + "input_layernorm.weight");
            required.push_back(p + "post_attention_layernorm.weight");
            required.push_back(p + "attention_conv.base_kernel");
            required.push_back(p + "attention_conv.kernel_projection.weight");
            required.push_back(p + "mlp_conv.base_kernel");
            required.push_back(p + "mlp_conv.kernel_projection.weight");
            required.push_back(p + "self_attn.q_proj.weight");
            required.push_back(p + "self_attn.k_proj.weight");
            required.push_back(p + "self_attn.v_proj.weight");
            required.push_back(p + "self_attn.o_proj.weight");
            required.push_back(p + "self_attn.q_norm.weight");
            required.push_back(p + "self_attn.k_norm.weight");
            required.push_back(p + "mlp.gate_proj.weight");
            required.push_back(p + "mlp.up_proj.weight");
            required.push_back(p + "mlp.down_proj.weight");
        }
        std::string missing;
        for (const auto& req : required) {
            if (!loaded_names.count(req)) {
                if (!missing.empty()) missing += ", ";
                missing += req;
            }
        }
        if (!missing.empty()) {
            throw std::runtime_error("DFlash2Engine::finalize missing required weights: " + missing);
        }

        // Precompute RoPE inv_freq in FP64 (1.0 / theta^(2j / head_dim)).
        const int half = cfg.head_dim / 2;
        std::vector<double> h_inv_freq(static_cast<size_t>(half));
        for (int j = 0; j < half; ++j) {
            h_inv_freq[static_cast<size_t>(j)] =
                1.0 / std::pow(static_cast<double>(cfg.rope_theta),
                               static_cast<double>(2 * j) / static_cast<double>(cfg.head_dim));
        }
        d_inv_freq.alloc_exact(static_cast<size_t>(half) * sizeof(double));
        check_cuda(cudaMemcpyAsync(d_inv_freq.ptr, h_inv_freq.data(),
                                   static_cast<size_t>(half) * sizeof(double),
                                   cudaMemcpyHostToDevice, stream), "DFlash2 upload inv_freq");

        // Allocate scratch workspace for up to cfg.max_batch.
        const size_t M_max = static_cast<size_t>(cfg.max_batch) * cfg.block_size;
        const size_t S_max = static_cast<size_t>(cfg.max_batch) * cfg.pred_slots();
        const size_t H = static_cast<size_t>(cfg.hidden_size);
        const size_t I = static_cast<size_t>(cfg.intermediate_size);
        const size_t Q = static_cast<size_t>(cfg.q_dim());
        const size_t KV = static_cast<size_t>(cfg.kv_dim());
        const size_t conv_out = static_cast<size_t>(cfg.conv_proj_out());
        const size_t R = static_cast<size_t>(cfg.selector_rank);
        const size_t K = static_cast<size_t>(cfg.selector_top_k);
        ctx_chunk_rows = std::max(CTX_CHUNK_CAP, static_cast<int>(M_max));

        ws_res.alloc_exact(M_max * H * sizeof(__nv_bfloat16));
        ws_h.alloc_exact(M_max * H * sizeof(__nv_bfloat16));
        ws_h_conv.alloc_exact(M_max * H * sizeof(__nv_bfloat16));
        ws_sub_out.alloc_exact(M_max * H * sizeof(__nv_bfloat16));
        ws_conv_c.alloc_exact(M_max * conv_out * sizeof(__nv_bfloat16));
        ws_qkv.alloc_exact(M_max * (Q + 2 * KV) * sizeof(__nv_bfloat16));
        ws_q.alloc_exact(M_max * Q * sizeof(__nv_bfloat16));
        ws_k.alloc_exact(M_max * KV * sizeof(__nv_bfloat16));
        ws_v.alloc_exact(M_max * KV * sizeof(__nv_bfloat16));
        ws_attn_o.alloc_exact(M_max * Q * sizeof(__nv_bfloat16));
        ws_gate_up.alloc_exact(M_max * 2 * I * sizeof(__nv_bfloat16));
        ws_mlp_act.alloc_exact(M_max * I * sizeof(__nv_bfloat16));
        ws_ctx_hidden.alloc_exact(static_cast<size_t>(ctx_chunk_rows) * H * sizeof(__nv_bfloat16));
        ws_ctx_kv.alloc_exact(static_cast<size_t>(ctx_chunk_rows) * 2 * KV * sizeof(__nv_bfloat16));
        ws_sel_proj_h.alloc_exact(S_max * R * sizeof(__nv_bfloat16));
        ws_sel_scores.alloc_exact(S_max * K * K * sizeof(float));

        const int default_chunks = (cfg.vocab_size + TOPK_CHUNK_ELEMS - 1) / TOPK_CHUNK_ELEMS;
        ws_topk_max_rows = static_cast<int>(S_max);
        ws_topk_max_chunks = default_chunks;
        ws_topk_vals.alloc_exact(S_max * static_cast<size_t>(default_chunks) * K * sizeof(float));
        ws_topk_ids.alloc_exact(S_max * static_cast<size_t>(default_chunks) * K * sizeof(uint32_t));
        ws_cublaslt.alloc_exact(CUBLASLT_WS_BYTES);

        if (lt) {
            prewarm_gemm_plans(lt);
        }
        check_cuda(cudaStreamSynchronize(stream), "DFlash2 finalize sync");
        finalized = true;
    }

    void prewarm_ctx_gemm_plan(cublasLtHandle_t lt, int M) {
        if (!lt || M <= 0) return;
        const int H = cfg.hidden_size;
        const int KV = cfg.kv_dim();
        const int K_ctx = cfg.num_context_features;
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, H, K_ctx * H);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, 2 * KV, H);
    }

    void prewarm_gemm_plans_for_batch(cublasLtHandle_t lt, int b) {
        if (!lt || b <= 0) return;
        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int Q = cfg.q_dim();
        const int KV = cfg.kv_dim();
        const int conv_out = cfg.conv_proj_out();
        const int R = cfg.selector_rank;
        const int M = b * cfg.block_size;
        const int S = b * cfg.pred_slots();
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, conv_out, H);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, Q + 2 * KV, H);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, H, Q);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, 2 * I, H);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, M, H, I);
        prewarm_ctx_gemm_plan(lt, M);
        gemm_cache.get_or_create(lt, CUBLASLT_WS_BYTES, S, R, H);
    }

    void prewarm_gemm_plans(cublasLtHandle_t lt) {
        for (int b = 1; b <= cfg.max_batch; ++b) {
            prewarm_gemm_plans_for_batch(lt, b);
        }
    }

    // ========================================================================
    // Sliding-Window Ring KV Pool (Elastic Grow & Idle Trim)
    // ========================================================================

    static int next_pool_capacity(int cur, int needed) {
        if (needed <= cur) return cur;
        const int stepped = (cur == 0) ? 1
            : (cur < 4 ? cur * 2
                       : (cur >= INT_MAX - 2 ? INT_MAX : cur + 2));
        return std::max(needed, stepped);
    }

    size_t layer_kv_half_slot_bytes() const {
        return static_cast<size_t>(cfg.sliding_window) * cfg.num_key_value_heads *
               cfg.head_dim * sizeof(__nv_bfloat16);
    }

    size_t slot_bytes() const {
        return static_cast<size_t>(cfg.num_hidden_layers) * 2ULL * layer_kv_half_slot_bytes();
    }

    // Peak transient allocation above existing capacity during atomic pool growth.
    size_t grow_transient_bytes(int target_cap) const {
        if (target_cap <= 0 || cfg.num_hidden_layers <= 0) return 0;
        return static_cast<size_t>(target_cap) * slot_bytes();
    }

    void allocate_pool_exact(int target_cap, cudaStream_t stream) {
        if (target_cap <= 0) return;
        const size_t half_slot = layer_kv_half_slot_bytes();
        const size_t total_half = static_cast<size_t>(target_cap) * half_slot;
        const int L = cfg.num_hidden_layers;

        // Allocate all new buffers into temporaries first for strong exception safety.
        std::vector<DFlash2Buf> next_k(static_cast<size_t>(L));
        std::vector<DFlash2Buf> next_v(static_cast<size_t>(L));
        for (int d = 0; d < L; ++d) {
            next_k[static_cast<size_t>(d)].alloc_exact(total_half);
            check_cuda(cudaMemsetAsync(next_k[static_cast<size_t>(d)].ptr, 0, total_half, stream),
                       "DFlash2 zero k_ring");
            next_v[static_cast<size_t>(d)].alloc_exact(total_half);
            check_cuda(cudaMemsetAsync(next_v[static_cast<size_t>(d)].ptr, 0, total_half, stream),
                       "DFlash2 zero v_ring");
        }
        const size_t meta_bytes = static_cast<size_t>(target_cap) * sizeof(int32_t);
        DFlash2Buf next_vs, next_ve;
        next_vs.alloc_exact(meta_bytes);
        next_ve.alloc_exact(meta_bytes);
        check_cuda(cudaMemsetAsync(next_vs.ptr, 0, meta_bytes, stream), "DFlash2 zero valid_start");
        check_cuda(cudaMemsetAsync(next_ve.ptr, 0, meta_bytes, stream), "DFlash2 zero valid_end");

        ++buf_gen;
        k_ring = std::move(next_k);
        v_ring = std::move(next_v);
        d_ring_valid_start = std::move(next_vs);
        d_ring_valid_end = std::move(next_ve);
        pool_capacity = target_cap;
    }

    void ensure_pool_capacity(int needed, cudaStream_t stream) {
        if (!initialized) {
            throw std::runtime_error("DFlash2Engine::ensure_pool_capacity called before init()");
        }
        if (needed <= pool_capacity) return;
        const int new_cap = next_pool_capacity(pool_capacity, needed);
        if (pool_capacity == 0) {
            allocate_pool_exact(new_cap, stream);
            return;
        }

        const int L = cfg.num_hidden_layers;
        const size_t half_slot = layer_kv_half_slot_bytes();
        const size_t old_bytes = static_cast<size_t>(pool_capacity) * half_slot;
        const size_t new_bytes = static_cast<size_t>(new_cap) * half_slot;
        const size_t tail_bytes = new_bytes - old_bytes;

        // Allocate and populate all replacement buffers before invalidating/releasing any old buffer
        // so OOM leaves existing ring pool completely intact (strong exception guarantee).
        std::vector<DFlash2Buf> next_k(static_cast<size_t>(L));
        std::vector<DFlash2Buf> next_v(static_cast<size_t>(L));
        for (int d = 0; d < L; ++d) {
            next_k[static_cast<size_t>(d)].alloc_exact(new_bytes);
            check_cuda(cudaMemcpyAsync(next_k[static_cast<size_t>(d)].ptr,
                                       k_ring[static_cast<size_t>(d)].ptr,
                                       old_bytes, cudaMemcpyDeviceToDevice, stream), "DFlash2 grow k_ring");
            check_cuda(cudaMemsetAsync(next_k[static_cast<size_t>(d)].as<uint8_t>() + old_bytes,
                                       0, tail_bytes, stream), "DFlash2 zero k_ring tail");

            next_v[static_cast<size_t>(d)].alloc_exact(new_bytes);
            check_cuda(cudaMemcpyAsync(next_v[static_cast<size_t>(d)].ptr,
                                       v_ring[static_cast<size_t>(d)].ptr,
                                       old_bytes, cudaMemcpyDeviceToDevice, stream), "DFlash2 grow v_ring");
            check_cuda(cudaMemsetAsync(next_v[static_cast<size_t>(d)].as<uint8_t>() + old_bytes,
                                       0, tail_bytes, stream), "DFlash2 zero v_ring tail");
        }

        const size_t old_meta = static_cast<size_t>(pool_capacity) * sizeof(int32_t);
        const size_t new_meta = static_cast<size_t>(new_cap) * sizeof(int32_t);
        DFlash2Buf next_vs, next_ve;
        next_vs.alloc_exact(new_meta);
        check_cuda(cudaMemcpyAsync(next_vs.ptr, d_ring_valid_start.ptr, old_meta,
                                   cudaMemcpyDeviceToDevice, stream), "DFlash2 grow ring_valid_start");
        check_cuda(cudaMemsetAsync(next_vs.as<uint8_t>() + old_meta, 0, new_meta - old_meta, stream),
                   "DFlash2 zero ring_valid_start tail");

        next_ve.alloc_exact(new_meta);
        check_cuda(cudaMemcpyAsync(next_ve.ptr, d_ring_valid_end.ptr, old_meta,
                                   cudaMemcpyDeviceToDevice, stream), "DFlash2 grow ring_valid_end");
        check_cuda(cudaMemsetAsync(next_ve.as<uint8_t>() + old_meta, 0, new_meta - old_meta, stream),
                   "DFlash2 zero ring_valid_end tail");

        check_cuda(cudaStreamSynchronize(stream), "DFlash2 sync before committing grown ring pool");

        // Invalidate buf_gen BEFORE swapping/freeing old buffers.
        ++buf_gen;
        k_ring = std::move(next_k);
        v_ring = std::move(next_v);
        d_ring_valid_start = std::move(next_vs);
        d_ring_valid_end = std::move(next_ve);
        pool_capacity = new_cap;
    }

    // Frees all old ring buffers FIRST before reallocating keep_slots (zero peak VRAM spike).
    // Returns freed ring KV bytes.
    size_t trim_pool_if_idle(int keep_slots, cudaStream_t stream) {
        const int target = std::max(0, keep_slots);
        if (pool_capacity <= target) return 0;

        check_cuda(cudaStreamSynchronize(stream), "DFlash2 sync before trim_pool_if_idle");
        const size_t old_bytes = static_cast<size_t>(pool_capacity) * slot_bytes();

        ++buf_gen;
        for (int d = 0; d < cfg.num_hidden_layers; ++d) {
            k_ring[static_cast<size_t>(d)].reset();
            v_ring[static_cast<size_t>(d)].reset();
        }
        d_ring_valid_start.reset();
        d_ring_valid_end.reset();
        pool_capacity = 0;

        if (target > 0) {
            allocate_pool_exact(target, stream);
        }
        const size_t new_bytes = static_cast<size_t>(pool_capacity) * slot_bytes();
        return (old_bytes > new_bytes) ? (old_bytes - new_bytes) : 0;
    }

    void reset_slot(int slot, int32_t start_pos, cudaStream_t stream) {
        if (slot < 0 || slot >= pool_capacity) {
            throw std::runtime_error("DFlash2Engine::reset_slot: slot out of range");
        }
        if (start_pos < 0) {
            throw std::runtime_error("DFlash2Engine::reset_slot: start_pos must be non-negative");
        }
        reset_slot_kernel<<<1, 1, 0, stream>>>(
            d_ring_valid_start.as<int32_t>(),
            d_ring_valid_end.as<int32_t>(),
            slot,
            start_pos
        );
        check_cuda(cudaGetLastError(), "reset_slot_kernel");
    }

    // ========================================================================
    // Context KV Materialization (Prefill Ragged + Post-Verify GPU Batch)
    // ========================================================================

    // Prefill / variable-length context KV materialization.
    // Groups contiguous runs per sequence slot; for runs longer than sliding_window,
    // projects and writes only the last sliding_window rows to save compute and preserve ring integrity.
    void materialize_ctx_kv_ragged(
        cublasLtHandle_t lt,
        cudaStream_t stream,
        const __nv_bfloat16* d_aux_hidden, // [N, K * H] BF16
        int N,
        const int32_t* h_positions,        // [N] logical positions
        const int32_t* h_seq_slots         // [N] ring slot indices
    ) {
        if (!finalized) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_ragged called before finalize()");
        }
        if (N < 0) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_ragged: negative N");
        }
        if (N == 0) return;
        if (!d_aux_hidden || !h_positions || !h_seq_slots) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_ragged: null input pointer");
        }

        // Fast-fail validate all positions and active slot bounds before launching any GPU work.
        for (int i = 0; i < N; ++i) {
            if (h_positions[i] < 0 || h_positions[i] == INT_MAX) {
                throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_ragged: invalid position");
            }
            if (h_seq_slots[i] >= 0 && h_seq_slots[i] >= pool_capacity) {
                throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_ragged: slot out of range");
            }
        }

        const int H = cfg.hidden_size;
        const int K_ctx = cfg.num_context_features;
        const int Q = cfg.q_dim();
        const int KV = cfg.kv_dim();
        const int W = cfg.sliding_window;

        int idx = 0;
        while (idx < N) {
            int slot = h_seq_slots[idx];
            if (slot < 0) {
                ++idx;
                continue;
            }
            int run_start = idx;
            int run_end = idx + 1;
            while (run_end < N &&
                   h_seq_slots[run_end] == slot &&
                   h_positions[run_end] == h_positions[run_end - 1] + 1) {
                ++run_end;
            }

            const int run_len = run_end - run_start;
            const int orig_first_pos = h_positions[run_start];
            const int end_pos = h_positions[run_end - 1] + 1;
            const int keep = std::min(run_len, W);
            const int kept_start_idx = run_end - keep;
            const int kept_first_pos = h_positions[kept_start_idx];

            // Process kept rows in bounded chunks to keep scratch VRAM constant.
            for (int off = 0; off < keep; off += ctx_chunk_rows) {
                const int chunk = std::min(ctx_chunk_rows, keep - off);
                const __nv_bfloat16* aux_ptr =
                    d_aux_hidden + static_cast<size_t>(kept_start_idx + off) * (static_cast<size_t>(K_ctx) * H);

                // ctx_hidden = RMSNorm(aux_hidden @ fc^T, hidden_norm, eps)
                gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                               chunk, H, K_ctx * H,
                               aux_ptr, fc_weight.as<__nv_bfloat16>(), ws_ctx_hidden.as<__nv_bfloat16>());
                rmsnorm_kernel<<<chunk, 256, 0, stream>>>(
                    ws_ctx_hidden.as<__nv_bfloat16>(),
                    hidden_norm.as<__nv_bfloat16>(),
                    ws_ctx_hidden.as<__nv_bfloat16>(),
                    H, cfg.rms_norm_eps, cfg.use_gemma_norm
                );
                check_cuda(cudaGetLastError(), "dflash2 ctx hidden_norm");

                for (int d = 0; d < cfg.num_hidden_layers; ++d) {
                    const auto& lw = layers[static_cast<size_t>(d)];
                    const __nv_bfloat16* kv_w = lw.qkv_proj.as<__nv_bfloat16>() + static_cast<size_t>(Q) * H;
                    gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                                   chunk, 2 * KV, H,
                                   ws_ctx_hidden.as<__nv_bfloat16>(), kv_w, ws_ctx_kv.as<__nv_bfloat16>());
                    dim3 grid(cfg.num_key_value_heads, chunk);
                    ctx_kv_write_run_kernel<<<grid, 32, 0, stream>>>(
                        ws_ctx_kv.as<__nv_bfloat16>(),
                        lw.k_norm.as<__nv_bfloat16>(),
                        d_inv_freq.as<double>(),
                        k_ring[static_cast<size_t>(d)].as<__nv_bfloat16>(),
                        v_ring[static_cast<size_t>(d)].as<__nv_bfloat16>(),
                        slot,
                        kept_first_pos + off,
                        cfg.num_key_value_heads,
                        cfg.head_dim,
                        W,
                        cfg.rms_norm_eps,
                        cfg.use_gemma_norm
                    );
                    check_cuda(cudaGetLastError(), "ctx_kv_write_run_kernel");
                }
            }

            update_ring_state_run_kernel<<<1, 1, 0, stream>>>(
                d_ring_valid_start.as<int32_t>(),
                d_ring_valid_end.as<int32_t>(),
                slot,
                orig_first_pos,
                kept_first_pos,
                end_pos,
                W
            );
            check_cuda(cudaGetLastError(), "update_ring_state_run_kernel");

            idx = run_end;
        }
    }

    // 100% GPU-resident post-verify batched context KV commit (zero CPU sync, CUDA-Graph safe).
    // Precondition: callers must pass distinct active sequence slots in d_seq_slots (matching
    // qwen4_mtp::sequence_slots); out-of-range slots (< 0 or >= pool_capacity) are safely ignored.
    // verify_stride == 0 defaults to cfg.block_size; otherwise supports any uniform stride W + 1
    // (including partial blocks W < block_size - 1 and 31-token wide suffix stride = 32).
    void materialize_ctx_kv_verify_batch(
        cublasLtHandle_t lt,
        cudaStream_t stream,
        const __nv_bfloat16* d_aux_hidden,   // [B * stride, K * H] BF16
        int B,
        const int32_t* d_seq_slots,          // [B] int32 (<0 or >=pool_capacity skips)
        const int32_t* d_anchor_positions,   // [B] int32
        const uint32_t* d_accept_counts,     // [B] uint32 (1 <= A <= stride)
        int verify_stride = 0
    ) {
        if (!finalized) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_verify_batch called before finalize()");
        }
        if (B <= 0) return;
        if (B > cfg.max_batch) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_verify_batch: B > max_batch");
        }
        if (pool_capacity <= 0) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_verify_batch: ring KV pool is empty");
        }
        const int stride = (verify_stride == 0) ? cfg.block_size : verify_stride;
        if (stride < 1) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_verify_batch: verify_stride must be >= 1");
        }
        const int64_t M64 = static_cast<int64_t>(B) * static_cast<int64_t>(stride);
        if (M64 > static_cast<int64_t>(ctx_chunk_rows)) {
            throw std::runtime_error("DFlash2Engine::materialize_ctx_kv_verify_batch: B * verify_stride exceeds ctx_chunk_rows");
        }

        const int M = static_cast<int>(M64);
        const int H = cfg.hidden_size;
        const int K_ctx = cfg.num_context_features;
        const int Q = cfg.q_dim();
        const int KV = cfg.kv_dim();

        // ctx_hidden = RMSNorm(aux_hidden @ fc^T, hidden_norm, eps)
        gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                       M, H, K_ctx * H,
                       d_aux_hidden, fc_weight.as<__nv_bfloat16>(), ws_ctx_hidden.as<__nv_bfloat16>());
        rmsnorm_kernel<<<M, 256, 0, stream>>>(
            ws_ctx_hidden.as<__nv_bfloat16>(),
            hidden_norm.as<__nv_bfloat16>(),
            ws_ctx_hidden.as<__nv_bfloat16>(),
            H, cfg.rms_norm_eps, cfg.use_gemma_norm
        );
        check_cuda(cudaGetLastError(), "dflash2 verify ctx hidden_norm");

        for (int d = 0; d < cfg.num_hidden_layers; ++d) {
            const auto& lw = layers[static_cast<size_t>(d)];
            const __nv_bfloat16* kv_w = lw.qkv_proj.as<__nv_bfloat16>() + static_cast<size_t>(Q) * H;
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, 2 * KV, H,
                           ws_ctx_hidden.as<__nv_bfloat16>(), kv_w, ws_ctx_kv.as<__nv_bfloat16>());
            dim3 grid(cfg.num_key_value_heads, M);
            ctx_kv_write_verify_batch_kernel<<<grid, 32, 0, stream>>>(
                ws_ctx_kv.as<__nv_bfloat16>(),
                lw.k_norm.as<__nv_bfloat16>(),
                d_inv_freq.as<double>(),
                d_seq_slots,
                d_anchor_positions,
                d_accept_counts,
                k_ring[static_cast<size_t>(d)].as<__nv_bfloat16>(),
                v_ring[static_cast<size_t>(d)].as<__nv_bfloat16>(),
                pool_capacity,
                cfg.num_key_value_heads,
                cfg.head_dim,
                stride,
                cfg.sliding_window,
                cfg.rms_norm_eps,
                cfg.use_gemma_norm
            );
            check_cuda(cudaGetLastError(), "ctx_kv_write_verify_batch_kernel");
        }

        const int grid_b = (B + 31) / 32;
        update_ring_state_verify_batch_kernel<<<grid_b, 32, 0, stream>>>(
            d_seq_slots,
            d_anchor_positions,
            d_accept_counts,
            d_ring_valid_start.as<int32_t>(),
            d_ring_valid_end.as<int32_t>(),
            B,
            pool_capacity,
            stride,
            cfg.sliding_window
        );
        check_cuda(cudaGetLastError(), "update_ring_state_verify_batch_kernel");
    }

    // ========================================================================
    // Parallel Block Forward (CUDA-Graph Capturable)
    // ========================================================================

    // Convenience helper to build [B * block_size, H] BF16 embeddings for [anchor, MASK, ..., MASK]
    // from target embed_tokens (FP16 or BF16).
    template <typename T>
    void gather_block_embeds(
        cudaStream_t stream,
        const T* d_embed_table,
        const uint32_t* d_anchor_tokens,
        int B,
        __nv_bfloat16* d_out_block_embeds
    ) const {
        if (B <= 0) return;
        const int M = B * cfg.block_size;
        gather_block_embeds_kernel<T><<<M, 256, 0, stream>>>(
            d_embed_table,
            d_anchor_tokens,
            static_cast<uint32_t>(cfg.mask_token_id),
            d_out_block_embeds,
            B,
            cfg.block_size,
            cfg.hidden_size,
            cfg.vocab_size
        );
        check_cuda(cudaGetLastError(), "gather_block_embeds_kernel");
    }

    // Runs the full DFlash2 backbone over [B * block_size, H] BF16 input embeddings.
    // Outputs:
    //   d_out_pred_bf16 [B * (block_size - 1), H] BF16 (optional; skipping slot 0 per block)
    //   d_out_pred_fp16 [B * (block_size - 1), H] FP16 (optional; for target FP16/EXL3 lm_head)
    //   d_out_full_bf16 [B * block_size, H] BF16 (optional; all block rows after final norm)
    void forward_block(
        cublasLtHandle_t lt,
        cudaStream_t stream,
        int B,
        const __nv_bfloat16* d_block_embeds, // [B * block_size, H] BF16
        const int32_t* d_seq_slots,          // [B] int32 (<0 skips ctx ring)
        const int32_t* d_anchor_positions,   // [B] int32
        __nv_bfloat16* d_out_pred_bf16,      // [B * (block_size - 1), H] BF16 (nullable)
        __half* d_out_pred_fp16 = nullptr,   // [B * (block_size - 1), H] FP16 (nullable)
        __nv_bfloat16* d_out_full_bf16 = nullptr // [B * block_size, H] BF16 (nullable)
    ) {
        if (!finalized) {
            throw std::runtime_error("DFlash2Engine::forward_block called before finalize()");
        }
        if (B <= 0) return;
        if (B > cfg.max_batch) {
            throw std::runtime_error("DFlash2Engine::forward_block: B > max_batch");
        }

        const int M = B * cfg.block_size;
        const int H = cfg.hidden_size;
        const int I = cfg.intermediate_size;
        const int Q = cfg.q_dim();
        const int KV = cfg.kv_dim();
        const int taps = cfg.conv_kernel_size;
        const int G = cfg.num_conv_groups();
        const int GS = cfg.conv_group_size;
        const int conv_out = cfg.conv_proj_out();
        const size_t shmem_rmsnorm = static_cast<size_t>(H) * sizeof(float);

        __nv_bfloat16* res = ws_res.as<__nv_bfloat16>();
        __nv_bfloat16* h = ws_h.as<__nv_bfloat16>();
        __nv_bfloat16* h_conv = ws_h_conv.as<__nv_bfloat16>();
        __nv_bfloat16* sub_out = ws_sub_out.as<__nv_bfloat16>();
        __nv_bfloat16* conv_c = ws_conv_c.as<__nv_bfloat16>();
        __nv_bfloat16* qkv = ws_qkv.as<__nv_bfloat16>();
        __nv_bfloat16* q_buf = ws_q.as<__nv_bfloat16>();
        __nv_bfloat16* k_buf = ws_k.as<__nv_bfloat16>();
        __nv_bfloat16* v_buf = ws_v.as<__nv_bfloat16>();
        __nv_bfloat16* attn_o = ws_attn_o.as<__nv_bfloat16>();
        __nv_bfloat16* gate_up = ws_gate_up.as<__nv_bfloat16>();
        __nv_bfloat16* mlp_act = ws_mlp_act.as<__nv_bfloat16>();

        // Layer 0 entry: res = x; h = rmsnorm(x, layers[0].input_layernorm).
        check_cuda(cudaMemcpyAsync(res, d_block_embeds, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream), "dflash2 copy initial res");
        rmsnorm_kernel<<<M, 256, 0, stream>>>(
            res,
            layers[0].input_layernorm.as<__nv_bfloat16>(),
            h,
            H, cfg.rms_norm_eps, cfg.use_gemma_norm
        );
        check_cuda(cudaGetLastError(), "dflash2 layer0 input_layernorm");

        for (int d = 0; d < cfg.num_hidden_layers; ++d) {
            const auto& lw = layers[static_cast<size_t>(d)];

            // 1. Attention dynamic grouped conv prepare.
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, conv_out, H,
                           h, lw.attn_conv_proj.as<__nv_bfloat16>(), conv_c);
            conv_prepare_kernel<<<M, 256, 0, stream>>>(
                conv_c, h, lw.attn_conv_base.as<__nv_bfloat16>(), h_conv,
                H, cfg.block_size, taps, G, GS
            );
            check_cuda(cudaGetLastError(), "dflash2 attn conv_prepare");

            // 2. QKV projection + QK-Norm + full NeoX RoPE.
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, Q + 2 * KV, H,
                           h_conv, lw.qkv_proj.as<__nv_bfloat16>(), qkv);
            dim3 qk_grid(cfg.num_attention_heads + cfg.num_key_value_heads, M);
            qkv_norm_rope_block_kernel<<<qk_grid, 32, 0, stream>>>(
                qkv,
                lw.q_norm.as<__nv_bfloat16>(),
                lw.k_norm.as<__nv_bfloat16>(),
                d_inv_freq.as<double>(),
                d_anchor_positions,
                q_buf, k_buf, v_buf,
                cfg.num_attention_heads, cfg.num_key_value_heads,
                cfg.head_dim, cfg.block_size, cfg.rms_norm_eps, cfg.use_gemma_norm
            );
            check_cuda(cudaGetLastError(), "dflash2 qkv_norm_rope_block");

            // 3. Causal sliding-window GQA over ring ctx KV + local block KV.
            dim3 attn_grid(cfg.num_attention_heads, M);
            const __nv_bfloat16* kr = (pool_capacity > 0) ? k_ring[static_cast<size_t>(d)].as<__nv_bfloat16>() : nullptr;
            const __nv_bfloat16* vr = (pool_capacity > 0) ? v_ring[static_cast<size_t>(d)].as<__nv_bfloat16>() : nullptr;
            const int32_t* vs = (pool_capacity > 0) ? d_ring_valid_start.as<int32_t>() : nullptr;
            const int32_t* ve = (pool_capacity > 0) ? d_ring_valid_end.as<int32_t>() : nullptr;
            if (cfg.head_dim == 128) {
                swa_causal_attn_d128_kernel<<<attn_grid, 256, 0, stream>>>(
                    q_buf, k_buf, v_buf, kr, vr,
                    d_seq_slots, d_anchor_positions, vs, ve,
                    attn_o,
                    pool_capacity,
                    cfg.num_attention_heads, cfg.num_key_value_heads,
                    cfg.block_size, cfg.sliding_window, cfg.is_causal
                );
            } else {
                swa_causal_attn_generic_kernel<<<attn_grid, 128, 0, stream>>>(
                    q_buf, k_buf, v_buf, kr, vr,
                    d_seq_slots, d_anchor_positions, vs, ve,
                    attn_o,
                    pool_capacity,
                    cfg.num_attention_heads, cfg.num_key_value_heads,
                    cfg.head_dim, cfg.block_size, cfg.sliding_window, cfg.is_causal
                );
            }
            check_cuda(cudaGetLastError(), "dflash2 swa_causal_attn");

            // 4. O projection.
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, H, Q,
                           attn_o, lw.o_proj.as<__nv_bfloat16>(), sub_out);

            // 5. Attention conv finish + residual add + post_attention_layernorm.
            const __nv_bfloat16* attn_base1 =
                lw.attn_conv_base.as<__nv_bfloat16>() + static_cast<size_t>(taps) * H;
            conv_finish_add_rmsnorm_kernel<<<M, 256, shmem_rmsnorm, stream>>>(
                sub_out, conv_c, attn_base1, res,
                lw.post_attention_layernorm.as<__nv_bfloat16>(),
                res, h,
                H, cfg.block_size, taps, G, GS, cfg.rms_norm_eps, cfg.use_gemma_norm
            );
            check_cuda(cudaGetLastError(), "dflash2 attn conv_finish_add_rmsnorm");

            // 6. MLP dynamic grouped conv prepare.
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, conv_out, H,
                           h, lw.mlp_conv_proj.as<__nv_bfloat16>(), conv_c);
            conv_prepare_kernel<<<M, 256, 0, stream>>>(
                conv_c, h, lw.mlp_conv_base.as<__nv_bfloat16>(), h_conv,
                H, cfg.block_size, taps, G, GS
            );
            check_cuda(cudaGetLastError(), "dflash2 mlp conv_prepare");

            // 7. SwiGLU MLP: down_proj(silu(gate) * up).
            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, 2 * I, H,
                           h_conv, lw.gate_up_proj.as<__nv_bfloat16>(), gate_up);
            const size_t total_act = static_cast<size_t>(M) * I;
            const int act_blocks = static_cast<int>((total_act + 255) / 256);
            silu_mul_kernel<<<act_blocks, 256, 0, stream>>>(gate_up, mlp_act, M, I);
            check_cuda(cudaGetLastError(), "dflash2 silu_mul");

            gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                           M, H, I,
                           mlp_act, lw.down_proj.as<__nv_bfloat16>(), sub_out);

            // 8. MLP conv finish + residual add + next layer input_layernorm (or final norm).
            const __nv_bfloat16* mlp_base1 =
                lw.mlp_conv_base.as<__nv_bfloat16>() + static_cast<size_t>(taps) * H;
            const bool is_last = (d + 1 == cfg.num_hidden_layers);
            const __nv_bfloat16* next_norm_w = is_last
                ? norm.as<__nv_bfloat16>()
                : layers[static_cast<size_t>(d + 1)].input_layernorm.as<__nv_bfloat16>();
            __nv_bfloat16* next_y = (is_last && d_out_full_bf16) ? d_out_full_bf16 : h;
            conv_finish_add_rmsnorm_kernel<<<M, 256, shmem_rmsnorm, stream>>>(
                sub_out, conv_c, mlp_base1, res,
                next_norm_w,
                res, next_y,
                H, cfg.block_size, taps, G, GS, cfg.rms_norm_eps, cfg.use_gemma_norm
            );
            check_cuda(cudaGetLastError(), "dflash2 mlp conv_finish_add_rmsnorm");
        }

        // Extract prediction rows (slots 1..block_size-1 per sequence, skipping anchor slot 0).
        if (d_out_pred_bf16 || d_out_pred_fp16) {
            const __nv_bfloat16* final_h = d_out_full_bf16 ? d_out_full_bf16 : h;
            const int pred_rows = B * cfg.pred_slots();
            extract_pred_rows_kernel<<<pred_rows, 256, 0, stream>>>(
                final_h, d_out_pred_bf16, d_out_pred_fp16, B, cfg.block_size, H
            );
            check_cuda(cudaGetLastError(), "dflash2 extract_pred_rows");
        }
    }

    // ========================================================================
    // Candidate Top-K Extraction & Path Selector Walk (CUDA-Graph Capturable)
    // ========================================================================

    template <typename T>
    void extract_topk_candidates(
        cudaStream_t stream,
        const T* d_logits,          // [N_rows, V] FP16 or BF16
        int N_rows,
        int V,
        uint32_t* d_cand_ids,       // [N_rows, K] uint32
        float* d_unary_vals,        // [N_rows, K] float32
        float output_multiplier,
        float softcap
    ) {
        if (!finalized) {
            throw std::runtime_error("DFlash2Engine::extract_topk_candidates called before finalize()");
        }
        if (N_rows <= 0) return;
        const int K = cfg.selector_top_k;
        // Clamp scanned columns to cfg.vocab_size so padded target logits never emit IDs >= vocab_size.
        const int scan_v = std::min(V, cfg.vocab_size);
        if (scan_v < K) {
            throw std::runtime_error("DFlash2Engine::extract_topk_candidates: V < selector_top_k");
        }
        const int num_chunks = (scan_v + TOPK_CHUNK_ELEMS - 1) / TOPK_CHUNK_ELEMS;
        if (N_rows > ws_topk_max_rows || num_chunks > ws_topk_max_chunks) {
            throw std::runtime_error("DFlash2Engine::extract_topk_candidates: exceeds pre-allocated workspace capacity");
        }

        dim3 grid1(num_chunks, N_rows);
        topk_stage1_kernel<T><<<grid1, TOPK_STAGE1_THREADS, 0, stream>>>(
            d_logits,
            ws_topk_vals.as<float>(),
            ws_topk_ids.as<uint32_t>(),
            V, scan_v, K, num_chunks
        );
        check_cuda(cudaGetLastError(), "dflash2 topk_stage1");

        topk_stage2_kernel<<<N_rows, TOPK_STAGE1_THREADS, 0, stream>>>(
            ws_topk_vals.as<float>(),
            ws_topk_ids.as<uint32_t>(),
            d_cand_ids,
            d_unary_vals,
            num_chunks * K,
            K,
            output_multiplier,
            softcap
        );
        check_cuda(cudaGetLastError(), "dflash2 topk_stage2");
    }

    void selector_score_and_walk(
        cublasLtHandle_t lt,
        cudaStream_t stream,
        int B,
        const __nv_bfloat16* d_pred_hidden_bf16, // [B * (block_size - 1), H] BF16
        const uint32_t* d_anchor_tokens,         // [B] uint32
        const uint32_t* d_cand_ids,              // [B, block_size - 1, K] uint32
        const float* d_unary_vals,               // [B, block_size - 1, K] float32
        const float* d_temperatures,             // [B] float32
        const uint8_t* d_greedy_mask,            // [B] uint8 (nonzero => greedy)
        const uint64_t* d_rng_seeds,             // [B] uint64 (nullable when greedy or d_uniforms set)
        const uint64_t* d_rng_steps,             // [B] uint64 (nullable when greedy or d_uniforms set)
        uint32_t* d_out_draft_tokens,            // [B, block_size - 1] uint32
        float* d_out_q_rows,                     // [B, block_size - 1, K] float32
        const float* d_uniforms = nullptr        // Optional [B, block_size - 1] float32 for deterministic tests
    ) {
        if (!finalized) {
            throw std::runtime_error("DFlash2Engine::selector_score_and_walk called before finalize()");
        }
        if (B <= 0) return;
        if (B > cfg.max_batch) {
            throw std::runtime_error("DFlash2Engine::selector_score_and_walk: B > max_batch");
        }

        const int S = cfg.pred_slots();
        const int K = cfg.selector_top_k;
        const int R = cfg.selector_rank;
        const int H = cfg.hidden_size;

        // Step 1: proj_h = pred_hidden @ hidden_projection^T -> [B * S, R] BF16.
        gemm_cache.run(lt, stream, ws_cublaslt.ptr, CUBLASLT_WS_BYTES,
                       B * S, R, H,
                       d_pred_hidden_bf16, sel_hidden_proj.as<__nv_bfloat16>(),
                       ws_sel_proj_h.as<__nv_bfloat16>());

        // Step 2: Score K x K transition lattice.
        dim3 score_grid(S, B);
        selector_score_lattice_kernel<<<score_grid, 256, 0, stream>>>(
            sel_pred_codebook.as<__nv_bfloat16>(),
            sel_succ_codebook.as<__nv_bfloat16>(),
            ws_sel_proj_h.as<__nv_bfloat16>(),
            d_anchor_tokens,
            d_cand_ids,
            d_unary_vals,
            ws_sel_scores.as<float>(),
            S, K, R, cfg.vocab_size
        );
        check_cuda(cudaGetLastError(), "dflash2 selector_score_lattice");

        // Step 3: S-step walk (1 warp per sequence).
        selector_walk_kernel<<<B, 32, 0, stream>>>(
            ws_sel_scores.as<float>(),
            d_cand_ids,
            d_temperatures,
            d_greedy_mask,
            d_rng_seeds,
            d_rng_steps,
            d_uniforms,
            d_out_draft_tokens,
            d_out_q_rows,
            S, K
        );
        check_cuda(cudaGetLastError(), "dflash2 selector_walk");
    }
};

} // namespace qwen4_dflash2
