#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {
namespace moe_prefetch {

// ============================================================================
// Cross-Layer (L-1) Async MoE Expert Prefetch & Optional Protected Tail Bonus
//
// Default path (100% mathematically lossless):
//   - At layer L (after Attention/GDN and mlp_hc produce sublayer_in [T, H]),
//     copies sublayer_in into a double-buffered prediction slot and records
//     input_ready[(L+1)%2] on compute_stream.
//   - On a dedicated non-blocking prefetch_stream, predicts layer L+1's top-K
//     experts using layer L+1's VRAM-resident router_gate, stages predicted
//     cold (offloaded host) experts into double-buffered GPU VRAM slots via a
//     vectorized uint4 copy kernel, publishes effective trellis pointer tables,
//     and records prefetch_done[(L+1)%2].
//   - Compute stream overlaps layer L MoE + layer L+1 Attention/GDN with the
//     asynchronous prefetch, waits on prefetch_done[(L+1)%2] before layer L+1
//     routed experts, and still routes strictly using layer L+1's true router.
//     Predicted cold experts hit GPU staging slots; unpredicted cold experts
//     fall back seamlessly to mapped pinned host pointers (bit-exact).
//   - 100% GPU-autonomous (zero host sync) and CUDA Graph fork/join safe.
//
// Optional approximate path (disabled by default; PERFUSE_MOE_CACHE_BONUS=1):
//   - Protected Tail Cache Bonus: locks the top-`protected_k` (default 4)
//     experts strictly by raw router logits, adds a bounded per-layer adaptive
//     cache bonus `layer_bonus[l] in [0, max_bonus]` to GPU-resident/staged
//     experts only for the remaining K - protected_k tail slots, normalizes
//     softmax weights strictly using raw logits, and updates `layer_bonus[l]`
//     closed-loop on-device without CPU sync.
// ============================================================================

constexpr int MAX_PREFETCH_T = 32;
constexpr int MAX_EXPERTS = 512;
constexpr int MAX_TOPK = 16;
constexpr int COPY_GRID_CTAS = 16;

namespace detail {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("moe_prefetch ") + what + ": " + cudaGetErrorString(err));
    }
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) {
        o.ptr = nullptr;
        o.bytes = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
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

    bool ensure(size_t n) {
        if (n <= bytes) return false;
        reset();
        if (n > 0) {
            check_cuda(cudaMalloc(&ptr, n), "cudaMalloc");
            bytes = n;
        }
        return true;
    }

    template <typename T>
    T* as() const {
        return reinterpret_cast<T*>(ptr);
    }
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_argmax(float& val, int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, val, offset);
        int oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ float dot_vec8(uint4 xv, uint4 wv) {
    const __half2* hx = reinterpret_cast<const __half2*>(&xv);
    const __half2* hw = reinterpret_cast<const __half2*>(&wv);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __half22float2(hx[i]);
        float2 fw = __half22float2(hw[i]);
        acc = fmaf(fx.x, fw.x, acc);
        acc = fmaf(fx.y, fw.y, acc);
    }
    return acc;
}

__device__ __forceinline__ uint64_t topk_key(float v, int idx) {
    float c = isnan(v) ? -INFINITY : (v + 0.0f);
    uint32_t u = __float_as_uint(c);
    uint32_t ordered = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    uint32_t inv_idx = 0xffffffffu - static_cast<uint32_t>(idx);
    return (static_cast<uint64_t>(ordered) << 32) | inv_idx;
}

__device__ __forceinline__ uint64_t bitonic_cas(uint64_t val, int stride, bool keep_max) {
    uint64_t other = __shfl_xor_sync(0xffffffffu, val, stride);
    return keep_max ? max(val, other) : min(val, other);
}

__device__ __forceinline__ uint64_t bitonic_sort8_desc(uint64_t k, int lane) {
    k = bitonic_cas(k, 4, (lane & 4) == 0);
    k = bitonic_cas(k, 2, (lane & 2) == 0);
    k = bitonic_cas(k, 1, (lane & 1) == 0);
    return k;
}

inline int parse_env_int(const char* name, int fallback) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (!end || *end != '\0' || v < INT_MIN || v > INT_MAX) {
        throw std::runtime_error(std::string("invalid integer env var ") + name + "=" + s);
    }
    return static_cast<int>(v);
}

inline float parse_env_float(const char* name, float fallback) {
    const char* s = std::getenv(name);
    if (!s || !*s) return fallback;
    char* end = nullptr;
    float v = std::strtof(s, &end);
    if (!end || *end != '\0' || !std::isfinite(v)) {
        throw std::runtime_error(std::string("invalid float env var ") + name + "=" + s);
    }
    return v;
}

} // namespace detail

// ============================================================================
// Configuration
// ============================================================================

struct PrefetchConfig {
    bool enable_prefetch = true;
    int max_slots = 0; // 0 = auto min(2 * K, max_cold_in_any_layer)
    bool enable_stats = false;
};

struct BonusConfig {
    bool enabled = false;        // Disabled by default (lossless routing)
    int protected_k = 4;         // Top-protected_k experts locked strictly by raw logits
    float max_bonus = 0.35f;     // Hard upper clamp for adaptive per-layer cache bonus
    float target_misses = 1.0f;  // Target cold misses per token for closed-loop control
    float step_up = 0.02f;       // Bonus increment when misses > target_misses
    float step_down = 0.01f;     // Bonus decrement when misses < target_misses
};

inline void load_config_from_env(PrefetchConfig& pcfg, BonusConfig& bcfg) {
    pcfg.enable_prefetch = detail::parse_env_int("PERFUSE_MOE_PREFETCH", 1) != 0;
    pcfg.max_slots = detail::parse_env_int("PERFUSE_MOE_PREFETCH_SLOTS", 0);
    if (pcfg.max_slots < 0) {
        throw std::runtime_error("PERFUSE_MOE_PREFETCH_SLOTS must be >= 0");
    }
    pcfg.enable_stats = detail::parse_env_int("PERFUSE_MOE_PREFETCH_STATS", 0) != 0;

    bcfg.enabled = detail::parse_env_int("PERFUSE_MOE_CACHE_BONUS", 0) != 0;
    bcfg.protected_k = detail::parse_env_int("PERFUSE_MOE_BONUS_PROTECTED_K", 4);
    bcfg.max_bonus = detail::parse_env_float("PERFUSE_MOE_BONUS_MAX", 0.35f);
    bcfg.target_misses = detail::parse_env_float("PERFUSE_MOE_BONUS_TARGET_MISSES", 1.0f);
    bcfg.step_up = detail::parse_env_float("PERFUSE_MOE_BONUS_STEP_UP", 0.02f);
    bcfg.step_down = detail::parse_env_float("PERFUSE_MOE_BONUS_STEP_DOWN", 0.01f);
    if (bcfg.protected_k < 0 || bcfg.max_bonus < 0.0f || bcfg.target_misses < 0.0f ||
        bcfg.step_up < 0.0f || bcfg.step_down < 0.0f) {
        throw std::runtime_error("PERFUSE_MOE_BONUS_* parameters must be non-negative");
    }
}

// ============================================================================
// Pluggable Layer & Sink Interfaces
// ============================================================================

struct LayerExpertSpec {
    const uint32_t* const* base_gate_ptrs = nullptr; // [E] device ptr array
    const uint32_t* const* base_up_ptrs = nullptr;   // [E] device ptr array
    const uint32_t* const* base_down_ptrs = nullptr; // [E] device ptr array
    std::vector<uint8_t> static_resident;            // [E] 1=VRAM, 0=mapped host
    std::vector<uint32_t> gate_bytes;                // [E] trellis byte length (multiple of 16)
    std::vector<uint32_t> up_bytes;                  // [E]
    std::vector<uint32_t> down_bytes;                // [E]
};

struct LayerExpertMeta {
    const uint32_t* const* base_gate_ptrs = nullptr; // [E]
    const uint32_t* const* base_up_ptrs = nullptr;   // [E]
    const uint32_t* const* base_down_ptrs = nullptr; // [E]
    const uint8_t* static_resident = nullptr;        // [E]
    const uint32_t* gate_u4 = nullptr;               // [E]
    const uint32_t* up_u4 = nullptr;                 // [E]
    const uint32_t* down_u4 = nullptr;               // [E]
    bool has_cold = false;
};

struct EffectiveExpertView {
    const uint32_t* const* gate_ptrs = nullptr; // [E]
    const uint32_t* const* up_ptrs = nullptr;   // [E]
    const uint32_t* const* down_ptrs = nullptr; // [E]
    const uint8_t* resident = nullptr;          // [E] 1=VRAM/staged, 0=host
};

struct PrefetchStats {
    uint64_t total_routes = 0;
    uint64_t pred_hits = 0;
    uint64_t cold_routes = 0;
    uint64_t cold_prefetch_hits = 0;
    uint64_t total_layer_steps = 0;
    uint64_t total_cold_staged = 0;

    double topk_recall() const {
        return total_routes ? (100.0 * static_cast<double>(pred_hits) / static_cast<double>(total_routes)) : 0.0;
    }
    double cold_hit_rate() const {
        return cold_routes ? (100.0 * static_cast<double>(cold_prefetch_hits) / static_cast<double>(cold_routes)) : 0.0;
    }
};

// ============================================================================
// Prediction Router Kernels (Standalone, Zero Workspace, Stream/Graph Safe)
// ============================================================================

// Computes FP32 router logits [T, E] on prefetch_stream without sharing cuBLAS workspace.
// Grid: (E, ceil(T / MT)), Block: 128.
template <int MT>
__global__ void moe_prefetch_router_logits_kernel(
    const __half* __restrict__ x,      // [T, H]
    const __half* __restrict__ gate_w, // [E, H]
    float* __restrict__ logits,        // [T, E]
    int T, int H, int E
) {
    constexpr int BLOCK = 128;
    constexpr int NUM_WARPS = BLOCK / 32;
    const int e = blockIdx.x;
    const int t0 = blockIdx.y * MT;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const __half* wr = gate_w + static_cast<size_t>(e) * H;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const bool vec8_ok = ((H & 7) == 0) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(wr) & 15u) == 0u);
    if (vec8_ok) {
        const int vec_h = H >> 3;
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        for (int i = tid; i < vec_h; i += BLOCK) {
            const uint4 wv = __ldcs(wr4 + i);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int t = t0 + m;
                if (t < T) {
                    const uint4 xv = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H)[i];
                    acc[m] += detail::dot_vec8(xv, wv);
                }
            }
        }
    } else {
        for (int d = tid; d < H; d += BLOCK) {
            const float wv = __half2float(wr[d]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int t = t0 + m;
                if (t < T) {
                    acc[m] = fmaf(__half2float(x[static_cast<size_t>(t) * H + d]), wv, acc[m]);
                }
            }
        }
    }

    __shared__ float smem[MT][NUM_WARPS];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = detail::warp_reduce_sum(acc[m]);
        if (lane == 0) smem[m][wid] = s;
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int t = t0 + m;
            if (t < T) {
                const float v = detail::warp_reduce_sum((lane < NUM_WARPS) ? smem[m][lane] : 0.0f);
                if (lane == 0) logits[static_cast<size_t>(t) * E + e] = v;
            }
        }
    }
}

// Top-K index selection for prefetch prediction (no softmax required).
// Supports E <= 512, K <= 16. Grid: T, Block: 256.
template <bool FAST_E256_K8>
__global__ void moe_prefetch_topk_kernel(
    const float* __restrict__ logits, // [T, E]
    int32_t* __restrict__ topk_idx,   // [T, K]
    int E, int K
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(t) * E;

    if constexpr (FAST_E256_K8) {
        const float v = (tid < E) ? row[tid] : -INFINITY;
        const int idx = (tid < E) ? tid : INT_MAX;
        uint64_t k = detail::topk_key(v, idx);

        #pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool asc = (size < 32) && ((lane & size) != 0);
            #pragma unroll
            for (int stride = size >> 1; stride >= 1; stride >>= 1) {
                const bool lo = ((lane & stride) == 0);
                k = detail::bitonic_cas(k, stride, lo != asc);
            }
        }

        __shared__ uint64_t sh_key[64];
        if (lane < 8) sh_key[wid * 8 + lane] = k;
        __syncthreads();

        if (wid == 0) {
            const int g = lane >> 3;
            const int i = lane & 7;
            uint64_t a = sh_key[g * 8 + i];
            uint64_t b = sh_key[(g + 4) * 8 + (7 - i)];
            k = detail::bitonic_sort8_desc(max(a, b), lane);
            k = detail::bitonic_sort8_desc(max(k, __shfl_xor_sync(0xffffffffu, k, 15)), lane);
            k = detail::bitonic_sort8_desc(max(k, __shfl_xor_sync(0xffffffffu, k, 23)), lane);
            if (lane < K) {
                topk_idx[static_cast<size_t>(t) * K + lane] =
                    static_cast<int32_t>(0xffffffffu - static_cast<uint32_t>(k));
            }
        }
        return;
    }

    auto load_logit = [&](int e) -> float {
        if (e >= E) return -INFINITY;
        float v = row[e];
        return isnan(v) ? -INFINITY : v;
    };
    const int e0 = tid;
    const int e1 = tid + 256;
    float v0 = load_logit(e0);
    int i0 = (e0 < E) ? e0 : INT_MAX;
    float v1 = load_logit(e1);
    int i1 = (e1 < E) ? e1 : INT_MAX;

    __shared__ float sh_val[128];
    __shared__ int sh_idx[128];

    for (int k = 0; k < K; ++k) {
        float bv = v0;
        int bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) {
            bv = v1;
            bi = i1;
        }
        detail::warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            sh_val[wid * K + k] = bv;
            sh_idx[wid * K + k] = bi;
        }
        if (i0 == bi) { v0 = -INFINITY; i0 = INT_MAX; }
        if (i1 == bi) { v1 = -INFINITY; i1 = INT_MAX; }
    }
    __syncthreads();

    if (wid == 0) {
        const int n_cand = 8 * K;
        float cv[4];
        int ci[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int pos = lane + j * 32;
            cv[j] = (pos < n_cand) ? sh_val[pos] : -INFINITY;
            ci[j] = (pos < n_cand) ? sh_idx[pos] : INT_MAX;
        }
        int my_idx = 0;
        for (int k = 0; k < K; ++k) {
            float bv = cv[0];
            int bi = ci[0];
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (cv[j] > bv || (cv[j] == bv && ci[j] < bi)) {
                    bv = cv[j];
                    bi = ci[j];
                }
            }
            detail::warp_reduce_argmax(bv, bi);
            if (lane == k) my_idx = bi;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (ci[j] == bi) { cv[j] = -INFINITY; ci[j] = INT_MAX; }
            }
        }
        if (lane < K) {
            topk_idx[static_cast<size_t>(t) * K + lane] = my_idx;
        }
    }
}

inline void launch_predict_topk(
    cudaStream_t stream,
    const __half* x,
    const __half* router_gate,
    float* logits_buf,
    int32_t* pred_topk_idx,
    int T, int H, int E, int K
) {
    if (T <= 0 || E <= 0 || K <= 0) return;
    if (T == 1) {
        moe_prefetch_router_logits_kernel<1><<<dim3(E, 1), 128, 0, stream>>>(
            x, router_gate, logits_buf, T, H, E);
    } else if (T <= 4) {
        moe_prefetch_router_logits_kernel<4><<<dim3(E, 1), 128, 0, stream>>>(
            x, router_gate, logits_buf, T, H, E);
    } else {
        moe_prefetch_router_logits_kernel<8><<<dim3(E, (T + 7) / 8), 128, 0, stream>>>(
            x, router_gate, logits_buf, T, H, E);
    }
    detail::check_cuda(cudaGetLastError(), "moe_prefetch_router_logits_kernel");

    if (E <= 256 && K <= 8) {
        moe_prefetch_topk_kernel<true><<<T, 256, 0, stream>>>(logits_buf, pred_topk_idx, E, K);
    } else {
        moe_prefetch_topk_kernel<false><<<T, 256, 0, stream>>>(logits_buf, pred_topk_idx, E, K);
    }
    detail::check_cuda(cudaGetLastError(), "moe_prefetch_topk_kernel");
}

// ============================================================================
// Built-in Double-Buffered GPU Staging Sink (GPU-Autonomous, CUDA Graph Safe)
// ============================================================================

// Step A: Initializes effective pointer/residency tables from layer base tables,
// deduplicates predicted cold experts up to max_slots, and patches effective tables
// to point cold staged experts to GPU staging slots. Grid: 1, Block: 256.
__global__ void moe_prefetch_plan_kernel(
    const uint32_t* const* __restrict__ base_gate_ptrs,
    const uint32_t* const* __restrict__ base_up_ptrs,
    const uint32_t* const* __restrict__ base_down_ptrs,
    const uint8_t* __restrict__ static_resident,
    const int32_t* __restrict__ pred_topk_idx,
    const uint32_t** __restrict__ eff_gate_ptrs,
    const uint32_t** __restrict__ eff_up_ptrs,
    const uint32_t** __restrict__ eff_down_ptrs,
    uint8_t* __restrict__ eff_resident,
    const uint4* __restrict__ staging_gate,
    const uint4* __restrict__ staging_up,
    const uint4* __restrict__ staging_down,
    size_t slot_gate_u4,
    size_t slot_up_u4,
    size_t slot_down_u4,
    int32_t* __restrict__ plan_experts,
    uint32_t* __restrict__ plan_count,
    int num_pred,
    int E,
    int max_slots
) {
    const int tid = threadIdx.x;
    __shared__ uint8_t s_seen[MAX_EXPERTS];

    for (int e = tid; e < E; e += blockDim.x) {
        eff_gate_ptrs[e] = base_gate_ptrs[e];
        eff_up_ptrs[e] = base_up_ptrs[e];
        eff_down_ptrs[e] = base_down_ptrs[e];
        eff_resident[e] = static_resident[e];
        s_seen[e] = 0;
    }
    __syncthreads();

    if (tid == 0) {
        int count = 0;
        for (int i = 0; i < num_pred && count < max_slots; ++i) {
            const int e = pred_topk_idx[i];
            if (e < 0 || e >= E) continue;
            if (static_resident[e] != 0 || s_seen[e] != 0) continue;
            s_seen[e] = 1;
            plan_experts[count] = e;
            eff_gate_ptrs[e] = reinterpret_cast<const uint32_t*>(
                staging_gate + static_cast<size_t>(count) * slot_gate_u4);
            eff_up_ptrs[e] = reinterpret_cast<const uint32_t*>(
                staging_up + static_cast<size_t>(count) * slot_up_u4);
            eff_down_ptrs[e] = reinterpret_cast<const uint32_t*>(
                staging_down + static_cast<size_t>(count) * slot_down_u4);
            eff_resident[e] = 1;
            ++count;
        }
        *plan_count = static_cast<uint32_t>(count);
    }
}

// Step B: Coalesced 128-bit uint4 copy from mapped pinned host trellises into GPU
// staging slots. Fixed grid (COPY_GRID_CTAS, 256) for CUDA Graph compatibility.
__global__ void moe_prefetch_copy_kernel(
    const uint32_t* const* __restrict__ base_gate_ptrs,
    const uint32_t* const* __restrict__ base_up_ptrs,
    const uint32_t* const* __restrict__ base_down_ptrs,
    const uint32_t* __restrict__ gate_u4,
    const uint32_t* __restrict__ up_u4,
    const uint32_t* __restrict__ down_u4,
    const int32_t* __restrict__ plan_experts,
    const uint32_t* __restrict__ plan_count,
    uint4* __restrict__ staging_gate,
    uint4* __restrict__ staging_up,
    uint4* __restrict__ staging_down,
    size_t slot_gate_u4,
    size_t slot_up_u4,
    size_t slot_down_u4
) {
    const uint32_t count = *plan_count;
    if (count == 0u) return;

    const size_t total_threads = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    auto copy_vec4 = [&](const uint32_t* src_raw, uint4* dst, uint32_t n_u4) {
        const uint4* src = reinterpret_cast<const uint4*>(src_raw);
        const size_t n = static_cast<size_t>(n_u4);
        size_t i = gid;
        for (; i + 3 * total_threads < n; i += 4 * total_threads) {
            const uint4 v0 = src[i];
            const uint4 v1 = src[i + total_threads];
            const uint4 v2 = src[i + 2 * total_threads];
            const uint4 v3 = src[i + 3 * total_threads];
            dst[i] = v0;
            dst[i + total_threads] = v1;
            dst[i + 2 * total_threads] = v2;
            dst[i + 3 * total_threads] = v3;
        }
        for (; i < n; i += total_threads) {
            dst[i] = src[i];
        }
    };

    for (uint32_t s = 0; s < count; ++s) {
        const int e = plan_experts[s];
        copy_vec4(base_gate_ptrs[e], staging_gate + static_cast<size_t>(s) * slot_gate_u4, gate_u4[e]);
        copy_vec4(base_up_ptrs[e], staging_up + static_cast<size_t>(s) * slot_up_u4, up_u4[e]);
        copy_vec4(base_down_ptrs[e], staging_down + static_cast<size_t>(s) * slot_down_u4, down_u4[e]);
    }
}

// Default pluggable sink: reusable double-buffered GPU staging slots shared across all layers.
// A dynamic LRU expert cache branch can implement the same 3-method Sink interface
// (enqueue_stage, effective_view, staged_count_ptr) to promote directly into LRU hot slots.
struct StagingPrefetchSink {
    struct SlotBuf {
        detail::DevBuf staging_gate; // [max_slots, slot_gate_u4] uint4
        detail::DevBuf staging_up;   // [max_slots, slot_up_u4] uint4
        detail::DevBuf staging_down; // [max_slots, slot_down_u4] uint4
        detail::DevBuf eff_gate;     // [E] const uint32_t*
        detail::DevBuf eff_up;       // [E] const uint32_t*
        detail::DevBuf eff_down;     // [E] const uint32_t*
        detail::DevBuf eff_resident; // [E] uint8_t
        detail::DevBuf plan_experts; // [max_slots] int32_t
        detail::DevBuf plan_count;   // [1] uint32_t
    };

    SlotBuf bufs[2];
    int max_slots = 0;
    size_t slot_gate_u4 = 0;
    size_t slot_up_u4 = 0;
    size_t slot_down_u4 = 0;
    size_t total_vram_bytes = 0;

    void init(int E, int slots, size_t max_gate_bytes, size_t max_up_bytes, size_t max_down_bytes) {
        reset();
        if (slots <= 0 || E <= 0) return;
        if ((max_gate_bytes % 16u) != 0u || (max_up_bytes % 16u) != 0u || (max_down_bytes % 16u) != 0u) {
            throw std::runtime_error("moe_prefetch trellis sizes must be multiples of 16 bytes");
        }
        max_slots = slots;
        slot_gate_u4 = max_gate_bytes / 16u;
        slot_up_u4 = max_up_bytes / 16u;
        slot_down_u4 = max_down_bytes / 16u;

        total_vram_bytes = 0;
        for (int b = 0; b < 2; ++b) {
            auto& sb = bufs[b];
            sb.staging_gate.ensure(static_cast<size_t>(max_slots) * max_gate_bytes);
            sb.staging_up.ensure(static_cast<size_t>(max_slots) * max_up_bytes);
            sb.staging_down.ensure(static_cast<size_t>(max_slots) * max_down_bytes);
            sb.eff_gate.ensure(static_cast<size_t>(E) * sizeof(const uint32_t*));
            sb.eff_up.ensure(static_cast<size_t>(E) * sizeof(const uint32_t*));
            sb.eff_down.ensure(static_cast<size_t>(E) * sizeof(const uint32_t*));
            sb.eff_resident.ensure(static_cast<size_t>(E) * sizeof(uint8_t));
            sb.plan_experts.ensure(static_cast<size_t>(max_slots) * sizeof(int32_t));
            sb.plan_count.ensure(sizeof(uint32_t));
            total_vram_bytes += sb.staging_gate.bytes + sb.staging_up.bytes + sb.staging_down.bytes +
                sb.eff_gate.bytes + sb.eff_up.bytes + sb.eff_down.bytes +
                sb.eff_resident.bytes + sb.plan_experts.bytes + sb.plan_count.bytes;
        }
    }

    void reset() {
        for (int b = 0; b < 2; ++b) {
            bufs[b].staging_gate.reset();
            bufs[b].staging_up.reset();
            bufs[b].staging_down.reset();
            bufs[b].eff_gate.reset();
            bufs[b].eff_up.reset();
            bufs[b].eff_down.reset();
            bufs[b].eff_resident.reset();
            bufs[b].plan_experts.reset();
            bufs[b].plan_count.reset();
        }
        max_slots = 0;
        slot_gate_u4 = slot_up_u4 = slot_down_u4 = 0;
        total_vram_bytes = 0;
    }

    void enqueue_stage(
        cudaStream_t stream,
        int /*target_layer*/,
        int buf_idx,
        const LayerExpertMeta& meta,
        const int32_t* pred_topk_idx,
        int num_pred,
        int E
    ) const {
        const auto& sb = bufs[buf_idx];
        moe_prefetch_plan_kernel<<<1, 256, 0, stream>>>(
            meta.base_gate_ptrs, meta.base_up_ptrs, meta.base_down_ptrs, meta.static_resident,
            pred_topk_idx,
            sb.eff_gate.as<const uint32_t*>(),
            sb.eff_up.as<const uint32_t*>(),
            sb.eff_down.as<const uint32_t*>(),
            sb.eff_resident.as<uint8_t>(),
            sb.staging_gate.as<uint4>(),
            sb.staging_up.as<uint4>(),
            sb.staging_down.as<uint4>(),
            slot_gate_u4, slot_up_u4, slot_down_u4,
            sb.plan_experts.as<int32_t>(),
            sb.plan_count.as<uint32_t>(),
            num_pred, E, max_slots);
        detail::check_cuda(cudaGetLastError(), "moe_prefetch_plan_kernel");

        moe_prefetch_copy_kernel<<<COPY_GRID_CTAS, 256, 0, stream>>>(
            meta.base_gate_ptrs, meta.base_up_ptrs, meta.base_down_ptrs,
            meta.gate_u4, meta.up_u4, meta.down_u4,
            sb.plan_experts.as<int32_t>(),
            sb.plan_count.as<uint32_t>(),
            sb.staging_gate.as<uint4>(),
            sb.staging_up.as<uint4>(),
            sb.staging_down.as<uint4>(),
            slot_gate_u4, slot_up_u4, slot_down_u4);
        detail::check_cuda(cudaGetLastError(), "moe_prefetch_copy_kernel");
    }

    EffectiveExpertView effective_view(int /*target_layer*/, int buf_idx) const {
        const auto& sb = bufs[buf_idx];
        return EffectiveExpertView{
            sb.eff_gate.as<const uint32_t*>(),
            sb.eff_up.as<const uint32_t*>(),
            sb.eff_down.as<const uint32_t*>(),
            sb.eff_resident.as<uint8_t>()
        };
    }

    const uint32_t* staged_count_ptr(int buf_idx) const {
        return bufs[buf_idx].plan_count.as<uint32_t>();
    }
};

// ============================================================================
// Optional Protected Tail Cache Bonus Kernels (Default OFF)
// ============================================================================

// Selects top-`protected_k` strictly by raw logits, then fills the remaining
// K - protected_k tail slots using `raw_logit + (is_resident[e] ? bonus : 0)`.
// Softmax weights are always computed strictly from the unboosted raw logits.
// Grid: T, Block: 256. Supports E <= 512, K <= 16.
__global__ void moe_router_topk_softmax_bonus_kernel(
    const float* __restrict__ logits,       // [T, E]
    const uint8_t* __restrict__ is_resident,// [E]
    const float* __restrict__ layer_bonus,  // [1]
    int32_t* __restrict__ topk_idx,         // [T, K]
    float* __restrict__ topk_w,             // [T, K]
    int E, int K, int protected_k, float max_bonus
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* row = logits + static_cast<size_t>(t) * E;

    auto load_raw = [&](int e) -> float {
        if (e >= E) return -INFINITY;
        float v = row[e];
        return isnan(v) ? -INFINITY : v;
    };

    const int e0 = tid;
    const int e1 = tid + 256;
    const float raw0 = load_raw(e0);
    const float raw1 = load_raw(e1);
    const uint8_t res0 = (e0 < E) ? is_resident[e0] : 0u;
    const uint8_t res1 = (e1 < E) ? is_resident[e1] : 0u;
    bool avail0 = (e0 < E);
    bool avail1 = (e1 < E);

    const int pk = min(max(protected_k, 0), K);
    const float mb = fmaxf(max_bonus, 0.0f);
    const float bonus = fminf(fmaxf(*layer_bonus, 0.0f), mb);

    __shared__ float sh_val[8];
    __shared__ int sh_idx[8];
    __shared__ int s_win_e;
    __shared__ float s_win_raw;
    __shared__ int32_t s_sel_idx[MAX_TOPK];
    __shared__ float s_sel_raw[MAX_TOPK];

    auto pick_one = [&](float score0, float score1, int k_slot) {
        float bv = avail0 ? score0 : -INFINITY;
        int bi = avail0 ? e0 : INT_MAX;
        if (avail1 && (score1 > bv || (score1 == bv && e1 < bi))) {
            bv = score1;
            bi = e1;
        }
        detail::warp_reduce_argmax(bv, bi);
        if (lane == 0) {
            sh_val[wid] = bv;
            sh_idx[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? sh_val[lane] : -INFINITY;
            int wi = (lane < 8) ? sh_idx[lane] : INT_MAX;
            detail::warp_reduce_argmax(wv, wi);
            if (lane == 0) {
                s_win_e = wi;
                float wr = (wi < E) ? row[wi] : -INFINITY;
                s_win_raw = isnan(wr) ? -INFINITY : wr;
                s_sel_idx[k_slot] = wi;
                s_sel_raw[k_slot] = s_win_raw;
            }
        }
        __syncthreads();
        const int chosen = s_win_e;
        if (e0 == chosen) avail0 = false;
        if (e1 == chosen) avail1 = false;
    };

    // Stage 1: Protected top-pk experts locked strictly by raw logits.
    for (int k = 0; k < pk; ++k) {
        pick_one(raw0, raw1, k);
    }

    // Stage 2: Tail K - pk experts with bounded cache bonus on resident/staged experts.
    const float boost0 = raw0 + (res0 ? bonus : 0.0f);
    const float boost1 = raw1 + (res1 ? bonus : 0.0f);
    for (int k = pk; k < K; ++k) {
        pick_one(boost0, boost1, k);
    }

    // Stage 3: Softmax strictly over raw logits of the selected K experts.
    if (wid == 0) {
        const float my_raw = (lane < K) ? s_sel_raw[lane] : -INFINITY;
        float max_v = my_raw;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            max_v = fmaxf(max_v, __shfl_xor_sync(0xffffffffu, max_v, offset));
        }
        const float diff = (my_raw == max_v) ? 0.0f : (my_raw - max_v);
        const float w = (lane < K) ? expf(diff) : 0.0f;
        const float sum = detail::warp_reduce_sum(w);
        if (lane < K) {
            topk_idx[static_cast<size_t>(t) * K + lane] = s_sel_idx[lane];
            topk_w[static_cast<size_t>(t) * K + lane] = w / (sum + 1e-20f);
        }
    }
}

// Closed-loop device-side update of layer_bonus[l] after routing finishes (zero host sync).
// Grid: 1, Block: 32.
__global__ void moe_router_bonus_update_kernel(
    const int32_t* __restrict__ topk_idx,   // [T, K]
    const uint8_t* __restrict__ is_resident,// [E]
    float* __restrict__ layer_bonus,        // [1]
    int T, int E, int K,
    float max_bonus, float target_misses, float step_up, float step_down
) {
    const int lane = threadIdx.x;
    const int M = T * K;
    int local_misses = 0;
    for (int m = lane; m < M; m += 32) {
        const int e = topk_idx[m];
        if (e >= 0 && e < E && is_resident[e] == 0u) {
            ++local_misses;
        }
    }
    int total_misses = local_misses;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        total_misses += __shfl_xor_sync(0xffffffffu, total_misses, offset);
    }
    if (lane == 0 && T > 0) {
        const float avg_misses = static_cast<float>(total_misses) / static_cast<float>(T);
        const float mb = fmaxf(max_bonus, 0.0f);
        float b = fminf(fmaxf(*layer_bonus, 0.0f), mb);
        if (avg_misses > target_misses) {
            b += step_up;
        } else if (avg_misses < target_misses) {
            b -= step_down;
        }
        *layer_bonus = fminf(fmaxf(b, 0.0f), mb);
    }
}

inline void launch_router_topk_softmax_bonus(
    cudaStream_t stream,
    const float* logits,
    const uint8_t* is_resident,
    float* layer_bonus,
    int32_t* topk_idx,
    float* topk_w,
    int T, int E, int K,
    const BonusConfig& cfg
) {
    if (T <= 0 || E <= 0 || K <= 0) return;
    if (E > MAX_EXPERTS || K > MAX_TOPK) {
        throw std::runtime_error("moe_router_topk_softmax_bonus_kernel dimensions exceed limits");
    }
    moe_router_topk_softmax_bonus_kernel<<<T, 256, 0, stream>>>(
        logits, is_resident, layer_bonus, topk_idx, topk_w,
        E, K, cfg.protected_k, cfg.max_bonus);
    detail::check_cuda(cudaGetLastError(), "moe_router_topk_softmax_bonus_kernel");

    moe_router_bonus_update_kernel<<<1, 32, 0, stream>>>(
        topk_idx, is_resident, layer_bonus, T, E, K,
        cfg.max_bonus, cfg.target_misses, cfg.step_up, cfg.step_down);
    detail::check_cuda(cudaGetLastError(), "moe_router_bonus_update_kernel");
}

// ============================================================================
// Optional Diagnostic Telemetry Kernel (Only Launched When Stats Enabled)
// ============================================================================

__global__ void moe_prefetch_stats_kernel(
    const int32_t* __restrict__ pred_topk_idx, // [T, K]
    const int32_t* __restrict__ real_topk_idx, // [T, K]
    const uint8_t* __restrict__ static_resident,// [E]
    const uint8_t* __restrict__ eff_resident,   // [E]
    const uint32_t* __restrict__ staged_count,  // [1] or nullptr
    unsigned long long* __restrict__ stats,     // [6]
    int T, int E, int K
) {
    const int lane = threadIdx.x;
    const int M = T * K;
    int l_routes = 0, l_pred_hits = 0, l_cold = 0, l_cold_hits = 0;
    for (int m = lane; m < M; m += 32) {
        const int t = m / K;
        const int e = real_topk_idx[m];
        if (e < 0 || e >= E) continue;
        ++l_routes;
        bool in_pred = false;
        const int32_t* prow = pred_topk_idx + static_cast<size_t>(t) * K;
        for (int j = 0; j < K; ++j) {
            if (prow[j] == e) {
                in_pred = true;
                break;
            }
        }
        if (in_pred) ++l_pred_hits;
        if (static_resident[e] == 0u) {
            ++l_cold;
            if (eff_resident[e] != 0u) ++l_cold_hits;
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        l_routes += __shfl_xor_sync(0xffffffffu, l_routes, offset);
        l_pred_hits += __shfl_xor_sync(0xffffffffu, l_pred_hits, offset);
        l_cold += __shfl_xor_sync(0xffffffffu, l_cold, offset);
        l_cold_hits += __shfl_xor_sync(0xffffffffu, l_cold_hits, offset);
    }
    if (lane == 0) {
        atomicAdd(&stats[0], static_cast<unsigned long long>(l_routes));
        atomicAdd(&stats[1], static_cast<unsigned long long>(l_pred_hits));
        atomicAdd(&stats[2], static_cast<unsigned long long>(l_cold));
        atomicAdd(&stats[3], static_cast<unsigned long long>(l_cold_hits));
        atomicAdd(&stats[4], 1ull);
        if (staged_count) {
            atomicAdd(&stats[5], static_cast<unsigned long long>(*staged_count));
        }
    }
}

// ============================================================================
// Cross-Layer L-1 Async Prefetch Coordinator (Templated on Pluggable Sink)
// ============================================================================

namespace detail {

struct PredBuf {
    DevBuf pred_in;       // [MAX_PREFETCH_T, H] __half
    DevBuf pred_logits;   // [MAX_PREFETCH_T, E] float
    DevBuf pred_topk_idx; // [MAX_PREFETCH_T, K] int32_t
};

struct LayerDeviceMeta {
    DevBuf static_resident; // [E] uint8_t
    DevBuf gate_u4;         // [E] uint32_t
    DevBuf up_u4;           // [E] uint32_t
    DevBuf down_u4;         // [E] uint32_t
    LayerExpertMeta view{};
};

} // namespace detail

template <typename Sink = StagingPrefetchSink>
struct PrefetchCoordinator {
    using PredBuf = detail::PredBuf;
    using LayerDeviceMeta = detail::LayerDeviceMeta;

    PrefetchConfig pcfg{};
    BonusConfig bcfg{};

    int num_layers = 0;
    int H = 0;
    int E = 0;
    int K = 0;
    bool prefetch_ready = false;
    bool has_any_cold = false;
    size_t total_vram = 0;

    cudaStream_t prefetch_stream = nullptr;
    cudaEvent_t input_ready[2] = {nullptr, nullptr};
    cudaEvent_t prefetch_done[2] = {nullptr, nullptr};

    PredBuf pred_bufs[2];
    std::vector<LayerDeviceMeta> layer_meta;
    detail::DevBuf layer_bonus; // [num_layers] float (allocated only when bcfg.enabled)
    detail::DevBuf stats_dev;   // [6] uint64_t (allocated only when pcfg.enable_stats)
    Sink sink;

    PrefetchCoordinator() = default;
    ~PrefetchCoordinator() { destroy(true); }
    PrefetchCoordinator(const PrefetchCoordinator&) = delete;
    PrefetchCoordinator& operator=(const PrefetchCoordinator&) = delete;

    bool active() const { return prefetch_ready; }
    bool bonus_enabled() const { return bcfg.enabled && has_any_cold && layer_bonus.ptr != nullptr; }
    bool stats_enabled() const { return prefetch_ready && pcfg.enable_stats && stats_dev.ptr != nullptr; }
    const BonusConfig& bonus_config() const { return bcfg; }
    size_t vram_bytes() const { return total_vram; }

    bool layer_has_cold(int layer_idx) const {
        return layer_idx >= 0 && static_cast<size_t>(layer_idx) < layer_meta.size() &&
            layer_meta[layer_idx].view.has_cold;
    }

    const uint8_t* static_resident_ptr(int layer_idx) const {
        return layer_meta[layer_idx].view.static_resident;
    }

    float* layer_bonus_ptr(int layer_idx) const {
        return layer_bonus.as<float>() + layer_idx;
    }

    EffectiveExpertView effective_view(int layer_idx) const {
        return sink.effective_view(layer_idx, layer_idx & 1);
    }

    const int32_t* pred_topk_ptr(int layer_idx) const {
        return pred_bufs[layer_idx & 1].pred_topk_idx.as<int32_t>();
    }

    void init(
        int n_layers, int hidden_size, int num_experts, int topk,
        const std::vector<LayerExpertSpec>& specs,
        cudaStream_t init_stream,
        const PrefetchConfig* override_pcfg = nullptr,
        const BonusConfig* override_bcfg = nullptr
    ) {
        destroy(false);
        if (override_pcfg && override_bcfg) {
            pcfg = *override_pcfg;
            bcfg = *override_bcfg;
        } else {
            load_config_from_env(pcfg, bcfg);
            if (override_pcfg) pcfg = *override_pcfg;
            if (override_bcfg) bcfg = *override_bcfg;
        }

        if (!pcfg.enable_prefetch && !bcfg.enabled) return;

        if (n_layers <= 0 || hidden_size <= 0 || num_experts <= 0 || num_experts > MAX_EXPERTS ||
            topk <= 0 || topk > MAX_TOPK || topk > num_experts ||
            specs.size() != static_cast<size_t>(n_layers)) {
            throw std::runtime_error("invalid dimensions for moe_prefetch::PrefetchCoordinator::init");
        }

        num_layers = n_layers;
        H = hidden_size;
        E = num_experts;
        K = topk;

        int max_cold_in_layer = 0;
        bool any_cold_after_l0 = false;
        size_t max_gate_bytes = 0, max_up_bytes = 0, max_down_bytes = 0;

        for (int l = 0; l < n_layers; ++l) {
            const auto& sp = specs[l];
            if (sp.static_resident.size() != static_cast<size_t>(E) ||
                sp.gate_bytes.size() != static_cast<size_t>(E) ||
                sp.up_bytes.size() != static_cast<size_t>(E) ||
                sp.down_bytes.size() != static_cast<size_t>(E)) {
                throw std::runtime_error("mismatched LayerExpertSpec sizes in moe_prefetch::init");
            }
            int cold_cnt = 0;
            for (int e = 0; e < E; ++e) {
                if ((sp.gate_bytes[e] % 16u) != 0u || (sp.up_bytes[e] % 16u) != 0u ||
                    (sp.down_bytes[e] % 16u) != 0u) {
                    throw std::runtime_error("expert trellis byte size is not a multiple of 16");
                }
                if (sp.static_resident[e] == 0u) {
                    ++cold_cnt;
                    max_gate_bytes = std::max<size_t>(max_gate_bytes, sp.gate_bytes[e]);
                    max_up_bytes = std::max<size_t>(max_up_bytes, sp.up_bytes[e]);
                    max_down_bytes = std::max<size_t>(max_down_bytes, sp.down_bytes[e]);
                }
            }
            if (cold_cnt > 0) {
                has_any_cold = true;
                if (l > 0) any_cold_after_l0 = true;
                max_cold_in_layer = std::max(max_cold_in_layer, cold_cnt);
            }
        }

        if (!has_any_cold) return;

        // Allocate per-layer device metadata (needed by prefetch and/or bonus).
        layer_meta.resize(static_cast<size_t>(n_layers));
        total_vram = 0;
        std::vector<uint32_t> g_u4(E), u_u4(E), d_u4(E);
        for (int l = 0; l < n_layers; ++l) {
            const auto& sp = specs[l];
            auto& lm = layer_meta[l];
            bool cold = false;
            for (int e = 0; e < E; ++e) {
                g_u4[e] = sp.gate_bytes[e] / 16u;
                u_u4[e] = sp.up_bytes[e] / 16u;
                d_u4[e] = sp.down_bytes[e] / 16u;
                if (sp.static_resident[e] == 0u) cold = true;
            }
            lm.static_resident.ensure(static_cast<size_t>(E) * sizeof(uint8_t));
            lm.gate_u4.ensure(static_cast<size_t>(E) * sizeof(uint32_t));
            lm.up_u4.ensure(static_cast<size_t>(E) * sizeof(uint32_t));
            lm.down_u4.ensure(static_cast<size_t>(E) * sizeof(uint32_t));
            detail::check_cuda(cudaMemcpyAsync(lm.static_resident.ptr, sp.static_resident.data(),
                                               lm.static_resident.bytes, cudaMemcpyHostToDevice, init_stream),
                               "upload static_resident");
            detail::check_cuda(cudaMemcpyAsync(lm.gate_u4.ptr, g_u4.data(),
                                               lm.gate_u4.bytes, cudaMemcpyHostToDevice, init_stream),
                               "upload gate_u4");
            detail::check_cuda(cudaMemcpyAsync(lm.up_u4.ptr, u_u4.data(),
                                               lm.up_u4.bytes, cudaMemcpyHostToDevice, init_stream),
                               "upload up_u4");
            detail::check_cuda(cudaMemcpyAsync(lm.down_u4.ptr, d_u4.data(),
                                               lm.down_u4.bytes, cudaMemcpyHostToDevice, init_stream),
                               "upload down_u4");
            lm.view.base_gate_ptrs = sp.base_gate_ptrs;
            lm.view.base_up_ptrs = sp.base_up_ptrs;
            lm.view.base_down_ptrs = sp.base_down_ptrs;
            lm.view.static_resident = lm.static_resident.as<uint8_t>();
            lm.view.gate_u4 = lm.gate_u4.as<uint32_t>();
            lm.view.up_u4 = lm.up_u4.as<uint32_t>();
            lm.view.down_u4 = lm.down_u4.as<uint32_t>();
            lm.view.has_cold = cold;
            total_vram += lm.static_resident.bytes + lm.gate_u4.bytes + lm.up_u4.bytes + lm.down_u4.bytes;
        }

        if (bcfg.enabled) {
            layer_bonus.ensure(static_cast<size_t>(n_layers) * sizeof(float));
            detail::check_cuda(cudaMemsetAsync(layer_bonus.ptr, 0, layer_bonus.bytes, init_stream),
                               "zero layer_bonus");
            total_vram += layer_bonus.bytes;
        }

        if (!pcfg.enable_prefetch || !any_cold_after_l0) {
            detail::check_cuda(cudaStreamSynchronize(init_stream), "sync moe_prefetch bonus-only init");
            return;
        }

        const int desired_slots = (pcfg.max_slots > 0) ? pcfg.max_slots : (2 * K);
        const int slots = std::max(1, std::min(desired_slots, max_cold_in_layer));
        sink.init(E, slots, max_gate_bytes, max_up_bytes, max_down_bytes);
        total_vram += sink.total_vram_bytes;

        for (int b = 0; b < 2; ++b) {
            pred_bufs[b].pred_in.ensure(static_cast<size_t>(MAX_PREFETCH_T) * H * sizeof(__half));
            pred_bufs[b].pred_logits.ensure(static_cast<size_t>(MAX_PREFETCH_T) * E * sizeof(float));
            pred_bufs[b].pred_topk_idx.ensure(static_cast<size_t>(MAX_PREFETCH_T) * K * sizeof(int32_t));
            total_vram += pred_bufs[b].pred_in.bytes + pred_bufs[b].pred_logits.bytes +
                pred_bufs[b].pred_topk_idx.bytes;
        }

        if (pcfg.enable_stats) {
            stats_dev.ensure(6 * sizeof(unsigned long long));
            detail::check_cuda(cudaMemsetAsync(stats_dev.ptr, 0, stats_dev.bytes, init_stream),
                               "zero moe_prefetch stats");
            total_vram += stats_dev.bytes;
        }

        detail::check_cuda(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking),
                           "create prefetch_stream");
        for (int b = 0; b < 2; ++b) {
            detail::check_cuda(cudaEventCreateWithFlags(&input_ready[b], cudaEventDisableTiming),
                               "create input_ready event");
            detail::check_cuda(cudaEventCreateWithFlags(&prefetch_done[b], cudaEventDisableTiming),
                               "create prefetch_done event");
        }
        detail::check_cuda(cudaStreamSynchronize(init_stream), "sync moe_prefetch init");
        prefetch_ready = true;
    }

    // Fork: called at layer L right after mlp_hc produces sublayer_in [T, H], targeting L+1.
    // Copies sublayer_in -> pred_in[(L+1)%2] on compute_stream so layer L+1's attn_hc cannot
    // race with prefetch_stream, then asynchronously predicts and stages cold experts for L+1.
    void enqueue_next_layer(
        cudaStream_t compute_stream,
        int target_layer,
        const __half* sublayer_in,
        const __half* next_router_gate,
        int T
    ) const {
        if (!prefetch_ready || target_layer <= 0 || target_layer >= num_layers ||
            T <= 0 || T > MAX_PREFETCH_T || !layer_meta[target_layer].view.has_cold) {
            return;
        }
        const int b = target_layer & 1;
        const auto& pb = pred_bufs[b];
        const size_t in_bytes = static_cast<size_t>(T) * H * sizeof(__half);

        detail::check_cuda(cudaMemcpyAsync(pb.pred_in.ptr, sublayer_in, in_bytes,
                                           cudaMemcpyDeviceToDevice, compute_stream),
                           "copy sublayer_in to pred_in");
        detail::check_cuda(cudaEventRecord(input_ready[b], compute_stream), "record input_ready");

        detail::check_cuda(cudaStreamWaitEvent(prefetch_stream, input_ready[b], 0), "wait input_ready");
        launch_predict_topk(prefetch_stream, pb.pred_in.as<__half>(), next_router_gate,
                            pb.pred_logits.as<float>(), pb.pred_topk_idx.as<int32_t>(), T, H, E, K);
        sink.enqueue_stage(prefetch_stream, target_layer, b, layer_meta[target_layer].view,
                           pb.pred_topk_idx.as<int32_t>(), T * K, E);
        detail::check_cuda(cudaEventRecord(prefetch_done[b], prefetch_stream), "record prefetch_done");
    }

    // Join: called on compute_stream before consuming layer's staged weights / residency mask.
    void wait_layer_ready(cudaStream_t compute_stream, int layer_idx) const {
        if (!prefetch_ready || layer_idx <= 0 || layer_idx >= num_layers ||
            !layer_meta[layer_idx].view.has_cold) {
            return;
        }
        const int b = layer_idx & 1;
        detail::check_cuda(cudaStreamWaitEvent(compute_stream, prefetch_done[b], 0), "wait prefetch_done");
    }

    void record_stats(cudaStream_t compute_stream, int layer_idx, const int32_t* real_topk_idx, int T) const {
        if (!stats_enabled() || layer_idx <= 0 || layer_idx >= num_layers ||
            T <= 0 || T > MAX_PREFETCH_T || !layer_meta[layer_idx].view.has_cold) {
            return;
        }
        const int b = layer_idx & 1;
        const auto eff = sink.effective_view(layer_idx, b);
        moe_prefetch_stats_kernel<<<1, 32, 0, compute_stream>>>(
            pred_bufs[b].pred_topk_idx.as<int32_t>(),
            real_topk_idx,
            layer_meta[layer_idx].view.static_resident,
            eff.resident,
            sink.staged_count_ptr(b),
            stats_dev.as<unsigned long long>(),
            T, E, K);
        detail::check_cuda(cudaGetLastError(), "moe_prefetch_stats_kernel");
    }

    PrefetchStats read_stats(cudaStream_t sync_stream = nullptr) const {
        PrefetchStats out{};
        if (!stats_dev.ptr) return out;
        if (sync_stream) {
            detail::check_cuda(cudaStreamSynchronize(sync_stream), "sync before read_stats");
        }
        unsigned long long raw[6] = {};
        detail::check_cuda(cudaMemcpy(raw, stats_dev.ptr, sizeof(raw), cudaMemcpyDeviceToHost),
                           "download moe_prefetch stats");
        out.total_routes = raw[0];
        out.pred_hits = raw[1];
        out.cold_routes = raw[2];
        out.cold_prefetch_hits = raw[3];
        out.total_layer_steps = raw[4];
        out.total_cold_staged = raw[5];
        return out;
    }

    void reset_stats(cudaStream_t stream = nullptr) {
        if (!stats_dev.ptr) return;
        detail::check_cuda(cudaMemsetAsync(stats_dev.ptr, 0, stats_dev.bytes, stream),
                           "reset moe_prefetch stats");
    }

    void destroy(bool dump_stats_if_enabled) {
        if (prefetch_stream) {
            (void)cudaStreamSynchronize(prefetch_stream);
        }
        if (dump_stats_if_enabled && stats_enabled()) {
            try {
                PrefetchStats s = read_stats();
                if (s.total_routes > 0) {
                    std::fprintf(
                        stderr,
                        "perfuse: moe_prefetch stats: layer_steps=%llu top%d_recall=%.2f%% (%llu/%llu) "
                        "cold_hit_rate=%.2f%% (%llu/%llu) avg_staged=%.2f\n",
                        static_cast<unsigned long long>(s.total_layer_steps),
                        K,
                        s.topk_recall(),
                        static_cast<unsigned long long>(s.pred_hits),
                        static_cast<unsigned long long>(s.total_routes),
                        s.cold_hit_rate(),
                        static_cast<unsigned long long>(s.cold_prefetch_hits),
                        static_cast<unsigned long long>(s.cold_routes),
                        s.total_layer_steps
                            ? static_cast<double>(s.total_cold_staged) / static_cast<double>(s.total_layer_steps)
                            : 0.0);
                }
            } catch (...) {
            }
        }
        for (int b = 0; b < 2; ++b) {
            if (input_ready[b]) { cudaEventDestroy(input_ready[b]); input_ready[b] = nullptr; }
            if (prefetch_done[b]) { cudaEventDestroy(prefetch_done[b]); prefetch_done[b] = nullptr; }
            pred_bufs[b].pred_in.reset();
            pred_bufs[b].pred_logits.reset();
            pred_bufs[b].pred_topk_idx.reset();
        }
        if (prefetch_stream) {
            cudaStreamDestroy(prefetch_stream);
            prefetch_stream = nullptr;
        }
        sink.reset();
        layer_meta.clear();
        layer_bonus.reset();
        stats_dev.reset();
        num_layers = H = E = K = 0;
        prefetch_ready = false;
        has_any_cold = false;
        total_vram = 0;
    }
};

using DefaultPrefetchCoordinator = PrefetchCoordinator<StagingPrefetchSink>;

} // namespace moe_prefetch
} // namespace qwen4
