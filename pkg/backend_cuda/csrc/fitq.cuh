#pragma once

// Format reference: FITQ 2.0, Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq).
// Native CUDA FITQ 2.0 dense and routed projections with exact block-128 dynamic
// INT8 activations (A8) for rot_in == 128, rot_out in {1, 128}, K/N multiples of 128.

#include "fitq_codec.cuh"
#include "gpu_compat.cuh"
#include "qwen4_mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace fitq {

namespace proj_detail {

constexpr size_t kMaxGridY = 65535;
constexpr int kSplitkMinBaseCtas = 128;
constexpr int kSplitkTargetCtas = 256;

template<class T>
inline bool aligned4(const T* p) {
    return (reinterpret_cast<uintptr_t>(p) & (4 * sizeof(T) - 1)) == 0;
}

inline size_t a8_bytes(size_t rows, int dim) {
    return rows * (static_cast<size_t>(dim) + static_cast<size_t>(dim >> 7) * sizeof(float2));
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__HIP_PLATFORM_AMD__)
    char4 ca, cb;
    __builtin_memcpy(&ca, &a, sizeof(ca));
    __builtin_memcpy(&cb, &b, sizeof(cb));
    return amd_mixed_dot(ca, cb, c, false);
#else
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#endif
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1
) {
#if defined(__HIP_PLATFORM_AMD__)
    using int4v = int __attribute__((ext_vector_type(4)));
    using int8v = int __attribute__((ext_vector_type(8)));

    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int r16 = lane & 15;
    const int base_grp = r16 & 7;
    const bool hi_row = (r16 >= 8);

    int4v a_k0, a_k1;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = base_grp * 4 + t;
        const uint32_t lo0 = __shfl(a[0], src, 32);
        const uint32_t lo1 = __shfl(a[1], src, 32);
        const uint32_t hi0 = __shfl(a[2], src, 32);
        const uint32_t hi1 = __shfl(a[3], src, 32);
        a_k0[t] = static_cast<int>(hi_row ? lo1 : lo0);
        a_k1[t] = static_cast<int>(hi_row ? hi1 : hi0);
    }

    int4v b_k0 = {0, 0, 0, 0};
    int4v b_k1 = {0, 0, 0, 0};
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = base_grp * 4 + t;
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        if (!hi_row) {
            b_k0[t] = static_cast<int>(v0);
            b_k1[t] = static_cast<int>(v1);
        }
    }

    const int8v zero_c = {0, 0, 0, 0, 0, 0, 0, 0};
    int8v out = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_k0, true, b_k0, zero_c, false);
    out = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_k1, true, b_k1, out, false);

    const int grp = lane >> 2;
    const int tid = lane & 3;
    const int col0 = 2 * tid;
    const int col1 = col0 + 1;
    const int half_sel = (grp & 1) * 16;
    const int idx_lo = grp >> 1;

    const int lo_vals[4] = { out[0], out[1], out[2], out[3] };
    const int hi_vals[4] = { out[4], out[5], out[6], out[7] };

    int32_t s_lo0 = 0, s_lo1 = 0, s_hi0 = 0, s_hi1 = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int v_lo0 = __shfl(lo_vals[k], half_sel + col0, 32);
        const int v_lo1 = __shfl(lo_vals[k], half_sel + col1, 32);
        const int v_hi0 = __shfl(hi_vals[k], half_sel + col0, 32);
        const int v_hi1 = __shfl(hi_vals[k], half_sel + col1, 32);
        if (idx_lo == k) {
            s_lo0 = v_lo0; s_lo1 = v_lo1;
            s_hi0 = v_hi0; s_hi1 = v_hi1;
        }
    }
    d[0] += s_lo0;
    d[1] += s_lo1;
    d[2] += s_hi0;
    d[3] += s_hi1;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
    __trap();
#endif
}

// Normalized 128-element Sylvester FWHT across one warp (4 contiguous elements per lane).
__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    const float a = v[0] + v[1], b = v[0] - v[1];
    const float c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float other = __shfl_xor_sync(0xffffffffu, v[i], bit);
            v[i] = (lane & bit) ? (other - v[i]) : (v[i] + other);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

__device__ __forceinline__ void load_half4_f32(const __half* ptr, float (&v)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

__device__ __forceinline__ void apply_signs4(float (&v)[4], const uint32_t* signs, int col) {
    const uint32_t sb = (signs[col >> 5] >> (col & 31)) & 0xFu;
    if (sb & 1u) v[0] = -v[0];
    if (sb & 2u) v[1] = -v[1];
    if (sb & 4u) v[2] = -v[2];
    if (sb & 8u) v[3] = -v[3];
}

// One warp rotates and quantizes a 128-value block. Only lane 0 stores the metadata.
__device__ __forceinline__ void quantize_block128(
    float (&v)[4], const uint32_t* signs, int col, int lane, uint32_t& packed, float2& meta
) {
    apply_signs4(v, signs, col);
    had128(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    // Nonnegative finite floats have the same order as their unsigned bit patterns.
    amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fmaxf(amax, 1e-8f))));
    const float inv = 127.0f / amax;
    packed = 0;
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        packed |= static_cast<uint32_t>(static_cast<uint8_t>(q)) << (i * 8);
        sum += q;
    }
    const float scale = amax / 127.0f;
    // Clang returns an unsigned reduction. Recover negative sums before converting to float.
    sum = static_cast<int>(__reduce_add_sync(0xffffffffu, sum));
    meta = make_float2(scale, scale * static_cast<float>(sum));
}

__device__ __forceinline__ float2 quantize_a8_warp(
    const __half* x_row, const uint32_t* in_signs, int b, int lane, uint32_t* dst
) {
    const int col = b * 128 + lane * 4;
    float v[4];
    load_half4_f32(x_row + col, v);
    uint32_t packed;
    float2 meta;
    quantize_block128(v, in_signs, col, lane, packed, meta);
    dst[lane] = packed;
    return meta;
}

__device__ __forceinline__ float fadd_rn(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    #pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

__device__ __forceinline__ float fmul_rn(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    #pragma clang fp contract(off)
    return a * b;
#else
    return __fmul_rn(a, b);
#endif
}

template<class Out>
__device__ __forceinline__ void store_out1(Out* dst, float val, bool residual) {
    if constexpr (std::is_same_v<Out, __half>) {
        if (residual) val = fadd_rn(__half2float(*dst), val);
        *dst = __float2half(val);
    } else {
        if (residual) val = fadd_rn(*dst, val);
        *dst = val;
    }
}

template<class Out>
__device__ __forceinline__ void store_out4(Out* dst, const float (&v)[4], bool residual) {
    if constexpr (std::is_same_v<Out, __half>) {
        float cur[4] = {0.f, 0.f, 0.f, 0.f};
        if (residual) load_half4_f32(dst, cur);
        const __half2 h0 = __floats2half2_rn(residual ? fadd_rn(cur[0], v[0]) : v[0],
                                             residual ? fadd_rn(cur[1], v[1]) : v[1]);
        const __half2 h1 = __floats2half2_rn(residual ? fadd_rn(cur[2], v[2]) : v[2],
                                             residual ? fadd_rn(cur[3], v[3]) : v[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(dst) = packed;
    } else {
        float4 out;
        if (residual) {
            const float4 cur = *reinterpret_cast<const float4*>(dst);
            out = make_float4(fadd_rn(cur.x, v[0]), fadd_rn(cur.y, v[1]),
                              fadd_rn(cur.z, v[2]), fadd_rn(cur.w, v[3]));
        } else {
            out = make_float4(v[0], v[1], v[2], v[3]);
        }
        *reinterpret_cast<float4*>(dst) = out;
    }
}

template<int RM>
__device__ __forceinline__ void accum_k128_plain8(
    const uint8_t* weights, int lk_half, const uint32_t (*a)[32], int32_t (&acc)[RM]
) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int off = j * 4 + lk_half * 2;
        const uint2 w = *reinterpret_cast<const uint2*>(weights + off * 4);
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            acc[rm] = dp4a_s8(w.x ^ 0x80808080u, a[rm][off], acc[rm]);
            acc[rm] = dp4a_s8(w.y ^ 0x80808080u, a[rm][off + 1], acc[rm]);
        }
    }
}

// Software-pipelined 2-ahead tile decode + dp4a over one 128-element K-block (8 k16 tiles).
// Keeps 2 tiles in flight from global memory with 1 __syncwarp() per tile and pure scalar registers.
template<int RM, int W>
__device__ __forceinline__ void accum_k128_packed(
    const uint32_t* __restrict__ streams, int n_tiles, int n_tile, int b, int words_rt,
    int lane, int base_i, int lk_half,
    uint32_t (&stile)[2][48], const uint32_t (*s_a)[32], int32_t (&acc)[RM]
) {
    const int w = W > 0 ? W : words_rt;
    const size_t tile_stride = static_cast<size_t>(n_tiles) * w;
    const uint32_t* g_base = streams + (static_cast<size_t>(b * 8) * n_tiles + n_tile) * w;

    auto load_reg = [&](int j, uint32_t& r0, uint32_t& r1) __attribute__((always_inline)) {
        const uint32_t* g = g_base + static_cast<size_t>(j) * tile_stride;
        if (lane < w) r0 = __ldg(g + lane);
        if constexpr (W == 0 || W > 32) {
            if (w > 32 && lane + 32 < w) r1 = __ldg(g + lane + 32);
        }
    };
    auto store_s = [&](int slot, uint32_t r0, uint32_t r1) __attribute__((always_inline)) {
        if (lane < w) stile[slot][lane] = r0;
        if constexpr (W == 0 || W > 32) {
            if (w > 32 && lane + 32 < w) stile[slot][lane + 32] = r1;
        }
    };
    auto step_tile = [&](int slot, int j) __attribute__((always_inline)) {
        uint32_t w0, w1;
        decode8(stile[slot], w, base_i, w0, w1);
        if (w >= 40) {
            w0 ^= 0x80808080u;
            w1 ^= 0x80808080u;
        }
        const int a_off = j * 4 + lk_half * 2;
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            acc[rm] = dp4a_s8(w0, s_a[rm][a_off], acc[rm]);
            acc[rm] = dp4a_s8(w1, s_a[rm][a_off + 1], acc[rm]);
        }
    };

    uint32_t a0 = 0u, a1 = 0u, b0 = 0u, b1 = 0u;
    load_reg(0, a0, a1);
    load_reg(1, b0, b1);
    store_s(0, a0, a1);
    __syncwarp();
    load_reg(2, a0, a1);

    auto run_pair = [&](int p) __attribute__((always_inline)) {
        const int j0 = p * 2;
        step_tile(0, j0);
        store_s(1, b0, b1);
        __syncwarp();
        if (j0 + 3 < 8) load_reg(j0 + 3, b0, b1);

        const int j1 = j0 + 1;
        step_tile(1, j1);
        if (j1 + 1 < 8) {
            store_s(0, a0, a1);
            __syncwarp();
        }
        if (j1 + 3 < 8) load_reg(j1 + 3, a0, a1);
    };

    if constexpr (W > 0) {
        #pragma unroll
        for (int p = 0; p < 4; ++p) run_pair(p);
    } else {
        #pragma unroll 1
        for (int p = 0; p < 4; ++p) run_pair(p);
    }
}

// Shared block-128 A8 rotation + quantization for dense and routed projections (FORMAT.md §4).
// Stores int8 a[rows, inputs] and float2 meta[rows, inputs/128] = {scale, scale * sum_a}.
// Grid: (inputs / 128, ceil(rows / 4)), Block: 128 (4 warps, 1 row per warp).
template<bool Routed>
__global__ void quantize_a8_kernel(
    const __half* __restrict__ x,
    const View* __restrict__ matrices,
    const int32_t* __restrict__ indices,
    const uint32_t* __restrict__ dense_in_signs,
    int row_offset,
    int repeat,
    int rows,
    int inputs,
    int8_t* __restrict__ a_out,
    float2* __restrict__ meta_out,
    const int32_t* __restrict__ sorted_rows = nullptr
) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.y) * 4 + wid;
    if (r >= rows) return;

    const int gr = row_offset + (Routed && sorted_rows ? sorted_rows[r] : r);
    const __half* x_row = Routed
        ? (x + static_cast<size_t>(gr / repeat) * inputs)
        : (x + static_cast<size_t>(r) * inputs);
    const uint32_t* in_signs = Routed ? matrices[indices[gr]].in_signs : dense_in_signs;

    const int b = static_cast<int>(blockIdx.x);
    auto* dst = reinterpret_cast<uint32_t*>(a_out + static_cast<size_t>(r) * inputs + b * 128);
    const float2 meta = quantize_a8_warp(x_row, in_signs, b, lane, dst);
    if (lane == 0) meta_out[static_cast<size_t>(r) * (inputs >> 7) + b] = meta;
}

// A shared sign vector lets every route of a token reuse the same A8 row.
// Otherwise, materialize one row per route in the order consumed by the projection.
inline void quantize_expert_inputs(
    cudaStream_t stream, const __half* x, const View* views, const int32_t* indices,
    const uint32_t* shared_signs, int tokens, int k, int inputs, int8_t* a, float2* meta,
    const int32_t* sorted_rows = nullptr
) {
    const int rows = shared_signs ? tokens : tokens * k;
    const dim3 grid(inputs >> 7, (rows + 3) >> 2);
    if (shared_signs) {
        quantize_a8_kernel<false><<<grid, 128, 0, stream>>>(
            x, nullptr, nullptr, shared_signs, 0, 1, rows, inputs, a, meta);
    } else {
        quantize_a8_kernel<true><<<grid, 128, 0, stream>>>(
            x, views, indices, nullptr, 0, k, rows, inputs, a, meta, sorted_rows);
    }
    check_cuda(cudaGetLastError(), "quantize_a8_kernel(expert input)");
}

// Shared block-128 A8 dp4a matmul for dense (RM in {1,4,8}, FixedW specialized) and routed (RM=1).
// When SplitK is true, writes per-K-block int32 dot products to partial[out_b, r, b, 128]
// so finish_splitk_kernel reduces in exact ascending block order (0-ULP identical to SplitK=false).
// Grid: (outputs / 128, ceil(rows / RM), splits), Block: 256 (8 warps = 8 16x16 N-tiles).
template<bool Routed, int RM, int FixedW, bool SplitK, class Out>
__global__ __launch_bounds__(256, (RM == 1 && !Routed) ? 4 : 3)
void project_a8_dp4a_kernel(
    const int8_t* __restrict__ a_in,
    const float2* __restrict__ meta_in,
    const View* __restrict__ matrices,
    const int32_t* __restrict__ indices,
    View dense_view,
    int row_offset,
    int rows,
    int inputs,
    int outputs,
    int stride,
    Out* __restrict__ y,
    int32_t* __restrict__ partial,
    bool residual
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.y) * RM;
    const int out_base = static_cast<int>(blockIdx.x) * 128;
    const int n_tile = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n_tiles = outputs >> 4;

    const View m = Routed ? matrices[indices[row_offset + r0]] : dense_view;
    const int words = FixedW > 0 ? FixedW : m.words;
    const int ln = lane >> 1;
    const int lk_half = lane & 1;
    const int out_n = n_tile * 16 + ln;
    const int base_i = ln * 16 + lk_half * 8;

    alignas(16) __shared__ union {
        struct {
            uint32_t a[RM][32];
            float2 meta[SplitK ? 1 : RM];
            uint32_t tile[8][2][48];
        } work;
        float y[SplitK ? 1 : RM][128];
    } smem;

    float dot[SplitK ? 1 : RM] = {};
    float bias[SplitK ? 1 : RM] = {};

    const int n_blocks = inputs >> 7;
    const int b_begin = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * blockIdx.z) / gridDim.z) : 0;
    const int b_end = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * (blockIdx.z + 1u)) / gridDim.z) : n_blocks;
    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    const uint8_t* plain_w = static_cast<const uint8_t*>(m.data);

    #pragma unroll 1
    for (int b = b_begin; b < b_end; ++b) {
        const int k_base = b * 128;
        for (int idx = tid; idx < RM * 32; idx += 256) {
            const int rm = idx >> 5;
            const int w = idx & 31;
            const int gr = r0 + rm;
            smem.work.a[rm][w] = (gr < rows)
                ? *reinterpret_cast<const uint32_t*>(a_in + static_cast<size_t>(gr) * inputs + k_base + w * 4)
                : 0u;
        }
        if constexpr (!SplitK) {
            if (tid < RM) {
                const int gr = r0 + tid;
                smem.work.meta[tid] = (gr < rows)
                    ? meta_in[static_cast<size_t>(gr) * n_blocks + b]
                    : make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

        int32_t acc[RM] = {};
        if (words == 64) {
            accum_k128_plain8(plain_w + static_cast<size_t>(out_n) * inputs + k_base, lk_half, smem.work.a, acc);
        } else {
            accum_k128_packed<RM, FixedW>(streams, n_tiles, n_tile, b, words, lane, base_i, lk_half, smem.work.tile[wid], smem.work.a, acc);
        }

        if constexpr (SplitK) {
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int32_t blk_dot = acc[rm] + __shfl_xor_sync(0xffffffffu, acc[rm], 1);
                const int gr = r0 + rm;
                if (lk_half == 0 && gr < rows) {
                    const size_t p_off = ((static_cast<size_t>(blockIdx.x) * rows + gr) * n_blocks + b) * 128;
                    partial[p_off + wid * 16 + ln] = blk_dot;
                }
            }
        } else {
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int32_t blk_dot = acc[rm] + __shfl_xor_sync(0xffffffffu, acc[rm], 1);
                const float2 bm = smem.work.meta[rm];
                dot[rm] = fmaf(bm.x, static_cast<float>(blk_dot), dot[rm]);
                bias[rm] += bm.y;
            }
        }
        if (b + 1 < b_end) __syncthreads();
    }

    if constexpr (SplitK) return;

    __syncthreads();
    const float c_eff = words >= 40 ? (centre(words) - 128.0f) : centre(words);
    const float scale_unit = m.scales[out_n] * m.unit;

    if (m.rot_out == 1) {
        if (lk_half == 0) {
            #pragma unroll
            for (int rm = 0; rm < RM; ++rm) {
                const int gr = r0 + rm;
                if (gr < rows) {
                    store_out1(y + static_cast<size_t>(gr) * stride + out_n,
                               scale_unit * fmaf(-c_eff, bias[rm], dot[rm]), residual);
                }
            }
        }
        return;
    }

    if (lk_half == 0) {
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            smem.y[rm][wid * 16 + ln] = scale_unit * fmaf(-c_eff, bias[rm], dot[rm]);
        }
    }
    __syncthreads();

    const int col = out_base + lane * 4;
    for (int rm = wid; rm < RM; rm += 8) {
        const int gr = r0 + rm;
        if (gr >= rows) continue;
        const float4 p = *reinterpret_cast<const float4*>(&smem.y[rm][lane * 4]);
        float v[4] = {p.x, p.y, p.z, p.w};
        had128(v, lane);
        apply_signs4(v, m.out_signs, col);
        store_out4(y + static_cast<size_t>(gr) * stride + col, v, residual);
    }
}

__device__ __forceinline__ void reduced_block(
    const int32_t* partial, const float2* meta_in, View m,
    int rows, int n_blocks, int out_b, int r, int lane, float (&v)[4]
) {
    const float2* meta_row = meta_in + static_cast<size_t>(r) * n_blocks;
    const int32_t* p_base = partial + (static_cast<size_t>(out_b) * rows + r) * n_blocks * 128 + lane * 4;

    float dot[4] = {};
    float bias = 0.0f;
    #pragma unroll
    for (int b = 0; b < n_blocks; ++b) {
        const float2 bm = __ldg(meta_row + b);
        const int4 q = __ldg(reinterpret_cast<const int4*>(p_base + b * 128));
        dot[0] = fmaf(bm.x, static_cast<float>(q.x), dot[0]);
        dot[1] = fmaf(bm.x, static_cast<float>(q.y), dot[1]);
        dot[2] = fmaf(bm.x, static_cast<float>(q.z), dot[2]);
        dot[3] = fmaf(bm.x, static_cast<float>(q.w), dot[3]);
        bias += bm.y;
    }

    const int col = out_b * 128 + lane * 4;
    const float c_eff = (m.words >= 40) ? (centre(m.words) - 128.0f) : centre(m.words);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
#if defined(__HIP_PLATFORM_AMD__)
        v[i] = fmul_rn(m.scales[col + i] * m.unit, fmaf(-c_eff, bias, dot[i]));
#else
        v[i] = (m.scales[col + i] * m.unit) * fmaf(-c_eff, bias, dot[i]);
#endif
    if (m.rot_out == 128) {
        had128(v, lane);
        apply_signs4(v, m.out_signs, col);
    }
}

// Shared Split-K reduction + factored-centre + had128 + out_signs + store epilogue.
// Reduces per-K-block int32 dot products in strict ascending block order (0-ULP identical to non-split).
// Grid: (outputs / 128, rows), Block: 32 (1 warp per 128-output group and row, zero smem).
template<bool Routed, class Out, int Blocks = 0>
__global__ __launch_bounds__(32, 16)
void finish_splitk_kernel(
    const int32_t* __restrict__ partial,
    const float2* __restrict__ meta_in,
    const View* __restrict__ matrices,
    const int32_t* __restrict__ indices,
    View dense_view,
    int row_offset,
    int rows,
    int n_blocks,
    int stride,
    Out* __restrict__ y,
    bool residual
) {
    const int lane = threadIdx.x;
    const int out_b = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const View m = Routed ? matrices[indices[row_offset + r]] : dense_view;

    const int col = out_b * 128 + lane * 4;
    float v[4];
    reduced_block(partial, meta_in, m, rows, Blocks ? Blocks : n_blocks, out_b, r, lane, v);
    store_out4(y + static_cast<size_t>(r) * stride + col, v, residual);
}

// Independent warps reduce the two projections. SiLU consumes both rounded FP16 values.
__global__ __launch_bounds__(64, 16)
void finish_pair_kernel(
    const int32_t* __restrict__ partial, const float2* __restrict__ meta, View a, View b,
    int rows, int stride, __half* __restrict__ y, __half* __restrict__ z
) {
    constexpr int blocks = 2048 / 128;
    const int matrix = threadIdx.x >> 5;
    const int block = blockIdx.x, r = blockIdx.y, lane = threadIdx.x & 31;
    const size_t offset = static_cast<size_t>(r) * stride + block * 128 + lane * 4;
    const size_t plane = static_cast<size_t>(rows) * a.outputs * blocks;
    float v[4];
    reduced_block(partial + matrix * plane, meta, matrix ? b : a, rows, blocks, block, r, lane, v);
    if (z) {
        store_out4((matrix ? z : y) + offset, v, false);
        return;
    }

    alignas(16) __shared__ __half up[128];
    if (matrix) store_out4(up + lane * 4, v, false);
    __syncthreads();
    if (!matrix) {
        float u[4];
        load_half4_f32(up + lane * 4, u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float g = __half2float(__float2half(v[i]));
            v[i] = (g / (1.0f + expf(-g))) * u[i];
        }
        store_out4(y + offset, v, false);
    }
}

template<class Fn>
inline void dispatch_dense_words(int words, Fn&& fn) {
    switch (words) {
        case 20: fn(std::integral_constant<int, 20>{}); return;
        case 24: fn(std::integral_constant<int, 24>{}); return;
        case 28: fn(std::integral_constant<int, 28>{}); return;
        case 32: fn(std::integral_constant<int, 32>{}); return;
        case 36: fn(std::integral_constant<int, 36>{}); return;
        case 40: fn(std::integral_constant<int, 40>{}); return;
        case 44: fn(std::integral_constant<int, 44>{}); return;
        case 48: fn(std::integral_constant<int, 48>{}); return;
        case 64: fn(std::integral_constant<int, 64>{}); return;
        default: fn(std::integral_constant<int, 0>{});  return;
    }
}

struct PartialBuf {
    int32_t* ptr = nullptr;
    int splits = 1;
};

// Choose Split-K count along 128-element K-blocks when base CTAs underutilize SMs
// and an aligned partial buffer (explicit or spare tail of scratch) can hold int32 block dots.
inline PartialBuf plan_splitk(
    size_t base_ctas, int rows, int outputs, int n_blocks,
    void* partial, size_t partial_bytes, void* scratch_tail, size_t scratch_tail_bytes, bool mma = false
) {
    if (n_blocks <= 1 || base_ctas == 0 || base_ctas >= static_cast<size_t>(mma ? 64 : kSplitkMinBaseCtas)) return {};
    const size_t need = static_cast<size_t>(rows) * outputs * n_blocks * sizeof(int32_t);

    auto try_buf = [&](void* buf, size_t bytes) -> int32_t* {
        if (!buf) return nullptr;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(buf);
        const uintptr_t aligned = (addr + 15u) & ~uintptr_t(15u);
        const size_t pad = static_cast<size_t>(aligned - addr);
        if (bytes < pad || bytes - pad < need) return nullptr;
        return reinterpret_cast<int32_t*>(aligned);
    };

    int32_t* p = try_buf(partial, partial_bytes);
    if (!p) p = try_buf(scratch_tail, scratch_tail_bytes);
    if (!p) return {};

    const size_t target = mma ? 192 : kSplitkTargetCtas;
    int splits = std::min(n_blocks, static_cast<int>((target + base_ctas - 1) / base_ctas));
    if (mma) {
        const int per_split = (n_blocks + splits - 1) / splits;
        splits = (n_blocks + per_split - 1) / per_split;
    }
    if (splits <= 1) return {};
    return {p, splits};
}

template<int RM, bool SplitK, class Out>
inline void launch_dense_dp4a(
    cudaStream_t stream, dim3 grid, const int8_t* a_buf, const float2* meta_buf,
    View m, int rows, int stride, Out* y, int32_t* partial, bool residual
) {
    dispatch_dense_words(m.words, [&](auto w_tag) {
        project_a8_dp4a_kernel<false, RM, decltype(w_tag)::value, SplitK, Out><<<grid, 256, 0, stream>>>(
            a_buf, meta_buf, nullptr, nullptr, m, 0, rows, m.inputs, m.outputs, stride, y, partial, residual);
    });
    check_cuda(cudaGetLastError(), "fitq project_a8_dp4a_kernel(dense)");
}

#include "fitq_prefill.cuh"

inline size_t max_a8_rows(void* scratch, size_t scratch_bytes, int inputs) {
    if (!scratch) {
        throw std::runtime_error("FITQ projection requires non-null scratch");
    }
    if ((reinterpret_cast<uintptr_t>(scratch) & 7u) != 0u) {
        throw std::runtime_error("FITQ scratch buffer must be 8-byte aligned");
    }
    const size_t fit = scratch_bytes / a8_bytes(1, inputs);
    if (fit == 0) {
        throw std::runtime_error("FITQ scratch buffer smaller than one A8 row");
    }
    return std::min(fit, kMaxGridY);
}

#include "fitq_small.cuh"

} // namespace proj_detail

} // namespace fitq

#include "fitq_head.cuh"

namespace fitq {

// K/V and shared gate/up can share activation quantization and a single split-K grid.
inline bool project_pair(cudaStream_t stream, View a, View b, int rows, int stride,
                         const __half* x, __half* y, __half* z, void* scratch, size_t bytes,
                         void* partial, size_t partial_bytes) {
    if (rows < 1 || rows > 8 || !a.data || !b.data || a.inputs != 2048 || b.inputs != a.inputs ||
        a.outputs != 512 || b.outputs != a.outputs || a.words != b.words || a.in_signs != b.in_signs ||
        !proj_detail::small_detail::supports(a) || !a.in_signs || !a.scales || !b.scales ||
        a.rot_in != 128 || b.rot_in != 128 || a.rot_out != 128 || b.rot_out != 128 ||
        !a.out_signs || !b.out_signs || stride < a.outputs || stride % 4 || !x || !y ||
        !proj_detail::aligned4(x) || !proj_detail::aligned4(y) || !proj_detail::aligned4(z)) return false;
    const size_t blocks = static_cast<size_t>(rows) * (a.inputs >> 7);
    if (!scratch || !partial || (reinterpret_cast<uintptr_t>(scratch) & 7u) ||
        (reinterpret_cast<uintptr_t>(partial) & 15u) || blocks * sizeof(float2) > bytes ||
        2 * blocks * a.outputs * sizeof(int32_t) > partial_bytes) return false;
    auto* meta = static_cast<float2*>(scratch);
    auto* dots = static_cast<int32_t*>(partial);
    proj_detail::small_detail::launch(stream, a, rows, x, meta, dots, b.data);
    proj_detail::finish_pair_kernel<<<dim3(a.outputs >> 7, rows), 64, 0, stream>>>(
        dots, meta, a, b, rows, stride, y, z);
    check_cuda(cudaGetLastError(), "fitq finish_pair_kernel");
    return true;
}

// Dense FITQ 2.0 projection: y[r, 0..outputs-1] (+)= m @ x[r, 0..inputs-1].
// Supports rot_in == 128, rot_out in {1, 128}, K/N positive multiples of 128, stride multiple of 4.
// Optional partial buffer enables cross-CTA Split-K along 128-element K-blocks with 0-ULP identical order.
// Performs zero device allocations (safe during CUDA graph capture).
template<class Out>
inline void project(cudaStream_t stream, View m, int rows, int stride, const __half* x, Out* y,
                    void* scratch, size_t scratch_bytes, bool residual,
                    void* partial = nullptr, size_t partial_bytes = 0) {
    static_assert(std::is_same_v<Out, __half> || std::is_same_v<Out, float>,
                  "fitq::project supports __half or float outputs");
    if (rows < 0) throw std::runtime_error("FITQ projection negative row count");
    if (!m.data || !m.scales || !m.in_signs) {
        throw std::runtime_error("FITQ view missing data, scales, or in_signs");
    }
    if (m.inputs <= 0 || m.outputs <= 0 || (m.inputs & 127) != 0 || (m.outputs & 127) != 0) {
        throw std::runtime_error("FITQ projection requires inputs and outputs to be positive multiples of 128");
    }
    if (centre(m.words) <= 0.0f) {
        throw std::runtime_error("FITQ unsupported tile word count");
    }
    if (m.rot_in != 128 || (m.rot_out != 1 && m.rot_out != 128)) {
        throw std::runtime_error("FITQ projection requires rot_in == 128 and rot_out in {1, 128}");
    }
    if (m.rot_out == 128 && !m.out_signs) {
        throw std::runtime_error("FITQ rot_out == 128 missing out_signs");
    }
    if (stride < m.outputs || (stride & 3) != 0) {
        throw std::runtime_error("FITQ output stride must be >= outputs and a multiple of 4");
    }
    if (rows == 0) return;
    if (!x || !y) throw std::runtime_error("FITQ projection null input or output pointer");

    const bool aligned_y = proj_detail::aligned4(y);
    if (!proj_detail::aligned4(x) || (m.rot_out == 128 && !aligned_y)) {
        throw std::runtime_error("FITQ input and rotated output must be aligned to four elements");
    }
    if (reinterpret_cast<uintptr_t>(m.data) & (m.words == 64 ? 7u : 3u)) {
        throw std::runtime_error("FITQ projection misaligned weight data");
    }

    const size_t max_rows = proj_detail::max_a8_rows(scratch, scratch_bytes, m.inputs);
    const int n_blocks = m.inputs >> 7;
    const int n_blocks_x = m.outputs >> 7;
    const bool head = head_detail::can_use(m, rows);
    int8_t* a_buf = static_cast<int8_t*>(scratch);

    for (int r0 = 0; r0 < rows;) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(rows - r0), max_rows));
        const __half* x_ptr = x + static_cast<size_t>(r0) * m.inputs;
        Out* y_ptr = y + static_cast<size_t>(r0) * stride;
        float2* meta_buf = reinterpret_cast<float2*>(a_buf + static_cast<size_t>(chunk) * m.inputs);
        const size_t used = proj_detail::a8_bytes(chunk, m.inputs);

        const int grid_y = chunk > 8 ? ((chunk + 31) >> 5) : 1;
        const auto sk = aligned_y && !head
            ? proj_detail::plan_splitk(static_cast<size_t>(n_blocks_x) * grid_y, chunk, m.outputs, n_blocks,
                                       partial, partial_bytes, a_buf + used, scratch_bytes - used, chunk > 8)
            : proj_detail::PartialBuf{};
        if (chunk <= 8 && n_blocks <= 65535 && sk.ptr && proj_detail::small_detail::supports(m)) {
            proj_detail::small_detail::launch(stream, m, chunk, x_ptr, meta_buf, sk.ptr);
        } else {
            proj_detail::quantize_a8_kernel<false><<<dim3(n_blocks, (chunk + 3) >> 2), 128, 0, stream>>>(
                x_ptr, nullptr, nullptr, m.in_signs, 0, 1, chunk, m.inputs, a_buf, meta_buf);
            check_cuda(cudaGetLastError(), "fitq quantize_a8_kernel(dense)");

            const dim3 grid(n_blocks_x, grid_y, sk.splits);
            auto launch = [&](auto splitk) {
                constexpr bool SK = decltype(splitk)::value;
                if (chunk > 8) {
                    const size_t ctas64 = static_cast<size_t>(n_blocks_x) * ((chunk + 63) >> 6);
                    if constexpr (!SK) {
                        if (chunk > 32 && ctas64 >= 64) {
                            proj_detail::launch_dense_mma<64, false>(
                                stream, dim3(n_blocks_x, (chunk + 63) >> 6), a_buf, meta_buf,
                                m, chunk, stride, y_ptr, nullptr, residual);
                            return;
                        }
                    }
                    proj_detail::launch_dense_mma<32, SK>(stream, grid, a_buf, meta_buf, m, chunk, stride, y_ptr, sk.ptr, residual);
                } else if (chunk == 1) {
                    proj_detail::launch_dense_dp4a<1, SK>(stream, grid, a_buf, meta_buf, m, 1, stride, y_ptr, sk.ptr, residual);
                } else if (chunk <= 4) {
                    proj_detail::launch_dense_dp4a<4, SK>(stream, grid, a_buf, meta_buf, m, chunk, stride, y_ptr, sk.ptr, residual);
                } else {
                    proj_detail::launch_dense_dp4a<8, SK>(stream, grid, a_buf, meta_buf, m, chunk, stride, y_ptr, sk.ptr, residual);
                }
            };
            if (head) head_detail::launch(stream, a_buf, meta_buf, m, chunk, stride, y_ptr, residual);
            else if (sk.ptr) launch(std::true_type{});
            else launch(std::false_type{});
        }
        if (sk.ptr) {
            auto finish = n_blocks == 4 ? proj_detail::finish_splitk_kernel<false, Out, 4> :
                          n_blocks == 16 ? proj_detail::finish_splitk_kernel<false, Out, 16> :
                          n_blocks == 32 ? proj_detail::finish_splitk_kernel<false, Out, 32> :
                                          proj_detail::finish_splitk_kernel<false, Out>;
            finish<<<dim3(n_blocks_x, chunk), 32, 0, stream>>>(
                sk.ptr, meta_buf, nullptr, nullptr, m, 0, chunk, n_blocks, stride, y_ptr, residual);
            check_cuda(cudaGetLastError(), "fitq finish_splitk_kernel(dense)");
        }
        r0 += chunk;
    }
}

// Routed FITQ 2.0 projection: y[r, :] = matrices[indices[r]] @ x[r / repeat, :].
// matrices and indices reside on device; y is contiguous [rows, outputs]; all routed rot_in/rot_out == 128.
// Scratch required <= rows * inputs * 2 bytes (chunked automatically if smaller); zero allocations.
template<class Out>
inline void project_routed(cudaStream_t stream, const View* matrices, const int32_t* indices,
                           int rows, int repeat, int inputs, int outputs, const __half* x, Out* y,
                           void* scratch, size_t scratch_bytes) {
    static_assert(std::is_same_v<Out, __half> || std::is_same_v<Out, float>,
                  "fitq::project_routed supports __half or float outputs");
    if (rows < 0) throw std::runtime_error("FITQ routed projection negative row count");
    if (repeat < 1) throw std::runtime_error("FITQ routed projection repeat must be >= 1");
    if (inputs <= 0 || outputs <= 0 || (inputs & 127) != 0 || (outputs & 127) != 0) {
        throw std::runtime_error("FITQ routed projection requires inputs and outputs to be positive multiples of 128");
    }
    if (rows == 0) return;
    if (!matrices || !indices || !x || !y) {
        throw std::runtime_error("FITQ routed projection null device pointer");
    }
    if (!proj_detail::aligned4(x) || !proj_detail::aligned4(y)) {
        throw std::runtime_error("FITQ routed input and output must be aligned to four elements");
    }

    const size_t max_rows = proj_detail::max_a8_rows(scratch, scratch_bytes, inputs);
    const int n_blocks = inputs >> 7;
    const int n_blocks_x = outputs >> 7;
    int8_t* a_buf = static_cast<int8_t*>(scratch);
    const View dummy{};

    for (int r0 = 0; r0 < rows;) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(rows - r0), max_rows));
        float2* meta_buf = reinterpret_cast<float2*>(a_buf + static_cast<size_t>(chunk) * inputs);
        const size_t used = proj_detail::a8_bytes(chunk, inputs);
        Out* y_ptr = y + static_cast<size_t>(r0) * outputs;

        proj_detail::quantize_a8_kernel<true><<<dim3(n_blocks, (chunk + 3) >> 2), 128, 0, stream>>>(
            x, matrices, indices, nullptr, r0, repeat, chunk, inputs, a_buf, meta_buf);
        check_cuda(cudaGetLastError(), "fitq quantize_a8_kernel(routed)");

        const auto sk = proj_detail::plan_splitk(
            static_cast<size_t>(n_blocks_x) * chunk, chunk, outputs, n_blocks, nullptr, 0, a_buf + used, scratch_bytes - used);
        if (sk.splits > 1) {
            proj_detail::project_a8_dp4a_kernel<true, 1, 0, true, Out>
                <<<dim3(n_blocks_x, chunk, sk.splits), 256, 0, stream>>>(
                    a_buf, meta_buf, matrices, indices, dummy, r0, chunk, inputs, outputs, outputs,
                    y_ptr, sk.ptr, false);
            check_cuda(cudaGetLastError(), "fitq project_a8_dp4a_kernel(routed,splitk)");
            proj_detail::finish_splitk_kernel<true, Out><<<dim3(n_blocks_x, chunk), 32, 0, stream>>>(
                sk.ptr, meta_buf, matrices, indices, dummy, r0, chunk, n_blocks, outputs, y_ptr, false);
            check_cuda(cudaGetLastError(), "fitq finish_splitk_kernel(routed)");
        } else {
            proj_detail::project_a8_dp4a_kernel<true, 1, 0, false, Out>
                <<<dim3(n_blocks_x, chunk), 256, 0, stream>>>(
                    a_buf, meta_buf, matrices, indices, dummy, r0, chunk, inputs, outputs, outputs,
                    y_ptr, nullptr, false);
            check_cuda(cudaGetLastError(), "fitq project_a8_dp4a_kernel(routed)");
        }

        r0 += chunk;
    }
}

} // namespace fitq
