#pragma once

#include "gpu_compat.cuh"
#include <algorithm>
#include <cstdint>

#include "qwen4_mma.cuh"

namespace qwen4 {
namespace gdn_prefill {

using fp16 = __half;

static constexpr int CHUNK_SIZE = 64;
static constexpr int HEAD_DIM = 128;
static constexpr int PREFILL_THRESHOLD = 16;
#if defined(__HIP_PLATFORM_AMD__)
static constexpr int CHUNK_WINDOW = 8; // 512 tokens per MALL-resident pass
#else
static constexpr int CHUNK_WINDOW = 16; // 1024 tokens per L2-resident pass
#endif
// Per-(chunk, hv) precomputed decay scalars: [0..63]=exp(G), [64..127]=exp(G_last-G), [128]=exp(G_last).
static constexpr int G_SCALE_STRIDE = 132;

inline size_t max_chunk_count(size_t tokens, size_t seqs) {
    // Each nonempty sequence gets a first chunk. Every extra chunk costs 64 tokens.
    const size_t first = std::min(tokens, seqs);
    return first + (tokens - first) / CHUNK_SIZE;
}

struct ChunkMeta {
    int32_t seq_idx;
    int32_t tok_start;
    int32_t len;
    int32_t pad;
};

__device__ __forceinline__ float clamp_fp16_finite(float x) {
    // Clamp finite values exceeding FP16 max to avoid generating Inf (which turns
    // into NaN via 0 * Inf in padded MMA lanes), while preserving real NaNs.
    if (isfinite(x) && fabsf(x) > 65504.0f) {
        return copysignf(65504.0f, x);
    }
    return x;
}

__device__ __forceinline__ __half2 pack_f32_to_fp16x2_finite(float a, float b) {
    return __floats2half2_rn(clamp_fp16_finite(a), clamp_fp16_finite(b));
}

__device__ __forceinline__ uint4 scale_fp16x8_f32(uint4 v, float sc) {
    uint4 out;
    const __half2* ih = reinterpret_cast<const __half2*>(&v);
    __half2* oh = reinterpret_cast<__half2*>(&out);
    if (fabsf(sc) <= 1.0f) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(ih[j]);
            oh[j] = __floats2half2_rn(f.x * sc, f.y * sc);
        }
        return out;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(ih[j]);
        oh[j] = pack_f32_to_fp16x2_finite(f.x * sc, f.y * sc);
    }
    return out;
}

// Transpose 4 consecutive __half2 columns across tid4 = 0..3 into a contiguous uint4 (8 fp16s) per lane,
// so the 4 lanes of a row emit a single coalesced 64-byte STG.128 store.
__device__ __forceinline__ uint4 pack4_half2_to_uint4_coalesced(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int tid4
) {
    uint32_t s0 = (tid4 == 0) ? v0 : (tid4 == 1) ? v1 : (tid4 == 2) ? v2 : v3;
    uint32_t s1 = (tid4 == 0) ? v1 : (tid4 == 1) ? v0 : (tid4 == 2) ? v3 : v2;
    uint32_t s2 = (tid4 == 0) ? v2 : (tid4 == 1) ? v3 : (tid4 == 2) ? v0 : v1;
    uint32_t s3 = (tid4 == 0) ? v3 : (tid4 == 1) ? v2 : (tid4 == 2) ? v1 : v0;
    uint32_t r0 = s0;
    uint32_t r1 = __shfl_xor_sync(0xffffffff, s1, 1);
    uint32_t r2 = __shfl_xor_sync(0xffffffff, s2, 2);
    uint32_t r3 = __shfl_xor_sync(0xffffffff, s3, 3);
    uint4 out;
    out.x = (tid4 == 0) ? r0 : (tid4 == 1) ? r1 : (tid4 == 2) ? r2 : r3;
    out.y = (tid4 == 0) ? r1 : (tid4 == 1) ? r0 : (tid4 == 2) ? r3 : r2;
    out.z = (tid4 == 0) ? r2 : (tid4 == 1) ? r3 : (tid4 == 2) ? r0 : r1;
    out.w = (tid4 == 0) ? r3 : (tid4 == 1) ? r2 : (tid4 == 2) ? r1 : r0;
    return out;
}

__device__ __forceinline__ int swiz_xor8(int r, int c) {
    return c ^ ((r & 7) << 3);
}

__device__ __forceinline__ int swiz32(int r, int c) {
    return c ^ (((r >> 1) & 3) << 3);
}

#if defined(__HIP_PLATFORM_AMD__)
// Bank-conflict-free swizzle for transposed [128][64] FP16 LDS tiles:
// - Coalesced global loads scatter-stored across (sub_c=0..7, sub_r=0..3) hit 32 distinct banks.
// - Native WMMA load_f16 across (d=d0 + (lane & 15), kk) hits 8 distinct 16B bank groups.
__device__ __forceinline__ int swiz_t64(int d, int t) {
    return t ^ (((d & 7) ^ ((d >> 3) & 7)) << 3);
}

__device__ __forceinline__ void store_fp16x8_transposed_64(
    fp16 (*dst)[64], int d_base, int r, uint4 v
) {
    auto put2 = [&](int j, uint32_t w) {
        const uint16_t lo = static_cast<uint16_t>(w & 0xFFFFu);
        const uint16_t hi = static_cast<uint16_t>(w >> 16);
        const int d0 = d_base + j;
        const int d1 = d0 + 1;
        *reinterpret_cast<uint16_t*>(&dst[d0][swiz_t64(d0, r)]) = lo;
        *reinterpret_cast<uint16_t*>(&dst[d1][swiz_t64(d1, r)]) = hi;
    };
    put2(0, v.x);
    put2(2, v.y);
    put2(4, v.z);
    put2(6, v.w);
}

__device__ __forceinline__ float permlanex16_f32(float x) {
    uint32_t u = __float_as_uint(x);
    u = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(u);
}

// Store a wave32 WMMA F32x8 accumulator tile [16x16] transposed as FP16 into dst_T[n][k],
// where lane holds col = n_base + (lane & 15) and rows = k_base + 2*i + (lane >> 4).
// Uses v_permlanex16_b32 for half-wave exchange (zero ds_bpermute_b32).
template <int COLS>
__device__ __forceinline__ void store_f32x8_transposed_16x16(
    fp16 (*dst_T)[COLS], int n_base, int k_base, const amd_wmma::F32x8& v, int lane
) {
    const int dv = n_base + (lane & 15);
    const bool hi_half = (lane >= 16);
    const int k_off = k_base + (hi_half ? 8 : 0);
    __half2 h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float mine = hi_half ? v[j] : v[4 + j];
        const float peer = permlanex16_f32(mine);
        const float ev = hi_half ? peer : v[j];
        const float od = hi_half ? v[4 + j] : peer;
        h[j] = pack_f32_to_fp16x2_finite(ev, od);
    }
    uint4 pack;
    __builtin_memcpy(&pack, h, sizeof(pack));
    *reinterpret_cast<uint4*>(&dst_T[dv][swiz_xor8(dv, k_off)]) = pack;
}
#endif

// ============================================================================
// 1. Time-tiled vectorized causal Conv1D + SiLU (bit-exact with scalar path)
// ============================================================================

template<int T_TILE>
__global__ void gdn_conv1d_silu_prefill_k4_vec4_kernel(
    const fp16* __restrict__ qkv_in,     // [T, CH]
    const fp16* __restrict__ conv_w,     // [CH, 4]
    fp16* __restrict__ qkv_out,          // [T, CH]
    const fp16* __restrict__ conv_state, // [num_slots, CH, 3]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int T, int num_seqs, int CH
) {
    const int c0 = (static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 4;
    if (c0 >= CH) return;

    const int t_start = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y) * T_TILE;
    const int t_end = min(t_start + T_TILE, T);
    if (t_start >= t_end) return;

    float w[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 wp = *reinterpret_cast<const uint2*>(conv_w + static_cast<size_t>(c0 + j) * 4);
        const __half2* wh = reinterpret_cast<const __half2*>(&wp);
        float2 f0 = __half22float2(wh[0]);
        float2 f1 = __half22float2(wh[1]);
        w[j][0] = f0.x;
        w[j][1] = f0.y;
        w[j][2] = f1.x;
        w[j][3] = f1.y;
    }

    int s = 0;
    while (s < num_seqs && static_cast<int>(query_starts[s + 1]) <= t_start) ++s;

    int t = t_start;
    while (t < t_end && s < num_seqs) {
        while (s < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
        if (s >= num_seqs) break;

        const int qs = static_cast<int>(query_starts[s]);
        const int qe = static_cast<int>(query_starts[s + 1]);
        const int seg_end = min(t_end, qe);
        const int slot = seq_slots[s];
        const bool reset = seq_resets[s] != 0;

        float h0[4], h1[4], h2[4];
        auto load_hist = [&](int rel, float dst[4]) {
            if (rel < 0) {
                if (reset) {
                    dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
                } else {
                    const int idx = 3 + rel;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dst[j] = __half2float(conv_state[(static_cast<size_t>(slot) * CH + (c0 + j)) * 3 + idx]);
                    }
                }
            } else {
                uint2 pack = *reinterpret_cast<const uint2*>(qkv_in + static_cast<size_t>(qs + rel) * CH + c0);
                const __half2* hp = reinterpret_cast<const __half2*>(&pack);
                float2 f0 = __half22float2(hp[0]);
                float2 f1 = __half22float2(hp[1]);
                dst[0] = f0.x;
                dst[1] = f0.y;
                dst[2] = f1.x;
                dst[3] = f1.y;
            }
        };

        const int rel0 = t - qs;
        load_hist(rel0 - 3, h0);
        load_hist(rel0 - 2, h1);
        load_hist(rel0 - 1, h2);

        for (; t < seg_end; ++t) {
            uint2 pack = __ldlu(reinterpret_cast<const uint2*>(qkv_in + static_cast<size_t>(t) * CH + c0));
            const __half2* hp = reinterpret_cast<const __half2*>(&pack);
            float2 f0 = __half22float2(hp[0]);
            float2 f1 = __half22float2(hp[1]);
            float cur[4] = {f0.x, f0.y, f1.x, f1.y};
            float out[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float acc = w[j][0] * h0[j] + w[j][1] * h1[j] + w[j][2] * h2[j] + w[j][3] * cur[j];
                out[j] = acc / (1.0f + expf(-acc));
                h0[j] = h1[j];
                h1[j] = h2[j];
                h2[j] = cur[j];
            }
            uint2 opack;
            __half2* oh = reinterpret_cast<__half2*>(&opack);
            oh[0] = __floats2half2_rn(out[0], out[1]);
            oh[1] = __floats2half2_rn(out[2], out[3]);
            *reinterpret_cast<uint2*>(qkv_out + static_cast<size_t>(t) * CH + c0) = opack;
        }
    }
}

__global__ void gdn_conv1d_update_state_kernel(
    const fp16* __restrict__ qkv_in, // [T, CH]
    fp16* __restrict__ conv_state,   // [num_slots, CH, state_len]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int CH, int ksize
) {
    const int s = blockIdx.x;
    const int c = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (c >= CH) return;

    const int qs = static_cast<int>(query_starts[s]);
    const int qe = static_cast<int>(query_starts[s + 1]);
    const int q_len = qe - qs;
    const int slot = seq_slots[s];
    const bool reset = seq_resets[s] != 0;
    const int state_len = ksize - 1;

    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;
    if (q_len >= state_len) {
        for (int j = 0; j < state_len; ++j) {
            st[j] = qkv_in[static_cast<size_t>(qe - state_len + j) * CH + c];
        }
        return;
    }

    fp16 old_st[8];
    for (int j = 0; j < state_len; ++j) {
        old_st[j] = reset ? __float2half(0.0f) : st[j];
    }
    for (int j = 0; j < state_len; ++j) {
        int idx = q_len - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : qkv_in[static_cast<size_t>(qs + idx) * CH + c];
    }
}

// ============================================================================
// 2. Chunkwise Parallel Gated DeltaNet (Fused FP16 MMA + FP32 Accum/State)
// ============================================================================

__device__ __forceinline__ void build_chunks_device(
    const uint32_t* __restrict__ query_starts,
    ChunkMeta* __restrict__ chunk_meta,
    int32_t* __restrict__ seq_chunk_starts,
    int num_seqs, int max_chunks
) {
    int ci = 0;
    for (int s = 0; s < num_seqs; ++s) {
        seq_chunk_starts[s] = ci;
        int qs = static_cast<int>(query_starts[s]);
        int qe = static_cast<int>(query_starts[s + 1]);
        for (int p = qs; p < qe; p += CHUNK_SIZE) {
            int len = min(CHUNK_SIZE, qe - p);
            chunk_meta[ci] = {s, p, len, 0};
            ++ci;
        }
    }
    seq_chunk_starts[num_seqs] = ci;
    for (; ci < max_chunks; ++ci) {
        chunk_meta[ci] = {-1, 0, 0, 0};
    }
}

// L2-normalizes Q (scaled by 1/sqrt(128)) and K in FP32, storing compact FP16 for MMA.
// Block (0, 0, 0) also builds chunk_meta / seq_chunk_starts concurrently to avoid a separate launch.
// CUDA Grid: ((T + 3) / 4, NK), Block: 256 (8 warps = 4 tokens x {Q, K}).
// HIP Grid: ((NK + 3) / 4, min(T, 65535), ceil(T / 65535)), Block: 256 (4 heads x {Q, K} of 1 token)
// to keep head accesses contiguous per token and avoid 16 KiB power-of-2 DRAM/MALL set conflicts.
__global__ void gdn_qk_norm_d128_fp16_kernel(
    const fp16* __restrict__ qkv, // [T, 2*NK*128 + NV*128]
    fp16* __restrict__ q_norm,    // [T, NK, 128]
    fp16* __restrict__ k_norm,    // [T, NK, 128]
    const uint32_t* __restrict__ query_starts,
    ChunkMeta* __restrict__ chunk_meta,
    int32_t* __restrict__ seq_chunk_starts,
    int T, int num_seqs, int max_chunks, int NK, int NV
) {
#if defined(__HIP_PLATFORM_AMD__)
    if (blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && threadIdx.x == 0) {
        build_chunks_device(query_starts, chunk_meta, seq_chunk_starts, num_seqs, max_chunks);
    }

    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int hk = static_cast<int>(blockIdx.x) * 4 + (wid >> 1);
    const int t = static_cast<int>(blockIdx.y + blockIdx.z * gridDim.y);
    if (hk >= NK || t >= T) return;
    const int is_k = wid & 1;
#else
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) {
        build_chunks_device(query_starts, chunk_meta, seq_chunk_starts, num_seqs, max_chunks);
    }

    const int wid = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int t = static_cast<int>(blockIdx.x) * 4 + (wid >> 1);
    if (t >= T) return;
    const int is_k = wid & 1;
    const int hk = blockIdx.y;
#endif

    const int k_dim = NK * HEAD_DIM;
    const int qkv_stride = 2 * k_dim + NV * HEAD_DIM;
    const fp16* src = qkv + static_cast<size_t>(t) * qkv_stride + (is_k == 0 ? 0 : k_dim) + hk * HEAD_DIM;
    fp16* dst = (is_k == 0 ? q_norm : k_norm) + (static_cast<size_t>(t) * NK + hk) * HEAD_DIM;

    uint2 pack = __ldlu(reinterpret_cast<const uint2*>(src + lane * 4));
    const __half2* hp = reinterpret_cast<const __half2*>(&pack);
    float2 f0 = __half22float2(hp[0]);
    float2 f1 = __half22float2(hp[1]);

    float sq = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffff, sq, off);
    }

    constexpr float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
    float inv = rsqrtf(sq + 1e-6f);
    if (is_k == 0) inv *= q_scale;

    uint2 opack;
    __half2* oh = reinterpret_cast<__half2*>(&opack);
    oh[0] = __floats2half2_rn(f0.x * inv, f0.y * inv);
    oh[1] = __floats2half2_rn(f1.x * inv, f1.y * inv);
    *reinterpret_cast<uint2*>(dst + lane * 4) = opack;
}

// Stage 1: Per-(chunk in [c_begin, c_begin + win_chunks), hv) computes:
//   - precomputed decay scalars -> g_scale_win [win_chunks, NV, G_SCALE_STRIDE]
//   - intra-chunk attention L -> l_win [win_chunks, NV, 64, 64] (FP16, lower-tri 16x8 tiles)
//   - exact FP32 inverse T = (I + A)^-1
//   - WY factors W, U -> w_win, u_win [win_chunks, NV, 64, 128] (FP16)
// Zero stack frame (all MMA accumulators live in registers).
// Grid: (win_chunks, NV), Block: 256 (8 warps).
__global__ void gdn_chunk_prep_d128_fp16_kernel(
    const fp16* __restrict__ qkv,       // [T, 2*NK*128 + NV*128]
    const fp16* __restrict__ q_norm,    // [T, NK, 128]
    const fp16* __restrict__ k_norm,    // [T, NK, 128]
    const float* __restrict__ beta_buf, // [T, NV]
    const float* __restrict__ g_buf,    // [T, NV]
    const ChunkMeta* __restrict__ chunk_meta,
    float* __restrict__ g_scale_win,    // [win_chunks, NV, G_SCALE_STRIDE]
    fp16* __restrict__ l_win,           // [win_chunks, NV, 64, 64]
    fp16* __restrict__ w_win,           // [win_chunks, NV, 64, 128]
    fp16* __restrict__ u_win,           // [win_chunks, NV, 64, 128]
    int c_begin, int NK, int NV
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int hv = blockIdx.x;
    const int lci = blockIdx.y;
#else
    const int lci = blockIdx.x;
    const int hv = blockIdx.y;
#endif
    const int ci = c_begin + lci;
    const ChunkMeta cm = chunk_meta[ci];
    if (cm.len <= 0) return;

    const int L = cm.len;
    const int tok_start = cm.tok_start;
    const int hk = hv / (NV / NK);
    const int k_dim = NK * HEAD_DIM;
    const int qkv_stride = 2 * k_dim + NV * HEAD_DIM;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;   // 0..7
    const int lane = tid & 31;
#if !defined(__HIP_PLATFORM_AMD__)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#endif

    alignas(16) __shared__ union {
        fp16  H[64][128]; // 16,384 B (swiz128): Q in step 1-2, V in step 3c2..5
#if defined(__HIP_PLATFORM_AMD__)
        fp16  H_T[128][64]; // 16,384 B (swiz_t64): V_scaled^T in step 4a..5b
#endif
        float F[64][65];  // 16,640 B (padded stride 65): A in step 2..3c1
    } buf0;
    alignas(16) __shared__ union {
        fp16  H[64][128]; // 16,384 B (swiz128): K in step 1-2, K_scaled in step 4..5
#if defined(__HIP_PLATFORM_AMD__)
        fp16  H_T[128][64]; // 16,384 B (swiz_t64): K_scaled^T in step 4a..5b
#endif
        float F[64][65];  // 16,640 B (padded stride 65): T in step 3
    } buf1;
    alignas(16) __shared__ fp16 sh_T16[64][64]; // 8,192 B (swiz64)
    __shared__ float sh_G[64];
    __shared__ float sh_beta[64];
    __shared__ float sh_expG[64];

    // 1. Issue cp.async for Q[L, 128] -> buf0.H and K[L, 128] -> buf1.H while warp 0
    // loads beta/G and computes the exact serial FP32 prefix sum of G.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int src_bytes = (r < L) ? 16 : 0;
        const size_t off = (static_cast<size_t>(tok_start + (r < L ? r : 0)) * NK + hk) * HEAD_DIM + c8;
        const int sc = swiz_xor8(r, c8);
        cp_async_cg_16_zfill(&buf0.H[r][sc], q_norm + off, src_bytes);
        cp_async_cg_16_zfill(&buf1.H[r][sc], k_norm + off, src_bytes);
    }
    cp_async_commit();

    if (wid == 0) {
        sh_beta[lane] = (lane < L) ? beta_buf[static_cast<size_t>(tok_start + lane) * NV + hv] : 0.0f;
        sh_beta[lane + 32] = (lane + 32 < L) ? beta_buf[static_cast<size_t>(tok_start + lane + 32) * NV + hv] : 0.0f;
        sh_G[lane] = (lane < L) ? g_buf[static_cast<size_t>(tok_start + lane) * NV + hv] : 0.0f;
        sh_G[lane + 32] = (lane + 32 < L) ? g_buf[static_cast<size_t>(tok_start + lane + 32) * NV + hv] : 0.0f;
        __syncwarp();
        if (lane == 0) {
            float acc = 0.0f;
            for (int i = 0; i < L; ++i) {
                acc += sh_G[i];
                sh_G[i] = acc;
            }
            for (int i = L; i < 64; ++i) {
                sh_G[i] = acc;
            }
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    // 2. Fused L = tril(Q * K^T) * exp(G_i - G_j) and A = strict_tril(K * K^T) * beta_i * exp(G_i - G_j)
    // across all 8 warps, sharing K^T loads and expf(G_i - G_j) (halving expf and K^T loads).
#if defined(__HIP_PLATFORM_AMD__)
    // 10 lower-triangular 16x16 tiles distributed across 8 waves (at most 2 tiles/wave, sharing m-row).
    static constexpr int8_t kTileM[8]   = {3, 3, 2, 2, 2, 1, 1, 0};
    static constexpr int8_t kTileN0[8]  = {0, 2, 0, 1, 2, 0, 1, 0};
    static constexpr int8_t kTileCnt[8] = {2, 2, 1, 1, 1, 1, 1, 1};
    const int m = kTileM[wid];
    const int nt0 = kTileN0[wid];
    const int cnt = kTileCnt[wid];

    amd_wmma::F32x8 acc_qk[2] = {};
    amd_wmma::F32x8 acc_kk[2] = {};
    {
        const int ar = m * 16 + (lane & 15);
        for (int kk = 0; kk < HEAD_DIM; kk += 16) {
            const amd_wmma::F16x16 qa = amd_wmma::load_f16(
                &buf0.H[ar][swiz_xor8(ar, kk)],
                &buf0.H[ar][swiz_xor8(ar, kk + 8)]);
            const amd_wmma::F16x16 ka = amd_wmma::load_f16(
                &buf1.H[ar][swiz_xor8(ar, kk)],
                &buf1.H[ar][swiz_xor8(ar, kk + 8)]);
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                if (s < cnt) {
                    const int br = (nt0 + s) * 16 + (lane & 15);
                    const amd_wmma::F16x16 kb = amd_wmma::load_f16(
                        &buf1.H[br][swiz_xor8(br, kk)],
                        &buf1.H[br][swiz_xor8(br, kk + 8)]);
                    acc_qk[s] = amd_wmma::mma_exact(qa, kb, acc_qk[s]);
                    acc_kk[s] = amd_wmma::mma_exact(ka, kb, acc_kk[s]);
                }
            }
        }
    }
    __syncthreads();

    // Write lower-tri 16x16 tiles of L -> l_win and strict lower A -> buf0.F using shared expf.
    {
        fp16* l_dst = l_win + (static_cast<size_t>(lci) * NV + hv) * 64 * 64;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (s < cnt) {
                const int col = (nt0 + s) * 16 + amd_wmma::acc_col(lane);
                const float g_col = sh_G[col];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = m * 16 + amd_wmma::acc_row(lane, i);
                    const float e = (row < L && col <= row) ? expf(sh_G[row] - g_col) : 0.0f;
                    l_dst[row * 64 + col] = __float2half_rn(e * acc_qk[s][i]);
                    buf0.F[row][col] = (col < row) ? (sh_beta[row] * e * acc_kk[s][i]) : 0.0f;
                }
            }
        }
    }
#else
    // The 20 lower-triangular 16x8 tiles are grouped by m-row across 8 warps (2 or 3 tiles/warp).
    static constexpr int8_t kTileM[8]   = {3, 3, 3, 2, 2, 1, 1, 0};
    static constexpr int8_t kTileN0[8]  = {0, 3, 6, 0, 3, 0, 2, 0};
    static constexpr int8_t kTileCnt[8] = {3, 3, 2, 3, 3, 2, 2, 2};
    const int m = kTileM[wid];
    const int nt0 = kTileN0[wid];
    const int cnt = kTileCnt[wid];

    float acc_qk[3][4] = {};
    float acc_kk[3][4] = {};
    {
        const int ar = m * 16 + (lane & 15);
        const int l_sub = (lane >> 4) * 8;
        const int b_sub = ((lane >> 3) & 1) * 8;
        #pragma unroll
        for (int kk = 0; kk < HEAD_DIM; kk += 16) {
            uint32_t qa0, qa1, qa2, qa3, ka0, ka1, ka2, ka3;
            const int ac = swiz_xor8(ar, kk + l_sub);
            ldmatrix_x4(qa0, qa1, qa2, qa3, &buf0.H[ar][ac]);
            ldmatrix_x4(ka0, ka1, ka2, ka3, &buf1.H[ar][ac]);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                if (s < cnt) {
                    const int br = (nt0 + s) * 8 + (lane & 7);
                    uint32_t kb0, kb1;
                    ldmatrix_x2(kb0, kb1, &buf1.H[br][swiz_xor8(br, kk + b_sub)]);
                    mma_m16n8k16_f16(acc_qk[s][0], acc_qk[s][1], acc_qk[s][2], acc_qk[s][3],
                                     qa0, qa1, qa2, qa3, kb0, kb1);
                    mma_m16n8k16_f16(acc_kk[s][0], acc_kk[s][1], acc_kk[s][2], acc_kk[s][3],
                                     ka0, ka1, ka2, ka3, kb0, kb1);
                }
            }
        }
    }
    __syncthreads();

    // Write lower-tri 16x8 tiles of L -> l_win and strict lower A -> buf0.F using shared expf.
    {
        fp16* l_dst = l_win + (static_cast<size_t>(lci) * NV + hv) * 64 * 64;
        const int row_a = m * 16 + gid;
        const int row_b = row_a + 8;
        const float ga = sh_G[row_a];
        const float gb = sh_G[row_b];
        const float ba = sh_beta[row_a];
        const float bb = sh_beta[row_b];
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            if (s < cnt) {
                const int nt = nt0 + s;
                const int c_even = nt * 8 + tid4 * 2;
                const int c_odd = c_even + 1;
                const float gc_even = sh_G[c_even];
                const float gc_odd = sh_G[c_odd];

                float ea0 = (row_a < L && c_even <= row_a) ? expf(ga - gc_even) : 0.0f;
                float ea1 = (row_a < L && c_odd  <= row_a) ? expf(ga - gc_odd ) : 0.0f;
                float eb0 = (row_b < L && c_even <= row_b) ? expf(gb - gc_even) : 0.0f;
                float eb1 = (row_b < L && c_odd  <= row_b) ? expf(gb - gc_odd ) : 0.0f;

                *reinterpret_cast<__half2*>(l_dst + row_a * 64 + c_even) =
                    __floats2half2_rn(ea0 * acc_qk[s][0], ea1 * acc_qk[s][1]);
                *reinterpret_cast<__half2*>(l_dst + row_b * 64 + c_even) =
                    __floats2half2_rn(eb0 * acc_qk[s][2], eb1 * acc_qk[s][3]);

                buf0.F[row_a][c_even] = (c_even < row_a) ? (ba * ea0 * acc_kk[s][0]) : 0.0f;
                buf0.F[row_a][c_odd ] = (c_odd  < row_a) ? (ba * ea1 * acc_kk[s][1]) : 0.0f;
                buf0.F[row_b][c_even] = (c_even < row_b) ? (bb * eb0 * acc_kk[s][2]) : 0.0f;
                buf0.F[row_b][c_odd ] = (c_odd  < row_b) ? (bb * eb1 * acc_kk[s][3]) : 0.0f;
            }
        }
    }
#endif
    __syncthreads();

    // 3. Exact FP32 block inversion of unit lower-triangular (I + A) in buf0.F -> T in buf1.F / sh_T16.
    // 3a: Warps 0..3 invert four 16x16 diagonal blocks in registers while idle warps 4..7
    // precompute exp(G), exp(G_last - G), and exp(G_last) -> sh_expG & g_scale_win for free.
    if (wid < 4) {
        if (lane < 16) {
            const int base = wid * 16;
            const int j = lane;
            float col[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) col[i] = (i == j) ? 1.0f : 0.0f;
            buf1.F[base + j][base + j] = 1.0f;
            #pragma unroll
            for (int r = 1; r < 16; ++r) {
                if (j < r) {
                    float val = -buf0.F[base + r][base + j];
                    #pragma unroll
                    for (int m_k = 1; m_k < r; ++m_k) {
                        if (m_k > j) {
                            val = fmaf(-buf0.F[base + r][base + m_k], col[m_k], val);
                        }
                    }
                    col[r] = val;
                    buf1.F[base + r][base + j] = val;
                }
            }
        }
    } else {
        float* gs_dst = g_scale_win + (static_cast<size_t>(lci) * NV + hv) * G_SCALE_STRIDE;
        const float g_last = sh_G[L - 1];
        const int ltid = tid - 128; // 0..127
        const int idx = ltid & 63;
        if (ltid < 64) {
            float e = (idx < L) ? expf(sh_G[idx]) : 0.0f;
            sh_expG[idx] = e;
            gs_dst[idx] = e;
            if (idx == 0) gs_dst[128] = expf(g_last);
        } else {
            gs_dst[64 + idx] = (idx < L) ? expf(g_last - sh_G[idx]) : 0.0f;
        }
    }
    __syncthreads();

    // 3b: Two 16x16 off-diagonal blocks (blk=0 for lanes 0..15, blk=1 for lanes 16..31).
    // Complementary k-loops are fused to halve shared loads while keeping identical FMA order.
    {
        const int blk = lane >> 4;
        const int r = lane & 15;
        const int row_base = blk * 32 + 16;
        const int col_base = blk * 32;
        const int scratch_r = blk * 16;
        const int ca = wid;       // 0..7
        const int cb = 15 - wid;  // 15..8 (always > ca)

        float sum_a = 0.0f, sum_b = 0.0f;
        for (int k = ca; k < cb; ++k) {
            sum_a = fmaf(buf0.F[row_base + r][col_base + k], buf1.F[col_base + k][col_base + ca], sum_a);
        }
        for (int k = cb; k < 16; ++k) {
            float av = buf0.F[row_base + r][col_base + k];
            sum_a = fmaf(av, buf1.F[col_base + k][col_base + ca], sum_a);
            sum_b = fmaf(av, buf1.F[col_base + k][col_base + cb], sum_b);
        }
        buf1.F[scratch_r + r][32 + ca] = sum_a;
        buf1.F[scratch_r + r][32 + cb] = sum_b;
    }
    __syncthreads();
    {
        const int blk = lane >> 4;
        const int c = lane & 15;
        const int row_base = blk * 32 + 16;
        const int col_base = blk * 32;
        const int scratch_r = blk * 16;
        const int ra = wid;       // 0..7
        const int rb = 15 - wid;  // 15..8 (always > ra)

        float sum_a = 0.0f, sum_b = 0.0f;
        for (int k = 0; k <= ra; ++k) {
            float mv = buf1.F[scratch_r + k][32 + c];
            sum_a = fmaf(buf1.F[row_base + ra][row_base + k], mv, sum_a);
            sum_b = fmaf(buf1.F[row_base + rb][row_base + k], mv, sum_b);
        }
        for (int k = ra + 1; k <= rb; ++k) {
            sum_b = fmaf(buf1.F[row_base + rb][row_base + k], buf1.F[scratch_r + k][32 + c], sum_b);
        }
        buf1.F[row_base + ra][col_base + c] = -sum_a;
        buf1.F[row_base + rb][col_base + c] = -sum_b;
    }
    __syncthreads();

    // 3c pass 1: M = A_bot * T_top (32x32). Fused 4-column loop cuts A shared loads by 4x (bit-exact FMA order).
    {
        const int r = lane;
        const int ca0 = wid * 2;  // 0, 2, .., 14
        const int ca1 = ca0 + 1;  // 1, 3, .., 15
        const int cb1 = 30 - ca0; // 30, 28, .., 16
        const int cb0 = 31 - ca0; // 31, 29, .., 17
        float sa0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f, sb0 = 0.0f;
        {
            float av = buf0.F[32 + r][ca0];
            sa0 = fmaf(av, buf1.F[ca0][ca0], sa0);
        }
        for (int k = ca1; k < cb1; ++k) {
            float av = buf0.F[32 + r][k];
            sa0 = fmaf(av, buf1.F[k][ca0], sa0);
            sa1 = fmaf(av, buf1.F[k][ca1], sa1);
        }
        {
            float av = buf0.F[32 + r][cb1];
            sa0 = fmaf(av, buf1.F[cb1][ca0], sa0);
            sa1 = fmaf(av, buf1.F[cb1][ca1], sa1);
            sb1 = fmaf(av, buf1.F[cb1][cb1], sb1);
        }
        for (int k = cb0; k < 32; ++k) {
            float av = buf0.F[32 + r][k];
            sa0 = fmaf(av, buf1.F[k][ca0], sa0);
            sa1 = fmaf(av, buf1.F[k][ca1], sa1);
            sb1 = fmaf(av, buf1.F[k][cb1], sb1);
            sb0 = fmaf(av, buf1.F[k][cb0], sb0);
        }
        buf1.F[r][32 + ca0] = sa0;
        buf1.F[r][32 + ca1] = sa1;
        buf1.F[r][32 + cb1] = sb1;
        buf1.F[r][32 + cb0] = sb0;
    }
    __syncthreads();

#if !defined(__HIP_PLATFORM_AMD__)
    // buf0.F is now dead! Prefetch raw V[L, 128] from qkv -> buf0.H asynchronously
    // so cold qkv latency overlaps completely with 3c pass 2 and T->FP16 conversion.
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        const int src_bytes = (r < L) ? 16 : 0;
        const int r_safe = (r < L) ? r : 0;
        cp_async_cg_16_zfill(
            &buf0.H[r][swiz_xor8(r, c8)],
            qkv + static_cast<size_t>(tok_start + r_safe) * qkv_stride + 2 * k_dim + hv * HEAD_DIM + c8,
            src_bytes);
    }
    cp_async_commit();
#endif

    // 3c pass 2 + fused FP32->FP16 conversion into swizzled sh_T16. Fused 4-row loop cuts M shared loads by 4x.
    {
        const int c = lane;
        const int ra0 = wid * 2;
        const int ra1 = ra0 + 1;
        const int rb1 = 30 - ra0;
        const int rb0 = 31 - ra0;
        float sa0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f, sb0 = 0.0f;
        for (int k = 0; k <= ra0; ++k) {
            float mv = buf1.F[k][32 + c];
            sa0 = fmaf(buf1.F[32 + ra0][32 + k], mv, sa0);
            sa1 = fmaf(buf1.F[32 + ra1][32 + k], mv, sa1);
            sb1 = fmaf(buf1.F[32 + rb1][32 + k], mv, sb1);
            sb0 = fmaf(buf1.F[32 + rb0][32 + k], mv, sb0);
        }
        {
            float mv = buf1.F[ra1][32 + c];
            sa1 = fmaf(buf1.F[32 + ra1][32 + ra1], mv, sa1);
            sb1 = fmaf(buf1.F[32 + rb1][32 + ra1], mv, sb1);
            sb0 = fmaf(buf1.F[32 + rb0][32 + ra1], mv, sb0);
        }
        for (int k = ra1 + 1; k <= rb1; ++k) {
            float mv = buf1.F[k][32 + c];
            sb1 = fmaf(buf1.F[32 + rb1][32 + k], mv, sb1);
            sb0 = fmaf(buf1.F[32 + rb0][32 + k], mv, sb0);
        }
        {
            float mv = buf1.F[rb0][32 + c];
            sb0 = fmaf(buf1.F[32 + rb0][32 + rb0], mv, sb0);
        }

        auto store_row = [&](int rr, float v) {
#if defined(__HIP_PLATFORM_AMD__)
            sh_T16[rr][swiz_xor8(rr, c)] = __float2half_rn(clamp_fp16_finite(v));
#else
            float v_odd = __shfl_xor_sync(0xffffffff, v, 1);
            if ((c & 1) == 0) {
                *reinterpret_cast<__half2*>(&sh_T16[rr][swiz_xor8(rr, c)]) =
                    pack_f32_to_fp16x2_finite(v, v_odd);
            }
#endif
        };
        store_row(32 + ra0, -sa0);
        store_row(32 + ra1, -sa1);
        store_row(32 + rb1, -sb1);
        store_row(32 + rb0, -sb0);

        // Convert diagonal 32x32 blocks (top-left and bottom-right) from buf1.F -> sh_T16.
        for (int idx = tid; idx < 32 * 16; idx += 256) {
            const int r = idx >> 4;
            const int c2 = (idx & 15) * 2;
            float tl0 = (c2 <= r) ? buf1.F[r][c2] : 0.0f;
            float tl1 = (c2 + 1 <= r) ? buf1.F[r][c2 + 1] : 0.0f;
            *reinterpret_cast<__half2*>(&sh_T16[r][swiz_xor8(r, c2)]) =
                pack_f32_to_fp16x2_finite(tl0, tl1);

            const int br_r = 32 + r;
            const int br_c = 32 + c2;
            float br0 = (c2 <= r) ? buf1.F[br_r][br_c] : 0.0f;
            float br1 = (c2 + 1 <= r) ? buf1.F[br_r][br_c + 1] : 0.0f;
            *reinterpret_cast<__half2*>(&sh_T16[br_r][swiz_xor8(br_r, br_c)]) =
                pack_f32_to_fp16x2_finite(br0, br1);
        }
    }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
    // 4a+5a: buf0 and buf1 are dead. Load V and K directly, scale, and store transposed
    // into buf0.H_T / buf1.H_T [128][64] so WMMA B loads need no transpose in 4b+5b.
    {
        const int sub_r = lane >> 3;
        const int sub_c = lane & 7;
        const int wid_r = wid >> 1;
        const int d_base = (wid & 1) * 64 + sub_c * 8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = k * 16 + (wid_r >> 1) * 8 + sub_r * 2 + (wid_r & 1);
            uint4 vp = make_uint4(0u, 0u, 0u, 0u);
            uint4 kp = make_uint4(0u, 0u, 0u, 0u);
            if (r < L) {
                const float beta_r = sh_beta[r];
                const uint4 v_raw = *reinterpret_cast<const uint4*>(
                    qkv + static_cast<size_t>(tok_start + r) * qkv_stride + 2 * k_dim + hv * HEAD_DIM + d_base);
                const uint4 k_raw = *reinterpret_cast<const uint4*>(
                    k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + d_base);
                vp = scale_fp16x8_f32(v_raw, beta_r);
                kp = scale_fp16x8_f32(k_raw, beta_r * sh_expG[r]);
            }
            store_fp16x8_transposed_64(buf0.H_T, d_base, r, vp);
            store_fp16x8_transposed_64(buf1.H_T, d_base, r, kp);
        }
    }
    __syncthreads();

    // 4b+5b: Compute W = T * K_scaled (waves 0..3) and U = T * V_scaled (waves 4..7) in parallel.
    // Triangle-folded: each wave handles {r_lo, 48 - r_lo} -> exactly 5 kk-steps per wave.
    {
        const bool is_u = (wid >= 4);
        const int sw2 = wid & 3;
        const int d0 = (sw2 >> 1) * 64;
        const int r_lo = (sw2 & 1) * 16;
        const int r_hi = 48 - r_lo;
        const fp16 (*B_T)[64] = is_u ? buf0.H_T : buf1.H_T;
        fp16* dst = (is_u ? u_win : w_win) + (static_cast<size_t>(lci) * NV + hv) * 64 * HEAD_DIM;

        auto run_tile = [&](int rr) {
            const int k_limit = rr + 16;
            amd_wmma::F32x8 acc_t[4] = {};
            const int ar = rr + (lane & 15);
            for (int kk = 0; kk < k_limit; kk += 16) {
                const amd_wmma::F16x16 a = amd_wmma::load_f16(
                    &sh_T16[ar][swiz_xor8(ar, kk)],
                    &sh_T16[ar][swiz_xor8(ar, kk + 8)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int bd = d0 + nt * 16 + (lane & 15);
                    const amd_wmma::F16x16 b = amd_wmma::load_f16(
                        &B_T[bd][swiz_t64(bd, kk)],
                        &B_T[bd][swiz_t64(bd, kk + 8)]);
                    acc_t[nt] = amd_wmma::mma_exact(a, b, acc_t[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = d0 + nt * 16 + amd_wmma::acc_col(lane);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = rr + amd_wmma::acc_row(lane, i);
                    if (row < L) {
                        dst[row * HEAD_DIM + col] = __float2half_rn(clamp_fp16_finite(acc_t[nt][i]));
                    }
                }
            }
        };
        run_tile(r_lo);
        run_tile(r_hi);
    }
#else
    // 4a+5a: buf1.F is dead. Issue k_norm loads into registers before scaling prefetched V in buf0.H
    // so global k_norm latency overlaps with V scaling, then scale K using precomputed sh_expG -> buf1.H.
    uint4 kv_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        kv_reg[k] = (r < L)
            ? *reinterpret_cast<const uint4*>(
                  k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + c8)
            : make_uint4(0, 0, 0, 0);
    }
    cp_async_wait<0>();
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        if (r < L) {
            const int sc = swiz_xor8(r, c8);
            uint4 vv = *reinterpret_cast<const uint4*>(&buf0.H[r][sc]);
            *reinterpret_cast<uint4*>(&buf0.H[r][sc]) = scale_fp16x8_f32(vv, sh_beta[r]);
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) * 8;
        uint4 outp = (r < L) ? scale_fp16x8_f32(kv_reg[k], sh_beta[r] * sh_expG[r]) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&buf1.H[r][swiz_xor8(r, c8)]) = outp;
    }
    __syncthreads();

    // 4b+5b: Compute W = T * K_scaled (warps 0..3) and U = T * V_scaled (warps 4..7) in parallel.
    // Triangle-folded: each warp handles {r_lo, 48 - r_lo} -> exactly 5 kk-steps per warp.
    {
        const bool is_u = (wid >= 4);
        const int sw2 = wid & 3;
        const int d0 = (sw2 >> 1) * 64;
        const int r_lo = (sw2 & 1) * 16;
        const int r_hi = 48 - r_lo;
        const fp16 (*B_mat)[128] = is_u ? buf0.H : buf1.H;
        fp16* dst = (is_u ? u_win : w_win) + (static_cast<size_t>(lci) * NV + hv) * 64 * HEAD_DIM;

        auto run_tile = [&](int rr) {
            const int k_limit = rr + 16;
            const int row_a = rr + gid;
            const int row_b = row_a + 8;
            float acc_t[8][4] = {};
            for (int kk = 0; kk < k_limit; kk += 16) {
                uint32_t a0, a1, a2, a3;
                const int ar = rr + (lane & 15);
                const int ac = swiz_xor8(ar, kk + ((lane >> 4) * 8));
                ldmatrix_x4(a0, a1, a2, a3, &sh_T16[ar][ac]);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    const int br = kk + (lane & 15);
                    const int bc = swiz_xor8(br, d0 + nt2 * 16 + ((lane >> 4) * 8));
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &B_mat[br][bc]);
                    mma_m16n8k16_f16(acc_t[nt2 * 2 + 0][0], acc_t[nt2 * 2 + 0][1],
                                     acc_t[nt2 * 2 + 0][2], acc_t[nt2 * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16(acc_t[nt2 * 2 + 1][0], acc_t[nt2 * 2 + 1][1],
                                     acc_t[nt2 * 2 + 1][2], acc_t[nt2 * 2 + 1][3], a0, a1, a2, a3, b2, b3);
                }
            }
            uint32_t pa[8], pb[8];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                __half2 ha = pack_f32_to_fp16x2_finite(acc_t[nt][0], acc_t[nt][1]);
                __half2 hb = pack_f32_to_fp16x2_finite(acc_t[nt][2], acc_t[nt][3]);
                pa[nt] = *reinterpret_cast<const uint32_t*>(&ha);
                pb[nt] = *reinterpret_cast<const uint32_t*>(&hb);
            }
            uint4 oa0 = pack4_half2_to_uint4_coalesced(pa[0], pa[1], pa[2], pa[3], tid4);
            uint4 oa1 = pack4_half2_to_uint4_coalesced(pa[4], pa[5], pa[6], pa[7], tid4);
            uint4 ob0 = pack4_half2_to_uint4_coalesced(pb[0], pb[1], pb[2], pb[3], tid4);
            uint4 ob1 = pack4_half2_to_uint4_coalesced(pb[4], pb[5], pb[6], pb[7], tid4);
            if (row_a < L) {
                *reinterpret_cast<uint4*>(dst + row_a * HEAD_DIM + d0 + tid4 * 8) = oa0;
                *reinterpret_cast<uint4*>(dst + row_a * HEAD_DIM + d0 + 32 + tid4 * 8) = oa1;
            }
            if (row_b < L) {
                *reinterpret_cast<uint4*>(dst + row_b * HEAD_DIM + d0 + tid4 * 8) = ob0;
                *reinterpret_cast<uint4*>(dst + row_b * HEAD_DIM + d0 + 32 + tid4 * 8) = ob1;
            }
        };
        run_tile(r_lo);
        run_tile(r_hi);
    }
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
struct StateScanSmem {
    alignas(16) fp16 S_T[32][128];     //  8,192 B (swiz_xor8): transposed [dv][dk] for WMMA B
    alignas(16) fp16 Delta_T[32][64];  //  4,096 B (swiz_xor8): transposed [dv][t] for WMMA B
    alignas(16) fp16 U[64][32];        //  4,096 B (swiz32)
    union {
        alignas(16) fp16 W[64][128];   // 16,384 B (swiz_xor8) - Phase A
        alignas(16) fp16 K_T[128][64]; // 16,384 B (swiz_t64)  - Phase B: transposed [dk][t] for WMMA A
    };
    alignas(16) fp16 Q[64][128];       // 16,384 B (swiz_xor8)
    alignas(16) fp16 Lmat[1][64][64];  //  8,192 B (swiz_xor8, single buffer; cp_async is sync)
};
static_assert(sizeof(StateScanSmem) <= 65536, "HIP StateScanSmem must fit in 64 KiB LDS");
#else
struct StateScanSmem {
    alignas(16) fp16 S[128][32];       //  8,192 B (swiz32)
    alignas(16) fp16 Delta[64][32];    //  4,096 B (swiz32)
    alignas(16) fp16 U[64][32];        //  4,096 B (swiz32)
    alignas(16) fp16 W[64][128];       // 16,384 B (swiz128)
    alignas(16) fp16 Q[64][128];       // 16,384 B (swiz128)
    alignas(16) fp16 K[64][128];       // 16,384 B (swiz128)
    alignas(16) fp16 Lmat[2][64][64];  // 16,384 B (swiz64, ping-pong)
};
#endif

// Stage 2 (Fused, 8 warps = 256 threads, L2-windowed, 2-barrier pipeline):
// Processes chunks of sequence s intersecting [c_begin, c_end).
// Each warp holds 16 dk rows x 32 dv cols of FP32 state S (16 regs/thread).
// W/U/L stream via cp.async while raw Q/K and precomputed exp scales prefetch into registers
// and write scaled values directly to smem (avoiding smem read-modify-write and all expf calls).
// CUDA Grid: (num_seqs, NV, 4), HIP Grid: (4, NV, num_seqs), Block: 256, Dynamic Smem: sizeof(StateScanSmem).
__global__ void gdn_chunk_state_scan_fused_d128_v32_w8_kernel(
    const fp16* __restrict__ q_norm,       // [T, NK, 128]
    const fp16* __restrict__ k_norm,       // [T, NK, 128]
    const float* __restrict__ g_scale_win, // [win_chunks, NV, G_SCALE_STRIDE]
    const fp16* __restrict__ l_win,        // [win_chunks, NV, 64, 64]
    const fp16* __restrict__ w_win,        // [win_chunks, NV, 64, 128]
    const fp16* __restrict__ u_win,        // [win_chunks, NV, 64, 128]
    float* __restrict__ state_pool,        // [num_slots, NV, 128, 128]
    float* __restrict__ core_out,          // [T, NV, 128]
    const ChunkMeta* __restrict__ chunk_meta,
    const int32_t* __restrict__ seq_chunk_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int c_begin, int c_end, int NK, int NV
) {
#if defined(__HIP_PLATFORM_AMD__)
    const int dv_base = static_cast<int>(blockIdx.x) * 32;
    const int hv = blockIdx.y;
    const int s = blockIdx.z;
#else
    const int s = blockIdx.x;
    const int hv = blockIdx.y;
    const int dv_base = static_cast<int>(blockIdx.z) * 32;
#endif
    const int hk = hv / (NV / NK);

    const int tid = threadIdx.x;
    const int wid = tid >> 5; // 0..7
    const int lane = tid & 31;
#if !defined(__HIP_PLATFORM_AMD__)
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
#endif

    const int slot = seq_slots[s];
    const bool seq_reset = seq_resets[s] != 0;
    const int seq_c0 = seq_chunk_starts[s];
    const int seq_c1 = seq_chunk_starts[s + 1];

    float* st_base = state_pool + (static_cast<size_t>(slot) * NV + hv) * HEAD_DIM * HEAD_DIM;

    const int w_c0 = max(seq_c0, c_begin);
    const int w_c1 = min(seq_c1, c_end);
    if (w_c0 >= w_c1) return;

    // Reset state only when processing the first chunk of this sequence.
    const bool reset_now = seq_reset && (w_c0 == seq_c0);

    const int wm = wid >> 1;      // 0..3 (row tile of 16)
    const int wn = wid & 1;       // 0..1 (col tile of 16)
    const int r0 = wm * 16;
    const int c_off = wn * 16;

    // Per-thread row/col mapping for 64x128 (4 uint4s), 64x64 (2 uint4s), and 64x32 (1 uint4).
    const int ld_r0 = tid >> 4;          // 0..15
    const int ld_c8 = (tid & 15) * 8;    // 0, 8, .., 120
    const int l_r0  = tid >> 3;          // 0..31
    const int l_c8  = (tid & 7) * 8;     // 0, 8, .., 56
    const int u_r   = tid >> 2;          // 0..63
    const int u_c8  = (tid & 3) * 8;     // 0, 8, 16, 24

    extern __shared__ __align__(16) uint8_t dyn_smem[];
    StateScanSmem& sm = *reinterpret_cast<StateScanSmem*>(dyn_smem);

#if defined(__HIP_PLATFORM_AMD__)
    // Load FP32 state S[128, 32]: wave wid owns dk in [wid*16 .. wid*16+15], dv in [0..31] (2 WMMA tiles).
    amd_wmma::F32x8 st[2] = {};
    if (!reset_now) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int dv = dv_base + n * 16 + amd_wmma::acc_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dk = wid * 16 + amd_wmma::acc_row(lane, i);
                st[n][i] = st_base[static_cast<size_t>(dk) * HEAD_DIM + dv];
            }
        }
    }

    auto spill_S = [&]() {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            store_f32x8_transposed_16x16(sm.S_T, n * 16, wid * 16, st[n], lane);
        }
    };

    auto load_WULQ = [&](int ci_load, const ChunkMeta& cm_ld, const float* gs_ld) {
        const int lci_ld = ci_load - c_begin;
        const int L_ld = cm_ld.len;
        const size_t chv_ld = static_cast<size_t>(lci_ld) * NV + hv;
        const fp16* w_src = w_win + chv_ld * 64 * HEAD_DIM;
        const fp16* u_src = u_win + chv_ld * 64 * HEAD_DIM + dv_base;
        const fp16* l_src = l_win + chv_ld * 64 * 64;
        #pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            const int sc = swiz_xor8(r, ld_c8);
            if (r < L_ld) {
                *reinterpret_cast<uint4*>(&sm.W[r][sc]) =
                    *reinterpret_cast<const uint4*>(w_src + static_cast<size_t>(r) * HEAD_DIM + ld_c8);
                const uint4 qv = *reinterpret_cast<const uint4*>(
                    q_norm + (static_cast<size_t>(cm_ld.tok_start + r) * NK + hk) * HEAD_DIM + ld_c8);
                *reinterpret_cast<uint4*>(&sm.Q[r][sc]) = scale_fp16x8_f32(qv, gs_ld[r]);
            } else {
                *reinterpret_cast<uint4*>(&sm.W[r][sc]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sm.Q[r][sc]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        {
            const int sc_u = swiz32(u_r, u_c8);
            *reinterpret_cast<uint4*>(&sm.U[u_r][sc_u]) = (u_r < L_ld)
                ? *reinterpret_cast<const uint4*>(u_src + static_cast<size_t>(u_r) * HEAD_DIM + u_c8)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        // Skip strictly upper-triangular 12 tiles of Lmat (never read by L * Delta).
        #pragma unroll 1
        for (int k = 0; k < 2; ++k) {
            const int r = l_r0 + k * 32;
            if (l_c8 < (((r >> 4) + 1) << 4)) {
                *reinterpret_cast<uint4*>(&sm.Lmat[0][r][swiz_xor8(r, l_c8)]) =
                    *reinterpret_cast<const uint4*>(l_src + r * 64 + l_c8);
            }
        }
    };

    for (int ci = w_c0; ci < w_c1; ++ci) {
        const ChunkMeta cm = chunk_meta[ci];
        const float* gs_cur = g_scale_win + (static_cast<size_t>(ci - c_begin) * NV + hv) * G_SCALE_STRIDE;
        const int tok_start = cm.tok_start;
        const int L = cm.len;
        const float chunk_decay = gs_cur[128];

        spill_S();
        load_WULQ(ci, cm, gs_cur);
        __syncthreads();

        // Phase A: Fused W * S and Q_scaled * S (sharing one S_T B-fragment load), then Delta_T = (U - W * S)^T.
        amd_wmma::F32x8 acc_ws = {};
        amd_wmma::F32x8 acc_o  = {};
        {
            const int a_row = r0 + (lane & 15);
            const int s_row = c_off + (lane & 15);
            #pragma unroll 1
            for (int kk = 0; kk < HEAD_DIM; kk += 16) {
                const amd_wmma::F16x16 b_s = amd_wmma::load_f16(
                    &sm.S_T[s_row][swiz_xor8(s_row, kk)],
                    &sm.S_T[s_row][swiz_xor8(s_row, kk + 8)]);
                const amd_wmma::F16x16 a_w = amd_wmma::load_f16(
                    &sm.W[a_row][swiz_xor8(a_row, kk)],
                    &sm.W[a_row][swiz_xor8(a_row, kk + 8)]);
                acc_ws = amd_wmma::mma_exact(a_w, b_s, acc_ws);
                const amd_wmma::F16x16 a_q = amd_wmma::load_f16(
                    &sm.Q[a_row][swiz_xor8(a_row, kk)],
                    &sm.Q[a_row][swiz_xor8(a_row, kk + 8)]);
                acc_o = amd_wmma::mma_exact(a_q, b_s, acc_o);
            }
        }
        {
            const int dv_local = c_off + amd_wmma::acc_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0 + amd_wmma::acc_row(lane, i);
                if (row < L) {
                    const float u_val = __half2float(sm.U[row][swiz32(row, dv_local)]);
                    acc_ws[i] = u_val - acc_ws[i];
                } else {
                    acc_ws[i] = 0.0f;
                }
            }
            store_f32x8_transposed_16x16(sm.Delta_T, c_off, r0, acc_ws, lane);
        }

        // sm.K_T aliases sm.W on HIP to fit in 64 KiB LDS; finish all Phase A sm.W reads first.
        __syncthreads();
        {
            const int sub_r = lane >> 3;
            const int sub_c = lane & 7;
            const int wid_r = wid >> 1;
            const int d_base = (wid & 1) * 64 + sub_c * 8;
            #pragma unroll 1
            for (int k = 0; k < 4; ++k) {
                const int r = k * 16 + (wid_r >> 1) * 8 + sub_r * 2 + (wid_r & 1);
                uint4 kp = make_uint4(0u, 0u, 0u, 0u);
                if (r < L) {
                    const uint4 k_raw = *reinterpret_cast<const uint4*>(
                        k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + d_base);
                    kp = scale_fp16x8_f32(k_raw, gs_cur[64 + r]);
                }
                store_fp16x8_transposed_64(sm.K_T, d_base, r, kp);
            }
        }
        __syncthreads();

        // Phase B: O += L * Delta -> core_out, then S = exp(g_last) * S + K_scaled^T * Delta.
        {
            const int k_limit = min(64, r0 + 16);
            const int l_row = r0 + (lane & 15);
            const int d_row = c_off + (lane & 15);
            #pragma unroll 1
            for (int kk = 0; kk < k_limit; kk += 16) {
                const amd_wmma::F16x16 a_l = amd_wmma::load_f16(
                    &sm.Lmat[0][l_row][swiz_xor8(l_row, kk)],
                    &sm.Lmat[0][l_row][swiz_xor8(l_row, kk + 8)]);
                const amd_wmma::F16x16 b_d = amd_wmma::load_f16(
                    &sm.Delta_T[d_row][swiz_xor8(d_row, kk)],
                    &sm.Delta_T[d_row][swiz_xor8(d_row, kk + 8)]);
                acc_o = amd_wmma::mma_exact(a_l, b_d, acc_o);
            }
            const int gc = dv_base + c_off + amd_wmma::acc_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = r0 + amd_wmma::acc_row(lane, i);
                if (row < L) {
                    core_out[(static_cast<size_t>(tok_start + row) * NV + hv) * HEAD_DIM + gc] = acc_o[i];
                }
            }
        }

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                st[n][i] *= chunk_decay;
            }
        }
        {
            const int k_row = wid * 16 + (lane & 15);
            #pragma unroll 1
            for (int t0 = 0; t0 < L; t0 += 16) {
                const amd_wmma::F16x16 a_k = amd_wmma::load_f16(
                    &sm.K_T[k_row][swiz_t64(k_row, t0)],
                    &sm.K_T[k_row][swiz_t64(k_row, t0 + 8)]);
                #pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int d_row = n * 16 + (lane & 15);
                    const amd_wmma::F16x16 b_d = amd_wmma::load_f16(
                        &sm.Delta_T[d_row][swiz_xor8(d_row, t0)],
                        &sm.Delta_T[d_row][swiz_xor8(d_row, t0 + 8)]);
                    st[n] = amd_wmma::mma_exact(a_k, b_d, st[n]);
                }
            }
        }

        if (ci + 1 < w_c1) {
            // Wait for all Phase B reads of sm.K_T, sm.Lmat[0], and sm.Delta_T before loading next chunk.
            __syncthreads();
        }
    }

    // Write final FP32 state S back to state_pool
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int dv = dv_base + n * 16 + amd_wmma::acc_col(lane);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dk = wid * 16 + amd_wmma::acc_row(lane, i);
            st_base[static_cast<size_t>(dk) * HEAD_DIM + dv] = st[n][i];
        }
    }
#else
    // Load FP32 state S[128, 32]: warp wid owns dk in [wid*16 .. wid*16+15], dv in [0..31] (4 n-tiles).
    float st[4][4];
    const int s_dk0 = wid * 16 + gid;
    const int s_dk1 = s_dk0 + 8;
    if (reset_now) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            st[n][0] = st[n][1] = st[n][2] = st[n][3] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int dv = dv_base + n * 8 + tid4 * 2;
            float2 v0 = *reinterpret_cast<const float2*>(st_base + static_cast<size_t>(s_dk0) * HEAD_DIM + dv);
            float2 v1 = *reinterpret_cast<const float2*>(st_base + static_cast<size_t>(s_dk1) * HEAD_DIM + dv);
            st[n][0] = v0.x;
            st[n][1] = v0.y;
            st[n][2] = v1.x;
            st[n][3] = v1.y;
        }
    }

    auto spill_S = [&]() {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c = n * 8 + tid4 * 2;
            *reinterpret_cast<__half2*>(&sm.S[s_dk0][swiz32(s_dk0, c)]) =
                pack_f32_to_fp16x2_finite(st[n][0], st[n][1]);
            *reinterpret_cast<__half2*>(&sm.S[s_dk1][swiz32(s_dk1, c)]) =
                pack_f32_to_fp16x2_finite(st[n][2], st[n][3]);
        }
    };

    auto async_load_WUL = [&](int ci_load, int l_buf_idx) {
        const int lci_ld = ci_load - c_begin;
        const ChunkMeta cm_ld = chunk_meta[ci_load];
        const int L_ld = cm_ld.len;
        const size_t chv_ld = static_cast<size_t>(lci_ld) * NV + hv;
        const fp16* w_src = w_win + chv_ld * 64 * HEAD_DIM;
        const fp16* u_src = u_win + chv_ld * 64 * HEAD_DIM + dv_base;
        const fp16* l_src = l_win + chv_ld * 64 * 64;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            const int src_bytes = (r < L_ld) ? 16 : 0;
            const int r_safe = (r < L_ld) ? r : 0;
            cp_async_cg_16_zfill(&sm.W[r][swiz_xor8(r, ld_c8)],
                w_src + static_cast<size_t>(r_safe) * HEAD_DIM + ld_c8, src_bytes);
        }
        {
            const int src_bytes = (u_r < L_ld) ? 16 : 0;
            const int r_safe = (u_r < L_ld) ? u_r : 0;
            cp_async_cg_16_zfill(&sm.U[u_r][swiz32(u_r, u_c8)],
                u_src + static_cast<size_t>(r_safe) * HEAD_DIM + u_c8, src_bytes);
        }
        // Skip strictly upper-triangular 12 tiles of Lmat (never read by L * Delta).
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int r = l_r0 + k * 32;
            if (l_c8 < (((r >> 4) + 1) << 4)) {
                cp_async_cg_16(&sm.Lmat[l_buf_idx][r][swiz_xor8(r, l_c8)], l_src + r * 64 + l_c8);
            }
        }
        cp_async_commit();
    };

    // Prologue for first chunk w_c0
    ChunkMeta cm = chunk_meta[w_c0];
    const float* gs_cur = g_scale_win + (static_cast<size_t>(w_c0 - c_begin) * NV + hv) * G_SCALE_STRIDE;
    async_load_WUL(w_c0, 0);
    float chunk_decay = gs_cur[128];
    float sc_k[4];
    {
        uint4 q_reg[4];
        float sc_q[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            if (r < cm.len) {
                q_reg[k] = *reinterpret_cast<const uint4*>(
                    q_norm + (static_cast<size_t>(cm.tok_start + r) * NK + hk) * HEAD_DIM + ld_c8);
                sc_q[k] = gs_cur[r];
                sc_k[k] = gs_cur[64 + r];
            } else {
                q_reg[k] = make_uint4(0, 0, 0, 0);
                sc_q[k] = 0.0f;
                sc_k[k] = 0.0f;
            }
        }
        spill_S();
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            uint4 outp = (r < cm.len) ? scale_fp16x8_f32(q_reg[k], sc_q[k]) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.Q[r][swiz_xor8(r, ld_c8)]) = outp;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    for (int ci = w_c0; ci < w_c1; ++ci) {
        const int tok_start = cm.tok_start;
        const int L = cm.len;
        const int l_cur = (ci - w_c0) & 1;

        // Prefetch raw k_norm(ci) into registers while computing W * S and Q * S (zero smem contention).
        uint4 k_reg[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            k_reg[k] = (r < L)
                ? *reinterpret_cast<const uint4*>(
                      k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + ld_c8)
                : make_uint4(0, 0, 0, 0);
        }

        // Phase A: Fused W * S and Q_scaled * S (reusing S ldmatrix), then Delta = U - W * S
        // (reading prefetched sm.U), and scale prefetched k_reg directly into sm.K (all before Barrier A).
        float acc_ws[2][4] = {};
        float acc_o[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < HEAD_DIM; kk += 16) {
            uint32_t wa0, wa1, wa2, wa3, qa0, qa1, qa2, qa3, b0, b1, b2, b3;
            const int a_row = r0 + (lane & 15);
            const int a_col = swiz_xor8(a_row, kk + ((lane >> 4) * 8));
            ldmatrix_x4(wa0, wa1, wa2, wa3, &sm.W[a_row][a_col]);
            ldmatrix_x4(qa0, qa1, qa2, qa3, &sm.Q[a_row][a_col]);
            const int s_row = kk + (lane & 15);
            const int s_col = swiz32(s_row, c_off + ((lane >> 4) * 8));
            ldmatrix_x4_trans(b0, b1, b2, b3, &sm.S[s_row][s_col]);
            mma_m16n8k16_f16(acc_ws[0][0], acc_ws[0][1], acc_ws[0][2], acc_ws[0][3], wa0, wa1, wa2, wa3, b0, b1);
            mma_m16n8k16_f16(acc_ws[1][0], acc_ws[1][1], acc_ws[1][2], acc_ws[1][3], wa0, wa1, wa2, wa3, b2, b3);
            mma_m16n8k16_f16(acc_o[0][0], acc_o[0][1], acc_o[0][2], acc_o[0][3], qa0, qa1, qa2, qa3, b0, b1);
            mma_m16n8k16_f16(acc_o[1][0], acc_o[1][1], acc_o[1][2], acc_o[1][3], qa0, qa1, qa2, qa3, b2, b3);
        }

        {
            const int ra = r0 + gid;
            const int rb = r0 + gid + 8;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int lc = c_off + n * 8 + tid4 * 2;
                const int sca = swiz32(ra, lc);
                const int scb = swiz32(rb, lc);
                __half2 da = __float2half2_rn(0.0f);
                __half2 db = __float2half2_rn(0.0f);
                if (ra < L) {
                    float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&sm.U[ra][sca]));
                    da = pack_f32_to_fp16x2_finite(uf.x - acc_ws[n][0], uf.y - acc_ws[n][1]);
                }
                if (rb < L) {
                    float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&sm.U[rb][scb]));
                    db = pack_f32_to_fp16x2_finite(uf.x - acc_ws[n][2], uf.y - acc_ws[n][3]);
                }
                *reinterpret_cast<__half2*>(&sm.Delta[ra][sca]) = da;
                *reinterpret_cast<__half2*>(&sm.Delta[rb][scb]) = db;
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = ld_r0 + k * 16;
            uint4 outp = (r < L) ? scale_fp16x8_f32(k_reg[k], sc_k[k]) : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm.K[r][swiz_xor8(r, ld_c8)]) = outp;
        }
        __syncthreads();

        // Phase B: Prefetch W/U/L(ci+1) via cp.async and Q(ci+1) + decay scales into registers
        // while computing O += L * Delta, core_out store, and S = exp(g_last) * S + K_scaled^T * Delta.
        const bool has_next = (ci + 1 < w_c1);
        ChunkMeta cm_next{};
        float decay_next = 0.0f;
        uint4 q_next[4];
        float sc_q_next[4] = {};
        float sc_k_next[4] = {};
        if (has_next) {
            cm_next = chunk_meta[ci + 1];
            const float* gs_next = g_scale_win + (static_cast<size_t>(ci + 1 - c_begin) * NV + hv) * G_SCALE_STRIDE;
            async_load_WUL(ci + 1, l_cur ^ 1);
            decay_next = gs_next[128];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = ld_r0 + k * 16;
                if (r < cm_next.len) {
                    q_next[k] = *reinterpret_cast<const uint4*>(
                        q_norm + (static_cast<size_t>(cm_next.tok_start + r) * NK + hk) * HEAD_DIM + ld_c8);
                    sc_q_next[k] = gs_next[r];
                    sc_k_next[k] = gs_next[64 + r];
                } else {
                    q_next[k] = make_uint4(0, 0, 0, 0);
                }
            }
        }

        // O += L * Delta -> core_out
        const int k_limit = min(64, r0 + 16);
        for (int kk = 0; kk < k_limit; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            const int l_row = r0 + (lane & 15);
            const int l_col = swiz_xor8(l_row, kk + ((lane >> 4) * 8));
            ldmatrix_x4(a0, a1, a2, a3, &sm.Lmat[l_cur][l_row][l_col]);
            const int d_row = kk + (lane & 15);
            const int d_col = swiz32(d_row, c_off + ((lane >> 4) * 8));
            ldmatrix_x4_trans(b0, b1, b2, b3, &sm.Delta[d_row][d_col]);
            mma_m16n8k16_f16(acc_o[0][0], acc_o[0][1], acc_o[0][2], acc_o[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f16(acc_o[1][0], acc_o[1][1], acc_o[1][2], acc_o[1][3], a0, a1, a2, a3, b2, b3);
        }
        {
            const int ra = r0 + gid;
            const int rb = r0 + gid + 8;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int gc = dv_base + c_off + n * 8 + tid4 * 2;
                if (ra < L) {
                    *reinterpret_cast<float2*>(
                        core_out + (static_cast<size_t>(tok_start + ra) * NV + hv) * HEAD_DIM + gc
                    ) = make_float2(acc_o[n][0], acc_o[n][1]);
                }
                if (rb < L) {
                    *reinterpret_cast<float2*>(
                        core_out + (static_cast<size_t>(tok_start + rb) * NV + hv) * HEAD_DIM + gc
                    ) = make_float2(acc_o[n][2], acc_o[n][3]);
                }
            }
        }

        // S = exp(g_last) * S + K_scaled^T * Delta (no barrier needed after L * Delta)
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            st[n][0] *= chunk_decay;
            st[n][1] *= chunk_decay;
            st[n][2] *= chunk_decay;
            st[n][3] *= chunk_decay;
        }

        const int dk0 = wid * 16;
        for (int t0 = 0; t0 < L; t0 += 16) {
            uint32_t a0, a1, a2, a3;
            const int k_row = t0 + ((lane >> 4) * 8) + (lane & 7);
            const int k_col = swiz_xor8(k_row, dk0 + (((lane >> 3) & 1) * 8));
            ldmatrix_x4_trans(a0, a1, a2, a3, &sm.K[k_row][k_col]);

            const int d_row = t0 + (lane & 15);
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &sm.Delta[d_row][swiz32(d_row, 0 + ((lane >> 4) * 8))]);
            ldmatrix_x4_trans(b0_2, b1_2, b0_3, b1_3, &sm.Delta[d_row][swiz32(d_row, 16 + ((lane >> 4) * 8))]);

            mma_m16n8k16_f16(st[0][0], st[0][1], st[0][2], st[0][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_f16(st[1][0], st[1][1], st[1][2], st[1][3], a0, a1, a2, a3, b0_1, b1_1);
            mma_m16n8k16_f16(st[2][0], st[2][1], st[2][2], st[2][3], a0, a1, a2, a3, b0_2, b1_2);
            mma_m16n8k16_f16(st[3][0], st[3][1], st[3][2], st[3][3], a0, a1, a2, a3, b0_3, b1_3);
        }

        if (has_next) {
            spill_S();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int r = ld_r0 + k * 16;
                uint4 outp = (r < cm_next.len) ? scale_fp16x8_f32(q_next[k], sc_q_next[k]) : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm.Q[r][swiz_xor8(r, ld_c8)]) = outp;
                sc_k[k] = sc_k_next[k];
            }
            cm = cm_next;
            chunk_decay = decay_next;
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Write final FP32 state S back to state_pool
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        int dv = dv_base + n * 8 + tid4 * 2;
        *reinterpret_cast<float2*>(st_base + static_cast<size_t>(s_dk0) * HEAD_DIM + dv) =
            make_float2(st[n][0], st[n][1]);
        *reinterpret_cast<float2*>(st_base + static_cast<size_t>(s_dk1) * HEAD_DIM + dv) =
            make_float2(st[n][2], st[n][3]);
    }
#endif
}

// ============================================================================
// 3. Scratchpad & Host Launch Helpers
// ============================================================================

struct ScratchView {
    ChunkMeta* chunk_meta = nullptr;       // [max_chunks]
    int32_t* seq_chunk_starts = nullptr;   // [num_seqs + 1]
    fp16* q_norm = nullptr;                // [T, NK, 128]
    fp16* k_norm = nullptr;                // [T, NK, 128]
    float* g_scale_win = nullptr;          // [win_chunks, NV, G_SCALE_STRIDE]
    fp16* l_win = nullptr;                 // [win_chunks, NV, 64, 64]
    fp16* w_win = nullptr;                 // [win_chunks, NV, 64, 128]
    fp16* u_win = nullptr;                 // [win_chunks, NV, 64, 128]

    template <typename Arena>
    static ScratchView allocate(Arena& arena, size_t T, size_t num_seqs, size_t NK, size_t NV) {
        const size_t chunks = max_chunk_count(T, num_seqs);
        const size_t win_heads = std::min<size_t>(chunks, CHUNK_WINDOW) * NV;
        const size_t window = win_heads * CHUNK_SIZE;
        ScratchView v;
        v.chunk_meta = arena.template alloc<ChunkMeta>(chunks);
        v.seq_chunk_starts = arena.template alloc<int32_t>(num_seqs + 1);
        v.q_norm = arena.template alloc<fp16>(T * NK * HEAD_DIM);
        v.k_norm = arena.template alloc<fp16>(T * NK * HEAD_DIM);
        v.g_scale_win = arena.template alloc<float>(win_heads * G_SCALE_STRIDE);
        v.l_win = arena.template alloc<fp16>(window * CHUNK_SIZE);
        v.w_win = arena.template alloc<fp16>(window * HEAD_DIM);
        v.u_win = arena.template alloc<fp16>(window * HEAD_DIM);
        return v;
    }
};

inline cudaError_t launch_conv1d_silu(
    cudaStream_t stream,
    const fp16* qkv_in,
    const fp16* conv_w,
    fp16* qkv_out,
    fp16* conv_state,
    const uint32_t* query_starts,
    const int32_t* seq_slots,
    const uint8_t* seq_resets,
    int T, int num_seqs, int CH, int ksize
) {
    constexpr int T_TILE = 16;
    constexpr int BLOCK = 128;
    const int t_blocks = (T + T_TILE - 1) / T_TILE;
    const int c_blocks = (CH / 4 + BLOCK - 1) / BLOCK;
    // Keep channels adjacent without imposing grid.y's 65,535-block limit on tokens.
    const dim3 grid(c_blocks, std::min(t_blocks, 65535), (t_blocks + 65534) / 65535);
    gdn_conv1d_silu_prefill_k4_vec4_kernel<T_TILE><<<grid, BLOCK, 0, stream>>>(
        qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets, T, num_seqs, CH);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    gdn_conv1d_update_state_kernel<<<dim3(num_seqs, (CH + 255) / 256), 256, 0, stream>>>(
        qkv_in, conv_state, query_starts, seq_slots, seq_resets, CH, ksize);
    return cudaGetLastError();
}

inline cudaError_t configure_chunk_scan_d128() {
    return cudaFuncSetAttribute(
        gdn_chunk_state_scan_fused_d128_v32_w8_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(sizeof(StateScanSmem)));
}

inline cudaError_t launch_chunk_scan_d128(
    cudaStream_t stream,
    const ScratchView& scratch,
    const fp16* qkv,
    const float* beta_buf,
    const float* g_buf,
    float* state_pool,
    float* core_out,
    const uint32_t* query_starts,
    const int32_t* seq_slots,
    const uint8_t* seq_resets,
    int T, int num_seqs, int NK, int NV
) {
    const int max_chunks = static_cast<int>(max_chunk_count(T, num_seqs));

#if defined(__HIP_PLATFORM_AMD__)
    const dim3 qk_grid((NK + 3) / 4, std::min(T, 65535), (T + 65534) / 65535);
    gdn_qk_norm_d128_fp16_kernel<<<qk_grid, 256, 0, stream>>>(
#else
    gdn_qk_norm_d128_fp16_kernel<<<dim3((T + 3) / 4, NK), 256, 0, stream>>>(
#endif
        qkv, scratch.q_norm, scratch.k_norm,
        query_starts, scratch.chunk_meta, scratch.seq_chunk_starts,
        T, num_seqs, max_chunks, NK, NV);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    for (int c_begin = 0; c_begin < max_chunks; c_begin += CHUNK_WINDOW) {
        const int win = std::min(CHUNK_WINDOW, max_chunks - c_begin);
        const int c_end = c_begin + win;

#if defined(__HIP_PLATFORM_AMD__)
        // Dispatch head-major per chunk so adjacent CUs share q_norm/k_norm and coalesce V/output writes.
        gdn_chunk_prep_d128_fp16_kernel<<<dim3(NV, win), 256, 0, stream>>>(
#else
        gdn_chunk_prep_d128_fp16_kernel<<<dim3(win, NV), 256, 0, stream>>>(
#endif
            qkv,
            scratch.q_norm,
            scratch.k_norm,
            beta_buf, g_buf,
            scratch.chunk_meta,
            scratch.g_scale_win,
            scratch.l_win,
            scratch.w_win,
            scratch.u_win,
            c_begin, NK, NV);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

#if defined(__HIP_PLATFORM_AMD__)
        // Dispatch dv-major per head so all 4 dv CTAs sharing W/Q/K/L/g_scale stay adjacent in MALL.
        const dim3 scan_grid(4, NV, num_seqs);
#else
        const dim3 scan_grid(num_seqs, NV, 4);
#endif
        gdn_chunk_state_scan_fused_d128_v32_w8_kernel<<<scan_grid, 256, sizeof(StateScanSmem), stream>>>(
            scratch.q_norm,
            scratch.k_norm,
            scratch.g_scale_win,
            scratch.l_win,
            scratch.w_win,
            scratch.u_win,
            state_pool, core_out,
            scratch.chunk_meta,
            scratch.seq_chunk_starts,
            seq_slots, seq_resets, c_begin, c_end, NK, NV);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return cudaSuccess;
}

} // namespace gdn_prefill
} // namespace qwen4
