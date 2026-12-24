#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace qwen4 {
namespace gdn_prefill {

using fp16 = __half;

static constexpr int CHUNK_SIZE = 64;
static constexpr int HEAD_DIM = 128;
static constexpr int PREFILL_THRESHOLD = 16;
static constexpr int CHUNK_WINDOW = 8; // 512 tokens per L2-resident pass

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
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __half22float2(ih[j]);
        oh[j] = pack_f32_to_fp16x2_finite(f.x * sc, f.y * sc);
    }
    return out;
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr
) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr
) {
    uint32_t addr = smem_u32(ptr);
    asm volatile(
        "ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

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
    const int c0 = (static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x)) * 4;
    if (c0 >= CH) return;

    const int t_start = static_cast<int>(blockIdx.x) * T_TILE;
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
            uint2 pack = *reinterpret_cast<const uint2*>(qkv_in + static_cast<size_t>(t) * CH + c0);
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

    if (q_len == 0 && !reset) return;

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

__global__ void gdn_build_chunks_kernel(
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
// Grid: (T, NK), Block: 64 (warp 0 -> Q, warp 1 -> K).
__global__ void gdn_qk_norm_d128_fp16_kernel(
    const fp16* __restrict__ qkv, // [T, 2*NK*128 + NV*128]
    fp16* __restrict__ q_norm,    // [T, NK, 128]
    fp16* __restrict__ k_norm,    // [T, NK, 128]
    int NK, int NV
) {
    const int t = blockIdx.x;
    const int hk = blockIdx.y;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int k_dim = NK * HEAD_DIM;
    const int qkv_stride = 2 * k_dim + NV * HEAD_DIM;
    const fp16* src = qkv + static_cast<size_t>(t) * qkv_stride + (wid == 0 ? 0 : k_dim) + hk * HEAD_DIM;
    fp16* dst = (wid == 0 ? q_norm : k_norm) + (static_cast<size_t>(t) * NK + hk) * HEAD_DIM;

    uint2 pack = *reinterpret_cast<const uint2*>(src + lane * 4);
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
    if (wid == 0) inv *= q_scale;

    uint2 opack;
    __half2* oh = reinterpret_cast<__half2*>(&opack);
    oh[0] = __floats2half2_rn(f0.x * inv, f0.y * inv);
    oh[1] = __floats2half2_rn(f1.x * inv, f1.y * inv);
    *reinterpret_cast<uint2*>(dst + lane * 4) = opack;
}

// Stage 1: Per-(chunk in [c_begin, c_begin + win_chunks), hv) computes:
//   - cumulative decay G_i -> g_cum_win [win_chunks, NV, 64]
//   - intra-chunk attention L -> l_win [win_chunks, NV, 64, 64] (FP16)
//   - exact FP32 inverse T = (I + A)^-1
//   - WY factors W, U -> w_win, u_win [win_chunks, NV, 64, 128] (FP16)
// Zero stack frame (all MMA accumulators live in registers).
// Grid: (win_chunks, NV), Block: 128 (4 warps).
__global__ void gdn_chunk_prep_d128_fp16_kernel(
    const fp16* __restrict__ qkv,       // [T, 2*NK*128 + NV*128]
    const fp16* __restrict__ q_norm,    // [T, NK, 128]
    const fp16* __restrict__ k_norm,    // [T, NK, 128]
    const float* __restrict__ beta_buf, // [T, NV]
    const float* __restrict__ g_buf,    // [T, NV]
    const ChunkMeta* __restrict__ chunk_meta,
    float* __restrict__ g_cum_win,      // [win_chunks, NV, 64]
    fp16* __restrict__ l_win,           // [win_chunks, NV, 64, 64]
    fp16* __restrict__ w_win,           // [win_chunks, NV, 64, 128]
    fp16* __restrict__ u_win,           // [win_chunks, NV, 64, 128]
    int c_begin, int NK, int NV
) {
    const int lci = blockIdx.x;
    const int ci = c_begin + lci;
    const int hv = blockIdx.y;
    const ChunkMeta cm = chunk_meta[ci];
    if (cm.len <= 0) return;

    const int L = cm.len;
    const int tok_start = cm.tok_start;
    const int hk = hv / (NV / NK);
    const int k_dim = NK * HEAD_DIM;
    const int qkv_stride = 2 * k_dim + NV * HEAD_DIM;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;
    const int r0 = wid * 16;

    __shared__ float sh_G[64];
    __shared__ float sh_beta[64];
    alignas(16) __shared__ union {
        fp16  H[64][136]; // 17,408 B
        fp16  T16[64][72];//  9,216 B
        float F[64][68];  // 17,408 B
    } buf0;
    alignas(16) __shared__ union {
        fp16  H[64][136]; // 17,408 B
        float F[64][68];  // 17,408 B
    } buf1;

    // 1. Load beta, G, Q[L, 128] -> buf0.H, K[L, 128] -> buf1.H
    if (tid < 64) {
        sh_beta[tid] = (tid < L) ? beta_buf[static_cast<size_t>(tok_start + tid) * NV + hv] : 0.0f;
        sh_G[tid] = (tid < L) ? g_buf[static_cast<size_t>(tok_start + tid) * NV + hv] : 0.0f;
    }
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        uint4 qv = make_uint4(0, 0, 0, 0);
        uint4 kv = make_uint4(0, 0, 0, 0);
        if (r < L) {
            size_t off = (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + c8;
            qv = *reinterpret_cast<const uint4*>(q_norm + off);
            kv = *reinterpret_cast<const uint4*>(k_norm + off);
        }
        *reinterpret_cast<uint4*>(&buf0.H[r][c8]) = qv;
        *reinterpret_cast<uint4*>(&buf1.H[r][c8]) = kv;
    }
    __syncthreads();

    float* g_dst = g_cum_win + (static_cast<size_t>(lci) * NV + hv) * 64;
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < L; ++i) {
            acc += sh_G[i];
            sh_G[i] = acc;
            g_dst[i] = acc;
        }
        for (int i = L; i < 64; ++i) {
            sh_G[i] = acc;
            g_dst[i] = acc;
        }
    }
    __syncthreads();

    // 2. Compute L = tril(Q * K^T) * exp(G_i - G_j) and A = strict_tril(K * K^T) * beta_i * exp(G_i - G_j).
    // Full compile-time unroll over nt=0..7 keeps acc_l and acc_a strictly in registers (0 stack frame).
    float acc_l[8][4] = {};
    float acc_a[8][4] = {};
    const int max_nt = (wid + 1) * 2; // 2, 4, 6, 8

    #pragma unroll
    for (int kk = 0; kk < HEAD_DIM; kk += 16) {
        uint32_t qa0, qa1, qa2, qa3;
        uint32_t ka0, ka1, ka2, ka3;
        const int a_row = r0 + (lane & 15);
        const int a_col = kk + ((lane >> 4) * 8);
        ldmatrix_x4(qa0, qa1, qa2, qa3, &buf0.H[a_row][a_col]);
        ldmatrix_x4(ka0, ka1, ka2, ka3, &buf1.H[a_row][a_col]);

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt < max_nt) {
                const int b_row = nt * 8 + (lane & 7);
                const int b_col = kk + (((lane >> 3) & 1) * 8);
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, &buf1.H[b_row][b_col]);
                mma_m16n8k16_f16(acc_l[nt][0], acc_l[nt][1], acc_l[nt][2], acc_l[nt][3],
                                 qa0, qa1, qa2, qa3, b0, b1);
                mma_m16n8k16_f16(acc_a[nt][0], acc_a[nt][1], acc_a[nt][2], acc_a[nt][3],
                                 ka0, ka1, ka2, ka3, b0, b1);
            }
        }
    }
    __syncthreads();

    // Store L -> l_win, strict lower A -> buf0.F, identity -> buf1.F (reusing each expf for both L and A).
    {
        fp16* l_dst = l_win + (static_cast<size_t>(lci) * NV + hv) * 64 * 64;
        const int row_a = r0 + gid;
        const int row_b = r0 + gid + 8;
        const float ga = sh_G[row_a];
        const float gb = sh_G[row_b];
        const float ba = sh_beta[row_a];
        const float bb = sh_beta[row_b];

        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c_even = nt * 8 + tid4 * 2;
            const int c_odd = c_even + 1;
            const float gc_even = sh_G[c_even];
            const float gc_odd = sh_G[c_odd];

            float ea0 = (row_a < L && c_even <= row_a) ? expf(ga - gc_even) : 0.0f;
            float ea1 = (row_a < L && c_odd  <= row_a) ? expf(ga - gc_odd ) : 0.0f;
            float eb0 = (row_b < L && c_even <= row_b) ? expf(gb - gc_even) : 0.0f;
            float eb1 = (row_b < L && c_odd  <= row_b) ? expf(gb - gc_odd ) : 0.0f;

            *reinterpret_cast<__half2*>(l_dst + row_a * 64 + c_even) =
                __floats2half2_rn(ea0 * acc_l[nt][0], ea1 * acc_l[nt][1]);
            *reinterpret_cast<__half2*>(l_dst + row_b * 64 + c_even) =
                __floats2half2_rn(eb0 * acc_l[nt][2], eb1 * acc_l[nt][3]);

            buf0.F[row_a][c_even] = (c_even < row_a) ? (ba * ea0 * acc_a[nt][0]) : 0.0f;
            buf0.F[row_a][c_odd ] = (c_odd  < row_a) ? (ba * ea1 * acc_a[nt][1]) : 0.0f;
            buf0.F[row_b][c_even] = (c_even < row_b) ? (bb * eb0 * acc_a[nt][2]) : 0.0f;
            buf0.F[row_b][c_odd ] = (c_odd  < row_b) ? (bb * eb1 * acc_a[nt][3]) : 0.0f;

            buf1.F[row_a][c_even] = (row_a == c_even) ? 1.0f : 0.0f;
            buf1.F[row_a][c_odd ] = (row_a == c_odd ) ? 1.0f : 0.0f;
            buf1.F[row_b][c_even] = (row_b == c_even) ? 1.0f : 0.0f;
            buf1.F[row_b][c_odd ] = (row_b == c_odd ) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 3. Exact FP32 block inversion of unit lower-triangular (I + A) in buf0.F -> T in buf1.F
    {
        const int base = wid * 16;
        if (lane < 16) {
            const int j = lane;
            for (int r = 1; r < 16; ++r) {
                float val = (j == r) ? 1.0f : 0.0f;
                if (j < r) {
                    val = -buf0.F[base + r][base + j];
                    for (int m = j + 1; m < r; ++m) {
                        val = fmaf(-buf0.F[base + r][base + m], buf1.F[base + m][base + j], val);
                    }
                }
                buf1.F[base + r][base + j] = val;
                __syncwarp(0x0000ffffu);
            }
        }
    }
    __syncthreads();

    {
        const int blk = wid >> 1;
        const int sub = wid & 1;
        const int row_base = blk * 32 + 16;
        const int col_base = blk * 32;
        const int scratch_r = blk * 16;
        const int idx0 = (sub * 32 + lane) * 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int id = idx0 + e;
            int r = id >> 4;
            int c = id & 15;
            float sum = 0.0f;
            for (int k = c; k < 16; ++k) {
                sum = fmaf(buf0.F[row_base + r][col_base + k], buf1.F[col_base + k][col_base + c], sum);
            }
            buf1.F[scratch_r + r][32 + c] = sum;
        }
    }
    __syncthreads();
    {
        const int blk = wid >> 1;
        const int sub = wid & 1;
        const int row_base = blk * 32 + 16;
        const int col_base = blk * 32;
        const int scratch_r = blk * 16;
        const int idx0 = (sub * 32 + lane) * 4;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            int id = idx0 + e;
            int r = id >> 4;
            int c = id & 15;
            float sum = 0.0f;
            for (int k = 0; k <= r; ++k) {
                sum = fmaf(buf1.F[row_base + r][row_base + k], buf1.F[scratch_r + k][32 + c], sum);
            }
            buf1.F[row_base + r][col_base + c] = -sum;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        float sum = 0.0f;
        for (int k = c; k < 32; ++k) {
            sum = fmaf(buf0.F[32 + r][k], buf1.F[k][c], sum);
        }
        buf1.F[r][32 + c] = sum;
    }
    __syncthreads();
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        int r = idx >> 5;
        int c = idx & 31;
        float sum = 0.0f;
        for (int k = 0; k <= r; ++k) {
            sum = fmaf(buf1.F[32 + r][32 + k], buf1.F[k][32 + c], sum);
        }
        buf1.F[32 + r][c] = -sum;
    }
    __syncthreads();

    // Convert lower-triangular T from buf1.F (FP32) into buf0.T16 (FP16) with zeroed upper triangle.
    for (int idx = tid; idx < 64 * 32; idx += 128) {
        int r = idx >> 5;
        int c2 = (idx & 31) * 2;
        float v0 = (c2 <= r) ? buf1.F[r][c2] : 0.0f;
        float v1 = (c2 + 1 <= r) ? buf1.F[r][c2 + 1] : 0.0f;
        *reinterpret_cast<__half2*>(&buf0.T16[r][c2]) = pack_f32_to_fp16x2_finite(v0, v1);
    }
    __syncthreads();

    // 4. Compute W = T * (beta * exp(G) * K) -> w_win [win_chunks, NV, 64, 128]
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        uint4 outp = make_uint4(0, 0, 0, 0);
        if (r < L) {
            float sc = sh_beta[r] * expf(sh_G[r]);
            uint4 kv = *reinterpret_cast<const uint4*>(
                k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + c8);
            outp = scale_fp16x8_f32(kv, sc);
        }
        *reinterpret_cast<uint4*>(&buf1.H[r][c8]) = outp;
    }
    __syncthreads();

    {
        fp16* w_dst = w_win + (static_cast<size_t>(lci) * NV + hv) * 64 * HEAD_DIM;
        const int k_limit = min(64, r0 + 16);
        const int row_a = r0 + gid;
        const int row_b = r0 + gid + 8;
        #pragma unroll
        for (int d0 = 0; d0 < HEAD_DIM; d0 += 64) {
            float acc[8][4] = {};
            for (int kk = 0; kk < k_limit; kk += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &buf0.T16[r0 + (lane & 15)][kk + ((lane >> 4) * 8)]);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    int n_col = d0 + nt2 * 16 + ((lane >> 4) * 8);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &buf1.H[kk + (lane & 15)][n_col]);
                    mma_m16n8k16_f16(acc[nt2 * 2 + 0][0], acc[nt2 * 2 + 0][1],
                                     acc[nt2 * 2 + 0][2], acc[nt2 * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16(acc[nt2 * 2 + 1][0], acc[nt2 * 2 + 1][1],
                                     acc[nt2 * 2 + 1][2], acc[nt2 * 2 + 1][3], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = d0 + nt * 8 + tid4 * 2;
                if (row_a < L) {
                    *reinterpret_cast<__half2*>(w_dst + row_a * HEAD_DIM + col) =
                        pack_f32_to_fp16x2_finite(acc[nt][0], acc[nt][1]);
                }
                if (row_b < L) {
                    *reinterpret_cast<__half2*>(w_dst + row_b * HEAD_DIM + col) =
                        pack_f32_to_fp16x2_finite(acc[nt][2], acc[nt][3]);
                }
            }
        }
    }
    __syncthreads();

    // 5. Compute U = T * (beta * V) -> u_win [win_chunks, NV, 64, 128]
    for (int idx = tid; idx < 64 * 16; idx += 128) {
        int r = idx >> 4;
        int c8 = (idx & 15) * 8;
        uint4 outp = make_uint4(0, 0, 0, 0);
        if (r < L) {
            uint4 vv = *reinterpret_cast<const uint4*>(
                qkv + static_cast<size_t>(tok_start + r) * qkv_stride + 2 * k_dim + hv * HEAD_DIM + c8);
            outp = scale_fp16x8_f32(vv, sh_beta[r]);
        }
        *reinterpret_cast<uint4*>(&buf1.H[r][c8]) = outp;
    }
    __syncthreads();

    {
        fp16* u_dst = u_win + (static_cast<size_t>(lci) * NV + hv) * 64 * HEAD_DIM;
        const int k_limit = min(64, r0 + 16);
        const int row_a = r0 + gid;
        const int row_b = r0 + gid + 8;
        #pragma unroll
        for (int d0 = 0; d0 < HEAD_DIM; d0 += 64) {
            float acc[8][4] = {};
            for (int kk = 0; kk < k_limit; kk += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &buf0.T16[r0 + (lane & 15)][kk + ((lane >> 4) * 8)]);
                #pragma unroll
                for (int nt2 = 0; nt2 < 4; ++nt2) {
                    int n_col = d0 + nt2 * 16 + ((lane >> 4) * 8);
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4_trans(b0, b1, b2, b3, &buf1.H[kk + (lane & 15)][n_col]);
                    mma_m16n8k16_f16(acc[nt2 * 2 + 0][0], acc[nt2 * 2 + 0][1],
                                     acc[nt2 * 2 + 0][2], acc[nt2 * 2 + 0][3], a0, a1, a2, a3, b0, b1);
                    mma_m16n8k16_f16(acc[nt2 * 2 + 1][0], acc[nt2 * 2 + 1][1],
                                     acc[nt2 * 2 + 1][2], acc[nt2 * 2 + 1][3], a0, a1, a2, a3, b2, b3);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                int col = d0 + nt * 8 + tid4 * 2;
                if (row_a < L) {
                    *reinterpret_cast<__half2*>(u_dst + row_a * HEAD_DIM + col) =
                        pack_f32_to_fp16x2_finite(acc[nt][0], acc[nt][1]);
                }
                if (row_b < L) {
                    *reinterpret_cast<__half2*>(u_dst + row_b * HEAD_DIM + col) =
                        pack_f32_to_fp16x2_finite(acc[nt][2], acc[nt][3]);
                }
            }
        }
    }
}

// Stage 2 (Fused, 8 warps = 256 threads, L2-windowed):
// Processes chunks of sequence s intersecting [c_begin, c_end).
// Each warp holds 16 dk rows x 32 dv cols of FP32 state S (16 regs/thread -> high occupancy).
// For [64 x 32] intermediates, warps form a 4x2 grid (wm = wid >> 1, wn = wid & 1 -> 16x16 per warp).
// Grid: (num_seqs, NV, 4), Block: 256.
__global__ void gdn_chunk_state_scan_fused_d128_v32_w8_kernel(
    const fp16* __restrict__ q_norm,     // [T, NK, 128]
    const fp16* __restrict__ k_norm,     // [T, NK, 128]
    const float* __restrict__ g_cum_win, // [win_chunks, NV, 64]
    const fp16* __restrict__ l_win,      // [win_chunks, NV, 64, 64]
    const fp16* __restrict__ w_win,      // [win_chunks, NV, 64, 128]
    const fp16* __restrict__ u_win,      // [win_chunks, NV, 64, 128]
    float* __restrict__ state_pool,      // [num_slots, NV, 128, 128]
    float* __restrict__ core_out,        // [T, NV, 128]
    const ChunkMeta* __restrict__ chunk_meta,
    const int32_t* __restrict__ seq_chunk_starts,
    const int32_t* __restrict__ seq_slots,
    const uint8_t* __restrict__ seq_resets,
    int c_begin, int c_end, int NK, int NV
) {
    const int s = blockIdx.x;
    const int hv = blockIdx.y;
    const int dv_base = static_cast<int>(blockIdx.z) * 32;
    const int hk = hv / (NV / NK);

    const int tid = threadIdx.x;
    const int wid = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid4 = lane & 3;

    const int slot = seq_slots[s];
    const bool seq_reset = seq_resets[s] != 0;
    const int seq_c0 = seq_chunk_starts[s];
    const int seq_c1 = seq_chunk_starts[s + 1];

    float* st_base = state_pool + (static_cast<size_t>(slot) * NV + hv) * HEAD_DIM * HEAD_DIM;

    // Idle slot (q_len == 0): only zero on the very first window (c_begin == 0) if reset is set.
    if (seq_c0 == seq_c1) {
        if (c_begin == 0 && seq_reset) {
            for (int idx = tid; idx < HEAD_DIM * 16; idx += 256) {
                int dk = idx >> 4;
                int dv2 = (idx & 15) * 2;
                *reinterpret_cast<float2*>(st_base + static_cast<size_t>(dk) * HEAD_DIM + dv_base + dv2) =
                    make_float2(0.0f, 0.0f);
            }
        }
        return;
    }

    const int w_c0 = max(seq_c0, c_begin);
    const int w_c1 = min(seq_c1, c_end);
    if (w_c0 >= w_c1) return;

    // Reset state only when processing the first chunk of this sequence.
    const bool reset_now = seq_reset && (w_c0 == seq_c0);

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

    const int wm = wid >> 1;      // 0..3 (row tile of 16)
    const int wn = wid & 1;       // 0..1 (col tile of 16)
    const int r0 = wm * 16;
    const int c_off = wn * 16;

    __shared__ float sh_G[64];
    __shared__ float sh_expG[64];
    alignas(16) __shared__ fp16 sh_delta[64][40]; // 5,120 B
    alignas(16) __shared__ union {
        struct {
            fp16 S[128][40];  // 10,240 B
            fp16 A[64][136];  // 17,408 B
        } sa;
        fp16 L[64][72];       //  9,216 B
        fp16 K[64][136];      // 17,408 B
    } smem;

    for (int ci = w_c0; ci < w_c1; ++ci) {
        const int lci = ci - c_begin;
        const ChunkMeta cm = chunk_meta[ci];
        const int tok_start = cm.tok_start;
        const int L = cm.len;
        const size_t chunk_hv = static_cast<size_t>(lci) * NV + hv;

        // 1. Load G, spill FP32 S -> FP16 smem.sa.S, load W -> smem.sa.A
        if (tid < 64) {
            float gv = g_cum_win[chunk_hv * 64 + tid];
            sh_G[tid] = gv;
            sh_expG[tid] = (tid < L) ? expf(gv) : 0.0f;
        }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            int c = n * 8 + tid4 * 2;
            *reinterpret_cast<__half2*>(&smem.sa.S[s_dk0][c]) = pack_f32_to_fp16x2_finite(st[n][0], st[n][1]);
            *reinterpret_cast<__half2*>(&smem.sa.S[s_dk1][c]) = pack_f32_to_fp16x2_finite(st[n][2], st[n][3]);
        }
        {
            const fp16* w_src = w_win + chunk_hv * 64 * HEAD_DIM;
            for (int idx = tid; idx < 64 * 16; idx += 256) {
                int r = idx >> 4;
                int c8 = (idx & 15) * 8;
                *reinterpret_cast<uint4*>(&smem.sa.A[r][c8]) =
                    (r < L) ? *reinterpret_cast<const uint4*>(w_src + r * HEAD_DIM + c8) : make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Delta = U - W * S -> sh_delta[64][40]
        float acc_ws[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < HEAD_DIM; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.sa.A[r0 + (lane & 15)][kk + ((lane >> 4) * 8)]);
            ldmatrix_x4_trans(b0, b1, b2, b3, &smem.sa.S[kk + (lane & 15)][c_off + ((lane >> 4) * 8)]);
            mma_m16n8k16_f16(acc_ws[0][0], acc_ws[0][1], acc_ws[0][2], acc_ws[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f16(acc_ws[1][0], acc_ws[1][1], acc_ws[1][2], acc_ws[1][3], a0, a1, a2, a3, b2, b3);
        }
        {
            const fp16* u_src = u_win + chunk_hv * 64 * HEAD_DIM;
            const int ra = r0 + gid;
            const int rb = r0 + gid + 8;
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const int lc = c_off + n * 8 + tid4 * 2;
                const int gc = dv_base + lc;
                __half2 da = __float2half2_rn(0.0f);
                __half2 db = __float2half2_rn(0.0f);
                if (ra < L) {
                    float2 uf = __half22float2(*reinterpret_cast<const __half2*>(u_src + ra * HEAD_DIM + gc));
                    da = pack_f32_to_fp16x2_finite(uf.x - acc_ws[n][0], uf.y - acc_ws[n][1]);
                }
                if (rb < L) {
                    float2 uf = __half22float2(*reinterpret_cast<const __half2*>(u_src + rb * HEAD_DIM + gc));
                    db = pack_f32_to_fp16x2_finite(uf.x - acc_ws[n][2], uf.y - acc_ws[n][3]);
                }
                *reinterpret_cast<__half2*>(&sh_delta[ra][lc]) = da;
                *reinterpret_cast<__half2*>(&sh_delta[rb][lc]) = db;
            }
        }
        __syncthreads();

        // 3. Load Q_scaled = exp(G) * Q -> smem.sa.A, compute O = Q_scaled * S
        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            uint4 outp = make_uint4(0, 0, 0, 0);
            if (r < L) {
                uint4 qv = *reinterpret_cast<const uint4*>(
                    q_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + c8);
                outp = scale_fp16x8_f32(qv, sh_expG[r]);
            }
            *reinterpret_cast<uint4*>(&smem.sa.A[r][c8]) = outp;
        }
        __syncthreads();

        float acc_o[2][4] = {};
        #pragma unroll
        for (int kk = 0; kk < HEAD_DIM; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.sa.A[r0 + (lane & 15)][kk + ((lane >> 4) * 8)]);
            ldmatrix_x4_trans(b0, b1, b2, b3, &smem.sa.S[kk + (lane & 15)][c_off + ((lane >> 4) * 8)]);
            mma_m16n8k16_f16(acc_o[0][0], acc_o[0][1], acc_o[0][2], acc_o[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_f16(acc_o[1][0], acc_o[1][1], acc_o[1][2], acc_o[1][3], a0, a1, a2, a3, b2, b3);
        }
        __syncthreads();

        // 4. Load L[64, 64] -> smem.L, accumulate O += L * Delta, write final core_out
        {
            const fp16* l_src = l_win + chunk_hv * 64 * 64;
            for (int idx = tid; idx < 64 * 8; idx += 256) {
                int r = idx >> 3;
                int c8 = (idx & 7) * 8;
                *reinterpret_cast<uint4*>(&smem.L[r][c8]) = *reinterpret_cast<const uint4*>(l_src + r * 64 + c8);
            }
        }
        __syncthreads();

        const int k_limit = min(64, r0 + 16);
        for (int kk = 0; kk < k_limit; kk += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, &smem.L[r0 + (lane & 15)][kk + ((lane >> 4) * 8)]);
            ldmatrix_x4_trans(b0, b1, b2, b3, &sh_delta[kk + (lane & 15)][c_off + ((lane >> 4) * 8)]);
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
        __syncthreads();

        // 5. Update FP32 state S <- exp(G_{L-1}) * S + K_scaled^T * Delta
        const float g_last = sh_G[L - 1];
        const float chunk_decay = expf(g_last);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            st[n][0] *= chunk_decay;
            st[n][1] *= chunk_decay;
            st[n][2] *= chunk_decay;
            st[n][3] *= chunk_decay;
        }

        if (tid < 64) {
            sh_expG[tid] = (tid < L) ? expf(g_last - sh_G[tid]) : 0.0f;
        }
        __syncthreads();

        for (int idx = tid; idx < 64 * 16; idx += 256) {
            int r = idx >> 4;
            int c8 = (idx & 15) * 8;
            uint4 outp = make_uint4(0, 0, 0, 0);
            if (r < L) {
                uint4 kv = *reinterpret_cast<const uint4*>(
                    k_norm + (static_cast<size_t>(tok_start + r) * NK + hk) * HEAD_DIM + c8);
                outp = scale_fp16x8_f32(kv, sh_expG[r]);
            }
            *reinterpret_cast<uint4*>(&smem.K[r][c8]) = outp;
        }
        __syncthreads();

        const int dk0 = wid * 16;
        for (int t0 = 0; t0 < L; t0 += 16) {
            uint32_t a0, a1, a2, a3;
            const int k_row = t0 + ((lane >> 4) * 8) + (lane & 7);
            const int k_col = dk0 + (((lane >> 3) & 1) * 8);
            ldmatrix_x4_trans(a0, a1, a2, a3, &smem.K[k_row][k_col]);

            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            ldmatrix_x4_trans(b0_0, b1_0, b0_1, b1_1, &sh_delta[t0 + (lane & 15)][0 + ((lane >> 4) * 8)]);
            ldmatrix_x4_trans(b0_2, b1_2, b0_3, b1_3, &sh_delta[t0 + (lane & 15)][16 + ((lane >> 4) * 8)]);

            mma_m16n8k16_f16(st[0][0], st[0][1], st[0][2], st[0][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_f16(st[1][0], st[1][1], st[1][2], st[1][3], a0, a1, a2, a3, b0_1, b1_1);
            mma_m16n8k16_f16(st[2][0], st[2][1], st[2][2], st[2][3], a0, a1, a2, a3, b0_2, b1_2);
            mma_m16n8k16_f16(st[3][0], st[3][1], st[3][2], st[3][3], a0, a1, a2, a3, b0_3, b1_3);
        }
        __syncthreads();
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
}

// ============================================================================
// 3. Scratchpad & Host Launch Helpers
// ============================================================================

struct ScratchView {
    ChunkMeta* chunk_meta = nullptr;       // [max_chunks]
    int32_t* seq_chunk_starts = nullptr;   // [num_seqs + 1]
    fp16* q_norm = nullptr;                // [T, NK, 128]
    fp16* k_norm = nullptr;                // [T, NK, 128]
    float* g_cum_win = nullptr;            // [win_chunks, NV, 64]
    fp16* l_win = nullptr;                 // [win_chunks, NV, 64, 64]
    fp16* w_win = nullptr;                 // [win_chunks, NV, 64, 128]
    fp16* u_win = nullptr;                 // [win_chunks, NV, 64, 128]

    static constexpr size_t align256(size_t n) {
        return (n + 255) & ~static_cast<size_t>(255);
    }

    static ScratchView bind(void* base, size_t T, size_t num_seqs, size_t NK, size_t NV,
                            size_t* out_bytes = nullptr) {
        ScratchView v;
        if (T < static_cast<size_t>(PREFILL_THRESHOLD)) {
            if (out_bytes) *out_bytes = 0;
            return v;
        }
        const size_t max_chunks = max_chunk_count(T, num_seqs);
        const size_t win_chunks = std::min<size_t>(max_chunks, static_cast<size_t>(CHUNK_WINDOW));
        uint8_t* p = static_cast<uint8_t*>(base);
        size_t off = 0;
        auto take = [&](size_t bytes) -> void* {
            const size_t pos = align256(off);
            off = pos + bytes;
            return p ? (p + pos) : nullptr;
        };
        v.chunk_meta = static_cast<ChunkMeta*>(take(max_chunks * sizeof(ChunkMeta)));
        v.seq_chunk_starts = static_cast<int32_t*>(take((std::max<size_t>(num_seqs, 1) + 1) * sizeof(int32_t)));
        v.q_norm = static_cast<fp16*>(take(T * NK * HEAD_DIM * sizeof(fp16)));
        v.k_norm = static_cast<fp16*>(take(T * NK * HEAD_DIM * sizeof(fp16)));
        v.g_cum_win = static_cast<float*>(take(win_chunks * NV * CHUNK_SIZE * sizeof(float)));
        v.l_win = static_cast<fp16*>(take(win_chunks * NV * CHUNK_SIZE * CHUNK_SIZE * sizeof(fp16)));
        v.w_win = static_cast<fp16*>(take(win_chunks * NV * CHUNK_SIZE * HEAD_DIM * sizeof(fp16)));
        v.u_win = static_cast<fp16*>(take(win_chunks * NV * CHUNK_SIZE * HEAD_DIM * sizeof(fp16)));
        if (out_bytes) *out_bytes = align256(off);
        return v;
    }

    static size_t scratch_bytes(size_t T, size_t num_seqs, size_t NK, size_t NV) {
        size_t bytes = 0;
        (void)bind(nullptr, T, num_seqs, NK, NV, &bytes);
        return bytes;
    }
};

template<typename BufT>
struct Scratch {
    BufT chunk_meta;       // [max_chunks] ChunkMeta
    BufT seq_chunk_starts; // [num_seqs + 1] int32_t
    BufT q_norm;           // [T, NK, 128] fp16
    BufT k_norm;           // [T, NK, 128] fp16
    BufT g_cum_win;        // [win_chunks, NV, 64] float
    BufT l_win;            // [win_chunks, NV, 64, 64] fp16
    BufT w_win;            // [win_chunks, NV, 64, 128] fp16
    BufT u_win;            // [win_chunks, NV, 64, 128] fp16

    bool ensure(size_t T, size_t num_seqs, size_t NK, size_t NV) {
        if (T < static_cast<size_t>(PREFILL_THRESHOLD)) return false;
        const size_t max_chunks = max_chunk_count(T, num_seqs);
        const size_t win_chunks = std::min<size_t>(max_chunks, static_cast<size_t>(CHUNK_WINDOW));
        bool moved = false;
        moved |= chunk_meta.ensure(max_chunks * sizeof(ChunkMeta));
        moved |= seq_chunk_starts.ensure((std::max<size_t>(num_seqs, 1) + 1) * sizeof(int32_t));
        moved |= q_norm.ensure(T * NK * HEAD_DIM * sizeof(fp16));
        moved |= k_norm.ensure(T * NK * HEAD_DIM * sizeof(fp16));
        moved |= g_cum_win.ensure(win_chunks * NV * CHUNK_SIZE * sizeof(float));
        moved |= l_win.ensure(win_chunks * NV * CHUNK_SIZE * CHUNK_SIZE * sizeof(fp16));
        moved |= w_win.ensure(win_chunks * NV * CHUNK_SIZE * HEAD_DIM * sizeof(fp16));
        moved |= u_win.ensure(win_chunks * NV * CHUNK_SIZE * HEAD_DIM * sizeof(fp16));
        return moved;
    }

    ScratchView view() const {
        ScratchView v;
        v.chunk_meta = chunk_meta.template as<ChunkMeta>();
        v.seq_chunk_starts = seq_chunk_starts.template as<int32_t>();
        v.q_norm = q_norm.template as<fp16>();
        v.k_norm = k_norm.template as<fp16>();
        v.g_cum_win = g_cum_win.template as<float>();
        v.l_win = l_win.template as<fp16>();
        v.w_win = w_win.template as<fp16>();
        v.u_win = u_win.template as<fp16>();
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
    gdn_conv1d_silu_prefill_k4_vec4_kernel<T_TILE><<<dim3(t_blocks, c_blocks), BLOCK, 0, stream>>>(
        qkv_in, conv_w, qkv_out, conv_state, query_starts, seq_slots, seq_resets, T, num_seqs, CH);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    gdn_conv1d_update_state_kernel<<<dim3(num_seqs, (CH + 255) / 256), 256, 0, stream>>>(
        qkv_in, conv_state, query_starts, seq_slots, seq_resets, CH, ksize);
    return cudaGetLastError();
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

    gdn_build_chunks_kernel<<<1, 1, 0, stream>>>(
        query_starts,
        scratch.chunk_meta,
        scratch.seq_chunk_starts,
        num_seqs, max_chunks);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    gdn_qk_norm_d128_fp16_kernel<<<dim3(T, NK), 64, 0, stream>>>(
        qkv,
        scratch.q_norm,
        scratch.k_norm,
        NK, NV);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    for (int c_begin = 0; c_begin < max_chunks; c_begin += CHUNK_WINDOW) {
        const int win = std::min(CHUNK_WINDOW, max_chunks - c_begin);
        const int c_end = c_begin + win;

        gdn_chunk_prep_d128_fp16_kernel<<<dim3(win, NV), 128, 0, stream>>>(
            qkv,
            scratch.q_norm,
            scratch.k_norm,
            beta_buf, g_buf,
            scratch.chunk_meta,
            scratch.g_cum_win,
            scratch.l_win,
            scratch.w_win,
            scratch.u_win,
            c_begin, NK, NV);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        gdn_chunk_state_scan_fused_d128_v32_w8_kernel<<<dim3(num_seqs, NV, 4), 256, 0, stream>>>(
            scratch.q_norm,
            scratch.k_norm,
            scratch.g_cum_win,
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

template<typename BufT>
inline cudaError_t launch_chunk_scan_d128(
    cudaStream_t stream,
    Scratch<BufT>& scratch,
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
    return launch_chunk_scan_d128(
        stream, scratch.view(), qkv, beta_buf, g_buf, state_pool, core_out,
        query_starts, seq_slots, seq_resets, T, num_seqs, NK, NV);
}

} // namespace gdn_prefill
} // namespace qwen4
