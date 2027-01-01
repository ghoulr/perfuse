#pragma once

#include "qwen4_kv.cuh"
#include "qwen4_mma.cuh"

// Tensor Core (SM 8.0+) FP16 / on-chip dequantized INT4 paged prefill attention for Qwen4
// head_dim=256, GQA-8. Preserves existing KV layouts and QSA sparse selection semantics:
//   FP16 k_cache / v_cache: [num_blocks, num_kv_heads, block_size, 256]
//   INT4 k_cache / v_cache: [num_blocks, num_kv_heads, block_size] of QuantTileD256
//   q_buf / attn_out:       [T, num_heads, 256]
//
// All kernels share the transposed m16n8k16 formulation:
//   S^T = K @ Q^T   (16 keys x 8 GQA heads per MMA)
//   O^T = V^T @ P^T (256 dims x 8 GQA heads, 16 tiles of 16x8)
// Keeping Q[8, 256] in 32 regs and O^T[256, 8] in 64 regs avoids register spilling while
// using a double-buffered half-D (BK x 128) XOR-swizzled shared-memory pipeline and zero
// extra global workspace. INT4 paths prefetch compressed tiles into registers across the
// preceding MMA phase and cooperatively dequantize into the same XOR-swizzled FP16 buffers.

namespace qwen4_attn {

struct alignas(16) Half8 {
    __half2 v[4];
};

__device__ __forceinline__ uint32_t pair_bits_f16(__half a, __half b) {
    return static_cast<uint32_t>(__half_as_ushort(a)) |
           (static_cast<uint32_t>(__half_as_ushort(b)) << 16);
}

using qwen4::cp_async_cg_16;
using qwen4::cp_async_cg_16_zfill;
using qwen4::cp_async_commit;
using qwen4::ldmatrix_x4;
using qwen4::ldmatrix_x4_trans;

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    static_assert(N == 0 || N == 1, "qwen4_attn::cp_async_wait only supports 0 or 1");
    qwen4::cp_async_wait<N>();
}

__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int src_even = (2 * t) * 4 + (g >> 1);
    const int src_odd = src_even + 4;
    const uint32_t w_even = __shfl(v, src_even, 32);
    const uint32_t w_odd = __shfl(v, src_odd, 32);
    const uint32_t lo = (g & 1) ? (w_even >> 16) : (w_even & 0xFFFFu);
    const uint32_t hi = (g & 1) ? (w_odd >> 16) : (w_odd & 0xFFFFu);
    return lo | (hi << 16);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v));
    return r;
#else
    return v;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    qwen4::mma_m16n8k16_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ int swiz_vt_col(int d) {
    return ((d & 7) ^ ((d >> 3) & 7) ^ ((d >> 5) & 3)) & 7;
}

__device__ __forceinline__ int amd_kv_rsub(int tid) {
    const int lane = tid & 31;
    return (((lane >> 2) & 3) << 1) | (lane >> 4);
}

__device__ __forceinline__ int amd_kv_col(int tid) {
    return ((tid >> 5) << 2) | (tid & 3);
}

__device__ __forceinline__ int amd_kv64_rsub(int tid) {
    const int lane = tid & 31;
    return ((tid >> 6) << 3) | (((lane >> 2) & 3) << 1) | (lane >> 4);
}

__device__ __forceinline__ int amd_kv64_col(int tid) {
    return (((tid >> 5) & 1) << 2) | (tid & 3);
}

__device__ __forceinline__ int swiz_k64(int r) {
    return ((r & 3) << 1) | ((r >> 2) & 1);
}

// Single-instruction RDNA hardware exp2f (v_exp_f32_e32). Matches HIP exp2f bit-for-bit
// for all x >= -126; inputs x < -126 flush to 0 instead of FP32 subnormals (< 2^-126),
// which are identically 0 in FP16 probabilities and vanish when added to sums >= 1.0.
__device__ __forceinline__ float amd_exp2f_fast(float x) {
    float r;
    asm("v_exp_f32_e32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

struct Fp16QuarterPrefetch {
    uint4 v[4];
};

__device__ __forceinline__ void sparse_union_slots_amd4(
    int32_t (&slots)[4], const uint32_t* pools, const int32_t* blocks,
    int iter, int total, int window, int r_sub, int block_size, int stride
) {
    const int start = iter * 16 + (r_sub >> 2);
    const bool full = (iter + 1) * 16 <= total;
    if (full && block_size == 16) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int pool = window + static_cast<int>(pools[start + s * 4] >> 4);
            const int blk = blocks[pool >> 2];
            slots[s] = blk * stride + ((pool & 3) << 2) + (r_sub & 3);
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = start + s * 4;
            slots[s] = -1;
            if (idx >= total) continue;
            const int pos = (window + static_cast<int>(pools[idx] >> 4)) * 4 + (r_sub & 3);
            const int page = block_size == 16 ? pos >> 4 : pos / block_size;
            const int off = block_size == 16 ? pos & 15 : pos % block_size;
            const int blk = blocks[page];
            slots[s] = blk * stride + off;
        }
    }
}

__device__ __forceinline__ Fp16QuarterPrefetch prefetch_kv_quarter64_amd(
    const __half* cache_head_base,
    const int32_t row_slots[4],
    int d_fp16_off,
    int tid,
    bool full_tile
) {
    Fp16QuarterPrefetch out;
    int c = amd_kv64_col(tid);
    asm volatile("" : "+v"(c));
    if (full_tile) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint4* src = reinterpret_cast<const uint4*>(
                cache_head_base + static_cast<size_t>(row_slots[s]) * 256 + d_fp16_off);
            out.v[s] = src[c];
        }
    } else {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int32_t slot = row_slots[s];
            out.v[s] = make_uint4(0u, 0u, 0u, 0u);
            if (slot >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    cache_head_base + static_cast<size_t>(slot) * 256 + d_fp16_off);
                out.v[s] = src[c];
            }
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    return out;
}

__device__ __forceinline__ void store_k_quarter64_amd(
    uint4 (*smem_k)[8],
    const Fp16QuarterPrefetch& pref,
    int tid
) {
    int c = amd_kv64_col(tid);
    int r_sub = amd_kv64_rsub(tid);
    asm volatile("" : "+v"(c), "+v"(r_sub));
    const int swiz_c = c ^ swiz_k64(r_sub);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        smem_k[s * 16 + r_sub][swiz_c] = pref.v[s];
    }
}

__device__ __forceinline__ void store_v_quarter64_trans_amd(
    uint4 (*smem_vt)[8],
    const Fp16QuarterPrefetch& pref,
    int tid
) {
    int c = amd_kv64_col(tid);
    int r_sub = amd_kv64_rsub(tid);
    asm volatile("" : "+v"(c), "+v"(r_sub));
    const int r_pair = (r_sub & 7) >> 1;
    const int hi = r_sub & 1;
    const int c_sub = r_sub >> 3;
    const int d0 = c * 8 + hi * 4;
    const int sw0 = swiz_vt_col(d0 + 0);
    const int sw1 = swiz_vt_col(d0 + 1);
    const int sw2 = swiz_vt_col(d0 + 2);
    const int sw3 = swiz_vt_col(d0 + 3);
    const uint32_t sel_lo = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel_hi = hi ? 0x03020706u : 0x07060302u;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const uint4 v = pref.v[s];
        const int c_u4 = (s << 1) | c_sub;
        const uint32_t send0 = hi ? v.x : v.z;
        const uint32_t send1 = hi ? v.y : v.w;
        const uint32_t peer0 = __builtin_amdgcn_permlanex16(send0, send0, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t peer1 = __builtin_amdgcn_permlanex16(send1, send1, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t my0 = hi ? v.z : v.x;
        const uint32_t my1 = hi ? v.w : v.y;
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 0][c_u4 ^ sw0])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_lo);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 1][c_u4 ^ sw1])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_hi);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 2][c_u4 ^ sw2])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_lo);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 3][c_u4 ^ sw3])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_hi);
    }
}

template <int Chunks>
__device__ __forceinline__ void mma_kq_quarter64_amd(
    qwen4::amd_wmma::F32x8 scores[Chunks],
    const uint4 (*smem_k)[8],
    const uint4 (*smem_q)[32],
    int d_chunk_off,
    int lane,
    uint32_t mask = 0xffffu
) {
    static_assert(Chunks == 4);
    if (!mask) return;
    int k_sub = lane & 15;
    int q_h = lane & 7;
    asm volatile("" : "+v"(k_sub), "+v"(q_h));
    const int swiz_k = swiz_k64(k_sub);
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const int dj = d_chunk_off + j;
        const qwen4::amd_wmma::F16x16 q_b = qwen4::amd_wmma::load_f16(
            &smem_q[q_h][(2 * dj) ^ q_h],
            &smem_q[q_h][(2 * dj + 1) ^ q_h]);
        const int kc0 = (2 * j) ^ swiz_k;
        const int kc1 = (2 * j + 1) ^ swiz_k;
        const qwen4::amd_wmma::F16x16 k_a0 = qwen4::amd_wmma::load_f16(
            &smem_k[0 * 16 + k_sub][kc0], &smem_k[0 * 16 + k_sub][kc1]);
        const qwen4::amd_wmma::F16x16 k_a1 = qwen4::amd_wmma::load_f16(
            &smem_k[1 * 16 + k_sub][kc0], &smem_k[1 * 16 + k_sub][kc1]);
        if ((mask & 0x000Fu) != 0u) scores[0] = qwen4::amd_wmma::mma_fused(k_a0, q_b, scores[0]);
        if ((mask & 0x00F0u) != 0u) scores[1] = qwen4::amd_wmma::mma_fused(k_a1, q_b, scores[1]);
        __builtin_amdgcn_sched_barrier(0);
        const qwen4::amd_wmma::F16x16 k_a2 = qwen4::amd_wmma::load_f16(
            &smem_k[2 * 16 + k_sub][kc0], &smem_k[2 * 16 + k_sub][kc1]);
        const qwen4::amd_wmma::F16x16 k_a3 = qwen4::amd_wmma::load_f16(
            &smem_k[3 * 16 + k_sub][kc0], &smem_k[3 * 16 + k_sub][kc1]);
        if ((mask & 0x0F00u) != 0u) scores[2] = qwen4::amd_wmma::mma_fused(k_a2, q_b, scores[2]);
        if ((mask & 0xF000u) != 0u) scores[3] = qwen4::amd_wmma::mma_fused(k_a3, q_b, scores[3]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

template <int Chunks>
__device__ __forceinline__ void mma_vp_quarter64_amd(
    float acc[16][4],
    const uint4 (*smem_vt)[8],
    const qwen4::amd_wmma::F16x16 p_a[Chunks],
    int d_chunk_off,
    int lane,
    uint32_t mask = 0xffffu
) {
    static_assert(Chunks == 4);
    if (!mask) return;
    const bool all_vis = (mask == 0xffffu);
    int d_sub = lane & 15;
    asm volatile("" : "+v"(d_sub));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int dj = d_chunk_off + j;
        const int d = j * 16 + d_sub;
        const int swiz = swiz_vt_col(d);
        qwen4::amd_wmma::F32x8 c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (all_vis) {
            const qwen4::amd_wmma::F16x16 v_b0 = qwen4::amd_wmma::load_f16(
                &smem_vt[d][0 ^ swiz], &smem_vt[d][1 ^ swiz]);
            const qwen4::amd_wmma::F16x16 v_b1 = qwen4::amd_wmma::load_f16(
                &smem_vt[d][2 ^ swiz], &smem_vt[d][3 ^ swiz]);
            c = qwen4::amd_wmma::mma_fused(p_a[0], v_b0, c);
            c = qwen4::amd_wmma::mma_fused(p_a[1], v_b1, c);
            __builtin_amdgcn_sched_barrier(0);
            const qwen4::amd_wmma::F16x16 v_b2 = qwen4::amd_wmma::load_f16(
                &smem_vt[d][4 ^ swiz], &smem_vt[d][5 ^ swiz]);
            const qwen4::amd_wmma::F16x16 v_b3 = qwen4::amd_wmma::load_f16(
                &smem_vt[d][6 ^ swiz], &smem_vt[d][7 ^ swiz]);
            c = qwen4::amd_wmma::mma_fused(p_a[2], v_b2, c);
            c = qwen4::amd_wmma::mma_fused(p_a[3], v_b3, c);
            __builtin_amdgcn_sched_barrier(0);
        } else {
            #pragma unroll
            for (int n = 0; n < Chunks; ++n) {
                if (((mask >> (n * 4)) & 0xFu) == 0u) continue;
                const qwen4::amd_wmma::F16x16 vb = qwen4::amd_wmma::load_f16(
                    &smem_vt[d][(2 * n) ^ swiz],
                    &smem_vt[d][(2 * n + 1) ^ swiz]);
                c = qwen4::amd_wmma::mma_fused(p_a[n], vb, c);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float ci = c[i];
            asm volatile("" : "+v"(ci));
            acc[dj][i] = __fadd_rn(acc[dj][i], ci);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

__device__ __forceinline__ int amd_q4_r0(int tid) {
    const int wid = tid >> 5;
    const int lane = tid & 31;
    return (wid << 3) | (((lane >> 2) & 3) << 1) | (lane >> 4);
}

// Loads Q[8, 256] for one token's 8 GQA heads into XOR-swizzled LDS smem_q[8][32] (uint4).
// Bank-conflict-free for both writes and wave32 WMMA B-fragment loads (col = lane & 7).
// When Int4KV=true, applies normalized H32 rotation in FP32 matching the CUDA path bit-for-bit.
template <bool Int4KV = false>
__device__ __forceinline__ void load_q_smem_gqa8_amd(
    uint4 (*smem_q)[32],
    const __half* q_token_group,
    int lane
) {
    if constexpr (!Int4KV) {
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            const uint4* src = reinterpret_cast<const uint4*>(q_token_group + h * 256);
            smem_q[h][lane ^ h] = src[lane];
        }
    } else {
        const int h = lane >> 2;
        const int t = lane & 3;
        const uint32_t* q_row = reinterpret_cast<const uint32_t*>(q_token_group + h * 256);
        auto unpack_h2 = [](uint32_t bits) -> float2 {
            __half lo = __ushort_as_half(static_cast<uint16_t>(bits & 0xFFFFu));
            __half hi = __ushort_as_half(static_cast<uint16_t>(bits >> 16));
            return make_float2(__half2float(lo), __half2float(hi));
        };
        auto pack_h2 = [](float a, float b) -> uint32_t {
            a = qwen4_kv::clamp_fp16(a);
            b = qwen4_kv::clamp_fp16(b);
            return pair_bits_f16(__float2half_rn(a), __float2half_rn(b));
        };
        #pragma unroll 1
        for (int grp32 = 0; grp32 < 8; ++grp32) {
            const int j0 = grp32 * 2;
            const int j1 = j0 + 1;
            const float2 f0 = unpack_h2(q_row[j0 * 8 + t]);
            const float2 f1 = unpack_h2(q_row[j0 * 8 + t + 4]);
            const float2 f2 = unpack_h2(q_row[j1 * 8 + t]);
            const float2 f3 = unpack_h2(q_row[j1 * 8 + t + 4]);
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            qwen4_kv::hadamard32_8x4(v, lane, qwen4_kv::INV_SQRT32);
            const int u4_base = grp32 * 4;
            reinterpret_cast<uint32_t*>(&smem_q[h][(u4_base + 0) ^ h])[t] = pack_h2(v[0], v[1]);
            reinterpret_cast<uint32_t*>(&smem_q[h][(u4_base + 1) ^ h])[t] = pack_h2(v[2], v[3]);
            reinterpret_cast<uint32_t*>(&smem_q[h][(u4_base + 2) ^ h])[t] = pack_h2(v[4], v[5]);
            reinterpret_cast<uint32_t*>(&smem_q[h][(u4_base + 3) ^ h])[t] = pack_h2(v[6], v[7]);
        }
    }
    __syncwarp();
}

// Native RDNA 3.5 wave32 16x16x16 WMMA KQ:
// Computes S^T[16 keys, 8 heads] += K[16 keys, 128 dims] @ Q[8 heads, 128 dims]^T
// for each visible 16-key chunk n in [0..Chunks-1].
// Keeps outer d-loop unrolled-1 to prevent VGPR spilling and reuses each Q fragment across all chunks.
template <int Chunks>
__device__ __forceinline__ void mma_kq_half128_amd(
    qwen4::amd_wmma::F32x8 scores[Chunks],
    const uint4 (*smem_k)[16],
    const uint4 (*smem_q)[32],
    int k_chunk_base,
    int d_chunk_off,
    int lane,
    uint32_t mask = 0xffffu
) {
    if (!mask) return;
    int k_sub = lane & 15;
    int q_h = lane & 7;
    // Prevent LICM from hoisting swizzled LDS addresses out of the outer KV loop.
    asm volatile("" : "+v"(k_sub), "+v"(q_h));
    const int swiz_k = k_sub & 7;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        const int dj = d_chunk_off + j;
        const qwen4::amd_wmma::F16x16 q_b = qwen4::amd_wmma::load_f16(
            &smem_q[q_h][(2 * dj) ^ q_h],
            &smem_q[q_h][(2 * dj + 1) ^ q_h]);
        const int kc0 = (2 * j) ^ swiz_k;
        const int kc1 = (2 * j + 1) ^ swiz_k;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (((mask >> (n * 4)) & 0xFu) == 0u) continue;
            const int kr = (k_chunk_base + n) * 16 + k_sub;
            const qwen4::amd_wmma::F16x16 k_a = qwen4::amd_wmma::load_f16(
                &smem_k[kr][kc0],
                &smem_k[kr][kc1]);
            scores[n] = qwen4::amd_wmma::mma_fused(k_a, q_b, scores[n]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
}

// Native RDNA 3.5 wave32 16x16x16 WMMA VP:
// Computes O[8 heads, 128 dims] += sum_n P[8 heads, 16 keys] @ V[16 keys, 128 dims].
// V is stored transposed in XOR-swizzled smem_vt[128 dims][8 uint4s] for direct load_f16.
// Accumulates each d-tile into a temporary F32x8 and adds rows 0..3 into acc[dj][0..3]
// through a register barrier so LLVM keeps acc at 64 VGPRs instead of expanding to 128.
template <int Chunks>
__device__ __forceinline__ void mma_vp_half128_amd(
    float acc[16][4],
    const uint4 (*smem_vt)[8],
    const qwen4::amd_wmma::F16x16 p_a[Chunks],
    int k_chunk_base,
    int d_chunk_off,
    int lane,
    uint32_t mask = 0xffffu
) {
    if (!mask) return;
    int d_sub = lane & 15;
    // Prevent LICM from hoisting 64 swizzled LDS addresses out of the outer KV loop.
    asm volatile("" : "+v"(d_sub));
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dj = d_chunk_off + j;
        const int d = j * 16 + d_sub;
        const int swiz = swiz_vt_col(d);
        qwen4::amd_wmma::F32x8 c = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (((mask >> (n * 4)) & 0xFu) == 0u) continue;
            const int kc = k_chunk_base + n;
            const qwen4::amd_wmma::F16x16 v_b = qwen4::amd_wmma::load_f16(
                &smem_vt[d][(2 * kc) ^ swiz],
                &smem_vt[d][(2 * kc + 1) ^ swiz]);
            c = qwen4::amd_wmma::mma_fused(p_a[n], v_b, c);
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float ci = c[i];
            asm volatile("" : "+v"(ci));
            acc[dj][i] = __fadd_rn(acc[dj][i], ci);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
}

// Loads BK rows (32 or 64) x 128 fp16 of V into transposed XOR-swizzled smem_vt[128][8] (uint4).
// Uses the exact same row_slots[BK/8] layout as load_kv_half128.
// Exchanges adjacent key rows across half-wave lanes (lane ^ 16 via v_permlanex16_b32) to pack
// FP16 pairs into 32-bit words and emit 4x ds_store_b32 instead of 8x ds_store_b16.
template <int BK>
__device__ __forceinline__ void load_v_half128_trans_amd(
    uint4 (*smem_vt)[8],
    const __half* cache_head_base,
    const int32_t* row_slots,
    int d_fp16_off,
    int tid
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 8;
    int c = amd_kv_col(tid);
    int r_sub = amd_kv_rsub(tid);
    // Prevent LICM from hoisting swizzled LDS store addresses across the outer KV loop.
    asm volatile("" : "+v"(c), "+v"(r_sub));
    const int r_pair = r_sub >> 1;
    const int hi = r_sub & 1;
    const int d0 = c * 8 + hi * 4;
    const int sw0 = swiz_vt_col(d0 + 0);
    const int sw1 = swiz_vt_col(d0 + 1);
    const int sw2 = swiz_vt_col(d0 + 2);
    const int sw3 = swiz_vt_col(d0 + 3);
    const uint32_t sel_lo = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel_hi = hi ? 0x03020706u : 0x07060302u;
    uint4 vb[Steps];
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const int32_t slot = row_slots[s];
        vb[s] = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(
                cache_head_base + static_cast<size_t>(slot) * 256 + d_fp16_off);
            vb[s] = src[c];
        }
    }
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const uint4 v = vb[s];
        const uint32_t send0 = hi ? v.x : v.z;
        const uint32_t send1 = hi ? v.y : v.w;
        const uint32_t peer0 = __builtin_amdgcn_permlanex16(send0, send0, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t peer1 = __builtin_amdgcn_permlanex16(send1, send1, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t my0 = hi ? v.z : v.x;
        const uint32_t my1 = hi ? v.w : v.y;
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 0][s ^ sw0])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_lo);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 1][s ^ sw1])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_hi);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 2][s ^ sw2])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_lo);
        reinterpret_cast<uint32_t*>(&smem_vt[d0 + 3][s ^ sw3])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_hi);
    }
}
#endif

// Loads Q[8, 256] for one token's 8 GQA heads into the m16n8k16 B operand registers q[16][2].
// Lane (g = lane >> 2, t = lane & 3) owns head h = g and elements {16*j + 2*t + {0,1}, +8}.
// When Int4KV=true, applies normalized H32 rotation in FP32 on each 32-element group once.
template <bool Int4KV = false>
__device__ __forceinline__ void load_q_gqa8_b(uint32_t q[16][2], const __half* q_token_group, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t* q_row = reinterpret_cast<const uint32_t*>(q_token_group + g * 256);
    if constexpr (!Int4KV) {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            q[j][0] = q_row[j * 8 + t];
            q[j][1] = q_row[j * 8 + t + 4];
        }
    } else {
        auto unpack_h2 = [](uint32_t bits) -> float2 {
            __half lo = __ushort_as_half(static_cast<uint16_t>(bits & 0xFFFFu));
            __half hi = __ushort_as_half(static_cast<uint16_t>(bits >> 16));
            return make_float2(__half2float(lo), __half2float(hi));
        };
        auto pack_h2 = [](float a, float b) -> uint32_t {
            a = qwen4_kv::clamp_fp16(a);
            b = qwen4_kv::clamp_fp16(b);
            return pair_bits_f16(__float2half_rn(a), __float2half_rn(b));
        };
        #pragma unroll
        for (int grp32 = 0; grp32 < 8; ++grp32) {
            const int j0 = grp32 * 2;
            const int j1 = j0 + 1;
            float2 f0 = unpack_h2(q_row[j0 * 8 + t]);
            float2 f1 = unpack_h2(q_row[j0 * 8 + t + 4]);
            float2 f2 = unpack_h2(q_row[j1 * 8 + t]);
            float2 f3 = unpack_h2(q_row[j1 * 8 + t + 4]);
            float v[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
            qwen4_kv::hadamard32_8x4(v, lane, qwen4_kv::INV_SQRT32);
            q[j0][0] = pack_h2(v[0], v[1]);
            q[j0][1] = pack_h2(v[2], v[3]);
            q[j1][0] = pack_h2(v[4], v[5]);
            q[j1][1] = pack_h2(v[6], v[7]);
        }
    }
}

// Computes S^T[k_base..k_base+15, 0..7] += K[k_base..k_base+15, d_off*16 .. d_off*16+127] @ Q^T.
__device__ __forceinline__ void mma_kq_half128(
    float scores[4],
    const uint4 (*smem_k)[16],
    int k_base,
    const uint32_t q[16][2],
    int d_chunk_off,
    int lane
) {
    const int lg = lane >> 3;
    const int li = lane & 7;
    const int kr = k_base + ((lg & 1) << 3) + li;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t a[4];
        int kc = (2 * j + (lg >> 1)) ^ li;
        ldmatrix_x4(a[0], a[1], a[2], a[3], &smem_k[kr][kc]);
        mma_m16n8k16_f16(scores, a, q[d_chunk_off + j][0], q[d_chunk_off + j][1]);
    }
}

// Computes O^T[d_off*16 .. d_off*16+127, 0..7] += V^T[d_off*16 .. d_off*16+127, k_base..k_base+15] @ P^T.
__device__ __forceinline__ void mma_vp_half128(
    float acc[16][4],
    const uint4 (*smem_v)[16],
    int k_base,
    const uint32_t p_b[2],
    int d_chunk_off,
    int lane
) {
    const int lg = lane >> 3;
    const int li = lane & 7;
    const int vr = k_base + ((lg & 2) << 2) + li;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t a[4];
        int vc = (2 * j + (lg & 1)) ^ li;
        ldmatrix_x4_trans(a[0], a[1], a[2], a[3], &smem_v[vr][vc]);
        mma_m16n8k16_f16(acc[d_chunk_off + j], a, p_b[0], p_b[1]);
    }
}

// Prefetch the next shared tile while MMA consumes the current one. Fully
// visible tiles interleave all four chunks. Partial tiles skip invisible chunks.
template <bool Transpose>
__device__ __forceinline__ void mma_sparse_bk64(
    float (*acc)[4], const uint4 (*smem)[16], const uint32_t (*b)[2],
    int offset, int lane, uint32_t mask
) {
    const int group = lane >> 3;
    const int index = lane & 7;
    const int row = ((Transpose ? (group >> 1) : (group & 1)) << 3) + index;
    const int col = Transpose ? (group & 1) : (group >> 1);
    auto load = [&](uint32_t* a, int n, int j) {
        const auto* src = &smem[row + n * 16][(2 * j + col) ^ index];
        if constexpr (Transpose) ldmatrix_x4_trans(a[0], a[1], a[2], a[3], src);
        else ldmatrix_x4(a[0], a[1], a[2], a[3], src);
    };
    auto multiply = [&](const uint32_t* a, int n, int j) {
        const int dst = Transpose ? offset + j : n;
        const int src = Transpose ? n : offset + j;
        mma_m16n8k16_f16(acc[dst], a, b[src][0], b[src][1]);
    };
    if (mask == 0xffffu) {
        uint32_t a[2][4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            load(a[0], 0, j);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                if (n < 3) load(a[(n + 1) & 1], n + 1, j);
                multiply(a[n & 1], n, j);
            }
        }
    } else if (mask) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (((mask >> (n * 4)) & 0xfu) == 0) continue;
            if constexpr (Transpose) mma_vp_half128(acc, smem, n * 16, b[n], offset, lane);
            else mma_kq_half128(acc[n], smem, n * 16, b, offset, lane);
        }
    }
}

// Gather 16 pools per iteration. Each thread reads the same token offset
// across eight FP16 rows or two compressed rows, with a checked tail.
// When Tiered == true, resolves contiguous sub-slots [slot, num_kv_heads, slot_tokens]
// with compile-time SubPerBlock fast paths (SubPerBlock == 4 for block_size=16, slot_tokens=4).
template <int Rows, bool Tiered = false, int SubPerBlock = 0>
__device__ __forceinline__ void sparse_union_slots(
    int32_t (&slots)[Rows], const uint32_t* pools, const int32_t* blocks,
    int iter, int total, int window, int row, int block_size, int stride,
    const int32_t* virt_to_gpu = nullptr, uint32_t* out_gpu_mask = nullptr,
    int slot_tokens = 0
) {
    static_assert(Rows == 2 || Rows == 8);
    uint32_t gmask = 0u;
    const int start = iter * 16 + (row >> 2);
    const bool full = (iter + 1) * 16 <= total;
    if constexpr (!Tiered) {
        if (full && block_size == 16) {
            #pragma unroll
            for (int s = 0; s < Rows; ++s) {
                const int pool = window + static_cast<int>(pools[start + s * (16 / Rows)] >> 4);
                const int blk = blocks[pool >> 2];
                slots[s] = blk * stride + ((pool & 3) << 2) + (row & 3);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < Rows; ++s) {
                const int idx = start + s * (16 / Rows);
                slots[s] = -1;
                if (idx >= total) continue;
                const int pos = (window + static_cast<int>(pools[idx] >> 4)) * 4 + (row & 3);
                const int page = block_size == 16 ? pos >> 4 : pos / block_size;
                const int off = block_size == 16 ? pos & 15 : pos % block_size;
                const int blk = blocks[page];
                slots[s] = blk * stride + off;
            }
        }
    } else {
        if constexpr (SubPerBlock == 4) {
            if (full && block_size == 16) {
                #pragma unroll
                for (int s = 0; s < Rows; ++s) {
                    const int pool = window + static_cast<int>(pools[start + s * (16 / Rows)] >> 4);
                    const int blk = blocks[pool >> 2];
                    int32_t resolved = (blk << 2) | (pool & 3);
                    const int32_t g = virt_to_gpu[resolved];
                    if (g >= 0) { resolved = g; gmask |= (1u << s); }
                    slots[s] = resolved * stride + (row & 3);
                }
                *out_gpu_mask = gmask;
                return;
            }
        }
        #pragma unroll
        for (int s = 0; s < Rows; ++s) {
            const int idx = start + s * (16 / Rows);
            slots[s] = -1;
            if (idx >= total) continue;
            const int pos = (window + static_cast<int>(pools[idx] >> 4)) * 4 + (row & 3);
            int virt_sub, in_sub, eff_st;
            qwen4_kv::resolve_tiered_subslot<SubPerBlock>(
                blocks, pos, block_size, slot_tokens, virt_sub, in_sub, eff_st);
            int32_t resolved = virt_sub;
            const int32_t g = virt_to_gpu[virt_sub];
            if (g >= 0) { resolved = g; gmask |= (1u << s); }
            slots[s] = resolved * stride + in_sub;
        }
        *out_gpu_mask = gmask;
    }
}

// Online softmax state:
// - On AMD (wave32 native WMMA): lane l tracks head h = l & 7 in maxima/sums, while
//   acc[j][i] stores O[h = 2*i + (l >> 4), d = j*16 + (l & 15)] (64 VGPRs total, zero waste).
// - On NVIDIA CUDA (m16n8k16): lane (g = lane >> 2, t = lane & 3) tracks heads h0 = 2*t, h1 = 2*t + 1.
#if defined(__HIP_PLATFORM_AMD__)
struct OnlineSoftmaxD256Trans {
    float maxima = -INFINITY;
    float sums = 0.0f;
    float acc[16][4] = {};

    template <int Chunks, class Visible>
    __device__ __forceinline__ void update(
        qwen4::amd_wmma::F32x8 scores[Chunks],
        qwen4::amd_wmma::F16x16 p_a[Chunks],
        int lane,
        Visible visible,
        uint32_t pools = ~0u
    ) {
        // 1 / sqrt(256) * log2(e) = 0.0625 * 1.4426950408889634
        constexpr float scale_log2e = 0.09016844005556021f;
        const int odd = lane >> 4;

        float m = maxima;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (((pools >> (n * 4)) & 0xFu) == 0u) continue;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int k = n * 16 + (i << 1) + odd;
                const float s = visible(k) ? (scores[n][i] * scale_log2e) : -INFINITY;
                scores[n][i] = s;
                m = fmaxf(m, s);
            }
        }
        const uint32_t m_peer_u = __builtin_amdgcn_permlanex16(
            __float_as_uint(m), __float_as_uint(m), 0x76543210u, 0xfedcba98u, false, false);
        m = fmaxf(m, __uint_as_float(m_peer_u));

        const float center = (m == -INFINITY) ? 0.0f : m;
        // Branchless rescale avoids a 64-VGPR SSA PHI copy of acc across the branch.
        const float factor = (m == maxima) ? 1.0f
                           : ((maxima == -INFINITY) ? 0.0f : exp2f(maxima - center));
        maxima = m;
        sums *= factor;
        const float f0 = __shfl_sync(0xffffffff, factor, 0 + odd);
        const float f1 = __shfl_sync(0xffffffff, factor, 2 + odd);
        const float f2 = __shfl_sync(0xffffffff, factor, 4 + odd);
        const float f3 = __shfl_sync(0xffffffff, factor, 6 + odd);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= f0;
            acc[j][1] *= f1;
            acc[j][2] *= f2;
            acc[j][3] *= f3;
        }

        const uint32_t sel_lo = odd ? 0x01000504u : 0x05040100u;
        const uint32_t sel_hi = odd ? 0x03020706u : 0x07060302u;
        float sum_local = 0.0f;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (((pools >> (n * 4)) & 0xFu) == 0u) continue;
            uint32_t my_w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float p0 = amd_exp2f_fast(scores[n][2 * k]     - center);
                const float p1 = amd_exp2f_fast(scores[n][2 * k + 1] - center);
                sum_local += p0 + p1;
                const __half2 h2 = __floats2half2_rn(p0, p1);
                my_w[k] = pair_bits_f16(h2.x, h2.y);
            }
            uint32_t frag_w[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t peer = __builtin_amdgcn_permlanex16(
                    my_w[k], my_w[k], 0x76543210u, 0xfedcba98u, false, false);
                frag_w[2 * k]     = __builtin_amdgcn_perm(peer, my_w[k], sel_lo);
                frag_w[2 * k + 1] = __builtin_amdgcn_perm(peer, my_w[k], sel_hi);
            }
            __builtin_memcpy(&p_a[n], frag_w, sizeof(p_a[n]));
            __builtin_amdgcn_sched_barrier(0);
        }
        const uint32_t s_peer_u = __builtin_amdgcn_permlanex16(
            __float_as_uint(sum_local), __float_as_uint(sum_local), 0x76543210u, 0xfedcba98u, false, false);
        sum_local += __uint_as_float(s_peer_u);
        sums += sum_local;
    }

    template <int Chunks>
    __device__ __forceinline__ void update_masked(
        qwen4::amd_wmma::F32x8 scores[Chunks],
        qwen4::amd_wmma::F16x16 p_a[Chunks],
        int lane,
        uint32_t pools
    ) {
        if (!pools) return;
        constexpr uint32_t FULL = ~0u >> (32 - Chunks * 4);
        constexpr float scale_log2e = 0.09016844005556021f;
        const int odd = lane >> 4;
        const bool all_vis = (pools == FULL);

        float m = maxima;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (!all_vis && ((pools >> (n * 4)) & 0xFu) == 0u) continue;
            if (all_vis) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float s = scores[n][i] * scale_log2e;
                    scores[n][i] = s;
                    m = fmaxf(m, s);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int k = n * 16 + (i << 1) + odd;
                    const float s = ((pools >> (k >> 2)) & 1u) ? (scores[n][i] * scale_log2e) : -INFINITY;
                    scores[n][i] = s;
                    m = fmaxf(m, s);
                }
            }
        }
        const uint32_t m_peer_u = __builtin_amdgcn_permlanex16(
            __float_as_uint(m), __float_as_uint(m), 0x76543210u, 0xfedcba98u, false, false);
        m = fmaxf(m, __uint_as_float(m_peer_u));

        const float center = (m == -INFINITY) ? 0.0f : m;
        // Single shared branchless rescale avoids 64-VGPR SSA PHI copies of acc.
        const float factor = (m == maxima) ? 1.0f
                           : ((maxima == -INFINITY) ? 0.0f : exp2f(maxima - center));
        maxima = m;
        sums *= factor;
        const float f0 = __shfl_sync(0xffffffff, factor, 0 + odd);
        const float f1 = __shfl_sync(0xffffffff, factor, 2 + odd);
        const float f2 = __shfl_sync(0xffffffff, factor, 4 + odd);
        const float f3 = __shfl_sync(0xffffffff, factor, 6 + odd);
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            acc[j][0] *= f0;
            acc[j][1] *= f1;
            acc[j][2] *= f2;
            acc[j][3] *= f3;
        }

        const uint32_t sel_lo = odd ? 0x01000504u : 0x05040100u;
        const uint32_t sel_hi = odd ? 0x03020706u : 0x07060302u;
        float sum_local = 0.0f;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (!all_vis && ((pools >> (n * 4)) & 0xFu) == 0u) continue;
            uint32_t my_w[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float p0 = amd_exp2f_fast(scores[n][2 * k]     - center);
                const float p1 = amd_exp2f_fast(scores[n][2 * k + 1] - center);
                sum_local += p0 + p1;
                const __half2 h2 = __floats2half2_rn(p0, p1);
                my_w[k] = pair_bits_f16(h2.x, h2.y);
            }
            uint32_t frag_w[8];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t peer = __builtin_amdgcn_permlanex16(
                    my_w[k], my_w[k], 0x76543210u, 0xfedcba98u, false, false);
                frag_w[2 * k]     = __builtin_amdgcn_perm(peer, my_w[k], sel_lo);
                frag_w[2 * k + 1] = __builtin_amdgcn_perm(peer, my_w[k], sel_hi);
            }
            __builtin_memcpy(&p_a[n], frag_w, sizeof(p_a[n]));
            __builtin_amdgcn_sched_barrier(0);
        }
        const uint32_t s_peer_u = __builtin_amdgcn_permlanex16(
            __float_as_uint(sum_local), __float_as_uint(sum_local), 0x76543210u, 0xfedcba98u, false, false);
        sum_local += __uint_as_float(s_peer_u);
        sums += sum_local;
    }

    template <bool Int4KV = false>
    __device__ __forceinline__ void store_gqa8(
        __half (*smem_out_warp)[256],
        __half* out_tok_group,
        int lane
    ) const {
        const int odd = lane >> 4;
        const int col = lane & 15;
        const float my_inv = (sums > 0.0f) ? (1.0f / sums) : 0.0f;
        const float inv[4] = {
            __shfl_sync(0xffffffff, my_inv, 0 + odd),
            __shfl_sync(0xffffffff, my_inv, 2 + odd),
            __shfl_sync(0xffffffff, my_inv, 4 + odd),
            __shfl_sync(0xffffffff, my_inv, 6 + odd),
        };
        auto to_h = [](float v) -> __half {
            if constexpr (Int4KV) {
                v = qwen4_kv::clamp_fp16(v);
            }
            return __float2half(v);
        };
        if constexpr (!Int4KV) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int d = j * 16 + col;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    smem_out_warp[2 * i + odd][d] = to_h(acc[j][i] * inv[i]);
                }
            }
        } else {
            const float s1 = (lane & 1) ? -1.0f : 1.0f;
            const float s2 = (lane & 2) ? -1.0f : 1.0f;
            const float s4 = (lane & 4) ? -1.0f : 1.0f;
            const float s8 = (lane & 8) ? -1.0f : 1.0f;
            #pragma unroll
            for (int grp32 = 0; grp32 < 8; ++grp32) {
                const int j0 = grp32 * 2;
                const int j1 = j0 + 1;
                const int base = grp32 * 32 + col;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float a = acc[j0][i] + acc[j1][i];
                    float b = acc[j0][i] - acc[j1][i];
                    a = fmaf(a, s1, __shfl_xor_sync(0xffffffff, a, 1));
                    b = fmaf(b, s1, __shfl_xor_sync(0xffffffff, b, 1));
                    a = fmaf(a, s2, __shfl_xor_sync(0xffffffff, a, 2));
                    b = fmaf(b, s2, __shfl_xor_sync(0xffffffff, b, 2));
                    a = fmaf(a, s4, __shfl_xor_sync(0xffffffff, a, 4));
                    b = fmaf(b, s4, __shfl_xor_sync(0xffffffff, b, 4));
                    a = fmaf(a, s8, __shfl_xor_sync(0xffffffff, a, 8));
                    b = fmaf(b, s8, __shfl_xor_sync(0xffffffff, b, 8));
                    const float sc = inv[i] * qwen4_kv::INV_SQRT32;
                    const int h = 2 * i + odd;
                    smem_out_warp[h][base]      = to_h(a * sc);
                    smem_out_warp[h][base + 16] = to_h(b * sc);
                }
            }
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            reinterpret_cast<Half8*>(out_tok_group + h * 256)[lane] =
                reinterpret_cast<const Half8*>(smem_out_warp[h])[lane];
        }
    }
};
#else
struct OnlineSoftmaxD256Trans {
    float maxima[2] = {-INFINITY, -INFINITY};
    float sums[2] = {0.0f, 0.0f};
    float acc[16][4] = {};

    template <int Chunks, class Visible>
    __device__ __forceinline__ void update(float scores[Chunks][4], uint32_t p_b[Chunks][2], int lane, Visible visible,
                                           uint32_t pools = ~0u) {
        // 1 / sqrt(256) * log2(e) = 0.0625 * 1.4426950408889634
        constexpr float scale_log2e = 0.09016844005556021f;
        const int g = lane >> 2;

        float center[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m = maxima[r];
            #pragma unroll
            for (int n = 0; n < Chunks; ++n) {
                if (((pools >> (n * 4)) & 0xFu) == 0) continue;
                int k0 = n * 16 + g;
                int k1 = k0 + 8;
                float& s0 = scores[n][r];
                float& s1 = scores[n][2 + r];
                s0 = visible(k0) ? (s0 * scale_log2e) : -INFINITY;
                s1 = visible(k1) ? (s1 * scale_log2e) : -INFINITY;
                m = fmaxf(m, fmaxf(s0, s1));
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 4));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 8));
            m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 16));

            center[r] = (m == -INFINITY) ? 0.0f : m;
            if (__any_sync(0xffffffff, m != maxima[r])) {
                float factor = (maxima[r] == -INFINITY) ? 0.0f : exp2f(maxima[r] - center[r]);
                maxima[r] = m;
                sums[r] *= factor;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    acc[j][r] *= factor;
                    acc[j][2 + r] *= factor;
                }
            }
        }

        float sum0 = 0.0f;
        float sum1 = 0.0f;
        #pragma unroll
        for (int n = 0; n < Chunks; ++n) {
            if (((pools >> (n * 4)) & 0xFu) == 0) continue;
            float p00 = exp2f(scores[n][0] - center[0]);
            float p01 = exp2f(scores[n][1] - center[1]);
            float p10 = exp2f(scores[n][2] - center[0]);
            float p11 = exp2f(scores[n][3] - center[1]);
            sum0 += p00 + p10;
            sum1 += p01 + p11;
            __half2 top = __floats2half2_rn(p00, p01);
            __half2 bot = __floats2half2_rn(p10, p11);
            p_b[n][0] = movmatrix_trans(pair_bits_f16(top.x, top.y));
            p_b[n][1] = movmatrix_trans(pair_bits_f16(bot.x, bot.y));
        }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 4);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 8);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 16);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 4);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 8);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 16);
        sums[0] += sum0;
        sums[1] += sum1;
    }

    // Each bit covers four keys. A full tile can skip all visibility checks.
    template <int Chunks>
    __device__ __forceinline__ void update_masked(
        float scores[Chunks][4], uint32_t p_b[Chunks][2], int lane, uint32_t pools
    ) {
        if (pools == (~0u >> (32 - Chunks * 4))) {
            update<Chunks>(scores, p_b, lane, [](int) { return true; });
        } else if (pools) {
            update<Chunks>(scores, p_b, lane, [=](int k) { return (pools >> (k / 4)) & 1u; }, pools);
        }
    }

    // Transposes O^T[256, 8] through a warp-private 4 KiB FP16 buffer and writes coalesced 16B stores.
    // When Int4KV=true, applies inverse H32 in FP32 on each 32-element group before FP16 clamping.
    template <bool Int4KV = false>
    __device__ __forceinline__ void store_gqa8(
        __half (*smem_out_warp)[256],
        __half* out_tok_group,
        int lane
    ) const {
        const int g = lane >> 2;
        const int t = lane & 3;
        const int h0 = 2 * t;
        const int h1 = h0 + 1;
        const float inv0 = (sums[0] > 0.0f) ? (1.0f / sums[0]) : 0.0f;
        const float inv1 = (sums[1] > 0.0f) ? (1.0f / sums[1]) : 0.0f;
        auto to_h = [](float v) -> __half {
            if constexpr (Int4KV) {
                v = qwen4_kv::clamp_fp16(v);
            }
            return __float2half(v);
        };
        if constexpr (!Int4KV) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int d0 = j * 16 + g;
                int d1 = d0 + 8;
                smem_out_warp[h0][d0] = to_h(acc[j][0] * inv0);
                smem_out_warp[h1][d0] = to_h(acc[j][1] * inv1);
                smem_out_warp[h0][d1] = to_h(acc[j][2] * inv0);
                smem_out_warp[h1][d1] = to_h(acc[j][3] * inv1);
            }
        } else {
            const float s0 = inv0 * qwen4_kv::INV_SQRT32;
            const float s1 = inv1 * qwen4_kv::INV_SQRT32;
            #pragma unroll
            for (int grp32 = 0; grp32 < 8; ++grp32) {
                const int j0 = grp32 * 2;
                const int j1 = j0 + 1;
                const int base = grp32 * 32 + g;
                float v0[4] = {acc[j0][0], acc[j0][2], acc[j1][0], acc[j1][2]};
                float v1[4] = {acc[j0][1], acc[j0][3], acc[j1][1], acc[j1][3]};
                qwen4_kv::hadamard32_4x8(v0, lane, s0);
                qwen4_kv::hadamard32_4x8(v1, lane, s1);
                smem_out_warp[h0][base]      = to_h(v0[0]);
                smem_out_warp[h0][base + 8]  = to_h(v0[1]);
                smem_out_warp[h0][base + 16] = to_h(v0[2]);
                smem_out_warp[h0][base + 24] = to_h(v0[3]);
                smem_out_warp[h1][base]      = to_h(v1[0]);
                smem_out_warp[h1][base + 8]  = to_h(v1[1]);
                smem_out_warp[h1][base + 16] = to_h(v1[2]);
                smem_out_warp[h1][base + 24] = to_h(v1[3]);
            }
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            reinterpret_cast<Half8*>(out_tok_group + h * 256)[lane] =
                reinterpret_cast<const Half8*>(smem_out_warp[h])[lane];
        }
    }
};
#endif

// Maps a global tile index to (seq, base_tok, seq_end) with per-sequence padding to BM_TOK.
template <int BM_TOK>
__device__ __forceinline__ bool query_tile_tokens(
    const uint32_t* query_starts, int num_seqs, uint32_t tile_idx,
    int& seq, int& base, int& end
) {
    auto first_tile = [&](int s) -> uint32_t {
        return static_cast<uint32_t>((static_cast<size_t>(query_starts[s]) + static_cast<size_t>(s) * (BM_TOK - 1)) / BM_TOK);
    };
    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (first_tile(mid) <= tile_idx) lo = mid;
        else hi = mid - 1;
    }
    seq = lo;
    size_t offset = static_cast<size_t>(query_starts[seq]) + static_cast<size_t>(tile_idx - first_tile(seq)) * BM_TOK;
    end = static_cast<int>(query_starts[seq + 1]);
    if (offset >= static_cast<size_t>(end)) return false;
    base = static_cast<int>(offset);
    return true;
}

// Loads BK rows (32 or 64) x 128 fp16 into XOR-swizzled smem[BK][16] (uint4) with 128 threads.
template <int BK>
__device__ __forceinline__ void load_kv_half128(
    uint4 (*smem)[16],
    const __half* cache_head_base,
    const int32_t* row_slots,
    int d_fp16_off,
    int tid
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 8; // 128 threads = 8 rows per step x 16 uint4 cols
#if defined(__HIP_PLATFORM_AMD__)
    int c = amd_kv_col(tid);
    int r_sub = amd_kv_rsub(tid);
    asm volatile("" : "+v"(c), "+v"(r_sub));
    uint4 vb[Steps];
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const int32_t slot = row_slots[s];
        vb[s] = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(
                cache_head_base + static_cast<size_t>(slot) * 256 + d_fp16_off);
            vb[s] = src[c];
        }
    }
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const int smem_r = s * 8 + r_sub;
        const int swiz_c = c ^ (smem_r & 7);
        smem[smem_r][swiz_c] = vb[s];
    }
#else
    const int c = tid & 15;
    const int r_sub = tid >> 4;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        int smem_r = s * 8 + r_sub;
        int swiz_c = c ^ (smem_r & 7);
        int32_t slot = row_slots[s];
        if (slot >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(
                cache_head_base + static_cast<size_t>(slot) * 256 + d_fp16_off);
            cp_async_cg_16(&smem[smem_r][swiz_c], src + c);
        } else {
            cp_async_cg_16_zfill(&smem[smem_r][swiz_c], cache_head_base, 0);
        }
    }
#endif
}

// Register staging for half-D (128 dims = 4 groups of 32) INT4 KV tiles across 128 threads.
// Each thread (r0 = tid >> 2, g = tid & 3) owns one 32-element group for BK/32 rows.
template <int Steps>
struct Int4HalfPrefetch {
    uint4 w[Steps];
    uint16_t sc[Steps];
};

// Issues non-blocking L1/L2-cached global loads for half-D INT4 tiles into registers.
// When Tiered == true, selects GPU hot base vs mapped host base per row using `on_gpu_mask`.
template <int BK, bool Tiered = false>
__device__ __forceinline__ Int4HalfPrefetch<BK / 32> prefetch_int4_half128(
    const qwen4_kv::QuantTileD256* cache_head_base,
    const int32_t* row_slots,
    int half_idx,
    int tid,
    const qwen4_kv::QuantTileD256* host_head_base = nullptr,
    uint32_t on_gpu_mask = ~0u
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 32;
    Int4HalfPrefetch<Steps> out;
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    const int g = tid & 3;
    const int u4_off = half_idx * 4 + g;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        int32_t slot = row_slots[s];
        if (slot >= 0) {
            const qwen4_kv::QuantTileD256* base = cache_head_base;
            if constexpr (Tiered) {
                if (((on_gpu_mask >> s) & 1u) == 0u) base = host_head_base;
            }
            const qwen4_kv::QuantTileD256* tile = base + static_cast<size_t>(slot);
            const uint4* wp = reinterpret_cast<const uint4*>(tile->packed) + u4_off;
            const uint16_t* sp = reinterpret_cast<const uint16_t*>(tile->scales) + u4_off;
            out.w[s] = perfuse_ld_global_ca_u4(wp);
            out.sc[s] = perfuse_ld_global_ca_u16(sp);
        } else {
            out.w[s] = make_uint4(0u, 0u, 0u, 0u);
            out.sc[s] = 0u;
        }
    }
#else
    (void)cache_head_base; (void)row_slots; (void)half_idx; (void)tid;
    (void)host_head_base; (void)on_gpu_mask;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        out.w[s] = make_uint4(0u, 0u, 0u, 0u);
        out.sc[s] = 0u;
    }
#endif
    return out;
}

// Dequantizes 8 unsigned 4-bit nibbles in FP16x2 without pre-scaling `scale`:
//   (64.0 + 2*q/16) - 64.9375 = (2*q - 15) / 16 = (q - 7.5) / 8 (exact FP16 for q in [0..15]),
// then multiplies directly by the raw FP16 scale to preserve subnormal precision and odd symmetry.
__device__ __forceinline__ uint4 dequant_u4x8_to_fp16x8(uint32_t w, uint32_t scale2) {
#if defined(__HIP_PLATFORM_AMD__)
    constexpr uint32_t MAGIC = 0x54005400u;     // __half2(64.0, 64.0); 1 ULP = 1/16
    constexpr uint32_t MAGIC_SUB = 0x540F540Fu; // __half2(64.9375, 64.9375) = 64 + 15/16
    auto u32_to_h2 = [](uint32_t x) -> __half2 {
        __half2 h;
        __builtin_memcpy(&h, &x, sizeof(h));
        return h;
    };
    auto h2_to_u32 = [](__half2 h) -> uint32_t {
        uint32_t x;
        __builtin_memcpy(&x, &h, sizeof(x));
        return x;
    };
    const __half2 sub_h2 = u32_to_h2(MAGIC_SUB);
    const __half2 sc_h2 = u32_to_h2(scale2);
    auto cvt = [&](uint32_t u) -> uint32_t {
        return h2_to_u32(__hmul2(__hsub2(u32_to_h2(u), sub_h2), sc_h2));
    };
    const uint32_t r04 = cvt(((w << 1) & 0x001E001Eu) | MAGIC);
    const uint32_t r15 = cvt(((w >> 3) & 0x001E001Eu) | MAGIC);
    const uint32_t r26 = cvt(((w >> 7) & 0x001E001Eu) | MAGIC);
    const uint32_t r37 = cvt(((w >> 11) & 0x001E001Eu) | MAGIC);
    return make_uint4(
        (r04 & 0xFFFFu) | (r15 << 16),
        (r26 & 0xFFFFu) | (r37 << 16),
        (r04 >> 16) | (r15 & 0xFFFF0000u),
        (r26 >> 16) | (r37 & 0xFFFF0000u)
    );
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t MAGIC = 0x54005400u;     // __half2(64.0, 64.0); 1 ULP = 1/16
    constexpr uint32_t MAGIC_SUB = 0x540F540Fu; // __half2(64.9375, 64.9375) = 64 + 15/16
    auto cvt = [&](uint32_t u) -> uint32_t {
        uint32_t norm, r;
        asm("sub.f16x2 %0, %1, %2;" : "=r"(norm) : "r"(u), "r"(MAGIC_SUB));
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(norm), "r"(scale2));
        return r;
    };
    const uint32_t r04 = cvt(((w << 1) & 0x001E001Eu) | MAGIC);
    const uint32_t r15 = cvt(((w >> 3) & 0x001E001Eu) | MAGIC);
    const uint32_t r26 = cvt(((w >> 7) & 0x001E001Eu) | MAGIC);
    const uint32_t r37 = cvt(((w >> 11) & 0x001E001Eu) | MAGIC);
    return make_uint4(
        __byte_perm(r04, r15, 0x5410u),
        __byte_perm(r26, r37, 0x5410u),
        __byte_perm(r04, r15, 0x7632u),
        __byte_perm(r26, r37, 0x7632u)
    );
#else
    (void)w; (void)scale2;
    return make_uint4(0u, 0u, 0u, 0u);
#endif
}

// Dequantizes prefetched half-D INT4 tiles into XOR-swizzled FP16 smem[BK][16] with zero bank conflicts.
template <int BK>
__device__ __forceinline__ void dequant_store_int4_half128(
    uint4 (*smem)[16],
    const Int4HalfPrefetch<BK / 32>& pref,
    int tid
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 32;
#if defined(__HIP_PLATFORM_AMD__)
    int g = tid & 3;
    int r0 = amd_q4_r0(tid);
    asm volatile("" : "+v"(g), "+v"(r0));
#else
    const int g = tid & 3;
    const int r0 = tid >> 2;
#endif
    // Swapping column order for g in {2, 3} maps each 8-thread STS.128 quarter-warp to all 32 banks.
    const bool flip = (g & 2) != 0;
    const int c_base = g * 4;
    const int c0 = c_base + (flip ? 2 : 0);
    const int c1 = c_base + (flip ? 3 : 1);
    const int c2 = c_base + (flip ? 0 : 2);
    const int c3 = c_base + (flip ? 1 : 3);
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const int smem_r = s * 32 + r0;
        const int swiz = smem_r & 7;
        const uint32_t sc = static_cast<uint32_t>(pref.sc[s]);
        const uint32_t scale2 = (sc << 16) | sc;
        const uint4 w4 = pref.w[s];
        const uint32_t w0 = flip ? w4.z : w4.x;
        const uint32_t w1 = flip ? w4.w : w4.y;
        const uint32_t w2 = flip ? w4.x : w4.z;
        const uint32_t w3 = flip ? w4.y : w4.w;
        smem[smem_r][c0 ^ swiz] = dequant_u4x8_to_fp16x8(w0, scale2);
        smem[smem_r][c1 ^ swiz] = dequant_u4x8_to_fp16x8(w1, scale2);
        smem[smem_r][c2 ^ swiz] = dequant_u4x8_to_fp16x8(w2, scale2);
        smem[smem_r][c3 ^ swiz] = dequant_u4x8_to_fp16x8(w3, scale2);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Dequantizes prefetched half-D INT4 V tiles directly into transposed XOR-swizzled smem_vt[128][8].
// Exchanges adjacent key rows across half-wave lanes (lane ^ 16 via v_permlanex16_b32) to emit
// bank-conflict-free 32-bit ds_store_b32 writes instead of 16-bit ds_store_b16.
template <int BK>
__device__ __forceinline__ void dequant_store_int4_half128_trans_amd(
    uint4 (*smem_vt)[8],
    const Int4HalfPrefetch<BK / 32>& pref,
    int tid
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 32;
    int g = tid & 3;
    int r0 = amd_q4_r0(tid);
    // Prevent LICM from hoisting swizzled LDS store addresses across the outer KV loop.
    asm volatile("" : "+v"(g), "+v"(r0));
    const int r_pair = (r0 & 7) >> 1;
    const int hi = r0 & 1;
    const int d_grp = g * 32 + hi * 4;
    const uint32_t sel_lo = hi ? 0x01000504u : 0x05040100u;
    const uint32_t sel_hi = hi ? 0x03020706u : 0x07060302u;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        const int c_u4 = (s * 32 + r0) >> 3;
        const uint32_t sc = static_cast<uint32_t>(pref.sc[s]);
        const uint32_t scale2 = (sc << 16) | sc;
        const uint32_t words[4] = {pref.w[s].x, pref.w[s].y, pref.w[s].z, pref.w[s].w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 dq = dequant_u4x8_to_fp16x8(words[q], scale2);
            const uint32_t send0 = hi ? dq.x : dq.z;
            const uint32_t send1 = hi ? dq.y : dq.w;
            const uint32_t peer0 = __builtin_amdgcn_permlanex16(send0, send0, 0x76543210u, 0xfedcba98u, false, false);
            const uint32_t peer1 = __builtin_amdgcn_permlanex16(send1, send1, 0x76543210u, 0xfedcba98u, false, false);
            const uint32_t my0 = hi ? dq.z : dq.x;
            const uint32_t my1 = hi ? dq.w : dq.y;
            const int d0 = d_grp + q * 8;
            reinterpret_cast<uint32_t*>(&smem_vt[d0 + 0][c_u4 ^ swiz_vt_col(d0 + 0)])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_lo);
            reinterpret_cast<uint32_t*>(&smem_vt[d0 + 1][c_u4 ^ swiz_vt_col(d0 + 1)])[r_pair] = __builtin_amdgcn_perm(peer0, my0, sel_hi);
            reinterpret_cast<uint32_t*>(&smem_vt[d0 + 2][c_u4 ^ swiz_vt_col(d0 + 2)])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_lo);
            reinterpret_cast<uint32_t*>(&smem_vt[d0 + 3][c_u4 ^ swiz_vt_col(d0 + 3)])[r_pair] = __builtin_amdgcn_perm(peer1, my1, sel_hi);
        }
    }
}
#endif

// Dense causal paged prefill attention for D=256, GQA-8.
// Each CTA handles up to 4 consecutive tokens of one sequence x 8 GQA heads (32 query rows),
// streaming 64-key tiles in a 32 KiB half-D double-buffered pipeline.
// When CheckSparse=true, tokens with sel_counts[t] >= 0 are skipped for the sparse kernel.
// Grid: (num_tiles, num_groups), Block: 128.
template <bool CheckSparse, bool Int4KV = false, bool Tiered = false, int SubPerBlock = 0>
#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(128, 2)
#else
__global__ __launch_bounds__(128, 3)
#endif
void qwen4_prefill_d256_gqa8_dense_kernel(
    const __half* __restrict__ q_buf,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_counts,
    __half* __restrict__ attn_out,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq,
    const void* __restrict__ host_k_cache_raw = nullptr,
    const void* __restrict__ host_v_cache_raw = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_counts; (void)attn_out; (void)num_seqs;
    (void)num_heads; (void)num_kv_heads; (void)block_size; (void)max_blocks_per_seq;
    (void)host_k_cache_raw; (void)host_v_cache_raw; (void)virt_to_gpu; (void)slot_tokens;
    __trap();
    return;
#else
    // Schedule longest causal tiles first to minimize tail-wave imbalance.
    const uint32_t tile_idx = gridDim.x - 1u - blockIdx.x;
    const int grp = blockIdx.y;

    int seq, base, end;
    if (!query_tile_tokens<4>(query_starts, num_seqs, tile_idx, seq, base, end)) return;

    const int tile_tokens = min(4, end - base);
    const int ctx_len = static_cast<int>(context_lens[seq]);
    const int past = ctx_len - (end - base);

    uint32_t dense_mask = 0u;
    int max_dense_tok = -1;
    if constexpr (CheckSparse) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i < tile_tokens && sel_counts[base + i] < 0) {
                dense_mask |= (1u << i);
                max_dense_tok = i;
            }
        }
        if (dense_mask == 0u) return;
    } else {
        dense_mask = (1u << tile_tokens) - 1u;
        max_dense_tok = tile_tokens - 1;
    }

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head_base = grp * 8;
    const int kv_head = head_base / (num_heads / num_kv_heads);

    const bool my_dense = ((dense_mask >> wid) & 1u) != 0u;
    const int my_tok = base + wid;
    const int my_attend_len = my_dense ? (past + wid + 1) : 0;
    const int limit = max(0, past + max_dense_tok + 1);
    const int num_iters = (limit + 63) >> 6;
    const int full_iters = max(0, past + 1) >> 6;

#if defined(__HIP_PLATFORM_AMD__)
    struct Smem {
        union {
            uint4 kv[64][16];      // 16 KiB (single-stage for 4 CTAs/WGP on 128 KiB/WGP)
            uint4 vt[128][8];      // 16 KiB (transposed V alias)
            uint4 kv64[2][64][8];  // 16 KiB (double-buffered 64 x 64 fp16)
            uint4 vt64[2][64][8];  // 16 KiB (double-buffered transposed V alias)
            __half out[4][8][256]; // 16 KiB
        };
        uint4 q[4][8][32];         // 16 KiB: per-warp XOR-swizzled Q[8, 256]
    };
    __shared__ Smem smem;

    if (my_dense && my_attend_len > 0) {
        load_q_smem_gqa8_amd<Int4KV>(smem.q[wid], q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }
#else
    uint32_t q[16][2];
    if (my_dense && my_attend_len > 0) {
        load_q_gqa8_b<Int4KV>(q, q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }

    union Smem {
        uint4 kv[2][64][16];   // 32 KiB
        __half out[4][8][256]; // 16 KiB
    };
    __shared__ Smem smem;
#endif

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int block_stride_slots = num_kv_heads * block_size;

    OnlineSoftmaxD256Trans state;

    if constexpr (Int4KV) {
        const int eff_st = Tiered
            ? ((SubPerBlock == 4)
                   ? ((block_size == 16) ? 4 : (block_size >> 2))
                   : ((SubPerBlock == 1) ? block_size : ((slot_tokens > 0) ? slot_tokens : block_size)))
            : block_size;
        const int slot_stride = num_kv_heads * eff_st;
        const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * eff_st;
        const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * eff_st;
        const auto* hk_head = Tiered
            ? (static_cast<const qwen4_kv::QuantTileD256*>(host_k_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
            : nullptr;
        const auto* hv_head = Tiered
            ? (static_cast<const qwen4_kv::QuantTileD256*>(host_v_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
            : nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        const int r0 = amd_q4_r0(tid);
#else
        const int r0 = tid >> 2;
#endif

        auto compute_slots_q4 = [&](int iter, int32_t slots[2], uint32_t& gpu_mask) {
            const int iter_base = iter * 64;
            uint32_t gm = 0u;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int kv_pos = iter_base + s * 32 + r0;
                if (kv_pos < limit) {
                    if constexpr (!Tiered) {
                        int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                        int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                        slots[s] = phys_blk * block_stride_slots + blk_off;
                    } else {
                        int virt_sub, in_sub, st_unused;
                        qwen4_kv::resolve_tiered_subslot<SubPerBlock>(
                            seq_blocks, kv_pos, block_size, slot_tokens, virt_sub, in_sub, st_unused);
                        int32_t resolved = virt_sub;
                        const int32_t g = virt_to_gpu[virt_sub];
                        if (g >= 0) { resolved = g; gm |= (1u << s); }
                        slots[s] = resolved * slot_stride + in_sub;
                    }
                } else {
                    slots[s] = -1;
                }
            }
            gpu_mask = gm;
        };

        int32_t row_slots[2];
        uint32_t row_gpu_mask = ~0u;
        if (num_iters > 0) {
            compute_slots_q4(0, row_slots, row_gpu_mask);
            auto pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
#if defined(__HIP_PLATFORM_AMD__)
            dequant_store_int4_half128<64>(smem.kv, pref, tid);
#else
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
#endif
            __syncthreads();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int iter_base = iter * 64;
            const bool unmasked = (iter < full_iters);
            const bool warp_active = my_dense && (iter_base < my_attend_len);

            auto pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 1, tid, hk_head, row_gpu_mask);
#if defined(__HIP_PLATFORM_AMD__)
            qwen4::amd_wmma::F32x8 scores[4] = {};
            if (warp_active) {
                mma_kq_half128_amd<4>(scores, smem.kv, smem.q[wid], 0, 0, lane);
            }
            __syncthreads();
            dequant_store_int4_half128<64>(smem.kv, pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
            qwen4::amd_wmma::F16x16 p_b[4];
            if (warp_active) {
                mma_kq_half128_amd<4>(scores, smem.kv, smem.q[wid], 0, 8, lane);
                state.template update<4>(scores, p_b, lane, [&](int k) {
                    return unmasked || (iter_base + k < my_attend_len);
                });
            }
            __syncthreads();
            dequant_store_int4_half128_trans_amd<64>(smem.vt, pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
            if (warp_active) {
                mma_vp_half128_amd<4>(state.acc, smem.vt, p_b, 0, 0, lane);
            }
            __syncthreads();
            dequant_store_int4_half128_trans_amd<64>(smem.vt, pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots, row_gpu_mask);
                pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            }
            if (warp_active) {
                mma_vp_half128_amd<4>(state.acc, smem.vt, p_b, 0, 8, lane);
            }
            if (iter + 1 < num_iters) {
                __syncthreads();
                dequant_store_int4_half128<64>(smem.kv, pref, tid);
                __syncthreads();
            }
#else
            float scores[4][4] = {};
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_kq_half128(scores[n], smem.kv[0], n * 16, q, 0, lane);
                }
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
            uint32_t p_b[4][2];
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_kq_half128(scores[n], smem.kv[1], n * 16, q, 8, lane);
                }
                if (unmasked) {
                    state.template update<4>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<4>(scores, p_b, lane, [&](int k) {
                        return iter_base + k < my_attend_len;
                    });
                }
            }
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_vp_half128(state.acc, smem.kv[0], n * 16, p_b[n], 0, lane);
                }
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots, row_gpu_mask);
                pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            }
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_vp_half128(state.acc, smem.kv[1], n * 16, p_b[n], 8, lane);
                }
            }
            if (iter + 1 < num_iters) {
                dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
                __syncthreads();
            }
#endif
        }
    } else {
        const __half* k_head = static_cast<const __half*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
        const __half* v_head = static_cast<const __half*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
#if defined(__HIP_PLATFORM_AMD__)
        const int r_sub = amd_kv64_rsub(tid);
        auto compute_slots4 = [&](int iter, int32_t slots[4]) {
            const int iter_base = iter * 64;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int kv_pos = iter_base + s * 16 + r_sub;
                if (kv_pos < limit) {
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    slots[s] = -1;
                }
            }
        };

        int32_t row_slots[4];
        bool full_tile = (64 <= limit);
        if (num_iters > 0) {
            compute_slots4(0, row_slots);
            auto pref0 = prefetch_kv_quarter64_amd(k_head, row_slots, 0, tid, full_tile);
            store_k_quarter64_amd(smem.kv64[0], pref0, tid);
            __syncthreads();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int iter_base = iter * 64;
            const bool unmasked = (iter < full_iters);
            const bool warp_active = my_dense && (iter_base < my_attend_len);
            const uint32_t vm = __builtin_amdgcn_readfirstlane(warp_active ? 0xffffu : 0u);

            qwen4::amd_wmma::F32x8 scores[4] = {};
            auto pref = prefetch_kv_quarter64_amd(k_head, row_slots, 64, tid, full_tile);
            mma_kq_quarter64_amd<4>(scores, smem.kv64[0], smem.q[wid], 0, lane, vm);
            store_k_quarter64_amd(smem.kv64[1], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(k_head, row_slots, 128, tid, full_tile);
            mma_kq_quarter64_amd<4>(scores, smem.kv64[1], smem.q[wid], 4, lane, vm);
            store_k_quarter64_amd(smem.kv64[0], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(k_head, row_slots, 192, tid, full_tile);
            mma_kq_quarter64_amd<4>(scores, smem.kv64[0], smem.q[wid], 8, lane, vm);
            store_k_quarter64_amd(smem.kv64[1], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(v_head, row_slots, 0, tid, full_tile);
            qwen4::amd_wmma::F16x16 p_b[4];
            if (warp_active) {
                mma_kq_quarter64_amd<4>(scores, smem.kv64[1], smem.q[wid], 12, lane, 0xffffu);
                state.template update<4>(scores, p_b, lane, [&](int k) {
                    return unmasked || (iter_base + k < my_attend_len);
                });
            }
            store_v_quarter64_trans_amd(smem.vt64[0], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(v_head, row_slots, 64, tid, full_tile);
            mma_vp_quarter64_amd<4>(state.acc, smem.vt64[0], p_b, 0, lane, vm);
            store_v_quarter64_trans_amd(smem.vt64[1], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(v_head, row_slots, 128, tid, full_tile);
            mma_vp_quarter64_amd<4>(state.acc, smem.vt64[1], p_b, 4, lane, vm);
            store_v_quarter64_trans_amd(smem.vt64[0], pref, tid);
            __syncthreads();

            pref = prefetch_kv_quarter64_amd(v_head, row_slots, 192, tid, full_tile);
            if (iter + 1 < num_iters) {
                full_tile = ((iter + 2) * 64 <= limit);
                compute_slots4(iter + 1, row_slots);
            }
            mma_vp_quarter64_amd<4>(state.acc, smem.vt64[0], p_b, 8, lane, vm);
            store_v_quarter64_trans_amd(smem.vt64[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                pref = prefetch_kv_quarter64_amd(k_head, row_slots, 0, tid, full_tile);
            }
            mma_vp_quarter64_amd<4>(state.acc, smem.vt64[1], p_b, 12, lane, vm);
            if (iter + 1 < num_iters) {
                store_k_quarter64_amd(smem.kv64[0], pref, tid);
                __syncthreads();
            }
        }
#else
        const int r_sub = tid >> 4;
        auto compute_slots = [&](int iter, int32_t slots[8]) {
            const int iter_base = iter * 64;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int kv_pos = iter_base + s * 8 + r_sub;
                if (kv_pos < limit) {
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    slots[s] = -1;
                }
            }
        };

        int32_t row_slots[8];
        if (num_iters > 0) {
            compute_slots(0, row_slots);
            load_kv_half128<64>(smem.kv[0], k_head, row_slots, 0, tid);
            cp_async_commit();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int iter_base = iter * 64;
            const bool unmasked = (iter < full_iters);
            const bool warp_active = my_dense && (iter_base < my_attend_len);

            load_kv_half128<64>(smem.kv[1], k_head, row_slots, 128, tid);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            float scores[4][4] = {};
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_kq_half128(scores[n], smem.kv[0], n * 16, q, 0, lane);
                }
            }

            cp_async_wait<0>();
            __syncthreads();

            load_kv_half128<64>(smem.kv[0], v_head, row_slots, 0, tid);
            cp_async_commit();

            uint32_t p_b[4][2];
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_kq_half128(scores[n], smem.kv[1], n * 16, q, 8, lane);
                }
                if (unmasked) {
                    state.template update<4>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<4>(scores, p_b, lane, [&](int k) {
                        return iter_base + k < my_attend_len;
                    });
                }
            }

            cp_async_wait<0>();
            __syncthreads();

            load_kv_half128<64>(smem.kv[1], v_head, row_slots, 128, tid);
            cp_async_commit();

            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_vp_half128(state.acc, smem.kv[0], n * 16, p_b[n], 0, lane);
                }
            }

            cp_async_wait<0>();
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots(iter + 1, row_slots);
                load_kv_half128<64>(smem.kv[0], k_head, row_slots, 0, tid);
                cp_async_commit();
            }

            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_vp_half128(state.acc, smem.kv[1], n * 16, p_b[n], 8, lane);
                }
            }

            if (iter + 1 < num_iters) __syncthreads();
        }
#endif
    }

    __syncthreads();

    if (my_dense) {
        __half* out_tok = attn_out + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256;
        state.template store_gqa8<Int4KV>(smem.out[wid], out_tok, lane);
    }
#endif
}

// Maps a 4-bit token visibility mask m in [1..15] to a deterministic bucket in [0..14]:
//   0: m=15 (all 4 tokens)
//   1..4: 3-token masks (14, 13, 11, 7)
//   5..10: complementary 2-token pairs (3, 12), (5, 10), (6, 9)
//   11..14: single-token private masks (1, 2, 4, 8)
__device__ __forceinline__ int qsa_mask_to_bucket(uint32_t m) {
    constexpr uint32_t LUT0 = 0x050C0B00u; // m=0..3:   -, 11, 12, 5
    constexpr uint32_t LUT1 = 0x0409070Du; // m=4..7:   13, 7, 9, 4
    constexpr uint32_t LUT2 = 0x03080A0Eu; // m=8..11:  14, 10, 8, 3
    constexpr uint32_t LUT3 = 0x00010206u; // m=12..15: 6, 2, 1, 0
    uint32_t w = (m < 8u) ? ((m < 4u) ? LUT0 : LUT1) : ((m < 12u) ? LUT2 : LUT3);
    return static_cast<int>((w >> ((m & 3u) * 8u)) & 0xFFu);
}

// Deterministic 15-bucket stable partition and zero-dummy repack of union_list[0..u_total)
// for BK=64 (16 pools = 4 chunks of 16 keys per iteration).
// Packs 4-warp private pools (4 pools/warp), complementary 2-token pairs (8+8 pools), and
// 2-warp private pairs into aligned 16-pool iterations so all 4 warps execute useful MMAs
// in parallel and skip non-visible 16-key chunks without inserting dummy entries.
__device__ __forceinline__ void repack_sparse_union_bk64(
    uint32_t* union_list,
    uint32_t* sorted,
    uint16_t (*warp_hist)[16],
    int* bucket_off,
    int u_total,
    int tid, int wid, int lane
) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    const int w_chunk = (u_total + 3) >> 2;
    const int w_start = wid * w_chunk;
    const int w_end = min(u_total, w_start + w_chunk);

    if (lane < 16) warp_hist[wid][lane] = 0;
    __syncwarp();
    for (int base = w_start; base < w_end; base += 32) {
        int i = base + lane;
        int b = (i < w_end) ? qsa_mask_to_bucket(union_list[i] & 0xFu) : 15;
        uint32_t peers = __match_any_sync(0xffffffff, b);
        if (b < 15 && lane == (__ffs(peers) - 1)) {
            warp_hist[wid][b] += static_cast<uint16_t>(__popc(peers));
        }
        __syncwarp();
    }
    __syncthreads();

    if (wid == 0) {
        int total_b = 0;
        if (lane < 15) {
            int c0 = warp_hist[0][lane];
            int c1 = warp_hist[1][lane];
            int c2 = warp_hist[2][lane];
            int c3 = warp_hist[3][lane];
            warp_hist[0][lane] = 0;
            warp_hist[1][lane] = static_cast<uint16_t>(c0);
            warp_hist[2][lane] = static_cast<uint16_t>(c0 + c1);
            warp_hist[3][lane] = static_cast<uint16_t>(c0 + c1 + c2);
            total_b = c0 + c1 + c2 + c3;
        }
        int pref = total_b;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int up = __shfl_up_sync(0xffffffff, pref, off);
            if (lane >= off) pref += up;
        }
        if (lane < 16) bucket_off[lane] = pref - total_b;
    }
    __syncthreads();

    // All pools visible to all 4 tokens: already in strictly ascending pool_id order.
    if (bucket_off[1] == u_total) return;

    for (int base = w_start; base < w_end; base += 32) {
        int i = base + lane;
        bool valid = (i < w_end);
        uint32_t entry = valid ? union_list[i] : 0u;
        int b = valid ? qsa_mask_to_bucket(entry & 0xFu) : 15;
        uint32_t peers = __match_any_sync(0xffffffff, b);
        int rank = __popc(peers & ((1u << lane) - 1u));
        if (valid) sorted[bucket_off[b] + warp_hist[wid][b] + rank] = entry;
        __syncwarp();
        if (valid && rank == 0) warp_hist[wid][b] += static_cast<uint16_t>(__popc(peers));
        __syncwarp();
    }
    __syncthreads();

    // Buckets 5..10 contain complementary pairs. Buckets 11..14 are private.
    int start[10], count[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        start[k] = bucket_off[5 + k];
        count[k] = bucket_off[6 + k] - start[k];
    }
    // First give each warp one 16-key chunk of its own.
    int rounds = min(min(count[6], count[7]), min(count[8], count[9])) / 4;
    int dst = rounds * 16;
    for (int i = tid; i < dst; i += 128) {
        union_list[i] = sorted[start[6 + ((i / 4) & 3)] + (i / 16) * 4 + (i & 3)];
    }
    #pragma unroll
    for (int k = 6; k < 10; ++k) {
        start[k] += rounds * 4;
        count[k] -= rounds * 4;
    }
    // Pair up private remainders, then complementary masks, eight pools per side.
    #pragma unroll
    for (int pair = 0; pair < 5; ++pair) {
        int k = (6 + 2 * pair) % 10;
        int n = min(count[k], count[k + 1]) / 8 * 8;
        for (int i = tid; i < n * 2; i += 128) {
            int src = (i & 8) ? start[k + 1] : start[k];
            union_list[dst + i] = sorted[src + (i / 16) * 8 + (i & 7)];
        }
        dst += 2 * n;
        start[k] += n;     count[k] -= n;
        start[k + 1] += n; count[k + 1] -= n;
    }
    // Append widely shared pools and all unpaired remainders without padding.
    for (int i = tid; i < bucket_off[5]; i += 128) union_list[dst + i] = sorted[i];
    dst += bucket_off[5];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        for (int i = tid; i < count[k]; i += 128) union_list[dst + i] = sorted[start[k] + i];
        dst += count[k];
    }
    __syncthreads();
#else
    (void)union_list; (void)sorted; (void)warp_hist; (void)bucket_off;
    (void)u_total; (void)tid; (void)wid; (void)lane;
#endif
}

// 4-token QSA sparse-union paged prefill attention for D=256, GQA-8, cr=4, block_topk<=512.
// Deduplicates selected QSA pools across 4 consecutive tokens in a 65536-pool (256K-token)
// 4-bit-nibble shared-memory window, deterministically repacks by visibility mask so private
// and complementary-pair pools execute in full 4-warp parallelism, and streams 64-key tiles.
// Grid: (num_tiles, num_groups), Block: 128, Shared memory: ~40 KiB.
template <bool Int4KV = false, bool Tiered = false, int SubPerBlock = 0>
__global__ __launch_bounds__(128, 2)
void qwen4_prefill_d256_gqa8_sparse_union_kernel(
    const __half* __restrict__ q_buf,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    __half* __restrict__ attn_out,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq, int block_topk,
    const void* __restrict__ host_k_cache_raw = nullptr,
    const void* __restrict__ host_v_cache_raw = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_blocks; (void)sel_counts; (void)attn_out;
    (void)num_seqs; (void)num_heads; (void)num_kv_heads; (void)block_size;
    (void)max_blocks_per_seq; (void)block_topk;
    (void)host_k_cache_raw; (void)host_v_cache_raw; (void)virt_to_gpu; (void)slot_tokens;
    __trap();
    return;
#else
    constexpr int BK = 64;
    constexpr int POOLS_PER_ITER = 16;
    constexpr int CHUNKS = 4;
    constexpr int WIN_WORDS = 8192; // 65536 pools (256K-token logical window)
    constexpr int WIN_POOLS = WIN_WORDS * 8;
#if defined(__HIP_PLATFORM_AMD__)
    // Two-pass 16 KiB bitmap keeps identical 65536-pool logical windows and online softmax
    // reduction order while cutting LDS to 41,040 B (3 CTAs/WGP). Single-pass for <=128K.
    constexpr int BMAP_WORDS = 4096;
    constexpr int BMAP_POOLS = BMAP_WORDS * 8;
#endif

    // Process longer tiles first. On CUDA (large L2), interleave both KV heads up to
    // ~64 MiB (FP16) or ~72 MiB (INT4). On ROCm (4 MiB L2 + 32 MiB MALL), visit one
    // KV head contiguously so all active WGPs share a single KV head's working set in L2.
    uint32_t tile_idx = gridDim.x - 1 - blockIdx.x;
    int grp = blockIdx.y;
#if !defined(__HIP_PLATFORM_AMD__)
    constexpr uint32_t max_interleaved = Int4KV ? 131072 : 32768;
    if (num_seqs == 1 && gridDim.y == 2 && context_lens[0] <= max_interleaved) {
        const uint32_t block = blockIdx.y * gridDim.x + blockIdx.x;
        grp = block & 1;
        tile_idx = gridDim.x - 1 - (block >> 1);
    }
#endif

    int seq, base, end;
    if (!query_tile_tokens<4>(query_starts, num_seqs, tile_idx, seq, base, end)) return;

    const int tile_tokens = min(4, end - base);
    uint32_t sparse_mask = 0u;
    int max_sparse_tok = -1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < tile_tokens && sel_counts[base + i] >= 0) {
            sparse_mask |= (1u << i);
            max_sparse_tok = i;
        }
    }
    if (sparse_mask == 0u) return;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int head_base = grp * 8;
    const int kv_head = head_base / (num_heads / num_kv_heads);

    const int ctx_len = static_cast<int>(context_lens[seq]);
    const int past = ctx_len - (end - base);
    const bool my_sparse = ((sparse_mask >> wid) & 1u) != 0u;
    const int my_tok = base + wid;
    const int my_attend_len = my_sparse ? (past + wid + 1) : 0;
    const int my_n_sel = (my_sparse && my_attend_len > 0) ? min(sel_counts[my_tok], block_topk) : 0;
    const int max_attend_len = max(0, past + max_sparse_tok + 1);
    const int max_nb_q = max_attend_len >> 2; // cr == 4

    struct Shared {
        union {
#if defined(__HIP_PLATFORM_AMD__)
            uint4 bitmap_v4[BMAP_WORDS / 4]; // 16 KiB: 32768 pools x 4 bits per sub-pass
            uint32_t bitmap[BMAP_WORDS];
            uint4 kv[BK][16];                // 16 KiB: single-stage 64 x 128 fp16 (3 CTAs/WGP)
            uint4 vt[128][8];                // 16 KiB: transposed V alias
            uint4 kv64[2][BK][8];            // 16 KiB: double-buffered 64 x 64 fp16
            uint4 vt64[2][64][8];            // 16 KiB: double-buffered transposed V alias
#else
            uint4 bitmap_v4[WIN_WORDS / 4]; // 32 KiB: 65536 pools x 4 bits
            uint32_t bitmap[WIN_WORDS];
            uint4 kv[2][BK][16];            // 32 KiB: double-buffered 64 x 128 fp16
#endif
            __half out[4][8][256];          // 16 KiB: output transpose staging
            struct {
                uint32_t sorted[2048];      // 8 KiB
                uint16_t warp_hist[4][16];  // 128 B
            } sort_buf;
        } work;
        uint32_t union_list[2048]; // 8 KiB: (pool_id << 4) | 4-bit token mask
        int warp_cnt[4];
        int bucket_off[16];
#if defined(__HIP_PLATFORM_AMD__)
        uint4 q[4][8][32];         // 16 KiB: per-warp XOR-swizzled Q[8, 256]
#endif
    };
    __shared__ Shared smem;

#if defined(__HIP_PLATFORM_AMD__)
    if (my_sparse && my_attend_len > 0) {
        load_q_smem_gqa8_amd<Int4KV>(smem.q[wid], q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }
#else
    uint32_t q[16][2];
    if (my_sparse && my_attend_len > 0) {
        load_q_gqa8_b<Int4KV>(q, q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }
#endif

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int block_stride_slots = num_kv_heads * block_size;

    OnlineSoftmaxD256Trans state;

    for (int w_base = 0; w_base < max_nb_q; w_base += WIN_POOLS) {
        const int w_len = min(WIN_POOLS, max_nb_q - w_base);
#if defined(__HIP_PLATFORM_AMD__)
        int u_total = 0;
        for (int sub_off = 0; sub_off < w_len; sub_off += BMAP_POOLS) {
            const int sub_base = w_base + sub_off;
            const int sub_len = min(BMAP_POOLS, w_len - sub_off);
            const int n_v4 = (sub_len + 31) >> 5;

            for (int i = tid; i < n_v4; i += 128) smem.work.bitmap_v4[i] = make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            if (my_n_sel > 0) {
                const int32_t* my_sb = sel_blocks + static_cast<size_t>(my_tok) * block_topk;
                const uint32_t bit = 1u << wid;
                for (int i = lane; i < my_n_sel; i += 32) {
                    int rel = my_sb[i] - sub_base;
                    if (static_cast<unsigned>(rel) < static_cast<unsigned>(sub_len)) {
                        atomicOr(&smem.work.bitmap[rel >> 3], bit << ((rel & 7) * 4));
                    }
                }
            }
            __syncthreads();

            const int vpt = (n_v4 + 127) >> 7;
            const int v_start = tid * vpt;
            const int v_end = min(n_v4, v_start + vpt);
            auto pop_nib = [](uint32_t w) -> int {
                return __popc((w | (w >> 1) | (w >> 2) | (w >> 3)) & 0x11111111u);
            };
            int my_cnt = 0;
            for (int vi = v_start; vi < v_end; ++vi) {
                uint4 v = smem.work.bitmap_v4[vi];
                if (v.x | v.y | v.z | v.w) {
                    my_cnt += pop_nib(v.x) + pop_nib(v.y) + pop_nib(v.z) + pop_nib(v.w);
                }
            }
            int pref = my_cnt;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xffffffff, pref, off);
                if (lane >= off) pref += up;
            }
            if (lane == 31) smem.warp_cnt[wid] = pref;
            __syncthreads();
            int w_off = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w < wid) w_off += smem.warp_cnt[w];
            }
            int sub_total = smem.warp_cnt[0] + smem.warp_cnt[1] + smem.warp_cnt[2] + smem.warp_cnt[3];
            int my_dst = u_total + w_off + (pref - my_cnt);

            if (my_cnt > 0) {
                auto emit_word = [&](uint32_t word, int base_rel) {
                    if (!word) return;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        uint32_t m = (word >> (k * 4)) & 0xFu;
                        if (m && my_dst < 2048) {
                            smem.union_list[my_dst++] = (static_cast<uint32_t>(sub_off + base_rel + k) << 4) | m;
                        }
                    }
                };
                for (int vi = v_start; vi < v_end; ++vi) {
                    uint4 v = smem.work.bitmap_v4[vi];
                    if (v.x | v.y | v.z | v.w) {
                        int rel0 = vi * 32;
                        emit_word(v.x, rel0);
                        emit_word(v.y, rel0 + 8);
                        emit_word(v.z, rel0 + 16);
                        emit_word(v.w, rel0 + 24);
                    }
                }
            }
            u_total = min(2048, u_total + sub_total);
            __syncthreads();
        }
#else
        const int n_v4 = (w_len + 31) >> 5;

        for (int i = tid; i < n_v4; i += 128) smem.work.bitmap_v4[i] = make_uint4(0u, 0u, 0u, 0u);
        __syncthreads();

        if (my_n_sel > 0) {
            const int32_t* my_sb = sel_blocks + static_cast<size_t>(my_tok) * block_topk;
            const uint32_t bit = 1u << wid;
            for (int i = lane; i < my_n_sel; i += 32) {
                int rel = my_sb[i] - w_base;
                if (static_cast<unsigned>(rel) < static_cast<unsigned>(w_len)) {
                    atomicOr(&smem.work.bitmap[rel >> 3], bit << ((rel & 7) * 4));
                }
            }
        }
        __syncthreads();

        // Deterministic 2-barrier per-thread-slice compaction in strictly ascending pool_id order.
        const int vpt = (n_v4 + 127) >> 7;
        const int v_start = tid * vpt;
        const int v_end = min(n_v4, v_start + vpt);
        auto pop_nib = [](uint32_t w) -> int {
            return __popc((w | (w >> 1) | (w >> 2) | (w >> 3)) & 0x11111111u);
        };
        int my_cnt = 0;
        for (int vi = v_start; vi < v_end; ++vi) {
            uint4 v = smem.work.bitmap_v4[vi];
            if (v.x | v.y | v.z | v.w) {
                my_cnt += pop_nib(v.x) + pop_nib(v.y) + pop_nib(v.z) + pop_nib(v.w);
            }
        }
        int pref = my_cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xffffffff, pref, off);
            if (lane >= off) pref += up;
        }
        if (lane == 31) smem.warp_cnt[wid] = pref;
        __syncthreads();
        int w_off = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wid) w_off += smem.warp_cnt[w];
        }
        int u_total = min(2048, smem.warp_cnt[0] + smem.warp_cnt[1] + smem.warp_cnt[2] + smem.warp_cnt[3]);
        int my_dst = w_off + (pref - my_cnt);

        if (my_cnt > 0) {
            auto emit_word = [&](uint32_t word, int base_rel) {
                if (!word) return;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t m = (word >> (k * 4)) & 0xFu;
                    if (m && my_dst < 2048) {
                        // Store window-relative pool id (16 bits) + 4-bit mask to avoid 28-bit overflow.
                        smem.union_list[my_dst++] = (static_cast<uint32_t>(base_rel + k) << 4) | m;
                    }
                }
            };
            for (int vi = v_start; vi < v_end; ++vi) {
                uint4 v = smem.work.bitmap_v4[vi];
                if (v.x | v.y | v.z | v.w) {
                    int rel0 = vi * 32;
                    emit_word(v.x, rel0);
                    emit_word(v.y, rel0 + 8);
                    emit_word(v.z, rel0 + 16);
                    emit_word(v.w, rel0 + 24);
                }
            }
        }
        __syncthreads();
#endif
        if (u_total == 0) continue;

        repack_sparse_union_bk64(
            smem.union_list, smem.work.sort_buf.sorted, smem.work.sort_buf.warp_hist,
            smem.bucket_off, u_total, tid, wid, lane);

        const int num_iters = (u_total + POOLS_PER_ITER - 1) / POOLS_PER_ITER;

        auto warp_vis_mask = [&](int iter) -> uint32_t {
            int p_idx = iter * POOLS_PER_ITER + lane;
            bool vis = (lane < POOLS_PER_ITER) && (p_idx < u_total) &&
                       (((smem.union_list[p_idx] >> wid) & 1u) != 0u);
            uint32_t m = (my_sparse && my_n_sel > 0) ? __ballot_sync(0xffffffff, vis) : 0u;
#if defined(__HIP_PLATFORM_AMD__)
            m = __builtin_amdgcn_readfirstlane(m);
#endif
            return m;
        };

        if constexpr (Int4KV) {
            const int eff_st = Tiered
                ? ((SubPerBlock == 4)
                       ? ((block_size == 16) ? 4 : (block_size >> 2))
                       : ((SubPerBlock == 1) ? block_size : ((slot_tokens > 0) ? slot_tokens : block_size)))
                : block_size;
            const int slot_stride = num_kv_heads * eff_st;
            const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * eff_st;
            const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * eff_st;
            const auto* hk_head = Tiered
                ? (static_cast<const qwen4_kv::QuantTileD256*>(host_k_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
                : nullptr;
            const auto* hv_head = Tiered
                ? (static_cast<const qwen4_kv::QuantTileD256*>(host_v_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
                : nullptr;
            int32_t row_slots[2];
            uint32_t row_gpu_mask = ~0u;
#if defined(__HIP_PLATFORM_AMD__)
            const int r0 = amd_q4_r0(tid);
            sparse_union_slots<2, Tiered, SubPerBlock>(row_slots, smem.union_list, seq_blocks, 0, u_total, w_base,
                                                       r0, block_size, slot_stride, virt_to_gpu, &row_gpu_mask, slot_tokens);
            auto pref0 = prefetch_int4_half128<BK, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            dequant_store_int4_half128<BK>(smem.work.kv, pref0, tid);
#else
            sparse_union_slots<2, Tiered, SubPerBlock>(row_slots, smem.union_list, seq_blocks, 0, u_total, w_base,
                                                       tid >> 2, block_size, slot_stride, virt_to_gpu, &row_gpu_mask, slot_tokens);
            auto pref0 = prefetch_int4_half128<BK, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            dequant_store_int4_half128<BK>(smem.work.kv[0], pref0, tid);
#endif
            __syncthreads();

            for (int iter = 0; iter < num_iters; ++iter) {
                const uint32_t vm = warp_vis_mask(iter);

                auto pref = prefetch_int4_half128<BK, Tiered>(k_head, row_slots, 1, tid, hk_head, row_gpu_mask);
#if defined(__HIP_PLATFORM_AMD__)
                qwen4::amd_wmma::F32x8 scores[CHUNKS] = {};
                mma_kq_half128_amd<CHUNKS>(scores, smem.work.kv, smem.q[wid], 0, 0, lane, vm);
                __syncthreads();
                dequant_store_int4_half128<BK>(smem.work.kv, pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
                qwen4::amd_wmma::F16x16 p_b[CHUNKS];
                mma_kq_half128_amd<CHUNKS>(scores, smem.work.kv, smem.q[wid], 0, 8, lane, vm);
                state.template update_masked<CHUNKS>(scores, p_b, lane, vm);
                __syncthreads();
                dequant_store_int4_half128_trans_amd<BK>(smem.work.vt, pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
                mma_vp_half128_amd<CHUNKS>(state.acc, smem.work.vt, p_b, 0, 0, lane, vm);
                __syncthreads();
                dequant_store_int4_half128_trans_amd<BK>(smem.work.vt, pref, tid);
                __syncthreads();

                if (iter + 1 < num_iters) {
                    sparse_union_slots<2, Tiered, SubPerBlock>(row_slots, smem.union_list, seq_blocks, iter + 1, u_total, w_base,
                                                               r0, block_size, slot_stride, virt_to_gpu, &row_gpu_mask, slot_tokens);
                    pref = prefetch_int4_half128<BK, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
                }
                mma_vp_half128_amd<CHUNKS>(state.acc, smem.work.vt, p_b, 0, 8, lane, vm);
                if (iter + 1 < num_iters) {
                    __syncthreads();
                    dequant_store_int4_half128<BK>(smem.work.kv, pref, tid);
                    __syncthreads();
                }
#else
                float scores[CHUNKS][4] = {};
                mma_sparse_bk64<false>(scores, smem.work.kv[0], q, 0, lane, vm);
                dequant_store_int4_half128<BK>(smem.work.kv[1], pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
                uint32_t p_b[CHUNKS][2];
                mma_sparse_bk64<false>(scores, smem.work.kv[1], q, 8, lane, vm);
                state.template update_masked<CHUNKS>(scores, p_b, lane, vm);
                dequant_store_int4_half128<BK>(smem.work.kv[0], pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
                mma_sparse_bk64<true>(state.acc, smem.work.kv[0], p_b, 0, lane, vm);
                dequant_store_int4_half128<BK>(smem.work.kv[1], pref, tid);
                __syncthreads();

                if (iter + 1 < num_iters) {
                    sparse_union_slots<2, Tiered, SubPerBlock>(row_slots, smem.union_list, seq_blocks, iter + 1, u_total, w_base,
                                                               tid >> 2, block_size, slot_stride, virt_to_gpu, &row_gpu_mask, slot_tokens);
                    pref = prefetch_int4_half128<BK, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
                }
                mma_sparse_bk64<true>(state.acc, smem.work.kv[1], p_b, 8, lane, vm);
                if (iter + 1 < num_iters) {
                    dequant_store_int4_half128<BK>(smem.work.kv[0], pref, tid);
                    __syncthreads();
                }
#endif
            }
        } else {
            const __half* k_head = static_cast<const __half*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const __half* v_head = static_cast<const __half*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
#if defined(__HIP_PLATFORM_AMD__)
            const int r_sub = amd_kv64_rsub(tid);
            int32_t row_slots[4];
            bool full_tile = (POOLS_PER_ITER <= u_total);
            sparse_union_slots_amd4(row_slots, smem.union_list, seq_blocks, 0, u_total, w_base,
                                    r_sub, block_size, block_stride_slots);
            auto pref0 = prefetch_kv_quarter64_amd(k_head, row_slots, 0, tid, full_tile);
            store_k_quarter64_amd(smem.work.kv64[0], pref0, tid);
            __syncthreads();

            for (int iter = 0; iter < num_iters; ++iter) {
                const uint32_t vm = warp_vis_mask(iter);

                qwen4::amd_wmma::F32x8 scores[CHUNKS] = {};
                auto pref = prefetch_kv_quarter64_amd(k_head, row_slots, 64, tid, full_tile);
                mma_kq_quarter64_amd<CHUNKS>(scores, smem.work.kv64[0], smem.q[wid], 0, lane, vm);
                store_k_quarter64_amd(smem.work.kv64[1], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(k_head, row_slots, 128, tid, full_tile);
                mma_kq_quarter64_amd<CHUNKS>(scores, smem.work.kv64[1], smem.q[wid], 4, lane, vm);
                store_k_quarter64_amd(smem.work.kv64[0], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(k_head, row_slots, 192, tid, full_tile);
                mma_kq_quarter64_amd<CHUNKS>(scores, smem.work.kv64[0], smem.q[wid], 8, lane, vm);
                store_k_quarter64_amd(smem.work.kv64[1], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(v_head, row_slots, 0, tid, full_tile);
                qwen4::amd_wmma::F16x16 p_b[CHUNKS];
                mma_kq_quarter64_amd<CHUNKS>(scores, smem.work.kv64[1], smem.q[wid], 12, lane, vm);
                state.template update_masked<CHUNKS>(scores, p_b, lane, vm);
                store_v_quarter64_trans_amd(smem.work.vt64[0], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(v_head, row_slots, 64, tid, full_tile);
                mma_vp_quarter64_amd<CHUNKS>(state.acc, smem.work.vt64[0], p_b, 0, lane, vm);
                store_v_quarter64_trans_amd(smem.work.vt64[1], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(v_head, row_slots, 128, tid, full_tile);
                mma_vp_quarter64_amd<CHUNKS>(state.acc, smem.work.vt64[1], p_b, 4, lane, vm);
                store_v_quarter64_trans_amd(smem.work.vt64[0], pref, tid);
                __syncthreads();

                pref = prefetch_kv_quarter64_amd(v_head, row_slots, 192, tid, full_tile);
                if (iter + 1 < num_iters) {
                    full_tile = ((iter + 2) * POOLS_PER_ITER <= u_total);
                    sparse_union_slots_amd4(row_slots, smem.union_list, seq_blocks, iter + 1, u_total, w_base,
                                            r_sub, block_size, block_stride_slots);
                }
                mma_vp_quarter64_amd<CHUNKS>(state.acc, smem.work.vt64[0], p_b, 8, lane, vm);
                store_v_quarter64_trans_amd(smem.work.vt64[1], pref, tid);
                __syncthreads();

                if (iter + 1 < num_iters) {
                    pref = prefetch_kv_quarter64_amd(k_head, row_slots, 0, tid, full_tile);
                }
                mma_vp_quarter64_amd<CHUNKS>(state.acc, smem.work.vt64[1], p_b, 12, lane, vm);
                if (iter + 1 < num_iters) {
                    store_k_quarter64_amd(smem.work.kv64[0], pref, tid);
                    __syncthreads();
                }
            }
#else
            const int r_sub = tid >> 4;
            int32_t row_slots[8];
            sparse_union_slots(row_slots, smem.union_list, seq_blocks, 0, u_total, w_base,
                               r_sub, block_size, block_stride_slots);
            load_kv_half128<BK>(smem.work.kv[0], k_head, row_slots, 0, tid);
            cp_async_commit();

            for (int iter = 0; iter < num_iters; ++iter) {
                const uint32_t vm = warp_vis_mask(iter);

                load_kv_half128<BK>(smem.work.kv[1], k_head, row_slots, 128, tid);
                cp_async_commit();
                cp_async_wait<1>();
                __syncthreads();

                float scores[CHUNKS][4] = {};
                mma_sparse_bk64<false>(scores, smem.work.kv[0], q, 0, lane, vm);

                cp_async_wait<0>();
                __syncthreads();

                load_kv_half128<BK>(smem.work.kv[0], v_head, row_slots, 0, tid);
                cp_async_commit();

                uint32_t p_b[CHUNKS][2];
                mma_sparse_bk64<false>(scores, smem.work.kv[1], q, 8, lane, vm);
                state.template update_masked<CHUNKS>(scores, p_b, lane, vm);

                cp_async_wait<0>();
                __syncthreads();

                load_kv_half128<BK>(smem.work.kv[1], v_head, row_slots, 128, tid);
                cp_async_commit();

                mma_sparse_bk64<true>(state.acc, smem.work.kv[0], p_b, 0, lane, vm);

                cp_async_wait<0>();
                __syncthreads();

                if (iter + 1 < num_iters) {
                    sparse_union_slots(row_slots, smem.union_list, seq_blocks, iter + 1, u_total, w_base,
                                       r_sub, block_size, block_stride_slots);
                    load_kv_half128<BK>(smem.work.kv[0], k_head, row_slots, 0, tid);
                    cp_async_commit();
                }

                mma_sparse_bk64<true>(state.acc, smem.work.kv[1], p_b, 8, lane, vm);

                if (iter + 1 < num_iters) __syncthreads();
            }
#endif
        }
        __syncthreads();
    }

    // Single final tile for contiguous unpooled tail tokens [(attend_len & ~3), attend_len).
    // Across <= 4 consecutive tokens with cr=4, the combined tail span is at most 6 positions (<= 16).
    const int first_sparse_tok = __ffs(sparse_mask) - 1;
    const int tail_base = max(0, (past + first_sparse_tok + 1) & ~3);
    const int tail_span = max(0, max_attend_len - tail_base);
    if (tail_span > 0) {
        const int my_tail_start = max(0, my_attend_len & ~3);
        const bool my_has_tail = my_sparse && (my_attend_len > my_tail_start);

        if constexpr (Int4KV) {
            const int eff_st = Tiered
                ? ((SubPerBlock == 4)
                       ? ((block_size == 16) ? 4 : (block_size >> 2))
                       : ((SubPerBlock == 1) ? block_size : ((slot_tokens > 0) ? slot_tokens : block_size)))
                : block_size;
            const int slot_stride = num_kv_heads * eff_st;
            const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * eff_st;
            const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * eff_st;
            const auto* hk_head = Tiered
                ? (static_cast<const qwen4_kv::QuantTileD256*>(host_k_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
                : nullptr;
            const auto* hv_head = Tiered
                ? (static_cast<const qwen4_kv::QuantTileD256*>(host_v_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
                : nullptr;
#if defined(__HIP_PLATFORM_AMD__)
            const int r0 = amd_q4_r0(tid);
#else
            const int r0 = tid >> 2;
#endif
            int32_t row_slots[1];
            uint32_t tail_gpu_mask = 0u;
            if (r0 < tail_span) {
                int kv_pos = tail_base + r0;
                if constexpr (!Tiered) {
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    row_slots[0] = phys_blk * block_stride_slots + blk_off;
                } else {
                    int virt_sub, in_sub, st_unused;
                    qwen4_kv::resolve_tiered_subslot<SubPerBlock>(
                        seq_blocks, kv_pos, block_size, slot_tokens, virt_sub, in_sub, st_unused);
                    int32_t resolved = virt_sub;
                    const int32_t g = virt_to_gpu[virt_sub];
                    if (g >= 0) { resolved = g; tail_gpu_mask = 1u; }
                    row_slots[0] = resolved * slot_stride + in_sub;
                }
            } else {
                row_slots[0] = -1;
            }

            auto pref = prefetch_int4_half128<32, Tiered>(k_head, row_slots, 0, tid, hk_head, tail_gpu_mask);
#if defined(__HIP_PLATFORM_AMD__)
            dequant_store_int4_half128<32>(smem.work.kv, pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(k_head, row_slots, 1, tid, hk_head, tail_gpu_mask);
            qwen4::amd_wmma::F32x8 scores[1] = {};
            if (my_has_tail) mma_kq_half128_amd<1>(scores, smem.work.kv, smem.q[wid], 0, 0, lane, 0xfu);
            __syncthreads();
            dequant_store_int4_half128<32>(smem.work.kv, pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(v_head, row_slots, 0, tid, hv_head, tail_gpu_mask);
            qwen4::amd_wmma::F16x16 p_b[1];
            if (my_has_tail) {
                mma_kq_half128_amd<1>(scores, smem.work.kv, smem.q[wid], 0, 8, lane, 0xfu);
                state.template update<1>(scores, p_b, lane, [&](int k) {
                    int kv_pos = tail_base + k;
                    return kv_pos >= my_tail_start && kv_pos < my_attend_len;
                });
            }
            __syncthreads();
            dequant_store_int4_half128_trans_amd<32>(smem.work.vt, pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(v_head, row_slots, 1, tid, hv_head, tail_gpu_mask);
            if (my_has_tail) mma_vp_half128_amd<1>(state.acc, smem.work.vt, p_b, 0, 0, lane, 0xfu);
            __syncthreads();
            dequant_store_int4_half128_trans_amd<32>(smem.work.vt, pref, tid);
            __syncthreads();

            if (my_has_tail) mma_vp_half128_amd<1>(state.acc, smem.work.vt, p_b, 0, 8, lane, 0xfu);
            __syncthreads();
#else
            dequant_store_int4_half128<32>(smem.work.kv[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(k_head, row_slots, 1, tid, hk_head, tail_gpu_mask);
            float scores[1][4] = {};
            if (my_has_tail) mma_kq_half128(scores[0], smem.work.kv[0], 0, q, 0, lane);
            dequant_store_int4_half128<32>(smem.work.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(v_head, row_slots, 0, tid, hv_head, tail_gpu_mask);
            uint32_t p_b[1][2];
            if (my_has_tail) {
                mma_kq_half128(scores[0], smem.work.kv[1], 0, q, 8, lane);
                state.template update<1>(scores, p_b, lane, [&](int k) {
                    int kv_pos = tail_base + k;
                    return kv_pos >= my_tail_start && kv_pos < my_attend_len;
                });
            }
            dequant_store_int4_half128<32>(smem.work.kv[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32, Tiered>(v_head, row_slots, 1, tid, hv_head, tail_gpu_mask);
            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[0], 0, p_b[0], 0, lane);
            dequant_store_int4_half128<32>(smem.work.kv[1], pref, tid);
            __syncthreads();

            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[1], 0, p_b[0], 8, lane);
            __syncthreads();
#endif
        } else {
            const __half* k_head = static_cast<const __half*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const __half* v_head = static_cast<const __half*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
#if defined(__HIP_PLATFORM_AMD__)
            const int r_sub = amd_kv_rsub(tid);
#else
            const int r_sub = tid >> 4;
#endif
            int32_t row_slots[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int local_k = s * 8 + r_sub;
                int kv_pos = tail_base + local_k;
                if (local_k < tail_span) {
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    row_slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    row_slots[s] = -1;
                }
            }

#if defined(__HIP_PLATFORM_AMD__)
            load_kv_half128<32>(smem.work.kv, k_head, row_slots, 0, tid);
            __syncthreads();

            qwen4::amd_wmma::F32x8 scores[1] = {};
            if (my_has_tail) mma_kq_half128_amd<1>(scores, smem.work.kv, smem.q[wid], 0, 0, lane, 0xfu);
            __syncthreads();

            load_kv_half128<32>(smem.work.kv, k_head, row_slots, 128, tid);
            __syncthreads();

            qwen4::amd_wmma::F16x16 p_b[1];
            if (my_has_tail) {
                mma_kq_half128_amd<1>(scores, smem.work.kv, smem.q[wid], 0, 8, lane, 0xfu);
                state.template update<1>(scores, p_b, lane, [&](int k) {
                    int kv_pos = tail_base + k;
                    return kv_pos >= my_tail_start && kv_pos < my_attend_len;
                });
            }
            __syncthreads();

            load_v_half128_trans_amd<32>(smem.work.vt, v_head, row_slots, 0, tid);
            __syncthreads();

            if (my_has_tail) mma_vp_half128_amd<1>(state.acc, smem.work.vt, p_b, 0, 0, lane, 0xfu);
            __syncthreads();

            load_v_half128_trans_amd<32>(smem.work.vt, v_head, row_slots, 128, tid);
            __syncthreads();

            if (my_has_tail) mma_vp_half128_amd<1>(state.acc, smem.work.vt, p_b, 0, 8, lane, 0xfu);
            __syncthreads();
#else
            load_kv_half128<32>(smem.work.kv[0], k_head, row_slots, 0, tid);
            cp_async_commit();
            load_kv_half128<32>(smem.work.kv[1], k_head, row_slots, 128, tid);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            float scores[1][4] = {};
            if (my_has_tail) mma_kq_half128(scores[0], smem.work.kv[0], 0, q, 0, lane);

            cp_async_wait<0>();
            __syncthreads();
            load_kv_half128<32>(smem.work.kv[0], v_head, row_slots, 0, tid);
            cp_async_commit();

            uint32_t p_b[1][2];
            if (my_has_tail) {
                mma_kq_half128(scores[0], smem.work.kv[1], 0, q, 8, lane);
                state.template update<1>(scores, p_b, lane, [&](int k) {
                    int kv_pos = tail_base + k;
                    return kv_pos >= my_tail_start && kv_pos < my_attend_len;
                });
            }

            cp_async_wait<0>();
            __syncthreads();
            load_kv_half128<32>(smem.work.kv[1], v_head, row_slots, 128, tid);
            cp_async_commit();

            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[0], 0, p_b[0], 0, lane);

            cp_async_wait<0>();
            __syncthreads();
            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[1], 0, p_b[0], 8, lane);
            __syncthreads();
#endif
        }
    }

    if (my_sparse) {
        __half* out_tok = attn_out + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256;
        state.template store_gqa8<Int4KV>(smem.work.out[wid], out_tok, lane);
    }
#endif
}

// 1-token QSA sparse paged prefill attention for D=256, GQA-8 (supports arbitrary cr and block_topk).
// 4 warps cooperatively stage 64 keys in half-D double-buffered smem (32 KiB) and split keys across
// the 4 warps (16 keys/warp) with an exact FP32 warp merge in reused shared memory.
// Grid: (T, num_groups), Block: 128.
template <bool Int4KV = false, bool Tiered = false, int SubPerBlock = 0>
__global__ __launch_bounds__(128, 3)
void qwen4_prefill_d256_gqa8_sparse_kernel(
    const __half* __restrict__ q_buf,
    const void* __restrict__ k_cache_raw,
    const void* __restrict__ v_cache_raw,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    __half* __restrict__ attn_out,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq, int cr, int block_topk,
    const void* __restrict__ host_k_cache_raw = nullptr,
    const void* __restrict__ host_v_cache_raw = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_blocks; (void)sel_counts; (void)attn_out;
    (void)num_seqs; (void)num_heads; (void)num_kv_heads; (void)block_size;
    (void)max_blocks_per_seq; (void)cr; (void)block_topk;
    (void)host_k_cache_raw; (void)host_v_cache_raw; (void)virt_to_gpu; (void)slot_tokens;
    __trap();
    return;
#else
    const int t = blockIdx.x;
    const int n_sel = sel_counts[t];
    if (n_sel < 0) return;

    const int grp = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (static_cast<int>(query_starts[mid]) <= t) lo = mid;
        else hi = mid - 1;
    }
    const int seq = lo;
    const int q_end = static_cast<int>(query_starts[seq + 1]);
    const int ctx_len = static_cast<int>(context_lens[seq]);
    const int attend_len = ctx_len - (q_end - 1 - t);

    const int head_base = grp * 8;
    const int kv_head = head_base / (num_heads / num_kv_heads);

    const int tok_count = (attend_len > 0) ? (n_sel * cr) : 0;
    const int tail_start = (attend_len > 0) ? ((attend_len / cr) * cr) : 0;
    const int tail_len = (attend_len > 0) ? (attend_len - tail_start) : 0;
    const int total_toks = tok_count + tail_len;
    const int num_iters = (total_toks + 63) >> 6;

#if defined(__HIP_PLATFORM_AMD__)
    struct Smem {
        union {
            uint4 kv[2][64][16];    // 32 KiB
            uint4 vt[2][128][8];    // 32 KiB (transposed V alias)
            float merge[4][8][256]; // 32 KiB
        };
        uint4 q[8][32];             // 4 KiB (shared across all 4 warps for 1 token)
    };
    __shared__ Smem smem;
    __shared__ float s_max[4][8];
    __shared__ float s_sum[4][8];

    if (wid == 0 && total_toks > 0) {
        load_q_smem_gqa8_amd<Int4KV>(smem.q, q_buf + (static_cast<size_t>(t) * num_heads + head_base) * 256, lane);
    }
#else
    uint32_t q[16][2];
    if (total_toks > 0) {
        load_q_gqa8_b<Int4KV>(q, q_buf + (static_cast<size_t>(t) * num_heads + head_base) * 256, lane);
    }

    union Smem {
        uint4 kv[2][64][16];      // 32 KiB
        float merge[4][8][256];   // 32 KiB
    };
    __shared__ Smem smem;
    __shared__ float s_max[4][8];
    __shared__ float s_sum[4][8];
#endif

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
    const int block_stride_slots = num_kv_heads * block_size;

    OnlineSoftmaxD256Trans state;

    if constexpr (Int4KV) {
        const int eff_st = Tiered
            ? ((SubPerBlock == 4)
                   ? ((block_size == 16) ? 4 : (block_size >> 2))
                   : ((SubPerBlock == 1) ? block_size : ((slot_tokens > 0) ? slot_tokens : block_size)))
            : block_size;
        const int slot_stride = num_kv_heads * eff_st;
        const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * eff_st;
        const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * eff_st;
        const auto* hk_head = Tiered
            ? (static_cast<const qwen4_kv::QuantTileD256*>(host_k_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
            : nullptr;
        const auto* hv_head = Tiered
            ? (static_cast<const qwen4_kv::QuantTileD256*>(host_v_cache_raw) + static_cast<size_t>(kv_head) * eff_st)
            : nullptr;
#if defined(__HIP_PLATFORM_AMD__)
        const int r0 = amd_q4_r0(tid);
#else
        const int r0 = tid >> 2;
#endif

        auto compute_slots_q4 = [&](int iter, int32_t slots[2], uint32_t& gpu_mask) {
            const int iter_base = iter * 64;
            uint32_t gm = 0u;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int local_i = iter_base + s * 32 + r0;
                if (local_i < total_toks) {
                    int kv_pos;
                    if (local_i < tok_count) {
                        int b = (cr == 4) ? (local_i >> 2) : (local_i / cr);
                        int off = (cr == 4) ? (local_i & 3) : (local_i % cr);
                        kv_pos = sb[b] * cr + off;
                    } else {
                        kv_pos = tail_start + (local_i - tok_count);
                    }
                    if constexpr (!Tiered) {
                        int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                        int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                        slots[s] = phys_blk * block_stride_slots + blk_off;
                    } else {
                        int virt_sub, in_sub, st_unused;
                        qwen4_kv::resolve_tiered_subslot<SubPerBlock>(
                            seq_blocks, kv_pos, block_size, slot_tokens, virt_sub, in_sub, st_unused);
                        int32_t resolved = virt_sub;
                        const int32_t g = virt_to_gpu[virt_sub];
                        if (g >= 0) { resolved = g; gm |= (1u << s); }
                        slots[s] = resolved * slot_stride + in_sub;
                    }
                } else {
                    slots[s] = -1;
                }
            }
            gpu_mask = gm;
        };

        int32_t row_slots[2];
        uint32_t row_gpu_mask = ~0u;
        if (num_iters > 0) {
            compute_slots_q4(0, row_slots, row_gpu_mask);
            auto pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
            __syncthreads();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int warp_k_base = iter * 64 + wid * 16;
            const bool warp_active = (warp_k_base < total_toks);
            const bool warp_full = (warp_k_base + 16 <= total_toks);

            auto pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 1, tid, hk_head, row_gpu_mask);
#if defined(__HIP_PLATFORM_AMD__)
            qwen4::amd_wmma::F32x8 scores[1] = {};
            if (warp_active) {
                mma_kq_half128_amd<1>(scores, smem.kv[0], smem.q, wid, 0, lane, 0xfu);
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
            qwen4::amd_wmma::F16x16 p_b[1];
            if (warp_active) {
                mma_kq_half128_amd<1>(scores, smem.kv[1], smem.q, wid, 8, lane, 0xfu);
                if (warp_full) {
                    state.template update<1>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<1>(scores, p_b, lane, [&](int k) {
                        return warp_k_base + k < total_toks;
                    });
                }
            }
            dequant_store_int4_half128_trans_amd<64>(smem.vt[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
            if (warp_active) {
                mma_vp_half128_amd<1>(state.acc, smem.vt[0], p_b, wid, 0, lane, 0xfu);
            }
            dequant_store_int4_half128_trans_amd<64>(smem.vt[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots, row_gpu_mask);
                pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            }
            if (warp_active) {
                mma_vp_half128_amd<1>(state.acc, smem.vt[1], p_b, wid, 8, lane, 0xfu);
            }
#else
            float scores[1][4] = {};
            if (warp_active) {
                mma_kq_half128(scores[0], smem.kv[0], wid * 16, q, 0, lane);
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 0, tid, hv_head, row_gpu_mask);
            uint32_t p_b[1][2];
            if (warp_active) {
                mma_kq_half128(scores[0], smem.kv[1], wid * 16, q, 8, lane);
                if (warp_full) {
                    state.template update<1>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<1>(scores, p_b, lane, [&](int k) {
                        return warp_k_base + k < total_toks;
                    });
                }
            }
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64, Tiered>(v_head, row_slots, 1, tid, hv_head, row_gpu_mask);
            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[0], wid * 16, p_b[0], 0, lane);
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots, row_gpu_mask);
                pref = prefetch_int4_half128<64, Tiered>(k_head, row_slots, 0, tid, hk_head, row_gpu_mask);
            }
            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[1], wid * 16, p_b[0], 8, lane);
            }
#endif
            if (iter + 1 < num_iters) {
                dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
                __syncthreads();
            }
        }
    } else {
        const __half* k_head = static_cast<const __half*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
        const __half* v_head = static_cast<const __half*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
#if defined(__HIP_PLATFORM_AMD__)
        const int r_sub = amd_kv_rsub(tid);
#else
        const int r_sub = tid >> 4;
#endif

        auto compute_slots = [&](int iter, int32_t slots[8]) {
            const int iter_base = iter * 64;
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int local_i = iter_base + s * 8 + r_sub;
                if (local_i < total_toks) {
                    int kv_pos;
                    if (local_i < tok_count) {
                        int b = (cr == 4) ? (local_i >> 2) : (local_i / cr);
                        int off = (cr == 4) ? (local_i & 3) : (local_i % cr);
                        kv_pos = sb[b] * cr + off;
                    } else {
                        kv_pos = tail_start + (local_i - tok_count);
                    }
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    slots[s] = -1;
                }
            }
        };

        int32_t row_slots[8];
        if (num_iters > 0) {
            compute_slots(0, row_slots);
            load_kv_half128<64>(smem.kv[0], k_head, row_slots, 0, tid);
            cp_async_commit();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int warp_k_base = iter * 64 + wid * 16;
            const bool warp_active = (warp_k_base < total_toks);
            const bool warp_full = (warp_k_base + 16 <= total_toks);

            load_kv_half128<64>(smem.kv[1], k_head, row_slots, 128, tid);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
            qwen4::amd_wmma::F32x8 scores[1] = {};
            if (warp_active) {
                mma_kq_half128_amd<1>(scores, smem.kv[0], smem.q, wid, 0, lane, 0xfu);
            }

            __syncthreads();

            load_v_half128_trans_amd<64>(smem.vt[0], v_head, row_slots, 0, tid);

            qwen4::amd_wmma::F16x16 p_b[1];
            if (warp_active) {
                mma_kq_half128_amd<1>(scores, smem.kv[1], smem.q, wid, 8, lane, 0xfu);
                if (warp_full) {
                    state.template update<1>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<1>(scores, p_b, lane, [&](int k) {
                        return warp_k_base + k < total_toks;
                    });
                }
            }

            __syncthreads();

            load_v_half128_trans_amd<64>(smem.vt[1], v_head, row_slots, 128, tid);

            if (warp_active) {
                mma_vp_half128_amd<1>(state.acc, smem.vt[0], p_b, wid, 0, lane, 0xfu);
            }

            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots(iter + 1, row_slots);
                load_kv_half128<64>(smem.kv[0], k_head, row_slots, 0, tid);
            }

            if (warp_active) {
                mma_vp_half128_amd<1>(state.acc, smem.vt[1], p_b, wid, 8, lane, 0xfu);
            }
#else
            float scores[1][4] = {};
            if (warp_active) {
                mma_kq_half128(scores[0], smem.kv[0], wid * 16, q, 0, lane);
            }

            cp_async_wait<0>();
            __syncthreads();

            load_kv_half128<64>(smem.kv[0], v_head, row_slots, 0, tid);
            cp_async_commit();

            uint32_t p_b[1][2];
            if (warp_active) {
                mma_kq_half128(scores[0], smem.kv[1], wid * 16, q, 8, lane);
                if (warp_full) {
                    state.template update<1>(scores, p_b, lane, [&](int) { return true; });
                } else {
                    state.template update<1>(scores, p_b, lane, [&](int k) {
                        return warp_k_base + k < total_toks;
                    });
                }
            }

            cp_async_wait<0>();
            __syncthreads();

            load_kv_half128<64>(smem.kv[1], v_head, row_slots, 128, tid);
            cp_async_commit();

            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[0], wid * 16, p_b[0], 0, lane);
            }

            cp_async_wait<0>();
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots(iter + 1, row_slots);
                load_kv_half128<64>(smem.kv[0], k_head, row_slots, 0, tid);
                cp_async_commit();
            }

            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[1], wid * 16, p_b[0], 8, lane);
            }
#endif

            if (iter + 1 < num_iters) __syncthreads();
        }
    }

    __syncthreads();

    {
#if defined(__HIP_PLATFORM_AMD__)
        const int odd = lane >> 4;
        const int col = lane & 15;
        if (lane < 8) {
            s_max[wid][lane] = state.maxima;
            s_sum[wid][lane] = state.sums;
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int d = j * 16 + col;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                smem.merge[wid][2 * i + odd][d] = state.acc[j][i];
            }
        }
#else
        const int g = lane >> 2;
        const int lt = lane & 3;
        const int h0 = 2 * lt;
        const int h1 = h0 + 1;
        if (g == 0) {
            s_max[wid][h0] = state.maxima[0];
            s_max[wid][h1] = state.maxima[1];
            s_sum[wid][h0] = state.sums[0];
            s_sum[wid][h1] = state.sums[1];
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d0 = j * 16 + g;
            int d1 = d0 + 8;
            smem.merge[wid][h0][d0] = state.acc[j][0];
            smem.merge[wid][h1][d0] = state.acc[j][1];
            smem.merge[wid][h0][d1] = state.acc[j][2];
            smem.merge[wid][h1][d1] = state.acc[j][3];
        }
#endif
    }
    __syncthreads();

    __half* out_tok = attn_out + (static_cast<size_t>(t) * num_heads + head_base) * 256;
    #pragma unroll
    for (int hi_off = 0; hi_off < 2; ++hi_off) {
        const int h = wid + hi_off * 4;
        float g_max = -INFINITY;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            g_max = fmaxf(g_max, s_max[w][h]);
        }
        float wt[4];
        float g_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_sum[w][h] > 0.0f) {
                wt[w] = exp2f(s_max[w][h] - g_max);
                g_sum += s_sum[w][h] * wt[w];
            } else {
                wt[w] = 0.0f;
            }
        }
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        const int d_base = lane * 8;
        float r[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float v = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                v += smem.merge[w][h][d_base + k] * wt[w];
            }
            r[k] = v;
        }
        if constexpr (Int4KV) {
            qwen4_kv::hadamard32_8x4(r, lane, inv_sum * qwen4_kv::INV_SQRT32);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) r[k] *= inv_sum;
        }
        Half8 out_pack;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float r0 = r[2 * k];
            float r1 = r[2 * k + 1];
            if constexpr (Int4KV) {
                r0 = qwen4_kv::clamp_fp16(r0);
                r1 = qwen4_kv::clamp_fp16(r1);
            }
            out_pack.v[k] = __floats2half2_rn(r0, r1);
        }
        reinterpret_cast<Half8*>(out_tok + h * 256)[lane] = out_pack;
    }
#endif
}

template <bool Int4KV, bool Tiered = false, int SubPerBlock = 0>
inline cudaError_t query_tc_prefill_supported_impl(bool& supported) noexcept {
    supported = false;
    cudaFuncAttributes attr_d{}, attr_u{}, attr_s{};
    cudaError_t err = cudaFuncGetAttributes(&attr_d, qwen4_prefill_d256_gqa8_dense_kernel<false, Int4KV, Tiered, SubPerBlock>);
    if (err != cudaSuccess) return err;
    err = cudaFuncGetAttributes(&attr_u, qwen4_prefill_d256_gqa8_sparse_union_kernel<Int4KV, Tiered, SubPerBlock>);
    if (err != cudaSuccess) return err;
    err = cudaFuncGetAttributes(&attr_s, qwen4_prefill_d256_gqa8_sparse_kernel<Int4KV, Tiered, SubPerBlock>);
    if (err != cudaSuccess) return err;
#if defined(__HIP_PLATFORM_AMD__)
    (void)attr_d;
    (void)attr_u;
    (void)attr_s;
    supported = true;
#else
    auto ok_fn = [](const cudaFuncAttributes& a) {
        return (a.ptxVersion >= 80) || (a.ptxVersion == 0 && a.binaryVersion >= 80);
    };
    supported = ok_fn(attr_d) && ok_fn(attr_u) && ok_fn(attr_s);
#endif
    return cudaSuccess;
}

template <bool Int4KV, bool Tiered = false>
inline cudaError_t query_tc_prefill_supported(bool& supported) noexcept {
    supported = false;
    bool ok0 = false;
    cudaError_t err = query_tc_prefill_supported_impl<Int4KV, Tiered, 0>(ok0);
    if (err != cudaSuccess || !ok0) return err;
    if constexpr (Tiered) {
        bool ok1 = false, ok4 = false;
        err = query_tc_prefill_supported_impl<Int4KV, Tiered, 1>(ok1);
        if (err != cudaSuccess || !ok1) return err;
        err = query_tc_prefill_supported_impl<Int4KV, Tiered, 4>(ok4);
        if (err != cudaSuccess || !ok4) return err;
    }
    supported = true;
    return cudaSuccess;
}

template <bool Int4KV, bool Tiered, int SubPerBlock>
inline cudaError_t launch_d256_gqa8_prefill_impl(
    cudaStream_t stream,
    const __half* q_buf,
    const void* k_cache,
    const void* v_cache,
    const uint32_t* query_starts,
    const uint32_t* context_lens,
    const int32_t* block_tables,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    __half* attn_out,
    int T, int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq,
    int cr, int block_topk, bool use_qsa_sparse,
    const void* host_k_cache,
    const void* host_v_cache,
    const int32_t* virt_to_gpu,
    int slot_tokens
) noexcept {
    const int num_groups = num_heads / 8;
    const size_t tiles_sz = (static_cast<size_t>(T) + static_cast<size_t>(num_seqs) * 3) / 4;
    const uint32_t tiles = static_cast<uint32_t>(tiles_sz);

    if (!use_qsa_sparse) {
        qwen4_prefill_d256_gqa8_dense_kernel<false, Int4KV, Tiered, SubPerBlock><<<dim3(tiles, num_groups), 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            nullptr, attn_out, num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq,
            host_k_cache, host_v_cache, virt_to_gpu, slot_tokens);
        return cudaGetLastError();
    }

    qwen4_prefill_d256_gqa8_dense_kernel<true, Int4KV, Tiered, SubPerBlock><<<dim3(tiles, num_groups), 128, 0, stream>>>(
        q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
        sel_counts, attn_out, num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq,
        host_k_cache, host_v_cache, virt_to_gpu, slot_tokens);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // 4-token union requires cr == 4 and block_topk <= 512 (so 4 * block_topk <= 2048 union entries)
    // and benefits when sequences average >= 2 tokens per sequence.
    if (cr == 4 && block_topk <= 512 && T >= num_seqs * 2) {
        qwen4_prefill_d256_gqa8_sparse_union_kernel<Int4KV, Tiered, SubPerBlock><<<dim3(tiles, num_groups), 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out,
            num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq, block_topk,
            host_k_cache, host_v_cache, virt_to_gpu, slot_tokens);
    } else {
        qwen4_prefill_d256_gqa8_sparse_kernel<Int4KV, Tiered, SubPerBlock><<<dim3(T, num_groups), 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out,
            num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq, cr, block_topk,
            host_k_cache, host_v_cache, virt_to_gpu, slot_tokens);
    }
    return cudaGetLastError();
}

template <bool Int4KV, bool Tiered = false>
inline cudaError_t launch_d256_gqa8_prefill(
    cudaStream_t stream,
    const __half* q_buf,
    const void* k_cache,
    const void* v_cache,
    const uint32_t* query_starts,
    const uint32_t* context_lens,
    const int32_t* block_tables,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    __half* attn_out,
    int T, int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq,
    int cr, int block_topk, bool use_qsa_sparse,
    const void* host_k_cache = nullptr,
    const void* host_v_cache = nullptr,
    const int32_t* virt_to_gpu = nullptr,
    int slot_tokens = 0
) noexcept {
    static_assert(!Tiered || Int4KV, "Tiered KV TC prefill requires Int4KV=true");
    if (T <= 0 || num_seqs <= 0 || num_heads <= 0 || num_kv_heads <= 0) return cudaSuccess;
    if constexpr (!Tiered) {
        return launch_d256_gqa8_prefill_impl<Int4KV, false, 0>(
            stream, q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out, T, num_seqs, num_heads, num_kv_heads,
            block_size, max_blocks_per_seq, cr, block_topk, use_qsa_sparse,
            nullptr, nullptr, nullptr, 0);
    } else {
        const int eff_st = (slot_tokens > 0) ? slot_tokens : block_size;
        if (block_size == 16 && eff_st == 4) {
            return launch_d256_gqa8_prefill_impl<Int4KV, true, 4>(
                stream, q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
                sel_blocks, sel_counts, attn_out, T, num_seqs, num_heads, num_kv_heads,
                block_size, max_blocks_per_seq, cr, block_topk, use_qsa_sparse,
                host_k_cache, host_v_cache, virt_to_gpu, eff_st);
        }
        if (eff_st == block_size) {
            return launch_d256_gqa8_prefill_impl<Int4KV, true, 1>(
                stream, q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
                sel_blocks, sel_counts, attn_out, T, num_seqs, num_heads, num_kv_heads,
                block_size, max_blocks_per_seq, cr, block_topk, use_qsa_sparse,
                host_k_cache, host_v_cache, virt_to_gpu, eff_st);
        }
        return launch_d256_gqa8_prefill_impl<Int4KV, true, 0>(
            stream, q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out, T, num_seqs, num_heads, num_kv_heads,
            block_size, max_blocks_per_seq, cr, block_topk, use_qsa_sparse,
            host_k_cache, host_v_cache, virt_to_gpu, eff_st);
    }
}

} // namespace qwen4_attn
