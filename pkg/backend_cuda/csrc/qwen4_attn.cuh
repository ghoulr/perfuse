#pragma once

#include "qwen4_kv.cuh"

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

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
#else
    (void)smem_ptr;
    (void)gmem_ptr;
#endif
}

__device__ __forceinline__ void cp_async_cg_z_16(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    (void)smem_ptr;
    (void)gmem_ptr;
    (void)src_bytes;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (N == 0) {
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    } else {
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    (void)smem_ptr;
    r0 = r1 = r2 = r3 = 0u;
#endif
}

__device__ __forceinline__ uint32_t movmatrix_trans(uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v));
    return r;
#else
    return v;
#endif
}

template <bool Volatile = true>
__device__ __forceinline__ void mma_m16n8k16_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Volatile) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    } else {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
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

// Loads Q[8, 256] for one token's 8 GQA heads into the m16n8k16 B operand registers q[16][2].
// Lane (g = lane >> 2, t = lane & 3) owns head h = g and elements {16*j + 2*t + {0,1}, +8}.
__device__ __forceinline__ void load_q_gqa8_b(uint32_t q[16][2], const __half* q_token_group, int lane) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const uint32_t* q_row = reinterpret_cast<const uint32_t*>(q_token_group + g * 256);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        q[j][0] = q_row[j * 8 + t];
        q[j][1] = q_row[j * 8 + t + 4];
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

// Software-pipelined BK=64 (4-chunk) K@Q^T helper for sparse-union attention (shared by FP16 and INT4).
// Uses a j-outer interleaved schedule when all 4 chunks are visible (vm == 0xFFFFu) and double-buffered
// ldmatrix prefetching on partially visible iterations.
__device__ __forceinline__ void mma_kq_bk64_sparse(
    float scores[4][4],
    const uint4 (*smem_k)[16],
    const uint32_t q[16][2],
    int d_chunk_off,
    int lane,
    uint32_t vm
) {
    const int lg = lane >> 3;
    const int li = lane & 7;
    const int kr0 = ((lg & 1) << 3) + li;
    if (vm == 0xFFFFu) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int kc = (2 * j + (lg >> 1)) ^ li;
            const uint32_t q0 = q[d_chunk_off + j][0];
            const uint32_t q1 = q[d_chunk_off + j][1];
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem_k[kr0][kc]);
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem_k[kr0 + 16][kc]);
            mma_m16n8k16_f16<false>(scores[0], a0, q0, q1);
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem_k[kr0 + 32][kc]);
            mma_m16n8k16_f16<false>(scores[1], a1, q0, q1);
            ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &smem_k[kr0 + 48][kc]);
            mma_m16n8k16_f16<false>(scores[2], a0, q0, q1);
            mma_m16n8k16_f16<false>(scores[3], a1, q0, q1);
        }
    } else if (vm) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (((vm >> (n * 4)) & 0xFu) == 0u) continue;
            const int kr = kr0 + n * 16;
            uint32_t a0[4], a1[4];
            ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &smem_k[kr][(lg >> 1) ^ li]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t* cur = (j & 1) ? a1 : a0;
                uint32_t* nxt = (j & 1) ? a0 : a1;
                if (j + 1 < 8) {
                    const int kc = (2 * (j + 1) + (lg >> 1)) ^ li;
                    ldmatrix_x4(nxt[0], nxt[1], nxt[2], nxt[3], &smem_k[kr][kc]);
                }
                mma_m16n8k16_f16<false>(scores[n], cur, q[d_chunk_off + j][0], q[d_chunk_off + j][1]);
            }
        }
    }
}

// Software-pipelined BK=64 (4-chunk) V^T@P^T helper for sparse-union attention (shared by FP16 and INT4).
__device__ __forceinline__ void mma_vp_bk64_sparse(
    float acc[16][4],
    const uint4 (*smem_v)[16],
    const uint32_t p_b[4][2],
    int d_chunk_off,
    int lane,
    uint32_t vm
) {
    const int lg = lane >> 3;
    const int li = lane & 7;
    const int vr0 = ((lg & 2) << 2) + li;
    if (vm == 0xFFFFu) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int vc = (2 * j + (lg & 1)) ^ li;
            uint32_t a0[4], a1[4];
            ldmatrix_x4_trans(a0[0], a0[1], a0[2], a0[3], &smem_v[vr0][vc]);
            ldmatrix_x4_trans(a1[0], a1[1], a1[2], a1[3], &smem_v[vr0 + 16][vc]);
            mma_m16n8k16_f16<false>(acc[d_chunk_off + j], a0, p_b[0][0], p_b[0][1]);
            ldmatrix_x4_trans(a0[0], a0[1], a0[2], a0[3], &smem_v[vr0 + 32][vc]);
            mma_m16n8k16_f16<false>(acc[d_chunk_off + j], a1, p_b[1][0], p_b[1][1]);
            ldmatrix_x4_trans(a1[0], a1[1], a1[2], a1[3], &smem_v[vr0 + 48][vc]);
            mma_m16n8k16_f16<false>(acc[d_chunk_off + j], a0, p_b[2][0], p_b[2][1]);
            mma_m16n8k16_f16<false>(acc[d_chunk_off + j], a1, p_b[3][0], p_b[3][1]);
        }
    } else if (vm) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            if (((vm >> (n * 4)) & 0xFu) == 0u) continue;
            const int vr = vr0 + n * 16;
            uint32_t a0[4], a1[4];
            ldmatrix_x4_trans(a0[0], a0[1], a0[2], a0[3], &smem_v[vr][(lg & 1) ^ li]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t* cur = (j & 1) ? a1 : a0;
                uint32_t* nxt = (j & 1) ? a0 : a1;
                if (j + 1 < 8) {
                    const int vc = (2 * (j + 1) + (lg & 1)) ^ li;
                    ldmatrix_x4_trans(nxt[0], nxt[1], nxt[2], nxt[3], &smem_v[vr][vc]);
                }
                mma_m16n8k16_f16<false>(acc[d_chunk_off + j], cur, p_b[n][0], p_b[n][1]);
            }
        }
    }
}

// Online softmax state for transposed m16n8k16:
// Each lane (g = lane >> 2, t = lane & 3) tracks heads h0 = 2*t and h1 = 2*t + 1.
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

    // A pool bit covers four keys. Skip softmax work for empty 16-key chunks.
    template <int Chunks>
    __device__ __forceinline__ void update_masked(
        float scores[Chunks][4], uint32_t p_b[Chunks][2], int lane, uint32_t pools
    ) {
        update<Chunks>(scores, p_b, lane, [=](int k) { return (pools >> (k / 4)) & 1u; }, pools);
    }

    // Transposes O^T[256, 8] through a warp-private 4 KiB FP16 buffer and writes coalesced 16B stores.
    template <bool ClampFinite = false>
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
            if constexpr (ClampFinite) {
                v = fminf(fmaxf(v, -65504.0f), 65504.0f);
            }
            return __float2half(v);
        };
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            int d0 = j * 16 + g;
            int d1 = d0 + 8;
            smem_out_warp[h0][d0] = to_h(acc[j][0] * inv0);
            smem_out_warp[h1][d0] = to_h(acc[j][1] * inv1);
            smem_out_warp[h0][d1] = to_h(acc[j][2] * inv0);
            smem_out_warp[h1][d1] = to_h(acc[j][3] * inv1);
        }
        __syncwarp();
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            reinterpret_cast<Half8*>(out_tok_group + h * 256)[lane] =
                reinterpret_cast<const Half8*>(smem_out_warp[h])[lane];
        }
    }
};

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
            cp_async_cg_z_16(&smem[smem_r][swiz_c], cache_head_base, 0);
        }
    }
}

// Register staging for half-D (128 dims = 4 groups of 32) INT4 KV tiles across 128 threads.
// Each thread (r0 = tid >> 2, g = tid & 3) owns one 32-element group for BK/32 rows.
template <int Steps>
struct Int4HalfPrefetch {
    uint4 w[Steps];
    uint32_t pm[Steps];
};

// Issues non-blocking L1/L2-cached global loads for half-D INT4 tiles into registers.
template <int BK>
__device__ __forceinline__ Int4HalfPrefetch<BK / 32> prefetch_int4_half128(
    const qwen4_kv::QuantTileD256* cache_head_base,
    const int32_t* row_slots,
    int half_idx,
    int tid
) {
    static_assert(BK == 32 || BK == 64);
    constexpr int Steps = BK / 32;
    Int4HalfPrefetch<Steps> out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int g = tid & 3;
    const int u4_off = half_idx * 4 + g;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        int32_t slot = row_slots[s];
        if (slot >= 0) {
            const qwen4_kv::QuantTileD256* tile = cache_head_base + static_cast<size_t>(slot);
            const uint4* wp = reinterpret_cast<const uint4*>(tile->packed) + u4_off;
            const uint32_t* pp = reinterpret_cast<const uint32_t*>(tile->params) + u4_off;
            asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(out.w[s].x), "=r"(out.w[s].y), "=r"(out.w[s].z), "=r"(out.w[s].w)
                         : "l"(wp));
            asm volatile("ld.global.ca.u32 %0, [%1];\n"
                         : "=r"(out.pm[s])
                         : "l"(pp));
        } else {
            out.w[s] = make_uint4(0u, 0u, 0u, 0u);
            out.pm[s] = 0u;
        }
    }
#else
    (void)cache_head_base; (void)row_slots; (void)half_idx; (void)tid;
    #pragma unroll
    for (int s = 0; s < Steps; ++s) {
        out.w[s] = make_uint4(0u, 0u, 0u, 0u);
        out.pm[s] = 0u;
    }
#endif
    return out;
}

// Dequantizes 8 unsigned 4-bit nibbles with fused FP16 FMA: min + q * scale.
__device__ __forceinline__ uint4 dequant_u4x8_to_fp16x8(uint32_t w, uint32_t scale2, uint32_t min2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t MAGIC = 0x64006400u; // __half2(1024.0, 1024.0); exact for q in [0..15]
    auto cvt = [&](uint32_t u) -> uint32_t {
        uint32_t q, r;
        asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(u), "r"(MAGIC));
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(q), "r"(scale2), "r"(min2));
        return r;
    };
    const uint32_t r04 = cvt((w & 0x000F000Fu) | MAGIC);
    const uint32_t r15 = cvt(((w >> 4) & 0x000F000Fu) | MAGIC);
    const uint32_t r26 = cvt(((w >> 8) & 0x000F000Fu) | MAGIC);
    const uint32_t r37 = cvt(((w >> 12) & 0x000F000Fu) | MAGIC);
    return make_uint4(
        __byte_perm(r04, r15, 0x5410u),
        __byte_perm(r26, r37, 0x5410u),
        __byte_perm(r04, r15, 0x7632u),
        __byte_perm(r26, r37, 0x7632u)
    );
#else
    (void)w; (void)scale2; (void)min2;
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
    const int g = tid & 3;
    const int r0 = tid >> 2;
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
        const uint32_t pm = pref.pm[s];
        const uint32_t scale2 = __byte_perm(pm, pm, 0x1010u);
        const uint32_t min2 = __byte_perm(pm, pm, 0x3232u);
        const uint4 w4 = pref.w[s];
        const uint32_t w0 = flip ? w4.z : w4.x;
        const uint32_t w1 = flip ? w4.w : w4.y;
        const uint32_t w2 = flip ? w4.x : w4.z;
        const uint32_t w3 = flip ? w4.y : w4.w;
        smem[smem_r][c0 ^ swiz] = dequant_u4x8_to_fp16x8(w0, scale2, min2);
        smem[smem_r][c1 ^ swiz] = dequant_u4x8_to_fp16x8(w1, scale2, min2);
        smem[smem_r][c2 ^ swiz] = dequant_u4x8_to_fp16x8(w2, scale2, min2);
        smem[smem_r][c3 ^ swiz] = dequant_u4x8_to_fp16x8(w3, scale2, min2);
    }
}

// Dense causal paged prefill attention for D=256, GQA-8.
// Each CTA handles up to 4 consecutive tokens of one sequence x 8 GQA heads (32 query rows),
// streaming 64-key tiles in a 32 KiB half-D double-buffered pipeline.
// When CheckSparse=true, tokens with sel_counts[t] >= 0 are skipped for the sparse kernel.
// Grid: (num_tiles, num_groups), Block: 128.
template <bool CheckSparse, bool Int4KV = false>
__global__ __launch_bounds__(128, 3)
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
    int block_size, int max_blocks_per_seq
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_counts; (void)attn_out; (void)num_seqs;
    (void)num_heads; (void)num_kv_heads; (void)block_size; (void)max_blocks_per_seq;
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

    uint32_t q[16][2];
    if (my_dense && my_attend_len > 0) {
        load_q_gqa8_b(q, q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int block_stride_slots = num_kv_heads * block_size;

    union Smem {
        uint4 kv[2][64][16];   // 32 KiB
        __half out[4][8][256]; // 16 KiB
    };
    __shared__ Smem smem;

    OnlineSoftmaxD256Trans state;

    if constexpr (Int4KV) {
        const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * block_size;
        const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * block_size;
        const int r0 = tid >> 2;

        auto compute_slots_q4 = [&](int iter, int32_t slots[2]) {
            const int iter_base = iter * 64;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                int kv_pos = iter_base + s * 32 + r0;
                if (kv_pos < limit) {
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    slots[s] = -1;
                }
            }
        };

        int32_t row_slots[2];
        if (num_iters > 0) {
            compute_slots_q4(0, row_slots);
            auto pref = prefetch_int4_half128<64>(k_head, row_slots, 0, tid);
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
            __syncthreads();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int iter_base = iter * 64;
            const bool unmasked = (iter < full_iters);
            const bool warp_active = my_dense && (iter_base < my_attend_len);

            auto pref = prefetch_int4_half128<64>(k_head, row_slots, 1, tid);
            float scores[4][4] = {};
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_kq_half128(scores[n], smem.kv[0], n * 16, q, 0, lane);
                }
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64>(v_head, row_slots, 0, tid);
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

            pref = prefetch_int4_half128<64>(v_head, row_slots, 1, tid);
            if (warp_active) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    mma_vp_half128(state.acc, smem.kv[0], n * 16, p_b[n], 0, lane);
                }
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots);
                pref = prefetch_int4_half128<64>(k_head, row_slots, 0, tid);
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
        }
    } else {
        const __half* k_head = static_cast<const __half*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
        const __half* v_head = static_cast<const __half*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * block_size * 256;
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
// Keeps bucket starts/counts in shared memory to avoid register pressure and stack spills.
__device__ __forceinline__ void repack_sparse_union_bk64(
    uint32_t* union_list,
    uint32_t* sorted,
    uint16_t (*warp_hist)[16],
    int* bucket_off,
    int* b_start,
    int* b_cnt,
    int u_total,
    int tid, int wid, int lane
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
        if (lane >= 5 && lane < 15) {
            b_start[lane - 5] = pref - total_b;
            b_cnt[lane - 5] = total_b;
        }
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

    // Buckets 5..10 (indices 0..5) contain complementary pairs; buckets 11..14 (indices 6..9) are private.
    // First give each warp one 16-key chunk of its own.
    const int s6 = b_start[6], s7 = b_start[7], s8 = b_start[8], s9 = b_start[9];
    const int rounds = min(min(b_cnt[6], b_cnt[7]), min(b_cnt[8], b_cnt[9])) >> 2;
    int dst = rounds * 16;
    for (int i = tid; i < dst; i += 128) {
        const int w = (i >> 2) & 3;
        const int s = (w == 0) ? s6 : ((w == 1) ? s7 : ((w == 2) ? s8 : s9));
        union_list[i] = sorted[s + (i >> 4) * 4 + (i & 3)];
    }
    __syncthreads();
    if (tid >= 6 && tid < 10) {
        b_start[tid] += rounds * 4;
        b_cnt[tid] -= rounds * 4;
    }
    __syncthreads();

    // Pair up private remainders, then complementary masks, eight pools per side (all 5 pairs disjoint).
    #pragma unroll
    for (int pair = 0; pair < 5; ++pair) {
        const int k = (6 + 2 * pair) % 10;
        const int n = min(b_cnt[k], b_cnt[k + 1]) & ~7;
        if (n > 0) {
            const int sa = b_start[k], sb = b_start[k + 1];
            for (int i = tid; i < n * 2; i += 128) {
                const int src = (i & 8) ? sb : sa;
                union_list[dst + i] = sorted[src + (i >> 4) * 8 + (i & 7)];
            }
            dst += 2 * n;
        }
    }
    __syncthreads();
    if (tid < 5) {
        const int k = (6 + 2 * tid) % 10;
        const int n = min(b_cnt[k], b_cnt[k + 1]) & ~7;
        b_start[k] += n;     b_cnt[k] -= n;
        b_start[k + 1] += n; b_cnt[k + 1] -= n;
    }
    __syncthreads();

    // Append widely shared pools and all unpaired remainders without padding.
    const int shared_n = bucket_off[5];
    for (int i = tid; i < shared_n; i += 128) union_list[dst + i] = sorted[i];
    dst += shared_n;
    for (int k = 0; k < 10; ++k) {
        const int c = b_cnt[k];
        if (c > 0) {
            const int s = b_start[k];
            for (int i = tid; i < c; i += 128) union_list[dst + i] = sorted[s + i];
            dst += c;
        }
    }
    __syncthreads();
#else
    (void)union_list; (void)sorted; (void)warp_hist; (void)bucket_off;
    (void)b_start; (void)b_cnt; (void)u_total; (void)tid; (void)wid; (void)lane;
#endif
}

// 4-token QSA sparse-union paged prefill attention for D=256, GQA-8, cr=4, block_topk<=512.
// Deduplicates selected QSA pools across 4 consecutive tokens in a 65536-pool (256K-token)
// 4-bit-nibble shared-memory window, deterministically repacks by visibility mask so shared,
// private, and complementary-pair pools execute in full 4-warp parallelism, and streams 64-key tiles.
// Grid: (num_tiles * num_groups), Block: 128, Shared memory: ~40 KiB.
template <bool Int4KV = false>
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
    int block_size, int max_blocks_per_seq, int block_topk
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_blocks; (void)sel_counts; (void)attn_out;
    (void)num_seqs; (void)num_heads; (void)num_kv_heads; (void)block_size;
    (void)max_blocks_per_seq; (void)block_topk;
    __trap();
    return;
#else
    constexpr int BK = 64;
    constexpr int POOLS_PER_ITER = 16;
    constexpr int CHUNKS = 4;
    constexpr int WIN_WORDS = 8192; // 32 KiB: 65536 pools x 4 bits (single window up to 256K)
    constexpr int WIN_POOLS = WIN_WORDS * 8;

    // Schedule longest (later-context) tiles first to minimize tail-wave imbalance without a
    // 65535 gridDim.y cap. Interleave head groups on the same tile when total KV stays within
    // L2 (~64-72 MiB) for sel_blocks/block_table reuse; finish one KV head group at a time at
    // longer contexts (e.g. 48K..256K FP16) so concurrent KV heads do not thrash L2.
    const uint32_t num_groups = static_cast<uint32_t>(num_heads >> 3);
    const uint32_t num_tiles = gridDim.x / num_groups;
    constexpr uint64_t INTERLEAVE_MAX_KV_TOKENS = Int4KV ? 262144ULL : 65536ULL;
    const bool interleave_groups = (num_seqs == 1) &&
        (static_cast<uint64_t>(context_lens[0]) * static_cast<uint64_t>(num_kv_heads) <= INTERLEAVE_MAX_KV_TOKENS);
    const int grp = static_cast<int>(interleave_groups ? (blockIdx.x % num_groups) : (blockIdx.x / num_tiles));
    const uint32_t tile_idx = num_tiles - 1u - (interleave_groups ? (blockIdx.x / num_groups) : (blockIdx.x % num_tiles));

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

    uint32_t q[16][2];
    if (my_sparse && my_attend_len > 0) {
        load_q_gqa8_b(q, q_buf + (static_cast<size_t>(my_tok) * num_heads + head_base) * 256, lane);
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int block_stride_slots = num_kv_heads * block_size;

    struct Shared {
        union {
            uint4 bitmap_v4[WIN_WORDS / 4]; // 32 KiB: 65536 pools x 4 bits
            uint32_t bitmap[WIN_WORDS];
            uint4 kv[2][BK][16];            // 32 KiB: double-buffered 64 x 128 fp16
            __half out[4][8][256];          // 16 KiB: output transpose staging
            struct {
                uint32_t sorted[2048];      // 8 KiB
                uint16_t warp_hist[4][16];  // 128 B
                int b_start[16];            // 64 B
                int b_cnt[16];              // 64 B
            } sort_buf;
        } work;
        uint32_t union_list[2048]; // 8 KiB: (pool_id << 4) | 4-bit token mask
        int warp_cnt[4];
        int bucket_off[16];
    };
    __shared__ Shared smem;

    OnlineSoftmaxD256Trans state;

    for (int w_base = 0; w_base < max_nb_q; w_base += WIN_POOLS) {
        const int w_len = min(WIN_POOLS, max_nb_q - w_base);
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
        if (u_total == 0) continue;

        repack_sparse_union_bk64(
            smem.union_list, smem.work.sort_buf.sorted, smem.work.sort_buf.warp_hist,
            smem.bucket_off, smem.work.sort_buf.b_start, smem.work.sort_buf.b_cnt,
            u_total, tid, wid, lane);

        const int num_iters = (u_total + POOLS_PER_ITER - 1) / POOLS_PER_ITER;
        const bool bs16 = (block_size == 16);

        auto warp_vis_mask = [&](int iter) -> uint32_t {
            int p_idx = iter * POOLS_PER_ITER + lane;
            bool vis = (lane < POOLS_PER_ITER) && (p_idx < u_total) &&
                       (((smem.union_list[p_idx] >> wid) & 1u) != 0u);
            return (my_sparse && my_n_sel > 0) ? __ballot_sync(0xffffffff, vis) : 0u;
        };

        if constexpr (Int4KV) {
            const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size;
            const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size;
            const int r0 = tid >> 2;
            const int p_off0 = r0 >> 2;
            const int tok_in_pool = r0 & 3;

            auto compute_union_slots_q4 = [&](int iter, int32_t slots[2], bool is_full) {
                const int p_base = iter * POOLS_PER_ITER + p_off0;
                if (is_full && bs16) {
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        int pool = w_base + static_cast<int>(smem.union_list[p_base + s * 8] >> 4);
                        int phys_blk = seq_blocks[pool >> 2];
                        slots[s] = phys_blk * block_stride_slots + ((pool & 3) << 2) + tok_in_pool;
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        int p_idx = p_base + s * 8;
                        if (p_idx < u_total) {
                            int kv_pos = (w_base + static_cast<int>(smem.union_list[p_idx] >> 4)) * 4 + tok_in_pool;
                            int phys_blk = bs16 ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                            int blk_off = bs16 ? (kv_pos & 15) : (kv_pos % block_size);
                            slots[s] = phys_blk * block_stride_slots + blk_off;
                        } else {
                            slots[s] = -1;
                        }
                    }
                }
            };

            int32_t row_slots[2];
            compute_union_slots_q4(0, row_slots, POOLS_PER_ITER <= u_total);
            auto pref0 = prefetch_int4_half128<BK>(k_head, row_slots, 0, tid);
            dequant_store_int4_half128<BK>(smem.work.kv[0], pref0, tid);
            __syncthreads();

            for (int iter = 0; iter < num_iters; ++iter) {
                const uint32_t vm = warp_vis_mask(iter);

                auto pref = prefetch_int4_half128<BK>(k_head, row_slots, 1, tid);
                float scores[CHUNKS][4] = {};
                mma_kq_bk64_sparse(scores, smem.work.kv[0], q, 0, lane, vm);
                dequant_store_int4_half128<BK>(smem.work.kv[1], pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK>(v_head, row_slots, 0, tid);
                uint32_t p_b[CHUNKS][2];
                mma_kq_bk64_sparse(scores, smem.work.kv[1], q, 8, lane, vm);
                if (vm == 0xFFFFu) {
                    state.template update<CHUNKS>(scores, p_b, lane, [](int) { return true; });
                } else if (vm) {
                    state.template update_masked<CHUNKS>(scores, p_b, lane, vm);
                }
                dequant_store_int4_half128<BK>(smem.work.kv[0], pref, tid);
                __syncthreads();

                pref = prefetch_int4_half128<BK>(v_head, row_slots, 1, tid);
                mma_vp_bk64_sparse(state.acc, smem.work.kv[0], p_b, 0, lane, vm);
                dequant_store_int4_half128<BK>(smem.work.kv[1], pref, tid);
                __syncthreads();

                if (iter + 1 < num_iters) {
                    compute_union_slots_q4(iter + 1, row_slots, (iter + 2) * POOLS_PER_ITER <= u_total);
                    pref = prefetch_int4_half128<BK>(k_head, row_slots, 0, tid);
                }
                mma_vp_bk64_sparse(state.acc, smem.work.kv[1], p_b, 8, lane, vm);
                if (iter + 1 < num_iters) {
                    dequant_store_int4_half128<BK>(smem.work.kv[0], pref, tid);
                    __syncthreads();
                }
            }
        } else {
            const __half* k_head = static_cast<const __half*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const __half* v_head = static_cast<const __half*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const int r_sub = tid >> 4;
            const int c_col = tid & 15;
            const int swiz_c = c_col ^ (r_sub & 7);
            const int p_off0 = r_sub >> 2;
            const int tok_in_pool = r_sub & 3;
            const uint4* k_lo_base = reinterpret_cast<const uint4*>(k_head) + c_col;
            const uint4* k_hi_base = reinterpret_cast<const uint4*>(k_head + 128) + c_col;
            const uint4* v_lo_base = reinterpret_cast<const uint4*>(v_head) + c_col;
            const uint4* v_hi_base = reinterpret_cast<const uint4*>(v_head + 128) + c_col;

            auto compute_union_slots = [&](int iter, int32_t slots[8], bool is_full) {
                const int p_base = iter * POOLS_PER_ITER + p_off0;
                if (is_full && bs16) {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int pool = w_base + static_cast<int>(smem.union_list[p_base + s * 2] >> 4);
                        int phys_blk = seq_blocks[pool >> 2];
                        slots[s] = phys_blk * block_stride_slots + ((pool & 3) << 2) + tok_in_pool;
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int p_idx = p_base + s * 2;
                        if (p_idx < u_total) {
                            int kv_pos = (w_base + static_cast<int>(smem.union_list[p_idx] >> 4)) * 4 + tok_in_pool;
                            int phys_blk = bs16 ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                            int blk_off = bs16 ? (kv_pos & 15) : (kv_pos % block_size);
                            slots[s] = phys_blk * block_stride_slots + blk_off;
                        } else {
                            slots[s] = -1;
                        }
                    }
                }
            };

            auto load_union_half128 = [&](uint4 (*dst)[16], const uint4* src_base, const int32_t* slots, bool is_full) {
                if (is_full) {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        cp_async_cg_16(&dst[s * 8 + r_sub][swiz_c], src_base + static_cast<size_t>(slots[s]) * 32);
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < 8; ++s) {
                        int32_t slot = slots[s];
                        if (slot >= 0) {
                            cp_async_cg_16(&dst[s * 8 + r_sub][swiz_c], src_base + static_cast<size_t>(slot) * 32);
                        } else {
                            cp_async_cg_z_16(&dst[s * 8 + r_sub][swiz_c], src_base, 0);
                        }
                    }
                }
            };

            int32_t row_slots[8];
            const bool iter0_full = (POOLS_PER_ITER <= u_total);
            compute_union_slots(0, row_slots, iter0_full);
            load_union_half128(smem.work.kv[0], k_lo_base, row_slots, iter0_full);
            cp_async_commit();

            for (int iter = 0; iter < num_iters; ++iter) {
                const bool is_full = ((iter + 1) * POOLS_PER_ITER <= u_total);
                const uint32_t vm = warp_vis_mask(iter);

                load_union_half128(smem.work.kv[1], k_hi_base, row_slots, is_full);
                cp_async_commit();
                cp_async_wait<1>();
                __syncthreads();

                float scores[CHUNKS][4] = {};
                mma_kq_bk64_sparse(scores, smem.work.kv[0], q, 0, lane, vm);

                cp_async_wait<0>();
                __syncthreads();

                load_union_half128(smem.work.kv[0], v_lo_base, row_slots, is_full);
                cp_async_commit();

                uint32_t p_b[CHUNKS][2];
                mma_kq_bk64_sparse(scores, smem.work.kv[1], q, 8, lane, vm);
                if (vm == 0xFFFFu) {
                    state.template update<CHUNKS>(scores, p_b, lane, [](int) { return true; });
                } else if (vm) {
                    state.template update_masked<CHUNKS>(scores, p_b, lane, vm);
                }

                cp_async_wait<0>();
                __syncthreads();

                load_union_half128(smem.work.kv[1], v_hi_base, row_slots, is_full);
                cp_async_commit();

                mma_vp_bk64_sparse(state.acc, smem.work.kv[0], p_b, 0, lane, vm);

                cp_async_wait<0>();
                __syncthreads();

                if (iter + 1 < num_iters) {
                    const bool next_full = ((iter + 2) * POOLS_PER_ITER <= u_total);
                    compute_union_slots(iter + 1, row_slots, next_full);
                    load_union_half128(smem.work.kv[0], k_lo_base, row_slots, next_full);
                    cp_async_commit();
                }

                mma_vp_bk64_sparse(state.acc, smem.work.kv[1], p_b, 8, lane, vm);

                if (iter + 1 < num_iters) __syncthreads();
            }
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
            const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size;
            const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size;
            const int r0 = tid >> 2;
            int32_t row_slots[1];
            if (r0 < tail_span) {
                int kv_pos = tail_base + r0;
                int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                row_slots[0] = phys_blk * block_stride_slots + blk_off;
            } else {
                row_slots[0] = -1;
            }

            auto pref = prefetch_int4_half128<32>(k_head, row_slots, 0, tid);
            dequant_store_int4_half128<32>(smem.work.kv[0], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32>(k_head, row_slots, 1, tid);
            float scores[1][4] = {};
            if (my_has_tail) mma_kq_half128(scores[0], smem.work.kv[0], 0, q, 0, lane);
            dequant_store_int4_half128<32>(smem.work.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<32>(v_head, row_slots, 0, tid);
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

            pref = prefetch_int4_half128<32>(v_head, row_slots, 1, tid);
            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[0], 0, p_b[0], 0, lane);
            dequant_store_int4_half128<32>(smem.work.kv[1], pref, tid);
            __syncthreads();

            if (my_has_tail) mma_vp_half128(state.acc, smem.work.kv[1], 0, p_b[0], 8, lane);
            __syncthreads();
        } else {
            const __half* k_head = static_cast<const __half*>(k_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const __half* v_head = static_cast<const __half*>(v_cache_raw) +
                static_cast<size_t>(kv_head) * block_size * 256;
            const int r_sub = tid >> 4;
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
template <bool Int4KV = false>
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
    int block_size, int max_blocks_per_seq, int cr, int block_topk
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)q_buf; (void)k_cache_raw; (void)v_cache_raw; (void)query_starts; (void)context_lens;
    (void)block_tables; (void)sel_blocks; (void)sel_counts; (void)attn_out;
    (void)num_seqs; (void)num_heads; (void)num_kv_heads; (void)block_size;
    (void)max_blocks_per_seq; (void)cr; (void)block_topk;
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

    uint32_t q[16][2];
    if (total_toks > 0) {
        load_q_gqa8_b(q, q_buf + (static_cast<size_t>(t) * num_heads + head_base) * 256, lane);
    }

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(seq) * max_blocks_per_seq;
    const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
    const int block_stride_slots = num_kv_heads * block_size;

    union Smem {
        uint4 kv[2][64][16];      // 32 KiB
        float merge[4][8][256];   // 32 KiB
    };
    __shared__ Smem smem;
    __shared__ float s_max[4][8];
    __shared__ float s_sum[4][8];

    OnlineSoftmaxD256Trans state;

    if constexpr (Int4KV) {
        const auto* k_head = static_cast<const qwen4_kv::QuantTileD256*>(k_cache_raw) +
            static_cast<size_t>(kv_head) * block_size;
        const auto* v_head = static_cast<const qwen4_kv::QuantTileD256*>(v_cache_raw) +
            static_cast<size_t>(kv_head) * block_size;
        const int r0 = tid >> 2;

        auto compute_slots_q4 = [&](int iter, int32_t slots[2]) {
            const int iter_base = iter * 64;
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
                    int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                    int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                    slots[s] = phys_blk * block_stride_slots + blk_off;
                } else {
                    slots[s] = -1;
                }
            }
        };

        int32_t row_slots[2];
        if (num_iters > 0) {
            compute_slots_q4(0, row_slots);
            auto pref = prefetch_int4_half128<64>(k_head, row_slots, 0, tid);
            dequant_store_int4_half128<64>(smem.kv[0], pref, tid);
            __syncthreads();
        }

        for (int iter = 0; iter < num_iters; ++iter) {
            const int warp_k_base = iter * 64 + wid * 16;
            const bool warp_active = (warp_k_base < total_toks);
            const bool warp_full = (warp_k_base + 16 <= total_toks);

            auto pref = prefetch_int4_half128<64>(k_head, row_slots, 1, tid);
            float scores[1][4] = {};
            if (warp_active) {
                mma_kq_half128(scores[0], smem.kv[0], wid * 16, q, 0, lane);
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            pref = prefetch_int4_half128<64>(v_head, row_slots, 0, tid);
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

            pref = prefetch_int4_half128<64>(v_head, row_slots, 1, tid);
            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[0], wid * 16, p_b[0], 0, lane);
            }
            dequant_store_int4_half128<64>(smem.kv[1], pref, tid);
            __syncthreads();

            if (iter + 1 < num_iters) {
                compute_slots_q4(iter + 1, row_slots);
                pref = prefetch_int4_half128<64>(k_head, row_slots, 0, tid);
            }
            if (warp_active) {
                mma_vp_half128(state.acc, smem.kv[1], wid * 16, p_b[0], 8, lane);
            }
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
        const int r_sub = tid >> 4;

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

            if (iter + 1 < num_iters) __syncthreads();
        }
    }

    __syncthreads();

    {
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
        Half8 out_pack;
        const int d_base = lane * 8;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v0 = 0.0f, v1 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                v0 += smem.merge[w][h][d_base + 2 * k] * wt[w];
                v1 += smem.merge[w][h][d_base + 2 * k + 1] * wt[w];
            }
            float r0 = v0 * inv_sum;
            float r1 = v1 * inv_sum;
            if constexpr (Int4KV) {
                r0 = fminf(fmaxf(r0, -65504.0f), 65504.0f);
                r1 = fminf(fmaxf(r1, -65504.0f), 65504.0f);
            }
            out_pack.v[k] = __floats2half2_rn(r0, r1);
        }
        reinterpret_cast<Half8*>(out_tok + h * 256)[lane] = out_pack;
    }
#endif
}

template <bool Int4KV>
inline cudaError_t query_tc_prefill_supported(bool& supported) noexcept {
    supported = false;
    cudaFuncAttributes attr_d{}, attr_u{}, attr_s{};
    cudaError_t err = cudaFuncGetAttributes(&attr_d, qwen4_prefill_d256_gqa8_dense_kernel<false, Int4KV>);
    if (err != cudaSuccess) return err;
    err = cudaFuncGetAttributes(&attr_u, qwen4_prefill_d256_gqa8_sparse_union_kernel<Int4KV>);
    if (err != cudaSuccess) return err;
    err = cudaFuncGetAttributes(&attr_s, qwen4_prefill_d256_gqa8_sparse_kernel<Int4KV>);
    if (err != cudaSuccess) return err;
    auto ok_fn = [](const cudaFuncAttributes& a) {
        return (a.ptxVersion >= 80) || (a.ptxVersion == 0 && a.binaryVersion >= 80);
    };
    supported = ok_fn(attr_d) && ok_fn(attr_u) && ok_fn(attr_s);
    return cudaSuccess;
}

template <bool Int4KV>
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
    int cr, int block_topk, bool use_qsa_sparse
) noexcept {
    if (T <= 0 || num_seqs <= 0 || num_heads <= 0 || num_kv_heads <= 0) return cudaSuccess;
    const int num_groups = num_heads / 8;
    const size_t tiles_sz = (static_cast<size_t>(T) + static_cast<size_t>(num_seqs) * 3) / 4;
    const uint32_t tiles = static_cast<uint32_t>(tiles_sz);

    if (!use_qsa_sparse) {
        qwen4_prefill_d256_gqa8_dense_kernel<false, Int4KV><<<dim3(tiles, num_groups), 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            nullptr, attn_out, num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq);
        return cudaGetLastError();
    }

    qwen4_prefill_d256_gqa8_dense_kernel<true, Int4KV><<<dim3(tiles, num_groups), 128, 0, stream>>>(
        q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
        sel_counts, attn_out, num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    // 4-token union requires cr == 4 and block_topk <= 512 (so 4 * block_topk <= 2048 union entries)
    // and benefits when sequences average >= 2 tokens per sequence.
    if (cr == 4 && block_topk <= 512 && T >= num_seqs * 2) {
        const size_t total_blocks_sz = tiles_sz * static_cast<size_t>(num_groups);
        if (total_blocks_sz > 0x7FFFFFFFu) return cudaErrorInvalidConfiguration;
        const uint32_t total_blocks = static_cast<uint32_t>(total_blocks_sz);
        qwen4_prefill_d256_gqa8_sparse_union_kernel<Int4KV><<<total_blocks, 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out,
            num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq, block_topk);
    } else {
        qwen4_prefill_d256_gqa8_sparse_kernel<Int4KV><<<dim3(T, num_groups), 128, 0, stream>>>(
            q_buf, k_cache, v_cache, query_starts, context_lens, block_tables,
            sel_blocks, sel_counts, attn_out,
            num_seqs, num_heads, num_kv_heads, block_size, max_blocks_per_seq, cr, block_topk);
    }
    return cudaGetLastError();
}

} // namespace qwen4_attn
