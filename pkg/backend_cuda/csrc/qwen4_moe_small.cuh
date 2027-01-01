#pragma once

#include <type_traits>
#include "qwen4_moe_common.cuh"

// Fused small-batch EXL3 routed-expert kernels for Qwen4 MoE (T=1 and T=2..8),
// supporting uniform 2.0..4.0-bit (Rate2=4..8) mul1 (Book=2) weights.
// Preserves the exact bit-for-bit split-K and weighted reduction order across
// T=1..8 while accelerating trellis streaming with 128-bit coalesced loads /
// cp.async, inline warp-level expert grouping, and 128- or 256-thread tiles.

namespace qwen4 {

constexpr int MOE_SMALL_MAX_T = 8;
constexpr int MOE_SMALL_MAX_K = 16;
constexpr int MOE_SMALL_MAX_M = MOE_SMALL_MAX_T * MOE_SMALL_MAX_K;
constexpr int MOE_SMALL_MAX_I = 512;
static_assert(MOE_SMALL_MAX_T <= 8 && MOE_SMALL_MAX_M <= 128, "One MMA tile with 7-bit item indices");

struct MoeSmallScratch {
    DeviceBuf gu_counters;   // [MOE_SMALL_MAX_M * (MOE_I / 128)] int32 (self-reset to 0 by last CTA)
    DeviceBuf down_counters; // [H / 128] int32 (self-reset to 0 by last CTA)

    bool ensure(size_t K, size_t H, size_t MOE_I, cudaStream_t stream) {
        if (K == 0 || H < 128 || MOE_I < 128) return false;
        const size_t gu_cnt_bytes = static_cast<size_t>(MOE_SMALL_MAX_M) * (MOE_I / 128) * sizeof(int32_t);
        const size_t down_cnt_bytes = (H / 128) * sizeof(int32_t);

        bool moved = false;
        if (gu_counters.ensure(gu_cnt_bytes)) {
            check_cuda(cudaMemsetAsync(gu_counters.ptr, 0, gu_counters.bytes, stream),
                       "zero moe small gu_counters");
            moved = true;
        }
        if (down_counters.ensure(down_cnt_bytes)) {
            check_cuda(cudaMemsetAsync(down_counters.ptr, 0, down_counters.bytes, stream),
                       "zero moe small down_counters");
            moved = true;
        }
        return moved;
    }
};

#if defined(__HIP_PLATFORM_AMD__)
template<int Rate2>
__device__ __forceinline__ void moe_small_decode_mul1_wmma(
    uint32_t word, int lane, amd_wmma::F16x16 a, amd_wmma::F32x8& sum
) {
    constexpr int ps = (Rate2 + 1) / 2;
    uint32_t p[4];
    exl3::mul1_sub4_warp_windows<Rate2>(word, lane, p);
    const uint32_t b0 = exl3::decode_pair_mul1(p[0], ps);
    const uint32_t b1 = exl3::decode_pair_mul1(p[1], ps);
    const uint32_t b2 = exl3::decode_pair_mul1(p[2], ps);
    const uint32_t b3 = exl3::decode_pair_mul1(p[3], ps);
    const amd_wmma::F16x16 b_frag = amd_wmma::pack_mul1_b16(b0, b1, b2, b3, lane);
    sum = amd_wmma::mma_exact(a, b_frag, sum);
}
#else
template<int Rate2>
__device__ __forceinline__ void moe_small_decode_mul1_mma(
    uint32_t word, int lane, const uint32_t (&a)[4], float (&sum0)[4], float (&sum1)[4]
) {
    constexpr int ps = (Rate2 + 1) / 2;
    uint32_t p[4];
    exl3::mul1_sub4_warp_windows<Rate2>(word, lane, p);
    const uint32_t b0 = exl3::decode_pair_mul1(p[0], ps);
    const uint32_t b1 = exl3::decode_pair_mul1(p[1], ps);
    mma_m16n8k16<fp16>(sum0, a, b0, b1);
    const uint32_t b2 = exl3::decode_pair_mul1(p[2], ps);
    const uint32_t b3 = exl3::decode_pair_mul1(p[3], ps);
    mma_m16n8k16<fp16>(sum1, a, b2, b3);
}
#endif

template<int CHUNK_K, int NT_STEP>
__device__ __forceinline__ void moe_small_cp_async_chunk(
    uint32_t (&dst)[CHUNK_K][NT_STEP],
    const uint4* base_u4,
    size_t k_stride_u4,
    int chunk_idx,
    int lane,
    uint64_t l2_pol
) {
    constexpr int vectors = NT_STEP / 4;
    constexpr int total_vectors = vectors * CHUNK_K;
    static_assert(NT_STEP % 4 == 0 && total_vectors <= 32);
    if (total_vectors == 32 || lane < total_vectors) {
        const int dk = (CHUNK_K == 2 && lane >= vectors) ? 1 : 0;
        const int i = lane - dk * vectors;
        moe_small_cp_async_cg_16_evict(&dst[dk][i * 4],
            base_u4 + static_cast<size_t>(chunk_idx * CHUNK_K + dk) * k_stride_u4 + i, l2_pol);
    }
    cp_async_commit();
}

#if defined(__HIP_PLATFORM_AMD__)
// Overlap next-chunk global loads in registers with native wave32 WMMA on the
// single-stage LDS weight buffer (HIP has no hardware async global->LDS copy).
template<int Rate2, int WARPS, int CHUNK_K, int WORDS, int NT, typename Input>
__device__ __forceinline__ void moe_small_product(
    uint32_t (&weights)[1][WARPS][CHUNK_K][WORDS], const uint4* base_u4,
    size_t k_stride_u4, int num_chunks, uint64_t l2_pol, Input input,
    amd_wmma::F32x8 (&sum)[NT]
) {
    (void)l2_pol;
    constexpr int step = 4 * Rate2;
    constexpr int vectors = WORDS / 4;
    constexpr int total_vectors = vectors * CHUNK_K;
    static_assert(WORDS == NT * step);
    static_assert(WORDS % 4 == 0 && total_vectors <= 32);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_idx = exl3::mul1_sub4_word<Rate2>(lane);
    const bool ld_active = (total_vectors == 32) || (lane < total_vectors);
    const int dk_ld = (CHUNK_K == 2 && lane >= vectors) ? 1 : 0;
    const int i_ld = lane - dk_ld * vectors;
    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        uint4 v_nxt;
        if (c + 1 < num_chunks && ld_active) {
            v_nxt = ld_global_cs_u4(
                base_u4 + static_cast<size_t>((c + 1) * CHUNK_K + dk_ld) * k_stride_u4 + i_ld);
        }
        #pragma unroll
        for (int dk = 0; dk < CHUNK_K; ++dk) {
            const int i = c * CHUNK_K + dk;
            const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(input(i));
            uint32_t wv[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                wv[n] = weights[0][warp_id][dk][n * step + w_idx];
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                moe_small_decode_mul1_wmma<Rate2>(wv[n], lane, a, sum[n]);
            }
        }
        if (c + 1 < num_chunks) {
            __syncwarp();
            if (ld_active) {
                *reinterpret_cast<uint4*>(&weights[0][warp_id][dk_ld][i_ld * 4]) = v_nxt;
            }
            __syncwarp();
        }
    }
}
#else
// Each warp overlaps one or two K tiles with the previous chunk's MMA.
// The first chunk is committed before the CTA stages activations.
template<int Rate2, int WARPS, int CHUNK_K, int WORDS, int NT, typename Input>
__device__ __forceinline__ void moe_small_product(
    uint32_t (&weights)[2][WARPS][CHUNK_K][WORDS], const uint4* base_u4,
    size_t k_stride_u4, int num_chunks, uint64_t l2_pol, Input input,
    float (&sum)[NT][2][4]
) {
    constexpr int step = 4 * Rate2;
    static_assert(WORDS == NT * step);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int w_idx = exl3::mul1_sub4_word<Rate2>(lane);
    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < num_chunks) {
            moe_small_cp_async_chunk<CHUNK_K>(weights[nxt][warp_id], base_u4, k_stride_u4, c + 1, lane, l2_pol);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        #pragma unroll
        for (int dk = 0; dk < CHUNK_K; ++dk) {
            const int i = c * CHUNK_K + dk;
            const auto* p = reinterpret_cast<const uint32_t*>(input(i));
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            uint32_t wv[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                wv[n] = weights[cur][warp_id][dk][n * step + w_idx];
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                moe_small_decode_mul1_mma<Rate2>(wv[n], lane, a, sum[n][0], sum[n][1]);
            }
        }
        if (c + 2 < num_chunks) __syncwarp();
    }
}
#endif

template<int BATCH = 4>
__device__ __forceinline__ void moe_small_reduce_gu_partials(
    const float* m_base, int sp, float (&vg)[4], float (&vu)[4]
) {
    if (sp == 8) {
        #pragma unroll
        for (int b = 0; b < 8; b += BATCH) {
            float4 pg[BATCH], pu[BATCH];
            #pragma unroll
            for (int i = 0; i < BATCH; ++i) {
                pg[i] = moe_small_ldcg_f4(m_base + static_cast<size_t>(b + i) * 256);
                pu[i] = moe_small_ldcg_f4(m_base + static_cast<size_t>(b + i) * 256 + 128);
            }
            #pragma unroll
            for (int i = 0; i < BATCH; ++i) {
                vg[0] += pg[i].x; vg[1] += pg[i].y; vg[2] += pg[i].z; vg[3] += pg[i].w;
                vu[0] += pu[i].x; vu[1] += pu[i].y; vu[2] += pu[i].z; vu[3] += pu[i].w;
            }
        }
    } else {
        for (int s = 0; s < sp; ++s) {
            const float4 pg = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256);
            const float4 pu = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256 + 128);
            vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
            vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
        }
    }
}

__device__ __forceinline__ float4 moe_small_reduce_down_row(
    const float* down_out, const float* wt, int t, int K, int outputs, int out_col
) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (K == 8) {
        float ws[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) ws[k] = wt[k];
        const float* rb = down_out + static_cast<size_t>(t) * 8 * outputs + out_col;
        float4 vals[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[k] = moe_small_ldcg_f4(rb + static_cast<size_t>(k) * outputs);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc.x += ws[k] * vals[k].x;
            acc.y += ws[k] * vals[k].y;
            acc.z += ws[k] * vals[k].z;
            acc.w += ws[k] * vals[k].w;
        }
    } else {
        for (int k = 0; k < K; ++k) {
            float w = wt[k];
            float4 val = moe_small_ldcg_f4(down_out + (static_cast<size_t>(t) * K + k) * outputs + out_col);
            acc.x += w * val.x;
            acc.y += w * val.y;
            acc.z += w * val.z;
            acc.w += w * val.w;
        }
    }
    return acc;
}

template<int Rate2>
__device__ __forceinline__ void moe_small_decode_shfl(uint32_t word, int lane, uint32_t (&b)[4]) {
    exl3::decode_mul1_sub4_contig<Rate2>(word, lane, b);
}

template<int Rate2>
__device__ __forceinline__ void moe_small_decode_smem(const uint32_t* tile, int lane, uint32_t (&b)[4]) {
    exl3::decode_mul1_sub4_warp<Rate2>(tile[exl3::mul1_sub4_word<Rate2>(lane)], lane, b);
}

__device__ __forceinline__ void moe_small_xform128(
    const fp16* __restrict__ x_row,
    const fp16* __restrict__ suh_k,
    fp16* dst,
    int lane
) {
    auto a = *reinterpret_cast<const exl3::Pack<fp16>*>(x_row + lane * 4);
    auto w = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_k + lane * 4);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], w.v[j]));
    exl3::had128(v, lane);
    exl3::Pack<fp16> res;
    #pragma unroll
    for (int j = 0; j < 4; ++j) res.v[j] = __float2half(v[j]);
    *reinterpret_cast<exl3::Pack<fp16>*>(dst + lane * 4) = res;
}

__device__ __forceinline__ exl3::Pack<fp16> moe_small_gate_product(
    float (&vg)[4], float (&vu)[4], exl3::Pack<fp16> sg,
    exl3::Pack<fp16> su, exl3::Pack<fp16> sd, int lane
) {
    exl3::had128(vg, lane);
    exl3::had128(vu, lane);
    float vd[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float gv = vg[i] * __half2float(sg.v[i]);
        float uv = vu[i] * __half2float(su.v[i]);
        fp16 a = __float2half((gv / (1.0f + expf(-gv))) * uv);
        vd[i] = __half2float(__hmul(a, sd.v[i]));
    }
    exl3::had128(vd, lane);
    exl3::Pack<fp16> res;
    #pragma unroll
    for (int i = 0; i < 4; ++i) res.v[i] = __float2half(vd[i]);
    return res;
}

// Inline on-device expert grouping for M <= MOE_SMALL_MAX_M.
// GROUP_MODE == 0: zero-barrier warp ballot for M <= 32 (T=2..4, K=8).
// GROUP_MODE == 1: zero-barrier 2-chunk warp ballot for 33 <= M <= 64 (T=5..8, K=8).
// GROUP_MODE == 2: shared-memory fallback for M > 64.
// Split repeated experts into groups of at most MAX_CNT items.
struct MoeSmallGroupSmem {
    int32_t exp[MOE_SMALL_MAX_M];
    int32_t occ[MOE_SMALL_MAX_M];
    int32_t head[MOE_SMALL_MAX_M];
    int32_t meta[4]; // [0]=e, [1]=cnt, [2]=total_groups
    uint64_t pk;
};

template<int GROUP_MODE, int MAX_CNT = MOE_SMALL_MAX_T>
__device__ __forceinline__ bool moe_small_inline_group(
    const int32_t* __restrict__ topk_idx,
    int M, int g, int tid, int lane,
    MoeSmallGroupSmem* gs,
    int& out_e, int& out_cnt, uint64_t& out_items_pk, int& out_total_groups
) {
    if constexpr (GROUP_MODE < 2) {
        return moe_small_group_warp<GROUP_MODE, MAX_CNT>(
            topk_idx, M, g, lane, out_e, out_cnt, out_items_pk, out_total_groups);
    } else {
        if (tid < M) gs->exp[tid] = topk_idx[tid];
        __syncthreads();
        if (tid < M) {
            const int e = gs->exp[tid];
            int occ = 0;
            for (int j = 0; j < tid; ++j) {
                if (gs->exp[j] == e) ++occ;
            }
            gs->occ[tid] = occ;
            gs->head[tid] = ((occ % MAX_CNT) == 0) ? 1 : 0;
        }
        __syncthreads();
        if (tid == 0) {
            int total = 0;
            int head_idx = -1;
            for (int j = 0; j < M; ++j) {
                if (gs->head[j]) {
                    if (total == g) head_idx = j;
                    ++total;
                }
            }
            gs->meta[2] = total;
            if (head_idx >= 0) {
                const int e = gs->exp[head_idx];
                const int base_occ = gs->occ[head_idx];
                int cnt = 0;
                uint64_t pk = 0ull;
                for (int j = head_idx; j < M && cnt < MAX_CNT; ++j) {
                    if (gs->exp[j] == e && gs->occ[j] >= base_occ && gs->occ[j] < base_occ + MAX_CNT) {
                        pk |= (static_cast<uint64_t>(j) << (cnt * 7));
                        ++cnt;
                    }
                }
                gs->meta[0] = e;
                gs->meta[1] = cnt;
                gs->pk = pk;
            }
        }
        __syncthreads();
        out_total_groups = gs->meta[2];
        if (g >= out_total_groups) return false;
        out_e = gs->meta[0];
        out_cnt = gs->meta[1];
        out_items_pk = gs->pk;
        return true;
    }
}

// ============================================================================
// T = 1 Fused Two-Kernel Routed Expert Path
// ============================================================================

// Kernel 1 (T=1): Overlapped trellis prefetch + inline input Hadamard + paired
// Gate/Up split-K + last-CTA ordered partial reduction + Hadamard + svh +
// SiLU*mul + Down input Hadamard.
// grid = (sp_gu, MOE_I / 128, K), block = 256 (4 Gate warps + 4 Up warps, NT=2).
template<int Rate2>
__global__ __launch_bounds__(256, 4)
void moe_small_t1_gate_up_kernel(
    const fp16* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ tr_g,
    const fp16* const* __restrict__ suh_g,
    const fp16* const* __restrict__ svh_g,
    const uint32_t* const* __restrict__ tr_u,
    const fp16* const* __restrict__ suh_u,
    const fp16* const* __restrict__ svh_u,
    const fp16* const* __restrict__ suh_d,
    float* __restrict__ partial,
    fp16* __restrict__ x_rot_d,
    int32_t* __restrict__ counters,
    int inputs, int outputs
) {
    constexpr int WN = 4;
    constexpr int TOTAL_W = 8;
    constexpr int NT = 2;
    constexpr int step = 4 * Rate2;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int sp_id = blockIdx.x;
    const int sp = gridDim.x;
    const int g128 = blockIdx.y;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const int n128 = outputs >> 7;
    const int k_slot = blockIdx.z;
    const int e = topk_idx[k_slot];

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * sp_id) / sp;
    const int k_last = (num_k128 * (sp_id + 1)) / sp;

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int W_STAGES = 1;
#else
    constexpr int W_STAGES = 2;
#endif
    alignas(16) __shared__ fp16 s_x[2][2][128];
    alignas(16) __shared__ uint32_t s_w[W_STAGES][TOTAL_W][2][NT * step];
#if defined(__HIP_PLATFORM_AMD__)
    amd_wmma::F32x8 sum[NT] = {};
#else
    float sum[NT][2][4] = {};
#endif

    if (k_last - k_first == 2) {
        constexpr int CHUNK_K = 2;
        const int k0 = k_first * 8;
        const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
        const uint4* base_u4 = reinterpret_cast<const uint4*>(
            trellis + (static_cast<size_t>(k0) * cols + first_col) * step);
        const uint64_t l2_pol = moe_small_l2_evict_first();

        moe_small_cp_async_chunk<CHUNK_K>(s_w[0][warp_id], base_u4, k_stride_u4, 0, lane, l2_pol);
        if (warp_id < 4) {
            const int slot = warp_id & 1;
            const int p_up = warp_id >> 1;
            const int k128 = k_first + slot;
            moe_small_xform128(x + k128 * 128, (p_up ? suhu : suhg) + k128 * 128, s_x[slot][p_up], lane);
        }
        __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
        moe_small_product<Rate2>(s_w, base_u4, k_stride_u4, 16 / CHUNK_K, l2_pol,
            [&](int i) { return s_x[i >> 3][is_up] + (i & 7) * 16; }, sum);
#else
        moe_small_product<Rate2>(s_w, base_u4, k_stride_u4, 16 / CHUNK_K, l2_pol,
            [&](int i) { return s_x[i >> 3][is_up] + (i & 7) * 16 + col; }, sum);
#endif
    } else {
        const size_t k_stride = static_cast<size_t>(cols) * step;
        #pragma unroll 1
        for (int k128 = k_first; k128 < k_last; ++k128) {
            const int slot = (k128 - k_first) & 1;
            const int k0 = k128 * 8;
            const uint32_t* t_ptr = trellis + (static_cast<size_t>(k0) * cols + first_col) * step + lane;
            uint32_t w0 = (Rate2 == 8 || lane < step) ? __ldcs(t_ptr) : 0u;
            uint32_t w1 = (Rate2 == 8 || lane < step) ? __ldcs(t_ptr + step) : 0u;
            if (warp_id == 0) moe_small_xform128(x + k128 * 128, suhg + k128 * 128, s_x[slot][0], lane);
            else if (warp_id == 1) moe_small_xform128(x + k128 * 128, suhu + k128 * 128, s_x[slot][1], lane);
            __syncthreads();

            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint32_t n0 = 0u, n1 = 0u;
                if (j + 1 < 8 && (Rate2 == 8 || lane < step)) {
                    n0 = __ldcs(t_ptr + static_cast<size_t>(j + 1) * k_stride);
                    n1 = __ldcs(t_ptr + static_cast<size_t>(j + 1) * k_stride + step);
                }
#if defined(__HIP_PLATFORM_AMD__)
                const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(s_x[slot][is_up] + j * 16);
                uint32_t b[4];
                moe_small_decode_shfl<Rate2>(w0, lane, b);
                sum[0] = amd_wmma::mma_exact(a, amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane), sum[0]);
                moe_small_decode_shfl<Rate2>(w1, lane, b);
                sum[1] = amd_wmma::mma_exact(a, amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane), sum[1]);
#else
                const auto* p = reinterpret_cast<const uint32_t*>(s_x[slot][is_up] + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                uint32_t b[4];
                moe_small_decode_shfl<Rate2>(w0, lane, b);
                mma_m16n8k16<fp16>(sum[0][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[0][1], a, b[2], b[3]);
                moe_small_decode_shfl<Rate2>(w1, lane, b);
                mma_m16n8k16<fp16>(sum[1][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[1][1], a, b[2], b[3]);
#endif
                if (j + 1 < 8) {
                    w0 = n0;
                    w1 = n1;
                }
            }
        }
    }

    const int grp_idx = k_slot * n128 + g128;
    float* grp_base = partial + static_cast<size_t>(grp_idx) * sp * 256;
#if defined(__HIP_PLATFORM_AMD__)
    if (lane < 16) {
        float* dst = grp_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn * NT * 16 + amd_wmma::acc_col(lane);
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            dst[n * 16] = sum[n][0];
        }
    }
#else
    if (lane < 4) {
        float* dst = grp_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
#endif
    __syncthreads();

    if (warp_id == 0) {
        int is_last = 0;
        if (lane == 0) {
            is_last = (moe_small_atomic_inc_acq_rel(&counters[grp_idx]) + 1 == sp);
            if (is_last) counters[grp_idx] = 0;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        __syncwarp();
        if (is_last) {
            const int out_col = g128 * 128 + lane * 4;
            auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
            auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
            auto sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);
            float vg[4] = {}, vu[4] = {};
            moe_small_reduce_gu_partials<4>(grp_base + lane * 4, sp, vg, vu);
            *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(k_slot) * outputs + out_col) =
                moe_small_gate_product(vg, vu, sg, su, sd, lane);
        }
    }
}

// Kernel 2 (T=1): Fused Down projection with 128-bit 4-K-tile cp.async
// double-buffered trellis streaming + output Hadamard + svh + last-CTA exact
// deterministic k=0..K-1 weighted reduction.
// grid = (H / 128, K), block = 512 (WN=8, WK=2, NT=1).
template<int Rate2>
__global__ __launch_bounds__(512, 2)
void moe_small_t1_down_kernel(
    const fp16* __restrict__ x_rot_d,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint32_t* const* __restrict__ tr_d,
    const fp16* const* __restrict__ svh_d,
    float* __restrict__ down_out,
    float* __restrict__ out,
    int32_t* __restrict__ counters,
    int K, int inputs, int outputs
) {
    constexpr int WK = 2;
    constexpr int step = 4 * Rate2;
    constexpr int step_u4 = step / 4;
    constexpr int chunk_u4 = 4 * step_u4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id & 7;
    const int wk = warp_id >> 3;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int g128 = blockIdx.x;
    const int k_slot = blockIdx.y;
    const int first_col = g128 * 8 + wn;
    const int cols = outputs >> 4;
    const int e = topk_idx[k_slot];
    const uint32_t* trellis = tr_d[e];

    // inputs is a positive multiple of 128, so k_tiles is a multiple of 8 and
    // each half (WK=2) has n_iters = k_tiles / 2, always a multiple of 4.
    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int k_last = (k_tiles * (wk + 1)) / WK;
    const int n_iters = k_last - k_first;
    const int chunks = n_iters >> 2;

    const size_t k_stride_u4 = static_cast<size_t>(cols) * step_u4;
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k_first) * cols + first_col) * step);
    const int dk_ld = (Rate2 == 8) ? (lane >> 3) : (lane / step_u4);
    const int q4_ld = (Rate2 == 8) ? (lane & 7) : (lane - dk_ld * step_u4);
    const bool ld_active = (Rate2 == 8) || (lane < chunk_u4);

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int W_STAGES = 1;
#else
    constexpr int W_STAGES = 2;
#endif
    alignas(16) __shared__ fp16 s_x[MOE_SMALL_MAX_I];
    alignas(16) __shared__ uint32_t s_w[W_STAGES][16][4][step];
    alignas(16) __shared__ fp16 s_svh[128];
#if defined(__HIP_PLATFORM_AMD__)
    amd_wmma::F32x8 sum = {};
#else
    float sum[2][4] = {};
#endif
    const uint64_t l2_pol = moe_small_l2_evict_first();

    const fp16* xr = x_rot_d + static_cast<size_t>(k_slot) * inputs;
    // Stage L2-hot x_rot_d in group 0; overlap cold s_svh + chunk 0 weights in group 1.
    static_assert(MOE_SMALL_MAX_I / 8 <= 512, "single pass covers x_rot_d");
    if (threadIdx.x < (inputs >> 3)) {
        cp_async_cg_16(&s_x[threadIdx.x * 8], xr + threadIdx.x * 8);
    }
    cp_async_commit();
    if (threadIdx.x < 16) {
        cp_async_cg_16(&s_svh[threadIdx.x * 8], svh_d[e] + g128 * 128 + threadIdx.x * 8);
    }
    if (ld_active) {
        moe_small_cp_async_cg_16_evict(
            &s_w[0][warp_id][dk_ld][q4_ld * 4],
            base_u4 + static_cast<size_t>(dk_ld) * k_stride_u4 + q4_ld,
            l2_pol);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    const int w_idx = exl3::mul1_sub4_word<Rate2>(lane);
#if defined(__HIP_PLATFORM_AMD__)
    #pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        uint4 v_nxt;
        if (c + 1 < chunks && ld_active) {
            v_nxt = ld_global_cs_u4(
                base_u4 + static_cast<size_t>((c + 1) * 4 + dk_ld) * k_stride_u4 + q4_ld);
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(s_x + (k_first + c * 4 + d) * 16);
            moe_small_decode_mul1_wmma<Rate2>(s_w[0][warp_id][d][w_idx], lane, a, sum);
        }
        if (c + 1 < chunks) {
            __syncwarp();
            if (ld_active) {
                *reinterpret_cast<uint4*>(&s_w[0][warp_id][dk_ld][q4_ld * 4]) = v_nxt;
            }
            __syncwarp();
        }
    }

    alignas(16) __shared__ float s_out[WK][128];
    if (lane < 16) {
        s_out[wk][wn * 16 + amd_wmma::acc_col(lane)] = sum[0];
    }
#else
    #pragma unroll 1
    for (int c = 0; c < chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < chunks) {
            if (ld_active) {
                moe_small_cp_async_cg_16_evict(
                    &s_w[nxt][warp_id][dk_ld][q4_ld * 4],
                    base_u4 + static_cast<size_t>((c + 1) * 4 + dk_ld) * k_stride_u4 + q4_ld,
                    l2_pol);
            }
            cp_async_commit();
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncwarp();
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const auto* p = reinterpret_cast<const uint32_t*>(s_x + (k_first + c * 4 + d) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            moe_small_decode_mul1_mma<Rate2>(s_w[cur][warp_id][d][w_idx], lane, a, sum[0], sum[1]);
        }
        if (c + 2 < chunks) __syncwarp();
    }

    alignas(16) __shared__ float s_out[WK][128];
    if (lane < 4) {
        float* dp = s_out[wk] + wn * 16 + col;
        *reinterpret_cast<float2*>(dp) = make_float2(sum[0][0], sum[0][1]);
        *reinterpret_cast<float2*>(dp + 8) = make_float2(sum[1][0], sum[1][1]);
    }
#endif
    __syncthreads();

    if (warp_id == 0) {
        const int out_col = g128 * 128 + lane * 4;
        float v[4] = {};
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            float4 p = *reinterpret_cast<const float4*>(s_out[w] + lane * 4);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
        exl3::had128(v, lane);
        auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(s_svh + lane * 4);
        moe_small_stcg_f4(down_out + static_cast<size_t>(k_slot) * outputs + out_col, make_float4(
            v[0] * __half2float(sc.v[0]),
            v[1] * __half2float(sc.v[1]),
            v[2] * __half2float(sc.v[2]),
            v[3] * __half2float(sc.v[3])
        ));
        __syncwarp();
        int is_last = 0;
        if (lane == 0) {
            is_last = (moe_small_atomic_inc_acq_rel(&counters[g128]) + 1 == K);
            if (is_last) counters[g128] = 0;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        __syncwarp();
        if (is_last) {
            *reinterpret_cast<float4*>(out + out_col) =
                moe_small_reduce_down_row(down_out, topk_w, 0, K, outputs, out_col);
        }
    }
}

// ============================================================================
// T = 2..8 Grouped Multi-Row Fused Routed Expert Path (3-Kernel Pipeline)
// ============================================================================

// Kernel 1 (T=2..8): Inline grouped multi-row paired Gate+Up split-K with
// 128-bit streaming trellis loads (NT=4, 128 threads, 8 blocks/SM = 1024 CTAs
// per wave) and zero inter-CTA atomics.
// grid = (MOE_I / 128, M, sp_gu), block = 128 (2 Gate warps + 2 Up warps, NT=4).
template<int Rate2, bool FAST_2K, int GROUP_MODE>
__global__ __launch_bounds__(128, 8)
void moe_small_batch_gate_up_kernel(
    const fp16* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ tr_g,
    const fp16* const* __restrict__ suh_g,
    const uint32_t* const* __restrict__ tr_u,
    const fp16* const* __restrict__ suh_u,
    float* __restrict__ partial,
    int M, int K, int inputs, int outputs
) {
    constexpr int WN = 2;
    constexpr int TOTAL_W = 4;
    constexpr int NT = 4;
    constexpr int step = 4 * Rate2;
    constexpr int w_u4 = NT * (step / 4);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g128 = blockIdx.x;
    const int g = blockIdx.y;
    const int sp_id = blockIdx.z;
    const int sp = gridDim.z;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[2][2][MOE_SMALL_MAX_T][128]; // 8 KiB
            uint32_t w[4][NT * step];           // <= 2 KiB
        } lp;
    } smem;
    __shared__ uint64_t s_items_pk;

    int e = 0, cnt = 0, total_groups = 0;
    uint64_t items_pk = 0ull;
    if (!moe_small_inline_group<GROUP_MODE>(
            topk_idx, M, g, threadIdx.x, lane, &smem.grp, e, cnt, items_pk, total_groups)) {
        return;
    }
    if (threadIdx.x == 0) s_items_pk = items_pk;
    if constexpr (GROUP_MODE == 2) {
        // Ensure all warps finish reading smem.grp before writing smem.lp.
        __syncthreads();
    }

    const int n128 = outputs >> 7;
    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * sp_id) / sp;
    const int k_last = (num_k128 * (sp_id + 1)) / sp;

#if defined(__HIP_PLATFORM_AMD__)
    const int r_idx = min(lane & 15, cnt - 1);
    amd_wmma::F32x8 sum[NT] = {};
#else
    const int r_idx = min(lane >> 2, cnt - 1);
    float sum[NT][2][4] = {};
#endif
    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);

    if constexpr (FAST_2K) {
        const int k0 = k_first * 8;
        const uint4* base_u4 = reinterpret_cast<const uint4*>(
            trellis + (static_cast<size_t>(k0) * cols + first_col) * step) + lane;

        uint4 v;
        if (Rate2 == 8 || lane < w_u4) v = ld_global_cs_u4(base_u4);

        const uint64_t pk = (GROUP_MODE == 2) ? s_items_pk : items_pk;
        const int total_xf = 4 * cnt;
        for (int idx = warp_id; idx < total_xf; idx += TOTAL_W) {
            const int slot = idx & 1;
            const int tmp = idx >> 1;
            const int p_up = tmp >= cnt;
            const int r = p_up ? (tmp - cnt) : tmp;
            const int t = moe_small_unpack_item(pk, r) / K;
            const int k128 = k_first + slot;
            moe_small_xform128(
                x + static_cast<size_t>(t) * inputs + k128 * 128,
                (p_up ? suhu : suhg) + k128 * 128,
                smem.lp.x[slot][p_up][r], lane);
        }
        if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            uint4 v_nxt;
            if (s + 1 < 16 && (Rate2 == 8 || lane < w_u4)) v_nxt = ld_global_cs_u4(base_u4 + static_cast<size_t>(s + 1) * k_stride_u4);
#if defined(__HIP_PLATFORM_AMD__)
            const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(smem.lp.x[s >> 3][is_up][r_idx] + (s & 7) * 16);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                sum[n] = amd_wmma::mma_exact(a, amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane), sum[n]);
            }
#else
            const auto* p = reinterpret_cast<const uint32_t*>(smem.lp.x[s >> 3][is_up][r_idx] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
#endif
            if (s + 1 < 16) {
                __syncwarp();
                if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
                __syncwarp();
            }
        }
    } else {
        #pragma unroll 1
        for (int k128 = k_first; k128 < k_last; ++k128) {
            if (k128 > k_first) __syncthreads();
            const int k0 = k128 * 8;
            const uint4* base_u4 = reinterpret_cast<const uint4*>(
                trellis + (static_cast<size_t>(k0) * cols + first_col) * step) + lane;
            uint4 v;
            if (Rate2 == 8 || lane < w_u4) v = ld_global_cs_u4(base_u4);

            const uint64_t pk = (GROUP_MODE == 2) ? s_items_pk : items_pk;
            for (int idx = warp_id; idx < 2 * cnt; idx += TOTAL_W) {
                const int p_up = idx >= cnt;
                const int r = p_up ? (idx - cnt) : idx;
                const int t = moe_small_unpack_item(pk, r) / K;
                moe_small_xform128(
                    x + static_cast<size_t>(t) * inputs + k128 * 128,
                    (p_up ? suhu : suhg) + k128 * 128,
                    smem.lp.x[0][p_up][r], lane);
            }
            if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
            __syncthreads();

            const fp16* sx = smem.lp.x[0][is_up][r_idx];
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint4 v_nxt;
                if (j + 1 < 8 && (Rate2 == 8 || lane < w_u4)) v_nxt = ld_global_cs_u4(base_u4 + static_cast<size_t>(j + 1) * k_stride_u4);
#if defined(__HIP_PLATFORM_AMD__)
                const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(sx + j * 16);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                    sum[n] = amd_wmma::mma_exact(a, amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane), sum[n]);
                }
#else
                const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                    mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
                }
#endif
                if (j + 1 < 8) {
                    __syncwarp();
                    if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
                    __syncwarp();
                }
            }
        }
    }

#if defined(__HIP_PLATFORM_AMD__)
    const int col_w = amd_wmma::acc_col(lane);
    #pragma unroll
    for (int i = 0; i < (MOE_SMALL_MAX_T + 1) / 2; ++i) {
        const int r_out = amd_wmma::acc_row(lane, i);
        if (r_out < cnt) {
            const int m = moe_small_unpack_item(s_items_pk, r_out);
            float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
            float* dst = m_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn * NT * 16 + col_w;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                dst[n * 16] = sum[n][i];
            }
        }
    }
#else
    const int r_out = lane >> 2;
    if (r_out < cnt) {
        const int m = moe_small_unpack_item(s_items_pk, r_out);
        float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
        float* dst = m_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
#endif
}

// Kernel 2 (T=2..8): Counter-free ordered split-K reduction + output Hadamard +
// svh + SiLU*mul + Down input Hadamard.
// grid = (MOE_I / 128, M), block = 32.
template<int SP_CONST>
__global__ void moe_small_batch_gu_epilogue_kernel(
    const float* __restrict__ partial,
    const int32_t* __restrict__ topk_idx,
    const fp16* const* __restrict__ svh_g,
    const fp16* const* __restrict__ svh_u,
    const fp16* const* __restrict__ suh_d,
    fp16* __restrict__ x_rot_d,
    int outputs, int sp_arg
) {
    const int sp = (SP_CONST > 0) ? SP_CONST : sp_arg;
    const int g128 = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int n128 = outputs >> 7;
    const int e = topk_idx[m];
    const float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;

    float vg[4] = {}, vu[4] = {};
    constexpr int unroll_count = SP_CONST > 0 ? SP_CONST : 1;
    #pragma unroll unroll_count
    for (int s = 0; s < sp; ++s) {
        float4 pg = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + lane * 4);
        float4 pu = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + 128 + lane * 4);
        vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
        vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
    }

    const int out_col = g128 * 128 + lane * 4;
    auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
    auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
    auto sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);
    *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(m) * outputs + out_col) =
        moe_small_gate_product(vg, vu, sg, su, sd, lane);
}

// ============================================================================
// T = 2..8 Fused Two-Kernel Routed Expert Path (Rate2 = 4..8)
// ============================================================================

// Kernel 1 (T=2..8, FAST_2K): Double-buffered cp.async with L2::evict_first
// (preserving L2 for partial/x_rot_d/KV/GDN), 1-LDS+shuffle mul1 decode, split-K
// in blockIdx.x (co-scheduling all 8 splits of a group/tile in L2), group index
// in blockIdx.z (packing active CTAs first), and fused last-CTA ordered split-K
// epilogue (eliminating the separate gu_epilogue kernel launch).
// NB=2: 256 cols/CTA (NT=4, CHUNK_K=1, grid=(sp, MOE_I/256, M), 256t) for M<=32.
// NB=1: 128 cols/CTA (NT=2, CHUNK_K=2, grid=(sp, MOE_I/128, M), 256t) for 33<=M<=64.
template<int Rate2, int GROUP_MODE>
__global__ __launch_bounds__(256, 4)
void moe_small_batch_gate_up_fused_kernel(
    const fp16* __restrict__ x,
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ tr_g,
    const fp16* const* __restrict__ suh_g,
    const fp16* const* __restrict__ svh_g,
    const uint32_t* const* __restrict__ tr_u,
    const fp16* const* __restrict__ suh_u,
    const fp16* const* __restrict__ svh_u,
    const fp16* const* __restrict__ suh_d,
    float* __restrict__ partial,
    fp16* __restrict__ x_rot_d,
    int32_t* __restrict__ gu_counters,
    int M, int K, int inputs, int outputs
) {
    static_assert(GROUP_MODE == 0 || GROUP_MODE == 1);
    constexpr int MAX_CNT = GROUP_MODE ? 8 : 4;
    constexpr int NB = GROUP_MODE ? 1 : 2;
    constexpr int WN = 4;
    constexpr int TOTAL_W = 8;
    constexpr int NT = (NB == 2) ? 4 : 2;
    constexpr int CHUNK_K = (NB == 2) ? 1 : 2;
    constexpr int step = 4 * Rate2;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sp_id = blockIdx.x;
    const int g_blk = blockIdx.y;
    const int g = blockIdx.z;
    constexpr int sp = 8;

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int W_STAGES = 1;
#else
    constexpr int W_STAGES = 2;
#endif
    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[2][2][MAX_CNT][128];
            uint32_t w[W_STAGES][TOTAL_W][CHUNK_K][NT * step];
        } lp;
    } smem;
    alignas(16) __shared__ fp16 s_scl[GROUP_MODE == 0 ? 3 : 1][GROUP_MODE == 0 ? (NB * 128) : 1];

    int e = 0, cnt = 0, total_groups = 0;
    uint64_t items_pk = 0ull;
    if (!moe_small_inline_group<GROUP_MODE, MAX_CNT>(
            topk_idx, M, g, threadIdx.x, lane, &smem.grp, e, cnt, items_pk, total_groups)) {
        return;
    }

    const int n128 = outputs >> 7;
    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int first_col = g_blk * (NB * 8) + wn * NT;
    const int cols = outputs >> 4;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int k_first = 2 * sp_id;
    const int k0 = k_first * 8;
#if defined(__HIP_PLATFORM_AMD__)
    const int r_idx = min(lane & 15, cnt - 1);
    amd_wmma::F32x8 sum[NT] = {};
#else
    const int r_idx = min(lane >> 2, cnt - 1);
    float sum[NT][2][4] = {};
#endif

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k0) * cols + first_col) * step);
    const uint64_t l2_pol = moe_small_l2_evict_first();

    if constexpr (GROUP_MODE == 0) {
        constexpr int vecs_per_scl = (NB * 128) / 8;
        if (threadIdx.x < 3 * vecs_per_scl) {
            const int which = threadIdx.x / vecs_per_scl;
            const int v = threadIdx.x - which * vecs_per_scl;
            const fp16* src = ((which == 0) ? svh_g[e] : ((which == 1) ? svh_u[e] : suh_d[e]))
                              + g_blk * (NB * 128) + v * 8;
            cp_async_cg_16(&s_scl[which][v * 8], src);
        }
    }
    moe_small_cp_async_chunk<CHUNK_K>(smem.lp.w[0][warp_id], base_u4, k_stride_u4, 0, lane, l2_pol);

    const int total_xf = 4 * cnt;
    for (int idx = warp_id; idx < total_xf; idx += TOTAL_W) {
        const int slot = idx & 1;
        const int tmp = idx >> 1;
        const int p_up = tmp >= cnt;
        const int r = p_up ? (tmp - cnt) : tmp;
        const int t = moe_small_unpack_item(items_pk, r) / K;
        const int k128 = k_first + slot;
        moe_small_xform128(
            x + static_cast<size_t>(t) * inputs + k128 * 128,
            (p_up ? suhu : suhg) + k128 * 128,
            smem.lp.x[slot][p_up][r], lane);
    }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
    moe_small_product<Rate2>(smem.lp.w, base_u4, k_stride_u4, 16 / CHUNK_K, l2_pol,
        [&](int i) { return smem.lp.x[i >> 3][is_up][r_idx] + (i & 7) * 16; }, sum);

    const int g128 = (NB == 2) ? (g_blk * 2 + (wn >> 1)) : g_blk;
    const int wn_local = (NB == 2) ? (wn & 1) : wn;
    const int col_w = amd_wmma::acc_col(lane);
    #pragma unroll
    for (int i = 0; i < (MAX_CNT + 1) / 2; ++i) {
        const int r_out = amd_wmma::acc_row(lane, i);
        if (r_out < cnt) {
            const int m = moe_small_unpack_item(items_pk, r_out);
            float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
            float* dst = m_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn_local * NT * 16 + col_w;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                dst[n * 16] = sum[n][i];
            }
        }
    }
#else
    moe_small_product<Rate2>(smem.lp.w, base_u4, k_stride_u4, 16 / CHUNK_K, l2_pol,
        [&](int i) { return smem.lp.x[i >> 3][is_up][r_idx] + (i & 7) * 16 + col; }, sum);

    const int r_out = lane >> 2;
    if (r_out < cnt) {
        const int m = moe_small_unpack_item(items_pk, r_out);
        const int g128 = (NB == 2) ? (g_blk * 2 + (wn >> 1)) : g_blk;
        const int wn_local = (NB == 2) ? (wn & 1) : wn;
        float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
        float* dst = m_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn_local * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
#endif
    __syncthreads();

    __shared__ int s_is_last;
    const int cnt_idx = g * (n128 / NB) + g_blk;
    if (threadIdx.x == 0) {
        s_is_last = (moe_small_atomic_inc_acq_rel(&gu_counters[cnt_idx]) + 1 == sp);
        if (s_is_last) gu_counters[cnt_idx] = 0;
    }
    __syncthreads();

    if (s_is_last) {
        const int total_jobs = NB * cnt;
        for (int job = warp_id; job < total_jobs; job += TOTAL_W) {
            const int nb_i = job % NB;
            const int r = job / NB;
            const int g128 = g_blk * NB + nb_i;
            const int m = moe_small_unpack_item(items_pk, r);
            const int out_col = g128 * 128 + lane * 4;
            exl3::Pack<fp16> sg, su, sd;
            if constexpr (GROUP_MODE == 0) {
                sg = *reinterpret_cast<const exl3::Pack<fp16>*>(&s_scl[0][nb_i * 128 + lane * 4]);
                su = *reinterpret_cast<const exl3::Pack<fp16>*>(&s_scl[1][nb_i * 128 + lane * 4]);
                sd = *reinterpret_cast<const exl3::Pack<fp16>*>(&s_scl[2][nb_i * 128 + lane * 4]);
            } else {
                sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
                su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
                sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);
            }

            const float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256 + lane * 4;
            float vg[4] = {}, vu[4] = {};
            moe_small_reduce_gu_partials<GROUP_MODE ? 8 : 4>(m_base, sp, vg, vu);
            *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(m) * outputs + out_col) =
                moe_small_gate_product(vg, vu, sg, su, sd, lane);
        }
    }
}

// Down projection. Uses two asynchronous cp.async stages for M<=64 (GROUP_MODE<2).
// For up to 32 routes, processes two K tiles together to hide latency with fewer CTAs.
template<int Rate2, int GROUP_MODE>
__global__ __launch_bounds__((GROUP_MODE == 0) ? 256 : 128,
                             (GROUP_MODE == 0) ? 4 : 8)
void moe_small_batch_down_kernel(
    const fp16* __restrict__ x_rot_d,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const uint32_t* const* __restrict__ tr_d,
    const fp16* const* __restrict__ svh_d,
    float* __restrict__ down_out,
    float* __restrict__ out,
    int32_t* __restrict__ counters,
    int T, int K, int inputs, int outputs
) {
    constexpr bool FAST = GROUP_MODE < 2;
    constexpr int MAX_CNT = FAST && GROUP_MODE == 0 ? 4 : MOE_SMALL_MAX_T;
    constexpr int WN = FAST && GROUP_MODE == 0 ? 4 : 2;
    constexpr int WK = 2;
    constexpr int TOTAL_W = WN * WK;
    constexpr int CHUNK_K = WN / 2;
    constexpr int NT = 8 / WN;
    constexpr int step = 4 * Rate2;
    constexpr int w_u4 = NT * (step / 4);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y;
    const int M = T * K;

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int W_STAGES = 1;
#else
    constexpr int W_STAGES = FAST ? 2 : 1;
#endif
    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[MAX_CNT][MOE_SMALL_MAX_I];
            uint32_t w[W_STAGES][TOTAL_W][CHUNK_K][NT * step];
        } lp;
        float out[WK][MAX_CNT][128];
    } smem;
    alignas(16) __shared__ fp16 s_svh[FAST ? 128 : 1];
    __shared__ uint64_t s_items_pk;

    int e = 0, cnt = 0, total_groups = 0;
    uint64_t items_pk = 0ull;
    if (!moe_small_inline_group<GROUP_MODE, MAX_CNT>(
            topk_idx, M, g, threadIdx.x, lane, &smem.grp, e, cnt, items_pk, total_groups)) {
        return;
    }

    if constexpr (!FAST) {
        if (threadIdx.x == 0) s_items_pk = items_pk;
        if constexpr (GROUP_MODE == 2) __syncthreads();
    }

    const int wn = warp_id & (WN - 1);
    const int wk = warp_id / WN;
#if !defined(__HIP_PLATFORM_AMD__)
    const int col = (lane & 3) * 2;
#endif
    const int g128 = blockIdx.x;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const uint32_t* trellis = tr_d[e];

    // Inputs are a multiple of 128. Two warps divide the K tiles evenly.
    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int n_iters = k_tiles / WK;
    const int num_chunks = n_iters / CHUNK_K;

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k_first) * cols + first_col) * step);
    const uint64_t l2_pol = FAST ? moe_small_l2_evict_first() : 0;
    uint4 v;
    if constexpr (FAST) {
        // Stage L2-hot x_rot_d in group 0; overlap cold s_svh + chunk 0 weights in group 1.
        constexpr int THREADS = TOTAL_W * 32;
        const int vecs_per_row = inputs >> 3;
        const int total_vecs = cnt * vecs_per_row;
        for (int idx = threadIdx.x; idx < total_vecs; idx += THREADS) {
            const int r = (inputs == 512) ? (idx >> 6) : (idx / vecs_per_row);
            const int c8 = (inputs == 512) ? (idx & 63) : (idx - r * vecs_per_row);
            const fp16* src = x_rot_d + static_cast<size_t>(moe_small_unpack_item(items_pk, r)) * inputs + c8 * 8;
            cp_async_cg_16(&smem.lp.x[r][c8 * 8], src);
        }
        cp_async_commit();
        if (threadIdx.x < 16) {
            cp_async_cg_16(&s_svh[threadIdx.x * 8], svh_d[e] + g128 * 128 + threadIdx.x * 8);
        }
        moe_small_cp_async_chunk<CHUNK_K>(smem.lp.w[0][warp_id], base_u4, k_stride_u4, 0, lane, l2_pol);
        cp_async_wait<1>();
        __syncthreads();
    } else {
        if (lane < w_u4) v = ld_global_cs_u4(base_u4 + lane);
        for (int r = 0; r < cnt; ++r) {
            const fp16* src = x_rot_d + static_cast<size_t>(moe_small_unpack_item(items_pk, r)) * inputs;
            for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
                *reinterpret_cast<exl3::Pack<fp16>*>(smem.lp.x[r] + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(src + i);
            }
        }
        if (lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[0][warp_id][0])[lane] = v;
        __syncthreads();
    }

#if defined(__HIP_PLATFORM_AMD__)
    const int r_idx = min(lane & 15, cnt - 1);
    const fp16* sx = smem.lp.x[r_idx];
    amd_wmma::F32x8 sum[NT] = {};

    if constexpr (FAST) {
        moe_small_product<Rate2>(smem.lp.w, base_u4, k_stride_u4, num_chunks, l2_pol,
            [&](int i) { return sx + (k_first + i) * 16; }, sum);
    } else {
        #pragma unroll 1
        for (int i = 0; i < n_iters; ++i) {
            uint4 v_nxt;
            if (i + 1 < n_iters && lane < w_u4) {
                v_nxt = ld_global_cs_u4(base_u4 + lane + static_cast<size_t>(i + 1) * k_stride_u4);
            }
            const amd_wmma::F16x16 a = amd_wmma::load_f16_32b(sx + (k_first + i) * 16);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[0][warp_id][0][n * step], lane, b);
                sum[n] = amd_wmma::mma_exact(a, amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane), sum[n]);
            }
            if (i + 1 < n_iters) {
                __syncwarp();
                if (lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[0][warp_id][0])[lane] = v_nxt;
                __syncwarp();
            }
        }
    }
    __syncthreads();

    const int col_w = amd_wmma::acc_col(lane);
    #pragma unroll
    for (int i = 0; i < (MAX_CNT + 1) / 2; ++i) {
        const int r_out = amd_wmma::acc_row(lane, i);
        if (r_out < cnt) {
            float* dp = smem.out[wk][r_out] + wn * NT * 16 + col_w;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                dp[n * 16] = sum[n][i];
            }
        }
    }
#else
    const int r_idx = min(lane >> 2, cnt - 1);
    const fp16* sx = smem.lp.x[r_idx];
    float sum[NT][2][4] = {};

    if constexpr (FAST) {
        moe_small_product<Rate2>(smem.lp.w, base_u4, k_stride_u4, num_chunks, l2_pol,
            [&](int i) { return sx + (k_first + i) * 16 + col; }, sum);
    } else {
        #pragma unroll 1
        for (int i = 0; i < n_iters; ++i) {
            uint4 v_nxt;
            if (i + 1 < n_iters && lane < w_u4) {
                v_nxt = ld_global_cs_u4(base_u4 + lane + static_cast<size_t>(i + 1) * k_stride_u4);
            }
            const auto* p = reinterpret_cast<const uint32_t*>(sx + (k_first + i) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[0][warp_id][0][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (i + 1 < n_iters) {
                __syncwarp();
                if (lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[0][warp_id][0])[lane] = v_nxt;
                __syncwarp();
            }
        }
    }
    __syncthreads();

    const int r_out = lane >> 2;
    if (r_out < cnt) {
        float* dp = smem.out[wk][r_out] + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dp + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dp + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
#endif
    __syncthreads();

    const int out_col = g128 * 128 + lane * 4;
    const uint64_t pk_out = FAST ? items_pk : s_items_pk;
    const fp16* scale = FAST ? s_svh : (svh_d[e] + g128 * 128);
    for (int r = warp_id; r < cnt; r += TOTAL_W) {
        const auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(scale + lane * 4);
        float v4[4] = {};
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            float4 p = *reinterpret_cast<const float4*>(smem.out[w][r] + lane * 4);
            v4[0] += p.x; v4[1] += p.y; v4[2] += p.z; v4[3] += p.w;
        }
        exl3::had128(v4, lane);
        moe_small_stcg_f4(
            down_out + static_cast<size_t>(moe_small_unpack_item(pk_out, r)) * outputs + out_col,
            make_float4(
                v4[0] * __half2float(sc.v[0]),
                v4[1] * __half2float(sc.v[1]),
                v4[2] * __half2float(sc.v[2]),
                v4[3] * __half2float(sc.v[3])));
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = (moe_small_atomic_inc_acq_rel(&counters[g128]) + 1 == total_groups);
        if (s_is_last) counters[g128] = 0;
    }
    __syncthreads();

    if (s_is_last) {
        for (int t = warp_id; t < T; t += TOTAL_W) {
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * outputs + out_col) =
                moe_small_reduce_down_row(down_out, topk_w + static_cast<size_t>(t) * K, t, K, outputs, out_col);
        }
    }
}

template<int Rate2>
inline void launch_moe_small_routed_experts_rate(
    cudaStream_t stream,
    const fp16* x,
    const int32_t* topk_idx,
    const float* topk_w,
    const ExpertPtrTable& gate_ptrs,
    const ExpertPtrTable& up_ptrs,
    const ExpertPtrTable& down_ptrs,
    MoeSmallScratch& scratch,
    float* partial_buf,
    fp16* x_rot_d,
    float* down_out,
    float* out,
    int T, int H, int MOE_I, int K, int M, int sp_gu
) {
    const int num_k128 = H >> 7;
    const int n128_i = MOE_I >> 7;
    const int n128_h = H >> 7;

    if (T == 1) {
        moe_small_t1_gate_up_kernel<Rate2><<<dim3(sp_gu, n128_i, K), 256, 0, stream>>>(
            x, topk_idx,
            gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
            up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
            down_ptrs.suh.as<const fp16*>(),
            partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
            H, MOE_I);
        check_cuda(cudaGetLastError(), "moe_small_t1_gate_up_kernel");

        moe_small_t1_down_kernel<Rate2><<<dim3(n128_h, K), 512, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            K, MOE_I, H);
        check_cuda(cudaGetLastError(), "moe_small_t1_down_kernel");
        return;
    }

    auto launch_gate_up = [&](auto group) {
        constexpr int mode = decltype(group)::value;
        if constexpr (mode < 2) {
            const size_t counters = static_cast<size_t>(M) * n128_i * sizeof(int32_t);
            if (H == 2048 && sp_gu == 8 && n128_i % 2 == 0 && scratch.gu_counters.bytes >= counters) {
                constexpr int tiles = mode ? 1 : 2;
                moe_small_batch_gate_up_fused_kernel<Rate2, mode>
                    <<<dim3(sp_gu, n128_i / tiles, M), 256, 0, stream>>>(
                        x, topk_idx,
                        gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
                        up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                        down_ptrs.suh.as<const fp16*>(), partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
                        M, K, H, MOE_I);
                check_cuda(cudaGetLastError(), "moe_small_batch_gate_up_fused_kernel");
                return;
            }
        }

        auto gate_up = [&](auto fast) {
            moe_small_batch_gate_up_kernel<Rate2, decltype(fast)::value, mode><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        };
        if (num_k128 == 2 * sp_gu) gate_up(std::true_type{});
        else gate_up(std::false_type{});
        check_cuda(cudaGetLastError(), "moe_small_batch_gate_up_kernel");

        if (sp_gu == 8) {
            moe_small_batch_gu_epilogue_kernel<8><<<dim3(n128_i, M), 32, 0, stream>>>(
                partial_buf, topk_idx,
                gate_ptrs.svh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                down_ptrs.suh.as<const fp16*>(), x_rot_d, MOE_I, 8);
        } else {
            moe_small_batch_gu_epilogue_kernel<0><<<dim3(n128_i, M), 32, 0, stream>>>(
                partial_buf, topk_idx,
                gate_ptrs.svh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                down_ptrs.suh.as<const fp16*>(), x_rot_d, MOE_I, sp_gu);
        }
        check_cuda(cudaGetLastError(), "moe_small_batch_gu_epilogue_kernel");
    };
    auto launch_both = [&](auto group) {
        launch_gate_up(group);
        constexpr int mode = decltype(group)::value;
        constexpr int threads = mode == 0 ? 256 : 128;
        moe_small_batch_down_kernel<Rate2, mode><<<dim3(n128_h, M), threads, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            T, K, MOE_I, H);
        check_cuda(cudaGetLastError(), "moe_small_batch_down_kernel");
    };
    if (M <= 32) launch_both(std::integral_constant<int, 0>{});
    else if (M <= 64) launch_both(std::integral_constant<int, 1>{});
    else launch_both(std::integral_constant<int, 2>{});
}

inline bool launch_moe_small_routed_experts(
    cudaStream_t stream,
    const fp16* x,
    const int32_t* topk_idx,
    const float* topk_w,
    const ExpertPtrTable& gate_ptrs,
    const ExpertPtrTable& up_ptrs,
    const ExpertPtrTable& down_ptrs,
    MoeSmallScratch& scratch,
    float* partial_buf,
    size_t partial_bytes,
    fp16* x_rot_d,
    float* down_out,
    float* out,
    int T, int H, int MOE_I, int K
) {
    if (T < 1 || T > MOE_SMALL_MAX_T || K < 1 || K > MOE_SMALL_MAX_K ||
        H <= 0 || MOE_I <= 0 || MOE_I > MOE_SMALL_MAX_I ||
        (H & 127) != 0 || (MOE_I & 127) != 0) {
        return false;
    }
    if (!gate_ptrs.uniform || !up_ptrs.uniform || !down_ptrs.uniform ||
        gate_ptrs.uniform_book != 2 || up_ptrs.uniform_book != 2 || down_ptrs.uniform_book != 2) {
        return false;
    }
    const int rate2 = gate_ptrs.uniform_rate2;
    if (!exl3::is_mul1_sub4(rate2) ||
        up_ptrs.uniform_rate2 != rate2 || down_ptrs.uniform_rate2 != rate2) {
        return false;
    }

    const int M = T * K;
    const int num_k128 = H >> 7;
    const int n128_i = MOE_I >> 7;
    const int n128_h = H >> 7;

    if (scratch.down_counters.bytes < static_cast<size_t>(n128_h) * sizeof(int32_t)) {
        return false;
    }
    if (T == 1 && scratch.gu_counters.bytes < static_cast<size_t>(K) * n128_i * sizeof(int32_t)) {
        return false;
    }

    // Keep the same split-K order for a single token and its speculative verifier.
    int sp_gu = std::min(8, num_k128);
    const size_t part_per_split_bytes = static_cast<size_t>(M) * MOE_I * 2 * sizeof(float);
    if (part_per_split_bytes == 0 || partial_bytes < part_per_split_bytes) {
        return false;
    }
    while (sp_gu > 1 && static_cast<size_t>(sp_gu) * part_per_split_bytes > partial_bytes) {
        sp_gu >>= 1;
    }

    exl3::dispatch_mul1_sub4(rate2, [&](auto rate_tag) {
        launch_moe_small_routed_experts_rate<decltype(rate_tag)::value>(
            stream, x, topk_idx, topk_w, gate_ptrs, up_ptrs, down_ptrs,
            scratch, partial_buf, x_rot_d, down_out, out, T, H, MOE_I, K, M, sp_gu);
    });
    return true;
}

} // namespace qwen4
