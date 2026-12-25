#pragma once

#include <type_traits>

// Fused small-batch EXL3 routed-expert kernels for Qwen4 MoE (T=1 and T=2..8),
// supporting uniform 4-bit (Rate2=8) and 3-bit (Rate2=6) mul1 (Book=2) weights.
// Preserves the exact bit-for-bit split-K and weighted reduction order across
// T=1..8 while accelerating trellis streaming with 128-bit coalesced loads /
// cp.async, inline warp-level expert grouping, and high-occupancy 128-thread
// batch tiles.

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

__device__ __forceinline__ float4 moe_small_ldcg_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void moe_small_stcg_f4(float* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint4 moe_small_ldcs_u4(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void moe_small_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
}

__device__ __forceinline__ uint64_t moe_small_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void moe_small_cp_async_cg_16_evict(
    void* smem_ptr, const void* gmem_ptr, uint64_t policy
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(policy));
#else
    (void)policy;
    moe_small_cp_async_cg_16(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ void moe_small_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template<int N>
__device__ __forceinline__ void moe_small_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ int32_t moe_small_atomic_inc_acq_rel(int32_t* p) {
    int32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(p)
                 : "memory");
    return prev;
}

__device__ __forceinline__ void moe_small_decode_r6_mul1_shfl(uint32_t word, int lane, uint32_t (&b)[4]) {
    const int hi_idx = exl3::mul1_3bit_word(lane);
    const int lo_idx = hi_idx ? (hi_idx - 1) : 23;
    const uint32_t w_hi = __shfl_sync(0xffffffffu, word, hi_idx);
    const uint32_t w_lo = __shfl_sync(0xffffffffu, word, lo_idx);
    exl3::decode_mul1_3bit(w_lo, w_hi, lane, b);
}

__device__ __forceinline__ void moe_small_decode_r6_mul1_smem(const uint32_t* tile, int lane, uint32_t (&b)[4]) {
    // Lanes 0..3 read words 0, 1, 2, 2; fetch the preceding word via warp shuffle (1 LDS instead of 2).
    const uint32_t word = tile[exl3::mul1_3bit_word(lane)];
    const int src = (lane - 1 - ((lane & 3) == 3)) & 31;
    const uint32_t prev = __shfl_sync(0xffffffffu, word, src);
    exl3::decode_mul1_3bit(prev, word, lane, b);
}

// Bit-identical interleaved pair had128 hiding warp-shuffle latency across gate and up.
__device__ __forceinline__ void moe_small_had128_pair(float (&vg)[4], float (&vu)[4], int lane) {
    {
        float a = vg[0] + vg[1], b = vg[0] - vg[1], c = vg[2] + vg[3], d = vg[2] - vg[3];
        vg[0] = a + c; vg[1] = b + d; vg[2] = a - c; vg[3] = b - d;
    }
    {
        float a = vu[0] + vu[1], b = vu[0] - vu[1], c = vu[2] + vu[3], d = vu[2] - vu[3];
        vu[0] = a + c; vu[1] = b + d; vu[2] = a - c; vu[3] = b - d;
    }
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float og = __shfl_xor_sync(0xffffffffu, vg[i], bit);
            float ou = __shfl_xor_sync(0xffffffffu, vu[i], bit);
            vg[i] = hi ? og - vg[i] : vg[i] + og;
            vu[i] = hi ? ou - vu[i] : vu[i] + ou;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vg[i] *= 0.08838834764831845f;
        vu[i] *= 0.08838834764831845f;
    }
}

template<int Rate2>
__device__ __forceinline__ void moe_small_decode_shfl(uint32_t word, int lane, uint32_t (&b)[4]) {
    if constexpr (Rate2 == 8) {
        exl3::decode_mul1_4bit(word, lane, b);
    } else {
        static_assert(Rate2 == 6, "unsupported EXL3 Rate2 for moe_small");
        moe_small_decode_r6_mul1_shfl(word, lane, b);
    }
}

template<int Rate2>
__device__ __forceinline__ void moe_small_decode_smem(const uint32_t* tile, int lane, uint32_t (&b)[4]) {
    if constexpr (Rate2 == 8) {
        exl3::decode_mul1_4bit(tile[lane], lane, b);
    } else {
        static_assert(Rate2 == 6, "unsupported EXL3 Rate2 for moe_small");
        moe_small_decode_r6_mul1_smem(tile, lane, b);
    }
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

// Inline on-device expert grouping for M <= MOE_SMALL_MAX_M.
// GROUP_MODE == 0: zero-barrier warp ballot for M <= 32 (T=2..4, K=8).
// GROUP_MODE == 1: zero-barrier 2-chunk warp ballot for 33 <= M <= 64 (T=5..8, K=8).
// GROUP_MODE == 2: shared-memory fallback for M > 64.
// Splits any expert occurring more than MOE_SMALL_MAX_T times into chunks of at
// most MOE_SMALL_MAX_T.
struct MoeSmallGroupSmem {
    int32_t exp[MOE_SMALL_MAX_M];
    int32_t occ[MOE_SMALL_MAX_M];
    int32_t head[MOE_SMALL_MAX_M];
    int32_t meta[4]; // [0]=e, [1]=cnt, [2]=total_groups
    uint64_t pk;
};

__device__ __forceinline__ int moe_small_unpack_item(uint64_t pk, int idx) {
    return static_cast<int>((pk >> (idx * 7)) & 127u);
}

template<int GROUP_MODE, int MAX_CNT = MOE_SMALL_MAX_T>
__device__ __forceinline__ bool moe_small_inline_group(
    const int32_t* __restrict__ topk_idx,
    int M, int g, int tid, int lane,
    MoeSmallGroupSmem* gs,
    int& out_e, int& out_cnt, uint64_t& out_items_pk, int& out_total_groups
) {
    if constexpr (GROUP_MODE < 2) {
        // Each lane covers one item per 32-item segment. Within each
        // expert, start a new group every MAX_CNT occurrences.
        const uint32_t lower = (1u << lane) - 1u;
        const int e0 = lane < M ? topk_idx[lane] : -1;
        const uint32_t mask0 = __match_any_sync(0xffffffffu, e0);
        const bool head0 = lane < M && __popc(mask0 & lower) % MAX_CNT == 0;
        const uint32_t heads0 = __ballot_sync(0xffffffffu, head0);
        const int n0 = __popc(heads0);
        int e1 = -1;
        uint32_t heads1 = 0;
        if constexpr (GROUP_MODE == 1) {
            e1 = lane + 32 < M ? topk_idx[lane + 32] : -1;
            const uint32_t mask1 = __match_any_sync(0xffffffffu, e1);
            // Qwen4 validates at most 512 experts. Intersect the nine
            // bit planes to find e1's matches in the first segment.
            uint32_t cross = 0xffffffffu;
            #pragma unroll
            for (int bit = 1; bit < 512; bit <<= 1) {
                uint32_t plane = __ballot_sync(0xffffffffu, e0 & bit);
                cross &= (e1 & bit) ? plane : ~plane;
            }
            int occ = __popc(cross) + __popc(mask1 & lower);
            heads1 = __ballot_sync(0xffffffffu, lane + 32 < M && occ % MAX_CNT == 0);
        }
        out_total_groups = n0 + __popc(heads1);
        if (g >= out_total_groups) return false;
        const bool upper = g >= n0;
        const uint32_t heads = upper ? heads1 : heads0;
        const int rank = upper ? g - n0 : g;
        const bool selected = ((heads >> lane) & 1u) && __popc(heads & lower) == rank;
        const int first = __ffs(__ballot_sync(0xffffffffu, selected)) - 1;
        out_e = __shfl_sync(0xffffffffu, upper ? e1 : e0, first);
        uint64_t mask = __ballot_sync(0xffffffffu, e0 == out_e);
        if constexpr (GROUP_MODE == 1) {
            mask |= static_cast<uint64_t>(__ballot_sync(0xffffffffu, e1 == out_e)) << 32;
        }
        mask &= ~0ull << (first + (upper ? 32 : 0));
        int cnt = 0;
        uint64_t pk = 0;
        #pragma unroll
        for (int i = 0; i < MAX_CNT; ++i) {
            if (!mask) break;
            pk |= static_cast<uint64_t>(__ffsll(mask) - 1) << (i * 7);
            ++cnt;
            mask &= mask - 1;
        }
        out_cnt = cnt;
        out_items_pk = pk;
        return true;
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
// grid = (MOE_I / 128, K, sp_gu), block = 256 (4 Gate warps + 4 Up warps, NT=2).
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
    constexpr int NT = 2;
    constexpr int step = 4 * Rate2;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
    const int col = (lane & 3) * 2;
    const int g128 = blockIdx.x;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const int n128 = outputs >> 7;
    const int k_slot = blockIdx.y;
    const int sp = gridDim.z;
    const int e = topk_idx[k_slot];

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * static_cast<int>(blockIdx.z)) / sp;
    const int k_last = (num_k128 * static_cast<int>(blockIdx.z + 1)) / sp;

    alignas(16) __shared__ fp16 s_x[2][2][128];
    float sum[NT][2][4] = {};

    if (k_last - k_first == 2) {
        const int k0 = k_first * 8;
        const size_t k_stride = static_cast<size_t>(cols) * step;
        const uint32_t* t_ptr = trellis + (static_cast<size_t>(k0) * cols + first_col) * step + lane;
        uint32_t w0 = (Rate2 == 8 || lane < step) ? __ldcs(t_ptr) : 0u;
        uint32_t w1 = (Rate2 == 8 || lane < step) ? __ldcs(t_ptr + step) : 0u;

        if (warp_id < 4) {
            const int slot = warp_id & 1;
            const int p_up = warp_id >> 1;
            const int k128 = k_first + slot;
            moe_small_xform128(x + k128 * 128, (p_up ? suhu : suhg) + k128 * 128, s_x[slot][p_up], lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            uint32_t n0 = 0u, n1 = 0u;
            if (s + 1 < 16 && (Rate2 == 8 || lane < step)) {
                n0 = __ldcs(t_ptr + static_cast<size_t>(s + 1) * k_stride);
                n1 = __ldcs(t_ptr + static_cast<size_t>(s + 1) * k_stride + step);
            }
            const auto* p = reinterpret_cast<const uint32_t*>(s_x[s >> 3][is_up] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            uint32_t b[4];
            moe_small_decode_shfl<Rate2>(w0, lane, b);
            mma_m16n8k16<fp16>(sum[0][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[0][1], a, b[2], b[3]);
            moe_small_decode_shfl<Rate2>(w1, lane, b);
            mma_m16n8k16<fp16>(sum[1][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[1][1], a, b[2], b[3]);
            if (s + 1 < 16) {
                w0 = n0;
                w1 = n1;
            }
        }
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
                const auto* p = reinterpret_cast<const uint32_t*>(s_x[slot][is_up] + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                uint32_t b[4];
                moe_small_decode_shfl<Rate2>(w0, lane, b);
                mma_m16n8k16<fp16>(sum[0][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[0][1], a, b[2], b[3]);
                moe_small_decode_shfl<Rate2>(w1, lane, b);
                mma_m16n8k16<fp16>(sum[1][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[1][1], a, b[2], b[3]);
                if (j + 1 < 8) {
                    w0 = n0;
                    w1 = n1;
                }
            }
        }
    }

    const int grp_idx = k_slot * n128 + g128;
    float* grp_base = partial + static_cast<size_t>(grp_idx) * sp * 256;
    if (lane < 4) {
        float* dst = grp_base + (static_cast<size_t>(blockIdx.z) * 2 + is_up) * 128 + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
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
            float vg[4] = {}, vu[4] = {};
            for (int s = 0; s < sp; ++s) {
                float4 pg = moe_small_ldcg_f4(grp_base + static_cast<size_t>(s) * 256 + lane * 4);
                float4 pu = moe_small_ldcg_f4(grp_base + static_cast<size_t>(s) * 256 + 128 + lane * 4);
                vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
                vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
            }
            exl3::had128(vg, lane);
            exl3::had128(vu, lane);
            const int out_col = g128 * 128 + lane * 4;
            auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
            auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
            auto sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);
            float vd[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g = vg[i] * __half2float(sg.v[i]);
                float u = vu[i] * __half2float(su.v[i]);
                fp16 a = __float2half((g / (1.0f + expf(-g))) * u);
                vd[i] = __half2float(__hmul(a, sd.v[i]));
            }
            exl3::had128(vd, lane);
            exl3::Pack<fp16> res;
            #pragma unroll
            for (int i = 0; i < 4; ++i) res.v[i] = __float2half(vd[i]);
            *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(k_slot) * outputs + out_col) = res;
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
    constexpr int WN = 8;
    constexpr int WK = 2;
    constexpr int step = 4 * Rate2;
    constexpr int step_u4 = step / 4;
    constexpr int chunk_u4 = 4 * step_u4;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id & 7;
    const int wk = warp_id >> 3;
    const int col = (lane & 3) * 2;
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

    alignas(16) __shared__ fp16 s_x[MOE_SMALL_MAX_I];
    alignas(16) __shared__ uint32_t s_w[2][16][4][step];
    float sum[2][4] = {};
    const uint64_t l2_pol = (Rate2 == 6) ? moe_small_l2_evict_first() : 0ull;

    if (chunks > 0) {
        if (ld_active) {
            void* dst = &s_w[0][warp_id][dk_ld][q4_ld * 4];
            const void* src = base_u4 + static_cast<size_t>(dk_ld) * k_stride_u4 + q4_ld;
            if constexpr (Rate2 == 6) moe_small_cp_async_cg_16_evict(dst, src, l2_pol);
            else moe_small_cp_async_cg_16(dst, src);
        }
        moe_small_cp_async_commit();
    }

    const fp16* xr = x_rot_d + static_cast<size_t>(k_slot) * inputs;
    for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
        *reinterpret_cast<exl3::Pack<fp16>*>(s_x + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(xr + i);
    }
    __syncthreads();

    if (chunks > 0) {
        #pragma unroll 1
        for (int c = 0; c < chunks; ++c) {
            const int cur = c & 1;
            const int nxt = cur ^ 1;
            if (c + 1 < chunks) {
                if (ld_active) {
                    void* dst = &s_w[nxt][warp_id][dk_ld][q4_ld * 4];
                    const void* src = base_u4 + static_cast<size_t>((c + 1) * 4 + dk_ld) * k_stride_u4 + q4_ld;
                    if constexpr (Rate2 == 6) moe_small_cp_async_cg_16_evict(dst, src, l2_pol);
                    else moe_small_cp_async_cg_16(dst, src);
                }
                moe_small_cp_async_commit();
                moe_small_cp_async_wait<1>();
            } else {
                moe_small_cp_async_wait<0>();
            }
            __syncwarp();
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const auto* p = reinterpret_cast<const uint32_t*>(s_x + (k_first + c * 4 + d) * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(s_w[cur][warp_id][d], lane, b);
                mma_m16n8k16<fp16>(sum[0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[1], a, b[2], b[3]);
            }
            // Ensure all lanes finish reading s_w[cur] before the next iteration
            // issues cp.async into this slot.
            __syncwarp();
        }
    }

    alignas(16) __shared__ float s_out[WK][128];
    if (lane < 4) {
        float* dp = s_out[wk] + wn * 16 + col;
        *reinterpret_cast<float2*>(dp) = make_float2(sum[0][0], sum[0][1]);
        *reinterpret_cast<float2*>(dp + 8) = make_float2(sum[1][0], sum[1][1]);
    }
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
        auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_d[e] + out_col);
        *reinterpret_cast<float4*>(down_out + static_cast<size_t>(k_slot) * outputs + out_col) = make_float4(
            v[0] * __half2float(sc.v[0]),
            v[1] * __half2float(sc.v[1]),
            v[2] * __half2float(sc.v[2]),
            v[3] * __half2float(sc.v[3])
        );
        __syncwarp();
        int is_last = 0;
        if (lane == 0) {
            is_last = (moe_small_atomic_inc_acq_rel(&counters[g128]) + 1 == K);
            if (is_last) counters[g128] = 0;
        }
        is_last = __shfl_sync(0xffffffffu, is_last, 0);
        __syncwarp();
        if (is_last) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int ks = 0; ks < K; ++ks) {
                float w = topk_w[ks];
                float4 val = moe_small_ldcg_f4(down_out + static_cast<size_t>(ks) * outputs + out_col);
                acc.x += w * val.x;
                acc.y += w * val.y;
                acc.z += w * val.z;
                acc.w += w * val.w;
            }
            *reinterpret_cast<float4*>(out + out_col) = acc;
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
    const int col = (lane & 3) * 2;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * sp_id) / sp;
    const int k_last = (num_k128 * (sp_id + 1)) / sp;

    const int r_idx = min(lane >> 2, cnt - 1);
    float sum[NT][2][4] = {};
    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);

    if constexpr (FAST_2K) {
        const int k0 = k_first * 8;
        const uint4* base_u4 = reinterpret_cast<const uint4*>(
            trellis + (static_cast<size_t>(k0) * cols + first_col) * step) + lane;

        uint4 v;
        if (Rate2 == 8 || lane < w_u4) v = moe_small_ldcs_u4(base_u4);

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
            if (s + 1 < 16 && (Rate2 == 8 || lane < w_u4)) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(s + 1) * k_stride_u4);
            const auto* p = reinterpret_cast<const uint32_t*>(smem.lp.x[s >> 3][is_up][r_idx] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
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
            if (Rate2 == 8 || lane < w_u4) v = moe_small_ldcs_u4(base_u4);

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
                if (j + 1 < 8 && (Rate2 == 8 || lane < w_u4)) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(j + 1) * k_stride_u4);
                const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                    mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
                }
                if (j + 1 < 8) {
                    __syncwarp();
                    if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
                    __syncwarp();
                }
            }
        }
    }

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
    exl3::had128(vg, lane);
    exl3::had128(vu, lane);

    const int out_col = g128 * 128 + lane * 4;
    auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
    auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
    auto sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);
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
    *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(m) * outputs + out_col) = res;
}

// Kernel 3 (T=2..8): Inline grouped multi-row fused Down projection with
// 128-bit streaming trellis loads (NT=4, 128 threads, 8 blocks/SM) and
// last-CTA exact deterministic k=0..K-1 weighted reduction.
// grid = (H / 128, M), block = 128 (WN=2, WK=2, NT=4).
template<int Rate2, int GROUP_MODE>
__global__ __launch_bounds__(128, 8)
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
    constexpr int WN = 2;
    constexpr int WK = 2;
    constexpr int NT = 4;
    constexpr int step = 4 * Rate2;
    constexpr int w_u4 = NT * (step / 4);

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y;
    const int M = T * K;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[MOE_SMALL_MAX_T][MOE_SMALL_MAX_I]; // 8 KiB
            uint32_t w[4][NT * step];                 // <= 2 KiB
        } lp;
        float out[WK][MOE_SMALL_MAX_T][128];          // 8 KiB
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

    const int wn = warp_id & 1;
    const int wk = warp_id >> 1;
    const int col = (lane & 3) * 2;
    const int g128 = blockIdx.x;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const uint32_t* trellis = tr_d[e];

    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int k_last = (k_tiles * (wk + 1)) / WK;
    const int n_iters = k_last - k_first;

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k_first) * cols + first_col) * step) + lane;

    uint4 v;
    if (n_iters > 0 && (Rate2 == 8 || lane < w_u4)) v = moe_small_ldcs_u4(base_u4);

    {
        const uint64_t pk = (GROUP_MODE == 2) ? s_items_pk : items_pk;
        for (int r = 0; r < cnt; ++r) {
            const fp16* src = x_rot_d + static_cast<size_t>(moe_small_unpack_item(pk, r)) * inputs;
            for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
                *reinterpret_cast<exl3::Pack<fp16>*>(smem.lp.x[r] + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(src + i);
            }
        }
    }
    if (n_iters > 0 && (Rate2 == 8 || lane < w_u4)) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
    __syncthreads();

    const int r_idx = min(lane >> 2, cnt - 1);
    const fp16* sx = smem.lp.x[r_idx];
    float sum[NT][2][4] = {};

    if (n_iters > 0) {
        #pragma unroll 1
        for (int i = 0; i < n_iters; ++i) {
            uint4 v_nxt;
            if (i + 1 < n_iters && (Rate2 == 8 || lane < w_u4)) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(i + 1) * k_stride_u4);
            const auto* p = reinterpret_cast<const uint32_t*>(sx + (k_first + i) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_smem<Rate2>(&smem.lp.w[warp_id][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (i + 1 < n_iters) {
                __syncwarp();
                if (Rate2 == 8 || lane < w_u4) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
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
    __syncthreads();

    const int out_col = g128 * 128 + lane * 4;
    const uint64_t pk_out = s_items_pk;
    for (int r = warp_id; r < cnt; r += 4) {
        const auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_d[e] + out_col);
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
        for (int t = warp_id; t < T; t += 4) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float* wt = topk_w + static_cast<size_t>(t) * K;
            for (int k = 0; k < K; ++k) {
                float w = wt[k];
                float4 val = moe_small_ldcg_f4(down_out + (static_cast<size_t>(t) * K + k) * outputs + out_col);
                acc.x += w * val.x;
                acc.y += w * val.y;
                acc.z += w * val.z;
                acc.w += w * val.w;
            }
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * outputs + out_col) = acc;
        }
    }
}

// ============================================================================
// T = 2..8 Specialized 3-Bit (Rate2=6) Fused Two-Kernel Routed Expert Path
// ============================================================================

template<int CHUNK_K, int NT_STEP>
__device__ __forceinline__ void moe_small_r6_cp_async_chunk(
    uint32_t (&dst)[CHUNK_K][NT_STEP],
    const uint4* base_u4,
    size_t k_stride_u4,
    int chunk_idx,
    int lane,
    uint64_t l2_pol
) {
    const int s_base = chunk_idx * CHUNK_K;
    if constexpr (CHUNK_K == 2) {
        // NT=2, step=24 -> 12 uint4 per k-tile, 24 uint4 across 2 k-tiles.
        if (lane < 24) {
            const int dk = (lane >= 12) ? 1 : 0;
            const int q4 = (lane >= 12) ? (lane - 12) : lane;
            moe_small_cp_async_cg_16_evict(
                &dst[dk][q4 * 4],
                base_u4 + static_cast<size_t>(s_base + dk) * k_stride_u4 + q4, l2_pol);
        }
    } else {
        // NT=4, step=24 -> 24 uint4 for 1 k-tile.
        if (lane < 24) {
            moe_small_cp_async_cg_16_evict(
                &dst[0][lane * 4],
                base_u4 + static_cast<size_t>(s_base) * k_stride_u4 + lane, l2_pol);
        }
    }
    moe_small_cp_async_commit();
}

// Kernel 1 (3-bit, T=2..8, FAST_2K): Double-buffered cp.async with L2::evict_first
// (preserving L2 for partial/x_rot_d/KV/GDN), 1-LDS+shuffle 3-bit decode, group
// index in blockIdx.z (packing active CTAs first), and fused last-CTA ordered
// split-K epilogue (eliminating the separate gu_epilogue kernel launch).
// NB=2: 256 cols/CTA (NT=4, CHUNK_K=1, grid=(MOE_I/256, sp, M), 256t) for M<=32.
// NB=1: 128 cols/CTA (NT=2, CHUNK_K=2, grid=(MOE_I/128, sp, M), 256t) for 33<=M<=64.
template<int GROUP_MODE, int MAX_CNT, int NB>
__global__ __launch_bounds__(256, 4)
void moe_small_batch_r6_gate_up_fused_kernel(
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
    constexpr int WN = 4;
    constexpr int TOTAL_W = 8;
    constexpr int NT = (NB == 2) ? 4 : 2;
    constexpr int CHUNK_K = (NB == 2) ? 1 : 2;
    constexpr int step = 24;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_blk = blockIdx.x;
    const int sp_id = blockIdx.y;
    const int g = blockIdx.z;
    const int sp = gridDim.y;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[2][2][MAX_CNT][128];
            uint32_t w[2][TOTAL_W][CHUNK_K][NT * step];
        } lp;
    } smem;

    int e = 0, cnt = 0, total_groups = 0;
    uint64_t items_pk = 0ull;
    if (!moe_small_inline_group<GROUP_MODE, MAX_CNT>(
            topk_idx, M, g, threadIdx.x, lane, &smem.grp, e, cnt, items_pk, total_groups)) {
        return;
    }

    const int n128 = outputs >> 7;
    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
    const int col = (lane & 3) * 2;
    const int first_col = g_blk * (NB * 8) + wn * NT;
    const int cols = outputs >> 4;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * sp_id) / sp;
    const int k0 = k_first * 8;
    const int r_idx = min(lane >> 2, cnt - 1);
    float sum[NT][2][4] = {};

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k0) * cols + first_col) * step);
    const uint64_t l2_pol = moe_small_l2_evict_first();

    moe_small_r6_cp_async_chunk<CHUNK_K>(smem.lp.w[0][warp_id], base_u4, k_stride_u4, 0, lane, l2_pol);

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

    constexpr int NUM_CHUNKS = 16 / CHUNK_K;
    #pragma unroll 1
    for (int c = 0; c < NUM_CHUNKS; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < NUM_CHUNKS) {
            moe_small_r6_cp_async_chunk<CHUNK_K>(smem.lp.w[nxt][warp_id], base_u4, k_stride_u4, c + 1, lane, l2_pol);
            moe_small_cp_async_wait<1>();
        } else {
            moe_small_cp_async_wait<0>();
        }
        __syncwarp();
        #pragma unroll
        for (int dk = 0; dk < CHUNK_K; ++dk) {
            const int s = c * CHUNK_K + dk;
            const auto* p = reinterpret_cast<const uint32_t*>(smem.lp.x[s >> 3][is_up][r_idx] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r6_mul1_smem(&smem.lp.w[cur][warp_id][dk][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
        }
        if (c + 2 < NUM_CHUNKS) __syncwarp();
    }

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
            const int nb_i = (NB == 2) ? (job & 1) : 0;
            const int r = (NB == 2) ? (job >> 1) : job;
            const int g128 = g_blk * NB + nb_i;
            const int m = moe_small_unpack_item(items_pk, r);
            const int out_col = g128 * 128 + lane * 4;
            auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_g[e] + out_col);
            auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_u[e] + out_col);
            auto sd = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_d[e] + out_col);

            const float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256 + lane * 4;
            float vg[4] = {}, vu[4] = {};
            for (int s = 0; s < sp; s += 2) {
                float4 pg0 = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256);
                float4 pu0 = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256 + 128);
                float4 pg1, pu1;
                if (s + 1 < sp) {
                    pg1 = moe_small_ldcg_f4(m_base + static_cast<size_t>(s + 1) * 256);
                    pu1 = moe_small_ldcg_f4(m_base + static_cast<size_t>(s + 1) * 256 + 128);
                }
                vg[0] += pg0.x; vg[1] += pg0.y; vg[2] += pg0.z; vg[3] += pg0.w;
                vu[0] += pu0.x; vu[1] += pu0.y; vu[2] += pu0.z; vu[3] += pu0.w;
                if (s + 1 < sp) {
                    vg[0] += pg1.x; vg[1] += pg1.y; vg[2] += pg1.z; vg[3] += pg1.w;
                    vu[0] += pu1.x; vu[1] += pu1.y; vu[2] += pu1.z; vu[3] += pu1.w;
                }
            }
            moe_small_had128_pair(vg, vu, lane);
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
            *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_d + static_cast<size_t>(m) * outputs + out_col) = res;
        }
    }
}

// Kernel 2 (3-bit, T=2..8): Double-buffered cp.async with L2::evict_first,
// prefetched svh_d[e] in shared memory, 1-LDS+shuffle 3-bit decode, and
// overlapped K=8 exact weighted reduction.
// BLOCK_CFG=1: 256t (WN=4, WK=2, NT=2, CHUNK_K=2, 4 blk/SM) for M<=32.
// BLOCK_CFG=0: 128t (WN=2, WK=2, NT=4, CHUNK_K=1, 8 blk/SM) for 33<=M<=64.
template<int GROUP_MODE, int MAX_CNT, int BLOCK_CFG>
__global__ __launch_bounds__(BLOCK_CFG == 0 ? 128 : 256, BLOCK_CFG == 0 ? 8 : 4)
void moe_small_batch_r6_down_kernel(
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
    constexpr int WN = (BLOCK_CFG == 0) ? 2 : 4;
    constexpr int WK = 2;
    constexpr int NT = 8 / WN;
    constexpr int TOTAL_W = WN * WK;
    constexpr int CHUNK_K = (BLOCK_CFG == 1) ? 2 : 1;
    constexpr int step = 24;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y;
    const int M = T * K;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[MAX_CNT][MOE_SMALL_MAX_I];
            uint32_t w[2][TOTAL_W][CHUNK_K][NT * step];
        } lp;
        float out[WK][MAX_CNT][128];
    } smem;
    alignas(16) __shared__ fp16 s_svh[128];

    int e = 0, cnt = 0, total_groups = 0;
    uint64_t items_pk = 0ull;
    if (!moe_small_inline_group<GROUP_MODE, MAX_CNT>(
            topk_idx, M, g, threadIdx.x, lane, &smem.grp, e, cnt, items_pk, total_groups)) {
        return;
    }

    const int wn = warp_id & (WN - 1);
    const int wk = warp_id / WN;
    const int col = (lane & 3) * 2;
    const int g128 = blockIdx.x;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const uint32_t* trellis = tr_d[e];

    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int n_iters = k_tiles / WK;
    const int num_chunks = n_iters / CHUNK_K;

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k_first) * cols + first_col) * step);
    const uint64_t l2_pol = moe_small_l2_evict_first();

    // Prefetch svh_d[e] (256 B) asynchronously into shared memory along with warp 0's
    // first weight chunk (overlapping x_rot_d staging and completed before __syncthreads).
    if (threadIdx.x < 16) {
        moe_small_cp_async_cg_16(
            &s_svh[threadIdx.x * 8],
            svh_d[e] + g128 * 128 + threadIdx.x * 8);
    }
    moe_small_r6_cp_async_chunk<CHUNK_K>(smem.lp.w[0][warp_id], base_u4, k_stride_u4, 0, lane, l2_pol);

    for (int r = 0; r < cnt; ++r) {
        const fp16* src = x_rot_d + static_cast<size_t>(moe_small_unpack_item(items_pk, r)) * inputs;
        for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
            *reinterpret_cast<exl3::Pack<fp16>*>(smem.lp.x[r] + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(src + i);
        }
    }
    __syncthreads();

    const int r_idx = min(lane >> 2, cnt - 1);
    const fp16* sx = smem.lp.x[r_idx];
    float sum[NT][2][4] = {};

    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        const int nxt = cur ^ 1;
        if (c + 1 < num_chunks) {
            moe_small_r6_cp_async_chunk<CHUNK_K>(smem.lp.w[nxt][warp_id], base_u4, k_stride_u4, c + 1, lane, l2_pol);
            moe_small_cp_async_wait<1>();
        } else {
            moe_small_cp_async_wait<0>();
        }
        __syncwarp();
        #pragma unroll
        for (int dk = 0; dk < CHUNK_K; ++dk) {
            const int i = c * CHUNK_K + dk;
            const auto* p = reinterpret_cast<const uint32_t*>(sx + (k_first + i) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r6_mul1_smem(&smem.lp.w[cur][warp_id][dk][n * step], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
        }
        if (c + 2 < num_chunks) __syncwarp();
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
    __syncthreads();

    const int out_col = g128 * 128 + lane * 4;
    if (warp_id < cnt) {
        const auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(s_svh + lane * 4);
        for (int r = warp_id; r < cnt; r += TOTAL_W) {
            float v4[4] = {};
            #pragma unroll
            for (int w = 0; w < WK; ++w) {
                float4 p = *reinterpret_cast<const float4*>(smem.out[w][r] + lane * 4);
                v4[0] += p.x; v4[1] += p.y; v4[2] += p.z; v4[3] += p.w;
            }
            exl3::had128(v4, lane);
            moe_small_stcg_f4(
                down_out + static_cast<size_t>(moe_small_unpack_item(items_pk, r)) * outputs + out_col,
                make_float4(
                    v4[0] * __half2float(sc.v[0]),
                    v4[1] * __half2float(sc.v[1]),
                    v4[2] * __half2float(sc.v[2]),
                    v4[3] * __half2float(sc.v[3])));
        }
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
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float* wt = topk_w + static_cast<size_t>(t) * K;
            if (K == 8) {
                const float* base = down_out + static_cast<size_t>(t) * 8 * outputs + out_col;
                float4 v0 = moe_small_ldcg_f4(base + 0 * outputs);
                float4 v1 = moe_small_ldcg_f4(base + 1 * outputs);
                float4 v2 = moe_small_ldcg_f4(base + 2 * outputs);
                float4 v3 = moe_small_ldcg_f4(base + 3 * outputs);
                float4 v4 = moe_small_ldcg_f4(base + 4 * outputs);
                float4 v5 = moe_small_ldcg_f4(base + 5 * outputs);
                float4 v6 = moe_small_ldcg_f4(base + 6 * outputs);
                float4 v7 = moe_small_ldcg_f4(base + 7 * outputs);
                float w0 = wt[0], w1 = wt[1], w2 = wt[2], w3 = wt[3];
                float w4 = wt[4], w5 = wt[5], w6 = wt[6], w7 = wt[7];
                acc.x += w0 * v0.x; acc.y += w0 * v0.y; acc.z += w0 * v0.z; acc.w += w0 * v0.w;
                acc.x += w1 * v1.x; acc.y += w1 * v1.y; acc.z += w1 * v1.z; acc.w += w1 * v1.w;
                acc.x += w2 * v2.x; acc.y += w2 * v2.y; acc.z += w2 * v2.z; acc.w += w2 * v2.w;
                acc.x += w3 * v3.x; acc.y += w3 * v3.y; acc.z += w3 * v3.z; acc.w += w3 * v3.w;
                acc.x += w4 * v4.x; acc.y += w4 * v4.y; acc.z += w4 * v4.z; acc.w += w4 * v4.w;
                acc.x += w5 * v5.x; acc.y += w5 * v5.y; acc.z += w5 * v5.z; acc.w += w5 * v5.w;
                acc.x += w6 * v6.x; acc.y += w6 * v6.y; acc.z += w6 * v6.z; acc.w += w6 * v6.w;
                acc.x += w7 * v7.x; acc.y += w7 * v7.y; acc.z += w7 * v7.z; acc.w += w7 * v7.w;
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
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * outputs + out_col) = acc;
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
        moe_small_t1_gate_up_kernel<Rate2><<<dim3(n128_i, K, sp_gu), 256, 0, stream>>>(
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

    if constexpr (Rate2 == 6) {
        const size_t need_gu_cnt = static_cast<size_t>(M) * n128_i * sizeof(int32_t);
        if (M <= 64 && num_k128 == 2 * sp_gu && scratch.gu_counters.bytes >= need_gu_cnt) {
            if (M <= 32) {
                if ((n128_i & 1) == 0) {
                    moe_small_batch_r6_gate_up_fused_kernel<0, 4, 2><<<dim3(n128_i >> 1, sp_gu, M), 256, 0, stream>>>(
                        x, topk_idx,
                        gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
                        up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                        down_ptrs.suh.as<const fp16*>(),
                        partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
                        M, K, H, MOE_I);
                } else {
                    moe_small_batch_r6_gate_up_fused_kernel<0, 4, 1><<<dim3(n128_i, sp_gu, M), 256, 0, stream>>>(
                        x, topk_idx,
                        gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
                        up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                        down_ptrs.suh.as<const fp16*>(),
                        partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
                        M, K, H, MOE_I);
                }
                check_cuda(cudaGetLastError(), "moe_small_batch_r6_gate_up_fused_kernel");

                moe_small_batch_r6_down_kernel<0, 4, 1><<<dim3(n128_h, M), 256, 0, stream>>>(
                    x_rot_d, topk_idx, topk_w,
                    down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
                    down_out, out, scratch.down_counters.as<int32_t>(),
                    T, K, MOE_I, H);
                check_cuda(cudaGetLastError(), "moe_small_batch_r6_down_kernel");
            } else {
                moe_small_batch_r6_gate_up_fused_kernel<1, 8, 1><<<dim3(n128_i, sp_gu, M), 256, 0, stream>>>(
                    x, topk_idx,
                    gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
                    up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
                    down_ptrs.suh.as<const fp16*>(),
                    partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
                    M, K, H, MOE_I);
                check_cuda(cudaGetLastError(), "moe_small_batch_r6_gate_up_fused_kernel");

                moe_small_batch_r6_down_kernel<1, 8, 0><<<dim3(n128_h, M), 128, 0, stream>>>(
                    x_rot_d, topk_idx, topk_w,
                    down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
                    down_out, out, scratch.down_counters.as<int32_t>(),
                    T, K, MOE_I, H);
                check_cuda(cudaGetLastError(), "moe_small_batch_r6_down_kernel");
            }
            return;
        }
    }

    auto launch_batch = [&](auto group) {
        constexpr int mode = decltype(group)::value;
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

        moe_small_batch_down_kernel<Rate2, mode><<<dim3(n128_h, M), 128, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            T, K, MOE_I, H);
        check_cuda(cudaGetLastError(), "moe_small_batch_down_kernel");
    };
    if (M <= 32) launch_batch(std::integral_constant<int, 0>{});
    else if (M <= 64) launch_batch(std::integral_constant<int, 1>{});
    else launch_batch(std::integral_constant<int, 2>{});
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
    if ((rate2 != 8 && rate2 != 6) ||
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

    if (rate2 == 8) {
        launch_moe_small_routed_experts_rate<8>(
            stream, x, topk_idx, topk_w, gate_ptrs, up_ptrs, down_ptrs,
            scratch, partial_buf, x_rot_d, down_out, out, T, H, MOE_I, K, M, sp_gu);
    } else {
        launch_moe_small_routed_experts_rate<6>(
            stream, x, topk_idx, topk_w, gate_ptrs, up_ptrs, down_ptrs,
            scratch, partial_buf, x_rot_d, down_out, out, T, H, MOE_I, K, M, sp_gu);
    }
    return true;
}

} // namespace qwen4
