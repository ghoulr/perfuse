#pragma once

// Fused small-batch EXL3 routed-expert kernels for Qwen4 MoE (T=1 and T=2..5).
// Preserves the exact bit-for-bit split-K and weighted reduction order across
// T=1..5 while accelerating trellis streaming with 128-bit coalesced loads /
// cp.async, inline warp-level expert grouping, and high-occupancy 128-thread
// batch tiles.

namespace qwen4 {

constexpr int MOE_SMALL_MAX_T = 5;
constexpr int MOE_SMALL_MAX_K = 16;
constexpr int MOE_SMALL_MAX_M = MOE_SMALL_MAX_T * MOE_SMALL_MAX_K;
constexpr int MOE_SMALL_MAX_I = 512;

struct MoeSmallScratch {
    DeviceBuf gu_counters;   // [K * (MOE_I / 128)] int32 (self-reset to 0 by last CTA)
    DeviceBuf down_counters; // [H / 128] int32 (self-reset to 0 by last CTA)

    bool ensure(size_t K, size_t H, size_t MOE_I, cudaStream_t stream) {
        if (K == 0 || H < 128 || MOE_I < 128) return false;
        const size_t k_clamped = std::min<size_t>(K, MOE_SMALL_MAX_K);
        const size_t gu_cnt_bytes = k_clamped * (MOE_I / 128) * sizeof(int32_t);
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

// Bit-identical packed HFMA2 decode for EXL3 mul1 codebook (codebook == 2).
__device__ __forceinline__ uint32_t moe_small_decode_mul1_pair(uint32_t idx0, uint32_t idx1) {
    uint32_t p0 = (idx0 & 0xFFFFu) * 0x83dcd12du;
    uint32_t p1 = (idx1 & 0xFFFFu) * 0x83dcd12du;
    uint32_t b0 = __dp4a(p0, 0x01010101u, 0x6400u);
    uint32_t b1 = __dp4a(p1, 0x01010101u, 0x6400u);
    uint32_t packed = b0 | (b1 << 16);
    __half2 h_in;
    memcpy(&h_in, &packed, sizeof(uint32_t));
    const __half2 mul_c = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 add_c = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    __half2 h_out = __hfma2(h_in, mul_c, add_c);
    uint32_t out;
    memcpy(&out, &h_out, sizeof(uint32_t));
    return out;
}

__device__ __forceinline__ void moe_small_decode_r8_mul1(uint32_t word, int lane, uint32_t (&b)[4]) {
    uint32_t prev = __shfl_sync(0xffffffffu, word, (lane + 31) & 31);
    b[0] = moe_small_decode_mul1_pair(__funnelshift_r(word, prev, 28), __funnelshift_r(word, prev, 24));
    b[1] = moe_small_decode_mul1_pair(__funnelshift_r(word, prev, 20), __funnelshift_r(word, prev, 16));
    b[2] = moe_small_decode_mul1_pair(__funnelshift_r(word, prev, 12), word >> 8);
    b[3] = moe_small_decode_mul1_pair(word >> 4, word);
}

// Bit-identical interleaved pair had128 hiding warp-shuffle latency across Gate and Up.
__device__ __forceinline__ void moe_small_had128_pair(float (&vg)[4], float (&vu)[4], int lane) {
    float ga = vg[0] + vg[1], gb = vg[0] - vg[1], gc = vg[2] + vg[3], gd = vg[2] - vg[3];
    float ua = vu[0] + vu[1], ub = vu[0] - vu[1], uc = vu[2] + vu[3], ud = vu[2] - vu[3];
    vg[0] = ga + gc; vg[1] = gb + gd; vg[2] = ga - gc; vg[3] = gb - gd;
    vu[0] = ua + uc; vu[1] = ub + ud; vu[2] = ua - uc; vu[3] = ub - ud;
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool neg = (lane & bit) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float og = __shfl_xor_sync(0xffffffffu, vg[i], bit);
            float ou = __shfl_xor_sync(0xffffffffu, vu[i], bit);
            vg[i] = neg ? (og - vg[i]) : (vg[i] + og);
            vu[i] = neg ? (ou - vu[i]) : (vu[i] + ou);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vg[i] *= 0.08838834764831845f;
        vu[i] *= 0.08838834764831845f;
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

template<int GROUP_MODE>
__device__ __forceinline__ bool moe_small_inline_group(
    const int32_t* __restrict__ topk_idx,
    int M, int g, int tid, int lane,
    MoeSmallGroupSmem* gs,
    int& out_e, int& out_cnt, uint64_t& out_items_pk, int& out_total_groups
) {
    if constexpr (GROUP_MODE == 0) {
        const int32_t my_e = (lane < M) ? topk_idx[lane] : -1;
        uint32_t mask = __match_any_sync(0xffffffffu, my_e);
        if (lane >= M) mask = 0u;
        const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int occ = __popc(mask & lower);
        const int is_head = (lane < M) && ((occ % MOE_SMALL_MAX_T) == 0);
        const uint32_t head_mask = __ballot_sync(0xffffffffu, is_head);
        out_total_groups = __popc(head_mask);
        if (g >= out_total_groups) return false;

        const int my_g = is_head ? __popc(head_mask & lower) : -1;
        const uint32_t target = __ballot_sync(0xffffffffu, my_g == g);
        const int head_lane = __ffs(target) - 1;
        out_e = __shfl_sync(0xffffffffu, my_e, head_lane);
        uint32_t gmask = __shfl_sync(0xffffffffu, mask, head_lane) & (~0u << head_lane);
        int cnt = 0;
        uint64_t packed = 0ull;
        #pragma unroll
        for (int i = 0; i < MOE_SMALL_MAX_T; ++i) {
            if (!gmask) break;
            int bit = __ffs(gmask) - 1;
            packed |= (static_cast<uint64_t>(bit) << (i * 7));
            ++cnt;
            gmask &= (gmask - 1u);
        }
        out_cnt = cnt;
        out_items_pk = packed;
        return true;
    } else if constexpr (GROUP_MODE == 1) {
        const int m1 = M - 32;
        const int32_t e0 = topk_idx[lane];
        const int32_t e1 = (lane < m1) ? topk_idx[32 + lane] : -1;
        const uint32_t mask00 = __match_any_sync(0xffffffffu, e0);
        uint32_t mask11 = __match_any_sync(0xffffffffu, e1);
        if (lane >= m1) mask11 = 0u;

        uint32_t mask01 = 0u;
        uint32_t mask10 = 0u;
        for (int j = 0; j < m1; ++j) {
            const int32_t ej = __shfl_sync(0xffffffffu, e1, j);
            const bool eq = (e0 == ej);
            const uint32_t m0 = __ballot_sync(0xffffffffu, eq);
            if (eq) mask01 |= (1u << j);
            if (lane == j) mask10 = m0;
        }

        const uint32_t lower = (lane == 0) ? 0u : ((1u << lane) - 1u);
        const int occ0 = __popc(mask00 & lower);
        const int is_head0 = ((occ0 % MOE_SMALL_MAX_T) == 0);
        const int occ1 = __popc(mask10) + __popc(mask11 & lower);
        const int is_head1 = (lane < m1) && ((occ1 % MOE_SMALL_MAX_T) == 0);
        const uint32_t hmask0 = __ballot_sync(0xffffffffu, is_head0);
        const uint32_t hmask1 = __ballot_sync(0xffffffffu, is_head1);
        const int nh0 = __popc(hmask0);
        out_total_groups = nh0 + __popc(hmask1);
        if (g >= out_total_groups) return false;

        uint64_t gmask = 0ull;
        if (g < nh0) {
            const int my_g = is_head0 ? __popc(hmask0 & lower) : -1;
            const int hlane = __ffs(__ballot_sync(0xffffffffu, my_g == g)) - 1;
            out_e = __shfl_sync(0xffffffffu, e0, hlane);
            const uint32_t gm0 = __shfl_sync(0xffffffffu, mask00, hlane) & (~0u << hlane);
            const uint32_t gm1 = __shfl_sync(0xffffffffu, mask01, hlane);
            gmask = static_cast<uint64_t>(gm0) | (static_cast<uint64_t>(gm1) << 32);
        } else {
            const int g1 = g - nh0;
            const int my_g = is_head1 ? __popc(hmask1 & lower) : -1;
            const int hlane = __ffs(__ballot_sync(0xffffffffu, my_g == g1)) - 1;
            out_e = __shfl_sync(0xffffffffu, e1, hlane);
            const uint32_t gm1 = __shfl_sync(0xffffffffu, mask11, hlane) & (~0u << hlane);
            gmask = static_cast<uint64_t>(gm1) << 32;
        }

        int cnt = 0;
        uint64_t packed = 0ull;
        #pragma unroll
        for (int i = 0; i < MOE_SMALL_MAX_T; ++i) {
            if (!gmask) break;
            const int bit = __ffsll(static_cast<long long>(gmask)) - 1;
            packed |= (static_cast<uint64_t>(bit) << (i * 7));
            ++cnt;
            gmask &= (gmask - 1ull);
        }
        out_cnt = cnt;
        out_items_pk = packed;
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
            gs->head[tid] = ((occ % MOE_SMALL_MAX_T) == 0) ? 1 : 0;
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
                for (int j = head_idx; j < M && cnt < MOE_SMALL_MAX_T; ++j) {
                    if (gs->exp[j] == e && gs->occ[j] >= base_occ && gs->occ[j] < base_occ + MOE_SMALL_MAX_T) {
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
    constexpr int step = 32;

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
        uint32_t w0 = __ldcs(t_ptr);
        uint32_t w1 = __ldcs(t_ptr + step);

        if (warp_id < 4) {
            const int slot = warp_id & 1;
            const int p_up = warp_id >> 1;
            const int k128 = k_first + slot;
            moe_small_xform128(x + k128 * 128, (p_up ? suhu : suhg) + k128 * 128, s_x[slot][p_up], lane);
        }
        __syncthreads();

        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            uint32_t n0, n1;
            if (s + 1 < 16) {
                n0 = __ldcs(t_ptr + static_cast<size_t>(s + 1) * k_stride);
                n1 = __ldcs(t_ptr + static_cast<size_t>(s + 1) * k_stride + step);
            }
            const auto* p = reinterpret_cast<const uint32_t*>(s_x[s >> 3][is_up] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            uint32_t b[4];
            moe_small_decode_r8_mul1(w0, lane, b);
            mma_m16n8k16<fp16>(sum[0][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[0][1], a, b[2], b[3]);
            moe_small_decode_r8_mul1(w1, lane, b);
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
            uint32_t w0 = __ldcs(t_ptr);
            uint32_t w1 = __ldcs(t_ptr + step);
            if (warp_id == 0) moe_small_xform128(x + k128 * 128, suhg + k128 * 128, s_x[slot][0], lane);
            else if (warp_id == 1) moe_small_xform128(x + k128 * 128, suhu + k128 * 128, s_x[slot][1], lane);
            __syncthreads();

            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint32_t n0, n1;
                if (j + 1 < 8) {
                    n0 = __ldcs(t_ptr + static_cast<size_t>(j + 1) * k_stride);
                    n1 = __ldcs(t_ptr + static_cast<size_t>(j + 1) * k_stride + step);
                }
                const auto* p = reinterpret_cast<const uint32_t*>(s_x[slot][is_up] + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                uint32_t b[4];
                moe_small_decode_r8_mul1(w0, lane, b);
                mma_m16n8k16<fp16>(sum[0][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[0][1], a, b[2], b[3]);
                moe_small_decode_r8_mul1(w1, lane, b);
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
    constexpr int step = 32;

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

    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const uint4* base_u4 = reinterpret_cast<const uint4*>(
        trellis + (static_cast<size_t>(k_first) * cols + first_col) * step);
    const int dk_ld = lane >> 3;
    const int q4_ld = lane & 7;

    alignas(16) __shared__ fp16 s_x[MOE_SMALL_MAX_I];
    alignas(16) __shared__ uint32_t s_w[2][16][4][32];
    float sum[2][4] = {};

    if (chunks > 0) {
        moe_small_cp_async_cg_16(
            &s_w[0][warp_id][dk_ld][q4_ld * 4],
            base_u4 + static_cast<size_t>(dk_ld) * k_stride_u4 + q4_ld);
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
                moe_small_cp_async_cg_16(
                    &s_w[nxt][warp_id][dk_ld][q4_ld * 4],
                    base_u4 + static_cast<size_t>((c + 1) * 4 + dk_ld) * k_stride_u4 + q4_ld);
                moe_small_cp_async_commit();
                moe_small_cp_async_wait<1>();
            } else {
                moe_small_cp_async_wait<0>();
            }
            __syncwarp();
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const uint32_t w = s_w[cur][warp_id][d][lane];
                const auto* p = reinterpret_cast<const uint32_t*>(s_x + (k_first + c * 4 + d) * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                uint32_t b[4];
                moe_small_decode_r8_mul1(w, lane, b);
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
// T = 2..5 Grouped Multi-Row Fused Routed Expert Path (3-Kernel Pipeline)
// ============================================================================

// Kernel 1 (T=2..MOE_SMALL_MAX_T): Inline grouped multi-row paired Gate+Up
// split-K with 128-bit streaming trellis loads (NT=4, 128 threads, 8 blocks/SM
// = 1024 CTAs per wave) and zero inter-CTA atomics. When GROUP_MODE==1 and
// FAST_2K with n128==4, sp==8, and total_groups>32, pairs two g128 tiles per
// CTA to reuse transformed activations and avoid spilling into a partial 2nd wave.
// grid = (MOE_I / 128, M, sp_gu), block = 128 (2 Gate warps + 2 Up warps, NT=4).
template<bool FAST_2K, int GROUP_MODE>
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
    constexpr int step = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g128_in = blockIdx.x;
    const int g = blockIdx.y;
    const int sp_id = blockIdx.z;
    const int sp = gridDim.z;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[2][2][MOE_SMALL_MAX_T][128]; // 5 KiB for MAX_T=5
            uint32_t w[4][128];                 // 2 KiB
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
    int g128_base = g128_in;
    int n_sub = 1;
    if constexpr (FAST_2K && GROUP_MODE == 1) {
        if (total_groups > 32 && n128 == 4 && sp == 8) {
            if (g128_in >= 2) return;
            g128_base = g128_in * 2;
            n_sub = 2;
        }
    }

    const int is_up = warp_id >= WN;
    const int wn = is_up ? (warp_id - WN) : warp_id;
    const int col = (lane & 3) * 2;
    const int first_col = g128_base * 8 + wn * NT;
    const int cols = outputs >> 4;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * sp_id) / sp;
    const int k_last = (num_k128 * (sp_id + 1)) / sp;

    const int r_idx = min(lane >> 2, cnt - 1);
    const int r_out = lane >> 2;
    const size_t k_stride_u4 = static_cast<size_t>(cols) * (step / 4);
    const size_t sub_stride_u4 = static_cast<size_t>(8) * (step / 4);

    if constexpr (FAST_2K) {
        const int k0 = k_first * 8;
        const uint4* base0 = reinterpret_cast<const uint4*>(
            trellis + (static_cast<size_t>(k0) * cols + first_col) * step) + lane;

        uint4 v = moe_small_ldcs_u4(base0);

        const uint64_t pk = (GROUP_MODE == 2) ? s_items_pk : items_pk;
        const int total_xf = 4 * cnt;
        for (int idx = warp_id; idx < total_xf; idx += TOTAL_W) {
            const int slot = idx & 1;
            const int tmp = idx >> 1;
            const int p_up = tmp >= cnt;
            const int r = p_up ? (tmp - cnt) : tmp;
            const int item = moe_small_unpack_item(pk, r);
            const int t = (K == 8) ? (item >> 3) : (item / K);
            const int k128 = k_first + slot;
            moe_small_xform128(
                x + static_cast<size_t>(t) * inputs + k128 * 128,
                (p_up ? suhu : suhg) + k128 * 128,
                smem.lp.x[slot][p_up][r], lane);
        }
        reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
        __syncthreads();

        #pragma unroll 1
        for (int sub = 0; sub < n_sub; ++sub) {
            const int g128 = g128_base + sub;
            const uint4* base_u4 = base0 + static_cast<size_t>(sub) * sub_stride_u4;
            if constexpr (GROUP_MODE == 1) {
                if (sub > 0) {
                    v = moe_small_ldcs_u4(base_u4);
                    __syncwarp();
                    reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
                    __syncwarp();
                }
            }
            float sum[NT][2][4] = {};
            #pragma unroll 1
            for (int s = 0; s < 16; ++s) {
                uint4 v_nxt;
                if (s + 1 < 16) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(s + 1) * k_stride_u4);
                const auto* p = reinterpret_cast<const uint32_t*>(smem.lp.x[s >> 3][is_up][r_idx] + (s & 7) * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_r8_mul1(smem.lp.w[warp_id][n * 32 + lane], lane, b);
                    mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
                }
                if (s + 1 < 16) {
                    __syncwarp();
                    reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
                    __syncwarp();
                }
            }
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
    } else {
        float sum[NT][2][4] = {};
        #pragma unroll 1
        for (int k128 = k_first; k128 < k_last; ++k128) {
            if (k128 > k_first) __syncthreads();
            const int k0 = k128 * 8;
            const uint4* base_u4 = reinterpret_cast<const uint4*>(
                trellis + (static_cast<size_t>(k0) * cols + first_col) * step) + lane;
            uint4 v = moe_small_ldcs_u4(base_u4);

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
            reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
            __syncthreads();

            const fp16* sx = smem.lp.x[0][is_up][r_idx];
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint4 v_nxt;
                if (j + 1 < 8) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(j + 1) * k_stride_u4);
                const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_r8_mul1(smem.lp.w[warp_id][n * 32 + lane], lane, b);
                    mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
                }
                if (j + 1 < 8) {
                    __syncwarp();
                    reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
                    __syncwarp();
                }
            }
        }
        if (r_out < cnt) {
            const int m = moe_small_unpack_item(s_items_pk, r_out);
            float* m_base = partial + (static_cast<size_t>(m) * n128 + g128_base) * sp * 256;
            float* dst = m_base + (static_cast<size_t>(sp_id) * 2 + is_up) * 128 + wn * NT * 16 + col;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
                *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
            }
        }
    }
}

// Kernel 2 (T=2..MOE_SMALL_MAX_T): Counter-free ordered split-K reduction +
// interleaved output Hadamard + svh + SiLU*mul + Down input Hadamard.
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
    if constexpr (SP_CONST > 0) {
        #pragma unroll
        for (int s = 0; s < SP_CONST; ++s) {
            float4 pg = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + lane * 4);
            float4 pu = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + 128 + lane * 4);
            vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
            vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
        }
    } else {
        for (int s = 0; s < sp; ++s) {
            float4 pg = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + lane * 4);
            float4 pu = *reinterpret_cast<const float4*>(m_base + static_cast<size_t>(s) * 256 + 128 + lane * 4);
            vg[0] += pg.x; vg[1] += pg.y; vg[2] += pg.z; vg[3] += pg.w;
            vu[0] += pu.x; vu[1] += pu.y; vu[2] += pu.z; vu[3] += pu.w;
        }
    }
    moe_small_had128_pair(vg, vu, lane);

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

// Kernel 3 (T=2..MOE_SMALL_MAX_T): Inline grouped multi-row fused Down
// projection with 128-bit streaming trellis loads (NT=4, 128 threads, 8
// blocks/SM) and last-CTA exact deterministic k=0..K-1 weighted reduction.
// grid = (H / 128, M), block = 128 (WN=2, WK=2, NT=4).
template<int GROUP_MODE>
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
    constexpr int step = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.y;
    const int M = T * K;

    alignas(16) __shared__ union {
        MoeSmallGroupSmem grp;
        struct {
            fp16 x[MOE_SMALL_MAX_T][MOE_SMALL_MAX_I]; // 5 KiB for MAX_T=5
            uint32_t w[4][128];                       // 2 KiB
        } lp;
        float out[WK][MOE_SMALL_MAX_T][128];          // 5 KiB for MAX_T=5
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
    if (n_iters > 0) v = moe_small_ldcs_u4(base_u4);

    {
        const uint64_t pk = (GROUP_MODE == 2) ? s_items_pk : items_pk;
        for (int r = 0; r < cnt; ++r) {
            const fp16* src = x_rot_d + static_cast<size_t>(moe_small_unpack_item(pk, r)) * inputs;
            for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
                *reinterpret_cast<exl3::Pack<fp16>*>(smem.lp.x[r] + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(src + i);
            }
        }
    }
    if (n_iters > 0) reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v;
    __syncthreads();

    const int r_idx = min(lane >> 2, cnt - 1);
    const fp16* sx = smem.lp.x[r_idx];
    float sum[NT][2][4] = {};

    if (n_iters > 0) {
        #pragma unroll 1
        for (int i = 0; i < n_iters; ++i) {
            uint4 v_nxt;
            if (i + 1 < n_iters) v_nxt = moe_small_ldcs_u4(base_u4 + static_cast<size_t>(i + 1) * k_stride_u4);
            const auto* p = reinterpret_cast<const uint32_t*>(sx + (k_first + i) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r8_mul1(smem.lp.w[warp_id][n * 32 + lane], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (i + 1 < n_iters) {
                __syncwarp();
                reinterpret_cast<uint4*>(smem.lp.w[warp_id])[lane] = v_nxt;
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
        gate_ptrs.uniform_rate2 != 8 || gate_ptrs.uniform_book != 2 ||
        up_ptrs.uniform_rate2 != 8 || up_ptrs.uniform_book != 2 ||
        down_ptrs.uniform_rate2 != 8 || down_ptrs.uniform_book != 2) {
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

    if (T == 1) {
        moe_small_t1_gate_up_kernel<<<dim3(n128_i, K, sp_gu), 256, 0, stream>>>(
            x, topk_idx,
            gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
            up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
            down_ptrs.suh.as<const fp16*>(),
            partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
            H, MOE_I);
        check_cuda(cudaGetLastError(), "moe_small_t1_gate_up_kernel");

        moe_small_t1_down_kernel<<<dim3(n128_h, K), 512, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            K, MOE_I, H);
        check_cuda(cudaGetLastError(), "moe_small_t1_down_kernel");
        return true;
    }

    const bool fast_2k = (num_k128 == 2 * sp_gu);
    if (M <= 32) {
        if (fast_2k) {
            moe_small_batch_gate_up_kernel<true, 0><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        } else {
            moe_small_batch_gate_up_kernel<false, 0><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        }
    } else if (M <= 64) {
        if (fast_2k) {
            moe_small_batch_gate_up_kernel<true, 1><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        } else {
            moe_small_batch_gate_up_kernel<false, 1><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        }
    } else {
        if (fast_2k) {
            moe_small_batch_gate_up_kernel<true, 2><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        } else {
            moe_small_batch_gate_up_kernel<false, 2><<<dim3(n128_i, M, sp_gu), 128, 0, stream>>>(
                x, topk_idx,
                gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(),
                up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(),
                partial_buf, M, K, H, MOE_I);
        }
    }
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

    if (M <= 32) {
        moe_small_batch_down_kernel<0><<<dim3(n128_h, M), 128, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            T, K, MOE_I, H);
    } else if (M <= 64) {
        moe_small_batch_down_kernel<1><<<dim3(n128_h, M), 128, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            T, K, MOE_I, H);
    } else {
        moe_small_batch_down_kernel<2><<<dim3(n128_h, M), 128, 0, stream>>>(
            x_rot_d, topk_idx, topk_w,
            down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
            down_out, out, scratch.down_counters.as<int32_t>(),
            T, K, MOE_I, H);
    }
    check_cuda(cudaGetLastError(), "moe_small_batch_down_kernel");
    return true;
}

} // namespace qwen4
