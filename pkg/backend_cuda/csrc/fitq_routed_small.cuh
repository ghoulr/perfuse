#pragma once

#include "fitq.cuh"
#include "qwen4_moe_common.cuh"

// Small Qwen4 batches use two kernels for one token and three for 2..8 tokens.
// Both reuse existing MoE buffers, leaving the shared expert's workspace independent.
// The caller excludes layers containing plain8 weights.

namespace fitq {
namespace routed_small {

constexpr int kMaxT = 8;
constexpr int kMaxM = 64;

namespace detail {

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ void cp_async_cg_16_sa(void* smem_ptr, const void* gmem_ptr, uint64_t policy) {
    (void)policy;
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
}
#else
// Takes precomputed shared-space address (avoiding [R+UR] + desc[UR] folding on SM120 ptxas 12.8).
__device__ __forceinline__ void cp_async_cg_16_sa(uint32_t saddr, const void* gmem_ptr, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(policy) : "memory");
#else
    (void)policy;
    *reinterpret_cast<uint4*>(__cvta_shared_to_generic(saddr)) = *reinterpret_cast<const uint4*>(gmem_ptr);
#endif
}
#endif

__device__ __forceinline__ void stcg_s32(int32_t* p, int32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    __stcg(p, v);
#else
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ int4 ldcg_i4(const int32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __ldcg(reinterpret_cast<const int4*>(p));
#else
    int4 r;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ void stcg_f2(float2* p, float2 v) {
#if defined(__HIP_PLATFORM_AMD__)
    __stcg(p, v);
#else
    asm volatile("st.global.cg.v2.f32 [%0], {%1,%2};" :: "l"(p), "f"(v.x), "f"(v.y) : "memory");
#endif
}

__device__ __forceinline__ float2 ldcg_f2(const float2* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __ldcg(p);
#else
    float2 r;
    asm volatile("ld.global.cg.v2.f32 {%0,%1}, [%2];" : "=f"(r.x), "=f"(r.y) : "l"(p));
    return r;
#endif
}

// Stream a pair of 16-column tiles through two warp-local shared buffers.
struct Nt2AsyncState {
    const uint4* src_ld;
    size_t chunk_step_u4;
#if defined(__HIP_PLATFORM_AMD__)
    void* sa0;
    void* sa1;
#else
    uint32_t sa0;
    uint32_t sa1;
#endif
    uint64_t l2_pol;
    int chunk_k;
    int chunks_per_blk;
    bool active_ld;

    __device__ __forceinline__ void init_prefetch0(
        const void* data, int words, int n_tiles, int n_tile_base, int b_begin,
        int lane, uint32_t* s_w0, uint32_t* s_w1
    ) {
        l2_pol = qwen4::moe_small_l2_evict_first();
        chunk_k = (words <= 16) ? 4 : ((words <= 32) ? 2 : 1);
        chunks_per_blk = (words <= 16) ? 2 : ((words <= 32) ? 4 : 8);
        const int u4 = words >> 1;
        const int total_u4 = chunk_k * u4;
        const size_t stride_u4 = (static_cast<size_t>(n_tiles) * static_cast<size_t>(words)) >> 2;
        const uint4* base_u4 = reinterpret_cast<const uint4*>(
            static_cast<const uint32_t*>(data) + (static_cast<size_t>(b_begin * 8) * n_tiles + n_tile_base) * words);

        active_ld = lane < total_u4;
        const int dk_ld = active_ld ? (lane / u4) : 0;
        const int q_ld = active_ld ? (lane - dk_ld * u4) : 0;
        const int dst_off = dk_ld * (2 * words) + q_ld * 4;
#if defined(__HIP_PLATFORM_AMD__)
        sa0 = &s_w0[dst_off];
        sa1 = &s_w1[dst_off];
#else
        sa0 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w0[dst_off]));
        sa1 = static_cast<uint32_t>(__cvta_generic_to_shared(&s_w1[dst_off]));
#endif
        src_ld = base_u4 + static_cast<size_t>(dk_ld) * stride_u4 + q_ld;
        chunk_step_u4 = static_cast<size_t>(chunk_k) * stride_u4;

        if (active_ld) cp_async_cg_16_sa(sa0, src_ld, l2_pol);
        qwen4::cp_async_commit();
        src_ld += chunk_step_u4;
    }
};

template<int RM, class OnBlock>
__device__ __forceinline__ void stream_nt2_blocks(
    int words, int b_cnt, int lane, int cnt,
    Nt2AsyncState& as,
    uint32_t (&s_w0)[128], uint32_t (&s_w1)[128],
    const uint32_t (*s_a)[RM][32],
    OnBlock&& on_block
) {
    const int lk_half = lane & 1;
    const int chunk_k = as.chunk_k;
    const int num_chunks = b_cnt * as.chunks_per_blk;
    int32_t acc[2][RM] = {};

    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int cur = c & 1;
        uint32_t* cur_w = cur ? s_w1 : s_w0;

        if (c + 1 < num_chunks) {
            if (as.active_ld) cp_async_cg_16_sa(cur ? as.sa0 : as.sa1, as.src_ld, as.l2_pol);
            qwen4::cp_async_commit();
            as.src_ld += as.chunk_step_u4;
            qwen4::cp_async_wait<1>();
        } else {
            qwen4::cp_async_wait<0>();
        }
        __syncwarp();

        const int bl = (c * chunk_k) >> 3;
        const int j_base = (c * chunk_k) & 7;

        #pragma unroll 1
        for (int dk = 0; dk < chunk_k; ++dk) {
            const int a_off = (j_base + dk) * 4 + lk_half * 2;
            const uint32_t* pair_base = cur_w + dk * (2 * words);

            #pragma unroll 2
            for (int n = 0; n < 2; ++n) {
                uint32_t w0, w1;
                decode8(pair_base + n * words, words, lane * 8, w0, w1);
                if (words >= 40) {
                    w0 ^= 0x80808080u;
                    w1 ^= 0x80808080u;
                }

                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (RM == 1 || r < cnt) {
                        const uint2 a2 = *reinterpret_cast<const uint2*>(&s_a[bl][r][a_off]);
                        acc[n][r] = proj_detail::dp4a_s8(w0, a2.x, acc[n][r]);
                        acc[n][r] = proj_detail::dp4a_s8(w1, a2.y, acc[n][r]);
                    }
                }
            }
        }
        if (c + 2 < num_chunks) __syncwarp();

        if (j_base + chunk_k == 8) {
            int32_t blk[2][RM];
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (RM == 1 || r < cnt) {
                    blk[0][r] = acc[0][r] + __shfl_xor_sync(0xffffffffu, acc[0][r], 1);
                    blk[1][r] = acc[1][r] + __shfl_xor_sync(0xffffffffu, acc[1][r], 1);
                    acc[0][r] = 0;
                    acc[1][r] = 0;
                }
            }
            on_block(bl, blk);
        }
    }
}

struct RouteGroup {
    int expert, count, total;
    uint64_t items;
};

template<int Mode, int Rows>
__device__ __forceinline__ RouteGroup select_group(const int32_t* topk_idx, int M, int g) {
    __shared__ RouteGroup group;
    const int lane = threadIdx.x & 31;
    if constexpr (Mode < 0) {
        return {topk_idx[g], 1, M, static_cast<uint64_t>(g)};
    } else if (threadIdx.x < 32) {
        int e, count, total;
        uint64_t items;
        const bool active = qwen4::moe_small_group_warp<Mode, Rows>(
            topk_idx, M, g, lane, e, count, items, total);
        if (lane == 0) {
            if (active) group = {e, count, total, items};
            else group = {-1, 0, 0, 0};
        }
    }
    __syncthreads();
    return group;
}

// Overlap inline A8 quantization with the first weight load for one token. Larger
// batches reuse prequantized activations and group routes to the same expert.

template<bool UniformInSigns, int GROUP_MODE>
__global__ __launch_bounds__(256, 4)
void moe_fitq_small_gu_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ a_x,     // [T, H] if UniformInSigns else [M, H]
    float2* __restrict__ meta_x,       // T=1 stores one copy per split-K output tile
    const int32_t* __restrict__ topk_idx,
    const View* __restrict__ gu_views,
    const View* __restrict__ dn_views,
    int32_t* __restrict__ partial,      // [M, n128_i, n_blocks, 2, 128]
    int8_t* __restrict__ a_down,        // [M, MOE_I]
    float2* __restrict__ meta_down,     // [M, n128_i]
    int32_t* __restrict__ counters,     // [M * n128_i]
    int M, int K, int H, int MOE_I
) {
    constexpr bool IS_T1 = GROUP_MODE < 0;
    constexpr int RM = IS_T1 ? 1 : 4;
    constexpr int B_STAGE = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ln = lane >> 1;
    const int lk_half = lane & 1;

    const int sp_id = static_cast<int>(blockIdx.x);
    const int sp = static_cast<int>(gridDim.x);
    const int g128 = static_cast<int>(blockIdx.y);
    const int g = static_cast<int>(blockIdx.z);
    const int n128_i = MOE_I >> 7;
    const int n_blocks = H >> 7;

    const auto group = select_group<GROUP_MODE, RM>(topk_idx, M, g);
    const int e = group.expert;
    if (e < 0) return;
    const int cnt = IS_T1 ? 1 : group.count;
    const uint64_t items_pk = IS_T1 ? static_cast<uint64_t>(g) : group.items;
    const void* gu_data = gu_views[e].data;
    const int words = gu_views[e].words;

    const int is_up = wid >> 2;
    const int wn = wid & 3;
    const int n_tiles = (2 * MOE_I) >> 4;
    const int n_tile_base = (is_up * n128_i + g128) * 8 + wn * 2;
    const int b_begin = (n_blocks * sp_id) / sp;
    const int b_end = (n_blocks * (sp_id + 1)) / sp;

    alignas(16) __shared__ uint32_t s_w[2][8][128];
    alignas(16) __shared__ uint32_t s_a[B_STAGE][RM][32];

    for (int b_chunk = b_begin; b_chunk < b_end; b_chunk += B_STAGE) {
        const int b_cnt = min(B_STAGE, b_end - b_chunk);
        Nt2AsyncState as;
        as.init_prefetch0(gu_data, words, n_tiles, n_tile_base, b_chunk, lane, s_w[0][wid], s_w[1][wid]);

        if constexpr (IS_T1) {
            if (wid < b_cnt) {
                const int b = b_chunk + wid;
                const int col = b * 128 + lane * 4;
                float v[4];
                proj_detail::load_half4_f32(x + col, v);
                uint32_t packed;
                float2 meta;
                proj_detail::quantize_block128(v, gu_views[e].in_signs, col, lane, packed, meta);
                s_a[wid][0][lane] = packed;
                if (lane == 0) {
                    stcg_f2(&meta_x[(static_cast<size_t>(g) * n128_i + g128) * n_blocks + b], meta);
                }
            }
        } else {
            const int total_u32 = cnt * b_cnt * 32;
            for (int idx = tid; idx < total_u32; idx += 256) {
                const int wc = idx & 31;
                const int tmp = idx >> 5;
                const int bl = tmp % b_cnt;
                const int r = tmp / b_cnt;
                const int m = qwen4::moe_small_unpack_item(items_pk, r);
                const int a_row = UniformInSigns ? (m / K) : m;
                s_a[bl][r][wc] = *reinterpret_cast<const uint32_t*>(
                    a_x + static_cast<size_t>(a_row) * H + (b_chunk + bl) * 128 + wc * 4);
            }
        }
        __syncthreads();

        auto write_blk = [&](int bl, const int32_t (&blk)[2][RM]) __attribute__((always_inline)) {
            if (lk_half == 0) {
                const int b = b_chunk + bl;
                const int col_off = is_up * 128 + wn * 32 + ln;
                #pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (r < cnt) {
                        const int m = qwen4::moe_small_unpack_item(items_pk, r);
                        int32_t* p = partial + ((static_cast<size_t>(m) * n128_i + g128) * n_blocks + b) * 256 + col_off;
                        stcg_s32(p, blk[0][r]);
                        stcg_s32(p + 16, blk[1][r]);
                    }
                }
            }
        };

        stream_nt2_blocks<RM>(words, b_cnt, lane, cnt, as, s_w[0][wid], s_w[1][wid], s_a, write_blk);
        if (b_chunk + B_STAGE < b_end) __syncthreads();
    }
    __syncthreads();

    __shared__ int s_is_last;
    const int cnt_idx = g * n128_i + g128;
    if (tid == 0) {
        s_is_last = (qwen4::moe_small_atomic_inc_acq_rel(&counters[cnt_idx]) + 1 == sp);
        if (s_is_last) stcg_s32(&counters[cnt_idx], 0);
    }
    __syncthreads();

    if (!s_is_last) return;

    // One pair of warps per route. Both projections reduce in ascending K-block order.
    static_assert(RM <= 4);
    alignas(16) __shared__ float up[RM][128];
    const int r = wid >> 1;
    const int m = qwen4::moe_small_unpack_item(items_pk, r);
    const int col = g128 * 128 + lane * 4;
    float v[4];
    if (r < cnt) {
        const View gu = gu_views[e];
        const int plane = wid & 1;
        const int out_col = plane * MOE_I + col;
        const float4 scale = *reinterpret_cast<const float4*>(gu.scales + out_col);
        const int a_row = UniformInSigns ? (m / K) : m;
        const int meta_row = IS_T1 ? m * n128_i + g128 : a_row;
        const float2* m_base = meta_x + static_cast<size_t>(meta_row) * n_blocks;
        const int32_t* p_base = partial + (static_cast<size_t>(m) * n128_i + g128) * n_blocks * 256
                                + plane * 128 + lane * 4;

        float dot[4] = {};
        float bias = 0.0f;
        // Reduce in ascending block order and keep the final scaling rounded before had128.
        #pragma unroll 16
        for (int b = 0; b < n_blocks; ++b) {
            const float2 bm = IS_T1 ? ldcg_f2(m_base + b) : m_base[b];
            const int4 q = ldcg_i4(p_base + b * 256);
            dot[0] = fmaf(bm.x, static_cast<float>(q.x), dot[0]);
            dot[1] = fmaf(bm.x, static_cast<float>(q.y), dot[1]);
            dot[2] = fmaf(bm.x, static_cast<float>(q.z), dot[2]);
            dot[3] = fmaf(bm.x, static_cast<float>(q.w), dot[3]);
            bias += bm.y;
        }
        const float c_eff = centre(gu.words) - (gu.words >= 40 ? 128.0f : 0.0f);
        v[0] = proj_detail::fmul_rn(scale.x * gu.unit, fmaf(-c_eff, bias, dot[0]));
        v[1] = proj_detail::fmul_rn(scale.y * gu.unit, fmaf(-c_eff, bias, dot[1]));
        v[2] = proj_detail::fmul_rn(scale.z * gu.unit, fmaf(-c_eff, bias, dot[2]));
        v[3] = proj_detail::fmul_rn(scale.w * gu.unit, fmaf(-c_eff, bias, dot[3]));
        proj_detail::had128(v, lane);
        proj_detail::apply_signs4(v, gu.out_signs, out_col);
        if (plane) *reinterpret_cast<float4*>(&up[r][lane * 4]) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (r < cnt && !(wid & 1)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = (v[j] / (1.0f + expf(-v[j]))) * up[r][lane * 4 + j];
            v[j] = __half2float(__float2half(y));
        }
        uint32_t packed;
        float2 dm;
        proj_detail::quantize_block128(v, dn_views[e].in_signs, col, lane, packed, dm);
        *reinterpret_cast<uint32_t*>(a_down + static_cast<size_t>(m) * MOE_I + col) = packed;
        if (lane == 0) meta_down[static_cast<size_t>(m) * n128_i + g128] = dm;
    }
}

// Down Kernel: NT=2 (WK=2 for T=1 w/ MOE_I>=256, WK=1 otherwise) + weighted reduction

template<int GROUP_MODE, int WK>
__global__ __launch_bounds__((4 * WK) * 32, WK == 2 ? 4 : 8)
void moe_fitq_small_down_kernel(
    const int8_t* __restrict__ a_down,      // [M, MOE_I]
    const float2* __restrict__ meta_down,   // [M, MOE_I/128]
    const int32_t* __restrict__ topk_idx,   // [T, K]
    const float* __restrict__ topk_w,       // [T, K]
    const View* __restrict__ dn_views,      // [E]
    float* __restrict__ down_out,           // [M, H]
    float* __restrict__ out,                // [T, H]
    int32_t* __restrict__ counters,         // [H / 128]
    int T, int K, int MOE_I, int H
) {
    constexpr bool IS_T1 = (GROUP_MODE < 0);
    constexpr int RM = IS_T1 ? 1 : 4;
    constexpr int TOTAL_W = 4 * WK;
    constexpr int MAX_B = 4;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ln = lane >> 1;
    const int lk_half = lane & 1;

    const int g128 = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(blockIdx.y);
    const int M = T * K;
    const int n_blocks = MOE_I >> 7;

    const auto group = select_group<GROUP_MODE, RM>(topk_idx, M, g);
    const int e = group.expert;
    if (e < 0) return;
    const int cnt = IS_T1 ? 1 : group.count;
    const uint64_t items_pk = IS_T1 ? static_cast<uint64_t>(g) : group.items;
    const void* dn_data = dn_views[e].data;
    const int words = dn_views[e].words;
    const int wn = wid & 3;
    const int wk = wid >> 2;
    const int n_tiles = H >> 4;
    const int n_tile_base = g128 * 8 + wn * 2;
    const int b_begin = (WK == 2) ? ((n_blocks * wk) / 2) : 0;
    const int b_end = (WK == 2) ? ((n_blocks * (wk + 1)) / 2) : n_blocks;
    const int b_cnt = b_end - b_begin;

    alignas(16) __shared__ union {
        struct {
            uint32_t w[2][TOTAL_W][128];
            uint32_t a[MAX_B][RM][32];
            float2 meta[MAX_B][RM];
        } work;
        float y[WK == 1 ? RM : 1][128];
    } smem;
    alignas(16) __shared__ int32_t s_blk[WK == 2 ? MAX_B : 1][WK == 2 ? 128 : 1];

    Nt2AsyncState as;
    if (b_cnt > 0) {
        as.init_prefetch0(dn_data, words, n_tiles, n_tile_base, b_begin, lane,
                          smem.work.w[0][wid], smem.work.w[1][wid]);
    }

    const int total_u32 = cnt * n_blocks * 32;
    for (int idx = tid; idx < total_u32; idx += TOTAL_W * 32) {
        const int wc = idx & 31;
        const int tmp = idx >> 5;
        const int b = tmp % n_blocks;
        const int r = tmp / n_blocks;
        const int m = IS_T1 ? g : qwen4::moe_small_unpack_item(items_pk, r);
        smem.work.a[b][r][wc] = *reinterpret_cast<const uint32_t*>(
            a_down + static_cast<size_t>(m) * MOE_I + b * 128 + wc * 4);
    }
    if (tid < cnt * n_blocks) {
        const int b = tid % n_blocks;
        const int r = tid / n_blocks;
        const int m = IS_T1 ? g : qwen4::moe_small_unpack_item(items_pk, r);
        smem.work.meta[b][r] = meta_down[static_cast<size_t>(m) * n_blocks + b];
    }
    __syncthreads();

    float dot[WK == 1 ? 2 : 1][WK == 1 ? RM : 1] = {};
    float bias[WK == 1 ? RM : 1] = {};

    auto on_blk = [&](int bl, const int32_t (&blk)[2][RM]) __attribute__((always_inline)) {
        if constexpr (WK == 1) {
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (IS_T1 || r < cnt) {
                    const float2 bm = smem.work.meta[bl][r];
                    dot[0][r] = fmaf(bm.x, static_cast<float>(blk[0][r]), dot[0][r]);
                    dot[1][r] = fmaf(bm.x, static_cast<float>(blk[1][r]), dot[1][r]);
                    bias[r] += bm.y;
                }
            }
        } else {
            if (lk_half == 0) {
                s_blk[b_begin + bl][wn * 32 + ln]      = blk[0][0];
                s_blk[b_begin + bl][wn * 32 + 16 + ln] = blk[1][0];
            }
        }
    };

    if (b_cnt > 0) {
        stream_nt2_blocks<RM>(
            words, b_cnt, lane, cnt, as,
            smem.work.w[0][wid], smem.work.w[1][wid], &smem.work.a[b_begin], on_blk);
    }
    __syncthreads();

    const View dn = dn_views[e];
    const float c_eff = (dn.words >= 40) ? (centre(dn.words) - 128.0f) : centre(dn.words);
    const int out_col = g128 * 128 + lane * 4;

    if constexpr (WK == 1) {
        if (lk_half == 0) {
            const int out_n0 = n_tile_base * 16 + ln;
            const int out_n1 = out_n0 + 16;
            const float su0 = dn.scales[out_n0] * dn.unit;
            const float su1 = dn.scales[out_n1] * dn.unit;
            #pragma unroll
            for (int r = 0; r < RM; ++r) {
                if (IS_T1 || r < cnt) {
                    smem.y[r][wid * 32 + ln]      = proj_detail::fmul_rn(su0, fmaf(-c_eff, bias[r], dot[0][r]));
                    smem.y[r][wid * 32 + 16 + ln] = proj_detail::fmul_rn(su1, fmaf(-c_eff, bias[r], dot[1][r]));
                }
            }
        }
        __syncthreads();
        for (int r = wid; r < cnt; r += 4) {
            const float4 p = *reinterpret_cast<const float4*>(&smem.y[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            proj_detail::had128(v, lane);
            proj_detail::apply_signs4(v, dn.out_signs, out_col);
            const int m = IS_T1 ? g : qwen4::moe_small_unpack_item(items_pk, r);
            qwen4::moe_small_stcg_f4(down_out + static_cast<size_t>(m) * H + out_col, make_float4(v[0], v[1], v[2], v[3]));
        }
    } else {
        if (wid == 0) {
            const float4 sc4 = *reinterpret_cast<const float4*>(dn.scales + out_col);
            float d4[4] = {}, bs = 0.0f;
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < n_blocks) {
                    const float2 bm = smem.work.meta[b][0];
                    const int4 q = *reinterpret_cast<const int4*>(&s_blk[b][lane * 4]);
                    d4[0] = fmaf(bm.x, static_cast<float>(q.x), d4[0]);
                    d4[1] = fmaf(bm.x, static_cast<float>(q.y), d4[1]);
                    d4[2] = fmaf(bm.x, static_cast<float>(q.z), d4[2]);
                    d4[3] = fmaf(bm.x, static_cast<float>(q.w), d4[3]);
                    bs += bm.y;
                }
            }
            float v[4] = {
                proj_detail::fmul_rn(sc4.x * dn.unit, fmaf(-c_eff, bs, d4[0])),
                proj_detail::fmul_rn(sc4.y * dn.unit, fmaf(-c_eff, bs, d4[1])),
                proj_detail::fmul_rn(sc4.z * dn.unit, fmaf(-c_eff, bs, d4[2])),
                proj_detail::fmul_rn(sc4.w * dn.unit, fmaf(-c_eff, bs, d4[3])),
            };
            proj_detail::had128(v, lane);
            proj_detail::apply_signs4(v, dn.out_signs, out_col);
            qwen4::moe_small_stcg_f4(down_out + static_cast<size_t>(g) * H + out_col, make_float4(v[0], v[1], v[2], v[3]));
        }
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (tid == 0) {
        s_is_last = (qwen4::moe_small_atomic_inc_acq_rel(&counters[g128]) + 1 == group.total);
        if (s_is_last) stcg_s32(&counters[g128], 0);
    }
    __syncthreads();

    if (s_is_last) {
        for (int t = wid; t < T; t += TOTAL_W) {
            const float* wt = topk_w + static_cast<size_t>(t) * K;
            const float* rb = down_out + static_cast<size_t>(t) * K * H + out_col;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (K == 8) {
                float ws[8];
                float4 vals[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) ws[k] = wt[k];
                #pragma unroll
                for (int k = 0; k < 8; ++k) vals[k] = qwen4::moe_small_ldcg_f4(rb + static_cast<size_t>(k) * H);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc.x += ws[k] * vals[k].x;
                    acc.y += ws[k] * vals[k].y;
                    acc.z += ws[k] * vals[k].z;
                    acc.w += ws[k] * vals[k].w;
                }
            } else {
                for (int k = 0; k < K; ++k) {
                    const float w = wt[k];
                    const float4 v = qwen4::moe_small_ldcg_f4(rb + static_cast<size_t>(k) * H);
                    acc.x += w * v.x;
                    acc.y += w * v.y;
                    acc.z += w * v.z;
                    acc.w += w * v.w;
                }
            }
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * H + out_col) = acc;
        }
    }
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

} // namespace detail

inline bool try_run_moe(
    cudaStream_t stream,
    const __half* x,
    const int32_t* topk_idx,
    const float* topk_w,
    const View* gu_views,
    const View* dn_views,
    void* partial_buf, size_t partial_bytes,
    void* a_scratch, size_t a_scratch_bytes,
    float* down_out,
    float* out,
    int32_t* gu_counters, size_t gu_counters_bytes,
    int32_t* down_counters, size_t down_counters_bytes,
    int T, int H, int MOE_I, int K,
    const uint32_t* uniform_gu_in_signs
) {
    const int M = T * K;
    if (T < 1 || T > kMaxT || K < 1 || M > kMaxM) return false;
    if (H <= 0 || MOE_I <= 0 || MOE_I > 512 || (H & 127) != 0 || (MOE_I & 127) != 0) return false;
    if (!partial_buf || !a_scratch || !gu_counters || !down_counters) return false;

    const int n_blocks = H >> 7;
    const int n128_i = MOE_I >> 7;

    if (gu_counters_bytes < static_cast<size_t>(M) * n128_i * sizeof(int32_t)) return false;
    if (down_counters_bytes < static_cast<size_t>(n_blocks) * sizeof(int32_t)) return false;

    const size_t p_bytes = detail::align256(static_cast<size_t>(M) * (2 * MOE_I) * n_blocks * sizeof(int32_t));
    const size_t m_gu_bytes = (T == 1)
        ? detail::align256(static_cast<size_t>(M) * n128_i * n_blocks * sizeof(float2))
        : 0u;
    if (partial_bytes < p_bytes + m_gu_bytes) return false;

    const size_t a_dn_bytes = detail::align256(static_cast<size_t>(M) * MOE_I);
    const size_t m_dn_bytes = detail::align256(static_cast<size_t>(M) * n128_i * sizeof(float2));
    const size_t a_rows = (T == 1) ? 0u : static_cast<size_t>(uniform_gu_in_signs ? T : M);
    const size_t a_x_bytes = detail::align256(a_rows * H);
    const size_t m_x_bytes = detail::align256(a_rows * n_blocks * sizeof(float2));
    if (a_scratch_bytes < a_dn_bytes + m_dn_bytes + a_x_bytes + m_x_bytes) return false;

    auto* p_base = static_cast<uint8_t*>(partial_buf);
    int32_t* p_ptr = reinterpret_cast<int32_t*>(p_base);
    float2* m_gu_ptr = reinterpret_cast<float2*>(p_base + p_bytes);

    auto* a_base = static_cast<uint8_t*>(a_scratch);
    int8_t* a_dn_ptr = reinterpret_cast<int8_t*>(a_base);
    float2* m_dn_ptr = reinterpret_cast<float2*>(a_base + a_dn_bytes);
    int8_t* a_x_ptr = reinterpret_cast<int8_t*>(a_base + a_dn_bytes + m_dn_bytes);
    float2* m_x_ptr = reinterpret_cast<float2*>(a_base + a_dn_bytes + m_dn_bytes + a_x_bytes);

    if (T == 1) {
        const int sp = std::min(8, n_blocks);
        detail::moe_fitq_small_gu_kernel<false, -1><<<dim3(sp, n128_i, K), 256, 0, stream>>>(
            x, nullptr, m_gu_ptr, topk_idx, gu_views, dn_views, p_ptr, a_dn_ptr, m_dn_ptr, gu_counters,
            M, K, H, MOE_I);
        check_cuda(cudaGetLastError(), "moe_fitq_small_gu_kernel(T=1)");

        if (n128_i >= 2) {
            detail::moe_fitq_small_down_kernel<-1, 2><<<dim3(n_blocks, K), 256, 0, stream>>>(
                a_dn_ptr, m_dn_ptr, topk_idx, topk_w, dn_views, down_out, out, down_counters,
                1, K, MOE_I, H);
            check_cuda(cudaGetLastError(), "moe_fitq_small_down_kernel(T=1,WK=2)");
        } else {
            detail::moe_fitq_small_down_kernel<-1, 1><<<dim3(n_blocks, K), 128, 0, stream>>>(
                a_dn_ptr, m_dn_ptr, topk_idx, topk_w, dn_views, down_out, out, down_counters,
                1, K, MOE_I, H);
            check_cuda(cudaGetLastError(), "moe_fitq_small_down_kernel(T=1,WK=1)");
        }
        return true;
    }

    const int sp = std::min((T == 3 || T == 4) ? 8 : 4, n_blocks);
    proj_detail::quantize_expert_inputs(stream, x, gu_views, topk_idx, uniform_gu_in_signs,
                                        T, K, H, a_x_ptr, m_x_ptr);

    auto launch_batch = [&](auto uniform_tag, auto gm_tag) {
        constexpr bool Uniform = decltype(uniform_tag)::value;
        constexpr int GM = decltype(gm_tag)::value;
        detail::moe_fitq_small_gu_kernel<Uniform, GM><<<dim3(sp, n128_i, M), 256, 0, stream>>>(
            nullptr, a_x_ptr, m_x_ptr, topk_idx, gu_views, dn_views, p_ptr, a_dn_ptr, m_dn_ptr, gu_counters,
            M, K, H, MOE_I);
        check_cuda(cudaGetLastError(), "moe_fitq_small_gu_kernel");

        detail::moe_fitq_small_down_kernel<GM, 1><<<dim3(n_blocks, M), 128, 0, stream>>>(
            a_dn_ptr, m_dn_ptr, topk_idx, topk_w, dn_views, down_out, out, down_counters,
            T, K, MOE_I, H);
        check_cuda(cudaGetLastError(), "moe_fitq_small_down_kernel(batch)");
    };

    if (uniform_gu_in_signs) {
        if (M <= 32) launch_batch(std::true_type{}, std::integral_constant<int, 0>{});
        else launch_batch(std::true_type{}, std::integral_constant<int, 1>{});
    } else {
        if (M <= 32) launch_batch(std::false_type{}, std::integral_constant<int, 0>{});
        else launch_batch(std::false_type{}, std::integral_constant<int, 1>{});
    }
    return true;
}

} // namespace routed_small
} // namespace fitq
