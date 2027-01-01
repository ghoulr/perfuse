#pragma once

#include <algorithm>
#include <cstdint>
#include "qwen4_mma.cuh"
#include "qwen4_moe_small.cuh"
#include "qwen4_moe.cuh"

namespace qwen4 {

// Up to 32 rows produce at most 256 routes. Bucket them into 16-row tiles
// while preserving the decode kernel's split and accumulation order.
constexpr int MOE_WIDE_ROWS = 32;
constexpr int MOE_WIDE_K = 8;
constexpr int MOE_WIDE_ROUTES = MOE_WIDE_ROWS * MOE_WIDE_K;
constexpr int MOE_WIDE_BM = 16;
constexpr int MOE_WIDE_TAIL_SPLIT_HI = 180;
static_assert(MOE_WIDE_ROUTES == 256);

struct MoeWideScratch {
    int sorted_m[MOE_WIDE_ROUTES];
    struct Tile { int expert, start, count; } tiles[MOE_WIDE_ROUTES];
    int total_tiles, hot_tiles, splits, jobs;
    int counters[MOE_WIDE_TAIL_SPLIT_HI * 4];
};

__global__ void moe_wide_bucket_kernel(const int32_t* __restrict__ topk_idx,
                                       MoeWideScratch* __restrict__ sc, int routes) {
    constexpr int BM = MOE_WIDE_BM;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    __shared__ int32_t s_cnt[MOE_WIDE_ROUTES];
    __shared__ int32_t s_cursor[MOE_WIDE_ROUTES];
    __shared__ int32_t s_warp_end[4][8];

    s_cnt[tid] = 0;
    __syncthreads();

    const int expert = tid < routes ? topk_idx[tid] : 0;
    if (tid < routes) atomicAdd(&s_cnt[expert], 1);
    __syncthreads();

    const int cnt = s_cnt[tid];
    const int nt = (cnt + BM - 1) / BM;
    // Schedule multi-tile experts first for L2 reuse, then large single tiles,
    // then tiny tiles last to minimize wave tail bubbles.
    const int tier = (cnt > BM) ? 1 : (cnt > (BM / 2) ? 2 : 3);
    int sizes[4] = {cnt, tier == 1 ? nt : 0, tier == 2 ? nt : 0, tier == 3 ? nt : 0};
    int offsets[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int end = moe_warp_prefix<32>(sizes[i], lane);
        if (lane == 31) s_warp_end[i][wid] = end;
        offsets[i] = end - sizes[i];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int sum = lane < 8 ? s_warp_end[i][lane] : 0;
            sum = moe_warp_prefix<8>(sum, lane);
            if (lane < 8) s_warp_end[i][lane] = sum;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (wid > 0) offsets[i] += s_warp_end[i][wid - 1];
    }

    const int row_off = offsets[0];
    const int hot = s_warp_end[1][7];
    const int med = s_warp_end[2][7];
    const int total_tiles = hot + med + s_warp_end[3][7];
    const int tile_off = (tier == 1) ? offsets[1]
                       : (tier == 2) ? (hot + offsets[2])
                                     : (hot + med + offsets[3]);

    s_cursor[tid] = row_off;
    for (int t = 0; t < nt; ++t) {
        sc->tiles[tile_off + t] = {tid, row_off + t * BM, min(BM, cnt - t * BM)};
    }
    if (tid == 0) {
#if defined(__HIP_PLATFORM_AMD__)
        // 40 CUs x 2 CTAs/CU = 80 CTAs/wave (20 tiles/wave at gridDim.x=4).
        // Split K only when total_tiles under-fills a wave; otherwise keep
        // splits=1 so all 8 K-partials stay in LDS without global traffic.
        int splits = 1;
        if (total_tiles <= 5) splits = 8;
        else if (total_tiles <= 10) splits = 4;
        else if (total_tiles <= 20) splits = 2;
#else
        // Fill idle SMs on concentrated routes and shorten the second
        // wave when only a few tiles would spill past 128.
        int splits = 1;
        if (total_tiles <= 32) splits = 8;
        else if (total_tiles <= 64) splits = 4;
        else if (total_tiles > 128 && total_tiles <= MOE_WIDE_TAIL_SPLIT_HI) splits = 2;
#endif
        sc->total_tiles = total_tiles;
        sc->hot_tiles = hot;
        sc->splits = splits;
        sc->jobs = total_tiles * splits;
    }
    for (int i = tid; i < MOE_WIDE_TAIL_SPLIT_HI * 4; i += blockDim.x) sc->counters[i] = 0;
    __syncthreads();
    if (tid < routes) sc->sorted_m[atomicAdd(&s_cursor[expert], 1)] = tid;
}

// XOR-swizzled input pair Hadamard into 16x128 fp16 tile (bank-conflict-free
// for both STS.64 and ldmatrix.x4, exact 8 KiB smem without row padding).
__device__ __forceinline__ void moe_wide_xform128_pair_swz(
    const fp16* __restrict__ x_row,
    const fp16* __restrict__ suh_g,
    const fp16* __restrict__ suh_u,
    fp16* dst_g_row,
    fp16* dst_u_row,
    int row_swz,
    int lane
) {
    struct alignas(8) Half4 { __half2 lo, hi; };
    auto xp = *reinterpret_cast<const Half4*>(x_row + lane * 4);
    auto sg = *reinterpret_cast<const Half4*>(suh_g + lane * 4);
    auto su = *reinterpret_cast<const Half4*>(suh_u + lane * 4);
    float2 g0 = __half22float2(__hmul2(xp.lo, sg.lo));
    float2 g1 = __half22float2(__hmul2(xp.hi, sg.hi));
    float2 u0 = __half22float2(__hmul2(xp.lo, su.lo));
    float2 u1 = __half22float2(__hmul2(xp.hi, su.hi));
    float vg[4] = {g0.x, g0.y, g1.x, g1.y};
    float vu[4] = {u0.x, u0.y, u1.x, u1.y};
    moe_grouped_had128_pair(vg, vu, lane);
    const int sw_col = (((lane >> 1) ^ row_swz) << 3) | ((lane & 1) << 2);
    *reinterpret_cast<Half4*>(dst_g_row + sw_col) =
        Half4{__floats2half2_rn(vg[0], vg[1]), __floats2half2_rn(vg[2], vg[3])};
    *reinterpret_cast<Half4*>(dst_u_row + sw_col) =
        Half4{__floats2half2_rn(vu[0], vu[1]), __floats2half2_rn(vu[2], vu[3])};
}

// Each CTA handles one or more of the eight K partitions. With a single
// CTA, all eight sums stay in shared memory. Otherwise the last CTA to
// finish reads the partials in the same order as the small decode kernel.
template<int Rate2>
#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(256, 4)
#endif
void moe_wide_gate_up_kernel(
    const fp16* __restrict__ x,
    MoeWideScratch* __restrict__ sc,
    const uint32_t* const* __restrict__ trs_g,
    const fp16* const* __restrict__ suhs_g,
    const fp16* const* __restrict__ svhs_g,
    const uint32_t* const* __restrict__ trs_u,
    const fp16* const* __restrict__ suhs_u,
    const fp16* const* __restrict__ svhs_u,
    const fp16* const* __restrict__ suhs_d,
    float* __restrict__ partial,
    fp16* __restrict__ x_rot_down
) {
    constexpr int H = 2048, I = 512, K = MOE_WIDE_K;
    const int total_jobs = sc->jobs;
    const int job_id = blockIdx.y;
    if (job_id >= total_jobs) return;

    const int sp_cta = sc->splits;
    const int tile_id = (sp_cta == 1) ? job_id : (job_id / sp_cta);
    const int sp_sub  = (sp_cta == 1) ? 0      : (job_id - tile_id * sp_cta);
    const int splits_per_cta = (sp_cta == 1) ? 8 : (8 / sp_cta);
    const int sp_begin = sp_sub * splits_per_cta;
    const int sp_end = sp_begin + splits_per_cta;

    constexpr int TOTAL_W = 8;
    constexpr int NT = 2;
    constexpr int STEP = 4 * Rate2;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = wid >> 2;
    const int w_local = wid & 3;
    const int n_block = blockIdx.x;
    const int n128 = I >> 7;

    __shared__ alignas(16) union {
        fp16 a[2][16][128]; // 8,192 B (XOR-swizzled)
        int is_last;        // 4 B (reused only after K-loop finishes)
    } u_a;
    __shared__ alignas(16) float s_c[2][16][128]; // 16,384 B

    const auto tile = sc->tiles[tile_id];
    const int e = tile.expert, row_start = tile.start, row_count = tile.count;
    const bool cold_tile = tile_id >= sc->hot_tiles;

    const int r0_tok = (wid < row_count) ? (sc->sorted_m[row_start + wid] / K) : -1;
    const int r1_tok = (wid + 8 < row_count) ? (sc->sorted_m[row_start + wid + 8] / K) : -1;
    const uint32_t tok_pk = (static_cast<uint32_t>(r0_tok) & 0xffffu) | (static_cast<uint32_t>(r1_tok) << 16);

    const fp16* suh_g = suhs_g[e];
    const fp16* suh_u = suhs_u[e];
    const uint32_t* tr = is_up ? trs_u[e] : trs_g[e];
    const int cols = I >> 4;
    const int n_tile_base = n_block * 8 + w_local * NT;
    const size_t k_stride = static_cast<size_t>(cols) * STEP;

    #pragma unroll 1
    for (int sp = sp_begin; sp < sp_end; ++sp) {
#if defined(__HIP_PLATFORM_AMD__)
        amd_wmma::F32x8 sp_sum_w[NT] = {};
#else
        float sp_sum[NT][2][4] = {};
#endif

        #pragma unroll
        for (int kb_sub = 0; kb_sub < 2; ++kb_sub) {
            const int kb = sp * 2 + kb_sub;
            const int k0 = kb * 8;
            const uint32_t* tile_ptr = tr + (static_cast<size_t>(k0) * cols + n_tile_base) * STEP
                                     + exl3::mul1_sub4_word<Rate2>(lane);

            uint32_t w0 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr)        : *tile_ptr;
            uint32_t w1 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr + STEP) : *(tile_ptr + STEP);

            #pragma unroll 1
            for (int ri = 0; ri < 2; ++ri) {
                const int tok = (ri == 0) ? static_cast<int16_t>(tok_pk & 0xffffu)
                                          : static_cast<int16_t>(tok_pk >> 16);
                const int r = wid + ri * 8;
                if (tok >= 0) {
                    moe_wide_xform128_pair_swz(
                        x + static_cast<size_t>(tok) * H + kb * 128,
                        suh_g + kb * 128, suh_u + kb * 128,
                        u_a.a[0][r], u_a.a[1][r], wid, lane);
                } else {
                    const int sw_col = (((lane >> 1) ^ wid) << 3) | ((lane & 1) << 2);
                    *reinterpret_cast<uint2*>(&u_a.a[0][r][sw_col]) = make_uint2(0, 0);
                    *reinterpret_cast<uint2*>(&u_a.a[1][r][sw_col]) = make_uint2(0, 0);
                }
            }
            __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
            const int r16 = lane & 15;
            const int r_swz = lane & 7;
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const amd_wmma::F16x16 f0 = amd_wmma::load_f16(
                    &u_a.a[is_up][r16][((ks * 2) ^ r_swz) << 3],
                    &u_a.a[is_up][r16][((ks * 2 + 1) ^ r_swz) << 3]);
                const bool has_next = (ks + 1 < 8);
                if (has_next) tile_ptr += k_stride;
                uint32_t b0[4], b1[4];
                exl3::decode_mul1_sub4_warp<Rate2>(w0, lane, b0);
                if (has_next) w0 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr) : *tile_ptr;
                const amd_wmma::F16x16 bf0 = amd_wmma::pack_mul1_b16(b0[0], b0[1], b0[2], b0[3], lane);
                sp_sum_w[0] = amd_wmma::mma_exact(f0, bf0, sp_sum_w[0]);
                exl3::decode_mul1_sub4_warp<Rate2>(w1, lane, b1);
                if (has_next) w1 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr + STEP) : *(tile_ptr + STEP);
                const amd_wmma::F16x16 bf1 = amd_wmma::pack_mul1_b16(b1[0], b1[1], b1[2], b1[3], lane);
                sp_sum_w[1] = amd_wmma::mma_exact(f0, bf1, sp_sum_w[1]);
            }
#else
            const int ldm_row0 = lane & 15;
            const int ldm_swz = lane & 7;
            const int ldm_half = lane >> 4;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int sw_col = ((ks * 2 + ldm_half) ^ ldm_swz) << 3;
                uint32_t f0[4];
                moe_grouped_ldmatrix_x4(f0, &u_a.a[is_up][ldm_row0][sw_col]);
                const bool has_next = (ks + 1 < 8);
                if (has_next) tile_ptr += k_stride;
                uint32_t b0[4], b1[4];
                exl3::decode_mul1_sub4_warp<Rate2>(w0, lane, b0);
                if (has_next) w0 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr) : *tile_ptr;
                mma_m16n8k16<fp16>(sp_sum[0][0], f0, b0[0], b0[1]);
                mma_m16n8k16<fp16>(sp_sum[0][1], f0, b0[2], b0[3]);
                exl3::decode_mul1_sub4_warp<Rate2>(w1, lane, b1);
                if (has_next) w1 = cold_tile ? moe_grouped_ld_cs_u32(tile_ptr + STEP) : *(tile_ptr + STEP);
                mma_m16n8k16<fp16>(sp_sum[1][0], f0, b1[0], b1[1]);
                mma_m16n8k16<fp16>(sp_sum[1][1], f0, b1[2], b1[3]);
            }
#endif
            if (kb_sub == 0 || sp + 1 < sp_end) __syncthreads();
        }

#if defined(__HIP_PLATFORM_AMD__)
        const int col_base = w_local * NT * 16 + amd_wmma::acc_col(lane);
        if (sp_cta == 1) {
            // Note: sp==0 adds 0.0f to match exact -0.0f semantics of moe_small.
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int col = col_base + n * 16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = amd_wmma::acc_row(lane, i);
                    const float val = sp_sum_w[n][i];
                    if (sp == 0) {
                        s_c[is_up][row][col] = 0.0f + val;
                    } else {
                        s_c[is_up][row][col] += val;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = amd_wmma::acc_row(lane, i);
                if (row < row_count) {
                    float* dst = partial + ((row_start + row) * n128 + n_block) * 8 * 256
                               + (sp * 2 + is_up) * 128 + col_base;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        dst[n * 16] = sp_sum_w[n][i];
                    }
                }
            }
        }
#else
        const int group = lane >> 2;
        const int tid_l = lane & 3;
        const int cb = w_local * NT * 16 + tid_l * 2;
        if (sp_cta == 1) {
            // Note: sp==0 adds 0.0f to match exact -0.0f semantics of moe_small.
            auto accum_f2 = [&](float* dst, float a, float b) {
                if (sp == 0) *reinterpret_cast<float2*>(dst) = make_float2(0.0f + a, 0.0f + b);
                else {
                    float2 prev = *reinterpret_cast<const float2*>(dst);
                    *reinterpret_cast<float2*>(dst) = make_float2(prev.x + a, prev.y + b);
                }
            };
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                accum_f2(&s_c[is_up][group][cb + n * 16],         sp_sum[n][0][0], sp_sum[n][0][1]);
                accum_f2(&s_c[is_up][group + 8][cb + n * 16],     sp_sum[n][0][2], sp_sum[n][0][3]);
                accum_f2(&s_c[is_up][group][cb + n * 16 + 8],     sp_sum[n][1][0], sp_sum[n][1][1]);
                accum_f2(&s_c[is_up][group + 8][cb + n * 16 + 8], sp_sum[n][1][2], sp_sum[n][1][3]);
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = group + h * 8;
                if (row < row_count) {
                    float* dst = partial + ((row_start + row) * n128 + n_block) * 8 * 256
                               + (sp * 2 + is_up) * 128 + cb;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const auto& v = sp_sum[n][j];
                            *reinterpret_cast<float2*>(dst + n * 16 + j * 8) = make_float2(v[h * 2], v[h * 2 + 1]);
                        }
                    }
                }
            }
        }
#endif
    }

    __syncthreads();
    if (sp_cta > 1) {
        if (threadIdx.x == 0) {
            auto* counter = &sc->counters[tile_id * n128 + n_block];
            u_a.is_last = moe_small_atomic_inc_acq_rel(counter) + 1 == sp_cta;
        }
        __syncthreads();
        if (!u_a.is_last) return;
    }
    const int out_col = n_block * 128 + lane * 4;
    const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_g[e] + out_col);
    const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_u[e] + out_col);
    const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(suhs_d[e] + out_col);
    for (int r = wid; r < row_count; r += TOTAL_W) {
        const int pos = row_start + r;
        alignas(16) float vg[4] = {}, vu[4] = {};
        if (sp_cta == 1) {
            *reinterpret_cast<float4*>(vg) = *reinterpret_cast<const float4*>(&s_c[0][r][lane * 4]);
            *reinterpret_cast<float4*>(vu) = *reinterpret_cast<const float4*>(&s_c[1][r][lane * 4]);
        } else {
            const float* base = partial + (pos * n128 + n_block) * 8 * 256 + lane * 4;
            moe_small_reduce_gu_partials<2>(base, 8, vg, vu);
        }
        *reinterpret_cast<exl3::Pack<fp16>*>(x_rot_down + pos * I + out_col) =
            moe_small_gate_product(vg, vu, svg, svu, sud, lane);
    }
}

// Explicit two-half WK=2 accumulation matching moe_small_batch_down_kernel.
template<int Rate2>
__global__ __launch_bounds__(128, 6)
void moe_wide_down_kernel(
    const fp16* __restrict__ x_rot_down,
    const MoeWideScratch* __restrict__ sc,
    const uint32_t* const* __restrict__ trs_d,
    const fp16* const* __restrict__ svhs_d,
    float* __restrict__ down_out
) {
    constexpr int I = 512, H = 2048;
    const int total_tiles = sc->total_tiles;
    const int tile_id = blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int n_block = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int tid_l = lane & 3;
#endif

    const auto tile = sc->tiles[tile_id];
    const int e = tile.expert, row_start = tile.start, row_count = tile.count;
    const bool cold_tile = tile_id >= sc->hot_tiles;

    constexpr int A_STRIDE = 72;
    constexpr int C_STRIDE = 132;
    constexpr int STEP = 4 * Rate2;

    __shared__ alignas(16) union {
        fp16 a[2][16][A_STRIDE];
        float c[16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    const int cols = H >> 4;
    const int n_tile_base = n_block * 8 + wid * 2;
    const size_t k_stride = static_cast<size_t>(cols) * STEP;

#if defined(__HIP_PLATFORM_AMD__)
    amd_wmma::F32x8 sum0_w[2] = {};
    amd_wmma::F32x8 sum1_w[2] = {};
    const int r16 = lane & 15;
#else
    float sum0[2][2][4] = {};
    float sum1[2][2][4] = {};

    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 8;
#endif
    const int lr = threadIdx.x >> 3;
    const int lc = (threadIdx.x & 7) * 8;

    auto load_w = [&](const uint32_t* p) -> uint32_t {
        return cold_tile ? moe_grouped_ld_cs_u32(p) : *p;
    };
    auto load_a = [&](int stage, int kb) {
        if (lr < row_count) {
            *reinterpret_cast<uint4*>(&smem.a[stage][lr][lc]) = *reinterpret_cast<const uint4*>(
                x_rot_down + static_cast<size_t>(row_start + lr) * I + kb * 64 + lc);
        } else {
            *reinterpret_cast<uint4*>(&smem.a[stage][lr][lc]) = make_uint4(0, 0, 0, 0);
        }
    };

    const int k_blocks = I >> 6; // 8 for I=512
    const int half_kb = k_blocks >> 1; // 4
    load_a(0, 0);
    __syncthreads();

    const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * STEP + exl3::mul1_sub4_word<Rate2>(lane);
    uint32_t w0 = load_w(tile_ptr);
    uint32_t w1 = load_w(tile_ptr + STEP);

#if defined(__HIP_PLATFORM_AMD__)
    auto run_half = [&] __attribute__((always_inline)) (int kb_lo, int kb_hi, amd_wmma::F32x8 (&acc)[2]) {
        #pragma unroll 1
        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blocks) load_a(nxt, kb + 1);
            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || (kb + 1 < k_blocks);
                if (has_next) tile_ptr += k_stride;
                const amd_wmma::F16x16 f0 = amd_wmma::load_f16_32b(&smem.a[cur][r16][ks * 16]);
                uint32_t b0[4], b1[4];
                exl3::decode_mul1_sub4_warp<Rate2>(w0, lane, b0);
                if (has_next) w0 = load_w(tile_ptr);
                const amd_wmma::F16x16 bf0 = amd_wmma::pack_mul1_b16(b0[0], b0[1], b0[2], b0[3], lane);
                acc[0] = amd_wmma::mma_exact(f0, bf0, acc[0]);
                exl3::decode_mul1_sub4_warp<Rate2>(w1, lane, b1);
                if (has_next) w1 = load_w(tile_ptr + STEP);
                const amd_wmma::F16x16 bf1 = amd_wmma::pack_mul1_b16(b1[0], b1[1], b1[2], b1[3], lane);
                acc[1] = amd_wmma::mma_exact(f0, bf1, acc[1]);
            }
            __syncthreads();
        }
    };

    run_half(0, half_kb, sum0_w);
    run_half(half_kb, k_blocks, sum1_w);

    const int out_col = n_block * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);

    const int col_off = amd_wmma::acc_col(lane);
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int col = (wid * 2 + n) * 16 + col_off;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = amd_wmma::acc_row(lane, i);
            smem.c[row][col] = sum0_w[n][i] + sum1_w[n][i];
        }
    }
#else
    auto run_half = [&] __attribute__((always_inline)) (int kb_lo, int kb_hi, float (&acc)[2][2][4]) {
        #pragma unroll 1
        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blocks) load_a(nxt, kb + 1);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || (kb + 1 < k_blocks);
                if (has_next) tile_ptr += k_stride;
                uint32_t f0[4];
                moe_grouped_ldmatrix_x4(f0, &smem.a[cur][ldm_row0][ks * 16 + ldm_col0]);
                uint32_t b0[4], b1[4];
                exl3::decode_mul1_sub4_warp<Rate2>(w0, lane, b0);
                if (has_next) w0 = load_w(tile_ptr);
                mma_m16n8k16<fp16>(acc[0][0], f0, b0[0], b0[1]);
                mma_m16n8k16<fp16>(acc[0][1], f0, b0[2], b0[3]);
                exl3::decode_mul1_sub4_warp<Rate2>(w1, lane, b1);
                if (has_next) w1 = load_w(tile_ptr + STEP);
                mma_m16n8k16<fp16>(acc[1][0], f0, b1[0], b1[1]);
                mma_m16n8k16<fp16>(acc[1][1], f0, b1[2], b1[3]);
            }
            __syncthreads();
        }
    };

    run_half(0, half_kb, sum0);
    run_half(half_kb, k_blocks, sum1);

    const int out_col = n_block * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const int cb = (wid * 2 + n) * 16 + tid_l * 2;
        *reinterpret_cast<float2*>(&smem.c[group][cb]) =
            make_float2(sum0[n][0][0] + sum1[n][0][0], sum0[n][0][1] + sum1[n][0][1]);
        *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
            make_float2(sum0[n][1][0] + sum1[n][1][0], sum0[n][1][1] + sum1[n][1][1]);
        *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
            make_float2(sum0[n][0][2] + sum1[n][0][2], sum0[n][0][3] + sum1[n][0][3]);
        *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
            make_float2(sum0[n][1][2] + sum1[n][1][2], sum0[n][1][3] + sum1[n][1][3]);
    }
#endif
    __syncthreads();

    moe_down_epilogue_had128<4>(
        smem.c, sc->sorted_m, down_out, svd, row_start, row_count, H, out_col, wid, lane);
}

inline bool wide_experts_supported(const ExpertPtrTable& gate, const ExpertPtrTable& up,
                                   const ExpertPtrTable& down) {
    const int rate2 = gate.uniform_rate2;
    auto ok = [&](const ExpertPtrTable& tab) {
        return tab.uniform && tab.uniform_rate2 == rate2 && tab.uniform_book == 2;
    };
    return exl3::is_mul1_sub4(rate2) && ok(gate) && ok(up) && ok(down);
}

inline bool launch_moe_wide_routed_experts(
    cudaStream_t stream,
    const fp16* x,
    const int32_t* topk_idx,
    const float* topk_w,
    const ExpertPtrTable& gate_ptrs,
    const ExpertPtrTable& up_ptrs,
    const ExpertPtrTable& down_ptrs,
    MoeWideScratch* scratch,
    float* partial,
    size_t partial_bytes,
    fp16* x_rot_d,
    float* down_out,
    float* out,
    int T, int H, int MOE_I, int E, int K
) {
    constexpr size_t need = size_t(MOE_WIDE_ROUTES) * 512 * 2 * 8 * sizeof(float);
    if (T < 1 || T > MOE_WIDE_ROWS || H != 2048 || MOE_I != 512 || E != 256 || K != MOE_WIDE_K ||
        partial_bytes < need || !wide_experts_supported(gate_ptrs, up_ptrs, down_ptrs)) return false;

    moe_wide_bucket_kernel<<<1, MOE_WIDE_ROUTES, 0, stream>>>(topk_idx, scratch, T * K);
    check_cuda(cudaGetLastError(), "moe_wide_bucket_kernel");

#if defined(__HIP_PLATFORM_AMD__)
    // Splits > 1 occurs only when total_tiles <= 20, so jobs <= 256 always.
    constexpr int max_jobs = MOE_WIDE_ROUTES;
#else
    constexpr int max_jobs = MOE_WIDE_TAIL_SPLIT_HI * 2;
#endif
    static_assert(max_jobs >= MOE_WIDE_ROUTES);
    exl3::dispatch_mul1_sub4(gate_ptrs.uniform_rate2, [&](auto rate_tag) {
        constexpr int Rate2 = decltype(rate_tag)::value;
        moe_wide_gate_up_kernel<Rate2><<<dim3(4, max_jobs), 256, 0, stream>>>(
            x, scratch,
            gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
            up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
            down_ptrs.suh.as<const fp16*>(), partial, x_rot_d);
        check_cuda(cudaGetLastError(), "moe_wide_gate_up_kernel");

        moe_wide_down_kernel<Rate2><<<dim3(16, MOE_WIDE_ROUTES), 128, 0, stream>>>(
            x_rot_d, scratch, down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(), down_out);
        check_cuda(cudaGetLastError(), "moe_wide_down_kernel");
    });

    moe_grouped_weighted_reduce_kernel<<<T * H / (4 * 256), 256, 0, stream>>>(
        down_out, topk_w, out, T, 0, K, H, 0, H);
    check_cuda(cudaGetLastError(), "moe_grouped_weighted_reduce_kernel");
    return true;
}

} // namespace qwen4
