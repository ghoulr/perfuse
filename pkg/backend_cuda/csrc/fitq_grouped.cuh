#pragma once

// Grouped FITQ 2.0 routed MoE projections for prefill / large batches.
// Consumes GPU-bucketed expert tiles (BM = 32, e.g. qwen4::MoeGroupedScratch),
// fuses gate_up + SiLU*mul + down block-128 A8 quantization, and runs H-sliced
// down projection with router-order scatter.
// Produces bit-identical (0-ULP) outputs to ungrouped fitq::project_routed.

#include "fitq.cuh"
#include "gpu_compat.cuh"
#include "qwen4_mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace fitq {
namespace grouped {

constexpr int kBM = 32;
constexpr int kMinTokens = 16;

// Read-only device view of expert-bucketed tiles (BM = 32), e.g. from qwen4::MoeGroupedScratch.
struct TileView {
    const int32_t* sorted_m = nullptr;    // [cm]
    const int32_t* tile_expert = nullptr; // [max_tiles]
    const int32_t* tile_start = nullptr;  // [max_tiles]
    const int32_t* tile_count = nullptr;  // [max_tiles]
    const int32_t* num_tiles = nullptr;   // [2]: [0]=total_tiles, [1]=hot_tiles (cnt > kBM)
};

// Bitmask encoding of FITQ 2.0 code widths (W in {4..48 even} and plain8 W=64).
// Bit 0 marks unknown widths and forces the generic fallback path.
inline constexpr uint32_t code_bit(int words) {
    if (words >= 4 && words <= 48 && (words & 1) == 0) {
        return 1u << (words >> 1);
    }
    if (words == 64) {
        return 1u << 31;
    }
    return 1u;
}

using proj_detail::a8_bytes;

inline int max_chunk_tokens(
    int T, int K, int H, int MOE_I, bool gu_uniform_in_signs,
    size_t act_scratch_bytes, size_t down_out_bytes, int max_chunk_cap
) {
    if (T <= 0 || K <= 0 || H <= 0 || MOE_I <= 0 || max_chunk_cap <= 0) return 0;
    const size_t down_a8_per_tok = a8_bytes(K, MOE_I);
    const size_t gu_a8_per_tok = a8_bytes(gu_uniform_in_signs ? 1 : K, H);
    const size_t down_min_slice_per_tok =
        static_cast<size_t>(K) * static_cast<size_t>(std::min(H, 512)) * sizeof(float);

    const size_t cap = std::min({
        static_cast<size_t>(T),
        static_cast<size_t>(max_chunk_cap),
        act_scratch_bytes / down_a8_per_tok,
        down_out_bytes / gu_a8_per_tok,
        down_out_bytes / down_min_slice_per_tok,
    });
    return static_cast<int>(cap);
}

namespace detail {

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __ldcs(p);
#else
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

template<int W>
__device__ __forceinline__ void decode_mma_b_w(
    const uint32_t* st0, const uint32_t* st1, int i_top, int i_bot,
    uint32_t& b_top0, uint32_t& b_top1, uint32_t& b_bot0, uint32_t& b_bot1
) {
    b_top0 = fitq::decode4(st0, W, i_top);
    b_top1 = fitq::decode4(st1, W, i_top);
    b_bot0 = fitq::decode4(st0, W, i_bot);
    b_bot1 = fitq::decode4(st1, W, i_bot);
    if constexpr (W >= 40) {
        b_top0 ^= 0x80808080u;
        b_top1 ^= 0x80808080u;
        b_bot0 ^= 0x80808080u;
        b_bot1 ^= 0x80808080u;
    }
}

// Decode two 16x16 packed tiles into MMA B operands.
// When W0 > 0, specializes to a 4-codebook family (W <= 32) for 64-reg / 0-spill high occupancy.
// When W0 == 0, handles all 15 FITQ trellis codes (W = 4..48).
template<int W0, int W1, int W2, int W3>
__device__ __forceinline__ void decode_mma_b(
    const uint32_t* st0, const uint32_t* st1, int words, int lane,
    uint32_t& b_top0, uint32_t& b_top1, uint32_t& b_bot0, uint32_t& b_bot1
) {
#if !defined(__HIP_PLATFORM_AMD__)
    // Prevent LICM from hoisting codebook address calculations out of the K-loop.
    asm("" : "+r"(lane));
#endif
    const int i_top = lane * 4;
    const int i_bot = i_top + 128;
    if constexpr (W0 > 0) {
        if (words == W0) {
            decode_mma_b_w<W0>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1);
        } else if (words == W1) {
            decode_mma_b_w<W1>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1);
        } else if (words == W2) {
            decode_mma_b_w<W2>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1);
        } else if (words == W3) {
            decode_mma_b_w<W3>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1);
        } else {
            b_top0 = b_top1 = b_bot0 = b_bot1 = 0u;
        }
    } else {
        switch (words) {
            case  4: decode_mma_b_w< 4>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case  6: decode_mma_b_w< 6>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case  8: decode_mma_b_w< 8>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 10: decode_mma_b_w<10>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 12: decode_mma_b_w<12>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 14: decode_mma_b_w<14>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 16: decode_mma_b_w<16>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 20: decode_mma_b_w<20>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 24: decode_mma_b_w<24>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 28: decode_mma_b_w<28>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 32: decode_mma_b_w<32>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 36: decode_mma_b_w<36>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 40: decode_mma_b_w<40>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 44: decode_mma_b_w<44>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            case 48: decode_mma_b_w<48>(st0, st1, i_top, i_bot, b_top0, b_top1, b_bot0, b_bot1); return;
            default:
                b_top0 = b_top1 = b_bot0 = b_bot1 = 0u;
                return;
        }
    }
}

// Shared pipelined INT8 MMA K-loop for both gate_up and down grouped projections.
// Double-buffers A tiles across K-blocks and 1-ahead prefetches packed weight tiles across k32 steps.
// Accumulates dot0/dot1 in strict ascending K-block order; load_a_stage accumulates s_bias in order.
template<int W0, int W1, int W2, int W3, int AStride, int TileCap, class LoadAStage>
__device__ __forceinline__ void run_mma_k_loop(
    const void* data_ptr, int words,
    int n_tile, int n_tiles, int inputs,
    bool has_m1, bool use_cs,
    int lane, int group, int tid4, int ldm_row, int ldm_col,
    uint32_t (&s_a)[2][kBM][AStride],
    float (&s_scale)[2][kBM],
    uint32_t (&s_tile)[2][2][TileCap],
    float (&dot0)[2][4],
    float (&dot1)[2][4],
    LoadAStage&& load_a_stage
) {
    constexpr bool kFastFam = (W0 > 0);
    const bool is_plain8 = (!kFastFam) && (words == 64);
    const int n_blocks = inputs >> 7;

    const uint32_t* streams = static_cast<const uint32_t*>(data_ptr);
    const uint8_t* plain_w = static_cast<const uint8_t*>(data_ptr);
    const size_t tile_stride = static_cast<size_t>(n_tiles) * words;

    auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
        return use_cs ? ld_cs_u32(p) : __ldg(p);
    };

    load_a_stage(0, 0);

    const uint32_t* g_ptr = streams + static_cast<size_t>(n_tile) * words;
    uint32_t p0_lo = 0u, p1_lo = 0u, p0_hi = 0u, p1_hi = 0u;
    if (!is_plain8) {
        if (lane < words) {
            s_tile[0][0][lane] = load_w(g_ptr + lane);
            s_tile[0][1][lane] = load_w(g_ptr + tile_stride + lane);
        }
        if constexpr (!kFastFam) {
            if (words > 32 && lane + 32 < words) {
                s_tile[0][0][lane + 32] = load_w(g_ptr + lane + 32);
                s_tile[0][1][lane + 32] = load_w(g_ptr + tile_stride + lane + 32);
            }
        }
        g_ptr += tile_stride * 2u;
        if (lane < words) {
            p0_lo = load_w(g_ptr + lane);
            p1_lo = load_w(g_ptr + tile_stride + lane);
        }
        if constexpr (!kFastFam) {
            if (words > 32 && lane + 32 < words) {
                p0_hi = load_w(g_ptr + lane + 32);
                p1_hi = load_w(g_ptr + tile_stride + lane + 32);
            }
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int b = 0; b < n_blocks; ++b) {
        const bool more_b = (b + 1 < n_blocks);
        const int cur_a = b & 1;
        if (more_b) {
            load_a_stage(cur_a ^ 1, b + 1);
        }

        int32_t acc0[2][4] = {};
        int32_t acc1[2][4] = {};

        #pragma unroll 1
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t b_top0, b_top1, b_bot0, b_bot1;
            if (is_plain8) {
                const int col0 = (b * 8 + k32 * 2) * 16 + tid4 * 4;
                const int n_top = n_tile * 16 + group;
                const int n_bot = n_top + 8;
                b_top0 = *reinterpret_cast<const uint32_t*>(plain_w + static_cast<size_t>(n_top) * inputs + col0) ^ 0x80808080u;
                b_top1 = *reinterpret_cast<const uint32_t*>(plain_w + static_cast<size_t>(n_top) * inputs + col0 + 16) ^ 0x80808080u;
                b_bot0 = *reinterpret_cast<const uint32_t*>(plain_w + static_cast<size_t>(n_bot) * inputs + col0) ^ 0x80808080u;
                b_bot1 = *reinterpret_cast<const uint32_t*>(plain_w + static_cast<size_t>(n_bot) * inputs + col0 + 16) ^ 0x80808080u;
            } else {
                const int st_cur = k32 & 1;
                decode_mma_b<W0, W1, W2, W3>(
                    s_tile[st_cur][0], s_tile[st_cur][1],
                    words, lane, b_top0, b_top1, b_bot0, b_bot1);
            }

            {
                uint32_t a[4];
                qwen4::ldmatrix_x4(a[0], a[1], a[2], a[3], &s_a[cur_a][ldm_row][k32 * 8 + ldm_col]);
                fitq::proj_detail::mma_m16n8k32_s8(acc0[0], a, b_top0, b_top1);
                fitq::proj_detail::mma_m16n8k32_s8(acc0[1], a, b_bot0, b_bot1);
            }
            if (has_m1) {
                uint32_t a[4];
                qwen4::ldmatrix_x4(a[0], a[1], a[2], a[3], &s_a[cur_a][16 + ldm_row][k32 * 8 + ldm_col]);
                fitq::proj_detail::mma_m16n8k32_s8(acc1[0], a, b_top0, b_top1);
                fitq::proj_detail::mma_m16n8k32_s8(acc1[1], a, b_bot0, b_bot1);
            }

            if (!is_plain8 && ((k32 < 3) || more_b)) {
                const int st_nxt = (k32 & 1) ^ 1;
                if (lane < words) {
                    s_tile[st_nxt][0][lane] = p0_lo;
                    s_tile[st_nxt][1][lane] = p1_lo;
                }
                if constexpr (!kFastFam) {
                    if (words > 32 && lane + 32 < words) {
                        s_tile[st_nxt][0][lane + 32] = p0_hi;
                        s_tile[st_nxt][1][lane + 32] = p1_hi;
                    }
                }
                __syncwarp();
                if ((k32 < 2) || more_b) {
                    g_ptr += tile_stride * 2u;
                    if (lane < words) {
                        p0_lo = load_w(g_ptr + lane);
                        p1_lo = load_w(g_ptr + tile_stride + lane);
                    }
                    if constexpr (!kFastFam) {
                        if (words > 32 && lane + 32 < words) {
                            p0_hi = load_w(g_ptr + lane + 32);
                            p1_hi = load_w(g_ptr + tile_stride + lane + 32);
                        }
                    }
                }
            }
        }

        {
            const float sc0 = s_scale[cur_a][group];
            const float sc1 = s_scale[cur_a][group + 8];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                dot0[h][0] = fmaf(sc0, static_cast<float>(acc0[h][0]), dot0[h][0]);
                dot0[h][1] = fmaf(sc0, static_cast<float>(acc0[h][1]), dot0[h][1]);
                dot0[h][2] = fmaf(sc1, static_cast<float>(acc0[h][2]), dot0[h][2]);
                dot0[h][3] = fmaf(sc1, static_cast<float>(acc0[h][3]), dot0[h][3]);
            }
        }
        if (has_m1) {
            const float sc0 = s_scale[cur_a][16 + group];
            const float sc1 = s_scale[cur_a][24 + group];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                dot1[h][0] = fmaf(sc0, static_cast<float>(acc1[h][0]), dot1[h][0]);
                dot1[h][1] = fmaf(sc0, static_cast<float>(acc1[h][1]), dot1[h][1]);
                dot1[h][2] = fmaf(sc1, static_cast<float>(acc1[h][2]), dot1[h][2]);
                dot1[h][3] = fmaf(sc1, static_cast<float>(acc1[h][3]), dot1[h][3]);
            }
        }

        if (more_b) __syncthreads();
    }
}

// Fused grouped Gate+Up INT8 MMA kernel + SiLU*mul(f32->fp16) + Down A8 quantization.
// 16 warps (512 threads): warps 0..7 compute 128 gate columns, warps 8..15 compute
// the matching 128 up columns, sharing one A tile load and one 1-row-per-warp epilogue.
// Grid: (MOE_I / 128, max_tiles), Block: 512.
template<int W0, int W1, int W2, int W3>
__global__ __launch_bounds__(512, W0 > 0 ? 2 : 1)
void gate_up_fused_mma_kernel(
    const int8_t* __restrict__ a_gu,
    const float2* __restrict__ meta_gu,
    TileView tiles,
    const fitq::View* __restrict__ gu_views,
    const fitq::View* __restrict__ dn_views,
    int8_t* __restrict__ a_down,
    float2* __restrict__ meta_down,
    int H, int MOE_I, int K,
    bool uniform_in_signs
) {
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= tiles.num_tiles[0]) return;

    constexpr int A_STRIDE = 36;
    constexpr int Y_STRIDE = 132;
    constexpr int TILE_CAP = (W0 > 0) ? 32 : 48;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int is_up = wid >> 3;
    const int w_local = wid & 7;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 4;

    __shared__ int32_t s_row[kBM];
    __shared__ float s_bias[kBM];
    alignas(16) __shared__ union {
        struct {
            uint32_t a[2][kBM][A_STRIDE];
            float s_scale[2][kBM];
            uint32_t tile[16][2][2][TILE_CAP];
        } work;
        float y[2][16][Y_STRIDE];
    } smem;

    const int e = tiles.tile_expert[tile_id];
    const int row_start = tiles.tile_start[tile_id];
    const int row_count = tiles.tile_count[tile_id];
    const bool has_m1 = (row_count > 16);
    const bool use_cs = (tile_id >= tiles.num_tiles[1]);

    if (tid < kBM) {
        if (tid < row_count) {
            s_row[tid] = uniform_in_signs ? (tiles.sorted_m[row_start + tid] / K) : (row_start + tid);
        } else {
            s_row[tid] = -1;
        }
        s_bias[tid] = 0.0f;
    }
    __syncthreads();

    const int words = gu_views[e].words;
    const void* data_ptr = gu_views[e].data;
    const int nb = static_cast<int>(blockIdx.x);
    const int I_blocks = MOE_I >> 7;
    const int n_tiles = (MOE_I * 2) >> 4;
    const int n_tile = (is_up ? (I_blocks + nb) : nb) * 8 + w_local;
    const int n_blocks = H >> 7;

    float dot0[2][4] = {};
    float dot1[2][4] = {};

    const int lr = tid >> 3;
    const int lc4 = (tid & 7) * 4;
    const int active_rows = has_m1 ? 32 : 16;

    auto load_a = [&] __attribute__((always_inline)) (int stage, int b) {
        if (lr < active_rows) {
            const int row_idx = s_row[lr];
            *reinterpret_cast<uint4*>(&smem.work.a[stage][lr][lc4]) = (row_idx >= 0)
                ? *reinterpret_cast<const uint4*>(a_gu + static_cast<size_t>(row_idx) * H + b * 128 + lc4 * 4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < active_rows) {
            const int row_idx = s_row[tid];
            if (row_idx >= 0) {
                const float2 bm = meta_gu[static_cast<size_t>(row_idx) * n_blocks + b];
                smem.work.s_scale[stage][tid] = bm.x;
                s_bias[tid] += bm.y;
            } else {
                smem.work.s_scale[stage][tid] = 0.0f;
            }
        }
    };
    run_mma_k_loop<W0, W1, W2, W3>(
        data_ptr, words, n_tile, n_tiles, H, has_m1, use_cs,
        lane, group, tid4, ldm_row, ldm_col,
        smem.work.a, smem.work.s_scale, smem.work.tile[wid], dot0, dot1, load_a);

    __syncthreads();

    // Reload view metadata after the K-loop to keep K-loop live state within 64 registers.
    const fitq::View m = gu_views[e];
    const float c_eff = (W0 == 0 && words >= 40) ? (fitq::centre(words) - 128.0f) : fitq::centre(words);
    const int n_col0 = n_tile * 16 + tid4 * 2;
    const float s_t0 = m.scales[n_col0] * m.unit;
    const float s_t1 = m.scales[n_col0 + 1] * m.unit;
    const float s_b0 = m.scales[n_col0 + 8] * m.unit;
    const float s_b1 = m.scales[n_col0 + 9] * m.unit;
    const uint32_t* dn_in_signs = dn_views[e].in_signs;
    const int g_col = nb * 128 + lane * 4;
    const int u_col = MOE_I + g_col;
    const int cb = w_local * 16 + tid4 * 2;

    auto flush_half = [&] __attribute__((always_inline)) (int mt, float (&d)[2][4]) {
        const float b0 = s_bias[mt * 16 + group];
        const float b1 = s_bias[mt * 16 + group + 8];
        *reinterpret_cast<float2*>(&smem.y[is_up][group][cb]) = make_float2(
            s_t0 * fmaf(-c_eff, b0, d[0][0]), s_t1 * fmaf(-c_eff, b0, d[0][1]));
        *reinterpret_cast<float2*>(&smem.y[is_up][group + 8][cb]) = make_float2(
            s_t0 * fmaf(-c_eff, b1, d[0][2]), s_t1 * fmaf(-c_eff, b1, d[0][3]));
        *reinterpret_cast<float2*>(&smem.y[is_up][group][cb + 8]) = make_float2(
            s_b0 * fmaf(-c_eff, b0, d[1][0]), s_b1 * fmaf(-c_eff, b0, d[1][1]));
        *reinterpret_cast<float2*>(&smem.y[is_up][group + 8][cb + 8]) = make_float2(
            s_b0 * fmaf(-c_eff, b1, d[1][2]), s_b1 * fmaf(-c_eff, b1, d[1][3]));
        __syncthreads();

        const int local_r = mt * 16 + wid;
        if (local_r < row_count) {
            const float4 pg = *reinterpret_cast<const float4*>(&smem.y[0][wid][lane * 4]);
            const float4 pu = *reinterpret_cast<const float4*>(&smem.y[1][wid][lane * 4]);
            float vg[4] = {pg.x, pg.y, pg.z, pg.w};
            float vu[4] = {pu.x, pu.y, pu.z, pu.w};
            if (m.rot_out == 128) {
                fitq::proj_detail::had128(vg, lane);
                fitq::proj_detail::apply_signs4(vg, m.out_signs, g_col);
                fitq::proj_detail::had128(vu, lane);
                fitq::proj_detail::apply_signs4(vu, m.out_signs, u_col);
            }
            float vd[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half ah = __float2half((vg[j] / (1.0f + expf(-vg[j]))) * vu[j]);
                vd[j] = __half2float(ah);
            }
            uint32_t packed;
            float2 meta;
            fitq::proj_detail::quantize_block128(vd, dn_in_signs, g_col, lane, packed, meta);

            const int pos = row_start + local_r;
            *reinterpret_cast<uint32_t*>(a_down + static_cast<size_t>(pos) * MOE_I + g_col) = packed;
            if (lane == 0) {
                meta_down[static_cast<size_t>(pos) * I_blocks + nb] = meta;
            }
        }
    };

    flush_half(0, dot0);
    if (has_m1) {
        __syncthreads();
        flush_half(1, dot1);
    }
}

// Grouped Down INT8 MMA kernel + output Hadamard + scatter by original route for ordered reduction.
// 8 warps (256 threads) compute 128 output columns per CTA across any multiple-of-128 H_slice.
// Grid: (H_slice / 128, max_tiles), Block: 256.
template<int W0, int W1, int W2, int W3>
__global__ __launch_bounds__(256, W0 > 0 ? 4 : 2)
void down_mma_kernel(
    const int8_t* __restrict__ a_down,
    const float2* __restrict__ meta_down,
    TileView tiles,
    const fitq::View* __restrict__ dn_views,
    float* __restrict__ down_out, // [cm, H_slice]
    int MOE_I, int H, int n_block_offset, int H_slice
) {
    const int tile_id = static_cast<int>(blockIdx.y);
    if (tile_id >= tiles.num_tiles[0]) return;

    constexpr int A_STRIDE = 36;
    constexpr int Y_STRIDE = 132;
    constexpr int TILE_CAP = (W0 > 0) ? 32 : 48;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int ldm_row = lane & 15;
    const int ldm_col = (lane >> 4) * 4;

    __shared__ int32_t s_route[kBM];
    __shared__ float s_bias[kBM];
    alignas(16) __shared__ union {
        struct {
            uint32_t a[2][kBM][A_STRIDE];
            float s_scale[2][kBM];
            uint32_t tile[8][2][2][TILE_CAP];
        } work;
        float y[16][Y_STRIDE];
    } smem;

    const int e = tiles.tile_expert[tile_id];
    const int row_start = tiles.tile_start[tile_id];
    const int row_count = tiles.tile_count[tile_id];
    const bool has_m1 = (row_count > 16);
    const bool use_cs = (tile_id >= tiles.num_tiles[1]);

    if (tid < kBM) {
        s_route[tid] = (tid < row_count) ? tiles.sorted_m[row_start + tid] : -1;
        s_bias[tid] = 0.0f;
    }
    __syncthreads();

    const int words = dn_views[e].words;
    const void* data_ptr = dn_views[e].data;
    const int nb_local = static_cast<int>(blockIdx.x);
    const int nb_global = n_block_offset + nb_local;
    const int n_tiles = H >> 4;
    const int n_tile = nb_global * 8 + wid;
    const int n_blocks = MOE_I >> 7;

    float dot0[2][4] = {};
    float dot1[2][4] = {};

    const int lr = tid >> 3;
    const int lc4 = (tid & 7) * 4;
    const int active_rows = has_m1 ? 32 : 16;

    auto load_a = [&] __attribute__((always_inline)) (int stage, int b) {
        if (lr < active_rows) {
            *reinterpret_cast<uint4*>(&smem.work.a[stage][lr][lc4]) = (lr < row_count)
                ? *reinterpret_cast<const uint4*>(a_down + static_cast<size_t>(row_start + lr) * MOE_I + b * 128 + lc4 * 4)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < active_rows) {
            if (tid < row_count) {
                const float2 bm = meta_down[static_cast<size_t>(row_start + tid) * n_blocks + b];
                smem.work.s_scale[stage][tid] = bm.x;
                s_bias[tid] += bm.y;
            } else {
                smem.work.s_scale[stage][tid] = 0.0f;
            }
        }
    };
    run_mma_k_loop<W0, W1, W2, W3>(
        data_ptr, words, n_tile, n_tiles, MOE_I, has_m1, use_cs,
        lane, group, tid4, ldm_row, ldm_col,
        smem.work.a, smem.work.s_scale, smem.work.tile[wid], dot0, dot1, load_a);

    __syncthreads();

    const fitq::View m = dn_views[e];
    const float c_eff = (W0 == 0 && words >= 40) ? (fitq::centre(words) - 128.0f) : fitq::centre(words);
    const int n_col0 = n_tile * 16 + tid4 * 2;
    const float s_t0 = m.scales[n_col0] * m.unit;
    const float s_t1 = m.scales[n_col0 + 1] * m.unit;
    const float s_b0 = m.scales[n_col0 + 8] * m.unit;
    const float s_b1 = m.scales[n_col0 + 9] * m.unit;
    const int g_col = nb_global * 128 + lane * 4;
    const int l_col = nb_local * 128 + lane * 4;
    const int cb = wid * 16 + tid4 * 2;

    auto flush_half = [&] __attribute__((always_inline)) (int mt, float (&d)[2][4]) {
        const float b0 = s_bias[mt * 16 + group];
        const float b1 = s_bias[mt * 16 + group + 8];
        *reinterpret_cast<float2*>(&smem.y[group][cb]) = make_float2(
            s_t0 * fmaf(-c_eff, b0, d[0][0]), s_t1 * fmaf(-c_eff, b0, d[0][1]));
        *reinterpret_cast<float2*>(&smem.y[group + 8][cb]) = make_float2(
            s_t0 * fmaf(-c_eff, b1, d[0][2]), s_t1 * fmaf(-c_eff, b1, d[0][3]));
        *reinterpret_cast<float2*>(&smem.y[group][cb + 8]) = make_float2(
            s_b0 * fmaf(-c_eff, b0, d[1][0]), s_b1 * fmaf(-c_eff, b0, d[1][1]));
        *reinterpret_cast<float2*>(&smem.y[group + 8][cb + 8]) = make_float2(
            s_b0 * fmaf(-c_eff, b1, d[1][2]), s_b1 * fmaf(-c_eff, b1, d[1][3]));
        __syncthreads();

        const int valid = min(16, row_count - mt * 16);
        for (int r = wid; r < valid; r += 8) {
            const float4 p = *reinterpret_cast<const float4*>(&smem.y[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            if (m.rot_out == 128) {
                fitq::proj_detail::had128(v, lane);
                fitq::proj_detail::apply_signs4(v, m.out_signs, g_col);
            }
            const int route = s_route[mt * 16 + r];
            float* dst = down_out + static_cast<size_t>(route) * H_slice + l_col;
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    };

    flush_half(0, dot0);
    if (has_m1) {
        __syncthreads();
        flush_half(1, dot1);
    }
}

template<int W0, int W1, int W2, int W3>
struct CodeFamily {
    static constexpr int w0 = W0, w1 = W1, w2 = W2, w3 = W3;
    static constexpr uint32_t mask =
        code_bit(W0) | code_bit(W1) | code_bit(W2) | code_bit(W3);
};

// Specialize common mixed-precision layers and keep all other codebook combinations generic.
template<class Fn>
inline void dispatch_family(uint32_t w_mask, Fn&& fn) {
    if (w_mask != 0u) {
        if ((w_mask & ~CodeFamily< 6,  8, 10, 12>::mask) == 0u) { fn(CodeFamily< 6,  8, 10, 12>{}); return; }
        if ((w_mask & ~CodeFamily<10, 12, 14, 16>::mask) == 0u) { fn(CodeFamily<10, 12, 14, 16>{}); return; }
        if ((w_mask & ~CodeFamily<12, 14, 16, 20>::mask) == 0u) { fn(CodeFamily<12, 14, 16, 20>{}); return; }
        if ((w_mask & ~CodeFamily<16, 20, 24, 28>::mask) == 0u) { fn(CodeFamily<16, 20, 24, 28>{}); return; }
        if ((w_mask & ~CodeFamily<20, 24, 28, 32>::mask) == 0u) { fn(CodeFamily<20, 24, 28, 32>{}); return; }
    }
    fn(CodeFamily<0, 0, 0, 0>{});
}

} // namespace detail

inline void launch_gate_up_silu_a8(
    cudaStream_t stream,
    const __half* x_chunk,         // [ct, H]
    const int32_t* topk_idx_chunk, // [ct * K]
    const TileView& tiles,
    const fitq::View* gu_views,
    const fitq::View* dn_views,
    void* gu_a8_scratch,
    size_t gu_a8_bytes,
    void* down_a8_scratch,
    size_t down_a8_bytes,
    int max_tiles, int ct, int H, int MOE_I, int K,
    const uint32_t* gu_uniform_in_signs,
    uint32_t gu_w_mask = 0u
) {
    const int cm = ct * K;
    const int gu_rows = gu_uniform_in_signs ? ct : cm;
    if (!proj_detail::aligned4(x_chunk) || (reinterpret_cast<uintptr_t>(gu_a8_scratch) & 15u) ||
        (reinterpret_cast<uintptr_t>(down_a8_scratch) & 15u)) {
        throw std::runtime_error("FITQ grouped projection misaligned input or A8 scratch");
    }
    if (a8_bytes(static_cast<size_t>(gu_rows), H) > gu_a8_bytes) {
        throw std::runtime_error("FITQ grouped gate_up A8 scratch too small");
    }
    if (a8_bytes(static_cast<size_t>(cm), MOE_I) > down_a8_bytes) {
        throw std::runtime_error("FITQ grouped down A8 scratch too small");
    }

    int8_t* a_gu = static_cast<int8_t*>(gu_a8_scratch);
    float2* meta_gu = reinterpret_cast<float2*>(a_gu + static_cast<size_t>(gu_rows) * H);
    proj_detail::quantize_expert_inputs(stream, x_chunk, gu_views, topk_idx_chunk, gu_uniform_in_signs,
                                        ct, K, H, a_gu, meta_gu, tiles.sorted_m);

    int8_t* a_down = static_cast<int8_t*>(down_a8_scratch);
    float2* meta_down = reinterpret_cast<float2*>(a_down + static_cast<size_t>(cm) * MOE_I);
    const dim3 gu_grid(MOE_I >> 7, max_tiles);
    detail::dispatch_family(gu_w_mask, [&](auto fam) {
        using F = decltype(fam);
        detail::gate_up_fused_mma_kernel<F::w0, F::w1, F::w2, F::w3><<<gu_grid, 512, 0, stream>>>(
            a_gu, meta_gu, tiles, gu_views, dn_views, a_down, meta_down,
            H, MOE_I, K, gu_uniform_in_signs != nullptr);
    });
    check_cuda(cudaGetLastError(), "fitq grouped gate_up_fused_mma_kernel");
}

inline void launch_down_slice(
    cudaStream_t stream,
    const void* down_a8_scratch,
    const TileView& tiles,
    const fitq::View* dn_views,
    float* down_out,
    int max_tiles, int cm, int MOE_I, int H, int n_block_offset, int H_slice,
    uint32_t dn_w_mask = 0u
) {
    if (!proj_detail::aligned4(down_out) || (reinterpret_cast<uintptr_t>(down_a8_scratch) & 15u)) {
        throw std::runtime_error("FITQ grouped projection misaligned output or A8 scratch");
    }
    const int8_t* a_down = static_cast<const int8_t*>(down_a8_scratch);
    const float2* meta_down = reinterpret_cast<const float2*>(a_down + static_cast<size_t>(cm) * MOE_I);
    const dim3 dn_grid(H_slice >> 7, max_tiles);
    detail::dispatch_family(dn_w_mask, [&](auto fam) {
        using F = decltype(fam);
        detail::down_mma_kernel<F::w0, F::w1, F::w2, F::w3><<<dn_grid, 256, 0, stream>>>(
            a_down, meta_down, tiles, dn_views, down_out, MOE_I, H, n_block_offset, H_slice);
    });
    check_cuda(cudaGetLastError(), "fitq grouped down_mma_kernel");
}

} // namespace grouped
} // namespace fitq
