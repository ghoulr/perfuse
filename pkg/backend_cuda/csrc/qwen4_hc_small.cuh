#pragma once

#include "gpu_compat.cuh"

// Small-batch Qwen4 HyperConnection (HC=4, H=2048, rank=256, 1..8 rows).
// Preserve the FP32 accumulation and reduction order across draft widths so
// single-token decoding and batched verification agree bit for bit.

namespace qwen4 {

using fp16 = __half;

__device__ __forceinline__ void hc_apply_norm_vec8(
    float4 v0, float4 v1, uint4 nw, float inv, float4& o0, float4& o1
) {
    const __half2* hw = reinterpret_cast<const __half2*>(&nw);
    float2 f0 = __half22float2(hw[0]);
    float2 f1 = __half22float2(hw[1]);
    float2 f2 = __half22float2(hw[2]);
    float2 f3 = __half22float2(hw[3]);
    o0 = make_float4(
        v0.x * inv * (1.0f + f0.x),
        v0.y * inv * (1.0f + f0.y),
        v0.z * inv * (1.0f + f1.x),
        v0.w * inv * (1.0f + f1.y));
    o1 = make_float4(
        v1.x * inv * (1.0f + f2.x),
        v1.y * inv * (1.0f + f2.y),
        v1.z * inv * (1.0f + f3.x),
        v1.w * inv * (1.0f + f3.y));
}

// T == 1 fused grouped RMSNorm + down projection + SiLU + folded inject.
// Grid: (256, 1), Block: 256 (2 blocks/SM on 128-SM GPUs, zero inject tail wave).
// Bitwise identical to gr_norm_vec4_kernel + gr_down_silu_inject_kernel<1>.
// Block 0 writes normed_f32 [1, 4, 2048] for the subsequent up+collapse kernel.
__global__ void gr_norm_down_t1_h2048_hc4_kernel(
    const float* __restrict__ streams,    // [1, 4, 2048]
    const fp16* __restrict__ norm_w,      // [4, 2048]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ normed_f32,       // [1, 4, 2048]
    float* __restrict__ tmp_f32,          // [1, 256]
    float* __restrict__ post,             // [1, 4] or nullptr
    float eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int h_lo = tid >> 7;        // 0 or 1
    const int h_wid = (tid >> 5) & 3; // 0..3
    const int h_tid = tid & 127;      // 0..127
    const int row = blockIdx.x;       // 0..255
    const bool do_inj = (row < 4) && (post != nullptr) && (inject_w != nullptr);

    // 4 KB shared buffer reused for exact 16-warp RMSNorm squares and h_lo==1 dot partials.
    __shared__ float s_buf[2][512];
    __shared__ float s_wsum[2][16];
    __shared__ float s_inv[2];

    float acc = 0.0f;
    float acc_inj = 0.0f;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int h = h_lo + pass * 2;
        const size_t stream_off = static_cast<size_t>(h) * 2048;

        const uint4* wp = reinterpret_cast<const uint4*>(
            down_w + static_cast<size_t>(row) * 8192 + stream_off);
        uint4 dwa = ld_global_cs_u4(wp + h_tid);
        uint4 dwb = ld_global_cs_u4(wp + h_tid + 128);
        uint4 iwa = make_uint4(0, 0, 0, 0);
        uint4 iwb = make_uint4(0, 0, 0, 0);
        if (do_inj) {
            const uint4* ip = reinterpret_cast<const uint4*>(
                inject_w + static_cast<size_t>(row) * 8192 + stream_off);
            iwa = ld_global_cs_u4(ip + h_tid);
            iwb = ld_global_cs_u4(ip + h_tid + 128);
        }

        const float4* sp = reinterpret_cast<const float4*>(streams + stream_off);
        float4 va0 = sp[h_tid * 2];
        float4 va1 = sp[h_tid * 2 + 1];
        float4 vb0 = sp[(h_tid + 128) * 2];
        float4 vb1 = sp[(h_tid + 128) * 2 + 1];

        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w + stream_off);
        uint4 nwa = nw4[h_tid];
        uint4 nwb = nw4[h_tid + 128];

        // Exact 16-warp RMSNorm reduction matching gr_norm_vec4_kernel bitwise.
        s_buf[h_lo][h_tid * 2] = va0.x * va0.x + va0.y * va0.y + va0.z * va0.z + va0.w * va0.w;
        s_buf[h_lo][h_tid * 2 + 1] = va1.x * va1.x + va1.y * va1.y + va1.z * va1.z + va1.w * va1.w;
        s_buf[h_lo][(h_tid + 128) * 2] = vb0.x * vb0.x + vb0.y * vb0.y + vb0.z * vb0.z + vb0.w * vb0.w;
        s_buf[h_lo][(h_tid + 128) * 2 + 1] = vb1.x * vb1.x + vb1.y * vb1.y + vb1.z * vb1.z + vb1.w * vb1.w;
        __syncthreads();

        float sq0 = warp_reduce_sum(s_buf[h_lo][h_tid]);
        float sq1 = warp_reduce_sum(s_buf[h_lo][h_tid + 128]);
        float sq2 = warp_reduce_sum(s_buf[h_lo][h_tid + 256]);
        float sq3 = warp_reduce_sum(s_buf[h_lo][h_tid + 384]);
        if (lane == 0) {
            s_wsum[h_lo][h_wid] = sq0;
            s_wsum[h_lo][h_wid + 4] = sq1;
            s_wsum[h_lo][h_wid + 8] = sq2;
            s_wsum[h_lo][h_wid + 12] = sq3;
        }
        __syncthreads();

        if (h_wid == 0) {
            float tot = warp_reduce_sum(lane < 16 ? s_wsum[h_lo][lane] : 0.0f);
            if (lane == 0) {
                s_inv[h_lo] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / 2048.0f), eps));
            }
        }
        __syncthreads();

        const float inv = s_inv[h_lo];
        float4 ya0, ya1, yb0, yb1;
        hc_apply_norm_vec8(va0, va1, nwa, inv, ya0, ya1);
        hc_apply_norm_vec8(vb0, vb1, nwb, inv, yb0, yb1);

        if (row == 0) {
            float4* dp = reinterpret_cast<float4*>(normed_f32 + stream_off);
            dp[h_tid * 2] = ya0;
            dp[h_tid * 2 + 1] = ya1;
            dp[(h_tid + 128) * 2] = yb0;
            dp[(h_tid + 128) * 2 + 1] = yb1;
        }

        float da = hc_dot_vec8_u4(ya0, ya1, dwa);
        float db = hc_dot_vec8_u4(yb0, yb1, dwb);
        float ia = 0.0f;
        float ib = 0.0f;
        if (do_inj) {
            ia = hc_dot_vec8_u4(ya0, ya1, iwa);
            ib = hc_dot_vec8_u4(yb0, yb1, iwb);
        }

        // Preserve exact 8-step sequential accumulation order of gr_down_silu_inject_kernel.
        if (h_lo == 1) {
            s_buf[0][h_tid] = da;
            s_buf[0][128 + h_tid] = db;
            if (do_inj) {
                s_buf[0][256 + h_tid] = ia;
                s_buf[0][384 + h_tid] = ib;
            }
        }
        __syncthreads();

        if (h_lo == 0) {
            acc += da;
            acc += db;
            acc += s_buf[0][h_tid];
            acc += s_buf[0][128 + h_tid];
            if (do_inj) {
                acc_inj += ia;
                acc_inj += ib;
                acc_inj += s_buf[0][256 + h_tid];
                acc_inj += s_buf[0][384 + h_tid];
            }
        }
        if (pass == 0) __syncthreads();
    }

    if (h_lo == 0) {
        float s0 = warp_reduce_sum(acc);
        if (lane == 0) s_wsum[0][h_wid] = s0;
        if (do_inj) {
            float si = warp_reduce_sum(acc_inj);
            if (lane == 0) s_wsum[1][h_wid] = si;
        }
    }
    __syncthreads();

    if (h_lo == 0 && h_wid == 0) {
        float v = warp_reduce_sum(lane < 4 ? s_wsum[0][lane] : 0.0f);
        if (lane == 0) {
            float s = v * 0.25f;
            tmp_f32[row] = s / (1.0f + expf(-s));
        }
    } else if (h_lo == 0 && h_wid == 1 && do_inj) {
        float v = warp_reduce_sum(lane < 4 ? s_wsum[1][lane] : 0.0f);
        if (lane == 0) {
            float s = v * 0.25f;
            post[row] = 2.0f / (1.0f + expf(-s));
        }
    }
}

__device__ __forceinline__ void hc_down_r8_epilogue(
    float a0, float a1, float ai,
    int row_blk, int t, bool blk_inj,
    float* __restrict__ tmp_f32,
    float* __restrict__ post
) {
    __shared__ float s_warp[9][4];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int grp = wid >> 2;
    const int g_wid = wid & 3;
    float s0 = warp_reduce_sum(a0);
    float s1 = warp_reduce_sum(a1);
    if (lane == 0) {
        s_warp[grp * 2][g_wid] = s0;
        s_warp[grp * 2 + 1][g_wid] = s1;
    }
    if (blk_inj && grp == 0) {
        float si = warp_reduce_sum(ai);
        if (lane == 0) s_warp[8][g_wid] = si;
    }
    __syncthreads();

    if (wid < (blk_inj ? 9 : 8)) {
        float v = warp_reduce_sum(lane < 4 ? s_warp[wid][lane] : 0.0f);
        if (lane == 0) {
            float sc = v * 0.25f;
            if (wid == 8) {
                post[static_cast<size_t>(t) * 4 + row_blk] = 2.0f / (1.0f + expf(-sc));
            } else {
                tmp_f32[static_cast<size_t>(t) * 256 + row_blk * 8 + wid] = sc / (1.0f + expf(-sc));
            }
        }
    }
}

// Fused grouped RMSNorm + 8-row-parallel down projection + SiLU + folded inject
// for T in 2..7 (4 groups x 128 threads x 2 rows/group = 8 rows/block, 32 row blocks).
// Bank-conflict-free padded s_normed[2][1028] keeps normed_f32[t] in shared memory
// across all 8 rows while blocks 4..7 write one normalized stream each to global memory.
// FAST_1WAVE=true  (T in 2..4): swizzled grid(T, 32) <= 128 SMs, 2-step prefetch, 3 barriers.
// FAST_1WAVE=false (T in 5..7): grid(32, T), 64-reg 2 blocks/SM, 1-step prefetch, 4 barriers.
template<bool FAST_1WAVE>
__global__ __launch_bounds__(512, FAST_1WAVE ? 1 : 2) void gr_norm_down_r8_h2048_hc4_kernel(
    const float* __restrict__ streams,    // [T, 4, 2048]
    const fp16* __restrict__ norm_w,      // [4, 2048]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ normed_f32,       // [T, 4, 2048]
    float* __restrict__ tmp_f32,          // [T, 256]
    float* __restrict__ post,             // [T, 4] or nullptr
    float eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 7;         // 0..3 (stream during norm, 2-row group during down)
    const int g_wid = (tid >> 5) & 3; // 0..3
    const int ltid = tid & 127;       // 0..127
    const int row_blk = FAST_1WAVE ? blockIdx.y : blockIdx.x; // 0..31
    const int t = FAST_1WAVE ? blockIdx.x : blockIdx.y;       // 0..T-1
    const int grp_row0 = row_blk * 8 + grp * 2;
    const bool blk_inj = (row_blk < 4) && (post != nullptr) && (inject_w != nullptr);
    const bool do_inj = blk_inj && (grp == 0);

    // 4-float4 padding shifts s_normed[1] by 16 banks so interleaved float4 stores
    // and contiguous vec8 loads are both bank-conflict-free.
    __shared__ float4 s_normed[2][1028];
    __shared__ float s_wsum[4][16];
    __shared__ float s_inv[4];

    const uint4* wp0 = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(grp_row0) * 8192);
    const uint4* wp1 = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(grp_row0 + 1) * 8192);
    const uint4* injp = do_inj
        ? reinterpret_cast<const uint4*>(inject_w + static_cast<size_t>(row_blk) * 8192)
        : nullptr;

    uint4 w0a = ld_global_cs_u4(wp0 + ltid);
    uint4 w0b = ld_global_cs_u4(wp1 + ltid);
    uint4 iw0 = do_inj ? ld_global_cs_u4(injp + ltid) : make_uint4(0, 0, 0, 0);
    uint4 w1a = make_uint4(0, 0, 0, 0);
    uint4 w1b = make_uint4(0, 0, 0, 0);
    uint4 iw1 = make_uint4(0, 0, 0, 0);
    if constexpr (FAST_1WAVE) {
        w1a = ld_global_cs_u4(wp0 + 128 + ltid);
        w1b = ld_global_cs_u4(wp1 + 128 + ltid);
        if (do_inj) iw1 = ld_global_cs_u4(injp + 128 + ltid);
    }

    // Exact 16-warp RMSNorm reduction matching gr_norm_vec4_kernel bitwise.
    const size_t t_off = static_cast<size_t>(t) * 8192;
    const size_t h_off = static_cast<size_t>(grp) * 2048;
    const float4* sp = reinterpret_cast<const float4*>(streams + t_off + h_off);
    float4 vv[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int w = k * 4 + g_wid;
        vv[k] = sp[w * 32 + lane];
        float sq = warp_reduce_sum(
            vv[k].x * vv[k].x + vv[k].y * vv[k].y + vv[k].z * vv[k].z + vv[k].w * vv[k].w);
        if (lane == 0) s_wsum[grp][w] = sq;
    }
    __syncthreads();

    float inv;
    if constexpr (FAST_1WAVE) {
        float tot = warp_reduce_sum(lane < 16 ? s_wsum[grp][lane] : 0.0f);
        inv = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / 2048.0f), eps));
    } else {
        if (g_wid == 0) {
            float tot = warp_reduce_sum(lane < 16 ? s_wsum[grp][lane] : 0.0f);
            if (lane == 0) s_inv[grp] = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / 2048.0f), eps));
        }
        __syncthreads();
        inv = s_inv[grp];
    }

    const uint2* nw2 = reinterpret_cast<const uint2*>(norm_w + h_off);
    // Spread global normed_f32 stores across row_blk 4..7 (one stream per block, off the inject blocks).
    float4* dst_g = (row_blk == (4 + grp))
        ? reinterpret_cast<float4*>(normed_f32 + t_off + h_off)
        : nullptr;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int idx4 = (k * 4 + g_wid) * 32 + lane;
        uint2 wv = nw2[idx4];
        const __half2* hw = reinterpret_cast<const __half2*>(&wv);
        float2 fw0 = __half22float2(hw[0]);
        float2 fw1 = __half22float2(hw[1]);
        float4 y = make_float4(
            vv[k].x * inv * (1.0f + fw0.x),
            vv[k].y * inv * (1.0f + fw0.y),
            vv[k].z * inv * (1.0f + fw1.x),
            vv[k].w * inv * (1.0f + fw1.y));
        if (dst_g) dst_g[idx4] = y;
        s_normed[idx4 & 1][grp * 256 + (idx4 >> 1)] = y;
    }
    __syncthreads();

    float a0 = 0.0f;
    float a1 = 0.0f;
    float ai = 0.0f;
    #pragma unroll 4
    for (int st = 0; st < 8; ++st) {
        const int i = st * 128 + ltid;
        float4 y0 = s_normed[0][i];
        float4 y1 = s_normed[1][i];
        uint4 wa = (st == 0) ? w0a : ((FAST_1WAVE && st == 1) ? w1a : ld_global_cs_u4(wp0 + i));
        uint4 wb = (st == 0) ? w0b : ((FAST_1WAVE && st == 1) ? w1b : ld_global_cs_u4(wp1 + i));
        a0 += hc_dot_vec8_u4(y0, y1, wa);
        a1 += hc_dot_vec8_u4(y0, y1, wb);
        if (do_inj) {
            uint4 iw = (st == 0) ? iw0 : ((FAST_1WAVE && st == 1) ? iw1 : ld_global_cs_u4(injp + i));
            ai += hc_dot_vec8_u4(y0, y1, iw);
        }
    }

    hc_down_r8_epilogue(a0, a1, ai, row_blk, t, blk_inj, tmp_f32, post);
}

// 8-row-parallel 512-thread exact-order down+folded-inject for T == 8 (grid = (32, 8) = 2 blocks/SM).
// Shares each normed_f32 float4 pair across 2 rows in registers and 4 groups in L1.
__global__ __launch_bounds__(512, 2) void gr_down_rp8_h2048_hc4_kernel(
    const float* __restrict__ normed_f32, // [T, 8192]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ tmp_f32,          // [T, 256]
    float* __restrict__ post              // [T, 4] or nullptr
) {
    const int tid = threadIdx.x;
    const int grp = tid >> 7;         // 0..3
    const int ltid = tid & 127;       // 0..127
    const int row_blk = blockIdx.x;   // 0..31
    const int t = blockIdx.y;         // 0..T-1
    const int grp_row0 = row_blk * 8 + grp * 2;
    const bool blk_inj = (row_blk < 4) && (post != nullptr) && (inject_w != nullptr);
    const bool do_inj = blk_inj && (grp == 0);

    const uint4* wp0 = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(grp_row0) * 8192);
    const uint4* wp1 = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(grp_row0 + 1) * 8192);
    const uint4* injp = do_inj
        ? reinterpret_cast<const uint4*>(inject_w + static_cast<size_t>(row_blk) * 8192)
        : nullptr;
    const float4* xf = reinterpret_cast<const float4*>(
        normed_f32 + static_cast<size_t>(t) * 8192);

    float a0 = 0.0f;
    float a1 = 0.0f;
    float ai = 0.0f;
    #pragma unroll 4
    for (int st = 0; st < 8; ++st) {
        const int i = st * 128 + ltid;
        float4 x0 = xf[i * 2];
        float4 x1 = xf[i * 2 + 1];
        a0 += hc_dot_vec8_u4(x0, x1, ld_global_cs_u4(wp0 + i));
        a1 += hc_dot_vec8_u4(x0, x1, ld_global_cs_u4(wp1 + i));
        if (do_inj) ai += hc_dot_vec8_u4(x0, x1, ld_global_cs_u4(injp + i));
    }

    hc_down_r8_epilogue(a0, a1, ai, row_blk, t, blk_inj, tmp_f32, post);
}

// T in 1..8 swizzled half-warp (16 lanes/row) up projection (RANK == 256) + sigmoid collapse for HC == 4.
// Grid: (ceil(T / MT), ceil(H / 8)), Block: 128 (8 blocks/SM).
// Reduction order (wa + wb) followed by shfl_xor(8, 4, 2, 1) matches 32-lane warp_reduce_sum bitwise.
template<int MT>
__global__ __launch_bounds__(128, 8) void gr_up_collapse_hw16_r256_hc4_kernel(
    const float* __restrict__ tmp_f32,    // [T, 256]
    const fp16* __restrict__ up_w,        // [4 * H, 256]
    const float* __restrict__ normed_f32, // [T, 4, H]
    fp16* __restrict__ out_mixed,         // [T, H]
    int T, int H
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int half_id = lane >> 4;
    const int hlane = lane & 15;
    const unsigned mask = half_id ? 0xffff0000u : 0x0000ffffu;
    const int t0 = blockIdx.x * MT;
    const int d = (blockIdx.y * 4 + wid) * 2 + half_id;
    if (d >= H) return;

    float4 tv0[MT][2], tv1[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        int t = t0 + m;
        if (t < T) {
            const float4* tp = reinterpret_cast<const float4*>(tmp_f32 + static_cast<size_t>(t) * 256);
            tv0[m][0] = tp[hlane * 2];
            tv0[m][1] = tp[hlane * 2 + 1];
            tv1[m][0] = tp[(hlane + 16) * 2];
            tv1[m][1] = tp[(hlane + 16) * 2 + 1];
        }
    }

    auto hreduce = [&](float v) {
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            v += __shfl_xor_sync(mask, v, off);
        }
        return v;
    };

    const uint4* up4 = reinterpret_cast<const uint4*>(up_w);
    float my_l[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        size_t ro = static_cast<size_t>(h * H + d) << 5;
        uint4 wa = ld_global_cs_u4(up4 + ro + hlane);
        uint4 wb = ld_global_cs_u4(up4 + ro + hlane + 16);
        const __half2* ha = reinterpret_cast<const __half2*>(&wa);
        const __half2* hb = reinterpret_cast<const __half2*>(&wb);
        float2 a0 = __half22float2(ha[0]), a1 = __half22float2(ha[1]);
        float2 a2 = __half22float2(ha[2]), a3 = __half22float2(ha[3]);
        float2 b0 = __half22float2(hb[0]), b1 = __half22float2(hb[1]);
        float2 b2 = __half22float2(hb[2]), b3 = __half22float2(hb[3]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int t = t0 + m;
            if (t < T) {
                float lh = hreduce(
                    hc_dot_vec8_unpacked(tv0[m][0], tv0[m][1], a0, a1, a2, a3)
                    + hc_dot_vec8_unpacked(tv1[m][0], tv1[m][1], b0, b1, b2, b3));
                if (hlane == m) my_l[h] = lh;
            }
        }
    }

    if (hlane < MT && (t0 + hlane) < T) {
        int t = t0 + hlane;
        size_t base = static_cast<size_t>(t) * 4 * H + d;
        float g0 = 1.0f / (1.0f + expf(-my_l[0]));
        float g1 = 1.0f / (1.0f + expf(-my_l[1]));
        float g2 = 1.0f / (1.0f + expf(-my_l[2]));
        float g3 = 1.0f / (1.0f + expf(-my_l[3]));
        float sum = g0 * normed_f32[base]
                  + g1 * normed_f32[base + H]
                  + g2 * normed_f32[base + 2 * H]
                  + g3 * normed_f32[base + 3 * H];
        out_mixed[static_cast<size_t>(t) * H + d] = __float2half(sum * 0.25f);
    }
}

// Up to four input rows share eight weight vectors (four for the injection block).
// Halves input L2 traffic relative to 4-column blocks and covers any rows > 8,
// preserving the exact warp and CTA reduction order of gr_down_rp8_h2048_hc4_kernel.
__global__ __launch_bounds__(128, 4)
void gr_down_verify_h2048_hc4_kernel(
    const float* __restrict__ x, const fp16* __restrict__ w, const fp16* __restrict__ inj,
    float* __restrict__ tmp, float* __restrict__ post, int rows
) {
    const int t0 = blockIdx.x * 4;
    const int n0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const bool apply = n0 == 256;
    const auto* weight = reinterpret_cast<const uint4*>(
        apply ? inj : w + static_cast<size_t>(n0) * 8192);
    const int active_t = min(4, rows - t0);
    float sums[4][8] = {};

    auto accumulate = [&](auto apply_tag, auto full_tag) __attribute__((always_inline)) {
        constexpr int kCols = decltype(apply_tag)::value ? 4 : 8;
        constexpr bool kFull = decltype(full_tag)::value;
        #pragma unroll 1
        for (int i = tid; i < 1024; i += 128) {
            float4 x0[4], x1[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (kFull || t < active_t) {
                    const auto* row = reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(t + t0) * 8192 + i * 8);
                    x0[t] = row[0];
                    x1[t] = row[1];
                }
            }
            #pragma unroll
            for (int n = 0; n < kCols; ++n) {
                const uint4 wv = __ldg(weight + n * 1024 + i);
                const __half2* hw = reinterpret_cast<const __half2*>(&wv);
                const float2 f0 = __half22float2(hw[0]);
                const float2 f1 = __half22float2(hw[1]);
                const float2 f2 = __half22float2(hw[2]);
                const float2 f3 = __half22float2(hw[3]);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (kFull || t < active_t) {
                        sums[t][n] += hc_dot_vec8_unpacked(x0[t], x1[t], f0, f1, f2, f3);
                    }
                }
            }
        }
    };

    if (!apply && active_t == 4) {
        accumulate(std::false_type{}, std::true_type{});
    } else if (apply) {
        accumulate(std::true_type{}, std::false_type{});
    } else {
        accumulate(std::false_type{}, std::false_type{});
    }

    __shared__ float ws[32][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            float v = warp_reduce_sum(sums[t][n]);
            if (lane == 0) ws[t * 8 + n][tid >> 5] = v;
        }
    }
    __syncthreads();
    const int o = tid >> 2;
    const int col = o & 7;
    float a = ws[o][lane & 3];
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    if ((lane & 3) == 0 && (!apply || col < 4)) {
        const int t = t0 + (o >> 3);
        if (t < rows) {
            const float b = a * 0.25f;
            if (apply) post[static_cast<size_t>(t) * 4 + col] = 2.f / (1.f + expf(-b));
            else tmp[static_cast<size_t>(t) * 256 + n0 + col] = b / (1.f + expf(-b));
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// T == 1 ROCm fused grouped RMSNorm + 2-row down projection + SiLU + folded inject.
// Grid: (128, 1), Block: 128 (4 waves/CTA, zero idle threads, halves redundant RMSNorms
// and LDS relative to the 256-CTA CUDA kernel). Bitwise identical to gr_norm_down_t1.
__global__ __launch_bounds__(128, 6)
void gr_norm_down_t1_r2_amd_kernel(
    const float* __restrict__ streams,    // [1, 4, 2048]
    const fp16* __restrict__ norm_w,      // [4, 2048]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ normed_f32,       // [1, 4, 2048]
    float* __restrict__ tmp_f32,          // [1, 256]
    float* __restrict__ post,             // [1, 4] or nullptr
    float eps
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int row0 = blockIdx.x * 2;
    const bool blk_inj = (blockIdx.x < 4) && (post != nullptr) && (inject_w != nullptr);

    __shared__ float s_buf[512];
    __shared__ float s_wsum[16];
    __shared__ float s_inv;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc_inj = 0.0f;

    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        const size_t stream_off = static_cast<size_t>(h) * 2048;
        const float4* sp = reinterpret_cast<const float4*>(streams + stream_off);
        const float4 va0 = sp[tid * 2];
        const float4 va1 = sp[tid * 2 + 1];
        const float4 vb0 = sp[(tid + 128) * 2];
        const float4 vb1 = sp[(tid + 128) * 2 + 1];

        const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w + stream_off);
        const uint4 nwa = nw4[tid];
        const uint4 nwb = nw4[tid + 128];

        // Exact 16-warp RMSNorm reduction matching gr_norm_vec4_kernel bitwise.
        s_buf[tid * 2] = va0.x * va0.x + va0.y * va0.y + va0.z * va0.z + va0.w * va0.w;
        s_buf[tid * 2 + 1] = va1.x * va1.x + va1.y * va1.y + va1.z * va1.z + va1.w * va1.w;
        s_buf[(tid + 128) * 2] = vb0.x * vb0.x + vb0.y * vb0.y + vb0.z * vb0.z + vb0.w * vb0.w;
        s_buf[(tid + 128) * 2 + 1] = vb1.x * vb1.x + vb1.y * vb1.y + vb1.z * vb1.z + vb1.w * vb1.w;
        __syncthreads();

        const float sq0 = warp_reduce_sum(s_buf[tid]);
        const float sq1 = warp_reduce_sum(s_buf[tid + 128]);
        const float sq2 = warp_reduce_sum(s_buf[tid + 256]);
        const float sq3 = warp_reduce_sum(s_buf[tid + 384]);
        if (lane == 0) {
            s_wsum[wid] = sq0;
            s_wsum[wid + 4] = sq1;
            s_wsum[wid + 8] = sq2;
            s_wsum[wid + 12] = sq3;
        }
        __syncthreads();

        if (wid == 0) {
            const float tot = warp_reduce_sum(lane < 16 ? s_wsum[lane] : 0.0f);
            if (lane == 0) {
                s_inv = rsqrtf(__fadd_rn(__fmul_rn(tot, 1.0f / 2048.0f), eps));
            }
        }
        __syncthreads();

        const float inv = s_inv;
        float4 ya0, ya1, yb0, yb1;
        hc_apply_norm_vec8(va0, va1, nwa, inv, ya0, ya1);
        hc_apply_norm_vec8(vb0, vb1, nwb, inv, yb0, yb1);

        if (blockIdx.x == 0) {
            float4* dp = reinterpret_cast<float4*>(normed_f32 + stream_off);
            dp[tid * 2] = ya0;
            dp[tid * 2 + 1] = ya1;
            dp[(tid + 128) * 2] = yb0;
            dp[(tid + 128) * 2 + 1] = yb1;
        }

        const uint4* wp0 = reinterpret_cast<const uint4*>(
            down_w + static_cast<size_t>(row0) * 8192 + stream_off);
        const uint4* wp1 = reinterpret_cast<const uint4*>(
            down_w + static_cast<size_t>(row0 + 1) * 8192 + stream_off);
        acc0 += hc_dot_vec8_u4(ya0, ya1, ld_global_cs_u4(wp0 + tid));
        acc0 += hc_dot_vec8_u4(yb0, yb1, ld_global_cs_u4(wp0 + tid + 128));
        acc1 += hc_dot_vec8_u4(ya0, ya1, ld_global_cs_u4(wp1 + tid));
        acc1 += hc_dot_vec8_u4(yb0, yb1, ld_global_cs_u4(wp1 + tid + 128));
        if (blk_inj) {
            const uint4* ip = reinterpret_cast<const uint4*>(
                inject_w + static_cast<size_t>(blockIdx.x) * 8192 + stream_off);
            acc_inj += hc_dot_vec8_u4(ya0, ya1, ld_global_cs_u4(ip + tid));
            acc_inj += hc_dot_vec8_u4(yb0, yb1, ld_global_cs_u4(ip + tid + 128));
        }
        if (h < 3) __syncthreads();
    }

    __shared__ float ws[3][4];
    const float s0 = warp_reduce_sum(acc0);
    const float s1 = warp_reduce_sum(acc1);
    if (lane == 0) {
        ws[0][wid] = s0;
        ws[1][wid] = s1;
    }
    if (blk_inj) {
        const float si = warp_reduce_sum(acc_inj);
        if (lane == 0) ws[2][wid] = si;
    }
    __syncthreads();

    if (wid == 0 && lane < (blk_inj ? 3 : 2)) {
        const float v = (ws[lane][0] + ws[lane][2]) + (ws[lane][1] + ws[lane][3]);
        const float s = v * 0.25f;
        if (lane == 2) {
            post[blockIdx.x] = 2.0f / (1.0f + expf(-s));
        } else {
            tmp_f32[row0 + lane] = s / (1.0f + expf(-s));
        }
    }
}

// ROCm 4-row x 4-token down+inject kernel for rows >= 5.
// Grid: dim3((rows + 3) / 4, do_inject ? 65 : 64), Block: 128.
// Saturates 40 CUs better than 33-block 8-row tiles, cuts VGPR pressure (0 spills),
// issues all 4 weight loads in parallel, and preserves exact reduction order bitwise.
__global__ __launch_bounds__(128, 4)
void gr_down_verify_r4_amd_kernel(
    const float* __restrict__ x, const fp16* __restrict__ w, const fp16* __restrict__ inj,
    float* __restrict__ tmp, float* __restrict__ post, int rows
) {
    const int t0 = blockIdx.x * 4;
    const int n0 = blockIdx.y * 4;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool apply = (n0 == 256);
    const int active_t = min(4, rows - t0);
    const uint4* weight = reinterpret_cast<const uint4*>(
        apply ? inj : w + static_cast<size_t>(n0) * 8192);
    float sums[4][4] = {};

    auto accumulate = [&](auto full_tag) __attribute__((always_inline)) {
        constexpr bool kFull = decltype(full_tag)::value;
        #pragma unroll 1
        for (int i = tid; i < 1024; i += 128) {
            uint4 wv[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                wv[n] = ld_global_cs_u4(weight + n * 1024 + i);
            }
            float4 x0[4], x1[4];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (kFull || t < active_t) {
                    const auto* row = reinterpret_cast<const float4*>(
                        x + static_cast<size_t>(t + t0) * 8192 + i * 8);
                    x0[t] = row[0];
                    x1[t] = row[1];
                }
            }
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const __half2* hw = reinterpret_cast<const __half2*>(&wv[n]);
                const float2 f0 = __half22float2(hw[0]);
                const float2 f1 = __half22float2(hw[1]);
                const float2 f2 = __half22float2(hw[2]);
                const float2 f3 = __half22float2(hw[3]);
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    if (kFull || t < active_t) {
                        sums[t][n] += hc_dot_vec8_unpacked(x0[t], x1[t], f0, f1, f2, f3);
                    }
                }
            }
        }
    };

    if (active_t == 4) {
        accumulate(std::true_type{});
    } else {
        accumulate(std::false_type{});
    }

    __shared__ float ws[16][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < active_t) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float v = warp_reduce_sum(sums[t][n]);
                if (lane == 0) ws[t * 4 + n][wid] = v;
            }
        }
    }
    __syncthreads();

    if (tid < active_t * 4) {
        const int t_loc = tid >> 2;
        const int col = tid & 3;
        const float a = (ws[tid][0] + ws[tid][2]) + (ws[tid][1] + ws[tid][3]);
        const float b = a * 0.25f;
        const int t = t0 + t_loc;
        if (apply) {
            post[static_cast<size_t>(t) * 4 + col] = 2.0f / (1.0f + expf(-b));
        } else {
            tmp[static_cast<size_t>(t) * 256 + n0 + col] = b / (1.0f + expf(-b));
        }
    }
}
#endif // defined(__HIP_PLATFORM_AMD__)

inline void launch_hc_small_h2048_hc4_r256(
    cudaStream_t stream,
    const float* in_streams,
    const fp16* norm_w,
    const fp16* down_w,
    const fp16* inject_w,
    const fp16* up_w,
    float* normed_f32,
    float* tmp_f32,
    fp16* out_mixed,
    float* out_post,
    int rows,
    float eps
) {
    constexpr int HC = 4;
    constexpr int H = 2048;
    const bool do_inject = (out_post != nullptr) && (inject_w != nullptr);
    const fp16* inj_w = do_inject ? inject_w : nullptr;
    float* post_ptr = do_inject ? out_post : nullptr;

#if defined(__HIP_PLATFORM_AMD__)
    if (rows == 1) {
        gr_norm_down_t1_r2_amd_kernel<<<128, 128, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_t1_r2_amd_kernel");

        gr_up_collapse_hw16_r256_hc4_kernel<1><<<dim3(1, (H + 7) / 8), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, 1, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<1>");
    } else if (rows <= 4) {
        gr_norm_down_r8_h2048_hc4_kernel<true><<<dim3(rows, 32), 512, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_r8_h2048_hc4_kernel<true>");

        gr_up_collapse_hw16_r256_hc4_kernel<1><<<dim3(rows, (H + 7) / 8), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<1>");
    } else {
        gr_norm_vec4_kernel<<<dim3(rows, HC), 512, 0, stream>>>(
            in_streams, norm_w, normed_f32, HC, H, eps);
        check_cuda(cudaGetLastError(), "gr_norm_vec4_kernel");

        const int t_tiles = (rows + 3) / 4;
        gr_down_verify_r4_amd_kernel<<<dim3(t_tiles, do_inject ? 65 : 64), 128, 0, stream>>>(
            normed_f32, down_w, inj_w, tmp_f32, post_ptr, rows);
        check_cuda(cudaGetLastError(), "gr_down_verify_r4_amd_kernel");

        gr_up_collapse_hw16_r256_hc4_kernel<4><<<dim3(t_tiles, (H + 7) / 8), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<4>");
    }
#else
    if (rows == 1) {
        gr_norm_down_t1_h2048_hc4_kernel<<<256, 256, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_t1_h2048_hc4_kernel");
    } else if (rows <= 4) {
        gr_norm_down_r8_h2048_hc4_kernel<true><<<dim3(rows, 32), 512, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_r8_h2048_hc4_kernel<true>");
    } else if (rows <= 7) {
        gr_norm_down_r8_h2048_hc4_kernel<false><<<dim3(32, rows), 512, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_r8_h2048_hc4_kernel<false>");
    } else {
        gr_norm_vec4_kernel<<<dim3(rows, HC), 512, 0, stream>>>(
            in_streams, norm_w, normed_f32, HC, H, eps);
        check_cuda(cudaGetLastError(), "gr_norm_vec4_kernel");

        if (rows > 8) {
            gr_down_verify_h2048_hc4_kernel<<<dim3((rows + 3) / 4, do_inject ? 33 : 32), 128, 0, stream>>>(
                normed_f32, down_w, inj_w, tmp_f32, post_ptr, rows);
        } else {
            gr_down_rp8_h2048_hc4_kernel<<<dim3(32, rows), 512, 0, stream>>>(
                normed_f32, down_w, inj_w, tmp_f32, post_ptr);
        }
        check_cuda(cudaGetLastError(), "gr_down_h2048_hc4");
    }

    if (rows <= 4) {
        gr_up_collapse_hw16_r256_hc4_kernel<1><<<dim3(rows, (H + 7) / 8), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<1>");
    } else {
        const int u_tiles = (rows + 1) / 2;
        gr_up_collapse_hw16_r256_hc4_kernel<2><<<dim3(u_tiles, (H + 7) / 8), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<2>");
    }
#endif
}

} // namespace qwen4
