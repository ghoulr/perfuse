#pragma once

// Bitwise-exact specialized small-batch HyperConnection (GatedResidual) kernels
// for Qwen4 (HC == 4, H == 2048, RANK == 256, T in 1..8).
//
// Every kernel preserves the exact FP32 accumulation and reduction order of
// gr_norm_vec4_kernel, gr_down_silu_inject_kernel, and gr_up_collapse_r256_kernel:
// - 0-bit difference vs the original small-row kernels for all T in 1..8
// - 0-bit difference between single-row (T == 1) and multi-row (T in 2..8)
// - T == 1 fuses grouped RMSNorm with down+SiLU+folded-inject (2 kernels total,
//   256 blocks x 256 threads = 2 blocks/SM, eliminating gr_norm launch & inject tail).
// - T in 2..8 use 4-row-parallel 512-thread exact-order down+folded-inject
//   kernels (grid.x = 64, 1 barrier, 80-160 B smem) sharing normed_f32 in L1
//   across 4 concurrent 128-thread row groups (MT=1 for T=2..4, MT=2 for T=5..8).
// - Up+collapse uses 8-lane (T == 1) and 16-lane (T in 2..8) sub-warp reductions
//   matching the 32-lane XOR-butterfly reduction tree bitwise.

namespace qwen4 {

using fp16 = __half;

__device__ __forceinline__ uint4 hc_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ float hc_dot_vec8_unpacked(
    float4 x0, float4 x1, float2 f0, float2 f1, float2 f2, float2 f3
) {
    float acc = fmaf(x0.x, f0.x, 0.0f);
    acc = fmaf(x0.y, f0.y, acc);
    acc = fmaf(x0.z, f1.x, acc);
    acc = fmaf(x0.w, f1.y, acc);
    acc = fmaf(x1.x, f2.x, acc);
    acc = fmaf(x1.y, f2.y, acc);
    acc = fmaf(x1.z, f3.x, acc);
    acc = fmaf(x1.w, f3.y, acc);
    return acc;
}

__device__ __forceinline__ float hc_dot_vec8_u4(float4 x0, float4 x1, uint4 w) {
    const __half2* hw = reinterpret_cast<const __half2*>(&w);
    return hc_dot_vec8_unpacked(
        x0, x1,
        __half22float2(hw[0]), __half22float2(hw[1]),
        __half22float2(hw[2]), __half22float2(hw[3]));
}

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
        uint4 dwa = hc_ld_cs_u4(wp + h_tid);
        uint4 dwb = hc_ld_cs_u4(wp + h_tid + 128);
        uint4 iwa = make_uint4(0, 0, 0, 0);
        uint4 iwb = make_uint4(0, 0, 0, 0);
        if (do_inj) {
            const uint4* ip = reinterpret_cast<const uint4*>(
                inject_w + static_cast<size_t>(row) * 8192 + stream_off);
            iwa = hc_ld_cs_u4(ip + h_tid);
            iwb = hc_ld_cs_u4(ip + h_tid + 128);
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

// T in 2..4 down projection + SiLU + folded inject.
// Grid: (64, T), Block: 512 (4 independent 128-thread row groups).
// Each group processes one down_w row across all 8 K-steps in exact sequential
// order while sharing normed_f32 across all 4 groups (4x fewer CTAs reading
// normed_f32 than 1-row blocks, 80 B smem, 1 barrier).
__global__ __launch_bounds__(512, 2) void gr_down_rp4_m1_h2048_hc4_kernel(
    const float* __restrict__ normed_f32, // [T, 8192]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ tmp_f32,          // [T, 256]
    float* __restrict__ post              // [T, 4] or nullptr
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 7;         // 0..3 (row within block)
    const int g_wid = (tid >> 5) & 3; // 0..3 (warp within group)
    const int ltid = tid & 127;       // 0..127
    const int row_blk = blockIdx.x;   // 0..63
    const int t = blockIdx.y;
    const int blk_row0 = row_blk * 4;
    const int row = blk_row0 + grp;
    const bool blk_inj = (row_blk < 4) && (post != nullptr) && (inject_w != nullptr);
    const bool do_inj = blk_inj && (grp == 0);

    const uint4* wp = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(row) * 8192);
    const uint4* injp = do_inj
        ? reinterpret_cast<const uint4*>(inject_w + static_cast<size_t>(row_blk) * 8192)
        : nullptr;
    const float4* xf4 = reinterpret_cast<const float4*>(
        normed_f32 + static_cast<size_t>(t) * 8192);

    float acc = 0.0f;
    float acc_i = 0.0f;

    #pragma unroll 4
    for (int st = 0; st < 8; ++st) {
        const int i = st * 128 + ltid;
        float4 x0 = xf4[i * 2];
        float4 x1 = xf4[i * 2 + 1];
        acc += hc_dot_vec8_u4(x0, x1, hc_ld_cs_u4(wp + i));
        if (do_inj) {
            acc_i += hc_dot_vec8_u4(x0, x1, hc_ld_cs_u4(injp + i));
        }
    }

    __shared__ float s_warp[5][4];
    float s = warp_reduce_sum(acc);
    if (lane == 0) s_warp[grp][g_wid] = s;
    if (do_inj) {
        float si = warp_reduce_sum(acc_i);
        if (lane == 0) s_warp[4][g_wid] = si;
    }
    __syncthreads();

    const int wid = tid >> 5;
    if (wid < (blk_inj ? 5 : 4)) {
        float v = warp_reduce_sum(lane < 4 ? s_warp[wid][lane] : 0.0f);
        if (lane == 0) {
            float sc = v * 0.25f;
            if (wid == 4) {
                post[static_cast<size_t>(t) * 4 + row_blk] = 2.0f / (1.0f + expf(-sc));
            } else {
                tmp_f32[static_cast<size_t>(t) * 256 + blk_row0 + wid] = sc / (1.0f + expf(-sc));
            }
        }
    }
}

// T in 5..8 down projection + SiLU + folded inject (2 tokens/block).
// Grid: (64, ceil(T / 2)), Block: 512 (4 independent 128-thread row groups).
// Reuses unpacked down_w across 2 tokens per wave to keep grid <= 256 blocks
// while preserving exact sequential K-accumulation order (160 B smem, 1 barrier).
__global__ __launch_bounds__(512, 2) void gr_down_rp4_m2_h2048_hc4_kernel(
    const float* __restrict__ normed_f32, // [T, 8192]
    const fp16* __restrict__ down_w,      // [256, 8192]
    const fp16* __restrict__ inject_w,    // [4, 8192] or nullptr
    float* __restrict__ tmp_f32,          // [T, 256]
    float* __restrict__ post,             // [T, 4] or nullptr
    int T
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 7;         // 0..3 (row within block)
    const int g_wid = (tid >> 5) & 3; // 0..3 (warp within group)
    const int ltid = tid & 127;       // 0..127
    const int row_blk = blockIdx.x;   // 0..63
    const int t0 = blockIdx.y * 2;
    const int blk_row0 = row_blk * 4;
    const int row = blk_row0 + grp;
    const bool blk_inj = (row_blk < 4) && (post != nullptr) && (inject_w != nullptr);
    const bool do_inj = blk_inj && (grp == 0);
    const bool has1 = (t0 + 1) < T;

    const uint4* wp = reinterpret_cast<const uint4*>(
        down_w + static_cast<size_t>(row) * 8192);
    const uint4* injp = do_inj
        ? reinterpret_cast<const uint4*>(inject_w + static_cast<size_t>(row_blk) * 8192)
        : nullptr;
    const float4* xf0 = reinterpret_cast<const float4*>(
        normed_f32 + static_cast<size_t>(t0) * 8192);

    float a0 = 0.0f;
    float a1 = 0.0f;
    float ai0 = 0.0f;
    float ai1 = 0.0f;

    if (has1) {
        const float4* xf1 = reinterpret_cast<const float4*>(
            normed_f32 + static_cast<size_t>(t0 + 1) * 8192);
        #pragma unroll 4
        for (int st = 0; st < 8; ++st) {
            const int i = st * 128 + ltid;
            uint4 wv = hc_ld_cs_u4(wp + i);
            const __half2* hw = reinterpret_cast<const __half2*>(&wv);
            float2 f0 = __half22float2(hw[0]);
            float2 f1 = __half22float2(hw[1]);
            float2 f2 = __half22float2(hw[2]);
            float2 f3 = __half22float2(hw[3]);
            float4 x0a = xf0[i * 2];
            float4 x0b = xf0[i * 2 + 1];
            float4 x1a = xf1[i * 2];
            float4 x1b = xf1[i * 2 + 1];
            a0 += hc_dot_vec8_unpacked(x0a, x0b, f0, f1, f2, f3);
            a1 += hc_dot_vec8_unpacked(x1a, x1b, f0, f1, f2, f3);
            if (do_inj) {
                uint4 iw = hc_ld_cs_u4(injp + i);
                const __half2* ih = reinterpret_cast<const __half2*>(&iw);
                float2 j0 = __half22float2(ih[0]);
                float2 j1 = __half22float2(ih[1]);
                float2 j2 = __half22float2(ih[2]);
                float2 j3 = __half22float2(ih[3]);
                ai0 += hc_dot_vec8_unpacked(x0a, x0b, j0, j1, j2, j3);
                ai1 += hc_dot_vec8_unpacked(x1a, x1b, j0, j1, j2, j3);
            }
        }
    } else {
        #pragma unroll 4
        for (int st = 0; st < 8; ++st) {
            const int i = st * 128 + ltid;
            float4 x0a = xf0[i * 2];
            float4 x0b = xf0[i * 2 + 1];
            a0 += hc_dot_vec8_u4(x0a, x0b, hc_ld_cs_u4(wp + i));
            if (do_inj) {
                ai0 += hc_dot_vec8_u4(x0a, x0b, hc_ld_cs_u4(injp + i));
            }
        }
    }

    __shared__ float s_warp[5][2][4];
    float s0 = warp_reduce_sum(a0);
    if (lane == 0) s_warp[grp][0][g_wid] = s0;
    if (has1) {
        float s1 = warp_reduce_sum(a1);
        if (lane == 0) s_warp[grp][1][g_wid] = s1;
    }
    if (do_inj) {
        float si0 = warp_reduce_sum(ai0);
        if (lane == 0) s_warp[4][0][g_wid] = si0;
        if (has1) {
            float si1 = warp_reduce_sum(ai1);
            if (lane == 0) s_warp[4][1][g_wid] = si1;
        }
    }
    __syncthreads();

    const int wid = tid >> 5;
    const int n_m = has1 ? 2 : 1;
    const int total_out = (blk_inj ? 5 : 4) * n_m;
    if (wid < total_out) {
        int m = has1 ? (wid & 1) : 0;
        int r = has1 ? (wid >> 1) : wid;
        float v = warp_reduce_sum(lane < 4 ? s_warp[r][m][lane] : 0.0f);
        if (lane == 0) {
            float sc = v * 0.25f;
            if (r == 4) {
                post[static_cast<size_t>(t0 + m) * 4 + row_blk] = 2.0f / (1.0f + expf(-sc));
            } else {
                tmp_f32[static_cast<size_t>(t0 + m) * 256 + blk_row0 + r] = sc / (1.0f + expf(-sc));
            }
        }
    }
}

// T == 1 quarter-warp (8 lanes/row) up projection (RANK == 256) + sigmoid collapse for HC == 4.
// Grid: (ceil(H / 16), 1), Block: 128.
// Reduction order (w0 + w2) + (w1 + w3) followed by shfl_xor(4, 2, 1) matches 32-lane warp_reduce_sum bitwise.
__global__ void gr_up_collapse_qw8_r256_hc4_kernel(
    const float* __restrict__ tmp_f32,    // [1, 256]
    const fp16* __restrict__ up_w,        // [4 * H, 256]
    const float* __restrict__ normed_f32, // [1, 4, H]
    fp16* __restrict__ out_mixed,         // [1, H]
    int H
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int qid = lane >> 3;
    const int qlane = lane & 7;
    const unsigned mask = 0xffu << (qid * 8);
    const int d = (blockIdx.x * 4 + wid) * 4 + qid;
    if (d >= H) return;

    const float4* tp = reinterpret_cast<const float4*>(tmp_f32);
    float4 t0a = tp[qlane * 2];
    float4 t0b = tp[qlane * 2 + 1];
    float4 t1a = tp[(qlane + 8) * 2];
    float4 t1b = tp[(qlane + 8) * 2 + 1];
    float4 t2a = tp[(qlane + 16) * 2];
    float4 t2b = tp[(qlane + 16) * 2 + 1];
    float4 t3a = tp[(qlane + 24) * 2];
    float4 t3b = tp[(qlane + 24) * 2 + 1];

    auto qreduce = [&](float v) {
        v += __shfl_xor_sync(mask, v, 4);
        v += __shfl_xor_sync(mask, v, 2);
        v += __shfl_xor_sync(mask, v, 1);
        return v;
    };

    const uint4* up4 = reinterpret_cast<const uint4*>(up_w);
    float my_l[4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        size_t ro = static_cast<size_t>(h * H + d) << 5;
        uint4 w0 = hc_ld_cs_u4(up4 + ro + qlane);
        uint4 w1 = hc_ld_cs_u4(up4 + ro + qlane + 8);
        uint4 w2 = hc_ld_cs_u4(up4 + ro + qlane + 16);
        uint4 w3 = hc_ld_cs_u4(up4 + ro + qlane + 24);
        float p = (hc_dot_vec8_u4(t0a, t0b, w0) + hc_dot_vec8_u4(t2a, t2b, w2))
                + (hc_dot_vec8_u4(t1a, t1b, w1) + hc_dot_vec8_u4(t3a, t3b, w3));
        my_l[h] = qreduce(p);
    }

    if (qlane == 0) {
        float g0 = 1.0f / (1.0f + expf(-my_l[0]));
        float g1 = 1.0f / (1.0f + expf(-my_l[1]));
        float g2 = 1.0f / (1.0f + expf(-my_l[2]));
        float g3 = 1.0f / (1.0f + expf(-my_l[3]));
        float sum = g0 * normed_f32[d]
                  + g1 * normed_f32[d + H]
                  + g2 * normed_f32[d + 2 * H]
                  + g3 * normed_f32[d + 3 * H];
        out_mixed[d] = __float2half(sum * 0.25f);
    }
}

// T in 2..8 half-warp (16 lanes/row) up projection (RANK == 256) + sigmoid collapse for HC == 4.
// Grid: (ceil(H / 8), ceil(T / MT)), Block: 128.
// Reduction order (wa + wb) followed by shfl_xor(8, 4, 2, 1) matches 32-lane warp_reduce_sum bitwise.
template<int MT>
__global__ void gr_up_collapse_hw16_r256_hc4_kernel(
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
    const int t0 = blockIdx.y * MT;
    const int d = (blockIdx.x * 4 + wid) * 2 + half_id;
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
        uint4 wa = hc_ld_cs_u4(up4 + ro + hlane);
        uint4 wb = hc_ld_cs_u4(up4 + ro + hlane + 16);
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

    if (rows == 1) {
        gr_norm_down_t1_h2048_hc4_kernel<<<256, 256, 0, stream>>>(
            in_streams, norm_w, down_w, inj_w, normed_f32, tmp_f32, post_ptr, eps);
        check_cuda(cudaGetLastError(), "gr_norm_down_t1_h2048_hc4_kernel");

        gr_up_collapse_qw8_r256_hc4_kernel<<<(H + 15) / 16, 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_qw8_r256_hc4_kernel");
        return;
    }

    gr_norm_vec4_kernel<<<dim3(rows, HC), 512, 0, stream>>>(
        in_streams, norm_w, normed_f32, HC, H, eps);
    check_cuda(cudaGetLastError(), "gr_norm_vec4_kernel");

    if (rows <= 4) {
        gr_down_rp4_m1_h2048_hc4_kernel<<<dim3(64, rows), 512, 0, stream>>>(
            normed_f32, down_w, inj_w, tmp_f32, post_ptr);
        check_cuda(cudaGetLastError(), "gr_down_rp4_m1_h2048_hc4_kernel");
    } else {
        const int t_tiles = (rows + 1) / 2;
        gr_down_rp4_m2_h2048_hc4_kernel<<<dim3(64, t_tiles), 512, 0, stream>>>(
            normed_f32, down_w, inj_w, tmp_f32, post_ptr, rows);
        check_cuda(cudaGetLastError(), "gr_down_rp4_m2_h2048_hc4_kernel");
    }

    if (rows <= 6) {
        const int u_tiles = (rows + 1) / 2;
        gr_up_collapse_hw16_r256_hc4_kernel<2><<<dim3((H + 7) / 8, u_tiles), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<2>");
    } else {
        const int u_tiles = (rows + 3) / 4;
        gr_up_collapse_hw16_r256_hc4_kernel<4><<<dim3((H + 7) / 8, u_tiles), 128, 0, stream>>>(
            tmp_f32, up_w, normed_f32, out_mixed, rows, H);
        check_cuda(cudaGetLastError(), "gr_up_collapse_hw16_r256_hc4_kernel<4>");
    }
}

} // namespace qwen4
