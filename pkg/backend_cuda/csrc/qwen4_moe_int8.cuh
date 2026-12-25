#pragma once

// Opt-in SM 8.0+ INT8 (s8 x s8 -> s32) grouped EXL3 3-bit mul1 MoE prefill.
// Reuses existing EXL3 3-bit weights in VRAM, GPU buckets, scratch partial buffer,
// Hadamard transforms, and H-sliced router-order FP32 weighted reduction.

namespace qwen4 {

constexpr float MOE_INT8_W_SCALE_MUL1 = 0.027069091796875f; // 4 * fp16(0x1eee)
constexpr float MOE_INT8_K_SIGMA = 4.0f;
constexpr float MOE_INT8_SCALE_EPS = 1e-30f;
constexpr int MOE_INT8_MIN_TOKENS = 128;

__global__ void moe_int8_tok_rms_kernel(
    const fp16* __restrict__ x, float* __restrict__ tok_rms, int ct, int H
) {
    const int t = blockIdx.x;
    if (t >= ct) return;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blocks = H >> 7;
    float max_sq = 0.0f;
    for (int kb = wid; kb < blocks; kb += (blockDim.x >> 5)) {
        const auto p = *reinterpret_cast<const exl3::Pack<fp16>*>(
            x + static_cast<size_t>(t) * H + kb * 128 + lane * 4);
        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = __half2float(p.v[j]);
            sq += v * v;
        }
        max_sq = fmaxf(max_sq, warp_reduce_sum(sq));
    }
    __shared__ float s_max[8];
    if (lane == 0) s_max[wid] = max_sq;
    __syncthreads();
    if (wid == 0 && lane == 0) {
        float m = 0.0f;
        const int warps = static_cast<int>(blockDim.x >> 5);
        for (int i = 0; i < warps; ++i) m = fmaxf(m, s_max[i]);
        tok_rms[t] = sqrtf(m * (1.0f / 128.0f));
    }
}

__global__ void moe_int8_suh_rms_kernel(
    const fp16* const* __restrict__ suhs, float* __restrict__ out_rms, int E, int width
) {
    const int e = blockIdx.x;
    if (e >= E) return;
    const fp16* s = suhs[e];
    float sq = 0.0f;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = __half2float(s[i]);
        sq += v * v;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sm[8];
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        const int warps = static_cast<int>(blockDim.x >> 5);
        for (int i = 0; i < warps; ++i) tot += sm[i];
        out_rms[e] = sqrtf(tot / float(width));
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ void moe_int8_mma_m16n8k32(
    int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int32_t moe_int8_dp4a_su(int32_t a, uint32_t b, int32_t c) {
    int32_t d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t moe_int8_bfe16(uint32_t x, uint32_t pos) {
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(d) : "r"(x), "r"(pos));
    return d;
}

__device__ __forceinline__ uint32_t moe_int8_pack4_r(int32_t r0, int32_t r1, int32_t r2, int32_t r3) {
    return __byte_perm(__byte_perm(r0, r1, 0x0051u), __byte_perm(r2, r3, 0x0051u), 0x5410u);
}

__device__ __forceinline__ void moe_int8_decode_mul1_3bit(
    uint32_t word, int lane, uint32_t& b_n0, uint32_t& b_n1
) {
    int src = (lane - 1 - ((lane & 3) == 3)) & 31;
    uint32_t prev = __shfl_sync(0xffffffffu, word, src);
    const int shift = ((lane + 1) & 3) * 8;
    uint32_t lo = __funnelshift_r(word, prev, shift);
    uint32_t hi = prev >> shift;
    uint32_t p0 = __funnelshift_r(lo, hi, 18);
    uint32_t i0 = moe_int8_bfe16(p0, 3);
    uint32_t i1 = p0 & 0xffffu;
    uint32_t i2 = moe_int8_bfe16(lo, 15);
    uint32_t i3 = moe_int8_bfe16(lo, 12);
    uint32_t i4 = moe_int8_bfe16(lo, 9);
    uint32_t i5 = moe_int8_bfe16(lo, 6);
    uint32_t i6 = moe_int8_bfe16(lo, 3);
    uint32_t i7 = lo & 0xffffu;
    b_n0 = moe_int8_pack4_r(
        moe_int8_dp4a_su(0x40404040, i0 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i1 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i2 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i3 * 0x83dcd12du, -32529));
    b_n1 = moe_int8_pack4_r(
        moe_int8_dp4a_su(0x40404040, i4 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i5 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i6 * 0x83dcd12du, -32529),
        moe_int8_dp4a_su(0x40404040, i7 * 0x83dcd12du, -32529));
}

__device__ __forceinline__ void moe_int8_had128_h2_local(__half2& a, __half2& b) {
    __half2 s = __hadd2(a, b), d = __hsub2(a, b);
    uint32_t su = *reinterpret_cast<uint32_t*>(&s), du = *reinterpret_cast<uint32_t*>(&d);
    uint32_t xu = __byte_perm(su, du, 0x5410u), yu = __byte_perm(su, du, 0x7632u);
    __half2 p = __hadd2(*reinterpret_cast<__half2*>(&xu), *reinterpret_cast<__half2*>(&yu));
    __half2 q = __hsub2(*reinterpret_cast<__half2*>(&xu), *reinterpret_cast<__half2*>(&yu));
    uint32_t pu = *reinterpret_cast<uint32_t*>(&p), qu = *reinterpret_cast<uint32_t*>(&q);
    uint32_t ao = __byte_perm(pu, qu, 0x5410u), bo = __byte_perm(pu, qu, 0x7632u);
    a = *reinterpret_cast<__half2*>(&ao);
    b = *reinterpret_cast<__half2*>(&bo);
}

__device__ __forceinline__ void moe_int8_pack_h2_pi(__half2 a, __half2 b, int lane, uint32_t* dst_u32) {
    const __half2 hi_lim = __halves2half2(__float2half(127.0f), __float2half(127.0f));
    const __half2 lo_lim = __halves2half2(__float2half(-127.0f), __float2half(-127.0f));
    a = __hmin2(__hmax2(a, lo_lim), hi_lim);
    b = __hmin2(__hmax2(b, lo_lim), hi_lim);
    uint32_t p01 = __byte_perm(__half2int_rn(__low2half(a)), __half2int_rn(__high2half(a)), 0x0040u);
    uint32_t p23 = __byte_perm(__half2int_rn(__low2half(b)), __half2int_rn(__high2half(b)), 0x0040u);
    uint32_t pack = __byte_perm(p01, p23, 0x5410u);
    const int t = lane & 3, src_a = (lane & ~3) + (t >> 1);
    uint32_t va = __shfl_sync(0xffffffffu, pack, src_a);
    uint32_t vb = __shfl_sync(0xffffffffu, pack, src_a + 2);
    dst_u32[lane] = (t & 1) ? __byte_perm(va, vb, 0x7632u) : __byte_perm(va, vb, 0x5410u);
}

__device__ __forceinline__ void moe_int8_had128_pair_h2_quant_pi(
    __half2 g0, __half2 g1, __half2 u0, __half2 u1, int lane, uint32_t* dst_g, uint32_t* dst_u
) {
    moe_int8_had128_h2_local(g0, g1);
    moe_int8_had128_h2_local(u0, u1);
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
        uint32_t og0 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&g0), bit);
        uint32_t og1 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&g1), bit);
        uint32_t ou0 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&u0), bit);
        uint32_t ou1 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&u1), bit);
        g0 = hi ? __hsub2(*reinterpret_cast<__half2*>(&og0), g0) : __hadd2(g0, *reinterpret_cast<__half2*>(&og0));
        g1 = hi ? __hsub2(*reinterpret_cast<__half2*>(&og1), g1) : __hadd2(g1, *reinterpret_cast<__half2*>(&og1));
        u0 = hi ? __hsub2(*reinterpret_cast<__half2*>(&ou0), u0) : __hadd2(u0, *reinterpret_cast<__half2*>(&ou0));
        u1 = hi ? __hsub2(*reinterpret_cast<__half2*>(&ou1), u1) : __hadd2(u1, *reinterpret_cast<__half2*>(&ou1));
    }
    moe_int8_pack_h2_pi(g0, g1, lane, dst_g);
    moe_int8_pack_h2_pi(u0, u1, lane, dst_u);
}

__device__ __forceinline__ void moe_int8_quant128_fixed_pi(
    const float (&v)[4], float inv_s, int lane, uint32_t* dst_u32
) {
    int32_t q0 = __float2int_rn(fminf(fmaxf(v[0] * inv_s, -127.0f), 127.0f));
    int32_t q1 = __float2int_rn(fminf(fmaxf(v[1] * inv_s, -127.0f), 127.0f));
    int32_t q2 = __float2int_rn(fminf(fmaxf(v[2] * inv_s, -127.0f), 127.0f));
    int32_t q3 = __float2int_rn(fminf(fmaxf(v[3] * inv_s, -127.0f), 127.0f));
    uint32_t pack = __byte_perm(__byte_perm(q0, q1, 0x0040u), __byte_perm(q2, q3, 0x0040u), 0x5410u);
    const int t = lane & 3, src_a = (lane & ~3) + (t >> 1);
    uint32_t va = __shfl_sync(0xffffffffu, pack, src_a);
    uint32_t vb = __shfl_sync(0xffffffffu, pack, src_a + 2);
    dst_u32[lane] = (t & 1) ? __byte_perm(va, vb, 0x7632u) : __byte_perm(va, vb, 0x5410u);
}

#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Grouped Gate+Up INT8 kernel (BM=32, I=512 in 1 CTA, 16 warps, 4-sigma single-acc, Row512).
__launch_bounds__(512, 1)
__global__ void moe_grouped_gate_up_int8_kernel(
    const fp16* __restrict__ x,
    const float* __restrict__ tok_rms,            // [ct]
    const float* __restrict__ suh_rms_g,          // [E]
    const float* __restrict__ suh_rms_u,          // [E]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    const uint32_t* const* __restrict__ trs_g,
    const fp16* const* __restrict__ suhs_g,
    const fp16* const* __restrict__ svhs_g,
    const uint32_t* const* __restrict__ trs_u,
    const fp16* const* __restrict__ suhs_u,
    const fp16* const* __restrict__ svhs_u,
    const fp16* const* __restrict__ suhs_d,
    int8_t* __restrict__ x_rot_down_i8,           // [cm, I]
    float* __restrict__ x_rot_down_scale,         // [cm]
    int H, int I, int K, int t_offset, float k_sigma
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)x; (void)tok_rms; (void)suh_rms_g; (void)suh_rms_u;
    (void)sorted_m; (void)tile_expert; (void)tile_start; (void)tile_count; (void)num_tiles;
    (void)trs_g; (void)suhs_g; (void)svhs_g; (void)trs_u; (void)suhs_u; (void)svhs_u; (void)suhs_d;
    (void)x_rot_down_i8; (void)x_rot_down_scale; (void)H; (void)I; (void)K; (void)t_offset; (void)k_sigma;
    __trap();
    return;
#else
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

    constexpr int BM = 32, NB_CTA = 4, TOTAL_WARPS = 16, HALF_WARPS = 8, NT = 4;
    constexpr int A_STRIDE = 144, C_STRIDE = 132, STEP = 24;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = (wid >= HALF_WARPS) ? 1 : 0;
    const int w_local = is_up ? (wid - HALF_WARPS) : wid;
    const int group = lane >> 2;
    const int tid = lane & 3;

    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_meta[3];
    __shared__ float s_inv[2][BM];
    __shared__ float s_out_sc[2][BM];
    __shared__ alignas(16) union {
        int8_t a[2][2][BM][A_STRIDE];
        float c[2][16][C_STRIDE];
    } smem;

    if (threadIdx.x == 0) {
        s_meta[0] = tile_expert[tile_id];
        s_meta[1] = tile_start[tile_id];
        s_meta[2] = tile_count[tile_id];
    }
    __syncthreads();

    const int e = s_meta[0];
    const int row_start = s_meta[1];
    const int row_count = s_meta[2];
    const bool has_m1 = (row_count > 16);
    const float e_rms_g = suh_rms_g[e];
    const float e_rms_u = suh_rms_u[e];

    if (threadIdx.x < BM) {
        if (static_cast<int>(threadIdx.x) < row_count) {
            int local_m = sorted_m[row_start + threadIdx.x];
            int lt = local_m / K;
            s_tok[threadIdx.x] = t_offset + lt;
            float trms = tok_rms[lt];
            float sg = trms * e_rms_g * k_sigma;
            float su = trms * e_rms_u * k_sigma;
            bool ok_g = isfinite(sg) && sg > MOE_INT8_SCALE_EPS;
            bool ok_u = isfinite(su) && su > MOE_INT8_SCALE_EPS;
            s_inv[0][threadIdx.x] = ok_g ? ((127.0f * 0.08838834764831845f) / sg) : 0.0f;
            s_inv[1][threadIdx.x] = ok_u ? ((127.0f * 0.08838834764831845f) / su) : 0.0f;
            s_out_sc[0][threadIdx.x] = ok_g ? ((sg * (1.0f / 127.0f)) * MOE_INT8_W_SCALE_MUL1) : 0.0f;
            s_out_sc[1][threadIdx.x] = ok_u ? ((su * (1.0f / 127.0f)) * MOE_INT8_W_SCALE_MUL1) : 0.0f;
        } else {
            s_tok[threadIdx.x] = -1;
            s_inv[0][threadIdx.x] = 0.0f;
            s_inv[1][threadIdx.x] = 0.0f;
            s_out_sc[0][threadIdx.x] = 0.0f;
            s_out_sc[1][threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    const fp16* suh_g = suhs_g[e];
    const fp16* suh_u = suhs_u[e];
    const uint32_t* tr = is_up ? trs_u[e] : trs_g[e];
    const int cols = I >> 4;
    const int n_tile_base = w_local * NT;
    const size_t k_stride = static_cast<size_t>(cols) * STEP;

    int32_t sum[2][NT][2][4] = {};
    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 16;
    struct alignas(8) Half4 { __half2 lo, hi; };

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag, auto cs_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr bool DO_CS = decltype(cs_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
        constexpr int NROWS_W = ACTIVE_ROWS / TOTAL_WARPS;
        const int k_blocks = H >> 7;
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * STEP + exl3::mul1_3bit_word(lane);

        auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
            if constexpr (DO_CS) return moe_grouped_ld_cs_u32(p);
            else return *p;
        };
        auto load_pack = [&](const fp16* src, int kb) {
            return *reinterpret_cast<const Half4*>(src + kb * 128 + lane * 4);
        };
        auto load_x = [&](int tok, int kb) {
            return (tok >= 0) ? load_pack(x + static_cast<size_t>(tok) * H, kb) : Half4{};
        };
        auto xform_one = [&] __attribute__((always_inline)) (int stage, int r, int tok, Half4 xp, Half4 sg, Half4 su) {
            auto* gout = reinterpret_cast<uint32_t*>(&smem.a[stage][0][r][0]);
            auto* uout = reinterpret_cast<uint32_t*>(&smem.a[stage][1][r][0]);
            if (tok >= 0) {
                float scg = s_inv[0][r], scu = s_inv[1][r];
                float2 x0 = __half22float2(xp.lo), x1 = __half22float2(xp.hi);
                float2 sg0 = __half22float2(sg.lo), sg1 = __half22float2(sg.hi);
                float2 su0 = __half22float2(su.lo), su1 = __half22float2(su.hi);
                __half2 g0 = __floats2half2_rn(x0.x * sg0.x * scg, x0.y * sg0.y * scg);
                __half2 g1 = __floats2half2_rn(x1.x * sg1.x * scg, x1.y * sg1.y * scg);
                __half2 u0 = __floats2half2_rn(x0.x * su0.x * scu, x0.y * su0.y * scu);
                __half2 u1 = __floats2half2_rn(x1.x * su1.x * scu, x1.y * su1.y * scu);
                moe_int8_had128_pair_h2_quant_pi(g0, g1, u0, u1, lane, gout, uout);
            } else {
                gout[lane] = 0u;
                uout[lane] = 0u;
            }
        };

        int my_tok[NROWS_W];
        #pragma unroll
        for (int i = 0; i < NROWS_W; ++i) my_tok[i] = s_tok[wid + i * TOTAL_WARPS];
        {
            const auto sg0 = load_pack(suh_g, 0), su0 = load_pack(suh_u, 0);
            #pragma unroll
            for (int i = 0; i < NROWS_W; ++i) {
                xform_one(0, wid + i * TOTAL_WARPS, my_tok[i], load_x(my_tok[i], 0), sg0, su0);
            }
        }
        __syncthreads();

        uint32_t w_lo[NT], w_hi[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            w_lo[n] = load_w(tile_ptr + n * STEP);
            w_hi[n] = load_w(tile_ptr + k_stride + n * STEP);
        }

        #pragma unroll 1
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < k_blocks;
            Half4 sg = {}, su = {}, xp = {};
            if (more) {
                sg = load_pack(suh_g, kb + 1);
                su = load_pack(suh_u, kb + 1);
                xp = load_x(my_tok[0], kb + 1);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || more;
                if (has_next) tile_ptr += 2 * k_stride;
                uint32_t f[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    moe_grouped_ldmatrix_x4(f[m], &smem.a[cur][is_up][m * 16 + ldm_row0][ks * 32 + ldm_col0]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    moe_int8_decode_mul1_3bit(w_lo[n], lane, b0_lo, b1_lo);
                    moe_int8_decode_mul1_3bit(w_hi[n], lane, b0_hi, b1_hi);
                    if (has_next) {
                        w_lo[n] = load_w(tile_ptr + n * STEP);
                        w_hi[n] = load_w(tile_ptr + k_stride + n * STEP);
                    }
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        moe_int8_mma_m16n8k32(sum[m][n][0], f[m], b0_lo, b0_hi);
                        moe_int8_mma_m16n8k32(sum[m][n][1], f[m], b1_lo, b1_hi);
                    }
                }
                if constexpr (NROWS_W == 1) {
                    if (more && ks == 0) xform_one(cur ^ 1, wid, my_tok[0], xp, sg, su);
                } else {
                    if (more && (ks == 0 || ks == 2)) {
                        int i = ks >> 1;
                        auto row = xp;
                        if (i == 0) xp = load_x(my_tok[1], kb + 1);
                        xform_one(cur ^ 1, wid + i * TOTAL_WARPS, my_tok[i], row, sg, su);
                    }
                }
            }
            __syncthreads();
        }
    };

    auto disp = [&] __attribute__((always_inline)) (auto cs_tag) {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, cs_tag);
        else        run_k_loop(std::integral_constant<int, 1>{}, cs_tag);
    };
    if (tile_id >= num_tiles[1]) disp(std::true_type{});
    else disp(std::false_type{});

    const int ee = s_meta[0], rs = s_meta[1], rc = s_meta[2];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1 && !has_m1) break;
        if (mh > 0) __syncthreads();
        float sc0 = s_out_sc[is_up][mh * 16 + group];
        float sc1 = s_out_sc[is_up][mh * 16 + group + 8];
        float my_vd[NB_CTA][4];
        #pragma unroll
        for (int nb = 0; nb < NB_CTA; ++nb) {
            if (nb > 0) __syncthreads();
            const int nb_tile_lo = nb * 8, nb_tile_hi = nb_tile_lo + 8;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int local_n_tile = w_local * NT + n;
                if (local_n_tile >= nb_tile_lo && local_n_tile < nb_tile_hi) {
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb]) =
                        make_float2(float(sum[mh][n][0][0]) * sc0, float(sum[mh][n][0][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb]) =
                        make_float2(float(sum[mh][n][0][2]) * sc1, float(sum[mh][n][0][3]) * sc1);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb + 8]) =
                        make_float2(float(sum[mh][n][1][0]) * sc0, float(sum[mh][n][1][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb + 8]) =
                        make_float2(float(sum[mh][n][1][2]) * sc1, float(sum[mh][n][1][3]) * sc1);
                }
            }
            __syncthreads();
            const int valid = min(16, rc - mh * 16);
            if (wid < valid) {
                const int out_col = nb * 128 + lane * 4;
                const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_g[ee] + out_col);
                const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_u[ee] + out_col);
                const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(suhs_d[ee] + out_col);
                float4 pg = *reinterpret_cast<const float4*>(&smem.c[0][wid][lane * 4]);
                float4 pu = *reinterpret_cast<const float4*>(&smem.c[1][wid][lane * 4]);
                float vg[4] = {pg.x, pg.y, pg.z, pg.w};
                float vu[4] = {pu.x, pu.y, pu.z, pu.w};
                moe_grouped_had128_pair(vg, vu, lane);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float g = vg[i] * __half2float(svg.v[i]);
                    float u = vu[i] * __half2float(svu.v[i]);
                    my_vd[nb][i] = ((g / (1.0f + __expf(-g))) * u) * __half2float(sud.v[i]);
                }
                exl3::had128(my_vd[nb], lane);
            }
        }
        const int valid = min(16, rc - mh * 16);
        if (wid < valid) {
            float amax = 0.0f;
            #pragma unroll
            for (int nb = 0; nb < NB_CTA; ++nb) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(my_vd[nb][i]));
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const bool ok = isfinite(amax) && amax > MOE_INT8_SCALE_EPS;
            const float inv_s = ok ? (127.0f / amax) : 0.0f;
            const int pos = rs + mh * 16 + wid;
            #pragma unroll
            for (int nb = 0; nb < NB_CTA; ++nb) {
                uint32_t* dst_i8 = reinterpret_cast<uint32_t*>(
                    x_rot_down_i8 + static_cast<size_t>(pos) * I + nb * 128);
                moe_int8_quant128_fixed_pi(my_vd[nb], inv_s, lane, dst_i8);
            }
            if (lane == 0) {
                x_rot_down_scale[pos] = ok ? ((amax * (1.0f / 127.0f)) * MOE_INT8_W_SCALE_MUL1) : 0.0f;
            }
        }
    }
#endif
}

// Grouped Down INT8 kernel (BM=32, 256 cols/CTA, 8 warps, 80 regs, 0 spills, Row512).
__launch_bounds__(256, 3)
__global__ void moe_grouped_down_int8_kernel(
    const int8_t* __restrict__ x_rot_down_i8,
    const float* __restrict__ x_rot_down_scale,   // [cm]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    const uint32_t* const* __restrict__ trs_d,
    const fp16* const* __restrict__ svhs_d,
    float* __restrict__ down_out,
    int I, int H, int n_block_offset, int H_slice
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    (void)x_rot_down_i8; (void)x_rot_down_scale; (void)sorted_m;
    (void)tile_expert; (void)tile_start; (void)tile_count; (void)num_tiles;
    (void)trs_d; (void)svhs_d; (void)down_out; (void)I; (void)H; (void)n_block_offset; (void)H_slice;
    __trap();
    return;
#else
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;
    const bool use_cs = (tile_id >= num_tiles[1]);

    constexpr int BM = 32, NB_CTA = 2, TOTAL_WARPS = 8, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 132, STEP = 24;

    const int n_block_local_base = blockIdx.x * NB_CTA;
    const int n_block_base = n_block_offset + n_block_local_base;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    __shared__ float s_scale[BM];
    __shared__ alignas(16) union {
        int8_t a[2][BM][A_STRIDE];
        float c[16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    const int cols = H >> 4;
    const int n_tile_base = n_block_base * 8 + wid * NT;
    const size_t k_stride = static_cast<size_t>(cols) * STEP;
    const int i_blocks = I >> 7;

    int32_t acc[2][NT][2][4] = {};
    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 16;

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag, auto cs_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr bool DO_CS = decltype(cs_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;

        auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
            if constexpr (DO_CS) return moe_grouped_ld_cs_u32(p);
            else return *p;
        };
        const int lr_base = threadIdx.x >> 3;
        const int lc = (threadIdx.x & 7) * 16;

        auto load_a_stage = [&] __attribute__((always_inline)) (int stage, int kb) {
            const int k_base = kb * 128;
            if (lr_base < ACTIVE_ROWS) {
                if (lr_base < row_count) {
                    *reinterpret_cast<uint4*>(&smem.a[stage][lr_base][lc]) = *reinterpret_cast<const uint4*>(
                        x_rot_down_i8 + static_cast<size_t>(row_start + lr_base) * I + k_base + lc);
                } else {
                    *reinterpret_cast<uint4*>(&smem.a[stage][lr_base][lc]) = make_uint4(0, 0, 0, 0);
                }
            }
        };

        if (threadIdx.x < ACTIVE_ROWS) {
            int r = threadIdx.x;
            s_scale[r] = (r < row_count) ? x_rot_down_scale[row_start + r] : 0.0f;
        }
        load_a_stage(0, 0);
        __syncthreads();

        const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * STEP + exl3::mul1_3bit_word(lane);
        uint32_t w_lo[NT], w_hi[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            w_lo[n] = load_w(tile_ptr + n * STEP);
            w_hi[n] = load_w(tile_ptr + k_stride + n * STEP);
        }

        #pragma unroll 1
        for (int kb = 0; kb < i_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < i_blocks;
            if (more) load_a_stage(cur ^ 1, kb + 1);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || more;
                if (has_next) tile_ptr += 2 * k_stride;
                uint32_t f[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    moe_grouped_ldmatrix_x4(f[m], &smem.a[cur][m * 16 + ldm_row0][ks * 32 + ldm_col0]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    moe_int8_decode_mul1_3bit(w_lo[n], lane, b0_lo, b1_lo);
                    moe_int8_decode_mul1_3bit(w_hi[n], lane, b0_hi, b1_hi);
                    if (has_next) {
                        w_lo[n] = load_w(tile_ptr + n * STEP);
                        w_hi[n] = load_w(tile_ptr + k_stride + n * STEP);
                    }
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        moe_int8_mma_m16n8k32(acc[m][n][0], f[m], b0_lo, b0_hi);
                        moe_int8_mma_m16n8k32(acc[m][n][1], f[m], b1_lo, b1_hi);
                    }
                }
            }
            __syncthreads();
        }
    };

    if (use_cs) {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::true_type{});
        else        run_k_loop(std::integral_constant<int, 1>{}, std::true_type{});
    } else {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::false_type{});
        else        run_k_loop(std::integral_constant<int, 1>{}, std::false_type{});
    }

    #pragma unroll
    for (int nb = 0; nb < NB_CTA; ++nb) {
        const int out_col = (n_block_base + nb) * 128 + lane * 4;
        const int local_out_col = (n_block_local_base + nb) * 128 + lane * 4;
        const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);
        const int nb_tile_lo = nb * 8, nb_tile_hi = nb_tile_lo + 8;

        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1 && !has_m1) break;
            if (nb > 0 || mh > 0) __syncthreads();
            float sc0 = s_scale[mh * 16 + group];
            float sc1 = s_scale[mh * 16 + group + 8];

            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int local_n_tile = wid * NT + n;
                if (local_n_tile >= nb_tile_lo && local_n_tile < nb_tile_hi) {
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[group][cb]) =
                        make_float2(float(acc[mh][n][0][0]) * sc0, float(acc[mh][n][0][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
                        make_float2(float(acc[mh][n][0][2]) * sc1, float(acc[mh][n][0][3]) * sc1);
                    *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
                        make_float2(float(acc[mh][n][1][0]) * sc0, float(acc[mh][n][1][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
                        make_float2(float(acc[mh][n][1][2]) * sc1, float(acc[mh][n][1][3]) * sc1);
                }
            }
            __syncthreads();

            const int valid = min(16, row_count - mh * 16);
            for (int r = wid; r < valid; r += TOTAL_WARPS) {
                float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
                float v[4] = {p.x, p.y, p.z, p.w};
                exl3::had128(v, lane);
                const int local_row = mh * 16 + r;
                const int route = sorted_m[row_start + local_row];
                float* dst = down_out + static_cast<size_t>(route) * H_slice + local_out_col;
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] *= __half2float(svd.v[i]);
                *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
    }
#endif
}

inline bool moe_grouped_int8_device_supported() {
    int dev = 0;
    int major = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice(moe_int8)");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev),
               "cudaDeviceGetAttribute(moe_int8)");
    if (major < 8) return false;
    cudaFuncAttributes attr{};
    check_cuda(cudaFuncGetAttributes(&attr, moe_grouped_gate_up_int8_kernel),
               "cudaFuncGetAttributes(moe_grouped_gate_up_int8_kernel)");
    return (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
}

inline bool launch_moe_grouped_int8(
    cudaStream_t stream,
    const fp16* x,
    const MoeGroupedScratch& sc,
    const ExpertPtrTable& gate_tab,
    const ExpertPtrTable& up_tab,
    const ExpertPtrTable& down_tab,
    void* scratch_x_rot,
    size_t scratch_x_rot_bytes,
    float* down_out,
    const float* topk_w,
    float* sublayer_out,
    int max_tiles, int ct, int t_offset, int K, int H, int I
) {
    if (ct < MOE_INT8_MIN_TOKENS) return false;
    if (H != 2048 || I != 512 || K != 8) return false;
    if (!gate_tab.all_resident || !up_tab.all_resident || !down_tab.all_resident) return false;
    if (!gate_tab.uniform || !up_tab.uniform || !down_tab.uniform) return false;
    if (gate_tab.uniform_rate2 != 6 || up_tab.uniform_rate2 != 6 || down_tab.uniform_rate2 != 6) return false;
    if (gate_tab.uniform_book != 2 || up_tab.uniform_book != 2 || down_tab.uniform_book != 2) return false;
    if (!gate_tab.suh_rms.ptr || !up_tab.suh_rms.ptr) return false;

    const int cm = ct * K;
    const size_t i8_bytes = (static_cast<size_t>(cm) * I + 15) & ~size_t(15);
    const size_t sc_bytes = (static_cast<size_t>(cm) * sizeof(float) + 15) & ~size_t(15);
    const size_t tok_rms_bytes = static_cast<size_t>(ct) * sizeof(float);
    if (i8_bytes + sc_bytes + tok_rms_bytes > scratch_x_rot_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch_x_rot);
    int8_t* x_rot_i8 = reinterpret_cast<int8_t*>(base);
    float* x_rot_sc = reinterpret_cast<float*>(base + i8_bytes);
    float* tok_rms = reinterpret_cast<float*>(base + i8_bytes + sc_bytes);

    moe_int8_tok_rms_kernel<<<ct, 256, 0, stream>>>(
        x + static_cast<size_t>(t_offset) * H, tok_rms, ct, H);
    check_cuda(cudaGetLastError(), "moe_int8_tok_rms_kernel");

    moe_grouped_gate_up_int8_kernel<<<dim3(1, max_tiles), 512, 0, stream>>>(
        x, tok_rms, gate_tab.suh_rms.as<float>(), up_tab.suh_rms.as<float>(),
        sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
        sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
        gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(), gate_tab.svh.as<const fp16*>(),
        up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(), up_tab.svh.as<const fp16*>(),
        down_tab.suh.as<const fp16*>(), x_rot_i8, x_rot_sc, H, I, K, t_offset, MOE_INT8_K_SIGMA);
    check_cuda(cudaGetLastError(), "moe_grouped_gate_up_int8_kernel");

    launch_moe_grouped_down_reduce_loop(
        stream, down_out, topk_w, sublayer_out, ct, t_offset, K, H,
        [&](int h0, int hs) {
            moe_grouped_down_int8_kernel<<<dim3(hs / 256, max_tiles), 256, 0, stream>>>(
                x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
                down_out, I, H, h0 / 128, hs);
            check_cuda(cudaGetLastError(), "moe_grouped_down_int8_kernel");
        });
    return true;
}

} // namespace qwen4
