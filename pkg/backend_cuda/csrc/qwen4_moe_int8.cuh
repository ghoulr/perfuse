#pragma once

#include "qwen4_mma.cuh"

// Opt-in SM 8.0+ / ROCm WMMA INT8 (s8 x s8 -> s32) grouped EXL3 2.0..4.0-bit mul1 MoE prefill.
// Reuses existing EXL3 mul1 weights in VRAM, GPU buckets, scratch partial buffer,
// Hadamard transforms, and H-sliced router-order FP32 weighted reduction.

namespace qwen4 {

constexpr float MOE_INT8_W_SCALE_MUL1 = 0.027069091796875f; // 4 * fp16(0x1eee)
constexpr float MOE_INT8_K_SIGMA = 4.0f;
constexpr float MOE_INT8_SCALE_EPS = 1e-30f;
constexpr int MOE_INT8_MIN_TOKENS = 128;

__global__ void moe_int8_tok_rms_kernel(
    const fp16* __restrict__ x, float* __restrict__ tok_rms, int H
) {
    const int t = blockIdx.x;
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
    const fp16* const* __restrict__ suhs, float* __restrict__ out_rms, int width
) {
    const int e = blockIdx.x;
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

#if defined(__HIP_PLATFORM_AMD__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

#if defined(__HIP_PLATFORM_AMD__)
using moe_int8_i8x16 = int8_t __attribute__((ext_vector_type(16)));
using moe_int8_i32x8 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ moe_int8_i8x16 moe_int8_load_i8x16_amd(const void* ptr) {
    const uint4 v = *reinterpret_cast<const uint4*>(ptr);
    moe_int8_i8x16 frag;
    __builtin_memcpy(&frag, &v, sizeof(frag));
    return frag;
}

struct alignas(8) MoeInt8Half4Amd { __half2 lo, hi; };

__device__ __forceinline__ MoeInt8Half4Amd moe_int8_load_half4_amd(const fp16* src, int kb, int lane) {
    return *reinterpret_cast<const MoeInt8Half4Amd*>(src + kb * 128 + lane * 4);
}

// Pack two 16x8x16 decoded weight halves (cols 0..7 and 8..15) into one
// native RDNA3 wave32 16x16x16 WMMA B fragment (lane l holds col l&15, k=0..15).
__device__ __forceinline__ moe_int8_i8x16 moe_int8_pack_b16_amd(
    uint32_t b0, uint32_t b1, int lane
) {
    const int r16 = lane & 15;
    const int base_grp = r16 & 7;
    const bool hi_col = (r16 >= 8);
    uint32_t bw[4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = base_grp * 4 + t;
        const uint32_t v0 = __shfl(b0, src, 32);
        const uint32_t v1 = __shfl(b1, src, 32);
        bw[t] = hi_col ? v1 : v0;
    }
    moe_int8_i8x16 frag;
    __builtin_memcpy(&frag, bw, sizeof(frag));
    return frag;
}

// Per-lane trellis word index for direct Rate2=6 wave32 WMMA B-fragment decode:
// lanes 0..7 load u1=3g, 8..15 load u2=3g+1, 16..23 load u0=(3g+23)%24, 24..31 load u3=3g+2.
__device__ __forceinline__ int moe_int8_rate6_word_amd(int lane) {
    const int g = lane & 7;
    const int q = lane >> 3;
    if (q == 0) return 3 * g;
    if (q == 1) return 3 * g + 1;
    if (q == 2) return (g == 0) ? 23 : (3 * g - 1);
    return 3 * g + 2;
}
#else
__device__ __forceinline__ void moe_int8_mma_m16n8k32(
    int32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// Bits 8..15, read as signed, give round((sum(product bytes) - 510.2683) / 4).
// The bias includes 128 for rounding before the shift.
__device__ __forceinline__ int32_t moe_int8_mul1(uint32_t index) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_sudot4(
        true, 0x40404040, false, static_cast<int32_t>(index * 0x83dcd12du), -32529, false);
#else
    int32_t d;
    asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(0x40404040), "r"(index * 0x83dcd12du), "r"(-32529));
    return d;
#endif
}

__device__ __forceinline__ uint32_t moe_int8_bfe16(uint32_t x, uint32_t pos) {
#if defined(__HIP_PLATFORM_AMD__)
    return (x >> pos) & 0xffffu;
#else
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(d) : "r"(x), "r"(pos));
    return d;
#endif
}

__device__ __forceinline__ uint32_t moe_int8_pack4_r(int32_t r0, int32_t r1, int32_t r2, int32_t r3) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(r1), static_cast<uint32_t>(r0), 0x00000501u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(r3), static_cast<uint32_t>(r2), 0x00000501u);
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
#else
    return __byte_perm(__byte_perm(r0, r1, 0x0051u), __byte_perm(r2, r3, 0x0051u), 0x5410u);
#endif
}

template<int Rate2>
__device__ __forceinline__ void moe_int8_decode_mul1(
    uint32_t word, int lane, uint32_t& b_n0, uint32_t& b_n1
) {
    constexpr int ps = (Rate2 + 1) / 2;
    uint32_t p[4];
    exl3::mul1_sub4_warp_windows<Rate2>(word, lane, p);
    b_n0 = moe_int8_pack4_r(
        moe_int8_mul1(moe_int8_bfe16(p[0], ps)), moe_int8_mul1(p[0] & 0xffffu),
        moe_int8_mul1(moe_int8_bfe16(p[1], ps)), moe_int8_mul1(p[1] & 0xffffu));
    b_n1 = moe_int8_pack4_r(
        moe_int8_mul1(moe_int8_bfe16(p[2], ps)), moe_int8_mul1(p[2] & 0xffffu),
        moe_int8_mul1(moe_int8_bfe16(p[3], ps)), moe_int8_mul1(p[3] & 0xffffu));
}

#if defined(__HIP_PLATFORM_AMD__)
// Direct wave32 16x16x16 WMMA B-fragment decoder for EXL3 Rate2=6 mul1 tiles.
// Uses 1 ds_swizzle (xor 8) + 3 v_permlanex16_b32 (0 ds_bpermute_b32), bit-identical
// to moe_int8_decode_mul1<6> + moe_int8_pack_b16_amd.
__device__ __forceinline__ moe_int8_i8x16 moe_int8_decode_b16_rate6_amd(uint32_t w, int lane) {
    const bool hi_col = ((lane >> 3) & 1) != 0;
    const bool lane_hi = ((lane >> 4) & 1) != 0;

    // Distribute per-group words (u0, u1, u2, u3) across the 4 lanes sharing g = lane & 7.
    const uint32_t w_x8 = __builtin_amdgcn_ds_swizzle(w, (0x08 << 10) | 0x1f);
    const uint32_t a = hi_col ? w_x8 : w;
    const uint32_t b = hi_col ? w : w_x8;
    const uint32_t send = lane_hi ? a : b;
    const uint32_t recv = __builtin_amdgcn_permlanex16(send, send, 0x76543210u, 0xfedcba98u, false, false);

    // Lanes 0..15 decode t={0,1} (u0=recv, u1=a, u2=b); lanes 16..31 decode t={2,3} (u2=recv, u3=b).
    const uint32_t h_a = lane_hi ? (hi_col ? recv : 0u) : recv;
    const uint32_t l_a = lane_hi ? (hi_col ? b : recv) : a;
    const uint32_t s_a = lane_hi ? (hi_col ? 24u : 4u) : (hi_col ? 8u : 20u);
    const uint32_t q0_0 = __builtin_amdgcn_alignbit(h_a, l_a, s_a + 6u);
    const uint32_t q0_1 = __builtin_amdgcn_alignbit(h_a, l_a, s_a);

    const uint32_t h_b1 = lane_hi ? recv : a;
    const uint32_t h_b0 = (!lane_hi && !hi_col) ? 0u : h_b1;
    const uint32_t l_b0 = (!lane_hi && !hi_col) ? a : b;
    const uint32_t s_b0 = lane_hi ? (hi_col ? 6u : 18u) : (hi_col ? 22u : 2u);
    const uint32_t s_b1 = lane_hi ? (hi_col ? 0u : 12u) : (hi_col ? 16u : 28u);
    const uint32_t q1_0 = __builtin_amdgcn_alignbit(h_b0, l_b0, s_b0);
    const uint32_t q1_1 = __builtin_amdgcn_alignbit(h_b1, b, s_b1);

    const uint32_t bw_a = moe_int8_pack4_r(
        moe_int8_mul1(moe_int8_bfe16(q0_0, 3)), moe_int8_mul1(q0_0 & 0xffffu),
        moe_int8_mul1(moe_int8_bfe16(q0_1, 3)), moe_int8_mul1(q0_1 & 0xffffu));
    const uint32_t bw_b = moe_int8_pack4_r(
        moe_int8_mul1(moe_int8_bfe16(q1_0, 3)), moe_int8_mul1(q1_0 & 0xffffu),
        moe_int8_mul1(moe_int8_bfe16(q1_1, 3)), moe_int8_mul1(q1_1 & 0xffffu));

    const uint32_t x_a = __builtin_amdgcn_permlanex16(bw_a, bw_a, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t x_b = __builtin_amdgcn_permlanex16(bw_b, bw_b, 0x76543210u, 0xfedcba98u, false, false);

    uint32_t bw[4];
    bw[0] = lane_hi ? x_a : bw_a;
    bw[1] = lane_hi ? x_b : bw_b;
    bw[2] = lane_hi ? bw_a : x_a;
    bw[3] = lane_hi ? bw_b : x_b;

    moe_int8_i8x16 frag;
    __builtin_memcpy(&frag, bw, sizeof(frag));
    return frag;
}
#endif

__device__ __forceinline__ void moe_int8_had128_h2_local(__half2& a, __half2& b) {
    __half2 s = __hadd2(a, b), d = __hsub2(a, b);
    uint32_t su = *reinterpret_cast<uint32_t*>(&s), du = *reinterpret_cast<uint32_t*>(&d);
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t xu = __builtin_amdgcn_perm(du, su, 0x05040100u);
    uint32_t yu = __builtin_amdgcn_perm(du, su, 0x07060302u);
#else
    uint32_t xu = __byte_perm(su, du, 0x5410u), yu = __byte_perm(su, du, 0x7632u);
#endif
    __half2 p = __hadd2(*reinterpret_cast<__half2*>(&xu), *reinterpret_cast<__half2*>(&yu));
    __half2 q = __hsub2(*reinterpret_cast<__half2*>(&xu), *reinterpret_cast<__half2*>(&yu));
    uint32_t pu = *reinterpret_cast<uint32_t*>(&p), qu = *reinterpret_cast<uint32_t*>(&q);
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t ao = __builtin_amdgcn_perm(qu, pu, 0x05040100u);
    uint32_t bo = __builtin_amdgcn_perm(qu, pu, 0x07060302u);
#else
    uint32_t ao = __byte_perm(pu, qu, 0x5410u), bo = __byte_perm(pu, qu, 0x7632u);
#endif
    a = *reinterpret_cast<__half2*>(&ao);
    b = *reinterpret_cast<__half2*>(&bo);
}

__device__ __forceinline__ void moe_int8_store_input(uint32_t pack, int lane, uint32_t* dst_u32) {
    const int t = lane & 3;
#if defined(__HIP_PLATFORM_AMD__)
    // Within each quad [0,1,2,3]: src_a = [0,0,1,1] (0x50), src_a+2 = [2,2,3,3] (0xfa).
    uint32_t va = __builtin_amdgcn_mov_dpp(pack, 0x50, 0xf, 0xf, true);
    uint32_t vb = __builtin_amdgcn_mov_dpp(pack, 0xfa, 0xf, 0xf, true);
    dst_u32[lane] = __builtin_amdgcn_perm(vb, va, (t & 1) ? 0x07060302u : 0x05040100u);
#else
    const int src_a = (lane & ~3) + (t >> 1);
    uint32_t va = __shfl_sync(0xffffffffu, pack, src_a);
    uint32_t vb = __shfl_sync(0xffffffffu, pack, src_a + 2);
    dst_u32[lane] = (t & 1) ? __byte_perm(va, vb, 0x7632u) : __byte_perm(va, vb, 0x5410u);
#endif
}

__device__ __forceinline__ void moe_int8_pack_h2_pi(__half2 a, __half2 b, int lane, uint32_t* dst_u32) {
#if defined(__HIP_PLATFORM_AMD__)
    const float2 fa = __half22float2(a), fb = __half22float2(b);
    const uint32_t q0 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fa.x, -127.0f), 127.0f)));
    const uint32_t q1 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fa.y, -127.0f), 127.0f)));
    const uint32_t q2 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fb.x, -127.0f), 127.0f)));
    const uint32_t q3 = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf(fb.y, -127.0f), 127.0f)));
    const uint32_t p01 = __builtin_amdgcn_perm(q1, q0, 0x00000400u);
    const uint32_t p23 = __builtin_amdgcn_perm(q3, q2, 0x00000400u);
    const uint32_t pack = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
#else
    const __half2 hi_lim = __halves2half2(__float2half(127.0f), __float2half(127.0f));
    const __half2 lo_lim = __halves2half2(__float2half(-127.0f), __float2half(-127.0f));
    a = __hmin2(__hmax2(a, lo_lim), hi_lim);
    b = __hmin2(__hmax2(b, lo_lim), hi_lim);
    uint32_t p01 = __byte_perm(__half2int_rn(__low2half(a)), __half2int_rn(__high2half(a)), 0x0040u);
    uint32_t p23 = __byte_perm(__half2int_rn(__low2half(b)), __half2int_rn(__high2half(b)), 0x0040u);
    uint32_t pack = __byte_perm(p01, p23, 0x5410u);
#endif
    moe_int8_store_input(pack, lane, dst_u32);
}

__device__ __forceinline__ void moe_int8_had128_pair_h2_quant_pi(
    __half2 g0, __half2 g1, __half2 u0, __half2 u1, int lane, uint32_t* dst_g, uint32_t* dst_u
) {
    moe_int8_had128_h2_local(g0, g1);
    moe_int8_had128_h2_local(u0, u1);
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
#if defined(__HIP_PLATFORM_AMD__)
        uint32_t og0 = moe_grouped_shfl_xor_u32_amd(*reinterpret_cast<uint32_t*>(&g0), bit);
        uint32_t og1 = moe_grouped_shfl_xor_u32_amd(*reinterpret_cast<uint32_t*>(&g1), bit);
        uint32_t ou0 = moe_grouped_shfl_xor_u32_amd(*reinterpret_cast<uint32_t*>(&u0), bit);
        uint32_t ou1 = moe_grouped_shfl_xor_u32_amd(*reinterpret_cast<uint32_t*>(&u1), bit);
#else
        uint32_t og0 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&g0), bit);
        uint32_t og1 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&g1), bit);
        uint32_t ou0 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&u0), bit);
        uint32_t ou1 = __shfl_xor_sync(0xffffffffu, *reinterpret_cast<uint32_t*>(&u1), bit);
#endif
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
#if defined(__HIP_PLATFORM_AMD__)
    const uint32_t p01 = __builtin_amdgcn_perm(static_cast<uint32_t>(q1), static_cast<uint32_t>(q0), 0x00000400u);
    const uint32_t p23 = __builtin_amdgcn_perm(static_cast<uint32_t>(q3), static_cast<uint32_t>(q2), 0x00000400u);
    const uint32_t pack = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
#else
    uint32_t pack = __byte_perm(__byte_perm(q0, q1, 0x0040u), __byte_perm(q2, q3, 0x0040u), 0x5410u);
#endif
    moe_int8_store_input(pack, lane, dst_u32);
}

#endif // !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

// Grouped Gate+Up INT8 kernel (BM=32, I=512 in 1 CTA, 16 warps, 4-sigma single-acc, Row512).
template<int Rate2>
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
    constexpr int A_STRIDE = 144, C_STRIDE = 132, STEP = 4 * Rate2;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = (wid >= HALF_WARPS) ? 1 : 0;
    const int w_local = is_up ? (wid - HALF_WARPS) : wid;
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int tid = lane & 3;
#endif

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

#if defined(__HIP_PLATFORM_AMD__)
    moe_int8_i32x8 acc_w[2][NT] = {};
    const int r16 = lane & 15;
#else
    int32_t sum[2][NT][2][4] = {};
    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 16;
#endif
    struct alignas(8) Half4 { __half2 lo, hi; };

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag, auto cs_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr bool DO_CS = decltype(cs_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
        constexpr int NROWS_W = ACTIVE_ROWS / TOTAL_WARPS;
        const int k_blocks = H >> 7;
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * STEP + exl3::mul1_sub4_word<Rate2>(lane);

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

#if defined(__HIP_PLATFORM_AMD__)
        uint32_t w_cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            w_cur[n] = load_w(tile_ptr + n * STEP);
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

            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const bool has_next = (ks < 7) || more;
                if (has_next) tile_ptr += k_stride;
                moe_int8_i8x16 a_frag[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    a_frag[m] = *reinterpret_cast<const moe_int8_i8x16*>(
                        &smem.a[cur][is_up][m * 16 + r16][ks * 16]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0, b1;
                    moe_int8_decode_mul1<Rate2>(w_cur[n], lane, b0, b1);
                    if (has_next) w_cur[n] = load_w(tile_ptr + n * STEP);
                    const moe_int8_i8x16 b_frag = moe_int8_pack_b16_amd(b0, b1, lane);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_frag[m], true, b_frag, acc_w[m][n], false);
                    }
                }
                if constexpr (NROWS_W == 1) {
                    if (more && ks == 0) xform_one(cur ^ 1, wid, my_tok[0], xp, sg, su);
                } else {
                    if (more && (ks == 0 || ks == 4)) {
                        int i = ks >> 2;
                        auto row = xp;
                        if (i == 0) xp = load_x(my_tok[1], kb + 1);
                        xform_one(cur ^ 1, wid + i * TOTAL_WARPS, my_tok[i], row, sg, su);
                    }
                }
            }
            __syncthreads();
        }
#else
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
                    moe_int8_decode_mul1<Rate2>(w_lo[n], lane, b0_lo, b1_lo);
                    moe_int8_decode_mul1<Rate2>(w_hi[n], lane, b0_hi, b1_hi);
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
#endif
    };

#if defined(__HIP_PLATFORM_AMD__)
    if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::false_type{});
    else        run_k_loop(std::integral_constant<int, 1>{}, std::false_type{});
#else
    auto disp = [&] __attribute__((always_inline)) (auto cs_tag) {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, cs_tag);
        else        run_k_loop(std::integral_constant<int, 1>{}, cs_tag);
    };
    if (tile_id >= num_tiles[1]) disp(std::true_type{});
    else disp(std::false_type{});
#endif

    const int ee = s_meta[0], rs = s_meta[1], rc = s_meta[2];
    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1 && !has_m1) break;
        if (mh > 0) __syncthreads();
#if !defined(__HIP_PLATFORM_AMD__)
        float sc0 = s_out_sc[is_up][mh * 16 + group];
        float sc1 = s_out_sc[is_up][mh * 16 + group + 8];
#endif
        float my_vd[NB_CTA][4];
        #pragma unroll
        for (int nb = 0; nb < NB_CTA; ++nb) {
            if (nb > 0) __syncthreads();
            const int nb_tile_lo = nb * 8, nb_tile_hi = nb_tile_lo + 8;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int local_n_tile = w_local * NT + n;
                if (local_n_tile >= nb_tile_lo && local_n_tile < nb_tile_hi) {
#if defined(__HIP_PLATFORM_AMD__)
                    const int col = (local_n_tile - nb_tile_lo) * 16 + r16;
                    const int row_par = lane >> 4;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = i * 2 + row_par;
                        smem.c[is_up][r][col] =
                            float(acc_w[mh][n][i]) * s_out_sc[is_up][mh * 16 + r];
                    }
#else
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb]) =
                        make_float2(float(sum[mh][n][0][0]) * sc0, float(sum[mh][n][0][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb]) =
                        make_float2(float(sum[mh][n][0][2]) * sc1, float(sum[mh][n][0][3]) * sc1);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb + 8]) =
                        make_float2(float(sum[mh][n][1][0]) * sc0, float(sum[mh][n][1][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb + 8]) =
                        make_float2(float(sum[mh][n][1][2]) * sc1, float(sum[mh][n][1][3]) * sc1);
#endif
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

// Grouped Down projection. Each warp loads one 32-column slice.
template<int Rate2>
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
#if !defined(__HIP_PLATFORM_AMD__)
    const bool use_cs = (tile_id >= num_tiles[1]);
#endif

    constexpr int BM = 32, NB_CTA = 2, TOTAL_WARPS = 8, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 132, STEP = 4 * Rate2;

    const int n_block_local_base = blockIdx.x * NB_CTA;
    const int n_block_base = n_block_offset + n_block_local_base;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int tid = lane & 3;
#endif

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

#if defined(__HIP_PLATFORM_AMD__)
    moe_int8_i32x8 acc_w[2][NT] = {};
    const int r16 = lane & 15;
#else
    int32_t acc[2][NT][2][4] = {};
    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 16;
#endif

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

        const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * STEP + exl3::mul1_sub4_word<Rate2>(lane);
#if defined(__HIP_PLATFORM_AMD__)
        uint32_t w_cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            w_cur[n] = load_w(tile_ptr + n * STEP);
        }

        #pragma unroll 1
        for (int kb = 0; kb < i_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < i_blocks;
            if (more) load_a_stage(cur ^ 1, kb + 1);

            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const bool has_next = (ks < 7) || more;
                if (has_next) tile_ptr += k_stride;
                moe_int8_i8x16 a_frag[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    a_frag[m] = *reinterpret_cast<const moe_int8_i8x16*>(
                        &smem.a[cur][m * 16 + r16][ks * 16]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b0, b1;
                    moe_int8_decode_mul1<Rate2>(w_cur[n], lane, b0, b1);
                    if (has_next) w_cur[n] = load_w(tile_ptr + n * STEP);
                    const moe_int8_i8x16 b_frag = moe_int8_pack_b16_amd(b0, b1, lane);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a_frag[m], true, b_frag, acc_w[m][n], false);
                    }
                }
            }
            __syncthreads();
        }
#else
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
                    moe_int8_decode_mul1<Rate2>(w_lo[n], lane, b0_lo, b1_lo);
                    moe_int8_decode_mul1<Rate2>(w_hi[n], lane, b0_hi, b1_hi);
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
#endif
    };

#if defined(__HIP_PLATFORM_AMD__)
    if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::false_type{});
    else        run_k_loop(std::integral_constant<int, 1>{}, std::false_type{});
#else
    if (use_cs) {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::true_type{});
        else        run_k_loop(std::integral_constant<int, 1>{}, std::true_type{});
    } else {
        if (has_m1) run_k_loop(std::integral_constant<int, 2>{}, std::false_type{});
        else        run_k_loop(std::integral_constant<int, 1>{}, std::false_type{});
    }
#endif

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
#if !defined(__HIP_PLATFORM_AMD__)
            float sc0 = s_scale[mh * 16 + group];
            float sc1 = s_scale[mh * 16 + group + 8];
#endif

            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int local_n_tile = wid * NT + n;
                if (local_n_tile >= nb_tile_lo && local_n_tile < nb_tile_hi) {
#if defined(__HIP_PLATFORM_AMD__)
                    const int col = (local_n_tile - nb_tile_lo) * 16 + r16;
                    const int row_par = lane >> 4;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int r = i * 2 + row_par;
                        smem.c[r][col] = float(acc_w[mh][n][i]) * s_scale[mh * 16 + r];
                    }
#else
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[group][cb]) =
                        make_float2(float(acc[mh][n][0][0]) * sc0, float(acc[mh][n][0][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
                        make_float2(float(acc[mh][n][0][2]) * sc1, float(acc[mh][n][0][3]) * sc1);
                    *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
                        make_float2(float(acc[mh][n][1][0]) * sc0, float(acc[mh][n][1][1]) * sc0);
                    *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
                        make_float2(float(acc[mh][n][1][2]) * sc1, float(acc[mh][n][1][3]) * sc1);
#endif
                }
            }
            __syncthreads();

            const int valid = min(16, row_count - mh * 16);
            moe_down_epilogue_had128<TOTAL_WARPS>(
                smem.c, sorted_m, down_out, svd, row_start + mh * 16, valid, H_slice, local_out_col, wid, lane);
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
#if defined(__HIP_PLATFORM_AMD__)
    return major >= 11;
#else
    if (major < 8) return false;
    cudaFuncAttributes attr{};
    check_cuda(cudaFuncGetAttributes(&attr, moe_grouped_gate_up_int8_kernel<6>),
               "cudaFuncGetAttributes(moe_grouped_gate_up_int8_kernel)");
    return (attr.ptxVersion >= 80) || (attr.ptxVersion == 0 && attr.binaryVersion >= 80);
#endif
}

inline bool moe_int8_compatible(const ExpertPtrTable& tab) {
    return tab.all_resident && tab.uniform && exl3::is_mul1_sub4(tab.uniform_rate2) && tab.uniform_book == 2;
}

#if defined(__HIP_PLATFORM_AMD__)
// Shared AMD row-transform helper for Gate+Up INT8 input Hadamard + quantization.
__device__ __forceinline__ void moe_int8_xform_row_amd(
    int tok, float scg, float scu, MoeInt8Half4Amd xp, MoeInt8Half4Amd sg, MoeInt8Half4Amd su,
    int lane, uint32_t* gout, uint32_t* uout
) {
    if (tok >= 0) {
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
}

// Shared AMD 1-pass 32-warp epilogue for BM=32, I=512 Gate+Up (NT=2, all 32 rows in parallel).
template<int CStride>
__device__ __forceinline__ void moe_int8_gate_up_epilogue_amd(
    const moe_int8_i32x8 (&acc_w)[2][2],
    float (&smem_c)[2][32][CStride],
    const float (&s_out_sc)[2][32],
    const fp16* sv_g, const fp16* sv_u, const fp16* su_d,
    int8_t* __restrict__ x_rot_down_i8,
    float* __restrict__ x_rot_down_scale,
    int rs, int rc, bool has_m1, int I,
    int wid, int is_up, int w_local, int lane
) {
    constexpr int NB_CTA = 4, NT = 2;
    const int r16 = lane & 15;
    const int my_nb = (w_local * NT) >> 3;
    const int row_par = lane >> 4;
    float my_vd[NB_CTA][4];

    #pragma unroll
    for (int nb = 0; nb < NB_CTA; ++nb) {
        if (nb > 0) __syncthreads();
        if (my_nb == nb) {
            const int nb_tile_lo = nb * 8;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                if (mh == 1 && !has_m1) break;
                float sc_r[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sc_r[i] = s_out_sc[is_up][mh * 16 + i * 2 + row_par];
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int col = (w_local * NT + n - nb_tile_lo) * 16 + r16;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        smem_c[is_up][mh * 16 + i * 2 + row_par][col] =
                            float(acc_w[mh][n][i]) * sc_r[i];
                    }
                }
            }
        }
        __syncthreads();
        if (wid < rc) {
            const int out_col = nb * 128 + lane * 4;
            const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(sv_g + out_col);
            const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(sv_u + out_col);
            const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(su_d + out_col);
            float4 pg = *reinterpret_cast<const float4*>(&smem_c[0][wid][lane * 4]);
            float4 pu = *reinterpret_cast<const float4*>(&smem_c[1][wid][lane * 4]);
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
    if (wid < rc) {
        float amax = 0.0f;
        #pragma unroll
        for (int nb = 0; nb < NB_CTA; ++nb) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) amax = fmaxf(amax, fabsf(my_vd[nb][i]));
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __uint_as_float(moe_grouped_shfl_xor_u32_amd(__float_as_uint(amax), off)));
        }
        const bool ok = isfinite(amax) && amax > MOE_INT8_SCALE_EPS;
        const float inv_s = ok ? (127.0f / amax) : 0.0f;
        const int pos = rs + wid;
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

// Shared parallel AMD epilogue for Down INT8 WMMA kernels (NB_CTA = 2 or 4, NT = 2).
// All NB_CTA 128-col groups write independent LDS slices and run had128 in parallel (4 warps/group).
template<int NB_CTA, int CStride>
__device__ __forceinline__ void moe_int8_down_epilogue_amd(
    const moe_int8_i32x8 (&acc_w)[2][2],
    float (&smem_c)[NB_CTA][16][CStride],
    const float (&s_scale)[32],
    const int32_t* __restrict__ sorted_m,
    const fp16* sv_d,
    float* __restrict__ down_out,
    int n_block_base, int n_block_local_base,
    int row_start, int row_count, bool has_m1, int H_slice,
    int wid, int lane
) {
    constexpr int NT = 2;
    const int r16 = lane & 15;
    const int my_nb = wid >> 2;
    const int epi_wid = wid & 3;
    const int row_par = lane >> 4;
    const int out_col = (n_block_base + my_nb) * 128 + lane * 4;
    const int local_out_col = (n_block_local_base + my_nb) * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(sv_d + out_col);

    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1 && !has_m1) break;
        if (mh > 0) __syncthreads();
        float sc_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sc_r[i] = s_scale[mh * 16 + i * 2 + row_par];
        }
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int col = (epi_wid * NT + n) * 16 + r16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem_c[my_nb][i * 2 + row_par][col] = float(acc_w[mh][n][i]) * sc_r[i];
            }
        }
        __syncthreads();
        const int valid = min(16, row_count - mh * 16);
        moe_down_epilogue_had128<4>(
            smem_c[my_nb], sorted_m, down_out, svd, row_start + mh * 16, valid, H_slice, local_out_col, epi_wid, lane);
    }
}

// Pre-pack EXL3 mul1 trellis weights into native wave32 16x16x16 WMMA B-fragment layout:
// [E][k16][n16][16 col][16 k] (256 bytes/tile, lane l&15 loads 16B at offset (l&15)*16).
// Output is bit-identical to on-the-fly moe_int8_decode_mul1 + moe_int8_pack_b16_amd.
template<int Rate2>
__launch_bounds__(256, 4)
__global__ void moe_int8_pack_wmma_kernel(
    const uint32_t* const* __restrict__ trs,
    int8_t* __restrict__ dst,
    int k_tiles,
    int n_tiles
) {
    constexpr int STEP = 4 * Rate2;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.y;
    const size_t tile_in_e = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + wid;
    const size_t tiles_per_e = static_cast<size_t>(k_tiles) * n_tiles;
    if (tile_in_e >= tiles_per_e) return;

    const uint32_t* tr = trs[e];
    const uint32_t w = tr[tile_in_e * STEP + exl3::mul1_sub4_word<Rate2>(lane)];
    uint32_t b0, b1;
    moe_int8_decode_mul1<Rate2>(w, lane, b0, b1);
    const moe_int8_i8x16 b_frag = moe_int8_pack_b16_amd(b0, b1, lane);
    if (lane < 16) {
        uint4 raw;
        __builtin_memcpy(&raw, &b_frag, sizeof(raw));
        *reinterpret_cast<uint4*>(
            dst + (static_cast<size_t>(e) * tiles_per_e + tile_in_e) * 256 + lane * 16) = raw;
    }
}

// High-occupancy AMD Gate+Up INT8 WMMA kernel (1024 threads = 32 warps, NT=2, BM=32).
// Pre-packed weights with double-buffered B prefetch, x/suh prefetch, 1-pass epilogue, 0 spill.
__attribute__((amdgpu_flat_work_group_size(1024, 1024)))
__attribute__((amdgpu_waves_per_eu(16, 16)))
__global__ void moe_grouped_gate_up_int8_prepacked_kernel(
    const fp16* __restrict__ x,
    const float* __restrict__ tok_rms,            // [ct]
    const float* __restrict__ suh_rms_g,          // [E]
    const float* __restrict__ suh_rms_u,          // [E]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    int tile_end_idx,                             // 0 = all tiles, 1 = hot multi-tile experts
    const int8_t* __restrict__ w_g,               // [E, H/16, I/16, 16, 16]
    const fp16* const* __restrict__ suhs_g,
    const fp16* const* __restrict__ svhs_g,
    const int8_t* __restrict__ w_u,               // [E, H/16, I/16, 16, 16]
    const fp16* const* __restrict__ suhs_u,
    const fp16* const* __restrict__ svhs_u,
    const fp16* const* __restrict__ suhs_d,
    int8_t* __restrict__ x_rot_down_i8,           // [cm, I]
    float* __restrict__ x_rot_down_scale,         // [cm]
    int H, int I, int K, int t_offset, float k_sigma
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[tile_end_idx]) return;

    constexpr int BM = 32, HALF_WARPS = 16, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 144;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = (wid >= HALF_WARPS) ? 1 : 0;
    const int w_local = is_up ? (wid - HALF_WARPS) : wid;
    const int r16 = lane & 15;

    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_meta[3];
    __shared__ float s_inv[2][BM];
    __shared__ float s_out_sc[2][BM];
    __shared__ alignas(16) union {
        int8_t a[2][2][BM][A_STRIDE];
        float c[2][32][C_STRIDE];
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
    const int k_tiles = H >> 4;
    const int cols = I >> 4;
    const int n_tile_base = w_local * NT;
    const size_t k_stride_b = static_cast<size_t>(cols) * 256;
    const int8_t* w_base = is_up ? w_u : w_g;
    const int8_t* wp = w_base + (static_cast<size_t>(e) * k_tiles * cols + n_tile_base) * 256;
    const int voff = r16 * 16;

    moe_int8_i32x8 acc_w[2][NT] = {};

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
        const int k_blocks = H >> 7;
        const int my_tok = (wid < ACTIVE_ROWS) ? s_tok[wid] : -1;
        auto load_x = [&](int tok, int kb) {
            return (tok >= 0) ? moe_int8_load_half4_amd(x + static_cast<size_t>(tok) * H, kb, lane) : MoeInt8Half4Amd{};
        };

        if (wid < ACTIVE_ROWS) {
            moe_int8_xform_row_amd(
                my_tok, s_inv[0][wid], s_inv[1][wid],
                load_x(my_tok, 0), moe_int8_load_half4_amd(suh_g, 0, lane), moe_int8_load_half4_amd(suh_u, 0, lane),
                lane, reinterpret_cast<uint32_t*>(&smem.a[0][0][wid][0]),
                reinterpret_cast<uint32_t*>(&smem.a[0][1][wid][0]));
        }
        __syncthreads();

        moe_int8_i8x16 b0[NT], b1[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) b0[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);

        #pragma unroll 1
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < k_blocks;
            #pragma unroll 1
            for (int ks2 = 0; ks2 < 8; ks2 += 2) {
                wp += k_stride_b;
                moe_int8_i8x16 af0[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    af0[m] = moe_int8_load_i8x16_amd(&smem.a[cur][is_up][m * 16 + r16][ks2 * 16]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) b1[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, af0[m], true, b0[n], acc_w[m][n], false);
                    }
                }

                const bool has_next = (ks2 < 6) || more;
                if (has_next) wp += k_stride_b;
                moe_int8_i8x16 af1[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    af1[m] = moe_int8_load_i8x16_amd(&smem.a[cur][is_up][m * 16 + r16][(ks2 + 1) * 16]);
                }
                if (has_next) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) b0[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, af1[m], true, b1[n], acc_w[m][n], false);
                    }
                }
            }
            if (more && wid < ACTIVE_ROWS) {
                moe_int8_xform_row_amd(
                    my_tok, s_inv[0][wid], s_inv[1][wid],
                    load_x(my_tok, kb + 1), moe_int8_load_half4_amd(suh_g, kb + 1, lane),
                    moe_int8_load_half4_amd(suh_u, kb + 1, lane), lane,
                    reinterpret_cast<uint32_t*>(&smem.a[cur ^ 1][0][wid][0]),
                    reinterpret_cast<uint32_t*>(&smem.a[cur ^ 1][1][wid][0]));
            }
            __syncthreads();
        }
    };

    if (has_m1) run_k_loop(std::integral_constant<int, 2>{});
    else        run_k_loop(std::integral_constant<int, 1>{});

    const int ee = s_meta[0], rs = s_meta[1], rc = s_meta[2];
    moe_int8_gate_up_epilogue_amd(
        acc_w, smem.c, s_out_sc, svhs_g[ee], svhs_u[ee], suhs_d[ee],
        x_rot_down_i8, x_rot_down_scale, rs, rc, has_m1, I, wid, is_up, w_local, lane);
}

// High-occupancy AMD on-the-fly Gate+Up INT8 WMMA kernel (1024 threads, NT=2, BM=32, 0 spill).
// Handles cold single-tile experts (tile_start_idx=1) in hybrid mode, or all tiles (tile_start_idx=0)
// when pre-packed weights are unavailable.
template<int Rate2>
__attribute__((amdgpu_flat_work_group_size(1024, 1024)))
__attribute__((amdgpu_waves_per_eu((Rate2 == 6) ? 16 : 12, 16)))
__global__ void moe_grouped_gate_up_int8_amd_otf_kernel(
    const fp16* __restrict__ x,
    const float* __restrict__ tok_rms,            // [ct]
    const float* __restrict__ suh_rms_g,          // [E]
    const float* __restrict__ suh_rms_u,          // [E]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    int tile_start_idx,                           // 0 = all tiles, 1 = cold tiles [num_tiles[1]..num_tiles[0])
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
    const int base_id = (tile_start_idx > 0) ? num_tiles[tile_start_idx] : 0;
    const int tile_id = base_id + static_cast<int>(blockIdx.y);
    if (tile_id >= num_tiles[0]) return;

    constexpr int BM = 32, HALF_WARPS = 16, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 144, STEP = 4 * Rate2;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = (wid >= HALF_WARPS) ? 1 : 0;
    const int w_local = is_up ? (wid - HALF_WARPS) : wid;
    const int r16 = lane & 15;

    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_meta[3];
    __shared__ float s_inv[2][BM];
    __shared__ float s_out_sc[2][BM];
    __shared__ alignas(16) union {
        int8_t a[2][2][BM][A_STRIDE];
        float c[2][32][C_STRIDE];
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

    moe_int8_i32x8 acc_w[2][NT] = {};

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
        const int k_blocks = H >> 7;
        const int w_off = (Rate2 == 6) ? moe_int8_rate6_word_amd(lane) : exl3::mul1_sub4_word<Rate2>(lane);
        const uint32_t* tp = tr + static_cast<size_t>(n_tile_base) * STEP + w_off;
        const int my_tok = (wid < ACTIVE_ROWS) ? s_tok[wid] : -1;
        auto load_x = [&](int tok, int kb) {
            return (tok >= 0) ? moe_int8_load_half4_amd(x + static_cast<size_t>(tok) * H, kb, lane) : MoeInt8Half4Amd{};
        };

        if (wid < ACTIVE_ROWS) {
            moe_int8_xform_row_amd(
                my_tok, s_inv[0][wid], s_inv[1][wid],
                load_x(my_tok, 0), moe_int8_load_half4_amd(suh_g, 0, lane), moe_int8_load_half4_amd(suh_u, 0, lane),
                lane, reinterpret_cast<uint32_t*>(&smem.a[0][0][wid][0]),
                reinterpret_cast<uint32_t*>(&smem.a[0][1][wid][0]));
        }
        __syncthreads();

        uint32_t w_cur[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) w_cur[n] = tp[n * STEP];

        #pragma unroll 1
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < k_blocks;
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const bool has_next = (ks < 7) || more;
                if (has_next) tp += k_stride;
                uint32_t w_nxt[NT];
                if (has_next) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) w_nxt[n] = tp[n * STEP];
                }
                moe_int8_i8x16 af[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    af[m] = moe_int8_load_i8x16_amd(&smem.a[cur][is_up][m * 16 + r16][ks * 16]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    moe_int8_i8x16 bf;
                    if constexpr (Rate2 == 6) {
                        bf = moe_int8_decode_b16_rate6_amd(w_cur[n], lane);
                    } else {
                        uint32_t b0, b1;
                        moe_int8_decode_mul1<Rate2>(w_cur[n], lane, b0, b1);
                        bf = moe_int8_pack_b16_amd(b0, b1, lane);
                    }
                    if (has_next) w_cur[n] = w_nxt[n];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, af[m], true, bf, acc_w[m][n], false);
                    }
                }
            }
            if (more && wid < ACTIVE_ROWS) {
                moe_int8_xform_row_amd(
                    my_tok, s_inv[0][wid], s_inv[1][wid],
                    load_x(my_tok, kb + 1), moe_int8_load_half4_amd(suh_g, kb + 1, lane),
                    moe_int8_load_half4_amd(suh_u, kb + 1, lane), lane,
                    reinterpret_cast<uint32_t*>(&smem.a[cur ^ 1][0][wid][0]),
                    reinterpret_cast<uint32_t*>(&smem.a[cur ^ 1][1][wid][0]));
            }
            __syncthreads();
        }
    };

    if (has_m1) run_k_loop(std::integral_constant<int, 2>{});
    else        run_k_loop(std::integral_constant<int, 1>{});

    const int ee = s_meta[0], rs = s_meta[1], rc = s_meta[2];
    moe_int8_gate_up_epilogue_amd(
        acc_w, smem.c, s_out_sc, svhs_g[ee], svhs_u[ee], suhs_d[ee],
        x_rot_down_i8, x_rot_down_scale, rs, rc, has_m1, I, wid, is_up, w_local, lane);
}

// Pre-packed AMD Down INT8 WMMA kernel (NB_CTA=4 -> 512 threads / 512 cols, NB_CTA=2 -> 256 threads / 256 cols).
template<int NB_CTA>
__launch_bounds__(NB_CTA * 128, (NB_CTA == 4) ? 2 : 4)
__global__ void moe_grouped_down_int8_prepacked_kernel(
    const int8_t* __restrict__ x_rot_down_i8,
    const float* __restrict__ x_rot_down_scale,   // [cm]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    int tile_end_idx,                             // 0 = all tiles, 1 = hot multi-tile experts
    const int8_t* __restrict__ w_d,               // [E, I/16, H/16, 16, 16]
    const fp16* const* __restrict__ svhs_d,
    float* __restrict__ down_out,
    int I, int H, int n_block_offset, int H_slice
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[tile_end_idx]) return;

    constexpr int BM = 32, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 144;

    const int n_block_local_base = blockIdx.x * NB_CTA;
    const int n_block_base = n_block_offset + n_block_local_base;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    __shared__ float s_scale[BM];
    __shared__ alignas(16) union {
        int8_t a[2][BM][A_STRIDE];
        float c[NB_CTA][16][C_STRIDE];
    } smem;

    const int k_tiles = I >> 4;
    const int cols = H >> 4;
    const int n_tile_base = n_block_base * 8 + wid * NT;
    const size_t k_stride_b = static_cast<size_t>(cols) * 256;
    const int i_blocks = I >> 7;
    const int8_t* wp = w_d + (static_cast<size_t>(e) * k_tiles * cols + n_tile_base) * 256;
    const int voff = r16 * 16;

    moe_int8_i32x8 acc_w[2][NT] = {};

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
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

        moe_int8_i8x16 b0[NT], b1[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) b0[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);

        #pragma unroll 1
        for (int kb = 0; kb < i_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < i_blocks;
            if (more) load_a_stage(cur ^ 1, kb + 1);

            #pragma unroll 1
            for (int ks2 = 0; ks2 < 8; ks2 += 2) {
                wp += k_stride_b;
                moe_int8_i8x16 af0[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    af0[m] = moe_int8_load_i8x16_amd(&smem.a[cur][m * 16 + r16][ks2 * 16]);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) b1[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, af0[m], true, b0[n], acc_w[m][n], false);
                    }
                }

                const bool has_next = (ks2 < 6) || more;
                if (has_next) wp += k_stride_b;
                moe_int8_i8x16 af1[MT];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    af1[m] = moe_int8_load_i8x16_amd(&smem.a[cur][m * 16 + r16][(ks2 + 1) * 16]);
                }
                if (has_next) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) b0[n] = moe_int8_load_i8x16_amd(wp + n * 256 + voff);
                }
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, af1[m], true, b1[n], acc_w[m][n], false);
                    }
                }
            }
            __syncthreads();
        }
    };

    if (has_m1) run_k_loop(std::integral_constant<int, 2>{});
    else        run_k_loop(std::integral_constant<int, 1>{});

    moe_int8_down_epilogue_amd<NB_CTA>(
        acc_w, smem.c, s_scale, sorted_m, svhs_d[e], down_out,
        n_block_base, n_block_local_base, row_start, row_count, has_m1, H_slice, wid, lane);
}

// AMD on-the-fly Down INT8 WMMA kernel with tile_start_idx support (cold tiles or full fallback).
template<int Rate2>
__launch_bounds__(256, 4)
__global__ void moe_grouped_down_int8_amd_otf_kernel(
    const int8_t* __restrict__ x_rot_down_i8,
    const float* __restrict__ x_rot_down_scale,   // [cm]
    const int32_t* __restrict__ sorted_m,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_start,
    const int32_t* __restrict__ tile_count,
    const int32_t* __restrict__ num_tiles,
    int tile_start_idx,                           // 0 = all tiles, 1 = cold tiles [num_tiles[1]..num_tiles[0])
    const uint32_t* const* __restrict__ trs_d,
    const fp16* const* __restrict__ svhs_d,
    float* __restrict__ down_out,
    int I, int H, int n_block_offset, int H_slice
) {
    const int base_id = (tile_start_idx > 0) ? num_tiles[tile_start_idx] : 0;
    const int tile_id = base_id + static_cast<int>(blockIdx.y);
    if (tile_id >= num_tiles[0]) return;

    constexpr int BM = 32, NB_CTA = 2, NT = 2;
    constexpr int A_STRIDE = 144, C_STRIDE = 144, STEP = 4 * Rate2;

    const int n_block_local_base = blockIdx.x * NB_CTA;
    const int n_block_base = n_block_offset + n_block_local_base;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r16 = lane & 15;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    __shared__ float s_scale[BM];
    __shared__ alignas(16) union {
        int8_t a[2][BM][A_STRIDE];
        float c[NB_CTA][16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    const int cols = H >> 4;
    const int n_tile_base = n_block_base * 8 + wid * NT;
    const size_t k_stride = static_cast<size_t>(cols) * STEP;
    const int i_blocks = I >> 7;

    moe_int8_i32x8 acc_w[2][NT] = {};

    auto run_k_loop = [&] __attribute__((always_inline)) (auto mt_tag) {
        constexpr int MT = decltype(mt_tag)::value;
        constexpr int ACTIVE_ROWS = MT * 16;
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

        const int w_off = (Rate2 == 6) ? moe_int8_rate6_word_amd(lane) : exl3::mul1_sub4_word<Rate2>(lane);
        const uint32_t* tp = tr_d + static_cast<size_t>(n_tile_base) * STEP + w_off;
        if constexpr (Rate2 == 6) {
            uint32_t w0[NT], w1[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) w0[n] = tp[n * STEP];

            #pragma unroll 1
            for (int kb = 0; kb < i_blocks; ++kb) {
                const int cur = kb & 1;
                const bool more = (kb + 1) < i_blocks;
                if (more) load_a_stage(cur ^ 1, kb + 1);

                #pragma unroll
                for (int ks2 = 0; ks2 < 8; ks2 += 2) {
                    tp += k_stride;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) w1[n] = tp[n * STEP];
                    moe_int8_i8x16 af0[MT];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        af0[m] = moe_int8_load_i8x16_amd(&smem.a[cur][m * 16 + r16][ks2 * 16]);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const moe_int8_i8x16 bf = moe_int8_decode_b16_rate6_amd(w0[n], lane);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                true, af0[m], true, bf, acc_w[m][n], false);
                        }
                    }

                    const bool has_next = (ks2 < 6) || more;
                    if (has_next) {
                        tp += k_stride;
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) w0[n] = tp[n * STEP];
                    }
                    moe_int8_i8x16 af1[MT];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        af1[m] = moe_int8_load_i8x16_amd(&smem.a[cur][m * 16 + r16][(ks2 + 1) * 16]);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const moe_int8_i8x16 bf = moe_int8_decode_b16_rate6_amd(w1[n], lane);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                true, af1[m], true, bf, acc_w[m][n], false);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            uint32_t w_cur[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) w_cur[n] = tp[n * STEP];

            #pragma unroll 1
            for (int kb = 0; kb < i_blocks; ++kb) {
                const int cur = kb & 1;
                const bool more = (kb + 1) < i_blocks;
                if (more) load_a_stage(cur ^ 1, kb + 1);

                #pragma unroll 1
                for (int ks = 0; ks < 8; ++ks) {
                    const bool has_next = (ks < 7) || more;
                    if (has_next) tp += k_stride;
                    moe_int8_i8x16 af[MT];
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        af[m] = moe_int8_load_i8x16_amd(&smem.a[cur][m * 16 + r16][ks * 16]);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        uint32_t b0, b1;
                        moe_int8_decode_mul1<Rate2>(w_cur[n], lane, b0, b1);
                        if (has_next) w_cur[n] = tp[n * STEP];
                        const moe_int8_i8x16 bf = moe_int8_pack_b16_amd(b0, b1, lane);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            acc_w[m][n] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                                true, af[m], true, bf, acc_w[m][n], false);
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    if (has_m1) run_k_loop(std::integral_constant<int, 2>{});
    else        run_k_loop(std::integral_constant<int, 1>{});

    moe_int8_down_epilogue_amd<NB_CTA>(
        acc_w, smem.c, s_scale, sorted_m, svhs_d[e], down_out,
        n_block_base, n_block_local_base, row_start, row_count, has_m1, H_slice, wid, lane);
}

inline size_t moe_int8_prepack_bytes(const ExpertPtrTable& tab, int E, int inputs, int outputs) {
    if (!moe_int8_compatible(tab) || E <= 0 || inputs <= 0 || outputs <= 0 ||
        (inputs & 15) != 0 || (outputs & 15) != 0) {
        return 0;
    }
    return static_cast<size_t>(E) * static_cast<size_t>(inputs) * static_cast<size_t>(outputs);
}

inline void prepack_moe_int8_table(cudaStream_t stream, ExpertPtrTable& tab, int E, int inputs, int outputs) {
    const size_t bytes = moe_int8_prepack_bytes(tab, E, inputs, outputs);
    if (bytes == 0) return;
    tab.int8_wmma.ensure(bytes);
    const int k_tiles = inputs >> 4;
    const int n_tiles = outputs >> 4;
    const size_t tiles_per_e = static_cast<size_t>(k_tiles) * n_tiles;
    const unsigned blocks_x = static_cast<unsigned>((tiles_per_e + 7) / 8);
    exl3::dispatch_mul1_sub4(tab.uniform_rate2, [&](auto rate_tag) {
        moe_int8_pack_wmma_kernel<decltype(rate_tag)::value><<<dim3(blocks_x, static_cast<unsigned>(E)), 256, 0, stream>>>(
            tab.trellis.as<const uint32_t*>(), tab.int8_wmma.as<int8_t>(), k_tiles, n_tiles);
        check_cuda(cudaGetLastError(), "moe_int8_pack_wmma_kernel");
    });
}
#endif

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
    if (!moe_int8_compatible(gate_tab) || !moe_int8_compatible(up_tab) || !moe_int8_compatible(down_tab)) return false;
    if (gate_tab.uniform_rate2 != up_tab.uniform_rate2) return false;
    if (!gate_tab.suh_rms.ptr || !up_tab.suh_rms.ptr) return false;

    const int cm = ct * K;
    // K=8 and I=512 keep the two following float arrays aligned.
    const size_t i8_bytes = static_cast<size_t>(cm) * I;
    const size_t sc_bytes = static_cast<size_t>(cm) * sizeof(float);
    const size_t tok_rms_bytes = static_cast<size_t>(ct) * sizeof(float);
    if (i8_bytes + sc_bytes + tok_rms_bytes > scratch_x_rot_bytes) return false;

    auto* base = static_cast<uint8_t*>(scratch_x_rot);
    int8_t* x_rot_i8 = reinterpret_cast<int8_t*>(base);
    float* x_rot_sc = reinterpret_cast<float*>(base + i8_bytes);
    float* tok_rms = reinterpret_cast<float*>(base + i8_bytes + sc_bytes);

    moe_int8_tok_rms_kernel<<<ct, 256, 0, stream>>>(
        x + static_cast<size_t>(t_offset) * H, tok_rms, H);
    check_cuda(cudaGetLastError(), "moe_int8_tok_rms_kernel");

#if defined(__HIP_PLATFORM_AMD__)
    const bool use_prepacked =
        (gate_tab.int8_wmma.ptr != nullptr) &&
        (up_tab.int8_wmma.ptr != nullptr) &&
        (down_tab.int8_wmma.ptr != nullptr);
    if (use_prepacked) {
        // Hot/cold hybrid dispatch: multi-tile experts (cnt > 32, tile_id < num_tiles[1]) reuse
        // MALL-resident prepacked INT8 weights with zero decode overhead; single-tile cold experts
        // (cnt <= 32, tile_id >= num_tiles[1]) stay on 3-bit EXL3 to save 2.67x DRAM bandwidth.
        moe_grouped_gate_up_int8_prepacked_kernel<<<dim3(1, max_tiles), 1024, 0, stream>>>(
            x, tok_rms, gate_tab.suh_rms.as<float>(), up_tab.suh_rms.as<float>(),
            sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
            sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 1,
            gate_tab.int8_wmma.as<int8_t>(), gate_tab.suh.as<const fp16*>(), gate_tab.svh.as<const fp16*>(),
            up_tab.int8_wmma.as<int8_t>(), up_tab.suh.as<const fp16*>(), up_tab.svh.as<const fp16*>(),
            down_tab.suh.as<const fp16*>(), x_rot_i8, x_rot_sc, H, I, K, t_offset, MOE_INT8_K_SIGMA);
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_int8_prepacked_kernel");

        exl3::dispatch_mul1_sub4(gate_tab.uniform_rate2, [&](auto rate_tag) {
            moe_grouped_gate_up_int8_amd_otf_kernel<decltype(rate_tag)::value><<<dim3(1, max_tiles), 1024, 0, stream>>>(
                x, tok_rms, gate_tab.suh_rms.as<float>(), up_tab.suh_rms.as<float>(),
                sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
                sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 1,
                gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(), gate_tab.svh.as<const fp16*>(),
                up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(), up_tab.svh.as<const fp16*>(),
                down_tab.suh.as<const fp16*>(), x_rot_i8, x_rot_sc, H, I, K, t_offset, MOE_INT8_K_SIGMA);
            check_cuda(cudaGetLastError(), "moe_grouped_gate_up_int8_amd_otf_kernel");
        });

        launch_moe_grouped_down_reduce_loop(
            stream, down_out, topk_w, sublayer_out, ct, t_offset, K, H,
            [&](int h0, int hs) {
                if ((hs & 511) == 0) {
                    moe_grouped_down_int8_prepacked_kernel<4><<<dim3(hs / 512, max_tiles), 512, 0, stream>>>(
                        x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                        sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                        sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 1,
                        down_tab.int8_wmma.as<int8_t>(), down_tab.svh.as<const fp16*>(),
                        down_out, I, H, h0 / 128, hs);
                } else {
                    moe_grouped_down_int8_prepacked_kernel<2><<<dim3(hs / 256, max_tiles), 256, 0, stream>>>(
                        x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                        sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                        sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 1,
                        down_tab.int8_wmma.as<int8_t>(), down_tab.svh.as<const fp16*>(),
                        down_out, I, H, h0 / 128, hs);
                }
                check_cuda(cudaGetLastError(), "moe_grouped_down_int8_prepacked_kernel");

                exl3::dispatch_mul1_sub4(down_tab.uniform_rate2, [&](auto rate_tag) {
                    moe_grouped_down_int8_amd_otf_kernel<decltype(rate_tag)::value><<<dim3(hs / 256, max_tiles), 256, 0, stream>>>(
                        x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                        sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                        sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 1,
                        down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
                        down_out, I, H, h0 / 128, hs);
                    check_cuda(cudaGetLastError(), "moe_grouped_down_int8_amd_otf_kernel");
                });
            });
        return true;
    }

    exl3::dispatch_mul1_sub4(gate_tab.uniform_rate2, [&](auto rate_tag) {
        moe_grouped_gate_up_int8_amd_otf_kernel<decltype(rate_tag)::value><<<dim3(1, max_tiles), 1024, 0, stream>>>(
            x, tok_rms, gate_tab.suh_rms.as<float>(), up_tab.suh_rms.as<float>(),
            sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
            sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 0,
            gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(), gate_tab.svh.as<const fp16*>(),
            up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(), up_tab.svh.as<const fp16*>(),
            down_tab.suh.as<const fp16*>(), x_rot_i8, x_rot_sc, H, I, K, t_offset, MOE_INT8_K_SIGMA);
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_int8_amd_otf_kernel");
    });

    launch_moe_grouped_down_reduce_loop(
        stream, down_out, topk_w, sublayer_out, ct, t_offset, K, H,
        [&](int h0, int hs) {
            exl3::dispatch_mul1_sub4(down_tab.uniform_rate2, [&](auto rate_tag) {
                moe_grouped_down_int8_amd_otf_kernel<decltype(rate_tag)::value><<<dim3(hs / 256, max_tiles), 256, 0, stream>>>(
                    x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                    sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                    sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), 0,
                    down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
                    down_out, I, H, h0 / 128, hs);
                check_cuda(cudaGetLastError(), "moe_grouped_down_int8_amd_otf_kernel");
            });
        });
    return true;
#else
    exl3::dispatch_mul1_sub4(gate_tab.uniform_rate2, [&](auto rate_tag) {
        moe_grouped_gate_up_int8_kernel<decltype(rate_tag)::value><<<dim3(1, max_tiles), 512, 0, stream>>>(
            x, tok_rms, gate_tab.suh_rms.as<float>(), up_tab.suh_rms.as<float>(),
            sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
            sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
            gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(), gate_tab.svh.as<const fp16*>(),
            up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(), up_tab.svh.as<const fp16*>(),
            down_tab.suh.as<const fp16*>(), x_rot_i8, x_rot_sc, H, I, K, t_offset, MOE_INT8_K_SIGMA);
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_int8_kernel");
    });

    launch_moe_grouped_down_reduce_loop(
        stream, down_out, topk_w, sublayer_out, ct, t_offset, K, H,
        [&](int h0, int hs) {
            exl3::dispatch_mul1_sub4(down_tab.uniform_rate2, [&](auto rate_tag) {
                moe_grouped_down_int8_kernel<decltype(rate_tag)::value><<<dim3(hs / 256, max_tiles), 256, 0, stream>>>(
                    x_rot_i8, x_rot_sc, sc.sorted_m.as<int32_t>(),
                    sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                    sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                    down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
                    down_out, I, H, h0 / 128, hs);
                check_cuda(cudaGetLastError(), "moe_grouped_down_int8_kernel");
            });
        });
    return true;
#endif
}

} // namespace qwen4
