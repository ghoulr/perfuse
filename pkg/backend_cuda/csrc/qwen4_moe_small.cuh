#pragma once

// Fused small-batch EXL3 routed-expert kernels for Qwen4 MoE (T=1 and T=2..5).
// Eliminates separate input/intermediate Hadamard passes and partial-reduction
// kernels via inline Hadamard transforms, paired gate/up execution, packed HFMA2
// mul1 decoding, and on-device multi-row expert grouping for T=2..5.

namespace qwen4 {

constexpr int MOE_SMALL_MAX_T = 5;
constexpr int MOE_SMALL_MAX_K = 16;
constexpr int MOE_SMALL_MAX_M = MOE_SMALL_MAX_T * MOE_SMALL_MAX_K;
constexpr int MOE_SMALL_MAX_I = 512;

struct MoeSmallScratch {
    DeviceBuf group_expert;  // [MOE_SMALL_MAX_M] int32
    DeviceBuf group_count;   // [MOE_SMALL_MAX_M] int32
    DeviceBuf group_items;   // [MOE_SMALL_MAX_M * MOE_SMALL_MAX_T] int32
    DeviceBuf num_groups;    // [1] int32
    DeviceBuf gu_counters;   // [MOE_SMALL_MAX_M * (MOE_I / 128)] int32 (always zeroed between launches)
    DeviceBuf down_counters; // [H / 128] int32 (always zeroed between launches)

    bool ensure(size_t K, size_t H, size_t MOE_I, cudaStream_t stream) {
        if (K == 0 || H < 128 || MOE_I < 128) return false;
        const size_t max_m = static_cast<size_t>(MOE_SMALL_MAX_T) * std::min<size_t>(K, MOE_SMALL_MAX_K);
        const size_t gu_cnt_bytes = max_m * (MOE_I / 128) * sizeof(int32_t);
        const size_t down_cnt_bytes = (H / 128) * sizeof(int32_t);

        bool moved = false;
        moved |= group_expert.ensure(max_m * sizeof(int32_t));
        moved |= group_count.ensure(max_m * sizeof(int32_t));
        moved |= group_items.ensure(max_m * MOE_SMALL_MAX_T * sizeof(int32_t));
        moved |= num_groups.ensure(sizeof(int32_t));

        bool gu_moved = gu_counters.ensure(gu_cnt_bytes);
        if (gu_moved) {
            check_cuda(cudaMemsetAsync(gu_counters.ptr, 0, gu_counters.bytes, stream),
                       "zero moe small gu_counters");
            moved = true;
        }
        bool down_moved = down_counters.ensure(down_cnt_bytes);
        if (down_moved) {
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

// ============================================================================
// T = 1 Fused Two-Kernel Routed Expert Path
// ============================================================================

// Kernel 1 (T=1): Inline input Hadamard + paired Gate/Up split-K + last-CTA
// ordered partial reduction + Hadamard + svh + SiLU*mul + Down input Hadamard.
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
    constexpr int step = 32; // rate2 == 8 -> 32 uint32 words per 16x16 tile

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

    alignas(16) __shared__ fp16 s_x[2][2][128]; // [slot][g/u][128]
    float sum[NT][2][4] = {};

    if (k_last - k_first == 2) {
        if (warp_id < 4) {
            const int slot = warp_id & 1;
            const int p_up = warp_id >> 1;
            const int k128 = k_first + slot;
            moe_small_xform128(x + k128 * 128, (p_up ? suhu : suhg) + k128 * 128, s_x[slot][p_up], lane);
        }
        __syncthreads();

        const int k0 = k_first * 8;
        uint32_t words[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            words[n] = __ldcs(trellis + (static_cast<size_t>(k0) * cols + first_col + n) * step + lane);
        }
        #pragma unroll 1
        for (int s = 0; s < 16; ++s) {
            uint32_t nxt[NT];
            if (s + 1 < 16) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    nxt[n] = __ldcs(trellis + (static_cast<size_t>(k0 + s + 1) * cols + first_col + n) * step + lane);
                }
            }
            const auto* p = reinterpret_cast<const uint32_t*>(s_x[s >> 3][is_up] + (s & 7) * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r8_mul1(words[n], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (s + 1 < 16) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) words[n] = nxt[n];
            }
        }
    } else {
        #pragma unroll 1
        for (int k128 = k_first; k128 < k_last; ++k128) {
            const int slot = (k128 - k_first) & 1;
            if (warp_id == 0) moe_small_xform128(x + k128 * 128, suhg + k128 * 128, s_x[slot][0], lane);
            else if (warp_id == 1) moe_small_xform128(x + k128 * 128, suhu + k128 * 128, s_x[slot][1], lane);
            __syncthreads();

            const int k0 = k128 * 8;
            uint32_t words[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                words[n] = __ldcs(trellis + (static_cast<size_t>(k0) * cols + first_col + n) * step + lane);
            }
            #pragma unroll 1
            for (int j = 0; j < 8; ++j) {
                uint32_t nxt[NT];
                if (j + 1 < 8) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        nxt[n] = __ldcs(trellis + (static_cast<size_t>(k0 + j + 1) * cols + first_col + n) * step + lane);
                    }
                }
                const auto* p = reinterpret_cast<const uint32_t*>(s_x[slot][is_up] + j * 16 + col);
                uint32_t a[4] = {p[0], p[0], p[4], p[4]};
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_small_decode_r8_mul1(words[n], lane, b);
                    mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
                }
                if (j + 1 < 8) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) words[n] = nxt[n];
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

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = (moe_small_atomic_inc_acq_rel(&counters[grp_idx]) + 1 == sp);
    }
    __syncthreads();

    if (s_is_last && warp_id == 0) {
        if (lane == 0) counters[grp_idx] = 0;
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

// Kernel 2 (T=1): Fused Down projection (no global partial buffer) + output
// Hadamard + svh + last-CTA exact deterministic k=0..K-1 weighted reduction.
// Uses WK=2 to match the baseline 2-split K reduction order bit-for-bit at T=1.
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
    constexpr int NT = 1;
    constexpr int step = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id % WN;
    const int wk = warp_id / WN;
    const int col = (lane & 3) * 2;
    const int g128 = blockIdx.x;
    const int k_slot = blockIdx.y;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;
    const int e = topk_idx[k_slot];
    const uint32_t* trellis = tr_d[e];

    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int k_last = (k_tiles * (wk + 1)) / WK;

    alignas(16) __shared__ fp16 s_x[MOE_SMALL_MAX_I];
    const fp16* xr = x_rot_d + static_cast<size_t>(k_slot) * inputs;
    for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
        *reinterpret_cast<exl3::Pack<fp16>*>(s_x + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(xr + i);
    }
    __syncthreads();

    float sum[NT][2][4] = {};
    if (k_first < k_last) {
        uint32_t words[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            words[n] = __ldcs(trellis + (static_cast<size_t>(k_first) * cols + first_col + n) * step + lane);
        }
        #pragma unroll 1
        for (int k = k_first; k < k_last; ++k) {
            uint32_t nxt[NT];
            if (k + 1 < k_last) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    nxt[n] = __ldcs(trellis + (static_cast<size_t>(k + 1) * cols + first_col + n) * step + lane);
                }
            }
            const auto* p = reinterpret_cast<const uint32_t*>(s_x + k * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r8_mul1(words[n], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (k + 1 < k_last) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) words[n] = nxt[n];
            }
        }
    }

    alignas(16) __shared__ float s_out[WK][128];
    if (lane < 4) {
        float* dp = s_out[wk] + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dp + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dp + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
    __syncthreads();

    const int out_col = g128 * 128 + lane * 4;
    if (warp_id == 0) {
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
    }
    __syncthreads();

    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = (moe_small_atomic_inc_acq_rel(&counters[g128]) + 1 == K);
    }
    __syncthreads();

    if (s_is_last && warp_id == 0) {
        if (lane == 0) counters[g128] = 0;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int ks = 0; ks < K; ++ks) {
            float w = topk_w[ks];
            float4 v = moe_small_ldcg_f4(down_out + static_cast<size_t>(ks) * outputs + out_col);
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
        *reinterpret_cast<float4*>(out + out_col) = acc;
    }
}

// ============================================================================
// T = 2..5 Grouped Multi-Row Fused Routed Expert Path
// ============================================================================

// Single-CTA on-device grouping of M = T * K <= MOE_SMALL_MAX_M routed items
// by expert ID. Splits any expert occurring more than MOE_SMALL_MAX_T times
// into chunks of at most MOE_SMALL_MAX_T so group_items never overflows.
__global__ void moe_small_group_kernel(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ group_expert,
    int32_t* __restrict__ group_count,
    int32_t* __restrict__ group_items,
    int32_t* __restrict__ num_groups,
    int M
) {
    __shared__ int32_t s_exp[MOE_SMALL_MAX_M];
    __shared__ int32_t s_occ[MOE_SMALL_MAX_M];
    __shared__ int32_t s_head[MOE_SMALL_MAX_M];
    const int tid = threadIdx.x;

    if (tid < M) {
        s_exp[tid] = topk_idx[tid];
    }
    __syncthreads();

    int occ = 0;
    int is_head = 0;
    if (tid < M) {
        const int e = s_exp[tid];
        for (int j = 0; j < tid; ++j) {
            if (s_exp[j] == e) ++occ;
        }
        is_head = ((occ % MOE_SMALL_MAX_T) == 0) ? 1 : 0;
        s_occ[tid] = occ;
        s_head[tid] = is_head;
    }
    __syncthreads();

    if (tid < M && is_head) {
        int g = 0;
        for (int j = 0; j < tid; ++j) g += s_head[j];
        const int e = s_exp[tid];
        int cnt = 0;
        for (int j = tid; j < M && cnt < MOE_SMALL_MAX_T; ++j) {
            if (s_exp[j] == e && s_occ[j] >= occ && s_occ[j] < occ + MOE_SMALL_MAX_T) {
                group_items[g * MOE_SMALL_MAX_T + cnt] = j;
                ++cnt;
            }
        }
        group_expert[g] = e;
        group_count[g] = cnt;
    }
    if (tid == 0) {
        int total = 0;
        for (int j = 0; j < M; ++j) total += s_head[j];
        *num_groups = total;
    }
}

// Kernel 2 (T=2..5): Grouped multi-row paired Gate+Up split-K with inline
// Hadamard and last-CTA fused SiLU*mul + Down input Hadamard epilogue.
// grid = (MOE_I / 128, M, sp_gu), block = 256 (4 Gate warps + 4 Up warps, NT=2).
__global__ __launch_bounds__(256, 3)
void moe_small_batch_gate_up_kernel(
    const fp16* __restrict__ x,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ group_items,
    const int32_t* __restrict__ num_groups,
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
    int K, int inputs, int outputs
) {
    const int g = blockIdx.y;
    if (g >= *num_groups) return;

    constexpr int WN = 4;
    constexpr int TOTAL_W = 2 * WN;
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
    const int sp = gridDim.z;

    const int e = group_expert[g];
    const int cnt = group_count[g];
    const int32_t* items = group_items + g * MOE_SMALL_MAX_T;

    const uint32_t* trellis = is_up ? tr_u[e] : tr_g[e];
    const fp16* suhg = suh_g[e];
    const fp16* suhu = suh_u[e];

    const int num_k128 = inputs >> 7;
    const int k_first = (num_k128 * static_cast<int>(blockIdx.z)) / sp;
    const int k_last = (num_k128 * static_cast<int>(blockIdx.z + 1)) / sp;

    alignas(16) __shared__ fp16 s_x[2][MOE_SMALL_MAX_T][128]; // [g/u][r][128]
    const int r_idx = min(lane >> 2, cnt - 1);

    float sum[NT][2][4] = {};
    #pragma unroll 1
    for (int k128 = k_first; k128 < k_last; ++k128) {
        if (k128 > k_first) __syncthreads();
        for (int idx = warp_id; idx < 2 * cnt; idx += TOTAL_W) {
            const int p_up = idx >= cnt;
            const int r = p_up ? (idx - cnt) : idx;
            const int t = items[r] / K;
            moe_small_xform128(x + static_cast<size_t>(t) * inputs + k128 * 128,
                               (p_up ? suhu : suhg) + k128 * 128,
                               s_x[p_up][r], lane);
        }
        __syncthreads();

        const fp16* sx = s_x[is_up][r_idx];
        const int k0 = k128 * 8;
        uint32_t words[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            words[n] = __ldcs(trellis + (static_cast<size_t>(k0) * cols + first_col + n) * step + lane);
        }
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            uint32_t nxt[NT];
            if (j + 1 < 8) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    nxt[n] = __ldcs(trellis + (static_cast<size_t>(k0 + j + 1) * cols + first_col + n) * step + lane);
                }
            }
            const auto* p = reinterpret_cast<const uint32_t*>(sx + j * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r8_mul1(words[n], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (j + 1 < 8) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) words[n] = nxt[n];
            }
        }
    }

    const int r_out = lane >> 2;
    if (r_out < cnt) {
        const int m = items[r_out];
        float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
        float* dst = m_base + (static_cast<size_t>(blockIdx.z) * 2 + is_up) * 128 + wn * NT * 16 + col;
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            *reinterpret_cast<float2*>(dst + n * 16) = make_float2(sum[n][0][0], sum[n][0][1]);
            *reinterpret_cast<float2*>(dst + n * 16 + 8) = make_float2(sum[n][1][0], sum[n][1][1]);
        }
    }
    __syncthreads();

    const int grp_idx = g * n128 + g128;
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        s_is_last = (moe_small_atomic_inc_acq_rel(&counters[grp_idx]) + 1 == sp);
    }
    __syncthreads();

    if (s_is_last) {
        if (threadIdx.x == 0) counters[grp_idx] = 0;
        if (warp_id < cnt) {
            const int m = items[warp_id];
            const float* m_base = partial + (static_cast<size_t>(m) * n128 + g128) * sp * 256;
            float vg[4] = {}, vu[4] = {};
            for (int s = 0; s < sp; ++s) {
                float4 pg = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256 + lane * 4);
                float4 pu = moe_small_ldcg_f4(m_base + static_cast<size_t>(s) * 256 + 128 + lane * 4);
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
    }
}

// Kernel 3 (T=2..5): Grouped multi-row fused Down projection (no global partial).
// grid = (H / 128, M), block = 256 (WN=4, WK=2, NT=2).
__global__ __launch_bounds__(256, 4)
void moe_small_batch_down_kernel(
    const fp16* __restrict__ x_rot_d,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ group_items,
    const int32_t* __restrict__ num_groups,
    const uint32_t* const* __restrict__ tr_d,
    const fp16* const* __restrict__ svh_d,
    float* __restrict__ down_out,
    int inputs, int outputs
) {
    const int g = blockIdx.y;
    if (g >= *num_groups) return;

    constexpr int WN = 4;
    constexpr int WK = 2;
    constexpr int NT = 2;
    constexpr int step = 32;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp_id % WN;
    const int wk = warp_id / WN;
    const int col = (lane & 3) * 2;
    const int g128 = blockIdx.x;
    const int first_col = g128 * 8 + wn * NT;
    const int cols = outputs >> 4;

    const int e = group_expert[g];
    const int cnt = group_count[g];
    const int32_t* items = group_items + g * MOE_SMALL_MAX_T;
    const uint32_t* trellis = tr_d[e];

    const int k_tiles = inputs >> 4;
    const int k_first = (k_tiles * wk) / WK;
    const int k_last = (k_tiles * (wk + 1)) / WK;

    alignas(16) __shared__ union {
        fp16 x[MOE_SMALL_MAX_T][MOE_SMALL_MAX_I];
        float out[WK][MOE_SMALL_MAX_T][128];
    } smem;

    for (int r = 0; r < cnt; ++r) {
        const fp16* src = x_rot_d + static_cast<size_t>(items[r]) * inputs;
        for (int i = threadIdx.x * 4; i < inputs; i += blockDim.x * 4) {
            *reinterpret_cast<exl3::Pack<fp16>*>(smem.x[r] + i) = *reinterpret_cast<const exl3::Pack<fp16>*>(src + i);
        }
    }
    __syncthreads();

    const int r_idx = min(lane >> 2, cnt - 1);
    const fp16* sx = smem.x[r_idx];

    float sum[NT][2][4] = {};
    if (k_first < k_last) {
        uint32_t words[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            words[n] = __ldcs(trellis + (static_cast<size_t>(k_first) * cols + first_col + n) * step + lane);
        }
        #pragma unroll 1
        for (int k = k_first; k < k_last; ++k) {
            uint32_t nxt[NT];
            if (k + 1 < k_last) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    nxt[n] = __ldcs(trellis + (static_cast<size_t>(k + 1) * cols + first_col + n) * step + lane);
                }
            }
            const auto* p = reinterpret_cast<const uint32_t*>(sx + k * 16 + col);
            uint32_t a[4] = {p[0], p[0], p[4], p[4]};
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                uint32_t b[4];
                moe_small_decode_r8_mul1(words[n], lane, b);
                mma_m16n8k16<fp16>(sum[n][0], a, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[n][1], a, b[2], b[3]);
            }
            if (k + 1 < k_last) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) words[n] = nxt[n];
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
    if (warp_id < cnt) {
        const auto sc = *reinterpret_cast<const exl3::Pack<fp16>*>(svh_d[e] + out_col);
        float v[4] = {};
        #pragma unroll
        for (int w = 0; w < WK; ++w) {
            float4 p = *reinterpret_cast<const float4*>(smem.out[w][warp_id] + lane * 4);
            v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
        }
        exl3::had128(v, lane);
        *reinterpret_cast<float4*>(down_out + static_cast<size_t>(items[warp_id]) * outputs + out_col) = make_float4(
            v[0] * __half2float(sc.v[0]),
            v[1] * __half2float(sc.v[1]),
            v[2] * __half2float(sc.v[2]),
            v[3] * __half2float(sc.v[3])
        );
    }
}

// Kernel 4 (T=2..5): Vectorized exact deterministic k=0..K-1 weighted reduction.
__global__ void moe_small_weighted_reduce_kernel(
    const float* __restrict__ down_out,
    const float* __restrict__ topk_w,
    float* __restrict__ out,
    int K, int H
) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const int t = blockIdx.y;
    if (col >= H) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float* wt = topk_w + static_cast<size_t>(t) * K;
    for (int k = 0; k < K; ++k) {
        float w = wt[k];
        float4 v = *reinterpret_cast<const float4*>(down_out + (static_cast<size_t>(t) * K + k) * H + col);
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
    }
    *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * H + col) = acc;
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

    if (scratch.gu_counters.bytes < static_cast<size_t>(M) * n128_i * sizeof(int32_t) ||
        scratch.down_counters.bytes < static_cast<size_t>(n128_h) * sizeof(int32_t)) {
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

    const int grp_threads = ((M + 31) / 32) * 32;
    moe_small_group_kernel<<<1, grp_threads, 0, stream>>>(
        topk_idx,
        scratch.group_expert.as<int32_t>(),
        scratch.group_count.as<int32_t>(),
        scratch.group_items.as<int32_t>(),
        scratch.num_groups.as<int32_t>(),
        M);
    check_cuda(cudaGetLastError(), "moe_small_group_kernel");

    moe_small_batch_gate_up_kernel<<<dim3(n128_i, M, sp_gu), 256, 0, stream>>>(
        x,
        scratch.group_expert.as<int32_t>(),
        scratch.group_count.as<int32_t>(),
        scratch.group_items.as<int32_t>(),
        scratch.num_groups.as<int32_t>(),
        gate_ptrs.trellis.as<const uint32_t*>(), gate_ptrs.suh.as<const fp16*>(), gate_ptrs.svh.as<const fp16*>(),
        up_ptrs.trellis.as<const uint32_t*>(), up_ptrs.suh.as<const fp16*>(), up_ptrs.svh.as<const fp16*>(),
        down_ptrs.suh.as<const fp16*>(),
        partial_buf, x_rot_d, scratch.gu_counters.as<int32_t>(),
        K, H, MOE_I);
    check_cuda(cudaGetLastError(), "moe_small_batch_gate_up_kernel");

    moe_small_batch_down_kernel<<<dim3(n128_h, M), 256, 0, stream>>>(
        x_rot_d,
        scratch.group_expert.as<int32_t>(),
        scratch.group_count.as<int32_t>(),
        scratch.group_items.as<int32_t>(),
        scratch.num_groups.as<int32_t>(),
        down_ptrs.trellis.as<const uint32_t*>(), down_ptrs.svh.as<const fp16*>(),
        down_out,
        MOE_I, H);
    check_cuda(cudaGetLastError(), "moe_small_batch_down_kernel");

    moe_small_weighted_reduce_kernel<<<dim3((H / 4 + 31) / 32, T), 32, 0, stream>>>(
        down_out, topk_w, out, K, H);
    check_cuda(cudaGetLastError(), "moe_small_weighted_reduce_kernel");
    return true;
}

} // namespace qwen4
