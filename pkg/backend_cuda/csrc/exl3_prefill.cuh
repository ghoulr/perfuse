#pragma once

// Prefill (rows > 32) bit-exact FP32 Tensor Core GEMM for EXL3 4/5/6-bit mul1 projections
// (rate2 in {8, 10, 12}, codebook == 2).
//
// Included inside namespace exl3 from exl3.cuh.
// Uses a coalesced row-major input Hadamard transform followed by a 4-warp BM=64, BN=128,
// BK=64 2-stage cp.async GEMM that asynchronously stages both XOR-swizzled activations and
// compressed trellis tiles into shared memory, decodes with the branchless 3-word mul1
// window, and fuses the Hadamard + svh epilogue. For eligible small split counts
// (WK in {2, 4, 8}), an 8-warp in-CTA split-K kernel keeps all splits in shared memory
// and fuses the ordered reduction + Hadamard + svh epilogue without global partial I/O;
// larger split counts fall back to the 4-warp coalesced split-K reduction. Matches
// baseline chunking and split-K reduction boundaries so outputs are bit-identical to the
// generic FP32 path.

namespace prefill {

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    qwen4::ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#else
    (void)r0; (void)r1; (void)r2; (void)r3; (void)smem_ptr;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__HIP_PLATFORM_AMD__)
    qwen4::cp_async_cg_16_zfill(smem_ptr, gmem_ptr, pred ? 16 : 0);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(addr), "l"(gmem_ptr), "r"(src_size));
#else
    (void)smem_ptr; (void)gmem_ptr; (void)pred;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    qwen4::cp_async_cg_16(smem_ptr, gmem_ptr);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16;\n"
        :: "r"(addr), "l"(gmem_ptr));
#else
    (void)smem_ptr; (void)gmem_ptr;
    __trap();
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint4 mask_uint4_amd(uint4 v, bool pred) {
    const uint32_t m = pred ? ~0u : 0u;
    return make_uint4(v.x & m, v.y & m, v.z & m, v.w & m);
}

__device__ __forceinline__ uint32_t decode_pair_mul1_amd(uint32_t pair, int shift) {
    const uint32_t idx_a = (pair >> shift) & 0xffffu;
    const uint32_t idx_b = pair & 0xffffu;
    // udot4(product, 0x01010101, 0x6400) is always in [0x6400, 0x67fc] (upper 16 bits are 0).
    const uint32_t bits_a = mul1_byte_sum(idx_a * 0x83dcd12du);
    const uint32_t bits_b = mul1_byte_sum(idx_b * 0x83dcd12du);
    const uint32_t packed = bits_a | (bits_b << 16);
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                              __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
                              __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Direct wave32 WMMA B-fragment decoder for EXL3 4/5/6-bit mul1 tiles in LDS.
// Each lane decodes only the 4 half2 pairs belonging to its WMMA column (col = lane & 15):
// lanes 0..15 decode k-halves t={0,1} and lanes 16..31 decode t={2,3}, then exchange
// via 4 v_permlanex16_b32 ops (0 ds_bpermute_b32, bit-identical to decode + pack_mul1_b16).
template<int Rate>
__device__ __forceinline__ qwen4::amd_wmma::F16x16 decode_mul1_b16_amd(
    const uint32_t* smem_tile, int lane
) {
    static_assert(Rate == 8 || Rate == 10 || Rate == 12);
    const int c = lane & 7;
    const int hi_col = (lane >> 3) & 1;
    const int lane_hi = (lane >> 4) & 1;

    uint32_t win0, win1, win2, win3;
    if constexpr (Rate == 8) {
        const int b_idx = (c << 2) + (lane_hi << 1);
        const uint32_t u0 = smem_tile[(b_idx - 1) & 31];
        const uint32_t u1 = smem_tile[b_idx];
        const uint32_t u2 = smem_tile[b_idx + 1];
        const uint32_t s_lo = hi_col ? 0u : 16u;
        const uint32_t s_hi = hi_col ? 8u : 24u;
        win0 = __builtin_amdgcn_alignbit(u0, u1, s_hi);
        win2 = __builtin_amdgcn_alignbit(u0, u1, s_lo);
        win1 = __builtin_amdgcn_alignbit(u1, u2, s_hi);
        win3 = __builtin_amdgcn_alignbit(u1, u2, s_lo);
    } else if constexpr (Rate == 10) {
        const int i1 = c * 5 + (lane_hi ? 3 : hi_col);
        const uint32_t u0 = smem_tile[i1 ? i1 - 1 : 39];
        const uint32_t u1 = smem_tile[i1];
        const uint32_t u2 = smem_tile[i1 + 1];
        const uint32_t rshift = lane_hi ? (hi_col ? 0u : 20u) : (hi_col ? 16u : 4u);
        const uint32_t w0 = __builtin_amdgcn_alignbit(u1, u2, rshift);
        const uint32_t w1 = __builtin_amdgcn_alignbit(u0, u1, rshift);
        const uint32_t w2 = u0 >> rshift;
        win0 = __builtin_amdgcn_alignbit(w2, w1, 18);
        win2 = w1 >> 8;
        win1 = w0 >> 10;
        win3 = w0;
    } else {
        const int base1 = c * 6 + lane_hi * 3;
        const uint32_t u0 = smem_tile[base1 ? base1 - 1 : 47];
        const uint32_t u1 = smem_tile[base1];
        const uint32_t u2 = smem_tile[base1 + 1];
        const uint32_t u3 = smem_tile[base1 + 2];
        const uint32_t rshift = hi_col ? 0u : 24u;
        const uint32_t w0 = __builtin_amdgcn_alignbit(u2, u3, rshift);
        const uint32_t w1 = __builtin_amdgcn_alignbit(u1, u2, rshift);
        const uint32_t w2 = __builtin_amdgcn_alignbit(u0, u1, rshift);
        win0 = __builtin_amdgcn_alignbit(w2, w1, 28);
        win2 = __builtin_amdgcn_alignbit(w2, w1, 16);
        win1 = __builtin_amdgcn_alignbit(w1, w0, 12);
        win3 = w0;
    }

    constexpr int ps = Rate >> 1;
    const uint32_t p0 = decode_pair_mul1_amd(win0, ps);
    const uint32_t p1 = decode_pair_mul1_amd(win1, ps);
    const uint32_t p2 = decode_pair_mul1_amd(win2, ps);
    const uint32_t p3 = decode_pair_mul1_amd(win3, ps);

    const uint32_t q0 = __builtin_amdgcn_permlanex16(p0, p0, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q1 = __builtin_amdgcn_permlanex16(p1, p1, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q2 = __builtin_amdgcn_permlanex16(p2, p2, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q3 = __builtin_amdgcn_permlanex16(p3, p3, 0x76543210u, 0xfedcba98u, false, false);

    uint32_t w[8];
    w[0] = lane_hi ? q0 : p0;
    w[1] = lane_hi ? q1 : p1;
    w[2] = lane_hi ? p0 : q0;
    w[3] = lane_hi ? p1 : q1;
    w[4] = lane_hi ? q2 : p2;
    w[5] = lane_hi ? q3 : p3;
    w[6] = lane_hi ? p2 : q2;
    w[7] = lane_hi ? p3 : q3;

    qwen4::amd_wmma::F16x16 frag;
    __builtin_memcpy(&frag, w, sizeof(frag));
    return frag;
}
#endif

// Bank-conflict-free XOR swizzle for 64-fp16 (128B) rows in units of 8-fp16 (16B) chunks.
__device__ __forceinline__ int swizzle_a64(int row, int col8) {
    return (col8 ^ (row & 7)) * 8;
}

#if !defined(__HIP_PLATFORM_AMD__)
template<int BarId, int Count>
__device__ __forceinline__ void bar_sync_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("barrier.sync %0, %1;\n" :: "n"(BarId), "n"(Count) : "memory");
#else
    __trap();
#endif
}
#endif

// Shared Hadamard + svh scale + optional residual store (bit-identical to exl3::finish).
template<class Output>
__device__ __forceinline__ void finish_row_had128(float (&v)[4], Pack<fp16> scale,
                                                  Output* row_dst, int stride,
                                                  int lane, bool residual) {
    had128(v, lane);
    // Match finish() by rounding the scale product before adding the residual.
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], __half2float(scale.v[i]));
    if ((stride & 3) == 0) {
        auto* out = reinterpret_cast<Pack<Output>*>(row_dst);
        Pack<Output> result;
        if (residual) result = *out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            result.v[i] = Output(residual ? float(result.v[i]) + v[i] : v[i]);
        }
        *out = result;
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            row_dst[i] = Output(residual ? float(row_dst[i]) + v[i] : v[i]);
        }
    }
}

// Coalesced row-major input Hadamard transform (4 warps/CTA = 4 rows/CTA).
__global__ void transform_rowmajor_kernel(const fp16* __restrict__ x,
                                          const fp16* __restrict__ suh,
                                          fp16* __restrict__ y,
                                          int width, int rows) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_base = blockIdx.x * 128;
    const int row = blockIdx.y * 4 + wid;
    if (row >= rows) return;
    const size_t row_off = size_t(row) * width + col_base;
    transform_to_smem(x + row_off, suh + col_base, y + row_off, lane);
}

// 4-warp coalesced split-K reduction + Hadamard + svh epilogue (bit-identical to exl3::finish).
template<class Output>
__global__ void finish_prefill_kernel(const float* __restrict__ partial,
                                      const fp16* __restrict__ scale,
                                      Output* __restrict__ dst,
                                      int rows, int outputs, int stride,
                                      int splits, bool residual) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + wid;
    if (row >= rows) return;
    const int col = blockIdx.x * 128 + lane * 4;
    float v[4] = {};
    const size_t split_stride = size_t(rows) * outputs;
    const float* base = partial + size_t(row) * outputs + col;
    int k = 0;
    for (; k + 4 <= splits; k += 4) {
        const float4 p0 = *reinterpret_cast<const float4*>(base + size_t(k + 0) * split_stride);
        const float4 p1 = *reinterpret_cast<const float4*>(base + size_t(k + 1) * split_stride);
        const float4 p2 = *reinterpret_cast<const float4*>(base + size_t(k + 2) * split_stride);
        const float4 p3 = *reinterpret_cast<const float4*>(base + size_t(k + 3) * split_stride);
        v[0] += p0.x; v[1] += p0.y; v[2] += p0.z; v[3] += p0.w;
        v[0] += p1.x; v[1] += p1.y; v[2] += p1.z; v[3] += p1.w;
        v[0] += p2.x; v[1] += p2.y; v[2] += p2.z; v[3] += p2.w;
        v[0] += p3.x; v[1] += p3.y; v[2] += p3.z; v[3] += p3.w;
    }
    for (; k < splits; ++k) {
        const float4 p = *reinterpret_cast<const float4*>(base + size_t(k) * split_stride);
        v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
    }
    const auto w = *reinterpret_cast<const Pack<fp16>*>(scale + col);
    finish_row_had128(v, w, dst + size_t(row) * stride + col, stride, lane, residual);
}

// 4-warp BM=64, BN=128, BK=64 2-stage cp.async FP32-accum EXL3 4/5/6-bit mul1 GEMM.
// Asynchronously stages both XOR-swizzled activations (16 KB) and compressed trellis
// tiles (8..12 KB) into shared memory (24.6..28.7 KB total, 3 CTAs/SM on SM 8.9).
template<int Rate, bool SplitK, class Output>
#if defined(__HIP_PLATFORM_AMD__)
__global__ __launch_bounds__(256, 2)
#else
__global__ __launch_bounds__(128, 3)
#endif
void prefill_mul1_kernel(
    const fp16* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    Output* __restrict__ dst,
    float* __restrict__ partial,
    int rows, int inputs, int outputs, int stride, bool residual
) {
    static_assert(Rate == 8 || Rate == 10 || Rate == 12);
    constexpr int STEP = 4 * Rate;
    constexpr int ROW_U4 = 8 * Rate;
    constexpr int TOTAL_TR_U4 = 4 * ROW_U4;
#if defined(__HIP_PLATFORM_AMD__)
    // 8-warp BN=128, BK=64 (NT=1): halves EXL3 B-tile decode work per FLOP on large
    // non-SplitK prefill (BM=128, MT=8) while keeping BM=64, MT=4 on SplitK (narrow rows).
    constexpr int BM = SplitK ? 64 : 128;
    constexpr int MT = SplitK ? 4 : 8;
    constexpr int NT = 1;
    constexpr int C_ROWS = SplitK ? 1 : 32;
    constexpr int PIPE_STAGES = 1;
#else
    constexpr int BM = 64;
    constexpr int MT = 4;
    constexpr int NT = 2;
    constexpr int C_ROWS = 32;
    constexpr int PIPE_STAGES = 2;
#endif
    constexpr int C_STRIDE = 136; // 128 + 8 float: 16B aligned, bank-conflict-free for float2/float4

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // L2-friendly CTA swizzling (group 8 M-tiles per N-block).
    int block_n128 = blockIdx.x;
    int block_my = blockIdx.y;
    {
        constexpr int GROUP_M = 8;
        const int num_m = gridDim.y;
        const int num_n = gridDim.x;
        const int linear = blockIdx.y * num_n + blockIdx.x;
        const int group_size = GROUP_M * num_n;
        const int group_id = linear / group_size;
        const int first_m = group_id * GROUP_M;
        const int gm = min(GROUP_M, num_m - first_m);
        const int in_group = linear - group_id * group_size;
        block_my = first_m + (in_group % gm);
        block_n128 = in_group / gm;
    }

    const int block_m = block_my * BM;

    const int cols = outputs >> 4;
    const int n_block_tile0 = block_n128 * 8;
    const int total_k16 = inputs >> 4;
    const int k16_first = SplitK ? (total_k16 * int(blockIdx.z)) / int(gridDim.z) : 0;
    const int k16_last  = SplitK ? (total_k16 * int(blockIdx.z + 1)) / int(gridDim.z) : total_k16;
    const int k16_count = k16_last - k16_first;

    const int n_quads = k16_count >> 2;
    const int rem_k16 = k16_count & 3;

    alignas(16) __shared__ union {
        struct {
            fp16 a[PIPE_STAGES][BM][64];            // 16,384 B (XOR-swizzled)
            uint32_t tr[PIPE_STAGES][4][8 * STEP];  // 8..12 KB (4..6 KB on HIP single-stage)
        } pipe;
        float c[C_ROWS][C_STRIDE];        // 17,408 B (2 M-tiles per epilogue barrier)
    } smem;

#if defined(__HIP_PLATFORM_AMD__)
    qwen4::amd_wmma::F32x8 sum_w[MT][NT] = {};
#else
    float sum[MT][NT][2][4] = {};
#endif

    // 128 threads loading BM=64 x BK=64 fp16 via 16B (8 fp16) cp.async:
    // 8 threads/row -> 16 rows/pass -> 4 passes.
    const int load_r = tid >> 3;
    const int load_c8 = tid & 7;

    const uint32_t* tr_block = trellis + size_t(n_block_tile0) * STEP;
    const size_t k_stride_u32 = size_t(cols) * STEP;

#if !defined(__HIP_PLATFORM_AMD__)
    auto issue_load_quad = [&](int stage, int kt) {
        const int k_base = kt * 16 + load_c8 * 8;
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 16) {
            const int r = r_off + load_r;
            const int gr = block_m + r;
            const bool valid = (gr < rows);
            const fp16* gptr = x_rot + size_t(valid ? gr : 0) * inputs + k_base;
            cp_async_cg_16(&smem.pipe.a[stage][r][swizzle_a64(r, load_c8)], gptr, valid);
        }
        const uint32_t* t0 = tr_block + size_t(kt) * k_stride_u32;
        #pragma unroll
        for (int c = tid; c < TOTAL_TR_U4; c += 128) {
            const int ks = c / ROW_U4;
            const int u32 = (c - ks * ROW_U4) * 4;
            cp_async_ca_16(&smem.pipe.tr[stage][ks][u32], t0 + size_t(ks) * k_stride_u32 + u32);
        }
        cp_async_commit();
    };
#else
    // 256 threads loading BM (64 or 128) x BK=64 fp16 (32 rows/pass x 2 or 4 passes) and
    // TOTAL_TR_U4 = 256/320/384 trellis uint4s (1..2 passes). Scalar uint4 variables
    // + bitmask predication keep VGPRs <= 192 (0 B scratch, 0 spills).
    auto prefetch_quad_amd = [&] __attribute__((always_inline)) (
        int kt, uint4& a0, uint4& a1, uint4& a2, uint4& a3,
        uint4& tr0, uint4& tr1
    ) {
        const size_t k_base = size_t(kt) * 16 + load_c8 * 8;
        const int r0 = block_m + 0  + load_r;
        const int r1 = block_m + 32 + load_r;
        a0 = *reinterpret_cast<const uint4*>(x_rot + size_t(r0 < rows ? r0 : 0) * inputs + k_base);
        a1 = *reinterpret_cast<const uint4*>(x_rot + size_t(r1 < rows ? r1 : 0) * inputs + k_base);
        if constexpr (BM == 128) {
            const int r2 = block_m + 64 + load_r;
            const int r3 = block_m + 96 + load_r;
            a2 = *reinterpret_cast<const uint4*>(x_rot + size_t(r2 < rows ? r2 : 0) * inputs + k_base);
            a3 = *reinterpret_cast<const uint4*>(x_rot + size_t(r3 < rows ? r3 : 0) * inputs + k_base);
        }

        const uint32_t* t0 = tr_block + size_t(kt) * k_stride_u32;
        const int ks0 = tid / ROW_U4;
        const int u0 = (tid - ks0 * ROW_U4) * 4;
        tr0 = *reinterpret_cast<const uint4*>(t0 + size_t(ks0) * k_stride_u32 + u0);

        if constexpr (TOTAL_TR_U4 > 256) {
            const int c1 = tid + 256;
            if (c1 < TOTAL_TR_U4) {
                const int ks1 = c1 / ROW_U4;
                const int u1 = (c1 - ks1 * ROW_U4) * 4;
                tr1 = *reinterpret_cast<const uint4*>(t0 + size_t(ks1) * k_stride_u32 + u1);
            }
        }
    };

    auto store_quad_amd = [&] __attribute__((always_inline)) (
        int stage, uint4 a0, uint4 a1, uint4 a2, uint4 a3,
        uint4 tr0, uint4 tr1
    ) {
        *reinterpret_cast<uint4*>(&smem.pipe.a[stage][0  + load_r][swizzle_a64(0  + load_r, load_c8)]) =
            mask_uint4_amd(a0, (block_m + 0  + load_r) < rows);
        *reinterpret_cast<uint4*>(&smem.pipe.a[stage][32 + load_r][swizzle_a64(32 + load_r, load_c8)]) =
            mask_uint4_amd(a1, (block_m + 32 + load_r) < rows);
        if constexpr (BM == 128) {
            *reinterpret_cast<uint4*>(&smem.pipe.a[stage][64 + load_r][swizzle_a64(64 + load_r, load_c8)]) =
                mask_uint4_amd(a2, (block_m + 64 + load_r) < rows);
            *reinterpret_cast<uint4*>(&smem.pipe.a[stage][96 + load_r][swizzle_a64(96 + load_r, load_c8)]) =
                mask_uint4_amd(a3, (block_m + 96 + load_r) < rows);
        }

        const int ks0 = tid / ROW_U4;
        const int u0 = (tid - ks0 * ROW_U4) * 4;
        *reinterpret_cast<uint4*>(&smem.pipe.tr[stage][ks0][u0]) = tr0;

        if constexpr (TOTAL_TR_U4 > 256) {
            const int c1 = tid + 256;
            if (c1 < TOTAL_TR_U4) {
                const int ks1 = c1 / ROW_U4;
                const int u1 = (c1 - ks1 * ROW_U4) * 4;
                *reinterpret_cast<uint4*>(&smem.pipe.tr[stage][ks1][u1]) = tr1;
            }
        }
    };

    auto mma_k16_amd = [&] __attribute__((always_inline)) (int stage, int ks) {
        const int r16 = lane & 15;
        const uint32_t* st = &smem.pipe.tr[stage][ks][wid * STEP];
        const qwen4::amd_wmma::F16x16 bf = decode_mul1_b16_amd<Rate>(st, lane);
        #pragma unroll
        for (int mb = 0; mb < MT / 2; ++mb) {
            const int a_row0 = (mb * 2 + 0) * 16 + r16;
            const int a_row1 = (mb * 2 + 1) * 16 + r16;
            const qwen4::amd_wmma::F16x16 af0 = qwen4::amd_wmma::load_f16(
                &smem.pipe.a[stage][a_row0][swizzle_a64(a_row0, ks * 2)],
                &smem.pipe.a[stage][a_row0][swizzle_a64(a_row0, ks * 2 + 1)]);
            const qwen4::amd_wmma::F16x16 af1 = qwen4::amd_wmma::load_f16(
                &smem.pipe.a[stage][a_row1][swizzle_a64(a_row1, ks * 2)],
                &smem.pipe.a[stage][a_row1][swizzle_a64(a_row1, ks * 2 + 1)]);
            sum_w[mb * 2 + 0][0] = qwen4::amd_wmma::mma_exact(af0, bf, sum_w[mb * 2 + 0][0]);
            sum_w[mb * 2 + 1][0] = qwen4::amd_wmma::mma_exact(af1, bf, sum_w[mb * 2 + 1][0]);
        }
    };
#endif

    if (n_quads > 0) {
#if defined(__HIP_PLATFORM_AMD__)
        uint4 a0, a1, a2 = make_uint4(0u, 0u, 0u, 0u), a3 = make_uint4(0u, 0u, 0u, 0u);
        uint4 tr0, tr1 = make_uint4(0u, 0u, 0u, 0u);
        prefetch_quad_amd(k16_first, a0, a1, a2, a3, tr0, tr1);
        store_quad_amd(0, a0, a1, a2, a3, tr0, tr1);
        __syncthreads();
#else
        issue_load_quad(0, k16_first);
        cp_async_wait<0>();
        __syncthreads();
#endif

        #pragma unroll 1
        for (int step = 0; step < n_quads; ++step) {
#if defined(__HIP_PLATFORM_AMD__)
            const bool has_next = (step + 1 < n_quads);
            if (has_next) {
                prefetch_quad_amd(k16_first + (step + 1) * 4, a0, a1, a2, a3, tr0, tr1);
            }

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                mma_k16_amd(0, ks);
            }

            if (has_next) {
                __syncthreads();
                store_quad_amd(0, a0, a1, a2, a3, tr0, tr1);
                __syncthreads();
            }
#else
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const bool has_next = (step + 1 < n_quads);
            if (has_next) {
                issue_load_quad(nxt, k16_first + (step + 1) * 4);
            }

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int a_row = m * 16 + (lane & 15);
                    const int a_c8 = ks * 2 + (lane >> 4);
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                &smem.pipe.a[cur][a_row][swizzle_a64(a_row, a_c8)]);
                }

                const uint32_t* st0 = &smem.pipe.tr[cur][ks][wid * 2 * STEP];
                const uint32_t* st1 = st0 + STEP;

                uint32_t b0[4];
                decode_mul1_dense_smem<Rate>(st0, lane, b0);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0[2], b0[3]);
                }

                uint32_t b1[4];
                decode_mul1_dense_smem<Rate>(st1, lane, b1);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][1][0], a[m], b1[0], b1[1]);
                    mma_m16n8k16<fp16>(sum[m][1][1], a[m], b1[2], b1[3]);
                }
            }

            if (has_next) {
                cp_async_wait<0>();
                __syncthreads();
            }
#endif
        }
    }

    // Handle 1..3 trailing k16 tiles when SplitK produces a non-multiple-of-4 partition length.
    if constexpr (SplitK) {
        if (rem_k16 > 0) {
            if (n_quads > 0) __syncthreads();
            const int kt0 = k16_first + n_quads * 4;
            const int max_c8 = rem_k16 * 2;
            if (load_c8 < max_c8) {
                const int k_base = kt0 * 16 + load_c8 * 8;
#if defined(__HIP_PLATFORM_AMD__)
                constexpr int A_ROW_STEP = 32;
#else
                constexpr int A_ROW_STEP = 16;
#endif
                #pragma unroll
                for (int r_off = 0; r_off < BM; r_off += A_ROW_STEP) {
                    const int r = r_off + load_r;
                    const int gr = block_m + r;
                    const bool valid = (gr < rows);
                    const fp16* gptr = x_rot + size_t(valid ? gr : 0) * inputs + k_base;
                    cp_async_cg_16(&smem.pipe.a[0][r][swizzle_a64(r, load_c8)], gptr, valid);
                }
            }
            const uint32_t* t0 = tr_block + size_t(kt0) * k_stride_u32;
            const int total_c = rem_k16 * ROW_U4;
#if defined(__HIP_PLATFORM_AMD__)
            constexpr int CTA_THREADS = 256;
#else
            constexpr int CTA_THREADS = 128;
#endif
            for (int c = tid; c < total_c; c += CTA_THREADS) {
                const int ks = c / ROW_U4;
                const int u32 = (c - ks * ROW_U4) * 4;
                cp_async_ca_16(&smem.pipe.tr[0][ks][u32], t0 + size_t(ks) * k_stride_u32 + u32);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
            #pragma unroll 1
            for (int ks = 0; ks < rem_k16; ++ks) {
                mma_k16_amd(0, ks);
            }
#else
            for (int ks = 0; ks < rem_k16; ++ks) {
                uint32_t a[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int a_row = m * 16 + (lane & 15);
                    const int a_c8 = ks * 2 + (lane >> 4);
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                &smem.pipe.a[0][a_row][swizzle_a64(a_row, a_c8)]);
                }
                const uint32_t* st0 = &smem.pipe.tr[0][ks][wid * 2 * STEP];
                const uint32_t* st1 = st0 + STEP;
                uint32_t b0[4], b1[4];
                decode_mul1_dense_smem<Rate>(st0, lane, b0);
                decode_mul1_dense_smem<Rate>(st1, lane, b1);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0[2], b0[3]);
                    mma_m16n8k16<fp16>(sum[m][1][0], a[m], b1[0], b1[1]);
                    mma_m16n8k16<fp16>(sum[m][1][1], a[m], b1[2], b1[3]);
                }
            }
#endif
        }
    }

#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;
#endif
    const int n_tile_base = n_block_tile0 + wid * NT;

    if constexpr (SplitK) {
        const size_t z_base = size_t(blockIdx.z) * rows * outputs;
#if defined(__HIP_PLATFORM_AMD__)
        const int col_off = qwen4::amd_wmma::acc_col(lane);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int c = (n_tile_base + n) * 16 + col_off;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = block_m + m * 16 + qwen4::amd_wmma::acc_row(lane, i);
                    if (r < rows) {
                        partial[z_base + size_t(r) * outputs + c] = sum_w[m][n][i];
                    }
                }
            }
        }
#else
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r0 = block_m + m * 16 + group;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int c_base = (n_tile_base + n) * 16 + col2;
                if (r0 < rows) {
                    *reinterpret_cast<float2*>(partial + z_base + size_t(r0) * outputs + c_base)     = make_float2(sum[m][n][0][0], sum[m][n][0][1]);
                    *reinterpret_cast<float2*>(partial + z_base + size_t(r0) * outputs + c_base + 8) = make_float2(sum[m][n][1][0], sum[m][n][1][1]);
                }
                if (r1 < rows) {
                    *reinterpret_cast<float2*>(partial + z_base + size_t(r1) * outputs + c_base)     = make_float2(sum[m][n][0][2], sum[m][n][0][3]);
                    *reinterpret_cast<float2*>(partial + z_base + size_t(r1) * outputs + c_base + 8) = make_float2(sum[m][n][1][2], sum[m][n][1][3]);
                }
            }
        }
#endif
    } else {
        __syncthreads();
        const int out_col = block_n128 * 128 + lane * 4;
        const auto sv = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);

#if defined(__HIP_PLATFORM_AMD__)
        // Stage two M-tiles (32 rows) per barrier across 4 phases (BM=128, 8 warps).
        const int col_off = qwen4::amd_wmma::acc_col(lane);
        #pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int m = mb * 2 + ms;
                const int c = wid * 16 + col_off;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int sr = ms * 16 + qwen4::amd_wmma::acc_row(lane, i);
                    smem.c[sr][c] = sum_w[m][0][i];
                }
            }
            __syncthreads();

            for (int r = wid; r < 32; r += 8) {
                const int global_r = block_m + mb * 32 + r;
                if (global_r < rows) {
                    const float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
                    float v[4] = {p.x, p.y, p.z, p.w};
                    finish_row_had128(v, sv, dst + size_t(global_r) * stride + out_col, stride, lane, residual);
                }
            }
            if (mb < 3) __syncthreads();
        }
#else
        // Stage two M-tiles (32 rows) per barrier to halve epilogue synchronizations.
        #pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int m = mb * 2 + ms;
                const int sr0 = ms * 16 + group;
                const int sr1 = sr0 + 8;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int cb = wid * 32 + n * 16 + col2;
                    *reinterpret_cast<float2*>(&smem.c[sr0][cb])     = make_float2(sum[m][n][0][0], sum[m][n][0][1]);
                    *reinterpret_cast<float2*>(&smem.c[sr1][cb])     = make_float2(sum[m][n][0][2], sum[m][n][0][3]);
                    *reinterpret_cast<float2*>(&smem.c[sr0][cb + 8]) = make_float2(sum[m][n][1][0], sum[m][n][1][1]);
                    *reinterpret_cast<float2*>(&smem.c[sr1][cb + 8]) = make_float2(sum[m][n][1][2], sum[m][n][1][3]);
                }
            }
            __syncthreads();

            for (int r = wid; r < 32; r += 4) {
                const int global_r = block_m + mb * 32 + r;
                if (global_r < rows) {
                    const float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
                    float v[4] = {p.x, p.y, p.z, p.w};
                    finish_row_had128(v, sv, dst + size_t(global_r) * stride + out_col, stride, lane, residual);
                }
            }
            if (mb == 0) __syncthreads();
        }
#endif
    }
}

// For narrow GEMMs, keep the K splits in one 8-warp CTA. Each group stages
// its own input and trellis tiles, then shares the MMA partials in split order.
template<int Rate, int WK, class Output>
__global__ __launch_bounds__(256, WK == 2 ? 3 : 2)
void prefill_incta_splitk_kernel(
    const fp16* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    Output* __restrict__ dst,
    int rows, int inputs, int outputs, int stride, bool residual
) {
    static_assert(Rate == 8 || Rate == 10 || Rate == 12);
    static_assert(WK == 2 || WK == 4 || WK == 8);
    constexpr int STEP = 4 * Rate;
    constexpr int ROW_U4 = 8 * Rate;
    constexpr int WN = 8 / WK;
    constexpr int NT = WK;
    constexpr int MT = (WK == 8) ? 1 : 2;
    constexpr int BM = MT * 16;
    constexpr int BK_TILES = (WK == 8) ? 1 : 2;
    constexpr int BK = BK_TILES * 16;
    constexpr int C_STRIDE = 136;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int EPI_PHASES = (WK == 2) ? 2 : 4;
#else
    constexpr int EPI_PHASES = 2;
#endif
    constexpr int EPI_ROWS = BM / EPI_PHASES;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wk = wid / WN;
    const int wn = wid % WN;

    const int block_n128 = blockIdx.x;
    const int block_m = blockIdx.y * BM;

    const int cols = outputs >> 4;
    const int n_block_tile0 = block_n128 * 8;
    // Inputs are a multiple of 128. All splits contain a whole number of BK tiles.
    const int k16_per_split = (inputs >> 4) / WK;
    const int k16_first = k16_per_split * wk;
    const int n_steps = k16_per_split / BK_TILES;

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int PIPE_STAGES = 1;
#else
    constexpr int PIPE_STAGES = 2;
#endif
    alignas(16) __shared__ union {
        struct {
            fp16 a[PIPE_STAGES][WK][BM][BK];
            uint32_t tr[PIPE_STAGES][WK][BK_TILES][8 * STEP];
        } pipe;
        float c[WK][EPI_ROWS][C_STRIDE];
    } smem;

#if defined(__HIP_PLATFORM_AMD__)
    qwen4::amd_wmma::F32x8 sum_w[MT][NT] = {};
#else
    float sum[MT][NT][2][4] = {};
#endif

    const int grp_tid = wn * 32 + lane;
    constexpr int grp_threads = WN * 32;
    const uint32_t* tr_block = trellis + size_t(n_block_tile0) * STEP;
    const size_t k_stride_u32 = size_t(cols) * STEP;

    auto swiz = [](int r, int c8) { return (c8 ^ (r & (BK / 8 - 1))) * 8; };
    auto sync_wk = [&]() __attribute__((always_inline)) {
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (WN == 1) {
            __syncwarp();
        } else {
            __syncthreads();
        }
#else
        if constexpr (WN == 1) {
            __syncwarp();
        } else if constexpr (WK == 2) {
            if (wk == 0) bar_sync_group<1, 128>();
            else         bar_sync_group<2, 128>();
        } else {
            if (wk == 0)      bar_sync_group<1, 64>();
            else if (wk == 1) bar_sync_group<2, 64>();
            else if (wk == 2) bar_sync_group<3, 64>();
            else              bar_sync_group<4, 64>();
        }
#endif
    };

#if defined(__HIP_PLATFORM_AMD__)
    // Scalar batched global->register->LDS staging with register prefetch (0 B scratch).
    constexpr int c8_per_row = BK / 8;
    constexpr int total_a_chunks = BM * c8_per_row;
    constexpr int A_ITERS = total_a_chunks / grp_threads;
    constexpr int total_tr_chunks = BK_TILES * ROW_U4;
    constexpr int TR_ITERS = (total_tr_chunks + grp_threads - 1) / grp_threads;
    static_assert(A_ITERS == 1 || A_ITERS == 2);
    static_assert(TR_ITERS >= 1 && TR_ITERS <= 3);

    auto prefetch_grp_amd = [&] __attribute__((always_inline)) (
        int kt_base, uint4& a0, uint4& a1, uint4& tr0, uint4& tr1, uint4& tr2
    ) {
        const size_t k_off = size_t(kt_base) * 16;
        const int a_r0 = grp_tid / c8_per_row;
        const int a_c0 = grp_tid & (c8_per_row - 1);
        const int gr0 = block_m + a_r0;
        a0 = *reinterpret_cast<const uint4*>(
            x_rot + size_t(gr0 < rows ? gr0 : 0) * inputs + k_off + a_c0 * 8);
        if constexpr (A_ITERS == 2) {
            const int a_idx1 = grp_tid + grp_threads;
            const int a_r1 = a_idx1 / c8_per_row;
            const int a_c1 = a_idx1 & (c8_per_row - 1);
            const int gr1 = block_m + a_r1;
            a1 = *reinterpret_cast<const uint4*>(
                x_rot + size_t(gr1 < rows ? gr1 : 0) * inputs + k_off + a_c1 * 8);
        }
        const uint32_t* t0 = tr_block + size_t(kt_base) * k_stride_u32;
        const int tr_ks0 = grp_tid / ROW_U4;
        const int tr_u0 = (grp_tid - tr_ks0 * ROW_U4) * 4;
        tr0 = *reinterpret_cast<const uint4*>(t0 + size_t(tr_ks0) * k_stride_u32 + tr_u0);
        if constexpr (TR_ITERS >= 2) {
            const int tr_i1 = grp_tid + grp_threads;
            if (tr_i1 < total_tr_chunks) {
                const int tr_ks1 = tr_i1 / ROW_U4;
                const int tr_u1 = (tr_i1 - tr_ks1 * ROW_U4) * 4;
                tr1 = *reinterpret_cast<const uint4*>(t0 + size_t(tr_ks1) * k_stride_u32 + tr_u1);
            }
        }
        if constexpr (TR_ITERS >= 3) {
            const int tr_i2 = grp_tid + 2 * grp_threads;
            if (tr_i2 < total_tr_chunks) {
                const int tr_ks2 = tr_i2 / ROW_U4;
                const int tr_u2 = (tr_i2 - tr_ks2 * ROW_U4) * 4;
                tr2 = *reinterpret_cast<const uint4*>(t0 + size_t(tr_ks2) * k_stride_u32 + tr_u2);
            }
        }
    };

    auto store_grp_amd = [&] __attribute__((always_inline)) (
        int stage, uint4 a0, uint4 a1, uint4 tr0, uint4 tr1, uint4 tr2
    ) {
        const int a_r0 = grp_tid / c8_per_row;
        const int a_c0 = grp_tid & (c8_per_row - 1);
        *reinterpret_cast<uint4*>(&smem.pipe.a[stage][wk][a_r0][swiz(a_r0, a_c0)]) =
            mask_uint4_amd(a0, (block_m + a_r0) < rows);
        if constexpr (A_ITERS == 2) {
            const int a_idx1 = grp_tid + grp_threads;
            const int a_r1 = a_idx1 / c8_per_row;
            const int a_c1 = a_idx1 & (c8_per_row - 1);
            *reinterpret_cast<uint4*>(&smem.pipe.a[stage][wk][a_r1][swiz(a_r1, a_c1)]) =
                mask_uint4_amd(a1, (block_m + a_r1) < rows);
        }
        const int tr_ks0 = grp_tid / ROW_U4;
        const int tr_u0 = (grp_tid - tr_ks0 * ROW_U4) * 4;
        *reinterpret_cast<uint4*>(&smem.pipe.tr[stage][wk][tr_ks0][tr_u0]) = tr0;
        if constexpr (TR_ITERS >= 2) {
            const int tr_i1 = grp_tid + grp_threads;
            if (tr_i1 < total_tr_chunks) {
                const int tr_ks1 = tr_i1 / ROW_U4;
                const int tr_u1 = (tr_i1 - tr_ks1 * ROW_U4) * 4;
                *reinterpret_cast<uint4*>(&smem.pipe.tr[stage][wk][tr_ks1][tr_u1]) = tr1;
            }
        }
        if constexpr (TR_ITERS >= 3) {
            const int tr_i2 = grp_tid + 2 * grp_threads;
            if (tr_i2 < total_tr_chunks) {
                const int tr_ks2 = tr_i2 / ROW_U4;
                const int tr_u2 = (tr_i2 - tr_ks2 * ROW_U4) * 4;
                *reinterpret_cast<uint4*>(&smem.pipe.tr[stage][wk][tr_ks2][tr_u2]) = tr2;
            }
        }
    };

    uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 tr0 = make_uint4(0u, 0u, 0u, 0u), tr1 = make_uint4(0u, 0u, 0u, 0u), tr2 = make_uint4(0u, 0u, 0u, 0u);
    if (n_steps > 0) {
        prefetch_grp_amd(k16_first, a0, a1, tr0, tr1, tr2);
        store_grp_amd(0, a0, a1, tr0, tr1, tr2);
        sync_wk();
    }
#else
    auto issue_load_grp = [&](int stage, int kt_base) {
        constexpr int c8_per_row = BK / 8;
        constexpr int total_a_chunks = BM * c8_per_row;
        #pragma unroll
        for (int idx = grp_tid; idx < total_a_chunks; idx += grp_threads) {
            const int r = idx / c8_per_row;
            const int c8 = idx & (c8_per_row - 1);
            const int gr = block_m + r;
            const bool valid = (gr < rows);
            cp_async_cg_16(&smem.pipe.a[stage][wk][r][swiz(r, c8)],
                           x_rot + size_t(valid ? gr : 0) * inputs + kt_base * 16 + c8 * 8, valid);
        }
        constexpr int total_tr_chunks = BK_TILES * ROW_U4;
        const uint32_t* t0 = tr_block + size_t(kt_base) * k_stride_u32;
        #pragma unroll
        for (int idx = grp_tid; idx < total_tr_chunks; idx += grp_threads) {
            const int ks = idx / ROW_U4;
            const int u32 = (idx - ks * ROW_U4) * 4;
            cp_async_ca_16(&smem.pipe.tr[stage][wk][ks][u32], t0 + size_t(ks) * k_stride_u32 + u32);
        }
        cp_async_commit();
    };

    issue_load_grp(0, k16_first);
    cp_async_wait<0>();
    sync_wk();
#endif

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
#if defined(__HIP_PLATFORM_AMD__)
        const int cur = 0;
        const bool has_next = (step + 1 < n_steps);
        if (has_next) {
            prefetch_grp_amd(k16_first + (step + 1) * BK_TILES, a0, a1, tr0, tr1, tr2);
        }

        #pragma unroll 1
#else
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < n_steps);
        if (has_next) issue_load_grp(nxt, k16_first + (step + 1) * BK_TILES);

        #pragma unroll
#endif
        for (int ks = 0; ks < BK_TILES; ++ks) {
#if defined(__HIP_PLATFORM_AMD__)
            const int r16 = lane & 15;
            qwen4::amd_wmma::F16x16 a_frag[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int a_row = m * 16 + r16;
                a_frag[m] = qwen4::amd_wmma::load_f16(
                    &smem.pipe.a[cur][wk][a_row][swiz(a_row, ks * 2)],
                    &smem.pipe.a[cur][wk][a_row][swiz(a_row, ks * 2 + 1)]);
            }
            const uint32_t* st_base = &smem.pipe.tr[cur][wk][ks][wn * NT * STEP];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint32_t* st = st_base + n * STEP;
                const qwen4::amd_wmma::F16x16 b_frag = decode_mul1_b16_amd<Rate>(st, lane);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    sum_w[m][n] = qwen4::amd_wmma::mma_exact(a_frag[m], b_frag, sum_w[m][n]);
                }
            }
#else
            uint32_t a[MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int a_row = m * 16 + (lane & 15);
                const int a_c8 = ks * 2 + (lane >> 4);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            &smem.pipe.a[cur][wk][a_row][swiz(a_row, a_c8)]);
            }
            const uint32_t* st_base = &smem.pipe.tr[cur][wk][ks][wn * NT * STEP];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint32_t* st = st_base + n * STEP;
                uint32_t b[4];
                decode_mul1_dense_smem<Rate>(st, lane, b);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][n][0], a[m], b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[m][n][1], a[m], b[2], b[3]);
                }
            }
#endif
        }
        if (has_next) {
#if defined(__HIP_PLATFORM_AMD__)
            sync_wk();
            store_grp_amd(0, a0, a1, tr0, tr1, tr2);
            sync_wk();
#else
            cp_async_wait<0>();
            sync_wk();
#endif
        }
    }

    __syncthreads();
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;
#endif
    const int out_col = block_n128 * 128 + lane * 4;
    const auto sv = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);

    // Reuse the staging area for a slice of rows at a time. An MMA fragment
    // stores two rows eight apart, with two adjacent columns per lane.
    #pragma unroll
    for (int phase = 0; phase < EPI_PHASES; ++phase) {
#if defined(__HIP_PLATFORM_AMD__)
        constexpr int I_CNT = EPI_ROWS / 2;
        const int row_start = phase * EPI_ROWS;
        const int m = row_start >> 4;
        const int i_base = (row_start & 15) >> 1;
        const int col_off = qwen4::amd_wmma::acc_col(lane);
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int col = (wn * NT + n) * 16 + col_off;
            #pragma unroll
            for (int ii = 0; ii < I_CNT; ++ii) {
                const int r = qwen4::amd_wmma::acc_row(lane, ii);
                smem.c[wk][r][col] = sum_w[m][n][i_base + ii];
            }
        }
#else
        const int m = MT == 1 ? 0 : phase;
        #pragma unroll
        for (int h = 0; h < EPI_ROWS / 8; ++h) {
            const int pair = (MT == 1 ? phase : h) * 2;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int cb = (wn * NT + n) * 16 + col2;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    auto* dst_pair = &smem.c[wk][group + h * 8][cb + j * 8];
                    const float* z = sum[m][n][j];
                    *reinterpret_cast<float2*>(dst_pair) = make_float2(z[pair], z[pair + 1]);
                }
            }
        }
#endif
        __syncthreads();
        #pragma unroll
        for (int r = wid; r < EPI_ROWS; r += 8) {
            const int global_r = block_m + phase * EPI_ROWS + r;
            if (global_r < rows) {
                float v[4] = {};
                #pragma unroll
                for (int s = 0; s < WK; ++s) {
                    const float4 p = *reinterpret_cast<const float4*>(&smem.c[s][r][lane * 4]);
                    v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
                }
                finish_row_had128(v, sv, dst + size_t(global_r) * stride + out_col, stride, lane, residual);
            }
        }
        if (phase + 1 < EPI_PHASES) __syncthreads();
    }
}

inline bool use_incta_splitk(int sp, int inputs, int outputs) {
    if (sp == 2) return inputs <= 1024;
    if (sp == 4 || sp == 8) return inputs <= 2048 && outputs <= 1024;
    return false;
}

template<int Rate, class Output>
inline void project_prefill_mul1(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride,
                                 const fp16* x, Output* y, fp16* transformed, float* partial, bool residual) {
    const int n128 = m.outputs >> 7;
    const int full_sp = splits(chunk_rows, inputs, m.outputs);
    const bool full_no_partial = (full_sp == 1) || use_incta_splitk(full_sp, inputs, m.outputs);

    // When full chunk_rows chunks do not need the global FP32 `partial` buffer (either
    // full_sp == 1 or in-CTA split-K), reuse `partial` to batch multiple full chunks in one
    // launch for better L2 weight reuse, occupancy, and fewer transform launches.
    int batch_cap = chunk_rows;
    if (full_no_partial && total >= 2 * chunk_rows) {
        constexpr size_t max_batch_rows = 255ULL * size_t(chunk_rows); // Keeps transform grid.y <= 65535.
        const size_t avail_fp16 = 2ULL * (size_t(chunk_rows) * size_t(m.outputs) + extra_partials);
        const size_t max_rows = (avail_fp16 / size_t(inputs)) / size_t(chunk_rows) * size_t(chunk_rows);
        if (max_rows >= 2ULL * chunk_rows) {
            batch_cap = static_cast<int>(std::min<size_t>({max_rows, max_batch_rows, size_t(total)}));
        }
    }

    while (total > 0) {
        int rows;
        fp16* xbuf;
        int sp;
        if (batch_cap > chunk_rows && total >= 2 * chunk_rows) {
            const int full_chunks = (total / chunk_rows) * chunk_rows;
            rows = std::min(full_chunks, batch_cap);
            xbuf = reinterpret_cast<fp16*>(partial);
            sp = full_sp;
        } else {
            rows = std::min(total, chunk_rows);
            xbuf = transformed;
            sp = splits(rows, inputs, m.outputs);
        }

        transform_rowmajor_kernel<<<dim3(inputs >> 7, (rows + 3) >> 2), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), xbuf, inputs, rows);

        if (sp == 1) {
#if defined(__HIP_PLATFORM_AMD__)
            const int my = (rows + 127) >> 7;
            prefill_mul1_kernel<Rate, false, Output><<<dim3(n128, my), 256, 0, stream>>>(
#else
            const int my = (rows + 63) >> 6;
            prefill_mul1_kernel<Rate, false, Output><<<dim3(n128, my), 128, 0, stream>>>(
#endif
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, nullptr, rows, inputs, m.outputs, stride, residual);
        } else if (use_incta_splitk(sp, inputs, m.outputs)) {
            const int bm = sp == 8 ? 16 : 32;
            auto kernel = sp == 2 ? prefill_incta_splitk_kernel<Rate, 2, Output> :
                          sp == 4 ? prefill_incta_splitk_kernel<Rate, 4, Output> :
                                    prefill_incta_splitk_kernel<Rate, 8, Output>;
            kernel<<<dim3(n128, (rows + bm - 1) / bm), 256, 0, stream>>>(
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, rows, inputs, m.outputs, stride, residual);
        } else {
            const int my = (rows + 63) >> 6;
#if defined(__HIP_PLATFORM_AMD__)
            prefill_mul1_kernel<Rate, true, Output><<<dim3(n128, my, sp), 256, 0, stream>>>(
#else
            prefill_mul1_kernel<Rate, true, Output><<<dim3(n128, my, sp), 128, 0, stream>>>(
#endif
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, partial, rows, inputs, m.outputs, stride, residual);
            finish_prefill_kernel<Output><<<dim3(n128, (rows + 3) >> 2), 128, 0, stream>>>(
                partial, m.svh.as<fp16>(), y, rows, m.outputs, stride, sp, residual);
        }

        total -= rows;
        if (!total) break;
        x += size_t(rows) * inputs;
        y += size_t(rows) * stride;
    }
}

} // namespace prefill
