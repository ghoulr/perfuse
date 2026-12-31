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
__global__ __launch_bounds__(128, 3)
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
    constexpr int BM = 64;
    constexpr int MT = 4;
    constexpr int NT = 2;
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

#if defined(__HIP_PLATFORM_AMD__)
    constexpr int PIPE_STAGES = 1;
#else
    constexpr int PIPE_STAGES = 2;
#endif
    alignas(16) __shared__ union {
        struct {
            fp16 a[PIPE_STAGES][BM][64];            // 16,384 B (8,192 B on HIP single-stage, XOR-swizzled)
            uint32_t tr[PIPE_STAGES][4][8 * STEP];  // 8..12 KB (4..6 KB on HIP)
        } pipe;
        float c[32][C_STRIDE];            // 17,408 B (2 M-tiles per epilogue barrier)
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

#if defined(__HIP_PLATFORM_AMD__)
    auto mma_k16_amd = [&] __attribute__((always_inline)) (int stage, int ks) {
        const int r16 = lane & 15;
        qwen4::amd_wmma::F16x16 a_frag[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int a_row = m * 16 + r16;
            a_frag[m] = qwen4::amd_wmma::load_f16(
                &smem.pipe.a[stage][a_row][swizzle_a64(a_row, ks * 2)],
                &smem.pipe.a[stage][a_row][swizzle_a64(a_row, ks * 2 + 1)]);
        }

        const uint32_t* st0 = &smem.pipe.tr[stage][ks][wid * 2 * STEP];
        const uint32_t* st1 = st0 + STEP;

        uint32_t b0[4];
        decode_mul1_dense_smem<Rate>(st0, lane, b0);
        const qwen4::amd_wmma::F16x16 bf0 =
            qwen4::amd_wmma::pack_mul1_b16(b0[0], b0[1], b0[2], b0[3], lane);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            sum_w[m][0] = qwen4::amd_wmma::mma_exact(a_frag[m], bf0, sum_w[m][0]);
        }

        uint32_t b1[4];
        decode_mul1_dense_smem<Rate>(st1, lane, b1);
        const qwen4::amd_wmma::F16x16 bf1 =
            qwen4::amd_wmma::pack_mul1_b16(b1[0], b1[1], b1[2], b1[3], lane);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            sum_w[m][1] = qwen4::amd_wmma::mma_exact(a_frag[m], bf1, sum_w[m][1]);
        }
    };
#endif

    if (n_quads > 0) {
#if !defined(__HIP_PLATFORM_AMD__)
        issue_load_quad(0, k16_first);
        cp_async_wait<0>();
        __syncthreads();
#endif

        #pragma unroll 1
        for (int step = 0; step < n_quads; ++step) {
#if defined(__HIP_PLATFORM_AMD__)
            const int cur = 0;
            const bool has_next = (step + 1 < n_quads);
            issue_load_quad(0, k16_first + step * 4);
            __syncthreads();

            #pragma unroll 1
            for (int ks = 0; ks < 4; ++ks) {
                mma_k16_amd(cur, ks);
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
#endif

            if (has_next) {
#if !defined(__HIP_PLATFORM_AMD__)
                cp_async_wait<0>();
#endif
                __syncthreads();
            }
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
                #pragma unroll
                for (int r_off = 0; r_off < BM; r_off += 16) {
                    const int r = r_off + load_r;
                    const int gr = block_m + r;
                    const bool valid = (gr < rows);
                    const fp16* gptr = x_rot + size_t(valid ? gr : 0) * inputs + k_base;
                    cp_async_cg_16(&smem.pipe.a[0][r][swizzle_a64(r, load_c8)], gptr, valid);
                }
            }
            const uint32_t* t0 = tr_block + size_t(kt0) * k_stride_u32;
            const int total_c = rem_k16 * ROW_U4;
            for (int c = tid; c < total_c; c += 128) {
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

        // Stage two M-tiles (32 rows) per barrier to halve epilogue synchronizations.
        #pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int m = mb * 2 + ms;
#if defined(__HIP_PLATFORM_AMD__)
                const int col_off = qwen4::amd_wmma::acc_col(lane);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int c = wid * 32 + n * 16 + col_off;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int sr = ms * 16 + qwen4::amd_wmma::acc_row(lane, i);
                        smem.c[sr][c] = sum_w[m][n][i];
                    }
                }
#else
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
#endif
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
    constexpr int EPI_ROWS = BM / 2;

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

#if !defined(__HIP_PLATFORM_AMD__)
    issue_load_grp(0, k16_first);
    cp_async_wait<0>();
    sync_wk();
#endif

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
#if defined(__HIP_PLATFORM_AMD__)
        const int cur = 0;
        const bool has_next = (step + 1 < n_steps);
        issue_load_grp(0, k16_first + step * BK_TILES);
        sync_wk();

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
                uint32_t b[4];
                decode_mul1_dense_smem<Rate>(st, lane, b);
                const qwen4::amd_wmma::F16x16 b_frag =
                    qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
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
#if !defined(__HIP_PLATFORM_AMD__)
            cp_async_wait<0>();
#endif
            sync_wk();
        }
    }

    __syncthreads();
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;
#endif
    const int out_col = block_n128 * 128 + lane * 4;
    const auto sv = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);

    // Reuse the staging area for half the rows at a time. An MMA fragment
    // stores two rows eight apart, with two adjacent columns per lane.
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        const int m = MT == 1 ? 0 : phase;
#if defined(__HIP_PLATFORM_AMD__)
        constexpr int I_CNT = EPI_ROWS / 2;
        const int i_base = (MT == 1) ? (phase * 4) : 0;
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
        if (phase == 0) __syncthreads();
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
            const int my = (rows + 63) >> 6;
            prefill_mul1_kernel<Rate, false, Output><<<dim3(n128, my), 128, 0, stream>>>(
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
            prefill_mul1_kernel<Rate, true, Output><<<dim3(n128, my, sp), 128, 0, stream>>>(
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
