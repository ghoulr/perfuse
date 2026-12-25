#pragma once

// Prefill (rows > 32) bit-exact FP32 Tensor Core GEMM for EXL3 5-bit mul1 projections
// (rate2 == 10, codebook == 2).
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template<int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

// Bank-conflict-free XOR swizzle for 64-fp16 (128B) rows in units of 8-fp16 (16B) chunks.
__device__ __forceinline__ int swizzle_a64(int row, int col8) {
    return (col8 ^ (row & 7)) * 8;
}

template<int BarId, int Count>
__device__ __forceinline__ void bar_sync_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("barrier.sync %0, %1;\n" :: "n"(BarId), "n"(Count) : "memory");
#else
    __trap();
#endif
}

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
    const int col = blockIdx.x * 128 + lane * 4;
    const int row = blockIdx.y * 4 + wid;
    if (row >= rows) return;
    const auto a = *reinterpret_cast<const Pack<fp16>*>(x + size_t(row) * width + col);
    const auto w = *reinterpret_cast<const Pack<fp16>*>(suh + col);
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], w.v[j]));
    had128(v, lane);
    Pack<fp16> res;
    #pragma unroll
    for (int j = 0; j < 4; ++j) res.v[j] = __float2half(v[j]);
    *reinterpret_cast<Pack<fp16>*>(y + size_t(row) * width + col) = res;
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

// 4-warp BM=64, BN=128, BK=64 2-stage cp.async FP32-accum EXL3 5-bit mul1 GEMM.
// Asynchronously stages both XOR-swizzled activations (16 KB) and compressed trellis
// tiles (10 KB) into shared memory (26.6 KB total, 3 CTAs/SM on SM 8.9, 0 spills).
template<bool SplitK, class Output>
__global__ __launch_bounds__(128, 3)
void prefill_10_2_kernel(
    const fp16* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    Output* __restrict__ dst,
    float* __restrict__ partial,
    int rows, int inputs, int outputs, int stride, bool residual
) {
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
    if (block_m >= rows) return;

    const int cols = outputs >> 4;
    const int n_block_tile0 = block_n128 * 8;
    const int total_k16 = inputs >> 4;
    const int k16_first = SplitK ? (total_k16 * int(blockIdx.z)) / int(gridDim.z) : 0;
    const int k16_last  = SplitK ? (total_k16 * int(blockIdx.z + 1)) / int(gridDim.z) : total_k16;
    const int k16_count = k16_last - k16_first;
    if (k16_count <= 0) return;

    const int n_quads = k16_count >> 2;
    const int rem_k16 = k16_count & 3;

    // Precompute lane's 3-word trellis window indices once per thread.
    const int idx1 = (5 * lane) >> 2;
    const int idx0 = idx1 ? idx1 - 1 : 39;
    const int idx2 = idx1 + 1;

    alignas(16) __shared__ union {
        struct {
            fp16 a[2][BM][64];          // 16,384 B (XOR-swizzled)
            uint32_t tr[2][4][8 * 40];  // 10,240 B (4 k16 x 8 N-tiles x 160 B)
        } pipe;
        float c[32][C_STRIDE];          // 17,408 B (2 M-tiles per epilogue barrier)
    } smem;

    float sum[MT][NT][2][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    sum[m][n][j][q] = 0.0f;

    // 128 threads loading BM=64 x BK=64 fp16 via 16B (8 fp16) cp.async:
    // 8 threads/row -> 16 rows/pass -> 4 passes.
    const int load_r = tid >> 3;
    const int load_c8 = tid & 7;

    // 4 k16 tiles x 8 N-tiles x 10 uint4 = 320 16B trellis chunks across 128 threads.
    const int tr_ks0 = tid / 80;
    const int tr_u32_0 = (tid - tr_ks0 * 80) * 4;
    const int tr_ks1 = (128 + tid) / 80;
    const int tr_u32_1 = (128 + tid - tr_ks1 * 80) * 4;
    const int tr_u32_2 = (16 + tid) * 4;

    const uint32_t* tr_block = trellis + size_t(n_block_tile0) * 40;
    const size_t k_stride_u32 = size_t(cols) * 40;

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
        cp_async_ca_16(&smem.pipe.tr[stage][tr_ks0][tr_u32_0], t0 + size_t(tr_ks0) * k_stride_u32 + tr_u32_0);
        cp_async_ca_16(&smem.pipe.tr[stage][tr_ks1][tr_u32_1], t0 + size_t(tr_ks1) * k_stride_u32 + tr_u32_1);
        if (tid < 64) {
            cp_async_ca_16(&smem.pipe.tr[stage][3][tr_u32_2], t0 + 3 * k_stride_u32 + tr_u32_2);
        }
        cp_async_commit();
    };

    if (n_quads > 0) {
        issue_load_quad(0, k16_first);
        cp_async_wait<0>();
        __syncthreads();

        #pragma unroll 1
        for (int step = 0; step < n_quads; ++step) {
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

                const uint32_t* st0 = &smem.pipe.tr[cur][ks][wid * 80];
                const uint32_t* st1 = st0 + 40;
                const RawWords3 r0 = { st0[idx0], st0[idx1], st0[idx2] };
                const RawWords3 r1 = { st1[idx0], st1[idx1], st1[idx2] };

                uint32_t b0[4];
                decode_raw3<10>(r0, lane, b0);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0[2], b0[3]);
                }

                uint32_t b1[4];
                decode_raw3<10>(r1, lane, b1);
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
            const int total_c = rem_k16 * 80;
            for (int c = tid; c < total_c; c += 128) {
                const int ks = c / 80;
                const int u32 = (c - ks * 80) * 4;
                cp_async_ca_16(&smem.pipe.tr[0][ks][u32], t0 + size_t(ks) * k_stride_u32 + u32);
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            for (int ks = 0; ks < rem_k16; ++ks) {
                uint32_t a[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int a_row = m * 16 + (lane & 15);
                    const int a_c8 = ks * 2 + (lane >> 4);
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                                &smem.pipe.a[0][a_row][swizzle_a64(a_row, a_c8)]);
                }
                const uint32_t* st0 = &smem.pipe.tr[0][ks][wid * 80];
                const uint32_t* st1 = st0 + 40;
                uint32_t b0[4], b1[4];
                decode_raw3<10>({ st0[idx0], st0[idx1], st0[idx2] }, lane, b0);
                decode_raw3<10>({ st1[idx0], st1[idx1], st1[idx2] }, lane, b1);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0[2], b0[3]);
                    mma_m16n8k16<fp16>(sum[m][1][0], a[m], b1[0], b1[1]);
                    mma_m16n8k16<fp16>(sum[m][1][1], a[m], b1[2], b1[3]);
                }
            }
        }
    }

    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;
    const int n_tile_base = n_block_tile0 + wid * NT;

    if constexpr (SplitK) {
        const size_t z_base = size_t(blockIdx.z) * rows * outputs;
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
    }
}

// 8-warp in-CTA split-K GEMM for WK in {2, 4, 8} (BN=128).
// Keeps all K-splits inside the CTA, synchronizes each split group independently with
// static named barriers (or __syncwarp for WK=8), and reduces partials in ascending
// split order in shared memory before fusing Hadamard + svh. Eliminates global FP32
// partial traffic and finish_prefill_kernel launches while staying bit-identical to
// the generic split-K path.
template<int WK, class Output>
__global__ __launch_bounds__(256, WK == 2 ? 3 : 2)
void prefill_incta_splitk_kernel(
    const fp16* __restrict__ x_rot,
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ svh,
    Output* __restrict__ dst,
    int rows, int inputs, int outputs, int stride, bool residual
) {
    static_assert(WK == 2 || WK == 4 || WK == 8);
    constexpr int WN = 8 / WK;
    constexpr int NT = 8 / WN;
    constexpr int MT = (WK == 8) ? 1 : 2;
    constexpr int BM = MT * 16;
    constexpr int BK_TILES = (WK == 8) ? 1 : 2;
    constexpr int BK = BK_TILES * 16;
    constexpr int C_STRIDE = 136;
    constexpr int EPI_ROWS = (WK == 8) ? 8 : 16;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int wk = wid / WN;
    const int wn = wid % WN;

    const int block_n128 = blockIdx.x;
    const int block_m = blockIdx.y * BM;
    if (block_m >= rows) return;

    const int cols = outputs >> 4;
    const int n_block_tile0 = block_n128 * 8;
    // inputs is guaranteed a positive multiple of 128, so total_k16 is a multiple of 8
    // and k16_per_split is an exact positive multiple of BK_TILES for WK in {2, 4, 8}.
    const int k16_per_split = (inputs >> 4) / WK;
    const int k16_first = k16_per_split * wk;
    const int n_steps = k16_per_split / BK_TILES;

    const int idx1 = (5 * lane) >> 2;
    const int idx0 = idx1 ? idx1 - 1 : 39;
    const int idx2 = idx1 + 1;

    alignas(16) __shared__ union {
        struct {
            fp16 a[2][WK][BM][BK];
            uint32_t tr[2][WK][BK_TILES][8 * 40];
        } pipe;
        float c[WK][EPI_ROWS][C_STRIDE];
    } smem;

    float sum[MT][NT][2][4];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int q = 0; q < 4; ++q)
                    sum[m][n][j][q] = 0.0f;

    const int grp_tid = wn * 32 + lane;
    constexpr int grp_threads = WN * 32;
    const uint32_t* tr_block = trellis + size_t(n_block_tile0) * 40;
    const size_t k_stride_u32 = size_t(cols) * 40;

    auto swiz = [](int r, int c8) __attribute__((always_inline)) {
        if constexpr (BK_TILES == 2) return (c8 ^ (r & 3)) * 8;
        else return (c8 ^ (r & 1)) * 8;
    };
    auto sync_wk = [&]() __attribute__((always_inline)) {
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
        constexpr int total_tr_chunks = BK_TILES * 80;
        const uint32_t* t0 = tr_block + size_t(kt_base) * k_stride_u32;
        #pragma unroll
        for (int idx = grp_tid; idx < total_tr_chunks; idx += grp_threads) {
            const int ks = (BK_TILES == 1) ? 0 : (idx / 80);
            const int u32 = ((BK_TILES == 1) ? idx : (idx - ks * 80)) * 4;
            cp_async_ca_16(&smem.pipe.tr[stage][wk][ks][u32], t0 + size_t(ks) * k_stride_u32 + u32);
        }
        cp_async_commit();
    };

    issue_load_grp(0, k16_first);
    cp_async_wait<0>();
    sync_wk();

    #pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < n_steps);
        if (has_next) issue_load_grp(nxt, k16_first + (step + 1) * BK_TILES);

        #pragma unroll
        for (int ks = 0; ks < BK_TILES; ++ks) {
            uint32_t a[MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int a_row = m * 16 + (lane & 15);
                const int a_c8 = ks * 2 + (lane >> 4);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3],
                            &smem.pipe.a[cur][wk][a_row][swiz(a_row, a_c8)]);
            }
            const uint32_t* st_base = &smem.pipe.tr[cur][wk][ks][wn * NT * 40];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const uint32_t* st = st_base + n * 40;
                uint32_t b[4];
                decode_raw3<10>({ st[idx0], st[idx1], st[idx2] }, lane, b);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][n][0], a[m], b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[m][n][1], a[m], b[2], b[3]);
                }
            }
        }
        if (has_next) {
            cp_async_wait<0>();
            sync_wk();
        }
    }

    __syncthreads();
    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;
    const int out_col = block_n128 * 128 + lane * 4;
    const auto sv = *reinterpret_cast<const Pack<fp16>*>(svh + out_col);

    auto reduce_and_store = [&](int global_r, int smem_r) __attribute__((always_inline)) {
        if (global_r < rows) {
            float v[4] = {};
            #pragma unroll
            for (int s = 0; s < WK; ++s) {
                const float4 p = *reinterpret_cast<const float4*>(&smem.c[s][smem_r][lane * 4]);
                v[0] += p.x; v[1] += p.y; v[2] += p.z; v[3] += p.w;
            }
            finish_row_had128(v, sv, dst + size_t(global_r) * stride + out_col, stride, lane, residual);
        }
    };

    if constexpr (WK == 8) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int cb = n * 16 + col2;
                const float v0 = half == 0 ? sum[0][n][0][0] : sum[0][n][0][2];
                const float v1 = half == 0 ? sum[0][n][0][1] : sum[0][n][0][3];
                const float v2 = half == 0 ? sum[0][n][1][0] : sum[0][n][1][2];
                const float v3 = half == 0 ? sum[0][n][1][1] : sum[0][n][1][3];
                *reinterpret_cast<float2*>(&smem.c[wk][group][cb])     = make_float2(v0, v1);
                *reinterpret_cast<float2*>(&smem.c[wk][group][cb + 8]) = make_float2(v2, v3);
            }
            __syncthreads();
            reduce_and_store(block_m + half * 8 + wid, wid);
            if (half == 0) __syncthreads();
        }
    } else {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int sr0 = group;
            const int sr1 = group + 8;
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int cb = wn * NT * 16 + n * 16 + col2;
                *reinterpret_cast<float2*>(&smem.c[wk][sr0][cb])     = make_float2(sum[m][n][0][0], sum[m][n][0][1]);
                *reinterpret_cast<float2*>(&smem.c[wk][sr1][cb])     = make_float2(sum[m][n][0][2], sum[m][n][0][3]);
                *reinterpret_cast<float2*>(&smem.c[wk][sr0][cb + 8]) = make_float2(sum[m][n][1][0], sum[m][n][1][1]);
                *reinterpret_cast<float2*>(&smem.c[wk][sr1][cb + 8]) = make_float2(sum[m][n][1][2], sum[m][n][1][3]);
            }
            __syncthreads();
            for (int r = wid; r < 16; r += 8) {
                reduce_and_store(block_m + m * 16 + r, r);
            }
            if (m == 0) __syncthreads();
        }
    }
}

inline bool use_incta_splitk(int sp, int inputs, int outputs) {
    if (sp == 2) return inputs <= 1024;
    if (sp == 4 || sp == 8) return inputs <= 2048 && outputs <= 1024;
    return false;
}

template<class Output>
inline void project_prefill_10_2(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride,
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
            prefill_10_2_kernel<false, Output><<<dim3(n128, my), 128, 0, stream>>>(
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, nullptr, rows, inputs, m.outputs, stride, residual);
        } else if (use_incta_splitk(sp, inputs, m.outputs)) {
            if (sp == 2) {
                prefill_incta_splitk_kernel<2, Output><<<dim3(n128, (rows + 31) >> 5), 256, 0, stream>>>(
                    xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                    y, rows, inputs, m.outputs, stride, residual);
            } else if (sp == 4) {
                prefill_incta_splitk_kernel<4, Output><<<dim3(n128, (rows + 31) >> 5), 256, 0, stream>>>(
                    xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                    y, rows, inputs, m.outputs, stride, residual);
            } else {
                prefill_incta_splitk_kernel<8, Output><<<dim3(n128, (rows + 15) >> 4), 256, 0, stream>>>(
                    xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                    y, rows, inputs, m.outputs, stride, residual);
            }
        } else {
            const int my = (rows + 63) >> 6;
            prefill_10_2_kernel<true, Output><<<dim3(n128, my, sp), 128, 0, stream>>>(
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
