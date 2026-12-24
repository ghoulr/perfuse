#pragma once

// Prefill (rows > 32) bit-exact FP32 Tensor Core GEMM for EXL3 5-bit mul1 projections
// (rate2 == 10, codebook == 2).
//
// Included inside namespace exl3 from exl3.cuh.
// Uses a coalesced row-major input Hadamard transform followed by a 4-warp BM=64, BN=128
// 3-stage cp.async GEMM with vectorized mul1 decoding and a fused Hadamard + svh epilogue
// (avoiding FP32 partial DRAM round-trips when split_k == 1). Matches baseline chunking and
// split-K reduction boundaries so outputs are bit-identical to the generic FP32 path.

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

// Vectorized mul1 (codebook == 2) pair decode, bit-identical to pair_bits(decode(pair >> 5, 2), decode(pair, 2)).
__device__ __forceinline__ uint32_t decode_mul1_pair_10(uint32_t pair) {
    const uint32_t i0 = (pair >> 5) & 0xffffu;
    const uint32_t i1 = pair & 0xffffu;
    const uint32_t b0 = __dp4a(i0 * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t b1 = __dp4a(i1 * 0x83dcd12du, 0x01010101u, 0x6400u);
    const uint32_t packed = __byte_perm(b0, b1, 0x5410);
    const __half2 scale = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 bias = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&packed), scale, bias);
    return *reinterpret_cast<const uint32_t*>(&h);
}

struct TrellisRaw3 {
    uint32_t w0, w1, w2;
};

__device__ __forceinline__ TrellisRaw3 load_trellis_10(const uint32_t* __restrict__ tile,
                                                       int idx0, int hi0, int idx2) {
    return { __ldg(tile + idx0), __ldg(tile + hi0), __ldg(tile + idx2) };
}

__device__ __forceinline__ uint4 decode_trellis_10_2(TrellisRaw3 raw, int base_end, int hi0) {
    uint32_t b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int end = base_end + i * 10;
        const int hi = (end - 1) >> 5;
        const uint32_t wh = (hi == hi0) ? raw.w1 : raw.w2;
        const uint32_t wl = (hi == hi0) ? raw.w0 : raw.w1;
        const uint32_t pair = __funnelshift_r(wh, wl, (-end) & 31);
        b[i] = decode_mul1_pair_10(pair);
    }
    return make_uint4(b[0], b[1], b[2], b[3]);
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

// 4-warp BM=64, BN=128, BK=32 3-stage cp.async FP32-accum EXL3 5-bit mul1 GEMM.
// Each warp owns 32 output columns (NT=2) across all 64 rows (MT=4), keeping decoded
// weights in registers (zero sB SMEM, 15 KB sA SMEM, 4 CTAs/SM on SM 8.9).
template<bool SplitK, class Output>
__global__ __launch_bounds__(128, 4)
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
    constexpr int A_STRIDE = 40;  // 32 + 8 fp16: 16B aligned, conflict-free for ldmatrix/cp.async
    constexpr int C_STRIDE = 132; // 128 + 4 float: 16B aligned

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
    const int n_tile_base = block_n128 * 8 + wid * NT;
    const int total_k16 = inputs >> 4;
    const int k16_first = SplitK ? (total_k16 * int(blockIdx.z)) / int(gridDim.z) : 0;
    const int k16_last  = SplitK ? (total_k16 * int(blockIdx.z + 1)) / int(gridDim.z) : total_k16;
    const int k16_count = k16_last - k16_first;
    if (k16_count <= 0) return;

    const int n_pairs = k16_count >> 1;

    // Precompute lane's 3-word trellis indices once per thread.
    const int base_end = 40 * lane + 10;
    const int hi0 = (base_end - 1) >> 5;
    const int idx0 = hi0 ? hi0 - 1 : 39;
    const int idx2 = (hi0 < 39) ? (hi0 + 1) : 39;

    alignas(16) __shared__ union {
        fp16 a[3][BM][A_STRIDE];
        float c[16][C_STRIDE];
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

    // 128 threads loading BM=64 x BK=32 fp16 via 16B (8 fp16) cp.async:
    // 4 threads/row -> 32 rows/pass -> 2 passes.
    const int load_r = tid >> 2;
    const int load_c = (tid & 3) * 8;

    auto issue_load_a_pair = [&](int stage, int kt) {
        const int k_base = kt * 16;
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 32) {
            const int r = r_off + load_r;
            const int gr = block_m + r;
            const bool valid = (gr < rows);
            const fp16* gptr = x_rot + size_t(valid ? gr : 0) * inputs + k_base + load_c;
            cp_async_cg_16(&smem.a[stage][r][load_c], gptr, valid);
        }
        cp_async_commit();
    };

    const uint32_t* tr_n0 = trellis + size_t(n_tile_base) * 40;
    const size_t k_stride_u32 = size_t(cols) * 40;

    if (n_pairs > 0) {
        issue_load_a_pair(0, k16_first);
        if (n_pairs > 1) issue_load_a_pair(1, k16_first + 2);
        if (n_pairs > 1) cp_async_wait<1>();
        else cp_async_wait<0>();
        __syncthreads();

        int cur_s = 0;
        int pre_s = 2;

        #pragma unroll 1
        for (int step = 0; step < n_pairs; ++step) {
            const bool has_pre = (step + 2 < n_pairs);
            if (has_pre) {
                issue_load_a_pair(pre_s, k16_first + (step + 2) * 2);
            }

            const uint32_t* t_cur = tr_n0 + size_t(k16_first + step * 2) * k_stride_u32;
            TrellisRaw3 r0 = load_trellis_10(t_cur, idx0, hi0, idx2);
            TrellisRaw3 r1 = load_trellis_10(t_cur + 40, idx0, hi0, idx2);

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t a[MT][4];
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const int a_row = m * 16 + (lane & 15);
                    const int a_col = ks * 16 + ((lane >> 4) * 8);
                    ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &smem.a[cur_s][a_row][a_col]);
                }

                const uint4 b0 = decode_trellis_10_2(r0, base_end, hi0);
                TrellisRaw3 nr0, nr1;
                if (ks == 0) {
                    const uint32_t* t_nxt = t_cur + k_stride_u32;
                    nr0 = load_trellis_10(t_nxt, idx0, hi0, idx2);
                    nr1 = load_trellis_10(t_nxt + 40, idx0, hi0, idx2);
                }

                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0.x, b0.y);
                    mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0.z, b0.w);
                }

                const uint4 b1 = decode_trellis_10_2(r1, base_end, hi0);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][1][0], a[m], b1.x, b1.y);
                    mma_m16n8k16<fp16>(sum[m][1][1], a[m], b1.z, b1.w);
                }

                if (ks == 0) {
                    r0 = nr0;
                    r1 = nr1;
                }
            }

            if (step + 1 < n_pairs) {
                if (has_pre) cp_async_wait<1>();
                else cp_async_wait<0>();
                __syncthreads();
                if (++cur_s == 3) cur_s = 0;
                if (++pre_s == 3) pre_s = 0;
            }
        }
    }

    // Handle a single trailing k16 tile when SplitK produces an odd partition length.
    if constexpr (SplitK) {
        if ((k16_count & 1) != 0) {
            if (n_pairs > 0) __syncthreads();
            const int kt = k16_last - 1;
            const int k_base = kt * 16;
            if ((tid & 3) < 2) {
                const int lc = (tid & 1) * 8;
                #pragma unroll
                for (int r_off = 0; r_off < BM; r_off += 32) {
                    const int r = r_off + load_r;
                    const int gr = block_m + r;
                    const bool valid = (gr < rows);
                    const fp16* gptr = x_rot + size_t(valid ? gr : 0) * inputs + k_base + lc;
                    cp_async_cg_16(&smem.a[0][r][lc], gptr, valid);
                }
            }
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            uint32_t a[MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int a_row = m * 16 + (lane & 15);
                const int a_col = (lane >> 4) * 8;
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &smem.a[0][a_row][a_col]);
            }
            const uint32_t* t0 = tr_n0 + size_t(kt) * k_stride_u32;
            const uint4 b0 = decode_trellis_10_2(load_trellis_10(t0, idx0, hi0, idx2), base_end, hi0);
            const uint4 b1 = decode_trellis_10_2(load_trellis_10(t0 + 40, idx0, hi0, idx2), base_end, hi0);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                mma_m16n8k16<fp16>(sum[m][0][0], a[m], b0.x, b0.y);
                mma_m16n8k16<fp16>(sum[m][0][1], a[m], b0.z, b0.w);
                mma_m16n8k16<fp16>(sum[m][1][0], a[m], b1.x, b1.y);
                mma_m16n8k16<fp16>(sum[m][1][1], a[m], b1.z, b1.w);
            }
        }
    }

    const int group = lane >> 2;
    const int col2 = (lane & 3) * 2;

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

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int cb = wid * 32 + n * 16 + col2;
                *reinterpret_cast<float2*>(&smem.c[group][cb])         = make_float2(sum[m][n][0][0], sum[m][n][0][1]);
                *reinterpret_cast<float2*>(&smem.c[group + 8][cb])     = make_float2(sum[m][n][0][2], sum[m][n][0][3]);
                *reinterpret_cast<float2*>(&smem.c[group][cb + 8])     = make_float2(sum[m][n][1][0], sum[m][n][1][1]);
                *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) = make_float2(sum[m][n][1][2], sum[m][n][1][3]);
            }
            __syncthreads();

            for (int r = wid; r < 16; r += 4) {
                const int global_r = block_m + m * 16 + r;
                if (global_r < rows) {
                    const float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
                    float v[4] = {p.x, p.y, p.z, p.w};
                    had128(v, lane);
                    Output* row_dst = dst + size_t(global_r) * stride + out_col;
                    // Match finish() by rounding the scale product before adding the residual.
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], __half2float(sv.v[i]));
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
            }
            if (m + 1 < MT) __syncthreads();
        }
    }
}

template<class Output>
inline void project_prefill_10_2(cudaStream_t stream, const Matrix& m, int total, int inputs, int stride,
                                 const fp16* x, Output* y, fp16* transformed, float* partial, bool residual) {
    const int n128 = m.outputs >> 7;
    const int full_sp = splits(chunk_rows, inputs, m.outputs);

    // When full chunk_rows chunks run without split-K (full_sp == 1), `partial` is unused and
    // is guaranteed to hold at least (chunk_rows * m.outputs + extra_partials) FP32 elements.
    // Reuse it to batch multiple full chunks in one launch for better L2 weight reuse and occupancy.
    int batch_cap = chunk_rows;
    if (full_sp == 1 && total >= 2 * chunk_rows) {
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
            sp = 1;
        } else {
            rows = std::min(total, chunk_rows);
            xbuf = transformed;
            sp = splits(rows, inputs, m.outputs);
        }

        transform_rowmajor_kernel<<<dim3(inputs >> 7, (rows + 3) >> 2), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), xbuf, inputs, rows);

        const int my = (rows + 63) >> 6;
        if (sp == 1) {
            prefill_10_2_kernel<false, Output><<<dim3(n128, my), 128, 0, stream>>>(
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, nullptr, rows, inputs, m.outputs, stride, residual);
        } else {
            prefill_10_2_kernel<true, Output><<<dim3(n128, my, sp), 128, 0, stream>>>(
                xbuf, m.trellis.as<uint32_t>(), m.svh.as<fp16>(),
                y, partial, rows, inputs, m.outputs, stride, residual);
            finish<Output, false><<<dim3(n128, rows), 32, 0, stream>>>(
                partial, m.svh.as<fp16>(), y, m.outputs, stride, sp, residual);
        }

        total -= rows;
        if (!total) break;
        x += size_t(rows) * inputs;
        y += size_t(rows) * stride;
    }
}

} // namespace prefill
