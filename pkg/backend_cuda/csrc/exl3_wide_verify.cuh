#pragma once

// Multi-row verification (up to 32 rows) must use the same split boundaries,
// warp sums and rounding as eight-row decode. Ordinary prefill uses another order.
namespace wide_verify {

constexpr int ROWS = 32;
using prefill::ldmatrix_x4;
using prefill::swizzle_a64;

__device__ __forceinline__ void copy_trellis(void* dst, const uint32_t* src) {
#if defined(__HIP_PLATFORM_AMD__)
    qwen4::cp_async_cg_16(dst, src);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(addr), "l"(src));
#else
    (void)dst; (void)src;
    __trap();
#endif
}

// Four warps process up to MaxRows (16 or 32) x 128 outputs, overlapping the next
// 64 input columns with the current multiply. The vocabulary head has a single
// partition, so it can reuse the staging buffer for the output transform.
template<int Rate, int Splits, int MaxRows, class Out>
__global__ __launch_bounds__(128, 4)
void project_large(const fp16* __restrict__ rotated, const uint32_t* __restrict__ trellis,
                   const fp16* __restrict__ svh, Out* __restrict__ dst,
                   float* __restrict__ partial, int rows, int inputs, int outputs) {
    static_assert(MaxRows == 16 || MaxRows == 32);
    constexpr int MT = MaxRows / 16;
    constexpr int STEP = 4 * Rate;
    constexpr int WORDS = 8 * STEP;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int first = blockIdx.z * (inputs / Splits / 16);
    const int steps = inputs / Splits / 64;
    const int stride = (outputs / 16) * STEP;
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int PIPE_STAGES = 1;
#else
    constexpr int PIPE_STAGES = 2;
#endif
    alignas(16) __shared__ union {
        struct {
            fp16 a[PIPE_STAGES][MaxRows][64];
            uint32_t tr[PIPE_STAGES][4][WORDS];
        } pipe;
        float c[Splits == 1 ? MaxRows : 1][136];
    } smem;

    auto load = [&](int stage, int kt) __attribute__((always_inline)) {
        #pragma unroll
        for (int r = tid >> 3; r < MaxRows; r += 16) {
            const int src_r = r < rows ? r : (rows - 1);
            prefill::cp_async_cg_16(&smem.pipe.a[stage][r][swizzle_a64(r, tid & 7)],
                                    rotated + size_t(src_r) * inputs + kt * 16 + (tid & 7) * 8,
                                    r < rows);
        }
        const auto* tr = trellis + size_t(kt) * stride + blockIdx.x * WORDS;
        #pragma unroll
        for (int i = tid; i < WORDS; i += 128) {
            const int k = i / (WORDS / 4);
            const int col = i * 4 - k * WORDS;
            copy_trellis(&smem.pipe.tr[stage][k][col], tr + k * stride + col);
        }
        prefill::cp_async_commit();
    };

#if defined(__HIP_PLATFORM_AMD__)
    qwen4::amd_wmma::F32x8 sum_w[MT][2] = {};
    const int r16 = lane & 15;
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        load(0, first + step * 4);
        __syncthreads();
        #pragma unroll 1
        for (int k = 0; k < 4; ++k) {
            qwen4::amd_wmma::F16x16 a_frag[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r = m * 16 + r16;
                a_frag[m] = qwen4::amd_wmma::load_f16(
                    &smem.pipe.a[0][r][swizzle_a64(r, k * 2)],
                    &smem.pipe.a[0][r][swizzle_a64(r, k * 2 + 1)]);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const auto* tr = &smem.pipe.tr[0][k][(warp * 2 + n) * STEP];
                uint32_t b[4];
                decode_mul1_dense_smem<Rate>(tr, lane, b);
                const qwen4::amd_wmma::F16x16 bf =
                    qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    sum_w[m][n] = qwen4::amd_wmma::mma_exact(a_frag[m], bf, sum_w[m][n]);
                }
            }
        }
        if (step + 1 < steps) {
            __syncthreads();
        }
    }

    if constexpr (Splits == 1) __syncthreads();
    const int col_off = qwen4::amd_wmma::acc_col(lane);
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int c = (warp * 2 + n) * 16 + col_off;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = m * 16 + qwen4::amd_wmma::acc_row(lane, i);
                if (r >= rows) continue;
                if constexpr (Splits == 1) {
                    smem.c[r][c] = sum_w[m][n][i];
                } else {
                    const size_t off = ((size_t(blockIdx.x) * rows + r) * Splits + blockIdx.z) * 128 + c;
                    __stcg(partial + off, 0.0f + sum_w[m][n][i]);
                }
            }
        }
    }
#else
    float sum[MT][2][2][4] = {};
    load(0, first);
    prefill::cp_async_wait<0>();
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < steps; ++step) {
        const int cur = step & 1;
        if (step + 1 < steps) load(cur ^ 1, first + (step + 1) * 4);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t a[MT][4];
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int r = m * 16 + (lane & 15);
                const int col = swizzle_a64(r, k * 2 + (lane >> 4));
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], &smem.pipe.a[cur][r][col]);
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const auto* tr = &smem.pipe.tr[cur][k][(warp * 2 + n) * STEP];
                uint32_t b[4];
                decode_mul1_dense_smem<Rate>(tr, lane, b);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    mma_m16n8k16<fp16>(sum[m][n][0], a[m], b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[m][n][1], a[m], b[2], b[3]);
                }
            }
        }
        if (step + 1 < steps) {
            prefill::cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (Splits == 1) __syncthreads();
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int r = m * 16 + (lane >> 2) + h * 8;
                    if (r >= rows) continue;
                    const int c = (warp * 2 + n) * 16 + (lane & 3) * 2 + j * 8;
                    const auto& s = sum[m][n][j];
                    if constexpr (Splits == 1) {
                        *reinterpret_cast<float2*>(&smem.c[r][c]) = make_float2(s[h * 2], s[h * 2 + 1]);
                    } else {
                        const size_t off = ((size_t(blockIdx.x) * rows + r) * Splits + blockIdx.z) * 128 + c;
                        __stcg(reinterpret_cast<float2*>(partial + off),
                               make_float2(0.0f + s[h * 2], 0.0f + s[h * 2 + 1]));
                    }
                }
            }
        }
    }
#endif
    if constexpr (Splits == 1) {
        __syncthreads();
        const int col = blockIdx.x * 128 + lane * 4;
        const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + col);
        for (int r = warp; r < rows; r += 4) {
            const auto p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            finish_column_group(v, w, dst + size_t(r) * outputs + col, lane, false);
        }
    }
}

// Small projections assign four warps to consecutive pairs of K16 tiles
// in each K128 partition. Warp group zero sums the four results in order.
template<int Rate, int Splits, int MaxRows, class Product = SplitProduct>
__global__ __launch_bounds__(256, 3)
void project_small(const fp16* __restrict__ x, Product product,
                   int rows, int outputs) {
    static_assert(MaxRows == 16 || MaxRows == 32);
    const auto prod = product.select();
    const fp16* __restrict__ suh = prod.suh;
    const uint32_t* __restrict__ trellis = prod.trellis;
    float* __restrict__ partial = prod.partial;
    constexpr int MT = MaxRows / 16;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wn = warp & 1;
    const int wk = warp >> 1;
    const int tile = blockIdx.x * 2 + wn;
    const int k = blockIdx.z;
    alignas(16) __shared__ union {
        fp16 x[MaxRows][128];
        float c[3][MaxRows][40];
    } smem;

    RawWords3 raw[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int kt = k * 8 + wk * 2 + j;
        raw[j] = load_raw3<Rate>(trellis + (kt * (outputs / 16) + tile) * (4 * Rate), lane);
    }
    const int offset = k * 128 + lane * 4;
    const auto scale = *reinterpret_cast<const Pack<fp16>*>(suh + offset);
    for (int r = warp; r < MaxRows; r += 8) {
        Pack<fp16> a{};
        if (r < rows) {
            a = *reinterpret_cast<const Pack<fp16>*>(x + size_t(r) * (128 * Splits) + offset);
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = __half2float(__hmul(a.v[j], scale.v[j]));
            had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) a.v[j] = fp16(v[j]);
        }
        const int col = swizzle_a64(r, lane >> 1) + (lane & 1) * 4;
        *reinterpret_cast<Pack<fp16>*>(&smem.x[r][col]) = a;
    }
    __syncthreads();

#if defined(__HIP_PLATFORM_AMD__)
    qwen4::amd_wmma::F32x8 sum_w[MT] = {};
    const int r16 = lane & 15;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t b[4];
        decode_raw3<Rate>(raw[j], lane, b);
        const qwen4::amd_wmma::F16x16 b_frag =
            qwen4::amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r = m * 16 + r16;
            const qwen4::amd_wmma::F16x16 a_frag = qwen4::amd_wmma::load_f16(
                &smem.x[r][swizzle_a64(r, wk * 4 + j * 2)],
                &smem.x[r][swizzle_a64(r, wk * 4 + j * 2 + 1)]);
            sum_w[m] = qwen4::amd_wmma::mma_exact(a_frag, b_frag, sum_w[m]);
        }
    }
    __syncthreads();
    const int c = wn * 16 + qwen4::amd_wmma::acc_col(lane);
    if (wk) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = m * 16 + qwen4::amd_wmma::acc_row(lane, i);
                if (r < rows) smem.c[wk - 1][r][c] = sum_w[m][i];
            }
        }
    }
    __syncthreads();
    if (!wk) {
        const int col = blockIdx.x * 32 + c;
        const int g128 = col >> 7;
        const int local = col & 127;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = m * 16 + qwen4::amd_wmma::acc_row(lane, i);
                if (r >= rows) continue;
                float v = 0.0f + sum_w[m][i];
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    v += smem.c[w][r][c];
                }
                const size_t off = ((size_t(g128) * rows + r) * Splits + k) * 128 + local;
                __stcg(partial + off, v);
            }
        }
    }
#else
    float sum[MT][2][4] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint32_t b[4];
        decode_raw3<Rate>(raw[j], lane, b);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            uint32_t a[4];
            const int r = m * 16 + (lane & 15);
            const int col = swizzle_a64(r, wk * 4 + j * 2 + (lane >> 4));
            ldmatrix_x4(a[0], a[1], a[2], a[3], &smem.x[r][col]);
            mma_m16n8k16<fp16>(sum[m][0], a, b[0], b[1]);
            mma_m16n8k16<fp16>(sum[m][1], a, b[2], b[3]);
        }
    }
    __syncthreads();
    auto store_fragments = [&] {
        #pragma unroll
        for (int i = 0; i < MT * 4; ++i) {
            const int m = i >> 2, j = (i >> 1) & 1, h = i & 1;
            const int r = m * 16 + (lane >> 2) + h * 8;
            if (r >= rows) continue;
            const int c = wn * 16 + (lane & 3) * 2 + j * 8;
            float2 v = make_float2(sum[m][j][2 * h], sum[m][j][2 * h + 1]);
            if (wk) {
                *reinterpret_cast<float2*>(&smem.c[wk - 1][r][c]) = v;
            } else {
                v.x += 0.0f;
                v.y += 0.0f;
                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    const auto p = *reinterpret_cast<const float2*>(&smem.c[w][r][c]);
                    v.x += p.x;
                    v.y += p.y;
                }
                const int col = blockIdx.x * 32 + c;
                const size_t off = ((size_t(col / 128) * rows + r) * Splits + k) * 128 + col % 128;
                __stcg(reinterpret_cast<float2*>(partial + off), v);
            }
        }
    };
    if (wk) store_fragments();
    __syncthreads();
    if (!wk) store_fragments();
#endif
}

template<int Rate, int Splits, bool Small, int MaxRows, class Out>
inline void project_exact_block(cudaStream_t stream, const Matrix& m, int rows, int inputs,
                                const fp16* x, Out* y, const Workspace& ws) {
    const int n128 = m.outputs / 128;
    auto* partial = ws.partial.as<float>();
    if constexpr (Small) {
        project_small<Rate, Splits, MaxRows><<<dim3(m.outputs / 32, 1, Splits), 256, 0, stream>>>(
            x, SplitProduct{m, partial}, rows, m.outputs);
    } else {
        auto* rotated = ws.input.as<fp16>();
        prefill::transform_rowmajor_kernel<<<dim3(inputs / 128, (rows + 3) / 4), 128, 0, stream>>>(
            x, m.suh.as<fp16>(), rotated, inputs, rows);
        project_large<Rate, Splits, MaxRows><<<dim3(n128, 1, Splits), 128, 0, stream>>>(
            rotated, m.trellis.as<uint32_t>(), m.svh.as<fp16>(), y, partial, rows, inputs, m.outputs);
    }
    if constexpr (Splits > 1) {
        finish_splitk<Splits><<<dim3(n128, rows), 32, 0, stream>>>(partial, m.svh.as<fp16>(), y, m.outputs, false);
    }
}

template<int Rate, int Splits, bool Small, class Out>
inline void project_exact(cudaStream_t stream, const Matrix& m, int rows, int inputs,
                          const fp16* x, Out* y, const Workspace& ws) {
    if (rows <= 16) {
        project_exact_block<Rate, Splits, Small, 16>(stream, m, rows, inputs, x, y, ws);
    } else {
        project_exact_block<Rate, Splits, Small, 32>(stream, m, rows, inputs, x, y, ws);
    }
}

template<int Rate>
inline void project_pair_512(cudaStream_t stream, const Matrix& a, const Matrix& b,
                             int rows, const fp16* x, float* partial) {
    SplitPair pair{{a, partial}, {b, partial + size_t(rows) * 512 * 16}};
    auto kernel = rows <= 16 ? project_small<Rate, 16, 16, SplitPair>
                             : project_small<Rate, 16, 32, SplitPair>;
    kernel<<<dim3(16, 2, 16), 256, 0, stream>>>(x, pair, rows, 512);
}

inline void project_4096_2048_partial(cudaStream_t stream, const Matrix& m, int rows,
                                      const fp16* x, const Workspace& ws) {
    auto* rotated = ws.input.as<fp16>();
    auto* partial = ws.partial.as<float>();
    prefill::transform_rowmajor_kernel<<<dim3(4096 / 128, (rows + 3) / 4), 128, 0, stream>>>(
        x, m.suh.as<fp16>(), rotated, 4096, rows);
    dispatch_mul1_dense(m.rate2, [&](auto rate_tag) {
        constexpr int Rate = decltype(rate_tag)::value;
        auto kernel = rows <= 16 ? project_large<Rate, 32, 16, float>
                                 : project_large<Rate, 32, 32, float>;
        kernel<<<dim3(16, 1, 32), 128, 0, stream>>>(
            rotated, m.trellis.as<uint32_t>(), m.svh.as<fp16>(), nullptr, partial, rows, 4096, 2048);
    });
}

} // namespace wide_verify

template<class Out>
inline void project_wide_exact(cudaStream_t stream, const Matrix& m, int rows, int inputs,
                               const fp16* x, Out* y, const Workspace& ws) {
    if (m.fitq.data) {
        if (m.fitq.inputs != inputs || m.fitq.outputs != m.outputs) {
            throw std::runtime_error("FITQ wide projection dimension mismatch");
        }
        fitq::project(stream, m.fitq, rows, m.outputs, x, y,
                      ws.input.ptr, ws.input.bytes, false,
                      ws.partial.ptr, ws.partial.bytes);
        return;
    }
    using wide_verify::project_exact;
    static_assert(extra_partials >= wide_verify::ROWS * 65536);
    auto dispatch_one = [&](int n, const fp16* src, Out* dst) -> bool {
        if (m.rate2 == 8) {
            if (inputs == 2048 && m.outputs >= 128 * kMaxCounterGroups && m.outputs % 128 == 0) {
                project_exact<8, 1, false>(stream, m, n, inputs, src, dst, ws);
                return true;
            }
            if (inputs == 4096 && m.outputs == 2048) {
                project_exact<8, 32, false>(stream, m, n, inputs, src, dst, ws);
                return true;
            }
            if (inputs == 2048 && m.outputs == 640) {
                project_exact<8, 32, false>(stream, m, n, inputs, src, dst, ws);
                return true;
            }
            if (inputs == 2048 && (m.outputs == 8192 || m.outputs == 4096)) {
                // Both split geometries need 131072 partial floats per row.
                const int chunk = size_t(n) * 131072 * sizeof(float) <= ws.partial.bytes ? n : 16;
                for (int i = 0; i < n; i += chunk) {
                    const int cur = std::min(n - i, chunk);
                    const auto* s = src + size_t(i) * inputs;
                    auto* d = dst + size_t(i) * m.outputs;
                    if (m.outputs == 8192) project_exact<8, 16, false>(stream, m, cur, inputs, s, d, ws);
                    else project_exact<8, 32, false>(stream, m, cur, inputs, s, d, ws);
                }
                return true;
            }
            return false;
        }
        auto dispatch = [&](auto rate_tag) -> bool {
            constexpr int Rate = decltype(rate_tag)::value;
            if (inputs == 2048 && m.outputs == 8192) { project_exact<Rate, 8, false>(stream, m, n, inputs, src, dst, ws); return true; }
            if (inputs == 2048 && m.outputs == 4096) { project_exact<Rate, 16, false>(stream, m, n, inputs, src, dst, ws); return true; }
            if (inputs == 4096 && m.outputs == 2048) { project_exact<Rate, 32, false>(stream, m, n, inputs, src, dst, ws); return true; }
            if (inputs == 512 && m.outputs == 2048)  { project_exact<Rate, 4, true>(stream, m, n, inputs, src, dst, ws); return true; }
            if (inputs == 2048 && m.outputs == 640)  { project_exact<Rate, 16, true>(stream, m, n, inputs, src, dst, ws); return true; }
            if (inputs == 2048 && m.outputs >= 128 * kMaxCounterGroups && m.outputs % 128 == 0) {
                project_exact<Rate, 1, false>(stream, m, n, inputs, src, dst, ws);
                return true;
            }
            return false;
        };
        return m.rate2 == 10 ? dispatch(std::integral_constant<int, 10>{})
                             : dispatch(std::integral_constant<int, 12>{});
    };
    static_assert(wide_verify::ROWS % 8 == 0);
    const bool eligible = rows > 8 && m.parts() == 1 && m.codebook == 2 && is_mul1_dense(m.rate2);
    for (int i = 0; i < rows; i += wide_verify::ROWS) {
        const int n = std::min(rows - i, wide_verify::ROWS);
        const auto* src = x + size_t(i) * inputs;
        auto* dst = y + size_t(i) * m.outputs;
        if (eligible && n > 8 && dispatch_one(n, src, dst)) continue;
        for (int j = 0; j < n; j += 8) {
            project(stream, m, std::min(n - j, 8), inputs, m.outputs,
                    src + size_t(j) * inputs, dst + size_t(j) * m.outputs, ws, false);
        }
    }
}
