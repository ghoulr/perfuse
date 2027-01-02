#pragma once

namespace glm5 {
namespace moe {

constexpr int H = 4096, I = 2048, DenseI = 12288, E = 288, K = 8;
constexpr int Chunk = 4096;

__device__ __forceinline__ __half swiglu(float gate, float up) {
    gate = fminf(gate, 10.f);
    up = fminf(fmaxf(up, -10.f), 10.f);
    return __float2half((gate / (1.f + expf(-gate))) * up);
}

__global__ void activate(__half* gate, const __half* up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    gate[i] = swiglu(__half2float(gate[i]), __half2float(up[i]));
}

#if defined(__HIP_PLATFORM_AMD__)
// Reuse each input vector across experts and each router weight across rows.
// Keep the same 128-thread K partition and FP32 additions as moe_router_logits_kernel.
template<int M, int N>
__global__ void router_prefill(const __half* x, const __half* w, float* logits, int rows) {
    static_assert(E % N == 0 && M * N == 32);
    const int tid = threadIdx.x;
    const int t0 = blockIdx.y * M, e0 = blockIdx.x * N;
    const auto* inputs = reinterpret_cast<const uint4*>(x) + tid;
    const auto* weights = reinterpret_cast<const uint4*>(w) + tid;
    float sums[M][N] = {};
    #pragma unroll 1
    for (int k = 0; k < H / 8; k += 128) {
        uint4 a[M], b[N];
        #pragma unroll
        for (int m = 0; m < M; ++m) a[m] = inputs[min(t0 + m, rows - 1) * (H / 8) + k];
        #pragma unroll
        for (int n = 0; n < N; ++n) b[n] = weights[(e0 + n) * (H / 8) + k];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            #pragma unroll
            for (int n = 0; n < N; ++n) sums[m][n] += qwen4::moe_dot_vec8(a[m], b[n]);
        }
    }
    __shared__ float partial[4][M * N];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            const float s = warp_reduce_sum(sums[m][n]);
            if ((tid & 31) == 0) partial[tid >> 5][m * N + n] = s;
        }
    }
    __syncthreads();
    const int t = t0 + tid / N;
    if (tid < M * N && t < rows) {
        // Match the zero-padded final warp reduction, including signed zero.
        const float a = partial[0][tid] + 0.f, b = partial[1][tid] + 0.f;
        const float c = partial[2][tid] + 0.f, d = partial[3][tid] + 0.f;
        logits[t * E + e0 + tid % N] = (a + c) + (b + d);
    }
}
#endif

inline void launch_router(cudaStream_t stream, const __half* x, const __half* w, float* logits, int rows) {
#if defined(__HIP_PLATFORM_AMD__)
    if (rows > 8) {
        constexpr int M = 4, N = 8;
        router_prefill<M, N><<<dim3(E / N, (rows + M - 1) / M), 128, 0, stream>>>(x, w, logits, rows);
        return;
    }
#endif
    auto kernel = rows == 1 ? qwen4::moe_router_logits_kernel<1> : qwen4::moe_router_logits_kernel<8>;
    kernel<<<dim3(E, (rows + 7) / 8), 128, 0, stream>>>(x, w, logits, rows, H, E);
}

// One group in this checkpoint. The bias affects selection only.
__global__ void route(const float* logits, const float* bias, int* ids, float* weights) {
    const int lane = threadIdx.x;
    logits += blockIdx.x * E;
    float choices[E / 32];
    #pragma unroll
    for (int j = 0; j < E / 32; ++j) {
        const int e = j * 32 + lane;
        choices[j] = 1.f / (1.f + expf(-logits[e])) + bias[e];
    }
    int selected = 0;
    for (int k = 0; k < K; ++k) {
        int id = lane;
        float best = choices[0];
        #pragma unroll
        for (int j = 1; j < E / 32; ++j) {
            if (choices[j] > best) {
                best = choices[j];
                id = j * 32 + lane;
            }
        }
        qwen4::moe_warp_reduce_argmax(best, id);
        if (lane == k) selected = id;
        #pragma unroll
        for (int j = 0; j < E / 32; ++j)
            if (j * 32 + lane == id) choices[j] = -INFINITY;
    }
    const float score = lane < K ? 1.f / (1.f + expf(-logits[selected])) : 0.f;
    const float sum = warp_reduce_sum(score);
    if (lane < K) {
        const int i = blockIdx.x * K + lane;
        ids[i] = selected;
        weights[i] = score / (sum + 1e-20f) * 2.5f;
    }
}

__device__ __forceinline__ void rotate_down(exl3::Pack<float> gate, exl3::Pack<float> up,
                                            const __half* scale, __half* output, int lane) {
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        v[j] = __half2float(__hmul(swiglu(gate.v[j], up.v[j]), scale[j]));
    exl3::had128(v, lane);
    exl3::Pack<__half> result;
    #pragma unroll
    for (int j = 0; j < 4; ++j) result.v[j] = __float2half(v[j]);
    *reinterpret_cast<exl3::Pack<__half>*>(output) = result;
}

// Gather inputs in expert order when buckets are present.
template<bool Down>
__global__ void rotate(const __half* x, const float* gate, const float* up,
                       const int* ids, const int* sorted, const __half* const* scales, __half* output) {
    const int m = sorted ? sorted[blockIdx.y] : blockIdx.y;
    const int lane = threadIdx.x;
    const int col = blockIdx.x * 128;
    const __half* scale = scales[ids[m]] + col;
    if constexpr (!Down) {
        qwen4::moe_small_xform128(x + (m / K) * H + col, scale, output + blockIdx.y * H + col, lane);
    } else {
        const int off = m * I + col + lane * 4;
        const auto g = *reinterpret_cast<const exl3::Pack<float>*>(gate + off);
        const auto u = *reinterpret_cast<const exl3::Pack<float>*>(up + off);
        rotate_down(g, u, scale + lane * 4, output + blockIdx.y * I + col + lane * 4, lane);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
constexpr int DecodeRows = 8;

constexpr int SharedSplits = H / 128;

__global__ void finish_shared(const float* partial, const __half* sg, const __half* su, __half* dst) {
    const int lane = threadIdx.x;
    const int col = blockIdx.x * 128 + lane * 4;
    const int group = (blockIdx.x * gridDim.y + blockIdx.y) * SharedSplits * 128 + lane * 4;
    using Pack = exl3::Pack<__half>;
    auto project = [&](const float* p, const __half* scale) {
        float v[4] = {};
        exl3::reduce_ordered_f4<SharedSplits, false>(p + group, SharedSplits, v);
        Pack result;
        exl3::finish_column_group<true>(v, *reinterpret_cast<const Pack*>(scale + col), result.v, lane, false);
        return result;
    };
    auto gate = project(partial, sg);
    auto up = project(partial + gridDim.y * I * SharedSplits, su);
    #pragma unroll
    for (int i = 0; i < 4; ++i) gate.v[i] = swiglu(gate.v[i], up.v[i]);
    *reinterpret_cast<Pack*>(dst + blockIdx.y * I + col) = gate;
}

inline bool project_shared(cudaStream_t stream, const Linear& gate, const Linear& up, const __half* x,
                           __half* dst, int rows, const exl3::Workspace& scratch) {
    auto supported = [](const Linear& w) {
        if (w.outputs != I || w.quantized.size() != 1) return false;
        const auto& m = w.quantized.front();
        return !m.fitq.data && m.parts() == 1 && m.codebook == 2 && m.rate2 == 10;
    };
    if (rows > DecodeRows || !supported(gate) || !supported(up)) return false;
    static_assert(exl3::extra_partials >= 2 * DecodeRows * I * SharedSplits);
    const auto& g = gate.quantized.front();
    const auto& u = up.quantized.front();
    float* p = scratch.partial.as<float>();
    exl3::SplitPair pair{{g, p}, {u, p + rows * I * SharedSplits}};
    exl3::fused_splitk_product<10, false, 4, 1, 2, __half, 1, SharedSplits, true>
        <<<dim3(I / 128, 2, SharedSplits), 128, 0, stream>>>(x, pair, nullptr, nullptr, rows, H, I, I, false, nullptr);
    check_cuda(cudaGetLastError(), "GLM5 shared Gate/Up");
    finish_shared<<<dim3(I / 128, rows), 32, 0, stream>>>(p, g.svh.as<__half>(), u.svh.as<__half>(), dst);
    return true;
}

// Keep both input transforms independent, with gate and up in separate planes.
__global__ void rotate_decode(const __half* x, const int* ids, const __half* const* gate,
                               const __half* const* up, __half* output) {
    const int m = blockIdx.y, col = blockIdx.x * 128;
    const auto* scale = (blockIdx.z ? up : gate)[ids[m]];
    qwen4::moe_small_xform128(x + (m / K) * H + col, scale + col,
        output + (m + blockIdx.z * gridDim.y) * H + col, threadIdx.x);
}

// Two waves per K half, four adjacent trellis tiles per wave. For each extra
// routed row, reuse every decoded pair with an independent dot chain.
template<int Inputs, int Outputs, int R>
__device__ __forceinline__ void decode_rows(const __half* x, int m, uint32_t rest,
                                           const uint32_t* trellis, const __half* scales,
                                           float* output, float sums[][2][128], const __half* input) {
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int split = wave >> 1, col = blockIdx.x * 128;
    const int tile = col / 16 + (wave & 1) * 4;
    constexpr int stride = Outputs / 16 * 20;
    constexpr int steps = Inputs / 32;
    const uint32_t* w = trellis + split * steps * stride + tile * 20 + exl3::mul1_sub4_word<5>(lane);
    const Pair* a[R];
    int dst = m;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r) {
            const int other = __ffs(rest) - 1;
            rest &= rest - 1;
            input = x + other * Inputs;
            if (wave == r) dst = other;
        }
        a[r] = reinterpret_cast<const Pair*>(input + split * (Inputs / 2)) + (lane & 3);
    }

    float acc[R][4][2] = {};
    #pragma unroll 2
    for (int k = 0; k < steps; ++k) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            uint32_t windows[4];
            exl3::mul1_sub4_warp_windows<5>(w[k * stride + n * 20], lane, windows);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto bits = qwen4::moe_decode_pair_mul1_amd(windows[j], 3);
                const Pair b = __builtin_bit_cast(Pair, bits);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    auto& sum = acc[r][n][j / 2];
                    sum = __builtin_amdgcn_fdot2(a[r][k * 8 + (j & 1) * 4], b, sum, false);
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float v = acc[r][n][j];
                v += __shfl_xor(v, 1);
                v += __shfl_xor(v, 2);
                if ((lane & 3) == 0) sums[r][split][(wave & 1) * 64 + n * 16 + j * 8 + lane / 4] = v;
            }
        }
    }
    __syncthreads();
    if (wave < R) {
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sums[wave][0][lane * 4 + j] + sums[wave][1][lane * 4 + j];
        exl3::had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = col + lane * 4 + j;
            output[dst * Outputs + c] = v[j] * __half2float(scales[c]);
        }
    }
}

template<int Inputs, int Outputs, bool Grouped>
__global__ void decode(const __half* x, const int* ids, const uint32_t* const* trellis,
                       const __half* const* scales, float* output,
                       const uint32_t* const* up_trellis, const __half* const* up_scales) {
    const int m = blockIdx.y, count = gridDim.y, e = ids[m];
    uint32_t rest = 0;
    if constexpr (Grouped) {
        // One wave sees all routes. Only the first slot for each expert runs.
        const int lane = threadIdx.x & 31;
        const uint32_t mask = __ballot_sync(0xffffffffu, lane < count && ids[lane] == e);
        if (__ffs(mask) - 1 != m) return;
        rest = mask & (mask - 1);
    }
    if constexpr (Inputs == H) {
        if (blockIdx.z) {
            trellis = up_trellis;
            scales = up_scales;
            x += count * Inputs;
            output += count * Outputs;
        }
    }
    alignas(16) __shared__ __half input[Inputs];
    __shared__ float sums[Grouped ? 4 : 1][2][128];
    for (int i = threadIdx.x * 8; i < Inputs; i += 128 * 8)
        *reinterpret_cast<uint4*>(input + i) = *reinterpret_cast<const uint4*>(x + m * Inputs + i);
    __syncthreads();
    // Top-K selects an expert at most once per row.
    switch (__popc(rest)) {
    case 0: decode_rows<Inputs, Outputs, 1>(x, m, rest, trellis[e], scales[e], output, sums, input); break;
    case 1: decode_rows<Inputs, Outputs, 2>(x, m, rest, trellis[e], scales[e], output, sums, input); break;
    case 2: decode_rows<Inputs, Outputs, 3>(x, m, rest, trellis[e], scales[e], output, sums, input); break;
    case 3: decode_rows<Inputs, Outputs, 4>(x, m, rest, trellis[e], scales[e], output, sums, input); break;
    }
}

template<int Inputs, int Outputs>
inline void launch_decode(cudaStream_t stream, int count, const __half* x, const int* ids,
                          const qwen4::ExpertPtrTable& table, float* output,
                          const qwen4::ExpertPtrTable* up = nullptr) {
    static_assert(4 * K == 32);
    auto kernel = count > K && count <= 4 * K ? decode<Inputs, Outputs, true> : decode<Inputs, Outputs, false>;
    kernel<<<dim3(Outputs / 128, count, up ? 2 : 1), 128, 0, stream>>>(
        x, ids, table.trellis.as<const uint32_t*>(), table.svh.as<const __half*>(), output,
        up ? up->trellis.as<const uint32_t*>() : nullptr, up ? up->svh.as<const __half*>() : nullptr);
    check_cuda(cudaGetLastError(), "GLM5 routed EXL3 decode");
}

__global__ void rotate_gate_up(const __half* x, const int* ids, const int* sorted,
                               const __half* const* sg, const __half* const* su, __half* gate, __half* up) {
    const int m = sorted[blockIdx.y], e = ids[m], col = blockIdx.x * 128;
    x += (m / K) * H + col;
    const int off = blockIdx.y * H + col;
    qwen4::moe_small_xform128(x, sg[e] + col, gate + off, threadIdx.x);
    qwen4::moe_small_xform128(x, su[e] + col, up + off, threadIdx.x);
}

// Each half-wave decodes four pairs for the native WMMA B layout. The two
// preceding words are repeated at lanes 0 and 1 to cover cyclic windows.
__device__ __forceinline__ qwen4::amd_wmma::F16x16 prefill_fragment(uint32_t word, int lane) {
    // Each column spans four 20-bit groups. Take two groups per half-wave,
    // then reorder the pairs from group order to consecutive K coordinates.
    const int end = (lane & 7) * 80 + (lane >> 4) * 40 + ((lane >> 3) & 1) * 10 + 30;
    const int base = (end - 1) >> 5;
    const uint32_t a = __shfl(word, base), b = __shfl(word, base + 1), c = __shfl(word, base + 2);
    const uint32_t lo = __builtin_amdgcn_alignbit(b, c, -end & 31);
    const uint32_t hi = __builtin_amdgcn_alignbit(a, b, -end & 31);
    const uint32_t windows[4] = {__builtin_amdgcn_alignbit(hi, lo, 25), lo >> 5,
                                 __builtin_amdgcn_alignbit(hi, lo, 20), lo};
    uint32_t pairs[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t p = qwen4::moe_decode_pair_mul1_amd(windows[i], 3);
        const uint32_t q = __builtin_amdgcn_permlanex16(p, p, 0x76543210u, 0xfedcba98u, false, false);
        const int j = (i & 1) + (i >> 1) * 4;
        pairs[j] = lane < 16 ? p : q;
        pairs[j + 2] = lane < 16 ? q : p;
    }
    return __builtin_bit_cast(qwen4::amd_wmma::F16x16, pairs);
}

// Load sorted rows directly into WMMA registers. Keep the grouped kernel's
// separate FP32 addition after every K16 product.
__global__ void short_prefill(const __half* __restrict__ x, const int* sorted, const int* experts,
                              const int* starts, const int* counts, const int* tiles,
                              const uint32_t* const* trellis, const __half* const* scales,
                              float* __restrict__ output, int inputs, int outputs) {
    namespace wm = qwen4::amd_wmma;
    const int t = blockIdx.y;
    if (t >= tiles[0]) return;
    const int e = experts[t], start = starts[t], rows = counts[t];
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int col = blockIdx.x * 128;
    const int stride = outputs / 16 * 20;
    const uint32_t* w = trellis[e] + (col / 16 + wave) * 20 + (lane + 18) % 20;
    __shared__ alignas(16) float c[16][132];

    auto project = [&](auto size) __attribute__((always_inline)) {
        constexpr int R = decltype(size)::value;
        constexpr int M = R > 16 ? 2 : 1;
        constexpr int L = R < 16 ? R / 2 : 8;
        constexpr int Steps = R == 4 ? 4 : 2;
        wm::F32x8 acc[M] = {};
        #pragma unroll 1
        for (int k = 0; k < inputs / 16; k += Steps) {
            uint32_t words[Steps];
            #pragma unroll
            for (int s = 0; s < Steps; ++s) words[s] = w[(k + s) * stride];
            #pragma unroll
            for (int s = 0; s < Steps; ++s) {
                const auto b = prefill_fragment(words[s], lane);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const int r = min(m * 16 + (lane & 15), rows - 1);
                    const auto a = wm::load_f16_32b(x + (start + r) * inputs + (k + s) * 16);
                    const auto sum = wm::mma_exact(a, b, acc[m]);
                    #pragma unroll
                    for (int j = 0; j < L; ++j) acc[m][j] = sum[j];
                }
            }
        }
        const int out = col + lane * 4;
        const auto sv = *reinterpret_cast<const exl3::Pack<__half>*>(scales[e] + out);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            if (m) __syncthreads();
            #pragma unroll
            for (int j = 0; j < L; ++j)
                c[wm::acc_row(lane, j)][wave * 16 + wm::acc_col(lane)] = acc[m][j];
            __syncthreads();
            qwen4::moe_down_epilogue_had128<8>(c, sorted, output, sv, start + m * 16,
                min(16, rows - m * 16), outputs, out, wave, lane);
        }
    };
    // Each lane owns alternating rows. Four rows need just two accumulators.
    if (rows <= 4) project(std::integral_constant<int, 4>{});
    else if (rows <= 16) project(std::integral_constant<int, 16>{});
    else project(std::integral_constant<int, 32>{});
}

// Join adjacent 32-row buckets from the same expert. Each wave computes
// 16 columns, reusing its decoded weights across up to 64 routed rows.
template<bool Up>
__global__ void prefill(const __half* x, const int* sorted, const int* experts,
                        const int* starts, const int* tiles, const int* counts, const int* ends,
                        const uint32_t* const* trellis, const __half* const* scales,
                        float* output, int inputs, int outputs, const __half* const* down, __half* rotated) {
    namespace wm = qwen4::amd_wmma;
    static_assert(qwen4::MOE_GROUPED_BM == 32);
    const int tile = blockIdx.y;
    if (tile >= tiles[0]) return;
    const int e = experts[tile], start = starts[tile];
    // After scatter, the cursor points just past the last row of this expert.
    if ((start - (ends[e] - counts[e])) & 32) return;
    const int rows = min(64, ends[e] - start);
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int col = blockIdx.x * 128;
    const int stride = outputs / 16 * 20;
    const uint32_t* w = trellis[e] + (col / 16 + wave) * 20 + (lane + 18) % 20;
    __shared__ alignas(16) union {
        __half a[2][64][40];
        float c[16][132];
    } smem;
    wm::F32x8 acc[4] = {};
    const int r = threadIdx.x >> 2, off = (threadIdx.x & 3) * 8;
    #pragma unroll 1
    for (int k = 0; k < inputs; k += 32) {
        // Alternate LDS buffers so the next write can overlap the current reads.
        const int stage = (k / 32) & 1;
        uint32_t words[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) words[s] = w[(k / 16 + s) * stride];
        *reinterpret_cast<uint4*>(&smem.a[stage][r][off]) = r < rows
            ? *reinterpret_cast<const uint4*>(x + (start + r) * inputs + k + off)
            : make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const auto b = prefill_fragment(words[s], lane);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m * 16 < rows) {
                    const auto a = wm::load_f16_32b(&smem.a[stage][m * 16 + (lane & 15)][s * 16]);
                    acc[m] = wm::mma_fused(a, b, acc[m]);
                }
            }
        }
    }
    __syncthreads();
    const int out_col = col + lane * 4;
    const auto sv = *reinterpret_cast<const exl3::Pack<__half>*>(scales[e] + out_col);
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m * 16 >= rows) break;
        if (m) __syncthreads();
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            smem.c[wm::acc_row(lane, j)][wave * 16 + wm::acc_col(lane)] = acc[m][j];
        __syncthreads();
        const int base = start + m * 16, valid = min(16, rows - m * 16);
        if constexpr (Up) {
            for (int i = wave; i < valid; i += 8) {
                const int row = base + i;
                const auto gate = *reinterpret_cast<const exl3::Pack<float>*>(output + sorted[row] * I + out_col);
                auto up = *reinterpret_cast<const exl3::Pack<float>*>(&smem.c[i][lane * 4]);
                exl3::had128(up.v, lane);
                #pragma unroll
                for (int j = 0; j < 4; ++j) up.v[j] *= __half2float(sv.v[j]);
                rotate_down(gate, up, down[e] + out_col, rotated + row * I + out_col, lane);
            }
        } else {
            qwen4::moe_down_epilogue_had128<8>(smem.c, sorted, output, sv, base,
                valid, outputs, out_col, wave, lane);
        }
    }
}

template<bool Up = false>
inline void launch_prefill(cudaStream_t stream, const __half* x, const qwen4::MoeGroupedScratch& g,
                           const qwen4::ExpertPtrTable& table, float* y, int count, int inputs, int outputs,
                           const __half* const* down = nullptr, __half* rotated = nullptr) {
    prefill<Up><<<dim3(outputs / 128, qwen4::moe_grouped_max_tiles(count, E)), 256, 0, stream>>>(
        x, g.sorted_m.as<int>(), g.tile_expert.as<int>(), g.tile_start.as<int>(), g.num_tiles.as<int>(),
        g.exp_counts.as<int>(), g.exp_cursor.as<int>(), table.trellis.as<const uint32_t*>(),
        table.svh.as<const __half*>(), y, inputs, outputs, down, rotated);
    check_cuda(cudaGetLastError(), "GLM5 grouped EXL3 prefill");
}
#endif

__global__ void merge(const float* routed, const float* weights, __half* y) {
    const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = 0.f;
    #pragma unroll
    for (int k = 0; k < K; ++k) sum += weights[t * K + k] * routed[(t * K + k) * H + c];
    y[t * H + c] = __float2half(sum + __half2float(y[t * H + c]));
}

struct Experts {
    std::vector<exl3::Matrix> matrices;
    qwen4::ExpertPtrTable table;

    template<class S>
    void load(S& st, const std::string& p, const char* name, int inputs, int outputs) {
        matrices.reserve(E);
        for (int e = 0; e < E; ++e) {
            const auto key = p + "experts." + std::to_string(e) + "." + name;
            Linear w = st.load_linear(inputs, {{key, outputs}});
            if (w.quantized.size() != 1 || w.quantized[0].rate2 != 5 || w.quantized[0].codebook != 2)
                throw std::runtime_error("Expected EXL3 mul1 2.5 bpw expert: " + key);
            matrices.push_back(std::move(w.quantized[0]));
        }
        qwen4::ExpertPtrTable unused;
        qwen4::Engine::build_ptr_table(matrices, table, unused, nullptr, st.stream, false);
    }

    template<bool Down>
    void project(cudaStream_t stream, const __half* x, const int* ids, const qwen4::MoeGroupedScratch* groups,
                 int count, __half* rotated, float* projections, float* dst) const {
        constexpr int inputs = Down ? I : H, outputs = Down ? H : I;
        rotate<Down><<<dim3(inputs / 128, count), 32, 0, stream>>>(
            x, projections, projections + count * I, ids, groups ? groups->sorted_m.as<int>() : nullptr,
            table.suh.as<const __half*>(), rotated);
        check_cuda(cudaGetLastError(), "GLM5 expert input transform");
#if defined(__HIP_PLATFORM_AMD__)
        if (!groups) {
            launch_decode<inputs, outputs>(stream, count, rotated, ids, table, dst);
            return;
        }
        short_prefill<<<dim3(outputs / 128, qwen4::moe_grouped_max_tiles(count, E)), 256, 0, stream>>>(
            rotated, groups->sorted_m.as<int>(), groups->tile_expert.as<int>(), groups->tile_start.as<int>(),
            groups->tile_count.as<int>(), groups->num_tiles.as<int>(), table.trellis.as<const uint32_t*>(),
            table.svh.as<const __half*>(), dst, inputs, outputs);
        check_cuda(cudaGetLastError(), "GLM5 short grouped EXL3 prefill");
#else
        qwen4::launch_moe_grouped_down_slice(stream, rotated, *groups, table, dst,
            qwen4::moe_grouped_max_tiles(count, E), inputs, outputs, 0, outputs);
#endif
    }
};

} // namespace moe

struct FfnScratch {
    DeviceBuf input, projected, logits, ids, weights;
    qwen4::MoeGroupedScratch groups;

    void ensure(int rows) {
        const int n = std::min(rows, moe::Chunk);
        const int count = n * moe::K;
        int inputs = count;
#if defined(__HIP_PLATFORM_AMD__)
        if (n <= moe::DecodeRows) inputs *= 2;
#endif
        input.ensure(inputs * moe::H * sizeof(__half));
        projected.ensure(count * moe::H * sizeof(float));
        logits.ensure(n * moe::E * sizeof(float));
        ids.ensure(count * sizeof(int));
        weights.ensure(count * sizeof(float));
        groups.ensure(moe::E, count);
    }
};

struct Ffn {
    Linear gate, up, down;
    DeviceBuf router, bias;
    moe::Experts routed_gate, routed_up, routed_down;

    template<class S>
    void load(S& st, const std::string& p, int layer) {
        using namespace moe;
        const auto mlp = p + "mlp.";
        const int width = layer < 3 ? DenseI : I;
        const auto prefix = layer < 3 ? mlp : mlp + "shared_experts.";
        gate = st.load_linear(H, {{prefix + "gate_proj", width}});
        up = st.load_linear(H, {{prefix + "up_proj", width}});
        down = st.load_linear(width, {{prefix + "down_proj", H}});
        if (layer < 3) return;
        router = st.take_weight(mlp + "gate.weight", {E, H}, 1);
        bias = st.take_weight(mlp + "gate.e_score_correction_bias", {E}, 2);
        routed_gate.load(st, mlp, "gate_proj", H, I);
        routed_up.load(st, mlp, "up_proj", H, I);
        routed_down.load(st, mlp, "down_proj", I, H);
    }

    void experts(cudaStream_t stream, FfnScratch& ws, const __half* x, __half* y, int rows) const {
        using namespace moe;
        auto* logits = ws.logits.as<float>();
        auto* ids = ws.ids.as<int>();
        auto* weights = ws.weights.as<float>();
        auto* rotated = ws.input.as<__half>();
        auto* out = ws.projected.as<float>();
        const int count = rows * K;
        launch_router(stream, x, router.as<__half>(), logits, rows);
        check_cuda(cudaGetLastError(), "GLM5 router logits");
        route<<<rows, 32, 0, stream>>>(logits, bias.as<float>(), ids, weights);
        check_cuda(cudaGetLastError(), "GLM5 router top-k");

        auto* groups = &ws.groups;
#if defined(__HIP_PLATFORM_AMD__)
        if (rows <= DecodeRows) groups = nullptr;
#endif
        if (groups) qwen4::launch_moe_buckets(stream, *groups, ids, count, 0, E);
        static_assert(2 * I == H);
#if defined(__HIP_PLATFORM_AMD__)
        if (!groups) {
            const auto& g = routed_gate.table;
            const auto& u = routed_up.table;
            rotate_decode<<<dim3(H / 128, count, 2), 32, 0, stream>>>(
                x, ids, g.suh.as<const __half*>(), u.suh.as<const __half*>(), rotated);
            check_cuda(cudaGetLastError(), "GLM5 gate/up input transform");
            launch_decode<H, I>(stream, count, rotated, ids, g, out, &u);
            routed_down.project<true>(stream, x, ids, nullptr, count, rotated, out, out);
        } else if (rows >= E) {
            // Stage Up in the unused half of the projection buffer. Its epilogue
            // writes the rotated Down input directly into the old Gate input.
            auto* up_input = reinterpret_cast<__half*>(out + count * I);
            rotate_gate_up<<<dim3(H / 128, count), 32, 0, stream>>>(
                x, ids, groups->sorted_m.as<int>(), routed_gate.table.suh.as<const __half*>(),
                routed_up.table.suh.as<const __half*>(), rotated, up_input);
            check_cuda(cudaGetLastError(), "GLM5 expert Gate/Up transform");
            launch_prefill(stream, rotated, *groups, routed_gate.table, out, count, H, I);
            launch_prefill<true>(stream, up_input, *groups, routed_up.table, out, count, H, I,
                routed_down.table.suh.as<const __half*>(), rotated);
            launch_prefill(stream, rotated, *groups, routed_down.table, out, count, I, H);
        } else
#endif
        {
            routed_gate.project<false>(stream, x, ids, groups, count, rotated, out, out);
            routed_up.project<false>(stream, x, ids, groups, count, rotated, out, out + count * I);
            routed_down.project<true>(stream, x, ids, groups, count, rotated, out, out);
        }
        merge<<<dim3(H / 256, rows), 256, 0, stream>>>(out, weights, y);
        check_cuda(cudaGetLastError(), "GLM5 expert merge");
    }

    template<class S>
    void forward(S& st, const __half* x, __half* y, int rows, int, int) {
        FfnScratch& ws = st.glm.ffn_scratch;
        ws.ensure(rows);
        for (int offset = 0; offset < rows; offset += moe::Chunk) {
            const int n = std::min(rows - offset, moe::Chunk);
            const auto* src = x + size_t(offset) * moe::H;
            auto* dst = y + size_t(offset) * moe::H;
            auto* g = ws.input.as<__half>();
            auto* u = g + n * gate.outputs;
            static_assert(2 * moe::DenseI <= moe::K * moe::H);
#if defined(__HIP_PLATFORM_AMD__)
            if (!moe::project_shared(st.stream, gate, up, src, g, n, st.exl_scratch))
#endif
            {
                st.glm_linear(gate, src, g, n);
                st.glm_linear(up, src, u, n);
                moe::activate<<<n * gate.outputs / 256, 256, 0, st.stream>>>(g, u);
            }
            check_cuda(cudaGetLastError(), "GLM5 clamped SwiGLU");
            st.glm_linear(down, g, dst, n);
            if (router.ptr) experts(st.stream, ws, src, dst, n);
        }
    }
};

} // namespace glm5
