#pragma once

namespace glm5 {
namespace moe {

constexpr int H = 4096, I = 2048, DenseI = 12288, E = 288, K = 8;
constexpr int Chunk = 2048;

__device__ __forceinline__ __half swiglu(float gate, float up) {
    gate = fminf(gate, 10.f);
    up = fminf(fmaxf(up, -10.f), 10.f);
    return __float2half((gate / (1.f + expf(-gate))) * up);
}

__global__ void activate(__half* gate, const __half* up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    gate[i] = swiglu(__half2float(gate[i]), __half2float(up[i]));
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

// Inputs are gathered in expert order. Projections always scatter back to route order.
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
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            v[j] = __half2float(__hmul(swiglu(g.v[j], u.v[j]), scale[lane * 4 + j]));
        exl3::had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) output[blockIdx.y * I + col + lane * 4 + j] = __float2half(v[j]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// One wave consumes two adjacent trellis tiles. For decode each group of four
// lanes accumulates two output channels directly, avoiding a mostly empty WMMA.
template<int Inputs, int Outputs>
__global__ void decode(const __half* x, const int* ids, const uint32_t* const* trellis,
                       const __half* const* scales, float* output) {
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int split = wave >> 2, col = blockIdx.x * 128;
    const int m = blockIdx.y, e = ids[m];
    const int tile = col / 16 + (wave & 3) * 2;
    constexpr int stride = Outputs / 16 * 20;
    constexpr int steps = Inputs / 32;
    const uint32_t* w = trellis[e] + split * steps * stride + tile * 20 + exl3::mul1_sub4_word<5>(lane);
    alignas(16) __shared__ __half input[Inputs];
    __shared__ float sums[2][128];
    for (int i = threadIdx.x * 8; i < Inputs; i += 256 * 8)
        *reinterpret_cast<uint4*>(input + i) = *reinterpret_cast<const uint4*>(x + m * Inputs + i);
    __syncthreads();

    const Pair* a = reinterpret_cast<const Pair*>(input + split * (Inputs / 2)) + (lane & 3);
    float acc[2][2] = {};
    #pragma unroll 4
    for (int k = 0; k < steps; ++k) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            uint32_t windows[4];
            exl3::mul1_sub4_warp_windows<5>(w[k * stride + n * 20], lane, windows);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const auto bits = qwen4::moe_decode_pair_mul1_amd(windows[j], 3);
                const Pair b = __builtin_bit_cast(Pair, bits);
                acc[n][j / 2] = __builtin_amdgcn_fdot2(a[k * 8 + (j & 1) * 4], b, acc[n][j / 2], false);
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v = acc[n][j];
            v += __shfl_xor(v, 1);
            v += __shfl_xor(v, 2);
            if ((lane & 3) == 0) sums[split][(wave & 3) * 32 + n * 16 + j * 8 + lane / 4] = v;
        }
    }
    __syncthreads();
    if (wave == 0) {
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sums[0][lane * 4 + j] + sums[1][lane * 4 + j];
        exl3::had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = col + lane * 4 + j;
            output[m * Outputs + c] = v[j] * __half2float(scales[e][c]);
        }
    }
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

// Join adjacent 32-row buckets from the same expert. Each wave computes
// 16 columns, reusing its decoded weights across up to 64 routed rows.
__global__ void prefill(const __half* x, const int* sorted, const int* experts,
                        const int* starts, const int* tiles, const int* counts, const int* ends,
                        const uint32_t* const* trellis, const __half* const* scales,
                        float* output, int inputs, int outputs) {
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
        __half a[64][40];
        float c[16][132];
    } smem;
    wm::F32x8 acc[4] = {};
    const int r = threadIdx.x >> 2, off = (threadIdx.x & 3) * 8;
    #pragma unroll 1
    for (int k = 0; k < inputs; k += 32) {
        uint32_t words[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) words[s] = w[(k / 16 + s) * stride];
        *reinterpret_cast<uint4*>(&smem.a[r][off]) = r < rows
            ? *reinterpret_cast<const uint4*>(x + (start + r) * inputs + k + off)
            : make_uint4(0, 0, 0, 0);
        __syncthreads();
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const auto b = prefill_fragment(words[s], lane);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (m * 16 < rows) {
                    const auto a = wm::load_f16_32b(&smem.a[m * 16 + (lane & 15)][s * 16]);
                    acc[m] = wm::mma_fused(a, b, acc[m]);
                }
            }
        }
        __syncthreads();
    }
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
        qwen4::moe_down_epilogue_had128<8>(smem.c, sorted, output, sv, start + m * 16,
            min(16, rows - m * 16), outputs, out_col, wave, lane);
    }
}

inline void launch_prefill(cudaStream_t stream, const __half* x, const qwen4::MoeGroupedScratch& g,
                           const qwen4::ExpertPtrTable& table, float* y, int count, int inputs, int outputs) {
    prefill<<<dim3(outputs / 128, qwen4::moe_grouped_max_tiles(count, E)), 256, 0, stream>>>(
        x, g.sorted_m.as<int>(), g.tile_expert.as<int>(), g.tile_start.as<int>(), g.num_tiles.as<int>(),
        g.exp_counts.as<int>(), g.exp_cursor.as<int>(), table.trellis.as<const uint32_t*>(),
        table.svh.as<const __half*>(), y, inputs, outputs);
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
            decode<inputs, outputs><<<dim3(outputs / 128, count), 256, 0, stream>>>(
                rotated, ids, table.trellis.as<const uint32_t*>(), table.svh.as<const __half*>(), dst);
            check_cuda(cudaGetLastError(), "GLM5 routed EXL3 decode");
            return;
        }
        if (count >= E * 8) return launch_prefill(stream, rotated, *groups, table, dst, count, inputs, outputs);
#endif
        qwen4::launch_moe_grouped_down_slice(stream, rotated, *groups, table, dst,
            qwen4::moe_grouped_max_tiles(count, E), inputs, outputs, 0, outputs);
    }
};

} // namespace moe

struct FfnScratch {
    DeviceBuf input, projected, logits, ids, weights;
    qwen4::MoeGroupedScratch groups;

    void ensure(int rows) {
        const int n = std::min(rows, moe::Chunk);
        const int count = n * moe::K;
        input.ensure(count * moe::H * sizeof(__half));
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
        auto kernel = rows == 1 ? qwen4::moe_router_logits_kernel<1> : qwen4::moe_router_logits_kernel<8>;
        kernel<<<dim3(E, (rows + 7) / 8), 128, 0, stream>>>(x, router.as<__half>(), logits, rows, H, E);
        check_cuda(cudaGetLastError(), "GLM5 router logits");
        route<<<rows, 32, 0, stream>>>(logits, bias.as<float>(), ids, weights);
        check_cuda(cudaGetLastError(), "GLM5 router top-k");

        auto* groups = &ws.groups;
#if defined(__HIP_PLATFORM_AMD__)
        if (rows <= 8) groups = nullptr;
#endif
        if (groups) qwen4::launch_moe_buckets(stream, *groups, ids, count, 0, E);
        routed_gate.project<false>(stream, x, ids, groups, count, rotated, out, out);
        routed_up.project<false>(stream, x, ids, groups, count, rotated, out, out + count * I);
        // Once the down input is rotated, both projection halves can be reused for down.
        static_assert(2 * I == H);
        routed_down.project<true>(stream, x, ids, groups, count, rotated, out, out);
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
            st.glm_linear(gate, src, g, n);
            st.glm_linear(up, src, u, n);
            moe::activate<<<n * gate.outputs / 256, 256, 0, st.stream>>>(g, u);
            check_cuda(cudaGetLastError(), "GLM5 clamped SwiGLU");
            st.glm_linear(down, g, dst, n);
            if (router.ptr) experts(st.stream, ws, src, dst, n);
        }
    }
};

} // namespace glm5
