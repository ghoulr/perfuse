#pragma once

namespace glm5 {

// KDA and MLA index projections. The K traversal and reduction tree are independent of Rows.
template<int Rows, int K>
__device__ __forceinline__ void dense_col(const __half* __restrict__ w, const __half* __restrict__ x,
                                          __half* __restrict__ y, int outputs, int col) {
    constexpr int group = K == 4096 ? 256 : 32;
    constexpr int width = K == 4096 ? 8 : 4;
    using Pack = std::conditional_t<K == 4096, uint4, uint2>;
    const int lane = threadIdx.x % group;
    float sums[Rows] = {};
    #pragma unroll
    for (int i = lane; i < K / width; i += group) {
        const auto wi = reinterpret_cast<const Pack*>(w)[col * (K / width) + i];
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto xi = reinterpret_cast<const Pack*>(x)[r * (K / width) + i];
            #pragma unroll
            for (int j = 0; j < width; ++j) {
                const float a = __half2float(reinterpret_cast<const __half*>(&wi)[j]);
                const float b = __half2float(reinterpret_cast<const __half*>(&xi)[j]);
                sums[r] = fmaf(a, b, sums[r]);
            }
        }
    }
    __shared__ float partial[Rows][8];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float s = warp_reduce_sum(sums[r]);
        if constexpr (K == 128) {
            if (!lane) y[r * outputs + col] = __float2half(s);
        } else {
            if (!(lane & 31)) partial[r][lane >> 5] = s;
        }
    }
    if constexpr (K == 4096) {
        __syncthreads();
        if (lane < 32) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float v = lane < 8 ? partial[r][lane] : 0.0f;
                #pragma unroll
                for (int d = 4; d; d >>= 1) v += __shfl_xor_sync(0xffffffffu, v, d);
                if (!lane) y[r * outputs + col] = __float2half(v);
            }
        }
    }
}

template<int Rows, int K>
__global__ void dense_gemv(const __half* w, const __half* x, __half* y, int outputs) {
    const int col = (blockIdx.x * blockDim.x + threadIdx.x) / (K == 4096 ? 256 : 32);
    dense_col<Rows, K>(w, x, y, outputs, col);
}

namespace kda {

constexpr int H = 4096, N = 64, D = 128, W = N * D, C = 3 * W;

// Decode and verification share one grid for the three input projections.
// The two rank matrices and the two gates fit in unused rows of the chunk buffers.
template<int Rows>
__global__ void project_inputs(const __half* fa, const __half* ga, const __half* b,
                               const __half* x, __half* rank, __half* beta) {
    const int c = blockIdx.x;
    const auto* w = c < D ? fa : c < 2 * D ? ga : b;
    auto* y = c < D ? rank : c < 2 * D ? rank + Rows * D : beta;
    dense_col<Rows, H>(w, x, y, c < 2 * D ? D : N, c % D);
}

template<int Rows>
__global__ void project_gates(const __half* fb, const __half* gb, const __half* rank, __half* gates) {
    const int offset = blockIdx.y * Rows;
    dense_col<Rows, D>(blockIdx.y ? gb : fb, rank + offset * D, gates + offset * W, W,
                       blockIdx.x * 4 + threadIdx.x / 32);
}

struct Slot {
    float state[W * D];
    __half history[3 * C];
};

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// One thread owns a channel, including its last three unfiltered inputs.
__global__ void conv(__half* qkv, const __nv_bfloat16* weights, __half* history,
                     int rows, bool reset, Slot* snapshots) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const auto* w = weights + 4 * c;
    float a = reset ? 0.0f : __half2float(history[c]);
    float b = reset ? 0.0f : __half2float(history[C + c]);
    float d = reset ? 0.0f : __half2float(history[2 * C + c]);
    for (int t = 0; t < rows; ++t) {
        const float x = __half2float(qkv[t * C + c]);
        const float z = a * __bfloat162float(w[0]) + b * __bfloat162float(w[1])
                      + d * __bfloat162float(w[2]) + x * __bfloat162float(w[3]);
        qkv[t * C + c] = __float2half(z * sigmoid(z));
        a = b;
        b = d;
        d = x;
        if (t == rows - 1 || snapshots) {
            auto* dst = t == rows - 1 ? history : snapshots[t].history;
            dst[c] = __float2half(a);
            dst[C + c] = __float2half(b);
            dst[2 * C + c] = __float2half(d);
        }
    }
}

// Keep the channel decay and normalized keys in FP32, including across chunk boundaries.
__global__ void prepare(const __half* qkv, const __half* forget, const float* a_log,
                        const float* bias, float* qkg) {
    const int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int base = (h / N) * C + (h % N) * D;
    const int lane = threadIdx.x & 31;
    float q[4], k[4], qq = 0, kk = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = base + 32 * i + lane;
        q[i] = __half2float(qkv[j]);
        k[i] = __half2float(qkv[j + W]);
        qq += q[i] * q[i];
        kk += k[i] * k[i];
    }
    const float qs = rsqrtf(warp_reduce_sum(qq) + 1e-6f) * 0.08838834764831845f;
    const float ks = rsqrtf(warp_reduce_sum(kk) + 1e-6f);
    const float rate = expf(a_log[h % N]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = 32 * i + lane;
        const float gate = __half2float(forget[h * D + d]) + bias[(h % N) * D + d];
        qkg[base + d] = q[i] * qs;
        qkg[base + W + d] = k[i] * ks;
        qkg[base + 2 * W + d] = expf(-5.0f * sigmoid(rate * gate));
    }
}

__device__ __forceinline__ float sum8(float x) {
    #pragma unroll
    for (int i = 4; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}

// Eight lanes share two value columns. Interleave each 32-column state tile
// in groups of eight floats per thread for contiguous loads and snapshots.
__global__ void scan(const float* __restrict__ qkg, const __half* __restrict__ qkv,
                     const __half* __restrict__ beta, float* __restrict__ state,
                     float* __restrict__ out, int rows, bool reset, Slot* snapshots) {
    const int h = blockIdx.y;
    const int v = blockIdx.x * 32 + (threadIdx.x >> 3) * 2;
    const int lane = threadIdx.x & 7;
    const int offset = (h * D + blockIdx.x * 32) * D + threadIdx.x * 8;
    float* s = state + offset;
    float mem[2][16];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            mem[j][i] = reset ? 0.0f : s[(2 * j + i / 8) * 1024 + i % 8];
    }
    for (int t = 0; t < rows; ++t) {
        const int base = t * C + h * D;
        const float b = sigmoid(__half2float(beta[t * N + h]));
        float key[16], query[16], dot[2] = {};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int x = base + i * 8 + lane;
            const float g = qkg[x + 2 * W];
            key[i] = qkg[x + W];
            query[i] = qkg[x];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                mem[j][i] *= g;
                dot[j] += mem[j][i] * key[i];
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float value = __half2float(qkv[base + 2 * W + v + j]);
            const float delta = b * (value - sum8(dot[j]));
            float y = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                mem[j][i] += key[i] * delta;
                y += mem[j][i] * query[i];
            }
            y = sum8(y);
            if (lane == 0) out[t * W + h * D + v + j] = y;
        }
        if (t == rows - 1 || snapshots) {
            float* dst = t == rows - 1 ? s : snapshots[t].state + offset;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst[(2 * j + i / 8) * 1024 + i % 8] = mem[j][i];
            }
        }
    }
}

__global__ void gated_norm(const float* core, const __nv_bfloat16* norm, __half* gate) {
    const int base = (blockIdx.x * 4 + (threadIdx.x >> 5)) * D;
    const int lane = threadIdx.x & 31;
    float x[4], sum = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = core[base + i * 32 + lane];
        sum += x[i] * x[i];
    }
    const float scale = rsqrtf(warp_reduce_sum(sum) / D + 1e-5f);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float g = sigmoid(__half2float(gate[base + d]));
        gate[base + d] = __float2half(x[i] * scale * __bfloat162float(norm[d]) * g);
    }
}

} // namespace kda

struct KdaScratch {
    static constexpr int chunk = 512;
    DeviceBuf qkv, qkg, core, gate, rank, beta;

    void allocate() {
        using namespace kda;
        qkv.ensure(chunk * C * sizeof(__half));
        qkg.ensure(chunk * C * sizeof(float));
        core.ensure(chunk * W * sizeof(float));
        gate.ensure(chunk * W * sizeof(__half));
        rank.ensure(chunk * D * sizeof(__half));
        beta.ensure(chunk * N * sizeof(__half));
    }
};

struct Kda {
    Linear qkv_proj, o_proj;
    DeviceBuf f_a, f_b, g_a, g_b, b_proj, conv_w, norm, a_log, dt_bias, slots;
    static constexpr size_t slot_bytes = sizeof(kda::Slot);
    uint8_t* snapshots = nullptr; // Borrowed storage for intermediate verification states.

    void* slot_data(int slot) const { return slots.as<kda::Slot>() + slot; }

    template<class S>
    void load(S& st, const std::string& p) {
        using namespace kda;
        const auto a = p + "self_attn.";
        qkv_proj = st.load_linear(H, {{a + "qkv_proj", C}});
        o_proj = st.load_linear(W, {{a + "o_proj", H}});
        f_a = st.take_weight(a + "f_a_proj.weight", {D, H}, 1);
        f_b = st.take_weight(a + "f_b_proj.weight", {W, D}, 1);
        g_a = st.take_weight(a + "g_a_proj.weight", {D, H}, 1);
        g_b = st.take_weight(a + "g_b_proj.weight", {W, D}, 1);
        b_proj = st.take_weight(a + "b_proj.weight", {N, H}, 1);
        conv_w = st.take_weight(a + "conv1d.weight", {C, 1, 4}, 0);
        norm = st.take_weight(a + "o_norm.weight", {D}, 0);
        a_log = st.take_weight(a + "A_log", {N}, 2);
        dt_bias = st.take_weight(a + "dt_bias", {W}, 2);
        slots.ensure(4 * slot_bytes);
        st.glm.kda_scratch.allocate();
    }

    template<int Rows>
    void gates(cudaStream_t stream, const __half* x, __half* rank, __half* beta, __half* gate) {
        using namespace kda;
        static_assert(2 * Rows <= KdaScratch::chunk);
        project_inputs<Rows><<<2 * D + N, 256, 0, stream>>>(
            f_a.as<__half>(), g_a.as<__half>(), b_proj.as<__half>(), x, rank, beta);
        check_cuda(cudaGetLastError(), "glm5 kda input projections");
        project_gates<Rows><<<dim3(W / 4, 2), 128, 0, stream>>>(
            f_b.as<__half>(), g_b.as<__half>(), rank, gate);
        check_cuda(cudaGetLastError(), "glm5 kda gate projections");
    }

    template<class S>
    void forward(S& st, const __half* x, __half* y, int rows, int slot, int pos) {
        using namespace kda;
        KdaScratch& ws = st.glm.kda_scratch;
        auto* cache = static_cast<Slot*>(slot_data(slot));
        auto* save = rows >= 2 && rows <= 4 ? reinterpret_cast<Slot*>(snapshots) : nullptr;
        auto* qkv = ws.qkv.as<__half>();
        auto* qkg = ws.qkg.as<float>();
        auto* core = ws.core.as<float>();
        auto* rank = ws.rank.as<__half>();
        auto* beta = ws.beta.as<__half>();
        for (int t = 0; t < rows; t += ws.chunk) {
            const int n = std::min(ws.chunk, rows - t);
            const bool reset = pos == 0 && t == 0;
            const auto* input = x + size_t(t) * H;
            st.glm_linear(qkv_proj, input, qkv, n);
            conv<<<C / 128, 128, 0, st.stream>>>(qkv, conv_w.as<__nv_bfloat16>(), cache->history, n, reset, save);
            check_cuda(cudaGetLastError(), "glm5 kda conv");
            auto* gate = ws.gate.as<__half>();
            switch (n) {
                case 1: gates<1>(st.stream, input, rank, beta, gate); break;
                case 2: gates<2>(st.stream, input, rank, beta, gate); break;
                case 3: gates<3>(st.stream, input, rank, beta, gate); break;
                case 4: gates<4>(st.stream, input, rank, beta, gate); break;
                default:
                    st.glm_dense(f_a.as<__half>(), input, rank, n, H, D);
                    st.glm_dense(f_b.as<__half>(), rank, gate, n, D, W);
                    st.glm_dense(b_proj.as<__half>(), input, beta, n, H, N);
            }
            prepare<<<n * N / 4, 128, 0, st.stream>>>(qkv, gate, a_log.as<float>(), dt_bias.as<float>(), qkg);
            check_cuda(cudaGetLastError(), "glm5 kda prepare");
            scan<<<dim3(4, N), 128, 0, st.stream>>>(qkg, qkv, beta, cache->state, core, n, reset, save);
            check_cuda(cudaGetLastError(), "glm5 kda scan");
            if (n <= 4) {
                gate += n * W;
            } else {
                st.glm_dense(g_a.as<__half>(), input, rank, n, H, D);
                st.glm_dense(g_b.as<__half>(), rank, gate, n, D, W);
            }
            gated_norm<<<n * N / 4, 128, 0, st.stream>>>(core, norm.as<__nv_bfloat16>(), gate);
            check_cuda(cudaGetLastError(), "glm5 kda gated norm");
            st.glm_linear(o_proj, gate, y + size_t(t) * H, n);
        }
    }
};

} // namespace glm5
