#pragma once

namespace glm5 {
namespace kda {

constexpr int H = 4096, N = 64, D = 128, W = N * D, C = 3 * W;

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

    template<class S>
    void forward(S& st, const __half* x, __half* y, int rows, int slot, int pos) {
        using namespace kda;
        KdaScratch& ws = st.glm.kda_scratch;
        auto* cache = static_cast<Slot*>(slot_data(slot));
        auto* save = rows >= 2 && rows <= 4 ? reinterpret_cast<Slot*>(snapshots) : nullptr;
        auto* qkv = ws.qkv.as<__half>();
        auto* qkg = ws.qkg.as<float>();
        auto* core = ws.core.as<float>();
        auto* gate = ws.gate.as<__half>();
        auto* rank = ws.rank.as<__half>();
        auto* beta = ws.beta.as<__half>();
        for (int t = 0; t < rows; t += ws.chunk) {
            const int n = std::min(ws.chunk, rows - t);
            const bool reset = pos == 0 && t == 0;
            const auto* input = x + size_t(t) * H;
            st.glm_linear(qkv_proj, input, qkv, n);
            conv<<<C / 128, 128, 0, st.stream>>>(qkv, conv_w.as<__nv_bfloat16>(), cache->history, n, reset, save);
            check_cuda(cudaGetLastError(), "glm5 kda conv");
            st.glm_dense(f_a.as<__half>(), input, rank, n, H, D);
            st.glm_dense(f_b.as<__half>(), rank, gate, n, D, W);
            prepare<<<n * N / 4, 128, 0, st.stream>>>(qkv, gate, a_log.as<float>(), dt_bias.as<float>(), qkg);
            check_cuda(cudaGetLastError(), "glm5 kda prepare");
            st.glm_dense(b_proj.as<__half>(), input, beta, n, H, N);
            scan<<<dim3(4, N), 128, 0, st.stream>>>(qkg, qkv, beta, cache->state, core, n, reset, save);
            check_cuda(cudaGetLastError(), "glm5 kda scan");
            st.glm_dense(g_a.as<__half>(), input, rank, n, H, D);
            st.glm_dense(g_b.as<__half>(), rank, gate, n, D, W);
            gated_norm<<<n * N / 4, 128, 0, st.stream>>>(core, norm.as<__nv_bfloat16>(), gate);
            check_cuda(cudaGetLastError(), "glm5 kda gated norm");
            st.glm_linear(o_proj, gate, y + size_t(t) * H, n);
        }
    }
};

} // namespace glm5
