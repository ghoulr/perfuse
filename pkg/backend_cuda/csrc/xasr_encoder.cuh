#pragma once

namespace xasr {

// Run all chunks of one utterance together. Only attention and the chunkwise
// branch of each convolution have a chunk boundary. Causal history stays dense.
constexpr int max_chunks = 19;  // 35 seconds of PCM plus right context
constexpr int max_steps = max_chunks * 96;

struct Shape {
    int layers, stride, dim, heads, ff, kernel;
};

constexpr Shape stages[] = {
    {2, 1, 192, 4, 128, 31}, {2, 2, 256, 4, 192, 31}, {4, 4, 512, 4, 384, 15},
    {5, 8, 768, 8, 512, 15}, {4, 4, 512, 4, 384, 15}, {2, 2, 256, 4, 192, 31},
};

struct Linear {
    const float *weight, *bias;
    int in, out;
    const float* scale = nullptr;
    bool residual = false, activate = false;
};

struct Weights {
    const float *next, *end;
    bool streaming;

    const float* take(int size) {
        int padded = (size + 15) & ~15;
        if (end - next < padded) throw std::runtime_error("truncated Zipformer weights");
        auto* result = next;
        next += padded;
        return result;
    }

    Linear linear(int in, int out) {
        if (streaming && in * out >= 65536) {
            auto q = take(in * out / 4);
            auto scales = take(out);
            return {q, take(out), in, out, scales};
        }
        return {take(in * out), take(out), in, out};
    }
};

} // namespace xasr

#include "xasr_stream.cuh"

namespace xasr {

struct Gemm {
    cublasLtHandle_t handle = nullptr;
    std::unordered_map<uint64_t, perfuse::CublasLtPlan> plans;
    cudaStream_t stream = nullptr;

    ~Gemm() {
        if (handle) cublasLtDestroy(handle);
    }

    void project(Linear w, int rows, const float* x, float* y) {
        if (w.scale) {
            project_fp8(stream, w, rows, x, y);
            return;
        }
        const float one = 1, zero = 0;
        auto key = (uint64_t(rows) << 32) | (w.in << 16) | w.out;
        auto it = plans.find(key);
        if (it == plans.end()) {
            perfuse::CublasLtPlan p;
            check_cublas(cublasLtMatmulDescCreate(&p.op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "X-ASR projection");
            cublasOperation_t trans = CUBLAS_OP_T;
            check_cublas(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)), "X-ASR transpose");
            check_cublas(cublasLtMatrixLayoutCreate(&p.a_desc, CUDA_R_32F, w.in, w.out, w.in), "X-ASR weight");
            check_cublas(cublasLtMatrixLayoutCreate(&p.b_desc, CUDA_R_32F, w.in, rows, w.in), "X-ASR input");
            check_cublas(cublasLtMatrixLayoutCreate(&p.c_desc, CUDA_R_32F, w.out, rows, w.out), "X-ASR output");
            cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            check_cublas(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)), "X-ASR epilogue");
#if defined(__HIP_PLATFORM_AMD__)
            cublasLtMatmulPreference_t pref = nullptr;
            check_cublas(cublasLtMatmulPreferenceCreate(&pref), "X-ASR preference");
            std::unique_ptr<std::remove_pointer_t<cublasLtMatmulPreference_t>,
                            decltype(&cublasLtMatmulPreferenceDestroy)>
                pref_guard(pref, cublasLtMatmulPreferenceDestroy);
            size_t max_ws = 0;
            check_cublas(cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)), "X-ASR workspace");
            cublasLtMatmulHeuristicResult_t best{};
            int returned = 0;
            check_cublas(cublasLtMatmulAlgoGetHeuristic(
                handle, p.op_desc, p.a_desc, p.b_desc, p.c_desc, p.c_desc,
                pref, 1, &best, &returned), "X-ASR heuristic");
            if (returned == 0 || best.state != CUBLAS_STATUS_SUCCESS) {
                throw std::runtime_error("X-ASR hipBLASLt found no algorithm for FP32 projection");
            }
            p.algo = best.algo;
#endif
            it = plans.emplace(key, std::move(p)).first;
        }
        auto& p = it->second;
        check_cublas(cublasLtMatmulDescSetAttribute(p.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &w.bias, sizeof(w.bias)), "X-ASR bias");
        check_cublas(cublasLtMatmul(handle, p.op_desc, &one, w.weight, p.a_desc, x, p.b_desc, &zero,
                                   y, p.c_desc, y, p.c_desc,
#if defined(__HIP_PLATFORM_AMD__)
                                   &p.algo,
#else
                                   nullptr,
#endif
                                   nullptr, 0, stream), "X-ASR matmul");
    }
};

__device__ inline float swoosh(float x, bool left) {
    float z = x - (left ? 4.f : 1.f);
    return fmaxf(z, 0.f) + log1pf(expf(-fabsf(z))) - 0.08f * x - (left ? 0.035f : 0.3132616878f);
}

inline int blocks(int n) { return (n + 255) / 256; }

__global__ void activate(float* x, int n, bool left = true) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = swoosh(x[i], left);
}

__global__ void add(float* x, const float* delta, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += delta[i];
}

__global__ void combine(float* x, const float* skip, const float* scale, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = skip[i] + (x[i] - skip[i]) * scale[i % d];
}

template<bool maximum>
__device__ float reduce_block(float value) {
    __shared__ float tmp[8];
    int t = threadIdx.x;
    for (int s = 16; s; s /= 2) {
        float a = __shfl_xor_sync(0xffffffff, value, s);
        value = maximum ? fmaxf(value, a) : value + a;
    }
    if (!(t % 32)) tmp[t / 32] = value;
    __syncthreads();
    value = tmp[t % 8];
    for (int s = 4; s; s /= 2) {
        float a = __shfl_xor_sync(0xffffffff, value, s);
        value = maximum ? fmaxf(value, a) : value + a;
    }
    __syncthreads();
    return value;
}

__global__ void bias_norm(float* x, int d, const float* bias, const float* scale) {
    x += blockIdx.x * d;
    float sum = 0;
    for (int i = threadIdx.x; i < d; i += 256) {
        float v = x[i] - bias[i];
        sum += v * v;
    }
    float factor = *scale * rsqrtf(reduce_block<false>(sum) / d);
    for (int i = threadIdx.x; i < d; i += 256) x[i] *= factor;
}

// Gather the three subsampling convolutions in NHWC order for dense projections.
template<int channels, int stride, int input_width, int width>
__global__ void patches(const float* x, float* cols, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int tile = i / (channels * 9), k = i / channels % 9;
    int col = tile % width * (channels == 1 ? 1 : 2) + k % 3 - (channels == 1);
    int row = tile / width * stride + k / 3;
    float v = 0;
    if (col >= 0 && col < input_width) {
        v = x[(row * input_width + col) * channels + i % channels];
        if (channels != 1) v = swoosh(v, false);
    }
    cols[i] = v;
}

__global__ void embed_depthwise(const float* x, float* out, const float* w, const float* b, bool streaming) {
    int c = threadIdx.x, t = blockIdx.x / 19, f = blockIdx.x % 19;
    float v = b[c];
    for (int r = -3; r <= 3; ++r)
        for (int j = -3; j <= 3; ++j)
            if ((streaming || t + r >= 0) && f + j >= 0 && f + j < 19)
                v += x[((t + r) * 19 + f + j) * 128 + c] * w[c * 49 + (r + 3) * 7 + j + 3];
    out[blockIdx.x * 128 + c] = v;
}

__global__ void flatten_embed(const float* residual, const float* branch, float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int j = i / 2432 * 2432 + i % 19 * 128 + i / 19 % 128;
        x[i] = residual[j] + branch[j];
    }
}

__global__ void downsample(const float* input, float* x, const float* weights, int stride, int d) {
    int row = blockIdx.x;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float sum = 0;
        for (int k = 0; k < stride; ++k) sum += input[(row * stride + k) * 768 + c] * weights[k];
        x[row * d + c] = sum;
    }
}

__global__ void upsample(float* output, const float* x, const float* scale, int stride, int d) {
    int row = blockIdx.x;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float& skip = output[row * 768 + c];
        float v = x[row / stride * d + c];
        skip = scale ? skip + (v - skip) * scale[c] : v;
    }
}

__global__ void attention_weights(const float* qkp, const float* position, float* weights,
                                  int heads, int chunk, int left, const int* index) {
    int history = index ? *index * chunk : 0;
    int t = blockIdx.x / heads, head = blockIdx.x % heads;
    int start = t / chunk * chunk - left;
    int width = left + chunk;
    int stride = heads * 68;
    auto* query = qkp + t * stride + head * 32;
    auto* pos_query = qkp + t * stride + heads * 64 + head * 4;
    float scores[2] = {-INFINITY, -INFINITY};
    for (int j = 0; j < 2; ++j) {
        int k = threadIdx.x + j * 256;
        int time = start + k;
        if (k >= width || time < -history) continue;
        auto* key = qkp + time * stride + (heads + head) * 32;
        auto* pos = position + ((width - 1 + time - t) * heads + head) * 4;
        float v = 0;
        #pragma unroll
        for (int c = 0; c < 32; ++c) v += query[c] * key[c];
        #pragma unroll
        for (int c = 0; c < 4; ++c) v += pos_query[c] * pos[c];
        scores[j] = v;
    }
    float peak = reduce_block<true>(fmaxf(scores[0], scores[1]));
    for (auto& v : scores) v = expf(v - peak);
    float total = reduce_block<false>(scores[0] + scores[1]);
    for (int j = 0; j < 2; ++j) {
        int k = threadIdx.x + j * 256;
        if (k < width) weights[blockIdx.x * width + k] = scores[j] / total;
    }
}

__global__ void nonlinear_gate(float* x, int d) {
    int i = blockIdx.x * 3 * d + threadIdx.x;
    if (threadIdx.x < d) x[i] = tanhf(x[i]) * x[i + d];
}

template<bool nonlinear>
__global__ void attend(const float* weights, const float* values, float* out,
                       int heads, int chunk, int left, int d, bool streaming) {
    int t = blockIdx.x, c = threadIdx.x;
    if (c >= d) return;
    int start = t / chunk * chunk - left;
    int width = left + chunk;
    int stride = nonlinear ? d * 3 : d;
    int h = nonlinear ? 0 : c / 12;
    const float* a = weights + (t * heads + h) * width;
    float sum = 0;
    #pragma unroll 8
    for (int k = streaming ? 0 : max(0, -start); k < width; ++k) sum += a[k] * values[(start + k) * stride + c];
    out[t * d + c] = nonlinear ? sum * values[t * stride + 2 * d + c] : sum;
}

__global__ void glu(float* x, int d) {
    int i = blockIdx.x * 2 * d + threadIdx.x;
    x[i] /= 1.f + expf(-x[i + d]);
}

struct Depthwise {
    const float *causal, *causal_bias, *local, *local_bias, *scale;
};

__global__ void convolve(const float* x, float* y, Depthwise w, int chunk, int d, int radius, bool streaming) {
    int t = blockIdx.x, c = threadIdx.x;
    int offset = t % chunk;
    float past = w.causal_bias[c], local = w.local_bias[c];
    for (int j = -radius; j <= radius; ++j) {
        if ((!streaming && j + t < 0) || j + offset >= chunk) continue;
        float v = x[(t + j) * 2 * d + c];
        if (j <= 0) past += v * w.causal[c * (radius + 1) + radius + j];
        if (j + offset >= 0) local += v * w.local[c * (2 * radius + 1) + radius + j];
    }
    y[t * d + c] = swoosh(past + local * w.scale[offset * d + c], false);
}

struct Pair { Linear in, out; };
struct Conv { Linear in; Depthwise dw; Linear out; };

struct Layer {
    Linear qkp;
    const float* position;
    Pair ff1, nonlinear, attn1, ff2, attn2, ff3;
    Conv conv1, conv2;
    const float *bypass, *mid, *bias, *scale;

    Layer(Weights& w, Shape s) {
        int d = s.dim, chunk = (w.streaming ? 8 : 96) / s.stride;
        auto pair = [&](int inner, int reduce = 1) {
            return Pair{w.linear(d, inner), w.linear(inner / reduce, d)};
        };
        auto conv = [&]() {
            return Conv{w.linear(d, 2 * d),
                        {w.take(d * (s.kernel / 2 + 1)), w.take(d), w.take(d * s.kernel),
                         w.take(d), w.take(chunk * d)}, w.linear(d, d)};
        };
        qkp = w.linear(d, s.heads * 68);
        position = w.take(((w.streaming ? 112 : 448) / s.stride - 1) * s.heads * 4);
        ff1 = pair(3 * s.ff);
        nonlinear = pair(d * 9 / 4, 3);
        attn1 = pair(s.heads * 12);
        ff2 = pair(4 * s.ff);
        attn2 = pair(s.heads * 12);
        ff3 = pair(5 * s.ff);
        conv1 = conv();
        conv2 = conv();
        bypass = w.take(d);
        mid = w.take(d);
        bias = w.take(d);
        scale = w.take(1);
    }
};

struct Stage {
    const float *down = nullptr, *up = nullptr;
    std::vector<Layer> layers;
};

struct Encoder : Gemm {
    Linear conv0, conv1, conv2, expand, shrink, embed, output;
    const float *depth, *depth_bias, *embed_bias, *embed_scale, *down;
    Stage stack[6];
    DeviceBuf work;
    float *a, *b, *residual, *sequence, *x, *skip, *attn;

    StreamCache history;

    void init(Weights& w) {
        if (w.streaming) history.allocate();
        check_cublas(cublasLtCreate(&handle), "X-ASR cuBLASLt");
        conv0 = w.linear(9, 8);
        conv1 = w.linear(72, 32);
        conv2 = w.linear(288, 128);
        depth = w.take(128 * 49);
        depth_bias = w.take(128);
        expand = w.linear(128, 384);
        shrink = w.linear(384, 128);
        embed = w.linear(2432, 192);
        embed_bias = w.take(192);
        embed_scale = w.take(1);
        for (int i = 0; i < 6; ++i) {
            auto& stage = stack[i];
            Shape s = stages[i];
            if (s.stride > 1) stage.down = w.take(s.stride);
            for (int j = 0; j < s.layers; ++j) stage.layers.emplace_back(w, s);
            if (s.stride > 1) stage.up = w.take(s.dim);
        }
        down = w.take(2);
        output = w.linear(768, 512);
        // The large front-end buffers are reused for all 19 encoder layers.
        int limit = w.streaming ? 8 : max_steps;
        int tiles = (limit + 3) * 19;
        static_assert(max_steps * (192 * 2 + 352 * 4) <= (max_steps + 3) * 19 * 128);
        work.ensure((tiles * (384 + 288 + 128) + limit * 768) * sizeof(float));
        a = work.as<float>();
        b = a + tiles * 384;
        residual = b + tiles * 288;
        sequence = residual + tiles * 128;
        x = residual;
        skip = x + limit * 192;
        attn = skip + limit * 192;
    }

    void subsample(const float* features, int steps) {
        int n = (steps * 2 + 11) * 80;
        patches<1, 1, 80, 80><<<blocks(n * 9), 256, 0, stream>>>(features, a, n * 9);
        project(conv0, n, a, b);
        n = (steps + 5) * 39;
        patches<8, 2, 80, 39><<<blocks(n * 72), 256, 0, stream>>>(b, a, n * 72);
        project(conv1, n, a, b);
        n = (steps + 3) * 19;
        patches<32, 1, 39, 19><<<blocks(n * 288), 256, 0, stream>>>(b, a, n * 288);
        project(conv2, n, a, residual);
        n *= 128;
        // SwooshR before the residual and ConvNeXt branches split.
        activate<<<blocks(n), 256, 0, stream>>>(residual, n, false);
        n = steps * 19;
        embed_depthwise<<<n, 128, 0, stream>>>(history.slide(residual, 3, steps + 3, 2432, 8, stream), b, depth, depth_bias, history.enabled());
        project(expand, n, b, a);
        activate<<<blocks(n * 384), 256, 0, stream>>>(a, n * 384);
        project(shrink, n, a, b);
        flatten_embed<<<blocks(n * 128), 256, 0, stream>>>(residual, b, a, n * 128);
        project(embed, steps, a, x);
        bias_norm<<<steps, 256, 0, stream>>>(x, 192, embed_bias, embed_scale);
    }

    void layer(const Layer& l, Shape s, int rows) {
        bool live = history.enabled();
        int d = s.dim, chunk = (live ? 8 : 96) / s.stride, left = (live ? 96 : 256) / s.stride;
        auto cached = [&](float* v, int width, int past) {
            return history.slide(v, past, rows, width, rows, stream);
        };
        int size = rows * d;
        check_cuda(cudaMemcpyAsync(skip, x, size * sizeof(float), cudaMemcpyDeviceToDevice, stream), "X-ASR bypass");
        project(l.qkp, rows, x, a);
        attention_weights<<<rows * s.heads, 256, 0, stream>>>(cached(a, s.heads * 68, left), l.position, attn, s.heads, chunk, left, history.index());
        auto apply = [&](Linear out, float* y) {
            if (out.scale) {
                out.residual = true;
                project(out, rows, y, x);
                return;
            }
            project(out, rows, y, y == a ? b : a);
            add<<<blocks(size), 256, 0, stream>>>(x, y == a ? b : a, size);
        };
        auto ff = [&](Pair p) {
            p.in.activate = true;
            project(p.in, rows, x, a);
            int n = rows * p.in.out;
            if (!p.in.scale) activate<<<blocks(n), 256, 0, stream>>>(a, n);
            apply(p.out, a);
        };
        auto attention = [&](Pair p) {
            project(p.in, rows, x, a);
            int width = p.out.in;
            attend<false><<<rows, width, 0, stream>>>(attn, cached(a, width, left), b, s.heads, chunk, left, width, live);
            apply(p.out, b);
        };
        auto convolution = [&](Conv c) {
            project(c.in, rows, x, a);
            glu<<<rows, d, 0, stream>>>(a, d);
            convolve<<<rows, d, 0, stream>>>(cached(a, 2 * d, s.kernel / 2), b, c.dw, chunk, d, s.kernel / 2, live);
            apply(c.out, b);
        };
        ff(l.ff1);
        project(l.nonlinear.in, rows, x, a);
        int width = l.nonlinear.out.in;
        nonlinear_gate<<<rows, width, 0, stream>>>(a, width);
        attend<true><<<rows, width, 0, stream>>>(attn, cached(a, 3 * width, left), b, s.heads, chunk, left, width, live);
        apply(l.nonlinear.out, b);
        attention(l.attn1);
        convolution(l.conv1);
        ff(l.ff2);
        combine<<<blocks(size), 256, 0, stream>>>(x, skip, l.mid, size, d);
        attention(l.attn2);
        convolution(l.conv2);
        ff(l.ff3);
        bias_norm<<<rows, 256, 0, stream>>>(x, d, l.bias, l.scale);
        combine<<<blocks(size), 256, 0, stream>>>(x, skip, l.bypass, size, d);
    }

    void encode(const float* features, int steps, float* out) {
        history.used = 0;
        subsample(features, steps);
        check_cuda(cudaMemsetAsync(sequence, 0, steps * 768 * sizeof(float), stream), "X-ASR channels");
        for (int i = 0; i < 6; ++i) {
            Shape s = stages[i];
            int rows = steps / s.stride;
            if (i) downsample<<<rows, 256, 0, stream>>>(sequence, x, stack[i].down, s.stride, s.dim);
            for (const auto& l : stack[i].layers) layer(l, s, rows);
            upsample<<<steps, 256, 0, stream>>>(sequence, x, stack[i].up, s.stride, s.dim);
        }
        downsample<<<steps / 2, 256, 0, stream>>>(sequence, a, down, 2, 768);
        project(output, steps / 2, a, out);
    }
};

} // namespace xasr
