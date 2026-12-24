#pragma once

// The image stream produces four device-resident planes. Plane zero replaces
// the image placeholders. Planes 1..3 are added after the first text layers.
namespace vision {
using bf16 = __nv_bfloat16;

struct Features {
    bf16* data = nullptr;
    int rows, cols;
    cudaStream_t stream;
    cudaEvent_t ready = nullptr;

    Features(int rows, int cols, cudaStream_t stream) : rows(rows), cols(cols), stream(stream) {}
    Features(const Features&) = delete;
    ~Features() {
        if (data) cudaFreeAsync(data, stream);
        if (ready) cudaEventDestroy(ready);
    }
};

template<class T>
__global__ void inject(T* hidden, const bf16* plane, int width, int cols,
                       int first, ushort2* grid) {
    int token = first + blockIdx.x;
    if (grid && threadIdx.x == 0) grid[blockIdx.x] = make_ushort2(token / cols, token % cols);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        T& dst = hidden[blockIdx.x * width + i];
        bf16 src = plane[token * width + i];
        dst = grid ? T(float(src)) : T(float(dst) + float(src));
    }
}

struct Batch {
    const PerfuseCudaVisionSlice* slices = nullptr;
    size_t count = 0;
    const std::unordered_map<uint64_t, std::unique_ptr<Features>>& images;
    ushort2* grid = nullptr;

    template<class T>
    void apply(cudaStream_t stream, T* hidden, int width, int layer) const {
        for (size_t i = 0; i < count; ++i) {
            const auto& s = slices[i];
            const auto& f = *images.at(s.id);
            const bf16* plane = f.data + static_cast<size_t>(layer) * f.rows * f.cols * width;
            inject<<<s.count, 256, 0, stream>>>(
                hidden + static_cast<size_t>(s.batch_offset) * width, plane, width, f.cols,
                s.image_offset, layer == 0 ? grid + s.batch_offset : nullptr);
        }
    }
};

#ifdef PERFUSE_NVJPEG

inline void check_jpeg(nvjpegStatus_t rc, const char* op) {
    if (rc != NVJPEG_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(op) + ": nvJPEG status " + std::to_string(rc));
    }
}

struct Scratch {
    cudaStream_t stream;
    void* data = nullptr;
    Scratch(cudaStream_t stream, size_t bytes) : stream(stream) {
        check_cuda(cudaMallocAsync(&data, bytes, stream), "allocate media scratch");
    }
    Scratch(const Scratch&) = delete;
    ~Scratch() { cudaFreeAsync(data, stream); }
    template<typename T> T* as() const { return static_cast<T*>(data); }
};

// Antialiased bicubic with edge weights renormalized over the visible pixels.
__device__ float cubic(float x) {
    x = fabsf(x);
    if (x < 1.f) return ((1.5f * x - 2.5f) * x) * x + 1.f;
    return x < 2.f ? ((-0.5f * x + 2.5f) * x - 4.f) * x + 2.f : 0.f;
}

__device__ int2 patch_xy(int patch, int cols) {
    return make_int2((patch / 4 % cols) * 2 + patch % 2, (patch / 4 / cols) * 2 + patch / 2 % 2);
}

__global__ void patchify(const uint8_t* rgb, int width, int height, int rows, int cols, bf16* out) {
    int patch = blockIdx.x;
    int2 p = patch_xy(patch, cols);
    float sx = width / (cols * 32.f), sy = height / (rows * 32.f);
    float x = (p.x * 16 + threadIdx.x % 16 + 0.5f) * sx - 0.5f;
    float y = (p.y * 16 + threadIdx.x / 16 + 0.5f) * sy - 0.5f;
    sx = fmaxf(sx, 1.f);
    sy = fmaxf(sy, 1.f);
    float sum[3] = {}, weights = 0;
    for (int j = max(0, __float2int_ru(y - 2 * sy)); j <= min(height - 1, __float2int_rd(y + 2 * sy)); ++j) {
        float wy = cubic((j - y) / sy);
        for (int i = max(0, __float2int_ru(x - 2 * sx)); i <= min(width - 1, __float2int_rd(x + 2 * sx)); ++i) {
            float w = wy * cubic((i - x) / sx);
            weights += w;
            for (int c = 0; c < 3; ++c) sum[c] += rgb[(j * width + i) * 3 + c] * w;
        }
    }
    for (int c = 0; c < 3; ++c) {
        float pixel = fminf(255.f, fmaxf(0.f, nearbyintf(sum[c] / weights)));
        int k = (patch * 3 + c) * 512 + threadIdx.x;
        out[k] = out[k + 256] = __float2bfloat16(pixel * (2.f / 255.f) - 1.f);
    }
}

__global__ void add_position(bf16* x, const bf16* table, int side, int width, int rows, int cols) {
    int2 pos = patch_xy(blockIdx.x, cols);
    float u = pos.x * (side - 1.f) / (2 * cols - 1);
    float v = pos.y * (side - 1.f) / (2 * rows - 1);
    int left = int(u), top = int(v);
    int right = min(side - 1, left + 1), bottom = min(side - 1, top + 1);
    u -= left;
    v -= top;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float a = (1-u) * float(table[(top * side + left) * width + i]) + u * float(table[(top * side + right) * width + i]);
        float b = (1-u) * float(table[(bottom * side + left) * width + i]) + u * float(table[(bottom * side + right) * width + i]);
        bf16& val = x[blockIdx.x * width + i];
        val = __hadd(val, __float2bfloat16(a + (b-a)*v));
    }
}

__device__ float reduce(float x) {
    __shared__ float sums[8];
    x = warp_reduce_sum(x);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x >> 5] = x;
    __syncthreads();
    x = (threadIdx.x & 31) < 8 ? sums[threadIdx.x & 31] : 0.f;
    __syncthreads();
    return warp_reduce_sum(x);
}

__global__ void layer_norm(const bf16* x, const bf16* weight, const bf16* bias, bf16* y, int width) {
    x += blockIdx.x * width;
    y += blockIdx.x * width;
    float sum = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) sum += float(x[i]);
    float mean = reduce(sum) / width;
    float variance = 0;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float d = float(x[i]) - mean;
        variance += d * d;
    }
    float inv = rsqrtf(reduce(variance) / width + 1e-6f);
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        y[i] = __float2bfloat16((float(x[i]) - mean) * inv * float(weight[i]) + float(bias[i]));
    }
}

enum class Activation { None, GeluTanh, Gelu };

__global__ void bias_act(const float* x, const bf16* bias, bf16* y, int width, Activation act, bool add) {
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        int i = blockIdx.x * width + j;
        bf16 value = __float2bfloat16(x[i] + float(bias[j]));
        float u = float(value);
        if (act == Activation::GeluTanh) {
            value = __float2bfloat16(0.5f*u * (1.f + tanhf(0.79788456f * u * (1.f + 0.044715f*u*u))));
        } else if (act == Activation::Gelu) {
            value = __float2bfloat16(0.5f*u * (1.f + erff(0.70710678f*u)));
        }
        y[i] = add ? __hadd(y[i], value) : value;
    }
}

__global__ void axial_rope(bf16* qkv, int cols, int hidden) {
    int2 pos = patch_xy(blockIdx.x, cols);
    bf16* row = qkv + blockIdx.x * 3 * hidden;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        int j = i % 32;
        int k = i / 32 * 64 + j;
        float angle = (j < 16 ? pos.y : pos.x) * exp2f(-0.8304820237f * (j % 16));
        float s, c;
        sincosf(angle, &s, &c);
        float a = float(row[k]), b = float(row[k + 32]);
        row[k] = __float2bfloat16(a*c - b*s);
        row[k + 32] = __float2bfloat16(a*s + b*c);
    }
}

__device__ __forceinline__ uint32_t pair_bits(bf16 a, bf16 b) {
    return __bfloat16_as_ushort(a) | (uint32_t(__bfloat16_as_ushort(b)) << 16);
}

// One warp owns 16 queries of a 64-dimensional head. The online softmax
// consumes a 16-key tile at a time, with no quadratic buffer or host tile loop.
__global__ void attention(const bf16* qkv, bf16* out, int n, int hidden) {
    const int row = threadIdx.x / 4;
    const int col = (threadIdx.x % 4) * 2;
    const int base = blockIdx.x * 16;
    const int stride = 3 * hidden;
    qkv += blockIdx.y * 64;
    out += blockIdx.y * 64;
    uint32_t q[4][4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int t = min(n - 1, base + row + (r % 2) * 8);
            q[k][r] = *reinterpret_cast<const uint32_t*>(qkv + t*stride + k*16 + col + (r/2)*8);
        }
    }
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[8][4] = {};
    for (int tile = 0; tile < n; tile += 16) {
        float z[2][4] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int t = min(n - 1, tile + row + h*8);
            const bf16* key = qkv + t*stride + hidden + col;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t* b = reinterpret_cast<const uint32_t*>(key + k*16);
                mma_m16n8k16_bf16(z[h][0], z[h][1], z[h][2], z[h][3],
                                  q[k][0], q[k][1], q[k][2], q[k][3], b[0], b[4]);
            }
        }
        uint32_t p[4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float maximum = maxima[r];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float& a = z[j/2][r*2 + j%2];
                a = tile + col + (j/2)*8 + j%2 < n ? a * 0.125f : -INFINITY;
                maximum = fmaxf(maximum, a);
            }
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
            float factor = __expf(maxima[r] - maximum);
            maxima[r] = maximum;
            float sum = 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                float a = __expf(z[h][r*2] - maximum);
                float b = __expf(z[h][r*2+1] - maximum);
                sum += a+b;
                p[2*h+r] = pair_bits(__float2bfloat16(a), __float2bfloat16(b));
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sums[r] = factor * sums[r] + sum;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc[k][r*2] *= factor;
                acc[k][r*2+1] *= factor;
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const bf16* v = qkv + hidden*2 + 8*k + row;
            uint32_t b[2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int t = tile + col + 8*h;
                b[h] = t + 1 < n ? pair_bits(v[t*stride], v[(t+1)*stride]) : 0;
            }
            mma_m16n8k16_bf16(acc[k][0], acc[k][1], acc[k][2], acc[k][3],
                              p[0], p[1], p[2], p[3], b[0], b[1]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int t = base + row + r*8;
        if (t >= n) continue;
        float inv = 1.f / sums[r];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            auto* dst = reinterpret_cast<__nv_bfloat162*>(out + t*hidden + 8*k + col);
            *dst = __floats2bfloat162_rn(acc[k][r*2] * inv, acc[k][r*2+1] * inv);
        }
    }
}

struct Affine {
    DeviceBuf weight, bias;
    int in, out;
};
struct Block { Affine norm1, qkv, proj, norm2, up, down; };
struct Merger { Affine norm, up, down; };

struct Encoder {
    PerfuseCudaVisionConfig cfg{};
    int hidden, intermediate, output, side;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    nvjpegHandle_t jpeg = nullptr;
    nvjpegJpegState_t decoder = nullptr;
    Affine patch;
    DeviceBuf positions;
    std::vector<Block> blocks;
    Merger mergers[4];

    struct Upload {
        PinnedBuf buffer;
        cudaEvent_t copied = nullptr;
        ~Upload() { if (copied) cudaEventDestroy(copied); }
    };
    std::vector<std::unique_ptr<Upload>> uploads;

    ~Encoder() {
        if (stream) cudaStreamSynchronize(stream);
        if (decoder) nvjpegJpegStateDestroy(decoder);
        if (jpeg) nvjpegDestroy(jpeg);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
    }

    template<class Model>
    void init(Model& model) {
        hidden = cfg.hidden_size;
        intermediate = cfg.intermediate_size;
        output = model.cfg.hidden_size;
        side = int(std::sqrt(cfg.num_position_embeddings));
        if (cfg.patch_size != 16 || cfg.merge_size != 2 || cfg.num_heads * 64ULL != cfg.hidden_size ||
            side * side != cfg.num_position_embeddings || model.cfg.head_dim != 128 ||
            model.cfg.num_hidden_layers < 3 || !cfg.depth || cfg.deepstack[2] >= cfg.depth) {
            throw std::runtime_error("unsupported Qwen3-VL encoder dimensions");
        }
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create media stream");
        check_cublas(cublasCreate(&blas), "create vision cuBLAS");
        check_cublas(cublasSetStream(blas, stream), "set media stream");
        check_jpeg(nvjpegCreateEx(NVJPEG_BACKEND_GPU_HYBRID_DEVICE, nullptr, nullptr, 0, &jpeg), "create nvJPEG");
        check_jpeg(nvjpegJpegStateCreate(jpeg, &decoder), "create JPEG decoder");
        check_jpeg(nvjpegDecodeBatchedInitialize(jpeg, decoder, 1, 1, NVJPEG_OUTPUT_RGBI), "init JPEG decoder");

        const std::string root = "model.visual.";
        auto load = [&](const std::string& key, int out, int in = 0) {
            DeviceBuf weight = in ? model.take_weight(key + ".weight", {out, in})
                                  : model.take_weight(key + ".weight", {out});
            return Affine{std::move(weight), model.take_weight(key + ".bias", {out}), in, out};
        };
        patch = {model.take_weight(root + "patch_embed.proj.weight", {hidden, 3, 2, 16, 16}),
                 model.take_weight(root + "patch_embed.proj.bias", {hidden}), 1536, hidden};
        positions = model.take_weight(root + "pos_embed.weight", {side * side, hidden});
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto key = root + "blocks." + std::to_string(i) + ".";
            blocks.push_back({load(key + "norm1", hidden), load(key + "attn.qkv", 3*hidden, hidden),
                              load(key + "attn.proj", hidden, hidden), load(key + "norm2", hidden),
                              load(key + "mlp.linear_fc1", intermediate, hidden),
                              load(key + "mlp.linear_fc2", hidden, intermediate)});
        }
        for (int i = 0; i < 4; ++i) {
            auto key = root + (i ? "deepstack_merger_list." + std::to_string(i - 1) + "." : "merger.");
            mergers[i] = {load(key + "norm", i ? 4*hidden : hidden),
                          load(key + "linear_fc1", 4*hidden, 4*hidden), load(key + "linear_fc2", output, 4*hidden)};
        }
    }

    Upload& staging() {
        for (auto& slot : uploads) {
            auto rc = cudaEventQuery(slot->copied);
            if (rc == cudaSuccess) return *slot;
            if (rc != cudaErrorNotReady) check_cuda(rc, "query image transfer");
        }
        auto slot = std::make_unique<Upload>();
        check_cuda(cudaEventCreateWithFlags(&slot->copied, cudaEventDisableTiming), "create image transfer event");
        uploads.push_back(std::move(slot));
        return *uploads.back();
    }

    void decode(const uint8_t* bytes, size_t length, int rows, int cols, bf16* dst) {
        int channels, w[4], h[4];
        nvjpegChromaSubsampling_t sampling;
        check_jpeg(nvjpegGetImageInfo(jpeg, bytes, length, &channels, &sampling, w, h), "read JPEG header");
        if ((channels != 1 && channels != 3) || w[0] <= 0 || h[0] <= 0 ||
            int64_t(w[0]) * h[0] > 67108864) throw std::runtime_error("invalid JPEG dimensions");

        Scratch pixels(stream, size_t(w[0]) * h[0] * 3);
        auto& slot = staging();
        slot.buffer.ensure(length);
        std::memcpy(slot.buffer.ptr, bytes, length);
        // The device decoder may inspect the bitstream before earlier work on
        // its stream completes. A mapped pinned buffer is immediately readable
        // and stays live until the decoder has consumed the compressed bytes.
        uint8_t* src = nullptr;
        check_cuda(cudaHostGetDevicePointer(&src, slot.buffer.ptr, 0), "map JPEG input");
        nvjpegImage_t image{};
        image.channel[0] = pixels.as<uint8_t>();
        image.pitch[0] = w[0] * 3;
        auto rc = nvjpegDecodeBatched(jpeg, decoder, &src, &length, &image, stream);
        if (rc != NVJPEG_STATUS_SUCCESS) {
            check_cuda(cudaStreamSynchronize(stream), "drain failed JPEG");
            check_jpeg(nvjpegDecodeBatchedInitialize(jpeg, decoder, 1, 1, NVJPEG_OUTPUT_RGBI), "reset JPEG decoder");
            check_jpeg(rc, "decode JPEG");
        }
        check_cuda(cudaEventRecord(slot.copied, stream), "record JPEG consumption");
        patchify<<<rows*cols*4, 256, 0, stream>>>(image.channel[0], w[0], h[0], rows, cols, dst);
    }

    void norm(const Affine& op, int n, const bf16* in, bf16* out) {
        layer_norm<<<n, 256, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, op.out);
    }

    void linear(const Affine& op, int n, const bf16* in, bf16* out, float* tmp,
                Activation activation = Activation::None, bool residual = false) {
        const float one = 1, zero = 0;
        check_cublas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, op.out, n, op.in, &one,
            op.weight.ptr, CUDA_R_16BF, op.in, in, CUDA_R_16BF, op.in, &zero, tmp, CUDA_R_32F, op.out,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "vision projection");
        bias_act<<<n, 256, 0, stream>>>(tmp, op.bias.as<bf16>(), out, op.out, activation, residual);
    }

    void merge(int level, int n, const bf16* x, bf16* temp, bf16* work, float* tmp, bf16* dst) {
        const auto& m = mergers[level];
        norm(m.norm, level ? n/4 : n, x, temp);
        linear(m.up, n/4, temp, work, tmp, Activation::Gelu);
        linear(m.down, n/4, work, dst + size_t(level) * (n/4) * output, tmp);
    }

    std::unique_ptr<Features> encode(const uint8_t* bytes, size_t length, int rows, int cols) {
        if (!bytes || !length || rows <= 0 || cols <= 0 || int64_t(rows)*cols > 16384) {
            throw std::runtime_error("invalid image input");
        }
        auto features = std::make_unique<Features>(rows, cols, stream);
        const int n = rows * cols * 4;
        const size_t workspace = size_t(n) * std::max({1536, intermediate, 3*hidden, output/4 + 1});
        Scratch activations(stream, size_t(n) * hidden * 2 * sizeof(bf16));
        Scratch work(stream, workspace * sizeof(bf16));
        Scratch tmp(stream, workspace * sizeof(float));
        bf16* x = activations.as<bf16>();
        bf16* y = x + n*hidden;
        bf16* a = work.as<bf16>();
        float* t = tmp.as<float>();
        check_cuda(cudaMallocAsync(&features->data, size_t(n) * output * sizeof(bf16), stream), "allocate vision features");
        check_cuda(cudaEventCreateWithFlags(&features->ready, cudaEventDisableTiming), "create vision event");
        decode(bytes, length, rows, cols, a);
        linear(patch, n, a, x, t);
        add_position<<<n, 256, 0, stream>>>(x, positions.as<bf16>(), side, hidden, rows, cols);
        int level = 0;
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto& b = blocks[i];
            norm(b.norm1, n, x, y);
            linear(b.qkv, n, y, a, t);
            axial_rope<<<n, 256, 0, stream>>>(a, cols, hidden);
            attention<<<dim3((n + 15)/16, cfg.num_heads), 32, 0, stream>>>(a, y, n, hidden);
            linear(b.proj, n, y, x, t, Activation::None, true);
            norm(b.norm2, n, x, y);
            linear(b.up, n, y, a, t, Activation::GeluTanh);
            linear(b.down, n, a, x, t, Activation::None, true);
            if (level < 3 && i == cfg.deepstack[level]) {
                merge(++level, n, x, y, a, t, features->data);
            }
        }
        merge(0, n, x, y, a, t, features->data);
        check_cuda(cudaGetLastError(), "encode vision features");
        check_cuda(cudaEventRecord(features->ready, stream), "record vision event");
        return features;
    }
};
#endif
} // namespace vision
