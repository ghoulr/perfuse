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
    float w00 = (1-u)*(1-v), w01 = u*(1-v), w10 = (1-u)*v, w11 = u*v;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float position = w00 * float(table[(top * side + left) * width + i])
                       + w01 * float(table[(top * side + right) * width + i])
                       + w10 * float(table[(bottom * side + left) * width + i])
                       + w11 * float(table[(bottom * side + right) * width + i]);
        bf16& val = x[blockIdx.x * width + i];
        val = __hadd(val, __float2bfloat16(position));
    }
}

__device__ __forceinline__ float reduce(float x) {
    __shared__ float sums[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    x = warp_reduce_sum(x);
    if (lane == 0) sums[warp] = x;
    __syncthreads();
    x = lane < (blockDim.x >> 5) ? sums[lane] : 0.f;
    __syncthreads();
    return warp_reduce_sum(x);
}

// Single-pass register-resident LayerNorm for widths divisible by 8*blockDim.x.
template<int ITEMS>
__global__ void layer_norm_vec8(const bf16* __restrict__ x, const bf16* __restrict__ weight,
                                const bf16* __restrict__ bias, bf16* __restrict__ y, int width) {
    const auto* xv = reinterpret_cast<const Bf16x8*>(x + size_t(blockIdx.x) * width);
    const auto* wv = reinterpret_cast<const Bf16x8*>(weight);
    const auto* bv = reinterpret_cast<const Bf16x8*>(bias);
    auto* yv = reinterpret_cast<Bf16x8*>(y + size_t(blockIdx.x) * width);
    float vals[ITEMS][8];
    float sum = 0.f;
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        Bf16x8 v = xv[it * blockDim.x + threadIdx.x];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __bfloat1622float2(v.v[k]);
            vals[it][k * 2]     = f.x;
            vals[it][k * 2 + 1] = f.y;
            sum += f.x + f.y;
        }
    }
    float mean = reduce(sum) / float(width);
    float var = 0.f;
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float d = vals[it][k] - mean;
            vals[it][k] = d;
            var += d * d;
        }
    }
    float inv = rsqrtf(reduce(var) / float(width) + 1e-6f);
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        int idx = it * blockDim.x + threadIdx.x;
        Bf16x8 w = wv[idx], b = bv[idx], out;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 wf = __bfloat1622float2(w.v[k]);
            float2 bf = __bfloat1622float2(b.v[k]);
            float o0 = vals[it][k * 2]     * inv * wf.x + bf.x;
            float o1 = vals[it][k * 2 + 1] * inv * wf.y + bf.y;
            out.v[k] = __floats2bfloat162_rn(o0, o1);
        }
        yv[idx] = out;
    }
}

__global__ void layer_norm(const bf16* x, const bf16* weight, const bf16* bias, bf16* y, int width) {
    x += size_t(blockIdx.x) * width;
    y += size_t(blockIdx.x) * width;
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

__global__ void gelu_exact_inplace(bf16* data, size_t n) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n / 8) return;
    auto* dv = reinterpret_cast<Bf16x8*>(data);
    Bf16x8 v = dv[idx];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 u = __bfloat1622float2(v.v[k]);
        float a = 0.5f * u.x * (1.f + erff(0.70710678f * u.x));
        float b = 0.5f * u.y * (1.f + erff(0.70710678f * u.y));
        v.v[k] = __floats2bfloat162_rn(a, b);
    }
    dv[idx] = v;
}

__global__ void axial_rope(bf16* __restrict__ qkv, int cols, int hidden) {
    __shared__ float sh_s[32], sh_c[32];
    if (threadIdx.x < 32) {
        int2 pos = patch_xy(blockIdx.x, cols);
        int j = threadIdx.x;
        float angle = (j < 16 ? pos.y : pos.x) * exp2f(-0.8304820237f * (j & 15));
        sincosf(angle, &sh_s[j], &sh_c[j]);
    }
    __syncthreads();
    auto* row2 = reinterpret_cast<__nv_bfloat162*>(qkv + size_t(blockIdx.x) * 3 * hidden);
    const int pairs = hidden >> 1;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        int j = (i & 15) << 1;
        int k = (i >> 4) * 32 + (i & 15);
        float2 a = __bfloat1622float2(row2[k]);
        float2 b = __bfloat1622float2(row2[k + 16]);
        float s0 = sh_s[j], c0 = sh_c[j], s1 = sh_s[j + 1], c1 = sh_c[j + 1];
        row2[k]      = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
        row2[k + 16] = __floats2bfloat162_rn(a.x * s0 + b.x * c0, a.y * s1 + b.y * c1);
    }
}

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_16(void* dst_smem, const void* src_gmem, bool valid) {
    if (valid) {
        uint32_t addr = smem_addr(dst_smem);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
    } else {
        *reinterpret_cast<uint4*>(dst_smem) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    uint32_t addr = smem_addr(smem);
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    uint32_t addr = smem_addr(smem);
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// 4-warp shared-memory FlashAttention for dense unmasked head_dim=64 vision attention.
// Overlaps cp.async K/V global loads with m16n8k16 tensor-core MMA and online softmax.
__global__ void attention(const bf16* __restrict__ qkv, bf16* __restrict__ out, int n, int hidden) {
    constexpr int WARPS = 4;
    constexpr int BM = WARPS * 16;
    constexpr int BN = 32;
    constexpr int K_SUBS = BN / 16;
    constexpr int D = 64;
    constexpr int STRIDE = 72; // 144 bytes/row: 16B aligned, bank-conflict-free for ldmatrix
    constexpr int THREADS = WARPS * 32;
    constexpr float scale_log2 = 0.125f * 1.44269504089f;

    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_base = blockIdx.x * BM + warp * 16;
    const int q_stride = hidden * 3;

    const bf16* Q_head = qkv + head * D;
    const bf16* K_head = qkv + hidden + head * D;
    const bf16* V_head = qkv + hidden * 2 + head * D;
    bf16* O_head = out + head * D;

    __shared__ __align__(16) bf16 smem_k[BN][STRIDE];
    __shared__ __align__(16) bf16 smem_v[BN][STRIDE];

    const int row = lane >> 2;
    const int col = (lane & 3) * 2;
    uint32_t q[4][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qr = min(n - 1, q_base + row + 8 * r);
        const auto* xp = reinterpret_cast<const uint32_t*>(Q_head + size_t(qr) * q_stride + col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) q[j >> 1][r + 2 * (j & 1)] = xp[j * 4];
    }

    auto load_tile = [&](bf16 (*smem)[STRIDE], const bf16* base_ptr, int tile_start) {
        constexpr int TOTAL_VEC = BN * 8;
        #pragma unroll
        for (int idx = tid; idx < TOTAL_VEC; idx += THREADS) {
            int r = idx >> 3;
            int c = (idx & 7) << 3;
            int gr = tile_start + r;
            cp_async_16(&smem[r][c], base_ptr + size_t(min(gr, n-1)) * q_stride + c, gr < n);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    float maxima[2] = {-INFINITY, -INFINITY};
    float sums[2] = {0.f, 0.f};
    float acc[8][4] = {};

    const int num_tiles = (n + BN - 1) / BN;
    load_tile(smem_k, K_head, 0);
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    __syncthreads();

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int tile_start = tile * BN;
        load_tile(smem_v, V_head, tile_start);

        float scores[K_SUBS * 2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int kr_off = ks * 16 + ((lane >> 4) * 8) + (lane & 7);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int kc_off = d * 16 + (((lane >> 3) & 1) * 8);
                uint32_t k0, k1, k2, k3;
                ldmatrix_x4(k0, k1, k2, k3, &smem_k[kr_off][kc_off]);
                mma_m16n8k16<bf16>(scores[ks * 2],     q[d], k0, k1);
                mma_m16n8k16<bf16>(scores[ks * 2 + 1], q[d], k2, k3);
            }
        }

        uint32_t p[K_SUBS][4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float m_new = maxima[r];
            #pragma unroll
            for (int ks = 0; ks < K_SUBS; ++ks) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float& a = scores[ks * 2 + (j >> 1)][2 * r + (j & 1)];
                    int pos = tile_start + ks * 16 + col + 8 * (j >> 1) + (j & 1);
                    a = (pos < n) ? (a * scale_log2) : -INFINITY;
                    m_new = fmaxf(m_new, a);
                }
            }
            m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 1));
            m_new = fmaxf(m_new, __shfl_xor_sync(0xffffffff, m_new, 2));
            float factor = exp2f(maxima[r] - m_new);
            maxima[r] = m_new;
            float row_sum = 0.f;
            #pragma unroll
            for (int ks = 0; ks < K_SUBS; ++ks) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float a = exp2f(scores[ks * 2 + h][2 * r] - m_new);
                    float b = exp2f(scores[ks * 2 + h][2 * r + 1] - m_new);
                    row_sum += a + b;
                    p[ks][2 * h + r] = pair_bits(bf16(a), bf16(b));
                }
            }
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 1);
            row_sum += __shfl_xor_sync(0xffffffff, row_sum, 2);
            sums[r] = factor * sums[r] + row_sum;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j][2 * r]     *= factor;
                acc[j][2 * r + 1] *= factor;
            }
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        if (tile + 1 < num_tiles) {
            load_tile(smem_k, K_head, (tile + 1) * BN);
        }

        #pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int vr_off = ks * 16 + (lane & 15);
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const int vc_off = d * 16 + ((lane >> 4) * 8);
                uint32_t v0, v1, v2, v3;
                ldmatrix_x4_trans(v0, v1, v2, v3, &smem_v[vr_off][vc_off]);
                mma_m16n8k16<bf16>(acc[d * 2],     p[ks], v0, v1);
                mma_m16n8k16<bf16>(acc[d * 2 + 1], p[ks], v2, v3);
            }
        }

        if (tile + 1 < num_tiles) {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qr = q_base + row + 8 * r;
        if (qr >= n) continue;
        float inv = 1.f / sums[r];
        auto* dst = reinterpret_cast<uint32_t*>(O_head + size_t(qr) * hidden + col);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j * 4] = pair_bits(bf16(acc[j][2 * r] * inv), bf16(acc[j][2 * r + 1] * inv));
        }
    }
}

struct Affine {
    DeviceBuf weight, bias;
    int in, out;
};
struct Block { Affine norm1, qkv, proj, norm2, up, down; };
struct Merger { Affine norm, up, down; };

// A decoder keeps its compressed stream, state and work buffers until
// the media stream reaches the completion event, including on errors.
struct DecodeSlot {
    nvjpegJpegStream_t input = nullptr;
    nvjpegJpegState_t state = nullptr;
    nvjpegBufferPinned_t pinned = nullptr;
    nvjpegBufferDevice_t device = nullptr;
    nvjpegImage_t image{};
    cudaEvent_t done = nullptr;
    bool failed = false;

    ~DecodeSlot() {
        if (done) cudaEventDestroy(done);
        if (state) nvjpegJpegStateDestroy(state);
        if (device) nvjpegBufferDeviceDestroy(device);
        if (pinned) nvjpegBufferPinnedDestroy(pinned);
        if (input) nvjpegJpegStreamDestroy(input);
    }

    void init(nvjpegHandle_t jpeg, nvjpegJpegDecoder_t decoder) {
        check_jpeg(nvjpegJpegStreamCreate(jpeg, &input), "create JPEG input");
        check_jpeg(nvjpegDecoderStateCreate(jpeg, decoder, &state), "create JPEG state");
        check_jpeg(nvjpegBufferPinnedCreate(jpeg, nullptr, &pinned), "create JPEG staging");
        check_jpeg(nvjpegBufferDeviceCreate(jpeg, nullptr, &device), "create JPEG workspace");
        check_jpeg(nvjpegStateAttachPinnedBuffer(state, pinned), "attach JPEG staging");
        check_jpeg(nvjpegStateAttachDeviceBuffer(state, device), "attach JPEG workspace");
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create JPEG event");
    }
};

struct Encoder {
    static constexpr size_t workspace = 8UL << 20;
    PerfuseCudaVisionConfig cfg{};
    int hidden, intermediate, output, side;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    DeviceBuf lt_workspace;
    nvjpegHandle_t jpeg = nullptr;
    Affine patch;
    DeviceBuf positions;
    std::vector<Block> blocks;
    Merger mergers[4];

    nvjpegJpegDecoder_t decoder = nullptr;
    nvjpegDecodeParams_t params = nullptr;
    std::unique_ptr<DecodeSlot> slots[2];
    int next_slot = 0;
    cudaError_t record_error = cudaSuccess;
    GemmCache plans;
    std::unique_ptr<Scratch> storage;
    int high_water = 0;
    std::unordered_map<uint64_t, GraphEntry> graphs;

    ~Encoder() {
        storage.reset();
        if (stream) cudaStreamSynchronize(stream);
        graphs.clear();
        plans.clear();
        for (auto& slot : slots) slot.reset();
        if (params) nvjpegDecodeParamsDestroy(params);
        if (decoder) nvjpegDecoderDestroy(decoder);
        if (jpeg) nvjpegDestroy(jpeg);
        if (lt) cublasLtDestroy(lt);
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
        check_cublas(cublasLtCreate(&lt), "create vision cuBLASLt");
        lt_workspace.ensure(workspace);
        check_jpeg(nvjpegCreateSimple(&jpeg), "create nvJPEG");
        check_jpeg(nvjpegDecoderCreate(jpeg, NVJPEG_BACKEND_GPU_HYBRID, &decoder), "create GPU JPEG decoder");
        check_jpeg(nvjpegDecodeParamsCreate(jpeg, &params), "create JPEG parameters");
        check_jpeg(nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_RGBI), "set JPEG output");
        // Avoid synchronous reallocations when successive images vary in size.
        check_jpeg(nvjpegSetPinnedMemoryPadding(1UL << 20, jpeg), "reserve JPEG staging");
        check_jpeg(nvjpegSetDeviceMemoryPadding(4UL << 20, jpeg), "reserve JPEG device buffers");
        for (auto& slot : slots) {
            slot = std::make_unique<DecodeSlot>();
            slot->init(jpeg, decoder);
        }

        const std::string root = "model.visual.";
        auto load = [&](const std::string& key, int out, int in = 0) {
            DeviceBuf weight = in ? model.take_weight(key + ".weight", {out, in})
                                  : model.take_weight(key + ".weight", {out});
            return Affine{std::move(weight), model.take_weight(key + ".bias", {out}), in, out};
        };
        patch = {model.take_weight(root + "patch_embed.proj.weight", {hidden, 3, 2, 16, 16}),
                 model.take_weight(root + "patch_embed.proj.bias", {hidden}), 1536, hidden};
        // Initialize cuBLASLt's BF16 heuristics at load time, even if all
        // text projections use EXL3 and never touch a dense plan.
        dense_plan(plans, lt, workspace, CUDA_R_16BF, {4, patch.out, patch.in, false, GemmKey::Bias}, patch.bias.ptr);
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

    // The oldest decoder is always first to become reusable on this stream.
    bool available() const {
        check_cuda(record_error, "record JPEG event");
        auto rc = cudaEventQuery(slots[next_slot]->done);
        if (rc == cudaErrorNotReady) return false;
        check_cuda(rc, "query JPEG event");
        return true;
    }

    DecodeSlot& acquire_decoder() {
        auto& slot = slots[next_slot];
        // The actor checks availability before submitting. Direct multi-image
        // callers may need to wait for just the oldest JPEG to finish.
        if (!available()) check_cuda(cudaEventSynchronize(slot->done), "wait for JPEG decoder");
        if (slot->failed) {
            auto replacement = std::make_unique<DecodeSlot>();
            replacement->init(jpeg, decoder);
            slot = std::move(replacement);
        }
        return *slot;
    }

    void decode(const uint8_t* bytes, size_t length, int rows, int cols, bf16* dst) {
        auto& slot = acquire_decoder();
        // Save the compressed bytes in the slot. The caller releases its
        // buffer on return, before the GPU has necessarily read the stream.
        check_jpeg(nvjpegJpegStreamParse(jpeg, bytes, length, 0, 1, slot.input), "parse JPEG");
        unsigned width, height, channels;
        check_jpeg(nvjpegJpegStreamGetFrameDimensions(slot.input, &width, &height), "read JPEG size");
        check_jpeg(nvjpegJpegStreamGetComponentsNum(slot.input, &channels), "read JPEG channels");
        if ((channels != 1 && channels != 3) || !width || !height || uint64_t(width)*height > 67108864) {
            throw std::runtime_error("invalid JPEG dimensions");
        }
        Scratch pixels(stream, size_t(width)*height*3);
        auto& image = slot.image;
        image = {};
        image.channel[0] = pixels.as<uint8_t>();
        image.pitch[0] = width*3;
        auto rc = nvjpegDecodeJpeg(jpeg, decoder, slot.state, slot.input, &image, params, stream);
        slot.failed = rc != NVJPEG_STATUS_SUCCESS;
        // If the event cannot be recorded, its old value is unsafe. Retain
        // both slots until teardown drains the stream in that case.
        record_error = cudaEventRecord(slot.done, stream);
        check_cuda(record_error, "record JPEG event");
        next_slot ^= 1;
        check_jpeg(rc, "decode JPEG");
        patchify<<<rows*cols*4, 256, 0, stream>>>(image.channel[0], width, height, rows, cols, dst);
    }

    void norm(const Affine& op, int n, const bf16* in, bf16* out) {
        if (op.out == 1024) {
            layer_norm_vec8<1><<<n, 128, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, 1024);
        } else if (op.out == 4096) {
            layer_norm_vec8<2><<<n, 256, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, 4096);
        } else {
            layer_norm<<<n, 256, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, op.out);
        }
    }

    void linear(const Affine& op, int n, const bf16* in, bf16* out,
                Activation activation = Activation::None, bool residual = false) {
        auto kind = activation == Activation::GeluTanh ? GemmKey::GeluBias : GemmKey::Bias;
        const auto& plan = dense_plan(plans, lt, workspace, CUDA_R_16BF,
                                      {n, op.out, op.in, residual, kind}, op.bias.ptr);
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                       &op.bias.ptr, sizeof(op.bias.ptr)), "set vision bias");
        const float alpha = 1.f, beta = residual ? 1.f : 0.f;
        check_cublas(cublasLtMatmul(lt, plan.op_desc, &alpha,
            op.weight.ptr, plan.a_desc, in, plan.b_desc, &beta,
            out, plan.c_desc, out, plan.c_desc, &plan.algo,
            lt_workspace.ptr, workspace, stream), "vision projection");
        if (activation == Activation::Gelu) {
            size_t total = size_t(n) * op.out;
            size_t work_items = total / 8;
            gelu_exact_inplace<<<int((work_items + 255) / 256), 256, 0, stream>>>(out, total);
        }
    }

    void merge(int level, int n, const bf16* x, bf16* temp, bf16* work, bf16* dst) {
        const auto& m = mergers[level];
        norm(m.norm, level ? n/4 : n, x, temp);
        linear(m.up, n/4, temp, work, Activation::Gelu);
        linear(m.down, n/4, work, dst + size_t(level) * (n/4) * output);
    }

    void run_transformer(int rows, int cols, bf16* x, bf16* y, bf16* a, bf16* dst) {
        const int n = rows * cols * 4;
        linear(patch, n, a, x);
        add_position<<<n, 256, 0, stream>>>(x, positions.as<bf16>(), side, hidden, rows, cols);
        int level = 0;
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto& b = blocks[i];
            norm(b.norm1, n, x, y);
            linear(b.qkv, n, y, a);
            axial_rope<<<n, 256, 0, stream>>>(a, cols, hidden);
            attention<<<dim3((n + 63)/64, cfg.num_heads), 128, 0, stream>>>(a, y, n, hidden);
            linear(b.proj, n, y, x, Activation::None, true);
            norm(b.norm2, n, x, y);
            linear(b.up, n, y, a, Activation::GeluTanh);
            linear(b.down, n, a, x, Activation::None, true);
            if (level < 3 && i == cfg.deepstack[level]) {
                merge(++level, n, x, y, a, dst);
            }
        }
        merge(0, n, x, y, a, dst);
    }

    void launch_graph(int rows, int cols, bf16* x, bf16* y, bf16* work, bf16* dst) {
        uint64_t key = (uint64_t(rows) << 32) | uint32_t(cols);
        auto it = graphs.find(key);
        if (it == graphs.end()) {
            // Destroying a graph does not cancel prior asynchronous launches.
            if (graphs.size() == 16) graphs.erase(graphs.begin());
            GraphEntry entry;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin vision capture");
            try {
                run_transformer(rows, cols, x, y, work, dst);
            } catch (...) {
                cudaStreamEndCapture(stream, &entry.graph);
                throw;
            }
            check_cuda(cudaStreamEndCapture(stream, &entry.graph), "end vision capture");
            check_cuda(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0), "instantiate vision graph");
            it = graphs.emplace(key, std::move(entry)).first;
        }
        check_cuda(cudaGraphLaunch(it->second.exec, stream), "launch vision graph");
    }

    std::unique_ptr<Features> encode(const uint8_t* bytes, size_t length, int rows, int cols) {
        if (!bytes || !length || rows <= 0 || cols <= 0 || int64_t(rows)*cols > 16384) {
            throw std::runtime_error("invalid image input");
        }
        auto features = std::make_unique<Features>(rows, cols, stream);
        int n = rows*cols*4;
        size_t work = size_t(n)*std::max({1536, intermediate, 3*hidden});
        size_t outputs = size_t(n)*output;
        size_t width = size_t(n)*hidden;
        check_cuda(cudaMallocAsync(&features->data, outputs*sizeof(bf16), stream), "allocate vision features");
        check_cuda(cudaEventCreateWithFlags(&features->ready, cudaEventDisableTiming), "create vision event");

        // Captured pointers stay valid across submissions. Replacement and
        // release are ordered after earlier launches on the media stream.
        bool capture = n <= 8192;
        std::unique_ptr<Scratch> transient;
        size_t capacity = 2*width + work;
        if (capture && n > high_water) {
            graphs.clear();
            storage = std::make_unique<Scratch>(stream, (capacity+outputs)*sizeof(bf16));
            high_water = n;
        }
        if (!capture) transient = std::make_unique<Scratch>(stream, capacity*sizeof(bf16));
        auto* x = (capture ? storage : transient)->as<bf16>();
        auto* y = x + width;
        auto* activation = y + width;
        auto* dst = capture ? x + capacity : features->data;
        decode(bytes, length, rows, cols, activation);
        if (plans.size() >= 256) plans.clear();
        if (capture) {
            launch_graph(rows, cols, x, y, activation, dst);
            check_cuda(cudaMemcpyAsync(features->data, dst, outputs*sizeof(bf16), cudaMemcpyDeviceToDevice, stream),
                       "publish vision features");
        } else {
            run_transformer(rows, cols, x, y, activation, dst);
        }
        check_cuda(cudaGetLastError(), "encode vision features");
        check_cuda(cudaEventRecord(features->ready, stream), "record vision event");
        return features;
    }
};
#endif
} // namespace vision
