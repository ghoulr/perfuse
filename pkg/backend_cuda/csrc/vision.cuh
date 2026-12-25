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

__global__ void inject_streams(float* streams, const bf16* plane, int hc, int width,
                               int cols, int first, ushort2* grid) {
    int token = first + blockIdx.x;
    if (grid && threadIdx.x == 0) grid[blockIdx.x] = make_ushort2(token / cols, token % cols);
    float* dst = streams + static_cast<size_t>(blockIdx.x) * hc * width;
    const bf16* src = plane + static_cast<size_t>(token) * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        float v = __bfloat162float(src[i]);
        for (int h = 0; h < hc; ++h) {
            dst[static_cast<size_t>(h) * width + i] = v;
        }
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

    void apply_streams(cudaStream_t stream, float* streams, int hc, int width) const {
        for (size_t i = 0; i < count; ++i) {
            const auto& s = slices[i];
            const auto& f = *images.at(s.id);
            inject_streams<<<s.count, 256, 0, stream>>>(
                streams + static_cast<size_t>(s.batch_offset) * hc * width,
                f.data, hc, width, f.cols, s.image_offset, grid + s.batch_offset);
        }
    }
};

#ifdef PERFUSE_NVJPEG

inline void check_jpeg(nvjpegStatus_t rc, const char* op) {
    if (rc == NVJPEG_STATUS_ALLOCATOR_FAILURE) {
        throw std::runtime_error(std::string(op) + ": nvJPEG out of memory");
    }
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

// Single-pass register-resident LayerNorm for widths divisible by 2*VEC_PAIRS*blockDim.x.
template<int VEC_PAIRS, int ITEMS>
__global__ void layer_norm_vec(const bf16* __restrict__ x, const bf16* __restrict__ weight,
                               const bf16* __restrict__ bias, bf16* __restrict__ y, int width) {
    struct alignas(VEC_PAIRS * 4) Vec { __nv_bfloat162 v[VEC_PAIRS]; };
    constexpr int ELEMS = VEC_PAIRS * 2;
    const auto* xv = reinterpret_cast<const Vec*>(x + size_t(blockIdx.x) * width);
    const auto* wv = reinterpret_cast<const Vec*>(weight);
    const auto* bv = reinterpret_cast<const Vec*>(bias);
    auto* yv = reinterpret_cast<Vec*>(y + size_t(blockIdx.x) * width);
    float vals[ITEMS][ELEMS];
    float sum = 0.f;
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        Vec v = xv[it * blockDim.x + threadIdx.x];
        #pragma unroll
        for (int k = 0; k < VEC_PAIRS; ++k) {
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
        for (int k = 0; k < ELEMS; ++k) {
            float d = vals[it][k] - mean;
            vals[it][k] = d;
            var += d * d;
        }
    }
    float inv = rsqrtf(reduce(var) / float(width) + 1e-6f);
    #pragma unroll
    for (int it = 0; it < ITEMS; ++it) {
        int idx = it * blockDim.x + threadIdx.x;
        Vec w = wv[idx], b = bv[idx], out;
        #pragma unroll
        for (int k = 0; k < VEC_PAIRS; ++k) {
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

template<int D>
__global__ void axial_rope(bf16* __restrict__ qkv, int cols, int hidden) {
    constexpr int HALF = D / 2;
    constexpr int QUARTER = D / 4;
    __shared__ float sh_s[HALF], sh_c[HALF];
    if (threadIdx.x < HALF) {
        int2 pos = patch_xy(blockIdx.x, cols);
        int j = threadIdx.x;
        int f = j < QUARTER ? j : (j - QUARTER);
        // -log2(10000) / QUARTER
        float angle = (j < QUARTER ? pos.y : pos.x) * exp2f((-13.287712379549449f / float(QUARTER)) * float(f));
        sincosf(angle, &sh_s[j], &sh_c[j]);
    }
    __syncthreads();
    auto* row2 = reinterpret_cast<__nv_bfloat162*>(qkv + size_t(blockIdx.x) * 3 * hidden);
    const int pairs = hidden >> 1;
    for (int i = threadIdx.x; i < pairs; i += blockDim.x) {
        int head = i / QUARTER;
        int p = i - head * QUARTER;
        int j = p << 1;
        int k = head * HALF + p;
        float2 a = __bfloat1622float2(row2[k]);
        float2 b = __bfloat1622float2(row2[k + QUARTER]);
        float s0 = sh_s[j], c0 = sh_c[j], s1 = sh_s[j + 1], c1 = sh_c[j + 1];
        row2[k]           = __floats2bfloat162_rn(a.x * c0 - b.x * s0, a.y * c1 - b.y * s1);
        row2[k + QUARTER] = __floats2bfloat162_rn(a.x * s0 + b.x * c0, a.y * s1 + b.y * c1);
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

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
    uint32_t addr = smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// 4-warp shared-memory FlashAttention for dense unmasked vision attention (head_dim=64 or 72).
// Overlaps cp.async K/V global loads with m16n8k16 tensor-core MMA and online softmax.
template<int D>
__global__ void attention(const bf16* __restrict__ qkv, bf16* __restrict__ out, int n, int hidden) {
    static_assert(D == 64 || D == 72);
    constexpr int WARPS = 4;
    constexpr int BM = WARPS * 16;
    constexpr int BN = 32;
    constexpr int K_SUBS = BN / 16;
    constexpr int DP = (D + 15) & ~15;
    constexpr int D_SUBS = DP / 16;
    constexpr int D_FULL = D / 16;
    constexpr int VECS = D / 8;
    constexpr int STRIDE = 72; // 144B (36 banks): 16B aligned and bank-conflict-free for D=64 and D=72
    constexpr int THREADS = WARPS * 32;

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
    uint32_t q[D_SUBS][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qr = min(n - 1, q_base + row + 8 * r);
        const auto* xp = reinterpret_cast<const uint32_t*>(Q_head + size_t(qr) * q_stride + col);
        #pragma unroll
        for (int j = 0; j < DP / 8; ++j) {
            q[j >> 1][r + 2 * (j & 1)] = (j < VECS) ? xp[j * 4] : 0u;
        }
    }

    auto load_tile = [&](bf16 (*smem)[STRIDE], const bf16* base_ptr, int tile_start, bool masked) {
        constexpr int TOTAL_VEC = BN * VECS;
        if (!masked) {
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VEC; idx += THREADS) {
                int r = idx / VECS;
                int c = (idx % VECS) * 8;
                cp_async_16(&smem[r][c], base_ptr + size_t(tile_start + r) * q_stride + c, true);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < TOTAL_VEC; idx += THREADS) {
                int r = idx / VECS;
                int c = (idx % VECS) * 8;
                int gr = tile_start + r;
                cp_async_16(&smem[r][c], base_ptr + size_t(min(gr, n - 1)) * q_stride + c, gr < n);
            }
        }
        attention::cp_async_commit();
    };

    attention::OnlineSoftmax<bf16, D> state;

    const int num_tiles = (n + BN - 1) / BN;
    const bool has_tail = (n % BN) != 0;
    load_tile(smem_k, K_head, 0, num_tiles == 1 && has_tail);
    attention::wait_for_tile();

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int tile_start = tile * BN;
        const bool last_tile = (tile + 1 == num_tiles);
        load_tile(smem_v, V_head, tile_start, last_tile && has_tail);

        float scores[K_SUBS * 2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int kr_off = ks * 16 + ((lane >> 4) * 8) + (lane & 7);
            #pragma unroll
            for (int d = 0; d < D_FULL; ++d) {
                const int kc_off = d * 16 + (((lane >> 3) & 1) * 8);
                uint32_t k0, k1, k2, k3;
                attention::ldmatrix_x4(k0, k1, k2, k3, &smem_k[kr_off][kc_off]);
                mma_m16n8k16<bf16>(scores[ks * 2],     q[d], k0, k1);
                mma_m16n8k16<bf16>(scores[ks * 2 + 1], q[d], k2, k3);
            }
            if constexpr (D % 16 != 0) {
                uint32_t k0, k2;
                ldmatrix_x2(k0, k2, &smem_k[ks * 16 + (lane & 15)][D_FULL * 16]);
                mma_m16n8k16<bf16>(scores[ks * 2],     q[D_FULL], k0, 0u);
                mma_m16n8k16<bf16>(scores[ks * 2 + 1], q[D_FULL], k2, 0u);
            }
        }

        uint32_t p[K_SUBS][4];
        if (!last_tile) {
            state.update(scores, p, [](int, int) { return true; });
        } else {
            state.update(scores, p, [&](int, int key) { return tile_start + key < n; });
        }
        attention::wait_for_tile();

        if (!last_tile) {
            load_tile(smem_k, K_head, (tile + 1) * BN, (tile + 2 == num_tiles) && has_tail);
        }

        #pragma unroll
        for (int ks = 0; ks < K_SUBS; ++ks) {
            const int vr_off = ks * 16 + (lane & 15);
            #pragma unroll
            for (int d = 0; d < D_FULL; ++d) {
                const int vc_off = d * 16 + ((lane >> 4) * 8);
                uint32_t v0, v1, v2, v3;
                attention::ldmatrix_x4_trans(v0, v1, v2, v3, &smem_v[vr_off][vc_off]);
                mma_m16n8k16<bf16>(state.acc[d * 2],     p[ks], v0, v1);
                mma_m16n8k16<bf16>(state.acc[d * 2 + 1], p[ks], v2, v3);
            }
            if constexpr (D % 16 != 0) {
                uint32_t v0, v1;
                ldmatrix_x2_trans(v0, v1, &smem_v[vr_off][D_FULL * 16]);
                mma_m16n8k16<bf16>(state.acc[D_FULL * 2], p[ks], v0, v1);
            }
        }

        if (!last_tile) attention::wait_for_tile();
    }
    state.store(O_head, q_base, n, hidden);
}

struct Affine {
    DeviceBuf weight, bias;
    int in = 0, out = 0;
    const void* host_weight = nullptr;
    size_t weight_bytes = 0;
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
    int hidden, intermediate, output, side, head_dim = 64, planes = 4;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    DeviceBuf lt_workspace;
    DeviceBuf staging;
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
    size_t attn_headroom_smem = 0;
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
        head_dim = cfg.num_heads ? int(cfg.hidden_size / cfg.num_heads) : 0;
        planes = 1 + int(cfg.deepstack_count);
        const uint32_t expected_deepstack = model.qwen4 ? 0u : 3u;
        if (cfg.patch_size != 16 || cfg.merge_size != 2 || !cfg.num_heads ||
            uint64_t(cfg.num_heads) * head_dim != cfg.hidden_size ||
            (head_dim != 64 && head_dim != 72) ||
            side * side != cfg.num_position_embeddings || !cfg.depth ||
            cfg.deepstack_count != expected_deepstack ||
            (cfg.deepstack_count == 3 &&
             (model.cfg.num_hidden_layers < 3 || cfg.deepstack[0] >= cfg.deepstack[1] ||
              cfg.deepstack[1] >= cfg.deepstack[2] || cfg.deepstack[2] >= cfg.depth)) ||
            (!model.qwen4 && model.cfg.head_dim != 128)) {
            throw std::runtime_error("unsupported vision encoder dimensions");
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

        size_t max_staged_bytes = 0;
        const std::string root = "model.visual.";
        auto load = [&](const std::string& key, int out, int in = 0, bool allow_offload = false) {
            const void* host_ptr = nullptr;
            size_t host_bytes = 0;
            DeviceBuf weight;
            if (allow_offload && in &&
                model.take_offloaded_vision_weight(key + ".weight", out, in, host_ptr, host_bytes)) {
                max_staged_bytes = std::max(max_staged_bytes, host_bytes);
            } else {
                weight = in ? model.take_weight(key + ".weight", {out, in})
                            : model.take_weight(key + ".weight", {out});
            }
            return Affine{std::move(weight), model.take_weight(key + ".bias", {out}), in, out, host_ptr, host_bytes};
        };
        patch = {model.take_weight(root + "patch_embed.proj.weight", {hidden, 3, 2, 16, 16}),
                 model.take_weight(root + "patch_embed.proj.bias", {hidden}), 1536, hidden};
        // Initialize cuBLASLt's BF16 heuristics at load time, even if all
        // text projections use EXL3 and never touch a dense plan.
        dense_plan(plans, lt, workspace, CUDA_R_16BF, {4, patch.out, patch.in, false, GemmKey::Bias}, patch.bias.ptr);
        positions = model.take_weight(root + "pos_embed.weight", {side * side, hidden});
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto key = root + "blocks." + std::to_string(i) + ".";
            blocks.push_back({load(key + "norm1", hidden),
                              load(key + "attn.qkv", 3*hidden, hidden, true),
                              load(key + "attn.proj", hidden, hidden, true),
                              load(key + "norm2", hidden),
                              load(key + "mlp.linear_fc1", intermediate, hidden, true),
                              load(key + "mlp.linear_fc2", hidden, intermediate, true)});
        }
        for (int i = 0; i < planes; ++i) {
            auto key = root + (i ? "deepstack_merger_list." + std::to_string(i - 1) + "." : "merger.");
            mergers[i] = {load(key + "norm", i ? 4*hidden : hidden),
                          load(key + "linear_fc1", 4*hidden, 4*hidden), load(key + "linear_fc2", output, 4*hidden)};
        }
        if (max_staged_bytes > 0) {
            staging.ensure(max_staged_bytes);
        }
        // Materialize lazily loaded vision kernels at load time; first-launch
        // function loading in the shared CUDA library otherwise serializes
        // higher-priority ASR and text streams behind a cold image.
        auto prepare = [](const void* fn) {
            cudaFuncAttributes attrs{};
            check_cuda(cudaFuncGetAttributes(&attrs, fn), "prepare vision kernel");
            return attrs;
        };
        prepare(reinterpret_cast<const void*>(patchify));
        prepare(reinterpret_cast<const void*>(add_position));
        prepare(reinterpret_cast<const void*>(layer_norm));
        if (hidden == 1024) {
            prepare(reinterpret_cast<const void*>(layer_norm_vec<4, 1>));
            if (planes > 1) prepare(reinterpret_cast<const void*>(layer_norm_vec<4, 2>));
        } else if (hidden == 1152) {
            prepare(reinterpret_cast<const void*>(layer_norm_vec<2, 3>));
        } else if (hidden == 4096) {
            prepare(reinterpret_cast<const void*>(layer_norm_vec<4, 2>));
        }
        prepare(reinterpret_cast<const void*>(gelu_exact_inplace));
        const void* attn_fn = nullptr;
        if (head_dim == 72) {
            prepare(reinterpret_cast<const void*>(axial_rope<72>));
            attn_fn = reinterpret_cast<const void*>(attention<72>);
        } else {
            prepare(reinterpret_cast<const void*>(axial_rope<64>));
            attn_fn = reinterpret_cast<const void*>(attention<64>);
        }
        const auto attn_attrs = prepare(attn_fn);
        if (model.qwen4) {
            prepare(reinterpret_cast<const void*>(inject_streams));
        } else if (model.use_exl3) {
            prepare(reinterpret_cast<const void*>(inject<float>));
        } else {
            prepare(reinterpret_cast<const void*>(inject<bf16>));
        }
        // Best-effort SM occupancy headroom during large vision attention so
        // higher-priority ASR and text kernels are more likely to co-schedule
        // instead of waiting for full-occupancy attention waves to retire.
        attn_headroom_smem = compute_attn_headroom(attn_fn, attn_attrs.sharedSizeBytes);
        // Prime cuBLASLt's BF16 execution path with the tiny m=4 plan created
        // above to avoid first-use initialization overhead during a cold image.
        {
            DeviceBuf warm_in, warm_out;
            warm_in.ensure(size_t(4) * patch.in * sizeof(bf16));
            warm_out.ensure(size_t(4) * patch.out * sizeof(bf16));
            check_cuda(cudaMemsetAsync(warm_in.ptr, 0, warm_in.bytes, stream), "zero vision warmup");
            linear(patch, 4, warm_in.as<bf16>(), warm_out.as<bf16>());
            check_cuda(cudaStreamSynchronize(stream), "warmup vision cuBLASLt");
        }
    }

    static size_t compute_attn_headroom(const void* fn, size_t static_smem) {
        int dev = 0, smem_per_sm = 0, max_smem_block = 0;
        check_cuda(cudaGetDevice(&dev), "query CUDA device");
        check_cuda(cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev),
                   "query SM shared memory");
        check_cuda(cudaDeviceGetAttribute(&max_smem_block, cudaDevAttrMaxSharedMemoryPerBlock, dev),
                   "query block shared memory");
        int base_blocks = 0;
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&base_blocks, fn, 128, 0),
                   "query vision attention occupancy");
        if (base_blocks < 4) return 0;
        const size_t target_total = ((size_t(smem_per_sm) / size_t(base_blocks)) + 1024u) & ~size_t(255u);
        if (target_total <= static_smem || target_total > size_t(max_smem_block)) return 0;
        const size_t dyn = target_total - static_smem;
        int capped = 0;
        check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&capped, fn, 128, dyn),
                   "query capped vision attention occupancy");
        return (capped >= 2 && capped < base_blocks) ? dyn : 0;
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
            layer_norm_vec<4, 1><<<n, 128, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, 1024);
        } else if (op.out == 1152) {
            layer_norm_vec<2, 3><<<n, 96, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, 1152);
        } else if (op.out == 4096) {
            layer_norm_vec<4, 2><<<n, 256, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, 4096);
        } else {
            layer_norm<<<n, 256, 0, stream>>>(in, op.weight.as<bf16>(), op.bias.as<bf16>(), out, op.out);
        }
    }

    void linear(const Affine& op, int n, const bf16* in, bf16* out,
                Activation activation = Activation::None, bool residual = false) {
        const void* weight_ptr = op.weight.ptr;
        if (op.host_weight) {
            check_cuda(cudaMemcpyAsync(staging.ptr, op.host_weight, op.weight_bytes,
                                       cudaMemcpyHostToDevice, stream),
                       "stage vision weight");
            weight_ptr = staging.ptr;
        }
        auto kind = activation == Activation::GeluTanh ? GemmKey::GeluBias : GemmKey::Bias;
        const auto& plan = dense_plan(plans, lt, workspace, CUDA_R_16BF,
                                      {n, op.out, op.in, residual, kind}, op.bias.ptr);
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                       &op.bias.ptr, sizeof(op.bias.ptr)), "set vision bias");
        const float alpha = 1.f, beta = residual ? 1.f : 0.f;
        check_cublas(cublasLtMatmul(lt, plan.op_desc, &alpha,
            weight_ptr, plan.a_desc, in, plan.b_desc, &beta,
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
        uint32_t level = 0;
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto& b = blocks[i];
            norm(b.norm1, n, x, y);
            linear(b.qkv, n, y, a);
            const size_t attn_smem = n > 4096 ? attn_headroom_smem : 0;
            if (head_dim == 72) {
                axial_rope<72><<<n, 256, 0, stream>>>(a, cols, hidden);
                attention<72><<<dim3((n + 63)/64, cfg.num_heads), 128, attn_smem, stream>>>(a, y, n, hidden);
            } else {
                axial_rope<64><<<n, 256, 0, stream>>>(a, cols, hidden);
                attention<64><<<dim3((n + 63)/64, cfg.num_heads), 128, attn_smem, stream>>>(a, y, n, hidden);
            }
            linear(b.proj, n, y, x, Activation::None, true);
            norm(b.norm2, n, x, y);
            linear(b.up, n, y, a, Activation::GeluTanh);
            linear(b.down, n, a, x, Activation::None, true);
            if (level < cfg.deepstack_count && i == cfg.deepstack[level]) {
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
        size_t outputs = size_t(rows) * cols * output * planes;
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
