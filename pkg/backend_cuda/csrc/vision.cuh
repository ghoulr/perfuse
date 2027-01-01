#pragma once

// The image stream produces four device-resident planes. Plane zero replaces
// the image placeholders. Planes 1..3 are added after the first text layers.
namespace vision {
using bf16 = __nv_bfloat16;

struct Features {
    bf16* data = nullptr;
    int rows, cols;
    cudaStream_t stream;

    Features(int rows, int cols, cudaStream_t stream) : rows(rows), cols(cols), stream(stream) {}
    Features(const Features&) = delete;
    ~Features() {
        if (data) cudaFreeAsync(data, stream);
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

#if defined(PERFUSE_NVJPEG) || defined(PERFUSE_LIBJPEG)

#ifdef PERFUSE_NVJPEG
inline void check_jpeg(nvjpegStatus_t rc, const char* op) {
    if (rc == NVJPEG_STATUS_ALLOCATOR_FAILURE) {
        throw std::runtime_error(std::string(op) + ": nvJPEG out of memory");
    }
    if (rc != NVJPEG_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(op) + ": nvJPEG status " + std::to_string(rc));
    }
}
#endif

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

__global__ void patchify(const uint8_t* rgb, int width, int height, int rows, int cols,
                         bf16* out, int patch_offset) {
    int patch = patch_offset + blockIdx.x;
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
        int k = (blockIdx.x * 3 + c) * 512 + threadIdx.x;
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
__global__ void axial_rope(bf16* __restrict__ data, int cols,
                           int row_stride, int width_elems) {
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
    auto* row2 = reinterpret_cast<__nv_bfloat162*>(data + size_t(blockIdx.x) * row_stride);
    const int pairs = width_elems >> 2;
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

#if !defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
#endif

__device__ __forceinline__ void cp_async_16(void* dst_smem, const void* src_gmem, bool valid) {
    if (valid) {
#if defined(__HIP_PLATFORM_AMD__)
        *reinterpret_cast<uint4*>(dst_smem) = *reinterpret_cast<const uint4*>(src_gmem);
#else
        uint32_t addr = smem_addr(dst_smem);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(addr), "l"(src_gmem));
#endif
    } else {
        *reinterpret_cast<uint4*>(dst_smem) = make_uint4(0, 0, 0, 0);
    }
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane >> 2;
    const int col_pair = lane & 3;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t src0 = __shfl_sync(0xffffffffu, p, row);
    const uintptr_t src1 = __shfl_sync(0xffffffffu, p, 8 + row);
    r0 = reinterpret_cast<const uint32_t*>(src0)[col_pair];
    r1 = reinterpret_cast<const uint32_t*>(src1)[col_pair];
#else
    uint32_t addr = smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    ldmatrix_x2(r0, r1, ptr);
    r0 = attention::transpose(r0);
    r1 = attention::transpose(r1);
#else
    uint32_t addr = smem_addr(ptr);
    asm volatile("ldmatrix.sync.aligned.x2.trans.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#endif
}

// 4-warp shared-memory FlashAttention for dense unmasked vision attention (head_dim=64 or 72).
// Overlaps cp.async K/V global loads with m16n8k16 tensor-core MMA and online softmax.
template<int D>
__global__ void attention(const bf16* __restrict__ q_ptr, const bf16* __restrict__ k_ptr,
                          const bf16* __restrict__ v_ptr, bf16* __restrict__ out,
                          int n, int q_stride, int out_stride) {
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

    const bf16* Q_head = q_ptr + head * D;
    const bf16* K_head = k_ptr + head * D;
    const bf16* V_head = v_ptr + head * D;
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
    state.store(O_head, q_base, n, out_stride);
}

struct Affine {
    DeviceBuf weight, bias;
    int in = 0, out = 0;
    const void* host_weight = nullptr;
    size_t weight_bytes = 0;
    std::unordered_map<uint32_t, DeviceBuf> loras;
};
struct Block { Affine norm1, qkv, proj, norm2, up, down; };
struct Merger { Affine norm, up, down; };

// A decoder keeps its compressed stream, state and work buffers until
// the media stream reaches the completion event, including on errors.
struct DecodeSlot {
#ifdef PERFUSE_NVJPEG
    nvjpegJpegStream_t input = nullptr;
    nvjpegJpegState_t state = nullptr;
    nvjpegBufferPinned_t pinned = nullptr;
    nvjpegBufferDevice_t device = nullptr;
    nvjpegImage_t image{};
    bool failed = false;
#endif
    PinnedBuf host_rgb;
    cudaEvent_t done = nullptr;

    ~DecodeSlot() {
        if (done) cudaEventDestroy(done);
#ifdef PERFUSE_NVJPEG
        if (state) nvjpegJpegStateDestroy(state);
        if (device) nvjpegBufferDeviceDestroy(device);
        if (pinned) nvjpegBufferPinnedDestroy(pinned);
        if (input) nvjpegJpegStreamDestroy(input);
#endif
    }

#ifdef PERFUSE_NVJPEG
    void init(nvjpegHandle_t jpeg, nvjpegJpegDecoder_t decoder) {
        check_jpeg(nvjpegJpegStreamCreate(jpeg, &input), "create JPEG input");
        check_jpeg(nvjpegDecoderStateCreate(jpeg, decoder, &state), "create JPEG state");
        check_jpeg(nvjpegBufferPinnedCreate(jpeg, nullptr, &pinned), "create JPEG staging");
        check_jpeg(nvjpegBufferDeviceCreate(jpeg, nullptr, &device), "create JPEG workspace");
        check_jpeg(nvjpegStateAttachPinnedBuffer(state, pinned), "attach JPEG staging");
        check_jpeg(nvjpegStateAttachDeviceBuffer(state, device), "attach JPEG workspace");
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create JPEG event");
    }
#else
    void init() {
        check_cuda(cudaEventCreateWithFlags(&done, cudaEventDisableTiming), "create JPEG event");
    }
#endif
};

struct Encoder {
    static constexpr size_t workspace = 8UL << 20;
    PerfuseCudaVisionConfig cfg{};
    int hidden, intermediate, output, side, head_dim = 64, planes = 4;
    cudaStream_t stream = nullptr;
    cublasLtHandle_t lt = nullptr;
    DeviceBuf lt_workspace;
    DeviceBuf staging;
#ifdef PERFUSE_NVJPEG
    nvjpegHandle_t jpeg = nullptr;
#endif
    Affine patch;
    DeviceBuf positions;
    std::vector<Block> blocks;
    Merger mergers[4];
    std::unordered_map<std::string, Affine*> lora_targets;
    std::unordered_set<uint32_t> lora_adapters;
    uint32_t active_adapter = 0;

#ifdef PERFUSE_NVJPEG
    nvjpegJpegDecoder_t decoder = nullptr;
    nvjpegDecodeParams_t params = nullptr;
#endif
    std::unique_ptr<DecodeSlot> decode_slot;
    cudaEvent_t ready = nullptr;
    cudaEvent_t started = nullptr;
    const char* trace_path = nullptr;
    uint64_t submitted_ns = 0;
    cudaError_t record_error = cudaSuccess;
    GemmCache plans;
    std::unique_ptr<Scratch> storage;
    std::atomic<int> high_water{0};
    size_t attn_headroom_smem = 0;
    std::unordered_map<uint64_t, GraphEntry> graphs;
    std::unordered_set<uint64_t> seen_shapes;

    static constexpr int large_tile_rows = 4096;
    static constexpr int attn_head_group = 4;
    static constexpr size_t align128(size_t n) { return (n + 127u) & ~size_t(127u); }

    ~Encoder() {
        storage.reset();
        if (stream) cudaStreamSynchronize(stream);
        graphs.clear();
        plans.clear();
        decode_slot.reset();
        if (started) cudaEventDestroy(started);
        if (ready) cudaEventDestroy(ready);
#ifdef PERFUSE_NVJPEG
        if (params) nvjpegDecodeParamsDestroy(params);
        if (decoder) nvjpegDecoderDestroy(decoder);
        if (jpeg) nvjpegDestroy(jpeg);
#endif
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
#ifdef PERFUSE_NVJPEG
        check_jpeg(nvjpegCreateSimple(&jpeg), "create nvJPEG");
        check_jpeg(nvjpegDecoderCreate(jpeg, NVJPEG_BACKEND_GPU_HYBRID, &decoder), "create GPU JPEG decoder");
        check_jpeg(nvjpegDecodeParamsCreate(jpeg, &params), "create JPEG parameters");
        check_jpeg(nvjpegDecodeParamsSetOutputFormat(params, NVJPEG_OUTPUT_RGBI), "set JPEG output");
        // Avoid synchronous reallocations when successive images vary in size.
        check_jpeg(nvjpegSetPinnedMemoryPadding(1UL << 20, jpeg), "reserve JPEG staging");
        check_jpeg(nvjpegSetDeviceMemoryPadding(4UL << 20, jpeg), "reserve JPEG device buffers");
#endif
        if (trace_timing_enabled()) check_cuda(cudaEventCreate(&started), "create vision start event");
        check_cuda(cudaEventCreateWithFlags(&ready, cudaEventBlockingSync | (started ? 0 : cudaEventDisableTiming)),
                   "create vision event");
        decode_slot = std::make_unique<DecodeSlot>();
#ifdef PERFUSE_NVJPEG
        decode_slot->init(jpeg, decoder);
#else
        decode_slot->init();
#endif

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
        blocks.reserve(cfg.depth);
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            const auto key = root + "blocks." + std::to_string(i) + ".";
            blocks.push_back({load(key + "norm1", hidden),
                              load(key + "attn.qkv", 3*hidden, hidden, true),
                              load(key + "attn.proj", hidden, hidden, true),
                              load(key + "norm2", hidden),
                              load(key + "mlp.linear_fc1", intermediate, hidden, true),
                              load(key + "mlp.linear_fc2", hidden, intermediate, true)});
            auto& b = blocks.back();
            lora_targets[key + "attn.qkv"] = &b.qkv;
            lora_targets[key + "attn.proj"] = &b.proj;
            lora_targets[key + "mlp.linear_fc1"] = &b.up;
            lora_targets[key + "mlp.linear_fc2"] = &b.down;
        }
        for (int i = 0; i < planes; ++i) {
            auto key = root + (i ? "deepstack_merger_list." + std::to_string(i - 1) + "." : "merger.");
            mergers[i] = {load(key + "norm", i ? 4*hidden : hidden),
                          load(key + "linear_fc1", 4*hidden, 4*hidden), load(key + "linear_fc2", output, 4*hidden)};
            lora_targets[key + "linear_fc1"] = &mergers[i].up;
            lora_targets[key + "linear_fc2"] = &mergers[i].down;
        }
        if (max_staged_bytes > 0) {
            staging.ensure(max_staged_bytes);
        }
        prepare_kernels(model.qwen4 != nullptr, model.use_exl3);
    }

    template<class Merge>
    void install_lora(uint32_t id, const std::string& name, Merge merge) {
        if (id == 0) throw std::runtime_error("vision LoRA adapter id must be non-zero");
        auto it = lora_targets.find(name);
        if (it == lora_targets.end()) {
            throw std::runtime_error("unsupported vision LoRA module: " + name);
        }
        Affine& op = *it->second;
        if (op.host_weight != nullptr) {
            throw std::runtime_error("cannot install vision LoRA on offloaded weight: " + name);
        }
        if (op.loras.count(id)) {
            throw std::runtime_error("duplicate vision LoRA weight for adapter " +
                                     std::to_string(id) + ": " + name);
        }
        const size_t expected_bytes = size_t(op.out) * size_t(op.in) * sizeof(bf16);
        DeviceBuf merged = merge(op.weight, op.out, op.in);
        if (!merged.ptr || merged.bytes != expected_bytes) {
            throw std::runtime_error("invalid merged vision LoRA weight buffer: " + name);
        }
        op.loras.emplace(id, std::move(merged));
        lora_adapters.insert(id);
        graphs.clear();
    }

    // Loading a vision kernel during the first image can stall unrelated CUDA streams.
    void prepare_kernels(bool qwen4, bool exl3) {
        cudaFuncAttributes attrs{};
        auto prepare = [&](auto fn) {
            check_cuda(cudaFuncGetAttributes(&attrs, fn), "prepare vision kernel");
        };
        prepare(patchify);
        prepare(add_position);
        prepare(layer_norm);
        prepare(layer_norm_vec<4, 1>);
        prepare(layer_norm_vec<4, 2>);
        prepare(layer_norm_vec<2, 3>);
        prepare(gelu_exact_inplace);
        if (qwen4) prepare(inject_streams);
        else if (exl3) prepare(inject<float>);
        else prepare(inject<bf16>);

        if (head_dim == 72) prepare(axial_rope<72>);
        else prepare(axial_rope<64>);
        auto attn = head_dim == 72 ? attention<72> : attention<64>;
        prepare(attn);
        attn_headroom_smem = compute_attn_headroom(attn, attrs.sharedSizeBytes);
    }

    // Leave room for high-priority ASR or text work during long attention tiles.
    template<class Kernel>
    static size_t compute_attn_headroom(Kernel fn, size_t static_smem) {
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

    DecodeSlot& acquire_decoder() {
        // A failed encode may have queued a decode without reaching the final marker.
        check_cuda(record_error, "record JPEG event");
        check_cuda(cudaEventSynchronize(decode_slot->done), "wait for image decoder");
#ifdef PERFUSE_NVJPEG
        if (decode_slot->failed) {
            auto replacement = std::make_unique<DecodeSlot>();
            replacement->init(jpeg, decoder);
            decode_slot = std::move(replacement);
        }
#endif
        return *decode_slot;
    }

    static bool is_png_bytes(const uint8_t* bytes, size_t length) {
        static constexpr uint8_t sig[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
        return length >= 8 && std::memcmp(bytes, sig, 8) == 0;
    }

    static bool is_webp_bytes(const uint8_t* bytes, size_t length) {
        return length >= 12 && std::memcmp(bytes, "RIFF", 4) == 0 && std::memcmp(bytes + 8, "WEBP", 4) == 0;
    }

#if defined(PERFUSE_LIBJPEG) && !defined(PERFUSE_NVJPEG)
    struct JpegErr {
        jpeg_error_mgr pub{};
        jmp_buf env{};
        char msg[JMSG_LENGTH_MAX]{};
        static void on_error(j_common_ptr cinfo) {
            auto* err = reinterpret_cast<JpegErr*>(cinfo->err);
            (*cinfo->err->format_message)(cinfo, err->msg);
            longjmp(err->env, 1);
        }
        static void on_message(j_common_ptr) {}
    };

    // Keep setjmp in a dedicated non-inlined frame with no modified non-volatile locals
    // so longjmp leaves the caller's JpegErr/cinfo/PinnedBuf objects well-defined.
    __attribute__((noinline)) static bool run_libjpeg_decode(
        JpegErr& jerr, jpeg_decompress_struct& cinfo,
        const uint8_t* bytes, size_t length, PinnedBuf& host_rgb,
        unsigned& out_width, unsigned& out_height, size_t& out_rgb_bytes,
        const char*& out_err) {
        if (setjmp(jerr.env)) {
            return false;
        }
        jpeg_create_decompress(&cinfo);
        jpeg_mem_src(&cinfo, bytes, static_cast<unsigned long>(length));
        if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
            out_err = "parse JPEG header failed";
            return false;
        }
        if ((cinfo.num_components != 1 && cinfo.num_components != 3) ||
            !cinfo.image_width || !cinfo.image_height ||
            uint64_t(cinfo.image_width) * cinfo.image_height > 67108864ULL) {
            out_err = "invalid JPEG dimensions";
            return false;
        }
        cinfo.out_color_space = JCS_RGB;
        jpeg_start_decompress(&cinfo);
        out_width = cinfo.output_width;
        out_height = cinfo.output_height;
        if (!out_width || !out_height || cinfo.output_components != 3 ||
            uint64_t(out_width) * out_height > 67108864ULL) {
            out_err = "invalid JPEG output dimensions";
            return false;
        }
        const size_t row_stride = size_t(out_width) * 3;
        out_rgb_bytes = row_stride * out_height;
        host_rgb.ensure(out_rgb_bytes);
        auto* dst = host_rgb.as<uint8_t>();
        while (cinfo.output_scanline < out_height) {
            JSAMPROW row_ptr = dst + size_t(cinfo.output_scanline) * row_stride;
            jpeg_read_scanlines(&cinfo, &row_ptr, 1);
        }
        jpeg_finish_decompress(&cinfo);
        return true;
    }

    static size_t decode_jpeg_rgb(
        const uint8_t* bytes, size_t length, PinnedBuf& host_rgb,
        unsigned& width, unsigned& height) {
        if (length > ULONG_MAX) {
            throw std::runtime_error("JPEG input exceeds maximum size");
        }
        JpegErr jerr;
        struct JpegGuard {
            jpeg_decompress_struct cinfo{};
            ~JpegGuard() { jpeg_destroy_decompress(&cinfo); }
        } g;
        g.cinfo.err = jpeg_std_error(&jerr.pub);
        jerr.pub.error_exit = &JpegErr::on_error;
        jerr.pub.output_message = &JpegErr::on_message;
        size_t rgb_bytes = 0;
        const char* err_msg = nullptr;
        if (!run_libjpeg_decode(jerr, g.cinfo, bytes, length, host_rgb,
                                width, height, rgb_bytes, err_msg)) {
            if (err_msg) throw std::runtime_error(err_msg);
            throw std::runtime_error(std::string("decode JPEG: ") + jerr.msg);
        }
        return rgb_bytes;
    }
#endif

    // Large images project each patch tile immediately. Small images keep
    // all patches as the input to the captured transformer.
    void decode_patches(const uint8_t* bytes, size_t length, int rows, int cols,
                        bf16* patches, void* scratch, size_t scratch_bytes, bf16* embedded = nullptr) {
        auto& slot = acquire_decoder();
        unsigned width = 0, height = 0;
        std::unique_ptr<Scratch> fallback;
        uint8_t* gpu_rgb = nullptr;
#if defined(PERFUSE_LIBPNG) || defined(PERFUSE_LIBWEBP) || defined(PERFUSE_LIBJPEG)
        auto upload_rgb = [&](size_t rgb_bytes, const char* record_what, const char* upload_what) {
            if (rgb_bytes > scratch_bytes) {
                fallback = std::make_unique<Scratch>(stream, rgb_bytes);
                scratch = fallback->data;
            }
            gpu_rgb = static_cast<uint8_t*>(scratch);
            auto copy_rc = cudaMemcpyAsync(gpu_rgb, slot.host_rgb.ptr, rgb_bytes, cudaMemcpyHostToDevice, stream);
            record_error = cudaEventRecord(slot.done, stream);
            check_cuda(record_error, record_what);
            check_cuda(copy_rc, upload_what);
        };
#endif

        if (is_png_bytes(bytes, length)) {
#ifdef PERFUSE_LIBPNG
            struct PngGuard {
                png_image img{};
                ~PngGuard() { png_image_free(&img); }
            } g;
            g.img.version = PNG_IMAGE_VERSION;
            if (!png_image_begin_read_from_memory(&g.img, bytes, length)) {
                throw std::runtime_error(std::string("parse PNG: ") + g.img.message);
            }
            width = g.img.width;
            height = g.img.height;
            if (!width || !height || uint64_t(width) * height > 67108864ULL) {
                throw std::runtime_error("invalid PNG dimensions");
            }
            g.img.format = PNG_FORMAT_RGB;
            const size_t rgb_bytes = size_t(width) * height * 3;
            slot.host_rgb.ensure(rgb_bytes);
            png_color bg{255, 255, 255};
            if (!png_image_finish_read(&g.img, &bg, slot.host_rgb.ptr, 0, nullptr)) {
                throw std::runtime_error(std::string("decode PNG: ") + g.img.message);
            }
            upload_rgb(rgb_bytes, "record PNG event", "upload PNG RGB");
#else
            throw std::runtime_error("CUDA backend built without libpng");
#endif
        } else if (is_webp_bytes(bytes, length)) {
#ifdef PERFUSE_LIBWEBP
            int w = 0, h = 0;
            if (!WebPGetInfo(bytes, length, &w, &h) || w <= 0 || h <= 0 ||
                uint64_t(w) * uint64_t(h) > 67108864ULL) {
                throw std::runtime_error("invalid WebP dimensions");
            }
            width = static_cast<unsigned>(w);
            height = static_cast<unsigned>(h);
            const size_t rgb_bytes = size_t(width) * height * 3;
            slot.host_rgb.ensure(rgb_bytes);
            if (!WebPDecodeRGBInto(bytes, length, slot.host_rgb.as<uint8_t>(), rgb_bytes, w * 3)) {
                throw std::runtime_error("decode WebP failed");
            }
            upload_rgb(rgb_bytes, "record WebP event", "upload WebP RGB");
#else
            throw std::runtime_error("CUDA backend built without libwebp");
#endif
        } else {
#ifdef PERFUSE_NVJPEG
            // Save the compressed bytes in the slot. The caller releases its
            // buffer on return, before the GPU has necessarily read the stream.
            check_jpeg(nvjpegJpegStreamParse(jpeg, bytes, length, 0, 1, slot.input), "parse JPEG");
            unsigned channels = 0;
            check_jpeg(nvjpegJpegStreamGetFrameDimensions(slot.input, &width, &height), "read JPEG size");
            check_jpeg(nvjpegJpegStreamGetComponentsNum(slot.input, &channels), "read JPEG channels");
            if ((channels != 1 && channels != 3) || !width || !height || uint64_t(width)*height > 67108864ULL) {
                throw std::runtime_error("invalid JPEG dimensions");
            }
            const size_t rgb_bytes = size_t(width) * height * 3;
            if (rgb_bytes > scratch_bytes) {
                fallback = std::make_unique<Scratch>(stream, rgb_bytes);
                scratch = fallback->data;
            }
            auto& image = slot.image;
            image = {};
            image.channel[0] = static_cast<uint8_t*>(scratch);
            image.pitch[0] = width * 3;
            auto rc = nvjpegDecodeJpeg(jpeg, decoder, slot.state, slot.input, &image, params, stream);
            slot.failed = rc != NVJPEG_STATUS_SUCCESS;
            // If the event cannot be recorded, its old value is unsafe. Retain
            // the slot until teardown drains the stream in that case.
            record_error = cudaEventRecord(slot.done, stream);
            check_cuda(record_error, "record JPEG event");
            check_jpeg(rc, "decode JPEG");
            gpu_rgb = image.channel[0];
#else
            const size_t rgb_bytes = decode_jpeg_rgb(bytes, length, slot.host_rgb, width, height);
            upload_rgb(rgb_bytes, "record JPEG event", "upload JPEG RGB");
#endif
        }
        const int n = rows * cols * 4;
        const int tile = embedded ? large_tile_rows : n;
        for (int off = 0; off < n; off += tile) {
            const int count = std::min(tile, n - off);
            patchify<<<count, 256, 0, stream>>>(gpu_rgb, width, height, rows, cols, patches, off);
            if (embedded) linear(patch, count, patches, embedded + size_t(off) * hidden);
        }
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

    const void* stage_weight(const Affine& op, void* dst) {
        if (active_adapter) {
            auto it = op.loras.find(active_adapter);
            if (it != op.loras.end()) return it->second.ptr;
        }
        if (!op.host_weight) return op.weight.ptr;
        check_cuda(cudaMemcpyAsync(dst, op.host_weight, op.weight_bytes,
                                   cudaMemcpyHostToDevice, stream),
                   "stage vision weight");
        return dst;
    }

    void linear_raw(const void* weight_ptr, const void* bias_ptr, int out_dim, int in_dim,
                    int n, const bf16* in, bf16* out,
                    Activation activation = Activation::None, bool residual = false) {
        auto kind = activation == Activation::GeluTanh ? GemmKey::GeluBias : GemmKey::Bias;
        const auto& plan = dense_plan(plans, lt, workspace, CUDA_R_16BF,
                                      {n, out_dim, in_dim, residual, kind}, bias_ptr);
        check_cublas(cublasLtMatmulDescSetAttribute(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                                                       &bias_ptr, sizeof(bias_ptr)), "set vision bias");
        const float alpha = 1.f, beta = residual ? 1.f : 0.f;
        check_cublas(cublasLtMatmul(lt, plan.op_desc, &alpha,
            weight_ptr, plan.a_desc, in, plan.b_desc, &beta,
            out, plan.c_desc, out, plan.c_desc, &plan.algo,
            lt_workspace.ptr, workspace, stream), "vision projection");
        if (activation == Activation::Gelu) {
            size_t total = size_t(n) * out_dim;
            size_t work_items = total / 8;
            gelu_exact_inplace<<<int((work_items + 255) / 256), 256, 0, stream>>>(out, total);
        }
    }

    void linear(const Affine& op, int n, const bf16* in, bf16* out,
                Activation activation = Activation::None, bool residual = false) {
        const void* weight_ptr = stage_weight(op, staging.ptr);
        linear_raw(weight_ptr, op.bias.ptr, op.out, op.in, n, in, out, activation, residual);
    }

    void run_rope(bf16* data, int n, int cols, int row_stride, int width_elems) {
        if (head_dim == 72) {
            axial_rope<72><<<n, 256, 0, stream>>>(data, cols, row_stride, width_elems);
        } else {
            axial_rope<64><<<n, 256, 0, stream>>>(data, cols, row_stride, width_elems);
        }
    }

    void run_attention(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                       int n, int stride, int num_heads) {
        const size_t smem = n > 4096 ? attn_headroom_smem : 0;
        const dim3 grid((n + 63) / 64, num_heads);
        if (head_dim == 72) {
            attention<72><<<grid, 128, smem, stream>>>(q, k, v, out, n, stride, hidden);
        } else {
            attention<64><<<grid, 128, smem, stream>>>(q, k, v, out, n, stride, hidden);
        }
    }

    void merge(int level, int n, const bf16* x, bf16* temp, bf16* work, bf16* dst, int tile) {
        const auto& m = mergers[level];
        bf16* plane = dst + size_t(level) * (n / 4) * output;
        for (int off = 0; off < n; off += tile) {
            const int c = std::min(tile, n - off);
            norm(m.norm, level ? c/4 : c, x + size_t(off) * hidden, temp);
            linear(m.up, c/4, temp, work, Activation::Gelu);
            linear(m.down, c/4, work, plane + size_t(off / 4) * output);
        }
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
            run_rope(a, n, cols, 3 * hidden, 2 * hidden);
            run_attention(a, a + hidden, a + 2 * hidden, y, n, 3 * hidden, cfg.num_heads);
            linear(b.proj, n, y, x, Activation::None, true);
            norm(b.norm2, n, x, y);
            linear(b.up, n, y, a, Activation::GeluTanh);
            linear(b.down, n, a, x, Activation::None, true);
            if (level < cfg.deepstack_count && i == cfg.deepstack[level]) {
                merge(++level, n, x, y, a, dst, n);
            }
        }
        merge(0, n, x, y, a, dst, n);
    }

    // Keep only one group of Q/K/V, but collect all heads before the output
    // projection. This avoids rounding partial residual sums to BF16.
    void grouped_attention(const Block& b, int n, int cols, bf16* x, bf16* work) {
        bf16* y = work;
        bf16* tile = y + align128(size_t(n) * hidden);
        bf16* q = tile + size_t(large_tile_rows) * hidden;
        const auto* weight = static_cast<const bf16*>(stage_weight(b.qkv, staging.ptr));
        for (int h = 0; h < int(cfg.num_heads); h += attn_head_group) {
            const int heads = std::min(attn_head_group, int(cfg.num_heads) - h);
            const int width = heads * head_dim;
            bf16* k = q + align128(size_t(n) * width);
            bf16* v = k + align128(size_t(n) * width);
            for (int off = 0; off < n; off += large_tile_rows) {
                const int c = std::min(large_tile_rows, n - off);
                norm(b.norm1, c, x + size_t(off) * hidden, tile);
                auto project = [&](int part, bf16* out) {
                    const int col = part * hidden + h * head_dim;
                    linear_raw(weight + size_t(col) * hidden, b.qkv.bias.as<bf16>() + col,
                               width, hidden, c, tile, out + size_t(off) * width);
                };
                project(0, q);
                project(1, k);
                project(2, v);
            }
            run_rope(q, n, cols, width, width);
            run_rope(k, n, cols, width, width);
            run_attention(q, k, v, y + h * head_dim, n, width, heads);
        }
        linear(b.proj, n, y, x, Activation::None, true);
    }

    void chunked_mlp(const Block& b, int n, bf16* x, bf16* work) {
        // Stage each offloaded weight just once per layer.
        const void* up = stage_weight(b.up, staging.ptr);
        const void* down = stage_weight(b.down, work);
        bf16* y = work + (b.down.host_weight ? align128(size_t(intermediate) * hidden) : 0);
        bf16* act = y + size_t(large_tile_rows) * hidden;
        for (int off = 0; off < n; off += large_tile_rows) {
            const int c = std::min(large_tile_rows, n - off);
            bf16* rows = x + size_t(off) * hidden;
            norm(b.norm2, c, rows, y);
            linear_raw(up, b.up.bias.ptr, intermediate, hidden, c, y, act, Activation::GeluTanh);
            linear_raw(down, b.down.bias.ptr, hidden, intermediate, c, act, rows, Activation::None, true);
        }
    }

    template<class Run>
    void launch_graph(uint64_t key, Run&& run) {
        auto it = graphs.find(key);
        if (started) trace_path = it == graphs.end() ? "capture" : "replay";
        if (it == graphs.end()) {
            // Destroying a graph does not cancel prior asynchronous launches.
            if (graphs.size() == 16) graphs.erase(graphs.begin());
            auto entry = GraphEntry::capture(stream, run);
            it = graphs.emplace(key, std::move(entry)).first;
        }
        check_cuda(cudaGraphLaunch(it->second.exec, stream), "launch vision graph");
    }

    size_t large_work_elems(int n) const {
        const int group = std::min(int(cfg.num_heads), attn_head_group) * head_dim;
        const size_t tile = size_t(large_tile_rows) * hidden;
        const size_t attn = align128(size_t(n) * hidden) + tile + 3 * align128(size_t(n) * group);
        const size_t mlp = (staging.bytes ? align128(size_t(intermediate) * hidden) : 0)
                         + tile + size_t(large_tile_rows) * intermediate;
        return std::max({size_t(large_tile_rows) * 1536, attn, mlp, 2 * tile});
    }

    // Additional stream allocations for the next transformer pass. JPEG decoder
    // buffers and system allocations are covered separately by the device reserve.
    size_t workspace_growth(int n) const {
        const int capacity = high_water;
        if (n > 8192)
            return fits_large(n, capacity) ? 0 : (size_t(n) * hidden + large_work_elems(n)) * sizeof(bf16);
        return n <= capacity ? 0 : storage_elems(n) * sizeof(bf16);
    }

    size_t small_workspace(int n) const {
        return size_t(n) * (2 * hidden + std::max({1536, intermediate, 3 * hidden}));
    }

    size_t storage_elems(int n) const {
        return small_workspace(n) + size_t(n / 4) * output * planes;
    }

    // Keep the original large-image tiling and reuse captured addresses only
    // when image, workspace and output all fit in the existing allocation.
    bool fits_large(int n, int capacity) const {
        return !staging.bytes && align128(size_t(n) * hidden) + large_work_elems(n)
             + size_t(n / 4) * output * planes <= storage_elems(capacity);
    }

    void large_layers(int rows, int cols, bf16* x, bf16* w, bf16* dst, bool throttle) {
        const int n = rows * cols * 4;
        constexpr int tile = large_tile_rows;
        const size_t tile_elems = size_t(tile) * hidden;
        add_position<<<n, 256, 0, stream>>>(x, positions.as<bf16>(), side, hidden, rows, cols);
        uint32_t level = 0;
        LaunchWindow window;
        for (uint32_t i = 0; i < cfg.depth; ++i) {
            if (throttle) window.advance(stream);
            grouped_attention(blocks[i], n, cols, x, w);
            chunked_mlp(blocks[i], n, x, w);
            if (level < cfg.deepstack_count && i == cfg.deepstack[level]) {
                merge(++level, n, x, w, w + tile_elems, dst, tile);
            }
        }
    }

    void encode_large(const uint8_t* bytes, size_t length, Features& features, size_t outputs) {
        // Free captured storage on the media stream before reserving large-image scratch.
        graphs.clear();
        storage.reset();
        high_water = 0;

        const int rows = features.rows, cols = features.cols;
        const int n = rows * cols * 4;
        constexpr int tile = large_tile_rows;
        const size_t tile_elems = size_t(tile) * hidden;
        const auto allocate_output = [&] {
            check_cuda(cudaMallocAsync(&features.data, outputs * sizeof(bf16), stream), "allocate vision features");
        };
        if (planes > 1) allocate_output();
        Scratch image(stream, size_t(n) * hidden * sizeof(bf16));
        auto* x = image.as<bf16>();
        {
            const size_t count = large_work_elems(n);
            Scratch work(stream, count * sizeof(bf16));
            auto* w = work.as<bf16>();
            constexpr size_t patches = size_t(tile) * 1536;
            decode_patches(bytes, length, rows, cols, w, w + patches, (count - patches) * sizeof(bf16), x);
            large_layers(rows, cols, x, w, features.data, true);
        }
        // Single-plane models can reuse the attention allocation for the final output.
        if (planes == 1) allocate_output();
        Scratch temp(stream, 2 * tile_elems * sizeof(bf16));
        auto* tmp = temp.as<bf16>();
        merge(0, n, x, tmp, tmp + tile_elems, features.data, tile);
    }

    std::unique_ptr<Features> encode(const uint8_t* bytes, size_t length, int rows, int cols,
                                     uint32_t adapter_id = 0) {
        active_adapter = (adapter_id && lora_adapters.count(adapter_id)) ? adapter_id : 0u;
        if (started) {
            trace_path = "large";
            check_cuda(cudaEventRecord(started, stream), "record vision start");
        }
        auto features = std::make_unique<Features>(rows, cols, stream);
        int n = rows*cols*4;
        size_t outputs = size_t(rows) * cols * output * planes;
        size_t width = size_t(n)*hidden;

        // Captured pointers stay valid across submissions. Replacement and
        // release are ordered after earlier launches on the media stream.
        if (plans.size() >= 256) plans.clear();
        const bool large = n > 8192;
        if (large && !fits_large(n, high_water)) {
            encode_large(bytes, length, *features, outputs);
        } else {
            check_cuda(cudaMallocAsync(&features->data, outputs*sizeof(bf16), stream), "allocate vision features");
            if (!large && n > high_water) {
                graphs.clear();
                storage = std::make_unique<Scratch>(stream, workspace_growth(n));
                high_water = n;
            }
            auto* x = storage->as<bf16>();
            auto* y = x + width;
            auto* activation = y + width;
            auto* work = x + align128(width);
            auto* dst = x + storage_elems(high_water) - outputs;
            if (large) {
                constexpr size_t patches = size_t(large_tile_rows) * 1536;
                decode_patches(bytes, length, rows, cols, work, work + patches,
                               (large_work_elems(n) - patches) * sizeof(bf16), x);
            } else {
                decode_patches(bytes, length, rows, cols, activation, x, 2 * width * sizeof(bf16));
            }
            auto run = [&](bf16* out, bool eager) {
                if (large) {
                    large_layers(rows, cols, x, work, out, eager);
                    merge(0, n, x, work, work + size_t(large_tile_rows) * hidden, out, large_tile_rows);
                } else {
                    run_transformer(rows, cols, x, y, activation, out);
                }
            };
            const uint64_t key = (uint64_t(active_adapter) << 32) | (uint64_t(rows) << 16) | uint32_t(cols);
            // Capture only repeated shapes. One-off images can write the final planes directly.
            if (seen_shapes.size() >= 256) seen_shapes.clear();
            if (!graphs.count(key) && seen_shapes.insert(key).second) {
                if (started) trace_path = "eager";
                run(features->data, true);
            } else {
                launch_graph(key, [&] { run(dst, false); });
                check_cuda(cudaMemcpyAsync(features->data, dst, outputs*sizeof(bf16), cudaMemcpyDeviceToDevice, stream),
                           "publish vision features");
            }
        }
        check_cuda(cudaGetLastError(), "encode vision features");
        check_cuda(cudaEventRecord(ready, stream), "record vision event");
        if (started) submitted_ns = trace_monotonic_now_ns();
        check_cuda(cudaEventSynchronize(ready), "wait for vision features");
        return features;
    }
};

// One producer per media stream. Only the engine thread owns lease IDs and
// receives results. The worker never touches request state or the image cache.
struct Worker {
    using Result = std::unique_ptr<Features>;
    using Task = std::packaged_task<Result()>;
    Encoder& encoder;
    uint64_t pending = 0;
    std::future<Result> result;
    std::atomic<bool> busy{false};
    std::mutex mutex;
    std::condition_variable wake;
    Task task;
    bool stopping = false;
    std::thread thread;

    explicit Worker(Encoder& encoder) : encoder(encoder), thread([this] { run(); }) {}

    ~Worker() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
        }
        wake.notify_one();
        thread.join();
    }

    void run() {
#ifdef __linux__
        pthread_setname_np(pthread_self(), "perfuse-vision");
#endif
        for (;;) {
            {
                std::unique_lock lock(mutex);
                wake.wait(lock, [&] { return stopping || task.valid(); });
                if (stopping) return;
                Task work = std::move(task);
                lock.unlock();
                work();
                // The exception is already in the future. Clear recoverable OOM
                // on the CUDA thread that received it before starting another job.
                if (cudaPeekAtLastError() == cudaErrorMemoryAllocation) (void)cudaGetLastError();
            }
            // A cancelled task must release its scratch and output before reuse.
            {
                std::lock_guard lock(mutex);
                busy = false;
            }
            wake.notify_one();
        }
    }

    bool available() const { return !pending && !busy; }

    void submit(uint64_t id, const uint8_t* data, size_t len, uint32_t rows, uint32_t cols,
                uint32_t adapter_id = 0) {
        if (!data || !len || !rows || !cols || uint64_t(rows) * cols > 16384)
            throw std::runtime_error("invalid image input");
        if (!available()) throw std::runtime_error("vision encoder busy");
        int device;
        check_cuda(cudaGetDevice(&device), "query vision device");
        const auto queued = trace_timing_enabled() ? trace_monotonic_now_ns() : 0ULL;
        Task work([this, id, device, rows, cols, adapter_id, queued, bytes = std::vector<uint8_t>(data, data + len)] {
            const auto start = queued ? trace_monotonic_now_ns() : 0ULL;
            check_cuda(cudaSetDevice(device), "set vision device");
            auto output = encoder.encode(bytes.data(), bytes.size(), rows, cols, adapter_id);
            if (queued) {
                const auto done = trace_monotonic_now_ns();
                const auto gpu = trace_event_elapsed_us(encoder.started, encoder.ready);
                std::fprintf(stderr, "perfuse: vision id=%llu path=%s rows=%u cols=%u queue_us=%llu "
                             "submit_us=%llu run_us=%llu gpu_us=%llu done_ns=%llu\n",
                             (unsigned long long)id, encoder.trace_path, rows, cols,
                             (unsigned long long)trace_elapsed_us(queued, start),
                             (unsigned long long)trace_elapsed_us(start, encoder.submitted_ns),
                             (unsigned long long)trace_elapsed_us(start, done),
                             (unsigned long long)gpu, (unsigned long long)done);
            }
            return output;
        });
        {
            std::lock_guard lock(mutex);
            result = work.get_future();
            pending = id;
            busy = true;
            task = std::move(work);
        }
        wake.notify_one();
    }

    Result take(uint64_t id, bool wait) {
        if (!pending || id != pending) throw std::runtime_error("unknown image lease");
        if (busy) {
            if (!wait) return nullptr;
            // The future can become ready before the worker finishes cleanup.
            std::unique_lock lock(mutex);
            wake.wait(lock, [&] { return !busy; });
        }
        pending = 0;
        auto output = result.get();
        if (trace_timing_enabled()) {
            std::fprintf(stderr, "perfuse: vision_claim id=%llu claim_ns=%llu\n",
                         (unsigned long long)id, (unsigned long long)trace_monotonic_now_ns());
        }
        return output;
    }

    void release(uint64_t id) {
        if (id != pending) return;
        pending = 0;
        result = {};
    }
};
#endif
} // namespace vision
