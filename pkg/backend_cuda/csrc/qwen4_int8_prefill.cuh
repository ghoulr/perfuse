#pragma once

#include "gpu_compat.cuh"

// Opt-in, single-sequence text prefill. Expand the original mul1 codes only
// for this projection. Keep the persistent trellis intact for exact decode.
namespace qwen4::int8_prefill {

using exl3::fp16;
using exl3::Pack;

// One fixed step for the centered mul1 codebook, before output scaling.
// The extreme tails saturate outside [-3.2, 3.175].
constexpr float weight_step = 0.025f;

__device__ __forceinline__ uint32_t quantize4(float a, float b, float c, float d, float inv_step) {
#if defined(__HIP_PLATFORM_AMD__)
    auto q = [inv_step](float v) -> uint32_t {
        int32_t iv = __float2int_rn(fminf(fmaxf(v * inv_step, -128.0f), 127.0f));
        return static_cast<uint32_t>(iv) & 0xffu;
    };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
#else
    uint32_t pair, packed;
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, 0;"
        : "=r"(pair) : "r"(__float2int_rn(d * inv_step)), "r"(__float2int_rn(c * inv_step)));
    asm("cvt.pack.sat.s8.s32.b32 %0, %1, %2, %3;"
        : "=r"(packed) : "r"(__float2int_rn(b * inv_step)), "r"(__float2int_rn(a * inv_step)), "r"(pair));
    return packed;
#endif
}

// Eight warps expand adjacent 16x16 MMA tiles. Each lane contributes the
// pairs at k and k+8. Exchange with the adjacent lane for contiguous stores.
template<int Rate2>
__global__ void expand_weights(const uint32_t* __restrict__ trellis, int8_t* __restrict__ dst,
                               int inputs, int outputs) {
    constexpr int step = 4 * Rate2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row = blockIdx.y * 16, col = blockIdx.x * 128;
    const int tile = (blockIdx.x * 8 + warp) * (outputs / 16) + blockIdx.y;
    uint32_t b[4];
    exl3::decode_mul1_dense_gmem<Rate2>(trellis + static_cast<size_t>(tile) * step, lane, b);
    __shared__ uint32_t block[16][34];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const auto x = __half22float2(*reinterpret_cast<const __half2*>(&b[2 * i]));
        const auto y = __half22float2(*reinterpret_cast<const __half2*>(&b[2 * i + 1]));
        const uint32_t bytes = quantize4(x.x, x.y, y.x, y.y, 1.f / weight_step);
        const uint32_t other = __shfl_xor_sync(0xffffffffu, bytes, 1);
        const int k = warp * 4 + ((lane & 3) >> 1) + (lane & 1) * 2;
        block[(lane >> 2) + i * 8][k] = (lane & 1)
            ? __byte_perm(other, bytes, 0x7632) : __byte_perm(bytes, other, 0x5410);
    }
    __syncthreads();
    #pragma unroll
    for (int r = warp; r < 16; r += 8) {
        reinterpret_cast<uint32_t*>(dst + (row + r) * inputs + col)[lane] = block[r][lane];
    }
}

// A scale belongs to a single rotated row, independent of other tokens.
template<int Inputs>
__global__ void rotate_input(const fp16* __restrict__ x, const fp16* __restrict__ suh,
                             int8_t* __restrict__ dst, float* __restrict__ scales) {
    constexpr int tiles = Inputs / 1024;
    const int tid = threadIdx.x, lane = tid & 31;
    auto* out = reinterpret_cast<uint32_t*>(dst + blockIdx.x * Inputs);

    float v[tiles][4], peak = 0.f;
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        const int off = (tid + i * 256) * 4;
        const auto a = *reinterpret_cast<const Pack<fp16>*>(x + blockIdx.x * Inputs + off);
        const auto w = *reinterpret_cast<const Pack<fp16>*>(suh + off);
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[i][j] = __half2float(__hmul(a.v[j], w.v[j]));
        exl3::had128(v[i], lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, fabsf(v[i][j]));
    }

    __shared__ float maxima[8];
    #pragma unroll
    for (int j = 16; j; j >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j));
    if (lane == 0) maxima[tid >> 5] = peak;
    __syncthreads();
    peak = maxima[lane & 7];
    #pragma unroll
    for (int j = 4; j; j >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, j));

    const float inv_step = peak > 0.f ? __fdividef(127.f, peak) : 0.f;
    if (tid == 0) scales[blockIdx.x] = peak * (weight_step / 127.f);
    #pragma unroll
    for (int i = 0; i < tiles; ++i) {
        out[tid + i * 256] = quantize4(v[i][0], v[i][1], v[i][2], v[i][3], inv_step);
    }
}

template<class T, bool SplitK>
__global__ void finish(const int* __restrict__ sums, const float* __restrict__ scales,
                       const fp16* __restrict__ svh, T* __restrict__ dst, int outputs, int rows) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.y * 4 + (threadIdx.x >> 5);
    const int col = blockIdx.x * 128 + lane * 4;
    const size_t off = size_t(row) * outputs + col;
    int4 q = __ldcs(reinterpret_cast<const int4*>(sums + off));
    if constexpr (SplitK) {
        const int4 q1 = __ldcs(reinterpret_cast<const int4*>(sums + size_t(rows) * outputs + off));
        q.x += q1.x;
        q.y += q1.y;
        q.z += q1.z;
        q.w += q1.w;
    }
    const float s = scales[row];
    const auto w = *reinterpret_cast<const Pack<fp16>*>(svh + col);
    float v[4] = {q.x * s, q.y * s, q.z * s, q.w * s};
    exl3::prefill::finish_row_had128(v, w, dst + off, outputs, lane, false);
}

inline bool supported(const exl3::Matrix& w, int inputs) {
    return exl3::is_mul1_dense(w.rate2) && w.codebook == 2 && w.parts() == 1 &&
        ((inputs == 2048 && (w.outputs == 8192 || w.outputs == 4096 || w.outputs == 512)) ||
         (inputs == 4096 && w.outputs == 2048));
}

#if defined(__HIP_PLATFORM_AMD__)
inline size_t prepack_dense_bytes(const exl3::Matrix& w, int inputs) {
    return supported(w, inputs) ? (static_cast<size_t>(w.outputs) * static_cast<size_t>(inputs)) : 0;
}

inline void prepack_dense_matrix(cudaStream_t stream, exl3::Matrix& w, int inputs) {
    if (!supported(w, inputs)) return;
    w.int8_dual.ensure(static_cast<size_t>(w.outputs) * static_cast<size_t>(inputs));
    exl3::dispatch_mul1_dense(w.rate2, [&](auto rate_tag) {
        expand_weights<decltype(rate_tag)::value><<<dim3(inputs / 128, w.outputs / 16), 256, 0, stream>>>(
            w.trellis.as<uint32_t>(), w.int8_dual.as<int8_t>(), inputs, w.outputs);
    });
    check_cuda(cudaGetLastError(), "prepack_dense_matrix");
}

inline bool weff_supported(const exl3::Matrix& w, int inputs) {
    return exl3::is_mul1_dense(w.rate2) && w.codebook == 2 && w.parts() == 1 &&
           inputs > 0 && w.outputs > 0 && (inputs & 127) == 0 && (w.outputs & 127) == 0;
}

inline size_t weff_bytes(const exl3::Matrix& w, int inputs) {
    return weff_supported(w, inputs)
        ? (static_cast<size_t>(w.outputs) * static_cast<size_t>(inputs) * sizeof(fp16))
        : 0;
}

// Fold W_eff = D_svh * H128 * W * H128 * D_suh per 128x128 tile in FP32 directly
// from the original mul1 trellis, rounding once to FP16 at the final store.
template<int Rate2>
__global__ void fold_weff_weights(
    const uint32_t* __restrict__ trellis,
    const fp16* __restrict__ suh,
    const fp16* __restrict__ svh,
    fp16* __restrict__ dst,
    int inputs, int outputs
) {
    constexpr int step = 4 * Rate2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int k_base = blockIdx.x * 128;
    const int o_base = blockIdx.y * 128;
    const int n_tiles = outputs >> 4;
    const int k_tile = blockIdx.x * 8 + warp;

    __shared__ float smem[128][128];

    const auto suh_pack = *reinterpret_cast<const Pack<fp16>*>(suh + k_base + lane * 4);
    float suh_f[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) suh_f[j] = __half2float(suh_pack.v[j]);

    for (int tn = 0; tn < 8; ++tn) {
        const int n_tile = blockIdx.y * 8 + tn;
        const size_t tile_idx = static_cast<size_t>(k_tile) * n_tiles + n_tile;
        uint32_t b[4];
        exl3::decode_mul1_dense_gmem<Rate2>(trellis + tile_idx * step, lane, b);

        const int c_lo = warp * 16 + (lane & 3) * 2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = tn * 16 + (lane >> 2) + i * 8;
            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&b[2 * i]));
            const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&b[2 * i + 1]));
            smem[r][c_lo + 0] = x.x;
            smem[r][c_lo + 1] = x.y;
            smem[r][c_lo + 8] = y.x;
            smem[r][c_lo + 9] = y.y;
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int r = tn * 16 + warp + s * 8;
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = smem[r][lane * 4 + j];
            exl3::had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) smem[r][lane * 4 + j] = v[j] * suh_f[j];
        }
        __syncthreads();
    }

    const auto svh_pack = *reinterpret_cast<const Pack<fp16>*>(svh + o_base + lane * 4);
    float svh_f[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) svh_f[j] = __half2float(svh_pack.v[j]);

    for (int s = 0; s < 16; ++s) {
        const int c = warp + s * 8;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = smem[lane * 4 + j][c];
        exl3::had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) smem[lane * 4 + j][c] = v[j] * svh_f[j];
    }
    __syncthreads();

    for (int s = 0; s < 16; ++s) {
        const int r = warp + s * 8;
        Pack<fp16> out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) out.v[j] = __float2half(smem[r][lane * 4 + j]);
        *reinterpret_cast<Pack<fp16>*>(
            dst + static_cast<size_t>(o_base + r) * inputs + k_base + lane * 4) = out;
    }
}

inline void fold_weff_into(cudaStream_t stream, const exl3::Matrix& w, int inputs, fp16* dst) {
    if (!weff_supported(w, inputs)) return;
    exl3::dispatch_mul1_dense(w.rate2, [&](auto rate_tag) {
        fold_weff_weights<decltype(rate_tag)::value>
            <<<dim3(inputs / 128, w.outputs / 128), 256, 0, stream>>>(
                w.trellis.as<uint32_t>(), w.suh.as<fp16>(), w.svh.as<fp16>(),
                dst, inputs, w.outputs);
    });
    check_cuda(cudaGetLastError(), "fold_weff_weights");
}

inline void prepack_weff_matrix(cudaStream_t stream, exl3::Matrix& w, int inputs) {
    const size_t bytes = weff_bytes(w, inputs);
    if (!bytes) return;
    w.fp16_eff.ensure(bytes);
    fold_weff_into(stream, w, inputs, w.fp16_eff.as<fp16>());
}

template<class State, class T>
void project_weff_rows(State& st, const fp16* weights, int rows, int inputs, int outputs,
                       const fp16* x, T* dst) {
    constexpr bool f32_out = std::is_same_v<T, float>;
    static_assert(f32_out || std::is_same_v<T, fp16>);
    const auto kind = f32_out ? GemmKey::FloatOutput : GemmKey::Dense;
    const float alpha = 1.0f, beta = 0.0f;
    constexpr int max_rows = 2048;
    while (rows >= 128) {
        const int step = std::min(rows, max_rows) & ~127;
        const auto& plan = dense_plan(st.gemm_cache, st.lt_handle, st.WORKSPACE_BYTES,
                                      CUDA_R_16F, {step, outputs, inputs, false, kind});
        check_cublas(cublasLtMatmul(
            st.lt_handle, plan.op_desc, &alpha,
            weights, plan.a_desc, x, plan.b_desc, &beta,
            dst, plan.c_desc, dst, plan.c_desc,
            &plan.algo, st.cublas_workspace.ptr, st.WORKSPACE_BYTES, st.stream
        ), "Qwen4 folded FP16 W_eff projection");
        x += static_cast<size_t>(step) * inputs;
        dst += static_cast<size_t>(step) * outputs;
        rows -= step;
    }
}
#endif

template<class State, class T>
void project(State& st, const exl3::Matrix& w, int total, int inputs, const fp16* x, T* dst, bool enabled) {
    const int n = w.outputs;
#if defined(__HIP_PLATFORM_AMD__)
    if (enabled && total >= 128 && w.fp16_eff.ptr != nullptr) {
        const int aligned = total & ~127;
        project_weff_rows(st, w.fp16_eff.as<const fp16>(), aligned, inputs, n, x, dst);
        if (total > aligned) {
            exl3::project(st.stream, w, total - aligned, inputs, n,
                          x + static_cast<size_t>(aligned) * inputs,
                          dst + static_cast<size_t>(aligned) * n,
                          st.exl_scratch, false);
        }
        return;
    }
#endif
    if (!enabled || total < 128 || !supported(w, inputs)) {
        return exl3::project(st.stream, w, total, inputs, n, x, dst, st.exl_scratch, false);
    }

#if defined(__HIP_PLATFORM_AMD__)
    // On RDNA 3.5 (32 MiB MALL), cap rows by output width so INT32 sums and
    // weights stay MALL-resident between hipBLASLt and finish:
    //   n >= 8192 -> 512 rows (16 MiB sums + 16 MiB weights)
    //   n == 4096 / 2048 -> 1024 rows (<= 16 MiB sums)
    //   n <= 512 -> 2048 rows (4 MiB sums, single launch for T=2048)
    constexpr int max_rows = 2048;
    constexpr size_t kMaxExpandedBytes = 8192ULL * 2048ULL;
    constexpr size_t kScalesBytes = max_rows * sizeof(float);
    constexpr size_t kWsOffset = (kMaxExpandedBytes + kScalesBytes + 255ULL) & ~size_t(255);
    static_assert(State::WORKSPACE_BYTES >= kWsOffset);
    constexpr size_t kGemmWsBytes = State::WORKSPACE_BYTES - kWsOffset;

    const bool prepacked = w.int8_dual.ptr != nullptr;
    auto* ws_base = st.cublas_workspace.template as<uint8_t>();
    const int8_t* weights = prepacked ? w.int8_dual.as<const int8_t>()
                                      : reinterpret_cast<const int8_t*>(ws_base);
    auto* scales = reinterpret_cast<float*>(ws_base + kMaxExpandedBytes);
    void* gemm_ws = kGemmWsBytes ? static_cast<void*>(ws_base + kWsOffset) : nullptr;
    auto* acts = st.exl_scratch.input.template as<int8_t>();
    auto* sums = st.exl_scratch.partial.template as<int>();
    const size_t shape_max_rows = (n >= 8192) ? 512ULL : (n <= 512 ? size_t(max_rows) : 1024ULL);
    const size_t by_partial = st.exl_scratch.partial.bytes / (size_t(n) * sizeof(int));
    const size_t by_input = st.exl_scratch.input.bytes / size_t(inputs);
    const int cap = static_cast<int>(std::min<size_t>({
        shape_max_rows, by_partial, by_input})) & ~127;
    if (cap < 128) {
        throw std::runtime_error("INT8 prefill scratch buffer is smaller than one 128-row tile");
    }
    if (!prepacked) {
        exl3::dispatch_mul1_dense(w.rate2, [&](auto rate_tag) {
            expand_weights<decltype(rate_tag)::value><<<dim3(inputs / 128, n / 16), 256, 0, st.stream>>>(
                w.trellis.as<uint32_t>(), reinterpret_cast<int8_t*>(ws_base), inputs, n);
        });
    }
    const auto rotate = inputs == 2048 ? rotate_input<2048> : rotate_input<4096>;
    // Restrict cached plans to whole 128-row tiles. The original projection
    // handles the remaining rows without padding or quantizing them.
    while (total >= 128) {
        const int rows = std::min(total, cap) & ~127;
        rotate<<<rows, 256, 0, st.stream>>>(x, w.suh.as<fp16>(), acts, scales);
        const auto& plan = dense_plan(st.gemm_cache, st.lt_handle, kGemmWsBytes, CUDA_R_8I,
                                      {rows, n, inputs, false, GemmKey::Int8});
        const int one = 1, zero = 0;
        check_cublas(cublasLtMatmul(
            st.lt_handle, plan.op_desc, &one, weights, plan.a_desc, acts, plan.b_desc, &zero,
            sums, plan.c_desc, sums, plan.c_desc, &plan.algo, gemm_ws, kGemmWsBytes, st.stream
        ), "Qwen4 INT8 prefill projection");
        finish<T, false><<<dim3(n / 128, rows / 4), 128, 0, st.stream>>>(
            sums, scales, w.svh.as<fp16>(), dst, n, rows);
        x += size_t(rows) * inputs;
        dst += size_t(rows) * n;
        total -= rows;
    }
    if (total) exl3::project(st.stream, w, total, inputs, n, x, dst, st.exl_scratch, false);
#else
    // Reuse the FP16 transform and FP32 split-K buffers. The zero-workspace
    // GEMM leaves the cuBLAS workspace available for weights and row scales.
    auto* weights = st.cublas_workspace.template as<int8_t>();
    auto* scales = reinterpret_cast<float*>(weights + n * inputs);
    auto* acts = st.exl_scratch.input.template as<int8_t>();
    auto* sums = st.exl_scratch.partial.template as<int>();
    constexpr int max_rows = 2048;
    static_assert(State::WORKSPACE_BYTES >= 8192 * 2048 + max_rows * sizeof(float));
    const size_t by_partial = st.exl_scratch.partial.bytes / (size_t(n) * sizeof(int));
    const size_t by_input = st.exl_scratch.input.bytes / size_t(inputs);
    const int cap = static_cast<int>(std::min<size_t>({
        size_t(n == 8192 ? 1024 : max_rows), by_partial, by_input})) & ~127;
    if (cap < 128) {
        throw std::runtime_error("INT8 prefill scratch buffer is smaller than one 128-row tile");
    }
    exl3::dispatch_mul1_dense(w.rate2, [&](auto rate_tag) {
        expand_weights<decltype(rate_tag)::value><<<dim3(inputs / 128, n / 16), 256, 0, st.stream>>>(
            w.trellis.as<uint32_t>(), weights, inputs, n);
    });
    const auto rotate = inputs == 2048 ? rotate_input<2048> : rotate_input<4096>;
    // Restrict cached plans to whole 128-row tiles. The original projection
    // handles the remaining rows without padding or quantizing them.
    while (total >= 128) {
        const int rows = std::min(total, cap) & ~127;
        rotate<<<rows, 256, 0, st.stream>>>(x, w.suh.as<fp16>(), acts, scales);
        const size_t out_elems = size_t(rows) * n;
        // Split K into two strided batches when output tiles sit just below the
        // two-wave 256x128 threshold and both INT32 halves fit in scratch.
        const bool split_k = out_elems >= 1792 * 2048 && out_elems <= 2048 * 2048 &&
            st.exl_scratch.partial.bytes >= out_elems * 2 * sizeof(int);
        const auto& plan = dense_plan(st.gemm_cache, st.lt_handle, 0, CUDA_R_8I,
                                      {rows, n, inputs, false, split_k ? GemmKey::Int8SplitK : GemmKey::Int8});
        const int one = 1, zero = 0;
        check_cublas(cublasLtMatmul(
            st.lt_handle, plan.op_desc, &one, weights, plan.a_desc, acts, plan.b_desc, &zero,
            sums, plan.c_desc, sums, plan.c_desc, &plan.algo, nullptr, 0, st.stream
        ), "Qwen4 INT8 prefill projection");
        const auto fin = split_k ? finish<T, true> : finish<T, false>;
        fin<<<dim3(n / 128, rows / 4), 128, 0, st.stream>>>(
            sums, scales, w.svh.as<fp16>(), dst, n, rows);
        x += size_t(rows) * inputs;
        dst += size_t(rows) * n;
        total -= rows;
    }
    if (total) exl3::project(st.stream, w, total, inputs, n, x, dst, st.exl_scratch, false);
#endif
}

} // namespace qwen4::int8_prefill
