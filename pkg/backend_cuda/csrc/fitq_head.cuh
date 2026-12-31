#pragma once

// Dedicated full-vocab non-rotated (rot_out == 1) FITQ 2.0 projection kernel for
// 1..16 rows (single-step decode and 2..16-row verify on lm_head: inputs=2048,
// outputs=248320, fq4/fq5/fq6). Reuses fitq::decode4 and fitq::proj_detail
// primitives; larger row counts (>16) stay on fitq::proj_detail::project_a8_mma_kernel.
// Produces 0-ULP bit-identical outputs to the baseline dp4a / MMA kernels.

namespace fitq {

namespace head_detail {

using proj_detail::fadd_rn;
using proj_detail::mma_m16n8k32_s8;
using proj_detail::store_out1;

constexpr int kMinHeadOutputs = proj_detail::kSplitkMinBaseCtas * 128;
constexpr int kMaxHeadRows = 16;

__device__ __forceinline__ void cp_async_cg_16_l2_128(void* smem_dst, const void* gmem_src) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src));
#else
    (void)smem_dst; (void)gmem_src;
    __trap();
#endif
}

template<class Out>
__device__ __forceinline__ void store_pair(Out* dst, float v0, float v1, bool residual, bool aligned) {
    if (aligned) {
        if constexpr (std::is_same_v<Out, __half>) {
            if (residual) {
                const float2 cur = __half22float2(*reinterpret_cast<const __half2*>(dst));
                v0 = fadd_rn(cur.x, v0);
                v1 = fadd_rn(cur.y, v1);
            }
            *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(v0, v1);
        } else {
            if (residual) {
                const float2 cur = *reinterpret_cast<const float2*>(dst);
                v0 = fadd_rn(cur.x, v0);
                v1 = fadd_rn(cur.y, v1);
            }
            *reinterpret_cast<float2*>(dst) = make_float2(v0, v1);
        }
        return;
    }
    store_out1(dst + 0, v0, residual);
    store_out1(dst + 1, v1, residual);
}

// Warp-independent INT8 MMA kernel for 1..8 (FullM=false) and 9..16 (FullM=true) rows.
// Zero __syncthreads(), L1-cached A/meta loads, 2-stage cp.async.cg 16B weight ring buffer.
// The 5-bit, 16-row tile needs more registers to avoid spilling its accumulators.
template<int W, bool FullM, class Out>
__global__ __launch_bounds__(256, (FullM && W == 40) ? 3 : 4)
void head_mma_kernel(
    const int8_t* __restrict__ a_in,
    const float2* __restrict__ meta_in,
    const uint32_t* __restrict__ streams,
    const float* __restrict__ scales,
    float unit,
    int rows,
    int inputs,
    int outputs,
    int stride,
    Out* __restrict__ y,
    bool residual
) {
    constexpr int Warps = 8;
    constexpr int VEC = W >> 2;
    constexpr int SLOT_STRIDE = W * 2;
    constexpr bool needs_xor = (W >= 40);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int n_tile = static_cast<int>(blockIdx.x) * Warps + wid;
    const int n_tiles = outputs >> 4;
    const int n_blocks = inputs >> 7;
    const int total_k32 = n_blocks * 4;
    const size_t tile_stride = static_cast<size_t>(n_tiles) * W;

    alignas(16) __shared__ uint32_t stile[Warps][2][SLOT_STRIDE];
    uint32_t* wsmem = &stile[wid][0][0];

    const bool do_load = (lane < 2 * VEC);
    const int load_t = (lane >= VEC) ? 1 : 0;
    const int load_v = (lane >= VEC) ? (lane - VEC) : lane;
    const size_t load_g_off = static_cast<size_t>(load_t) * tile_stride + static_cast<size_t>(n_tile) * W + load_v * 4;
    const int load_s_off = load_t * W + load_v * 4;

    auto issue_pair = [&](int k32_idx, int slot) __attribute__((always_inline)) {
        if (k32_idx < total_k32 && do_load) {
            const uint32_t* g = streams + static_cast<size_t>(k32_idx * 2) * tile_stride + load_g_off;
            cp_async_cg_16_l2_128(wsmem + slot * SLOT_STRIDE + load_s_off, g);
        }
        qwen4::cp_async_commit();
    };
    issue_pair(0, 0);

    const int i_top = group * 16 + tid4 * 4;
    const int i_bot = (group + 8) * 16 + tid4 * 4;
    float dot[2][FullM ? 4 : 2] = {};
    float bias[FullM ? 2 : 1] = {};

    const int r0 = group;
    const int r0_c = min(r0, rows - 1);
    const uint32_t* a_ptr0 = reinterpret_cast<const uint32_t*>(a_in + static_cast<size_t>(r0_c) * inputs);
    const int r1 = group + 8;
    const int r1_c = min(r1, rows - 1);
    const uint32_t* a_ptr1 = FullM
        ? reinterpret_cast<const uint32_t*>(a_in + static_cast<size_t>(r1_c) * inputs)
        : nullptr;

    int slot = 0;
    #pragma unroll 1
    for (int b = 0; b < n_blocks; ++b) {
        int32_t acc0[4] = {};
        int32_t acc1[4] = {};
        const int a_b = b * 32;

        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            const int pf_slot = slot ^ 1;
            issue_pair(b * 4 + k32 + 1, pf_slot);
            qwen4::cp_async_wait<1>();
            __syncwarp();

            const uint32_t* st0 = wsmem + slot * SLOT_STRIDE;
            const uint32_t* st1 = st0 + W;
            const int ac0 = a_b + k32 * 8 + tid4;
            const int ac1 = ac0 + 4;
            const uint32_t a0 = __ldg(a_ptr0 + ac0);
            const uint32_t a2 = __ldg(a_ptr0 + ac1);
            uint32_t a1 = a0, a3 = a2;
            if constexpr (FullM) {
                a1 = __ldg(a_ptr1 + ac0);
                a3 = __ldg(a_ptr1 + ac1);
            }
            const uint32_t av[4] = {a0, a1, a2, a3};

            uint32_t b_t0 = decode4(st0, W, i_top);
            uint32_t b_t1 = decode4(st1, W, i_top);
            uint32_t b_b0 = decode4(st0, W, i_bot);
            uint32_t b_b1 = decode4(st1, W, i_bot);
            __syncwarp();
            if constexpr (needs_xor) {
                b_t0 ^= 0x80808080u; b_t1 ^= 0x80808080u;
                b_b0 ^= 0x80808080u; b_b1 ^= 0x80808080u;
            }
            mma_m16n8k32_s8(acc0, av, b_t0, b_t1);
            mma_m16n8k32_s8(acc1, av, b_b0, b_b1);
            slot = pf_slot;
        }

        const float2 m0 = __ldg(meta_in + static_cast<size_t>(r0_c) * n_blocks + b);
        bias[0] += m0.y;
        dot[0][0] = fmaf(m0.x, static_cast<float>(acc0[0]), dot[0][0]);
        dot[0][1] = fmaf(m0.x, static_cast<float>(acc0[1]), dot[0][1]);
        dot[1][0] = fmaf(m0.x, static_cast<float>(acc1[0]), dot[1][0]);
        dot[1][1] = fmaf(m0.x, static_cast<float>(acc1[1]), dot[1][1]);
        if constexpr (FullM) {
            const float2 m1 = __ldg(meta_in + static_cast<size_t>(r1_c) * n_blocks + b);
            bias[1] += m1.y;
            dot[0][2] = fmaf(m1.x, static_cast<float>(acc0[2]), dot[0][2]);
            dot[0][3] = fmaf(m1.x, static_cast<float>(acc0[3]), dot[0][3]);
            dot[1][2] = fmaf(m1.x, static_cast<float>(acc1[2]), dot[1][2]);
            dot[1][3] = fmaf(m1.x, static_cast<float>(acc1[3]), dot[1][3]);
        }
    }

    constexpr float c_eff = needs_xor ? (centre(W) - 128.0f) : centre(W);
    const int n_col0 = n_tile * 16 + tid4 * 2;
    const float2 sc_t = *reinterpret_cast<const float2*>(scales + n_col0);
    const float2 sc_b = *reinterpret_cast<const float2*>(scales + n_col0 + 8);
    const float s_t0 = sc_t.x * unit, s_t1 = sc_t.y * unit;
    const float s_b0 = sc_b.x * unit, s_b1 = sc_b.y * unit;
    const bool aligned = (reinterpret_cast<uintptr_t>(y) & (sizeof(Out) * 2 - 1)) == 0u;

    auto write_row = [&](int r, float b_val, float d00, float d01, float d10, float d11) {
        if (r >= rows) return;
        Out* row = y + static_cast<size_t>(r) * stride + n_col0;
        store_pair(row + 0, s_t0 * fmaf(-c_eff, b_val, d00), s_t1 * fmaf(-c_eff, b_val, d01), residual, aligned);
        store_pair(row + 8, s_b0 * fmaf(-c_eff, b_val, d10), s_b1 * fmaf(-c_eff, b_val, d11), residual, aligned);
    };
    write_row(r0, bias[0], dot[0][0], dot[0][1], dot[1][0], dot[1][1]);
    if constexpr (FullM) {
        write_row(r1, bias[1], dot[0][2], dot[0][3], dot[1][2], dot[1][3]);
    }
}

template<int W, class Out>
inline void launch_head_w(
    cudaStream_t stream, const int8_t* a_buf, const float2* meta_buf,
    View m, int rows, int stride, Out* y, bool residual
) {
    const dim3 grid(m.outputs >> 7, 1);
    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    if (rows <= 8) {
        head_mma_kernel<W, false, Out><<<grid, 256, 0, stream>>>(
            a_buf, meta_buf, streams, m.scales, m.unit, rows, m.inputs, m.outputs, stride, y, residual);
    } else {
        head_mma_kernel<W, true, Out><<<grid, 256, 0, stream>>>(
            a_buf, meta_buf, streams, m.scales, m.unit, rows, m.inputs, m.outputs, stride, y, residual);
    }
    check_cuda(cudaGetLastError(), "fitq head_mma_kernel");
}

inline bool can_use(const View& m, int rows) {
    return rows <= kMaxHeadRows
        && m.rot_out == 1
        && m.outputs >= kMinHeadOutputs
        && (m.words == 32 || m.words == 40 || m.words == 48)
        && (reinterpret_cast<uintptr_t>(m.data) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(m.scales) & 7u) == 0u;
}

template<class Out>
inline bool try_project(
    cudaStream_t stream, View m, int rows, int stride, const __half* x, Out* y,
    void* scratch, size_t scratch_bytes, bool residual
) {
    if (!can_use(m, rows)) return false;

    const size_t max_rows = proj_detail::max_a8_rows(scratch, scratch_bytes, m.inputs);
    const int n_blocks = m.inputs >> 7;
    int8_t* a_buf = static_cast<int8_t*>(scratch);

    for (int r0 = 0; r0 < rows;) {
        const int chunk = static_cast<int>(std::min<size_t>(static_cast<size_t>(rows - r0), max_rows));
        const __half* x_ptr = x + static_cast<size_t>(r0) * m.inputs;
        Out* y_ptr = y + static_cast<size_t>(r0) * stride;
        float2* meta_buf = reinterpret_cast<float2*>(a_buf + static_cast<size_t>(chunk) * m.inputs);

        proj_detail::quantize_a8_kernel<false><<<dim3(n_blocks, (chunk + 3) >> 2), 128, 0, stream>>>(
            x_ptr, nullptr, nullptr, m.in_signs, 0, 1, chunk, m.inputs, a_buf, meta_buf);
        check_cuda(cudaGetLastError(), "fitq quantize_a8_kernel(head)");

        if (m.words == 32) {
            launch_head_w<32>(stream, a_buf, meta_buf, m, chunk, stride, y_ptr, residual);
        } else if (m.words == 40) {
            launch_head_w<40>(stream, a_buf, meta_buf, m, chunk, stride, y_ptr, residual);
        } else {
            launch_head_w<48>(stream, a_buf, meta_buf, m, chunk, stride, y_ptr, residual);
        }
        r0 += chunk;
    }
    return true;
}

} // namespace head_detail

} // namespace fitq
