#pragma once

// Small dense and paired projections. A warp holds a packed tile in registers
// while the first warps quantize the input. Included inside fitq::proj_detail.
namespace small_detail {

__device__ __forceinline__ float2 quantize_a8_warp(
    const __half* __restrict__ x_row,
    const uint32_t* __restrict__ in_signs,
    int b, int lane, uint32_t* s_a_row
) {
    const int col = b * 128 + lane * 4;
    float v[4];
    load_half4_f32(x_row + col, v);
    float2 meta;
    quantize_block128(v, in_signs, col, lane, s_a_row[lane], meta);
    return meta;
}

// Warp-register tile container for V=4 trellis codes (W in {16,20,24,28,32,36,40,44,48}).
// W <= 32 loads all W words into u0; W > 32 splits coarse into u0 (<=20 words)
// and fine into u1 (<=32 words) so every shuffle reads a single register.
template<int W>
struct RawTile {
    uint32_t u0;
    uint32_t u1;
};

template<int W>
__device__ __forceinline__ RawTile<W> load_raw_tile(const uint32_t* __restrict__ g, int lane) {
    constexpr codec_detail::CodeSpec sp = codec_detail::code_spec(W);
    RawTile<W> r{0u, 0u};
    if constexpr (W < 32) {
        if (lane < W) r.u0 = __ldg(g + lane);
    } else if constexpr (W == 32) {
        r.u0 = __ldg(g + lane);
    } else {
        constexpr int w_f = W - sp.w_c;
        if (lane < sp.w_c) r.u0 = __ldg(g + lane);
        if constexpr (w_f == 32) {
            r.u1 = __ldg(g + sp.w_c + lane);
        } else {
            if (lane < w_f) r.u1 = __ldg(g + sp.w_c + lane);
        }
    }
    return r;
}

template<int W>
__device__ __forceinline__ uint32_t shfl_fine(const RawTile<W>& r, int fi) {
    constexpr codec_detail::CodeSpec sp = codec_detail::code_spec(W);
    if constexpr (W <= 32) {
        return __shfl_sync(0xffffffffu, r.u0, sp.w_c + fi);
    } else {
        return __shfl_sync(0xffffffffu, r.u1, fi);
    }
}

template<codec_detail::CoarseMode Mode>
__device__ __forceinline__ uint32_t eval_coarse_v4(uint32_t state, uint32_t k0, uint32_t k1) {
    using codec_detail::CoarseMode;
    using codec_detail::q2_nibbles;
    if constexpr (Mode == CoarseMode::Q2) {
        return q2_nibbles(state * k0);
    } else if constexpr (Mode == CoarseMode::Q3) {
        return q2_nibbles(state * k0) + ((state * k1) & 0x0F0F0F0Fu);
    } else {
        static_assert(Mode == CoarseMode::Q4);
        return q2_nibbles(state * k0) + q2_nibbles(state * k1);
    }
}

template<int W>
__device__ __forceinline__ uint32_t combine_cf(uint32_t cw, uint32_t fw) {
    constexpr codec_detail::CodeSpec sp = codec_detail::code_spec(W);
    uint32_t q;
    if constexpr (sp.f_bits == 0) {
        q = cw;
    } else if constexpr (sp.sc == 1) {
        q = cw + static_cast<uint32_t>(sp.delta) * fw;
    } else {
        q = static_cast<uint32_t>(sp.sc) * cw + static_cast<uint32_t>(sp.delta) * fw;
    }
    if constexpr (W >= 40) {
        q ^= 0x80808080u;
    }
    return q;
}

// Decode two consecutive V=4 steps (t0 = 2*lane, t1 = 2*lane + 1) for DP4A.
template<int W>
__device__ __forceinline__ void decode_dp4a_reg(const RawTile<W>& r, int lane, uint32_t& w0, uint32_t& w1) {
    using codec_detail::hash_k0;
    using codec_detail::hash_k1;
    constexpr codec_detail::CodeSpec sp = codec_detail::code_spec(W);
    static_assert(sp.v_shift == 2);

    uint32_t s0, s1;
    if constexpr (sp.ks_c == 8) {
        const int wi = lane >> 1;
        const uint32_t cur = __shfl_sync(0xffffffffu, r.u0, wi);
        const uint32_t prv = __shfl_sync(0xffffffffu, r.u0, (wi - 1) & 15);
        const bool odd = (lane & 1) != 0;
        s0 = __funnelshift_r(cur, prv, odd ? 8u : 24u);
        s1 = odd ? cur : __funnelshift_r(cur, prv, 16u);
    } else if constexpr (sp.ks_c == 6) {
        // Both 24-bit windows span 30 bits inside one 32-bit funnelshift word.
        const int eb1 = (2 * lane + 2) * 6;
        const int wi1 = (eb1 - 1) >> 5;
        const int prv1 = wi1 == 0 ? 11 : (wi1 - 1);
        const unsigned sh1 = (0u - static_cast<unsigned>(eb1)) & 31u;
        const uint32_t cur = __shfl_sync(0xffffffffu, r.u0, wi1);
        const uint32_t prv = __shfl_sync(0xffffffffu, r.u0, prv1);
        const uint32_t win = (sh1 != 0u) ? __funnelshift_r(cur, prv, sh1) : cur;
        s1 = win & 0x00FFFFFFu;
        s0 = (win >> 6) & 0x00FFFFFFu;
    } else {
        const int eb0 = (2 * lane + 1) * 10;
        const int eb1 = eb0 + 10;
        const int wi0 = (eb0 - 1) >> 5;
        const int wi1 = (eb1 - 1) >> 5;
        const int prv1 = wi1 == 0 ? 19 : (wi1 - 1);
        const int prv2 = prv1 == 0 ? 19 : (prv1 - 1);
        const uint32_t w_hi = __shfl_sync(0xffffffffu, r.u0, wi1);
        const uint32_t w_mid = __shfl_sync(0xffffffffu, r.u0, prv1);
        const uint32_t w_lo = __shfl_sync(0xffffffffu, r.u0, prv2);
        const unsigned sh0 = (0u - static_cast<unsigned>(eb0)) & 31u;
        const unsigned sh1 = (0u - static_cast<unsigned>(eb1)) & 31u;
        const uint32_t c0 = (wi0 == wi1) ? w_hi : w_mid;
        const uint32_t p0 = (wi0 == wi1) ? w_mid : w_lo;
        s0 = (sh0 != 0u) ? __funnelshift_r(c0, p0, sh0) : c0;
        s1 = (sh1 != 0u) ? __funnelshift_r(w_hi, w_mid, sh1) : w_hi;
    }

    const bool odd = (lane & 1) != 0;
    const uint32_t cw0 = eval_coarse_v4<sp.mode>(s0, odd ? hash_k0(2) : hash_k0(0), odd ? hash_k1(2) : hash_k1(0));
    const uint32_t cw1 = eval_coarse_v4<sp.mode>(s1, odd ? hash_k0(3) : hash_k0(1), odd ? hash_k1(3) : hash_k1(1));

    uint32_t fw0 = 0u, fw1 = 0u;
    if constexpr (sp.f_bits == 1) {
        const uint32_t fw = shfl_fine<W>(r, lane >> 2);
        const int sh = (lane & 3) * 2;
        fw0 = (fw >> sh) & 0x01010101u;
        fw1 = (fw >> (sh + 1)) & 0x01010101u;
    } else if constexpr (sp.f_bits == 2) {
        const uint32_t fw = shfl_fine<W>(r, lane >> 1);
        const int sh = (lane & 1) * 4;
        fw0 = (fw >> sh) & 0x03030303u;
        fw1 = (fw >> (sh + 2)) & 0x03030303u;
    } else if constexpr (sp.f_bits == 3) {
        const int grp = 3 * (lane >> 2);
        const int s = lane & 3;
        const bool is3 = (s == 3);
        const uint32_t g0 = __shfl_sync(0xffffffffu, r.u1, grp + (is3 ? 0 : s));
        const uint32_t g1 = __shfl_sync(0xffffffffu, r.u1, grp + 1);
        const uint32_t g2 = __shfl_sync(0xffffffffu, r.u1, grp + 2);
        fw0 = is3 ? (((g0 >> 6) & 0x03030303u) | ((g1 >> 4) & 0x04040404u)) : (g0 & 0x07070707u);
        fw1 = is3 ? (((g1 >> 7) & 0x01010101u) | ((g2 >> 5) & 0x06060606u)) : ((g0 >> 3) & 0x07070707u);
    } else if constexpr (sp.f_bits == 4) {
        // w_f == 32: lane already holds fine[lane] in r.u1 with zero shuffles.
        fw0 = r.u1 & 0x0F0F0F0Fu;
        fw1 = (r.u1 >> 4) & 0x0F0F0F0Fu;
    }

    w0 = combine_cf<W>(cw0, fw0);
    w1 = combine_cf<W>(cw1, fw1);
}

// Decode two V=4 steps (t_top = lane, t_bot = lane + 32) for MMA m16n8k32.s8.
template<int W>
__device__ __forceinline__ void decode_mma_reg(const RawTile<W>& r, int lane, uint32_t& b_top, uint32_t& b_bot) {
    using codec_detail::hash_k0;
    using codec_detail::hash_k1;
    constexpr codec_detail::CodeSpec sp = codec_detail::code_spec(W);
    static_assert(sp.v_shift == 2);

    uint32_t s_top, s_bot;
    constexpr int half_wc = sp.w_c >> 1;
    if constexpr (sp.ks_c == 8) {
        const int wi_top = lane >> 2;
        const int prv_top = (wi_top - 1) & 15;
        const int wi_bot = wi_top + 8;
        const int prv_bot = wi_bot - 1;
        const uint32_t ct = __shfl_sync(0xffffffffu, r.u0, wi_top);
        const uint32_t pt = __shfl_sync(0xffffffffu, r.u0, prv_top);
        const uint32_t cb = __shfl_sync(0xffffffffu, r.u0, wi_bot);
        const uint32_t pb = __shfl_sync(0xffffffffu, r.u0, prv_bot);
        const unsigned sh = (0u - static_cast<unsigned>((lane + 1) * 8)) & 31u;
        s_top = (sh != 0u) ? __funnelshift_r(ct, pt, sh) : ct;
        s_bot = (sh != 0u) ? __funnelshift_r(cb, pb, sh) : cb;
    } else {
        const int eb = (lane + 1) * sp.ks_c;
        const int wi_top = (eb - 1) >> 5;
        const int prv_top = wi_top == 0 ? (sp.w_c - 1) : (wi_top - 1);
        const int wi_bot = wi_top + half_wc;
        const int prv_bot = wi_bot - 1;
        const uint32_t ct = __shfl_sync(0xffffffffu, r.u0, wi_top);
        const uint32_t pt = __shfl_sync(0xffffffffu, r.u0, prv_top);
        const uint32_t cb = __shfl_sync(0xffffffffu, r.u0, wi_bot);
        const uint32_t pb = __shfl_sync(0xffffffffu, r.u0, prv_bot);
        const unsigned sh = (0u - static_cast<unsigned>(eb)) & 31u;
        s_top = (sh != 0u) ? __funnelshift_r(ct, pt, sh) : ct;
        s_bot = (sh != 0u) ? __funnelshift_r(cb, pb, sh) : cb;
        if constexpr (sp.l < 32) {
            s_top &= 0x00FFFFFFu;
            s_bot &= 0x00FFFFFFu;
        }
    }

    const int ph = lane & 3;
    const uint32_t k0 = hash_k0(ph);
    const uint32_t k1 = hash_k1(ph);
    const uint32_t cw_top = eval_coarse_v4<sp.mode>(s_top, k0, k1);
    const uint32_t cw_bot = eval_coarse_v4<sp.mode>(s_bot, k0, k1);

    uint32_t fw_top = 0u, fw_bot = 0u;
    if constexpr (sp.f_bits == 1) {
        const int sh = lane & 7;
        const uint32_t ft = shfl_fine<W>(r, lane >> 3);
        const uint32_t fb = shfl_fine<W>(r, 4 + (lane >> 3));
        fw_top = (ft >> sh) & 0x01010101u;
        fw_bot = (fb >> sh) & 0x01010101u;
    } else if constexpr (sp.f_bits == 2) {
        const int sh = (lane & 3) << 1;
        const uint32_t ft = shfl_fine<W>(r, lane >> 2);
        const uint32_t fb = shfl_fine<W>(r, 8 + (lane >> 2));
        fw_top = (ft >> sh) & 0x03030303u;
        fw_bot = (fb >> sh) & 0x03030303u;
    } else if constexpr (sp.f_bits == 3) {
        const int s = lane & 7;
        const int idx_a = (s < 6) ? (s >> 1) : (s == 6 ? 0 : 1);
        const int idx_b = (s == 6) ? 1 : 2;
        const int gt = 3 * (lane >> 3);
        const int gb = gt + 12;
        const uint32_t ta = __shfl_sync(0xffffffffu, r.u1, gt + idx_a);
        const uint32_t tb = __shfl_sync(0xffffffffu, r.u1, gt + idx_b);
        const uint32_t ba = __shfl_sync(0xffffffffu, r.u1, gb + idx_a);
        const uint32_t bb = __shfl_sync(0xffffffffu, r.u1, gb + idx_b);
        const int sh_a = (s < 6) ? ((s & 1) ? 3 : 0) : s;
        const uint32_t m_a = (s < 6) ? 0x07070707u : (s == 6 ? 0x03030303u : 0x01010101u);
        const int sh_b = (s == 6) ? 4 : 5;
        const uint32_t m_b = (s < 6) ? 0u : (s == 6 ? 0x04040404u : 0x06060606u);
        fw_top = ((ta >> sh_a) & m_a) | ((tb >> sh_b) & m_b);
        fw_bot = ((ba >> sh_a) & m_a) | ((bb >> sh_b) & m_b);
    } else if constexpr (sp.f_bits == 4) {
        const int sh = (lane & 1) << 2;
        const uint32_t ft = __shfl_sync(0xffffffffu, r.u1, lane >> 1);
        const uint32_t fb = __shfl_sync(0xffffffffu, r.u1, 16 + (lane >> 1));
        fw_top = (ft >> sh) & 0x0F0F0F0Fu;
        fw_bot = (fb >> sh) & 0x0F0F0F0Fu;
    }

    b_top = combine_cf<W>(cw_top, fw_top);
    b_bot = combine_cf<W>(cw_bot, fw_bot);
}

constexpr int dp4a_min_ctas(int RM, int WN) {
    if (RM == 1) return (WN == 4) ? 12 : 6;
    return (WN == 4) ? 10 : 5;
}

constexpr int mma_min_ctas(int W) {
    return (W <= 32) ? 6 : (W == 36 ? 5 : 4);
}

// Single-K-block fused quantize + Split-K DP4A kernel for M in {1, 2}.
// Grid: (outputs / (WN * 16), 1, inputs / 128), Block: WN * 32.
template<int RM, int W, int WN>
__global__ __launch_bounds__(WN * 32, dp4a_min_ctas(RM, WN))
void fused_splitk_dp4a_kernel(
    const __half* __restrict__ x,
    View m,
    float2* __restrict__ meta_out,
    int32_t* __restrict__ partial,
    const void* second
) {
    if (blockIdx.y) {
        m.data = second;
        partial += static_cast<size_t>(m.outputs) * RM * (m.inputs >> 7);
    }
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ln = lane >> 1;
    const int lk_half = lane & 1;

    const int n_tile = static_cast<int>(blockIdx.x) * WN + wid;
    const int n_tiles = m.outputs >> 4;
    const int n_blocks = m.inputs >> 7;
    const int b = static_cast<int>(blockIdx.z);
    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    const size_t tile_stride = static_cast<size_t>(n_tiles) * W;
    const uint32_t* g_base = streams + (static_cast<size_t>(b * 8) * n_tiles + n_tile) * W;

    alignas(16) __shared__ uint32_t s_a[RM][32];

    // Overlap first two weight tiles from DRAM with block-128 A8 quantization.
    RawTile<W> t0 = load_raw_tile<W>(g_base, lane);
    RawTile<W> t1 = load_raw_tile<W>(g_base + tile_stride, lane);

    if (wid < RM) {
        const float2 bm = quantize_a8_warp(x + static_cast<size_t>(wid) * m.inputs, m.in_signs, b, lane, s_a[wid]);
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) {
            meta_out[static_cast<size_t>(wid) * n_blocks + b] = bm;
        }
    }
    __syncthreads();

    int32_t acc[RM] = {};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const RawTile<W> cur = (j & 1) ? t1 : t0;
        if (j + 2 < 8) {
            const uint32_t* gn = g_base + static_cast<size_t>(j + 2) * tile_stride;
            if (j & 1) t1 = load_raw_tile<W>(gn, lane);
            else t0 = load_raw_tile<W>(gn, lane);
        }
        uint32_t w0, w1;
        decode_dp4a_reg<W>(cur, lane, w0, w1);
        const int a_off = j * 4 + lk_half * 2;
        #pragma unroll
        for (int rm = 0; rm < RM; ++rm) {
            const uint2 a2 = *reinterpret_cast<const uint2*>(&s_a[rm][a_off]);
            acc[rm] = dp4a_s8(w0, a2.x, acc[rm]);
            acc[rm] = dp4a_s8(w1, a2.y, acc[rm]);
        }
    }

    const int out_b = n_tile >> 3;
    const int local_n = (n_tile & 7) * 16 + ln;
    #pragma unroll
    for (int rm = 0; rm < RM; ++rm) {
        const int32_t blk_dot = acc[rm] + __shfl_xor_sync(0xffffffffu, acc[rm], 1);
        if (lk_half == 0) {
            const size_t p_off = ((static_cast<size_t>(out_b) * RM + rm) * n_blocks + b) * 128;
            partial[p_off + local_n] = blk_dot;
        }
    }
}

// Single-K-block fused quantize + Split-K INT8 MMA kernel for M in 3..8.
// Grid: (outputs / 128, 1, inputs / 128), Block: 256 (8 warps = 8 16x16 N-tiles).
template<int W>
__global__ __launch_bounds__(256, mma_min_ctas(W))
void fused_splitk_mma_kernel(
    const __half* __restrict__ x,
    View m,
    int rows,
    float2* __restrict__ meta_out,
    int32_t* __restrict__ partial,
    const void* second
) {
    if (blockIdx.y) {
        m.data = second;
        partial += static_cast<size_t>(m.outputs) * rows * (m.inputs >> 7);
    }
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int n_tile = static_cast<int>(blockIdx.x) * 8 + wid;
    const int n_tiles = m.outputs >> 4;
    const int n_blocks = m.inputs >> 7;
    const int b = static_cast<int>(blockIdx.z);
    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    const size_t tile_stride = static_cast<size_t>(n_tiles) * W;
    const uint32_t* g_base = streams + (static_cast<size_t>(b * 8) * n_tiles + n_tile) * W;

    alignas(16) __shared__ uint32_t s_a[8][36];

    RawTile<W> t0 = load_raw_tile<W>(g_base, lane);
    RawTile<W> t1 = load_raw_tile<W>(g_base + tile_stride, lane);

    if (wid < rows) {
        const float2 bm = quantize_a8_warp(x + static_cast<size_t>(wid) * m.inputs, m.in_signs, b, lane, s_a[wid]);
        if (blockIdx.x == 0 && blockIdx.y == 0 && lane == 0) {
            meta_out[static_cast<size_t>(wid) * n_blocks + b] = bm;
        }
    }
    __syncthreads();

    const int r_safe = (group < rows) ? group : 0;
    int32_t acc_top[4] = {};
    int32_t acc_bot[4] = {};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const RawTile<W> c0 = t0;
        const RawTile<W> c1 = t1;
        if (s + 1 < 4) {
            const uint32_t* gn = g_base + static_cast<size_t>((s + 1) * 2) * tile_stride;
            t0 = load_raw_tile<W>(gn, lane);
            t1 = load_raw_tile<W>(gn + tile_stride, lane);
        }
        uint32_t bt0, bb0, bt1, bb1;
        decode_mma_reg<W>(c0, lane, bt0, bb0);
        decode_mma_reg<W>(c1, lane, bt1, bb1);

        const int a_col0 = s * 8 + tid4;
        const uint32_t a0 = s_a[r_safe][a_col0];
        const uint32_t a1 = s_a[r_safe][a_col0 + 4];
        const uint32_t a[4] = {a0, a0, a1, a1};
        mma_m16n8k32_s8(acc_top, a, bt0, bt1);
        mma_m16n8k32_s8(acc_bot, a, bb0, bb1);
    }

    if (group < rows) {
        const int local_n = wid * 16 + tid4 * 2;
        int32_t* p = partial + ((static_cast<size_t>(blockIdx.x) * rows + group) * n_blocks + b) * 128 + local_n;
        *reinterpret_cast<int2*>(p) = make_int2(acc_top[0], acc_top[1]);
        *reinterpret_cast<int2*>(p + 8) = make_int2(acc_bot[0], acc_bot[1]);
    }
}

inline bool supports(View m) {
    return m.words >= 20 && m.words <= 48 && (m.words & 3) == 0;
}

inline void launch(cudaStream_t stream, View m, int rows, const __half* x,
                   float2* meta, int32_t* partial, const void* second = nullptr) {
    const int matrices = second ? 2 : 1;
    const int blocks = m.inputs >> 7;
    dispatch_dense_words(m.words, [&](auto tag) {
        constexpr int W = decltype(tag)::value;
        if constexpr (W >= 20 && W <= 48) {
            if (rows <= 2) {
                auto run = [&](auto r) {
                    constexpr int n = decltype(r)::value;
                    if (m.outputs <= 2048) {
                        fused_splitk_dp4a_kernel<n, W, 4><<<dim3(m.outputs >> 6, matrices, blocks), 128, 0, stream>>>(
                            x, m, meta, partial, second);
                    } else {
                        fused_splitk_dp4a_kernel<n, W, 8><<<dim3(m.outputs >> 7, matrices, blocks), 256, 0, stream>>>(
                            x, m, meta, partial, second);
                    }
                };
                if (rows == 1) run(std::integral_constant<int, 1>{});
                else run(std::integral_constant<int, 2>{});
            } else {
                fused_splitk_mma_kernel<W><<<dim3(m.outputs >> 7, matrices, blocks), 256, 0, stream>>>(
                    x, m, rows, meta, partial, second);
            }
        }
    });
    check_cuda(cudaGetLastError(), "fitq fused_splitk");
}

} // namespace small_detail
