#pragma once

// Dense projections above eight rows. Included inside fitq::proj_detail.
// Bank-conflict-free XOR swizzles for 64B and 128B shared-memory rows in 16B units.
__device__ __forceinline__ int swizzle_64b(int row, int col16) {
    return (col16 ^ ((row >> 1) & 3)) << 4;
}

__device__ __forceinline__ int swizzle_128b(int row, int col16) {
    return (col16 ^ (row & 7)) << 4;
}

// L2-friendly CTA swizzling (groups 8 M-tiles per N-block when both dimensions > 1).
__device__ __forceinline__ void swizzle_cta_m8(int& block_n128, int& block_my) {
    if (gridDim.y > 1 && gridDim.x > 1) {
        constexpr int kGroupM = 8;
        const int num_m = static_cast<int>(gridDim.y);
        const int num_n = static_cast<int>(gridDim.x);
        const int linear = block_my * num_n + block_n128;
        const int group_size = kGroupM * num_n;
        const int group_id = linear / group_size;
        const int first_m = group_id * kGroupM;
        const int gm = min(kGroupM, num_m - first_m);
        const int in_group = linear - group_id * group_size;
        block_my = first_m + (in_group % gm);
        block_n128 = in_group / gm;
    }
}

// Shared 4-warp MMA epilogue for BM in {32, 64}, BN = 128, NT = 2.
// Stages 32 rows per barrier for rot_out == 128, or scalar-stores for rot_out == 1.
template<int BM, class Out>
__device__ __forceinline__ void store_mma_epilogue_4w(
    const float (&dot)[BM / 16][2][2][4],
    const float (&bias)[BM / 16][2],
    float (&smem_y)[32][132],
    const View& m,
    float c_eff,
    int block_n128,
    int block_r,
    int rows,
    int stride,
    Out* __restrict__ y,
    bool residual,
    int wid,
    int lane
) {
    constexpr int MT = BM / 16;
    constexpr int NT = 2;
    const int group = lane >> 2;
    const int tid4 = lane & 3;
    const int out_base = block_n128 * 128;

    if (m.rot_out == 1) {
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int n_col0 = (block_n128 * 8 + wid * 2 + nt) * 16 + tid4 * 2;
            const float s_t0 = m.scales[n_col0] * m.unit;
            const float s_t1 = m.scales[n_col0 + 1] * m.unit;
            const float s_b0 = m.scales[n_col0 + 8] * m.unit;
            const float s_b1 = m.scales[n_col0 + 9] * m.unit;
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int gr0 = block_r + mt * 16 + group;
                const int gr1 = gr0 + 8;
                if (gr0 < rows) {
                    Out* row0 = y + static_cast<size_t>(gr0) * stride + n_col0;
                    store_out1(row0 + 0, s_t0 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][0][0]), residual);
                    store_out1(row0 + 1, s_t1 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][0][1]), residual);
                    store_out1(row0 + 8, s_b0 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][1][0]), residual);
                    store_out1(row0 + 9, s_b1 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][1][1]), residual);
                }
                if (gr1 < rows) {
                    Out* row1 = y + static_cast<size_t>(gr1) * stride + n_col0;
                    store_out1(row1 + 0, s_t0 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][0][2]), residual);
                    store_out1(row1 + 1, s_t1 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][0][3]), residual);
                    store_out1(row1 + 8, s_b0 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][1][2]), residual);
                    store_out1(row1 + 9, s_b1 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][1][3]), residual);
                }
            }
        }
        return;
    }

    const int col = out_base + lane * 4;
    constexpr int kEpiStages = BM / 32;
    #pragma unroll
    for (int mb = 0; mb < kEpiStages; ++mb) {
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int mt = mb * 2 + ms;
            const int sr0 = ms * 16 + group;
            const int sr1 = sr0 + 8;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int n_col0 = (block_n128 * 8 + wid * 2 + nt) * 16 + tid4 * 2;
                const float s_t0 = m.scales[n_col0] * m.unit;
                const float s_t1 = m.scales[n_col0 + 1] * m.unit;
                const float s_b0 = m.scales[n_col0 + 8] * m.unit;
                const float s_b1 = m.scales[n_col0 + 9] * m.unit;
                const int cb = (wid * 2 + nt) * 16 + tid4 * 2;
                *reinterpret_cast<float2*>(&smem_y[sr0][cb]) = make_float2(
                    s_t0 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][0][0]),
                    s_t1 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][0][1]));
                *reinterpret_cast<float2*>(&smem_y[sr1][cb]) = make_float2(
                    s_t0 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][0][2]),
                    s_t1 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][0][3]));
                *reinterpret_cast<float2*>(&smem_y[sr0][cb + 8]) = make_float2(
                    s_b0 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][1][0]),
                    s_b1 * fmaf(-c_eff, bias[mt][0], dot[mt][nt][1][1]));
                *reinterpret_cast<float2*>(&smem_y[sr1][cb + 8]) = make_float2(
                    s_b0 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][1][2]),
                    s_b1 * fmaf(-c_eff, bias[mt][1], dot[mt][nt][1][3]));
            }
        }
        __syncthreads();

        for (int r = wid; r < 32; r += 4) {
            const int gr = block_r + mb * 32 + r;
            if (gr >= rows) continue;
            const float4 p = *reinterpret_cast<const float4*>(&smem_y[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            had128(v, lane);
            apply_signs4(v, m.out_signs, col);
            store_out4(y + static_cast<size_t>(gr) * stride + col, v, residual);
        }
        if (mb + 1 < kEpiStages) __syncthreads();
    }
}

// Dense INT8 Tensor Core (mma.m16n8k32.s8) block-128 A8 projection for packed FITQ codes (rows > 8).
// 4 warps (128 threads), BM in {32, 64}, BN = 128, BK = 128, 2-stage cp.async.cg pipeline,
// ldmatrix.x4 for A (loaded once per k32 across both N-tiles), 0-ULP identical to project_a8_dp4a_kernel.
// Grid: (outputs / 128, ceil(rows / BM), splits), Block: 128 (4 warps x 2 16x16 N-tiles).
template<int BM, int FixedW, bool SplitK, class Out>
__global__ __launch_bounds__(128, (BM == 32 && SplitK) ? 3 : 2)
void project_a8_mma_kernel(
    const int8_t* __restrict__ a_in,
    const float2* __restrict__ meta_in,
    View m,
    int rows,
    int stride,
    Out* __restrict__ y,
    int32_t* __restrict__ partial,
    bool residual
) {
    static_assert(BM == 32 || BM == 64);
    static_assert(FixedW >= 0 && FixedW <= 48);
    constexpr int MT = BM / 16;
    constexpr int NT = 2;
    constexpr int Y_STRIDE = 132;
    constexpr int W_STOR = (FixedW > 0) ? FixedW : 48;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    int block_n128 = static_cast<int>(blockIdx.x);
    int block_my = static_cast<int>(blockIdx.y);
    if constexpr (!SplitK) {
        swizzle_cta_m8(block_n128, block_my);
    }

    const int block_r = block_my * BM;
    const int inputs = m.inputs;
    const int n_tiles = m.outputs >> 4;
    const int words = FixedW > 0 ? FixedW : m.words;
    const bool needs_xor = (FixedW > 0) ? (FixedW >= 40) : (words >= 40);
    const int n_blocks = inputs >> 7;
    const int b_begin = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * blockIdx.z) / gridDim.z) : 0;
    const int b_end = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * (blockIdx.z + 1u)) / gridDim.z) : n_blocks;
    if (b_begin >= b_end) return;

    const bool a_aligned16 = (reinterpret_cast<uintptr_t>(a_in) & 15u) == 0u;
    const bool w_aligned16 = (reinterpret_cast<uintptr_t>(m.data) & 15u) == 0u;

    // Keep tr before meta so tr is always 16-byte aligned for cp.async (including SplitK == true).
    alignas(16) __shared__ union {
        struct {
            int8_t a[2][BM][128];
            uint32_t tr[2][8][8 * W_STOR];
            float2 meta[SplitK ? 1 : 2][SplitK ? 1 : BM];
        } pipe;
        float y[SplitK ? 1 : 32][SplitK ? 1 : Y_STRIDE];
    } smem;

    float dot[SplitK ? 1 : MT][SplitK ? 1 : NT][2][4] = {};
    float bias[SplitK ? 1 : MT][2] = {};

    auto unpack = [&](const uint32_t* tile, uint32_t& top, uint32_t& bot) {
        const uint32_t sign = needs_xor ? 0x80808080u : 0u;
        top = decode4(tile, words, lane * 4) ^ sign;
        bot = decode4(tile, words, lane * 4 + 128) ^ sign;
    };

    const uint32_t* streams = static_cast<const uint32_t*>(m.data);
    const size_t k16_stride_u32 = static_cast<size_t>(n_tiles) * words;
    const uint32_t* tr_block = streams + static_cast<size_t>(block_n128 * 8) * words;

    const int load_r = tid >> 3;  // 0..15
    const int load_c16 = tid & 7; // 0..7

    auto issue_block = [&](int stage, int b) __attribute__((always_inline)) {
        const int k_byte = b * 128 + load_c16 * 16;
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 16) {
            const int r = r_off + load_r;
            const int gr = block_r + r;
            int8_t* dst_a = &smem.pipe.a[stage][r][swizzle_128b(r, load_c16)];
            if (a_aligned16) {
                const bool valid = gr < rows;
                qwen4::cp_async_cg_16_zfill(dst_a, a_in + static_cast<size_t>(valid ? gr : 0) * inputs + k_byte, valid ? 16 : 0);
            } else if (gr < rows) {
                const uint64_t* src8 = reinterpret_cast<const uint64_t*>(
                    a_in + static_cast<size_t>(gr) * inputs + k_byte);
                *reinterpret_cast<uint64_t*>(dst_a) = src8[0];
                *reinterpret_cast<uint64_t*>(dst_a + 8) = src8[1];
            } else {
                *reinterpret_cast<uint64_t*>(dst_a) = 0ull;
                *reinterpret_cast<uint64_t*>(dst_a + 8) = 0ull;
            }
        }
        if constexpr (!SplitK) {
            if (tid < BM) {
                const int gr = block_r + tid;
                smem.pipe.meta[stage][tid] = (gr < rows)
                    ? __ldg(meta_in + static_cast<size_t>(gr) * n_blocks + b)
                    : make_float2(0.0f, 0.0f);
            }
        }
        const uint32_t* t0 = tr_block + static_cast<size_t>(b * 8) * k16_stride_u32;
        if (w_aligned16) {
            if constexpr (FixedW > 0) {
                constexpr int ROW_U4 = 2 * FixedW;
                constexpr int TOT_U4 = 8 * ROW_U4;
                #pragma unroll
                for (int c = tid; c < TOT_U4; c += 128) {
                    const int ks = c / ROW_U4;
                    const int u32 = (c - ks * ROW_U4) * 4;
                    qwen4::cp_async_cg_16(&smem.pipe.tr[stage][ks][u32],
                                     t0 + static_cast<size_t>(ks) * k16_stride_u32 + u32);
                }
            } else {
                const int row_u4 = 2 * words;
                const int tot_u4 = 8 * row_u4;
                for (int c = tid; c < tot_u4; c += 128) {
                    const int ks = c / row_u4;
                    const int u32 = (c - ks * row_u4) * 4;
                    qwen4::cp_async_cg_16(&smem.pipe.tr[stage][ks][u32],
                                     t0 + static_cast<size_t>(ks) * k16_stride_u32 + u32);
                }
            }
        } else {
            const int row_u32 = 8 * words;
            const int tot_u32 = 8 * row_u32;
            for (int c = tid; c < tot_u32; c += 128) {
                const int ks = c / row_u32;
                const int u32 = c - ks * row_u32;
                smem.pipe.tr[stage][ks][u32] = __ldg(t0 + static_cast<size_t>(ks) * k16_stride_u32 + u32);
            }
        }
        qwen4::cp_async_commit();
    };

    issue_block(0, b_begin);
    qwen4::cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int b = b_begin; b < b_end; ++b) {
        const int cur = (b - b_begin) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (b + 1 < b_end);
        if (has_next) issue_block(nxt, b + 1);

        if constexpr (!SplitK) {
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                bias[mt][0] += smem.pipe.meta[cur][mt * 16 + group].y;
                bias[mt][1] += smem.pipe.meta[cur][mt * 16 + group + 8].y;
            }
        }

        if constexpr (SplitK) {
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int tile_in_cta = wid * 2 + nt;
                int32_t acc[MT][2][4] = {};
                #pragma unroll
                for (int k32 = 0; k32 < 4; ++k32) {
                    const uint32_t* st0 = &smem.pipe.tr[cur][k32 * 2][tile_in_cta * words];
                    const uint32_t* st1 = &smem.pipe.tr[cur][k32 * 2 + 1][tile_in_cta * words];
                    uint32_t b_top0, b_top1, b_bot0, b_bot1;
                    unpack(st0, b_top0, b_bot0);
                    unpack(st1, b_top1, b_bot1);
                    const int a_c16 = k32 * 2 + (lane >> 4);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int a_row = mt * 16 + (lane & 15);
                        uint32_t a[4];
                        qwen4::ldmatrix_x4(a[0], a[1], a[2], a[3],
                                    &smem.pipe.a[cur][a_row][swizzle_128b(a_row, a_c16)]);
                        mma_m16n8k32_s8(acc[mt][0], a, b_top0, b_top1);
                        mma_m16n8k32_s8(acc[mt][1], a, b_bot0, b_bot1);
                    }
                }
                const int cb = tile_in_cta * 16 + tid4 * 2;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int gr0 = block_r + mt * 16 + group;
                    const int gr1 = gr0 + 8;
                    if (gr0 < rows) {
                        int32_t* p0 = partial + ((static_cast<size_t>(block_n128) * rows + gr0) * n_blocks + b) * 128;
                        *reinterpret_cast<int2*>(p0 + cb) = make_int2(acc[mt][0][0], acc[mt][0][1]);
                        *reinterpret_cast<int2*>(p0 + cb + 8) = make_int2(acc[mt][1][0], acc[mt][1][1]);
                    }
                    if (gr1 < rows) {
                        int32_t* p1 = partial + ((static_cast<size_t>(block_n128) * rows + gr1) * n_blocks + b) * 128;
                        *reinterpret_cast<int2*>(p1 + cb) = make_int2(acc[mt][0][2], acc[mt][0][3]);
                        *reinterpret_cast<int2*>(p1 + cb + 8) = make_int2(acc[mt][1][2], acc[mt][1][3]);
                    }
                }
            }
        } else {
            int32_t acc[MT][NT][2][4] = {};
            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                uint32_t a[MT][4];
                const int a_c16 = k32 * 2 + (lane >> 4);
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int a_row = mt * 16 + (lane & 15);
                    qwen4::ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                                &smem.pipe.a[cur][a_row][swizzle_128b(a_row, a_c16)]);
                }
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int tile_in_cta = wid * 2 + nt;
                    const uint32_t* st0 = &smem.pipe.tr[cur][k32 * 2][tile_in_cta * words];
                    const uint32_t* st1 = &smem.pipe.tr[cur][k32 * 2 + 1][tile_in_cta * words];
                    uint32_t b_top0, b_top1, b_bot0, b_bot1;
                    unpack(st0, b_top0, b_bot0);
                    unpack(st1, b_top1, b_bot1);
                    #pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        mma_m16n8k32_s8(acc[mt][nt][0], a[mt], b_top0, b_top1);
                        mma_m16n8k32_s8(acc[mt][nt][1], a[mt], b_bot0, b_bot1);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float mx0 = smem.pipe.meta[cur][mt * 16 + group].x;
                const float mx1 = smem.pipe.meta[cur][mt * 16 + group + 8].x;
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        dot[mt][nt][j][0] = fmaf(mx0, static_cast<float>(acc[mt][nt][j][0]), dot[mt][nt][j][0]);
                        dot[mt][nt][j][1] = fmaf(mx0, static_cast<float>(acc[mt][nt][j][1]), dot[mt][nt][j][1]);
                        dot[mt][nt][j][2] = fmaf(mx1, static_cast<float>(acc[mt][nt][j][2]), dot[mt][nt][j][2]);
                        dot[mt][nt][j][3] = fmaf(mx1, static_cast<float>(acc[mt][nt][j][3]), dot[mt][nt][j][3]);
                    }
                }
            }
        }

        if (has_next) {
            qwen4::cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (!SplitK) {
        __syncthreads();
        const float c_eff = needs_xor ? (centre(words) - 128.0f) : centre(words);
        store_mma_epilogue_4w<BM, Out>(
            dot, bias, smem.y, m, c_eff, block_n128, block_r, rows, stride, y, residual, wid, lane);
    }
}

// Dedicated plain8 (W == 64) dense MMA kernel: 4 warps, BM in {32, 64}, BN = 128, BK = 64.
// Stages both activations and row-major plain8 weights via 2-stage cp.async.cg + ldmatrix.x4.
template<int BM, bool SplitK, class Out>
__global__ __launch_bounds__(128, (BM == 32 && SplitK) ? 3 : 2)
void project_a8_mma_plain8_kernel(
    const int8_t* __restrict__ a_in,
    const float2* __restrict__ meta_in,
    View m,
    int rows,
    int stride,
    Out* __restrict__ y,
    int32_t* __restrict__ partial,
    bool residual
) {
    static_assert(BM == 32 || BM == 64);
    constexpr int MT = BM / 16;
    constexpr int NT = 2;
    constexpr int Y_STRIDE = 132;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    int block_n128 = static_cast<int>(blockIdx.x);
    int block_my = static_cast<int>(blockIdx.y);
    if constexpr (!SplitK) {
        swizzle_cta_m8(block_n128, block_my);
    }

    const int block_r = block_my * BM;
    const int out_base = block_n128 * 128;
    const int inputs = m.inputs;
    const int n_blocks = inputs >> 7;
    const int b_begin = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * blockIdx.z) / gridDim.z) : 0;
    const int b_end = SplitK ? static_cast<int>((static_cast<uint32_t>(n_blocks) * (blockIdx.z + 1u)) / gridDim.z) : n_blocks;
    if (b_begin >= b_end) return;

    const int h_begin = b_begin * 2;
    const int h_end = b_end * 2;
    const bool a_aligned16 = (reinterpret_cast<uintptr_t>(a_in) & 15u) == 0u;
    const bool w_aligned16 = (reinterpret_cast<uintptr_t>(m.data) & 15u) == 0u;
    const uint8_t* plain_w = static_cast<const uint8_t*>(m.data);

    alignas(16) __shared__ union {
        struct {
            int8_t a[2][BM][64];
            int8_t p8[2][128][64];
        } pipe;
        float y[SplitK ? 1 : 32][SplitK ? 1 : Y_STRIDE];
    } smem;

    float dot[SplitK ? 1 : MT][SplitK ? 1 : NT][2][4] = {};
    float bias[SplitK ? 1 : MT][2] = {};
    int32_t acc[MT][NT][2][4] = {};

    const int load_r = tid >> 2;  // 0..31
    const int load_c16 = tid & 3; // 0..3

    auto issue_half = [&](int stage, int half_idx) __attribute__((always_inline)) {
        const int k_byte = half_idx * 64 + load_c16 * 16;
        #pragma unroll
        for (int r_off = 0; r_off < BM; r_off += 32) {
            const int r = r_off + load_r;
            const int gr = block_r + r;
            int8_t* dst_a = &smem.pipe.a[stage][r][swizzle_64b(r, load_c16)];
            if (a_aligned16) {
                const bool valid = gr < rows;
                qwen4::cp_async_cg_16_zfill(dst_a, a_in + static_cast<size_t>(valid ? gr : 0) * inputs + k_byte, valid ? 16 : 0);
            } else if (gr < rows) {
                const uint64_t* src8 = reinterpret_cast<const uint64_t*>(
                    a_in + static_cast<size_t>(gr) * inputs + k_byte);
                *reinterpret_cast<uint64_t*>(dst_a) = src8[0];
                *reinterpret_cast<uint64_t*>(dst_a + 8) = src8[1];
            } else {
                *reinterpret_cast<uint64_t*>(dst_a) = 0ull;
                *reinterpret_cast<uint64_t*>(dst_a + 8) = 0ull;
            }
        }
        #pragma unroll
        for (int n_off = 0; n_off < 128; n_off += 32) {
            const int rn = n_off + load_r;
            int8_t* dst_w = &smem.pipe.p8[stage][rn][swizzle_64b(rn, load_c16)];
            const uint8_t* src_w = plain_w + static_cast<size_t>(out_base + rn) * inputs + k_byte;
            if (w_aligned16) {
                qwen4::cp_async_cg_16(dst_w, src_w);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) dst_w[i] = static_cast<int8_t>(src_w[i]);
            }
        }
        qwen4::cp_async_commit();
    };

    issue_half(0, h_begin);
    qwen4::cp_async_wait<0>();
    __syncthreads();

    #pragma unroll 1
    for (int h = h_begin; h < h_end; ++h) {
        const int cur = (h - h_begin) & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (h + 1 < h_end);
        if (has_next) issue_half(nxt, h + 1);

        #pragma unroll
        for (int k32 = 0; k32 < 2; ++k32) {
            uint32_t a[MT][4];
            const int a_c16 = k32 * 2 + (lane >> 4);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int a_row = mt * 16 + (lane & 15);
                qwen4::ldmatrix_x4(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                            &smem.pipe.a[cur][a_row][swizzle_64b(a_row, a_c16)]);
            }
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int b_row = (wid * 2 + nt) * 16 + (lane & 15);
                uint32_t b_top0, b_bot0, b_top1, b_bot1;
                qwen4::ldmatrix_x4(b_top0, b_bot0, b_top1, b_bot1,
                            &smem.pipe.p8[cur][b_row][swizzle_64b(b_row, a_c16)]);
                b_top0 ^= 0x80808080u;
                b_bot0 ^= 0x80808080u;
                b_top1 ^= 0x80808080u;
                b_bot1 ^= 0x80808080u;
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma_m16n8k32_s8(acc[mt][nt][0], a[mt], b_top0, b_top1);
                    mma_m16n8k32_s8(acc[mt][nt][1], a[mt], b_bot0, b_bot1);
                }
            }
        }

        if (h & 1) {
            const int b = h >> 1;
            if constexpr (SplitK) {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int gr0 = block_r + mt * 16 + group;
                    const int gr1 = gr0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int cb = (wid * 2 + nt) * 16 + tid4 * 2;
                        if (gr0 < rows) {
                            int32_t* p0 = partial + ((static_cast<size_t>(block_n128) * rows + gr0) * n_blocks + b) * 128;
                            *reinterpret_cast<int2*>(p0 + cb) = make_int2(acc[mt][nt][0][0], acc[mt][nt][0][1]);
                            *reinterpret_cast<int2*>(p0 + cb + 8) = make_int2(acc[mt][nt][1][0], acc[mt][nt][1][1]);
                        }
                        if (gr1 < rows) {
                            int32_t* p1 = partial + ((static_cast<size_t>(block_n128) * rows + gr1) * n_blocks + b) * 128;
                            *reinterpret_cast<int2*>(p1 + cb) = make_int2(acc[mt][nt][0][2], acc[mt][nt][0][3]);
                            *reinterpret_cast<int2*>(p1 + cb + 8) = make_int2(acc[mt][nt][1][2], acc[mt][nt][1][3]);
                        }
                        acc[mt][nt][0][0] = 0; acc[mt][nt][0][1] = 0; acc[mt][nt][0][2] = 0; acc[mt][nt][0][3] = 0;
                        acc[mt][nt][1][0] = 0; acc[mt][nt][1][1] = 0; acc[mt][nt][1][2] = 0; acc[mt][nt][1][3] = 0;
                    }
                }
            } else {
                #pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int gr0 = block_r + mt * 16 + group;
                    const int gr1 = gr0 + 8;
                    const float2 m0 = (gr0 < rows) ? __ldg(meta_in + static_cast<size_t>(gr0) * n_blocks + b) : make_float2(0.0f, 0.0f);
                    const float2 m1 = (gr1 < rows) ? __ldg(meta_in + static_cast<size_t>(gr1) * n_blocks + b) : make_float2(0.0f, 0.0f);
                    bias[mt][0] += m0.y;
                    bias[mt][1] += m1.y;
                    #pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            dot[mt][nt][j][0] = fmaf(m0.x, static_cast<float>(acc[mt][nt][j][0]), dot[mt][nt][j][0]);
                            dot[mt][nt][j][1] = fmaf(m0.x, static_cast<float>(acc[mt][nt][j][1]), dot[mt][nt][j][1]);
                            dot[mt][nt][j][2] = fmaf(m1.x, static_cast<float>(acc[mt][nt][j][2]), dot[mt][nt][j][2]);
                            dot[mt][nt][j][3] = fmaf(m1.x, static_cast<float>(acc[mt][nt][j][3]), dot[mt][nt][j][3]);
                            acc[mt][nt][j][0] = 0; acc[mt][nt][j][1] = 0; acc[mt][nt][j][2] = 0; acc[mt][nt][j][3] = 0;
                        }
                    }
                }
            }
        }

        if (has_next) {
            qwen4::cp_async_wait<0>();
            __syncthreads();
        }
    }

    if constexpr (!SplitK) {
        __syncthreads();
        const float c_eff = centre(64) - 128.0f;
        store_mma_epilogue_4w<BM, Out>(
            dot, bias, smem.y, m, c_eff, block_n128, block_r, rows, stride, y, residual, wid, lane);
    }
}

template<int BM, bool SplitK, class Out>
inline void launch_dense_mma(
    cudaStream_t stream, dim3 grid, const int8_t* a_buf, const float2* meta_buf,
    View m, int rows, int stride, Out* y, int32_t* partial, bool residual
) {
    // Split-K only writes integer partials. Share its implementation across both output types.
    using Dst = std::conditional_t<SplitK, __half, Out>;
    Dst* dst = nullptr;
    if constexpr (!SplitK) dst = y;
    dispatch_dense_words(m.words, [&](auto tag) {
        constexpr int W = decltype(tag)::value;
        if constexpr (W == 64)
            project_a8_mma_plain8_kernel<BM, SplitK, Dst><<<grid, 128, 0, stream>>>(
                a_buf, meta_buf, m, rows, stride, dst, partial, residual);
        else
            project_a8_mma_kernel<BM, W, SplitK, Dst><<<grid, 128, 0, stream>>>(
                a_buf, meta_buf, m, rows, stride, dst, partial, residual);
    });
    check_cuda(cudaGetLastError(), "fitq project_a8_mma_kernel");
}
