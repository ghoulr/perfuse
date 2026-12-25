#pragma once

// GPU-bucketed grouped EXL3 expert projections for Qwen4 MoE prefill / large batches.
// Groups routed (token, k) rows by expert on-device with zero host sync and fuses
// gate/up input Hadamard, SiLU*mul, and down input Hadamard to avoid large partial buffers.

namespace qwen4 {

constexpr int MOE_GROUPED_BM = 32;
constexpr int MOE_GROUPED_MIN_TOKENS = 16;
constexpr int MOE_GROUPED_MAX_CHUNK_TOKENS = 4096;
constexpr size_t MOE_GROUPED_DOWN_LIMIT = 32ULL * 1024 * 1024;
constexpr int MOE_GROUPED_DOWN_SLICE = 512;

inline size_t moe_grouped_down_bytes(size_t rows, size_t H) {
    // A short final chunk may use the full width even when the main chunk is sliced.
    return std::min(rows * H * sizeof(float),
                    std::max(MOE_GROUPED_DOWN_LIMIT, rows * MOE_GROUPED_DOWN_SLICE * sizeof(float)));
}

inline int moe_grouped_chunk_tokens(size_t T, size_t K, size_t MOE_I, size_t scratch_bytes) {
    size_t bytes_per_tok = K * MOE_I * sizeof(fp16);
    if (bytes_per_tok == 0) return 0;
    size_t cap = scratch_bytes / bytes_per_tok;
    return static_cast<int>(std::min<size_t>({T, static_cast<size_t>(MOE_GROUPED_MAX_CHUNK_TOKENS), cap}));
}

inline int moe_grouped_max_tiles(int cm, int E) {
    if (cm <= E) return cm;
    return E + (cm - E) / MOE_GROUPED_BM;
}

struct MoeGroupedScratch {
    DeviceBuf exp_counts;  // [E] int32
    DeviceBuf exp_cursor;  // [E] int32
    DeviceBuf sorted_m;    // [max_m] int32
    DeviceBuf tile_expert; // [max_tiles] int32
    DeviceBuf tile_start;  // [max_tiles] int32
    DeviceBuf tile_count;  // [max_tiles] int32
    DeviceBuf num_tiles;   // [1] int32

    bool ensure(size_t E, size_t max_m) {
        if (E == 0 || max_m == 0) return false;
        size_t max_t = static_cast<size_t>(
            moe_grouped_max_tiles(static_cast<int>(max_m), static_cast<int>(E)));
        bool moved = false;
        moved |= exp_counts.ensure(E * sizeof(int32_t));
        moved |= exp_cursor.ensure(E * sizeof(int32_t));
        moved |= sorted_m.ensure(max_m * sizeof(int32_t));
        moved |= tile_expert.ensure(max_t * sizeof(int32_t));
        moved |= tile_start.ensure(max_t * sizeof(int32_t));
        moved |= tile_count.ensure(max_t * sizeof(int32_t));
        moved |= num_tiles.ensure(sizeof(int32_t));
        return moved;
    }
};

__global__ void moe_bucket_count_kernel(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ exp_counts,
    int cm, int m_offset, int E
) {
    __shared__ int32_t s_cnt[512];
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int m = idx; m < cm; m += stride) {
        int e = topk_idx[static_cast<size_t>(m_offset) + m];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int c = s_cnt[e];
        if (c != 0) atomicAdd(&exp_counts[e], c);
    }
}

__global__ void moe_bucket_scan_kernel(
    const int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_start,
    int32_t* __restrict__ tile_count,
    int32_t* __restrict__ num_tiles,
    int E
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    int cnt = (tid < E) ? exp_counts[tid] : 0;
    int nt = (cnt + MOE_GROUPED_BM - 1) / MOE_GROUPED_BM;

    int r_inc = cnt;
    int t_inc = nt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int r_up = __shfl_up_sync(0xffffffffu, r_inc, off);
        int t_up = __shfl_up_sync(0xffffffffu, t_inc, off);
        if (lane >= off) {
            r_inc += r_up;
            t_inc += t_up;
        }
    }

    __shared__ int32_t s_warp_r[16];
    __shared__ int32_t s_warp_t[16];
    if (lane == 31) {
        s_warp_r[wid] = r_inc;
        s_warp_t[wid] = t_inc;
    }
    __syncthreads();

    if (wid == 0) {
        int wr = (lane < 16) ? s_warp_r[lane] : 0;
        int wt = (lane < 16) ? s_warp_t[lane] : 0;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int wr_up = __shfl_up_sync(0xffffffffu, wr, off);
            int wt_up = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) {
                wr += wr_up;
                wt += wt_up;
            }
        }
        if (lane < 16) {
            s_warp_r[lane] = wr;
            s_warp_t[lane] = wt;
        }
    }
    __syncthreads();

    int r_base = (wid > 0) ? s_warp_r[wid - 1] : 0;
    int t_base = (wid > 0) ? s_warp_t[wid - 1] : 0;
    int row_off = r_base + r_inc - cnt;
    int tile_off = t_base + t_inc - nt;

    if (tid < E) {
        exp_cursor[tid] = row_off;
        if (tid == E - 1) {
            *num_tiles = tile_off + nt;
        }
        for (int t = 0; t < nt; ++t) {
            int idx = tile_off + t;
            int start = row_off + t * MOE_GROUPED_BM;
            int rem = cnt - t * MOE_GROUPED_BM;
            tile_expert[idx] = tid;
            tile_start[idx] = start;
            tile_count[idx] = (rem < MOE_GROUPED_BM) ? rem : MOE_GROUPED_BM;
        }
    }
}

__global__ void moe_bucket_scatter_kernel(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ exp_cursor,
    int32_t* __restrict__ sorted_m,
    int cm, int m_offset
) {
    int local_m = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_m >= cm) return;
    int e = topk_idx[static_cast<size_t>(m_offset) + local_m];
    int pos = atomicAdd(&exp_cursor[e], 1);
    sorted_m[pos] = local_m;
}

inline void launch_moe_buckets(cudaStream_t stream, const MoeGroupedScratch& sc,
                               const int32_t* topk_idx, int cm, int m_off, int E) {
    check_cuda(cudaMemsetAsync(sc.exp_counts.ptr, 0,
                               static_cast<size_t>(E) * sizeof(int32_t), stream),
               "zero moe exp_counts");
    int count_blocks = std::min((cm + 255) / 256, 64);
    moe_bucket_count_kernel<<<count_blocks, 256, 0, stream>>>(
        topk_idx, sc.exp_counts.as<int32_t>(), cm, m_off, E);
    check_cuda(cudaGetLastError(), "moe_bucket_count_kernel");

    moe_bucket_scan_kernel<<<1, 512, 0, stream>>>(
        sc.exp_counts.as<int32_t>(), sc.exp_cursor.as<int32_t>(),
        sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
        sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(), E);
    check_cuda(cudaGetLastError(), "moe_bucket_scan_kernel");

    moe_bucket_scatter_kernel<<<(cm + 255) / 256, 256, 0, stream>>>(
        topk_idx, sc.exp_cursor.as<int32_t>(),
        sc.sorted_m.as<int32_t>(), cm, m_off);
    check_cuda(cudaGetLastError(), "moe_bucket_scatter_kernel");
}

// Fused grouped Gate + Up EXL3 projection + SiLU*mul + Down input Hadamard transform.
// Each 4-warp CTA computes up to 32 rows of one expert across 128 output columns (one had128 block),
// writing the Hadamard-transformed FP16 input for down_proj directly into x_rot_down[sorted_pos, I].
template<int RateG, int BookG, int RateU, int BookU>
__launch_bounds__(128, 4)
__global__ void moe_grouped_gate_up_kernel(
    const fp16* __restrict__ x,                   // [T, H]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [1]
    const uint32_t* const* __restrict__ trs_g,    // [E]
    const fp16* const* __restrict__ suhs_g,       // [E]
    const fp16* const* __restrict__ svhs_g,       // [E]
    const int32_t* __restrict__ rates_g,          // [E]
    const int32_t* __restrict__ books_g,          // [E]
    const uint32_t* const* __restrict__ trs_u,    // [E]
    const fp16* const* __restrict__ suhs_u,       // [E]
    const fp16* const* __restrict__ svhs_u,       // [E]
    const int32_t* __restrict__ rates_u,          // [E]
    const int32_t* __restrict__ books_u,          // [E]
    const fp16* const* __restrict__ suhs_d,       // [E]
    fp16* __restrict__ x_rot_down,                // [cm, I]
    int H, int I, int K, int t_offset
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles) return;

    const int n_block = blockIdx.x;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);
    const int active_rows = has_m1 ? 32 : 16;

    constexpr int A_STRIDE = 136; // 128 + 8 fp16 (68 uint32, 68 % 32 == 4 -> conflict-free)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)

    __shared__ int32_t s_tok[32];
    __shared__ alignas(16) union {
        struct {
            fp16 ag[32][A_STRIDE];
            fp16 au[32][A_STRIDE];
        } a;
        struct {
            float cg[16][C_STRIDE];
            float cu[16][C_STRIDE];
        } c;
    } smem;

    if (threadIdx.x < 32) {
        if (threadIdx.x < row_count) {
            int local_m = sorted_m[row_start + threadIdx.x];
            s_tok[threadIdx.x] = t_offset + local_m / K;
        } else {
            s_tok[threadIdx.x] = -1;
        }
    }
    __syncthreads();

    const uint32_t* tr_g = trs_g[e];
    const uint32_t* tr_u = trs_u[e];
    const fp16* suh_g = suhs_g[e];
    const fp16* suh_u = suhs_u[e];
    const int rate_g = RateG > 0 ? RateG : rates_g[e];
    const int book_g = BookG >= 0 ? BookG : books_g[e];
    const int rate_u = RateU > 0 ? RateU : rates_u[e];
    const int book_u = BookU >= 0 ? BookU : books_u[e];
    const int step_g = 4 * rate_g;
    const int step_u = 4 * rate_u;
    const int cols = I / 16;
    const int n_tile_base = n_block * 8 + wid * 2;

    float sum_g[2][2][2][4] = {};
    float sum_u[2][2][2][4] = {};

    const int k_blocks = H / 128;
    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * 128;
        const auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_g + k_base + lane * 4);
        const auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_u + k_base + lane * 4);

        for (int r = wid; r < active_rows; r += 4) {
            if (r < row_count) {
                const int tok = s_tok[r];
                const auto xp = *reinterpret_cast<const exl3::Pack<fp16>*>(
                    x + static_cast<size_t>(tok) * H + k_base + lane * 4);
                float vg[4], vu[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    vg[j] = __half2float(__hmul(xp.v[j], sg.v[j]));
                    vu[j] = __half2float(__hmul(xp.v[j], su.v[j]));
                }
                exl3::had128(vg, lane);
                exl3::had128(vu, lane);
                exl3::Pack<fp16> og, ou;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    og.v[j] = __float2half(vg[j]);
                    ou.v[j] = __float2half(vu[j]);
                }
                *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a.ag[r][lane * 4]) = og;
                *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a.au[r][lane * 4]) = ou;
            } else {
                exl3::Pack<fp16> zp = {};
                *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a.ag[r][lane * 4]) = zp;
                *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a.au[r][lane * 4]) = zp;
            }
        }
        __syncthreads();

        const uint32_t* ag0 = reinterpret_cast<const uint32_t*>(&smem.a.ag[group][0]);
        const uint32_t* ag1 = reinterpret_cast<const uint32_t*>(&smem.a.ag[group + 8][0]);
        const uint32_t* ag2 = reinterpret_cast<const uint32_t*>(&smem.a.ag[16 + group][0]);
        const uint32_t* ag3 = reinterpret_cast<const uint32_t*>(&smem.a.ag[24 + group][0]);

        const uint32_t* au0 = reinterpret_cast<const uint32_t*>(&smem.a.au[group][0]);
        const uint32_t* au1 = reinterpret_cast<const uint32_t*>(&smem.a.au[group + 8][0]);
        const uint32_t* au2 = reinterpret_cast<const uint32_t*>(&smem.a.au[16 + group][0]);
        const uint32_t* au3 = reinterpret_cast<const uint32_t*>(&smem.a.au[24 + group][0]);

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int k_tile = kb * 8 + ks;
            const int c0 = ks * 8 + tid;
            const int c1 = c0 + 4;

            const uint32_t fg0[4] = {ag0[c0], ag1[c0], ag0[c1], ag1[c1]};
            uint32_t fg1[4];
            if (has_m1) {
                fg1[0] = ag2[c0]; fg1[1] = ag3[c0]; fg1[2] = ag2[c1]; fg1[3] = ag3[c1];
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t* tile = tr_g + (static_cast<size_t>(k_tile) * cols + n_tile_base + n) * step_g;
                uint32_t b[4];
                exl3::fragment<RateG, BookG>(tile, lane, rate_g, book_g, b);
                mma_m16n8k16<fp16>(sum_g[0][n][0], fg0, b[0], b[1]);
                mma_m16n8k16<fp16>(sum_g[0][n][1], fg0, b[2], b[3]);
                if (has_m1) {
                    mma_m16n8k16<fp16>(sum_g[1][n][0], fg1, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum_g[1][n][1], fg1, b[2], b[3]);
                }
            }

            const uint32_t fu0[4] = {au0[c0], au1[c0], au0[c1], au1[c1]};
            uint32_t fu1[4];
            if (has_m1) {
                fu1[0] = au2[c0]; fu1[1] = au3[c0]; fu1[2] = au2[c1]; fu1[3] = au3[c1];
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t* tile = tr_u + (static_cast<size_t>(k_tile) * cols + n_tile_base + n) * step_u;
                uint32_t b[4];
                exl3::fragment<RateU, BookU>(tile, lane, rate_u, book_u, b);
                mma_m16n8k16<fp16>(sum_u[0][n][0], fu0, b[0], b[1]);
                mma_m16n8k16<fp16>(sum_u[0][n][1], fu0, b[2], b[3]);
                if (has_m1) {
                    mma_m16n8k16<fp16>(sum_u[1][n][0], fu1, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum_u[1][n][1], fu1, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const int out_col = n_block * 128 + lane * 4;
    const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_g[e] + out_col);
    const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_u[e] + out_col);
    const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(suhs_d[e] + out_col);

    auto flush_half = [&](int mh, float (&sg_m)[2][2][4], float (&su_m)[2][2][4]) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int cb = wid * 32 + n * 16 + tid * 2;
            *reinterpret_cast<float2*>(&smem.c.cg[group][cb]) =
                make_float2(sg_m[n][0][0], sg_m[n][0][1]);
            *reinterpret_cast<float2*>(&smem.c.cg[group + 8][cb]) =
                make_float2(sg_m[n][0][2], sg_m[n][0][3]);
            *reinterpret_cast<float2*>(&smem.c.cg[group][cb + 8]) =
                make_float2(sg_m[n][1][0], sg_m[n][1][1]);
            *reinterpret_cast<float2*>(&smem.c.cg[group + 8][cb + 8]) =
                make_float2(sg_m[n][1][2], sg_m[n][1][3]);

            *reinterpret_cast<float2*>(&smem.c.cu[group][cb]) =
                make_float2(su_m[n][0][0], su_m[n][0][1]);
            *reinterpret_cast<float2*>(&smem.c.cu[group + 8][cb]) =
                make_float2(su_m[n][0][2], su_m[n][0][3]);
            *reinterpret_cast<float2*>(&smem.c.cu[group][cb + 8]) =
                make_float2(su_m[n][1][0], su_m[n][1][1]);
            *reinterpret_cast<float2*>(&smem.c.cu[group + 8][cb + 8]) =
                make_float2(su_m[n][1][2], su_m[n][1][3]);
        }
        __syncthreads();

        const int valid = min(16, row_count - mh * 16);
        for (int r = wid; r < valid; r += 4) {
            float4 pg = *reinterpret_cast<const float4*>(&smem.c.cg[r][lane * 4]);
            float4 pu = *reinterpret_cast<const float4*>(&smem.c.cu[r][lane * 4]);
            float vg[4] = {pg.x, pg.y, pg.z, pg.w};
            float vu[4] = {pu.x, pu.y, pu.z, pu.w};
            exl3::had128(vg, lane);
            exl3::had128(vu, lane);

            float vd[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float g = vg[i] * __half2float(svg.v[i]);
                float u = vu[i] * __half2float(svu.v[i]);
                fp16 act_h = __float2half((g / (1.0f + expf(-g))) * u);
                vd[i] = __half2float(__hmul(act_h, sud.v[i]));
            }
            exl3::had128(vd, lane);

            exl3::Pack<fp16> out_p;
            #pragma unroll
            for (int i = 0; i < 4; ++i) out_p.v[i] = __float2half(vd[i]);
            const int pos = row_start + mh * 16 + r;
            *reinterpret_cast<exl3::Pack<fp16>*>(
                x_rot_down + static_cast<size_t>(pos) * I + out_col) = out_p;
        }
    };

    flush_half(0, sum_g[0], sum_u[0]);
    if (has_m1) {
        __syncthreads();
        flush_half(1, sum_g[1], sum_u[1]);
    }
}

// Grouped Down EXL3 projection + output Hadamard + scatter by original route for ordered reduction.
template<int Rate, int Book>
__global__ void moe_grouped_down_kernel(
    const fp16* __restrict__ x_rot_down,          // [cm, I]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [1]
    const uint32_t* const* __restrict__ trs_d,    // [E]
    const fp16* const* __restrict__ svhs_d,       // [E]
    const int32_t* __restrict__ rates_d,          // [E]
    const int32_t* __restrict__ books_d,          // [E]
    float* __restrict__ down_out,                  // [cm, H_slice]
    int I, int H, int n_block_offset, int H_slice
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles) return;

    const int n_block_local = blockIdx.x;
    const int n_block = n_block_offset + n_block_local;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    constexpr int A_STRIDE = 72;  // 64 + 8 fp16 (36 uint32, 36 % 32 == 4 -> conflict-free, 16B aligned)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)

    __shared__ alignas(16) union {
        fp16 a[32][A_STRIDE];
        float c[16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    const int rate_d = Rate > 0 ? Rate : rates_d[e];
    const int book_d = Book >= 0 ? Book : books_d[e];
    const int step_d = 4 * rate_d;
    const int cols = H / 16;
    const int n_tile_base = n_block * 8 + wid * 2;

    float sum[2][2][2][4] = {};

    const int lr = threadIdx.x >> 3;       // 0..15
    const int lc = (threadIdx.x & 7) * 8;  // 0, 8, ..., 56 (8 fp16 = 16B)

    const int k_blocks = I / 64;
    for (int kb = 0; kb < k_blocks; ++kb) {
        const int k_base = kb * 64;
        if (lr < row_count) {
            *reinterpret_cast<uint4*>(&smem.a[lr][lc]) = *reinterpret_cast<const uint4*>(
                x_rot_down + static_cast<size_t>(row_start + lr) * I + k_base + lc);
        } else {
            *reinterpret_cast<uint4*>(&smem.a[lr][lc]) = make_uint4(0, 0, 0, 0);
        }
        if (has_m1) {
            if (lr + 16 < row_count) {
                *reinterpret_cast<uint4*>(&smem.a[lr + 16][lc]) = *reinterpret_cast<const uint4*>(
                    x_rot_down + static_cast<size_t>(row_start + lr + 16) * I + k_base + lc);
            } else {
                *reinterpret_cast<uint4*>(&smem.a[lr + 16][lc]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&smem.a[group][0]);
        const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&smem.a[group + 8][0]);
        const uint32_t* a2 = reinterpret_cast<const uint32_t*>(&smem.a[16 + group][0]);
        const uint32_t* a3 = reinterpret_cast<const uint32_t*>(&smem.a[24 + group][0]);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_tile = kb * 4 + ks;
            const int c0 = ks * 8 + tid;
            const int c1 = c0 + 4;

            const uint32_t f0[4] = {a0[c0], a1[c0], a0[c1], a1[c1]};
            uint32_t f1[4];
            if (has_m1) {
                f1[0] = a2[c0]; f1[1] = a3[c0]; f1[2] = a2[c1]; f1[3] = a3[c1];
            }
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const uint32_t* tile = tr_d + (static_cast<size_t>(k_tile) * cols + n_tile_base + n) * step_d;
                uint32_t b[4];
                exl3::fragment<Rate, Book>(tile, lane, rate_d, book_d, b);
                mma_m16n8k16<fp16>(sum[0][n][0], f0, b[0], b[1]);
                mma_m16n8k16<fp16>(sum[0][n][1], f0, b[2], b[3]);
                if (has_m1) {
                    mma_m16n8k16<fp16>(sum[1][n][0], f1, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[1][n][1], f1, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    const int out_col = n_block * 128 + lane * 4;
    const int local_out_col = n_block_local * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);

    auto flush_half = [&](int mh, float (&sm)[2][2][4]) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int cb = wid * 32 + n * 16 + tid * 2;
            *reinterpret_cast<float2*>(&smem.c[group][cb]) =
                make_float2(sm[n][0][0], sm[n][0][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
                make_float2(sm[n][0][2], sm[n][0][3]);
            *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
                make_float2(sm[n][1][0], sm[n][1][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
                make_float2(sm[n][1][2], sm[n][1][3]);
        }
        __syncthreads();

        const int valid = min(16, row_count - mh * 16);
        for (int r = wid; r < valid; r += 4) {
            float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            exl3::had128(v, lane);

            const int local_row = mh * 16 + r;
            const int route = sorted_m[row_start + local_row];
            float* dst = down_out + static_cast<size_t>(route) * H_slice + local_out_col;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= __half2float(svd.v[i]);
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    };

    flush_half(0, sum[0]);
    if (has_m1) {
        __syncthreads();
        flush_half(1, sum[1]);
    }
}

__device__ __forceinline__ uint32_t moe_grouped_ld_cs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float4 moe_grouped_ld_cs_f4(const float4* p) {
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void moe_grouped_ldmatrix_x4(uint32_t (&a)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
        : "r"(addr));
}

// Bit-identical packed HFMA2 decode for EXL3 mul1 codebook (codebook == 2).
__device__ __forceinline__ uint32_t moe_grouped_decode_mul1_pair(uint32_t idx0, uint32_t idx1) {
    uint32_t p0 = idx0 * 0x83dcd12du;
    uint32_t p1 = idx1 * 0x83dcd12du;
    uint32_t b0 = __dp4a(p0, 0x01010101u, 0x6400u);
    uint32_t b1 = __dp4a(p1, 0x01010101u, 0x6400u);
    uint32_t packed = __byte_perm(b0, b1, 0x5410u);
    __half2 h_in;
    memcpy(&h_in, &packed, sizeof(uint32_t));
    const __half2 mul_c = __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee));
    const __half2 add_c = __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931));
    __half2 h_out = __hfma2(h_in, mul_c, add_c);
    uint32_t out;
    memcpy(&out, &h_out, sizeof(uint32_t));
    return out;
}

// Bit-identical 4-bit mul1 (rate2 == 8, codebook == 2) fragment decode.
// Decodes the prev-independent lower half while __shfl_sync is in flight.
__device__ __forceinline__ void moe_grouped_decode_r8_mul1(uint32_t word, int lane, uint32_t (&b)[4]) {
    uint32_t prev = __shfl_sync(0xffffffffu, word, (lane + 31) & 31);
    b[2] = moe_grouped_decode_mul1_pair((word >> 12) & 0xFFFFu, (word >> 8) & 0xFFFFu);
    b[3] = moe_grouped_decode_mul1_pair((word >> 4) & 0xFFFFu, word & 0xFFFFu);
    b[0] = moe_grouped_decode_mul1_pair(__funnelshift_r(word, prev, 28) & 0xFFFFu,
                                        __funnelshift_r(word, prev, 24) & 0xFFFFu);
    b[1] = moe_grouped_decode_mul1_pair(__funnelshift_r(word, prev, 20) & 0xFFFFu,
                                        word >> 16);
}

// Bit-identical 3-bit mul1 (rate2 == 6, codebook == 2) fragment decode.
// Each 16x16 tile is 24 uint32 words; every lane holds its own w_hi = tile[hi_idx]
// (hardware coalesces the 8 duplicate lane addresses within the same 96B tile)
// and needs only one warp shuffle to fetch w_lo = tile[(hi_idx + 23) % 24].
__device__ __forceinline__ int moe_grouped_tr_lane_r6(int lane) {
    const int r = lane & 3;
    return 3 * (lane >> 2) + (r < 2 ? r : 2);
}

__device__ __forceinline__ void moe_grouped_decode_r6_mul1(uint32_t w_hi, int lane, uint32_t (&b)[4]) {
    const int src_lo = (lane - 1 - ((lane & 3) == 3)) & 31;
    const uint32_t w_lo = __shfl_sync(0xffffffffu, w_hi, src_lo);
    const int s3 = ((lane + 1) & 3) * 8;
    const uint32_t lo32 = __funnelshift_r(w_hi, w_lo, s3);
    const uint32_t hi32 = w_lo >> s3;
    const uint32_t p0 = __funnelshift_r(lo32, hi32, 18);
    b[0] = moe_grouped_decode_mul1_pair((p0 >> 3) & 0xFFFFu, p0 & 0xFFFFu);
    b[1] = moe_grouped_decode_mul1_pair((lo32 >> 15) & 0xFFFFu, (lo32 >> 12) & 0xFFFFu);
    b[2] = moe_grouped_decode_mul1_pair((lo32 >> 9) & 0xFFFFu, (lo32 >> 6) & 0xFFFFu);
    b[3] = moe_grouped_decode_mul1_pair((lo32 >> 3) & 0xFFFFu, lo32 & 0xFFFFu);
}

template<int Rate>
__device__ __forceinline__ int moe_grouped_tr_lane(int lane) {
    if constexpr (Rate == 8) {
        return lane;
    } else {
        static_assert(Rate == 6, "moe_grouped_tr_lane supports Rate 8 or 6");
        return moe_grouped_tr_lane_r6(lane);
    }
}

template<int Rate>
__device__ __forceinline__ void moe_grouped_decode_mul1(uint32_t word, int lane, uint32_t (&b)[4]) {
    if constexpr (Rate == 8) {
        moe_grouped_decode_r8_mul1(word, lane, b);
    } else {
        static_assert(Rate == 6, "moe_grouped_decode_mul1 supports Rate 8 or 6");
        moe_grouped_decode_r6_mul1(word, lane, b);
    }
}

// Bit-identical interleaved pair had128 hiding warp-shuffle latency across gate and up.
__device__ __forceinline__ void moe_grouped_had128_pair(float (&vg)[4], float (&vu)[4], int lane) {
    {
        float a = vg[0] + vg[1], b = vg[0] - vg[1], c = vg[2] + vg[3], d = vg[2] - vg[3];
        vg[0] = a + c; vg[1] = b + d; vg[2] = a - c; vg[3] = b - d;
    }
    {
        float a = vu[0] + vu[1], b = vu[0] - vu[1], c = vu[2] + vu[3], d = vu[2] - vu[3];
        vu[0] = a + c; vu[1] = b + d; vu[2] = a - c; vu[3] = b - d;
    }
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        const bool hi = (lane & bit) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float og = __shfl_xor_sync(0xffffffffu, vg[i], bit);
            float ou = __shfl_xor_sync(0xffffffffu, vu[i], bit);
            vg[i] = hi ? og - vg[i] : vg[i] + og;
            vu[i] = hi ? ou - vu[i] : vu[i] + ou;
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vg[i] *= 0.08838834764831845f;
        vu[i] *= 0.08838834764831845f;
    }
}

// Specialized 8-warp (4 Gate + 4 Up) fused Gate+Up EXL3 mul1 kernel (Rate 8 or 6).
// NB_CTA=2 computes 256 output columns per CTA (halving redundant x loads and input Hadamards),
// uses in-place ring-buffer trellis prefetching, ldmatrix.x4, and hoisted m1 specialization.
template<int NB_CTA, bool UseCS, bool DblBuf, int MinBlocks, int Rate = 8>
__launch_bounds__(256, MinBlocks)
__global__ void moe_grouped_gate_up_r8_mul1_kernel(
    const fp16* __restrict__ x,                   // [T, H]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [1]
    const uint32_t* const* __restrict__ trs_g,    // [E]
    const fp16* const* __restrict__ suhs_g,       // [E]
    const fp16* const* __restrict__ svhs_g,       // [E]
    const uint32_t* const* __restrict__ trs_u,    // [E]
    const fp16* const* __restrict__ suhs_u,       // [E]
    const fp16* const* __restrict__ svhs_u,       // [E]
    const fp16* const* __restrict__ suhs_d,       // [E]
    fp16* __restrict__ x_rot_down,                // [cm, I]
    int H, int I, int K, int t_offset
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles) return;

    constexpr int TOTAL_WARPS = 8;
    constexpr int NT = NB_CTA * 2;
    constexpr int STAGES = DblBuf ? 2 : 1;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = wid >> 2;
    const int w_local = wid & 3;

    constexpr int A_STRIDE = 136; // 128 + 8 fp16 (68 banks -> conflict-free for ldmatrix.x4)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)

    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_meta[3]; // [0]=expert, [1]=row_start, [2]=row_count
    __shared__ alignas(16) union {
        fp16 a[STAGES][2][32][A_STRIDE];
        float c[2][16][C_STRIDE];
    } smem;

    if (threadIdx.x == 0) {
        s_meta[0] = tile_expert[tile_id];
        s_meta[1] = tile_start[tile_id];
        s_meta[2] = tile_count[tile_id];
    }
    __syncthreads();

    const int e = s_meta[0];
    const int row_start = s_meta[1];
    const int row_count = s_meta[2];
    const bool has_m1 = (row_count > 16);

    if (threadIdx.x < 32) {
        if (static_cast<int>(threadIdx.x) < row_count) {
            int local_m = sorted_m[row_start + threadIdx.x];
            s_tok[threadIdx.x] = t_offset + local_m / K;
        } else {
            s_tok[threadIdx.x] = -1;
        }
    }
    __syncthreads();

    const fp16* suh_g = suhs_g[e];
    const fp16* suh_u = suhs_u[e];
    const uint32_t* tr = is_up ? trs_u[e] : trs_g[e];
    constexpr int step = 4 * Rate;
    const int cols = I >> 4;
    const int n_block_base = blockIdx.x * NB_CTA;
    const int n_tile_base = n_block_base * 8 + w_local * NT;
    const size_t k_stride = static_cast<size_t>(cols) * step;

    float sum[2][NT][2][4] = {};

    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 8;

    auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
        return UseCS ? moe_grouped_ld_cs_u32(p) : *p;
    };

    auto run_k_loop = [&] __attribute__((always_inline)) (auto has_m1_tag) {
        constexpr bool HAS_M1 = decltype(has_m1_tag)::value;
        constexpr int ACTIVE_ROWS = HAS_M1 ? 32 : 16;
        const int k_blocks = H >> 7;
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * step + moe_grouped_tr_lane<Rate>(lane);

        auto xform_stage = [&] __attribute__((always_inline)) (int stage, int kb) {
            const int k_base = kb * 128;
            const auto sg = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_g + k_base + lane * 4);
            const auto su = *reinterpret_cast<const exl3::Pack<fp16>*>(suh_u + k_base + lane * 4);
            #pragma unroll
            for (int r = wid; r < ACTIVE_ROWS; r += TOTAL_WARPS) {
                if (r < row_count) {
                    const int tok = s_tok[r];
                    const auto xp = *reinterpret_cast<const exl3::Pack<fp16>*>(
                        x + static_cast<size_t>(tok) * H + k_base + lane * 4);
                    float vg[4], vu[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        vg[j] = __half2float(__hmul(xp.v[j], sg.v[j]));
                        vu[j] = __half2float(__hmul(xp.v[j], su.v[j]));
                    }
                    moe_grouped_had128_pair(vg, vu, lane);
                    exl3::Pack<fp16> og, ou;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        og.v[j] = __float2half(vg[j]);
                        ou.v[j] = __float2half(vu[j]);
                    }
                    *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a[stage][0][r][lane * 4]) = og;
                    *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a[stage][1][r][lane * 4]) = ou;
                } else {
                    exl3::Pack<fp16> zp = {};
                    *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a[stage][0][r][lane * 4]) = zp;
                    *reinterpret_cast<exl3::Pack<fp16>*>(&smem.a[stage][1][r][lane * 4]) = zp;
                }
            }
        };

        uint32_t w[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) w[n] = load_w(tile_ptr + n * step);

        if constexpr (DblBuf) {
            xform_stage(0, 0);
            __syncthreads();
        }

        #pragma unroll 1
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = DblBuf ? (kb & 1) : 0;
            if constexpr (!DblBuf) {
                xform_stage(0, kb);
                __syncthreads();
            }

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t f0[4], f1[4];
                moe_grouped_ldmatrix_x4(f0, &smem.a[cur][is_up][ldm_row0][ks * 16 + ldm_col0]);
                if constexpr (HAS_M1) {
                    moe_grouped_ldmatrix_x4(f1, &smem.a[cur][is_up][16 + ldm_row0][ks * 16 + ldm_col0]);
                }

                const bool has_next = (ks < 7) || (kb + 1 < k_blocks);
                if (has_next) tile_ptr += k_stride;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_grouped_decode_mul1<Rate>(w[n], lane, b);
                    if (has_next) w[n] = load_w(tile_ptr + n * step);
                    mma_m16n8k16<fp16>(sum[0][n][0], f0, b[0], b[1]);
                    mma_m16n8k16<fp16>(sum[0][n][1], f0, b[2], b[3]);
                    if constexpr (HAS_M1) {
                        mma_m16n8k16<fp16>(sum[1][n][0], f1, b[0], b[1]);
                        mma_m16n8k16<fp16>(sum[1][n][1], f1, b[2], b[3]);
                    }
                }
            }

            if constexpr (DblBuf) {
                if (kb + 1 < k_blocks) xform_stage(cur ^ 1, kb + 1);
                __syncthreads();
            } else {
                __syncthreads();
            }
        }
    };

    if (has_m1) {
        run_k_loop(std::true_type{});
    } else {
        run_k_loop(std::false_type{});
    }

    const int group = lane >> 2;
    const int tid = lane & 3;
    const int ee = s_meta[0];
    const int rs = s_meta[1];
    const int rc = s_meta[2];

    #pragma unroll
    for (int nb = 0; nb < NB_CTA; ++nb) {
        const int out_col = (n_block_base + nb) * 128 + lane * 4;
        const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_g[ee] + out_col);
        const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_u[ee] + out_col);
        const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(suhs_d[ee] + out_col);

        const int nb_tile_lo = nb * 8;
        const int nb_tile_hi = nb_tile_lo + 8;

        #pragma unroll
        for (int mh = 0; mh < 2; ++mh) {
            if (mh == 1 && !has_m1) break;
            if (nb > 0 || mh > 0) __syncthreads();

            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int local_n_tile = w_local * NT + n;
                if (local_n_tile >= nb_tile_lo && local_n_tile < nb_tile_hi) {
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb]) =
                        make_float2(sum[mh][n][0][0], sum[mh][n][0][1]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb]) =
                        make_float2(sum[mh][n][0][2], sum[mh][n][0][3]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb + 8]) =
                        make_float2(sum[mh][n][1][0], sum[mh][n][1][1]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb + 8]) =
                        make_float2(sum[mh][n][1][2], sum[mh][n][1][3]);
                }
            }
            __syncthreads();

            const int valid = min(16, rc - mh * 16);
            for (int r = wid; r < valid; r += TOTAL_WARPS) {
                float4 pg = *reinterpret_cast<const float4*>(&smem.c[0][r][lane * 4]);
                float4 pu = *reinterpret_cast<const float4*>(&smem.c[1][r][lane * 4]);
                float vg[4] = {pg.x, pg.y, pg.z, pg.w};
                float vu[4] = {pu.x, pu.y, pu.z, pu.w};
                moe_grouped_had128_pair(vg, vu, lane);

                float vd[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float g = vg[i] * __half2float(svg.v[i]);
                    float u = vu[i] * __half2float(svu.v[i]);
                    fp16 act_h = __float2half((g / (1.0f + expf(-g))) * u);
                    vd[i] = __half2float(__hmul(act_h, sud.v[i]));
                }
                exl3::had128(vd, lane);

                exl3::Pack<fp16> out_p;
                #pragma unroll
                for (int i = 0; i < 4; ++i) out_p.v[i] = __float2half(vd[i]);
                const int pos = rs + mh * 16 + r;
                *reinterpret_cast<exl3::Pack<fp16>*>(
                    x_rot_down + static_cast<size_t>(pos) * I + out_col) = out_p;
            }
        }
    }
}

// Specialized grouped Down EXL3 mul1 kernel (Rate 8 or 6) with double-buffered smem, ldmatrix.x4,
// streaming trellis loads (keeping down_out resident in L2), ring-buffer prefetch, and H-slicing.
template<int Rate = 8>
__launch_bounds__(128, 6)
__global__ void moe_grouped_down_r8_mul1_kernel(
    const fp16* __restrict__ x_rot_down,          // [cm, I]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [1]
    const uint32_t* const* __restrict__ trs_d,    // [E]
    const fp16* const* __restrict__ svhs_d,       // [E]
    float* __restrict__ down_out,                 // [cm, H_slice]
    int I, int H, int n_block_offset, int H_slice
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= *num_tiles) return;

    const int n_block_local = blockIdx.x;
    const int n_block = n_block_offset + n_block_local;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    constexpr int A_STRIDE = 72;  // 64 + 8 fp16 (36 banks -> conflict-free for ldmatrix.x4)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)

    __shared__ alignas(16) union {
        fp16 a[2][32][A_STRIDE];
        float c[16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    constexpr int step = 4 * Rate;
    const int cols = H >> 4;
    const int n_tile_base = n_block * 8 + wid * 2;
    const size_t k_stride = static_cast<size_t>(cols) * step;

    float sum[2][2][2][4] = {};

    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 8;
    const int lr = threadIdx.x >> 3;
    const int lc = (threadIdx.x & 7) * 8;

    auto run_k_loop = [&] __attribute__((always_inline)) (auto has_m1_tag) {
        constexpr bool HAS_M1 = decltype(has_m1_tag)::value;

        auto load_a_stage = [&] __attribute__((always_inline)) (int stage, int kb) {
            const int k_base = kb * 64;
            if (lr < row_count) {
                *reinterpret_cast<uint4*>(&smem.a[stage][lr][lc]) = *reinterpret_cast<const uint4*>(
                    x_rot_down + static_cast<size_t>(row_start + lr) * I + k_base + lc);
            } else {
                *reinterpret_cast<uint4*>(&smem.a[stage][lr][lc]) = make_uint4(0, 0, 0, 0);
            }
            if constexpr (HAS_M1) {
                if (lr + 16 < row_count) {
                    *reinterpret_cast<uint4*>(&smem.a[stage][lr + 16][lc]) = *reinterpret_cast<const uint4*>(
                        x_rot_down + static_cast<size_t>(row_start + lr + 16) * I + k_base + lc);
                } else {
                    *reinterpret_cast<uint4*>(&smem.a[stage][lr + 16][lc]) = make_uint4(0, 0, 0, 0);
                }
            }
        };

        const int k_blocks = I >> 6;
        load_a_stage(0, 0);
        __syncthreads();

        const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * step + moe_grouped_tr_lane<Rate>(lane);
        uint32_t w0 = moe_grouped_ld_cs_u32(tile_ptr);
        uint32_t w1 = moe_grouped_ld_cs_u32(tile_ptr + step);

        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blocks) load_a_stage(nxt, kb + 1);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || (kb + 1 < k_blocks);
                if (has_next) tile_ptr += k_stride;
                uint32_t f0[4], f1[4];
                moe_grouped_ldmatrix_x4(f0, &smem.a[cur][ldm_row0][ks * 16 + ldm_col0]);
                if constexpr (HAS_M1) {
                    moe_grouped_ldmatrix_x4(f1, &smem.a[cur][16 + ldm_row0][ks * 16 + ldm_col0]);
                }

                uint32_t b0[4], b1[4];
                moe_grouped_decode_mul1<Rate>(w0, lane, b0);
                if (has_next) w0 = moe_grouped_ld_cs_u32(tile_ptr);
                mma_m16n8k16<fp16>(sum[0][0][0], f0, b0[0], b0[1]);
                mma_m16n8k16<fp16>(sum[0][0][1], f0, b0[2], b0[3]);
                if constexpr (HAS_M1) {
                    mma_m16n8k16<fp16>(sum[1][0][0], f1, b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[1][0][1], f1, b0[2], b0[3]);
                }

                moe_grouped_decode_mul1<Rate>(w1, lane, b1);
                if (has_next) w1 = moe_grouped_ld_cs_u32(tile_ptr + step);
                mma_m16n8k16<fp16>(sum[0][1][0], f0, b1[0], b1[1]);
                mma_m16n8k16<fp16>(sum[0][1][1], f0, b1[2], b1[3]);
                if constexpr (HAS_M1) {
                    mma_m16n8k16<fp16>(sum[1][1][0], f1, b1[0], b1[1]);
                    mma_m16n8k16<fp16>(sum[1][1][1], f1, b1[2], b1[3]);
                }
            }
            __syncthreads();
        }
    };

    if (has_m1) {
        run_k_loop(std::true_type{});
    } else {
        run_k_loop(std::false_type{});
    }

    const int out_col = n_block * 128 + lane * 4;
    const int local_out_col = n_block_local * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);

    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1 && !has_m1) break;
        if (mh > 0) __syncthreads();

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int cb = (wid * 2 + n) * 16 + tid * 2;
            *reinterpret_cast<float2*>(&smem.c[group][cb]) =
                make_float2(sum[mh][n][0][0], sum[mh][n][0][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
                make_float2(sum[mh][n][0][2], sum[mh][n][0][3]);
            *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
                make_float2(sum[mh][n][1][0], sum[mh][n][1][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
                make_float2(sum[mh][n][1][2], sum[mh][n][1][3]);
        }
        __syncthreads();

        const int valid = min(16, row_count - mh * 16);
        for (int r = wid; r < valid; r += 4) {
            float4 p = *reinterpret_cast<const float4*>(&smem.c[r][lane * 4]);
            float v[4] = {p.x, p.y, p.z, p.w};
            exl3::had128(v, lane);

            const int local_row = mh * 16 + r;
            const int route = sorted_m[row_start + local_row];
            float* dst = down_out + static_cast<size_t>(route) * H_slice + local_out_col;
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] *= __half2float(svd.v[i]);
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

// Vectorized router-order weighted reduction over an H-slice (bit-identical to scalar reduce).
__global__ void moe_grouped_weighted_reduce_kernel(
    const float* __restrict__ down_out, // [chunk_T * K, H_slice]
    const float* __restrict__ topk_w,   // [T, K]
    float* __restrict__ out,            // [T, H]
    int chunk_T, int t_offset, int K, int H, int h_offset, int H_slice
) {
    const int d4 = H_slice >> 2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(chunk_T) * d4;
    if (idx >= total) return;
    int lt = static_cast<int>(idx / d4);
    int c4 = static_cast<int>(idx % d4);
    int gt = t_offset + lt;

    const float* wt = topk_w + static_cast<size_t>(gt) * K;
    const float4* base = reinterpret_cast<const float4*>(down_out) + static_cast<size_t>(lt) * K * d4 + c4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (K == 8) {
        float w[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = wt[k];
        float4 v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = moe_grouped_ld_cs_f4(base + static_cast<size_t>(k) * d4);
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc.x += w[k] * v[k].x;
            acc.y += w[k] * v[k].y;
            acc.z += w[k] * v[k].z;
            acc.w += w[k] * v[k].w;
        }
    } else {
        for (int k = 0; k < K; ++k) {
            float w = wt[k];
            float4 v = moe_grouped_ld_cs_f4(base + static_cast<size_t>(k) * d4);
            acc.x += w * v.x;
            acc.y += w * v.y;
            acc.z += w * v.z;
            acc.w += w * v.w;
        }
    }
    *reinterpret_cast<float4*>(out + static_cast<size_t>(gt) * H + h_offset + c4 * 4) = acc;
}

inline void launch_moe_grouped_gate_up(
    cudaStream_t stream,
    const fp16* x,
    const MoeGroupedScratch& sc,
    const ExpertPtrTable& gate_tab,
    const ExpertPtrTable& up_tab,
    const ExpertPtrTable& down_tab,
    fp16* x_rot_down,
    int max_tiles, int H, int I, int K, int t_offset, int cm, int E
) {
    if (gate_tab.uniform && up_tab.uniform &&
        gate_tab.uniform_rate2 == 8 && gate_tab.uniform_book == 2 &&
        up_tab.uniform_rate2 == 8 && up_tab.uniform_book == 2) {
        auto call_r8 = [&](auto kernel, int nb_cta) {
            dim3 grid(I / (128 * nb_cta), max_tiles);
            kernel<<<grid, 256, 0, stream>>>(
                x, sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
                sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(),
                gate_tab.svh.as<const fp16*>(),
                up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(),
                up_tab.svh.as<const fp16*>(),
                down_tab.suh.as<const fp16*>(), x_rot_down, H, I, K, t_offset);
        };
        const bool can_bn256 = (I % 256 == 0);
        if (can_bn256 && cm > E * 16) {
            static const bool carveout_set = []() {
                check_cuda(
                    cudaFuncSetAttribute(
                        moe_grouped_gate_up_r8_mul1_kernel<2, false, true, 2>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared),
                    "set moe_grouped_gate_up_r8_mul1 smem carveout");
                return true;
            }();
            (void)carveout_set;
            call_r8(moe_grouped_gate_up_r8_mul1_kernel<2, false, true, 2>, 2);
        } else if (can_bn256 && cm > E * 8) {
            call_r8(moe_grouped_gate_up_r8_mul1_kernel<2, true, false, 2>, 2);
        } else {
            call_r8(moe_grouped_gate_up_r8_mul1_kernel<1, true, false, 3>, 1);
        }
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_r8_mul1_kernel");
        return;
    }

    if (gate_tab.uniform && up_tab.uniform &&
        gate_tab.uniform_rate2 == 6 && gate_tab.uniform_book == 2 &&
        up_tab.uniform_rate2 == 6 && up_tab.uniform_book == 2) {
        auto call_r6 = [&](auto kernel, int nb_cta) {
            dim3 grid(I / (128 * nb_cta), max_tiles);
            kernel<<<grid, 256, 0, stream>>>(
                x, sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
                sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(),
                gate_tab.svh.as<const fp16*>(),
                up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(),
                up_tab.svh.as<const fp16*>(),
                down_tab.suh.as<const fp16*>(), x_rot_down, H, I, K, t_offset);
        };
        const bool can_bn256 = (I % 256 == 0);
        if (can_bn256 && cm > E * 16) {
            static const bool carveout_set = []() {
                check_cuda(
                    cudaFuncSetAttribute(
                        moe_grouped_gate_up_r8_mul1_kernel<2, false, true, 2, 6>,
                        cudaFuncAttributePreferredSharedMemoryCarveout,
                        cudaSharedmemCarveoutMaxShared),
                    "set moe_grouped_gate_up_r6_mul1 smem carveout");
                return true;
            }();
            (void)carveout_set;
            call_r6(moe_grouped_gate_up_r8_mul1_kernel<2, false, true, 2, 6>, 2);
        } else {
            call_r6(moe_grouped_gate_up_r8_mul1_kernel<1, true, false, 3, 6>, 1);
        }
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_r6_mul1_kernel");
        return;
    }

    dim3 grid(I / 128, max_tiles);
    auto call = [&](auto kernel) {
        kernel<<<grid, 128, 0, stream>>>(
            x, sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
            sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
            gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(),
            gate_tab.svh.as<const fp16*>(), gate_tab.rate2.as<int32_t>(), gate_tab.book.as<int32_t>(),
            up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(),
            up_tab.svh.as<const fp16*>(), up_tab.rate2.as<int32_t>(), up_tab.book.as<int32_t>(),
            down_tab.suh.as<const fp16*>(), x_rot_down, H, I, K, t_offset);
    };
    if (gate_tab.uniform && up_tab.uniform &&
        gate_tab.uniform_rate2 == up_tab.uniform_rate2 &&
        gate_tab.uniform_book == up_tab.uniform_book) {
        if (gate_tab.uniform_rate2 == 8 && gate_tab.uniform_book == 1) {
            call(moe_grouped_gate_up_kernel<8, 1, 8, 1>);
        } else if (gate_tab.uniform_rate2 == 6 && gate_tab.uniform_book == 1) {
            call(moe_grouped_gate_up_kernel<6, 1, 6, 1>);
        } else {
            call(moe_grouped_gate_up_kernel<0, -1, 0, -1>);
        }
    } else {
        call(moe_grouped_gate_up_kernel<0, -1, 0, -1>);
    }
    check_cuda(cudaGetLastError(), "moe_grouped_gate_up_kernel");
}

inline void launch_moe_grouped_down_slice(
    cudaStream_t stream,
    const fp16* x_rot_down,
    const MoeGroupedScratch& sc,
    const ExpertPtrTable& down_tab,
    float* down_out,
    int max_tiles, int I, int H, int n_block_offset, int H_slice
) {
    dim3 grid(H_slice / 128, max_tiles);
    if (down_tab.uniform && down_tab.uniform_rate2 == 8 && down_tab.uniform_book == 2) {
        moe_grouped_down_r8_mul1_kernel<8><<<grid, 128, 0, stream>>>(
            x_rot_down, sc.sorted_m.as<int32_t>(),
            sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
            sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
            down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
            down_out, I, H, n_block_offset, H_slice);
        check_cuda(cudaGetLastError(), "moe_grouped_down_r8_mul1_kernel");
        return;
    }
    if (down_tab.uniform && down_tab.uniform_rate2 == 6 && down_tab.uniform_book == 2) {
        moe_grouped_down_r8_mul1_kernel<6><<<grid, 128, 0, stream>>>(
            x_rot_down, sc.sorted_m.as<int32_t>(),
            sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
            sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
            down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
            down_out, I, H, n_block_offset, H_slice);
        check_cuda(cudaGetLastError(), "moe_grouped_down_r6_mul1_kernel");
        return;
    }
    auto call = [&](auto kernel) {
        kernel<<<grid, 128, 0, stream>>>(
            x_rot_down, sc.sorted_m.as<int32_t>(),
            sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
            sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
            down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
            down_tab.rate2.as<int32_t>(), down_tab.book.as<int32_t>(),
            down_out, I, H, n_block_offset, H_slice);
    };
    if (down_tab.uniform && down_tab.uniform_rate2 == 8 && down_tab.uniform_book == 1) {
        call(moe_grouped_down_kernel<8, 1>);
    } else if (down_tab.uniform && down_tab.uniform_rate2 == 6 && down_tab.uniform_book == 1) {
        call(moe_grouped_down_kernel<6, 1>);
    } else {
        call(moe_grouped_down_kernel<0, -1>);
    }
    check_cuda(cudaGetLastError(), "moe_grouped_down_kernel");
}

// Runs grouped Down projection + router-order weighted reduction, slicing H when
// down_out would exceed 32 MiB so the intermediate buffer stays L2-resident.
inline void launch_moe_grouped_down_reduce(
    cudaStream_t stream,
    const fp16* x_rot_down,
    const MoeGroupedScratch& sc,
    const ExpertPtrTable& down_tab,
    float* down_out,
    const float* topk_w,
    float* sublayer_out,
    int max_tiles, int ct, int t_offset, int K, int I, int H
) {
    const size_t full_bytes = static_cast<size_t>(ct) * K * H * sizeof(float);
    const int step_h = full_bytes > MOE_GROUPED_DOWN_LIMIT ? MOE_GROUPED_DOWN_SLICE : H;
    for (int h0 = 0; h0 < H; h0 += step_h) {
        const int hs = std::min(step_h, H - h0);
        launch_moe_grouped_down_slice(
            stream, x_rot_down, sc, down_tab, down_out,
            max_tiles, I, H, h0 / 128, hs);
        const size_t red_n = static_cast<size_t>(ct) * (hs >> 2);
        moe_grouped_weighted_reduce_kernel<<<(red_n + 255) / 256, 256, 0, stream>>>(
            down_out, topk_w, sublayer_out, ct, t_offset, K, H, h0, hs);
        check_cuda(cudaGetLastError(), "moe_grouped_weighted_reduce_kernel");
    }
}

} // namespace qwen4
