#pragma once

#include "qwen4_mma.cuh"

// GPU-bucketed grouped EXL3 expert projections for Qwen4 MoE prefill / large batches.
// Groups routed (token, k) rows by expert on-device with zero host sync and fuses
// gate/up input Hadamard, SiLU*mul, and down input Hadamard to avoid large partial buffers.

namespace qwen4 {

constexpr int MOE_GROUPED_BM = 32;
constexpr int MOE_GROUPED_MIN_TOKENS = 6;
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
    DeviceBuf num_tiles;   // [2] int32: [0]=total_tiles, [1]=hot_tiles (cnt > BM)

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
        moved |= num_tiles.ensure(2 * sizeof(int32_t));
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

template<int Width>
__device__ __forceinline__ int moe_warp_prefix(int value, int lane) {
    #pragma unroll
    for (int off = 1; off < Width; off <<= 1) {
        int prev = __shfl_up_sync(0xffffffffu, value, off);
        if (lane >= off) value += prev;
    }
    return value;
}

// Keep rows in expert order. Schedule multi-tile experts first for L2 reuse,
// then single tiles with the shortest ones last to reduce tail latency.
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

    constexpr int WARPS = 16;
    const int tier = (cnt > MOE_GROUPED_BM) ? 1 : (cnt > MOE_GROUPED_BM / 2 ? 2 : 3);
    int sizes[4] = {cnt, tier == 1 ? nt : 0, tier == 2 ? nt : 0, tier == 3 ? nt : 0};
    int offsets[4];
    __shared__ int warp_end[4][WARPS];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int end = moe_warp_prefix<32>(sizes[i], lane);
        if (lane == 31) warp_end[i][wid] = end;
        offsets[i] = end - sizes[i];
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int sum = lane < WARPS ? warp_end[i][lane] : 0;
            sum = moe_warp_prefix<WARPS>(sum, lane);
            if (lane < WARPS) warp_end[i][lane] = sum;
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (wid > 0) offsets[i] += warp_end[i][wid - 1];
    }
    const int row_off = offsets[0];
    const int hot = warp_end[1][WARPS - 1];
    const int medium = warp_end[2][WARPS - 1];
    const int tile_off = tier == 1 ? offsets[1] :
                         tier == 2 ? hot + offsets[2] : hot + medium + offsets[3];

    if (tid < E) {
        exp_cursor[tid] = row_off;
        if (tid == 0) {
            num_tiles[0] = hot + medium + warp_end[3][WARPS - 1];
            num_tiles[1] = hot;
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
    const int32_t* __restrict__ num_tiles,        // [2]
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

#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll 1
#else
        #pragma unroll
#endif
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

template <int WarpStep, int CStride>
__device__ __forceinline__ void moe_down_epilogue_had128(
    const float (&smem_c)[16][CStride],
    const int32_t* __restrict__ sorted_m,
    float* __restrict__ down_out,
    const exl3::Pack<fp16>& svd,
    int row_base,
    int valid,
    int out_stride,
    int out_col,
    int wid,
    int lane
) {
    for (int r = wid; r < valid; r += WarpStep) {
        float4 p = *reinterpret_cast<const float4*>(&smem_c[r][lane * 4]);
        float v[4] = {p.x, p.y, p.z, p.w};
        exl3::had128(v, lane);
        const int route = sorted_m[row_base + r];
        float* dst = down_out + static_cast<size_t>(route) * out_stride + out_col;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= __half2float(svd.v[i]);
        *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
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
    const int32_t* __restrict__ num_tiles,        // [2]
    const uint32_t* const* __restrict__ trs_d,    // [E]
    const fp16* const* __restrict__ svhs_d,       // [E]
    const int32_t* __restrict__ rates_d,          // [E]
    const int32_t* __restrict__ books_d,          // [E]
    float* __restrict__ down_out,                  // [cm, H_slice]
    int I, int H, int n_block_offset, int H_slice
) {
    const int tile_id = blockIdx.y;
    if (tile_id >= num_tiles[0]) return;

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

#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll 1
#else
        #pragma unroll
#endif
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
        moe_down_epilogue_had128<4>(
            smem.c, sorted_m, down_out, svd, row_start + mh * 16, valid, H_slice, local_out_col, wid, lane);
    };

    flush_half(0, sum[0]);
    if (has_m1) {
        __syncthreads();
        flush_half(1, sum[1]);
    }
}

__device__ __forceinline__ uint32_t moe_grouped_ld_cs_u32(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ float4 moe_grouped_ld_cs_f4(const float4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    float4 r;
    asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ void moe_grouped_ldmatrix_x4(uint32_t (&a)[4], const void* smem_ptr) {
    ldmatrix_x4(a[0], a[1], a[2], a[3], smem_ptr);
}

template<int Rate>
__device__ __forceinline__ int moe_grouped_word(int lane) {
    return exl3::mul1_sub4_word<Rate>(lane);
}

template<int Rate>
__device__ __forceinline__ void moe_grouped_decode_mul1(uint32_t word, int lane, uint32_t (&b)[4]) {
    exl3::decode_mul1_sub4_warp<Rate>(word, lane, b);
}

#if defined(__HIP_PLATFORM_AMD__)
// Coalesced 25-lane word index for Rate2 == 6 LDS staging:
// lane 0 loads cyclic wrap word 23, lanes 1..24 load words 0..23; lanes 25..31 are masked off.
template<int Rate>
__device__ __forceinline__ int moe_grouped_word_amd(int lane) {
    if constexpr (Rate == 6) {
        return (lane == 0) ? 23 : (lane - 1);
    } else {
        return moe_grouped_word<Rate>(lane);
    }
}

__device__ __forceinline__ uint32_t moe_decode_pair_mul1_amd(uint32_t pair, int shift) {
    const uint32_t idx_a = (pair >> shift) & 0xffffu;
    const uint32_t idx_b = pair & 0xffffu;
    // udot4(product, 0x01010101, 0x6400) is always in [0x6400, 0x67fc] (upper 16 bits are 0).
    const uint32_t bits_a = exl3::mul1_byte_sum(idx_a * 0x83dcd12du);
    const uint32_t bits_b = exl3::mul1_byte_sum(idx_b * 0x83dcd12du);
    const uint32_t packed = bits_a | (bits_b << 16);
    const __half2 h = __hfma2(*reinterpret_cast<const __half2*>(&packed),
                              __halves2half2(__ushort_as_half(0x1eee), __ushort_as_half(0x1eee)),
                              __halves2half2(__ushort_as_half(0xc931), __ushort_as_half(0xc931)));
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Direct Wave32 WMMA B-fragment decoder for Rate2 == 6 (3-bit) mul1 tiles staged in
// per-warp LDS (s_tile[0] = tile[23], s_tile[1..24] = tile[0..23]). Zero ds_bpermute_b32:
// each lane reads its 3 consecutive words, decodes its 4 half2 pairs, and exchanges
// k-halves across half-waves with 4 v_permlanex16_b32 (bit-identical to decode + pack_mul1_b16).
__device__ __forceinline__ amd_wmma::F16x16 moe_decode_r6_from_lds_amd(
    const uint32_t* s_tile, int lane
) {
    const int c = lane & 7;
    const int hi_col = (lane >> 3) & 1;
    const int lane_hi = (lane >> 4) & 1;
    const int base = c * 3 + lane_hi;
    const uint32_t a = s_tile[base];
    const uint32_t b = s_tile[base + 1];
    const uint32_t d = s_tile[base + 2];
    const uint32_t rshift = (lane_hi ? 12u : 28u) - (hi_col ? 12u : 0u);

    const uint32_t lo32 = __builtin_amdgcn_alignbit(b, d, rshift);
    const uint32_t hi32 = __builtin_amdgcn_alignbit(a, b, rshift);

    const uint32_t win0 = __builtin_amdgcn_alignbit(hi32, lo32, 30);
    const uint32_t win2 = __builtin_amdgcn_alignbit(hi32, lo32, 24);
    const uint32_t win1 = lo32 >> 6;
    const uint32_t win3 = lo32;

    const uint32_t p0 = moe_decode_pair_mul1_amd(win0, 3);
    const uint32_t p1 = moe_decode_pair_mul1_amd(win1, 3);
    const uint32_t p2 = moe_decode_pair_mul1_amd(win2, 3);
    const uint32_t p3 = moe_decode_pair_mul1_amd(win3, 3);

    const uint32_t q0 = __builtin_amdgcn_permlanex16(p0, p0, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q1 = __builtin_amdgcn_permlanex16(p1, p1, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q2 = __builtin_amdgcn_permlanex16(p2, p2, 0x76543210u, 0xfedcba98u, false, false);
    const uint32_t q3 = __builtin_amdgcn_permlanex16(p3, p3, 0x76543210u, 0xfedcba98u, false, false);

    uint32_t w[8];
    w[0] = lane_hi ? q0 : p0;
    w[1] = lane_hi ? q1 : p1;
    w[2] = lane_hi ? p0 : q0;
    w[3] = lane_hi ? p1 : q1;
    w[4] = lane_hi ? q2 : p2;
    w[5] = lane_hi ? q3 : p3;
    w[6] = lane_hi ? p2 : q2;
    w[7] = lane_hi ? p3 : q3;

    amd_wmma::F16x16 frag;
    __builtin_memcpy(&frag, w, sizeof(frag));
    return frag;
}

__device__ __forceinline__ uint32_t moe_grouped_shfl_xor_u32_amd(uint32_t u, int bit) {
    if (bit == 1)      return __builtin_amdgcn_mov_dpp(u, 0xb1, 0xf, 0xf, true);
    else if (bit == 2) return __builtin_amdgcn_mov_dpp(u, 0x4e, 0xf, 0xf, true);
    else if (bit == 4) return __builtin_amdgcn_ds_swizzle(u, (0x04 << 10) | 0x1f);
    else if (bit == 8) return __builtin_amdgcn_ds_swizzle(u, (0x08 << 10) | 0x1f);
    else               return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
}
#endif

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
#if defined(__HIP_PLATFORM_AMD__)
            float og = __uint_as_float(moe_grouped_shfl_xor_u32_amd(__float_as_uint(vg[i]), bit));
            float ou = __uint_as_float(moe_grouped_shfl_xor_u32_amd(__float_as_uint(vu[i]), bit));
#else
            float og = __shfl_xor_sync(0xffffffffu, vg[i], bit);
            float ou = __shfl_xor_sync(0xffffffffu, vu[i], bit);
#endif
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

// Specialized 8-warp (4 Gate + 4 Up) fused Gate+Up EXL3 2.0..4.0-bit mul1 kernel.
// NB_CTA=2 computes 256 output columns per CTA (halving redundant x loads and input Hadamards),
// uses in-place ring-buffer trellis prefetching, ldmatrix.x4, and hoisted m1 specialization.
template<int Rate, int NB_CTA, bool UseCS, bool DblBuf, int MinBlocks>
__launch_bounds__(256, MinBlocks)
__global__ void moe_grouped_gate_up_mul1_kernel(
    const fp16* __restrict__ x,                   // [T, H]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [2]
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
    if (tile_id >= num_tiles[0]) return;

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
#if defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t s_tr[Rate == 6 ? TOTAL_WARPS : 1][Rate == 6 ? NT : 1][Rate == 6 ? 25 : 1];
#endif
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

#if defined(__HIP_PLATFORM_AMD__)
    amd_wmma::F32x8 sum_w[2][NT] = {};
    const int r16 = lane & 15;
#else
    float sum[2][NT][2][4] = {};

    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 8;
#endif

    struct alignas(8) Half4 { __half2 lo, hi; };
    auto pack = [](const float (&v)[4]) {
        return Half4{__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    };

    auto run_k_loop = [&] __attribute__((always_inline)) (auto has_m1_tag, auto cs_tag) {
        constexpr bool HAS_M1 = decltype(has_m1_tag)::value;
        constexpr bool DO_CS = decltype(cs_tag)::value;
        constexpr int ACTIVE_ROWS = HAS_M1 ? 32 : 16;
        constexpr int NROWS_W = ACTIVE_ROWS / TOTAL_WARPS;
        const int k_blocks = H >> 7;
#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * step + moe_grouped_word_amd<Rate>(lane);
#else
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * step + moe_grouped_word<Rate>(lane);
#endif

        auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
            if constexpr (DO_CS) return moe_grouped_ld_cs_u32(p);
            else return *p;
        };

        auto load_pack = [&](const fp16* src, int kb) {
            return *reinterpret_cast<const Half4*>(src + kb * 128 + lane * 4);
        };
        auto load_x = [&](int tok, int kb) {
            return tok >= 0 ? load_pack(x + static_cast<size_t>(tok) * H, kb) : Half4{};
        };
        auto xform_one = [&] __attribute__((always_inline)) (int stage, int i, int tok, Half4 xp, Half4 sg, Half4 su) {
            const int r = wid + i * TOTAL_WARPS;
            auto* gout = reinterpret_cast<Half4*>(&smem.a[stage][0][r][lane * 4]);
            auto* uout = reinterpret_cast<Half4*>(&smem.a[stage][1][r][lane * 4]);
            if (tok >= 0) {
                float2 g0 = __half22float2(__hmul2(xp.lo, sg.lo));
                float2 g1 = __half22float2(__hmul2(xp.hi, sg.hi));
                float2 u0 = __half22float2(__hmul2(xp.lo, su.lo));
                float2 u1 = __half22float2(__hmul2(xp.hi, su.hi));
                float vg[4] = {g0.x, g0.y, g1.x, g1.y};
                float vu[4] = {u0.x, u0.y, u1.x, u1.y};
                moe_grouped_had128_pair(vg, vu, lane);
                *gout = pack(vg);
                *uout = pack(vu);
            } else {
                *gout = {};
                *uout = {};
            }
        };
        auto xform_stage = [&] __attribute__((always_inline)) (int kb) {
            const auto sg = load_pack(suh_g, kb);
            const auto su = load_pack(suh_u, kb);
            #pragma unroll
            for (int i = 0; i < NROWS_W; ++i) {
                const int tok = s_tok[wid + i * TOTAL_WARPS];
                xform_one(0, i, tok, load_x(tok, kb), sg, su);
            }
        };

        uint32_t w[NT];
#if defined(__HIP_PLATFORM_AMD__)
        if constexpr (Rate == 6) {
            if (lane < 25) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) w[n] = load_w(tile_ptr + n * step);
            }
        } else {
            #pragma unroll
            for (int n = 0; n < NT; ++n) w[n] = load_w(tile_ptr + n * step);
        }
#else
        #pragma unroll
        for (int n = 0; n < NT; ++n) w[n] = load_w(tile_ptr + n * step);
#endif

        auto mma_ks = [&] __attribute__((always_inline)) (int stage, int ks, bool has_next) {
#if defined(__HIP_PLATFORM_AMD__)
            const amd_wmma::F16x16 f0 = amd_wmma::load_f16_32b(&smem.a[stage][is_up][r16][ks * 16]);
            amd_wmma::F16x16 f1;
            if constexpr (HAS_M1) {
                f1 = amd_wmma::load_f16_32b(&smem.a[stage][is_up][16 + r16][ks * 16]);
            }
            if (has_next) tile_ptr += k_stride;
            if constexpr (Rate == 6) {
                if (lane < 25) {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        s_tr[wid][n][lane] = w[n];
                        if (has_next) w[n] = load_w(tile_ptr + n * step);
                    }
                }
                __builtin_amdgcn_wave_barrier();
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const amd_wmma::F16x16 b_frag = moe_decode_r6_from_lds_amd(s_tr[wid][n], lane);
                    sum_w[0][n] = amd_wmma::mma_exact(f0, b_frag, sum_w[0][n]);
                    if constexpr (HAS_M1) {
                        sum_w[1][n] = amd_wmma::mma_exact(f1, b_frag, sum_w[1][n]);
                    }
                }
            } else {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint32_t b[4];
                    moe_grouped_decode_mul1<Rate>(w[n], lane, b);
                    if (has_next) w[n] = load_w(tile_ptr + n * step);
                    const amd_wmma::F16x16 b_frag = amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                    sum_w[0][n] = amd_wmma::mma_exact(f0, b_frag, sum_w[0][n]);
                    if constexpr (HAS_M1) {
                        sum_w[1][n] = amd_wmma::mma_exact(f1, b_frag, sum_w[1][n]);
                    }
                }
            }
#else
            uint32_t f0[4], f1[4];
            moe_grouped_ldmatrix_x4(f0, &smem.a[stage][is_up][ldm_row0][ks * 16 + ldm_col0]);
            if constexpr (HAS_M1) {
                moe_grouped_ldmatrix_x4(f1, &smem.a[stage][is_up][16 + ldm_row0][ks * 16 + ldm_col0]);
            }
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
#endif
        };

        if constexpr (DblBuf) {
            int my_tok[NROWS_W];
            #pragma unroll
            for (int i = 0; i < NROWS_W; ++i) my_tok[i] = s_tok[wid + i * TOTAL_WARPS];
            xform_stage(0);
            __syncthreads();
            #pragma unroll 1
            for (int kb = 0; kb < k_blocks; ++kb) {
                const int cur = kb & 1;
                const bool more = kb + 1 < k_blocks;
                Half4 sg = {}, su = {}, xp = {};
                if (more) {
                    sg = load_pack(suh_g, kb + 1);
                    su = load_pack(suh_u, kb + 1);
                    xp = load_x(my_tok[0], kb + 1);
                }

                // Spread the next block's row gathers and transforms across this block's MMA steps.
                constexpr int steps = 8 / NROWS_W;
                #pragma unroll
                for (int i = 0; i < NROWS_W; ++i) {
                    #pragma unroll
                    for (int j = 0; j < steps; ++j) {
                        const int ks = i * steps + j;
                        mma_ks(cur, ks, ks < 7 || more);
                    }
                    if (more) {
                        const auto row = xp;
                        if (i + 1 < NROWS_W) xp = load_x(my_tok[i + 1], kb + 1);
                        xform_one(cur ^ 1, i, my_tok[i], row, sg, su);
                    }
                }
                __syncthreads();
            }
        } else {
            #pragma unroll 1
            for (int kb = 0; kb < k_blocks; ++kb) {
                xform_stage(kb);
                __syncthreads();
#if defined(__HIP_PLATFORM_AMD__)
                #pragma unroll 1
#else
                #pragma unroll
#endif
                for (int ks = 0; ks < 8; ++ks) {
                    mma_ks(0, ks, (ks < 7) || (kb + 1 < k_blocks));
                }
                __syncthreads();
            }
        }
    };

    // Stream single-use weights to avoid evicting reused tiles and activations.
    auto run_rows = [&] __attribute__((always_inline)) (auto stream_weights) {
        if (has_m1) run_k_loop(std::true_type{}, stream_weights);
        else run_k_loop(std::false_type{}, stream_weights);
    };
#if defined(__HIP_PLATFORM_AMD__)
    run_rows(std::true_type{});
#else
    if (UseCS || tile_id >= num_tiles[1]) run_rows(std::true_type{});
    else run_rows(std::false_type{});
#endif

#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int tid = lane & 3;
#endif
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
#if defined(__HIP_PLATFORM_AMD__)
                    const int col = (local_n_tile - nb_tile_lo) * 16 + amd_wmma::acc_col(lane);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        smem.c[is_up][amd_wmma::acc_row(lane, i)][col] = sum_w[mh][n][i];
                    }
#else
                    const int cb = (local_n_tile - nb_tile_lo) * 16 + tid * 2;
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb]) =
                        make_float2(sum[mh][n][0][0], sum[mh][n][0][1]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb]) =
                        make_float2(sum[mh][n][0][2], sum[mh][n][0][3]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group][cb + 8]) =
                        make_float2(sum[mh][n][1][0], sum[mh][n][1][1]);
                    *reinterpret_cast<float2*>(&smem.c[is_up][group + 8][cb + 8]) =
                        make_float2(sum[mh][n][1][2], sum[mh][n][1][3]);
#endif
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

                const int pos = rs + mh * 16 + r;
                *reinterpret_cast<Half4*>(
                    x_rot_down + static_cast<size_t>(pos) * I + out_col) = pack(vd);
            }
        }
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Wide 16-warp (8 Gate + 8 Up, 512-thread) AMD RDNA 3/3.5 fused Gate+Up EXL3 2.0..4.0-bit mul1
// kernel covering 512 output columns (NB_CTA=4, NT=4) per CTA to cut redundant x/suh loads and
// input Hadamards by 4x on large prefill chunks. Double-buffered LDS overlaps the next kb row
// transforms with WMMA while keeping <=192 VGPRs (0 spill, 2 CTAs/WGP) and 100% bit-exact FP16
// rounding, mma_exact accumulation, and expf SiLU semantics.
template<int Rate>
__attribute__((amdgpu_flat_work_group_size(512, 512)))
__attribute__((amdgpu_waves_per_eu(8, 8)))
__global__ void moe_grouped_gate_up_mul1_amd_wide_kernel(
    const fp16* __restrict__ x,                   // [T, H]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [2]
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
    if (tile_id >= num_tiles[0]) return;

    constexpr int TOTAL_WARPS = 16;
    constexpr int NB_CTA = 4;
    constexpr int NT = 4;
    constexpr int A_STRIDE = 136; // 128 + 8 fp16 (68 banks -> conflict-free)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int is_up = wid >> 3;
    const int w_local = wid & 7;
    const int r16 = lane & 15;

    __shared__ int32_t s_tok[32];
    __shared__ int32_t s_meta[3]; // [0]=expert, [1]=row_start, [2]=row_count
    __shared__ uint32_t s_tr[Rate == 6 ? TOTAL_WARPS : 1][Rate == 6 ? NT : 1][Rate == 6 ? 25 : 1];
    __shared__ alignas(16) union {
        fp16 a[2][2][32][A_STRIDE];
        float c[2][32][C_STRIDE];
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

    amd_wmma::F32x8 sum_w[2][NT] = {};

    struct alignas(8) Half4 { __half2 lo, hi; };
    auto pack = [](const float (&v)[4]) {
        return Half4{__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
    };

    auto run_k_loop = [&] __attribute__((always_inline)) (auto has_m1_tag) {
        constexpr bool HAS_M1 = decltype(has_m1_tag)::value;
        const int k_blocks = H >> 7;
        const uint32_t* tile_ptr = tr + static_cast<size_t>(n_tile_base) * step + moe_grouped_word_amd<Rate>(lane);

        auto load_pack = [&](const fp16* src, int kb) {
            return *reinterpret_cast<const Half4*>(src + kb * 128 + lane * 4);
        };
        auto load_x = [&](int tok, int kb) {
            return tok >= 0 ? load_pack(x + static_cast<size_t>(tok) * H, kb) : Half4{};
        };
        auto xform_row = [&] __attribute__((always_inline)) (int stage, int r, int kb) {
            const auto sg = load_pack(suh_g, kb);
            const auto su = load_pack(suh_u, kb);
            const int tok = s_tok[r];
            auto* gout = reinterpret_cast<Half4*>(&smem.a[stage][0][r][lane * 4]);
            auto* uout = reinterpret_cast<Half4*>(&smem.a[stage][1][r][lane * 4]);
            if (tok >= 0) {
                const Half4 xp = load_x(tok, kb);
                float2 g0 = __half22float2(__hmul2(xp.lo, sg.lo));
                float2 g1 = __half22float2(__hmul2(xp.hi, sg.hi));
                float2 u0 = __half22float2(__hmul2(xp.lo, su.lo));
                float2 u1 = __half22float2(__hmul2(xp.hi, su.hi));
                float vg[4] = {g0.x, g0.y, g1.x, g1.y};
                float vu[4] = {u0.x, u0.y, u1.x, u1.y};
                moe_grouped_had128_pair(vg, vu, lane);
                *gout = pack(vg);
                *uout = pack(vu);
            } else {
                *gout = {};
                *uout = {};
            }
        };

        xform_row(0, wid, 0);
        if constexpr (HAS_M1) xform_row(0, wid + 16, 0);
        __syncthreads();

        uint32_t w[NT];
        if constexpr (Rate == 6) {
            if (lane < 25) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) w[n] = tile_ptr[n * step];
            }
        } else {
            #pragma unroll
            for (int n = 0; n < NT; ++n) w[n] = tile_ptr[n * step];
        }

        #pragma unroll 1
        for (int kb = 0; kb < k_blocks; ++kb) {
            const int cur = kb & 1;
            const bool more = (kb + 1) < k_blocks;
            #pragma unroll 1
            for (int ks = 0; ks < 8; ++ks) {
                const bool has_next = (ks < 7) || more;
                const amd_wmma::F16x16 f0 = amd_wmma::load_f16_32b(&smem.a[cur][is_up][r16][ks * 16]);
                amd_wmma::F16x16 f1;
                if constexpr (HAS_M1) {
                    f1 = amd_wmma::load_f16_32b(&smem.a[cur][is_up][16 + r16][ks * 16]);
                }
                if (has_next) tile_ptr += k_stride;
                if constexpr (Rate == 6) {
                    if (lane < 25) {
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            s_tr[wid][n][lane] = w[n];
                            if (has_next) w[n] = tile_ptr[n * step];
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const amd_wmma::F16x16 b_frag = moe_decode_r6_from_lds_amd(s_tr[wid][n], lane);
                        sum_w[0][n] = amd_wmma::mma_exact(f0, b_frag, sum_w[0][n]);
                        if constexpr (HAS_M1) {
                            sum_w[1][n] = amd_wmma::mma_exact(f1, b_frag, sum_w[1][n]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        uint32_t b[4];
                        moe_grouped_decode_mul1<Rate>(w[n], lane, b);
                        if (has_next) w[n] = tile_ptr[n * step];
                        const amd_wmma::F16x16 b_frag = amd_wmma::pack_mul1_b16(b[0], b[1], b[2], b[3], lane);
                        sum_w[0][n] = amd_wmma::mma_exact(f0, b_frag, sum_w[0][n]);
                        if constexpr (HAS_M1) {
                            sum_w[1][n] = amd_wmma::mma_exact(f1, b_frag, sum_w[1][n]);
                        }
                    }
                }
                if (more && ks == 0) xform_row(cur ^ 1, wid, kb + 1);
                if constexpr (HAS_M1) {
                    if (more && ks == 4) xform_row(cur ^ 1, wid + 16, kb + 1);
                }
            }
            __syncthreads();
        }
    };

    if (has_m1) run_k_loop(std::true_type{});
    else        run_k_loop(std::false_type{});

    const int ee = s_meta[0];
    const int rs = s_meta[1];
    const int rc = s_meta[2];
    const int my_nb = w_local >> 1; // NT=4 -> 2 warps per 128-column block

    #pragma unroll
    for (int nb = 0; nb < NB_CTA; ++nb) {
        const int out_col = (n_block_base + nb) * 128 + lane * 4;
        const auto svg = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_g[ee] + out_col);
        const auto svu = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_u[ee] + out_col);
        const auto sud = *reinterpret_cast<const exl3::Pack<fp16>*>(suhs_d[ee] + out_col);

        if (nb > 0) __syncthreads();
        if (my_nb == nb) {
            const int nb_tile_lo = nb * 8;
            #pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                if (mh == 1 && !has_m1) break;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int col = (w_local * NT + n - nb_tile_lo) * 16 + amd_wmma::acc_col(lane);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        smem.c[is_up][mh * 16 + amd_wmma::acc_row(lane, i)][col] = sum_w[mh][n][i];
                    }
                }
            }
        }
        __syncthreads();

        for (int r = wid; r < rc; r += TOTAL_WARPS) {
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

            const int pos = rs + r;
            *reinterpret_cast<Half4*>(
                x_rot_down + static_cast<size_t>(pos) * I + out_col) = pack(vd);
        }
    }
}
#endif

// Specialized grouped Down EXL3 2.0..4.0-bit mul1 kernel with double-buffered smem, ldmatrix.x4,
// selective L2 caching (when !ForceCS, cache multi-tile hot experts and stream cold experts),
// ring-buffer prefetch, and H-slicing.
template<int Rate, bool ForceCS>
__launch_bounds__(128, 6)
__global__ void moe_grouped_down_mul1_kernel(
    const fp16* __restrict__ x_rot_down,          // [cm, I]
    const int32_t* __restrict__ sorted_m,         // [cm]
    const int32_t* __restrict__ tile_expert,      // [max_tiles]
    const int32_t* __restrict__ tile_start,       // [max_tiles]
    const int32_t* __restrict__ tile_count,       // [max_tiles]
    const int32_t* __restrict__ num_tiles,        // [2]
    const uint32_t* const* __restrict__ trs_d,    // [E]
    const fp16* const* __restrict__ svhs_d,       // [E]
    float* __restrict__ down_out,                 // [cm, H_slice]
    int I, int H, int n_block_offset, int H_slice
) {
    const int nt = num_tiles[0];
    const int raw_tile = blockIdx.y;
    if (raw_tile >= nt) return;
    // Interleave heavy and light tiles for sliced writes. Otherwise keep each
    // expert's tiles together to reuse weights in L2.
    const int tile_id = ForceCS
        ? ((raw_tile & 1) ? (nt - 1 - (raw_tile >> 1)) : (raw_tile >> 1))
        : raw_tile;
    const bool use_cs = ForceCS || (tile_id >= num_tiles[1]);

    const int n_block_local = blockIdx.x;
    const int n_block = n_block_offset + n_block_local;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
#if !defined(__HIP_PLATFORM_AMD__)
    const int group = lane >> 2;
    const int tid = lane & 3;
#endif

    const int e = tile_expert[tile_id];
    const int row_start = tile_start[tile_id];
    const int row_count = tile_count[tile_id];
    const bool has_m1 = (row_count > 16);

    constexpr int A_STRIDE = 72;  // 64 + 8 fp16 (36 banks -> conflict-free for ldmatrix.x4)
    constexpr int C_STRIDE = 132; // 128 + 4 float (16B-aligned row stride)
#if defined(__HIP_PLATFORM_AMD__)
    constexpr int A_STAGES = 1;
#else
    constexpr int A_STAGES = 2;
#endif

#if defined(__HIP_PLATFORM_AMD__)
    __shared__ uint32_t s_tr_dn[Rate == 6 ? 4 : 1][Rate == 6 ? 2 : 1][Rate == 6 ? 25 : 1];
#endif
    __shared__ alignas(16) union {
        fp16 a[A_STAGES][32][A_STRIDE];
        float c[16][C_STRIDE];
    } smem;

    const uint32_t* tr_d = trs_d[e];
    constexpr int step = 4 * Rate;
    const int cols = H >> 4;
    const int n_tile_base = n_block * 8 + wid * 2;
    const size_t k_stride = static_cast<size_t>(cols) * step;

#if defined(__HIP_PLATFORM_AMD__)
    amd_wmma::F32x8 sum_w[2][2] = {};
    const int r16 = lane & 15;
#else
    float sum[2][2][2][4] = {};

    const int ldm_row0 = lane & 15;
    const int ldm_col0 = (lane >> 4) * 8;
#endif
    const int lr = threadIdx.x >> 3;
    const int lc = (threadIdx.x & 7) * 8;

    auto run_k_loop = [&] __attribute__((always_inline)) (auto has_m1_tag, auto cs_tag) {
        constexpr bool HAS_M1 = decltype(has_m1_tag)::value;
        constexpr bool DO_CS = decltype(cs_tag)::value;

        auto load_w = [&] __attribute__((always_inline)) (const uint32_t* p) -> uint32_t {
            if constexpr (DO_CS) return moe_grouped_ld_cs_u32(p);
            else return *p;
        };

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
#if !defined(__HIP_PLATFORM_AMD__)
        load_a_stage(0, 0);
        __syncthreads();
#endif

#if defined(__HIP_PLATFORM_AMD__)
        const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * step + moe_grouped_word_amd<Rate>(lane);
        uint32_t w0 = 0u, w1 = 0u;
        if constexpr (Rate == 6) {
            if (lane < 25) {
                w0 = load_w(tile_ptr);
                w1 = load_w(tile_ptr + step);
            }
        } else {
            w0 = load_w(tile_ptr);
            w1 = load_w(tile_ptr + step);
        }
#else
        const uint32_t* tile_ptr = tr_d + static_cast<size_t>(n_tile_base) * step + moe_grouped_word<Rate>(lane);
        uint32_t w0 = load_w(tile_ptr);
        uint32_t w1 = load_w(tile_ptr + step);
#endif

#if defined(__HIP_PLATFORM_AMD__)
        #pragma unroll 1
#endif
        for (int kb = 0; kb < k_blocks; ++kb) {
#if defined(__HIP_PLATFORM_AMD__)
            const int cur = 0;
            load_a_stage(0, kb);
            __syncthreads();

            #pragma unroll 1
#else
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blocks) load_a_stage(nxt, kb + 1);

            #pragma unroll
#endif
            for (int ks = 0; ks < 4; ++ks) {
                const bool has_next = (ks < 3) || (kb + 1 < k_blocks);
                if (has_next) tile_ptr += k_stride;
#if defined(__HIP_PLATFORM_AMD__)
                const amd_wmma::F16x16 f0 = amd_wmma::load_f16_32b(&smem.a[cur][r16][ks * 16]);
                amd_wmma::F16x16 f1;
                if constexpr (HAS_M1) {
                    f1 = amd_wmma::load_f16_32b(&smem.a[cur][16 + r16][ks * 16]);
                }

                if constexpr (Rate == 6) {
                    if (lane < 25) {
                        s_tr_dn[wid][0][lane] = w0;
                        s_tr_dn[wid][1][lane] = w1;
                        if (has_next) {
                            w0 = load_w(tile_ptr);
                            w1 = load_w(tile_ptr + step);
                        }
                    }
                    __builtin_amdgcn_wave_barrier();
                    const amd_wmma::F16x16 bf0 = moe_decode_r6_from_lds_amd(s_tr_dn[wid][0], lane);
                    sum_w[0][0] = amd_wmma::mma_exact(f0, bf0, sum_w[0][0]);
                    if constexpr (HAS_M1) {
                        sum_w[1][0] = amd_wmma::mma_exact(f1, bf0, sum_w[1][0]);
                    }
                    const amd_wmma::F16x16 bf1 = moe_decode_r6_from_lds_amd(s_tr_dn[wid][1], lane);
                    sum_w[0][1] = amd_wmma::mma_exact(f0, bf1, sum_w[0][1]);
                    if constexpr (HAS_M1) {
                        sum_w[1][1] = amd_wmma::mma_exact(f1, bf1, sum_w[1][1]);
                    }
                } else {
                    uint32_t b0[4], b1[4];
                    moe_grouped_decode_mul1<Rate>(w0, lane, b0);
                    if (has_next) w0 = load_w(tile_ptr);
                    const amd_wmma::F16x16 bf0 = amd_wmma::pack_mul1_b16(b0[0], b0[1], b0[2], b0[3], lane);
                    sum_w[0][0] = amd_wmma::mma_exact(f0, bf0, sum_w[0][0]);
                    if constexpr (HAS_M1) {
                        sum_w[1][0] = amd_wmma::mma_exact(f1, bf0, sum_w[1][0]);
                    }

                    moe_grouped_decode_mul1<Rate>(w1, lane, b1);
                    if (has_next) w1 = load_w(tile_ptr + step);
                    const amd_wmma::F16x16 bf1 = amd_wmma::pack_mul1_b16(b1[0], b1[1], b1[2], b1[3], lane);
                    sum_w[0][1] = amd_wmma::mma_exact(f0, bf1, sum_w[0][1]);
                    if constexpr (HAS_M1) {
                        sum_w[1][1] = amd_wmma::mma_exact(f1, bf1, sum_w[1][1]);
                    }
                }
#else
                uint32_t f0[4], f1[4];
                moe_grouped_ldmatrix_x4(f0, &smem.a[cur][ldm_row0][ks * 16 + ldm_col0]);
                if constexpr (HAS_M1) {
                    moe_grouped_ldmatrix_x4(f1, &smem.a[cur][16 + ldm_row0][ks * 16 + ldm_col0]);
                }

                uint32_t b0[4], b1[4];
                moe_grouped_decode_mul1<Rate>(w0, lane, b0);
                if (has_next) w0 = load_w(tile_ptr);
                mma_m16n8k16<fp16>(sum[0][0][0], f0, b0[0], b0[1]);
                mma_m16n8k16<fp16>(sum[0][0][1], f0, b0[2], b0[3]);
                if constexpr (HAS_M1) {
                    mma_m16n8k16<fp16>(sum[1][0][0], f1, b0[0], b0[1]);
                    mma_m16n8k16<fp16>(sum[1][0][1], f1, b0[2], b0[3]);
                }

                moe_grouped_decode_mul1<Rate>(w1, lane, b1);
                if (has_next) w1 = load_w(tile_ptr + step);
                mma_m16n8k16<fp16>(sum[0][1][0], f0, b1[0], b1[1]);
                mma_m16n8k16<fp16>(sum[0][1][1], f0, b1[2], b1[3]);
                if constexpr (HAS_M1) {
                    mma_m16n8k16<fp16>(sum[1][1][0], f1, b1[0], b1[1]);
                    mma_m16n8k16<fp16>(sum[1][1][1], f1, b1[2], b1[3]);
                }
#endif
            }
            __syncthreads();
        }
    };

#if defined(__HIP_PLATFORM_AMD__)
    (void)use_cs;
    if (has_m1) {
        run_k_loop(std::true_type{}, std::true_type{});
    } else {
        run_k_loop(std::false_type{}, std::true_type{});
    }
#else
    if constexpr (ForceCS) {
        if (has_m1) {
            run_k_loop(std::true_type{}, std::true_type{});
        } else {
            run_k_loop(std::false_type{}, std::true_type{});
        }
    } else {
        if (has_m1) {
            if (use_cs) run_k_loop(std::true_type{}, std::true_type{});
            else run_k_loop(std::true_type{}, std::false_type{});
        } else {
            if (use_cs) run_k_loop(std::false_type{}, std::true_type{});
            else run_k_loop(std::false_type{}, std::false_type{});
        }
    }
#endif

    const int out_col = n_block * 128 + lane * 4;
    const int local_out_col = n_block_local * 128 + lane * 4;
    const auto svd = *reinterpret_cast<const exl3::Pack<fp16>*>(svhs_d[e] + out_col);

    #pragma unroll
    for (int mh = 0; mh < 2; ++mh) {
        if (mh == 1 && !has_m1) break;
        if (mh > 0) __syncthreads();

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
#if defined(__HIP_PLATFORM_AMD__)
            const int col = (wid * 2 + n) * 16 + amd_wmma::acc_col(lane);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                smem.c[amd_wmma::acc_row(lane, i)][col] = sum_w[mh][n][i];
            }
#else
            const int cb = (wid * 2 + n) * 16 + tid * 2;
            *reinterpret_cast<float2*>(&smem.c[group][cb]) =
                make_float2(sum[mh][n][0][0], sum[mh][n][0][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb]) =
                make_float2(sum[mh][n][0][2], sum[mh][n][0][3]);
            *reinterpret_cast<float2*>(&smem.c[group][cb + 8]) =
                make_float2(sum[mh][n][1][0], sum[mh][n][1][1]);
            *reinterpret_cast<float2*>(&smem.c[group + 8][cb + 8]) =
                make_float2(sum[mh][n][1][2], sum[mh][n][1][3]);
#endif
        }
        __syncthreads();

        const int valid = min(16, row_count - mh * 16);
        moe_down_epilogue_had128<4>(
            smem.c, sorted_m, down_out, svd, row_start + mh * 16, valid, H_slice, local_out_col, wid, lane);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Specialized AMD router-order weighted reduction for K == 8 and H_slice divisible by 256.
// 2D grid (d4 / blk, chunk_T) makes token index CTA-uniform (SGPR), loading topk_w[0..7]
// via scalar loads with zero integer division and preserving the exact 8-FMA order.
template<int FixedD4, int FixedH>
__global__ void moe_grouped_weighted_reduce_k8_amd_kernel(
    const float* __restrict__ down_out, // [chunk_T * 8, H_slice]
    const float* __restrict__ topk_w,   // [T, 8]
    float* __restrict__ out,            // [T, H]
    int t_offset, int H_arg, int h_offset, int d4_arg
) {
    const int d4 = (FixedD4 > 0) ? FixedD4 : d4_arg;
    const int H = (FixedH > 0) ? FixedH : H_arg;
    const int lt = blockIdx.y;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int gt = t_offset + lt;

    const float* wt = topk_w + static_cast<size_t>(gt) * 8;
    float w[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = wt[k];

    const float4* base = reinterpret_cast<const float4*>(down_out) +
                         static_cast<size_t>(lt) * (8 * d4) + c4;
    float4 v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = base[static_cast<size_t>(k) * d4];
    }

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        acc.x += w[k] * v[k].x;
        acc.y += w[k] * v[k].y;
        acc.z += w[k] * v[k].z;
        acc.w += w[k] * v[k].w;
    }
    *reinterpret_cast<float4*>(out + static_cast<size_t>(gt) * H + h_offset + c4 * 4) = acc;
}
#endif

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
#if defined(__HIP_PLATFORM_AMD__)
    int lt, c4;
    if ((d4 & (d4 - 1)) == 0) {
        const int shift = __ffs(d4) - 1;
        lt = static_cast<int>(idx >> shift);
        c4 = static_cast<int>(idx & static_cast<size_t>(d4 - 1));
    } else {
        lt = static_cast<int>(idx / d4);
        c4 = static_cast<int>(idx % d4);
    }
#else
    int lt = static_cast<int>(idx / d4);
    int c4 = static_cast<int>(idx % d4);
#endif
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
    const int rate = gate_tab.uniform_rate2;
    if (gate_tab.uniform && up_tab.uniform && gate_tab.uniform_book == 2 && up_tab.uniform_book == 2 &&
        rate == up_tab.uniform_rate2 && exl3::is_mul1_sub4(rate)) {
        auto call_mul1 = [&](auto kernel, int nb_cta, int threads = 256) {
            dim3 grid(I / (128 * nb_cta), max_tiles);
            kernel<<<grid, threads, 0, stream>>>(
                x, sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
                sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(),
                gate_tab.svh.as<const fp16*>(),
                up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(),
                up_tab.svh.as<const fp16*>(),
                down_tab.suh.as<const fp16*>(), x_rot_down, H, I, K, t_offset);
        };
        auto launch = [&](auto rate_tag) {
            constexpr int Rate = decltype(rate_tag)::value;
#if defined(__HIP_PLATFORM_AMD__)
            if (I % 512 == 0 && cm > E * 16) {
                call_mul1(moe_grouped_gate_up_mul1_amd_wide_kernel<Rate>, 4, 512);
            } else {
                call_mul1(moe_grouped_gate_up_mul1_kernel<Rate, 1, true, false, 3>, 1);
            }
#else
            if (I % 256 == 0 && cm > E * (Rate <= 6 ? 12 : 5)) {
                static const bool carveout_set = []() {
                    check_cuda(
                        cudaFuncSetAttribute(
                            moe_grouped_gate_up_mul1_kernel<Rate, 2, false, true, 2>,
                            cudaFuncAttributePreferredSharedMemoryCarveout,
                            cudaSharedmemCarveoutMaxShared),
                        "set moe_grouped_gate_up_mul1 smem carveout");
                    return true;
                }();
                (void)carveout_set;
                call_mul1(moe_grouped_gate_up_mul1_kernel<Rate, 2, false, true, 2>, 2);
            } else {
                call_mul1(moe_grouped_gate_up_mul1_kernel<Rate, 1, true, false, 3>, 1);
            }
#endif
        };
        exl3::dispatch_mul1_sub4(rate, launch);
        check_cuda(cudaGetLastError(), "moe_grouped_gate_up_mul1_kernel");
        return;
    }

    dim3 grid(I / 128, max_tiles);
    moe_grouped_gate_up_kernel<0, -1, 0, -1><<<grid, 128, 0, stream>>>(
        x, sc.sorted_m.as<int32_t>(), sc.tile_expert.as<int32_t>(),
        sc.tile_start.as<int32_t>(), sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
        gate_tab.trellis.as<const uint32_t*>(), gate_tab.suh.as<const fp16*>(),
        gate_tab.svh.as<const fp16*>(), gate_tab.rate2.as<int32_t>(), gate_tab.book.as<int32_t>(),
        up_tab.trellis.as<const uint32_t*>(), up_tab.suh.as<const fp16*>(),
        up_tab.svh.as<const fp16*>(), up_tab.rate2.as<int32_t>(), up_tab.book.as<int32_t>(),
        down_tab.suh.as<const fp16*>(), x_rot_down, H, I, K, t_offset);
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
    const int rate = down_tab.uniform_rate2;
    if (down_tab.uniform && down_tab.uniform_book == 2 && exl3::is_mul1_sub4(rate)) {
        auto launch_dn = [&](auto kernel) {
            kernel<<<grid, 128, 0, stream>>>(
                x_rot_down, sc.sorted_m.as<int32_t>(),
                sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
                sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
                down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
                down_out, I, H, n_block_offset, H_slice);
        };
        exl3::dispatch_mul1_sub4(rate, [&](auto rate_tag) {
            constexpr int Rate = decltype(rate_tag)::value;
            if (Rate <= 6 || H_slice < H) launch_dn(moe_grouped_down_mul1_kernel<Rate, true>);
            else launch_dn(moe_grouped_down_mul1_kernel<Rate, false>);
        });
        check_cuda(cudaGetLastError(), "moe_grouped_down_mul1_kernel");
        return;
    }
    moe_grouped_down_kernel<0, -1><<<grid, 128, 0, stream>>>(
        x_rot_down, sc.sorted_m.as<int32_t>(),
        sc.tile_expert.as<int32_t>(), sc.tile_start.as<int32_t>(),
        sc.tile_count.as<int32_t>(), sc.num_tiles.as<int32_t>(),
        down_tab.trellis.as<const uint32_t*>(), down_tab.svh.as<const fp16*>(),
        down_tab.rate2.as<int32_t>(), down_tab.book.as<int32_t>(),
        down_out, I, H, n_block_offset, H_slice);
    check_cuda(cudaGetLastError(), "moe_grouped_down_kernel");
}

// Runs an H-sliced Down projection followed by router-order weighted reduction,
// slicing H when down_out would exceed 32 MiB so the intermediate stays L2-resident.
template<class LaunchSlice>
inline void launch_moe_grouped_down_reduce_loop(
    cudaStream_t stream,
    float* down_out,
    const float* topk_w,
    float* sublayer_out,
    int ct, int t_offset, int K, int H,
    LaunchSlice&& launch_slice
) {
    const size_t full_bytes = static_cast<size_t>(ct) * K * H * sizeof(float);
    int step_h = full_bytes > MOE_GROUPED_DOWN_LIMIT ? MOE_GROUPED_DOWN_SLICE : H;
    // When a 512-column slice exceeds 40 MiB (e.g., ct=4096 -> 64 MiB), down_out + x_rot_down
    // overflows the 72 MiB L2; halve the slice to 256 columns within the existing scratch buffer.
    if (step_h == MOE_GROUPED_DOWN_SLICE &&
        static_cast<size_t>(ct) * K * step_h * sizeof(float) > 40ULL * 1024 * 1024 &&
        (H % 256 == 0)) {
        step_h = 256;
    }
    for (int h0 = 0; h0 < H; h0 += step_h) {
        const int hs = std::min(step_h, H - h0);
        launch_slice(h0, hs);
#if defined(__HIP_PLATFORM_AMD__)
        const int d4 = hs >> 2;
        if (K == 8 && ct > 0 && ct <= 65535 && hs > 0 && (hs & 255) == 0) {
            const int blk = (d4 == 64) ? 64 : (d4 == 128) ? 128 : ((d4 & 255) == 0 ? 256 : 64);
            dim3 rgrid(d4 / blk, ct);
            if (hs == 256 && H == 2048) {
                moe_grouped_weighted_reduce_k8_amd_kernel<64, 2048><<<rgrid, blk, 0, stream>>>(
                    down_out, topk_w, sublayer_out, t_offset, H, h0, d4);
            } else if (hs == 512 && H == 2048) {
                moe_grouped_weighted_reduce_k8_amd_kernel<128, 2048><<<rgrid, blk, 0, stream>>>(
                    down_out, topk_w, sublayer_out, t_offset, H, h0, d4);
            } else if (hs == 2048 && H == 2048) {
                moe_grouped_weighted_reduce_k8_amd_kernel<512, 2048><<<rgrid, blk, 0, stream>>>(
                    down_out, topk_w, sublayer_out, t_offset, H, h0, d4);
            } else {
                moe_grouped_weighted_reduce_k8_amd_kernel<0, 0><<<rgrid, blk, 0, stream>>>(
                    down_out, topk_w, sublayer_out, t_offset, H, h0, d4);
            }
            check_cuda(cudaGetLastError(), "moe_grouped_weighted_reduce_k8_amd_kernel");
            continue;
        }
#endif
        const size_t red_n = static_cast<size_t>(ct) * (hs >> 2);
        moe_grouped_weighted_reduce_kernel<<<(red_n + 255) / 256, 256, 0, stream>>>(
            down_out, topk_w, sublayer_out, ct, t_offset, K, H, h0, hs);
        check_cuda(cudaGetLastError(), "moe_grouped_weighted_reduce_kernel");
    }
}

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
    launch_moe_grouped_down_reduce_loop(
        stream, down_out, topk_w, sublayer_out, ct, t_offset, K, H,
        [&](int h0, int hs) {
            launch_moe_grouped_down_slice(
                stream, x_rot_down, sc, down_tab, down_out,
                max_tiles, I, H, h0 / 128, hs);
        });
}

} // namespace qwen4
