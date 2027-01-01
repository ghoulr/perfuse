#pragma once

#include "sparse_index.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace qwen4_kv {

using fp16 = __half;

constexpr int HEAD_DIM = 256;
constexpr int GROUP_SIZE = 32;
constexpr int NUM_GROUPS = HEAD_DIM / GROUP_SIZE; // 8
constexpr int WORDS_PER_TOKEN = HEAD_DIM / 8;     // 32
constexpr float INV_SQRT32 = 0.17677669529663688f; // 1.0f / sqrtf(32.0f)

// H32 Walsh-Hadamard rotated, midpoint symmetric per-group (G=32) INT4 KV tile
// for one (block, kv_head, offset) token.
// Layout: 128 bytes packed unsigned 4-bit nibbles + 16 bytes FP16 absmax scales.
// Total: 144 bytes (3.56x smaller than 512-byte FP16), 16-byte aligned for cp.async.cg.
struct alignas(16) QuantTileD256 {
    uint32_t packed[WORDS_PER_TOKEN]; // packed[i]: 8 nibbles for rotated dims [8*i .. 8*i+7]
    fp16 scales[NUM_GROUPS];          // scales[g]: FP16 absmax for rotated dims [32*g .. 32*g+31]
};

static_assert(sizeof(QuantTileD256) == 144, "QuantTileD256 must be 144 bytes");
static_assert(alignof(QuantTileD256) == 16, "QuantTileD256 must be 16-byte aligned");
static_assert(offsetof(QuantTileD256, scales) == 128, "QuantTileD256 scales offset must be 128");
static_assert(sizeof(QuantTileD256) == 9 * sizeof(uint4), "QuantTileD256 must span 9 uint4 vectors");

struct alignas(32) Partial256 {
    float values[HEAD_DIM];
    float maximum;
    float sum;
};

inline size_t kv_layer_bytes(
    uint32_t num_kv_blocks,
    uint32_t num_kv_heads,
    uint32_t block_size,
    uint32_t head_dim,
    bool use_int4
) {
    const size_t slots = static_cast<size_t>(num_kv_blocks) * num_kv_heads * block_size;
    return use_int4
        ? (slots * sizeof(QuantTileD256))
        : (slots * head_dim * sizeof(fp16));
}

// Single source of truth for Tiered KV contiguous sub-slot tile indexing:
// layout [num_slots, num_kv_heads, slot_tokens] of QuantTileD256.
// For sub_per_block = block_size / slot_tokens, all sub_per_block sub-slots of logical block b
// occupy [b*sub_per_block .. (b+1)*sub_per_block - 1] contiguously (exact kv_page bytes).
__host__ __device__ __forceinline__ size_t tiered_tile_index(
    int32_t slot,
    int kv_head,
    int tok_in_slot,
    int num_kv_heads,
    int slot_tokens
) {
    return (static_cast<size_t>(slot) * static_cast<size_t>(num_kv_heads) +
            static_cast<size_t>(kv_head)) * static_cast<size_t>(slot_tokens) +
           static_cast<size_t>(tok_in_slot);
}

// Resolves a logical KV position into (virt_sub, in_sub, eff_slot_tokens) with compile-time
// SubPerBlock fast paths (SubPerBlock=4 for 16-tok pages / 4-tok sub-slots; 1 for full block;
// 0 for arbitrary runtime block_size and slot_tokens).
template<int SubPerBlock = 0>
__device__ __forceinline__ void resolve_tiered_subslot(
    const int32_t* __restrict__ seq_blocks,
    int kv_pos,
    int block_size,
    int slot_tokens,
    int& out_virt_sub,
    int& out_in_sub,
    int& out_eff_st
) {
    if constexpr (SubPerBlock == 4) {
        if (block_size == 16) {
            out_eff_st = 4;
            const int phys_blk = seq_blocks[kv_pos >> 4];
            out_virt_sub = (phys_blk << 2) | ((kv_pos >> 2) & 3);
            out_in_sub = kv_pos & 3;
            return;
        }
        out_eff_st = block_size >> 2;
        const int phys_blk = seq_blocks[kv_pos / block_size];
        const int blk_off = kv_pos % block_size;
        out_virt_sub = (phys_blk << 2) | (blk_off / out_eff_st);
        out_in_sub = blk_off % out_eff_st;
    } else if constexpr (SubPerBlock == 1) {
        out_eff_st = block_size;
        out_virt_sub = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
        out_in_sub = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
    } else {
        out_eff_st = (slot_tokens > 0) ? slot_tokens : block_size;
        const int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
        const int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
        const int spb = block_size / out_eff_st;
        const int sub_off = (out_eff_st == 4) ? (blk_off >> 2) : (blk_off / out_eff_st);
        out_in_sub = (out_eff_st == 4) ? (blk_off & 3) : (blk_off % out_eff_st);
        out_virt_sub = phys_blk * spb + sub_off;
    }
}

// Resolves a linear slot_mapping[t] = phys_blk * block_size + blk_off into (virt_sub, in_sub, eff_st).
template<int SubPerBlock = 0>
__device__ __forceinline__ void resolve_tiered_linear_slot(
    int linear_slot,
    int block_size,
    int slot_tokens,
    int& out_virt_sub,
    int& out_in_sub,
    int& out_eff_st
) {
    if constexpr (SubPerBlock == 4) {
        if (block_size == 16) {
            out_eff_st = 4;
            out_virt_sub = linear_slot >> 2;
            out_in_sub = linear_slot & 3;
            return;
        }
        out_eff_st = block_size >> 2;
        out_virt_sub = linear_slot / out_eff_st;
        out_in_sub = linear_slot % out_eff_st;
    } else if constexpr (SubPerBlock == 1) {
        out_eff_st = block_size;
        out_virt_sub = (block_size == 16) ? (linear_slot >> 4) : (linear_slot / block_size);
        out_in_sub = (block_size == 16) ? (linear_slot & 15) : (linear_slot % block_size);
    } else {
        out_eff_st = (slot_tokens > 0) ? slot_tokens : block_size;
        out_virt_sub = (out_eff_st == 4) ? (linear_slot >> 2) : (linear_slot / out_eff_st);
        out_in_sub = (out_eff_st == 4) ? (linear_slot & 3) : (linear_slot % out_eff_st);
    }
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

__device__ __forceinline__ void cp_async_cg(void* smem_ptr, const void* gmem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ int dense_chunk_size(int attend_len, int partitions) {
    int raw = (attend_len + partitions - 1) / partitions;
    return max(8, (raw + 7) & ~7);
}

__device__ __forceinline__ int sparse_block_chunk(int n_sel, int partitions) {
    return max(2, (n_sel + partitions - 1) / partitions);
}

// Normalized 32-point Walsh-Hadamard transform R = H_32 / sqrt(32) across the 32 lanes of a warp.
// Lane i in [0..31] holds element i. R is symmetric orthogonal (R^T = R, R^2 = I).
__device__ __forceinline__ float hadamard32_warp(float v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float peer = __shfl_xor_sync(0xffffffff, v, off);
        float sign = (lane & off) ? -1.0f : 1.0f;
        v = fmaf(v, sign, peer);
    }
    return v * INV_SQRT32;
}

// 32-point Walsh-Hadamard transform across 4 consecutive lanes (lane & 3) each holding 8 elements.
// Valid for any layout whose 3 in-register bit axes (k in 0..7) and 2 subwarp bit axes (lane & 3)
// partition the 5 bit positions of the 32-element group index.
__device__ __forceinline__ void hadamard32_8x4(float v[8], int lane, float scale) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b2 = a0 - a2;
    float b1 = a1 + a3, b3 = a1 - a3;
    float b4 = a4 + a6, b6 = a4 - a6;
    float b5 = a5 + a7, b7 = a5 - a7;

    v[0] = b0 + b4; v[4] = b0 - b4;
    v[1] = b1 + b5; v[5] = b1 - b5;
    v[2] = b2 + b6; v[6] = b2 - b6;
    v[3] = b3 + b7; v[7] = b3 - b7;

    const float s1 = (lane & 1) ? -1.0f : 1.0f;
    const float s2 = (lane & 2) ? -1.0f : 1.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = fmaf(v[k], s1, __shfl_xor_sync(0xffffffff, v[k], 1));
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = fmaf(v[k], s2, __shfl_xor_sync(0xffffffff, v[k], 2));
    }
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] *= scale;
    }
}

// 32-point Walsh-Hadamard transform across 8 stride-4 lanes (g = lane >> 2 in [0..7]) each
// holding 4 elements at group-local offsets {g, g+8, g+16, g+24} (m16n8k16 transposed O layout).
__device__ __forceinline__ void hadamard32_4x8(float v[4], int lane, float scale) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;

    const float s0 = (lane & 4) ? -1.0f : 1.0f;
    const float s1 = (lane & 8) ? -1.0f : 1.0f;
    const float s2 = (lane & 16) ? -1.0f : 1.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = fmaf(v[k], s0, __shfl_xor_sync(0xffffffff, v[k], 4));
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = fmaf(v[k], s1, __shfl_xor_sync(0xffffffff, v[k], 8));
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = fmaf(v[k], s2, __shfl_xor_sync(0xffffffff, v[k], 16));
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] *= scale;
    }
}

// Clamps magnitudes exceeding FP16 range to +-65504 while preserving NaN (fast-fail).
__device__ __forceinline__ float clamp_fp16(float v) {
    if (v > 65504.0f) return 65504.0f;
    if (v < -65504.0f) return -65504.0f;
    return v;
}

// Rotates one 32-element group held across the 32 lanes of a warp via normalized H32 and
// writes midpoint symmetric 4-bit nibbles + FP16 absmax scale into one KV tile.
// When `dst_secondary != nullptr`, mirrors the identical quantized word and scale into it
// without repeating H32 rotation (used by write-through tiered KV cache).
// Decode grid: val = (float(q) - 7.5f) * (scale * 0.125f).
template<class Tile>
__device__ __forceinline__ void quantize_write_group32(
    float val,
    Tile* dst,
    int group_idx,
    int lane,
    Tile* dst_secondary = nullptr
) {
    float r = hadamard32_warp(val, lane);
    float absmax = warp_max(fabsf(r));
    if (absmax > 65504.0f) absmax = 65504.0f;
    fp16 scale_h = __float2half_rn(absmax);
    float scale_f = __half2float(scale_h);

    uint32_t q = 0u;
    if (scale_f > 0.0f) {
        float norm_v = fminf(fmaxf(r / scale_f, -1.0f), 1.0f);
        int qi = __float2int_rd(fmaf(norm_v, 8.0f, 8.0f));
        qi = max(0, min(15, qi));
        q = static_cast<uint32_t>(qi);
    }

    uint32_t packed = q << ((lane & 7) * 4);
    packed |= __shfl_xor_sync(0xffffffff, packed, 1);
    packed |= __shfl_xor_sync(0xffffffff, packed, 2);
    packed |= __shfl_xor_sync(0xffffffff, packed, 4);

    if ((lane & 7) == 0) {
        const int word_idx = group_idx * 4 + (lane >> 3);
        dst->packed[word_idx] = packed;
        if (dst_secondary) dst_secondary->packed[word_idx] = packed;
    }
    if (lane == 0) {
        dst->scales[group_idx] = scale_h;
        if (dst_secondary) dst_secondary->scales[group_idx] = scale_h;
    }
}

__device__ __forceinline__ uint32_t mrope_pos(uint32_t base_pos, ushort2 hw, int j,
                                              uint8_t sec_h, uint8_t sec_w) {
    int rem = j % 3;
    if (rem == 1 && j < 3 * static_cast<int>(sec_h)) return base_pos + hw.x;
    if (rem == 2 && j < 3 * static_cast<int>(sec_w)) return base_pos + hw.y;
    return base_pos;
}

struct alignas(8) QsaRopePos {
    uint32_t pos;
    uint16_t row;
    uint16_t col;
};

// A pool can span two prefill chunks. Save the starting coordinate once for all layers.
__global__ void qsa_record_positions_kernel(
    QsaRopePos* __restrict__ out, const int32_t* __restrict__ slots,
    const uint32_t* __restrict__ positions, const ushort2* __restrict__ image_grid, int T, int cr
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || slots[t] % cr != 0) return;
    const ushort2 hw = image_grid ? image_grid[t] : make_ushort2(0, 0);
    out[static_cast<size_t>(slots[t] / cr)] = QsaRopePos{positions[t], hw.x, hw.y};
}

// Updates newly completed pooled blocks in 8-bit SparseIndexStore (int8 data + FP16 scales)
// by reading pre-step tail raw_k from the per-sequence position-indexed ring history and
// current-step raw_k directly from idx_qk.
// Only block p_off == 0 can read pre-step history (b0 * cr < pos_start); blocks p_off > 0 have
// b * cr >= (b0 + 1) * cr > pos_start and read exclusively from idx_qk. Therefore p_off == 0
// safely updates raw_k_hist after finishing its own pooling read without cross-block hazards.
// Grid: (max_new_pools_per_seq, num_seqs), Block: DK (128).
__global__ void qsa_pool_update_kernel(
    const fp16* __restrict__ idx_qk,        // [T, (H_idx + 1) * DK]
    fp16* __restrict__ raw_k_hist,          // [pool_cap, hist_len, DK]
    uint8_t* __restrict__ pooled_k_data,    // [num_blocks * (block_size / cr), DK] FP8 E4M3
    fp16* __restrict__ pooled_k_scales,     // [num_blocks * (block_size / cr)]
    const QsaRopePos* __restrict__ qsa_pos_cache, // optional [num_blocks * (block_size / cr)]
    const fp16* __restrict__ k_norm,        // [DK] (+1 bias)
    const fp16* __restrict__ cos_c,
    const fp16* __restrict__ sin_c,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ seq_slots,
    int max_blocks_per_seq, int block_size, int cr, int H_idx, int DK, int rotary_dim,
    int hist_len, float eps, uint8_t mrope_h, uint8_t mrope_w
) {
    int p_off = blockIdx.x;
    int s = blockIdx.y;
    int d = threadIdx.x;
    if (d >= DK) return;

    const int q_start = static_cast<int>(query_starts[s]);
    const int q_len = static_cast<int>(query_starts[s + 1]) - q_start;
    const int pos_end = static_cast<int>(context_lens[s]);
    const int pos_start = pos_end - q_len;
    const int seq_slot = seq_slots[s];
    const int hist_mask = hist_len - 1;
    fp16* seq_hist = raw_k_hist + static_cast<size_t>(seq_slot) * hist_len * DK;

    const int b0 = pos_start / cr;
    const int b1 = pos_end / cr; // exclusive upper bound of completed pools
    const int b = b0 + p_off;
    if (b < b1) {
        float mean_v = 0.0f;
        for (int i = 0; i < cr; ++i) {
            int pos = b * cr + i;
            fp16 rk;
            if (p_off == 0 && pos < pos_start) {
                rk = seq_hist[static_cast<size_t>(pos & hist_mask) * DK + d];
            } else {
                int t = q_start + (pos - pos_start);
                rk = idx_qk[(static_cast<size_t>(t) * (H_idx + 1) + H_idx) * DK + d];
            }
            mean_v += __half2float(rk);
        }
        // Match reference: fp32 mean -> fp16 -> RMSNorm(+1) -> partial RoPE at block start position.
        float kv = __half2float(__float2half(mean_v / static_cast<float>(cr)));
        float sq = warp_sum(kv * kv);
        __shared__ float sums[8];
        __shared__ float sh_x[256];
        int lane = d & 31;
        int wid = d >> 5;
        int num_warps = (DK + 31) >> 5;
        if (lane == 0) sums[wid] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (wid == 0) {
            float tot = warp_sum(lane < num_warps ? sums[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / static_cast<float>(DK) + eps);
        }
        __syncthreads();

        float normed = kv * inv_rms * (1.0f + __half2float(k_norm[d]));
        sh_x[d] = normed;
        __syncthreads();

        const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
        const int pools_per_blk = block_size / cr;
        const int start_pos = b * cr;
        const int phys_blk = bt[b / pools_per_blk];
        const size_t pool_slot = static_cast<size_t>(phys_blk) * pools_per_blk + (b % pools_per_blk);
        float out_k = normed;
        int half_r = rotary_dim >> 1;
        if (d < rotary_dim) {
            int j = d < half_r ? d : (d - half_r);
            uint32_t rpos = static_cast<uint32_t>(start_pos);
            if (qsa_pos_cache) {
                const QsaRopePos rp = qsa_pos_cache[pool_slot];
                rpos = mrope_pos(rp.pos, make_ushort2(rp.row, rp.col), j, mrope_h, mrope_w);
            }
            float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
            float sn = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
            float x0 = sh_x[j];
            float x1 = sh_x[j + half_r];
            out_k = (d < half_r) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
        }

        // Per-pool FP8 E4M3 quantization with positive FP16 absmax/448 scale.
        const float wmax = warp_max(fabsf(out_k));
        if (lane == 0) sums[wid] = wmax;
        __syncthreads();
        __shared__ float inv_scale;
        __shared__ fp16 scale_h_sh;
        if (wid == 0) {
            const float absmax = warp_max(lane < num_warps ? sums[lane] : 0.0f);
            if (lane == 0) {
                if (absmax == 0.0f) {
                    scale_h_sh = __float2half_rn(0.0f);
                    inv_scale = 0.0f;
                } else {
                    float raw_s = absmax * (1.0f / 448.0f);
                    if (raw_s > 65504.0f) raw_s = 65504.0f;
                    fp16 sh = __float2half_rn(raw_s);
                    if (__half2float(sh) == 0.0f) {
                        sh = __ushort_as_half(0x0001u); // smallest positive FP16 floor for non-zero vectors
                    }
                    scale_h_sh = sh;
                    inv_scale = 1.0f / __half2float(sh);
                }
            }
        }
        __syncthreads();

        const uint8_t q_fp8 = static_cast<uint8_t>(
            __nv_cvt_float_to_fp8(out_k * inv_scale, __NV_SATFINITE, __NV_E4M3));
        pooled_k_data[pool_slot * DK + d] = q_fp8;
        if (d == 0) {
            pooled_k_scales[pool_slot] = scale_h_sh;
        }
    }

    if (p_off == 0) {
        const int keep = (q_len < hist_len) ? q_len : hist_len;
        for (int k = 0; k < keep; ++k) {
            int j = q_len - keep + k;
            int pos = pos_start + j;
            int t = q_start + j;
            seq_hist[static_cast<size_t>(pos & hist_mask) * DK + d] =
                idx_qk[(static_cast<size_t>(t) * (H_idx + 1) + H_idx) * DK + d];
        }
    }
}

using sparse_index::QSA_CHUNK_TOKENS_DEFAULT;
using sparse_index::QSA_CHUNK_TOKENS_TIERED_LONG;
using sparse_index::qsa_chunk_tokens;
using sparse_index::qsa_score_pools_d128_h4_kernel;
using sparse_index::qsa_score_pools_d128_h4_mma_kernel;
using sparse_index::qsa_select_blocks_kernel;
using sparse_index::qsa_select_topk_kernel;
using sparse_index::select_topk;

// Qwen4 QK-Norm (+1) + Partial RoPE + Group-32 INT4 Paged KV Scatter (head_dim == 256).
// When Tiered == true, performs write-through to authoritative mapped host backing
// (host_k_cache / host_v_cache) in contiguous sub-slot layout [slot, NKV, slot_tokens]
// and mirrors in-place into GPU hot slots when virt_to_gpu[virt_sub] >= 0.
// Grid: (T, NH + NKV), Block: 256 (8 warps, 1 warp per 32-dim quantization group).
template<bool Tiered = false, int SubPerBlock = 0>
__global__ void qk_norm_rope_cache_int4_kernel(
    const fp16* __restrict__ qg_buf, // [T, NH * 2 * 256]
    const fp16* __restrict__ k_raw,  // [T, NKV * 256]
    const fp16* __restrict__ v_raw,  // [T, NKV * 256]
    fp16* __restrict__ q_out,        // [T, NH * 256]
    fp16* __restrict__ gate_out,     // [T, NH * 256]
    const fp16* __restrict__ q_norm, // [256] (+1 bias)
    const fp16* __restrict__ k_norm, // [256] (+1 bias)
    const fp16* __restrict__ cos_c,  // [max_seq, rotary_dim / 2]
    const fp16* __restrict__ sin_c,  // [max_seq, rotary_dim / 2]
    const uint32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_mapping,
    QuantTileD256* __restrict__ k_cache,
    QuantTileD256* __restrict__ v_cache,
    int NH, int NKV, int rotary_dim, int block_size, float eps,
    const ushort2* __restrict__ image_grid = nullptr, uint8_t mrope_h = 0, uint8_t mrope_w = 0,
    QuantTileD256* __restrict__ host_k_cache = nullptr,
    QuantTileD256* __restrict__ host_v_cache = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..NH-1 -> Q/Gate, NH..NH+NKV-1 -> K/V
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int wid = d >> 5;
    const int half_r = rotary_dim >> 1;
    const uint32_t pos = positions[t];
    const ushort2 hw = image_grid ? image_grid[t] : make_ushort2(0, 0);

    __shared__ float sh_x[HEAD_DIM];
    __shared__ float sums[8];

    if (h < NH) {
        size_t qg_base = (static_cast<size_t>(t) * NH + h) * (2 * HEAD_DIM);
        float qv = __half2float(qg_buf[qg_base + d]);
        gate_out[(static_cast<size_t>(t) * NH + h) * HEAD_DIM + d] = qg_buf[qg_base + HEAD_DIM + d];

        float sq = warp_sum(qv * qv);
        if (lane == 0) sums[wid] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (wid == 0) {
            float tot = warp_sum(lane < 8 ? sums[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(HEAD_DIM)) + eps);
        }
        __syncthreads();

        float normed = qv * inv_rms * (1.0f + __half2float(q_norm[d]));
        sh_x[d] = normed;
        __syncthreads();

        float out_v = normed;
        if (d < rotary_dim) {
            int j = d < half_r ? d : (d - half_r);
            const uint32_t rpos = image_grid ? mrope_pos(pos, hw, j, mrope_h, mrope_w) : pos;
            float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
            float s = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
            float x0 = sh_x[j];
            float x1 = sh_x[j + half_r];
            out_v = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        q_out[(static_cast<size_t>(t) * NH + h) * HEAD_DIM + d] = __float2half(out_v);
    } else {
        const int kh = h - NH;
        const size_t kv_in = (static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + d;
        float kv = __half2float(k_raw[kv_in]);
        float sq = warp_sum(kv * kv);
        if (lane == 0) sums[wid] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (wid == 0) {
            float tot = warp_sum(lane < 8 ? sums[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot * (1.0f / static_cast<float>(HEAD_DIM)) + eps);
        }
        __syncthreads();

        float normed = kv * inv_rms * (1.0f + __half2float(k_norm[d]));
        sh_x[d] = normed;
        __syncthreads();

        float out_k = normed;
        if (d < rotary_dim) {
            int j = d < half_r ? d : (d - half_r);
            const uint32_t rpos = image_grid ? mrope_pos(pos, hw, j, mrope_h, mrope_w) : pos;
            float c = __half2float(cos_c[static_cast<size_t>(rpos) * half_r + j]);
            float s = __half2float(sin_c[static_cast<size_t>(rpos) * half_r + j]);
            float x0 = sh_x[j];
            float x1 = sh_x[j + half_r];
            out_k = (d < half_r) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }

        const float out_v = __half2float(v_raw[kv_in]);
        const int slot = slot_mapping[t];
        if constexpr (!Tiered) {
            const int blk = slot / block_size;
            const int off = slot % block_size;
            const size_t dst_tile = (static_cast<size_t>(blk) * NKV + kh) * block_size + off;
            quantize_write_group32(out_k, k_cache + dst_tile, wid, lane);
            quantize_write_group32(out_v, v_cache + dst_tile, wid, lane);
        } else {
            int virt_sub, in_sub, eff_st;
            resolve_tiered_linear_slot<SubPerBlock>(slot, block_size, slot_tokens, virt_sub, in_sub, eff_st);
            const size_t host_tile = tiered_tile_index(virt_sub, kh, in_sub, NKV, eff_st);
            const int32_t gpu_slot = virt_to_gpu[virt_sub];
            QuantTileD256* gpu_k_dst = nullptr;
            QuantTileD256* gpu_v_dst = nullptr;
            if (gpu_slot >= 0) {
                const size_t gpu_tile = tiered_tile_index(gpu_slot, kh, in_sub, NKV, eff_st);
                gpu_k_dst = k_cache + gpu_tile;
                gpu_v_dst = v_cache + gpu_tile;
            }
            quantize_write_group32(out_k, host_k_cache + host_tile, wid, lane, gpu_k_dst);
            quantize_write_group32(out_v, host_v_cache + host_tile, wid, lane, gpu_v_dst);
        }
    }
}

// Loads one lane's 8 FP16 Q elements for a D=256 head, applies scaled H32 rotation,
// and returns the lane's INT4 zero-point bias (-7.5 * sum(q_reg)).
__device__ __forceinline__ float load_rotated_q_d256_int4(
    const fp16* __restrict__ q_head_ptr,
    int lane,
    float (&q_reg)[8]
) {
    constexpr float scale = 0.0625f; // exact 1 / sqrt(256)
    const uint4 q_raw = reinterpret_cast<const uint4*>(q_head_ptr)[lane];
    const __half2* q_h2 = reinterpret_cast<const __half2*>(&q_raw);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __half22float2(q_h2[k]);
        q_reg[2 * k] = f.x;
        q_reg[2 * k + 1] = f.y;
    }
    hadamard32_8x4(q_reg, lane, scale * INV_SQRT32);
    float q_sum_lane = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        q_sum_lane += q_reg[k];
    }
    return -7.5f * q_sum_lane;
}

// Vectorized GQA-8 Split-K paged attention over Group-32 INT4 KV for head_dim == 256.
// Supports both dense and QSA sparse attention; graph-safe (reads context_lens/sel_counts on device).
// When Tiered == true, resolves virt_to_gpu[virt_sub] per sub-slot (layout [slot, NKV, slot_tokens]):
// hot sub-slots stream via cp.async from GPU HBM (`k_cache`/`v_cache`); cold sub-slots fall back
// seamlessly to mapped host loads.
// Grid: (T, num_heads / 8, partitions), Block: 256.
template<bool Sparse, bool Split, bool Tiered = false, int SubPerBlock = 0>
__global__ void paged_attention_d256_gqa8_int4_kernel(
    const fp16* __restrict__ q_buf,
    const QuantTileD256* __restrict__ k_cache,
    const QuantTileD256* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    fp16* __restrict__ attn_out,
    Partial256* __restrict__ partials,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq, int cr, int block_topk,
    const QuantTileD256* __restrict__ host_k_cache = nullptr,
    const QuantTileD256* __restrict__ host_v_cache = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
    const int t = blockIdx.x;
    const int grp = blockIdx.y;
    const int part = Split ? static_cast<int>(blockIdx.z) : 0;
    const int partitions = Split ? static_cast<int>(gridDim.z) : 1;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int group_idx = lane >> 2;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    const int q_end = static_cast<int>(query_starts[s + 1]);
    const int ctx_len = static_cast<int>(context_lens[s]);
    const int attend_len = ctx_len - (q_end - 1 - t);

    const int head = grp * 8 + wid;
    const int gqa_ratio = num_heads / num_kv_heads;
    const int kv_head = (grp * 8) / gqa_ratio;

    bool use_sparse = false;
    int start = 0;
    int b_start = 0;
    int tok_count = 0;
    int tail_start = 0;
    int total_part_toks = 0;

    if (attend_len <= 0) {
        if (part > 0) return;
    } else if constexpr (Sparse) {
        int n_sel = sel_counts[t];
        if (n_sel < 0) {
            int chunk = dense_chunk_size(attend_len, partitions);
            int active_parts = (attend_len + chunk - 1) / chunk;
            if (part >= active_parts) return;
            start = part * chunk;
            total_part_toks = min(chunk, attend_len - start);
        } else {
            use_sparse = true;
            int blk_chunk = sparse_block_chunk(n_sel, partitions);
            int active_parts = max(1, (n_sel + blk_chunk - 1) / blk_chunk);
            if (part >= active_parts) return;
            b_start = part * blk_chunk;
            int b_end = min(b_start + blk_chunk, n_sel);
            tok_count = (b_end > b_start) ? ((b_end - b_start) * cr) : 0;
            tail_start = (attend_len / cr) * cr;
            int tail_len = (part == active_parts - 1) ? (attend_len - tail_start) : 0;
            total_part_toks = tok_count + tail_len;
        }
    } else {
        int chunk = dense_chunk_size(attend_len, partitions);
        int active_parts = (attend_len + chunk - 1) / chunk;
        if (part >= active_parts) return;
        start = part * chunk;
        total_part_toks = min(chunk, attend_len - start);
    }

    float q_reg[8];
    const float q_bias_lane = load_rotated_q_d256_int4(
        q_buf + (static_cast<size_t>(t) * num_heads + head) * HEAD_DIM, lane, q_reg);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int32_t* sb = use_sparse ? (sel_blocks + static_cast<size_t>(t) * block_topk) : nullptr;

    __shared__ QuantTileD256 smem_k[2][8];
    __shared__ QuantTileD256 smem_v[2][8];

    auto load_tile = [&](int tile_idx, int buf) {
        int local_i = tile_idx * 8 + wid;
        if (local_i < total_part_toks) {
            int kv_pos;
            if (use_sparse) {
                if (local_i < tok_count) {
                    int b = (cr == 4) ? (b_start + (local_i >> 2)) : (b_start + local_i / cr);
                    int off = (cr == 4) ? (local_i & 3) : (local_i % cr);
                    kv_pos = sb[b] * cr + off;
                } else {
                    kv_pos = tail_start + (local_i - tok_count);
                }
            } else {
                kv_pos = start + local_i;
            }
            if constexpr (!Tiered) {
                int phys_blk = (block_size == 16) ? seq_blocks[kv_pos >> 4] : seq_blocks[kv_pos / block_size];
                int blk_off = (block_size == 16) ? (kv_pos & 15) : (kv_pos % block_size);
                size_t kv_tile = (static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off;
                if (lane < 9) {
                    cp_async_cg(reinterpret_cast<uint4*>(&smem_k[buf][wid]) + lane,
                                reinterpret_cast<const uint4*>(k_cache + kv_tile) + lane);
                } else if (lane >= 16 && lane < 25) {
                    int v_lane = lane - 16;
                    cp_async_cg(reinterpret_cast<uint4*>(&smem_v[buf][wid]) + v_lane,
                                reinterpret_cast<const uint4*>(v_cache + kv_tile) + v_lane);
                }
            } else {
                int virt_sub, in_sub, eff_st;
                resolve_tiered_subslot<SubPerBlock>(
                    seq_blocks, kv_pos, block_size, slot_tokens, virt_sub, in_sub, eff_st);
                const int32_t gpu_slot = virt_to_gpu[virt_sub];
                if (gpu_slot >= 0) {
                    size_t kv_tile = tiered_tile_index(gpu_slot, kv_head, in_sub, num_kv_heads, eff_st);
                    if (lane < 9) {
                        cp_async_cg(reinterpret_cast<uint4*>(&smem_k[buf][wid]) + lane,
                                    reinterpret_cast<const uint4*>(k_cache + kv_tile) + lane);
                    } else if (lane >= 16 && lane < 25) {
                        int v_lane = lane - 16;
                        cp_async_cg(reinterpret_cast<uint4*>(&smem_v[buf][wid]) + v_lane,
                                    reinterpret_cast<const uint4*>(v_cache + kv_tile) + v_lane);
                    }
                } else {
                    size_t kv_tile = tiered_tile_index(virt_sub, kv_head, in_sub, num_kv_heads, eff_st);
                    if (lane < 9) {
                        reinterpret_cast<uint4*>(&smem_k[buf][wid])[lane] =
                            reinterpret_cast<const uint4*>(host_k_cache + kv_tile)[lane];
                    } else if (lane >= 16 && lane < 25) {
                        int v_lane = lane - 16;
                        reinterpret_cast<uint4*>(&smem_v[buf][wid])[v_lane] =
                            reinterpret_cast<const uint4*>(host_v_cache + kv_tile)[v_lane];
                    }
                }
            }
        }
        cp_async_commit();
    };

    const int num_tiles = (total_part_toks + 7) >> 3;
    if (num_tiles > 0) {
        load_tile(0, 0);
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        int cur = tile & 1;
        if (tile + 1 < num_tiles) {
            load_tile(tile + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        int valid = min(8, total_part_toks - tile * 8);
        auto attend_smem = [&](int i) {
            uint32_t k_word = smem_k[cur][i].packed[lane];
            float k_step = __half2float(smem_k[cur][i].scales[group_idx]) * 0.125f;
            float dot_q = q_bias_lane;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float qv = static_cast<float>((k_word >> (k * 4)) & 0xFu);
                dot_q = fmaf(q_reg[k], qv, dot_q);
            }
            float score = warp_sum(dot_q * k_step);
            float m_new = fmaxf(m_max, score);
            float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
            float p = expf(score - m_new);
            l_sum = l_sum * alpha + p;
            m_max = m_new;

            uint32_t v_word = smem_v[cur][i].packed[lane];
            float v_step = __half2float(smem_v[cur][i].scales[group_idx]) * 0.125f;
            float p_scale = p * v_step;
            float p_off = -7.5f * p_scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float vv = static_cast<float>((v_word >> (k * 4)) & 0xFu);
                acc[k] = fmaf(acc[k], alpha, fmaf(p_scale, vv, p_off));
            }
        };
        if (valid == 8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) attend_smem(i);
        } else {
            for (int i = 0; i < valid; ++i) attend_smem(i);
        }
        if (tile + 2 < num_tiles) {
            __syncthreads();
        }
    }

    if constexpr (Split) {
        Partial256& dst = partials[(static_cast<size_t>(t) * num_heads + head) * partitions + part];
        float4* dst4 = reinterpret_cast<float4*>(dst.values + lane * 8);
        dst4[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        dst4[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        if (lane == 0) {
            dst.maximum = m_max;
            dst.sum = l_sum;
        }
        return;
    }

    fp16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * HEAD_DIM;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    hadamard32_8x4(acc, lane, inv_l * INV_SQRT32);
    alignas(16) __half2 out_h2[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_h2[k] = __floats2half2_rn(clamp_fp16(acc[2 * k]), clamp_fp16(acc[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out_ptr)[lane] = *reinterpret_cast<const uint4*>(out_h2);
}

// Warp-per-head fallback for head_dim == 256 when GQA ratio is not a multiple of 8.
// Grid: (T, num_heads), Block: 32.
template<bool Sparse, bool Tiered = false, int SubPerBlock = 0>
__global__ void paged_attention_d256_generic_int4_kernel(
    const fp16* __restrict__ q_buf,
    const QuantTileD256* __restrict__ k_cache,
    const QuantTileD256* __restrict__ v_cache,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    fp16* __restrict__ attn_out,
    int num_seqs, int num_heads, int num_kv_heads,
    int block_size, int max_blocks_per_seq, int cr, int block_topk,
    const QuantTileD256* __restrict__ host_k_cache = nullptr,
    const QuantTileD256* __restrict__ host_v_cache = nullptr,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    int slot_tokens = 0
) {
    const int t = blockIdx.x;
    const int head = blockIdx.y;
    const int lane = threadIdx.x;
    const int group_idx = lane >> 2;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    const int q_end = static_cast<int>(query_starts[s + 1]);
    const int ctx_len = static_cast<int>(context_lens[s]);
    const int attend_len = ctx_len - (q_end - 1 - t);

    const int gqa_ratio = num_heads / num_kv_heads;
    const int kv_head = head / gqa_ratio;

    float q_reg[8];
    const float q_bias_lane = load_rotated_q_d256_int4(
        q_buf + (static_cast<size_t>(t) * num_heads + head) * HEAD_DIM, lane, q_reg);

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int32_t* seq_blocks = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;

    auto attend_tile = [&](const QuantTileD256* k_src, const QuantTileD256* v_src, size_t kv_tile) {
        uint32_t k_word = k_src[kv_tile].packed[lane];
        float k_step = __half2float(k_src[kv_tile].scales[group_idx]) * 0.125f;
        float dot_q = q_bias_lane;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float qv = static_cast<float>((k_word >> (k * 4)) & 0xFu);
            dot_q = fmaf(q_reg[k], qv, dot_q);
        }
        float score = warp_sum(dot_q * k_step);
        float m_new = fmaxf(m_max, score);
        float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        float p = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        uint32_t v_word = v_src[kv_tile].packed[lane];
        float v_step = __half2float(v_src[kv_tile].scales[group_idx]) * 0.125f;
        float p_scale = p * v_step;
        float p_off = -7.5f * p_scale;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float vv = static_cast<float>((v_word >> (k * 4)) & 0xFu);
            acc[k] = fmaf(acc[k], alpha, fmaf(p_scale, vv, p_off));
        }
    };

    auto attend_pos = [&](int kv_pos) {
        if constexpr (!Tiered) {
            int phys_blk = seq_blocks[kv_pos / block_size];
            int blk_off = kv_pos % block_size;
            size_t kv_tile = (static_cast<size_t>(phys_blk) * num_kv_heads + kv_head) * block_size + blk_off;
            attend_tile(k_cache, v_cache, kv_tile);
        } else {
            int virt_sub, in_sub, eff_st;
            resolve_tiered_subslot<SubPerBlock>(
                seq_blocks, kv_pos, block_size, slot_tokens, virt_sub, in_sub, eff_st);
            const int32_t gpu_slot = virt_to_gpu[virt_sub];
            const QuantTileD256* k_src = (gpu_slot >= 0) ? k_cache : host_k_cache;
            const QuantTileD256* v_src = (gpu_slot >= 0) ? v_cache : host_v_cache;
            const int32_t resolved = (gpu_slot >= 0) ? gpu_slot : virt_sub;
            attend_tile(k_src, v_src, tiered_tile_index(resolved, kv_head, in_sub, num_kv_heads, eff_st));
        }
    };

    if (attend_len > 0) {
        if constexpr (Sparse) {
            int n_sel = sel_counts[t];
            if (n_sel < 0) {
                for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) attend_pos(kv_pos);
            } else {
                const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
                if constexpr (Tiered) {
                    const int eff_st_hint = (SubPerBlock == 4)
                        ? ((block_size == 16) ? 4 : (block_size >> 2))
                        : ((SubPerBlock == 1) ? block_size : ((slot_tokens > 0) ? slot_tokens : block_size));
                    if (eff_st_hint == cr) {
                        // 1:1 pool-to-sub-slot fast path: single virt_to_gpu lookup per selected pool!
                        const int spb = block_size / cr;
                        for (int i = 0; i < n_sel; ++i) {
                            const int p = sb[i];
                            const int phys_blk = (block_size == 16 && cr == 4)
                                ? seq_blocks[p >> 2]
                                : seq_blocks[p / spb];
                            const int sub_off = (block_size == 16 && cr == 4)
                                ? (p & 3)
                                : (p % spb);
                            const int virt_sub = (block_size == 16 && cr == 4)
                                ? ((phys_blk << 2) | sub_off)
                                : (phys_blk * spb + sub_off);
                            const int32_t gpu_slot = virt_to_gpu[virt_sub];
                            const QuantTileD256* k_src = (gpu_slot >= 0) ? k_cache : host_k_cache;
                            const QuantTileD256* v_src = (gpu_slot >= 0) ? v_cache : host_v_cache;
                            const int32_t resolved = (gpu_slot >= 0) ? gpu_slot : virt_sub;
                            const size_t base_tile = tiered_tile_index(resolved, kv_head, 0, num_kv_heads, cr);
                            for (int off = 0; off < cr; ++off) {
                                attend_tile(k_src, v_src, base_tile + static_cast<size_t>(off));
                            }
                        }
                    } else {
                        for (int i = 0; i < n_sel; ++i) {
                            int base = sb[i] * cr;
                            for (int off = 0; off < cr; ++off) attend_pos(base + off);
                        }
                    }
                } else {
                    for (int i = 0; i < n_sel; ++i) {
                        int base = sb[i] * cr;
                        for (int off = 0; off < cr; ++off) attend_pos(base + off);
                    }
                }
                int tail_start = (attend_len / cr) * cr;
                for (int kv_pos = tail_start; kv_pos < attend_len; ++kv_pos) attend_pos(kv_pos);
            }
        } else {
            for (int kv_pos = 0; kv_pos < attend_len; ++kv_pos) attend_pos(kv_pos);
        }
    }

    fp16* out_ptr = attn_out + (static_cast<size_t>(t) * num_heads + head) * HEAD_DIM;
    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    hadamard32_8x4(acc, lane, inv_l * INV_SQRT32);
    alignas(16) __half2 out_h2[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out_h2[k] = __floats2half2_rn(clamp_fp16(acc[2 * k]), clamp_fp16(acc[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out_ptr)[lane] = *reinterpret_cast<const uint4*>(out_h2);
}

// Merges up to 64 Split-K Partial256 blocks per (token, head) in FP32.
// Shared by FP16 and INT4 D256 GQA-8 attention paths. When Int4KV=true, partials store
// outputs in H32-rotated space and one inverse H32 is applied after merging.
// Grid: (num_heads, T), Block: 256.
template<bool Sparse, bool Int4KV = false>
__global__ void merge_d256_kernel(
    const Partial256* __restrict__ partials,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ sel_counts,
    fp16* __restrict__ attn_out,
    int num_seqs, int partitions
) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    const int q_end = static_cast<int>(query_starts[s + 1]);
    const int attend_len = static_cast<int>(context_lens[s]) - (q_end - 1 - t);

    int count = 0;
    if (attend_len > 0) {
        if constexpr (Sparse) {
            int n_sel = sel_counts[t];
            if (n_sel < 0) {
                int chunk = dense_chunk_size(attend_len, partitions);
                count = (attend_len + chunk - 1) / chunk;
            } else {
                int blk_chunk = sparse_block_chunk(n_sel, partitions);
                count = max(1, (n_sel + blk_chunk - 1) / blk_chunk);
            }
        } else {
            int chunk = dense_chunk_size(attend_len, partitions);
            count = (attend_len + chunk - 1) / chunk;
        }
    }

    const size_t row_idx = static_cast<size_t>(t) * gridDim.x + head;
    if (count <= 0) {
        attn_out[row_idx * HEAD_DIM + tid] = __float2half(0.0f);
        return;
    }

    const Partial256* blocks = partials + row_idx * partitions;
    __shared__ float weights[64];
    __shared__ float denominator;

    if (tid < 32) {
        float m0 = (tid < count) ? blocks[tid].maximum : -INFINITY;
        float m1 = (tid + 32 < count) ? blocks[tid + 32].maximum : -INFINITY;
        float s0 = (tid < count) ? blocks[tid].sum : 0.0f;
        float s1 = (tid + 32 < count) ? blocks[tid + 32].sum : 0.0f;

        float maximum = fmaxf(m0, m1);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        }

        float w0 = (tid < count && s0 > 0.0f) ? expf(m0 - maximum) : 0.0f;
        float w1 = (tid + 32 < count && s1 > 0.0f) ? expf(m1 - maximum) : 0.0f;
        weights[tid] = w0;
        weights[tid + 32] = w1;
        float sum = warp_sum(w0 * s0 + w1 * s1);
        if (tid == 0) denominator = sum;
    }
    __syncthreads();

    float value = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < count; ++i) {
        value += weights[i] * blocks[i].values[tid];
    }
    float inv_denom = (denominator > 0.0f) ? (1.0f / denominator) : 0.0f;
    float out_val = value * inv_denom;
    if constexpr (Int4KV) {
        out_val = clamp_fp16(hadamard32_warp(out_val, tid & 31));
    }
    attn_out[row_idx * HEAD_DIM + tid] = __float2half(out_val);
}

} // namespace qwen4_kv
