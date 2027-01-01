#pragma once

#include "gpu_compat.cuh"
#include "qwen4_mma.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sparse_index {

using fp16 = __half;

// ============================================================================
// Phase 0: Model-Agnostic KV Plane Spec & Layer Topology Descriptor
// ============================================================================

struct KvPlaneSpec {
    void* base = nullptr;
    uint32_t page_bytes = 0;
    bool gpu_resident = true; // false for host-backed tiered KV planes
};

// Lightweight POD describing per-layer KV dependency and automatic prefetch trigger
// layers for any dense or hybrid recurrent/attention architecture.
struct LayerTopologyDesc {
    static constexpr int MAX_LAYERS = 256;

    int num_layers = 0;
    int num_kv_layers = 0;
    uint32_t residual_bytes_per_token = 0;
    uint8_t needs_kv[MAX_LAYERS] = {};
    int16_t kv_layer_of[MAX_LAYERS] = {};            // -1 if !needs_kv[l]
    int16_t layer_of_kv[MAX_LAYERS] = {};            // model layer l for kv_layer_idx
    // Start of contiguous !needs_kv run immediately preceding each needs_kv layer;
    // equals layer_of_kv[k] if no preceding non-KV layers exist.
    int16_t prefetch_trigger_layer[MAX_LAYERS] = {};

    static inline LayerTopologyDesc from_flags(
        const uint8_t* flags,
        int n_layers,
        uint32_t residual_bytes
    ) {
        if (n_layers < 0 || n_layers > MAX_LAYERS) {
            throw std::runtime_error("LayerTopologyDesc: num_layers out of range");
        }
        if (n_layers > 0 && !flags) {
            throw std::runtime_error("LayerTopologyDesc: null needs_kv flags");
        }
        LayerTopologyDesc desc{};
        desc.num_layers = n_layers;
        desc.residual_bytes_per_token = residual_bytes;
        for (int i = 0; i < MAX_LAYERS; ++i) {
            desc.kv_layer_of[i] = -1;
            desc.layer_of_kv[i] = -1;
            desc.prefetch_trigger_layer[i] = -1;
        }
        int run_start = 0;
        for (int l = 0; l < n_layers; ++l) {
            const uint8_t need = flags[l] ? 1u : 0u;
            desc.needs_kv[l] = need;
            if (need) {
                const int k = desc.num_kv_layers++;
                desc.kv_layer_of[l] = static_cast<int16_t>(k);
                desc.layer_of_kv[k] = static_cast<int16_t>(l);
                desc.prefetch_trigger_layer[k] = static_cast<int16_t>(run_start);
                run_start = l + 1;
            }
        }
        return desc;
    }

    static inline LayerTopologyDesc from_mask(
        uint64_t kv_mask,
        int n_layers,
        uint32_t residual_bytes
    ) {
        if (n_layers < 0 || n_layers > 64) {
            throw std::runtime_error("LayerTopologyDesc::from_mask supports at most 64 layers");
        }
        uint8_t flags[64] = {};
        for (int l = 0; l < n_layers; ++l) {
            flags[l] = static_cast<uint8_t>((kv_mask >> l) & 1ULL);
        }
        return from_flags(flags, n_layers, residual_bytes);
    }
};

// ============================================================================
// Phase 1: Generalized 8-bit FP8 E4M3 Sparse Index Store (uint8_t + FP16 scales)
//
// Exploits ReLU positive homogeneity:
//   sum_h ReLU(q_h . (s_b * k_b)) = s_b * sum_h ReLU(q_h . k_b)   for s_b >= 0
// so inner dot products and Tensor Core MMAs need ZERO per-element scale
// multiplication — multiply by s_b * rsqrt(DK) once after ReLU head folding.
// FP8 E4M3's 4-bit exponent preserves full mantissa precision on normal channels
// even under 50x-200x RMSNorm channel outliers, while per-pool FP16 scale prevents
// overflow for arbitrary weight magnitudes.
// ============================================================================

inline void check_sparse_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

struct SparseIndexView {
    uint8_t* data = nullptr;  // [num_pools, dk] FP8 E4M3 bytes, 16-byte aligned rows
    fp16* scales = nullptr;   // [num_pools], non-negative FP16 per-pool absmax/448 scale
    size_t num_pools = 0;
    int dk = 0;

    __host__ __device__ __forceinline__ bool valid() const {
        return data != nullptr && scales != nullptr && num_pools > 0 && dk > 0;
    }
};

struct SparseIndexStore {
    uint8_t* data = nullptr;
    fp16* scales = nullptr;
    size_t num_pools = 0;
    int dk = 0;
    size_t data_bytes = 0;
    size_t scales_bytes = 0;

    SparseIndexStore() = default;
    ~SparseIndexStore() { reset(); }
    SparseIndexStore(const SparseIndexStore&) = delete;
    SparseIndexStore& operator=(const SparseIndexStore&) = delete;

    SparseIndexStore(SparseIndexStore&& o) noexcept
        : data(o.data), scales(o.scales), num_pools(o.num_pools), dk(o.dk),
          data_bytes(o.data_bytes), scales_bytes(o.scales_bytes) {
        o.data = nullptr;
        o.scales = nullptr;
        o.num_pools = 0;
        o.dk = 0;
        o.data_bytes = 0;
        o.scales_bytes = 0;
    }

    SparseIndexStore& operator=(SparseIndexStore&& o) noexcept {
        if (this != &o) {
            reset();
            data = o.data;
            scales = o.scales;
            num_pools = o.num_pools;
            dk = o.dk;
            data_bytes = o.data_bytes;
            scales_bytes = o.scales_bytes;
            o.data = nullptr;
            o.scales = nullptr;
            o.num_pools = 0;
            o.dk = 0;
            o.data_bytes = 0;
            o.scales_bytes = 0;
        }
        return *this;
    }

    void reset() {
        if (data) { cudaFree(data); data = nullptr; }
        if (scales) { cudaFree(scales); scales = nullptr; }
        num_pools = 0;
        dk = 0;
        data_bytes = 0;
        scales_bytes = 0;
    }

    void alloc(size_t n_pools, int head_dim) {
        reset();
        if (n_pools == 0 || head_dim <= 0 || (head_dim % 16) != 0) {
            throw std::runtime_error("SparseIndexStore: invalid geometry (require n_pools > 0 and 16-byte aligned dk)");
        }
        const size_t d_bytes = n_pools * static_cast<size_t>(head_dim) * sizeof(uint8_t);
        const size_t s_bytes = n_pools * sizeof(fp16);
        check_sparse_cuda(cudaMalloc(&data, d_bytes), "alloc SparseIndexStore data");
        cudaError_t err = cudaMalloc(&scales, s_bytes);
        if (err != cudaSuccess) {
            cudaFree(data);
            data = nullptr;
            check_sparse_cuda(err, "alloc SparseIndexStore scales");
        }
        num_pools = n_pools;
        dk = head_dim;
        data_bytes = d_bytes;
        scales_bytes = s_bytes;
    }

    bool valid() const { return data != nullptr && scales != nullptr && num_pools > 0 && dk > 0; }
    size_t total_bytes() const { return data_bytes + scales_bytes; }

    SparseIndexView view() const {
        return SparseIndexView{data, scales, num_pools, dk};
    }

    static constexpr uint32_t data_page_bytes(uint32_t pools_per_blk, uint32_t head_dim) {
        return pools_per_blk * head_dim * static_cast<uint32_t>(sizeof(uint8_t));
    }

    static constexpr uint32_t scales_page_bytes(uint32_t pools_per_blk) {
        return pools_per_blk * static_cast<uint32_t>(sizeof(fp16));
    }

    void append_planes(std::vector<KvPlaneSpec>& out, uint32_t pools_per_blk) const {
        if (!valid() || pools_per_blk == 0) return;
        out.push_back(KvPlaneSpec{data, data_page_bytes(pools_per_blk, static_cast<uint32_t>(dk)), true});
        out.push_back(KvPlaneSpec{scales, scales_page_bytes(pools_per_blk), true});
    }
};

// ============================================================================
// Device Helpers: Fast FP8 E4M3x4 -> (half2, half2) & Top-K Selection
// ============================================================================

// Unpacks 4 FP8 E4M3 bytes packed in `w` into two FP16x2 registers:
//   h_lo = half2(e4m3(b0), e4m3(b1))
//   h_hi = half2(e4m3(b2), e4m3(b3))
// On sm_89+, lowers directly to two hardware `cvt.rn.f16x2.e4m3x2` instructions.
__device__ __forceinline__ void unpack_fp8x4_to_f16x2(uint32_t w, uint32_t& h_lo, uint32_t& h_hi) {
    const __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w & 0xFFFFu), __NV_E4M3);
    const __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w >> 16), __NV_E4M3);
    h_lo = *reinterpret_cast<const uint32_t*>(&r0);
    h_hi = *reinterpret_cast<const uint32_t*>(&r1);
}

// One 256-thread block. Emit scores above the cutoff first, then ties.
// Within each group keep ascending IDs. The caller provides 0 < k < count.
template<class Key, class Index>
__device__ __forceinline__ void select_topk(
    const Key* scores, int nb_q, Index* dst, int block_topk
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t prefix;
    __shared__ int remaining;
    __shared__ int warp_cnts[8];
    __shared__ int warp_offs[8];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (tid == 0) {
        prefix = 0u;
        remaining = block_topk;
    }
    __syncthreads();

    constexpr int batch = 8;
    for (int pass = 0; pass < int(sizeof(Key)); ++pass) {
        int shift = (int(sizeof(Key)) - 1 - pass) * 8;
        uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
        uint32_t cur_prefix = prefix;
        int rem = remaining;
        hist[tid] = 0u;
        __syncthreads();

        // Only the most significant byte usually has enough collisions to group warp votes.
        for (int base = 0; base < nb_q; base += batch * 256) {
            uint32_t values[batch];
            #pragma unroll
            for (int i = 0; i < batch; ++i) {
                const int b = base + i * 256 + tid;
                values[i] = b < nb_q ? scores[b] : 0u;
            }
            #pragma unroll
            for (int i = 0; i < batch; ++i) {
                const uint32_t v = values[i];
                const bool match = base + i * 256 + tid < nb_q && (v & mask) == cur_prefix;
                const uint32_t key = (v >> shift) & 255u;
                if (pass == 0) {
                    const uint32_t peers = __match_any_sync(0xffffffff, match ? key : 256u);
                    if (match && lane == __ffs(peers) - 1) atomicAdd(&hist[key], uint32_t(__popc(peers)));
                } else if (match) {
                    atomicAdd(&hist[key], 1u);
                }
            }
        }
        __syncthreads();

        // Parallel 256-thread descending prefix scan over hist[255..0].
        int my_cnt = static_cast<int>(hist[255 - tid]);
        int w_incl = my_cnt;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xffffffff, w_incl, off);
            if (lane >= off) w_incl += up;
        }
        if (lane == 31) warp_cnts[wid] = w_incl;
        __syncthreads();
        if (wid == 0) {
            int c = (lane < 8) ? warp_cnts[lane] : 0;
            int pref = c;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int up = __shfl_up_sync(0xffffffff, pref, off);
                if (lane >= off) pref += up;
            }
            if (lane < 8) warp_offs[lane] = pref - c;
        }
        __syncthreads();
        int incl = w_incl + warp_offs[wid];
        int excl = incl - my_cnt;
        if (excl < rem && incl >= rem) {
            prefix = cur_prefix | (static_cast<uint32_t>(255 - tid) << shift);
            remaining = rem - excl;
        }
        __syncthreads();
    }

    uint32_t thresh = prefix;
    // Each warp owns a contiguous slice. Order first by score class, then pool ID.
    const uint32_t n = nb_q;
    const uint32_t tiles = (n + 31u) / 32;
    const uint32_t first = ((tiles * wid) / 8) * 32;
    const uint32_t end = min(n, ((tiles * (wid + 1)) / 8) * 32);
    int higher = 0, equal = 0;
    auto scan = [&](bool write) {
        const uint32_t lower_lanes = (1u << lane) - 1u;
        for (uint32_t base = first; base < end; base += 32 * batch) {
            uint32_t values[batch];
            #pragma unroll
            for (int i = 0; i < batch; ++i) {
                const uint32_t b = base + i * 32 + lane;
                values[i] = b < end ? scores[b] : 0u;
            }
            #pragma unroll
            for (int i = 0; i < batch; ++i) {
                const uint32_t b = base + i * 32 + lane;
                const bool above = b < end && values[i] > thresh;
                const bool tied = b < end && values[i] == thresh;
                const uint32_t gt = __ballot_sync(0xffffffff, above);
                const uint32_t eq = __ballot_sync(0xffffffff, tied);
                if (write && above) dst[higher + __popc(gt & lower_lanes)] = b;
                if (write && tied) {
                    const int rank = equal + __popc(eq & lower_lanes);
                    if (rank < block_topk) dst[rank] = b;
                }
                higher += __popc(gt);
                equal += __popc(eq);
            }
        }
    };
    scan(false);
    if (lane == 0) {
        warp_cnts[wid] = higher;
        warp_offs[wid] = equal;
    }
    __syncthreads();
    // The final radix pass leaves the number of threshold ties still needed.
    higher = 0;
    equal = block_topk - remaining;
    #pragma unroll
    for (int w = 0; w < 7; ++w) {
        if (w < wid) {
            higher += warp_cnts[w];
            equal += warp_offs[w];
        }
    }
    scan(true);
}

// Dynamic QSA score chunking: keep non-tiered paths identical (256), cap tiered >256K to 64
// so score_scratch stays <= 64 MiB at 1M context (262,144 pools).
constexpr int QSA_CHUNK_TOKENS_DEFAULT = 256;
constexpr int QSA_CHUNK_TOKENS_TIERED_LONG = 64;

inline int qsa_chunk_tokens(bool tiered_active, size_t max_pools) {
    return (tiered_active && max_pools > 65536) ? QSA_CHUNK_TOKENS_TIERED_LONG : QSA_CHUNK_TOKENS_DEFAULT;
}

// ============================================================================
// QSA Scoring & Selection Kernels (8-bit int8 + FP16 scales)
// ============================================================================

// Fast Path 1: Multi-sequence Tensor Core QSA pool scoring for DK=128, H_idx=4.
// Grid: (splits, ceil(ct / 16)), Block: 128 (4 warps, 4 tokens/warp = one m16n8k16 M-tile).
// Streams 32-pool int8 K tiles via double-buffered cp.async into 8 KiB XOR-swizzled smem
// (half the bytes of FP16!), loads all 32 pools with a single ldmatrix_x4 per k-chunk,
// unpacks int8 -> half2 in registers with zero shuffles, and multiplies by pooled_k_scales
// once inside fold_4heads after ReLU head folding.
// Graph-safe: reads query_starts and context_lens on device.
template <bool WithCacheBonus = false>
__global__ void qsa_score_pools_d128_h4_mma_kernel(
    const fp16* __restrict__ idx_q,             // [T, 4, 128]
    const uint8_t* __restrict__ pooled_k_data,  // [num_blocks * pools_per_blk, 128] FP8 E4M3
    const fp16* __restrict__ pooled_k_scales,   // [num_blocks * pools_per_blk]
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    uint32_t* __restrict__ score_scratch,      // [ct, max_pools]
    int t_offset, int ct, int num_seqs, int max_blocks_per_seq, int max_pools,
    int block_size, int cr, int block_topk,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    const float* __restrict__ cache_bonus = nullptr,
    int sub_per_block = 1,
    int slot_tokens = 16
) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    constexpr int BM = 16;
    constexpr int BN = 32;

    const int split = blockIdx.x;
    const int lt_blk = blockIdx.y * BM;
    if (lt_blk >= ct) return;

    const int valid_m = min(BM, ct - lt_blk);
    const int t_blk_lo = t_offset + lt_blk;
    const int t_blk_hi = t_blk_lo + valid_m - 1;

    int s_first = 0;
    while (s_first + 1 < num_seqs && static_cast<int>(query_starts[s_first + 1]) <= t_blk_lo) ++s_first;
    int s_last = s_first;
    while (s_last + 1 < num_seqs && static_cast<int>(query_starts[s_last + 1]) <= t_blk_hi) ++s_last;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int head = g & 3;
    const int lt0 = lt_blk + wid * 4 + (g >> 2);
    const int lt1 = lt0 + 2;

    // 8 KiB FP8 K staging (2 stages x 32 pools x 8 uint4s) + 128 B FP16 scales (+ 64 B hot flags if WithCacheBonus).
    __shared__ uint4 smem_k[2][BN][8];
    __shared__ fp16 smem_s[2][BN];
    __shared__ uint8_t smem_hot[WithCacheBonus ? 2 : 1][WithCacheBonus ? BN : 1];
    const int pools_per_blk = block_size / cr;
    const int cp_row0 = tid >> 3; // 0..15 (16 rows per cp.async pass)
    const int cp_col = tid & 7;   // 0..7  (8 uint4 = 128 bytes per pool)

    const int li = lane & 7;
    const bool fold4_high = (head & 1) != 0;
    const bool fold8_high = (head & 2) != 0;
    const int my_b_off = head * 8 + 2 * tg;
    const bool row_aligned = ((max_pools & 1) == 0) &&
                             ((reinterpret_cast<uintptr_t>(score_scratch) & 7u) == 0u);
    constexpr float scale = 0.08838834764831845f; // rsqrtf(128.0f)
    float bonus = 0.0f;
    if constexpr (WithCacheBonus) {
        bonus = (cache_bonus != nullptr) ? *cache_bonus : 0.0f;
    }

    bool used_smem = false;
    for (int s = s_first; s <= s_last; ++s) {
        const int q_start = static_cast<int>(query_starts[s]);
        const int q_end = static_cast<int>(query_starts[s + 1]);
        const int ctx_len = static_cast<int>(context_lens[s]);
        const int base_attend = ctx_len - (q_end - 1);

        const int lt_s_lo = max(lt_blk, q_start - t_offset);
        const int lt_s_hi = min(lt_blk + valid_m, q_end - t_offset);
        const int max_attend = base_attend + t_offset + (lt_s_hi - 1);
        if (max_attend <= 0) continue;
        const int nb_max = max_attend / cr;
        if (nb_max <= block_topk) continue;

        const int num_tiles = (nb_max + BN - 1) / BN;
        const int tiles_per_split = (num_tiles + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
        const int tile_start = split * tiles_per_split;
        const int tile_end = min(tile_start + tiles_per_split, num_tiles);
        if (tile_start >= tile_end) continue;

        const int attend0 = base_attend + t_offset + lt0;
        const int attend1 = base_attend + t_offset + lt1;
        const int n0 = (lt0 >= lt_s_lo && lt0 < lt_s_hi && attend0 > 0) ? (attend0 / cr) : 0;
        const int n1 = (lt1 >= lt_s_lo && lt1 < lt_s_hi && attend1 > 0) ? (attend1 / cr) : 0;
        const int nb_lo = (n0 > block_topk) ? n0 : 0;
        const int nb_hi = (n1 > block_topk) ? n1 : 0;

        // Permute Q's 16-element k-slice to contiguous [4*tg..4*tg+3] so it matches
        // direct fp8x4 -> (half2, half2) unpack from ldmatrix_x4 with zero shuffles.
        uint32_t q_reg[8][4] = {};
        auto load_q_half = [&](int lt, int nb, int r_lo, int r_hi) {
            if (!nb) return;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(
                idx_q + (static_cast<size_t>(t_offset + lt) * 4 + head) * 128);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                q_reg[j][r_lo] = p[j * 8 + tg * 2];
                q_reg[j][r_hi] = p[j * 8 + tg * 2 + 1];
            }
        };
        load_q_half(lt0, nb_lo, 0, 2);
        load_q_half(lt1, nb_hi, 1, 3);

        if (used_smem) __syncthreads();
        used_smem = true;

        const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
        auto issue_k_tile = [&](int tile_idx, int stage) {
            const int b_base = tile_idx * BN;
            #pragma unroll
            for (int r = cp_row0; r < BN; r += 16) {
                const int b = b_base + r;
                uint4* dst = &smem_k[stage][r][cp_col ^ (r & 7)];
                if (b < nb_max) {
                    const int phys_blk = (block_size == 16 && cr == 4)
                        ? bt[b >> 2]
                        : bt[b / pools_per_blk];
                    const int pool_off = (block_size == 16 && cr == 4)
                        ? (b & 3)
                        : (b % pools_per_blk);
                    const size_t pool_slot = static_cast<size_t>(phys_blk) * pools_per_blk + pool_off;
                    qwen4::cp_async_cg_16(dst, pooled_k_data + pool_slot * 128 + cp_col * 16);
                } else {
                    qwen4::cp_async_cg_16_zfill(dst, pooled_k_data, 0);
                }
            }
            if (tid < BN) {
                const int b = b_base + tid;
                if (b < nb_max) {
                    const int phys_blk = (block_size == 16 && cr == 4)
                        ? bt[b >> 2]
                        : bt[b / pools_per_blk];
                    const int pool_off = (block_size == 16 && cr == 4)
                        ? (b & 3)
                        : (b % pools_per_blk);
                    const size_t pool_slot = static_cast<size_t>(phys_blk) * pools_per_blk + pool_off;
                    smem_s[stage][tid] = pooled_k_scales[pool_slot];
                    if constexpr (WithCacheBonus) {
                        uint8_t is_hot = 0u;
                        if (bonus > 0.0f && virt_to_gpu != nullptr) {
                            const size_t virt_sub = (slot_tokens == cr)
                                ? pool_slot
                                : (static_cast<size_t>(phys_blk) * static_cast<size_t>(sub_per_block) +
                                   static_cast<size_t>((pool_off * cr) / slot_tokens));
                            is_hot = (virt_to_gpu[virt_sub] >= 0) ? 1u : 0u;
                        }
                        smem_hot[stage][tid] = is_hot;
                    }
                } else {
                    smem_s[stage][tid] = __float2half_rn(0.0f);
                    if constexpr (WithCacheBonus) {
                        smem_hot[stage][tid] = 0u;
                    }
                }
            }
            qwen4::cp_async_commit();
        };

        const int total_tiles = tile_end - tile_start;
        issue_k_tile(tile_start, 0);

        for (int step = 0; step < total_tiles; ++step) {
            const int cur = step & 1;
            qwen4::cp_async_wait<0>();
            __syncthreads();
            if (step + 1 < total_tiles) {
                issue_k_tile(tile_start + step + 1, cur ^ 1);
            }

            float acc[4][4] = {};
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t w0, w1, w2, w3;
                qwen4::ldmatrix_x4(w0, w1, w2, w3, &smem_k[cur][lane][j ^ li]);
                uint32_t b0, b1;
                unpack_fp8x4_to_f16x2(w0, b0, b1);
                qwen4::mma_m16n8k16_f16(
                    acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                    q_reg[j][0], q_reg[j][1], q_reg[j][2], q_reg[j][3], b0, b1);
                unpack_fp8x4_to_f16x2(w1, b0, b1);
                qwen4::mma_m16n8k16_f16(
                    acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                    q_reg[j][0], q_reg[j][1], q_reg[j][2], q_reg[j][3], b0, b1);
                unpack_fp8x4_to_f16x2(w2, b0, b1);
                qwen4::mma_m16n8k16_f16(
                    acc[2][0], acc[2][1], acc[2][2], acc[2][3],
                    q_reg[j][0], q_reg[j][1], q_reg[j][2], q_reg[j][3], b0, b1);
                unpack_fp8x4_to_f16x2(w3, b0, b1);
                qwen4::mma_m16n8k16_f16(
                    acc[3][0], acc[3][1], acc[3][2], acc[3][3],
                    q_reg[j][0], q_reg[j][1], q_reg[j][2], q_reg[j][3], b0, b1);
            }

            const float s_b0 = __half2float(smem_s[cur][my_b_off]);
            const float s_b1 = __half2float(smem_s[cur][my_b_off + 1]);
            float add0 = 0.0f;
            float add1 = 0.0f;
            if constexpr (WithCacheBonus) {
                add0 = smem_hot[cur][my_b_off] ? bonus : 0.0f;
                add1 = smem_hot[cur][my_b_off + 1] ? bonus : 0.0f;
            }

            // Fold the 4 ReLU heads across g%4 lanes so lane head==ni owns pool tile ni,
            // then scale once by pooled_k_scales * rsqrt(128).
            auto fold_4heads = [&](float v0, float v1, float v2, float v3, float k_scale, float add_bonus) {
                v0 = fmaxf(v0, 0.0f);
                v1 = fmaxf(v1, 0.0f);
                v2 = fmaxf(v2, 0.0f);
                v3 = fmaxf(v3, 0.0f);
                float p01 = __shfl_xor_sync(0xffffffffu, fold4_high ? v0 : v1, 4);
                float s01 = (fold4_high ? v1 : v0) + p01;
                float p23 = __shfl_xor_sync(0xffffffffu, fold4_high ? v2 : v3, 4);
                float s23 = (fold4_high ? v3 : v2) + p23;
                float p = __shfl_xor_sync(0xffffffffu, fold8_high ? s01 : s23, 8);
                float tot = (fold8_high ? s23 : s01) + p;
                float sc = tot * (k_scale * scale);
                if constexpr (WithCacheBonus) {
                    sc += add_bonus;
                }
                return (sc <= 0.0f) ? 0u : __float_as_uint(sc);
            };

            const uint32_t u0 = fold_4heads(acc[0][0], acc[1][0], acc[2][0], acc[3][0], s_b0, add0);
            const uint32_t u1 = fold_4heads(acc[0][1], acc[1][1], acc[2][1], acc[3][1], s_b1, add1);
            const uint32_t u2 = fold_4heads(acc[0][2], acc[1][2], acc[2][2], acc[3][2], s_b0, add0);
            const uint32_t u3 = fold_4heads(acc[0][3], acc[1][3], acc[2][3], acc[3][3], s_b1, add1);

            const int b0 = (tile_start + step) * BN + my_b_off;
            const int b1 = b0 + 1;
            auto store_pair = [&](int lt, int nb, uint32_t lo, uint32_t hi) {
                if (b1 < nb) {
                    uint32_t* dst = score_scratch + static_cast<size_t>(lt) * max_pools;
                    if (row_aligned) *reinterpret_cast<uint2*>(dst + b0) = make_uint2(lo, hi);
                    else { dst[b0] = lo; dst[b1] = hi; }
                } else if (b0 < nb) {
                    score_scratch[static_cast<size_t>(lt) * max_pools + b0] = lo;
                }
            };
            store_pair(lt0, nb_lo, u0, u1);
            store_pair(lt1, nb_hi, u2, u3);
        }
    }
#else
    (void)idx_q; (void)pooled_k_data; (void)pooled_k_scales; (void)query_starts;
    (void)context_lens; (void)block_tables; (void)score_scratch; (void)t_offset;
    (void)ct; (void)num_seqs; (void)max_blocks_per_seq; (void)max_pools;
    (void)block_size; (void)cr; (void)block_topk;
    (void)virt_to_gpu; (void)cache_bonus; (void)sub_per_block; (void)slot_tokens;
    __trap();
#endif
}

// Fast Path 2: Parallel coalesced QSA pool scoring for DK=128, H_idx=4 (decode / small batch).
// Grid: (score_splits, chunk_T), Block: 128 (8 half-warps, 1 half-warp per pool).
// Each of 16 half-warp lanes loads 8 FP8 E4M3 bytes via uint2 (8 B instead of 16 B -> 2x HBM reduction).
// Graph-safe: reads sequence context_lens on device and partitions pools across gridDim.x.
template <bool WithCacheBonus = false>
__global__ void qsa_score_pools_d128_h4_kernel(
    const fp16* __restrict__ idx_q,            // [T, 4, 128]
    const uint8_t* __restrict__ pooled_k_data, // [num_blocks * pools_per_blk, 128] FP8 E4M3
    const fp16* __restrict__ pooled_k_scales,  // [num_blocks * pools_per_blk]
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    uint32_t* __restrict__ score_scratch,     // [chunk_T, max_pools]
    int t_offset, int num_seqs, int max_blocks_per_seq, int max_pools,
    int block_size, int cr, int block_topk,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    const float* __restrict__ cache_bonus = nullptr,
    int sub_per_block = 1,
    int slot_tokens = 16
) {
    int split = blockIdx.x;
    int lt = blockIdx.y;
    int t = t_offset + lt;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);
    int nb_q = attend_len / cr;
    if (nb_q <= block_topk) return;

    int pools_per_split = (nb_q + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    int b_start = split * pools_per_split;
    int b_end = min(b_start + pools_per_split, nb_q);
    if (b_start >= b_end) return;

    int sw = tid >> 4;
    int slane = tid & 15;
    unsigned half_mask = (sw & 1) ? 0xffff0000u : 0x0000ffffu;

    const fp16* q_row = idx_q + static_cast<size_t>(t) * 4 * 128;
    float q0[8], q1[8], q2[8], q3[8];
    auto load_q = [&](int h, float dst[8]) {
        const uint4 raw = reinterpret_cast<const uint4*>(q_row + h * 128)[slane];
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(h2[k]);
            dst[2 * k] = f.x;
            dst[2 * k + 1] = f.y;
        }
    };
    load_q(0, q0);
    load_q(1, q1);
    load_q(2, q2);
    load_q(3, q3);

    const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int pools_per_blk = block_size / cr;
    constexpr float scale = 0.08838834764831845f; // rsqrtf(128.0f)
    float bonus = 0.0f;
    if constexpr (WithCacheBonus) {
        bonus = (cache_bonus != nullptr) ? *cache_bonus : 0.0f;
    }
    uint32_t* scores = score_scratch + static_cast<size_t>(lt) * max_pools;

    for (int b = b_start + sw; b < b_end; b += 8) {
        const int phys_blk = (block_size == 16 && cr == 4)
            ? bt[b >> 2]
            : bt[b / pools_per_blk];
        const int pool_off = (block_size == 16 && cr == 4)
            ? (b & 3)
            : (b % pools_per_blk);
        const size_t pool_slot = static_cast<size_t>(phys_blk) * pools_per_blk + pool_off;
        const uint2 kraw = reinterpret_cast<const uint2*>(
            pooled_k_data + pool_slot * 128)[slane];
        // Hoist per-pool scale load ahead of FP8 unpack, 32 FMAs, and warp shuffles
        // so its latency is fully hidden behind compute.
        const float k_scale = (slane == 0) ? __half2float(pooled_k_scales[pool_slot]) : 0.0f;

        uint32_t h0, h1_u, h2_u, h3_u;
        unpack_fp8x4_to_f16x2(kraw.x, h0, h1_u);
        unpack_fp8x4_to_f16x2(kraw.y, h2_u, h3_u);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1_u));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3_u));
        float kf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            d0 = fmaf(q0[k], kf[k], d0);
            d1 = fmaf(q1[k], kf[k], d1);
            d2 = fmaf(q2[k], kf[k], d2);
            d3 = fmaf(q3[k], kf[k], d3);
        }
        // Distribute the four reductions across the half-warp. After the
        // first two butterfly steps, lanes 0, 8, 4 and 12 own heads 0..3.
        auto fold = [&](float a, float b, int offset) {
            const bool high = (slane & offset) != 0;
            const float peer = __shfl_xor_sync(half_mask, high ? a : b, offset);
            return (high ? b : a) + peer;
        };
        float h = fold(fold(d0, d1, 8), fold(d2, d3, 8), 4);
        h += __shfl_xor_sync(half_mask, h, 2);
        h += __shfl_xor_sync(half_mask, h, 1);
        h = fmaxf(h, 0.0f);
        const float h1 = __shfl_xor_sync(half_mask, h, 8);
        const float h2 = __shfl_xor_sync(half_mask, h, 4);
        const float h3 = __shfl_xor_sync(half_mask, h, 12);
        if (slane == 0) {
            float total = h + h1 + h2 + h3;
            float sc = total * (k_scale * scale);
            if constexpr (WithCacheBonus) {
                if (bonus > 0.0f && virt_to_gpu != nullptr) {
                    const size_t virt_sub = (slot_tokens == cr)
                        ? pool_slot
                        : (static_cast<size_t>(phys_blk) * static_cast<size_t>(sub_per_block) +
                           static_cast<size_t>((pool_off * cr) / slot_tokens));
                    if (virt_to_gpu[virt_sub] >= 0) {
                        sc += bonus;
                    }
                }
            }
            scores[b] = (sc <= 0.0f) ? 0u : __float_as_uint(sc);
        }
    }
}

// Exact top-block_topk selection over precomputed score_scratch with parallel ordered compaction.
// Grid: chunk_T, Block: 256.
__global__ void qsa_select_topk_kernel(
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const uint32_t* __restrict__ score_scratch, // [chunk_T, max_pools]
    int32_t* __restrict__ sel_blocks,           // [T, block_topk]
    int32_t* __restrict__ sel_counts,           // [T] (-1 = dense fallback)
    int t_offset, int num_seqs, int max_pools, int cr, int block_topk
) {
    int lt = blockIdx.x;
    int t = t_offset + lt;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);
    int nb_q = attend_len / cr;

    if (nb_q <= block_topk) {
        if (tid == 0) sel_counts[t] = -1;
        return;
    }

    const uint32_t* scores = score_scratch + static_cast<size_t>(lt) * max_pools;
    select_topk(scores, nb_q, sel_blocks + static_cast<size_t>(t) * block_topk, block_topk);
    if (tid == 0) sel_counts[t] = block_topk;
}

// Generic fallback: arbitrary DK / H_idx (H_idx * DK <= 1024) reading FP8 E4M3 + FP16 scales.
// Scores all visible complete pools and selects exact top-block_topk pools (score desc, index asc).
// Grid: chunk_T, Block: 256.
template <bool WithCacheBonus = false>
__global__ void qsa_select_blocks_kernel(
    const fp16* __restrict__ idx_q,            // [T, H_idx, DK]
    const uint8_t* __restrict__ pooled_k_data, // [num_blocks * pools_per_blk, DK] FP8 E4M3
    const fp16* __restrict__ pooled_k_scales,  // [num_blocks * pools_per_blk]
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    uint32_t* __restrict__ score_scratch,     // [chunk_T, max_pools]
    int32_t* __restrict__ sel_blocks,         // [T, block_topk]
    int32_t* __restrict__ sel_counts,         // [T] (-1 = dense fallback)
    int t_offset, int num_seqs, int max_blocks_per_seq, int max_pools,
    int block_size, int cr, int H_idx, int DK, int block_topk,
    const int32_t* __restrict__ virt_to_gpu = nullptr,
    const float* __restrict__ cache_bonus = nullptr,
    int sub_per_block = 1,
    int slot_tokens = 16
) {
    int lt = blockIdx.x;
    int t = t_offset + lt;
    int tid = threadIdx.x;

    int s = 0;
    while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
    int q_end = static_cast<int>(query_starts[s + 1]);
    int ctx_len = static_cast<int>(context_lens[s]);
    int attend_len = ctx_len - (q_end - 1 - t);
    int nb_q = attend_len / cr;

    if (nb_q <= block_topk) {
        if (tid == 0) sel_counts[t] = -1;
        return;
    }

    __shared__ float sh_q[8 * 128];
    const fp16* q_row = idx_q + static_cast<size_t>(t) * H_idx * DK;
    int q_elems = H_idx * DK;
    for (int i = tid; i < q_elems; i += blockDim.x) {
        sh_q[i] = __half2float(q_row[i]);
    }
    __syncthreads();

    const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
    const int pools_per_blk = block_size / cr;
    const float scale = (DK == 128) ? 0.08838834764831845f : (1.0f / sqrtf(static_cast<float>(DK)));
    float bonus = 0.0f;
    if constexpr (WithCacheBonus) {
        bonus = (cache_bonus != nullptr) ? *cache_bonus : 0.0f;
    }
    uint32_t* scores = score_scratch + static_cast<size_t>(lt) * max_pools;

    for (int b = tid; b < nb_q; b += blockDim.x) {
        const int phys_blk = bt[b / pools_per_blk];
        const int pool_off = b % pools_per_blk;
        const size_t pool_slot = static_cast<size_t>(phys_blk) * pools_per_blk + pool_off;
        const uint8_t* kp = pooled_k_data + pool_slot * DK;
        const float k_scale = __half2float(pooled_k_scales[pool_slot]);
        float total = 0.0f;
        for (int h = 0; h < H_idx; ++h) {
            float dot = 0.0f;
            const float* qh = sh_q + h * DK;
            for (int d = 0; d < DK; ++d) {
                const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(kp[d]), __NV_E4M3);
                dot = fmaf(qh[d], __half2float(*reinterpret_cast<const __half*>(&hr)), dot);
            }
            if (dot > 0.0f) total += dot;
        }
        float sc = total * (k_scale * scale);
        if constexpr (WithCacheBonus) {
            if (bonus > 0.0f && virt_to_gpu != nullptr) {
                const size_t virt_sub = (slot_tokens == cr)
                    ? pool_slot
                    : (static_cast<size_t>(phys_blk) * static_cast<size_t>(sub_per_block) +
                       static_cast<size_t>((pool_off * cr) / slot_tokens));
                if (virt_to_gpu[virt_sub] >= 0) {
                    sc += bonus;
                }
            }
        }
        scores[b] = (sc <= 0.0f) ? 0u : __float_as_uint(sc);
    }
    __syncthreads();

    select_topk(scores, nb_q, sel_blocks + static_cast<size_t>(t) * block_topk, block_topk);
    if (tid == 0) sel_counts[t] = block_topk;
}

// ============================================================================
// Extracted QSA Indexed Selector Launcher (Stateless, Graph-Safe)
// ============================================================================

struct QsaIndexedSelector {
    template <bool WithCacheBonus = false>
    static inline void select_impl(
        cudaStream_t stream,
        const fp16* idx_q,
        const SparseIndexView& index_view,
        const uint32_t* query_starts,
        const uint32_t* context_lens,
        const int32_t* block_tables,
        uint32_t* score_scratch,
        int32_t* sel_blocks,
        int32_t* sel_counts,
        int T, int num_seqs, int max_blocks_stride,
        int max_pools, int block_size, int cr,
        int idx_h, int idx_dk, int block_topk,
        int qsa_chunk, bool use_mma,
        const int32_t* virt_to_gpu = nullptr,
        const float* cache_bonus = nullptr,
        int sub_per_block = 1,
        int slot_tokens = 16
    ) {
        if (T <= 0) return;
        for (int t0 = 0; t0 < T; t0 += qsa_chunk) {
            const int ct = std::min(qsa_chunk, T - t0);
            if (idx_dk == 128 && idx_h == 4) {
#if !defined(__HIP_PLATFORM_AMD__)
                if (use_mma && ct >= 4) {
                    const int m_blocks = (ct + 15) / 16;
                    const int target_ctas = (max_pools > 16384) ? 512 : 256;
                    const int splits = std::max(
                        1, std::min({256, (target_ctas + m_blocks - 1) / m_blocks, (max_pools + 31) / 32}));
                    qsa_score_pools_d128_h4_mma_kernel<WithCacheBonus><<<dim3(splits, m_blocks), 128, 0, stream>>>(
                        idx_q, index_view.data, index_view.scales,
                        query_starts, context_lens, block_tables,
                        score_scratch, t0, ct, num_seqs, max_blocks_stride,
                        max_pools, block_size, cr, block_topk,
                        virt_to_gpu, cache_bonus, sub_per_block, slot_tokens);
                    check_sparse_cuda(cudaGetLastError(), "qsa_score_pools_d128_h4_mma_kernel");
                } else
#else
                // RDNA 3 / 3.5 v_wmma_f32_16x16x16_f16 leaves a -2^-24 residual on
                // exact signed cancellations (e.g. 1*1 + (-1)*1), breaking bit-exact
                // score & Top-K parity against the FP32 half-warp path. Use the exact
                // half-warp FMA scorer on ROCm.
                (void)use_mma;
#endif
                {
                    // Keep the scoring grid populated without splitting a row into tiny slices.
                    const int splits = std::max(
                        1, std::min({512, (4096 + ct - 1) / ct, (max_pools + 31) / 32}));
                    qsa_score_pools_d128_h4_kernel<WithCacheBonus><<<dim3(splits, ct), 128, 0, stream>>>(
                        idx_q, index_view.data, index_view.scales,
                        query_starts, context_lens, block_tables,
                        score_scratch, t0, num_seqs, max_blocks_stride,
                        max_pools, block_size, cr, block_topk,
                        virt_to_gpu, cache_bonus, sub_per_block, slot_tokens);
                    check_sparse_cuda(cudaGetLastError(), "qsa_score_pools_d128_h4_kernel");
                }

                qsa_select_topk_kernel<<<ct, 256, 0, stream>>>(
                    query_starts, context_lens,
                    score_scratch, sel_blocks, sel_counts,
                    t0, num_seqs, max_pools, cr, block_topk);
                check_sparse_cuda(cudaGetLastError(), "qsa_select_topk_kernel");
            } else {
                qsa_select_blocks_kernel<WithCacheBonus><<<ct, 256, 0, stream>>>(
                    idx_q, index_view.data, index_view.scales,
                    query_starts, context_lens, block_tables,
                    score_scratch, sel_blocks, sel_counts,
                    t0, num_seqs, max_blocks_stride,
                    max_pools, block_size, cr, idx_h, idx_dk, block_topk,
                    virt_to_gpu, cache_bonus, sub_per_block, slot_tokens);
                check_sparse_cuda(cudaGetLastError(), "qsa_select_blocks_kernel");
            }
        }
    }

    static inline void select(
        cudaStream_t stream,
        const fp16* idx_q,
        const SparseIndexView& index_view,
        const uint32_t* query_starts,
        const uint32_t* context_lens,
        const int32_t* block_tables,
        uint32_t* score_scratch,
        int32_t* sel_blocks,
        int32_t* sel_counts,
        int T, int num_seqs, int max_blocks_stride,
        int max_pools, int block_size, int cr,
        int idx_h, int idx_dk, int block_topk,
        int qsa_chunk, bool use_mma
    ) {
        select_impl<false>(
            stream, idx_q, index_view, query_starts, context_lens, block_tables,
            score_scratch, sel_blocks, sel_counts,
            T, num_seqs, max_blocks_stride, max_pools, block_size, cr,
            idx_h, idx_dk, block_topk, qsa_chunk, use_mma);
    }

    static inline void select_with_bonus(
        cudaStream_t stream,
        const fp16* idx_q,
        const SparseIndexView& index_view,
        const uint32_t* query_starts,
        const uint32_t* context_lens,
        const int32_t* block_tables,
        uint32_t* score_scratch,
        int32_t* sel_blocks,
        int32_t* sel_counts,
        int T, int num_seqs, int max_blocks_stride,
        int max_pools, int block_size, int cr,
        int idx_h, int idx_dk, int block_topk,
        int qsa_chunk, bool use_mma,
        const int32_t* virt_to_gpu,
        const float* cache_bonus,
        int sub_per_block,
        int slot_tokens
    ) {
        if (virt_to_gpu != nullptr && cache_bonus != nullptr) {
            select_impl<true>(
                stream, idx_q, index_view, query_starts, context_lens, block_tables,
                score_scratch, sel_blocks, sel_counts,
                T, num_seqs, max_blocks_stride, max_pools, block_size, cr,
                idx_h, idx_dk, block_topk, qsa_chunk, use_mma,
                virt_to_gpu, cache_bonus, sub_per_block, slot_tokens);
        } else {
            select_impl<false>(
                stream, idx_q, index_view, query_starts, context_lens, block_tables,
                score_scratch, sel_blocks, sel_counts,
                T, num_seqs, max_blocks_stride, max_pools, block_size, cr,
                idx_h, idx_dk, block_topk, qsa_chunk, use_mma);
        }
    }
};

} // namespace sparse_index
