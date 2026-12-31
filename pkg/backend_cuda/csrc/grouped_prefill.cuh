#pragma once

#include "sparse_index.cuh"
#include "tiered_slot_cache.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace grouped_prefill {

using fp16 = __half;

// ============================================================================
// Phase 5: Model-Agnostic Adaptive Layer-Grouped Prefill
//
// Eliminates PCIe cold KV readbacks during ultra-long cold / suffix prefill
// (when context exceeds single-layer GPU hot KV capacity) by temporarily
// pooling the unified contiguous GPU KV HBM across K <= num_kv_layers active
// KV layers per group and staging only the compact inter-group residual
// streams in host RAM (FP32 preferred, FP16 fallback, clean non-OOM decline).
//
// Invariants:
//   1. Driven purely by `sparse_index::LayerTopologyDesc` + runtime capacity
//      (zero hardcoded layer counts or model names).
//   2. Zero extra persistent VRAM: reuses `TieredKvGpuPool` (`0` extra bytes)
//      and allocates temporary grouped metadata + host staging strictly within
//      RAII scopes freed immediately on exit or exception.
//   3. Direct-write pre-claim when `need_slots <= group_gpu_slots`: pre-maps
//      all `0..need_slots-1` sub-slots into the expanded GPU pool before chunk 0
//      (copying existing prefix `[0..start_ctx)` once if `start_ctx > 0`), so
//      `write_attention_cache` writes directly to BOTH Host and GPU in one pass
//      with ZERO H2D promote copies and ZERO PCIe readbacks!
//   4. Overflow fallback when `need_slots > group_gpu_slots`: pre-claims each
//      chunk's newly written sub-slots via Clock-LRU before write-through and
//      falls back seamlessly to normal Clock-LRU + Mapped Host reads.
// ============================================================================

enum class ResidualStagingMode : uint8_t {
    None = 0,
    Fp32 = 1,
    Fp16 = 2,
};

struct LayerGroup {
    uint32_t l_start = 0;    // inclusive model layer index
    uint32_t l_end = 0;      // exclusive model layer index
    int kv_start = 0;        // inclusive KV layer index
    int kv_count = 0;        // number of KV layers in [l_start, l_end)
    int group_gpu_slots = 0; // total_gpu_slots / kv_count
};

struct GroupedPrefillPlan {
    bool eligible = false;
    ResidualStagingMode staging_mode = ResidualStagingMode::None;
    int max_kv_per_group = 0;
    int need_slots = 0;
    int single_layer_gpu_slots = 0;
    int total_gpu_slots = 0;
    size_t staging_bytes = 0;
    std::vector<LayerGroup> groups;
};

struct GroupedPrefillPlanner {
    static constexpr uint64_t FP32_HOST_PCT = 50ULL;
    static constexpr uint64_t FP16_HOST_PCT = 70ULL;

    static inline GroupedPrefillPlan plan(
        const sparse_index::LayerTopologyDesc& topo,
        bool tiered_kv_active,
        bool qsa_active,
        uint32_t start_ctx_len,
        uint32_t total_tokens,
        uint32_t chunk_size,
        int single_layer_gpu_slots,
        int slot_tokens,
        uint64_t host_avail_bytes = tiered_cache::query_host_available_bytes()
    ) {
        GroupedPrefillPlan out{};
        if (!tiered_kv_active || !qsa_active) return out;
        if (topo.num_layers <= 0 || topo.num_kv_layers <= 1) return out;
        if (single_layer_gpu_slots <= 0 || slot_tokens <= 0 || chunk_size == 0u) return out;
        if (total_tokens == 0u || static_cast<uint64_t>(total_tokens) < 2ULL * static_cast<uint64_t>(chunk_size)) {
            return out;
        }
        if (topo.residual_bytes_per_token == 0u || (topo.residual_bytes_per_token % sizeof(float)) != 0u) {
            return out;
        }

        const uint64_t end_ctx_len = static_cast<uint64_t>(start_ctx_len) + static_cast<uint64_t>(total_tokens);
        const uint64_t need_slots_64 =
            (end_ctx_len + static_cast<uint64_t>(slot_tokens) - 1ULL) / static_cast<uint64_t>(slot_tokens);
        if (need_slots_64 <= static_cast<uint64_t>(single_layer_gpu_slots) ||
            need_slots_64 > static_cast<uint64_t>(INT32_MAX)) {
            return out;
        }

        const int64_t total_gpu_slots_64 =
            static_cast<int64_t>(topo.num_kv_layers) * static_cast<int64_t>(single_layer_gpu_slots);
        if (total_gpu_slots_64 <= 0 || total_gpu_slots_64 > static_cast<int64_t>(INT32_MAX)) {
            return out;
        }

        const int need_slots = static_cast<int>(need_slots_64);
        const int total_gpu_slots = static_cast<int>(total_gpu_slots_64);
        int K = static_cast<int>(total_gpu_slots_64 / static_cast<int64_t>(need_slots));
        K = std::max(1, std::min(K, topo.num_kv_layers));

        // Check host memory budget for inter-group residual staging (50% FP32, 70% FP16, else decline).
        if (host_avail_bytes == 0ULL) return out;
        // HostResidualStaging keeps one pinned input and two pinned output chunks.
        const uint64_t rows = total_tokens + 3ULL * chunk_size;
        if (rows > UINT64_MAX / topo.residual_bytes_per_token) return out;
        const uint64_t fp32_bytes = rows * topo.residual_bytes_per_token;
        const uint64_t fp16_bytes = fp32_bytes / 2ULL;
        const uint64_t fp32_budget = (host_avail_bytes / 100ULL) * FP32_HOST_PCT;
        const uint64_t fp16_budget = (host_avail_bytes / 100ULL) * FP16_HOST_PCT;

        ResidualStagingMode mode = ResidualStagingMode::None;
        size_t staging_bytes = 0;
        if (fp32_bytes <= fp32_budget && fp32_bytes <= static_cast<uint64_t>(SIZE_MAX)) {
            mode = ResidualStagingMode::Fp32;
            staging_bytes = static_cast<size_t>(fp32_bytes);
        } else if (fp16_bytes <= fp16_budget && fp16_bytes <= static_cast<uint64_t>(SIZE_MAX)) {
            mode = ResidualStagingMode::Fp16;
            staging_bytes = static_cast<size_t>(fp16_bytes);
        } else {
            return out;
        }

        // Partition 0..num_layers into contiguous groups each containing at most K KV layers.
        // Trailing non-KV layers attach to the last group.
        std::vector<LayerGroup> groups;
        uint32_t cur_start = 0u;
        int cur_kv_start = 0;
        int cur_kv_count = 0;
        for (int l = 0; l < topo.num_layers; ++l) {
            if (topo.needs_kv[l]) {
                ++cur_kv_count;
                if (cur_kv_count == K) {
                    LayerGroup g{};
                    g.l_start = cur_start;
                    g.l_end = static_cast<uint32_t>(l + 1);
                    g.kv_start = cur_kv_start;
                    g.kv_count = cur_kv_count;
                    g.group_gpu_slots = total_gpu_slots / cur_kv_count;
                    groups.push_back(g);
                    cur_start = static_cast<uint32_t>(l + 1);
                    cur_kv_start += cur_kv_count;
                    cur_kv_count = 0;
                }
            }
        }
        if (cur_start < static_cast<uint32_t>(topo.num_layers)) {
            if (cur_kv_count > 0) {
                LayerGroup g{};
                g.l_start = cur_start;
                g.l_end = static_cast<uint32_t>(topo.num_layers);
                g.kv_start = cur_kv_start;
                g.kv_count = cur_kv_count;
                g.group_gpu_slots = total_gpu_slots / cur_kv_count;
                groups.push_back(g);
            } else if (!groups.empty()) {
                groups.back().l_end = static_cast<uint32_t>(topo.num_layers);
            }
        }

        if (groups.size() < 2u) return out;

        out.eligible = true;
        out.staging_mode = mode;
        out.max_kv_per_group = K;
        out.need_slots = need_slots;
        out.single_layer_gpu_slots = single_layer_gpu_slots;
        out.total_gpu_slots = total_gpu_slots;
        out.staging_bytes = staging_bytes;
        out.groups = std::move(groups);
        return out;
    }
};

inline void check_grouped_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// ============================================================================
// Stream Conversion & Direct-Write Pre-Claim Kernels
// ============================================================================

__global__ void residual_f32_to_f16_kernel(
    const float* __restrict__ src,
    fp16* __restrict__ dst,
    size_t n
) {
    const size_t n4 = n >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    uint2* dst4 = reinterpret_cast<uint2*>(dst);
    for (size_t i = idx; i < n4; i += stride) {
        const float4 v = src4[i];
        const __half2 h0 = __floats2half2_rn(v.x, v.y);
        const __half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&h0);
        packed.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst4[i] = packed;
    }
    const size_t tail_base = n4 << 2;
    for (size_t i = tail_base + idx; i < n; i += stride) {
        dst[i] = __float2half_rn(src[i]);
    }
}

__global__ void residual_f16_to_f32_kernel(
    const fp16* __restrict__ src,
    float* __restrict__ dst,
    size_t n
) {
    const size_t n4 = n >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint2* src4 = reinterpret_cast<const uint2*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (size_t i = idx; i < n4; i += stride) {
        const uint2 packed = src4[i];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&packed.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&packed.y));
        dst4[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
    const size_t tail_base = n4 << 2;
    for (size_t i = tail_base + idx; i < n; i += stride) {
        dst[i] = __half2float(src[i]);
    }
}

// Pre-maps logical sub-slots [0 .. need_slots) directly to GPU slots [0 .. need_slots)
// for a single sequence during grouped prefill when need_slots <= view.num_gpu_slots.
// Subsequent `write_attention_cache` writes mirror straight to both Host and GPU in one pass!
__global__ void grouped_preclaim_all_kernel(
    tiered_cache::TieredKvLayerView view,
    const int32_t* __restrict__ block_table,
    int num_blocks,
    int need_slots
) {
    const int ls = blockIdx.x * blockDim.x + threadIdx.x;
    const int spb = (view.sub_per_block > 0) ? view.sub_per_block : 1;
    if (ls < need_slots && ls < view.num_gpu_slots) {
        const int lb = (spb == 4) ? (ls >> 2) : (ls / spb);
        const int sub_off = (spb == 4) ? (ls & 3) : (ls % spb);
        if (lb >= 0 && lb < num_blocks) {
            const int32_t pb = block_table[lb];
            if (pb >= 0) {
                const int32_t vs = (spb == 4) ? ((pb << 2) | sub_off) : (pb * spb + sub_off);
                if (vs >= 0 && vs < view.num_virt_slots) {
                    view.virt_to_gpu[vs] = ls;
                    view.gpu_to_virt[ls] = vs;
                    view.ref_bits[ls] = 1u;
                    view.pin_epoch[ls] = 1u;
                }
            }
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *view.cur_epoch = 1u;
        *view.clock_hand = (need_slots < view.num_gpu_slots) ? static_cast<uint32_t>(need_slots) : 0u;
        if (view.cache_bonus != nullptr) *view.cache_bonus = 0.0f;
    }
}

// Copies existing prefix sub-slots [0 .. prefix_slots) from Host Mapped backing to pre-claimed
// GPU slots [0 .. prefix_slots) once at the start of a group during suffix continuation (start_ctx > 0).
__global__ void grouped_copy_prefix_kernel(
    tiered_cache::TieredKvLayerView view,
    int prefix_slots,
    int u4_per_plane_slot
) {
    if (prefix_slots <= 0 || u4_per_plane_slot <= 0) return;
    const int tid = threadIdx.x;
    const bool is_v = (tid >= 128);
    const int lt = is_v ? (tid - 128) : tid;
    const size_t total_u4 = static_cast<size_t>(u4_per_plane_slot);
    const uint4* __restrict__ src_base = reinterpret_cast<const uint4*>(is_v ? view.host_v : view.host_k);
    uint4* __restrict__ dst_base = reinterpret_cast<uint4*>(is_v ? view.gpu_v : view.gpu_k);

    for (int ls = blockIdx.x; ls < prefix_slots; ls += gridDim.x) {
        const int32_t vs = view.gpu_to_virt[ls];
        if (vs < 0) continue;
        const uint4* __restrict__ src = src_base + static_cast<size_t>(vs) * total_u4;
        uint4* __restrict__ dst = dst_base + static_cast<size_t>(ls) * total_u4;
        for (size_t u = static_cast<size_t>(lt); u < total_u4; u += 128u) {
            dst[u] = src[u];
        }
    }
}

// Overflow Case B (need_slots > group_gpu_slots): claims newly-starting sub-slots of the current
// chunk into GPU HBM via Clock-LRU BEFORE `write_attention_cache`, so write-through populates GPU
// HBM in-place without an extra H2D copy back from Host. Skips any partial leading sub-slot if
// `first_pos % slot_tokens != 0` so pre-existing prefix tokens in Host backing are never masked.
// Grid: 1, Block: 256.
__global__ void grouped_claim_chunk_slots_kernel(
    tiered_cache::TieredKvLayerView view,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_table,
    int max_blocks_per_seq
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_wrapped;
    __shared__ int s_ls_lo;
    __shared__ int s_ls_hi;

    const int eff_st = (view.slot_tokens > 0) ? view.slot_tokens : view.block_size;
    const int spb = (view.sub_per_block > 0) ? view.sub_per_block : (view.block_size / eff_st);

    if (tid == 0) {
        const int q_len = static_cast<int>(query_starts[1] - query_starts[0]);
        const int ctx_len = static_cast<int>(context_lens[0]);
        const int first_pos = max(0, ctx_len - q_len);
        // Only pre-claim sub-slots whose first token >= first_pos (avoid overwriting partial prefix sub-slot).
        s_ls_lo = (first_pos + eff_st - 1) / eff_st;
        s_ls_hi = (ctx_len > 0) ? ((ctx_len - 1) / eff_st) : -1;

        uint32_t ep = (*view.cur_epoch) + 1u;
        uint32_t wrapped = 0u;
        if (ep == 0u) {
            ep = 1u;
            wrapped = 1u;
        }
        *view.cur_epoch = ep;
        s_epoch = ep;
        s_wrapped = wrapped;
    }
    __syncthreads();

    if (s_ls_lo > s_ls_hi) return;

    if (s_wrapped != 0u) {
        for (int g = tid; g < view.num_gpu_slots; g += blockDim.x) {
            view.pin_epoch[g] = 0u;
        }
        __syncthreads();
    }

    const uint32_t epoch = s_epoch;
    const int ls_lo = s_ls_lo;
    const int ls_hi = s_ls_hi;

    // Parallel pass: pin any sub-slots in [ls_lo .. ls_hi] already resident.
    for (int ls = ls_lo + tid; ls <= ls_hi; ls += blockDim.x) {
        const int lb = (spb == 4) ? (ls >> 2) : (ls / spb);
        const int sub_off = (spb == 4) ? (ls & 3) : (ls % spb);
        if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = block_table[lb];
            if (pb >= 0) {
                const int32_t vs = (spb == 4) ? ((pb << 2) | sub_off) : (pb * spb + sub_off);
                if (vs >= 0 && vs < view.num_virt_slots) {
                    const int32_t g = view.virt_to_gpu[vs];
                    if (g >= 0) {
                        atomicExch(&view.ref_bits[g], 1u);
                        atomicExch(&view.pin_epoch[g], epoch);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Thread 0 claims unmapped sub-slots via Clock-LRU.
    if (tid == 0) {
        const tiered_cache::TieredSlotTableView tab = view.table();
        uint32_t hand = *view.clock_hand;
        for (int ls = ls_lo; ls <= ls_hi; ++ls) {
            const int lb = (spb == 4) ? (ls >> 2) : (ls / spb);
            const int sub_off = (spb == 4) ? (ls & 3) : (ls % spb);
            if (lb < 0 || lb >= max_blocks_per_seq) continue;
            const int32_t pb = block_table[lb];
            if (pb < 0) continue;
            const int32_t vs = (spb == 4) ? ((pb << 2) | sub_off) : (pb * spb + sub_off);
            if (vs < 0 || vs >= view.num_virt_slots) continue;
            if (view.virt_to_gpu[vs] >= 0) continue;
            const int slot = tiered_cache::clock_claim_slot(tab, vs, epoch, hand);
            if (slot < 0) break;
        }
        *view.clock_hand = hand;
    }
}

inline void launch_preclaim_all_and_copy_prefix(
    cudaStream_t stream,
    const tiered_cache::TieredKvLayerView& view,
    const int32_t* d_block_table,
    int num_blocks,
    int need_slots,
    uint32_t start_ctx_len
) {
    if (need_slots <= 0) return;
    const unsigned grid_claim = static_cast<unsigned>((need_slots + 255) / 256);
    grouped_preclaim_all_kernel<<<grid_claim, 256, 0, stream>>>(
        view, d_block_table, num_blocks, need_slots);
    check_grouped_cuda(cudaGetLastError(), "grouped_preclaim_all_kernel");

    if (start_ctx_len > 0u) {
        const int eff_st = (view.slot_tokens > 0) ? view.slot_tokens : view.block_size;
        const int prefix_slots = static_cast<int>(
            (static_cast<uint64_t>(start_ctx_len) + static_cast<uint64_t>(eff_st) - 1ULL) /
            static_cast<uint64_t>(eff_st));
        const int u4_per_plane_slot = static_cast<int>(view.slot_bytes / sizeof(uint4));
        const unsigned grid_copy = static_cast<unsigned>(
            std::min<int>(prefix_slots, tiered_cache::PROMOTE_COPY_GRID));
        grouped_copy_prefix_kernel<<<grid_copy, 256, 0, stream>>>(
            view, prefix_slots, u4_per_plane_slot);
        check_grouped_cuda(cudaGetLastError(), "grouped_copy_prefix_kernel");
    }
}

inline void launch_claim_chunk_slots(
    cudaStream_t stream,
    const tiered_cache::TieredKvLayerView& view,
    const uint32_t* query_starts,
    const uint32_t* context_lens,
    const int32_t* block_table,
    int max_blocks_per_seq
) {
    grouped_claim_chunk_slots_kernel<<<1, 256, 0, stream>>>(
        view, query_starts, context_lens, block_table, max_blocks_per_seq);
    check_grouped_cuda(cudaGetLastError(), "grouped_claim_chunk_slots_kernel");
}

// ============================================================================
// RAII Host Inter-Group Residual Staging (Zero-Leak, Double-Buffered Bounce)
// ============================================================================

class HostResidualStaging {
public:
    uint8_t* host_buf = nullptr;
    void* bounce_in = nullptr;
    void* bounce_out[2] = {nullptr, nullptr};
    fp16* dev_fp16 = nullptr;
    cudaEvent_t h2d_done = nullptr;
    cudaEvent_t d2h_done[2] = {nullptr, nullptr};

    bool h2d_pending = false;
    bool d2h_pending[2] = {false, false};
    size_t d2h_off[2] = {0, 0};
    size_t d2h_bytes[2] = {0, 0};

    ResidualStagingMode mode = ResidualStagingMode::None;
    size_t total_tokens = 0;
    size_t residual_elems = 0;
    size_t row_bytes = 0;
    size_t max_chunk_tokens = 0;

    HostResidualStaging() = default;
    ~HostResidualStaging() { reset(); }
    HostResidualStaging(const HostResidualStaging&) = delete;
    HostResidualStaging& operator=(const HostResidualStaging&) = delete;

    // Returns false if host RAM allocation fails (caller cleanly falls back to standard prefill).
    // Throws on CUDA allocation failure.
    bool try_init(
        size_t n_tokens,
        size_t res_elems,
        size_t chunk_cap,
        ResidualStagingMode staging_mode
    ) {
        reset();
        if (n_tokens == 0 || res_elems == 0 || chunk_cap == 0 ||
            staging_mode == ResidualStagingMode::None) {
            return false;
        }
        const size_t elem_bytes = (staging_mode == ResidualStagingMode::Fp16) ? sizeof(fp16) : sizeof(float);
        const size_t r_bytes = res_elems * elem_bytes;
        const size_t total_bytes = n_tokens * r_bytes;
        const size_t chunk_bytes = chunk_cap * r_bytes;

        void* raw_host = std::malloc(total_bytes);
        if (!raw_host) return false;
        host_buf = static_cast<uint8_t*>(raw_host);

        try {
            check_grouped_cuda(cudaMallocHost(&bounce_in, chunk_bytes), "alloc grouped bounce_in");
            for (int b = 0; b < 2; ++b) {
                check_grouped_cuda(cudaMallocHost(&bounce_out[b], chunk_bytes), "alloc grouped bounce_out");
                check_grouped_cuda(cudaEventCreateWithFlags(&d2h_done[b], cudaEventDisableTiming),
                                   "create grouped d2h_done");
            }
            check_grouped_cuda(cudaEventCreateWithFlags(&h2d_done, cudaEventDisableTiming),
                               "create grouped h2d_done");
            if (staging_mode == ResidualStagingMode::Fp16) {
                check_grouped_cuda(cudaMalloc(&dev_fp16, chunk_bytes), "alloc grouped dev_fp16");
            }
            mode = staging_mode;
            total_tokens = n_tokens;
            residual_elems = res_elems;
            row_bytes = r_bytes;
            max_chunk_tokens = chunk_cap;
            return true;
        } catch (...) {
            reset();
            throw;
        }
    }

    void upload_chunk(cudaStream_t stream, size_t tok_off, size_t ct, float* dst_streams_f32) {
        if (ct == 0) return;
        if (h2d_pending) {
            check_grouped_cuda(cudaEventSynchronize(h2d_done), "sync grouped h2d_done");
            h2d_pending = false;
        }
        const size_t bytes = ct * row_bytes;
        std::memcpy(bounce_in, host_buf + tok_off * row_bytes, bytes);
        if (mode == ResidualStagingMode::Fp32) {
            check_grouped_cuda(cudaMemcpyAsync(dst_streams_f32, bounce_in, bytes,
                                               cudaMemcpyHostToDevice, stream),
                               "grouped upload fp32 streams");
        } else {
            check_grouped_cuda(cudaMemcpyAsync(dev_fp16, bounce_in, bytes,
                                               cudaMemcpyHostToDevice, stream),
                               "grouped upload fp16 streams");
            const size_t n = ct * residual_elems;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(4096u, std::max<size_t>(1u, ((n + 3u) / 4u + 255u) / 256u)));
            residual_f16_to_f32_kernel<<<blocks, 256, 0, stream>>>(dev_fp16, dst_streams_f32, n);
            check_grouped_cuda(cudaGetLastError(), "residual_f16_to_f32_kernel");
        }
        check_grouped_cuda(cudaEventRecord(h2d_done, stream), "record grouped h2d_done");
        h2d_pending = true;
    }

    void download_chunk(
        cudaStream_t stream,
        size_t tok_off,
        size_t ct,
        const float* src_streams_f32,
        uint32_t chunk_idx
    ) {
        if (ct == 0) return;
        const int b = static_cast<int>(chunk_idx & 1u);
        flush_out_slot(b);
        const size_t bytes = ct * row_bytes;
        if (mode == ResidualStagingMode::Fp32) {
            check_grouped_cuda(cudaMemcpyAsync(bounce_out[b], src_streams_f32, bytes,
                                               cudaMemcpyDeviceToHost, stream),
                               "grouped download fp32 streams");
        } else {
            const size_t n = ct * residual_elems;
            const unsigned blocks = static_cast<unsigned>(
                std::min<size_t>(4096u, std::max<size_t>(1u, ((n + 3u) / 4u + 255u) / 256u)));
            residual_f32_to_f16_kernel<<<blocks, 256, 0, stream>>>(src_streams_f32, dev_fp16, n);
            check_grouped_cuda(cudaGetLastError(), "residual_f32_to_f16_kernel");
            check_grouped_cuda(cudaMemcpyAsync(bounce_out[b], dev_fp16, bytes,
                                               cudaMemcpyDeviceToHost, stream),
                               "grouped download fp16 streams");
        }
        check_grouped_cuda(cudaEventRecord(d2h_done[b], stream), "record grouped d2h_done");
        d2h_pending[b] = true;
        d2h_off[b] = tok_off * row_bytes;
        d2h_bytes[b] = bytes;
    }

    void flush_downloads() {
        flush_out_slot(0);
        flush_out_slot(1);
    }

    void flush_all() {
        if (h2d_pending && h2d_done) {
            check_grouped_cuda(cudaEventSynchronize(h2d_done), "flush grouped h2d_done");
            h2d_pending = false;
        }
        flush_downloads();
    }

    void reset() noexcept {
        if (h2d_pending && h2d_done) {
            (void)cudaEventSynchronize(h2d_done);
            h2d_pending = false;
        }
        for (int b = 0; b < 2; ++b) {
            if (d2h_pending[b] && d2h_done[b]) {
                (void)cudaEventSynchronize(d2h_done[b]);
                d2h_pending[b] = false;
            }
            if (d2h_done[b]) { cudaEventDestroy(d2h_done[b]); d2h_done[b] = nullptr; }
            if (bounce_out[b]) { cudaFreeHost(bounce_out[b]); bounce_out[b] = nullptr; }
            d2h_off[b] = 0;
            d2h_bytes[b] = 0;
        }
        if (h2d_done) { cudaEventDestroy(h2d_done); h2d_done = nullptr; }
        if (bounce_in) { cudaFreeHost(bounce_in); bounce_in = nullptr; }
        if (dev_fp16) { cudaFree(dev_fp16); dev_fp16 = nullptr; }
        if (host_buf) { std::free(host_buf); host_buf = nullptr; }
        mode = ResidualStagingMode::None;
        total_tokens = 0;
        residual_elems = 0;
        row_bytes = 0;
        max_chunk_tokens = 0;
    }

private:
    void flush_out_slot(int b) {
        if (!d2h_pending[b]) return;
        check_grouped_cuda(cudaEventSynchronize(d2h_done[b]), "sync grouped d2h_done");
        std::memcpy(host_buf + d2h_off[b], bounce_out[b], d2h_bytes[b]);
        d2h_pending[b] = false;
    }
};

// ============================================================================
// RAII Temporary Rebinding of TieredKvGpuPool Across Layer Groups
// ============================================================================

class GroupedKvSession {
public:
    struct SavedLayerState {
        qwen4_kv::QuantTileD256* gpu_k = nullptr;
        qwen4_kv::QuantTileD256* gpu_v = nullptr;
        int32_t* gpu_to_virt = nullptr;
        uint32_t* ref_bits = nullptr;
        uint32_t* pin_epoch = nullptr;
        int num_gpu_slots = 0;
    };

    std::vector<tiered_cache::TieredKvLayer>* layers = nullptr;
    const tiered_cache::TieredKvGpuPool* pool = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<SavedLayerState> saved;
    int32_t* meta_g2v = nullptr;
    uint32_t* meta_ref = nullptr;
    uint32_t* meta_pin = nullptr;
    int total_gpu_slots = 0;
    int bound_kv_start = -1;
    int bound_kv_count = 0;
    bool active_session = false;

    GroupedKvSession() = default;
    ~GroupedKvSession() { teardown_noexcept(); }
    GroupedKvSession(const GroupedKvSession&) = delete;
    GroupedKvSession& operator=(const GroupedKvSession&) = delete;

    void init(
        std::vector<tiered_cache::TieredKvLayer>& kv_layers,
        const tiered_cache::TieredKvGpuPool& gpu_pool,
        cudaStream_t compute_stream
    ) {
        teardown_noexcept();
        if (kv_layers.empty() || !gpu_pool.active() ||
            static_cast<int>(kv_layers.size()) != gpu_pool.num_layers) {
            throw std::runtime_error("GroupedKvSession::init: invalid tiered KV pool state");
        }
        layers = &kv_layers;
        pool = &gpu_pool;
        stream = compute_stream;
        total_gpu_slots = gpu_pool.total_gpu_slots;

        try {
            const size_t n_slots = static_cast<size_t>(total_gpu_slots);
            check_grouped_cuda(cudaMalloc(&meta_g2v, n_slots * sizeof(int32_t)), "alloc grouped meta_g2v");
            check_grouped_cuda(cudaMalloc(&meta_ref, n_slots * sizeof(uint32_t)), "alloc grouped meta_ref");
            check_grouped_cuda(cudaMalloc(&meta_pin, n_slots * sizeof(uint32_t)), "alloc grouped meta_pin");

            saved.resize(kv_layers.size());
            for (size_t i = 0; i < kv_layers.size(); ++i) {
                auto& ly = kv_layers[i];
                saved[i] = SavedLayerState{
                    ly.gpu_k, ly.gpu_v, ly.gpu_to_virt, ly.ref_bits, ly.pin_epoch, ly.num_gpu_slots
                };
                // Invalidate normal GPU slices upfront because grouped prefill borrows the entire pool.
                ly.clear_gpu_mapping_async(stream);
            }
            active_session = true;
        } catch (...) {
            teardown_noexcept();
            throw;
        }
    }

    void bind_group(const LayerGroup& grp) {
        if (!active_session || !layers || !pool) {
            throw std::runtime_error("GroupedKvSession::bind_group called on inactive session");
        }
        unbind_current();
        if (grp.kv_count <= 0 || grp.kv_start < 0 ||
            grp.kv_start + grp.kv_count > static_cast<int>(layers->size())) {
            return;
        }
        const int g_slots = grp.group_gpu_slots;
        const size_t used_slots = static_cast<size_t>(grp.kv_count) * static_cast<size_t>(g_slots);
        check_grouped_cuda(cudaMemsetAsync(meta_g2v, 0xFF, used_slots * sizeof(int32_t), stream),
                           "clear grouped meta_g2v");
        check_grouped_cuda(cudaMemsetAsync(meta_ref, 0, used_slots * sizeof(uint32_t), stream),
                           "clear grouped meta_ref");
        check_grouped_cuda(cudaMemsetAsync(meta_pin, 0, used_slots * sizeof(uint32_t), stream),
                           "clear grouped meta_pin");

        for (int j = 0; j < grp.kv_count; ++j) {
            const int k = grp.kv_start + j;
            const size_t off = static_cast<size_t>(j) * static_cast<size_t>(g_slots);
            auto& ly = (*layers)[static_cast<size_t>(k)];
            ly.gpu_k = pool->offset_k(off);
            ly.gpu_v = pool->offset_v(off);
            ly.gpu_to_virt = meta_g2v + off;
            ly.ref_bits = meta_ref + off;
            ly.pin_epoch = meta_pin + off;
            ly.num_gpu_slots = g_slots;
            check_grouped_cuda(cudaMemsetAsync(ly.virt_to_gpu, 0xFF,
                                               static_cast<size_t>(ly.num_virt_slots) * sizeof(int32_t), stream),
                               "clear grouped layer virt_to_gpu");
            check_grouped_cuda(cudaMemsetAsync(ly.clock_hand, 0, sizeof(uint32_t), stream), "clear grouped clock_hand");
            check_grouped_cuda(cudaMemsetAsync(ly.cur_epoch, 0, sizeof(uint32_t), stream), "clear grouped cur_epoch");
            check_grouped_cuda(cudaMemsetAsync(ly.cache_bonus, 0, sizeof(float), stream), "clear grouped cache_bonus");
        }
        bound_kv_start = grp.kv_start;
        bound_kv_count = grp.kv_count;
    }

    void restore_all() {
        if (!active_session) return;
        restore_layer_pointers();
        for (size_t i = 0; i < layers->size(); ++i) {
            (*layers)[i].clear_gpu_mapping_async(stream);
        }
        // Ensure all grouped kernels finish reading meta_* before freeing temporary device memory.
        check_grouped_cuda(cudaStreamSynchronize(stream), "sync stream before freeing grouped kv meta");
        free_meta();
        active_session = false;
    }

private:
    void unbind_current() {
        if (!layers || bound_kv_start < 0 || bound_kv_count <= 0) return;
        for (int j = 0; j < bound_kv_count; ++j) {
            const int k = bound_kv_start + j;
            auto& ly = (*layers)[static_cast<size_t>(k)];
            const auto& sv = saved[static_cast<size_t>(k)];
            ly.gpu_k = sv.gpu_k;
            ly.gpu_v = sv.gpu_v;
            ly.gpu_to_virt = sv.gpu_to_virt;
            ly.ref_bits = sv.ref_bits;
            ly.pin_epoch = sv.pin_epoch;
            ly.num_gpu_slots = sv.num_gpu_slots;
            check_grouped_cuda(cudaMemsetAsync(ly.virt_to_gpu, 0xFF,
                                               static_cast<size_t>(ly.num_virt_slots) * sizeof(int32_t), stream),
                               "unbind grouped layer virt_to_gpu");
        }
        bound_kv_start = -1;
        bound_kv_count = 0;
    }

    void restore_layer_pointers() noexcept {
        if (!layers || saved.size() != layers->size()) return;
        for (size_t i = 0; i < layers->size(); ++i) {
            auto& ly = (*layers)[i];
            const auto& sv = saved[i];
            ly.gpu_k = sv.gpu_k;
            ly.gpu_v = sv.gpu_v;
            ly.gpu_to_virt = sv.gpu_to_virt;
            ly.ref_bits = sv.ref_bits;
            ly.pin_epoch = sv.pin_epoch;
            ly.num_gpu_slots = sv.num_gpu_slots;
        }
        bound_kv_start = -1;
        bound_kv_count = 0;
    }

    void free_meta() noexcept {
        if (meta_g2v) { cudaFree(meta_g2v); meta_g2v = nullptr; }
        if (meta_ref) { cudaFree(meta_ref); meta_ref = nullptr; }
        if (meta_pin) { cudaFree(meta_pin); meta_pin = nullptr; }
        total_gpu_slots = 0;
    }

    void teardown_noexcept() noexcept {
        if (active_session && layers) {
            restore_layer_pointers();
            for (size_t i = 0; i < layers->size(); ++i) {
                auto& ly = (*layers)[i];
                if (ly.virt_to_gpu) {
                    (void)cudaMemsetAsync(ly.virt_to_gpu, 0xFF,
                                          static_cast<size_t>(ly.num_virt_slots) * sizeof(int32_t), stream);
                }
                if (ly.gpu_to_virt) {
                    (void)cudaMemsetAsync(ly.gpu_to_virt, 0xFF,
                                          static_cast<size_t>(ly.num_gpu_slots) * sizeof(int32_t), stream);
                }
                if (ly.ref_bits) {
                    (void)cudaMemsetAsync(ly.ref_bits, 0,
                                          static_cast<size_t>(ly.num_gpu_slots) * sizeof(uint32_t), stream);
                }
                if (ly.pin_epoch) {
                    (void)cudaMemsetAsync(ly.pin_epoch, 0,
                                          static_cast<size_t>(ly.num_gpu_slots) * sizeof(uint32_t), stream);
                }
                if (ly.clock_hand) {
                    (void)cudaMemsetAsync(ly.clock_hand, 0, sizeof(uint32_t), stream);
                }
                if (ly.cur_epoch) {
                    (void)cudaMemsetAsync(ly.cur_epoch, 0, sizeof(uint32_t), stream);
                }
                if (ly.cache_bonus) {
                    (void)cudaMemsetAsync(ly.cache_bonus, 0, sizeof(float), stream);
                }
            }
            if (stream) (void)cudaStreamSynchronize(stream);
            active_session = false;
        }
        free_meta();
        saved.clear();
        layers = nullptr;
        pool = nullptr;
        stream = nullptr;
    }
};

} // namespace grouped_prefill
