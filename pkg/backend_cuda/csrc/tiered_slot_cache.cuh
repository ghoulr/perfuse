#pragma once

#include "qwen4_kv.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiered_cache {

// ============================================================================
// Reusable GPU-Autonomous 2-Tier Slot Cache (GPU Hot L1 + Host Mapped Pinned L2)
//
// Designed as a minimal primitive shared between:
//   - Milestone N2: Qwen4 INT4 KV 1M-context tiered cache (virtual blocks -> GPU hot slots)
//   - Future Milestone N4: MoE dynamic expert weight caching (virtual experts -> GPU hot slots)
//
// Invariants:
//   1. Host Mapped Pinned backing (`cudaHostAllocMapped`) holds the authoritative copy of
//      every virtual slot (write-through on KV writes).
//   2. Evicting a cold GPU hot slot is O(1) with zero write-back wait.
//   3. `pin_epoch[slot] == *cur_epoch` protects slots needed by the current step/layer from
//      mid-step eviction; if all GPU slots are pinned, remaining misses fall back seamlessly
//      to zero-copy mapped host reads without OOM.
//   4. `launch_promote_kv` (`tiered_kv_promote_plan_kernel` + `tiered_kv_promote_copy_kernel`)
//      is 100% GPU-autonomous, performs zero CPU synchronization, and is CUDA Graph capturable.
//   5. `TieredKvInvalidator::invalidate_async` uses an asynchronous host-pinned staging ring
//      for CoW block copies and Strata L2 reloads and MUST NOT be called during CUDA Graph capture.
// ============================================================================

constexpr uint32_t MIN_GPU_KV_BLOCKS = 1024u;
constexpr uint32_t AUTO_TIER_TRIGGER_BLOCKS = 16384u; // > 256K tokens (block_size = 16)
constexpr uint32_t AUTO_GPU_KV_BLOCKS = 4096u;        // 64K hot tokens on GPU

// Generic translation & Clock-LRU metadata view reusable across KV blocks and MoE experts.
struct TieredSlotTableView {
    int32_t* virt_to_gpu;   // [num_virt_slots], -1 if cold on Host, >= 0 GPU slot if resident
    int32_t* gpu_to_virt;   // [num_gpu_slots],  -1 if free, else owning virt_slot
    uint32_t* ref_bits;     // [num_gpu_slots],  Clock-LRU second-chance bit (uint32 for atomicExch)
    uint32_t* pin_epoch;    // [num_gpu_slots],  step epoch pinning active slots
    uint32_t* clock_hand;   // [1] device counter
    uint32_t* cur_epoch;    // [1] monotonic step epoch (never 0 after start)
    int num_gpu_slots;
    int num_virt_slots;
};

struct PromotePair {
    int32_t virt_slot;
    int32_t gpu_slot;
};

// Lightweight POD passed by value into Qwen4 INT4 KV write / attention / promote kernels.
struct TieredKvLayerView {
    qwen4_kv::QuantTileD256* gpu_k;   // [num_gpu_blocks, nkv, block_size]
    qwen4_kv::QuantTileD256* gpu_v;   // [num_gpu_blocks, nkv, block_size]
    qwen4_kv::QuantTileD256* host_k;  // [num_virt_blocks, nkv, block_size] (mapped pinned dev ptr)
    qwen4_kv::QuantTileD256* host_v;  // [num_virt_blocks, nkv, block_size] (mapped pinned dev ptr)
    int32_t* virt_to_gpu;             // [num_virt_blocks]
    int32_t* gpu_to_virt;             // [num_gpu_blocks]
    uint32_t* ref_bits;               // [num_gpu_blocks]
    uint32_t* pin_epoch;              // [num_gpu_blocks]
    uint32_t* clock_hand;             // [1]
    uint32_t* cur_epoch;              // [1]
    int num_gpu_blocks;
    int num_virt_blocks;

    __host__ __device__ __forceinline__ bool valid() const {
        return gpu_k != nullptr && host_k != nullptr && virt_to_gpu != nullptr;
    }

    __host__ __device__ __forceinline__ TieredSlotTableView table() const {
        return TieredSlotTableView{
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch,
            num_gpu_blocks, num_virt_blocks
        };
    }

    __device__ __forceinline__ int32_t resolve_gpu_block(int virt_blk) const {
        return virt_to_gpu[virt_blk];
    }

    __device__ __forceinline__ const qwen4_kv::QuantTileD256* k_tile(
        int virt_blk, int kv_head, int blk_off, int nkv, int block_size
    ) const {
        const int32_t g = virt_to_gpu[virt_blk];
        const qwen4_kv::QuantTileD256* base = (g >= 0) ? gpu_k : host_k;
        const int blk = (g >= 0) ? g : virt_blk;
        return base + (static_cast<size_t>(blk) * nkv + kv_head) * block_size + blk_off;
    }

    __device__ __forceinline__ const qwen4_kv::QuantTileD256* v_tile(
        int virt_blk, int kv_head, int blk_off, int nkv, int block_size
    ) const {
        const int32_t g = virt_to_gpu[virt_blk];
        const qwen4_kv::QuantTileD256* base = (g >= 0) ? gpu_v : host_v;
        const int blk = (g >= 0) ? g : virt_blk;
        return base + (static_cast<size_t>(blk) * nkv + kv_head) * block_size + blk_off;
    }
};

// Reusable Clock-LRU claim helper (single-thread / lane-0 within a CTA).
// Returns the assigned GPU slot index, or -1 if all GPU slots are pinned in `epoch`.
__device__ __forceinline__ int clock_claim_slot(
    const TieredSlotTableView& tab,
    int32_t virt_slot,
    uint32_t epoch,
    uint32_t& hand
) {
    const int n_gpu = tab.num_gpu_slots;
    if (n_gpu <= 0) return -1;
    // At most 2 full passes: pass 1 clears ref_bits (second chance), pass 2 claims unpinned slot.
    const int max_tries = 2 * n_gpu + 1;
    int chosen = -1;
    for (int tries = 0; tries < max_tries; ++tries) {
        const int slot = static_cast<int>(hand);
        hand = (hand + 1u < static_cast<uint32_t>(n_gpu)) ? (hand + 1u) : 0u;
        if (tab.pin_epoch[slot] == epoch) continue;
        const int32_t cur_v = tab.gpu_to_virt[slot];
        if (cur_v < 0) {
            chosen = slot;
            break;
        }
        if (tab.ref_bits[slot] != 0u) {
            tab.ref_bits[slot] = 0u;
            continue;
        }
        // O(1) eviction: Host Mapped backing already holds authoritative copy.
        tab.virt_to_gpu[cur_v] = -1;
        chosen = slot;
        break;
    }
    if (chosen < 0) return -1;
    tab.virt_to_gpu[virt_slot] = chosen;
    tab.gpu_to_virt[chosen] = virt_slot;
    tab.ref_bits[chosen] = 1u;
    tab.pin_epoch[chosen] = epoch;
    return chosen;
}

// ============================================================================
// GPU-Autonomous Sparse / Dense KV Promotion Kernels (CUDA Graph Safe)
// ============================================================================

constexpr int PROMOTE_MAX_COLD_QUEUE = 4096;
constexpr int PROMOTE_MAX_QUERY_ROWS = 32;
constexpr int PROMOTE_COPY_GRID = 64;

// Step A: Parallel hit-pinning + Clock-LRU eviction planning for one KV layer.
// Grid: 1, Block: 256.
// - Marks all already-resident selected/tail blocks hot (`ref_bits = 1`, `pin_epoch = cur_epoch`)
//   in parallel across all 256 threads.
// - Collects cold misses (`virt_to_gpu[vb] < 0`) into shared memory, prioritizing active tail
//   blocks first, then deduplicates and binds victim GPU slots via Clock-LRU in thread 0.
// - Emits `(virt_blk, gpu_slot)` copy descriptors into `d_promote_list[0..*d_promote_count)`.
template <bool Sparse>
__global__ void tiered_kv_promote_plan_kernel(
    TieredKvLayerView view,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ context_lens,
    const int32_t* __restrict__ block_tables,
    const int32_t* __restrict__ sel_blocks,
    const int32_t* __restrict__ sel_counts,
    PromotePair* __restrict__ d_promote_list,
    uint32_t* __restrict__ d_promote_count,
    int T, int num_seqs, int max_blocks_per_seq,
    int block_size, int cr, int block_topk, int max_promotes
) {
    const int tid = threadIdx.x;
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_wrapped;
    __shared__ uint32_t s_cold_cnt;
    __shared__ int32_t s_cold_queue[PROMOTE_MAX_COLD_QUEUE];

    if (tid == 0) {
        uint32_t ep = (*view.cur_epoch) + 1u;
        uint32_t wrapped = 0u;
        if (ep == 0u) {
            ep = 1u;
            wrapped = 1u;
        }
        *view.cur_epoch = ep;
        *d_promote_count = 0u;
        s_epoch = ep;
        s_wrapped = wrapped;
        s_cold_cnt = 0u;
    }
    __syncthreads();
    if (s_wrapped != 0u) {
        for (int g = tid; g < view.num_gpu_blocks; g += blockDim.x) {
            view.pin_epoch[g] = 0u;
        }
        __syncthreads();
    }

    const uint32_t epoch = s_epoch;
    const int n_virt = view.num_virt_blocks;

    auto touch_block = [&](int32_t vb) {
        if (vb < 0 || vb >= n_virt) return;
        const int32_t g = view.virt_to_gpu[vb];
        if (g >= 0) {
            // Atomic hit updates avoid concurrent non-atomic stores when multiple pools/rows hit the same block.
            atomicExch(&view.ref_bits[g], 1u);
            atomicExch(&view.pin_epoch[g], epoch);
        } else {
            const uint32_t idx = atomicAdd(&s_cold_cnt, 1u);
            if (idx < static_cast<uint32_t>(PROMOTE_MAX_COLD_QUEUE)) {
                s_cold_queue[idx] = vb;
            }
        }
    };

    // 1. Always prioritize newly written / active tail blocks for every sequence so
    //    recent decode/verify tokens remain GPU-hot for write-through and tail attention.
    for (int s = 0; s < num_seqs; ++s) {
        const int q_start = static_cast<int>(query_starts[s]);
        const int q_end = static_cast<int>(query_starts[s + 1]);
        const int q_len = q_end - q_start;
        const int ctx_len = static_cast<int>(context_lens[s]);
        if (ctx_len <= 0 || q_len <= 0) continue;
        const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
        const int first_pos = max(0, ctx_len - q_len);
        const int blk_lo = first_pos / block_size;
        const int blk_hi = (ctx_len - 1) / block_size;
        // Cap tail scan per sequence for huge prefill chunks so cold queue retains room for QSA pools.
        const int tail_start = max(blk_lo, blk_hi - 63);
        for (int lb = tail_start + tid; lb <= blk_hi; lb += blockDim.x) {
            if (lb < max_blocks_per_seq) touch_block(bt[lb]);
        }
    }
    __syncthreads();

    // 2. Scan dense history or QSA-selected pools across active query rows.
    if constexpr (!Sparse) {
        for (int s = 0; s < num_seqs; ++s) {
            const int ctx_len = static_cast<int>(context_lens[s]);
            if (ctx_len <= 0) continue;
            const int num_blks = min(max_blocks_per_seq, (ctx_len + block_size - 1) / block_size);
            const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
            for (int lb = tid; lb < num_blks; lb += blockDim.x) {
                touch_block(bt[lb]);
            }
        }
    } else {
        // For decode/verify (T <= 32), inspect every query token. For large prefill chunks (T > 32),
        // sample strided query rows so the shared working set is promoted in bounded time while any
        // unpromoted cold blocks read seamlessly from mapped host memory.
        const int row_count = min(T, PROMOTE_MAX_QUERY_ROWS);
        const int row_stride = (T <= PROMOTE_MAX_QUERY_ROWS) ? 1 : max(1, T / PROMOTE_MAX_QUERY_ROWS);
        for (int r = 0; r < row_count; ++r) {
            const int t = (r == row_count - 1) ? (T - 1) : (r * row_stride);
            int s = 0;
            while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
            const int q_end = static_cast<int>(query_starts[s + 1]);
            const int ctx_len = static_cast<int>(context_lens[s]);
            const int attend_len = ctx_len - (q_end - 1 - t);
            if (attend_len <= 0) continue;
            const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
            const int n_sel = sel_counts[t];
            if (n_sel < 0) {
                // Dense fallback below QSA sparse threshold (<= 2051 tokens -> <= 129 blocks).
                const int num_blks = min(max_blocks_per_seq, (attend_len + block_size - 1) / block_size);
                for (int lb = tid; lb < num_blks; lb += blockDim.x) {
                    touch_block(bt[lb]);
                }
            } else {
                const int capped_sel = min(n_sel, block_topk);
                const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
                for (int k = tid; k < capped_sel; k += blockDim.x) {
                    const int kv_pos = sb[k] * cr;
                    const int lb = (block_size == 16) ? (kv_pos >> 4) : (kv_pos / block_size);
                    if (lb >= 0 && lb < max_blocks_per_seq) {
                        touch_block(bt[lb]);
                    }
                }
            }
        }
    }
    __syncthreads();

    // 3. Single-thread Clock-LRU victim allocation & O(1) deduplication over cold misses.
    if (tid == 0) {
        const uint32_t cold_n = min(s_cold_cnt, static_cast<uint32_t>(PROMOTE_MAX_COLD_QUEUE));
        const int cap = min(max_promotes, view.num_gpu_blocks);
        const TieredSlotTableView tab = view.table();
        uint32_t hand = *view.clock_hand;
        int num_promotes = 0;

        for (uint32_t i = 0; i < cold_n && num_promotes < cap; ++i) {
            const int32_t vb = s_cold_queue[i];
            // Deduplicate: an earlier occurrence in s_cold_queue may have already promoted `vb`.
            if (view.virt_to_gpu[vb] >= 0) continue;
            const int slot = clock_claim_slot(tab, vb, epoch, hand);
            if (slot < 0) break; // All GPU slots are pinned for this step; fallback to mapped host.
            d_promote_list[num_promotes++] = PromotePair{vb, slot};
        }
        *view.clock_hand = hand;
        *d_promote_count = static_cast<uint32_t>(num_promotes);
    }
}

// Step B: Coalesced 128-bit `uint4` H2D copy of promoted blocks (Host Mapped -> GPU HBM).
// Grid: fixed (e.g. PROMOTE_COPY_GRID), Block: 256 -> 100% CUDA Graph compatible.
__global__ void tiered_kv_promote_copy_kernel(
    TieredKvLayerView view,
    const PromotePair* __restrict__ promote_list,
    const uint32_t* __restrict__ promote_count,
    int u4_per_plane_block
) {
    const uint32_t count = *promote_count;
    if (count == 0u) return;

    const int tid = threadIdx.x;
    const int stride = blockDim.x;
    const size_t total_u4 = static_cast<size_t>(u4_per_plane_block);

    for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
        const PromotePair p = promote_list[i];
        const uint4* __restrict__ src_k =
            reinterpret_cast<const uint4*>(view.host_k) + static_cast<size_t>(p.virt_slot) * total_u4;
        uint4* __restrict__ dst_k =
            reinterpret_cast<uint4*>(view.gpu_k) + static_cast<size_t>(p.gpu_slot) * total_u4;
        const uint4* __restrict__ src_v =
            reinterpret_cast<const uint4*>(view.host_v) + static_cast<size_t>(p.virt_slot) * total_u4;
        uint4* __restrict__ dst_v =
            reinterpret_cast<uint4*>(view.gpu_v) + static_cast<size_t>(p.gpu_slot) * total_u4;

        for (size_t u = static_cast<size_t>(tid); u < total_u4; u += static_cast<size_t>(stride)) {
            dst_k[u] = src_k[u];
        }
        for (size_t u = static_cast<size_t>(tid); u < total_u4; u += static_cast<size_t>(stride)) {
            dst_v[u] = src_v[u];
        }
    }
}

// Invalidates GPU hot cache entries for mutated virtual blocks (CoW copy destinations,
// Strata reload destinations, or block reuse) across an array of tiered KV layers.
// Grid: (ceil(count / 256), num_layers), Block: 256.
__global__ void tiered_kv_invalidate_layers_kernel(
    const TieredKvLayerView* __restrict__ views,
    int num_layers,
    const uint32_t* __restrict__ virt_blocks,
    int count
) {
    const int layer_idx = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (layer_idx >= num_layers || idx >= count) return;

    const TieredKvLayerView view = views[layer_idx];
    const uint32_t vb = virt_blocks[idx];
    if (vb >= static_cast<uint32_t>(view.num_virt_blocks)) return;

    const int32_t slot = atomicExch(&view.virt_to_gpu[vb], -1);
    if (slot >= 0) {
        view.gpu_to_virt[slot] = -1;
        view.ref_bits[slot] = 0u;
        view.pin_epoch[slot] = 0u;
    }
}

// ============================================================================
// Host-Side RAII Owners (Zero-Leak, Fast-Fail)
// ============================================================================

inline void check_tiered_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// Queries Linux /proc/meminfo MemAvailable in bytes (returns 0 if unreadable).
inline uint64_t query_host_available_bytes() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0ULL;
    char line[256];
    uint64_t avail_kb = 0ULL;
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            unsigned long long val = 0ULL;
            if (std::sscanf(line + 13, "%llu", &val) == 1) {
                avail_kb = static_cast<uint64_t>(val);
            }
            break;
        }
    }
    std::fclose(f);
    return avail_kb * 1024ULL;
}

// Fast-fail guard before pinning large Host Mapped KV backing buffers so invalid configs
// never pin all system RAM and trigger the OS OOM-killer.
inline void check_host_pinned_budget(size_t required_bytes) {
    if (required_bytes == 0) return;
    const uint64_t avail = query_host_available_bytes();
    if (avail == 0ULL) return;
    // Keep at least 15% of MemAvailable unpinned for OS, process heap, and page cache.
    const uint64_t safe_budget = (avail / 100ULL) * 85ULL;
    if (static_cast<uint64_t>(required_bytes) > safe_budget) {
        const uint64_t mib = 1024ULL * 1024ULL;
        throw std::runtime_error(
            "tiered KV host pinned allocation requires " +
            std::to_string((required_bytes + mib - 1) / mib) +
            " MiB, exceeding safe host memory budget (" +
            std::to_string(safe_budget / mib) + " MiB of " +
            std::to_string(avail / mib) + " MiB MemAvailable)");
    }
}

struct TieredPromoteScratch {
    PromotePair* d_list = nullptr;
    uint32_t* d_count = nullptr;
    int capacity = 0;

    TieredPromoteScratch() = default;
    ~TieredPromoteScratch() { reset(); }
    TieredPromoteScratch(const TieredPromoteScratch&) = delete;
    TieredPromoteScratch& operator=(const TieredPromoteScratch&) = delete;
    TieredPromoteScratch(TieredPromoteScratch&& o) noexcept
        : d_list(o.d_list), d_count(o.d_count), capacity(o.capacity) {
        o.d_list = nullptr;
        o.d_count = nullptr;
        o.capacity = 0;
    }
    TieredPromoteScratch& operator=(TieredPromoteScratch&& o) noexcept {
        if (this != &o) {
            reset();
            d_list = o.d_list;
            d_count = o.d_count;
            capacity = o.capacity;
            o.d_list = nullptr;
            o.d_count = nullptr;
            o.capacity = 0;
        }
        return *this;
    }

    void reset() {
        if (d_list) { cudaFree(d_list); d_list = nullptr; }
        if (d_count) { cudaFree(d_count); d_count = nullptr; }
        capacity = 0;
    }

    void ensure(int max_promotes) {
        if (max_promotes <= 0) return;
        if (d_list && d_count && capacity >= max_promotes) return;
        reset();
        check_tiered_cuda(cudaMalloc(&d_list, static_cast<size_t>(max_promotes) * sizeof(PromotePair)),
                          "alloc tiered promote list");
        cudaError_t err = cudaMalloc(&d_count, sizeof(uint32_t));
        if (err != cudaSuccess) {
            cudaFree(d_list);
            d_list = nullptr;
            check_tiered_cuda(err, "alloc tiered promote count");
        }
        capacity = max_promotes;
    }
};

struct TieredKvLayer {
    void* host_k_ptr = nullptr;
    void* host_v_ptr = nullptr;
    qwen4_kv::QuantTileD256* host_k_dev = nullptr;
    qwen4_kv::QuantTileD256* host_v_dev = nullptr;
    qwen4_kv::QuantTileD256* gpu_k = nullptr;
    qwen4_kv::QuantTileD256* gpu_v = nullptr;
    int32_t* virt_to_gpu = nullptr;
    int32_t* gpu_to_virt = nullptr;
    uint32_t* ref_bits = nullptr;
    uint32_t* pin_epoch = nullptr;
    uint32_t* clock_hand = nullptr;
    uint32_t* cur_epoch = nullptr;
    int num_gpu_blocks = 0;
    int num_virt_blocks = 0;
    int num_kv_heads = 0;
    int block_size = 0;
    size_t gpu_bytes = 0;
    size_t host_bytes = 0;

    TieredKvLayer() = default;
    ~TieredKvLayer() { reset(); }
    TieredKvLayer(const TieredKvLayer&) = delete;
    TieredKvLayer& operator=(const TieredKvLayer&) = delete;
    TieredKvLayer(TieredKvLayer&& o) noexcept
        : host_k_ptr(o.host_k_ptr), host_v_ptr(o.host_v_ptr),
          host_k_dev(o.host_k_dev), host_v_dev(o.host_v_dev),
          gpu_k(o.gpu_k), gpu_v(o.gpu_v),
          virt_to_gpu(o.virt_to_gpu), gpu_to_virt(o.gpu_to_virt),
          ref_bits(o.ref_bits), pin_epoch(o.pin_epoch),
          clock_hand(o.clock_hand), cur_epoch(o.cur_epoch),
          num_gpu_blocks(o.num_gpu_blocks), num_virt_blocks(o.num_virt_blocks),
          num_kv_heads(o.num_kv_heads), block_size(o.block_size),
          gpu_bytes(o.gpu_bytes), host_bytes(o.host_bytes) {
        o.host_k_ptr = nullptr;
        o.host_v_ptr = nullptr;
        o.host_k_dev = nullptr;
        o.host_v_dev = nullptr;
        o.gpu_k = nullptr;
        o.gpu_v = nullptr;
        o.virt_to_gpu = nullptr;
        o.gpu_to_virt = nullptr;
        o.ref_bits = nullptr;
        o.pin_epoch = nullptr;
        o.clock_hand = nullptr;
        o.cur_epoch = nullptr;
        o.num_gpu_blocks = 0;
        o.num_virt_blocks = 0;
        o.num_kv_heads = 0;
        o.block_size = 0;
        o.gpu_bytes = 0;
        o.host_bytes = 0;
    }
    TieredKvLayer& operator=(TieredKvLayer&& o) noexcept {
        if (this != &o) {
            reset();
            new (this) TieredKvLayer(std::move(o));
        }
        return *this;
    }

    void reset() {
        if (host_k_ptr) { cudaFreeHost(host_k_ptr); host_k_ptr = nullptr; }
        if (host_v_ptr) { cudaFreeHost(host_v_ptr); host_v_ptr = nullptr; }
        host_k_dev = nullptr;
        host_v_dev = nullptr;
        if (gpu_k) { cudaFree(gpu_k); gpu_k = nullptr; }
        if (gpu_v) { cudaFree(gpu_v); gpu_v = nullptr; }
        if (virt_to_gpu) { cudaFree(virt_to_gpu); virt_to_gpu = nullptr; }
        if (gpu_to_virt) { cudaFree(gpu_to_virt); gpu_to_virt = nullptr; }
        if (ref_bits) { cudaFree(ref_bits); ref_bits = nullptr; }
        if (pin_epoch) { cudaFree(pin_epoch); pin_epoch = nullptr; }
        if (clock_hand) { cudaFree(clock_hand); clock_hand = nullptr; }
        if (cur_epoch) { cudaFree(cur_epoch); cur_epoch = nullptr; }
        num_gpu_blocks = 0;
        num_virt_blocks = 0;
        num_kv_heads = 0;
        block_size = 0;
        gpu_bytes = 0;
        host_bytes = 0;
    }

    void init(uint32_t virt_blocks, uint32_t gpu_blocks, uint32_t nkv, uint32_t blk_size, cudaStream_t stream) {
        reset();
        if (virt_blocks == 0 || gpu_blocks == 0 || gpu_blocks > virt_blocks || nkv == 0 || blk_size == 0) {
            throw std::runtime_error("invalid TieredKvLayer geometry");
        }
        try {
            const size_t plane_host_bytes = qwen4_kv::kv_layer_bytes(virt_blocks, nkv, blk_size, qwen4_kv::HEAD_DIM, true);
            const size_t plane_gpu_bytes = qwen4_kv::kv_layer_bytes(gpu_blocks, nkv, blk_size, qwen4_kv::HEAD_DIM, true);

            check_tiered_cuda(cudaHostAlloc(&host_k_ptr, plane_host_bytes, cudaHostAllocMapped),
                              "alloc tiered KV host_k");
            check_tiered_cuda(cudaHostAlloc(&host_v_ptr, plane_host_bytes, cudaHostAllocMapped),
                              "alloc tiered KV host_v");
            void* hk_dp = nullptr;
            void* hv_dp = nullptr;
            check_tiered_cuda(cudaHostGetDevicePointer(&hk_dp, host_k_ptr, 0),
                              "map tiered KV host_k device pointer");
            check_tiered_cuda(cudaHostGetDevicePointer(&hv_dp, host_v_ptr, 0),
                              "map tiered KV host_v device pointer");
            host_k_dev = static_cast<qwen4_kv::QuantTileD256*>(hk_dp);
            host_v_dev = static_cast<qwen4_kv::QuantTileD256*>(hv_dp);

            check_tiered_cuda(cudaMalloc(&gpu_k, plane_gpu_bytes), "alloc tiered KV gpu_k");
            check_tiered_cuda(cudaMalloc(&gpu_v, plane_gpu_bytes), "alloc tiered KV gpu_v");

            const size_t v2g_bytes = static_cast<size_t>(virt_blocks) * sizeof(int32_t);
            const size_t g2v_bytes = static_cast<size_t>(gpu_blocks) * sizeof(int32_t);
            const size_t ref_bytes = static_cast<size_t>(gpu_blocks) * sizeof(uint32_t);
            const size_t ep_bytes = static_cast<size_t>(gpu_blocks) * sizeof(uint32_t);

            check_tiered_cuda(cudaMalloc(&virt_to_gpu, v2g_bytes), "alloc tiered virt_to_gpu");
            check_tiered_cuda(cudaMalloc(&gpu_to_virt, g2v_bytes), "alloc tiered gpu_to_virt");
            check_tiered_cuda(cudaMalloc(&ref_bits, ref_bytes), "alloc tiered ref_bits");
            check_tiered_cuda(cudaMalloc(&pin_epoch, ep_bytes), "alloc tiered pin_epoch");
            check_tiered_cuda(cudaMalloc(&clock_hand, sizeof(uint32_t)), "alloc tiered clock_hand");
            check_tiered_cuda(cudaMalloc(&cur_epoch, sizeof(uint32_t)), "alloc tiered cur_epoch");

            // Initialize mapping tables to -1 (0xFF bytes == -1 for int32_t) and counters to 0.
            check_tiered_cuda(cudaMemsetAsync(virt_to_gpu, 0xFF, v2g_bytes, stream), "init virt_to_gpu");
            check_tiered_cuda(cudaMemsetAsync(gpu_to_virt, 0xFF, g2v_bytes, stream), "init gpu_to_virt");
            check_tiered_cuda(cudaMemsetAsync(ref_bits, 0, ref_bytes, stream), "init ref_bits");
            check_tiered_cuda(cudaMemsetAsync(pin_epoch, 0, ep_bytes, stream), "init pin_epoch");
            check_tiered_cuda(cudaMemsetAsync(clock_hand, 0, sizeof(uint32_t), stream), "init clock_hand");
            check_tiered_cuda(cudaMemsetAsync(cur_epoch, 0, sizeof(uint32_t), stream), "init cur_epoch");

            num_gpu_blocks = static_cast<int>(gpu_blocks);
            num_virt_blocks = static_cast<int>(virt_blocks);
            num_kv_heads = static_cast<int>(nkv);
            block_size = static_cast<int>(blk_size);
            gpu_bytes = 2 * plane_gpu_bytes + v2g_bytes + g2v_bytes + ref_bytes + ep_bytes + 2 * sizeof(uint32_t);
            host_bytes = 2 * plane_host_bytes;
        } catch (...) {
            reset();
            throw;
        }
    }

    TieredKvLayerView view() const {
        return TieredKvLayerView{
            gpu_k, gpu_v, host_k_dev, host_v_dev,
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch,
            num_gpu_blocks, num_virt_blocks
        };
    }

    int u4_per_plane_block() const {
        return num_kv_heads * block_size * static_cast<int>(sizeof(qwen4_kv::QuantTileD256) / sizeof(uint4));
    }
};

// Launches Step A (promote plan) + Step B (coalesced uint4 H2D copy) on `stream`.
// 100% GPU-autonomous and CUDA Graph safe.
inline void launch_promote_kv(
    cudaStream_t stream,
    const TieredKvLayerView& view,
    TieredPromoteScratch& scratch,
    const uint32_t* query_starts,
    const uint32_t* context_lens,
    const int32_t* block_tables,
    const int32_t* sel_blocks,
    const int32_t* sel_counts,
    int T, int num_seqs, int max_blocks_per_seq,
    int num_kv_heads, int block_size, int cr, int block_topk,
    bool use_qsa_sparse
) {
    const int max_promotes = std::min(scratch.capacity, view.num_gpu_blocks);
    if (use_qsa_sparse) {
        tiered_kv_promote_plan_kernel<true><<<1, 256, 0, stream>>>(
            view, query_starts, context_lens, block_tables, sel_blocks, sel_counts,
            scratch.d_list, scratch.d_count,
            T, num_seqs, max_blocks_per_seq, block_size, cr, block_topk, max_promotes);
    } else {
        tiered_kv_promote_plan_kernel<false><<<1, 256, 0, stream>>>(
            view, query_starts, context_lens, block_tables, nullptr, nullptr,
            scratch.d_list, scratch.d_count,
            T, num_seqs, max_blocks_per_seq, block_size, cr, block_topk, max_promotes);
    }
    check_tiered_cuda(cudaGetLastError(), "tiered_kv_promote_plan_kernel");

    const int u4_per_plane = num_kv_heads * block_size *
        static_cast<int>(sizeof(qwen4_kv::QuantTileD256) / sizeof(uint4));
    tiered_kv_promote_copy_kernel<<<PROMOTE_COPY_GRID, 256, 0, stream>>>(
        view, scratch.d_list, scratch.d_count, u4_per_plane);
    check_tiered_cuda(cudaGetLastError(), "tiered_kv_promote_copy_kernel");
}

// Ring-buffered async multi-layer GPU-slot invalidator for CoW copy & Strata reload.
class TieredKvInvalidator {
public:
    static constexpr size_t RING_SLOTS = 8;

    struct RingSlot {
        uint32_t* h_ids = nullptr;
        uint32_t* d_ids = nullptr;
        cudaEvent_t h2d_done = nullptr;
        size_t capacity = 0;
        bool in_flight = false;

        ~RingSlot() { destroy(); }
        void destroy() {
            if (in_flight && h2d_done) (void)cudaEventSynchronize(h2d_done);
            in_flight = false;
            if (h2d_done) { cudaEventDestroy(h2d_done); h2d_done = nullptr; }
            if (h_ids) { cudaFreeHost(h_ids); h_ids = nullptr; }
            if (d_ids) { cudaFree(d_ids); d_ids = nullptr; }
            capacity = 0;
        }
        void ensure(size_t need) {
            if (in_flight && h2d_done) {
                check_tiered_cuda(cudaEventSynchronize(h2d_done), "wait tiered invalidator H2D");
                in_flight = false;
            }
            if (!h2d_done) {
                check_tiered_cuda(cudaEventCreateWithFlags(&h2d_done, cudaEventDisableTiming),
                                  "create tiered invalidator event");
            }
            if (need <= capacity) return;
            if (h_ids) { cudaFreeHost(h_ids); h_ids = nullptr; }
            if (d_ids) { cudaFree(d_ids); d_ids = nullptr; }
            capacity = 0;
            const size_t cap = std::max<size_t>(need, 64);
            check_tiered_cuda(cudaMallocHost(&h_ids, cap * sizeof(uint32_t)), "alloc tiered inv h_ids");
            cudaError_t err = cudaMalloc(&d_ids, cap * sizeof(uint32_t));
            if (err != cudaSuccess) {
                cudaFreeHost(h_ids);
                h_ids = nullptr;
                check_tiered_cuda(err, "alloc tiered inv d_ids");
            }
            capacity = cap;
        }
    };

    TieredKvLayerView* d_views = nullptr;
    int num_layers = 0;
    RingSlot ring[RING_SLOTS];
    size_t cursor = 0;

    TieredKvInvalidator() = default;
    ~TieredKvInvalidator() { destroy(); }
    TieredKvInvalidator(const TieredKvInvalidator&) = delete;
    TieredKvInvalidator& operator=(const TieredKvInvalidator&) = delete;

    void destroy() {
        for (size_t i = 0; i < RING_SLOTS; ++i) ring[i].destroy();
        cursor = 0;
        if (d_views) { cudaFree(d_views); d_views = nullptr; }
        num_layers = 0;
    }

    void init(const std::vector<TieredKvLayerView>& views) {
        destroy();
        if (views.empty()) return;
        const size_t bytes = views.size() * sizeof(TieredKvLayerView);
        check_tiered_cuda(cudaMalloc(&d_views, bytes), "alloc tiered invalidator views");
        cudaError_t err = cudaMemcpy(d_views, views.data(), bytes, cudaMemcpyHostToDevice);
        if (err != cudaSuccess) {
            cudaFree(d_views);
            d_views = nullptr;
            check_tiered_cuda(err, "upload tiered invalidator views");
        }
        num_layers = static_cast<int>(views.size());
    }

    bool active() const { return d_views != nullptr && num_layers > 0; }

    void invalidate_async(cudaStream_t stream, const uint32_t* virt_blocks, size_t count) {
        if (!active() || count == 0) return;
        RingSlot& slot = ring[cursor];
        cursor = (cursor + 1) % RING_SLOTS;
        slot.ensure(count);
        for (size_t i = 0; i < count; ++i) slot.h_ids[i] = virt_blocks[i];
        check_tiered_cuda(cudaMemcpyAsync(slot.d_ids, slot.h_ids, count * sizeof(uint32_t),
                                          cudaMemcpyHostToDevice, stream),
                          "upload tiered invalidator block ids");
        cudaError_t ev_rc = cudaEventRecord(slot.h2d_done, stream);
        if (ev_rc != cudaSuccess) {
            // Drain the stream before throwing so slot.h_ids is never overwritten while an async H2D DMA is live.
            (void)cudaStreamSynchronize(stream);
            check_tiered_cuda(ev_rc, "record tiered invalidator H2D");
        }
        slot.in_flight = true;

        const dim3 grid(static_cast<unsigned>((count + 255) / 256), static_cast<unsigned>(num_layers));
        tiered_kv_invalidate_layers_kernel<<<grid, 256, 0, stream>>>(
            d_views, num_layers, slot.d_ids, static_cast<int>(count));
        check_tiered_cuda(cudaGetLastError(), "tiered_kv_invalidate_layers_kernel");
    }
};

// Shared production CoW block copy with tiered cache coherency:
// 1. Validate all src/dst virtual block indices (fast-fail before mutating any state).
// 2. Invalidate destination GPU hot slots FIRST on compute_stream so if invalidation fails,
//    Host backing remains untouched and consistent with GPU hot slots.
// 3. Copy authoritative planes on compute_stream.
template <typename KvPool, typename Invalidator = TieredKvInvalidator>
inline void tiered_cow_copy_blocks(
    cudaStream_t compute_stream,
    KvPool& kv_pool,
    Invalidator& invalidator,
    uint32_t num_virt_blocks,
    const uint32_t* src_blocks,
    const uint32_t* dst_blocks,
    size_t count
) {
    if (count == 0) return;
    for (size_t i = 0; i < count; ++i) {
        if (src_blocks[i] >= num_virt_blocks || dst_blocks[i] >= num_virt_blocks) {
            throw std::runtime_error("copy_kv_blocks block index out of range");
        }
    }
    if (invalidator.active()) {
        invalidator.invalidate_async(compute_stream, dst_blocks, count);
    }
    kv_pool.copy_blocks(compute_stream, src_blocks, dst_blocks, count);
}

// Shared production Strata L2 -> L1 reload with tiered cache coherency:
// 1. Validate all destination virtual block indices (fast-fail before mutating any state).
// 2. Invalidate destination GPU hot slots FIRST on compute_stream (strictly ordered before io_stream).
// 3. Enqueue async Strata reload on io_stream ordered after compute_stream.
template <typename KvPool, typename Invalidator = TieredKvInvalidator>
inline uint64_t tiered_strata_load_async(
    cudaStream_t compute_stream,
    KvPool& kv_pool,
    Invalidator& invalidator,
    uint32_t num_virt_blocks,
    const uint32_t* host_slots,
    const uint64_t* expected_gens,
    const uint32_t* gpu_blocks,
    size_t count
) {
    if (count == 0) throw std::runtime_error("load_kv_pages_async requires count > 0");
    for (size_t i = 0; i < count; ++i) {
        if (gpu_blocks[i] >= num_virt_blocks) {
            throw std::runtime_error("load_kv_pages_async block/slot index out of range");
        }
    }
    if (invalidator.active()) {
        invalidator.invalidate_async(compute_stream, gpu_blocks, count);
    }
    return kv_pool.load_async(compute_stream, host_slots, expected_gens, gpu_blocks, count);
}

} // namespace tiered_cache
