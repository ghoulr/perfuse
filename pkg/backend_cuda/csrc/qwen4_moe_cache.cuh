#pragma once

#include "tiered_slot_cache.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4_moe_cache {

// ============================================================================
// GPU-Autonomous Dynamic Clock-LRU MoE Expert Hot-Slot Cache
//
// Reuses tiered_cache::TieredSlotTableView and tiered_cache::clock_claim_slot
// to dynamically cache cold/swappable EXL3 MoE experts in a fixed-budget GPU
// hot-slot pool per layer.
//
// Invariants:
//   1. Every dynamic expert (initially cold or initially warm-filled) keeps an
//      immutable authoritative copy in Host Mapped Pinned Memory.
//   2. Eviction is O(1) with zero write-back: victim's ExpertPtrTable.trellis
//      pointers are immediately restored to its mapped host pointers.
//   3. Slots required by the current step are pinned (`pin_epoch == cur_epoch`)
//      before eviction; if all hot slots are pinned, remaining misses stay on
//      mapped host pointers for 100% mathematically lossless zero-copy fallback.
//   4. Fixed-grid plan + copy kernels perform zero CPU synchronization and are
//      100% CUDA Graph capturable and replayable.
// ============================================================================

constexpr size_t SLOT_ALIGN = 256;
constexpr int MAX_EXPERTS = 512;
constexpr int PROMOTE_COPY_GRID = 64;
constexpr uint32_t MAX_DYNAMIC_HOT_SLOTS = 64u;

__host__ __device__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + SLOT_ALIGN - 1u) & ~(SLOT_ALIGN - 1u);
}

struct ExpertPromoteDesc {
    int32_t expert_id;        // Cold miss expert promoted into `gpu_slot`
    int32_t victim_expert_id; // Evicted expert (-1 if `gpu_slot` was free)
    int32_t gpu_slot;         // Target hot slot in [0, num_gpu_slots)
};

// Shared POD view exposed for both in-layer decode/verify promotion and
// cross-layer prefetching on an auxiliary stream.
struct MoeExpertCacheLayerView {
    // Contiguous GPU hot-slot buffer: [num_gpu_slots, slot_stride_bytes].
    // Slot layout: [gate (256B aligned) | up (256B aligned) | down (256B aligned)].
    uint8_t* gpu_slots;
    size_t slot_stride_bytes;

    // Immutable mapped host trellis pointers for dynamic experts; nullptr for
    // permanently GPU-resident pinned experts.
    const uint32_t* const* host_gate; // [num_experts]
    const uint32_t* const* host_up;   // [num_experts]
    const uint32_t* const* host_down; // [num_experts]

    // Exact per-expert trellis byte sizes (16B-aligned, supports mixed EXL3 bitrates).
    const uint32_t* gate_bytes;       // [num_experts]
    const uint32_t* up_bytes;         // [num_experts]
    const uint32_t* down_bytes;       // [num_experts]

    // Device-side ExpertPtrTable.trellis arrays updated in-place on eviction/promotion.
    const uint32_t** ptr_gate;        // [num_experts]
    const uint32_t** ptr_up;          // [num_experts]
    const uint32_t** ptr_down;        // [num_experts]

    // Clock-LRU metadata compatible with tiered_cache::TieredSlotTableView.
    int32_t* virt_to_gpu;             // [num_experts], -1 if cold or permanently resident
    int32_t* gpu_to_virt;             // [num_gpu_slots], -1 if free
    uint32_t* ref_bits;               // [num_gpu_slots]
    uint32_t* pin_epoch;              // [num_gpu_slots]
    uint32_t* clock_hand;             // [1]
    uint32_t* cur_epoch;              // [1]

    int num_gpu_slots;
    int num_experts;

    __host__ __device__ __forceinline__ bool valid() const {
        return gpu_slots != nullptr && virt_to_gpu != nullptr &&
               num_gpu_slots > 0 && num_experts > 0;
    }

    __host__ __device__ __forceinline__ int32_t* expert_to_slot() const {
        return virt_to_gpu;
    }

    __host__ __device__ __forceinline__ tiered_cache::TieredSlotTableView table() const {
        return tiered_cache::TieredSlotTableView{
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch,
            num_gpu_slots, num_experts
        };
    }

    __device__ __forceinline__ size_t up_offset_for(int e) const {
        return align_up_256(static_cast<size_t>(gate_bytes[e]));
    }

    __device__ __forceinline__ size_t down_offset_for(int e) const {
        return up_offset_for(e) + align_up_256(static_cast<size_t>(up_bytes[e]));
    }
};

// ============================================================================
// GPU-Autonomous Plan & Copy Kernels (Zero CPU Sync, 100% CUDA Graph Safe)
// ============================================================================

// Step A: Pin all hit dynamic experts in parallel, deduplicate cold misses in
// a shared bitmask, claim victim slots via Clock-LRU, and immediately restore
// evicted victims' ExpertPtrTable.trellis pointers back to mapped host memory.
// Grid: 1, Block: 256.
__global__ void moe_expert_cache_plan_kernel(
    MoeExpertCacheLayerView view,
    const int32_t* __restrict__ topk_idx,
    ExpertPromoteDesc* __restrict__ d_promote_list,
    uint32_t* __restrict__ d_promote_count,
    uint32_t* __restrict__ d_copy_done,
    int num_routes,
    int max_promotes
) {
    constexpr int MASK_WORDS = MAX_EXPERTS / 32;
    const int tid = threadIdx.x;

    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_wrapped;
    __shared__ uint32_t s_cold_mask[MASK_WORDS];
    __shared__ int32_t s_prev_owner[MAX_EXPERTS];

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
    }
    if (tid < MASK_WORDS) {
        s_cold_mask[tid] = 0u;
    }
    for (int g = tid; g < view.num_gpu_slots; g += blockDim.x) {
        s_prev_owner[g] = view.gpu_to_virt[g];
    }
    __syncthreads();

    if (s_wrapped != 0u) {
        for (int g = tid; g < view.num_gpu_slots; g += blockDim.x) {
            view.pin_epoch[g] = 0u;
        }
        __syncthreads();
    }

    if (num_routes <= 0 || view.num_gpu_slots <= 0) return;

    const uint32_t epoch = s_epoch;
    const int n_exp = view.num_experts;

    // 1. Parallel hit-pinning and cold-miss collection.
    for (int i = tid; i < num_routes; i += blockDim.x) {
        const int32_t e = topk_idx[i];
        if (e < 0 || e >= n_exp) continue;
        if (view.host_gate[e] == nullptr) continue; // Permanently GPU-resident expert.
        const int32_t slot = view.virt_to_gpu[e];
        if (slot >= 0) {
            atomicExch(&view.ref_bits[slot], 1u);
            atomicExch(&view.pin_epoch[slot], epoch);
        } else {
            atomicOr(&s_cold_mask[e >> 5], 1u << (e & 31));
        }
    }
    __syncthreads();

    // 2. Single-thread Clock-LRU victim allocation over deduplicated cold misses.
    if (tid == 0) {
        const int cap = min(max_promotes, view.num_gpu_slots);
        const tiered_cache::TieredSlotTableView tab = view.table();
        uint32_t hand = *view.clock_hand;
        int num_promotes = 0;

        const int words = (n_exp + 31) >> 5;
        for (int w = 0; w < words && num_promotes < cap; ++w) {
            uint32_t mask = s_cold_mask[w];
            while (mask != 0u && num_promotes < cap) {
                const int bit = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                const int32_t e = (w << 5) + bit;
                if (e >= n_exp) break;

                const int slot = tiered_cache::clock_claim_slot(tab, e, epoch, hand);
                if (slot < 0) {
                    // All hot slots are pinned in `epoch`; remaining misses stay on
                    // mapped host pointers for lossless zero-copy fallback.
                    w = words;
                    break;
                }
                const int32_t victim = s_prev_owner[slot];
                if (victim >= 0) {
                    view.ptr_gate[victim] = view.host_gate[victim];
                    view.ptr_up[victim]   = view.host_up[victim];
                    view.ptr_down[victim] = view.host_down[victim];
                }
                d_promote_list[num_promotes] = ExpertPromoteDesc{e, victim, slot};
                d_copy_done[num_promotes] = 0u;
                ++num_promotes;
            }
        }
        *view.clock_hand = hand;
        *d_promote_count = static_cast<uint32_t>(num_promotes);
    }
}

__device__ __forceinline__ void copy_u4_strided(
    uint8_t* __restrict__ dst_bytes,
    const uint32_t* __restrict__ src_u32,
    uint32_t nbytes,
    size_t start_u4,
    size_t step_u4
) {
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(dst_bytes);
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(src_u32);
    const size_t total_u4 = static_cast<size_t>(nbytes) >> 4;
    for (size_t u = start_u4; u < total_u4; u += step_u4) {
        dst4[u] = src4[u];
    }
}

// Step B: Coalesced 128-bit `uint4` copy of promoted experts' gate/up/down
// trellis buffers from mapped host memory into assigned GPU hot slots, followed
// by publishing the new GPU slot pointers into ExpertPtrTable.trellis.
// Grid: fixed PROMOTE_COPY_GRID, Block: 256 -> 100% CUDA Graph compatible.
__global__ void moe_expert_cache_copy_kernel(
    MoeExpertCacheLayerView view,
    const ExpertPromoteDesc* __restrict__ promote_list,
    const uint32_t* __restrict__ promote_count,
    uint32_t* __restrict__ copy_done
) {
    const uint32_t count = *promote_count;
    if (count == 0u) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    if (count < gridDim.x) {
        // Cooperative multi-CTA copy per expert to saturate PCIe bandwidth when
        // only a handful of experts miss (common in decode/verify).
        const uint32_t item = blockIdx.x % count;
        const uint32_t sub_id = blockIdx.x / count;
        const uint32_t sub_cnt = (gridDim.x - 1u - item) / count + 1u;

        const ExpertPromoteDesc d = promote_list[item];
        const int32_t e = d.expert_id;
        uint8_t* slot_base = view.gpu_slots + static_cast<size_t>(d.gpu_slot) * view.slot_stride_bytes;
        uint8_t* dst_g = slot_base;
        uint8_t* dst_u = slot_base + view.up_offset_for(e);
        uint8_t* dst_d = slot_base + view.down_offset_for(e);

        const size_t start_u4 = static_cast<size_t>(sub_id) * bdim + tid;
        const size_t step_u4 = static_cast<size_t>(sub_cnt) * bdim;
        copy_u4_strided(dst_g, view.host_gate[e], view.gate_bytes[e], start_u4, step_u4);
        copy_u4_strided(dst_u, view.host_up[e], view.up_bytes[e], start_u4, step_u4);
        copy_u4_strided(dst_d, view.host_down[e], view.down_bytes[e], start_u4, step_u4);

        __syncthreads();
        if (tid == 0) {
            __threadfence();
            if (atomicAdd(&copy_done[item], 1u) + 1u == sub_cnt) {
                view.ptr_gate[e] = reinterpret_cast<const uint32_t*>(dst_g);
                view.ptr_up[e]   = reinterpret_cast<const uint32_t*>(dst_u);
                view.ptr_down[e] = reinterpret_cast<const uint32_t*>(dst_d);
            }
        }
        return;
    }

    for (uint32_t item = blockIdx.x; item < count; item += gridDim.x) {
        const ExpertPromoteDesc d = promote_list[item];
        const int32_t e = d.expert_id;
        uint8_t* slot_base = view.gpu_slots + static_cast<size_t>(d.gpu_slot) * view.slot_stride_bytes;
        uint8_t* dst_g = slot_base;
        uint8_t* dst_u = slot_base + view.up_offset_for(e);
        uint8_t* dst_d = slot_base + view.down_offset_for(e);

        copy_u4_strided(dst_g, view.host_gate[e], view.gate_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));
        copy_u4_strided(dst_u, view.host_up[e], view.up_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));
        copy_u4_strided(dst_d, view.host_down[e], view.down_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));

        __syncthreads();
        if (tid == 0) {
            view.ptr_gate[e] = reinterpret_cast<const uint32_t*>(dst_g);
            view.ptr_up[e]   = reinterpret_cast<const uint32_t*>(dst_u);
            view.ptr_down[e] = reinterpret_cast<const uint32_t*>(dst_d);
        }
        __syncthreads();
    }
}

// One-time warm-fill kernel executed during layer initialization to populate
// initially hot slots from mapped host memory and bind ExpertPtrTable.trellis.
// Grid: num_gpu_slots, Block: 256.
__global__ void moe_expert_cache_warmfill_kernel(MoeExpertCacheLayerView view) {
    const int slot = static_cast<int>(blockIdx.x);
    if (slot >= view.num_gpu_slots) return;
    const int32_t e = view.gpu_to_virt[slot];
    if (e < 0 || e >= view.num_experts) return;

    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    uint8_t* slot_base = view.gpu_slots + static_cast<size_t>(slot) * view.slot_stride_bytes;
    uint8_t* dst_g = slot_base;
    uint8_t* dst_u = slot_base + view.up_offset_for(e);
    uint8_t* dst_d = slot_base + view.down_offset_for(e);

    copy_u4_strided(dst_g, view.host_gate[e], view.gate_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));
    copy_u4_strided(dst_u, view.host_up[e], view.up_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));
    copy_u4_strided(dst_d, view.host_down[e], view.down_bytes[e], static_cast<size_t>(tid), static_cast<size_t>(bdim));

    __syncthreads();
    if (tid == 0) {
        view.ptr_gate[e] = reinterpret_cast<const uint32_t*>(dst_g);
        view.ptr_up[e]   = reinterpret_cast<const uint32_t*>(dst_u);
        view.ptr_down[e] = reinterpret_cast<const uint32_t*>(dst_d);
    }
}

// ============================================================================
// Host-Side RAII Owners (Zero-Leak, Fast-Fail)
// ============================================================================

// Exports the current GPU residency bitmask (`1` for permanently GPU-resident or
// currently cached dynamic experts, `0` for cold host-only experts).
// Grid: 1, Block: 256.
__global__ void moe_expert_cache_resident_mask_kernel(
    MoeExpertCacheLayerView view,
    uint8_t* __restrict__ out_mask
) {
    for (int e = threadIdx.x; e < view.num_experts; e += blockDim.x) {
        out_mask[e] = (view.host_gate[e] == nullptr || view.virt_to_gpu[e] >= 0) ? 1u : 0u;
    }
}

inline void launch_export_resident_mask(
    cudaStream_t stream,
    const MoeExpertCacheLayerView& view,
    uint8_t* out_mask
) {
    if (!view.valid() || !out_mask) return;
    moe_expert_cache_resident_mask_kernel<<<1, 256, 0, stream>>>(view, out_mask);
    tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_resident_mask_kernel");
}

// Plans an in-place restoration of the initial warm-filled hot slots so layer-grouped
// prefill can read those experts directly from GPU hot slots without extra staging VRAM.
// Slots already holding their initial expert are skipped with zero copies.
// Grid: 1, Block: 1.
__global__ void moe_expert_cache_restore_plan_kernel(
    MoeExpertCacheLayerView view,
    const int32_t* __restrict__ initial_g2v,
    ExpertPromoteDesc* __restrict__ d_promote_list,
    uint32_t* __restrict__ d_promote_count,
    uint32_t* __restrict__ d_copy_done
) {
    if (threadIdx.x != 0) return;
    const int n_slots = view.num_gpu_slots;
    // Pass 1: detach any slot whose current occupant does not match `initial_g2v[s]`.
    for (int s = 0; s < n_slots; ++s) {
        const int32_t cur = view.gpu_to_virt[s];
        const int32_t want = initial_g2v[s];
        if (cur != want) {
            if (cur >= 0) {
                view.virt_to_gpu[cur] = -1;
                view.ptr_gate[cur] = view.host_gate[cur];
                view.ptr_up[cur]   = view.host_up[cur];
                view.ptr_down[cur] = view.host_down[cur];
            }
            view.gpu_to_virt[s] = -1;
            view.ref_bits[s] = 0u;
            view.pin_epoch[s] = 0u;
        }
    }
    // Pass 2: schedule copies only for slots that are not already in place.
    uint32_t num_promotes = 0u;
    for (int s = 0; s < n_slots; ++s) {
        const int32_t want = initial_g2v[s];
        if (want >= 0 && view.gpu_to_virt[s] != want) {
            view.virt_to_gpu[want] = s;
            view.gpu_to_virt[s] = want;
            view.ref_bits[s] = 1u;
            view.pin_epoch[s] = 0u;
            d_promote_list[num_promotes] = ExpertPromoteDesc{want, -1, s};
            d_copy_done[num_promotes] = 0u;
            ++num_promotes;
        }
    }
    *d_promote_count = num_promotes;
}

struct MoeExpertCacheScratch {
    ExpertPromoteDesc* d_list = nullptr;
    uint32_t* d_count = nullptr;
    uint32_t* d_copy_done = nullptr;
    int capacity = 0;

    MoeExpertCacheScratch() = default;
    ~MoeExpertCacheScratch() { reset(); }
    MoeExpertCacheScratch(const MoeExpertCacheScratch&) = delete;
    MoeExpertCacheScratch& operator=(const MoeExpertCacheScratch&) = delete;

    void reset() {
        if (d_list) { cudaFree(d_list); d_list = nullptr; }
        if (d_count) { cudaFree(d_count); d_count = nullptr; }
        if (d_copy_done) { cudaFree(d_copy_done); d_copy_done = nullptr; }
        capacity = 0;
    }

    void ensure(int max_promotes = MAX_EXPERTS) {
        if (max_promotes <= 0) return;
        if (d_list && d_count && d_copy_done && capacity >= max_promotes) return;
        reset();
        try {
            tiered_cache::check_tiered_cuda(
                cudaMalloc(&d_list, static_cast<size_t>(max_promotes) * sizeof(ExpertPromoteDesc)),
                "alloc moe cache promote list");
            tiered_cache::check_tiered_cuda(
                cudaMalloc(&d_count, sizeof(uint32_t)),
                "alloc moe cache promote count");
            tiered_cache::check_tiered_cuda(
                cudaMalloc(&d_copy_done, static_cast<size_t>(max_promotes) * sizeof(uint32_t)),
                "alloc moe cache copy done counters");
            capacity = max_promotes;
        } catch (...) {
            reset();
            throw;
        }
    }
};

struct MoeExpertCacheLayer {
    uint8_t* gpu_slots = nullptr;
    uint8_t* meta_buf = nullptr;
    size_t slot_stride_bytes = 0;
    size_t gpu_bytes = 0;

    // Non-owning device pointers into `meta_buf`.
    const uint32_t** host_gate = nullptr;
    const uint32_t** host_up = nullptr;
    const uint32_t** host_down = nullptr;
    uint32_t* gate_bytes = nullptr;
    uint32_t* up_bytes = nullptr;
    uint32_t* down_bytes = nullptr;
    int32_t* virt_to_gpu = nullptr;
    int32_t* gpu_to_virt = nullptr;
    int32_t* initial_g2v = nullptr;
    uint32_t* ref_bits = nullptr;
    uint32_t* pin_epoch = nullptr;
    uint32_t* clock_hand = nullptr;
    uint32_t* cur_epoch = nullptr;

    // Non-owning device pointers into ExpertPtrTable.trellis.
    const uint32_t** ptr_gate = nullptr;
    const uint32_t** ptr_up = nullptr;
    const uint32_t** ptr_down = nullptr;

    // Host-side initial warm-slot lookup for layer-grouped prefill pointer binding.
    std::vector<int32_t> initial_slot_of_expert;
    std::vector<uint32_t> host_gate_bytes_;
    std::vector<uint32_t> host_up_bytes_;

    int num_gpu_slots = 0;
    int num_experts = 0;

    MoeExpertCacheLayer() = default;
    ~MoeExpertCacheLayer() { reset(); }
    MoeExpertCacheLayer(const MoeExpertCacheLayer&) = delete;
    MoeExpertCacheLayer& operator=(const MoeExpertCacheLayer&) = delete;
    MoeExpertCacheLayer(MoeExpertCacheLayer&& o) noexcept
        : gpu_slots(o.gpu_slots), meta_buf(o.meta_buf),
          slot_stride_bytes(o.slot_stride_bytes), gpu_bytes(o.gpu_bytes),
          host_gate(o.host_gate), host_up(o.host_up), host_down(o.host_down),
          gate_bytes(o.gate_bytes), up_bytes(o.up_bytes), down_bytes(o.down_bytes),
          virt_to_gpu(o.virt_to_gpu), gpu_to_virt(o.gpu_to_virt),
          initial_g2v(o.initial_g2v),
          ref_bits(o.ref_bits), pin_epoch(o.pin_epoch),
          clock_hand(o.clock_hand), cur_epoch(o.cur_epoch),
          ptr_gate(o.ptr_gate), ptr_up(o.ptr_up), ptr_down(o.ptr_down),
          initial_slot_of_expert(std::move(o.initial_slot_of_expert)),
          host_gate_bytes_(std::move(o.host_gate_bytes_)),
          host_up_bytes_(std::move(o.host_up_bytes_)),
          num_gpu_slots(o.num_gpu_slots), num_experts(o.num_experts) {
        o.clear_fields();
    }
    MoeExpertCacheLayer& operator=(MoeExpertCacheLayer&& o) noexcept {
        if (this != &o) {
            reset();
            new (this) MoeExpertCacheLayer(std::move(o));
        }
        return *this;
    }

    void clear_fields() noexcept {
        gpu_slots = nullptr;
        meta_buf = nullptr;
        slot_stride_bytes = 0;
        gpu_bytes = 0;
        host_gate = nullptr;
        host_up = nullptr;
        host_down = nullptr;
        gate_bytes = nullptr;
        up_bytes = nullptr;
        down_bytes = nullptr;
        virt_to_gpu = nullptr;
        gpu_to_virt = nullptr;
        initial_g2v = nullptr;
        ref_bits = nullptr;
        pin_epoch = nullptr;
        clock_hand = nullptr;
        cur_epoch = nullptr;
        ptr_gate = nullptr;
        ptr_up = nullptr;
        ptr_down = nullptr;
        initial_slot_of_expert.clear();
        host_gate_bytes_.clear();
        host_up_bytes_.clear();
        num_gpu_slots = 0;
        num_experts = 0;
    }

    void reset() {
        if (gpu_slots) cudaFree(gpu_slots);
        if (meta_buf) cudaFree(meta_buf);
        clear_fields();
    }

    bool active() const noexcept {
        return gpu_slots != nullptr && num_gpu_slots > 0 && num_experts > 0;
    }

    struct MetaLayout {
        size_t host_gate_off = 0;
        size_t host_up_off = 0;
        size_t host_down_off = 0;
        size_t gate_bytes_off = 0;
        size_t up_bytes_off = 0;
        size_t down_bytes_off = 0;
        size_t v2g_off = 0;
        size_t g2v_off = 0;
        size_t initial_g2v_off = 0;
        size_t ref_off = 0;
        size_t pin_off = 0;
        size_t hand_off = 0;
        size_t epoch_off = 0;
        size_t total_bytes = 0;
    };

    static MetaLayout compute_meta_layout(int num_experts, int num_gpu_slots) {
        auto bump = [](size_t& cur, size_t bytes, size_t align) {
            cur = (cur + align - 1u) & ~(align - 1u);
            size_t off = cur;
            cur += bytes;
            return off;
        };
        const size_t E = static_cast<size_t>(num_experts);
        const size_t N = static_cast<size_t>(num_gpu_slots);
        MetaLayout m{};
        size_t cur = 0;
        m.host_gate_off  = bump(cur, E * sizeof(const uint32_t*), 8);
        m.host_up_off    = bump(cur, E * sizeof(const uint32_t*), 8);
        m.host_down_off  = bump(cur, E * sizeof(const uint32_t*), 8);
        m.gate_bytes_off = bump(cur, E * sizeof(uint32_t), 4);
        m.up_bytes_off   = bump(cur, E * sizeof(uint32_t), 4);
        m.down_bytes_off = bump(cur, E * sizeof(uint32_t), 4);
        m.v2g_off        = bump(cur, E * sizeof(int32_t), 4);
        m.g2v_off        = bump(cur, N * sizeof(int32_t), 4);
        m.initial_g2v_off = bump(cur, N * sizeof(int32_t), 4);
        m.ref_off        = bump(cur, N * sizeof(uint32_t), 4);
        m.pin_off        = bump(cur, N * sizeof(uint32_t), 4);
        m.hand_off       = bump(cur, sizeof(uint32_t), 4);
        m.epoch_off      = bump(cur, sizeof(uint32_t), 4);
        m.total_bytes    = align_up_256(cur);
        return m;
    }

    static size_t metadata_bytes(int num_experts, int num_gpu_slots) {
        return compute_meta_layout(num_experts, num_gpu_slots).total_bytes;
    }

    void init(
        int n_experts,
        int n_gpu_slots,
        const std::vector<const uint32_t*>& h_host_gate,
        const std::vector<const uint32_t*>& h_host_up,
        const std::vector<const uint32_t*>& h_host_down,
        const std::vector<uint32_t>& h_gate_bytes,
        const std::vector<uint32_t>& h_up_bytes,
        const std::vector<uint32_t>& h_down_bytes,
        const uint32_t** d_ptr_gate,
        const uint32_t** d_ptr_up,
        const uint32_t** d_ptr_down,
        const std::vector<uint32_t>& initial_hot_experts,
        size_t budget_bytes,
        cudaStream_t stream
    ) {
        reset();
        if (n_experts <= 0 || n_experts > MAX_EXPERTS ||
            n_gpu_slots <= 0 || n_gpu_slots > n_experts ||
            !d_ptr_gate || !d_ptr_up || !d_ptr_down) {
            throw std::runtime_error("invalid MoeExpertCacheLayer geometry or pointer tables");
        }
        const size_t E = static_cast<size_t>(n_experts);
        if (h_host_gate.size() != E || h_host_up.size() != E || h_host_down.size() != E ||
            h_gate_bytes.size() != E || h_up_bytes.size() != E || h_down_bytes.size() != E) {
            throw std::runtime_error("mismatched MoeExpertCacheLayer descriptor lengths");
        }
        if (initial_hot_experts.size() > static_cast<size_t>(n_gpu_slots)) {
            throw std::runtime_error("initial_hot_experts exceeds num_gpu_slots");
        }

        size_t max_slot = 0;
        size_t dynamic_count = 0;
        for (size_t e = 0; e < E; ++e) {
            const bool is_dyn = (h_host_gate[e] != nullptr);
            if ((h_host_up[e] != nullptr) != is_dyn || (h_host_down[e] != nullptr) != is_dyn) {
                throw std::runtime_error("inconsistent host trellis presence for MoE expert");
            }
            if (!is_dyn) continue;
            if (h_gate_bytes[e] == 0 || h_up_bytes[e] == 0 || h_down_bytes[e] == 0 ||
                (h_gate_bytes[e] & 15u) != 0u || (h_up_bytes[e] & 15u) != 0u ||
                (h_down_bytes[e] & 15u) != 0u) {
                throw std::runtime_error("dynamic MoE expert trellis bytes must be non-zero and 16B-aligned");
            }
            if (((reinterpret_cast<uintptr_t>(h_host_gate[e]) |
                  reinterpret_cast<uintptr_t>(h_host_up[e]) |
                  reinterpret_cast<uintptr_t>(h_host_down[e])) & 15u) != 0u) {
                throw std::runtime_error("dynamic MoE expert mapped host trellis must be 16B-aligned");
            }
            const size_t need = align_up_256(h_gate_bytes[e]) +
                                align_up_256(h_up_bytes[e]) +
                                align_up_256(h_down_bytes[e]);
            max_slot = std::max(max_slot, need);
            ++dynamic_count;
        }
        if (dynamic_count == 0 || max_slot == 0) {
            throw std::runtime_error("MoeExpertCacheLayer requires at least one dynamic expert");
        }

        const MetaLayout ml = compute_meta_layout(n_experts, n_gpu_slots);
        if (max_slot > SIZE_MAX / static_cast<size_t>(n_gpu_slots)) {
            throw std::runtime_error("MoE expert cache GPU pool size overflow");
        }
        const size_t pool_bytes = static_cast<size_t>(n_gpu_slots) * max_slot;
        if (ml.total_bytes > SIZE_MAX - pool_bytes) {
            throw std::runtime_error("MoE expert cache total VRAM size overflow");
        }
        const size_t total_vram = pool_bytes + ml.total_bytes;
        if (budget_bytes > 0 && total_vram > budget_bytes) {
            throw std::runtime_error("MoE expert cache VRAM allocation exceeded planned budget");
        }

        // Build contiguous host image of metadata for a single H2D upload.
        std::vector<uint8_t> h_meta(ml.total_bytes, 0);
        std::memcpy(h_meta.data() + ml.host_gate_off, h_host_gate.data(), E * sizeof(const uint32_t*));
        std::memcpy(h_meta.data() + ml.host_up_off,   h_host_up.data(),   E * sizeof(const uint32_t*));
        std::memcpy(h_meta.data() + ml.host_down_off, h_host_down.data(), E * sizeof(const uint32_t*));
        std::memcpy(h_meta.data() + ml.gate_bytes_off, h_gate_bytes.data(), E * sizeof(uint32_t));
        std::memcpy(h_meta.data() + ml.up_bytes_off,   h_up_bytes.data(),   E * sizeof(uint32_t));
        std::memcpy(h_meta.data() + ml.down_bytes_off, h_down_bytes.data(), E * sizeof(uint32_t));

        auto* h_v2g = reinterpret_cast<int32_t*>(h_meta.data() + ml.v2g_off);
        auto* h_g2v = reinterpret_cast<int32_t*>(h_meta.data() + ml.g2v_off);
        auto* h_init_g2v = reinterpret_cast<int32_t*>(h_meta.data() + ml.initial_g2v_off);
        auto* h_ref = reinterpret_cast<uint32_t*>(h_meta.data() + ml.ref_off);
        std::fill(h_v2g, h_v2g + n_experts, -1);
        std::fill(h_g2v, h_g2v + n_gpu_slots, -1);
        std::fill(h_init_g2v, h_init_g2v + n_gpu_slots, -1);

        std::vector<int32_t> init_slot_map(E, -1);
        for (size_t s = 0; s < initial_hot_experts.size(); ++s) {
            const uint32_t e = initial_hot_experts[s];
            if (e >= static_cast<uint32_t>(n_experts) || h_host_gate[e] == nullptr || h_v2g[e] >= 0) {
                throw std::runtime_error("invalid or duplicate initial hot expert in MoeExpertCacheLayer");
            }
            h_v2g[e] = static_cast<int32_t>(s);
            h_g2v[s] = static_cast<int32_t>(e);
            h_init_g2v[s] = static_cast<int32_t>(e);
            h_ref[s] = 1u;
            init_slot_map[e] = static_cast<int32_t>(s);
        }

        try {
            tiered_cache::check_tiered_cuda(cudaMalloc(&gpu_slots, pool_bytes), "alloc moe cache gpu_slots");
            tiered_cache::check_tiered_cuda(cudaMalloc(&meta_buf, ml.total_bytes), "alloc moe cache meta_buf");

            // Upload metadata on the same stream as warmfill to avoid cross-stream
            // races on non-blocking streams, then synchronize before `h_meta` is destroyed.
            tiered_cache::check_tiered_cuda(
                cudaMemcpyAsync(meta_buf, h_meta.data(), ml.total_bytes, cudaMemcpyHostToDevice, stream),
                "upload moe cache metadata");

            host_gate  = reinterpret_cast<const uint32_t**>(meta_buf + ml.host_gate_off);
            host_up    = reinterpret_cast<const uint32_t**>(meta_buf + ml.host_up_off);
            host_down  = reinterpret_cast<const uint32_t**>(meta_buf + ml.host_down_off);
            gate_bytes = reinterpret_cast<uint32_t*>(meta_buf + ml.gate_bytes_off);
            up_bytes   = reinterpret_cast<uint32_t*>(meta_buf + ml.up_bytes_off);
            down_bytes = reinterpret_cast<uint32_t*>(meta_buf + ml.down_bytes_off);
            virt_to_gpu = reinterpret_cast<int32_t*>(meta_buf + ml.v2g_off);
            gpu_to_virt = reinterpret_cast<int32_t*>(meta_buf + ml.g2v_off);
            initial_g2v = reinterpret_cast<int32_t*>(meta_buf + ml.initial_g2v_off);
            ref_bits    = reinterpret_cast<uint32_t*>(meta_buf + ml.ref_off);
            pin_epoch   = reinterpret_cast<uint32_t*>(meta_buf + ml.pin_off);
            clock_hand  = reinterpret_cast<uint32_t*>(meta_buf + ml.hand_off);
            cur_epoch   = reinterpret_cast<uint32_t*>(meta_buf + ml.epoch_off);

            ptr_gate = d_ptr_gate;
            ptr_up   = d_ptr_up;
            ptr_down = d_ptr_down;
            slot_stride_bytes = max_slot;
            gpu_bytes = total_vram;
            num_gpu_slots = n_gpu_slots;
            num_experts = n_experts;
            initial_slot_of_expert = std::move(init_slot_map);
            host_gate_bytes_ = h_gate_bytes;
            host_up_bytes_ = h_up_bytes;

            if (!initial_hot_experts.empty()) {
                moe_expert_cache_warmfill_kernel<<<static_cast<unsigned>(n_gpu_slots), 256, 0, stream>>>(view());
                tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_warmfill_kernel");
            }
            tiered_cache::check_tiered_cuda(cudaStreamSynchronize(stream), "sync moe cache init");
        } catch (...) {
            reset();
            throw;
        }
    }

    int32_t initial_slot_of(int e) const noexcept {
        if (e < 0 || static_cast<size_t>(e) >= initial_slot_of_expert.size()) return -1;
        return initial_slot_of_expert[e];
    }

    const uint32_t* initial_slot_ptr(int e, size_t proj_idx) const noexcept {
        const int32_t slot = initial_slot_of(e);
        if (slot < 0 || !gpu_slots) return nullptr;
        uint8_t* base = gpu_slots + static_cast<size_t>(slot) * slot_stride_bytes;
        if (proj_idx == 0) return reinterpret_cast<const uint32_t*>(base);
        const size_t up_off = align_up_256(static_cast<size_t>(host_gate_bytes_[e]));
        if (proj_idx == 1) return reinterpret_cast<const uint32_t*>(base + up_off);
        const size_t down_off = up_off + align_up_256(static_cast<size_t>(host_up_bytes_[e]));
        return reinterpret_cast<const uint32_t*>(base + down_off);
    }

    void restore_initial_async(cudaStream_t stream, MoeExpertCacheScratch& scratch) const {
        if (!active() || !initial_g2v) return;
        if (!scratch.d_list || !scratch.d_count || !scratch.d_copy_done ||
            scratch.capacity < num_gpu_slots) {
            throw std::runtime_error("MoeExpertCacheScratch not initialized for restore_initial_async");
        }
        const MoeExpertCacheLayerView v = view();
        moe_expert_cache_restore_plan_kernel<<<1, 1, 0, stream>>>(
            v, initial_g2v, scratch.d_list, scratch.d_count, scratch.d_copy_done);
        tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_restore_plan_kernel");
        moe_expert_cache_copy_kernel<<<PROMOTE_COPY_GRID, 256, 0, stream>>>(
            v, scratch.d_list, scratch.d_count, scratch.d_copy_done);
        tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_copy_kernel(restore)");
    }

    MoeExpertCacheLayerView view() const noexcept {
        return MoeExpertCacheLayerView{
            gpu_slots, slot_stride_bytes,
            host_gate, host_up, host_down,
            gate_bytes, up_bytes, down_bytes,
            ptr_gate, ptr_up, ptr_down,
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch,
            num_gpu_slots, num_experts
        };
    }
};

// Launches Step A (plan + victim restore) and Step B (coalesced uint4 promote
// copy + pointer publish) on `stream`. 100% GPU-autonomous and CUDA Graph safe.
inline void launch_promote_experts(
    cudaStream_t stream,
    const MoeExpertCacheLayerView& view,
    MoeExpertCacheScratch& scratch,
    const int32_t* topk_idx,
    int num_routes,
    int max_promotes = -1
) {
    if (!view.valid() || num_routes <= 0) return;
    if (!scratch.d_list || !scratch.d_count || !scratch.d_copy_done ||
        scratch.capacity < view.num_gpu_slots) {
        throw std::runtime_error("MoeExpertCacheScratch not initialized for layer slot capacity");
    }
    const int limit = std::min(view.num_gpu_slots, scratch.capacity);
    const int cap = (max_promotes >= 0) ? std::min(max_promotes, limit) : limit;

    moe_expert_cache_plan_kernel<<<1, 256, 0, stream>>>(
        view, topk_idx, scratch.d_list, scratch.d_count, scratch.d_copy_done,
        num_routes, cap);
    tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_plan_kernel");

    moe_expert_cache_copy_kernel<<<PROMOTE_COPY_GRID, 256, 0, stream>>>(
        view, scratch.d_list, scratch.d_count, scratch.d_copy_done);
    tiered_cache::check_tiered_cuda(cudaGetLastError(), "moe_expert_cache_copy_kernel");
}

} // namespace qwen4_moe_cache
