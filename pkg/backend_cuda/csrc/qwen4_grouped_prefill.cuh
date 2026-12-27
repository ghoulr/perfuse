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

namespace qwen4 {

namespace grouped_prefill {

inline void check_grouped_cuda(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
    }
}

constexpr size_t ALIGN_BYTES = 256;
constexpr uint32_t DEFAULT_MACRO_CHUNK_TOKENS = 16384u;
constexpr uint32_t MIN_MICRO_CHUNK_TOKENS = 1024u;
constexpr uint32_t MAX_MICRO_CHUNK_TOKENS = 4096u;
constexpr uint32_t TARGET_LAYERS_PER_GROUP = 8u;
constexpr uint32_t FP16_AUTO_MIN_OFFLOAD_PCT = 30u;
constexpr size_t MAX_DYNAMIC_STAGING_BYTES = 1024ULL * 1024ULL * 1024ULL;    // 1 GiB cap
constexpr size_t DYNAMIC_STAGING_VRAM_RESERVE = 768ULL * 1024ULL * 1024ULL; // 768 MiB headroom

// Auto-gating cost model:
// - With --int8-prefill, layer grouping unlocks resident INT8 MoE prefill and shortens
//   per-layer compute below column-major H2D latency, so it wins across all offload ratios.
// - With default FP16 prefill, column-major double-buffered prefetch already hides light
//   per-layer cold expert H2D behind layer compute without paying group-boundary FP32
//   stream D2H/H2D round-trips; only auto-enable when the offloaded expert share crosses
//   the PCIe overlap knee (>= FP16_AUTO_MIN_OFFLOAD_PCT).
inline bool should_auto_enable(bool int8_prefill, uint64_t offloaded_experts, uint64_t total_experts) {
    if (offloaded_experts == 0 || total_experts == 0) return false;
    if (int8_prefill) return true;
    return offloaded_experts * 100ULL >= total_experts * static_cast<uint64_t>(FP16_AUTO_MIN_OFFLOAD_PCT);
}

inline size_t align_up(size_t n, size_t align = ALIGN_BYTES) {
    if (n > SIZE_MAX - (align - 1)) {
        throw std::runtime_error("grouped prefill byte alignment overflow");
    }
    return (n + align - 1) & ~(align - 1);
}

struct LayerGroup {
    uint32_t layer_start = 0; // inclusive
    uint32_t layer_end = 0;   // exclusive
    size_t total_bytes = 0;   // aligned staging footprint for this group
};

// Greedy contiguous layer-group planner (MFlashKV Section 5).
// Partitions [0, num_layers) into the minimum number of contiguous groups such that
// each group's aligned cold-expert footprint fits inside `budget_bytes`.
// Degrades cleanly to 1 layer per group when each layer consumes most of the budget.
struct LayerGroupPlan {
    std::vector<LayerGroup> groups;
    std::vector<size_t> layer_offsets; // [num_layers] byte offset within its group's staging buffer
    size_t peak_group_bytes = 0;
    size_t total_expert_bytes = 0;

    bool valid() const noexcept { return !groups.empty(); }

    static LayerGroupPlan build(
        const std::vector<size_t>& layer_bytes,
        size_t budget_bytes,
        uint32_t max_layers_per_group = 0
    ) {
        LayerGroupPlan plan;
        const size_t n = layer_bytes.size();
        if (n == 0 || budget_bytes == 0) return plan;

        plan.layer_offsets.assign(n, 0);
        size_t cur_bytes = 0;
        uint32_t cur_start = 0;
        bool has_cur = false;

        for (size_t l = 0; l < n; ++l) {
            const size_t raw = layer_bytes[l];
            const size_t aligned = raw > 0 ? align_up(raw) : 0;
            if (aligned > budget_bytes) {
                return LayerGroupPlan{};
            }
            if (raw > SIZE_MAX - plan.total_expert_bytes) {
                throw std::runtime_error("grouped prefill total expert bytes overflow");
            }
            plan.total_expert_bytes += raw;

            const uint32_t cur_len = has_cur ? (static_cast<uint32_t>(l) - cur_start) : 0u;
            const bool fits_budget = has_cur && (aligned <= budget_bytes - cur_bytes);
            const bool fits_cap = (max_layers_per_group == 0) || (cur_len < max_layers_per_group);
            if (fits_budget && fits_cap) {
                plan.layer_offsets[l] = cur_bytes;
                cur_bytes += aligned;
                plan.groups.back().layer_end = static_cast<uint32_t>(l + 1);
                plan.groups.back().total_bytes = cur_bytes;
            } else {
                cur_start = static_cast<uint32_t>(l);
                plan.layer_offsets[l] = 0;
                cur_bytes = aligned;
                plan.groups.push_back(LayerGroup{cur_start, static_cast<uint32_t>(l + 1), cur_bytes});
                has_cur = true;
            }
            plan.peak_group_bytes = std::max(plan.peak_group_bytes, cur_bytes);
        }
        return plan;
    }

    // Returns true when layer-grouped prefill saves more PCIe expert H2D traffic than
    // the intermediate stream traffic across group boundaries.
    static bool is_beneficial(
        size_t total_tokens,
        size_t micro_chunk_tokens,
        size_t stream_row_bytes,
        size_t total_expert_bytes,
        size_t num_groups
    ) {
        if (total_tokens == 0 || micro_chunk_tokens == 0 || total_expert_bytes == 0 || num_groups == 0) {
            return false;
        }
        const size_t num_chunks = (total_tokens + micro_chunk_tokens - 1) / micro_chunk_tokens;
        if (num_chunks < 2) return false;
        if (num_groups == 1) return true;

        const uint64_t saved_expert_h2d =
            static_cast<uint64_t>(num_chunks - 1) * static_cast<uint64_t>(total_expert_bytes);
        const uint64_t streams_one_pass =
            static_cast<uint64_t>(total_tokens) * static_cast<uint64_t>(stream_row_bytes);
        const uint64_t boundary_streams =
            static_cast<uint64_t>(num_groups - 1) * streams_one_pass;
        return saved_expert_h2d > boundary_streams;
    }
};

// Reusable pinned host buffer storing intermediate FP32 hyper-connection streams
// across layer-group boundaries, bounded by macro_chunk_tokens and guarded by
// fast-fail host available memory validation before pinning.
struct HostStreamsPool {
    void* ptr = nullptr;
    size_t capacity_bytes = 0;

    HostStreamsPool() = default;
    ~HostStreamsPool() { reset(); }
    HostStreamsPool(const HostStreamsPool&) = delete;
    HostStreamsPool& operator=(const HostStreamsPool&) = delete;

    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
        }
        capacity_bytes = 0;
    }

    // Ensures at least `needed_bytes` of pinned host memory, reusing existing allocation
    // when large enough. Performs fast-fail host budget check before pinning new memory.
    void ensure(size_t needed_bytes, size_t max_budget_bytes = 0) {
        if (needed_bytes == 0) return;
        if (max_budget_bytes > 0 && needed_bytes > max_budget_bytes) {
            throw std::runtime_error(
                "grouped prefill host streams request (" + std::to_string(needed_bytes) +
                " bytes) exceeds macro-chunk host memory cap (" +
                std::to_string(max_budget_bytes) + " bytes)");
        }
        if (ptr && capacity_bytes >= needed_bytes) return;

        // Check host memory budget for the net additional pinned allocation before pinning.
        const size_t check_bytes = needed_bytes > capacity_bytes ? needed_bytes : 0;
        if (check_bytes > 0) {
            tiered_cache::check_host_pinned_budget(check_bytes);
        }
        reset();
        check_grouped_cuda(cudaHostAlloc(&ptr, needed_bytes, cudaHostAllocDefault),
                           "alloc grouped prefill host streams");
        capacity_bytes = needed_bytes;
    }

    float* row_ptr(size_t token_offset, size_t row_floats) const {
        return static_cast<float*>(ptr) + token_offset * row_floats;
    }
};

struct GroupedPrefillConfig {
    uint32_t micro_chunk_override = 0;   // 0 = derive from OffloadPool::max_batch_tokens
    uint32_t macro_chunk_override = 0;   // 0 = DEFAULT_MACRO_CHUNK_TOKENS
    uint64_t staging_budget_override = 0;// 0 = auto (dynamic expansion or OffloadPool::expert_staging)
    int32_t force_mode = 0;              // 0 = auto, 1 = force on, -1 = disable
};

struct GroupedPrefillStats {
    uint64_t grouped_calls = 0;
    uint64_t grouped_expert_h2d_bytes = 0;
    uint32_t last_group_count = 0;
    uint32_t last_micro_chunks = 0;
};

// Per-micro-chunk device header (16-byte aligned) holding starts[2] = {0, ct} and context_len.
struct alignas(16) ChunkMetaHeader {
    uint32_t starts[2];
    uint32_t context_len;
    uint32_t _pad;
};

struct GroupedPrefillState {
    GroupedPrefillConfig config{};
    GroupedPrefillStats stats{};

    HostStreamsPool host_streams;

    // Transient GPU allocations released automatically once no grouped step is in flight.
    void* dynamic_staging_ptr = nullptr;
    size_t dynamic_staging_bytes = 0;
    void* alt_streams_ptr = nullptr;
    size_t alt_streams_bytes = 0;

    // Cached grouped trellis pointer tables for all layers (3 * E pointers per layer).
    void* h_trellis_ptrs = nullptr;
    size_t h_trellis_bytes = 0;
    void* d_trellis_ptrs = nullptr;
    size_t d_trellis_bytes = 0;
    const void* cached_staging_base = nullptr;
    size_t cached_staging_bytes = 0;
    LayerGroupPlan cached_plan;

    // Double-buffered per-step micro-chunk headers (16 bytes per chunk).
    ChunkMetaHeader* h_chunk_hdrs[2] = {nullptr, nullptr};
    size_t h_chunk_hdr_cap[2] = {0, 0};
    ChunkMetaHeader* d_chunk_hdrs[2] = {nullptr, nullptr};
    size_t d_chunk_hdr_cap[2] = {0, 0};

    // Constant 2-byte device array {0, 1} for per-chunk reset flags.
    uint8_t* d_reset_flags = nullptr;

    // Synchronization events.
    std::vector<cudaEvent_t> layer_ready;
    cudaEvent_t group_done = nullptr;
    cudaEvent_t streams_compute_done[2] = {nullptr, nullptr};
    cudaEvent_t streams_d2h_done[2] = {nullptr, nullptr};
    cudaEvent_t streams_h2d_done[2] = {nullptr, nullptr};

    // In-flight slot tracking so transient VRAM is freed cleanly on collect_step.
    bool slot_active[2] = {false, false};
    int inflight_count = 0;

    GroupedPrefillState() = default;
    ~GroupedPrefillState() { destroy(); }
    GroupedPrefillState(const GroupedPrefillState&) = delete;
    GroupedPrefillState& operator=(const GroupedPrefillState&) = delete;

    void release_transient_vram() {
        if (inflight_count > 0) return;
        if (dynamic_staging_ptr) {
            cudaFree(dynamic_staging_ptr);
            dynamic_staging_ptr = nullptr;
            dynamic_staging_bytes = 0;
            cached_staging_base = nullptr;
            cached_staging_bytes = 0;
        }
        if (alt_streams_ptr) {
            cudaFree(alt_streams_ptr);
            alt_streams_ptr = nullptr;
            alt_streams_bytes = 0;
        }
    }

    void destroy() {
        inflight_count = 0;
        slot_active[0] = slot_active[1] = false;
        release_transient_vram();
        host_streams.reset();
        if (h_trellis_ptrs) { cudaFreeHost(h_trellis_ptrs); h_trellis_ptrs = nullptr; h_trellis_bytes = 0; }
        if (d_trellis_ptrs) { cudaFree(d_trellis_ptrs); d_trellis_ptrs = nullptr; d_trellis_bytes = 0; }
        for (int i = 0; i < 2; ++i) {
            if (h_chunk_hdrs[i]) { cudaFreeHost(h_chunk_hdrs[i]); h_chunk_hdrs[i] = nullptr; h_chunk_hdr_cap[i] = 0; }
            if (d_chunk_hdrs[i]) { cudaFree(d_chunk_hdrs[i]); d_chunk_hdrs[i] = nullptr; d_chunk_hdr_cap[i] = 0; }
        }
        if (d_reset_flags) { cudaFree(d_reset_flags); d_reset_flags = nullptr; }
        for (auto& ev : layer_ready) { if (ev) cudaEventDestroy(ev); }
        layer_ready.clear();
        if (group_done) { cudaEventDestroy(group_done); group_done = nullptr; }
        for (int i = 0; i < 2; ++i) {
            if (streams_compute_done[i]) { cudaEventDestroy(streams_compute_done[i]); streams_compute_done[i] = nullptr; }
            if (streams_d2h_done[i]) { cudaEventDestroy(streams_d2h_done[i]); streams_d2h_done[i] = nullptr; }
            if (streams_h2d_done[i]) { cudaEventDestroy(streams_h2d_done[i]); streams_h2d_done[i] = nullptr; }
        }
    }

    void ensure_events_and_flags(size_t num_layers, cudaStream_t stream) {
        if (!d_reset_flags) {
            check_grouped_cuda(cudaMalloc(&d_reset_flags, 2), "alloc grouped reset flags");
            const uint8_t flags[2] = {0u, 1u};
            check_grouped_cuda(cudaMemcpyAsync(d_reset_flags, flags, 2, cudaMemcpyHostToDevice, stream),
                               "init grouped reset flags");
        }
        if (!group_done) {
            check_grouped_cuda(cudaEventCreateWithFlags(&group_done, cudaEventDisableTiming),
                               "create grouped group_done event");
        }
        for (int i = 0; i < 2; ++i) {
            if (!streams_compute_done[i]) {
                check_grouped_cuda(cudaEventCreateWithFlags(&streams_compute_done[i], cudaEventDisableTiming),
                                   "create grouped streams_compute_done event");
            }
            if (!streams_d2h_done[i]) {
                check_grouped_cuda(cudaEventCreateWithFlags(&streams_d2h_done[i], cudaEventDisableTiming),
                                   "create grouped streams_d2h_done event");
            }
            if (!streams_h2d_done[i]) {
                check_grouped_cuda(cudaEventCreateWithFlags(&streams_h2d_done[i], cudaEventDisableTiming),
                                   "create grouped streams_h2d_done event");
            }
        }
        if (layer_ready.size() < num_layers) {
            const size_t old_n = layer_ready.size();
            layer_ready.resize(num_layers, nullptr);
            for (size_t i = old_n; i < num_layers; ++i) {
                check_grouped_cuda(cudaEventCreateWithFlags(&layer_ready[i], cudaEventDisableTiming),
                                   "create grouped layer_ready event");
            }
        }
    }

    const uint8_t* reset_flag_ptr(bool reset) const noexcept {
        return d_reset_flags + (reset ? 1 : 0);
    }

    void ensure_chunk_headers(uint32_t slot_idx, size_t count) {
        if (count == 0) return;
        if (!h_chunk_hdrs[slot_idx] || h_chunk_hdr_cap[slot_idx] < count) {
            if (h_chunk_hdrs[slot_idx]) cudaFreeHost(h_chunk_hdrs[slot_idx]);
            h_chunk_hdrs[slot_idx] = nullptr;
            h_chunk_hdr_cap[slot_idx] = 0;
            check_grouped_cuda(cudaHostAlloc(&h_chunk_hdrs[slot_idx], count * sizeof(ChunkMetaHeader), cudaHostAllocDefault),
                               "alloc grouped host chunk headers");
            h_chunk_hdr_cap[slot_idx] = count;
        }
        if (!d_chunk_hdrs[slot_idx] || d_chunk_hdr_cap[slot_idx] < count) {
            if (d_chunk_hdrs[slot_idx]) cudaFree(d_chunk_hdrs[slot_idx]);
            d_chunk_hdrs[slot_idx] = nullptr;
            d_chunk_hdr_cap[slot_idx] = 0;
            check_grouped_cuda(cudaMalloc(&d_chunk_hdrs[slot_idx], count * sizeof(ChunkMetaHeader)),
                               "alloc grouped device chunk headers");
            d_chunk_hdr_cap[slot_idx] = count;
        }
    }

    void ensure_trellis_table_storage(size_t total_ptrs) {
        const size_t need = total_ptrs * sizeof(const uint32_t*);
        if (need == 0) return;
        if (!h_trellis_ptrs || h_trellis_bytes < need) {
            if (h_trellis_ptrs) cudaFreeHost(h_trellis_ptrs);
            h_trellis_ptrs = nullptr;
            h_trellis_bytes = 0;
            check_grouped_cuda(cudaHostAlloc(&h_trellis_ptrs, need, cudaHostAllocDefault),
                               "alloc grouped host trellis ptrs");
            h_trellis_bytes = need;
        }
        if (!d_trellis_ptrs || d_trellis_bytes < need) {
            if (d_trellis_ptrs) cudaFree(d_trellis_ptrs);
            d_trellis_ptrs = nullptr;
            d_trellis_bytes = 0;
            check_grouped_cuda(cudaMalloc(&d_trellis_ptrs, need),
                               "alloc grouped device trellis ptrs");
            d_trellis_bytes = need;
        }
    }

    void mark_slot_submitted(uint32_t slot_idx) {
        slot_idx &= 1u;
        if (!slot_active[slot_idx]) {
            slot_active[slot_idx] = true;
            ++inflight_count;
        }
    }

    void on_step_collected(uint32_t slot_idx) {
        slot_idx &= 1u;
        if (slot_active[slot_idx]) {
            slot_active[slot_idx] = false;
            if (inflight_count > 0) --inflight_count;
            if (inflight_count == 0) {
                release_transient_vram();
            }
        }
    }

    uint32_t resolve_micro_chunk(uint32_t offload_max_batch) const {
        if (config.micro_chunk_override > 0) return config.micro_chunk_override;
        const uint32_t base = offload_max_batch > 0 ? offload_max_batch : MIN_MICRO_CHUNK_TOKENS;
        return std::min<uint32_t>(std::max<uint32_t>(base, MIN_MICRO_CHUNK_TOKENS), MAX_MICRO_CHUNK_TOKENS);
    }

    uint32_t resolve_macro_chunk(uint32_t micro_chunk) const {
        const uint32_t raw = config.macro_chunk_override > 0
            ? config.macro_chunk_override : DEFAULT_MACRO_CHUNK_TOKENS;
        if (raw <= micro_chunk) return micro_chunk;
        return (raw / micro_chunk) * micro_chunk;
    }

    // Selects staging buffer and builds the LayerGroupPlan.
    // Reuses existing dynamic_staging while another grouped step is in flight.
    // Otherwise opportunistically expands staging up to TARGET_LAYERS_PER_GROUP (capped at
    // MAX_DYNAMIC_STAGING_BYTES) when ample free VRAM exists, falling back cleanly to
    // OffloadPool::expert_staging when VRAM is tight.
    bool select_staging_and_plan(
        const std::vector<size_t>& layer_bytes,
        void* base_staging_ptr,
        size_t base_staging_bytes,
        void*& out_staging_ptr,
        size_t& out_staging_bytes,
        LayerGroupPlan& out_plan
    ) {
        if (layer_bytes.empty() || !base_staging_ptr || base_staging_bytes == 0) return false;

        size_t max_layer_aligned = 0;
        size_t total_aligned = 0;
        for (size_t b : layer_bytes) {
            const size_t a = b > 0 ? align_up(b) : 0;
            max_layer_aligned = std::max(max_layer_aligned, a);
            total_aligned += a;
        }
        if (total_aligned == 0 || max_layer_aligned == 0) return false;

        // Explicit budget override (used by tests to verify 1-layer, 4-layer, 8-layer, etc. plans).
        if (config.staging_budget_override > 0) {
            const size_t req = static_cast<size_t>(config.staging_budget_override);
            if (req < max_layer_aligned) return false;
            out_plan = LayerGroupPlan::build(layer_bytes, req);
            if (!out_plan.valid()) return false;
            if (out_plan.peak_group_bytes <= base_staging_bytes) {
                out_staging_ptr = base_staging_ptr;
                out_staging_bytes = out_plan.peak_group_bytes;
                return true;
            }
            if (inflight_count == 0) {
                if (dynamic_staging_bytes < out_plan.peak_group_bytes) {
                    release_transient_vram();
                    check_grouped_cuda(cudaMalloc(&dynamic_staging_ptr, out_plan.peak_group_bytes),
                                       "alloc overridden grouped staging");
                    dynamic_staging_bytes = out_plan.peak_group_bytes;
                }
            }
            if (dynamic_staging_ptr && dynamic_staging_bytes >= out_plan.peak_group_bytes) {
                out_staging_ptr = dynamic_staging_ptr;
                out_staging_bytes = out_plan.peak_group_bytes;
                return true;
            }
            return false;
        }

        // Reuse active dynamic staging while another grouped step is in flight.
        if (inflight_count > 0 && dynamic_staging_ptr && dynamic_staging_bytes > base_staging_bytes) {
            out_plan = LayerGroupPlan::build(layer_bytes, dynamic_staging_bytes);
            if (out_plan.valid()) {
                out_staging_ptr = dynamic_staging_ptr;
                out_staging_bytes = dynamic_staging_bytes;
                return true;
            }
        }

        // Opportunistic dynamic expansion when idle and free VRAM has comfortable headroom.
        if (inflight_count == 0) {
            const size_t target_cap = std::min<size_t>(
                total_aligned,
                std::min<size_t>(static_cast<size_t>(TARGET_LAYERS_PER_GROUP) * max_layer_aligned,
                                 MAX_DYNAMIC_STAGING_BYTES));
            if (target_cap > base_staging_bytes) {
                size_t free_vram = 0, total_vram = 0;
                if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                    free_vram > DYNAMIC_STAGING_VRAM_RESERVE) {
                    const size_t usable = (free_vram - DYNAMIC_STAGING_VRAM_RESERVE) / 2;
                    const size_t desired = std::min(target_cap, usable);
                    if (desired > base_staging_bytes) {
                        LayerGroupPlan expanded = LayerGroupPlan::build(layer_bytes, desired);
                        if (expanded.valid() && expanded.peak_group_bytes > base_staging_bytes) {
                            if (dynamic_staging_ptr && dynamic_staging_bytes >= expanded.peak_group_bytes) {
                                out_plan = std::move(expanded);
                                out_staging_ptr = dynamic_staging_ptr;
                                out_staging_bytes = dynamic_staging_bytes;
                                return true;
                            }
                            if (dynamic_staging_ptr) {
                                cudaFree(dynamic_staging_ptr);
                                dynamic_staging_ptr = nullptr;
                                dynamic_staging_bytes = 0;
                                cached_staging_base = nullptr;
                                cached_staging_bytes = 0;
                            }
                            void* ptr = nullptr;
                            cudaError_t rc = cudaMalloc(&ptr, expanded.peak_group_bytes);
                            if (rc == cudaSuccess) {
                                dynamic_staging_ptr = ptr;
                                dynamic_staging_bytes = expanded.peak_group_bytes;
                                out_plan = std::move(expanded);
                                out_staging_ptr = dynamic_staging_ptr;
                                out_staging_bytes = dynamic_staging_bytes;
                                return true;
                            }
                            (void)cudaGetLastError(); // clear OOM and fall back to base_staging
                        }
                    }
                }
            }
        }

        // Fallback: reuse OffloadPool::expert_staging directly with zero extra VRAM.
        out_plan = LayerGroupPlan::build(layer_bytes, base_staging_bytes);
        if (!out_plan.valid()) return false;
        out_staging_ptr = base_staging_ptr;
        out_staging_bytes = base_staging_bytes;
        return true;
    }

    // Opportunistically allocates a second GPU streams buffer for overlapped D2H/H2D
    // when free VRAM allows; returns nullptr if VRAM is tight (falls back to single buffer).
    float* try_ensure_alt_streams(size_t streams_bytes) {
        if (streams_bytes == 0) return nullptr;
        if (alt_streams_ptr && alt_streams_bytes >= streams_bytes) {
            return static_cast<float*>(alt_streams_ptr);
        }
        if (inflight_count > 0) return nullptr;
        size_t free_vram = 0, total_vram = 0;
        if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess ||
            free_vram <= DYNAMIC_STAGING_VRAM_RESERVE + streams_bytes) {
            return nullptr;
        }
        if (alt_streams_ptr) {
            cudaFree(alt_streams_ptr);
            alt_streams_ptr = nullptr;
            alt_streams_bytes = 0;
        }
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, streams_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        alt_streams_ptr = ptr;
        alt_streams_bytes = streams_bytes;
        return static_cast<float*>(alt_streams_ptr);
    }
#ifdef PERFUSE_QWEN4_GROUPED_EXEC
    bool can_use(
        const qwen4::Engine& eng,
        const OffloadPool* offload,
        size_t T, size_t num_seqs, size_t vision_len,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        uint32_t& out_micro_chunk
    ) const {
        if (config.force_mode < 0) return false;
        if (num_seqs != 1 || vision_len != 0) return false;
        if (eng.capture_mtp_hidden || eng.dflash_num_taps > 0 || eng.export_layer_mask != 0) return false;
        if (!offload || offload->layers.empty() || !offload->expert_staging.ptr) return false;
        if (config.force_mode == 0) {
            const uint64_t total_experts =
                static_cast<uint64_t>(eng.model_cfg.num_hidden_layers) *
                static_cast<uint64_t>(eng.cfg.num_experts);
            if (!should_auto_enable(eng.model_cfg.int8_prefill != 0,
                                    offload->placement.experts, total_experts)) {
                return false;
            }
        }
        for (size_t i = 0; i < prev_sample_slots_len; ++i) {
            if (prev_sample_slots_ptr[i] >= 0) return false;
        }
        const uint32_t micro = resolve_micro_chunk(offload->max_batch_tokens);
        if (T <= micro) return false;

        std::vector<size_t> layer_bytes(eng.model_cfg.num_hidden_layers);
        size_t max_aligned = 0, total_aligned = 0;
        for (uint32_t l = 0; l < eng.model_cfg.num_hidden_layers; ++l) {
            layer_bytes[l] = offload->layers[l].bytes;
            const size_t a = layer_bytes[l] > 0 ? align_up(layer_bytes[l]) : 0;
            max_aligned = std::max(max_aligned, a);
            total_aligned += a;
        }
        if (total_aligned == 0 || max_aligned == 0) return false;
        const size_t min_budget = config.staging_budget_override > 0
            ? static_cast<size_t>(config.staging_budget_override)
            : offload->expert_staging.bytes;
        if (max_aligned > min_budget) return false;

        out_micro_chunk = micro;
        return true;
    }
#endif
};

#ifdef PERFUSE_QWEN4_GROUPED_EXEC

// Executes a single-sequence pure-text long prefill using MFlashKV Layer-Grouped traversal.
// Produces mathematically identical results to standard chunked column-major prefill while
// loading each layer's offloaded cold experts over PCIe only once per macro-chunk.
template <typename Engine, typename State>
inline void run_layer_grouped_prefill(
    GroupedPrefillState& gs,
    Engine& eng,
    State& st,
    uint32_t slot_idx,
    int T_total,
    int max_blocks_stride,
    int NS,
    uint32_t final_ctx_len,
    const uint32_t* sample_token_indices_host,
    bool skip_sample
) {
    const auto* offload = st.qwen4_offload.get();
    if (!offload || offload->layers.empty()) {
        throw std::runtime_error("run_layer_grouped_prefill called without staged OffloadPool");
    }

    const size_t num_layers = eng.model_cfg.num_hidden_layers;
    const int H = static_cast<int>(eng.model_cfg.hidden_size);
    const int HC = static_cast<int>(eng.cfg.hc_count);
    const int HC_H = HC * H;
    const int E = static_cast<int>(eng.cfg.num_experts);
    const int V = static_cast<int>(eng.model_cfg.vocab_size);
    const float eps = eng.model_cfg.rms_norm_eps;
    const size_t stream_row_floats = static_cast<size_t>(HC_H);
    const size_t stream_row_bytes = stream_row_floats * sizeof(float);

    if (final_ctx_len < static_cast<uint32_t>(T_total)) {
        throw std::runtime_error("grouped prefill context_len smaller than T_total");
    }
    const uint32_t seq_start_pos = final_ctx_len - static_cast<uint32_t>(T_total);
    const bool initial_reset = (seq_start_pos == 0u);

    std::vector<size_t> layer_bytes(num_layers);
    for (size_t l = 0; l < num_layers; ++l) {
        layer_bytes[l] = offload->layers[l].bytes;
    }

    void* staging_ptr = nullptr;
    size_t staging_bytes = 0;
    LayerGroupPlan plan;
    if (!gs.select_staging_and_plan(layer_bytes, offload->expert_staging.ptr,
                                    offload->expert_staging.bytes,
                                    staging_ptr, staging_bytes, plan)) {
        throw std::runtime_error("failed to build valid LayerGroupPlan for grouped prefill");
    }

    const uint32_t micro_chunk = gs.resolve_micro_chunk(offload->max_batch_tokens);
    const uint32_t macro_chunk = gs.resolve_macro_chunk(micro_chunk);
    const size_t num_groups = plan.groups.size();
    const size_t max_macro_tokens = std::min<size_t>(static_cast<size_t>(T_total), static_cast<size_t>(macro_chunk));

    gs.ensure_events_and_flags(num_layers, st.stream);

    // Rebuild per-layer grouped trellis pointer tables only when staging layout changes.
    const bool plan_changed = (gs.cached_staging_base != staging_ptr) ||
        (gs.cached_staging_bytes != staging_bytes) ||
        (gs.cached_plan.layer_offsets != plan.layer_offsets);
    if (plan_changed) {
        if (gs.inflight_count > 0) {
            check_grouped_cuda(cudaStreamSynchronize(st.stream), "sync before rebuilding grouped trellis ptrs");
        }
        const size_t total_ptrs = num_layers * 3u * static_cast<size_t>(E);
        gs.ensure_trellis_table_storage(total_ptrs);
        auto* h_ptrs = static_cast<const uint32_t**>(gs.h_trellis_ptrs);
        auto* d_base_u8 = static_cast<uint8_t*>(staging_ptr);
        for (size_t l = 0; l < num_layers; ++l) {
            const auto& ly = eng.layers[l];
            const auto& off_l = offload->layers[l];
            uint8_t* layer_stage_base = d_base_u8 + plan.layer_offsets[l];
            auto fill_proj = [&](const std::vector<exl3::Matrix>& mats, size_t proj_idx) {
                const uint32_t** dst = h_ptrs + (l * 3u + proj_idx) * static_cast<size_t>(E);
                const uintptr_t off_base = reinterpret_cast<uintptr_t>(off_l.base.device);
                for (int e = 0; e < E; ++e) {
                    if (mats[e].trellis.owned) {
                        dst[e] = mats[e].trellis.template as<uint32_t>();
                    } else {
                        const uintptr_t ptr = reinterpret_cast<uintptr_t>(mats[e].trellis.ptr);
                        const bool in_offload = off_l.bytes > 0 && ptr >= off_base &&
                            (ptr - off_base) <= off_l.bytes &&
                            mats[e].trellis.bytes <= off_l.bytes - (ptr - off_base);
                        if (in_offload) {
                            dst[e] = reinterpret_cast<const uint32_t*>(layer_stage_base + (ptr - off_base));
                        } else if (ly.expert_cache.active() && ly.expert_cache.initial_slot_of(e) >= 0) {
                            dst[e] = ly.expert_cache.initial_slot_ptr(e, proj_idx);
                        } else {
                            dst[e] = mats[e].trellis.template as<uint32_t>();
                        }
                    }
                }
            };
            fill_proj(ly.exp_gate, 0);
            fill_proj(ly.exp_up, 1);
            fill_proj(ly.exp_down, 2);
        }
        check_grouped_cuda(
            cudaMemcpyAsync(gs.d_trellis_ptrs, gs.h_trellis_ptrs,
                            total_ptrs * sizeof(const uint32_t*),
                            cudaMemcpyHostToDevice, st.stream),
            "upload grouped trellis ptrs");
        gs.cached_staging_base = staging_ptr;
        gs.cached_staging_bytes = staging_bytes;
        gs.cached_plan = plan;
    }

    // Allocate pinned host streams pool only when more than 1 layer group is needed.
    if (num_groups > 1) {
        const size_t needed_host_bytes = max_macro_tokens * stream_row_bytes;
        const size_t max_host_bytes = static_cast<size_t>(macro_chunk) * stream_row_bytes;
        if (gs.inflight_count > 0 && gs.host_streams.capacity_bytes < needed_host_bytes) {
            check_grouped_cuda(cudaStreamSynchronize(st.copy_stream),
                               "sync copy_stream before growing grouped host streams");
        }
        gs.host_streams.ensure(needed_host_bytes, max_host_bytes);
    }

    // Pre-build chunk metadata headers using the exact same macro/micro partitioning as execution.
    std::vector<ChunkMetaHeader> chunk_hdrs_tmp;
    for (int m_start = 0; m_start < T_total; m_start += static_cast<int>(macro_chunk)) {
        const int m_len = std::min<int>(static_cast<int>(macro_chunk), T_total - m_start);
        for (int local_t0 = 0; local_t0 < m_len; local_t0 += static_cast<int>(micro_chunk)) {
            const uint32_t ct = static_cast<uint32_t>(std::min<int>(static_cast<int>(micro_chunk), m_len - local_t0));
            const uint32_t global_end = static_cast<uint32_t>(m_start + local_t0) + ct;
            chunk_hdrs_tmp.push_back(ChunkMetaHeader{{0u, ct}, seq_start_pos + global_end, 0u});
        }
    }
    const size_t total_micro_chunks = chunk_hdrs_tmp.size();
    gs.ensure_chunk_headers(slot_idx, total_micro_chunks);
    std::memcpy(gs.h_chunk_hdrs[slot_idx], chunk_hdrs_tmp.data(),
                total_micro_chunks * sizeof(ChunkMetaHeader));
    check_grouped_cuda(
        cudaMemcpyAsync(gs.d_chunk_hdrs[slot_idx], gs.h_chunk_hdrs[slot_idx],
                        total_micro_chunks * sizeof(ChunkMetaHeader),
                        cudaMemcpyHostToDevice, st.stream),
        "upload grouped chunk headers");

    // Optional double-buffered GPU streams for overlapped D2H/H2D across chunks.
    float* streams_slots[2] = {eng.streams_buf.template as<float>(), nullptr};
    bool use_double_streams = false;
    if (num_groups > 1 && total_micro_chunks >= 2) {
        const size_t micro_pad = (std::min<size_t>(static_cast<size_t>(T_total), micro_chunk) + 15) & ~static_cast<size_t>(15);
        float* alt = gs.try_ensure_alt_streams(micro_pad * stream_row_bytes);
        if (alt) {
            streams_slots[1] = alt;
            use_double_streams = true;
        }
    }

    const StepMetadata full_meta(st.d_meta_packed.ptr, static_cast<size_t>(T_total), static_cast<size_t>(NS), 1);
    const uint32_t* prev_tokens_dev = st.out_tokens_dev.template as<uint32_t>();
    const int32_t* seq_slots_dev = eng.d_seq_slots.template as<int32_t>();
    const size_t ple_row_u16 = eng.has_ple
        ? static_cast<size_t>(eng.ngram.num_heads) * static_cast<size_t>(eng.ngram.row_words) : 0u;
    const auto* d_ptrs_base = static_cast<const uint32_t**>(gs.d_trellis_ptrs);

    auto make_layer_experts = [&](size_t l) {
        const auto& ly = eng.layers[l];
        auto make_tab = [&](const auto& src_staged, size_t proj_idx) {
            qwen4::ExpertPtrTable tab;
            const void* tr_ptr = d_ptrs_base + (l * 3u + proj_idx) * static_cast<size_t>(E);
            tab.trellis = DeviceBuf::view(const_cast<void*>(tr_ptr), static_cast<size_t>(E) * sizeof(const uint32_t*));
            tab.suh = DeviceBuf::view(src_staged.suh.ptr, src_staged.suh.bytes);
            tab.svh = DeviceBuf::view(src_staged.svh.ptr, src_staged.svh.bytes);
            tab.rate2 = DeviceBuf::view(src_staged.rate2.ptr, src_staged.rate2.bytes);
            tab.book = DeviceBuf::view(src_staged.book.ptr, src_staged.book.bytes);
            if (src_staged.suh_rms.ptr) {
                tab.suh_rms = DeviceBuf::view(src_staged.suh_rms.ptr, src_staged.suh_rms.bytes);
            }
            tab.uniform = src_staged.uniform;
            tab.all_resident = src_staged.all_resident;
            tab.uniform_rate2 = src_staged.uniform_rate2;
            tab.uniform_book = src_staged.uniform_book;
            return tab;
        };
        qwen4::RoutedExperts exp;
        exp.gate = make_tab(ly.staged.gate, 0);
        exp.up = make_tab(ly.staged.up, 1);
        exp.down = make_tab(ly.staged.down, 2);
        return exp;
    };

    bool ple_waited = false;
    size_t global_chunk_base = 0;

    // Outer loop over macro-chunks keeps pinned Host RAM bounded even for 64K-1M prompts.
    for (int m_start = 0; m_start < T_total; m_start += static_cast<int>(macro_chunk)) {
        const int m_len = std::min<int>(static_cast<int>(macro_chunk), T_total - m_start);
        const size_t num_chunks = (static_cast<size_t>(m_len) + micro_chunk - 1) / micro_chunk;
        const bool macro_double = use_double_streams && num_chunks >= 2;

        for (size_t g = 0; g < num_groups; ++g) {
            const auto& grp = plan.groups[g];
            const bool is_first_group = (g == 0);
            const bool is_last_group = (g + 1 == num_groups);

            // Synchronize copy_stream after previous compute (previous step, group, or macro-chunk)
            // before overwriting staging_ptr or streams_slots[0..1].
            check_grouped_cuda(cudaEventRecord(gs.group_done, st.stream), "record grouped group_done");
            check_grouped_cuda(cudaStreamWaitEvent(st.copy_stream, gs.group_done, 0), "copy wait group_done");

            // Stage layer[l_start] first, then chunk 0's host streams (if g > 0), then
            // layers[l_start+1 .. l_end-1] so chunk 0 starts computing immediately while
            // remaining layers in the group transfer asynchronously in the background.
            auto enqueue_layer_h2d = [&](uint32_t l) {
                const auto& off_l = offload->layers[l];
                const bool has_cache = eng.layers[l].expert_cache.active();
                if (off_l.bytes == 0 && !has_cache) return;
                if (off_l.bytes > 0) {
                    uint8_t* dst = static_cast<uint8_t*>(staging_ptr) + plan.layer_offsets[l];
                    check_grouped_cuda(
                        cudaMemcpyAsync(dst, off_l.base.host, off_l.bytes,
                                        cudaMemcpyHostToDevice, st.copy_stream),
                        "grouped prefill H2D expert layer");
                    gs.stats.grouped_expert_h2d_bytes += off_l.bytes;
                }
                if (has_cache) {
                    eng.layers[l].expert_cache.restore_initial_async(st.copy_stream, eng.moe_cache_scratch);
                }
                check_grouped_cuda(cudaEventRecord(gs.layer_ready[l], st.copy_stream),
                                   "record grouped layer_ready");
            };

            enqueue_layer_h2d(grp.layer_start);
            if (!is_first_group) {
                const size_t c0_tokens = std::min<size_t>(micro_chunk, static_cast<size_t>(m_len));
                check_grouped_cuda(
                    cudaMemcpyAsync(streams_slots[0], gs.host_streams.row_ptr(0, stream_row_floats),
                                    c0_tokens * stream_row_bytes, cudaMemcpyHostToDevice, st.copy_stream),
                    "grouped prefill H2D streams chunk 0");
                check_grouped_cuda(cudaEventRecord(gs.streams_h2d_done[0], st.copy_stream),
                                   "record grouped streams_h2d_done[0]");
            }
            for (uint32_t l = grp.layer_start + 1; l < grp.layer_end; ++l) {
                enqueue_layer_h2d(l);
            }

            for (size_t c = 0; c < num_chunks; ++c) {
                const int local_t0 = static_cast<int>(c * micro_chunk);
                const int global_t0 = m_start + local_t0;
                const int ct = std::min<int>(static_cast<int>(micro_chunk), m_len - local_t0);
                const int s_slot = macro_double ? static_cast<int>(c & 1) : 0;
                float* cur_streams = streams_slots[s_slot];

                ChunkMetaHeader* d_hdr = gs.d_chunk_hdrs[slot_idx] + (global_chunk_base + c);
                StepMetadata chunk_meta;
                chunk_meta.sampling = full_meta.sampling;
                chunk_meta.tokens = full_meta.tokens + global_t0;
                chunk_meta.positions = full_meta.positions + global_t0;
                chunk_meta.slots = full_meta.slots + global_t0;
                chunk_meta.contexts = &d_hdr->context_len;
                chunk_meta.starts = d_hdr->starts;
                chunk_meta.indices = full_meta.indices;
                chunk_meta.tables = full_meta.tables;

                const uint32_t chunk_ctx_len = seq_start_pos + static_cast<uint32_t>(global_t0 + ct);
                const bool chunk_reset = initial_reset && (global_t0 == 0);
                const uint8_t* chunk_resets_dev = gs.reset_flag_ptr(chunk_reset);

                if (is_first_group) {
                    if (macro_double && c >= 2) {
                        check_grouped_cuda(cudaStreamWaitEvent(st.stream, gs.streams_d2h_done[s_slot], 0),
                                           "wait streams D2H before reuse");
                    }
                    expand_streams_kernel<<<ct, 256, 0, st.stream>>>(
                        st.embed_tokens.template as<fp16>(), chunk_meta.tokens, prev_tokens_dev,
                        cur_streams, HC, H);
                    check_grouped_cuda(cudaGetLastError(), "expand_streams_kernel(grouped)");
                    if (eng.qsa_pos_cache.ptr) {
                        qwen4_kv::qsa_record_positions_kernel<<<(ct + 255) / 256, 256, 0, st.stream>>>(
                            eng.qsa_pos_cache.template as<QsaRopePos>(), chunk_meta.slots, chunk_meta.positions,
                            nullptr, ct, static_cast<int>(eng.cfg.indexer_compress_ratio));
                        check_grouped_cuda(cudaGetLastError(), "qsa_record_positions_kernel(grouped)");
                    }
                } else {
                    if (macro_double) {
                        check_grouped_cuda(cudaStreamWaitEvent(st.stream, gs.streams_h2d_done[s_slot], 0),
                                           "wait streams H2D");
                        if (c + 1 < num_chunks) {
                            const int next_slot = static_cast<int>((c + 1) & 1);
                            const size_t next_local_t0 = (c + 1) * micro_chunk;
                            const size_t next_ct = std::min<size_t>(micro_chunk, static_cast<size_t>(m_len) - next_local_t0);
                            if (c + 1 >= 2) {
                                check_grouped_cuda(
                                    cudaStreamWaitEvent(st.copy_stream, gs.streams_compute_done[next_slot], 0),
                                    "copy wait compute before H2D prefetch");
                            }
                            check_grouped_cuda(
                                cudaMemcpyAsync(streams_slots[next_slot],
                                                gs.host_streams.row_ptr(next_local_t0, stream_row_floats),
                                                next_ct * stream_row_bytes, cudaMemcpyHostToDevice, st.copy_stream),
                                "grouped prefill H2D streams prefetch");
                            check_grouped_cuda(cudaEventRecord(gs.streams_h2d_done[next_slot], st.copy_stream),
                                               "record grouped streams_h2d_done");
                        }
                    } else {
                        if (c > 0) {
                            check_grouped_cuda(
                                cudaStreamWaitEvent(st.copy_stream, gs.streams_compute_done[0], 0),
                                "copy wait compute before single-buf H2D");
                            check_grouped_cuda(
                                cudaMemcpyAsync(streams_slots[0],
                                                gs.host_streams.row_ptr(static_cast<size_t>(local_t0), stream_row_floats),
                                                static_cast<size_t>(ct) * stream_row_bytes,
                                                cudaMemcpyHostToDevice, st.copy_stream),
                                "grouped prefill H2D streams");
                            check_grouped_cuda(cudaEventRecord(gs.streams_h2d_done[0], st.copy_stream),
                                               "record grouped streams_h2d_done[0]");
                        }
                        check_grouped_cuda(cudaStreamWaitEvent(st.stream, gs.streams_h2d_done[0], 0),
                                           "wait streams H2D single-buf");
                    }
                }

                // Compute kernel flags per micro-chunk to match standard chunked prefill identically.
                const bool chunk_sparse = eng.qsa_active &&
                    chunk_ctx_len > static_cast<uint32_t>(eng.qsa_sparse_threshold);
                const bool chunk_int8 = eng.model_cfg.int8_prefill && ct >= 256 && ct > 1;
                const auto hcv_check = eng.hc_view(static_cast<size_t>(ct), eng.stage_scratch.ptr);
                const bool chunk_decode_math = (ct == 1);
                const bool chunk_fuse_hc = !chunk_decode_math && hc_prefill::can_use(
                    ct, Engine::HC_FAST_MAX_ROWS, HC, H, static_cast<int>(eng.cfg.hc_lowrank),
                    cur_streams, nullptr, hcv_check.work,
                    eng.sublayer_in.template as<fp16>(), hcv_check.tmp);
                const bool chunk_compact = chunk_int8 && chunk_fuse_hc && eng.hc_fused_up_ok &&
                    ct >= hc_prefill::FUSED_UP_MIN_ROWS && eng.export_layer_mask == 0;
                bool pending_apply = false;

                for (uint32_t l = grp.layer_start; l < grp.layer_end; ++l) {
                    // PLE injection ahead of ple_layer_idx.
                    if (eng.has_ple && static_cast<int32_t>(l) == eng.cfg.ple_layer_idx) {
                        if (!ple_waited) {
                            check_grouped_cuda(cudaStreamWaitEvent(st.stream, eng.ple_ready[slot_idx], 0),
                                               "wait ple ready (grouped)");
                            ple_waited = true;
                        }
                        const uint16_t* ple_in = eng.d_ple_packed[slot_idx].template as<uint16_t>() +
                            static_cast<size_t>(global_t0) * ple_row_u16;
                        const auto ple = eng.ple_view(static_cast<size_t>(ct), eng.stage_scratch.ptr);
                        ple_dequant_kernel<<<ct * eng.ngram.num_heads, eng.ngram.head_dim, 0, st.stream>>>(
                            ple_in, eng.ngram.head_bias.template as<fp16>(), ple.emb,
                            eng.ngram.num_heads, eng.ngram.head_dim, eng.ngram.row_words, eng.ngram.bits_k);
                        check_grouped_cuda(cudaGetLastError(), "ple_dequant_kernel(grouped)");

                        eng.run_ple_projections(st, ple, ct, chunk_decode_math);

                        ple_norm_gate_kernel<<<dim3(ct, HC), 256, 0, st.stream>>>(
                            cur_streams, ple.key, ple.val,
                            eng.ple_w.norm_key.template as<fp16>(),
                            eng.ple_w.norm_query.template as<fp16>(),
                            eng.ple_w.norm_conv.template as<fp16>(),
                            ple.gate_scalar, ple.key,
                            HC, H, eps, 1.0f / std::sqrt(static_cast<float>(H)));
                        check_grouped_cuda(cudaGetLastError(), "ple_norm_gate_kernel(grouped)");

                        const unsigned tiles = std::min(
                            128u, (static_cast<uint32_t>(ct) + PLE_MAX_HISTORY - 1) / PLE_MAX_HISTORY);
                        ple_dilated_conv_add_kernel<true><<<dim3(1, (HC_H + 255) / 256, tiles), 256, 0, st.stream>>>(
                            cur_streams, ple.gate_scalar, ple.val, ple.key,
                            eng.ple_w.conv1d.template as<fp16>(), eng.ple_conv_state.template as<fp16>(),
                            chunk_meta.starts, seq_slots_dev, chunk_resets_dev,
                            HC, H, static_cast<int>(eng.cfg.ple_conv_kernel_size), static_cast<int>(eng.cfg.ngram_size));
                        check_grouped_cuda(cudaGetLastError(), "ple_dilated_conv_add_kernel(grouped)");
                    }

                    const auto& ly = eng.layers[l];
                    eng.run_decoder_layer_attn_gdn(
                        st, ly, cur_streams, chunk_meta, seq_slots_dev, chunk_resets_dev,
                        ct, 1, max_blocks_stride, chunk_sparse, static_cast<uint32_t>(ct),
                        false, nullptr, nullptr, pending_apply, chunk_fuse_hc,
                        chunk_int8, chunk_compact, chunk_decode_math, -1);

                    // Materialize FP32 streams at group boundaries so host_streams holds exact FP32 state.
                    const bool is_group_last = (l + 1 == grp.layer_end);
                    const bool defer_mlp_apply = chunk_fuse_hc && !is_group_last &&
                        (l + 1 < num_layers) &&
                        !(eng.has_ple && static_cast<int32_t>(l + 1) == eng.cfg.ple_layer_idx);

                    cudaEvent_t wait_ev = (c == 0 && (offload->layers[l].bytes > 0 || ly.expert_cache.active()))
                        ? gs.layer_ready[l] : nullptr;
                    auto layer_experts = make_layer_experts(l);
                    eng.run_moe_sublayer(
                        st, ly, cur_streams, ct, chunk_fuse_hc, defer_mlp_apply,
                        chunk_decode_math, wait_ev,
                        {chunk_compact && pending_apply, chunk_compact && defer_mlp_apply},
                        chunk_int8, &layer_experts);
                    pending_apply = defer_mlp_apply;
                }

                if (!is_last_group) {
                    check_grouped_cuda(cudaEventRecord(gs.streams_compute_done[s_slot], st.stream),
                                       "record grouped streams_compute_done");
                    check_grouped_cuda(cudaStreamWaitEvent(st.copy_stream, gs.streams_compute_done[s_slot], 0),
                                       "copy wait streams_compute_done");
                    check_grouped_cuda(
                        cudaMemcpyAsync(gs.host_streams.row_ptr(static_cast<size_t>(local_t0), stream_row_floats),
                                        cur_streams, static_cast<size_t>(ct) * stream_row_bytes,
                                        cudaMemcpyDeviceToHost, st.copy_stream),
                        "grouped prefill D2H streams");
                    check_grouped_cuda(cudaEventRecord(gs.streams_d2h_done[s_slot], st.copy_stream),
                                       "record grouped streams_d2h_done");
                    if (!macro_double && is_first_group) {
                        check_grouped_cuda(cudaStreamWaitEvent(st.stream, gs.streams_d2h_done[0], 0),
                                           "wait single-buf streams D2H");
                    }
                } else {
                    if (NS > 0 && sample_token_indices_host) {
                        for (int si = 0; si < NS; ++si) {
                            const int idx = static_cast<int>(sample_token_indices_host[si]);
                            if (idx >= global_t0 && idx < global_t0 + ct) {
                                check_grouped_cuda(
                                    cudaMemcpyAsync(
                                        eng.sample_streams.template as<float>() + static_cast<size_t>(si) * stream_row_floats,
                                        cur_streams + static_cast<size_t>(idx - global_t0) * stream_row_floats,
                                        stream_row_bytes, cudaMemcpyDeviceToDevice, st.stream),
                                    "copy grouped sample stream row");
                            }
                        }
                    }
                    if (c + 1 < num_chunks) {
                        check_grouped_cuda(cudaEventRecord(gs.streams_compute_done[s_slot], st.stream),
                                           "record grouped last-group streams_compute_done");
                    }
                }
            }
        }
        global_chunk_base += num_chunks;
    }

    ++gs.stats.grouped_calls;
    gs.stats.last_group_count = static_cast<uint32_t>(num_groups);
    gs.stats.last_micro_chunks = static_cast<uint32_t>(total_micro_chunks);
    gs.mark_slot_submitted(slot_idx);

    if (NS <= 0) return;

    // Final hyper-connection collapse + LM head + sampling (identical to Engine::launch).
    eng.run_hc_mix(st, eng.final_mixer, eng.sample_streams.template as<float>(), NS,
                   st.sample_hidden_buf.template as<fp16>(), nullptr, false);
    st.project(st.lm_head, NS, st.sample_hidden_buf, st.logits_buf, false, false);
    if (skip_sample) return;
    sample_logits_kernel<<<NS, 256, 0, st.stream>>>(
        st.logits_buf.template as<fp16>(), full_meta.sampling,
        st.out_tokens_dev.template as<uint32_t>(), NS, V);
    check_grouped_cuda(cudaGetLastError(), "sample_logits_kernel(qwen4 grouped)");
}

#endif // PERFUSE_QWEN4_GROUPED_EXEC

} // namespace grouped_prefill
} // namespace qwen4
