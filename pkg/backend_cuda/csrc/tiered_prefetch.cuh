#pragma once

#include "sparse_index.cuh"
#include "tiered_slot_cache.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace tiered_prefetch {

using fp16 = __half;

// ============================================================================
// Phase 4: Topology-Driven Cross-Layer Async KV Prefetch & PrefetchPredictor L1
//
// Model-agnostic orchestrator for overlapping sparse tiered KV promotion with
// preceding non-KV layers (e.g. GDN + MoE in 3:1 hybrid models) on a dedicated
// non-blocking `prefetch_stream` using CUDA Graph compatible fork/join events:
//
//   compute_stream: [L_trigger] --record(trigger_ev[k])--> [non-KV layers] --wait(ready_ev[k])--> [L_target]
//                                       |                                           ^
//   prefetch_stream:                    +-> wait(trigger_ev[k]) -> QSA bonus select -> promote_kv -> record(ready_ev[k])
//
// Invariants:
//   1. Zero overhead when tiered KV is inactive or topology has no preceding non-KV run.
//   2. 100% lossless & bit-exact on greedy decode: formal attention at L_target always
//      runs unbiased QSA selection (`WithCacheBonus = false`) and reads any unpredicted
//      cold sub-slots seamlessly via zero-copy Mapped Host fallback.
//   3. Zero cross-request leakage: `prev_idx_q_valid` is cleared on sequence slot allocation,
//      sequence reset (`seq_resets[s] != 0`), and pool growth/reset.
//   4. 100% CUDA Graph fork/join safe: every `trigger_ev[k]` recorded on `compute_stream`
//      is waited by `prefetch_stream`, and every `ready_ev[k]` recorded on `prefetch_stream`
//      is joined back onto `compute_stream` before the step/graph ends.
// ============================================================================

constexpr int MAX_PREFETCH_TOKENS = 64;
constexpr int MAX_PREFETCH_Q_LEN = 16;
// Caps prefetch_scores to <= 16 MiB even at 1M context (262,144 pools * 4 B * 16).
constexpr int MAX_PREFETCH_SCORE_ROWS = 16;

inline void check_prefetch_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

// Clears `prev_idx_q_valid` across all KV layers for any active sequence with `seq_resets[s] != 0`.
// Runs on `compute_stream` at step start so stale predictor state from a prior request never leaks.
// Grid: 1, Block: 256. Graph-safe.
__global__ void clear_reset_slots_kernel(
    uint8_t* __restrict__ prev_idx_q_valid, // [pool_cap, num_kv_layers]
    const int32_t* __restrict__ seq_slots,  // [num_seqs]
    const uint8_t* __restrict__ seq_resets, // [num_seqs]
    int num_seqs,
    int num_kv_layers
) {
    const int total = num_seqs * num_kv_layers;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int s = idx / num_kv_layers;
        const int k = idx - s * num_kv_layers;
        if (seq_resets[s] != 0u) {
            const int slot = seq_slots[s];
            if (slot >= 0) {
                prev_idx_q_valid[static_cast<size_t>(slot) * num_kv_layers + k] = 0u;
            }
        }
    }
}

// Saves a representative roped indexer query (`idx_q`) of each active sequence for KV layer
// `kv_idx` into `prev_idx_q[slot, kv_idx]` and marks `prev_idx_q_valid[slot, kv_idx] = 1`.
// When `use_first_row` is true (speculative verify), saves `q_start` (the guaranteed-accepted
// anchor token) instead of `q_end - 1` (the speculative tail draft token, frequently rejected).
// Runs on `compute_stream` right after `qsa_stage_rope_q_kernel` (including on prefill chunks).
// Grid: num_seqs, Block: 256. Graph-safe.
__global__ void save_prev_idx_q_kernel(
    const fp16* __restrict__ idx_q,            // [T, q_elems]
    const uint32_t* __restrict__ query_starts, // [num_seqs + 1]
    const int32_t* __restrict__ seq_slots,     // [num_seqs]
    fp16* __restrict__ prev_idx_q,             // [pool_cap, num_kv_layers, q_elems]
    uint8_t* __restrict__ prev_idx_q_valid,    // [pool_cap, num_kv_layers]
    int num_seqs,
    int num_kv_layers,
    int kv_idx,
    int q_elems,
    bool use_first_row
) {
    const int s = blockIdx.x;
    if (s >= num_seqs) return;
    const int slot = seq_slots[s];
    const uint32_t q_start = query_starts[s];
    const uint32_t q_end = query_starts[s + 1];
    if (slot < 0 || q_end <= q_start) return;

    const size_t t_src = use_first_row ? static_cast<size_t>(q_start) : static_cast<size_t>(q_end - 1u);
    const fp16* src = idx_q + t_src * static_cast<size_t>(q_elems);
    const size_t entry = static_cast<size_t>(slot) * num_kv_layers + kv_idx;
    fp16* dst = prev_idx_q + entry * static_cast<size_t>(q_elems);

    if ((q_elems & 7) == 0) {
        const int n_vec = q_elems >> 3;
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
            dst4[i] = src4[i];
        }
    } else {
        for (int i = threadIdx.x; i < q_elems; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
    if (threadIdx.x == 0) {
        prev_idx_q_valid[entry] = 1u;
    }
}

// Prepares per-sequence 1-row prefetch inputs on `prefetch_stream` at trigger layer L_trigger:
//   - Writes `prefetch_starts[s] = s` (and `prefetch_starts[num_seqs] = num_seqs`).
//   - For each sequence with valid `prev_idx_q` and `prev_ctx_len > qsa_sparse_threshold`:
//     gathers `prev_idx_q[slot, kv_idx]` -> `prefetch_q[s]` and sets `prefetch_select_ctx[s] = prev_ctx_len`
//     (strictly bounded to already-committed pools in `qsa_pooled_k[kv_idx]`).
//   - For sequences without valid `prev_idx_q` or below sparse threshold:
//     sets `prefetch_select_ctx[s] = 0` so QSA scoring skips them cleanly; sets `skip_dense[s] = 1`
//     if `ctx_len > qsa_sparse_threshold` so `launch_promote_kv` does not trigger a dense history scan.
// Grid: num_seqs, Block: 256. Graph-safe.
__global__ void prefetch_prepare_kernel(
    const fp16* __restrict__ prev_idx_q,        // [pool_cap, num_kv_layers, q_elems]
    uint8_t* __restrict__ prev_idx_q_valid,     // [pool_cap, num_kv_layers]
    const uint32_t* __restrict__ query_starts,  // [num_seqs + 1]
    const uint32_t* __restrict__ context_lens,  // [num_seqs]
    const int32_t* __restrict__ seq_slots,      // [num_seqs]
    const uint8_t* __restrict__ seq_resets,     // [num_seqs]
    fp16* __restrict__ prefetch_q,              // [num_seqs, q_elems]
    uint32_t* __restrict__ prefetch_starts,     // [num_seqs + 1]
    uint32_t* __restrict__ prefetch_select_ctx, // [num_seqs]
    uint8_t* __restrict__ prefetch_skip_dense,  // [num_seqs]
    int num_seqs,
    int num_kv_layers,
    int kv_idx,
    int q_elems,
    int qsa_sparse_threshold
) {
    const int s = blockIdx.x;
    if (s >= num_seqs) return;

    const int slot = seq_slots[s];
    const bool reset = (seq_resets[s] != 0u);
    const uint32_t q_len = query_starts[s + 1] - query_starts[s];
    const uint32_t ctx_len = context_lens[s];
    const uint32_t prev_ctx_len = (ctx_len > q_len) ? (ctx_len - q_len) : 0u;
    const size_t entry = (slot >= 0) ? (static_cast<size_t>(slot) * num_kv_layers + kv_idx) : 0u;

    if (reset && slot >= 0 && threadIdx.x == 0) {
        prev_idx_q_valid[entry] = 0u;
    }

    const bool valid = !reset && (slot >= 0) && (prev_idx_q_valid[entry] != 0u) &&
                       (prev_ctx_len > static_cast<uint32_t>(qsa_sparse_threshold));

    if (threadIdx.x == 0) {
        prefetch_starts[s] = static_cast<uint32_t>(s);
        if (s == 0) {
            prefetch_starts[num_seqs] = static_cast<uint32_t>(num_seqs);
        }
        prefetch_select_ctx[s] = valid ? prev_ctx_len : 0u;
        prefetch_skip_dense[s] = (!valid && ctx_len > static_cast<uint32_t>(qsa_sparse_threshold)) ? 1u : 0u;
    }

    if (valid) {
        const fp16* src = prev_idx_q + entry * static_cast<size_t>(q_elems);
        fp16* dst = prefetch_q + static_cast<size_t>(s) * static_cast<size_t>(q_elems);
        if ((q_elems & 7) == 0) {
            const int n_vec = q_elems >> 3;
            const uint4* src4 = reinterpret_cast<const uint4*>(src);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
                dst4[i] = src4[i];
            }
        } else {
            for (int i = threadIdx.x; i < q_elems; i += blockDim.x) {
                dst[i] = src[i];
            }
        }
    }
}

// Clamps `sel_counts[s]` from -1 (QSA dense fallback) to 0 for long-context sequences that
// lacked a valid `prev_idx_q`, preventing an unbounded dense scan inside `launch_promote_kv`
// while still allowing short dense sequences (ctx_len <= qsa_sparse_threshold) to promote densely.
// Grid: ceil(num_seqs / 64), Block: 64. Graph-safe.
__global__ void prefetch_mask_invalid_counts_kernel(
    int32_t* __restrict__ sel_counts,
    const uint8_t* __restrict__ skip_dense,
    int num_seqs
) {
    const int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s < num_seqs && skip_dense[s] != 0u) {
        sel_counts[s] = 0;
    }
}

class TieredPrefetchEngine {
public:
    cudaStream_t prefetch_stream = nullptr;
    std::vector<cudaEvent_t> trigger_ev; // [num_kv_layers]
    std::vector<cudaEvent_t> ready_ev;   // [num_kv_layers]

    int num_layers = 0;
    int num_kv_layers = 0;
    int idx_h = 0;
    int idx_dk = 0;
    int q_elems = 0;
    int block_topk = 0;
    int qsa_sparse_threshold = 0;
    bool any_async_trigger = false;

    // Topology-driven trigger map: trigger_kv_at_layer[l] == k iff
    // prefetch_trigger_layer[k] == l && layer_of_kv[k] > l, else -1.
    std::vector<int16_t> trigger_kv_at_layer;
    std::vector<uint8_t> kv_has_async_trigger;

    // Level-1 PrefetchPredictor state (slot-major for single-copy growth & slot reset):
    fp16* prev_idx_q = nullptr;          // [pool_capacity, num_kv_layers, q_elems]
    uint8_t* prev_idx_q_valid = nullptr; // [pool_capacity, num_kv_layers]
    int pool_capacity = 0;

    // Shared sequential scratch on single-FIFO `prefetch_stream` (allocated lazily on demand):
    tiered_cache::TieredPromoteScratch promote_scratch;
    fp16* prefetch_q = nullptr;              // [cap_seqs, q_elems]
    uint32_t* prefetch_scores = nullptr;     // [cap_score_rows, cap_max_pools]
    int32_t* prefetch_sel_blocks = nullptr;  // [cap_seqs, block_topk]
    int32_t* prefetch_sel_counts = nullptr;  // [cap_seqs]
    uint32_t* prefetch_starts = nullptr;     // [cap_seqs + 1]
    uint32_t* prefetch_select_ctx = nullptr; // [cap_seqs]
    uint8_t* prefetch_skip_dense = nullptr;  // [cap_seqs]
    int cap_seqs = 0;
    int cap_score_rows = 0;
    int cap_max_pools = 0;

    TieredPrefetchEngine() = default;
    ~TieredPrefetchEngine() { destroy(); }
    TieredPrefetchEngine(const TieredPrefetchEngine&) = delete;
    TieredPrefetchEngine& operator=(const TieredPrefetchEngine&) = delete;

    void destroy() {
        if (prefetch_stream) {
            (void)cudaStreamSynchronize(prefetch_stream);
            (void)cudaStreamDestroy(prefetch_stream);
            prefetch_stream = nullptr;
        }
        for (cudaEvent_t ev : trigger_ev) {
            if (ev) (void)cudaEventDestroy(ev);
        }
        for (cudaEvent_t ev : ready_ev) {
            if (ev) (void)cudaEventDestroy(ev);
        }
        trigger_ev.clear();
        ready_ev.clear();
        trigger_kv_at_layer.clear();
        kv_has_async_trigger.clear();
        free_pool_buffers();
        free_step_scratch();
        promote_scratch.reset();
        num_layers = 0;
        num_kv_layers = 0;
        idx_h = 0;
        idx_dk = 0;
        q_elems = 0;
        block_topk = 0;
        qsa_sparse_threshold = 0;
        any_async_trigger = false;
    }

    void init(
        const sparse_index::LayerTopologyDesc& topo,
        int indexer_n_heads,
        int indexer_head_dim,
        int qsa_topk,
        int sparse_threshold,
        int max_gpu_slots
    ) {
        destroy();
        if (topo.num_layers <= 0 || topo.num_kv_layers <= 0) return;
        if (indexer_n_heads <= 0 || indexer_head_dim <= 0 || qsa_topk <= 0 || max_gpu_slots <= 0) {
            throw std::runtime_error("TieredPrefetchEngine::init: invalid geometry");
        }

        std::vector<int16_t> trig_map(static_cast<size_t>(topo.num_layers), int16_t(-1));
        std::vector<uint8_t> has_trig(static_cast<size_t>(topo.num_kv_layers), 0u);
        bool any_trig = false;
        for (int k = 0; k < topo.num_kv_layers; ++k) {
            const int l_tgt = static_cast<int>(topo.layer_of_kv[k]);
            const int l_trig = static_cast<int>(topo.prefetch_trigger_layer[k]);
            if (l_tgt < 0 || l_tgt >= topo.num_layers) {
                throw std::runtime_error("TieredPrefetchEngine::init: layer_of_kv out of range");
            }
            if (l_trig >= 0 && l_trig < l_tgt) {
                if (trig_map[static_cast<size_t>(l_trig)] >= 0) {
                    throw std::runtime_error("TieredPrefetchEngine::init: overlapping prefetch trigger layer");
                }
                trig_map[static_cast<size_t>(l_trig)] = static_cast<int16_t>(k);
                has_trig[static_cast<size_t>(k)] = 1u;
                any_trig = true;
            }
        }

        // Uniform full-attention topology (all trigger == layer_of_kv): cleanly no-op with zero overhead.
        if (!any_trig) return;

        try {
            num_layers = topo.num_layers;
            num_kv_layers = topo.num_kv_layers;
            idx_h = indexer_n_heads;
            idx_dk = indexer_head_dim;
            q_elems = indexer_n_heads * indexer_head_dim;
            block_topk = qsa_topk;
            qsa_sparse_threshold = sparse_threshold;
            any_async_trigger = true;
            trigger_kv_at_layer = std::move(trig_map);
            kv_has_async_trigger = std::move(has_trig);

            check_prefetch_cuda(cudaStreamCreateWithFlags(&prefetch_stream, cudaStreamNonBlocking),
                                "create kv prefetch_stream");
            trigger_ev.resize(static_cast<size_t>(num_kv_layers), nullptr);
            ready_ev.resize(static_cast<size_t>(num_kv_layers), nullptr);
            for (int k = 0; k < num_kv_layers; ++k) {
                check_prefetch_cuda(
                    cudaEventCreateWithFlags(&trigger_ev[static_cast<size_t>(k)], cudaEventDisableTiming),
                    "create prefetch trigger_ev");
                check_prefetch_cuda(
                    cudaEventCreateWithFlags(&ready_ev[static_cast<size_t>(k)], cudaEventDisableTiming),
                    "create prefetch ready_ev");
            }
            promote_scratch.ensure(std::min(max_gpu_slots, tiered_cache::PROMOTE_MAX_COLD_QUEUE));
        } catch (...) {
            destroy();
            throw;
        }
    }

    bool active() const noexcept {
        return prefetch_stream != nullptr && any_async_trigger;
    }

    int trigger_kv_for_layer(int layer_idx) const noexcept {
        if (!active() || layer_idx < 0 || layer_idx >= num_layers) return -1;
        return static_cast<int>(trigger_kv_at_layer[static_cast<size_t>(layer_idx)]);
    }

    bool has_async_trigger_for_kv(int kv_idx) const noexcept {
        if (!active() || kv_idx < 0 || kv_idx >= num_kv_layers) return false;
        return kv_has_async_trigger[static_cast<size_t>(kv_idx)] != 0u;
    }

    static bool eligible_for_step(int T, uint32_t max_q_len, int num_seqs, bool use_qsa_sparse) noexcept {
        return use_qsa_sparse && num_seqs > 0 && T > 0 &&
               T <= MAX_PREFETCH_TOKENS && max_q_len <= static_cast<uint32_t>(MAX_PREFETCH_Q_LEN);
    }

    size_t pool_slot_bytes() const noexcept {
        if (!active()) return 0u;
        return static_cast<size_t>(num_kv_layers) *
               (static_cast<size_t>(q_elems) * sizeof(fp16) + sizeof(uint8_t));
    }

    size_t pool_allocated_bytes() const noexcept {
        return static_cast<size_t>(pool_capacity) * pool_slot_bytes();
    }

    void grow_pool(int new_cap, cudaStream_t stream) {
        if (!active() || new_cap <= pool_capacity) return;
        check_prefetch_cuda(cudaStreamSynchronize(prefetch_stream), "sync prefetch_stream before grow_pool");
        const size_t q_slot_elems = static_cast<size_t>(num_kv_layers) * static_cast<size_t>(q_elems);
        const size_t q_slot_bytes = q_slot_elems * sizeof(fp16);
        const size_t v_slot_bytes = static_cast<size_t>(num_kv_layers) * sizeof(uint8_t);

        fp16* next_q = nullptr;
        uint8_t* next_v = nullptr;
        try {
            check_prefetch_cuda(cudaMalloc(&next_q, static_cast<size_t>(new_cap) * q_slot_bytes),
                                "alloc prefetch prev_idx_q");
            check_prefetch_cuda(cudaMalloc(&next_v, static_cast<size_t>(new_cap) * v_slot_bytes),
                                "alloc prefetch prev_idx_q_valid");
            if (pool_capacity > 0) {
                check_prefetch_cuda(
                    cudaMemcpyAsync(next_q, prev_idx_q,
                                    static_cast<size_t>(pool_capacity) * q_slot_bytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    "grow prefetch prev_idx_q");
                check_prefetch_cuda(
                    cudaMemcpyAsync(next_v, prev_idx_q_valid,
                                    static_cast<size_t>(pool_capacity) * v_slot_bytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    "grow prefetch prev_idx_q_valid");
            }
            check_prefetch_cuda(
                cudaMemsetAsync(next_q + static_cast<size_t>(pool_capacity) * q_slot_elems,
                                0, static_cast<size_t>(new_cap - pool_capacity) * q_slot_bytes, stream),
                "zero prefetch prev_idx_q");
            check_prefetch_cuda(
                cudaMemsetAsync(next_v + static_cast<size_t>(pool_capacity) * num_kv_layers,
                                0, static_cast<size_t>(new_cap - pool_capacity) * v_slot_bytes, stream),
                "zero prefetch prev_idx_q_valid");
        } catch (...) {
            if (next_q) cudaFree(next_q);
            if (next_v) cudaFree(next_v);
            throw;
        }
        if (prev_idx_q) cudaFree(prev_idx_q);
        if (prev_idx_q_valid) cudaFree(prev_idx_q_valid);
        prev_idx_q = next_q;
        prev_idx_q_valid = next_v;
        pool_capacity = new_cap;
    }

    void reset_pool() {
        if (prefetch_stream) {
            (void)cudaStreamSynchronize(prefetch_stream);
        }
        free_pool_buffers();
    }

    // Lazily allocates / grows per-step prefetch scratch buffers on demand.
    // Returns true if any device buffer moved (caller must invalidate captured graphs).
    bool ensure_step_scratch(int num_seqs, int max_pools) {
        if (!active() || num_seqs <= 0 || max_pools <= 0) return false;
        const int need_seqs = num_seqs;
        const int need_score_rows = std::min(need_seqs, MAX_PREFETCH_SCORE_ROWS);
        const bool grow_seq = (need_seqs > cap_seqs);
        const bool grow_scores = (need_score_rows > cap_score_rows) || (max_pools > cap_max_pools);
        if (!grow_seq && !grow_scores) return false;

        check_prefetch_cuda(cudaStreamSynchronize(prefetch_stream), "sync prefetch_stream before scratch grow");

        if (grow_seq) {
            free_seq_scratch();
            const int target_seqs = std::max(need_seqs, cap_seqs);
            try {
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_q, static_cast<size_t>(target_seqs) * static_cast<size_t>(q_elems) * sizeof(fp16)),
                    "alloc prefetch_q");
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_sel_blocks, static_cast<size_t>(target_seqs) * static_cast<size_t>(block_topk) * sizeof(int32_t)),
                    "alloc prefetch_sel_blocks");
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_sel_counts, static_cast<size_t>(target_seqs) * sizeof(int32_t)),
                    "alloc prefetch_sel_counts");
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_starts, static_cast<size_t>(target_seqs + 1) * sizeof(uint32_t)),
                    "alloc prefetch_starts");
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_select_ctx, static_cast<size_t>(target_seqs) * sizeof(uint32_t)),
                    "alloc prefetch_select_ctx");
                check_prefetch_cuda(
                    cudaMalloc(&prefetch_skip_dense, static_cast<size_t>(target_seqs) * sizeof(uint8_t)),
                    "alloc prefetch_skip_dense");
            } catch (...) {
                free_seq_scratch();
                throw;
            }
            cap_seqs = target_seqs;
        }

        if (grow_scores) {
            if (prefetch_scores) {
                cudaFree(prefetch_scores);
                prefetch_scores = nullptr;
            }
            const int target_rows = std::max(need_score_rows, cap_score_rows);
            const int target_pools = std::max(max_pools, cap_max_pools);
            cap_score_rows = 0;
            cap_max_pools = 0;
            check_prefetch_cuda(
                cudaMalloc(&prefetch_scores,
                           static_cast<size_t>(target_rows) * static_cast<size_t>(target_pools) * sizeof(uint32_t)),
                "alloc prefetch_scores");
            cap_score_rows = target_rows;
            cap_max_pools = target_pools;
        }
        return true;
    }

    void invalidate_slot(int slot, cudaStream_t stream) {
        if (!active() || slot < 0 || slot >= pool_capacity || !prev_idx_q_valid) return;
        check_prefetch_cuda(
            cudaMemsetAsync(prev_idx_q_valid + static_cast<size_t>(slot) * num_kv_layers,
                            0, static_cast<size_t>(num_kv_layers) * sizeof(uint8_t), stream),
            "invalidate prefetch slot");
    }

    void clear_reset_slots(
        cudaStream_t compute_stream,
        const int32_t* seq_slots,
        const uint8_t* seq_resets,
        int num_seqs
    ) const {
        if (!active() || num_seqs <= 0 || !prev_idx_q_valid) return;
        clear_reset_slots_kernel<<<1, 256, 0, compute_stream>>>(
            prev_idx_q_valid, seq_slots, seq_resets, num_seqs, num_kv_layers);
        check_prefetch_cuda(cudaGetLastError(), "clear_reset_slots_kernel");
    }

    void save_prev_idx_q(
        cudaStream_t compute_stream,
        int kv_idx,
        const fp16* idx_q,
        const uint32_t* query_starts,
        const int32_t* seq_slots,
        int num_seqs,
        bool use_first_row = false
    ) const {
        if (!active() || kv_idx < 0 || kv_idx >= num_kv_layers || num_seqs <= 0 || !prev_idx_q) return;
        save_prev_idx_q_kernel<<<num_seqs, 256, 0, compute_stream>>>(
            idx_q, query_starts, seq_slots,
            prev_idx_q, prev_idx_q_valid,
            num_seqs, num_kv_layers, kv_idx, q_elems, use_first_row);
        check_prefetch_cuda(cudaGetLastError(), "save_prev_idx_q_kernel");
    }

    // Launches cross-layer async prefetch for KV layer `kv_idx` on `prefetch_stream`,
    // forked from `compute_stream` via `trigger_ev[kv_idx]` and terminated by `ready_ev[kv_idx]`.
    // 100% GPU-autonomous and CUDA Graph fork/join safe.
    void trigger_async_prefetch(
        cudaStream_t compute_stream,
        int kv_idx,
        const tiered_cache::TieredKvLayerView& tiered_view,
        const sparse_index::SparseIndexView& index_view,
        const uint32_t* query_starts,
        const uint32_t* context_lens,
        const int32_t* block_tables,
        const int32_t* seq_slots,
        const uint8_t* seq_resets,
        int num_seqs,
        int max_blocks_stride,
        int max_pools,
        int num_kv_heads,
        int block_size,
        int cr,
        bool use_mma
    ) {
        if (!has_async_trigger_for_kv(kv_idx) || num_seqs <= 0) return;
        if (!prev_idx_q || !prev_idx_q_valid) {
            throw std::runtime_error("TieredPrefetchEngine::trigger_async_prefetch: predictor pool not initialized");
        }
        if (num_seqs > cap_seqs || max_pools > cap_max_pools || cap_score_rows <= 0) {
            throw std::runtime_error("TieredPrefetchEngine::trigger_async_prefetch: step scratch not ensured");
        }

        const size_t k = static_cast<size_t>(kv_idx);
        check_prefetch_cuda(cudaEventRecord(trigger_ev[k], compute_stream), "record prefetch trigger_ev");
        check_prefetch_cuda(cudaStreamWaitEvent(prefetch_stream, trigger_ev[k], 0), "prefetch_stream wait trigger_ev");

        prefetch_prepare_kernel<<<num_seqs, 256, 0, prefetch_stream>>>(
            prev_idx_q, prev_idx_q_valid,
            query_starts, context_lens, seq_slots, seq_resets,
            prefetch_q, prefetch_starts, prefetch_select_ctx, prefetch_skip_dense,
            num_seqs, num_kv_layers, kv_idx, q_elems, qsa_sparse_threshold);
        check_prefetch_cuda(cudaGetLastError(), "prefetch_prepare_kernel");

        const int qsa_chunk = std::min(num_seqs, cap_score_rows);
        sparse_index::QsaIndexedSelector::select_with_bonus(
            prefetch_stream, prefetch_q, index_view,
            prefetch_starts, prefetch_select_ctx, block_tables,
            prefetch_scores, prefetch_sel_blocks, prefetch_sel_counts,
            num_seqs, num_seqs, max_blocks_stride,
            max_pools, block_size, cr,
            idx_h, idx_dk, block_topk,
            qsa_chunk, use_mma,
            tiered_view.virt_to_gpu, tiered_view.cache_bonus,
            tiered_view.sub_per_block, tiered_view.slot_tokens);

        prefetch_mask_invalid_counts_kernel<<<(num_seqs + 63) / 64, 64, 0, prefetch_stream>>>(
            prefetch_sel_counts, prefetch_skip_dense, num_seqs);
        check_prefetch_cuda(cudaGetLastError(), "prefetch_mask_invalid_counts_kernel");

        // Cache bonus was already applied inline by `select_with_bonus`; pass score_scratch=nullptr
        // so `launch_promote_kv` promotes selected cold sub-slots without double-counting bonus.
        // For single-sequence decode (`num_seqs == 1`), `compute_stream` runs a lightweight residual
        // catch-up promote for multi-row speculative misses and owns the `*cache_bonus` update.
        auto pf_promote_view = tiered_view;
        if (num_seqs == 1) pf_promote_view.target_promotes = 0u;
        tiered_cache::launch_promote_kv(
            prefetch_stream, pf_promote_view, promote_scratch,
            prefetch_starts, context_lens, block_tables,
            prefetch_sel_blocks, prefetch_sel_counts,
            num_seqs, num_seqs, max_blocks_stride,
            num_kv_heads, block_size, cr, block_topk,
            true, nullptr, 0, 0);

        check_prefetch_cuda(cudaEventRecord(ready_ev[k], prefetch_stream), "record prefetch ready_ev");
    }

    // Joins `prefetch_stream` back onto `compute_stream` before KV layer `kv_idx` reads/writes `tiered_view`.
    void wait_ready(cudaStream_t compute_stream, int kv_idx) const {
        if (!has_async_trigger_for_kv(kv_idx)) return;
        check_prefetch_cuda(
            cudaStreamWaitEvent(compute_stream, ready_ev[static_cast<size_t>(kv_idx)], 0),
            "compute_stream wait prefetch ready_ev");
    }

private:
    void free_pool_buffers() {
        if (prev_idx_q) { cudaFree(prev_idx_q); prev_idx_q = nullptr; }
        if (prev_idx_q_valid) { cudaFree(prev_idx_q_valid); prev_idx_q_valid = nullptr; }
        pool_capacity = 0;
    }

    void free_seq_scratch() {
        if (prefetch_q) { cudaFree(prefetch_q); prefetch_q = nullptr; }
        if (prefetch_sel_blocks) { cudaFree(prefetch_sel_blocks); prefetch_sel_blocks = nullptr; }
        if (prefetch_sel_counts) { cudaFree(prefetch_sel_counts); prefetch_sel_counts = nullptr; }
        if (prefetch_starts) { cudaFree(prefetch_starts); prefetch_starts = nullptr; }
        if (prefetch_select_ctx) { cudaFree(prefetch_select_ctx); prefetch_select_ctx = nullptr; }
        if (prefetch_skip_dense) { cudaFree(prefetch_skip_dense); prefetch_skip_dense = nullptr; }
        cap_seqs = 0;
    }

    void free_step_scratch() {
        free_seq_scratch();
        if (prefetch_scores) { cudaFree(prefetch_scores); prefetch_scores = nullptr; }
        cap_score_rows = 0;
        cap_max_pools = 0;
    }
};

} // namespace tiered_prefetch
