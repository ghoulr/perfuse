#pragma once

#include "qwen4_kv.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <atomic>
#include <cerrno>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#endif

namespace tiered_cache {

using qwen4_kv::tiered_tile_index;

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

// GPU-autonomous adaptive cache_bonus closed-loop controller parameters.
// Production default target_promotes=512 keeps cache_bonus==0.0f under normal single-request
// decode (~15-80 misses << 512) while smoothly activating under multi-request thrashing (> 512).
constexpr uint32_t DEFAULT_TARGET_PROMOTES = 512u;
constexpr float CACHE_BONUS_STEP_UP = 0.25f;
constexpr float CACHE_BONUS_STEP_DOWN = 0.05f;
constexpr float CACHE_BONUS_DECAY = 0.9f;
constexpr float CACHE_BONUS_MAX = 8.0f;

// Generic translation & Clock-LRU metadata view reusable across KV sub-slots and MoE experts.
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
// Contiguous sub-slot layout: [num_slots, nkv, slot_tokens] of QuantTileD256 on both GPU and Host.
struct TieredKvLayerView {
    qwen4_kv::QuantTileD256* gpu_k;   // [num_gpu_slots, nkv, slot_tokens]
    qwen4_kv::QuantTileD256* gpu_v;   // [num_gpu_slots, nkv, slot_tokens]
    qwen4_kv::QuantTileD256* host_k;  // [num_virt_slots, nkv, slot_tokens] (mapped pinned dev ptr)
    qwen4_kv::QuantTileD256* host_v;  // [num_virt_slots, nkv, slot_tokens] (mapped pinned dev ptr)
    int32_t* virt_to_gpu;             // [num_virt_slots]
    int32_t* gpu_to_virt;             // [num_gpu_slots]
    uint32_t* ref_bits;               // [num_gpu_slots]
    uint32_t* pin_epoch;              // [num_gpu_slots]
    uint32_t* clock_hand;             // [1]
    uint32_t* cur_epoch;              // [1]
    float* cache_bonus;               // [1] per-layer adaptive cache bonus (0.0f when uncontended)
    int num_gpu_slots;
    int num_virt_slots;
    int block_size;
    int slot_tokens;
    int sub_per_block;
    uint32_t slot_bytes;              // bytes per plane per physical sub-slot
    uint32_t target_promotes;         // cold miss budget per step (0 disables adaptive updates)

    __host__ __device__ __forceinline__ bool valid() const {
        return gpu_k != nullptr && host_k != nullptr && virt_to_gpu != nullptr;
    }

    __host__ __device__ __forceinline__ int num_gpu_blocks() const {
        return (sub_per_block > 0) ? (num_gpu_slots / sub_per_block) : num_gpu_slots;
    }

    __host__ __device__ __forceinline__ int num_virt_blocks() const {
        return (sub_per_block > 0) ? (num_virt_slots / sub_per_block) : num_virt_slots;
    }

    __host__ __device__ __forceinline__ TieredSlotTableView table() const {
        return TieredSlotTableView{
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch,
            num_gpu_slots, num_virt_slots
        };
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

constexpr int PROMOTE_MAX_COLD_QUEUE = 8192;
constexpr int PROMOTE_MAX_QUERY_ROWS = 32;
constexpr int PROMOTE_PLAN_THREADS = 512;
constexpr int PROMOTE_PLAN_WARPS = PROMOTE_PLAN_THREADS / 32;
constexpr int PROMOTE_COPY_GRID = 64;

template <typename T>
__device__ __forceinline__ T ld_relaxed_cta(const T* p) {
    static_assert(sizeof(T) == 4, "ld_relaxed_cta expects a 32-bit word");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t raw;
    asm volatile("ld.relaxed.cta.u32 %0, [%1];" : "=r"(raw) : "l"(p));
    return static_cast<T>(raw);
#else
    return *p;
#endif
}

// Step A: Parallel hit-pinning + vectorized Clock-LRU eviction planning + adaptive cache_bonus
// closed-loop controller for one KV layer.
// Grid: 1, Block: PROMOTE_PLAN_THREADS (512).
// - Marks all already-resident selected/tail sub-slots hot (`ref_bits = 1`, `pin_epoch = cur_epoch`)
//   in parallel across all 512 threads, skipping redundant global RMW atomics on already-marked slots.
// - Collects unique cold misses (`virt_to_gpu[virt_sub] == -1`) into shared memory using in-place
//   `-1 -> -2` atomicCAS deduplication, prioritizing active tail sub-slots first. When
//   `*view.cache_bonus > 0.0f` and `score_scratch` is supplied, skips enqueueing cold QSA sub-slots
//   whose score does not exceed `row_hot_floor + *view.cache_bonus` (unpromoted cold sub-slots
//   still attend with exact accuracy via zero-copy Mapped Host reads).
// - Allocates victim GPU slots in parallel across 512 coalesced Clock-LRU lanes per sweep step
//   (exact Clock-LRU second-chance & hand advancement semantics, restoring `-1` on any unpromoted
//   entries), then updates `*view.cache_bonus`.
// - Emits `(virt_sub, gpu_slot)` copy descriptors into `d_promote_list[0..*d_promote_count)`.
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
    int block_size, int cr, int block_topk, int max_promotes,
    const uint32_t* __restrict__ score_scratch = nullptr,
    int max_pools = 0,
    int score_t_offset = 0
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_wrapped;
    __shared__ uint32_t s_cold_cnt;
    __shared__ uint32_t s_raw_cold_cnt;
    __shared__ uint32_t s_has_sparse_row;
    __shared__ float s_cur_bonus;
    __shared__ float s_warp_min[PROMOTE_PLAN_WARPS];
    __shared__ int s_warp_cnt[PROMOTE_PLAN_WARPS];
    __shared__ uint32_t s_row_has_hot;
    __shared__ float s_row_hot_floor;
    __shared__ uint32_t s_hand;
    __shared__ int s_claimed;
    __shared__ int s_last_claimed_slot;
    __shared__ int s_pass0_second_chance;
    __shared__ int s_batch_tot;
    __shared__ int s_visited;
    __shared__ int s_row_t[PROMOTE_MAX_QUERY_ROWS];
    __shared__ int s_row_s[PROMOTE_MAX_QUERY_ROWS];
    __shared__ int s_row_attend[PROMOTE_MAX_QUERY_ROWS];
    __shared__ int s_row_nsel[PROMOTE_MAX_QUERY_ROWS];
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
        s_raw_cold_cnt = 0u;
        s_has_sparse_row = 0u;
        s_cur_bonus = (view.cache_bonus != nullptr && view.target_promotes > 0u)
            ? (*view.cache_bonus)
            : 0.0f;
    }
    __syncthreads();
    if (s_wrapped != 0u) {
        for (int g = tid; g < view.num_gpu_slots; g += blockDim.x) {
            __stcg(&view.pin_epoch[g], 0u);
        }
        __syncthreads();
    }

    const uint32_t epoch = s_epoch;
    const int n_virt = view.num_virt_slots;
    const int n_gpu = view.num_gpu_slots;
    const int eff_st = (view.slot_tokens > 0) ? view.slot_tokens : block_size;
    const int spb = (view.sub_per_block > 0) ? view.sub_per_block : (block_size / eff_st);
    const float cur_bonus = s_cur_bonus;

    auto mark_hot = [&](int32_t g) {
        if (ld_relaxed_cta(&view.ref_bits[g]) == 0u) atomicExch(&view.ref_bits[g], 1u);
        if (ld_relaxed_cta(&view.pin_epoch[g]) != epoch) atomicExch(&view.pin_epoch[g], epoch);
    };

    auto try_enqueue_cold = [&](int32_t vs) {
        if (ld_relaxed_cta(&s_cold_cnt) >= static_cast<uint32_t>(PROMOTE_MAX_COLD_QUEUE)) return;
        if (atomicCAS(&view.virt_to_gpu[vs], -1, -2) == -1) {
            const uint32_t idx = atomicAdd(&s_cold_cnt, 1u);
            if (idx < static_cast<uint32_t>(PROMOTE_MAX_COLD_QUEUE)) {
                s_cold_queue[idx] = vs;
            } else {
                atomicExch(&view.virt_to_gpu[vs], -1);
            }
        }
    };

    auto touch_slot = [&](int32_t vs) {
        if (vs < 0 || vs >= n_virt) return;
        const int32_t g = ld_relaxed_cta(&view.virt_to_gpu[vs]);
        if (g >= 0) {
            mark_hot(g);
        } else {
            atomicAdd(&s_raw_cold_cnt, 1u);
            if (g == -1) try_enqueue_cold(vs);
        }
    };

    auto touch_logical_sub = [&](const int32_t* bt, int ls) {
        const int lb = (spb == 4) ? (ls >> 2) : (ls / spb);
        const int sub_off = (spb == 4) ? (ls & 3) : (ls % spb);
        if (lb >= 0 && lb < max_blocks_per_seq) {
            const int32_t pb = bt[lb];
            if (pb >= 0) {
                const int32_t vs = (spb == 4) ? ((pb << 2) | sub_off) : (pb * spb + sub_off);
                touch_slot(vs);
            }
        }
    };

    // Map multi-sequence loops across warps (16 warps = 16 concurrent sequences) and
    // single-sequence loops across all 512 threads to avoid idle lanes without staging smem.
    const int seq_start = (num_seqs > 1) ? wid : 0;
    const int seq_stride = (num_seqs > 1) ? PROMOTE_PLAN_WARPS : 1;
    const int sub_start = (num_seqs > 1) ? lane : tid;
    const int sub_stride = (num_seqs > 1) ? 32 : blockDim.x;

    // 1. Always prioritize newly written / active tail sub-slots for every sequence so
    //    recent decode/verify tokens remain GPU-hot for write-through and tail attention.
    for (int s = seq_start; s < num_seqs; s += seq_stride) {
        const int q_start = static_cast<int>(query_starts[s]);
        const int q_end = static_cast<int>(query_starts[s + 1]);
        const int q_len = q_end - q_start;
        const int ctx_len = static_cast<int>(context_lens[s]);
        if (ctx_len <= 0 || q_len <= 0) continue;
        const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
        const int first_pos = max(0, ctx_len - q_len);
        const int sub_lo = (eff_st == 4) ? (first_pos >> 2) : (first_pos / eff_st);
        const int sub_hi = (eff_st == 4) ? ((ctx_len - 1) >> 2) : ((ctx_len - 1) / eff_st);
        // Cap tail scan per sequence for huge prefill chunks so cold queue retains room for QSA pools.
        const int tail_start = max(sub_lo, sub_hi - 63);
        for (int ls = tail_start + sub_start; ls <= sub_hi; ls += sub_stride) {
            touch_logical_sub(bt, ls);
        }
    }
    __syncthreads();

    // 2. Scan dense history or QSA-selected pools across active query rows.
    if constexpr (!Sparse) {
        const int max_subs = max_blocks_per_seq * spb;
        for (int s = seq_start; s < num_seqs; s += seq_stride) {
            const int ctx_len = static_cast<int>(context_lens[s]);
            if (ctx_len <= 0) continue;
            const int num_subs = min(max_subs, (ctx_len + eff_st - 1) / eff_st);
            const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
            if (spb == 4) {
                const int num_blks = (num_subs + 3) >> 2;
                for (int lb = sub_start; lb < num_blks; lb += sub_stride) {
                    const int32_t pb = bt[lb];
                    if (pb < 0 || pb > (n_virt >> 2)) continue;
                    const int valid = min(4, num_subs - (lb << 2));
                    const int32_t vs0 = pb << 2;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if (k < valid) touch_slot(vs0 + k);
                    }
                }
            } else {
                for (int ls = sub_start; ls < num_subs; ls += sub_stride) {
                    touch_logical_sub(bt, ls);
                }
            }
        }
    } else {
        auto resolve_pool_sub = [&](const int32_t* bt, int32_t pool_id) -> int32_t {
            if (pool_id < 0) return -1;
            if (block_size == 16 && cr == 4 && eff_st == 4 && spb == 4) {
                const int lb = pool_id >> 2;
                if (lb >= max_blocks_per_seq) return -1;
                const int32_t pb = bt[lb];
                return (pb >= 0) ? ((pb << 2) | (pool_id & 3)) : -1;
            }
            if (eff_st == cr) {
                const int lb = pool_id / spb;
                if (lb >= max_blocks_per_seq) return -1;
                const int32_t pb = bt[lb];
                return (pb >= 0) ? (pb * spb + (pool_id % spb)) : -1;
            }
            const int64_t kv_pos = static_cast<int64_t>(pool_id) * cr;
            const int lb = (block_size == 16)
                ? static_cast<int>(kv_pos >> 4)
                : static_cast<int>(kv_pos / block_size);
            if (lb < 0 || lb >= max_blocks_per_seq) return -1;
            const int32_t pb = bt[lb];
            if (pb < 0) return -1;
            const int blk_off = (block_size == 16)
                ? static_cast<int>(kv_pos & 15)
                : static_cast<int>(kv_pos % block_size);
            return pb * spb + (blk_off / eff_st);
        };
        const int subs_per_pool = (eff_st < cr) ? (cr / eff_st) : 1;

        // For decode/verify (T <= 32), inspect every query token. For large prefill chunks (T > 32),
        // sample strided query rows so the shared working set is promoted in bounded time while any
        // unpromoted cold sub-slots read seamlessly from mapped host memory.
        const int row_count = min(T, PROMOTE_MAX_QUERY_ROWS);
        const int row_stride = (T <= PROMOTE_MAX_QUERY_ROWS) ? 1 : max(1, T / PROMOTE_MAX_QUERY_ROWS);
        if (tid < row_count) {
            const int t = (tid == row_count - 1) ? (T - 1) : (tid * row_stride);
            int s = 0;
            while (s + 1 < num_seqs && static_cast<int>(query_starts[s + 1]) <= t) ++s;
            const int q_end = static_cast<int>(query_starts[s + 1]);
            const int ctx_len = static_cast<int>(context_lens[s]);
            const int attend_len = ctx_len - (q_end - 1 - t);
            s_row_t[tid] = t;
            s_row_s[tid] = s;
            s_row_attend[tid] = attend_len;
            s_row_nsel[tid] = (attend_len > 0) ? sel_counts[t] : 0;
        }
        __syncthreads();

        for (int r = 0; r < row_count; ++r) {
            const int attend_len = s_row_attend[r];
            if (attend_len <= 0) continue;
            const int t = s_row_t[r];
            const int s = s_row_s[r];
            const int32_t* bt = block_tables + static_cast<size_t>(s) * max_blocks_per_seq;
            const int n_sel = s_row_nsel[r];
            if (n_sel < 0) {
                // Dense fallback below QSA sparse threshold.
                const int max_subs = max_blocks_per_seq * spb;
                const int num_subs = min(max_subs, (attend_len + eff_st - 1) / eff_st);
                for (int ls = tid; ls < num_subs; ls += blockDim.x) {
                    touch_logical_sub(bt, ls);
                }
            } else {
                if (tid == 0) s_has_sparse_row = 1u;
                const int capped_sel = min(n_sel, block_topk);
                const int32_t* sb = sel_blocks + static_cast<size_t>(t) * block_topk;
                const bool use_bonus_filter =
                    (cur_bonus > 0.0f) && (score_scratch != nullptr) &&
                    (max_pools > 0) && (t >= score_t_offset);

                if (!use_bonus_filter) {
                    for (int k = tid; k < capped_sel; k += blockDim.x) {
                        const int32_t vs0 = resolve_pool_sub(bt, sb[k]);
                        if (vs0 >= 0) {
                            for (int d = 0; d < subs_per_pool; ++d) {
                                touch_slot(vs0 + d);
                            }
                        }
                    }
                } else {
                    const uint32_t* row_scores =
                        score_scratch + static_cast<size_t>(t - score_t_offset) * max_pools;
                    float my_min = INFINITY;
                    for (int k = tid; k < capped_sel; k += blockDim.x) {
                        const int32_t p = sb[k];
                        const int32_t vs0 = resolve_pool_sub(bt, p);
                        if (vs0 < 0 || vs0 >= n_virt) continue;
                        bool all_hot = true;
                        for (int d = 0; d < subs_per_pool; ++d) {
                            const int32_t vs = vs0 + d;
                            if (vs >= n_virt) { all_hot = false; break; }
                            const int32_t g = ld_relaxed_cta(&view.virt_to_gpu[vs]);
                            if (g >= 0) {
                                mark_hot(g);
                            } else {
                                all_hot = false;
                            }
                        }
                        if (all_hot && p >= 0 && p < max_pools) {
                            my_min = fminf(my_min, __uint_as_float(row_scores[p]));
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        my_min = fminf(my_min, __shfl_xor_sync(0xffffffffu, my_min, off));
                    }
                    if (lane == 0) s_warp_min[wid] = my_min;
                    __syncthreads();
                    if (wid == 0) {
                        float wmin = (lane < PROMOTE_PLAN_WARPS) ? s_warp_min[lane] : INFINITY;
                        #pragma unroll
                        for (int off = PROMOTE_PLAN_WARPS >> 1; off > 0; off >>= 1) {
                            wmin = fminf(wmin, __shfl_xor_sync(0xffffffffu, wmin, off));
                        }
                        if (lane == 0) {
                            const bool has_hot = isfinite(wmin);
                            s_row_has_hot = has_hot ? 1u : 0u;
                            s_row_hot_floor = has_hot ? wmin : 0.0f;
                        }
                    }
                    __syncthreads();

                    const bool has_hot = (s_row_has_hot != 0u);
                    const float threshold = s_row_hot_floor + cur_bonus;
                    for (int k = tid; k < capped_sel; k += blockDim.x) {
                        const int32_t p = sb[k];
                        const int32_t vs0 = resolve_pool_sub(bt, p);
                        if (vs0 < 0 || vs0 >= n_virt) continue;
                        const float sc = (p >= 0 && p < max_pools)
                            ? __uint_as_float(row_scores[p])
                            : INFINITY;
                        const bool admit = !has_hot || (sc > threshold);
                        for (int d = 0; d < subs_per_pool; ++d) {
                            const int32_t vs = vs0 + d;
                            if (vs >= n_virt) break;
                            const int32_t g = ld_relaxed_cta(&view.virt_to_gpu[vs]);
                            if (g < 0) {
                                atomicAdd(&s_raw_cold_cnt, 1u);
                                if (admit && g == -1) {
                                    try_enqueue_cold(vs);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
    __syncthreads();

    // 3. Parallel 512-wide coalesced Clock-LRU victim allocation & closed-loop cache_bonus update.
    // Every `s_cold_queue[0..cold_n)` entry is guaranteed pairwise distinct with `virt_to_gpu[vs] == -2`.
    const uint32_t cold_n = min(s_cold_cnt, static_cast<uint32_t>(PROMOTE_MAX_COLD_QUEUE));
    const int cap = max(0, min(max_promotes, n_gpu));
    const int need = min(static_cast<int>(cold_n), cap);

    if (tid == 0) {
        const uint32_t h = *view.clock_hand;
        s_hand = (n_gpu > 0 && h < static_cast<uint32_t>(n_gpu)) ? h : 0u;
        s_claimed = 0;
        s_last_claimed_slot = 0;
        s_pass0_second_chance = 0;
    }
    __syncthreads();

    if (need > 0 && n_gpu > 0) {
        for (int pass = 0; pass < 2 && s_claimed < need; ++pass) {
            int scanned = 0;
            while (scanned < n_gpu && s_claimed < need) {
                const int batch_len = min(static_cast<int>(blockDim.x), n_gpu - scanned);
                const uint32_t cur_hand = s_hand;
                const int prev_claimed = s_claimed;
                const int rem = need - prev_claimed;

                int slot = 0;
                int32_t cur_v = -1;
                bool unpinned = false;
                bool claimable = false;
                bool second_chance = false;

                if (tid < batch_len) {
                    const uint32_t raw_pos = cur_hand + static_cast<uint32_t>(tid);
                    slot = (raw_pos < static_cast<uint32_t>(n_gpu))
                        ? static_cast<int>(raw_pos)
                        : static_cast<int>(raw_pos - static_cast<uint32_t>(n_gpu));
                    const uint32_t pe = __ldcg(&view.pin_epoch[slot]);
                    unpinned = (pe != epoch);
                    if (unpinned) {
                        cur_v = __ldcg(&view.gpu_to_virt[slot]);
                        if (cur_v < 0) {
                            claimable = true;
                        } else {
                            const uint32_t rb = __ldcg(&view.ref_bits[slot]);
                            claimable = (rb == 0u);
                            second_chance = !claimable;
                        }
                    }
                }

                const unsigned mask = __ballot_sync(0xffffffffu, claimable);
                const int lane_rank = __popc(mask & ((1u << lane) - 1u));
                if (lane == 0) s_warp_cnt[wid] = __popc(mask);
                if (pass == 0 && __any_sync(0xffffffffu, second_chance) && lane == 0) {
                    atomicExch(&s_pass0_second_chance, 1);
                }
                __syncthreads();

                if (wid == 0) {
                    const int w = (lane < PROMOTE_PLAN_WARPS) ? s_warp_cnt[lane] : 0;
                    int inc = w;
                    #pragma unroll
                    for (int off = 1; off < PROMOTE_PLAN_WARPS; off <<= 1) {
                        const int up = __shfl_up_sync(0xffffffffu, inc, off);
                        if (lane >= off) inc += up;
                    }
                    if (lane < PROMOTE_PLAN_WARPS) s_warp_cnt[lane] = inc - w;
                    if (lane == PROMOTE_PLAN_WARPS - 1) s_batch_tot = inc;
                }
                __syncthreads();

                const int batch_tot = s_batch_tot;
                const int take = min(batch_tot, rem);
                const int rank = s_warp_cnt[wid] + lane_rank;
                const bool i_claim = claimable && (rank < rem);
                if (batch_tot < rem) {
                    if (tid == 0) s_visited = batch_len;
                } else if (i_claim && rank == rem - 1) {
                    s_visited = tid + 1;
                }
                if (i_claim && rank == take - 1) {
                    s_last_claimed_slot = slot;
                }
                __syncthreads();

                const int visited = s_visited;
                if (i_claim) {
                    const int out_idx = prev_claimed + rank;
                    const int32_t vs = s_cold_queue[out_idx];
                    if (cur_v >= 0) {
                        __stcg(&view.virt_to_gpu[cur_v], -1);
                    }
                    __stcg(&view.virt_to_gpu[vs], slot);
                    __stcg(&view.gpu_to_virt[slot], vs);
                    __stcg(&view.ref_bits[slot], 1u);
                    __stcg(&view.pin_epoch[slot], epoch);
                    d_promote_list[out_idx] = PromotePair{vs, slot};
                } else if (second_chance && tid < visited) {
                    __stcg(&view.ref_bits[slot], 0u);
                }

                if (tid == 0) {
                    s_claimed = prev_claimed + take;
                    const uint32_t next_h = cur_hand + static_cast<uint32_t>(visited);
                    s_hand = (next_h < static_cast<uint32_t>(n_gpu))
                        ? next_h
                        : (next_h - static_cast<uint32_t>(n_gpu));
                }
                scanned += batch_len;
                __syncthreads();
            }

            if (pass == 0 && s_pass0_second_chance == 0) break;
        }
        // Match clock_claim_slot's 2*n_gpu+1 failed probe hand advancement when GPU slots are exhausted.
        if (s_claimed < need && tid == 0) {
            const uint32_t base = (s_claimed > 0)
                ? (static_cast<uint32_t>(s_last_claimed_slot) + 2u)
                : (s_hand + 1u);
            s_hand = base % static_cast<uint32_t>(n_gpu);
        }
    }

    // Restore `-1` for any queued cold virtual slots that were not promoted (cap hit or all slots pinned).
    const int num_promotes = s_claimed;
    for (uint32_t i = static_cast<uint32_t>(num_promotes) + tid; i < cold_n; i += blockDim.x) {
        __stcg(&view.virt_to_gpu[s_cold_queue[i]], -1);
    }

    if (tid == 0) {
        *view.clock_hand = s_hand;
        *d_promote_count = static_cast<uint32_t>(num_promotes);

        if constexpr (Sparse) {
            if (s_has_sparse_row != 0u && view.cache_bonus != nullptr && view.target_promotes > 0u) {
                float b = cur_bonus;
                if (s_raw_cold_cnt > view.target_promotes) {
                    b = fminf(CACHE_BONUS_MAX, b + CACHE_BONUS_STEP_UP);
                } else {
                    b = fmaxf(0.0f, b * CACHE_BONUS_DECAY - CACHE_BONUS_STEP_DOWN);
                }
                *view.cache_bonus = b;
            }
        }
    }
}

// Step B: Generic coalesced 128-bit `uint4` H2D copy of promoted slots (Host Mapped -> GPU HBM).
// Decoupled from KV tile types: operates on 1 or 2 generic 16-byte-aligned planes of `u4_per_plane_slot`
// uint4 elements per slot (`slot_bytes / 16`). Reusable for both K+V sub-slots and single-plane MoE experts.
// Grid: fixed (e.g. PROMOTE_COPY_GRID), Block: 256 -> 100% CUDA Graph compatible.
__global__ void tiered_kv_promote_copy_kernel(
    const void* __restrict__ host_plane0,
    void* __restrict__ gpu_plane0,
    const void* __restrict__ host_plane1,
    void* __restrict__ gpu_plane1,
    const PromotePair* __restrict__ promote_list,
    const uint32_t* __restrict__ promote_count,
    int u4_per_plane_slot
) {
    const uint32_t count = *promote_count;
    if (count == 0u || u4_per_plane_slot <= 0) return;

    const int tid = threadIdx.x;
    const size_t total_u4 = static_cast<size_t>(u4_per_plane_slot);
    const bool dual_plane = (host_plane1 != nullptr && gpu_plane1 != nullptr);

    if (dual_plane) {
        // Split 256 threads into two 128-thread warp-aligned halves so plane 0 (K) and plane 1 (V)
        // stream concurrently with exact 128-byte coalesced warp alignment (e.g. 72 uint4s = 1 pass!).
        const bool is_p1 = (tid >= 128);
        const int lt = is_p1 ? (tid - 128) : tid;
        const uint4* __restrict__ src_base = static_cast<const uint4*>(is_p1 ? host_plane1 : host_plane0);
        uint4* __restrict__ dst_base = static_cast<uint4*>(is_p1 ? gpu_plane1 : gpu_plane0);

        for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
            const PromotePair p = promote_list[i];
            const uint4* __restrict__ src = src_base + static_cast<size_t>(p.virt_slot) * total_u4;
            uint4* __restrict__ dst = dst_base + static_cast<size_t>(p.gpu_slot) * total_u4;
            for (size_t u = static_cast<size_t>(lt); u < total_u4; u += 128u) {
                dst[u] = src[u];
            }
        }
    } else {
        const uint4* __restrict__ src_base = static_cast<const uint4*>(host_plane0);
        uint4* __restrict__ dst_base = static_cast<uint4*>(gpu_plane0);
        for (uint32_t i = blockIdx.x; i < count; i += gridDim.x) {
            const PromotePair p = promote_list[i];
            const uint4* __restrict__ src = src_base + static_cast<size_t>(p.virt_slot) * total_u4;
            uint4* __restrict__ dst = dst_base + static_cast<size_t>(p.gpu_slot) * total_u4;
            for (size_t u = static_cast<size_t>(tid); u < total_u4; u += static_cast<size_t>(blockDim.x)) {
                dst[u] = src[u];
            }
        }
    }
}

// Invalidates all `sub_per_block` GPU hot cache entries for mutated logical virtual blocks
// (CoW copy destinations, Strata reload destinations, or block reuse) across tiered KV layers.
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
    const int spb = (view.sub_per_block > 0) ? view.sub_per_block : 1;
    const uint64_t base = static_cast<uint64_t>(virt_blocks[idx]) * static_cast<uint64_t>(spb);
    if (base >= static_cast<uint64_t>(view.num_virt_slots)) return;

    for (int sub = 0; sub < spb; ++sub) {
        const uint64_t vs = base + static_cast<uint64_t>(sub);
        if (vs >= static_cast<uint64_t>(view.num_virt_slots)) break;
        const int32_t slot = atomicExch(&view.virt_to_gpu[vs], -1);
        if (slot >= 0) {
            view.gpu_to_virt[slot] = -1;
            view.ref_bits[slot] = 0u;
            view.pin_epoch[slot] = 0u;
        }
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

constexpr size_t TIERED_PARALLEL_HOST_MIN_BYTES = 16ULL << 20;
constexpr unsigned TIERED_PARALLEL_HOST_MAX_THREADS = 4u;

inline void free_tiered_host_mapped(void*& ptr, size_t& mmap_bytes) noexcept {
    if (!ptr) {
        mmap_bytes = 0;
        return;
    }
    if (mmap_bytes > 0) {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        // Only munmap once the CUDA driver confirms the range is no longer pinned for DMA.
        const cudaError_t unreg = cudaHostUnregister(ptr);
        if (unreg == cudaSuccess || unreg == cudaErrorHostMemoryNotRegistered) {
            munmap(ptr, mmap_bytes);
        }
        if (unreg != cudaSuccess) (void)cudaGetLastError();
#endif
    } else {
        const cudaError_t ferr = cudaFreeHost(ptr);
        if (ferr != cudaSuccess) (void)cudaGetLastError();
    }
    ptr = nullptr;
    mmap_bytes = 0;
}

inline void alloc_tiered_host_mapped(
    void*& out_ptr,
    qwen4_kv::QuantTileD256*& out_dev,
    size_t& out_mmap_bytes,
    size_t bytes,
    const char* alloc_what,
    const char* map_what
) {
    out_ptr = nullptr;
    out_dev = nullptr;
    out_mmap_bytes = 0;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
    const long page_raw = sysconf(_SC_PAGESIZE);
    if (page_raw > 0 && bytes >= TIERED_PARALLEL_HOST_MIN_BYTES) {
        const size_t page = static_cast<size_t>(page_raw);
        if (bytes <= SIZE_MAX - (page - 1)) {
            const size_t map_bytes = ((bytes + page - 1) / page) * page;
            void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p != MAP_FAILED) {
                const size_t total_pages = map_bytes / page;
                const unsigned hw = std::thread::hardware_concurrency();
                const unsigned n_threads = std::max(1u, std::min({
                    TIERED_PARALLEL_HOST_MAX_THREADS,
                    (hw > 0u) ? hw : 1u,
                    static_cast<unsigned>(std::min<size_t>(total_pages, TIERED_PARALLEL_HOST_MAX_THREADS))
                }));
                std::atomic<int> madv_err{0};
                auto populate_shard = [&](unsigned tid) noexcept {
                    const size_t p_begin = (total_pages * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                    const size_t p_end = (total_pages * static_cast<size_t>(tid + 1u)) / static_cast<size_t>(n_threads);
                    if (p_end <= p_begin) return;
                    uint8_t* addr = static_cast<uint8_t*>(p) + p_begin * page;
                    const size_t len = (p_end - p_begin) * page;
                    if (madvise(addr, len, MADV_POPULATE_WRITE) != 0) {
                        int e = errno;
                        int expected = 0;
                        madv_err.compare_exchange_strong(expected, e, std::memory_order_relaxed);
                    }
                };

                std::thread workers[TIERED_PARALLEL_HOST_MAX_THREADS - 1u];
                unsigned spawned = 0u;
                for (unsigned tid = 1u; tid < n_threads; ++tid) {
                    try {
                        workers[spawned] = std::thread([&, tid]() { populate_shard(tid); });
                        ++spawned;
                    } catch (...) {
                        break;
                    }
                }
                populate_shard(0u);
                for (unsigned tid = 1u + spawned; tid < n_threads; ++tid) {
                    populate_shard(tid);
                }
                for (unsigned i = 0u; i < spawned; ++i) {
                    workers[i].join();
                }

                if (madv_err.load(std::memory_order_relaxed) == 0) {
                    const cudaError_t reg_err = cudaHostRegister(p, map_bytes, cudaHostRegisterMapped);
                    if (reg_err == cudaSuccess) {
                        void* dp = nullptr;
                        const cudaError_t map_err = cudaHostGetDevicePointer(&dp, p, 0);
                        if (map_err == cudaSuccess) {
                            out_ptr = p;
                            out_dev = static_cast<qwen4_kv::QuantTileD256*>(dp);
                            out_mmap_bytes = map_bytes;
                            return;
                        }
                        (void)cudaGetLastError();
                        size_t tmp_bytes = map_bytes;
                        free_tiered_host_mapped(p, tmp_bytes);
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                if (p) munmap(p, map_bytes);
            }
        }
    }
#endif
    void* p = nullptr;
    check_tiered_cuda(cudaHostAlloc(&p, bytes, cudaHostAllocMapped), alloc_what);
    void* dp = nullptr;
    const cudaError_t map_err = cudaHostGetDevicePointer(&dp, p, 0);
    if (map_err != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFreeHost(p);
        check_tiered_cuda(map_err, map_what);
    }
    out_ptr = p;
    out_dev = static_cast<qwen4_kv::QuantTileD256*>(dp);
    out_mmap_bytes = 0;
}

struct TieredKvLayer {
    void* host_k_ptr = nullptr;
    void* host_v_ptr = nullptr;
    size_t host_k_mmap_bytes = 0;
    size_t host_v_mmap_bytes = 0;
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
    float* cache_bonus = nullptr;
    bool owns_gpu_kv = true;
    int num_gpu_blocks = 0;
    int num_virt_blocks = 0;
    int num_gpu_slots = 0;
    int num_virt_slots = 0;
    int block_size = 0;
    int slot_tokens = 0;
    int sub_per_block = 0;
    uint32_t slot_bytes = 0;
    uint32_t target_promotes = DEFAULT_TARGET_PROMOTES;
    size_t gpu_bytes = 0;
    size_t host_bytes = 0;

    TieredKvLayer() = default;
    ~TieredKvLayer() { reset(); }
    TieredKvLayer(const TieredKvLayer&) = delete;
    TieredKvLayer& operator=(const TieredKvLayer&) = delete;
    TieredKvLayer(TieredKvLayer&& o) noexcept
        : host_k_ptr(o.host_k_ptr), host_v_ptr(o.host_v_ptr),
          host_k_mmap_bytes(o.host_k_mmap_bytes), host_v_mmap_bytes(o.host_v_mmap_bytes),
          host_k_dev(o.host_k_dev), host_v_dev(o.host_v_dev),
          gpu_k(o.gpu_k), gpu_v(o.gpu_v),
          virt_to_gpu(o.virt_to_gpu), gpu_to_virt(o.gpu_to_virt),
          ref_bits(o.ref_bits), pin_epoch(o.pin_epoch),
          clock_hand(o.clock_hand), cur_epoch(o.cur_epoch),
          cache_bonus(o.cache_bonus),
          owns_gpu_kv(o.owns_gpu_kv),
          num_gpu_blocks(o.num_gpu_blocks), num_virt_blocks(o.num_virt_blocks),
          num_gpu_slots(o.num_gpu_slots), num_virt_slots(o.num_virt_slots),
          block_size(o.block_size), slot_tokens(o.slot_tokens),
          sub_per_block(o.sub_per_block), slot_bytes(o.slot_bytes),
          target_promotes(o.target_promotes),
          gpu_bytes(o.gpu_bytes), host_bytes(o.host_bytes) {
        o.host_k_ptr = nullptr;
        o.host_v_ptr = nullptr;
        o.host_k_mmap_bytes = 0;
        o.host_v_mmap_bytes = 0;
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
        o.cache_bonus = nullptr;
        o.owns_gpu_kv = true;
        o.num_gpu_blocks = 0;
        o.num_virt_blocks = 0;
        o.num_gpu_slots = 0;
        o.num_virt_slots = 0;
        o.block_size = 0;
        o.slot_tokens = 0;
        o.sub_per_block = 0;
        o.slot_bytes = 0;
        o.target_promotes = DEFAULT_TARGET_PROMOTES;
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
        free_tiered_host_mapped(host_k_ptr, host_k_mmap_bytes);
        free_tiered_host_mapped(host_v_ptr, host_v_mmap_bytes);
        host_k_dev = nullptr;
        host_v_dev = nullptr;
        if (owns_gpu_kv) {
            if (gpu_k) cudaFree(gpu_k);
            if (gpu_v) cudaFree(gpu_v);
        }
        gpu_k = nullptr;
        gpu_v = nullptr;
        owns_gpu_kv = true;
        if (virt_to_gpu) { cudaFree(virt_to_gpu); virt_to_gpu = nullptr; }
        if (gpu_to_virt) { cudaFree(gpu_to_virt); gpu_to_virt = nullptr; }
        if (ref_bits) { cudaFree(ref_bits); ref_bits = nullptr; }
        if (pin_epoch) { cudaFree(pin_epoch); pin_epoch = nullptr; }
        if (clock_hand) { cudaFree(clock_hand); clock_hand = nullptr; }
        if (cur_epoch) { cudaFree(cur_epoch); cur_epoch = nullptr; }
        if (cache_bonus) { cudaFree(cache_bonus); cache_bonus = nullptr; }
        num_gpu_blocks = 0;
        num_virt_blocks = 0;
        num_gpu_slots = 0;
        num_virt_slots = 0;
        block_size = 0;
        slot_tokens = 0;
        sub_per_block = 0;
        slot_bytes = 0;
        target_promotes = DEFAULT_TARGET_PROMOTES;
        gpu_bytes = 0;
        host_bytes = 0;
    }

    void init_with_gpu_slices(
        uint32_t virt_blocks,
        uint32_t gpu_blocks,
        uint32_t nkv,
        uint32_t blk_size,
        cudaStream_t stream,
        qwen4_kv::QuantTileD256* ext_gpu_k,
        qwen4_kv::QuantTileD256* ext_gpu_v,
        uint32_t phys_slot_tokens = 0,
        uint32_t promote_target = DEFAULT_TARGET_PROMOTES
    ) {
        reset();
        if (virt_blocks == 0 || gpu_blocks == 0 || gpu_blocks > virt_blocks || nkv == 0 || blk_size == 0) {
            throw std::runtime_error("invalid TieredKvLayer geometry");
        }
        if ((ext_gpu_k == nullptr) != (ext_gpu_v == nullptr)) {
            throw std::runtime_error("TieredKvLayer: ext_gpu_k and ext_gpu_v must both be null or both non-null");
        }
        const uint32_t eff_st = (phys_slot_tokens == 0) ? blk_size : phys_slot_tokens;
        if (eff_st == 0 || (blk_size % eff_st) != 0) {
            throw std::runtime_error("TieredKvLayer: block_size must be evenly divisible by slot_tokens");
        }
        const uint32_t spb = blk_size / eff_st;
        const uint64_t v_slots_64 = static_cast<uint64_t>(virt_blocks) * static_cast<uint64_t>(spb);
        const uint64_t g_slots_64 = static_cast<uint64_t>(gpu_blocks) * static_cast<uint64_t>(spb);
        if (v_slots_64 > static_cast<uint64_t>(INT32_MAX) || g_slots_64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("TieredKvLayer: sub-slot count exceeds int32 range");
        }
        const size_t s_bytes = static_cast<size_t>(nkv) * static_cast<size_t>(eff_st) * sizeof(qwen4_kv::QuantTileD256);
        if (s_bytes == 0 || (s_bytes % sizeof(uint4)) != 0 || s_bytes > UINT32_MAX) {
            throw std::runtime_error("TieredKvLayer: slot_bytes must be a positive 16-byte multiple");
        }
        try {
            // Contiguous sub-slot layout [num_slots, nkv, slot_tokens] occupies identical total bytes
            // as [num_blocks, nkv, block_size] so Strata L2 / CoW page geometry stays 100% unchanged.
            const size_t plane_host_bytes = qwen4_kv::kv_layer_bytes(virt_blocks, nkv, blk_size, qwen4_kv::HEAD_DIM, true);
            const size_t plane_gpu_bytes = qwen4_kv::kv_layer_bytes(gpu_blocks, nkv, blk_size, qwen4_kv::HEAD_DIM, true);

            alloc_tiered_host_mapped(host_k_ptr, host_k_dev, host_k_mmap_bytes, plane_host_bytes,
                                     "alloc tiered KV host_k", "map tiered KV host_k device pointer");
            alloc_tiered_host_mapped(host_v_ptr, host_v_dev, host_v_mmap_bytes, plane_host_bytes,
                                     "alloc tiered KV host_v", "map tiered KV host_v device pointer");

            if (ext_gpu_k != nullptr) {
                gpu_k = ext_gpu_k;
                gpu_v = ext_gpu_v;
                owns_gpu_kv = false;
            } else {
                owns_gpu_kv = true;
                check_tiered_cuda(cudaMalloc(&gpu_k, plane_gpu_bytes), "alloc tiered KV gpu_k");
                check_tiered_cuda(cudaMalloc(&gpu_v, plane_gpu_bytes), "alloc tiered KV gpu_v");
            }

            const size_t v2g_bytes = static_cast<size_t>(v_slots_64) * sizeof(int32_t);
            const size_t g2v_bytes = static_cast<size_t>(g_slots_64) * sizeof(int32_t);
            const size_t ref_bytes = static_cast<size_t>(g_slots_64) * sizeof(uint32_t);
            const size_t ep_bytes = static_cast<size_t>(g_slots_64) * sizeof(uint32_t);

            check_tiered_cuda(cudaMalloc(&virt_to_gpu, v2g_bytes), "alloc tiered virt_to_gpu");
            check_tiered_cuda(cudaMalloc(&gpu_to_virt, g2v_bytes), "alloc tiered gpu_to_virt");
            check_tiered_cuda(cudaMalloc(&ref_bits, ref_bytes), "alloc tiered ref_bits");
            check_tiered_cuda(cudaMalloc(&pin_epoch, ep_bytes), "alloc tiered pin_epoch");
            check_tiered_cuda(cudaMalloc(&clock_hand, sizeof(uint32_t)), "alloc tiered clock_hand");
            check_tiered_cuda(cudaMalloc(&cur_epoch, sizeof(uint32_t)), "alloc tiered cur_epoch");
            check_tiered_cuda(cudaMalloc(&cache_bonus, sizeof(float)), "alloc tiered cache_bonus");

            // Initialize mapping tables to -1 (0xFF bytes == -1 for int32_t) and counters/bonus to 0.
            check_tiered_cuda(cudaMemsetAsync(virt_to_gpu, 0xFF, v2g_bytes, stream), "init virt_to_gpu");
            check_tiered_cuda(cudaMemsetAsync(gpu_to_virt, 0xFF, g2v_bytes, stream), "init gpu_to_virt");
            check_tiered_cuda(cudaMemsetAsync(ref_bits, 0, ref_bytes, stream), "init ref_bits");
            check_tiered_cuda(cudaMemsetAsync(pin_epoch, 0, ep_bytes, stream), "init pin_epoch");
            check_tiered_cuda(cudaMemsetAsync(clock_hand, 0, sizeof(uint32_t), stream), "init clock_hand");
            check_tiered_cuda(cudaMemsetAsync(cur_epoch, 0, sizeof(uint32_t), stream), "init cur_epoch");
            check_tiered_cuda(cudaMemsetAsync(cache_bonus, 0, sizeof(float), stream), "init cache_bonus");

            num_gpu_blocks = static_cast<int>(gpu_blocks);
            num_virt_blocks = static_cast<int>(virt_blocks);
            num_gpu_slots = static_cast<int>(g_slots_64);
            num_virt_slots = static_cast<int>(v_slots_64);
            block_size = static_cast<int>(blk_size);
            slot_tokens = static_cast<int>(eff_st);
            sub_per_block = static_cast<int>(spb);
            slot_bytes = static_cast<uint32_t>(s_bytes);
            target_promotes = promote_target;
            gpu_bytes = 2 * plane_gpu_bytes + v2g_bytes + g2v_bytes + ref_bytes + ep_bytes +
                        2 * sizeof(uint32_t) + sizeof(float);
            host_bytes = 2 * plane_host_bytes;
        } catch (...) {
            reset();
            throw;
        }
    }

    void init(
        uint32_t virt_blocks,
        uint32_t gpu_blocks,
        uint32_t nkv,
        uint32_t blk_size,
        cudaStream_t stream,
        uint32_t phys_slot_tokens = 0,
        uint32_t promote_target = DEFAULT_TARGET_PROMOTES
    ) {
        init_with_gpu_slices(virt_blocks, gpu_blocks, nkv, blk_size, stream,
                             nullptr, nullptr, phys_slot_tokens, promote_target);
    }

    // Invalidates all GPU hot-cache entries on `stream` without modifying Host Mapped backing.
    void clear_gpu_mapping_async(cudaStream_t stream) const {
        if (!virt_to_gpu || !gpu_to_virt) return;
        check_tiered_cuda(cudaMemsetAsync(virt_to_gpu, 0xFF,
                                          static_cast<size_t>(num_virt_slots) * sizeof(int32_t), stream),
                          "clear tiered virt_to_gpu");
        check_tiered_cuda(cudaMemsetAsync(gpu_to_virt, 0xFF,
                                          static_cast<size_t>(num_gpu_slots) * sizeof(int32_t), stream),
                          "clear tiered gpu_to_virt");
        check_tiered_cuda(cudaMemsetAsync(ref_bits, 0,
                                          static_cast<size_t>(num_gpu_slots) * sizeof(uint32_t), stream),
                          "clear tiered ref_bits");
        check_tiered_cuda(cudaMemsetAsync(pin_epoch, 0,
                                          static_cast<size_t>(num_gpu_slots) * sizeof(uint32_t), stream),
                          "clear tiered pin_epoch");
        check_tiered_cuda(cudaMemsetAsync(clock_hand, 0, sizeof(uint32_t), stream), "clear tiered clock_hand");
        check_tiered_cuda(cudaMemsetAsync(cur_epoch, 0, sizeof(uint32_t), stream), "clear tiered cur_epoch");
        check_tiered_cuda(cudaMemsetAsync(cache_bonus, 0, sizeof(float), stream), "clear tiered cache_bonus");
    }

    TieredKvLayerView view() const {
        return TieredKvLayerView{
            gpu_k, gpu_v, host_k_dev, host_v_dev,
            virt_to_gpu, gpu_to_virt, ref_bits, pin_epoch, clock_hand, cur_epoch, cache_bonus,
            num_gpu_slots, num_virt_slots, block_size, slot_tokens, sub_per_block,
            slot_bytes, target_promotes
        };
    }
};

// Unified contiguous GPU KV HBM pool shared across all tiered KV layers (0 bytes extra VRAM).
// Normal operation assigns layer i to [i * single_layer_gpu_slots .. (i + 1) * single_layer_gpu_slots).
// Adaptive Layer-Grouped Prefill temporarily rebinds K active KV layers to larger contiguous
// slices of size `total_gpu_slots / K` and restores normal slices upon completion.
struct TieredKvGpuPool {
    qwen4_kv::QuantTileD256* gpu_k_pool = nullptr;
    qwen4_kv::QuantTileD256* gpu_v_pool = nullptr;
    int num_layers = 0;
    int single_layer_gpu_slots = 0;
    int total_gpu_slots = 0;
    size_t slot_tiles = 0;
    size_t plane_layer_bytes = 0;

    TieredKvGpuPool() = default;
    ~TieredKvGpuPool() { reset(); }
    TieredKvGpuPool(const TieredKvGpuPool&) = delete;
    TieredKvGpuPool& operator=(const TieredKvGpuPool&) = delete;

    void reset() {
        if (gpu_k_pool) { cudaFree(gpu_k_pool); gpu_k_pool = nullptr; }
        if (gpu_v_pool) { cudaFree(gpu_v_pool); gpu_v_pool = nullptr; }
        num_layers = 0;
        single_layer_gpu_slots = 0;
        total_gpu_slots = 0;
        slot_tiles = 0;
        plane_layer_bytes = 0;
    }

    void init(
        int n_layers,
        uint32_t gpu_blocks_per_layer,
        uint32_t nkv,
        uint32_t blk_size,
        uint32_t phys_slot_tokens = 0
    ) {
        reset();
        if (n_layers <= 0 || gpu_blocks_per_layer == 0 || nkv == 0 || blk_size == 0) {
            throw std::runtime_error("invalid TieredKvGpuPool geometry");
        }
        const uint32_t eff_st = (phys_slot_tokens == 0) ? blk_size : phys_slot_tokens;
        if (eff_st == 0 || (blk_size % eff_st) != 0) {
            throw std::runtime_error("TieredKvGpuPool: block_size must be evenly divisible by slot_tokens");
        }
        const uint32_t spb = blk_size / eff_st;
        const uint64_t layer_slots_64 = static_cast<uint64_t>(gpu_blocks_per_layer) * static_cast<uint64_t>(spb);
        const uint64_t total_slots_64 = static_cast<uint64_t>(n_layers) * layer_slots_64;
        if (total_slots_64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("TieredKvGpuPool: total GPU sub-slot count exceeds int32 range");
        }
        const size_t per_layer_bytes = qwen4_kv::kv_layer_bytes(
            gpu_blocks_per_layer, nkv, blk_size, qwen4_kv::HEAD_DIM, true);
        const size_t total_plane_bytes = static_cast<size_t>(n_layers) * per_layer_bytes;
        try {
            check_tiered_cuda(cudaMalloc(&gpu_k_pool, total_plane_bytes), "alloc TieredKvGpuPool gpu_k_pool");
            check_tiered_cuda(cudaMalloc(&gpu_v_pool, total_plane_bytes), "alloc TieredKvGpuPool gpu_v_pool");
            num_layers = n_layers;
            single_layer_gpu_slots = static_cast<int>(layer_slots_64);
            total_gpu_slots = static_cast<int>(total_slots_64);
            slot_tiles = static_cast<size_t>(nkv) * static_cast<size_t>(eff_st);
            plane_layer_bytes = per_layer_bytes;
        } catch (...) {
            reset();
            throw;
        }
    }

    bool active() const noexcept {
        return gpu_k_pool != nullptr && gpu_v_pool != nullptr && total_gpu_slots > 0;
    }

    qwen4_kv::QuantTileD256* offset_k(size_t slot_offset) const noexcept {
        return gpu_k_pool + slot_offset * slot_tiles;
    }

    qwen4_kv::QuantTileD256* offset_v(size_t slot_offset) const noexcept {
        return gpu_v_pool + slot_offset * slot_tiles;
    }

    qwen4_kv::QuantTileD256* slice_k(int layer_idx) const noexcept {
        return offset_k(static_cast<size_t>(layer_idx) * static_cast<size_t>(single_layer_gpu_slots));
    }

    qwen4_kv::QuantTileD256* slice_v(int layer_idx) const noexcept {
        return offset_v(static_cast<size_t>(layer_idx) * static_cast<size_t>(single_layer_gpu_slots));
    }
};

// Launches Step A (sub-block promote plan + adaptive cache_bonus) + Step B (generic uint4 H2D copy).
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
    bool use_qsa_sparse,
    const uint32_t* score_scratch = nullptr,
    int max_pools = 0,
    int score_t_offset = 0
) {
    const int max_promotes = std::min(scratch.capacity, view.num_gpu_slots);
    if (use_qsa_sparse) {
        tiered_kv_promote_plan_kernel<true><<<1, PROMOTE_PLAN_THREADS, 0, stream>>>(
            view, query_starts, context_lens, block_tables, sel_blocks, sel_counts,
            scratch.d_list, scratch.d_count,
            T, num_seqs, max_blocks_per_seq, block_size, cr, block_topk, max_promotes,
            score_scratch, max_pools, score_t_offset);
    } else {
        tiered_kv_promote_plan_kernel<false><<<1, PROMOTE_PLAN_THREADS, 0, stream>>>(
            view, query_starts, context_lens, block_tables, nullptr, nullptr,
            scratch.d_list, scratch.d_count,
            T, num_seqs, max_blocks_per_seq, block_size, cr, block_topk, max_promotes);
    }
    check_tiered_cuda(cudaGetLastError(), "tiered_kv_promote_plan_kernel");

    const int eff_st = (view.slot_tokens > 0) ? view.slot_tokens : block_size;
    const uint32_t eff_slot_bytes = (view.slot_bytes > 0u)
        ? view.slot_bytes
        : static_cast<uint32_t>(static_cast<size_t>(num_kv_heads) * static_cast<size_t>(eff_st) *
                                sizeof(qwen4_kv::QuantTileD256));
    const int u4_per_plane_slot = static_cast<int>(eff_slot_bytes / sizeof(uint4));
    tiered_kv_promote_copy_kernel<<<PROMOTE_COPY_GRID, 256, 0, stream>>>(
        view.host_k, view.gpu_k, view.host_v, view.gpu_v,
        scratch.d_list, scratch.d_count, u4_per_plane_slot);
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
