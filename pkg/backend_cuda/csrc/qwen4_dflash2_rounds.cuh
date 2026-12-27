#pragma once

#include "qwen4_dflash2.cuh"
#include "speculative_proposer.cuh"

namespace qwen4_dflash2 {

inline uint64_t& dflash2_graph_captures_total() {
    static uint64_t counter = 0;
    return counter;
}

inline uint64_t& dflash2_graph_replays_total() {
    static uint64_t counter = 0;
    return counter;
}

// ============================================================================
// GPU-Resident DFlash2 Proposal Packing, One-Hot Fill & History Commit Kernels
// ============================================================================

// Packs one chunk [b0, b0 + gridDim.x) of DFlash2 selector outputs (or external
// block proposals) into dense seq-major verification buffers, cleanly slicing
// partial draft widths W_s <= S = block_size - 1.
// Grid: (cb), Block: (256).
__global__ void dflash2_pack_proposals_kernel(
    int b0,
    int S,
    int K,
    const uint8_t* __restrict__ proposer_kinds,
    const uint32_t* __restrict__ draft_offsets,
    const uint32_t* __restrict__ draft_widths,
    const uint32_t* __restrict__ ext_offsets,
    const uint32_t* __restrict__ ext_drafts,
    const uint32_t* __restrict__ raw_drafts,   // [cb, S]
    const uint32_t* __restrict__ raw_cand_ids, // [cb, S, K]
    const float* __restrict__ raw_q_rows,      // [cb, S, K]
    uint32_t* __restrict__ final_drafts,       // [total_drafts]
    uint32_t* __restrict__ final_cand_ids,     // [total_drafts, K]
    float* __restrict__ final_q_rows           // [total_drafts, K]
) {
    const int lb = blockIdx.x;
    const int s = b0 + lb;
    const uint32_t W = draft_widths[s];
    const uint32_t d_off = draft_offsets[s];
    const bool is_block = (proposer_kinds[s] == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK);

    if (is_block) {
        const uint32_t ext_base = ext_offsets[s];
        for (uint32_t e = threadIdx.x; e < W; e += blockDim.x) {
            final_drafts[d_off + e] = ext_drafts[ext_base + e];
        }
        const uint32_t total = W * static_cast<uint32_t>(K);
        for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const uint32_t e = idx / static_cast<uint32_t>(K);
            const uint32_t j = idx % static_cast<uint32_t>(K);
            const size_t dst = (static_cast<size_t>(d_off) + e) * static_cast<size_t>(K) + j;
            final_cand_ids[dst] = (j == 0u) ? ext_drafts[ext_base + e] : 0u;
            final_q_rows[dst] = (j == 0u) ? 1.0f : 0.0f;
        }
    } else {
        for (uint32_t e = threadIdx.x; e < W; e += blockDim.x) {
            final_drafts[d_off + e] = raw_drafts[static_cast<size_t>(lb) * S + e];
        }
        const uint32_t total = W * static_cast<uint32_t>(K);
        for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const uint32_t e = idx / static_cast<uint32_t>(K);
            const uint32_t j = idx % static_cast<uint32_t>(K);
            const size_t src = (static_cast<size_t>(lb) * S + e) * static_cast<size_t>(K) + j;
            const size_t dst = (static_cast<size_t>(d_off) + e) * static_cast<size_t>(K) + j;
            final_cand_ids[dst] = raw_cand_ids[src];
            final_q_rows[dst] = raw_q_rows[src];
        }
    }
}

// Copies pure external block proposals into dense seq-major final_drafts (K_eff == 1 path).
// Grid: (B), Block: (64).
__global__ void dflash2_copy_ext_drafts_kernel(
    const uint32_t* __restrict__ draft_offsets,
    const uint32_t* __restrict__ draft_widths,
    const uint32_t* __restrict__ ext_offsets,
    const uint32_t* __restrict__ ext_drafts,
    uint32_t* __restrict__ final_drafts
) {
    const int s = blockIdx.x;
    const uint32_t W = draft_widths[s];
    const uint32_t d_off = draft_offsets[s];
    const uint32_t ext_base = ext_offsets[s];
    for (uint32_t e = threadIdx.x; e < W; e += blockDim.x) {
        final_drafts[d_off + e] = ext_drafts[ext_base + e];
    }
}

__global__ void dflash2_fill_ones_kernel(float* __restrict__ dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = 1.0f;
}

#if CUDART_VERSION >= 12080
// Commits anchor (slot 0) and accepted drafts (slots 1..A-1) into paged n-gram history,
// then optionally searches for a wide-suffix match anchored at the final confirmed token.
// Grid: (B), Block: (256 if suffix_len > 0 else 64).
__global__ void dflash2_commit_history_kernel(
    uint32_t* __restrict__ history,
    const int32_t* __restrict__ verify_slots,
    const uint32_t* __restrict__ verify_tokens,
    const uint32_t* __restrict__ query_starts,
    const uint32_t* __restrict__ kv_positions,
    const uint32_t* __restrict__ result_tokens,
    const uint32_t* __restrict__ accept_counts,
    const int32_t* __restrict__ block_tables,
    const uint32_t* __restrict__ block_offsets,
    uint32_t* __restrict__ next_periods,
    int block_size,
    int suffix_len,
    int window,
    int wide_drafts
) {
    const int s = blockIdx.x;
    const uint32_t qs = query_starts[s];
    const uint32_t count = accept_counts[s];
    if (count == 0u) return;
    if (threadIdx.x == 0) {
        history[verify_slots[qs]] = verify_tokens[qs];
    }
    for (uint32_t i = threadIdx.x + 1u; i < count; i += blockDim.x) {
        history[verify_slots[qs + i]] = result_tokens[qs + i - 1u];
    }
    if (!suffix_len || !next_periods) return;
    __syncthreads();
    const qwen4_ngram::History h{history, block_tables + block_offsets[s], block_size};
    const uint32_t next_anchor = result_tokens[qs + count - 1u];
    const uint32_t period = h.match(
        static_cast<int64_t>(kv_positions[s]) + static_cast<int64_t>(count),
        next_anchor, suffix_len, window, wide_drafts);
    if (threadIdx.x == 0) next_periods[s] = period;
}
#endif

// ============================================================================
// Contiguous 16-Byte-Aligned Upload Slab for DFlash2 Speculative Rounds
// ============================================================================

struct DFlash2UploadLayout {
    size_t off_verify_meta = 0;
    size_t off_seq_slots = 0;
    size_t off_seq_resets = 0;
    size_t off_anchor_tokens = 0;
    size_t off_anchor_kv_positions = 0;
    size_t off_kv_positions_u32 = 0;
    size_t off_block_offsets = 0;
    size_t off_draft_offsets = 0;
    size_t off_draft_widths = 0;
    size_t off_proposer_kinds = 0;
    size_t off_ext_offsets = 0;
    size_t off_verify_seq_params = 0;
    size_t off_draft_temps = 0;
    size_t off_draft_greedy = 0;
    size_t off_draft_seeds = 0;
    size_t off_draft_steps = 0;
    size_t off_known_period = 0;
    size_t off_ext_drafts = 0;
    size_t total_bytes = 0;

    static size_t align16(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }

    static DFlash2UploadLayout compute(size_t B, size_t total_rows, size_t bt_stride, size_t ext_len) {
        DFlash2UploadLayout l{};
        size_t cur = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t off = cur;
            cur += align16(bytes);
            return off;
        };
        l.off_verify_meta = alloc(StepMetadata::bytes(total_rows, total_rows, B, B * bt_stride));
        l.off_seq_slots = alloc(B * sizeof(int32_t));
        l.off_seq_resets = alloc(B * sizeof(uint8_t));
        l.off_anchor_tokens = alloc(B * sizeof(uint32_t));
        l.off_anchor_kv_positions = alloc(B * sizeof(int32_t));
        l.off_kv_positions_u32 = alloc(B * sizeof(uint32_t));
        l.off_block_offsets = alloc(B * sizeof(uint32_t));
        l.off_draft_offsets = alloc(B * sizeof(uint32_t));
        l.off_draft_widths = alloc(B * sizeof(uint32_t));
        l.off_proposer_kinds = alloc(B * sizeof(uint8_t));
        l.off_ext_offsets = alloc(B * sizeof(uint32_t));
        l.off_verify_seq_params = alloc(B * sizeof(GpuSamplingParams));
        l.off_draft_temps = alloc(B * sizeof(float));
        l.off_draft_greedy = alloc(B * sizeof(uint8_t));
        l.off_draft_seeds = alloc(B * sizeof(uint64_t));
        l.off_draft_steps = alloc(B * sizeof(uint64_t));
        l.off_known_period = alloc(sizeof(uint32_t));
        if (ext_len > 0) {
            l.off_ext_drafts = alloc(ext_len * sizeof(uint32_t));
        }
        l.total_bytes = cur;
        return l;
    }
};

struct DFlash2UploadView {
    void* verify_meta = nullptr;
    int32_t* seq_slots = nullptr;
    uint8_t* seq_resets = nullptr;
    uint32_t* anchor_tokens = nullptr;
    int32_t* anchor_kv_positions = nullptr;
    uint32_t* kv_positions_u32 = nullptr;
    uint32_t* block_offsets = nullptr;
    uint32_t* draft_offsets = nullptr;
    uint32_t* draft_widths = nullptr;
    uint8_t* proposer_kinds = nullptr;
    uint32_t* ext_offsets = nullptr;
    GpuSamplingParams* verify_seq_params = nullptr;
    float* draft_temps = nullptr;
    uint8_t* draft_greedy = nullptr;
    uint64_t* draft_seeds = nullptr;
    uint64_t* draft_steps = nullptr;
    uint32_t* known_period = nullptr;
    uint32_t* ext_drafts = nullptr;

    static DFlash2UploadView bind(void* base, const DFlash2UploadLayout& l, bool has_ext) {
        auto* p = static_cast<uint8_t*>(base);
        DFlash2UploadView v{};
        v.verify_meta = p + l.off_verify_meta;
        v.seq_slots = reinterpret_cast<int32_t*>(p + l.off_seq_slots);
        v.seq_resets = p + l.off_seq_resets;
        v.anchor_tokens = reinterpret_cast<uint32_t*>(p + l.off_anchor_tokens);
        v.anchor_kv_positions = reinterpret_cast<int32_t*>(p + l.off_anchor_kv_positions);
        v.kv_positions_u32 = reinterpret_cast<uint32_t*>(p + l.off_kv_positions_u32);
        v.block_offsets = reinterpret_cast<uint32_t*>(p + l.off_block_offsets);
        v.draft_offsets = reinterpret_cast<uint32_t*>(p + l.off_draft_offsets);
        v.draft_widths = reinterpret_cast<uint32_t*>(p + l.off_draft_widths);
        v.proposer_kinds = p + l.off_proposer_kinds;
        v.ext_offsets = reinterpret_cast<uint32_t*>(p + l.off_ext_offsets);
        v.verify_seq_params = reinterpret_cast<GpuSamplingParams*>(p + l.off_verify_seq_params);
        v.draft_temps = reinterpret_cast<float*>(p + l.off_draft_temps);
        v.draft_greedy = p + l.off_draft_greedy;
        v.draft_seeds = reinterpret_cast<uint64_t*>(p + l.off_draft_seeds);
        v.draft_steps = reinterpret_cast<uint64_t*>(p + l.off_draft_steps);
        v.known_period = reinterpret_cast<uint32_t*>(p + l.off_known_period);
        if (has_ext) {
            v.ext_drafts = reinterpret_cast<uint32_t*>(p + l.off_ext_drafts);
        }
        return v;
    }
};

// ============================================================================
// Full GPU-Resident DFlash2 Speculative Rounds Engine
// ============================================================================

struct RoundsEngine {
    static constexpr uint32_t WIDE_VERIFY_ROWS = qwen4::Engine::SUFFIX_ROWS; // 32
    static constexpr uint32_t WIDE_DRAFTS = WIDE_VERIFY_ROWS - 1u;           // 31
    // Orthogonal Philox key salt for DFlash2 selector_walk_kernel so u_draft is
    // 100% statistically independent from launch_sparse_draft_verify's u_accept/u_final.
    static constexpr uint64_t DRAFT_SEED_SALT = 0x44464C3253454C31ULL;
    static constexpr size_t GRAPH_MAX_B = 8;
    static constexpr size_t GRAPH_MAX_ENTRIES = 64;

    bool use_block_verification = true;
    bool wide_suffix = false;
    bool initialized = false;
    bool poisoned = false;
    bool pending = false;
    bool disable_graph = false;

#if CUDART_VERSION >= 12080
    int ngram_size = 24;
    int ngram_window = 32768;
    DeviceBuf d_history; // [total_kv_slots] uint32
#endif

    // Per-sequence committed KV length & wide-suffix hint (indexed by qwen4 seq_slot).
    struct Progress {
        uint32_t length = 0;
        uint32_t anchor = 0;
        uint32_t period = 0;
    };
    std::vector<Progress> progress;
    // Keyed by seq_id so preemption preserves seeded draft RNG stream continuity.
    std::unordered_map<uint64_t, uint64_t> draft_rng_steps;
    uint64_t unseeded_draft_step = 0;

    // Double-buffered vision skip mask for overlapped submit_step history recording.
    PinnedBuf h_step_skip_mask[2];
    DeviceBuf d_step_skip_mask[2];

    // Contiguous pinned + device upload slab (ONE cudaMemcpyAsync per round).
    PinnedBuf h_upload_slab;
    DeviceBuf d_upload_slab;

    // Bounded chunk scratch for DFlash2 forward + selector (sized for max_batch).
    DeviceBuf d_block_embeds; // [max_b * block_size, H] BF16
    DeviceBuf d_pred_bf16;    // [max_b * S, H] BF16
    DeviceBuf d_pred_fp16;    // [max_b * S, H] FP16
    DeviceBuf d_raw_cand_ids; // [max_b * S, K] uint32
    DeviceBuf d_raw_unary;    // [max_b * S, K] float
    DeviceBuf d_raw_drafts;   // [max_b * S] uint32
    DeviceBuf d_raw_q_rows;   // [max_b * S, K] float

    // Final dense seq-major proposals for arbitrary B & W_s.
    DeviceBuf d_final_drafts;   // [total_drafts] uint32
    DeviceBuf d_final_cand_ids; // [total_drafts * K] uint32
    DeviceBuf d_final_q_rows;   // [total_drafts * K] float
    DeviceBuf d_onehot_q_ones;  // [onehot_cap] float (all 1.0f)
    int onehot_q_ones_cap = 0;

    // Sparse verifier row-state workspace.
    DeviceBuf d_sv_row_states; // [sv_row_states_cap] SparseVerifyRowState
    int sv_row_states_cap = 0;

    // Output buffers.
    DeviceBuf d_out_tokens;
    DeviceBuf d_out_counts;
    DeviceBuf d_next_periods;
    PinnedBuf h_out_tokens;
    PinnedBuf h_out_counts;
    PinnedBuf h_next_periods;

    // GDN device pointer tables for batched commit replay.
    PinnedBuf h_gdn_rec_ptrs;
    PinnedBuf h_gdn_conv_ptrs;
    DeviceBuf d_gdn_rec_ptrs;
    DeviceBuf d_gdn_conv_ptrs;

    // Dedicated PLE staging (reuses qwen4_spec::ple_batch_gather_cb).
    PinnedBuf h_drafts_ple;
    PinnedBuf h_ple_packed;
    DeviceBuf d_ple_packed;
    qwen4_spec::BatchPleWorkItem ple_work;

    cudaEvent_t ev_draft_done = nullptr;
    cudaEvent_t ev_ple_ready = nullptr;
    cudaEvent_t ev_computed = nullptr;
    cudaEvent_t ev_copied = nullptr;

    // Two-stage CUDA Graph cache (Draft Graph + Verify/Commit Graph) for B = 1..8 uniform rounds.
    struct GraphKey {
        uint16_t batch_size = 0;
        uint8_t drafts = 0;
        uint8_t sparse = 0;
        uint8_t wide = 0;
        bool operator==(const GraphKey& o) const {
            return batch_size == o.batch_size && drafts == o.drafts &&
                   sparse == o.sparse && wide == o.wide;
        }
    };
    struct GraphKeyHash {
        size_t operator()(const GraphKey& k) const noexcept {
            uint64_t v = static_cast<uint64_t>(k.batch_size) |
                         (static_cast<uint64_t>(k.drafts) << 16) |
                         (static_cast<uint64_t>(k.sparse) << 24) |
                         (static_cast<uint64_t>(k.wide) << 25);
            return std::hash<uint64_t>{}(v);
        }
    };
    struct RoundGraphEntry {
        GraphEntry draft;
        GraphEntry verify;
        const __half* saved_gdn_qkv_raw = nullptr;
        const __half* saved_gdn_qkv_conv = nullptr;
        const float* saved_gdn_beta = nullptr;
        const float* saved_gdn_g = nullptr;
        const void* slab_ptr = nullptr;
        const void* sv_ws_ptr = nullptr;
        const void* p_ws_hdr = nullptr;
        const void* p_ws_cands = nullptr;
        int p_ws_max_rows = 0;
        int p_ws_max_groups = 0;
        void destroy() {
            draft.destroy();
            verify.destroy();
            saved_gdn_qkv_raw = nullptr;
            saved_gdn_qkv_conv = nullptr;
            saved_gdn_beta = nullptr;
            saved_gdn_g = nullptr;
            slab_ptr = nullptr;
            sv_ws_ptr = nullptr;
            p_ws_hdr = nullptr;
            p_ws_cands = nullptr;
            p_ws_max_rows = 0;
            p_ws_max_groups = 0;
        }
    };
    std::unordered_map<GraphKey, RoundGraphEntry, GraphKeyHash> round_graphs;
    uint64_t ws_buf_gen = 0;
    uint64_t captured_q4_gen = UINT64_MAX;
    uint64_t captured_dflash2_gen = UINT64_MAX;
    uint64_t captured_penalty_gen = UINT64_MAX;
    uint64_t captured_sample_ws_gen = UINT64_MAX;
    uint64_t captured_ws_gen = UINT64_MAX;
    const void* captured_logits_ptr = nullptr;
    const void* captured_embed_ptr = nullptr;
    const void* captured_aux_ptr = nullptr;
    const void* captured_ple_conv_ptr = nullptr;
    const void* captured_history_ptr = nullptr;

    struct SeqInfo {
        uint64_t seq_id = 0;
        int seq_slot = -1;
        uint32_t anchor = 0;
        uint32_t kv_position = 0;
        uint32_t rope_position = 0;
        uint32_t drafts = 0;
        uint32_t proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
        uint32_t block_offset = 0;
        uint32_t block_count = 0;
        uint32_t proposal_offset = 0;
        uint32_t query_start = 0;
        uint32_t draft_offset = 0;
        PerfuseCudaSamplingParams raw_sampling{};
        uint64_t rng_seed = 0;
        uint64_t rng_step_base = 0;
        uint64_t draft_rng_step = 0;
        bool stochastic = false;
    };
    std::vector<SeqInfo> scratch_infos;

    // Pending round metadata.
    uint32_t next_slot_id = 0;
    uint32_t active_slot_id = 0;
    uint32_t pending_total_rows = 0;
    struct PendingSeqMeta {
        uint64_t seq_id = 0;
        int seq_slot = -1;
        uint32_t anchor = 0;
        uint32_t kv_position = 0;
        uint32_t drafts = 0;
        uint32_t query_start = 0;
        bool seeded_stochastic = false;
        uint64_t rng_step_base = 0;
    };
    std::vector<PendingSeqMeta> pending_batch;

    ~RoundsEngine() {
        invalidate_graphs();
        if (ev_draft_done) { cudaEventDestroy(ev_draft_done); ev_draft_done = nullptr; }
        if (ev_ple_ready) { cudaEventDestroy(ev_ple_ready); ev_ple_ready = nullptr; }
        if (ev_computed) { cudaEventDestroy(ev_computed); ev_computed = nullptr; }
        if (ev_copied) { cudaEventDestroy(ev_copied); ev_copied = nullptr; }
    }

    void invalidate_graphs() {
        round_graphs.clear();
    }

    void invalidate_seq(int slot) {
        if (slot >= 0 && static_cast<size_t>(slot) < progress.size()) {
            progress[slot] = {};
        }
    }

    void erase_seq_rng(uint64_t seq_id) {
        draft_rng_steps.erase(seq_id);
    }

    void refresh_gdn_ptrs(const qwen4::Engine& q4, cudaStream_t stream) {
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);
        if (ngdn == 0) return;
        auto** rec_ptrs = h_gdn_rec_ptrs.as<float*>();
        auto** conv_ptrs = h_gdn_conv_ptrs.as<__half*>();
        for (size_t g = 0; g < ngdn; ++g) {
            rec_ptrs[g] = q4.gdn_rec_states[g].as<float>();
            conv_ptrs[g] = q4.gdn_conv_states[g].as<__half>();
        }
        check_cuda(cudaMemcpyAsync(d_gdn_rec_ptrs.ptr, h_gdn_rec_ptrs.ptr, ngdn * sizeof(float*),
                                   cudaMemcpyHostToDevice, stream), "upload dflash2 gdn rec ptrs");
        check_cuda(cudaMemcpyAsync(d_gdn_conv_ptrs.ptr, h_gdn_conv_ptrs.ptr, ngdn * sizeof(__half*),
                                   cudaMemcpyHostToDevice, stream), "upload dflash2 gdn conv ptrs");
    }

    void ensure_onehot_ones(int count, cudaStream_t stream) {
        if (count <= 0) return;
        if (d_onehot_q_ones.ptr && count <= onehot_q_ones_cap) return;
        const int prev_cap = d_onehot_q_ones.ptr ? onehot_q_ones_cap : 0;
        const int cap = std::max(count, std::max(static_cast<int>(WIDE_VERIFY_ROWS), prev_cap * 2));
        onehot_q_ones_cap = 0;
        if (d_onehot_q_ones.ensure(static_cast<size_t>(cap) * sizeof(float))) {
            ++ws_buf_gen;
        }
        dflash2_fill_ones_kernel<<<(cap + 255) / 256, 256, 0, stream>>>(d_onehot_q_ones.as<float>(), cap);
        check_cuda(cudaGetLastError(), "dflash2_fill_ones_kernel");
        onehot_q_ones_cap = cap;
    }

    template <typename State>
    void finalize(State& st, qwen4::Engine& q4, DFlash2Engine& dflash2) {
        const size_t H = static_cast<size_t>(dflash2.cfg.hidden_size);
        const size_t max_b = static_cast<size_t>(dflash2.cfg.max_batch);
        const size_t bs = static_cast<size_t>(dflash2.cfg.block_size);
        const size_t S = static_cast<size_t>(dflash2.cfg.pred_slots());
        const size_t K = static_cast<size_t>(dflash2.cfg.selector_top_k);
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);

#if CUDART_VERSION >= 12080
        wide_suffix = wide_suffix && ngram_size > 0 &&
            dflash2.cfg.sliding_window >= static_cast<int>(WIDE_VERIFY_ROWS) &&
            q4.model_cfg.max_seq_len >= WIDE_VERIFY_ROWS &&
            st.total_kv_slots >= static_cast<int64_t>(WIDE_VERIFY_ROWS);
#else
        wide_suffix = false;
#endif
        const uint32_t init_rows = std::max<uint32_t>(
            static_cast<uint32_t>(bs), wide_suffix ? WIDE_VERIFY_ROWS : 0u);

        // Pre-allocate bounded DFlash2 chunk buffers once so pointers stay fixed.
        d_block_embeds.ensure(max_b * bs * H * sizeof(__nv_bfloat16));
        d_pred_bf16.ensure(max_b * S * H * sizeof(__nv_bfloat16));
        d_pred_fp16.ensure(max_b * S * H * sizeof(__half));
        d_raw_cand_ids.ensure(max_b * S * K * sizeof(uint32_t));
        d_raw_unary.ensure(max_b * S * K * sizeof(float));
        d_raw_drafts.ensure(max_b * S * sizeof(uint32_t));
        d_raw_q_rows.ensure(max_b * S * K * sizeof(float));

        ensure_onehot_ones(static_cast<int>(WIDE_VERIFY_ROWS), st.stream);

        if (ngdn > 0) {
            h_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            h_gdn_conv_ptrs.ensure(ngdn * sizeof(__half*));
            d_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            d_gdn_conv_ptrs.ensure(ngdn * sizeof(__half*));
        }

        // Pre-allocate Qwen4 target verify scratchpads for initial single-sequence stability.
        qwen4::VerifyCapture reserve;
        reserve.max_k = static_cast<int>(init_rows);
        q4.ensure_scratchpads(st, init_rows, init_rows, 1, static_cast<size_t>(st.graph_max_blocks), &reserve);

        check_cuda(cudaEventCreateWithFlags(&ev_draft_done, cudaEventDisableTiming), "create dflash2 draft event");
        check_cuda(cudaEventCreateWithFlags(&ev_ple_ready, cudaEventDisableTiming), "create dflash2 ple event");
        check_cuda(cudaEventCreateWithFlags(&ev_computed, cudaEventDisableTiming), "create dflash2 computed event");
        check_cuda(cudaEventCreateWithFlags(&ev_copied, cudaEventDisableTiming), "create dflash2 copied event");

        refresh_gdn_ptrs(q4, st.stream);
        progress.resize(static_cast<size_t>(std::max(1, q4.pool_capacity)));

#if CUDART_VERSION >= 12080
        if (ngram_size > 0) {
            const size_t hist_bytes = static_cast<size_t>(st.total_kv_slots) * sizeof(uint32_t);
            d_history.ensure(hist_bytes);
            check_cuda(cudaMemsetAsync(d_history.ptr, 0, hist_bytes, st.stream), "zero dflash2 ngram history");
        }
#endif

        const char* disable_env = std::getenv("PERFUSE_DISABLE_DFLASH2_GRAPH");
        disable_graph = (disable_env && disable_env[0] != '\0' && disable_env[0] != '0');

        captured_q4_gen = q4.graph_gen;
        captured_dflash2_gen = dflash2.buf_gen;
        captured_penalty_gen = st.penalty_state.buf_gen;
        captured_sample_ws_gen = st.sample_ws_gen;
        captured_ws_gen = ws_buf_gen;
        captured_logits_ptr = st.logits_buf.ptr;
        captured_embed_ptr = st.embed_tokens.ptr;
        captured_aux_ptr = q4.dflash_aux_hidden.ptr;
        captured_ple_conv_ptr = q4.ple_normed_conv.ptr;
#if CUDART_VERSION >= 12080
        captured_history_ptr = d_history.ptr;
#else
        captured_history_ptr = nullptr;
#endif
        check_cuda(cudaStreamSynchronize(st.stream), "finalize qwen4 dflash2 rounds");
        initialized = true;
    }

    template <typename State>
    void warm_cublas_plans(State& st, const qwen4::Engine& q4, DFlash2Engine& dflash2,
                           int B, int W, bool wide) {
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count) * H;
        const int RANK = static_cast<int>(q4.cfg.hc_lowrank);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const int T = B * (W + 1);
        const int S = dflash2.cfg.pred_slots();

        (void)st.get_or_create_plan(T, RANK, HC_H, false);
        (void)st.get_or_create_plan(T, HC_H, RANK, false);
        if (q4.has_ple) {
            const int ple_dim = static_cast<int>(q4.cfg.ple_embed_dim);
            (void)st.get_or_create_plan(1, HC_H, ple_dim, false);
            (void)st.get_or_create_plan(1, H, ple_dim, false);
        }
        if (st.lm_head.dense) {
            if (!wide) (void)st.get_or_create_plan(B * S, V, H, false);
            (void)st.get_or_create_plan(T, V, H, false);
        }
        if (!wide) {
            dflash2.prewarm_gemm_plans_for_batch(st.lt_handle, B);
        }
        dflash2.prewarm_ctx_gemm_plan(st.lt_handle, T);
    }

    void validate_submit_step(
        const qwen4::Engine& q4,
        const uint32_t* positions_ptr,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr,
        size_t num_seqs,
        const std::vector<uint8_t>& vision_seqs
    ) const {
        if (!initialized) throw std::runtime_error("Qwen4 DFlash2 rounds engine is not finalized");
        if (poisoned) throw std::runtime_error("Qwen4 DFlash2 rounds engine is poisoned after a CUDA stream failure");
        if (pending) {
            throw std::runtime_error("cannot call submit_step while a speculative round is pending");
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            const uint32_t qs = query_starts_ptr[s];
            const uint32_t qe = query_starts_ptr[s + 1];
            const uint32_t q_len = qe - qs;
            const uint32_t start_kv_pos = context_lens_ptr[s] - q_len;
            const bool is_vis = (!vision_seqs.empty() && vision_seqs[s]) || q4.seq_has_vision(seq_ids_ptr[s]);
            if (!is_vis) {
                const uint32_t start_pos = positions_ptr[qs];
                for (uint32_t i = qs; i < qe; ++i) {
                    if (positions_ptr[i] != start_pos + (i - qs)) {
                        throw std::runtime_error("submit_step in DFlash2 rounds mode requires contiguous token positions");
                    }
                }
                if (context_lens_ptr[s] != start_pos + q_len) {
                    throw std::runtime_error("submit_step in DFlash2 rounds mode requires context_len == start_pos + q_len");
                }
            }
            if (start_kv_pos > 0) {
                const int slot = q4.find_seq_slot(seq_ids_ptr[s]);
                if (slot < 0 || static_cast<size_t>(slot) >= progress.size() || progress[slot].length != start_kv_pos) {
                    throw std::runtime_error("submit_step in DFlash2 rounds mode position does not match committed length");
                }
            }
        }
    }

    // Materializes DFlash2 Ring KV from q4.dflash_aux_hidden using contiguous logical KV positions
    // (NOT MRoPE positions, preserving Vision correctness), updates paged d_history, and advances progress.
    template <typename State>
    void auto_prime_after_step(
        State& st,
        qwen4::Engine& q4,
        DFlash2Engine& dflash2,
        uint32_t slot_idx,
        size_t T,
        const uint32_t* prev_tokens_dev,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr,
        size_t num_seqs,
        const StepMetadata& target,
        const PerfuseCudaVisionSlice* vision_ptr,
        size_t vision_len
    ) {
        dflash2.ensure_pool_capacity(q4.pool_capacity, st.stream);

        const uint8_t* skip_mask_dev = nullptr;
        if (vision_len > 0 && vision_ptr) {
            const uint32_t bslot = slot_idx & 1u;
            h_step_skip_mask[bslot].ensure(T);
            d_step_skip_mask[bslot].ensure(T);
            uint8_t* hmask = h_step_skip_mask[bslot].as<uint8_t>();
            std::memset(hmask, 0, T);
            for (size_t i = 0; i < vision_len; ++i) {
                const auto& v = vision_ptr[i];
                std::memset(hmask + v.batch_offset, 1, v.count);
            }
            check_cuda(cudaMemcpyAsync(d_step_skip_mask[bslot].ptr, hmask, T,
                                       cudaMemcpyHostToDevice, st.stream), "upload dflash2 vision skip mask");
            skip_mask_dev = d_step_skip_mask[bslot].as<uint8_t>();
        }

        if (progress.size() < static_cast<size_t>(q4.pool_capacity)) {
            progress.resize(static_cast<size_t>(q4.pool_capacity));
        }
        const size_t aux_row_elems = static_cast<size_t>(dflash2.cfg.num_context_features) *
                                     static_cast<size_t>(dflash2.cfg.hidden_size);
        const __nv_bfloat16* aux_base = q4.dflash_aux_hidden.as<__nv_bfloat16>();
        for (size_t s = 0; s < num_seqs; ++s) {
            const uint32_t qs = query_starts_ptr[s];
            const uint32_t qe = query_starts_ptr[s + 1];
            const uint32_t q_len = qe - qs;
            const uint32_t start_kv_pos = context_lens_ptr[s] - q_len;
            const int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (slot < 0) throw std::runtime_error("missing Qwen4 sequence for DFlash2 priming");

#if CUDART_VERSION >= 12080
            if (ngram_size > 0 && d_history.ptr) {
                qwen4_ngram::record_step_history_kernel<<<(q_len + 255) / 256, 256, 0, st.stream>>>(
                    target.tokens + qs, target.slots + qs, static_cast<int>(q_len),
                    d_history.as<uint32_t>(), prev_tokens_dev,
                    skip_mask_dev ? (skip_mask_dev + qs) : nullptr);
                check_cuda(cudaGetLastError(), "qwen4_ngram::record_step_history_kernel(dflash2)");
            }
#endif
            dflash2.materialize_ctx_kv_run(
                st.lt_handle, st.stream,
                aux_base + static_cast<size_t>(qs) * aux_row_elems,
                slot, static_cast<int>(start_kv_pos), static_cast<int>(q_len));
            progress[slot] = {context_lens_ptr[s], 0, 0};
        }
    }

    template <typename State>
    uint32_t submit_speculative_round(
        State& st,
        qwen4::Engine& q4,
        DFlash2Engine& dflash2,
        bool any_step_pending,
        const PerfuseCudaSpecSeq* seqs_ptr,
        size_t num_seqs,
        const int32_t* block_tables_ptr,
        size_t block_tables_len,
        const uint32_t* ext_drafts_ptr,
        size_t ext_drafts_len,
        bool& mutated_gpu,
        std::vector<int>& mutated_seq_slots
    ) {
        if (!initialized || !dflash2.finalized) {
            throw std::runtime_error("Qwen4 DFlash2 rounds engine is not finalized");
        }
        if (poisoned) {
            throw std::runtime_error("Qwen4 DFlash2 rounds engine is poisoned after a CUDA stream failure");
        }
        if (pending || any_step_pending) {
            throw std::runtime_error("cannot start speculative round while another step or round is pending");
        }
        if (!seqs_ptr || num_seqs == 0 || num_seqs > INT_MAX) {
            throw std::runtime_error("submit_speculative_round requires non-empty seqs");
        }

        const size_t B = num_seqs;
        const uint32_t S = static_cast<uint32_t>(dflash2.cfg.pred_slots());
        const bool wide = (B == 1 && wide_suffix &&
                           seqs_ptr[0].proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO &&
                           seqs_ptr[0].drafts == WIDE_DRAFTS);

        scratch_infos.assign(B, SeqInfo{});
        auto& infos = scratch_infos;
        uint32_t total_rows = 0;
        uint32_t total_drafts = 0;
        uint32_t max_blocks_per_seq = 0;
        uint32_t max_ctx_len = 0;
        uint32_t max_q_len = 0;
        bool any_block = false;
        bool all_block = true;
        bool uniform_widths = true;
        uint32_t wide_known_period = 0;

        for (size_t s = 0; s < B; ++s) {
            const auto& in = seqs_ptr[s];
            st.validate_sampling_params(in.sampling);
            for (size_t j = 0; j < s; ++j) {
                if (seqs_ptr[j].seq_id == in.seq_id) {
                    throw std::runtime_error("submit_speculative_round duplicate seq_id");
                }
            }
            if (in.proposer_kind > PERFUSE_CUDA_SPEC_PROPOSER_BLOCK) {
                throw std::runtime_error("submit_speculative_round invalid proposer_kind");
            }
            if (in.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_MTP) {
                throw std::runtime_error("submit_speculative_round MTP proposer is not available when DFlash2 is enabled");
            }
            if (in.drafts == 0 || in.drafts > qwen4_spec::MAX_SPEC_DRAFTS) {
                throw std::runtime_error("submit_speculative_round draft width must be in 1..32");
            }
            if (in.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO && !wide && in.drafts > S) {
                throw std::runtime_error("submit_speculative_round DFlash2 draft width exceeds block_size - 1");
            }
            if (in.anchor >= q4.model_cfg.vocab_size) {
                throw std::runtime_error("submit_speculative_round anchor token id out of range");
            }
            if (in.kv_position == 0) {
                throw std::runtime_error("submit_speculative_round requires kv_position >= 1");
            }
            if (static_cast<uint64_t>(in.rope_position) + in.drafts >= q4.model_cfg.max_seq_len) {
                throw std::runtime_error("submit_speculative_round rope_position + drafts exceeds max_seq_len");
            }
            const int seq_slot = q4.find_seq_slot(in.seq_id);
            if (seq_slot < 0) {
                throw std::runtime_error("submit_speculative_round unknown sequence id");
            }
            if (static_cast<size_t>(seq_slot) >= progress.size() || progress[seq_slot].length != in.kv_position) {
                throw std::runtime_error("submit_speculative_round kv_position does not match committed length");
            }
            if (wide) {
                if (!progress[seq_slot].period || progress[seq_slot].anchor != in.anchor) {
                    throw std::runtime_error("wide suffix requires a matching anchor and history");
                }
                wide_known_period = progress[seq_slot].period;
            }
            const uint32_t K_rows = in.drafts + 1u;
            const uint64_t end_ctx = static_cast<uint64_t>(in.kv_position) + K_rows;
            if (end_ctx > q4.model_cfg.max_seq_len || end_ctx > static_cast<uint64_t>(st.total_kv_slots)) {
                throw std::runtime_error("submit_speculative_round exceeds max_seq_len or KV pool");
            }
            const uint32_t needed_blocks = static_cast<uint32_t>((end_ctx + st.block_size - 1u) / st.block_size);
            if (!block_tables_ptr || in.block_count < needed_blocks ||
                static_cast<size_t>(in.block_offset) + in.block_count > block_tables_len) {
                throw std::runtime_error("submit_speculative_round block_tables out of bounds");
            }
            const int32_t* bt = block_tables_ptr + in.block_offset;
            for (uint32_t b = 0; b < needed_blocks; ++b) {
                if (bt[b] < 0 || static_cast<uint32_t>(bt[b]) >= st.num_kv_blocks) {
                    throw std::runtime_error("submit_speculative_round invalid physical block id");
                }
            }
            if (in.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK) {
                if (!ext_drafts_ptr || static_cast<size_t>(in.proposal_offset) + in.drafts > ext_drafts_len) {
                    throw std::runtime_error("submit_speculative_round external_draft_tokens out of bounds");
                }
                for (uint32_t k = 0; k < in.drafts; ++k) {
                    if (ext_drafts_ptr[in.proposal_offset + k] >= q4.model_cfg.vocab_size) {
                        throw std::runtime_error("submit_speculative_round external draft token out of range");
                    }
                }
                any_block = true;
            } else {
                all_block = false;
            }
            if (s > 0 && in.drafts != infos[0].drafts) uniform_widths = false;

            auto& info = infos[s];
            info.seq_id = in.seq_id;
            info.seq_slot = seq_slot;
            info.anchor = in.anchor;
            info.kv_position = in.kv_position;
            info.rope_position = in.rope_position;
            info.drafts = in.drafts;
            info.proposer_kind = in.proposer_kind;
            info.block_offset = in.block_offset;
            info.block_count = in.block_count;
            info.proposal_offset = in.proposal_offset;
            info.query_start = total_rows;
            info.draft_offset = total_drafts;
            info.raw_sampling = in.sampling;
            info.stochastic = (in.sampling.temperature > 0.0f);

            total_rows += K_rows;
            total_drafts += in.drafts;
            if (in.block_count > max_blocks_per_seq) max_blocks_per_seq = in.block_count;
            if (static_cast<uint32_t>(end_ctx) > max_ctx_len) max_ctx_len = static_cast<uint32_t>(end_ctx);
            if (K_rows > max_q_len) max_q_len = K_rows;
        }

        // Reuse pending_batch and rollback slot capacities before mutating GPU state.
        pending_batch.clear();
        pending_batch.reserve(B);
        mutated_seq_slots.clear();
        mutated_seq_slots.reserve(B);

        // Validation complete; GPU mutation begins.
        mutated_gpu = true;
        for (const auto& info : infos) mutated_seq_slots.push_back(info.seq_slot);

        const uint32_t W_uniform = uniform_widths ? infos[0].drafts : 0u;
        const bool can_use_graph = !disable_graph &&
            B >= 1 && B <= GRAPH_MAX_B &&
            uniform_widths && !any_block &&
            ((!wide && W_uniform >= 1u && W_uniform <= S) ||
             (wide && B == 1 && W_uniform == WIDE_DRAFTS)) &&
            max_blocks_per_seq <= static_cast<uint32_t>(st.graph_max_blocks);
        const uint32_t bt_stride = can_use_graph
            ? static_cast<uint32_t>(st.graph_max_blocks)
            : max_blocks_per_seq;

        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const int NV = static_cast<int>(q4.cfg.linear_num_value_heads);
        const int NK = static_cast<int>(q4.cfg.linear_num_key_heads);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const int K_top = dflash2.cfg.selector_top_k;
        const int K_eff = (wide || all_block) ? 1 : K_top;
        const int max_b = dflash2.cfg.max_batch;
        const bool sparse = q4.qsa_active && max_ctx_len > static_cast<uint32_t>(q4.qsa_sparse_threshold);

        // Ensure all pool and scratch capacities BEFORE checking graph generations.
        dflash2.ensure_pool_capacity(q4.pool_capacity, st.stream);
        st.penalty_state.ensure_capacity(q4.pool_capacity, st.stream);
        const SamplingWorkspaceView p_ws = st.ensure_sampling_workspace(static_cast<int>(total_rows));

        const size_t draft_proj_rows = (!wide && !all_block)
            ? (std::min<size_t>(B, static_cast<size_t>(max_b)) * static_cast<size_t>(S))
            : 0;
        const size_t ns_ensure = std::max<size_t>(total_rows, draft_proj_rows);

        qwen4::VerifyCapture vc;
        vc.max_k = static_cast<int>(total_rows);
        const size_t padded_bt_elems = B * static_cast<size_t>(bt_stride);
        q4.ensure_scratchpads(st, total_rows, ns_ensure, B, padded_bt_elems, &vc);

        const size_t ext_len = (any_block && ext_drafts_len > 0 && ext_drafts_ptr) ? ext_drafts_len : 0;
        const auto layout = DFlash2UploadLayout::compute(B, total_rows, bt_stride, ext_len);

        bool ws_moved = false;
        h_upload_slab.ensure(layout.total_bytes);
        ws_moved |= d_upload_slab.ensure(layout.total_bytes);
        ws_moved |= d_final_drafts.ensure(static_cast<size_t>(total_drafts) * sizeof(uint32_t));
        if (!wide && !all_block) {
            ws_moved |= d_final_cand_ids.ensure(static_cast<size_t>(total_drafts) * static_cast<size_t>(K_top) * sizeof(uint32_t));
            ws_moved |= d_final_q_rows.ensure(static_cast<size_t>(total_drafts) * static_cast<size_t>(K_top) * sizeof(float));
        } else {
            ensure_onehot_ones(static_cast<int>(total_drafts), st.stream);
        }
        if (!d_sv_row_states.ptr || static_cast<int>(total_rows) > sv_row_states_cap) {
            const int prev_cap = d_sv_row_states.ptr ? sv_row_states_cap : 0;
            const int new_cap = std::max<int>(static_cast<int>(total_rows), std::max(32, prev_cap * 2));
            sv_row_states_cap = 0;
            ws_moved |= d_sv_row_states.ensure(static_cast<size_t>(new_cap) * sizeof(SparseVerifyRowState));
            sv_row_states_cap = new_cap;
        }
        ws_moved |= d_out_tokens.ensure(static_cast<size_t>(total_rows) * sizeof(uint32_t));
        ws_moved |= d_out_counts.ensure(B * sizeof(uint32_t));
        ws_moved |= d_next_periods.ensure(B * sizeof(uint32_t));
        h_out_tokens.ensure(static_cast<size_t>(total_rows) * sizeof(uint32_t));
        h_out_counts.ensure(B * sizeof(uint32_t));
        h_next_periods.ensure(B * sizeof(uint32_t));

        size_t ple_bytes = 0;
        if (q4.has_ple) {
            ple_bytes = static_cast<size_t>(total_rows) * q4.ngram.num_heads *
                        q4.ngram.row_words * sizeof(uint16_t);
            h_drafts_ple.ensure(static_cast<size_t>(total_drafts) * sizeof(uint32_t));
            h_ple_packed.ensure(ple_bytes);
            ws_moved |= d_ple_packed.ensure(ple_bytes);
        }
        if (ws_moved) ++ws_buf_gen;

        const void* cur_hist_ptr =
#if CUDART_VERSION >= 12080
            d_history.ptr;
#else
            nullptr;
#endif
        if (captured_q4_gen != q4.graph_gen ||
            captured_dflash2_gen != dflash2.buf_gen ||
            captured_penalty_gen != st.penalty_state.buf_gen ||
            captured_sample_ws_gen != st.sample_ws_gen ||
            captured_ws_gen != ws_buf_gen ||
            captured_logits_ptr != st.logits_buf.ptr ||
            captured_embed_ptr != st.embed_tokens.ptr ||
            captured_aux_ptr != q4.dflash_aux_hidden.ptr ||
            captured_ple_conv_ptr != q4.ple_normed_conv.ptr ||
            captured_history_ptr != cur_hist_ptr) {
            invalidate_graphs();
            if (captured_q4_gen != q4.graph_gen) {
                refresh_gdn_ptrs(q4, st.stream);
            }
            captured_q4_gen = q4.graph_gen;
            captured_dflash2_gen = dflash2.buf_gen;
            captured_penalty_gen = st.penalty_state.buf_gen;
            captured_sample_ws_gen = st.sample_ws_gen;
            captured_ws_gen = ws_buf_gen;
            captured_logits_ptr = st.logits_buf.ptr;
            captured_embed_ptr = st.embed_tokens.ptr;
            captured_aux_ptr = q4.dflash_aux_hidden.ptr;
            captured_ple_conv_ptr = q4.ple_normed_conv.ptr;
            captured_history_ptr = cur_hist_ptr;
        }

        // Assign independent Philox RNG streams after all buffer allocations succeed so OOM
        // cannot mutate RNG step maps before GPU submission begins.
        for (size_t s = 0; s < B; ++s) {
            auto& info = infos[s];
            if (info.stochastic) {
                info.rng_seed = info.raw_sampling.seed
                    ? static_cast<uint64_t>(info.raw_sampling.seed)
                    : st.random_seed;
                if (info.raw_sampling.seed != 0) {
                    info.rng_step_base = st.sample_steps[info.seq_id];
                    info.draft_rng_step = draft_rng_steps[info.seq_id]++;
                } else {
                    info.rng_step_base = st.unseeded_step;
                    st.unseeded_step += (info.drafts + 1u);
                    info.draft_rng_step = unseeded_draft_step++;
                }
            }
        }

        // Populate contiguous pinned upload slab.
        const bool has_ext = ext_len > 0;
        auto h_uv = DFlash2UploadView::bind(h_upload_slab.ptr, layout, has_ext);
        auto d_uv = DFlash2UploadView::bind(d_upload_slab.ptr, layout, has_ext);
        if (has_ext) {
            std::memcpy(h_uv.ext_drafts, ext_drafts_ptr, ext_len * sizeof(uint32_t));
        }
        h_uv.known_period[0] = wide_known_period;

        StepMetadata hv(h_uv.verify_meta, total_rows, total_rows, B);
        std::memset(hv.tables, 0, padded_bt_elems * sizeof(int32_t));

        for (size_t s = 0; s < B; ++s) {
            const auto& info = infos[s];
            const int32_t* bt = block_tables_ptr + info.block_offset;
            const uint32_t qs = info.query_start;
            const uint32_t d_off = info.draft_offset;
            const uint32_t W = info.drafts;

            h_uv.seq_slots[s] = info.seq_slot;
            h_uv.seq_resets[s] = 0u;
            h_uv.anchor_tokens[s] = info.anchor;
            h_uv.anchor_kv_positions[s] = static_cast<int32_t>(info.kv_position);
            h_uv.kv_positions_u32[s] = info.kv_position;
            h_uv.block_offsets[s] = static_cast<uint32_t>(s * bt_stride);
            h_uv.draft_offsets[s] = d_off;
            h_uv.draft_widths[s] = W;
            h_uv.proposer_kinds[s] = static_cast<uint8_t>(info.proposer_kind);
            h_uv.ext_offsets[s] = info.proposal_offset;

            const GpuSamplingParams sp = info.stochastic
                ? GpuSamplingParams{info.rng_seed, info.rng_step_base,
                                    info.raw_sampling.temperature, info.raw_sampling.top_p,
                                    info.raw_sampling.top_k,
                                    info.raw_sampling.presence_penalty,
                                    info.raw_sampling.frequency_penalty,
                                    info.raw_sampling.repetition_penalty}
                : GpuSamplingParams{0ULL, 0ULL, 0.0f, 1.0f, 0u,
                                    info.raw_sampling.presence_penalty,
                                    info.raw_sampling.frequency_penalty,
                                    info.raw_sampling.repetition_penalty};
            h_uv.verify_seq_params[s] = sp;
            h_uv.draft_temps[s] = info.stochastic ? info.raw_sampling.temperature : 0.0f;
            h_uv.draft_greedy[s] = info.stochastic ? 0u : 1u;
            h_uv.draft_seeds[s] = info.stochastic ? (info.rng_seed ^ DRAFT_SEED_SALT) : 0ULL;
            h_uv.draft_steps[s] = info.stochastic ? info.draft_rng_step : 0ULL;

            hv.starts[s] = qs;
            hv.contexts[s] = info.kv_position + W + 1u;
            std::memcpy(hv.tables + s * bt_stride, bt, info.block_count * sizeof(int32_t));

            for (uint32_t i = 0; i <= W; ++i) {
                const uint32_t r = qs + i;
                const uint32_t kv_pos = info.kv_position + i;
                const uint32_t rope_pos = info.rope_position + i;
                const int32_t phys_slot = bt[kv_pos / st.block_size] * static_cast<int32_t>(st.block_size) +
                                          static_cast<int32_t>(kv_pos % st.block_size);
                hv.tokens[r] = (i == 0u) ? info.anchor : static_cast<uint32_t>(~static_cast<int32_t>(d_off + i - 1u));
                hv.positions[r] = rope_pos;
                hv.slots[r] = phys_slot;
                hv.indices[r] = r;
                hv.sampling[r] = sp;
            }
        }
        hv.starts[B] = total_rows;

        // Single contiguous H2D upload for ALL round metadata.
        check_cuda(cudaMemcpyAsync(d_upload_slab.ptr, h_upload_slab.ptr, layout.total_bytes,
                                   cudaMemcpyHostToDevice, st.stream), "upload dflash2 round slab");

        StepMetadata dv(d_uv.verify_meta, total_rows, total_rows, B);

        // --- Stage 1 Closure: Draft Proposal ---
        auto launch_draft_stage = [&] {
            if (wide) {
#if CUDART_VERSION >= 12080
                qwen4_ngram::propose_kernel<<<1, 32, 0, st.stream>>>(
                    cudaGraphConditionalHandle{},
                    d_history.as<uint32_t>(),
                    dv.tables,
                    dv.slots,
                    dv.tokens,
                    d_uv.kv_positions_u32,
                    d_final_drafts.as<uint32_t>(),
                    static_cast<int>(st.block_size),
                    static_cast<int>(WIDE_DRAFTS),
                    ngram_size,
                    ngram_window,
                    d_uv.known_period,
                    nullptr);
                check_cuda(cudaGetLastError(), "qwen4_ngram::propose_kernel(dflash2_wide)");
#endif
            } else if (all_block) {
                dflash2_copy_ext_drafts_kernel<<<static_cast<uint32_t>(B), 64, 0, st.stream>>>(
                    d_uv.draft_offsets, d_uv.draft_widths, d_uv.ext_offsets, d_uv.ext_drafts,
                    d_final_drafts.as<uint32_t>());
                check_cuda(cudaGetLastError(), "dflash2_copy_ext_drafts_kernel");
            } else {
                // Hot path: uniform full-width DFlash2 (B <= max_batch) writes directly to d_final_*
                // without an intermediate raw copy or pack kernel launch.
                const bool direct_pack = (!any_block && uniform_widths &&
                                          W_uniform == S && static_cast<int>(B) <= max_b);
                uint32_t* dst_cids = direct_pack ? d_final_cand_ids.as<uint32_t>() : d_raw_cand_ids.as<uint32_t>();
                uint32_t* dst_drafts = direct_pack ? d_final_drafts.as<uint32_t>() : d_raw_drafts.as<uint32_t>();
                float* dst_qrows = direct_pack ? d_final_q_rows.as<float>() : d_raw_q_rows.as<float>();

                // Chunk by dflash2.cfg.max_batch so arbitrary concurrency B > max_batch works seamlessly.
                for (int b0 = 0; b0 < static_cast<int>(B); b0 += max_b) {
                    const int cb = std::min(max_b, static_cast<int>(B) - b0);
                    dflash2.gather_block_embeds<__half>(
                        st.stream,
                        st.embed_tokens.template as<__half>(),
                        d_uv.anchor_tokens + b0,
                        cb,
                        d_block_embeds.as<__nv_bfloat16>());
                    dflash2.forward_block(
                        st.lt_handle, st.stream, cb,
                        d_block_embeds.as<__nv_bfloat16>(),
                        d_uv.seq_slots + b0,
                        d_uv.anchor_kv_positions + b0,
                        d_pred_bf16.as<__nv_bfloat16>(),
                        d_pred_fp16.as<__half>());
                    st.project(st.lm_head, cb * static_cast<int>(S), d_pred_fp16, st.logits_buf, false, false);
                    dflash2.extract_topk_candidates<__half>(
                        st.stream,
                        st.logits_buf.template as<__half>(),
                        cb * static_cast<int>(S),
                        V,
                        dst_cids,
                        d_raw_unary.as<float>(),
                        dflash2.cfg.output_multiplier,
                        dflash2.cfg.final_logit_softcapping);
                    dflash2.selector_score_and_walk(
                        st.lt_handle, st.stream, cb,
                        d_pred_bf16.as<__nv_bfloat16>(),
                        d_uv.anchor_tokens + b0,
                        dst_cids,
                        d_raw_unary.as<float>(),
                        d_uv.draft_temps + b0,
                        d_uv.draft_greedy + b0,
                        d_uv.draft_seeds + b0,
                        d_uv.draft_steps + b0,
                        dst_drafts,
                        dst_qrows);
                    if (!direct_pack) {
                        dflash2_pack_proposals_kernel<<<static_cast<uint32_t>(cb), 256, 0, st.stream>>>(
                            b0, static_cast<int>(S), K_top,
                            d_uv.proposer_kinds,
                            d_uv.draft_offsets,
                            d_uv.draft_widths,
                            d_uv.ext_offsets,
                            d_uv.ext_drafts,
                            d_raw_drafts.as<uint32_t>(),
                            d_raw_cand_ids.as<uint32_t>(),
                            d_raw_q_rows.as<float>(),
                            d_final_drafts.as<uint32_t>(),
                            d_final_cand_ids.as<uint32_t>(),
                            d_final_q_rows.as<float>());
                        check_cuda(cudaGetLastError(), "dflash2_pack_proposals_kernel");
                    }
                }
            }
        };

        // --- Stage 3-5 Closure: Target Verify + Sparse Lossless Verify + Exact Commit ---
        vc.draft_tokens = d_final_drafts.as<uint32_t>();
        vc.ple_packed = q4.has_ple ? d_ple_packed.as<uint16_t>() : nullptr;
        vc.ple_ready_event = ev_ple_ready;
        vc.seq_slots = d_uv.seq_slots;
        vc.seq_resets = d_uv.seq_resets;
        vc.meta = dv;
        const StopTokenSet stop_eos = st.effective_stop_eos(q4);

        auto launch_verify_stage = [&](bool capture) {
            q4.launch(st, 0, static_cast<int>(total_rows), static_cast<int>(B),
                      static_cast<int>(bt_stride), static_cast<int>(total_rows),
                      sparse, max_q_len, capture, &vc);

            const uint32_t* cand_ids_ptr = (wide || all_block)
                ? d_final_drafts.as<uint32_t>()
                : d_final_cand_ids.as<uint32_t>();
            const float* q_rows_ptr = (wide || all_block)
                ? d_onehot_q_ones.as<float>()
                : d_final_q_rows.as<float>();

            if (uniform_widths) {
                SparseVerifyWorkspaceView sv_ws{d_sv_row_states.as<SparseVerifyRowState>(), sv_row_states_cap};
                check_cuda(launch_sparse_draft_verify<__half>(
                    st.stream,
                    st.logits_buf.template as<__half>(),
                    d_uv.verify_seq_params,
                    d_final_drafts.as<uint32_t>(),
                    cand_ids_ptr,
                    q_rows_ptr,
                    d_out_tokens.as<uint32_t>(),
                    d_out_counts.as<uint32_t>(),
                    nullptr,
                    static_cast<int>(B),
                    static_cast<int>(W_uniform),
                    K_eff,
                    V,
                    use_block_verification,
                    &sv_ws,
                    &p_ws,
                    st.penalty_state.gen_counts.template as<uint32_t>(),
                    st.penalty_state.prompt_seen.template as<uint32_t>(),
                    d_uv.seq_slots,
                    st.penalty_state.mask_words,
                    d_uv.anchor_tokens,
                    stop_eos), "launch_sparse_draft_verify(dflash2)");
            } else {
                for (size_t s = 0; s < B; ++s) {
                    const uint32_t qs = infos[s].query_start;
                    const uint32_t d_off = infos[s].draft_offset;
                    const int Ws = static_cast<int>(infos[s].drafts);
                    SparseVerifyWorkspaceView sv_sub{d_sv_row_states.as<SparseVerifyRowState>() + qs, Ws + 1};
                    check_cuda(launch_sparse_draft_verify<__half>(
                        st.stream,
                        st.logits_buf.template as<__half>() + static_cast<size_t>(qs) * static_cast<size_t>(V),
                        d_uv.verify_seq_params + s,
                        d_final_drafts.as<uint32_t>() + d_off,
                        cand_ids_ptr + static_cast<size_t>(d_off) * static_cast<size_t>(K_eff),
                        q_rows_ptr + static_cast<size_t>(d_off) * static_cast<size_t>(K_eff),
                        d_out_tokens.as<uint32_t>() + qs,
                        d_out_counts.as<uint32_t>() + s,
                        nullptr,
                        1,
                        Ws,
                        K_eff,
                        V,
                        use_block_verification,
                        &sv_sub,
                        &p_ws,
                        st.penalty_state.gen_counts.template as<uint32_t>(),
                        st.penalty_state.prompt_seen.template as<uint32_t>(),
                        d_uv.seq_slots + s,
                        st.penalty_state.mask_words,
                        d_uv.anchor_tokens + s,
                        stop_eos), "launch_sparse_draft_verify(dflash2 ragged)");
                }
            }

#if CUDART_VERSION >= 12080
            if (ngram_size > 0 && d_history.ptr) {
                dflash2_commit_history_kernel<<<static_cast<uint32_t>(B), wide_suffix ? 256 : 64, 0, st.stream>>>(
                    d_history.as<uint32_t>(),
                    dv.slots,
                    dv.tokens,
                    dv.starts,
                    d_uv.kv_positions_u32,
                    d_out_tokens.as<uint32_t>(),
                    d_out_counts.as<uint32_t>(),
                    dv.tables,
                    d_uv.block_offsets,
                    wide_suffix ? d_next_periods.as<uint32_t>() : nullptr,
                    static_cast<int>(st.block_size),
                    wide_suffix ? ngram_size : 0,
                    ngram_window,
                    static_cast<int>(WIDE_DRAFTS));
                check_cuda(cudaGetLastError(), "dflash2_commit_history_kernel");
            } else
#endif
            {
                check_cuda(cudaMemsetAsync(d_next_periods.ptr, 0, B * sizeof(uint32_t), st.stream),
                           "zero dflash2 next_periods");
            }

            if (q4.num_gdn_layers > 0) {
                const int gdn_conv_state_len = static_cast<int>(q4.cfg.linear_conv_kernel_dim - 1);
                qwen4_spec::gdn_commit_replay_batch_d128_kernel
                    <<<dim3(4, NV, static_cast<unsigned>(B * q4.num_gdn_layers)), dim3(32, 4), 0, st.stream>>>(
                    vc.saved_gdn_qkv_conv, vc.saved_gdn_beta, vc.saved_gdn_g,
                    d_gdn_rec_ptrs.as<float* const>(),
                    dv.starts, d_uv.seq_slots, d_out_counts.as<uint32_t>(),
                    static_cast<int>(B), vc.max_k, NK, NV);
                check_cuda(cudaGetLastError(), "gdn_commit_replay_batch_d128_kernel(dflash2)");

                qwen4_spec::gdn_conv_commit_batch_kernel
                    <<<dim3(static_cast<unsigned>(B * q4.num_gdn_layers), (q4.fdim_qkv + 255) / 256), 256, 0, st.stream>>>(
                    vc.saved_gdn_qkv_raw, d_gdn_conv_ptrs.as<__half* const>(),
                    dv.starts, d_uv.seq_slots, d_out_counts.as<uint32_t>(),
                    static_cast<int>(B), vc.max_k, q4.fdim_qkv, gdn_conv_state_len);
                check_cuda(cudaGetLastError(), "gdn_conv_commit_batch_kernel(dflash2)");
            }

            if (q4.has_ple) {
                qwen4_spec::ple_conv_commit_batch_kernel
                    <<<dim3(static_cast<unsigned>(B), (HC_H + 255) / 256), 256, 0, st.stream>>>(
                    q4.ple_normed_conv.as<__half>(), q4.ple_conv_state.as<__half>(),
                    dv.starts, d_uv.seq_slots, d_out_counts.as<uint32_t>(),
                    HC_H, q4.ple_conv_state_len);
                check_cuda(cudaGetLastError(), "ple_conv_commit_batch_kernel(dflash2)");
            }

            // Commit ONLY accepted rows [0..A-1] into DFlash2 Ring KV (chunked if B > max_ctx_b).
            const int num_taps = dflash2.cfg.num_context_features;
            if (uniform_widths) {
                const int stride = static_cast<int>(W_uniform + 1u);
                const int max_ctx_b = std::min(max_b, std::max(1, dflash2.ctx_chunk_rows / stride));
                for (int b0 = 0; b0 < static_cast<int>(B); b0 += max_ctx_b) {
                    const int cb = std::min(max_ctx_b, static_cast<int>(B) - b0);
                    const __nv_bfloat16* aux_ptr = q4.dflash_aux_hidden.as<__nv_bfloat16>() +
                        static_cast<size_t>(b0) * static_cast<size_t>(stride) *
                        static_cast<size_t>(num_taps) * static_cast<size_t>(H);
                    dflash2.materialize_ctx_kv_verify_batch(
                        st.lt_handle, st.stream, aux_ptr, cb,
                        d_uv.seq_slots + b0,
                        d_uv.anchor_kv_positions + b0,
                        d_out_counts.as<uint32_t>() + b0,
                        stride);
                }
            } else {
                for (size_t s = 0; s < B; ++s) {
                    const int stride_s = static_cast<int>(infos[s].drafts + 1u);
                    const __nv_bfloat16* aux_ptr = q4.dflash_aux_hidden.as<__nv_bfloat16>() +
                        static_cast<size_t>(infos[s].query_start) *
                        static_cast<size_t>(num_taps) * static_cast<size_t>(H);
                    dflash2.materialize_ctx_kv_verify_batch(
                        st.lt_handle, st.stream, aux_ptr, 1,
                        d_uv.seq_slots + s,
                        d_uv.anchor_kv_positions + s,
                        d_out_counts.as<uint32_t>() + s,
                        stride_s);
                }
            }
        };

        // Lookup/validate two-stage CUDA Graph cache entry.
        RoundGraphEntry* g_entry = nullptr;
        if (can_use_graph) {
            const GraphKey key{
                static_cast<uint16_t>(B),
                static_cast<uint8_t>(W_uniform),
                static_cast<uint8_t>(sparse ? 1 : 0),
                static_cast<uint8_t>(wide ? 1 : 0)
            };
            auto it = round_graphs.find(key);
            if (it == round_graphs.end()) {
                if (round_graphs.size() >= GRAPH_MAX_ENTRIES) round_graphs.clear();
                it = round_graphs.emplace(key, RoundGraphEntry{}).first;
            }
            g_entry = &it->second;
            if ((g_entry->draft.exec || g_entry->verify.exec) &&
                (g_entry->saved_gdn_qkv_raw != vc.saved_gdn_qkv_raw ||
                 g_entry->saved_gdn_qkv_conv != vc.saved_gdn_qkv_conv ||
                 g_entry->saved_gdn_beta != vc.saved_gdn_beta ||
                 g_entry->saved_gdn_g != vc.saved_gdn_g ||
                 g_entry->slab_ptr != d_upload_slab.ptr ||
                 g_entry->sv_ws_ptr != d_sv_row_states.ptr ||
                 g_entry->p_ws_hdr != p_ws.headers ||
                 g_entry->p_ws_cands != p_ws.cands ||
                 g_entry->p_ws_max_rows != p_ws.max_rows ||
                 g_entry->p_ws_max_groups != p_ws.max_groups)) {
                g_entry->destroy();
            }
        }

        // --- Execute Stage 1: Draft ---
        if (g_entry) {
            if (!g_entry->draft.exec) {
                warm_cublas_plans(st, q4, dflash2, static_cast<int>(B), static_cast<int>(W_uniform), wide);
                g_entry->draft = GraphEntry::capture(st.stream, launch_draft_stage);
                g_entry->slab_ptr = d_upload_slab.ptr;
                __atomic_fetch_add(&dflash2_graph_captures_total(), 1ULL, __ATOMIC_RELAXED);
            } else {
                __atomic_fetch_add(&dflash2_graph_replays_total(), 1ULL, __ATOMIC_RELAXED);
            }
            check_cuda(cudaGraphLaunch(g_entry->draft.exec, st.stream), "launch dflash2 draft graph");
        } else {
            launch_draft_stage();
        }
        check_cuda(cudaEventRecord(ev_draft_done, st.stream), "record dflash2 draft done");

        // --- Execute Stage 2: Async PLE Host Gather (overlapped on q4.ple_stream) ---
        if (q4.has_ple) {
            auto& pw = ple_work;
            pw.ngram = &q4.ngram;
            pw.ple_hists = &q4.ple_hist_pool;
            pw.h_drafts = h_drafts_ple.as<uint32_t>();
            pw.dst_packed = h_ple_packed.as<uint16_t>();
            pw.dst_bytes = ple_bytes;
            pw.seq_slots.resize(B);
            pw.anchors.resize(B);
            pw.draft_offsets.resize(B);
            pw.draft_widths.resize(B);
            pw.query_starts.resize(B);
            for (size_t s = 0; s < B; ++s) {
                pw.seq_slots[s] = infos[s].seq_slot;
                pw.anchors[s] = infos[s].anchor;
                pw.draft_offsets[s] = infos[s].draft_offset;
                pw.draft_widths[s] = infos[s].drafts;
                pw.query_starts[s] = infos[s].query_start;
            }
            pw.failed = false;

            check_cuda(cudaStreamWaitEvent(q4.ple_stream, ev_draft_done, 0), "ple wait dflash2 draft");
            check_cuda(cudaMemcpyAsync(h_drafts_ple.ptr, d_final_drafts.ptr,
                                       static_cast<size_t>(total_drafts) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, q4.ple_stream), "download dflash2 drafts for ple");
            check_cuda(cudaLaunchHostFunc(q4.ple_stream, qwen4_spec::ple_batch_gather_cb, &pw), "launch dflash2 ple gather");
            check_cuda(cudaMemcpyAsync(d_ple_packed.ptr, h_ple_packed.ptr, ple_bytes,
                                       cudaMemcpyHostToDevice, q4.ple_stream), "upload dflash2 ple packed");
            check_cuda(cudaEventRecord(ev_ple_ready, q4.ple_stream), "record dflash2 ple ready");
        }

        // --- Execute Stage 3-5: Target Verify + Sparse Verifier + Exact Commit ---
        if (g_entry) {
            if (!g_entry->verify.exec) {
                warm_cublas_plans(st, q4, dflash2, static_cast<int>(B), static_cast<int>(W_uniform), wide);
                g_entry->verify = GraphEntry::capture(st.stream, [&] { launch_verify_stage(true); });
                g_entry->saved_gdn_qkv_raw = vc.saved_gdn_qkv_raw;
                g_entry->saved_gdn_qkv_conv = vc.saved_gdn_qkv_conv;
                g_entry->saved_gdn_beta = vc.saved_gdn_beta;
                g_entry->saved_gdn_g = vc.saved_gdn_g;
                g_entry->slab_ptr = d_upload_slab.ptr;
                g_entry->sv_ws_ptr = d_sv_row_states.ptr;
                g_entry->p_ws_hdr = p_ws.headers;
                g_entry->p_ws_cands = p_ws.cands;
                g_entry->p_ws_max_rows = p_ws.max_rows;
                g_entry->p_ws_max_groups = p_ws.max_groups;
                __atomic_fetch_add(&dflash2_graph_captures_total(), 1ULL, __ATOMIC_RELAXED);
            } else {
                __atomic_fetch_add(&dflash2_graph_replays_total(), 1ULL, __ATOMIC_RELAXED);
            }
            check_cuda(cudaGraphLaunch(g_entry->verify.exec, st.stream), "launch dflash2 verify graph");
        } else {
            launch_verify_stage(false);
        }

        // Always update row counts on host (critical on CUDA Graph replay!).
        if (q4.dflash_num_taps > 0) q4.dflash_aux_hidden_rows = static_cast<int>(total_rows);
        if (q4.export_layer_mask != 0) q4.exported_layer_hidden_rows = static_cast<int>(total_rows);
        st.last_count = 0;

        // --- Async D2H Download ---
        check_cuda(cudaEventRecord(ev_computed, st.stream), "record dflash2 round computed");
        check_cuda(cudaStreamWaitEvent(st.copy_stream, ev_computed, 0), "copy_stream wait dflash2 round");
        check_cuda(cudaMemcpyAsync(h_out_tokens.ptr, d_out_tokens.ptr,
                                   static_cast<size_t>(total_rows) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, st.copy_stream), "download dflash2 round tokens");
        check_cuda(cudaMemcpyAsync(h_out_counts.ptr, d_out_counts.ptr,
                                   B * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, st.copy_stream), "download dflash2 round counts");
        if (wide_suffix) {
            check_cuda(cudaMemcpyAsync(h_next_periods.ptr, d_next_periods.ptr,
                                       B * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, st.copy_stream), "download dflash2 round periods");
        }
        check_cuda(cudaEventRecord(ev_copied, st.copy_stream), "record dflash2 round copied");

        pending_batch.resize(B);
        for (size_t s = 0; s < B; ++s) {
            pending_batch[s] = {
                infos[s].seq_id, infos[s].seq_slot, infos[s].anchor,
                infos[s].kv_position, infos[s].drafts, infos[s].query_start,
                infos[s].stochastic && infos[s].raw_sampling.seed != 0,
                infos[s].rng_step_base
            };
        }
        active_slot_id = next_slot_id;
        next_slot_id ^= 1u;
        pending_total_rows = total_rows;
        pending = true;
        return active_slot_id;
    }

    template <typename State>
    void collect_speculative_round(
        State& st,
        qwen4::Engine& q4,
        uint32_t slot,
        uint32_t* out_tokens,
        size_t out_tokens_len,
        uint32_t* out_counts,
        size_t out_counts_len,
        uint32_t* out_suffix_ready,
        size_t out_suffix_ready_len
    ) {
        if (!pending || slot != active_slot_id) {
            throw std::runtime_error("invalid or idle speculative round slot");
        }
        const size_t B = pending_batch.size();
        const uint32_t total_rows = pending_total_rows;
        if (!out_tokens || !out_counts || out_tokens_len < total_rows || out_counts_len < B) {
            throw std::runtime_error("collect_speculative_round output buffer null or too small");
        }
        if (out_suffix_ready_len > 0 && (!out_suffix_ready || out_suffix_ready_len < B)) {
            throw std::runtime_error("collect_speculative_round out_suffix_ready null or too small");
        }

        // Clear pending_batch on exit without releasing its heap capacity so steady-state rounds do not allocate.
        struct ClearGuard {
            std::vector<PendingSeqMeta>& vec;
            ~ClearGuard() { vec.clear(); }
        } clear_pending{pending_batch};
        const auto& metas = pending_batch;
        pending = false;

        auto invalidate_all = [&]() {
            for (const auto& m : metas) {
                invalidate_seq(m.seq_slot);
                if (q4.find_seq_slot(m.seq_id) == m.seq_slot) {
                    q4.set_committed_len(m.seq_id, 0u);
                }
            }
        };

        if (cudaEventSynchronize(ev_copied) != cudaSuccess) {
            invalidate_all();
            poisoned = true;
            throw std::runtime_error("collect dflash2 speculative round CUDA sync failed");
        }

        if (q4.has_ple && ple_work.failed) {
            invalidate_all();
            throw std::runtime_error("PLE n-gram host gather failed during DFlash2 speculative round");
        }

        const uint32_t* h_toks = h_out_tokens.as<uint32_t>();
        const uint32_t* h_cnts = h_out_counts.as<uint32_t>();
        const uint32_t* h_pers = wide_suffix ? h_next_periods.as<uint32_t>() : nullptr;

        for (size_t s = 0; s < B; ++s) {
            const auto& m = metas[s];
            const uint32_t A = h_cnts[s];
            if (A == 0 || A > m.drafts + 1u) {
                invalidate_all();
                throw std::runtime_error("DFlash2 speculative round returned invalid accept count");
            }
            const uint32_t* seq_toks = h_toks + m.query_start;
            const uint32_t period = h_pers ? h_pers[s] : 0u;

            if (q4.find_seq_slot(m.seq_id) == m.seq_slot &&
                static_cast<size_t>(m.seq_slot) < progress.size() &&
                progress[m.seq_slot].length == m.kv_position) {
                if (q4.has_ple) {
                    auto& hist = q4.ple_hist_pool[m.seq_slot];
                    const size_t ctx = hist.size();
                    if (ctx > 0) {
                        for (uint32_t step = 0; step < A; ++step) {
                            const int64_t tok = (step == 0u) ? static_cast<int64_t>(m.anchor)
                                                             : static_cast<int64_t>(seq_toks[step - 1u]);
                            for (size_t i = 0; i + 1 < ctx; ++i) hist[i] = hist[i + 1];
                            hist[ctx - 1] = tok;
                        }
                    }
                }
                const uint32_t next_len = m.kv_position + A;
                progress[m.seq_slot] = {next_len, seq_toks[A - 1u], period};
                q4.set_committed_len(m.seq_id, next_len);
            }
            // Advance seeded target RNG step even if the sequence was preempted while pending
            // (preempt_seq preserves the sample_steps entry; release_seq erases it).
            if (m.seeded_stochastic) {
                auto step_it = st.sample_steps.find(m.seq_id);
                if (step_it != st.sample_steps.end() && step_it->second < m.rng_step_base + A) {
                    step_it->second = m.rng_step_base + A;
                }
            }
        }

        for (size_t s = 0; s < B; ++s) {
            const auto& m = metas[s];
            const uint32_t A = h_cnts[s];
            const uint32_t width = m.drafts + 1u;
            std::memcpy(out_tokens + m.query_start, h_toks + m.query_start,
                        static_cast<size_t>(A) * sizeof(uint32_t));
            if (A < width) {
                std::memset(out_tokens + m.query_start + A, 0,
                            static_cast<size_t>(width - A) * sizeof(uint32_t));
            }
            out_counts[s] = A;
        }
        if (out_suffix_ready_len > 0) {
            for (size_t s = 0; s < B; ++s) {
                out_suffix_ready[s] = (h_pers && h_pers[s] != 0u) ? 1u : 0u;
            }
        }
    }
};

} // namespace qwen4_dflash2

extern "C" __attribute__((visibility("default")))
void perfuse_cuda_qwen4_dflash2_graph_stats(uint64_t* captures, uint64_t* replays) {
    if (captures) *captures = __atomic_load_n(&qwen4_dflash2::dflash2_graph_captures_total(), __ATOMIC_RELAXED);
    if (replays) *replays = __atomic_load_n(&qwen4_dflash2::dflash2_graph_replays_total(), __ATOMIC_RELAXED);
}
