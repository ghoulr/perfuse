#pragma once

#include "speculative_proposer.cuh"

namespace qwen4_mtp {

inline uint64_t& batch_graph_captures_total() {
    static uint64_t counter = 0;
    return counter;
}

inline uint64_t& batch_graph_replays_total() {
    static uint64_t counter = 0;
    return counter;
}

static constexpr uint32_t MAX_ROUND_DRAFTS = qwen4_spec::MAX_MTP_DRAFTS;
static constexpr uint32_t MAX_ROUND_VERIFY = qwen4::Engine::SUFFIX_ROWS;
static_assert(MAX_ROUND_DRAFTS + 1 <= qwen4::MOE_SMALL_MAX_T &&
              MAX_ROUND_DRAFTS + 1 <= qwen4::Engine::HC_FAST_MAX_ROWS);
static_assert(MAX_ROUND_VERIFY <= Engine::MAX_DRAFT_STEPS,
              "The MTP history must cover suffix rollback");

// ============================================================================
// Single-Sequence Fast-Path Verification & State-Commit Kernels
// ============================================================================

// Greedy verification on GPU: compares target argmax [0..W-1] against draft tokens [0..W-1].
// Writes result_buf[0] = A (1..W+1), result_buf[1..A] = confirmed tokens, and carry_src[0] = A - 1.
__global__ void mtp_verify_accept_kernel(
    const uint32_t* __restrict__ target_tokens, // [W + 1]
    const uint32_t* __restrict__ draft_tokens,  // [W]
    uint32_t* __restrict__ result_buf,          // [W + 2]: [A, tok_0, ..., tok_W]
    int32_t* __restrict__ carry_src_out,        // [1]: A - 1
    int W,
    StopTokenSet stop_eos = {}
) {
    int accepted_drafts = 0;
    for (int i = 0; i < W; ++i) {
        uint32_t t = target_tokens[i];
        result_buf[1 + i] = t;
        if (stop_eos.contains(t)) {
            break;
        }
        if (t == draft_tokens[i]) {
            ++accepted_drafts;
        } else {
            break;
        }
    }
    if (accepted_drafts == W) {
        result_buf[1 + W] = target_tokens[W];
    }
    int A = accepted_drafts + 1;
    result_buf[0] = static_cast<uint32_t>(A);
    carry_src_out[0] = A - 1;
}

// Replays A accepted tokens (A read from device) across all GDN layers in one launch.
// Numerically bit-for-bit identical to qwen4::gdn_recurrent_scan_d128_kernel state updates.
// Grid: (4, NV, num_gdn_layers), Block: (32, 4).
__global__ void gdn_commit_replay_d128_kernel(
    const fp16* __restrict__ saved_qkv_conv, // [num_gdn_layers, max_k, qkv_stride]
    const float* __restrict__ saved_beta,    // [num_gdn_layers, max_k, NV]
    const float* __restrict__ saved_g,       // [num_gdn_layers, max_k, NV]
    float* const* __restrict__ state_pools,  // [num_gdn_layers] each [cap, NV, 128, 128]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf, // result_buf[0] = A
    int max_k, int NK, int NV
) {
    // Replay the most recently visited layers first while their states are still hot.
    const int g = gridDim.z - 1 - blockIdx.z;
    const size_t offset = size_t(g) * max_k;
    qwen4::gdn_scan_d128<true, false>(saved_qkv_conv + offset * (2 * NK + NV) * 128,
        saved_beta + offset * NV, saved_g + offset * NV, state_pools[g], nullptr,
        0, result_buf[0], seq_slot_ptr[0], false, blockIdx.x, NK, NV);
}

// Advances all GDN conv1d states by A accepted tokens in one launch.
// Grid: (num_gdn_layers, (CH + 255) / 256), Block: 256.
__global__ void gdn_conv_commit_kernel(
    const fp16* __restrict__ saved_qkv_raw, // [num_gdn_layers, max_k, CH]
    fp16* const* __restrict__ conv_pools,   // [num_gdn_layers] each [cap, CH, state_len]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf,
    int max_k, int CH, int state_len
) {
    int g = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    int A = static_cast<int>(result_buf[0]);
    int slot = seq_slot_ptr[0];
    fp16* st = conv_pools[g] + (static_cast<size_t>(slot) * CH + c) * state_len;
    const fp16* inp = saved_qkv_raw + static_cast<size_t>(g) * max_k * CH;

    fp16 old_st[8];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : inp[static_cast<size_t>(idx) * CH + c];
    }
}

// Advances PLE dilated conv1d state by A accepted tokens.
// Grid: ((CH + 255) / 256), Block: 256.
__global__ void ple_conv_commit_kernel(
    const fp16* __restrict__ normed_conv, // [K, CH]
    fp16* __restrict__ conv_state,        // [cap, CH, state_len]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf,
    int CH, int state_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    int A = static_cast<int>(result_buf[0]);
    int slot = seq_slot_ptr[0];
    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;

    fp16 old_st[16];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : normed_conv[static_cast<size_t>(idx) * CH + c];
    }
}

// ============================================================================
// Fixed-Layout Single-Sequence Round Metadata & Async PLE Host Callback
// ============================================================================

struct alignas(16) RoundMetaPod {
    GpuSamplingParams verify_sampling[MAX_ROUND_VERIFY];
    GpuSamplingParams draft_sampling[MAX_ROUND_DRAFTS];
    SpecVerifyRowDesc verify_row_desc[MAX_ROUND_VERIFY];

    uint32_t draft_tokens[MAX_ROUND_DRAFTS];
    uint32_t draft_contexts[MAX_ROUND_DRAFTS];
    uint32_t draft_starts[2];
    uint32_t draft_indices[1];

    uint32_t verify_tokens[MAX_ROUND_VERIFY];
    uint32_t verify_positions[MAX_ROUND_VERIFY];
    int32_t verify_slots[MAX_ROUND_VERIFY];
    uint32_t verify_contexts[1];
    uint32_t verify_starts[2];
    uint32_t verify_indices[MAX_ROUND_VERIFY];

    uint32_t refill_starts[2];

    int32_t draft_hidden_src[1];
    int32_t seq_slot[1];
    uint8_t seq_reset[1];
    uint8_t used_suffix[1];
    uint32_t kv_position;
    uint32_t period;
};

// Generate physical slots from kv_position and rotary positions from rope_position.
// Refill uses the verification rows after the anchor.
__global__ void prepare_round_kernel(
    RoundMetaPod* pod, const int32_t* blocks, uint32_t block_size,
    int slot, uint32_t kv_position, uint32_t rope_position,
    uint32_t anchor, uint32_t drafts, uint32_t period,
    GpuSamplingParams verify_base, GpuSamplingParams draft_base
) {
    const uint32_t i = threadIdx.x;
    if (i > drafts) return;
    const uint32_t kv_pos = kv_position + i;
    const uint32_t rope_pos = rope_position + i;
    pod->verify_sampling[i] = {verify_base.seed, verify_base.step + i,
                               verify_base.temperature, verify_base.top_p, verify_base.top_k,
                               verify_base.presence_penalty, verify_base.frequency_penalty,
                               verify_base.repetition_penalty};
    pod->verify_row_desc[i] = {
        0,
        i < drafts ? static_cast<int32_t>(i) : -1,
        (i < drafts && i < MAX_ROUND_DRAFTS) ? static_cast<int32_t>(i) : -1,
        0
    };
    pod->verify_tokens[i] = i == 0 ? anchor : ~(i - 1);
    pod->verify_positions[i] = rope_pos;
    pod->verify_slots[i] = blocks[kv_pos / block_size] * block_size + kv_pos % block_size;
    pod->verify_indices[i] = i;
    if (i < drafts && i < MAX_ROUND_DRAFTS) {
        pod->draft_sampling[i] = {draft_base.seed, draft_base.step + i,
                                  draft_base.temperature, draft_base.top_p, draft_base.top_k,
                                  draft_base.presence_penalty, draft_base.frequency_penalty,
                                  draft_base.repetition_penalty};
        pod->draft_tokens[i] = i == 0 ? anchor : ~0u;
        pod->draft_contexts[i] = kv_pos + 1;
    }
    if (i == 0) {
        pod->kv_position = kv_position;
        pod->period = period;
        pod->used_suffix[0] = 0;
        pod->draft_starts[0] = 0;
        pod->draft_starts[1] = 1;
        pod->draft_indices[0] = 0;
        pod->verify_contexts[0] = kv_position + drafts + 1;
        pod->verify_starts[0] = 0;
        pod->verify_starts[1] = drafts + 1;
        pod->refill_starts[0] = 0;
        pod->refill_starts[1] = drafts;
        pod->draft_hidden_src[0] = -(slot + 2);
        pod->seq_slot[0] = slot;
        pod->seq_reset[0] = 0;
    }
}

struct RoundPleWorkItem {
    const qwen4::NgramTable* ngram = nullptr;
    const std::vector<std::vector<int64_t>>* ple_hists = nullptr;
    const uint32_t* h_drafts = nullptr;
    uint16_t* dst_packed = nullptr;
    size_t dst_bytes = 0;
    int seq_slot = 0;
    uint32_t anchor = 0;
    uint32_t drafts = 0;
    bool failed = false;
};

inline void CUDART_CB ple_round_gather_cb(void* userdata) {
    auto* w = static_cast<RoundPleWorkItem*>(userdata);
    w->failed = false;
    try {
        uint32_t toks[MAX_ROUND_VERIFY];
        toks[0] = w->anchor;
        for (uint32_t i = 0; i < w->drafts; ++i) {
            toks[1 + i] = w->h_drafts[i];
        }
        // Hash against a local copy; host history is committed only after A is known in collect.
        std::vector<int64_t> hist_copy = (*w->ple_hists)[w->seq_slot];
        w->ngram->hash_and_gather_seq(toks, static_cast<int>(w->drafts + 1), hist_copy, w->dst_packed);
    } catch (...) {
        w->failed = true;
        if (w->dst_packed && w->dst_bytes) {
            std::memset(w->dst_packed, 0, w->dst_bytes);
        }
    }
}

// ============================================================================
// General Qwen4 Speculative Rounds Engine
// (B == 1 Pure CUDA Graph Fast Path + General B >= 1 Verifier + DFlash2 Hooks)
// ============================================================================

struct RoundsEngine {
    bool require_subset_head = false;
    bool wide_suffix = false;
    // Fixed device buffers for B == 1 CUDA Graph stability (allocated once at finalize).
    DeviceBuf d_meta;
    PinnedBuf h_block_table;
    DeviceBuf d_block_table;
    uint32_t uploaded_blocks = 0;

    DeviceBuf d_result;    // [MAX_ROUND_VERIFY + 2] uint32: [A, tok_0..tok_W, optional next period]
    PinnedBuf h_result;    // [MAX_ROUND_VERIFY + 2] uint32
    DeviceBuf d_carry_src; // [1] int32: A - 1

    // Lazily allocated B == 1 stochastic buffers (0 bytes when greedy-only).
    DeviceBuf d_single_draft_logits; // [MAX_ROUND_DRAFTS, V] fp16
    DeviceBuf d_single_row_tokens;   // [MAX_ROUND_VERIFY] uint32
    DeviceBuf d_single_row_accepted; // [MAX_ROUND_VERIFY] uint8

    // Double-buffered vision skip mask for overlapped submit_step history/head recording.
    PinnedBuf h_step_skip_mask[2];
    DeviceBuf d_step_skip_mask[2];

    // General B >= 1 workspace (lazily allocated on first general batch round).
    qwen4_spec::BatchWorkspace batch_ws;
    DeviceBuf d_batch_final_drafts;

    PinnedBuf h_gdn_rec_ptrs;     // [num_gdn_layers] float* (staged on compute stream)
    PinnedBuf h_gdn_conv_ptrs;    // [num_gdn_layers] fp16*
    DeviceBuf d_gdn_rec_ptrs;     // [num_gdn_layers] float*
    DeviceBuf d_gdn_conv_ptrs;    // [num_gdn_layers] fp16*

    // Per-sequence committed KV length and suffix hint (indexed by active seq_slot).
    struct Progress {
        uint32_t length = 0;
        uint32_t anchor = 0;
        uint32_t period = 0;
    };
    std::vector<Progress> progress;
    // Keyed by seq_id (not seq_slot) so preemption can release compute state while preserving seeded draft RNG.
    std::unordered_map<uint64_t, uint64_t> draft_rng_steps;

#if CUDART_VERSION >= 12080
    // Token history uses the same physical slots as KV.
    int ngram_size = 24;
    int ngram_window = 32768;
    DeviceBuf d_history;      // [total_kv_slots] uint32
#endif

    // Dedicated PLE staging for B == 1 speculative rounds (isolated from submit_step double buffers).
    PinnedBuf h_drafts;     // [MAX_ROUND_VERIFY - 1] uint32
    PinnedBuf h_ple_packed; // [MAX_ROUND_VERIFY, num_heads, row_words] uint16
    DeviceBuf d_ple_packed; // [MAX_ROUND_VERIFY, num_heads, row_words] uint16
    RoundPleWorkItem ple_work;

    cudaEvent_t ev_draft_done = nullptr;
    cudaEvent_t ev_ple_ready = nullptr;
    cudaEvent_t ev_computed = nullptr;
    cudaEvent_t ev_copied = nullptr;

    // Lazily captured B == 1 CUDA graphs indexed by [drafts - 1][sparse], with one extra suffix entry.
    // Stochastic graphs also index by [use_subset_head] (0 = full-vocab fallback, 1 = subset draft_head).
    GraphEntry draft_graphs[MAX_ROUND_DRAFTS + 1][2];
    GraphEntry verify_graphs[MAX_ROUND_DRAFTS + 1][2];
    GraphEntry stochastic_draft_graphs[MAX_ROUND_DRAFTS + 1][2][2];
    GraphEntry stochastic_verify_graphs[MAX_ROUND_DRAFTS + 1][2][2];

    // Lazily captured B > 1 uniform-shape CUDA graphs (split into draft + PLE + verify like B == 1).
    static constexpr size_t BATCH_GRAPH_MAX_B = 8;
    static constexpr size_t BATCH_GRAPH_MAX_ENTRIES = 64;
    struct BatchGraphKey {
        uint16_t batch_size = 0;
        uint8_t drafts = 0;
        uint8_t sparse = 0;
        uint8_t stochastic = 0;
        uint8_t use_subset = 0;
        uint8_t draft_penalties = 0;
        bool operator==(const BatchGraphKey& o) const {
            return batch_size == o.batch_size && drafts == o.drafts &&
                   sparse == o.sparse && stochastic == o.stochastic &&
                   use_subset == o.use_subset && draft_penalties == o.draft_penalties;
        }
    };
    struct BatchGraphKeyHash {
        size_t operator()(const BatchGraphKey& k) const {
            uint64_t v = static_cast<uint64_t>(k.batch_size) |
                         (static_cast<uint64_t>(k.drafts) << 16) |
                         (static_cast<uint64_t>(k.sparse) << 24) |
                         (static_cast<uint64_t>(k.stochastic) << 25) |
                         (static_cast<uint64_t>(k.use_subset) << 26) |
                         (static_cast<uint64_t>(k.draft_penalties) << 27);
            return std::hash<uint64_t>{}(v);
        }
    };
    struct BatchGraphEntry {
        GraphEntry draft;
        GraphEntry verify;
        const fp16* saved_gdn_qkv_raw = nullptr;
        void destroy() {
            draft.destroy();
            verify.destroy();
            saved_gdn_qkv_raw = nullptr;
        }
    };
    std::unordered_map<BatchGraphKey, BatchGraphEntry, BatchGraphKeyHash> batch_graphs;
    bool disable_batch_graph = false;
    uint64_t batch_graph_captures = 0;
    uint64_t batch_graph_replays = 0;

    DraftHeadState draft_head;
    uint64_t captured_q4_gen = UINT64_MAX;
    uint64_t captured_mtp_gen = UINT64_MAX;
    uint64_t captured_head_gen = UINT64_MAX;
    uint64_t captured_penalty_gen = UINT64_MAX;
    uint64_t captured_sample_ws_gen = UINT64_MAX;
    uint64_t captured_batch_ws_gen = UINT64_MAX;

    // In-flight speculative round state.
    bool initialized = false;
    bool pending = false;
    bool pending_general = false;
    uint32_t next_slot_id = 0;
    uint32_t active_slot_id = 0;
    uint64_t unseeded_draft_step = 0;

    // Single-seq fast-path pending state.
    uint64_t pending_seq_id = 0;
    int pending_seq_slot = -1;
    uint32_t pending_drafts = 0;
    uint32_t pending_anchor = 0;
    uint32_t pending_position = 0;
    bool pending_seeded_stochastic = false;
    uint64_t pending_rng_step_base = 0;

    // General B >= 1 pending state.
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
    uint32_t pending_total_rows = 0;

    void invalidate_seq(int slot) {
        if (slot >= 0 && static_cast<size_t>(slot) < progress.size()) {
            progress[slot] = {};
        }
        draft_head.invalidate_seq(slot);
    }

    void erase_seq_rng(uint64_t seq_id) {
        draft_rng_steps.erase(seq_id);
    }

    ~RoundsEngine() {
        invalidate_graphs();
        if (ev_draft_done) { cudaEventDestroy(ev_draft_done); ev_draft_done = nullptr; }
        if (ev_ple_ready) { cudaEventDestroy(ev_ple_ready); ev_ple_ready = nullptr; }
        if (ev_computed) { cudaEventDestroy(ev_computed); ev_computed = nullptr; }
        if (ev_copied) { cudaEventDestroy(ev_copied); ev_copied = nullptr; }
    }

    void invalidate_graphs() {
        for (auto& row : draft_graphs) {
            for (auto& g : row) g.destroy();
        }
        for (auto& row : verify_graphs) {
            for (auto& g : row) g.destroy();
        }
        for (auto& row : stochastic_draft_graphs) {
            for (auto& sp : row) {
                for (auto& g : sp) g.destroy();
            }
        }
        for (auto& row : stochastic_verify_graphs) {
            for (auto& sp : row) {
                for (auto& g : sp) g.destroy();
            }
        }
        batch_graphs.clear();
    }

    template <typename State>
    void finalize(State& st, qwen4::Engine& q4, Engine& mtp) {
        const size_t H = q4.model_cfg.hidden_size;
        const size_t HC = q4.cfg.hc_count;
        const size_t HC_H = HC * H;
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);

#if CUDART_VERSION >= 12080
        wide_suffix = wide_suffix && ngram_size >= 24 && q4.attn_tc_prefill_ok &&
            q4.model_cfg.max_seq_len >= MAX_ROUND_VERIFY && st.total_kv_slots >= MAX_ROUND_VERIFY &&
            H == 2048 && HC == 4 && q4.cfg.hc_lowrank == 256 &&
            q4.cfg.num_experts_per_tok == 8 && q4.cfg.moe_intermediate_size == 512 &&
            q4.cfg.num_experts == 256 && !st.qwen4_offload && st.lm_head.quantized.size() == 1;
        if (wide_suffix) {
            for (const auto& ly : q4.layers) {
                if (!qwen4::wide_experts_supported(ly.direct.gate, ly.direct.up, ly.direct.down)) {
                    wide_suffix = false;
                    break;
                }
            }
        }
#endif
        const uint32_t rows = wide_suffix ? MAX_ROUND_VERIFY : MAX_ROUND_DRAFTS + 1;

        d_meta.ensure(sizeof(RoundMetaPod));
        h_block_table.ensure(static_cast<size_t>(st.graph_max_blocks) * sizeof(int32_t));
        d_block_table.ensure(static_cast<size_t>(st.graph_max_blocks) * sizeof(int32_t));
        d_result.ensure((rows + 2) * sizeof(uint32_t));
        h_result.ensure((rows + 2) * sizeof(uint32_t));
        d_carry_src.ensure(sizeof(int32_t));

        if (ngdn > 0) {
            h_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            h_gdn_conv_ptrs.ensure(ngdn * sizeof(fp16*));
            d_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            d_gdn_conv_ptrs.ensure(ngdn * sizeof(fp16*));
        }

        if (q4.has_ple) {
            h_drafts.ensure((rows - 1) * sizeof(uint32_t));
            size_t ple_bytes = rows * q4.ngram.num_heads * q4.ngram.row_words * sizeof(uint16_t);
            h_ple_packed.ensure(ple_bytes);
            d_ple_packed.ensure(ple_bytes);
        }

        if (q4.uses_d256_gqa8()) {
            const int heads = static_cast<int>(q4.model_cfg.num_attention_heads);
            const size_t parts = q4.attn_d256_partitions(1, heads / 8);
            if (st.exl_scratch.partial.ensure(rows * parts * heads * sizeof(qwen4::Partial256))) {
                q4.invalidate_decode();
            }
        }

        // Pre-allocate scratchpads so round capture pointers are stable from the first round.
        qwen4::VerifyCapture reserve;
        reserve.max_k = rows;
        q4.ensure_scratchpads(st, 64, rows, 1, static_cast<size_t>(st.graph_max_blocks), &reserve);
        if (q4.mtp_target_hidden.ensure(rows * HC_H * sizeof(fp16))) {
            q4.invalidate_decode();
        }
        mtp.ensure_scratchpads(st, q4, rows, rows, 1, static_cast<size_t>(st.graph_max_blocks));
        bool mtp_moved = false;
        mtp_moved |= mtp.out_hidden[0].ensure(HC_H * sizeof(fp16));
        mtp_moved |= mtp.out_hidden[1].ensure(HC_H * sizeof(fp16));
        mtp_moved |= mtp.d_draft_tokens.ensure((rows - 1) * sizeof(uint32_t));
        if (mtp_moved) ++mtp.buf_gen;

        check_cuda(cudaEventCreateWithFlags(&ev_draft_done, cudaEventDisableTiming), "create round draft event");
        check_cuda(cudaEventCreateWithFlags(&ev_ple_ready, cudaEventDisableTiming), "create round ple event");
        check_cuda(cudaEventCreateWithFlags(&ev_computed, cudaEventDisableTiming), "create round computed event");
        check_cuda(cudaEventCreateWithFlags(&ev_copied, cudaEventDisableTiming), "create round copied event");

        refresh_gdn_ptrs(q4, st.stream);
        draft_head.finalize(st, static_cast<int>(rows), std::max(1, q4.pool_capacity));
        if (require_subset_head && !draft_head.enabled) {
            throw std::runtime_error("--mtp-vocab-blocks requires a compatible 6-bit mul1 output head");
        }
        progress.resize(static_cast<size_t>(std::max(1, q4.pool_capacity)));
#if CUDART_VERSION >= 12080
        if (ngram_size > 0) {
            const size_t hist_bytes = static_cast<size_t>(st.total_kv_slots) * sizeof(uint32_t);
            d_history.ensure(hist_bytes);
            check_cuda(cudaMemsetAsync(d_history.ptr, 0, hist_bytes, st.stream), "zero qwen4 ngram history");
        }
#endif
        captured_q4_gen = q4.graph_gen;
        captured_mtp_gen = mtp.buf_gen;
        captured_head_gen = draft_head.buf_gen;
        captured_penalty_gen = st.penalty_state.buf_gen;
        captured_sample_ws_gen = st.sample_ws_gen;
        captured_batch_ws_gen = batch_ws.buf_gen;
        const char* disable_env = std::getenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
        disable_batch_graph = (disable_env && disable_env[0] != '\0' && disable_env[0] != '0');
        check_cuda(cudaStreamSynchronize(st.stream), "finalize qwen4 mtp rounds");
        initialized = true;
    }

    void refresh_gdn_ptrs(const qwen4::Engine& q4, cudaStream_t stream) {
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);
        if (ngdn == 0) return;
        auto** rec_ptrs = h_gdn_rec_ptrs.as<float*>();
        auto** conv_ptrs = h_gdn_conv_ptrs.as<fp16*>();
        for (size_t g = 0; g < ngdn; ++g) {
            rec_ptrs[g] = q4.gdn_rec_states[g].as<float>();
            conv_ptrs[g] = q4.gdn_conv_states[g].as<fp16>();
        }
        check_cuda(cudaMemcpyAsync(d_gdn_rec_ptrs.ptr, h_gdn_rec_ptrs.ptr, ngdn * sizeof(float*),
                                   cudaMemcpyHostToDevice, stream), "upload round gdn rec ptrs");
        check_cuda(cudaMemcpyAsync(d_gdn_conv_ptrs.ptr, h_gdn_conv_ptrs.ptr, ngdn * sizeof(fp16*),
                                   cudaMemcpyHostToDevice, stream), "upload round gdn conv ptrs");
    }

    template <typename State>
    void warm_cublas_plans(State& st, const qwen4::Engine& q4, int W) {
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count) * H;
        const int RANK = static_cast<int>(q4.cfg.hc_lowrank);
        const int K = W + 1;
        for (int m : {1, W, K}) {
            (void)st.get_or_create_plan(m, RANK, HC_H, false);
            (void)st.get_or_create_plan(m, HC_H, RANK, false);
        }
        if (q4.has_ple) {
            const int ple_dim = static_cast<int>(q4.cfg.ple_embed_dim);
            (void)st.get_or_create_plan(1, HC_H, ple_dim, false);
            (void)st.get_or_create_plan(1, H, ple_dim, false);
        }
    }

    template <typename State>
    void warm_cublas_plans_batch(State& st, const qwen4::Engine& q4, int B, int W) {
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count) * H;
        const int RANK = static_cast<int>(q4.cfg.hc_lowrank);
        const int E = static_cast<int>(q4.cfg.num_experts);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        for (int m : {B, B * W, B * (W + 1)}) {
            (void)st.get_or_create_plan(m, RANK, HC_H, false);
            (void)st.get_or_create_plan(m, HC_H, RANK, false);
        }
        if (q4.has_ple) {
            const int ple_dim = static_cast<int>(q4.cfg.ple_embed_dim);
            (void)st.get_or_create_plan(1, HC_H, ple_dim, false);
            (void)st.get_or_create_plan(1, H, ple_dim, false);
        }
        if (B >= 8 && (H & 7) == 0 && (E & 7) == 0) {
            (void)dense_plan(st.gemm_cache, st.lt_handle, st.WORKSPACE_BYTES, CUDA_R_16F,
                             {B, E, H, false, GemmKey::FloatOutput});
        }
        if (st.lm_head.dense) {
            (void)st.get_or_create_plan(B, V, H, false);
            (void)st.get_or_create_plan(B * (W + 1), V, H, false);
        }
    }

    static StepMetadata make_draft_meta(RoundMetaPod* pod, int32_t* bt, uint32_t k) {
        StepMetadata m{};
        m.sampling = &pod->draft_sampling[k];
        m.tokens = &pod->draft_tokens[k];
        m.positions = &pod->verify_positions[k];
        m.slots = &pod->verify_slots[k];
        m.contexts = &pod->draft_contexts[k];
        m.starts = pod->draft_starts;
        m.indices = pod->draft_indices;
        m.tables = bt;
        return m;
    }

    static StepMetadata make_verify_meta(RoundMetaPod* pod, int32_t* bt) {
        StepMetadata m{};
        m.sampling = pod->verify_sampling;
        m.tokens = pod->verify_tokens;
        m.positions = pod->verify_positions;
        m.slots = pod->verify_slots;
        m.contexts = pod->verify_contexts;
        m.starts = pod->verify_starts;
        m.indices = pod->verify_indices;
        m.tables = bt;
        return m;
    }

    static StepMetadata make_refill_meta(RoundMetaPod* pod, int32_t* bt) {
        StepMetadata m{};
        m.sampling = nullptr;
        m.tokens = pod->verify_tokens + 1;
        m.positions = pod->verify_positions + 1;
        m.slots = pod->verify_slots + 1;
        m.contexts = pod->verify_contexts;
        m.starts = pod->refill_starts;
        m.indices = nullptr;
        m.tables = bt;
        return m;
    }

    // Validates submit_step invariants in rounds mode BEFORE target execution mutates state.
    // Supports 1-step async overlap of ordinary submit_step calls (including prev_sample_slots)
    // and vision sequences (both prefill with image slices and subsequent pure-text decode).
    void validate_submit_step(
        const qwen4::Engine& q4,
        const Engine& mtp,
        const uint32_t* positions_ptr,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr, size_t num_seqs,
        const std::vector<uint8_t>& vision_seqs
    ) const {
        if (!initialized) throw std::runtime_error("Qwen4 MTP rounds engine is not finalized");
        if (mtp.poisoned) throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        if (pending) {
            throw std::runtime_error("cannot call submit_step while a speculative round is pending");
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            uint32_t start_kv_pos = context_lens_ptr[s] - q_len;
            const bool is_vis = (!vision_seqs.empty() && vision_seqs[s]) || q4.seq_has_vision(seq_ids_ptr[s]);
            if (!is_vis) {
                uint32_t start_pos = positions_ptr[qs];
                for (uint32_t i = qs; i < qe; ++i) {
                    if (positions_ptr[i] != start_pos + (i - qs)) {
                        throw std::runtime_error("submit_step in MTP rounds mode requires contiguous token positions");
                    }
                }
                if (context_lens_ptr[s] != start_pos + q_len) {
                    throw std::runtime_error("submit_step in MTP rounds mode requires context_len == start_pos + q_len");
                }
            }
            if (start_kv_pos > 0) {
                int slot = q4.find_seq_slot(seq_ids_ptr[s]);
                if (slot < 0 || static_cast<size_t>(slot) >= mtp.carry_valid.size() || !mtp.carry_valid[slot]) {
                    throw std::runtime_error("submit_step in MTP rounds mode received unprimed sequence at position > 0");
                }
                if (static_cast<size_t>(slot) >= progress.size() || progress[slot].length != start_kv_pos) {
                    throw std::runtime_error("submit_step in MTP rounds mode position does not match committed length");
                }
            }
        }
    }

    // Primes MTP KV cache, carry_hidden, n-gram history (marking image slots as INVALID_TOKEN),
    // and draft-head prompt mask for ALL sequences (both text and vision) with zero host stall.
    template <typename State>
    void auto_prime_after_step(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        uint32_t slot_idx,
        const uint32_t* token_ids_ptr, size_t T,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        const uint32_t* prev_tokens_dev,
        const uint32_t* positions_ptr,
        const int32_t* slot_mapping_ptr,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr, size_t num_seqs,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const StepMetadata& target,
        const PerfuseCudaVisionSlice* vision_ptr, size_t vision_len,
        const vision::Batch* media
    ) {
        draft_head.ensure_capacity(q4.pool_capacity, st.stream);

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
                                       cudaMemcpyHostToDevice, st.stream), "upload vision skip mask");
            skip_mask_dev = d_step_skip_mask[bslot].as<uint8_t>();
        }

        std::vector<int32_t> hidden_indices(T);
        std::vector<int32_t> next_carry(num_seqs);
        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            uint32_t start_kv_pos = context_lens_ptr[s] - q_len;
            const int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (slot < 0) throw std::runtime_error("missing Qwen4 sequence for MTP priming");

            draft_head.record_prefill_tokens(
                target.tokens, slot, qs, qe, start_kv_pos == 0, st.stream, prev_tokens_dev, skip_mask_dev);
#if CUDART_VERSION >= 12080
            if (ngram_size > 0) {
                qwen4_ngram::record_step_history_kernel<<<(q_len + 255) / 256, 256, 0, st.stream>>>(
                    target.tokens + qs, target.slots + qs, static_cast<int>(q_len),
                    d_history.as<uint32_t>(), prev_tokens_dev,
                    skip_mask_dev ? (skip_mask_dev + qs) : nullptr);
                check_cuda(cudaGetLastError(), "qwen4_ngram::record_step_history_kernel");
            }
#endif
            hidden_indices[qs] = (start_kv_pos == 0) ? -2 : -1;
            for (uint32_t i = qs + 1; i < qe; ++i) {
                hidden_indices[i] = static_cast<int32_t>(i - 1);
            }
            next_carry[s] = static_cast<int32_t>(qe - 1);
        }

        mtp.sync_from_target_step(
            st, q4, slot_idx,
            token_ids_ptr, T,
            prev_sample_slots_ptr, prev_sample_slots_len,
            prev_tokens_dev,
            hidden_indices.data(),
            positions_ptr,
            slot_mapping_ptr,
            query_starts_ptr,
            context_lens_ptr,
            seq_ids_ptr, num_seqs,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            next_carry.data(),
            (media && media->count > 0) ? media : nullptr
        );

        if (progress.size() < static_cast<size_t>(q4.pool_capacity)) {
            progress.resize(static_cast<size_t>(q4.pool_capacity));
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (slot >= 0) {
                progress[slot] = {context_lens_ptr[s], 0, 0};
            }
        }
    }

    // B == 1 Pure CUDA Graph Fast Path (both greedy T <= 0 and lossless stochastic T > 0,
    // supporting both text-only and post-vision pure-text decode via separate kv/rope positions).
    template <typename State>
    uint32_t submit_single_fast_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        bool any_step_pending,
        uint64_t seq_id,
        uint32_t anchor,
        uint32_t kv_position,
        uint32_t rope_position,
        const int32_t* blocks,
        size_t blocks_len,
        uint32_t drafts,
        const PerfuseCudaSamplingParams& sampling,
        bool& mutated_gpu,
        int& mutated_seq_slot
    ) {
        if (!initialized || !mtp.initialized) {
            throw std::runtime_error("Qwen4 MTP rounds engine is not finalized");
        }
        if (mtp.poisoned) {
            throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        }
        if (pending || any_step_pending) {
            throw std::runtime_error("cannot start speculative round while another step or round is pending");
        }
        const bool wide = wide_suffix && drafts == MAX_ROUND_VERIFY - 1;
        if (drafts == 0 || (drafts > MAX_ROUND_DRAFTS && !wide)) {
            throw std::runtime_error("submit_mtp_round invalid draft width");
        }
        if (anchor >= q4.model_cfg.vocab_size) {
            throw std::runtime_error("submit_mtp_round anchor token id out of range");
        }
        if (kv_position == 0) {
            throw std::runtime_error("submit_mtp_round requires position >= 1 (prefill first)");
        }
        if (static_cast<uint64_t>(rope_position) + drafts >= q4.model_cfg.max_seq_len) {
            throw std::runtime_error("submit_mtp_round rotary position + drafts exceeds max_seq_len");
        }
        const int seq_slot = q4.find_seq_slot(seq_id);
        if (seq_slot < 0) {
            throw std::runtime_error("submit_mtp_round unknown sequence id");
        }
        if (static_cast<size_t>(seq_slot) >= mtp.carry_valid.size() || !mtp.carry_valid[seq_slot]) {
            throw std::runtime_error("submit_mtp_round sequence lacks initialized MTP carry_hidden");
        }
        if (static_cast<size_t>(seq_slot) >= progress.size() || progress[seq_slot].length != kv_position) {
            throw std::runtime_error("submit_mtp_round position does not match sequence committed length");
        }
        if (wide && (!progress[seq_slot].period || progress[seq_slot].anchor != anchor)) {
            throw std::runtime_error("wide suffix requires a matching anchor and history");
        }
        const uint32_t K = drafts + 1;
        const uint64_t end_ctx = static_cast<uint64_t>(kv_position) + K;
        if (end_ctx > q4.model_cfg.max_seq_len || end_ctx > static_cast<uint64_t>(st.total_kv_slots)) {
            throw std::runtime_error("submit_mtp_round position + drafts + 1 exceeds context or KV limit");
        }
        const uint32_t needed_blocks = static_cast<uint32_t>((end_ctx + st.block_size - 1) / st.block_size);
        if (!blocks || blocks_len < needed_blocks || blocks_len > INT_MAX) {
            throw std::runtime_error("submit_mtp_round block table too small or null");
        }
        auto* staged = h_block_table.as<int32_t>();
        const uint32_t common = std::min(uploaded_blocks, needed_blocks);
        const size_t first = std::mismatch(blocks, blocks + common, staged).first - blocks;
        for (size_t b = first; b < blocks_len; ++b) {
            if (blocks[b] < 0 || static_cast<uint32_t>(blocks[b]) >= st.num_kv_blocks) {
                throw std::runtime_error("submit_mtp_round invalid physical block id");
            }
        }

        // All argument validations passed; from here on any failure must clean up GPU streams/state.
        st.validate_sampling_params(sampling);
        mutated_gpu = true;
        mutated_seq_slot = seq_slot;

        const bool stochastic = sampling.temperature > 0.0f;
        const bool pen_active = (sampling.presence_penalty != 0.0f ||
                                 sampling.frequency_penalty != 0.0f ||
                                 sampling.repetition_penalty != 1.0f);
        const bool use_logits_draft = stochastic || (pen_active && !wide);
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const int NV = static_cast<int>(q4.cfg.linear_num_value_heads);
        const int NK = static_cast<int>(q4.cfg.linear_num_key_heads);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const bool sparse = q4.qsa_active && end_ctx > static_cast<uint64_t>(q4.qsa_sparse_threshold);

        // Ensure all shared buffers exist and sync graph generation before capture/launch.
        mtp.wait_staging();
        mtp.ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        draft_head.ensure_capacity(q4.pool_capacity, st.stream);
        st.penalty_state.ensure_capacity(q4.pool_capacity, st.stream);
        const SamplingWorkspaceView p_ws = st.ensure_sampling_workspace(static_cast<int>(K));
        const SamplingWorkspaceView q_ws = st.ensure_draft_sampling_workspace(static_cast<int>(std::max(1u, drafts)));
        qwen4::VerifyCapture vc;
        vc.max_k = static_cast<int>(K);
        q4.ensure_scratchpads(st, K, K, 1, static_cast<size_t>(st.graph_max_blocks), &vc);
        if (q4.mtp_target_hidden.ensure(static_cast<size_t>(K) * HC_H * sizeof(fp16))) {
            q4.invalidate_decode();
        }
        mtp.ensure_scratchpads(st, q4, K, K, 1, static_cast<size_t>(st.graph_max_blocks));
        bool mtp_moved = false;
        mtp_moved |= mtp.out_hidden[0].ensure(static_cast<size_t>(HC_H) * sizeof(fp16));
        mtp_moved |= mtp.out_hidden[1].ensure(static_cast<size_t>(HC_H) * sizeof(fp16));
        mtp_moved |= mtp.d_draft_tokens.ensure(drafts * sizeof(uint32_t));
        if (use_logits_draft && !wide) {
            mtp_moved |= d_single_draft_logits.ensure(static_cast<size_t>(MAX_ROUND_DRAFTS) * V * sizeof(fp16));
        }
        if (stochastic) {
            mtp_moved |= d_single_row_tokens.ensure(static_cast<size_t>(MAX_ROUND_VERIFY) * sizeof(uint32_t));
            mtp_moved |= d_single_row_accepted.ensure(static_cast<size_t>(MAX_ROUND_VERIFY) * sizeof(uint8_t));
        }
        if (mtp_moved) ++mtp.buf_gen;

        if (captured_q4_gen != q4.graph_gen || captured_mtp_gen != mtp.buf_gen ||
            captured_head_gen != draft_head.buf_gen ||
            captured_penalty_gen != st.penalty_state.buf_gen ||
            captured_sample_ws_gen != st.sample_ws_gen) {
            invalidate_graphs();
            refresh_gdn_ptrs(q4, st.stream);
            captured_q4_gen = q4.graph_gen;
            captured_mtp_gen = mtp.buf_gen;
            captured_head_gen = draft_head.buf_gen;
            captured_penalty_gen = st.penalty_state.buf_gen;
            captured_sample_ws_gen = st.sample_ws_gen;
        }

        auto* d_bt = d_block_table.as<int32_t>();
        if (first < needed_blocks) {
            const size_t bytes = (needed_blocks - first) * sizeof(int32_t);
            uploaded_blocks = 0;
            std::memcpy(staged + first, blocks + first, bytes);
            check_cuda(cudaMemcpyAsync(d_bt + first, staged + first, bytes, cudaMemcpyHostToDevice, st.stream),
                       "upload round block_table");
            uploaded_blocks = needed_blocks;
        }

        GpuSamplingParams v_base{0ULL, 0ULL, 0.0f, 1.0f, 0U,
                                 sampling.presence_penalty, sampling.frequency_penalty, sampling.repetition_penalty};
        GpuSamplingParams d_base{0ULL, 0ULL, 0.0f, 1.0f, 0U,
                                 sampling.presence_penalty, sampling.frequency_penalty, sampling.repetition_penalty};
        bool seeded_stochastic = false;
        uint64_t rng_step_base = 0;
        if (stochastic) {
            uint64_t seed = sampling.seed ? static_cast<uint64_t>(sampling.seed) : st.random_seed;
            if (sampling.seed != 0) {
                seeded_stochastic = true;
                rng_step_base = st.sample_steps[seq_id];
            } else {
                rng_step_base = st.unseeded_step;
                st.unseeded_step += K;
            }
            uint64_t draft_step = 0;
            if (sampling.seed != 0) {
                draft_step = draft_rng_steps[seq_id];
                draft_rng_steps[seq_id] = draft_step + drafts;
            } else {
                draft_step = unseeded_draft_step;
                unseeded_draft_step += drafts;
            }
            v_base = {seed, rng_step_base, sampling.temperature, sampling.top_p, sampling.top_k,
                      sampling.presence_penalty, sampling.frequency_penalty, sampling.repetition_penalty};
            d_base = {seed ^ qwen4_spec::DRAFT_SEED_SALT, draft_step,
                      sampling.temperature, sampling.top_p, sampling.top_k,
                      sampling.presence_penalty, sampling.frequency_penalty, sampling.repetition_penalty};
        }

        auto* d_pod = d_meta.as<RoundMetaPod>();
        prepare_round_kernel<<<1, MAX_ROUND_VERIFY, 0, st.stream>>>(
            d_pod, d_bt, st.block_size, seq_slot, kv_position, rope_position,
            anchor, drafts, progress[seq_slot].period, v_base, d_base);
        check_cuda(cudaGetLastError(), "prepare_round_kernel");

        // Keep QSA rotary position cache fresh for newly drafted pools on vision-enabled models.
        if (q4.qsa_pos_cache.ptr) {
            qwen4_kv::qsa_record_positions_kernel<<<1, MAX_ROUND_VERIFY, 0, st.stream>>>(
                q4.qsa_pos_cache.as<qwen4_kv::QsaRopePos>(), d_pod->verify_slots,
                d_pod->verify_positions, nullptr, static_cast<int>(K),
                static_cast<int>(q4.cfg.indexer_compress_ratio));
            check_cuda(cudaGetLastError(), "qsa_record_positions_kernel(round)");
        }

        const int w_idx = wide ? MAX_ROUND_DRAFTS : drafts - 1;
        // For T > 0 or penalized greedy, use lossless subset draft_head once seq_ready is populated;
        // fall back to full vocab on round 0. Unpenalized greedy keeps its zero-logits fused-argmax fast path.
        const bool use_subset_draft = use_logits_draft && !wide && draft_head.enabled &&
            static_cast<size_t>(seq_slot) < draft_head.seq_ready.size() && draft_head.seq_ready[seq_slot] != 0;

        // 1. Draft graph: try history lookup before running the autoregressive MTP draft graph.
        if (!use_logits_draft && draft_head.enabled && !draft_head.seq_ready[seq_slot]) {
            draft_head.select_blocks(nullptr, d_pod->seq_slot, 0, st.stream);
        }
        GraphEntry& dgraph = use_logits_draft
            ? stochastic_draft_graphs[w_idx][sparse ? 1 : 0][use_subset_draft ? 1 : 0]
            : draft_graphs[w_idx][sparse ? 1 : 0];
        if (!dgraph.exec) {
            warm_cublas_plans(st, q4, static_cast<int>(drafts));
            DraftHeadView head_view = draft_head.make_view(d_pod->seq_slot);
            const size_t draft_logit_stride = use_subset_draft
                ? static_cast<size_t>(draft_head.active_blocks * 128)
                : static_cast<size_t>(V);
            auto record_mtp_draft = [&] {
                for (uint32_t k = 0; k < drafts; ++k) {
                    StepMetadata dm = make_draft_meta(d_pod, d_bt, k);
                    const uint32_t* prev_toks = (k == 0)
                        ? nullptr
                        : (mtp.d_draft_tokens.as<uint32_t>() + (k - 1));
                    const int32_t* hsrc_dev = (k == 0) ? d_pod->draft_hidden_src : nullptr;
                    const fp16* direct_in = (k == 0) ? nullptr : mtp.out_hidden[(k - 1) & 1].as<fp16>();
                    fp16* next_out = (k + 1 < drafts) ? mtp.out_hidden[k & 1].as<fp16>() : nullptr;
                    uint32_t* step_out = mtp.d_draft_tokens.as<uint32_t>() + k;
                    fp16* save_logits = use_logits_draft
                        ? (d_single_draft_logits.as<fp16>() + static_cast<size_t>(k) * draft_logit_stride)
                        : nullptr;
                    Engine::DraftPenaltyArgs pen_args{};
                    pen_args.gen_counts_pool = st.penalty_state.gen_counts.template as<uint32_t>();
                    pen_args.prompt_seen_pool = st.penalty_state.prompt_seen.template as<uint32_t>();
                    pen_args.row_seq_slots = d_pod->seq_slot;
                    pen_args.inline_tokens = (k > 0) ? mtp.d_draft_tokens.as<uint32_t>() : nullptr;
                    pen_args.mask_words = st.penalty_state.mask_words;
                    pen_args.single_seq_slot = true;
                    pen_args.single_inline_count = static_cast<int>(k);
                    pen_args.inline_stride = 1;
                    const DraftHeadView* use_head = (!use_logits_draft || use_subset_draft) ? &head_view : nullptr;
                    mtp.run_layer_forward_explicit(
                        st, q4, dm, d_pod->seq_slot, 1, 1, st.graph_max_blocks, sparse, 1,
                        prev_toks, hsrc_dev, direct_in, next_out, 1, step_out,
                        use_head, nullptr, nullptr, save_logits,
                        use_logits_draft ? &q_ws : nullptr,
                        use_logits_draft ? &pen_args : nullptr);
                }
            };
#if CUDART_VERSION >= 12080
            auto propose = [&](cudaGraphConditionalHandle handle) {
                qwen4_ngram::propose_kernel<<<1, wide ? 32 : 512, 0, st.stream>>>(
                    handle, d_history.as<uint32_t>(), d_bt, d_pod->verify_slots, d_pod->verify_tokens,
                    &d_pod->kv_position, mtp.d_draft_tokens.as<uint32_t>(),
                    static_cast<int>(st.block_size), static_cast<int>(drafts), ngram_size, ngram_window,
                    wide ? &d_pod->period : nullptr, d_pod->used_suffix);
                check_cuda(cudaGetLastError(), "qwen4_ngram::propose_kernel");
            };
            auto record_anchor = [&] {
                StepMetadata dm0 = make_draft_meta(d_pod, d_bt, 0);
                mtp.run_layer_forward_explicit(
                    st, q4, dm0, d_pod->seq_slot, 1, 1, st.graph_max_blocks, false, 1,
                    nullptr, d_pod->draft_hidden_src, nullptr, nullptr, 0, nullptr);
            };
            if (wide) {
                dgraph = GraphEntry::capture(st.stream, [&] {
                    propose({});
                    record_anchor();
                });
            } else if (ngram_size > 0) {
                GraphEntry entry;
                auto branch = speculative::capture_branch(st.stream, entry.graph, 2, propose);
                speculative::capture(st.stream, branch.arms[0], record_mtp_draft);
                speculative::capture(st.stream, branch.arms[1], record_anchor);
                check_cuda(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0),
                           "instantiate mtp round draft graph");
                dgraph = std::move(entry);
            } else
#endif
            {
                dgraph = GraphEntry::capture(st.stream, record_mtp_draft);
            }
        }
        check_cuda(cudaGraphLaunch(dgraph.exec, st.stream), "launch mtp round draft graph");
        check_cuda(cudaEventRecord(ev_draft_done, st.stream), "record round draft done");

        // 2. Async PLE host gather on ple_stream (overlapped with target layer 0).
        if (q4.has_ple) {
            const size_t ple_bytes = static_cast<size_t>(K) * q4.ngram.num_heads * q4.ngram.row_words * sizeof(uint16_t);
            ple_work.ngram = &q4.ngram;
            ple_work.ple_hists = &q4.ple_hist_pool;
            ple_work.h_drafts = h_drafts.as<uint32_t>();
            ple_work.dst_packed = h_ple_packed.as<uint16_t>();
            ple_work.dst_bytes = ple_bytes;
            ple_work.seq_slot = seq_slot;
            ple_work.anchor = anchor;
            ple_work.drafts = drafts;
            ple_work.failed = false;

            check_cuda(cudaStreamWaitEvent(q4.ple_stream, ev_draft_done, 0), "ple wait round draft");
            check_cuda(cudaMemcpyAsync(h_drafts.ptr, mtp.d_draft_tokens.ptr,
                                       static_cast<size_t>(drafts) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, q4.ple_stream), "download round drafts for ple");
            check_cuda(cudaLaunchHostFunc(q4.ple_stream, ple_round_gather_cb, &ple_work), "launch round ple gather");
            check_cuda(cudaMemcpyAsync(d_ple_packed.ptr, h_ple_packed.ptr, ple_bytes,
                                       cudaMemcpyHostToDevice, q4.ple_stream), "upload round ple packed");
            check_cuda(cudaEventRecord(ev_ple_ready, q4.ple_stream), "record round ple ready");
        }

        // 3. Target verify + accept (greedy or GPU lossless rejection) + exact state commit.
        GraphEntry& vgraph = stochastic
            ? stochastic_verify_graphs[w_idx][sparse ? 1 : 0][use_subset_draft ? 1 : 0]
            : verify_graphs[w_idx][sparse ? 1 : 0];
        if (!vgraph.exec) {
            warm_cublas_plans(st, q4, static_cast<int>(drafts));
            vc.draft_tokens = mtp.d_draft_tokens.as<uint32_t>();
            vc.ple_packed = q4.has_ple ? d_ple_packed.as<uint16_t>() : nullptr;
            vc.ple_ready_event = ev_ple_ready;
            vc.seq_slots = d_pod->seq_slot;
            vc.seq_resets = d_pod->seq_reset;
            vc.meta = make_verify_meta(d_pod, d_bt);

            StepMetadata rm = make_refill_meta(d_pod, d_bt);
            const int gdn_conv_state_len = static_cast<int>(q4.cfg.linear_conv_kernel_dim - 1);

            vgraph = GraphEntry::capture(st.stream, [&] {
                // Target verification forward (K tokens, does not mutate GDN/conv/PLE states in place).
                q4.launch(st, 0, static_cast<int>(K), 1, st.graph_max_blocks, static_cast<int>(K),
                          sparse, K, true, &vc);

                // Apply GPU-resident penalties in-place on target logits (zero-op when penalties are default).
                // Row r (0 <= r <= W) sees committed gen_counts plus inline drafts[0..r-1].
                apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, K), 256, 0, st.stream>>>(
                    st.logits_buf.template as<fp16>(),
                    d_pod->verify_sampling,
                    st.penalty_state.gen_counts.template as<uint32_t>(),
                    st.penalty_state.prompt_seen.template as<uint32_t>(),
                    d_pod->seq_slot,
                    mtp.d_draft_tokens.as<uint32_t>(),
                    nullptr, nullptr, nullptr,
                    static_cast<int>(K), V, V, st.penalty_state.mask_words,
                    true, -1, 1, 0);
                check_cuda(cudaGetLastError(), "apply_penalties_kernel(single_verify)");

                if (stochastic) {
                    if (draft_head.enabled) {
                        draft_head.extract_block_max(st.logits_buf.template as<fp16>(), static_cast<int>(K), st.stream);
                    }
                    check_cuda(launch_speculative_verify<fp16>(
                        st.stream,
                        st.logits_buf.template as<fp16>(),
                        d_pod->verify_sampling,
                        d_pod->verify_row_desc,
                        mtp.d_draft_tokens.as<uint32_t>(),
                        wide ? nullptr : d_single_draft_logits.as<fp16>(),
                        d_pod->draft_sampling,
                        d_pod->used_suffix,
                        d_single_row_tokens.as<uint32_t>(),
                        d_single_row_accepted.as<uint8_t>(),
                        static_cast<int>(K), V,
                        wide ? 0 : static_cast<int>(drafts),
                        &p_ws, &q_ws,
                        use_subset_draft ? draft_head.seq_active_blocks.as<uint16_t>() : nullptr,
                        use_subset_draft ? d_pod->seq_slot : nullptr,
                        use_subset_draft ? draft_head.active_blocks : 0),
                        "launch_speculative_verify(single)");

                    const StopTokenSet stop_eos = st.effective_stop_eos(q4);
                    speculative_accept_batch_kernel<<<1, 1, 0, st.stream>>>(
                        d_single_row_tokens.as<uint32_t>(),
                        d_single_row_accepted.as<uint8_t>(),
                        d_pod->verify_starts,
                        nullptr, nullptr,
                        d_carry_src.as<int32_t>(),
                        d_result.as<uint32_t>(),
                        stop_eos);
                    check_cuda(cudaGetLastError(), "speculative_accept_batch_kernel(single)");

                    if (draft_head.enabled) {
                        draft_head.select_blocks(d_result.as<uint32_t>(), d_pod->seq_slot, K, st.stream);
                    }
                } else {
                    draft_head.launch_verify(st.logits_buf.template as<fp16>(), vc.meta.sampling,
                                             st.out_tokens_dev.template as<uint32_t>(), K, st.stream);

                    const StopTokenSet stop_eos = st.effective_stop_eos(q4);
                    mtp_verify_accept_kernel<<<1, 1, 0, st.stream>>>(
                        st.out_tokens_dev.template as<uint32_t>(),
                        mtp.d_draft_tokens.as<uint32_t>(),
                        d_result.as<uint32_t>(),
                        d_carry_src.as<int32_t>(),
                        static_cast<int>(drafts),
                        stop_eos);
                    check_cuda(cudaGetLastError(), "mtp_verify_accept_kernel");

                    draft_head.select_blocks(d_result.as<uint32_t>(), d_pod->seq_slot, K, st.stream);
                }

                // Commit ONLY the A confirmed tokens into gen_counts and mark the A KV-entered tokens
                // (anchor + A-1 accepted drafts) into prompt_seen so Exact-End checkpoints stay exact.
                penalty_commit_round_single_kernel<<<1, 1, 0, st.stream>>>(
                    d_result.as<uint32_t>(), d_pod->verify_tokens, d_pod->seq_slot,
                    st.penalty_state.gen_counts.template as<uint32_t>(),
                    st.penalty_state.prompt_seen.template as<uint32_t>(),
                    static_cast<int>(K), V, st.penalty_state.mask_words);
                check_cuda(cudaGetLastError(), "penalty_commit_round_single_kernel");
#if CUDART_VERSION >= 12080
                if (ngram_size > 0) {
                    qwen4_ngram::commit_kernel<<<1, wide_suffix ? 512 : 32, 0, st.stream>>>(
                        d_history.as<uint32_t>(), d_pod->verify_slots, d_result.as<uint32_t>(),
                        d_bt, &d_pod->kv_position, static_cast<int>(st.block_size),
                        wide_suffix ? ngram_size : 0, ngram_window, K,
                        wide_suffix ? static_cast<int>(MAX_ROUND_VERIFY - 1) : 0);
                    check_cuda(cudaGetLastError(), "qwen4_ngram::commit_kernel");
                }
#endif

                if (q4.num_gdn_layers > 0) {
                    gdn_commit_replay_d128_kernel<<<dim3(4, NV, q4.num_gdn_layers), dim3(32, 4), 0, st.stream>>>(
                        vc.saved_gdn_qkv_conv, vc.saved_gdn_beta, vc.saved_gdn_g,
                        d_gdn_rec_ptrs.as<float* const>(), d_pod->seq_slot, d_result.as<uint32_t>(),
                        vc.max_k, NK, NV);
                    check_cuda(cudaGetLastError(), "gdn_commit_replay_d128_kernel");

                    gdn_conv_commit_kernel<<<dim3(q4.num_gdn_layers, (q4.fdim_qkv + 255) / 256), 256, 0, st.stream>>>(
                        vc.saved_gdn_qkv_raw, d_gdn_conv_ptrs.as<fp16* const>(),
                        d_pod->seq_slot, d_result.as<uint32_t>(),
                        vc.max_k, q4.fdim_qkv, gdn_conv_state_len);
                    check_cuda(cudaGetLastError(), "gdn_conv_commit_kernel");
                }

                if (q4.has_ple) {
                    ple_conv_commit_kernel<<<(HC_H + 255) / 256, 256, 0, st.stream>>>(
                        q4.ple_normed_conv.as<fp16>(), q4.ple_conv_state.as<fp16>(),
                        d_pod->seq_slot, d_result.as<uint32_t>(), HC_H, q4.ple_conv_state_len);
                    check_cuda(cudaGetLastError(), "ple_conv_commit_kernel");
                }

                mtp.run_layer_forward_explicit(
                    st, q4, rm, d_pod->seq_slot, static_cast<int>(drafts), 1, st.graph_max_blocks, false, drafts,
                    mtp.d_draft_tokens.as<uint32_t>(), nullptr, q4.mtp_target_hidden.as<fp16>(),
                    nullptr, 0, nullptr);

                mtp_copy_carry_kernel<<<1, 256, 0, st.stream>>>(
                    q4.mtp_target_hidden.as<fp16>(), d_carry_src.as<int32_t>(),
                    d_pod->seq_slot, mtp.carry_hidden.as<fp16>(), HC_H);
                check_cuda(cudaGetLastError(), "mtp_copy_carry_kernel(round)");
            });
        }
        check_cuda(cudaGraphLaunch(vgraph.exec, st.stream), "launch mtp round verify graph");
        if (draft_head.enabled && static_cast<size_t>(seq_slot) < draft_head.seq_ready.size()) {
            draft_head.seq_ready[seq_slot] = 1;
        }

        q4.mtp_target_hidden_rows = static_cast<int>(K);
        if (q4.export_layer_mask != 0) q4.exported_layer_hidden_rows = static_cast<int>(K);
        if (q4.dflash_num_taps > 0) q4.dflash_aux_hidden_rows = static_cast<int>(K);
        st.last_count = 0;

        check_cuda(cudaEventRecord(ev_computed, st.stream), "record round computed");
        check_cuda(cudaStreamWaitEvent(st.copy_stream, ev_computed, 0), "copy_stream wait round");
        check_cuda(cudaMemcpyAsync(h_result.ptr, d_result.ptr,
                                   static_cast<size_t>(K + 1 + wide_suffix) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, st.copy_stream), "download round result");
        check_cuda(cudaEventRecord(ev_copied, st.copy_stream), "record round copied");

        active_slot_id = next_slot_id;
        next_slot_id ^= 1U;
        pending = true;
        pending_general = false;
        pending_seq_id = seq_id;
        pending_seq_slot = seq_slot;
        pending_drafts = drafts;
        pending_anchor = anchor;
        pending_position = kv_position;
        pending_seeded_stochastic = seeded_stochastic;
        pending_rng_step_base = rng_step_base;
        return active_slot_id;
    }

    // Legacy single-sequence greedy entry point (delegates directly to the B == 1 fast path).
    template <typename State>
    uint32_t submit_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        bool any_step_pending,
        uint64_t seq_id,
        uint32_t anchor,
        uint32_t position,
        const int32_t* blocks,
        size_t blocks_len,
        uint32_t drafts,
        bool& mutated_gpu,
        int& mutated_seq_slot
    ) {
        if (q4.seq_has_vision(seq_id)) {
            throw std::runtime_error(
                "legacy submit_mtp_round is not supported with image inputs; "
                "use submit_speculative_round with explicit kv_position and rope_position");
        }
        PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        return submit_single_fast_round(
            st, q4, mtp, any_step_pending, seq_id, anchor, position, position,
            blocks, blocks_len, drafts, greedy, mutated_gpu, mutated_seq_slot);
    }

    // General B >= 1 Speculative Round Entry Point:
    // - Automatically routes eligible B == 1 AUTO rounds to the pure CUDA Graph fast path.
    // - Handles B >= 2 continuous batches, mixed T==0 / T>0 lossless rejection sampling,
    //   post-vision pure-text decode (separate kv_position & rope_position), variable per-seq
    //   draft widths, and external parallel block proposals (DFlash2 hook, up to 32 drafts/seq).
    template <typename State>
    uint32_t submit_speculative_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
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
        if (!initialized || !mtp.initialized) {
            throw std::runtime_error("Qwen4 speculative rounds engine is not finalized");
        }
        if (mtp.poisoned) {
            throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        }
        if (pending || any_step_pending) {
            throw std::runtime_error("cannot start speculative round while another step or round is pending");
        }
        if (!seqs_ptr || num_seqs == 0 || num_seqs > INT_MAX) {
            throw std::runtime_error("submit_speculative_round requires non-empty seqs");
        }

        // Pre-reserve rollback slot list before any GPU mutation so catch handlers never allocate.
        mutated_seq_slots.clear();
        mutated_seq_slots.reserve(num_seqs);

        // Fast-path routing: B == 1 AUTO round hits the pure CUDA Graph path (greedy & stochastic).
        if (num_seqs == 1 && seqs_ptr[0].proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO) {
            const auto& s0 = seqs_ptr[0];
            if (!block_tables_ptr || static_cast<size_t>(s0.block_offset) + s0.block_count > block_tables_len) {
                throw std::runtime_error("submit_speculative_round block_table range out of bounds");
            }
            const bool wide = wide_suffix && s0.drafts == MAX_ROUND_VERIFY - 1;
            if (s0.drafts >= 1 && (s0.drafts <= MAX_ROUND_DRAFTS || wide)) {
                int single_slot = -1;
                try {
                    return submit_single_fast_round(
                        st, q4, mtp, any_step_pending,
                        s0.seq_id, s0.anchor, s0.kv_position, s0.rope_position,
                        block_tables_ptr + s0.block_offset, s0.block_count,
                        s0.drafts, s0.sampling, mutated_gpu, single_slot);
                } catch (...) {
                    if (single_slot >= 0) mutated_seq_slots.push_back(single_slot);
                    throw;
                }
            }
        }

        // General B >= 1 path validation.
        const size_t B = num_seqs;
        std::vector<qwen4_spec::ProposalSeqInfo> infos(B);
        std::vector<int> mtp_order;
        std::vector<int> block_order;
        uint32_t total_rows = 0;
        uint32_t total_drafts = 0;
        uint32_t max_blocks_per_seq = 0;
        uint32_t max_ctx_len = 0;
        uint32_t max_q_len = 0;
        uint32_t max_mtp_drafts = 0;
        bool any_mtp_stochastic = false;
        bool any_mtp_penalties = false;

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
            if (in.drafts == 0 || in.drafts > qwen4_spec::MAX_SPEC_DRAFTS) {
                throw std::runtime_error("submit_speculative_round draft width must be in 1..32");
            }
            if (in.proposer_kind != PERFUSE_CUDA_SPEC_PROPOSER_BLOCK && in.drafts > MAX_ROUND_DRAFTS) {
                throw std::runtime_error("submit_speculative_round MTP/AUTO draft width must be in 1..7");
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
            if (static_cast<size_t>(seq_slot) >= mtp.carry_valid.size() || !mtp.carry_valid[seq_slot]) {
                throw std::runtime_error("submit_speculative_round sequence lacks initialized MTP carry_hidden");
            }
            if (static_cast<size_t>(seq_slot) >= progress.size() || progress[seq_slot].length != in.kv_position) {
                throw std::runtime_error("submit_speculative_round kv_position does not match committed length");
            }
            const uint32_t K = in.drafts + 1;
            const uint64_t end_ctx = static_cast<uint64_t>(in.kv_position) + K;
            if (end_ctx > q4.model_cfg.max_seq_len || end_ctx > static_cast<uint64_t>(st.total_kv_slots)) {
                throw std::runtime_error("submit_speculative_round exceeds max_seq_len or KV pool");
            }
            const uint32_t needed_blocks = static_cast<uint32_t>((end_ctx + st.block_size - 1) / st.block_size);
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
                block_order.push_back(static_cast<int>(s));
            } else {
                mtp_order.push_back(static_cast<int>(s));
                if (in.drafts > max_mtp_drafts) max_mtp_drafts = in.drafts;
                if (in.sampling.temperature > 0.0f) any_mtp_stochastic = true;
                if (in.sampling.presence_penalty != 0.0f ||
                    in.sampling.frequency_penalty != 0.0f ||
                    in.sampling.repetition_penalty != 1.0f) {
                    any_mtp_penalties = true;
                }
            }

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

            total_rows += K;
            total_drafts += in.drafts;
            if (in.block_count > max_blocks_per_seq) max_blocks_per_seq = in.block_count;
            if (static_cast<uint32_t>(end_ctx) > max_ctx_len) max_ctx_len = static_cast<uint32_t>(end_ctx);
            if (K > max_q_len) max_q_len = K;
        }

        // Reuse pending_batch capacity before any GPU mutation; pending is guaranteed false here.
        pending_batch.clear();
        pending_batch.reserve(B);
        std::stable_sort(mtp_order.begin(), mtp_order.end(), [&](int a, int b) {
            return infos[a].drafts > infos[b].drafts;
        });
        std::vector<int32_t> seq_mtp_rank(B, -1);
        for (size_t i = 0; i < mtp_order.size(); ++i) {
            seq_mtp_rank[mtp_order[i]] = static_cast<int32_t>(i);
        }

        // Validation complete; GPU mutation begins.
        mutated_gpu = true;
        for (const auto& info : infos) mutated_seq_slots.push_back(info.seq_slot);
        bool mtp_identity_order = (mtp_order.size() == B);
        if (mtp_identity_order) {
            for (size_t i = 0; i < B; ++i) {
                if (mtp_order[i] != static_cast<int>(i)) { mtp_identity_order = false; break; }
            }
        }
        const bool mtp_separate_tables = !mtp_order.empty() && !mtp_identity_order;

        bool uniform_drafts = true;
        for (size_t s = 1; s < B; ++s) {
            if (infos[s].drafts != infos[0].drafts) { uniform_drafts = false; break; }
        }
        const bool can_use_batch_graph = !disable_batch_graph &&
            B >= 2 && B <= BATCH_GRAPH_MAX_B &&
            uniform_drafts && block_order.empty() && mtp_identity_order &&
            infos[0].drafts >= 1 && infos[0].drafts <= MAX_ROUND_DRAFTS &&
            max_blocks_per_seq <= static_cast<uint32_t>(st.graph_max_blocks);
        const uint32_t bt_stride = can_use_batch_graph
            ? static_cast<uint32_t>(st.graph_max_blocks)
            : max_blocks_per_seq;

        // Assign deterministic Philox RNG bases for stochastic sequences.
        for (size_t s = 0; s < B; ++s) {
            auto& info = infos[s];
            if (info.stochastic) {
                info.rng_seed = info.raw_sampling.seed
                    ? static_cast<uint64_t>(info.raw_sampling.seed)
                    : st.random_seed;
                if (info.raw_sampling.seed != 0) {
                    info.rng_step_base = st.sample_steps[info.seq_id];
                    info.draft_rng_step_base = draft_rng_steps[info.seq_id];
                    draft_rng_steps[info.seq_id] = info.draft_rng_step_base + info.drafts;
                } else {
                    info.rng_step_base = st.unseeded_step;
                    st.unseeded_step += (info.drafts + 1);
                    info.draft_rng_step_base = unseeded_draft_step;
                    unseeded_draft_step += info.drafts;
                }
            }
        }

        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const int NV = static_cast<int>(q4.cfg.linear_num_value_heads);
        const int NK = static_cast<int>(q4.cfg.linear_num_key_heads);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const bool sparse = q4.qsa_active && max_ctx_len > static_cast<uint32_t>(q4.qsa_sparse_threshold);

        mtp.wait_staging();
        mtp.ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        draft_head.ensure_capacity(q4.pool_capacity, st.stream);
        draft_head.ensure_rows(static_cast<int>(total_rows));
        st.penalty_state.ensure_capacity(q4.pool_capacity, st.stream);

        // Engage compact subset draft_head iff enabled and every MTP sequence has warmed scores.
        // Any cold first-round sequence falls back to full vocab V for this round and populates
        // draft_head scores after verify so subsequent rounds hit compact subset S.
        bool use_subset_batch = draft_head.enabled && !mtp_order.empty();
        if (use_subset_batch) {
            for (int s_idx : mtp_order) {
                const int slot = infos[s_idx].seq_slot;
                if (static_cast<size_t>(slot) >= draft_head.seq_ready.size() || draft_head.seq_ready[slot] == 0) {
                    use_subset_batch = false;
                    break;
                }
            }
        }

        const SamplingWorkspaceView p_ws = st.ensure_sampling_workspace(static_cast<int>(total_rows));
        const size_t B_mtp = mtp_order.size();
        const size_t total_mtp_slots = static_cast<size_t>(max_mtp_drafts) * B_mtp;
        const SamplingWorkspaceView q_ws = st.ensure_draft_sampling_workspace(
            static_cast<int>(std::max<size_t>(1, total_mtp_slots)));

        qwen4::VerifyCapture vc;
        vc.max_k = static_cast<int>(total_rows);
        const size_t padded_bt_elems = B * static_cast<size_t>(bt_stride);
        q4.ensure_scratchpads(st, total_rows, total_rows, B, padded_bt_elems, &vc);
        if (q4.mtp_target_hidden.ensure(static_cast<size_t>(total_rows) * HC_H * sizeof(fp16))) {
            q4.invalidate_decode();
        }
        mtp.ensure_scratchpads(st, q4, std::max<size_t>(total_drafts, B), B, B, padded_bt_elems);
        if (B_mtp > 0 && max_mtp_drafts > 0) {
            bool mtp_moved = false;
            mtp_moved |= mtp.out_hidden[0].ensure(B_mtp * HC_H * sizeof(fp16));
            mtp_moved |= mtp.out_hidden[1].ensure(B_mtp * HC_H * sizeof(fp16));
            mtp_moved |= mtp.d_draft_tokens.ensure(total_mtp_slots * sizeof(uint32_t));
            if (mtp_moved) ++mtp.buf_gen;
        }

        auto& ws = batch_ws;
        const size_t ext_len = (ext_drafts_len > 0 && ext_drafts_ptr) ? ext_drafts_len : 0;
        const auto layout = qwen4_spec::BatchUploadLayout::compute(
            B, total_rows, total_drafts, bt_stride,
            B_mtp, max_mtp_drafts, total_mtp_slots,
            any_mtp_stochastic, mtp_separate_tables, ext_len, block_order.size());

        bool ws_moved = false;
        ws.h_upload_slab.ensure(layout.total_bytes);
        ws_moved |= ws.d_upload_slab.ensure(layout.total_bytes);
        ws_moved |= ws.d_suffix_drafts.ensure(total_drafts * sizeof(uint32_t));
        ws_moved |= ws.d_seq_used_suffix.ensure(B * sizeof(uint8_t));
        ws_moved |= ws.d_seq_onehot_flags.ensure(B * sizeof(uint8_t));
        ws_moved |= d_batch_final_drafts.ensure(total_drafts * sizeof(uint32_t));
        if (any_mtp_stochastic && total_mtp_slots > 0) {
            const size_t draft_stride = use_subset_batch
                ? static_cast<size_t>(draft_head.active_blocks * 128)
                : static_cast<size_t>(V);
            ws_moved |= ws.d_draft_logits.ensure(total_mtp_slots * draft_stride * sizeof(fp16));
        }
        ws_moved |= ws.d_row_tokens.ensure(total_rows * sizeof(uint32_t));
        ws_moved |= ws.d_row_accepted.ensure(total_rows * sizeof(uint8_t));
        ws_moved |= ws.d_out_tokens.ensure(total_rows * sizeof(uint32_t));
        ws_moved |= ws.d_out_counts.ensure(B * sizeof(uint32_t));
        ws_moved |= ws.d_carry_src.ensure(B * sizeof(int32_t));
        ws_moved |= ws.d_next_periods.ensure(B * sizeof(uint32_t));
        ws.h_out_tokens.ensure(total_rows * sizeof(uint32_t));
        ws.h_out_counts.ensure(B * sizeof(uint32_t));
        ws.h_next_periods.ensure(B * sizeof(uint32_t));

        size_t ple_bytes = 0;
        if (q4.has_ple) {
            ple_bytes = static_cast<size_t>(total_rows) * q4.ngram.num_heads *
                        q4.ngram.row_words * sizeof(uint16_t);
            ws.h_drafts_ple.ensure(total_drafts * sizeof(uint32_t));
            ws.h_ple_packed.ensure(ple_bytes);
            ws_moved |= ws.d_ple_packed.ensure(ple_bytes);
        }
        if (ws_moved) ++ws.buf_gen;

        if (captured_q4_gen != q4.graph_gen || captured_mtp_gen != mtp.buf_gen ||
            captured_head_gen != draft_head.buf_gen ||
            captured_penalty_gen != st.penalty_state.buf_gen ||
            captured_sample_ws_gen != st.sample_ws_gen) {
            invalidate_graphs();
            refresh_gdn_ptrs(q4, st.stream);
            captured_q4_gen = q4.graph_gen;
            captured_mtp_gen = mtp.buf_gen;
            captured_head_gen = draft_head.buf_gen;
            captured_penalty_gen = st.penalty_state.buf_gen;
            captured_sample_ws_gen = st.sample_ws_gen;
            captured_batch_ws_gen = ws.buf_gen;
        } else if (captured_batch_ws_gen != ws.buf_gen) {
            // Batch workspace growth only invalidates batch graphs; B == 1 graphs and GDN ptrs stay live.
            batch_graphs.clear();
            captured_batch_ws_gen = ws.buf_gen;
        }

        const bool has_draft_params = any_mtp_stochastic && total_mtp_slots > 0;
        const bool has_mtp = B_mtp > 0 && max_mtp_drafts > 0;
        const bool has_ext = ext_len > 0;
        const bool has_blk = !block_order.empty();

        auto h_uv = qwen4_spec::BatchUploadView::bind(
            ws.h_upload_slab.ptr, layout, has_draft_params, has_mtp, mtp_separate_tables, has_ext, has_blk);
        auto d_uv = qwen4_spec::BatchUploadView::bind(
            ws.d_upload_slab.ptr, layout, has_draft_params, has_mtp, mtp_separate_tables, has_ext, has_blk);

        // Populate contiguous pinned upload slab on host.
        if (has_ext) {
            std::memcpy(h_uv.ext_drafts, ext_drafts_ptr, ext_len * sizeof(uint32_t));
        }
        if (has_draft_params) {
            for (size_t i = 0; i < total_mtp_slots; ++i) {
                h_uv.draft_params[i] = {0ULL, 0ULL, 0.0f, 1.0f, 0U, 0.0f, 0.0f, 1.0f};
            }
            for (size_t rank = 0; rank < B_mtp; ++rank) {
                const auto& info = infos[mtp_order[rank]];
                if (!info.stochastic) continue;
                for (uint32_t k = 0; k < info.drafts; ++k) {
                    h_uv.draft_params[static_cast<size_t>(k) * B_mtp + rank] = {
                        info.rng_seed ^ qwen4_spec::DRAFT_SEED_SALT,
                        info.draft_rng_step_base + k,
                        info.raw_sampling.temperature,
                        info.raw_sampling.top_p,
                        info.raw_sampling.top_k,
                        info.raw_sampling.presence_penalty,
                        info.raw_sampling.frequency_penalty,
                        info.raw_sampling.repetition_penalty
                    };
                }
            }
        }

        StepMetadata hv(h_uv.verify_meta, total_rows, total_rows, B);
        StepMetadata hr(h_uv.refill_meta, total_drafts, 0, B);
        std::memset(hv.tables, 0, padded_bt_elems * sizeof(int32_t));

        for (size_t s = 0; s < B; ++s) {
            const auto& info = infos[s];
            const int32_t* bt = block_tables_ptr + info.block_offset;
            const uint32_t qs = info.query_start;
            const uint32_t d_off = info.draft_offset;
            const uint32_t W = info.drafts;

            h_uv.seq_slots[s] = info.seq_slot;
            h_uv.seq_resets[s] = 0;
            h_uv.kv_positions[s] = info.kv_position;
            h_uv.block_offsets[s] = static_cast<uint32_t>(s * bt_stride);
            h_uv.draft_offsets[s] = d_off;
            h_uv.draft_widths[s] = W;
            h_uv.proposer_kinds[s] = static_cast<uint8_t>(info.proposer_kind);
            h_uv.allow_suffix[s] = (info.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO) ? 1u : 0u;
            h_uv.seq_mtp_rank[s] = seq_mtp_rank[s];
            h_uv.ext_offsets[s] = info.proposal_offset;

            hv.starts[s] = qs;
            hv.contexts[s] = info.kv_position + W + 1;
            hr.starts[s] = d_off;
            hr.contexts[s] = info.kv_position + W + 1;
            std::memcpy(hv.tables + s * bt_stride, bt, info.block_count * sizeof(int32_t));

            for (uint32_t i = 0; i <= W; ++i) {
                const uint32_t r = qs + i;
                const uint32_t kv_pos = info.kv_position + i;
                const uint32_t rope_pos = info.rope_position + i;
                const int32_t phys_slot = bt[kv_pos / st.block_size] * static_cast<int32_t>(st.block_size) +
                                          static_cast<int32_t>(kv_pos % st.block_size);
                hv.tokens[r] = (i == 0) ? info.anchor : static_cast<uint32_t>(~static_cast<int32_t>(d_off + i - 1));
                hv.positions[r] = rope_pos;
                hv.slots[r] = phys_slot;
                hv.indices[r] = r;
                if (info.stochastic) {
                    hv.sampling[r] = {info.rng_seed, info.rng_step_base + i,
                                      info.raw_sampling.temperature, info.raw_sampling.top_p,
                                      info.raw_sampling.top_k,
                                      info.raw_sampling.presence_penalty,
                                      info.raw_sampling.frequency_penalty,
                                      info.raw_sampling.repetition_penalty};
                } else {
                    hv.sampling[r] = {0ULL, 0ULL, 0.0f, 1.0f, 0U,
                                      info.raw_sampling.presence_penalty,
                                      info.raw_sampling.frequency_penalty,
                                      info.raw_sampling.repetition_penalty};
                }
                int32_t d_slot = (i < W) ? static_cast<int32_t>(d_off + i) : -1;
                int32_t l_slot = (i < W && info.stochastic && seq_mtp_rank[s] >= 0)
                    ? static_cast<int32_t>(static_cast<size_t>(i) * B_mtp + seq_mtp_rank[s])
                    : -1;
                h_uv.row_descs[r] = {static_cast<int32_t>(s), d_slot, l_slot, 0};
                h_uv.row_seq_slots[r] = info.seq_slot;
                h_uv.row_inline_offsets[r] = d_off;
                h_uv.row_inline_counts[r] = i;

                if (i >= 1) {
                    const uint32_t k = i - 1;
                    hr.tokens[d_off + k] = static_cast<uint32_t>(~static_cast<int32_t>(d_off + k));
                    hr.positions[d_off + k] = rope_pos;
                    hr.slots[d_off + k] = phys_slot;
                    h_uv.refill_hidden_src[d_off + k] = static_cast<int32_t>(qs + k);
                }
            }
        }
        hv.starts[B] = total_rows;
        hr.starts[B] = total_drafts;

        if (has_blk) {
            qwen4_spec::BlockProposer::stage_anchors_host(
                h_uv, infos, block_order, block_tables_ptr, bt_stride, st.block_size);
        }
        if (has_mtp) {
            qwen4_spec::MtpProposer::stage_steps_host(
                h_uv, layout, infos, mtp_order, block_tables_ptr, bt_stride,
                max_mtp_drafts, st.block_size, mtp_separate_tables);
        }

        // Single contiguous H2D upload for ALL batch metadata (zero staging jitter).
        check_cuda(cudaMemcpyAsync(ws.d_upload_slab.ptr, ws.h_upload_slab.ptr, layout.total_bytes,
                                   cudaMemcpyHostToDevice, st.stream), "upload batch packed slab");

        StepMetadata dv(d_uv.verify_meta, total_rows, total_rows, B);
        StepMetadata dr(d_uv.refill_meta, total_drafts, 0, B);
        dr.tables = dv.tables;
        int32_t* mtp_tables_dev = mtp_separate_tables ? d_uv.mtp_tables : dv.tables;
        const DraftHeadView head_view = use_subset_batch
            ? draft_head.make_view(d_uv.mtp_step_slots, false)
            : DraftHeadView{};
        const DraftHeadView* head_view_ptr = use_subset_batch ? &head_view : nullptr;

        auto launch_draft_stage = [&] {
            if (q4.qsa_pos_cache.ptr) {
                qwen4_kv::qsa_record_positions_kernel<<<(total_rows + 255) / 256, 256, 0, st.stream>>>(
                    q4.qsa_pos_cache.as<qwen4_kv::QsaRopePos>(), dv.slots, dv.positions,
                    nullptr, static_cast<int>(total_rows), static_cast<int>(q4.cfg.indexer_compress_ratio));
                check_cuda(cudaGetLastError(), "qsa_record_positions_kernel(batch_round)");
            }
#if CUDART_VERSION >= 12080
            if (ngram_size > 0) {
                qwen4_spec::SuffixProposer::propose_batch(
                    st.stream, d_history.as<uint32_t>(), ws, d_uv, dv,
                    static_cast<int>(B), static_cast<int>(st.block_size),
                    ngram_size, ngram_window);
            } else
#endif
            {
                check_cuda(cudaMemsetAsync(ws.d_seq_used_suffix.ptr, 0, B, st.stream), "zero seq_used_suffix");
            }
            if (has_blk) {
                qwen4_spec::BlockProposer::launch_anchors_kv_only(
                    st, q4, mtp, d_uv, block_order.size(), bt_stride);
            }
            if (has_mtp) {
                qwen4_spec::MtpProposer::propose_batch(
                    st, q4, mtp, ws, d_uv, layout, infos, mtp_order, mtp_tables_dev,
                    bt_stride, max_mtp_drafts, any_mtp_stochastic, any_mtp_penalties,
                    sparse, head_view_ptr, p_ws);
            }
            qwen4_spec::select_batch_proposals_kernel<<<static_cast<uint32_t>(B), 64, 0, st.stream>>>(
                d_uv.proposer_kinds,
                ws.d_seq_used_suffix.as<uint8_t>(),
                d_uv.seq_mtp_rank,
                d_uv.draft_offsets,
                d_uv.draft_widths,
                d_uv.ext_offsets,
                ws.d_suffix_drafts.as<uint32_t>(),
                mtp.d_draft_tokens.as<uint32_t>(),
                d_uv.ext_drafts,
                d_batch_final_drafts.as<uint32_t>(),
                ws.d_seq_onehot_flags.as<uint8_t>(),
                static_cast<int>(B_mtp));
            check_cuda(cudaGetLastError(), "select_batch_proposals_kernel");
        };

        vc.draft_tokens = d_batch_final_drafts.as<uint32_t>();
        vc.ple_packed = q4.has_ple ? ws.d_ple_packed.as<uint16_t>() : nullptr;
        vc.ple_ready_event = ev_ple_ready;
        vc.seq_slots = d_uv.seq_slots;
        vc.seq_resets = d_uv.seq_resets;
        vc.meta = dv;
        const StopTokenSet stop_eos = st.effective_stop_eos(q4);

        auto launch_verify_stage = [&](bool capture) {
            q4.launch(st, 0, static_cast<int>(total_rows), static_cast<int>(B),
                      static_cast<int>(bt_stride), static_cast<int>(total_rows),
                      sparse, max_q_len, capture, &vc);

            apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, total_rows), 256, 0, st.stream>>>(
                st.logits_buf.template as<fp16>(),
                dv.sampling,
                st.penalty_state.gen_counts.template as<uint32_t>(),
                st.penalty_state.prompt_seen.template as<uint32_t>(),
                d_uv.row_seq_slots,
                d_batch_final_drafts.as<uint32_t>(),
                d_uv.row_inline_offsets,
                d_uv.row_inline_counts,
                nullptr,
                static_cast<int>(total_rows), V, V, st.penalty_state.mask_words,
                false, 0, 1, 0);
            check_cuda(cudaGetLastError(), "apply_penalties_kernel(batch_verify)");

            if (draft_head.enabled) {
                draft_head.extract_block_max(st.logits_buf.template as<fp16>(), static_cast<int>(total_rows), st.stream);
            }

            check_cuda(launch_speculative_verify<fp16>(
                st.stream,
                st.logits_buf.template as<fp16>(),
                dv.sampling,
                d_uv.row_descs,
                d_batch_final_drafts.as<uint32_t>(),
                any_mtp_stochastic ? ws.d_draft_logits.as<fp16>() : nullptr,
                has_draft_params ? d_uv.draft_params : nullptr,
                ws.d_seq_onehot_flags.as<uint8_t>(),
                ws.d_row_tokens.as<uint32_t>(),
                ws.d_row_accepted.as<uint8_t>(),
                static_cast<int>(total_rows), V,
                any_mtp_stochastic ? static_cast<int>(total_mtp_slots) : 0,
                &p_ws, &q_ws,
                use_subset_batch ? draft_head.seq_active_blocks.as<uint16_t>() : nullptr,
                use_subset_batch ? d_uv.seq_slots : nullptr,
                use_subset_batch ? draft_head.active_blocks : 0,
                false), "launch_speculative_verify(batch)");

            speculative_accept_batch_kernel<<<static_cast<uint32_t>(B), 1, 0, st.stream>>>(
                ws.d_row_tokens.as<uint32_t>(),
                ws.d_row_accepted.as<uint8_t>(),
                dv.starts,
                ws.d_out_tokens.as<uint32_t>(),
                ws.d_out_counts.as<uint32_t>(),
                ws.d_carry_src.as<int32_t>(),
                nullptr,
                stop_eos);
            check_cuda(cudaGetLastError(), "speculative_accept_batch_kernel(batch)");

            if (draft_head.enabled) {
                draft_head.select_blocks_batch(
                    ws.d_out_counts.as<uint32_t>(), dv.starts, d_uv.seq_slots,
                    static_cast<int>(B), st.stream);
            }

            penalty_commit_round_batch_kernel<<<static_cast<uint32_t>(B), 1, 0, st.stream>>>(
                ws.d_out_tokens.as<uint32_t>(),
                ws.d_out_counts.as<uint32_t>(),
                dv.tokens,
                dv.starts,
                d_uv.seq_slots,
                st.penalty_state.gen_counts.template as<uint32_t>(),
                st.penalty_state.prompt_seen.template as<uint32_t>(),
                V, st.penalty_state.mask_words);
            check_cuda(cudaGetLastError(), "penalty_commit_round_batch_kernel");

#if CUDART_VERSION >= 12080
            if (ngram_size > 0) {
                qwen4_spec::SuffixProposer::commit_batch(
                    st.stream, d_history.as<uint32_t>(), ws, d_uv, dv,
                    static_cast<int>(B), static_cast<int>(st.block_size),
                    ngram_size, ngram_window, wide_suffix, static_cast<int>(MAX_ROUND_VERIFY - 1));
            } else
#endif
            {
                check_cuda(cudaMemsetAsync(ws.d_next_periods.ptr, 0, B * sizeof(uint32_t), st.stream), "zero next periods");
            }

            if (q4.num_gdn_layers > 0) {
                const int gdn_conv_state_len = static_cast<int>(q4.cfg.linear_conv_kernel_dim - 1);
                qwen4_spec::gdn_commit_replay_batch_d128_kernel
                    <<<dim3(4, NV, static_cast<unsigned>(B * q4.num_gdn_layers)), dim3(32, 4), 0, st.stream>>>(
                    vc.saved_gdn_qkv_conv, vc.saved_gdn_beta, vc.saved_gdn_g,
                    d_gdn_rec_ptrs.as<float* const>(),
                    dv.starts, d_uv.seq_slots, ws.d_out_counts.as<uint32_t>(),
                    static_cast<int>(B), vc.max_k, NK, NV);
                check_cuda(cudaGetLastError(), "gdn_commit_replay_batch_d128_kernel");

                qwen4_spec::gdn_conv_commit_batch_kernel
                    <<<dim3(static_cast<unsigned>(B * q4.num_gdn_layers), (q4.fdim_qkv + 255) / 256), 256, 0, st.stream>>>(
                    vc.saved_gdn_qkv_raw, d_gdn_conv_ptrs.as<fp16* const>(),
                    dv.starts, d_uv.seq_slots, ws.d_out_counts.as<uint32_t>(),
                    static_cast<int>(B), vc.max_k, q4.fdim_qkv, gdn_conv_state_len);
                check_cuda(cudaGetLastError(), "gdn_conv_commit_batch_kernel");
            }

            if (q4.has_ple) {
                qwen4_spec::ple_conv_commit_batch_kernel
                    <<<dim3(static_cast<unsigned>(B), (HC_H + 255) / 256), 256, 0, st.stream>>>(
                    q4.ple_normed_conv.as<fp16>(), q4.ple_conv_state.as<fp16>(),
                    dv.starts, d_uv.seq_slots, ws.d_out_counts.as<uint32_t>(),
                    HC_H, q4.ple_conv_state_len);
                check_cuda(cudaGetLastError(), "ple_conv_commit_batch_kernel");
            }

            // KV-only MTP refill for all B sequences' draft positions [L_s + 1 .. L_s + W_s].
            mtp.run_layer_forward_explicit(
                st, q4, dr, d_uv.seq_slots,
                static_cast<int>(total_drafts), static_cast<int>(B), static_cast<int>(bt_stride),
                false, max_q_len > 1 ? max_q_len - 1 : 1,
                d_batch_final_drafts.as<uint32_t>(),
                d_uv.refill_hidden_src,
                nullptr, nullptr, 0, nullptr);

            // Update carry_hidden[seq_slot[s]] from target_hidden[query_starts[s] + A_s - 1].
            mtp_copy_carry_kernel<<<static_cast<uint32_t>(B), 256, 0, st.stream>>>(
                q4.mtp_target_hidden.as<fp16>(), ws.d_carry_src.as<int32_t>(),
                d_uv.seq_slots, mtp.carry_hidden.as<fp16>(), HC_H);
            check_cuda(cudaGetLastError(), "mtp_copy_carry_kernel(batch_round)");
        };

        BatchGraphEntry* bg_entry = nullptr;
        if (can_use_batch_graph) {
            const BatchGraphKey key{
                static_cast<uint16_t>(B),
                static_cast<uint8_t>(infos[0].drafts),
                static_cast<uint8_t>(sparse ? 1 : 0),
                static_cast<uint8_t>(any_mtp_stochastic ? 1 : 0),
                static_cast<uint8_t>(use_subset_batch ? 1 : 0),
                static_cast<uint8_t>(any_mtp_penalties ? 1 : 0)
            };
            auto it = batch_graphs.find(key);
            if (it == batch_graphs.end()) {
                if (batch_graphs.size() >= BATCH_GRAPH_MAX_ENTRIES) batch_graphs.clear();
                it = batch_graphs.emplace(key, BatchGraphEntry{}).first;
            }
            bg_entry = &it->second;
            if (bg_entry->verify.exec && bg_entry->saved_gdn_qkv_raw != vc.saved_gdn_qkv_raw) {
                bg_entry->destroy();
            }
        }

        // --- Stage 1: Propose (Suffix + Block + MTP) ---
        if (bg_entry) {
            if (!bg_entry->draft.exec) {
                warm_cublas_plans_batch(st, q4, static_cast<int>(B), static_cast<int>(infos[0].drafts));
                bg_entry->draft = GraphEntry::capture(st.stream, launch_draft_stage);
                ++batch_graph_captures;
                __atomic_fetch_add(&batch_graph_captures_total(), 1ULL, __ATOMIC_RELAXED);
            } else {
                ++batch_graph_replays;
                __atomic_fetch_add(&batch_graph_replays_total(), 1ULL, __ATOMIC_RELAXED);
            }
            check_cuda(cudaGraphLaunch(bg_entry->draft.exec, st.stream), "launch batch draft graph");
        } else {
            launch_draft_stage();
        }
        check_cuda(cudaEventRecord(ev_draft_done, st.stream), "record batch draft done");

        // --- Stage 2: Async PLE Host Gather (B >= 1) ---
        if (q4.has_ple) {
            auto& pw = ws.ple_work;
            pw.ngram = &q4.ngram;
            pw.ple_hists = &q4.ple_hist_pool;
            pw.h_drafts = ws.h_drafts_ple.as<uint32_t>();
            pw.dst_packed = ws.h_ple_packed.as<uint16_t>();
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

            check_cuda(cudaStreamWaitEvent(q4.ple_stream, ev_draft_done, 0), "ple wait batch draft");
            check_cuda(cudaMemcpyAsync(ws.h_drafts_ple.ptr, d_batch_final_drafts.ptr,
                                       total_drafts * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, q4.ple_stream), "download batch drafts for ple");
            check_cuda(cudaLaunchHostFunc(q4.ple_stream, qwen4_spec::ple_batch_gather_cb, &pw), "launch batch ple gather");
            check_cuda(cudaMemcpyAsync(ws.d_ple_packed.ptr, ws.h_ple_packed.ptr, ple_bytes,
                                       cudaMemcpyHostToDevice, q4.ple_stream), "upload batch ple packed");
            check_cuda(cudaEventRecord(ev_ple_ready, q4.ple_stream), "record batch ple ready");
        }

        // --- Stage 3 & 4: Target Verify + Lossless Sampler + Exact Batched State Commit ---
        if (bg_entry) {
            if (!bg_entry->verify.exec) {
                warm_cublas_plans_batch(st, q4, static_cast<int>(B), static_cast<int>(infos[0].drafts));
                bg_entry->verify = GraphEntry::capture(st.stream, [&] { launch_verify_stage(true); });
                bg_entry->saved_gdn_qkv_raw = vc.saved_gdn_qkv_raw;
                ++batch_graph_captures;
                __atomic_fetch_add(&batch_graph_captures_total(), 1ULL, __ATOMIC_RELAXED);
            } else {
                ++batch_graph_replays;
                __atomic_fetch_add(&batch_graph_replays_total(), 1ULL, __ATOMIC_RELAXED);
            }
            check_cuda(cudaGraphLaunch(bg_entry->verify.exec, st.stream), "launch batch verify graph");
        } else {
            launch_verify_stage(false);
        }

        if (draft_head.enabled) {
            for (const auto& info : infos) {
                if (static_cast<size_t>(info.seq_slot) < draft_head.seq_ready.size()) {
                    draft_head.seq_ready[info.seq_slot] = 1;
                }
            }
        }

        q4.mtp_target_hidden_rows = static_cast<int>(total_rows);
        if (q4.export_layer_mask != 0) q4.exported_layer_hidden_rows = static_cast<int>(total_rows);
        if (q4.dflash_num_taps > 0) q4.dflash_aux_hidden_rows = static_cast<int>(total_rows);
        st.last_count = 0;

        // --- Stage 5: Async D2H Result Download ---
        check_cuda(cudaEventRecord(ev_computed, st.stream), "record batch round computed");
        check_cuda(cudaStreamWaitEvent(st.copy_stream, ev_computed, 0), "copy_stream wait batch round");
        check_cuda(cudaMemcpyAsync(ws.h_out_tokens.ptr, ws.d_out_tokens.ptr,
                                   total_rows * sizeof(uint32_t), cudaMemcpyDeviceToHost, st.copy_stream),
                   "download batch round tokens");
        check_cuda(cudaMemcpyAsync(ws.h_out_counts.ptr, ws.d_out_counts.ptr,
                                   B * sizeof(uint32_t), cudaMemcpyDeviceToHost, st.copy_stream),
                   "download batch round counts");
        if (wide_suffix) {
            check_cuda(cudaMemcpyAsync(ws.h_next_periods.ptr, ws.d_next_periods.ptr,
                                       B * sizeof(uint32_t), cudaMemcpyDeviceToHost, st.copy_stream),
                       "download batch round periods");
        }
        check_cuda(cudaEventRecord(ev_copied, st.copy_stream), "record batch round copied");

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
        next_slot_id ^= 1U;
        pending_total_rows = total_rows;
        pending_general = true;
        pending = true;
        return active_slot_id;
    }

    template <typename State>
    void collect_speculative_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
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
        if (!pending_general) {
            if (!out_tokens || !out_counts || out_tokens_len < pending_drafts + 1 || out_counts_len < 1) {
                throw std::runtime_error("collect_speculative_round output buffer null or too small");
            }
            if (out_suffix_ready_len > 0 && !out_suffix_ready) {
                throw std::runtime_error("collect_speculative_round out_suffix_ready is null");
            }
            uint32_t sr = 0;
            collect_single_round(st, q4, mtp, slot, out_tokens, out_tokens_len, &out_counts[0], &sr);
            if (out_suffix_ready_len > 0) out_suffix_ready[0] = sr;
            return;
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
        pending_general = false;

        auto invalidate_all = [&]() {
            for (const auto& m : metas) {
                mtp.invalidate_seq(m.seq_slot);
                invalidate_seq(m.seq_slot);
                if (q4.find_seq_slot(m.seq_id) == m.seq_slot) {
                    q4.set_committed_len(m.seq_id, 0u);
                }
            }
        };

        if (cudaEventSynchronize(ev_copied) != cudaSuccess) {
            invalidate_all();
            mtp.poisoned = true;
            throw std::runtime_error("collect speculative round CUDA sync failed");
        }

        if (q4.has_ple && batch_ws.ple_work.failed) {
            invalidate_all();
            throw std::runtime_error("PLE n-gram host gather failed during speculative round");
        }

        const uint32_t* h_toks = batch_ws.h_out_tokens.as<uint32_t>();
        const uint32_t* h_cnts = batch_ws.h_out_counts.as<uint32_t>();
        const uint32_t* h_pers = wide_suffix ? batch_ws.h_next_periods.as<uint32_t>() : nullptr;

        for (size_t s = 0; s < B; ++s) {
            const auto& m = metas[s];
            const uint32_t A = h_cnts[s];
            if (A == 0 || A > m.drafts + 1) {
                invalidate_all();
                throw std::runtime_error("speculative round returned invalid accept count");
            }
            const uint32_t* seq_toks = h_toks + m.query_start;
            uint32_t period = h_pers ? h_pers[s] : 0;

            if (q4.find_seq_slot(m.seq_id) == m.seq_slot) {
                const bool matches_progress = static_cast<size_t>(m.seq_slot) < progress.size() &&
                                              progress[m.seq_slot].length == m.kv_position;
                if (matches_progress) {
                    if (q4.has_ple) {
                        auto& hist = q4.ple_hist_pool[m.seq_slot];
                        const size_t ctx = hist.size();
                        if (ctx > 0) {
                            for (uint32_t step = 0; step < A; ++step) {
                                const int64_t tok = (step == 0) ? static_cast<int64_t>(m.anchor)
                                                                : static_cast<int64_t>(seq_toks[step - 1]);
                                for (size_t i = 0; i + 1 < ctx; ++i) hist[i] = hist[i + 1];
                                hist[ctx - 1] = tok;
                            }
                        }
                    }
                    const uint32_t next_len = m.kv_position + A;
                    progress[m.seq_slot] = {next_len, seq_toks[A - 1], period};
                    q4.set_committed_len(m.seq_id, next_len);
                }
                if (m.seeded_stochastic) {
                    st.sample_steps[m.seq_id] = m.rng_step_base + A;
                }
            }
        }

        for (size_t s = 0; s < B; ++s) {
            const auto& m = metas[s];
            const uint32_t A = h_cnts[s];
            const uint32_t width = m.drafts + 1;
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
                out_suffix_ready[s] = (h_pers && h_pers[s] != 0) ? 1u : 0u;
            }
        }
    }

    template <typename State>
    void collect_single_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        uint32_t slot,
        uint32_t* tokens,
        size_t tokens_len,
        uint32_t* count,
        uint32_t* suffix_ready
    ) {
        if (!pending || pending_general || slot != active_slot_id) {
            throw std::runtime_error("invalid or idle MTP round slot");
        }
        const uint32_t W = pending_drafts;
        const uint32_t max_out = W + 1;
        if (!tokens || !count || tokens_len < max_out) {
            throw std::runtime_error("collect_mtp_round output buffer null or smaller than drafts + 1");
        }
        const uint64_t seq_id = pending_seq_id;
        const int seq_slot = pending_seq_slot;
        const uint32_t anchor = pending_anchor;
        const uint32_t start_pos = pending_position;
        const bool seeded_stochastic = pending_seeded_stochastic;
        const uint64_t rng_step_base = pending_rng_step_base;

        // Release ticket slot before waiting so any CUDA error cannot wedge the engine.
        pending = false;
        auto invalidate_one = [&]() {
            mtp.invalidate_seq(seq_slot);
            invalidate_seq(seq_slot);
            if (q4.find_seq_slot(seq_id) == seq_slot) {
                q4.set_committed_len(seq_id, 0u);
            }
        };
        if (cudaEventSynchronize(ev_copied) != cudaSuccess) {
            invalidate_one();
            mtp.poisoned = true;
            throw std::runtime_error("collect mtp round CUDA sync failed");
        }

        if (q4.has_ple && ple_work.failed) {
            invalidate_one();
            throw std::runtime_error("PLE n-gram host gather failed during MTP round");
        }

        const uint32_t* res = h_result.as<uint32_t>();
        const uint32_t A = res[0];
        if (A == 0 || A > max_out) {
            invalidate_one();
            throw std::runtime_error("MTP round returned invalid accept count");
        }
        const uint32_t* out_toks = res + 1;
        uint32_t period = 0;

        // Commit host n-gram history in-place (no heap allocation) and update committed length.
        if (q4.find_seq_slot(seq_id) == seq_slot) {
            const bool matches_progress = static_cast<size_t>(seq_slot) < progress.size() &&
                                          progress[seq_slot].length == start_pos;
            if (matches_progress) {
                if (q4.has_ple) {
                    auto& hist = q4.ple_hist_pool[seq_slot];
                    const size_t ctx = hist.size();
                    if (ctx > 0) {
                        for (uint32_t step = 0; step < A; ++step) {
                            const int64_t tok = (step == 0) ? static_cast<int64_t>(anchor)
                                                            : static_cast<int64_t>(out_toks[step - 1]);
                            for (size_t i = 0; i + 1 < ctx; ++i) hist[i] = hist[i + 1];
                            hist[ctx - 1] = tok;
                        }
                    }
                }
                if (wide_suffix) period = res[max_out + 1];
                const uint32_t next_len = start_pos + A;
                progress[seq_slot] = {next_len, out_toks[A - 1], period};
                q4.set_committed_len(seq_id, next_len);
            }
            if (seeded_stochastic) {
                st.sample_steps[seq_id] = rng_step_base + A;
            }
        }

        std::memcpy(tokens, out_toks, static_cast<size_t>(A) * sizeof(uint32_t));
        if (A < max_out) {
            std::memset(tokens + A, 0, static_cast<size_t>(max_out - A) * sizeof(uint32_t));
        }
        *count = A;
        if (suffix_ready) *suffix_ready = period != 0;
    }

    template <typename State>
    void collect_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        uint32_t slot,
        uint32_t* tokens,
        size_t tokens_len,
        uint32_t* count,
        uint32_t* suffix_ready
    ) {
        collect_single_round(st, q4, mtp, slot, tokens, tokens_len, count, suffix_ready);
    }
};

} // namespace qwen4_mtp

extern "C" __attribute__((visibility("default")))
void perfuse_cuda_qwen4_batch_graph_stats(uint64_t* captures, uint64_t* replays) {
    if (captures) *captures = __atomic_load_n(&qwen4_mtp::batch_graph_captures_total(), __ATOMIC_RELAXED);
    if (replays) *replays = __atomic_load_n(&qwen4_mtp::batch_graph_replays_total(), __ATOMIC_RELAXED);
}
