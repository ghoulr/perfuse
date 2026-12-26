#pragma once

#include "qwen4_ngram.cuh"

namespace qwen4_spec {

using fp16 = __half;

static constexpr uint32_t MAX_MTP_DRAFTS = 7;
static constexpr uint32_t MAX_SPEC_DRAFTS = 32;
static constexpr uint64_t DRAFT_SEED_SALT = 0xA5A5A5A55A5A5A5AULL;

// ============================================================================
// Decoupled Proposer / Verifier / State-Commit Kernels (B >= 1)
// ============================================================================

// Merges Suffix, MTP, and Block proposals per sequence on GPU without host sync.
// Grid: B blocks, Block: 64 threads (covers MAX_SPEC_DRAFTS <= 32).
__global__ void select_batch_proposals_kernel(
    const uint8_t* __restrict__ proposer_kinds,      // [B]: PERFUSE_CUDA_SPEC_PROPOSER_*
    const uint8_t* __restrict__ seq_used_suffix,     // [B]: nonzero if suffix matched
    const int32_t* __restrict__ seq_mtp_rank,        // [B]: rank in MTP batch or -1
    const uint32_t* __restrict__ draft_offsets,      // [B]: seq-major offset in out_drafts
    const uint32_t* __restrict__ draft_widths,       // [B]: per-seq draft count W_s
    const uint32_t* __restrict__ ext_offsets,        // [B]: offset in external_drafts
    const uint32_t* __restrict__ suffix_drafts,      // [total_drafts] (seq-major)
    const uint32_t* __restrict__ mtp_step_drafts,    // [max_mtp_drafts, B_mtp] (step-major)
    const uint32_t* __restrict__ external_drafts,    // external block proposals
    uint32_t* __restrict__ out_drafts,               // [total_drafts] (seq-major)
    uint8_t* __restrict__ out_onehot_flags,          // [B]: 1 => treat q as one-hot
    int B_mtp
) {
    const int s = blockIdx.x;
    const int k = threadIdx.x;
    const uint32_t W = draft_widths[s];
    const uint32_t d_off = draft_offsets[s];
    const uint8_t kind = proposer_kinds[s];
    const bool use_block = (kind == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK);
    const bool use_suffix = (!use_block) && (kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO) &&
                            seq_used_suffix && (seq_used_suffix[s] != 0u);

    if (k == 0 && out_onehot_flags) {
        out_onehot_flags[s] = (use_block || use_suffix) ? 1u : 0u;
    }
    if (k < static_cast<int>(W)) {
        if (use_block) {
            out_drafts[d_off + k] = external_drafts[ext_offsets[s] + k];
        } else if (use_suffix) {
            out_drafts[d_off + k] = suffix_drafts[d_off + k];
        } else {
            int rank = seq_mtp_rank[s];
            out_drafts[d_off + k] = mtp_step_drafts[static_cast<size_t>(k) * B_mtp + rank];
        }
    }
}

// Replays A_s accepted tokens across all GDN layers for B >= 1 sequences in one launch.
// Grid: (4, NV, B * num_gdn_layers), Block: (32, 4).
__global__ void gdn_commit_replay_batch_d128_kernel(
    const fp16* __restrict__ saved_qkv_conv, // [num_gdn_layers, max_k, qkv_stride]
    const float* __restrict__ saved_beta,    // [num_gdn_layers, max_k, NV]
    const float* __restrict__ saved_g,       // [num_gdn_layers, max_k, NV]
    float* const* __restrict__ state_pools,  // [num_gdn_layers] each [cap, NV, 128, 128]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint32_t* __restrict__ accept_counts,
    int B, int max_k, int NK, int NV
) {
    const int z = gridDim.z - 1 - blockIdx.z;
    const int g = z / B;
    const int s = z - g * B;
    const int qs = static_cast<int>(query_starts[s]);
    const int A = static_cast<int>(accept_counts[s]);
    const size_t offset = static_cast<size_t>(g) * max_k;
    qwen4::gdn_scan_d128<true, false>(
        saved_qkv_conv + offset * (2 * NK + NV) * 128,
        saved_beta + offset * NV,
        saved_g + offset * NV,
        state_pools[g], nullptr,
        qs, qs + A, seq_slots[s], false, blockIdx.x, NK, NV);
}

// Advances all GDN conv1d states by A_s accepted tokens for B >= 1 sequences in one launch.
// Grid: (B * num_gdn_layers, (CH + 255) / 256), Block: 256.
__global__ void gdn_conv_commit_batch_kernel(
    const fp16* __restrict__ saved_qkv_raw, // [num_gdn_layers, max_k, CH]
    fp16* const* __restrict__ conv_pools,   // [num_gdn_layers] each [cap, CH, state_len]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint32_t* __restrict__ accept_counts,
    int B, int max_k, int CH, int state_len
) {
    const int g = blockIdx.x / B;
    const int s = blockIdx.x - g * B;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    const int qs = static_cast<int>(query_starts[s]);
    const int A = static_cast<int>(accept_counts[s]);
    const int slot = seq_slots[s];
    fp16* st = conv_pools[g] + (static_cast<size_t>(slot) * CH + c) * state_len;
    const fp16* inp = saved_qkv_raw + (static_cast<size_t>(g) * max_k + qs) * CH;

    fp16 old_st[8];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : inp[static_cast<size_t>(idx) * CH + c];
    }
}

// Advances PLE dilated conv1d states by A_s accepted tokens for B >= 1 sequences in one launch.
// Grid: (B, (CH + 255) / 256), Block: 256.
__global__ void ple_conv_commit_batch_kernel(
    const fp16* __restrict__ normed_conv, // [total_rows, CH]
    fp16* __restrict__ conv_state,        // [cap, CH, state_len]
    const uint32_t* __restrict__ query_starts,
    const int32_t* __restrict__ seq_slots,
    const uint32_t* __restrict__ accept_counts,
    int CH, int state_len
) {
    const int s = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    const int qs = static_cast<int>(query_starts[s]);
    const int A = static_cast<int>(accept_counts[s]);
    const int slot = seq_slots[s];
    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;
    const fp16* inp = normed_conv + static_cast<size_t>(qs) * CH;

    fp16 old_st[16];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : inp[static_cast<size_t>(idx) * CH + c];
    }
}

// ============================================================================
// Batched PLE Async Gather Work Item (B >= 1)
// ============================================================================

struct BatchPleWorkItem {
    const qwen4::NgramTable* ngram = nullptr;
    const std::vector<std::vector<int64_t>>* ple_hists = nullptr;
    const uint32_t* h_drafts = nullptr;
    uint16_t* dst_packed = nullptr;
    size_t dst_bytes = 0;
    std::vector<int> seq_slots;
    std::vector<uint32_t> anchors;
    std::vector<uint32_t> draft_offsets;
    std::vector<uint32_t> draft_widths;
    std::vector<uint32_t> query_starts;
    bool failed = false;
};

inline void CUDART_CB ple_batch_gather_cb(void* userdata) {
    auto* w = static_cast<BatchPleWorkItem*>(userdata);
    w->failed = false;
    try {
        const size_t B = w->seq_slots.size();
        const size_t row_elems = static_cast<size_t>(w->ngram->num_heads) * w->ngram->row_words;
        std::vector<uint32_t> toks;
        for (size_t s = 0; s < B; ++s) {
            const uint32_t W = w->draft_widths[s];
            const uint32_t d_off = w->draft_offsets[s];
            const uint32_t qs = w->query_starts[s];
            toks.resize(W + 1);
            toks[0] = w->anchors[s];
            for (uint32_t k = 0; k < W; ++k) {
                toks[1 + k] = w->h_drafts[d_off + k];
            }
            // Hash against a local copy; host history commits only after A_s is known.
            std::vector<int64_t> hist_copy = (*w->ple_hists)[w->seq_slots[s]];
            w->ngram->hash_and_gather_seq(
                toks.data(), static_cast<int>(W + 1), hist_copy,
                w->dst_packed + static_cast<size_t>(qs) * row_elems);
        }
    } catch (...) {
        w->failed = true;
        if (w->dst_packed && w->dst_bytes) {
            std::memset(w->dst_packed, 0, w->dst_bytes);
        }
    }
}

// ============================================================================
// Proposer Interfaces (SuffixProposer, MtpProposer, BlockProposer)
// ============================================================================

struct ProposalSeqInfo {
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
    uint64_t draft_rng_step_base = 0;
    bool stochastic = false;
};

// ============================================================================
// Contiguous Packed Upload Slab for General B >= 1 Speculative Rounds
// ============================================================================
// Consolidates all per-round host-to-device metadata (verify meta, refill meta,
// per-seq/per-row descriptors, MTP step metas, and optional external block drafts)
// into a single 16-byte-aligned pinned slab uploaded in ONE cudaMemcpyAsync.
// For uniform graph-eligible batches with fixed bt_stride = graph_max_blocks,
// every offset is deterministic from (B, W, any_mtp_stochastic), enabling direct
// CUDA Graph capture & replay with zero H2D copies inside the graph.

struct BatchUploadLayout {
    size_t off_verify_meta = 0;
    size_t off_refill_meta = 0;
    size_t off_seq_slots = 0;
    size_t off_seq_resets = 0;
    size_t off_kv_positions = 0;
    size_t off_block_offsets = 0;
    size_t off_draft_offsets = 0;
    size_t off_draft_widths = 0;
    size_t off_proposer_kinds = 0;
    size_t off_allow_suffix = 0;
    size_t off_seq_mtp_rank = 0;
    size_t off_ext_offsets = 0;
    size_t off_row_descs = 0;
    size_t off_row_seq_slots = 0;
    size_t off_row_inline_offsets = 0;
    size_t off_row_inline_counts = 0;
    size_t off_refill_hidden_src = 0;
    size_t off_draft_params = 0;
    size_t off_mtp_step_slots = 0;
    size_t off_mtp_step_hsrc = 0;
    size_t off_mtp_inline_offsets = 0;
    size_t off_mtp_tables = 0;
    size_t off_mtp_step_meta = 0;
    size_t mtp_step_meta_stride = 0;
    size_t off_ext_drafts = 0;
    size_t off_blk_meta = 0;
    size_t off_blk_slots = 0;
    size_t off_blk_hsrc = 0;
    size_t total_bytes = 0;

    static size_t align16(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }

    static BatchUploadLayout compute(
        size_t B,
        size_t total_rows,
        size_t total_drafts,
        size_t bt_stride,
        size_t B_mtp,
        size_t max_mtp_drafts,
        size_t total_mtp_slots,
        bool any_mtp_stochastic,
        bool mtp_separate_tables,
        size_t ext_drafts_len,
        size_t Bb
    ) {
        BatchUploadLayout l{};
        size_t cur = 0;
        auto alloc = [&](size_t bytes) -> size_t {
            size_t off = cur;
            cur += align16(bytes);
            return off;
        };

        l.off_verify_meta = alloc(StepMetadata::bytes(total_rows, total_rows, B, B * bt_stride));
        l.off_refill_meta = alloc(StepMetadata::bytes(total_drafts, 0, B, 0));
        l.off_seq_slots = alloc(B * sizeof(int32_t));
        l.off_seq_resets = alloc(B * sizeof(uint8_t));
        l.off_kv_positions = alloc(B * sizeof(uint32_t));
        l.off_block_offsets = alloc(B * sizeof(uint32_t));
        l.off_draft_offsets = alloc(B * sizeof(uint32_t));
        l.off_draft_widths = alloc(B * sizeof(uint32_t));
        l.off_proposer_kinds = alloc(B * sizeof(uint8_t));
        l.off_allow_suffix = alloc(B * sizeof(uint8_t));
        l.off_seq_mtp_rank = alloc(B * sizeof(int32_t));
        l.off_ext_offsets = alloc(B * sizeof(uint32_t));
        l.off_row_descs = alloc(total_rows * sizeof(SpecVerifyRowDesc));
        l.off_row_seq_slots = alloc(total_rows * sizeof(int32_t));
        l.off_row_inline_offsets = alloc(total_rows * sizeof(uint32_t));
        l.off_row_inline_counts = alloc(total_rows * sizeof(uint32_t));
        l.off_refill_hidden_src = alloc(total_drafts * sizeof(int32_t));
        if (any_mtp_stochastic && total_mtp_slots > 0) {
            l.off_draft_params = alloc(total_mtp_slots * sizeof(GpuSamplingParams));
        }
        if (B_mtp > 0 && max_mtp_drafts > 0) {
            l.off_mtp_step_slots = alloc(B_mtp * sizeof(int32_t));
            l.off_mtp_step_hsrc = alloc(B_mtp * sizeof(int32_t));
            l.off_mtp_inline_offsets = alloc(B_mtp * sizeof(uint32_t));
            if (mtp_separate_tables) {
                l.off_mtp_tables = alloc(B_mtp * bt_stride * sizeof(int32_t));
            }
            l.mtp_step_meta_stride = align16(StepMetadata::bytes(B_mtp, B_mtp, B_mtp, 0));
            l.off_mtp_step_meta = alloc(max_mtp_drafts * l.mtp_step_meta_stride);
        }
        if (ext_drafts_len > 0) {
            l.off_ext_drafts = alloc(ext_drafts_len * sizeof(uint32_t));
        }
        if (Bb > 0) {
            l.off_blk_meta = alloc(StepMetadata::bytes(Bb, 0, Bb, Bb * bt_stride));
            l.off_blk_slots = alloc(Bb * sizeof(int32_t));
            l.off_blk_hsrc = alloc(Bb * sizeof(int32_t));
        }
        l.total_bytes = cur;
        return l;
    }
};

struct BatchUploadView {
    void* verify_meta = nullptr;
    void* refill_meta = nullptr;
    int32_t* seq_slots = nullptr;
    uint8_t* seq_resets = nullptr;
    uint32_t* kv_positions = nullptr;
    uint32_t* block_offsets = nullptr;
    uint32_t* draft_offsets = nullptr;
    uint32_t* draft_widths = nullptr;
    uint8_t* proposer_kinds = nullptr;
    uint8_t* allow_suffix = nullptr;
    int32_t* seq_mtp_rank = nullptr;
    uint32_t* ext_offsets = nullptr;
    SpecVerifyRowDesc* row_descs = nullptr;
    int32_t* row_seq_slots = nullptr;
    uint32_t* row_inline_offsets = nullptr;
    uint32_t* row_inline_counts = nullptr;
    int32_t* refill_hidden_src = nullptr;
    GpuSamplingParams* draft_params = nullptr;
    int32_t* mtp_step_slots = nullptr;
    int32_t* mtp_step_hsrc = nullptr;
    uint32_t* mtp_inline_offsets = nullptr;
    int32_t* mtp_tables = nullptr;
    uint8_t* mtp_step_meta = nullptr;
    uint32_t* ext_drafts = nullptr;
    void* blk_meta = nullptr;
    int32_t* blk_slots = nullptr;
    int32_t* blk_hsrc = nullptr;

    static BatchUploadView bind(
        void* base,
        const BatchUploadLayout& l,
        bool has_draft_params,
        bool has_mtp,
        bool mtp_separate_tables,
        bool has_ext_drafts,
        bool has_blk
    ) {
        auto* p = static_cast<uint8_t*>(base);
        BatchUploadView v{};
        v.verify_meta = p + l.off_verify_meta;
        v.refill_meta = p + l.off_refill_meta;
        v.seq_slots = reinterpret_cast<int32_t*>(p + l.off_seq_slots);
        v.seq_resets = p + l.off_seq_resets;
        v.kv_positions = reinterpret_cast<uint32_t*>(p + l.off_kv_positions);
        v.block_offsets = reinterpret_cast<uint32_t*>(p + l.off_block_offsets);
        v.draft_offsets = reinterpret_cast<uint32_t*>(p + l.off_draft_offsets);
        v.draft_widths = reinterpret_cast<uint32_t*>(p + l.off_draft_widths);
        v.proposer_kinds = p + l.off_proposer_kinds;
        v.allow_suffix = p + l.off_allow_suffix;
        v.seq_mtp_rank = reinterpret_cast<int32_t*>(p + l.off_seq_mtp_rank);
        v.ext_offsets = reinterpret_cast<uint32_t*>(p + l.off_ext_offsets);
        v.row_descs = reinterpret_cast<SpecVerifyRowDesc*>(p + l.off_row_descs);
        v.row_seq_slots = reinterpret_cast<int32_t*>(p + l.off_row_seq_slots);
        v.row_inline_offsets = reinterpret_cast<uint32_t*>(p + l.off_row_inline_offsets);
        v.row_inline_counts = reinterpret_cast<uint32_t*>(p + l.off_row_inline_counts);
        v.refill_hidden_src = reinterpret_cast<int32_t*>(p + l.off_refill_hidden_src);
        if (has_draft_params) {
            v.draft_params = reinterpret_cast<GpuSamplingParams*>(p + l.off_draft_params);
        }
        if (has_mtp) {
            v.mtp_step_slots = reinterpret_cast<int32_t*>(p + l.off_mtp_step_slots);
            v.mtp_step_hsrc = reinterpret_cast<int32_t*>(p + l.off_mtp_step_hsrc);
            v.mtp_inline_offsets = reinterpret_cast<uint32_t*>(p + l.off_mtp_inline_offsets);
            if (mtp_separate_tables) {
                v.mtp_tables = reinterpret_cast<int32_t*>(p + l.off_mtp_tables);
            }
            v.mtp_step_meta = p + l.off_mtp_step_meta;
        }
        if (has_ext_drafts) {
            v.ext_drafts = reinterpret_cast<uint32_t*>(p + l.off_ext_drafts);
        }
        if (has_blk) {
            v.blk_meta = p + l.off_blk_meta;
            v.blk_slots = reinterpret_cast<int32_t*>(p + l.off_blk_slots);
            v.blk_hsrc = reinterpret_cast<int32_t*>(p + l.off_blk_hsrc);
        }
        return v;
    }
};

struct BatchWorkspace {
    // Contiguous pinned host + device upload slab (ONE cudaMemcpyAsync per round).
    PinnedBuf h_upload_slab;
    DeviceBuf d_upload_slab;

    // Proposer intermediate buffers.
    DeviceBuf d_suffix_drafts;
    DeviceBuf d_seq_used_suffix;
    DeviceBuf d_seq_onehot_flags;

    // Lazy-allocated stochastic draft logits ([total_mtp_draft_slots, S or V] fp16).
    // Never allocated when temperature <= 0 (zero VRAM overhead for greedy).
    DeviceBuf d_draft_logits;

    // Verification & output buffers.
    DeviceBuf d_row_tokens;
    DeviceBuf d_row_accepted;
    DeviceBuf d_out_tokens;
    DeviceBuf d_out_counts;
    DeviceBuf d_carry_src;
    DeviceBuf d_next_periods;

    PinnedBuf h_out_tokens;
    PinnedBuf h_out_counts;
    PinnedBuf h_next_periods;

    // Dedicated PLE staging for general batch verification.
    PinnedBuf h_drafts_ple;
    PinnedBuf h_ple_packed;
    DeviceBuf d_ple_packed;
    BatchPleWorkItem ple_work;

    // Bumped whenever any device buffer referenced by captured batch graphs reallocates.
    uint64_t buf_gen = 0;
};

struct SuffixProposer {
#if CUDART_VERSION >= 12080
    static void propose_batch(
        cudaStream_t stream,
        uint32_t* d_history,
        const BatchWorkspace& ws,
        const BatchUploadView& uv,
        const StepMetadata& vmeta,
        int B, int block_size, int ngram_size, int ngram_window
    ) {
        if (!d_history) return;
        qwen4_ngram::propose_batch_kernel<<<B, 256, 0, stream>>>(
            d_history,
            vmeta.tables,
            uv.block_offsets,
            vmeta.slots,
            vmeta.tokens,
            vmeta.starts,
            uv.kv_positions,
            uv.draft_offsets,
            uv.draft_widths,
            uv.allow_suffix,
            ws.d_suffix_drafts.as<uint32_t>(),
            ws.d_seq_used_suffix.as<uint8_t>(),
            block_size, ngram_size, ngram_window);
        check_cuda(cudaGetLastError(), "qwen4_ngram::propose_batch_kernel");
    }

    static void commit_batch(
        cudaStream_t stream,
        uint32_t* d_history,
        const BatchWorkspace& ws,
        const BatchUploadView& uv,
        const StepMetadata& vmeta,
        int B, int block_size, int ngram_size, int ngram_window,
        bool wide_suffix, int wide_drafts
    ) {
        if (!d_history) return;
        qwen4_ngram::commit_batch_kernel<<<B, wide_suffix ? 256 : 32, 0, stream>>>(
            d_history,
            vmeta.slots,
            vmeta.starts,
            uv.kv_positions,
            ws.d_out_tokens.as<uint32_t>(),
            ws.d_out_counts.as<uint32_t>(),
            vmeta.tables,
            uv.block_offsets,
            wide_suffix ? ws.d_next_periods.as<uint32_t>() : nullptr,
            block_size, wide_suffix ? ngram_size : 0, ngram_window, wide_drafts);
        check_cuda(cudaGetLastError(), "qwen4_ngram::commit_batch_kernel");
    }
#endif
};

// BlockProposer: DFlash2 / external parallel block proposal hook.
// Uploads caller-supplied parallel block tokens (1..32 per sequence) and keeps
// MTP anchor KV synchronized so subsequent rounds can switch proposers freely.
struct BlockProposer {
    static void stage_anchors_host(
        BatchUploadView& h_uv,
        const std::vector<ProposalSeqInfo>& seqs,
        const std::vector<int>& block_seq_indices,
        const int32_t* host_block_tables,
        uint32_t bt_stride,
        uint32_t block_size
    ) {
        const size_t Bb = block_seq_indices.size();
        if (Bb == 0) return;
        StepMetadata hm(h_uv.blk_meta, Bb, 0, Bb);
        std::memset(hm.tables, 0, Bb * static_cast<size_t>(bt_stride) * sizeof(int32_t));
        for (size_t i = 0; i < Bb; ++i) {
            const auto& info = seqs[block_seq_indices[i]];
            const int32_t* bt = host_block_tables + info.block_offset;
            hm.tokens[i] = info.anchor;
            hm.positions[i] = info.rope_position;
            hm.slots[i] = bt[info.kv_position / block_size] * static_cast<int32_t>(block_size) +
                          static_cast<int32_t>(info.kv_position % block_size);
            hm.contexts[i] = info.kv_position + 1;
            hm.starts[i] = static_cast<uint32_t>(i);
            std::memcpy(hm.tables + i * bt_stride, bt, info.block_count * sizeof(int32_t));
            h_uv.blk_slots[i] = info.seq_slot;
            h_uv.blk_hsrc[i] = -(info.seq_slot + 2);
        }
        hm.starts[Bb] = static_cast<uint32_t>(Bb);
    }

    template <typename State>
    static void launch_anchors_kv_only(
        State& st,
        qwen4::Engine& q4,
        qwen4_mtp::Engine& mtp,
        const BatchUploadView& d_uv,
        size_t Bb,
        uint32_t bt_stride
    ) {
        if (Bb == 0) return;
        StepMetadata dm(d_uv.blk_meta, Bb, 0, Bb);
        mtp.run_layer_forward_explicit(
            st, q4, dm, d_uv.blk_slots,
            static_cast<int>(Bb), static_cast<int>(Bb), static_cast<int>(bt_stride),
            false, 1, nullptr, d_uv.blk_hsrc, nullptr, nullptr, 0, nullptr);
    }
};

// MtpProposer: Autoregressive single-layer MTP drafter for B >= 1 sequences,
// supporting mixed per-sequence widths W_s, compact per-sequence subset draft_head
// projection (S = active_blocks * 128), and both greedy (T <= 0) and lossless
// stochastic (T > 0) sampling with zero H2D copies inside the launch path.
struct MtpProposer {
    static void stage_steps_host(
        BatchUploadView& h_uv,
        const BatchUploadLayout& layout,
        const std::vector<ProposalSeqInfo>& seqs,
        const std::vector<int>& mtp_order, // sorted by descending W_s
        const int32_t* host_block_tables,
        uint32_t bt_stride,
        uint32_t max_mtp_drafts,
        uint32_t block_size,
        bool mtp_separate_tables
    ) {
        const size_t B_mtp = mtp_order.size();
        if (B_mtp == 0 || max_mtp_drafts == 0) return;

        if (mtp_separate_tables) {
            std::memset(h_uv.mtp_tables, 0, B_mtp * static_cast<size_t>(bt_stride) * sizeof(int32_t));
        }
        for (size_t i = 0; i < B_mtp; ++i) {
            const auto& info = seqs[mtp_order[i]];
            h_uv.mtp_step_slots[i] = info.seq_slot;
            h_uv.mtp_step_hsrc[i] = -(info.seq_slot + 2);
            h_uv.mtp_inline_offsets[i] = static_cast<uint32_t>(i);
            if (mtp_separate_tables) {
                const int32_t* bt = host_block_tables + info.block_offset;
                std::memcpy(h_uv.mtp_tables + i * bt_stride, bt, info.block_count * sizeof(int32_t));
            }
        }

        for (uint32_t k = 0; k < max_mtp_drafts; ++k) {
            size_t Bk = 0;
            while (Bk < B_mtp && k < seqs[mtp_order[Bk]].drafts) ++Bk;
            if (Bk == 0) break;

            uint8_t* stage = h_uv.mtp_step_meta + static_cast<size_t>(k) * layout.mtp_step_meta_stride;
            StepMetadata hm(stage, Bk, Bk, Bk);
            for (size_t i = 0; i < Bk; ++i) {
                const auto& info = seqs[mtp_order[i]];
                const int32_t* bt = host_block_tables + info.block_offset;
                if (info.stochastic) {
                    hm.sampling[i] = {info.rng_seed ^ DRAFT_SEED_SALT, info.draft_rng_step_base + k,
                                      info.raw_sampling.temperature, info.raw_sampling.top_p,
                                      info.raw_sampling.top_k,
                                      info.raw_sampling.presence_penalty,
                                      info.raw_sampling.frequency_penalty,
                                      info.raw_sampling.repetition_penalty};
                } else {
                    hm.sampling[i] = {0ULL, 0ULL, 0.0f, 1.0f, 0u,
                                      info.raw_sampling.presence_penalty,
                                      info.raw_sampling.frequency_penalty,
                                      info.raw_sampling.repetition_penalty};
                }
                hm.tokens[i] = (k == 0) ? info.anchor : static_cast<uint32_t>(~static_cast<int32_t>(i));
                const uint32_t kv_pos = info.kv_position + k;
                const uint32_t rope_pos = info.rope_position + k;
                hm.positions[i] = rope_pos;
                hm.slots[i] = bt[kv_pos / block_size] * static_cast<int32_t>(block_size) +
                              static_cast<int32_t>(kv_pos % block_size);
                hm.contexts[i] = kv_pos + 1;
                hm.starts[i] = static_cast<uint32_t>(i);
                hm.indices[i] = static_cast<uint32_t>(i);
            }
            hm.starts[Bk] = static_cast<uint32_t>(Bk);
        }
    }

    template <typename State>
    static void propose_batch(
        State& st,
        qwen4::Engine& q4,
        qwen4_mtp::Engine& mtp,
        BatchWorkspace& ws,
        const BatchUploadView& d_uv,
        const BatchUploadLayout& layout,
        const std::vector<ProposalSeqInfo>& seqs,
        const std::vector<int>& mtp_order,
        int32_t* mtp_tables_dev,
        uint32_t bt_stride,
        uint32_t max_mtp_drafts,
        bool any_mtp_stochastic,
        bool any_mtp_penalties,
        bool sparse,
        const qwen4_mtp::DraftHeadView* draft_head,
        const SamplingWorkspaceView& sample_ws
    ) {
        const size_t B_mtp = mtp_order.size();
        if (B_mtp == 0 || max_mtp_drafts == 0) return;
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const size_t logit_stride = (draft_head && draft_head->active_blocks > 0)
            ? static_cast<size_t>(draft_head->active_blocks * 128)
            : static_cast<size_t>(V);

        for (uint32_t k = 0; k < max_mtp_drafts; ++k) {
            size_t Bk = 0;
            while (Bk < B_mtp && k < seqs[mtp_order[Bk]].drafts) ++Bk;
            if (Bk == 0) break;

            const uint32_t* prev_toks = (k == 0)
                ? nullptr
                : (mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k - 1) * B_mtp);
            const int32_t* hsrc_dev = (k == 0) ? d_uv.mtp_step_hsrc : nullptr;
            const fp16* direct_in = (k == 0) ? nullptr : mtp.out_hidden[(k - 1) & 1].as<fp16>();
            fp16* next_out = (k + 1 < max_mtp_drafts) ? mtp.out_hidden[k & 1].as<fp16>() : nullptr;
            uint32_t* step_tok_out = mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k) * B_mtp;
            fp16* step_logits_out = any_mtp_stochastic
                ? (ws.d_draft_logits.as<fp16>() + static_cast<size_t>(k) * B_mtp * logit_stride)
                : nullptr;

            qwen4_mtp::Engine::DraftPenaltyArgs pen_args{};
            pen_args.gen_counts_pool = st.penalty_state.gen_counts.template as<uint32_t>();
            pen_args.prompt_seen_pool = st.penalty_state.prompt_seen.template as<uint32_t>();
            pen_args.row_seq_slots = d_uv.mtp_step_slots;
            pen_args.inline_tokens = (k > 0) ? mtp.d_draft_tokens.as<uint32_t>() : nullptr;
            pen_args.row_inline_offsets = (k > 0) ? d_uv.mtp_inline_offsets : nullptr;
            pen_args.mask_words = st.penalty_state.mask_words;
            pen_args.single_seq_slot = false;
            pen_args.single_inline_count = static_cast<int>(k);
            pen_args.inline_stride = static_cast<int>(B_mtp);

            StepMetadata dm(d_uv.mtp_step_meta + static_cast<size_t>(k) * layout.mtp_step_meta_stride, Bk, Bk, Bk);
            dm.tables = mtp_tables_dev;
            mtp.run_layer_forward_explicit(
                st, q4, dm, d_uv.mtp_step_slots,
                static_cast<int>(Bk), static_cast<int>(Bk), static_cast<int>(bt_stride),
                sparse, 1, prev_toks, hsrc_dev, direct_in, next_out,
                static_cast<int>(Bk), step_tok_out, draft_head, nullptr, nullptr, step_logits_out,
                &sample_ws, any_mtp_penalties ? &pen_args : nullptr);
        }
    }
};

} // namespace qwen4_spec
