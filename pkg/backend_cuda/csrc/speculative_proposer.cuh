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

struct BatchWorkspace {
    // Host-staged + device-resident batch arrays for general B >= 1 execution.
    PinnedBuf h_block_tables;
    DeviceBuf d_block_tables;
    DeviceBuf d_verify_meta;
    PinnedBuf h_verify_meta;
    DeviceBuf d_refill_meta;
    PinnedBuf h_refill_meta;

    PinnedBuf h_seq_slots;
    DeviceBuf d_seq_slots;
    PinnedBuf h_seq_resets;
    DeviceBuf d_seq_resets;

    PinnedBuf h_kv_positions;
    DeviceBuf d_kv_positions;
    PinnedBuf h_block_offsets;
    DeviceBuf d_block_offsets;
    PinnedBuf h_draft_offsets;
    DeviceBuf d_draft_offsets;
    PinnedBuf h_draft_widths;
    DeviceBuf d_draft_widths;
    PinnedBuf h_proposer_kinds;
    DeviceBuf d_proposer_kinds;
    PinnedBuf h_allow_suffix;
    DeviceBuf d_allow_suffix;
    PinnedBuf h_seq_mtp_rank;
    DeviceBuf d_seq_mtp_rank;
    PinnedBuf h_ext_offsets;
    DeviceBuf d_ext_offsets;
    PinnedBuf h_ext_drafts;
    DeviceBuf d_ext_drafts;

    DeviceBuf d_suffix_drafts;
    DeviceBuf d_seq_used_suffix;
    DeviceBuf d_seq_onehot_flags;

    PinnedBuf h_row_descs;
    DeviceBuf d_row_descs;
    PinnedBuf h_row_seq_slots;
    DeviceBuf d_row_seq_slots;
    PinnedBuf h_row_inline_offsets;
    DeviceBuf d_row_inline_offsets;
    PinnedBuf h_row_inline_counts;
    DeviceBuf d_row_inline_counts;
    PinnedBuf h_draft_params;
    DeviceBuf d_draft_params;
    PinnedBuf h_refill_hidden_src;
    DeviceBuf d_refill_hidden_src;

    // MTP step staging for general B >= 1 drafting (block anchors use disjoint pinned staging).
    PinnedBuf h_mtp_step_meta;
    DeviceBuf d_mtp_step_meta;
    PinnedBuf h_mtp_step_slots;
    DeviceBuf d_mtp_step_slots;
    PinnedBuf h_mtp_step_hsrc;
    DeviceBuf d_mtp_step_hsrc;
    PinnedBuf h_mtp_inline_offsets;
    DeviceBuf d_mtp_inline_offsets;
    PinnedBuf h_blk_meta;
    PinnedBuf h_blk_slots;
    PinnedBuf h_blk_hsrc;

    // Lazy-allocated stochastic draft logits ([total_mtp_draft_slots, V] fp16).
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
};

struct SuffixProposer {
#if CUDART_VERSION >= 12080
    static void propose_batch(
        cudaStream_t stream,
        uint32_t* d_history,
        const BatchWorkspace& ws,
        const StepMetadata& vmeta,
        int B, int block_size, int ngram_size, int ngram_window
    ) {
        if (!d_history) return;
        qwen4_ngram::propose_batch_kernel<<<B, 256, 0, stream>>>(
            d_history,
            ws.d_block_tables.as<int32_t>(),
            ws.d_block_offsets.as<uint32_t>(),
            vmeta.slots,
            vmeta.tokens,
            vmeta.starts,
            ws.d_kv_positions.as<uint32_t>(),
            ws.d_draft_offsets.as<uint32_t>(),
            ws.d_draft_widths.as<uint32_t>(),
            ws.d_allow_suffix.as<uint8_t>(),
            ws.d_suffix_drafts.as<uint32_t>(),
            ws.d_seq_used_suffix.as<uint8_t>(),
            block_size, ngram_size, ngram_window);
        check_cuda(cudaGetLastError(), "qwen4_ngram::propose_batch_kernel");
    }

    static void commit_batch(
        cudaStream_t stream,
        uint32_t* d_history,
        const BatchWorkspace& ws,
        const StepMetadata& vmeta,
        int B, int block_size, int ngram_size, int ngram_window,
        bool wide_suffix, int wide_drafts
    ) {
        if (!d_history) return;
        qwen4_ngram::commit_batch_kernel<<<B, wide_suffix ? 256 : 32, 0, stream>>>(
            d_history,
            vmeta.slots,
            vmeta.starts,
            ws.d_kv_positions.as<uint32_t>(),
            ws.d_out_tokens.as<uint32_t>(),
            ws.d_out_counts.as<uint32_t>(),
            ws.d_block_tables.as<int32_t>(),
            ws.d_block_offsets.as<uint32_t>(),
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
    template <typename State>
    static void sync_anchors_kv_only(
        State& st,
        qwen4::Engine& q4,
        qwen4_mtp::Engine& mtp,
        BatchWorkspace& ws,
        const std::vector<ProposalSeqInfo>& seqs,
        const std::vector<int>& block_seq_indices,
        const int32_t* host_block_tables,
        uint32_t max_blocks_per_seq
    ) {
        if (block_seq_indices.empty()) return;
        const size_t Bb = block_seq_indices.size();
        const size_t bt_elems = Bb * static_cast<size_t>(max_blocks_per_seq);
        const size_t meta_bytes = StepMetadata::bytes(Bb, 0, Bb, bt_elems);

        ws.h_blk_meta.ensure(meta_bytes);
        ws.d_mtp_step_meta.ensure(meta_bytes);
        ws.h_blk_slots.ensure(Bb * sizeof(int32_t));
        ws.d_mtp_step_slots.ensure(Bb * sizeof(int32_t));
        ws.h_blk_hsrc.ensure(Bb * sizeof(int32_t));
        ws.d_mtp_step_hsrc.ensure(Bb * sizeof(int32_t));

        StepMetadata hm(ws.h_blk_meta.ptr, Bb, 0, Bb);
        auto* h_sl = ws.h_blk_slots.as<int32_t>();
        auto* h_hs = ws.h_blk_hsrc.as<int32_t>();
        std::memset(hm.tables, 0, bt_elems * sizeof(int32_t));

        for (size_t i = 0; i < Bb; ++i) {
            const auto& info = seqs[block_seq_indices[i]];
            const int32_t* bt = host_block_tables + info.block_offset;
            hm.tokens[i] = info.anchor;
            hm.positions[i] = info.rope_position;
            hm.slots[i] = bt[info.kv_position / st.block_size] * static_cast<int32_t>(st.block_size) +
                          static_cast<int32_t>(info.kv_position % st.block_size);
            hm.contexts[i] = info.kv_position + 1;
            hm.starts[i] = static_cast<uint32_t>(i);
            std::memcpy(hm.tables + i * max_blocks_per_seq, bt, info.block_count * sizeof(int32_t));
            h_sl[i] = info.seq_slot;
            h_hs[i] = -(info.seq_slot + 2);
        }
        hm.starts[Bb] = static_cast<uint32_t>(Bb);

        check_cuda(cudaMemcpyAsync(ws.d_mtp_step_meta.ptr, ws.h_blk_meta.ptr, meta_bytes,
                                   cudaMemcpyHostToDevice, st.stream), "upload block anchor meta");
        check_cuda(cudaMemcpyAsync(ws.d_mtp_step_slots.ptr, ws.h_blk_slots.ptr, Bb * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload block anchor slots");
        check_cuda(cudaMemcpyAsync(ws.d_mtp_step_hsrc.ptr, ws.h_blk_hsrc.ptr, Bb * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload block anchor hsrc");

        StepMetadata dm(ws.d_mtp_step_meta.ptr, Bb, 0, Bb);
        mtp.run_layer_forward_explicit(
            st, q4, dm, ws.d_mtp_step_slots.as<int32_t>(),
            static_cast<int>(Bb), static_cast<int>(Bb), static_cast<int>(max_blocks_per_seq),
            false, 1, nullptr, ws.d_mtp_step_hsrc.as<int32_t>(), nullptr, nullptr, 0, nullptr);
    }
};

// MtpProposer: Autoregressive single-layer MTP drafter for B >= 1 sequences,
// supporting mixed per-sequence widths W_s and both greedy (T <= 0) and
// stochastic (T > 0, full-vocab draft logits export) sampling.
struct MtpProposer {
    template <typename State>
    static void propose_batch(
        State& st,
        qwen4::Engine& q4,
        qwen4_mtp::Engine& mtp,
        BatchWorkspace& ws,
        const std::vector<ProposalSeqInfo>& seqs,
        const std::vector<int>& mtp_order, // sorted by descending W_s
        const int32_t* host_block_tables,
        uint32_t max_blocks_per_seq,
        uint32_t max_mtp_drafts,
        bool any_mtp_stochastic
    ) {
        if (mtp_order.empty() || max_mtp_drafts == 0) return;
        const size_t B_mtp = mtp_order.size();
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const int V = static_cast<int>(q4.model_cfg.vocab_size);

        bool mtp_moved = false;
        mtp_moved |= mtp.out_hidden[0].ensure(B_mtp * HC_H * sizeof(fp16));
        mtp_moved |= mtp.out_hidden[1].ensure(B_mtp * HC_H * sizeof(fp16));
        mtp_moved |= mtp.d_draft_tokens.ensure(static_cast<size_t>(max_mtp_drafts) * B_mtp * sizeof(uint32_t));
        if (mtp_moved) ++mtp.buf_gen;

        if (any_mtp_stochastic) {
            ws.d_draft_logits.ensure(static_cast<size_t>(max_mtp_drafts) * B_mtp * V * sizeof(fp16));
        }

        const size_t bt_elems = B_mtp * static_cast<size_t>(max_blocks_per_seq);
        const size_t meta_bytes_max = StepMetadata::bytes(B_mtp, B_mtp, B_mtp, bt_elems);
        const size_t meta_stride = (meta_bytes_max + 15) & ~static_cast<size_t>(15);
        ws.h_mtp_step_meta.ensure(static_cast<size_t>(max_mtp_drafts) * meta_stride);
        ws.d_mtp_step_meta.ensure(meta_bytes_max);
        ws.h_mtp_step_slots.ensure(B_mtp * sizeof(int32_t));
        ws.d_mtp_step_slots.ensure(B_mtp * sizeof(int32_t));
        ws.h_mtp_step_hsrc.ensure(B_mtp * sizeof(int32_t));
        ws.d_mtp_step_hsrc.ensure(B_mtp * sizeof(int32_t));
        ws.h_mtp_inline_offsets.ensure(B_mtp * sizeof(uint32_t));
        ws.d_mtp_inline_offsets.ensure(B_mtp * sizeof(uint32_t));

        auto* h_sl = ws.h_mtp_step_slots.as<int32_t>();
        auto* h_hs = ws.h_mtp_step_hsrc.as<int32_t>();
        auto* h_io = ws.h_mtp_inline_offsets.as<uint32_t>();
        for (size_t i = 0; i < B_mtp; ++i) {
            int slot = seqs[mtp_order[i]].seq_slot;
            h_sl[i] = slot;
            h_hs[i] = -(slot + 2);
            h_io[i] = static_cast<uint32_t>(i);
        }
        check_cuda(cudaMemcpyAsync(ws.d_mtp_step_slots.ptr, ws.h_mtp_step_slots.ptr, B_mtp * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp propose slots");
        check_cuda(cudaMemcpyAsync(ws.d_mtp_step_hsrc.ptr, ws.h_mtp_step_hsrc.ptr, B_mtp * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp propose hsrc");
        check_cuda(cudaMemcpyAsync(ws.d_mtp_inline_offsets.ptr, ws.h_mtp_inline_offsets.ptr, B_mtp * sizeof(uint32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp propose inline offsets");

        const SamplingWorkspaceView sample_ws = st.ensure_sampling_workspace(static_cast<int>(B_mtp));

        for (uint32_t k = 0; k < max_mtp_drafts; ++k) {
            size_t Bk = 0;
            while (Bk < B_mtp && k < seqs[mtp_order[Bk]].drafts) ++Bk;
            if (Bk == 0) break;

            const size_t step_bt = Bk * static_cast<size_t>(max_blocks_per_seq);
            const size_t step_bytes = StepMetadata::bytes(Bk, Bk, Bk, step_bt);
            uint8_t* stage = ws.h_mtp_step_meta.as<uint8_t>() + static_cast<size_t>(k) * meta_stride;
            StepMetadata hm(stage, Bk, Bk, Bk);
            std::memset(hm.tables, 0, step_bt * sizeof(int32_t));

            uint32_t max_ctx_len = 0;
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
                const uint32_t ctx = kv_pos + 1;
                hm.positions[i] = rope_pos;
                hm.slots[i] = bt[kv_pos / st.block_size] * static_cast<int32_t>(st.block_size) +
                              static_cast<int32_t>(kv_pos % st.block_size);
                hm.contexts[i] = ctx;
                hm.starts[i] = static_cast<uint32_t>(i);
                hm.indices[i] = static_cast<uint32_t>(i);
                if (ctx > max_ctx_len) max_ctx_len = ctx;
                std::memcpy(hm.tables + i * max_blocks_per_seq, bt, info.block_count * sizeof(int32_t));
            }
            hm.starts[Bk] = static_cast<uint32_t>(Bk);

            check_cuda(cudaMemcpyAsync(ws.d_mtp_step_meta.ptr, stage, step_bytes,
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp propose step meta");

            const uint32_t* prev_toks = (k == 0)
                ? nullptr
                : (mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k - 1) * B_mtp);
            const int32_t* hsrc_dev = (k == 0) ? ws.d_mtp_step_hsrc.as<int32_t>() : nullptr;
            const fp16* direct_in = (k == 0) ? nullptr : mtp.out_hidden[(k - 1) & 1].as<fp16>();
            fp16* next_out = (k + 1 < max_mtp_drafts) ? mtp.out_hidden[k & 1].as<fp16>() : nullptr;
            uint32_t* step_tok_out = mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k) * B_mtp;
            fp16* step_logits_out = any_mtp_stochastic
                ? (ws.d_draft_logits.as<fp16>() + static_cast<size_t>(k) * B_mtp * V)
                : nullptr;

            qwen4_mtp::Engine::DraftPenaltyArgs pen_args{};
            pen_args.gen_counts_pool = st.penalty_state.gen_counts.template as<uint32_t>();
            pen_args.prompt_seen_pool = st.penalty_state.prompt_seen.template as<uint32_t>();
            pen_args.row_seq_slots = ws.d_mtp_step_slots.as<int32_t>();
            pen_args.inline_tokens = (k > 0) ? mtp.d_draft_tokens.as<uint32_t>() : nullptr;
            pen_args.row_inline_offsets = (k > 0) ? ws.d_mtp_inline_offsets.as<uint32_t>() : nullptr;
            pen_args.mask_words = st.penalty_state.mask_words;
            pen_args.single_seq_slot = false;
            pen_args.single_inline_count = static_cast<int>(k);
            pen_args.inline_stride = static_cast<int>(B_mtp);

            const bool sparse = q4.qsa_active && max_ctx_len > static_cast<uint32_t>(q4.qsa_sparse_threshold);
            StepMetadata dm(ws.d_mtp_step_meta.ptr, Bk, Bk, Bk);
            mtp.run_layer_forward_explicit(
                st, q4, dm, ws.d_mtp_step_slots.as<int32_t>(),
                static_cast<int>(Bk), static_cast<int>(Bk), static_cast<int>(max_blocks_per_seq),
                sparse, 1, prev_toks, hsrc_dev, direct_in, next_out,
                static_cast<int>(Bk), step_tok_out, nullptr, nullptr, nullptr, step_logits_out,
                &sample_ws, &pen_args);
        }
    }
};

} // namespace qwen4_spec
