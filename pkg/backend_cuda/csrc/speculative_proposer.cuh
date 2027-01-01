#pragma once

#include "qwen4_ngram.cuh"

namespace qwen4_spec {

using fp16 = __half;

// Batch graphs consume device memory outside the working pool. Replace cold
// shapes individually and fall back only for stages that have not launched.
template<class Key, class Entry, class Hash>
struct RoundGraphCache {
    uint64_t& captures;
    uint64_t& replays;
    std::unordered_map<Key, Entry, Hash> entries{};
    uint64_t clock = 0;

    void clear() { entries.clear(); }

    template<class Pred>
    void erase_if(Pred pred) {
        for (auto it = entries.begin(); it != entries.end(); ) {
            if (pred(it->first, it->second)) {
                it = entries.erase(it);
            } else {
                ++it;
            }
        }
    }

    Entry* get(const Key& key) {
        auto it = entries.find(key);
        if (it == entries.end()) {
            constexpr size_t reserve = 512ULL << 20;
            size_t free_bytes, total_bytes;
            check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "query VRAM for speculative graph");
            if (entries.size() >= 64 || (free_bytes < reserve && !entries.empty())) {
                auto oldest = std::min_element(entries.begin(), entries.end(),
                    [](const auto& a, const auto& b) { return a.second.last_use < b.second.last_use; });
                entries.erase(oldest);
            }
            it = entries.try_emplace(key).first;
        }
        it->second.last_use = ++clock;
        return &it->second;
    }

    template<class Warm, class Launch>
    bool prepare(Entry*& entry, GraphEntry& stage, cudaStream_t stream, Warm warm, Launch launch) {
        if (stage.exec) {
            __atomic_fetch_add(&replays, 1ULL, __ATOMIC_RELAXED);
            return false;
        }
        warm();
        stage = GraphEntry::capture(stream, launch, /*allow_oom=*/true);
        if (!stage.exec) {
            // Never leave an empty shape for the next low-memory replacement.
            auto it = std::find_if(entries.begin(), entries.end(),
                [entry](const auto& item) { return &item.second == entry; });
            entries.erase(it);
            entry = nullptr;
            return false;
        }
        __atomic_fetch_add(&captures, 1ULL, __ATOMIC_RELAXED);
        return true;
    }
};

} // namespace qwen4_spec

namespace speculative {
// The host matcher needs only the proposals. Reuse the round's output staging
// until the verifier has masks, then launch sampling and commit in stream order.
struct MaskedVerify {
    std::function<void()> finish;

    template<class State>
    void stage(State& st, cudaEvent_t proposed, cudaEvent_t ready, void* host, const void* device,
               size_t drafts, size_t rows, int vocab) {
        const size_t bytes = rows * ((vocab + 31u) / 32u) * sizeof(uint32_t);
        st.slots[0].logit_masks.ensure(bytes);
        st.d_logit_masks.ensure(bytes);
        check_cuda(cudaStreamWaitEvent(st.copy_stream, proposed, 0), "wait for proposals");
        check_cuda(cudaMemcpyAsync(host, device, drafts * sizeof(uint32_t), cudaMemcpyDeviceToHost,
                                   st.copy_stream), "read proposals");
        check_cuda(cudaEventRecord(ready, st.copy_stream), "record proposal copy");
    }

    template<class Seq>
    static void validate_first_rows(const std::vector<Seq>& seqs, const uint32_t* masks, uint32_t vocab) {
        const size_t stride = (vocab + 31u) / 32u;
        const uint32_t tail_mask = UINT32_MAX >> (stride * 32u - vocab);
        // After a rejected proposal the remaining rows can be empty.
        for (const auto& seq : seqs) {
            if (!(masks[stride - 1] & tail_mask) &&
                std::none_of(masks, masks + stride - 1, [](uint32_t word) { return word != 0; })) {
                throw std::runtime_error("speculative mask first row has zero allowed tokens");
            }
            masks += stride * (seq.drafts + 1u);
        }
    }

    template<class Scalar = __half, class State>
    void resume(State& st, const uint32_t* masks, size_t words, int rows, int vocab, bool& poisoned) {
        if (!finish && !words) return;
        if (!finish || !masks || words != static_cast<size_t>(rows) * ((vocab + 31u) / 32u)) {
            throw std::runtime_error("speculative mask shape mismatch");
        }
        if (st.eagle_rounds) validate_first_rows(st.eagle_rounds->seqs, masks, vocab);
        else if (st.qwen4_dflash2_rounds) validate_first_rows(st.qwen4_dflash2_rounds->pending_seqs, masks, vocab);
        else validate_first_rows(st.qwen4_mtp_rounds->pending_seqs, masks, vocab);
        const size_t bytes = words * sizeof(uint32_t);
        auto& slot = st.slots[0];
        std::memcpy(slot.logit_masks.ptr, masks, bytes);
        // Mask errors above can be retried. A partially launched verifier cannot.
        try {
            // The proposal download is complete. Upload masks while the target is still running.
            check_cuda(cudaMemcpyAsync(st.d_logit_masks.ptr, slot.logit_masks.ptr, bytes, cudaMemcpyHostToDevice,
                                       st.copy_stream), "upload verification masks");
            check_cuda(cudaEventRecord(slot.copied, st.copy_stream), "record verification mask upload");
            check_cuda(cudaStreamWaitEvent(st.stream, slot.copied, 0), "wait for verification masks");
            dim3 grid(rows, std::min(32, 1 + (vocab - 1) / 256));
            perfuse_logit_mask::apply_logit_mask_kernel<Scalar><<<grid, 256, 0, st.stream>>>(
                st.logits_buf.template as<Scalar>(), st.d_logit_masks.template as<uint32_t>(),
                nullptr, rows, vocab);
            check_cuda(cudaGetLastError(), "mask verification rows");
            finish();
        } catch (...) {
            finish = {};
            poisoned = true;
            throw;
        }
        finish = {};
    }
};
} // namespace speculative

namespace qwen4_spec {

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

// Rolls a per-channel conv1d state buffer forward by A accepted tokens.
template <int MAX_STATE>
__device__ __forceinline__ void roll_conv_state(
    fp16* __restrict__ st,
    const fp16* __restrict__ inp,
    int A,
    int CH,
    int c,
    int state_len
) {
    fp16 old_st[MAX_STATE];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : inp[static_cast<size_t>(idx) * CH + c];
    }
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
    roll_conv_state<8>(st, inp, A, CH, c, state_len);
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
    roll_conv_state<16>(st, inp, A, CH, c, state_len);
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

#if defined(__HIP_PLATFORM_AMD__)
inline void ple_batch_gather_cb(void* userdata) {
#else
inline void CUDART_CB ple_batch_gather_cb(void* userdata) {
#endif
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
// Shared Round Metadata, Validation & Commit Helpers (MTP + DFlash2)
// ============================================================================

struct RoundProgress {
    uint32_t length = 0;
    uint32_t anchor = 0;
    uint32_t period = 0;
};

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

    bool seeded_stochastic() const {
        return stochastic && raw_sampling.seed != 0;
    }
};

struct SpecBatchRules {
    uint32_t max_auto_drafts = MAX_MTP_DRAFTS;
    const std::vector<uint8_t>* mtp_carry_valid = nullptr; // non-null => MTP mode; null => DFlash2 mode
    bool wide = false;
};

struct BatchRoundSummary {
    uint32_t total_rows = 0;
    uint32_t total_drafts = 0;
    uint32_t max_blocks_per_seq = 0;
    uint32_t max_ctx_len = 0;
    uint32_t max_q_len = 0;
    uint32_t wide_known_period = 0;
    size_t block_seq_count = 0;
    bool uniform_widths = true;
};

inline void refresh_gdn_ptrs(
    const qwen4::Engine& q4,
    PinnedBuf& h_rec,
    PinnedBuf& h_conv,
    DeviceBuf& d_rec,
    DeviceBuf& d_conv,
    cudaStream_t stream
) {
    const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);
    if (ngdn == 0) return;
    auto** rec_ptrs = h_rec.as<float*>();
    auto** conv_ptrs = h_conv.as<fp16*>();
    for (size_t g = 0; g < ngdn; ++g) {
        rec_ptrs[g] = q4.gdn_rec_states[g].as<float>();
        conv_ptrs[g] = q4.gdn_conv_states[g].as<fp16>();
    }
    check_cuda(cudaMemcpyAsync(d_rec.ptr, h_rec.ptr, ngdn * sizeof(float*),
                               cudaMemcpyHostToDevice, stream), "upload round gdn rec ptrs");
    check_cuda(cudaMemcpyAsync(d_conv.ptr, h_conv.ptr, ngdn * sizeof(fp16*),
                               cudaMemcpyHostToDevice, stream), "upload round gdn conv ptrs");
}

inline void validate_submit_step_common(
    const qwen4::Engine& q4,
    const std::vector<RoundProgress>& progress,
    const std::vector<uint8_t>* carry_valid,
    const char* mode_name,
    const uint32_t* positions_ptr,
    const uint32_t* query_starts_ptr,
    const uint32_t* context_lens_ptr,
    const uint64_t* seq_ids_ptr,
    size_t num_seqs,
    const std::vector<uint8_t>& vision_seqs
) {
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
                    throw std::runtime_error(
                        std::string("submit_step in ") + mode_name + " rounds mode requires contiguous token positions");
                }
            }
            if (context_lens_ptr[s] != start_pos + q_len) {
                throw std::runtime_error(
                    std::string("submit_step in ") + mode_name + " rounds mode requires context_len == start_pos + q_len");
            }
        }
        if (start_kv_pos > 0) {
            const int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (carry_valid &&
                (slot < 0 || static_cast<size_t>(slot) >= carry_valid->size() || !(*carry_valid)[slot])) {
                throw std::runtime_error(
                    std::string("submit_step in ") + mode_name + " rounds mode received unprimed sequence at position > 0");
            }
            if (slot < 0 || static_cast<size_t>(slot) >= progress.size() || progress[slot].length != start_kv_pos) {
                throw std::runtime_error(
                    std::string("submit_step in ") + mode_name + " rounds mode position does not match committed length");
            }
        }
    }
}

template <typename State>
inline BatchRoundSummary validate_spec_batch(
    const State& st,
    const qwen4::Engine& q4,
    const std::vector<RoundProgress>& progress,
    const SpecBatchRules& rules,
    const PerfuseCudaSpecSeq* seqs_ptr,
    size_t B,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    const uint32_t* ext_drafts_ptr,
    size_t ext_drafts_len,
    std::vector<ProposalSeqInfo>& infos
) {
    infos.assign(B, ProposalSeqInfo{});
    BatchRoundSummary sum{};
    const bool mtp_mode = (rules.mtp_carry_valid != nullptr);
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
        if (!mtp_mode && in.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_MTP) {
            throw std::runtime_error("submit_speculative_round MTP proposer is not available when DFlash2 is enabled");
        }
        if (in.drafts == 0 || in.drafts > MAX_SPEC_DRAFTS) {
            throw std::runtime_error("submit_speculative_round draft width must be in 1..32");
        }
        if (in.proposer_kind != PERFUSE_CUDA_SPEC_PROPOSER_BLOCK && !rules.wide && in.drafts > rules.max_auto_drafts) {
            throw std::runtime_error(mtp_mode
                ? "submit_speculative_round MTP/AUTO draft width must be in 1..7"
                : "submit_speculative_round DFlash2 draft width exceeds block_size - 1");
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
        if (mtp_mode &&
            (static_cast<size_t>(seq_slot) >= rules.mtp_carry_valid->size() || !(*rules.mtp_carry_valid)[seq_slot])) {
            throw std::runtime_error("submit_speculative_round sequence lacks initialized MTP carry_hidden");
        }
        if (static_cast<size_t>(seq_slot) >= progress.size() || progress[seq_slot].length != in.kv_position) {
            throw std::runtime_error("submit_speculative_round kv_position does not match committed length");
        }
        if (rules.wide) {
            if (!progress[seq_slot].period || progress[seq_slot].anchor != in.anchor) {
                throw std::runtime_error("wide suffix requires a matching anchor and history");
            }
            sum.wide_known_period = progress[seq_slot].period;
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
            ++sum.block_seq_count;
        }
        if (s > 0 && in.drafts != infos[0].drafts) sum.uniform_widths = false;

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
        info.query_start = sum.total_rows;
        info.draft_offset = sum.total_drafts;
        info.raw_sampling = in.sampling;
        info.stochastic = (in.sampling.temperature > 0.0f);

        sum.total_rows += K_rows;
        sum.total_drafts += in.drafts;
        if (in.block_count > sum.max_blocks_per_seq) sum.max_blocks_per_seq = in.block_count;
        if (static_cast<uint32_t>(end_ctx) > sum.max_ctx_len) sum.max_ctx_len = static_cast<uint32_t>(end_ctx);
        if (K_rows > sum.max_q_len) sum.max_q_len = K_rows;
    }
    return sum;
}

inline void stage_batch_ple_async(
    const qwen4::Engine& q4,
    BatchPleWorkItem& pw,
    const std::vector<ProposalSeqInfo>& infos,
    const void* d_drafts_ptr,
    size_t total_drafts,
    PinnedBuf& h_drafts_ple,
    PinnedBuf& h_ple_packed,
    DeviceBuf& d_ple_packed,
    size_t ple_bytes,
    cudaEvent_t ev_draft_done,
    cudaEvent_t ev_ple_ready
) {
    const size_t B = infos.size();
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
    check_cuda(cudaStreamWaitEvent(q4.ple_stream, ev_draft_done, 0), "ple wait batch draft");
    check_cuda(cudaMemcpyAsync(h_drafts_ple.ptr, d_drafts_ptr,
                               total_drafts * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, q4.ple_stream), "download batch drafts for ple");
    check_cuda(cudaLaunchHostFunc(q4.ple_stream, ple_batch_gather_cb, &pw), "launch batch ple gather");
    check_cuda(cudaMemcpyAsync(d_ple_packed.ptr, h_ple_packed.ptr, ple_bytes,
                               cudaMemcpyHostToDevice, q4.ple_stream), "upload batch ple packed");
    check_cuda(cudaEventRecord(ev_ple_ready, q4.ple_stream), "record batch ple ready");
}

inline void launch_recurrent_commit_batch(
    cudaStream_t stream,
    qwen4::Engine& q4,
    const qwen4::VerifyCapture& vc,
    float* const* d_gdn_rec_ptrs,
    fp16* const* d_gdn_conv_ptrs,
    const uint32_t* query_starts,
    const int32_t* seq_slots,
    const uint32_t* accept_counts,
    size_t B
) {
    if (q4.num_gdn_layers > 0) {
        const int NV = static_cast<int>(q4.cfg.linear_num_value_heads);
        const int NK = static_cast<int>(q4.cfg.linear_num_key_heads);
        const int gdn_conv_state_len = static_cast<int>(q4.cfg.linear_conv_kernel_dim - 1);
        gdn_commit_replay_batch_d128_kernel
            <<<dim3(4, NV, static_cast<unsigned>(B * q4.num_gdn_layers)), dim3(32, 4), 0, stream>>>(
            vc.saved_gdn_qkv_conv, vc.saved_gdn_beta, vc.saved_gdn_g,
            d_gdn_rec_ptrs, query_starts, seq_slots, accept_counts,
            static_cast<int>(B), vc.max_k, NK, NV);
        check_cuda(cudaGetLastError(), "gdn_commit_replay_batch_d128_kernel");

        gdn_conv_commit_batch_kernel
            <<<dim3(static_cast<unsigned>(B * q4.num_gdn_layers), (q4.fdim_qkv + 255) / 256), 256, 0, stream>>>(
            vc.saved_gdn_qkv_raw, d_gdn_conv_ptrs, query_starts, seq_slots, accept_counts,
            static_cast<int>(B), vc.max_k, q4.fdim_qkv, gdn_conv_state_len);
        check_cuda(cudaGetLastError(), "gdn_conv_commit_batch_kernel");
    }

    if (q4.has_ple) {
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        ple_conv_commit_batch_kernel
            <<<dim3(static_cast<unsigned>(B), (HC_H + 255) / 256), 256, 0, stream>>>(
            q4.ple_normed_conv.as<fp16>(), q4.ple_conv_state.as<fp16>(),
            query_starts, seq_slots, accept_counts,
            HC_H, q4.ple_conv_state_len);
        check_cuda(cudaGetLastError(), "ple_conv_commit_batch_kernel");
    }
}

inline void advance_ple_host_history(
    qwen4::Engine& q4,
    int seq_slot,
    uint32_t anchor,
    const uint32_t* seq_toks,
    uint32_t accept_count
) {
    if (!q4.has_ple) return;
    auto& hist = q4.ple_hist_pool[seq_slot];
    const size_t ctx = hist.size();
    if (ctx == 0) return;
    for (uint32_t step = 0; step < accept_count; ++step) {
        const int64_t tok = (step == 0u) ? static_cast<int64_t>(anchor)
                                         : static_cast<int64_t>(seq_toks[step - 1u]);
        for (size_t i = 0; i + 1 < ctx; ++i) hist[i] = hist[i + 1];
        hist[ctx - 1] = tok;
    }
}

inline void copy_round_outputs(
    const std::vector<ProposalSeqInfo>& metas,
    const uint32_t* h_toks,
    const uint32_t* h_cnts,
    const uint32_t* h_pers,
    uint32_t* out_tokens,
    uint32_t* out_counts,
    uint32_t* out_suffix_ready,
    size_t out_suffix_ready_len
) {
    const size_t B = metas.size();
    // Both verifiers zero the unused tail of each packed sequence on device.
    const auto& last = metas.back();
    std::copy_n(h_toks, last.query_start + last.drafts + 1u, out_tokens);
    std::copy_n(h_cnts, B, out_counts);
    if (out_suffix_ready_len > 0) {
        for (size_t s = 0; s < B; ++s) {
            out_suffix_ready[s] = (h_pers && h_pers[s] != 0u) ? 1u : 0u;
        }
    }
}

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
    // When draft_head is enabled, cold full-vocab rounds use d_full_draft_logits so
    // growing it never invalidates warm subset graphs.
    DeviceBuf d_draft_logits;
    DeviceBuf d_full_draft_logits;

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
    // Draft widths are sorted descending. Only the tail can leave the active batch.
    static size_t active_count(const std::vector<ProposalSeqInfo>& seqs,
                               const std::vector<int>& order, size_t count, uint32_t step) {
        while (count > 1 && seqs[order[count - 1]].drafts <= step) --count;
        return count;
    }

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
        if (h_uv.draft_params) {
            const size_t total_mtp_slots = static_cast<size_t>(max_mtp_drafts) * B_mtp;
            for (size_t i = 0; i < total_mtp_slots; ++i) {
                h_uv.draft_params[i] = {0ULL, 0ULL, 0.0f, 1.0f, 0U, 0.0f, 0.0f, 1.0f};
            }
        }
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

        size_t Bk = B_mtp;
        for (uint32_t k = 0; k < max_mtp_drafts; ++k) {
            Bk = active_count(seqs, mtp_order, Bk, k);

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
                    if (h_uv.draft_params) {
                        h_uv.draft_params[static_cast<size_t>(k) * B_mtp + i] = hm.sampling[i];
                    }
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
        const SamplingWorkspaceView& sample_ws,
        fp16* draft_logits_dev
    ) {
        const size_t B_mtp = mtp_order.size();
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const size_t logit_stride = (draft_head && draft_head->active_blocks > 0)
            ? static_cast<size_t>(draft_head->active_blocks * 128)
            : static_cast<size_t>(V);
        fp16* draft_logits_base = draft_logits_dev ? draft_logits_dev : ws.d_draft_logits.as<fp16>();

        size_t Bk = B_mtp;
        for (uint32_t k = 0; k < max_mtp_drafts; ++k) {
            Bk = active_count(seqs, mtp_order, Bk, k);

            const uint32_t* prev_toks = (k == 0)
                ? nullptr
                : (mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k - 1) * B_mtp);
            const int32_t* hsrc_dev = (k == 0) ? d_uv.mtp_step_hsrc : nullptr;
            const fp16* direct_in = (k == 0) ? nullptr : mtp.out_hidden[(k - 1) & 1].as<fp16>();
            fp16* next_out = (k + 1 < max_mtp_drafts) ? mtp.out_hidden[k & 1].as<fp16>() : nullptr;
            uint32_t* step_tok_out = mtp.d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k) * B_mtp;
            fp16* step_logits_out = any_mtp_stochastic
                ? (draft_logits_base + static_cast<size_t>(k) * B_mtp * logit_stride)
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
