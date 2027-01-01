#pragma once

#include "speculative_proposer.cuh"

namespace speculative {

// Preemption retains the RNG entry even after the slot is gone. Release erases it.
template <typename State>
inline void advance_seeded_step(State& st, uint64_t seq_id, uint64_t next) {
    auto it = st.sample_steps.find(seq_id);
    if (it != st.sample_steps.end()) it->second = std::max(it->second, next);
}

} // namespace speculative

namespace qwen4_spec {

// MTP draws once per draft; DFlash2 uses one selector step per block.
template <typename State>
inline void reserve_round_rng(State& st, ProposalSeqInfo& info,
                              std::unordered_map<uint64_t, uint64_t>& draft_steps,
                              uint64_t& unseeded_draft_step, uint32_t draws) {
    if (!info.stochastic) return;
    const auto seed = info.raw_sampling.seed;
    info.rng_seed = seed ? seed : st.random_seed;
    info.rng_step_base = seed ? st.sample_steps[info.seq_id] : st.unseeded_step;
    if (!seed) st.unseeded_step += info.drafts + 1;
    auto& step = seed ? draft_steps[info.seq_id] : unseeded_draft_step;
    info.draft_rng_step_base = step;
    step += draws;
}

inline GpuSamplingParams verify_sampling(const ProposalSeqInfo& info, uint32_t row = 0) {
    const auto& p = info.raw_sampling;
    return {info.rng_seed, info.stochastic ? info.rng_step_base + row : 0,
            info.stochastic ? p.temperature : 0.0f, info.stochastic ? p.top_p : 1.0f,
            info.stochastic ? p.top_k : 0u, p.presence_penalty, p.frequency_penalty, p.repetition_penalty};
}

template <typename Upload>
inline void stage_verify_sequence(Upload& upload, StepMetadata& meta, size_t s, const ProposalSeqInfo& info,
                                  const int32_t* blocks, uint32_t stride, uint32_t block_size) {
    upload.seq_slots[s] = info.seq_slot;
    upload.seq_resets[s] = 0;
    upload.kv_positions[s] = info.kv_position;
    upload.block_offsets[s] = static_cast<uint32_t>(s * stride);
    upload.draft_offsets[s] = info.draft_offset;
    upload.draft_widths[s] = info.drafts;
    upload.proposer_kinds[s] = static_cast<uint8_t>(info.proposer_kind);
    upload.ext_offsets[s] = info.proposal_offset;

    meta.starts[s] = info.query_start;
    meta.contexts[s] = info.kv_position + info.drafts + 1;
    const auto* table = blocks + info.block_offset;
    std::copy_n(table, info.block_count, meta.tables + s * stride);
    for (uint32_t i = 0; i <= info.drafts; ++i) {
        const uint32_t r = info.query_start + i;
        const uint32_t pos = info.kv_position + i;
        meta.tokens[r] = i ? ~(info.draft_offset + i - 1) : info.anchor;
        meta.positions[r] = info.rope_position + i;
        meta.slots[r] = table[pos / block_size] * static_cast<int32_t>(block_size) +
                        static_cast<int32_t>(pos % block_size);
    }
}

template <typename State>
inline bool commit_sequence(State& st, qwen4::Engine& q4, std::vector<RoundProgress>& progress,
                            const ProposalSeqInfo& m, const uint32_t* tokens, uint32_t count, uint32_t period) {
    if (m.seeded_stochastic()) {
        speculative::advance_seeded_step(st, m.seq_id, m.rng_step_base + count);
    }
    if (q4.find_seq_slot(m.seq_id) != m.seq_slot ||
        static_cast<size_t>(m.seq_slot) >= progress.size() ||
        progress[m.seq_slot].length != m.kv_position) return false;
    advance_ple_host_history(q4, m.seq_slot, m.anchor, tokens, count);
    const uint32_t next_len = m.kv_position + count;
    progress[m.seq_slot] = {next_len, tokens[count - 1], period};
    q4.set_committed_len(m.seq_id, next_len);
    return true;
}

template <typename State, typename Invalidate>
inline void commit_batch(State& st, qwen4::Engine& q4, std::vector<RoundProgress>& progress,
                         const std::vector<ProposalSeqInfo>& metas, const uint32_t* tokens,
                         const uint32_t* counts, const uint32_t* periods, Invalidate invalidate_all) {
    // Validate the entire batch before advancing any history or RNG state.
    for (size_t s = 0; s < metas.size(); ++s) {
        if (!counts[s] || counts[s] > metas[s].drafts + 1) {
            invalidate_all();
            throw std::runtime_error("speculative round returned invalid accept count");
        }
    }
    for (size_t s = 0; s < metas.size(); ++s) {
        commit_sequence(st, q4, progress, metas[s], tokens + metas[s].query_start,
                        counts[s], periods ? periods[s] : 0);
    }
}

} // namespace qwen4_spec
