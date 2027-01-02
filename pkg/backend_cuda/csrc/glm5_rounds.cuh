#pragma once

#include "glm5_mtp.cuh"

namespace glm5 {

constexpr int round_rows = 4;
constexpr int round_kda_layers = layer_count - layer_count / 4;

struct RoundResult {
    uint32_t tokens[round_rows];
    uint32_t drafted;
    int count, next_rows;
    uint8_t accepted[round_rows];
};

struct RoundSampling {
    GpuSamplingParams target[round_rows], draft[round_rows - 1];
    SpecVerifyRowDesc desc[round_rows];
    FilteredDistState filtered[round_rows - 1];
};

// Full-vocabulary drafts already computed the exact top-p cutoff, tie index and mass.
// Keep the logits for O(1) q(d) and residual draws. Other top-k modes use the general path.
__global__ void sample_full_draft(const __half* q, RoundSampling* params, int i, uint32_t* draft) {
    sample_logits_row_impl<__half, false>(q, params->draft + i, nullptr, nullptr, draft, 1,
        vocab, 0, nullptr, nullptr, 0, true, params->filtered + i);
}

__global__ void verify_full_drafts(const __half* p, const __half* q, const uint32_t* drafts,
                                   const RoundSampling* params, int rows, RoundResult* d) {
    speculative_verify_row_impl<__half, false>(p, params->target, params->desc, drafts, q,
        params->draft, nullptr, d->tokens, d->accepted, rows, vocab, nullptr, nullptr, 0, true,
        nullptr, nullptr, 0, nullptr, nullptr, 0, params->filtered);
}

__global__ void prepare_round(RoundSampling* params, GpuSamplingParams base, uint64_t draft_step, int rows) {
    int i = threadIdx.x;
    int draft = i + 1 < rows ? i : -1;
    params->desc[i] = {0, draft, draft, 0};
    params->target[i] = base;
    params->target[i].step += i;
    if (draft >= 0) {
        base.seed ^= qwen4_spec::DRAFT_SEED_SALT;
        base.step = draft_step + i;
        params->draft[i] = base;
    }
}

__global__ void record_history(uint32_t* history, const uint32_t* tokens, int rows, const uint32_t* prev) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    int32_t id = static_cast<int32_t>(tokens[i]);
    history[i] = id < 0 ? prev[~id] : tokens[i];
}

__global__ void greedy_rows(const __half* logits, int vocab, RoundResult* result) {
    __shared__ float values[256];
    __shared__ uint32_t ids[256];
    row_argmax_256(logits + blockIdx.x * vocab, vocab, values, ids);
    if (!threadIdx.x) result->tokens[blockIdx.x] = ids[0];
}

// With rows == 0, prime a cold round. Otherwise the correction/bonus is
// the next anchor. Prepare its drafts now so a miss costs one target row
// on the next submit, without a host wait between proposal and verification.
__global__ void plan_round(uint32_t* history, int capacity, int pos, uint32_t anchor,
                           int rows, RoundResult* result, StopTokenSet stop, bool mtp = false, bool sampled = false) {
    __shared__ int accepted;
    __shared__ uint32_t best;
    if (!threadIdx.x) {
        int n = 0;
        if (rows) {
            if (mtp) result->next_rows = rows;
            // Exclude padding on cold starts and shortened history matches.
            result->drafted = min(rows, result->next_rows) - 1;
            n = 1;
            while (n < rows && n < result->next_rows && !stop.contains(result->tokens[n-1]) &&
                   (sampled ? result->accepted[n-1] : result->tokens[n-1] == history[pos+n])) ++n;
            for (int i = n; i < round_rows; ++i) result->tokens[i] = 0;
        }
        result->count = accepted = n;
        result->next_rows = 0;
        best = 0;
    }
    __syncthreads();
    if (mtp) return;
    pos += accepted;
    if (accepted) anchor = result->tokens[accepted-1];
    if (pos >= capacity || (accepted && stop.contains(anchor))) return;

    // Rank exact suffixes by length, breaking ties in favor of the latest.
    constexpr int window = 32768;
    uint32_t score = 0;
    for (int period = threadIdx.x + 1; period <= window && period < pos; period += blockDim.x) {
        int end = pos - period;
        if (history[end] != anchor) continue;
        int len = 1;
        while (len < 24 && len <= end && history[end-len] == history[pos-len]) ++len;
        if (len >= 2) score = max(score, (uint32_t(len) << 16) | uint32_t(window-period));
        if (len == 24) break;
    }
    if (score) atomicMax(&best, score);
    __syncthreads();
    if (!threadIdx.x) {
        int period = best ? window - int(best & 0xffffu) : 1;
        int width = min(round_rows, capacity-pos);
        history[pos] = anchor;
        // Overlapping continuations repeat the already known period.
        for (int i = 1; i < width; ++i) history[pos+i] = history[pos+i-period];
        result->next_rows = best ? min(width, int(best >> 16)) : 1;
    }
}

__global__ void commit_round(const RoundResult* result, int slot, uint32_t anchor,
                             uint32_t* counts, uint32_t* seen, int words) {
    penalty_commit_seq_round(slot, result->tokens, result->count, true, anchor, counts, seen, vocab, words);
}

struct RoundStates {
    void* dst[round_kda_layers];
};

constexpr size_t round_layer_bytes = (round_rows-1) * Kda::slot_bytes;
static_assert(Kda::slot_bytes % sizeof(uint4) == 0);

// KDA writes the last state in place. MLA masks all uncommitted rows.
__global__ void restore_states(RoundStates states, const uint8_t* snapshots, int rows,
                               const RoundResult* result) {
    int count = result->count;
    if (count == rows) return;
    int layer = blockIdx.y;
    auto* dst = static_cast<uint4*>(states.dst[layer]);
    auto* src = reinterpret_cast<const uint4*>(snapshots + layer * round_layer_bytes +
                                                (count-1) * Kda::slot_bytes);
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < Kda::slot_bytes / sizeof(uint4)) dst[i] = src[i];
}

struct Rounds {
    bool pending = false, poisoned = false;
    uint32_t ticket = 0;
    int slot = -1, pos = 0, requested = 0;
    DeviceBuf history, logits, result, snapshots;
    DeviceBuf sampling, draft_logits;
    std::unordered_map<uint64_t, uint64_t> draft_steps;
    uint64_t unseeded_draft_step = 0;
    qwen4_spec::ProposalSeqInfo seq;
    PinnedBuf host;
    std::unique_ptr<Mtp> mtp;

    template<class S>
    void remember(S& st, const uint32_t* tokens, int rows, int sl, int start, const uint32_t* prev) {
        size_t capacity = st.cfg.max_seq_len;
        history.ensure(max_sequences * capacity * sizeof(uint32_t));
        record_history<<<(rows+255)/256, 256, 0, st.stream>>>(
            history.as<uint32_t>() + sl * capacity + start, tokens, rows, prev);
        check_cuda(cudaGetLastError(), "record GLM history");
        if (slot == sl) slot = -1;
    }

    template<class S>
    RoundStates verify(S& st, const uint32_t* input, int rows, const int32_t* tables) {
        RoundStates states{};
        struct Bindings {
            Kda* layers[round_kda_layers]{};
            ~Bindings() {
                for (auto* layer : layers) if (layer) layer->snapshots = nullptr;
            }
        } bound;
        if (rows > 1) {
            int k = 0;
            for (int i = 0; i < layer_count; ++i) {
                if (i % 4 == 3) continue;
                auto& layer = st.glm.layers[i].kda;
                states.dst[k] = layer.slot_data(slot);
                bound.layers[k] = &layer;
                layer.snapshots = snapshots.as<uint8_t>() + k * round_layer_bytes;
                ++k;
            }
        }
        const Segment single{slot, pos, 0, rows, tables};
        st.glm.forward(st, input, rows, &single, 1, nullptr, rows, logits.as<__half>());
        return states;
    }

    template<class S>
    void propose(S& st, uint32_t* input, int rows, const int32_t* tables) {
        auto* params = sampling.as<RoundSampling>();
        if (seq.stochastic)
            prepare_round<<<1, rows, 0, st.stream>>>(params, qwen4_spec::verify_sampling(seq),
                                                     seq.draft_rng_step_base, rows);
        nextn::set_anchor<<<1, 1, 0, st.stream>>>(input, seq.anchor);
        for (int i = 0; i < rows - 1; ++i) {
            auto* hidden = i ? mtp->hidden.as<__half>() : mtp->last(slot);
            auto* q = seq.stochastic ? draft_logits.as<__half>() + i * vocab : logits.as<__half>();
            auto* draft = input + i + 1;
            mtp->run(st, input + i, hidden, 1, slot, pos + i - 1, tables, q);
            if (seq.stochastic) {
                mask_padding<<<1, 32, 0, st.stream>>>(q);
                if (!seq.raw_sampling.top_k) {
                    sample_full_draft<<<1, 256, 0, st.stream>>>(q, params, i, draft);
                    check_cuda(cudaGetLastError(), "sample GLM NextN proposal");
                    continue;
                }
                const auto ws = st.ensure_draft_sampling_workspace(rows - 1);
                check_cuda(launch_sample_logits(st.stream, q, params->draft + i, draft, 1, vocab, &ws),
                           "sample GLM NextN proposal");
            } else nextn::propose<<<1, 256, 0, st.stream>>>(q, draft);
        }
    }

    template<class S>
    void accept(S& st, uint32_t* h, int rows, RoundResult* d, bool paged) {
        if (seq.stochastic && !seq.raw_sampling.top_k) {
            verify_full_drafts<<<rows, 256, 0, st.stream>>>(logits.as<__half>(), draft_logits.as<__half>(),
                h + pos + 1, sampling.as<RoundSampling>(), rows, d);
            check_cuda(cudaGetLastError(), "verify GLM NextN proposals");
        } else if (seq.stochastic) {
            auto* params = sampling.as<RoundSampling>();
            const auto p_ws = st.ensure_sampling_workspace(rows);
            const auto q_ws = st.ensure_draft_sampling_workspace(rows - 1);
            check_cuda(launch_speculative_verify(st.stream, logits.as<__half>(), params->target, params->desc,
                h + pos + 1, draft_logits.as<__half>(), params->draft, nullptr, d->tokens, d->accepted,
                rows, vocab, rows - 1, &p_ws, &q_ws), "verify GLM NextN proposals");
        } else greedy_rows<<<rows, 256, 0, st.stream>>>(logits.as<__half>(), vocab, d);
        plan_round<<<1, 256, 0, st.stream>>>(h, st.cfg.max_seq_len, pos, 0, rows, d, st.stop_eos,
                                             bool(mtp), seq.stochastic);
        if (paged) commit_round<<<1, 1, 0, st.stream>>>(d, slot, seq.anchor,
            st.penalty_state.gen_counts.template as<uint32_t>(), st.penalty_state.prompt_seen.template as<uint32_t>(),
            st.penalty_state.mask_words);
    }

    template<class S>
    uint32_t submit(S& st, bool busy, const PerfuseCudaSpecSeq* seqs, size_t batch,
                    const int32_t* blocks, size_t block_count, const uint32_t*, size_t external_len,
                    uint32_t*, size_t proposal_len, bool& mutated) {
        if (pending || poisoned || busy) throw std::runtime_error("GLM engine is not idle");
        if (!seqs || batch != 1 || external_len || proposal_len)
            throw std::runtime_error("GLM requires one unmasked sequence");
        const auto& s = seqs[0];
        st.validate_sampling_params(s.sampling);
        if (s.proposer_kind != PERFUSE_CUDA_SPEC_PROPOSER_AUTO || s.adapter_id ||
            (!mtp && s.sampling.temperature != 0) || s.sampling.presence_penalty != 0 ||
            s.sampling.frequency_penalty != 0 || s.sampling.repetition_penalty != 1)
            throw std::runtime_error("unsupported GLM speculative sampling");
        int sl = st.penalty_state.standalone_seq_map.at(s.seq_id);
        if (!s.drafts || s.drafts >= round_rows || !s.kv_position || s.kv_position != s.rope_position ||
            uint64_t(s.kv_position) + s.drafts >= st.cfg.max_seq_len || s.anchor >= st.cfg.vocab_size ||
            sl < 0 || sl >= max_sequences || st.glm.length[sl] != int(s.kv_position) || !history.ptr)
            throw std::runtime_error("invalid GLM draft width, anchor or position");

        host.ensure(sizeof(RoundResult));
        result.ensure(sizeof(RoundResult));
        logits.ensure(size_t(round_rows) * st.cfg.vocab_size * sizeof(__half));
        auto* last = host.as<RoundResult>();
        bool warm = !mtp && slot == sl && seq.seq_id == s.seq_id && pos + last->count == int(s.kv_position) &&
                    last->next_rows && last->tokens[last->count-1] == s.anchor;
        requested = s.drafts + 1;
        int rows = warm ? std::min(requested, last->next_rows) : requested;
        if (rows > 1) snapshots.ensure(round_kda_layers * round_layer_bytes);
        const int32_t* tables = mtp && st.glm_paged() ? mtp->upload_tables(st, s, blocks, block_count) : nullptr;
        seq = {};
        seq.seq_id = s.seq_id;
        seq.anchor = s.anchor;
        seq.drafts = rows - 1;
        seq.raw_sampling = s.sampling;
        seq.stochastic = s.sampling.temperature > 0;
        if (seq.stochastic) {
            sampling.ensure(sizeof(RoundSampling));
            draft_logits.ensure(size_t(round_rows - 1) * vocab * sizeof(__half));
            qwen4_spec::reserve_round_rng(st, seq, draft_steps, unseeded_draft_step, seq.drafts);
        }
        slot = sl;
        pos = s.kv_position;
        st.last_count = 0;
        mutated = poisoned = true;
        auto* h = history.as<uint32_t>() + size_t(slot) * st.cfg.max_seq_len;
        auto* d = result.as<RoundResult>();
        if (mtp) propose(st, h + pos, rows, tables);
        else if (!warm)
            plan_round<<<1, 256, 0, st.stream>>>(h, st.cfg.max_seq_len, pos, s.anchor, 0, d, st.stop_eos);
        auto states = verify(st, h+pos, rows, tables);
        accept(st, h, rows, d, tables != nullptr);
        if (mtp) {
            // Replace speculative KV with target-conditioned pairs. Rejected rows are overwritten next round.
            auto* target = st.glm.input.template as<__half>();
            mtp->run(st, h + pos + 1, target, rows - 1, slot, pos, tables);
            nextn::save_hidden<<<width / 256, 256, 0, st.stream>>>(target, &d->count, mtp->last(slot));
        }
        if (rows > 1) {
            dim3 grid((Kda::slot_bytes / sizeof(uint4) + 255) / 256, round_kda_layers);
            restore_states<<<grid, 256, 0, st.stream>>>(states, snapshots.as<uint8_t>(), rows, d);
        }
        check_cuda(cudaGetLastError(), "verify GLM history drafts");
        check_cuda(cudaMemcpyAsync(host.ptr, d, sizeof(RoundResult), cudaMemcpyDeviceToHost, st.stream),
                   "download GLM round");
        check_cuda(cudaEventRecord(st.slots[0].copied, st.stream), "record GLM round");
        poisoned = false;
        pending = true;
        return ++ticket;
    }

    template<class S>
    void collect(S& st, uint32_t id, const uint32_t*, size_t words,
                 uint32_t* tokens, size_t token_len, uint32_t* counts, size_t count_len,
                 uint32_t* suffix, size_t suffix_len) {
        if (!pending || id != ticket) throw std::runtime_error("invalid or idle GLM round slot");
        if (words || !tokens || token_len < size_t(requested) || !counts || !count_len || (suffix_len && !suffix))
            throw std::runtime_error("invalid GLM round output buffers");
        auto rc = cudaEventSynchronize(st.slots[0].copied);
        pending = false;
        poisoned = rc != cudaSuccess;
        check_cuda(rc, "collect GLM round");
        const auto& out = *host.as<RoundResult>();
        if (seq.seeded_stochastic()) speculative::advance_seeded_step(st, seq.seq_id, seq.rng_step_base + out.count);
        st.last_step_drafts = {out.drafted > 0, out.drafted, uint32_t(out.count - 1), out.drafted};
        std::copy_n(out.tokens, requested, tokens);
        counts[0] = out.count;
        if (suffix_len) suffix[0] = out.next_rows > 1;
        if (st.penalty_state.standalone_seq_map.count(seq.seq_id)) st.glm.length[slot] = pos + out.count;
    }
};

} // namespace glm5
