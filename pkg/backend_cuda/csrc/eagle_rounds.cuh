#pragma once

#include "speculative_rounds.cuh"

namespace eagle {

// A managed round verifies [anchor, proposals...] in one causal target pass per batch.
// The implicit tree can run ahead by many rows. Retain the features of each private
// slot until its token actually leaves the queue, including across tree expansions.
__global__ void save_private_rows(const uint4* features, uint4* queued, const int* slots,
                                  int first, int packs) {
    int row = blockIdx.x, dst = slots[row] - first;
    for (int j = threadIdx.x; j < packs; j += blockDim.x)
        queued[dst*packs+j] = features[row*packs+j];
}

// Lane-local draft buffers can be overwritten by another request. Each live
// sequence owns a window of projected KV and the target rows yet to project.
struct Contexts {
    struct alignas(16) Header { int length; uint32_t tokens[max_round_drafts]; };
    uint4 *data, *keys, *values;
    int packs, kv_packs;

    __host__ __device__ size_t stride() const {
        return sizeof(Header)/sizeof(uint4) + (max_round_drafts+1)*packs + 2*window*kv_packs;
    }
    __device__ Header& header(int slot) const {
        return *reinterpret_cast<Header*>(data + slot*stride());
    }
    __device__ uint4* rows(int slot) const {
        return reinterpret_cast<uint4*>(&header(slot)+1);
    }
    __device__ uint4* kv(int slot) const {
        return rows(slot) + (max_round_drafts+1)*packs;
    }
};

__global__ void save_step_rows(const uint4* features, Contexts ctx, const int* slots,
                               const uint32_t* indices, const Tree* trees, int first) {
    int i = blockIdx.x, row = trees ? trees[i].last_slot - first : indices[i];
    auto* dst = ctx.rows(slots[i]);
    for (int j = threadIdx.x; j < ctx.packs; j += blockDim.x)
        dst[j] = features[size_t(row)*ctx.packs+j];
}

struct RoundBatch {
    uint32_t positions[speculative::max_batch], contexts[speculative::max_batch];
    uint32_t draft[max_round_drafts*speculative::max_batch], counts[speculative::max_batch];
    uint32_t adapters[max_round_rows], offsets[max_round_rows], prefix[max_round_rows];
    int slots[max_round_rows];
    int prior[speculative::max_batch];
    bool cached[speculative::max_batch];
    StopTokenSet eos;
};

template<bool Restore>
__global__ void transfer_window(Contexts ctx, StepMetadata meta, const RoundBatch* batch,
                                const int* samples, const State* states) {
    int seq = blockIdx.y;
    if (Restore && !batch->cached[seq]) return;
    int slot = samples ? samples[seq] : batch->slots[meta.starts[seq]];
    auto& header = ctx.header(slot);
    int n;
    if (Restore) {
        n = header.length;
    } else {
        n = samples ? meta.starts[seq+1]-meta.starts[seq]-1 :
            batch->contexts[seq]-1-states[seq].prefix_start;
        if (!n) return;
        if (!threadIdx.x && !blockIdx.x) header.length = min(n, window);
    }
    int i = blockIdx.x;
    if (i >= n) return;
    int src = i + max(n-window, 0);
    if (gridDim.y > 1) src = seq*window + src%window;
    auto* dst = ctx.kv(slot) + i*ctx.kv_packs*2;
    for (int j = threadIdx.x; j < ctx.kv_packs; j += blockDim.x) {
        // Draft pages store [head, token, 128] in BF16.
        size_t k = size_t(src/16)*16*ctx.kv_packs + (j/16)*256 + src%16*16 + j%16;
        if (Restore) {
            ctx.keys[k] = dst[j];
            ctx.values[k] = dst[j+ctx.kv_packs];
        } else {
            dst[j] = ctx.keys[k];
            dst[j+ctx.kv_packs] = ctx.values[k];
        }
    }
}

// Reorder only committed features. A restored target prefix can lack draft KV.
__global__ void prepare_round(const RoundBatch* batch, StepMetadata verify, State* states, Tree* trees,
                              Contexts ctx, uint4* features, bool resume) {
    int i = blockIdx.x, row = verify.starts[i];
    auto& tree = trees[i];
    if (!resume) {
        int slot = batch->slots[row], n = max(1, batch->prior[i]);
        const auto& header = ctx.header(slot);
        auto* src = ctx.rows(slot);
        int first = i*(max_round_drafts+1);
        for (int j = threadIdx.x; j < n*ctx.packs; j += blockDim.x)
            features[first*ctx.packs+j] = batch->prior[i] ? src[j] : uint4{};
        if (threadIdx.x) return;
        states[i].prefix_start = batch->contexts[i] - 1 - n - (batch->cached[i] ? header.length : 0);
        tree.pending = 0;
        tree.count = n;
        for (int k = 0; k < n; ++k) {
            tree.selected[k] = first+k;
            if (k+1 < n) tree.result[k] = header.tokens[k];
        }
    }
    if (!threadIdx.x) tree.result[tree.count-1] = verify.tokens[row];
}

__global__ void pack_round_drafts(RoundBatch* batch, StepMetadata verify, const State* states) {
    uint32_t i = threadIdx.x, row = verify.starts[i];
    auto* draft = batch->draft + batch->offsets[row];
    for (uint32_t k = 1; row+k < verify.starts[i+1]; ++k) {
        if (draft[k-1] == UINT32_MAX) draft[k-1] = states[i].tokens[k];
        verify.tokens[row+k] = draft[k-1];
    }
}

// Each target draw is valid only if all previous draws matched its conditioning prefix.
__global__ void commit_round(RoundBatch* batch, StepMetadata verify, Tree* trees, const uint32_t* samples,
                             uint32_t* history, const uint4* features, Contexts ctx,
                             uint32_t* counts, uint32_t* seen, int vocab, int words) {
    int i = blockIdx.x;
    uint32_t row = verify.starts[i];
    int slot = batch->slots[row];
    int n = 1;
    while (row+n < verify.starts[i+1] && samples[row+n-1] == verify.tokens[row+n] &&
           !batch->eos.contains(samples[row+n-1])) ++n;
    auto* dst = ctx.rows(slot);
    for (int j = threadIdx.x; j < n*ctx.packs; j += blockDim.x)
        dst[j] = features[row*ctx.packs+j];
    if (threadIdx.x) return;
    batch->counts[i] = n;
    auto& tree = trees[i];
    tree.pending = 0;
    tree.count = n;
    for (int k = 0; k < n; ++k) {
        tree.selected[k] = row+k;
        tree.result[k] = samples[row+k];
        if (k+1 < n) ctx.header(slot).tokens[k] = samples[row+k];
        history[verify.slots[row+k]] = verify.tokens[row+k];
    }
    penalty_commit_seq_round(slot, samples+row, n, true, verify.tokens[row], counts, seen, vocab, words);
}

struct Rounds {
    using Scalar = __nv_bfloat16;
    struct Tail { uint32_t context = 0, adapter = 0; bool cached = false; int count = 0; };
    std::vector<Tail> progress;
    DeviceBuf queued, tails, device;
    PinnedBuf host;
    speculative::MaskedVerify masked;
    std::vector<PerfuseCudaSpecSeq> seqs;
    int kv_packs = 0, packs = 0, path_rows = 1, rows = 0;
    size_t primed = 0;
    uint32_t ticket = 0;
    bool pending = false, poisoned = false;

    size_t slot_bytes() const {
        return Contexts{nullptr, nullptr, nullptr, packs, kv_packs}.stride()*sizeof(uint4);
    }

    Contexts view(Model& model) {
        return {tails.as<uint4>(), model.keys.as<uint4>(), model.values.as<uint4>(), packs, kv_packs};
    }

    void init(int width, int private_rows, int kv_heads) {
        kv_packs = kv_heads*16;
        packs = 3*width/8;
        queued.ensure(private_rows*packs*sizeof(uint4));
        device.ensure(sizeof(RoundBatch));
        host.ensure(sizeof(RoundBatch));
    }

    void ensure_tails(int capacity, cudaStream_t stream) {
        if (progress.size() >= size_t(capacity)) return;
        DeviceBuf larger;
        larger.ensure(capacity*slot_bytes());
        if (tails.ptr) check_cuda(cudaMemcpyAsync(larger.ptr, tails.ptr, tails.bytes,
            cudaMemcpyDeviceToDevice, stream), "grow EAGLE3 committed context");
        tails = std::move(larger);
        progress.resize(capacity);
    }

    void trim() {
        primed = 0;
        tails.reset();
        progress.clear();
    }

    template<class M>
    void release(M& m, uint64_t id) {
        auto& slots = m.penalty_state.standalone_seq_map;
        auto it = slots.find(id);
        if (it != slots.end() && size_t(it->second) < progress.size()) progress[it->second] = {};
        for (size_t i = 0; i < primed; ++i) if (m.draft->owners[i].id == id) primed = 0;
    }

    template<class M>
    void save_private(M& m, StepMetadata meta, int rows) {
        save_private_rows<<<rows, 256, 0, m.stream>>>(m.eagle->features.template as<uint4>(),
            queued.as<uint4>(), meta.slots, m.total_kv_slots, packs);
    }

    template<class M>
    void after_step(M& m, int bslot, int rows, int samples, int batch, StepMetadata meta,
                    const uint32_t* adapters, bool prime, bool tree) {
        primed = prime && rows > samples ? samples : 0;
        if (!samples) return;
        auto& pool = m.penalty_state;
        ensure_tails(pool.capacity, m.stream);
        auto* slots = pool.h_sample_slots[bslot].template as<int>();
        for (int i = 0; i < samples; ++i) {
            int s = std::upper_bound(meta.starts+1, meta.starts+batch+1, meta.indices[i]) - (meta.starts+1);
            auto& prev = progress[slots[i]];
            uint32_t adapter = adapters ? adapters[s] : 0;
            bool prompt = meta.starts[s+1] > meta.starts[s]+1;
            bool carry = prev.cached && prev.adapter == adapter && prev.context+1 == meta.contexts[s];
            prev = {meta.contexts[s], adapter, prompt ? prime : carry, 1};
            if (!prompt && carry) primed = 0;
        }
        StepMetadata dev(m.d_meta_packed.ptr, rows, samples, batch);
        save_step_rows<<<samples, 256, 0, m.stream>>>(
            tree ? queued.as<uint4>() : m.eagle->features.template as<uint4>(), view(*m.eagle),
            pool.d_sample_slots[bslot].template as<int>(), dev.indices,
            tree ? m.draft->tree.template as<Tree>() : nullptr, m.total_kv_slots);
        if (prime && rows > samples) {
            transfer_window<false><<<dim3(window, samples), 128, 0, m.stream>>>(view(*m.eagle), dev,
                nullptr, pool.d_sample_slots[bslot].template as<int>(), nullptr);
        }
        check_cuda(cudaGetLastError(), "save committed EAGLE3 features");
    }

    template<class M>
    int validate(M& m, const PerfuseCudaSpecSeq* input, size_t batch,
                 const int32_t* blocks, size_t block_len, const uint32_t* external, size_t external_len,
                 int& levels) {
        int stride = 0;
        rows = 0;
        path_rows = 1;
        auto& slots = m.penalty_state.standalone_seq_map;
        auto& h = *host.as<RoundBatch>();
        for (size_t i = 0; i < batch; ++i) {
            const auto& s = input[i];
            m.validate_sampling_params(s.sampling);
            for (size_t j = 0; j < i; ++j)
                if (input[j].seq_id == s.seq_id) throw std::runtime_error("duplicate EAGLE3 sequence");
            if (!s.drafts || s.drafts > max_round_drafts ||
                (s.proposer_kind != PERFUSE_CUDA_SPEC_PROPOSER_AUTO &&
                 s.proposer_kind != PERFUSE_CUDA_SPEC_PROPOSER_BLOCK))
                throw std::runtime_error("EAGLE3 requires 1 to 3 AUTO or BLOCK drafts");
            auto it = slots.find(s.seq_id);
            if (it == slots.end()) throw std::runtime_error("unknown EAGLE3 sequence");
            int slot = it->second;
            Tail tail = size_t(slot) < progress.size() ? progress[slot] : Tail{};
            if (s.adapter_id > m.adapters.pending.size() ||
                (tail.context && (tail.context != s.kv_position || tail.adapter != s.adapter_id)))
                throw std::runtime_error("EAGLE3 sequence position or adapter mismatch");
            int64_t end = int64_t(s.kv_position) + s.drafts + 1;
            if (!s.kv_position || end > m.cfg.max_seq_len || end > m.total_kv_slots ||
                uint64_t(s.rope_position)+s.drafts >= m.cfg.max_seq_len || s.anchor >= m.cfg.vocab_size)
                throw std::runtime_error("invalid EAGLE3 anchor or position");
            int needed = (end + m.block_size - 1) / m.block_size;
            if (!blocks || s.block_count < uint32_t(needed) || size_t(s.block_offset) + s.block_count > block_len)
                throw std::runtime_error("invalid EAGLE3 block table");
            for (int b = 0; b < needed; ++b)
                if (uint32_t(blocks[s.block_offset+b]) >= m.num_kv_blocks)
                    throw std::runtime_error("invalid EAGLE3 physical block");
            stride = std::max(stride, needed);
            path_rows = std::max(path_rows, tail.count);
            h.prior[i] = tail.count;
            h.cached[i] = tail.cached;
            std::fill_n(h.slots+rows, s.drafts+1, slot);
            // Proposals omit the one anchor per preceding sequence.
            auto* draft = h.draft + (rows-i);
            if (s.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK) {
                if (!external || size_t(s.proposal_offset)+s.drafts > external_len)
                    throw std::runtime_error("invalid external EAGLE3 draft");
                std::copy_n(external+s.proposal_offset, s.drafts, draft);
                for (uint32_t k = 0; k < s.drafts; ++k)
                    if (draft[k] >= m.cfg.vocab_size) throw std::runtime_error("invalid external EAGLE3 token");
            } else {
                std::fill_n(draft, s.drafts, UINT32_MAX);
                levels = std::max(levels, int(s.drafts));
            }
            rows += s.drafts+1;
        }
        return stride;
    }

    template<class M>
    StepMetadata upload(M& m, const int32_t* blocks, int stride, bool& resume) {
        int batch = seqs.size();
        size_t bytes = StepMetadata::bytes(rows, rows, batch, size_t(batch)*stride);
        auto& slot = m.slots[0];
        slot.metadata.ensure(bytes);
        StepMetadata meta(slot.metadata.ptr, rows, rows, batch);
        auto& h = *host.as<RoundBatch>();
        h.eos = m.stop_eos;
        meta.starts[0] = 0;
        for (int i = 0; i < batch; ++i) {
            const auto& s = seqs[i];
            auto& prev = m.draft->owners[i];
            resume = resume && h.prior[i] && prev.id == s.seq_id && prev.adapter == s.adapter_id &&
                     prev.context == s.kv_position && prev.position+1 == s.rope_position;
            int row = meta.starts[i];
            h.contexts[i] = s.kv_position+1;
            h.positions[i] = s.rope_position;
            meta.starts[i+1] = row+s.drafts+1;
            meta.contexts[i] = s.kv_position+s.drafts+1;
            auto* table = blocks+s.block_offset;
            int needed = (meta.contexts[i]+m.block_size-1)/m.block_size;
            std::copy_n(table, needed, meta.tables + size_t(i)*stride);
            meta.tokens[row] = s.anchor;
            const auto& p = s.sampling;
            const uint64_t base = p.temperature > 0 && p.seed ? m.sample_steps[s.seq_id] : 0;
            for (uint32_t k = 0; k <= s.drafts; ++k) {
                int r = row+k;
                uint32_t pos = s.kv_position+k;
                meta.positions[r] = s.rope_position+k;
                meta.slots[r] = table[pos/m.block_size]*m.block_size + pos%m.block_size;
                meta.indices[r] = r;
                h.adapters[r] = s.adapter_id;
                h.offsets[r] = row-i;
                h.prefix[r] = k;
                uint64_t step = 0;
                if (p.temperature > 0) step = p.seed ? base+k : m.unseeded_step++;
                meta.sampling[r] = {p.seed ? p.seed : m.random_seed, step, p.temperature, p.top_p, p.top_k,
                                    p.presence_penalty, p.frequency_penalty, p.repetition_penalty};
            }
        }
        check_cuda(cudaMemcpyAsync(m.d_meta_packed.ptr, meta.sampling, bytes,
            cudaMemcpyHostToDevice, m.stream), "upload EAGLE3 target rows");
        check_cuda(cudaMemcpyAsync(device.ptr, host.ptr, sizeof(RoundBatch),
            cudaMemcpyHostToDevice, m.stream), "upload EAGLE3 batch");
        if (m.adapters.max_rank) check_cuda(cudaMemcpyAsync(m.adapters.ids.ptr, h.adapters,
            rows*sizeof(uint32_t), cudaMemcpyHostToDevice, m.stream), "upload EAGLE3 adapter ids");
        return StepMetadata(m.d_meta_packed.ptr, rows, rows, batch);
    }

    template<class M>
    void finish(M& m, StepMetadata meta) {
        int batch = seqs.size(), vocab = m.cfg.vocab_size;
        auto& pool = m.penalty_state;
        auto* d = device.as<RoundBatch>();
        auto* samples = m.out_tokens_dev.template as<uint32_t>();
        auto* logits = m.logits_buf.template as<Scalar>();
        auto* counts = pool.gen_counts.template as<uint32_t>();
        auto* seen = pool.prompt_seen.template as<uint32_t>();
        apply_penalties_kernel<<<dim3((vocab+1023)/1024, rows), 256, 0, m.stream>>>(
            logits, meta.sampling, counts, seen, d->slots, d->draft, d->offsets, d->prefix, nullptr,
            rows, vocab, vocab, pool.mask_words, false, 0, 1, 0);
        check_cuda(cudaGetLastError(), "apply EAGLE3 penalties");
        auto workspace = m.ensure_sampling_workspace(rows);
        check_cuda(launch_sample_logits(m.stream, logits, meta.sampling, samples, rows, vocab, &workspace),
                   "sample EAGLE3 target rows");
        commit_round<<<batch, 256, 0, m.stream>>>(d, meta, m.draft->tree.template as<Tree>(), samples,
            m.token_history.template as<uint32_t>(), m.eagle->features.template as<uint4>(), view(*m.eagle),
            counts, seen, vocab, pool.mask_words);
        check_cuda(cudaGetLastError(), "commit EAGLE3 rows");
        auto& slot = m.slots[0];
        check_cuda(cudaEventRecord(slot.computed, m.stream), "record EAGLE3 results");
        check_cuda(cudaStreamWaitEvent(m.copy_stream, slot.computed, 0), "wait for EAGLE3 results");
        auto* output = slot.tokens.template as<uint32_t>();
        check_cuda(cudaMemcpyAsync(output, samples, rows*sizeof(uint32_t), cudaMemcpyDeviceToHost,
            m.copy_stream), "download EAGLE3 samples");
        check_cuda(cudaMemcpyAsync(output+rows, d->counts, batch*sizeof(uint32_t), cudaMemcpyDeviceToHost,
            m.copy_stream), "download EAGLE3 counts");
        check_cuda(cudaEventRecord(slot.copied, m.copy_stream), "record EAGLE3 download");
    }

    template<class M>
    uint32_t submit(M& m, bool busy, const PerfuseCudaSpecSeq* input, size_t batch,
                    const int32_t* blocks, size_t block_len, const uint32_t* external, size_t external_len,
                    uint32_t* proposals, size_t proposal_len, bool& mutated) {
        if (poisoned || pending || busy) throw std::runtime_error("EAGLE3 engine is not idle");
        if (batch > speculative::max_batch) throw std::runtime_error("invalid EAGLE3 batch");
        int levels = 0;
        int stride = validate(m, input, batch, blocks, block_len, external, external_len, levels);
        if (proposal_len && (!proposals || proposal_len != rows-batch))
            throw std::runtime_error("invalid EAGLE3 proposal buffer");
        seqs.assign(input, input+batch);
        mutated = true;
        m.draft->active = 0;
        m.last_count = 0;
        const bool use_graph = rows <= M::GRAPH_MAX_BATCH;
        if (use_graph) stride = m.graph_max_blocks;
        auto& slot = m.slots[0];
        slot.tokens.ensure((rows+batch)*sizeof(uint32_t));
        ensure_tails(m.penalty_state.capacity, m.stream);
        bool resume = primed == batch;
        auto meta = upload(m, blocks, stride, resume);
        auto* d = device.as<RoundBatch>();
        auto* trees = m.draft->tree.template as<Tree>();
        auto w = view(*m.eagle);
        if (!resume) transfer_window<true><<<dim3(window, batch), 128, 0, m.stream>>>(w, meta, d, nullptr, nullptr);
        prepare_round<<<batch, 256, 0, m.stream>>>(d, meta, m.eagle->state.template as<State>(), trees,
            w, m.eagle->features.template as<uint4>(), resume);
        StepMetadata real;
        real.positions = d->positions;
        real.contexts = d->contexts;
        Shape shape{int(batch), levels+1, 1, levels, path_rows};
        m.eagle->template propose<Scalar>(m, trees, real, {}, shape, !levels);
        transfer_window<false><<<dim3(window, batch), 128, 0, m.stream>>>(w, meta, d, nullptr,
            m.eagle->state.template as<State>());
        pack_round_drafts<<<1, batch, 0, m.stream>>>(d, meta, m.eagle->state.template as<State>());
        check_cuda(cudaGetLastError(), "pack EAGLE3 drafts");
        if (proposal_len) {
            check_cuda(cudaEventRecord(slot.computed, m.stream), "record EAGLE3 drafts");
            masked.stage(m, slot.computed, slot.copied, slot.tokens.ptr, d->draft, proposal_len, rows, m.cfg.vocab_size);
        }
        // Rejected rows remain outside the committed context and are overwritten
        // on the next pass. The target owns the KV format and physical slot map.
        m.launch_eagle_target(rows, batch, stride, use_graph);
        if (proposal_len) {
            check_cuda(cudaEventSynchronize(slot.copied), "wait for EAGLE3 proposals");
            std::memcpy(proposals, slot.tokens.ptr, proposal_len*sizeof(uint32_t));
            masked.finish = [this, &m, meta] { finish(m, meta); };
        } else {
            finish(m, meta);
        }
        pending = true;
        return ++ticket;
    }

    template<class M>
    void collect(M& m, uint32_t id, const uint32_t* masks, size_t words,
                 uint32_t* tokens, size_t token_len, uint32_t* counts, size_t count_len,
                 uint32_t* suffix, size_t suffix_len) {
        size_t batch = seqs.size();
        if (!pending || ticket != id) throw std::runtime_error("invalid or idle EAGLE3 round slot");
        if (!tokens || token_len < size_t(rows) || !counts || count_len < batch ||
            (suffix_len && (!suffix || suffix_len < batch)))
            throw std::runtime_error("invalid EAGLE3 output buffers");
        masked.resume<Scalar>(m, masks, words, rows, m.cfg.vocab_size, poisoned);
        pending = false;
        auto& slot = m.slots[0];
        auto rc = cudaEventSynchronize(slot.copied);
        if (rc != cudaSuccess) poisoned = true;
        check_cuda(rc, "collect EAGLE3 round");
        auto* output = slot.tokens.template as<uint32_t>();
        std::copy_n(output, rows, tokens);
        std::copy_n(output+rows, batch, counts);
        if (suffix_len) std::fill_n(suffix, batch, 0u);
        primed = batch;
        StepMetadata meta(slot.metadata.ptr, rows, rows, batch);
        for (size_t i = 0; i < batch; ++i) {
            const auto& s = seqs[i];
            int row = meta.starts[i];
            std::fill(tokens+row+counts[i], tokens+meta.starts[i+1], 0u);
            if (s.sampling.temperature > 0 && s.sampling.seed)
                speculative::advance_seeded_step(m, s.seq_id, meta.sampling[row].step + counts[i]);
            if (!m.penalty_state.standalone_seq_map.count(s.seq_id)) {
                primed = 0;
                continue;
            }
            uint32_t context = s.kv_position + counts[i];
            m.draft->owners[i] = {s.seq_id, context, s.rope_position+counts[i]-1, s.adapter_id};
            progress[host.as<RoundBatch>()->slots[row]] = {context, s.adapter_id, true, int(counts[i])};
        }
    }
};
} // namespace eagle
