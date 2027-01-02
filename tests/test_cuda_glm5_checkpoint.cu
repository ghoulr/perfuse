#include "perfuse_cuda_ops.cu"
#include "cuda_test_common.cuh"

using perfuse_test::require;
using perfuse_test::require_api;

static uint32_t read_word(const uint32_t* ptr) {
    uint32_t value;
    check_cuda(cudaMemcpy(&value, ptr, sizeof(value), cudaMemcpyDeviceToHost), "read test word");
    return value;
}

// Qwen4 shares the transfer code, but owns its slot, PLE tail and vision flag.
static void check_qwen4() {
    Qwen3CudaState st{};
    st.qwen4 = std::make_unique<qwen4::Engine>();
    auto& q = *st.qwen4;
    q.has_ple = true;
    q.cfg.ngram_size = 3;
    q.cfg.hc_count = q.ple_conv_state_len = 1;
    q.model_cfg.hidden_size = 8;
    st.cfg.vocab_size = 64;
    st.num_kv_blocks = 2;
    st.block_size = 16;
    st.cfg.max_seq_len = st.total_kv_slots = 32;
    st.penalty_state.finalize(st.cfg.vocab_size, 4, st.stream);
    st.init_state_pools();
    st.finalized = true;
    const uint32_t tail[] = {7, 8};
    st.seed_penalty_state(1, tail, 2, tail, 2, true);
    auto& rec = q.seq_map.at(1);
    rec.has_vision = true;
    rec.committed_len = 19;
    q.ple_hist_pool[rec.slot_idx] = {7, 8};
    const auto id = st.checkpoint_save(1, 19, tail, 2);
    q.ple_hist_pool[rec.slot_idx] = {0, 0};
    perfuse_cuda_release_seq(reinterpret_cast<uint64_t>(&st), 1);
    st.checkpoint_restore(id, 2, 19, tail, 2);
    st.ckpt_pool.free_checkpoint(id);
    require(q.committed_len(2) == 19 && q.seq_has_vision(2) &&
            q.ple_hist_pool[q.find_seq_slot(2)] == std::vector<int64_t>{7, 8}, "lost Qwen4 checkpoint metadata");
    require(!read_word(st.penalty_state.gen_counts.as<uint32_t>() + 7), "inherited Qwen4 generation counts");
}

static void check_round_pages(Qwen3CudaState& st, glm5::Mtp& mtp) {
    const int32_t blocks[] = {-1, 2, 1};
    PerfuseCudaSpecSeq seq{};
    seq.kv_position = 15;
    seq.drafts = 1;
    seq.block_offset = 1;
    seq.block_count = 2;
    auto upload = [&] { return mtp.upload_tables(st, seq, blocks, std::size(blocks)); };
    auto* table = upload();
    check_cuda(cudaStreamSynchronize(st.stream), "finish table upload");
    require(read_word(reinterpret_cast<const uint32_t*>(table + 1)) == 1, "missing cross-page draft");
    auto rejected = [&] {
        try { (void)upload(); }
        catch (const std::runtime_error&) { return true; }
        return false;
    };
    seq.block_count = 1;
    require(rejected(), "incomplete draft table");
    seq.block_count = 2;
    seq.block_offset = 0;
    require(rejected(), "invalid physical draft page");
}

static void check_glm(bool nextn) {
    Qwen3CudaState st{};
    const auto handle = reinterpret_cast<uint64_t>(&st);
    check_cuda(cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking), "create test stream");
    st.use_glm5 = st.use_exl3 = true;
    st.cfg.vocab_size = glm5::vocab;
    st.num_kv_blocks = 3;
    st.block_size = 16;
    st.cfg.max_seq_len = st.total_kv_slots = st.num_kv_blocks * st.block_size;
    auto& penalties = st.penalty_state;
    penalties.finalize(st.cfg.vocab_size, glm5::max_sequences, st.stream, glm5::max_sequences);
    st.glm.layers.resize(glm5::layer_count);
    for (int i = 0; i < glm5::layer_count; ++i)
        if (i % 4 != 3) st.glm.layers[i].kda.slots.ensure(glm5::max_sequences * glm5::Kda::slot_bytes);
    if (nextn) {
        st.glm_rounds = std::make_unique<glm5::Rounds>();
        st.glm_rounds->mtp = std::make_unique<glm5::Mtp>();
        st.glm_rounds->mtp->previous.ensure(glm5::max_sequences * glm5::width * sizeof(__half));
        check_round_pages(st, *st.glm_rounds->mtp);
    }
    st.init_state_pools();
    st.finalized = true;
    st.state_pool_configure(16, 1, 0);

    // A partial tail must survive both CoW and migration through the common KV pool.
    auto& kv = st.kv_pool;
    require(kv.planes.size() == (nextn ? 24 : 22), "missing MLA KV or index pages");
    uint32_t src = 0, cow = 1, dst = 2;
    for (auto& plane : kv.planes)
        check_cuda(cudaMemsetAsync(plane.gpu_base, 0x5a, plane.page_bytes, st.stream), "fill KV");
    require_api(perfuse_cuda_kv_copy_blocks(handle, &src, 1, &cow, 1), "copy tail");
    uint64_t gen;
    require(kv.sync_transfer(kv.offload_async(st.stream, &cow, &src, 1, &gen)), "offload tail");
    require(kv.sync_transfer(kv.load_async(st.stream, &src, &gen, &dst, 1)), "load tail");
    for (auto& plane : kv.planes)
        require(read_word(reinterpret_cast<uint32_t*>(plane.gpu_base + dst * plane.page_bytes)) == 0x5a5a5a5a,
                "lost MLA page");

    constexpr uint32_t len = 19, seen = 41, generated[] = {5, 5};
    st.seed_penalty_state(10, &seen, 1, generated, 2, true);
    const int slot = st.find_seq_slot(10);
    st.glm.length[slot] = len;
    st.sample_steps[10] = 7;
    std::vector<DeviceBuf*> buffers;
    for (auto& layer : st.glm.layers)
        buffers.push_back(layer.kda.slots.ptr ? &layer.kda.slots : &layer.mla.paged_recent);
    if (nextn) {
        buffers.push_back(&st.glm_rounds->mtp->attention.paged_recent);
        buffers.push_back(&st.glm_rounds->mtp->previous);
        st.glm_rounds->draft_steps[10] = 9;
    }
    auto private_state = [&](int index, bool verify) {
        for (size_t i = 0; i < buffers.size(); ++i) {
            auto& buf = *buffers[i];
            const size_t bytes = buf.bytes / glm5::max_sequences;
            auto* data = buf.as<uint32_t>() + index * bytes / 4;
            if (verify) {
                const uint32_t expected = (i + 1) * 0x01010101u;
                require(read_word(data) == expected && read_word(data + bytes / 4 - 1) == expected,
                        "missing recurrent state, convolution history or MLA tail");
            } else {
                check_cuda(cudaMemsetAsync(data, i + 1, bytes, st.stream), "fill private state");
            }
        }
    };
    private_state(slot, false);
    uint64_t id;
    if (nextn) {
        st.glm_rounds->pending = true;
        require(perfuse_cuda_checkpoint_save(handle, 10, len, nullptr, 0, &id) != 0, "saved pending round");
        st.glm_rounds->pending = false;
    }
    require(perfuse_cuda_checkpoint_save(handle, 10, len - 1, nullptr, 0, &id) != 0, "saved stale length");
    require_api(perfuse_cuda_checkpoint_save(handle, 10, len, nullptr, 0, &id), "save partial page");
    perfuse_cuda_preempt_seq(handle, 10);
    require(!st.glm.length[slot] && !penalties.seq_seeded.count(10), "preempt retained live state");

    // Overwrite the old slot immediately, before the asynchronous save has drained.
    st.seed_penalty_state(11, nullptr, 0, nullptr, 0, true);
    require(st.find_seq_slot(11) == slot, "old slot not reused");
    for (auto* buf : buffers)
        check_cuda(cudaMemsetAsync(buf->ptr, 0, buf->bytes, st.stream), "overwrite live slots");
    auto restore = [&](uint64_t seq) { return perfuse_cuda_checkpoint_restore(handle, id, seq, len, nullptr, 0); };
    if (nextn) {
        require(st.glm_rounds->draft_steps.at(10) == 9, "lost draft RNG on preemption");
        st.glm_rounds->poisoned = true;
        require(restore(10) != 0 && st.find_seq_slot(10) < 0, "restored poisoned round");
        st.glm_rounds->poisoned = false;
    }
    require(restore(11) != 0, "overwrote seeded sequence");
    auto& last = st.glm.layers.back().kda.slots;
    const auto bytes = last.bytes;
    last.bytes = 0;
    require(restore(10) != 0 && st.find_seq_slot(10) < 0, "failed restore leaked a slot");
    last.bytes = bytes;
    require_api(restore(10), "restore preempted sequence");
    const int next = st.find_seq_slot(10);
    require(next != slot && st.glm.length[next] == len && st.sample_steps.at(10) == 7, "wrong restored position");
    require_api(restore(12), "fork");
    require_api(restore(13), "second fork");
    require(restore(14) != 0 && st.find_seq_slot(14) < 0, "overallocated fixed GLM slots");
    perfuse_cuda_release_seq(handle, 13);
    require_api(restore(14), "reuse cancelled slot");
    perfuse_cuda_checkpoint_free(handle, id);
    private_state(next, true);
    auto* mask = penalties.prompt_seen.as<uint32_t>() + next * penalties.mask_words + seen / 32;
    auto* count = penalties.gen_counts.as<uint32_t>() + next * penalties.vocab_size + generated[0];
    require(read_word(mask) == (1u << (seen % 32)) && !read_word(count), "incorrect restored penalties");
    st.seed_penalty_state(10, nullptr, 0, generated, 2, false);
    check_cuda(cudaStreamSynchronize(st.stream), "finish seeding");
    require(read_word(count) == 2 && read_word(mask) != 0, "preemption seed lost or counted twice");
    for (int seq : {10, 11, 12, 14}) perfuse_cuda_release_seq(handle, seq);
    require(st.sample_steps.empty() && penalties.standalone_seq_map.empty(), "leaked sequence state");
    if (nextn) require(st.glm_rounds->draft_steps.empty(), "leaked draft RNG");

    st.block_size = 8;
    st.init_state_pools();
    require(!st.state_pool_info().checkpoint_bytes && kv.planes.empty(), "nonstandard pages enabled reuse");
    st.block_size = 16;
    st.glm_rounds = std::make_unique<glm5::Rounds>();
    st.init_state_pools();
    require(!st.state_pool_info().checkpoint_bytes && kv.planes.empty(), "ngram state exposed to prefix cache");
}

// With disjoint support at row 1, only row 0 can enter KV before the correction.
// Also exercise EOS and the bonus after a fully accepted sampled window.
static void check_sampled_round() {
    using namespace glm5;
    constexpr int rows = round_rows;
    perfuse_test::DevBuf p, q, history, params, result;
    params.alloc(sizeof(RoundSampling));
    result.alloc(sizeof(RoundResult));
    history.alloc(rows * sizeof(uint32_t));
    auto* h = history.as<uint32_t>();
    auto* s = params.as<RoundSampling>();
    auto* out = result.as<RoundResult>();
    prepare_round<<<1, rows>>>(s, {42, 7, 1, 0.95f, 0, 0, 0, 1}, 10, rows);
    std::vector<__half> logits(rows * vocab, __float2half(-INFINITY));
    for (int i = 0; i < rows; ++i) {
        logits[i * vocab + 20 + i] = __float2half(0);
        logits[i * vocab + token_count] = __float2half(10);
    }
    q.upload(logits);
    mask_padding<<<rows, 32>>>(q.as<__half>());
    for (int i = 0; i < rows - 1; ++i)
        sample_full_draft<<<1, 256>>>(q.as<__half>() + i * vocab, s, i, h + i + 1);
    for (int mode = 0; mode < 3; ++mode) {
        StopTokenSet stop{};
        if (mode == 1) {
            stop.count = 1;
            stop.ids[0] = 20;
        }
        if (mode == 2) std::swap(logits[vocab + 21], logits[vocab + 42]);
        p.upload(logits);
        mask_padding<<<rows, 32>>>(p.as<__half>());
        verify_full_drafts<<<rows, 256>>>(p.as<__half>(), q.as<__half>(), h + 1, s, rows, out);
        plan_round<<<1, 256>>>(h, rows, 0, 0, rows, out, stop, true, true);
        auto got = result.download<RoundResult>(1)[0];
        int count = mode == 0 ? rows : mode;
        require(got.count == count && got.drafted == rows - 1, "incorrect sampled prefix length");
        for (int i = 0; i < rows; ++i) {
            uint32_t expected = i >= count ? 0 : mode == 2 && i == 1 ? 42 : 20 + i;
            require(got.tokens[i] == expected, "incorrect sampled correction, EOS or bonus");
        }
    }
}

int main() {
    check_sampled_round();
    check_qwen4();
    check_glm(false);
    check_glm(true);
    std::puts("GLM checkpoint and shared KV checks passed");
}
