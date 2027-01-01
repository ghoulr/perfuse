/*
Standalone verification suite for MFlashKV Layer-Grouped Prefill on offloaded Qwen4 MoE
(pkg/backend_cuda/csrc/qwen4_grouped_prefill.cuh, qwen4_offload.cuh, qwen4.cuh).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target perfuse_cuda_ops check_grouped_prefill
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_grouped_prefill
*/

#include "cuda_synthetic_qwen4.cuh"
#include "qwen4_grouped_prefill.cuh"

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

extern "C" {
int32_t perfuse_cuda_qwen4_test_configure_grouped_prefill(
    uint64_t handle,
    uint32_t micro_chunk_override,
    uint32_t macro_chunk_override,
    uint64_t staging_budget_override,
    int32_t force_mode
);
int32_t perfuse_cuda_qwen4_test_grouped_prefill_stats(
    uint64_t handle,
    uint64_t* out_grouped_calls,
    uint64_t* out_grouped_expert_h2d_bytes,
    uint64_t* out_standard_expert_h2d_bytes,
    uint32_t* out_last_group_count,
    uint32_t* out_last_micro_chunks
);
int32_t perfuse_cuda_qwen4_test_copy_logits(
    uint64_t handle, uint16_t* dst, size_t dst_elems
);
int32_t perfuse_cuda_qwen4_test_copy_seq_state(
    uint64_t handle,
    uint64_t seq_id,
    uint16_t* out_gdn_conv, size_t gdn_conv_elems,
    float* out_gdn_rec, size_t gdn_rec_elems,
    uint16_t* out_qsa_pooled_k, size_t qsa_pooled_elems,
    uint8_t* out_kv_k, size_t kv_k_bytes,
    uint8_t* out_kv_v, size_t kv_v_bytes
);
}

namespace {

using namespace perfuse_test;
using qwen4::grouped_prefill::ALIGN_BYTES;
using qwen4::grouped_prefill::HostStreamsPool;
using qwen4::grouped_prefill::LayerGroupPlan;
using qwen4::grouped_prefill::align_up;

// ============================================================================
// 1. LayerGroupPlan unit tests (CPU-only)
// ============================================================================

void test_layer_group_planner() {
    std::printf("[1/5] Testing LayerGroupPlan planner...\n");
    constexpr size_t MIB = 1024ULL * 1024ULL;

    // 1a. Uniform 40 layers x 75 MiB under 1-layer, 4-layer, 8-layer, and all-layer budgets.
    std::vector<size_t> uniform40(40, 75 * MIB);
    {
        auto p1 = LayerGroupPlan::build(uniform40, 75 * MIB);
        require(p1.valid(), "1-layer budget must produce valid plan");
        require(p1.groups.size() == 40, "1-layer budget must yield 40 groups");
        require(p1.peak_group_bytes == 75 * MIB, "1-layer peak bytes mismatch");
        require(p1.total_expert_bytes == 40ULL * 75 * MIB, "1-layer total bytes mismatch");
        for (size_t l = 0; l < 40; ++l) {
            require(p1.groups[l].layer_start == l && p1.groups[l].layer_end == l + 1, "1-layer range");
            require(p1.layer_offsets[l] == 0, "1-layer offset must be 0");
        }

        auto p4 = LayerGroupPlan::build(uniform40, 4 * 75 * MIB);
        require(p4.valid() && p4.groups.size() == 10, "4-layer budget must yield 10 groups");
        require(p4.peak_group_bytes == 300 * MIB, "4-layer peak bytes");
        for (size_t g = 0; g < 10; ++g) {
            require(p4.groups[g].layer_start == g * 4 && p4.groups[g].layer_end == (g + 1) * 4, "4-layer range");
            for (size_t k = 0; k < 4; ++k) {
                require(p4.layer_offsets[g * 4 + k] == k * 75 * MIB, "4-layer offset");
            }
        }

        auto p8 = LayerGroupPlan::build(uniform40, 8 * 75 * MIB);
        require(p8.valid() && p8.groups.size() == 5, "8-layer budget must yield 5 groups");
        require(p8.peak_group_bytes == 600 * MIB, "8-layer peak bytes");

        auto pall = LayerGroupPlan::build(uniform40, 40 * 75 * MIB);
        require(pall.valid() && pall.groups.size() == 1, "full budget must yield 1 group");
        require(pall.groups[0].layer_start == 0 && pall.groups[0].layer_end == 40, "full range");

        // Budget smaller than single layer must fail cleanly (invalid plan).
        auto pbad = LayerGroupPlan::build(uniform40, 75 * MIB - 1);
        require(!pbad.valid(), "undersized budget must return invalid plan");
    }

    // 1b. Mixed expert byte sizes + non-256B-aligned sizes + zero-byte layers.
    {
        std::vector<size_t> mixed = {1000, 0, 500, 2000, 100, 100, 0};
        // Aligned sizes: 1024, 0, 512, 2048, 256, 256, 0.
        auto p = LayerGroupPlan::build(mixed, 2048);
        require(p.valid(), "mixed plan valid");
        // Group 0: [0, 3) -> 1024 + 0 + 512 = 1536 <= 2048 (layer 3 needs 2048 -> new group)
        // Group 1: [3, 4) -> 2048
        // Group 2: [4, 7) -> 256 + 256 + 0 = 512
        require(p.groups.size() == 3, "mixed plan must have 3 groups");
        require(p.groups[0].layer_start == 0 && p.groups[0].layer_end == 3 && p.groups[0].total_bytes == 1536, "mixed g0");
        require(p.groups[1].layer_start == 3 && p.groups[1].layer_end == 4 && p.groups[1].total_bytes == 2048, "mixed g1");
        require(p.groups[2].layer_start == 4 && p.groups[2].layer_end == 7 && p.groups[2].total_bytes == 512, "mixed g2");
        for (size_t off : p.layer_offsets) {
            require((off % ALIGN_BYTES) == 0, "layer offset must be 256B aligned");
        }
        require(p.total_expert_bytes == 3700, "mixed total raw bytes");
    }

    // 1c. Auto-enable overlap knee (`should_auto_enable`).
    {
        using qwen4::grouped_prefill::should_auto_enable;
        require(!should_auto_enable(false, 0, 10240), "zero offloaded experts disabled");
        require(!should_auto_enable(false, 2195, 10240), "light offload (21.4%) FP16 stays column-major");
        require(should_auto_enable(true, 2195, 10240), "light offload (21.4%) INT8 enables grouped");
        require(should_auto_enable(false, 3072, 10240), "30% offload FP16 enables grouped");
        require(should_auto_enable(false, 5069, 10240), "heavy offload (49.5%) FP16 enables grouped");
    }
    std::printf("  PASS: LayerGroupPlan planner\n");
}

// ============================================================================
// 2. HostStreamsPool unit tests
// ============================================================================

void test_host_streams_pool() {
    std::printf("[2/5] Testing HostStreamsPool...\n");
    HostStreamsPool pool;
    constexpr size_t cap = 8ULL * 1024 * 1024; // 8 MiB test cap
    pool.ensure(2ULL * 1024 * 1024, cap);
    void* p1 = pool.ptr;
    require(p1 != nullptr && pool.capacity_bytes == 2ULL * 1024 * 1024, "initial alloc");

    // Reuses allocation when request <= capacity.
    pool.ensure(1ULL * 1024 * 1024, cap);
    require(pool.ptr == p1 && pool.capacity_bytes == 2ULL * 1024 * 1024, "must reuse existing pinned buffer");

    // Grows when request > capacity and <= cap.
    pool.ensure(4ULL * 1024 * 1024, cap);
    require(pool.ptr != nullptr && pool.capacity_bytes == 4ULL * 1024 * 1024, "grow within cap");

    // Fast-fails when exceeding macro-chunk cap without disturbing existing buffer.
    bool threw_cap = false;
    try {
        pool.ensure(16ULL * 1024 * 1024, cap);
    } catch (const std::runtime_error& e) {
        threw_cap = (std::string(e.what()).find("macro-chunk host memory cap") != std::string::npos);
    }
    require(threw_cap, "must fast-fail at macro-chunk host memory cap guard");
    require(pool.ptr != nullptr && pool.capacity_bytes == 4ULL * 1024 * 1024,
            "macro-chunk cap failure must preserve existing pinned buffer");

    // Fast-fails when exceeding system MemAvailable budget before calling cudaHostAlloc.
    if (tiered_cache::query_host_available_bytes() > 0ULL) {
        bool threw_mem = false;
        try {
            pool.ensure(1ULL << 50, 0); // 1 PiB
        } catch (const std::runtime_error& e) {
            const std::string msg = e.what();
            threw_mem = (msg.find("MemAvailable") != std::string::npos &&
                         msg.find("safe host memory budget") != std::string::npos);
        }
        require(threw_mem, "must fast-fail at host MemAvailable budget guard (not cudaHostAlloc OOM)");
        require(pool.ptr != nullptr && pool.capacity_bytes == 4ULL * 1024 * 1024,
                "MemAvailable budget failure must preserve existing pinned buffer");
    }
    pool.reset();
    require(pool.ptr == nullptr && pool.capacity_bytes == 0, "reset releases buffer");
    std::printf("  PASS: HostStreamsPool\n");
}

// ============================================================================
// 3. Synthetic Qwen4 EXL3 model builder with OffloadPool
// ============================================================================

SyntheticSpec offload_spec(bool int8_prefill = false) {
    SyntheticSpec sp;
    sp.vocab_size = 1024;
    sp.hidden_size = 2048;
    sp.num_heads = 16;
    sp.num_kv_heads = 2;
    sp.max_seq_len = 4096;
    sp.num_kv_blocks = 8 * (sp.max_seq_len / sp.block_size);
    sp.hc_lowrank = 256;
    sp.linear_nv = 4;
    sp.num_experts = 16;
    sp.topk = 8;
    sp.moe_inter = sp.shared_inter = 512;
    sp.indexer_budget = 1024; // Dense first chunk, sparse second chunk.
    sp.ple_embed_dim = 128;
    sp.offload_mib = 20;
    sp.int8_prefill = int8_prefill;
    sp.dense_exl3_words = 64;
    sp.expert_exl3_words = 48;
    sp.seed = 98765u;
    sp.stddev = 0.08f;
    sp.projection_scale = 0.15f;
    sp.gate_scale = 0.4f;
    sp.embedding_scale = 1.0f;
    return sp;
}

struct PrefillOutputs {
    uint32_t sampled_token = UINT32_MAX;
    std::vector<uint16_t> logits_f16;
    std::vector<uint16_t> gdn_conv;
    std::vector<float> gdn_rec;
    std::vector<uint16_t> qsa_pooled_k;
    std::vector<uint8_t> kv_k;
    std::vector<uint8_t> kv_v;
    uint64_t grouped_calls = 0;
    uint64_t grouped_h2d = 0;
    uint64_t standard_h2d = 0;
    uint32_t last_groups = 0;
    uint32_t last_chunks = 0;
};

// Give each run its own KV and QSA pages so missing writes cannot reuse the reference.
std::vector<int32_t> block_table_for(const SyntheticSpec& sp, uint64_t seq_id, size_t tokens) {
    const size_t first = (seq_id - 1) * (sp.max_seq_len / sp.block_size);
    std::vector<int32_t> blocks((tokens + sp.block_size - 1) / sp.block_size);
    require(first + blocks.size() <= sp.num_kv_blocks, "prefill sequence exceeds KV capacity");
    std::iota(blocks.begin(), blocks.end(), static_cast<int32_t>(first));
    return blocks;
}

uint32_t submit_range(const SyntheticQwen4& m, uint64_t seq_id, const std::vector<uint32_t>& tokens,
                      const std::vector<int32_t>& blocks, uint32_t pos, uint32_t count) {
    std::vector<uint32_t> positions(count);
    std::vector<int32_t> slots(count);
    std::iota(positions.begin(), positions.end(), pos);
    std::iota(slots.begin(), slots.end(), blocks.front() * m.spec.block_size + pos);
    const uint32_t starts[] = {0, count};
    const uint32_t context = pos + count;
    const uint32_t sample_idx = count - 1;
    const bool sample = context == tokens.size();
    PerfuseCudaSamplingParams greedy{};
    greedy.top_p = greedy.repetition_penalty = 1.0f;
    uint32_t slot = 0;
    require_api(perfuse_cuda_submit_step(
        m.handle, tokens.data() + pos, count, nullptr, 0,
        positions.data(), count, slots.data(), count, starts, 2, &context, 1, &seq_id, 1,
        blocks.data(), blocks.size(), blocks.size(),
        sample ? &sample_idx : nullptr, sample, sample ? &seq_id : nullptr, sample,
        sample ? &greedy : nullptr, sample, nullptr, 0, &slot), "submit prefill range");
    return slot;
}

PrefillOutputs run_prefill_sequence(
    const SyntheticQwen4& m,
    uint64_t seq_id,
    const std::vector<uint32_t>& tokens,
    uint32_t step_chunk_size,
    uint32_t prefix_split = 0 // if > 0, runs [0..prefix_split) first, then [prefix_split..end)
) {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t bs = m.spec.block_size;
    const auto blocks = block_table_for(m.spec, seq_id, T);
    PrefillOutputs out;
    auto run_range = [&](uint32_t start, uint32_t end, uint32_t chunk_sz) {
        for (uint32_t pos = start; pos < end; pos += chunk_sz) {
            const uint32_t ct = std::min(chunk_sz, end - pos);
            const bool is_final = pos + ct == T;
            const auto slot = submit_range(m, seq_id, tokens, blocks, pos, ct);
            require_api(perfuse_cuda_collect_step(
                m.handle, slot, is_final ? &out.sampled_token : nullptr, is_final), "collect_step");
        }
    };
    run_range(0, prefix_split, m.spec.max_batched_tokens);
    run_range(prefix_split, T, step_chunk_size);
    require(out.sampled_token < m.spec.vocab_size, "invalid sampled token");

    const size_t num_gdn = m.spec.num_layers - __builtin_popcountll(m.spec.full_mask);
    const size_t num_full = __builtin_popcountll(m.spec.full_mask);
    const size_t fdim_qkv = (2 * m.spec.linear_nk + m.spec.linear_nv) * 128;
    const size_t conv_slot_elems = fdim_qkv * (m.qcfg.linear_conv_kernel_dim - 1);
    const size_t rec_slot_elems = static_cast<size_t>(m.spec.linear_nv) * 128 * 128;
    const size_t written_pools = T / m.spec.indexer_cr;
    const size_t qsa_block_elems = (bs / m.spec.indexer_cr) * m.qcfg.indexer_head_dim;
    const size_t qsa_layer_elems = m.spec.num_kv_blocks * qsa_block_elems;
    const size_t head_bytes = m.spec.head_dim * sizeof(uint16_t);
    const size_t kv_block_bytes = m.spec.num_kv_heads * bs * head_bytes;
    const size_t kv_layer_bytes = static_cast<size_t>(m.spec.num_kv_blocks) * kv_block_bytes;

    std::vector<uint16_t> full_qsa(num_full * qsa_layer_elems, 0x7e00);
    std::vector<uint8_t> full_kv_k(num_full * kv_layer_bytes, seq_id);
    std::vector<uint8_t> full_kv_v(num_full * kv_layer_bytes, seq_id);

    out.logits_f16.resize(m.spec.vocab_size, 0x7e00);
    out.gdn_conv.resize(num_gdn * conv_slot_elems, 0x7e00);
    out.gdn_rec.resize(num_gdn * rec_slot_elems, NAN);

    require_api(perfuse_cuda_qwen4_test_copy_logits(m.handle, out.logits_f16.data(), out.logits_f16.size()), "copy logits");
    require_api(perfuse_cuda_qwen4_test_copy_seq_state(
        m.handle, seq_id,
        out.gdn_conv.data(), out.gdn_conv.size(),
        out.gdn_rec.data(), out.gdn_rec.size(),
        full_qsa.data(), full_qsa.size(),
        full_kv_k.data(), full_kv_k.size(),
        full_kv_v.data(), full_kv_v.size()), "copy seq state");

    // FP16 KV layout is [block, head, token, dim]; each head has its own unwritten tail.
    const size_t written_qsa_elems = written_pools * m.qcfg.indexer_head_dim;
    out.kv_k.reserve(num_full * T * m.spec.num_kv_heads * head_bytes);
    out.kv_v.reserve(num_full * T * m.spec.num_kv_heads * head_bytes);
    for (size_t f = 0; f < num_full; ++f) {
        const auto qsa = full_qsa.begin() + f * qsa_layer_elems + blocks.front() * qsa_block_elems;
        out.qsa_pooled_k.insert(out.qsa_pooled_k.end(), qsa, qsa + written_qsa_elems);
        for (size_t b = 0; b < blocks.size(); ++b) {
            const size_t bytes = std::min<size_t>(bs, T - b * bs) * head_bytes;
            for (size_t h = 0; h < m.spec.num_kv_heads; ++h) {
                const size_t off = f * kv_layer_bytes + blocks[b] * kv_block_bytes + h * bs * head_bytes;
                out.kv_k.insert(out.kv_k.end(), full_kv_k.begin() + off, full_kv_k.begin() + off + bytes);
                out.kv_v.insert(out.kv_v.end(), full_kv_v.begin() + off, full_kv_v.begin() + off + bytes);
            }
        }
    }
    require_api(perfuse_cuda_qwen4_test_grouped_prefill_stats(
        m.handle, &out.grouped_calls, &out.grouped_h2d, &out.standard_h2d,
        &out.last_groups, &out.last_chunks), "grouped stats");
    return out;
}

float max_abs_diff_f16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    require(a.size() == b.size(), "f16 vector size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = __half2float(perfuse_test::bits_to_half(a[i]));
        float fb = __half2float(perfuse_test::bits_to_half(b[i]));
        require(std::isfinite(fa) && std::isfinite(fb), "non-finite FP16 value encountered");
        if (a[i] == b[i]) continue;
        m = std::max(m, std::fabs(fa - fb));
    }
    return m;
}

float max_abs_diff_f32(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "f32 vector size mismatch");
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite FP32 value encountered");
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void compare_outputs_exact(const PrefillOutputs& ref, const PrefillOutputs& got,
                           const std::string& label, float logit_tol = 1e-4f) {
    const float logit_diff = max_abs_diff_f16(ref.logits_f16, got.logits_f16);
    const float conv_diff = max_abs_diff_f16(ref.gdn_conv, got.gdn_conv);
    const float rec_diff = max_abs_diff_f32(ref.gdn_rec, got.gdn_rec);
    const float qsa_diff = max_abs_diff_f16(ref.qsa_pooled_k, got.qsa_pooled_k);
    const bool kv_k_eq = (ref.kv_k == got.kv_k);
    const bool kv_v_eq = (ref.kv_v == got.kv_v);

    std::printf("  [%s] tok=%u/%u logit_diff=%.6g conv_diff=%.6g rec_diff=%.6g qsa_diff=%.6g kv_exact=%d/%d\n",
                label.c_str(), ref.sampled_token, got.sampled_token,
                logit_diff, conv_diff, rec_diff, qsa_diff, kv_k_eq ? 1 : 0, kv_v_eq ? 1 : 0);

    require(ref.sampled_token == got.sampled_token, label + ": sampled token mismatch");
    require(logit_diff <= logit_tol, label + ": logits diverged");
    require(conv_diff <= 1e-4f, label + ": GDN conv state diverged");
    require(rec_diff <= 1e-4f, label + ": GDN recurrent state diverged");
    require(qsa_diff <= 1e-4f, label + ": QSA pooled K diverged");
    require(kv_k_eq && kv_v_eq, label + ": KV cache bytes diverged");
}

// ============================================================================
// 3. End-to-end equivalence across G=1, G=2, G=4, multi-macro, tail=1, and prefix continuation
// ============================================================================

void test_grouped_vs_column_major_equivalence() {
    std::printf("[3/5] Testing Layer-Grouped vs Standard Column-Major Prefill equivalence (FP16)...\n");

    const auto sp = offload_spec();

    // 3200 tokens = 1024 + 1024 + 1024 + 128, crossing the QSA sparse threshold.
    std::vector<uint32_t> prompt(3200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 131 + 17) % sp.vocab_size);

    // Baseline: standard column-major chunked prefill (4 chunks of 1024) on a single reusable model.
    SyntheticQwen4 model;
    model.build(sp);
    const uint64_t one_layer_bytes = model.max_layer_expert_bytes;
    const uint64_t all_layer_bytes = model.total_offloaded_expert_bytes;

    uint64_t prev_calls = 0, prev_gh2d = 0, prev_sh2d = 0;
    auto delta_stats = [&](const PrefillOutputs& out) {
        uint64_t dc = out.grouped_calls - prev_calls;
        uint64_t dg = out.grouped_h2d - prev_gh2d;
        uint64_t ds = out.standard_h2d - prev_sh2d;
        prev_calls = out.grouped_calls;
        prev_gh2d = out.grouped_h2d;
        prev_sh2d = out.standard_h2d;
        return std::tuple<uint64_t, uint64_t, uint64_t>{dc, dg, ds};
    };

    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(model.handle, 0, 0, 0, -1), "disable grouped");
    PrefillOutputs ref = run_prefill_sequence(model, 1, prompt, 1024);
    {
        auto [dc, dg, ds] = delta_stats(ref);
        require(dc == 0 && dg == 0, "baseline must not run grouped prefill");
        // Chunks 0, 1, 2 have T=1024 >= PREFETCH_ROWS(1024); chunk 3 has T=128 < PREFETCH_ROWS -> 3 full H2D passes.
        require(ds == 3ULL * all_layer_bytes,
                "baseline expected 3 standard H2D passes for 3 chunks >= 1024");
    }

    // Case C (run before Case G): G = 4 layers per group (1 group, zero host_streams allocation).
    // Also pre-warms d_ple_packed and d_meta_packed to 3200 tokens so Case G's second async submit
    // does not trigger an implicit cudaFree sync before hitting in-flight host_streams growth.
    {
        const uint64_t budget_g4 = 4ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, budget_g4, 1), "cfg G=4");
        PrefillOutputs got = run_prefill_sequence(model, 2, prompt, 3200);
        auto [dc, dg, ds] = delta_stats(got);
        require(dc == 1 && got.last_groups == 1 && got.last_chunks == 4, "G=4 stats");
        require(dg == all_layer_bytes && ds == 0, "G=4 single H2D pass");
        compare_outputs_exact(ref, got, "FP16 G=4 (1 group)");
    }

    // Case G (run while host_streams capacity == 0, after Case C warmed 3200-token scratch buffers):
    // Back-to-back async dual-slot grouped prefill (first submit: 1536 tokens, second submit: 1664 tokens),
    // genuinely exercising overlapped dual slots AND in-flight host_streams growth (1536 -> 1664)
    // while the first submit is still executing.
    {
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, budget_g2, 1), "cfg dual-slot async");
        const uint64_t sid = 3;
        const auto blocks = block_table_for(sp, sid, prompt.size());
        // Submit BOTH grouped steps asynchronously before collecting either!
        uint32_t s0 = submit_range(model, sid, prompt, blocks, 0, 1536);
        uint32_t s1 = submit_range(model, sid, prompt, blocks, 1536, 1664);
        require(s0 != s1, "concurrent submissions reused a slot");
        uint32_t sampled = UINT32_MAX;
        require_api(perfuse_cuda_collect_step(model.handle, s0, nullptr, 0), "collect s0");
        require_api(perfuse_cuda_collect_step(model.handle, s1, &sampled, 1), "collect s1");
        PrefillOutputs got;
        require_api(perfuse_cuda_qwen4_test_grouped_prefill_stats(
            model.handle, &got.grouped_calls, &got.grouped_h2d, &got.standard_h2d, nullptr, nullptr), "dual-slot stats");
        auto [dc, dg, ds] = delta_stats(got);
        require(dc == 2 && dg == 2ULL * all_layer_bytes && ds == 0,
                "both back-to-back async steps must run grouped");
        require(sampled == ref.sampled_token, "dual-slot async sampled token mismatch");
        std::printf("  [FP16 dual-slot async (1536+1664)] tok=%u/%u\n", ref.sampled_token, sampled);
    }

    // Case A: G = 1 layer per group (4 groups on 4 layers).
    {
        const uint64_t budget_g1 = align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, budget_g1, 1), "cfg G=1");
        PrefillOutputs got = run_prefill_sequence(model, 4, prompt, 3200);
        auto [dc, dg, ds] = delta_stats(got);
        require(dc == 1 && got.last_groups == 4 && got.last_chunks == 4, "G=1 stats");
        require(dg == all_layer_bytes, "G=1 must transfer each layer's cold experts exactly once");
        require(ds == 0, "G=1 must not run standard prefetch");
        compare_outputs_exact(ref, got, "FP16 G=1 (4 groups)");
    }

    // Case D: Multi-macro-chunk with non-divisible macro_chunk=2500 (snaps cleanly to 2048 -> 2 macro-chunks, G=2).
    {
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 2500, budget_g2, 1), "cfg multi-macro non-divisible");
        PrefillOutputs got = run_prefill_sequence(model, 5, prompt, 3200);
        auto [dc, dg, ds] = delta_stats(got);
        require(dc == 1 && got.last_groups == 2 && got.last_chunks == 4, "multi-macro stats");
        require(dg == 2ULL * all_layer_bytes && ds == 0,
                "2 macro-chunks must transfer 2x expert passes (vs 3x standard)");
        compare_outputs_exact(ref, got, "FP16 multi-macro (2500->2048)");
    }

    // Case E: Non-zero prefix continuation (prefix [0..1024) standard, suffix [1024..3200) grouped with reset=0).
    {
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, budget_g2, 1), "cfg prefix-cont");
        PrefillOutputs got = run_prefill_sequence(model, 6, prompt, 2176, 1024);
        auto [dc, dg, ds] = delta_stats(got);
        require(dc == 1 && got.last_groups == 2 && got.last_chunks == 3, "prefix-cont stats");
        require(ds == all_layer_bytes, "prefix chunk 1x standard H2D");
        require(dg == all_layer_bytes, "suffix grouped 1x H2D");
        compare_outputs_exact(ref, got, "FP16 prefix continuation (start=1024)");
    }

    // Case F: Single-token final micro-chunk (T = 2049 = 1024 + 1024 + 1, exercises chunk_decode_math == true).
    {
        std::vector<uint32_t> prompt_tail1(prompt.begin(), prompt.begin() + 2049);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(model.handle, 0, 0, 0, -1), "disable grouped t1");
        PrefillOutputs r1 = run_prefill_sequence(model, 7, prompt_tail1, 1024);
        const auto baseline = delta_stats(r1);
        require(baseline == std::make_tuple(0u, 0u, 2ULL * all_layer_bytes), "tail=1 baseline stats");
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, 2ULL * align_up(one_layer_bytes), 1), "cfg tail=1");
        PrefillOutputs g1 = run_prefill_sequence(model, 8, prompt_tail1, 2049);
        auto [dc, dg, ds] = delta_stats(g1);
        require(dc == 1 && dg == all_layer_bytes && ds == 0 && g1.last_groups == 2 && g1.last_chunks == 3,
                "tail=1 stats");
        compare_outputs_exact(r1, g1, "FP16 tail=1 (2049 tokens)");
    }
    std::printf("  PASS: Layer-Grouped vs Column-Major FP16 equivalence\n");
}

// ============================================================================
// 4. Staged INT8 MoE prefill (--int8-prefill + --offload-mib)
// ============================================================================

void test_grouped_int8_prefill() {
    std::printf("[4/5] Testing Layer-Grouped Prefill with --int8-prefill enabled...\n");
    const auto sp = offload_spec(true);

    // 2048 tokens = 2 chunks of 1024 (both >= 256 -> INT8 MoE, and >= PREFETCH_ROWS=1024).
    std::vector<uint32_t> prompt(2048);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 257 + 31) % sp.vocab_size);

    SyntheticQwen4 model;
    model.build(sp);
    const uint64_t one_layer_bytes = model.max_layer_expert_bytes;
    const uint64_t all_layer_bytes = model.total_offloaded_expert_bytes;

    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(model.handle, 0, 0, 0, -1), "disable grouped int8");
    PrefillOutputs ref = run_prefill_sequence(model, 1, prompt, 1024);
    require(ref.standard_h2d == 2ULL * all_layer_bytes, "standard INT8 must transfer 2x expert passes");
    uint64_t p_calls = ref.grouped_calls, p_gh2d = ref.grouped_h2d;

    // 4a. G=4 (single group): identical compact HC boundaries -> bit-exact match with staged INT8 MoE.
    {
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            model.handle, 1024, 16384, 4ULL * align_up(one_layer_bytes), 1), "enable grouped int8 G=4");
        PrefillOutputs got = run_prefill_sequence(model, 2, prompt, 2048);
        require(got.grouped_h2d - p_gh2d == all_layer_bytes, "INT8 G=4 must transfer 1x expert pass");
        require(got.grouped_calls - p_calls == 1 && got.last_groups == 1 && got.last_chunks == 2, "INT8 G=4 stats");
        p_calls = got.grouped_calls; p_gh2d = got.grouped_h2d;
        compare_outputs_exact(ref, got, "INT8 G=4 (bit-exact)", 0.0f);
    }

    // 4b. G=2 (2 groups): group boundary preserves FP32 streams instead of FP16 compact HC rounding.
    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
        model.handle, 1024, 16384, 2ULL * align_up(one_layer_bytes), 1), "enable grouped int8");

    PrefillOutputs got = run_prefill_sequence(model, 3, prompt, 2048);

    require(got.grouped_h2d - p_gh2d == all_layer_bytes,
            "grouped INT8 must transfer 1x expert pass (2x H2D reduction)");
    require(got.grouped_calls - p_calls == 1 && got.last_groups == 2 && got.last_chunks == 2, "grouped INT8 stats");

    const float logit_diff = max_abs_diff_f16(ref.logits_f16, got.logits_f16);
    const float rec_diff = max_abs_diff_f32(ref.gdn_rec, got.gdn_rec);
    std::printf("  [INT8 G=2] tok=%u/%u logit_diff=%.6g rec_diff=%.6g\n",
                ref.sampled_token, got.sampled_token, logit_diff, rec_diff);
    require(ref.sampled_token == got.sampled_token, "INT8 grouped sampled token mismatch");
    require(logit_diff <= 0.1f, "INT8 grouped logits diverged beyond FP16 compact rounding");
    require(rec_diff <= 1e-3f, "INT8 grouped GDN rec diverged");
    std::printf("  PASS: Layer-Grouped INT8 MoE prefill\n");
}

// ============================================================================
// 5. Auto-mode + transient VRAM cleanup after collect_step
// ============================================================================

void test_auto_mode_and_vram_cleanup() {
    std::printf("[5/5] Testing auto-mode trigger and transient VRAM cleanup...\n");
    const auto sp = offload_spec();

    SyntheticQwen4 m;
    m.build(sp);

    // Warm up persistent scratchpads to micro_chunk=1024 first so free_before -> free_after isolates
    // transient grouped-prefill allocations (dynamic_staging + alt_streams) rather than steady-state scratchpads.
    std::vector<uint32_t> prompt(2048);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 73 + 5) % sp.vocab_size);
    std::vector<uint32_t> warmup(prompt.begin(), prompt.begin() + 1024);
    (void)run_prefill_sequence(m, 1, warmup, 1024);

    size_t free_before = 0, total_vram = 0;
    require(cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess, "cudaMemGetInfo before");

    // Default auto mode (no test override).
    PrefillOutputs got = run_prefill_sequence(m, 2, prompt, 2048);
    require(got.grouped_calls == 1, "auto mode must trigger grouped prefill for 2048 > 1024");
    require(got.grouped_h2d == m.total_offloaded_expert_bytes, "auto mode must transfer experts once");
    require(got.standard_h2d == m.total_offloaded_expert_bytes, "only 1024-tok warmup should run standard prefetch");

    // Verify transient dynamic staging and alt_streams were freed after collect_step.
    size_t free_after = 0;
    require(cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess, "cudaMemGetInfo after");
    const int64_t retained_mib = (static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after)) / (1024 * 1024);
    std::printf("  [auto] groups=%u chunks=%u retained_vram_delta=%lld MiB\n",
                got.last_groups, got.last_chunks, static_cast<long long>(retained_mib));
    // Scratchpads already sized to micro_chunk=1024; transient dynamic_staging + alt_streams must be released.
    require(retained_mib < 32, "transient grouped prefill VRAM must not leak");
    std::printf("  PASS: Auto-mode and transient VRAM cleanup\n");
}

} // namespace

int main() {
    test_layer_group_planner();
    test_host_streams_pool();
    test_grouped_vs_column_major_equivalence();
    test_grouped_int8_prefill();
    test_auto_mode_and_vram_cleanup();
    std::printf("ALL test_cuda_grouped_prefill CHECKS PASSED\n");
    return 0;
}
