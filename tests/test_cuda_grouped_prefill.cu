/*
Standalone verification suite for MFlashKV Layer-Grouped Prefill on offloaded Qwen4 MoE
(pkg/backend_cuda/csrc/qwen4_grouped_prefill.cuh, qwen4_offload.cuh, qwen4.cuh).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target perfuse_cuda_ops check_grouped_prefill
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_grouped_prefill
*/

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"
#include "qwen4_grouped_prefill.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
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

    // 1c. Cost-benefit check (`is_beneficial`).
    {
        constexpr size_t row_bytes = 4 * 2048 * sizeof(float); // 32 KiB / token
        constexpr size_t expert_3g = 3ULL * 1024 * MIB;
        // Single micro-chunk: never beneficial.
        require(!LayerGroupPlan::is_beneficial(2048, 2048, row_bytes, expert_3g, 5), "1 chunk not beneficial");
        // 16K tokens (8 chunks) with 5 groups (G=8): saved = 21 GiB vs streams = 2 GiB -> beneficial.
        require(LayerGroupPlan::is_beneficial(16384, 2048, row_bytes, expert_3g, 5), "16K G=8 beneficial");
        // 4K tokens (2 chunks) with 40 groups (G=1): saved = 3 GiB vs streams = 39 * 128 MiB = 4.9 GiB -> not beneficial.
        require(!LayerGroupPlan::is_beneficial(4096, 2048, row_bytes, expert_3g, 40), "4K G=1 not beneficial");
        // Single group (all experts fit): always beneficial for >= 2 chunks.
        require(LayerGroupPlan::is_beneficial(4096, 2048, row_bytes, expert_3g, 1), "single group always beneficial");
    }

    // 1d. Auto-enable overlap knee (`should_auto_enable`).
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

    // Fast-fails when exceeding macro-chunk cap.
    bool threw_cap = false;
    try {
        pool.ensure(16ULL * 1024 * 1024, cap);
    } catch (const std::runtime_error&) {
        threw_cap = true;
    }
    require(threw_cap, "must fast-fail when exceeding macro-chunk host memory cap");

    // Fast-fails when exceeding system MemAvailable budget (request absurdly huge size).
    bool threw_mem = false;
    try {
        pool.ensure(1024ULL * 1024 * 1024 * 1024, 0); // 1 TiB
    } catch (const std::runtime_error&) {
        threw_mem = true;
    }
    require(threw_mem, "must fast-fail when exceeding host MemAvailable budget");
    pool.reset();
    require(pool.ptr == nullptr && pool.capacity_bytes == 0, "reset releases buffer");
    std::printf("  PASS: HostStreamsPool\n");
}

// ============================================================================
// 3. Synthetic Qwen4 EXL3 model builder with OffloadPool
// ============================================================================

struct OffloadModelSpec {
    uint32_t vocab_size = 1024;
    uint32_t hidden_size = 2048;
    uint32_t num_layers = 4;
    uint64_t full_mask = (1ULL << 3); // 3 GDN + 1 Full Attention (same 3:1 ratio as Qwen4-35B)
    uint32_t num_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 256;
    uint32_t max_seq_len = 4096;
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 256;
    uint32_t linear_nk = 2;
    uint32_t linear_nv = 4;
    uint32_t num_experts = 16;
    uint32_t topk = 8;
    uint32_t moe_inter = 512;
    uint32_t shared_inter = 512;
    uint32_t rotary_dim = 64;
    uint32_t indexer_budget = 1024; // sparse threshold = 1027 -> chunk 0 (1024) dense, chunk 1 (2048) sparse
    uint32_t indexer_cr = 4;
    int32_t ple_layer_idx = 1;
    uint32_t ple_embed_dim = 128;
    uint32_t num_kv_blocks = 256;
    uint32_t block_size = 16;
    uint32_t offload_mib = 20;
    uint32_t max_batched_tokens = 1024;
    bool int8_prefill = false;
    int64_t dense_exl3_words = 64;   // 4-bit mul1 (compatible with --int8-prefill)
    int64_t expert_exl3_words = 48;  // 3-bit mul1 (compatible with INT8 MoE)
    uint32_t seed = 98765u;
};

struct SyntheticOffloadQwen4 {
    uint64_t handle = 0;
    std::string tmp_dir;
    PerfuseCudaModelConfig mcfg{};
    PerfuseCudaQwen4Config qcfg{};
    OffloadModelSpec spec{};
    uint64_t per_expert_bytes = 0;
    uint64_t total_offloaded_expert_bytes = 0;
    uint64_t max_layer_expert_bytes = 0;

    ~SyntheticOffloadQwen4() {
        if (handle) perfuse_cuda_destroy(handle);
        if (!tmp_dir.empty()) {
            std::string f = tmp_dir + "/ngram_embedding.safetensors";
            unlink(f.c_str());
            rmdir(tmp_dir.c_str());
        }
    }

    void build(const OffloadModelSpec& sp) {
        spec = sp;
        if (sp.ple_layer_idx >= 0) {
            char tmpl[] = "/tmp/perfuse-grp-test-XXXXXX";
            char* d = mkdtemp(tmpl);
            require(d != nullptr, "mkdtemp failed");
            tmp_dir = d;
        }

        mcfg = {};
        mcfg.vocab_size = sp.vocab_size;
        mcfg.hidden_size = sp.hidden_size;
        mcfg.intermediate_size = sp.hidden_size;
        mcfg.num_hidden_layers = sp.num_layers;
        mcfg.num_attention_heads = sp.num_heads;
        mcfg.num_key_value_heads = sp.num_kv_heads;
        mcfg.head_dim = sp.head_dim;
        mcfg.max_seq_len = sp.max_seq_len;
        mcfg.rms_norm_eps = 1e-6f;
        mcfg.rope_theta = 100000.0f;
        mcfg.int8_prefill = sp.int8_prefill ? 1u : 0u;

        qcfg = {};
        qcfg.layer_is_full_mask = sp.full_mask;
        qcfg.hc_count = sp.hc_count;
        qcfg.hc_lowrank = sp.hc_lowrank;
        qcfg.linear_conv_kernel_dim = 4;
        qcfg.linear_num_key_heads = sp.linear_nk;
        qcfg.linear_num_value_heads = sp.linear_nv;
        qcfg.linear_key_head_dim = 128;
        qcfg.linear_value_head_dim = 128;
        qcfg.num_experts = sp.num_experts;
        qcfg.num_experts_per_tok = sp.topk;
        qcfg.moe_intermediate_size = sp.moe_inter;
        qcfg.shared_expert_intermediate_size = sp.shared_inter;
        qcfg.rotary_dim = sp.rotary_dim;
        qcfg.indexer_n_heads = 4;
        qcfg.indexer_kv_heads = 1;
        qcfg.indexer_head_dim = 128;
        qcfg.indexer_budget = sp.indexer_budget;
        qcfg.indexer_compress_ratio = sp.indexer_cr;
        qcfg.ple_layer_idx = sp.ple_layer_idx;
        qcfg.ple_embed_dim = sp.ple_embed_dim;
        qcfg.ple_conv_kernel_size = 4;
        qcfg.ngram_size = 3;
        qcfg.heads_per_ngram = 2;
        qcfg.ple_eos_token_id = 0;
        qcfg.output_gate_sigmoid = 1;
        const uint8_t half_r = static_cast<uint8_t>(sp.rotary_dim / 2);
        qcfg.mrope_h = static_cast<uint8_t>(half_r / 3);
        qcfg.mrope_w = static_cast<uint8_t>(half_r / 3);
        qcfg.mrope_t = static_cast<uint8_t>(half_r - qcfg.mrope_h - qcfg.mrope_w);

        if (sp.ple_layer_idx >= 0) {
            write_synthetic_ngram_file(tmp_dir, qcfg.ngram_size, qcfg.heads_per_ngram, qcfg.ple_embed_dim);
        }

        require_api(perfuse_cuda_create(&mcfg, &handle), "perfuse_cuda_create");
        require_api(perfuse_cuda_configure_exl3(handle), "perfuse_cuda_configure_exl3");
        require_api(perfuse_cuda_configure_qwen4(
            handle, &qcfg,
            tmp_dir.empty() ? nullptr : reinterpret_cast<const uint8_t*>(tmp_dir.data()),
            tmp_dir.size()), "perfuse_cuda_configure_qwen4");

        // Configure OffloadPool with staged per-layer cold experts.
        const int64_t H = mcfg.hidden_size;
        const int64_t MOE_I = qcfg.moe_intermediate_size;
        const uint64_t proj_trellis_bytes =
            static_cast<uint64_t>((H / 16) * (MOE_I / 16) * sp.expert_exl3_words) * sizeof(uint16_t);
        per_expert_bytes = 3ULL * proj_trellis_bytes;
        const size_t total_exps = static_cast<size_t>(sp.num_layers) * sp.num_experts;
        std::vector<uint64_t> exp_bytes(total_exps, per_expert_bytes);
        std::vector<uint32_t> exp_order(total_exps);
        for (uint32_t l = 0; l < sp.num_layers; ++l) {
            for (uint32_t e = 0; e < sp.num_experts; ++e) {
                exp_order[l * sp.num_experts + e] = e;
            }
        }
        require_api(perfuse_cuda_plan_qwen4_offload(
            handle, sp.offload_mib, sp.max_batched_tokens,
            exp_bytes.data(), exp_bytes.size(), exp_order.data(), exp_order.size()),
            "perfuse_cuda_plan_qwen4_offload");

        std::mt19937 rng(sp.seed);
        std::normal_distribution<float> norm(0.0f, 0.08f);

        auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> shape,
                            float scale = 1.0f, float bias = 0.0f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = perfuse_test::half_to_bits(__float2half(bias + scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                1u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_f16 " + name);
        };
        auto load_exl3 = [&](const std::string& name, int64_t in_dim, int64_t out_dim, int64_t words) {
            load_synthetic_exl3_weight(handle, rng, name, in_dim, out_dim, words);
        };

        const int64_t HC = qcfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = qcfg.hc_lowrank;
        const int64_t NH = mcfg.num_attention_heads;
        const int64_t NKV = mcfg.num_key_value_heads;
        const int64_t D = mcfg.head_dim;
        const int64_t V = mcfg.vocab_size;
        const int64_t NK = qcfg.linear_num_key_heads;
        const int64_t NV = qcfg.linear_num_value_heads;
        const int64_t DK = qcfg.linear_key_head_dim;
        const int64_t DV = qcfg.linear_value_head_dim;
        const int64_t fdim_qkv = 2 * NK * DK + NV * DV;
        const int64_t v_dim = NV * DV;
        const int64_t E = qcfg.num_experts;
        const int64_t SH_I = qcfg.shared_expert_intermediate_size;

        auto load_hc = [&](const std::string& pfx, bool with_inject) {
            load_f16(pfx + ".hc_norm.weight", {HC_H}, 0.1f);
            load_f16(pfx + ".input_mix_weight_down.weight", {RANK, HC_H}, 0.15f);
            load_f16(pfx + ".input_mix_weight_up.weight", {HC_H, RANK}, 0.15f);
            if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, HC_H}, 0.15f);
        };
        auto load_moe = [&](const std::string& p) {
            load_f16(p + "mlp.gate.weight", {E, H}, 0.4f);
            load_f16(p + "mlp.shared_expert_gate.weight", {1, H}, 0.2f);
            load_exl3(p + "mlp.shared_expert.gate_proj", H, SH_I, sp.dense_exl3_words);
            load_exl3(p + "mlp.shared_expert.up_proj", H, SH_I, sp.dense_exl3_words);
            load_exl3(p + "mlp.shared_expert.down_proj", SH_I, H, sp.dense_exl3_words);
            for (int64_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                load_exl3(ep + "gate_proj", H, MOE_I, sp.expert_exl3_words);
                load_exl3(ep + "up_proj", H, MOE_I, sp.expert_exl3_words);
                load_exl3(ep + "down_proj", MOE_I, H, sp.expert_exl3_words);
            }
        };

        load_f16("model.embed_tokens.weight", {V, H}, 1.0f);
        load_exl3("lm_head", H, V, sp.dense_exl3_words);
        load_hc("model.hyper_connection_mixer", false);

        if (sp.ple_layer_idx >= 0) {
            std::string pp = "model.layers." + std::to_string(sp.ple_layer_idx) + ".ple";
            load_f16(pp + ".key_proj.weight", {HC_H, static_cast<int64_t>(qcfg.ple_embed_dim)}, 0.15f);
            load_f16(pp + ".value_proj.weight", {H, static_cast<int64_t>(qcfg.ple_embed_dim)}, 0.15f);
            load_f16(pp + ".norm_key.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_query.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_conv.weight", {HC_H}, 0.1f);
            load_f16(pp + ".conv1d.weight", {HC_H, 1, static_cast<int64_t>(qcfg.ple_conv_kernel_size)}, 0.15f);
        }

        for (uint32_t l = 0; l < sp.num_layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            if ((qcfg.layer_is_full_mask >> l) & 1ULL) {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_f16(p + "self_attn.q_norm.weight", {D}, 0.1f);
                load_f16(p + "self_attn.k_norm.weight", {D}, 0.1f);
                load_exl3(p + "self_attn.q_proj", H, NH * 2 * D, sp.dense_exl3_words);
                load_exl3(p + "self_attn.k_proj", H, NKV * D, sp.dense_exl3_words);
                load_exl3(p + "self_attn.v_proj", H, NKV * D, sp.dense_exl3_words);
                load_exl3(p + "self_attn.o_proj", NH * D, H, sp.dense_exl3_words);
                std::string ip = p + "self_attn.indexer.";
                const int64_t idx_dk = qcfg.indexer_head_dim;
                const int64_t idx_out = static_cast<int64_t>(qcfg.indexer_n_heads + qcfg.indexer_kv_heads) * idx_dk;
                load_exl3(ip + "index_qk_proj", H, idx_out, sp.dense_exl3_words);
                load_f16(ip + "q_layernorm.weight", {idx_dk}, 0.1f);
                load_f16(ip + "k_layernorm.weight", {idx_dk}, 0.1f);
                load_moe(p);
            } else {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_exl3(p + "linear_attn.in_proj_qkv", H, fdim_qkv, sp.dense_exl3_words);
                load_exl3(p + "linear_attn.in_proj_z", H, v_dim, sp.dense_exl3_words);
                load_exl3(p + "linear_attn.out_proj", v_dim, H, sp.dense_exl3_words);
                load_f16(p + "linear_attn.in_proj_b.weight", {NV, H}, 0.15f);
                load_f16(p + "linear_attn.in_proj_a.weight", {NV, H}, 0.15f);
                load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(qcfg.linear_conv_kernel_dim)}, 0.15f);
                load_f16(p + "linear_attn.A_log", {NV}, 0.1f, -1.0f);
                load_f16(p + "linear_attn.dt_bias", {NV}, 0.1f);
                load_f16(p + "linear_attn.norm.weight", {DV}, 0.1f, 1.0f);
                load_moe(p);
            }
        }

        require_api(perfuse_cuda_finalize(handle, sp.num_kv_blocks, sp.block_size), "perfuse_cuda_finalize");
        require(perfuse_cuda_supports_grouped_prefill(handle) == 1,
                "staged offloaded Qwen4 model must report supports_grouped_prefill == 1");

        PerfuseCudaMemoryInfo mem{};
        require_api(perfuse_cuda_memory_info(handle, &mem), "memory_info");
        total_offloaded_expert_bytes = mem.expert_bytes;
        const uint64_t max_exps_per_layer = (mem.experts + sp.num_layers - 1) / sp.num_layers;
        max_layer_expert_bytes = max_exps_per_layer * per_expert_bytes;
        require(mem.experts > 0 && mem.expert_bytes > 0 && mem.staging_bytes > 0,
                "model must have staged offloaded experts");
    }
};

struct PrefillOutputs {
    uint32_t sampled_token = 0;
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

PrefillOutputs run_prefill_sequence(
    const SyntheticOffloadQwen4& m,
    uint64_t seq_id,
    const std::vector<uint32_t>& tokens,
    uint32_t step_chunk_size,
    uint32_t prefix_split = 0 // if > 0, runs [0..prefix_split) first, then [prefix_split..end)
) {
    const uint32_t T = static_cast<uint32_t>(tokens.size());
    const uint32_t bs = m.spec.block_size;
    const uint32_t total_blocks = (T + bs - 1) / bs;
    std::vector<int32_t> block_table(total_blocks);
    std::iota(block_table.begin(), block_table.end(), 0);

    auto run_range = [&](uint32_t start, uint32_t end, uint32_t chunk_sz, bool sample_last) -> uint32_t {
        uint32_t sampled = 0;
        for (uint32_t pos = start; pos < end; pos += chunk_sz) {
            const uint32_t ct = std::min(chunk_sz, end - pos);
            const bool is_final = sample_last && (pos + ct == end);
            std::vector<uint32_t> step_toks(tokens.begin() + pos, tokens.begin() + pos + ct);
            std::vector<uint32_t> step_pos(ct);
            std::vector<int32_t> step_slots(ct);
            for (uint32_t i = 0; i < ct; ++i) {
                step_pos[i] = pos + i;
                step_slots[i] = static_cast<int32_t>(pos + i); // identity block mapping
            }
            const uint32_t qstarts[2] = {0u, ct};
            const uint32_t ctx_len = pos + ct;
            const uint32_t sample_idx = ct - 1;
            PerfuseCudaSamplingParams sp{};
            sp.temperature = 0.0f;
            sp.top_p = 1.0f;
            sp.top_k = 0;
            sp.seed = 0;
            sp.repetition_penalty = 1.0f;

            uint32_t slot = 0;
            require_api(perfuse_cuda_submit_step(
                m.handle,
                step_toks.data(), ct,
                nullptr, 0,
                step_pos.data(), ct,
                step_slots.data(), ct,
                qstarts, 2,
                &ctx_len, 1,
                &seq_id, 1,
                block_table.data(), total_blocks, total_blocks,
                is_final ? &sample_idx : nullptr, is_final ? 1u : 0u,
                is_final ? &seq_id : nullptr, is_final ? 1u : 0u,
                is_final ? &sp : nullptr, is_final ? 1u : 0u,
                nullptr, 0,
                &slot), "submit_step");
            require_api(perfuse_cuda_collect_step(
                m.handle, slot, is_final ? &sampled : nullptr, is_final ? 1u : 0u), "collect_step");
        }
        return sampled;
    };

    PrefillOutputs out;
    if (prefix_split > 0 && prefix_split < T) {
        (void)run_range(0, prefix_split, m.spec.max_batched_tokens, false);
        out.sampled_token = run_range(prefix_split, T, step_chunk_size, true);
    } else {
        out.sampled_token = run_range(0, T, step_chunk_size, true);
    }

    const size_t num_gdn = m.spec.num_layers - __builtin_popcountll(m.spec.full_mask);
    const size_t num_full = __builtin_popcountll(m.spec.full_mask);
    const size_t fdim_qkv = (2 * m.spec.linear_nk + m.spec.linear_nv) * 128;
    const size_t conv_slot_elems = fdim_qkv * (m.qcfg.linear_conv_kernel_dim - 1);
    const size_t rec_slot_elems = static_cast<size_t>(m.spec.linear_nv) * 128 * 128;
    const size_t written_pools = T / m.spec.indexer_cr;
    const size_t qsa_layer_elems = static_cast<size_t>(m.spec.num_kv_blocks) *
        (m.spec.block_size / m.spec.indexer_cr) * m.qcfg.indexer_head_dim;
    const size_t kv_block_bytes = static_cast<size_t>(m.spec.num_kv_heads) *
        m.spec.block_size * m.spec.head_dim * sizeof(uint16_t);
    const size_t kv_layer_bytes = static_cast<size_t>(m.spec.num_kv_blocks) * kv_block_bytes;

    std::vector<uint16_t> full_qsa(num_full * qsa_layer_elems);
    std::vector<uint8_t> full_kv_k(num_full * kv_layer_bytes);
    std::vector<uint8_t> full_kv_v(num_full * kv_layer_bytes);

    out.logits_f16.resize(m.spec.vocab_size);
    out.gdn_conv.resize(num_gdn * conv_slot_elems);
    out.gdn_rec.resize(num_gdn * rec_slot_elems);

    require_api(perfuse_cuda_qwen4_test_copy_logits(m.handle, out.logits_f16.data(), out.logits_f16.size()), "copy logits");
    require_api(perfuse_cuda_qwen4_test_copy_seq_state(
        m.handle, seq_id,
        out.gdn_conv.data(), out.gdn_conv.size(),
        out.gdn_rec.data(), out.gdn_rec.size(),
        full_qsa.data(), full_qsa.size(),
        full_kv_k.data(), full_kv_k.size(),
        full_kv_v.data(), full_kv_v.size()), "copy seq state");

    // Extract only the written prefix blocks/pools (avoiding unallocated tail garbage in VRAM).
    const size_t written_qsa_elems = written_pools * m.qcfg.indexer_head_dim;
    const size_t written_kv_bytes = static_cast<size_t>(total_blocks) * kv_block_bytes;
    out.qsa_pooled_k.resize(num_full * written_qsa_elems);
    out.kv_k.resize(num_full * written_kv_bytes);
    out.kv_v.resize(num_full * written_kv_bytes);
    for (size_t f = 0; f < num_full; ++f) {
        std::memcpy(out.qsa_pooled_k.data() + f * written_qsa_elems,
                    full_qsa.data() + f * qsa_layer_elems,
                    written_qsa_elems * sizeof(uint16_t));
        std::memcpy(out.kv_k.data() + f * written_kv_bytes,
                    full_kv_k.data() + f * kv_layer_bytes,
                    written_kv_bytes);
        std::memcpy(out.kv_v.data() + f * written_kv_bytes,
                    full_kv_v.data() + f * kv_layer_bytes,
                    written_kv_bytes);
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

    OffloadModelSpec sp;
    sp.int8_prefill = false;
    sp.max_batched_tokens = 1024;
    sp.offload_mib = 20;

    // 3200 tokens = 4 chunks (1024 + 1024 + 1024 + 128), crossing QSA sparse threshold (> 259)!
    std::vector<uint32_t> prompt(3200);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 131 + 17) % sp.vocab_size);

    // Baseline: standard column-major chunked prefill (4 chunks of 1024).
    SyntheticOffloadQwen4 ref_model;
    ref_model.build(sp);
    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(ref_model.handle, 0, 0, 0, -1), "disable grouped");
    PrefillOutputs ref = run_prefill_sequence(ref_model, 1, prompt, 1024);
    require(ref.grouped_calls == 0, "baseline must not run grouped prefill");
    // Chunks 0, 1, 2 have T=1024 >= PREFETCH_ROWS(1024); chunk 3 has T=128 < PREFETCH_ROWS -> 3 full H2D passes.
    require(ref.standard_h2d == 3ULL * ref_model.total_offloaded_expert_bytes,
            "baseline expected 3 standard H2D passes for 3 chunks >= 1024");
    const uint64_t one_layer_bytes = ref_model.max_layer_expert_bytes;

    // Case A: G = 1 layer per group (4 groups on 4 layers).
    {
        SyntheticOffloadQwen4 grp_model;
        grp_model.build(sp);
        const uint64_t budget_g1 = align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_model.handle, 1024, 16384, budget_g1, 1), "cfg G=1");
        PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 3200);
        require(got.grouped_calls == 1 && got.last_groups == 4 && got.last_chunks == 4, "G=1 stats");
        require(got.grouped_h2d == grp_model.total_offloaded_expert_bytes,
                "G=1 must transfer each layer's cold experts exactly once");
        require(got.standard_h2d == 0, "G=1 must not run standard prefetch");
        compare_outputs_exact(ref, got, "FP16 G=1 (4 groups)");
    }

    // Case B: G = 2 layers per group (2 groups on 4 layers).
    {
        SyntheticOffloadQwen4 grp_model;
        grp_model.build(sp);
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_model.handle, 1024, 16384, budget_g2, 1), "cfg G=2");
        PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 3200);
        require(got.grouped_calls == 1 && got.last_groups == 2 && got.last_chunks == 4, "G=2 stats");
        require(got.grouped_h2d == grp_model.total_offloaded_expert_bytes, "G=2 single H2D pass");
        compare_outputs_exact(ref, got, "FP16 G=2 (2 groups)");
    }

    // Case C: G = 4 layers per group (1 group, zero host_streams traffic).
    {
        SyntheticOffloadQwen4 grp_model;
        grp_model.build(sp);
        const uint64_t budget_g4 = 4ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_model.handle, 1024, 16384, budget_g4, 1), "cfg G=4");
        PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 3200);
        require(got.grouped_calls == 1 && got.last_groups == 1 && got.last_chunks == 4, "G=4 stats");
        require(got.grouped_h2d == grp_model.total_offloaded_expert_bytes, "G=4 single H2D pass");
        compare_outputs_exact(ref, got, "FP16 G=4 (1 group)");
    }

    // Case D: Multi-macro-chunk with non-divisible macro_chunk=2500 (snaps cleanly to 2048 -> 2 macro-chunks, G=2).
    {
        SyntheticOffloadQwen4 grp_model;
        grp_model.build(sp);
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_model.handle, 1024, 2500, budget_g2, 1), "cfg multi-macro non-divisible");
        PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 3200);
        require(got.grouped_calls == 1 && got.last_groups == 2 && got.last_chunks == 4, "multi-macro stats");
        require(got.grouped_h2d == 2ULL * grp_model.total_offloaded_expert_bytes,
                "2 macro-chunks must transfer 2x expert passes (vs 3x standard)");
        compare_outputs_exact(ref, got, "FP16 multi-macro (2500->2048)");
    }

    // Case G: Back-to-back async dual-slot grouped prefill (slot 0: 1536 tokens, slot 1: 1664 tokens,
    // exercising overlapped dual slots + host_streams growth while slot 0 is in flight).
    {
        SyntheticOffloadQwen4 grp_async;
        grp_async.build(sp);
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_async.handle, 1024, 16384, budget_g2, 1), "cfg dual-slot async");
        const uint32_t bs = sp.block_size;
        const uint32_t total_blocks = static_cast<uint32_t>((prompt.size() + bs - 1) / bs);
        std::vector<int32_t> bt(total_blocks);
        std::iota(bt.begin(), bt.end(), 0);
        const uint64_t sid = 1;
        auto submit_range = [&](uint32_t pos, uint32_t ct, bool sample_last) -> uint32_t {
            std::vector<uint32_t> toks(prompt.begin() + pos, prompt.begin() + pos + ct);
            std::vector<uint32_t> poss(ct);
            std::vector<int32_t> slots(ct);
            for (uint32_t i = 0; i < ct; ++i) { poss[i] = pos + i; slots[i] = static_cast<int32_t>(pos + i); }
            const uint32_t qs[2] = {0u, ct};
            const uint32_t ctx = pos + ct;
            const uint32_t sidx = ct - 1;
            PerfuseCudaSamplingParams sparams{};
            sparams.temperature = 0.0f; sparams.top_p = 1.0f; sparams.repetition_penalty = 1.0f;
            uint32_t slot = 0;
            require_api(perfuse_cuda_submit_step(
                grp_async.handle, toks.data(), ct, nullptr, 0,
                poss.data(), ct, slots.data(), ct, qs, 2, &ctx, 1, &sid, 1,
                bt.data(), total_blocks, total_blocks,
                sample_last ? &sidx : nullptr, sample_last ? 1u : 0u,
                sample_last ? &sid : nullptr, sample_last ? 1u : 0u,
                sample_last ? &sparams : nullptr, sample_last ? 1u : 0u,
                nullptr, 0, &slot), "async dual-slot submit");
            return slot;
        };
        // Submit BOTH grouped steps asynchronously before collecting either!
        uint32_t s0 = submit_range(0, 1536, false);
        uint32_t s1 = submit_range(1536, 1664, true);
        uint32_t sampled = 0;
        require_api(perfuse_cuda_collect_step(grp_async.handle, s0, nullptr, 0), "collect s0");
        require_api(perfuse_cuda_collect_step(grp_async.handle, s1, &sampled, 1), "collect s1");
        uint64_t gcalls = 0, gh2d = 0, sh2d = 0;
        require_api(perfuse_cuda_qwen4_test_grouped_prefill_stats(
            grp_async.handle, &gcalls, &gh2d, &sh2d, nullptr, nullptr), "dual-slot stats");
        require(gcalls == 2 && sh2d == 0, "both back-to-back async steps must run grouped");
        require(sampled == ref.sampled_token, "dual-slot async sampled token mismatch");
        std::printf("  [FP16 dual-slot async (1536+1664)] tok=%u/%u gcalls=%llu\n",
                    ref.sampled_token, sampled, static_cast<unsigned long long>(gcalls));
    }

    // Case E: Non-zero prefix continuation (prefix [0..1024) standard, suffix [1024..3200) grouped with reset=0).
    {
        SyntheticOffloadQwen4 grp_model;
        grp_model.build(sp);
        const uint64_t budget_g2 = 2ULL * align_up(one_layer_bytes);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_model.handle, 1024, 16384, budget_g2, 1), "cfg prefix-cont");
        PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 2176, 1024);
        require(got.grouped_calls == 1 && got.last_groups == 2 && got.last_chunks == 3, "prefix-cont stats");
        require(got.standard_h2d == grp_model.total_offloaded_expert_bytes, "prefix chunk 1x standard H2D");
        require(got.grouped_h2d == grp_model.total_offloaded_expert_bytes, "suffix grouped 1x H2D");
        compare_outputs_exact(ref, got, "FP16 prefix continuation (start=1024)");
    }

    // Case F: Single-token final micro-chunk (T = 2049 = 1024 + 1024 + 1, exercises chunk_decode_math == true).
    {
        std::vector<uint32_t> prompt_tail1(prompt.begin(), prompt.begin() + 2049);
        SyntheticOffloadQwen4 ref_t1, grp_t1;
        ref_t1.build(sp);
        grp_t1.build(sp);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(ref_t1.handle, 0, 0, 0, -1), "disable grouped t1");
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_t1.handle, 1024, 16384, 2ULL * align_up(one_layer_bytes), 1), "cfg tail=1");
        PrefillOutputs r1 = run_prefill_sequence(ref_t1, 1, prompt_tail1, 1024);
        PrefillOutputs g1 = run_prefill_sequence(grp_t1, 1, prompt_tail1, 2049);
        require(g1.grouped_calls == 1 && g1.last_chunks == 3, "tail=1 stats");
        compare_outputs_exact(r1, g1, "FP16 tail=1 (2049 tokens)");
    }
    std::printf("  PASS: Layer-Grouped vs Column-Major FP16 equivalence\n");
}

// ============================================================================
// 4. Staged INT8 MoE prefill (--int8-prefill + --offload-mib)
// ============================================================================

void test_grouped_int8_prefill() {
    std::printf("[4/5] Testing Layer-Grouped Prefill with --int8-prefill enabled...\n");
    OffloadModelSpec sp;
    sp.int8_prefill = true;
    sp.max_batched_tokens = 1024;
    sp.offload_mib = 20;

    // 4096 tokens = 4 chunks of 1024 (all >= 256 -> all run INT8 MoE).
    std::vector<uint32_t> prompt(4096);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 257 + 31) % sp.vocab_size);

    SyntheticOffloadQwen4 ref_model, grp_model;
    ref_model.build(sp);
    grp_model.build(sp);
    const uint64_t one_layer_bytes = ref_model.max_layer_expert_bytes;

    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(ref_model.handle, 0, 0, 0, -1), "disable grouped int8");
    PrefillOutputs ref = run_prefill_sequence(ref_model, 1, prompt, 1024);
    require(ref.standard_h2d == 4ULL * ref_model.total_offloaded_expert_bytes,
            "standard INT8 must transfer 4x expert passes");

    // 4a. G=4 (single group): identical compact HC boundaries -> bit-exact match with staged INT8 MoE.
    {
        SyntheticOffloadQwen4 grp_g4;
        grp_g4.build(sp);
        require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
            grp_g4.handle, 1024, 16384, 4ULL * align_up(one_layer_bytes), 1), "enable grouped int8 G=4");
        PrefillOutputs got = run_prefill_sequence(grp_g4, 1, prompt, 4096);
        require(got.grouped_h2d == grp_g4.total_offloaded_expert_bytes, "INT8 G=4 must transfer 1x expert pass");
        require(got.grouped_calls == 1 && got.last_groups == 1 && got.last_chunks == 4, "INT8 G=4 stats");
        compare_outputs_exact(ref, got, "INT8 G=4 (bit-exact)", 0.0f);
    }

    // 4b. G=2 (2 groups): group boundary preserves FP32 streams instead of FP16 compact HC rounding.
    require_api(perfuse_cuda_qwen4_test_configure_grouped_prefill(
        grp_model.handle, 1024, 16384, 2ULL * align_up(one_layer_bytes), 1), "enable grouped int8");

    PrefillOutputs got = run_prefill_sequence(grp_model, 1, prompt, 4096);

    require(got.grouped_h2d == grp_model.total_offloaded_expert_bytes,
            "grouped INT8 must transfer 1x expert pass (4x H2D reduction)");
    require(got.grouped_calls == 1 && got.last_groups == 2 && got.last_chunks == 4, "grouped INT8 stats");

    const float logit_diff = max_abs_diff_f16(ref.logits_f16, got.logits_f16);
    const float rec_diff = max_abs_diff_f32(ref.gdn_rec, got.gdn_rec);
    std::printf("  [INT8 G=2] tok=%u/%u logit_diff=%.6g rec_diff=%.6g h2d_ratio=%.1fx\n",
                ref.sampled_token, got.sampled_token, logit_diff, rec_diff,
                static_cast<double>(ref.standard_h2d) / static_cast<double>(got.grouped_h2d));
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
    OffloadModelSpec sp;
    sp.int8_prefill = false;
    sp.max_batched_tokens = 1024;
    sp.offload_mib = 20;

    SyntheticOffloadQwen4 m;
    m.build(sp);

    size_t free_before = 0, total_vram = 0;
    require(cudaMemGetInfo(&free_before, &total_vram) == cudaSuccess, "cudaMemGetInfo before");

    std::vector<uint32_t> prompt(3072);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 73 + 5) % sp.vocab_size);

    // Default auto mode (no test override).
    PrefillOutputs got = run_prefill_sequence(m, 1, prompt, 3072);
    require(got.grouped_calls == 1, "auto mode must trigger grouped prefill for 3072 > 1024");
    require(got.grouped_h2d == m.total_offloaded_expert_bytes, "auto mode must transfer experts once");
    require(got.standard_h2d == 0, "auto mode must not fall back to standard prefetch");

    // Verify transient dynamic staging and alt_streams were freed after collect_step.
    size_t free_after = 0;
    require(cudaMemGetInfo(&free_after, &total_vram) == cudaSuccess, "cudaMemGetInfo after");
    const int64_t retained_mib = (static_cast<int64_t>(free_before) - static_cast<int64_t>(free_after)) / (1024 * 1024);
    std::printf("  [auto] groups=%u chunks=%u retained_vram_delta=%lld MiB\n",
                got.last_groups, got.last_chunks, static_cast<long long>(retained_mib));
    // Scratchpads grow to micro_chunk=1024 (not 3072); transient dynamic_staging must be released.
    require(retained_mib < 512, "transient grouped prefill VRAM must not leak");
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
