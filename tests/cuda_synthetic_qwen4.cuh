#pragma once

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"
#include <unistd.h>

namespace perfuse_test {

struct SyntheticSpec {
    uint32_t vocab_size = 256;
    uint32_t hidden_size = 256;
    uint32_t num_layers = 4;
    uint64_t full_mask = (1ULL << 3);
    uint32_t num_heads = 8;
    uint32_t num_kv_heads = 1;
    uint32_t head_dim = 256;
    uint32_t max_seq_len = 2560;
    uint32_t hc_count = 4;
    uint32_t hc_lowrank = 64;
    uint32_t linear_nk = 2;
    uint32_t linear_nv = 2;
    uint32_t num_experts = 4;
    uint32_t topk = 2;
    uint32_t moe_inter = 128;
    uint32_t shared_inter = 128;
    uint32_t rotary_dim = 64;
    uint32_t indexer_budget = 2048;
    uint32_t indexer_cr = 4;
    int32_t ple_layer_idx = 1;
    uint32_t ple_embed_dim = 64;
    uint32_t num_kv_blocks = 256;
    uint32_t block_size = 16;
    bool with_indexer = true;
    bool with_mtp = false;
    bool int8_prefill = false;
    int64_t dense_exl3_words = 32; // 32=2bit, 48=3bit, 64=4bit, 80=5bit
    int64_t expert_exl3_words = 32;
    int64_t last_expert_words = 0; // if >0, zero scales on expert E-1 and use this words count to force generic MoE
    bool zero_last_expert = false;
    uint32_t seed = 424242u;
    uint32_t offload_mib = 0;
    uint32_t max_batched_tokens = 1024;
    float stddev = 0.12f;
    float projection_scale = 0.2f;
    float gate_scale = 0.5f;
    float embedding_scale = 1.5f;
};

struct SyntheticQwen4 {
    uint64_t handle = 0;
    std::string tmp_dir;
    PerfuseCudaModelConfig mcfg{};
    PerfuseCudaQwen4Config qcfg{};
    SyntheticSpec spec{};
    uint64_t total_offloaded_expert_bytes = 0;
    uint64_t max_layer_expert_bytes = 0;
    uint32_t graph_max_blocks = 0;

    ~SyntheticQwen4() {
        if (handle) perfuse_cuda_destroy(handle);
        if (!tmp_dir.empty()) {
            std::string f = tmp_dir + "/ngram_embedding.safetensors";
            unlink(f.c_str());
            rmdir(tmp_dir.c_str());
        }
    }

    void build(const SyntheticSpec& sp) {
        spec = sp;
        graph_max_blocks = (sp.max_seq_len + sp.block_size - 1) / sp.block_size;

        if (sp.ple_layer_idx >= 0) {
            char tmpl[] = "/tmp/perfuse-qwen4-test-XXXXXX";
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
        if (sp.with_mtp) {
            require_api(perfuse_cuda_configure_qwen4_mtp_rounds(handle), "perfuse_cuda_configure_qwen4_mtp_rounds");
        }

        const int64_t H = mcfg.hidden_size;
        const int64_t MOE_I = qcfg.moe_intermediate_size;
        uint64_t per_expert_bytes = 0;
        if (sp.offload_mib) {
            // Configure OffloadPool with staged per-layer cold experts.
            const uint64_t proj_trellis_bytes =
                static_cast<uint64_t>((H / 16) * (MOE_I / 16) * sp.expert_exl3_words) * sizeof(uint16_t);
            per_expert_bytes = 3ULL * proj_trellis_bytes;
            const size_t total_exps = static_cast<size_t>(sp.num_layers) * sp.num_experts;
            std::vector<uint64_t> exp_bytes(total_exps, per_expert_bytes);
            std::vector<uint32_t> exp_order(total_exps);
            for (size_t i = 0; i < total_exps; ++i) exp_order[i] = i % sp.num_experts;
            require_api(perfuse_cuda_plan_qwen4_offload(
                handle, sp.offload_mib, sp.max_batched_tokens,
                exp_bytes.data(), exp_bytes.size(), exp_order.data(), exp_order.size()),
                "perfuse_cuda_plan_qwen4_offload");
        }

        std::mt19937 rng(sp.seed);
        std::normal_distribution<float> norm(0.0f, sp.stddev);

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
            load_f16(pfx + ".hc_norm.weight", {HC_H}, 0.1f, 0.0f);
            load_f16(pfx + ".input_mix_weight_down.weight", {RANK, HC_H}, sp.projection_scale);
            load_f16(pfx + ".input_mix_weight_up.weight", {HC_H, RANK}, sp.projection_scale);
            if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, HC_H}, sp.projection_scale);
        };

        auto load_moe = [&](const std::string& p) {
            load_f16(p + "mlp.gate.weight", {E, H}, sp.gate_scale);
            load_f16(p + "mlp.shared_expert_gate.weight", {1, H}, 0.2f);
            load_exl3(p + "mlp.shared_expert.gate_proj", H, SH_I, sp.dense_exl3_words);
            load_exl3(p + "mlp.shared_expert.up_proj", H, SH_I, sp.dense_exl3_words);
            load_exl3(p + "mlp.shared_expert.down_proj", SH_I, H, sp.dense_exl3_words);
            for (int64_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                const bool zero = e == E - 1 && sp.zero_last_expert;
                const auto words = zero && sp.last_expert_words > 0 ? sp.last_expert_words : sp.expert_exl3_words;
                load_synthetic_exl3_weight(handle, rng, ep + "gate_proj", H, MOE_I, words, zero);
                load_synthetic_exl3_weight(handle, rng, ep + "up_proj", H, MOE_I, words, zero);
                load_synthetic_exl3_weight(handle, rng, ep + "down_proj", MOE_I, H, words, zero);
            }
        };

        load_f16("model.embed_tokens.weight", {V, H}, sp.embedding_scale);
        load_exl3("lm_head", H, V, sp.dense_exl3_words);
        load_hc("model.hyper_connection_mixer", false);

        if (sp.ple_layer_idx >= 0) {
            std::string pp = "model.layers." + std::to_string(sp.ple_layer_idx) + ".ple";
            load_f16(pp + ".key_proj.weight", {HC_H, static_cast<int64_t>(qcfg.ple_embed_dim)}, sp.projection_scale);
            load_f16(pp + ".value_proj.weight", {H, static_cast<int64_t>(qcfg.ple_embed_dim)}, sp.projection_scale);
            load_f16(pp + ".norm_key.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_query.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_conv.weight", {HC_H}, 0.1f);
            load_f16(pp + ".conv1d.weight", {HC_H, 1, static_cast<int64_t>(qcfg.ple_conv_kernel_size)}, sp.projection_scale);
        }

        auto load_full_attn_layer = [&](const std::string& p) {
            load_hc(p + "attn_hyper_connection", true);
            load_hc(p + "mlp_hyper_connection", true);
            load_f16(p + "self_attn.q_norm.weight", {D}, 0.1f);
            load_f16(p + "self_attn.k_norm.weight", {D}, 0.1f);
            load_exl3(p + "self_attn.q_proj", H, NH * 2 * D, sp.dense_exl3_words);
            load_exl3(p + "self_attn.k_proj", H, NKV * D, sp.dense_exl3_words);
            load_exl3(p + "self_attn.v_proj", H, NKV * D, sp.dense_exl3_words);
            load_exl3(p + "self_attn.o_proj", NH * D, H, sp.dense_exl3_words);
            if (sp.with_indexer) {
                std::string ip = p + "self_attn.indexer.";
                const int64_t idx_dk = qcfg.indexer_head_dim;
                const int64_t idx_out = static_cast<int64_t>(qcfg.indexer_n_heads + qcfg.indexer_kv_heads) * idx_dk;
                load_exl3(ip + "index_qk_proj", H, idx_out, sp.dense_exl3_words);
                load_f16(ip + "q_layernorm.weight", {idx_dk}, 0.1f);
                load_f16(ip + "k_layernorm.weight", {idx_dk}, 0.1f);
            }
            load_moe(p);
        };

        for (uint32_t l = 0; l < mcfg.num_hidden_layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            if ((qcfg.layer_is_full_mask >> l) & 1ULL) {
                load_full_attn_layer(p);
            } else {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_exl3(p + "linear_attn.in_proj_qkv", H, fdim_qkv, sp.dense_exl3_words);
                load_exl3(p + "linear_attn.in_proj_z", H, v_dim, sp.dense_exl3_words);
                load_exl3(p + "linear_attn.out_proj", v_dim, H, sp.dense_exl3_words);
                load_f16(p + "linear_attn.in_proj_b.weight", {NV, H}, sp.projection_scale);
                load_f16(p + "linear_attn.in_proj_a.weight", {NV, H}, sp.projection_scale);
                load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(qcfg.linear_conv_kernel_dim)}, sp.projection_scale);
                load_f16(p + "linear_attn.A_log", {NV}, 0.1f, -1.0f);
                load_f16(p + "linear_attn.dt_bias", {NV}, 0.1f);
                load_f16(p + "linear_attn.norm.weight", {DV}, 0.1f, 1.0f);
                load_moe(p);
            }
        }

        if (sp.with_mtp) {
            load_f16("mtp.pre_fc_norm_hidden.weight", {HC_H}, 0.1f);
            load_f16("mtp.pre_fc_norm_embedding.weight", {H}, 0.1f);
            load_exl3("mtp.fc_hidden", H, H, sp.dense_exl3_words);
            load_exl3("mtp.fc_embedding", H, H, sp.dense_exl3_words);
            load_full_attn_layer("mtp.layers.0.");
            load_hc("mtp.hyper_connection_mixer", false);
        }

        require_api(perfuse_cuda_finalize(handle, sp.num_kv_blocks, sp.block_size), "perfuse_cuda_finalize");
        if (sp.offload_mib) {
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
    }
};

} // namespace perfuse_test
