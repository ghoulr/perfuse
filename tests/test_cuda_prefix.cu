#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"

#include <array>
#include <cstdio>
#include <numeric>

extern "C" int32_t perfuse_cuda_qwen4_test_copy_logits(uint64_t, uint16_t*, size_t);

namespace {
using namespace perfuse_test;

// Keep the 4B projection widths. Two layers make errors in cached attention
// observable in the next layer's keys and values.
constexpr uint32_t H = 2560, I = 9728, D = 128, Q = 4096, KV = 1024, V = 256;
constexpr uint32_t page = 16, pages = 128;
using Logits = std::array<uint16_t, V>;

struct CachedWeight {
    std::string name;
    int64_t rows, cols;
    uint32_t id;
    std::vector<uint16_t> data;
};

const std::vector<CachedWeight>& cached_weights() {
    static const std::vector<CachedWeight> weights = [] {
        std::vector<CachedWeight> out;
        std::mt19937 rng(7841);
        std::uniform_real_distribution<float> random(-0.035f, 0.035f);
        auto add = [&](std::string name, int64_t rows, int64_t cols = 0, uint32_t id = 0) {
            name += ".weight";
            std::vector<uint16_t> data(rows * (cols ? cols : 1));
            for (auto& x : data) x = bf16_to_bits(__float2bfloat16(random(rng) + (cols ? 0.f : 1.f)));
            out.push_back({std::move(name), rows, cols, id, std::move(data)});
        };
        add("model.embed_tokens", V, H);
        add("model.norm", H);
        for (int layer = 0; layer < 2; ++layer) {
            const std::string p = "model.layers." + std::to_string(layer) + ".";
            add(p + "input_layernorm", H);
            add(p + "post_attention_layernorm", H);
            add(p + "self_attn.q_norm", D);
            add(p + "self_attn.k_norm", D);
            add(p + "self_attn.q_proj", Q, H);
            add(p + "self_attn.k_proj", KV, H);
            add(p + "self_attn.v_proj", KV, H);
            add(p + "self_attn.o_proj", H, Q);
            add(p + "mlp.gate_proj", I, H);
            add(p + "mlp.up_proj", I, H);
            add(p + "mlp.down_proj", H, I);
        }
        for (uint32_t id : {1u, 2u}) {
            auto pair = [&](const std::string& name, int in, int out_dim) {
                add("model.layers.0." + name + ".lora_A", id * 4, in, id);
                add("model.layers.0." + name + ".lora_B", out_dim, id * 4, id);
            };
            pair("self_attn.v_proj", H, KV);
            pair("self_attn.o_proj", Q, H);
            pair("mlp.gate_proj", H, I);
            pair("mlp.down_proj", I, H);
        }
        return out;
    }();
    return weights;
}

void load_weights(uint64_t model, bool lora) {
    for (const auto& w : cached_weights()) {
        if (w.id && !lora) continue;
        const int64_t shape[] = {w.rows, w.cols};
        auto* key = reinterpret_cast<const uint8_t*>(w.name.data());
        auto* values = reinterpret_cast<const uint8_t*>(w.data.data());
        if (w.id)
            require_api(perfuse_cuda_load_lora(model, w.id, key, w.name.size(), values, w.data.size()*2,
                                               w.rows, w.cols, 0, 4.f), w.name);
        else
            require_api(perfuse_cuda_load_weight(model, key, w.name.size(), 0, shape, w.cols ? 2 : 1,
                                                 values, w.data.size()*2), w.name);
    }
}

struct Query {
    uint32_t seq, adapter, begin, end;
    uint32_t salt = 0;
};

std::vector<Logits> step(uint64_t model, std::initializer_list<Query> batch, bool prefill = true) {
    std::vector<uint32_t> tokens, pos, starts{0}, contexts, indices, adapters;
    std::vector<int32_t> slots, blocks;
    std::vector<uint64_t> seqs;
    for (auto q : batch) {
        const int32_t first = (q.seq - 1) * pages;
        for (uint32_t i = 0; i < pages; ++i) blocks.push_back(first + i);
        for (uint32_t i = q.begin; i < q.end; ++i) {
            tokens.push_back((i * 73 + q.salt) % V);
            pos.push_back(i);
            slots.push_back(first * page + i);
        }
        starts.push_back(tokens.size());
        contexts.push_back(q.end);
        indices.push_back(tokens.size() - 1);
        seqs.push_back(q.seq);
        adapters.push_back(q.adapter);
    }
    const size_t n = batch.size(), t = tokens.size();
    std::vector<PerfuseCudaSamplingParams> greedy(n, {0.f, 1.f, 0, 0, 0.f, 0.f, 1.f});
    uint32_t ticket;
    require_api(perfuse_cuda_submit_batch(model, tokens.data(), t, nullptr, 0, pos.data(), t,
        slots.data(), t, starts.data(), n+1, contexts.data(), n, seqs.data(), n, blocks.data(),
        blocks.size(), pages, indices.data(), n, seqs.data(), n, greedy.data(), n, nullptr, 0,
        nullptr, 0, 0, nullptr, 0, prefill, adapters.data(), n, 0, &ticket), "submit");
    std::vector<uint32_t> out(n);
    require_api(perfuse_cuda_collect_step(model, ticket, out.data(), n), "collect");
    std::vector<Logits> logits(n);
    require_api(perfuse_cuda_qwen4_test_copy_logits(model, logits.front().data(), n * V), "logits");
    return logits;
}

Logits test_prefix(bool fp8, bool lora, bool int4) {
    const PerfuseCudaModelConfig cfg{V, H, I, 2, Q/D, KV/D, D, pages*page, 1e-6f, 5000000.f, 1, 0, fp8, 0};
    require(perfuse_cuda_fp8_prefix_stable(&cfg, page), "aligned 4B projections");
    uint64_t model;
    require_api(perfuse_cuda_create(&cfg, &model), "create");
    struct Guard {
        uint64_t model;
        ~Guard() { perfuse_cuda_destroy(model); }
    } guard{model};
    if (int4) require_api(perfuse_cuda_configure_kv_cache_dtype(model, PERFUSE_CUDA_KV_CACHE_INT4), "INT4 KV");
    load_weights(model, lora);
    require_api(perfuse_cuda_finalize(model, pages*4, page), "finalize");

    constexpr uint32_t prefix = 15*page, end = prefix + 1;
    const uint32_t a = lora ? 1 : 0, b = lora ? 2 : 0;
    const auto cold = step(model, {{1, a, 0, end}})[0];
    const auto other = step(model, {{2, b, 0, end}})[0];
    if (lora) require(other != cold, "different adapters must change logits");
    const auto mixed = step(model, {{2, b, 0, end}, {3, 0, 0, end}, {1, a, 0, end}});
    require(mixed[0] == other && mixed[2] == cold, "mixed cold prefill");

    // Reuse the first request's full pages under a new sequence. Never replay
    // the prefix or share the source's final (partially filled) page.
    perfuse_cuda_release_seq(model, 1);
    std::array<uint32_t, prefix/page> src, dst;
    std::iota(src.begin(), src.end(), 0u);
    std::iota(dst.begin(), dst.end(), 3*pages);
    require_api(perfuse_cuda_kv_copy_blocks(model, src.data(), src.size(), dst.data(), dst.size()), "reuse");
    require(step(model, {{4, a, prefix, end}})[0] == cold, "cached singleton tail");
    require(step(model, {{4, a, prefix, end}}, false)[0] == cold, "decode from cached prefix");
    // Move the same cached tail across small GEMM and long prefill plans.
    // Full 7-size projection-plan sweep runs on native-KV base for both BF16 and FP8;
    // INT4 KV and LoRA check representative small/large boundaries since KV format does not alter GEMM dispatch.
    const std::vector<uint32_t> row_sweep = (!int4 && !lora)
        ? std::vector<uint32_t>{16u, 17u, 32u, 33u, 64u, 512u, 2048u}
        : (!int4 ? std::vector<uint32_t>{16u, 64u, 2048u} : std::vector<uint32_t>{16u, 64u});
    for (uint32_t rows : row_sweep) {
        auto batch = step(model, {{3, 0, 0, rows-1, 27}, {4, a, prefix, end}});
        require(batch[1] == cold, "projection plan changed cached tail logits");
    }
    const auto hit = step(model, {{3, 0, 0, 65, 27}, {4, a, prefix, end}, {2, b, 128, end}});
    require(hit[1] == cold && hit[2] == other, "mixed cached tails");

    step(model, {{4, a, 0, prefix, 11}});
    require(step(model, {{4, a, prefix, end}})[0] != cold, "logits must depend on the cached prefix");
    // Move a 64-key tile between masked and unmasked softmax iterations.
    step(model, {{1, a, 0, 47}});
    step(model, {{1, a, 47, 48}});
    step(model, {{2, b, 0, 7, 11}, {1, a, 48, 126}});
    require(step(model, {{1, a, 126, end}})[0] == cold, "chunked prefill with interior singleton");
    for (uint64_t id = 1; id <= 4; ++id) perfuse_cuda_release_seq(model, id);
    return mixed[1];
}
} // namespace

int main() {
    for (bool fp8 : {true, false}) for (bool int4 : {false, true}) {
        if (fp8 && !perfuse_test::gpu_supports_fp8()) continue;
        const auto base = test_prefix(fp8, false, int4);
        require(test_prefix(fp8, true, int4) == base, "registering LoRA must not change the base");
        std::printf("[PASS] Qwen3 %s %s KV cached, chunked and mixed logits\n",
                    fp8 ? "FP8" : "BF16", int4 ? "INT4" : "native");
    }
}
