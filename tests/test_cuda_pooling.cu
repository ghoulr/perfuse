#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"

#include <cmath>
#include <cstdio>
#include <numeric>

namespace {
using namespace perfuse_test;
constexpr uint32_t H = 2048, I = 1024, D = 128, Q = 2048, KV = 1024, V = 256;
constexpr uint32_t page = 16, pages = 32;

void load_weights(uint64_t model, bool vision) {
    std::mt19937 rng(1321);
    std::uniform_real_distribution<float> random(-0.035f, 0.035f);
    auto weight = [&](const std::string& key, std::initializer_list<int64_t> shape) {
        size_t n = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
        std::vector<uint16_t> data(n);
        float bias = shape.size() == 1 && key.find("weight") != std::string::npos ? 1.f : 0.f;
        for (auto& x : data) x = bf16_to_bits(__float2bfloat16(random(rng) + bias));
        require_api(perfuse_cuda_load_weight(model, reinterpret_cast<const uint8_t*>(key.data()), key.size(),
            0, shape.begin(), shape.size(), reinterpret_cast<const uint8_t*>(data.data()), n * 2), key);
    };
    weight("model.embed_tokens.weight", {V, H});
    weight("model.norm.weight", {H});
    for (int layer = 0; layer < 3; ++layer) {
        const std::string p = "model.layers." + std::to_string(layer) + ".";
        weight(p + "input_layernorm.weight", {H});
        weight(p + "post_attention_layernorm.weight", {H});
        weight(p + "self_attn.q_norm.weight", {D});
        weight(p + "self_attn.k_norm.weight", {D});
        weight(p + "self_attn.q_proj.weight", {Q, H});
        weight(p + "self_attn.k_proj.weight", {KV, H});
        weight(p + "self_attn.v_proj.weight", {KV, H});
        weight(p + "self_attn.o_proj.weight", {H, Q});
        weight(p + "mlp.gate_proj.weight", {I, H});
        weight(p + "mlp.up_proj.weight", {I, H});
        weight(p + "mlp.down_proj.weight", {H, I});
    }
    if (!vision) return;
    auto affine = [&](std::string key, int out, int in = 0) {
        key = "model.visual." + key;
        if (in) weight(key + ".weight", {out, in});
        else weight(key + ".weight", {out});
        weight(key + ".bias", {out});
    };
    weight("model.visual.patch_embed.proj.weight", {128, 3, 2, 16, 16});
    weight("model.visual.patch_embed.proj.bias", {128});
    weight("model.visual.pos_embed.weight", {16, 128});
    for (int layer = 0; layer < 3; ++layer) {
        const auto p = "blocks." + std::to_string(layer) + ".";
        affine(p + "norm1", 128);
        affine(p + "attn.qkv", 384, 128);
        affine(p + "attn.proj", 128, 128);
        affine(p + "norm2", 128);
        affine(p + "mlp.linear_fc1", 256, 128);
        affine(p + "mlp.linear_fc2", 128, 256);
    }
    for (int i = 0; i < 4; ++i) {
        const auto p = i ? "deepstack_merger_list." + std::to_string(i - 1) + "." : "merger.";
        affine(p + "norm", i ? 512 : 128);
        affine(p + "linear_fc1", 512, 512);
        affine(p + "linear_fc2", H, 512);
    }
}

struct Query {
    uint32_t seq, start, end;
    uint64_t image = 0;
};

uint32_t submit(uint64_t model, const std::vector<Query>& batch, uint32_t dim) {
    std::vector<uint32_t> tokens, positions, starts{0}, contexts;
    std::vector<int32_t> slots, tables;
    std::vector<PerfuseCudaVisionSlice> media;
    uint32_t stride = 0;
    for (auto q : batch) stride = std::max(stride, (q.end + page - 1) / page);
    for (auto q : batch) {
        const uint32_t first = pages * q.seq;
        for (uint32_t b = 0; b < stride; ++b) tables.push_back(b * page < q.end ? int(first + b) : -1);
        // Six image tokens at [1,7) advance MRoPE by three positions.
        if (q.image && q.start < 7 && q.end > 1) {
            auto begin = std::max(1u, q.start);
            media.push_back({q.image, starts.back() + begin - q.start, begin - 1, std::min(q.end, 7u) - begin, 0});
        }
        for (uint32_t i = q.start; i < q.end; ++i) {
            tokens.push_back((73 * i + q.seq) % V);
            positions.push_back(q.image && i > 0 ? (i < 7 ? 1 : i - 3) : i);
            slots.push_back(first * page + i);
        }
        starts.push_back(tokens.size());
        contexts.push_back(q.end);
    }
    const size_t n = batch.size(), t = tokens.size();
    uint32_t ticket;
    require_api(perfuse_cuda_submit_batch(model, tokens.data(), t, nullptr, 0, positions.data(), t,
        slots.data(), t, starts.data(), n+1, contexts.data(), n, nullptr, 0, tables.data(), tables.size(),
        stride, nullptr, 0, nullptr, 0, nullptr, 0, media.data(), media.size(), nullptr, 0, 0, nullptr, 0,
        1, nullptr, 0, dim, &ticket), "submit pooling");
    return ticket;
}

std::vector<float> collect(uint64_t model, uint32_t ticket, size_t rows, size_t dim) {
    std::vector<float> out(rows * dim);
    require_api(perfuse_cuda_collect_embedding(model, ticket, out.data(), out.size()), "collect pooling");
    for (size_t row = 0; row < rows; ++row) {
        auto begin = out.begin() + row * dim;
        double norm = std::inner_product(begin, begin + dim, begin, 0.);
        require(std::abs(norm - 1.) < 1e-6, "non-unit pooling output");
    }
    return out;
}

void check_batch(uint64_t model, const std::vector<Query>& queries) {
    for (uint32_t dim : {512u, H}) {
        std::vector<float> expected;
        for (auto q : queries) {
            auto single = collect(model, submit(model, {q}, dim), 1, dim);
            expected.insert(expected.end(), single.begin(), single.end());
        }
        auto mixed = submit(model, queries, dim);
        // Reuse forward scratch and collect the two different shapes out of order.
        auto tail = queries;
        auto& q = tail.back();
        require_api(perfuse_cuda_collect_step(model, submit(model, {{q.seq, 0, q.end - 1, q.image}}, 0),
                                              nullptr, 0), "prefix");
        require(collect(model, mixed, queries.size(), dim) == expected, "mixed batch differs from singles");
        q.start = q.end - 1;
        auto sliced = collect(model, submit(model, tail, dim), tail.size(), dim);
        require(sliced == expected, "chunked singleton tail changed a pooled row");
    }
}

void check_vision(uint64_t model) {
    // Synthetic 16x16 gray JPEG.
    uint8_t jpeg[] = {
        255, 216, 255, 224, 0, 16, 74, 70, 73, 70, 0, 1, 1, 0, 0, 1,
        0, 1, 0, 0, 255, 219, 0, 67, 0, 6, 4, 5, 6, 5, 4, 6,
        6, 5, 6, 7, 7, 6, 8, 10, 16, 10, 10, 9, 9, 10, 20, 14,
        15, 12, 16, 23, 20, 24, 24, 23, 20, 22, 22, 26, 29, 37, 31, 26,
        27, 35, 28, 22, 22, 32, 44, 32, 35, 38, 39, 41, 42, 41, 25, 31,
        45, 48, 45, 40, 48, 37, 40, 41, 40, 255, 192, 0, 11, 8, 0, 16,
        0, 16, 1, 1, 17, 0, 255, 196, 0, 21, 0, 1, 1, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 255, 196, 0,
        20, 16, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 255, 218, 0, 8, 1, 1, 0, 0, 63, 0, 161, 1, 255,
        217,
    };
    uint64_t a, b;
    require_api(perfuse_cuda_encode_image(model, jpeg, sizeof jpeg, 2, 3, 0, &a), "encode first");
    require_api(perfuse_cuda_wait_image(model, a), "claim first");
    require_api(perfuse_cuda_encode_image(model, jpeg, sizeof jpeg, 3, 2, 0, &b), "encode second");
    const std::vector<Query> mixed = {{1, 0, 17, a}, {3, 0, 21}, {2, 0, 97, b}};
    auto both = collect(model, submit(model, mixed, H), mixed.size(), H);
    auto plain = collect(model, submit(model, {{1, 0, 17}}, H), 1, H);
    require(!std::equal(plain.begin(), plain.end(), both.begin()), "image query matched text-only pooling");
    check_batch(model, mixed);
    auto original = collect(model, submit(model, {{1, 0, 17, a}}, H), 1, H);
    require_api(perfuse_cuda_collect_step(model, submit(model, {{1, 0, 3, a}}, 0), nullptr, 0), "image prefix");
    auto tail = collect(model, submit(model, {{1, 3, 17, a}}, H), 1, H);
    require(std::equal(tail.begin(), tail.end(), both.begin()), "image split changed output");
    perfuse_cuda_release_image(model, a);
    perfuse_cuda_release_image(model, b);
    // Flip the six DC amplitude bits: gray 153 -> 103, with identical grid and MRoPE.
    jpeg[sizeof jpeg - 4] ^= 0x3f;
    uint64_t darker;
    require_api(perfuse_cuda_encode_image(model, jpeg, sizeof jpeg, 2, 3, 0, &darker), "encode darker");
    auto changed = collect(model, submit(model, {{1, 0, 17, darker}}, H), 1, H);
    require(changed != original, "changing only the image pixels did not affect pooling");
    perfuse_cuda_release_image(model, darker);
    std::puts("[PASS] mixed text, independent images and image split");
}
} // namespace

int main() {
    const PerfuseCudaModelConfig cfg{V, H, I, 3, Q/D, KV/D, D, pages*page, 1e-6f, 5000000.f, 1, 0, 0, 0};
    const PerfuseCudaVisionConfig vcfg{3, 128, 256, 2, 16, 16, 2, 250, {0, 1, 2}, 3};
    uint64_t model;
    require_api(perfuse_cuda_create(&cfg, &model), "create");
    require_api(perfuse_cuda_configure_vision(model, &vcfg), "configure vision");
    bool vision = perfuse_cuda_supports_images(model);
    load_weights(model, vision);
    require_api(perfuse_cuda_finalize(model, pages * 40, page), "finalize");
    check_batch(model, {{0, 0, 1}, {2, 0, 17}, {1, 0, 64}, {3, 0, 129}, {4, 0, 257}});
    std::vector<Query> wide;
    for (uint32_t i = 0; i < 33; ++i) wide.push_back({i, 0, (i % 5) + 1});
    auto all = collect(model, submit(model, wide, H), wide.size(), H);
    auto last = collect(model, submit(model, {wide.back()}, H), 1, H);
    require(std::equal(last.begin(), last.end(), all.end() - H), "tail above sampling capacity");
    require(perfuse_cuda_collect_embedding(model, submit(model, wide, H), last.data(), H) != 0,
            "accepted a single vector for a multi-row ticket");
    std::puts("[PASS] BF16 512/2048, paged batches, singleton tails and output bounds");
    if (vision) check_vision(model);
    perfuse_cuda_destroy(model);
}
