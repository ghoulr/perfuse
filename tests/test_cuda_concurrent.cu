/*
Verification & benchmark suite for Milestone N1-A:
  - Concurrent B = 1, 2, 4, 8, 16 pure-decode CUDA Graph replay vs eager mode:
    * Bit-exact match on sampled tokens AND exported hidden states (export_layer_mask)
    * Dense and QSA sparse (ctx > 67) modes
    * PLE async overlap enabled (ple_stream + double-buffered ple_ready slots)
    * GPU-resident sampling penalties (presence / frequency / repetition) and grammar logit_mask
    * Growing context lengths across KV block boundaries and dynamic sequence slot swaps
  - Buffer growth / decode graph invalidation & recapture safety (B = 2 -> 8 -> 16 -> 2,
    recurrent pool growth, layer hidden export toggle)
  - Mixed/multi-sequence prefill fast paths:
    * Multi-sequence QSA scoring (MMA on CUDA, half-warp on ROCm)
      including boundary tiles straddling decode + prefill sequences
    * Multi-sequence INT8 prefill (int8_prefill::project, moe_grouped_int8, compact HC)
    * Zero cross-sequence contamination and tight equivalence with scalar/FP16 reference
  - Microbenchmark comparing eager vs CUDA Graph decode latency for B = 1, 2, 4, 8, 16

Build & run:
  cmake --build pkg/backend_cuda/csrc/build --target perfuse_cuda_ops check_concurrent -j
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_concurrent
*/

#include "cuda_synthetic_qwen4.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <functional>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" int32_t perfuse_cuda_qwen4_test_copy_logits(uint64_t, uint16_t*, size_t);

// Observe actual graph launches without adding counters to the inference path.
struct GraphTrace {
    std::unordered_map<cudaGraphExec_t, cudaGraph_t> captures;
    cudaGraphExec_t launched = nullptr;
    size_t instantiations = 0;
};
static thread_local GraphTrace* trace = nullptr;

struct ScopedGraphTrace : GraphTrace {
    ScopedGraphTrace() { trace = this; }
    ~ScopedGraphTrace() { trace = nullptr; }
};

#if defined(__HIP_PLATFORM_AMD__)
extern "C" hipError_t hipGraphInstantiate(hipGraphExec_t* exec, hipGraph_t graph,
                                          hipGraphNode_t* error, char* log, size_t size) {
    static auto instantiate = reinterpret_cast<decltype(&hipGraphInstantiate)>(dlsym(RTLD_NEXT, "hipGraphInstantiate"));
    const auto rc = instantiate(exec, graph, error, log, size);
#else
extern "C" cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) {
    const auto rc = cudaGraphInstantiateWithFlags(exec, graph, flags);
#endif
    if (trace && rc == cudaSuccess) {
        trace->captures[*exec] = graph;
        ++trace->instantiations;
    }
    return rc;
}

#if defined(__HIP_PLATFORM_AMD__)
extern "C" hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&hipGraphLaunch)>(dlsym(RTLD_NEXT, "hipGraphLaunch"));
#else
extern "C" cudaError_t CUDARTAPI cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(dlsym(RTLD_NEXT, "cudaGraphLaunch"));
#endif
    const auto rc = launch(exec, stream);
    if (trace && rc == cudaSuccess) trace->launched = exec;
    return rc;
}

namespace {

using namespace perfuse_test;

thread_local int g_fail_new_after = -1;
thread_local int g_new_count = 0;
thread_local bool g_new_fail_triggered = false;

struct ScopedNewFail {
    explicit ScopedNewFail(int after_n) {
        g_new_count = 0;
        g_new_fail_triggered = false;
        g_fail_new_after = after_n;
    }
    ~ScopedNewFail() { g_fail_new_after = -1; }
    bool triggered() const { return g_new_fail_triggered; }
};

template <typename SetupFn, typename AttemptFn, typename OnSuccessFn, typename OnFailureFn>
void run_alloc_fault_sweep(
    int max_k,
    const std::string& label,
    SetupFn&& setup,
    AttemptFn&& attempt,
    OnSuccessFn&& on_success,
    OnFailureFn&& on_failure
) {
    bool observed_failure = false;
    bool reached_clean_success = false;
    for (int k = 0; k < max_k; ++k) {
        auto ctx = setup(k);
        int32_t rc = 0;
        bool fail_triggered = false;
        {
            ScopedNewFail fail(k);
            rc = attempt(k, ctx);
            fail_triggered = fail.triggered();
        }
        if (rc == 0) {
            on_success(k, ctx);
            if (!fail_triggered) {
                reached_clean_success = true;
                break;
            }
            continue;
        }
        require(fail_triggered, label + " failed at k=" + std::to_string(k) + " without triggering fault injection");
        observed_failure = true;
        on_failure(k, ctx);
    }
    require(observed_failure, label + " fault injection never triggered a failing allocation");
    require(reached_clean_success, label + " fault injection sweep must reach clean success");
}


struct SeqState {
    uint64_t id = 0;
    uint32_t ctx_len = 0;
    std::vector<int32_t> blocks;
};

struct BlockAllocator {
    uint32_t next_block = 0;
    uint32_t max_blocks = 0;
    uint32_t block_size = 16;

    int32_t ensure_slot(SeqState& seq, uint32_t pos) {
        uint32_t bidx = pos / block_size;
        while (seq.blocks.size() <= bidx) {
            require(next_block < max_blocks, "out of synthetic KV blocks");
            seq.blocks.push_back(static_cast<int32_t>(next_block++));
        }
        return seq.blocks[bidx] * static_cast<int32_t>(block_size) + static_cast<int32_t>(pos % block_size);
    }
};

PerfuseCudaSamplingParams greedy_sampling(bool with_penalties = false) {
    PerfuseCudaSamplingParams p{};
    p.temperature = 0.0f;
    p.top_p = 1.0f;
    p.top_k = 0;
    p.seed = 12345u;
    if (with_penalties) {
        p.presence_penalty = 0.6f;
        p.frequency_penalty = 0.35f;
        p.repetition_penalty = 1.15f;
    } else {
        p.presence_penalty = 0.0f;
        p.frequency_penalty = 0.0f;
        p.repetition_penalty = 1.0f;
    }
    return p;
}

void load_qwen3_weights(uint64_t handle, const PerfuseCudaModelConfig& cfg, bool exl3, bool lora) {
    std::mt19937 rng(345);
    std::normal_distribution<float> norm(0.f, 0.07f);
    auto weight = [&](const std::string& name, std::vector<int64_t> shape) {
        const size_t n = std::accumulate(shape.begin(), shape.end(), size_t{1}, std::multiplies<>());
        std::vector<float> data(n);
        for (float& x : data) x = (shape.size() == 1 ? 1.f : 0.f) + norm(rng);
        require_api(perfuse_cuda_load_weight(handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
            2, shape.data(), shape.size(), reinterpret_cast<const uint8_t*>(data.data()), n * sizeof(float)), name);
    };
    auto projection = [&](const std::string& name, int64_t in, int64_t out) {
        if (exl3) load_synthetic_exl3_weight(handle, rng, name, in, out);
        else weight(name + ".weight", {out, in});
    };
    const int64_t H = cfg.hidden_size, I = cfg.intermediate_size, D = cfg.head_dim;
    const std::string p = "model.layers.0.";
    weight("model.embed_tokens.weight", {cfg.vocab_size, H});
    weight("model.norm.weight", {H});
    weight(p + "input_layernorm.weight", {H});
    weight(p + "post_attention_layernorm.weight", {H});
    weight(p + "self_attn.q_norm.weight", {D});
    weight(p + "self_attn.k_norm.weight", {D});
    projection(p + "self_attn.q_proj", H, cfg.num_attention_heads * D);
    projection(p + "self_attn.k_proj", H, cfg.num_key_value_heads * D);
    projection(p + "self_attn.v_proj", H, cfg.num_key_value_heads * D);
    projection(p + "self_attn.o_proj", cfg.num_attention_heads * D, H);
    projection(p + "mlp.gate_proj", H, I);
    projection(p + "mlp.up_proj", H, I);
    projection(p + "mlp.down_proj", I, H);
    projection("lm_head", H, cfg.vocab_size);
    if (!lora) return;
    for (uint32_t id : {1u, 2u}) {
        auto factor = [&](const std::string& suffix, int rows, int cols) {
            const std::string name = p + "mlp.down_proj.lora_" + suffix + ".weight";
            std::vector<float> data(rows * cols);
            for (auto& x : data) x = norm(rng);
            require_api(perfuse_cuda_load_lora(handle, id, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(float), rows, cols, 2, 8.f), name);
        };
        factor("A", id * 4, I);
        factor("B", H, id * 4);
    }
}

enum class Qwen3Weights { BF16, FP8, EXL3 };

std::vector<uint32_t> collect_tokens(uint64_t handle, uint32_t ticket, size_t count, uint32_t vocab_size) {
    std::vector<uint32_t> tokens(count, UINT32_MAX);
    require_api(perfuse_cuda_collect_step(handle, ticket, tokens.data(), count), "collect_step");
    for (auto token : tokens) require(token < vocab_size, "invalid sampled token");
    return tokens;
}

void test_qwen3_decode_graphs(Qwen3Weights weights, bool lora = false) {
    const bool fp8 = weights == Qwen3Weights::FP8;
    const bool exl3 = weights == Qwen3Weights::EXL3;
    const auto tag = std::string(exl3 ? "EXL3" : fp8 ? "FP8" : "BF16") + (lora ? "+LoRA" : "");
    constexpr int V = 256, B = 3, steps = 5;
    PerfuseCudaModelConfig cfg{V, 256, 512, 1, 2, 1, 128, 64, 1e-6f, 100000.f, 0, 0, fp8, 0};
    uint64_t handle = 0;
    require_api(perfuse_cuda_create(&cfg, &handle), "Qwen3 create");
    struct Guard {
        uint64_t handle;
        ~Guard() { perfuse_cuda_destroy(handle); }
    } guard{handle};
    if (exl3) require_api(perfuse_cuda_configure_exl3(handle), "Qwen3 EXL3");
    load_qwen3_weights(handle, cfg, exl3, lora);
    ScopedGraphTrace graphs;
    require_api(perfuse_cuda_finalize(handle, 16, 16), "Qwen3 finalize");
    const auto prewarmed = graphs.instantiations;
    cudaGraphExec_t deferred = nullptr, ordinary = nullptr;

    // Rotate the sequences and adapters each step. Compare explicit inputs in eager
    // mode with two in-flight graph submissions linked by the GPU token relay.
    std::vector<std::vector<uint32_t>> expected(steps, std::vector<uint32_t>(B));
    std::vector<uint16_t> reference[steps];
    for (bool eager : {true, false}) {
        uint32_t tickets[steps]{};
        const uint32_t stride = eager ? cfg.max_seq_len / 16 + 1 : 1;
        std::vector<int32_t> tables(B * stride);
        auto collect = [&](int step) {
            const auto out = collect_tokens(handle, tickets[step], B, V);
            if (eager) expected[step] = out;
            else require(out == expected[step], tag + " relay mismatch at step " + std::to_string(step));
        };
        for (uint32_t t = 0; t < expected.size(); ++t) {
            const bool mask = t == 0 || t == 2 || t == 4;
            const bool penalty = t == 1 || t == 2;
            const bool prefill_tail = t == 4 && weights == Qwen3Weights::BF16;
            const bool relay = !eager && t > 0;
            const int masked_row = t % B;
            uint32_t input[B]{}, ids[B], pos[B], ctx[B], starts[] = {0, 1, 2, 3};
            int32_t slots[B], prev[] = {1, 2, 0}, offsets[] = {-1, -1, -1};
            uint64_t seq[B];
            PerfuseCudaSamplingParams params[B];
            for (int i = 0; i < B; ++i) {
                ids[i] = (i + t) % B;
                seq[i] = ids[i] + 1;
                tables[i * stride] = ids[i];
                slots[i] = ids[i] * 16 + t;
                pos[i] = t;
                ctx[i] = t + 1;
                if (prefill_tail && i == masked_row) prev[i] = -1;
                if (!t || prev[i] < 0) input[i] = 7;
                else if (eager) input[i] = expected[t-1][prev[i]];
                params[i] = greedy_sampling(penalty && ids[i] == 0);
            }
            const uint32_t forced = 37 + 41 * t;
            uint32_t words[V / 32]{};
            words[forced / 32] = 1u << (forced % 32);
            offsets[masked_row] = 0;
            graphs.launched = nullptr;
            require_api(perfuse_cuda_submit_batch(handle, input, B, relay ? prev : nullptr, relay ? B : 0,
                pos, B, slots, B, starts, B+1, ctx, B, seq, B, tables.data(), tables.size(), stride,
                starts, B, seq, B, params, B, nullptr, 0, mask ? words : nullptr, mask ? V/32 : 0,
                mask ? V/32 : 0, mask ? offsets : nullptr, mask ? B : 0, prefill_tail,
                lora ? ids : nullptr, lora ? B : 0, 0, &tickets[t]), tag + " submit");
            // A one-row cached suffix uses the same reduction and the same graph.
            if (eager) {
                require(!graphs.launched, tag + " padded eager layout launched a decode graph");
            } else {
                if (!t) deferred = graphs.launched;
                if (!mask && !penalty) ordinary = graphs.launched;
                require(graphs.launched && graphs.launched == (mask || penalty ? deferred : ordinary),
                        tag + " decode graph was not replayed");
                require(graphs.instantiations == prewarmed + 1, tag + " expected one new logits-only graph");
            }
            if (eager) {
                collect(t);
                if (mask) require(expected[t][masked_row] == forced, tag + " forced token mismatch");
            } else if (t) collect(t - 1);
            if (penalty || prefill_tail) {
                std::vector<uint16_t> logits(B * V);
                require_api(perfuse_cuda_qwen4_test_copy_logits(handle, logits.data(), logits.size()), "Qwen3 logits");
                if (eager) reference[t] = logits;
                else require(logits == reference[t], tag + " deferred logits differ from eager");
            }
        }
        if (!eager) collect(expected.size() - 1);
        for (int id = 1; id <= B; ++id) perfuse_cuda_release_seq(handle, id);
    }
    auto nodes = [&](cudaGraphExec_t exec) {
        size_t count = 0;
        check_cuda(cudaGraphGetNodes(graphs.captures.at(exec), nullptr, &count), "decode graph nodes");
        return count;
    };
    require(nodes(deferred) + 1 == nodes(ordinary), tag + " deferred graph must omit the sampler");
    std::printf("[PASS] Qwen3 %s logits-only capture, mask/penalty replay, mixed rows and relay vs eager\n", tag.c_str());
}

struct StepResult {
    std::vector<uint32_t> tokens;
    std::vector<uint16_t> exported_hidden;
};

// Runs a batch of arbitrary per-sequence token chunks.
// Setting force_eager = true pads max_blocks_per_seq to graph_max_blocks + 1 so
// Qwen4Model::forward takes the eager launch path with identical kernels and math.
uint32_t submit_batch(
    SyntheticQwen4& model,
    BlockAllocator& alloc,
    const std::vector<SeqState*>& seqs,
    const std::vector<std::vector<uint32_t>>& seq_tokens,
    const std::vector<PerfuseCudaSamplingParams>& sampling,
    bool force_eager,
    const std::vector<uint32_t>& vocab_masks,
    const std::vector<int32_t>& mask_offsets,
    const std::vector<int32_t>& prev_slots = {}
) {
    const size_t num_seqs = seqs.size();
    require(seq_tokens.size() == num_seqs && sampling.size() == num_seqs, "batch size mismatch");

    std::vector<uint32_t> tokens, positions, query_starts(num_seqs + 1, 0), context_lens(num_seqs, 0);
    std::vector<int32_t> slot_mapping;
    std::vector<uint64_t> seq_ids(num_seqs);
    std::vector<uint32_t> sample_indices(num_seqs);

    uint32_t max_blk = 1;
    for (size_t s = 0; s < num_seqs; ++s) {
        SeqState& st = *seqs[s];
        const auto& toks = seq_tokens[s];
        require(!toks.empty(), "empty token chunk");
        for (uint32_t tok : toks) {
            uint32_t pos = st.ctx_len++;
            tokens.push_back(tok);
            positions.push_back(pos);
            slot_mapping.push_back(alloc.ensure_slot(st, pos));
        }
        query_starts[s + 1] = static_cast<uint32_t>(tokens.size());
        context_lens[s] = st.ctx_len;
        seq_ids[s] = st.id;
        sample_indices[s] = query_starts[s + 1] - 1;
        uint32_t needed = (st.ctx_len + model.spec.block_size - 1) / model.spec.block_size;
        if (needed > max_blk) max_blk = needed;
    }

    const uint32_t max_blocks_per_seq = force_eager ? (model.graph_max_blocks + 1u) : max_blk;
    std::vector<int32_t> block_tables(num_seqs * max_blocks_per_seq, 0);
    for (size_t s = 0; s < num_seqs; ++s) {
        const auto& b = seqs[s]->blocks;
        std::memcpy(block_tables.data() + s * max_blocks_per_seq, b.data(), b.size() * sizeof(int32_t));
    }

    if (trace) trace->launched = nullptr;
    uint32_t slot = 0;
    require_api(perfuse_cuda_submit_batch(
        model.handle, tokens.data(), tokens.size(), prev_slots.data(), prev_slots.size(),
        positions.data(), positions.size(), slot_mapping.data(), slot_mapping.size(),
        query_starts.data(), query_starts.size(), context_lens.data(), context_lens.size(),
        seq_ids.data(), seq_ids.size(), block_tables.data(), block_tables.size(), max_blocks_per_seq,
        sample_indices.data(), sample_indices.size(), seq_ids.data(), seq_ids.size(),
        sampling.data(), sampling.size(), nullptr, 0,
        vocab_masks.data(), vocab_masks.size(), vocab_masks.empty() ? 0 : (model.spec.vocab_size + 31u) / 32u,
        mask_offsets.data(), mask_offsets.size(),
        tokens.size() > num_seqs, nullptr, 0, 0, &slot), "submit_batch");
    if (trace && tokens.size() == num_seqs) {
        require((trace->launched != nullptr) == !force_eager,
                "unexpected Qwen4 decode graph dispatch B=" + std::to_string(num_seqs));
    }
    return slot;
}

StepResult run_batch_step(
    SyntheticQwen4& model,
    BlockAllocator& alloc,
    const std::vector<SeqState*>& seqs,
    const std::vector<std::vector<uint32_t>>& seq_tokens,
    const std::vector<PerfuseCudaSamplingParams>& sampling,
    bool force_eager,
    int export_layer_idx = -1,
    const std::vector<uint32_t>& vocab_masks = {},
    const std::vector<int32_t>& mask_offsets = {}
) {
    const auto slot = submit_batch(model, alloc, seqs, seq_tokens, sampling, force_eager, vocab_masks, mask_offsets);
    StepResult out;
    out.tokens = collect_tokens(model.handle, slot, seqs.size(), model.spec.vocab_size);
    for (size_t i = 0; i < mask_offsets.size(); ++i) {
        const auto tok = out.tokens[i];
        if (mask_offsets[i] >= 0) {
            require(vocab_masks.at(mask_offsets[i] + tok / 32) & (1u << (tok % 32)), "masked token sampled");
        }
    }

    if (export_layer_idx >= 0) {
        const size_t hc_h = static_cast<size_t>(model.qcfg.hc_count) * model.mcfg.hidden_size;
        size_t rows = 0;
        for (const auto& chunk : seq_tokens) rows += chunk.size();
        uint32_t exported_rows = 0;
        out.exported_hidden.resize(rows * hc_h, 0xffff);
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(
            model.handle, static_cast<uint32_t>(export_layer_idx),
            out.exported_hidden.data(), out.exported_hidden.size(), &exported_rows),
            "copy_exported_hidden");
        require(exported_rows == rows, "unexpected hidden export row count");
        for (size_t r = 0; r < rows; ++r) {
            uint16_t magnitude = 0;
            for (size_t i = 0; i < hc_h; ++i) {
                const auto bits = out.exported_hidden[r * hc_h + i] & 0x7fff;
                if (bits >= 0x7c00) throw std::runtime_error("non-finite exported hidden value");
                magnitude |= bits;
            }
            require(magnitude != 0, "empty hidden export row");
        }
    }
    return out;
}

double cosine_similarity_fp16(const uint16_t* a, const uint16_t* b, size_t n, float* out_max_abs = nullptr) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float max_abs = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        float fa = __half2float(perfuse_test::bits_to_half(a[i]));
        float fb = __half2float(perfuse_test::bits_to_half(b[i]));
        require(std::isfinite(fa) && std::isfinite(fb), "non-finite hidden value");
        dot += static_cast<double>(fa) * fb;
        na += static_cast<double>(fa) * fa;
        nb += static_cast<double>(fb) * fb;
        max_abs = std::max(max_abs, std::fabs(fa - fb));
    }
    if (out_max_abs) *out_max_abs = max_abs;
    require(na > 0.0 && nb > 0.0, "zero norm in hidden comparison");
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void test_decode_graphs_bit_exact() {
    SyntheticSpec sp;
    sp.max_seq_len = 512;
    sp.indexer_budget = 64; // qsa_sparse_threshold = 67

    // Two identical models: `graph_m` uses CUDA Graphs, `eager_m` uses eager launch.
    SyntheticQwen4 graph_m, eager_m;
    graph_m.build(sp);
    eager_m.build(sp);
    ScopedGraphTrace graphs;

    const int export_layer = 3;
    require_api(perfuse_cuda_qwen4_test_configure_hidden_export(graph_m.handle, 1ULL << export_layer),
                "configure hidden export (graph)");
    require_api(perfuse_cuda_qwen4_test_configure_hidden_export(eager_m.handle, 1ULL << export_layer),
                "configure hidden export (eager)");

    BlockAllocator alloc_g{0, sp.num_kv_blocks, sp.block_size};
    BlockAllocator alloc_e{0, sp.num_kv_blocks, sp.block_size};

    // --- Part 1A: Dense decode B = 1, 2, 4, 8, 16 with growing contexts + penalties + masks ---
    std::vector<SeqState> seqs_g(20), seqs_e(20);
    for (int i = 0; i < 20; ++i) {
        seqs_g[i].id = 100u + static_cast<uint64_t>(i);
        seqs_e[i].id = 100u + static_cast<uint64_t>(i);
    }

    // Prime 16 sequences with varied prompt lengths (crossing 16-token block boundaries).
    for (int i = 0; i < 16; ++i) {
        const int plen = 5 + (i * 3) % 19; // lengths 5..23
        std::vector<uint32_t> prompt(plen);
        for (int k = 0; k < plen; ++k) prompt[k] = static_cast<uint32_t>((i * 17 + k * 7 + 3) % sp.vocab_size);
        std::vector<SeqState*> sg = {&seqs_g[i]};
        std::vector<SeqState*> se = {&seqs_e[i]};
        auto rg = run_batch_step(graph_m, alloc_g, sg, {prompt}, {greedy_sampling()}, false, export_layer);
        auto re = run_batch_step(eager_m, alloc_e, se, {prompt}, {greedy_sampling()}, true, export_layer);
        require(rg.tokens == re.tokens, "prime token mismatch seq " + std::to_string(i));
        require(rg.exported_hidden == re.exported_hidden, "prime hidden mismatch seq " + std::to_string(i));
    }

    const uint32_t mask_words = (sp.vocab_size + 31u) / 32u;
    const int batch_sizes[] = {1, 2, 4, 8, 16};
    for (int B : batch_sizes) {
        std::vector<SeqState*> sg(B), se(B);
        for (int i = 0; i < B; ++i) { sg[i] = &seqs_g[i]; se[i] = &seqs_e[i]; }

        // Repeat both PLE slots before switching to deferred sampling.
        for (int step = 0; step < 6; ++step) {
            std::vector<std::vector<uint32_t>> toks(B);
            std::vector<PerfuseCudaSamplingParams> samp(B);
            const bool use_penalties = step >= 4;
            const bool use_mask = step == 5;
            for (int i = 0; i < B; ++i) {
                toks[i] = {static_cast<uint32_t>((step * 31 + i * 13 + 9) % sp.vocab_size)};
                samp[i] = greedy_sampling(use_penalties);
            }

            std::vector<uint32_t> masks;
            std::vector<int32_t> offsets;
            if (use_mask) {
                masks.resize(static_cast<size_t>(B) * mask_words, 0u);
                offsets.resize(B);
                for (int i = 0; i < B; ++i) {
                    offsets[i] = static_cast<int32_t>(i * mask_words);
                    // Allow a deterministic subset of vocab tokens per sequence.
                    for (uint32_t w = 0; w < mask_words; ++w) {
                        masks[static_cast<size_t>(i) * mask_words + w] = ((w + i) & 1) ? 0xAAAAAAAAu : 0x55555555u;
                    }
                }
            }

            const auto before = graphs.instantiations;
            auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, export_layer, masks, offsets);
            if (step == 2 || step == 3) require(graphs.instantiations == before, "dense decode did not replay");
            auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, export_layer, masks, offsets);
            require(rg.tokens == re.tokens,
                    "dense decode token mismatch B=" + std::to_string(B) + " step=" + std::to_string(step));
            require(rg.exported_hidden == re.exported_hidden,
                    "dense decode hidden mismatch B=" + std::to_string(B) + " step=" + std::to_string(step));
        }
    }

    // --- Part 1B: Dynamic sequence set changes across consecutive B = 2 replays ---
    // {seq0, seq1} -> {seq0, seq2} -> {seq3, seq16(brand new pos=0!)}
    {
        std::vector<std::pair<int, int>> pairs = {{0, 1}, {0, 2}, {3, 16}};
        for (size_t p = 0; p < pairs.size(); ++p) {
            std::vector<SeqState*> sg = {&seqs_g[pairs[p].first], &seqs_g[pairs[p].second]};
            std::vector<SeqState*> se = {&seqs_e[pairs[p].first], &seqs_e[pairs[p].second]};
            std::vector<std::vector<uint32_t>> toks = {
                {static_cast<uint32_t>((p * 19 + 5) % sp.vocab_size)},
                {static_cast<uint32_t>((p * 23 + 11) % sp.vocab_size)},
            };
            std::vector<PerfuseCudaSamplingParams> samp = {greedy_sampling(p & 1), greedy_sampling(p & 1)};
            auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, export_layer);
            auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, export_layer);
            require(rg.tokens == re.tokens, "dynamic seq swap token mismatch step " + std::to_string(p));
            require(rg.exported_hidden == re.exported_hidden, "dynamic seq swap hidden mismatch step " + std::to_string(p));
        }
    }

    // --- Part 1C: QSA sparse decode (ctx > 67) with mixed sparse + short sequences in B = 1, 2, 4 ---
    {
        // Advance seq18 and seq19 past qsa_sparse_threshold (67) in one chunk of 76.
        for (int idx : {18, 19}) {
            std::vector<uint32_t> chunk(76);
            for (int k = 0; k < 76; ++k) chunk[k] = static_cast<uint32_t>((idx * 29 + k) % sp.vocab_size);
            std::vector<SeqState*> sg = {&seqs_g[idx]};
            std::vector<SeqState*> se = {&seqs_e[idx]};
            auto rg = run_batch_step(graph_m, alloc_g, sg, {chunk}, {greedy_sampling()}, false, export_layer);
            auto re = run_batch_step(eager_m, alloc_e, se, {chunk}, {greedy_sampling()}, true, export_layer);
            require(rg.tokens == re.tokens, "sparse prime token mismatch");
        }

        // B = 1 sparse, B = 2 sparse+sparse, B = 2 sparse+dense, B = 4 mixed (2 sparse + 2 dense)
        std::vector<std::vector<int>> groups = {{18}, {18, 19}, {18, 0}, {18, 1, 19, 2}};
        for (const auto& grp : groups) {
            const int B = static_cast<int>(grp.size());
            std::vector<SeqState*> sg(B), se(B);
            for (int i = 0; i < B; ++i) { sg[i] = &seqs_g[grp[i]]; se[i] = &seqs_e[grp[i]]; }
            for (int step = 0; step < 4; ++step) {
                std::vector<std::vector<uint32_t>> toks(B);
                std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling(step == 3));
                for (int i = 0; i < B; ++i) toks[i] = {static_cast<uint32_t>((step * 17 + i * 7 + 41) % sp.vocab_size)};
                const auto before = graphs.instantiations;
                auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, export_layer);
                if (step == 2) require(graphs.instantiations == before, "sparse decode did not replay");
                auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, export_layer);
                require(rg.tokens == re.tokens, "QSA sparse decode token mismatch B=" + std::to_string(B));
                require(rg.exported_hidden == re.exported_hidden, "QSA sparse decode hidden mismatch B=" + std::to_string(B));
            }
        }
    }

    // --- Part 1D: True recurrent pool growth (>32 seqs), invalidation & recapture (B = 2 -> 8 -> 16 -> 2) ---
    {
        // Capture both dense B=2 PLE slots before reallocating the recurrent pool.
        for (int pre = 0; pre < 2; ++pre) {
            std::vector<SeqState*> sg = {&seqs_g[8], &seqs_g[9]};
            std::vector<SeqState*> se = {&seqs_e[8], &seqs_e[9]};
            std::vector<std::vector<uint32_t>> toks = {
                {static_cast<uint32_t>((pre * 13 + 7) % sp.vocab_size)},
                {static_cast<uint32_t>((pre * 13 + 17) % sp.vocab_size)},
            };
            std::vector<PerfuseCudaSamplingParams> samp(2, greedy_sampling());
            auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, export_layer);
            auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, export_layer);
            require(rg.tokens == re.tokens, "pre-growth dense B=2 capture mismatch");
            require(rg.exported_hidden == re.exported_hidden, "pre-growth dense B=2 hidden mismatch");
        }

        // Release seq 4..7, then allocate 24 brand-new sequences (ids 200..223) so active count exceeds 32
        // and forces recurrent pool reallocation -> invalidate_decode() -> clean recapture & replay.
        for (int i = 4; i < 8; ++i) {
            perfuse_cuda_release_seq(graph_m.handle, seqs_g[i].id);
            perfuse_cuda_release_seq(eager_m.handle, seqs_e[i].id);
        }
        std::vector<SeqState> extra_g(24), extra_e(24);
        for (int i = 0; i < 24; ++i) {
            extra_g[i].id = 200u + static_cast<uint64_t>(i);
            extra_e[i].id = 200u + static_cast<uint64_t>(i);
            std::vector<uint32_t> p = {static_cast<uint32_t>((i * 5 + 3) % sp.vocab_size),
                                       static_cast<uint32_t>((i * 7 + 9) % sp.vocab_size)};
            std::vector<SeqState*> sg = {&extra_g[i]};
            std::vector<SeqState*> se = {&extra_e[i]};
            auto rg = run_batch_step(graph_m, alloc_g, sg, {p}, {greedy_sampling()}, false, export_layer);
            auto re = run_batch_step(eager_m, alloc_e, se, {p}, {greedy_sampling()}, true, export_layer);
            require(rg.tokens == re.tokens, "extra seq prime mismatch " + std::to_string(i));
        }

        // First verify pool growth alone (export mask unchanged) invalidated old graphs,
        // recaptured both PLE slots, and replayed the cached graph key on a different sequence pair.
        const auto before_growth_decode = graphs.instantiations;
        for (int step_i = 0; step_i < 3; ++step_i) {
            constexpr int B = 2;
            std::vector<SeqState*> sg = {&extra_g[(step_i * 3) % extra_g.size()],
                                         &extra_g[(step_i * 3 + 1) % extra_g.size()]};
            std::vector<SeqState*> se = {&extra_e[(step_i * 3) % extra_e.size()],
                                         &extra_e[(step_i * 3 + 1) % extra_e.size()]};
            std::vector<std::vector<uint32_t>> toks = {
                {static_cast<uint32_t>((step_i * 19 + 5) % sp.vocab_size)},
                {static_cast<uint32_t>((step_i * 19 + 11) % sp.vocab_size)},
            };
            std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling());
            auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, export_layer);
            auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, export_layer);
            require(rg.tokens == re.tokens, "pool growth recapture/replay token mismatch");
            require(graphs.instantiations == before_growth_decode + std::min(step_i + 1, 2),
                    "expected recapture of both PLE slots and replay after pool growth");
            require(rg.exported_hidden == re.exported_hidden, "pool growth export hidden mismatch");
        }

        // Toggle export mask off, run recapture + replay across B = 2 -> 8 -> 16 -> 2 -> 2 -> 2
        // (three trailing B=2 steps cycle both PLE slots and guarantee a cached Graph replay),
        // then re-enable export mask and verify recapture + cached Graph replay with export enabled.
        for (int pass = 0; pass < 2; ++pass) {
            const uint64_t mask = (pass == 0) ? 0ULL : (1ULL << export_layer);
            const int exp_layer = (pass == 0) ? -1 : export_layer;
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(graph_m.handle, mask), "toggle export (graph)");
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(eager_m.handle, mask), "toggle export (eager)");

            std::vector<int> seq_order = {2, 8, 16, 2, 2, 2};
            for (size_t step_i = 0; step_i < seq_order.size(); ++step_i) {
                int B = seq_order[step_i];
                std::vector<SeqState*> sg, se;
                for (int i = 0; i < B; ++i) {
                    int ex = static_cast<int>((step_i * 3 + i) % extra_g.size());
                    sg.push_back(&extra_g[ex]);
                    se.push_back(&extra_e[ex]);
                }
                std::vector<std::vector<uint32_t>> toks(B);
                std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling());
                for (int i = 0; i < B; ++i) {
                    toks[i] = {static_cast<uint32_t>((pass * 37 + step_i * 13 + i * 5 + 1) % sp.vocab_size)};
                }
                const auto before = graphs.instantiations;
                auto rg = run_batch_step(graph_m, alloc_g, sg, toks, samp, false, exp_layer);
                if (step_i == seq_order.size() - 1) {
                    require(graphs.instantiations == before, "decode did not replay after export toggle");
                }
                auto re = run_batch_step(eager_m, alloc_e, se, toks, samp, true, exp_layer);
                require(rg.tokens == re.tokens, "invalidation recapture mismatch B=" + std::to_string(B));
                if (exp_layer >= 0) {
                    require(rg.exported_hidden == re.exported_hidden, "re-enabled export hidden mismatch");
                }
            }
        }
        for (int i = 0; i < 24; ++i) {
            perfuse_cuda_release_seq(graph_m.handle, extra_g[i].id);
            perfuse_cuda_release_seq(eager_m.handle, extra_e[i].id);
        }
    }

    // --- Part 1E: Async pipelined prev_sample_slots relay (B = 4, 2 steps in flight) ---
    {
        const int B = 4;
        std::vector<SeqState*> sg(B), se(B);
        for (int i = 0; i < B; ++i) { sg[i] = &seqs_g[i]; se[i] = &seqs_e[i]; }
        // Prime one step so last_count == B.
        std::vector<std::vector<uint32_t>> init_toks(B, {13u});
        std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling());
        auto r0g = run_batch_step(graph_m, alloc_g, sg, init_toks, samp, false, -1);
        auto r0e = run_batch_step(eager_m, alloc_e, se, init_toks, samp, true, -1);
        require(r0g.tokens == r0e.tokens, "relay init mismatch");

        std::vector<int32_t> prev(B);
        std::iota(prev.begin(), prev.end(), 0);
        const std::vector<std::vector<uint32_t>> dummy(B, {0u});
        // Keep both steps in flight on each model before collecting either one.
        const auto sg0 = submit_batch(graph_m, alloc_g, sg, dummy, samp, false, {}, {}, prev);
        const auto sg1 = submit_batch(graph_m, alloc_g, sg, dummy, samp, false, {}, {}, prev);
        const auto se0 = submit_batch(eager_m, alloc_e, se, dummy, samp, true, {}, {}, prev);
        const auto se1 = submit_batch(eager_m, alloc_e, se, dummy, samp, true, {}, {}, prev);

        for (auto [g, e] : {std::pair{sg0, se0}, std::pair{sg1, se1}}) {
            const auto graph = collect_tokens(graph_m.handle, g, B, sp.vocab_size);
            require(graph == collect_tokens(eager_m.handle, e, B, sp.vocab_size), "pipelined relay mismatch");
        }
    }

    std::printf("[PASS] Batched decode CUDA Graphs (B=1,2,4,8,16 dense + QSA sparse + PLE + penalties + masks + swaps + relay + invalidation) bit-exact vs eager\n");
}

void check_repeated_sample_row(SyntheticQwen4& m) {
    // One input row, but the final HC mixer must have room for more than 32 samples.
    constexpr int count = 33;
    const uint32_t token = 7, pos = 0, starts[] = {0, 1}, ctx = 1;
    const int32_t slot = 0, block = 0;
    uint32_t indices[count]{}, ticket = 0;
    uint64_t ids[count];
    std::iota(ids, ids + count, 1000u);
    std::vector<PerfuseCudaSamplingParams> params(count, greedy_sampling());
    auto submit = [&] {
        return perfuse_cuda_submit_step(m.handle, &token, 1, nullptr, 0, &pos, 1, &slot, 1,
            starts, 2, &ctx, 1, ids, 1, &block, 1, 1, indices, count, ids, count,
            params.data(), count, nullptr, 0, &ticket);
    };
    ids[count - 1] = ids[0];
    require(submit() != 0 && last_api_error().find("duplicate sample_seq_id") != std::string::npos,
            "duplicate sample ID must be rejected independently of input sequence IDs");
    ids[count - 1] = ids[0] + count - 1;
    require_api(submit(), "repeated sample row");
    const auto out = collect_tokens(m.handle, ticket, count, m.spec.vocab_size);
    require(std::equal(out.begin() + 1, out.end(), out.begin()), "repeated greedy samples disagree");
    std::vector<uint16_t> logits(count * m.spec.vocab_size, 0xffff);
    require_api(perfuse_cuda_qwen4_test_copy_logits(m.handle, logits.data(), logits.size()), "repeated sample logits");
    for (size_t i = 0; i < m.spec.vocab_size; ++i) {
        require((logits[i] & 0x7fff) < 0x7c00, "non-finite repeated sample logit");
    }
    require(std::equal(logits.begin() + m.spec.vocab_size, logits.end(), logits.begin()),
            "repeated sample logits disagree");
    for (auto id : ids) perfuse_cuda_release_seq(m.handle, id);
}

void test_decode_graphs_h2048_geometry() {
    SyntheticSpec sp;
    sp.num_layers = 2; // layer 0 = GDN, layer 1 = FullAttn
    sp.full_mask = (1ULL << 1);
    sp.hidden_size = 2048;
    sp.hc_lowrank = 256;
    sp.max_seq_len = 512;
    sp.linear_nk = 4;
    sp.linear_nv = 8;
    sp.num_experts = 256;
    sp.topk = 8;
    sp.moe_inter = 512;
    sp.shared_inter = 512;
    sp.indexer_budget = 512;
    sp.ple_embed_dim = 128;
    sp.num_kv_blocks = 128;
    sp.with_indexer = false;
    sp.dense_exl3_words = 64;  // 4-bit mul1
    sp.expert_exl3_words = 48; // 3-bit mul1 for both small and wide experts

    // Share one E=256 model across eager-first and graph passes (sequences are released between passes).
    SyntheticQwen4 m;
    m.build(sp);
    check_repeated_sample_row(m);
    require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export layer 1 (h2048)");
    ScopedGraphTrace graphs;

    auto run_all = [&](bool force_eager) {
        BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};

        std::vector<SeqState> seqs(16);
        for (int i = 0; i < 16; ++i) {
            seqs[i].id = 900u + static_cast<uint64_t>(i);
            std::vector<uint32_t> p(4 + (i % 5), static_cast<uint32_t>((i * 11 + 3) % sp.vocab_size));
            std::vector<SeqState*> v = {&seqs[i]};
            (void)run_batch_step(m, alloc, v, {p}, {greedy_sampling()}, force_eager, -1);
        }

        std::vector<StepResult> results;
        const int batches[] = {1, 16};
        for (int B : batches) {
            std::vector<SeqState*> v(B);
            for (int i = 0; i < B; ++i) v[i] = &seqs[i];
            // Step 2 revisits the first PLE slot before penalties change the graph key.
            cudaGraphExec_t first = nullptr;
            for (int step = 0; step < 4; ++step) {
                std::vector<std::vector<uint32_t>> toks(B);
                std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling(step == 3));
                for (int i = 0; i < B; ++i) {
                    toks[i] = {static_cast<uint32_t>((B * 7 + step * 29 + i * 5) % sp.vocab_size)};
                }
                const auto before = graphs.instantiations;
                results.push_back(run_batch_step(m, alloc, v, toks, samp, force_eager, 1));
                if (!force_eager && step == 0) first = graphs.launched;
                if (!force_eager && step == 1) require(graphs.launched != first, "H2048 reused the wrong PLE slot");
                if (!force_eager && step == 2) {
                    require(graphs.launched == first && graphs.instantiations == before, "H2048 graph did not replay");
                }
            }
        }
        for (int i = 0; i < 16; ++i) perfuse_cuda_release_seq(m.handle, seqs[i].id);
        return results;
    };

    auto re = run_all(true);
    auto rg = run_all(false);
    for (size_t i = 0; i < rg.size(); ++i) {
        require(rg[i].tokens == re[i].tokens, "h2048 token mismatch at case " + std::to_string(i));
        require(rg[i].exported_hidden == re[i].exported_hidden, "h2048 hidden mismatch at case " + std::to_string(i));
    }
    std::printf("[PASS] Full-geometry H=2048 HC=4 RANK=256 MoE-3bit decode CUDA Graphs (B=1,16) bit-exact vs eager\n");
}

void test_mixed_prefill_qsa_mma_and_int8() {
    // --- Part 2A: Multi-seq QSA (exactness + boundary tiles + zero contamination) ---
    {
        SyntheticSpec sp;
        sp.num_layers = 2; // layer 0 = GDN, layer 1 = FullAttn (D=256, NH=8, NKV=1 -> TC prefill + QSA)
        sp.full_mask = (1ULL << 1);
        sp.max_seq_len = 512;
        sp.indexer_budget = 64; // qsa_sparse_threshold = 67
        sp.ple_layer_idx = 0;
        sp.num_kv_blocks = 128;

        // Share one model across all 5 scenarios (each scenario resets blocks and releases its 3 sequences).
        SyntheticQwen4 m;
        m.build(sp);
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export layer 1");

        auto run_mixed_scenario = [&](bool order_decode_first, bool perturb_neighbors, bool chunked_scalar_ref) {
            BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};

            SeqState s_pref{1, 0, {}}, s_dec_sparse{2, 0, {}}, s_dec_dense{3, 0, {}};
            auto release_all = [&]() {
                perfuse_cuda_release_seq(m.handle, s_pref.id);
                perfuse_cuda_release_seq(m.handle, s_dec_sparse.id);
                perfuse_cuda_release_seq(m.handle, s_dec_dense.id);
            };

            // Prime BOTH s_pref and s_dec_sparse past qsa_sparse_threshold (67) so boundary tiles
            // genuinely execute multiple sparse sequences sharing tile smem (and s_dec_dense stays dense <= 67).
            auto prime_seq = [&](SeqState& s, int total, uint32_t salt) {
                std::vector<uint32_t> chunk(total);
                for (int i = 0; i < total; ++i) chunk[i] = static_cast<uint32_t>((salt + i * 3) % sp.vocab_size);
                std::vector<SeqState*> v = {&s};
                (void)run_batch_step(m, alloc, v, {chunk}, {greedy_sampling()}, false, -1);
            };
            prime_seq(s_pref, 80, 11u);
            prime_seq(s_dec_sparse, 80, perturb_neighbors ? 173u : 29u);
            prime_seq(s_dec_dense, 32, perturb_neighbors ? 211u : 53u);

            // Long prefill chunk of 283 tokens (ctx 80 -> 363, T=285 -> chunk 0 ct=256, chunk 1 t0=256 ct=29 >= 16!)
            // Covers: multi-sparse tile smem reuse, non-zero t_offset=256, and partial tail MMA tile (13 rows).
            constexpr int PREF_LEN = 283;
            std::vector<uint32_t> pref_chunk(PREF_LEN);
            for (int i = 0; i < PREF_LEN; ++i) pref_chunk[i] = static_cast<uint32_t>((71 + i * 5) % sp.vocab_size);
            std::vector<uint32_t> dec_sp_tok = {perturb_neighbors ? 99u : 17u};
            std::vector<uint32_t> dec_dn_tok = {perturb_neighbors ? 123u : 43u};

            const size_t hc_h = static_cast<size_t>(m.qcfg.hc_count) * m.mcfg.hidden_size;
            struct ScenarioOut {
                uint32_t pref_tok = 0, dec_sp_tok_out = 0, dec_dn_tok_out = 0;
                std::vector<uint16_t> pref_last_hidden;
                std::vector<uint16_t> dec_sp_hidden;
                std::vector<uint16_t> dec_dn_hidden;
            } res;

            if (chunked_scalar_ref) {
                // Scalar QSA reference: chunks <= 3 stay below MMA (max_q_len >= 4, T >= 8) and TC prefill (>= 128).
                StepResult rp;
                for (int off = 0; off < PREF_LEN; off += 3) {
                    int n = std::min(3, PREF_LEN - off);
                    std::vector<uint32_t> sub(pref_chunk.begin() + off, pref_chunk.begin() + off + n);
                    std::vector<SeqState*> v = {&s_pref};
                    rp = run_batch_step(m, alloc, v, {sub}, {greedy_sampling()}, false, 1);
                }
                res.pref_tok = rp.tokens[0];
                res.pref_last_hidden.assign(rp.exported_hidden.end() - hc_h, rp.exported_hidden.end());
                {
                    std::vector<SeqState*> v = {&s_dec_sparse};
                    auto rd = run_batch_step(m, alloc, v, {dec_sp_tok}, {greedy_sampling()}, false, 1);
                    res.dec_sp_tok_out = rd.tokens[0];
                    res.dec_sp_hidden = rd.exported_hidden;
                }
                {
                    std::vector<SeqState*> v = {&s_dec_dense};
                    auto rd = run_batch_step(m, alloc, v, {dec_dn_tok}, {greedy_sampling()}, false, 1);
                    res.dec_dn_tok_out = rd.tokens[0];
                    res.dec_dn_hidden = rd.exported_hidden;
                }
                release_all();
                return res;
            }

            std::vector<SeqState*> seqs;
            std::vector<std::vector<uint32_t>> toks;
            if (order_decode_first) {
                // [dec_sparse(1), dec_dense(1), prefill(283)]: M-block 0 straddles 2 sparse seqs + 1 dense seq!
                seqs = {&s_dec_sparse, &s_dec_dense, &s_pref};
                toks = {dec_sp_tok, dec_dn_tok, pref_chunk};
            } else {
                // [prefill(283), dec_sparse(1), dec_dense(1)]: chunk 1 (t0=256, ct=29) tail tile straddles all 3!
                seqs = {&s_pref, &s_dec_sparse, &s_dec_dense};
                toks = {pref_chunk, dec_sp_tok, dec_dn_tok};
            }
            auto r = run_batch_step(m, alloc, seqs, toks,
                                    {greedy_sampling(), greedy_sampling(), greedy_sampling()}, false, 1);

            auto hidden_row = [&](size_t row) {
                const auto first = r.exported_hidden.begin() + row * hc_h;
                return std::vector<uint16_t>(first, first + hc_h);
            };
            const int decode_idx = order_decode_first ? 0 : 1;
            const int decode_row = order_decode_first ? 0 : PREF_LEN;
            res.dec_sp_tok_out = r.tokens[decode_idx];
            res.dec_dn_tok_out = r.tokens[decode_idx + 1];
            res.pref_tok = r.tokens[order_decode_first ? 2 : 0];
            res.dec_sp_hidden = hidden_row(decode_row);
            res.dec_dn_hidden = hidden_row(decode_row + 1);
            res.pref_last_hidden = hidden_row(order_decode_first ? PREF_LEN + 1 : PREF_LEN - 1);
            release_all();
            return res;
        };

        auto ref_scalar = run_mixed_scenario(false, false, true);
        auto mix_pf = run_mixed_scenario(false, false, false);
        auto mix_df = run_mixed_scenario(true, false, false);
        auto mix_pf_pert = run_mixed_scenario(false, true, false);
        auto mix_df_pert = run_mixed_scenario(true, true, false);

        // 1. Zero cross-sequence contamination: perturbing decode sequences changes prefill output by 0.0 bits!
        require(mix_pf.pref_tok == mix_pf_pert.pref_tok, "prefill token contaminated in [prefill, dec, dec]");
        require(mix_pf.pref_last_hidden == mix_pf_pert.pref_last_hidden,
                "prefill hidden contaminated in [prefill, dec, dec]");
        require(mix_df.pref_tok == mix_df_pert.pref_tok, "prefill token contaminated in [dec, dec, prefill]");
        require(mix_df.pref_last_hidden == mix_df_pert.pref_last_hidden,
                "prefill hidden contaminated in [dec, dec, prefill] boundary tile");

        // 2. Equivalence with scalar QSA + non-TC reference across both batch orderings!
        float max_diff_pf = 0.0f, max_diff_df = 0.0f, max_diff_sp = 0.0f, max_diff_dn = 0.0f;
        double cos_pf = cosine_similarity_fp16(mix_pf.pref_last_hidden.data(), ref_scalar.pref_last_hidden.data(),
                                               ref_scalar.pref_last_hidden.size(), &max_diff_pf);
        double cos_df = cosine_similarity_fp16(mix_df.pref_last_hidden.data(), ref_scalar.pref_last_hidden.data(),
                                               ref_scalar.pref_last_hidden.size(), &max_diff_df);
        double cos_sp = cosine_similarity_fp16(mix_df.dec_sp_hidden.data(), ref_scalar.dec_sp_hidden.data(),
                                               ref_scalar.dec_sp_hidden.size(), &max_diff_sp);
        double cos_dn = cosine_similarity_fp16(mix_df.dec_dn_hidden.data(), ref_scalar.dec_dn_hidden.data(),
                                               ref_scalar.dec_dn_hidden.size(), &max_diff_dn);
        require(cos_pf > 0.9995 && cos_df > 0.9995, "QSA mixed prefill cosine mismatch");
        require(cos_sp > 0.999 && cos_dn > 0.999, "QSA mixed decode cosine mismatch");
        require(mix_pf.pref_tok == ref_scalar.pref_tok && mix_df.pref_tok == ref_scalar.pref_tok,
                "QSA mixed prefill token mismatch vs scalar reference");
        require(mix_df.dec_sp_tok_out == ref_scalar.dec_sp_tok_out && mix_df.dec_dn_tok_out == ref_scalar.dec_dn_tok_out,
                "QSA mixed decode token mismatch vs scalar reference");

        std::printf("[PASS] Mixed-batch QSA (prefill+2 decodes, both orderings + boundary tile): "
                    "zero cross-seq diff, cos=(%.6f, %.6f, %.6f, %.6f), max_abs=(%.4f, %.4f)\n",
                    cos_pf, cos_df, cos_sp, cos_dn, max_diff_pf, max_diff_df);
    }

    // --- Part 2B: Multi-seq INT8 prefill (int8_prefill::project + moe_grouped_int8 + compact HC) ---
    // Full Qwen4 H=2048, HC=4, RANK=256, MOE_I=512, E=16, K=8, 5-bit dense + 3-bit MoE (2 layers, ~150 MiB VRAM).
    {
        SyntheticSpec sp;
        sp.num_layers = 2; // layer 0 = GDN, layer 1 = FullAttn (D=256, NH=8, NKV=1)
        sp.full_mask = (1ULL << 1);
        sp.hidden_size = 2048;
        sp.hc_lowrank = 256;
        sp.max_seq_len = 1024;
        sp.linear_nk = 8;
        sp.linear_nv = 16; // fdim_qkv = 4096 (int8_prefill supported!), v_dim = 2048
        sp.num_experts = 16;
        sp.topk = 8;
        sp.moe_inter = 512;
        sp.shared_inter = 512;
        sp.ple_layer_idx = -1; // keep compact HC active across layer 0 -> layer 1
        sp.num_kv_blocks = 300;
        sp.with_indexer = false;
        sp.dense_exl3_words = 80;  // 5-bit mul1 -> triggers int8_prefill::project
        sp.expert_exl3_words = 48; // 3-bit mul1 -> triggers moe_grouped_int8

        uint64_t next_sid = 10;
        auto run_int8_case = [&](SyntheticQwen4& m, bool perturb_neighbors, int prefill_len, bool with_export) {
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, with_export ? (1ULL << 1) : 0ULL),
                        "export layer 1 (int8)");
            BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};

            SeqState s_pref{next_sid++, 0, {}}, s_dec1{next_sid++, 0, {}}, s_dec2{next_sid++, 0, {}};
            auto prime = [&](SeqState& s, int len, uint32_t salt) {
                std::vector<uint32_t> p(len);
                for (int i = 0; i < len; ++i) p[i] = static_cast<uint32_t>((salt + i * 7) % sp.vocab_size);
                std::vector<SeqState*> v = {&s};
                (void)run_batch_step(m, alloc, v, {p}, {greedy_sampling()}, false, -1);
            };
            prime(s_dec1, 20, perturb_neighbors ? 191u : 13u);
            prime(s_dec2, 25, perturb_neighbors ? 227u : 37u);

            std::vector<uint32_t> pref_toks(prefill_len);
            for (int i = 0; i < prefill_len; ++i) pref_toks[i] = static_cast<uint32_t>((5 + i * 11) % sp.vocab_size);
            std::vector<SeqState*> seqs = {&s_pref, &s_dec1, &s_dec2};
            std::vector<std::vector<uint32_t>> toks = {
                pref_toks,
                {perturb_neighbors ? 88u : 19u},
                {perturb_neighbors ? 144u : 51u},
            };
            auto result = run_batch_step(m, alloc, seqs, toks,
                                         {greedy_sampling(), greedy_sampling(), greedy_sampling()},
                                         false, with_export ? 1 : -1);
            for (auto* seq : seqs) perfuse_cuda_release_seq(m.handle, seq->id);
            return result;
        };

        // B=256 pure decode must never use approximate INT8 prefill.
        auto run_pure_decode = [&](SyntheticQwen4& m) {
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export pure decode 256");
            BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};
            std::vector<SeqState> seqs(256);
            std::vector<SeqState*> ptrs(256);
            std::vector<std::vector<uint32_t>> toks(256);
            std::vector<PerfuseCudaSamplingParams> samps(256, greedy_sampling());
            for (int i = 0; i < 256; ++i) {
                seqs[i].id = 3000u + static_cast<uint64_t>(i);
                ptrs[i] = &seqs[i];
                toks[i] = {static_cast<uint32_t>((i * 13 + 7) % sp.vocab_size)};
            }
            return run_batch_step(m, alloc, ptrs, toks, samps, false, 1);
        };

        // Keep only one model and its recurrent pool resident at a time.
        StepResult r_fp16, r_d256_fp16;
        {
            SyntheticQwen4 m_fp16;
            m_fp16.build(sp);
            r_fp16 = run_int8_case(m_fp16, false, 256, true);
            r_d256_fp16 = run_pure_decode(m_fp16);
        }
        SyntheticQwen4 m_i8;
        sp.int8_prefill = true;
        m_i8.build(sp);

        // 1) T = 258 (256 prefill + 2 decodes) with export_layer_mask: hits int8_prefill::project + moe_grouped_int8
        auto r_i8 = run_int8_case(m_i8, false, 256, true);
        auto r_i8_pert = run_int8_case(m_i8, true, 256, true);

        const size_t hc_h = static_cast<size_t>(sp.hc_count) * sp.hidden_size;
        // Exact zero cross-sequence contamination under INT8 prefill!
        require(r_i8.tokens[0] == r_i8_pert.tokens[0], "INT8 mixed prefill token contaminated by decode neighbors");
        require(std::memcmp(r_i8.exported_hidden.data() + 255 * hc_h,
                            r_i8_pert.exported_hidden.data() + 255 * hc_h,
                            hc_h * sizeof(uint16_t)) == 0,
                "INT8 mixed prefill hidden contaminated by decode neighbors");

        // Tight numerical agreement with FP16 reference across all 3 sequences.
        double cos_pref = cosine_similarity_fp16(
            r_i8.exported_hidden.data() + 255 * hc_h, r_fp16.exported_hidden.data() + 255 * hc_h, hc_h);
        double cos_d1 = cosine_similarity_fp16(
            r_i8.exported_hidden.data() + 256 * hc_h, r_fp16.exported_hidden.data() + 256 * hc_h, hc_h);
        double cos_d2 = cosine_similarity_fp16(
            r_i8.exported_hidden.data() + 257 * hc_h, r_fp16.exported_hidden.data() + 257 * hc_h, hc_h);
        require(cos_pref > 0.98 && cos_d1 > 0.98 && cos_d2 > 0.98, "INT8 mixed prefill cosine too low");

        // 2) T = 514 (512 prefill + 2 decodes) with export_layer_mask == 0: exercises compact HC residual path too!
        auto r_compact = run_int8_case(m_i8, false, 512, false);
        auto r_compact_pert = run_int8_case(m_i8, true, 512, false);
        require(r_compact.tokens[0] == r_compact_pert.tokens[0],
                "INT8 compact HC mixed prefill token contaminated by decode neighbors");

        auto r_d256_i8 = run_pure_decode(m_i8);
        require(r_d256_fp16.tokens == r_d256_i8.tokens,
                "pure decode B=256 must NOT enter INT8 (token mismatch)");
        require(r_d256_fp16.exported_hidden == r_d256_i8.exported_hidden,
                "pure decode B=256 must NOT enter INT8 (hidden mismatch)");

        std::printf("[PASS] Mixed-batch INT8 prefill (H=2048, T=258 & T=514 compact HC, prefill+2 decodes, B=256 pure decode exact): "
                    "zero cross-seq diff, cos=(%.5f, %.5f, %.5f)\n",
                    cos_pref, cos_d1, cos_d2);
    }
}

void benchmark_decode_graphs() {
    SyntheticSpec sp;
    sp.num_layers = 20;
    sp.full_mask = (1ULL << 3) | (1ULL << 7) | (1ULL << 11) | (1ULL << 15) | (1ULL << 19);
    sp.max_seq_len = 512;
    sp.num_kv_blocks = 128;

    SyntheticQwen4 model;
    model.build(sp);
    const int warmup = 6;
    const int iters = 30;

    std::printf("\n[BENCH] 20-layer Qwen4 pure-decode latency (Eager vs CUDA Graph):\n");
    std::printf("  %-4s | %-11s | %-11s | %-8s | %-12s\n", "B", "Eager (ms)", "Graph (ms)", "Speedup", "Graph tok/s");
    std::printf("  -----+-------------+-------------+----------+-------------\n");

    const int batches[] = {1, 2, 4, 8, 16};
    for (int B : batches) {
        auto measure = [&](bool force_eager) {
            BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};
            std::vector<SeqState> seqs(B);
            for (int i = 0; i < B; ++i) {
                seqs[i].id = 500u + static_cast<uint64_t>(i);
                std::vector<uint32_t> p(16, static_cast<uint32_t>((i + 3) % sp.vocab_size));
                run_batch_step(model, alloc, {&seqs[i]}, {p}, {greedy_sampling()}, force_eager);
            }
            std::vector<uint32_t> tokens(B, 7u), positions(B, 16u), query_starts(B + 1), context_lens(B, 17u);
            std::vector<int32_t> slot_mapping(B);
            std::vector<uint64_t> seq_ids(B);
            std::vector<uint32_t> sample_indices(B);
            std::vector<PerfuseCudaSamplingParams> samp(B, greedy_sampling());
            const uint32_t max_blk = force_eager ? (model.graph_max_blocks + 1u) : 2u;
            std::vector<int32_t> block_tables(static_cast<size_t>(B) * max_blk, 0);

            for (int i = 0; i < B; ++i) {
                query_starts[i] = static_cast<uint32_t>(i);
                seq_ids[i] = seqs[i].id;
                sample_indices[i] = static_cast<uint32_t>(i);
                slot_mapping[i] = alloc.ensure_slot(seqs[i], 16u);
                std::memcpy(block_tables.data() + static_cast<size_t>(i) * max_blk,
                            seqs[i].blocks.data(), seqs[i].blocks.size() * sizeof(int32_t));
            }
            query_starts[B] = static_cast<uint32_t>(B);

            std::vector<uint32_t> out(B, 0);
            auto one_step = [&]() {
                uint32_t slot = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle,
                    tokens.data(), tokens.size(),
                    nullptr, 0,
                    positions.data(), positions.size(),
                    slot_mapping.data(), slot_mapping.size(),
                    query_starts.data(), query_starts.size(),
                    context_lens.data(), context_lens.size(),
                    seq_ids.data(), seq_ids.size(),
                    block_tables.data(), block_tables.size(), max_blk,
                    sample_indices.data(), sample_indices.size(),
                    seq_ids.data(), seq_ids.size(),
                    samp.data(), samp.size(),
                    nullptr, 0,
                    &slot), "bench submit_step");
                require_api(perfuse_cuda_collect_step(model.handle, slot, out.data(), out.size()),
                            "bench collect_step");
            };

            {
                ScopedGraphTrace graphs;
                for (int w = 0; w < warmup; ++w) {
                    graphs.launched = nullptr;
                    const auto before = graphs.instantiations;
                    one_step();
                    require((graphs.launched != nullptr) == !force_eager, "unexpected benchmark graph dispatch");
                    if (w >= 2) require(graphs.instantiations == before, "benchmark graph was recaptured");
                }
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) one_step();
            auto t1 = std::chrono::steady_clock::now();
            for (const auto& seq : seqs) perfuse_cuda_release_seq(model.handle, seq.id);
            return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
        };

        const double eager_ms = measure(true);
        const double graph_ms = measure(false);
        const double speedup = eager_ms / graph_ms;
        const double tok_s = (static_cast<double>(B) * 1000.0) / graph_ms;
        std::printf("  %-4d | %11.3f | %11.3f | %7.2fx | %12.1f\n", B, eager_ms, graph_ms, speedup, tok_s);
    }
}

// Test 4: Smooth Pool Stepping, VRAM Telemetry, & Idle Working-Pool Shrink

void test_working_pool_smooth_growth_and_idle_trim() {
    // 6 GDN + 2 FullAttn layers with linear_nv=8 (~3 MiB/slot) + PLE + active QSA + MTP rounds
    // so shrinking 16 -> 2 slots frees > 40 MiB of real device VRAM while exercising every pool plane.
    SyntheticSpec sp;
    sp.num_layers = 8;
    sp.full_mask = (1ULL << 3) | (1ULL << 7);
    sp.max_seq_len = 512;
    sp.linear_nk = 4;
    sp.linear_nv = 8;
    sp.indexer_budget = 64; // qsa_sparse_threshold = 67 < max_seq_len=512 => qsa_active == true!
    sp.num_kv_blocks = 128;
    sp.with_mtp = true;
    sp.seed = 90909u;

    SyntheticQwen4 model;
    model.build(sp);
    require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 2, 0), "configure state pool for trim test");

    // Verify invalid-handle error propagation on both working_pool_info and trim_working_pool.
    {
        PerfuseCudaWorkingPoolInfo bad_info{};
        require(perfuse_cuda_working_pool_budget(0, &bad_info) == -1 && bad_info.telemetry_state == 2,
                "invalid handle working_pool_info must return -1 and set telemetry_state=2");
        uint64_t dummy_freed = 99;
        require(perfuse_cuda_trim_working_pool(0, 1, &dummy_freed) == -1 && dummy_freed == 0,
                "invalid handle trim_working_pool must return -1 and zero out_freed_bytes");
    }

    // Compute exact expected per-slot footprint including active QSA raw_k_hist + MTP QSA raw_k_hist.
    const size_t num_gdn = 6, num_full = 2;
    const size_t fdim_qkv = 2 * sp.linear_nk * 128 + sp.linear_nv * 128;
    const size_t gdn_conv_slot = fdim_qkv * (4 - 1) * sizeof(uint16_t);
    const size_t gdn_rec_slot = static_cast<size_t>(sp.linear_nv) * 128 * 128 * sizeof(float);
    const size_t ple_conv_state_len = static_cast<size_t>((4 - 1) * 3); // (ple_conv_kernel_size - 1) * ngram_size
    const size_t ple_conv_slot = static_cast<size_t>(sp.hc_count) * sp.hidden_size * ple_conv_state_len * sizeof(uint16_t);
    const size_t qsa_hist_len = 64; // next_pow2(QSA_MAX_ROLLBACK=31 + cr=4)
    const size_t qsa_slot = qsa_hist_len * 128 * sizeof(uint16_t);
    const size_t mtp_carry_slot = static_cast<size_t>(sp.hc_count) * sp.hidden_size * sizeof(uint16_t) + qsa_slot;
    const size_t penalty_slot = (sp.vocab_size + (sp.vocab_size + 31) / 32) * sizeof(uint32_t);
    const uint64_t expected_slot_bytes = static_cast<uint64_t>(
        num_gdn * (gdn_conv_slot + gdn_rec_slot) + ple_conv_slot + num_full * qsa_slot + mtp_carry_slot + penalty_slot);

    PerfuseCudaWorkingPoolInfo info{};
    require_api(perfuse_cuda_working_pool_budget(model.handle, &info), "working_pool_info initial");
    require(info.active_slots == 0 && info.pool_capacity == 1, "initial pool capacity must be 1");
    require(info.max_graph_batch == 16 && info.telemetry_state == 1, "valid max_graph_batch and telemetry_state");
    require(info.slot_bytes == expected_slot_bytes,
            "slot_bytes mismatch (QSA raw_k_hist must be active): got " + std::to_string(info.slot_bytes) +
            ", expected " + std::to_string(expected_slot_bytes));
    require(info.grow_overlap_bytes == gdn_conv_slot + gdn_rec_slot,
            "growth must cover one old GDN layer at a time");
    require(info.grow_overhead_bytes >= (64ULL << 20) &&
            info.grow_overhead_bytes < (64ULL << 20) + 16ULL * info.grow_overlap_bytes,
            "growth must reserve scratch without charging a full graph batch");
    require(info.free_vram_bytes > 0 && info.total_vram_bytes >= info.free_vram_bytes, "valid VRAM telemetry");

    auto make_stochastic = [](uint32_t seed) {
        PerfuseCudaSamplingParams p = greedy_sampling();
        p.temperature = 0.8f;
        p.top_p = 0.95f;
        p.top_k = 32;
        p.seed = seed;
        return p;
    };

    auto run_spec_batch = [&](BlockAllocator& al, std::vector<SeqState*> sptrs,
                              const std::vector<uint32_t>& anchors,
                              const std::vector<PerfuseCudaSamplingParams>& samps,
                              uint32_t drafts,
                              std::vector<uint32_t>& out_tokens,
                              std::vector<uint32_t>& out_counts) {
        const size_t B = sptrs.size();
        std::vector<PerfuseCudaSpecSeq> specs(B);
        std::vector<int32_t> bt;
        for (size_t i = 0; i < B; ++i) {
            SeqState& s = *sptrs[i];
            for (uint32_t pos = s.ctx_len; pos <= s.ctx_len + drafts; ++pos) {
                (void)al.ensure_slot(s, pos);
            }
            specs[i] = {};
            specs[i].seq_id = s.id;
            specs[i].anchor = anchors[i];
            specs[i].kv_position = s.ctx_len;
            specs[i].rope_position = s.ctx_len;
            specs[i].drafts = drafts;
            specs[i].proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
            specs[i].block_offset = static_cast<uint32_t>(bt.size());
            specs[i].block_count = static_cast<uint32_t>(s.blocks.size());
            specs[i].sampling = samps[i];
            bt.insert(bt.end(), s.blocks.begin(), s.blocks.end());
        }
        uint32_t slot = 0;
        require_api(perfuse_cuda_submit_speculative_round(
            model.handle, specs.data(), B, bt.data(), bt.size(), nullptr, 0, &slot),
            "submit_speculative_round");
        out_tokens.assign(B * (drafts + 1), 0);
        out_counts.assign(B, 0);
        std::vector<uint32_t> out_sr(B, 0);
        require_api(perfuse_cuda_collect_speculative_round(
            model.handle, slot, out_tokens.data(), out_tokens.size(),
            out_counts.data(), out_counts.size(), out_sr.data(), out_sr.size()),
            "collect_speculative_round");
        for (size_t i = 0; i < B; ++i) {
            require(out_counts[i] >= 1 && out_counts[i] <= drafts + 1, "spec round count out of range");
            sptrs[i]->ctx_len += out_counts[i];
        }
    };

    // 1. Grow smoothly through 1 -> 2 -> 4 -> 6 -> 8 -> 10 -> 12 -> 14 -> 16.
    const uint32_t expected_caps[16] = {1, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16};
    BlockAllocator alloc{0, sp.num_kv_blocks, sp.block_size};
    std::vector<SeqState> seqs(16);
    std::vector<std::vector<uint32_t>> prompts(16, std::vector<uint32_t>(16));
    std::vector<uint32_t> ref_first_tokens(16, 0);
    for (int i = 0; i < 16; ++i) {
        seqs[i].id = 7000u + static_cast<uint64_t>(i);
        for (int k = 0; k < 16; ++k) prompts[i][k] = static_cast<uint32_t>((i * 11 + k * 7 + 5) % sp.vocab_size);
        std::vector<SeqState*> v = {&seqs[i]};
        auto r = run_batch_step(model, alloc, v, {prompts[i]}, {greedy_sampling()}, false, -1);
        ref_first_tokens[i] = r.tokens[0];

        require_api(perfuse_cuda_working_pool_budget(model.handle, &info), "working_pool_info step");
        require(info.active_slots == static_cast<uint32_t>(i + 1), "active_slots mismatch during growth");
        require(info.pool_capacity == expected_caps[i],
                "smooth stepping mismatch at seq " + std::to_string(i + 1) +
                ": got " + std::to_string(info.pool_capacity) +
                ", expected " + std::to_string(expected_caps[i]));
    }

    // Save a pre-trim checkpoint on seqs[0] (at pool_capacity == 16, block-aligned len == 16)
    // BEFORE trimming so we verify checkpoint restore survives trim(16 -> 2)!
    uint64_t ckpt_pre_trim = 0;
    const int32_t s0_prefix_blk = seqs[0].blocks[0];
    require_api(perfuse_cuda_checkpoint_save(model.handle, seqs[0].id, seqs[0].ctx_len, nullptr, 0, &ckpt_pre_trim),
                "pre-trim checkpoint_save");

    // Capture untrimmed B=4 decode reference (primes B=4 decode CUDA graph) AND untrimmed MTP
    // references: batched B=2 (greedy + stochastic, primes batch_graphs), solo greedy, solo stochastic!
    std::vector<SeqState*> v4 = {&seqs[0], &seqs[1], &seqs[2], &seqs[3]};
    auto ref_b4_dec = run_batch_step(
        model, alloc, v4,
        {{ref_first_tokens[0]}, {ref_first_tokens[1]}, {ref_first_tokens[2]}, {ref_first_tokens[3]}},
        {greedy_sampling(), greedy_sampling(), greedy_sampling(), greedy_sampling()},
        false, -1);

    std::vector<uint32_t> ref_b2_toks, ref_b2_cnts;
    run_spec_batch(alloc, {&seqs[0], &seqs[1]},
                   {ref_b4_dec.tokens[0], ref_b4_dec.tokens[1]},
                   {greedy_sampling(), make_stochastic(777u)}, 2u, ref_b2_toks, ref_b2_cnts);

    std::vector<uint32_t> ref_solo_g_toks, ref_solo_g_cnts;
    run_spec_batch(alloc, {&seqs[2]}, {ref_b4_dec.tokens[2]}, {greedy_sampling()}, 2u, ref_solo_g_toks, ref_solo_g_cnts);

    std::vector<uint32_t> ref_solo_s_toks, ref_solo_s_cnts;
    run_spec_batch(alloc, {&seqs[3]}, {ref_b4_dec.tokens[3]}, {make_stochastic(888u)}, 2u, ref_solo_s_toks, ref_solo_s_cnts);

    // 2. Verify trim refuses to shrink while sequences are active (returns rc=0, freed=0).
    uint64_t active_freed = 123;
    require_api(perfuse_cuda_trim_working_pool(model.handle, 2, &active_freed), "trim while active");
    require(active_freed == 0ULL, "trim must free 0 bytes while active_slots > 0");

    // 3. Release all 16 sequences, capture VRAM, trim to keep_slots=2, verify real VRAM reclaimed.
    for (int i = 0; i < 16; ++i) {
        perfuse_cuda_release_seq(model.handle, seqs[i].id);
    }
    PerfuseCudaWorkingPoolInfo before_trim{};
    require_api(perfuse_cuda_working_pool_budget(model.handle, &before_trim), "working_pool_info before trim");
    require(before_trim.active_slots == 0 && before_trim.pool_capacity == 16, "idle pool_capacity must be 16");

    uint64_t freed_16_to_2 = 0;
    require_api(perfuse_cuda_trim_working_pool(model.handle, 2, &freed_16_to_2), "trim 16 -> 2");
    require(freed_16_to_2 > 0ULL, "trim 16 -> 2 must free > 0 bytes");

    PerfuseCudaWorkingPoolInfo after_trim2{};
    require_api(perfuse_cuda_working_pool_budget(model.handle, &after_trim2), "working_pool_info after trim 2");
    require(after_trim2.active_slots == 0 && after_trim2.pool_capacity == 2, "pool_capacity must be 2 after trim");
    require(after_trim2.free_vram_bytes > before_trim.free_vram_bytes,
            "real GPU free VRAM must increase after trimming 16 -> 2");

    // Verify restoring the PRE-TRIM checkpoint (saved while pool_capacity==16!) into seq 8001 +
    // fresh seq 8002 reproduces exact untrimmed decode AND batched B=2 (greedy + stochastic) MTP outputs!
    SeqState s_rest{8001u, 16, {s0_prefix_blk}};
    require_api(perfuse_cuda_checkpoint_restore(model.handle, ckpt_pre_trim, s_rest.id, 16, nullptr, 0),
                "post-trim restore of pre-trim checkpoint");
    SeqState s_post1{8002u, 0, {}};
    std::vector<SeqState*> v_p1 = {&s_post1};
    auto r_p1 = run_batch_step(model, alloc, v_p1, {prompts[1]}, {greedy_sampling()}, false, -1);
    require(r_p1.tokens[0] == ref_first_tokens[1], "post-trim prefill token mismatch for seq 1");

    std::vector<SeqState*> v_pair = {&s_rest, &s_post1};
    auto r_dec_pair = run_batch_step(
        model, alloc, v_pair, {{ref_first_tokens[0]}, {ref_first_tokens[1]}},
        {greedy_sampling(), greedy_sampling()}, false, -1);
    require(r_dec_pair.tokens[0] == ref_b4_dec.tokens[0],
            "post-trim restored pre-trim checkpoint decode mismatch vs untrimmed reference");
    require(r_dec_pair.tokens[1] == ref_b4_dec.tokens[1],
            "post-trim seq 1 decode mismatch vs untrimmed reference");

    std::vector<uint32_t> post_b2_toks, post_b2_cnts;
    run_spec_batch(alloc, {&s_rest, &s_post1},
                   {r_dec_pair.tokens[0], r_dec_pair.tokens[1]},
                   {greedy_sampling(), make_stochastic(777u)}, 2u, post_b2_toks, post_b2_cnts);
    require(post_b2_cnts == ref_b2_cnts, "post-trim B=2 MTP counts mismatch vs untrimmed reference");
    for (size_t s = 0; s < 2; ++s) {
        for (uint32_t k = 0; k < ref_b2_cnts[s]; ++k) {
            require(post_b2_toks[s * 3 + k] == ref_b2_toks[s * 3 + k],
                    "post-trim B=2 MTP token mismatch vs untrimmed reference");
        }
    }
    perfuse_cuda_checkpoint_free(model.handle, ckpt_pre_trim);
    perfuse_cuda_release_seq(model.handle, s_rest.id);
    perfuse_cuda_release_seq(model.handle, s_post1.id);

    // 4. Trim down to keep_slots=1, verify pool_capacity == 1, then re-grow to B=4 and verify
    // bit-exact decode across ALL 4 sequences AND bit-exact solo stochastic MTP recapture!
    uint64_t freed_2_to_1 = 0;
    require_api(perfuse_cuda_trim_working_pool(model.handle, 1, &freed_2_to_1), "trim 2 -> 1");
    require(freed_2_to_1 > 0ULL, "trim 2 -> 1 must free > 0 bytes");
    PerfuseCudaWorkingPoolInfo after_trim1{};
    require_api(perfuse_cuda_working_pool_budget(model.handle, &after_trim1), "working_pool_info after trim 1");
    require(after_trim1.pool_capacity == 1, "pool_capacity must be 1 after trim(1)");

    std::vector<SeqState> regrow(4);
    std::vector<SeqState*> rptrs(4);
    std::vector<std::vector<uint32_t>> rtoks(4);
    for (int i = 0; i < 4; ++i) {
        regrow[i].id = 9000u + static_cast<uint64_t>(i);
        rptrs[i] = &regrow[i];
        rtoks[i] = prompts[i];
    }
    auto r_regrow = run_batch_step(
        model, alloc, rptrs, rtoks,
        {greedy_sampling(), greedy_sampling(), greedy_sampling(), greedy_sampling()}, false, -1);
    for (int i = 0; i < 4; ++i) {
        require(r_regrow.tokens[i] == ref_first_tokens[i], "regrow B=4 prefill token mismatch");
    }
    std::vector<std::vector<uint32_t>> dec_toks(4);
    for (int i = 0; i < 4; ++i) dec_toks[i] = {r_regrow.tokens[i]};
    auto r_dec_b4 = run_batch_step(
        model, alloc, rptrs, dec_toks,
        {greedy_sampling(), greedy_sampling(), greedy_sampling(), greedy_sampling()}, false, -1);
    require(r_dec_b4.tokens == ref_b4_dec.tokens, "regrow B=4 decode tokens must match untrimmed reference bit-exactly");

    std::vector<uint32_t> post_solo_g_toks, post_solo_g_cnts;
    run_spec_batch(alloc, {&regrow[2]}, {r_dec_b4.tokens[2]}, {greedy_sampling()}, 2u, post_solo_g_toks, post_solo_g_cnts);
    require(post_solo_g_cnts == ref_solo_g_cnts, "regrow solo greedy MTP count mismatch");
    for (uint32_t k = 0; k < ref_solo_g_cnts[0]; ++k) {
        require(post_solo_g_toks[k] == ref_solo_g_toks[k], "regrow solo greedy MTP token mismatch");
    }

    std::vector<uint32_t> post_solo_s_toks, post_solo_s_cnts;
    run_spec_batch(alloc, {&regrow[3]}, {r_dec_b4.tokens[3]}, {make_stochastic(888u)}, 2u, post_solo_s_toks, post_solo_s_cnts);
    require(post_solo_s_cnts == ref_solo_s_cnts, "regrow solo stochastic MTP count mismatch");
    for (uint32_t k = 0; k < ref_solo_s_cnts[0]; ++k) {
        require(post_solo_s_toks[k] == ref_solo_s_toks[k], "regrow solo stochastic MTP token mismatch");
    }

    PerfuseCudaWorkingPoolInfo after_regrow{};
    require_api(perfuse_cuda_working_pool_budget(model.handle, &after_regrow), "working_pool_info after regrow");
    require(after_regrow.active_slots == 4 && after_regrow.pool_capacity == 4, "regrow B=4 pool capacity must be 4");
    for (int i = 0; i < 4; ++i) perfuse_cuda_release_seq(model.handle, regrow[i].id);

    std::printf("[PASS] Working-pool smooth stepping (1->2->4->6->8->10->12->14->16, QSA active) & idle trim "
                "(16->2 freed %.1f MiB, real VRAM +%.1f MiB; 2->1 freed %.1f MiB; pre-trim ckpt restore + "
                "B=2/solo greedy+stochastic MTP & regrow B=4 bit-exact)\n",
                static_cast<double>(freed_16_to_2) / (1024.0 * 1024.0),
                static_cast<double>(after_trim2.free_vram_bytes - before_trim.free_vram_bytes) / (1024.0 * 1024.0),
                static_cast<double>(freed_2_to_1) / (1024.0 * 1024.0));
}

// Test 5: Submit & Checkpoint Failure Rollback (Fault Injection) + R6/Preempt

void test_submit_and_checkpoint_failure_rollback() {
    SyntheticSpec sp{};
    sp.hidden_size = 128;
    sp.num_layers = 2;
    sp.full_mask = 0x2ULL;
    sp.hc_lowrank = 32;
    sp.num_heads = 4;
    sp.num_kv_heads = 2;
    sp.head_dim = 64;
    sp.rotary_dim = 32;
    sp.max_seq_len = 64;
    sp.ple_layer_idx = -1;
    sp.num_kv_blocks = 32;
    sp.with_indexer = false;
    sp.with_mtp = true;
    sp.seed = 919191u;

    const PerfuseCudaSamplingParams greedy = greedy_sampling();
    const uint32_t tok = 7, qs[2] = {0, 1}, sidx = 0;

    auto submit_single_tok = [&](uint64_t handle, uint64_t sid, uint32_t t, uint32_t p, int32_t blk,
                                 uint32_t& out_slot, const int32_t* prev = nullptr) -> int32_t {
        int32_t smap = blk * 16 + static_cast<int32_t>(p % 16);
        uint32_t ctx_len = p + 1u;
        return perfuse_cuda_submit_step(handle, &t, 1, prev, prev ? 1 : 0, &p, 1, &smap, 1,
            qs, 2, &ctx_len, 1, &sid, 1, &blk, 1, 1, &sidx, 1, &sid, 1, &greedy, 1, nullptr, 0, &out_slot);
    };
    auto prefill_single_tok = [&](uint64_t handle, uint64_t sid, int32_t blk, const char* what) -> uint32_t {
        uint32_t slot = 0, out_tok = 0;
        require_api(submit_single_tok(handle, sid, tok, 0u, blk, slot), what);
        require_api(perfuse_cuda_collect_step(handle, slot, &out_tok, 1), what);
        return out_tok;
    };

    // 1. Ordinary submit_step fault injection: allocation failure must never leave a ticketless pending slot.
    {
        SyntheticQwen4 model;
        model.build(sp);
        const uint64_t warm_sid = 100;
        (void)prefill_single_tok(model.handle, warm_sid, 0, "rollback warmup");

        struct StepCtx { uint64_t sid; uint32_t slot; };
        run_alloc_fault_sweep(
            32, "submit_step",
            [](int k) { return StepCtx{200 + static_cast<uint64_t>(k), 99}; },
            [&](int, StepCtx& c) { return submit_single_tok(model.handle, c.sid, tok, 0u, 1, c.slot); },
            [&](int, StepCtx& c) {
                uint32_t out_tok = 0;
                require_api(perfuse_cuda_collect_step(model.handle, c.slot, &out_tok, 1), "collect step ok");
                perfuse_cuda_release_seq(model.handle, c.sid);
            },
            [&](int k, StepCtx& c) {
                const uint64_t sid_rec = 500 + static_cast<uint64_t>(k);
                uint32_t slot_rec = 99, out_tok = 0;
                require_api(submit_single_tok(model.handle, sid_rec, tok, 0u, 1, slot_rec),
                            "submit_step must remain unblocked after bad_alloc at k=" + std::to_string(k));
                require_api(perfuse_cuda_collect_step(model.handle, slot_rec, &out_tok, 1), "collect recovery step");
                perfuse_cuda_release_seq(model.handle, sid_rec);
                perfuse_cuda_release_seq(model.handle, c.sid);
            });
        perfuse_cuda_release_seq(model.handle, warm_sid);
    }

    // Rejecting an unprimed sequence or a third ticket must preserve the last live export.
    {
        SyntheticQwen4 model;
        model.build(sp);
        const auto h = model.handle;
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(h, 1), "enable ticket export");
        for (uint32_t pending : {1u, 2u}) {
            uint32_t slots[2], rejected, token, rows = 0;
            for (uint32_t i = 0; i < pending; ++i) {
                require_api(submit_single_tok(h, i + 1, tok, 0, i, slots[i]), "submit pending step");
            }
            require(submit_single_tok(h, 3, tok, pending == 1 ? 1 : 0, 2, rejected) != 0, "expected rejection");
            for (uint32_t i = 0; i < pending; ++i) {
                require_api(perfuse_cuda_collect_step(h, slots[i], &token, 1), "collect pending step");
                perfuse_cuda_release_seq(h, i + 1);
            }
            std::vector<uint16_t> hidden(sp.hc_count * sp.hidden_size);
            require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(h, 0, hidden.data(), hidden.size(), &rows), "read ticket export");
            require(rows == 1, "rejected submit cleared the live step's hidden state");
        }
    }

    // A failed sibling can sample before MTP priming fails. Relaying the
    // preceding ticket must still match feeding its collected token explicitly.
    {
        auto next_token = [&](uint64_t h, uint32_t value, const int32_t* prev) {
            uint32_t slot, result;
            require_api(submit_single_tok(h, 1, value, 1, 0, slot, prev), "relay continuation");
            require_api(perfuse_cuda_collect_step(h, slot, &result, 1), "relay collect");
            return result;
        };
        SyntheticQwen4 ref;
        ref.build(sp);
        auto first = prefill_single_tok(ref.handle, 1, 0, "relay reference");
        auto expected = next_token(ref.handle, first, nullptr);
        struct Pair { std::unique_ptr<SyntheticQwen4> model; uint32_t a, b; };
        run_alloc_fault_sweep(
            32, "pipelined submit",
            [&](int) {
                Pair pair{std::make_unique<SyntheticQwen4>(), 0, 0};
                pair.model->build(sp);
                require_api(submit_single_tok(pair.model->handle, 1, tok, 0, 0, pair.a), "relay submit");
                return pair;
            },
            [&](int, Pair& pair) { return submit_single_tok(pair.model->handle, 2, 19, 0, 1, pair.b); },
            [&](int, Pair& pair) {
                uint32_t a, b;
                require_api(perfuse_cuda_collect_step(pair.model->handle, pair.a, &a, 1), "first ticket");
                require_api(perfuse_cuda_collect_step(pair.model->handle, pair.b, &b, 1), "second ticket");
                require(a == first && b != a, "relay scenario must distinguish sampled tokens");
            },
            [&](int, Pair& pair) {
                uint32_t a;
                require_api(perfuse_cuda_collect_step(pair.model->handle, pair.a, &a, 1), "surviving ticket");
                const int32_t prev = 0;
                require(a == first, "surviving ticket changed");
                require(next_token(pair.model->handle, 0, &prev) == expected,
                        "failed submit overwrote the previous ticket's sampled token");
            });
    }

    // 1b. Recurrent pool 2->4 growth fault injection: failed growth must never leave OOB free slots.
    {
        struct GrowCtx { std::unique_ptr<SyntheticQwen4> model; uint32_t slot3; };
        run_alloc_fault_sweep(
            24, "2->4 pool growth",
            [&](int) {
                auto model = std::make_unique<SyntheticQwen4>();
                model->build(sp);
                for (int i = 0; i < 2; ++i) {
                    (void)prefill_single_tok(model->handle, static_cast<uint64_t>(i + 1), i, "pool-grow setup");
                }
                return GrowCtx{std::move(model), 99};
            },
            [&](int, GrowCtx& c) { return submit_single_tok(c.model->handle, 3, tok, 0u, 2, c.slot3); },
            [&](int, GrowCtx& c) {
                uint32_t out3 = 0;
                require_api(perfuse_cuda_collect_step(c.model->handle, c.slot3, &out3, 1), "pool-grow ok collect");
            },
            [&](int k, GrowCtx& c) {
                // Retry 3rd sequence after failed 2->4 growth: pool capacity must stay consistent with active slots.
                uint32_t out3 = 0;
                require_api(submit_single_tok(c.model->handle, 3, tok, 0u, 2, c.slot3),
                            "retry 3rd seq after 2->4 pool growth failure at k=" + std::to_string(k));
                require_api(perfuse_cuda_collect_step(c.model->handle, c.slot3, &out3, 1), "pool-grow retry collect");
                PerfuseCudaWorkingPoolInfo winfo{};
                require_api(perfuse_cuda_working_pool_budget(c.model->handle, &winfo), "working_pool_info after retry");
                require(winfo.active_slots == 3u && winfo.pool_capacity >= 3u,
                        "pool capacity must cover all active slots after retry");
            });
    }

    // 2. checkpoint_save fault injection: allocation failure must not leak GPU slot or budget.
    {
        SyntheticQwen4 model;
        model.build(sp);
        require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 1, 1), "state_pool_configure(1,1)");
        const uint64_t sid = 1;
        (void)prefill_single_tok(model.handle, sid, 0, "ckpt prefill");

        // Ordinary committed length enforcement.
        uint64_t bad_ckpt = 0;
        require(perfuse_cuda_checkpoint_save(model.handle, sid, 2, nullptr, 0, &bad_ckpt) != 0,
                "checkpoint_save must reject mismatched ordinary committed_len");

        run_alloc_fault_sweep(
            24, "checkpoint_save",
            [](int) { return uint64_t{0}; },
            [&](int, uint64_t& ckpt_id) {
                return perfuse_cuda_checkpoint_save(model.handle, sid, 1, nullptr, 0, &ckpt_id);
            },
            [&](int, uint64_t& ckpt_id) {
                require(perfuse_cuda_checkpoint_sync(model.handle, ckpt_id) == PERFUSE_CUDA_CKPT_READY_GPU,
                        "saved ckpt ready on GPU");
                perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
            },
            [&](int k, uint64_t&) {
                PerfuseCudaStatePoolInfo info{};
                require_api(perfuse_cuda_state_pool_info(model.handle, &info), "state_pool_info after bad_alloc");
                require(info.gpu_checkpoints_used == 0u,
                        "checkpoint_save failure must not leak gpu_checkpoints_used at k=" + std::to_string(k));
                uint64_t retry_id = 0;
                require_api(perfuse_cuda_checkpoint_save(model.handle, sid, 1, nullptr, 0, &retry_id),
                            "checkpoint_save retry must succeed after rollback");
                require(perfuse_cuda_checkpoint_sync(model.handle, retry_id) == PERFUSE_CUDA_CKPT_READY_GPU,
                        "retry ckpt ready on GPU");
                perfuse_cuda_checkpoint_free(model.handle, retry_id);
            });
        perfuse_cuda_release_seq(model.handle, sid);
    }

    // 3. Speculative submit fault injection (B=1 AUTO and B=2 batch): must never leave ticketless pending.
    for (int batch_sz : {1, 2}) {
        struct SpecCtx {
            std::unique_ptr<SyntheticQwen4> model;
            std::vector<int32_t> bts;
            std::vector<PerfuseCudaSpecSeq> specs;
            uint32_t rslot;
        };
        run_alloc_fault_sweep(
            48, "speculative submit B=" + std::to_string(batch_sz),
            [&](int) {
                auto model = std::make_unique<SyntheticQwen4>();
                model->build(sp);
                std::vector<int32_t> bts(static_cast<size_t>(batch_sz), 0);
                std::vector<PerfuseCudaSpecSeq> specs(static_cast<size_t>(batch_sz));
                for (int b = 0; b < batch_sz; ++b) {
                    const uint64_t sid = static_cast<uint64_t>(b + 1);
                    bts[b] = b;
                    const uint32_t anchor = prefill_single_tok(model->handle, sid, b, "spec fi prefill");
                    specs[b] = {sid, anchor, 1u, 1u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                static_cast<uint32_t>(b), 1u, 0u, greedy};
                }
                return SpecCtx{std::move(model), std::move(bts), std::move(specs), 99};
            },
            [&](int, SpecCtx& c) {
                return perfuse_cuda_submit_speculative_round(
                    c.model->handle, c.specs.data(), c.specs.size(), c.bts.data(), c.bts.size(), nullptr, 0, &c.rslot);
            },
            [&](int, SpecCtx& c) {
                std::vector<uint32_t> rtoks(static_cast<size_t>(batch_sz) * 3u, 0);
                std::vector<uint32_t> rcnts(static_cast<size_t>(batch_sz), 0);
                require_api(perfuse_cuda_collect_speculative_round(
                    c.model->handle, c.rslot, rtoks.data(), rtoks.size(), rcnts.data(), rcnts.size(), nullptr, 0),
                    "spec fi collect round");
            },
            [&](int k, SpecCtx& c) {
                // Verify engine is NOT wedged by submitting a fresh normal step.
                uint32_t slot_rec = 99, out_rec = 0;
                require_api(submit_single_tok(c.model->handle, 99, tok, 0u, 3, slot_rec),
                            "speculative submit failure must not wedge engine at B=" + std::to_string(batch_sz) +
                            " k=" + std::to_string(k));
                require_api(perfuse_cuda_collect_step(c.model->handle, slot_rec, &out_rec, 1), "collect post-spec-fi step");
            });
    }

    // 4. R6 committed_len updates on collect + preempt/release protection while speculative round is in flight.
    {
        SyntheticQwen4 model;
        model.build(sp);
        require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 4, 0), "r6 state_pool_configure");

        auto prefill_one = [&](uint64_t sid, int32_t blk) -> uint32_t {
            return prefill_single_tok(model.handle, sid, blk, "r6 prefill");
        };

        // B=2 speculative round with in-flight preempt_seq on seq 20 and survival of seq 21.
        for (bool use_preempt : {true, false}) {
            const uint64_t sid_drop = use_preempt ? 20 : 30;
            const uint64_t sid_keep = use_preempt ? 21 : 31;
            uint32_t a_drop = prefill_one(sid_drop, 1);
            uint32_t a_keep = prefill_one(sid_keep, 2);
            int32_t bts[2] = {1, 2};
            PerfuseCudaSpecSeq specs[2] = {
                {sid_drop, a_drop, 1u, 1u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 1u, 0u, greedy},
                {sid_keep, a_keep, 1u, 1u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 1u, 1u, 0u, greedy},
            };
            uint32_t rslot = 0, rtoks[6] = {}, rcnts[2] = {};
            require_api(perfuse_cuda_submit_speculative_round(model.handle, specs, 2, bts, 2, nullptr, 0, &rslot),
                        "r6 b2 submit");
            if (use_preempt) {
                perfuse_cuda_preempt_seq(model.handle, sid_drop);
            } else {
                perfuse_cuda_release_seq(model.handle, sid_drop);
            }
            require_api(perfuse_cuda_collect_speculative_round(model.handle, rslot, rtoks, 6, rcnts, 2, nullptr, 0),
                        "r6 b2 collect");
            uint64_t ck = 0;
            require(perfuse_cuda_checkpoint_save(model.handle, sid_drop, 1u + rcnts[0], nullptr, 0, &ck) != 0,
                    "preempted/released seq must not have committed_len revived on collect");
            require_api(perfuse_cuda_checkpoint_save(model.handle, sid_keep, 1u + rcnts[1], nullptr, 0, &ck),
                        "surviving seq committed_len must be updated on collect");
            perfuse_cuda_checkpoint_free(model.handle, ck);
            perfuse_cuda_release_seq(model.handle, sid_keep);
        }
        // 4c. Failed mid-step submission on an existing sequence must invalidate committed_len for checkpoint_save.
        {
            uint32_t a_fail = prefill_one(40, 3);
            uint64_t ck = 0;
            require_api(perfuse_cuda_checkpoint_save(model.handle, 40, 1u, nullptr, 0, &ck),
                        "baseline checkpoint_save before failed decode step");
            perfuse_cuda_checkpoint_free(model.handle, ck);

            // Steady-state single-seq decode allocates no heap memory; pair existing seq 40 with a fresh
            // seq 41 so seq_map insertion triggers bad_alloc after q4_state_mutated = true.
            bool observed_invalidated = false;
            const uint32_t pair_pos[2] = {1u, 0u};
            const int32_t pair_slots[2] = {3 * 16 + 1, 2 * 16};
            const uint32_t pair_qs[3] = {0u, 1u, 2u};
            const uint32_t pair_ctx[2] = {2u, 1u};
            const uint64_t pair_sids[2] = {40, 41};
            const int32_t pair_bts[2] = {3, 2};
            const uint32_t pair_si[2] = {0u, 1u};
            const PerfuseCudaSamplingParams pair_sp[2] = {greedy, greedy};
            for (int k = 0; k < 24; ++k) {
                const uint32_t pair_toks[2] = {a_fail, tok};
                uint32_t slot = 99;
                int32_t rc = 0;
                bool fail_triggered = false;
                {
                    ScopedNewFail fail(k);
                    rc = perfuse_cuda_submit_step(
                        model.handle, pair_toks, 2, nullptr, 0, pair_pos, 2, pair_slots, 2,
                        pair_qs, 3, pair_ctx, 2, pair_sids, 2, pair_bts, 2, 1u,
                        pair_si, 2, pair_sids, 2, pair_sp, 2, nullptr, 0, &slot);
                    fail_triggered = fail.triggered();
                }
                if (rc != 0) {
                    require(fail_triggered, "4c decode step failed without triggering fault injection");
                    require(perfuse_cuda_checkpoint_save(model.handle, 40, 1u, nullptr, 0, &ck) != 0,
                            "failed decode step must invalidate old committed_len");
                    const std::string err = perfuse_test::last_api_error();
                    require(err.find("committed sequence length") != std::string::npos,
                            "4c expected committed_len mismatch error, got: " + err);
                    observed_invalidated = true;
                    break;
                }
                uint32_t out_t[2] = {};
                require_api(perfuse_cuda_collect_step(model.handle, slot, out_t, 2), "collect step 4c");
                perfuse_cuda_release_seq(model.handle, 41);
                if (!fail_triggered) break;
                perfuse_cuda_release_seq(model.handle, 40);
                a_fail = prefill_one(40, 3);
            }
            require(observed_invalidated, "4c must hit at least one bad_alloc in decode step");
            perfuse_cuda_release_seq(model.handle, 41);
            perfuse_cuda_release_seq(model.handle, 40);
        }
    }

    std::printf("[PASS] Submit & checkpoint bad_alloc rollback (step/ckpt/spec B=1,2) + R6/preempt committed_len\n");
}

} // namespace

void* operator new(std::size_t sz) {
    if (g_fail_new_after >= 0) {
#if defined(__HIP_PLATFORM_AMD__)
        // ROCm's libamdhip64 is a C++ library sharing global operator new and deadlocks
        // HSA queues if its internal allocations throw std::bad_alloc. Restrict fault
        // injection to libperfuse_cuda_ops.so allocations (matching CUDA where libcudart
        // does not go through C++ operator new).
        Dl_info info{};
        const bool in_perfuse = dladdr(__builtin_return_address(0), &info) &&
            info.dli_fname && std::strstr(info.dli_fname, "libperfuse_cuda_ops") != nullptr;
#else
        constexpr bool in_perfuse = true;
#endif
        if (in_perfuse && g_new_count++ == g_fail_new_after) {
            g_fail_new_after = -1;
            g_new_fail_triggered = true;
            throw std::bad_alloc();
        }
    }
    if (sz == 0) sz = 1;
    void* p = std::malloc(sz);
    if (!p) throw std::bad_alloc();
    return p;
}

void* operator new[](std::size_t sz) { return ::operator new(sz); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

// Verify all 5 Mia-AiLab EXL3 v3 bitrates (2.0, 2.5, 3.0, 3.5, 4.0 bpw mul1):
//   - Fast-path moe_small/moe_wide/moe_grouped_mul1 matches generic exl3::fragment<0,-1>
//   - Greedy decode is bit-identical across B = 1, 4, 8, 9, 16, 33
//   - Opt-in INT8 MoE prefill (T=256) agrees tightly with FP16 prefill
void test_exl3_v3_bitrates() {
    auto make_h2048_e16_spec = []() {
        SyntheticSpec sp;
        sp.num_layers = 2; // layer 0 = GDN, layer 1 = FullAttn
        sp.full_mask = (1ULL << 1);
        sp.hidden_size = 2048;
        sp.hc_lowrank = 256;
        sp.max_seq_len = 512;
        sp.linear_nk = 8;
        sp.linear_nv = 16;
        // E=16 with H=2048, MOE_I=512, K=8 hits identical moe_small/moe_wide/int8_prefill/mul1 kernels as E=256
        // while cutting synthetic expert weight generation 16x (full E=256 geometry is tested in test_decode_graphs_h2048_geometry).
        sp.num_experts = 16;
        sp.topk = 8;
        sp.moe_inter = 512;
        sp.shared_inter = 512;
        sp.indexer_budget = 512;
        sp.ple_layer_idx = -1;
        sp.num_kv_blocks = 128;
        sp.with_indexer = false;
        return sp;
    };

    auto prompt = [](SyntheticQwen4& m, uint64_t id, int length, int stride, int start) {
        BlockAllocator alloc{0, m.spec.num_kv_blocks, m.spec.block_size};
        SeqState s{id, 0, {}};
        std::vector<uint32_t> tokens(length);
        for (int i = 0; i < length; ++i) tokens[i] = (i * stride + start) % m.spec.vocab_size;
        return run_batch_step(m, alloc, {&s}, {tokens}, {greedy_sampling()}, false, 1);
    };
    auto compare_int8 = [&](SyntheticSpec sp, uint64_t id, const StepResult& reference) {
        sp.int8_prefill = true;
        SyntheticQwen4 m;
        m.build(sp);
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export INT8");
        const auto result = prompt(m, id, 256, 7, 11);
        const size_t width = static_cast<size_t>(sp.hc_count) * sp.hidden_size;
        const auto cos = cosine_similarity_fp16(result.exported_hidden.data() + 255 * width,
                                                reference.exported_hidden.data() + 255 * width, width);
        require(cos > 0.98, "EXL3 INT8 prefill cosine too low: " + std::to_string(cos));
        return cos;
    };
    auto check_widths = [](SyntheticQwen4& m, const std::vector<int>& widths, uint64_t base,
                           int layer, const std::string& label, auto token) {
        BlockAllocator alloc{0, m.spec.num_kv_blocks, m.spec.block_size};
        StepResult solo;
        for (int B : widths) {
            std::vector<SeqState> fresh(B);
            std::vector<SeqState*> seqs;
            std::vector<std::vector<uint32_t>> toks;
            for (int i = 0; i < B; ++i) {
                fresh[i].id = base + B * 100 + i;
                seqs.push_back(&fresh[i]);
                toks.push_back({token(B, i) % m.spec.vocab_size});
            }
            auto batch = run_batch_step(m, alloc, seqs, toks, std::vector(B, greedy_sampling()), false, layer);
            if (B == 1) solo = std::move(batch);
            else {
                require(batch.tokens.back() == solo.tokens.front(), label + " token mismatch B=" + std::to_string(B));
                require(std::equal(solo.exported_hidden.rbegin(), solo.exported_hidden.rend(),
                                   batch.exported_hidden.rbegin()), label + " hidden mismatch B=" + std::to_string(B));
            }
        }
        return solo;
    };

    for (int64_t words : {32, 40, 48, 56, 64}) {
        const double bpw = static_cast<double>(words) / 16.0;
        SyntheticSpec sp = make_h2048_e16_spec();
        sp.dense_exl3_words = 80; // 5-bit mul1 (matches v3 recipe)
        sp.expert_exl3_words = words;
        sp.zero_last_expert = true;
        sp.seed = 9001u + static_cast<uint32_t>(words);

        const size_t hc_h = static_cast<size_t>(sp.hc_count) * sp.hidden_size;

        // 1) Fast-path model: boundary batch-width sweep + prefill (T=64; T=256 on representative INT8 bitrates)
        const bool run_int8 = (words == 48 || words == 64);
        StepResult fast_solo, fast_pref64, fast_pref256;
        {
            SyntheticQwen4 m;
            m.build(sp);
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export v3 fast");
            const std::vector<int> widths = (words == 48)
                ? std::vector<int>{1, 8, 9, 33}
                : std::vector<int>{1, 8, 9};
            fast_solo = check_widths(m, widths, 5000, 1, "v3 " + std::to_string(bpw),
                                     [](int B, int i) { return B - i; });
            fast_pref64 = prompt(m, 8001, 64, 13, 5);
            if (run_int8) fast_pref256 = prompt(m, 8002, 256, 7, 11);
        }

        // 2) Generic reference model (last expert 5-bit -> forces generic exl3::fragment<0,-1> MoE)
        StepResult ref_solo, ref_pref64;
        {
            SyntheticSpec ref_sp = sp;
            ref_sp.last_expert_words = 80; // forces tab.uniform = false
            SyntheticQwen4 m;
            m.build(ref_sp);
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export v3 ref");
            ref_solo = prompt(m, 5100, 1, 0, 1);
            ref_pref64 = prompt(m, 8001, 64, 13, 5);
        }

        double cos_solo = cosine_similarity_fp16(fast_solo.exported_hidden.data(), ref_solo.exported_hidden.data(), hc_h);
        double cos_pref64 = cosine_similarity_fp16(
            fast_pref64.exported_hidden.data() + 63 * hc_h, ref_pref64.exported_hidden.data() + 63 * hc_h, hc_h);
        require(fast_solo.tokens == ref_solo.tokens, "v3 " + std::to_string(bpw) + "bpw decode token mismatch vs generic");
        require(fast_pref64.tokens == ref_pref64.tokens, "v3 " + std::to_string(bpw) + "bpw prefill64 token mismatch vs generic");
        require(cos_solo > 0.99999 && cos_pref64 > 0.99999,
                "v3 " + std::to_string(bpw) + "bpw cosine vs generic too low: solo=" +
                std::to_string(cos_solo) + " pref64=" + std::to_string(cos_pref64));

        const auto cos_i8 = run_int8 ? ", cos_int8=" + std::to_string(compare_int8(sp, 8002, fast_pref256)) : "";
        std::printf("[PASS] EXL3 v3 %.1f bpw (words=%lld, mul1): exact B=1,8,9%s, cos_vs_generic=(%.6f, %.6f)%s\n",
                    bpw, static_cast<long long>(words), words == 48 ? ",33" : "", cos_solo, cos_pref64, cos_i8.c_str());
    }

    // Verify generalized 4-bit (words=64) and 6-bit (words=96) dense mul1 paths:
    // decode/wide-verify batch invariance, exl3_prefill<8/12>, and int8_prefill<8/12>.
    for (int64_t dense_words : {64, 96}) {
        const double bpw = static_cast<double>(dense_words) / 16.0;
        SyntheticSpec sp = make_h2048_e16_spec();
        sp.dense_exl3_words = dense_words;
        sp.expert_exl3_words = 48; // 3-bit mul1 MoE
        sp.seed = 9500u + static_cast<uint32_t>(dense_words);
        const size_t hc_h = static_cast<size_t>(sp.hc_count) * sp.hidden_size;

        StepResult solo, pref64, pref256;
        {
            SyntheticQwen4 m;
            m.build(sp);
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 1), "export dense");
            solo = check_widths(m, {1, 8, 9, 33}, 6000, 1, "dense " + std::to_string(bpw),
                                [](int B, int i) { return B - i + 4; });
            pref64 = prompt(m, 8101, 64, 13, 5);
            pref256 = prompt(m, 8102, 256, 7, 11);
        }
        // Token 0 of pref64 is token id 5 (identical to solo's token id 5).
        double cos_pref_t0 = cosine_similarity_fp16(pref64.exported_hidden.data(), solo.exported_hidden.data(), hc_h);
        require(cos_pref_t0 > 0.99999, "dense " + std::to_string(bpw) + "bpw prefill t0 cosine too low: " + std::to_string(cos_pref_t0));

        const auto cos_i8 = compare_int8(sp, 8102, pref256);
        std::printf("[PASS] EXL3 dense %.1f bpw (words=%lld, mul1): exact B=1,8,9,33, cos_prefill_t0=%.6f, cos_int8=%.5f\n",
                    bpw, static_cast<long long>(dense_words), cos_pref_t0, cos_i8);
    }

    // Verify B=8/9 greedy invariance on non-standard MoE geometry where wide_experts is unsupported
    // (must chunk through moe_small instead of falling back to generic ungrouped split-K order).
    {
        SyntheticSpec sp;
        sp.full_mask = 0xFULL;
        sp.hc_lowrank = 256;
        sp.num_heads = 4;
        sp.num_kv_heads = 2;
        sp.head_dim = 64;
        sp.max_seq_len = 256;
        sp.topk = 1;
        sp.rotary_dim = 32;
        sp.indexer_budget = 256;
        sp.ple_layer_idx = -1;
        sp.num_kv_blocks = 64;
        sp.with_indexer = false;
        sp.dense_exl3_words = 64;  // 4-bit mul1
        sp.expert_exl3_words = 40; // 2.5-bit mul1
        sp.seed = 2602u;

        SyntheticQwen4 m;
        m.build(sp);
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, 1ULL << 3), "export small-geom");
        check_widths(m, {1, 4, 8, 9, 16}, 7000, 3, "non-standard MoE geometry",
                     [](int B, int i) { return i == B - 1 ? 229 : i * 7 + 3; });
        std::printf("[PASS] EXL3 non-standard MoE geometry (H=256,I=128,E=4,K=1, 2.5bpw): exact B=1,4,8,9,16\n");
    }
}

int main(int argc, char** argv) {
    try {
        bool only_trim = false;
        bool only_qwen3 = false;
        bool run_bench = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--only-trim") == 0) only_trim = true;
            if (std::strcmp(argv[i], "--only-qwen3") == 0) only_qwen3 = true;
            if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        }
        size_t free_b = 0, total_b = 0;
        check_cuda(cudaMemGetInfo(&free_b, &total_b), "initial VRAM");
        std::printf("GPU VRAM at start: %.1f MiB free / %.1f MiB total\n",
                    static_cast<double>(free_b) / (1024.0 * 1024.0),
                    static_cast<double>(total_b) / (1024.0 * 1024.0));

        if (only_trim) {
            test_working_pool_smooth_growth_and_idle_trim();
            std::printf("\nWORKING POOL TRIM TEST PASSED!\n");
            return 0;
        }

        test_qwen3_decode_graphs(Qwen3Weights::BF16);
        test_qwen3_decode_graphs(Qwen3Weights::BF16, true);
        if (gpu_supports_fp8()) {
            test_qwen3_decode_graphs(Qwen3Weights::FP8);
            test_qwen3_decode_graphs(Qwen3Weights::FP8, true);
        }
        test_qwen3_decode_graphs(Qwen3Weights::EXL3);
        if (only_qwen3) return 0;

        test_decode_graphs_bit_exact();
        test_decode_graphs_h2048_geometry();
        test_exl3_v3_bitrates();
        test_mixed_prefill_qsa_mma_and_int8();
        test_working_pool_smooth_growth_and_idle_trim();
        test_submit_and_checkpoint_failure_rollback();
        if (run_bench) benchmark_decode_graphs();

        std::printf("\nALL CONCURRENT DECODE/PREFILL TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
