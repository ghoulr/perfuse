#include "perfuse_torch_shim.h"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <torch/torch.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

thread_local std::string g_last_error;

void set_error(const std::string& msg) {
    g_last_error = msg;
}

void clear_error() {
    g_last_error.clear();
}

torch::ScalarType decode_dtype(uint32_t code) {
    switch (code) {
        case 0: return torch::kBFloat16;
        case 1: return torch::kFloat16;
        case 2: return torch::kFloat32;
        default: throw std::runtime_error("unsupported weight dtype code: " + std::to_string(code));
    }
}

struct LayerWeights {
    torch::Tensor input_layernorm;
    torch::Tensor q_proj;
    torch::Tensor k_proj;
    torch::Tensor v_proj;
    torch::Tensor o_proj;
    torch::Tensor q_norm;
    torch::Tensor k_norm;
    torch::Tensor post_attention_layernorm;
    torch::Tensor gate_proj;
    torch::Tensor up_proj;
    torch::Tensor down_proj;
};

struct Qwen3PagedModelState {
    PerfuseModelConfig cfg;
    torch::Device device{torch::kCPU};
    torch::ScalarType dtype{torch::kBFloat16};

    std::unordered_map<std::string, torch::Tensor> raw_weights;

    torch::Tensor embed_tokens;
    torch::Tensor final_norm;
    torch::Tensor lm_head;
    std::vector<LayerWeights> layers;

    // Precomputed RoPE tables: [max_seq_len, head_dim]
    torch::Tensor cos_cache;
    torch::Tensor sin_cache;

    // Paged physical KV pool per layer: [num_blocks, block_size, num_kv_heads, head_dim]
    uint32_t num_kv_blocks = 0;
    uint32_t block_size = 0;
    int64_t total_kv_slots = 0;
    std::vector<torch::Tensor> k_cache;
    std::vector<torch::Tensor> v_cache;

    // Per-sequence RNG generators for reproducible seeded sampling across steps.
    std::unordered_map<uint64_t, torch::Generator> seq_rngs;

    // Double-buffered async-contract slots + last sampled token relay buffer.
    static constexpr uint32_t NUM_SLOTS = 2;
    struct PendingSlot {
        bool in_flight = false;
        torch::Tensor out_tokens;
        torch::Tensor samples;
        c10::Event computed{c10::DeviceType::CUDA};
        c10::Event copied{c10::DeviceType::CUDA};
    };
    PendingSlot slots[NUM_SLOTS];
    uint32_t next_slot = 0;
    torch::Tensor last_sampled_tokens;
    std::optional<c10::Stream> copy_stream;

    bool finalized = false;

    torch::Tensor take_weight(const std::string& key) {
        auto it = raw_weights.find(key);
        if (it == raw_weights.end()) {
            throw std::runtime_error("missing required weight: " + key);
        }
        torch::Tensor t = std::move(it->second);
        raw_weights.erase(it);
        return t;
    }

    torch::Tensor rms_norm(const torch::Tensor& x, const torch::Tensor& weight) const {
        auto x_fp32 = x.to(torch::kFloat32);
        auto variance = x_fp32.pow(2).mean(-1, /*keepdim=*/true);
        auto normed = x_fp32 * torch::rsqrt(variance + cfg.rms_norm_eps);
        return normed.to(x.scalar_type()) * weight;
    }

    static torch::Tensor rotate_half(const torch::Tensor& x) {
        int64_t half = x.size(-1) / 2;
        auto x1 = x.slice(-1, 0, half);
        auto x2 = x.slice(-1, half, x.size(-1));
        return torch::cat({-x2, x1}, -1);
    }

    void finalize(uint32_t n_blocks, uint32_t blk_size) {
        if (n_blocks == 0 || blk_size == 0) {
            throw std::runtime_error("num_kv_blocks and block_size must be > 0");
        }
        uint64_t total_slots_u64 = static_cast<uint64_t>(n_blocks) * static_cast<uint64_t>(blk_size);
        if (total_slots_u64 > static_cast<uint64_t>(INT32_MAX)) {
            throw std::runtime_error("num_kv_blocks * block_size exceeds INT32_MAX");
        }
        num_kv_blocks = n_blocks;
        block_size = blk_size;
        total_kv_slots = static_cast<int64_t>(total_slots_u64);

        embed_tokens = take_weight("model.embed_tokens.weight");
        final_norm = take_weight("model.norm.weight");

        auto lm_it = raw_weights.find("lm_head.weight");
        if (lm_it != raw_weights.end()) {
            lm_head = std::move(lm_it->second);
            raw_weights.erase(lm_it);
        } else if (cfg.tie_word_embeddings) {
            lm_head = embed_tokens;
        } else {
            throw std::runtime_error("missing lm_head.weight and tie_word_embeddings is false");
        }

        layers.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            LayerWeights& lw = layers[i];
            lw.input_layernorm = take_weight(p + "input_layernorm.weight");
            lw.q_proj = take_weight(p + "self_attn.q_proj.weight");
            lw.k_proj = take_weight(p + "self_attn.k_proj.weight");
            lw.v_proj = take_weight(p + "self_attn.v_proj.weight");
            lw.o_proj = take_weight(p + "self_attn.o_proj.weight");
            lw.q_norm = take_weight(p + "self_attn.q_norm.weight");
            lw.k_norm = take_weight(p + "self_attn.k_norm.weight");
            lw.post_attention_layernorm = take_weight(p + "post_attention_layernorm.weight");
            lw.gate_proj = take_weight(p + "mlp.gate_proj.weight");
            lw.up_proj = take_weight(p + "mlp.up_proj.weight");
            lw.down_proj = take_weight(p + "mlp.down_proj.weight");
        }
        raw_weights.clear();

        // Precompute RoPE cos/sin in FP32, then cast to model dtype.
        auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto arange = torch::arange(0, cfg.head_dim, 2, opts_f32);
        auto inv_freq = 1.0 / torch::pow(static_cast<double>(cfg.rope_theta), arange / static_cast<double>(cfg.head_dim));
        auto positions = torch::arange(0, cfg.max_seq_len, opts_f32);
        auto freqs = torch::outer(positions, inv_freq);
        auto emb = torch::cat({freqs, freqs}, -1);
        cos_cache = emb.cos().to(dtype);
        sin_cache = emb.sin().to(dtype);

        // Preallocate paged physical KV pool per layer: [num_blocks, block_size, num_kv_heads, head_dim].
        auto kv_opts = torch::TensorOptions().dtype(dtype).device(device);
        k_cache.resize(cfg.num_hidden_layers);
        v_cache.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            k_cache[i] = torch::empty(
                {static_cast<int64_t>(num_kv_blocks), static_cast<int64_t>(block_size),
                 static_cast<int64_t>(cfg.num_key_value_heads), static_cast<int64_t>(cfg.head_dim)},
                kv_opts
            );
            v_cache[i] = torch::empty(
                {static_cast<int64_t>(num_kv_blocks), static_cast<int64_t>(block_size),
                 static_cast<int64_t>(cfg.num_key_value_heads), static_cast<int64_t>(cfg.head_dim)},
                kv_opts
            );
        }
        finalized = true;
    }

    torch::Tensor sample_one(const torch::Tensor& logits, uint64_t seq_id, const PerfuseSamplingParams& sp) {
        if (sp.temperature <= 0.0f) {
            return logits.argmax(-1);
        }
        c10::optional<at::Generator> gen = c10::nullopt;
        if (sp.seed != 0) {
            auto it = seq_rngs.find(seq_id);
            if (it == seq_rngs.end()) {
                torch::Generator g = device.is_cuda()
                    ? at::cuda::detail::createCUDAGenerator(device.index())
                    : at::detail::createCPUGenerator();
                g.set_current_seed(static_cast<uint64_t>(sp.seed));
                it = seq_rngs.emplace(seq_id, std::move(g)).first;
            }
            gen = it->second;
        }
        auto values = logits.to(torch::kFloat32);
        auto scaled = (values - values.max()) / static_cast<double>(sp.temperature);
        if (sp.top_k > 0 && sp.top_k < cfg.vocab_size) {
            auto topk = torch::topk(scaled, static_cast<int64_t>(sp.top_k));
            auto threshold = std::get<0>(topk)[-1];
            scaled = torch::where(scaled < threshold, torch::full_like(scaled, -INFINITY), scaled);
        }
        auto probs = torch::softmax(scaled, -1);
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            auto sorted = torch::sort(probs, /*dim=*/-1, /*descending=*/true);
            auto sorted_probs = std::get<0>(sorted);
            auto sorted_indices = std::get<1>(sorted);
            auto cumulative = torch::cumsum(sorted_probs, -1);
            auto remove_mask = (cumulative - sorted_probs) >= static_cast<double>(sp.top_p);
            remove_mask[0] = false;
            sorted_probs.masked_fill_(remove_mask, 0.0);
            sorted_probs = sorted_probs / sorted_probs.sum();
            auto picked = torch::multinomial(sorted_probs, 1, /*replacement=*/false, gen);
            return sorted_indices.index_select(0, picked).squeeze(0);
        }
        return torch::multinomial(probs, 1, /*replacement=*/false, gen).squeeze(0);
    }

    torch::Tensor indices(const std::vector<int64_t>& ids) const {
        auto host = torch::empty({static_cast<int64_t>(ids.size())},
                                 torch::TensorOptions().dtype(torch::kInt64).pinned_memory(device.is_cuda()));
        std::memcpy(host.data_ptr(), ids.data(), ids.size() * sizeof(int64_t));
        return host.to(device, /*non_blocking=*/true);
    }

    torch::Tensor forward(
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
        const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
        const PerfuseSamplingParams* sampling_ptr, size_t sampling_len
    ) {
        if (!finalized) {
            throw std::runtime_error("model is not finalized");
        }
        if (token_ids_len == 0) {
            throw std::runtime_error("token_ids_len must be > 0");
        }
        if (prev_sample_slots_len != 0 && prev_sample_slots_len != token_ids_len) {
            throw std::runtime_error("prev_sample_slots length mismatch with token_ids");
        }
        if (positions_len != token_ids_len || slot_mapping_len != token_ids_len) {
            throw std::runtime_error("positions/slot_mapping length mismatch with token_ids");
        }
        if (query_starts_len < 2 || context_lens_len != query_starts_len - 1) {
            throw std::runtime_error("invalid query_starts or context_lens");
        }
        const size_t num_seqs = context_lens_len;
        if (query_starts_ptr[0] != 0 || query_starts_ptr[num_seqs] != token_ids_len) {
            throw std::runtime_error("query_starts must begin at 0 and end at token_ids_len");
        }
        if (block_tables_len != num_seqs * static_cast<size_t>(max_blocks_per_seq)) {
            throw std::runtime_error("block_tables length mismatch");
        }
        if (sample_seq_ids_len != sample_token_indices_len ||
            sampling_len != sample_token_indices_len) {
            throw std::runtime_error("sampling arrays length mismatch");
        }

        torch::NoGradGuard no_grad;

        const int64_t total_tokens = static_cast<int64_t>(token_ids_len);
        std::vector<int64_t> ids_i64(token_ids_len);
        std::vector<int64_t> relay_src, relay_dst;
        std::vector<int64_t> pos_i64(token_ids_len);
        std::vector<int64_t> slots_i64(token_ids_len);
        for (size_t i = 0; i < token_ids_len; ++i) {
            uint32_t tid = token_ids_ptr[i];
            if (prev_sample_slots_len > 0 && prev_sample_slots_ptr[i] >= 0) {
                size_t pslot = static_cast<size_t>(prev_sample_slots_ptr[i]);
                if (!last_sampled_tokens.defined() || pslot >= static_cast<size_t>(last_sampled_tokens.numel())) {
                    throw std::runtime_error("prev_sample_slot out of range: " + std::to_string(prev_sample_slots_ptr[i]));
                }
                relay_src.push_back(static_cast<int64_t>(pslot));
                relay_dst.push_back(static_cast<int64_t>(i));
                tid = 0;
            } else if (prev_sample_slots_len > 0 && prev_sample_slots_ptr[i] < -1) {
                throw std::runtime_error("invalid prev_sample_slot: " + std::to_string(prev_sample_slots_ptr[i]));
            }
            if (tid >= cfg.vocab_size) {
                throw std::runtime_error("token id out of range: " + std::to_string(tid));
            }
            if (positions_ptr[i] >= cfg.max_seq_len) {
                throw std::runtime_error("position out of range: " + std::to_string(positions_ptr[i]));
            }
            if (slot_mapping_ptr[i] < 0 || static_cast<int64_t>(slot_mapping_ptr[i]) >= total_kv_slots) {
                throw std::runtime_error("kv slot out of range: " + std::to_string(slot_mapping_ptr[i]));
            }
            ids_i64[i] = static_cast<int64_t>(tid);
            pos_i64[i] = static_cast<int64_t>(positions_ptr[i]);
            slots_i64[i] = static_cast<int64_t>(slot_mapping_ptr[i]);
        }

        auto input_ids = indices(ids_i64);
        if (!relay_src.empty()) {
            input_ids.index_copy_(0, indices(relay_dst), last_sampled_tokens.index_select(0, indices(relay_src)));
        }
        auto pos_idx = indices(pos_i64);
        auto slot_idx = indices(slots_i64);

        // Pre-validate per-sequence metadata and build block index tensors on device once per step.
        std::vector<torch::Tensor> seq_block_tensors(num_seqs);
        std::vector<c10::optional<torch::Tensor>> seq_attn_masks(num_seqs);
        std::vector<bool> seq_is_causal(num_seqs, false);

        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            if (qe <= qs || qe > token_ids_len) {
                throw std::runtime_error("invalid query_starts range for seq " + std::to_string(s));
            }
            int64_t q_len = static_cast<int64_t>(qe - qs);
            int64_t ctx_len = static_cast<int64_t>(context_lens_ptr[s]);
            if (ctx_len < q_len || ctx_len > static_cast<int64_t>(cfg.max_seq_len)) {
                throw std::runtime_error("invalid context_len for seq " + std::to_string(s));
            }
            int64_t needed_blocks = (ctx_len + static_cast<int64_t>(block_size) - 1) / static_cast<int64_t>(block_size);
            if (needed_blocks > static_cast<int64_t>(max_blocks_per_seq)) {
                throw std::runtime_error("block table too small for context_len");
            }
            std::vector<int64_t> blks(static_cast<size_t>(needed_blocks));
            const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
            for (int64_t b = 0; b < needed_blocks; ++b) {
                if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= num_kv_blocks) {
                    throw std::runtime_error("invalid physical block id in block_tables");
                }
                blks[static_cast<size_t>(b)] = static_cast<int64_t>(row[b]);
            }
            seq_block_tensors[s] = indices(blks);

            if (q_len > 1) {
                int64_t start_pos = ctx_len - q_len;
                if (start_pos == 0) {
                    seq_is_causal[s] = true;
                } else {
                    auto opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
                    auto q_pos = torch::arange(start_pos, ctx_len, opts).unsqueeze(1);
                    auto k_pos = torch::arange(0, ctx_len, opts).unsqueeze(0);
                    seq_attn_masks[s] = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0);
                }
            }
        }

        // Batched embedding + RoPE lookup across all ragged tokens in the step.
        auto hidden = torch::embedding(embed_tokens, input_ids);         // [total_tokens, hidden_size]
        auto cos = cos_cache.index_select(0, pos_idx).unsqueeze(1);      // [total_tokens, 1, head_dim]
        auto sin = sin_cache.index_select(0, pos_idx).unsqueeze(1);      // [total_tokens, 1, head_dim]

        const int64_t num_heads = static_cast<int64_t>(cfg.num_attention_heads);
        const int64_t num_kv_heads = static_cast<int64_t>(cfg.num_key_value_heads);
        const int64_t head_dim = static_cast<int64_t>(cfg.head_dim);
        const bool enable_gqa = (num_heads != num_kv_heads);

        for (uint32_t layer_idx = 0; layer_idx < cfg.num_hidden_layers; ++layer_idx) {
            const LayerWeights& lw = layers[layer_idx];

            auto residual = hidden;
            auto normed = rms_norm(hidden, lw.input_layernorm);

            // Full-batch GEMMs across all ragged tokens.
            auto q = torch::linear(normed, lw.q_proj).view({total_tokens, num_heads, head_dim});
            auto k = torch::linear(normed, lw.k_proj).view({total_tokens, num_kv_heads, head_dim});
            auto v = torch::linear(normed, lw.v_proj).view({total_tokens, num_kv_heads, head_dim});

            // Qwen3 per-head QK-Norm + RoPE (batched across all tokens).
            q = rms_norm(q, lw.q_norm);
            k = rms_norm(k, lw.k_norm);
            q = (q * cos) + (rotate_half(q) * sin);
            k = (k * cos) + (rotate_half(k) * sin);

            // Scatter new K/V tokens into paged physical KV pool in one kernel.
            auto flat_k = k_cache[layer_idx].view({total_kv_slots, num_kv_heads, head_dim});
            auto flat_v = v_cache[layer_idx].view({total_kv_slots, num_kv_heads, head_dim});
            flat_k.index_copy_(0, slot_idx, k);
            flat_v.index_copy_(0, slot_idx, v);

            // Per-sequence paged attention (golden reference for Phase 4 CUDA PagedAttention).
            auto attn_out_all = torch::empty({total_tokens, num_heads * head_dim}, hidden.options());
            for (size_t s = 0; s < num_seqs; ++s) {
                int64_t qs = static_cast<int64_t>(query_starts_ptr[s]);
                int64_t qe = static_cast<int64_t>(query_starts_ptr[s + 1]);
                int64_t q_len = qe - qs;
                int64_t ctx_len = static_cast<int64_t>(context_lens_ptr[s]);

                auto q_s = q.slice(0, qs, qe).transpose(0, 1).unsqueeze(0); // [1, H, q_len, D]
                int64_t n_blk = seq_block_tensors[s].size(0);
                auto k_s = k_cache[layer_idx]
                    .index_select(0, seq_block_tensors[s])
                    .reshape({n_blk * static_cast<int64_t>(block_size), num_kv_heads, head_dim})
                    .slice(0, 0, ctx_len)
                    .transpose(0, 1)
                    .unsqueeze(0); // [1, H_kv, ctx_len, D]
                auto v_s = v_cache[layer_idx]
                    .index_select(0, seq_block_tensors[s])
                    .reshape({n_blk * static_cast<int64_t>(block_size), num_kv_heads, head_dim})
                    .slice(0, 0, ctx_len)
                    .transpose(0, 1)
                    .unsqueeze(0);

                auto out_s = at::scaled_dot_product_attention(
                    q_s, k_s, v_s,
                    seq_attn_masks[s],
                    /*dropout_p=*/0.0,
                    /*is_causal=*/seq_is_causal[s],
                    /*scale=*/c10::nullopt,
                    /*enable_gqa=*/enable_gqa
                );
                attn_out_all.slice(0, qs, qe).copy_(
                    out_s.squeeze(0).transpose(0, 1).contiguous().view({q_len, num_heads * head_dim})
                );
            }

            // Full-batch O-proj + SwiGLU MLP across all ragged tokens.
            hidden = residual + torch::linear(attn_out_all, lw.o_proj);
            residual = hidden;
            normed = rms_norm(hidden, lw.post_attention_layernorm);
            auto gate = torch::silu(torch::linear(normed, lw.gate_proj));
            auto up = torch::linear(normed, lw.up_proj);
            hidden = residual + torch::linear(gate * up, lw.down_proj);
        }

        if (sample_token_indices_len == 0) {
            return torch::empty({0}, torch::TensorOptions().dtype(torch::kInt64).device(device));
        }

        // Final norm + lm_head ONLY on tokens requested for sampling (skips mid-chunked-prefill!).
        std::vector<int64_t> sample_idx_i64(sample_token_indices_len);
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sample_token_indices_ptr[i] >= token_ids_len) {
                throw std::runtime_error("sample_token_index out of range");
            }
            sample_idx_i64[i] = static_cast<int64_t>(sample_token_indices_ptr[i]);
        }
        auto sample_idx = indices(sample_idx_i64);
        auto sampled_hidden = rms_norm(hidden.index_select(0, sample_idx), final_norm);
        auto logits_all = torch::linear(sampled_hidden, lm_head); // [num_samples, vocab_size]

        // Fast path: if all samples are greedy, compute all argmaxes in one batched GPU op.
        bool all_greedy = true;
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            if (sampling_ptr[i].temperature > 0.0f) {
                all_greedy = false;
                break;
            }
        }
        if (all_greedy) return logits_all.argmax(-1);
        std::vector<torch::Tensor> sampled;
        for (size_t i = 0; i < sample_token_indices_len; ++i) {
            sampled.push_back(sample_one(logits_all[static_cast<int64_t>(i)], sample_seq_ids_ptr[i], sampling_ptr[i]));
        }
        return torch::stack(sampled);
    }

    uint32_t submit_step(
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
        const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
        const PerfuseSamplingParams* sampling_ptr, size_t sampling_len
    ) {
        uint32_t slot = next_slot;
        if (slots[slot].in_flight) {
            throw std::runtime_error("async step slot already in flight (collect pending ticket first)");
        }
        PendingSlot& pending = slots[slot];
        auto samples = forward(
            token_ids_ptr, token_ids_len,
            prev_sample_slots_ptr, prev_sample_slots_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            sample_token_indices_ptr, sample_token_indices_len,
            sample_seq_ids_ptr, sample_seq_ids_len,
            sampling_ptr, sampling_len
        );
        pending.samples = samples.to(torch::kInt32);
        if (device.is_cuda()) {
            c10::impl::VirtualGuardImpl guard(device.type());
            if (!copy_stream) copy_stream = guard.getStreamFromGlobalPool(device);
            pending.computed.record(guard.getStream(device));
            c10::StreamGuard copy_guard(*copy_stream);
            pending.computed.block(*copy_stream);
            pending.out_tokens = torch::empty_like(pending.samples,
                torch::TensorOptions().device(torch::kCPU).pinned_memory(true));
            pending.samples.record_stream(*copy_stream);
            pending.out_tokens.copy_(pending.samples, /*non_blocking=*/true);
            pending.copied.record(*copy_stream);
        } else {
            pending.out_tokens = pending.samples;
        }
        last_sampled_tokens = std::move(samples);
        pending.in_flight = true;
        next_slot = (slot + 1) % NUM_SLOTS;
        return slot;
    }

    void collect_step(uint32_t slot, uint32_t* out_tokens_ptr, size_t out_tokens_len) {
        if (slot >= NUM_SLOTS || !slots[slot].in_flight) {
            throw std::runtime_error("invalid or idle step slot in collect_step");
        }
        PendingSlot& pending = slots[slot];
        pending.in_flight = false;
        if (device.is_cuda()) pending.copied.synchronize();
        if (out_tokens_len != static_cast<size_t>(pending.out_tokens.numel()) || (out_tokens_len && !out_tokens_ptr)) {
            throw std::runtime_error("collect_step out_tokens_len mismatch");
        }
        if (out_tokens_len) {
            std::memcpy(out_tokens_ptr, pending.out_tokens.data_ptr(), out_tokens_len * sizeof(uint32_t));
        }
    }
};

Qwen3PagedModelState* as_state(uint64_t handle) {
    if (handle == 0) {
        throw std::runtime_error("null model handle");
    }
    return reinterpret_cast<Qwen3PagedModelState*>(static_cast<uintptr_t>(handle));
}

} // namespace

extern "C" {

uint64_t perfuse_torch_last_error(uint8_t* out_buf, size_t out_cap) {
    if (out_buf == nullptr || out_cap == 0) {
        return static_cast<uint64_t>(g_last_error.size());
    }
    size_t n = std::min(g_last_error.size(), out_cap);
    if (n > 0) {
        std::memcpy(out_buf, g_last_error.data(), n);
    }
    return static_cast<uint64_t>(n);
}

int32_t perfuse_torch_create(const PerfuseModelConfig* cfg, uint64_t* out_handle) {
    clear_error();
    try {
        if (cfg == nullptr || out_handle == nullptr) {
            throw std::runtime_error("null argument to perfuse_torch_create");
        }
        if (cfg->use_fp8 != 0) {
            throw std::runtime_error("--fp8 is only supported by --backend cuda");
        }
        auto state = std::make_unique<Qwen3PagedModelState>();
        state->cfg = *cfg;
        if (cfg->use_cuda) {
            if (!torch::cuda::is_available()) {
                throw std::runtime_error("CUDA requested but torch::cuda::is_available() is false");
            }
            state->device = torch::Device(torch::kCUDA, 0);
        } else {
            state->device = torch::Device(torch::kCPU);
        }
        *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(state.release()));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_create");
        return -1;
    }
}

int32_t perfuse_torch_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr, size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr, size_t shape_len,
    const uint8_t* data_ptr, size_t data_len
) {
    clear_error();
    try {
        auto* state = as_state(handle);
        if (name_ptr == nullptr || data_ptr == nullptr || (shape_len > 0 && shape_ptr == nullptr)) {
            throw std::runtime_error("null pointer in perfuse_torch_load_weight");
        }
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);
        // The reference backend runs the text tower only.
        if (name.rfind("model.visual.", 0) == 0) return 0;
        torch::ScalarType src_dtype = decode_dtype(dtype_code);
        std::vector<int64_t> sizes(shape_ptr, shape_ptr + shape_len);

        uint64_t numel = 1;
        for (int64_t d : sizes) {
            if (d < 0) {
                throw std::runtime_error("negative dimension in weight " + name);
            }
            uint64_t ud = static_cast<uint64_t>(d);
            if (ud != 0 && numel > UINT64_MAX / ud) {
                throw std::runtime_error("weight element count overflow for " + name);
            }
            numel *= ud;
        }
        uint64_t elem_size = static_cast<uint64_t>(c10::elementSize(src_dtype));
        if (elem_size != 0 && numel > UINT64_MAX / elem_size) {
            throw std::runtime_error("weight byte size overflow for " + name);
        }
        uint64_t expected_bytes = numel * elem_size;
        if (expected_bytes != static_cast<uint64_t>(data_len)) {
            throw std::runtime_error(
                "weight byte size mismatch for " + name + ": expected " +
                std::to_string(expected_bytes) + ", got " + std::to_string(data_len)
            );
        }

        auto host_view = torch::from_blob(
            const_cast<uint8_t*>(data_ptr),
            sizes,
            torch::TensorOptions().dtype(src_dtype).device(torch::kCPU)
        );
        auto dev_tensor = host_view.to(
            torch::TensorOptions().device(state->device).dtype(state->dtype),
            /*non_blocking=*/false,
            /*copy=*/true
        );
        if (!state->raw_weights.emplace(name, std::move(dev_tensor)).second) {
            throw std::runtime_error("duplicate weight: " + name);
        }
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_load_weight");
        return -1;
    }
}

int32_t perfuse_torch_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size) {
    clear_error();
    try {
        as_state(handle)->finalize(num_kv_blocks, block_size);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_finalize");
        return -1;
    }
}

int32_t perfuse_torch_submit_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseSamplingParams* sampling_ptr, size_t sampling_len,
    uint32_t* out_slot
) {
    clear_error();
    try {
        if (!out_slot) throw std::runtime_error("null out_slot");
        *out_slot = as_state(handle)->submit_step(
            token_ids_ptr, token_ids_len,
            prev_sample_slots_ptr, prev_sample_slots_len,
            positions_ptr, positions_len,
            slot_mapping_ptr, slot_mapping_len,
            query_starts_ptr, query_starts_len,
            context_lens_ptr, context_lens_len,
            block_tables_ptr, block_tables_len,
            max_blocks_per_seq,
            sample_token_indices_ptr, sample_token_indices_len,
            sample_seq_ids_ptr, sample_seq_ids_len,
            sampling_ptr, sampling_len
        );
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_submit_step");
        return -1;
    }
}

int32_t perfuse_torch_collect_step(
    uint64_t handle,
    uint32_t slot,
    uint32_t* out_tokens_ptr,
    size_t out_tokens_len
) {
    clear_error();
    try {
        as_state(handle)->collect_step(slot, out_tokens_ptr, out_tokens_len);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_collect_step");
        return -1;
    }
}

int32_t perfuse_torch_execute_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr, size_t token_ids_len,
    const uint32_t* positions_ptr, size_t positions_len,
    const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
    const uint32_t* query_starts_ptr, size_t query_starts_len,
    const uint32_t* context_lens_ptr, size_t context_lens_len,
    const int32_t* block_tables_ptr, size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr, size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr, size_t sample_seq_ids_len,
    const PerfuseSamplingParams* sampling_ptr, size_t sampling_len,
    uint32_t* out_tokens_ptr, size_t out_tokens_len
) {
    uint32_t slot;
    int32_t rc = perfuse_torch_submit_step(handle, token_ids_ptr, token_ids_len, nullptr, 0,
        positions_ptr, positions_len, slot_mapping_ptr, slot_mapping_len, query_starts_ptr, query_starts_len,
        context_lens_ptr, context_lens_len, block_tables_ptr, block_tables_len, max_blocks_per_seq,
        sample_token_indices_ptr, sample_token_indices_len, sample_seq_ids_ptr, sample_seq_ids_len,
        sampling_ptr, sampling_len, &slot);
    return rc ? rc : perfuse_torch_collect_step(handle, slot, out_tokens_ptr, out_tokens_len);
}

void perfuse_torch_release_seq(uint64_t handle, uint64_t seq_id) {
    if (handle == 0) {
        return;
    }
    auto* state = reinterpret_cast<Qwen3PagedModelState*>(static_cast<uintptr_t>(handle));
    state->seq_rngs.erase(seq_id);
}

void perfuse_torch_destroy(uint64_t handle) {
    if (handle == 0) {
        return;
    }
    delete reinterpret_cast<Qwen3PagedModelState*>(static_cast<uintptr_t>(handle));
}

} // extern "C"
