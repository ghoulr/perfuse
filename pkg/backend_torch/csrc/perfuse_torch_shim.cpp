#include "perfuse_torch_shim.h"

#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <torch/torch.h>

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

struct Qwen3ModelState {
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

    // Pre-allocated KV caches per layer: [1, num_kv_heads, max_seq_len, head_dim]
    std::vector<torch::Tensor> k_cache;
    std::vector<torch::Tensor> v_cache;
    int64_t valid_kv_len = 0;

    torch::Generator rng;
    bool rng_initialized = false;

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

    void finalize() {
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
        int64_t half_dim = static_cast<int64_t>(cfg.head_dim) / 2;
        auto arange = torch::arange(0, cfg.head_dim, 2, opts_f32);
        auto inv_freq = 1.0 / torch::pow(static_cast<double>(cfg.rope_theta), arange / static_cast<double>(cfg.head_dim));
        auto positions = torch::arange(0, cfg.max_seq_len, opts_f32);
        auto freqs = torch::outer(positions, inv_freq); // [max_seq_len, head_dim/2]
        auto emb = torch::cat({freqs, freqs}, -1);      // [max_seq_len, head_dim]
        cos_cache = emb.cos().to(dtype);
        sin_cache = emb.sin().to(dtype);
        (void)half_dim;

        // Preallocate static KV caches on target device.
        auto kv_opts = torch::TensorOptions().dtype(dtype).device(device);
        k_cache.resize(cfg.num_hidden_layers);
        v_cache.resize(cfg.num_hidden_layers);
        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            k_cache[i] = torch::empty(
                {1, static_cast<int64_t>(cfg.num_key_value_heads), static_cast<int64_t>(cfg.max_seq_len), static_cast<int64_t>(cfg.head_dim)},
                kv_opts
            );
            v_cache[i] = torch::empty(
                {1, static_cast<int64_t>(cfg.num_key_value_heads), static_cast<int64_t>(cfg.max_seq_len), static_cast<int64_t>(cfg.head_dim)},
                kv_opts
            );
        }

        finalized = true;
    }

    uint32_t step(
        const uint32_t* token_ids_ptr,
        size_t token_ids_len,
        uint32_t pos_offset,
        const PerfuseSamplingParams& sampling
    ) {
        if (!finalized) {
            throw std::runtime_error("model is not finalized");
        }
        if (token_ids_len == 0) {
            throw std::runtime_error("token_ids_len must be > 0");
        }
        const int64_t seq_len = static_cast<int64_t>(token_ids_len);
        const int64_t start_pos = static_cast<int64_t>(pos_offset);
        const int64_t end_pos = start_pos + seq_len;
        if (start_pos > valid_kv_len) {
            throw std::runtime_error("non-contiguous pos_offset exceeds valid_kv_len");
        }
        if (end_pos > static_cast<int64_t>(cfg.max_seq_len)) {
            throw std::runtime_error("sequence length exceeds max_seq_len");
        }

        torch::NoGradGuard no_grad;

        // Validate and convert u32 token IDs to i64 tensor on GPU (prevents CUDA device-side assert).
        std::vector<int64_t> ids_i64(token_ids_len);
        for (size_t i = 0; i < token_ids_len; ++i) {
            if (token_ids_ptr[i] >= cfg.vocab_size) {
                throw std::runtime_error(
                    "token id out of range: " + std::to_string(token_ids_ptr[i]) +
                    " >= vocab_size " + std::to_string(cfg.vocab_size)
                );
            }
            ids_i64[i] = static_cast<int64_t>(token_ids_ptr[i]);
        }
        auto input_ids = torch::from_blob(ids_i64.data(), {seq_len}, torch::kInt64).to(device);

        // [seq_len, hidden_size]
        auto hidden = torch::embedding(embed_tokens, input_ids);

        // [1, 1, seq_len, head_dim]
        auto cos = cos_cache.slice(0, start_pos, end_pos).unsqueeze(0).unsqueeze(0);
        auto sin = sin_cache.slice(0, start_pos, end_pos).unsqueeze(0).unsqueeze(0);

        const int64_t num_heads = static_cast<int64_t>(cfg.num_attention_heads);
        const int64_t num_kv_heads = static_cast<int64_t>(cfg.num_key_value_heads);
        const int64_t head_dim = static_cast<int64_t>(cfg.head_dim);

        // Optional explicit causal mask for chunked prefill (seq_len > 1 && start_pos > 0).
        c10::optional<torch::Tensor> attn_mask = c10::nullopt;
        bool use_is_causal = (seq_len > 1 && start_pos == 0);
        if (seq_len > 1 && start_pos > 0) {
            auto q_pos = torch::arange(start_pos, end_pos, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(1);
            auto k_pos = torch::arange(0, end_pos, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0);
            attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0);
        }

        for (uint32_t i = 0; i < cfg.num_hidden_layers; ++i) {
            const LayerWeights& lw = layers[i];

            // Self-Attention block
            auto residual = hidden;
            auto normed = rms_norm(hidden, lw.input_layernorm);

            auto q = torch::linear(normed, lw.q_proj).view({1, seq_len, num_heads, head_dim});
            auto k = torch::linear(normed, lw.k_proj).view({1, seq_len, num_kv_heads, head_dim});
            auto v = torch::linear(normed, lw.v_proj).view({1, seq_len, num_kv_heads, head_dim});

            // Qwen3 per-head QK-Norm before RoPE.
            q = rms_norm(q, lw.q_norm).transpose(1, 2); // [1, num_heads, seq_len, head_dim]
            k = rms_norm(k, lw.k_norm).transpose(1, 2); // [1, num_kv_heads, seq_len, head_dim]
            v = v.transpose(1, 2);                      // [1, num_kv_heads, seq_len, head_dim]

            q = (q * cos) + (rotate_half(q) * sin);
            k = (k * cos) + (rotate_half(k) * sin);

            // Append to preallocated KV cache.
            k_cache[i].slice(2, start_pos, end_pos).copy_(k);
            v_cache[i].slice(2, start_pos, end_pos).copy_(v);

            auto k_full = k_cache[i].slice(2, 0, end_pos);
            auto v_full = v_cache[i].slice(2, 0, end_pos);

            auto attn_out = at::scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask,
                /*dropout_p=*/0.0,
                /*is_causal=*/use_is_causal,
                /*scale=*/c10::nullopt,
                /*enable_gqa=*/(num_heads != num_kv_heads)
            );

            attn_out = attn_out.transpose(1, 2).contiguous().view({seq_len, num_heads * head_dim});
            hidden = residual + torch::linear(attn_out, lw.o_proj);

            // SwiGLU MLP block
            residual = hidden;
            normed = rms_norm(hidden, lw.post_attention_layernorm);
            auto gate = torch::silu(torch::linear(normed, lw.gate_proj));
            auto up = torch::linear(normed, lw.up_proj);
            hidden = residual + torch::linear(gate * up, lw.down_proj);
        }

        // Only compute final norm + lm_head on the last token.
        auto last_hidden = rms_norm(hidden.slice(0, seq_len - 1, seq_len), final_norm);
        auto logits = torch::linear(last_hidden, lm_head).squeeze(0); // [vocab_size]

        // GPU-side sampling: only a single scalar token ID crosses D2H.
        int64_t next_id = 0;
        if (sampling.temperature <= 0.0f) {
            next_id = logits.argmax(-1).item<int64_t>();
        } else {
            c10::optional<at::Generator> gen = c10::nullopt;
            if (sampling.seed != 0) {
                if (!rng_initialized) {
                    rng = device.is_cuda()
                        ? at::cuda::detail::createCUDAGenerator(device.index())
                        : at::detail::createCPUGenerator();
                    rng.set_current_seed(static_cast<uint64_t>(sampling.seed));
                    rng_initialized = true;
                }
                gen = rng;
            }
            auto scaled = logits.to(torch::kFloat32) / static_cast<double>(sampling.temperature);
            if (sampling.top_k > 0 && sampling.top_k < cfg.vocab_size) {
                auto topk = torch::topk(scaled, static_cast<int64_t>(sampling.top_k));
                auto threshold = std::get<0>(topk)[-1];
                scaled = torch::where(scaled < threshold, torch::full_like(scaled, -INFINITY), scaled);
            }
            auto probs = torch::softmax(scaled, -1);
            if (sampling.top_p > 0.0f && sampling.top_p < 1.0f) {
                auto sorted = torch::sort(probs, /*dim=*/-1, /*descending=*/true);
                auto sorted_probs = std::get<0>(sorted);
                auto sorted_indices = std::get<1>(sorted);
                auto cumulative = torch::cumsum(sorted_probs, -1);
                auto remove_mask = (cumulative - sorted_probs) >= static_cast<double>(sampling.top_p);
                remove_mask[0] = false;
                sorted_probs.masked_fill_(remove_mask, 0.0);
                sorted_probs = sorted_probs / sorted_probs.sum();
                auto picked = torch::multinomial(sorted_probs, 1, /*replacement=*/false, gen);
                next_id = sorted_indices.index({picked}).item<int64_t>();
            } else {
                next_id = torch::multinomial(probs, 1, /*replacement=*/false, gen).item<int64_t>();
            }
        }
        valid_kv_len = end_pos;
        return static_cast<uint32_t>(next_id);
    }
};

Qwen3ModelState* as_state(uint64_t handle) {
    if (handle == 0) {
        throw std::runtime_error("null model handle");
    }
    return reinterpret_cast<Qwen3ModelState*>(static_cast<uintptr_t>(handle));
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
        auto state = std::make_unique<Qwen3ModelState>();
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
    const uint8_t* name_ptr,
    size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr,
    size_t shape_len,
    const uint8_t* data_ptr,
    size_t data_len
) {
    clear_error();
    try {
        auto* state = as_state(handle);
        if (name_ptr == nullptr || data_ptr == nullptr || (shape_len > 0 && shape_ptr == nullptr)) {
            throw std::runtime_error("null pointer in perfuse_torch_load_weight");
        }
        std::string name(reinterpret_cast<const char*>(name_ptr), name_len);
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

        // Zero-copy view over mmap bytes on host, then direct H2D copy into target device/dtype.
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
        state->raw_weights.emplace(std::move(name), std::move(dev_tensor));
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_load_weight");
        return -1;
    }
}

int32_t perfuse_torch_finalize(uint64_t handle) {
    clear_error();
    try {
        as_state(handle)->finalize();
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_finalize");
        return -1;
    }
}

int32_t perfuse_torch_reset_kv(uint64_t handle) {
    clear_error();
    try {
        auto* state = as_state(handle);
        state->valid_kv_len = 0;
        state->rng_initialized = false;
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_reset_kv");
        return -1;
    }
}

int32_t perfuse_torch_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    uint32_t pos_offset,
    const PerfuseSamplingParams* sampling,
    uint32_t* out_next_token
) {
    clear_error();
    try {
        if (sampling == nullptr || out_next_token == nullptr) {
            throw std::runtime_error("null argument to perfuse_torch_step");
        }
        auto* state = as_state(handle);
        *out_next_token = state->step(token_ids_ptr, token_ids_len, pos_offset, *sampling);
        return 0;
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    } catch (...) {
        set_error("unknown C++ exception in perfuse_torch_step");
        return -1;
    }
}

void perfuse_torch_destroy(uint64_t handle) {
    if (handle == 0) {
        return;
    }
    delete reinterpret_cast<Qwen3ModelState*>(static_cast<uintptr_t>(handle));
}

} // extern "C"
