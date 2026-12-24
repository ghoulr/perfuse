#pragma once

namespace qwen4 {

// Map the input embedding (one row per token), optionally whole vision blocks'
// large BF16 weights in pinned host memory for on-demand media-stream staging,
// and then whole EXL3 experts in mapped pinned host memory. No weight borrows
// outlive the Blood shard mapping.
struct OffloadPool {
    static constexpr size_t ALIGN = 256;
    static constexpr size_t MAX_EXPERT_SLAB_BYTES = 256ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t MIB = 1024ULL * 1024ULL;

    struct VisionWeightSpec {
        int64_t out = 0;
        int64_t in = 0;
    };
    struct HostWeight {
        const void* ptr = nullptr;
        size_t bytes = 0;
    };

    uint64_t embed_bytes = 0;
    uint64_t remaining_bytes = 0;
    uint64_t remaining_vision_bytes = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t moe_intermediate = 0;
    bool embed_loaded = false;

    // A planned projection is erased once loaded. The value identifies down projections.
    std::unordered_map<std::string, bool> pending;
    std::unordered_map<std::string, VisionWeightSpec> pending_vision;
    std::unordered_map<std::string, HostWeight> loaded_vision;
    PinnedBuf embedding;
    std::vector<std::unique_ptr<PinnedBuf>> slabs;
    std::vector<std::unique_ptr<PinnedBuf>> vision_slabs;
    uint8_t* slab_device = nullptr;
    size_t used = 0;
    size_t vision_used = 0;

    static uint64_t checked_mul_u64(uint64_t a, uint64_t b, const char* msg) {
        if (a != 0 && b > UINT64_MAX / a) throw std::runtime_error(msg);
        return a * b;
    }

    static uint64_t checked_add_u64(uint64_t a, uint64_t b, const char* msg) {
        if (b > UINT64_MAX - a) throw std::runtime_error(msg);
        return a + b;
    }

    static uint32_t reverse6(uint32_t x) {
        uint32_t r = 0;
        for (int i = 0; i < 6; ++i) r = (r << 1) | ((x >> i) & 1u);
        return r;
    }

    // The table stores the combined gate, up and down trellis bytes per expert.
    void init(const PerfuseCudaModelConfig& mcfg, const PerfuseCudaQwen4Config& qcfg,
              uint32_t offload_mib, const uint64_t* expert_bytes_ptr, size_t expert_bytes_len,
              const PerfuseCudaVisionConfig* vcfg = nullptr) {
        if (offload_mib == 0) {
            throw std::runtime_error("offload_mib must be > 0 when initializing OffloadPool");
        }
        int dev = 0, can_map = 0;
        check_cuda(cudaGetDevice(&dev), "cudaGetDevice(offload)");
        check_cuda(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev),
                   "cudaDeviceGetAttribute(canMapHostMemory)");
        if (!can_map) {
            throw std::runtime_error("CUDA device does not support mapped pinned host memory for --offload-mib");
        }
        if (mcfg.vocab_size == 0 || mcfg.hidden_size == 0 || mcfg.num_hidden_layers == 0 ||
            mcfg.num_hidden_layers > 64 || qcfg.num_experts == 0 || qcfg.num_experts > 512 ||
            qcfg.moe_intermediate_size == 0 ||
            (mcfg.hidden_size % 16) != 0 || (qcfg.moe_intermediate_size % 16) != 0) {
            throw std::runtime_error("invalid Qwen4 dimensions for --offload-mib");
        }

        vocab_size = mcfg.vocab_size;
        hidden_size = mcfg.hidden_size;
        const uint32_t num_layers = mcfg.num_hidden_layers;
        const uint32_t num_experts = qcfg.num_experts;
        moe_intermediate = qcfg.moe_intermediate_size;

        const uint64_t budget_bytes = static_cast<uint64_t>(offload_mib) * MIB;
        uint64_t emb_elems = static_cast<uint64_t>(vocab_size) * static_cast<uint64_t>(hidden_size);
        if (emb_elems > UINT64_MAX / sizeof(__half)) {
            throw std::runtime_error("embed_tokens byte size overflow");
        }
        embed_bytes = emb_elems * sizeof(__half);

        if (budget_bytes < embed_bytes) {
            uint64_t min_mib = (embed_bytes + MIB - 1) / MIB;
            throw std::runtime_error(
                "offload budget (" + std::to_string(offload_mib) +
                " MiB) is smaller than model.embed_tokens.weight (" +
                std::to_string(min_mib) + " MiB)");
        }

        if (budget_bytes == embed_bytes) return;

        size_t total_experts = static_cast<size_t>(num_layers) * static_cast<size_t>(num_experts);
        if (!expert_bytes_ptr || expert_bytes_len != total_experts) {
            throw std::runtime_error("missing or mismatched Qwen4 expert trellis byte table for --offload-mib");
        }

        uint64_t total_expert_bytes = 0;
        for (size_t i = 0; i < total_experts; ++i) {
            uint64_t eb = expert_bytes_ptr[i];
            if (eb == 0) {
                throw std::runtime_error("missing main-model expert trellis weights for --offload-mib");
            }
            if (eb > UINT64_MAX - total_expert_bytes) {
                throw std::runtime_error("expert trellis byte sum overflow");
            }
            total_expert_bytes += eb;
        }
        uint64_t vision_block_bytes = 0;
        uint64_t vision_staging_bytes = 0;
        uint64_t max_vision_net = 0;
        if (vcfg != nullptr) {
            if (vcfg->depth == 0 || vcfg->hidden_size == 0 || vcfg->intermediate_size == 0) {
                throw std::runtime_error("invalid vision dimensions for --offload-mib");
            }
            const uint64_t vh = vcfg->hidden_size;
            const uint64_t vi = vcfg->intermediate_size;
            const uint64_t vh_sq = checked_mul_u64(vh, vh, "vision offload byte size overflow");
            const uint64_t qkv_bytes = checked_mul_u64(vh_sq, 6, "vision offload byte size overflow");
            const uint64_t proj_bytes = checked_mul_u64(vh_sq, 2, "vision offload byte size overflow");
            const uint64_t fc_bytes = checked_mul_u64(
                checked_mul_u64(vi, vh, "vision offload byte size overflow"), 2,
                "vision offload byte size overflow");
            vision_block_bytes = checked_add_u64(
                checked_add_u64(qkv_bytes, proj_bytes, "vision offload byte size overflow"),
                checked_mul_u64(fc_bytes, 2, "vision offload byte size overflow"),
                "vision offload byte size overflow");
            vision_staging_bytes = std::max(qkv_bytes, fc_bytes);
            const uint64_t total_vision_gross =
                checked_mul_u64(vcfg->depth, vision_block_bytes, "vision offload byte size overflow");
            max_vision_net = total_vision_gross - vision_staging_bytes;
        }

        const uint64_t total_offloadable = checked_add_u64(
            checked_add_u64(embed_bytes, max_vision_net, "offloadable weight byte sum overflow"),
            total_expert_bytes, "offloadable weight byte sum overflow");
        if (budget_bytes > total_offloadable) {
            throw std::runtime_error(
                "offload budget (" + std::to_string(offload_mib) +
                " MiB) exceeds offloadable Qwen4 weights (" +
                std::to_string(total_offloadable / MIB) + " MiB)");
        }

        uint64_t target = budget_bytes - embed_bytes;

        // Prioritize whole vision transformer blocks' large BF16 projections before experts
        // so text prefill and decode avoid PCIe traffic when vision is enabled.
        if (vcfg != nullptr && target > 0) {
            const uint64_t need_gross =
                checked_add_u64(target, vision_staging_bytes, "vision offload byte size overflow");
            uint64_t blocks = (need_gross - 1) / vision_block_bytes + 1;
            if (blocks > vcfg->depth) blocks = vcfg->depth;
            const uint32_t first_block = vcfg->depth - static_cast<uint32_t>(blocks);
            const int64_t vh = static_cast<int64_t>(vcfg->hidden_size);
            const int64_t vi = static_cast<int64_t>(vcfg->intermediate_size);
            for (uint32_t i = first_block; i < vcfg->depth; ++i) {
                auto prefix = "model.visual.blocks." + std::to_string(i) + ".";
                pending_vision.emplace(prefix + "attn.qkv.weight", VisionWeightSpec{3 * vh, vh});
                pending_vision.emplace(prefix + "attn.proj.weight", VisionWeightSpec{vh, vh});
                pending_vision.emplace(prefix + "mlp.linear_fc1.weight", VisionWeightSpec{vi, vh});
                pending_vision.emplace(prefix + "mlp.linear_fc2.weight", VisionWeightSpec{vh, vi});
                remaining_vision_bytes += vision_block_bytes;
            }
            const uint64_t vision_net = blocks * vision_block_bytes - vision_staging_bytes;
            target = (target > vision_net) ? (target - vision_net) : 0;
        }

        // Visit the last expert of every layer, then the next-to-last, etc.
        // Bit-reversed order spreads the final partial round across depth.
        for (uint32_t e = num_experts; e > 0 && remaining_bytes < target; --e) {
            for (uint32_t i = 0; i < 64 && remaining_bytes < target; ++i) {
                uint32_t l = reverse6(i);
                if (l >= num_layers) continue;
                remaining_bytes += expert_bytes_ptr[static_cast<size_t>(l) * num_experts + e - 1];
                auto prefix = "model.layers." + std::to_string(l) + ".mlp.experts." +
                              std::to_string(e - 1) + ".";
                pending.emplace(prefix + "gate_proj.trellis", false);
                pending.emplace(prefix + "up_proj.trellis", false);
                pending.emplace(prefix + "down_proj.trellis", true);
            }
        }
    }

    static uint8_t* map(PinnedBuf& buf, size_t capacity) {
        buf.ensure(capacity);
        void* device = nullptr;
        check_cuda(cudaHostGetDevicePointer(&device, buf.ptr, 0), "map offloaded Qwen4 weights");
        return static_cast<uint8_t*>(device);
    }

    DeviceBuf load_projection(const uint8_t* data, size_t nbytes) {
        if (nbytes > remaining_bytes || nbytes > SIZE_MAX - (ALIGN - 1)) {
            throw std::runtime_error("offloaded expert trellis exceeded planned budget");
        }
        size_t aligned = (nbytes + ALIGN - 1) & ~(ALIGN - 1);
        if (slabs.empty() || slabs.back()->bytes - used < aligned) {
            const size_t capacity = std::max(aligned, std::min<size_t>(remaining_bytes, MAX_EXPERT_SLAB_BYTES));
            auto slab = std::make_unique<PinnedBuf>();
            slab_device = map(*slab, capacity);
            slabs.push_back(std::move(slab));
            used = 0;
        }
        auto view = DeviceBuf::view(slab_device + used, nbytes);
        std::memcpy(slabs.back()->as<uint8_t>() + used, data, nbytes);
        used += aligned;
        remaining_bytes -= nbytes;
        return view;
    }

    uint8_t* alloc_vision_pinned(size_t nbytes) {
        if (nbytes > remaining_vision_bytes || nbytes > SIZE_MAX - (ALIGN - 1)) {
            throw std::runtime_error("offloaded vision weight exceeded planned budget");
        }
        size_t aligned = (nbytes + ALIGN - 1) & ~(ALIGN - 1);
        if (vision_slabs.empty() || vision_slabs.back()->bytes - vision_used < aligned) {
            const size_t capacity = std::max(aligned, std::min<size_t>(remaining_vision_bytes, MAX_EXPERT_SLAB_BYTES));
            auto slab = std::make_unique<PinnedBuf>();
            slab->ensure(capacity);
            vision_slabs.push_back(std::move(slab));
            vision_used = 0;
        }
        uint8_t* ptr = vision_slabs.back()->as<uint8_t>() + vision_used;
        vision_used += aligned;
        remaining_vision_bytes -= nbytes;
        return ptr;
    }

    // Attempts to load a Qwen4 weight directly into pinned host memory.
    // Returns true if handled; false means the caller should load normally to GPU VRAM.
    // Never retains data_ptr beyond this call (safe when Blood unmaps the shard).
    bool try_load_weight(
        const std::string& name,
        uint32_t dtype_code,
        const std::vector<int64_t>& shape,
        const uint8_t* data_ptr,
        size_t data_len,
        LoadedWeight& out_lw
    ) {
        if (name == "model.embed_tokens.weight") {
            if (shape.size() != 2 ||
                shape[0] != static_cast<int64_t>(vocab_size) ||
                shape[1] != static_cast<int64_t>(hidden_size) ||
                (dtype_code != 0 && dtype_code != 1 && dtype_code != 2)) {
                throw std::runtime_error("unexpected shape or dtype for offloaded weight: model.embed_tokens.weight");
            }
            size_t numel = static_cast<size_t>(vocab_size) * static_cast<size_t>(hidden_size);
            size_t bytes = static_cast<size_t>(embed_bytes);
            auto* dptr = map(embedding, bytes);
            void* hptr = embedding.ptr;
            if (dtype_code == 1) {
                std::memcpy(hptr, data_ptr, bytes);
            } else if (dtype_code == 0) {
                const auto* src = reinterpret_cast<const __nv_bfloat16*>(data_ptr);
                auto* dst = reinterpret_cast<__half*>(hptr);
                for (size_t i = 0; i < numel; ++i) dst[i] = __half(float(src[i]));
            } else {
                const auto* src = reinterpret_cast<const float*>(data_ptr);
                auto* dst = reinterpret_cast<__half*>(hptr);
                for (size_t i = 0; i < numel; ++i) dst[i] = __half(src[i]);
            }
            out_lw.dtype = 0;
            out_lw.buf = DeviceBuf::view(dptr, bytes);
            embed_loaded = true;
            return true;
        }

        auto vit = pending_vision.find(name);
        if (vit != pending_vision.end()) {
            const auto spec = vit->second;
            if (shape.size() != 2 || shape[0] != spec.out || shape[1] != spec.in ||
                (dtype_code != 0 && dtype_code != 1 && dtype_code != 2)) {
                throw std::runtime_error("unexpected shape or dtype for offloaded vision weight: " + name);
            }
            const size_t numel = static_cast<size_t>(spec.out) * static_cast<size_t>(spec.in);
            const size_t bytes = numel * sizeof(__nv_bfloat16);
            uint8_t* hptr = alloc_vision_pinned(bytes);
            if (dtype_code == 0) {
                std::memcpy(hptr, data_ptr, bytes);
            } else if (dtype_code == 1) {
                const auto* src = reinterpret_cast<const __half*>(data_ptr);
                auto* dst = reinterpret_cast<__nv_bfloat16*>(hptr);
                for (size_t i = 0; i < numel; ++i) dst[i] = __nv_bfloat16(float(src[i]));
            } else {
                const auto* src = reinterpret_cast<const float*>(data_ptr);
                auto* dst = reinterpret_cast<__nv_bfloat16*>(hptr);
                for (size_t i = 0; i < numel; ++i) dst[i] = __nv_bfloat16(src[i]);
            }
            loaded_vision.emplace(name, HostWeight{hptr, bytes});
            pending_vision.erase(vit);
            out_lw.dtype = 0;
            out_lw.buf.reset();
            return true;
        }

        auto it = pending.find(name);
        if (it == pending.end()) return false;
        const bool down = it->second;
        int64_t exp_d0 = (down ? moe_intermediate : hidden_size) / 16;
        int64_t exp_d1 = (down ? hidden_size : moe_intermediate) / 16;
        if (dtype_code != 6 || shape.size() != 3 ||
            shape[0] != exp_d0 || shape[1] != exp_d1 || shape[2] <= 0 || data_len == 0) {
            throw std::runtime_error("unexpected shape or dtype for offloaded expert trellis: " + name);
        }
        out_lw.dtype = 6;
        out_lw.buf = load_projection(data_ptr, data_len);
        pending.erase(it);
        return true;
    }

    bool take_vision_weight(const std::string& name, int64_t out, int64_t in,
                            const void*& host_ptr, size_t& bytes) {
        auto it = loaded_vision.find(name);
        if (it == loaded_vision.end()) return false;
        const size_t expected = static_cast<size_t>(out) * static_cast<size_t>(in) * sizeof(__nv_bfloat16);
        if (it->second.bytes != expected) {
            throw std::runtime_error("unexpected byte size for offloaded vision weight: " + name);
        }
        host_ptr = it->second.ptr;
        bytes = it->second.bytes;
        loaded_vision.erase(it);
        return true;
    }

    // Verifies that all planned offloaded weights were loaded with exact byte totals.
    void finalize_and_verify() const {
        if (!embed_loaded) {
            throw std::runtime_error("missing required weight for offload: model.embed_tokens.weight");
        }
        if (!pending.empty() || remaining_bytes != 0 ||
            !pending_vision.empty() || remaining_vision_bytes != 0) {
            throw std::runtime_error("loaded Qwen4 offloaded weights did not match pre-scanned offload plan");
        }
    }

    void verify_vision_consumed() const {
        if (!loaded_vision.empty()) {
            throw std::runtime_error("unconsumed offloaded vision weights after encoder init");
        }
    }
};

} // namespace qwen4
