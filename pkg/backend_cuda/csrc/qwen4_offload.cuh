#pragma once

namespace qwen4 {

// Map the input embedding (one row per token) and, optionally, whole EXL3
// experts in pinned memory. No weight borrows outlive the Blood shard mapping.
// Without activation statistics, distribute trailing experts across layers.
struct OffloadPool {
    static constexpr size_t ALIGN = 256;
    static constexpr size_t MAX_EXPERT_SLAB_BYTES = 256ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t MIB = 1024ULL * 1024ULL;

    uint64_t embed_bytes = 0;
    uint64_t remaining_bytes = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t moe_intermediate = 0;
    bool embed_loaded = false;

    // A planned projection is erased once loaded. The value identifies down projections.
    std::unordered_map<std::string, bool> pending;
    PinnedBuf embedding;
    std::vector<std::unique_ptr<PinnedBuf>> slabs;
    uint8_t* slab_device = nullptr;
    size_t used = 0;

    static uint32_t reverse6(uint32_t x) {
        uint32_t r = 0;
        for (int i = 0; i < 6; ++i) r = (r << 1) | ((x >> i) & 1u);
        return r;
    }

    // The table stores the combined gate, up and down trellis bytes per expert.
    void init(const PerfuseCudaModelConfig& mcfg, const PerfuseCudaQwen4Config& qcfg,
              uint32_t offload_mib, const uint64_t* expert_bytes_ptr, size_t expert_bytes_len) {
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
        if (total_expert_bytes > UINT64_MAX - embed_bytes) {
            throw std::runtime_error("offloadable weight byte sum overflow");
        }
        uint64_t total_offloadable = embed_bytes + total_expert_bytes;
        if (budget_bytes > total_offloadable) {
            throw std::runtime_error(
                "offload budget (" + std::to_string(offload_mib) +
                " MiB) exceeds offloadable Qwen4 weights (" +
                std::to_string(total_offloadable / MIB) + " MiB)");
        }

        // Visit the last expert of every layer, then the next-to-last, etc.
        // Bit-reversed order spreads the final partial round across depth.
        const uint64_t target = budget_bytes - embed_bytes;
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

    // Attempts to load a Qwen4 weight directly into mapped pinned host memory.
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

    // Verifies that all planned offloaded weights were loaded with exact byte totals.
    void finalize_and_verify() const {
        if (!embed_loaded) {
            throw std::runtime_error("missing required weight for offload: model.embed_tokens.weight");
        }
        if (!pending.empty() || remaining_bytes != 0) {
            throw std::runtime_error("loaded Qwen4 offloaded weights did not match pre-scanned offload plan");
        }
    }
};

} // namespace qwen4
