#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

// Optional mapped pinned-host offload for Qwen4 EXL3 main-model weights.
// Disabled by default (offload_mib == 0). When enabled:
//   1. Offloads cold-read model.embed_tokens.weight first (~970 MiB on 35B-A3B,
//      one row accessed per token, also referenced by Qwen4 MTP).
//   2. Plans exact per-layer trailing expert trellis offloading from pre-scanned
//      safetensors header sizes before any payload is loaded, distributing
//      offloaded experts evenly across layers (indices [E - count[l], E)) so
//      offloaded tensors never allocate VRAM first and work for mixed bitrates
//      regardless of shard load order. Checkpoints carry no expert activation
//      frequency metadata, so selection is a uniform deterministic index
//      partition; expected PCIe trellis read fraction is approximately
//      offloaded_experts / total_experts.
//   3. Packs weights into a small number of cudaHostAllocMapped slabs (256 B
//      sub-allocation alignment) so GPU kernels read directly via device
//      pointers without per-token CPU hops or cross-FFI mmap borrows.
struct MappedSlab {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t capacity = 0;
    size_t used = 0;

    MappedSlab() = default;
    ~MappedSlab() { reset(); }
    MappedSlab(const MappedSlab&) = delete;
    MappedSlab& operator=(const MappedSlab&) = delete;
    MappedSlab(MappedSlab&& o) noexcept
        : host_ptr(o.host_ptr), dev_ptr(o.dev_ptr), capacity(o.capacity), used(o.used) {
        o.host_ptr = nullptr;
        o.dev_ptr = nullptr;
        o.capacity = 0;
        o.used = 0;
    }
    MappedSlab& operator=(MappedSlab&& o) noexcept {
        if (this != &o) {
            reset();
            host_ptr = o.host_ptr;
            dev_ptr = o.dev_ptr;
            capacity = o.capacity;
            used = o.used;
            o.host_ptr = nullptr;
            o.dev_ptr = nullptr;
            o.capacity = 0;
            o.used = 0;
        }
        return *this;
    }

    void reset() {
        if (host_ptr != nullptr) {
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            dev_ptr = nullptr;
            capacity = 0;
            used = 0;
        }
    }
};

struct OffloadPool {
    static constexpr size_t ALIGN = 256;
    static constexpr size_t MAX_EXPERT_SLAB_BYTES = 256ULL * 1024ULL * 1024ULL;
    static constexpr uint64_t MIB = 1024ULL * 1024ULL;

    uint64_t budget_bytes = 0;
    uint64_t embed_bytes = 0;
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_experts = 0;
    uint32_t moe_intermediate = 0;

    std::vector<uint32_t> layer_offload_count;
    uint64_t planned_total_bytes = 0;
    uint64_t planned_expert_bytes = 0;
    uint64_t planned_experts = 0;
    uint64_t planned_slab_remaining = 0;

    bool embed_loaded = false;
    uint64_t offloaded_bytes = 0;
    uint64_t offloaded_expert_bytes = 0;
    uint64_t offloaded_expert_projs = 0;

    std::vector<MappedSlab> slabs;
    int current_expert_slab = -1;

    static size_t align_up(size_t n) {
        if (n > SIZE_MAX - (ALIGN - 1)) {
            throw std::runtime_error("offload allocation size overflow");
        }
        return (n + (ALIGN - 1)) & ~(ALIGN - 1);
    }

    static bool parse_canonical_u32(const std::string& s, size_t begin, size_t end, uint32_t& out) {
        if (begin >= end) return false;
        if (end - begin > 1 && s[begin] == '0') return false;
        uint64_t v = 0;
        for (size_t i = begin; i < end; ++i) {
            char c = s[i];
            if (c < '0' || c > '9') return false;
            v = v * 10 + static_cast<uint64_t>(c - '0');
            if (v > UINT32_MAX) return false;
        }
        out = static_cast<uint32_t>(v);
        return true;
    }

    static uint32_t reverse6(uint32_t x) {
        uint32_t r = 0;
        for (int i = 0; i < 6; ++i) {
            r = (r << 1) | ((x >> i) & 1u);
        }
        return r;
    }

    // expert_bytes_ptr has length num_layers * num_experts: exact combined trellis
    // byte size (gate + up + down) for each main-model expert from safetensors headers.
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
            mcfg.num_hidden_layers > 64 || qcfg.num_experts == 0 || qcfg.moe_intermediate_size == 0 ||
            (mcfg.hidden_size % 16) != 0 || (qcfg.moe_intermediate_size % 16) != 0) {
            throw std::runtime_error("invalid Qwen4 dimensions for --offload-mib");
        }

        vocab_size = mcfg.vocab_size;
        hidden_size = mcfg.hidden_size;
        num_layers = mcfg.num_hidden_layers;
        num_experts = qcfg.num_experts;
        moe_intermediate = qcfg.moe_intermediate_size;

        budget_bytes = static_cast<uint64_t>(offload_mib) * MIB;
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

        layer_offload_count.assign(num_layers, 0);
        planned_expert_bytes = 0;
        planned_experts = 0;

        // Plan trailing experts evenly across layers using exact per-expert trellis sizes.
        // Whole rounds add one expert per layer while within budget; the final partial round
        // visits layers in 6-bit reversed order so extra experts spread evenly across depth
        // and stops as soon as remaining budget is satisfied (overshoot < 1 expert).
        uint64_t rem = budget_bytes - embed_bytes;
        while (planned_expert_bytes < rem) {
            uint64_t round_bytes = 0;
            bool any_avail = false;
            for (uint32_t l = 0; l < num_layers; ++l) {
                if (layer_offload_count[l] < num_experts) {
                    uint32_t e = num_experts - 1 - layer_offload_count[l];
                    round_bytes += expert_bytes_ptr[static_cast<size_t>(l) * num_experts + e];
                    any_avail = true;
                }
            }
            if (!any_avail) break;
            if (planned_expert_bytes + round_bytes <= rem) {
                for (uint32_t l = 0; l < num_layers; ++l) {
                    if (layer_offload_count[l] < num_experts) {
                        uint32_t e = num_experts - 1 - layer_offload_count[l];
                        layer_offload_count[l] += 1;
                        planned_expert_bytes += expert_bytes_ptr[static_cast<size_t>(l) * num_experts + e];
                        planned_experts += 1;
                    }
                }
            } else {
                for (uint32_t i = 0; i < 64 && planned_expert_bytes < rem; ++i) {
                    uint32_t l = reverse6(i);
                    if (l >= num_layers || layer_offload_count[l] >= num_experts) continue;
                    uint32_t e = num_experts - 1 - layer_offload_count[l];
                    layer_offload_count[l] += 1;
                    planned_expert_bytes += expert_bytes_ptr[static_cast<size_t>(l) * num_experts + e];
                    planned_experts += 1;
                }
            }
        }
        planned_total_bytes = embed_bytes + planned_expert_bytes;
        // Include up to 3 * ALIGN padding slack per expert in case any projection is unaligned.
        uint64_t pad_slack = planned_experts * 3ULL * ALIGN;
        planned_slab_remaining = (planned_expert_bytes <= UINT64_MAX - pad_slack)
            ? (planned_expert_bytes + pad_slack) : planned_expert_bytes;
    }

    // Matches strictly: model.layers.<L>.mlp.experts.<E>.{gate_proj,up_proj,down_proj}.trellis
    bool parse_main_expert_trellis(const std::string& name, uint32_t& out_layer, uint32_t& out_expert, int& out_proj) const {
        static constexpr const char kPrefix[] = "model.layers.";
        static constexpr size_t kPrefixLen = sizeof(kPrefix) - 1;
        static constexpr const char kMid[] = ".mlp.experts.";
        static constexpr size_t kMidLen = sizeof(kMid) - 1;
        if (name.compare(0, kPrefixLen, kPrefix, kPrefixLen) != 0) return false;

        size_t dot_l = name.find('.', kPrefixLen);
        if (dot_l == std::string::npos) return false;
        uint32_t layer = 0;
        if (!parse_canonical_u32(name, kPrefixLen, dot_l, layer) || layer >= num_layers) return false;

        if (name.compare(dot_l, kMidLen, kMid, kMidLen) != 0) return false;
        size_t e_begin = dot_l + kMidLen;
        size_t dot_e = name.find('.', e_begin);
        if (dot_e == std::string::npos) return false;
        uint32_t expert = 0;
        if (!parse_canonical_u32(name, e_begin, dot_e, expert) || expert >= num_experts) return false;

        size_t tail = dot_e + 1;
        size_t rem = name.size() - tail;
        if (rem == 17 && name.compare(tail, 17, "gate_proj.trellis") == 0) {
            out_proj = 0;
        } else if (rem == 15 && name.compare(tail, 15, "up_proj.trellis") == 0) {
            out_proj = 1;
        } else if (rem == 17 && name.compare(tail, 17, "down_proj.trellis") == 0) {
            out_proj = 2;
        } else {
            return false;
        }
        out_layer = layer;
        out_expert = expert;
        return true;
    }

    MappedSlab make_slab(size_t cap) {
        size_t aligned_cap = align_up(cap);
        MappedSlab slab;
        check_cuda(cudaHostAlloc(&slab.host_ptr, aligned_cap, cudaHostAllocMapped),
                   "cudaHostAlloc(mapped offload slab)");
        try {
            check_cuda(cudaHostGetDevicePointer(&slab.dev_ptr, slab.host_ptr, 0),
                       "cudaHostGetDevicePointer(offload slab)");
        } catch (...) {
            slab.reset();
            throw;
        }
        slab.capacity = aligned_cap;
        slab.used = 0;
        return slab;
    }

    void alloc_dedicated_slab(size_t nbytes, void*& out_host, void*& out_dev) {
        MappedSlab slab = make_slab(nbytes);
        slab.used = slab.capacity;
        out_host = slab.host_ptr;
        out_dev = slab.dev_ptr;
        slabs.push_back(std::move(slab));
    }

    void alloc_expert_region(size_t nbytes, void*& out_host, void*& out_dev) {
        size_t aligned = align_up(nbytes);
        if (current_expert_slab < 0 ||
            slabs[current_expert_slab].capacity - slabs[current_expert_slab].used < aligned) {
            uint64_t exact_rem = (planned_expert_bytes > offloaded_expert_bytes)
                ? (planned_expert_bytes - offloaded_expert_bytes) : 0;
            uint64_t hint_u64 = std::min<uint64_t>(
                std::max<uint64_t>(exact_rem, planned_slab_remaining), MAX_EXPERT_SLAB_BYTES);
            size_t cap = std::max(aligned, static_cast<size_t>(hint_u64));
            slabs.push_back(make_slab(cap));
            current_expert_slab = static_cast<int>(slabs.size() - 1);
        }
        MappedSlab& slab = slabs[current_expert_slab];
        size_t off = slab.used;
        slab.used += aligned;
        if (planned_slab_remaining >= aligned) {
            planned_slab_remaining -= aligned;
        } else {
            planned_slab_remaining = 0;
        }
        out_host = static_cast<uint8_t*>(slab.host_ptr) + off;
        out_dev = static_cast<uint8_t*>(slab.dev_ptr) + off;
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
            void* hptr = nullptr;
            void* dptr = nullptr;
            alloc_dedicated_slab(bytes, hptr, dptr);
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
            offloaded_bytes += embed_bytes;
            return true;
        }

        uint32_t layer = 0, expert = 0;
        int proj = -1;
        if (!parse_main_expert_trellis(name, layer, expert, proj)) {
            return false;
        }
        uint32_t threshold = num_experts - layer_offload_count[layer];
        if (expert < threshold) {
            return false;
        }
        int64_t exp_d0 = static_cast<int64_t>((proj == 2 ? moe_intermediate : hidden_size) / 16);
        int64_t exp_d1 = static_cast<int64_t>((proj == 2 ? hidden_size : moe_intermediate) / 16);
        if (dtype_code != 6 || shape.size() != 3 ||
            shape[0] != exp_d0 || shape[1] != exp_d1 || shape[2] <= 0 || data_len == 0) {
            throw std::runtime_error("unexpected shape or dtype for offloaded expert trellis: " + name);
        }
        if (data_len > planned_expert_bytes - offloaded_expert_bytes) {
            throw std::runtime_error(
                "offloaded expert trellis exceeded planned budget (checkpoint changed during load?): " + name);
        }

        void* hptr = nullptr;
        void* dptr = nullptr;
        alloc_expert_region(data_len, hptr, dptr);
        std::memcpy(hptr, data_ptr, data_len);
        out_lw.dtype = 6;
        out_lw.buf = DeviceBuf::view(dptr, data_len);
        offloaded_bytes += data_len;
        offloaded_expert_bytes += data_len;
        offloaded_expert_projs += 1;
        return true;
    }

    // Verifies that all planned offloaded weights were loaded with exact byte totals.
    void finalize_and_verify() const {
        if (!embed_loaded) {
            throw std::runtime_error("missing required weight for offload: model.embed_tokens.weight");
        }
        if (offloaded_expert_projs != planned_experts * 3ULL ||
            offloaded_expert_bytes != planned_expert_bytes ||
            offloaded_bytes != planned_total_bytes) {
            throw std::runtime_error("loaded Qwen4 offloaded weights did not match pre-scanned offload plan");
        }
    }
};

} // namespace qwen4
