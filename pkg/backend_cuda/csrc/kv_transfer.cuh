#pragma once

#include "gpu_compat.cuh"
#include "tiered_slot_cache.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace state_io {

// ============================================================================
// Deterministic 64-bit chunk hash helpers (order-independent across threads)
// ============================================================================

__host__ __device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t hash_u4(uint4 v, uint64_t index) {
    const uint64_t lo = static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32);
    const uint64_t hi = static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32);
    return splitmix64(lo ^ (index * 0x9e3779b97f4a7c15ULL))
         ^ splitmix64(hi ^ ((index + 1ULL) * 0xbf58476d1ce4e5b9ULL));
}

__device__ __forceinline__ uint64_t block_reduce_sum_u64(uint64_t val) {
    __shared__ uint64_t warp_sums[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0) warp_sums[wid] = val;
    __syncthreads();
    uint64_t total = (static_cast<unsigned>(tid) < (blockDim.x >> 5)) ? warp_sums[tid] : 0ULL;
    if (wid == 0) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total += __shfl_xor_sync(0xffffffffu, total, off);
        }
    }
    return total;
}

// ============================================================================
// Strata GPU-Assisted KV Page Transfer & CoW Block Copy Kernels
// ============================================================================

struct KvPlaneDesc {
    uint8_t* gpu_base;
    uint64_t host_offset;
    uint32_t page_bytes;
    uint32_t aligned16;
};

struct PageTransferPair {
    uint32_t gpu_block;
    uint8_t* host_dev_ptr;
    uint64_t expected_hash;
};

struct BlockCopyPair {
    uint32_t src_block;
    uint32_t dst_block;
};

template <bool ToHost>
__global__ void strata_kv_transfer_kernel(
    const KvPlaneDesc* __restrict__ planes,
    int num_planes,
    const PageTransferPair* __restrict__ pairs,
    uint32_t num_pages,
    uint64_t* __restrict__ out_hashes,
    uint32_t* __restrict__ out_mismatch_flag
) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (uint32_t p_idx = blockIdx.x; p_idx < num_pages; p_idx += gridDim.x) {
        const PageTransferPair pair = pairs[p_idx];
        const uint64_t gpu_blk = pair.gpu_block;
        uint8_t* const host_page = pair.host_dev_ptr;
        uint64_t local_hash = 0ULL;

        for (int pl = 0; pl < num_planes; ++pl) {
            const KvPlaneDesc desc = planes[pl];
            uint8_t* const gpu_ptr = desc.gpu_base + gpu_blk * static_cast<uint64_t>(desc.page_bytes);
            uint8_t* const host_ptr = host_page + desc.host_offset;
            const uint32_t nbytes = desc.page_bytes;
            const uint64_t plane_tag = static_cast<uint64_t>(pl) << 32;

            if (desc.aligned16 != 0u) {
                const uint32_t nvec = nbytes >> 4;
                uint4* const gpu_v = reinterpret_cast<uint4*>(gpu_ptr);
                uint4* const host_v = reinterpret_cast<uint4*>(host_ptr);
                for (uint32_t v = static_cast<uint32_t>(tid); v < nvec; v += static_cast<uint32_t>(stride)) {
                    uint4 data;
                    if constexpr (ToHost) {
                        data = gpu_v[v];
                        host_v[v] = data;
                    } else {
                        data = host_v[v];
                        gpu_v[v] = data;
                    }
                    local_hash += hash_u4(data, plane_tag | static_cast<uint64_t>(v));
                }
            } else {
                for (size_t b = tid; b < nbytes; b += stride) {
                    uint8_t byte_val;
                    if constexpr (ToHost) {
                        byte_val = gpu_ptr[b];
                        host_ptr[b] = byte_val;
                    } else {
                        byte_val = host_ptr[b];
                        gpu_ptr[b] = byte_val;
                    }
                    local_hash += splitmix64(static_cast<uint64_t>(byte_val) ^ (plane_tag | static_cast<uint64_t>(b) | (1ULL << 63)));
                }
            }
        }

        const uint64_t page_hash = block_reduce_sum_u64(local_hash);
        if (tid == 0) {
            out_hashes[p_idx] = page_hash;
            if constexpr (!ToHost) {
                if (page_hash != pair.expected_hash && out_mismatch_flag != nullptr) {
                    atomicOr(out_mismatch_flag, 1u);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void strata_kv_copy_blocks_kernel(
    const KvPlaneDesc* __restrict__ planes,
    int num_planes,
    const BlockCopyPair* __restrict__ pairs,
    uint32_t num_pairs
) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (uint32_t idx = blockIdx.x; idx < num_pairs; idx += gridDim.x) {
        const uint64_t src_blk = pairs[idx].src_block;
        const uint64_t dst_blk = pairs[idx].dst_block;
        if (src_blk == dst_blk) continue;

        for (int pl = 0; pl < num_planes; ++pl) {
            const KvPlaneDesc desc = planes[pl];
            const uint32_t nbytes = desc.page_bytes;
            const uint8_t* const src_ptr = desc.gpu_base + src_blk * static_cast<uint64_t>(nbytes);
            uint8_t* const dst_ptr = desc.gpu_base + dst_blk * static_cast<uint64_t>(nbytes);

            if (desc.aligned16 != 0u) {
                const uint32_t nvec = nbytes >> 4;
                const uint4* const sv = reinterpret_cast<const uint4*>(src_ptr);
                uint4* const dv = reinterpret_cast<uint4*>(dst_ptr);
                for (uint32_t v = static_cast<uint32_t>(tid); v < nvec; v += static_cast<uint32_t>(stride)) {
                    dv[v] = sv[v];
                }
            } else {
                for (size_t b = tid; b < nbytes; b += stride) {
                    dst_ptr[b] = src_ptr[b];
                }
            }
        }
    }
}

__global__ void buffer_checksum_kernel(
    const uint8_t* __restrict__ ptr,
    size_t nbytes,
    uint64_t* __restrict__ out_sum
) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint64_t acc = 0ULL;

    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const size_t nvec = nbytes >> 4;
        const uint4* vecs = reinterpret_cast<const uint4*>(ptr);
        for (size_t i = tid; i < nvec; i += stride) {
            acc += hash_u4(vecs[i], static_cast<uint64_t>(i));
        }
        const size_t tail = nvec << 4;
        for (size_t b = tail + tid; b < nbytes; b += stride) {
            acc += splitmix64(static_cast<uint64_t>(ptr[b]) ^ (static_cast<uint64_t>(b) | (1ULL << 63)));
        }
    } else {
        for (size_t b = tid; b < nbytes; b += stride) {
            acc += splitmix64(static_cast<uint64_t>(ptr[b]) ^ (static_cast<uint64_t>(b) | (1ULL << 63)));
        }
    }
    const uint64_t block_sum = block_reduce_sum_u64(acc);
    if (threadIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(out_sum),
                  static_cast<unsigned long long>(block_sum));
    }
}

inline uint64_t compute_layout_hash(const std::vector<KvPlaneDesc>& planes, uint32_t block_size) {
    uint64_t h = splitmix64(static_cast<uint64_t>(block_size) ^ (static_cast<uint64_t>(planes.size()) << 32));
    for (size_t i = 0; i < planes.size(); ++i) {
        const uint64_t packed = planes[i].page_bytes ^ splitmix64(planes[i].host_offset);
        h ^= splitmix64(packed ^ (static_cast<uint64_t>(i + 1) * 0x9e3779b97f4a7c15ULL));
    }
    return h;
}

// ============================================================================
// Lazy-Allocated Host Pinned L2 KV Slab Pool + Async Strata Transfer Queue
// ============================================================================

struct HostKvSlab {
    void* host_ptr = nullptr;
    uint8_t* dev_ptr = nullptr;

    HostKvSlab() = default;
    ~HostKvSlab() { reset(); }
    HostKvSlab(const HostKvSlab&) = delete;
    HostKvSlab& operator=(const HostKvSlab&) = delete;

    void reset() {
        if (host_ptr) {
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            dev_ptr = nullptr;
        }
    }

    bool try_alloc(size_t nbytes) {
        reset();
        if (nbytes == 0) return true;
        cudaError_t rc = cudaHostAlloc(&host_ptr, nbytes, cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            (void)cudaGetLastError();
            host_ptr = nullptr;
            return false;
        }
        void* dp = nullptr;
        rc = cudaHostGetDevicePointer(&dp, host_ptr, 0);
        if (rc != cudaSuccess) {
            (void)cudaGetLastError();
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            return false;
        }
        dev_ptr = static_cast<uint8_t*>(dp);
        return true;
    }
};

struct HostSlotMeta {
    bool valid = false;
    uint64_t generation = 0;
    uint64_t layout_hash = 0;
    uint64_t page_hash = 0;
};

struct TransferStaging {
    PageTransferPair* h_pairs = nullptr;
    PageTransferPair* d_pairs = nullptr;
    uint64_t* h_hashes = nullptr;
    uint64_t* d_hashes = nullptr;
    uint32_t* h_mismatch = nullptr;
    uint32_t* d_mismatch = nullptr;
    cudaEvent_t done_event = nullptr;
    size_t capacity = 0;

    TransferStaging() = default;
    ~TransferStaging() { destroy(); }
    TransferStaging(const TransferStaging&) = delete;
    TransferStaging& operator=(const TransferStaging&) = delete;
    TransferStaging(TransferStaging&& o) noexcept { *this = std::move(o); }
    TransferStaging& operator=(TransferStaging&& o) noexcept {
        if (this != &o) {
            destroy();
            h_pairs = std::exchange(o.h_pairs, nullptr);
            d_pairs = std::exchange(o.d_pairs, nullptr);
            h_hashes = std::exchange(o.h_hashes, nullptr);
            d_hashes = std::exchange(o.d_hashes, nullptr);
            h_mismatch = std::exchange(o.h_mismatch, nullptr);
            d_mismatch = std::exchange(o.d_mismatch, nullptr);
            done_event = std::exchange(o.done_event, nullptr);
            capacity = std::exchange(o.capacity, 0);
        }
        return *this;
    }

    void free_arrays() {
        if (h_pairs) { cudaFreeHost(h_pairs); h_pairs = nullptr; }
        if (d_pairs) { cudaFree(d_pairs); d_pairs = nullptr; }
        if (h_hashes) { cudaFreeHost(h_hashes); h_hashes = nullptr; }
        if (d_hashes) { cudaFree(d_hashes); d_hashes = nullptr; }
        capacity = 0;
    }

    void destroy() {
        free_arrays();
        if (done_event) { cudaEventDestroy(done_event); done_event = nullptr; }
        if (h_mismatch) { cudaFreeHost(h_mismatch); h_mismatch = nullptr; }
        if (d_mismatch) { cudaFree(d_mismatch); d_mismatch = nullptr; }
    }

    bool try_ensure(size_t need) {
        if (!done_event && cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (!h_mismatch && cudaMallocHost(&h_mismatch, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (!d_mismatch && cudaMalloc(&d_mismatch, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (need <= capacity) return true;
        free_arrays();
        const size_t cap = std::max<size_t>(need, 64);
        if (cudaMallocHost(&h_pairs, cap * sizeof(PageTransferPair)) != cudaSuccess ||
            cudaMalloc(&d_pairs, cap * sizeof(PageTransferPair)) != cudaSuccess ||
            cudaMallocHost(&h_hashes, cap * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_hashes, cap * sizeof(uint64_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            free_arrays();
            return false;
        }
        capacity = cap;
        return true;
    }
};

struct PendingKvTransfer {
    bool to_host = false;
    bool event_error = false;
    bool finalized = false;
    bool ok = false;
    TransferStaging staging;
    std::vector<uint32_t> host_slots;
    std::vector<uint64_t> expected_generations;
};

class StrataKvPool {
public:
    static constexpr uint32_t DEFAULT_MAX_SM_BLOCKS = 32u;

    std::vector<KvPlaneDesc> planes;
    KvPlaneDesc* d_planes = nullptr;
    uint32_t block_size = 0;
    uint32_t num_gpu_blocks = 0;
    size_t gpu_page_bytes = 0;
    size_t host_page_stride = 0;
    uint64_t layout_hash = 0;

    uint32_t capacity_pages = 0;
    uint32_t slab_pages = 0;
    uint32_t allocated_pages = 0;
    uint32_t max_sm_blocks = DEFAULT_MAX_SM_BLOCKS;
    std::vector<HostKvSlab> slabs;
    std::vector<HostSlotMeta> slot_meta;
    uint64_t next_generation = 1;

    cudaStream_t io_stream = nullptr;
    cudaEvent_t compute_dep = nullptr;
    uint64_t next_op_id = 1;
    std::unordered_map<uint64_t, PendingKvTransfer> pending_ops;
    std::vector<TransferStaging> free_stagings;

    tiered_cache::DescriptorRing<BlockCopyPair, 32> copy_ring;

    StrataKvPool() = default;
    ~StrataKvPool() { destroy(); }
    StrataKvPool(const StrataKvPool&) = delete;
    StrataKvPool& operator=(const StrataKvPool&) = delete;

    void destroy() {
        if (io_stream) cudaStreamSynchronize(io_stream);
        pending_ops.clear();
        free_stagings.clear();
        slabs.clear();
        slot_meta.clear();
        copy_ring.reset();
        if (d_planes) { cudaFree(d_planes); d_planes = nullptr; }
        if (compute_dep) { cudaEventDestroy(compute_dep); compute_dep = nullptr; }
        if (io_stream) { cudaStreamDestroy(io_stream); io_stream = nullptr; }
        allocated_pages = 0;
        capacity_pages = 0;
    }

    void init_geometry(
        const std::vector<std::pair<void*, uint32_t>>& plane_specs,
        uint32_t num_blocks,
        uint32_t blk_size
    ) {
        if (io_stream) cudaStreamSynchronize(io_stream);
        pending_ops.clear();
        slabs.clear();
        slot_meta.clear();
        allocated_pages = 0;
        capacity_pages = 0;

        block_size = blk_size;
        num_gpu_blocks = num_blocks;
        planes.clear();
        planes.reserve(plane_specs.size());

        size_t offset = 0;
        size_t raw_sum = 0;
        for (const auto& sp : plane_specs) {
            if (!sp.first || sp.second == 0) continue;
            KvPlaneDesc d{};
            d.gpu_base = static_cast<uint8_t*>(sp.first);
            d.page_bytes = sp.second;
            d.host_offset = offset;
            const bool base_aligned = (reinterpret_cast<uintptr_t>(d.gpu_base) & 15u) == 0u;
            const bool stride_aligned = (d.page_bytes & 15u) == 0u;
            d.aligned16 = (base_aligned && stride_aligned) ? 1u : 0u;
            planes.push_back(d);
            raw_sum += sp.second;
            offset += (static_cast<size_t>(sp.second) + 15u) & ~static_cast<size_t>(15u);
        }
        gpu_page_bytes = raw_sum;
        host_page_stride = offset;
        layout_hash = compute_layout_hash(planes, block_size);

        if (d_planes) { cudaFree(d_planes); d_planes = nullptr; }
        if (!planes.empty()) {
            const size_t bytes = planes.size() * sizeof(KvPlaneDesc);
            if (cudaMalloc(&d_planes, bytes) != cudaSuccess ||
                cudaMemcpy(d_planes, planes.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                throw std::runtime_error("failed to upload Strata KV plane descriptors");
            }
        }

        if (!io_stream) {
            int low_prio = 0, high_prio = 0;
            cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
            if (cudaStreamCreateWithPriority(&io_stream, cudaStreamNonBlocking, low_prio) != cudaSuccess) {
                throw std::runtime_error("failed to create Strata KV io_stream");
            }
        }
        if (!compute_dep) {
            if (cudaEventCreateWithFlags(&compute_dep, cudaEventDisableTiming) != cudaSuccess) {
                throw std::runtime_error("failed to create Strata KV dep event");
            }
        }
    }

    // Configures Host Pinned L2 pool in token units (64-bit slab math + strong exception safety via swap).
    void configure_host_tokens(uint64_t host_kv_tokens) {
        if (host_kv_tokens == 0 || block_size == 0 || host_page_stride == 0) {
            if (io_stream) cudaStreamSynchronize(io_stream);
            pending_ops.clear();
            slabs.clear();
            allocated_pages = 0;
            capacity_pages = 0;
            slab_pages = 0;
            slot_meta.clear();
            return;
        }
        const uint64_t bs = static_cast<uint64_t>(block_size);
        const uint64_t pages64 = (host_kv_tokens / bs) + ((host_kv_tokens % bs) != 0 ? 1ULL : 0ULL);
        if (pages64 > 0xFFFFFFFFULL) {
            throw std::runtime_error("host_kv_tokens exceeds uint32 page limit");
        }
        const uint32_t new_cap = static_cast<uint32_t>(pages64);
        const size_t target_slab_bytes = 64ULL * 1024 * 1024;
        const size_t raw_sp = std::max<size_t>(1, target_slab_bytes / host_page_stride);
        const size_t sp = std::max<size_t>(64, std::min<size_t>(512, raw_sp));
        const uint32_t new_slab_pages = static_cast<uint32_t>(std::min<size_t>(sp, new_cap));
        // Compute num_slabs in 64-bit to prevent 32-bit wrap near UINT32_MAX (#9).
        const uint64_t num_slabs64 = (pages64 + static_cast<uint64_t>(new_slab_pages) - 1ULL)
                                   / static_cast<uint64_t>(new_slab_pages);

        // Allocate new containers BEFORE touching existing state (strong exception safety).
        std::vector<HostKvSlab> new_slabs(static_cast<size_t>(num_slabs64));
        std::vector<HostSlotMeta> new_meta(static_cast<size_t>(new_cap));

        if (io_stream) cudaStreamSynchronize(io_stream);
        pending_ops.clear();
        slabs.swap(new_slabs);
        slot_meta.swap(new_meta);
        allocated_pages = 0;
        capacity_pages = new_cap;
        slab_pages = new_slab_pages;
    }

    uint8_t* ensure_host_slot_ptr(uint32_t host_slot) {
        if (host_slot >= capacity_pages || slab_pages == 0) return nullptr;
        const uint32_t sidx = host_slot / slab_pages;
        const uint32_t in_slab = host_slot % slab_pages;
        HostKvSlab& slab = slabs[sidx];
        if (!slab.host_ptr) {
            const uint32_t pages_in_this_slab = std::min(slab_pages, capacity_pages - sidx * slab_pages);
            const size_t slab_bytes = static_cast<size_t>(pages_in_this_slab) * host_page_stride;
            if (!slab.try_alloc(slab_bytes)) {
                return nullptr;
            }
            allocated_pages += pages_in_this_slab;
        }
        return slab.dev_ptr + static_cast<size_t>(in_slab) * host_page_stride;
    }

    uint8_t* host_slot_cpu_ptr(uint32_t host_slot) const {
        if (host_slot >= capacity_pages || slab_pages == 0) return nullptr;
        const uint32_t sidx = host_slot / slab_pages;
        const uint32_t in_slab = host_slot % slab_pages;
        if (sidx >= slabs.size() || !slabs[sidx].host_ptr) return nullptr;
        return static_cast<uint8_t*>(slabs[sidx].host_ptr) + static_cast<size_t>(in_slab) * host_page_stride;
    }

    uint64_t slot_generation(uint32_t host_slot) const {
        return (host_slot < slot_meta.size()) ? slot_meta[host_slot].generation : 0ULL;
    }

    bool slot_valid(uint32_t host_slot) const {
        return (host_slot < slot_meta.size()) && slot_meta[host_slot].valid;
    }

    // Generation-checked host slot invalidation (#4). When `expected_gens != nullptr`,
    // stale frees with mismatched generations are ignored so reused slots are never clobbered.
    void free_host_slots(const uint32_t* host_slots, const uint64_t* expected_gens, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            const uint32_t hs = host_slots[i];
            if (hs >= slot_meta.size()) continue;
            if (expected_gens != nullptr && slot_meta[hs].generation != expected_gens[i]) {
                continue;
            }
            slot_meta[hs].valid = false;
            slot_meta[hs].generation = next_generation++;
            slot_meta[hs].layout_hash = 0;
            slot_meta[hs].page_hash = 0;
        }
    }

    template<class Invalidator = tiered_cache::TieredKvInvalidator>
    void copy_blocks(
        cudaStream_t compute_stream,
        const uint32_t* src_blocks,
        const uint32_t* dst_blocks,
        size_t count,
        Invalidator* invalidator = nullptr,
        uint32_t num_virt_blocks = UINT32_MAX
    ) {
        if (count == 0) return;
        if (planes.empty()) throw std::runtime_error("Strata KV geometry is not initialized");
        const auto limit = std::min(num_gpu_blocks, num_virt_blocks);
        validate_destinations(dst_blocks, count, src_blocks);
        for (size_t i = 0; i < count; ++i) {
            if (src_blocks[i] >= limit || dst_blocks[i] >= limit) {
                throw std::runtime_error("copy_kv_blocks block index out of range");
            }
        }
        if (invalidator) invalidator->invalidate_async(compute_stream, dst_blocks, count);
        const auto* pairs = copy_ring.upload(compute_stream, count, [&](BlockCopyPair* host) {
            for (size_t i = 0; i < count; ++i) host[i] = {src_blocks[i], dst_blocks[i]};
        });

        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(max_sm_blocks, count));
        strata_kv_copy_blocks_kernel<<<grid, 256, 0, compute_stream>>>(
            d_planes, static_cast<int>(planes.size()), pairs, static_cast<uint32_t>(count));
        if (cudaGetLastError() != cudaSuccess) {
            throw std::runtime_error("strata_kv_copy_blocks_kernel launch failed");
        }
    }

    // Async non-blocking L1 -> L2 Write-Back. Writes each slot's newly stamped generation
    // into `out_generations` (when non-null) so callers pass exact generations to load/free.
    uint64_t offload_async(
        cudaStream_t compute_stream,
        const uint32_t* gpu_blocks,
        const uint32_t* host_slots,
        size_t count,
        uint64_t* out_generations = nullptr
    ) {
        if (count == 0) throw std::runtime_error("offload_kv_pages_async requires count > 0");
        validate_transfer(gpu_blocks, host_slots, count, num_gpu_blocks, true);

        PendingKvTransfer op;
        op.host_slots.assign(host_slots, host_slots + count);
        op.expected_generations.resize(count);
        if (!acquire_staging(op, count)) return failed_transfer();

        for (size_t i = 0; i < count; ++i) {
            uint8_t* host_dev = ensure_host_slot_ptr(host_slots[i]);
            if (!host_dev) {
                free_stagings.push_back(std::move(op.staging));
                return failed_transfer();
            }
            op.staging.h_pairs[i] = PageTransferPair{gpu_blocks[i], host_dev, 0ULL};
        }
        for (size_t i = 0; i < count; ++i) {
            const uint64_t gen = next_generation++;
            op.expected_generations[i] = gen;
            if (out_generations) out_generations[i] = gen;
            slot_meta[host_slots[i]] = HostSlotMeta{false, gen, 0ULL, 0ULL};
        }
        return submit_transfer<true>(compute_stream, std::move(op));
    }

    // Async L2 -> L1 Load with caller-supplied `expected_gens` (never reads current slot generation
    // blindly), layout_hash, and 64-bit checksum verification (#4, #8).
    template<class Invalidator = tiered_cache::TieredKvInvalidator>
    uint64_t load_async(
        cudaStream_t compute_stream,
        const uint32_t* host_slots,
        const uint64_t* expected_gens,
        const uint32_t* gpu_blocks,
        size_t count,
        Invalidator* invalidator = nullptr,
        uint32_t num_virt_blocks = UINT32_MAX
    ) {
        if (count == 0) throw std::runtime_error("load_kv_pages_async requires count > 0");
        if (!expected_gens) throw std::runtime_error("load_kv_pages_async requires expected_gens");
        validate_transfer(gpu_blocks, host_slots, count, std::min(num_gpu_blocks, num_virt_blocks), false);

        for (size_t i = 0; i < count; ++i) {
            const HostSlotMeta& m = slot_meta[host_slots[i]];
            if (!m.valid || m.generation != expected_gens[i] ||
                m.layout_hash != layout_hash || !host_slot_cpu_ptr(host_slots[i])) {
                return failed_transfer();
            }
        }

        PendingKvTransfer op;
        op.host_slots.assign(host_slots, host_slots + count);
        op.expected_generations.assign(expected_gens, expected_gens + count);
        if (!acquire_staging(op, count)) {
            throw std::runtime_error("failed to allocate staging buffers for KV load");
        }

        for (size_t i = 0; i < count; ++i) {
            const uint32_t hs = host_slots[i];
            const uint32_t sidx = hs / slab_pages;
            const uint32_t in_slab = hs % slab_pages;
            uint8_t* host_dev = slabs[sidx].dev_ptr + static_cast<size_t>(in_slab) * host_page_stride;
            op.staging.h_pairs[i] = PageTransferPair{gpu_blocks[i], host_dev, slot_meta[hs].page_hash};
        }

        if (invalidator) invalidator->invalidate_async(compute_stream, gpu_blocks, count);
        return submit_transfer<false>(compute_stream, std::move(op));
    }

    // Returns 0 = pending, 1 = done ok, 2 = done failed/corrupt.
    int32_t poll_transfer(uint64_t op_id) {
        auto it = pending_ops.find(op_id);
        if (it == pending_ops.end()) throw std::runtime_error("unknown KV transfer op_id");
        PendingKvTransfer& op = it->second;
        if (op.event_error) return 2;
        if (op.finalized) return op.ok ? 1 : 2;
        cudaError_t rc = cudaEventQuery(op.staging.done_event);
        if (rc == cudaErrorNotReady) return 0;
        if (rc != cudaSuccess) {
            (void)cudaGetLastError();
            // Mark event_error WITHOUT marking finalized so sync_transfer still synchronizes io_stream (#8)!
            op.event_error = true;
            op.ok = false;
            return 2;
        }
        finalize_op(op);
        return op.ok ? 1 : 2;
    }

    bool sync_transfer(uint64_t op_id) {
        auto it = pending_ops.find(op_id);
        if (it == pending_ops.end()) throw std::runtime_error("unknown KV transfer op_id");
        PendingKvTransfer op = std::move(it->second);
        pending_ops.erase(it);
        if (op.event_error) {
            retire_staging_after_error(op.staging, true);
            return false;
        }
        if (!op.finalized) {
            cudaError_t rc = cudaEventSynchronize(op.staging.done_event);
            if (rc != cudaSuccess) {
                (void)cudaGetLastError();
                retire_staging_after_error(op.staging, true);
                return false;
            }
            finalize_op(op);
        }
        if (op.staging.done_event) free_stagings.push_back(std::move(op.staging));
        return op.ok;
    }

private:
    // CTAs process different pairs concurrently. Fan-out is safe; writes must
    // be unique and disjoint from reads within the same address space.
    static void validate_destinations(const uint32_t* dst, size_t count, const uint32_t* src = nullptr) {
        if (count > INT32_MAX) throw std::runtime_error("KV transfer count exceeds int32 range");
        if (count <= 1) return;
        if (!src && std::adjacent_find(dst, dst + count, std::greater_equal<uint32_t>()) == dst + count) return;
        std::vector<uint32_t> writes;
        writes.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            if (!src || src[i] != dst[i]) writes.push_back(dst[i]);
        }
        std::sort(writes.begin(), writes.end());
        if (std::adjacent_find(writes.begin(), writes.end()) != writes.end()) {
            throw std::runtime_error("duplicate KV transfer destination");
        }
        if (src) {
            for (size_t i = 0; i < count; ++i) {
                if (src[i] != dst[i] && std::binary_search(writes.begin(), writes.end(), src[i])) {
                    throw std::runtime_error("overlapping KV copy source and destination");
                }
            }
        }
    }

    void validate_transfer(const uint32_t* gpu_blocks, const uint32_t* host_slots, size_t count,
                           uint32_t gpu_limit, bool to_host) const {
        if (planes.empty() || capacity_pages == 0) {
            throw std::runtime_error("Strata Host L2 KV pool is not configured");
        }
        validate_destinations(to_host ? host_slots : gpu_blocks, count);
        for (size_t i = 0; i < count; ++i) {
            if (gpu_blocks[i] >= gpu_limit || host_slots[i] >= capacity_pages) {
                throw std::runtime_error(to_host ? "offload_kv_pages_async block/slot index out of range"
                                                 : "load_kv_pages_async block/slot index out of range");
            }
        }
    }

    uint64_t failed_transfer() {
        const uint64_t id = next_op_id++;
        pending_ops[id].finalized = true;
        return id;
    }

    bool acquire_staging(PendingKvTransfer& op, size_t count) {
        if (!free_stagings.empty()) {
            op.staging = std::move(free_stagings.back());
            free_stagings.pop_back();
        }
        if (op.staging.try_ensure(count)) return true;
        free_stagings.push_back(std::move(op.staging));
        return false;
    }

    template<bool ToHost>
    uint64_t submit_transfer(cudaStream_t compute_stream, PendingKvTransfer&& pending) {
        // Establish ownership before queuing DMA. Failed offloads still return a
        // consumable ticket, while load submission errors propagate immediately.
        const uint64_t id = next_op_id++;
        auto& op = pending_ops.emplace(id, std::move(pending)).first->second;
        op.to_host = ToHost;
        auto& st = op.staging;
        const size_t count = op.host_slots.size();
        bool enqueued = false;
        auto fail = [&](const char* message) -> uint64_t {
            (void)cudaGetLastError();
            retire_staging_after_error(st, enqueued);
            if constexpr (ToHost) {
                op.finalized = true;
                return id;
            } else {
                pending_ops.erase(id);
                throw std::runtime_error(message);
            }
        };

        if (cudaEventRecord(compute_dep, compute_stream) != cudaSuccess ||
            cudaStreamWaitEvent(io_stream, compute_dep, 0) != cudaSuccess) {
            return fail("failed to order KV load after compute_stream");
        }
        if constexpr (!ToHost) {
            if (cudaMemsetAsync(st.d_mismatch, 0, sizeof(uint32_t), io_stream) != cudaSuccess) {
                return fail("failed to zero KV load mismatch flag");
            }
            enqueued = true;
        }
        if (cudaMemcpyAsync(st.d_pairs, st.h_pairs, count * sizeof(PageTransferPair),
                            cudaMemcpyHostToDevice, io_stream) != cudaSuccess) {
            return fail("failed to upload KV load descriptors");
        }
        enqueued = true;
        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(max_sm_blocks, count));
        strata_kv_transfer_kernel<ToHost><<<grid, 256, 0, io_stream>>>(
            d_planes, static_cast<int>(planes.size()), st.d_pairs, static_cast<uint32_t>(count),
            st.d_hashes, ToHost ? nullptr : st.d_mismatch);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(st.h_hashes, st.d_hashes, count * sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, io_stream) != cudaSuccess ||
            (!ToHost && cudaMemcpyAsync(st.h_mismatch, st.d_mismatch, sizeof(uint32_t),
                                         cudaMemcpyDeviceToHost, io_stream) != cudaSuccess) ||
            cudaEventRecord(st.done_event, io_stream) != cudaSuccess) {
            return fail("failed to enqueue Strata KV load kernel");
        }
        return id;
    }

    void retire_staging_after_error(TransferStaging& st, bool enqueued_on_stream) {
        if (!enqueued_on_stream) {
            free_stagings.push_back(std::move(st));
            return;
        }
        if (io_stream && cudaStreamSynchronize(io_stream) == cudaSuccess) {
            free_stagings.push_back(std::move(st));
        } else {
            (void)cudaGetLastError();
            st.destroy();
        }
    }

    void finalize_op(PendingKvTransfer& op) {
        op.finalized = true;
        if (op.to_host) {
            bool all_current = true;
            for (size_t i = 0; i < op.host_slots.size(); ++i) {
                const uint32_t hs = op.host_slots[i];
                if (hs < slot_meta.size() && slot_meta[hs].generation == op.expected_generations[i]) {
                    slot_meta[hs] = HostSlotMeta{
                        true,
                        op.expected_generations[i],
                        layout_hash,
                        op.staging.h_hashes[i]
                    };
                } else {
                    all_current = false;
                }
            }
            op.ok = all_current;
        } else {
            bool valid = (*op.staging.h_mismatch == 0u);
            for (size_t i = 0; valid && i < op.host_slots.size(); ++i) {
                const uint32_t hs = op.host_slots[i];
                if (hs >= slot_meta.size() || !slot_meta[hs].valid ||
                    slot_meta[hs].generation != op.expected_generations[i] ||
                    slot_meta[hs].layout_hash != layout_hash ||
                    op.staging.h_hashes[i] != slot_meta[hs].page_hash) {
                    valid = false;
                }
            }
            op.ok = valid;
        }
    }
};

} // namespace state_io
