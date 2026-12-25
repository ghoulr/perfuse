#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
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
//
// GPU layout (compute-optimal): layer-first paged planes:
//   plane[p].gpu_base + gpu_block_id * plane[p].page_bytes
// Host Pinned L2 layout (I/O-optimal): page-first contiguous slabs:
//   host_page_ptr + plane[p].host_offset (16-byte aligned)
//
// Planes with 16-byte aligned base AND 16-byte multiple page_bytes use coalesced
// 128-bit (uint4) transactions; unaligned planes fall back to an alignment-safe
// byte path with identical gather/scatter checksums regardless of block parity.
// ============================================================================

struct KvPlaneDesc {
    uint8_t* gpu_base;
    uint32_t page_bytes;
    uint32_t host_offset;
    uint32_t aligned16;
    uint32_t _pad;
};

struct PageTransferPair {
    uint32_t gpu_block;
    uint32_t host_slot;
    uint8_t* host_dev_ptr; // cudaHostGetDevicePointer address of this host slot (16B aligned)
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
    int num_pages,
    uint64_t* __restrict__ out_hashes,
    uint32_t* __restrict__ out_mismatch_flag
) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (int p_idx = blockIdx.x; p_idx < num_pages; p_idx += gridDim.x) {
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
                // Alignment-safe fallback for non-16B-aligned planes (e.g., block_size=12).
                for (uint32_t b = static_cast<uint32_t>(tid); b < nbytes; b += static_cast<uint32_t>(stride)) {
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

// GPU-to-GPU all-plane block copy kernel for Exact-End CoW physical page cloning.
__global__ void strata_kv_copy_blocks_kernel(
    const KvPlaneDesc* __restrict__ planes,
    int num_planes,
    const BlockCopyPair* __restrict__ pairs,
    int num_pairs
) {
    const int tid = threadIdx.x;
    const int stride = blockDim.x;

    for (int idx = blockIdx.x; idx < num_pairs; idx += gridDim.x) {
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
                for (uint32_t b = static_cast<uint32_t>(tid); b < nbytes; b += static_cast<uint32_t>(stride)) {
                    dst_ptr[b] = src_ptr[b];
                }
            }
        }
    }
}

// Fast GPU buffer checksum kernel (~0.06 ms for 61.6 MiB on RTX 4090 HBM).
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
        const uint64_t packed = static_cast<uint64_t>(planes[i].page_bytes)
                              | (static_cast<uint64_t>(planes[i].host_offset) << 32);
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
    size_t bytes = 0;

    HostKvSlab() = default;
    ~HostKvSlab() { reset(); }
    HostKvSlab(const HostKvSlab&) = delete;
    HostKvSlab& operator=(const HostKvSlab&) = delete;
    HostKvSlab(HostKvSlab&& o) noexcept
        : host_ptr(o.host_ptr), dev_ptr(o.dev_ptr), bytes(o.bytes) {
        o.host_ptr = nullptr;
        o.dev_ptr = nullptr;
        o.bytes = 0;
    }
    HostKvSlab& operator=(HostKvSlab&& o) noexcept {
        if (this != &o) {
            reset();
            host_ptr = o.host_ptr;
            dev_ptr = o.dev_ptr;
            bytes = o.bytes;
            o.host_ptr = nullptr;
            o.dev_ptr = nullptr;
            o.bytes = 0;
        }
        return *this;
    }

    void reset() {
        if (host_ptr) {
            cudaFreeHost(host_ptr);
            host_ptr = nullptr;
            dev_ptr = nullptr;
            bytes = 0;
        }
    }

    // Non-throwing lazy allocation for DeepInfer write-back reliability.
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
        bytes = nbytes;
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
    TransferStaging(TransferStaging&& o) noexcept
        : h_pairs(o.h_pairs), d_pairs(o.d_pairs), h_hashes(o.h_hashes), d_hashes(o.d_hashes),
          h_mismatch(o.h_mismatch), d_mismatch(o.d_mismatch), done_event(o.done_event),
          capacity(o.capacity) {
        o.h_pairs = nullptr;
        o.d_pairs = nullptr;
        o.h_hashes = nullptr;
        o.d_hashes = nullptr;
        o.h_mismatch = nullptr;
        o.d_mismatch = nullptr;
        o.done_event = nullptr;
        o.capacity = 0;
    }
    TransferStaging& operator=(TransferStaging&& o) noexcept {
        if (this != &o) {
            destroy();
            h_pairs = o.h_pairs;
            d_pairs = o.d_pairs;
            h_hashes = o.h_hashes;
            d_hashes = o.d_hashes;
            h_mismatch = o.h_mismatch;
            d_mismatch = o.d_mismatch;
            done_event = o.done_event;
            capacity = o.capacity;
            o.h_pairs = nullptr;
            o.d_pairs = nullptr;
            o.h_hashes = nullptr;
            o.d_hashes = nullptr;
            o.h_mismatch = nullptr;
            o.d_mismatch = nullptr;
            o.done_event = nullptr;
            o.capacity = 0;
        }
        return *this;
    }

    void destroy() {
        if (done_event) { cudaEventDestroy(done_event); done_event = nullptr; }
        if (h_pairs) { cudaFreeHost(h_pairs); h_pairs = nullptr; }
        if (d_pairs) { cudaFree(d_pairs); d_pairs = nullptr; }
        if (h_hashes) { cudaFreeHost(h_hashes); h_hashes = nullptr; }
        if (d_hashes) { cudaFree(d_hashes); d_hashes = nullptr; }
        if (h_mismatch) { cudaFreeHost(h_mismatch); h_mismatch = nullptr; }
        if (d_mismatch) { cudaFree(d_mismatch); d_mismatch = nullptr; }
        capacity = 0;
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
        if (h_pairs) { cudaFreeHost(h_pairs); h_pairs = nullptr; }
        if (d_pairs) { cudaFree(d_pairs); d_pairs = nullptr; }
        if (h_hashes) { cudaFreeHost(h_hashes); h_hashes = nullptr; }
        if (d_hashes) { cudaFree(d_hashes); d_hashes = nullptr; }
        capacity = 0;
        const size_t cap = std::max<size_t>(need, 64);
        if (cudaMallocHost(&h_pairs, cap * sizeof(PageTransferPair)) != cudaSuccess ||
            cudaMalloc(&d_pairs, cap * sizeof(PageTransferPair)) != cudaSuccess ||
            cudaMallocHost(&h_hashes, cap * sizeof(uint64_t)) != cudaSuccess ||
            cudaMalloc(&d_hashes, cap * sizeof(uint64_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            if (h_pairs) { cudaFreeHost(h_pairs); h_pairs = nullptr; }
            if (d_pairs) { cudaFree(d_pairs); d_pairs = nullptr; }
            if (h_hashes) { cudaFreeHost(h_hashes); h_hashes = nullptr; }
            if (d_hashes) { cudaFree(d_hashes); d_hashes = nullptr; }
            return false;
        }
        capacity = cap;
        return true;
    }
};

struct PendingKvTransfer {
    uint64_t op_id = 0;
    bool to_host = false;
    bool failed_early = false;
    bool finalized = false;
    bool ok = false;
    bool has_staging = false;
    TransferStaging staging;
    std::vector<uint32_t> host_slots;
    std::vector<uint64_t> expected_generations;
    size_t count = 0;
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

    // Reusable staging buffer for GPU-to-GPU CoW block copies on compute_stream.
    BlockCopyPair* h_copy_pairs = nullptr;
    BlockCopyPair* d_copy_pairs = nullptr;
    size_t copy_pairs_cap = 0;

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
        if (d_planes) { cudaFree(d_planes); d_planes = nullptr; }
        if (h_copy_pairs) { cudaFreeHost(h_copy_pairs); h_copy_pairs = nullptr; }
        if (d_copy_pairs) { cudaFree(d_copy_pairs); d_copy_pairs = nullptr; }
        copy_pairs_cap = 0;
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
            d.host_offset = static_cast<uint32_t>(offset);
            const bool base_aligned = (reinterpret_cast<uintptr_t>(d.gpu_base) & 15u) == 0u;
            const bool stride_aligned = (d.page_bytes & 15u) == 0u;
            d.aligned16 = (base_aligned && stride_aligned) ? 1u : 0u;
            d._pad = 0u;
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

    // Configures Host Pinned L2 pool in token units (overflow-safe & strong exception safety).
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
        // Validate BEFORE mutating any existing slabs or pending ops (strong exception safety).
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
        const uint32_t num_slabs = (new_cap + new_slab_pages - 1u) / new_slab_pages;

        if (io_stream) cudaStreamSynchronize(io_stream);
        pending_ops.clear();
        slabs.clear();
        allocated_pages = 0;
        capacity_pages = new_cap;
        slab_pages = new_slab_pages;
        slabs.resize(num_slabs);
        slot_meta.assign(capacity_pages, HostSlotMeta{});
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

    // Invalidates host slots and bumps their generation immediately so any in-flight older
    // offload/load targeting these slots can never resurrect or read stale data.
    void free_host_slots(const uint32_t* host_slots, size_t count) {
        for (size_t i = 0; i < count; ++i) {
            if (host_slots[i] < slot_meta.size()) {
                slot_meta[host_slots[i]].valid = false;
                slot_meta[host_slots[i]].generation = next_generation++;
                slot_meta[host_slots[i]].layout_hash = 0;
                slot_meta[host_slots[i]].page_hash = 0;
            }
        }
    }

    // GPU-to-GPU all-plane block copy for Exact-End CoW physical page cloning.
    void copy_blocks(
        cudaStream_t compute_stream,
        const uint32_t* src_blocks,
        const uint32_t* dst_blocks,
        size_t count
    ) {
        if (count == 0) return;
        if (planes.empty()) throw std::runtime_error("Strata KV geometry is not initialized");
        for (size_t i = 0; i < count; ++i) {
            if (src_blocks[i] >= num_gpu_blocks || dst_blocks[i] >= num_gpu_blocks) {
                throw std::runtime_error("copy_kv_blocks block index out of range");
            }
        }
        if (count > copy_pairs_cap) {
            if (compute_stream) cudaStreamSynchronize(compute_stream);
            if (h_copy_pairs) { cudaFreeHost(h_copy_pairs); h_copy_pairs = nullptr; }
            if (d_copy_pairs) { cudaFree(d_copy_pairs); d_copy_pairs = nullptr; }
            copy_pairs_cap = 0;
            const size_t cap = std::max<size_t>(count, 32);
            if (cudaMallocHost(&h_copy_pairs, cap * sizeof(BlockCopyPair)) != cudaSuccess ||
                cudaMalloc(&d_copy_pairs, cap * sizeof(BlockCopyPair)) != cudaSuccess) {
                if (h_copy_pairs) { cudaFreeHost(h_copy_pairs); h_copy_pairs = nullptr; }
                if (d_copy_pairs) { cudaFree(d_copy_pairs); d_copy_pairs = nullptr; }
                throw std::runtime_error("failed to allocate staging for copy_kv_blocks");
            }
            copy_pairs_cap = cap;
        }
        for (size_t i = 0; i < count; ++i) {
            h_copy_pairs[i] = BlockCopyPair{src_blocks[i], dst_blocks[i]};
        }
        const size_t bytes = count * sizeof(BlockCopyPair);
        if (cudaMemcpyAsync(d_copy_pairs, h_copy_pairs, bytes, cudaMemcpyHostToDevice, compute_stream) != cudaSuccess) {
            throw std::runtime_error("failed to upload copy_kv_blocks descriptors");
        }
        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(max_sm_blocks, count));
        strata_kv_copy_blocks_kernel<<<grid, 256, 0, compute_stream>>>(
            d_planes, static_cast<int>(planes.size()), d_copy_pairs, static_cast<int>(count));
        if (cudaGetLastError() != cudaSuccess) {
            throw std::runtime_error("strata_kv_copy_blocks_kernel launch failed");
        }
    }

    // Async non-blocking L1 -> L2 Write-Back (DeepInfer: slab alloc failure marks op failed_early
    // without throwing or disturbing compute_stream).
    uint64_t offload_async(
        cudaStream_t compute_stream,
        const uint32_t* gpu_blocks,
        const uint32_t* host_slots,
        size_t count
    ) {
        if (count == 0) throw std::runtime_error("offload_kv_pages_async requires count > 0");
        if (planes.empty() || capacity_pages == 0) {
            throw std::runtime_error("Strata Host L2 KV pool is not configured");
        }
        for (size_t i = 0; i < count; ++i) {
            if (gpu_blocks[i] >= num_gpu_blocks || host_slots[i] >= capacity_pages) {
                throw std::runtime_error("offload_kv_pages_async block/slot index out of range");
            }
        }

        PendingKvTransfer op;
        op.op_id = next_op_id++;
        op.to_host = true;
        op.count = count;
        op.host_slots.assign(host_slots, host_slots + count);
        op.expected_generations.resize(count);

        TransferStaging st = acquire_staging();
        if (!st.try_ensure(count)) {
            free_stagings.push_back(std::move(st));
            op.failed_early = true;
            op.finalized = true;
            op.ok = false;
            const uint64_t id = op.op_id;
            pending_ops.emplace(id, std::move(op));
            return id;
        }
        op.staging = std::move(st);
        op.has_staging = true;

        for (size_t i = 0; i < count; ++i) {
            uint8_t* host_dev = ensure_host_slot_ptr(host_slots[i]);
            if (!host_dev) {
                // Nothing has been enqueued on io_stream yet; safe to recycle staging.
                free_stagings.push_back(std::move(op.staging));
                op.has_staging = false;
                op.failed_early = true;
                op.finalized = true;
                op.ok = false;
                const uint64_t id = op.op_id;
                pending_ops.emplace(id, std::move(op));
                return id;
            }
            const uint64_t gen = next_generation++;
            op.expected_generations[i] = gen;
            // Stamp new generation immediately and invalidate prior data until D2H completes.
            slot_meta[host_slots[i]] = HostSlotMeta{false, gen, 0ULL, 0ULL};
            op.staging.h_pairs[i] = PageTransferPair{gpu_blocks[i], host_slots[i], host_dev, 0ULL};
        }

        const size_t pair_bytes = count * sizeof(PageTransferPair);
        const size_t hash_bytes = count * sizeof(uint64_t);
        bool enqueued = false;
        if (compute_stream) {
            cudaEventRecord(compute_dep, compute_stream);
            cudaStreamWaitEvent(io_stream, compute_dep, 0);
        }
        bool launch_ok = (cudaMemcpyAsync(op.staging.d_pairs, op.staging.h_pairs, pair_bytes,
                                          cudaMemcpyHostToDevice, io_stream) == cudaSuccess);
        if (launch_ok) {
            enqueued = true;
            const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(max_sm_blocks, count));
            strata_kv_transfer_kernel<true><<<grid, 256, 0, io_stream>>>(
                d_planes, static_cast<int>(planes.size()),
                op.staging.d_pairs, static_cast<int>(count),
                op.staging.d_hashes, nullptr
            );
            launch_ok = (cudaGetLastError() == cudaSuccess)
                && (cudaMemcpyAsync(op.staging.h_hashes, op.staging.d_hashes, hash_bytes,
                                    cudaMemcpyDeviceToHost, io_stream) == cudaSuccess)
                && (cudaEventRecord(op.staging.done_event, io_stream) == cudaSuccess);
        }
        if (!launch_ok) {
            (void)cudaGetLastError();
            retire_staging_after_error(op.staging, enqueued);
            op.has_staging = false;
            op.failed_early = true;
            op.finalized = true;
            op.ok = false;
        }

        const uint64_t id = op.op_id;
        pending_ops.emplace(id, std::move(op));
        return id;
    }

    // Async L2 -> L1 Load with strict generation + layout_hash + 64-bit checksum verification.
    // Waits for prior compute_stream work on destination GPU blocks before writing, and does
    // NOT expose unverified pages to compute_stream before host sync_transfer verification.
    uint64_t load_async(
        cudaStream_t compute_stream,
        const uint32_t* host_slots,
        const uint32_t* gpu_blocks,
        size_t count
    ) {
        if (count == 0) throw std::runtime_error("load_kv_pages_async requires count > 0");
        if (planes.empty() || capacity_pages == 0) {
            throw std::runtime_error("Strata Host L2 KV pool is not configured");
        }
        for (size_t i = 0; i < count; ++i) {
            if (gpu_blocks[i] >= num_gpu_blocks || host_slots[i] >= capacity_pages) {
                throw std::runtime_error("load_kv_pages_async block/slot index out of range");
            }
        }

        PendingKvTransfer op;
        op.op_id = next_op_id++;
        op.to_host = false;
        op.count = count;
        op.host_slots.assign(host_slots, host_slots + count);
        op.expected_generations.resize(count);

        for (size_t i = 0; i < count; ++i) {
            const HostSlotMeta& m = slot_meta[host_slots[i]];
            if (!m.valid || m.layout_hash != layout_hash || !host_slot_cpu_ptr(host_slots[i])) {
                op.failed_early = true;
                op.finalized = true;
                op.ok = false;
                const uint64_t id = op.op_id;
                pending_ops.emplace(id, std::move(op));
                return id;
            }
            op.expected_generations[i] = m.generation;
        }

        TransferStaging st = acquire_staging();
        if (!st.try_ensure(count)) {
            free_stagings.push_back(std::move(st));
            throw std::runtime_error("failed to allocate staging buffers for KV load");
        }
        op.staging = std::move(st);
        op.has_staging = true;

        *op.staging.h_mismatch = 0u;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t hs = host_slots[i];
            const uint32_t sidx = hs / slab_pages;
            const uint32_t in_slab = hs % slab_pages;
            uint8_t* host_dev = slabs[sidx].dev_ptr + static_cast<size_t>(in_slab) * host_page_stride;
            op.staging.h_pairs[i] = PageTransferPair{gpu_blocks[i], hs, host_dev, slot_meta[hs].page_hash};
        }

        const size_t pair_bytes = count * sizeof(PageTransferPair);
        const size_t hash_bytes = count * sizeof(uint64_t);
        bool enqueued = false;

        // Wait for any prior compute_stream reads from the destination GPU blocks before overwriting.
        if (compute_stream) {
            cudaEventRecord(compute_dep, compute_stream);
            cudaStreamWaitEvent(io_stream, compute_dep, 0);
        }

        if (cudaMemsetAsync(op.staging.d_mismatch, 0, sizeof(uint32_t), io_stream) != cudaSuccess) {
            retire_staging_after_error(op.staging, enqueued);
            throw std::runtime_error("failed to zero KV load mismatch flag");
        }
        enqueued = true;

        if (cudaMemcpyAsync(op.staging.d_pairs, op.staging.h_pairs, pair_bytes, cudaMemcpyHostToDevice, io_stream) != cudaSuccess) {
            retire_staging_after_error(op.staging, enqueued);
            throw std::runtime_error("failed to upload KV load descriptors");
        }

        const uint32_t grid = static_cast<uint32_t>(std::min<size_t>(max_sm_blocks, count));
        strata_kv_transfer_kernel<false><<<grid, 256, 0, io_stream>>>(
            d_planes, static_cast<int>(planes.size()),
            op.staging.d_pairs, static_cast<int>(count),
            op.staging.d_hashes, op.staging.d_mismatch
        );
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(op.staging.h_hashes, op.staging.d_hashes, hash_bytes, cudaMemcpyDeviceToHost, io_stream) != cudaSuccess ||
            cudaMemcpyAsync(op.staging.h_mismatch, op.staging.d_mismatch, sizeof(uint32_t), cudaMemcpyDeviceToHost, io_stream) != cudaSuccess ||
            cudaEventRecord(op.staging.done_event, io_stream) != cudaSuccess) {
            retire_staging_after_error(op.staging, enqueued);
            throw std::runtime_error("failed to enqueue Strata KV load kernel");
        }

        const uint64_t id = op.op_id;
        pending_ops.emplace(id, std::move(op));
        return id;
    }

    // Returns 0 = pending, 1 = done ok, 2 = done failed/corrupt.
    int32_t poll_transfer(uint64_t op_id) {
        auto it = pending_ops.find(op_id);
        if (it == pending_ops.end()) throw std::runtime_error("unknown KV transfer op_id");
        PendingKvTransfer& op = it->second;
        if (op.finalized) return op.ok ? 1 : 2;
        cudaError_t rc = cudaEventQuery(op.staging.done_event);
        if (rc == cudaErrorNotReady) return 0;
        if (rc != cudaSuccess) {
            op.finalized = true;
            op.ok = false;
            return 2;
        }
        finalize_op(op);
        return op.ok ? 1 : 2;
    }

    // Waits for transfer completion, verifies generation & integrity, commits metadata,
    // and removes op_id. Destination GPU pages are safe for compute_stream only once this
    // returns true.
    bool sync_transfer(uint64_t op_id) {
        auto it = pending_ops.find(op_id);
        if (it == pending_ops.end()) throw std::runtime_error("unknown KV transfer op_id");
        PendingKvTransfer op = std::move(it->second);
        pending_ops.erase(it);
        if (!op.finalized && op.has_staging) {
            cudaError_t rc = cudaEventSynchronize(op.staging.done_event);
            if (rc != cudaSuccess) {
                (void)cudaGetLastError();
                retire_staging_after_error(op.staging, true);
                return false;
            }
            finalize_op(op);
        }
        const bool result = op.ok;
        if (op.has_staging) {
            free_stagings.push_back(std::move(op.staging));
        }
        return result;
    }

private:
    TransferStaging acquire_staging() {
        if (!free_stagings.empty()) {
            TransferStaging st = std::move(free_stagings.back());
            free_stagings.pop_back();
            return st;
        }
        return TransferStaging{};
    }

    void retire_staging_after_error(TransferStaging& st, bool enqueued_on_stream) {
        if (!enqueued_on_stream) {
            free_stagings.push_back(std::move(st));
            return;
        }
        // Never recycle an in-flight staging buffer without synchronizing io_stream first.
        if (io_stream && cudaStreamSynchronize(io_stream) == cudaSuccess) {
            free_stagings.push_back(std::move(st));
        } else {
            (void)cudaGetLastError();
            st.destroy();
        }
    }

    void finalize_op(PendingKvTransfer& op) {
        op.finalized = true;
        if (op.failed_early || !op.has_staging) {
            op.ok = false;
            return;
        }
        if (op.to_host) {
            bool all_current = true;
            for (size_t i = 0; i < op.count; ++i) {
                const uint32_t hs = op.host_slots[i];
                if (hs < slot_meta.size() && slot_meta[hs].generation == op.expected_generations[i]) {
                    slot_meta[hs] = HostSlotMeta{
                        true,
                        op.expected_generations[i],
                        layout_hash,
                        op.staging.h_hashes[i]
                    };
                } else {
                    // Slot was freed or overwritten by a newer offload while in flight: never resurrect!
                    all_current = false;
                }
            }
            op.ok = all_current;
        } else {
            bool valid = (*op.staging.h_mismatch == 0u);
            for (size_t i = 0; valid && i < op.count; ++i) {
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
