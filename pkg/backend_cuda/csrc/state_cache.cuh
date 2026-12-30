#pragma once

#include "kv_transfer.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <memory>
#include <new>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace state_io {

// C ABI transfer status codes (match core.TransferStatus in Blood).
constexpr int32_t CKPT_STATUS_PENDING    = 0;
constexpr int32_t CKPT_STATUS_READY_GPU  = 1;
constexpr int32_t CKPT_STATUS_READY_HOST = 2;
constexpr int32_t CKPT_STATUS_FAILED     = 3;

struct CheckpointLayout {
    size_t gdn_rec_bytes = 0;
    size_t gdn_conv_bytes = 0;
    int num_gdn_layers = 0;
    size_t ple_conv_bytes = 0;
    size_t qsa_raw_k_bytes = 0;
    int num_full_layers = 0;
    size_t mtp_carry_bytes = 0;
    size_t mtp_qsa_raw_k_bytes = 0;
    size_t draft_mask_bytes = 0;
    size_t draft_scores_bytes = 0;
    size_t draft_active_bytes = 0;
    size_t penalty_prompt_seen_bytes = 0;
    size_t total_bytes = 0;
    uint64_t layout_hash = 0;

    static size_t align16(size_t n) { return (n + 15u) & ~static_cast<size_t>(15u); }

    void finalize() {
        size_t off = 0;
        for (int g = 0; g < num_gdn_layers; ++g) {
            off += align16(gdn_rec_bytes);
            off += align16(gdn_conv_bytes);
        }
        if (ple_conv_bytes) off += align16(ple_conv_bytes);
        for (int f = 0; f < num_full_layers; ++f) {
            if (qsa_raw_k_bytes) off += align16(qsa_raw_k_bytes);
        }
        if (mtp_carry_bytes) off += align16(mtp_carry_bytes);
        if (mtp_qsa_raw_k_bytes) off += align16(mtp_qsa_raw_k_bytes);
        if (draft_mask_bytes) {
            off += align16(draft_mask_bytes);
            off += align16(draft_scores_bytes);
            off += align16(draft_active_bytes);
        }
        if (penalty_prompt_seen_bytes) off += align16(penalty_prompt_seen_bytes);
        total_bytes = off;
        uint64_t h = splitmix64(static_cast<uint64_t>(total_bytes) ^ (static_cast<uint64_t>(num_gdn_layers) << 40));
        h ^= splitmix64(gdn_rec_bytes ^ (gdn_conv_bytes << 24));
        h ^= splitmix64(ple_conv_bytes ^ (qsa_raw_k_bytes << 16) ^ (static_cast<uint64_t>(num_full_layers) << 48));
        h ^= splitmix64(mtp_carry_bytes ^ (mtp_qsa_raw_k_bytes << 20) ^ (draft_mask_bytes << 40));
        h ^= splitmix64(penalty_prompt_seen_bytes ^ 0x9E3779B97F4A7C15ULL);
        layout_hash = h;
    }
};

struct HostBufferDeleter {
    bool registered = false;

    void operator()(void* ptr) const noexcept {
        if (registered) {
            cudaHostUnregister(ptr);
            std::free(ptr);
        } else {
            cudaFreeHost(ptr);
        }
    }
};

using HostBuffer = std::unique_ptr<void, HostBufferDeleter>;

struct HostFreeDeleter {
    void operator()(void* ptr) const noexcept { std::free(ptr); }
};

using UnpinnedHostBuf = std::unique_ptr<void, HostFreeDeleter>;

#ifdef __linux__
inline UnpinnedHostBuf alloc_aligned_host_pages(size_t bytes, size_t* out_alloc_bytes = nullptr) noexcept {
    const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || bytes < static_cast<size_t>(page) ||
        bytes > SIZE_MAX - static_cast<size_t>(page - 1)) {
        return nullptr;
    }
    const size_t align = static_cast<size_t>(page);
    const size_t alloc_bytes = (bytes + align - 1) / align * align;
    void* raw = nullptr;
    if (posix_memalign(&raw, align, alloc_bytes) != 0 || !raw) return nullptr;
    if (out_alloc_bytes) *out_alloc_bytes = alloc_bytes;
    return UnpinnedHostBuf(raw);
}

#ifdef MADV_POPULATE_WRITE
constexpr size_t HOST_PRETOUCH_MIN_BYTES = 4ULL * 1024 * 1024;

inline UnpinnedHostBuf pretouch_host_pages(size_t bytes) noexcept {
    size_t alloc_bytes = 0;
    UnpinnedHostBuf buf = alloc_aligned_host_pages(bytes, &alloc_bytes);
    if (!buf || madvise(buf.get(), alloc_bytes, MADV_POPULATE_WRITE) != 0) return nullptr;
    return buf;
}
#endif
#endif

inline HostBuffer allocate_host_buffer(size_t bytes, UnpinnedHostBuf preallocated = nullptr) {
#ifdef __linux__
    // Register page-aligned storage lazily. First-use cudaHostAlloc for large
    // recurrent states can stall the scheduler longer than the transfer.
    if (!preallocated) preallocated = alloc_aligned_host_pages(bytes);
    if (preallocated) {
        if (cudaHostRegister(preallocated.get(), bytes, cudaHostRegisterDefault) == cudaSuccess) {
            return HostBuffer(preallocated.release(), HostBufferDeleter{true});
        }
        (void)cudaGetLastError();
    }
#endif
    preallocated.reset();
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return HostBuffer(ptr);
}

struct CheckpointChecksum {
    uint64_t* device = nullptr;
    uint64_t* host = nullptr;

    CheckpointChecksum() = default;
    CheckpointChecksum(const CheckpointChecksum&) = delete;
    CheckpointChecksum& operator=(const CheckpointChecksum&) = delete;
    ~CheckpointChecksum() {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
    }
};

struct CheckpointEntry {
    enum class State { OnGpu, Offloading, OnHost, Loading, Failed };

    uint64_t id = 0;
    uint32_t prefix_len = 0;
    uint64_t layout_hash = 0;
    uint64_t saved_checksum = 0;
    bool checksum_valid = false;

    // Small host metadata for Exact-End restoration & PLE Bounded Replay validation.
    bool has_vision = false;
    bool carry_valid = false;
    bool draft_head_ready = false;
    uint32_t mtp_progress_len = 0;
    uint32_t mtp_progress_anchor = 0;
    uint32_t mtp_progress_period = 0;
    std::vector<int64_t> ple_hist;

    State state = State::OnGpu;
    void* gpu_buf = nullptr;
    HostBuffer host_buf;
    std::unique_ptr<CheckpointChecksum> checksum;
    cudaEvent_t save_done = nullptr;
    cudaEvent_t last_use_done = nullptr;
    bool has_last_use = false;
    cudaEvent_t io_done = nullptr;

    CheckpointEntry() = default;
    ~CheckpointEntry() { destroy_events(); }
    CheckpointEntry(const CheckpointEntry&) = delete;
    CheckpointEntry& operator=(const CheckpointEntry&) = delete;
    CheckpointEntry(CheckpointEntry&& o) noexcept
        : id(o.id), prefix_len(o.prefix_len), layout_hash(o.layout_hash),
          saved_checksum(o.saved_checksum),
          checksum_valid(o.checksum_valid), has_vision(o.has_vision),
          carry_valid(o.carry_valid), draft_head_ready(o.draft_head_ready),
          mtp_progress_len(o.mtp_progress_len), mtp_progress_anchor(o.mtp_progress_anchor),
          mtp_progress_period(o.mtp_progress_period), ple_hist(std::move(o.ple_hist)),
          state(o.state), gpu_buf(o.gpu_buf), host_buf(std::move(o.host_buf)),
          checksum(std::move(o.checksum)),
          save_done(o.save_done), last_use_done(o.last_use_done),
          has_last_use(o.has_last_use), io_done(o.io_done) {
        o.gpu_buf = nullptr;
        o.save_done = nullptr;
        o.last_use_done = nullptr;
        o.has_last_use = false;
        o.io_done = nullptr;
    }

    void destroy_events() {
        if (save_done) { cudaEventDestroy(save_done); save_done = nullptr; }
        if (last_use_done) { cudaEventDestroy(last_use_done); last_use_done = nullptr; }
        has_last_use = false;
        if (io_done) { cudaEventDestroy(io_done); io_done = nullptr; }
    }

    void ensure_sync_objects() {
        constexpr unsigned flags = cudaEventDisableTiming | cudaEventBlockingSync;
        if (!save_done && cudaEventCreateWithFlags(&save_done, flags) != cudaSuccess) {
            throw std::runtime_error("failed to create checkpoint save_done event");
        }
        if (!last_use_done && cudaEventCreateWithFlags(&last_use_done, flags) != cudaSuccess) {
            throw std::runtime_error("failed to create checkpoint last_use_done event");
        }
        if (!io_done && cudaEventCreateWithFlags(&io_done, flags) != cudaSuccess) {
            throw std::runtime_error("failed to create checkpoint io_done event");
        }
    }

    void record_restore_use(cudaStream_t compute_stream) {
        if (cudaEventRecord(last_use_done, compute_stream) != cudaSuccess) {
            throw std::runtime_error("failed to record checkpoint last_use_done event");
        }
        has_last_use = true;
    }
};

// Multi-checkpoint L1 (GPU) + L2 (Host Pinned) pool supporting Exact-End save/restore,
// async non-blocking Write-Back offload, checksum-verified reload, and real VRAM trimming.
class CheckpointPool {
public:
    CheckpointLayout layout{};
    uint32_t max_gpu_checkpoints = 4;
    uint32_t max_host_checkpoints = 16;
    uint32_t gpu_used = 0;
    uint32_t host_used = 0;

    uint64_t next_id = 1;
    std::unordered_map<uint64_t, CheckpointEntry> entries;

    std::vector<void*> free_gpu_buffers;
    std::vector<HostBuffer> free_host_buffers;
    std::vector<std::unique_ptr<CheckpointChecksum>> free_checksums;
    std::future<UnpinnedHostBuf> next_host_buf;

    cudaStream_t io_stream = nullptr;
    bool owns_io_stream = false;

    CheckpointPool() = default;
    ~CheckpointPool() { destroy(); }
    CheckpointPool(const CheckpointPool&) = delete;
    CheckpointPool& operator=(const CheckpointPool&) = delete;

    size_t allocated_host_buffers() const noexcept {
        return static_cast<size_t>(host_used) + free_host_buffers.size();
    }

    void destroy() {
        next_host_buf = {};
        if (io_stream) cudaStreamSynchronize(io_stream);
        for (auto& kv : entries) {
            if (kv.second.has_last_use && kv.second.last_use_done) {
                (void)cudaEventSynchronize(kv.second.last_use_done);
            }
            if (kv.second.gpu_buf) { cudaFree(kv.second.gpu_buf); kv.second.gpu_buf = nullptr; }
        }
        entries.clear();
        for (void* p : free_gpu_buffers) cudaFree(p);
        free_gpu_buffers.clear();
        free_host_buffers.clear();
        free_checksums.clear();
        gpu_used = 0;
        host_used = 0;
        if (owns_io_stream && io_stream) {
            cudaStreamDestroy(io_stream);
        }
        io_stream = nullptr;
        owns_io_stream = false;
    }

    void init(const CheckpointLayout& lay, cudaStream_t shared_io_stream = nullptr) {
        destroy();
        layout = lay;
        if (shared_io_stream) {
            io_stream = shared_io_stream;
            owns_io_stream = false;
        } else {
            int low_prio = 0, high_prio = 0;
            cudaDeviceGetStreamPriorityRange(&low_prio, &high_prio);
            if (cudaStreamCreateWithPriority(&io_stream, cudaStreamNonBlocking, low_prio) != cudaSuccess) {
                throw std::runtime_error("failed to create checkpoint io_stream");
            }
            owns_io_stream = true;
        }
    }

    void configure_limits(uint32_t max_gpu, uint32_t max_host) {
        const uint32_t prev_max_host = max_host_checkpoints;
        max_gpu_checkpoints = max_gpu;
        max_host_checkpoints = max_host;
        trim_gpu_pool(max_gpu_checkpoints);
        if (max_host_checkpoints < prev_max_host ||
            allocated_host_buffers() + 1 > static_cast<size_t>(max_host_checkpoints)) {
            next_host_buf = {};
        }
        while (!free_host_buffers.empty() &&
               allocated_host_buffers() > static_cast<size_t>(max_host_checkpoints)) {
            free_host_buffers.pop_back();
        }
    }

    // Truly returns pooled GPU checkpoint buffers to the CUDA driver so VRAM budget ledger
    // evictions for vision or other consumers actually reclaim physical device memory.
    size_t trim_gpu_pool(uint32_t keep_free = 0) {
        size_t freed_bytes = 0;
        while (free_gpu_buffers.size() > keep_free) {
            cudaFree(free_gpu_buffers.back());
            free_gpu_buffers.pop_back();
            freed_bytes += layout.total_bytes;
        }
        return freed_bytes;
    }

    // Allocates a GPU L1 checkpoint buffer from the pool (or cudaMalloc + async zero-init on zero_stream).
    void* acquire_gpu_buffer(cudaStream_t zero_stream) {
        if (layout.total_bytes == 0) {
            throw std::runtime_error("checkpoint layout is empty");
        }
        if (gpu_used >= max_gpu_checkpoints) {
            throw std::runtime_error("GPU L1 checkpoint slot budget exhausted");
        }
        void* ptr = nullptr;
        if (!free_gpu_buffers.empty()) {
            ptr = free_gpu_buffers.back();
            free_gpu_buffers.pop_back();
        } else {
            const size_t need = std::min<size_t>(max_gpu_checkpoints, static_cast<size_t>(gpu_used) + 1);
            if (free_gpu_buffers.capacity() < need) {
                free_gpu_buffers.reserve(need);
            }
            cudaError_t rc = cudaMalloc(&ptr, layout.total_bytes);
            if (rc != cudaSuccess) {
                (void)cudaGetLastError();
                throw std::runtime_error(std::string("failed to allocate GPU checkpoint slot: ") +
                                         cudaGetErrorString(rc));
            }
            // Zero-initialize fresh buffer on the consumer stream so alignment gaps never
            // contain stale VRAM bytes and remain ordered before subsequent async copies.
            rc = cudaMemsetAsync(ptr, 0, layout.total_bytes, zero_stream);
            if (rc != cudaSuccess) {
                (void)cudaGetLastError();
                cudaFree(ptr);
                throw std::runtime_error("failed to zero fresh GPU checkpoint buffer");
            }
        }
        ++gpu_used;
        return ptr;
    }

    void release_gpu_buffer(void*& ptr) noexcept {
        if (!ptr) return;
        if (gpu_used > 0) --gpu_used;
        if (free_gpu_buffers.size() < max_gpu_checkpoints &&
            free_gpu_buffers.size() < free_gpu_buffers.capacity()) {
            free_gpu_buffers.push_back(ptr);
        } else {
            cudaFree(ptr);
        }
        ptr = nullptr;
    }

    HostBuffer try_acquire_host_buffer() {
        if (layout.total_bytes == 0 || host_used >= max_host_checkpoints) {
            return nullptr;
        }
        if (!free_host_buffers.empty()) {
            HostBuffer ptr = std::move(free_host_buffers.back());
            free_host_buffers.pop_back();
            ++host_used;
            return ptr;
        }
        const size_t need = std::min<size_t>(max_host_checkpoints, static_cast<size_t>(host_used) + 1);
        if (free_host_buffers.capacity() < need) {
            try {
                free_host_buffers.reserve(need);
            } catch (...) {
                return nullptr;
            }
        }
        UnpinnedHostBuf pretouched;
        if (next_host_buf.valid() &&
            (next_host_buf.wait_for(std::chrono::seconds(0)) == std::future_status::ready ||
             allocated_host_buffers() + 1 >= static_cast<size_t>(max_host_checkpoints))) {
            pretouched = next_host_buf.get();
        }
        HostBuffer ptr = allocate_host_buffer(layout.total_bytes, std::move(pretouched));
        if (!ptr) return nullptr;
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        // Launch one-shot CPU first-touch only when >=2 free budget slots remain after this buffer.
        if (ptr.get_deleter().registered && !next_host_buf.valid() &&
            layout.total_bytes >= HOST_PRETOUCH_MIN_BYTES &&
            allocated_host_buffers() + 3 <= static_cast<size_t>(max_host_checkpoints)) {
            try {
                next_host_buf = std::async(std::launch::async, pretouch_host_pages, layout.total_bytes);
            } catch (const std::system_error& e) {
                if (e.code() != std::errc::resource_unavailable_try_again &&
                    e.code() != std::errc::not_enough_memory) {
                    throw;
                }
            } catch (const std::bad_alloc&) {
            }
        }
#endif
        ++host_used;
        return ptr;
    }

    void release_host_buffer(HostBuffer& ptr) noexcept {
        if (!ptr) return;
        if (host_used > 0) --host_used;
        if (allocated_host_buffers() < static_cast<size_t>(max_host_checkpoints) &&
            free_host_buffers.size() < free_host_buffers.capacity()) {
            free_host_buffers.push_back(std::move(ptr));
        } else {
            ptr.reset();
        }
    }

    // Establishes map ownership before borrowing a GPU slot so allocation or CUDA failures
    // roll back cleanly without leaking device memory or slot budget.
    template <typename PopulateFn>
    uint64_t save_gpu_entry(cudaStream_t stream, CheckpointEntry&& proto, PopulateFn&& populate) {
        const uint64_t id = next_id;
        proto.id = id;
        proto.layout_hash = layout.layout_hash;
        auto [it, inserted] = entries.emplace(id, std::move(proto));
        if (!inserted) {
            throw std::runtime_error("duplicate checkpoint id");
        }
        ++next_id;
        CheckpointEntry& entry = it->second;
        try {
            entry.ensure_sync_objects();
            entry.checksum = acquire_checksum();
            entry.gpu_buf = acquire_gpu_buffer(stream);
            populate(entry);
            enqueue_checksum(entry.gpu_buf, layout.total_bytes,
                             entry.checksum->device, entry.checksum->host, stream);
            if (cudaEventRecord(entry.save_done, stream) != cudaSuccess) {
                throw std::runtime_error("record checkpoint save_done failed");
            }
        } catch (...) {
            if (entry.gpu_buf && stream) (void)cudaStreamSynchronize(stream);
            release_gpu_buffer(entry.gpu_buf);
            entries.erase(it);
            throw;
        }
        return id;
    }

    static void enqueue_checksum(
        const void* dev_ptr,
        size_t nbytes,
        uint64_t* d_out,
        uint64_t* h_out,
        cudaStream_t stream
    ) {
        if (cudaMemsetAsync(d_out, 0, sizeof(uint64_t), stream) != cudaSuccess) {
            throw std::runtime_error("zero checkpoint checksum failed");
        }
        buffer_checksum_kernel<<<32, 256, 0, stream>>>(
            static_cast<const uint8_t*>(dev_ptr), nbytes, d_out);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_out, d_out, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            throw std::runtime_error("enqueue checkpoint checksum failed");
        }
    }

    // Begins async D2H Write-Back on `io_stream`. Waits for BOTH `save_done` and any
    // in-flight `last_use_done` (from async restore) before allowing `gpu_buf` release.
    bool offload_async(uint64_t ckpt_id) {
        auto it = entries.find(ckpt_id);
        if (it == entries.end()) throw std::runtime_error("unknown checkpoint id for offload");
        CheckpointEntry& e = it->second;
        if (e.state == CheckpointEntry::State::OnHost) return true;
        if (e.state == CheckpointEntry::State::Offloading) return true;
        if (e.state != CheckpointEntry::State::OnGpu || !e.gpu_buf) {
            throw std::runtime_error("checkpoint is not resident on GPU for offload");
        }
        auto hbuf = try_acquire_host_buffer();
        if (!hbuf) {
            return false; // DeepInfer: drop write-back gracefully without disturbing online inference.
        }
        e.host_buf = std::move(hbuf);
        e.state = CheckpointEntry::State::Offloading;

        bool enqueued = false;
        bool ok = (cudaStreamWaitEvent(io_stream, e.save_done, 0) == cudaSuccess);
        if (ok && e.has_last_use) {
            ok = (cudaStreamWaitEvent(io_stream, e.last_use_done, 0) == cudaSuccess);
        }
        if (ok) {
            ok = (cudaMemcpyAsync(e.host_buf.get(), e.gpu_buf, layout.total_bytes,
                                  cudaMemcpyDeviceToHost, io_stream) == cudaSuccess);
            if (ok) enqueued = true;
        }
        if (ok) {
            ok = (cudaEventRecord(e.io_done, io_stream) == cudaSuccess);
        }
        if (!ok) {
            (void)cudaGetLastError();
            if (enqueued) (void)cudaStreamSynchronize(io_stream);
            release_host_buffer(e.host_buf);
            e.state = CheckpointEntry::State::OnGpu;
            return false;
        }
        return true;
    }

    // Begins async H2D reload from Host Pinned L2 to a GPU L1 slot with checksum verification.
    void load_async(uint64_t ckpt_id) {
        auto it = entries.find(ckpt_id);
        if (it == entries.end()) throw std::runtime_error("unknown checkpoint id for load");
        CheckpointEntry& e = it->second;
        if (e.state == CheckpointEntry::State::OnGpu) return;
        if (e.state == CheckpointEntry::State::Loading) return;
        if (e.state == CheckpointEntry::State::Offloading) {
            (void)sync_checkpoint(ckpt_id);
        }
        if (e.state != CheckpointEntry::State::OnHost || !e.host_buf) {
            throw std::runtime_error("checkpoint is not resident on Host for load");
        }
        if (e.layout_hash != layout.layout_hash || !e.checksum_valid) {
            e.state = CheckpointEntry::State::Failed;
            throw std::runtime_error("checkpoint metadata or layout version mismatch on load");
        }
        e.gpu_buf = acquire_gpu_buffer(io_stream);
        e.state = CheckpointEntry::State::Loading;

        try {
            if (cudaMemcpyAsync(e.gpu_buf, e.host_buf.get(), layout.total_bytes,
                                cudaMemcpyHostToDevice, io_stream) != cudaSuccess) {
                throw std::runtime_error("failed to enqueue checkpoint H2D copy");
            }
            enqueue_checksum(e.gpu_buf, layout.total_bytes, e.checksum->device, e.checksum->host, io_stream);
            if (cudaEventRecord(e.io_done, io_stream) != cudaSuccess) {
                throw std::runtime_error("failed to record checkpoint load event");
            }
        } catch (...) {
            // Sync io_stream before releasing a gpu_buf that may have a fresh async memset or
            // H2D copy in flight, and mark entry Failed so stale io_done events cannot succeed.
            if (io_stream) (void)cudaStreamSynchronize(io_stream);
            release_gpu_buffer(e.gpu_buf);
            e.state = CheckpointEntry::State::Failed;
            throw;
        }
    }

    int32_t poll_checkpoint(uint64_t ckpt_id) {
        return advance_checkpoint(ckpt_id, false);
    }

    int32_t sync_checkpoint(uint64_t ckpt_id) {
        return advance_checkpoint(ckpt_id, true);
    }

    void free_checkpoint(uint64_t ckpt_id) {
        auto it = entries.find(ckpt_id);
        if (it == entries.end()) return;
        CheckpointEntry& e = it->second;
        bool ready = true;
        if (e.state == CheckpointEntry::State::Offloading ||
            e.state == CheckpointEntry::State::Loading) {
            ready = cudaEventSynchronize(e.io_done) == cudaSuccess;
        } else if (e.state == CheckpointEntry::State::OnGpu && e.save_done) {
            ready = cudaEventSynchronize(e.save_done) == cudaSuccess;
        }
        if (e.has_last_use && e.last_use_done) {
            ready = cudaEventSynchronize(e.last_use_done) == cudaSuccess && ready;
            e.has_last_use = false;
        }
        release_gpu_buffer(e.gpu_buf);
        release_host_buffer(e.host_buf);
        // Freeing even a single checksum word can synchronize unrelated GPU work.
        if (ready && e.state != CheckpointEntry::State::Failed) {
            free_checksums.push_back(std::move(e.checksum));
        }
        entries.erase(it);
    }

    uint8_t* host_buffer_ptr(uint64_t ckpt_id) {
        auto it = entries.find(ckpt_id);
        if (it == entries.end()) return nullptr;
        return static_cast<uint8_t*>(it->second.host_buf.get());
    }

private:
    std::unique_ptr<CheckpointChecksum> acquire_checksum() {
        if (!free_checksums.empty()) {
            auto buf = std::move(free_checksums.back());
            free_checksums.pop_back();
            return buf;
        }
        // Reserve before submission so checkpoint retirement cannot allocate.
        free_checksums.reserve(entries.size());
        auto buf = std::make_unique<CheckpointChecksum>();
        if (cudaMalloc(&buf->device, sizeof(uint64_t)) != cudaSuccess) {
            throw std::runtime_error("failed to allocate checkpoint d_checksum");
        }
        if (cudaMallocHost(&buf->host, sizeof(uint64_t)) != cudaSuccess) {
            throw std::runtime_error("failed to allocate checkpoint h_checksum");
        }
        return buf;
    }

    int32_t advance_checkpoint(uint64_t ckpt_id, bool wait) {
        auto it = entries.find(ckpt_id);
        if (it == entries.end()) throw std::runtime_error("unknown checkpoint id");
        CheckpointEntry& e = it->second;
        auto check_event = [&](cudaEvent_t ev) -> cudaError_t {
            return wait ? cudaEventSynchronize(ev) : cudaEventQuery(ev);
        };
        if (e.state == CheckpointEntry::State::OnGpu) {
            if (!e.checksum_valid) {
                const cudaError_t rc = check_event(e.save_done);
                if (!wait && rc == cudaErrorNotReady) return CKPT_STATUS_PENDING;
                if (rc != cudaSuccess) {
                    (void)cudaGetLastError();
                    fail_entry(e);
                    return CKPT_STATUS_FAILED;
                }
                e.saved_checksum = *e.checksum->host;
                e.checksum_valid = true;
            }
            return CKPT_STATUS_READY_GPU;
        }
        if (e.state == CheckpointEntry::State::OnHost) return CKPT_STATUS_READY_HOST;
        if (e.state == CheckpointEntry::State::Failed) return CKPT_STATUS_FAILED;

        const cudaError_t rc = check_event(e.io_done);
        if (!wait && rc == cudaErrorNotReady) return CKPT_STATUS_PENDING;
        if (rc != cudaSuccess) {
            (void)cudaGetLastError();
            fail_entry(e);
            return CKPT_STATUS_FAILED;
        }
        complete_io(e);
        return status_of(e);
    }

    static int32_t status_of(const CheckpointEntry& e) {
        switch (e.state) {
            case CheckpointEntry::State::OnGpu: return CKPT_STATUS_READY_GPU;
            case CheckpointEntry::State::OnHost: return CKPT_STATUS_READY_HOST;
            case CheckpointEntry::State::Offloading:
            case CheckpointEntry::State::Loading: return CKPT_STATUS_PENDING;
            case CheckpointEntry::State::Failed: return CKPT_STATUS_FAILED;
        }
        return CKPT_STATUS_FAILED;
    }

    void fail_entry(CheckpointEntry& e) {
        // Always synchronize streams that may still be accessing gpu_buf or host_buf before release (#8).
        if (io_stream && (e.state == CheckpointEntry::State::Offloading ||
                          e.state == CheckpointEntry::State::Loading)) {
            (void)cudaStreamSynchronize(io_stream);
        }
        if (e.save_done && !e.checksum_valid) {
            (void)cudaEventSynchronize(e.save_done);
        }
        if (e.has_last_use && e.last_use_done) {
            (void)cudaEventSynchronize(e.last_use_done);
            e.has_last_use = false;
        }
        release_gpu_buffer(e.gpu_buf);
        release_host_buffer(e.host_buf);
        e.state = CheckpointEntry::State::Failed;
    }

    void complete_io(CheckpointEntry& e) {
        if (e.state == CheckpointEntry::State::Offloading) {
            if (!e.checksum_valid) {
                e.saved_checksum = *e.checksum->host;
                e.checksum_valid = true;
            }
            e.has_last_use = false;
            release_gpu_buffer(e.gpu_buf);
            e.state = CheckpointEntry::State::OnHost;
        } else if (e.state == CheckpointEntry::State::Loading) {
            const uint64_t got = *e.checksum->host;
            if (!e.checksum_valid || got != e.saved_checksum || e.layout_hash != layout.layout_hash) {
                release_gpu_buffer(e.gpu_buf);
                release_host_buffer(e.host_buf);
                e.state = CheckpointEntry::State::Failed;
            } else {
                release_host_buffer(e.host_buf);
                e.has_last_use = false;
                e.state = CheckpointEntry::State::OnGpu;
            }
        }
    }
};

} // namespace state_io
