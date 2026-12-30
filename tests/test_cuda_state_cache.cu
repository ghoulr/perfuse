/*
Verification & benchmark suite for Milestone J3:
  - Strata GPU-Assisted KV I/O (FP16 & INT4 KV + QSA pooled K + QSA MRoPE pos + MTP KV)
  - DeepInfer integrity verification (per-page & per-checkpoint 64-bit checksums, corruption rejection)
  - Multi-checkpoint L1 (GPU) + L2 (Host Pinned) pool & lazy host slab allocation
  - Optional end-to-end 3.0 bpw Qwen4-35B-A3B zero-offload test (--model <dir>):
      * A -> B -> A multi-prefix switch with non-aligned Exact-End (103 tokens) & block remapping
      * 31K (31,272 tokens) INT4 KV + 61.6 MiB Checkpoint PCIe offload/reload bandwidth & token-exactness

Build & run:
  cmake --build pkg/backend_cuda/csrc/build --target check_state_cache
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_state_cache [--model "$MODEL"]
*/

#include "kv_transfer.cuh"
#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"
#include "qwen4_kv.cuh"
#include "state_cache.cuh"
#include "tiered_slot_cache.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using perfuse_test::check_cuda;
using perfuse_test::last_api_error;
using perfuse_test::require;
using perfuse_test::require_api;

__global__ void busy_wait_cycles_kernel(uint64_t cycles, uint64_t* sink) {
    const uint64_t start = clock64();
    while (clock64() - start < cycles) {}
    if (threadIdx.x == 0 && blockIdx.x == 0) *sink = clock64();
}

struct DevMem {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevMem() = default;
    ~DevMem() { reset(); }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    DevMem(DevMem&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    void reset() { if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; } }
    void alloc(size_t n) { reset(); if (n) { check_cuda(cudaMalloc(&ptr, n), "cudaMalloc"); bytes = n; } }
};

// ============================================================================
// Test 1: Strata Gather/Scatter Bit-Exactness (INT4 + QSA + Vision Pos + MTP)
// ============================================================================

void run_strata_kv_roundtrip(bool use_int4, bool with_vision_pos, bool with_mtp) {
    const uint32_t num_full_layers = 2;
    const uint32_t num_kv_heads = 2;
    const uint32_t block_size = 16;
    const uint32_t head_dim = 256;
    const uint32_t cr = 4;
    const uint32_t idx_dk = 128;
    const uint32_t num_blocks = 32;

    const uint32_t kv_page_bytes = static_cast<uint32_t>(
        qwen4_kv::kv_layer_bytes(1u, num_kv_heads, block_size, head_dim, use_int4));
    const uint32_t qsa_data_bytes = sparse_index::SparseIndexStore::data_page_bytes(block_size / cr, idx_dk);
    const uint32_t qsa_scale_bytes = sparse_index::SparseIndexStore::scales_page_bytes(block_size / cr);
    const uint32_t pos_page_bytes = (block_size / cr) * static_cast<uint32_t>(sizeof(qwen4_kv::QsaRopePos));

    std::vector<DevMem> buffers;
    std::vector<std::pair<void*, uint32_t>> plane_specs;
    auto add_plane = [&](uint32_t page_bytes) {
        DevMem m;
        m.alloc(static_cast<size_t>(num_blocks) * page_bytes);
        plane_specs.emplace_back(m.ptr, page_bytes);
        buffers.push_back(std::move(m));
    };

    for (uint32_t i = 0; i < num_full_layers; ++i) add_plane(kv_page_bytes); // K
    for (uint32_t i = 0; i < num_full_layers; ++i) add_plane(kv_page_bytes); // V
    for (uint32_t i = 0; i < num_full_layers; ++i) {
        add_plane(qsa_data_bytes);  // QSA pooled K int8 data
        add_plane(qsa_scale_bytes); // QSA pooled K FP16 scales
    }
    if (with_vision_pos) add_plane(pos_page_bytes); // QSA MRoPE pos
    if (with_mtp) {
        add_plane(kv_page_bytes);   // MTP K
        add_plane(kv_page_bytes);   // MTP V
        add_plane(qsa_data_bytes);  // MTP QSA pooled K int8 data
        add_plane(qsa_scale_bytes); // MTP QSA pooled K FP16 scales
    }

    // Fill first 12 GPU blocks with deterministic pseudo-random bytes and keep host copies.
    std::mt19937_64 rng(use_int4 ? 0x4444ULL : 0x1616ULL);
    const uint32_t test_pages = 12;
    std::vector<std::vector<uint8_t>> host_planes(plane_specs.size());
    for (size_t pl = 0; pl < plane_specs.size(); ++pl) {
        const size_t active = static_cast<size_t>(test_pages) * plane_specs[pl].second;
        host_planes[pl].resize(active, 0);
        for (size_t i = 0; i < active; i += 8) {
            uint64_t v = rng();
            std::memcpy(host_planes[pl].data() + i, &v, std::min<size_t>(8, active - i));
        }
        check_cuda(cudaMemcpy(plane_specs[pl].first, host_planes[pl].data(), active, cudaMemcpyHostToDevice),
                   "upload synthetic KV plane");
    }

    state_io::StrataKvPool pool;
    pool.init_geometry(plane_specs, num_blocks, block_size);
    // Configure 4M tokens = 262,144 pages to verify lazy slab allocation.
    pool.configure_host_tokens(4ULL * 1024 * 1024);
    require(pool.capacity_pages == 262144u, "4M tokens must map to 262144 pages");
    require(pool.allocated_pages == 0u, "host slabs must be lazily allocated");

    // Gather non-contiguous GPU pages [0..11] into arbitrary Host slots (spanning two slabs!).
    std::vector<uint32_t> src_gpu(test_pages);
    std::vector<uint32_t> host_slots(test_pages);
    std::vector<uint32_t> dst_gpu(test_pages);
    for (uint32_t i = 0; i < test_pages; ++i) {
        src_gpu[i] = i;
        host_slots[i] = (i < 6) ? (i * 3u) : (pool.slab_pages + i);
        dst_gpu[i] = num_blocks - 1u - i; // Shuffled destination blocks [31..20]
    }

    std::vector<uint64_t> gens(test_pages, 0);
    uint64_t op_off = pool.offload_async(nullptr, src_gpu.data(), host_slots.data(), test_pages, gens.data());
    require(pool.sync_transfer(op_off), "Strata KV offload_async must succeed");
    require(pool.allocated_pages == 2u * pool.slab_pages, "only the 2 touched slabs should be allocated");

    // Overwrite source GPU pages with 0xAA to prove reload reads solely from Host Pinned L2.
    for (size_t pl = 0; pl < plane_specs.size(); ++pl) {
        check_cuda(cudaMemset(plane_specs[pl].first, 0xAA,
                              static_cast<size_t>(test_pages) * plane_specs[pl].second),
                   "clobber source GPU pages");
    }

    // Scatter Host L2 -> remapped GPU blocks [31..20] with 64-bit checksum + generation verification.
    uint64_t op_load = pool.load_async(nullptr, host_slots.data(), gens.data(), dst_gpu.data(), test_pages);
    require(pool.sync_transfer(op_load), "Strata KV load_async must pass integrity check");

    // Verify every single byte across every plane and every destination page is bit-exact.
    for (size_t pl = 0; pl < plane_specs.size(); ++pl) {
        const uint32_t pb = plane_specs[pl].second;
        const size_t dst_lo = static_cast<size_t>(num_blocks - test_pages) * pb;
        std::vector<uint8_t> got(static_cast<size_t>(test_pages) * pb);
        check_cuda(cudaMemcpy(got.data(), static_cast<const uint8_t*>(plane_specs[pl].first) + dst_lo,
                              got.size(), cudaMemcpyDeviceToHost),
                   "download remapped KV plane");
        for (uint32_t i = 0; i < test_pages; ++i) {
            const uint8_t* exp_p = host_planes[pl].data() + static_cast<size_t>(src_gpu[i]) * pb;
            const uint8_t* got_p = got.data() + static_cast<size_t>(dst_gpu[i] - (num_blocks - test_pages)) * pb;
            if (std::memcmp(exp_p, got_p, pb) != 0) {
                throw std::runtime_error("bit mismatch in plane " + std::to_string(pl) +
                                         " page " + std::to_string(i));
            }
        }
    }

    // DeepInfer integrity test: flip 1 bit in Host Pinned L2 slot and verify rejection!
    uint8_t* hptr = pool.host_slot_cpu_ptr(host_slots[7]);
    require(hptr != nullptr, "host slot pointer must exist");
    hptr[137] ^= 0x04u;
    uint64_t op_bad = pool.load_async(nullptr, host_slots.data(), gens.data(), dst_gpu.data(), test_pages);
    require(!pool.sync_transfer(op_bad), "corrupted Host L2 KV slot must be rejected by checksum");

    // Restore flipped bit, free one host slot with its exact gen, and verify freed slot is rejected on load.
    hptr[137] ^= 0x04u;
    pool.free_host_slots(&host_slots[3], &gens[3], 1);
    uint64_t op_freed = pool.load_async(nullptr, host_slots.data(), gens.data(), dst_gpu.data(), test_pages);
    require(!pool.sync_transfer(op_freed), "freed Host L2 slot must fail metadata validation");

    std::printf("[PASS] Strata KV roundtrip + corruption check (dtype=%s, vision_pos=%d, mtp=%d, planes=%zu, stride=%zu B)\n",
                use_int4 ? "INT4" : "FP16", with_vision_pos ? 1 : 0, with_mtp ? 1 : 0,
                plane_specs.size(), pool.host_page_stride);
}

// ============================================================================
// Test 2: Multi-Checkpoint Pool L1 <-> L2 Roundtrip & Corruption Check
// ============================================================================

void test_checkpoint_pool_roundtrip() {
    state_io::CheckpointLayout lay{};
    lay.num_gdn_layers = 4;
    lay.gdn_rec_bytes = 512ULL * 1024;                     // 512 KiB * 4 = 2 MiB
    lay.gdn_conv_bytes = 8192ULL * 3 * sizeof(__half);     // 48 KiB * 4 = 192 KiB
    lay.ple_conv_bytes = 8192ULL * 3 * sizeof(__half);     // 48 KiB
    lay.num_full_layers = 2;
    lay.qsa_raw_k_bytes = 64ULL * 128 * sizeof(__half);    // 16 KiB * 2 = 32 KiB
    lay.mtp_carry_bytes = 8192ULL * sizeof(__half);        // 16 KiB
    lay.mtp_qsa_raw_k_bytes = 64ULL * 128 * sizeof(__half);// 16 KiB
    lay.draft_mask_bytes = 256;
    lay.draft_scores_bytes = 1940 * sizeof(float);
    lay.draft_active_bytes = 192 * sizeof(uint16_t);
    lay.finalize();

    const size_t ckpt_bytes = lay.total_bytes;
    require(ckpt_bytes > 2ULL * 1024 * 1024 && ckpt_bytes < 4ULL * 1024 * 1024,
            "compact checkpoint size should be ~2.3 MiB");

    state_io::CheckpointPool pool;
    pool.init(lay);
    // Tight limits: max 2 GPU slots, max 2 Host slots.
    pool.configure_limits(2, 2);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test stream");

    auto make_entry = [&](uint32_t seed_byte, uint32_t prefix_len, std::vector<uint8_t>& ref) -> uint64_t {
        ref.resize(ckpt_bytes);
        for (size_t i = 0; i < ckpt_bytes; i += 4096) {
            ref[i] = static_cast<uint8_t>((seed_byte + (i >> 12)) & 0xFFu);
            if (i + 13 < ckpt_bytes) ref[i + 13] = static_cast<uint8_t>(seed_byte ^ 0x5Au);
        }
        state_io::CheckpointEntry e;
        e.prefix_len = prefix_len;
        return pool.save_gpu_entry(stream, std::move(e), [&](state_io::CheckpointEntry& dst) {
            check_cuda(cudaMemcpyAsync(dst.gpu_buf, ref.data(), ckpt_bytes, cudaMemcpyHostToDevice, stream), "upload ckpt");
        });
    };

    std::vector<uint8_t> ref1, ref2, ref3;
    uint64_t id1 = make_entry(0x11, 103, ref1);
    uint64_t id2 = make_entry(0x22, 256, ref2);
    require(pool.gpu_used == 2u, "2 GPU checkpoint slots used");

    // Offload both to Host Pinned L2 (frees GPU L1 slots on completion).
    require(pool.offload_async(id1), "offload ckpt1");
    require(pool.offload_async(id2), "offload ckpt2");
    require(pool.sync_checkpoint(id1) == state_io::CKPT_STATUS_READY_HOST, "ckpt1 on host");
    require(pool.sync_checkpoint(id2) == state_io::CKPT_STATUS_READY_HOST, "ckpt2 on host");
    require(pool.gpu_used == 0u && pool.host_used == 2u, "GPU slots freed after offload");

    // Allocate 3rd checkpoint on GPU (reusing pooled GPU buffer!) and test DeepInfer write-back skip
    // when Host L2 limit (2) is full -> must return false without error or affecting ckpt3!
    uint64_t id3 = make_entry(0x33, 512, ref3);
    require(pool.gpu_used == 1u, "ckpt3 reused GPU slot");
    require(!pool.offload_async(id3), "offload ckpt3 should skip gracefully when host limit reached");
    require(pool.sync_checkpoint(id3) == state_io::CKPT_STATUS_READY_GPU, "ckpt3 stays intact on GPU");

    // Reload ckpt1 from Host Pinned L2 -> GPU L1 and verify bit-exactness (PR #1 protected check).
    pool.load_async(id1);
    require(pool.sync_checkpoint(id1) == state_io::CKPT_STATUS_READY_GPU, "ckpt1 reloaded to GPU");

    std::vector<uint8_t> got1(ckpt_bytes);
    check_cuda(cudaMemcpy(got1.data(), pool.entries.at(id1).gpu_buf, ckpt_bytes, cudaMemcpyDeviceToHost), "read back ckpt1");
    require(std::memcmp(got1.data(), ref1.data(), ckpt_bytes) == 0, "ckpt1 GPU->Host->GPU must be bit-exact");

    // Corrupt 1 byte in ckpt2's Host Pinned buffer and verify load rejects it!
    uint8_t* h2 = pool.host_buffer_ptr(id2);
    require(h2 != nullptr, "ckpt2 host pointer");
    h2[ckpt_bytes / 2] ^= 0x80u;
    pool.free_checkpoint(id3); // Free 1 GPU slot so load can proceed
    pool.load_async(id2);
    require(pool.sync_checkpoint(id2) == state_io::CKPT_STATUS_FAILED, "corrupted ckpt2 must fail checksum verification");

    // A recycled checksum must describe the new payload, even after a failed reload.
    const uint64_t id4 = make_entry(0x44, 768, ref3);
    require(pool.offload_async(id4), "offload replacement checkpoint");
    require(pool.sync_checkpoint(id4) == state_io::CKPT_STATUS_READY_HOST, "replacement checkpoint on host");
    pool.load_async(id4);
    require(pool.sync_checkpoint(id4) == state_io::CKPT_STATUS_READY_GPU, "verify replacement checksum");
    check_cuda(cudaMemcpy(got1.data(), pool.entries.at(id4).gpu_buf, ckpt_bytes, cudaMemcpyDeviceToHost),
               "read back replacement checkpoint");
    require(got1 == ref3, "recycled checkpoint must preserve the new payload");
    pool.free_checkpoint(id4);
    pool.free_checkpoint(id1);
    pool.free_checkpoint(id2);
    require(pool.gpu_used == 0u && pool.host_used == 0u, "all checkpoint slots released cleanly");
    // Verify trim_gpu_pool truly returns pooled GPU VRAM back to CUDA driver (#10).
    require(!pool.free_gpu_buffers.empty(), "pooled GPU buffers exist before trim");
    const size_t trimmed = pool.trim_gpu_pool(0);
    require(trimmed > 0 && pool.free_gpu_buffers.empty(), "trim_gpu_pool must free pooled buffers");
    check_cuda(cudaStreamDestroy(stream), "destroy test stream");

    std::printf("[PASS] Multi-checkpoint L1<->L2 pool (%.2f MiB, corruption rejected, trim=%zu KiB)\n",
                static_cast<double>(ckpt_bytes) / (1024.0 * 1024.0), trimmed / 1024);
}

void test_checkpoint_cross_stream_zero_and_rollback() {
    state_io::CheckpointLayout lay{};
    lay.num_gdn_layers = 1;
    lay.gdn_rec_bytes = 256 * 1024; // 256 KiB
    lay.finalize();

    state_io::CheckpointPool pool;
    pool.init(lay);
    pool.configure_limits(1, 1);

    cudaStream_t nb_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking), "create nb_stream");
    uint64_t* d_sink = nullptr;
    check_cuda(cudaMalloc(&d_sink, sizeof(uint64_t)), "alloc d_sink");
    uint8_t* h_pattern = nullptr;
    check_cuda(cudaMallocHost(&h_pattern, lay.total_bytes), "alloc h_pattern");
    std::memset(h_pattern, 0x5A, lay.total_bytes);

    // 1. B14 save path: block default stream (stream 0), allocate & populate fresh GPU buffer on nb_stream.
    busy_wait_cycles_kernel<<<1, 1, 0, nullptr>>>(80000000ULL, d_sink);
    state_io::CheckpointEntry proto;
    proto.prefix_len = 64;
    const uint64_t id1 = pool.save_gpu_entry(nb_stream, std::move(proto), [&](state_io::CheckpointEntry& dst) {
        check_cuda(cudaMemcpyAsync(dst.gpu_buf, h_pattern, lay.total_bytes, cudaMemcpyHostToDevice, nb_stream),
                   "upload pattern on nb_stream");
    });
    require(pool.sync_checkpoint(id1) == state_io::CKPT_STATUS_READY_GPU, "save_gpu_entry ready on nb_stream");
    check_cuda(cudaDeviceSynchronize(), "drain default stream after B14 save");

    std::vector<uint8_t> got(lay.total_bytes, 0);
    check_cuda(cudaMemcpy(got.data(), pool.entries.at(id1).gpu_buf, lay.total_bytes, cudaMemcpyDeviceToHost),
               "read back B14 saved buffer");
    require(std::memcmp(got.data(), h_pattern, lay.total_bytes) == 0,
            "B14: default-stream zero must not clobber non-blocking stream save");

    // 2. B14 load_async path: offload to host, drop cached GPU buffers, block default stream, then reload.
    require(pool.offload_async(id1), "offload B14 ckpt");
    require(pool.sync_checkpoint(id1) == state_io::CKPT_STATUS_READY_HOST, "B14 ckpt on host");
    require(pool.trim_gpu_pool(0) == lay.total_bytes, "trim B14 free gpu buffer");
    busy_wait_cycles_kernel<<<1, 1, 0, nullptr>>>(80000000ULL, d_sink);
    pool.load_async(id1);
    require(pool.sync_checkpoint(id1) == state_io::CKPT_STATUS_READY_GPU, "B14 load_async checksum verified");
    check_cuda(cudaDeviceSynchronize(), "drain default stream after B14 load");
    std::fill(got.begin(), got.end(), 0);
    check_cuda(cudaMemcpy(got.data(), pool.entries.at(id1).gpu_buf, lay.total_bytes, cudaMemcpyDeviceToHost),
               "read back B14 reloaded buffer");
    require(std::memcmp(got.data(), h_pattern, lay.total_bytes) == 0,
            "B14: default-stream zero must not clobber non-blocking io_stream reload");
    pool.free_checkpoint(id1);
    require(pool.gpu_used == 0u && pool.host_used == 0u && pool.entries.empty(), "B14 cleanup");

    // 3. save_gpu_entry rollback: populate failure must restore gpu_used, erase entry, and recycle gpu_buf.
    void* borrowed_ptr = nullptr;
    bool threw = false;
    try {
        state_io::CheckpointEntry fail_proto;
        fail_proto.prefix_len = 32;
        (void)pool.save_gpu_entry(nb_stream, std::move(fail_proto), [&](state_io::CheckpointEntry& dst) {
            borrowed_ptr = dst.gpu_buf;
            check_cuda(cudaMemcpyAsync(dst.gpu_buf, h_pattern, lay.total_bytes, cudaMemcpyHostToDevice, nb_stream),
                       "partial async copy before failure");
            throw std::runtime_error("injected populate failure");
        });
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "save_gpu_entry must propagate populate failure");
    require(pool.gpu_used == 0u && pool.entries.empty(), "rollback must restore gpu_used and erase entry");
    require(pool.free_gpu_buffers.size() == 1u && pool.free_gpu_buffers.back() == borrowed_ptr,
            "rollback must return borrowed gpu_buf to free pool for reuse");

    // 4. Subsequent save must succeed by reusing the recycled buffer, and poll vs sync must match #87.
    busy_wait_cycles_kernel<<<1, 1, 0, nb_stream>>>(80000000ULL, d_sink);
    void* reused_ptr = nullptr;
    state_io::CheckpointEntry ok_proto;
    ok_proto.prefix_len = 96;
    const uint64_t id2 = pool.save_gpu_entry(nb_stream, std::move(ok_proto), [&](state_io::CheckpointEntry& dst) {
        reused_ptr = dst.gpu_buf;
        check_cuda(cudaMemcpyAsync(dst.gpu_buf, h_pattern, lay.total_bytes, cudaMemcpyHostToDevice, nb_stream),
                   "upload on reused buffer");
    });
    require(reused_ptr == borrowed_ptr, "subsequent save must reuse rolled-back gpu_buf");
    require(pool.gpu_used == 1u, "gpu_used == 1 after retry");
    const int32_t polled = pool.poll_checkpoint(id2);
    require(polled == state_io::CKPT_STATUS_PENDING || polled == state_io::CKPT_STATUS_READY_GPU,
            "poll_checkpoint must return PENDING or READY_GPU");
    require(pool.sync_checkpoint(id2) == state_io::CKPT_STATUS_READY_GPU, "sync_checkpoint must reach READY_GPU");
    // Retiring a completed checkpoint must not drain later, unrelated GPU work.
    busy_wait_cycles_kernel<<<1, 1, 0, nb_stream>>>(200000000ULL, d_sink);
    check_cuda(cudaGetLastError(), "launch unrelated work after checkpoint save");
    pool.free_checkpoint(id2);
    require(cudaStreamQuery(nb_stream) == cudaErrorNotReady, "checkpoint retirement synchronized unrelated work");
    check_cuda(cudaStreamSynchronize(nb_stream), "finish unrelated work");
    require(pool.gpu_used == 0u && pool.entries.empty(), "final pool cleanup");

    cudaFreeHost(h_pattern);
    cudaFree(d_sink);
    check_cuda(cudaStreamDestroy(nb_stream), "destroy nb_stream");
    std::printf("[PASS] Checkpoint B14 cross-stream zero ordering, save rollback/reuse & poll/sync\n");
}

// ============================================================================
// Test 4: Astra Regressions — Unaligned block_size=12, CoW copy_blocks,
//         Host slot generation guard, and UINT64_MAX strong exception safety
// ============================================================================

void test_unaligned_cow_generation_and_overflow() {
    // Non-16B-aligned planes: block_size=12, page_bytes = 12*4 = 48 (16B), and 12*3 = 36 (NOT 16B aligned!),
    // plus 12*5 = 60 (NOT 16B aligned!). Odd block offsets are unaligned for uint4*.
    const uint32_t block_size = 12;
    const uint32_t num_blocks = 32;
    const std::vector<uint32_t> page_sizes = {48u, 36u, 60u, 100u};

    std::vector<DevMem> buffers;
    std::vector<std::pair<void*, uint32_t>> plane_specs;
    std::vector<std::vector<uint8_t>> host_planes(page_sizes.size());
    std::mt19937_64 rng(0xC0FFEEULL);

    for (size_t pl = 0; pl < page_sizes.size(); ++pl) {
        const uint32_t pb = page_sizes[pl];
        DevMem m;
        m.alloc(static_cast<size_t>(num_blocks) * pb);
        host_planes[pl].resize(static_cast<size_t>(num_blocks) * pb, 0);
        for (size_t i = 0; i < static_cast<size_t>(16) * pb; ++i) {
            host_planes[pl][i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        check_cuda(cudaMemcpy(m.ptr, host_planes[pl].data(), host_planes[pl].size(), cudaMemcpyHostToDevice),
                   "upload unaligned plane");
        plane_specs.emplace_back(m.ptr, pb);
        buffers.push_back(std::move(m));
    }

    state_io::StrataKvPool pool;
    pool.init_geometry(plane_specs, num_blocks, block_size);
    // Verify aligned16 flags: 48 is 16B aligned; 36, 60, 100 are NOT 16B aligned.
    require(pool.planes[0].aligned16 == 1u, "48B plane should be 16B aligned");
    require(pool.planes[1].aligned16 == 0u && pool.planes[2].aligned16 == 0u && pool.planes[3].aligned16 == 0u,
            "36B/60B/100B planes must take alignment-safe fallback path");

    pool.configure_host_tokens(1024ULL);
    const uint32_t saved_cap = pool.capacity_pages;
    require(saved_cap == (1024u + 11u) / 12u, "block_size=12 page count");

    // #8: UINT64_MAX must throw cleanly WITHOUT destroying existing valid pool state!
    bool threw = false;
    try {
        pool.configure_host_tokens(UINT64_MAX);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    require(threw, "UINT64_MAX host_kv_tokens must throw");
    require(pool.capacity_pages == saved_cap, "strong exception safety must preserve existing capacity");

    // #15: Gather from odd GPU blocks [1, 3, 5, 7] and scatter to even GPU blocks [16, 18, 20, 22].
    std::vector<uint32_t> src_odd = {1, 3, 5, 7};
    std::vector<uint32_t> hslots = {0, 1, 2, 3};
    std::vector<uint64_t> hgens(4, 0);
    std::vector<uint32_t> dst_even = {16, 18, 20, 22};

    uint64_t op_off = pool.offload_async(nullptr, src_odd.data(), hslots.data(), src_odd.size(), hgens.data());
    require(pool.sync_transfer(op_off), "unaligned offload must succeed");
    uint64_t op_ld = pool.load_async(nullptr, hslots.data(), hgens.data(), dst_even.data(), dst_even.size());
    require(pool.sync_transfer(op_ld), "unaligned odd->even load must pass checksum");

    for (size_t pl = 0; pl < page_sizes.size(); ++pl) {
        const uint32_t pb = page_sizes[pl];
        std::vector<uint8_t> got(static_cast<size_t>(num_blocks) * pb);
        check_cuda(cudaMemcpy(got.data(), plane_specs[pl].first, got.size(), cudaMemcpyDeviceToHost), "read unaligned");
        for (size_t i = 0; i < src_odd.size(); ++i) {
            require(std::memcmp(host_planes[pl].data() + static_cast<size_t>(src_odd[i]) * pb,
                                got.data() + static_cast<size_t>(dst_even[i]) * pb, pb) == 0,
                    "unaligned odd->even roundtrip bit mismatch");
        }
    }

    // #1 & #9: Back-to-back unsynchronized CoW GPU-to-GPU copy_blocks (exceeding ring depth!)
    std::vector<uint32_t> cow_src = {16, 18, 20, 22};
    std::vector<uint32_t> cow_dst1 = {24, 25, 26, 27};
    std::vector<uint32_t> cow_dst2 = {28, 29, 30, 31};
    cudaStream_t cstream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking), "create copy stream");
    for (int rep = 0; rep < 10; ++rep) {
        pool.copy_blocks(cstream, cow_src.data(), cow_dst1.data(), cow_src.size());
        pool.copy_blocks(cstream, cow_src.data(), cow_dst2.data(), cow_src.size());
    }
    check_cuda(cudaStreamSynchronize(cstream), "sync back-to-back copy_blocks");
    check_cuda(cudaStreamDestroy(cstream), "destroy copy stream");
    for (size_t pl = 0; pl < page_sizes.size(); ++pl) {
        const uint32_t pb = page_sizes[pl];
        std::vector<uint8_t> got(static_cast<size_t>(num_blocks) * pb);
        check_cuda(cudaMemcpy(got.data(), plane_specs[pl].first, got.size(), cudaMemcpyDeviceToHost), "read cow");
        for (size_t i = 0; i < cow_src.size(); ++i) {
            require(std::memcmp(host_planes[pl].data() + static_cast<size_t>(src_odd[i]) * pb,
                                got.data() + static_cast<size_t>(cow_dst1[i]) * pb, pb) == 0,
                    "CoW copy_blocks dst1 bit mismatch");
            require(std::memcmp(host_planes[pl].data() + static_cast<size_t>(src_odd[i]) * pb,
                                got.data() + static_cast<size_t>(cow_dst2[i]) * pb, pb) == 0,
                    "CoW copy_blocks dst2 bit mismatch");
        }
    }

    // #4: Host slot generation guard:
    //   (a) freeing an in-flight offload prevents resurrection
    //   (b) stale gen load is rejected after reuse
    //   (c) stale gen free does NOT delete newer data in the reused slot!
    uint32_t g_blk = 1u;
    uint32_t h_slot = 5u;
    uint64_t stale_gen = 0;
    uint64_t stale_op = pool.offload_async(nullptr, &g_blk, &h_slot, 1, &stale_gen);
    pool.free_host_slots(&h_slot, &stale_gen, 1);
    require(pool.slot_generation(h_slot) > stale_gen, "free_host_slots must bump generation");
    require(!pool.sync_transfer(stale_op), "stale offload invalidated by free_host_slots must return false");
    require(!pool.slot_valid(h_slot), "freed host slot must NOT be resurrected by stale offload");

    uint64_t fresh_gen = 0;
    uint64_t fresh_op = pool.offload_async(nullptr, &g_blk, &h_slot, 1, &fresh_gen);
    require(pool.sync_transfer(fresh_op), "fresh offload must succeed");
    require(fresh_gen > stale_gen, "reused slot receives newer generation");
    // Stale load with old generation must be rejected!
    uint32_t tmp_dst = 24u;
    uint64_t bad_load = pool.load_async(nullptr, &h_slot, &stale_gen, &tmp_dst, 1);
    require(!pool.sync_transfer(bad_load), "load with stale generation must be rejected");
    // Stale free with old generation must NOT delete fresh_gen's valid data!
    pool.free_host_slots(&h_slot, &stale_gen, 1);
    require(pool.slot_valid(h_slot) && pool.slot_generation(h_slot) == fresh_gen,
            "stale free must NOT clobber newer data");
    uint64_t ok_load = pool.load_async(nullptr, &h_slot, &fresh_gen, &tmp_dst, 1);
    require(pool.sync_transfer(ok_load), "load with fresh generation must still succeed");

    std::printf("[PASS] Unaligned block_size=12, back-to-back CoW copy ring, strict gen guard, and UINT64_MAX safety\n");
}

// ============================================================================
// Test 5: Sub-block TieredSlotCache (slot_tokens=4, sub_per_block=4) + Strata L2 + CoW
//   - Verifies contiguous sub-slot layout [num_slots, nkv, slot_tokens] is 100% compatible
//     with logical-block StrataKvPool offload/reload and CoW copy_blocks
//   - Verifies tiered_cow_copy_blocks and tiered_strata_load_async invalidate ALL 4 sub-slots
//     of every mutated logical block while leaving untouched blocks' hot sub-slots resident
// ============================================================================
void test_subblock_tiered_strata_and_cow() {
    constexpr uint32_t NUM_VIRT_BLKS = 64u;
    constexpr uint32_t NUM_HOT_BLKS = 16u;
    constexpr uint32_t NKV = 2u;
    constexpr uint32_t BLOCK_SIZE = 16u;
    constexpr uint32_t SLOT_TOKENS = 4u;
    constexpr uint32_t SUB_PER_BLK = BLOCK_SIZE / SLOT_TOKENS; // 4
    const uint32_t kv_page = static_cast<uint32_t>(
        qwen4_kv::kv_layer_bytes(1u, NKV, BLOCK_SIZE, qwen4_kv::HEAD_DIM, true));

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create subblock strata stream");

    tiered_cache::TieredKvLayer layer;
    layer.init(NUM_VIRT_BLKS, NUM_HOT_BLKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
    require(layer.sub_per_block == static_cast<int>(SUB_PER_BLK) &&
            layer.slot_tokens == static_cast<int>(SLOT_TOKENS) &&
            layer.num_virt_slots == static_cast<int>(NUM_VIRT_BLKS * SUB_PER_BLK) &&
            layer.num_gpu_slots == static_cast<int>(NUM_HOT_BLKS * SUB_PER_BLK) &&
            layer.slot_bytes * SUB_PER_BLK == kv_page,
            "sub-block layer geometry must tile kv_page contiguously");

    tiered_cache::TieredPromoteScratch scratch;
    scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);
    tiered_cache::TieredKvInvalidator invalidator;
    invalidator.init({layer.view()});

    // Populate deterministic distinct byte patterns per logical block directly in mapped Host backing.
    std::mt19937_64 rng(0x5B0B10C4ULL);
    auto* hk = static_cast<uint8_t*>(layer.host_k_ptr);
    auto* hv = static_cast<uint8_t*>(layer.host_v_ptr);
    std::vector<uint8_t> ref_k(static_cast<size_t>(NUM_VIRT_BLKS) * kv_page);
    std::vector<uint8_t> ref_v(static_cast<size_t>(NUM_VIRT_BLKS) * kv_page);
    for (size_t i = 0; i < ref_k.size(); i += 8) {
        uint64_t wk = rng(), wv = rng();
        std::memcpy(ref_k.data() + i, &wk, std::min<size_t>(8, ref_k.size() - i));
        std::memcpy(ref_v.data() + i, &wv, std::min<size_t>(8, ref_v.size() - i));
    }
    std::memcpy(hk, ref_k.data(), ref_k.size());
    std::memcpy(hv, ref_v.data(), ref_v.size());

    // Promote logical blocks {2, 5, 9} (12 sub-slots total) onto GPU via dense promote.
    std::vector<int32_t> bt = {2, 5, 9};
    std::vector<uint32_t> qs = {0u, 1u};
    std::vector<uint32_t> ctx = {3u * BLOCK_SIZE};
    DevMem d_bt, d_qs, d_ctx;
    d_bt.alloc(bt.size() * sizeof(int32_t));
    d_qs.alloc(qs.size() * sizeof(uint32_t));
    d_ctx.alloc(ctx.size() * sizeof(uint32_t));
    check_cuda(cudaMemcpyAsync(d_bt.ptr, bt.data(), d_bt.bytes, cudaMemcpyHostToDevice, stream), "ul bt");
    check_cuda(cudaMemcpyAsync(d_qs.ptr, qs.data(), d_qs.bytes, cudaMemcpyHostToDevice, stream), "ul qs");
    check_cuda(cudaMemcpyAsync(d_ctx.ptr, ctx.data(), d_ctx.bytes, cudaMemcpyHostToDevice, stream), "ul ctx");

    tiered_cache::launch_promote_kv(
        stream, layer.view(), scratch,
        static_cast<const uint32_t*>(d_qs.ptr),
        static_cast<const uint32_t*>(d_ctx.ptr),
        static_cast<const int32_t*>(d_bt.ptr),
        nullptr, nullptr, 1, 1, 3, NKV, BLOCK_SIZE, 4, 512, false);
    check_cuda(cudaStreamSynchronize(stream), "sync subblock promote");

    auto read_v2g = [&](uint32_t blk, uint32_t sub) -> int32_t {
        int32_t g = -2;
        check_cuda(cudaMemcpy(&g, layer.virt_to_gpu + (blk * SUB_PER_BLK + sub),
                              sizeof(int32_t), cudaMemcpyDeviceToHost), "dl v2g");
        return g;
    };
    for (uint32_t blk : {2u, 5u, 9u}) {
        for (uint32_t sub = 0; sub < SUB_PER_BLK; ++sub) {
            const int32_t g = read_v2g(blk, sub);
            require(g >= 0, "all 4 sub-slots must be resident after dense promote");
            // Verify promoted sub-slot bytes on GPU match Host sub-slot bytes bit-for-bit!
            std::vector<uint8_t> gk(layer.slot_bytes), gv(layer.slot_bytes);
            check_cuda(cudaMemcpy(gk.data(),
                                  reinterpret_cast<const uint8_t*>(layer.gpu_k) + static_cast<size_t>(g) * layer.slot_bytes,
                                  layer.slot_bytes, cudaMemcpyDeviceToHost), "dl gk sub");
            check_cuda(cudaMemcpy(gv.data(),
                                  reinterpret_cast<const uint8_t*>(layer.gpu_v) + static_cast<size_t>(g) * layer.slot_bytes,
                                  layer.slot_bytes, cudaMemcpyDeviceToHost), "dl gv sub");
            const size_t h_off = static_cast<size_t>(blk * SUB_PER_BLK + sub) * layer.slot_bytes;
            require(std::memcmp(gk.data(), ref_k.data() + h_off, layer.slot_bytes) == 0 &&
                    std::memcmp(gv.data(), ref_v.data() + h_off, layer.slot_bytes) == 0,
                    "sub-block promote copy mismatch");
        }
    }

    state_io::StrataKvPool pool;
    pool.init_geometry({{layer.host_k_dev, kv_page}, {layer.host_v_dev, kv_page}}, NUM_VIRT_BLKS, BLOCK_SIZE);
    pool.configure_host_tokens(32u * BLOCK_SIZE);

    // 1. CoW copy logical block 2 -> 5: MUST invalidate ALL 4 sub-slots of block 5, leave 2 & 9 hot!
    const uint32_t cow_src = 2u, cow_dst = 5u;
    tiered_cache::tiered_cow_copy_blocks(stream, pool, invalidator, NUM_VIRT_BLKS, &cow_src, &cow_dst, 1);
    check_cuda(cudaStreamSynchronize(stream), "sync subblock cow");
    for (uint32_t sub = 0; sub < SUB_PER_BLK; ++sub) {
        require(read_v2g(5u, sub) == -1, "CoW must invalidate all 4 sub-slots of dst block 5");
        require(read_v2g(2u, sub) >= 0 && read_v2g(9u, sub) >= 0,
                "CoW must preserve untouched hot sub-slots on blocks 2 and 9");
    }
    require(std::memcmp(hk + static_cast<size_t>(5) * kv_page, ref_k.data() + static_cast<size_t>(2) * kv_page, kv_page) == 0 &&
            std::memcmp(hv + static_cast<size_t>(5) * kv_page, ref_v.data() + static_cast<size_t>(2) * kv_page, kv_page) == 0,
            "CoW Host backing must match source block bit-for-bit across all 4 sub-slots");

    // 2. Strata offload logical block 2 -> reload into logical block 9: MUST invalidate ALL 4 sub-slots of 9!
    uint32_t hslot = 0u;
    uint64_t gen = 0ULL;
    const uint32_t reload_dst = 9u;
    uint64_t op_off = pool.offload_async(stream, &cow_src, &hslot, 1, &gen);
    require(pool.sync_transfer(op_off), "subblock Strata offload failed");
    uint64_t op_ld = tiered_cache::tiered_strata_load_async(
        stream, pool, invalidator, NUM_VIRT_BLKS, &hslot, &gen, &reload_dst, 1);
    require(pool.sync_transfer(op_ld), "subblock Strata reload checksum failed");
    check_cuda(cudaStreamSynchronize(stream), "sync subblock reload");
    for (uint32_t sub = 0; sub < SUB_PER_BLK; ++sub) {
        require(read_v2g(9u, sub) == -1, "Strata reload must invalidate all 4 sub-slots of dst block 9");
        require(read_v2g(2u, sub) >= 0, "Strata reload must preserve untouched block 2 sub-slots");
    }
    require(std::memcmp(hk + static_cast<size_t>(9) * kv_page, ref_k.data() + static_cast<size_t>(2) * kv_page, kv_page) == 0 &&
            std::memcmp(hv + static_cast<size_t>(9) * kv_page, ref_v.data() + static_cast<size_t>(2) * kv_page, kv_page) == 0,
            "Strata reload Host backing must match source block bit-for-bit across all 4 sub-slots");

    check_cuda(cudaStreamDestroy(stream), "destroy subblock strata stream");
    std::printf("[PASS] Sub-block TieredSlotCache (slot_tokens=4, spb=4) Strata L2 + CoW 4-subslot invalidation\n");
}

// ============================================================================
// Minimal Safetensors Loader for Real 3.0 bpw Qwen4-35B-A3B End-to-End Test
// ============================================================================

struct JsonScanner {
    const char* s;
    size_t len;
    size_t i = 0;

    void skip_ws() {
        while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    std::string parse_str() {
        skip_ws();
        require(i < len && s[i] == '"', "expected json string");
        ++i;
        std::string out;
        while (i < len && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < len) { ++i; out.push_back(s[i++]); }
            else out.push_back(s[i++]);
        }
        require(i < len && s[i] == '"', "unterminated json string");
        ++i;
        return out;
    }
    int64_t parse_i64() {
        skip_ws();
        bool neg = false;
        if (i < len && s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < len && s[i] >= '0' && s[i] <= '9') { v = v * 10 + (s[i++] - '0'); }
        return neg ? -v : v;
    }
    void skip_val() {
        skip_ws();
        require(i < len, "unexpected json eof");
        if (s[i] == '"') { (void)parse_str(); return; }
        if (s[i] == '{') {
            ++i; skip_ws();
            if (i < len && s[i] == '}') { ++i; return; }
            while (i < len) {
                (void)parse_str(); skip_ws();
                if (i < len && s[i] == ':') ++i;
                skip_val(); skip_ws();
                if (i < len && s[i] == ',') { ++i; continue; }
                if (i < len && s[i] == '}') { ++i; return; }
                require(false, "bad json object");
            }
        }
        if (s[i] == '[') {
            ++i; skip_ws();
            if (i < len && s[i] == ']') { ++i; return; }
            while (i < len) {
                skip_val(); skip_ws();
                if (i < len && s[i] == ',') { ++i; continue; }
                if (i < len && s[i] == ']') { ++i; return; }
                require(false, "bad json array");
            }
        }
        while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
    }
};

uint32_t dtype_from_str(const std::string& d) {
    if (d == "BF16") return 0;
    if (d == "F16") return 1;
    if (d == "F32") return 2;
    if (d == "F8_E4M3") return 3;
    if (d == "I8") return 4;
    if (d == "U8") return 5;
    if (d == "I16") return 6;
    if (d == "U16") return 7;
    if (d == "I32") return 8;
    if (d == "U32") return 9;
    if (d == "F8_E5M2") return 10;
    if (d == "I64") return 11;
    if (d == "BOOL") return 12;
    throw std::runtime_error("unsupported safetensors dtype: " + d);
}

void load_safetensors_shard(uint64_t handle, const std::string& path) {
    int fd = ::open(path.c_str(), O_RDONLY);
    require(fd >= 0, "failed to open shard: " + path);
    struct stat st{};
    require(fstat(fd, &st) == 0 && st.st_size >= 16, "bad shard size");
    const size_t fsize = static_cast<size_t>(st.st_size);
    void* p = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    require(p != MAP_FAILED, "mmap shard failed");
    const uint8_t* mapped = static_cast<const uint8_t*>(p);

    uint64_t hlen = 0;
    std::memcpy(&hlen, mapped, sizeof(hlen));
    const size_t data_off = 8 + static_cast<size_t>(hlen);
    JsonScanner js{reinterpret_cast<const char*>(mapped + 8), static_cast<size_t>(hlen), 0};
    js.skip_ws();
    require(js.s[js.i] == '{', "shard header must start with {");
    ++js.i;

    const std::string lm_prefix = "model.language_model.";
    while (js.i < js.len) {
        js.skip_ws();
        if (js.s[js.i] == '}') break;
        std::string key = js.parse_str();
        js.skip_ws();
        require(js.s[js.i++] == ':', "expected :");
        if (key == "__metadata__") {
            js.skip_val();
        } else {
            js.skip_ws();
            require(js.s[js.i++] == '{', "expected tensor obj");
            std::string dtype;
            std::vector<int64_t> shape;
            size_t start = 0, end = 0;
            while (js.i < js.len) {
                js.skip_ws();
                if (js.s[js.i] == '}') { ++js.i; break; }
                std::string f = js.parse_str();
                js.skip_ws();
                require(js.s[js.i++] == ':', "expected :");
                if (f == "dtype") {
                    dtype = js.parse_str();
                } else if (f == "shape") {
                    js.skip_ws(); require(js.s[js.i++] == '[', "expected [");
                    while (js.i < js.len) {
                        js.skip_ws();
                        if (js.s[js.i] == ']') { ++js.i; break; }
                        shape.push_back(js.parse_i64());
                        js.skip_ws();
                        if (js.s[js.i] == ',') ++js.i;
                    }
                } else if (f == "data_offsets") {
                    js.skip_ws(); require(js.s[js.i++] == '[', "expected [");
                    start = static_cast<size_t>(js.parse_i64());
                    js.skip_ws(); if (js.s[js.i] == ',') ++js.i;
                    end = static_cast<size_t>(js.parse_i64());
                    js.skip_ws(); require(js.s[js.i++] == ']', "expected ]");
                } else {
                    js.skip_val();
                }
                js.skip_ws();
                if (js.s[js.i] == ',') ++js.i;
            }
            if (key.rfind(lm_prefix, 0) == 0) {
                key = "model." + key.substr(lm_prefix.size());
            }
            require_api(perfuse_cuda_load_weight(
                handle,
                reinterpret_cast<const uint8_t*>(key.data()), key.size(),
                dtype_from_str(dtype),
                shape.data(), shape.size(),
                mapped + data_off + start, end - start
            ), ("load_weight " + key).c_str());
        }
        js.skip_ws();
        if (js.i < js.len && js.s[js.i] == ',') ++js.i;
    }

    munmap(p, fsize);
    ::close(fd);
}

// Helper to run chunked prefill on a single sequence with arbitrary block table and return last sampled token.
uint32_t run_prefill(
    uint64_t handle,
    uint64_t seq_id,
    const std::vector<uint32_t>& tokens,
    const std::vector<int32_t>& blocks,
    uint32_t start_pos,
    uint32_t chunk_size,
    uint32_t block_size
) {
    uint32_t pos = start_pos;
    uint32_t last_sampled = 0;
    PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};

    while (pos < tokens.size()) {
        const uint32_t end = std::min<uint32_t>(static_cast<uint32_t>(tokens.size()), pos + chunk_size);
        const uint32_t n = end - pos;
        std::vector<uint32_t> step_toks(tokens.begin() + pos, tokens.begin() + end);
        std::vector<uint32_t> positions(n);
        std::vector<int32_t> slots(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t p = pos + i;
            positions[i] = p;
            slots[i] = blocks[p / block_size] * static_cast<int32_t>(block_size) + static_cast<int32_t>(p % block_size);
        }
        uint32_t qstarts[2] = {0u, n};
        uint32_t ctx_len = end;
        uint32_t sample_idx = n - 1u;
        const bool do_sample = (end == tokens.size());
        uint32_t slot = 0;
        require_api(perfuse_cuda_submit_step(
            handle,
            step_toks.data(), step_toks.size(),
            nullptr, 0,
            positions.data(), positions.size(),
            slots.data(), slots.size(),
            qstarts, 2,
            &ctx_len, 1,
            &seq_id, 1,
            blocks.data(), blocks.size(),
            static_cast<uint32_t>(blocks.size()),
            do_sample ? &sample_idx : nullptr, do_sample ? 1 : 0,
            do_sample ? &seq_id : nullptr, do_sample ? 1 : 0,
            do_sample ? &greedy : nullptr, do_sample ? 1 : 0,
            nullptr, 0,
            &slot
        ), "submit_step prefill");
        require_api(perfuse_cuda_collect_step(
            handle, slot, do_sample ? &last_sampled : nullptr, do_sample ? 1 : 0
        ), "collect_step prefill");
        pos = end;
    }
    return last_sampled;
}

std::vector<uint32_t> run_decode_steps(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t first_token,
    uint32_t start_pos,
    uint32_t num_steps,
    const std::vector<int32_t>& blocks,
    uint32_t block_size
) {
    std::vector<uint32_t> out;
    out.reserve(num_steps);
    uint32_t cur = first_token;
    PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};

    for (uint32_t step = 0; step < num_steps; ++step) {
        uint32_t p = start_pos + step;
        int32_t sl = blocks[p / block_size] * static_cast<int32_t>(block_size) + static_cast<int32_t>(p % block_size);
        uint32_t qstarts[2] = {0u, 1u};
        uint32_t ctx_len = p + 1u;
        uint32_t sample_idx = 0u;
        uint32_t ticket = 0;
        uint32_t next_tok = 0;
        require_api(perfuse_cuda_submit_step(
            handle,
            &cur, 1,
            nullptr, 0,
            &p, 1,
            &sl, 1,
            qstarts, 2,
            &ctx_len, 1,
            &seq_id, 1,
            blocks.data(), blocks.size(),
            static_cast<uint32_t>(blocks.size()),
            &sample_idx, 1,
            &seq_id, 1,
            &greedy, 1,
            nullptr, 0,
            &ticket
        ), "submit_step decode");
        require_api(perfuse_cuda_collect_step(handle, ticket, &next_tok, 1), "collect_step decode");
        out.push_back(next_tok);
        cur = next_tok;
    }
    return out;
}

// ============================================================================
// Test 4: Real 3.0 bpw Qwen4-35B-A3B Zero-Offload E2E Verification & PCIe Bench
// ============================================================================

void test_real_qwen4_3bpw(const std::string& model_dir) {
    const uint32_t max_seq_len = 32768;
    const uint32_t block_size = 16;
    const uint32_t num_kv_blocks = 2048; // 32,768 tokens

    PerfuseCudaModelConfig mcfg{};
    mcfg.vocab_size = 248320;
    mcfg.hidden_size = 2048;
    mcfg.intermediate_size = 512;
    mcfg.num_hidden_layers = 40;
    mcfg.num_attention_heads = 16;
    mcfg.num_key_value_heads = 2;
    mcfg.head_dim = 256;
    mcfg.max_seq_len = max_seq_len;
    mcfg.rms_norm_eps = 1e-6f;
    mcfg.rope_theta = 10000000.0f;
    mcfg.tie_word_embeddings = 0;

    PerfuseCudaQwen4Config q4{};
    uint64_t full_mask = 0;
    for (int l = 0; l < 40; ++l) {
        if ((l + 1) % 4 == 0) full_mask |= (1ULL << l);
    }
    q4.layer_is_full_mask = full_mask;
    q4.hc_count = 4;
    q4.hc_lowrank = 256;
    q4.linear_conv_kernel_dim = 4;
    q4.linear_num_key_heads = 16;
    q4.linear_num_value_heads = 32;
    q4.linear_key_head_dim = 128;
    q4.linear_value_head_dim = 128;
    q4.num_experts = 256;
    q4.num_experts_per_tok = 8;
    q4.moe_intermediate_size = 512;
    q4.shared_expert_intermediate_size = 512;
    q4.rotary_dim = 64;
    q4.indexer_n_heads = 4;
    q4.indexer_kv_heads = 1;
    q4.indexer_head_dim = 128;
    q4.indexer_budget = 2048;
    q4.indexer_compress_ratio = 4;
    q4.ple_layer_idx = 1;
    q4.ple_embed_dim = 2048;
    q4.ple_conv_kernel_size = 4;
    q4.ngram_size = 3;
    q4.heads_per_ngram = 8;
    q4.ple_eos_token_id = 248044;
    q4.output_gate_sigmoid = 1;
    q4.mrope_t = 11;
    q4.mrope_h = 11;
    q4.mrope_w = 10;

    uint64_t handle = 0;
    require_api(perfuse_cuda_create(&mcfg, &handle), "perfuse_cuda_create");
    struct Guard {
        uint64_t h;
        ~Guard() { if (h) perfuse_cuda_destroy(h); }
    } guard{handle};

    require_api(perfuse_cuda_configure_exl3(handle), "configure_exl3");
    require_api(perfuse_cuda_configure_qwen4(handle, &q4,
        reinterpret_cast<const uint8_t*>(model_dir.data()), model_dir.size()), "configure_qwen4");
    require_api(perfuse_cuda_configure_kv_cache_dtype(handle, PERFUSE_CUDA_KV_CACHE_INT4), "configure_kv_cache_dtype");
    require_api(perfuse_cuda_configure_qwen4_mtp_rounds(handle), "configure_qwen4_mtp_rounds");

    std::printf("[INFO] Loading Qwen4-35B-A3B 3.0 bpw shards (zero offload, INT4 KV, MTP)...\n");
    load_safetensors_shard(handle, model_dir + "/model-00001-of-00002.safetensors");
    load_safetensors_shard(handle, model_dir + "/model-00002-of-00002.safetensors");
    require_api(perfuse_cuda_finalize(handle, num_kv_blocks, block_size), "finalize");

    // Configure 4M token Host Pinned L2 pool (262,144 pages, lazy slab allocation).
    require_api(perfuse_cuda_state_pool_configure(handle, 4ULL * 1024 * 1024, 4, 8), "state_pool_configure");
    PerfuseCudaStatePoolInfo info{};
    require_api(perfuse_cuda_state_pool_info(handle, &info), "state_pool_info");
    std::printf("[INFO] State pool geometry: kv_page_gpu=%llu B, kv_page_host=%llu B, ckpt=%.2f MiB, host_cap=%u pages (alloc=%u)\n",
                static_cast<unsigned long long>(info.kv_page_bytes_gpu),
                static_cast<unsigned long long>(info.kv_page_bytes_host),
                static_cast<double>(info.checkpoint_bytes) / (1024.0 * 1024.0),
                info.host_kv_capacity_pages, info.host_kv_allocated_pages);
    require(info.host_kv_capacity_pages == 262144u, "4M host token capacity");
    require(info.host_kv_allocated_pages == 0u, "lazy allocation before offload");

    // ------------------------------------------------------------------------
    // 4a. A -> B -> A multi-prefix switch with non-aligned Exact-End (103 tokens)
    //     and remapped physical GPU KV blocks
    // ------------------------------------------------------------------------
    std::vector<uint32_t> prompt_a(103);
    for (size_t i = 0; i < prompt_a.size(); ++i) prompt_a[i] = static_cast<uint32_t>(1000 + (i * 37) % 12000);
    std::vector<uint32_t> prompt_b(128);
    for (size_t i = 0; i < prompt_b.size(); ++i) prompt_b[i] = static_cast<uint32_t>(50000 + (i * 53) % 12000);

    std::vector<int32_t> bt_a_cold(16);
    std::iota(bt_a_cold.begin(), bt_a_cold.end(), 0); // blocks 0..15

    // Cold reference run for A: prefill 103 tokens + 16 decode steps.
    uint32_t first_a_ref = run_prefill(handle, 1, prompt_a, bt_a_cold, 0, 128, block_size);
    // Save Exact-End checkpoint right at 103 tokens (non-16 & non-4 aligned!).
    // #11: Verify wrong prefix_len and wrong tail_tokens are strictly rejected!
    uint64_t bad_ckpt = 0;
    require(perfuse_cuda_checkpoint_save(handle, 1, 102, nullptr, 0, &bad_ckpt) != 0,
            "checkpoint_save must reject mismatched prefix_len");
    uint32_t wrong_tail[2] = {prompt_a[101] + 1u, prompt_a[102]};
    require(perfuse_cuda_checkpoint_save(handle, 1, 103, wrong_tail, 2, &bad_ckpt) != 0,
            "checkpoint_save must reject mismatched PLE tail_tokens");

    uint64_t ckpt_a = 0;
    require_api(perfuse_cuda_checkpoint_save(handle, 1, 103, nullptr, 0, &ckpt_a), "save ckpt_a");

    // Offload A's 7 KV pages (ceil(103/16) = 7) + Checkpoint A to Host Pinned L2.
    std::vector<uint32_t> a_gpu_blocks = {0, 1, 2, 3, 4, 5, 6};
    std::vector<uint32_t> a_host_slots = {10, 11, 12, 13, 14, 15, 16};
    std::vector<uint64_t> a_host_gens(7, 0);
    uint64_t kv_off_a = 0;
    require_api(perfuse_cuda_kv_offload_async(handle, a_gpu_blocks.data(), a_gpu_blocks.size(),
                                              a_host_slots.data(), a_host_slots.size(),
                                              a_host_gens.data(), a_host_gens.size(), &kv_off_a), "offload kv A");
    require(perfuse_cuda_kv_transfer_sync(handle, kv_off_a) == 1, "sync kv offload A");
    require(perfuse_cuda_checkpoint_offload_async(handle, ckpt_a) == 1, "offload ckpt A");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_a) == PERFUSE_CUDA_CKPT_READY_HOST, "sync ckpt A on host");

    // Continue cold seq 1 to generate reference 16 tokens after 103.
    std::vector<uint32_t> ref_a = run_decode_steps(handle, 1, first_a_ref, 103, 16, bt_a_cold, block_size);
    perfuse_cuda_release_seq(handle, 1);

    // Run session B completely overwriting GPU physical blocks 0..15 and active GDN/PLE slot!
    uint32_t first_b = run_prefill(handle, 2, prompt_b, bt_a_cold, 0, 128, block_size);
    (void)run_decode_steps(handle, 2, first_b, 128, 4, bt_a_cold, block_size);
    perfuse_cuda_release_seq(handle, 2);

    // Switch back to session A: reload 7 KV pages into DIFFERENT physical blocks [100..106]
    // and reload Checkpoint A from Host Pinned L2, restoring PLE via Bounded Replay!
    std::vector<uint32_t> a_remapped_gpu = {100, 101, 102, 103, 104, 105, 106};
    uint64_t kv_load_a = 0;
    require_api(perfuse_cuda_kv_load_async(handle, a_host_slots.data(), a_host_slots.size(),
                                           a_host_gens.data(), a_host_gens.size(),
                                           a_remapped_gpu.data(), a_remapped_gpu.size(), &kv_load_a), "load kv A");
    require(perfuse_cuda_kv_transfer_sync(handle, kv_load_a) == 1, "sync kv load A");

    require_api(perfuse_cuda_checkpoint_load_async(handle, ckpt_a), "load ckpt A");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_a) == PERFUSE_CUDA_CKPT_READY_GPU, "sync ckpt A on GPU");

    // PLE Bounded Replay: wrong tail_tokens MUST be rejected (#11), exact tail_tokens succeeds.
    require(perfuse_cuda_checkpoint_restore(handle, ckpt_a, 3, 103, wrong_tail, 2) != 0,
            "checkpoint_restore must reject mismatched PLE tail_tokens");
    uint32_t tail_a[2] = {prompt_a[101], prompt_a[102]};
    require_api(perfuse_cuda_checkpoint_restore(handle, ckpt_a, 3, 103, tail_a, 2), "restore ckpt A");

    // #6: Immediately offload ckpt_a after async restore (verifies last_use_done ordering!).
    require(perfuse_cuda_checkpoint_offload_async(handle, ckpt_a) == 1, "re-offload ckpt A after restore");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_a) == PERFUSE_CUDA_CKPT_READY_HOST, "sync re-offload ckpt A");

    std::vector<int32_t> bt_a_remapped(16);
    for (int i = 0; i < 16; ++i) bt_a_remapped[i] = 100 + i;
    std::vector<uint32_t> got_a = run_decode_steps(handle, 3, first_a_ref, 103, 16, bt_a_remapped, block_size);
    perfuse_cuda_release_seq(handle, 3);
    perfuse_cuda_checkpoint_free(handle, ckpt_a);
    perfuse_cuda_kv_host_free(handle, a_host_slots.data(), a_host_slots.size(), a_host_gens.data(), a_host_gens.size());
    require(perfuse_cuda_checkpoint_trim_gpu_pool(handle, 0) > 0, "trim_gpu_pool frees pooled 3.0bpw GPU ckpt");

    for (size_t i = 0; i < ref_a.size(); ++i) {
        if (got_a[i] != ref_a[i]) {
            throw std::runtime_error("A->B->A token mismatch at step " + std::to_string(i) +
                                     ": got=" + std::to_string(got_a[i]) + " ref=" + std::to_string(ref_a[i]));
        }
    }
    std::printf("[PASS] 3.0 bpw A->B->A Exact-End (103 tokens, non-aligned, remapped GPU blocks): 16/16 tokens exact match!\n");

    // ------------------------------------------------------------------------
    // 4a-bis. 3.0 bpw Restored MTP Rounds + Back-to-Back copy_blocks + seq_id=0 (#1, #5, #10)
    // ------------------------------------------------------------------------
    std::vector<uint32_t> prompt_mtp(192);
    for (uint32_t i = 0; i < 192; ++i) {
        prompt_mtp[i] = static_cast<uint32_t>(2000 + (i % 32) * 17);
    }
    std::vector<int32_t> bt_mtp_ref(32);
    std::iota(bt_mtp_ref.begin(), bt_mtp_ref.end(), 0); // blocks 0..31

    // Exercise seq_id == 0 specifically (#10)!
    uint32_t first_mtp = run_prefill(handle, 0, prompt_mtp, bt_mtp_ref, 0, 192, block_size);
    uint64_t ckpt_mtp = 0;
    require_api(perfuse_cuda_checkpoint_save(handle, 0, 192, nullptr, 0, &ckpt_mtp), "save ckpt_mtp seq 0");

    // #1: Back-to-back unsynchronized `copy_blocks` 0..11 -> 200..211 AND 0..11 -> 300..311!
    std::vector<uint32_t> mtp_gpu_src(12);
    std::vector<uint32_t> mtp_cow_200(12);
    std::vector<uint32_t> mtp_cow_300(12);
    std::vector<uint32_t> mtp_hslots(12);
    std::vector<uint64_t> mtp_hgens(12, 0);
    for (uint32_t i = 0; i < 12; ++i) {
        mtp_gpu_src[i] = i;
        mtp_cow_200[i] = 200u + i;
        mtp_cow_300[i] = 300u + i;
        mtp_hslots[i] = 40u + i;
    }
    require_api(perfuse_cuda_kv_copy_blocks(handle, mtp_gpu_src.data(), 12, mtp_cow_200.data(), 12),
                "back-to-back copy_blocks #1 (0..11->200..211)");
    require_api(perfuse_cuda_kv_copy_blocks(handle, mtp_gpu_src.data(), 12, mtp_cow_300.data(), 12),
                "back-to-back copy_blocks #2 (0..11->300..311)");

    // Also offload all 12 KV pages (including MTP KV + d_history plane!) + Checkpoint to Host L2.
    uint64_t op_mtp_off = 0;
    require_api(perfuse_cuda_kv_offload_async(handle, mtp_gpu_src.data(), 12, mtp_hslots.data(), 12,
                                              mtp_hgens.data(), 12, &op_mtp_off), "offload mtp kv+history");
    require(perfuse_cuda_kv_transfer_sync(handle, op_mtp_off) == 1, "sync offload mtp kv+history");
    require(perfuse_cuda_checkpoint_offload_async(handle, ckpt_mtp) == 1, "offload ckpt_mtp");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_mtp) == PERFUSE_CUDA_CKPT_READY_HOST, "sync ckpt_mtp host");

    auto run_4_mtp_rounds = [&](uint64_t sid, uint32_t anchor, const std::vector<int32_t>& bt,
                                std::vector<uint32_t>& out_counts) -> std::vector<uint32_t> {
        std::vector<uint32_t> emitted;
        uint32_t pos = 192;
        uint32_t cur_anchor = anchor;
        for (int r = 0; r < 4; ++r) {
            uint32_t rslot = 0;
            require_api(perfuse_cuda_submit_mtp_round(handle, sid, cur_anchor, pos, bt.data(), bt.size(), 4u, &rslot),
                        "submit_mtp_round");
            uint32_t toks[8] = {};
            uint32_t cnt = 0;
            uint32_t sready = 0;
            require_api(perfuse_cuda_collect_mtp_round_info(handle, rslot, toks, 5, &cnt, &sready),
                        "collect_mtp_round_info");
            require(cnt >= 1 && cnt <= 5, "valid MTP accepted count");
            out_counts.push_back(cnt);
            for (uint32_t k = 0; k < cnt; ++k) emitted.push_back(toks[k]);
            pos += cnt;
            cur_anchor = toks[cnt - 1];
        }
        return emitted;
    };

    std::vector<uint32_t> ref_mtp_counts;
    std::vector<uint32_t> ref_mtp_toks = run_4_mtp_rounds(0, first_mtp, bt_mtp_ref, ref_mtp_counts);
    // #10: Verify seq_id == 0 properly updated qwen4_committed_len after MTP rounds!
    uint64_t ckpt_seq0_after_mtp = 0;
    require_api(perfuse_cuda_checkpoint_save(handle, 0, static_cast<uint32_t>(192 + ref_mtp_toks.size()),
                                             nullptr, 0, &ckpt_seq0_after_mtp),
                "checkpoint_save on seq_id=0 after MTP rounds");
    perfuse_cuda_checkpoint_free(handle, ckpt_seq0_after_mtp);
    perfuse_cuda_release_seq(handle, 0);

    // Clobber blocks 0..15 with unrelated prompt B so original KV & d_history are overwritten!
    (void)run_prefill(handle, 31, prompt_b, bt_a_cold, 0, 128, block_size);
    perfuse_cuda_release_seq(handle, 31);

    // Verify BOTH back-to-back CoW copies (200..211 and 300..311) AND L2-reloaded copy (400..411)!
    require_api(perfuse_cuda_checkpoint_load_async(handle, ckpt_mtp), "load ckpt_mtp");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_mtp) == PERFUSE_CUDA_CKPT_READY_GPU, "sync ckpt_mtp gpu");

    auto verify_restored_mtp = [&](uint64_t sid, int base_blk, const std::string& msg) -> size_t {
        require_api(perfuse_cuda_checkpoint_restore(handle, ckpt_mtp, sid, 192, nullptr, 0),
                    "restore ckpt_mtp " + std::to_string(base_blk));
        std::vector<int32_t> bt(32);
        for (int i = 0; i < 32; ++i) bt[i] = base_blk + i;
        std::vector<uint32_t> cnts;
        std::vector<uint32_t> toks = run_4_mtp_rounds(sid, first_mtp, bt, cnts);
        perfuse_cuda_release_seq(handle, sid);
        require(cnts == ref_mtp_counts && toks == ref_mtp_toks, msg);
        return toks.size();
    };

    // (a) Verify back-to-back CoW destination #1 (blocks 200..211)
    (void)verify_restored_mtp(32, 200, "back-to-back CoW copy #1 (200..211) MTP rounds must match cold reference");

    // (b) Verify back-to-back CoW destination #2 (blocks 300..311)
    (void)verify_restored_mtp(33, 300, "back-to-back CoW copy #2 (300..311) MTP rounds must match cold reference");

    // (c) Verify Host L2 reloaded copy into blocks 400..411
    std::vector<uint32_t> mtp_gpu_400(12);
    for (uint32_t i = 0; i < 12; ++i) mtp_gpu_400[i] = 400u + i;
    uint64_t op_mtp_ld = 0;
    require_api(perfuse_cuda_kv_load_async(handle, mtp_hslots.data(), 12, mtp_hgens.data(), 12,
                                           mtp_gpu_400.data(), 12, &op_mtp_ld), "load mtp kv+history 400");
    require(perfuse_cuda_kv_transfer_sync(handle, op_mtp_ld) == 1, "sync load mtp kv+history 400");
    const size_t tok_400_count = verify_restored_mtp(
        34, 400, "L2-reloaded MTP rounds (400..411) must match cold MTP rounds exactly");
    perfuse_cuda_checkpoint_free(handle, ckpt_mtp);
    perfuse_cuda_kv_host_free(handle, mtp_hslots.data(), 12, mtp_hgens.data(), 12);
    std::printf("[PASS] 3.0 bpw seq_id=0 MTP + back-to-back CoW (200..211 & 300..311) + L2 reload (400..411): 4 rounds (%zu tokens) x3 exact match!\n",
                tok_400_count);

    // ------------------------------------------------------------------------
    // 4b. 31K (31,272 tokens = 1,955 INT4 KV pages) + 61.6 MiB Checkpoint PCIe Bench & Exactness
    // ------------------------------------------------------------------------
    const uint32_t len_31k = 31272;
    const uint32_t pages_31k = (len_31k + block_size - 1) / block_size; // 1955 pages
    std::vector<uint32_t> prompt_31k(len_31k);
    for (uint32_t i = 0; i < len_31k; ++i) {
        prompt_31k[i] = static_cast<uint32_t>(500 + ((i * 131 + 17) % 30000));
    }
    std::vector<int32_t> bt_31k(num_kv_blocks);
    std::iota(bt_31k.begin(), bt_31k.end(), 0);

    auto t_pf0 = std::chrono::steady_clock::now();
    uint32_t first_31k = run_prefill(handle, 10, prompt_31k, bt_31k, 0, 2048, block_size);
    auto t_pf1 = std::chrono::steady_clock::now();
    double prefill_31k_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    // Time checkpoint save (D2D + checksum)
    auto t_sv0 = std::chrono::steady_clock::now();
    uint64_t ckpt_31k = 0;
    require_api(perfuse_cuda_checkpoint_save(handle, 10, len_31k, nullptr, 0, &ckpt_31k), "save ckpt 31k");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_31k) == PERFUSE_CUDA_CKPT_READY_GPU, "sync save 31k");
    auto t_sv1 = std::chrono::steady_clock::now();
    double ckpt_save_ms = std::chrono::duration<double, std::milli>(t_sv1 - t_sv0).count();

    // Pre-warm host slabs once (measure steady-state PCIe bandwidth without one-time OS page fault).
    std::vector<uint32_t> gpu_pages_31k(pages_31k);
    std::vector<uint32_t> host_slots_31k(pages_31k);
    std::vector<uint64_t> host_gens_31k(pages_31k, 0);
    std::iota(gpu_pages_31k.begin(), gpu_pages_31k.end(), 0u);
    std::iota(host_slots_31k.begin(), host_slots_31k.end(), 100u);

    uint64_t warmup_op = 0;
    require_api(perfuse_cuda_kv_offload_async(handle, gpu_pages_31k.data(), pages_31k,
                                              host_slots_31k.data(), pages_31k,
                                              host_gens_31k.data(), pages_31k, &warmup_op), "warmup kv offload");
    require(perfuse_cuda_kv_transfer_sync(handle, warmup_op) == 1, "sync warmup kv offload");

    // Measure steady-state Strata GPU-Assisted KV Offload (1,955 pages -> Host Pinned L2).
    auto t_kvo0 = std::chrono::steady_clock::now();
    uint64_t op_kvo = 0;
    require_api(perfuse_cuda_kv_offload_async(handle, gpu_pages_31k.data(), pages_31k,
                                              host_slots_31k.data(), pages_31k,
                                              host_gens_31k.data(), pages_31k, &op_kvo), "offload 31k kv");
    require(perfuse_cuda_kv_transfer_sync(handle, op_kvo) == 1, "sync offload 31k kv");
    auto t_kvo1 = std::chrono::steady_clock::now();
    double kv_offload_ms = std::chrono::duration<double, std::milli>(t_kvo1 - t_kvo0).count();
    double kv_total_bytes = static_cast<double>(pages_31k) * static_cast<double>(info.kv_page_bytes_gpu);
    double kv_offload_gbps = (kv_total_bytes / 1e9) / (kv_offload_ms / 1e3);

    // Measure Checkpoint D2H Offload (61.6 MiB -> Host Pinned L2).
    require(perfuse_cuda_checkpoint_offload_async(handle, ckpt_31k) == 1, "warmup ckpt offload");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_31k) == PERFUSE_CUDA_CKPT_READY_HOST, "sync warmup ckpt offload");
    require_api(perfuse_cuda_checkpoint_load_async(handle, ckpt_31k), "warmup ckpt load");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_31k) == PERFUSE_CUDA_CKPT_READY_GPU, "sync warmup ckpt load");

    auto t_cko0 = std::chrono::steady_clock::now();
    require(perfuse_cuda_checkpoint_offload_async(handle, ckpt_31k) == 1, "offload ckpt 31k");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_31k) == PERFUSE_CUDA_CKPT_READY_HOST, "sync offload ckpt 31k");
    auto t_cko1 = std::chrono::steady_clock::now();
    double ckpt_offload_ms = std::chrono::duration<double, std::milli>(t_cko1 - t_cko0).count();
    double ckpt_offload_gbps = (static_cast<double>(info.checkpoint_bytes) / 1e9) / (ckpt_offload_ms / 1e3);

    // Continue seq 10 on GPU to produce reference 8 greedy tokens after 31,272.
    std::vector<uint32_t> ref_31k = run_decode_steps(handle, 10, first_31k, len_31k, 8, bt_31k, block_size);
    perfuse_cuda_release_seq(handle, 10);

    // Clobber GPU KV pages with a different short prompt on blocks 0..15 + release.
    (void)run_prefill(handle, 11, prompt_b, bt_a_cold, 0, 128, block_size);
    perfuse_cuda_release_seq(handle, 11);

    // Measure Strata GPU-Assisted KV Reload (1,955 pages Host L2 -> GPU L1 + checksum + gen check).
    auto t_kvl0 = std::chrono::steady_clock::now();
    uint64_t op_kvl = 0;
    require_api(perfuse_cuda_kv_load_async(handle, host_slots_31k.data(), pages_31k,
                                           host_gens_31k.data(), pages_31k,
                                           gpu_pages_31k.data(), pages_31k, &op_kvl), "load 31k kv");
    require(perfuse_cuda_kv_transfer_sync(handle, op_kvl) == 1, "sync load 31k kv");
    auto t_kvl1 = std::chrono::steady_clock::now();
    double kv_load_ms = std::chrono::duration<double, std::milli>(t_kvl1 - t_kvl0).count();
    double kv_load_gbps = (kv_total_bytes / 1e9) / (kv_load_ms / 1e3);

    // Measure Checkpoint H2D Reload (61.6 MiB Host L2 -> GPU L1 + checksum) + Restore (D2D).
    auto t_ckl0 = std::chrono::steady_clock::now();
    require_api(perfuse_cuda_checkpoint_load_async(handle, ckpt_31k), "load ckpt 31k");
    require(perfuse_cuda_checkpoint_sync(handle, ckpt_31k) == PERFUSE_CUDA_CKPT_READY_GPU, "sync load ckpt 31k");
    auto t_ckl1 = std::chrono::steady_clock::now();
    double ckpt_load_ms = std::chrono::duration<double, std::milli>(t_ckl1 - t_ckl0).count();
    double ckpt_load_gbps = (static_cast<double>(info.checkpoint_bytes) / 1e9) / (ckpt_load_ms / 1e3);

    uint32_t tail_31k[2] = {prompt_31k[len_31k - 2], prompt_31k[len_31k - 1]};
    auto t_rs0 = std::chrono::steady_clock::now();
    require_api(perfuse_cuda_checkpoint_restore(handle, ckpt_31k, 20, len_31k, tail_31k, 2), "restore ckpt 31k");
    check_cuda(cudaDeviceSynchronize(), "sync restore");
    auto t_rs1 = std::chrono::steady_clock::now();
    double ckpt_restore_ms = std::chrono::duration<double, std::milli>(t_rs1 - t_rs0).count();

    std::vector<uint32_t> got_31k = run_decode_steps(handle, 20, first_31k, len_31k, 8, bt_31k, block_size);
    perfuse_cuda_release_seq(handle, 20);
    perfuse_cuda_checkpoint_free(handle, ckpt_31k);
    perfuse_cuda_kv_host_free(handle, host_slots_31k.data(), pages_31k, host_gens_31k.data(), pages_31k);

    for (size_t i = 0; i < ref_31k.size(); ++i) {
        if (got_31k[i] != ref_31k[i]) {
            throw std::runtime_error("31K reload token mismatch at step " + std::to_string(i) +
                                     ": got=" + std::to_string(got_31k[i]) + " ref=" + std::to_string(ref_31k[i]));
        }
    }

    const double total_l2_recover_ms = kv_load_ms + ckpt_load_ms + ckpt_restore_ms;
    std::printf("[PASS] 3.0 bpw 31K (31,272 tok = %u INT4+QSA+MTP pages, %.1f MiB KV + %.2f MiB Ckpt): 8/8 tokens exact match!\n",
                pages_31k, kv_total_bytes / (1024.0 * 1024.0),
                static_cast<double>(info.checkpoint_bytes) / (1024.0 * 1024.0));
    std::printf("  Cold 31K prefill : %.1f ms\n", prefill_31k_ms);
    std::printf("  Ckpt D2D save    : %.2f ms | D2D restore : %.2f ms\n", ckpt_save_ms, ckpt_restore_ms);
    std::printf("  Ckpt D2H offload : %.2f ms (%.2f GB/s) | H2D load+verify : %.2f ms (%.2f GB/s)\n",
                ckpt_offload_ms, ckpt_offload_gbps, ckpt_load_ms, ckpt_load_gbps);
    std::printf("  31K KV D2H gather: %.2f ms (%.2f GB/s) | H2D scatter+chk : %.2f ms (%.2f GB/s)\n",
                kv_offload_ms, kv_offload_gbps, kv_load_ms, kv_load_gbps);
    std::printf("  Total L2->L1 31K recovery: %.2f ms (%.1fx faster than cold 31K prefill!)\n",
                total_l2_recover_ms, prefill_31k_ms / total_l2_recover_ms);
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string model_dir;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
                model_dir = argv[++i];
            }
        }

        // Synthetic unit tests (always run)
        run_strata_kv_roundtrip(true, true, true);
        test_checkpoint_pool_roundtrip();
        test_checkpoint_cross_stream_zero_and_rollback();
        test_unaligned_cow_generation_and_overflow();
        test_subblock_tiered_strata_and_cow();

        // Real 3.0 bpw RTX 4090 verification (when --model is supplied)
        if (!model_dir.empty()) {
            test_real_qwen4_3bpw(model_dir);
        }

        std::printf("ALL STATE CACHE & STRATA I/O TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
