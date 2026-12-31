/*
Standalone unit & integration verification suite for Qwen4 GPU-autonomous
dynamic Clock-LRU MoE expert hot-slot cache (pkg/backend_cuda/csrc/qwen4_moe_cache.cuh).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target perfuse_cuda_ops check_moe_cache
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_moe_cache
*/

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"
#include "qwen4_moe_cache.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace perfuse_test;
using namespace qwen4_moe_cache;

// Simulates an indirect-addressed MoE consumer reading gate/up/down trellis
// buffers solely through ExpertPtrTable.trellis[e] and producing a deterministic
// per-route 64-bit FNV-1a-style checksum of all words across gate/up/down.
__global__ void verify_consumer_checksum_kernel(
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ ptr_gate,
    const uint32_t* const* __restrict__ ptr_up,
    const uint32_t* const* __restrict__ ptr_down,
    const uint32_t* __restrict__ gate_bytes,
    const uint32_t* __restrict__ up_bytes,
    const uint32_t* __restrict__ down_bytes,
    uint64_t* __restrict__ out_hashes,
    int num_routes
) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_routes) return;
    const int32_t e = topk_idx[r];

    auto hash_words = [](uint64_t h, const uint32_t* p, uint32_t nbytes) {
        const uint32_t n = nbytes >> 2;
        for (uint32_t i = 0; i < n; ++i) {
            h ^= static_cast<uint64_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    };

    uint64_t h = 14695981039346656037ULL;
    h = hash_words(h, ptr_gate[e], gate_bytes[e]);
    h = hash_words(h, ptr_up[e],   up_bytes[e]);
    h = hash_words(h, ptr_down[e], down_bytes[e]);
    out_hashes[r] = h;
}

uint64_t ref_expert_checksum(
    const std::vector<uint32_t>& gate,
    const std::vector<uint32_t>& up,
    const std::vector<uint32_t>& down
) {
    auto hash_words = [](uint64_t h, const std::vector<uint32_t>& v) {
        for (uint32_t w : v) {
            h ^= static_cast<uint64_t>(w);
            h *= 1099511628211ULL;
        }
        return h;
    };
    uint64_t h = 14695981039346656037ULL;
    h = hash_words(h, gate);
    h = hash_words(h, up);
    h = hash_words(h, down);
    return h;
}

// Host-pinned mapped buffer helper for unit tests.
struct MappedHostBuf {
    void* host_ptr = nullptr;
    void* dev_ptr = nullptr;
    size_t bytes = 0;

    MappedHostBuf() = default;
    ~MappedHostBuf() { reset(); }
    MappedHostBuf(const MappedHostBuf&) = delete;
    MappedHostBuf& operator=(const MappedHostBuf&) = delete;

    void reset() {
        if (host_ptr) { cudaFreeHost(host_ptr); host_ptr = nullptr; }
        dev_ptr = nullptr;
        bytes = 0;
    }

    void alloc(size_t nbytes) {
        reset();
        if (nbytes == 0) return;
        check_cuda(cudaHostAlloc(&host_ptr, nbytes, cudaHostAllocMapped), "cudaHostAllocMapped");
        check_cuda(cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0), "cudaHostGetDevicePointer");
        bytes = nbytes;
    }
};

// Reusable unit-test fixture hosting E experts with optional pinned-resident
// GPU experts and dynamic mapped-host experts of arbitrary 16B-aligned sizes.
struct MockExpertLayer {
    int E = 0;
    int num_gpu_slots = 0;
    std::vector<bool> is_dynamic;
    std::vector<uint32_t> gate_bytes, up_bytes, down_bytes;
    std::vector<std::vector<uint32_t>> ref_gate, ref_up, ref_down;
    std::vector<uint64_t> ref_hashes;

    MappedHostBuf host_backing;
    DevBuf pinned_gpu_backing;
    std::vector<const uint32_t*> host_gate_dev, host_up_dev, host_down_dev;
    std::vector<const uint32_t*> init_ptr_gate, init_ptr_up, init_ptr_down;

    DevBuf d_ptr_gate, d_ptr_up, d_ptr_down;
    DevBuf d_gate_bytes, d_up_bytes, d_down_bytes;
    MoeExpertCacheLayer cache;
    MoeExpertCacheScratch scratch;

    void init(
        int num_experts,
        int gpu_slots,
        const std::vector<bool>& dyn_mask,
        const std::vector<uint32_t>& g_bytes,
        const std::vector<uint32_t>& u_bytes,
        const std::vector<uint32_t>& d_bytes,
        const std::vector<uint32_t>& initial_hot,
        cudaStream_t stream,
        uint32_t seed = 42u
    ) {
        E = num_experts;
        num_gpu_slots = gpu_slots;
        is_dynamic = dyn_mask;
        gate_bytes = g_bytes;
        up_bytes = u_bytes;
        down_bytes = d_bytes;

        std::mt19937 rng(seed);
        ref_gate.resize(E);
        ref_up.resize(E);
        ref_down.resize(E);
        ref_hashes.resize(E);

        size_t total_host = 0, total_pinned_gpu = 0;
        for (int e = 0; e < E; ++e) {
            auto fill_vec = [&](std::vector<uint32_t>& v, uint32_t nb, uint32_t tag) {
                v.resize(nb >> 2);
                for (size_t i = 0; i < v.size(); ++i) {
                    v[i] = (static_cast<uint32_t>(e) << 24) ^ (tag << 20) ^ rng();
                }
            };
            fill_vec(ref_gate[e], gate_bytes[e], 1u);
            fill_vec(ref_up[e],   up_bytes[e],   2u);
            fill_vec(ref_down[e], down_bytes[e], 3u);
            ref_hashes[e] = ref_expert_checksum(ref_gate[e], ref_up[e], ref_down[e]);

            const size_t seg = align_up_256(gate_bytes[e]) +
                               align_up_256(up_bytes[e]) +
                               align_up_256(down_bytes[e]);
            if (is_dynamic[e]) total_host += seg;
            else total_pinned_gpu += seg;
        }

        host_backing.alloc(total_host);
        if (total_pinned_gpu > 0) pinned_gpu_backing.alloc(total_pinned_gpu);

        host_gate_dev.assign(E, nullptr);
        host_up_dev.assign(E, nullptr);
        host_down_dev.assign(E, nullptr);
        init_ptr_gate.assign(E, nullptr);
        init_ptr_up.assign(E, nullptr);
        init_ptr_down.assign(E, nullptr);

        size_t host_off = 0, gpu_off = 0;
        for (int e = 0; e < E; ++e) {
            const size_t ag = align_up_256(gate_bytes[e]);
            const size_t au = align_up_256(up_bytes[e]);
            const size_t ad = align_up_256(down_bytes[e]);
            if (is_dynamic[e]) {
                auto* hb = static_cast<uint8_t*>(host_backing.host_ptr) + host_off;
                auto* db = static_cast<uint8_t*>(host_backing.dev_ptr) + host_off;
                std::memcpy(hb,           ref_gate[e].data(), gate_bytes[e]);
                std::memcpy(hb + ag,      ref_up[e].data(),   up_bytes[e]);
                std::memcpy(hb + ag + au, ref_down[e].data(), down_bytes[e]);
                host_gate_dev[e] = reinterpret_cast<const uint32_t*>(db);
                host_up_dev[e]   = reinterpret_cast<const uint32_t*>(db + ag);
                host_down_dev[e] = reinterpret_cast<const uint32_t*>(db + ag + au);
                init_ptr_gate[e] = host_gate_dev[e];
                init_ptr_up[e]   = host_up_dev[e];
                init_ptr_down[e] = host_down_dev[e];
                host_off += ag + au + ad;
            } else {
                auto* db = pinned_gpu_backing.as<uint8_t>() + gpu_off;
                check_cuda(cudaMemcpyAsync(db,           ref_gate[e].data(), gate_bytes[e], cudaMemcpyHostToDevice, stream), "upload pinned gate");
                check_cuda(cudaMemcpyAsync(db + ag,      ref_up[e].data(),   up_bytes[e],   cudaMemcpyHostToDevice, stream), "upload pinned up");
                check_cuda(cudaMemcpyAsync(db + ag + au, ref_down[e].data(), down_bytes[e], cudaMemcpyHostToDevice, stream), "upload pinned down");
                init_ptr_gate[e] = reinterpret_cast<const uint32_t*>(db);
                init_ptr_up[e]   = reinterpret_cast<const uint32_t*>(db + ag);
                init_ptr_down[e] = reinterpret_cast<const uint32_t*>(db + ag + au);
                gpu_off += ag + au + ad;
            }
        }

        d_ptr_gate.upload(init_ptr_gate, stream);
        d_ptr_up.upload(init_ptr_up, stream);
        d_ptr_down.upload(init_ptr_down, stream);
        d_gate_bytes.upload(gate_bytes, stream);
        d_up_bytes.upload(up_bytes, stream);
        d_down_bytes.upload(down_bytes, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync mock uploads");

        cache.init(
            E, num_gpu_slots,
            host_gate_dev, host_up_dev, host_down_dev,
            gate_bytes, up_bytes, down_bytes,
            d_ptr_gate.as<const uint32_t*>(),
            d_ptr_up.as<const uint32_t*>(),
            d_ptr_down.as<const uint32_t*>(),
            initial_hot,
            0, // budget unchecked for unit fixtures
            stream);
        scratch.ensure(MAX_EXPERTS);
        check_cuda(cudaStreamSynchronize(stream), "sync cache init");
    }

    // Verifies global cache invariants across every expert and hot slot.
    void verify_invariants(cudaStream_t stream, const std::string& ctx) const {
        const auto v = cache.view();
        std::vector<int32_t> v2g(E), g2v(num_gpu_slots);
        std::vector<const uint32_t*> pg(E), pu(E), pd(E);
        check_cuda(cudaMemcpyAsync(v2g.data(), v.virt_to_gpu, E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "dl v2g");
        check_cuda(cudaMemcpyAsync(g2v.data(), v.gpu_to_virt, num_gpu_slots * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "dl g2v");
        check_cuda(cudaMemcpyAsync(pg.data(), v.ptr_gate, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost, stream), "dl pg");
        check_cuda(cudaMemcpyAsync(pu.data(), v.ptr_up,   E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost, stream), "dl pu");
        check_cuda(cudaMemcpyAsync(pd.data(), v.ptr_down, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost, stream), "dl pd");
        check_cuda(cudaStreamSynchronize(stream), "sync verify_invariants");

        for (int s = 0; s < num_gpu_slots; ++s) {
            const int32_t e = g2v[s];
            if (e >= 0) {
                require(e < E && is_dynamic[e], ctx + ": non-dynamic expert occupies hot slot");
                require(v2g[e] == s, ctx + ": g2v/v2g bijection mismatch");
            }
        }
        for (int e = 0; e < E; ++e) {
            if (!is_dynamic[e]) {
                require(v2g[e] == -1, ctx + ": pinned expert mapped to dynamic slot");
                require(pg[e] == init_ptr_gate[e] && pu[e] == init_ptr_up[e] && pd[e] == init_ptr_down[e],
                        ctx + ": pinned expert pointer mutated");
                continue;
            }
            const int32_t s = v2g[e];
            if (s < 0) {
                require(pg[e] == host_gate_dev[e] && pu[e] == host_up_dev[e] && pd[e] == host_down_dev[e],
                        ctx + ": cold/evicted expert pointer not restored to mapped host");
            } else {
                require(s < num_gpu_slots && g2v[s] == e, ctx + ": v2g/g2v inverse mismatch");
                const uint8_t* slot_base = v.gpu_slots + static_cast<size_t>(s) * v.slot_stride_bytes;
                const uint8_t* exp_g = slot_base;
                const uint8_t* exp_u = slot_base + align_up_256(gate_bytes[e]);
                const uint8_t* exp_d = exp_u + align_up_256(up_bytes[e]);
                require(pg[e] == reinterpret_cast<const uint32_t*>(exp_g) &&
                        pu[e] == reinterpret_cast<const uint32_t*>(exp_u) &&
                        pd[e] == reinterpret_cast<const uint32_t*>(exp_d),
                        ctx + ": resident expert pointer does not match aligned hot slot");
            }
        }
    }

    uint32_t read_promote_count(cudaStream_t stream) const {
        uint32_t cnt = 0;
        check_cuda(cudaMemcpyAsync(&cnt, scratch.d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "dl count");
        check_cuda(cudaStreamSynchronize(stream), "sync count");
        return cnt;
    }

    std::vector<int32_t> read_v2g(cudaStream_t stream) const {
        std::vector<int32_t> v(E);
        check_cuda(cudaMemcpyAsync(v.data(), cache.virt_to_gpu, E * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "dl v2g");
        check_cuda(cudaStreamSynchronize(stream), "sync v2g");
        return v;
    }

    void run_consumer_and_check(const std::vector<int32_t>& routes, DevBuf& d_routes,
                                DevBuf& d_hashes, cudaStream_t stream, const std::string& ctx) {
        const int n = static_cast<int>(routes.size());
        verify_consumer_checksum_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            d_routes.as<int32_t>(),
            d_ptr_gate.as<const uint32_t*>(),
            d_ptr_up.as<const uint32_t*>(),
            d_ptr_down.as<const uint32_t*>(),
            d_gate_bytes.as<uint32_t>(),
            d_up_bytes.as<uint32_t>(),
            d_down_bytes.as<uint32_t>(),
            d_hashes.as<uint64_t>(),
            n);
        check_cuda(cudaGetLastError(), "verify_consumer_checksum_kernel");
        auto got = d_hashes.download<uint64_t>(routes.size(), stream);
        for (size_t i = 0; i < routes.size(); ++i) {
            require(got[i] == ref_hashes[routes[i]],
                    ctx + ": consumer checksum mismatch at route " + std::to_string(i) +
                    " expert " + std::to_string(routes[i]));
        }
    }
};

// Test 1: Warm-fill hit, pinned resident passthrough, cold miss promote,
// Clock-LRU second-chance eviction, and immediate victim pointer restoration.
void test_hit_miss_clock_lru_and_victim_restore(cudaStream_t stream) {
    const int E = 8;
    const int S = 3;
    // Experts 0..5 are dynamic; experts 6..7 are permanently GPU-resident.
    std::vector<bool> dyn = {true, true, true, true, true, true, false, false};
    std::vector<uint32_t> gb(E, 1024), ub(E, 1024), db(E, 1024);
    // Warm-fill slots 0, 1, 2 with experts {0, 1, 2} (ref_bits initialized to 1).
    std::vector<uint32_t> init_hot = {0, 1, 2};

    MockExpertLayer mock;
    mock.init(E, S, dyn, gb, ub, db, init_hot, stream, 101u);
    mock.verify_invariants(stream, "t1 init");

    DevBuf d_routes, d_hashes;
    d_hashes.alloc(16 * sizeof(uint64_t));

    // Step 1: Hit warm-filled experts {0, 2} + permanently resident expert {6}.
    // Expect 0 promotions and bit-exact reads.
    {
        std::vector<int32_t> routes = {0, 2, 6, 0};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t1 step1");
        require(mock.read_promote_count(stream) == 0u, "t1 step1 expected 0 promotes on hit");
        mock.verify_invariants(stream, "t1 step1");
    }

    // Step 2: Miss expert {3} while pinning {0, 2} (slots 0 & 2 pinned in cur_epoch).
    // Only slot 1 (holding expert 1) is unpinned -> Clock-LRU must evict expert 1,
    // restore expert 1 pointers to mapped host, and promote expert 3 into slot 1.
    {
        std::vector<int32_t> routes = {0, 2, 3};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t1 step2");
        require(mock.read_promote_count(stream) == 1u, "t1 step2 expected 1 promote");
        auto v2g = mock.read_v2g(stream);
        require(v2g[1] == -1 && v2g[3] == 1 && v2g[0] == 0 && v2g[2] == 2,
                "t1 step2 unexpected slot assignment");
        mock.verify_invariants(stream, "t1 step2");
    }

    // Step 3: Verify Clock-LRU second chance!
    // Right now slots 0, 1, 2 hold {0, 3, 2} with ref_bits={1, 1, 1} and hand=2.
    // Request {4}: hand scans slot 2 (clears ref->0), slot 0 (clears ref->0),
    // slot 1 (clears ref->0), then evicts slot 2 (expert 2)! Hand becomes 0.
    {
        std::vector<int32_t> routes = {4};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t1 step3");
        auto v2g = mock.read_v2g(stream);
        require(v2g[2] == -1 && v2g[4] == 2, "t1 step3 expected clock second-chance eviction of slot 2");
        mock.verify_invariants(stream, "t1 step3");
    }

    // Step 4: Now ref_bits for slot 0 (exp 0) and slot 1 (exp 3) are 0, slot 2 (exp 4) is 1, hand=0.
    // Touch expert 0 (gives slot 0 ref_bit=1 and pins it) and miss expert 5.
    // Clock skips pinned slot 0, sees slot 1 has ref_bit==0 -> evicts expert 3 (NOT expert 4).
    {
        std::vector<int32_t> routes = {0, 5, 7};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t1 step4");
        auto v2g = mock.read_v2g(stream);
        require(v2g[3] == -1 && v2g[5] == 1 && v2g[0] == 0 && v2g[4] == 2,
                "t1 step4 expected eviction of cold ref=0 slot 1");
        mock.verify_invariants(stream, "t1 step4");
    }

    // Step 5: Verify evicted expert {1} can still be read losslessly even if max_promotes=0.
    {
        std::vector<int32_t> routes = {1, 2, 3};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()), 0);
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t1 step5");
        require(mock.read_promote_count(stream) == 0u, "t1 step5 max_promotes=0 must not promote");
        mock.verify_invariants(stream, "t1 step5");
    }

    std::printf("[PASS] test_hit_miss_clock_lru_and_victim_restore\n");
}

// Test 2: When all hot slots are pinned in the current step, remaining cold
// misses gracefully skip promotion and read via mapped host pointers losslessly.
void test_all_slots_pinned_lossless_fallback(cudaStream_t stream) {
    const int E = 6;
    const int S = 2;
    std::vector<bool> dyn(E, true);
    std::vector<uint32_t> gb(E, 512), ub(E, 768), db(E, 1024);
    std::vector<uint32_t> init_hot = {0, 1};

    MockExpertLayer mock;
    mock.init(E, S, dyn, gb, ub, db, init_hot, stream, 202u);

    DevBuf d_routes, d_hashes;
    d_hashes.alloc(16 * sizeof(uint64_t));

    // Case A: Both hot slots {0, 1} are active + 3 cold misses {2, 3, 4}.
    // All 2 slots are pinned -> 0 promotions, {2, 3, 4} fall back to zero-copy.
    {
        std::vector<int32_t> routes = {0, 1, 2, 3, 4, 2};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t2 caseA");
        require(mock.read_promote_count(stream) == 0u, "t2 caseA expected 0 promotes when all slots pinned");
        auto v2g = mock.read_v2g(stream);
        require(v2g[0] == 0 && v2g[1] == 1 && v2g[2] == -1 && v2g[3] == -1 && v2g[4] == -1,
                "t2 caseA unexpected residency");
        mock.verify_invariants(stream, "t2 caseA");
    }

    // Case B: 1 hot slot {0} pinned + 1 unpinned slot {1} + 3 cold misses {2, 3, 5}.
    // Exactly 1 cold expert gets promoted into slot 1; victim {1} restored to host;
    // remaining 2 cold experts stay on mapped host with bit-exact consumer reads.
    {
        std::vector<int32_t> routes = {0, 2, 3, 5};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, mock.cache.view(), mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t2 caseB");
        require(mock.read_promote_count(stream) == 1u, "t2 caseB expected exactly 1 promote");
        auto v2g = mock.read_v2g(stream);
        require(v2g[0] == 0 && v2g[1] == -1, "t2 caseB expected expert 0 kept and expert 1 evicted");
        int newly_resident = (v2g[2] >= 0) + (v2g[3] >= 0) + (v2g[5] >= 0);
        require(newly_resident == 1, "t2 caseB expected exactly 1 promoted cold expert");
        mock.verify_invariants(stream, "t2 caseB");
    }

    std::printf("[PASS] test_all_slots_pinned_lossless_fallback\n");
}

// Test 3: Mixed EXL3 bitrates (2.0..6.0 bpw) with non-256B-multiple 16B-aligned
// sizes, verifying 256B alignment, cooperative multi-CTA copy (count=1,3,8 < 64),
// and grid-strided copy loop (count=72 > PROMOTE_COPY_GRID=64).
void test_mixed_bitrates_alignment_and_copy_grid_paths(cudaStream_t stream) {
    const int E = 80;
    const int S = 74;
    std::vector<bool> dyn(E, true);
    dyn[78] = false;
    dyn[79] = false;

    // Varying sizes emulating mixed EXL3 bitrates (2.0..6.0 bpw) including sizes
    // that are 16B-aligned but NOT 256B-aligned to exercise align_up_256 padding.
    // Experts 0..3 exceed 256 KiB (64 CTAs * 256 threads * 16B) so multi-CTA
    // cooperative copy (count=1 and count=3) exercises multiple strided loop iterations
    // across every participating CTA.
    std::vector<uint32_t> gb(E), ub(E), db(E);
    const uint32_t patterns[5] = {400u, 1024u, 1552u, 2304u, 3344u};
    for (int e = 0; e < E; ++e) {
        gb[e] = patterns[e % 5];
        ub[e] = patterns[(e + 2) % 5];
        db[e] = patterns[(e + 4) % 5];
    }
    for (int e = 0; e < 4; ++e) {
        gb[e] = 328080u + static_cast<uint32_t>(e) * 4096u; // > 256 KiB, 16B-aligned, non-256B-aligned
        ub[e] = 278672u + static_cast<uint32_t>(e) * 4096u;
        db[e] = 393488u + static_cast<uint32_t>(e) * 4096u;
    }

    MockExpertLayer mock;
    mock.init(E, S, dyn, gb, ub, db, {}, stream, 303u);
    const auto v = mock.cache.view();
    require((v.slot_stride_bytes % SLOT_ALIGN) == 0, "t3 slot_stride must be 256B-aligned");
    for (int e = 0; e < E; ++e) {
        if (!dyn[e]) continue;
        const size_t uo = align_up_256(gb[e]);
        const size_t doff = uo + align_up_256(ub[e]);
        require((uo % SLOT_ALIGN) == 0 && (doff % SLOT_ALIGN) == 0, "t3 sub-offsets not 256B-aligned");
        require(uo >= gb[e] && doff >= uo + ub[e] && doff + db[e] <= v.slot_stride_bytes,
                "t3 slot layout overlap or overflow");
    }

    DevBuf d_routes, d_hashes;
    d_hashes.alloc(static_cast<size_t>(E) * sizeof(uint64_t));

    // Sub-test A: count = 1 (all 64 CTAs cooperate on 1 expert).
    {
        std::vector<int32_t> routes = {0};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, v, mock.scratch, d_routes.as<int32_t>(), 1);
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t3 count=1");
        require(mock.read_promote_count(stream) == 1u, "t3 count=1 promote mismatch");
        mock.verify_invariants(stream, "t3 count=1");
    }

    // Sub-test B: count = 3 (64 CTAs split unevenly: 22/21/21).
    {
        std::vector<int32_t> routes = {1, 2, 3};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, v, mock.scratch, d_routes.as<int32_t>(), 3);
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t3 count=3");
        require(mock.read_promote_count(stream) == 3u, "t3 count=3 promote mismatch");
        mock.verify_invariants(stream, "t3 count=3");
    }

    // Sub-test C: count = 70 (> PROMOTE_COPY_GRID = 64 -> strided CTA loop).
    {
        std::vector<int32_t> routes;
        for (int e = 4; e < 74; ++e) routes.push_back(e);
        routes.push_back(78); // pinned resident
        routes.push_back(79); // pinned resident
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, v, mock.scratch,
                               d_routes.as<int32_t>(), static_cast<int>(routes.size()));
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t3 count=70");
        require(mock.read_promote_count(stream) == 70u, "t3 count=70 promote mismatch");
        mock.verify_invariants(stream, "t3 count=70");
    }

    // Sub-test D: Evict 4 experts and promote {74, 75, 76, 77}.
    {
        std::vector<int32_t> routes = {74, 75, 76, 77};
        d_routes.upload(routes, stream);
        launch_promote_experts(stream, v, mock.scratch, d_routes.as<int32_t>(), 4);
        mock.run_consumer_and_check(routes, d_routes, d_hashes, stream, "t3 evict4");
        require(mock.read_promote_count(stream) == 4u, "t3 evict4 promote mismatch");
        mock.verify_invariants(stream, "t3 evict4");
    }

    std::printf("[PASS] test_mixed_bitrates_alignment_and_copy_grid_paths\n");
}

// Test 4: CUDA Graph capture + 24 dynamic replays exercising hits, misses,
// Clock-LRU evictions, re-promotions, and pin-full zero-copy fallback without
// ever re-capturing the graph.
void test_cuda_graph_capture_and_multistep_replay(cudaStream_t stream) {
    const int E = 16;
    const int S = 4;
    const int K = 6; // K > S so every step can trigger both promotion and zero-copy fallback!
    std::vector<bool> dyn(E, true);
    dyn[14] = false;
    dyn[15] = false;

    std::vector<uint32_t> gb(E), ub(E), db(E);
    for (int e = 0; e < E; ++e) {
        gb[e] = 512u + static_cast<uint32_t>((e % 4) * 272u);
        ub[e] = 512u + static_cast<uint32_t>(((e + 1) % 4) * 272u);
        db[e] = 512u + static_cast<uint32_t>(((e + 2) % 4) * 272u);
    }

    MockExpertLayer mock;
    mock.init(E, S, dyn, gb, ub, db, {0, 1, 2, 3}, stream, 404u);

    DevBuf d_routes, d_hashes;
    d_routes.alloc(K * sizeof(int32_t));
    d_hashes.alloc(K * sizeof(uint64_t));

    // Capture a single CUDA Graph: launch_promote_experts -> indirect consumer.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
    launch_promote_experts(stream, mock.cache.view(), mock.scratch, d_routes.as<int32_t>(), K);
    verify_consumer_checksum_kernel<<<1, 32, 0, stream>>>(
        d_routes.as<int32_t>(),
        mock.d_ptr_gate.as<const uint32_t*>(),
        mock.d_ptr_up.as<const uint32_t*>(),
        mock.d_ptr_down.as<const uint32_t*>(),
        mock.d_gate_bytes.as<uint32_t>(),
        mock.d_up_bytes.as<uint32_t>(),
        mock.d_down_bytes.as<uint32_t>(),
        d_hashes.as<uint64_t>(),
        K);
    check_cuda(cudaGetLastError(), "capture consumer");
    check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");

    std::mt19937 rng(909u);
    uint64_t total_promotes = 0;
    for (int step = 0; step < 24; ++step) {
        std::vector<int32_t> routes(K);
        if (step % 4 == 0) {
            // Burst of 6 cold/mixed dynamic experts exceeding S=4 slots.
            for (int k = 0; k < K; ++k) routes[k] = (step + k * 2) % 14;
        } else if (step % 4 == 1) {
            // High locality: repeat 2 dynamic experts + pinned experts {14, 15}.
            routes = {step % 14, (step + 1) % 14, step % 14, 14, 15, (step + 1) % 14};
        } else {
            for (int k = 0; k < K; ++k) routes[k] = static_cast<int32_t>(rng() % E);
        }
        d_routes.upload(routes, stream);
        check_cuda(cudaGraphLaunch(exec, stream), "replay graph");
        auto got = d_hashes.download<uint64_t>(K, stream);
        for (int k = 0; k < K; ++k) {
            require(got[k] == mock.ref_hashes[routes[k]],
                    "t4 step " + std::to_string(step) + " route " + std::to_string(k) + " checksum mismatch");
        }
        total_promotes += mock.read_promote_count(stream);
        mock.verify_invariants(stream, "t4 step " + std::to_string(step));
    }
    require(total_promotes > 0, "t4 expected dynamic promotions during CUDA Graph replay");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    std::printf("[PASS] test_cuda_graph_capture_and_multistep_replay (total_promotes=%llu)\n",
                static_cast<unsigned long long>(total_promotes));
}

// ============================================================================
// Test 5: End-to-End Qwen4 EXL3 Integration Test via libperfuse_cuda_ops.so
// Compares offload_mib == 0 (all-GPU baseline) vs offload_mib > 0 (dynamic
// Clock-LRU expert cache active) across prefill + multi-step CUDA Graph decode
// with mixed EXL3 bitrates, asserting bit-exact tokens & exported hidden states.
// ============================================================================

struct TinyQwen4Fixture {
    uint64_t handle = 0;
    PerfuseCudaModelConfig mcfg{};
    PerfuseCudaQwen4Config qcfg{};
    uint32_t block_size = 16;
    uint32_t num_kv_blocks = 96;

    ~TinyQwen4Fixture() {
        if (handle) perfuse_cuda_destroy(handle);
    }

    std::pair<uint32_t, std::vector<uint16_t>> step_single(
        uint64_t seq_id, const std::vector<uint32_t>& toks, uint32_t& ctx_len
    ) {
        std::vector<uint32_t> positions;
        std::vector<int32_t> slot_mapping;
        positions.reserve(toks.size());
        slot_mapping.reserve(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            uint32_t pos = ctx_len++;
            positions.push_back(pos);
            slot_mapping.push_back(static_cast<int32_t>(pos));
        }
        std::vector<uint32_t> query_starts = {0u, static_cast<uint32_t>(toks.size())};
        std::vector<uint32_t> context_lens = {ctx_len};
        std::vector<uint64_t> seq_ids = {seq_id};
        const uint32_t max_blk = (ctx_len + block_size - 1u) / block_size;
        std::vector<int32_t> block_tables(max_blk);
        for (uint32_t b = 0; b < max_blk; ++b) block_tables[b] = static_cast<int32_t>(b);
        std::vector<uint32_t> sample_indices = {static_cast<uint32_t>(toks.size() - 1)};
        PerfuseCudaSamplingParams sp{};
        sp.temperature = 0.0f;
        sp.top_p = 1.0f;
        sp.repetition_penalty = 1.0f;

        uint32_t slot = 0;
        require_api(perfuse_cuda_submit_step(
            handle,
            toks.data(), toks.size(),
            nullptr, 0,
            positions.data(), positions.size(),
            slot_mapping.data(), slot_mapping.size(),
            query_starts.data(), query_starts.size(),
            context_lens.data(), context_lens.size(),
            seq_ids.data(), seq_ids.size(),
            block_tables.data(), block_tables.size(), max_blk,
            sample_indices.data(), sample_indices.size(),
            seq_ids.data(), seq_ids.size(),
            &sp, 1,
            nullptr, 0,
            &slot), "e2e submit_step");

        uint32_t out_tok = 0;
        require_api(perfuse_cuda_collect_step(handle, slot, &out_tok, 1), "e2e collect_step");

        const size_t hc_h = static_cast<size_t>(qcfg.hc_count) * mcfg.hidden_size;
        std::vector<uint16_t> hidden(toks.size() * hc_h, 0);
        uint32_t rows = 0;
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(
            handle, mcfg.num_hidden_layers - 1u, hidden.data(), hidden.size(), &rows), "e2e copy_exported_hidden");
        require(rows == toks.size(), "e2e exported rows mismatch");
        return {out_tok, std::move(hidden)};
    }
};

void test_e2e_qwen4_offload_dynamic_cache_equivalence() {
    // Sizing for 4-layer (3 GDN + 1 Full Attention) mixed-bitrate EXL3 model:
    //   embed_tokens = 256 * 512 * 2 = 256 KiB (0.25 MiB)
    //   per-expert (H=512, MOE_I=512, words=16..40): {96,144,192,240} KiB
    //   per-layer (8 experts) = 1344 KiB; total across 4 layers = 5376 KiB.
    // With offload_mib = 2 (target = 1792 KiB):
    //   target / 4 = 448 KiB >= max_expert (240 KiB), and
    //   spare = 3584 KiB >= 2 * 1344 KiB + table_bytes -> max_batch=2048 enables
    //   real layer staging (`staging_bytes > 0`) alongside per-layer dynamic hot slots!
    auto build_sized = [](uint32_t offload_mib, uint32_t max_batch) {
        auto f = std::make_unique<TinyQwen4Fixture>();
        f->mcfg = {};
        f->mcfg.vocab_size = 256;
        f->mcfg.hidden_size = 512;
        f->mcfg.intermediate_size = 512;
        f->mcfg.num_hidden_layers = 4;
        f->mcfg.num_attention_heads = 4;
        f->mcfg.num_key_value_heads = 2;
        f->mcfg.head_dim = 128;
        f->mcfg.max_seq_len = 1280;
        f->mcfg.rope_theta = 1000000.0f;
        f->mcfg.rms_norm_eps = 1e-6f;

        f->qcfg = {};
        f->qcfg.layer_is_full_mask = 0x8ULL; // Layer 3 is full attention
        f->qcfg.hc_count = 4;
        f->qcfg.hc_lowrank = 64;
        f->qcfg.linear_conv_kernel_dim = 4;
        f->qcfg.linear_num_key_heads = 2;
        f->qcfg.linear_num_value_heads = 2;
        f->qcfg.linear_key_head_dim = 128;
        f->qcfg.linear_value_head_dim = 128;
        f->qcfg.num_experts = 8;
        f->qcfg.num_experts_per_tok = 2;
        f->qcfg.moe_intermediate_size = 512;
        f->qcfg.shared_expert_intermediate_size = 256;
        f->qcfg.rotary_dim = 64;
        f->qcfg.indexer_n_heads = 4;
        f->qcfg.indexer_kv_heads = 1;
        f->qcfg.indexer_head_dim = 128;
        f->qcfg.indexer_budget = 1280;
        f->qcfg.indexer_compress_ratio = 4;
        f->qcfg.ple_layer_idx = -1;
        f->qcfg.output_gate_sigmoid = 1;
        f->qcfg.mrope_h = 10;
        f->qcfg.mrope_w = 10;
        f->qcfg.mrope_t = 12;

        require_api(perfuse_cuda_create(&f->mcfg, &f->handle), "e2e create");
        require_api(perfuse_cuda_configure_exl3(f->handle), "e2e exl3");
        require_api(perfuse_cuda_configure_qwen4(f->handle, &f->qcfg, nullptr, 0), "e2e qwen4");

        const int64_t H = f->mcfg.hidden_size;
        const int64_t MOE_I = f->qcfg.moe_intermediate_size;
        const uint32_t L = f->mcfg.num_hidden_layers;
        const uint32_t E = f->qcfg.num_experts;
        auto expert_words = [](uint32_t e) -> int64_t {
            static const int64_t kWords[4] = {16, 24, 32, 40};
            return kWords[e % 4];
        };

        if (offload_mib > 0) {
            std::vector<uint64_t> exp_bytes(L * E);
            std::vector<uint32_t> exp_order(L * E);
            for (uint32_t l = 0; l < L; ++l) {
                for (uint32_t e = 0; e < E; ++e) {
                    const int64_t w = expert_words(e);
                    const uint64_t mat_bytes =
                        static_cast<uint64_t>((H / 16) * (MOE_I / 16) * w) * 2ULL;
                    exp_bytes[l * E + e] = 3ULL * mat_bytes;
                    exp_order[l * E + e] = (e + l) % E;
                }
            }
            require_api(perfuse_cuda_plan_qwen4_offload(
                f->handle, offload_mib, max_batch,
                exp_bytes.data(), exp_bytes.size(),
                exp_order.data(), exp_order.size()), "e2e plan_qwen4_offload");
        }

        std::mt19937 rng(777u);
        std::normal_distribution<float> norm(0.0f, 0.12f);
        auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> shape,
                            float scale = 1.0f, float bias = 0.0f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = half_to_bits(__float2half(bias + scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                f->handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                1u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_f16 " + name);
        };

        const int64_t HC = f->qcfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = f->qcfg.hc_lowrank;
        const int64_t NH = f->mcfg.num_attention_heads;
        const int64_t NKV = f->mcfg.num_key_value_heads;
        const int64_t D = f->mcfg.head_dim;
        const int64_t V = f->mcfg.vocab_size;
        const int64_t NK = f->qcfg.linear_num_key_heads;
        const int64_t NV = f->qcfg.linear_num_value_heads;
        const int64_t DK = f->qcfg.linear_key_head_dim;
        const int64_t DV = f->qcfg.linear_value_head_dim;
        const int64_t fdim_qkv = 2 * NK * DK + NV * DV;
        const int64_t v_dim = NV * DV;
        const int64_t SH_I = f->qcfg.shared_expert_intermediate_size;

        auto load_hc = [&](const std::string& pfx, bool with_inject) {
            load_f16(pfx + ".hc_norm.weight", {HC_H}, 0.1f, 0.0f);
            load_f16(pfx + ".input_mix_weight_down.weight", {RANK, HC_H}, 0.2f);
            load_f16(pfx + ".input_mix_weight_up.weight", {HC_H, RANK}, 0.2f);
            if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, HC_H}, 0.2f);
        };
        auto load_moe = [&](const std::string& p) {
            load_f16(p + "mlp.gate.weight", {static_cast<int64_t>(E), H}, 0.8f);
            load_f16(p + "mlp.shared_expert_gate.weight", {1, H}, 0.2f);
            load_synthetic_exl3_weight(f->handle, rng, p + "mlp.shared_expert.gate_proj", H, SH_I, 32);
            load_synthetic_exl3_weight(f->handle, rng, p + "mlp.shared_expert.up_proj", H, SH_I, 32);
            load_synthetic_exl3_weight(f->handle, rng, p + "mlp.shared_expert.down_proj", SH_I, H, 32);
            for (uint32_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                const int64_t w = expert_words(e);
                load_synthetic_exl3_weight(f->handle, rng, ep + "gate_proj", H, MOE_I, w);
                load_synthetic_exl3_weight(f->handle, rng, ep + "up_proj", H, MOE_I, w);
                load_synthetic_exl3_weight(f->handle, rng, ep + "down_proj", MOE_I, H, w);
            }
        };

        load_f16("model.embed_tokens.weight", {V, H}, 1.5f);
        load_synthetic_exl3_weight(f->handle, rng, "lm_head", H, V, 32);
        load_hc("model.hyper_connection_mixer", false);

        for (uint32_t l = 0; l < L; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            if ((f->qcfg.layer_is_full_mask >> l) & 1ULL) {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_f16(p + "self_attn.q_norm.weight", {D}, 0.1f);
                load_f16(p + "self_attn.k_norm.weight", {D}, 0.1f);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.q_proj", H, NH * 2 * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.k_proj", H, NKV * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.v_proj", H, NKV * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.o_proj", NH * D, H, 32);
                load_moe(p);
            } else {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.in_proj_qkv", H, fdim_qkv, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.in_proj_z", H, v_dim, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.out_proj", v_dim, H, 32);
                load_f16(p + "linear_attn.in_proj_b.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.in_proj_a.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(f->qcfg.linear_conv_kernel_dim)}, 0.2f);
                load_f16(p + "linear_attn.A_log", {NV}, 0.1f, -1.0f);
                load_f16(p + "linear_attn.dt_bias", {NV}, 0.1f);
                load_f16(p + "linear_attn.norm.weight", {DV}, 0.1f, 1.0f);
                load_moe(p);
            }
        }

        require_api(perfuse_cuda_finalize(f->handle, f->num_kv_blocks, f->block_size), "e2e finalize");
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(f->handle, 1ULL << (f->mcfg.num_hidden_layers - 1u)),
                    "e2e hidden export");
        return f;
    };

    auto base = build_sized(0, 512);
    auto dyn_offload = build_sized(2, 512);  // Dynamic cache without staging
    auto stg_offload = build_sized(2, 2048); // Dynamic cache coexisting with real staging

    PerfuseCudaMemoryInfo mi_dyn{}, mi_stg{};
    require_api(perfuse_cuda_memory_info(dyn_offload->handle, &mi_dyn), "e2e dyn memory_info");
    require_api(perfuse_cuda_memory_info(stg_offload->handle, &mi_stg), "e2e stg memory_info");
    require(mi_dyn.experts > 0 && mi_dyn.expert_bytes > 0 && mi_dyn.staging_bytes == 0,
            "e2e expected dynamic-only offload without staging");
    require(mi_stg.experts > 0 && mi_stg.expert_bytes > 0 && mi_stg.staging_bytes > 0,
            "e2e expected real layer staging enabled alongside dynamic expert cache");

    // 1024-token prefill exercises the real T >= PREFETCH_ROWS (1024) staged
    // prefetch path on `stg_offload` and dynamic cache path on `dyn_offload`,
    // followed by 10 decode steps (T=1, CUDA Graph capture + replay).
    uint32_t ctx_base = 0, ctx_dyn = 0, ctx_stg = 0;
    std::vector<uint32_t> prompt(1024);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<uint32_t>((i * 37u + 3u) % 256u);
    auto [tok_b, hid_b] = base->step_single(1, prompt, ctx_base);
    auto [tok_d, hid_d] = dyn_offload->step_single(1, prompt, ctx_dyn);
    auto [tok_s, hid_s] = stg_offload->step_single(1, prompt, ctx_stg);
    require(tok_b == tok_d && hid_b == hid_d, "e2e 1024-tok prefill mismatch (dynamic offload vs baseline)");
    require(tok_b == tok_s && hid_b == hid_s, "e2e 1024-tok prefill mismatch (staged+dynamic offload vs baseline)");

    uint32_t cur = tok_b;
    for (int step = 0; step < 10; ++step) {
        auto [tb, hb] = base->step_single(1, {cur}, ctx_base);
        auto [td, hd] = dyn_offload->step_single(1, {cur}, ctx_dyn);
        auto [ts, hs] = stg_offload->step_single(1, {cur}, ctx_stg);
        require(tb == td && hb == hd,
                "e2e decode step " + std::to_string(step) + " mismatch (dynamic offload vs baseline)");
        require(tb == ts && hb == hs,
                "e2e decode step " + std::to_string(step) + " mismatch (staged+dynamic offload vs baseline)");
        cur = tb;
    }

    std::printf("[PASS] test_e2e_qwen4_offload_dynamic_cache_equivalence (1024-tok staged prefill + 10 decode graph steps bit-exact)\n");
}

} // namespace

int main() {
    try {
        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test stream");

        test_hit_miss_clock_lru_and_victim_restore(stream);
        test_all_slots_pinned_lossless_fallback(stream);
        test_mixed_bitrates_alignment_and_copy_grid_paths(stream);
        test_cuda_graph_capture_and_multistep_replay(stream);
        test_e2e_qwen4_offload_dynamic_cache_equivalence();

        check_cuda(cudaStreamDestroy(stream), "destroy test stream");
        std::printf("ALL MOE DYNAMIC CACHE TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "TEST FAILED: %s\n", e.what());
        return 1;
    }
}
