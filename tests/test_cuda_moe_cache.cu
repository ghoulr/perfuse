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

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" int32_t perfuse_cuda_qwen4_test_grouped_prefill_stats(
    uint64_t, uint64_t*, uint64_t*, uint64_t*, uint32_t*, uint32_t*);

// Observe a cache epoch at warm-fill. The device increments it on each planning
// pass, including graph replay where there is no host kernel launch to count.
static thread_local const uint32_t** volatile epoch_probe = nullptr;

#if defined(__HIP_PLATFORM_AMD__)
extern "C" hipError_t hipLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                       size_t shared, hipStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&hipLaunchKernel)>(dlsym(RTLD_NEXT, "hipLaunchKernel"));
#else
extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                                 size_t shared, cudaStream_t stream) {
    using Launch = cudaError_t (*)(const void*, dim3, dim3, void**, size_t, cudaStream_t);
    static auto launch = reinterpret_cast<Launch>(dlsym(RTLD_NEXT, "cudaLaunchKernel"));
#endif
    if (epoch_probe) {
#if defined(__HIP_PLATFORM_AMD__)
        const char* name = hipKernelNameRefByPtr(fn, stream);
#else
        const char* name = nullptr;
        const auto rc = cudaFuncGetName(&name, fn);
        if (rc != cudaSuccess) return rc;
#endif
        if (name && std::strstr(name, "moe_expert_cache_warmfill_kernel")) {
            qwen4_moe_cache::MoeExpertCacheLayerView view;
            std::memcpy(&view, args[0], sizeof(view));
            *epoch_probe = view.cur_epoch;
        }
    }
    return launch(fn, grid, block, args, shared, stream);
}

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

// Reusable unit-test fixture hosting E experts with optional pinned-resident
// GPU experts and dynamic mapped-host experts of arbitrary 16B-aligned sizes.
struct MockExpertLayer {
    int E = 0;
    int num_gpu_slots = 0;
    std::vector<bool> is_dynamic;
    std::vector<uint32_t> gate_bytes, up_bytes, down_bytes;
    std::vector<std::vector<uint32_t>> ref_gate, ref_up, ref_down;
    std::vector<uint64_t> ref_hashes;

    MappedPinnedBuf host_backing;
    DevBuf pinned_gpu_backing;
    std::vector<const uint32_t*> host_gate_dev, host_up_dev, host_down_dev;
    std::vector<const uint32_t*> init_ptr_gate, init_ptr_up, init_ptr_down;

    DevBuf d_ptr_gate, d_ptr_up, d_ptr_down;
    DevBuf d_gate_bytes, d_up_bytes, d_down_bytes;
    DevBuf d_routes, d_hashes;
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
                auto* hb = static_cast<uint8_t*>(host_backing.host) + host_off;
                auto* db = static_cast<uint8_t*>(host_backing.dev) + host_off;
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
        d_routes.alloc(E * sizeof(int32_t));
        d_hashes.alloc(E * sizeof(uint64_t));
        check_cuda(cudaStreamSynchronize(stream), "sync cache init");
    }

    // Verifies global cache invariants across every expert and hot slot.
    std::vector<int32_t> verify_invariants(cudaStream_t stream, const std::string& ctx) const {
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
            require(e >= -1, ctx + ": invalid slot owner");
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
            require(s >= -1, ctx + ": invalid slot index");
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
        return v2g;
    }

    uint32_t read_promote_count(cudaStream_t stream) const {
        uint32_t cnt = 0;
        check_cuda(cudaMemcpyAsync(&cnt, scratch.d_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "dl count");
        check_cuda(cudaStreamSynchronize(stream), "sync count");
        return cnt;
    }

    void launch(cudaStream_t stream, int n, int max_promotes = -1) {
        require(static_cast<size_t>(n) * sizeof(uint64_t) <= d_hashes.bytes, "too many checksum routes");
        check_cuda(cudaMemsetAsync(d_hashes.ptr, 0, d_hashes.bytes, stream), "reset checksums");
        launch_promote_experts(stream, cache.view(), scratch, d_routes.as<int32_t>(), n, max_promotes);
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
    }

    std::vector<int32_t> check_routes(cudaStream_t stream, const std::vector<int32_t>& routes,
                                      const std::string& ctx) const {
        auto got = d_hashes.download<uint64_t>(routes.size(), stream);
        for (size_t i = 0; i < routes.size(); ++i) {
            require(got[i] == ref_hashes[routes[i]],
                    ctx + ": consumer checksum mismatch at route " + std::to_string(i) +
                    " expert " + std::to_string(routes[i]));
        }
        return verify_invariants(stream, ctx);
    }

    std::vector<int32_t> run(cudaStream_t stream, const std::vector<int32_t>& routes,
                             uint32_t expected, const std::string& ctx, int max_promotes = -1) {
        d_routes.upload(routes, stream);
        launch(stream, static_cast<int>(routes.size()), max_promotes);
        require(read_promote_count(stream) == expected, ctx + ": unexpected promotion count");
        return check_routes(stream, routes, ctx);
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

    mock.run(stream, {0, 2, 6, 0}, 0, "warm and permanent hits");
    auto v2g = mock.run(stream, {0, 2, 3}, 1, "pin slots 0 and 2");
    require(v2g[1] == -1 && v2g[3] == 1 && v2g[0] == 0 && v2g[2] == 2,
            "expected eviction from the only unpinned slot");

    // The clock starts at slot 2 and clears all three reference bits before eviction.
    v2g = mock.run(stream, {4}, 1, "second chance");
    require(v2g[2] == -1 && v2g[4] == 2, "expected second-chance eviction of slot 2");
    v2g = mock.run(stream, {0, 5, 7}, 1, "pin slot 0");
    require(v2g[3] == -1 && v2g[5] == 1 && v2g[0] == 0 && v2g[4] == 2,
            "expected eviction of cold ref=0 slot 1");
    require(mock.run(stream, {1, 2, 3}, 0, "read evicted experts", 0) == v2g,
            "max_promotes=0 changed residency");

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

    auto v2g = mock.run(stream, {0, 1, 2, 3, 4, 2}, 0, "both slots pinned");
    require(v2g == std::vector<int32_t>({0, 1, -1, -1, -1, -1}), "pinned residency changed");
    v2g = mock.run(stream, {0, 2, 3, 5}, 1, "one pinned slot");
    require(v2g[0] == 0 && v2g[1] == -1, "expected expert 0 kept and expert 1 evicted");
    const int newly_resident = (v2g[2] >= 0) + (v2g[3] >= 0) + (v2g[5] >= 0);
    require(newly_resident == 1, "expected exactly 1 promoted cold expert");

    std::printf("[PASS] test_all_slots_pinned_lossless_fallback\n");
}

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

    mock.run(stream, {0}, 1, "cooperative copy");
    mock.run(stream, {1, 2, 3}, 3, "uneven CTA split");
    std::vector<int32_t> routes;
    for (int e = 4; e < 74; ++e) routes.push_back(e);
    routes.insert(routes.end(), {78, 79}); // Permanently resident.
    mock.run(stream, routes, 70, "grid-strided copy");
    mock.run(stream, {74, 75, 76, 77}, 4, "evict four");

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

    // Capture a single CUDA Graph: launch_promote_experts -> indirect consumer.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin capture");
    mock.launch(stream, K);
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
        mock.d_routes.upload(routes, stream);
        check_cuda(cudaGraphLaunch(exec, stream), "replay graph");
        mock.check_routes(stream, routes, "t4 step " + std::to_string(step));
        total_promotes += mock.read_promote_count(stream);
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
    const uint32_t* cache_epoch = nullptr;
    PerfuseCudaModelConfig mcfg{};
    PerfuseCudaQwen4Config qcfg{};
    uint32_t block_size = 16;
    uint32_t num_kv_blocks = 96;

    ~TinyQwen4Fixture() {
        if (handle) perfuse_cuda_destroy(handle);
    }

    uint64_t staged_bytes() const {
        uint64_t bytes = 0;
        require_api(perfuse_cuda_qwen4_test_grouped_prefill_stats(
            handle, nullptr, nullptr, &bytes, nullptr, nullptr), "e2e staging stats");
        return bytes;
    }

    uint32_t epoch() const {
        require(cache_epoch != nullptr, "e2e expected a dynamic expert cache");
        uint32_t value = 0;
        check_cuda(cudaMemcpy(&value, cache_epoch, sizeof(value), cudaMemcpyDeviceToHost), "read cache epoch");
        return value;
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

        uint32_t out_tok = UINT32_MAX;
        require_api(perfuse_cuda_collect_step(handle, slot, &out_tok, 1), "e2e collect_step");
        require(out_tok < mcfg.vocab_size, "e2e invalid token");

        const size_t hc_h = static_cast<size_t>(qcfg.hc_count) * mcfg.hidden_size;
        std::vector<uint16_t> hidden(toks.size() * hc_h, 0x7e00);
        uint32_t rows = 0;
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(
            handle, mcfg.num_hidden_layers - 1u, hidden.data(), hidden.size(), &rows), "e2e copy_exported_hidden");
        require(rows == toks.size(), "e2e exported rows mismatch");
        require(std::all_of(hidden.begin(), hidden.end(), [](uint16_t h) { return (h & 0x7c00) != 0x7c00; }),
                "e2e missing or non-finite hidden value");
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
            load_hc(p + "attn_hyper_connection", true);
            load_hc(p + "mlp_hyper_connection", true);
            if ((f->qcfg.layer_is_full_mask >> l) & 1ULL) {
                load_f16(p + "self_attn.q_norm.weight", {D}, 0.1f);
                load_f16(p + "self_attn.k_norm.weight", {D}, 0.1f);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.q_proj", H, NH * 2 * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.k_proj", H, NKV * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.v_proj", H, NKV * D, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "self_attn.o_proj", NH * D, H, 32);
            } else {
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.in_proj_qkv", H, fdim_qkv, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.in_proj_z", H, v_dim, 32);
                load_synthetic_exl3_weight(f->handle, rng, p + "linear_attn.out_proj", v_dim, H, 32);
                load_f16(p + "linear_attn.in_proj_b.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.in_proj_a.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(f->qcfg.linear_conv_kernel_dim)}, 0.2f);
                load_f16(p + "linear_attn.A_log", {NV}, 0.1f, -1.0f);
                load_f16(p + "linear_attn.dt_bias", {NV}, 0.1f);
                load_f16(p + "linear_attn.norm.weight", {DV}, 0.1f, 1.0f);
            }
            load_moe(p);
        }

        epoch_probe = &f->cache_epoch;
        const auto rc = perfuse_cuda_finalize(f->handle, f->num_kv_blocks, f->block_size);
        epoch_probe = nullptr;
        require_api(rc, "e2e finalize");
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(f->handle, 1ULL << (f->mcfg.num_hidden_layers - 1u)),
                    "e2e hidden export");
        return f;
    };

    auto base = build_sized(0, 512);
    auto dyn_offload = build_sized(2, 512);  // Dynamic cache without staging
    auto stg_offload = build_sized(2, 2048); // Dynamic cache coexisting with real staging
    require(!base->cache_epoch, "all-resident model unexpectedly allocated a dynamic cache");
    const auto dyn_initial = dyn_offload->epoch();
    const auto stg_initial = stg_offload->epoch();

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
    require(dyn_offload->staged_bytes() == 0 && stg_offload->staged_bytes() == mi_stg.expert_bytes,
            "e2e expected exactly one full expert transfer on the staged path only");
    const auto dyn_prefill = dyn_offload->epoch();
    require(dyn_prefill > dyn_initial && stg_offload->epoch() == stg_initial,
            "e2e only unstaged prefill should run the dynamic cache planner");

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
    require(dyn_offload->epoch() >= dyn_prefill + 10 && stg_offload->epoch() >= stg_initial + 10,
            "e2e decode must run the dynamic cache planner on every step");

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
