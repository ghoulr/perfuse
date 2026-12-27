#include "perfuse_cuda_ops.h"
#include "qwen4_moe_prefetch.cuh"
#include "cuda_test_common.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace perfuse_test;
namespace mp = qwen4::moe_prefetch;

namespace {

struct MappedPinnedBuf {
    void* host = nullptr;
    void* dev = nullptr;
    size_t bytes = 0;

    MappedPinnedBuf() = default;
    ~MappedPinnedBuf() { reset(); }
    MappedPinnedBuf(const MappedPinnedBuf&) = delete;
    MappedPinnedBuf& operator=(const MappedPinnedBuf&) = delete;

    void reset() {
        if (host) {
            cudaFreeHost(host);
            host = nullptr;
            dev = nullptr;
            bytes = 0;
        }
    }

    void alloc(size_t n) {
        reset();
        if (n == 0) return;
        check_cuda(cudaHostAlloc(&host, n, cudaHostAllocMapped), "cudaHostAlloc(Mapped)");
        check_cuda(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer");
        bytes = n;
    }

    template <typename T>
    T* host_as() const { return reinterpret_cast<T*>(host); }
    template <typename T>
    T* dev_as() const { return reinterpret_cast<T*>(dev); }
};

// Consumer kernel that reads every routed expert's gate, up, and down trellises
// via effective pointer tables and produces a deterministic 64-bit checksum per route.
__global__ void consume_routed_experts_kernel(
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ gate_ptrs,
    const uint32_t* const* __restrict__ up_ptrs,
    const uint32_t* const* __restrict__ down_ptrs,
    const uint32_t* __restrict__ gate_words,
    const uint32_t* __restrict__ up_words,
    const uint32_t* __restrict__ down_words,
    uint64_t* __restrict__ out_checksum,
    int M, int spin_iters
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int e = topk_idx[m];
    const uint32_t* g = gate_ptrs[e];
    const uint32_t* u = up_ptrs[e];
    const uint32_t* d = down_ptrs[e];
    const uint32_t gw = gate_words[e];
    const uint32_t uw = up_words[e];
    const uint32_t dw = down_words[e];

    uint64_t acc = 0ull;
    for (uint32_t i = threadIdx.x; i < gw; i += blockDim.x) {
        acc += static_cast<uint64_t>(g[i]) * 1315423911ull + (static_cast<uint64_t>(i) << 1);
    }
    for (uint32_t i = threadIdx.x; i < uw; i += blockDim.x) {
        acc ^= static_cast<uint64_t>(u[i]) * 2654435761ull + (static_cast<uint64_t>(i) << 2);
    }
    for (uint32_t i = threadIdx.x; i < dw; i += blockDim.x) {
        acc += static_cast<uint64_t>(d[i]) * 975312468ull + (static_cast<uint64_t>(i) << 3);
    }

    // Optional synthetic compute overlap work.
    uint64_t mix = acc ^ (static_cast<uint64_t>(threadIdx.x) + 1ull);
    for (int s = 0; s < spin_iters; ++s) {
        mix = mix * 6364136223846793005ull + 1442695040888963407ull;
    }
    if (spin_iters > 0 && mix == 0xdeadbeefcafebabeull) {
        acc ^= mix;
    }

    __shared__ uint64_t sh[256];
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (unsigned int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_checksum[m] = sh[0];
    }
}

struct SyntheticMoEModel {
    int num_layers = 0;
    int H = 0;
    int E = 0;
    int K = 0;

    std::deque<DevBuf> router_gates;        // [L] [E, H] fp16
    std::deque<DevBuf> ref_gate_data;       // [L] all-resident reference storage
    std::deque<DevBuf> ref_up_data;
    std::deque<DevBuf> ref_down_data;
    std::deque<MappedPinnedBuf> host_gate;  // [L] mapped pinned backing for cold experts
    std::deque<MappedPinnedBuf> host_up;
    std::deque<MappedPinnedBuf> host_down;
    std::deque<DevBuf> ref_gate_ptrs;       // [L] [E] const uint32_t*
    std::deque<DevBuf> ref_up_ptrs;
    std::deque<DevBuf> ref_down_ptrs;
    std::deque<DevBuf> off_gate_ptrs;       // [L] [E] const uint32_t* (hot->VRAM, cold->mapped host)
    std::deque<DevBuf> off_up_ptrs;
    std::deque<DevBuf> off_down_ptrs;
    std::deque<DevBuf> gate_words;          // [L] [E] uint32_t
    std::deque<DevBuf> up_words;
    std::deque<DevBuf> down_words;
    std::vector<mp::LayerExpertSpec> specs;

    void init(int L, int hidden, int experts, int topk,
              const std::vector<bool>& layer_has_cold_flags, uint32_t seed) {
        num_layers = L;
        H = hidden;
        E = experts;
        K = topk;

        router_gates.resize(L);
        ref_gate_data.resize(L);
        ref_up_data.resize(L);
        ref_down_data.resize(L);
        host_gate.resize(L);
        host_up.resize(L);
        host_down.resize(L);
        ref_gate_ptrs.resize(L);
        ref_up_ptrs.resize(L);
        ref_down_ptrs.resize(L);
        off_gate_ptrs.resize(L);
        off_up_ptrs.resize(L);
        off_down_ptrs.resize(L);
        gate_words.resize(L);
        up_words.resize(L);
        down_words.resize(L);
        specs.resize(L);

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        for (int l = 0; l < L; ++l) {
            std::vector<__half> gate_h(static_cast<size_t>(E) * H);
            for (auto& v : gate_h) v = __float2half(dist(rng));
            router_gates[l].upload(gate_h);

            // Use heterogeneous 16B-aligned trellis sizes across experts to exercise mixed-bpw support.
            std::vector<uint32_t> g_bytes(E), u_bytes(E), d_bytes(E);
            std::vector<uint32_t> g_words(E), u_words(E), d_words(E);
            size_t total_g = 0, total_u = 0, total_d = 0;
            for (int e = 0; e < E; ++e) {
                const uint32_t scale = ((e % 3) == 0) ? 1u : 2u;
                g_bytes[e] = 4096u * scale;
                u_bytes[e] = 4096u * scale;
                d_bytes[e] = 4096u * scale;
                g_words[e] = g_bytes[e] / 4u;
                u_words[e] = u_bytes[e] / 4u;
                d_words[e] = d_bytes[e] / 4u;
                total_g += g_bytes[e];
                total_u += u_bytes[e];
                total_d += d_bytes[e];
            }

            std::vector<uint32_t> h_g(total_g / 4u), h_u(total_u / 4u), h_d(total_d / 4u);
            for (size_t i = 0; i < h_g.size(); ++i) h_g[i] = rng() ^ (static_cast<uint32_t>(l) << 24);
            for (size_t i = 0; i < h_u.size(); ++i) h_u[i] = rng() ^ (static_cast<uint32_t>(l) << 20);
            for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = rng() ^ (static_cast<uint32_t>(l) << 16);

            ref_gate_data[l].upload(h_g);
            ref_up_data[l].upload(h_u);
            ref_down_data[l].upload(h_d);

            host_gate[l].alloc(total_g);
            host_up[l].alloc(total_u);
            host_down[l].alloc(total_d);
            std::memcpy(host_gate[l].host, h_g.data(), total_g);
            std::memcpy(host_up[l].host, h_u.data(), total_u);
            std::memcpy(host_down[l].host, h_d.data(), total_d);

            std::vector<const uint32_t*> r_gp(E), r_up(E), r_dp(E);
            std::vector<const uint32_t*> o_gp(E), o_up(E), o_dp(E);
            std::vector<uint8_t> resident(E, 1u);

            size_t off_g = 0, off_u = 0, off_d = 0;
            const bool allow_cold = layer_has_cold_flags[l];
            for (int e = 0; e < E; ++e) {
                const bool is_cold = allow_cold && ((e & 1) == 1); // Odd experts cold on host
                resident[e] = is_cold ? 0u : 1u;

                r_gp[e] = reinterpret_cast<const uint32_t*>(ref_gate_data[l].as<uint8_t>() + off_g);
                r_up[e] = reinterpret_cast<const uint32_t*>(ref_up_data[l].as<uint8_t>() + off_u);
                r_dp[e] = reinterpret_cast<const uint32_t*>(ref_down_data[l].as<uint8_t>() + off_d);

                o_gp[e] = is_cold
                    ? reinterpret_cast<const uint32_t*>(host_gate[l].dev_as<uint8_t>() + off_g)
                    : r_gp[e];
                o_up[e] = is_cold
                    ? reinterpret_cast<const uint32_t*>(host_up[l].dev_as<uint8_t>() + off_u)
                    : r_up[e];
                o_dp[e] = is_cold
                    ? reinterpret_cast<const uint32_t*>(host_down[l].dev_as<uint8_t>() + off_d)
                    : r_dp[e];

                off_g += g_bytes[e];
                off_u += u_bytes[e];
                off_d += d_bytes[e];
            }

            ref_gate_ptrs[l].upload(r_gp);
            ref_up_ptrs[l].upload(r_up);
            ref_down_ptrs[l].upload(r_dp);
            off_gate_ptrs[l].upload(o_gp);
            off_up_ptrs[l].upload(o_up);
            off_down_ptrs[l].upload(o_dp);
            gate_words[l].upload(g_words);
            up_words[l].upload(u_words);
            down_words[l].upload(d_words);

            auto& sp = specs[l];
            sp.base_gate_ptrs = off_gate_ptrs[l].as<const uint32_t*>();
            sp.base_up_ptrs = off_up_ptrs[l].as<const uint32_t*>();
            sp.base_down_ptrs = off_down_ptrs[l].as<const uint32_t*>();
            sp.static_resident = std::move(resident);
            sp.gate_bytes = std::move(g_bytes);
            sp.up_bytes = std::move(u_bytes);
            sp.down_bytes = std::move(d_bytes);
        }
        check_cuda(cudaDeviceSynchronize(), "sync synthetic model init");
    }
};

// ============================================================================
// Test 1: Full Hit / Partial Hit / Full Miss Losslessness & Stats Accuracy
// ============================================================================

void test_lossless_hit_partial_miss() {
    std::cout << "[1/6] Testing L-1 async prefetch (full hit / partial hit / full miss)..." << std::endl;
    constexpr int L = 6, H = 2048, E = 256, K = 8, T = 2;
    SyntheticMoEModel model;
    model.init(L, H, E, K, std::vector<bool>(L, true), 101u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.enable_prefetch = true;
    pcfg.max_slots = 2 * K;
    pcfg.enable_stats = true;
    mp::BonusConfig bcfg;
    bcfg.enabled = false;

    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);
    require(coord.active(), "coordinator must be active");
    require(!coord.bonus_enabled(), "bonus must be disabled by default");

    std::mt19937 rng(202u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    DevBuf d_logits, d_topk, d_out_ref, d_out_pref;
    d_logits.alloc(static_cast<size_t>(T) * E * sizeof(float));
    d_topk.alloc(static_cast<size_t>(T) * K * sizeof(int32_t));
    d_out_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
    d_out_pref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));

    // Scenario 0: full hit (x_{l+1} == x_l -> 100% top-K recall & 100% cold hit rate)
    // Scenario 1: partial hit (x_{l+1} = x_l + moderate noise -> strictly partial cold hit rate)
    // Scenario 2: full miss (x_{l+1} = -x_l -> 0% top-K recall & 0% cold hit rate)
    for (int scenario = 0; scenario < 3; ++scenario) {
        coord.reset_stats(compute_stream);
        std::deque<DevBuf> d_x(L);
        std::vector<__half> base_x(static_cast<size_t>(T) * H);
        for (auto& v : base_x) v = __float2half(dist(rng));

        for (int l = 0; l < L; ++l) {
            std::vector<__half> xl = base_x;
            if (scenario == 1 && l > 0) {
                for (size_t i = 0; i < xl.size(); ++i) {
                    xl[i] = __float2half(__half2float(base_x[i]) + 0.55f * dist(rng));
                }
            } else if (scenario == 2) {
                // Keep all batch rows aligned to +/- row 0 so cross-row predictions cannot overlap.
                const float sign = (l & 1) ? -1.0f : 1.0f;
                for (int t = 0; t < T; ++t) {
                    for (int h = 0; h < H; ++h) {
                        xl[static_cast<size_t>(t) * H + h] = __float2half(sign * __half2float(base_x[h]));
                    }
                }
            }
            d_x[l].upload(xl, compute_stream);
        }

        // Reference pass (all VRAM-resident pointers).
        for (int l = 0; l < L; ++l) {
            mp::launch_predict_topk(compute_stream, d_x[l].as<__half>(), model.router_gates[l].as<__half>(),
                                    d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
            consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
                d_topk.as<int32_t>(),
                model.ref_gate_ptrs[l].as<const uint32_t*>(),
                model.ref_up_ptrs[l].as<const uint32_t*>(),
                model.ref_down_ptrs[l].as<const uint32_t*>(),
                model.gate_words[l].as<uint32_t>(),
                model.up_words[l].as<uint32_t>(),
                model.down_words[l].as<uint32_t>(),
                d_out_ref.as<uint64_t>() + static_cast<size_t>(l) * T * K,
                T * K, 0);
        }

        // Prefetch pass.
        for (int l = 0; l < L; ++l) {
            if (l + 1 < L) {
                coord.enqueue_next_layer(compute_stream, l + 1, d_x[l].as<__half>(),
                                         model.router_gates[l + 1].as<__half>(), T);
            }
            mp::launch_predict_topk(compute_stream, d_x[l].as<__half>(), model.router_gates[l].as<__half>(),
                                    d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
            const uint32_t* const* gp = model.off_gate_ptrs[l].as<const uint32_t*>();
            const uint32_t* const* up = model.off_up_ptrs[l].as<const uint32_t*>();
            const uint32_t* const* dp = model.off_down_ptrs[l].as<const uint32_t*>();
            if (l > 0) {
                coord.wait_layer_ready(compute_stream, l);
                coord.record_stats(compute_stream, l, d_topk.as<int32_t>(), T);
                auto eff = coord.effective_view(l);
                gp = eff.gate_ptrs;
                up = eff.up_ptrs;
                dp = eff.down_ptrs;
            }
            consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
                d_topk.as<int32_t>(), gp, up, dp,
                model.gate_words[l].as<uint32_t>(),
                model.up_words[l].as<uint32_t>(),
                model.down_words[l].as<uint32_t>(),
                d_out_pref.as<uint64_t>() + static_cast<size_t>(l) * T * K,
                T * K, 16);
        }

        auto ref_v = d_out_ref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        auto pref_v = d_out_pref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        for (size_t i = 0; i < ref_v.size(); ++i) {
            require(ref_v[i] == pref_v[i],
                    "checksum mismatch in scenario " + std::to_string(scenario) + " at route " + std::to_string(i));
        }

        auto stats = coord.read_stats(compute_stream);
        require(stats.total_routes == static_cast<uint64_t>((L - 1) * T * K), "unexpected total_routes");
        if (scenario == 0) {
            require(stats.pred_hits == stats.total_routes, "full-hit scenario must have 100% top-K recall");
            require(stats.cold_routes > 0 && stats.cold_prefetch_hits == stats.cold_routes,
                    "full-hit scenario must stage 100% of cold experts");
            // Verify staged pointers actually moved off mapped host into GPU staging VRAM for last layer.
            auto last_eff = coord.effective_view(L - 1);
            std::vector<const uint32_t*> eff_g(E), base_g(E);
            std::vector<uint8_t> eff_r(E);
            check_cuda(cudaMemcpy(eff_g.data(), last_eff.gate_ptrs, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost), "dl eff_g");
            check_cuda(cudaMemcpy(base_g.data(), model.off_gate_ptrs[L - 1].ptr, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost), "dl base_g");
            check_cuda(cudaMemcpy(eff_r.data(), last_eff.resident, E * sizeof(uint8_t), cudaMemcpyDeviceToHost), "dl eff_r");
            int staged_ptrs = 0;
            for (int e = 0; e < E; ++e) {
                if (model.specs[L - 1].static_resident[e] == 0u && eff_r[e] == 1u) {
                    require(eff_g[e] != base_g[e], "staged cold expert must redirect pointer to GPU staging VRAM");
                    ++staged_ptrs;
                }
            }
            require(staged_ptrs > 0, "expected at least one redirected cold expert pointer");
        } else if (scenario == 1) {
            require(stats.cold_routes > 0 &&
                    stats.cold_prefetch_hits > 0 &&
                    stats.cold_prefetch_hits < stats.cold_routes,
                    "partial-hit scenario must have strictly partial cold hit rate");
        } else if (scenario == 2) {
            require(stats.pred_hits == 0 && stats.cold_prefetch_hits == 0,
                    "anti-correlated full-miss scenario must have 0% recall and 0% cold prefetch hits");
        }
    }

    coord.destroy(false);
    check_cuda(cudaStreamDestroy(compute_stream), "destroy compute_stream");
}

// ============================================================================
// Test 2: Double-Buffering Race-Free Stress Across Mixed Layers & Batch Sizes
// ============================================================================

void test_double_buffer_stress() {
    std::cout << "[2/6] Testing double-buffering race-free stress (T=1,4,8,16 + skipped layers)..." << std::endl;
    constexpr int L = 8, H = 2048, E = 256, K = 8;
    // Layer 0 and Layer 4 have NO cold experts; others have cold experts.
    std::vector<bool> cold_flags = {false, true, true, true, false, true, true, true};
    SyntheticMoEModel model;
    model.init(L, H, E, K, cold_flags, 303u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.enable_prefetch = true;
    pcfg.max_slots = 16;
    mp::BonusConfig bcfg;
    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);

    std::mt19937 rng(404u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int batch_sizes[] = {1, 4, 8, 16};
    for (int T : batch_sizes) {
        DevBuf d_logits, d_topk, d_ref, d_pref, d_x;
        d_logits.alloc(static_cast<size_t>(T) * E * sizeof(float));
        d_topk.alloc(static_cast<size_t>(T) * K * sizeof(int32_t));
        d_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
        d_pref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
        d_x.alloc(static_cast<size_t>(L) * T * H * sizeof(__half));

        for (int step = 0; step < 8; ++step) {
            std::vector<__half> hx(static_cast<size_t>(L) * T * H);
            for (auto& v : hx) v = __float2half(dist(rng));
            d_x.upload(hx, compute_stream);

            for (int l = 0; l < L; ++l) {
                const __half* xl = d_x.as<__half>() + static_cast<size_t>(l) * T * H;
                mp::launch_predict_topk(compute_stream, xl, model.router_gates[l].as<__half>(),
                                        d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
                consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
                    d_topk.as<int32_t>(),
                    model.ref_gate_ptrs[l].as<const uint32_t*>(),
                    model.ref_up_ptrs[l].as<const uint32_t*>(),
                    model.ref_down_ptrs[l].as<const uint32_t*>(),
                    model.gate_words[l].as<uint32_t>(),
                    model.up_words[l].as<uint32_t>(),
                    model.down_words[l].as<uint32_t>(),
                    d_ref.as<uint64_t>() + static_cast<size_t>(l) * T * K,
                    T * K, 0);
            }

            for (int l = 0; l < L; ++l) {
                const __half* xl = d_x.as<__half>() + static_cast<size_t>(l) * T * H;
                if (l + 1 < L && coord.layer_has_cold(l + 1)) {
                    coord.enqueue_next_layer(compute_stream, l + 1, xl,
                                             model.router_gates[l + 1].as<__half>(), T);
                }
                mp::launch_predict_topk(compute_stream, xl, model.router_gates[l].as<__half>(),
                                        d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
                const uint32_t* const* gp = model.off_gate_ptrs[l].as<const uint32_t*>();
                const uint32_t* const* up = model.off_up_ptrs[l].as<const uint32_t*>();
                const uint32_t* const* dp = model.off_down_ptrs[l].as<const uint32_t*>();
                if (l > 0 && coord.layer_has_cold(l)) {
                    coord.wait_layer_ready(compute_stream, l);
                    auto eff = coord.effective_view(l);
                    gp = eff.gate_ptrs;
                    up = eff.up_ptrs;
                    dp = eff.down_ptrs;
                }
                consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
                    d_topk.as<int32_t>(), gp, up, dp,
                    model.gate_words[l].as<uint32_t>(),
                    model.up_words[l].as<uint32_t>(),
                    model.down_words[l].as<uint32_t>(),
                    d_pref.as<uint64_t>() + static_cast<size_t>(l) * T * K,
                    T * K, (l % 2 == 0) ? 32 : 4);
            }

            auto ref_v = d_ref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
            auto pref_v = d_pref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
            require(ref_v == pref_v, "double-buffer race detected at T=" + std::to_string(T) +
                                     " step=" + std::to_string(step));
        }
    }

    coord.destroy(false);
    check_cuda(cudaStreamDestroy(compute_stream), "destroy compute_stream");
}

// ============================================================================
// Test 3: CUDA Graph Fork/Join Capture + Multi-Round Dynamic Replay
// ============================================================================

void test_cuda_graph_fork_join_replay() {
    std::cout << "[3/6] Testing CUDA Graph fork/join capture + 10-round replay consistency..." << std::endl;
    constexpr int L = 6, H = 2048, E = 256, K = 8, T = 2;
    SyntheticMoEModel model;
    model.init(L, H, E, K, {true, true, true, false, true, true}, 505u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.enable_prefetch = true;
    pcfg.max_slots = 16;
    pcfg.enable_stats = true;
    mp::BonusConfig bcfg;
    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);

    DevBuf d_x, d_logits, d_topk, d_out_graph, d_out_ref;
    d_x.alloc(static_cast<size_t>(L) * T * H * sizeof(__half));
    d_logits.alloc(static_cast<size_t>(T) * E * sizeof(float));
    d_topk.alloc(static_cast<size_t>(T) * K * sizeof(int32_t));
    d_out_graph.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
    d_out_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));

    // Capture the entire multi-layer fork/join prefetch pipeline into a CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
    for (int l = 0; l < L; ++l) {
        const __half* xl = d_x.as<__half>() + static_cast<size_t>(l) * T * H;
        if (l + 1 < L && coord.layer_has_cold(l + 1)) {
            coord.enqueue_next_layer(compute_stream, l + 1, xl,
                                     model.router_gates[l + 1].as<__half>(), T);
        }
        mp::launch_predict_topk(compute_stream, xl, model.router_gates[l].as<__half>(),
                                d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
        const uint32_t* const* gp = model.off_gate_ptrs[l].as<const uint32_t*>();
        const uint32_t* const* up = model.off_up_ptrs[l].as<const uint32_t*>();
        const uint32_t* const* dp = model.off_down_ptrs[l].as<const uint32_t*>();
        if (l > 0 && coord.layer_has_cold(l)) {
            coord.wait_layer_ready(compute_stream, l);
            coord.record_stats(compute_stream, l, d_topk.as<int32_t>(), T);
            auto eff = coord.effective_view(l);
            gp = eff.gate_ptrs;
            up = eff.up_ptrs;
            dp = eff.down_ptrs;
        }
        consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
            d_topk.as<int32_t>(), gp, up, dp,
            model.gate_words[l].as<uint32_t>(),
            model.up_words[l].as<uint32_t>(),
            model.down_words[l].as<uint32_t>(),
            d_out_graph.as<uint64_t>() + static_cast<size_t>(l) * T * K,
            T * K, 16);
    }
    check_cuda(cudaStreamEndCapture(compute_stream, &graph), "EndCapture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "GraphInstantiate");

    // Replay 10 rounds with completely distinct inputs per round.
    std::mt19937 rng(606u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint8_t> prev_even_staged;
    int staged_set_changes = 0;
    for (int round = 0; round < 10; ++round) {
        std::vector<__half> hx(static_cast<size_t>(L) * T * H);
        // Make adjacent layers identical on even rounds (100% cold hit) and distinct on odd rounds.
        std::vector<__half> base(static_cast<size_t>(T) * H);
        for (auto& v : base) v = __float2half(dist(rng));
        for (int l = 0; l < L; ++l) {
            for (int i = 0; i < T * H; ++i) {
                float val = (round % 2 == 0) ? __half2float(base[i]) : dist(rng);
                hx[static_cast<size_t>(l) * T * H + i] = __float2half(val);
            }
        }
        auto before = coord.read_stats(compute_stream);
        d_x.upload(hx, compute_stream);
        check_cuda(cudaGraphLaunch(exec, compute_stream), "GraphLaunch");
        auto graph_v = d_out_graph.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        auto after = coord.read_stats(compute_stream);
        const uint64_t r_routes = after.total_routes - before.total_routes;
        const uint64_t r_hits = after.pred_hits - before.pred_hits;
        const uint64_t r_cold = after.cold_routes - before.cold_routes;
        const uint64_t r_cold_hits = after.cold_prefetch_hits - before.cold_prefetch_hits;
        require(r_routes == static_cast<uint64_t>(4 * T * K), "unexpected per-round graph route count");
        if (round % 2 == 0) {
            require(r_hits == r_routes, "even graph replay must achieve 100% dynamic top-K recall");
            require(r_cold > 0 && r_cold_hits == r_cold,
                    "even graph replay must dynamically stage 100% of cold experts");
            std::vector<uint8_t> cur_staged(E);
            check_cuda(cudaMemcpy(cur_staged.data(), coord.effective_view(L - 1).resident,
                                  E * sizeof(uint8_t), cudaMemcpyDeviceToHost), "dl graph eff_res");
            if (!prev_even_staged.empty() && cur_staged != prev_even_staged) {
                ++staged_set_changes;
            }
            prev_even_staged = std::move(cur_staged);
        }

        // Eager reference for this round's input.
        for (int l = 0; l < L; ++l) {
            const __half* xl = d_x.as<__half>() + static_cast<size_t>(l) * T * H;
            mp::launch_predict_topk(compute_stream, xl, model.router_gates[l].as<__half>(),
                                    d_logits.as<float>(), d_topk.as<int32_t>(), T, H, E, K);
            consume_routed_experts_kernel<<<T * K, 256, 0, compute_stream>>>(
                d_topk.as<int32_t>(),
                model.ref_gate_ptrs[l].as<const uint32_t*>(),
                model.ref_up_ptrs[l].as<const uint32_t*>(),
                model.ref_down_ptrs[l].as<const uint32_t*>(),
                model.gate_words[l].as<uint32_t>(),
                model.up_words[l].as<uint32_t>(),
                model.down_words[l].as<uint32_t>(),
                d_out_ref.as<uint64_t>() + static_cast<size_t>(l) * T * K,
                T * K, 0);
        }
        auto ref_v = d_out_ref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        require(graph_v == ref_v, "CUDA Graph replay mismatch on round " + std::to_string(round));
    }
    require(staged_set_changes > 0,
            "CUDA Graph replay must dynamically change staged cold experts across distinct inputs");

    auto stats = coord.read_stats(compute_stream);
    // 4 cold layers with l > 0 (layers 1, 2, 4, 5) * 10 rounds * T * K.
    require(stats.total_routes == static_cast<uint64_t>(4 * 10 * T * K), "unexpected graph replay route count");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    coord.destroy(false);
    check_cuda(cudaStreamDestroy(compute_stream), "destroy compute_stream");
}

// ============================================================================
// Test 4: Pluggable Sink Trait Verification (for Dynamic LRU Merge Path)
// ============================================================================

struct PassthroughMockSink {
    size_t total_vram_bytes = 0;
    mutable int stage_calls = 0;
    mutable mp::EffectiveExpertView last_view[2]{};

    void init(int /*E*/, int /*slots*/, size_t /*g*/, size_t /*u*/, size_t /*d*/) {
        total_vram_bytes = 0;
        stage_calls = 0;
    }
    void reset() { stage_calls = 0; }
    void enqueue_stage(cudaStream_t /*stream*/, int /*target_layer*/, int buf_idx,
                       const mp::LayerExpertMeta& meta, const int32_t* /*pred_topk*/,
                       int /*num_pred*/, int /*E*/) const {
        ++stage_calls;
        last_view[buf_idx] = mp::EffectiveExpertView{
            meta.base_gate_ptrs, meta.base_up_ptrs, meta.base_down_ptrs, meta.static_resident};
    }
    mp::EffectiveExpertView effective_view(int /*target_layer*/, int buf_idx) const {
        return last_view[buf_idx];
    }
    const uint32_t* staged_count_ptr(int /*buf_idx*/) const { return nullptr; }
};

void test_pluggable_sink_trait() {
    std::cout << "[4/6] Testing pluggable Sink trait instantiation..." << std::endl;
    constexpr int L = 3, H = 128, E = 32, K = 4, T = 1;
    SyntheticMoEModel model;
    model.init(L, H, E, K, {true, true, true}, 707u);

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    mp::PrefetchConfig pcfg;
    pcfg.enable_prefetch = true;
    mp::BonusConfig bcfg;
    mp::PrefetchCoordinator<PassthroughMockSink> coord;
    coord.init(L, H, E, K, model.specs, stream, &pcfg, &bcfg);

    DevBuf d_x;
    d_x.upload(std::vector<__half>(H, __float2half(0.25f)), stream);
    coord.enqueue_next_layer(stream, 1, d_x.as<__half>(), model.router_gates[1].as<__half>(), T);
    coord.wait_layer_ready(stream, 1);
    check_cuda(cudaStreamSynchronize(stream), "sync mock sink");
    require(coord.sink.stage_calls == 1, "custom sink enqueue_stage must be invoked");
    require(coord.effective_view(1).gate_ptrs == model.specs[1].base_gate_ptrs,
            "custom sink effective_view must propagate");

    coord.destroy(false);
    check_cuda(cudaStreamDestroy(stream), "destroy stream");
}

// ============================================================================
// Test 5: Protected Tail Cache Bonus & Closed-Loop Adaptive Convergence
// ============================================================================

void test_protected_tail_cache_bonus() {
    std::cout << "[5/6] Testing Protected Tail Cache Bonus + raw-logit softmax + adaptive loop..." << std::endl;
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    // 5a & 5b: E = 256, K = 8, protected_k = 4
    {
        constexpr int T = 2, E = 256, K = 8, PK = 4;
        std::vector<float> h_logits(T * E, -10.0f);
        std::vector<uint8_t> h_res(E, 0u);

        // Token 0:
        //   Top-4 raw logits are ALL COLD (experts 10, 20, 30, 40) with scores 5.0, 4.8, 4.6, 4.4
        //   Next-4 raw logits are ALL COLD (experts 50, 60, 70, 80) with scores 2.0, 1.9, 1.8, 1.7
        //   Resident experts (100, 101, 102, 103) have raw scores 1.65, 1.60, 1.55, 1.50
        //   With bonus = 2.0 (> 4.4 - 1.65 = 2.75? Try bonus = 5.0 so boosted resident = 6.65 > top-1 = 5.0!):
        //   Even with boosted score 6.65 > 5.0, protected top-4 (10, 20, 30, 40) MUST remain locked!
        //   And tail slots 4..7 MUST switch to resident experts (100, 101, 102, 103)!
        //   Softmax weights MUST be computed from raw logits {5.0, 4.8, 4.6, 4.4, 1.65, 1.60, 1.55, 1.50}!
        const int cold_top4[4] = {10, 20, 30, 40};
        const float cold_top4_v[4] = {5.0f, 4.8f, 4.6f, 4.4f};
        const int cold_tail4[4] = {50, 60, 70, 80};
        const float cold_tail4_v[4] = {2.0f, 1.9f, 1.8f, 1.7f};
        const int res_cand4[4] = {100, 101, 102, 103};
        const float res_cand4_v[4] = {1.65f, 1.60f, 1.55f, 1.50f};

        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < 4; ++i) {
                h_logits[t * E + cold_top4[i]] = cold_top4_v[i];
                h_logits[t * E + cold_tail4[i]] = cold_tail4_v[i];
                h_logits[t * E + res_cand4[i]] = res_cand4_v[i];
            }
        }
        // Also plant a NaN and an exact tie on token 1 to verify robustness.
        h_logits[1 * E + 200] = NAN;
        for (int i = 0; i < 4; ++i) h_res[res_cand4[i]] = 1u;

        DevBuf d_logits, d_res, d_bonus, d_idx, d_w;
        d_logits.upload(h_logits, stream);
        d_res.upload(h_res, stream);
        d_idx.alloc(T * K * sizeof(int32_t));
        d_w.alloc(T * K * sizeof(float));

        // Zero-bonus run: must pick cold_top4 + cold_tail4 verbatim.
        d_bonus.upload(std::vector<float>{0.0f}, stream);
        mp::BonusConfig cfg0;
        cfg0.enabled = true;
        cfg0.protected_k = PK;
        cfg0.max_bonus = 5.0f;
        cfg0.target_misses = 8.0f;
        cfg0.step_up = 0.0f;
        cfg0.step_down = 0.0f;
        mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                             d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                             T, E, K, cfg0);
        auto idx0 = d_idx.download<int32_t>(T * K, stream);
        for (int i = 0; i < 4; ++i) {
            require(idx0[i] == cold_top4[i], "zero-bonus top-4 mismatch");
            require(idx0[4 + i] == cold_tail4[i], "zero-bonus tail-4 mismatch");
        }

        // Large-bonus run (bonus=5.0 -> boosted resident=6.65 > top-1 raw=5.0):
        // Top-4 MUST still be cold_top4; tail-4 MUST become res_cand4; softmax MUST use raw logits!
        d_bonus.upload(std::vector<float>{5.0f}, stream);
        mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                             d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                             T, E, K, cfg0);
        auto idx_b = d_idx.download<int32_t>(T * K, stream);
        auto w_b = d_w.download<float>(T * K, stream);
        for (int t = 0; t < T; ++t) {
            float raw_sel[K];
            for (int i = 0; i < 4; ++i) {
                require(idx_b[t * K + i] == cold_top4[i],
                        "protected top-4 was displaced by cache bonus!");
                require(idx_b[t * K + 4 + i] == res_cand4[i],
                        "tail slot did not select boosted resident expert");
                raw_sel[i] = cold_top4_v[i];
                raw_sel[4 + i] = res_cand4_v[i];
            }
            float max_r = raw_sel[0];
            float sum_e = 0.0f;
            float exp_r[K];
            for (int k = 0; k < K; ++k) {
                exp_r[k] = std::exp(raw_sel[k] - max_r);
                sum_e += exp_r[k];
            }
            float w_sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float expected = exp_r[k] / (sum_e + 1e-20f);
                require(std::fabs(w_b[t * K + k] - expected) < 1e-6f,
                        "softmax weight was distorted by cache bonus (must use raw logits)");
                w_sum += w_b[t * K + k];
            }
            require(std::fabs(w_sum - 1.0f) < 1e-5f, "softmax weights must sum to 1");
        }

        // 5c: Closed-loop adaptive convergence & clamping in [0, max_bonus].
        mp::BonusConfig adapt_cfg;
        adapt_cfg.enabled = true;
        adapt_cfg.protected_k = PK;
        adapt_cfg.max_bonus = 0.30f;
        adapt_cfg.target_misses = 2.0f;
        adapt_cfg.step_up = 0.05f;
        adapt_cfg.step_down = 0.03f;

        d_bonus.upload(std::vector<float>{0.0f}, stream);
        // All selected experts are cold (4 misses from protected_k + 4 from tail = 8 > target 2.0)
        // -> bonus must ramp up by +0.05 and clamp strictly at 0.30.
        std::vector<uint8_t> all_cold(E, 0u);
        d_res.upload(all_cold, stream);
        float prev_b = -1.0f;
        for (int step = 0; step < 12; ++step) {
            mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                                 d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                                 T, E, K, adapt_cfg);
            float cur_b = d_bonus.download<float>(1, stream)[0];
            require(cur_b >= prev_b - 1e-7f && cur_b <= adapt_cfg.max_bonus + 1e-7f,
                    "bonus ramp-up out of bounds");
            prev_b = cur_b;
        }
        require(std::fabs(prev_b - adapt_cfg.max_bonus) < 1e-6f,
                "bonus must converge to max_bonus under sustained high misses");

        // Now mark all experts resident (0 misses < target 2.0) -> bonus must ramp down to 0.0.
        std::vector<uint8_t> all_hot(E, 1u);
        d_res.upload(all_hot, stream);
        for (int step = 0; step < 20; ++step) {
            mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                                 d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                                 T, E, K, adapt_cfg);
            float cur_b = d_bonus.download<float>(1, stream)[0];
            require(cur_b <= prev_b + 1e-7f && cur_b >= 0.0f,
                    "bonus ramp-down out of bounds");
            prev_b = cur_b;
        }
        require(std::fabs(prev_b) < 1e-6f, "bonus must converge to 0.0 under zero misses");
    }

    // 5d: E = 300 (> 256, exercises dual e0/e1 threads), K = 12 (> 8), tie-breaking.
    {
        constexpr int T = 1, E = 300, K = 12, PK = 4;
        std::vector<float> h_logits(E, 0.0f);
        std::vector<uint8_t> h_res(E, 0u);
        h_logits[290] = 3.0f;
        h_logits[291] = 3.0f; // tie -> 290 before 291
        h_logits[280] = 2.5f;
        h_logits[10] = 2.0f;
        // Resident candidate at e = 299 with raw = 0.5 -> boosted 0.5 + 1.0 = 1.5 beats all 0.0s.
        h_logits[299] = 0.5f;
        h_res[299] = 1u;

        DevBuf d_logits, d_res, d_bonus, d_idx, d_w;
        d_logits.upload(h_logits, stream);
        d_res.upload(h_res, stream);
        d_bonus.upload(std::vector<float>{1.0f}, stream);
        d_idx.alloc(K * sizeof(int32_t));
        d_w.alloc(K * sizeof(float));

        mp::BonusConfig cfg;
        cfg.enabled = true;
        cfg.protected_k = PK;
        cfg.max_bonus = 1.0f;
        cfg.step_up = 0.0f;
        cfg.step_down = 0.0f;
        mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                             d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                             T, E, K, cfg);
        auto idx = d_idx.download<int32_t>(K, stream);
        require(idx[0] == 290 && idx[1] == 291 && idx[2] == 280 && idx[3] == 10,
                "E=300 protected top-4 / tie-break mismatch");
        require(idx[4] == 299, "E=300 resident tail boost mismatch");
    }

    check_cuda(cudaStreamDestroy(stream), "destroy stream");
}

// ============================================================================
// Test 6: End-to-End Synthetic Qwen4 EXL3 Offload + CUDA Graph Decode
// ============================================================================

std::vector<uint32_t> run_synthetic_qwen4_e2e(uint32_t offload_mib, bool enable_prefetch, bool enable_bonus) {
    setenv("PERFUSE_MOE_PREFETCH", enable_prefetch ? "1" : "0", 1);
    setenv("PERFUSE_MOE_CACHE_BONUS", enable_bonus ? "1" : "0", 1);
    setenv("PERFUSE_MOE_BONUS_PROTECTED_K", "2", 1);
    setenv("PERFUSE_MOE_PREFETCH_STATS", "0", 1);

    constexpr uint32_t V = 256, H = 256, NH = 8, NKV = 1, D = 256, L = 4;
    constexpr uint32_t HC = 4, RANK = 64, E = 16, K = 4, MOE_I = 128, SH_I = 128;
    constexpr uint32_t NK = 2, NV = 2, DK = 128, DV = 128, CONV_K = 4;
    constexpr uint32_t MAX_SEQ = 128, BLOCK_SIZE = 16, NUM_BLOCKS = 32;

    PerfuseCudaModelConfig cfg{};
    cfg.vocab_size = V;
    cfg.hidden_size = H;
    cfg.intermediate_size = MOE_I;
    cfg.num_hidden_layers = L;
    cfg.num_attention_heads = NH;
    cfg.num_key_value_heads = NKV;
    cfg.head_dim = D;
    cfg.max_seq_len = MAX_SEQ;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.0f;
    cfg.use_fp8 = 0;

    PerfuseCudaQwen4Config q4{};
    q4.hc_count = HC;
    q4.hc_lowrank = RANK;
    q4.rotary_dim = 64;
    q4.linear_key_head_dim = DK;
    q4.linear_value_head_dim = DV;
    q4.linear_num_key_heads = NK;
    q4.linear_num_value_heads = NV;
    q4.linear_conv_kernel_dim = CONV_K;
    q4.num_experts = E;
    q4.num_experts_per_tok = K;
    q4.moe_intermediate_size = MOE_I;
    q4.shared_expert_intermediate_size = SH_I;
    q4.indexer_n_heads = 4;
    q4.indexer_kv_heads = 1;
    q4.indexer_head_dim = 128;
    q4.indexer_budget = 2048;
    q4.indexer_compress_ratio = 4;
    q4.ple_layer_idx = -1;
    q4.layer_is_full_mask = 1u << 3; // layers 0..2 GDN, layer 3 full attention
    q4.output_gate_sigmoid = 1;

    uint64_t h = 0;
    require_api(perfuse_cuda_create(&cfg, &h), "create synthetic qwen4");
    require_api(perfuse_cuda_configure_exl3(h), "configure exl3");
    require_api(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0), "configure qwen4");

    // 32 words per 16x16 tile (rate2=8, 4-bit mul1): each projection = (H/16)*(MOE_I/16)*32*2 = 16*8*64 = 8192 B.
    // Combined per expert (gate + up + down) = 3 * 8192 = 24576 B.
    if (offload_mib > 0) {
        const size_t total_exp = static_cast<size_t>(L) * E;
        std::vector<uint64_t> exp_bytes(total_exp, 3ull * (H / 16) * (MOE_I / 16) * 32ull * 2ull);
        std::vector<uint32_t> exp_order(total_exp);
        for (uint32_t l = 0; l < L; ++l) {
            for (uint32_t e = 0; e < E; ++e) exp_order[l * E + e] = e;
        }
        require_api(perfuse_cuda_plan_qwen4_offload(
                        h, offload_mib, 64, exp_bytes.data(), exp_bytes.size(),
                        exp_order.data(), exp_order.size()),
                    "plan offload");
    }

    std::mt19937 rng(2026u);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    auto load_f16 = [&](const std::string& name, const std::vector<int64_t>& shape) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> w(n);
        for (auto& x : w) x = half_to_bits(__float2half(dist(rng)));
        require_api(perfuse_cuda_load_weight(
                        h, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                        1u, shape.data(), shape.size(),
                        reinterpret_cast<const uint8_t*>(w.data()), w.size() * 2),
                    "load_f16 " + name);
    };
    auto load_hc = [&](const std::string& pfx, bool with_inject) {
        const int64_t hc_h = static_cast<int64_t>(HC) * H;
        load_f16(pfx + ".hc_norm.weight", {hc_h});
        load_f16(pfx + ".input_mix_weight_down.weight", {RANK, hc_h});
        load_f16(pfx + ".input_mix_weight_up.weight", {hc_h, RANK});
        if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, hc_h});
    };

    load_f16("model.embed_tokens.weight", {V, H});
    load_f16("lm_head.weight", {V, H});
    load_hc("model.hyper_connection_mixer", false);

    const int64_t fdim_qkv = 2 * NK * DK + NV * DV;
    const int64_t v_dim = NV * DV;
    for (uint32_t l = 0; l < L; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        load_hc(p + "attn_hyper_connection", true);
        load_hc(p + "mlp_hyper_connection", true);
        if ((q4.layer_is_full_mask >> l) & 1u) {
            load_f16(p + "self_attn.q_norm.weight", {D});
            load_f16(p + "self_attn.k_norm.weight", {D});
            load_synthetic_exl3_weight(h, rng, p + "self_attn.q_proj", H, NH * 2 * D);
            load_synthetic_exl3_weight(h, rng, p + "self_attn.k_proj", H, NKV * D);
            load_synthetic_exl3_weight(h, rng, p + "self_attn.v_proj", H, NKV * D);
            load_synthetic_exl3_weight(h, rng, p + "self_attn.o_proj", NH * D, H);
        } else {
            load_synthetic_exl3_weight(h, rng, p + "linear_attn.in_proj_qkv", H, fdim_qkv);
            load_synthetic_exl3_weight(h, rng, p + "linear_attn.in_proj_z", H, v_dim);
            load_synthetic_exl3_weight(h, rng, p + "linear_attn.out_proj", v_dim, H);
            load_f16(p + "linear_attn.in_proj_b.weight", {NV, H});
            load_f16(p + "linear_attn.in_proj_a.weight", {NV, H});
            load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, CONV_K});
            load_f16(p + "linear_attn.A_log", {NV});
            load_f16(p + "linear_attn.dt_bias", {NV});
            load_f16(p + "linear_attn.norm.weight", {DV});
        }
        load_f16(p + "mlp.gate.weight", {E, H});
        load_f16(p + "mlp.shared_expert_gate.weight", {1, H});
        load_synthetic_exl3_weight(h, rng, p + "mlp.shared_expert.gate_proj", H, SH_I);
        load_synthetic_exl3_weight(h, rng, p + "mlp.shared_expert.up_proj", H, SH_I);
        load_synthetic_exl3_weight(h, rng, p + "mlp.shared_expert.down_proj", SH_I, H);
        for (uint32_t e = 0; e < E; ++e) {
            std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            load_synthetic_exl3_weight(h, rng, ep + "gate_proj", H, MOE_I);
            load_synthetic_exl3_weight(h, rng, ep + "up_proj", H, MOE_I);
            load_synthetic_exl3_weight(h, rng, ep + "down_proj", MOE_I, H);
        }
    }

    require_api(perfuse_cuda_finalize(h, NUM_BLOCKS, BLOCK_SIZE), "finalize synthetic qwen4");

    // Prefill 4 tokens, then decode 8 tokens (exercises CUDA Graph capture + replay).
    std::vector<uint32_t> generated;
    std::vector<uint32_t> prompt = {11u, 22u, 33u, 44u};
    const uint64_t seq_id = 1ull;
    const uint32_t max_blk_per_seq = MAX_SEQ / BLOCK_SIZE;
    std::vector<int32_t> bt(max_blk_per_seq, 0);
    for (uint32_t i = 0; i < max_blk_per_seq; ++i) bt[i] = static_cast<int32_t>(i);
    PerfuseCudaSamplingParams greedy{};
    greedy.temperature = 0.0f;
    greedy.top_p = 1.0f;
    greedy.repetition_penalty = 1.0f;

    auto run_step = [&](const std::vector<uint32_t>& toks, uint32_t start_pos) -> uint32_t {
        const size_t T = toks.size();
        std::vector<uint32_t> pos(T);
        std::vector<int32_t> slots(T);
        for (size_t i = 0; i < T; ++i) {
            pos[i] = start_pos + static_cast<uint32_t>(i);
            slots[i] = static_cast<int32_t>(pos[i]);
        }
        uint32_t qstarts[2] = {0u, static_cast<uint32_t>(T)};
        uint32_t ctx_len = start_pos + static_cast<uint32_t>(T);
        uint32_t sample_idx = static_cast<uint32_t>(T - 1);
        uint32_t step_slot = 0u;
        uint32_t out_tok = 0u;
        require_api(perfuse_cuda_submit_step(
                        h, toks.data(), T, nullptr, 0,
                        pos.data(), T, slots.data(), T,
                        qstarts, 2, &ctx_len, 1,
                        &seq_id, 1, bt.data(), bt.size(), max_blk_per_seq,
                        &sample_idx, 1, &seq_id, 1,
                        &greedy, 1, nullptr, 0, &step_slot),
                    "submit_step");
        require_api(perfuse_cuda_collect_step(h, step_slot, &out_tok, 1), "collect_step");
        return out_tok;
    };

    uint32_t cur = run_step(prompt, 0u);
    generated.push_back(cur);
    for (uint32_t step = 0; step < 8; ++step) {
        cur = run_step({cur}, static_cast<uint32_t>(prompt.size()) + step);
        generated.push_back(cur);
    }

    perfuse_cuda_destroy(h);
    unsetenv("PERFUSE_MOE_PREFETCH");
    unsetenv("PERFUSE_MOE_CACHE_BONUS");
    unsetenv("PERFUSE_MOE_BONUS_PROTECTED_K");
    unsetenv("PERFUSE_MOE_PREFETCH_STATS");
    return generated;
}

void test_e2e_synthetic_qwen4() {
    std::cout << "[6/6] Testing end-to-end synthetic Qwen4 EXL3 offload + CUDA Graph decode..." << std::endl;
    // embed = 256 * 256 * 2 = 128 KiB, total experts = 4 * 16 * 24 KiB = 1536 KiB (~1.5 MiB).
    // Budget 1 MiB -> embed (128 KiB) + ~896 KiB of experts offloaded (~37 of 64 experts cold!).
    auto ref_tokens = run_synthetic_qwen4_e2e(0u, false, false);
    auto off_no_pref = run_synthetic_qwen4_e2e(1u, false, false);
    auto off_with_pref = run_synthetic_qwen4_e2e(1u, true, false);
    require(ref_tokens == off_no_pref, "offload without prefetch diverged from all-resident baseline");
    require(ref_tokens == off_with_pref, "L-1 async prefetch diverged from all-resident baseline!");

    // Smoke-test optional Protected Tail Cache Bonus path through full Qwen4 CUDA Graph decode.
    auto bonus_tokens = run_synthetic_qwen4_e2e(1u, true, true);
    require(bonus_tokens.size() == ref_tokens.size(), "bonus smoke test token count mismatch");
}

} // namespace

int main() {
    try {
        test_lossless_hit_partial_miss();
        test_double_buffer_stress();
        test_cuda_graph_fork_join_replay();
        test_pluggable_sink_trait();
        test_protected_tail_cache_bonus();
        test_e2e_synthetic_qwen4();
        std::cout << "ALL test_cuda_moe_prefetch TESTS PASSED!" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_cuda_moe_prefetch error: " << e.what() << std::endl;
        return 1;
    }
}
