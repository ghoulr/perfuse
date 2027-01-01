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

// Consumer kernel that reads every routed expert's gate, up, and down trellises
// via effective pointer tables and produces a deterministic 64-bit checksum per route.
__global__ void consume_routed_experts_kernel(
    const int32_t* __restrict__ topk_idx,
    const uint32_t* const* __restrict__ gate_ptrs,
    const uint32_t* const* __restrict__ up_ptrs,
    const uint32_t* const* __restrict__ down_ptrs,
    const uint32_t* __restrict__ words,
    uint64_t* __restrict__ out_checksum,
    int spin_iters
) {
    const int m = blockIdx.x;
    const int e = topk_idx[m];
    const uint32_t* g = gate_ptrs[e];
    const uint32_t* u = up_ptrs[e];
    const uint32_t* d = down_ptrs[e];
    const uint32_t n = words[e];

    uint64_t acc = 0ull;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        acc += static_cast<uint64_t>(g[i]) * 1315423911ull + (static_cast<uint64_t>(i) << 1);
    }
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        acc ^= static_cast<uint64_t>(u[i]) * 2654435761ull + (static_cast<uint64_t>(i) << 2);
    }
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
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
    struct Projection {
        DevBuf data, ref_ptrs, off_ptrs;
        MappedPinnedBuf host;
    };
    struct Layer {
        DevBuf router;
        Projection gate, up, down;
    };
    std::deque<Layer> layers;
    std::vector<mp::LayerExpertSpec> specs;
    DevBuf words, logits, topk;
    const int H, E, K;

    SyntheticMoEModel(int hidden, int experts, int k, const std::vector<bool>& cold, uint32_t seed)
        : layers(cold.size()), specs(cold.size()), H(hidden), E(experts), K(k) {
        logits.alloc(mp::MAX_PREFETCH_T * E * sizeof(float));
        topk.alloc(mp::MAX_PREFETCH_T * K * sizeof(int32_t));
        // Mixed bitrates across experts, with equal gate/up/down sizes for each expert.
        std::vector<uint32_t> sizes(E), counts(E);
        for (int e = 0; e < E; ++e) {
            sizes[e] = (e % 3 == 0) ? 4096u : 8192u;
            counts[e] = sizes[e] / sizeof(uint32_t);
        }
        words.upload(counts);
        const size_t total = std::accumulate(counts.begin(), counts.end(), size_t{0});
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

        for (size_t l = 0; l < layers.size(); ++l) {
            auto& layer = layers[l];
            std::vector<__half> gate_h(static_cast<size_t>(E) * H);
            for (auto& v : gate_h) v = __float2half(dist(rng));
            layer.router.upload(gate_h);
            auto& sp = specs[l];
            sp.static_resident.resize(E);
            for (int e = 0; e < E; ++e) sp.static_resident[e] = !cold[l] || e % 2 == 0;
            auto init = [&](Projection& p, int shift) {
                std::vector<uint32_t> data(total);
                for (auto& w : data) w = rng() ^ (static_cast<uint32_t>(l) << shift);
                p.data.upload(data);
                if (cold[l]) {
                    p.host.alloc(total * sizeof(uint32_t));
                    std::memcpy(p.host.host, data.data(), total * sizeof(uint32_t));
                }
                std::vector<const uint32_t*> ref(E), off(E);
                size_t offset = 0;
                for (int e = 0; e < E; ++e) {
                    ref[e] = p.data.as<uint32_t>() + offset;
                    off[e] = sp.static_resident[e] ? ref[e] : static_cast<uint32_t*>(p.host.dev) + offset;
                    offset += counts[e];
                }
                p.ref_ptrs.upload(ref);
                p.off_ptrs.upload(off);
                return p.off_ptrs.as<const uint32_t*>();
            };
            sp.base_gate_ptrs = init(layer.gate, 24);
            sp.base_up_ptrs = init(layer.up, 20);
            sp.base_down_ptrs = init(layer.down, 16);
            sp.gate_bytes = sp.up_bytes = sp.down_bytes = sizes;
        }
        check_cuda(cudaDeviceSynchronize(), "sync synthetic model init");
    }

    void run(cudaStream_t stream, const DevBuf& x, int T, DevBuf& out,
             mp::DefaultPrefetchCoordinator* coord = nullptr, bool stress = false) const {
        const int routes = T * K;
        check_cuda(cudaMemsetAsync(out.ptr, coord ? 0xff : 0, out.bytes, stream), "reset route checksums");
        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& layer = layers[l];
            const auto* xl = x.as<__half>() + l * T * H;
            if (coord && l + 1 < layers.size() && coord->layer_has_cold(l + 1)) {
                coord->enqueue_next_layer(stream, l + 1, xl, layers[l + 1].router.as<__half>(), T);
            }
            mp::launch_predict_topk(stream, xl, layer.router.as<__half>(),
                                    logits.as<float>(), topk.as<int32_t>(), T, H, E, K);
            mp::EffectiveExpertView view{};
            if (!coord) {
                view.gate_ptrs = layer.gate.ref_ptrs.as<const uint32_t*>();
                view.up_ptrs = layer.up.ref_ptrs.as<const uint32_t*>();
                view.down_ptrs = layer.down.ref_ptrs.as<const uint32_t*>();
            } else if (l > 0 && coord->layer_has_cold(l)) {
                coord->wait_layer_ready(stream, l);
                coord->record_stats(stream, l, topk.as<int32_t>(), T);
                view = coord->effective_view(l);
            } else {
                view.gate_ptrs = specs[l].base_gate_ptrs;
                view.up_ptrs = specs[l].base_up_ptrs;
                view.down_ptrs = specs[l].base_down_ptrs;
            }
            const int spin = stress ? (l % 2 == 0 ? 32 : 4) : 16;
            consume_routed_experts_kernel<<<routes, 256, 0, stream>>>(
                topk.as<int32_t>(), view.gate_ptrs, view.up_ptrs, view.down_ptrs,
                words.as<uint32_t>(), out.as<uint64_t>() + l * routes, coord ? spin : 0);
            check_cuda(cudaGetLastError(), "consume routed experts");
        }
    }
};

// ============================================================================
// Test 1: Full Hit / Partial Hit / Full Miss Losslessness & Stats Accuracy
// ============================================================================

void test_lossless_hit_partial_miss() {
    std::cout << "[1/5] Testing L-1 async prefetch (full hit / partial hit / full miss)..." << std::endl;
    constexpr int L = 6, H = 2048, E = 256, K = 8, T = 2;
    SyntheticMoEModel model(H, E, K, std::vector<bool>(L, true), 101u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.max_slots = 2 * K;
    pcfg.enable_stats = true;
    mp::BonusConfig bcfg;

    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);
    require(coord.active(), "coordinator must be active");
    require(!coord.bonus_enabled(), "bonus must be disabled by default");

    std::mt19937 rng(202u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    DevBuf d_x, d_out_ref, d_out_pref;
    d_out_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
    d_out_pref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));

    // Scenario 0: full hit (x_{l+1} == x_l -> 100% top-K recall & 100% cold hit rate)
    // Scenario 1: partial hit (x_{l+1} = x_l + moderate noise -> strictly partial cold hit rate)
    // Scenario 2: full miss (x_{l+1} = -x_l -> 0% top-K recall & 0% cold hit rate)
    for (int scenario = 0; scenario < 3; ++scenario) {
        coord.reset_stats(compute_stream);
        std::vector<__half> hx(static_cast<size_t>(L) * T * H);
        std::vector<__half> base_x(static_cast<size_t>(T) * H);
        for (auto& v : base_x) v = __float2half(dist(rng));

        for (int l = 0; l < L; ++l) {
            auto* xl = hx.data() + static_cast<size_t>(l) * T * H;
            if (scenario == 1 && l > 0) {
                for (size_t i = 0; i < base_x.size(); ++i) {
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
            } else {
                std::copy(base_x.begin(), base_x.end(), xl);
            }
        }
        d_x.upload(hx, compute_stream);
        model.run(compute_stream, d_x, T, d_out_ref);
        model.run(compute_stream, d_x, T, d_out_pref, &coord);

        auto ref_v = d_out_ref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        auto pref_v = d_out_pref.download<uint64_t>(static_cast<size_t>(L) * T * K, compute_stream);
        for (size_t i = 0; i < ref_v.size(); ++i) {
            require(ref_v[i] == pref_v[i],
                    "checksum mismatch in scenario " + std::to_string(scenario) + " at route " + std::to_string(i));
        }

        auto stats = coord.read_stats(compute_stream);
        require(stats.total_routes == static_cast<uint64_t>((L - 1) * T * K), "unexpected total_routes");
        require(stats.total_layer_steps == L - 1 && stats.total_cold_staged > 0, "expected cold staging");
        if (scenario == 0) {
            require(stats.pred_hits == stats.total_routes, "full-hit scenario must have 100% top-K recall");
            require(stats.cold_routes > 0 && stats.cold_prefetch_hits == stats.cold_routes,
                    "full-hit scenario must stage 100% of cold experts");
            // Verify staged pointers actually moved off mapped host into GPU staging VRAM for last layer.
            auto last_eff = coord.effective_view(L - 1);
            std::vector<const uint32_t*> eff_g(E), base_g(E);
            std::vector<uint8_t> eff_r(E);
            check_cuda(cudaMemcpy(eff_g.data(), last_eff.gate_ptrs, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost), "dl eff_g");
            check_cuda(cudaMemcpy(base_g.data(), model.specs.back().base_gate_ptrs, E * sizeof(const uint32_t*), cudaMemcpyDeviceToHost), "dl base_g");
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
            require(stats.cold_routes > 0 && stats.pred_hits == 0 && stats.cold_prefetch_hits == 0,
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
    std::cout << "[2/5] Testing double-buffering race-free stress (T=1,4,8,16 + skipped layers)..." << std::endl;
    constexpr int L = 8, H = 2048, E = 256, K = 8;
    // Layer 0 and Layer 4 have NO cold experts; others have cold experts.
    std::vector<bool> cold_flags = {false, true, true, true, false, true, true, true};
    SyntheticMoEModel model(H, E, K, cold_flags, 303u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.max_slots = 16;
    mp::BonusConfig bcfg;
    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);

    std::mt19937 rng(404u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (int T : {1, 4, 8, 16}) {
        DevBuf d_ref, d_pref, d_x;
        d_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
        d_pref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));

        for (int step = 0; step < 3; ++step) {
            std::vector<__half> hx(static_cast<size_t>(L) * T * H);
            for (auto& v : hx) v = __float2half(dist(rng));
            d_x.upload(hx, compute_stream);

            model.run(compute_stream, d_x, T, d_ref);
            model.run(compute_stream, d_x, T, d_pref, &coord, true);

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
    std::cout << "[3/5] Testing CUDA Graph fork/join capture + 10-round replay consistency..." << std::endl;
    constexpr int L = 6, H = 2048, E = 256, K = 8, T = 2;
    SyntheticMoEModel model(H, E, K, {true, true, true, false, true, true}, 505u);

    cudaStream_t compute_stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking), "create compute_stream");

    mp::PrefetchConfig pcfg;
    pcfg.max_slots = 16;
    pcfg.enable_stats = true;
    mp::BonusConfig bcfg;
    mp::DefaultPrefetchCoordinator coord;
    coord.init(L, H, E, K, model.specs, compute_stream, &pcfg, &bcfg);

    DevBuf d_x, d_out_graph, d_out_ref;
    d_x.alloc(static_cast<size_t>(L) * T * H * sizeof(__half));
    d_out_graph.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));
    d_out_ref.alloc(static_cast<size_t>(L) * T * K * sizeof(uint64_t));

    // Capture the entire multi-layer fork/join prefetch pipeline into a CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(compute_stream, cudaStreamCaptureModeThreadLocal), "BeginCapture");
    model.run(compute_stream, d_x, T, d_out_graph, &coord);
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
        model.run(compute_stream, d_x, T, d_out_ref);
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
// Test 4: Protected Tail Cache Bonus & Closed-Loop Adaptive Convergence
// ============================================================================

void test_protected_tail_cache_bonus() {
    std::cout << "[4/5] Testing Protected Tail Cache Bonus + raw-logit softmax + adaptive loop..." << std::endl;
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    {
        constexpr int T = 2, E = 256, K = 8, PK = 4;
        std::vector<float> h_logits(T * E, -10.0f);
        std::vector<uint8_t> h_res(E, 0u);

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
        h_logits[E + 200] = NAN;
        for (int i = 0; i < 4; ++i) h_res[res_cand4[i]] = 1u;

        DevBuf d_logits, d_res, d_bonus, d_idx, d_w;
        d_logits.upload(h_logits, stream);
        d_res.upload(h_res, stream);
        d_idx.alloc(T * K * sizeof(int32_t));
        d_w.alloc(T * K * sizeof(float));

        auto route = [&](const mp::BonusConfig& cfg) {
            mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                                 d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                                 T, E, K, cfg);
        };
        mp::BonusConfig cfg0;
        cfg0.enabled = true;
        cfg0.protected_k = PK;
        cfg0.max_bonus = 5.0f;
        cfg0.target_misses = 8.0f;
        cfg0.step_up = 0.0f;
        cfg0.step_down = 0.0f;
        d_bonus.upload(std::vector<float>{0.0f}, stream);
        route(cfg0);
        auto idx0 = d_idx.download<int32_t>(T * K, stream);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < PK; ++i) {
                require(idx0[t * K + i] == cold_top4[i], "zero-bonus top-4 mismatch");
                require(idx0[t * K + PK + i] == cold_tail4[i], "zero-bonus tail-4 mismatch");
            }
        }

        // Boosted resident scores exceed the raw winner but can only displace the tail.
        d_bonus.upload(std::vector<float>{5.0f}, stream);
        route(cfg0);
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

        mp::BonusConfig adapt_cfg;
        adapt_cfg.enabled = true;
        adapt_cfg.protected_k = PK;
        adapt_cfg.max_bonus = 0.30f;
        adapt_cfg.target_misses = 2.0f;
        adapt_cfg.step_up = 0.05f;
        adapt_cfg.step_down = 0.03f;

        d_bonus.upload(std::vector<float>{0.0f}, stream);
        auto check_ramp = [&](bool resident, int steps, float start, float delta) {
            d_res.upload(std::vector<uint8_t>(E, resident), stream);
            for (int step = 1; step <= steps; ++step) {
                route(adapt_cfg);
                const float actual = d_bonus.download<float>(1, stream)[0];
                const float expected = std::clamp(start + step * delta, 0.0f, adapt_cfg.max_bonus);
                require(actual >= 0 && actual <= adapt_cfg.max_bonus && std::fabs(actual - expected) < 1e-6f,
                        "incorrect adaptive bonus at step " + std::to_string(step));
            }
        };
        check_ramp(false, 12, 0.0f, adapt_cfg.step_up);
        check_ramp(true, 20, adapt_cfg.max_bonus, -adapt_cfg.step_down);
    }

    // E > 256 exercises both candidates per thread.
    {
        constexpr int T = 1, E = 300, K = 12, PK = 4;
        std::vector<float> h_logits(E, 0.0f);
        std::vector<uint8_t> h_res(E, 0u);
        h_logits[290] = 3.0f;
        h_logits[291] = 3.0f; // tie -> 290 before 291
        h_logits[280] = 2.5f;
        h_logits[10] = 2.0f;
        // Eight tied cold candidates exclude 299 without the bonus.
        std::fill_n(h_logits.begin(), K - PK, 1.0f);
        h_logits[299] = 0.5f;
        h_res[299] = 1u;

        DevBuf d_logits, d_res, d_bonus, d_idx, d_w;
        d_logits.upload(h_logits, stream);
        d_res.upload(h_res, stream);
        d_idx.alloc(K * sizeof(int32_t));
        d_w.alloc(K * sizeof(float));

        mp::BonusConfig cfg;
        cfg.enabled = true;
        cfg.protected_k = PK;
        cfg.max_bonus = 1.0f;
        cfg.step_up = 0.0f;
        cfg.step_down = 0.0f;
        for (float bonus : {0.0f, 1.0f}) {
            d_bonus.upload(std::vector<float>{bonus}, stream);
            mp::launch_router_topk_softmax_bonus(stream, d_logits.as<float>(), d_res.as<uint8_t>(),
                                                 d_bonus.as<float>(), d_idx.as<int32_t>(), d_w.as<float>(),
                                                 T, E, K, cfg);
            const auto idx = d_idx.download<int32_t>(K, stream);
            std::vector<int32_t> expected = {290, 291, 280, 10};
            if (bonus > 0) expected.push_back(299);
            for (int e = 0; expected.size() < K; ++e) expected.push_back(e);
            require(idx == expected, "E=300 bonus selection or tie-break mismatch");
        }
    }

    check_cuda(cudaStreamDestroy(stream), "destroy stream");
}

// ============================================================================
// Test 5: End-to-End Synthetic Qwen4 EXL3 Offload + CUDA Graph Decode
// ============================================================================

std::vector<uint32_t> run_synthetic_qwen4_e2e(uint32_t offload_mib) {
    setenv("PERFUSE_MOE_PREFETCH", offload_mib ? "1" : "0", 1);
    setenv("PERFUSE_MOE_CACHE_BONUS", "0", 1);
    setenv("PERFUSE_MOE_PREFETCH_STATS", "1", 1);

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
        uint32_t out_tok = UINT32_MAX;
        require_api(perfuse_cuda_submit_step(
                        h, toks.data(), T, nullptr, 0,
                        pos.data(), T, slots.data(), T,
                        qstarts, 2, &ctx_len, 1,
                        &seq_id, 1, bt.data(), bt.size(), max_blk_per_seq,
                        &sample_idx, 1, &seq_id, 1,
                        &greedy, 1, nullptr, 0, &step_slot),
                    "submit_step");
        require_api(perfuse_cuda_collect_step(h, step_slot, &out_tok, 1), "collect_step");
        require(out_tok < V, "invalid generated token");
        return out_tok;
    };

    uint32_t cur = run_step(prompt, 0u);
    generated.push_back(cur);
    for (uint32_t step = 0; step < 8; ++step) {
        cur = run_step({cur}, static_cast<uint32_t>(prompt.size()) + step);
        generated.push_back(cur);
    }

    // The C API reports prefetch work only when the coordinator is destroyed.
    char stats[1024]{};
    FILE* capture = fmemopen(stats, sizeof(stats), "w");
    require(capture != nullptr, "open prefetch stats buffer");
    FILE* saved = stderr;
    stderr = capture;
    perfuse_cuda_destroy(h);
    stderr = saved;
    require(std::fclose(capture) == 0, "flush prefetch stats");
    if (*stats) std::fputs(stats, stderr);
    const char* staged = std::strstr(stats, "avg_staged=");
    if (offload_mib) {
        double average = 0;
        require(staged && std::sscanf(staged, "avg_staged=%lf", &average) == 1 && average > 0,
                "expected live prefetch transfers during synthetic decode");
    } else {
        require(!staged, "all-resident model unexpectedly ran prefetch");
    }
    unsetenv("PERFUSE_MOE_PREFETCH");
    unsetenv("PERFUSE_MOE_CACHE_BONUS");
    unsetenv("PERFUSE_MOE_PREFETCH_STATS");
    return generated;
}

void test_e2e_synthetic_qwen4() {
    std::cout << "[5/5] Testing end-to-end synthetic Qwen4 EXL3 offload + CUDA Graph decode..." << std::endl;
    // embed = 256 * 256 * 2 = 128 KiB, total experts = 4 * 16 * 24 KiB = 1536 KiB (~1.5 MiB).
    // Budget 1 MiB -> embed (128 KiB) + ~896 KiB of experts offloaded (~37 of 64 experts cold!).
    auto ref_tokens = run_synthetic_qwen4_e2e(0u);
    auto off_with_pref = run_synthetic_qwen4_e2e(1u);
    require(ref_tokens == off_with_pref, "L-1 async prefetch diverged from all-resident baseline!");
}

} // namespace

int main() {
    try {
        test_lossless_hit_partial_miss();
        test_double_buffer_stress();
        test_cuda_graph_fork_join_replay();
        test_protected_tail_cache_bonus();
        test_e2e_synthetic_qwen4();
        std::cout << "ALL test_cuda_moe_prefetch TESTS PASSED!" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_cuda_moe_prefetch error: " << e.what() << std::endl;
        return 1;
    }
}
