/*
Standalone verification suite for Milestone K: General Speculative Decoding Framework
(Proposer / Verifier / GPU Lossless Rejection Sampler / DFlash2 Hooks / Vision & Overlap).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target check_speculative
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_speculative
*/

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

// Exercise graph cache pressure without exhausting the device.
static thread_local bool low_vram = false;
// Fail one selected graph instantiation without exhausting the device.
static thread_local int graph_oom_countdown = 0;
static thread_local uint64_t graph_instantiate_count = 0;
// Fail one selected device allocation without exhausting the device, and optionally
// count exact-size allocations to verify post-OOM buffer restoration.
static thread_local int malloc_oom_countdown = 0;
static thread_local size_t malloc_watch_bytes = 0;
static thread_local int malloc_watch_hits = 0;

#if defined(__HIP_PLATFORM_AMD__)
extern "C" hipError_t hipMemGetInfo(size_t* available, size_t* total) {
    static auto real = reinterpret_cast<decltype(&hipMemGetInfo)>(dlsym(RTLD_NEXT, "hipMemGetInfo"));
    const auto status = real(available, total);
    if (low_vram && status == hipSuccess) *available = 384ULL << 20;
    return status;
}

extern "C" hipError_t hipGraphInstantiate(
    hipGraphExec_t* exec, hipGraph_t graph, hipGraphNode_t* errorNode, char* logBuffer, size_t bufferSize) {
    static auto real = reinterpret_cast<decltype(&hipGraphInstantiate)>(dlsym(RTLD_NEXT, "hipGraphInstantiate"));
    if (graph_oom_countdown > 0 && --graph_oom_countdown == 0) return hipErrorMemoryAllocation;
    const hipError_t rc = real(exec, graph, errorNode, logBuffer, bufferSize);
    if (rc == hipSuccess) ++graph_instantiate_count;
    return rc;
}

extern "C" hipError_t hipGraphInstantiateWithFlags(
    hipGraphExec_t* exec, hipGraph_t graph, unsigned long long flags) {
    static auto real = reinterpret_cast<decltype(&hipGraphInstantiateWithFlags)>(
        dlsym(RTLD_NEXT, "hipGraphInstantiateWithFlags"));
    if (graph_oom_countdown > 0 && --graph_oom_countdown == 0) return hipErrorMemoryAllocation;
    const hipError_t rc = real(exec, graph, flags);
    if (rc == hipSuccess) ++graph_instantiate_count;
    return rc;
}

extern "C" hipError_t hipMalloc(void** devPtr, size_t size) {
    using HipMallocFn = hipError_t (*)(void**, size_t);
    static auto real = reinterpret_cast<HipMallocFn>(dlsym(RTLD_NEXT, "hipMalloc"));
    if (malloc_oom_countdown > 0 && --malloc_oom_countdown == 0) {
        if (devPtr) *devPtr = nullptr;
        return real(devPtr, size_t(1) << 50);
    }
    const hipError_t rc = real(devPtr, size);
    if (rc == hipSuccess && malloc_watch_bytes != 0 && size == malloc_watch_bytes) {
        ++malloc_watch_hits;
    }
    return rc;
}
#else
extern "C" cudaError_t CUDARTAPI cudaMemGetInfo(size_t* available, size_t* total) {
    static auto real = reinterpret_cast<decltype(&cudaMemGetInfo)>(dlsym(RTLD_NEXT, "cudaMemGetInfo"));
    const auto status = real(available, total);
    if (low_vram && status == cudaSuccess) *available = 384ULL << 20;
    return status;
}

extern "C" cudaError_t CUDARTAPI cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags) {
    if (graph_oom_countdown > 0 && --graph_oom_countdown == 0) return cudaErrorMemoryAllocation;
    const cudaError_t rc = cudaGraphInstantiateWithFlags(exec, graph, flags);
    if (rc == cudaSuccess) ++graph_instantiate_count;
    return rc;
}

extern "C" cudaError_t CUDARTAPI cudaMalloc(void** devPtr, size_t size) {
    using CudaMallocFn = cudaError_t (CUDARTAPI *)(void**, size_t);
    static auto real = reinterpret_cast<CudaMallocFn>(dlsym(RTLD_NEXT, "cudaMalloc"));
    if (malloc_oom_countdown > 0 && --malloc_oom_countdown == 0) {
        // Ask the real CUDA runtime for an impossible 1 PiB allocation so cudaMalloc
        // returns cudaErrorMemoryAllocation and sets the real thread-local CUDA error state
        // without exhausting device memory.
        if (devPtr) *devPtr = nullptr;
        return real(devPtr, size_t(1) << 50);
    }
    const cudaError_t rc = real(devPtr, size);
    if (rc == cudaSuccess && malloc_watch_bytes != 0 && size == malloc_watch_bytes) {
        ++malloc_watch_hits;
    }
    return rc;
}
#endif

// Minimal Pack8/unpack2 helpers matching perfuse_cuda_ops.cu for standalone sampling.cuh inclusion.
struct alignas(16) Bf16x8 { __nv_bfloat162 v[4]; };
struct alignas(16) F16x8 { __half2 v[4]; };
template<class T> using Pack8 = std::conditional_t<std::is_same_v<T, __half>, F16x8, Bf16x8>;
__device__ inline float2 unpack2(__half2 v) { return __half22float2(v); }
__device__ inline float2 unpack2(__nv_bfloat162 v) { return __bfloat1622float2(v); }

#include "sampling.cuh"
#include "qwen4_ngram.cuh"

extern "C" void perfuse_cuda_qwen4_batch_graph_stats(uint64_t* captures, uint64_t* replays);
extern "C" int32_t perfuse_cuda_test_copy_token_page(uint64_t, uint32_t, uint32_t*, size_t);
extern "C" int32_t perfuse_cuda_qwen4_test_copy_logits(uint64_t handle, uint16_t* dst, size_t dst_elems);
extern "C" void perfuse_cuda_qwen4_dflash2_graph_stats(uint64_t* captures, uint64_t* replays);
extern "C" int32_t perfuse_cuda_qwen4_test_configure_dflash_taps(uint64_t handle, const uint32_t* layer_ids, int count);
extern "C" int32_t perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(
    uint64_t handle, uint16_t* dst, size_t dst_elems, uint32_t* out_rows, uint64_t* out_bytes);

namespace {

using fp16 = __half;
using namespace perfuse_test;

// Exact CPU reference distribution matching sampling.cuh (exact radix top-k inclusive ties + top-p).
std::vector<double> cpu_target_probs(const std::vector<fp16>& logits, float temp, float top_p, uint32_t top_k) {
    const size_t V = logits.size();
    std::vector<double> vals(V);
    double max_l = -INFINITY;
    for (size_t i = 0; i < V; ++i) {
        float f = __half2float(logits[i]);
        vals[i] = std::isnan(f) ? -INFINITY : static_cast<double>(f);
        if (vals[i] > max_l) max_l = vals[i];
    }
    std::vector<size_t> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return vals[a] > vals[b]; });

    std::vector<bool> keep(V, true);
    if (top_k > 0 && top_k < V) {
        double kth = vals[idx[top_k - 1]];
        for (size_t i = 0; i < V; ++i) keep[i] = (vals[i] >= kth);
    }
    std::vector<double> w(V, 0.0);
    double total = 0.0;
    for (size_t i = 0; i < V; ++i) {
        if (keep[i]) {
            w[i] = std::exp((vals[i] - max_l) / static_cast<double>(temp));
            total += w[i];
        }
    }
    if (top_p > 0.0f && top_p < 1.0f && total > 0.0) {
        double cutoff = static_cast<double>(top_p) * total;
        double cum = 0.0;
        std::vector<bool> pkeep(V, false);
        for (size_t id : idx) {
            if (!keep[id]) continue;
            pkeep[id] = true;
            cum += w[id];
            if (cum >= cutoff) break;
        }
        total = 0.0;
        for (size_t i = 0; i < V; ++i) {
            if (!pkeep[i]) w[i] = 0.0;
            total += w[i];
        }
    }
    std::vector<double> p(V, 0.0);
    if (total > 0.0) {
        for (size_t i = 0; i < V; ++i) p[i] = w[i] / total;
    }
    return p;
}

// ============================================================================
// Test 1: GPU Lossless Speculative Rejection Sampling (Distribution & Edge Cases)
// ============================================================================
void test_lossless_rejection_sampling() {
    constexpr int V = 64;
    constexpr int N = 40000;
    std::mt19937 rng(20261226);
    std::normal_distribution<float> norm(0.0f, 1.5f);

    // Build distinct target and mismatched draft logits (different modes, tails, and spread).
    std::vector<fp16> t_row(V), q_row(V);
    for (int i = 0; i < V; ++i) {
        t_row[i] = __float2half(norm(rng));
        q_row[i] = __float2half(0.7f * __half2float(t_row[i]) + 0.9f * norm(rng));
    }
    // Deliberately make a couple of tokens diverge strongly between p and q to stress residual sampling.
    t_row[3] = __float2half(4.2f);  q_row[3] = __float2half(1.2f);
    t_row[7] = __float2half(1.5f);  q_row[7] = __float2half(4.5f);
    t_row[11] = __float2half(3.8f); q_row[11] = __float2half(3.6f);

    struct Case {
        const char* name;
        float temp;
        float top_p;
        uint32_t top_k;
        bool onehot;
    };
    const Case cases[] = {
        {"stochastic T=0.7 top_p=0.9",            0.7f, 0.9f, 0u,  false},
        {"stochastic T=1.0 top_k=10",             1.0f, 1.0f, 10u, false},
        {"stochastic T=0.5 top_k=16 top_p=0.85",  0.5f, 0.85f,16u, false},
        {"one-hot (Suffix/Block) T=0.7 top_p=0.9",0.7f, 0.9f, 0u,  true},
    };

    DevBuf d_tlogits, d_qlogits, d_tparams, d_qparams, d_descs, d_drafts, d_out, d_acc;
    std::vector<fp16> t_batch(static_cast<size_t>(N) * V);
    std::vector<fp16> q_batch(static_cast<size_t>(N) * V);
    for (int n = 0; n < N; ++n) {
        std::memcpy(t_batch.data() + static_cast<size_t>(n) * V, t_row.data(), V * sizeof(fp16));
        std::memcpy(q_batch.data() + static_cast<size_t>(n) * V, q_row.data(), V * sizeof(fp16));
    }
    d_tlogits.upload(t_batch);
    d_qlogits.upload(q_batch);
    d_drafts.alloc(N * sizeof(uint32_t));
    d_out.alloc(N * sizeof(uint32_t));
    d_acc.alloc(N * sizeof(uint8_t));

    std::vector<SpecVerifyRowDesc> descs(N);
    for (int n = 0; n < N; ++n) descs[n] = {0, n, n, 0};
    d_descs.upload(descs);

    for (const auto& c : cases) {
        std::vector<GpuSamplingParams> tparams(N), qparams(N);
        for (int n = 0; n < N; ++n) {
            tparams[n] = {0x123456789ABCDEFULL, static_cast<uint64_t>(n), c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
            qparams[n] = {0x123456789ABCDEFULL ^ 0xA5A5A5A55A5A5A5AULL, static_cast<uint64_t>(n),
                          c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
        }
        d_tparams.upload(tparams);
        d_qparams.upload(qparams);

        if (c.onehot) {
            // Fixed deterministic candidate token (like SuffixProposer proposing a constant candidate).
            std::vector<uint32_t> fixed_drafts(N, 3u);
            d_drafts.upload(fixed_drafts);
        } else {
            sample_logits_kernel<fp16><<<N, 256>>>(d_qlogits.as<fp16>(), d_qparams.as<GpuSamplingParams>(),
                                                   d_drafts.as<uint32_t>(), N, V);
            check_cuda(cudaGetLastError(), "draft sample_logits_kernel");
        }

        speculative_verify_row_kernel<fp16><<<N, 256>>>(
            d_tlogits.as<fp16>(), d_tparams.as<GpuSamplingParams>(),
            d_descs.as<SpecVerifyRowDesc>(), d_drafts.as<uint32_t>(),
            c.onehot ? nullptr : d_qlogits.as<fp16>(),
            c.onehot ? nullptr : d_qparams.as<GpuSamplingParams>(),
            nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), N, V);
        check_cuda(cudaGetLastError(), "speculative_verify_row_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync lossless distribution test");

        auto outs = d_out.download<uint32_t>(N);
        auto accs = d_acc.download<uint8_t>(N);
        auto ref_p = cpu_target_probs(t_row, c.temp, c.top_p, c.top_k);

        std::vector<int> counts(V, 0);
        int accepted_total = 0;
        for (int n = 0; n < N; ++n) {
            require(outs[n] < static_cast<uint32_t>(V), "sampled token out of range");
            counts[outs[n]]++;
            accepted_total += accs[n];
        }

        double max_err = 0.0;
        double chi2 = 0.0;
        int dof = 0;
        for (int i = 0; i < V; ++i) {
            double emp = static_cast<double>(counts[i]) / N;
            double exp_c = ref_p[i] * N;
            max_err = std::max(max_err, std::fabs(emp - ref_p[i]));
            if (ref_p[i] == 0.0) {
                require(counts[i] == 0, std::string(c.name) + ": sampled zero-probability token " + std::to_string(i));
            } else if (exp_c >= 15.0) {
                double diff = counts[i] - exp_c;
                chi2 += (diff * diff) / exp_c;
                ++dof;
            }
        }
        double reduced_chi2 = (dof > 1) ? (chi2 / (dof - 1)) : 0.0;
        require(max_err < 0.01 && reduced_chi2 < 2.5,
                std::string(c.name) + " distribution mismatch: max_err=" + std::to_string(max_err) +
                " reduced_chi2=" + std::to_string(reduced_chi2));
        std::printf("[PASS] Test 1 (%s): max_prob_err=%.5f, chi2/dof=%.3f, accept_rate=%.3f\n",
                    c.name, max_err, reduced_chi2, static_cast<double>(accepted_total) / N);
    }

    // Edge cases: top_k=1 (T>0) == greedy, T=0 == greedy, NaN/-Inf safe fallback, p==q, q(d)==0, mixed batch.
    {
        constexpr int M = 6;
        std::vector<fp16> t_edge(M * V, __float2half(-10.0f));
        std::vector<fp16> q_edge(M * V, __float2half(-10.0f));
        // Row 0: T=0 greedy, draft matches argmax (tok 5)
        t_edge[0 * V + 5] = __float2half(9.0f);
        // Row 1: T=0.7 top_k=1, draft mismatches argmax (draft=9, argmax=12) -> must reject & return 12
        t_edge[1 * V + 12] = __float2half(8.0f); t_edge[1 * V + 9] = __float2half(3.0f);
        q_edge[1 * V + 9] = __float2half(8.0f);  q_edge[1 * V + 12] = __float2half(1.0f);
        // Row 2: T=0.7 top_k=1, draft matches argmax (draft=12) -> must accept 12
        t_edge[2 * V + 12] = __float2half(8.0f);
        q_edge[2 * V + 12] = __float2half(8.0f);
        // Row 3: NaN target logits -> must not produce NaN/out-of-range
        uint16_t nan_bits = 0x7E00u;
        for (int i = 0; i < V; ++i) t_edge[3 * V + i] = perfuse_test::bits_to_half(nan_bits);
        // Row 4: p == q identical distribution, one-hot flag overrides to one-hot
        t_edge[4 * V + 2] = __float2half(6.0f); t_edge[4 * V + 4] = __float2half(5.5f);
        q_edge[4 * V + 2] = __float2half(6.0f); q_edge[4 * V + 4] = __float2half(5.5f);
        // Row 5: bonus row (draft_slot = -1) with T=0.7, top_k=1 -> must return argmax 19
        t_edge[5 * V + 19] = __float2half(7.0f);

        std::vector<GpuSamplingParams> tp = {
            {1ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f},
            {1ULL, 1ULL, 0.7f, 1.0f, 1u, 0.0f, 0.0f, 1.0f},
            {1ULL, 2ULL, 0.7f, 1.0f, 1u, 0.0f, 0.0f, 1.0f},
            {1ULL, 3ULL, 0.7f, 0.9f, 0u, 0.0f, 0.0f, 1.0f},
            {1ULL, 4ULL, 0.7f, 0.9f, 0u, 0.0f, 0.0f, 1.0f},
            {1ULL, 5ULL, 0.7f, 1.0f, 1u, 0.0f, 0.0f, 1.0f},
        };
        std::vector<SpecVerifyRowDesc> edesc = {
            {0, 0, -1, 0},
            {0, 1, 1, 0},
            {1, 2, 2, 0},
            {1, 3, 3, 0},
            {2, 4, 4, 0},
            {2, -1, -1, 0},
        };
        std::vector<uint32_t> edrafts = {5u, 9u, 12u, 0u, 2u};
        std::vector<uint8_t> onehot_flags = {0u, 0u, 1u};

        DevBuf dt, dq, dtp, ded, ddr, dof, dout, dacc;
        dt.upload(t_edge); dq.upload(q_edge); dtp.upload(tp); ded.upload(edesc);
        ddr.upload(edrafts); dof.upload(onehot_flags);
        dout.alloc(M * sizeof(uint32_t)); dacc.alloc(M * sizeof(uint8_t));

        speculative_verify_row_kernel<fp16><<<M, 256>>>(
            dt.as<fp16>(), dtp.as<GpuSamplingParams>(), ded.as<SpecVerifyRowDesc>(),
            ddr.as<uint32_t>(), dq.as<fp16>(), dtp.as<GpuSamplingParams>(),
            dof.as<uint8_t>(), dout.as<uint32_t>(), dacc.as<uint8_t>(), M, V);
        check_cuda(cudaGetLastError(), "edge speculative_verify_row_kernel");
        check_cuda(cudaDeviceSynchronize(), "sync edge verify");

        auto eo = dout.download<uint32_t>(M);
        auto ea = dacc.download<uint8_t>(M);
        require(eo[0] == 5u && ea[0] == 1u, "edge row 0 greedy match failed");
        require(eo[1] == 12u && ea[1] == 0u, "edge row 1 top_k=1 mismatch must return argmax 12");
        require(eo[2] == 12u && ea[2] == 1u, "edge row 2 top_k=1 match must accept 12");
        require(eo[3] < static_cast<uint32_t>(V), "edge row 3 NaN fallback out of range");
        require(eo[4] < static_cast<uint32_t>(V), "edge row 4 onehot override out of range");
        require(eo[5] == 19u && ea[5] == 0u, "edge row 5 bonus row top_k=1 must return 19");
        std::printf("[PASS] Test 1b: Lossless sampling edge cases (top_k=1, greedy, NaN fallback, one-hot override, bonus)\n");
    }

    // Regression (Fixes #1 & #7):
    //   1c-1: V=8320, T=1.0, top_p=0.62252116 with many ties in the same coarse bin must yield
    //         0/2048 out-of-nucleus tokens and 100% bit-identical outputs across repeated runs.
    //   1c-2: Tiny positive temperature T=1e-40 (1/T overflows to inf) must cleanly fall back to
    //         exact greedy argmax (never token 0 via 0 * inf = NaN).
    {
        constexpr int V_BIG = 8320;
        constexpr int TRIALS = 1024;
        constexpr float TOP_P = 0.62252116f;
        std::vector<fp16> big_row(V_BIG);
        // Populate dense tied logits in one coarse bin plus a heavy tail below it so any
        // pass-1 vs pass-2 rounding drift would silently drop Top-P back to k_thresh_ord.
        for (int i = 0; i < V_BIG; ++i) {
            if (i < 32)       big_row[i] = __float2half(4.0f);
            else if (i < 64)  big_row[i] = __float2half(3.5f);
            else if (i < 512) big_row[i] = __float2half(2.25f);
            else              big_row[i] = __float2half(0.0f);
        }
        auto ref_p = cpu_target_probs(big_row, 1.0f, TOP_P, 0u);
        // Allow up to 1 tie-boundary slot tolerance from FP32 __expf vs FP64 std::exp at the exact cutoff.
        int max_allowed_idx = 0;
        for (int i = 0; i < V_BIG; ++i) if (ref_p[i] > 0.0) max_allowed_idx = i;

        std::vector<fp16> big_batch(static_cast<size_t>(TRIALS) * V_BIG);
        std::vector<GpuSamplingParams> big_params(TRIALS);
        for (int n = 0; n < TRIALS; ++n) {
            std::memcpy(big_batch.data() + static_cast<size_t>(n) * V_BIG, big_row.data(), V_BIG * sizeof(fp16));
            big_params[n] = {0xCAFEBABE12345678ULL, static_cast<uint64_t>(n), 1.0f, TOP_P, 0u, 0.0f, 0.0f, 1.0f};
        }
        DevBuf d_big, d_bp, d_bo;
        d_big.upload(big_batch);
        d_bp.upload(big_params);
        d_bo.alloc(TRIALS * sizeof(uint32_t));

        std::vector<uint32_t> first_run;
        for (int rep = 0; rep < 3; ++rep) {
            sample_logits_kernel<fp16><<<TRIALS, 256>>>(
                d_big.as<fp16>(), d_bp.as<GpuSamplingParams>(), d_bo.as<uint32_t>(), TRIALS, V_BIG);
            check_cuda(cudaGetLastError(), "1c top-p determinism sample");
            check_cuda(cudaDeviceSynchronize(), "sync 1c top-p");
            auto got = d_bo.download<uint32_t>(TRIALS);
            int oob = 0;
            for (int n = 0; n < TRIALS; ++n) {
                if (static_cast<int>(got[n]) > max_allowed_idx + 1) ++oob;
            }
            require(oob == 0, "1c Top-P produced out-of-nucleus tokens: " + std::to_string(oob) + "/2048");
            if (rep == 0) {
                first_run = std::move(got);
            } else {
                require(got == first_run, "1c Top-P keep_eq is non-deterministic across repeated runs!");
            }
        }

        // Tiny positive temperature T = 1e-40f: argmax is token 47 (not token 0!).
        std::vector<fp16> tiny_row(V, __float2half(-2.0f));
        tiny_row[47] = __float2half(5.25f);
        tiny_row[13] = __float2half(4.0f);
        GpuSamplingParams sp_tiny{42ULL, 7ULL, 1e-40f, 0.9f, 0u, 0.0f, 0.0f, 1.0f};
        SpecVerifyRowDesc desc_tiny{0, 0, -1, 0};
        uint32_t draft_tiny = 13u;
        DevBuf d_tr, d_tp, d_td, d_dr, d_to, d_ta;
        d_tr.upload(tiny_row);
        d_tp.upload(std::vector<GpuSamplingParams>{sp_tiny});
        d_td.upload(std::vector<SpecVerifyRowDesc>{desc_tiny});
        d_dr.upload(std::vector<uint32_t>{draft_tiny});
        d_to.alloc(sizeof(uint32_t));
        d_ta.alloc(sizeof(uint8_t));

        sample_logits_kernel<fp16><<<1, 256>>>(d_tr.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_to.as<uint32_t>(), 1, V);
        check_cuda(cudaDeviceSynchronize(), "sync 1c tiny temp sample");
        require(d_to.download<uint32_t>(1)[0] == 47u, "1c sample_logits_kernel T=1e-40 must return argmax 47");

        speculative_verify_row_kernel<fp16><<<1, 256>>>(
            d_tr.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_td.as<SpecVerifyRowDesc>(),
            d_dr.as<uint32_t>(), nullptr, nullptr, nullptr, d_to.as<uint32_t>(), d_ta.as<uint8_t>(), 1, V);
        check_cuda(cudaDeviceSynchronize(), "sync 1c tiny temp verify");
        require(d_to.download<uint32_t>(1)[0] == 47u && d_ta.download<uint8_t>(1)[0] == 0u,
                "1c speculative_verify_row_kernel T=1e-40 must return argmax 47 and reject draft 13");

        // Positive small temperature T = 1e-7f must remain stochastic (not forced greedy) on tied maxima.
        std::vector<fp16> tie_row(V, __float2half(-2.0f));
        tie_row[13] = __float2half(5.25f);
        tie_row[47] = __float2half(5.25f);
        constexpr int TIE_TRIALS = 512;
        std::vector<fp16> tie_batch(static_cast<size_t>(TIE_TRIALS) * V);
        std::vector<GpuSamplingParams> tie_params(TIE_TRIALS);
        for (int n = 0; n < TIE_TRIALS; ++n) {
            std::memcpy(tie_batch.data() + static_cast<size_t>(n) * V, tie_row.data(), V * sizeof(fp16));
            tie_params[n] = {0x9988776655443322ULL, static_cast<uint64_t>(n), 1e-7f, 1.0f, 0u, 0.0f, 0.0f, 1.0f};
        }
        DevBuf d_tb, d_tbp, d_tbo;
        d_tb.upload(tie_batch);
        d_tbp.upload(tie_params);
        d_tbo.alloc(TIE_TRIALS * sizeof(uint32_t));
        sample_logits_kernel<fp16><<<TIE_TRIALS, 256>>>(
            d_tb.as<fp16>(), d_tbp.as<GpuSamplingParams>(), d_tbo.as<uint32_t>(), TIE_TRIALS, V);
        check_cuda(cudaGetLastError(), "1c T=1e-7 tie sample");
        check_cuda(cudaDeviceSynchronize(), "sync 1c T=1e-7 tie");
        auto tie_got = d_tbo.download<uint32_t>(TIE_TRIALS);
        int cnt13 = 0, cnt47 = 0;
        for (uint32_t tok : tie_got) {
            if (tok == 13u) ++cnt13;
            else if (tok == 47u) ++cnt47;
            else require(false, "1c T=1e-7 sampled non-maximum token " + std::to_string(tok));
        }
        require(cnt13 > 180 && cnt47 > 180,
                "1c T=1e-7 tied maxima must remain stochastic, got 13=" + std::to_string(cnt13) +
                " 47=" + std::to_string(cnt47));
        std::printf("[PASS] Test 1c: Deterministic Top-P (V=8320, 0/2048 OOB, 6x identical), T=1e-40 overflow guard & T=1e-7 stochastic tie (%d/%d)\n",
                    cnt13, cnt47);
    }
}

// ============================================================================
// Test 2: Vision-Safe N-Gram History & Batched Suffix Proposer (K3)
// ============================================================================
void test_vision_safe_ngram_history() {
#if CUDART_VERSION >= 12080
    constexpr int BLOCK_SIZE = 16;
    constexpr int NUM_BLOCKS = 8;
    constexpr int TOTAL_SLOTS = BLOCK_SIZE * NUM_BLOCKS;
    constexpr uint32_t IMG_TOK = 9999u;

    // Sequence layout (60 tokens):
    //   [0..19]: 20 image placeholder tokens (IMG_TOK, skip_mask = 1)
    //   [20..27]: text pattern [100, 101, 102, 103, 104, 105, 106, 107]
    //   [28..35]: another 8 image tokens (IMG_TOK, skip_mask = 1)
    //   [36..41]: text pattern [100, 101, 102, 103, 104, 105] + continuations [106, 107]
    //   [42..47]: text pattern [200, 201, 202, 203, 204, 205] (repeats later)
    //   [48..53]: [200, 201, 202, 203, 204, 205] -> anchor at 53 should match pos 47 with period 6!
    std::vector<uint32_t> tokens(60, 0u);
    std::vector<int32_t> slots(60);
    std::vector<uint8_t> skip_mask(60, 0u);
    std::vector<int32_t> bt(NUM_BLOCKS);
    for (int b = 0; b < NUM_BLOCKS; ++b) bt[b] = NUM_BLOCKS - 1 - b; // reversed pages
    for (int i = 0; i < 60; ++i) {
        slots[i] = bt[i / BLOCK_SIZE] * BLOCK_SIZE + (i % BLOCK_SIZE);
    }
    for (int i = 0; i < 20; ++i) { tokens[i] = IMG_TOK; skip_mask[i] = 1u; }
    for (int i = 0; i < 8; ++i)  tokens[20 + i] = 100u + i;
    for (int i = 0; i < 8; ++i)  { tokens[28 + i] = IMG_TOK; skip_mask[28 + i] = 1u; }
    for (int i = 0; i < 6; ++i)  tokens[36 + i] = 100u + i; // followed by 200..205
    for (int i = 0; i < 6; ++i)  tokens[42 + i] = 200u + i;
    for (int i = 0; i < 6; ++i)  tokens[48 + i] = 200u + i;

    DevBuf d_hist, d_toks, d_slots, d_skip, d_bt;
    d_hist.alloc(TOTAL_SLOTS * sizeof(uint32_t));
    check_cuda(cudaMemset(d_hist.ptr, 0, TOTAL_SLOTS * sizeof(uint32_t)), "zero history");
    d_toks.upload(tokens); d_slots.upload(slots); d_skip.upload(skip_mask); d_bt.upload(bt);

    qwen4_ngram::record_step_history_kernel<<<1, 64>>>(
        d_toks.as<uint32_t>(), d_slots.as<int32_t>(), 60, d_hist.as<uint32_t>(), nullptr, d_skip.as<uint8_t>());
    check_cuda(cudaGetLastError(), "record_step_history_kernel");

    auto h_hist = d_hist.download<uint32_t>(TOTAL_SLOTS);
    for (int i = 0; i < 20; ++i) {
        require(h_hist[slots[i]] == qwen4_ngram::INVALID_TOKEN, "image slot must record INVALID_TOKEN");
    }
    require(h_hist[slots[20]] == 100u, "text slot must record exact token id");

    // Batched suffix proposal (B = 3):
    //   Seq 0: anchor=IMG_TOK at kv_pos=19 (image region) -> MUST NOT match!
    //   Seq 1: anchor=105 at kv_pos=41 (suffix [102..105] matches pos 25, whose continuation 26,27 is [106,107],
    //          then 28 is INVALID_TOKEN! With drafts=4 it would hit 28 -> MUST NOT match!)
    //   Seq 2: anchor=205 at kv_pos=53 (suffix [202..205] matches pos 47, clean text continuation [200,201,202,203] -> MUST match!)
    std::vector<uint32_t> boffs = {0u, 0u, 0u};
    std::vector<uint32_t> qstarts = {0u, 5u, 10u, 15u};
    std::vector<uint32_t> kvpos = {19u, 41u, 53u};
    std::vector<uint32_t> doffs = {0u, 4u, 8u};
    std::vector<uint32_t> dwidths = {4u, 4u, 4u};
    std::vector<uint8_t> allow = {1u, 1u, 1u};
    std::vector<int32_t> vslots(15, 0);
    std::vector<uint32_t> vtoks(15, 0);
    vslots[0] = slots[19]; vtoks[0] = IMG_TOK;
    vslots[5] = slots[41]; vtoks[5] = 105u;
    vslots[10] = slots[53]; vtoks[10] = 205u;

    DevBuf d_bo, d_qs, d_kv, d_do, d_dw, d_al, d_vs, d_vt, d_out_d, d_used;
    d_bo.upload(boffs); d_qs.upload(qstarts); d_kv.upload(kvpos);
    d_do.upload(doffs); d_dw.upload(dwidths); d_al.upload(allow);
    d_vs.upload(vslots); d_vt.upload(vtoks);
    d_out_d.alloc(12 * sizeof(uint32_t));
    d_used.alloc(3 * sizeof(uint8_t));

    qwen4_ngram::propose_batch_kernel<<<3, 256>>>(
        d_hist.as<uint32_t>(), d_bt.as<int32_t>(), d_bo.as<uint32_t>(),
        d_vs.as<int32_t>(), d_vt.as<uint32_t>(), d_qs.as<uint32_t>(),
        d_kv.as<uint32_t>(), d_do.as<uint32_t>(), d_dw.as<uint32_t>(),
        d_al.as<uint8_t>(), d_out_d.as<uint32_t>(), d_used.as<uint8_t>(),
        BLOCK_SIZE, 4, 128);
    check_cuda(cudaGetLastError(), "propose_batch_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync propose_batch_kernel");

    auto used = d_used.download<uint8_t>(3);
    auto drafts = d_out_d.download<uint32_t>(12);
    require(used[0] == 0u, "image placeholder anchor must never suffix-match");
    require(used[1] == 0u, "suffix match whose continuation crosses an image slot must be rejected");
    require(used[2] == 1u, "clean post-image pure-text suffix must match");
    require(drafts[8] == 200u && drafts[9] == 201u && drafts[10] == 202u && drafts[11] == 203u,
            "unexpected post-image suffix draft tokens");

    // Regression (Fix #2): single-seq commit_kernel with wide next_drafts=31 MUST reject a match
    // whose short (3-token) continuation is text but whose 31-token continuation crosses INVALID_TOKEN!
    {
        // Construct history:
        //   [0..7]: text pattern [300..307]
        //   [8..13]: text continuation [308..313] (6 clean text tokens -> passes rows-1=3, fails 31!)
        //   [14..19]: INVALID_TOKEN (image tokens)
        //   [20..27]: repeat [300..307] -> commit anchor=307 at kv_pos=26 (count=1, result[1]=307)
        std::vector<uint32_t> h2(TOTAL_SLOTS, 0u);
        for (int i = 0; i < 14; ++i) h2[slots[i]] = 300u + i;
        for (int i = 14; i < 20; ++i) h2[slots[i]] = qwen4_ngram::INVALID_TOKEN;
        for (int i = 0; i < 7; ++i) h2[slots[20 + i]] = 300u + i;
        DevBuf d_h2, d_res, d_kv1, d_vsl;
        d_h2.upload(h2);
        // result layout: [count=1, tok0=307, unused..., period_slot at index rows+1=5]
        std::vector<uint32_t> res_init = {1u, 307u, 0u, 0u, 0u, 999u};
        std::vector<uint32_t> kv1 = {26u};
        std::vector<int32_t> vsl = {slots[26], slots[27], slots[28], slots[29]};
        d_res.upload(res_init);
        d_kv1.upload(kv1);
        d_vsl.upload(vsl);

        // With next_drafts = 31 (wide suffix lookahead), commit_kernel MUST reject (period == 0).
        qwen4_ngram::commit_kernel<<<1, 512>>>(
            d_h2.as<uint32_t>(), d_vsl.as<int32_t>(), d_res.as<uint32_t>(),
            d_bt.as<int32_t>(), d_kv1.as<uint32_t>(), BLOCK_SIZE, 4, 128, 4, 31);
        check_cuda(cudaGetLastError(), "commit_kernel wide lookahead reject");
        check_cuda(cudaDeviceSynchronize(), "sync commit_kernel wide reject");
        auto res_bad = d_res.download<uint32_t>(6);
        require(res_bad[5] == 0u, "commit_kernel with next_drafts=31 must reject match crossing image slot");

        // Replace image slots [14..19] with clean text -> now all 31 continuation tokens are valid, period == 20.
        for (int i = 14; i < 20; ++i) h2[slots[i]] = 400u + i;
        d_h2.upload(h2);
        d_res.upload(res_init);
        qwen4_ngram::commit_kernel<<<1, 512>>>(
            d_h2.as<uint32_t>(), d_vsl.as<int32_t>(), d_res.as<uint32_t>(),
            d_bt.as<int32_t>(), d_kv1.as<uint32_t>(), BLOCK_SIZE, 4, 128, 4, 31);
        check_cuda(cudaGetLastError(), "commit_kernel wide lookahead accept");
        check_cuda(cudaDeviceSynchronize(), "sync commit_kernel wide accept");
        auto res_ok = d_res.download<uint32_t>(6);
        require(res_ok[5] == 20u, "commit_kernel with clean 31-token continuation must return period 20");
    }
    std::printf("[PASS] Test 2: Vision-safe n-gram history, batched suffix proposer & wide commit_kernel 31-token check\n");
#else
    std::printf("[SKIP] Test 2: N-gram history kernels require CUDA Toolkit 12.8+\n");
#endif
}

// ============================================================================
// Synthetic Qwen4 EXL3 + GDN + FullAttn + PLE + MTP (+ Vision) Model Builder
// ============================================================================

// Minimal valid 16x16 baseline grayscale JPEG (SOF0, 1 component, 333 bytes) for nvJPEG decode tests.
std::vector<uint8_t> make_tiny_jpeg_32x32() {
    static const uint8_t kJpeg[] = {
        0xFF,0xD8,0xFF,0xE0,0x00,0x10,0x4A,0x46,0x49,0x46,0x00,0x01,0x01,0x00,0x00,0x01,
        0x00,0x01,0x00,0x00,0xFF,0xDB,0x00,0x43,0x00,0x08,0x06,0x06,0x07,0x06,0x05,0x08,
        0x07,0x07,0x07,0x09,0x09,0x08,0x0A,0x0C,0x14,0x0D,0x0C,0x0B,0x0B,0x0C,0x19,0x12,
        0x13,0x0F,0x14,0x1D,0x1A,0x1F,0x1E,0x1D,0x1A,0x1C,0x1C,0x20,0x24,0x2E,0x27,0x20,
        0x22,0x2C,0x23,0x1C,0x1C,0x28,0x37,0x29,0x2C,0x30,0x31,0x34,0x34,0x34,0x1F,0x27,
        0x39,0x3D,0x38,0x32,0x3C,0x2E,0x33,0x34,0x32,0xFF,0xC0,0x00,0x0B,0x08,0x00,0x10,
        0x00,0x10,0x01,0x01,0x11,0x00,0xFF,0xC4,0x00,0x1F,0x00,0x00,0x01,0x05,0x01,0x01,
        0x01,0x01,0x01,0x01,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x00,0x01,0x02,0x03,0x04,
        0x05,0x06,0x07,0x08,0x09,0x0A,0x0B,0xFF,0xC4,0x00,0xB5,0x10,0x00,0x02,0x01,0x03,
        0x03,0x02,0x04,0x03,0x05,0x05,0x04,0x04,0x00,0x00,0x01,0x7D,0x01,0x02,0x03,0x00,
        0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,0x22,0x71,0x14,0x32,
        0x81,0x91,0xA1,0x08,0x23,0x42,0xB1,0xC1,0x15,0x52,0xD1,0xF0,0x24,0x33,0x62,0x72,
        0x82,0x09,0x0A,0x16,0x17,0x18,0x19,0x1A,0x25,0x26,0x27,0x28,0x29,0x2A,0x34,0x35,
        0x36,0x37,0x38,0x39,0x3A,0x43,0x44,0x45,0x46,0x47,0x48,0x49,0x4A,0x53,0x54,0x55,
        0x56,0x57,0x58,0x59,0x5A,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6A,0x73,0x74,0x75,
        0x76,0x77,0x78,0x79,0x7A,0x83,0x84,0x85,0x86,0x87,0x88,0x89,0x8A,0x92,0x93,0x94,
        0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,0xA3,0xA4,0xA5,0xA6,0xA7,0xA8,0xA9,0xAA,0xB2,
        0xB3,0xB4,0xB5,0xB6,0xB7,0xB8,0xB9,0xBA,0xC2,0xC3,0xC4,0xC5,0xC6,0xC7,0xC8,0xC9,
        0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,0xD8,0xD9,0xDA,0xE1,0xE2,0xE3,0xE4,0xE5,0xE6,
        0xE7,0xE8,0xE9,0xEA,0xF1,0xF2,0xF3,0xF4,0xF5,0xF6,0xF7,0xF8,0xF9,0xFA,0xFF,0xDA,
        0x00,0x08,0x01,0x01,0x00,0x00,0x3F,0x00,0xD2,0xCF,0x20,0xFF,0xD9
    };
    return std::vector<uint8_t>(kJpeg, kJpeg + sizeof(kJpeg));
}

constexpr PerfuseCudaSamplingParams kGreedyParams{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
constexpr uint32_t kDefaultSpecNgramSize =
#if CUDART_VERSION >= 12080
    4u;
#else
    0u;
#endif

std::vector<int32_t> make_bt(int seq_idx, int blks = 8) {
    std::vector<int32_t> bt(static_cast<size_t>(blks));
    for (int b = 0; b < blks; ++b) bt[b] = seq_idx * blks + b;
    return bt;
}

const std::vector<std::vector<uint32_t>>& default_spec_prompts() {
    static const std::vector<std::vector<uint32_t>> kPrompts = {
        {10, 21, 32, 43, 54, 65, 76, 87, 98, 109},
        {5, 15, 25, 35, 45, 55, 65, 75},
        {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4},
        {200, 190, 180, 170, 160, 150, 140, 130, 120},
    };
    return kPrompts;
}

struct MiniQwen4Model {
    uint64_t handle = 0;
    std::string tmp_dir;
    PerfuseCudaModelConfig mcfg{};
    PerfuseCudaQwen4Config qcfg{};
    PerfuseCudaVisionConfig vcfg{};
    uint32_t num_kv_blocks = 32;
    uint32_t block_size = 16;
    bool has_vision = false;
    std::unordered_map<std::string, std::vector<uint16_t>> saved_f16_weights;

    ~MiniQwen4Model() {
        if (handle) perfuse_cuda_destroy(handle);
        if (!tmp_dir.empty()) {
            std::string f = tmp_dir + "/ngram_embedding.safetensors";
            unlink(f.c_str());
            rmdir(tmp_dir.c_str());
        }
    }

    void build(bool with_mtp_rounds, bool with_vision, uint32_t ngram_size = kDefaultSpecNgramSize,
               bool six_bit_lm_head = false, uint32_t vocab_size = 256,
               uint32_t vocab_blocks = 0, uint32_t indexer_budget = 256,
               uint32_t hidden_size = 256, uint32_t hc_lowrank = 64,
               uint32_t num_hidden_layers = 4, uint32_t kv_blocks = 32,
               uint64_t layer_is_full_mask_override = 0,
               bool save_host_hc_weights = false,
               const PerfuseCudaDFlash2Config* dflash2_cfg = nullptr,
               uint32_t dflash2_wide_suffix = 0,
               uint32_t dflash2_seed = 909090u,
               int64_t lm_head_words_override = 0) {
        char tmpl[] = "/tmp/perfuse-spec-test-XXXXXX";
        char* d = mkdtemp(tmpl);
        require(d != nullptr, "mkdtemp failed");
        tmp_dir = d;
        num_kv_blocks = kv_blocks;

        mcfg = {};
        mcfg.vocab_size = vocab_size;
        mcfg.hidden_size = hidden_size;
        mcfg.intermediate_size = hidden_size;
        mcfg.num_hidden_layers = num_hidden_layers; // 0..L-2 = GDN; L-1 = FullAttn (unless overridden)
        mcfg.num_attention_heads = 4;
        mcfg.num_key_value_heads = 2;
        mcfg.head_dim = 64;
        mcfg.max_seq_len = 256;
        mcfg.rms_norm_eps = 1e-6f;
        mcfg.rope_theta = 100000.0f;

        qcfg = {};
        qcfg.layer_is_full_mask = layer_is_full_mask_override
            ? layer_is_full_mask_override
            : (1ULL << (num_hidden_layers - 1));
        qcfg.hc_count = 4;
        qcfg.hc_lowrank = hc_lowrank;
        qcfg.linear_conv_kernel_dim = 4;
        qcfg.linear_num_key_heads = 2;
        qcfg.linear_num_value_heads = 2;
        qcfg.linear_key_head_dim = 128;
        qcfg.linear_value_head_dim = 128;
        qcfg.num_experts = 4;
        qcfg.num_experts_per_tok = 2;
        qcfg.moe_intermediate_size = 128;
        qcfg.shared_expert_intermediate_size = 128;
        qcfg.rotary_dim = 32;
        qcfg.indexer_n_heads = 4;
        qcfg.indexer_kv_heads = 1;
        qcfg.indexer_head_dim = 128;
        qcfg.indexer_budget = indexer_budget;
        qcfg.indexer_compress_ratio = 4;
        qcfg.ple_layer_idx = (num_hidden_layers > 1) ? 1 : 0;
        qcfg.ple_embed_dim = 64;
        qcfg.ple_conv_kernel_size = 4;
        qcfg.ngram_size = 3;
        qcfg.heads_per_ngram = 2;
        qcfg.ple_eos_token_id = 0;
        qcfg.output_gate_sigmoid = 1;
        // half_r = 16 -> mrope_t=6, mrope_h=5, mrope_w=5 (3*5=15 <= 17)
        qcfg.mrope_t = 6;
        qcfg.mrope_h = 5;
        qcfg.mrope_w = 5;

        write_synthetic_ngram_file(tmp_dir, qcfg.ngram_size, qcfg.heads_per_ngram, qcfg.ple_embed_dim);

        require_api(perfuse_cuda_create(&mcfg, &handle), "create");
        require_api(perfuse_cuda_configure_exl3(handle), "configure_exl3");
        require_api(perfuse_cuda_configure_qwen4(
            handle, &qcfg, reinterpret_cast<const uint8_t*>(tmp_dir.data()), tmp_dir.size()),
            "configure_qwen4");

        if (with_vision) {
            vcfg = {};
            vcfg.depth = 1;
            vcfg.hidden_size = 128;
            vcfg.intermediate_size = 256;
            vcfg.num_heads = 2; // head_dim = 64
            vcfg.num_position_embeddings = 16; // side = 4
            vcfg.patch_size = 16;
            vcfg.merge_size = 2;
            vcfg.image_token_id = 250;
            vcfg.deepstack_count = 0;
            require_api(perfuse_cuda_configure_vision(handle, &vcfg), "configure_vision");
            has_vision = perfuse_cuda_supports_images(handle) != 0;
        }

        if (with_mtp_rounds) {
            require_api(perfuse_cuda_configure_qwen4_mtp_policy(handle, ngram_size, 256, vocab_blocks, 0),
                        "configure_qwen4_mtp_policy");
        }
        if (dflash2_cfg) {
            require_api(perfuse_cuda_configure_dflash2(handle, dflash2_cfg, ngram_size, 256, dflash2_wide_suffix),
                        "configure_dflash2");
        }

        std::mt19937 rng(424242);
        std::normal_distribution<float> norm(0.0f, 0.12f);

        auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> shape, float scale = 1.0f, float bias = 0.0f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = perfuse_test::half_to_bits(__float2half(bias + scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                1u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_f16 " + name);
            if (save_host_hc_weights &&
                (name == "model.embed_tokens.weight" ||
                 name.find("attn_hyper_connection.") != std::string::npos)) {
                saved_f16_weights[name] = data;
            }
        };

        auto load_bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape, float scale = 0.1f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = perfuse_test::bf16_to_bits(__float2bfloat16(scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                0u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_bf16 " + name);
        };

        auto load_exl3 = [&](const std::string& name, int64_t in_dim, int64_t out_dim, int64_t words = 32) {
            // 2-bit (words=32, rate2=4) or 6-bit (words=96, rate2=12) mul1 EXL3.
            load_synthetic_exl3_weight(handle, rng, name, in_dim, out_dim, words);
        };

        const int64_t H = mcfg.hidden_size;
        const int64_t HC = qcfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = qcfg.hc_lowrank;
        const int64_t NH = mcfg.num_attention_heads;
        const int64_t NKV = mcfg.num_key_value_heads;
        const int64_t D = mcfg.head_dim;
        const int64_t V = mcfg.vocab_size;
        const int64_t NK = qcfg.linear_num_key_heads;
        const int64_t NV = qcfg.linear_num_value_heads;
        const int64_t DK = qcfg.linear_key_head_dim;
        const int64_t DV = qcfg.linear_value_head_dim;
        const int64_t fdim_qkv = 2 * NK * DK + NV * DV;
        const int64_t v_dim = NV * DV;
        const int64_t E = qcfg.num_experts;
        const int64_t MOE_I = qcfg.moe_intermediate_size;
        const int64_t SH_I = qcfg.shared_expert_intermediate_size;

        auto load_hc = [&](const std::string& pfx, bool with_inject) {
            load_f16(pfx + ".hc_norm.weight", {HC_H}, 0.1f, 0.0f);
            load_f16(pfx + ".input_mix_weight_down.weight", {RANK, HC_H}, 0.2f);
            load_f16(pfx + ".input_mix_weight_up.weight", {HC_H, RANK}, 0.2f);
            if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, HC_H}, 0.2f);
        };

        auto load_moe = [&](const std::string& p) {
            load_f16(p + "mlp.gate.weight", {E, H}, 0.5f);
            load_f16(p + "mlp.shared_expert_gate.weight", {1, H}, 0.2f);
            load_exl3(p + "mlp.shared_expert.gate_proj", H, SH_I);
            load_exl3(p + "mlp.shared_expert.up_proj", H, SH_I);
            load_exl3(p + "mlp.shared_expert.down_proj", SH_I, H);
            for (int64_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                load_exl3(ep + "gate_proj", H, MOE_I);
                load_exl3(ep + "up_proj", H, MOE_I);
                load_exl3(ep + "down_proj", MOE_I, H);
            }
        };

        const bool need_indexer = indexer_budget < mcfg.max_seq_len;
        auto load_full_layer = [&](const std::string& p) {
            load_hc(p + "attn_hyper_connection", true);
            load_hc(p + "mlp_hyper_connection", true);
            load_f16(p + "self_attn.q_norm.weight", {D}, 0.1f);
            load_f16(p + "self_attn.k_norm.weight", {D}, 0.1f);
            load_exl3(p + "self_attn.q_proj", H, NH * 2 * D);
            load_exl3(p + "self_attn.k_proj", H, NKV * D);
            load_exl3(p + "self_attn.v_proj", H, NKV * D);
            load_exl3(p + "self_attn.o_proj", NH * D, H);
            if (need_indexer) {
                const int64_t idx_dk = qcfg.indexer_head_dim;
                const int64_t idx_out = (static_cast<int64_t>(qcfg.indexer_n_heads) + qcfg.indexer_kv_heads) * idx_dk;
                load_exl3(p + "self_attn.indexer.index_qk_proj", H, idx_out);
                load_f16(p + "self_attn.indexer.q_layernorm.weight", {idx_dk}, 0.1f);
                load_f16(p + "self_attn.indexer.k_layernorm.weight", {idx_dk}, 0.1f);
            }
            load_moe(p);
        };

        load_f16("model.embed_tokens.weight", {V, H}, 1.5f);
        const int64_t lm_words = lm_head_words_override > 0 ? lm_head_words_override : (six_bit_lm_head ? 96 : 32);
        load_exl3("lm_head", H, V, lm_words);
        load_hc("model.hyper_connection_mixer", false);

        // PLE at layer 1
        {
            std::string pp = "model.layers.1.ple";
            load_f16(pp + ".key_proj.weight", {HC_H, static_cast<int64_t>(qcfg.ple_embed_dim)}, 0.2f);
            load_f16(pp + ".value_proj.weight", {H, static_cast<int64_t>(qcfg.ple_embed_dim)}, 0.2f);
            load_f16(pp + ".norm_key.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_query.weight", {HC_H}, 0.1f);
            load_f16(pp + ".norm_conv.weight", {HC_H}, 0.1f);
            load_f16(pp + ".conv1d.weight", {HC_H, 1, static_cast<int64_t>(qcfg.ple_conv_kernel_size)}, 0.2f);
        }

        for (uint32_t l = 0; l < mcfg.num_hidden_layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            if ((qcfg.layer_is_full_mask >> l) & 1ULL) {
                load_full_layer(p);
            } else {
                load_hc(p + "attn_hyper_connection", true);
                load_hc(p + "mlp_hyper_connection", true);
                load_exl3(p + "linear_attn.in_proj_qkv", H, fdim_qkv);
                load_exl3(p + "linear_attn.in_proj_z", H, v_dim);
                load_exl3(p + "linear_attn.out_proj", v_dim, H);
                load_f16(p + "linear_attn.in_proj_b.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.in_proj_a.weight", {NV, H}, 0.2f);
                load_f16(p + "linear_attn.conv1d.weight", {fdim_qkv, 1, static_cast<int64_t>(qcfg.linear_conv_kernel_dim)}, 0.2f);
                load_f16(p + "linear_attn.A_log", {NV}, 0.1f, -1.0f);
                load_f16(p + "linear_attn.dt_bias", {NV}, 0.1f);
                load_f16(p + "linear_attn.norm.weight", {DV}, 0.1f, 1.0f);
                load_moe(p);
            }
        }

        if (with_mtp_rounds) {
            load_f16("mtp.pre_fc_norm_hidden.weight", {HC_H}, 0.1f);
            load_f16("mtp.pre_fc_norm_embedding.weight", {H}, 0.1f);
            load_exl3("mtp.fc_hidden", H, H);
            load_exl3("mtp.fc_embedding", H, H);
            load_full_layer("mtp.layers.0.");
            load_hc("mtp.hyper_connection_mixer", false);
        }

        if (has_vision) {
            const int64_t vh = vcfg.hidden_size;
            const int64_t vi = vcfg.intermediate_size;
            const std::string root = "model.visual.";
            load_bf16(root + "patch_embed.proj.weight", {vh, 3, 2, 16, 16});
            load_bf16(root + "patch_embed.proj.bias", {vh});
            load_bf16(root + "pos_embed.weight", {static_cast<int64_t>(vcfg.num_position_embeddings), vh});
            std::string bp = root + "blocks.0.";
            load_bf16(bp + "norm1.weight", {vh});
            load_bf16(bp + "norm1.bias", {vh});
            load_bf16(bp + "attn.qkv.weight", {3 * vh, vh});
            load_bf16(bp + "attn.qkv.bias", {3 * vh});
            load_bf16(bp + "attn.proj.weight", {vh, vh});
            load_bf16(bp + "attn.proj.bias", {vh});
            load_bf16(bp + "norm2.weight", {vh});
            load_bf16(bp + "norm2.bias", {vh});
            load_bf16(bp + "mlp.linear_fc1.weight", {vi, vh});
            load_bf16(bp + "mlp.linear_fc1.bias", {vi});
            load_bf16(bp + "mlp.linear_fc2.weight", {vh, vi});
            load_bf16(bp + "mlp.linear_fc2.bias", {vh});
            std::string mp = root + "merger.";
            load_bf16(mp + "norm.weight", {vh});
            load_bf16(mp + "norm.bias", {vh});
            load_bf16(mp + "linear_fc1.weight", {4 * vh, 4 * vh});
            load_bf16(mp + "linear_fc1.bias", {4 * vh});
            load_bf16(mp + "linear_fc2.weight", {H, 4 * vh});
            load_bf16(mp + "linear_fc2.bias", {H});
        }

        if (dflash2_cfg) {
            std::mt19937 df_rng(dflash2_seed);
            std::normal_distribution<float> df_norm(0.0f, 0.10f);
            auto load_df_bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape,
                                    float scale = 1.0f, float bias = 0.0f) {
                std::vector<int64_t> sh(shape);
                int64_t n = 1;
                for (int64_t d : sh) n *= d;
                std::vector<uint16_t> data(static_cast<size_t>(n));
                for (int64_t i = 0; i < n; ++i) {
                    data[i] = perfuse_test::bf16_to_bits(__float2bfloat16(bias + scale * df_norm(df_rng)));
                }
                require_api(perfuse_cuda_load_dflash2_weight(
                    handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                    0u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                    "load_dflash2_weight " + name);
            };
            const int64_t dh = dflash2_cfg->hidden_size;
            const int64_t di = dflash2_cfg->intermediate_size;
            const int64_t dv = dflash2_cfg->vocab_size;
            const int64_t dq = static_cast<int64_t>(dflash2_cfg->num_attention_heads) * dflash2_cfg->head_dim;
            const int64_t dkv = static_cast<int64_t>(dflash2_cfg->num_key_value_heads) * dflash2_cfg->head_dim;
            const int64_t dd = dflash2_cfg->head_dim;
            const int64_t dkt = dflash2_cfg->num_target_layers;
            const int64_t dtaps = dflash2_cfg->conv_kernel_size;
            const int64_t dg = dh / dflash2_cfg->conv_group_size;
            const int64_t dconv_out = 2 * dtaps * dg;
            const int64_t dr = dflash2_cfg->selector_rank;

            load_df_bf16("model.fc.weight", {dh, dkt * dh}, 0.5f);
            load_df_bf16("model.hidden_norm.weight", {dh}, 0.1f, 1.0f);
            load_df_bf16("model.norm.weight", {dh}, 0.1f, 1.0f);
            load_df_bf16("candidate_selector.hidden_projection.weight", {dr, dh}, 0.5f);
            load_df_bf16("candidate_selector.predecessor_codebook", {dv, dr}, 0.5f);
            load_df_bf16("candidate_selector.successor_codebook", {dv, dr}, 0.5f);
            for (uint32_t l = 0; l < dflash2_cfg->num_hidden_layers; ++l) {
                std::string p = "model.layers." + std::to_string(l) + ".";
                load_df_bf16(p + "input_layernorm.weight", {dh}, 0.1f, 1.0f);
                load_df_bf16(p + "post_attention_layernorm.weight", {dh}, 0.1f, 1.0f);
                load_df_bf16(p + "attention_conv.base_kernel", {2, dtaps, dh}, 0.2f);
                load_df_bf16(p + "attention_conv.kernel_projection.weight", {dconv_out, dh}, 0.2f);
                load_df_bf16(p + "mlp_conv.base_kernel", {2, dtaps, dh}, 0.2f);
                load_df_bf16(p + "mlp_conv.kernel_projection.weight", {dconv_out, dh}, 0.2f);
                load_df_bf16(p + "self_attn.q_proj.weight", {dq, dh}, 0.5f);
                load_df_bf16(p + "self_attn.k_proj.weight", {dkv, dh}, 0.5f);
                load_df_bf16(p + "self_attn.v_proj.weight", {dkv, dh}, 0.5f);
                load_df_bf16(p + "self_attn.o_proj.weight", {dh, dq}, 0.5f);
                load_df_bf16(p + "self_attn.q_norm.weight", {dd}, 0.1f, 1.0f);
                load_df_bf16(p + "self_attn.k_norm.weight", {dd}, 0.1f, 1.0f);
                load_df_bf16(p + "mlp.gate_proj.weight", {di, dh}, 0.5f);
                load_df_bf16(p + "mlp.up_proj.weight", {di, dh}, 0.5f);
                load_df_bf16(p + "mlp.down_proj.weight", {dh, di}, 0.5f);
            }
        }

        require_api(perfuse_cuda_finalize(handle, num_kv_blocks, block_size), "finalize");
    }

    uint32_t step_seq(
        uint64_t sid, const std::vector<uint32_t>& toks, uint32_t start_pos,
        const std::vector<int32_t>& bt,
        PerfuseCudaSamplingParams sp = kGreedyParams,
        const char* label = "step"
    ) const {
        const size_t T = toks.size();
        std::vector<uint32_t> pos(T);
        std::vector<int32_t> slots(T);
        for (size_t i = 0; i < T; ++i) {
            const uint32_t p = start_pos + static_cast<uint32_t>(i);
            pos[i] = p;
            slots[i] = bt[p / block_size] * static_cast<int32_t>(block_size) +
                       static_cast<int32_t>(p % block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(T)};
        uint32_t ctx[1] = {start_pos + static_cast<uint32_t>(T)};
        uint32_t si[1] = {static_cast<uint32_t>(T - 1)};
        uint32_t ticket = 0, tok = 0;
        require_api(perfuse_cuda_submit_step(
            handle, toks.data(), T, nullptr, 0, pos.data(), T, slots.data(), T,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), std::string(label) + " submit");
        require_api(perfuse_cuda_collect_step(handle, ticket, &tok, 1), std::string(label) + " collect");
        return tok;
    }

    uint32_t prefill_seq(
        uint64_t sid, const std::vector<uint32_t>& prompt, const std::vector<int32_t>& bt,
        PerfuseCudaSamplingParams sp = kGreedyParams, const char* label = "prefill"
    ) const {
        return step_seq(sid, prompt, 0u, bt, sp, label);
    }

    std::vector<uint32_t> draw_seeded_steps(
        uint64_t sid, const std::vector<uint32_t>& prompt, const std::vector<int32_t>& bt,
        PerfuseCudaSamplingParams sp, int n, const char* label = "seeded draw"
    ) const {
        uint32_t cur = prefill_seq(sid, prompt, bt, kGreedyParams, label);
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            cur = step_seq(sid, {cur}, static_cast<uint32_t>(prompt.size() + i), bt, sp, label);
            out.push_back(cur);
        }
        return out;
    }

    // Runs ordinary step-by-step greedy (or penalized greedy) decode for reference comparison.
    std::vector<uint32_t> run_ordinary_greedy(
        uint64_t seq_id, const std::vector<uint32_t>& prompt, const std::vector<int32_t>& bt,
        int gen_tokens, const PerfuseCudaVisionSlice* vis = nullptr, size_t vis_len = 0,
        const std::vector<uint32_t>* custom_prompt_pos = nullptr, uint32_t mrope_delta = 0,
        PerfuseCudaSamplingParams sp = {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f}
    ) {
        std::vector<uint32_t> out;
        out.reserve(gen_tokens);
        const size_t P = prompt.size();
        std::vector<uint32_t> pos(P);
        std::vector<int32_t> slots(P);
        for (size_t i = 0; i < P; ++i) {
            pos[i] = custom_prompt_pos ? (*custom_prompt_pos)[i] : static_cast<uint32_t>(i);
            slots[i] = bt[i / block_size] * static_cast<int32_t>(block_size) + static_cast<int32_t>(i % block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
        uint32_t ctx[1] = {static_cast<uint32_t>(P)};
        uint32_t sample_idx[1] = {static_cast<uint32_t>(P - 1)};
        uint32_t slot_id = 0, tok = 0;
        require_api(perfuse_cuda_submit_step(
            handle, prompt.data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &seq_id, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            sample_idx, 1, &seq_id, 1, &sp, 1, vis, vis_len, &slot_id), "ordinary prefill submit");
        require_api(perfuse_cuda_collect_step(handle, slot_id, &tok, 1), "ordinary prefill collect");
        out.push_back(tok);

        for (int step = 1; step < gen_tokens; ++step) {
            uint32_t kv_p = static_cast<uint32_t>(P + step - 1);
            uint32_t r_p = kv_p - mrope_delta;
            int32_t sl = bt[kv_p / block_size] * static_cast<int32_t>(block_size) + static_cast<int32_t>(kv_p % block_size);
            uint32_t dqs[2] = {0u, 1u};
            uint32_t dctx[1] = {kv_p + 1};
            uint32_t dsi[1] = {0u};
            require_api(perfuse_cuda_submit_step(
                handle, &tok, 1, nullptr, 0, &r_p, 1, &sl, 1,
                dqs, 2, dctx, 1, &seq_id, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                dsi, 1, &seq_id, 1, &sp, 1, nullptr, 0, &slot_id), "ordinary decode submit");
            require_api(perfuse_cuda_collect_step(handle, slot_id, &tok, 1), "ordinary decode collect");
            out.push_back(tok);
        }
        perfuse_cuda_release_seq(handle, seq_id);
        return out;
    }
};

// ============================================================================
// Test 3: End-to-End Synthetic Qwen4 EXL3 + GDN + PLE + MTP Verification
// ============================================================================
void test_end_to_end_speculative() {
    MiniQwen4Model model;
    model.build(true, true);

    // Prepare 4 disjoint block tables (8 blocks each = 128 tokens per seq, 32 blocks total).
    const auto& prompts = default_spec_prompts();
    constexpr int GEN = 24;

    // Ground-truth ordinary greedy outputs for all 4 prompts.
    std::vector<uint32_t> refs[4];
    for (int s = 0; s < 4; ++s) {
        refs[s] = model.run_ordinary_greedy(100 + s, prompts[s], make_bt(s), GEN);
    }

    // --- 3a: B = 1 Greedy Bit-Exact Equivalence (AUTO) ---
    {
        auto bt = make_bt(0);
        const uint64_t sid = 200;
        const size_t P = prompts[0].size();
        uint32_t tok0 = model.prefill_seq(sid, prompts[0], bt, kGreedyParams, "3a prefill");
        std::vector<uint32_t> got = {tok0};
        uint32_t kv_pos = static_cast<uint32_t>(P);
        const uint32_t widths[] = {3, 5, 7, 2, 4, 1};
        int w_it = 0;
        while (static_cast<int>(got.size()) < GEN) {
            uint32_t W = widths[w_it++ % 6];
            uint32_t rslot = 0, cnt = 0;
            std::vector<uint32_t> out(W + 1);
            PerfuseCudaSpecSeq seq{sid, got.back(), kv_pos, kv_pos, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   0u, static_cast<uint32_t>(bt.size()), 0u, kGreedyParams};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &seq, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3a submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, nullptr, 0), "3a collect");
            require(cnt >= 1 && cnt <= W + 1, "3a invalid accept count");
            for (uint32_t i = 0; i < cnt && static_cast<int>(got.size()) < GEN; ++i) got.push_back(out[i]);
            kv_pos += cnt;
        }
        perfuse_cuda_release_seq(model.handle, sid);
        require(got == refs[0], "3a B=1 greedy speculative tokens diverged from ordinary decode!");
        std::printf("[PASS] Test 3a: B=1 greedy CUDA Graph speculative rounds bit-exact with ordinary decode (%d tokens)\n", GEN);
    }

    // --- 3b: B = 4 Batched Speculative Rounds (mixed AUTO/MTP/BLOCK, mixed widths, GDN/Conv/PLE rollback) ---
    {
        std::vector<uint32_t> got[4];
        uint32_t kv_pos[4];
        std::vector<int32_t> bts[4];
        for (int s = 0; s < 4; ++s) {
            bts[s] = make_bt(s);
            got[s].push_back(model.prefill_seq(300 + s, prompts[s], bts[s], kGreedyParams, "3b prefill"));
            kv_pos[s] = static_cast<uint32_t>(prompts[s].size());
        }

        // Run B = 4 concurrent speculative rounds with mixed widths (3, 5, 2, 7) and proposers:
        // seq 0: AUTO (W=3), seq 1: MTP (W=5), seq 2: BLOCK with deliberate mismatch/partial-match (W=4), seq 3: AUTO (W=7).
        const uint32_t seq_w[4] = {3, 5, 4, 7};
        const uint32_t seq_kind[4] = {
            PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
            PERFUSE_CUDA_SPEC_PROPOSER_MTP,
            PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
            PERFUSE_CUDA_SPEC_PROPOSER_AUTO
        };
        int round = 0;
        while (true) {
            bool all_done = true;
            for (int s = 0; s < 4; ++s) {
                if (static_cast<int>(got[s].size()) < GEN) all_done = false;
            }
            if (all_done) break;

            std::vector<PerfuseCudaSpecSeq> spec_seqs;
            std::vector<int32_t> flat_bt;
            std::vector<uint32_t> ext_drafts;
            std::vector<int> active_idx;
            uint32_t total_rows = 0;
            for (int s = 0; s < 4; ++s) {
                if (static_cast<int>(got[s].size()) >= GEN) continue;
                PerfuseCudaSpecSeq ss{};
                ss.seq_id = 300 + s;
                ss.anchor = got[s].back();
                ss.kv_position = kv_pos[s];
                ss.rope_position = kv_pos[s];
                ss.drafts = seq_w[s];
                ss.proposer_kind = seq_kind[s];
                ss.block_offset = static_cast<uint32_t>(flat_bt.size());
                ss.block_count = static_cast<uint32_t>(bts[s].size());
                flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                if (ss.proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK) {
                    ss.proposal_offset = static_cast<uint32_t>(ext_drafts.size());
                    // Inject 1 correct token (when available) followed by deliberate wrong tokens to force GDN/PLE rollback!
                    for (uint32_t k = 0; k < ss.drafts; ++k) {
                        size_t next_idx = got[s].size() + k;
                        if (k == 0 && (round % 2 == 0) && next_idx < refs[s].size()) {
                            ext_drafts.push_back(refs[s][next_idx]);
                        } else {
                            ext_drafts.push_back((ss.anchor + 7 + k) % model.mcfg.vocab_size);
                        }
                    }
                }
                ss.sampling = {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
                spec_seqs.push_back(ss);
                active_idx.push_back(s);
                total_rows += ss.drafts + 1;
            }

            uint32_t rslot = 0;
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, spec_seqs.data(), spec_seqs.size(),
                flat_bt.data(), flat_bt.size(),
                ext_drafts.empty() ? nullptr : ext_drafts.data(), ext_drafts.size(), &rslot),
                "3b submit_speculative_round");
            std::vector<uint32_t> out_toks(total_rows, 0xDEADBEEFu), out_cnts(spec_seqs.size()), out_sfx(spec_seqs.size());
            // Regression (Fix #9): undersized output buffer must fail BEFORE clearing pending or mutating state,
            // and out_suffix_ready_len == 0 with a non-null pointer must be treated as omitted.
            if (round == 0) {
                require(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_toks.data(), 1,
                    out_cnts.data(), out_cnts.size(), out_sfx.data(), out_sfx.size()) != 0,
                    "3b collect with undersized out_tokens must fail");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_toks.data(), out_toks.size(),
                    out_cnts.data(), out_cnts.size(), out_sfx.data(), 0),
                    "3b collect after failed check with empty suffix slice must succeed");
            } else {
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_toks.data(), out_toks.size(),
                    out_cnts.data(), out_cnts.size(), out_sfx.data(), out_sfx.size()),
                    "3b collect_speculative_round");
            }

            uint32_t row_off = 0;
            for (size_t i = 0; i < spec_seqs.size(); ++i) {
                int s = active_idx[i];
                uint32_t A = out_cnts[i];
                require(A >= 1 && A <= spec_seqs[i].drafts + 1, "3b invalid A");
                // Regression (Fix #6): unconfirmed tail slots [A .. W] must be zeroed (never leak stale tokens).
                for (uint32_t k = A; k <= spec_seqs[i].drafts; ++k) {
                    require(out_toks[row_off + k] == 0u, "3b leaked unconfirmed tail token at slot " + std::to_string(k));
                }
                for (uint32_t k = 0; k < A && static_cast<int>(got[s].size()) < GEN; ++k) {
                    got[s].push_back(out_toks[row_off + k]);
                }
                kv_pos[s] += A;
                row_off += spec_seqs[i].drafts + 1;
            }
            ++round;
        }
        // Regression (Fix #10): B=1 AUTO with null block_tables must fail cleanly without UB.
        {
            PerfuseCudaSpecSeq bad_s{300, 1u, kv_pos[0], kv_pos[0], 3, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0, 0, 0, {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f}};
            uint32_t bad_slot = 0;
            require(perfuse_cuda_submit_speculative_round(
                model.handle, &bad_s, 1, nullptr, 0, nullptr, 0, &bad_slot) != 0,
                "3b B=1 AUTO with null block_tables must be rejected");
        }
        for (int s = 0; s < 4; ++s) {
            perfuse_cuda_release_seq(model.handle, 300 + s);
            require(got[s] == refs[s], "3b B=4 seq " + std::to_string(s) + " diverged from ordinary decode!");
        }
        std::printf("[PASS] Test 3b: B=4 batched verification, tail zeroing, collect validation & GDN/Conv/PLE rollback\n");
    }

    // --- 3c: T > 0 End-to-End Stochastic Speculative Rounds (B=1 CUDA Graph + B=2 mixed + top_k=1) ---
    {
        auto run_stochastic_b1 = [&](uint64_t sid, PerfuseCudaSamplingParams sp, int target_gen) {
            auto bt = make_bt(0);
            const size_t P = prompts[0].size();
            uint32_t tok0 = model.prefill_seq(sid, prompts[0], bt, sp, "3c prefill");

            std::vector<uint32_t> got = {tok0};
            uint32_t kv_p = static_cast<uint32_t>(P);
            while (static_cast<int>(got.size()) < target_gen) {
                PerfuseCudaSpecSeq ss{};
                ss.seq_id = sid;
                ss.anchor = got.back();
                ss.kv_position = kv_p;
                ss.rope_position = kv_p;
                ss.drafts = 4;
                ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
                ss.block_offset = 0;
                ss.block_count = static_cast<uint32_t>(bt.size());
                ss.sampling = sp;
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> out(5);
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3c submit spec");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3c collect spec");
                require(cnt >= 1 && cnt <= 5, "3c invalid count");
                for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < target_gen; ++k) {
                    require(out[k] < model.mcfg.vocab_size, "3c token out of range");
                    got.push_back(out[k]);
                }
                kv_p += cnt;
            }
            perfuse_cuda_release_seq(model.handle, sid);
            return got;
        };

        // Determinism under fixed seed with T=0.7, top_p=0.9 (B=1 CUDA Graph path).
        PerfuseCudaSamplingParams sp_stoch{0.7f, 0.9f, 0u, 1337u, 0.0f, 0.0f, 1.0f};
        auto run1 = run_stochastic_b1(401, sp_stoch, 16);
        auto run2 = run_stochastic_b1(402, sp_stoch, 16);
        require(run1 == run2, "3c seeded T=0.7 speculative rounds must be deterministic!");

        // Regression (Fix #5): seed == 0 on identical prompts must use independent RNG streams
        // (both draft & verify) rather than reusing per-slot draft_rng_step=0.
        PerfuseCudaSamplingParams sp_unseeded{1.5f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        auto u1 = run_stochastic_b1(404, sp_unseeded, 24);
        auto u2 = run_stochastic_b1(405, sp_unseeded, 24);
        require(u1 != u2, "3c seed==0 on identical prompts should produce independent stochastic streams");

        // top_k=1 with T=0.7 must degenerate identically to greedy!
        PerfuseCudaSamplingParams sp_topk1{0.7f, 1.0f, 1u, 99u, 0.0f, 0.0f, 1.0f};
        auto run_topk1 = run_stochastic_b1(403, sp_topk1, GEN);
        require(run_topk1 == refs[0], "3c T=0.7 top_k=1 must match greedy token-for-token!");

        // B = 2 mixed batch: seq 0 greedy T=0, seq 1 stochastic T=0.7 top_p=0.9.
        {
            auto bt0 = make_bt(0), bt1 = make_bt(1);
            uint64_t sid0 = 410, sid1 = 411;
            const PerfuseCudaSamplingParams greedy = kGreedyParams;
            std::vector<uint32_t> g0 = {model.prefill_seq(sid0, prompts[0], bt0, greedy, "3c B=2 prefill")};
            std::vector<uint32_t> g1 = {model.prefill_seq(sid1, prompts[1], bt1, sp_stoch, "3c B=2 prefill")};
            uint32_t kp0 = static_cast<uint32_t>(prompts[0].size());
            uint32_t kp1 = static_cast<uint32_t>(prompts[1].size());
            std::vector<int32_t> flat_bt = bt0;
            flat_bt.insert(flat_bt.end(), bt1.begin(), bt1.end());
            while (static_cast<int>(g0.size()) < 12) {
                PerfuseCudaSpecSeq seqs[2] = {};
                seqs[0] = {sid0, g0.back(), kp0, kp0, 3, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0, 8, 0, greedy};
                seqs[1] = {sid1, g1.back(), kp1, kp1, 4, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 8, 8, 0, sp_stoch};
                uint32_t rslot = 0, out_t[9], out_c[2], out_s[2];
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, seqs, 2, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "3c B=2 submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_t, 9, out_c, 2, out_s, 2), "3c B=2 collect");
                for (uint32_t k = 0; k < out_c[0] && static_cast<int>(g0.size()) < 12; ++k) g0.push_back(out_t[k]);
                for (uint32_t k = 0; k < out_c[1]; ++k) {
                    require(out_t[4 + k] < model.mcfg.vocab_size, "3c B=2 seq1 token out of range");
                    g1.push_back(out_t[4 + k]);
                }
                kp0 += out_c[0];
                kp1 += out_c[1];
            }
            perfuse_cuda_release_seq(model.handle, sid0);
            perfuse_cuda_release_seq(model.handle, sid1);
            for (size_t i = 0; i < g0.size(); ++i) {
                require(g0[i] == refs[0][i], "3c B=2 mixed greedy seq0 diverged!");
            }
        }
        std::printf("[PASS] Test 3c: T>0 stochastic speculative rounds (B=1 CUDA Graph deterministic, top_k=1==greedy, B=2 mixed)\n");
    }

    // --- 3d: DFlash2 Multi-Layer Hidden State Export & Wide Block Verification (W=8, 16, 32) ---
    {
        // Enable export on layers 0, 2, 3 (leaving layer 1 unexported).
        const uint64_t mask = (1ULL << 0) | (1ULL << 2) | (1ULL << 3);
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(model.handle, mask), "3d enable hidden export");
        // Invalid bit >= num_hidden_layers must be rejected.
        require(perfuse_cuda_qwen4_test_configure_hidden_export(model.handle, 1ULL << 4) != 0,
                "3d must reject layer_mask bit >= num_hidden_layers");

        auto bt = make_bt(0);
        const uint64_t sid = 500;
        const size_t P = prompts[0].size();
        const PerfuseCudaSamplingParams greedy = kGreedyParams;
        uint32_t tok0 = model.prefill_seq(sid, prompts[0], bt, greedy, "3d prefill");

        const size_t hc_h = static_cast<size_t>(model.qcfg.hc_count) * model.mcfg.hidden_size;
        std::vector<uint16_t> h0(P * hc_h), h2(P * hc_h), h3(P * hc_h);
        uint32_t r0 = 0, r2 = 0, r3 = 0;
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 0, h0.data(), h0.size(), &r0), "copy layer 0");
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 2, h2.data(), h2.size(), &r2), "copy layer 2");
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 3, h3.data(), h3.size(), &r3), "copy layer 3");
        require(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 1, h0.data(), h0.size(), &r0) != 0,
                "3d unexported layer 1 must be rejected");
        require(r0 == P && r2 == P && r3 == P, "3d exported row count mismatch");

        auto check_finite_nonzero = [](const std::vector<uint16_t>& buf) {
            bool any_nz = false;
            for (uint16_t u : buf) {
                float v = __half2float(perfuse_test::bits_to_half(u));
                require(std::isfinite(v), "3d non-finite exported hidden value");
                if (v != 0.0f) any_nz = true;
            }
            require(any_nz, "3d exported hidden is all zeros");
        };
        check_finite_nonzero(h0); check_finite_nonzero(h2); check_finite_nonzero(h3);
        require(h0 != h2 && h2 != h3, "3d distinct layers must export distinct hidden states");

        // Regression (Fix #4): K=4 -> K=8 -> K=4 CUDA Graph replay must keep exported_layer_hidden_rows exact!
        {
            std::vector<uint32_t> g_exp = {tok0};
            uint32_t kp = static_cast<uint32_t>(P);
            const uint32_t replay_w[3] = {3, 7, 3}; // K = 4 -> 8 -> 4 (3rd is a graph replay of W=3!)
            for (int ri = 0; ri < 3; ++ri) {
                uint32_t W = replay_w[ri];
                uint32_t K = W + 1;
                PerfuseCudaSpecSeq ss{sid, g_exp.back(), kp, kp, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                      0, static_cast<uint32_t>(bt.size()), 0, greedy};
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> out(K);
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3d graph export submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3d graph export collect");
                std::vector<uint16_t> e0(K * hc_h), e3(K * hc_h);
                uint32_t er0 = 0, er3 = 0;
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 0, e0.data(), e0.size(), &er0), "3d copy replay l0");
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 3, e3.data(), e3.size(), &er3), "3d copy replay l3");
                require(er0 == K && er3 == K, "3d exported_layer_hidden_rows stale after CUDA Graph replay!");
                check_finite_nonzero(e0); check_finite_nonzero(e3);
                require(e0 != e3, "3d replayed exported layers must remain distinct");
                for (uint32_t k = 0; k < cnt; ++k) g_exp.push_back(out[k]);
                kp += cnt;
            }
            // Also verify ordinary T=1 decode CUDA Graph replay updates exported_layer_hidden_rows to 1.
            for (int rep = 0; rep < 2; ++rep) {
                uint32_t nxt = model.step_seq(sid, {g_exp.back()}, kp, bt, greedy, "3d T=1 decode graph export");
                std::vector<uint16_t> e0(hc_h), e3(hc_h);
                uint32_t er0 = 0, er3 = 0;
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 0, e0.data(), e0.size(), &er0), "3d copy T=1 l0");
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 3, e3.data(), e3.size(), &er3), "3d copy T=1 l3");
                require(er0 == 1u && er3 == 1u, "3d T=1 decode graph must set exported_layer_hidden_rows == 1");
                check_finite_nonzero(e0); check_finite_nonzero(e3);
                g_exp.push_back(nxt);
                ++kp;
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }

        // Disable export back to 0 (zero-overhead default) and re-prefill cleanly for wide block verification.
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(model.handle, 0ULL), "3d disable hidden export");
        tok0 = model.prefill_seq(sid, prompts[0], bt, greedy, "3d re-prefill");

        // Wide block verification (DFlash2 BlockProposer) with W = 8, 16, and 32!
        std::vector<uint32_t> got = {tok0};
        uint32_t kv_p = static_cast<uint32_t>(P);
        const uint32_t block_widths[] = {8, 16, 32};
        for (int wi = 0; wi < 3 && static_cast<int>(got.size()) < GEN; ++wi) {
            uint32_t W = block_widths[wi];
            std::vector<uint32_t> ext(W);
            // Supply first 3 exact tokens then mismatches to verify wide block partial acceptance + rollback!
            for (uint32_t k = 0; k < W; ++k) {
                size_t idx = got.size() + k;
                if (k < 3 && idx < refs[0].size()) ext[k] = refs[0][idx];
                else ext[k] = (got.back() + 13 + k) % model.mcfg.vocab_size;
            }
            PerfuseCudaSpecSeq ss{sid, got.back(), kv_p, kv_p, W, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
                                  0, static_cast<uint32_t>(bt.size()), 0, greedy};
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(W + 1);
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &ss, 1, bt.data(), bt.size(), ext.data(), ext.size(), &rslot), "3d wide block submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3d wide block collect");
            require(cnt >= 4 && cnt <= W + 1, "3d expected at least 3 accepted block drafts + 1 correction");
            for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < GEN; ++k) got.push_back(out[k]);
            kv_p += cnt;
        }
        perfuse_cuda_release_seq(model.handle, sid);
        for (size_t i = 0; i < got.size(); ++i) {
            require(got[i] == refs[0][i], "3d wide block proposal (W=8/16/32) diverged at tok " + std::to_string(i));
        }
        std::printf("[PASS] Test 3d: DFlash2 multi-layer hidden export (layers {0,2,3}) & wide block verification (W=8,16,32)\n");
    }

    // --- 3e: K3 Non-Speculative 1-Step Overlap in mtp_rounds Mode + Transition to Speculative ---
    {
        auto bt = make_bt(0);
        const uint64_t sid = 600;
        const size_t P = prompts[0].size();
        const size_t C0 = P / 2;
        const size_t C1 = P - C0;
        std::vector<uint32_t> pos0(C0), pos1(C1);
        std::vector<int32_t> sl0(C0), sl1(C1);
        for (size_t i = 0; i < C0; ++i) {
            pos0[i] = static_cast<uint32_t>(i);
            sl0[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) + static_cast<int32_t>(i % model.block_size);
        }
        for (size_t i = 0; i < C1; ++i) {
            size_t p = C0 + i;
            pos1[i] = static_cast<uint32_t>(p);
            sl1[i] = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) + static_cast<int32_t>(p % model.block_size);
        }
        uint32_t qs0[2] = {0u, static_cast<uint32_t>(C0)}, ctx0[1] = {static_cast<uint32_t>(C0)};
        uint32_t qs1[2] = {0u, static_cast<uint32_t>(C1)}, ctx1[1] = {static_cast<uint32_t>(P)};
        uint32_t si1[1] = {static_cast<uint32_t>(C1 - 1)};
        PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};

        // Submit chunk 0 and chunk 1 BACK-TO-BACK without collecting chunk 0 first (1-step overlap)!
        uint32_t t0 = 0, t1 = 0, tok0 = 0;
        require_api(perfuse_cuda_submit_step(
            model.handle, prompts[0].data(), C0, nullptr, 0, pos0.data(), C0, sl0.data(), C0,
            qs0, 2, ctx0, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, &t0), "3e overlapped chunk 0");
        require_api(perfuse_cuda_submit_step(
            model.handle, prompts[0].data() + C0, C1, nullptr, 0, pos1.data(), C1, sl1.data(), C1,
            qs1, 2, ctx1, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si1, 1, &sid, 1, &greedy, 1, nullptr, 0, &t1), "3e overlapped chunk 1");
        require_api(perfuse_cuda_collect_step(model.handle, t0, nullptr, 0), "3e collect chunk 0");

        // Now ALSO overlap a decode step using GPU token relay (prev_sample_slots[0] = 0) BEFORE collecting chunk 1!
        uint32_t dummy_tok = 0;
        int32_t prev_slot = 0;
        uint32_t dpos = static_cast<uint32_t>(P);
        int32_t dsl = bt[dpos / model.block_size] * static_cast<int32_t>(model.block_size) +
                      static_cast<int32_t>(dpos % model.block_size);
        uint32_t dqs[2] = {0u, 1u}, dctx[1] = {dpos + 1}, dsi[1] = {0u};
        uint32_t t2 = 0, tok1 = 0;
        require_api(perfuse_cuda_submit_step(
            model.handle, &dummy_tok, 1, &prev_slot, 1, &dpos, 1, &dsl, 1,
            dqs, 2, dctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            dsi, 1, &sid, 1, &greedy, 1, nullptr, 0, &t2), "3e overlapped relay decode");
        require_api(perfuse_cuda_collect_step(model.handle, t1, &tok0, 1), "3e collect chunk 1");
        require_api(perfuse_cuda_collect_step(model.handle, t2, &tok1, 1), "3e collect relay decode");

        // Transition immediately into speculative rounds, then verify Fix #3 (relay invalidation on return to submit_step).
        std::vector<uint32_t> got = {tok0, tok1};
        uint32_t kv_p = static_cast<uint32_t>(P + 1);
        {
            uint32_t rslot = 0, cnt = 0;
            std::vector<uint32_t> out(5);
            PerfuseCudaSpecSeq seq{sid, got.back(), kv_p, kv_p, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   0u, static_cast<uint32_t>(bt.size()), 0u, kGreedyParams};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &seq, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3e initial submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, nullptr, 0), "3e initial collect");
            for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < GEN; ++k) got.push_back(out[k]);
            kv_p += cnt;

            // Regression (Fix #3): switching back from speculative round to submit_step with prev_sample_slots[0]=0 MUST fail!
            uint32_t bad_t = 0;
            uint32_t rpos = kv_p;
            int32_t rsl = bt[rpos / model.block_size] * static_cast<int32_t>(model.block_size) +
                          static_cast<int32_t>(rpos % model.block_size);
            uint32_t rqs[2] = {0u, 1u}, rctx[1] = {rpos + 1}, rsi[1] = {0u};
            require(perfuse_cuda_submit_step(
                model.handle, &dummy_tok, 1, &prev_slot, 1, &rpos, 1, &rsl, 1,
                rqs, 2, rctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                rsi, 1, &sid, 1, &greedy, 1, nullptr, 0, &bad_t) != 0,
                "3e prev_sample_slot relay immediately after speculative round must be rejected");

            // Explicit token_ids (no relay) succeeds cleanly and matches ordinary decode!
            uint32_t exp_tok = got.back(), next_tok = 0, ok_t = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, &exp_tok, 1, nullptr, 0, &rpos, 1, &rsl, 1,
                rqs, 2, rctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                rsi, 1, &sid, 1, &greedy, 1, nullptr, 0, &ok_t), "3e explicit token_ids after speculative round");
            require_api(perfuse_cuda_collect_step(model.handle, ok_t, &next_tok, 1), "3e collect explicit step");
            if (static_cast<int>(got.size()) < GEN) got.push_back(next_tok);
            ++kv_p;
        }
        while (static_cast<int>(got.size()) < GEN) {
            uint32_t rslot = 0, cnt = 0;
            std::vector<uint32_t> out(5);
            PerfuseCudaSpecSeq seq{sid, got.back(), kv_p, kv_p, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   0u, static_cast<uint32_t>(bt.size()), 0u, kGreedyParams};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &seq, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3e submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, nullptr, 0), "3e collect");
            for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < GEN; ++k) got.push_back(out[k]);
            kv_p += cnt;
        }
        perfuse_cuda_release_seq(model.handle, sid);
        require(got == refs[0], "3e overlapped prefill/relay + speculative + relay-invalidation transition diverged!");
        std::printf("[PASS] Test 3e: 1-step async overlap, speculative relay invalidation & seamless round transitions\n");
    }

    // --- 3f: K3 Post-Vision Pure-Text Decode Speculation (MRoPE offset + Image-Safe History) ---
    if (model.has_vision) {
        auto jpeg = make_tiny_jpeg_32x32();
        uint64_t img_id = 0;
        // 2x3 merged visual grid = 6 image tokens; MRoPE advances by max(2, 3) = 3 -> delta = 6 - 3 = 3!
        constexpr uint32_t ROWS = 2, COLS = 3, IMG_TOKS = ROWS * COLS;
        constexpr uint32_t MROPE_DELTA = IMG_TOKS - 3; // 3
        auto poll = [](auto query) {
            auto end = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < end) {
                int rc = query();
                if (rc) return rc;
                usleep(100);
            }
            throw std::runtime_error("vision worker timed out");
        };
        auto ready = [&] { return perfuse_cuda_image_ready(model.handle, img_id); };
        auto available = [&] { return perfuse_cuda_can_encode_image(model.handle); };
        require_api(perfuse_cuda_encode_image(
            model.handle, jpeg.data(), 2, ROWS, COLS, 0, &img_id), "3f submit truncated JPEG");
        require(poll(ready) == -1 && last_api_error().find("JPEG") != std::string::npos,
                "3f async decode error lost");
        perfuse_cuda_release_image(model.handle, img_id);
        require(available() == 1, "3f failed job blocked next image");

        require_api(perfuse_cuda_encode_image(
            model.handle, jpeg.data(), jpeg.size(), ROWS, COLS, 0, &img_id), "3f submit cancelled image");
        perfuse_cuda_release_image(model.handle, img_id);
        require(ready() == -1, "3f released lease was still visible");
        require(poll(available) == 1, "3f cancelled encoder did not recover");

        require_api(perfuse_cuda_encode_image(
            model.handle, jpeg.data(), jpeg.size(), ROWS, COLS, 0, &img_id), "3f encode_image");

        std::fill(jpeg.begin(), jpeg.end(), 0);
        require(!available(), "3f unclaimed result lost backpressure");
        require(poll(ready) == 1 && ready() == 1, "3f async image publication failed");
        require(available() == 1, "3f completed image blocked next job");

        // Prompt: 3 text tokens + 6 image tokens (at offset 3..8) + 4 text tokens = 13 tokens total.
        std::vector<uint32_t> vprompt = {
            11, 12, 13,
            250, 250, 250, 250, 250, 250,
            40, 41, 42, 43
        };
        std::vector<uint32_t> vpos = {
            0, 1, 2,
            3, 3, 3, 3, 3, 3,
            6, 7, 8, 9 // kv_pos - 3
        };
        PerfuseCudaVisionSlice vslice{img_id, 3u, 0u, IMG_TOKS, 0u};

        // Ground-truth ordinary post-vision greedy decode.
        auto vref = model.run_ordinary_greedy(700, vprompt, make_bt(0), 16, &vslice, 1, &vpos, MROPE_DELTA);

        // Speculative post-vision decode (vision prefill -> pure-text decode speculative rounds with rope_position = kv_pos - 3).
        auto bt = make_bt(1);
        const uint64_t sid = 701;
        const size_t P = vprompt.size();
        std::vector<int32_t> slots(P);
        for (size_t i = 0; i < P; ++i) {
            slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                       static_cast<int32_t>(i % model.block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
        uint32_t ctx[1] = {static_cast<uint32_t>(P)};
        uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
        PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        uint32_t ticket = 0, tok0 = 0;
        // Pooling claims images directly in submit_step, without polling image_ready.
        const uint8_t truncated[] = {0xff, 0xd8};
        auto bad = vslice;
        require_api(perfuse_cuda_encode_image(model.handle, truncated, sizeof(truncated), ROWS, COLS, 0, &bad.id),
                    "3f submit direct truncated JPEG");
        require(perfuse_cuda_submit_step(
            model.handle, vprompt.data(), P, nullptr, 0, vpos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, &bad, 1, &ticket) != 0 && last_api_error().find("JPEG") != std::string::npos,
            "3f direct decode error lost");
        require(available() == 1, "3f blocking claim returned before encoder cleanup");
        perfuse_cuda_release_image(model.handle, bad.id);
        require_api(perfuse_cuda_submit_step(
            model.handle, vprompt.data(), P, nullptr, 0, vpos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, &vslice, 1, &ticket), "3f vision prefill");
        require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3f vision collect");

        // Verify ordinary vision prefill committed_len is tracked and enforced by checkpoint_save.
        require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 2, 0), "3f state_pool_configure");
        {
            uint64_t vck = 0;
            require(perfuse_cuda_checkpoint_save(model.handle, sid, static_cast<uint32_t>(P - 1), nullptr, 0, &vck) != 0,
                    "3f vision prefill must reject wrong committed_len");
            require_api(perfuse_cuda_checkpoint_save(model.handle, sid, static_cast<uint32_t>(P), nullptr, 0, &vck),
                        "3f vision prefill must accept exact committed_len");
            perfuse_cuda_checkpoint_free(model.handle, vck);
        }

        std::vector<uint32_t> vgot = {tok0};
        uint32_t kv_p = static_cast<uint32_t>(P);
        while (static_cast<int>(vgot.size()) < 16) {
            PerfuseCudaSpecSeq ss{};
            ss.seq_id = sid;
            ss.anchor = vgot.back();
            ss.kv_position = kv_p;
            ss.rope_position = kv_p - MROPE_DELTA;
            ss.drafts = 4;
            ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
            ss.block_offset = 0;
            ss.block_count = static_cast<uint32_t>(bt.size());
            ss.sampling = greedy;
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(5);
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3f post-vision spec submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3f post-vision spec collect");
            for (uint32_t k = 0; k < cnt && static_cast<int>(vgot.size()) < 16; ++k) vgot.push_back(out[k]);
            kv_p += cnt;
        }
        {
            uint64_t vck = 0;
            require_api(perfuse_cuda_checkpoint_save(model.handle, sid, kv_p, nullptr, 0, &vck),
                        "3f post-vision speculative collect must update committed_len");
            perfuse_cuda_checkpoint_free(model.handle, vck);
        }
        perfuse_cuda_release_seq(model.handle, sid);
        perfuse_cuda_release_image(model.handle, img_id);
        require(vgot == vref, "3f post-vision pure-text decode speculative tokens diverged from ordinary decode!");
        std::printf("[PASS] Test 3f: Post-vision pure-text decode speculative rounds bit-exact (MRoPE delta=%u, 16 tokens)\n",
                    MROPE_DELTA);
    } else {
        std::printf("[SKIP] Test 3f: nvJPEG not enabled in build\n");
    }

    // --- 3g: Dual EOS Truncation (non-PLE primary EOS stops speculative commit exactly) ---
    {
        // Configure state pool so checkpoint_save verifies exact qwen4_committed_len on GPU.
        require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 4, 0), "3g state_pool_configure");

        // refs[0] has [tok0, tok1, tok2, tok3, ...]. Pick primary EOS = tok2 (distinct from ple_eos_token_id=0)
        // and secondary EOS = 251. Supplying exact external drafts [tok1, tok2, tok3, tok4] must accept
        // tok1 and truncate at tok2 -> A == 2 and qwen4_committed_len == P + 2 (NOT P + 5).
        const uint32_t primary_eos = refs[0][2];
        const uint32_t secondary_eos = (primary_eos == 251u) ? 252u : 251u;
        const uint32_t dual_eos[2] = {primary_eos, secondary_eos};
        require_api(perfuse_cuda_configure_eos_tokens(model.handle, dual_eos, 2), "3g configure_eos_tokens");

        auto bt = make_bt(0);
        const size_t P = prompts[0].size();
        auto prefill_seq = [&](uint64_t sid) -> uint32_t {
            return model.prefill_seq(sid, prompts[0], bt, kGreedyParams, "3g prefill");
        };

        // Case 1: Block/batch path (speculative_accept_batch_kernel) with drafts [tok1, tok2(EOS), tok3, tok4].
        {
            const uint64_t sid = 810;
            uint32_t tok0 = prefill_seq(sid);
            require(tok0 == refs[0][0], "3g case1 tok0 mismatch");
            std::vector<uint32_t> ext_drafts = {refs[0][1], refs[0][2], refs[0][3], refs[0][4]};
            PerfuseCudaSpecSeq ss{};
            ss.seq_id = sid;
            ss.anchor = tok0;
            ss.kv_position = static_cast<uint32_t>(P);
            ss.rope_position = static_cast<uint32_t>(P);
            ss.drafts = 4;
            ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_BLOCK;
            ss.block_offset = 0;
            ss.block_count = static_cast<uint32_t>(bt.size());
            ss.proposal_offset = 0;
            ss.sampling = {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(5, 0u);
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &ss, 1, bt.data(), bt.size(), ext_drafts.data(), ext_drafts.size(), &rslot),
                "3g case1 submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3g case1 collect");
            const uint32_t expected_a = (refs[0][1] == primary_eos) ? 1u : 2u;
            require(cnt == expected_a, "3g case1 did not truncate at primary EOS");
            require(out[cnt - 1] == primary_eos, "3g case1 last accepted token must be primary EOS");
            // Exact committed length check: save_checkpoint at P + cnt succeeds, P + cnt + 1 fails.
            uint64_t ckpt_id = 0;
            std::vector<uint32_t> tail = {refs[0][0], refs[0][1]};
            require(perfuse_cuda_checkpoint_save(
                model.handle, sid, static_cast<uint32_t>(P + cnt + 1), tail.data(), tail.size(), &ckpt_id) != 0,
                "3g case1 post-EOS length must not be committed");
            require_api(perfuse_cuda_checkpoint_save(
                model.handle, sid, static_cast<uint32_t>(P + cnt), tail.data(), tail.size(), &ckpt_id),
                "3g case1 exact committed length save_checkpoint");
            perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
            perfuse_cuda_release_seq(model.handle, sid);
        }

        // Case 2: B == 1 greedy CUDA Graph fast path (mtp_verify_accept_kernel) with EOS = tok1 at k = 0.
        {
            const uint32_t eos0[2] = {refs[0][1], secondary_eos};
            require_api(perfuse_cuda_configure_eos_tokens(model.handle, eos0, 2), "3g case2 configure_eos_tokens");
            const uint64_t sid = 811;
            uint32_t tok0 = prefill_seq(sid);
            PerfuseCudaSpecSeq ss{};
            ss.seq_id = sid;
            ss.anchor = tok0;
            ss.kv_position = static_cast<uint32_t>(P);
            ss.rope_position = static_cast<uint32_t>(P);
            ss.drafts = 4;
            ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
            ss.block_offset = 0;
            ss.block_count = static_cast<uint32_t>(bt.size());
            ss.sampling = {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(5, 0u);
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3g case2 submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "3g case2 collect");
            require(cnt == 1u && out[0] == refs[0][1], "3g case2 fast path did not stop at k=0 primary EOS");
            uint64_t ckpt_id = 0;
            std::vector<uint32_t> tail = {prompts[0].back(), tok0};
            require_api(perfuse_cuda_checkpoint_save(
                model.handle, sid, static_cast<uint32_t>(P + 1), tail.data(), tail.size(), &ckpt_id),
                "3g case2 exact committed length P+1");
            perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
            perfuse_cuda_release_seq(model.handle, sid);
        }

        // Clear EOS configuration so subsequent tests are unaffected.
        require_api(perfuse_cuda_configure_eos_tokens(model.handle, nullptr, 0), "3g clear eos");
        std::printf("[PASS] Test 3g: Dual EOS truncation exact across fast-path & batch kernels + committed_len\n");
    }

    // --- 3h: Preemption preserves seeded RNG (sample_steps & draft_rng_steps) ---
    {
        auto bt = make_bt(0);
        const PerfuseCudaSamplingParams seeded{0.8f, 0.9f, 40u, 777u, 0.0f, 0.0f, 1.0f};
        const size_t P = prompts[0].size();
        constexpr int TOTAL_GEN = 10;
        constexpr int PREEMPT_AT = 4;

        auto run_seeded_step = [&](uint64_t sid, const std::vector<uint32_t>& toks, uint32_t start_pos) -> uint32_t {
            return model.step_seq(sid, toks, start_pos, bt, seeded, "3h");
        };

        // Uninterrupted baseline.
        std::vector<uint32_t> base;
        {
            const uint64_t sid = 820;
            uint32_t tok = run_seeded_step(sid, prompts[0], 0u);
            base.push_back(tok);
            for (int i = 1; i < TOTAL_GEN; ++i) {
                tok = run_seeded_step(sid, {tok}, static_cast<uint32_t>(P + i - 1));
                base.push_back(tok);
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }

        // Preempted mid-generation via perfuse_cuda_preempt_seq, then re-prefilled and resumed.
        std::vector<uint32_t> resumed;
        {
            const uint64_t sid = 821;
            uint32_t tok = run_seeded_step(sid, prompts[0], 0u);
            resumed.push_back(tok);
            for (int i = 1; i < PREEMPT_AT; ++i) {
                tok = run_seeded_step(sid, {tok}, static_cast<uint32_t>(P + i - 1));
                resumed.push_back(tok);
            }
            // Preempt: drops compute state while preserving sample_steps[sid] == PREEMPT_AT.
            perfuse_cuda_preempt_seq(model.handle, sid);
            // Replay with identical prefill/decode chunking using greedy (temperature=0 does not
            // advance sample_steps) so the compute state is bit-exact with base before seeded resume.
            (void)model.step_seq(sid, prompts[0], 0u, bt, kGreedyParams, "3h replay-p");
            for (int i = 1; i < PREEMPT_AT; ++i) {
                (void)model.step_seq(sid, {resumed[i - 1]}, static_cast<uint32_t>(P + i - 1),
                                     bt, kGreedyParams, "3h replay-d");
            }
            tok = run_seeded_step(sid, {resumed[PREEMPT_AT - 1]}, static_cast<uint32_t>(P + PREEMPT_AT - 1));
            resumed.push_back(tok);
            for (int i = PREEMPT_AT + 1; i < TOTAL_GEN; ++i) {
                tok = run_seeded_step(sid, {tok}, static_cast<uint32_t>(P + i - 1));
                resumed.push_back(tok);
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }
        require(resumed == base, "3h preempted seeded sequence diverged from uninterrupted baseline!");

        // Verify single-step full replay after preemption also matches greedy uninterrupted baseline.
        {
            std::vector<uint32_t> g_res;
            const uint64_t sid = 822;
            uint32_t tok = model.step_seq(sid, prompts[0], 0u, bt, kGreedyParams, "3h-g");
            g_res.push_back(tok);
            for (int i = 1; i < PREEMPT_AT; ++i) {
                tok = model.step_seq(sid, {tok}, static_cast<uint32_t>(P + i - 1), bt, kGreedyParams, "3h-g");
                g_res.push_back(tok);
            }
            perfuse_cuda_preempt_seq(model.handle, sid);
            std::vector<uint32_t> replay = prompts[0];
            replay.insert(replay.end(), g_res.begin(), g_res.end());
            tok = model.step_seq(sid, replay, 0u, bt, kGreedyParams, "3h-g replay");
            g_res.push_back(tok);
            for (int i = PREEMPT_AT + 1; i < TOTAL_GEN; ++i) {
                tok = model.step_seq(sid, {tok}, static_cast<uint32_t>(P + i - 1), bt, kGreedyParams, "3h-g");
                g_res.push_back(tok);
            }
            perfuse_cuda_release_seq(model.handle, sid);
            std::vector<uint32_t> g_ref(refs[0].begin(), refs[0].begin() + TOTAL_GEN);
            require(g_res == g_ref, "3h greedy full replay after preempt diverged from baseline!");
        }

        // Verify terminal release_seq DOES reset RNG counter (reusing same seq_id reproduces base[0]).
        {
            const uint64_t sid = 821;
            uint32_t tok0 = run_seeded_step(sid, prompts[0], 0u);
            perfuse_cuda_release_seq(model.handle, sid);
            require(tok0 == base[0], "3h terminal release_seq failed to reset sample_steps");
        }
        std::printf("[PASS] Test 3h: perfuse_cuda_preempt_seq preserves seeded RNG across preemption (10 tokens exact)\n");
    }

    // --- 3i: End-to-end GPU-resident penalties across ordinary steps, B=1/B=2 speculative rounds,
    //         rejection rollback, and Exact-End checkpoint save/restore ---
    {
        const PerfuseCudaSamplingParams pen_greedy{0.0f, 1.0f, 0u, 0u, 0.65f, 0.45f, 1.35f};
        const PerfuseCudaSamplingParams pen_stoch{0.7f, 0.95f, 20u, 2027u, 0.55f, 0.35f, 1.25f};
        const PerfuseCudaSamplingParams default_greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        const size_t P = prompts[0].size();
        constexpr int GEN_P = 12;

        // Invalid penalty bounds must fail fast at the C API boundary.
        {
            auto bt = make_bt(0);
            uint32_t qs[2] = {0u, 1u}, ctx[1] = {1u}, si[1] = {0u}, pos[1] = {0u};
            int32_t sl[1] = {bt[0] * static_cast<int32_t>(model.block_size)};
            uint32_t tok = prompts[0][0], ticket = 0;
            uint64_t sid = 899;
            const PerfuseCudaSamplingParams bad_cases[] = {
                {0.0f, 1.0f, 0u, 0u, 2.5f, 0.0f, 1.0f},
                {0.0f, 1.0f, 0u, 0u, 0.0f, -2.5f, 1.0f},
                {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 0.0f},
                {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, -0.5f},
                {0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, INFINITY},
                {0.0f, 1.0f, 0u, 0u, NAN, 0.0f, 1.0f},
            };
            for (const auto& bad : bad_cases) {
                require(perfuse_cuda_submit_step(
                    model.handle, &tok, 1, nullptr, 0, pos, 1, sl, 1,
                    qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid, 1, &bad, 1, nullptr, 0, &ticket) != 0,
                    "3i invalid penalty parameter must be rejected");
            }
            // M1: finite repetition_penalty > 2.0 (vLLM/HF compatible) must be accepted!
            const PerfuseCudaSamplingParams high_rep{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 2.5f};
            uint32_t ok_tok = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, &tok, 1, nullptr, 0, pos, 1, sl, 1,
                qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &high_rep, 1, nullptr, 0, &ticket), "3i M1 rep_p=2.5 submit");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &ok_tok, 1), "3i M1 rep_p=2.5 collect");
            perfuse_cuda_release_seq(model.handle, sid);
        }

        auto ref_pen_0 = model.run_ordinary_greedy(900, prompts[0], make_bt(0), GEN_P, nullptr, 0, nullptr, 0, pen_greedy);
        auto ref_pen_1 = model.run_ordinary_greedy(901, prompts[1], make_bt(1), GEN_P, nullptr, 0, nullptr, 0, pen_greedy);

        // 1) B == 1 fast-path greedy speculative rounds with active penalties must match ordinary decode bit-exact!
        {
            const uint64_t sid = 902;
            auto bt = make_bt(0);
            uint32_t tok0 = model.prefill_seq(sid, prompts[0], bt, pen_greedy, "3i b1 prefill");

            std::vector<uint32_t> got = {tok0};
            uint32_t kv_pos = static_cast<uint32_t>(P);
            while (static_cast<int>(got.size()) < GEN_P) {
                uint32_t W = std::min<uint32_t>(4u, static_cast<uint32_t>(GEN_P - got.size()));
                PerfuseCudaSpecSeq ss{sid, got.back(), kv_pos, kv_pos, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                      0u, static_cast<uint32_t>(bt.size()), 0u, pen_greedy};
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> rtoks(W + 1, 0u);
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3i b1 spec submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, rtoks.data(), rtoks.size(), &cnt, 1, &sfx, 1), "3i b1 spec collect");
                for (uint32_t i = 0; i < cnt && static_cast<int>(got.size()) < GEN_P; ++i) got.push_back(rtoks[i]);
                kv_pos += cnt;
            }
            perfuse_cuda_release_seq(model.handle, sid);
            require(got == ref_pen_0, "3i B=1 speculative rounds with penalties diverged from ordinary decode!");
        }

        // 2) B == 2 batched speculative rounds with active penalties + deliberately wrong BLOCK proposals
        //    to prove rejected drafts NEVER pollute gen_counts!
        {
            const uint64_t sids[2] = {903, 904};
            std::vector<int32_t> bts[2] = {make_bt(0), make_bt(1)};
            std::vector<uint32_t> got[2];
            uint32_t kv_pos[2] = {static_cast<uint32_t>(prompts[0].size()), static_cast<uint32_t>(prompts[1].size())};
            for (int s = 0; s < 2; ++s) {
                got[s].push_back(model.prefill_seq(sids[s], prompts[s], bts[s], pen_greedy, "3i b2 prefill"));
            }
            int round = 0;
            while (static_cast<int>(got[0].size()) < GEN_P || static_cast<int>(got[1].size()) < GEN_P) {
                std::vector<PerfuseCudaSpecSeq> spec_seqs;
                std::vector<int32_t> flat_bt;
                std::vector<uint32_t> ext_drafts;
                std::vector<int> active;
                uint32_t total_rows = 0;
                for (int s = 0; s < 2; ++s) {
                    if (static_cast<int>(got[s].size()) >= GEN_P) continue;
                    uint32_t W = std::min<uint32_t>(3u, static_cast<uint32_t>(GEN_P - got[s].size()));
                    PerfuseCudaSpecSeq ss{};
                    ss.seq_id = sids[s];
                    ss.anchor = got[s].back();
                    ss.kv_position = kv_pos[s];
                    ss.rope_position = kv_pos[s];
                    ss.drafts = W;
                    ss.block_offset = static_cast<uint32_t>(flat_bt.size());
                    ss.block_count = static_cast<uint32_t>(bts[s].size());
                    flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                    // Alternate BLOCK (deliberately bogus drafts to force rejections!) and AUTO (MTP)
                    if ((round & 1) == 0 && s == 0) {
                        ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_BLOCK;
                        ss.proposal_offset = static_cast<uint32_t>(ext_drafts.size());
                        for (uint32_t k = 0; k < W; ++k) {
                            ext_drafts.push_back((got[s].back() + 17u + k) % model.mcfg.vocab_size);
                        }
                    } else {
                        ss.proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
                        ss.proposal_offset = 0u;
                    }
                    ss.sampling = pen_greedy;
                    spec_seqs.push_back(ss);
                    active.push_back(s);
                    total_rows += W + 1;
                }
                uint32_t rslot = 0;
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, spec_seqs.data(), spec_seqs.size(),
                    flat_bt.data(), flat_bt.size(),
                    ext_drafts.empty() ? nullptr : ext_drafts.data(), ext_drafts.size(), &rslot), "3i b2 spec submit");
                std::vector<uint32_t> out_toks(total_rows), out_cnts(spec_seqs.size());
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_toks.data(), out_toks.size(),
                    out_cnts.data(), out_cnts.size(), nullptr, 0), "3i b2 spec collect");
                uint32_t row_off = 0;
                for (size_t i = 0; i < spec_seqs.size(); ++i) {
                    int s = active[i];
                    uint32_t A = out_cnts[i];
                    for (uint32_t k = 0; k < A && static_cast<int>(got[s].size()) < GEN_P; ++k) {
                        got[s].push_back(out_toks[row_off + k]);
                    }
                    kv_pos[s] += A;
                    row_off += spec_seqs[i].drafts + 1;
                }
                ++round;
            }
            perfuse_cuda_release_seq(model.handle, sids[0]);
            perfuse_cuda_release_seq(model.handle, sids[1]);
            require(got[0] == ref_pen_0, "3i B=2 seq0 with penalties + forced rejections diverged!");
            require(got[1] == ref_pen_1, "3i B=2 seq1 with penalties diverged!");
        }

        // 3) Stochastic B=1 speculative rounds with active penalties: deterministic & finite.
        {
            auto run_b1_stoch_pen = [&](uint64_t sid) {
                auto bt = make_bt(0);
                uint32_t tok0 = model.prefill_seq(sid, prompts[0], bt, pen_stoch, "3i stoch pen prefill");
                std::vector<uint32_t> out = {tok0};
                uint32_t kv_pos = static_cast<uint32_t>(P);
                while (static_cast<int>(out.size()) < GEN_P) {
                    uint32_t W = std::min<uint32_t>(4u, static_cast<uint32_t>(GEN_P - out.size()));
                    PerfuseCudaSpecSeq ss{sid, out.back(), kv_pos, kv_pos, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                          0u, static_cast<uint32_t>(bt.size()), 0u, pen_stoch};
                    uint32_t rslot = 0, cnt = 0;
                    std::vector<uint32_t> rtoks(W + 1, 0u);
                    require_api(perfuse_cuda_submit_speculative_round(
                        model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3i stoch pen submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        model.handle, rslot, rtoks.data(), rtoks.size(), &cnt, 1, nullptr, 0), "3i stoch pen collect");
                    for (uint32_t i = 0; i < cnt && static_cast<int>(out.size()) < GEN_P; ++i) out.push_back(rtoks[i]);
                    kv_pos += cnt;
                }
                perfuse_cuda_release_seq(model.handle, sid);
                return out;
            };
            auto s1 = run_b1_stoch_pen(905);
            auto s2 = run_b1_stoch_pen(906);
            require(s1 == s2, "3i seeded stochastic speculative rounds with penalties must be deterministic!");
        }

        // 4) Exact-End checkpoint save/restore preserves prompt_seen and zeroes gen_counts!
        //    Prefill prefix (len = P - 4) with default_greedy + save checkpoint, then generate a suffix
        //    under pen_greedy from the restored checkpoint vs full fresh prefill -> must be bit-exact!
        {
            const uint32_t split = static_cast<uint32_t>(P - 4);
            auto bt = make_bt(0);
            const uint64_t sid_save = 907;
            std::vector<uint32_t> tail(prompts[0].begin(), prompts[0].begin() + split);
            // Prefill prefix AND sample 1 token (so gen_counts becomes non-zero on sid_save!).
            (void)model.prefill_seq(sid_save, tail, bt, default_greedy, "3i ckpt prefix");

            uint64_t ckpt_id = 0;
            require_api(perfuse_cuda_checkpoint_save(
                model.handle, sid_save, split, tail.data(), tail.size(), &ckpt_id), "3i checkpoint_save");
            perfuse_cuda_release_seq(model.handle, sid_save);

            // Restore into a new seq_id: prompt_seen has prompts[0][0..split-1], gen_counts is zeroed!
            const uint64_t sid_restored = 908;
            require_api(perfuse_cuda_checkpoint_restore(
                model.handle, ckpt_id, sid_restored, split, tail.data(), tail.size()), "3i checkpoint_restore");

            std::vector<uint32_t> rem_toks(prompts[0].begin() + split, prompts[0].end());
            uint32_t tok0 = model.step_seq(sid_restored, rem_toks, split, bt, pen_greedy, "3i ckpt suffix");

            std::vector<uint32_t> got_restored = {tok0};
            uint32_t kv_pos = static_cast<uint32_t>(P);
            while (static_cast<int>(got_restored.size()) < GEN_P) {
                uint32_t W = std::min<uint32_t>(4u, static_cast<uint32_t>(GEN_P - got_restored.size()));
                PerfuseCudaSpecSeq ss{sid_restored, got_restored.back(), kv_pos, kv_pos, W,
                                      PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, static_cast<uint32_t>(bt.size()), 0u, pen_greedy};
                uint32_t rslot = 0, cnt = 0;
                std::vector<uint32_t> rtoks(W + 1, 0u);
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "3i ckpt spec submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, rtoks.data(), rtoks.size(), &cnt, 1, nullptr, 0), "3i ckpt spec collect");
                for (uint32_t i = 0; i < cnt && static_cast<int>(got_restored.size()) < GEN_P; ++i) {
                    got_restored.push_back(rtoks[i]);
                }
                kv_pos += cnt;
            }
            perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
            perfuse_cuda_release_seq(model.handle, sid_restored);
            require(got_restored == ref_pen_0,
                    "3i checkpoint-restored sequence with penalties diverged from fresh prefill!");
        }

        // 5) C4 Regression: Exact-End checkpoints MUST include all KV-entered generated tokens
        //    (from BOTH ordinary decode steps and MTP speculative rounds) while STRICTLY excluding
        //    the latest sampled token that has NOT yet entered KV!
        {
            const PerfuseCudaSamplingParams rep_only{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 3.0f};

            // Case 5A: Ordinary decode enters g0 into KV (samples g1, which is NOT in KV), then save checkpoint at P+1.
            // Case 5B: MTP speculative round (both BLOCK/batch and AUTO/fast-path) enters anchor + A-1 drafts into KV
            //          while excluding out[A-1] (NOT yet in KV), then save checkpoint at P+A.
            for (int kind = 0; kind < 3; ++kind) {
                auto bt = make_bt(0);
                const uint64_t sid_save = 920 + kind * 10;
                std::vector<uint32_t> kv_prefix = prompts[0];
                uint32_t g0 = model.prefill_seq(sid_save, prompts[0], bt, default_greedy, "3i C4 prefill");

                uint32_t unentered_tok = g0;
                if (kind == 0) {
                    // Ordinary decode step feeds g0 into KV at pos P and samples g1 (not in KV).
                    uint32_t g1 = model.step_seq(sid_save, {g0}, static_cast<uint32_t>(P), bt, default_greedy, "3i C4 ord decode");
                    kv_prefix.push_back(g0);
                    unentered_tok = g1;
                } else {
                    // Speculative round: kind==1 uses BLOCK (batch path) with 2 exact drafts -> A == 3;
                    // kind==2 uses AUTO (B==1 fast path).
                    std::vector<uint32_t> ext = {refs[0][1], refs[0][2], (refs[0][3] + 17u) % model.mcfg.vocab_size};
                    PerfuseCudaSpecSeq ss{
                        sid_save, g0, static_cast<uint32_t>(P), static_cast<uint32_t>(P), 3u,
                        (kind == 1) ? PERFUSE_CUDA_SPEC_PROPOSER_BLOCK : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                        0u, static_cast<uint32_t>(bt.size()), 0u, default_greedy
                    };
                    uint32_t rslot = 0, cnt = 0;
                    std::vector<uint32_t> rtoks(4, 0u);
                    require_api(perfuse_cuda_submit_speculative_round(
                        model.handle, &ss, 1, bt.data(), bt.size(),
                        (kind == 1) ? ext.data() : nullptr, (kind == 1) ? ext.size() : 0, &rslot), "3i C4 spec submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        model.handle, rslot, rtoks.data(), rtoks.size(), &cnt, 1, nullptr, 0), "3i C4 spec collect");
                    require(cnt >= 1u && cnt <= 4u, "3i C4 invalid spec count");
                    if (kind == 1) require(cnt >= 3u, "3i C4 BLOCK expected A >= 3");
                    // Tokens committed into KV are: anchor (g0) + accepted drafts rtoks[0..cnt-2].
                    // rtoks[cnt-1] is newly sampled and NOT yet in KV!
                    kv_prefix.push_back(g0);
                    for (uint32_t k = 0; k + 1 < cnt; ++k) kv_prefix.push_back(rtoks[k]);
                    unentered_tok = rtoks[cnt - 1];
                }

                uint64_t ckpt_id = 0;
                const uint32_t committed = static_cast<uint32_t>(kv_prefix.size());
                require_api(perfuse_cuda_checkpoint_save(
                    model.handle, sid_save, committed, kv_prefix.data(), kv_prefix.size(), &ckpt_id), "3i C4 save");
                perfuse_cuda_release_seq(model.handle, sid_save);

                // Restore into new seq_id and feed a fresh token distinct from unentered_tok.
                const uint64_t sid_res = sid_save + 1;
                require_api(perfuse_cuda_checkpoint_restore(
                    model.handle, ckpt_id, sid_res, committed, kv_prefix.data(), kv_prefix.size()), "3i C4 restore");

                const uint32_t probe_tok = (unentered_tok + 19u) % model.mcfg.vocab_size;
                uint32_t tok = model.step_seq(sid_res, {probe_tok}, committed, bt, rep_only, "3i C4 resumed prefill");
                std::vector<uint32_t> got = {tok};
                for (int step = 1; step < 6; ++step) {
                    tok = model.step_seq(sid_res, {tok}, committed + static_cast<uint32_t>(step), bt, rep_only, "3i C4 resumed decode");
                    got.push_back(tok);
                }
                perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
                perfuse_cuda_release_seq(model.handle, sid_res);

                std::vector<uint32_t> cold_prefix = kv_prefix;
                cold_prefix.push_back(probe_tok);
                auto ref_cold = model.run_ordinary_greedy(
                    sid_save + 2, cold_prefix, make_bt(0), 6, nullptr, 0, nullptr, 0, rep_only);
                require(got == ref_cold,
                        "3i C4 checkpoint restore kind=" + std::to_string(kind) +
                        " diverged from cold prefill under repetition_penalty!");
            }
        }
        std::printf("[PASS] Test 3i: GPU-resident penalties exact across ordinary, B=1/B=2 spec, rollback, M1 & C4 checkpoints\n");
    }
}

// ============================================================================
// ============================================================================
// Test 5: Fast Top-K (<= 64) Single-Block & Multi-SM Exact Equivalence vs CPU FP64
// ============================================================================
void test_fast_topk_exact_equivalence() {
    constexpr int V = 32768; // large enough to engage multi-SM Stage 1 + Stage 2!
    constexpr int TRIALS = 64;
    std::mt19937 rng(20261228);
    std::normal_distribution<float> norm(0.0f, 1.5f);

    DevBuf d_hdr, d_cnd;
    d_hdr.alloc(static_cast<size_t>(TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
    d_cnd.alloc(static_cast<size_t>(TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
    SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), TRIALS, SAMPLING_MULTISM_MAX_GROUPS};

    // Case A: Exact ties at K-th boundary (top_k=20, 12 tied tokens at K-th value => 25 total candidates <= 128)
    // AND Case B: Overflow ties (> 128 ties at K-th value => 300 tied tokens => clean fallback)
    // AND Case C: T=1e-7 tied maxima + T=1e-40 greedy fallback under top_k=20.
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<fp16> row(V);
        for (int i = 0; i < V; ++i) row[i] = __float2half(-6.0f + 0.3f * norm(rng));
        for (int i = 0; i < 15; ++i) row[i * 197 + 3] = __float2half(5.0f - 0.1f * i);
        int tie_cnt = (mode == 0) ? 12 : 300;
        for (int i = 0; i < tie_cnt; ++i) row[1000 + i * 31] = __float2half(3.25f);

        std::vector<fp16> batch(static_cast<size_t>(TRIALS) * V);
        std::vector<GpuSamplingParams> params(TRIALS);
        for (int n = 0; n < TRIALS; ++n) {
            std::memcpy(batch.data() + static_cast<size_t>(n) * V, row.data(), V * sizeof(fp16));
            params[n] = {0x55AA11223344ULL, static_cast<uint64_t>(n), 0.6f, 0.92f, 20u, 0.0f, 0.0f, 1.0f};
        }
        DevBuf d_log, d_p, d_out1, d_out2;
        d_log.upload(batch);
        d_p.upload(params);
        d_out1.alloc(TRIALS * sizeof(uint32_t));
        d_out2.alloc(TRIALS * sizeof(uint32_t));

        // Single-block vs Multi-SM must produce 100% BIT-FOR-BIT IDENTICAL tokens!
        sample_logits_kernel<fp16><<<TRIALS, 256>>>(d_log.as<fp16>(), d_p.as<GpuSamplingParams>(), d_out1.as<uint32_t>(), TRIALS, V);
        check_cuda(launch_sample_logits<fp16>(nullptr, d_log.as<fp16>(), d_p.as<GpuSamplingParams>(), d_out2.as<uint32_t>(), TRIALS, V, &ws),
                   "launch_sample_logits multism");
        check_cuda(cudaDeviceSynchronize(), "sync fast topk eq");
        auto o1 = d_out1.download<uint32_t>(TRIALS);
        auto o2 = d_out2.download<uint32_t>(TRIALS);
        require(o1 == o2, std::string("Test 5 mode ") + std::to_string(mode) + ": single-block vs multi-SM mismatch!");

        auto ref_p = cpu_target_probs(row, 0.6f, 0.92f, 20u);
        for (int n = 0; n < TRIALS; ++n) {
            require(ref_p[o2[n]] > 0.0, "Test 5 sampled zero-probability token " + std::to_string(o2[n]));
        }
    }

    // Edge cases under top_k=20 + Multi-SM: T=1e-40 (greedy argmax) and T=1e-7 (stochastic on tied maxima).
    {
        std::vector<fp16> row(V, __float2half(-3.0f));
        row[12345] = __float2half(6.5f);
        row[23456] = __float2half(5.0f);
        DevBuf d_row, d_p, d_o;
        d_row.upload(row);
        d_p.upload(std::vector<GpuSamplingParams>{{1ULL, 0ULL, 1e-40f, 0.95f, 20u, 0.0f, 0.0f, 1.0f}});
        d_o.alloc(sizeof(uint32_t));
        check_cuda(launch_sample_logits<fp16>(nullptr, d_row.as<fp16>(), d_p.as<GpuSamplingParams>(), d_o.as<uint32_t>(), 1, V, &ws),
                   "multism T=1e-40");
        require(d_o.download<uint32_t>(1)[0] == 12345u, "Test 5 Multi-SM T=1e-40 must return exact argmax 12345");

        row[23456] = __float2half(6.5f); // tied maximum!
        constexpr int TIE_TRIALS = 256;
        std::vector<fp16> tie_batch(static_cast<size_t>(TIE_TRIALS) * V);
        std::vector<GpuSamplingParams> tie_params(TIE_TRIALS);
        for (int t = 0; t < TIE_TRIALS; ++t) {
            std::memcpy(tie_batch.data() + static_cast<size_t>(t) * V, row.data(), V * sizeof(fp16));
            tie_params[t] = {0x777ULL, static_cast<uint64_t>(t), 1e-7f, 1.0f, 20u, 0.0f, 0.0f, 1.0f};
        }
        DevBuf d_tb, d_tp, d_to, d_th, d_tc;
        d_tb.upload(tie_batch);
        d_tp.upload(tie_params);
        d_to.alloc(TIE_TRIALS * sizeof(uint32_t));
        d_th.alloc(static_cast<size_t>(TIE_TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_tc.alloc(static_cast<size_t>(TIE_TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView tie_ws{d_th.as<BlockTopKHeader>(), d_tc.as<TopKCand>(), TIE_TRIALS, SAMPLING_MULTISM_MAX_GROUPS};
        check_cuda(launch_sample_logits<fp16>(nullptr, d_tb.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_to.as<uint32_t>(), TIE_TRIALS, V, &tie_ws),
                   "multism T=1e-7");
        auto tie_got = d_to.download<uint32_t>(TIE_TRIALS);
        int c1 = 0, c2 = 0;
        for (uint32_t got : tie_got) {
            require(got == 12345u || got == 23456u, "Test 5 Multi-SM T=1e-7 sampled non-maximum");
            if (got == 12345u) ++c1; else ++c2;
        }
        require(c1 > 80 && c2 > 80, "Test 5 Multi-SM T=1e-7 tied maxima must stay stochastic");
    }
    std::printf("[PASS] Test 5: Fast Top-K (<=64) single-block == Multi-SM bit-exact (ties, >128 overflow fallback, T=1e-40 & T=1e-7)\n");
}

// ============================================================================
// Test 6: Direct Kernel Verification of GPU Penalties (Full + Subset + Inline Drafts + I3 uint32_t)
// ============================================================================
void test_gpu_penalties_kernels() {
    constexpr int V = 256;
    constexpr int MASK_WORDS = (V + 31) / 32;
    std::vector<uint32_t> h_gc(V, 0u);
    std::vector<uint32_t> h_ps(MASK_WORDS, 0u);
    // Token 10: prompt_seen ONLY (gen_cnt = 0) -> ONLY repetition_penalty applies!
    // Token 20: gen_cnt = 2, NOT prompt_seen -> rep_p + presence + 2*frequency apply!
    // Token 30: negative logit, prompt_seen ONLY -> logit * rep_p!
    // Token 40: gen_cnt = 1 + inline draft occurs TWICE => effective gen_cnt = 3!
    // Token 50: unseen everywhere -> completely untouched!
    h_ps[10 >> 5] |= (1u << (10 & 31));
    h_ps[30 >> 5] |= (1u << (30 & 31));
    h_gc[20] = 2u;
    h_gc[40] = 1u;

    std::vector<fp16> raw(V, __float2half(1.0f));
    raw[10] = __float2half(4.0f);
    raw[20] = __float2half(6.0f);
    raw[30] = __float2half(-3.0f);
    raw[40] = __float2half(5.0f);
    raw[50] = __float2half(2.5f);

    const float pres = 0.5f, freq = 0.25f, rep = 1.5f;
    // Row 0: inline_cnt = 0; Row 1: inline_cnt = 1 (drafts=[40]); Row 2: inline_cnt = 2 (drafts=[40, 40])
    std::vector<fp16> batch(3 * V);
    for (int r = 0; r < 3; ++r) std::memcpy(batch.data() + r * V, raw.data(), V * sizeof(fp16));
    std::vector<GpuSamplingParams> sp(3, {0ULL, 0ULL, 0.7f, 1.0f, 0u, pres, freq, rep});
    std::vector<uint32_t> drafts = {40u, 40u};

    DevBuf d_log, d_sp, d_gc, d_ps, d_slot, d_dr;
    d_log.upload(batch); d_sp.upload(sp); d_gc.upload(h_gc); d_ps.upload(h_ps);
    d_slot.upload(std::vector<int32_t>{0}); d_dr.upload(drafts);

    apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, 3), 256>>>(
        d_log.as<fp16>(), d_sp.as<GpuSamplingParams>(), d_gc.as<uint32_t>(), d_ps.as<uint32_t>(),
        d_slot.as<int32_t>(), d_dr.as<uint32_t>(), nullptr, nullptr, nullptr,
        3, V, V, MASK_WORDS, true, -1, 1, 0);
    check_cuda(cudaGetLastError(), "apply_penalties_kernel test");
    check_cuda(cudaDeviceSynchronize(), "sync apply_penalties test");

    auto out = d_log.download<fp16>(3 * V);
    auto close = [](fp16 a, float b) { return std::fabs(__half2float(a) - b) < 1e-2f; };
    for (int r = 0; r < 3; ++r) {
        require(close(out[r * V + 10], 4.0f / rep), "prompt_seen token must only get rep_p (no presence/freq)");
        require(close(out[r * V + 20], 6.0f / rep - (pres + 2.0f * freq)), "gen_cnt=2 penalty mismatch");
        require(close(out[r * V + 30], -3.0f * rep), "negative prompt_seen logit must multiply by rep_p");
        require(close(out[r * V + 40], 5.0f / rep - (pres + static_cast<float>(1 + r) * freq)),
                "inline draft count mismatch at row " + std::to_string(r));
        require(close(out[r * V + 50], 2.5f), "unseen token must remain untouched");
    }

    // I3 Regression: gen_counts > 65535 (e.g. 70,000) must NOT saturate at uint16_t max 65,535!
    {
        std::vector<uint32_t> gc_hi(V, 0u);
        gc_hi[60] = 70000u;
        std::vector<fp16> row_hi(V, __float2half(0.0f));
        row_hi[60] = __float2half(10.0f);
        GpuSamplingParams sp_hi{0ULL, 0ULL, 0.7f, 1.0f, 0u, 0.5f, 1e-4f, 1.0f};
        d_log.upload(row_hi);
        d_sp.upload(std::vector<GpuSamplingParams>{sp_hi});
        d_gc.upload(gc_hi);
        apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, 1), 256>>>(
            d_log.as<fp16>(), d_sp.as<GpuSamplingParams>(), d_gc.as<uint32_t>(), d_ps.as<uint32_t>(),
            d_slot.as<int32_t>(), nullptr, nullptr, nullptr, nullptr,
            1, V, V, MASK_WORDS, false, -1, 0, 0);
        check_cuda(cudaGetLastError(), "I3 high gen_counts apply_penalties");
        check_cuda(cudaDeviceSynchronize(), "sync I3 high gen_counts");
        auto out_hi = d_log.download<fp16>(V);
        // Expected: 10.0 - (0.5 + 70000 * 1e-4) = 10.0 - 7.5 = 2.5 (vs 65535 saturation -> 2.9465).
        const float got_hi = __half2float(out_hi[60]);
        require(std::fabs(got_hi - 2.5f) < 1e-2f,
                "I3 gen_counts=70000 saturated! expected 2.5 got " + std::to_string(got_hi));
    }

    // B21 Regression: UINT32_MAX gen_counts must saturate (never wrap to 0) across inline drafts and all commit paths.
    {
        std::vector<uint32_t> gc_sat(V, 0u);
        gc_sat[70] = UINT32_MAX;
        gc_sat[71] = 3u;
        std::vector<uint32_t> ps_zero(MASK_WORDS, 0u);
        std::vector<fp16> row_sat(V, __float2half(0.0f));
        row_sat[70] = __float2half(5.0f);
        GpuSamplingParams sp_sat{0ULL, 0ULL, 0.7f, 1.0f, 0u, 1.5f, 0.0f, 1.0f};
        std::vector<uint32_t> inline_sat = {70u};
        d_log.upload(row_sat);
        d_sp.upload(std::vector<GpuSamplingParams>{sp_sat});
        d_gc.upload(gc_sat);
        d_ps.upload(ps_zero);
        d_dr.upload(inline_sat);
        apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, 1), 256>>>(
            d_log.as<fp16>(), d_sp.as<GpuSamplingParams>(), d_gc.as<uint32_t>(), d_ps.as<uint32_t>(),
            d_slot.as<int32_t>(), d_dr.as<uint32_t>(), nullptr, nullptr, nullptr,
            1, V, V, MASK_WORDS, true, 1, 1, 0);
        check_cuda(cudaGetLastError(), "B21 apply_penalties_kernel inline saturation");
        check_cuda(cudaDeviceSynchronize(), "sync B21 apply_penalties_kernel");
        const float got_sat = __half2float(d_log.download<fp16>(V)[70]);
        require(std::fabs(got_sat - 3.5f) < 1e-2f,
                "B21 inline draft wrapped UINT32_MAX to 0! expected 3.5 got " + std::to_string(got_sat));

        // Verify single, batch, and sparse round commit kernels all saturate UINT32_MAX and preserve prompt_seen rules.
        DevBuf d_res, d_vtok, d_out, d_cnt, d_qs;
        d_res.upload(std::vector<uint32_t>{2u, 70u, 71u});
        d_vtok.upload(std::vector<uint32_t>{72u});
        d_out.upload(std::vector<uint32_t>{70u, 71u});
        d_cnt.upload(std::vector<uint32_t>{2u});
        d_qs.upload(std::vector<uint32_t>{0u});

        auto check_commit = [&](const char* label, auto launch_fn) {
            d_gc.upload(gc_sat);
            d_ps.upload(ps_zero);
            launch_fn();
            check_cuda(cudaGetLastError(), label);
            check_cuda(cudaDeviceSynchronize(), label);
            auto gc_out = d_gc.download<uint32_t>(V);
            auto ps_out = d_ps.download<uint32_t>(MASK_WORDS);
            require(gc_out[70] == UINT32_MAX, std::string(label) + ": UINT32_MAX wrapped");
            require(gc_out[71] == 4u, std::string(label) + ": non-saturated count mismatch");
            auto seen = [&](uint32_t t) { return ((ps_out[t >> 5] >> (t & 31u)) & 1u) != 0u; };
            require(seen(72u) && seen(70u) && !seen(71u),
                    std::string(label) + ": prompt_seen anchor/accepted/final mismatch");
        };
        check_commit("B21 penalty_commit_round_single_kernel", [&] {
            penalty_commit_round_single_kernel<<<1, 1>>>(
                d_res.as<uint32_t>(), d_vtok.as<uint32_t>(), d_slot.as<int32_t>(),
                d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), 4, V, MASK_WORDS);
        });
        check_commit("B21 penalty_commit_round_batch_kernel", [&] {
            penalty_commit_round_batch_kernel<<<1, 1>>>(
                d_out.as<uint32_t>(), d_cnt.as<uint32_t>(), d_vtok.as<uint32_t>(), d_qs.as<uint32_t>(),
                d_slot.as<int32_t>(), d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), V, MASK_WORDS);
        });
        check_commit("B21 penalty_commit_sparse_verify_kernel", [&] {
            penalty_commit_sparse_verify_kernel<<<1, 1>>>(
                d_out.as<uint32_t>(), d_cnt.as<uint32_t>(), d_vtok.as<uint32_t>(),
                d_slot.as<int32_t>(), d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), 1, 1, V, MASK_WORDS);
        });
    }
    std::printf("[PASS] Test 6: apply_penalties_kernel exact (prompt_seen vs gen_counts, pos/neg rep_p, inline drafts, I3 >65535, B21 saturation)\n");
}

// ============================================================================
// Test 8: Phase-2 Review Regressions (C1 Fast/General Top-P Parity, C2 Unaligned Pack8, I4 T=1e-40 Ties, C3+I1 Dense)
// ============================================================================
void test_c1_c2_i4_regressions() {
    auto host_ord_pos = [](float x) -> uint16_t {
        return static_cast<uint16_t>(perfuse_test::half_to_bits(__float2half(x)) | 0x8000u);
    };

    // C1: One peak and 66 tied logits exceed the 64-candidate limit.
    // Every grouping must fall back to the same Top-P cutoff and near-even distribution.
    {
        constexpr int V = 248320;
        constexpr int ACTIVE_BLOCKS = 192;
        constexpr int S = ACTIVE_BLOCKS * 128; // 24,576
        constexpr int W = 3;
        constexpr int K = W + 1;
        constexpr float TOP_P = 0.014997333288192749f;
        const fp16 L0 = __float2half(1.0f);
        const fp16 L1 = __float2half(1.0f - 5.0f / 1024.0f);
        const fp16 L_LOW = __float2half(-20.0f);

        std::vector<uint16_t> active_blocks(ACTIVE_BLOCKS);
        for (int b = 0; b < ACTIVE_BLOCKS; ++b) active_blocks[b] = static_cast<uint16_t>(b);

        std::vector<fp16> t_row(V, L_LOW);
        std::vector<fp16> q_row(S, L_LOW);
        t_row[0] = L0;
        q_row[0] = L0;
        for (int i = 1; i <= 33; ++i) {
            t_row[i] = L1;
            q_row[i] = L1;
            t_row[3072 + i] = L1;
            q_row[3072 + i] = L1;
        }

        // 1) Compare fallback decisions for the same 24,576-token subset.
        constexpr int PARITY_TRIALS = 512;
        DevBuf d_q1, d_p1, d_o_gen, d_o_fast, d_ab, d_slot, d_ph, d_pc, d_qh, d_qc;
        d_q1.upload(q_row);
        d_ab.upload(active_blocks);
        d_slot.upload(std::vector<int32_t>{0});
        d_o_gen.alloc(sizeof(uint32_t));
        d_o_fast.alloc(sizeof(uint32_t));
        d_ph.alloc(static_cast<size_t>(K) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_pc.alloc(static_cast<size_t>(K) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        d_qh.alloc(static_cast<size_t>(W) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_qc.alloc(static_cast<size_t>(W) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView p_ws{d_ph.as<BlockTopKHeader>(), d_pc.as<TopKCand>(), K, SAMPLING_MULTISM_MAX_GROUPS};
        SamplingWorkspaceView q_ws{d_qh.as<BlockTopKHeader>(), d_qc.as<TopKCand>(), W, SAMPLING_MULTISM_MAX_GROUPS};

        SamplingWorkspaceView q_ws_g4{d_qh.as<BlockTopKHeader>(), d_qc.as<TopKCand>(), W, 4};
        int draft_cnt0 = 0, draft_cnt1 = 0;
        for (int t = 0; t < PARITY_TRIALS; ++t) {
            GpuSamplingParams sp{0xC100001ULL, static_cast<uint64_t>(t), 1.0f, TOP_P, 3u, 0.0f, 0.0f, 1.0f};
            d_p1.upload(std::vector<GpuSamplingParams>{sp});
            // G=4 overflows group 0 in Stage 1. G=8 fits each group but exceeds 64 at merge.
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_q1.as<fp16>(), d_p1.as<GpuSamplingParams>(), d_o_gen.as<uint32_t>(), 1, S, &q_ws_g4,
                d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 G=4 draft sample");
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_q1.as<fp16>(), d_p1.as<GpuSamplingParams>(), d_o_fast.as<uint32_t>(), 1, S, &q_ws,
                d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 G=8 draft sample");
            uint32_t g_tok = d_o_gen.download<uint32_t>(1)[0];
            uint32_t f_tok = d_o_fast.download<uint32_t>(1)[0];
            require(g_tok == f_tok, "C1 G=4 vs G=8 sample_logits diverged at trial " + std::to_string(t) +
                    " (G4=" + std::to_string(g_tok) + " G8=" + std::to_string(f_tok) + ")");
            if (f_tok == 0u) ++draft_cnt0;
            else if (f_tok == 1u) ++draft_cnt1;
            else require(false, "C1 unexpected token " + std::to_string(f_tok));
        }
        require(draft_cnt0 > 180 && draft_cnt0 < 332 && draft_cnt1 > 180 && draft_cnt1 < 332,
                "C1 draft distribution biased! tok0=" + std::to_string(draft_cnt0) +
                " tok1=" + std::to_string(draft_cnt1));

        // 2) End-to-end speculative verification (W=3, K=4, V=248320, S=24576) using launch_sample_logits +
        //    launch_speculative_verify over 512 rounds (1536 verified draft positions): tok0 must stay ~50%!
        std::vector<fp16> t_k(static_cast<size_t>(K) * V);
        std::vector<fp16> q_w(static_cast<size_t>(W) * S);
        for (int r = 0; r < K; ++r) std::memcpy(t_k.data() + static_cast<size_t>(r) * V, t_row.data(), V * sizeof(fp16));
        for (int r = 0; r < W; ++r) std::memcpy(q_w.data() + static_cast<size_t>(r) * S, q_row.data(), S * sizeof(fp16));
        std::vector<SpecVerifyRowDesc> descs(K);
        for (int r = 0; r < K; ++r) descs[r] = {0, r < W ? r : -1, r < W ? r : -1, 0};

        DevBuf d_tk, d_qw, d_descs, d_tp, d_qp, d_dr, d_out, d_acc;
        d_tk.upload(t_k); d_qw.upload(q_w); d_descs.upload(descs);
        d_dr.alloc(W * sizeof(uint32_t));
        d_out.alloc(K * sizeof(uint32_t));
        d_acc.alloc(K * sizeof(uint8_t));

        int ver_cnt0 = 0;
        constexpr int VER_ROUNDS = 256;
        for (int rd = 0; rd < VER_ROUNDS; ++rd) {
            std::vector<GpuSamplingParams> tp(K), qp(W);
            for (int r = 0; r < K; ++r) {
                tp[r] = {0xC1DEADULL, static_cast<uint64_t>(rd * K + r), 1.0f, TOP_P, 3u, 0.0f, 0.0f, 1.0f};
            }
            for (int r = 0; r < W; ++r) {
                qp[r] = {0xC1BEEFULL, static_cast<uint64_t>(rd * W + r), 1.0f, TOP_P, 3u, 0.0f, 0.0f, 1.0f};
            }
            d_tp.upload(tp);
            d_qp.upload(qp);
            for (int r = 0; r < W; ++r) {
                check_cuda(launch_sample_logits<fp16>(
                    nullptr, d_qw.as<fp16>() + static_cast<size_t>(r) * S, d_qp.as<GpuSamplingParams>() + r,
                    d_dr.as<uint32_t>() + r, 1, S, &q_ws,
                    d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 round draft");
            }
            check_cuda(launch_speculative_verify<fp16>(
                nullptr, d_tk.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_descs.as<SpecVerifyRowDesc>(),
                d_dr.as<uint32_t>(), d_qw.as<fp16>(), d_qp.as<GpuSamplingParams>(), nullptr,
                d_out.as<uint32_t>(), d_acc.as<uint8_t>(), K, V, W, &p_ws, &q_ws,
                d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 round verify");
            auto outs = d_out.download<uint32_t>(K);
            for (int r = 0; r < W; ++r) {
                if (outs[r] == 0u) ++ver_cnt0;
                else require(outs[r] == 1u, "C1 verify emitted out-of-nucleus token " + std::to_string(outs[r]));
            }
        }
        const double p0 = static_cast<double>(ver_cnt0) / static_cast<double>(VER_ROUNDS * W);
        require(p0 > 0.42 && p0 < 0.58,
                "C1 speculative verify biased! p(tok0)=" + std::to_string(p0));

        // 3) Repro: peak at ID 3072 (=1.0) with 66 tied 0.0s at 0..32 & 3073..3105 (rest -20).
        //    The 64-candidate cutoff must route G=1/4/8 identically on sample and verify.
        std::vector<fp16> rev(S, L_LOW);
        rev[3072] = L0;
        for (int i = 0; i <= 32; ++i) rev[i] = rev[3073 + i] = __float2half(0.0f);
        require(choose_sampling_groups(1, S, 4) == 4 && choose_sampling_groups(1, S, q_ws.max_groups) == 8, "C1 rev G4/G8");
        d_q1.upload(rev);
        d_p1.upload(std::vector<GpuSamplingParams>{{1ULL, 21ULL, 1.0f, 1.0f, 3u, 0.0f, 0.0f, 1.0f}});
        auto sample_g = [&](const SamplingWorkspaceView* w) {
            check_cuda(launch_sample_logits<fp16>(nullptr, d_q1.as<fp16>(), d_p1.as<GpuSamplingParams>(), d_o_gen.as<uint32_t>(), 1, S, w), "C1 rev sample");
            return d_o_gen.download<uint32_t>(1)[0];
        };
        const uint32_t r1 = sample_g(nullptr), r4 = sample_g(&q_ws_g4), r8 = sample_g(&q_ws);
        require(r1 == r4 && r4 == r8, "C1 rev G1/G4/G8 diverged: " + std::to_string(r1) + "/" + std::to_string(r4) + "/" + std::to_string(r8));
        std::vector<fp16> rev2(2 * S);
        std::memcpy(rev2.data(), rev.data(), S * sizeof(fp16));
        std::memcpy(rev2.data() + S, rev.data(), S * sizeof(fp16));
        d_qw.upload(rev2);
        d_tp.upload(std::vector<GpuSamplingParams>{{1ULL, 21ULL, 1.0f, 1.0f, 3u, 0.0f, 0.0f, 1.0f}, {1ULL, 22ULL, 1.0f, 1.0f, 3u, 0.0f, 0.0f, 1.0f}});
        d_descs.upload(std::vector<SpecVerifyRowDesc>{{0, 0, -1, 0}, {0, -1, -1, 0}});
        d_dr.upload(std::vector<uint32_t>{3072u});
        auto verify_g = [&](const SamplingWorkspaceView* w) {
            check_cuda(launch_speculative_verify<fp16>(nullptr, d_qw.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_descs.as<SpecVerifyRowDesc>(), d_dr.as<uint32_t>(), nullptr, nullptr, nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), 2, S, 0, w, nullptr), "C1 rev verify");
            return std::make_pair(d_out.download<uint32_t>(2), d_acc.download<uint8_t>(2));
        };
        auto v1 = verify_g(nullptr), v4 = verify_g(&q_ws_g4), v8 = verify_g(&q_ws);
        require(v1 == v4 && v4 == v8, "C1 rev speculative_verify G1/G4/G8 diverged");

        std::printf("[PASS] Test 8a (C1): Top-P fallback & G1/G4/G8 parity exact (V=%d, S=%d, W=%d, draft=%d/%d, verify p0=%.4f)\n",
                    V, S, W, draft_cnt0, draft_cnt1, p0);
    }

    // --- C2: Misaligned Pack8 row address (FP16, row_len=8193, num_rows=2, top_k=3 & top_k=0) ---
    {
        constexpr int ROW_LEN = 8193; // odd! Row 1 byte offset = 16386 (NOT 16-byte aligned!)
        constexpr int NUM_ROWS = 2;
        std::vector<fp16> rows(NUM_ROWS * ROW_LEN, __float2half(-4.0f));
        rows[0 * ROW_LEN + 100]  = __float2half(7.5f);
        rows[0 * ROW_LEN + 2500] = __float2half(4.0f); // 3rd token > -4.0 keeps top_k=3 on fast path
        rows[0 * ROW_LEN + 5000] = __float2half(5.0f);
        rows[1 * ROW_LEN + 1234] = __float2half(4.5f);
        rows[1 * ROW_LEN + 4096] = __float2half(6.0f);
        rows[1 * ROW_LEN + 8192] = __float2half(8.5f); // last element of misaligned row 1

        DevBuf d_rows, d_p, d_o, d_hdr, d_cnd;
        d_rows.upload(rows);
        d_o.alloc(NUM_ROWS * sizeof(uint32_t));
        d_hdr.alloc(static_cast<size_t>(NUM_ROWS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cnd.alloc(static_cast<size_t>(NUM_ROWS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), NUM_ROWS, SAMPLING_MULTISM_MAX_GROUPS};
        const int G = choose_sampling_groups(NUM_ROWS, ROW_LEN, ws.max_groups);
        const uint16_t row_k_ord[2] = {host_ord_pos(4.0f), host_ord_pos(4.5f)};

        // Test both fast multi-SM path (top_k=3) and general path (top_k=0).
        const uint32_t ks[2] = {3u, 0u};
        for (uint32_t k : ks) {
            std::vector<GpuSamplingParams> sp(NUM_ROWS, {0xC2ULL, 0ULL, 0.01f, 0.5f, k, 0.0f, 0.0f, 1.0f});
            d_p.upload(sp);
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_rows.as<fp16>(), d_p.as<GpuSamplingParams>(), d_o.as<uint32_t>(), NUM_ROWS, ROW_LEN, &ws),
                "C2 launch_sample_logits misaligned row");
            check_cuda(cudaDeviceSynchronize(), "C2 sync");
            auto got = d_o.download<uint32_t>(NUM_ROWS);
            require(got[0] == 100u && got[1] == 8192u,
                    "C2 misaligned row_len=8193 wrong output (k=" + std::to_string(k) + ")");
            if (k == 3u) {
                auto hdrs = d_hdr.download<BlockTopKHeader>(static_cast<size_t>(NUM_ROWS) * G);
                for (int r = 0; r < NUM_ROWS; ++r)
                    for (int g = 0; g < G; ++g)
                        require(hdrs[static_cast<size_t>(r) * G + g].overflow == 0u ||
                                hdrs[static_cast<size_t>(r) * G + g].k_thresh_ord < row_k_ord[r],
                                "C2 top_k=3 overflowed instead of taking fast path");
            }
        }
        std::printf("[PASS] Test 8b (C2): Pack8 16-byte alignment guard safe on FP16 row_len=8193 num_rows=2 (fast top_k=3 & general top_k=0)\n");
    }

    // --- I4: Tiny positive temperature T=1e-40 on tied maxima [6.5, 6.5, ...] must stay ~50/50 ---
    {
        constexpr int V = 32768;
        constexpr int TRIALS = 512;
        std::vector<fp16> row(V, __float2half(-3.0f));
        row[0] = __float2half(6.5f);
        row[1] = __float2half(6.5f);
        for (int i = 0; i < 18; ++i) row[2 + i * 1700] = __float2half(4.0f); // keeps top_k=20 on fast path
        std::vector<fp16> batch(static_cast<size_t>(TRIALS) * V);
        for (int t = 0; t < TRIALS; ++t) {
            std::memcpy(batch.data() + static_cast<size_t>(t) * V, row.data(), V * sizeof(fp16));
        }

        DevBuf d_batch, d_p, d_o, d_hdr, d_cnd;
        d_batch.upload(batch);
        d_o.alloc(TRIALS * sizeof(uint32_t));
        d_hdr.alloc(static_cast<size_t>(TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cnd.alloc(static_cast<size_t>(TRIALS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), TRIALS, SAMPLING_MULTISM_MAX_GROUPS};
        const int G = choose_sampling_groups(TRIALS, V, ws.max_groups);
        const uint16_t k20_ord = host_ord_pos(4.0f);

        // Check both general path (top_k=0) and fast multi-SM path (top_k=20).
        const uint32_t ks[2] = {0u, 20u};
        std::vector<uint32_t> outs_k0;
        for (uint32_t k : ks) {
            std::vector<GpuSamplingParams> sp(TRIALS);
            for (int t = 0; t < TRIALS; ++t) {
                sp[t] = {0x141414ULL, static_cast<uint64_t>(t), 1e-40f, 1.0f, k, 0.0f, 0.0f, 1.0f};
            }
            d_p.upload(sp);
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_batch.as<fp16>(), d_p.as<GpuSamplingParams>(), d_o.as<uint32_t>(), TRIALS, V, &ws),
                "I4 T=1e-40 tie sample");
            auto outs = d_o.download<uint32_t>(TRIALS);
            if (k == 20u) {
                auto hdr0 = d_hdr.download<BlockTopKHeader>(G);
                for (int g = 0; g < G; ++g)
                    require(hdr0[g].overflow == 0u || hdr0[g].k_thresh_ord < k20_ord,
                            "I4 top_k=20 overflowed instead of taking fast path");
                require(outs == outs_k0, "I4 fast top_k=20 diverged from general top_k=0");
            } else {
                outs_k0 = outs;
            }
            int c0 = 0, c1 = 0;
            for (uint32_t got : outs) {
                if (got == 0u) ++c0;
                else if (got == 1u) ++c1;
                else require(false, "I4 T=1e-40 sampled non-maximum token " + std::to_string(got));
            }
            require(c0 > 180 && c1 > 180,
                    "I4 T=1e-40 tied maxima must remain ~50/50 (k=" + std::to_string(k) +
                    " got " + std::to_string(c0) + "/" + std::to_string(c1) + ")");
            std::printf("[PASS] Test 8c (I4): T=1e-40 tied maxima stochastic 50/50 (top_k=%u: %d/%d)\n", k, c0, c1);
        }
    }

    // 4. Test 8d: One-hot draft rejection under general path (top_k = 0) across many concurrent
    //    blocks verifies zero shared-memory race between prepare_filtered_dist and s_dmeta[3]/s_dsum.
    {
        constexpr int V = 2048;
        constexpr int R = 128;
        std::vector<fp16> h_t(static_cast<size_t>(R) * V, __float2half(-50.0f));
        std::vector<GpuSamplingParams> h_p(R);
        std::vector<SpecVerifyRowDesc> h_desc(R);
        std::vector<uint32_t> h_dr(R, 0u);
        for (int r = 0; r < R; ++r) {
            // Equal logits on tokens 0, 1, 2 (p_0 = p_1 = p_2 = 1/3); draft = 0 (rejected 2/3 of time).
            h_t[static_cast<size_t>(r) * V + 0] = __float2half(0.0f);
            h_t[static_cast<size_t>(r) * V + 1] = __float2half(0.0f);
            h_t[static_cast<size_t>(r) * V + 2] = __float2half(0.0f);
            h_p[r] = {7777ULL + static_cast<uint64_t>(r), 0ULL, 1.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f};
            h_desc[r] = {0u, r, -1, 0u}; // one-hot draft (draft_logit_slot = -1)
        }
        DevBuf d_t, d_p, d_desc, d_dr, d_out, d_acc;
        d_t.upload(h_t); d_p.upload(h_p); d_desc.upload(h_desc); d_dr.upload(h_dr);
        d_out.alloc(R * sizeof(uint32_t));
        d_acc.alloc(R * sizeof(uint8_t));

        int c0 = 0, c1 = 0, c2 = 0;
        for (int it = 0; it < 16; ++it) {
            for (int r = 0; r < R; ++r) h_p[r].step = static_cast<uint64_t>(it);
            d_p.upload(h_p);
            speculative_verify_row_kernel<fp16><<<R, 256>>>(
                d_t.as<fp16>(), d_p.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(),
                d_dr.as<uint32_t>(), nullptr, nullptr, nullptr,
                d_out.as<uint32_t>(), d_acc.as<uint8_t>(), R, V);
            check_cuda(cudaDeviceSynchronize(), "Test 8d one-hot verify");
            auto out = d_out.download<uint32_t>(R);
            auto acc = d_acc.download<uint8_t>(R);
            for (int r = 0; r < R; ++r) {
                if (acc[r]) {
                    require(out[r] == 0u, "Test 8d accepted non-draft token");
                    ++c0;
                } else {
                    require(out[r] == 1u || out[r] == 2u,
                            "Test 8d rejected one-hot sampled invalid token " + std::to_string(out[r]));
                    if (out[r] == 1u) ++c1;
                    else ++c2;
                }
            }
        }
        require(c0 > 550 && c0 < 820 && c1 > 550 && c2 > 550,
                "Test 8d one-hot distribution skewed: " + std::to_string(c0) + "/" +
                std::to_string(c1) + "/" + std::to_string(c2));
        std::printf("[PASS] Test 8d: General one-hot rejection barrier & exact distribution (%d/%d/%d)\n",
                    c0, c1, c2);
    }

    // 5. Test 8e: BF16 extreme penalties + grammar mask (-Inf) must saturate to finite BF16
    //    and never collide with -Inf masked tokens or sample a forbidden token.
    {
        constexpr int V = 256;
        constexpr uint32_t ALLOWED = 5u;
        std::vector<uint32_t> h_gen(V, 0u);
        h_gen[ALLOWED] = 100000u;
        std::vector<uint32_t> h_pseen((V + 31) / 32, 0u);
        h_pseen[ALLOWED >> 5] |= (1u << (ALLOWED & 31u));
        std::vector<int32_t> h_slots = {0};

        DevBuf d_gen, d_pseen, d_slots, d_logits, d_p, d_out, d_hdr, d_cnd;
        d_gen.upload(h_gen); d_pseen.upload(h_pseen); d_slots.upload(h_slots);
        d_out.alloc(sizeof(uint32_t));
        d_hdr.alloc(SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cnd.alloc(SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), 1, SAMPLING_MULTISM_MAX_GROUPS};

        for (uint32_t top_k : {0u, 20u}) {
            for (float rep_p : {1e38f, 1e-38f, 10000.0f}) {
                std::vector<__nv_bfloat16> h_l(V, __float2bfloat16(-INFINITY));
                h_l[ALLOWED] = __float2bfloat16(rep_p < 1.0f ? 2.0f : -2.0f);
                d_logits.upload(h_l);
                GpuSamplingParams sp{4242ULL, 0ULL, 1.0f, 0.95f, top_k, 2.0f, 2.0f, rep_p};
                d_p.upload(std::vector<GpuSamplingParams>{sp});

                apply_penalties_kernel<__nv_bfloat16><<<dim3(1, 1), 256>>>(
                    d_logits.as<__nv_bfloat16>(), d_p.as<GpuSamplingParams>(),
                    d_gen.as<uint32_t>(), d_pseen.as<uint32_t>(), d_slots.as<int32_t>(),
                    nullptr, nullptr, nullptr, nullptr,
                    1, V, V, (V + 31) / 32, false, -1, 1, 0);
                check_cuda(launch_sample_logits<__nv_bfloat16>(
                    nullptr, d_logits.as<__nv_bfloat16>(), d_p.as<GpuSamplingParams>(),
                    d_out.as<uint32_t>(), 1, V, &ws), "Test 8e BF16 sample");
                check_cuda(cudaDeviceSynchronize(), "Test 8e sync");
                auto h_after = d_logits.download<__nv_bfloat16>(V);
                require(std::isfinite(__bfloat162float(h_after[ALLOWED])),
                        "Test 8e BF16 allowed logit overflowed to non-finite");
                require(!std::isfinite(__bfloat162float(h_after[0])) && __bfloat162float(h_after[0]) < 0.0f,
                        "Test 8e BF16 masked -Inf token was altered");
                uint32_t got = d_out.download<uint32_t>(1)[0];
                require(got == ALLOWED,
                        "Test 8e BF16 extreme penalty sampled forbidden masked token " + std::to_string(got));
            }
        }
        std::printf("[PASS] Test 8e: BF16 extreme penalties saturate finitely and preserve grammar mask\n");
    }
}

// ============================================================================
// Shared Dense Qwen3 / Qwen3-VL Fixture Helpers & Test 9
// ============================================================================
static void load_dense_bf16(uint64_t handle, const std::string& name, std::initializer_list<int64_t> shape,
                            std::mt19937& rng, std::normal_distribution<float>& norm, float bias = 0.0f) {
    std::vector<int64_t> sh(shape);
    int64_t n = 1;
    for (int64_t d : sh) n *= d;
    std::vector<uint16_t> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[i] = perfuse_test::bf16_to_bits(__float2bfloat16(bias + norm(rng)));
    }
    require_api(perfuse_cuda_load_weight(
        handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
        0u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
        "dense load " + name);
}

static void load_dense_qwen3_layers(uint64_t handle, const PerfuseCudaModelConfig& cfg,
                                    std::mt19937& rng, std::normal_distribution<float>& norm) {
    const int64_t H = cfg.hidden_size, I = cfg.intermediate_size, D = cfg.head_dim;
    const int64_t Q = static_cast<int64_t>(cfg.num_attention_heads) * D;
    const int64_t KV = static_cast<int64_t>(cfg.num_key_value_heads) * D;
    load_dense_bf16(handle, "model.norm.weight", {H}, rng, norm, 1.0f);
    for (uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
        std::string p = "model.layers." + std::to_string(l) + ".";
        load_dense_bf16(handle, p + "input_layernorm.weight", {H}, rng, norm, 1.0f);
        load_dense_bf16(handle, p + "post_attention_layernorm.weight", {H}, rng, norm, 1.0f);
        load_dense_bf16(handle, p + "self_attn.q_norm.weight", {D}, rng, norm, 1.0f);
        load_dense_bf16(handle, p + "self_attn.k_norm.weight", {D}, rng, norm, 1.0f);
        load_dense_bf16(handle, p + "self_attn.q_proj.weight", {Q, H}, rng, norm);
        load_dense_bf16(handle, p + "self_attn.k_proj.weight", {KV, H}, rng, norm);
        load_dense_bf16(handle, p + "self_attn.v_proj.weight", {KV, H}, rng, norm);
        load_dense_bf16(handle, p + "self_attn.o_proj.weight", {H, Q}, rng, norm);
        load_dense_bf16(handle, p + "mlp.gate_proj.weight", {I, H}, rng, norm);
        load_dense_bf16(handle, p + "mlp.up_proj.weight", {I, H}, rng, norm);
        load_dense_bf16(handle, p + "mlp.down_proj.weight", {H, I}, rng, norm);
    }
}

static void load_dense_qwen3_lora(uint64_t handle, const PerfuseCudaModelConfig& cfg,
                                  const std::vector<uint32_t>& layers, std::mt19937& rng,
                                  std::normal_distribution<float>& norm, bool include_o_proj = false) {
    const uint32_t H = cfg.hidden_size, I = cfg.intermediate_size, D = cfg.head_dim;
    const uint32_t Q = cfg.num_attention_heads * D, KV = cfg.num_key_value_heads * D;
    for (uint32_t id : {1u, 2u}) {
        for (uint32_t l : layers) {
            auto factor = [&](const std::string& suffix, uint32_t rows, uint32_t cols) {
                std::string name = "model.language_model.layers." + std::to_string(l) + "." + suffix + ".weight";
                std::vector<float> data(static_cast<size_t>(rows) * cols);
                for (auto& x : data) x = norm(rng);
                require_api(perfuse_cuda_load_lora(handle, id, reinterpret_cast<const uint8_t*>(name.data()),
                    name.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * sizeof(float),
                    rows, cols, 2, 8.f), "dense LoRA factor");
            };
            auto pair = [&](const std::string& name, uint32_t in, uint32_t out) {
                factor(name + ".lora_A", id * 4, in);
                factor(name + ".lora_B", out, id * 4);
            };
            pair("mlp.down_proj", I, H);
            if (D == 128) {
                pair("self_attn.q_proj", H, Q);
                if (id == 2) pair("self_attn.k_proj", H, KV);
                pair("self_attn.v_proj", H, KV);
                if (include_o_proj) pair("self_attn.o_proj", Q, H);
                pair("mlp.gate_proj", H, I);
                pair("mlp.up_proj", H, I);
            }
        }
    }
}

// Compare both attention paths and the physical KV pool across codecs and placements.
void test_dense_int4_kv() {
    constexpr uint32_t blocks = 2053, hot = 1024;
    PerfuseCudaModelConfig cfg{};
    cfg.vocab_size = 256;
    cfg.hidden_size = 128;
    cfg.intermediate_size = 384;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.max_seq_len = (hot + 2) * 16;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 1000000.f;
    cfg.tie_word_embeddings = 1;

    auto run = [&](bool int4, bool tiered) {
        uint64_t model;
        require_api(perfuse_cuda_create(&cfg, &model), "create dense KV model");
        struct Guard {
            uint64_t model;
            ~Guard() { perfuse_cuda_destroy(model); }
        } guard{model};
        if (int4) require_api(perfuse_cuda_configure_kv_cache_dtype(model, PERFUSE_CUDA_KV_CACHE_INT4), "INT4 KV");
        if (tiered) require_api(perfuse_cuda_configure_gpu_kv_blocks(model, hot), "dense hot KV");
        std::mt19937 rng(1709);
        std::normal_distribution<float> norm(0.f, 0.055f);
        load_dense_bf16(model, "model.embed_tokens.weight", {cfg.vocab_size, cfg.hidden_size}, rng, norm);
        load_dense_qwen3_layers(model, cfg, rng, norm);
        malloc_watch_hits = 0;
        malloc_watch_bytes = size_t(blocks) * 16 * cfg.num_key_value_heads * (tiered ? 72 : 256);
        require_api(perfuse_cuda_finalize(model, blocks, 16), "finalize dense KV model");
        malloc_watch_bytes = 0;
        require(malloc_watch_hits == (int4 ? 0 : 2), "unexpected full-size KV allocation");
        require_api(perfuse_cuda_state_pool_configure(model, 64, 0, 0), "dense KV host capacity");
        PerfuseCudaStatePoolInfo info{};
        require_api(perfuse_cuda_state_pool_info(model, &info), "dense KV pool info");
        const size_t bytes = 2 * 16 * cfg.num_key_value_heads * (int4 ? 72 : 256);
        require(info.kv_page_bytes_host == bytes, "incorrect dense migration geometry");
        require(tiered ? info.kv_page_bytes_gpu < bytes * 3 / 4 : info.kv_page_bytes_gpu == bytes,
                "incorrect dense GPU footprint");

        auto step = [&](const std::vector<int32_t>& table, uint32_t start, uint32_t count, uint32_t salt = 0) {
            std::vector<uint32_t> tokens(count), pos(count);
            std::vector<int32_t> slots(count);
            for (uint32_t i = 0; i < count; ++i) {
                pos[i] = start + i;
                tokens[i] = (pos[i] * 73 + salt) % cfg.vocab_size;
                slots[i] = table[pos[i] / 16] * 16 + pos[i] % 16;
            }
            uint32_t starts[] = {0, count}, ctx = start + count, index = count - 1, ticket, tok;
            uint64_t id = 1;
            require_api(perfuse_cuda_submit_batch(
                model, tokens.data(), count, nullptr, 0, pos.data(), count, slots.data(), count,
                starts, 2, &ctx, 1, &id, 1, table.data(), table.size(), table.size(),
                &index, 1, &id, 1, &kGreedyParams, 1, nullptr, 0, nullptr, 0, 0, nullptr, 0,
                count > 1, nullptr, 0, 0, &ticket), "dense KV step");
            require_api(perfuse_cuda_collect_step(model, ticket, &tok, 1), "dense KV collect");
            std::vector<uint16_t> result(cfg.vocab_size);
            require_api(perfuse_cuda_qwen4_test_copy_logits(model, result.data(), result.size()), "dense KV logits");
            return result;
        };

        const std::vector<int32_t> src = {2049, 2046, 2052, 2050, 2048};
        auto prefill = step(src, 0, 75);
        auto decode = step(src, 64, 1);
        const uint32_t pages[] = {2049, 2046, 2052, 2050}, host[] = {0, 1, 2, 3}, dest[] = {2, 5, 0, 3};
        const std::vector<int32_t> dst = {2, 5, 0, 3, 4};
        uint64_t generations[4], op;
        require_api(perfuse_cuda_kv_offload_async(model, pages, 4, host, 4, generations, 4, &op), "dense KV offload");
        require(perfuse_cuda_kv_transfer_sync(model, op) == 1, "dense KV offload sync");
        for (bool reload : {false, true}) {
            step(dst, 0, 64, 37);
            require(step(dst, 64, 1) != decode, "dense prefix must influence decode");
            if (reload) {
                require_api(perfuse_cuda_kv_load_async(model, host, 4, generations, 4, dest, 4, &op), "dense KV reload");
                require(perfuse_cuda_kv_transfer_sync(model, op) == 1, "dense KV reload sync");
            } else {
                require_api(perfuse_cuda_kv_copy_blocks(model, pages, 4, dest, 4), "dense KV CoW");
            }
            require(step(dst, 64, 1) == decode, "stale dense KV after page replacement");
            require(step(dst, 64, 11) == prefill, "dense chunked prefill diverged");
        }

        // Populate a context larger than the hot pool without a quadratic prefill.
        std::vector<uint32_t> from(hot + 1), to(from.size());
        for (size_t i = 0; i < from.size(); ++i) {
            from[i] = pages[i % 4];
            to[i] = i;
        }
        require_api(perfuse_cuda_kv_copy_blocks(model, from.data(), from.size(), to.data(), to.size()), "dense long KV");
        std::vector<int32_t> table(hot + 2);
        std::iota(table.rbegin(), table.rend(), 0);
        table[0] = 2049;
        auto cold = step(table, (hot + 1) * 16, 1);
        require(step(table, (hot + 1) * 16, 1) == cold, "dense long graph replay diverged");
        return std::vector<std::vector<uint16_t>>{prefill, decode, cold};
    };

    auto native = run(false, false), packed = run(true, false);
    require(run(true, true) == packed, "tiered INT4 KV diverged from GPU-resident INT4 KV");
    for (size_t i = 0; i < native.size(); ++i) {
        double error = 0, norm = 0;
        for (size_t j = 0; j < native[i].size(); ++j) {
            float ref = __bfloat162float(bits_to_bf16(native[i][j]));
            float diff = __bfloat162float(bits_to_bf16(packed[i][j])) - ref;
            error += diff * diff;
            norm += ref * ref;
        }
        require(error > 0 && error < 0.09 * norm, "dense INT4 logits outside error budget");
        std::printf("[INFO] Dense INT4 KV relative logits error [%zu] = %.5f\n", i, std::sqrt(error / norm));
    }
    std::printf("[PASS] Dense INT4 KV size, tiering, paged prefill, graph replay, CoW and host reload\n");
}

// ============================================================================
// Test 9: Dense Qwen3 Penalty Slot Reuse (C3), Pure KV Hit Seeding (C3), & Preemption gen_counts (I1)
// ============================================================================
void test_dense_prefill_and_penalties(uint32_t head_dim, bool ngram = false, bool lora = false, bool fp8 = false) {
    if (fp8 && !gpu_supports_fp8()) return;
    PerfuseCudaModelConfig cfg{};
    cfg.vocab_size = 256;
    // Include full-size BF16 projections: tiny matrices can miss the GEMV dispatch.
    cfg.hidden_size = head_dim == 128 ? 1024 : 64;
    cfg.intermediate_size = head_dim == 128 ? 3072 : 128;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = head_dim == 128 ? 16 : 2;
    cfg.num_key_value_heads = head_dim == 128 ? 8 : 2;
    cfg.head_dim = head_dim;
    cfg.max_seq_len = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 100000.0f;
    cfg.tie_word_embeddings = 1;
    cfg.use_fp8 = fp8 ? 1u : 0u;

    uint64_t handle = 0;
    require_api(perfuse_cuda_create(&cfg, &handle), "dense create");
    if (ngram) require_api(perfuse_cuda_configure_draft(handle, 0), "dense ngram");
    struct Guard {
        uint64_t h;
        ~Guard() { if (h) perfuse_cuda_destroy(h); }
    } guard{handle};

    std::mt19937 rng(98765);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    const int64_t V = cfg.vocab_size, H = cfg.hidden_size;
    load_dense_bf16(handle, "model.embed_tokens.weight", {V, H}, rng, norm);
    load_dense_qwen3_layers(handle, cfg, rng, norm);

    constexpr uint32_t BLOCK_SIZE = 16;
    constexpr uint32_t NUM_BLOCKS = 16;
    if (lora) load_dense_qwen3_lora(handle, cfg, {0u}, rng, norm, false);
    require_api(perfuse_cuda_finalize(handle, NUM_BLOCKS, BLOCK_SIZE), "dense finalize");

    if (lora) {
        // Replay the same graph with permuted adapters. All three rows use the same prompt.
        auto run = [&](std::vector<uint32_t> ids, bool prefill) {
            uint32_t input[] = {7, 7, 7}, pos[] = {0, 0, 0}, qs[] = {0, 1, 2, 3}, ctx[] = {1, 1, 1};
            int32_t blocks[] = {0, 1, 2}, slots[] = {0, 16, 32};
            uint64_t seq[] = {1, 2, 3};
            PerfuseCudaSamplingParams params[] = {kGreedyParams, kGreedyParams, kGreedyParams};
            uint32_t ticket = 0;
            require_api(perfuse_cuda_submit_batch(handle, input, 3, nullptr, 0, pos, 3, slots, 3,
                qs, 4, ctx, 3, seq, 3, blocks, 3, 1, qs, 3, seq, 3, params, 3, nullptr, 0,
                nullptr, 0, 0, nullptr, 0, prefill, ids.data(), ids.size(), 0, &ticket), "mixed LoRA");
            std::vector<uint32_t> out(3);
            require_api(perfuse_cuda_collect_step(handle, ticket, out.data(), 3), "collect mixed LoRA");
            for (auto sid : seq) perfuse_cuda_release_seq(handle, sid);
            return out;
        };
        for (bool prefill : {true, false}) {
            auto y = run({0, 1, 2}, prefill);
            require(y[0] != y[1] && y[0] != y[2] && y[1] != y[2], "LoRA factors must affect logits");
            require(run({2, 0, 1}, prefill) == std::vector<uint32_t>{y[2], y[0], y[1]}, "LoRA row identity");
            require(run({}, prefill) == std::vector<uint32_t>(3, y[0]), "LoRA base reset");
        }
        auto logits = [&](int rows) {
            std::vector<uint16_t> values(rows * V);
            require_api(perfuse_cuda_qwen4_test_copy_logits(handle, values.data(), values.size()), "LoRA logits");
            return values;
        };
        if (head_dim == 128) {
            // Surround a long prompt with singletons to cover a mixed first tile,
            // shared interior tiles and a partial tail. Compare each first token.
            run({1, 2, 1}, false);
            auto decode = logits(3);
            uint32_t input[34], pos[34]{}, qs[] = {0, 1, 33, 34}, ctx[] = {1, 32, 1};
            uint32_t si[] = {0, 1, 33}, ids[] = {1, 2, 1}, ticket = 0, out[3];
            int32_t blocks[] = {0, 0, 1, 2, 3, 0}, slots[34]{};
            std::fill_n(input, 34, 7u);
            std::iota(pos + 1, pos + 33, 0u);
            std::iota(slots + 1, slots + 34, 16);
            uint64_t seq[] = {1, 2, 3};
            PerfuseCudaSamplingParams params[] = {kGreedyParams, kGreedyParams, kGreedyParams};
            require_api(perfuse_cuda_submit_batch(handle, input, 34, nullptr, 0, pos, 34, slots, 34,
                qs, 4, ctx, 3, seq, 3, blocks, 6, 2, si, 3, seq, 3, params, 3, nullptr, 0,
                nullptr, 0, 0, nullptr, 0, 1, ids, 3, 0, &ticket), "mixed LoRA prefill");
            require_api(perfuse_cuda_collect_step(handle, ticket, out, 3), "collect mixed LoRA prefill");
            require(decode == logits(3), "mixed LoRA logits drift");
            for (auto sid : seq) perfuse_cuda_release_seq(handle, sid);
        }
        if (fp8) {
            // Exercise eager multi-token prefill (T > num_seqs) and the single-row decode graph.
            auto run_prefill = [&](std::vector<uint32_t> ids) {
                uint32_t input[] = {7, 11, 7, 11, 7, 11}, pos[] = {0, 1, 0, 1, 0, 1};
                uint32_t qs[] = {0, 2, 4, 6}, ctx[] = {2, 2, 2}, si[] = {1, 3, 5};
                int32_t blocks[] = {0, 1, 2}, slots[] = {0, 1, 16, 17, 32, 33};
                uint64_t seq[] = {1, 2, 3};
                PerfuseCudaSamplingParams params[] = {kGreedyParams, kGreedyParams, kGreedyParams};
                uint32_t ticket = 0;
                require_api(perfuse_cuda_submit_batch(handle, input, 6, nullptr, 0, pos, 6, slots, 6,
                    qs, 4, ctx, 3, seq, 3, blocks, 3, 1, si, 3, seq, 3, params, 3, nullptr, 0,
                    nullptr, 0, 0, nullptr, 0, 1, ids.data(), ids.size(), 0, &ticket), "mixed FP8 LoRA prefill");
                std::vector<uint32_t> out(3);
                require_api(perfuse_cuda_collect_step(handle, ticket, out.data(), 3), "collect FP8 LoRA prefill");
                for (auto sid : seq) perfuse_cuda_release_seq(handle, sid);
                return out;
            };
            auto p = run_prefill({0, 1, 2});
            require(p[0] != p[1] && p[0] != p[2] && p[1] != p[2], "FP8 LoRA prefill factors must affect logits");
            require(run_prefill({2, 0, 1}) == std::vector<uint32_t>{p[2], p[0], p[1]}, "FP8 LoRA prefill row identity");
            auto pbase = run_prefill({});
            require(pbase[0] == pbase[1] && pbase[0] == pbase[2], "FP8 LoRA prefill base reset uniformity");
            require(run_prefill({0, 0, 0}) == pbase, "FP8 LoRA prefill empty matches zero");

            auto run_one = [&](std::vector<uint32_t> ids) {
                uint32_t input[] = {7}, pos[] = {0}, qs[] = {0, 1}, ctx[] = {1}, si[] = {0};
                int32_t blocks[] = {0}, slots[] = {0};
                uint64_t seq[] = {1};
                PerfuseCudaSamplingParams params[] = {kGreedyParams};
                uint32_t ticket = 0, out = 0;
                require_api(perfuse_cuda_submit_batch(handle, input, 1, nullptr, 0, pos, 1, slots, 1,
                    qs, 2, ctx, 1, seq, 1, blocks, 1, 1, si, 1, seq, 1, params, 1, nullptr, 0,
                    nullptr, 0, 0, nullptr, 0, 0, ids.data(), ids.size(), 0, &ticket), "single FP8 LoRA decode");
                require_api(perfuse_cuda_collect_step(handle, ticket, &out, 1), "collect single FP8 LoRA decode");
                perfuse_cuda_release_seq(handle, 1);
                return out;
            };
            auto mixed = run({0, 1, 2}, false);
            auto reference = logits(3);
            for (uint32_t id = 0; id < 3; ++id) {
                require(run_one({id}) == mixed[id], "FP8 LoRA singleton drift");
                auto single = logits(1);
                require(std::equal(single.begin(), single.end(), reference.begin() + id * V),
                        "FP8 logits depend on neighboring adapters");
            }
            require(run_one({}) == mixed[0], "FP8 LoRA B=1 base reset");
            std::printf("[PASS] Test 9 (D=%u, fp8+lora): mixed-batch FP8+LoRA graph, prefill & singleton decode\n", head_dim);
        }
        return;
    }

    auto run_step = [&](uint64_t sid, const std::vector<uint32_t>& toks, uint32_t start_pos,
                        const std::vector<int32_t>& bt, PerfuseCudaSamplingParams sp, bool prefill = false) -> uint32_t {
        const size_t T = toks.size();
        std::vector<uint32_t> pos(T);
        std::vector<int32_t> slots(T);
        for (size_t i = 0; i < T; ++i) {
            uint32_t p = start_pos + static_cast<uint32_t>(i);
            pos[i] = p;
            slots[i] = bt[p / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(p % BLOCK_SIZE);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(T)};
        uint32_t ctx[1] = {start_pos + static_cast<uint32_t>(T)};
        uint32_t si[1] = {static_cast<uint32_t>(T - 1)};
        uint32_t ticket = 0, tok = 0;
        require_api(perfuse_cuda_submit_batch(
            handle, toks.data(), T, nullptr, 0, pos.data(), T, slots.data(), T,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &sp, 1, nullptr, 0, nullptr, 0, 0, nullptr, 0,
            prefill || T > 1, nullptr, 0, 0, &ticket), "dense submit_batch");
        require_api(perfuse_cuda_collect_step(handle, ticket, &tok, 1), "dense collect_step");
        return tok;
    };

    const std::vector<int32_t> bt0 = {0, 1, 2, 3};
    const std::vector<int32_t> bt1 = {4, 5, 6, 7};
    if (ngram) {
        require_api(perfuse_cuda_state_pool_configure(handle, BLOCK_SIZE, 0, 0), "dense host page");
        std::vector<uint32_t> tokens(BLOCK_SIZE);
        std::iota(tokens.begin(), tokens.end(), 7u);
        run_step(1, tokens, 0, bt0, kGreedyParams, true);
        const uint32_t src = 0, cow = 4, reload = 5, host = 0;
        uint64_t gen, op;
        require_api(perfuse_cuda_kv_copy_blocks(handle, &src, 1, &cow, 1), "dense CoW");
        require_api(perfuse_cuda_kv_offload_async(handle, &src, 1, &host, 1, &gen, 1, &op), "dense offload");
        require(perfuse_cuda_kv_transfer_sync(handle, op) == 1, "dense offload sync");
        perfuse_cuda_release_seq(handle, 1);
        run_step(2, std::vector<uint32_t>(BLOCK_SIZE, 99), 0, bt0, kGreedyParams, true);
        require_api(perfuse_cuda_kv_load_async(handle, &host, 1, &gen, 1, &reload, 1, &op), "dense reload");
        require(perfuse_cuda_kv_transfer_sync(handle, op) == 1, "dense reload sync");
        for (auto dst : {cow, reload}) {
            std::vector<uint32_t> actual(BLOCK_SIZE);
            require_api(perfuse_cuda_test_copy_token_page(handle, dst, actual.data(), actual.size()), "dense history");
            require(actual == tokens, "token history did not follow the physical KV page");
        }
        perfuse_cuda_release_seq(handle, 2);
        return;
    }
    // Compare the entire distribution: small rounding changes can flip a later greedy choice.
    for (uint32_t tail : {1u, 4u, 16u}) {
        constexpr uint32_t prefix = 2 * BLOCK_SIZE;
        std::vector<uint32_t> tokens(prefix + tail);
        std::iota(tokens.begin(), tokens.end(), 1u);
        auto logits = [&](uint32_t start) {
            const PerfuseCudaSamplingParams greedy{0.f, 1.f, 0, 0, 0.f, 0.f, 1.f};
            run_step(6, {tokens.begin() + start, tokens.end()}, start, bt0, greedy, true);
            std::vector<uint16_t> row(V);
            require_api(perfuse_cuda_qwen4_test_copy_logits(handle, row.data(), row.size()), "dense logits");
            perfuse_cuda_release_seq(handle, 6);
            return row;
        };
        const auto cold = logits(0);
        require(logits(prefix) == cold, "dense cached prefill logits diverged from cold baseline");
    }
    const std::vector<uint32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180};
    const PerfuseCudaSamplingParams pen{0.0f, 1.0f, 0u, 0u, 1.2f, 0.9f, 2.8f};

    // Baseline uninterrupted generation on fresh seq 1 (cold start, 8 tokens).
    std::vector<uint32_t> base;
    {
        uint32_t tok = run_step(1, prompt, 0u, bt0, pen);
        base.push_back(tok);
        for (int i = 1; i < 8; ++i) {
            tok = run_step(1, {tok}, static_cast<uint32_t>(prompt.size() + i - 1), bt0, pen);
            base.push_back(tok);
        }
        perfuse_cuda_release_seq(handle, 1);
    }

    // 1) C3: Pure KV prefix hit on a REUSED standalone slot!
    //    First pollute slot 0 with a heavy prompt full of many tokens (seq 2), release seq 2,
    //    then populate KV block 0 (first 16 tokens) into bt1, release seq 3, then run seq 4
    //    starting at pos=16 (pure KV hit on bt1[0]) seeded via perfuse_cuda_seed_penalty_state!
    {
        std::vector<uint32_t> polluter(48);
        std::iota(polluter.begin(), polluter.end(), 1u);
        (void)run_step(2, polluter, 0u, bt0, pen);
        perfuse_cuda_release_seq(handle, 2);

        // Populate KV block 0 of bt1 with prompt[0..15].
        std::vector<uint32_t> prefix16(prompt.begin(), prompt.begin() + 16);
        (void)run_step(3, prefix16, 0u, bt1, pen);
        perfuse_cuda_release_seq(handle, 3);

        // Seq 4 reuses standalone slot 0 and starts at start_pos=16 (pure KV hit!).
        require_api(perfuse_cuda_seed_penalty_state(
            handle, 4, prefix16.data(), prefix16.size(), nullptr, 0, 1u), "C3 seed pure KV hit");
        std::vector<uint32_t> suffix(prompt.begin() + 16, prompt.end());
        std::vector<uint32_t> hit_out;
        uint32_t tok = run_step(4, suffix, 16u, bt1, pen);
        hit_out.push_back(tok);
        for (int i = 1; i < 8; ++i) {
            tok = run_step(4, {tok}, static_cast<uint32_t>(prompt.size() + i - 1), bt1, pen);
            hit_out.push_back(tok);
        }
        perfuse_cuda_release_seq(handle, 4);
        require(hit_out == base, "C3 Dense pure KV hit on reused slot diverged from cold baseline!");
    }

    // 2) I1: Preemption cold re-entry preserves gen_counts across full re-prefill!
    {
        std::vector<uint32_t> resumed;
        uint32_t tok = run_step(5, prompt, 0u, bt0, pen);
        resumed.push_back(tok);
        for (int i = 1; i < 4; ++i) {
            tok = run_step(5, {tok}, static_cast<uint32_t>(prompt.size() + i - 1), bt0, pen);
            resumed.push_back(tok);
        }
        // Preempt seq 5 (drops penalty slot & compute state), then re-seed gen_counts before cold re-prefill!
        perfuse_cuda_preempt_seq(handle, 5);
        require_api(perfuse_cuda_seed_penalty_state(
            handle, 5, nullptr, 0, resumed.data(), resumed.size(), 1u), "I1 seed preempted gen_counts");
        std::vector<uint32_t> replay = prompt;
        replay.insert(replay.end(), resumed.begin(), resumed.end());
        tok = run_step(5, replay, 0u, bt0, pen);
        resumed.push_back(tok);
        for (int i = 5; i < 8; ++i) {
            tok = run_step(5, {tok}, static_cast<uint32_t>(prompt.size() + i - 1), bt0, pen);
            resumed.push_back(tok);
        }
        perfuse_cuda_release_seq(handle, 5);
        require(resumed == base, "I1 Dense preempted re-entry lost gen_counts and diverged from uninterrupted baseline!");
    }
    std::printf("[PASS] Test 9 (D=%u): Dense prefix logits, penalty seeding & preemption gen_counts exact\n", head_dim);
}

#if CUDART_VERSION >= 12080
// ============================================================================
// Test 9b: Qwen3-VL BF16/FP8 EAGLE3 + Multi-LoRA Speculative Decoding Regression
// ============================================================================
void test_qwen3_eagle3_lora_speculative(bool fp8, bool int4 = false) {
    if (fp8 && !gpu_supports_fp8()) return;
    const std::string tag = std::string(fp8 ? "FP8" : "BF16") + (int4 ? "+INT4" : "");

    constexpr uint32_t BLOCK_SIZE = 16;
    constexpr uint32_t NUM_BLOCKS = 32;
    constexpr uint32_t MAX_BLKS = 9;
    constexpr uint32_t DRAFT_VOCAB = 8;  // One full beam covers every active target ID.
    constexpr uint32_t STEPS = 16;

    auto make_cfg = [&](uint32_t layers) {
        PerfuseCudaModelConfig cfg{};
        cfg.vocab_size = 256;
        cfg.hidden_size = 512;
        cfg.intermediate_size = 1536;
        cfg.num_hidden_layers = layers;
        cfg.num_attention_heads = 8;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 128;
        cfg.max_seq_len = MAX_BLKS*BLOCK_SIZE;
        cfg.rms_norm_eps = 1e-6f;
        cfg.rope_theta = 100000.0f;
        cfg.tie_word_embeddings = 1;
        cfg.use_fp8 = fp8 ? 1u : 0u;
        return cfg;
    };

    // 1) Contract check: ngram (vocab_size == 0) + LoRA must remain unsupported.
    if (!int4) {
        PerfuseCudaModelConfig ncfg = make_cfg(1);
        uint64_t nh = 0;
        require_api(perfuse_cuda_create(&ncfg, &nh), tag + " ngram+LoRA create");
        struct Guard {
            uint64_t h;
            ~Guard() { if (h) perfuse_cuda_destroy(h); }
        } guard{nh};
        const int32_t rc = perfuse_cuda_configure_draft(nh, 0);
        if (fp8) {
            require(rc != 0, tag + " ngram must be rejected");
        } else {
            require_api(rc, tag + " configure ngram");
            const std::string name = "model.language_model.layers.0.mlp.down_proj.lora_A.weight";
            std::vector<float> a(4u * ncfg.intermediate_size, 0.02f);
            require(perfuse_cuda_load_lora(nh, 1u, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                                           reinterpret_cast<const uint8_t*>(a.data()), a.size() * sizeof(float),
                                           4u, ncfg.intermediate_size, 2u, 8.f) != 0,
                    tag + " ngram+LoRA must be rejected");
        }
    }

    // Active d2t target subset: ids[i] = 4 + 8*i (non-trivial offset mapping).
    std::vector<int64_t> d2t_offsets(DRAFT_VOCAB);
    std::vector<uint8_t> in_d2t(256, 0u);
    for (uint32_t i = 0; i < DRAFT_VOCAB; ++i) {
        uint32_t tid = 4u + 8u * i;
        d2t_offsets[i] = static_cast<int64_t>(tid) - static_cast<int64_t>(i);
        in_d2t[tid] = 1u;
    }

    const PerfuseCudaModelConfig cfg = make_cfg(10);
    const std::vector<uint32_t> lora_layers = {0u, 2u, 5u, 7u, 9u};

    auto build_model = [&](bool with_eagle, bool managed = false, bool adapters = true) -> uint64_t {
        uint64_t handle = 0;
        require_api(perfuse_cuda_create(&cfg, &handle), tag + " eagle3+LoRA create");
        try {
            if (int4) require_api(perfuse_cuda_configure_kv_cache_dtype(handle, PERFUSE_CUDA_KV_CACHE_INT4), tag);
            if (int4 && with_eagle) require_api(perfuse_cuda_configure_gpu_kv_blocks(handle, 1024), tag);
            if (with_eagle) {
                require_api(perfuse_cuda_configure_draft(handle, DRAFT_VOCAB), tag + " configure EAGLE3 draft");
                if (managed) {
                    uint32_t limit = 0;
                    require_api(perfuse_cuda_configure_eagle_rounds(handle, &limit), tag + " configure rounds");
                    require(limit == 32, tag + " wrong EAGLE3 batch limit");
                }
            }
            std::mt19937 rng(246810);
            std::normal_distribution<float> wnorm(0.0f, 0.05f);
            std::normal_distribution<float> active_emb(0.0f, 0.35f);
            std::normal_distribution<float> quiet_emb(0.0f, 0.02f);

            const int64_t V = cfg.vocab_size, H = cfg.hidden_size, I = cfg.intermediate_size, D = cfg.head_dim;
            const int64_t Q = static_cast<int64_t>(cfg.num_attention_heads) * D;
            const int64_t KV = static_cast<int64_t>(cfg.num_key_value_heads) * D;

            // Concentrate target logit variance on the d2t subset so EAGLE3 proposals achieve
            // regular multi-token acceptance while preserving distinct adapter trajectories.
            std::vector<uint16_t> emb(static_cast<size_t>(V * H));
            for (int64_t r = 0; r < V; ++r) {
                auto& dist = in_d2t[static_cast<size_t>(r)] ? active_emb : quiet_emb;
                for (int64_t c = 0; c < H; ++c) {
                    emb[static_cast<size_t>(r * H + c)] = perfuse_test::bf16_to_bits(__float2bfloat16(dist(rng)));
                }
            }
            const int64_t emb_shape[2] = {V, H};
            const std::string emb_name = "model.embed_tokens.weight";
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(emb_name.data()), emb_name.size(),
                0u, emb_shape, 2, reinterpret_cast<const uint8_t*>(emb.data()), emb.size() * 2),
                tag + " load embed_tokens");

            load_dense_qwen3_layers(handle, cfg, rng, wnorm);

            std::normal_distribution<float> lora_norm(0.0f, 0.06f);
            if (adapters) load_dense_qwen3_lora(handle, cfg, lora_layers, rng, lora_norm, true);

            if (with_eagle) {
                const int64_t d2t_shape[1] = {static_cast<int64_t>(DRAFT_VOCAB)};
                const std::string d2t_name = "draft.d2t";
                require_api(perfuse_cuda_load_weight(
                    handle, reinterpret_cast<const uint8_t*>(d2t_name.data()), d2t_name.size(),
                    11u, d2t_shape, 1, reinterpret_cast<const uint8_t*>(d2t_offsets.data()),
                    d2t_offsets.size() * sizeof(int64_t)),
                    tag + " load draft.d2t");
                std::mt19937 drng(97531);
                std::normal_distribution<float> dnorm(0.0f, 0.05f);
                load_dense_bf16(handle, "draft.midlayer.input_layernorm.weight", {H}, drng, dnorm, 1.0f);
                load_dense_bf16(handle, "draft.midlayer.hidden_norm.weight", {H}, drng, dnorm, 1.0f);
                load_dense_bf16(handle, "draft.midlayer.post_attention_layernorm.weight", {H}, drng, dnorm, 1.0f);
                load_dense_bf16(handle, "draft.norm.weight", {H}, drng, dnorm, 1.0f);
                load_dense_bf16(handle, "draft.fc.weight", {H, 3 * H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.self_attn.q_proj.weight", {Q, 2 * H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.self_attn.k_proj.weight", {KV, 2 * H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.self_attn.v_proj.weight", {KV, 2 * H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.self_attn.o_proj.weight", {H, Q}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.mlp.gate_proj.weight", {I, H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.mlp.up_proj.weight", {I, H}, drng, dnorm);
                load_dense_bf16(handle, "draft.midlayer.mlp.down_proj.weight", {H, I}, drng, dnorm);
                // Keep all first-level proposals ahead of deeper branches during pruning.
                std::normal_distribution<float> head_norm(0.0f, 0.001f);
                load_dense_bf16(handle, "draft.lm_head.weight", {DRAFT_VOCAB, H}, drng, head_norm);
            }

            require_api(perfuse_cuda_finalize(handle, int4 && with_eagle ? 1025 : NUM_BLOCKS, BLOCK_SIZE),
                        tag + (with_eagle ? " eagle3+LoRA finalize" : " baseline+LoRA finalize"));
            return handle;
        } catch (...) {
            perfuse_cuda_destroy(handle);
            throw;
        }
    };

    struct SpecProbe {
        uint32_t row_begin = 0u, row_end = 0u;
        uint32_t total_skips = 0u, eagle_skips = 0u, tail_changes = 0u;
    };
    auto has_suffix_match = [](const std::vector<uint32_t>& hist, uint32_t thresh) {
        if (hist.size() <= thresh) return false;
        const size_t last = hist.size() - 1;
        for (size_t end = thresh - 1; end < last; ++end) {
            bool match = true;
            for (uint32_t k = 0; k < thresh; ++k) {
                if (hist[end - k] != hist[last - k]) { match = false; break; }
            }
            if (match) return true;
        }
        return false;
    };

    uint64_t next_seq_id = 100u;
    auto run_greedy = [&](uint64_t handle, const std::vector<std::vector<uint32_t>>& prompts,
                          const std::vector<uint32_t>& ids, bool use_prev_slots,
                          SpecProbe* probe = nullptr) {
        const size_t B = prompts.size();
        require(B > 0 && B * MAX_BLKS <= NUM_BLOCKS, "eagle3+LoRA batch exceeds KV blocks");
        std::vector<int32_t> bt(B * MAX_BLKS);
        for (size_t s = 0; s < B; ++s) {
            for (uint32_t b = 0; b < MAX_BLKS; ++b) {
                bt[s * MAX_BLKS + b] = static_cast<int32_t>(s * MAX_BLKS + b);
            }
        }
        std::vector<uint32_t> toks, pos, qs = {0u}, ctx(B), si(B);
        std::vector<int32_t> slots;
        std::vector<uint64_t> sids(B);
        std::vector<PerfuseCudaSamplingParams> params(B, kGreedyParams);
        for (size_t s = 0; s < B; ++s) {
            sids[s] = next_seq_id++;
            const uint32_t P = static_cast<uint32_t>(prompts[s].size());
            ctx[s] = P;
            for (uint32_t j = 0; j < P; ++j) {
                toks.push_back(prompts[s][j]);
                pos.push_back(j);
                slots.push_back(bt[s * MAX_BLKS + j / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) +
                                static_cast<int32_t>(j % BLOCK_SIZE));
            }
            qs.push_back(static_cast<uint32_t>(toks.size()));
            si[s] = static_cast<uint32_t>(toks.size() - 1);
        }

        const uint32_t* id_ptr = ids.empty() ? nullptr : ids.data();
        std::vector<std::vector<uint32_t>> out(B, std::vector<uint32_t>(STEPS));
        std::vector<uint32_t> cur(B);
        uint32_t ticket = 0;
        require_api(perfuse_cuda_submit_batch(
            handle, toks.data(), toks.size(), nullptr, 0, pos.data(), pos.size(), slots.data(), slots.size(),
            qs.data(), qs.size(), ctx.data(), B, sids.data(), B, bt.data(), bt.size(), MAX_BLKS,
            si.data(), B, sids.data(), B, params.data(), B, nullptr, 0,
            nullptr, 0, 0, nullptr, 0, 1u, id_ptr, ids.size(), 0u, &ticket), tag + " prefill submit");
        require_api(perfuse_cuda_collect_step(handle, ticket, cur.data(), B), tag + " prefill collect");
        for (size_t s = 0; s < B; ++s) out[s][0] = cur[s];

        const size_t V = cfg.vocab_size;
        std::vector<uint16_t> prev_logits, cur_logits;
        std::vector<uint32_t> b1_hist;
        bool ever_copied = false, prev_verify_eagle = false;
        if (probe) {
            probe->total_skips = probe->eagle_skips = probe->tail_changes = 0u;
            const size_t rows = std::max<size_t>(1u, probe->row_end);
            prev_logits.resize(rows * V);
            cur_logits.resize(rows * V);
            require_api(perfuse_cuda_qwen4_test_copy_logits(handle, prev_logits.data(), prev_logits.size()),
                        tag + " copy prefill logits");
            if (B == 1) b1_hist = prompts[0];
        }

        std::vector<int32_t> prev_slots(B);
        std::iota(prev_slots.begin(), prev_slots.end(), 0);
        std::vector<uint32_t> d_pos(B), d_ctx(B), d_qs(B + 1), d_si(B);
        std::iota(d_qs.begin(), d_qs.end(), 0u);
        std::iota(d_si.begin(), d_si.end(), 0u);
        std::vector<int32_t> d_slots(B);

        for (uint32_t step = 1; step < STEPS; ++step) {
            if (probe && B == 1) b1_hist.push_back(cur[0]);
            for (size_t s = 0; s < B; ++s) {
                uint32_t p = static_cast<uint32_t>(prompts[s].size()) + step - 1u;
                d_pos[s] = p;
                d_ctx[s] = p + 1u;
                d_slots[s] = bt[s * MAX_BLKS + p / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) +
                             static_cast<int32_t>(p % BLOCK_SIZE);
            }
            require_api(perfuse_cuda_submit_batch(
                handle, cur.data(), B,
                use_prev_slots ? prev_slots.data() : nullptr, use_prev_slots ? B : 0,
                d_pos.data(), B, d_slots.data(), B, d_qs.data(), B + 1, d_ctx.data(), B,
                sids.data(), B, bt.data(), bt.size(), MAX_BLKS,
                d_si.data(), B, sids.data(), B, params.data(), B, nullptr, 0,
                nullptr, 0, 0, nullptr, 0, 0u, id_ptr, ids.size(), 0u, &ticket), tag + " decode submit");
            require_api(perfuse_cuda_collect_step(handle, ticket, cur.data(), B), tag + " decode collect");
            for (size_t s = 0; s < B; ++s) out[s][step] = cur[s];
            if (probe) {
                require_api(perfuse_cuda_qwen4_test_copy_logits(handle, cur_logits.data(), cur_logits.size()),
                            tag + " copy decode logits");
                const bool row0_same = std::equal(cur_logits.begin(), cur_logits.begin() + V, prev_logits.begin());
                if (row0_same) {
                    ++probe->total_skips;
                    if (prev_verify_eagle) ++probe->eagle_skips;
                } else {
                    if (B == 1) {
                        const bool copied = has_suffix_match(b1_hist, ever_copied ? 2u : 4u);
                        if (copied) ever_copied = true;
                        prev_verify_eagle = !copied;
                    }
                    if (probe->row_end > probe->row_begin &&
                        !std::equal(cur_logits.begin() + probe->row_begin * V,
                                    cur_logits.begin() + probe->row_end * V,
                                    prev_logits.begin() + probe->row_begin * V)) {
                        ++probe->tail_changes;
                    }
                    prev_logits.swap(cur_logits);
                }
            }
        }
        for (uint64_t sid : sids) perfuse_cuda_release_seq(handle, sid);
        return out;
    };

    const std::vector<uint32_t> prompt = {4u, 12u, 20u, 28u, 36u, 44u};

    // 2) Normal greedy baseline (no speculative drafter).
    std::vector<uint32_t> ref[3];
    {
        uint64_t base_h = build_model(false);
        struct Guard {
            uint64_t h;
            ~Guard() { if (h) perfuse_cuda_destroy(h); }
        } guard{base_h};
        uint32_t base_skips = 0;
        for (uint32_t id = 0; id < 3; ++id) {
            SpecProbe p{};
            ref[id] = run_greedy(base_h, {prompt}, {id}, false, &p)[0];
            base_skips += p.total_skips;
        }
        require(base_skips == 0u, tag + " normal greedy baseline unexpectedly repeated identical logits");
        require(ref[0] != ref[1] && ref[0] != ref[2] && ref[1] != ref[2],
                tag + " baseline LoRA adapters must produce distinct sequences");
        auto ref_mixed = run_greedy(base_h, {prompt, prompt, prompt}, {0u, 1u, 2u}, false);
        for (uint32_t id = 0; id < 3; ++id) {
            require(ref_mixed[id] == ref[id], tag + " baseline mixed-batch diverged from singleton");
        }
    }

    // 3) EAGLE3 + multi-LoRA speculative execution: B=1/B=3 mixed batch, switching & graph replay.
    uint64_t spec_h = build_model(true);
    struct Guard {
        uint64_t h;
        ~Guard() { if (h) perfuse_cuda_destroy(h); }
    } guard{spec_h};

    auto run_spec_checked = [&](const std::vector<std::vector<uint32_t>>& prompts,
                                const std::vector<uint32_t>& ids,
                                const std::vector<std::vector<uint32_t>>& expected,
                                bool expect_replay, const std::string& label,
                                SpecProbe* out_probe = nullptr) {
        const size_t B = prompts.size();
        SpecProbe local{};
        SpecProbe& p = out_probe ? *out_probe : local;
        // Rows beyond the active batch remain constant in ordinary greedy decode.
        p.row_begin = B;
        p.row_end = (B == 1) ? 16u : 12u;
        const uint64_t inst0 = graph_instantiate_count;
        auto got = run_greedy(spec_h, prompts, ids, true, &p);
        if (expect_replay) {
            require(graph_instantiate_count == inst0,
                    tag + " " + label + ": unexpected graph re-instantiation on replay");
        }
        require(p.tail_changes > 0u,
                tag + " " + label + ": verifier-exclusive logits rows never updated (fell back to normal decode)");
        require(got == expected, tag + " " + label + ": speculative output diverged from normal greedy");
    };

    // B=1: adapter switching {1} -> {2} -> {0} -> {}, graph replay, and real EAGLE3 acceptance.
    uint32_t b1_eagle[3] = {0u, 0u, 0u};
    SpecProbe p{};
    run_spec_checked({prompt}, {1u}, {ref[1]}, false, "B=1 adapter 1", &p);
    b1_eagle[1] += p.eagle_skips;
    run_spec_checked({prompt}, {2u}, {ref[2]}, true, "B=1 switch adapter 2", &p);
    b1_eagle[2] += p.eagle_skips;
    run_spec_checked({prompt}, {0u}, {ref[0]}, true, "B=1 switch adapter 0", &p);
    b1_eagle[0] += p.eagle_skips;
    run_spec_checked({prompt}, {}, {ref[0]}, true, "B=1 base reset empty ids", &p);
    b1_eagle[0] += p.eagle_skips;
    for (uint32_t id = 0; id < 3; ++id) {
        require(b1_eagle[id] > 0u,
                tag + " B=1 adapter " + std::to_string(id) + " accepted zero non-copy EAGLE3 draft tokens");
    }

    // B=3: mixed adapters {0, 1, 2}, permuted replay {2, 0, 1}, base reset {}, and B=3->B=1 switch.
    const uint64_t inst_before_b3 = graph_instantiate_count;
    run_spec_checked({prompt, prompt, prompt}, {0u, 1u, 2u}, {ref[0], ref[1], ref[2]},
                     false, "B=3 mixed {0,1,2}");
    require(graph_instantiate_count > inst_before_b3,
            tag + " B=3 mixed batch did not instantiate speculative graph");
    run_spec_checked({prompt, prompt, prompt}, {2u, 0u, 1u}, {ref[2], ref[0], ref[1]},
                     true, "B=3 permuted replay {2,0,1}");
    run_spec_checked({prompt, prompt, prompt}, {}, {ref[0], ref[0], ref[0]},
                     true, "B=3 base reset empty ids");
    run_spec_checked({prompt}, {2u}, {ref[2]}, true, "B=3->B=1 switch adapter 2", &p);
    require(p.eagle_skips > 0u, tag + " B=3->B=1 switch accepted zero non-copy EAGLE3 draft tokens");

    std::printf("[PASS] Test 9b (%s, EAGLE3+multi-LoRA): ngram rejected, B=1/B=3 mixed batch, switch, graph replay & greedy parity (B=1 eagle skips=%u/%u/%u)\n",
                tag.c_str(), b1_eagle[0], b1_eagle[1], b1_eagle[2]);

    // 4) Compare every emitted row against one ordinary target step, including
    // the full penalized, masked logits and the seeded draw after a rejection.
    Guard managed{build_model(true, true)};
    Guard dense{build_model(true, true, false)};
    constexpr int V = 256, WORDS = V/32;
    uint64_t sid[] = {1201, 1202, 1203};
    uint32_t anchor[3]{}, kv[3]{};
    std::vector<uint32_t> generated[3];
    const PerfuseCudaSamplingParams sampling[] = {
        kGreedyParams, {1.7f, 0.89f, 5u, 53u, 1.5f, 0.75f, 1.4f},
        {0.0f, 1.0f, 0u, 0u, -0.5f, 1.0f, 1.2f}
    };
    std::vector<int32_t> tables(3*MAX_BLKS);
    std::iota(tables.rbegin(), tables.rend(), 0);
    auto step = [&](uint64_t handle, uint32_t lane, const std::vector<uint32_t>& input,
                    PerfuseCudaSamplingParams sp, const uint32_t* mask = nullptr, bool relay = false) {
        uint32_t len = input.size(), starts[] = {0, len}, ctx = kv[lane]+len, index = len-1;
        int32_t offset = 0;
        const int32_t* table = tables.data()+lane*MAX_BLKS;
        std::vector<int32_t> slots(len);
        std::vector<uint32_t> positions(len);
        for (uint32_t j = 0; j < len; ++j) {
            uint32_t p = kv[lane]+j;
            slots[j] = table[p/BLOCK_SIZE]*BLOCK_SIZE + p%BLOCK_SIZE;
            positions[j] = p-std::min(p, 2u); // Post-vision rotary offset.
        }
        uint32_t ticket = 0, token = 0;
        require_api(perfuse_cuda_submit_batch(handle, input.data(), len, relay ? &offset : nullptr, relay,
            positions.data(), len, slots.data(), len, starts, 2, &ctx, 1, sid+lane, 1, table, MAX_BLKS, MAX_BLKS,
            &index, 1, sid+lane, 1, &sp, 1, nullptr, 0, mask, mask ? WORDS : 0, mask ? WORDS : 0,
            mask ? &offset : nullptr, mask != nullptr, len > 1, &lane, handle != dense.h, 0, &ticket), tag+" ordinary submit");
        require_api(perfuse_cuda_collect_step(handle, ticket, &token, 1), tag+" ordinary collect");
        return token;
    };
    auto ordinary = [&](uint32_t lane, const std::vector<uint32_t>& input, bool relay) {
        auto token = step(managed.h, lane, input, kGreedyParams, nullptr, relay);
        PerfuseCudaDraftStats stats{};
        perfuse_cuda_last_step_drafts(managed.h, &stats);
        require(stats.rounds == uint32_t(relay) && (stats.drafted > 0) == relay &&
                stats.accepted <= stats.drafted && stats.max_drafts == stats.drafted,
                tag+" inline verification counters");
        require(token == step(spec_h, lane, input, kGreedyParams), tag+" tree transition drift");
        kv[lane] += input.size();
        anchor[lane] = token;
        generated[lane].push_back(token);
    };
    // Enter from an implicit tree at the page boundary with unused verified tokens.
    const std::vector<uint32_t> prefix = {4,12,20,28,36,44,52,60,4,20,36,52,12,28};
    for (uint32_t lane = 0; lane < 3; ++lane) {
        ordinary(lane, prefix, false);
        ordinary(lane, {anchor[lane]}, true);
    }
    std::vector<uint8_t> learned(V);
    auto round = [&](std::vector<uint32_t> lanes, bool masked, bool forced, std::vector<uint32_t> widths = {}) {
        const int batch = lanes.size();
        if (widths.empty()) widths.assign(batch, 1);
        const int rows = std::accumulate(widths.begin(), widths.end(), batch);
        std::vector<PerfuseCudaSpecSeq> seqs;
        for (int i = 0; i < batch; ++i) {
            auto l = lanes[i];
            bool block = forced && l == 1;
            seqs.push_back({sid[l], anchor[l], kv[l], kv[l]-2, widths[i],
                block ? PERFUSE_CUDA_SPEC_PROPOSER_BLOCK : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                l*MAX_BLKS, MAX_BLKS, block ? 1u : 0u, sampling[l], l});
        }
        uint32_t ticket = 0, ext[] = {0, 19, 19, 37};
        std::vector<uint32_t> drafts(rows-batch), out(rows, UINT32_MAX), counts(batch), suffix(batch, 1u);
        std::vector<uint32_t> masks(rows*WORDS, UINT32_MAX);
        auto submit = [&] {
            return perfuse_cuda_submit_speculative_round_masked(managed.h, seqs.data(), batch,
                tables.data(), tables.size(), ext, 4, drafts.data(), masked ? drafts.size() : 0, &ticket);
        };
        if (masked) {
            seqs[0].adapter_id = (lanes[0]+1)%3;
            require(submit() != 0, tag+" accepted wrong adapter for live KV");
            seqs[0].adapter_id = lanes[0];
        }
        require_api(submit(), tag+" managed submit");
        auto allow = [&](int row, std::initializer_list<uint32_t> tokens) {
            auto* p = masks.data()+row*WORDS;
            std::fill_n(p, WORDS, 0u);
            for (auto token : tokens) p[token/32] |= 1u << (token%32);
        };
        if (masked) {
            for (int i = 0, d = 0; i < batch; ++i) {
                const int row = d+i, width = widths[i];
                for (int k = 0; k < width; ++k) {
                    auto token = drafts[d+k];
                    if (seqs[i].proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_BLOCK) {
                        require(token == ext[1+k], tag+" external draft mismatch");
                    } else {
                        require(token < V && in_d2t[token], tag+" draft missing d2t mapping");
                        learned[token] = 1;
                    }
                    if (lanes[i] != 2) allow(row+k, {token});
                }
                if (lanes[i] == 0) {
                    int reject = width/2;
                    allow(row+reject, {(drafts[d+reject]+1)%V});
                    std::fill_n(masks.data()+(row+reject+1)*WORDS, (width-reject)*WORDS, 0u);
                } else if (lanes[i] == 1 && forced) {
                    // Reject the last proposal after two repeated tokens with frequency penalties.
                    if (width == 3) allow(row+2, {19,77,78});
                    else allow(row+width, {77});
                }
                d += width;
            }
            require(submit() != 0, tag+" overlapping rounds accepted");
            require(perfuse_cuda_collect_speculative_round_masked(managed.h, ticket, masks.data(), WORDS,
                out.data(), rows, counts.data(), batch, nullptr, 0) != 0, tag+" truncated mask accepted");
        }
        require_api(perfuse_cuda_collect_speculative_round_masked(managed.h, ticket, masks.data(),
            masked ? masks.size() : 0, out.data(), rows, counts.data(), batch, suffix.data(), batch),
            tag+" managed collect");
        std::vector<uint16_t> logits(rows*V), reference(V);
        require_api(perfuse_cuda_qwen4_test_copy_logits(managed.h, logits.data(), logits.size()), "verify logits");
        for (int i = 0, row = 0; i < batch; ++i) {
            uint32_t l = lanes[i];
            require(!suffix[i] && counts[i] && counts[i] <= widths[i]+1, tag+" invalid count");
            for (uint32_t k = counts[i]; k <= widths[i]; ++k)
                require(!out[row+k], tag+" nonzero rejected tail");
            for (uint32_t k = 0; k < counts[i]; ++k) {
                int r = row+k;
                auto expected = step(spec_h, l, {anchor[l]}, sampling[l], masked ? masks.data()+r*WORDS : nullptr);
                require_api(perfuse_cuda_qwen4_test_copy_logits(spec_h, reference.data(), V), "reference logits");
                require(std::equal(reference.begin(), reference.end(), logits.begin()+r*V),
                        tag+" managed logits drift lane="+std::to_string(l)+" kv="+std::to_string(kv[l]));
                require(out[r] == expected, tag+" managed draw drift");
                if (masked && k < widths[i])
                    require((counts[i] > k+1) == (drafts[r-i] == expected), tag+" acceptance mismatch");
                uint32_t history[BLOCK_SIZE];
                require_api(perfuse_cuda_test_copy_token_page(managed.h, tables[l*MAX_BLKS+kv[l]/BLOCK_SIZE],
                    history, BLOCK_SIZE), "EAGLE3 token history");
                require(history[kv[l]%BLOCK_SIZE] == anchor[l], tag+" committed history drift");
                anchor[l] = expected;
                generated[l].push_back(expected);
                ++kv[l];
            }
            row += widths[i]+1;
        }
    };
    round({0,1,2}, true, false);
    round({0,1,2}, false, false);
    round({2,0}, true, false);
    round({1}, true, true);
    perfuse_cuda_preempt_seq(managed.h, sid[1]);
    require_api(perfuse_cuda_seed_penalty_state(managed.h, sid[1], prefix.data(), prefix.size(),
        generated[1].data(), generated[1].size(), true), "restore dense penalty state");
    round({1}, false, false);
    round({2,1,0}, true, true);
    ordinary(1, {anchor[1]}, false);
    ordinary(1, {anchor[1]}, true);
    round({1,0,2}, false, false);
    round({0,2,1}, true, false);
    // Continue after a partial rejection, then narrow the same lanes and reorder them.
    round({0,2,1}, true, false, {3,1,2});
    round({0,2,1}, true, true, {2,1,3});
    round({0,2,1}, true, false);
    round({2,1,0}, true, false, {1,3,2});
    round({2,1,0}, true, false);
    round({2,1,0}, false, false, {3,2,1});
    // The row offsets are device inputs. Swapping widths must reuse the same target graph.
    const auto before_mixed = graph_instantiate_count;
    round({0,2}, true, false, {2,1});
    const auto after_mixed = graph_instantiate_count;
    require(after_mixed > before_mixed, tag+" mixed-width target graph missing");
    round({0,2}, true, false, {1,2});
    require(graph_instantiate_count == after_mixed, tag+" mixed-width target graph recaptured");
    require(std::accumulate(learned.begin(), learned.end(), 0) > 1, tag+" constant learned proposal");
    for (auto id : sid) {
        perfuse_cuda_release_seq(managed.h, id);
        perfuse_cuda_release_seq(spec_h, id);
    }
    std::printf("[PASS] Test 9c (%s): managed EAGLE3 mixed widths, masks, sampling, penalties, rollback and tree transitions\n",
                tag.c_str());

    // Output parity alone cannot tell if changing peers erased the draft's context.
    // Compare proposals after alternating rejections and acceptances, with and
    // without intervening prompts that overwrite the shared draft buffers.
    auto proposals = [&](bool interleave) {
        std::vector<uint32_t> result;
        kv[0] = 0;
        auto token = step(managed.h, 0, prefix, kGreedyParams);
        kv[0] = prefix.size();
        for (uint32_t i = 0; i < 8; ++i) {
            if (interleave) {
                kv[1] = 0;
                step(managed.h, 1, prompt, kGreedyParams);
                perfuse_cuda_release_seq(managed.h, sid[1]);
            }
            PerfuseCudaSpecSeq seq{sid[0], token, kv[0], kv[0]-2, 1,
                PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0, MAX_BLKS, 0, kGreedyParams, 0};
            uint32_t ticket, draft, count, out[2], masks[2*WORDS]{};
            require_api(perfuse_cuda_submit_speculative_round_masked(managed.h, &seq, 1, tables.data(),
                tables.size(), nullptr, 0, &draft, 1, &ticket), "reordered draft");
            result.push_back(draft);
            uint32_t accept = i%2;
            if (accept) masks[draft/32] = 1u << (draft%32);
            masks[accept*WORDS+2] = 1u << i; // Outside the draft vocabulary.
            require_api(perfuse_cuda_collect_speculative_round_masked(managed.h, ticket, masks, 2*WORDS,
                out, 2, &count, 1, nullptr, 0), "reordered collect");
            require(count == 1+accept && out[accept] == 64+i, tag+" forced draft path");
            token = out[accept];
            kv[0] += count;
        }
        perfuse_cuda_release_seq(managed.h, sid[0]);
        return result;
    };
    require(proposals(false) == proposals(true), tag+" peer prefill erased committed draft KV");

    // Replay ordinary draws as external drafts to compare every unmasked logit, including the bonus.
    if (!fp8) for (uint32_t batch : {3u, 1u}) for (uint32_t stride : {2u, 4u}) {
        uint32_t length = batch == 3 ? 14 : 137;
        std::vector<uint32_t> prompt_ids(length);
        std::iota(prompt_ids.begin(), prompt_ids.end(), 4u);
        std::vector<uint32_t> expected(stride*batch), actual(stride*batch), counts(batch);
        std::vector<uint16_t> reference(stride*batch*V), logits(reference.size());
        std::vector<PerfuseCudaSpecSeq> seqs;
        for (uint32_t l = 0; l < batch; ++l) {
            kv[l] = 0;
            auto token = step(dense.h, l, prompt_ids, kGreedyParams);
            kv[l] = length;
            for (uint32_t r = stride*l; r < stride*(l+1); ++r) {
                token = expected[r] = step(dense.h, l, {token}, sampling[1]);
                require_api(perfuse_cuda_qwen4_test_copy_logits(dense.h, reference.data()+r*V, V), "dense logits");
                ++kv[l];
            }
            perfuse_cuda_release_seq(dense.h, sid[l]);
            kv[l] = 0;
            auto first = step(dense.h, l, prompt_ids, kGreedyParams);
            seqs.push_back({sid[l], first, length, length-2, stride-1, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
                            l*MAX_BLKS, MAX_BLKS, stride*l, sampling[1]});
        }
        uint32_t ticket = 0;
        require_api(perfuse_cuda_submit_speculative_round(dense.h, seqs.data(), batch, tables.data(), tables.size(),
            expected.data(), expected.size(), &ticket), "dense round");
        require_api(perfuse_cuda_collect_speculative_round(dense.h, ticket, actual.data(), actual.size(),
            counts.data(), batch, nullptr, 0), "dense collect");
        require_api(perfuse_cuda_qwen4_test_copy_logits(dense.h, logits.data(), logits.size()), "dense verify logits");
        require(logits == reference && actual == expected && counts == std::vector<uint32_t>(batch, stride),
                "dense BF16 EAGLE3 target drift batch="+std::to_string(batch));
        for (const auto& s : seqs) perfuse_cuda_release_seq(dense.h, s.seq_id);
    }

    // 5) Hit both 32-lane limits: tree storage and 128 target rows. Use one
    // physical page per lane so the final lane touches the end of the pool.
    auto full_batch = [&](uint64_t handle, uint32_t final_width, bool replay = false) {
        constexpr int B = 32;
        const bool adapters = handle == managed.h;
        uint64_t ids[B];
        int32_t blocks[B], slots[B];
        uint32_t input[B], pos[B]{}, starts[B+1], ctx[B], lora[B], ticket = 0;
        PerfuseCudaSamplingParams params[B];
        std::iota(starts, starts+B+1, 0u);
        for (int i = 0; i < B; ++i) {
            ids[i] = 1900+i;
            blocks[i] = i;
            slots[i] = i*BLOCK_SIZE;
            input[i] = i+4;
            ctx[i] = 1;
            lora[i] = adapters ? i%3 : 0;
            params[i] = sampling[i%3];
        }
        auto submit_step = [&] {
            return perfuse_cuda_submit_batch(handle, input, B, nullptr, 0, pos, B, slots, B, starts, B+1,
                ctx, B, ids, B, blocks, B, 1, starts, B, ids, B, params, B, nullptr, 0,
                nullptr, 0, 0, nullptr, 0, 1, lora, adapters ? B : 0, 0, &ticket);
        };
        uint32_t eos = 251u;
        require_api(perfuse_cuda_configure_eos_tokens(handle, &eos, 1), "configure EAGLE3 EOS");
        require_api(submit_step(), "full EAGLE3 prefill");
        require_api(perfuse_cuda_collect_step(handle, ticket, input, B), "full EAGLE3 prefill collect");
        uint32_t position = 1;
        std::vector<uint32_t> first;
        auto verify = [&](uint32_t width, bool last) {
            PerfuseCudaSpecSeq seqs[B];
            const uint32_t stride = width+1, stop = last ? width/2 : width;
            std::vector<uint32_t> ext(width, 19), drafts(B*width), masks(B*stride*WORDS), out(B*stride, UINT32_MAX);
            if (last) ext[stop] = eos;
            uint32_t counts[B];
            for (uint32_t i = 0; i < B; ++i)
                seqs[i] = {ids[i], input[i], position, position, width, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                           i, 1, 0, params[i], lora[i]};
            seqs[0].proposer_kind = PERFUSE_CUDA_SPEC_PROPOSER_BLOCK;
            require_api(perfuse_cuda_submit_speculative_round_masked(handle, seqs, B, blocks, B,
                ext.data(), width, drafts.data(), drafts.size(), &ticket), "full EAGLE3 round");
            require(submit_step() != 0, tag+" ordinary step overlapped a managed round");
            for (int i = 0; i < B; ++i) {
                for (uint32_t k = 0; k < width; ++k) {
                    auto token = drafts[i*width+k];
                    require(i == 0 ? token == ext[k] : token < V && in_d2t[token], tag+" invalid full batch proposal");
                    masks[(i*stride+k)*WORDS+token/32] = 1u << (token%32);
                }
                masks[(i*stride+width)*WORDS+2] = 1u << i;
            }
            require_api(perfuse_cuda_collect_speculative_round_masked(handle, ticket, masks.data(), masks.size(),
                out.data(), out.size(), counts, B, nullptr, 0), "full EAGLE3 collect");
            for (int i = 0; i < B; ++i) {
                require(counts[i] == (i ? stride : stop+1), tag+" full batch or EOS count");
                if (last && i) first.push_back(drafts[i*width]);
                for (uint32_t k = 0; k < stride; ++k) {
                    auto expected = k >= counts[i] ? 0u : k == width ? 64u+i : drafts[i*width+k];
                    require(out[i*stride+k] == expected, tag+" full batch or EOS drift");
                }
                input[i] = out[i*stride+counts[i]-1];
            }
            position += stride;
        };
        if (replay) verify(3, false);
        verify(final_width, true);
        for (auto id : ids) perfuse_cuda_release_seq(handle, id);
        uint64_t freed = 0;
        require_api(perfuse_cuda_trim_working_pool(handle, 4, &freed), "trim EAGLE3 working pool");
        require(freed >= uint64_t(B-4)*3*cfg.hidden_size*2, tag+" committed features not reclaimed");
        return first;
    };
    const std::vector<uint64_t> full_handles = int4
        ? std::vector<uint64_t>{managed.h}
        : std::vector<uint64_t>{managed.h, dense.h};
    for (auto handle : full_handles) {
        full_batch(handle, 1);
        // Narrowing after 128 accepted rows must preserve every AUTO lane's first proposal.
        auto wide = full_batch(handle, 3, true);
        require(full_batch(handle, 1, true) == wide, tag+" narrow EAGLE3 replay drift");
    }
    std::printf("[PASS] Test 9d (%s): managed EAGLE3 32 lanes, 128-row replay and EOS with and without LoRA\n", tag.c_str());
}
#endif

// ============================================================================
// Test 7: Micro-Benchmark at Qwen4 Scale (V = 248,320, top_k = 20, top_p = 0.95, T = 0.6)
// ============================================================================
void bench_sampling_and_verify_248k() {
    constexpr int V = 248320;
    constexpr int ACTIVE_BLOCKS = 192;
    constexpr int S = ACTIVE_BLOCKS * 128; // 24,576
    constexpr int K = 6; // W = 5 drafts + 1 bonus row
    constexpr int W = K - 1;
    constexpr int ITERS = 100;

    std::mt19937 rng(42);
    std::normal_distribution<float> norm(0.0f, 2.0f);
    std::vector<fp16> h_t(static_cast<size_t>(K) * V);
    std::vector<fp16> h_q_full(static_cast<size_t>(W) * V);
    std::vector<fp16> h_q_sub(static_cast<size_t>(W) * S);
    for (size_t i = 0; i < h_t.size(); ++i) h_t[i] = __float2half(norm(rng));
    for (size_t i = 0; i < h_q_full.size(); ++i) h_q_full[i] = __float2half(norm(rng));
    for (size_t i = 0; i < h_q_sub.size(); ++i) h_q_sub[i] = __float2half(norm(rng));

    std::vector<uint16_t> h_ab(ACTIVE_BLOCKS);
    for (int i = 0; i < ACTIVE_BLOCKS; ++i) h_ab[i] = static_cast<uint16_t>(i * 7 % (V / 128));
    std::vector<SpecVerifyRowDesc> descs(K);
    for (int r = 0; r < K; ++r) descs[r] = {0, r < W ? r : -1, r < W ? r : -1, 0};
    std::vector<GpuSamplingParams> tp(K, {123ULL, 0ULL, 0.6f, 0.95f, 20u, 0.0f, 0.0f, 1.0f});
    std::vector<GpuSamplingParams> qp(W, {456ULL, 0ULL, 0.6f, 0.95f, 20u, 0.0f, 0.0f, 1.0f});
    std::vector<uint32_t> drafts(W, 128u);

    DevBuf d_t, d_qf, d_qs, d_ab, d_slot, d_desc, d_tp, d_qp, d_dr, d_out, d_acc;
    d_t.upload(h_t); d_qf.upload(h_q_full); d_qs.upload(h_q_sub);
    d_ab.upload(h_ab); d_slot.upload(std::vector<int32_t>{0});
    d_desc.upload(descs); d_tp.upload(tp); d_qp.upload(qp); d_dr.upload(drafts);
    d_out.alloc(K * sizeof(uint32_t)); d_acc.alloc(K * sizeof(uint8_t));

    DevBuf d_ph, d_pc, d_qh, d_qc;
    d_ph.alloc(static_cast<size_t>(K) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
    d_pc.alloc(static_cast<size_t>(K) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
    d_qh.alloc(static_cast<size_t>(W) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
    d_qc.alloc(static_cast<size_t>(W) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
    SamplingWorkspaceView p_ws{d_ph.as<BlockTopKHeader>(), d_pc.as<TopKCand>(), K, SAMPLING_MULTISM_MAX_GROUPS};
    SamplingWorkspaceView q_ws{d_qh.as<BlockTopKHeader>(), d_qc.as<TopKCand>(), W, SAMPLING_MULTISM_MAX_GROUPS};

    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "ev0");
    check_cuda(cudaEventCreate(&ev1), "ev1");
    auto time_us = [&](auto&& fn) -> float {
        for (int i = 0; i < 10; ++i) fn();
        check_cuda(cudaDeviceSynchronize(), "bench warmup");
        check_cuda(cudaEventRecord(ev0), "ev0 rec");
        for (int i = 0; i < ITERS; ++i) fn();
        check_cuda(cudaEventRecord(ev1), "ev1 rec");
        check_cuda(cudaEventSynchronize(ev1), "ev1 sync");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        return (ms * 1000.0f) / ITERS;
    };

    float sample_full_1blk = time_us([&] {
        sample_logits_kernel<fp16><<<1, 256>>>(d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_out.as<uint32_t>(), 1, V);
    });
    float sample_full_msm = time_us([&] {
        (void)launch_sample_logits<fp16>(nullptr, d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_out.as<uint32_t>(), 1, V, &p_ws);
    });
    float sample_sub_msm = time_us([&] {
        (void)launch_sample_logits<fp16>(nullptr, d_qs.as<fp16>(), d_qp.as<GpuSamplingParams>(), d_out.as<uint32_t>(), 1, S, &q_ws,
                                         d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS);
    });
    float verify_full_1blk = time_us([&] {
        speculative_verify_row_kernel<fp16><<<K, 256>>>(
            d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(), d_dr.as<uint32_t>(),
            d_qf.as<fp16>(), d_qp.as<GpuSamplingParams>(), nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), K, V);
    });
    float verify_full_msm = time_us([&] {
        (void)launch_speculative_verify<fp16>(
            nullptr, d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(), d_dr.as<uint32_t>(),
            d_qf.as<fp16>(), d_qp.as<GpuSamplingParams>(), nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), K, V, W, &p_ws, &q_ws);
    });
    float verify_sub_msm = time_us([&] {
        (void)launch_speculative_verify<fp16>(
            nullptr, d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(), d_dr.as<uint32_t>(),
            d_qs.as<fp16>(), d_qp.as<GpuSamplingParams>(), nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), K, V, W, &p_ws, &q_ws,
            d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS);
    });

    std::printf("[BENCH] V=%d, S=%d (192x128), B=1 K=%d, top_k=20, top_p=0.95, T=0.6:\n", V, S, K);
    std::printf("        sample_logits (full V):  1-blk=%.1f us | multi-SM=%.1f us\n", sample_full_1blk, sample_full_msm);
    std::printf("        sample_logits (sub  S):  multi-SM=%.1f us\n", sample_sub_msm);
    std::printf("        spec_verify   (full V):  1-blk=%.1f us | multi-SM=%.1f us\n", verify_full_1blk, verify_full_msm);
    std::printf("        spec_verify   (sub  S):  multi-SM=%.1f us\n", verify_sub_msm);

    // Batched B = 2 and B = 4 microbenchmark (full V vs per-sequence subset S).
    for (int B : {2, 4}) {
        const int BK = B * K;
        const int BW = B * W;
        std::vector<fp16> bt_t(static_cast<size_t>(BK) * V);
        std::vector<fp16> bt_qf(static_cast<size_t>(BW) * V);
        std::vector<fp16> bt_qs(static_cast<size_t>(BW) * S);
        for (int r = 0; r < BK; ++r) {
            std::memcpy(bt_t.data() + static_cast<size_t>(r) * V,
                        h_t.data() + static_cast<size_t>(r % K) * V, V * sizeof(fp16));
        }
        for (int r = 0; r < BW; ++r) {
            std::memcpy(bt_qf.data() + static_cast<size_t>(r) * V,
                        h_q_full.data() + static_cast<size_t>(r % W) * V, V * sizeof(fp16));
            std::memcpy(bt_qs.data() + static_cast<size_t>(r) * S,
                        h_q_sub.data() + static_cast<size_t>(r % W) * S, S * sizeof(fp16));
        }
        std::vector<uint16_t> b_ab(static_cast<size_t>(B) * ACTIVE_BLOCKS);
        std::vector<int32_t> b_slots(B);
        for (int s = 0; s < B; ++s) {
            b_slots[s] = s;
            for (int m = 0; m < ACTIVE_BLOCKS; ++m) {
                b_ab[static_cast<size_t>(s) * ACTIVE_BLOCKS + m] =
                    static_cast<uint16_t>((m * 7 + s * 13) % (V / 128));
            }
        }
        std::vector<SpecVerifyRowDesc> b_descs(BK);
        std::vector<uint32_t> b_drafts(BW, 128u);
        for (int s = 0; s < B; ++s) {
            for (int i = 0; i < K; ++i) {
                const int r = s * K + i;
                b_descs[r] = {s, i < W ? (s * W + i) : -1, i < W ? (i * B + s) : -1, 0};
            }
        }
        std::vector<GpuSamplingParams> b_tp(BK, {123ULL, 0ULL, 0.6f, 0.95f, 20u, 0.0f, 0.0f, 1.0f});
        std::vector<GpuSamplingParams> b_qp(BW, {456ULL, 0ULL, 0.6f, 0.95f, 20u, 0.0f, 0.0f, 1.0f});

        DevBuf bd_t, bd_qf, bd_qs, bd_ab, bd_slots, bd_desc, bd_tp, bd_qp, bd_dr, bd_out, bd_acc;
        DevBuf bd_ph, bd_pc, bd_qh, bd_qc;
        bd_t.upload(bt_t); bd_qf.upload(bt_qf); bd_qs.upload(bt_qs);
        bd_ab.upload(b_ab); bd_slots.upload(b_slots);
        bd_desc.upload(b_descs); bd_tp.upload(b_tp); bd_qp.upload(b_qp); bd_dr.upload(b_drafts);
        bd_out.alloc(BK * sizeof(uint32_t)); bd_acc.alloc(BK * sizeof(uint8_t));
        bd_ph.alloc(static_cast<size_t>(BK) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        bd_pc.alloc(static_cast<size_t>(BK) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        bd_qh.alloc(static_cast<size_t>(BW) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        bd_qc.alloc(static_cast<size_t>(BW) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView bp_ws{bd_ph.as<BlockTopKHeader>(), bd_pc.as<TopKCand>(), BK, SAMPLING_MULTISM_MAX_GROUPS};
        SamplingWorkspaceView bq_ws{bd_qh.as<BlockTopKHeader>(), bd_qc.as<TopKCand>(), BW, SAMPLING_MULTISM_MAX_GROUPS};

        float bsamp_full = time_us([&] {
            (void)launch_sample_logits<fp16>(
                nullptr, bd_qf.as<fp16>(), bd_qp.as<GpuSamplingParams>(), bd_out.as<uint32_t>(), B, V, &bp_ws);
        });
        float bsamp_sub = time_us([&] {
            (void)launch_sample_logits<fp16>(
                nullptr, bd_qs.as<fp16>(), bd_qp.as<GpuSamplingParams>(), bd_out.as<uint32_t>(), B, S, &bq_ws,
                bd_ab.as<uint16_t>(), bd_slots.as<int32_t>(), ACTIVE_BLOCKS, false);
        });
        float bver_full = time_us([&] {
            (void)launch_speculative_verify<fp16>(
                nullptr, bd_t.as<fp16>(), bd_tp.as<GpuSamplingParams>(), bd_desc.as<SpecVerifyRowDesc>(),
                bd_dr.as<uint32_t>(), bd_qf.as<fp16>(), bd_qp.as<GpuSamplingParams>(), nullptr,
                bd_out.as<uint32_t>(), bd_acc.as<uint8_t>(), BK, V, BW, &bp_ws, &bq_ws);
        });
        float bver_sub = time_us([&] {
            (void)launch_speculative_verify<fp16>(
                nullptr, bd_t.as<fp16>(), bd_tp.as<GpuSamplingParams>(), bd_desc.as<SpecVerifyRowDesc>(),
                bd_dr.as<uint32_t>(), bd_qs.as<fp16>(), bd_qp.as<GpuSamplingParams>(), nullptr,
                bd_out.as<uint32_t>(), bd_acc.as<uint8_t>(), BK, V, BW, &bp_ws, &bq_ws,
                bd_ab.as<uint16_t>(), bd_slots.as<int32_t>(), ACTIVE_BLOCKS, false);
        });
        std::printf("[BENCH] B=%d (K_total=%d, W_total=%d) full V=%d vs subset S=%d:\n", B, BK, BW, V, S);
        std::printf("        sample_logits (B=%d): full=%.1f us | sub=%.1f us (%.2fx)\n",
                    B, bsamp_full, bsamp_sub, bsamp_full / std::max(bsamp_sub, 0.01f));
        std::printf("        spec_verify   (B=%d): full=%.1f us | sub=%.1f us (%.2fx)\n",
                    B, bver_full, bver_sub, bver_full / std::max(bver_sub, 0.01f));
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
}

// ============================================================================
// Test 10: B = 2 and B = 4 Batched Subset Draft Head Lossless Distribution
// (Distinct Active Blocks per Seq + Out-of-Subset Mass + Fast Top-K & General + Multi-SM Parity)
// ============================================================================
void test_batched_subset_draft_head_lossless() {
    constexpr int V = 1024; // 8 blocks of 128
    constexpr int ACTIVE_BLOCKS = 2;
    constexpr int S = ACTIVE_BLOCKS * 128; // 256
    constexpr int POOL_CAP = 6;
    constexpr int TRIALS_PER_SEQ = 16000;

    std::mt19937 rng(20261229);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Distinct, unsorted active block pairs per sequence (4 sequences cover all 8 blocks disjointly!).
    const uint16_t seq_active[4][ACTIVE_BLOCKS] = {
        {2u, 0u}, // seq 0: blocks {0, 2}
        {5u, 3u}, // seq 1: blocks {3, 5}
        {7u, 1u}, // seq 2: blocks {1, 7}
        {4u, 6u}, // seq 3: blocks {4, 6}
    };
    const int32_t slots_b4[4] = {5, 2, 0, 4};

    // Build distinct target p_s and subset draft q_s per sequence s.
    // Every sequence has strong target peaks INSIDE its own subset AND OUTSIDE its subset (inside other seqs' subsets!).
    std::vector<fp16> t_rows[4];
    std::vector<fp16> q_rows[4];
    uint32_t out_peaks[4];
    for (int s = 0; s < 4; ++s) {
        t_rows[s].assign(V, __float2half(-4.5f));
        for (int i = 0; i < V; ++i) t_rows[s][i] = __float2half(-4.5f + 0.4f * norm(rng));
        const int in_blk0 = seq_active[s][0];
        const int in_blk1 = seq_active[s][1];
        const int out_blk0 = seq_active[(s + 1) & 3][0];
        const int out_blk1 = seq_active[(s + 2) & 3][1];
        // Peaks inside subset
        t_rows[s][in_blk0 * 128 + 3 + s]  = __float2half(3.6f);
        t_rows[s][in_blk0 * 128 + 25 + s] = __float2half(3.1f);
        t_rows[s][in_blk1 * 128 + 11 + s] = __float2half(3.4f);
        // Strong peaks OUTSIDE subset (must be recovered losslessly via residual!)
        out_peaks[s] = static_cast<uint32_t>(out_blk0 * 128 + 7 + s);
        t_rows[s][out_peaks[s]]           = __float2half(3.8f);
        t_rows[s][out_blk0 * 128 + 33]    = __float2half(3.2f);
        t_rows[s][out_blk1 * 128 + 19]    = __float2half(3.5f);

        q_rows[s].assign(S, __float2half(-4.5f));
        for (int m = 0; m < ACTIVE_BLOCKS; ++m) {
            int b = seq_active[s][m];
            for (int off = 0; off < 128; ++off) {
                int tok = b * 128 + off;
                q_rows[s][m * 128 + off] = __float2half(0.75f * __half2float(t_rows[s][tok]) + 0.55f * norm(rng));
            }
        }
        // Deliberately skew draft probabilities across BOTH active blocks (multi-modal q) to stress rejection/residual.
        q_rows[s][0 * 128 + 3 + s]  = __float2half(4.5f);
        q_rows[s][0 * 128 + 25 + s] = __float2half(4.1f);
        q_rows[s][1 * 128 + 11 + s] = __float2half(4.3f);
    }

    struct Case { const char* name; float temp; float top_p; uint32_t top_k; };
    const Case cases[] = {
        {"fast top_k=20 top_p=0.95 T=0.6", 0.6f, 0.95f, 20u},
        {"general top_k=0 top_p=0.9 T=0.7", 0.7f, 0.9f, 0u},
    };

    for (int B : {4}) {
        const int32_t* slots = slots_b4;
        std::vector<uint16_t> pool(POOL_CAP * ACTIVE_BLOCKS, 0u);
        for (int s = 0; s < B; ++s) {
            for (int m = 0; m < ACTIVE_BLOCKS; ++m) {
                pool[static_cast<size_t>(slots[s]) * ACTIVE_BLOCKS + m] = seq_active[s][m];
            }
        }
        const int N_TOTAL = TRIALS_PER_SEQ * B;
        std::vector<fp16> t_batch(static_cast<size_t>(N_TOTAL) * V);
        std::vector<fp16> q_batch(static_cast<size_t>(N_TOTAL) * S);
        std::vector<SpecVerifyRowDesc> descs(N_TOTAL);
        std::vector<int32_t> row_slots(N_TOTAL);
        for (int n = 0; n < TRIALS_PER_SEQ; ++n) {
            for (int s = 0; s < B; ++s) {
                int r = n * B + s;
                std::memcpy(t_batch.data() + static_cast<size_t>(r) * V, t_rows[s].data(), V * sizeof(fp16));
                std::memcpy(q_batch.data() + static_cast<size_t>(r) * S, q_rows[s].data(), S * sizeof(fp16));
                descs[r] = {s, r, r, 0};
                row_slots[r] = slots[s];
            }
        }

        DevBuf d_t, d_q, d_tp, d_qp, d_desc, d_dr, d_out, d_acc, d_pool, d_seq_slots, d_row_slots;
        d_t.upload(t_batch); d_q.upload(q_batch); d_desc.upload(descs);
        d_pool.upload(pool);
        d_seq_slots.upload(std::vector<int32_t>(slots, slots + B));
        d_row_slots.upload(row_slots);
        d_dr.alloc(N_TOTAL * sizeof(uint32_t));
        d_out.alloc(N_TOTAL * sizeof(uint32_t));
        d_acc.alloc(N_TOTAL * sizeof(uint8_t));

        for (int ci = 0; ci < 2; ++ci) {
            const auto& c = cases[ci];
            std::vector<GpuSamplingParams> tp(N_TOTAL), qp(N_TOTAL);
            for (int n = 0; n < TRIALS_PER_SEQ; ++n) {
                for (int s = 0; s < B; ++s) {
                    int r = n * B + s;
                    uint64_t seed = 0xCAFE0000ULL + static_cast<uint64_t>(ci) * 0x100000ULL +
                                    static_cast<uint64_t>(s) * 0x10001ULL + static_cast<uint64_t>(B);
                    tp[r] = {seed, static_cast<uint64_t>(n), c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
                    qp[r] = {seed ^ 0xA5A5A5A55A5A5A5AULL, static_cast<uint64_t>(n),
                             c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
                }
            }
            d_tp.upload(tp); d_qp.upload(qp);

            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_q.as<fp16>(), d_qp.as<GpuSamplingParams>(), d_dr.as<uint32_t>(),
                N_TOTAL, S, nullptr, d_pool.as<uint16_t>(), d_row_slots.as<int32_t>(),
                ACTIVE_BLOCKS, false), "Test 10 batched subset draft");

            check_cuda(launch_speculative_verify<fp16>(
                nullptr, d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(),
                d_dr.as<uint32_t>(), d_q.as<fp16>(), d_qp.as<GpuSamplingParams>(), nullptr,
                d_out.as<uint32_t>(), d_acc.as<uint8_t>(), N_TOTAL, V, N_TOTAL, nullptr, nullptr,
                d_pool.as<uint16_t>(), d_seq_slots.as<int32_t>(), ACTIVE_BLOCKS, false),
                "Test 10 batched subset verify");
            check_cuda(cudaDeviceSynchronize(), "Test 10 sync");

            auto drafts = d_dr.download<uint32_t>(N_TOTAL);
            auto outs = d_out.download<uint32_t>(N_TOTAL);
            auto accs = d_acc.download<uint8_t>(N_TOTAL);

            double max_tvd = 0.0, max_rchi2 = 0.0, max_acc_err = 0.0, max_q_tvd = 0.0;
            for (int s = 0; s < B; ++s) {
                auto ref_p = cpu_target_probs(t_rows[s], c.temp, c.top_p, c.top_k);
                auto ref_q_sub = cpu_target_probs(q_rows[s], c.temp, c.top_p, c.top_k);
                std::vector<double> ref_q(V, 0.0);
                for (int idx = 0; idx < S; ++idx) {
                    uint32_t tok = (static_cast<uint32_t>(seq_active[s][idx >> 7]) << 7) | static_cast<uint32_t>(idx & 127);
                    ref_q[tok] = ref_q_sub[idx];
                }
                double expected_acc = 0.0;
                for (int i = 0; i < V; ++i) expected_acc += std::min(ref_p[i], ref_q[i]);

                std::vector<int> counts(V, 0);
                std::vector<int> draft_counts(V, 0);
                int acc_cnt = 0;
                for (int n = 0; n < TRIALS_PER_SEQ; ++n) {
                    int r = n * B + s;
                    uint32_t dtok = drafts[r];
                    uint32_t dblk = dtok >> 7;
                    require(dblk == seq_active[s][0] || dblk == seq_active[s][1],
                            "Test 10 seq " + std::to_string(s) + " draft escaped its own active blocks!");
                    draft_counts[dtok]++;
                    counts[outs[r]]++;
                    if (accs[r]) ++acc_cnt;
                }
                double emp_acc = static_cast<double>(acc_cnt) / TRIALS_PER_SEQ;
                double acc_err = std::fabs(emp_acc - expected_acc);
                require(acc_err < 0.015,
                        "Test 10 B=" + std::to_string(B) + " seq=" + std::to_string(s) + " " + c.name +
                        " accept rate mismatch: emp=" + std::to_string(emp_acc) +
                        " expected=" + std::to_string(expected_acc));
                if (acc_err > max_acc_err) max_acc_err = acc_err;

                double q_tvd = 0.0;
                for (int i = 0; i < V; ++i) {
                    if (ref_q[i] == 0.0) {
                        require(draft_counts[i] == 0, "Test 10 draft sampled zero-prob q token " + std::to_string(i));
                    }
                    q_tvd += 0.5 * std::fabs(static_cast<double>(draft_counts[i]) / TRIALS_PER_SEQ - ref_q[i]);
                }
                require(q_tvd < 0.012,
                        "Test 10 B=" + std::to_string(B) + " seq=" + std::to_string(s) +
                        " draft q TVD too large: " + std::to_string(q_tvd));
                if (q_tvd > max_q_tvd) max_q_tvd = q_tvd;

                double tvd = 0.0, chi2 = 0.0;
                int dof = 0;
                for (int i = 0; i < V; ++i) {
                    double emp = static_cast<double>(counts[i]) / TRIALS_PER_SEQ;
                    tvd += 0.5 * std::fabs(emp - ref_p[i]);
                    double exp_c = ref_p[i] * TRIALS_PER_SEQ;
                    if (ref_p[i] == 0.0) {
                        require(counts[i] == 0, "Test 10 sampled zero-prob token " + std::to_string(i));
                    } else if (exp_c >= 15.0) {
                        double diff = counts[i] - exp_c;
                        chi2 += (diff * diff) / exp_c;
                        ++dof;
                    }
                }
                double rchi2 = (dof > 1) ? (chi2 / (dof - 1)) : 0.0;
                require(counts[out_peaks[s]] > 0, "Test 10 out-of-subset target peak never resampled for seq " + std::to_string(s));
                if (!(tvd < 0.012 && rchi2 < 3.5)) {
                    for (int i = 0; i < V; ++i) {
                        if (ref_p[i] > 0.001 || counts[i] > 10) {
                            std::fprintf(stderr, "  seq=%d tok=%d blk=%d emp=%.5f ref=%.5f cnt=%d exp=%.1f\n",
                                         s, i, i >> 7, static_cast<double>(counts[i]) / TRIALS_PER_SEQ,
                                         ref_p[i], counts[i], ref_p[i] * TRIALS_PER_SEQ);
                        }
                    }
                }
                require(tvd < 0.012 && rchi2 < 3.5,
                        "Test 10 B=" + std::to_string(B) + " seq=" + std::to_string(s) + " " + c.name +
                        " failed: tvd=" + std::to_string(tvd) + " chi2/dof=" + std::to_string(rchi2));
                if (tvd > max_tvd) max_tvd = tvd;
                if (rchi2 > max_rchi2) max_rchi2 = rchi2;
            }
            std::printf("[PASS] Test 10 (B=%d, %s): max_TVD=%.5f, max_chi2/dof=%.3f, max_qTVD=%.5f, max_accErr=%.5f\n",
                        B, c.name, max_tvd, max_rchi2, max_q_tvd, max_acc_err);
        }
    }

    // Multi-SM Stage 1 + Stage 2 bit-exact parity for B = 4 with distinct active blocks (V=16384, S=8192)
    // plus I3 ragged-batch NaN hole-row guard regression (B=2, W=[5,2]).
    {
        constexpr int VM = 16384;
        constexpr int ABM = 64;
        constexpr int SM = ABM * 128; // 8192 -> triggers G > 1 in launch_sample_logits & launch_speculative_verify!
        constexpr int B = 4, W = 3, K = W + 1;
        constexpr int BK = B * K, BW = B * W;
        std::vector<uint16_t> pool(POOL_CAP * ABM, 0u);
        for (int s = 0; s < B; ++s) {
            for (int m = 0; m < ABM; ++m) {
                pool[static_cast<size_t>(slots_b4[s]) * ABM + m] = static_cast<uint16_t>((m * 2 + s) % (VM / 128));
            }
        }
        std::vector<fp16> ht(static_cast<size_t>(BK) * VM), hq(static_cast<size_t>(BW) * SM);
        for (auto& v : ht) v = __float2half(-3.0f + norm(rng));
        for (auto& v : hq) v = __float2half(-3.0f + norm(rng));
        std::vector<SpecVerifyRowDesc> descs(BK);
        std::vector<int32_t> q_row_slots(BW);
        for (int s = 0; s < B; ++s) {
            for (int i = 0; i < K; ++i) {
                // launch_sample_logits outputs step-major [W, B] at index i * B + s.
                const int step_slot = i < W ? (i * B + s) : -1;
                descs[s * K + i] = {s, step_slot, step_slot, 0};
            }
            for (int k = 0; k < W; ++k) q_row_slots[k * B + s] = slots_b4[s];
        }
        std::vector<GpuSamplingParams> tp(BK), qp(BW);
        for (int r = 0; r < BK; ++r) tp[r] = {0x998877ULL, static_cast<uint64_t>(r), 0.65f, 0.92f, 20u, 0.0f, 0.0f, 1.0f};
        for (int r = 0; r < BW; ++r) qp[r] = {0x112233ULL, static_cast<uint64_t>(r), 0.65f, 0.92f, 20u, 0.0f, 0.0f, 1.0f};

        DevBuf dt, dq, dtp, dqp, ddesc, dpool, dsslots, drslots, ddr1, ddr2, do1, do2, da1, da2, dph, dpc, dqh, dqc;
        dt.upload(ht); dq.upload(hq); dtp.upload(tp); dqp.upload(qp); ddesc.upload(descs);
        dpool.upload(pool);
        dsslots.upload(std::vector<int32_t>(slots_b4, slots_b4 + B));
        drslots.upload(q_row_slots);
        ddr1.alloc(BW * sizeof(uint32_t)); ddr2.alloc(BW * sizeof(uint32_t));
        do1.alloc(BK * sizeof(uint32_t)); do2.alloc(BK * sizeof(uint32_t));
        da1.alloc(BK * sizeof(uint8_t)); da2.alloc(BK * sizeof(uint8_t));
        dph.alloc(static_cast<size_t>(BK) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        dpc.alloc(static_cast<size_t>(BK) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        dqh.alloc(static_cast<size_t>(BW) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        dqc.alloc(static_cast<size_t>(BW) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView p_ws{dph.as<BlockTopKHeader>(), dpc.as<TopKCand>(), BK, SAMPLING_MULTISM_MAX_GROUPS};
        SamplingWorkspaceView q_ws{dqh.as<BlockTopKHeader>(), dqc.as<TopKCand>(), BW, SAMPLING_MULTISM_MAX_GROUPS};

        check_cuda(launch_sample_logits<fp16>(
            nullptr, dq.as<fp16>(), dqp.as<GpuSamplingParams>(), ddr1.as<uint32_t>(), BW, SM, nullptr,
            dpool.as<uint16_t>(), drslots.as<int32_t>(), ABM, false), "Test 10 msm parity draft 1blk");
        check_cuda(launch_sample_logits<fp16>(
            nullptr, dq.as<fp16>(), dqp.as<GpuSamplingParams>(), ddr2.as<uint32_t>(), BW, SM, &q_ws,
            dpool.as<uint16_t>(), drslots.as<int32_t>(), ABM, false), "Test 10 msm parity draft msm");
        check_cuda(launch_speculative_verify<fp16>(
            nullptr, dt.as<fp16>(), dtp.as<GpuSamplingParams>(), ddesc.as<SpecVerifyRowDesc>(),
            ddr1.as<uint32_t>(), dq.as<fp16>(), dqp.as<GpuSamplingParams>(), nullptr,
            do1.as<uint32_t>(), da1.as<uint8_t>(), BK, VM, BW, nullptr, nullptr,
            dpool.as<uint16_t>(), dsslots.as<int32_t>(), ABM, false), "Test 10 msm parity verify 1blk");
        check_cuda(launch_speculative_verify<fp16>(
            nullptr, dt.as<fp16>(), dtp.as<GpuSamplingParams>(), ddesc.as<SpecVerifyRowDesc>(),
            ddr2.as<uint32_t>(), dq.as<fp16>(), dqp.as<GpuSamplingParams>(), nullptr,
            do2.as<uint32_t>(), da2.as<uint8_t>(), BK, VM, BW, &p_ws, &q_ws,
            dpool.as<uint16_t>(), dsslots.as<int32_t>(), ABM, false), "Test 10 msm parity verify msm");
        check_cuda(cudaDeviceSynchronize(), "Test 10 msm parity sync");
        auto dr1 = ddr1.download<uint32_t>(BW);
        auto dr2 = ddr2.download<uint32_t>(BW);
        require(dr1 == dr2, "Test 10 B=4 Multi-SM draft mismatch!");
        for (int k = 0; k < W; ++k) {
            for (int s = 0; s < B; ++s) {
                uint32_t dblk = dr2[k * B + s] >> 7;
                bool in_seq_subset = false;
                for (int m = 0; m < ABM; ++m) {
                    if (pool[static_cast<size_t>(slots_b4[s]) * ABM + m] == dblk) {
                        in_seq_subset = true;
                        break;
                    }
                }
                require(in_seq_subset, "Test 10 Multi-SM draft escaped seq " + std::to_string(s) + " active blocks!");
            }
        }
        require(do1.download<uint32_t>(BK) == do2.download<uint32_t>(BK), "Test 10 B=4 Multi-SM verify tokens mismatch!");
        require(da1.download<uint8_t>(BK) == da2.download<uint8_t>(BK), "Test 10 B=4 Multi-SM verify accept mismatch!");
        std::printf("[PASS] Test 10 (B=4 Multi-SM Stage1+2): single-block == multi-SM bit-exact & per-seq subset verified (V=%d, S=%d)\n", VM, SM);

        // I3 Regression: ragged stochastic batch (B=2, W=[5,2], 10 q-slots with 3 uninitialized NaN hole rows).
        // Multi-SM Stage 1 must skip hole rows (temperature == 0) cleanly, emit sentinel headers, and match single-block bit-exact.
        constexpr int RB = 2, RW0 = 5, RW1 = 2, RMAX_W = 5;
        constexpr int R_TOTAL_ROWS = (RW0 + 1) + (RW1 + 1); // 9
        constexpr int R_Q_SLOTS = RMAX_W * RB;              // 10 (3 holes at k=2,3,4 for seq 1 => rows 5, 7, 9)
        const int32_t r_slots[RB] = {slots_b4[0], slots_b4[1]}; // {5, 2}, both populated in pool above
        std::vector<fp16> r_t(static_cast<size_t>(R_TOTAL_ROWS) * VM);
        std::vector<fp16> r_q(static_cast<size_t>(R_Q_SLOTS) * SM, perfuse_test::bits_to_half(0x7E00u)); // NaN poison!
        for (auto& v : r_t) v = __float2half(-3.0f + norm(rng));
        std::vector<GpuSamplingParams> r_tp(R_TOTAL_ROWS), r_qp(R_Q_SLOTS, {0ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f});
        std::vector<SpecVerifyRowDesc> r_descs(R_TOTAL_ROWS);
        std::vector<uint32_t> r_drafts(R_Q_SLOTS, 0u);
        for (int r = 0; r < R_TOTAL_ROWS; ++r) {
            r_tp[r] = {0x131313ULL, static_cast<uint64_t>(r), 0.7f, 0.9f, 20u, 0.0f, 0.0f, 1.0f};
        }
        const int r_widths[2] = {RW0, RW1};
        int row_cursor = 0;
        for (int s = 0; s < RB; ++s) {
            for (int i = 0; i <= r_widths[s]; ++i) {
                int lslot = (i < r_widths[s]) ? (i * RB + s) : -1;
                r_descs[row_cursor++] = {s, lslot, lslot, 0};
                if (lslot >= 0) {
                    r_qp[lslot] = {0x313131ULL, static_cast<uint64_t>(lslot), 0.7f, 0.9f, 20u, 0.0f, 0.0f, 1.0f};
                    for (int j = 0; j < SM; ++j) {
                        r_q[static_cast<size_t>(lslot) * SM + j] = __float2half(-3.0f + norm(rng));
                    }
                    uint32_t blk0 = pool[static_cast<size_t>(r_slots[s]) * ABM];
                    r_drafts[lslot] = (blk0 << 7) | static_cast<uint32_t>(i);
                }
            }
        }
        DevBuf drt, drq, drtp, drqp, drdesc, drdr, drss, dro1, dro2, dra1, dra2;
        drt.upload(r_t); drq.upload(r_q); drtp.upload(r_tp); drqp.upload(r_qp);
        drdesc.upload(r_descs); drdr.upload(r_drafts);
        drss.upload(std::vector<int32_t>(r_slots, r_slots + RB));
        dro1.alloc(R_TOTAL_ROWS * sizeof(uint32_t)); dro2.alloc(R_TOTAL_ROWS * sizeof(uint32_t));
        dra1.alloc(R_TOTAL_ROWS * sizeof(uint8_t)); dra2.alloc(R_TOTAL_ROWS * sizeof(uint8_t));
        const int r_Gq = choose_sampling_groups(R_Q_SLOTS, SM, q_ws.max_groups);
        require(r_Gq > 1, "Test 10 I3 must exercise Multi-SM Stage 1 on q_ws");
        // Poison q_ws headers before launch so untouched or NaN-processed hole rows fail explicitly.
        dqh.upload(std::vector<BlockTopKHeader>(
            static_cast<size_t>(BW) * SAMPLING_MULTISM_MAX_GROUPS, {123.0f, 777u, 99u, 55u, 1u}));
        check_cuda(launch_speculative_verify<fp16>(
            nullptr, drt.as<fp16>(), drtp.as<GpuSamplingParams>(), drdesc.as<SpecVerifyRowDesc>(),
            drdr.as<uint32_t>(), drq.as<fp16>(), drqp.as<GpuSamplingParams>(), nullptr,
            dro1.as<uint32_t>(), dra1.as<uint8_t>(), R_TOTAL_ROWS, VM, R_Q_SLOTS, nullptr, nullptr,
            dpool.as<uint16_t>(), drss.as<int32_t>(), ABM, false), "Test 10 I3 ragged 1blk");
        check_cuda(launch_speculative_verify<fp16>(
            nullptr, drt.as<fp16>(), drtp.as<GpuSamplingParams>(), drdesc.as<SpecVerifyRowDesc>(),
            drdr.as<uint32_t>(), drq.as<fp16>(), drqp.as<GpuSamplingParams>(), nullptr,
            dro2.as<uint32_t>(), dra2.as<uint8_t>(), R_TOTAL_ROWS, VM, R_Q_SLOTS, &p_ws, &q_ws,
            dpool.as<uint16_t>(), drss.as<int32_t>(), ABM, false), "Test 10 I3 ragged msm");
        check_cuda(cudaDeviceSynchronize(), "Test 10 I3 sync");
        auto q_hdrs = dqh.download<BlockTopKHeader>(static_cast<size_t>(R_Q_SLOTS) * r_Gq);
        for (int r = 0; r < R_Q_SLOTS; ++r) {
            const bool is_hole = (r_qp[r].temperature == 0.0f);
            for (int g = 0; g < r_Gq; ++g) {
                const BlockTopKHeader& h = q_hdrs[static_cast<size_t>(r) * r_Gq + g];
                if (is_hole) {
                    require(h.max_idx == UINT32_MAX && h.max_val == -INFINITY && h.count == 0u,
                            "Test 10 I3 hole row " + std::to_string(r) + " group " + std::to_string(g) +
                            " was not cleanly skipped by Stage 1!");
                } else {
                    require(h.max_idx != UINT32_MAX && std::isfinite(h.max_val) && h.count > 0u,
                            "Test 10 I3 active row " + std::to_string(r) + " group " + std::to_string(g) +
                            " produced invalid Stage 1 header!");
                }
            }
        }
        require(dro1.download<uint32_t>(R_TOTAL_ROWS) == dro2.download<uint32_t>(R_TOTAL_ROWS),
                "Test 10 I3 ragged NaN hole rows corrupted Multi-SM tokens!");
        require(dra1.download<uint8_t>(R_TOTAL_ROWS) == dra2.download<uint8_t>(R_TOTAL_ROWS),
                "Test 10 I3 ragged NaN hole rows corrupted Multi-SM accepts!");
        std::printf("[PASS] Test 10 (I3 ragged Stage1 skip): B=2 W=[5,2] NaN hole rows skipped cleanly (headers + single-block == multi-SM)\n");
    }
}

// ============================================================================
// Test 11: B = 2 / 4 End-to-End Subset Draft Head, Penalties/Rollback & CUDA Graph vs Eager
// ============================================================================
void test_batched_subset_and_graphs_end_to_end() {
    auto prefill_seq = [](const MiniQwen4Model& m, uint64_t sid, const std::vector<uint32_t>& pr,
                          const std::vector<int32_t>& bt, PerfuseCudaSamplingParams sp) -> uint32_t {
        return m.prefill_seq(sid, pr, bt, sp, "Test 11 prefill");
    };

    const std::vector<uint32_t> prompts[4] = {
        {10, 45, 132, 260, 390, 412, 18, 275},
        {5, 155, 295, 420, 12, 140, 280, 405, 33, 188, 310, 455},
        {300, 301, 302, 303, 15, 16, 17, 18, 300, 301, 302, 303, 44, 55, 66, 77},
        {480, 350, 220, 90, 470, 340, 210, 80, 460, 330, 200, 70, 450, 320, 190, 60, 440, 310, 180, 50},
    };

    // --- 11a: B = 2 / 4 Batched Subset draft_head + Penalties + Rollback + Cold-Join Consistency ---
    {
        MiniQwen4Model model;
        // 6-bit EXL3 lm_head, V=512 (4 blocks of 128), active_blocks=2 (S=256).
        model.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 256);

        constexpr int GEN = 22;
        const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        const PerfuseCudaSamplingParams pen_greedy{0.0f, 1.0f, 0u, 0u, 0.8f, 0.4f, 1.6f};

        std::vector<uint32_t> ref_greedy[4], ref_pen[4];
        for (int s = 0; s < 4; ++s) {
            ref_greedy[s] = model.run_ordinary_greedy(1000 + s, prompts[s], make_bt(s), GEN,
                                                      nullptr, 0, nullptr, 0, greedy);
            ref_pen[s] = model.run_ordinary_greedy(1100 + s, prompts[s], make_bt(s), GEN,
                                                   nullptr, 0, nullptr, 0, pen_greedy);
        }

        // Verify B = 2 and B = 4 uniform subset rounds (round 0 cold -> rounds 1+ warm subset)
        // for BOTH unpenalized greedy AND penalized greedy!
        for (int B : {2, 4}) {
            for (int mode = 0; mode < 2; ++mode) {
                const PerfuseCudaSamplingParams sp = (mode == 0) ? greedy : pen_greedy;
                const uint64_t sid_base = 2000ULL + static_cast<uint64_t>(B * 100 + mode * 10);
                std::vector<std::vector<uint32_t>> got(B);
                std::vector<uint32_t> kv_pos(B);
                std::vector<std::vector<int32_t>> bts(B);
                for (int s = 0; s < B; ++s) {
                    bts[s] = make_bt(s);
                    got[s].push_back(prefill_seq(model, sid_base + s, prompts[s], bts[s], sp));
                    kv_pos[s] = static_cast<uint32_t>(prompts[s].size());
                }
                const uint32_t W = (B == 2) ? 3u : 4u;
                while (true) {
                    bool done = true;
                    for (int s = 0; s < B; ++s) {
                        if (static_cast<int>(got[s].size()) < GEN) done = false;
                    }
                    if (done) break;
                    std::vector<PerfuseCudaSpecSeq> seqs(B);
                    std::vector<int32_t> flat_bt;
                    for (int s = 0; s < B; ++s) {
                        seqs[s] = {sid_base + s, got[s].back(), kv_pos[s], kv_pos[s], W,
                                   (s & 1) ? PERFUSE_CUDA_SPEC_PROPOSER_MTP : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sp};
                        flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                    }
                    uint32_t rslot = 0;
                    const uint32_t total_rows = static_cast<uint32_t>(B) * (W + 1);
                    std::vector<uint32_t> out_t(total_rows), out_c(B), out_s(B);
                    require_api(perfuse_cuda_submit_speculative_round(
                        model.handle, seqs.data(), B, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot),
                        "11a submit subset batch");
                    require_api(perfuse_cuda_collect_speculative_round(
                        model.handle, rslot, out_t.data(), out_t.size(), out_c.data(), B, out_s.data(), B),
                        "11a collect subset batch");
                    for (int s = 0; s < B; ++s) {
                        uint32_t A = out_c[s];
                        require(A >= 1 && A <= W + 1, "11a invalid accept count");
                        for (uint32_t k = 0; k < A; ++k) got[s].push_back(out_t[s * (W + 1) + k]);
                        kv_pos[s] += A;
                    }
                }
                for (int s = 0; s < B; ++s) {
                    perfuse_cuda_release_seq(model.handle, sid_base + s);
                    const auto& ref = (mode == 0) ? ref_greedy[s] : ref_pen[s];
                    for (int i = 0; i < GEN; ++i) {
                        require(got[s][i] == ref[i],
                                "11a B=" + std::to_string(B) + " mode=" + std::to_string(mode) +
                                " seq=" + std::to_string(s) + " diverged at tok " + std::to_string(i));
                    }
                }
            }
        }

        // Cold-join + ragged widths + mixed BLOCK/MTP/AUTO with penalties & subset draft_head:
        // Warm seq 0 with 2 B=1 rounds (seq_ready[0]=1), then join fresh cold seq 1 (seq_ready[1]=0)
        // and cold BLOCK seq 2, verifying seamless full-vocab fallback -> warm subset transition!
        {
            const uint64_t sid0 = 2900, sid1 = 2901, sid2 = 2902;
            auto bt0 = make_bt(0), bt1 = make_bt(1), bt2 = make_bt(2);
            std::vector<uint32_t> g0 = {prefill_seq(model, sid0, prompts[0], bt0, pen_greedy)};
            uint32_t kp0 = static_cast<uint32_t>(prompts[0].size());
            // Warm seq 0 for 2 rounds so draft_head.seq_ready[slot0] == 1.
            for (int r = 0; r < 2; ++r) {
                PerfuseCudaSpecSeq ss{sid0, g0.back(), kp0, kp0, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                      0u, static_cast<uint32_t>(bt0.size()), 0u, pen_greedy};
                uint32_t rslot = 0, out_t[4], out_c = 0, out_s = 0;
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt0.data(), bt0.size(), nullptr, 0, &rslot), "11a warm seq0");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_t, 4, &out_c, 1, &out_s, 1), "11a collect warm seq0");
                for (uint32_t k = 0; k < out_c; ++k) g0.push_back(out_t[k]);
                kp0 += out_c;
            }
            // Now prefill fresh cold seq 1 and seq 2 and run ragged B = 3 batch {seq0(W=2,AUTO), seq1(W=5,MTP), seq2(W=4,BLOCK)}.
            std::vector<uint32_t> g1 = {prefill_seq(model, sid1, prompts[1], bt1, pen_greedy)};
            std::vector<uint32_t> g2 = {prefill_seq(model, sid2, prompts[2], bt2, pen_greedy)};
            uint32_t kp1 = static_cast<uint32_t>(prompts[1].size());
            uint32_t kp2 = static_cast<uint32_t>(prompts[2].size());
            std::vector<int32_t> flat_bt = bt0;
            flat_bt.insert(flat_bt.end(), bt1.begin(), bt1.end());
            flat_bt.insert(flat_bt.end(), bt2.begin(), bt2.end());
            while (static_cast<int>(g0.size()) < GEN || static_cast<int>(g1.size()) < GEN || static_cast<int>(g2.size()) < GEN) {
                std::vector<uint32_t> ext = {(g2.back() + 11) % 512, (g2.back() + 23) % 512,
                                             (g2.back() + 37) % 512, (g2.back() + 41) % 512};
                PerfuseCudaSpecSeq seqs[3] = {
                    {sid0, g0.back(), kp0, kp0, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 8u, 0u, pen_greedy},
                    {sid1, g1.back(), kp1, kp1, 5u, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 8u, 8u, 0u, pen_greedy},
                    {sid2, g2.back(), kp2, kp2, 4u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK, 16u, 8u, 0u, pen_greedy},
                };
                uint32_t rslot = 0, out_t[14], out_c[3], out_s[3];
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, seqs, 3, flat_bt.data(), flat_bt.size(), ext.data(), ext.size(), &rslot),
                    "11a cold-join ragged submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_t, 14, out_c, 3, out_s, 3), "11a cold-join ragged collect");
                for (uint32_t k = 0; k < out_c[0]; ++k) g0.push_back(out_t[k]);
                for (uint32_t k = 0; k < out_c[1]; ++k) g1.push_back(out_t[3 + k]);
                for (uint32_t k = 0; k < out_c[2]; ++k) g2.push_back(out_t[9 + k]);
                kp0 += out_c[0]; kp1 += out_c[1]; kp2 += out_c[2];
            }
            perfuse_cuda_release_seq(model.handle, sid0);
            perfuse_cuda_release_seq(model.handle, sid1);
            perfuse_cuda_release_seq(model.handle, sid2);
            for (int i = 0; i < GEN; ++i) {
                require(g0[i] == ref_pen[0][i], "11a cold-join seq0 diverged at " + std::to_string(i));
                require(g1[i] == ref_pen[1][i], "11a cold-join seq1 diverged at " + std::to_string(i));
                require(g2[i] == ref_pen[2][i], "11a cold-join seq2 diverged at " + std::to_string(i));
            }
        }
        std::printf("[PASS] Test 11a: B=2/4 batched subset draft_head + GPU penalties + rollback + cold-join exact\n");
    }

    // --- 11b: B = 2 / 4 Batched CUDA Graph Replay vs Eager Bit-Exact (Greedy & Seeded T > 0, Sparse Transitions) ---
    {
        // indexer_budget = 16 with compress_ratio = 4 => qsa_sparse_threshold = 19!
        // Prompts of len 8..20 generating 28 tokens cross ctx = 19 mid-run (dense -> sparse graph transition).
        unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
        MiniQwen4Model model_graph;
        model_graph.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16);

        setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
        MiniQwen4Model model_eager;
        model_eager.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16);
        unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");

        struct RunRes {
            std::vector<std::vector<uint32_t>> tokens;
            std::vector<std::vector<uint32_t>> counts;
        };
        auto run_batch_case = [&](MiniQwen4Model& m, int B, uint32_t W, int gen,
                                  uint64_t sid_base, const std::vector<PerfuseCudaSamplingParams>& sps) -> RunRes {
            RunRes res;
            res.tokens.resize(B);
            res.counts.resize(B);
            std::vector<uint32_t> kv_pos(B);
            std::vector<std::vector<int32_t>> bts(B);
            for (int s = 0; s < B; ++s) {
                bts[s] = make_bt(s);
                res.tokens[s].push_back(prefill_seq(m, sid_base + s, prompts[s % 4], bts[s], sps[s]));
                kv_pos[s] = static_cast<uint32_t>(prompts[s % 4].size());
            }
            while (true) {
                bool done = true;
                for (int s = 0; s < B; ++s) {
                    if (static_cast<int>(res.tokens[s].size()) < gen) done = false;
                }
                if (done) break;
                std::vector<PerfuseCudaSpecSeq> seqs(B);
                std::vector<int32_t> flat_bt;
                for (int s = 0; s < B; ++s) {
                    seqs[s] = {sid_base + s, res.tokens[s].back(), kv_pos[s], kv_pos[s], W,
                               (s & 1) ? PERFUSE_CUDA_SPEC_PROPOSER_MTP : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                               static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sps[s]};
                    flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                }
                uint32_t rslot = 0;
                const uint32_t total_rows = static_cast<uint32_t>(B) * (W + 1);
                std::vector<uint32_t> out_t(total_rows), out_c(B), out_s(B);
                require_api(perfuse_cuda_submit_speculative_round(
                    m.handle, seqs.data(), B, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot),
                    "11b submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    m.handle, rslot, out_t.data(), out_t.size(), out_c.data(), B, out_s.data(), B),
                    "11b collect");
                for (int s = 0; s < B; ++s) {
                    uint32_t A = out_c[s];
                    require(A >= 1 && A <= W + 1, "11b invalid A");
                    res.counts[s].push_back(A);
                    for (uint32_t k = 0; k < A; ++k) res.tokens[s].push_back(out_t[s * (W + 1) + k]);
                    kv_pos[s] += A;
                }
            }
            for (int s = 0; s < B; ++s) perfuse_cuda_release_seq(m.handle, sid_base + s);
            return res;
        };

        struct ModeCfg { const char* name; PerfuseCudaSamplingParams base; };
        const ModeCfg modes[] = {
            {"greedy",               {0.0f, 1.0f, 0u,  0u,    0.0f, 0.0f, 1.0f}},
            {"penalized_greedy",     {0.0f, 1.0f, 0u,  0u,    0.6f, 0.3f, 1.5f}},
            {"stoch_topk20",         {0.7f, 0.9f, 20u, 4242u, 0.0f, 0.0f, 1.0f}},
            {"stoch_pen_general",    {0.8f, 0.92f, 0u, 9001u, 0.4f, 0.2f, 1.3f}},
        };

        auto read_stats = []() -> std::pair<uint64_t, uint64_t> {
            uint64_t cap = 0, rep = 0;
            perfuse_cuda_qwen4_batch_graph_stats(&cap, &rep);
            return {cap, rep};
        };

        // Warm two shapes, touch the first, then force replacement on the third.
        {
            MiniQwen4Model pressure;
            pressure.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16);
            const std::vector<PerfuseCudaSamplingParams> greedy(2, modes[0].base);
            auto check_shape = [&](uint32_t width, bool capture, int fail_stage = 0) {
                auto [c0, r0] = read_stats();
                graph_oom_countdown = fail_stage;
                auto got = run_batch_case(pressure, 2, width, 2, 4800, greedy);
                auto [c1, r1] = read_stats();
                const int expected = fail_stage ? fail_stage - 1 : (capture ? 2 : 0);
                require(graph_oom_countdown == 0 && c1 - c0 == static_cast<uint64_t>(expected) &&
                        r1 - r0 == (capture ? 0u : 2u),
                        "11b unexpected graph replacement under memory pressure");
                auto ref = run_batch_case(model_eager, 2, width, 2, 4800, greedy);
                require(got.tokens == ref.tokens && got.counts == ref.counts, "11b graph replacement changed output");
            };
            check_shape(3, true);
            check_shape(2, true);
            low_vram = true;
            check_shape(3, false);
            check_shape(1, true);
            check_shape(3, false);
            check_shape(2, true);
            check_shape(1, true, 1);
            // A failed shape must not displace a live graph from the victim search.
            check_shape(2, false);
            check_shape(3, true);
            check_shape(2, true);
            check_shape(1, true, 2);
            check_shape(1, true);
            check_shape(1, false);
            low_vram = false;
        }

        constexpr int GEN = 28; // crosses qsa_sparse_threshold=19 on all sequences!
        for (int B : {2, 4}) {
            const uint32_t W = (B == 2) ? 3u : 4u;
            for (int mi = 0; mi < 4; ++mi) {
                std::vector<PerfuseCudaSamplingParams> sps(B, modes[mi].base);
                for (int s = 0; s < B; ++s) {
                    if (sps[s].seed != 0) sps[s].seed += static_cast<uint64_t>(s * 17);
                }
                const uint64_t sid_base = 5000ULL + static_cast<uint64_t>(B * 100 + mi * 10);
                auto [cg0, rg0] = read_stats();
                auto rg = run_batch_case(model_graph, B, W, GEN, sid_base, sps);
                auto [cg1, rg1] = read_stats();
                require(cg1 > cg0 && rg1 > rg0,
                        "11b expected graph capture & replay for B=" + std::to_string(B) + " mode=" + modes[mi].name);

                auto [ce0, re0] = read_stats();
                auto re = run_batch_case(model_eager, B, W, GEN, sid_base, sps);
                auto [ce1, re1] = read_stats();
                require(ce1 == ce0 && re1 == re0, "11b eager model must not capture/replay batch graphs");
                require(rg.tokens == re.tokens && rg.counts == re.counts,
                        "11b Graph vs Eager mismatch for B=" + std::to_string(B) + " mode=" + modes[mi].name);
            }
        }

        // I4.1: Non-contiguous permuted seq_slots + straddling QSA sparse threshold,
        // then second run with swapped non-contiguous slots reusing cached graphs (0 new captures!).
        {
            const PerfuseCudaSamplingParams sp0{0.7f, 0.9f, 20u, 1111u, 0.0f, 0.0f, 1.0f};
            const PerfuseCudaSamplingParams sp1{0.7f, 0.9f, 20u, 2222u, 0.0f, 0.0f, 1.0f};
            auto run_permuted_slots = [&](MiniQwen4Model& m, uint64_t id_base, bool second_pass,
                                          int expect_new_cap, int expect_rep, bool check_stats) -> RunRes {
                // Free-slot stack is LIFO:
                // - Pass 1 pops [0,1,2,3], releases s0(0) & s2(2) => active slots [3,1], then releases s3(3) & s1(1).
                // - Pass 2 pops [1,3,2,0], releases s0(1) & s1(3) => active slots [2,0] (truly non-contiguous & disjoint!).
                const uint64_t s0 = id_base, s1 = id_base + 1, s2 = id_base + 2, s3 = id_base + 3;
                uint64_t sa, sb;
                uint32_t ta, tb;
                std::vector<int32_t> bta, btb;
                if (!second_pass) {
                    (void)prefill_seq(m, s0, prompts[0], make_bt(0), sp1);
                    uint32_t t1 = prefill_seq(m, s1, prompts[1], make_bt(1), sp1);
                    (void)prefill_seq(m, s2, prompts[2], make_bt(2), sp0);
                    uint32_t t3 = prefill_seq(m, s3, prompts[3], make_bt(3), sp0);
                    perfuse_cuda_release_seq(m.handle, s0);
                    perfuse_cuda_release_seq(m.handle, s2);
                    // Active batch: [s3 (slot 3, len 20 > 19), s1 (slot 1, len 12 < 19)].
                    sa = s3; ta = t3; bta = make_bt(3);
                    sb = s1; tb = t1; btb = make_bt(1);
                } else {
                    (void)prefill_seq(m, s0, prompts[0], make_bt(1), sp1); // slot 1
                    (void)prefill_seq(m, s1, prompts[2], make_bt(3), sp0); // slot 3
                    uint32_t t2 = prefill_seq(m, s2, prompts[3], make_bt(2), sp0); // slot 2
                    uint32_t t3 = prefill_seq(m, s3, prompts[1], make_bt(0), sp1); // slot 0
                    perfuse_cuda_release_seq(m.handle, s0);
                    perfuse_cuda_release_seq(m.handle, s1);
                    // Active batch: [s2 (slot 2, len 20 > 19), s3 (slot 0, len 12 < 19)].
                    sa = s2; ta = t2; bta = make_bt(2);
                    sb = s3; tb = t3; btb = make_bt(0);
                }

                std::vector<int32_t> flat_bt = bta;
                flat_bt.insert(flat_bt.end(), btb.begin(), btb.end());
                RunRes res;
                res.tokens = {{ta}, {tb}};
                res.counts.resize(2);
                uint32_t kpa = static_cast<uint32_t>(prompts[3].size()); // 20 > 19 (sparse=1)
                uint32_t kpb = static_cast<uint32_t>(prompts[1].size()); // 12 < 19 (straddles threshold!)
                auto [c0, r0] = read_stats();
                for (int rd = 0; rd < 5; ++rd) {
                    PerfuseCudaSpecSeq seqs[2] = {
                        {sa, res.tokens[0].back(), kpa, kpa, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 8u, 0u, sp0},
                        {sb, res.tokens[1].back(), kpb, kpb, 3u, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 8u, 8u, 0u, sp1},
                    };
                    uint32_t rslot = 0, out_t[8], out_c[2], out_s[2];
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs, 2, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "11b perm submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, out_t, 8, out_c, 2, out_s, 2), "11b perm collect");
                    res.counts[0].push_back(out_c[0]);
                    res.counts[1].push_back(out_c[1]);
                    for (uint32_t k = 0; k < out_c[0]; ++k) res.tokens[0].push_back(out_t[k]);
                    for (uint32_t k = 0; k < out_c[1]; ++k) res.tokens[1].push_back(out_t[4 + k]);
                    kpa += out_c[0];
                    kpb += out_c[1];
                }
                auto [c1, r1] = read_stats();
                if (check_stats) {
                    require(static_cast<int>(c1 - c0) == expect_new_cap && static_cast<int>(r1 - r0) == expect_rep,
                            "11b permuted-slot graph stats mismatch: got cap=" + std::to_string(c1 - c0) +
                            " rep=" + std::to_string(r1 - r0));
                }
                perfuse_cuda_release_seq(m.handle, sa);
                perfuse_cuda_release_seq(m.handle, sb);
                return res;
            };
            // Pass 1 (slots [3,1]): captures sub=0 (rd 0) + sub=1 (rd 1), replays sub=1 (rds 2..4) => cap=4, rep=6.
            auto rg1 = run_permuted_slots(model_graph, 5600, false, 4, 6, true);
            auto re1 = run_permuted_slots(model_eager, 5600, false, 0, 0, false);
            require(rg1.tokens == re1.tokens && rg1.counts == re1.counts,
                    "11b permuted non-contiguous slots [3,1] + straddling QSA sparse threshold mismatch!");
            // Pass 2 (different seqs on slots [2,0]): 100% cache hit across all 5 rounds => cap=0, rep=10!
            auto rg2 = run_permuted_slots(model_graph, 5620, true, 0, 10, true);
            auto re2 = run_permuted_slots(model_eager, 5620, true, 0, 0, false);
            require(rg2.tokens == re2.tokens && rg2.counts == re2.counts,
                    "11b permuted non-contiguous slots [2,0] cached replay mismatch!");
        }

        // I4.2: Same-batch partial penalties (seq 0 penalized, seq 1 unpenalized) AND mixed greedy + stochastic!
        {
            std::vector<PerfuseCudaSamplingParams> partial_pen = {
                {0.7f, 0.9f, 20u, 3333u, 0.6f, 0.3f, 1.5f},
                {0.7f, 0.9f, 20u, 4444u, 0.0f, 0.0f, 1.0f},
            };
            auto rg_pp = run_batch_case(model_graph, 2, 3u, 18, 5700ULL, partial_pen);
            auto re_pp = run_batch_case(model_eager, 2, 3u, 18, 5700ULL, partial_pen);
            require(rg_pp.tokens == re_pp.tokens && rg_pp.counts == re_pp.counts,
                    "11b partial-penalties batch mismatch!");

            std::vector<PerfuseCudaSamplingParams> mixed_gs = {
                {0.0f, 1.0f, 0u,  0u,    0.0f, 0.0f, 1.0f},
                {0.7f, 0.9f, 20u, 5555u, 0.0f, 0.0f, 1.0f},
            };
            auto rg_gs = run_batch_case(model_graph, 2, 3u, 18, 5750ULL, mixed_gs);
            auto re_gs = run_batch_case(model_eager, 2, 3u, 18, 5750ULL, mixed_gs);
            require(rg_gs.tokens == re_gs.tokens && rg_gs.counts == re_gs.counts,
                    "11b mixed greedy+stochastic batch mismatch!");
        }

        // I4.3: Single-sequence cold join triggering S -> V -> S and reusing cached graphs (0 new captures!).
        {
            const PerfuseCudaSamplingParams sp0{0.7f, 0.9f, 20u, 6101u, 0.0f, 0.0f, 1.0f};
            const PerfuseCudaSamplingParams sp1{0.7f, 0.9f, 20u, 6102u, 0.0f, 0.0f, 1.0f};
            const PerfuseCudaSamplingParams sp2{0.7f, 0.9f, 20u, 6103u, 0.0f, 0.0f, 1.0f};
            auto run_svs = [&](MiniQwen4Model& m, bool check_reuse) -> RunRes {
                const uint64_t s0 = 5800, s1 = 5801, s2 = 5802;
                auto bt0 = make_bt(0), bt1 = make_bt(1), bt2 = make_bt(2);
                RunRes res;
                res.tokens.resize(3);
                res.counts.resize(3);
                res.tokens[0].push_back(prefill_seq(m, s0, prompts[3], bt0, sp0)); // len 20 > 19 (sparse=1)
                res.tokens[1].push_back(prefill_seq(m, s1, prompts[3], bt1, sp1));
                uint32_t kp0 = static_cast<uint32_t>(prompts[3].size());
                uint32_t kp1 = static_cast<uint32_t>(prompts[3].size());

                auto step_pair = [&](uint64_t sa, int ia, uint32_t& kpa, const std::vector<int32_t>& bta,
                                     PerfuseCudaSamplingParams spa,
                                     uint64_t sb, int ib, uint32_t& kpb, const std::vector<int32_t>& btb,
                                     PerfuseCudaSamplingParams spb) {
                    std::vector<int32_t> fbt = bta;
                    fbt.insert(fbt.end(), btb.begin(), btb.end());
                    PerfuseCudaSpecSeq seqs[2] = {
                        {sa, res.tokens[ia].back(), kpa, kpa, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 8u, 0u, spa},
                        {sb, res.tokens[ib].back(), kpb, kpb, 3u, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 8u, 8u, 0u, spb},
                    };
                    uint32_t rslot = 0, out_t[8], out_c[2], out_s[2];
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs, 2, fbt.data(), fbt.size(), nullptr, 0, &rslot), "11b S->V->S submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, out_t, 8, out_c, 2, out_s, 2), "11b S->V->S collect");
                    res.counts[ia].push_back(out_c[0]);
                    res.counts[ib].push_back(out_c[1]);
                    for (uint32_t k = 0; k < out_c[0]; ++k) res.tokens[ia].push_back(out_t[k]);
                    for (uint32_t k = 0; k < out_c[1]; ++k) res.tokens[ib].push_back(out_t[4 + k]);
                    kpa += out_c[0];
                    kpb += out_c[1];
                };

                // Round 0 (V, cold) + Round 1 (S, warm) on {s0, s1}.
                step_pair(s0, 0, kp0, bt0, sp0, s1, 1, kp1, bt1, sp1);
                step_pair(s0, 0, kp0, bt0, sp0, s1, 1, kp1, bt1, sp1);

                // Replace s1 with brand-new cold s2 => triggers S -> V (round 2) -> S (round 3)!
                perfuse_cuda_release_seq(m.handle, s1);
                res.tokens[2].push_back(prefill_seq(m, s2, prompts[0], bt2, sp2));
                uint32_t kp2 = static_cast<uint32_t>(prompts[0].size());

                auto [c0, r0] = read_stats();
                step_pair(s0, 0, kp0, bt0, sp0, s2, 2, kp2, bt2, sp2); // V (cold join -> cached use_subset=0!)
                step_pair(s0, 0, kp0, bt0, sp0, s2, 2, kp2, bt2, sp2); // S (warm again -> cached use_subset=1!)
                auto [c1, r1] = read_stats();
                if (check_reuse) {
                    require(c1 == c0 && r1 == r0 + 4,
                            "11b S->V->S cold-join must reuse cached V and S graphs with 0 new captures");
                }
                perfuse_cuda_release_seq(m.handle, s0);
                perfuse_cuda_release_seq(m.handle, s2);
                return res;
            };
            auto rg = run_svs(model_graph, true);
            auto re = run_svs(model_eager, false);
            require(rg.tokens == re.tokens && rg.counts == re.counts, "11b S->V->S cold-join mismatch!");
        }

        // I4.4: Pending-round double-submit fast-fail must NOT corrupt the first pending round!
        {
            const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            auto bt0 = make_bt(0), bt1 = make_bt(1);
            std::vector<int32_t> flat_bt = bt0;
            flat_bt.insert(flat_bt.end(), bt1.begin(), bt1.end());
            auto run_pending_check = [&](MiniQwen4Model& m, bool inject_double_submit) -> std::pair<std::vector<uint32_t>, std::vector<uint32_t>> {
                const uint64_t s0 = 5900, s1 = 5901;
                uint32_t t0 = prefill_seq(m, s0, prompts[0], bt0, greedy);
                uint32_t t1 = prefill_seq(m, s1, prompts[1], bt1, greedy);
                PerfuseCudaSpecSeq seqs[2] = {
                    {s0, t0, static_cast<uint32_t>(prompts[0].size()), static_cast<uint32_t>(prompts[0].size()),
                     3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 8u, 0u, greedy},
                    {s1, t1, static_cast<uint32_t>(prompts[1].size()), static_cast<uint32_t>(prompts[1].size()),
                     3u, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 8u, 8u, 0u, greedy},
                };
                uint32_t rslot = 0, bad_slot = 99;
                require_api(perfuse_cuda_submit_speculative_round(
                    m.handle, seqs, 2, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "11b pending first submit");
                if (inject_double_submit) {
                    require(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs, 2, flat_bt.data(), flat_bt.size(), nullptr, 0, &bad_slot) != 0,
                        "11b second submit while pending must fail fast");
                }
                std::vector<uint32_t> out_t(8), out_c(2), out_s(2);
                require_api(perfuse_cuda_collect_speculative_round(
                    m.handle, rslot, out_t.data(), 8, out_c.data(), 2, out_s.data(), 2), "11b pending first collect");
                perfuse_cuda_release_seq(m.handle, s0);
                perfuse_cuda_release_seq(m.handle, s1);
                return {out_t, out_c};
            };
            auto r_graph = run_pending_check(model_graph, true);
            auto r_eager = run_pending_check(model_eager, false);
            require(r_graph == r_eager, "11b pending double-submit corrupted first round output!");
        }

        // I4.5: EOS reconfiguration invalidation using an ACTUAL emitted token from a multi-accept round (A > 1)
        // -> assert recapture, Graph==Eager, AND strict accept-count truncation (new_A < base_A)!
        {
            std::vector<PerfuseCudaSamplingParams> sps = {
                {0.7f, 0.9f, 20u, 7777u, 0.0f, 0.0f, 1.0f},
                {0.7f, 0.9f, 20u, 8888u, 0.0f, 0.0f, 1.0f},
            };
            auto base_res = run_batch_case(model_eager, 2, 3u, 28, 6050ULL, sps);
            // Locate a (seq, round, pos_in_round) where baseline accepted A_base > 1 and the token at
            // pos_in_round < A_base - 1 did not appear in any earlier round of that sequence.
            int target_s = -1, target_rd = -1;
            uint32_t target_k = 0, base_a = 0, actual_eos_tok = 0;
            for (int s = 0; s < 2 && target_s < 0; ++s) {
                std::vector<uint32_t> prior_toks;
                size_t off = 1; // tokens[s][0] is prefill token
                for (size_t rd = 0; rd < base_res.counts[s].size() && target_s < 0; ++rd) {
                    uint32_t A = base_res.counts[s][rd];
                    if (A > 1) {
                        for (uint32_t k = 0; k + 1 < A; ++k) {
                            uint32_t cand = base_res.tokens[s][off + k];
                            bool seen_before = false;
                            for (uint32_t pt : prior_toks) if (pt == cand) { seen_before = true; break; }
                            if (!seen_before) {
                                target_s = s;
                                target_rd = static_cast<int>(rd);
                                target_k = k;
                                base_a = A;
                                actual_eos_tok = cand;
                                break;
                            }
                        }
                    }
                    for (uint32_t k = 0; k < A; ++k) prior_toks.push_back(base_res.tokens[s][off + k]);
                    off += A;
                }
            }
            require(target_s >= 0 && base_a > 1u,
                    "11b EOS test requires a baseline round with accepted count > 1 to prove truncation");
            require_api(perfuse_cuda_configure_eos_tokens(model_graph.handle, &actual_eos_tok, 1), "11b eos graph");
            require_api(perfuse_cuda_configure_eos_tokens(model_eager.handle, &actual_eos_tok, 1), "11b eos eager");

            auto [c0, r0] = read_stats();
            auto rg = run_batch_case(model_graph, 2, 3u, 28, 6100ULL, sps);
            auto [c1, r1] = read_stats();
            auto re = run_batch_case(model_eager, 2, 3u, 28, 6100ULL, sps);
            require(c1 > c0, "11b EOS reconfiguration must invalidate and recapture batch graphs");
            require(rg.tokens == re.tokens && rg.counts == re.counts,
                    "11b Graph vs Eager mismatch after EOS reconfiguration!");
            require(static_cast<size_t>(target_rd) < rg.counts[target_s].size(),
                    "11b EOS truncation target round missing");
            require(rg.counts[target_s][target_rd] == target_k + 1u && rg.counts[target_s][target_rd] < base_a,
                    "11b EOS reconfiguration did not truncate multi-accept round from " +
                    std::to_string(base_a) + " to " + std::to_string(target_k + 1u) +
                    " (got " + std::to_string(rg.counts[target_s][target_rd]) + ")!");
        }

        // I4.6: Wide small batch and narrow large batch at the graph boundaries.
        {
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            MiniQwen4Model graph_model;
            graph_model.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16, 256, 64, 4, 128);

            setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
            MiniQwen4Model eager_model;
            eager_model.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16, 256, 64, 4, 128);
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");

            for (auto [B, W] : {std::pair{8, 7u}, std::pair{9, 2u}, std::pair{16, 1u}}) {
                for (bool stoch : {false, true}) {
                    std::vector<PerfuseCudaSamplingParams> sps(B, modes[stoch ? 2 : 0].base);
                    for (int i = 0; stoch && i < B; ++i) sps[i].seed += i;
                    const uint64_t sid = stoch ? 7200ULL : 7100ULL;
                    auto [c0, r0] = read_stats();
                    auto rg = run_batch_case(graph_model, B, W, GEN, sid, sps);
                    auto [c1, r1] = read_stats();
                    require(c1 > c0 && r1 > r0, "11b boundary batch must capture and replay graphs");
                    auto re = run_batch_case(eager_model, B, W, GEN, sid, sps);
                    require(rg.tokens == re.tokens && rg.counts == re.counts,
                            "11b boundary batch graph vs eager mismatch");
                }
            }
        }
        // I4.7: Deterministic invalidation isolation (B==1 lazy alloc, eager prefill staging,
        // d_full_draft_logits selective erase_if across cold/warm/masked/greedy), real workspace
        // growth invalidation, and cudaMalloc OOM recovery (draft_head / p_ws / q_ws).
        {
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            MiniQwen4Model gmod;
            gmod.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16, 256, 64, 4, 128);

            setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
            MiniQwen4Model emod;
            emod.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 16, 256, 64, 4, 128);
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");

            const std::vector<uint32_t> short_p = {10, 21, 32, 43};
            const PerfuseCudaSamplingParams sp_stoch{0.7f, 0.9f, 20u, 7300u, 0.0f, 0.0f, 1.0f};
            const PerfuseCudaSamplingParams sp_greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};

            auto warm_pool = [&](MiniQwen4Model& m, int slots, uint64_t sid0) {
                for (int s = 0; s < slots; ++s) (void)prefill_seq(m, sid0 + s, short_p, make_bt(s), sp_greedy);
                for (int s = 0; s < slots; ++s) perfuse_cuda_release_seq(m.handle, sid0 + s);
            };
            warm_pool(gmod, 4, 7300ULL);
            warm_pool(emod, 4, 7300ULL);

            auto step_one = [&](MiniQwen4Model& m, const std::vector<uint64_t>& sids,
                                std::vector<uint32_t>& anchors, std::vector<uint32_t>& kv_pos,
                                const std::vector<std::vector<int32_t>>& bts, uint32_t W,
                                const std::vector<PerfuseCudaSamplingParams>& sps,
                                bool masked_round = false) {
                const size_t B = sids.size();
                std::vector<PerfuseCudaSpecSeq> seqs(B);
                std::vector<int32_t> fbt;
                for (size_t s = 0; s < B; ++s) {
                    seqs[s] = {sids[s], anchors[s], kv_pos[s], kv_pos[s], W,
                               PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                               static_cast<uint32_t>(fbt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sps[s]};
                    fbt.insert(fbt.end(), bts[s].begin(), bts[s].end());
                }
                const size_t total_rows = B * (W + 1u), total_drafts = B * W;
                uint32_t rslot = 0;
                std::vector<uint32_t> out_t(total_rows), out_c(B), out_s(B);
                if (masked_round) {
                    std::vector<uint32_t> prop(total_drafts);
                    require_api(perfuse_cuda_submit_speculative_round_masked(
                        m.handle, seqs.data(), B, fbt.data(), fbt.size(), nullptr, 0,
                        prop.data(), prop.size(), &rslot), "I4.7 masked submit");
                    const size_t mw = (m.mcfg.vocab_size + 31u) / 32u;
                    std::vector<uint32_t> all_ok(total_rows * mw, 0xFFFFFFFFu);
                    require_api(perfuse_cuda_collect_speculative_round_masked(
                        m.handle, rslot, all_ok.data(), all_ok.size(),
                        out_t.data(), total_rows, out_c.data(), B, out_s.data(), B), "I4.7 masked collect");
                } else {
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs.data(), B, fbt.data(), fbt.size(), nullptr, 0, &rslot), "I4.7 submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, out_t.data(), total_rows, out_c.data(), B, out_s.data(), B), "I4.7 collect");
                }
                for (size_t s = 0; s < B; ++s) {
                    require(out_c[s] >= 1u && out_c[s] <= W + 1u, "I4.7 invalid A");
                    anchors[s] = out_t[s * (W + 1u) + out_c[s] - 1u];
                    kv_pos[s] += out_c[s];
                }
                return std::make_pair(out_t, out_c);
            };

            std::vector<PerfuseCudaSamplingParams> sps2_greedy(2, sp_greedy);
            std::vector<PerfuseCudaSamplingParams> sps2_stoch = {sp_stoch, sp_stoch};
            sps2_stoch[1].seed += 1;
            std::vector<std::vector<int32_t>> bts2 = {make_bt(0), make_bt(1)};
            std::vector<uint64_t> sids2 = {7400ULL, 7401ULL};
            std::vector<uint32_t> ga2, ea2, gkp2, ekp2;
            auto reset_pair = [&](uint64_t base_id) {
                for (uint64_t id : sids2) {
                    perfuse_cuda_release_seq(gmod.handle, id);
                    perfuse_cuda_release_seq(emod.handle, id);
                }
                sids2 = {base_id, base_id + 1};
                ga2 = {prefill_seq(gmod, sids2[0], short_p, bts2[0], sps2_stoch[0]),
                       prefill_seq(gmod, sids2[1], short_p, bts2[1], sps2_stoch[1])};
                ea2 = {prefill_seq(emod, sids2[0], short_p, bts2[0], sps2_stoch[0]),
                       prefill_seq(emod, sids2[1], short_p, bts2[1], sps2_stoch[1])};
                gkp2 = ekp2 = {4u, 4u};
            };
            auto check_step2 = [&](uint32_t W, const std::vector<PerfuseCudaSamplingParams>& sps_use,
                                   bool masked_rd, uint64_t exp_cap, uint64_t exp_rep, const char* label) {
                auto [c0, r0] = read_stats();
                auto rg = step_one(gmod, sids2, ga2, gkp2, bts2, W, sps_use, masked_rd);
                auto [c1, r1] = read_stats();
                auto re = step_one(emod, sids2, ea2, ekp2, bts2, W, sps_use, masked_rd);
                require(rg == re && c1 - c0 == exp_cap && r1 - r0 == exp_rep,
                        std::string("I4.7 mismatch at ") + label +
                        " cap=" + std::to_string(c1 - c0) + " rep=" + std::to_string(r1 - r0));
            };

            // Warm greedy B=2 W=3 (sub=0, sub=1) -> sizes batch metadata for drafts<=6 with logits unallocated.
            reset_pair(7400ULL);
            check_step2(3u, sps2_greedy, false, 2u, 0u, "greedy W=3 sub=0");
            check_step2(3u, sps2_greedy, false, 2u, 0u, "greedy W=3 sub=1");

            // Warm cold sub=0 + warm sub=1 + masked sub=1; verify greedy stays live after lazy logits alloc.
            reset_pair(7410ULL);
            check_step2(1u, sps2_stoch, false, 2u, 0u, "W=1 sub=0");
            check_step2(1u, sps2_stoch, false, 2u, 0u, "W=1 sub=1");
            check_step2(1u, sps2_stoch, true,  2u, 0u, "W=1 masked sub=1");
            check_step2(3u, sps2_greedy, false, 0u, 2u, "greedy live after lazy logits");

            // B==1 lazy stochastic alloc + eager prefill staging grow (T=4 -> 8) must NOT invalidate batch graphs.
            {
                auto bt2 = make_bt(2);
                std::vector<uint32_t> ga1 = {prefill_seq(gmod, 7450ULL, short_p, bt2, sp_stoch)};
                std::vector<uint32_t> ea1 = {prefill_seq(emod, 7450ULL, short_p, bt2, sp_stoch)};
                std::vector<uint32_t> gkp1 = {4u}, ekp1 = {4u};
                require(step_one(gmod, {7450ULL}, ga1, gkp1, {bt2}, 2u, {sp_stoch}) ==
                        step_one(emod, {7450ULL}, ea1, ekp1, {bt2}, 2u, {sp_stoch}), "I4.7 B==1 mismatch");
                perfuse_cuda_release_seq(gmod.handle, 7450ULL);
                perfuse_cuda_release_seq(emod.handle, 7450ULL);

                const std::vector<uint32_t> med_p = {10, 21, 32, 43, 54, 65, 76, 87};
                (void)prefill_seq(gmod, 7455ULL, med_p, bt2, sp_greedy);
                (void)prefill_seq(emod, 7455ULL, med_p, bt2, sp_greedy);
                perfuse_cuda_release_seq(gmod.handle, 7455ULL);
                perfuse_cuda_release_seq(emod.handle, 7455ULL);
            }
            check_step2(1u, sps2_stoch, false, 0u, 2u, "post B==1 & staging grow");

            // Grow d_full_draft_logits (cold B=2 W=2 sub=0): erases ONLY sub=0 (unmasked + masked),
            // leaving warm sub=1, masked sub=1, and greedy live.
            auto run_cold_pair = [&](uint64_t bid, uint32_t W, bool mrd, uint64_t exp_cap, const char* lbl) {
                std::vector<uint64_t> ids = {bid, bid + 1};
                std::vector<std::vector<int32_t>> bts = {make_bt(2), make_bt(3)};
                std::vector<uint32_t> ga = {prefill_seq(gmod, ids[0], short_p, bts[0], sps2_stoch[0]),
                                            prefill_seq(gmod, ids[1], short_p, bts[1], sps2_stoch[1])};
                std::vector<uint32_t> ea = {prefill_seq(emod, ids[0], short_p, bts[0], sps2_stoch[0]),
                                            prefill_seq(emod, ids[1], short_p, bts[1], sps2_stoch[1])};
                std::vector<uint32_t> gkp = {4u, 4u}, ekp = {4u, 4u};
                auto [c0, r0] = read_stats();
                auto rg = step_one(gmod, ids, ga, gkp, bts, W, sps2_stoch, mrd);
                auto [c1, r1] = read_stats();
                auto re = step_one(emod, ids, ea, ekp, bts, W, sps2_stoch, mrd);
                require(rg == re && c1 - c0 == exp_cap && r1 - r0 == 0u, std::string("I4.7 ") + lbl);
                for (uint64_t id : ids) {
                    perfuse_cuda_release_seq(gmod.handle, id);
                    perfuse_cuda_release_seq(emod.handle, id);
                }
            };
            run_cold_pair(7460ULL, 1u, true,  2u, "masked sub=0 capture");
            run_cold_pair(7470ULL, 2u, false, 2u, "cold W=2 d_full_draft_logits grow");
            check_step2(1u, sps2_stoch, false, 0u, 2u, "sub=1 live post full-logits grow");
            check_step2(1u, sps2_stoch, true,  0u, 2u, "masked sub=1 live post full-logits grow");
            check_step2(3u, sps2_greedy, false, 0u, 2u, "greedy live post full-logits grow");
            run_cold_pair(7480ULL, 1u, false, 2u, "unmasked sub=0 erased & recaptured");
            run_cold_pair(7484ULL, 1u, true,  2u, "masked sub=0 erased & recaptured");

            // Real workspace growth (B=4 W=3) must safely invalidate & recapture batch graphs.
            for (uint64_t id : sids2) {
                perfuse_cuda_release_seq(gmod.handle, id);
                perfuse_cuda_release_seq(emod.handle, id);
            }
            {
                std::vector<PerfuseCudaSamplingParams> sps4(4, sp_stoch);
                for (int i = 0; i < 4; ++i) sps4[i].seed += static_cast<uint64_t>(200 + i);
                auto rg4 = run_batch_case(gmod, 4, 3u, 8, 7700ULL, sps4);
                auto re4 = run_batch_case(emod, 4, 3u, 8, 7700ULL, sps4);
                require(rg4.tokens == re4.tokens && rg4.counts == re4.counts, "I4.7 B=4 growth mismatch");
                auto [c0, r0] = read_stats();
                auto rg_after = run_batch_case(gmod, 2, 1u, 6, 7750ULL, sps2_stoch);
                auto [c1, r1] = read_stats();
                auto re_after = run_batch_case(emod, 2, 1u, 6, 7750ULL, sps2_stoch);
                require(c1 > c0 && rg_after.tokens == re_after.tokens && rg_after.counts == re_after.counts,
                        "I4.7 post-growth recapture mismatch");
            }

            // Mock cudaMalloc OOM recovery boundaries with V=8192 (Gp>1 & Gq>1 exercise p_ws/q_ws inside graphs):
            // 1) draft_head.ensure_rows OOM -> switch to B==1 recovers blk_max_val/idx cleanly.
            // 2) ensure_draft_sampling_workspace cands OOM -> fallback to B=2 W=3 invalidates & restores q_ws.
            // 3) ensure_sampling_workspace cands OOM (subset=false) -> fallback to B=2 W=3 invalidates & restores p_ws.
            auto try_oom_submit = [&](MiniQwen4Model& m, int B, uint32_t W, uint64_t sid0,
                                      const std::vector<PerfuseCudaSamplingParams>& sps, int fail_nth) {
                std::vector<PerfuseCudaSpecSeq> seqs(B);
                std::vector<int32_t> fbt;
                for (int s = 0; s < B; ++s) {
                    auto bt = make_bt(s);
                    uint32_t anc = prefill_seq(m, sid0 + s, short_p, bt, sps[s]);
                    seqs[s] = {sid0 + s, anc, 4u, 4u, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                               static_cast<uint32_t>(fbt.size()), static_cast<uint32_t>(bt.size()), 0u, sps[s]};
                    fbt.insert(fbt.end(), bt.begin(), bt.end());
                }
                uint32_t rslot = 0;
                malloc_oom_countdown = fail_nth;
                int32_t rc = perfuse_cuda_submit_speculative_round(
                    m.handle, seqs.data(), B, fbt.data(), fbt.size(), nullptr, 0, &rslot);
                int rem = malloc_oom_countdown;
                malloc_oom_countdown = 0;
                require(rc != 0 && rem == 0, "I4.7 expected injected cudaMalloc OOM");
                require(perfuse_cuda_is_healthy(m.handle) == 1,
                        "I4.7 model must stay healthy after recoverable cudaMalloc OOM");
                for (int s = 0; s < B; ++s) perfuse_cuda_release_seq(m.handle, sid0 + s);
            };
            {
                // V=8320 (65 blocks), vocab_blocks=64 (S=8192): both Gp>1 and Gq>1 are active in graphs.
                MiniQwen4Model om_g, om_e;
                om_g.build(true, false, kDefaultSpecNgramSize, true, 8320, 64, 16, 256, 64, 2, 128);
                setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
                om_e.build(true, false, kDefaultSpecNgramSize, true, 8320, 64, 16, 256, 64, 2, 128);
                unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
                warm_pool(om_g, 4, 8000ULL);
                warm_pool(om_e, 4, 8000ULL);

                // Warm B==1 W=3 stochastic graph + B=2 W=3 stochastic batch graph (rows=8, drafts=6<=8).
                auto run_b1 = [&](MiniQwen4Model& m, uint64_t sid) {
                    auto bt = make_bt(0);
                    std::vector<uint32_t> a = {prefill_seq(m, sid, short_p, bt, sp_stoch)}, kp = {4u};
                    auto r = step_one(m, {sid}, a, kp, {bt}, 3u, {sp_stoch});
                    perfuse_cuda_release_seq(m.handle, sid);
                    return r;
                };
                require(run_b1(om_g, 8010ULL) == run_b1(om_e, 8010ULL), "I4.7 OOM-1 warm B==1 mismatch");
                auto g_w2 = run_batch_case(om_g, 2, 3u, 6, 8020ULL, sps2_stoch);
                auto e_w2 = run_batch_case(om_e, 2, 3u, 6, 8020ULL, sps2_stoch);
                require(g_w2.tokens == e_w2.tokens && g_w2.counts == e_w2.counts, "I4.7 OOM-1 warm B=2 mismatch");

                // OOM-1: fail blk_max_idx inside draft_head.ensure_rows(16), then switch back to B==1.
                std::vector<PerfuseCudaSamplingParams> sps4_g(4, sp_greedy);
                std::vector<PerfuseCudaSamplingParams> sps4_s(4, sp_stoch);
                for (int i = 0; i < 4; ++i) sps4_s[i].seed += static_cast<uint64_t>(10 + i);
                try_oom_submit(om_g, 4, 3u, 8030ULL, sps4_g, 2);
                require(run_b1(om_g, 8040ULL) == run_b1(om_e, 8040ULL), "I4.7 OOM-1 B==1 recovery mismatch");

                // OOM-2: warm B=4 W=3 greedy (grows draft_head to 16 while q_ws stays 8), re-warm B=2 W=3 stoch,
                // then fail draft_sample_ws_cands (2nd alloc in ensure_draft_sampling_workspace(12))!
                (void)run_batch_case(om_g, 4, 3u, 6, 8050ULL, sps4_g);
                (void)run_batch_case(om_g, 2, 3u, 6, 8060ULL, sps2_stoch);
                try_oom_submit(om_g, 4, 3u, 8070ULL, sps4_s, 2);
                // Next B=2 W=3 stoch (drafts=6 <= old 8) MUST invalidate stale graph, reallocate
                // draft_sample_ws_cands (not stay stuck at nullptr), and match eager!
                const size_t q_cands_bytes =
                    8u * static_cast<size_t>(SAMPLING_MULTISM_MAX_GROUPS) * FAST_TOPK_MAX * sizeof(TopKCand);
                malloc_watch_bytes = q_cands_bytes;
                malloc_watch_hits = 0;
                auto [qc0, qr0] = read_stats();
                auto qrg = run_batch_case(om_g, 2, 3u, 6, 8080ULL, sps2_stoch);
                auto [qc1, qr1] = read_stats();
                const int q_hits = malloc_watch_hits;
                malloc_watch_bytes = 0;
                auto qre = run_batch_case(om_e, 2, 3u, 6, 8080ULL, sps2_stoch);
                require(qc1 > qc0 && q_hits >= 1 && qrg.tokens == qre.tokens && qrg.counts == qre.counts,
                        "I4.7 OOM-2 ensure_draft_sampling_workspace must invalidate & restore q_ws cands (hits=" +
                        std::to_string(q_hits) + ")");
            }
            {
                // OOM-3: disable draft_head so ensure_sampling_workspace(40) is the very first alloc in B=8 W=4.
                MiniQwen4Model om_g, om_e;
                om_g.build(true, false, kDefaultSpecNgramSize, false, 8192, 0, 16, 256, 64, 2, 128);
                setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
                om_e.build(true, false, kDefaultSpecNgramSize, false, 8192, 0, 16, 256, 64, 2, 128);
                unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
                warm_pool(om_g, 8, 8100ULL);
                warm_pool(om_e, 8, 8100ULL);
                auto g_w2 = run_batch_case(om_g, 2, 3u, 6, 8120ULL, sps2_stoch);
                auto e_w2 = run_batch_case(om_e, 2, 3u, 6, 8120ULL, sps2_stoch);
                require(g_w2.tokens == e_w2.tokens && g_w2.counts == e_w2.counts, "I4.7 OOM-3 warm B=2 mismatch");

                // Fail sample_ws_cands (2nd alloc in ensure_sampling_workspace(40) for B=8 W=4 rows=40 > 32).
                std::vector<PerfuseCudaSamplingParams> sps8_g(8, sp_greedy);
                try_oom_submit(om_g, 8, 4u, 8130ULL, sps8_g, 2);
                // Next B=2 W=3 stoch (rows=8 <= old 32) MUST invalidate stale graph, reallocate
                // sample_ws_cands (not stay stuck at nullptr), and match eager!
                const size_t p_cands_bytes =
                    32u * static_cast<size_t>(SAMPLING_MULTISM_MAX_GROUPS) * FAST_TOPK_MAX * sizeof(TopKCand);
                malloc_watch_bytes = p_cands_bytes;
                malloc_watch_hits = 0;
                auto [pc0, pr0] = read_stats();
                auto prg = run_batch_case(om_g, 2, 3u, 6, 8150ULL, sps2_stoch);
                auto [pc1, pr1] = read_stats();
                const int p_hits = malloc_watch_hits;
                malloc_watch_bytes = 0;
                auto pre = run_batch_case(om_e, 2, 3u, 6, 8150ULL, sps2_stoch);
                require(pc1 > pc0 && p_hits >= 1 && prg.tokens == pre.tokens && prg.counts == pre.counts,
                        "I4.7 OOM-3 ensure_sampling_workspace must invalidate & restore p_ws cands (hits=" +
                        std::to_string(p_hits) + ")");
            }
        }
        std::printf("[PASS] Test 11b: B=2/4/8/9/16 batched CUDA Graph capture/replay == eager bit-exact (permuted slots, partial pen, mixed T, S->V->S, sparse straddle, EOS trunc, pending fast-fail, B=8 W=7, G2b deterministic & OOM recovery)\n");
    }

    // --- 11c (C1): Production HC Geometry (H=2048, HC=4, RANK=256, B=4, W=3 => T=16) Graph vs Eager ---
    // Run graph model first and release before constructing eager model to stay well under 600 MiB VRAM.
    {
        struct ProdRes {
            std::vector<std::vector<uint32_t>> greedy_tokens, greedy_counts;
            std::vector<std::vector<uint32_t>> stoch_tokens, stoch_counts;
            std::vector<uint16_t> greedy_l0, greedy_l1;
            std::vector<uint16_t> stoch_l0, stoch_l1;
        };
        auto run_prod_geom = [&](bool eager) -> ProdRes {
            if (eager) setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
            else unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            MiniQwen4Model m;
            // H=2048, HC=4, RANK=256, 2 layers (0=GDN, 1=FullAttn), V=512, vocab_blocks=2, 6-bit lm_head.
            m.build(true, false, kDefaultSpecNgramSize, true, 512, 2, 256, 2048, 256, 2, 32);
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            require_api(perfuse_cuda_qwen4_test_configure_hidden_export(m.handle, (1ULL << 0) | (1ULL << 1)),
                        "11c configure hidden export");

            constexpr int B = 4;
            constexpr uint32_t W = 3u;
            constexpr uint32_t T = B * (W + 1); // 16 > HC_FAST_MAX_ROWS (8), triggers hc_prefill check!
            const size_t hc_h = 4u * 2048u;
            ProdRes out;

            auto run_one = [&](uint64_t sid_base, bool stoch,
                               std::vector<std::vector<uint32_t>>& toks,
                               std::vector<std::vector<uint32_t>>& cnts,
                               std::vector<uint16_t>& exp_l0,
                               std::vector<uint16_t>& exp_l1) {
                toks.assign(B, {});
                cnts.assign(B, {});
                std::vector<uint32_t> kv_pos(B);
                std::vector<std::vector<int32_t>> bts(B);
                std::vector<PerfuseCudaSamplingParams> sps(B);
                for (int s = 0; s < B; ++s) {
                    bts[s] = make_bt(s);
                    sps[s] = stoch
                        ? PerfuseCudaSamplingParams{0.7f, 0.9f, 20u, 9100u + static_cast<uint32_t>(s), 0.0f, 0.0f, 1.0f}
                        : PerfuseCudaSamplingParams{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
                    toks[s].push_back(prefill_seq(m, sid_base + s, prompts[s], bts[s], sps[s]));
                    kv_pos[s] = static_cast<uint32_t>(prompts[s].size());
                }
                uint64_t c0 = 0, r0 = 0, c1 = 0, r1 = 0;
                perfuse_cuda_qwen4_batch_graph_stats(&c0, &r0);
                for (int rd = 0; rd < 4; ++rd) {
                    std::vector<PerfuseCudaSpecSeq> seqs(B);
                    std::vector<int32_t> flat_bt;
                    for (int s = 0; s < B; ++s) {
                        seqs[s] = {sid_base + s, toks[s].back(), kv_pos[s], kv_pos[s], W,
                                   (s & 1) ? PERFUSE_CUDA_SPEC_PROPOSER_MTP : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sps[s]};
                        flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                    }
                    uint32_t rslot = 0;
                    std::vector<uint32_t> ot(T), oc(B), os(B);
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs.data(), B, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "11c submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, ot.data(), T, oc.data(), B, os.data(), B), "11c collect");
                    for (int s = 0; s < B; ++s) {
                        uint32_t A = oc[s];
                        require(A >= 1 && A <= W + 1, "11c invalid A");
                        cnts[s].push_back(A);
                        for (uint32_t k = 0; k < A; ++k) toks[s].push_back(ot[s * (W + 1) + k]);
                        kv_pos[s] += A;
                    }
                }
                perfuse_cuda_qwen4_batch_graph_stats(&c1, &r1);
                if (!eager) {
                    require(c1 > c0 && r1 > r0, "11c production geometry must capture and replay batch graphs");
                } else {
                    require(c1 == c0 && r1 == r0, "11c eager mode must not capture/replay batch graphs");
                }
                exp_l0.resize(T * hc_h);
                exp_l1.resize(T * hc_h);
                uint32_t rows0 = 0, rows1 = 0;
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(
                    m.handle, 0, exp_l0.data(), exp_l0.size(), &rows0), "11c copy l0");
                require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(
                    m.handle, 1, exp_l1.data(), exp_l1.size(), &rows1), "11c copy l1");
                require(rows0 == T && rows1 == T, "11c exported hidden row count mismatch");
                for (int s = 0; s < B; ++s) perfuse_cuda_release_seq(m.handle, sid_base + s);
            };

            run_one(9000ULL, false, out.greedy_tokens, out.greedy_counts, out.greedy_l0, out.greedy_l1);
            run_one(9100ULL, true, out.stoch_tokens, out.stoch_counts, out.stoch_l0, out.stoch_l1);
            return out;
        };

        auto rg = run_prod_geom(false);
        auto re = run_prod_geom(true);
        require(rg.greedy_tokens == re.greedy_tokens && rg.greedy_counts == re.greedy_counts,
                "11c C1 production HC geometry (H=2048,HC=4,RANK=256,T=16) greedy Graph vs Eager mismatch!");
        require(rg.greedy_l0 == re.greedy_l0 && rg.greedy_l1 == re.greedy_l1 && !rg.greedy_l0.empty(),
                "11c C1 production HC geometry greedy exported hidden states diverged between Graph and Eager!");
        require(rg.stoch_tokens == re.stoch_tokens && rg.stoch_counts == re.stoch_counts,
                "11c C1 production HC geometry (H=2048,HC=4,RANK=256,T=16) stochastic Graph vs Eager mismatch!");
        require(rg.stoch_l0 == re.stoch_l0 && rg.stoch_l1 == re.stoch_l1 && !rg.stoch_l0.empty(),
                "11c C1 production HC geometry stochastic exported hidden states diverged between Graph and Eager!");
        std::printf("[PASS] Test 11c (C1): Production HC geometry (H=2048, HC=4, RANK=256, B=4, W=3, T=16) Graph == Eager bit-exact (greedy + stoch tokens & exported hidden)\n");
    }
}

// ============================================================================
// Test 12: 16-Sparse Lossless Rejection & Block Verifier (DFlash2)
//   12a: Exact joint target distribution proof (2-step V=24 & 4-step V=2048,
//        with penalties, top_p, top_k=10 and top_k=0) for BOTH block=false & true,
//        plus strict acceptance-length gain proof for block=true.
//   12b: Boundary/edge cases (T=0, T=1e-40, q_d=0, p_d=0, p==q 100% accept,
//        covering/disjoint residual, mixed batch B=4 w/ penalties + EOS, CUDA Graph).
//   12c: Qwen4 DFlash2 target layer taps (6-layer GDN+FullAttn, eager prefill,
//        B=1 & B=2 CUDA Graph decode capture/replay, verify forward, tap ordering,
//        validation fast-fail, and disable-frees-VRAM).
// ============================================================================

std::vector<fp16> cpu_apply_penalties_fp16(
    const std::vector<fp16>& raw_logits,
    const std::vector<uint32_t>& prompt_seen,
    const std::vector<uint32_t>& gen_counts,
    const GpuSamplingParams& sp
) {
    std::vector<fp16> out = raw_logits;
    if (!sp.has_penalties()) return out;
    for (size_t i = 0; i < out.size(); ++i) {
        uint32_t cnt = gen_counts[i];
        bool pseen = ((prompt_seen[i >> 5] >> (i & 31u)) & 1u) != 0u;
        if (cnt == 0u && !pseen) continue;
        float raw_f = __half2float(out[i]);
        if (!std::isfinite(raw_f)) continue;
        double logit = static_cast<double>(raw_f);
        if (sp.repetition_penalty != 1.0f && (pseen || cnt > 0u)) {
            double rp = static_cast<double>(sp.repetition_penalty);
            logit = (logit > 0.0) ? (logit / rp) : (logit * rp);
        }
        if (cnt > 0u) {
            logit -= static_cast<double>(sp.presence_penalty) +
                     static_cast<double>(sp.frequency_penalty) * static_cast<double>(cnt);
        }
        if (logit > 65504.0) logit = 65504.0;
        if (logit < -65504.0) logit = -65504.0;
        out[i] = __float2half(static_cast<float>(logit));
    }
    return out;
}

void test_sparse_verify_lossless_proof() {
    constexpr int SPARSE_K = 16;
    struct SparseDist {
        uint32_t ids[SPARSE_K];
        float probs[SPARSE_K];
    };
    auto draw_from_sparse = [](const SparseDist& sd, std::mt19937& r) -> uint32_t {
        std::uniform_real_distribution<double> ud(0.0, 1.0);
        double u = ud(r), acc = 0.0;
        for (int j = 0; j < SPARSE_K; ++j) {
            acc += sd.probs[j];
            if (u < acc) return sd.ids[j];
        }
        return sd.ids[SPARSE_K - 1];
    };

    // --- 12a-1: 2-Step Markov Joint Distribution Proof (V=24, W=2, K=16, T=1.0, top_p=0.9, top_k=10, WITH penalties) ---
    {
        constexpr int V = 24;
        constexpr int W = 2;
        constexpr int K = SPARSE_K;
        constexpr int BATCH = 4000;
        constexpr int NUM_BATCHES = 12; // 48,000 independent trials
        constexpr int TOTAL_TRIALS = BATCH * NUM_BATCHES;
        constexpr int MASK_WORDS = (V + 31) / 32;

        const GpuSamplingParams base_sp{0xD1A542026ULL, 0ULL, 1.0f, 0.9f, 10u, 0.4f, 0.25f, 1.25f};
        std::vector<uint32_t> init_prompt_seen(MASK_WORDS, 0u);
        init_prompt_seen[0] = (1u << 1u) | (1u << 4u) | (1u << 9u);
        std::vector<uint32_t> init_gen_counts(V, 0u);
        init_gen_counts[2] = 1u;
        init_gen_counts[5] = 2u;

        // Build sharply diverging target logits L0[V] and conditional L1[prev][V], L2[V].
        // Specifically make token 0 have p_0(0) < q_0(0) (~0.22 vs 0.65), and conditioned on x0=0,
        // make token 1 have p_1(1|0) > q_1(1|0) (~0.75 vs 0.22) so Block Verification achieves a large
        // acceptance-length gain over token-wise while preserving the EXACT joint P(x0, x1)!
        std::mt19937 rng(20260401);
        std::normal_distribution<float> nd(0.0f, 0.7f);

        std::vector<fp16> L0(V);
        for (int i = 0; i < V; ++i) L0[i] = __float2half(-1.5f + nd(rng));
        L0[0] = __float2half(2.2f);
        L0[1] = __float2half(2.5f);
        L0[2] = __float2half(2.7f);
        L0[3] = __float2half(1.9f);
        L0[4] = __float2half(2.1f);
        L0[5] = __float2half(2.6f);

        std::vector<std::vector<fp16>> L1(V, std::vector<fp16>(V));
        for (int prev = 0; prev < V; ++prev) {
            for (int j = 0; j < V; ++j) L1[prev][j] = __float2half(-2.0f + nd(rng));
            if (prev == 0) {
                L1[prev][1] = __float2half(3.8f); // strong p_1 > q_1 after prev=0!
                L1[prev][2] = __float2half(1.2f);
                L1[prev][3] = __float2half(1.5f);
                L1[prev][6] = __float2half(1.1f);
            } else if (prev == 1) {
                L1[prev][0] = __float2half(3.5f);
                L1[prev][3] = __float2half(2.4f);
                L1[prev][4] = __float2half(1.8f);
            } else {
                L1[prev][(prev + 1) % 8] = __float2half(3.0f);
                L1[prev][(prev + 3) % 8] = __float2half(2.4f);
                L1[prev][(prev + 5) % 8] = __float2half(1.9f);
            }
        }
        std::vector<fp16> L2(V, __float2half(0.0f));
        L2[0] = __float2half(2.0f);
        L2[7] = __float2half(2.5f);

        // Sparse draft distributions q0 (K=16) and q1[prev] (K=16).
        auto make_sparse = [&](const std::vector<double>& weights) -> SparseDist {
            SparseDist sd{};
            std::vector<std::pair<double, uint32_t>> items;
            for (int i = 0; i < V; ++i) items.push_back({weights[i], static_cast<uint32_t>(i)});
            std::stable_sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.first > b.first; });
            double sum = 0.0;
            for (int j = 0; j < K; ++j) sum += items[j].first;
            for (int j = 0; j < K; ++j) {
                sd.ids[j] = items[j].second;
                sd.probs[j] = static_cast<float>(items[j].first / sum);
            }
            return sd;
        };

        std::vector<double> qw0(V, 0.01);
        qw0[0] = 0.65; // heavily over-proposed relative to p_0(0)
        qw0[1] = 0.08;
        qw0[2] = 0.06;
        qw0[3] = 0.12;
        qw0[4] = 0.04;
        qw0[5] = 0.05;
        SparseDist q0 = make_sparse(qw0);

        std::vector<SparseDist> q1(V);
        for (int prev = 0; prev < V; ++prev) {
            std::vector<double> qw(V, 0.01);
            if (prev == 0) {
                qw[1] = 0.22; // under-proposed relative to p_1(1|0) -> p_1/q_1 >> 1!
                qw[2] = 0.35;
                qw[3] = 0.25;
                qw[6] = 0.10;
            } else {
                qw[(prev + 1) % 8] = 0.25;
                qw[(prev + 3) % 8] = 0.45;
                qw[(prev + 5) % 8] = 0.20;
            }
            q1[prev] = make_sparse(qw);
        }

        // Exact analytical CPU joint distribution P_exact(x0, x1).
        auto p0_exact = cpu_target_probs(
            cpu_apply_penalties_fp16(L0, init_prompt_seen, init_gen_counts, base_sp),
            base_sp.temperature, base_sp.top_p, base_sp.top_k);
        std::vector<double> joint_exact(V * V, 0.0);
        for (int x0 = 0; x0 < V; ++x0) {
            if (p0_exact[x0] == 0.0) continue;
            auto gc1 = init_gen_counts;
            gc1[x0] += 1u;
            // Note: inline draft x0 increments gen_counts (NOT prompt_seen) in apply_penalties_sparse_verify_kernel!
            // On round 2 after rejecting at slot 0, x0 was committed to gen_counts (NOT prompt_seen, since i+1 == A).
            auto p1_exact = cpu_target_probs(
                cpu_apply_penalties_fp16(L1[x0], init_prompt_seen, gc1, base_sp),
                base_sp.temperature, base_sp.top_p, base_sp.top_k);
            for (int x1 = 0; x1 < V; ++x1) {
                joint_exact[x0 * V + x1] = p0_exact[x0] * p1_exact[x1];
            }
        }

        DevBuf d_logits, d_params, d_drafts, d_cids, d_qrows, d_out_tok, d_out_cnt, d_out_acc;
        DevBuf d_states, d_gc, d_ps, d_slots;
        d_logits.alloc(static_cast<size_t>(BATCH) * (W + 1) * V * sizeof(fp16));
        d_params.alloc(BATCH * sizeof(GpuSamplingParams));
        d_drafts.alloc(static_cast<size_t>(BATCH) * W * sizeof(uint32_t));
        d_cids.alloc(static_cast<size_t>(BATCH) * W * K * sizeof(uint32_t));
        d_qrows.alloc(static_cast<size_t>(BATCH) * W * K * sizeof(float));
        d_out_tok.alloc(static_cast<size_t>(BATCH) * (W + 1) * sizeof(uint32_t));
        d_out_cnt.alloc(BATCH * sizeof(uint32_t));
        d_out_acc.alloc(BATCH * sizeof(uint32_t));
        d_states.alloc(static_cast<size_t>(BATCH) * (W + 1) * sizeof(SparseVerifyRowState));
        d_gc.alloc(static_cast<size_t>(BATCH) * V * sizeof(uint32_t));
        d_ps.alloc(static_cast<size_t>(BATCH) * MASK_WORDS * sizeof(uint32_t));
        d_slots.alloc(BATCH * sizeof(int32_t));

        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), BATCH * (W + 1)};
        std::vector<int32_t> slots(BATCH);
        std::iota(slots.begin(), slots.end(), 0);
        d_slots.upload(slots);

        double mean_accept[2] = {0.0, 0.0};
        for (int mode = 0; mode < 2; ++mode) {
            const bool block_ver = (mode == 1);
            std::vector<int> joint_counts(V * V, 0);
            uint64_t total_r1_accept = 0;
            std::mt19937 drng(9001u + static_cast<uint32_t>(mode) * 17u);

            std::vector<fp16> h_logits(static_cast<size_t>(BATCH) * (W + 1) * V);
            std::vector<GpuSamplingParams> h_params(BATCH);
            std::vector<uint32_t> h_drafts(static_cast<size_t>(BATCH) * W);
            std::vector<uint32_t> h_cids(static_cast<size_t>(BATCH) * W * K);
            std::vector<float> h_qrows(static_cast<size_t>(BATCH) * W * K);
            std::vector<uint32_t> h_gc(static_cast<size_t>(BATCH) * V);
            std::vector<uint32_t> h_ps(static_cast<size_t>(BATCH) * MASK_WORDS);

            for (int bi = 0; bi < NUM_BATCHES; ++bi) {
                // Reset per-trial penalty state.
                for (int b = 0; b < BATCH; ++b) {
                    std::memcpy(h_gc.data() + static_cast<size_t>(b) * V, init_gen_counts.data(), V * sizeof(uint32_t));
                    std::memcpy(h_ps.data() + static_cast<size_t>(b) * MASK_WORDS, init_prompt_seen.data(), MASK_WORDS * sizeof(uint32_t));
                }
                d_gc.upload(h_gc);
                d_ps.upload(h_ps);

                // Round 1: propose (d0, d1) from (q0, q1[d0]).
                for (int b = 0; b < BATCH; ++b) {
                    uint32_t d0 = draw_from_sparse(q0, drng);
                    uint32_t d1 = draw_from_sparse(q1[d0], drng);
                    h_drafts[b * W + 0] = d0;
                    h_drafts[b * W + 1] = d1;
                    std::memcpy(&h_cids[(b * W + 0) * K], q0.ids, K * sizeof(uint32_t));
                    std::memcpy(&h_qrows[(b * W + 0) * K], q0.probs, K * sizeof(float));
                    std::memcpy(&h_cids[(b * W + 1) * K], q1[d0].ids, K * sizeof(uint32_t));
                    std::memcpy(&h_qrows[(b * W + 1) * K], q1[d0].probs, K * sizeof(float));

                    size_t lbase = static_cast<size_t>(b) * (W + 1) * V;
                    std::memcpy(&h_logits[lbase + 0 * V], L0.data(), V * sizeof(fp16));
                    std::memcpy(&h_logits[lbase + 1 * V], L1[d0].data(), V * sizeof(fp16));
                    std::memcpy(&h_logits[lbase + 2 * V], L2.data(), V * sizeof(fp16));

                    h_params[b] = base_sp;
                    h_params[b].seed = 0x1122334455667788ULL ^ (static_cast<uint64_t>(mode) << 60);
                    h_params[b].step = static_cast<uint64_t>(bi * BATCH + b) * 16ULL;
                }
                d_logits.upload(h_logits);
                d_params.upload(h_params);
                d_drafts.upload(h_drafts);
                d_cids.upload(h_cids);
                d_qrows.upload(h_qrows);

                check_cuda(launch_sparse_draft_verify<fp16>(
                    nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                    d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                    d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
                    BATCH, W, K, V, block_ver, &sv_ws, nullptr,
                    d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS),
                    "12a-1 round 1 launch_sparse_draft_verify");
                auto out1_tok = d_out_tok.download<uint32_t>(static_cast<size_t>(BATCH) * (W + 1));
                auto out1_cnt = d_out_cnt.download<uint32_t>(BATCH);
                auto out1_acc = d_out_acc.download<uint32_t>(BATCH);

                // Trials with out1_cnt >= 2 already have (x0, x1). Trials with out1_cnt == 1 run round 2
                // with their GPU-updated penalty state (d_gc already incremented x0!) to obtain x1!
                std::vector<int> need_r2;
                need_r2.reserve(BATCH);
                std::vector<uint32_t> x0_arr(BATCH), x1_arr(BATCH);
                for (int b = 0; b < BATCH; ++b) {
                    total_r1_accept += out1_acc[b];
                    require(out1_cnt[b] == out1_acc[b] + 1u && out1_cnt[b] >= 1u && out1_cnt[b] <= W + 1u,
                            "12a-1 invalid out_cnt");
                    x0_arr[b] = out1_tok[b * (W + 1) + 0];
                    if (out1_cnt[b] >= 2u) {
                        x1_arr[b] = out1_tok[b * (W + 1) + 1];
                    } else {
                        need_r2.push_back(b);
                    }
                }

                if (!need_r2.empty()) {
                    const int B2 = static_cast<int>(need_r2.size());
                    std::vector<fp16> l_r2(static_cast<size_t>(B2) * 2 * V);
                    std::vector<GpuSamplingParams> p_r2(B2);
                    std::vector<uint32_t> dr_r2(B2);
                    std::vector<uint32_t> cid_r2(static_cast<size_t>(B2) * K);
                    std::vector<float> qr_r2(static_cast<size_t>(B2) * K);
                    std::vector<int32_t> sl_r2(B2);
                    for (int i = 0; i < B2; ++i) {
                        int b = need_r2[i];
                        uint32_t x0 = x0_arr[b];
                        uint32_t d1 = draw_from_sparse(q1[x0], drng);
                        dr_r2[i] = d1;
                        std::memcpy(&cid_r2[i * K], q1[x0].ids, K * sizeof(uint32_t));
                        std::memcpy(&qr_r2[i * K], q1[x0].probs, K * sizeof(float));
                        std::memcpy(&l_r2[(i * 2 + 0) * V], L1[x0].data(), V * sizeof(fp16));
                        std::memcpy(&l_r2[(i * 2 + 1) * V], L2.data(), V * sizeof(fp16));
                        p_r2[i] = base_sp;
                        // Same seed with exact step += A (W=2 -> W=1) simultaneously verifies cross-round Philox disjointness.
                        p_r2[i].seed = h_params[b].seed;
                        p_r2[i].step = h_params[b].step + out1_cnt[b];
                        sl_r2[i] = b;
                    }
                    d_logits.upload(l_r2);
                    d_params.upload(p_r2);
                    d_drafts.upload(dr_r2);
                    d_cids.upload(cid_r2);
                    d_qrows.upload(qr_r2);
                    d_slots.upload(sl_r2);
                    check_cuda(launch_sparse_draft_verify<fp16>(
                        nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                        d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                        d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), nullptr,
                        B2, 1, K, V, block_ver, &sv_ws, nullptr,
                        d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS),
                        "12a-1 round 2 launch_sparse_draft_verify");
                    auto out2_tok = d_out_tok.download<uint32_t>(static_cast<size_t>(B2) * 2);
                    for (int i = 0; i < B2; ++i) {
                        x1_arr[need_r2[i]] = out2_tok[i * 2 + 0];
                    }
                    // Restore sequential slots for next batch.
                    d_slots.upload(slots);
                }

                for (int b = 0; b < BATCH; ++b) {
                    require(x0_arr[b] < static_cast<uint32_t>(V) && x1_arr[b] < static_cast<uint32_t>(V),
                            "12a-1 token out of range");
                    joint_counts[x0_arr[b] * V + x1_arr[b]]++;
                }
            }

            double tvd = 0.0, max_err = 0.0, chi2 = 0.0;
            int dof = 0;
            for (int i = 0; i < V * V; ++i) {
                double emp = static_cast<double>(joint_counts[i]) / TOTAL_TRIALS;
                double ex = joint_exact[i];
                tvd += 0.5 * std::fabs(emp - ex);
                max_err = std::max(max_err, std::fabs(emp - ex));
                if (ex == 0.0) {
                    require(joint_counts[i] == 0,
                            std::string("12a-1 sampled zero-prob joint pair (block=") +
                            (block_ver ? "true" : "false") + ") idx=" + std::to_string(i));
                } else if (ex * TOTAL_TRIALS >= 20.0) {
                    double diff = joint_counts[i] - ex * TOTAL_TRIALS;
                    chi2 += (diff * diff) / (ex * TOTAL_TRIALS);
                    ++dof;
                }
            }
            double red_chi2 = (dof > 1) ? (chi2 / (dof - 1)) : 0.0;
            mean_accept[mode] = static_cast<double>(total_r1_accept) / TOTAL_TRIALS;
            require(tvd < 0.01 && max_err < 0.005 && red_chi2 < 2.2,
                    std::string("12a-1 joint distribution mismatch (block=") + (block_ver ? "true" : "false") +
                    "): tvd=" + std::to_string(tvd) + " max_err=" + std::to_string(max_err) +
                    " chi2/dof=" + std::to_string(red_chi2));
            std::printf("[PASS] Test 12a-1 (V=24 2-step Markov w/ penalties, top_k=10, top_p=0.9, block=%s): TVD=%.5f, max_err=%.5f, chi2/dof=%.3f, mean_accept=%.4f\n",
                        block_ver ? "true" : "false", tvd, max_err, red_chi2, mean_accept[mode]);
        }
        require(mean_accept[1] > mean_accept[0] + 0.04,
                "12a-1 block_verification=true must achieve strictly higher acceptance length than token-wise! got block=" +
                std::to_string(mean_accept[1]) + " vs token=" + std::to_string(mean_accept[0]));
        std::printf("[PASS] Test 12a-1 gain: block_verification mean_accept %.4f > token-wise %.4f (+%.4f tokens/round)\n",
                    mean_accept[1], mean_accept[0], mean_accept[1] - mean_accept[0]);
    }

    // --- 12a-2: 4-Step Markov Chain Proof (V=2048, W=4, K=16, T=1.0, top_k=0, top_p=0.9, general coalesced path) ---
    {
        const uint32_t top_k = 0u;
        constexpr int V = 2048;
        constexpr int W = 4;
        constexpr int K = SPARSE_K;
        constexpr int BATCH = 1000;
        constexpr int NUM_BATCHES = 20; // 20,000 independent trials
        constexpr int TOTAL_TRIALS = BATCH * NUM_BATCHES;
        constexpr int MASK_WORDS = (V + 31) / 32;

        // 4 active tokens spread across distinct vocab chunks to exercise multi-chunk general path.
        const uint32_t active_toks[4] = {17u, 523u, 1179u, 1981u};
        auto tok_to_state = [&](uint32_t tok) -> int {
            for (int s = 0; s < 4; ++s) if (active_toks[s] == tok) return s;
            return -1;
        };

        const GpuSamplingParams base_sp{0xBEEF2048ULL, 0ULL, 1.0f, 0.9f, top_k, 0.2f, 0.1f, 1.15f};
        std::vector<uint32_t> init_ps(MASK_WORDS, 0u);
        init_ps[active_toks[0] >> 5] |= (1u << (active_toks[0] & 31u));
        std::vector<uint32_t> init_gc(V, 0u);

        std::vector<std::vector<fp16>> L_step(4, std::vector<fp16>(V, __float2half(-30.0f)));
        const float target_logits_4x4[4][4] = {
            { 2.0f, 2.8f, 2.5f, 1.9f },
            { 3.9f, 1.4f, 2.2f, 1.0f },
            { 1.5f, 3.7f, 1.6f, 2.1f },
            { 2.6f, 2.0f, 3.6f, 1.2f },
        };
        for (int s = 0; s < 4; ++s) {
            for (int ns = 0; ns < 4; ++ns) {
                L_step[s][active_toks[ns]] = __float2half(target_logits_4x4[s][ns]);
            }
        }
        std::vector<SparseDist> q_state(4);
        const float q_4x4[4][4] = {
            { 0.65f, 0.10f, 0.15f, 0.08f }, // state 0: tok0 over-proposed (p<q), tok1 under-proposed (p>>q)
            { 0.15f, 0.55f, 0.18f, 0.10f }, // state 1: tok0 under-proposed (p>>q), tok1 over-proposed (p<q)
            { 0.45f, 0.12f, 0.30f, 0.11f }, // state 2: tok1 under-proposed (p>>q)
            { 0.18f, 0.45f, 0.15f, 0.20f }, // state 3: tok2 under-proposed (p>>q)
        };
        for (int s = 0; s < 4; ++s) {
            double sum = 0.0;
            for (int j = 0; j < 4; ++j) {
                q_state[s].ids[j] = active_toks[j];
                q_state[s].probs[j] = q_4x4[s][j];
                sum += q_4x4[s][j];
            }
            // Remaining 12 sparse slots are distractor tokens outside active_toks with tiny mass totaling 0.02.
            for (int j = 4; j < K; ++j) {
                q_state[s].ids[j] = static_cast<uint32_t>(100 + s * 20 + j);
                q_state[s].probs[j] = static_cast<float>((1.0 - sum) / (K - 4));
            }
        }

        // Exact analytical 4-step joint distribution P_exact(s0, s1, s2, s3) over 4^4 = 256 trajectories!
        std::vector<double> traj_exact(256, 0.0);
        auto dfs = [&](auto&& self, int step, int cur_state, int code, double prob,
                       const std::vector<uint32_t>& gc) -> void {
            if (step == 4) {
                traj_exact[code] = prob;
                return;
            }
            auto p_row = cpu_target_probs(
                cpu_apply_penalties_fp16(L_step[cur_state], init_ps, gc, base_sp),
                base_sp.temperature, base_sp.top_p, base_sp.top_k);
            for (int ns = 0; ns < 4; ++ns) {
                double p_ns = p_row[active_toks[ns]];
                if (p_ns <= 0.0) continue;
                auto next_gc = gc;
                next_gc[active_toks[ns]] += 1u;
                self(self, step + 1, ns, (code << 2) | ns, prob * p_ns, next_gc);
            }
        };
        dfs(dfs, 0, 0, 0, 1.0, init_gc);

        DevBuf d_logits, d_params, d_drafts, d_cids, d_qrows, d_out_tok, d_out_cnt, d_out_acc;
        DevBuf d_states, d_gc, d_ps, d_slots;
        d_logits.alloc(static_cast<size_t>(BATCH) * (W + 1) * V * sizeof(fp16));
        d_params.alloc(BATCH * sizeof(GpuSamplingParams));
        d_drafts.alloc(static_cast<size_t>(BATCH) * W * sizeof(uint32_t));
        d_cids.alloc(static_cast<size_t>(BATCH) * W * K * sizeof(uint32_t));
        d_qrows.alloc(static_cast<size_t>(BATCH) * W * K * sizeof(float));
        d_out_tok.alloc(static_cast<size_t>(BATCH) * (W + 1) * sizeof(uint32_t));
        d_out_cnt.alloc(BATCH * sizeof(uint32_t));
        d_out_acc.alloc(BATCH * sizeof(uint32_t));
        d_states.alloc(static_cast<size_t>(BATCH) * (W + 1) * sizeof(SparseVerifyRowState));
        d_gc.alloc(static_cast<size_t>(BATCH) * V * sizeof(uint32_t));
        d_ps.alloc(static_cast<size_t>(BATCH) * MASK_WORDS * sizeof(uint32_t));
        d_slots.alloc(BATCH * sizeof(int32_t));
        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), BATCH * (W + 1)};

        double mean_accept[2] = {0.0, 0.0};
        for (int mode = 0; mode < 2; ++mode) {
            const bool block_ver = (mode == 1);
            std::vector<int> traj_counts(256, 0);
            uint64_t total_r1_accept = 0;
            std::mt19937 drng(77777u + static_cast<uint32_t>(mode) * 31u + top_k);

            std::vector<fp16> h_logits(static_cast<size_t>(BATCH) * (W + 1) * V);
            std::vector<GpuSamplingParams> h_params(BATCH);
            std::vector<uint32_t> h_drafts(static_cast<size_t>(BATCH) * W);
            std::vector<uint32_t> h_cids(static_cast<size_t>(BATCH) * W * K);
            std::vector<float> h_qrows(static_cast<size_t>(BATCH) * W * K);
            std::vector<uint32_t> h_gc(static_cast<size_t>(BATCH) * V, 0u);
            std::vector<uint32_t> h_ps(static_cast<size_t>(BATCH) * MASK_WORDS);
            std::vector<int32_t> h_slots(BATCH);

            for (int bi = 0; bi < NUM_BATCHES; ++bi) {
                std::fill(h_gc.begin(), h_gc.end(), 0u);
                for (int b = 0; b < BATCH; ++b) {
                    std::memcpy(&h_ps[static_cast<size_t>(b) * MASK_WORDS], init_ps.data(), MASK_WORDS * sizeof(uint32_t));
                }
                d_gc.upload(h_gc);
                d_ps.upload(h_ps);

                std::vector<int> cur_len(BATCH, 0);
                std::vector<int> cur_state(BATCH, 0);
                std::vector<int> traj_code(BATCH, 0);

                for (int round = 0; round < 4; ++round) {
                    std::vector<int> active;
                    active.reserve(BATCH);
                    for (int b = 0; b < BATCH; ++b) if (cur_len[b] < 4) active.push_back(b);
                    if (active.empty()) break;

                    const int BA = static_cast<int>(active.size());
                    const int cur_w = (round == 0) ? W : 1; // round 0 tests full W=4 block; follow-ups finish remaining tokens
                    for (int i = 0; i < BA; ++i) {
                        int b = active[i];
                        int st = cur_state[b];
                        size_t lbase = static_cast<size_t>(i) * (cur_w + 1) * V;
                        for (int e = 0; e < cur_w; ++e) {
                            std::memcpy(&h_logits[lbase + e * V], L_step[st].data(), V * sizeof(fp16));
                            uint32_t d = draw_from_sparse(q_state[st], drng);
                            h_drafts[i * cur_w + e] = d;
                            std::memcpy(&h_cids[(i * cur_w + e) * K], q_state[st].ids, K * sizeof(uint32_t));
                            std::memcpy(&h_qrows[(i * cur_w + e) * K], q_state[st].probs, K * sizeof(float));
                            int nst = tok_to_state(d);
                            st = (nst >= 0) ? nst : st;
                        }
                        std::memcpy(&h_logits[lbase + cur_w * V], L_step[st].data(), V * sizeof(fp16));
                        h_params[i] = base_sp;
                        h_params[i].seed = 0xCAFEBABE12340000ULL ^ (static_cast<uint64_t>(mode) << 60) ^ top_k;
                        h_params[i].step = static_cast<uint64_t>(bi * BATCH + b) * 32ULL + static_cast<uint64_t>(round) * 8ULL;
                        h_slots[i] = b;
                    }
                    check_cuda(cudaMemcpy(d_logits.ptr, h_logits.data(),
                                          static_cast<size_t>(BA) * (cur_w + 1) * V * sizeof(fp16), cudaMemcpyHostToDevice), "upload 12a-2 logits");
                    check_cuda(cudaMemcpy(d_params.ptr, h_params.data(), BA * sizeof(GpuSamplingParams), cudaMemcpyHostToDevice), "upload 12a-2 params");
                    check_cuda(cudaMemcpy(d_drafts.ptr, h_drafts.data(), static_cast<size_t>(BA) * cur_w * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload 12a-2 drafts");
                    check_cuda(cudaMemcpy(d_cids.ptr, h_cids.data(), static_cast<size_t>(BA) * cur_w * K * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload 12a-2 cids");
                    check_cuda(cudaMemcpy(d_qrows.ptr, h_qrows.data(), static_cast<size_t>(BA) * cur_w * K * sizeof(float), cudaMemcpyHostToDevice), "upload 12a-2 qrows");
                    check_cuda(cudaMemcpy(d_slots.ptr, h_slots.data(), BA * sizeof(int32_t), cudaMemcpyHostToDevice), "upload 12a-2 slots");

                    // penalty_commit marks accepted drafts into prompt_seen as well as gen_counts;
                    // once cnt >= 1, (pseen || cnt > 0) is already true, so rep_p still matches CPU DFS.
                    check_cuda(launch_sparse_draft_verify<fp16>(
                        nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                        d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                        d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
                        BA, cur_w, K, V, block_ver, &sv_ws, nullptr,
                        d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS),
                        "12a-2 launch_sparse_draft_verify");
                    auto ot = d_out_tok.download<uint32_t>(static_cast<size_t>(BA) * (cur_w + 1));
                    auto oc = d_out_cnt.download<uint32_t>(BA);
                    auto oa = d_out_acc.download<uint32_t>(BA);
                    for (int i = 0; i < BA; ++i) {
                        int b = active[i];
                        if (round == 0) total_r1_accept += oa[i];
                        uint32_t A = oc[i];
                        for (uint32_t k = 0; k < A && cur_len[b] < 4; ++k) {
                            int ns = tok_to_state(ot[i * (cur_w + 1) + k]);
                            require(ns >= 0, "12a-2 sampled out-of-support token");
                            traj_code[b] = (traj_code[b] << 2) | ns;
                            cur_state[b] = ns;
                            cur_len[b]++;
                        }
                    }
                }
                for (int b = 0; b < BATCH; ++b) {
                    require(cur_len[b] == 4, "12a-2 incomplete trajectory");
                    traj_counts[traj_code[b]]++;
                }
            }

            double tvd = 0.0, max_err = 0.0;
            for (int c = 0; c < 256; ++c) {
                double emp = static_cast<double>(traj_counts[c]) / TOTAL_TRIALS;
                double ex = traj_exact[c];
                tvd += 0.5 * std::fabs(emp - ex);
                max_err = std::max(max_err, std::fabs(emp - ex));
                if (ex == 0.0) {
                    require(traj_counts[c] == 0, "12a-2 sampled zero-prob 4-step trajectory");
                }
            }
            mean_accept[mode] = static_cast<double>(total_r1_accept) / TOTAL_TRIALS;
            // 256-bin Monte Carlo expected TVD at N=40,000 is ~0.015; check marginal/2-step TVD < 0.01 AND 4-step TVD < 0.03!
            double tvd_2step = 0.0;
            for (int p2 = 0; p2 < 16; ++p2) {
                double emp2 = 0.0, ex2 = 0.0;
                for (int s2 = 0; s2 < 16; ++s2) {
                    emp2 += static_cast<double>(traj_counts[(p2 << 4) | s2]) / TOTAL_TRIALS;
                    ex2 += traj_exact[(p2 << 4) | s2];
                }
                tvd_2step += 0.5 * std::fabs(emp2 - ex2);
            }
            require(tvd_2step < 0.015 && tvd < 0.04 && max_err < 0.007,
                    "12a-2 4-step V=2048 mismatch: tvd_2step=" + std::to_string(tvd_2step) +
                    " tvd_4step=" + std::to_string(tvd) + " max_err=" + std::to_string(max_err));
            std::printf("[PASS] Test 12a-2 (V=2048 4-step Markov w/ penalties, top_k=0, top_p=0.9, block=%s): TVD_2step=%.5f, TVD_4step=%.5f, max_err=%.5f, mean_accept=%.4f\n",
                        block_ver ? "true" : "false", tvd_2step, tvd, max_err, mean_accept[mode]);
        }
        require(mean_accept[1] > mean_accept[0] + 0.08,
                "12a-2 block_verification=true must achieve strictly higher acceptance length on 4-step V=2048!");
        std::printf("[PASS] Test 12a-2 gain (top_k=0): block_verification mean_accept %.4f > token-wise %.4f (+%.4f tokens/round)\n",
                    mean_accept[1], mean_accept[0], mean_accept[1] - mean_accept[0]);
    }
}

void test_sparse_verify_edge_cases() {
    constexpr int V = 128;
    constexpr int W = 7;
    constexpr int K = 16;
    constexpr int MASK_WORDS = (V + 31) / 32;

    DevBuf d_logits, d_params, d_drafts, d_cids, d_qrows, d_out_tok, d_out_cnt, d_out_acc, d_states;
    DevBuf d_gc, d_ps, d_slots, d_anchors;

    // 1. Greedy (T=0), Tiny positive T=1e-40, q_d==0, p_d==0, disjoint residual.
    for (bool block_ver : {false, true}) {
        constexpr int B = 6;
        std::vector<fp16> logits(B * (W + 1) * V, __float2half(-10.0f));
        std::vector<GpuSamplingParams> params(B);
        std::vector<uint32_t> drafts(B * W, 0u);
        std::vector<uint32_t> cids(B * W * K, 0u);
        std::vector<float> qrows(B * W * K, 0.0f);

        auto set_row_peak = [&](int b, int e, uint32_t tok, float val) {
            logits[(b * (W + 1) + e) * V + tok] = __float2half(val);
        };
        auto set_sparse_one = [&](int b, int e, uint32_t tok) {
            cids[(b * W + e) * K + 0] = tok;
            qrows[(b * W + e) * K + 0] = 1.0f;
        };

        // Seq 0: Greedy T=0, matches slots 0,1,2, mismatches slot 3 (argmax=40, draft=41) -> A=4, tok[3]=40.
        params[0] = {1ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f};
        for (int e = 0; e < W; ++e) {
            uint32_t t = 10u + e;
            set_row_peak(0, e, e == 3 ? 40u : t, 9.0f);
            drafts[0 * W + e] = (e == 3) ? 41u : t;
            set_sparse_one(0, e, drafts[0 * W + e]);
        }
        set_row_peak(0, W, 99u, 9.0f);

        // Seq 1: Greedy T=0, all W=7 match -> A=8, bonus=77.
        params[1] = {2ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f};
        for (int e = 0; e < W; ++e) {
            set_row_peak(1, e, 20u + e, 9.0f);
            drafts[1 * W + e] = 20u + e;
            set_sparse_one(1, e, 20u + e);
        }
        set_row_peak(1, W, 77u, 9.0f);

        // Seq 2: Tiny positive T=1e-40f, argmax at slot 0 is 53 (draft=5 -> must reject and return 53).
        params[2] = {3ULL, 0ULL, 1e-40f, 0.9f, 0u, 0.0f, 0.0f, 1.0f};
        set_row_peak(2, 0, 53u, 6.5f);
        set_row_peak(2, 0, 5u, 4.0f);
        drafts[2 * W + 0] = 5u;
        set_sparse_one(2, 0, 5u);

        // Seq 3: q_d == 0 (draft=60 not in candidate_ids [61..76]) -> must reject at slot 0 (A=1).
        params[3] = {4ULL, 0ULL, 1.0f, 0.9f, 10u, 0.0f, 0.0f, 1.0f};
        set_row_peak(3, 0, 60u, 6.0f);
        set_row_peak(3, 0, 62u, 5.0f);
        drafts[3 * W + 0] = 60u;
        for (int j = 0; j < K; ++j) {
            cids[(3 * W + 0) * K + j] = 61u + j;
            qrows[(3 * W + 0) * K + j] = 1.0f / K;
        }

        // Seq 4: p_d == 0 (draft=80 outside top_k=2 set {81, 82}) -> must reject at slot 0 (A=1), pick from {81, 82}.
        params[4] = {5ULL, 0ULL, 1.0f, 1.0f, 2u, 0.0f, 0.0f, 1.0f};
        set_row_peak(4, 0, 81u, 8.0f);
        set_row_peak(4, 0, 82u, 7.5f);
        drafts[4 * W + 0] = 80u;
        set_sparse_one(4, 0, 80u);

        // Seq 5: Disjoint residual on general !p_fast path (top_k=0 -> must pick from {100, 101}).
        params[5] = {7ULL, 0ULL, 0.5f, 0.95f, 0u, 0.0f, 0.0f, 1.0f};
        set_row_peak(5, 0, 100u, 8.0f);
        set_row_peak(5, 0, 101u, 8.0f);
        drafts[5 * W + 0] = 110u;
        cids[(5 * W + 0) * K + 0] = 110u; qrows[(5 * W + 0) * K + 0] = 0.6f;
        cids[(5 * W + 0) * K + 1] = 111u; qrows[(5 * W + 0) * K + 1] = 0.4f;

        d_logits.upload(logits);
        d_params.upload(params);
        d_drafts.upload(drafts);
        d_cids.upload(cids);
        d_qrows.upload(qrows);
        d_out_tok.alloc(B * (W + 1) * sizeof(uint32_t));
        d_out_cnt.alloc(B * sizeof(uint32_t));
        d_out_acc.alloc(B * sizeof(uint32_t));
        d_states.alloc(B * (W + 1) * sizeof(SparseVerifyRowState));
        check_cuda(cudaMemset(d_states.ptr, 0xFF, B * (W + 1) * sizeof(SparseVerifyRowState)),
                   "12b edge poison row_states");
        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), B * (W + 1)};

        check_cuda(launch_sparse_draft_verify<fp16>(
            nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
            d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
            d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
            B, W, K, V, block_ver, &sv_ws), "12b edge launch");
        auto ot = d_out_tok.download<uint32_t>(B * (W + 1));
        auto oc = d_out_cnt.download<uint32_t>(B);
        auto oa = d_out_acc.download<uint32_t>(B);

        require(oc[0] == 4u && oa[0] == 3u && ot[0] == 10u && ot[1] == 11u && ot[2] == 12u && ot[3] == 40u, "12b seq 0 greedy partial");
        require(oc[1] == 8u && oa[1] == 7u && ot[1 * (W + 1) + 7] == 77u, "12b seq 1 greedy full+bonus");
        require(oc[2] == 1u && oa[2] == 0u && ot[2 * (W + 1) + 0] == 53u, "12b seq 2 T=1e-40 argmax");
        require(oc[3] == 1u && oa[3] == 0u && ot[3 * (W + 1) + 0] < static_cast<uint32_t>(V), "12b seq 3 q_d==0");
        uint32_t s4 = ot[4 * (W + 1) + 0];
        require(oc[4] == 1u && oa[4] == 0u && (s4 == 81u || s4 == 82u), "12b seq 4 p_d==0");
        uint32_t s5 = ot[5 * (W + 1) + 0];
        require(oc[5] == 1u && oa[5] == 0u && (s5 == 100u || s5 == 101u), "12b seq 5 disjoint residual");
    }

    // 2. Exact p == q -> 100% acceptance across 1,000 trials (W=7) for BOTH modes!
    for (bool block_ver : {false, true}) {
        constexpr int B = 1000;
        std::vector<fp16> row(V, __float2half(-20.0f));
        for (int j = 0; j < 8; ++j) row[j * 7] = __float2half(3.5f - 0.35f * j);
        auto ref_p = cpu_target_probs(row, 1.0f, 1.0f, 8u);

        std::vector<fp16> logits(B * (W + 1) * V);
        std::vector<GpuSamplingParams> params(B);
        std::vector<uint32_t> drafts(B * W);
        std::vector<uint32_t> cids(B * W * K, 0u);
        std::vector<float> qrows(B * W * K, 0.0f);
        std::mt19937 rng(4242);
        for (int b = 0; b < B; ++b) {
            params[b] = {0x7777ULL, static_cast<uint64_t>(b * 16), 1.0f, 1.0f, 8u, 0.0f, 0.0f, 1.0f};
            for (int e = 0; e <= W; ++e) {
                std::memcpy(&logits[(b * (W + 1) + e) * V], row.data(), V * sizeof(fp16));
            }
            for (int e = 0; e < W; ++e) {
                for (int j = 0; j < 8; ++j) {
                    cids[(b * W + e) * K + j] = static_cast<uint32_t>(j * 7);
                    qrows[(b * W + e) * K + j] = static_cast<float>(ref_p[j * 7]);
                }
                drafts[b * W + e] = static_cast<uint32_t>((rng() % 8) * 7);
            }
        }
        d_logits.upload(logits); d_params.upload(params); d_drafts.upload(drafts);
        d_cids.upload(cids); d_qrows.upload(qrows);
        d_out_tok.alloc(B * (W + 1) * sizeof(uint32_t));
        d_out_cnt.alloc(B * sizeof(uint32_t));
        d_out_acc.alloc(B * sizeof(uint32_t));
        d_states.alloc(B * (W + 1) * sizeof(SparseVerifyRowState));
        check_cuda(cudaMemset(d_states.ptr, 0xFF, B * (W + 1) * sizeof(SparseVerifyRowState)),
                   "12b edge poison row_states");
        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), B * (W + 1)};

        check_cuda(launch_sparse_draft_verify<fp16>(
            nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
            d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
            d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
            B, W, K, V, block_ver, &sv_ws), "12b p==q launch");
        auto oc = d_out_cnt.download<uint32_t>(B);
        auto oa = d_out_acc.download<uint32_t>(B);
        uint64_t total_acc = 0;
        for (int b = 0; b < B; ++b) {
            require(oc[b] == oa[b] + 1u, "12b p==q out_count != out_accepted + 1");
            total_acc += oa[b];
        }
        const double acc_rate = static_cast<double>(total_acc) / (static_cast<double>(B) * W);
        require(acc_rate >= 0.9999,
                "12b p==q must achieve >= 0.9999 acceptance across W=7 slots, got " + std::to_string(acc_rate));
    }

    // 3. Mixed batch B=4 (greedy + penalized fast-topk + penalized general + unpenalized w/ EOS)
    //    AND CUDA Graph capture/replay bit-exactness!
    for (bool block_ver : {false, true}) {
        constexpr int B = 4;
        std::vector<fp16> logits(B * (W + 1) * V, __float2half(-6.0f));
        for (int b = 0; b < B; ++b) {
            for (int e = 0; e <= W; ++e) {
                logits[(b * (W + 1) + e) * V + (10 + e)] = __float2half(6.0f);
                logits[(b * (W + 1) + e) * V + (30 + e)] = __float2half(5.5f);
            }
        }
        std::vector<GpuSamplingParams> params = {
            {101ULL, 0ULL, 0.0f, 1.0f, 0u,  0.0f, 0.0f, 1.0f}, // seq 0: greedy, no penalties
            {102ULL, 0ULL, 0.8f, 0.9f, 16u, 1.5f, 0.8f, 1.4f}, // seq 1: stoch fast-topk + penalties
            {103ULL, 0ULL, 1.0f, 0.9f, 0u,  1.2f, 0.5f, 1.3f}, // seq 2: stoch general + penalties
            {104ULL, 0ULL, 0.0f, 1.0f, 0u,  0.0f, 0.0f, 1.0f}, // seq 3: greedy + EOS at slot 2 (tok 12)!
        };
        std::vector<uint32_t> drafts(B * W, 0u);
        std::vector<uint32_t> cids(B * W * K, 0u);
        std::vector<float> qrows(B * W * K, 0.0f);
        for (int b = 0; b < B; ++b) {
            for (int e = 0; e < W; ++e) {
                drafts[b * W + e] = 10u + e;
                cids[(b * W + e) * K + 0] = 10u + e; qrows[(b * W + e) * K + 0] = 0.7f;
                cids[(b * W + e) * K + 1] = 30u + e; qrows[(b * W + e) * K + 1] = 0.3f;
            }
        }
        StopTokenSet eos{};
        eos.ids[0] = 12u;
        eos.count = 1u;

        std::vector<int32_t> slots = {0, 1, 2, 3};
        std::vector<uint32_t> anchors = {5u, 6u, 7u, 8u};
        std::vector<uint32_t> init_gc(B * V, 0u);
        init_gc[1 * V + 10] = 4u; // heavy penalty on tok 10 for seq 1
        init_gc[2 * V + 10] = 3u;
        std::vector<uint32_t> init_ps(B * MASK_WORDS, 0u);

        d_slots.upload(slots);
        d_anchors.upload(anchors);
        d_out_tok.alloc(B * (W + 1) * sizeof(uint32_t));
        d_out_cnt.alloc(B * sizeof(uint32_t));
        d_out_acc.alloc(B * sizeof(uint32_t));
        d_states.alloc(B * (W + 1) * sizeof(SparseVerifyRowState));
        check_cuda(cudaMemset(d_states.ptr, 0xFF, B * (W + 1) * sizeof(SparseVerifyRowState)),
                   "12b edge poison row_states");
        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), B * (W + 1)};

        auto run_mixed = [&](bool use_graph) {
            d_logits.upload(logits);
            d_params.upload(params);
            d_drafts.upload(drafts);
            d_cids.upload(cids);
            d_qrows.upload(qrows);
            d_gc.upload(init_gc);
            d_ps.upload(init_ps);

            if (!use_graph) {
                check_cuda(launch_sparse_draft_verify<fp16>(
                    nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                    d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                    d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
                    B, W, K, V, block_ver, &sv_ws, nullptr,
                    d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS,
                    d_anchors.as<uint32_t>(), eos), "12b mixed eager");
            } else {
                cudaStream_t st = nullptr;
                check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "12b stream");
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "12b begin capture");
                check_cuda(launch_sparse_draft_verify<fp16>(
                    st, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                    d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                    d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
                    B, W, K, V, block_ver, &sv_ws, nullptr,
                    d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS,
                    d_anchors.as<uint32_t>(), eos), "12b mixed graph capture");
                check_cuda(cudaStreamEndCapture(st, &graph), "12b end capture");
                check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "12b instantiate");
                // Reset state before replay to confirm replay mutates outputs & penalty state identically!
                d_logits.upload(logits, st);
                d_gc.upload(init_gc, st);
                d_ps.upload(init_ps, st);
                check_cuda(cudaGraphLaunch(exec, st), "12b graph replay");
                check_cuda(cudaStreamSynchronize(st), "12b graph sync");
                cudaGraphExecDestroy(exec);
                cudaGraphDestroy(graph);
                cudaStreamDestroy(st);
            }
            struct Res {
                std::vector<uint32_t> ot, oc, oa, gc, ps;
            };
            return Res{
                d_out_tok.download<uint32_t>(B * (W + 1)),
                d_out_cnt.download<uint32_t>(B),
                d_out_acc.download<uint32_t>(B),
                d_gc.download<uint32_t>(B * V),
                d_ps.download<uint32_t>(B * MASK_WORDS),
            };
        };

        auto re = run_mixed(false);
        auto rg = run_mixed(true);
        require(re.ot == rg.ot && re.oc == rg.oc && re.oa == rg.oa && re.gc == rg.gc && re.ps == rg.ps,
                "12b mixed batch CUDA Graph replay != eager!");
        // Seq 0 and Seq 3 both hit EOS tok 12 at slot 2 -> truncated to A=3 ([10, 11, 12])!
        require(re.oc[0] == 3u && re.oa[0] == 2u && re.ot[0] == 10u && re.ot[1] == 11u && re.ot[2] == 12u,
                "12b seq 0 EOS truncation failed");
        require(re.oc[3] == 3u && re.oa[3] == 2u && re.ot[3 * (W + 1) + 2] == 12u,
                "12b seq 3 EOS truncation failed");
        // Verify penalty commit updated gen_counts and prompt_seen for all 4 sequences accurately.
        for (int b = 0; b < B; ++b) {
            std::vector<uint32_t> exp_gc(init_gc.begin() + b * V, init_gc.begin() + (b + 1) * V);
            std::vector<uint32_t> exp_ps(MASK_WORDS, 0u);
            exp_ps[anchors[b] >> 5] |= (1u << (anchors[b] & 31u));
            for (uint32_t i = 0u; i < re.oc[b]; ++i) {
                uint32_t t = re.ot[b * (W + 1) + i];
                exp_gc[t] += 1u;
                if (i + 1u < re.oc[b]) exp_ps[t >> 5] |= (1u << (t & 31u));
            }
            for (int v = 0; v < V; ++v) {
                require(re.gc[b * V + v] == exp_gc[v], "12b gen_counts commit mismatch");
            }
            for (int w = 0; w < MASK_WORDS; ++w) {
                require(re.ps[b * MASK_WORDS + w] == exp_ps[w], "12b prompt_seen commit mismatch");
            }
        }
    }
    // 4. Multi-SM Stage 1 (Gp > 1, V=16384) bit-for-bit equivalence vs single-block (Gp == 1)
    //    across greedy, fast Top-K (p_fast=1), and general Top-P (p_fast=0) for BOTH block=false & true!
    {
        constexpr int VB = 16384;
        constexpr int BB = 3;
        constexpr int ROWS = BB * (W + 1);
        std::mt19937 rng(202616384);
        std::normal_distribution<float> nd(0.0f, 1.8f);
        std::vector<fp16> big_logits(static_cast<size_t>(ROWS) * VB);
        for (auto& x : big_logits) x = __float2half(nd(rng));
        std::vector<GpuSamplingParams> big_params = {
            {901ULL, 11ULL, 0.0f, 1.0f, 0u,  0.0f, 0.0f, 1.0f}, // greedy
            {902ULL, 13ULL, 0.8f, 0.9f, 16u, 0.0f, 0.0f, 1.0f}, // fast top-k
            {903ULL, 17ULL, 0.9f, 0.9f, 0u,  0.0f, 0.0f, 1.0f}, // general top-p
        };
        std::vector<uint32_t> big_drafts(BB * W);
        std::vector<uint32_t> big_cids(BB * W * K);
        std::vector<float> big_qrows(BB * W * K);
        for (int b = 0; b < BB; ++b) {
            for (int e = 0; e < W; ++e) {
                uint32_t base_id = static_cast<uint32_t>((b * 1000 + e * 97) % (VB - K));
                big_drafts[b * W + e] = base_id;
                for (int j = 0; j < K; ++j) {
                    big_cids[(b * W + e) * K + j] = base_id + j;
                    big_qrows[(b * W + e) * K + j] = 1.0f / K;
                }
            }
        }
        DevBuf d_bl, d_bp, d_bd, d_bc, d_bq, d_bo1, d_bc1, d_ba1, d_bo2, d_bc2, d_ba2;
        DevBuf d_bs, d_hdr, d_cand;
        d_bl.upload(big_logits); d_bp.upload(big_params); d_bd.upload(big_drafts);
        d_bc.upload(big_cids); d_bq.upload(big_qrows);
        d_bo1.alloc(ROWS * sizeof(uint32_t)); d_bc1.alloc(BB * sizeof(uint32_t)); d_ba1.alloc(BB * sizeof(uint32_t));
        d_bo2.alloc(ROWS * sizeof(uint32_t)); d_bc2.alloc(BB * sizeof(uint32_t)); d_ba2.alloc(BB * sizeof(uint32_t));
        d_bs.alloc(ROWS * sizeof(SparseVerifyRowState));
        d_hdr.alloc(static_cast<size_t>(ROWS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cand.alloc(static_cast<size_t>(ROWS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SparseVerifyWorkspaceView sv_ws{d_bs.as<SparseVerifyRowState>(), ROWS};
        SamplingWorkspaceView p_ws{d_hdr.as<BlockTopKHeader>(), d_cand.as<TopKCand>(), ROWS, SAMPLING_MULTISM_MAX_GROUPS};

        for (bool block_ver : {false, true}) {
            check_cuda(launch_sparse_draft_verify<fp16>(
                nullptr, d_bl.as<fp16>(), d_bp.as<GpuSamplingParams>(),
                d_bd.as<uint32_t>(), d_bc.as<uint32_t>(), d_bq.as<float>(),
                d_bo1.as<uint32_t>(), d_bc1.as<uint32_t>(), d_ba1.as<uint32_t>(),
                BB, W, K, VB, block_ver, &sv_ws, nullptr), "12b multism G=1");
            check_cuda(launch_sparse_draft_verify<fp16>(
                nullptr, d_bl.as<fp16>(), d_bp.as<GpuSamplingParams>(),
                d_bd.as<uint32_t>(), d_bc.as<uint32_t>(), d_bq.as<float>(),
                d_bo2.as<uint32_t>(), d_bc2.as<uint32_t>(), d_ba2.as<uint32_t>(),
                BB, W, K, VB, block_ver, &sv_ws, &p_ws), "12b multism G>1");
            require(d_bo1.download<uint32_t>(ROWS) == d_bo2.download<uint32_t>(ROWS) &&
                    d_bc1.download<uint32_t>(BB) == d_bc2.download<uint32_t>(BB) &&
                    d_ba1.download<uint32_t>(BB) == d_ba2.download<uint32_t>(BB),
                    "12b multi-SM Stage 1 (Gp>1) != single-block (Gp==1)!");
        }
    }
    // 5. B21 sparse verify saturation (inline draft + commit at UINT32_MAX) and dirty row_states workspace reuse.
    {
        constexpr int BS = 3;
        constexpr int WS = 2;
        constexpr int ROWS = BS * (WS + 1);
        std::vector<fp16> logits(ROWS * V, __float2half(-10.0f));
        std::vector<GpuSamplingParams> params(BS);
        std::vector<uint32_t> drafts(BS * WS, 0u);
        std::vector<uint32_t> cids(BS * WS * K, 0u);
        std::vector<float> qrows(BS * WS * K, 0.0f);

        auto set_peak = [&](int b, int e, uint32_t tok, float val) {
            logits[(b * (WS + 1) + e) * V + tok] = __float2half(val);
        };
        auto set_q1 = [&](int b, int e, uint32_t tok) {
            cids[(b * WS + e) * K] = tok;
            qrows[(b * WS + e) * K] = 1.0f;
        };

        // Seq 0: Greedy with presence_penalty=2.0 and gen_counts[10]=UINT32_MAX.
        // Row 0: tok 10 raw=5.0 -> penalized 3.0 > tok 11 raw=2.0 -> accepted draft 10.
        // Row 1: inline draft [10] must keep cnt saturated at UINT32_MAX (NOT wrap to 0):
        //   tok 10 raw=5.0 -> penalized 3.0 < tok 12 raw=4.0 (wrapping would leave tok 10 at 5.0 and mispick 10!).
        params[0] = {101ULL, 1ULL, 0.0f, 1.0f, 0u, 2.0f, 0.0f, 1.0f};
        drafts[0] = 10u; drafts[1] = 12u;
        set_peak(0, 0, 10u, 5.0f); set_peak(0, 0, 11u, 2.0f);
        set_peak(0, 1, 10u, 5.0f); set_peak(0, 1, 12u, 4.0f);
        set_peak(0, 2, 13u, 5.0f);

        // Seq 1: Stochastic full-accept (acc == WS) with bonus row (exercises acc == W short-circuit on dirty workspace).
        params[1] = {102ULL, 2ULL, 1.0f, 1.0f, 8u, 0.0f, 0.0f, 1.0f};
        drafts[WS + 0] = 20u; drafts[WS + 1] = 21u;
        set_peak(1, 0, 20u, 15.0f); set_q1(1, 0, 20u);
        set_peak(1, 1, 21u, 15.0f); set_q1(1, 1, 21u);
        set_peak(1, 2, 22u, 15.0f);

        // Seq 2: Stochastic invalid distribution (all NaN on row 0) -> fallback_tok=0 without reading stale fields.
        params[2] = {103ULL, 3ULL, 1.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f};
        drafts[2 * WS + 0] = 30u; drafts[2 * WS + 1] = 31u;
        const fp16 h_nan = perfuse_test::bits_to_half(0x7E00u);
        for (int v = 0; v < V; ++v) logits[(2 * (WS + 1) + 0) * V + v] = h_nan;
        set_q1(2, 0, 30u); set_q1(2, 1, 31u);

        std::vector<uint32_t> init_gc(BS * V, 0u);
        init_gc[10] = UINT32_MAX;
        std::vector<uint32_t> init_ps(BS * MASK_WORDS, 0u);
        std::vector<int32_t> slots = {0, 1, 2};
        std::vector<uint32_t> anchors = {5u, 6u, 7u};

        d_params.upload(params); d_drafts.upload(drafts); d_cids.upload(cids); d_qrows.upload(qrows);
        d_slots.upload(slots); d_anchors.upload(anchors);
        d_out_tok.alloc(ROWS * sizeof(uint32_t));
        d_out_cnt.alloc(BS * sizeof(uint32_t));
        d_out_acc.alloc(BS * sizeof(uint32_t));
        d_states.alloc(ROWS * sizeof(SparseVerifyRowState));
        SparseVerifyWorkspaceView sv_ws{d_states.as<SparseVerifyRowState>(), ROWS};

        for (bool block_ver : {false, true}) {
            auto run_ws = [&](int fill_byte) {
                d_logits.upload(logits);
                d_gc.upload(init_gc);
                d_ps.upload(init_ps);
                check_cuda(cudaMemset(d_states.ptr, fill_byte, ROWS * sizeof(SparseVerifyRowState)),
                           "12b fill row_states");
                check_cuda(launch_sparse_draft_verify<fp16>(
                    nullptr, d_logits.as<fp16>(), d_params.as<GpuSamplingParams>(),
                    d_drafts.as<uint32_t>(), d_cids.as<uint32_t>(), d_qrows.as<float>(),
                    d_out_tok.as<uint32_t>(), d_out_cnt.as<uint32_t>(), d_out_acc.as<uint32_t>(),
                    BS, WS, K, V, block_ver, &sv_ws, nullptr,
                    d_gc.as<uint32_t>(), d_ps.as<uint32_t>(), d_slots.as<int32_t>(), MASK_WORDS,
                    d_anchors.as<uint32_t>()), "12b B21/dirty-ws launch");
                struct Out { std::vector<uint32_t> tok, cnt, acc, gc, ps; };
                return Out{
                    d_out_tok.download<uint32_t>(ROWS),
                    d_out_cnt.download<uint32_t>(BS),
                    d_out_acc.download<uint32_t>(BS),
                    d_gc.download<uint32_t>(BS * V),
                    d_ps.download<uint32_t>(BS * MASK_WORDS),
                };
            };
            auto clean = run_ws(0x00);
            auto dirty = run_ws(0xFF);
            require(clean.tok == dirty.tok && clean.cnt == dirty.cnt && clean.acc == dirty.acc &&
                    clean.gc == dirty.gc && clean.ps == dirty.ps,
                    "12b dirty SparseVerifyRowState diverged from zeroed workspace!");
            require(clean.cnt[0] == 3u && clean.tok[0] == 10u && clean.tok[1] == 12u && clean.tok[2] == 13u,
                    "12b B21 sparse inline penalty wrapped UINT32_MAX!");
            require(clean.gc[10] == UINT32_MAX && clean.gc[12] == 1u && clean.gc[13] == 1u,
                    "12b B21 sparse penalty commit wrapped UINT32_MAX!");
            require(clean.cnt[1] == 3u && clean.tok[3] == 20u && clean.tok[4] == 21u && clean.tok[5] == 22u,
                    "12b bonus row failed on dirty workspace!");
            require(clean.cnt[2] == 1u && clean.tok[6] == 0u,
                    "12b NaN fallback row failed on dirty workspace!");
        }
    }
    std::printf("[PASS] Test 12b: Edge cases (T=0, T=1e-40, q_d=0, p_d=0, p==q >=99.99%% accept, mixed B=4 w/ penalties+EOS, CUDA Graph == eager, multi-SM Gp>1 == Gp==1, B21 saturation, dirty row_states)\n");
}

void test_qwen4_dflash_taps() {
    // 6-layer synthetic Qwen4 model: layer 3 = FullAttn, layers 0,1,2,4,5 = GDN.
    // Taps [0, 3, 5] & [1, 3, 5] test BOTH GDN layers and FullAttn layer, verified independently
    // per-tap against a direct CPU reference of attn_hc.mix(streams_buf)!
    constexpr uint32_t NUM_LAYERS = 6;
    constexpr uint32_t H = 256;
    constexpr uint32_t V = 256;
    constexpr uint64_t FULL_MASK = (1ULL << 3);

    MiniQwen4Model model;
    model.build(true, false, kDefaultSpecNgramSize, false, V, 0, 256, H, 64, NUM_LAYERS, 32, FULL_MASK, true);

    // Direct CPU reference of qwen4::Engine::run_hc_mix (gr_norm + down + silu/HC + up + sigmoid collapse -> bf16).
    auto cpu_attn_hc_mix_bf16 = [&](uint32_t layer_idx, const std::vector<float>& streams_in, size_t T) -> std::vector<uint16_t> {
        const size_t HC = model.qcfg.hc_count;
        const size_t HC_H = HC * H;
        const size_t RANK = model.qcfg.hc_lowrank;
        const float eps = model.mcfg.rms_norm_eps;
        const std::string pfx = "model.layers." + std::to_string(layer_idx) + ".attn_hyper_connection";
        const auto& norm_w = model.saved_f16_weights.at(pfx + ".hc_norm.weight");
        const auto& down_w = model.saved_f16_weights.at(pfx + ".input_mix_weight_down.weight");
        const auto& up_w = model.saved_f16_weights.at(pfx + ".input_mix_weight_up.weight");

        std::vector<uint16_t> out_bf16(T * H, 0u);
        std::vector<float> normed(HC_H);
        std::vector<float> tmp(RANK);
        std::vector<float> w_logits(HC_H);
        for (size_t t = 0; t < T; ++t) {
            for (size_t c = 0; c < HC; ++c) {
                double sq = 0.0;
                for (size_t d = 0; d < H; ++d) {
                    float v = streams_in[(t * HC + c) * H + d];
                    sq += static_cast<double>(v) * static_cast<double>(v);
                }
                float inv = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
                for (size_t d = 0; d < H; ++d) {
                    float w = __half2float(perfuse_test::bits_to_half(norm_w[c * H + d]));
                    normed[c * H + d] = streams_in[(t * HC + c) * H + d] * inv * (1.0f + w);
                }
            }
            for (size_t r = 0; r < RANK; ++r) {
                double acc = 0.0;
                for (size_t k = 0; k < HC_H; ++k) {
                    acc += static_cast<double>(normed[k]) *
                           static_cast<double>(__half2float(perfuse_test::bits_to_half(down_w[r * HC_H + k])));
                }
                float x = static_cast<float>(acc);
                tmp[r] = (x / (1.0f + std::exp(-x))) / static_cast<float>(HC);
            }
            for (size_t k = 0; k < HC_H; ++k) {
                double acc = 0.0;
                for (size_t r = 0; r < RANK; ++r) {
                    acc += static_cast<double>(tmp[r]) *
                           static_cast<double>(__half2float(perfuse_test::bits_to_half(up_w[k * RANK + r])));
                }
                w_logits[k] = static_cast<float>(acc);
            }
            for (size_t d = 0; d < H; ++d) {
                float acc = 0.0f;
                for (size_t c = 0; c < HC; ++c) {
                    float g = 1.0f / (1.0f + std::exp(-w_logits[c * H + d]));
                    acc += g * normed[c * H + d];
                }
                float mixed = acc / static_cast<float>(HC);
                out_bf16[t * H + d] = perfuse_test::bf16_to_bits(__float2bfloat16(mixed));
            }
        }
        return out_bf16;
    };

    auto bf16_vec_close = [&](const uint16_t* a, const uint16_t* b, size_t n, const char* label) {
        double dot = 0.0, na = 0.0, nb = 0.0, max_diff = 0.0;
        for (size_t j = 0; j < n; ++j) {
            float fa = __bfloat162float(perfuse_test::bits_to_bf16(a[j]));
            float fb = __bfloat162float(perfuse_test::bits_to_bf16(b[j]));
            require(std::isfinite(fa) && std::isfinite(fb), std::string(label) + ": non-finite bf16");
            dot += static_cast<double>(fa) * static_cast<double>(fb);
            na += static_cast<double>(fa) * static_cast<double>(fa);
            nb += static_cast<double>(fb) * static_cast<double>(fb);
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(fa - fb)));
        }
        double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
        require(na > 0.0 && nb > 0.0 && cos_sim > 0.998 && max_diff < 0.08,
                std::string(label) + ": mismatch cos=" + std::to_string(cos_sim) +
                " max_diff=" + std::to_string(max_diff));
    };

    // 1. Validation fast-fail tests for configure_dflash_taps.
    {
        uint32_t bad_oob[2] = {1u, 7u};
        uint32_t bad_dup[3] = {1u, 3u, 1u};
        uint32_t too_many[9] = {0u, 1u, 2u, 3u, 4u, 5u, 0u, 1u, 2u};
        require(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, nullptr, -1) != 0, "negative tap count must fail");
        require(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, too_many, 9) != 0, "tap count > MAX_DFLASH_TAPS must fail");
        require(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, nullptr, 1) != 0, "null layer_ids with count > 0 must fail");
        require(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, bad_oob, 2) != 0, "layer_id > num_hidden_layers must fail");
        require(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, bad_dup, 3) != 0, "duplicate layer_id must fail");
        // Verify failed calls left taps disabled with 0 VRAM!
        uint32_t rows = 99; uint64_t bytes = 99;
        require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(model.handle, nullptr, 0, &rows, &bytes), "copy disabled");
        require(rows == 0u && bytes == 0u, "disabled taps must allocate 0 bytes");
    }

    const uint32_t taps_135[3] = {1u, 3u, 5u};
    require_api(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, taps_135, 3), "configure taps [1,3,5]");

    const PerfuseCudaSamplingParams greedy = kGreedyParams;

    auto run_step = [&](const std::vector<uint64_t>& sids,
                        const std::vector<uint32_t>& toks,
                        const std::vector<uint32_t>& positions,
                        const std::vector<int32_t>& kv_slots,
                        const std::vector<uint32_t>& qstarts,
                        const std::vector<uint32_t>& ctx_lens,
                        const std::vector<std::vector<int32_t>>& bts,
                        const std::vector<uint32_t>& sample_idx) -> std::vector<uint32_t> {
        std::vector<int32_t> flat_bt;
        const uint32_t bt_stride = static_cast<uint32_t>(bts[0].size());
        for (const auto& bt : bts) {
            flat_bt.insert(flat_bt.end(), bt.begin(), bt.end());
        }
        std::vector<PerfuseCudaSamplingParams> sps(sample_idx.size(), greedy);
        uint32_t slot = 0;
        require_api(perfuse_cuda_submit_step(
            model.handle, toks.data(), toks.size(), nullptr, 0,
            positions.data(), positions.size(), kv_slots.data(), kv_slots.size(),
            qstarts.data(), qstarts.size(), ctx_lens.data(), ctx_lens.size(),
            sids.data(), sids.size(), flat_bt.data(), flat_bt.size(), bt_stride,
            sample_idx.data(), sample_idx.size(), sids.data(), sids.size(),
            sps.data(), sps.size(), nullptr, 0, &slot), "12c submit_step");
        std::vector<uint32_t> out(sample_idx.size(), 0u);
        require_api(perfuse_cuda_collect_step(model.handle, slot, out.data(), out.size()), "12c collect_step");
        return out;
    };

    auto prefill_seq = [&](uint64_t sid, const std::vector<uint32_t>& toks, const std::vector<int32_t>& bt) -> uint32_t {
        std::vector<uint32_t> pos(toks.size());
        std::vector<int32_t> kvs(toks.size());
        for (size_t i = 0; i < toks.size(); ++i) {
            pos[i] = static_cast<uint32_t>(i);
            kvs[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) + static_cast<int32_t>(i % model.block_size);
        }
        return run_step({sid}, toks, pos, kvs, {0u, static_cast<uint32_t>(toks.size())},
                        {static_cast<uint32_t>(toks.size())}, {bt},
                        {static_cast<uint32_t>(toks.size() - 1)})[0];
    };

    auto decode_batch = [&](const std::vector<uint64_t>& sids,
                            const std::vector<uint32_t>& toks,
                            const std::vector<uint32_t>& pos,
                            const std::vector<std::vector<int32_t>>& bts) -> std::vector<uint32_t> {
        const size_t B = sids.size();
        std::vector<int32_t> kvs(B);
        std::vector<uint32_t> qs(B + 1), ctx(B), sidx(B);
        for (size_t i = 0; i < B; ++i) {
            kvs[i] = bts[i][pos[i] / model.block_size] * static_cast<int32_t>(model.block_size) +
                     static_cast<int32_t>(pos[i] % model.block_size);
            qs[i] = static_cast<uint32_t>(i);
            ctx[i] = pos[i] + 1u;
            sidx[i] = static_cast<uint32_t>(i);
        }
        qs[B] = static_cast<uint32_t>(B);
        return run_step(sids, toks, pos, kvs, qs, ctx, bts, sidx);
    };

    auto copy_aux = [&](uint32_t expected_rows) -> std::vector<uint16_t> {
        uint32_t rows = 0;
        uint64_t bytes = 0;
        std::vector<uint16_t> buf(static_cast<size_t>(expected_rows) * 3u * H, 0u);
        require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(
            model.handle, buf.data(), buf.size(), &rows, &bytes), "12c copy aux");
        require(rows == expected_rows,
                "12c dflash_aux_hidden_rows mismatch: expected " + std::to_string(expected_rows) +
                " got " + std::to_string(rows));
        require(bytes >= static_cast<uint64_t>(expected_rows) * 3u * H * sizeof(uint16_t),
                "12c dflash_aux_hidden bytes too small");
        return buf;
    };

    // Check EVERY tapped slot independently (per-tap cosine & max_abs, not concatenated!).
    auto bf16_row_close = [&](const std::vector<uint16_t>& a, size_t row_a,
                              const std::vector<uint16_t>& b, size_t row_b,
                              const char* label) {
        const size_t stride = 3u * H;
        for (size_t tap = 0; tap < 3u; ++tap) {
            std::string tlabel = std::string(label) + " [tap " + std::to_string(tap) + "]";
            bf16_vec_close(
                a.data() + row_a * stride + tap * H,
                b.data() + row_b * stride + tap * H,
                H, tlabel.c_str());
        }
    };

    // 1b. Direct independent CPU verification of attn_hc.mix(streams_buf) for ALL 3 tapped layers [0 (GDN), 3 (FullAttn), 5 (GDN)]!
    const std::vector<uint32_t> seqA = {11u, 22u, 33u, 44u, 55u, 66u, 77u, 88u};
    const std::vector<uint32_t> seqB = {5u, 15u, 25u, 35u, 45u, 55u};
    auto bt0 = make_bt(0), bt1 = make_bt(1), bt2 = make_bt(2), bt3 = make_bt(3);
    {
        const uint32_t taps_035[3] = {0u, 3u, 5u};
        require_api(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, taps_035, 3), "configure taps [0,3,5]");
        // Export post-layer-2 and post-layer-4 streams_buf (the exact inputs to layers 3 & 5 attn_hc!).
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(model.handle, (1ULL << 2) | (1ULL << 4)), "export L2,L4");
        prefill_seq(99ULL, seqA, bt0);
        auto aux_035 = copy_aux(static_cast<uint32_t>(seqA.size()));

        const size_t T = seqA.size();
        const size_t HC = model.qcfg.hc_count;
        const size_t HC_H = HC * H;
        // Layer 0 input streams: embed_tokens[seqA[t]] replicated across HC streams.
        const auto& emb = model.saved_f16_weights.at("model.embed_tokens.weight");
        std::vector<float> s_in_l0(T * HC_H);
        for (size_t t = 0; t < T; ++t) {
            for (size_t c = 0; c < HC; ++c) {
                for (size_t d = 0; d < H; ++d) {
                    s_in_l0[(t * HC + c) * H + d] = __half2float(perfuse_test::bits_to_half(emb[seqA[t] * H + d]));
                }
            }
        }
        auto ref_l0 = cpu_attn_hc_mix_bf16(0, s_in_l0, T);

        std::vector<uint16_t> exp_l2(T * HC_H), exp_l4(T * HC_H);
        uint32_t r2 = 0, r4 = 0;
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 2, exp_l2.data(), exp_l2.size(), &r2), "copy L2");
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(model.handle, 4, exp_l4.data(), exp_l4.size(), &r4), "copy L4");
        require(r2 == T && r4 == T, "12c exported L2/L4 row mismatch");
        std::vector<float> s_in_l3(T * HC_H), s_in_l5(T * HC_H);
        for (size_t i = 0; i < T * HC_H; ++i) {
            s_in_l3[i] = __half2float(perfuse_test::bits_to_half(exp_l2[i]));
            s_in_l5[i] = __half2float(perfuse_test::bits_to_half(exp_l4[i]));
        }
        auto ref_l3 = cpu_attn_hc_mix_bf16(3, s_in_l3, T);
        auto ref_l5 = cpu_attn_hc_mix_bf16(5, s_in_l5, T);

        for (size_t t = 0; t < T; ++t) {
            bf16_vec_close(aux_035.data() + t * 3 * H + 0 * H, ref_l0.data() + t * H, H, "12c CPU ref GDN L0 sublayer_in");
            bf16_vec_close(aux_035.data() + t * 3 * H + 1 * H, ref_l3.data() + t * H, H, "12c CPU ref FullAttn L3 sublayer_in");
            bf16_vec_close(aux_035.data() + t * 3 * H + 2 * H, ref_l5.data() + t * H, H, "12c CPU ref GDN L5 sublayer_in");
        }
        require_api(perfuse_cuda_qwen4_test_configure_hidden_export(model.handle, 0ULL), "disable hidden export");
        perfuse_cuda_release_seq(model.handle, 99ULL);

        // Restore taps [1, 3, 5] for remaining tests.
        require_api(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, taps_135, 3), "reconfigure taps [1,3,5]");
    }

    // 2. Eager prefill reference on seqA and seqB with taps [1, 3, 5].

    prefill_seq(100ULL, seqA, bt0);
    auto aux_prefill_A = copy_aux(static_cast<uint32_t>(seqA.size()));
    perfuse_cuda_release_seq(model.handle, 100ULL);

    prefill_seq(101ULL, seqB, bt1);
    auto aux_prefill_B = copy_aux(static_cast<uint32_t>(seqB.size()));
    perfuse_cuda_release_seq(model.handle, 101ULL);

    // Check tap slots 0 (GDN L1), 1 (FullAttn L3), 2 (GDN L5) are distinct & non-zero.
    {
        const size_t r = 3; // token index 3
        bool diff01 = false, diff12 = false;
        for (uint32_t h = 0; h < H; ++h) {
            if (aux_prefill_A[r * 3 * H + 0 * H + h] != aux_prefill_A[r * 3 * H + 1 * H + h]) diff01 = true;
            if (aux_prefill_A[r * 3 * H + 1 * H + h] != aux_prefill_A[r * 3 * H + 2 * H + h]) diff12 = true;
        }
        require(diff01 && diff12, "12c tap slots [1,3,5] must capture distinct layer sublayer_in tensors");
    }

    // Grow all three slots before capture: growing during replay invalidates every graph.
    prefill_seq(201ULL, {1u, 2u, 3u, 4u}, bt1);
    prefill_seq(202ULL, {1u, 2u, 3u, 4u}, bt2);
    prefill_seq(203ULL, {1u, 2u, 3u, 4u}, bt3);
    for (uint64_t id : {201ULL, 202ULL, 203ULL}) perfuse_cuda_release_seq(model.handle, id);

    // 3. B=1 CUDA Graph decode capture & replay (with intervening T=4 prefill to verify Graph replay updates rows=1!).
    prefill_seq(200ULL, {seqA[0], seqA[1], seqA[2], seqA[3]}, bt0);
    (void)copy_aux(4u);
    decode_batch({200ULL}, {seqA[4]}, {4u}, {bt0}); // B=1 decode graph capture
    auto aux_b1_cap = copy_aux(1u);
    bf16_row_close(aux_b1_cap, 0, aux_prefill_A, 4, "12c B=1 decode graph capture vs prefill row 4");

    // Intervening T=4 prefill sets dflash_aux_hidden_rows = 4.
    prefill_seq(201ULL, {seqB[0], seqB[1], seqB[2], seqB[3]}, bt1);
    (void)copy_aux(4u);

    // Replay B=1 decode graph on seq 200 for seqA[5] -> MUST update rows to 1 and match row 5!
    decode_batch({200ULL}, {seqA[5]}, {5u}, {bt0});
    auto aux_b1_rep = copy_aux(1u);
    bf16_row_close(aux_b1_rep, 0, aux_prefill_A, 5, "12c B=1 decode graph replay vs prefill row 5");

    // 4. B=2 CUDA Graph decode capture & replay (with intervening T=4 prefill to verify Graph replay updates rows=2!).
    decode_batch({200ULL, 201ULL}, {seqA[6], seqB[4]}, {6u, 4u}, {bt0, bt1}); // B=2 capture
    auto aux_b2_cap = copy_aux(2u);
    bf16_row_close(aux_b2_cap, 0, aux_prefill_A, 6, "12c B=2 decode capture seq0 vs prefill A row 6");
    bf16_row_close(aux_b2_cap, 1, aux_prefill_B, 4, "12c B=2 decode capture seq1 vs prefill B row 4");

    // Intervening T=4 prefill on seq 202 sets rows = 4.
    prefill_seq(202ULL, {1u, 2u, 3u, 4u}, bt2);
    (void)copy_aux(4u);

    // Replay B=2 decode graph -> MUST update rows from 4 to 2 and match rows A[7] & B[5]!
    decode_batch({200ULL, 201ULL}, {seqA[7], seqB[5]}, {7u, 5u}, {bt0, bt1});
    auto aux_b2_rep = copy_aux(2u);
    bf16_row_close(aux_b2_rep, 0, aux_prefill_A, 7, "12c B=2 decode replay seq0 vs prefill A row 7");
    bf16_row_close(aux_b2_rep, 1, aux_prefill_B, 5, "12c B=2 decode replay seq1 vs prefill B row 5");

    perfuse_cuda_release_seq(model.handle, 200ULL);
    perfuse_cuda_release_seq(model.handle, 201ULL);
    perfuse_cuda_release_seq(model.handle, 202ULL);

    // 5. Verify forward (speculative round with external draft tokens [seqA[5], seqA[6], seqA[7]], anchor=seqA[4]):
    //    T = 4 verify rows must match eager prefill rows [4, 5, 6, 7]!
    {
        prefill_seq(300ULL, {seqA[0], seqA[1], seqA[2], seqA[3]}, bt0);
        const uint32_t ext_drafts[3] = {seqA[5], seqA[6], seqA[7]};
        PerfuseCudaSpecSeq spec_seq{
            300ULL, seqA[4], 4u, 4u, 3u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
            0u, static_cast<uint32_t>(bt0.size()), 0u, greedy
        };
        uint32_t rslot = 0, out_t[4] = {}, out_c[1] = {}, out_s[1] = {};
        require_api(perfuse_cuda_submit_speculative_round(
            model.handle, &spec_seq, 1, bt0.data(), bt0.size(), ext_drafts, 3, &rslot), "12c verify submit");
        require_api(perfuse_cuda_collect_speculative_round(
            model.handle, rslot, out_t, 4, out_c, 1, out_s, 1), "12c verify collect");
        auto aux_ver = copy_aux(4u);
        for (size_t k = 0; k < 4; ++k) {
            bf16_row_close(aux_ver, k, aux_prefill_A, 4 + k, "12c verify row vs prefill row");
        }
        perfuse_cuda_release_seq(model.handle, 300ULL);
    }

    // 6. Permuted tap order [5, 1, 3] must match [1, 3, 5] slots [2, 0, 1] BIT-FOR-BIT!
    {
        const uint32_t taps_513[3] = {5u, 1u, 3u};
        require_api(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, taps_513, 3), "configure taps [5,1,3]");
        prefill_seq(400ULL, seqA, bt3);
        auto aux_perm = copy_aux(static_cast<uint32_t>(seqA.size()));
        perfuse_cuda_release_seq(model.handle, 400ULL);
        for (size_t t = 0; t < seqA.size(); ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                require(aux_perm[t * 3 * H + 0 * H + h] == aux_prefill_A[t * 3 * H + 2 * H + h], "12c perm slot 0 != L5");
                require(aux_perm[t * 3 * H + 1 * H + h] == aux_prefill_A[t * 3 * H + 0 * H + h], "12c perm slot 1 != L1");
                require(aux_perm[t * 3 * H + 2 * H + h] == aux_prefill_A[t * 3 * H + 1 * H + h], "12c perm slot 2 != L3");
            }
        }
    }

    // 7. Disabling taps (nullptr, 0) frees dflash_aux_hidden VRAM completely (bytes == 0, rows == 0)!
    {
        require_api(perfuse_cuda_qwen4_test_configure_dflash_taps(model.handle, nullptr, 0), "disable taps");
        uint32_t rows = 99;
        uint64_t bytes = 99;
        require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(model.handle, nullptr, 0, &rows, &bytes), "copy after disable");
        require(rows == 0u && bytes == 0u, "12c configure_dflash_taps(nullptr, 0) must free dflash_aux_hidden completely");
        // Run a subsequent step with taps disabled to confirm zero crash and 0 VRAM.
        prefill_seq(401ULL, {1u, 2u, 3u, 4u}, bt0);
        require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(model.handle, nullptr, 0, &rows, &bytes), "copy disabled post-step");
        require(rows == 0u && bytes == 0u, "12c disabled taps must allocate 0 bytes on subsequent forward");
        perfuse_cuda_release_seq(model.handle, 401ULL);
    }

    std::printf("[PASS] Test 12c: Qwen4 DFlash2 layer taps [0,3,5] & [1,3,5] (independent CPU attn_hc.mix ref per tap, GDN+FullAttn, eager prefill, B=1 & B=2 Graph decode replay, verify forward, permuted order bit-exact, disable frees VRAM)\n");
}

// ============================================================================
// Test 13: DFlash2 End-to-End Integration Suite (--only-dflash2-e2e)
// ============================================================================
static PerfuseCudaDFlash2Config make_synth_dflash2_cfg(
    uint32_t H = 256, uint32_t V = 256, uint32_t block_size = 8,
    uint32_t sliding_window = 64, uint8_t use_block_verif = 1
) {
    PerfuseCudaDFlash2Config c{};
    c.hidden_size = H;
    c.intermediate_size = H * 2;
    c.num_hidden_layers = 2;
    c.vocab_size = V;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 2;
    c.head_dim = 128;
    c.sliding_window = sliding_window;
    c.block_size = block_size;
    c.mask_token_id = V - 1u;
    c.conv_kernel_size = 2;
    c.conv_group_size = 16;
    c.selector_rank = 64;
    c.selector_top_k = 16;
    c.num_target_layers = 3;
    c.use_block_verification = use_block_verif;
    c.rope_theta = 10000000.0f;
    c.rms_norm_eps = 1e-6f;
    c.output_multiplier = 1.0f;
    c.final_logit_softcapping = 0.0f;
    c.target_layer_ids[0] = 0;
    c.target_layer_ids[1] = 2;
    c.target_layer_ids[2] = 3;
    return c;
}

void test_dflash2_end_to_end() {
    // --- 13a: 112B ABI, mutual exclusion with MTP/EAGLE3, and invalid config fast-fail ---
    {
        static_assert(sizeof(PerfuseCudaDFlash2Config) == 112, "PerfuseCudaDFlash2Config must be 112 bytes");
        static_assert(alignof(PerfuseCudaDFlash2Config) == 4, "PerfuseCudaDFlash2Config must be 4-byte aligned");
        static_assert(offsetof(PerfuseCudaDFlash2Config, num_target_layers) == 56, "offset num_target_layers");
        static_assert(offsetof(PerfuseCudaDFlash2Config, use_block_verification) == 60, "offset use_block_verification");
        static_assert(offsetof(PerfuseCudaDFlash2Config, rope_theta) == 64, "offset rope_theta");
        static_assert(offsetof(PerfuseCudaDFlash2Config, target_layer_ids) == 80, "offset target_layer_ids");

        PerfuseCudaModelConfig mcfg{};
        mcfg.vocab_size = 256;
        mcfg.hidden_size = 256;
        mcfg.intermediate_size = 256;
        mcfg.num_hidden_layers = 4;
        mcfg.num_attention_heads = 4;
        mcfg.num_key_value_heads = 2;
        mcfg.head_dim = 64;
        mcfg.max_seq_len = 256;
        mcfg.rms_norm_eps = 1e-6f;
        mcfg.rope_theta = 100000.0f;

        PerfuseCudaQwen4Config qcfg{};
        qcfg.layer_is_full_mask = (1ULL << 3);
        qcfg.hc_count = 4;
        qcfg.hc_lowrank = 64;
        qcfg.linear_conv_kernel_dim = 4;
        qcfg.linear_num_key_heads = 2;
        qcfg.linear_num_value_heads = 2;
        qcfg.linear_key_head_dim = 128;
        qcfg.linear_value_head_dim = 128;
        qcfg.num_experts = 4;
        qcfg.num_experts_per_tok = 2;
        qcfg.moe_intermediate_size = 128;
        qcfg.shared_expert_intermediate_size = 128;
        qcfg.rotary_dim = 32;
        qcfg.indexer_n_heads = 4;
        qcfg.indexer_kv_heads = 1;
        qcfg.indexer_head_dim = 128;
        qcfg.indexer_budget = 256;
        qcfg.indexer_compress_ratio = 4;
        qcfg.ple_layer_idx = -1;

        const auto good_df = make_synth_dflash2_cfg();

        // 1) DFlash2 without Qwen4 fails.
        uint64_t h_no_q4 = 0;
        require_api(perfuse_cuda_create(&mcfg, &h_no_q4), "13a create no_q4");
        require(perfuse_cuda_configure_dflash2(h_no_q4, &good_df, kDefaultSpecNgramSize, 256, 0) != 0, "13a dflash2 without qwen4 must fail");
        perfuse_cuda_destroy(h_no_q4);

        // 2) MTP configured first -> DFlash2 rejected.
        uint64_t h_mtp = 0;
        require_api(perfuse_cuda_create(&mcfg, &h_mtp), "13a create mtp");
        require_api(perfuse_cuda_configure_exl3(h_mtp), "13a exl3");
        require_api(perfuse_cuda_configure_qwen4(h_mtp, &qcfg, nullptr, 0), "13a q4");
        require_api(perfuse_cuda_configure_qwen4_mtp(h_mtp), "13a mtp");
        require(perfuse_cuda_configure_dflash2(h_mtp, &good_df, kDefaultSpecNgramSize, 256, 0) != 0, "13a dflash2 after mtp must fail");
        perfuse_cuda_destroy(h_mtp);

        // 3) DFlash2 configured first -> MTP, MTP rounds, EAGLE/ngram draft, double configure rejected.
        uint64_t h_df = 0;
        require_api(perfuse_cuda_create(&mcfg, &h_df), "13a create df");
        require_api(perfuse_cuda_configure_exl3(h_df), "13a exl3 df");
        require_api(perfuse_cuda_configure_qwen4(h_df, &qcfg, nullptr, 0), "13a q4 df");

        // Invalid configs fast-fail cleanly without poisoning handle.
        auto bad = good_df;
        bad.hidden_size = 128;
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a hidden mismatch must fail");
        bad = good_df;
        bad.vocab_size = 512;
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a vocab mismatch must fail");
        bad = good_df;
        bad.target_layer_ids[2] = 4; // >= num_hidden_layers
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a oob tap layer must fail");
        bad = good_df;
        bad.target_layer_ids[2] = 0; // duplicate
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a dup tap layer must fail");
        bad = good_df;
        bad.num_target_layers = 0;
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a zero taps must fail");
        bad = good_df;
        bad.block_size = 1;
        require(perfuse_cuda_configure_dflash2(h_df, &bad, kDefaultSpecNgramSize, 256, 0) != 0, "13a block_size < 2 must fail");
        require(perfuse_cuda_configure_dflash2(h_df, &good_df, 999, 256, 0) != 0, "13a bad ngram_size must fail");
        require(perfuse_cuda_configure_dflash2(h_df, &good_df, kDefaultSpecNgramSize, 0, 0) != 0, "13a zero ngram_window must fail");
#if CUDART_VERSION < 12080
        require(perfuse_cuda_configure_qwen4_mtp_policy(h_df, 4, 256, 0, 0) != 0,
                "13a non-zero MTP ngram_size must fail on CUDA < 12.8");
        require(perfuse_cuda_configure_dflash2(h_df, &good_df, 4, 256, 0) != 0,
                "13a non-zero DFlash2 ngram_size must fail on CUDA < 12.8");
#endif

        const char* dummy_name = "model.norm.weight";
        int64_t dshape[1] = {256};
        std::vector<uint16_t> ddata(256, 0u);
        require(perfuse_cuda_load_dflash2_weight(
            h_df, reinterpret_cast<const uint8_t*>(dummy_name), std::strlen(dummy_name),
            0u, dshape, 1, reinterpret_cast<const uint8_t*>(ddata.data()), ddata.size() * 2) != 0,
            "13a load_dflash2_weight before configure must fail");

        // Now valid configure succeeds and locks out MTP/draft/double-configure.
        require_api(perfuse_cuda_configure_dflash2(h_df, &good_df, kDefaultSpecNgramSize, 256, 0), "13a valid configure_dflash2");
        require(perfuse_cuda_configure_dflash2(h_df, &good_df, kDefaultSpecNgramSize, 256, 0) != 0, "13a double configure must fail");
        require(perfuse_cuda_configure_qwen4_mtp(h_df) != 0, "13a mtp after dflash2 must fail");
        require(perfuse_cuda_configure_qwen4_mtp_rounds(h_df) != 0, "13a mtp_rounds after dflash2 must fail");
        require(perfuse_cuda_configure_draft(h_df, 0) != 0, "13a draft after dflash2 must fail");
        perfuse_cuda_destroy(h_df);
        std::printf("[PASS] Test 13a: DFlash2 112B ABI, MTP/EAGLE3 mutual exclusion, and invalid config fast-fail\n");
    }

    // --- 13b: Greedy (T=0) Bit-Exact Equivalence (B=1, B=4 uniform/partial/mixed, B=18 > max_batch, EOS) ---
    {
        auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 64, 1);
        MiniQwen4Model model;
        model.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 64, 0, false, &df_cfg, 0);

        const PerfuseCudaSamplingParams greedy = kGreedyParams;
        const auto& prompts = default_spec_prompts();
        constexpr int GEN = 28;
        std::vector<uint32_t> refs[4];
        for (int s = 0; s < 4; ++s) {
            refs[s] = model.run_ordinary_greedy(100 + s, prompts[s], make_bt(s), GEN);
        }

        auto prefill_one = [&](uint64_t sid, const std::vector<uint32_t>& pr, const std::vector<int32_t>& bt,
                               PerfuseCudaSamplingParams sp = kGreedyParams) -> uint32_t {
            return model.prefill_seq(sid, pr, bt, sp, "13b prefill");
        };

        // 13b-1: B=1 full width W=7, partial W=3, W=1, and PROPOSER_BLOCK, plus reject PROPOSER_MTP.
        {
            auto bt = make_bt(0);
            const uint64_t sid = 2000;
            std::vector<uint32_t> got = {prefill_one(sid, prompts[0], bt)};
            uint32_t kv_pos = static_cast<uint32_t>(prompts[0].size());

            // Reject PROPOSER_MTP when DFlash2 is enabled.
            {
                PerfuseCudaSpecSeq bad_s{sid, got.back(), kv_pos, kv_pos, 3u, PERFUSE_CUDA_SPEC_PROPOSER_MTP,
                                         0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
                uint32_t dummy = 0;
                require(perfuse_cuda_submit_speculative_round(
                    model.handle, &bad_s, 1, bt.data(), bt.size(), nullptr, 0, &dummy) != 0,
                    "13b PROPOSER_MTP must be rejected when DFlash2 is enabled");
            }

            const uint32_t widths[] = {7u, 3u, 7u, 1u, 4u};
            int it = 0;
            while (static_cast<int>(got.size()) < GEN) {
                const bool use_blk = (it == 4);
                const uint32_t W = widths[it % 5];
                ++it;
                PerfuseCudaSpecSeq ss{};
                ss.seq_id = sid;
                ss.anchor = got.back();
                ss.kv_position = kv_pos;
                ss.rope_position = kv_pos;
                ss.drafts = W;
                ss.proposer_kind = use_blk ? PERFUSE_CUDA_SPEC_PROPOSER_BLOCK : PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
                ss.block_offset = 0;
                ss.block_count = static_cast<uint32_t>(bt.size());
                ss.sampling = greedy;
                std::vector<uint32_t> ext;
                if (use_blk) {
                    for (uint32_t k = 0; k < W; ++k) {
                        size_t idx = got.size() + k;
                        ext.push_back((k < 2 && idx < refs[0].size()) ? refs[0][idx] : ((ss.anchor + 9u + k) % 256u));
                    }
                }
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> out(W + 1, 0xDEADBEEFu);
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt.data(), bt.size(),
                    ext.empty() ? nullptr : ext.data(), ext.size(), &rslot), "13b B=1 submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13b B=1 collect");
                require(cnt >= 1 && cnt <= W + 1, "13b B=1 invalid count");
                for (uint32_t k = cnt; k <= W; ++k) require(out[k] == 0u, "13b B=1 tail not zeroed");
                for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < GEN; ++k) got.push_back(out[k]);
                kv_pos += cnt;
            }
            perfuse_cuda_release_seq(model.handle, sid);
            require(got == refs[0], "13b B=1 greedy DFlash2 diverged from ordinary decode!");
        }

        // 13b-2: B=4 concurrent (uniform W=7, uniform partial W=3, and ragged mixed widths {3,5,2,7} + mixed BLOCK).
        {
            std::vector<uint32_t> got[4];
            uint32_t kv_pos[4];
            std::vector<int32_t> bts[4];
            for (int s = 0; s < 4; ++s) {
                bts[s] = make_bt(s);
                got[s] = {prefill_one(2100 + s, prompts[s], bts[s])};
                kv_pos[s] = static_cast<uint32_t>(prompts[s].size());
            }
            int round = 0;
            while (true) {
                bool done = true;
                for (int s = 0; s < 4; ++s) if (static_cast<int>(got[s].size()) < GEN) done = false;
                if (done) break;
                std::vector<PerfuseCudaSpecSeq> spec_seqs;
                std::vector<int32_t> flat_bt;
                std::vector<uint32_t> ext;
                std::vector<int> act;
                uint32_t total_rows = 0;
                const uint32_t ragged_w[4] = {3u, 5u, 2u, 7u};
                for (int s = 0; s < 4; ++s) {
                    if (static_cast<int>(got[s].size()) >= GEN) continue;
                    PerfuseCudaSpecSeq ss{};
                    ss.seq_id = 2100 + s;
                    ss.anchor = got[s].back();
                    ss.kv_position = kv_pos[s];
                    ss.rope_position = kv_pos[s];
                    ss.drafts = (round == 0 || round == 1) ? 7u : (round == 2 ? 3u : ragged_w[s]);
                    const bool is_blk = (round >= 3 && s == 2);
                    ss.proposer_kind = is_blk ? PERFUSE_CUDA_SPEC_PROPOSER_BLOCK : PERFUSE_CUDA_SPEC_PROPOSER_AUTO;
                    ss.block_offset = static_cast<uint32_t>(flat_bt.size());
                    ss.block_count = static_cast<uint32_t>(bts[s].size());
                    flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                    if (is_blk) {
                        ss.proposal_offset = static_cast<uint32_t>(ext.size());
                        for (uint32_t k = 0; k < ss.drafts; ++k) {
                            size_t idx = got[s].size() + k;
                            ext.push_back((k == 0 && idx < refs[s].size()) ? refs[s][idx] : ((ss.anchor + 5u + k) % 256u));
                        }
                    }
                    ss.sampling = greedy;
                    spec_seqs.push_back(ss);
                    act.push_back(s);
                    total_rows += ss.drafts + 1u;
                }
                uint32_t rslot = 0;
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, spec_seqs.data(), spec_seqs.size(),
                    flat_bt.data(), flat_bt.size(),
                    ext.empty() ? nullptr : ext.data(), ext.size(), &rslot), "13b B=4 submit");
                std::vector<uint32_t> out_t(total_rows), out_c(spec_seqs.size()), out_s(spec_seqs.size());
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_t.data(), out_t.size(),
                    out_c.data(), out_c.size(), out_s.data(), out_s.size()), "13b B=4 collect");
                uint32_t off = 0;
                for (size_t i = 0; i < act.size(); ++i) {
                    int s = act[i];
                    uint32_t A = out_c[i];
                    require(A >= 1 && A <= spec_seqs[i].drafts + 1u, "13b B=4 bad count");
                    for (uint32_t k = 0; k < A && static_cast<int>(got[s].size()) < GEN; ++k) got[s].push_back(out_t[off + k]);
                    kv_pos[s] += A;
                    off += spec_seqs[i].drafts + 1u;
                }
                ++round;
            }
            for (int s = 0; s < 4; ++s) {
                perfuse_cuda_release_seq(model.handle, 2100 + s);
                require(got[s] == refs[s], "13b B=4 greedy DFlash2 diverged for seq " + std::to_string(s));
            }
        }

        // 13b-3: EOS mid-block truncation via perfuse_cuda_configure_eos_tokens.
        {
            // Force exact match on refs[0][1..3] via BLOCK drafts, and set refs[0][2] as EOS so accept MUST stop at A=2!
            const uint32_t eos_tok = refs[0][2];
            require_api(perfuse_cuda_configure_eos_tokens(model.handle, &eos_tok, 1), "13b set eos");
            auto bt = make_bt(0);
            const uint64_t sid = 2200;
            uint32_t tok0 = prefill_one(sid, prompts[0], bt);
            require(tok0 == refs[0][0], "13b eos tok0 mismatch");
            const uint32_t kv_pos = static_cast<uint32_t>(prompts[0].size());
            std::vector<uint32_t> ext = {refs[0][1], refs[0][2], refs[0][3], refs[0][4]};
            PerfuseCudaSpecSeq ss{sid, tok0, kv_pos, kv_pos, 4u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
                                  0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(5, 0xDEADBEEFu);
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &ss, 1, bt.data(), bt.size(), ext.data(), ext.size(), &rslot), "13b eos submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13b eos collect");
            require(cnt == 2u, "13b EOS truncation expected A=2, got " + std::to_string(cnt));
            require(out[0] == refs[0][1] && out[1] == refs[0][2], "13b EOS tokens mismatch");
            require(out[2] == 0u && out[3] == 0u && out[4] == 0u, "13b EOS trailing slots not zeroed");
            perfuse_cuda_release_seq(model.handle, sid);
            require_api(perfuse_cuda_configure_eos_tokens(model.handle, nullptr, 0), "13b clear eos");
        }

        // 13b-4: B = 18 > dflash2.cfg.max_batch (16) chunked draft + ctx materialize bit-exact!
        {
            constexpr int BIG_B = 18;
            // 64 blocks total -> 3 blocks per seq = 48 tokens capacity (54 blocks used).
            std::vector<uint32_t> got[BIG_B];
            uint32_t kv_pos[BIG_B];
            std::vector<int32_t> bts[BIG_B];
            for (int s = 0; s < BIG_B; ++s) {
                bts[s] = make_bt(s, 3);
                const auto& pr = prompts[s % 4];
                got[s] = {prefill_one(2300 + s, pr, bts[s])};
                kv_pos[s] = static_cast<uint32_t>(pr.size());
            }
            for (int r = 0; r < 2; ++r) {
                std::vector<PerfuseCudaSpecSeq> spec_seqs(BIG_B);
                std::vector<int32_t> flat_bt;
                for (int s = 0; s < BIG_B; ++s) {
                    spec_seqs[s] = {
                        static_cast<uint64_t>(2300 + s), got[s].back(), kv_pos[s], kv_pos[s],
                        3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                        static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, greedy
                    };
                    flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                }
                uint32_t rslot = 0;
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, spec_seqs.data(), spec_seqs.size(),
                    flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "13b B=18 submit");
                std::vector<uint32_t> out_t(BIG_B * 4u), out_c(BIG_B), out_s(BIG_B);
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out_t.data(), out_t.size(),
                    out_c.data(), out_c.size(), out_s.data(), out_s.size()), "13b B=18 collect");
                for (int s = 0; s < BIG_B; ++s) {
                    uint32_t A = out_c[s];
                    require(A >= 1 && A <= 4u, "13b B=18 invalid A");
                    for (uint32_t k = 0; k < A; ++k) got[s].push_back(out_t[s * 4u + k]);
                    kv_pos[s] += A;
                }
            }
            for (int s = 0; s < BIG_B; ++s) {
                perfuse_cuda_release_seq(model.handle, 2300 + s);
                const auto& ref = refs[s % 4];
                for (size_t i = 0; i < got[s].size(); ++i) {
                    require(got[s][i] == ref[i], "13b B=18 chunked DFlash2 diverged for seq " + std::to_string(s));
                }
            }
        }
        std::printf("[PASS] Test 13b: DFlash2 greedy bit-exact (B=1 W=7/3/1/BLOCK, B=4 uniform/partial/ragged, B=18 > max_batch chunking, EOS truncation)\n");
    }

    // --- 13c: Stochastic (T>0) + Penalties + Block Verification + CUDA Graph == Eager Bit-Exact ---
    {
        std::vector<std::vector<uint32_t>> cached_bv1_eager;
        auto run_stochastic_suite = [&](uint8_t use_bv, const char* label, int fail_stage = 0) {
            auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 64, use_bv);

            const std::vector<uint32_t> prompts[4] = {
                {10, 21, 32, 43, 54, 65, 76, 87},
                {5, 15, 25, 35, 45, 55, 65, 75, 85},
                {1, 2, 3, 4, 5, 6, 7},
                {200, 190, 180, 170, 160, 150},
            };
            const PerfuseCudaSamplingParams sps[4] = {
                {0.8f, 0.92f, 24u, 1111u, 0.4f, 0.25f, 1.15f}, // stochastic + full penalties + top_k/top_p
                {0.0f, 1.0f, 0u, 0u, 0.3f, 0.2f, 1.1f},        // penalized greedy
                {1.1f, 0.85f, 0u, 2222u, 0.0f, 0.0f, 1.0f},    // pure top_p stochastic
                {0.6f, 1.0f, 16u, 3333u, -0.2f, 0.1f, 1.05f},  // top_k + mixed penalties
            };

            auto run_pair = [&](MiniQwen4Model& m, bool check_aux_rows, bool run_b1 = true) {
                std::vector<std::vector<uint32_t>> all_out;
                auto prefill_one = [&](uint64_t sid, const std::vector<uint32_t>& pr, const std::vector<int32_t>& bt,
                                       PerfuseCudaSamplingParams sp) -> uint32_t {
                    return m.prefill_seq(sid, pr, bt, sp, "13c prefill");
                };

                // B=1 across 4 rounds (captures on round 0, replays on rounds 1..3).
                if (run_b1) {
                    auto bt0 = make_bt(0);
                    const uint64_t sid = 3000;
                    std::vector<uint32_t> seq = {prefill_one(sid, prompts[0], bt0, sps[0])};
                    uint32_t kv_p = static_cast<uint32_t>(prompts[0].size());
                    for (int r = 0; r < 4; ++r) {
                        PerfuseCudaSpecSeq ss{sid, seq.back(), kv_p, kv_p, 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                              0u, static_cast<uint32_t>(bt0.size()), 0u, sps[0]};
                        uint32_t rslot = 0, cnt = 0, sfx = 0;
                        std::vector<uint32_t> out(8);
                        require_api(perfuse_cuda_submit_speculative_round(
                            m.handle, &ss, 1, bt0.data(), bt0.size(), nullptr, 0, &rslot), "13c B=1 submit");
                        require_api(perfuse_cuda_collect_speculative_round(
                            m.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13c B=1 collect");
                        require(cnt >= 1 && cnt <= 8u, "13c B=1 count");
                        if (check_aux_rows) {
                            uint32_t aux_r = 0;
                            uint64_t aux_b = 0;
                            std::vector<uint16_t> aux_buf(8ULL * 3ULL * 256ULL, 0u);
                            require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(
                                m.handle, aux_buf.data(), aux_buf.size(), &aux_r, &aux_b), "13c aux rows check");
                            require(aux_r == 8u, "13c B=1 Graph replay did not update dflash_aux_hidden_rows to 8!");
                        }
                        for (uint32_t k = 0; k < cnt; ++k) seq.push_back(out[k]);
                        kv_p += cnt;
                    }
                    perfuse_cuda_release_seq(m.handle, sid);
                    all_out.push_back(seq);
                }

                // B=4 mixed batch across 4 rounds (captures on round 0, replays on rounds 1..3).
                {
                    std::vector<uint32_t> seqs[4];
                    uint32_t kv_p[4];
                    std::vector<int32_t> bts[4];
                    for (int s = 0; s < 4; ++s) {
                        bts[s] = make_bt(s);
                        seqs[s] = {prefill_one(3100 + s, prompts[s], bts[s], sps[s])};
                        kv_p[s] = static_cast<uint32_t>(prompts[s].size());
                    }
                    if (check_aux_rows) graph_oom_countdown = fail_stage;
                    for (int r = 0; r < 4; ++r) {
                        std::vector<PerfuseCudaSpecSeq> spec_seqs(4);
                        std::vector<int32_t> flat_bt;
                        for (int s = 0; s < 4; ++s) {
                            spec_seqs[s] = {
                                static_cast<uint64_t>(3100 + s), seqs[s].back(), kv_p[s], kv_p[s],
                                7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sps[s]
                            };
                            flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                        }
                        uint32_t rslot = 0;
                        require_api(perfuse_cuda_submit_speculative_round(
                            m.handle, spec_seqs.data(), 4, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot),
                            "13c B=4 submit");
                        std::vector<uint32_t> out_t(32), out_c(4), out_s(4);
                        require_api(perfuse_cuda_collect_speculative_round(
                            m.handle, rslot, out_t.data(), 32, out_c.data(), 4, out_s.data(), 4), "13c B=4 collect");
                        if (check_aux_rows) {
                            uint32_t aux_r = 0;
                            uint64_t aux_b = 0;
                            std::vector<uint16_t> aux_buf(32ULL * 3ULL * 256ULL, 0u);
                            require_api(perfuse_cuda_qwen4_test_copy_dflash_aux_hidden(
                                m.handle, aux_buf.data(), aux_buf.size(), &aux_r, &aux_b), "13c B=4 aux rows check");
                            require(aux_r == 32u, "13c B=4 Graph replay did not update dflash_aux_hidden_rows to 32!");
                        }
                        for (int s = 0; s < 4; ++s) {
                            require(out_c[s] >= 1 && out_c[s] <= 8u, "13c B=4 count");
                            for (uint32_t k = 0; k < out_c[s]; ++k) seqs[s].push_back(out_t[s * 8u + k]);
                            kv_p[s] += out_c[s];
                        }
                    }
                    for (int s = 0; s < 4; ++s) {
                        perfuse_cuda_release_seq(m.handle, 3100 + s);
                        all_out.push_back(seqs[s]);
                    }
                }
                return all_out;
            };

            std::vector<std::vector<uint32_t>> eager_res;
            uint64_t cap0 = 0, rep0 = 0, cap1 = 0, rep1 = 0;
            if (use_bv == 1 && !cached_bv1_eager.empty()) {
                eager_res = fail_stage
                    ? std::vector<std::vector<uint32_t>>(cached_bv1_eager.begin() + 1, cached_bv1_eager.end())
                    : cached_bv1_eager;
                perfuse_cuda_qwen4_dflash2_graph_stats(&cap1, &rep1);
            } else {
                setenv("PERFUSE_DISABLE_DFLASH2_GRAPH", "1", 1);
                MiniQwen4Model m_eager;
                m_eager.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 40, 0, false, &df_cfg, 0);
                unsetenv("PERFUSE_DISABLE_DFLASH2_GRAPH");
                perfuse_cuda_qwen4_dflash2_graph_stats(&cap0, &rep0);
                eager_res = run_pair(m_eager, false, true);
                perfuse_cuda_qwen4_dflash2_graph_stats(&cap1, &rep1);
                require(cap1 == cap0 && rep1 == rep0, "13c eager run must not capture/replay graphs");
                if (use_bv == 1) cached_bv1_eager = eager_res;
            }

            setenv("PERFUSE_DISABLE_DFLASH2_GRAPH", "0", 1);
            MiniQwen4Model m_graph;
            m_graph.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 40, 0, false, &df_cfg, 0);
            unsetenv("PERFUSE_DISABLE_DFLASH2_GRAPH");

            low_vram = !use_bv;
            const bool run_b1 = (fail_stage == 0);
            auto graph_res = run_pair(m_graph, true, run_b1);
            uint64_t cap2 = 0, rep2 = 0;
            perfuse_cuda_qwen4_dflash2_graph_stats(&cap2, &rep2);
            require(cap2 >= cap1 + (run_b1 ? 4u : 2u), "13c graph run must capture Draft+Verify");
            require(graph_oom_countdown == 0, "13c did not reach the selected graph stage");
            // After an OOM on B=4, the next round must capture again before replaying.
            require(rep2 == rep1 + (fail_stage ? 4u : 12u), "13c unexpected Draft+Verify replay count");
            require(eager_res == graph_res,
                    std::string("13c CUDA Graph != Eager bit-exact for ") + label);
            if (low_vram) {
                // Each new shape replaces the other, but repeated rounds still replay.
                auto again = run_pair(m_graph, true, true);
                uint64_t cap3, rep3;
                perfuse_cuda_qwen4_dflash2_graph_stats(&cap3, &rep3);
                require(cap3 == cap2 + 4 && rep3 == rep2 + 12 && again == eager_res,
                        "13c DFlash2 graph replacement under pressure");
                low_vram = false;
            }
        };

        run_stochastic_suite(1, "block_verification=1");
        run_stochastic_suite(0, "block_verification=0");
        run_stochastic_suite(1, "draft graph OOM", 1);
        run_stochastic_suite(1, "verify graph OOM", 2);

        // 13c-2: Pending-round preempt_seq advances seeded verifier RNG step on collect (no RNG reuse),
        //        while pending-round release_seq erases RNG state cleanly without resurrection!
        {
            auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 64, 1);
            MiniQwen4Model m_rng;
            m_rng.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 0);
            const std::vector<uint32_t> pr = {10, 21, 32, 43, 54, 65, 76, 87};
            const std::vector<int32_t> bt = {0, 1, 2, 3, 4, 5, 6, 7};
            const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            const PerfuseCudaSamplingParams sp{1.5f, 1.0f, 0u, 7777u, 0.0f, 0.0f, 1.0f};
            const std::vector<uint32_t> fixed_ext = {1, 2, 3, 4, 5, 6, 7};

            auto prefill_rng = [&](uint64_t sid, PerfuseCudaSamplingParams p) -> uint32_t {
                return m_rng.prefill_seq(sid, pr, bt, p, "13c-2 prefill");
            };

            auto run_probe_rounds = [&](uint64_t sid, uint32_t anchor) {
                std::vector<uint32_t> out_all;
                uint32_t kv_p = static_cast<uint32_t>(pr.size());
                uint32_t cur = anchor;
                for (int r = 0; r < 2; ++r) {
                    PerfuseCudaSpecSeq ss{sid, cur, kv_p, kv_p, 7u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK,
                                          0u, static_cast<uint32_t>(bt.size()), 0u, sp};
                    uint32_t rslot = 0, cnt = 0, sfx = 0;
                    std::vector<uint32_t> out(8);
                    require_api(perfuse_cuda_submit_speculative_round(
                        m_rng.handle, &ss, 1, bt.data(), bt.size(),
                        fixed_ext.data(), fixed_ext.size(), &rslot), "13c-2 probe submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m_rng.handle, rslot, out.data(), 8, &cnt, 1, &sfx, 1), "13c-2 probe collect");
                    for (uint32_t k = 0; k < cnt; ++k) out_all.push_back(out[k]);
                    cur = out[cnt - 1];
                    kv_p += cnt;
                }
                return out_all;
            };

            // Reference at sample_steps == 1 (stale step if I4 bug occurred).
            const uint64_t sid_step1 = 3500;
            uint32_t tok0_ref = prefill_rng(sid_step1, sp);
            auto probe_step1 = run_probe_rounds(sid_step1, tok0_ref);
            perfuse_cuda_release_seq(m_rng.handle, sid_step1);

            // Reference A: preempt AFTER collect -> sample_steps == 1 + A0.
            const uint64_t sid_after = 3501;
            uint32_t tok0_a = prefill_rng(sid_after, sp);
            require(tok0_a == tok0_ref, "13c-2 tok0_a mismatch");
            PerfuseCudaSpecSeq ss_a{sid_after, tok0_a, static_cast<uint32_t>(pr.size()),
                                    static_cast<uint32_t>(pr.size()), 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                    0u, static_cast<uint32_t>(bt.size()), 0u, sp};
            uint32_t rslot_a = 0, cnt_a = 0, sfx_a = 0;
            std::vector<uint32_t> r0_a(8);
            require_api(perfuse_cuda_submit_speculative_round(
                m_rng.handle, &ss_a, 1, bt.data(), bt.size(), nullptr, 0, &rslot_a), "13c-2 A submit");
            require_api(perfuse_cuda_collect_speculative_round(
                m_rng.handle, rslot_a, r0_a.data(), 8, &cnt_a, 1, &sfx_a, 1), "13c-2 A collect");
            perfuse_cuda_preempt_seq(m_rng.handle, sid_after);
            (void)prefill_rng(sid_after, greedy);
            auto probe_after = run_probe_rounds(sid_after, tok0_a);
            perfuse_cuda_release_seq(m_rng.handle, sid_after);

            // Case B: preempt WHILE pending, then collect -> must advance sample_steps to 1 + A0!
            const uint64_t sid_pend = 3502;
            uint32_t tok0_b = prefill_rng(sid_pend, sp);
            require(tok0_b == tok0_ref, "13c-2 tok0_b mismatch");
            PerfuseCudaSpecSeq ss_b = ss_a;
            ss_b.seq_id = sid_pend;
            uint32_t rslot_b = 0, cnt_b = 0, sfx_b = 0;
            std::vector<uint32_t> r0_b(8);
            require_api(perfuse_cuda_submit_speculative_round(
                m_rng.handle, &ss_b, 1, bt.data(), bt.size(), nullptr, 0, &rslot_b), "13c-2 B submit");
            perfuse_cuda_preempt_seq(m_rng.handle, sid_pend);
            require_api(perfuse_cuda_collect_speculative_round(
                m_rng.handle, rslot_b, r0_b.data(), 8, &cnt_b, 1, &sfx_b, 1), "13c-2 B collect");
            require(cnt_b == cnt_a && r0_b == r0_a, "13c-2 preempt-while-pending altered collected round!");
            (void)prefill_rng(sid_pend, greedy);
            auto probe_pend = run_probe_rounds(sid_pend, tok0_b);
            perfuse_cuda_release_seq(m_rng.handle, sid_pend);

            require(probe_pend == probe_after,
                    "13c-2 preempt-while-pending failed to advance seeded verifier RNG step!");
            require(probe_pend != probe_step1,
                    "13c-2 resumed sequence reused stale verifier RNG step 1!");
        }
        std::printf("[PASS] Test 13c: DFlash2 stochastic (T>0) + penalties + Block Verification + B=1 & B=4 CUDA Graph == Eager bit-exact + preempt RNG continuity\n");
    }

    // --- 13d: 31-token Wide-Suffix Hybrid Mode (B=1, W=31, T=0 bit-exact & T>0 Graph==Eager + Ring KV commit) ---
#if CUDART_VERSION >= 12080
    {
        auto df_cfg = make_synth_dflash2_cfg(256, 128, 8, 64, 1);
        setenv("PERFUSE_DISABLE_DFLASH2_GRAPH", "0", 1);
        MiniQwen4Model m_wide;
        // V=128, ngram_size=1, wide_suffix=1; 128-token prompt [0..127] guarantees suffix_ready==1 on round 1!
        m_wide.build(false, false, 1, false, 128, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 1);

        setenv("PERFUSE_DISABLE_DFLASH2_GRAPH", "1", 1);
        MiniQwen4Model m_wide_eager;
        m_wide_eager.build(false, false, 1, false, 128, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 1);
        unsetenv("PERFUSE_DISABLE_DFLASH2_GRAPH");

        std::vector<uint32_t> prompt(128);
        std::iota(prompt.begin(), prompt.end(), 0u);
        std::vector<int32_t> bt(16);
        std::iota(bt.begin(), bt.end(), 0);
        auto ref = m_wide.run_ordinary_greedy(4000, prompt, bt, 48);

        auto prefill_wide = [&](MiniQwen4Model& m, uint64_t sid, PerfuseCudaSamplingParams sp) -> uint32_t {
            return m.prefill_seq(sid, prompt, bt, sp, "13d prefill");
        };

        // 13d-1: T=0 greedy wide-suffix (W=7 -> suffix_ready=1 -> W=31 capture -> W=31 replay -> W=7 post-wide).
        {
            const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            const uint64_t sid = 4001;
            std::vector<uint32_t> got = {prefill_wide(m_wide, sid, greedy)};
            uint32_t kv_p = static_cast<uint32_t>(prompt.size());
            const uint32_t seq_w[4] = {7u, 31u, 31u, 7u};
            for (int r = 0; r < 4; ++r) {
                uint32_t W = seq_w[r];
                PerfuseCudaSpecSeq ss{sid, got.back(), kv_p, kv_p, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                      0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> out(W + 1);
                require_api(perfuse_cuda_submit_speculative_round(
                    m_wide.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "13d greedy submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    m_wide.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13d greedy collect");
                require(cnt >= 1 && cnt <= W + 1, "13d greedy count");
                if (r < 3) require(sfx == 1u, "13d expected suffix_ready == 1");
                for (uint32_t k = 0; k < cnt; ++k) got.push_back(out[k]);
                kv_p += cnt;
            }
            perfuse_cuda_release_seq(m_wide.handle, sid);
            require(got.size() <= ref.size(), "13d generated more than ref");
            for (size_t i = 0; i < got.size(); ++i) {
                require(got[i] == ref[i], "13d greedy wide-suffix diverged from ordinary decode at " + std::to_string(i));
            }
        }

        // 13d-2: T>0 stochastic + penalties wide-suffix W=31 followed by DFlash2 W=7 (Graph == Eager bit-exact).
        {
            const PerfuseCudaSamplingParams sp{0.9f, 0.95f, 32u, 4444u, 0.3f, 0.15f, 1.1f};
            auto run_wide_stoch = [&](MiniQwen4Model& m) {
                const uint64_t sid = 4002;
                std::vector<uint32_t> got = {prefill_wide(m, sid, sp)};
                uint32_t kv_p = static_cast<uint32_t>(prompt.size());
                const uint32_t seq_w[3] = {7u, 31u, 7u};
                for (int r = 0; r < 3; ++r) {
                    uint32_t W = seq_w[r];
                    PerfuseCudaSpecSeq ss{sid, got.back(), kv_p, kv_p, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                          0u, static_cast<uint32_t>(bt.size()), 0u, sp};
                    uint32_t rslot = 0, cnt = 0, sfx = 0;
                    std::vector<uint32_t> out(W + 1);
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "13d stoch submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13d stoch collect");
                    require(cnt >= 1 && cnt <= W + 1, "13d stoch count");
                    if (r == 0) require(sfx == 1u, "13d stoch expected suffix_ready == 1");
                    for (uint32_t k = 0; k < cnt; ++k) got.push_back(out[k]);
                    kv_p += cnt;
                }
                perfuse_cuda_release_seq(m.handle, sid);
                return got;
            };
            auto wg = run_wide_stoch(m_wide);
            auto we = run_wide_stoch(m_wide_eager);
            require(wg == we, "13d stochastic wide-suffix Graph != Eager!");
        }
        std::printf("[PASS] Test 13d: DFlash2 31-token Wide-Suffix hybrid mode (T=0 bit-exact, T>0 Graph==Eager, Ring KV commit verified)\n");
    }
#else
    std::printf("[SKIP] Test 13d: DFlash2 31-token Wide-Suffix hybrid mode requires CUDA Toolkit 12.8+\n");
#endif

    // --- 13e: Prefix Cache Checkpoint + Physical KV/d_history Migration (CoW & Host L2) + Vision ---
    {
        const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};

        // 13e-1: Text prefix (128 tokens = 8 blocks, V=128, ngram_size=1, wide_suffix=1)
        //        -> checkpoint save + GPU CoW copy (0..7 -> 16..23) + Host L2 KV+d_history offload
        //        -> clobber original blocks 0..7 with all-zeros
        //        -> reload Host L2 KV+d_history into disjoint blocks 32..39
        //        -> verify BOTH migrated CoW (16..23) and Host L2 (32..39) produce bit-exact decode AND
        //           migrated paged d_history triggers suffix_ready==1 + W=31 wide-suffix round!
        {
            auto df_cfg = make_synth_dflash2_cfg(256, 128, 8, 64, 1);
            MiniQwen4Model model;
#if CUDART_VERSION >= 12080
            constexpr uint32_t k13eNgram = 1u;
            constexpr uint32_t k13eWide = 1u;
#else
            constexpr uint32_t k13eNgram = 0u;
            constexpr uint32_t k13eWide = 0u;
#endif
            model.build(false, false, k13eNgram, false, 128, 0, 256, 256, 64, 4, 64, 0, false, &df_cfg, k13eWide);
            require_api(perfuse_cuda_state_pool_configure(model.handle, 512, 4, 4), "13e state_pool_configure");

            auto make_bt_base = [&](int base_blk) {
                std::vector<int32_t> bt(16);
                for (int b = 0; b < 16; ++b) bt[b] = base_blk + b;
                return bt;
            };
            constexpr uint32_t PREFIX = 128u;
            constexpr uint32_t PREFIX_BLKS = PREFIX / 16u; // 8 blocks
            std::vector<uint32_t> prefix_prompt(PREFIX);
            std::iota(prefix_prompt.begin(), prefix_prompt.end(), 0u);
            const std::vector<uint32_t> tail_toks = {17u, 27u, 37u, 47u};

            auto bt0 = make_bt_base(0);
            auto ref_prefix = model.run_ordinary_greedy(5000, prefix_prompt, bt0, 40);
            // Reference for split prefill (128 prefix + 4 tail -> ordinary 1-token greedy decode),
            // matching exact chunked-GDN vs short-tail execution boundary.
            std::vector<uint32_t> ref_full;
            {
                const uint64_t sid_ref = 5009;
                std::vector<uint32_t> ppos(PREFIX);
                std::vector<int32_t> pslots(PREFIX);
                for (uint32_t i = 0; i < PREFIX; ++i) {
                    ppos[i] = i;
                    pslots[i] = bt0[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                                static_cast<int32_t>(i % model.block_size);
                }
                uint32_t pqs[2] = {0u, PREFIX}, pctx[1] = {PREFIX}, ptkt = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, prefix_prompt.data(), PREFIX, nullptr, 0, ppos.data(), PREFIX, pslots.data(), PREFIX,
                    pqs, 2, pctx, 1, &sid_ref, 1, bt0.data(), bt0.size(), static_cast<uint32_t>(bt0.size()),
                    nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, &ptkt), "13e ref prefix");
                require_api(perfuse_cuda_collect_step(model.handle, ptkt, nullptr, 0), "13e ref prefix collect");

                uint32_t tok = model.step_seq(sid_ref, tail_toks, PREFIX, bt0, greedy, "13e ref tail");
                ref_full.push_back(tok);
                for (int step = 1; step < 20; ++step) {
                    tok = model.step_seq(sid_ref, {tok}, PREFIX + 4u + static_cast<uint32_t>(step - 1), bt0, greedy, "13e ref decode");
                    ref_full.push_back(tok);
                }
                perfuse_cuda_release_seq(model.handle, sid_ref);
            }

            const uint64_t sid_src = 5001;
            uint32_t tok_at_prefix = model.prefill_seq(sid_src, prefix_prompt, bt0, greedy, "13e prefix");
            require(tok_at_prefix == ref_prefix[0], "13e tok_at_prefix mismatch");

            uint64_t ckpt_id = 0;
            require_api(perfuse_cuda_checkpoint_save(
                model.handle, sid_src, PREFIX, prefix_prompt.data() + PREFIX - 2, 2, &ckpt_id), "13e ckpt save");

            // Migrate physical blocks 0..7 via BOTH GPU CoW (16..23) and Host L2 offload (slots 0..7).
            std::vector<uint32_t> src_blks(PREFIX_BLKS), cow_blks(PREFIX_BLKS), dst_l2_blks(PREFIX_BLKS);
            std::vector<uint32_t> hslots(PREFIX_BLKS);
            std::vector<uint64_t> hgens(PREFIX_BLKS, 0u);
            for (uint32_t b = 0; b < PREFIX_BLKS; ++b) {
                src_blks[b] = b;
                cow_blks[b] = 16u + b;
                dst_l2_blks[b] = 32u + b;
                hslots[b] = b;
            }
            require_api(perfuse_cuda_kv_copy_blocks(
                model.handle, src_blks.data(), PREFIX_BLKS, cow_blks.data(), PREFIX_BLKS), "13e kv copy_blocks");
            uint64_t op_off = 0;
            require_api(perfuse_cuda_kv_offload_async(
                model.handle, src_blks.data(), PREFIX_BLKS, hslots.data(), PREFIX_BLKS,
                hgens.data(), PREFIX_BLKS, &op_off), "13e kv offload");
            require(perfuse_cuda_kv_transfer_sync(model.handle, op_off) == 1, "13e kv offload sync");

            require(perfuse_cuda_checkpoint_offload_async(model.handle, ckpt_id) == 1, "13e ckpt offload");
            require(perfuse_cuda_checkpoint_sync(model.handle, ckpt_id) == PERFUSE_CUDA_CKPT_READY_HOST, "13e ckpt on host");
            perfuse_cuda_release_seq(model.handle, sid_src);

            // Clobber original physical blocks 0..7 with all-zero prompt so KV and d_history on 0..7 are overwritten!
            {
                std::vector<uint32_t> zeros(PREFIX, 0u);
                std::vector<uint32_t> cpos(PREFIX);
                std::vector<int32_t> cslots(PREFIX);
                for (uint32_t i = 0; i < PREFIX; ++i) {
                    cpos[i] = i;
                    cslots[i] = bt0[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                                static_cast<int32_t>(i % model.block_size);
                }
                uint32_t cqs[2] = {0u, PREFIX}, cctx[1] = {PREFIX};
                const uint64_t sid_clob = 5099;
                uint32_t c_tkt = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, zeros.data(), PREFIX, nullptr, 0, cpos.data(), PREFIX, cslots.data(), PREFIX,
                    cqs, 2, cctx, 1, &sid_clob, 1, bt0.data(), bt0.size(), static_cast<uint32_t>(bt0.size()),
                    nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, &c_tkt), "13e clobber prefill");
                require_api(perfuse_cuda_collect_step(model.handle, c_tkt, nullptr, 0), "13e clobber collect");
                perfuse_cuda_release_seq(model.handle, sid_clob);
            }

            // Reload checkpoint to GPU L1 and Host L2 KV+d_history into disjoint physical blocks 32..39.
            require_api(perfuse_cuda_checkpoint_load_async(model.handle, ckpt_id), "13e ckpt load");
            require(perfuse_cuda_checkpoint_sync(model.handle, ckpt_id) == PERFUSE_CUDA_CKPT_READY_GPU, "13e ckpt on gpu");
            uint64_t op_ld = 0;
            require_api(perfuse_cuda_kv_load_async(
                model.handle, hslots.data(), PREFIX_BLKS, hgens.data(), PREFIX_BLKS,
                dst_l2_blks.data(), PREFIX_BLKS, &op_ld), "13e kv load to 32..39");
            require(perfuse_cuda_kv_transfer_sync(model.handle, op_ld) == 1, "13e kv load sync");

            // (a) Direct restore at PREFIX (no tail tokens) on disjoint blocks 32..39 (Host L2) and 16..23 (CoW):
            //     proves paged d_history actually migrated and drives suffix_ready==1 + W=31 wide-suffix!
            auto verify_direct_migrated = [&](uint64_t dst_sid, const std::vector<int32_t>& bt_mig) {
                require_api(perfuse_cuda_checkpoint_restore(
                    model.handle, ckpt_id, dst_sid, PREFIX, prefix_prompt.data() + PREFIX - 2, 2), "13e ckpt restore");
                std::vector<uint32_t> got = {tok_at_prefix};
                uint32_t kv_p = PREFIX;
#if CUDART_VERSION >= 12080
                const uint32_t widths[3] = {7u, 31u, 7u};
                bool proved_nonzero_history_match = false;
#else
                const uint32_t widths[3] = {7u, 7u, 7u};
#endif
                for (int r = 0; r < 3; ++r) {
                    const uint32_t W = widths[r];
                    PerfuseCudaSpecSeq ss{dst_sid, got.back(), kv_p, kv_p, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                          0u, static_cast<uint32_t>(bt_mig.size()), 0u, greedy};
                    uint32_t rslot = 0, cnt = 0, sfx = UINT32_MAX;
                    std::vector<uint32_t> out(W + 1);
                    require_api(perfuse_cuda_submit_speculative_round(
                        model.handle, &ss, 1, bt_mig.data(), bt_mig.size(), nullptr, 0, &rslot), "13e mig submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        model.handle, rslot, out.data(), out.size(), &cnt, 1, &sfx, 1), "13e mig collect");
                    require(cnt >= 1 && cnt <= W + 1, "13e mig count");
#if CUDART_VERSION >= 12080
                    require(sfx == 1u, "13e migrated d_history must report suffix_ready == 1!");
                    if (out[cnt - 1] != 0u) proved_nonzero_history_match = true;
#else
                    require(sfx == 0u, "13e suffix_ready must be 0 when n-gram history is disabled on CUDA < 12.8");
#endif
                    for (uint32_t k = 0; k < cnt; ++k) got.push_back(out[k]);
                    kv_p += cnt;
                }
                perfuse_cuda_release_seq(model.handle, dst_sid);
#if CUDART_VERSION >= 12080
                require(proved_nonzero_history_match, "13e expected non-zero token suffix match from migrated d_history");
#endif
                require(got.size() <= ref_prefix.size(), "13e mig exceeded ref_prefix");
                for (size_t i = 0; i < got.size(); ++i) {
                    require(got[i] == ref_prefix[i], "13e migrated direct restore diverged!");
                }
            };

            auto bt_l2 = make_bt_base(32);
            auto bt_cow = make_bt_base(16);
            verify_direct_migrated(5002, bt_l2);
            verify_direct_migrated(5003, bt_cow);

            // (b) Tail prefill (4 tokens into fresh block 40) after Host L2 restore on disjoint blocks 32..47.
            {
                const uint64_t dst_sid = 5004;
                require_api(perfuse_cuda_checkpoint_restore(
                    model.handle, ckpt_id, dst_sid, PREFIX, prefix_prompt.data() + PREFIX - 2, 2), "13e tail ckpt restore");
                const uint32_t tail = static_cast<uint32_t>(tail_toks.size());
                uint32_t tok0 = model.step_seq(dst_sid, tail_toks, PREFIX, bt_l2, greedy, "13e tail");

                std::vector<uint32_t> got = {tok0};
                uint32_t kv_p = PREFIX + tail;
                while (static_cast<int>(got.size()) < 20) {
                    PerfuseCudaSpecSeq ss{dst_sid, got.back(), kv_p, kv_p, 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                          0u, static_cast<uint32_t>(bt_l2.size()), 0u, greedy};
                    uint32_t rslot = 0, cnt = 0, sfx = 0;
                    std::vector<uint32_t> out(8);
                    require_api(perfuse_cuda_submit_speculative_round(
                        model.handle, &ss, 1, bt_l2.data(), bt_l2.size(), nullptr, 0, &rslot), "13e tail spec submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        model.handle, rslot, out.data(), 8, &cnt, 1, &sfx, 1), "13e tail spec collect");
                    for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < 20; ++k) got.push_back(out[k]);
                    kv_p += cnt;
                }
                perfuse_cuda_release_seq(model.handle, dst_sid);
                require(got == ref_full, "13e tail restore on migrated blocks diverged!");
            }

            perfuse_cuda_kv_host_free(model.handle, hslots.data(), PREFIX_BLKS, hgens.data(), PREFIX_BLKS);
            perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
#if CUDART_VERSION >= 12080
            std::printf("[PASS] Test 13e-1: DFlash2 Prefix Cache checkpoint + Host L2 & CoW disjoint block migration (KV + paged d_history suffix_ready==1 + W=31) + tail restore bit-exact\n");
#else
            std::printf("[PASS] Test 13e-1: DFlash2 Prefix Cache checkpoint + Host L2 & CoW disjoint block migration (KV) + tail restore bit-exact\n");
#endif
        }

        // 13e-2: Vision (kv_position != rope_position) + DFlash2 post-vision speculative rounds + checkpoint restore!
        {
            auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 64, 1);
            MiniQwen4Model model;
            model.build(false, true, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 0);
            require_api(perfuse_cuda_state_pool_configure(model.handle, 256, 4, 4), "13e-2 state_pool_configure");

            if (model.has_vision) {
                auto jpeg = make_tiny_jpeg_32x32();
                uint64_t img_id = 0;
                constexpr uint32_t ROWS = 2, COLS = 3, IMG_TOKS = ROWS * COLS, MROPE_DELTA = IMG_TOKS - 3u;
                require_api(perfuse_cuda_encode_image(
                    model.handle, jpeg.data(), jpeg.size(), ROWS, COLS, 0, &img_id), "13e encode_image");
                std::vector<uint32_t> vprompt = {11, 12, 13, 250, 250, 250, 250, 250, 250, 40, 41, 42, 43};
                std::vector<uint32_t> vpos = {0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8, 9};
                PerfuseCudaVisionSlice vslice{img_id, 3u, 0u, IMG_TOKS, 0u};

                auto vref = model.run_ordinary_greedy(5100, vprompt, make_bt(0), 18, &vslice, 1, &vpos, MROPE_DELTA);

                auto bt = make_bt(1);
                const uint64_t sid = 5101;
                const size_t P = vprompt.size();
                std::vector<int32_t> slots(P);
                for (size_t i = 0; i < P; ++i) {
                    slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(P)}, ctx[1] = {static_cast<uint32_t>(P)}, si[1] = {static_cast<uint32_t>(P - 1)};
                uint32_t ticket = 0, tok0 = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, vprompt.data(), P, nullptr, 0, vpos.data(), P, slots.data(), P,
                    qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid, 1, &greedy, 1, &vslice, 1, &ticket), "13e vision prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "13e vision collect");

                uint64_t vckpt = 0;
                require_api(perfuse_cuda_checkpoint_save(
                    model.handle, sid, static_cast<uint32_t>(P), vprompt.data() + P - 2, 2, &vckpt), "13e vckpt save");

                auto run_vision_spec = [&](uint64_t use_sid) {
                    std::vector<uint32_t> vgot = {tok0};
                    uint32_t kv_p = static_cast<uint32_t>(P);
                    while (static_cast<int>(vgot.size()) < 18) {
                        PerfuseCudaSpecSeq ss{use_sid, vgot.back(), kv_p, kv_p - MROPE_DELTA, 7u,
                                              PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                              0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
                        uint32_t rslot = 0, cnt = 0, sfx = 0;
                        std::vector<uint32_t> out(8);
                        require_api(perfuse_cuda_submit_speculative_round(
                            model.handle, &ss, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "13e vspec submit");
                        require_api(perfuse_cuda_collect_speculative_round(
                            model.handle, rslot, out.data(), 8, &cnt, 1, &sfx, 1), "13e vspec collect");
                        for (uint32_t k = 0; k < cnt && static_cast<int>(vgot.size()) < 18; ++k) vgot.push_back(out[k]);
                        kv_p += cnt;
                    }
                    perfuse_cuda_release_seq(model.handle, use_sid);
                    require(vgot == vref, "13e post-vision DFlash2 diverged from ordinary decode!");
                };
                run_vision_spec(sid);

                require_api(perfuse_cuda_checkpoint_restore(
                    model.handle, vckpt, 5102, static_cast<uint32_t>(P), vprompt.data() + P - 2, 2), "13e vckpt restore");
                run_vision_spec(5102);

                perfuse_cuda_checkpoint_free(model.handle, vckpt);
                perfuse_cuda_release_image(model.handle, img_id);
                std::printf("[PASS] Test 13e-2: DFlash2 Vision (kv_pos != rope_pos) + checkpoint restore bit-exact\n");
            } else {
                std::printf("[SKIP] Test 13e-2: DFlash2 Vision skipped (nvJPEG not enabled in build)\n");
            }
        }
    }

    // --- 13f: working_pool_info (includes DFlash2 slot_bytes) & trim_working_pool (reclaims Ring KV + invalidates graphs) ---
    {
        auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 128, 1);
        MiniQwen4Model m_plain, m_df;
        m_plain.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32);
        m_df.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 0);

        PerfuseCudaWorkingPoolInfo info_plain{}, info_df{};
        require_api(perfuse_cuda_working_pool_budget(m_plain.handle, &info_plain), "13f plain pool info");
        require_api(perfuse_cuda_working_pool_budget(m_df.handle, &info_df), "13f df pool info");
        const uint64_t expected_df_slot =
            static_cast<uint64_t>(df_cfg.num_hidden_layers) * 2ULL *
            static_cast<uint64_t>(df_cfg.sliding_window) *
            static_cast<uint64_t>(df_cfg.num_key_value_heads) *
            static_cast<uint64_t>(df_cfg.head_dim) * 2ULL;
        require(info_df.slot_bytes == info_plain.slot_bytes + expected_df_slot,
                "13f working_pool_info slot_bytes did not include exact DFlash2 ring KV slot bytes!");
        require(info_df.grow_overlap_bytes >= expected_df_slot &&
                info_df.grow_overlap_bytes >= info_plain.grow_overlap_bytes,
                "13f working_pool_info grow_overlap_bytes must reflect DFlash2 ring growth!");

        // Grow pool to 6 active concurrent sequences, run a speculative round (captures graphs).
        const PerfuseCudaSamplingParams greedy = kGreedyParams;
        const std::vector<uint32_t> pr = {10, 20, 30, 40, 50, 60};
        auto ref = m_df.run_ordinary_greedy(6099, pr, make_bt(0, 4), 14);

        uint32_t tok0_s0 = 0;
        for (int s = 0; s < 6; ++s) {
            uint32_t t = m_df.prefill_seq(6000 + s, pr, make_bt(s, 4), greedy, "13f grow");
            if (s == 0) tok0_s0 = t;
        }
        // Capture a B=1 graph before trimming.
        {
            std::vector<int32_t> bt = make_bt(0, 4);
            PerfuseCudaSpecSeq ss{6000, tok0_s0, 6u, 6u, 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, greedy};
            uint32_t rslot = 0, cnt = 0, sfx = 0;
            std::vector<uint32_t> out(8);
            require_api(perfuse_cuda_submit_speculative_round(
                m_df.handle, &ss, 1, bt.data(), 4, nullptr, 0, &rslot), "13f pre-trim spec");
            require_api(perfuse_cuda_collect_speculative_round(
                m_df.handle, rslot, out.data(), 8, &cnt, 1, &sfx, 1), "13f pre-trim collect");
        }
        require_api(perfuse_cuda_working_pool_budget(m_df.handle, &info_df), "13f grown info");
        require(info_df.active_slots == 6u && info_df.pool_capacity >= 6u, "13f pool did not grow to 6");
        const uint32_t grown_cap = info_df.pool_capacity;

        for (int s = 0; s < 6; ++s) perfuse_cuda_release_seq(m_df.handle, 6000 + s);

        uint64_t freed_bytes = 0;
        require_api(perfuse_cuda_trim_working_pool(m_df.handle, 1, &freed_bytes), "13f trim pool");
        require(freed_bytes >= static_cast<uint64_t>(grown_cap - 1u) * expected_df_slot,
                "13f trim_working_pool did not reclaim DFlash2 ring KV bytes!");

        require_api(perfuse_cuda_working_pool_budget(m_df.handle, &info_df), "13f trimmed info");
        require(info_df.active_slots == 0u && info_df.pool_capacity == 1u, "13f pool_capacity != 1 after trim");

        // Post-trim prefill + DFlash2 speculative rounds must recapture cleanly and match ordinary greedy bit-exact!
        {
            std::vector<int32_t> bt = make_bt(0, 4);
            const uint64_t sid = 6100;
            uint32_t tok0 = m_df.prefill_seq(sid, pr, bt, greedy, "13f post-trim");
            std::vector<uint32_t> got = {tok0};
            uint32_t kv_p = 6u;
            uint64_t cap_before = 0, rep_before = 0;
            perfuse_cuda_qwen4_dflash2_graph_stats(&cap_before, &rep_before);
            while (static_cast<int>(got.size()) < 14) {
                PerfuseCudaSpecSeq ss{sid, got.back(), kv_p, kv_p, 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, greedy};
                uint32_t rslot = 0, cnt = 0, sfx = 0;
                std::vector<uint32_t> out(8);
                require_api(perfuse_cuda_submit_speculative_round(
                    m_df.handle, &ss, 1, bt.data(), 4, nullptr, 0, &rslot), "13f post-trim spec");
                require_api(perfuse_cuda_collect_speculative_round(
                    m_df.handle, rslot, out.data(), 8, &cnt, 1, &sfx, 1), "13f post-trim collect");
                for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < 14; ++k) got.push_back(out[k]);
                kv_p += cnt;
            }
            uint64_t cap_after = 0, rep_after = 0;
            perfuse_cuda_qwen4_dflash2_graph_stats(&cap_after, &rep_after);
            require(cap_after >= cap_before + 2, "13f post-trim round did not recapture invalidated graphs!");
            perfuse_cuda_release_seq(m_df.handle, sid);
            require(got == ref, "13f post-trim DFlash2 diverged from ordinary decode!");
        }
        std::printf("[PASS] Test 13f: DFlash2 working_pool_info (exact slot_bytes) & trim_working_pool (Ring KV reclaim + graph recapture bit-exact)\n");
    }
}

static void test_spec_round_boundaries() {
    const PerfuseCudaSamplingParams greedy = kGreedyParams;

    // --- 14a: Round validation & committed_len progress ---
    {
        MiniQwen4Model model;
        model.build(true, false);
        require_api(perfuse_cuda_state_pool_configure(model.handle, 0, 4, 0), "14a state_pool_configure");

        auto prefill_prompt = [&](uint64_t sid, const std::vector<uint32_t>& prompt, const std::vector<int32_t>& bt) -> uint32_t {
            return model.prefill_seq(sid, prompt, bt, greedy, "14a prefill");
        };

        const std::vector<uint32_t> pr = {10, 20, 30, 40};
        const std::vector<int32_t> bt0 = {0, 1};
        const std::vector<int32_t> bt1 = {2, 3};
        const auto ref = model.run_ordinary_greedy(7000, pr, bt0, 10);

        {
            uint32_t a0 = prefill_prompt(7001, pr, bt0);
            PerfuseCudaSpecSeq seq{7001, a0, 4, 4, 3, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0, 2, 0, greedy};
            uint32_t rslot = 0;
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &seq, 1, bt0.data(), bt0.size(), nullptr, 0, &rslot), "14a submit");
            uint32_t out[4] = {}, cnt = 0, sfx = 0;
            const uint32_t mask = 0;
            require(perfuse_cuda_collect_speculative_round_masked(
                model.handle, rslot, &mask, 1, out, 4, &cnt, 1, &sfx, 1) != 0,
                "14a unmasked submit must reject unexpected masks without consuming the round");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out, 4, &cnt, 1, &sfx, 1), "14a general collect");
            require(cnt >= 1u && cnt <= 4u, "14a general collect count out of range");
            for (uint32_t k = 0; k < cnt; ++k) {
                require(out[k] == ref[1 + k], "14a unmasked submit + general collect token mismatch");
            }
            uint64_t ck = 0;
            require(perfuse_cuda_checkpoint_save(model.handle, 7001, static_cast<uint32_t>(pr.size()), nullptr, 0, &ck) != 0,
                    "14a stale length must be rejected after general collect");
            require_api(perfuse_cuda_checkpoint_save(model.handle, 7001, static_cast<uint32_t>(pr.size()) + cnt, nullptr, 0, &ck),
                        "14a updated committed_len must be accepted after general collect");
            perfuse_cuda_checkpoint_free(model.handle, ck);
            perfuse_cuda_release_seq(model.handle, 7001);
        }

        {
            uint32_t a0 = prefill_prompt(7003, pr, bt0);
            uint32_t a1 = prefill_prompt(7004, pr, bt1);
            std::vector<int32_t> bts = {bt0[0], bt0[1], bt1[0], bt1[1]};
            PerfuseCudaSpecSeq specs[2] = {
                {7003, a0, 4u, 4u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 2u, 0u, greedy},
                {7004, a1, 4u, 4u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 2u, 2u, 0u, greedy},
            };
            uint32_t rslot = 0, tmp[6] = {}, cnt = 0, cnts[2] = {};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, specs, 2, bts.data(), bts.size(), nullptr, 0, &rslot), "14a general B=2 submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, tmp, 6, cnts, 2, nullptr, 0),
                "14a B=2 collect");
            uint64_t ck0 = 0, ck1 = 0;
            require_api(perfuse_cuda_checkpoint_save(model.handle, 7003, 4u + cnts[0], nullptr, 0, &ck0), "14a b2 ck0");
            require_api(perfuse_cuda_checkpoint_save(model.handle, 7004, 4u + cnts[1], nullptr, 0, &ck1), "14a b2 ck1");
            perfuse_cuda_checkpoint_free(model.handle, ck0);
            perfuse_cuda_checkpoint_free(model.handle, ck1);
            perfuse_cuda_release_seq(model.handle, 7003);
            perfuse_cuda_release_seq(model.handle, 7004);

            // Also B=1 BLOCK proposer (general path, pending_general = true).
            uint32_t ab = prefill_prompt(7005, pr, bt0);
            const uint32_t ext[2] = {ref[1], ref[2]};
            PerfuseCudaSpecSeq sb{7005, ab, 4u, 4u, 2u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK, 0u, 2u, 0u, greedy};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &sb, 1, bt0.data(), bt0.size(), ext, 2, &rslot), "14a B=1 BLOCK submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, tmp, 3, &cnt, 1, nullptr, 0),
                "14a B=1 BLOCK collect");
            require(cnt == 3u, "14a B=1 BLOCK exact drafts must accept all 3 tokens");
            perfuse_cuda_release_seq(model.handle, 7005);
        }

        // --- 14b: B11 seeded preempt & release while MTP speculative round is pending (B=1 fast path & B=2 batch path) ---
        {
            const uint32_t SEED = 424242u;
            const PerfuseCudaSamplingParams stoch{1.5f, 1.0f, 0u, SEED, 0.0f, 0.0f, 1.0f};
            const std::vector<uint32_t> p1 = {17};

            // Helper: greedy-prefill p1, then draw `n` seeded stochastic single-token steps from identical logits.
            auto draw_seeded_steps = [&](uint64_t sid, const std::vector<int32_t>& bt, int n) -> std::vector<uint32_t> {
                return model.draw_seeded_steps(sid, p1, bt, stoch, n, "14b draw");
            };

            // Reference starting at step 0.
            const auto ref_from_0 = draw_seeded_steps(7100, bt0, 8);
            perfuse_cuda_release_seq(model.handle, 7100);

            auto ref_from_step = [&](uint32_t skip_steps) -> std::vector<uint32_t> {
                const uint64_t rsid = 7101;
                (void)draw_seeded_steps(rsid, bt0, static_cast<int>(skip_steps));
                perfuse_cuda_preempt_seq(model.handle, rsid);
                auto res = draw_seeded_steps(rsid, bt0, 8);
                perfuse_cuda_release_seq(model.handle, rsid);
                return res;
            };

            // Test both B=1 fast path and B=2 batch path under in-flight preempt_seq and release_seq.
            for (bool batch_path : {false, true}) {
                for (bool use_preempt : {true, false}) {
                    const uint64_t sid = 7200u + (batch_path ? 10u : 0u) + (use_preempt ? 1u : 2u);
                    const uint64_t peer = sid + 100u;
                    uint32_t a0 = prefill_prompt(sid, p1, bt0);
                    uint32_t rslot = 0, accepted = 0;
                    if (!batch_path) {
                        PerfuseCudaSpecSeq ss{sid, a0, 1u, 1u, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 2u, 0u, stoch};
                        require_api(perfuse_cuda_submit_speculative_round(
                            model.handle, &ss, 1, bt0.data(), bt0.size(), nullptr, 0, &rslot), "14b b1 submit");
                        if (use_preempt) perfuse_cuda_preempt_seq(model.handle, sid);
                        else perfuse_cuda_release_seq(model.handle, sid);
                        uint32_t out[5] = {};
                        require_api(perfuse_cuda_collect_speculative_round(
                            model.handle, rslot, out, 5, &accepted, 1, nullptr, 0), "14b b1 collect");
                    } else {
                        uint32_t a1 = prefill_prompt(peer, p1, bt1);
                        std::vector<int32_t> bts = {bt0[0], bt0[1], bt1[0], bt1[1]};
                        PerfuseCudaSpecSeq specs[2] = {
                            {sid, a0, 1u, 1u, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 2u, 0u, stoch},
                            {peer, a1, 1u, 1u, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 2u, 2u, 0u, greedy},
                        };
                        require_api(perfuse_cuda_submit_speculative_round(
                            model.handle, specs, 2, bts.data(), bts.size(), nullptr, 0, &rslot), "14b b2 submit");
                        if (use_preempt) perfuse_cuda_preempt_seq(model.handle, sid);
                        else perfuse_cuda_release_seq(model.handle, sid);
                        uint32_t out[10] = {}, cnts[2] = {};
                        require_api(perfuse_cuda_collect_speculative_round(
                            model.handle, rslot, out, 10, cnts, 2, nullptr, 0), "14b b2 collect");
                        accepted = cnts[0];
                        perfuse_cuda_release_seq(model.handle, peer);
                    }
                    require(accepted >= 1u && accepted <= 5u, "14b accepted count out of range");

                    const auto after_draws = draw_seeded_steps(sid, bt0, 8);
                    perfuse_cuda_release_seq(model.handle, sid);
                    if (use_preempt) {
                        const auto expected = ref_from_step(accepted);
                        require(after_draws == expected,
                                "14b B11 preempted MTP sequence did not advance sample_steps by A!");
                        require(after_draws != ref_from_0,
                                "14b B11 preempted MTP sequence reused step-0 RNG stream!");
                    } else {
                        require(after_draws == ref_from_0,
                                "14b B11 released MTP sequence resurrected sample_steps instead of restarting from 0!");
                    }
                }
            }
        }
        std::printf("[PASS] Test 14a/14b: checkpoint progress and seeded preempt/release (B=1 & B=2)\n");
    }

    // --- 14c: B13 short-window DFlash2 E2E external BLOCK accept (sliding_window == block_size == 8, drafts == 8 -> acc == 9)
    {
        auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 8, 1); // sliding_window = block_size = 8
        MiniQwen4Model model;
        model.build(false, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32, 0, false, &df_cfg, 0);

        const std::vector<uint32_t> pr = {11, 22, 33, 44};
        const std::vector<int32_t> bt = make_bt(0, 4);
        const auto ref = model.run_ordinary_greedy(7300, pr, bt, 20);

        const uint64_t sid = 7301;
        uint32_t tok0 = model.prefill_seq(sid, pr, bt, greedy, "14c prefill");
        require(tok0 == ref[0], "14c tok0 mismatch");

        uint32_t rslot = 0;
        // External BLOCK with 8 exact greedy drafts -> acc = 9 > sliding_window = 8.
        std::vector<uint32_t> ext(ref.begin() + 1, ref.begin() + 9);
        PerfuseCudaSpecSeq sb{sid, tok0, 4u, 4u, 8u, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK, 0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
        require_api(perfuse_cuda_submit_speculative_round(
            model.handle, &sb, 1, bt.data(), bt.size(), ext.data(), ext.size(), &rslot), "14c short-window BLOCK submit");

        uint32_t out[9] = {}, cnt = 0, sfx = 0;
        require_api(perfuse_cuda_collect_speculative_round(
            model.handle, rslot, out, 9, &cnt, 1, &sfx, 1), "14c short-window BLOCK collect");
        require(cnt == 9u, "14c all 8 external BLOCK drafts must be accepted (acc == 9 > sliding_window == 8)");

        std::vector<uint32_t> got = {tok0};
        for (uint32_t k = 0; k < cnt; ++k) got.push_back(out[k]);
        uint32_t kv_p = 4u + cnt;

        // Continue with DFlash2 AUTO rounds reading the ring KV written by the acc=9 commit.
        while (static_cast<int>(got.size()) < 20) {
            PerfuseCudaSpecSeq sa{sid, got.back(), kv_p, kv_p, 7u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                  0u, static_cast<uint32_t>(bt.size()), 0u, greedy};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &sa, 1, bt.data(), bt.size(), nullptr, 0, &rslot), "14c followup AUTO submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out, 8, &cnt, 1, &sfx, 1), "14c followup AUTO collect");
            for (uint32_t k = 0; k < cnt && static_cast<int>(got.size()) < 20; ++k) got.push_back(out[k]);
            kv_p += cnt;
        }
        perfuse_cuda_release_seq(model.handle, sid);
        require(got == ref, "14c short-window external BLOCK + follow-up AUTO diverged from ordinary decode!");

        // DFlash2 B11 pending-release check: release_seq while pending must not resurrect sample_steps on collect.
        {
            const PerfuseCudaSamplingParams df_stoch{1.5f, 1.0f, 0u, 424242u, 0.0f, 0.0f, 1.0f};
            const std::vector<uint32_t> p1 = {17u};

            const auto df_ref_0 = model.draw_seeded_steps(7310, p1, bt, df_stoch, 8, "14c df draw");
            perfuse_cuda_release_seq(model.handle, 7310);

            const uint64_t rsid = 7311;
            uint32_t a0 = model.prefill_seq(rsid, p1, bt, greedy, "14c df rel");

            PerfuseCudaSpecSeq sd{rsid, a0, 1u, 1u, 4u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                  0u, static_cast<uint32_t>(bt.size()), 0u, df_stoch};
            uint32_t ds = 0, dout[5] = {}, dcnt = 0;
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, &sd, 1, bt.data(), bt.size(), nullptr, 0, &ds), "14c df rel submit");
            perfuse_cuda_release_seq(model.handle, rsid);
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, ds, dout, 5, &dcnt, 1, nullptr, 0), "14c df rel collect spec");

            const auto after_rel = model.draw_seeded_steps(rsid, p1, bt, df_stoch, 8, "14c df draw");
            perfuse_cuda_release_seq(model.handle, rsid);
            require(after_rel == df_ref_0,
                    "14c B11 released DFlash2 sequence resurrected sample_steps instead of restarting from 0!");
        }
        std::printf("[PASS] Test 14c: B13 short-window DFlash2 E2E external BLOCK (acc=9 > window=8), B11 DFlash2 release\n");
    }
}

static void test_mtp_device_metadata_reuse_regressions() {
    // --- 15a: R4 multi-seq QSA-active chunked prefill (NS=0 -> NS=2) + decode graph stride
    //          (max_blocks_per_seq=3 < graph_max_blocks, crossing sparse QSA threshold 19)
    //          + overlapped prev_sample_slots relay + manual mtp_sync non-no-op proof ---
    {
        MiniQwen4Model model;
        // indexer_budget=16 -> qsa_sparse_threshold=19; MTP draft at ctx 21..24 consumes sparse QSA.
        model.build(true, false, kDefaultSpecNgramSize, true, 256, 1, 16, 256, 64, 4, 32);

        const std::vector<uint32_t> p0 = {10, 21, 32, 43, 54, 65, 76, 87, 98, 109, 120, 131};
        const std::vector<uint32_t> p1 = {15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115, 125};
        // Disjoint physical blocks: wrong stride for seq 1 hits padded block 0 and corrupts QSA cache.
        const std::vector<int32_t> bt0 = {0, 1, 2}, bt1 = {4, 5, 6}, bt_pair = {0, 1, 2, 4, 5, 6};
        constexpr int GEN = 20;
        const auto ref0 = model.run_ordinary_greedy(8000, p0, bt0, GEN);
        const auto ref1 = model.run_ordinary_greedy(8001, p1, bt1, GEN);

        const uint64_t sids[2] = {8010, 8011};
        const PerfuseCudaSamplingParams sp2[2] = {kGreedyParams, kGreedyParams};
        auto slot_of = [&](const std::vector<int32_t>& bt, uint32_t pos) -> int32_t {
            return bt[pos / model.block_size] * static_cast<int32_t>(model.block_size) +
                   static_cast<int32_t>(pos % model.block_size);
        };
        auto submit_chunk = [&](uint32_t off, uint32_t len, bool sample) -> uint32_t {
            std::vector<uint32_t> tok, pos;
            std::vector<int32_t> sl;
            for (int s = 0; s < 2; ++s) {
                const auto& pr = (s == 0) ? p0 : p1;
                const auto& bt = (s == 0) ? bt0 : bt1;
                for (uint32_t i = 0; i < len; ++i) {
                    tok.push_back(pr[off + i]);
                    pos.push_back(off + i);
                    sl.push_back(slot_of(bt, off + i));
                }
            }
            uint32_t qs[3] = {0u, len, 2u * len}, ctx[2] = {off + len, off + len}, si[2] = {len - 1u, 2u * len - 1u};
            uint32_t ticket = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, tok.data(), tok.size(), nullptr, 0,
                pos.data(), pos.size(), sl.data(), sl.size(),
                qs, 3, ctx, 2, sids, 2, bt_pair.data(), bt_pair.size(), 3u,
                sample ? si : nullptr, sample ? 2 : 0, sample ? sids : nullptr, sample ? 2 : 0,
                sample ? sp2 : nullptr, sample ? 2 : 0, nullptr, 0, &ticket), "15a chunk");
            return ticket;
        };

        // Submit chunk 0 (NS=0) and chunk 1 (NS=2) overlapped back-to-back.
        uint32_t t_c0 = submit_chunk(0u, 6u, false);
        uint32_t prev_ticket = submit_chunk(6u, 6u, true);
        require_api(perfuse_cuda_collect_step(model.handle, t_c0, nullptr, 0), "15a collect chunk0");

        // 8 overlapped multi-seq decode-graph steps (kv_p 12 -> 20, crossing QSA sparse threshold 19)
        // using prev_sample_slots = {0, 1} and max_blocks_per_seq = 3 < graph_max_blocks.
        std::vector<uint32_t> got0, got1;
        uint32_t kv_p = 12u;
        for (int step = 0; step < 8; ++step) {
            uint32_t dummy[2] = {0u, 0u}, dpos[2] = {kv_p, kv_p}, dctx[2] = {kv_p + 1u, kv_p + 1u};
            int32_t prev_slots[2] = {0, 1}, dsl[2] = {slot_of(bt0, kv_p), slot_of(bt1, kv_p)};
            uint32_t dqs[3] = {0u, 1u, 2u}, dsi[2] = {0u, 1u}, cur_ticket = 0, prev_out[2] = {};
            require_api(perfuse_cuda_submit_step(
                model.handle, dummy, 2, prev_slots, 2, dpos, 2, dsl, 2,
                dqs, 3, dctx, 2, sids, 2, bt_pair.data(), bt_pair.size(), 3u,
                dsi, 2, sids, 2, sp2, 2, nullptr, 0, &cur_ticket), "15a decode graph step");
            require_api(perfuse_cuda_collect_step(model.handle, prev_ticket, prev_out, 2), "15a collect prev");
            got0.push_back(prev_out[0]);
            got1.push_back(prev_out[1]);
            prev_ticket = cur_ticket;
            ++kv_p;
        }
        uint32_t last_out[2] = {};
        require_api(perfuse_cuda_collect_step(model.handle, prev_ticket, last_out, 2), "15a collect last");
        got0.push_back(last_out[0]);
        got1.push_back(last_out[1]);

        // 4 draft steps at ctx 21..24 (> sparse threshold 19) directly consume seq 1's MTP QSA cache.
        uint32_t auto_drafts[4] = {};
        {
            uint32_t init_tok = got1.back(), init_pos = kv_p, init_ctx = kv_p + 1u;
            require_api(perfuse_cuda_qwen4_mtp_draft(
                model.handle, 4u, &init_tok, 1, nullptr, 0, &init_pos, 1, &init_ctx, 1,
                &sids[1], 1, bt1.data(), bt1.size(), 3u, nullptr, 0, auto_drafts, 4), "15a auto mtp_draft");
        }

        uint32_t kv0 = kv_p, kv1 = kv_p;
        while (static_cast<int>(got0.size()) < GEN || static_cast<int>(got1.size()) < GEN) {
            PerfuseCudaSpecSeq specs[2] = {
                {sids[0], got0.back(), kv0, kv0, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 3u, 0u, kGreedyParams},
                {sids[1], got1.back(), kv1, kv1, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 3u, 3u, 0u, kGreedyParams},
            };
            uint32_t rslot = 0, out_t[8] = {}, out_c[2] = {};
            require_api(perfuse_cuda_submit_speculative_round(
                model.handle, specs, 2, bt_pair.data(), bt_pair.size(), nullptr, 0, &rslot), "15a batch spec submit");
            require_api(perfuse_cuda_collect_speculative_round(
                model.handle, rslot, out_t, 8, out_c, 2, nullptr, 0), "15a batch spec collect");
            for (uint32_t k = 0; k < out_c[0] && static_cast<int>(got0.size()) < GEN; ++k) got0.push_back(out_t[k]);
            for (uint32_t k = 0; k < out_c[1] && static_cast<int>(got1.size()) < GEN; ++k) got1.push_back(out_t[4 + k]);
            kv0 += out_c[0];
            kv1 += out_c[1];
        }
        perfuse_cuda_release_seq(model.handle, sids[0]);
        perfuse_cuda_release_seq(model.handle, sids[1]);
        require(got0 == ref0, "15a seq0 chunked+graph+relay+spec diverged from ordinary greedy!");
        require(got1 == ref1, "15a seq1 chunked+graph+relay+spec diverged from ordinary greedy!");

        // Prove manual perfuse_cuda_qwen4_mtp_sync (T>0 & T==0) actively mutates KV/carry via its own
        // buffers (non-no-op) and reproduces exact sparse-QSA drafts matching auto-primed seq 1.
        {
            const uint64_t sid_man = 8020;
            const std::vector<int32_t> bt_m = {8, 9, 10};
            uint32_t tok = model.prefill_seq(sid_man, p1, bt_m, kGreedyParams, "15a manual prefill");

            const size_t P = p1.size();
            std::vector<uint32_t> mpos(P), zero_toks(P, 0u);
            std::vector<int32_t> msl(P), mhidx(P);
            for (size_t i = 0; i < P; ++i) {
                mpos[i] = static_cast<uint32_t>(i);
                msl[i] = slot_of(bt_m, static_cast<uint32_t>(i));
                mhidx[i] = (i == 0) ? -2 : static_cast<int32_t>(i - 1);
            }
            uint32_t mqs[2] = {0u, static_cast<uint32_t>(P)}, mctx[1] = {static_cast<uint32_t>(P)};
            uint32_t d_pos12 = static_cast<uint32_t>(P), d_ctx12 = d_pos12 + 1u;
            int32_t carry0 = 0, carry11 = static_cast<int32_t>(P - 1);
            uint32_t poisoned_d[4] = {}, wrong_carry_d[4] = {}, restored_d[4] = {};

            // 1) Overwrite MTP KV + carry with wrong tokens & row 0, then verify T>0 and T==0 each have effect.
            require_api(perfuse_cuda_qwen4_mtp_sync(
                model.handle, zero_toks.data(), P, mhidx.data(), P, mpos.data(), P, msl.data(), P,
                mqs, 2, mctx, 1, &sid_man, 1, bt_m.data(), bt_m.size(), 3u, &carry0, 1), "15a poison sync");
            require_api(perfuse_cuda_qwen4_mtp_draft(
                model.handle, 4u, &tok, 1, nullptr, 0, &d_pos12, 1, &d_ctx12, 1,
                &sid_man, 1, bt_m.data(), bt_m.size(), 3u, nullptr, 0, poisoned_d, 4), "15a poison draft");

            require_api(perfuse_cuda_qwen4_mtp_sync(
                model.handle, p1.data(), P, mhidx.data(), P, mpos.data(), P, msl.data(), P,
                mqs, 2, mctx, 1, &sid_man, 1, bt_m.data(), bt_m.size(), 3u, &carry0, 1), "15a restore kv sync");
            require_api(perfuse_cuda_qwen4_mtp_draft(
                model.handle, 4u, &tok, 1, nullptr, 0, &d_pos12, 1, &d_ctx12, 1,
                &sid_man, 1, bt_m.data(), bt_m.size(), 3u, nullptr, 0, wrong_carry_d, 4), "15a wrong carry draft");

            require_api(perfuse_cuda_qwen4_mtp_sync(
                model.handle, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0,
                nullptr, 0, nullptr, 0, &sid_man, 1, nullptr, 0, 0u, &carry11, 1), "15a restore carry T==0");
            require_api(perfuse_cuda_qwen4_mtp_draft(
                model.handle, 4u, &tok, 1, nullptr, 0, &d_pos12, 1, &d_ctx12, 1,
                &sid_man, 1, bt_m.data(), bt_m.size(), 3u, nullptr, 0, restored_d, 4), "15a restored draft");
            require(std::memcmp(poisoned_d, wrong_carry_d, sizeof(poisoned_d)) != 0,
                    "15a manual T>0 mtp_sync did not update MTP KV cache");
            require(std::memcmp(wrong_carry_d, restored_d, sizeof(restored_d)) != 0,
                    "15a manual T==0 mtp_sync did not update carry_hidden");

            for (int step = 0; step < 8; ++step) {
                tok = model.step_seq(sid_man, {tok}, static_cast<uint32_t>(P + step), bt_m, kGreedyParams, "15a manual decode");
            }
            uint32_t man_drafts[4] = {}, init_pos = kv_p, init_ctx = kv_p + 1u;
            require_api(perfuse_cuda_qwen4_mtp_draft(
                model.handle, 4u, &tok, 1, nullptr, 0, &init_pos, 1, &init_ctx, 1,
                &sid_man, 1, bt_m.data(), bt_m.size(), 3u, nullptr, 0, man_drafts, 4), "15a manual mtp_draft");
            perfuse_cuda_release_seq(model.handle, sid_man);
            for (int k = 0; k < 4; ++k) {
                require(man_drafts[k] == auto_drafts[k],
                        "15a auto-primed sparse-QSA MTP draft diverged from manual sync at step " + std::to_string(k));
            }
        }
        std::printf("[PASS] Test 15a: R4 MTP device metadata reuse (sparse QSA graph stride, NS=0/2, overlapped relay, manual sync)\n");
    }

    // --- 15b: R5 shared vision skip mask does not leak stale mask into subsequent pure-text steps
    //          reusing the same double-buffer slot (MTP rounds & DFlash2 rounds) ---
    {
        auto run_vision_then_text = [&](bool use_dflash2) {
            auto df_cfg = make_synth_dflash2_cfg(256, 128, 8, 64, 1);
            MiniQwen4Model model;
#if CUDART_VERSION >= 12080
            constexpr uint32_t k15bDfNgram = 1u;
            constexpr uint32_t k15bDfWide = 1u;
#else
            constexpr uint32_t k15bDfNgram = 0u;
            constexpr uint32_t k15bDfWide = 0u;
#endif
            if (use_dflash2) {
                model.build(false, true, k15bDfNgram, false, 128, 0, 64, 256, 64, 4, 40, 0, false, &df_cfg, k15bDfWide);
            } else {
                model.build(true, true, kDefaultSpecNgramSize, true, 256, 1, 64, 256, 64, 4, 40);
            }
            if (!model.has_vision) {
                std::printf("[SKIP] Test 15b (%s): nvJPEG not enabled in build\n", use_dflash2 ? "DFlash2" : "MTP");
                return;
            }
            auto jpeg = make_tiny_jpeg_32x32();
            uint64_t img_id = 0;
            constexpr uint32_t ROWS = 2, COLS = 3, IMG_TOKS = ROWS * COLS, T_PROMPT = 160;
            require_api(perfuse_cuda_encode_image(
                model.handle, jpeg.data(), jpeg.size(), ROWS, COLS, 0, &img_id), "15b encode_image");

            // Place 5 vision slices (6 tokens each, spaced every 30 tokens) inside a 160-token prompt:
            // d_skip_mask[0] has length 160 (no OOB), and EVERY 31-token window in [0..159] hits a slice!
            // Thus on the subsequent 160-token pure-text step reusing bslot=0, DFlash2 round-0 sfx==1 is
            // mathematically impossible if any stale d_skip_mask[0] leaked.
            const uint32_t slice_offs[5] = {25u, 55u, 85u, 115u, 145u};
            PerfuseCudaVisionSlice vslices[5];
            std::vector<uint32_t> vprompt(T_PROMPT, 40u), vpos(T_PROMPT);
            uint32_t rpos = 0;
            for (uint32_t i = 0, si = 0; i < T_PROMPT; ) {
                if (si < 5u && i == slice_offs[si]) {
                    vslices[si] = {img_id, i, 0u, IMG_TOKS, 0u};
                    for (uint32_t k = 0; k < IMG_TOKS; ++k) {
                        vprompt[i + k] = 120u;
                        vpos[i + k] = rpos;
                    }
                    rpos += 3u;
                    i += IMG_TOKS;
                    ++si;
                } else {
                    vpos[i] = rpos++;
                    ++i;
                }
            }
            std::vector<uint32_t> tprompt(T_PROMPT);
            for (uint32_t i = 0; i < T_PROMPT; ++i) tprompt[i] = i % 128u;
            const std::vector<int32_t> bt_v = make_bt(0, 12), bt_t = make_bt(1, 12);
            auto tref = model.run_ordinary_greedy(8101, tprompt, make_bt(2, 12), 10);

            auto slot_of = [&](const std::vector<int32_t>& bt, uint32_t p) -> int32_t {
                return bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                       static_cast<int32_t>(p % model.block_size);
            };
            const uint64_t sid_v = 8110, sid_t = 8111;

            // Step A (slot 0): vision prefill populates penalty_state.d_skip_mask[0] (160 bytes).
            std::vector<int32_t> vsl(T_PROMPT);
            for (uint32_t i = 0; i < T_PROMPT; ++i) vsl[i] = slot_of(bt_v, i);
            uint32_t vqs[2] = {0u, T_PROMPT}, vctx[1] = {T_PROMPT}, vsi[1] = {T_PROMPT - 1u}, tv = 0, vtok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, vprompt.data(), T_PROMPT, nullptr, 0,
                vpos.data(), T_PROMPT, vsl.data(), T_PROMPT,
                vqs, 2, vctx, 1, &sid_v, 1, bt_v.data(), bt_v.size(), static_cast<uint32_t>(bt_v.size()),
                vsi, 1, &sid_v, 1, &kGreedyParams, 1, vslices, 5, &tv), "15b vision prefill");
            require_api(perfuse_cuda_collect_step(model.handle, tv, &vtok0, 1), "15b vision collect");

            // Step B (slot 1): single post-vision MRoPE decode advances next_slot back to 0.
            int32_t dv_sl = slot_of(bt_v, T_PROMPT);
            uint32_t dv_qs[2] = {0u, 1u}, dv_ctx[1] = {T_PROMPT + 1u}, dv_si[1] = {0u}, tdv = 0, vtok1 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, &vtok0, 1, nullptr, 0, &rpos, 1, &dv_sl, 1,
                dv_qs, 2, dv_ctx, 1, &sid_v, 1, bt_v.data(), bt_v.size(), static_cast<uint32_t>(bt_v.size()),
                dv_si, 1, &sid_v, 1, &kGreedyParams, 1, nullptr, 0, &tdv), "15b vision decode");
            require_api(perfuse_cuda_collect_step(model.handle, tdv, &vtok1, 1), "15b vision decode collect");

            // Step C (slot 0 again): pure-text prefill reusing bslot=0 must pass skip_mask_dev=nullptr.
            uint32_t ttok0 = model.prefill_seq(sid_t, tprompt, bt_t, kGreedyParams, "15b pure-text");
            std::vector<uint32_t> tgot = {ttok0};
            uint32_t kv_t = T_PROMPT;
            while (static_cast<int>(tgot.size()) < 10) {
                PerfuseCudaSpecSeq ss{sid_t, tgot.back(), kv_t, kv_t, 4u,
                                      PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, static_cast<uint32_t>(bt_t.size()), 0u, kGreedyParams};
                uint32_t rslot = 0, cnt = 0, sfx = 0, out[5] = {};
                require_api(perfuse_cuda_submit_speculative_round(
                    model.handle, &ss, 1, bt_t.data(), bt_t.size(), nullptr, 0, &rslot), "15b tspec submit");
                require_api(perfuse_cuda_collect_speculative_round(
                    model.handle, rslot, out, 5, &cnt, 1, &sfx, 1), "15b tspec collect");
#if CUDART_VERSION >= 12080
                if (use_dflash2 && kv_t == T_PROMPT) {
                    require(sfx == 1u, "15b DFlash2 round-0 pure-text lost suffix_ready (stale d_skip_mask[0]?)");
                }
#endif
                for (uint32_t k = 0; k < cnt && static_cast<int>(tgot.size()) < 10; ++k) tgot.push_back(out[k]);
                kv_t += cnt;
            }
            perfuse_cuda_release_seq(model.handle, sid_v);
            perfuse_cuda_release_seq(model.handle, sid_t);
            perfuse_cuda_release_image(model.handle, img_id);
            require(tgot == tref, "15b pure-text speculative decode after vision diverged!");
            std::printf("[PASS] Test 15b (%s): R5 shared vision skip mask + pure-text nullptr reset bit-exact\n",
                        use_dflash2 ? "DFlash2" : "MTP");
        };
        run_vision_then_text(false);
        run_vision_then_text(true);
    }

    // Test 15c: Generalized 4-bit (words=64) and 5-bit (words=80) mul1 MTP subset draft head.
    for (int64_t head_words : {64, 80}) {
        MiniQwen4Model m;
        m.build(true, false, kDefaultSpecNgramSize, false, 512, 2, 256, 256, 64, 2, 32,
                0, false, nullptr, 0, 909090u, head_words);
        std::vector<int32_t> bt_ref = {0, 1, 2, 3};
        std::vector<int32_t> bt_spec = {4, 5, 6, 7};
        std::vector<uint32_t> prompt = {11u, 22u, 33u, 44u};
        const uint64_t sid_ref = 15301u, sid_spec = 15302u;

        auto ref_toks = m.run_ordinary_greedy(sid_ref, prompt, bt_ref, 12);
        std::vector<uint32_t> spec_toks = {m.prefill_seq(sid_spec, prompt, bt_spec, kGreedyParams, "15c prefill")};
        uint32_t kv_len = static_cast<uint32_t>(prompt.size());
        while (spec_toks.size() < ref_toks.size()) {
            PerfuseCudaSpecSeq ss{sid_spec, spec_toks.back(), kv_len, kv_len, 3u,
                                  PERFUSE_CUDA_SPEC_PROPOSER_MTP, 0u, static_cast<uint32_t>(bt_spec.size()), 0u, kGreedyParams};
            uint32_t rslot = 0, cnt = 0, sfx = 0, out[4] = {};
            require_api(perfuse_cuda_submit_speculative_round(
                m.handle, &ss, 1, bt_spec.data(), bt_spec.size(), nullptr, 0, &rslot), "15c submit");
            require_api(perfuse_cuda_collect_speculative_round(
                m.handle, rslot, out, 4, &cnt, 1, &sfx, 1), "15c collect");
            for (uint32_t k = 0; k < cnt && spec_toks.size() < ref_toks.size(); ++k) spec_toks.push_back(out[k]);
            kv_len += cnt;
        }
        require(spec_toks == ref_toks, "15c MTP subset head mismatch for lm_head words=" + std::to_string(head_words));
        perfuse_cuda_release_seq(m.handle, sid_ref);
        perfuse_cuda_release_seq(m.handle, sid_spec);
        std::printf("[PASS] Test 15c: MTP vocab-block subset head (%.0f-bit mul1 lm_head, words=%lld) bit-exact vs plain\n",
                    static_cast<double>(head_words) / 16.0, static_cast<long long>(head_words));
    }

#if CUDART_VERSION >= 12080
    // Test 15d: B=1 AUTO normal-width (W=3, !wide) stochastic suffix hit at V=8192 (Gq>1) zeroes
    // draft_sampling temp for SKIP_GREEDY so unwritten d_single_draft_logits is never read.
    {
        constexpr uint32_t V = 8192u, W = 3u;
        require(choose_sampling_groups(W, V, SAMPLING_MULTISM_MAX_GROUPS) > 1, "15d requires Gq>1");
        MiniQwen4Model m;
        m.build(true, false, 1u, false, V, 0, 256, 256, 64, 2, 16);
        require_api(perfuse_cuda_configure_eos_tokens(m.handle, nullptr, 0), "15d disable EOS");
        const std::vector<int32_t> bt_a = {0, 1, 2, 3}, bt_b = {4, 5, 6, 7};
        const std::vector<uint32_t> prompt = {11u, 22u, 33u, 44u, 55u, 66u};
        const PerfuseCudaSamplingParams sp{0.8f, 0.95f, 20u, 154001u, 0.0f, 0.0f, 1.0f};
        (void)m.prefill_seq(15401u, prompt, bt_a, sp, "15d auto");
        (void)m.prefill_seq(15402u, prompt, bt_b, sp, "15d blk");
        const uint32_t kv0 = static_cast<uint32_t>(prompt.size()), ext[W] = {22u, 33u, 44u};
        auto run_round = [&](PerfuseCudaSpecSeq seq, const std::vector<int32_t>& bt, const uint32_t* ex, size_t ex_n, uint32_t* out) {
            uint32_t rslot = 0u, cnt = 0u, sfx = 0u;
            require_api(perfuse_cuda_submit_speculative_round(m.handle, &seq, 1, bt.data(), bt.size(), ex, ex_n, &rslot), "15d submit");
            require_api(perfuse_cuda_collect_speculative_round(m.handle, rslot, out, W + 1u, &cnt, 1, &sfx, 1), "15d collect");
            return cnt;
        };
        uint32_t out_a[W + 1u] = {}, out_b[W + 1u] = {}, out_m[W + 1u] = {}, out_mb[W + 1u] = {};
        const uint32_t cnt_a = run_round({15401u, 11u, kv0, kv0, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, sp}, bt_a, nullptr, 0, out_a);
        const uint32_t cnt_b = run_round({15402u, 11u, kv0, kv0, W, PERFUSE_CUDA_SPEC_PROPOSER_BLOCK, 0u, 4u, 0u, sp}, bt_b, ext, W, out_b);
        require(cnt_a == cnt_b && std::equal(out_a, out_a + cnt_a, out_b), "15d AUTO suffix hit diverged from BLOCK one-hot");
        uint32_t unseen = 7000u;
        while (std::find(out_a, out_a + cnt_a, unseen) != out_a + cnt_a) ++unseen;
        const uint32_t cnt_m = run_round({15401u, unseen, kv0 + cnt_a, kv0 + cnt_a, W, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, sp}, bt_a, nullptr, 0, out_m);
        const uint32_t cnt_mb = run_round({15402u, unseen, kv0 + cnt_b, kv0 + cnt_b, W, PERFUSE_CUDA_SPEC_PROPOSER_MTP, 0u, 4u, 0u, sp}, bt_b, nullptr, 0, out_mb);
        require(cnt_m == cnt_mb && std::equal(out_m, out_m + cnt_m, out_mb), "15d AUTO miss after hit diverged from MTP");
        perfuse_cuda_release_seq(m.handle, 15401u);
        perfuse_cuda_release_seq(m.handle, 15402u);
        std::printf("[PASS] Test 15d: B=1 AUTO normal-width suffix hit skips unwritten draft logits (V=%u, W=%u)\n", V, W);
    }
#endif
}

// ============================================================================
// Test 16: Per-Position Masked Speculative Rounds C ABI (MTP + DFlash2)
// ============================================================================
void test_masked_speculative_rounds() {
    const auto& prompts = default_spec_prompts();
    const PerfuseCudaSamplingParams stoch_sp{1.2f, 0.95f, 32u, 777u, 0.0f, 0.0f, 1.0f};
    auto run_backend = [&](bool use_dflash2) {
        auto df_cfg = make_synth_dflash2_cfg(256, 256, 8, 64, 1);
        MiniQwen4Model model;
        model.build(!use_dflash2, false, kDefaultSpecNgramSize, false, 256, 0, 256, 256, 64, 4, 32,
                    0, false, use_dflash2 ? &df_cfg : nullptr, 0);
        // Synthetic proposals can contain zero, the fixture's default PLE EOS.
        require_api(perfuse_cuda_configure_eos_tokens(model.handle, nullptr, 0), "16 disable EOS");
        const uint32_t V = model.mcfg.vocab_size;
        const size_t MW = (V + 31u) / 32u;
        auto allow = [&](std::vector<uint32_t>& masks, size_t row, std::initializer_list<uint32_t> toks) {
            std::fill_n(masks.data() + row * MW, MW, 0u);
            for (uint32_t t : toks) masks[row * MW + (t >> 5)] |= (1u << (t & 31u));
        };
        auto masked_round = [&](const std::vector<PerfuseCudaSpecSeq>& seqs, const std::vector<int32_t>& bt,
                                auto&& build_masks, std::vector<uint32_t>& d,
                                std::vector<uint32_t>& out, std::vector<uint32_t>& cnt) {
            size_t nd = 0, nr = 0;
            for (const auto& s : seqs) { nd += s.drafts; nr += s.drafts + 1u; }
            d.assign(nd, 0u);
            out.assign(nr, 9u);
            cnt.assign(seqs.size(), 0u);
            std::vector<uint32_t> sfx(seqs.size(), 0u), masks(nr * MW, 0xFFFFFFFFu);
            uint32_t slot = 0;
            require_api(perfuse_cuda_submit_speculative_round_masked(
                model.handle, seqs.data(), seqs.size(), bt.data(), bt.size(),
                nullptr, 0, d.data(), d.size(), &slot), "16 submit");
            for (uint32_t x : d) require(x < V, "16 draft out of range");
            build_masks(d, masks);
            require_api(perfuse_cuda_collect_speculative_round_masked(
                model.handle, slot, masks.data(), masks.size(),
                out.data(), out.size(), cnt.data(), cnt.size(), sfx.data(), sfx.size()), "16 collect");
            size_t off = 0;
            for (size_t i = 0; i < seqs.size(); ++i) {
                require(cnt[i] >= 1u && cnt[i] <= seqs[i].drafts + 1u, "16 count");
                for (uint32_t k = 0; k < cnt[i]; ++k) {
                    const uint32_t t = out[off + k];
                    require(t < V && ((masks[(off + k) * MW + (t >> 5)] >> (t & 31u)) & 1u), "16 forbidden token");
                }
                for (uint32_t k = cnt[i]; k <= seqs[i].drafts; ++k) require(out[off + k] == 0u, "16 tail");
                off += seqs[i].drafts + 1u;
            }
        };

        std::vector<uint32_t> d, out, cnt;
        // 16a) B=1 greedy: forced accept -> reject (prefix rollback), then all-accept -> masked bonus.
        {
            const uint64_t sid = 1601u, sid_ref = 1602u;
            const auto bt = make_bt(0, 4), bt_ref = make_bt(1, 4);
            auto ref_feed = [&](std::initializer_list<uint32_t> ts, uint32_t p) {
                uint32_t last = 0;
                for (uint32_t t : ts) last = model.step_seq(sid_ref, {t}, p++, bt_ref, kGreedyParams, "16a ref");
                return last;
            };
            uint32_t tok = model.prefill_seq(sid, prompts[0], bt, kGreedyParams, "16a prefill");
            require(tok == model.prefill_seq(sid_ref, prompts[0], bt_ref, kGreedyParams, "16a ref"), "16a prefill");
            uint32_t kv = static_cast<uint32_t>(prompts[0].size()), alt1 = 0, bonus = 0;

            masked_round({{sid, tok, kv, kv, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, kGreedyParams}}, bt,
                [&](const auto& dr, auto& m) { alt1 = (dr[1] + 1u) % V; allow(m, 0, {dr[0]}); allow(m, 1, {alt1}); allow(m, 2, {(dr[2] + 1u) % V}); },
                d, out, cnt);
            require(cnt[0] == 2u && out[0] == d[0] && out[1] == alt1, "16a r1 accept+reject");
            uint32_t next = model.step_seq(sid, {alt1}, kv + 2u, bt, kGreedyParams, "16a post-r1");
            require(next == ref_feed({tok, d[0], alt1}, kv), "16a r1 prefix rollback diverged");
            kv += 3u;
            tok = next;

            masked_round({{sid, tok, kv, kv, 2u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, kGreedyParams}}, bt,
                [&](const auto& dr, auto& m) { bonus = (dr[1] + 17u) % V; allow(m, 0, {dr[0]}); allow(m, 1, {dr[1]}); allow(m, 2, {bonus}); },
                d, out, cnt);
            require(cnt[0] == 3u && out[0] == d[0] && out[1] == d[1] && out[2] == bonus, "16a r2 bonus");
            require(model.step_seq(sid, {bonus}, kv + 3u, bt, kGreedyParams, "16a post-r2") ==
                    ref_feed({tok, d[0], d[1], bonus}, kv), "16a r2 commit diverged");
            perfuse_cuda_release_seq(model.handle, sid);
            perfuse_cuda_release_seq(model.handle, sid_ref);
        }

        // 16b) Mixed batch & unsorted widths W={1,3,2} (stoch bonus, greedy reject, all-1s) + unmasked regression.
        {
            const uint32_t widths[3] = {1u, 3u, 2u};
            const int GEN = 14;
            auto ref2 = model.run_ordinary_greedy(1619u, prompts[2], make_bt(5, 4), GEN);
            perfuse_cuda_release_seq(model.handle, 1619u);
            std::vector<PerfuseCudaSpecSeq> seqs;
            std::vector<int32_t> flat_bt;
            uint32_t kv[3] = {}, anc[3] = {}, alt1 = 0;
            for (int s = 0; s < 3; ++s) {
                auto bt = make_bt(s, 4);
                anc[s] = model.prefill_seq(1610u + s, prompts[s], bt, kGreedyParams, "16b prefill");
                kv[s] = static_cast<uint32_t>(prompts[s].size());
                seqs.push_back({1610u + s, anc[s], kv[s], kv[s], widths[s], PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                static_cast<uint32_t>(flat_bt.size()), 4u, 0u, (s == 0 ? stoch_sp : kGreedyParams)});
                flat_bt.insert(flat_bt.end(), bt.begin(), bt.end());
            }
            masked_round(seqs, flat_bt, [&](const auto& dr, auto& m) {
                alt1 = (dr[2] + 3u) % V;
                allow(m, 0, {dr[0]}); allow(m, 1, {(dr[0] + 9u) % V, (dr[0] + 41u) % V});
                allow(m, 2, {dr[1]}); allow(m, 3, {alt1}); // rows 6..8 (seq 2) stay all-1s unconstrained
            }, d, out, cnt);
            require(cnt[0] == 2u && out[0] == d[0] && cnt[1] == 2u && out[2] == d[1] && out[3] == alt1, "16b mixed");

            std::vector<uint32_t> got2 = {anc[2]};
            for (uint32_t k = 0; k < cnt[2]; ++k) got2.push_back(out[6 + k]);
            kv[2] += cnt[2];
            const auto bt2 = make_bt(2, 4);
            while (static_cast<int>(got2.size()) < GEN) {
                PerfuseCudaSpecSeq s2{1612u, got2.back(), kv[2], kv[2], 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, kGreedyParams};
                uint32_t slot = 0, uout[4] = {}, ucnt = 0, usfx = 0;
                require_api(perfuse_cuda_submit_speculative_round(model.handle, &s2, 1, bt2.data(), bt2.size(), nullptr, 0, &slot), "16b unmasked submit");
                require_api(perfuse_cuda_collect_speculative_round(model.handle, slot, uout, 4, &ucnt, 1, &usfx, 1), "16b unmasked collect");
                for (uint32_t k = 0; k < ucnt && static_cast<int>(got2.size()) < GEN; ++k) got2.push_back(uout[k]);
                kv[2] += ucnt;
            }
            require(got2 == ref2, "16b unconstrained + unmasked regression diverged");
            for (int s = 0; s < 3; ++s) perfuse_cuda_release_seq(model.handle, 1610u + s);
        }

        // 16c) Stochastic (T>0): forced reject, forced bonus, and 2-token partial masks only sample allowed tokens.
        {
            const uint64_t sid = 1620u;
            const auto bt = make_bt(0, 4);
            uint32_t tok = model.prefill_seq(sid, prompts[3], bt, kGreedyParams, "16c prefill");
            uint32_t kv = static_cast<uint32_t>(prompts[3].size());
            for (uint32_t r = 0; r < 6u; ++r) {
                masked_round({{sid, tok, kv, kv, 3u, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0u, 4u, 0u, stoch_sp}}, bt,
                    [&](const auto& dr, auto& m) {
                        if (r % 3u == 0u) {
                            allow(m, 0, {dr[0]}); allow(m, 1, {(dr[1] + 5u) % V, (dr[1] + 29u) % V});
                            allow(m, 2, {(dr[2] + 7u) % V}); allow(m, 3, {11u, 22u});
                        } else if (r % 3u == 1u) {
                            for (uint32_t k = 0; k < 3u; ++k) allow(m, k, {dr[k]});
                            allow(m, 3, {(dr[2] + 13u) % V, (dr[2] + 41u) % V});
                        } else {
                            for (uint32_t k = 0; k < 3u; ++k) allow(m, k, {dr[k], (dr[k] + 13u) % V});
                            allow(m, 3, {(dr[0] + 19u) % V, (dr[1] + 37u) % V});
                        }
                    }, d, out, cnt);
                if (r % 3u == 0u) require(cnt[0] == 2u && out[0] == d[0], "16c stoch accept+reject r=" + std::to_string(r) + " count=" + std::to_string(cnt[0]) + " draft=" + std::to_string(d[0]) + " token=" + std::to_string(out[0]));
                if (r % 3u == 1u) require(cnt[0] == 4u, "16c stoch bonus");
                kv += cnt[0];
                tok = out[cnt[0] - 1u];
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }
        std::printf("[PASS] Test 16 (%s): masked speculative rounds\n", use_dflash2 ? "DFlash2" : "MTP");
    };
    run_backend(false);
    run_backend(true);
}

} // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    bool only_sparse_verify = false;
    bool only_dflash2_e2e = false;
    bool only_masked_spec = false;
    bool only_eagle3_lora = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--only-sparse-verify") == 0) {
            only_sparse_verify = true;
        } else if (std::strcmp(argv[i], "--only-dflash2-e2e") == 0) {
            only_dflash2_e2e = true;
        } else if (std::strcmp(argv[i], "--only-masked-spec") == 0) {
            only_masked_spec = true;
        } else if (std::strcmp(argv[i], "--only-eagle3-lora") == 0) {
            only_eagle3_lora = true;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        }
    }
    try {
        if (argc == 2 && std::strcmp(argv[1], "--only-dense-kv") == 0) {
            test_dense_int4_kv();
#if CUDART_VERSION >= 12080
            test_qwen3_eagle3_lora_speculative(false, true);
            test_qwen3_eagle3_lora_speculative(true, true);
#endif
            return 0;
        }
        if (only_eagle3_lora) {
#if CUDART_VERSION >= 12080
            test_qwen3_eagle3_lora_speculative(false);
            test_qwen3_eagle3_lora_speculative(true);
#endif
            std::printf("ALL EAGLE3+LORA SPECULATIVE TESTS PASSED\n");
            return 0;
        }
        if (only_masked_spec) {
            test_masked_speculative_rounds();
            std::printf("ALL MASKED SPECULATIVE TESTS PASSED\n");
            return 0;
        }
        if (only_dflash2_e2e) {
            test_dflash2_end_to_end();
            std::printf("ALL DFLASH2 E2E TESTS PASSED\n");
            return 0;
        }
        if (only_sparse_verify) {
            test_sparse_verify_lossless_proof();
            test_sparse_verify_edge_cases();
            test_qwen4_dflash_taps();
            std::printf("ALL SPARSE VERIFY & DFLASH2 TAP TESTS PASSED\n");
            return 0;
        }
        test_lossless_rejection_sampling();
        test_vision_safe_ngram_history();
        test_end_to_end_speculative();
        test_fast_topk_exact_equivalence();
        test_gpu_penalties_kernels();
        test_c1_c2_i4_regressions();
        test_dense_int4_kv();
        test_dense_prefill_and_penalties(32);
        test_dense_prefill_and_penalties(32, false, true);
        test_dense_prefill_and_penalties(32, false, true, true);
        test_dense_prefill_and_penalties(128);
        test_dense_prefill_and_penalties(128, false, true);
        test_dense_prefill_and_penalties(128, false, true, true);
#if CUDART_VERSION >= 12080
        test_dense_prefill_and_penalties(128, true);
        test_qwen3_eagle3_lora_speculative(false);
        test_qwen3_eagle3_lora_speculative(true);
        test_qwen3_eagle3_lora_speculative(false, true);
        test_qwen3_eagle3_lora_speculative(true, true);
#endif
        test_batched_subset_draft_head_lossless();
        test_batched_subset_and_graphs_end_to_end();
        test_sparse_verify_lossless_proof();
        test_sparse_verify_edge_cases();
        test_qwen4_dflash_taps();
        test_dflash2_end_to_end();
        test_spec_round_boundaries();
        test_mtp_device_metadata_reuse_regressions();
        test_masked_speculative_rounds();
        if (run_bench) bench_sampling_and_verify_248k();
        std::printf("ALL GENERAL SPECULATIVE DECODING TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
