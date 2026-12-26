/*
Standalone verification suite for Milestone K: General Speculative Decoding Framework
(Proposer / Verifier / GPU Lossless Rejection Sampler / DFlash2 Hooks / Vision & Overlap).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target check_speculative
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_speculative
*/

#include "perfuse_cuda_ops.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <vector>

// Minimal Pack8/unpack2 helpers matching perfuse_cuda_ops.cu for standalone sampling.cuh inclusion.
struct alignas(16) Bf16x8 { __nv_bfloat162 v[4]; };
struct alignas(16) F16x8 { __half2 v[4]; };
template<class T> using Pack8 = std::conditional_t<std::is_same_v<T, __half>, F16x8, Bf16x8>;
__device__ inline float2 unpack2(__half2 v) { return __half22float2(v); }
__device__ inline float2 unpack2(__nv_bfloat162 v) { return __bfloat1622float2(v); }

#include "sampling.cuh"
#include "qwen4_ngram.cuh"

extern "C" void perfuse_cuda_qwen4_batch_graph_stats(uint64_t* captures, uint64_t* replays);

namespace {

using fp16 = __half;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

std::string last_api_error() {
    char buf[512] = {};
    uint64_t n = perfuse_cuda_last_error(reinterpret_cast<uint8_t*>(buf), sizeof(buf) - 1);
    return std::string(buf, static_cast<size_t>(std::min<uint64_t>(n, sizeof(buf) - 1)));
}

void require_api(int32_t rc, const std::string& what) {
    if (rc != 0) {
        throw std::runtime_error("API FAILED (" + what + "): " + last_api_error());
    }
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void reset() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) { check_cuda(cudaMalloc(&ptr, n), "cudaMalloc"); bytes = n; }
    }
    template <typename T>
    void upload(const std::vector<T>& v, cudaStream_t s = nullptr) {
        size_t n = v.size() * sizeof(T);
        if (n > bytes) alloc(n);
        if (n > 0) check_cuda(cudaMemcpyAsync(ptr, v.data(), n, cudaMemcpyHostToDevice, s), "upload");
    }
    template <typename T>
    std::vector<T> download(size_t count, cudaStream_t s = nullptr) const {
        std::vector<T> out(count);
        if (count > 0) {
            check_cuda(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s), "download");
            check_cuda(cudaStreamSynchronize(s), "sync download");
        }
        return out;
    }
    template <typename T> T* as() const { return reinterpret_cast<T*>(ptr); }
};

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
        for (int i = 0; i < V; ++i) t_edge[3 * V + i] = __ushort_as_half(nan_bits);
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
        constexpr int TRIALS = 2048;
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
        std::vector<uint8_t> allowed(V_BIG, 0u);
        for (int i = 0; i < V_BIG; ++i) {
            if (ref_p[i] > 0.0) allowed[i] = 1u;
        }
        // Allow up to 1 tie-boundary slot tolerance from FP32 __expf vs FP64 std::exp at the exact cutoff.
        int max_allowed_idx = 0;
        for (int i = 0; i < V_BIG; ++i) if (allowed[i]) max_allowed_idx = i;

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
        for (int rep = 0; rep < 6; ++rep) {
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
#endif
}

// ============================================================================
// Synthetic Qwen4 EXL3 + GDN + FullAttn + PLE + MTP (+ Vision) Model Builder
// ============================================================================

// Minimal valid 32x32 baseline RGB JPEG (2x2 MCU blocks of 16x16, SOF0, DHT, DQT, SOS).
// Generated once via standard baseline JPEG tables so nvJPEG decodes it cleanly.
std::vector<uint8_t> make_tiny_jpeg_32x32() {
    // 1x1 baseline grayscale/RGB JPEG is valid for nvJPEG and resizes to 32x32 (1x1 grid)!
    // Standard minimal valid 16x16 baseline RGB JPEG (329 bytes).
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

void write_synthetic_ngram_file(const std::string& dir, int ngram_size, int heads_per_ngram, int ple_dim) {
    const int num_heads = (ngram_size - 1) * heads_per_ngram;
    const int head_dim = ple_dim / num_heads;
    const int vocab_per_head = 64;
    const int total_rows = num_heads * vocab_per_head;
    const int bits_k = 4;
    const int row_words = 1 + (head_dim * bits_k) / 16;

    std::vector<int64_t> head_offsets(num_heads), head_vocab_sizes(num_heads, vocab_per_head);
    for (int h = 0; h < num_heads; ++h) head_offsets[h] = static_cast<int64_t>(h) * vocab_per_head;
    std::vector<int64_t> mults(ngram_size);
    for (int i = 0; i < ngram_size; ++i) mults[i] = 1315423911LL + i * 2654435761LL;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> head_bias(static_cast<size_t>(num_heads) * head_dim);
    for (auto& b : head_bias) b = __half_as_ushort(__float2half(dist(rng)));
    std::vector<uint16_t> trellis(static_cast<size_t>(total_rows) * row_words);
    for (int r = 0; r < total_rows; ++r) {
        trellis[static_cast<size_t>(r) * row_words + 0] = __half_as_ushort(__float2half(0.05f));
        for (int w = 1; w < row_words; ++w) {
            trellis[static_cast<size_t>(r) * row_words + w] = static_cast<uint16_t>(rng() & 0xFFFFu);
        }
    }

    struct Entry { std::string name, dtype; std::vector<int64_t> shape; const uint8_t* data; size_t bytes; };
    std::vector<Entry> entries = {
        {"ngram.head_offsets",      "I64", {num_heads}, reinterpret_cast<const uint8_t*>(head_offsets.data()), head_offsets.size() * 8},
        {"ngram.head_vocab_sizes",  "I64", {num_heads}, reinterpret_cast<const uint8_t*>(head_vocab_sizes.data()), head_vocab_sizes.size() * 8},
        {"ngram.layer_multipliers", "I64", {ngram_size}, reinterpret_cast<const uint8_t*>(mults.data()), mults.size() * 8},
        {"ngram.head_bias",         "F16", {num_heads, head_dim}, reinterpret_cast<const uint8_t*>(head_bias.data()), head_bias.size() * 2},
        {"ngram.shard_0.trellis",   "I16", {total_rows, row_words}, reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * 2},
    };

    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + entries[i].name + "\":{\"dtype\":\"" + entries[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < entries[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(entries[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + entries[i].bytes) + "]}";
        offset += entries[i].bytes;
    }
    hdr += "}";

    std::string path = dir + "/ngram_embedding.safetensors";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(f.good(), "failed to create synthetic ngram_embedding.safetensors at " + path);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        f.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
    }
    f.close();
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

    ~MiniQwen4Model() {
        if (handle) perfuse_cuda_destroy(handle);
        if (!tmp_dir.empty()) {
            std::string f = tmp_dir + "/ngram_embedding.safetensors";
            unlink(f.c_str());
            rmdir(tmp_dir.c_str());
        }
    }

    void build(bool with_mtp_rounds, bool with_vision, uint32_t ngram_size = 4,
               bool six_bit_lm_head = false, uint32_t vocab_size = 256,
               uint32_t vocab_blocks = 0, uint32_t indexer_budget = 256,
               uint32_t hidden_size = 256, uint32_t hc_lowrank = 64,
               uint32_t num_hidden_layers = 4, uint32_t kv_blocks = 32) {
        char tmpl[] = "/tmp/perfuse-spec-test-XXXXXX";
        char* d = mkdtemp(tmpl);
        require(d != nullptr, "mkdtemp failed");
        tmp_dir = d;
        num_kv_blocks = kv_blocks;

        mcfg = {};
        mcfg.vocab_size = vocab_size;
        mcfg.hidden_size = hidden_size;
        mcfg.intermediate_size = hidden_size;
        mcfg.num_hidden_layers = num_hidden_layers; // 0..L-2 = GDN; L-1 = FullAttn
        mcfg.num_attention_heads = 4;
        mcfg.num_key_value_heads = 2;
        mcfg.head_dim = 64;
        mcfg.max_seq_len = 256;
        mcfg.rms_norm_eps = 1e-6f;
        mcfg.rope_theta = 100000.0f;

        qcfg = {};
        qcfg.layer_is_full_mask = (1ULL << (num_hidden_layers - 1));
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

        std::mt19937 rng(424242);
        std::normal_distribution<float> norm(0.0f, 0.12f);

        auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> shape, float scale = 1.0f, float bias = 0.0f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = __half_as_ushort(__float2half(bias + scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                1u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_f16 " + name);
        };

        auto load_bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape, float scale = 0.1f) {
            int64_t n = 1;
            std::vector<int64_t> sh(shape);
            for (int64_t d : sh) n *= d;
            std::vector<uint16_t> data(static_cast<size_t>(n));
            for (int64_t i = 0; i < n; ++i) {
                data[i] = __bfloat16_as_ushort(__float2bfloat16(scale * norm(rng)));
            }
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                0u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
                "load_bf16 " + name);
        };

        auto load_exl3 = [&](const std::string& name, int64_t in_dim, int64_t out_dim, int64_t words = 32) {
            // 2-bit (words=32, rate2=4) or 6-bit (words=96, rate2=12) mul1 EXL3:
            // trellis shape [in/16, out/16, words] (I16), suh [in] (F16), svh [out] (F16), mul1 scalar I32.
            std::vector<int64_t> tshape = {in_dim / 16, out_dim / 16, words};
            std::vector<uint16_t> trellis(static_cast<size_t>((in_dim / 16) * (out_dim / 16) * words));
            for (auto& w : trellis) w = static_cast<uint16_t>(rng() & 0xFFFFu);
            std::string tname = name + ".trellis";
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(tname.data()), tname.size(),
                6u, tshape.data(), tshape.size(), reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * 2),
                "load_exl3 trellis " + name);

            std::vector<uint16_t> suh(static_cast<size_t>(in_dim)), svh(static_cast<size_t>(out_dim));
            for (auto& v : suh) v = __half_as_ushort(__float2half((rng() & 1) ? 0.25f : -0.25f));
            for (auto& v : svh) v = __half_as_ushort(__float2half((rng() & 1) ? 0.15f : -0.15f));
            int64_t in_s = in_dim, out_s = out_dim;
            std::string suname = name + ".suh", svname = name + ".svh";
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(suname.data()), suname.size(),
                1u, &in_s, 1, reinterpret_cast<const uint8_t*>(suh.data()), suh.size() * 2),
                "load_exl3 suh " + name);
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(svname.data()), svname.size(),
                1u, &out_s, 1, reinterpret_cast<const uint8_t*>(svh.data()), svh.size() * 2),
                "load_exl3 svh " + name);

            uint32_t marker = 0x83dcd12du;
            std::string mname = name + ".mul1";
            require_api(perfuse_cuda_load_weight(
                handle, reinterpret_cast<const uint8_t*>(mname.data()), mname.size(),
                8u, nullptr, 0, reinterpret_cast<const uint8_t*>(&marker), sizeof(marker)),
                "load_exl3 mul1 " + name);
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
        load_exl3("lm_head", H, V, six_bit_lm_head ? 96 : 32);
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

        require_api(perfuse_cuda_finalize(handle, num_kv_blocks, block_size), "finalize");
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
    model.build(true, true, 4);

    // Prepare 4 disjoint block tables (8 blocks each = 128 tokens per seq, 32 blocks total).
    auto make_bt = [&](int seq_idx) {
        std::vector<int32_t> bt(8);
        for (int b = 0; b < 8; ++b) bt[b] = seq_idx * 8 + b;
        return bt;
    };

    const std::vector<uint32_t> prompts[4] = {
        {10, 21, 32, 43, 54, 65, 76, 87, 98, 109},
        {5, 15, 25, 35, 45, 55, 65, 75},
        {1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4},
        {200, 190, 180, 170, 160, 150, 140, 130, 120},
    };
    constexpr int GEN = 24;

    // Ground-truth ordinary greedy outputs for all 4 prompts.
    std::vector<uint32_t> refs[4];
    for (int s = 0; s < 4; ++s) {
        refs[s] = model.run_ordinary_greedy(100 + s, prompts[s], make_bt(s), GEN);
    }

    // --- 3a: B = 1 Greedy Bit-Exact Equivalence (legacy submit_mtp_round + AUTO/MTP/BLOCK) ---
    {
        auto bt = make_bt(0);
        const uint64_t sid = 200;
        const size_t P = prompts[0].size();
        std::vector<uint32_t> pos(P);
        std::vector<int32_t> slots(P);
        for (size_t i = 0; i < P; ++i) {
            pos[i] = static_cast<uint32_t>(i);
            slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) + static_cast<int32_t>(i % model.block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
        uint32_t ctx[1] = {static_cast<uint32_t>(P)};
        uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
        PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        uint32_t ticket = 0, tok0 = 0;
        require_api(perfuse_cuda_submit_step(
            model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, nullptr, 0, &ticket), "3a prefill");
        require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3a collect prefill");
        std::vector<uint32_t> got = {tok0};
        uint32_t kv_pos = static_cast<uint32_t>(P);
        const uint32_t widths[] = {3, 5, 7, 2, 4, 1};
        int w_it = 0;
        while (static_cast<int>(got.size()) < GEN) {
            uint32_t W = widths[w_it++ % 6];
            uint32_t rslot = 0, cnt = 0;
            std::vector<uint32_t> out(W + 1);
            require_api(perfuse_cuda_submit_mtp_round(
                model.handle, sid, got.back(), kv_pos, bt.data(), bt.size(), W, &rslot), "3a submit_mtp_round");
            require_api(perfuse_cuda_collect_mtp_round(model.handle, rslot, out.data(), out.size(), &cnt), "3a collect_mtp_round");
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
            const uint64_t sid = 300 + s;
            const size_t P = prompts[s].size();
            std::vector<uint32_t> pos(P);
            std::vector<int32_t> slots(P);
            for (size_t i = 0; i < P; ++i) {
                pos[i] = static_cast<uint32_t>(i);
                slots[i] = bts[s][i / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
            uint32_t ctx[1] = {static_cast<uint32_t>(P)};
            uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
            PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            uint32_t ticket = 0, tok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, prompts[s].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                qs, 2, ctx, 1, &sid, 1, bts[s].data(), bts[s].size(), static_cast<uint32_t>(bts[s].size()),
                si, 1, &sid, 1, &greedy, 1, nullptr, 0, &ticket), "3b prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3b collect");
            got[s].push_back(tok0);
            kv_pos[s] = static_cast<uint32_t>(P);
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
            std::vector<uint32_t> pos(P);
            std::vector<int32_t> slots(P);
            for (size_t i = 0; i < P; ++i) {
                pos[i] = static_cast<uint32_t>(i);
                slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
            uint32_t ctx[1] = {static_cast<uint32_t>(P)};
            uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
            uint32_t ticket = 0, tok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "3c prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3c collect prefill");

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
            auto prefill_one = [&](uint64_t sid, const std::vector<uint32_t>& pr, const std::vector<int32_t>& bt,
                                   PerfuseCudaSamplingParams sp) {
                std::vector<uint32_t> pos(pr.size());
                std::vector<int32_t> slots(pr.size());
                for (size_t i = 0; i < pr.size(); ++i) {
                    pos[i] = static_cast<uint32_t>(i);
                    slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(pr.size())};
                uint32_t ctx[1] = {static_cast<uint32_t>(pr.size())};
                uint32_t si[1] = {static_cast<uint32_t>(pr.size() - 1)};
                uint32_t ticket = 0, tok = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, pr.data(), pr.size(), nullptr, 0, pos.data(), pr.size(), slots.data(), pr.size(),
                    qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "3c B=2 prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3c B=2 collect");
                return tok;
            };
            PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            std::vector<uint32_t> g0 = {prefill_one(sid0, prompts[0], bt0, greedy)};
            std::vector<uint32_t> g1 = {prefill_one(sid1, prompts[1], bt1, sp_stoch)};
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
        require_api(perfuse_cuda_configure_qwen4_hidden_export(model.handle, mask), "3d enable hidden export");
        // Invalid bit >= num_hidden_layers must be rejected.
        require(perfuse_cuda_configure_qwen4_hidden_export(model.handle, 1ULL << 4) != 0,
                "3d must reject layer_mask bit >= num_hidden_layers");

        auto bt = make_bt(0);
        const uint64_t sid = 500;
        const size_t P = prompts[0].size();
        std::vector<uint32_t> pos(P);
        std::vector<int32_t> slots(P);
        for (size_t i = 0; i < P; ++i) {
            pos[i] = static_cast<uint32_t>(i);
            slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                       static_cast<int32_t>(i % model.block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
        uint32_t ctx[1] = {static_cast<uint32_t>(P)};
        uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
        PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
        uint32_t ticket = 0, tok0 = 0;
        require_api(perfuse_cuda_submit_step(
            model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, nullptr, 0, &ticket), "3d prefill");
        require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3d collect");

        const size_t hc_h = static_cast<size_t>(model.qcfg.hc_count) * model.mcfg.hidden_size;
        std::vector<uint16_t> h0(P * hc_h), h2(P * hc_h), h3(P * hc_h);
        uint32_t r0 = 0, r2 = 0, r3 = 0;
        require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 0, h0.data(), h0.size(), &r0), "copy layer 0");
        require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 2, h2.data(), h2.size(), &r2), "copy layer 2");
        require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 3, h3.data(), h3.size(), &r3), "copy layer 3");
        require(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 1, h0.data(), h0.size(), &r0) != 0,
                "3d unexported layer 1 must be rejected");
        require(r0 == P && r2 == P && r3 == P, "3d exported row count mismatch");

        auto check_finite_nonzero = [](const std::vector<uint16_t>& buf) {
            bool any_nz = false;
            for (uint16_t u : buf) {
                float v = __half2float(__ushort_as_half(u));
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
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 0, e0.data(), e0.size(), &er0), "3d copy replay l0");
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 3, e3.data(), e3.size(), &er3), "3d copy replay l3");
                require(er0 == K && er3 == K, "3d exported_layer_hidden_rows stale after CUDA Graph replay!");
                check_finite_nonzero(e0); check_finite_nonzero(e3);
                require(e0 != e3, "3d replayed exported layers must remain distinct");
                for (uint32_t k = 0; k < cnt; ++k) g_exp.push_back(out[k]);
                kp += cnt;
            }
            // Also verify ordinary T=1 decode CUDA Graph replay updates exported_layer_hidden_rows to 1.
            for (int rep = 0; rep < 2; ++rep) {
                uint32_t dtok = g_exp.back();
                uint32_t dpos = kp;
                int32_t dsl = bt[dpos / model.block_size] * static_cast<int32_t>(model.block_size) +
                              static_cast<int32_t>(dpos % model.block_size);
                uint32_t dqs[2] = {0u, 1u}, dctx[1] = {dpos + 1}, dsi[1] = {0u};
                uint32_t t = 0, nxt = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, &dtok, 1, nullptr, 0, &dpos, 1, &dsl, 1,
                    dqs, 2, dctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    dsi, 1, &sid, 1, &greedy, 1, nullptr, 0, &t), "3d T=1 decode graph export");
                require_api(perfuse_cuda_collect_step(model.handle, t, &nxt, 1), "3d collect T=1");
                std::vector<uint16_t> e0(hc_h), e3(hc_h);
                uint32_t er0 = 0, er3 = 0;
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 0, e0.data(), e0.size(), &er0), "3d copy T=1 l0");
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(model.handle, 3, e3.data(), e3.size(), &er3), "3d copy T=1 l3");
                require(er0 == 1u && er3 == 1u, "3d T=1 decode graph must set exported_layer_hidden_rows == 1");
                check_finite_nonzero(e0); check_finite_nonzero(e3);
                g_exp.push_back(nxt);
                ++kp;
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }

        // Disable export back to 0 (zero-overhead default) and re-prefill cleanly for wide block verification.
        require_api(perfuse_cuda_configure_qwen4_hidden_export(model.handle, 0ULL), "3d disable hidden export");
        require_api(perfuse_cuda_submit_step(
            model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, nullptr, 0, &ticket), "3d re-prefill");
        require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3d re-collect");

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
            require_api(perfuse_cuda_submit_mtp_round(
                model.handle, sid, got.back(), kv_p, bt.data(), bt.size(), 4, &rslot), "3e spec round 0");
            require_api(perfuse_cuda_collect_mtp_round(model.handle, rslot, out.data(), out.size(), &cnt), "3e collect spec 0");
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
            require_api(perfuse_cuda_submit_mtp_round(
                model.handle, sid, got.back(), kv_p, bt.data(), bt.size(), 4, &rslot), "3e spec round");
            require_api(perfuse_cuda_collect_mtp_round(model.handle, rslot, out.data(), out.size(), &cnt), "3e collect spec");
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
        require_api(perfuse_cuda_encode_image(
            model.handle, jpeg.data(), jpeg.size(), ROWS, COLS, &img_id), "3f encode_image");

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
        require_api(perfuse_cuda_submit_step(
            model.handle, vprompt.data(), P, nullptr, 0, vpos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &greedy, 1, &vslice, 1, &ticket), "3f vision prefill");
        require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3f vision collect");

        std::vector<uint32_t> vgot = {tok0};
        uint32_t kv_p = static_cast<uint32_t>(P);
        // Regression (Fix #8): legacy single-position submit_mtp_round must reject vision sequences cleanly.
        {
            uint32_t bad_slot = 0;
            require(perfuse_cuda_submit_mtp_round(
                model.handle, sid, vgot.back(), kv_p, bt.data(), bt.size(), 4, &bad_slot) != 0,
                "3f legacy submit_mtp_round must reject vision sequence");
        }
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
            std::vector<uint32_t> pos(P);
            std::vector<int32_t> slots(P);
            for (size_t i = 0; i < P; ++i) {
                pos[i] = static_cast<uint32_t>(i);
                slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
            uint32_t ctx[1] = {static_cast<uint32_t>(P)};
            uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
            PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
            uint32_t ticket = 0, tok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &greedy, 1, nullptr, 0, &ticket), "3g prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3g collect prefill");
            return tok0;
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
            const size_t T = toks.size();
            std::vector<uint32_t> pos(T);
            std::vector<int32_t> slots(T);
            for (size_t i = 0; i < T; ++i) {
                uint32_t p = start_pos + static_cast<uint32_t>(i);
                pos[i] = p;
                slots[i] = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(p % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(T)};
            uint32_t ctx[1] = {start_pos + static_cast<uint32_t>(T)};
            uint32_t si[1] = {static_cast<uint32_t>(T - 1)};
            uint32_t ticket = 0, out_tok = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, toks.data(), T, nullptr, 0, pos.data(), T, slots.data(), T,
                qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &seeded, 1, nullptr, 0, &ticket), "3h submit_step");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &out_tok, 1), "3h collect_step");
            return out_tok;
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
            std::vector<uint32_t> replay = prompts[0];
            replay.insert(replay.end(), resumed.begin(), resumed.end());
            tok = run_seeded_step(sid, replay, 0u);
            resumed.push_back(tok);
            for (int i = PREEMPT_AT + 1; i < TOTAL_GEN; ++i) {
                tok = run_seeded_step(sid, {tok}, static_cast<uint32_t>(P + i - 1));
                resumed.push_back(tok);
            }
            perfuse_cuda_release_seq(model.handle, sid);
        }
        require(resumed == base, "3h preempted seeded sequence diverged from uninterrupted baseline!");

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

        // Helper: ordinary step-by-step reference under arbitrary sampling params.
        auto run_ordinary_pen = [&](uint64_t sid, int seq_idx, PerfuseCudaSamplingParams sp, int n_gen) {
            auto bt = make_bt(seq_idx);
            const auto& pr = prompts[seq_idx];
            std::vector<uint32_t> pos(pr.size());
            std::vector<int32_t> slots(pr.size());
            for (size_t i = 0; i < pr.size(); ++i) {
                pos[i] = static_cast<uint32_t>(i);
                slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(pr.size())};
            uint32_t ctx[1] = {static_cast<uint32_t>(pr.size())};
            uint32_t si[1] = {static_cast<uint32_t>(pr.size() - 1)};
            uint32_t ticket = 0, tok = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, pr.data(), pr.size(), nullptr, 0, pos.data(), pos.size(),
                slots.data(), slots.size(), qs, 2, ctx, 1, &sid, 1,
                bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "3i ord prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i ord prefill collect");

            std::vector<uint32_t> out = {tok};
            for (int step = 1; step < n_gen; ++step) {
                uint32_t p = static_cast<uint32_t>(pr.size() + step - 1);
                int32_t sl = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                             static_cast<int32_t>(p % model.block_size);
                uint32_t dqs[2] = {0u, 1u}, dctx[1] = {p + 1u}, dsi[1] = {0u};
                require_api(perfuse_cuda_submit_step(
                    model.handle, &tok, 1, nullptr, 0, &p, 1, &sl, 1,
                    dqs, 2, dctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    dsi, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "3i ord decode");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i ord decode collect");
                out.push_back(tok);
            }
            perfuse_cuda_release_seq(model.handle, sid);
            return out;
        };

        auto ref_pen_0 = run_ordinary_pen(900, 0, pen_greedy, GEN_P);
        auto ref_pen_1 = run_ordinary_pen(901, 1, pen_greedy, GEN_P);

        // 1) B == 1 fast-path greedy speculative rounds with active penalties must match ordinary decode bit-exact!
        {
            const uint64_t sid = 902;
            auto bt = make_bt(0);
            std::vector<uint32_t> pos(P);
            std::vector<int32_t> slots(P);
            for (size_t i = 0; i < P; ++i) {
                pos[i] = static_cast<uint32_t>(i);
                slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                           static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs[2] = {0u, static_cast<uint32_t>(P)}, ctx[1] = {static_cast<uint32_t>(P)}, si[1] = {static_cast<uint32_t>(P - 1)};
            uint32_t ticket = 0, tok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si, 1, &sid, 1, &pen_greedy, 1, nullptr, 0, &ticket), "3i b1 prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3i b1 prefill collect");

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
                const auto& pr = prompts[s];
                std::vector<uint32_t> pos(pr.size());
                std::vector<int32_t> slots(pr.size());
                for (size_t i = 0; i < pr.size(); ++i) {
                    pos[i] = static_cast<uint32_t>(i);
                    slots[i] = bts[s][i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(pr.size())}, ctx[1] = {static_cast<uint32_t>(pr.size())};
                uint32_t si[1] = {static_cast<uint32_t>(pr.size() - 1)};
                uint32_t ticket = 0, tok0 = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, pr.data(), pr.size(), nullptr, 0, pos.data(), pr.size(), slots.data(), pr.size(),
                    qs, 2, ctx, 1, &sids[s], 1, bts[s].data(), bts[s].size(), static_cast<uint32_t>(bts[s].size()),
                    si, 1, &sids[s], 1, &pen_greedy, 1, nullptr, 0, &ticket), "3i b2 prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3i b2 prefill collect");
                got[s].push_back(tok0);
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
                std::vector<uint32_t> pos(P);
                std::vector<int32_t> slots(P);
                for (size_t i = 0; i < P; ++i) {
                    pos[i] = static_cast<uint32_t>(i);
                    slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(P)}, ctx[1] = {static_cast<uint32_t>(P)}, si[1] = {static_cast<uint32_t>(P - 1)};
                uint32_t ticket = 0, tok0 = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                    qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid, 1, &pen_stoch, 1, nullptr, 0, &ticket), "3i stoch pen prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3i stoch pen prefill collect");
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
            std::vector<uint32_t> pos0(split);
            std::vector<int32_t> slots0(split);
            for (uint32_t i = 0; i < split; ++i) {
                pos0[i] = i;
                slots0[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                            static_cast<int32_t>(i % model.block_size);
            }
            uint32_t qs0[2] = {0u, split}, ctx0[1] = {split}, si0[1] = {split - 1u};
            uint32_t ticket = 0, dummy_tok = 0;
            // Prefill prefix AND sample 1 token (so gen_counts becomes non-zero on sid_save!).
            require_api(perfuse_cuda_submit_step(
                model.handle, prompts[0].data(), split, nullptr, 0, pos0.data(), split, slots0.data(), split,
                qs0, 2, ctx0, 1, &sid_save, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si0, 1, &sid_save, 1, &default_greedy, 1, nullptr, 0, &ticket), "3i ckpt prefix prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &dummy_tok, 1), "3i ckpt prefix collect");

            uint64_t ckpt_id = 0;
            std::vector<uint32_t> tail(prompts[0].begin(), prompts[0].begin() + split);
            require_api(perfuse_cuda_checkpoint_save(
                model.handle, sid_save, split, tail.data(), tail.size(), &ckpt_id), "3i checkpoint_save");
            perfuse_cuda_release_seq(model.handle, sid_save);

            // Restore into a new seq_id: prompt_seen has prompts[0][0..split-1], gen_counts is zeroed!
            const uint64_t sid_restored = 908;
            require_api(perfuse_cuda_checkpoint_restore(
                model.handle, ckpt_id, sid_restored, split, tail.data(), tail.size()), "3i checkpoint_restore");

            const uint32_t rem = static_cast<uint32_t>(P) - split;
            std::vector<uint32_t> rem_toks(prompts[0].begin() + split, prompts[0].end());
            std::vector<uint32_t> pos1(rem);
            std::vector<int32_t> slots1(rem);
            for (uint32_t i = 0; i < rem; ++i) {
                uint32_t p = split + i;
                pos1[i] = p;
                slots1[i] = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                            static_cast<int32_t>(p % model.block_size);
            }
            uint32_t qs1[2] = {0u, rem}, ctx1[1] = {static_cast<uint32_t>(P)}, si1[1] = {rem - 1u};
            uint32_t tok0 = 0;
            require_api(perfuse_cuda_submit_step(
                model.handle, rem_toks.data(), rem, nullptr, 0, pos1.data(), rem, slots1.data(), rem,
                qs1, 2, ctx1, 1, &sid_restored, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                si1, 1, &sid_restored, 1, &pen_greedy, 1, nullptr, 0, &ticket), "3i ckpt suffix prefill");
            require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok0, 1), "3i ckpt suffix collect");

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
            auto run_cold_continuation = [&](uint64_t sid, const std::vector<uint32_t>& full_prefix, int n_gen) {
                auto bt = make_bt(0);
                const size_t N = full_prefix.size();
                std::vector<uint32_t> pos(N);
                std::vector<int32_t> slots(N);
                for (size_t i = 0; i < N; ++i) {
                    pos[i] = static_cast<uint32_t>(i);
                    slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(N)}, ctx[1] = {static_cast<uint32_t>(N)}, si[1] = {static_cast<uint32_t>(N - 1)};
                uint32_t ticket = 0, tok = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, full_prefix.data(), N, nullptr, 0, pos.data(), N, slots.data(), N,
                    qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid, 1, &rep_only, 1, nullptr, 0, &ticket), "3i C4 cold prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i C4 cold collect");
                std::vector<uint32_t> out = {tok};
                for (int step = 1; step < n_gen; ++step) {
                    uint32_t p = static_cast<uint32_t>(N + step - 1);
                    int32_t sl = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                                 static_cast<int32_t>(p % model.block_size);
                    uint32_t dqs[2] = {0u, 1u}, dctx[1] = {p + 1u}, dsi[1] = {0u};
                    require_api(perfuse_cuda_submit_step(
                        model.handle, &tok, 1, nullptr, 0, &p, 1, &sl, 1,
                        dqs, 2, dctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                        dsi, 1, &sid, 1, &rep_only, 1, nullptr, 0, &ticket), "3i C4 cold decode");
                    require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i C4 cold decode collect");
                    out.push_back(tok);
                }
                perfuse_cuda_release_seq(model.handle, sid);
                return out;
            };

            // Case 5A: Ordinary decode enters g0 into KV (samples g1, which is NOT in KV), then save checkpoint at P+1.
            // Case 5B: MTP speculative round (both BLOCK/batch and AUTO/fast-path) enters anchor + A-1 drafts into KV
            //          while excluding out[A-1] (NOT yet in KV), then save checkpoint at P+A.
            for (int kind = 0; kind < 3; ++kind) {
                auto bt = make_bt(0);
                const uint64_t sid_save = 920 + kind * 10;
                std::vector<uint32_t> kv_prefix = prompts[0];
                std::vector<uint32_t> pos(P);
                std::vector<int32_t> slots(P);
                for (size_t i = 0; i < P; ++i) {
                    pos[i] = static_cast<uint32_t>(i);
                    slots[i] = bt[i / model.block_size] * static_cast<int32_t>(model.block_size) +
                               static_cast<int32_t>(i % model.block_size);
                }
                uint32_t qs[2] = {0u, static_cast<uint32_t>(P)}, ctx[1] = {static_cast<uint32_t>(P)}, si[1] = {static_cast<uint32_t>(P - 1)};
                uint32_t ticket = 0, g0 = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, prompts[0].data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
                    qs, 2, ctx, 1, &sid_save, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    si, 1, &sid_save, 1, &default_greedy, 1, nullptr, 0, &ticket), "3i C4 prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &g0, 1), "3i C4 prefill collect");

                uint32_t unentered_tok = g0;
                if (kind == 0) {
                    // Ordinary decode step feeds g0 into KV at pos P and samples g1 (not in KV).
                    uint32_t p = static_cast<uint32_t>(P);
                    int32_t sl = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                                 static_cast<int32_t>(p % model.block_size);
                    uint32_t dqs[2] = {0u, 1u}, dctx[1] = {p + 1u}, dsi[1] = {0u};
                    uint32_t g1 = 0;
                    require_api(perfuse_cuda_submit_step(
                        model.handle, &g0, 1, nullptr, 0, &p, 1, &sl, 1,
                        dqs, 2, dctx, 1, &sid_save, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                        dsi, 1, &sid_save, 1, &default_greedy, 1, nullptr, 0, &ticket), "3i C4 ord decode");
                    require_api(perfuse_cuda_collect_step(model.handle, ticket, &g1, 1), "3i C4 ord collect");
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
                uint32_t p = committed;
                int32_t sl = bt[p / model.block_size] * static_cast<int32_t>(model.block_size) +
                             static_cast<int32_t>(p % model.block_size);
                uint32_t dqs[2] = {0u, 1u}, dctx[1] = {p + 1u}, dsi[1] = {0u};
                uint32_t tok = 0;
                require_api(perfuse_cuda_submit_step(
                    model.handle, &probe_tok, 1, nullptr, 0, &p, 1, &sl, 1,
                    dqs, 2, dctx, 1, &sid_res, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                    dsi, 1, &sid_res, 1, &rep_only, 1, nullptr, 0, &ticket), "3i C4 resumed prefill");
                require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i C4 resumed collect");
                std::vector<uint32_t> got = {tok};
                for (int step = 1; step < 6; ++step) {
                    uint32_t dp = committed + static_cast<uint32_t>(step);
                    int32_t dsl = bt[dp / model.block_size] * static_cast<int32_t>(model.block_size) +
                                  static_cast<int32_t>(dp % model.block_size);
                    uint32_t sqs[2] = {0u, 1u}, sctx[1] = {dp + 1u}, ssi[1] = {0u};
                    require_api(perfuse_cuda_submit_step(
                        model.handle, &tok, 1, nullptr, 0, &dp, 1, &dsl, 1,
                        sqs, 2, sctx, 1, &sid_res, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
                        ssi, 1, &sid_res, 1, &rep_only, 1, nullptr, 0, &ticket), "3i C4 resumed decode");
                    require_api(perfuse_cuda_collect_step(model.handle, ticket, &tok, 1), "3i C4 resumed decode collect");
                    got.push_back(tok);
                }
                perfuse_cuda_checkpoint_free(model.handle, ckpt_id);
                perfuse_cuda_release_seq(model.handle, sid_res);

                std::vector<uint32_t> cold_prefix = kv_prefix;
                cold_prefix.push_back(probe_tok);
                auto ref_cold = run_cold_continuation(sid_save + 2, cold_prefix, 6);
                require(got == ref_cold,
                        "3i C4 checkpoint restore kind=" + std::to_string(kind) +
                        " diverged from cold prefill under repetition_penalty!");
            }
        }
        std::printf("[PASS] Test 3i: GPU-resident penalties exact across ordinary, B=1/B=2 spec, rollback, M1 & C4 checkpoints\n");
    }
}

// ============================================================================
// Test 4: Lossless Subset draft_head T > 0 Rejection Sampling Unbiasedness
// ============================================================================
void test_subset_draft_head_lossless() {
    // Vocab V = 512 (4 blocks of 128); active subset S = 2 blocks (256 tokens) in UNSORTED order [2, 0].
    // Target p puts heavy mass BOTH inside subset blocks {0, 2} AND outside subset blocks {1, 3}!
    constexpr int V = 512;
    constexpr int ACTIVE_BLOCKS = 2;
    constexpr int S = ACTIVE_BLOCKS * 128;
    constexpr int N = 40000;

    std::mt19937 rng(20261227);
    std::normal_distribution<float> norm(0.0f, 1.2f);
    std::vector<fp16> t_row(V);
    for (int i = 0; i < V; ++i) t_row[i] = __float2half(-4.0f + 0.5f * norm(rng));
    // Strong target peaks inside subset (block 0 & block 2) AND outside subset (block 1 & block 3)!
    t_row[5]   = __float2half(3.6f); // block 0 (in subset, sub_blk=1)
    t_row[12]  = __float2half(3.1f); // block 0 (in subset)
    t_row[260] = __float2half(3.4f); // block 2 (in subset, sub_blk=0)
    t_row[135] = __float2half(3.8f); // block 1 (OUTSIDE subset! q=0)
    t_row[140] = __float2half(3.2f); // block 1 (OUTSIDE subset! q=0)
    t_row[400] = __float2half(3.5f); // block 3 (OUTSIDE subset! q=0)

    const std::vector<uint16_t> active_blocks = {2u, 0u}; // deliberately unsorted!
    std::vector<fp16> q_sub_row(S);
    for (int m = 0; m < ACTIVE_BLOCKS; ++m) {
        int b = active_blocks[m];
        for (int off = 0; off < 128; ++off) {
            int tok = b * 128 + off;
            q_sub_row[m * 128 + off] = __float2half(0.75f * __half2float(t_row[tok]) + 0.6f * norm(rng));
        }
    }
    // Deliberately make draft over-predict token 260 (sub_blk=0, off=4) and under-predict token 5.
    q_sub_row[0 * 128 + 4] = __float2half(4.8f);
    q_sub_row[1 * 128 + 5] = __float2half(1.2f);

    std::vector<fp16> t_batch(static_cast<size_t>(N) * V);
    std::vector<fp16> q_batch(static_cast<size_t>(N) * S);
    for (int n = 0; n < N; ++n) {
        std::memcpy(t_batch.data() + static_cast<size_t>(n) * V, t_row.data(), V * sizeof(fp16));
        std::memcpy(q_batch.data() + static_cast<size_t>(n) * S, q_sub_row.data(), S * sizeof(fp16));
    }

    std::vector<SpecVerifyRowDesc> descs(N);
    for (int n = 0; n < N; ++n) descs[n] = {0, n, n, 0};

    DevBuf d_t, d_q, d_tp, d_qp, d_desc, d_drafts, d_out, d_acc, d_ab, d_slot;
    d_t.upload(t_batch);
    d_q.upload(q_batch);
    d_desc.upload(descs);
    d_ab.upload(active_blocks);
    d_slot.upload(std::vector<int32_t>{0});
    d_drafts.alloc(N * sizeof(uint32_t));
    d_out.alloc(N * sizeof(uint32_t));
    d_acc.alloc(N * sizeof(uint8_t));

    struct Case { const char* name; float temp; float top_p; uint32_t top_k; };
    const Case cases[] = {
        {"subset fast top_k=20 top_p=0.95 T=0.6", 0.6f, 0.95f, 20u},
        {"subset general top_k=0 top_p=0.9 T=0.7", 0.7f, 0.9f, 0u},
    };
    for (const auto& c : cases) {
        std::vector<GpuSamplingParams> tp(N), qp(N);
        for (int n = 0; n < N; ++n) {
            tp[n] = {0xABCD123456789ULL, static_cast<uint64_t>(n), c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
            qp[n] = {0xABCD123456789ULL ^ 0xA5A5A5A55A5A5A5AULL, static_cast<uint64_t>(n),
                     c.temp, c.top_p, c.top_k, 0.0f, 0.0f, 1.0f};
        }
        d_tp.upload(tp);
        d_qp.upload(qp);

        // Draft samples strictly from compact subset S (mapping compact idx -> real vocab token).
        sample_logits_kernel<fp16><<<N, 256>>>(
            d_q.as<fp16>(), d_qp.as<GpuSamplingParams>(), d_drafts.as<uint32_t>(), N, S,
            d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS);
        check_cuda(cudaGetLastError(), "subset draft sample");

        speculative_verify_row_kernel<fp16><<<N, 256>>>(
            d_t.as<fp16>(), d_tp.as<GpuSamplingParams>(), d_desc.as<SpecVerifyRowDesc>(),
            d_drafts.as<uint32_t>(), d_q.as<fp16>(), d_qp.as<GpuSamplingParams>(),
            nullptr, d_out.as<uint32_t>(), d_acc.as<uint8_t>(), N, V,
            d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS);
        check_cuda(cudaGetLastError(), "subset speculative_verify");
        check_cuda(cudaDeviceSynchronize(), "sync subset lossless");

        auto drafts = d_drafts.download<uint32_t>(N);
        auto outs = d_out.download<uint32_t>(N);
        // Verify all drafts stayed strictly inside blocks {0, 2}.
        for (int n = 0; n < N; ++n) {
            uint32_t blk = drafts[n] >> 7;
            require(blk == 0u || blk == 2u, "subset draft emitted token outside active blocks");
        }
        auto ref_p = cpu_target_probs(t_row, c.temp, c.top_p, c.top_k);
        std::vector<int> counts(V, 0);
        for (int n = 0; n < N; ++n) counts[outs[n]]++;

        // Confirm out-of-subset peaks (135, 140, 400) were resampled at exact target probabilities!
        double tvd = 0.0, chi2 = 0.0;
        int dof = 0;
        for (int i = 0; i < V; ++i) {
            double emp = static_cast<double>(counts[i]) / N;
            tvd += 0.5 * std::fabs(emp - ref_p[i]);
            double exp_c = ref_p[i] * N;
            if (ref_p[i] == 0.0) {
                require(counts[i] == 0, std::string(c.name) + ": sampled zero-prob token " + std::to_string(i));
            } else if (exp_c >= 15.0) {
                double diff = counts[i] - exp_c;
                chi2 += (diff * diff) / exp_c;
                ++dof;
            }
        }
        double rchi2 = (dof > 1) ? (chi2 / (dof - 1)) : 0.0;
        require(counts[135] > 0 && counts[400] > 0, "out-of-subset target peaks must be sampled via residual");
        require(tvd < 0.015 && rchi2 < 2.5,
                std::string(c.name) + " unbiasedness failed: tvd=" + std::to_string(tvd) +
                " chi2/dof=" + std::to_string(rchi2));
        std::printf("[PASS] Test 4 (%s): TVD=%.5f, chi2/dof=%.3f, out-of-subset peak135=%.4f (ref=%.4f)\n",
                    c.name, tvd, rchi2, static_cast<double>(counts[135]) / N, ref_p[135]);
    }
}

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
        d_row.upload(row);
        int c1 = 0, c2 = 0;
        for (int t = 0; t < 256; ++t) {
            d_p.upload(std::vector<GpuSamplingParams>{{0x777ULL, static_cast<uint64_t>(t), 1e-7f, 1.0f, 20u, 0.0f, 0.0f, 1.0f}});
            check_cuda(launch_sample_logits<fp16>(nullptr, d_row.as<fp16>(), d_p.as<GpuSamplingParams>(), d_o.as<uint32_t>(), 1, V, &ws),
                       "multism T=1e-7");
            uint32_t got = d_o.download<uint32_t>(1)[0];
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
    std::printf("[PASS] Test 6: apply_penalties_kernel exact (prompt_seen vs gen_counts, pos/neg rep_p, inline drafts, I3 >65535)\n");
}

// ============================================================================
// Test 8: Phase-2 Review Regressions (C1 Fast/General Top-P Parity, C2 Unaligned Pack8, I4 T=1e-40 Ties, C3+I1 Dense)
// ============================================================================
void test_c1_c2_i4_regressions() {
    // --- C1: Exact Astra repro (V=248320, S=24576, W=3, T=1.0, top_k=3, top_p=0.014997333288192749) ---
    // Two 33-tie segments at logit = 1.0 - 5/1024 = 0.9951171875f below token 0 (logit = 1.0f).
    // With G=1 (single-block) all 67 tied/top tokens overflow FAST_TOPK_MAX=64 -> general path;
    // with G>1 (multi-SM) each group sees <=34 <= 64 -> Stage 1+2 fast path (finalize_candidate_dist).
    // Both paths MUST produce identical Top-P cutoff and lossless ~50%/50% distribution (NOT 99.7%)!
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

        // 1) Bit-exact parity between single-block (general path) and multi-SM (fast path) on S=24576!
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
            // G=4 puts all 67 top/tied tokens into group 0 (>64) -> Stage 1 overflow -> general path;
            // G=8 splits them across groups 0 and 1 (<=34 each) -> fast path. Both must match bit-exact!
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_q1.as<fp16>(), d_p1.as<GpuSamplingParams>(), d_o_gen.as<uint32_t>(), 1, S, &q_ws_g4,
                d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 general-fallback draft sample");
            check_cuda(launch_sample_logits<fp16>(
                nullptr, d_q1.as<fp16>(), d_p1.as<GpuSamplingParams>(), d_o_fast.as<uint32_t>(), 1, S, &q_ws,
                d_ab.as<uint16_t>(), d_slot.as<int32_t>(), ACTIVE_BLOCKS), "C1 fast draft sample");
            uint32_t g_tok = d_o_gen.download<uint32_t>(1)[0];
            uint32_t f_tok = d_o_fast.download<uint32_t>(1)[0];
            require(g_tok == f_tok, "C1 fast vs general sample_logits diverged at trial " + std::to_string(t) +
                    " (gen=" + std::to_string(g_tok) + " fast=" + std::to_string(f_tok) + ")");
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

        int ver_cnt0 = 0, ver_cnt1 = 0;
        constexpr int VER_ROUNDS = 512;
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
                else if (outs[r] == 1u) ++ver_cnt1;
                else require(false, "C1 verify emitted out-of-nucleus token " + std::to_string(outs[r]));
            }
        }
        require(ver_cnt0 + ver_cnt1 == VER_ROUNDS * W, "C1 verify token count mismatch");
        const double p0 = static_cast<double>(ver_cnt0) / static_cast<double>(VER_ROUNDS * W);
        require(p0 > 0.43 && p0 < 0.57,
                "C1 speculative verify biased! p(tok0)=" + std::to_string(p0));
        std::printf("[PASS] Test 8a (C1): Fast/general Top-P parity exact (V=%d, S=%d, W=%d, draft=%d/%d, verify p0=%.4f)\n",
                    V, S, W, draft_cnt0, draft_cnt1, p0);
    }

    // --- C2: Misaligned Pack8 row address (FP16, row_len=8193, num_rows=2, top_k=3 & top_k=0) ---
    {
        constexpr int ROW_LEN = 8193; // odd! Row 1 byte offset = 16386 (NOT 16-byte aligned!)
        constexpr int NUM_ROWS = 2;
        std::vector<fp16> rows(NUM_ROWS * ROW_LEN, __float2half(-4.0f));
        rows[0 * ROW_LEN + 100]  = __float2half(7.5f);
        rows[0 * ROW_LEN + 5000] = __float2half(5.0f);
        rows[1 * ROW_LEN + 8192] = __float2half(8.5f); // last element of misaligned row 1
        rows[1 * ROW_LEN + 4096] = __float2half(6.0f);

        DevBuf d_rows, d_p, d_o, d_hdr, d_cnd;
        d_rows.upload(rows);
        d_o.alloc(NUM_ROWS * sizeof(uint32_t));
        d_hdr.alloc(static_cast<size_t>(NUM_ROWS) * SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cnd.alloc(static_cast<size_t>(NUM_ROWS) * SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), NUM_ROWS, SAMPLING_MULTISM_MAX_GROUPS};

        // Test both fast multi-SM path (top_k=3, top_p=0.1 -> deterministic argmax) and general path (top_k=0).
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
        }
        std::printf("[PASS] Test 8b (C2): Pack8 16-byte alignment guard safe on FP16 row_len=8193 num_rows=2 (top_k=3 & top_k=0)\n");
    }

    // --- I4: Tiny positive temperature T=1e-40 on tied maxima [6.5, 6.5, -3, ...] must stay ~50/50 ---
    {
        constexpr int V = 32768;
        constexpr int TRIALS = 512;
        std::vector<fp16> row(V, __float2half(-3.0f));
        row[0] = __float2half(6.5f);
        row[1] = __float2half(6.5f);

        DevBuf d_row, d_p, d_o, d_hdr, d_cnd;
        d_row.upload(row);
        d_o.alloc(sizeof(uint32_t));
        d_hdr.alloc(SAMPLING_MULTISM_MAX_GROUPS * sizeof(BlockTopKHeader));
        d_cnd.alloc(SAMPLING_MULTISM_MAX_GROUPS * FAST_TOPK_MAX * sizeof(TopKCand));
        SamplingWorkspaceView ws{d_hdr.as<BlockTopKHeader>(), d_cnd.as<TopKCand>(), 1, SAMPLING_MULTISM_MAX_GROUPS};

        // Check both general path (top_k=0) and fast multi-SM path (top_k=20).
        const uint32_t ks[2] = {0u, 20u};
        for (uint32_t k : ks) {
            int c0 = 0, c1 = 0;
            for (int t = 0; t < TRIALS; ++t) {
                GpuSamplingParams sp{0x141414ULL, static_cast<uint64_t>(t), 1e-40f, 1.0f, k, 0.0f, 0.0f, 1.0f};
                d_p.upload(std::vector<GpuSamplingParams>{sp});
                check_cuda(launch_sample_logits<fp16>(
                    nullptr, d_row.as<fp16>(), d_p.as<GpuSamplingParams>(), d_o.as<uint32_t>(), 1, V, &ws),
                    "I4 T=1e-40 tie sample");
                uint32_t got = d_o.download<uint32_t>(1)[0];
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
        int total = c0 + c1 + c2;
        require(total == R * 16 && c0 > 550 && c0 < 820 && c1 > 550 && c2 > 550,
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
// Test 9: Dense Qwen3 Penalty Slot Reuse (C3), Pure KV Hit Seeding (C3), & Preemption gen_counts (I1)
// ============================================================================
void test_dense_penalty_slot_and_seeding() {
    PerfuseCudaModelConfig cfg{};
    cfg.vocab_size = 256;
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_hidden_layers = 1;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.max_seq_len = 128;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 100000.0f;
    cfg.tie_word_embeddings = 1;

    uint64_t handle = 0;
    require_api(perfuse_cuda_create(&cfg, &handle), "dense create");
    struct Guard {
        uint64_t h;
        ~Guard() { if (h) perfuse_cuda_destroy(h); }
    } guard{handle};

    std::mt19937 rng(98765);
    std::normal_distribution<float> norm(0.0f, 0.25f);
    auto load_bf16 = [&](const std::string& name, std::initializer_list<int64_t> shape, float bias = 0.0f) {
        std::vector<int64_t> sh(shape);
        int64_t n = 1;
        for (int64_t d : sh) n *= d;
        std::vector<uint16_t> data(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            data[i] = __bfloat16_as_ushort(__float2bfloat16(bias + norm(rng)));
        }
        require_api(perfuse_cuda_load_weight(
            handle, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
            0u, sh.data(), sh.size(), reinterpret_cast<const uint8_t*>(data.data()), data.size() * 2),
            "dense load " + name);
    };

    const int64_t V = cfg.vocab_size, H = cfg.hidden_size, I = cfg.intermediate_size, D = cfg.head_dim;
    const int64_t Q = cfg.num_attention_heads * D, KV = cfg.num_key_value_heads * D;
    load_bf16("model.embed_tokens.weight", {V, H});
    load_bf16("model.norm.weight", {H}, 1.0f);
    load_bf16("model.layers.0.input_layernorm.weight", {H}, 1.0f);
    load_bf16("model.layers.0.post_attention_layernorm.weight", {H}, 1.0f);
    load_bf16("model.layers.0.self_attn.q_norm.weight", {D}, 1.0f);
    load_bf16("model.layers.0.self_attn.k_norm.weight", {D}, 1.0f);
    load_bf16("model.layers.0.self_attn.q_proj.weight", {Q, H});
    load_bf16("model.layers.0.self_attn.k_proj.weight", {KV, H});
    load_bf16("model.layers.0.self_attn.v_proj.weight", {KV, H});
    load_bf16("model.layers.0.self_attn.o_proj.weight", {H, Q});
    load_bf16("model.layers.0.mlp.gate_proj.weight", {I, H});
    load_bf16("model.layers.0.mlp.up_proj.weight", {I, H});
    load_bf16("model.layers.0.mlp.down_proj.weight", {H, I});

    constexpr uint32_t BLOCK_SIZE = 16;
    constexpr uint32_t NUM_BLOCKS = 16;
    require_api(perfuse_cuda_finalize(handle, NUM_BLOCKS, BLOCK_SIZE), "dense finalize");

    auto run_step = [&](uint64_t sid, const std::vector<uint32_t>& toks, uint32_t start_pos,
                        const std::vector<int32_t>& bt, PerfuseCudaSamplingParams sp) -> uint32_t {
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
        require_api(perfuse_cuda_submit_step(
            handle, toks.data(), T, nullptr, 0, pos.data(), T, slots.data(), T,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "dense submit_step");
        require_api(perfuse_cuda_collect_step(handle, ticket, &tok, 1), "dense collect_step");
        return tok;
    };

    const std::vector<int32_t> bt0 = {0, 1, 2, 3};
    const std::vector<int32_t> bt1 = {4, 5, 6, 7};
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
    std::printf("[PASS] Test 9 (C3+I1): Dense slot reuse reset, pure KV hit penalty seeding & preemption gen_counts exact\n");
}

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

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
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

        cudaEvent_t be0, be1;
        check_cuda(cudaEventCreate(&be0), "be0");
        check_cuda(cudaEventCreate(&be1), "be1");
        auto btime_us = [&](auto&& fn) -> float {
            for (int i = 0; i < 10; ++i) fn();
            check_cuda(cudaDeviceSynchronize(), "batch bench warmup");
            check_cuda(cudaEventRecord(be0), "be0 rec");
            for (int i = 0; i < ITERS; ++i) fn();
            check_cuda(cudaEventRecord(be1), "be1 rec");
            check_cuda(cudaEventSynchronize(be1), "be1 sync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, be0, be1), "batch elapsed");
            return (ms * 1000.0f) / ITERS;
        };

        float bsamp_full = btime_us([&] {
            (void)launch_sample_logits<fp16>(
                nullptr, bd_qf.as<fp16>(), bd_qp.as<GpuSamplingParams>(), bd_out.as<uint32_t>(), B, V, &bp_ws);
        });
        float bsamp_sub = btime_us([&] {
            (void)launch_sample_logits<fp16>(
                nullptr, bd_qs.as<fp16>(), bd_qp.as<GpuSamplingParams>(), bd_out.as<uint32_t>(), B, S, &bq_ws,
                bd_ab.as<uint16_t>(), bd_slots.as<int32_t>(), ACTIVE_BLOCKS, false);
        });
        float bver_full = btime_us([&] {
            (void)launch_speculative_verify<fp16>(
                nullptr, bd_t.as<fp16>(), bd_tp.as<GpuSamplingParams>(), bd_desc.as<SpecVerifyRowDesc>(),
                bd_dr.as<uint32_t>(), bd_qf.as<fp16>(), bd_qp.as<GpuSamplingParams>(), nullptr,
                bd_out.as<uint32_t>(), bd_acc.as<uint8_t>(), BK, V, BW, &bp_ws, &bq_ws);
        });
        float bver_sub = btime_us([&] {
            (void)launch_speculative_verify<fp16>(
                nullptr, bd_t.as<fp16>(), bd_tp.as<GpuSamplingParams>(), bd_desc.as<SpecVerifyRowDesc>(),
                bd_dr.as<uint32_t>(), bd_qs.as<fp16>(), bd_qp.as<GpuSamplingParams>(), nullptr,
                bd_out.as<uint32_t>(), bd_acc.as<uint8_t>(), BK, V, BW, &bp_ws, &bq_ws,
                bd_ab.as<uint16_t>(), bd_slots.as<int32_t>(), ACTIVE_BLOCKS, false);
        });
        cudaEventDestroy(be0);
        cudaEventDestroy(be1);
        std::printf("[BENCH] B=%d (K_total=%d, W_total=%d) full V=%d vs subset S=%d:\n", B, BK, BW, V, S);
        std::printf("        sample_logits (B=%d): full=%.1f us | sub=%.1f us (%.2fx)\n",
                    B, bsamp_full, bsamp_sub, bsamp_full / std::max(bsamp_sub, 0.01f));
        std::printf("        spec_verify   (B=%d): full=%.1f us | sub=%.1f us (%.2fx)\n",
                    B, bver_full, bver_sub, bver_full / std::max(bver_sub, 0.01f));
    }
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
    constexpr int TRIALS_PER_SEQ = 40000;

    std::mt19937 rng(20261229);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Distinct, unsorted active block pairs per sequence (4 sequences cover all 8 blocks disjointly!).
    const uint16_t seq_active[4][ACTIVE_BLOCKS] = {
        {2u, 0u}, // seq 0: blocks {0, 2}
        {5u, 3u}, // seq 1: blocks {3, 5}
        {7u, 1u}, // seq 2: blocks {1, 7}
        {4u, 6u}, // seq 3: blocks {4, 6}
    };
    const int32_t slots_b2[2] = {3, 1};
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

    for (int B : {2, 4}) {
        const int32_t* slots = (B == 2) ? slots_b2 : slots_b4;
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
        std::vector<fp16> r_q(static_cast<size_t>(R_Q_SLOTS) * SM, __ushort_as_half(0x7E00u)); // NaN poison!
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
    auto make_bt = [](int seq_idx) {
        std::vector<int32_t> bt(8);
        for (int b = 0; b < 8; ++b) bt[b] = seq_idx * 8 + b;
        return bt;
    };
    auto prefill_seq = [&](MiniQwen4Model& m, uint64_t sid, const std::vector<uint32_t>& pr,
                           const std::vector<int32_t>& bt, PerfuseCudaSamplingParams sp) -> uint32_t {
        const size_t P = pr.size();
        std::vector<uint32_t> pos(P);
        std::vector<int32_t> slots(P);
        for (size_t i = 0; i < P; ++i) {
            pos[i] = static_cast<uint32_t>(i);
            slots[i] = bt[i / m.block_size] * static_cast<int32_t>(m.block_size) + static_cast<int32_t>(i % m.block_size);
        }
        uint32_t qs[2] = {0u, static_cast<uint32_t>(P)};
        uint32_t ctx[1] = {static_cast<uint32_t>(P)};
        uint32_t si[1] = {static_cast<uint32_t>(P - 1)};
        uint32_t ticket = 0, tok = 0;
        require_api(perfuse_cuda_submit_step(
            m.handle, pr.data(), P, nullptr, 0, pos.data(), P, slots.data(), P,
            qs, 2, ctx, 1, &sid, 1, bt.data(), bt.size(), static_cast<uint32_t>(bt.size()),
            si, 1, &sid, 1, &sp, 1, nullptr, 0, &ticket), "Test 11 prefill submit");
        require_api(perfuse_cuda_collect_step(m.handle, ticket, &tok, 1), "Test 11 prefill collect");
        return tok;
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
        model.build(true, false, 4, true, 512, 2, 256);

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
        model_graph.build(true, false, 4, true, 512, 2, 16);

        setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
        MiniQwen4Model model_eager;
        model_eager.build(true, false, 4, true, 512, 2, 16);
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
                res.tokens[s].push_back(prefill_seq(m, sid_base + s, prompts[s], bts[s], sps[s]));
                kv_pos[s] = static_cast<uint32_t>(prompts[s].size());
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

        // I4.6: B = 8, W = 7 (T = 64) boundary batch (max graph batch & max MTP draft width).
        {
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            MiniQwen4Model mg8;
            mg8.build(true, false, 4, true, 512, 2, 16, 256, 64, 4, 64);

            setenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH", "1", 1);
            MiniQwen4Model me8;
            me8.build(true, false, 4, true, 512, 2, 16, 256, 64, 4, 64);
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");

            auto run_b8 = [&](MiniQwen4Model& m, uint64_t sid_base, bool stoch) -> RunRes {
                constexpr int B8 = 8;
                constexpr uint32_t W7 = 7u;
                RunRes res;
                res.tokens.resize(B8);
                res.counts.resize(B8);
                std::vector<uint32_t> kv_pos(B8);
                std::vector<std::vector<int32_t>> bts(B8);
                std::vector<PerfuseCudaSamplingParams> sps(B8);
                for (int s = 0; s < B8; ++s) {
                    bts[s] = make_bt(s);
                    sps[s] = stoch
                        ? PerfuseCudaSamplingParams{0.7f, 0.9f, 20u, 8000u + static_cast<uint32_t>(s), 0.0f, 0.0f, 1.0f}
                        : PerfuseCudaSamplingParams{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
                    const auto& pr = prompts[s & 3];
                    res.tokens[s].push_back(prefill_seq(m, sid_base + s, pr, bts[s], sps[s]));
                    kv_pos[s] = static_cast<uint32_t>(pr.size());
                }
                for (int rd = 0; rd < 4; ++rd) {
                    std::vector<PerfuseCudaSpecSeq> seqs(B8);
                    std::vector<int32_t> flat_bt;
                    for (int s = 0; s < B8; ++s) {
                        seqs[s] = {sid_base + s, res.tokens[s].back(), kv_pos[s], kv_pos[s], W7,
                                   (s & 1) ? PERFUSE_CUDA_SPEC_PROPOSER_MTP : PERFUSE_CUDA_SPEC_PROPOSER_AUTO,
                                   static_cast<uint32_t>(flat_bt.size()), static_cast<uint32_t>(bts[s].size()), 0u, sps[s]};
                        flat_bt.insert(flat_bt.end(), bts[s].begin(), bts[s].end());
                    }
                    uint32_t rslot = 0;
                    std::vector<uint32_t> out_t(B8 * (W7 + 1)), out_c(B8), out_s(B8);
                    require_api(perfuse_cuda_submit_speculative_round(
                        m.handle, seqs.data(), B8, flat_bt.data(), flat_bt.size(), nullptr, 0, &rslot), "11b B8 submit");
                    require_api(perfuse_cuda_collect_speculative_round(
                        m.handle, rslot, out_t.data(), out_t.size(), out_c.data(), B8, out_s.data(), B8), "11b B8 collect");
                    for (int s = 0; s < B8; ++s) {
                        uint32_t A = out_c[s];
                        require(A >= 1 && A <= W7 + 1, "11b B8 invalid A");
                        res.counts[s].push_back(A);
                        for (uint32_t k = 0; k < A; ++k) res.tokens[s].push_back(out_t[s * (W7 + 1) + k]);
                        kv_pos[s] += A;
                    }
                }
                for (int s = 0; s < B8; ++s) perfuse_cuda_release_seq(m.handle, sid_base + s);
                return res;
            };

            for (bool stoch : {false, true}) {
                auto [c0, r0] = read_stats();
                auto rg = run_b8(mg8, stoch ? 7200ULL : 7100ULL, stoch);
                auto [c1, r1] = read_stats();
                require(c1 > c0 && r1 > r0, "11b B=8 W=7 must capture and replay batch graphs");
                auto re = run_b8(me8, stoch ? 7200ULL : 7100ULL, stoch);
                require(rg.tokens == re.tokens && rg.counts == re.counts,
                        "11b B=8 W=7 (T=64) Graph vs Eager mismatch!");
            }
        }
        std::printf("[PASS] Test 11b: B=2/4/8 batched CUDA Graph capture/replay == eager bit-exact (permuted slots, partial pen, mixed T, S->V->S, sparse straddle, EOS trunc, pending fast-fail, B=8 W=7)\n");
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
            m.build(true, false, 4, true, 512, 2, 256, 2048, 256, 2, 32);
            unsetenv("PERFUSE_DISABLE_BATCH_SPEC_GRAPH");
            require_api(perfuse_cuda_configure_qwen4_hidden_export(m.handle, (1ULL << 0) | (1ULL << 1)),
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
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(
                    m.handle, 0, exp_l0.data(), exp_l0.size(), &rows0), "11c copy l0");
                require_api(perfuse_cuda_qwen4_copy_exported_hidden(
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

} // namespace

int main() {
    try {
        test_lossless_rejection_sampling();
        test_vision_safe_ngram_history();
        test_end_to_end_speculative();
        test_subset_draft_head_lossless();
        test_fast_topk_exact_equivalence();
        test_gpu_penalties_kernels();
        test_c1_c2_i4_regressions();
        test_dense_penalty_slot_and_seeding();
        test_batched_subset_draft_head_lossless();
        test_batched_subset_and_graphs_end_to_end();
        bench_sampling_and_verify_248k();
        std::printf("ALL GENERAL SPECULATIVE DECODING TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
