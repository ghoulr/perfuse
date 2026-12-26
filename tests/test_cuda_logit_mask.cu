/*
Standalone verification suite for CUDA logit masking (pkg/backend_cuda/csrc/logit_mask.cuh)
and its integration with sample_logits_kernel (pkg/backend_cuda/csrc/sampling.cuh).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target check_logit_mask
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_logit_mask
*/

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

struct alignas(16) Bf16x8 {
    __nv_bfloat162 v[4];
};
struct alignas(16) F16x8 {
    __half2 v[4];
};
template <class T>
using Pack8 = std::conditional_t<std::is_same_v<T, __half>, F16x8, Bf16x8>;
__device__ inline float2 unpack2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ inline float2 unpack2(__half2 v) { return __half22float2(v); }

#include "logit_mask.cuh"
#include "sampling.cuh"

namespace {

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

template <class T>
T from_float(float x) {
    if constexpr (std::is_same_v<T, __half>) return __float2half(x);
    else return __float2bfloat16(x);
}

template <class T>
float to_float(T x) {
    if constexpr (std::is_same_v<T, __half>) return __half2float(x);
    else return __bfloat162float(x);
}

template <class T>
const char* type_name() {
    if constexpr (std::is_same_v<T, __half>) return "FP16";
    else return "BF16";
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
    void upload(const std::vector<T>& v) {
        size_t n = v.size() * sizeof(T);
        if (n > bytes) alloc(n);
        if (n > 0) check_cuda(cudaMemcpy(ptr, v.data(), n, cudaMemcpyHostToDevice), "upload");
    }
    template <typename T>
    std::vector<T> download(size_t count) const {
        std::vector<T> out(count);
        if (count > 0) {
            check_cuda(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "download");
        }
        return out;
    }
    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

void set_bit(std::vector<uint32_t>& masks, size_t base_word, uint32_t tok) {
    masks[base_word + (tok >> 5)] |= (1u << (tok & 31));
}

template <class T>
void test_mixed_batch_and_zero_guard(int vocab_size) {
    const int NS = 4;
    const int mask_words = (vocab_size + 31) / 32;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
    std::vector<T> h_logits(static_cast<size_t>(NS) * vocab_size);
    for (auto& x : h_logits) x = from_float<T>(dist(rng));

    // Plant clear winners in each row.
    // Row 0 (constrained): raw winner = 7 (masked out), allowed winner = vocab_size - 3
    h_logits[0 * vocab_size + 7] = from_float<T>(30.0f);
    h_logits[0 * vocab_size + (vocab_size - 3)] = from_float<T>(12.0f);
    h_logits[0 * vocab_size + 19] = from_float<T>(8.0f);

    // Row 1 (unconstrained, offset = -1): raw winner = 13 must stay untouched
    h_logits[1 * vocab_size + 13] = from_float<T>(25.0f);

    // Row 2 (all-zero mask with dirty tail bits beyond vocab_size): must NOT turn into -inf / NaN
    h_logits[2 * vocab_size + 31] = from_float<T>(18.0f);

    // Row 3 (single allowed token with very low negative logit): must pick that token
    h_logits[3 * vocab_size + 0] = from_float<T>(40.0f);
    h_logits[3 * vocab_size + 42] = from_float<T>(-15.0f);

    std::vector<T> orig_row1(h_logits.begin() + vocab_size, h_logits.begin() + 2 * vocab_size);
    std::vector<T> orig_row2(h_logits.begin() + 2 * vocab_size, h_logits.begin() + 3 * vocab_size);

    // 3 mask rows packed for seqs 0, 2, 3 (seq 1 has offset -1)
    std::vector<uint32_t> h_masks(static_cast<size_t>(3) * mask_words, 0u);
    std::vector<int32_t> h_offsets = {0, -1, mask_words, 2 * mask_words};

    // Row 0 mask: allow {19, vocab_size - 3}
    set_bit(h_masks, 0, 19);
    set_bit(h_masks, 0, static_cast<uint32_t>(vocab_size - 3));

    // Row 2 mask: all zeros inside [0, vocab_size), set padding bits beyond vocab_size if any!
    const int tail_bits = vocab_size & 31;
    if (tail_bits > 0) {
        h_masks[mask_words + (vocab_size >> 5)] = ~((1u << tail_bits) - 1u);
    }

    // Row 3 mask: allow only {42}
    set_bit(h_masks, 2 * mask_words, 42);

    DevBuf d_logits, d_masks, d_offsets, d_params, d_out;
    d_logits.upload(h_logits);
    d_masks.upload(h_masks);
    d_offsets.upload(h_offsets);

    perfuse_logit_mask::apply_logit_mask_kernel<T><<<NS, 256>>>(
        d_logits.as<T>(), d_masks.as<uint32_t>(), d_offsets.as<int32_t>(), NS, vocab_size);
    check_cuda(cudaGetLastError(), "apply_logit_mask_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync apply_logit_mask_kernel");

    auto after = d_logits.download<T>(h_logits.size());

    // Verify Row 0: only 19 and vocab_size - 3 finite; everything else -inf
    for (int v = 0; v < vocab_size; ++v) {
        float val = to_float(after[v]);
        if (v == 19 || v == vocab_size - 3) {
            require(std::isfinite(val), "row0 allowed token must stay finite");
        } else {
            require(std::isinf(val) && val < 0.0f, "row0 disallowed token must be -inf");
        }
    }
    // Verify Row 1 untouched
    for (int v = 0; v < vocab_size; ++v) {
        require(to_float(after[vocab_size + v]) == to_float(orig_row1[v]), "row1 unconstrained must be untouched");
    }
    // Verify Row 2 (all-zero mask): every logit in [0, vocab_size) is -inf (never degrades to unconstrained!)
    for (int v = 0; v < vocab_size; ++v) {
        float val = to_float(after[2 * vocab_size + v]);
        require(std::isinf(val) && val < 0.0f, "row2 all-zero mask must set all logits to -inf");
    }
    // Verify Row 3: only token 42 finite
    for (int v = 0; v < vocab_size; ++v) {
        float val = to_float(after[3 * vocab_size + v]);
        if (v == 42) {
            require(std::isfinite(val), "row3 single allowed token must stay finite");
        } else {
            require(std::isinf(val) && val < 0.0f, "row3 disallowed token must be -inf");
        }
    }

    // Greedy sampling check
    std::vector<GpuSamplingParams> h_params(NS, GpuSamplingParams{12345ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f});
    d_params.upload(h_params);
    d_out.alloc(NS * sizeof(uint32_t));
    sample_logits_kernel<T><<<NS, 256>>>(d_logits.as<T>(), d_params.as<GpuSamplingParams>(), d_out.as<uint32_t>(), NS, vocab_size);
    check_cuda(cudaGetLastError(), "sample_logits_kernel(greedy)");
    check_cuda(cudaDeviceSynchronize(), "sync greedy");
    auto ids = d_out.download<uint32_t>(NS);
    require(ids[0] == static_cast<uint32_t>(vocab_size - 3), "greedy row0 must pick highest allowed token");
    require(ids[1] == 13u, "greedy row1 unconstrained must pick 13");
    require(ids[2] == 0u, "greedy row2 all-zero mask must not degrade to unmasked argmax 31");
    require(ids[3] == 42u, "greedy row3 must pick single allowed negative-logit token 42");

    // Stochastic sampling (T > 0, top_k > num_allowed, top_p = 1.0 and top_p = 0.9) across 64 steps!
    for (uint64_t step = 0; step < 64; ++step) {
        std::vector<GpuSamplingParams> sp = {
            {777ULL, step, 1.2f, 1.0f, 50u, 0.0f, 0.0f, 1.0f},      // Row 0: 2 allowed, top_k=50, top_p=1.0
            {888ULL, step, 0.8f, 0.9f, 40u, 0.0f, 0.0f, 1.0f},      // Row 1: unconstrained
            {999ULL, step, 1.0f, 0.95f, 20u, 0.0f, 0.0f, 1.0f},     // Row 2: all -inf row must stay finite-safe (deterministic fallback 0, no NaN)
            {555ULL, step, 1.5f, 1.0f, 100u, 0.0f, 0.0f, 1.0f},     // Row 3: 1 allowed, top_k=100, top_p=1.0
        };
        d_params.upload(sp);
        sample_logits_kernel<T><<<NS, 256>>>(d_logits.as<T>(), d_params.as<GpuSamplingParams>(), d_out.as<uint32_t>(), NS, vocab_size);
        check_cuda(cudaGetLastError(), "sample_logits_kernel(stochastic)");
        auto sids = d_out.download<uint32_t>(NS);
        require(sids[0] == 19u || sids[0] == static_cast<uint32_t>(vocab_size - 3),
                "stochastic row0 sampled forbidden token " + std::to_string(sids[0]));
        require(sids[1] < static_cast<uint32_t>(vocab_size), "stochastic row1 out of range");
        require(sids[2] == 0u, "stochastic row2 all -inf must deterministically return fallback 0 without NaN");
        require(sids[3] == 42u, "stochastic row3 must always pick single allowed token 42, got " + std::to_string(sids[3]));
    }

    std::printf("[PASS] %s mixed batch + zero guard + greedy/T>0 sampling (V=%d)\n", type_name<T>(), vocab_size);
}

template <class T>
void test_qwen4_vocab_scale() {
    // Full Qwen4 vocab size: 248,320
    const int V = 248320;
    const int mask_words = (V + 31) / 32;
    std::vector<T> h_logits(V);
    for (int i = 0; i < V; ++i) {
        h_logits[i] = from_float<T>(static_cast<float>((i % 97) - 48) * 0.1f);
    }
    // Huge disallowed peak vs modest allowed peak near the very end of the vocab
    h_logits[100] = from_float<T>(50.0f);
    const std::set<uint32_t> allowed = {0u, 31u, 32u, 12345u, 248058u, 248319u};
    h_logits[248058] = from_float<T>(3.5f);
    h_logits[248319] = from_float<T>(2.0f);

    std::vector<uint32_t> h_masks(mask_words, 0u);
    for (uint32_t id : allowed) set_bit(h_masks, 0, id);
    std::vector<int32_t> h_offsets = {0};

    DevBuf d_logits, d_masks, d_offsets, d_params, d_out;
    d_logits.upload(h_logits);
    d_masks.upload(h_masks);
    d_offsets.upload(h_offsets);
    d_out.alloc(sizeof(uint32_t));

    perfuse_logit_mask::apply_logit_mask_kernel<T><<<1, 256>>>(
        d_logits.as<T>(), d_masks.as<uint32_t>(), d_offsets.as<int32_t>(), 1, V);
    check_cuda(cudaGetLastError(), "apply_logit_mask_kernel(248320)");

    std::vector<GpuSamplingParams> greedy = {{1ULL, 0ULL, 0.0f, 1.0f, 0u, 0.0f, 0.0f, 1.0f}};
    d_params.upload(greedy);
    sample_logits_kernel<T><<<1, 256>>>(d_logits.as<T>(), d_params.as<GpuSamplingParams>(), d_out.as<uint32_t>(), 1, V);
    check_cuda(cudaGetLastError(), "sample_logits_kernel(248320 greedy)");
    auto out = d_out.download<uint32_t>(1);
    require(out[0] == 248058u, "248320 greedy expected 248058, got " + std::to_string(out[0]));

    for (uint64_t step = 0; step < 32; ++step) {
        std::vector<GpuSamplingParams> sp = {{4242ULL, step, 1.0f, 0.95f, 32u, 0.0f, 0.0f, 1.0f}};
        d_params.upload(sp);
        sample_logits_kernel<T><<<1, 256>>>(d_logits.as<T>(), d_params.as<GpuSamplingParams>(), d_out.as<uint32_t>(), 1, V);
        auto s = d_out.download<uint32_t>(1);
        require(allowed.count(s[0]) == 1, "248320 stochastic sampled disallowed token " + std::to_string(s[0]));
    }
    std::printf("[PASS] %s Qwen4-scale V=%d masking + sampling\n", type_name<T>(), V);
}

} // namespace

int main() {
    try {
        test_mixed_batch_and_zero_guard<__half>(100);
        test_mixed_batch_and_zero_guard<__half>(1024);
        test_mixed_batch_and_zero_guard<__nv_bfloat16>(100);
        test_mixed_batch_and_zero_guard<__nv_bfloat16>(1024);
        test_qwen4_vocab_scale<__half>();
        test_qwen4_vocab_scale<__nv_bfloat16>();
        std::printf("ALL CUDA LOGIT MASK TESTS PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
