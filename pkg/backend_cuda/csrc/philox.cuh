#pragma once

#include "gpu_compat.cuh"
#include <cstdint>

struct UniformPairF64 {
    double u0;
    double u1;
};

// Philox4x32-10 uniform pair in [0, 1) keyed by (seed, step, domain_and_slot).
__device__ __forceinline__ UniformPairF64 philox_uniform_f64_pair_domain(
    uint64_t seed, uint64_t step, uint32_t domain_and_slot
) {
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = domain_and_slot;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    constexpr double inv2p53 = 1.0 / 9007199254740992.0;
    uint64_t u53_0 = (static_cast<uint64_t>(c0) << 21) | (c1 >> 11);
    uint64_t u53_1 = (static_cast<uint64_t>(c2) << 21) | (c3 >> 11);
    return {static_cast<double>(u53_0) * inv2p53, static_cast<double>(u53_1) * inv2p53};
}

__device__ __forceinline__ UniformPairF64 philox_uniform_f64_pair(uint64_t seed, uint64_t step) {
    return philox_uniform_f64_pair_domain(seed, step, 0x9E3779B9u);
}

__device__ __forceinline__ double philox_uniform_f64(uint64_t seed, uint64_t step) {
    return philox_uniform_f64_pair(seed, step).u0;
}
