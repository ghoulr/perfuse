#pragma once

#include "gpu_compat.cuh"
#include <cstdint>
#include <type_traits>

template<class T>
__device__ __forceinline__ uint16_t to_ordered(T x) {
    constexpr bool half = std::is_same_v<T, __half>;
    constexpr uint16_t inf = half ? 0x7c00u : 0x7f80u;
    uint16_t raw;
    if constexpr (half) raw = __half_as_ushort(x);
    else raw = __bfloat16_as_ushort(x);
    if ((raw & 0x7FFFu) > inf) {
        raw = 0x8000u | inf; // map NaN to -inf
    } else if (raw == 0x8000u) {
        raw = 0x0000u; // normalize -0.0 to +0.0
    }
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

template<class T>
__device__ __forceinline__ float ordered_to_float(uint16_t ord) {
    uint16_t raw = (ord & 0x8000u) ? static_cast<uint16_t>(ord & 0x7FFFu) : static_cast<uint16_t>(~ord);
    if constexpr (std::is_same_v<T, __half>) return __half2float(__ushort_as_half(raw));
    else return __bfloat162float(__ushort_as_bfloat16(raw));
}
