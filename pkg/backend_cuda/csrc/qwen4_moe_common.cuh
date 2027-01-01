#pragma once

#include "qwen4_mma.cuh"

// Shared by the small-batch EXL3 and FITQ routed expert kernels.
namespace qwen4 {

__device__ __forceinline__ float4 moe_small_ldcg_f4(const float* p) {
    return perfuse_ld_global_cg_f4(p);
}

__device__ __forceinline__ uint64_t moe_small_l2_evict_first() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void moe_small_cp_async_cg_16_evict(
    void* smem_ptr, const void* gmem_ptr, uint64_t policy
) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_ptr), "l"(policy) : "memory");
#else
    (void)policy;
    cp_async_cg_16(smem_ptr, gmem_ptr);
#endif
}

__device__ __forceinline__ int32_t moe_small_atomic_inc_acq_rel(int32_t* p) {
    return perfuse_atomic_add_acq_rel_i32(p, 1);
}

__device__ __forceinline__ int moe_small_unpack_item(uint64_t pk, int idx) {
    return static_cast<int>((pk >> (idx * 7)) & 127u);
}

template<int GROUP_MODE, int MAX_CNT>
__device__ __forceinline__ bool moe_small_group_warp(
    const int32_t* __restrict__ topk_idx, int M, int g, int lane,
    int& out_e, int& out_cnt, uint64_t& out_items_pk, int& out_total_groups
) {
    static_assert(GROUP_MODE == 0 || GROUP_MODE == 1);
    // Each lane covers one item per 32-item segment. Within each
    // expert, start a new group every MAX_CNT occurrences.
    const uint32_t lower = (1u << lane) - 1u;
    const int e0 = lane < M ? topk_idx[lane] : -1;
    const uint32_t mask0 = __match_any_sync(0xffffffffu, e0);
    const bool head0 = lane < M && __popc(mask0 & lower) % MAX_CNT == 0;
    const uint32_t heads0 = __ballot_sync(0xffffffffu, head0);
    const int n0 = __popc(heads0);
    int e1 = -1;
    uint32_t heads1 = 0;
    if constexpr (GROUP_MODE == 1) {
        e1 = lane + 32 < M ? topk_idx[lane + 32] : -1;
        const uint32_t mask1 = __match_any_sync(0xffffffffu, e1);
        // Qwen4 validates at most 512 experts. Intersect the nine
        // bit planes to find e1's matches in the first segment.
        uint32_t cross = 0xffffffffu;
        #pragma unroll
        for (int bit = 1; bit < 512; bit <<= 1) {
            uint32_t plane = __ballot_sync(0xffffffffu, e0 & bit);
            cross &= (e1 & bit) ? plane : ~plane;
        }
        int occ = __popc(cross) + __popc(mask1 & lower);
        heads1 = __ballot_sync(0xffffffffu, lane + 32 < M && occ % MAX_CNT == 0);
    }
    out_total_groups = n0 + __popc(heads1);
    if (g >= out_total_groups) return false;
    const bool upper = g >= n0;
    const uint32_t heads = upper ? heads1 : heads0;
    const int rank = upper ? g - n0 : g;
    const bool selected = ((heads >> lane) & 1u) && static_cast<int>(__popc(heads & lower)) == rank;
    const int first = __ffs(__ballot_sync(0xffffffffu, selected)) - 1;
    out_e = __shfl_sync(0xffffffffu, upper ? e1 : e0, first);
    uint64_t mask = __ballot_sync(0xffffffffu, e0 == out_e);
    if constexpr (GROUP_MODE == 1) {
        mask |= static_cast<uint64_t>(__ballot_sync(0xffffffffu, e1 == out_e)) << 32;
    }
    mask &= ~0ull << (first + (upper ? 32 : 0));
    int cnt = 0;
    uint64_t pk = 0;
    #pragma unroll
    for (int i = 0; i < MAX_CNT; ++i) {
        if (!mask) break;
        pk |= static_cast<uint64_t>(__ffsll(static_cast<unsigned long long>(mask)) - 1) << (i * 7);
        ++cnt;
        mask &= mask - 1;
    }
    out_cnt = cnt;
    out_items_pk = pk;
    return true;
}

__device__ __forceinline__ float4 moe_small_reduce_down_row(
    const float* down_out, const float* wt, int t, int K, int outputs, int out_col
) {
    const float* rb = down_out + static_cast<size_t>(t) * K * outputs + out_col;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto add = [&](float w, float4 v) {
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
    };
    if (K == 8) {
        float ws[8];
        float4 vals[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) ws[k] = wt[k];
        #pragma unroll
        for (int k = 0; k < 8; ++k) vals[k] = perfuse_ld_global_cg_f4(rb + static_cast<size_t>(k) * outputs);
        #pragma unroll
        for (int k = 0; k < 8; ++k) add(ws[k], vals[k]);
    } else {
        for (int k = 0; k < K; ++k) add(wt[k], perfuse_ld_global_cg_f4(rb + static_cast<size_t>(k) * outputs));
    }
    return acc;
}

} // namespace qwen4
