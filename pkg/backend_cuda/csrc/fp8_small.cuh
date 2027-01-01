#pragma once

#include "mma.cuh"
#include <cuda_bf16.h>

namespace fp8_small {

__device__ __forceinline__ uint4 load(const uint4* ptr) {
    uint4 r;
    cuda_mma::ldmatrix_x4(r.x, r.y, r.z, r.w, ptr);
    return r;
}

__device__ __forceinline__ void mma(float (&d)[4], uint4 a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// One CTA per 16 padded rows and eight output channels. Match SM89 non-fast
// accumulation: four MMAs per group, then add the FP32 groups in K order.
template<int Warps, int Steps>
__global__ void project(const uint8_t* x, const uint8_t* w, const float* scale,
                        __nv_bfloat16* out, int n, int k) {
    union Scratch {
        uint4 tile[24][8];
        float partial[Steps][128];
    };
    __shared__ Scratch scratch[Warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int col = lane % 8, channel = blockIdx.x * 8;
    auto& tile = scratch[warp].tile;
    w += size_t(channel) * k;
    float dot[Steps][4] = {};
    #pragma unroll
    for (int t = 0; t < Steps; ++t) {
        int group = t * Warps + warp;
        if (group >= k / 128) break;
        // The same XOR permutation makes both the 16-byte copies and the
        // subsequent matrix loads bank-conflict free.
        #pragma unroll
        for (int i = 0; i < 24; i += 4) {
            int row = i + lane / 8;
            const uint8_t* src = (row < 16 ? x : w) + (row % 16) * k + group * 128 + col * 16;
            uint32_t dst = cuda_mma::smem_u32(&tile[row][col ^ (row % 8)]);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
        }
        cuda_mma::cp_async_commit();
        cuda_mma::cp_async_wait<0>();
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            auto b = load(&tile[16 + col][(i + lane / 8) ^ col]);
            auto a = tile[lane % 16];
            mma(dot[t], load(&a[(i + lane / 16) ^ col]), b.x, b.y);
            mma(dot[t], load(&a[(i + 2 + lane / 16) ^ col]), b.z, b.w);
        }
        __syncwarp();
    }

    // Each warp reuses its own staging area before the CTA-wide reduction.
    #pragma unroll
    for (int t = 0; t < Steps; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) scratch[warp].partial[t][j * 32 + lane] = dot[t][j];
    }
    __syncthreads();
    if (warp < 4) {
        float sum = 0;
        #pragma unroll 8
        for (int g = 0; g < k / 128; ++g) sum += scratch[g % Warps].partial[g / Warps][threadIdx.x];
        int row = lane / 4 + (warp / 2) * 8;
        int j = channel + (lane % 4) * 2 + warp % 2;
        out[row * n + j] = __float2bfloat16_rn(sum * *scale);
    }
}

inline void launch(cudaStream_t stream, const uint8_t* x, const uint8_t* w, const float* scale,
                   __nv_bfloat16* out, int n, int k) {
    if (k <= 6144) project<4, 12><<<n / 8, 128, 0, stream>>>(x, w, scale, out, n, k);
    else project<16, 6><<<n / 8, 512, 0, stream>>>(x, w, scale, out, n, k);
}

} // namespace fp8_small
