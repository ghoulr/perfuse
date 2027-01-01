#pragma once

#include "mma.cuh"

namespace bf16_small {

using bf16 = __nv_bfloat16;

// A warp streams two 16x128 panels per stage. Swizzle 16-byte vectors so
// ldmatrix can read eight rows without bank conflicts.
struct alignas(16) Stage {
    bf16 x[16*128], w[16*128];
};

__device__ __forceinline__ int offset(int row, int vec) {
    return row*128 + (row ^ vec)*8;
}

__device__ __forceinline__ void load(Stage& dst, const bf16* x, const bf16* w, int k) {
    int vec = threadIdx.x % 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int row = 2*i + threadIdx.x/16;
        int src = row*k + vec*8;
        cuda_mma::cp_async_cg_16(dst.w + offset(row, vec), w + src);
        cuda_mma::cp_async_cg_16(dst.x + offset(row, vec), x + src);
    }
}

// One warp owns a 16x16 result. Keep the entire K chain in FP32 and add
// the BF16 residual only after the last MMA, before rounding once.
__global__ void residual(const bf16* __restrict__ x, const bf16* __restrict__ w,
                         bf16* __restrict__ y, int n, int k) {
    __shared__ Stage ring[3];
    x += blockIdx.y*16*k;
    w += size_t(blockIdx.x)*16*k;
    y += blockIdx.y*16*n + blockIdx.x*16;
    float acc[2][4] = {};
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        load(ring[j], x + j*128, w + j*128, k);
        cuda_mma::cp_async_commit();
    }
    for (int j = 0; j < k/128; ++j) {
        int next = (j+2)*128;
        if (next < k) load(ring[(j+2)%3], x + next, w + next, k);
        cuda_mma::cp_async_commit();
        cuda_mma::cp_async_wait<2>();
        __syncwarp();
        const Stage& s = ring[j%3];
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int pos = offset(threadIdx.x%16, p*2 + threadIdx.x/16);
            uint32_t a[4], b[4];
            cuda_mma::ldmatrix_x4(a[0], a[1], a[2], a[3], s.x + pos);
            cuda_mma::ldmatrix_x4(b[0], b[1], b[2], b[3], s.w + pos);
            mma_m16n8k16<bf16>(acc[0], a, b[0], b[2]);
            mma_m16n8k16<bf16>(acc[1], a, b[1], b[3]);
        }
        __syncwarp();
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto* dst = reinterpret_cast<__nv_bfloat162*>(
                y + (threadIdx.x/4 + 8*i)*n + 2*(threadIdx.x%4) + 8*j);
            float2 r = __bfloat1622float2(*dst);
            *dst = __floats2bfloat162_rn(acc[j][2*i] + r.x, acc[j][2*i+1] + r.y);
        }
    }
}

} // namespace bf16_small
