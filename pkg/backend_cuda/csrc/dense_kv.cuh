#pragma once

#include "qwen4_kv.cuh"

namespace dense_kv {

// Same H32 groups as Qwen4, four groups per 128-dimensional head.
struct alignas(8) Tile {
    uint32_t packed[16];
    __half scales[4];
};
static_assert(sizeof(Tile) == 72);

struct Plane {
    void* base;
    int row_bytes;
    void* gpu = nullptr;
    const int32_t* map = nullptr;
    int blocks = 0;
    void* scratch = nullptr;

    struct Page {
        void* data;
        void* hot;

        __device__ const void* read() const { return hot ? hot : data; }
    };

    // Host pages are authoritative. Verifier scratch follows the logical pool in
    // the page table but never participates in promotion or prefix migration.
    __device__ Page page(int block, int heads) const {
        const size_t stride = size_t(heads) * 16 * row_bytes;
        if (map && block >= blocks)
            return {static_cast<char*>(scratch) + (block - blocks) * stride, nullptr};
        const int slot = map ? map[block] : -1;
        return {static_cast<char*>(base) + block * stride,
                slot >= 0 ? static_cast<char*>(gpu) + slot * stride : nullptr};
    }

    // The verifier copies either packed INT4 or native rows, never a whole shared page.
    __device__ void copy(int src, int dst, int heads, int count) const {
        const auto* from = static_cast<const uint2*>(page(src / 16, heads).read());
        const auto to = page(dst / 16, heads);
        const int units = row_bytes / sizeof(uint2), span = count * units;
        for (int i = threadIdx.x; i < heads * span; i += blockDim.x) {
            int idx = (i / span) * 16 * units + i % span;
            const auto value = from[idx + (src % 16) * units];
            idx += (dst % 16) * units;
            static_cast<uint2*>(to.data)[idx] = value;
            if (to.hot) static_cast<uint2*>(to.hot)[idx] = value;
        }
    }

    __device__ void write(int slot, int head, int heads, int group, float value) const {
        const auto dst = page(slot / 16, heads);
        const int index = head * 16 + slot % 16;
        qwen4_kv::quantize_write_group32(value, static_cast<Tile*>(dst.data) + index, group, threadIdx.x,
                                       dst.hot ? static_cast<Tile*>(dst.hot) + index : nullptr);
    }

    template<class T>
    __device__ Pack8<T> load(int block, int head, int heads, int row, int word) const {
        const auto& tile = static_cast<const Tile*>(page(block, heads).read())[head * 16 + row];
        const uint32_t bits = tile.packed[word];
        const float scale = __half2float(tile.scales[word / 4]) * 0.125f;
        Pack8<T> out;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair = bits >> (8 * i);
            out.v[i] = pack2<T>(((pair & 15) - 7.5f) * scale, (((pair >> 4) & 15) - 7.5f) * scale);
        }
        return out;
    }
};

// Each MMA lane holds four adjacent pairs of a group, interleaved over four lanes.
__device__ inline void unrotate(float (&acc)[16][4]) {
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float v[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = acc[g * 4 + i / 2][2 * r + i % 2];
            qwen4_kv::hadamard32_8x4(v, threadIdx.x, qwen4_kv::INV_SQRT32);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[g * 4 + i / 2][2 * r + i % 2] = v[i];
        }
    }
}

} // namespace dense_kv
