#pragma once

#include "gpu_compat.cuh"

namespace attention {
struct TreePath {
    static constexpr int capacity = 16;
    int length, slots[capacity];
    uint32_t mask; // Physical slots visible to this query in its private page.
};

__device__ __forceinline__ uint32_t transpose(uint32_t v) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane >> 2;
    const int col_pair = lane & 3;
    const int src0 = (col_pair << 3) | (row >> 1);
    const uint32_t w0 = __shfl_sync(0xffffffffu, v, src0);
    const uint32_t w1 = __shfl_sync(0xffffffffu, v, src0 + 4);
    const int shift = (row & 1) << 4;
    return ((w0 >> shift) & 0xffffu) | (((w1 >> shift) & 0xffffu) << 16);
#else
    uint32_t r;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(v));
    return r;
#endif
}

// Keep each partition aligned to a 32-byte sector. Merging reads FP32
// numerators and softmax statistics, so only the final result is rounded.
struct alignas(32) Partial {
    float values[128], maximum, sum;
};

// Each MMA lane owns two rows and two columns per 8-key fragment.
// Keep log2 normalization and the unnormalized output in FP32 across tiles.
template<class T, int D>
struct OnlineSoftmax {
    static_assert(D == 64 || D == 72 || D == 128);
    static constexpr int DP = (D + 15) & ~15;
    float maxima[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    float acc[DP/8][4] = {};

    template<bool AllowEmpty = false, bool RoundScale = false, int Chunks, class Visible>
    __device__ __forceinline__ void update(float scores[][4], uint32_t (&p)[Chunks][4], Visible visible) {
        constexpr float scale = 1.44269504089f *
            (D == 128 ? 0.08838834764831845f : (D == 72 ? 0.11785113019775793f : 0.125f));
        const int col = (threadIdx.x & 3) * 2;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float maximum = maxima[r];
            #pragma unroll
            for (int n = 0; n < Chunks; ++n) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float& a = scores[2*n + j/2][2*r + j%2];
                    int key = n*16 + col + 8*(j/2) + j%2;
                    // Match masked tiles: an unmasked multiply can fuse with the
                    // subtraction of the softmax center when a chunk moves.
                    float scaled = RoundScale ? __fmul_rn(a, scale) : a * scale;
#if defined(__HIP_PLATFORM_AMD__)
                    // HIP can lower __fmul_rn to a contractible multiply.
                    if constexpr (RoundScale) asm volatile("" : "+v"(scaled));
#endif
                    a = visible(r, key) ? scaled : -INFINITY;
                    maximum = fmaxf(maximum, a);
                }
            }
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 1));
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, 2));
            // A split with no visible keys must keep a finite zero numerator.
            float center = AllowEmpty && maximum == -INFINITY ? 0.f : maximum;
            float factor = exp2f(maxima[r] - center);
            maxima[r] = maximum;
            float sum = 0.f;
            #pragma unroll
            for (int n = 0; n < Chunks; ++n) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    float a = exp2f(scores[2*n+h][2*r] - center);
                    float b = exp2f(scores[2*n+h][2*r+1] - center);
                    sum += a + b;
                    auto value = pack2<T>(a, b);
                    p[n][2*h+r] = pair_bits(value.x, value.y);
                }
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sums[r] = factor * sums[r] + sum;
            #pragma unroll
            for (int j = 0; j < D/8; ++j) {
                acc[j][2*r] *= factor;
                acc[j][2*r+1] *= factor;
            }
        }
    }

    __device__ __forceinline__ void store(T* out, int start, int end, int stride) const {
        int row = (threadIdx.x & 31) / 4, col = (threadIdx.x & 3) * 2;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int t = start + row + 8*r;
            if (t >= end) continue;
            float inv = 1.f / sums[r];
            auto* dst = reinterpret_cast<uint32_t*>(out + size_t(t)*stride + col);
            #pragma unroll
            for (int j = 0; j < D/8; ++j) {
                auto value = pack2<T>(acc[j][2*r]*inv, acc[j][2*r+1]*inv);
                dst[j*4] = pair_bits(value.x, value.y);
            }
        }
    }
};

// One warp owns 16 queries. Stream 16 keys per iteration, applying the
// causal mask before the online softmax.
template<bool Verify = false, int Group = 1, class T>
__device__ __forceinline__ void tile(const T* query, const T* keys, const T* values, T* out,
                                     int base, int end, int past, int limit, int stride,
                                     const int32_t* table, int kv_heads,
                                     const TreePath* paths = nullptr, Partial* partials = nullptr) {
    constexpr int D = 128, fragments = D/8;
    const int row = threadIdx.x / 4, col = (threadIdx.x & 3)*2;
    int count = min(16, (end-base)*Group);
    query += size_t(base)*stride;
    if constexpr (!Verify) out += size_t(base)*stride;
    uint32_t q[fragments/2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int t = min(count-1, row + 8*r);
        const auto* x = reinterpret_cast<const uint32_t*>(query + size_t(t/Group)*stride + (t%Group)*D + col);
        #pragma unroll
        for (int j = 0; j < fragments; ++j) q[j/2][r+2*(j%2)] = x[j*4];
    }
    OnlineSoftmax<T, D> state;
    // Verification partitions the shared prefix across warps. A final
    // private page exposes exactly the ancestors of each query.
    int pages = (unsigned(limit)+15)/16;
    int step = Verify ? int(gridDim.y) : 1;
    for (int page = Verify ? int(blockIdx.y) : 0; page < pages + int(Verify); page += step) {
        bool extra = Verify && page == pages;
        int block = extra ? paths[0].slots[0]/16 : table[page];
        size_t kv = size_t(block)*16*kv_heads*D;
        kv += col;
        int last = extra ? 15 : limit-1-page*16;
        // A private page can contain pending outputs, new candidates and
        // holes. Clamp loads from the holes even though their logits are masked.
        uint32_t live = 0xffffu;
        if (extra && count/Group < 16) {
            live = __reduce_or_sync(0xffffffff, paths[min(int(threadIdx.x), count/Group-1)].mask);
        }
        auto safe = [&](int pos) {
            return extra && !(live & (1u << pos)) ? __ffs(live)-1 : min(pos, last);
        };
        float scores[2][4] = {};
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int kr = safe(row+8*h);
            const auto* k = reinterpret_cast<const uint32_t*>(keys + kv + kr*D);
            #pragma unroll
            for (int j = 0; j < fragments/2; ++j) mma_m16n8k16<T>(scores[h], q[j], k[8*j], k[8*j+4]);
        }
        uint32_t p[1][4];
        state.update(scores, p, [&](int r, int key) {
            if constexpr (Verify) {
                if (extra) return bool((paths[min(row+8*r, count-1)/Group].mask >> key) & 1u);
                return page*16 + key < limit;
            }
            return page*16 + key < past + min(count, row+8*r+1);
        });
        // Transpose each 8x8 V fragment in registers for the column-major MMA operand.
        const auto* v0 = reinterpret_cast<const uint32_t*>(values + kv + safe(row)*D);
        const auto* v1 = reinterpret_cast<const uint32_t*>(values + kv + safe(row+8)*D);
        #pragma unroll
        for (int j = 0; j < fragments; ++j) mma_m16n8k16<T>(state.acc[j], p[0], transpose(v0[4*j]), transpose(v1[4*j]));
    }
    if constexpr (!Verify) {
        state.store(out, 0, count, stride);
    } else {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            int t = row + r*8;
            if (t >= count) continue;
            size_t head = (size_t(t/Group)*gridDim.x+blockIdx.x)*Group + t%Group;
            auto& block = partials[head*gridDim.y+blockIdx.y];
            if (!col) {
                block.maximum = state.maxima[r]*0.69314718056f;
                block.sum = state.sums[r];
            }
            #pragma unroll
            for (int j = 0; j < fragments; ++j) {
                block.values[j*8+col] = state.acc[j][2*r];
                block.values[j*8+col+1] = state.acc[j][2*r+1];
            }
        }
    }
}

__device__ __forceinline__ void cp_async_cg(void* smem_ptr, const void* gmem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_cg_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__HIP_PLATFORM_AMD__)
    if (src_bytes >= 16) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else if (src_bytes <= 0) {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    } else {
        auto* dst = reinterpret_cast<uint8_t*>(smem_ptr);
        const auto* src = reinterpret_cast<const uint8_t*>(gmem_ptr);
        #pragma unroll
        for (int i = 0; i < 16; ++i) dst[i] = (i < src_bytes) ? src[i] : 0u;
    }
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wait_for_tile() {
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
    __syncthreads();
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = lane >> 2;
    const int col_pair = lane & 3;
    const uintptr_t p = reinterpret_cast<uintptr_t>(smem_ptr);
    auto load_m = [&](int m) -> uint32_t {
        const uintptr_t src_p = __shfl_sync(0xffffffffu, p, m * 8 + row);
        return reinterpret_cast<const uint32_t*>(src_p)[col_pair];
    };
    r0 = load_m(0);
    r1 = load_m(1);
    r2 = load_m(2);
    r3 = load_m(3);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    ldmatrix_x4(r0, r1, r2, r3, smem_ptr);
    r0 = transpose(r0);
    r1 = transpose(r1);
    r2 = transpose(r2);
    r3 = transpose(r3);
#else
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#endif
}

// Load 4 paged KV blocks (64 x 128 elements) into XOR-swizzled shared memory
// with 128 threads using coalesced 16-byte copies.
template<bool Masked, class T, bool Int4>
__device__ __forceinline__ void load_kv_tile(
    uint4 (*smem)[16], std::conditional_t<Int4, dense_kv::Plane, const T*> cache, const int32_t* table,
    int iter, int limit, int head, int kv_heads, const TreePath* path = nullptr) {
    const int tid = threadIdx.x;
    const int c = tid & 15;
    const int r_sub = tid >> 4;
    const int prefix = path ? limit - path->length : limit;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int page = iter * 4 + p;
        bool page_ok = !Masked || page*16 < prefix;
        int blk = page_ok ? table[page] : 0;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            int local_r = s * 8 + r_sub;
            int smem_r = p * 16 + local_r;
            int swiz_c = c ^ (smem_r & 7);
            const int pos = page * 16 + local_r;
            const bool valid = !Masked || pos < limit;
            int block = blk, row = local_r;
            if (Masked && path && valid && pos >= prefix) {
                // Private tree slots occupy the same causal positions as committed rows.
                const int slot = path->slots[pos - prefix];
                block = slot / 16;
                row = slot % 16;
            }
            auto* dst = &smem[smem_r][swiz_c];
            if constexpr (Int4) {
                auto pack = valid ? cache.template load<T>(block, head, kv_heads, row, c) : Pack8<T>{};
                *dst = reinterpret_cast<const uint4&>(pack);
            } else {
                const T* base = cache + (size_t(block) * kv_heads + head) * 16 * 128;
                const auto* src = reinterpret_cast<const uint4*>(base) + row * 16 + c;
                if constexpr (Masked) cp_async_cg_z(dst, src, valid ? 16 : 0);
                else cp_async_cg(dst, src);
            }
        }
    }
}

__device__ __forceinline__ void load_q_frags(uint32_t q[8][4], const uint4 (*smem)[16], int row_base, int lane) {
    const int g = lane >> 3;
    const int i = lane & 7;
    const int qr = row_base + ((g & 1) << 3) + i;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int qc = (2 * j + (g >> 1)) ^ i;
        ldmatrix_x4(q[j][0], q[j][1], q[j][2], q[j][3], &smem[qr][qc]);
    }
}

template<class T>
__device__ __forceinline__ void mma_qk_16(
    float scores[2][4], const uint32_t q[8][4], const uint4 (*smem_k)[16], int n_base, int lane) {
    const int g = lane >> 3;
    const int i = lane & 7;
    const int kr = n_base + ((g & 2) << 2) + i;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint32_t k0, k1, k2, k3;
        int kc = (2 * j + (g & 1)) ^ i;
        ldmatrix_x4(k0, k1, k2, k3, &smem_k[kr][kc]);
        mma_m16n8k16<T>(scores[0], q[j], k0, k1);
        mma_m16n8k16<T>(scores[1], q[j], k2, k3);
    }
}

template<class T>
__device__ __forceinline__ void mma_pv_16(
    float acc[16][4], const uint32_t p[4], const uint4 (*smem_v)[16], int n_base, int lane) {
    const int g = lane >> 3;
    const int i = lane & 7;
    const int vr = n_base + ((g & 1) << 3) + i;
    #pragma unroll
    for (int jp = 0; jp < 8; ++jp) {
        uint32_t v0, v1, v2, v3;
        int vc = (2 * jp + (g >> 1)) ^ i;
        ldmatrix_x4_trans(v0, v1, v2, v3, &smem_v[vr][vc]);
        mma_m16n8k16<T>(acc[2 * jp], p, v0, v1);
        mma_m16n8k16<T>(acc[2 * jp + 1], p, v2, v3);
    }
}

template<class T, int Group>
__device__ __forceinline__ void merge_prefill(T* out, int stride, int rows, const OnlineSoftmax<T, 128>& state,
                                               float scratch[4][16][128]) {
    constexpr int splits = 4 / Group;
    int tid = threadIdx.x, wid = tid / 32, row = tid % 32 / 4, col = tid % 4 * 2;
    // K/V storage can now hold the unnormalized results from each warp.
    __shared__ float s_max[4][16], s_sum[4][16];
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qr = row + r * 8;
        if (!col) {
            s_max[wid][qr] = state.maxima[r];
            s_sum[wid][qr] = state.sums[r];
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            scratch[wid][qr][j * 8 + col] = state.acc[j][2 * r];
            scratch[wid][qr][j * 8 + col + 1] = state.acc[j][2 * r + 1];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int g = 0; g < Group; ++g) {
        T* o_ptr = out + g * 128;
        const int w0 = g * splits;
        for (int r = 0; r < rows; ++r) {
            float g_max = -INFINITY;
            #pragma unroll
            for (int w = 0; w < splits; ++w) g_max = fmaxf(g_max, s_max[w0 + w][r]);
            float g_sum = 0.0f;
            float g_val = 0.0f;
            #pragma unroll
            for (int w = 0; w < splits; ++w) {
                if (s_sum[w0 + w][r] > 0.0f) {
                    float wt = exp2f(s_max[w0 + w][r] - g_max);
                    g_sum += s_sum[w0 + w][r] * wt;
                    g_val += scratch[w0 + w][r][tid] * wt;
                }
            }
            o_ptr[size_t(r) * stride + tid] = T(g_val / g_sum);
        }
    }
}

// Pad each sequence separately so partial query tiles never span requests.
template<int Rows>
__device__ __forceinline__ bool query_tile(const uint32_t* starts, int seqs, unsigned index,
                                            int& seq, int& base, int& end) {
    auto first = [&](int s) { return (starts[s] + size_t(s)*(Rows-1)) / Rows; };
    seq = 0;
    while (seq + 1 < seqs && first(seq + 1) <= index) ++seq;
    size_t offset = starts[seq] + (index - first(seq)) * Rows;
    end = int(starts[seq+1]);
    if (offset >= size_t(end)) return false;
    base = int(offset);
    return true;
}

// Share a 64-key tile across four warps. Long queries give each warp
// 16 query rows. For short queries, split the keys instead and optionally
// share the same tile between two adjacent GQA heads.
template<class T, int Rows, int Group = 1, bool Int4 = false, class Index = uint32_t>
__global__ void paged_prefill(const T* __restrict__ query,
                            std::conditional_t<Int4, dense_kv::Plane, const T*> keys,
                            std::conditional_t<Int4, dense_kv::Plane, const T*> values,
                            const Index* __restrict__ starts, const uint32_t* __restrict__ contexts,
                            const int32_t* __restrict__ tables, T* __restrict__ out,
                            int seqs, int kv_heads, int stride) {
    static_assert((Rows == 64 && Group == 1) || (Rows == 16 && (Group == 1 || Group == 2)));
    constexpr int splits = 64 / (Rows * Group);
    constexpr int chunks = 4 / splits;

    const int head_base = blockIdx.y * Group;
    const int heads = gridDim.y * Group;
    // Start at the longest causal tile to limit tail latency.
    const unsigned index = gridDim.x - 1 - blockIdx.x;
    int s, base, end;
    const TreePath* path = nullptr;
    if constexpr (std::is_same_v<Index, TreePath>) {
        s = index / (gridDim.x / seqs);
        base = index;
        end = base + 1;
        path = starts + base;
    } else if (!query_tile<Rows>(starts, seqs, index, s, base, end)) {
        return;
    }
    const int tile_tokens = min(Rows, end - base);
    const int past = int(contexts[s]) - (end - base);
    const int limit = past + (path ? path->length : tile_tokens);
    const int num_iters = (unsigned(limit) + 63) / 64;
    const int full_iters = past / 64;

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = lane >> 2;
    const int q_row = splits == 1 ? wid * 16 : 0;
    const int q_tile = wid / splits;
    const int k_split = wid % splits;
    const int q_stride = heads * 128;
    const int kv_head = head_base / (heads / kv_heads);
    const int32_t* table = tables + size_t(s) * stride;

    union Smem {
        struct {
            uint4 k[64][16];
            uint4 v[64][16];
        } kv;
        float acc[4][16][128];
    };
    __shared__ Smem smem;

    // Preload Q into the V tile before K is consumed.
    {
        const int c = tid & 15;
        const int r_sub = tid >> 4;
        #pragma unroll
        for (int g = 0; g < Group; ++g) {
            const T* q_ptr = query + (head_base + g) * 128;
            #pragma unroll
            for (int step = 0; step < Rows/8; ++step) {
                int local_r = step * 8 + r_sub;
                int smem_r = g * Rows + local_r;
                int tok = base + min(local_r, tile_tokens - 1);
                const uint4* src = reinterpret_cast<const uint4*>(q_ptr + size_t(tok) * q_stride);
                cp_async_cg(&smem.kv.v[smem_r][c ^ (smem_r & 7)], src + c);
            }
        }
        load_kv_tile<true, T, Int4>(smem.kv.k, keys, table, 0, limit, kv_head, kv_heads, path);
        cp_async_commit();
        wait_for_tile();
    }

    uint32_t q[8][4];
    load_q_frags(q, smem.kv.v, q_tile * 16, lane);
    __syncthreads();

    OnlineSoftmax<T, 128> state;

    // Keep the query and softmax accumulators in registers across tiles.
    auto run_step = [&](int iter, auto masked_tag) __attribute__((always_inline)) {
        constexpr bool Masked = decltype(masked_tag)::value;
        load_kv_tile<Masked, T, Int4>(smem.kv.v, values, table, iter, limit, kv_head, kv_heads, path);
        cp_async_commit();

        const int kv_sub = k_split * (chunks * 16);
        const int kv_start = iter * 64 + kv_sub;
        const bool warp_active = splits == 1 ? q_row < tile_tokens : !Masked || kv_start < limit;
        uint32_t p[chunks][4];
        if (warp_active) {
            float scores[2 * chunks][4] = {};
            #pragma unroll
            for (int n = 0; n < chunks; ++n) {
                mma_qk_16<T>(&scores[2 * n], q, smem.kv.k, kv_sub + n * 16, lane);
            }
            constexpr bool stable = Rows == 64 && std::is_same_v<T, __nv_bfloat16>;
            state.template update<Masked && (splits > 1), stable>(scores, p, [&](int r, int key) {
                int visible = path ? limit : past + min(tile_tokens, q_row + row + 8*r + 1);
                return !Masked || kv_start + key < visible;
            });
        }

        wait_for_tile();

        if (iter + 1 < num_iters) {
            if (!Masked && iter + 1 < full_iters) {
                load_kv_tile<false, T, Int4>(smem.kv.k, keys, table, iter + 1, limit, kv_head, kv_heads);
            } else {
                load_kv_tile<true, T, Int4>(smem.kv.k, keys, table, iter + 1, limit, kv_head, kv_heads, path);
            }
            cp_async_commit();
        }

        if (warp_active) {
            #pragma unroll
            for (int n = 0; n < chunks; ++n) {
                mma_pv_16<T>(state.acc, p[n], smem.kv.v, kv_sub + n * 16, lane);
            }
        }

        if (iter + 1 < num_iters) wait_for_tile();
    };

    for (int iter = 0; iter < full_iters; ++iter) {
        run_step(iter, std::false_type{});
    }
    for (int iter = full_iters; iter < num_iters; ++iter) {
        run_step(iter, std::true_type{});
    }

    out += size_t(base)*q_stride + head_base*128;
    if constexpr (Int4) dense_kv::unrotate(state.acc);
    if constexpr (splits == 1) state.store(out, q_row, tile_tokens, q_stride);
    else merge_prefill<T, Group>(out, q_stride, tile_tokens, state, smem.acc);
}

template<class T>
__global__ void prefill(const T* __restrict__ query, const T* __restrict__ keys, const T* __restrict__ values,
                        const uint32_t* __restrict__ starts, const uint32_t* __restrict__ contexts,
                        const int32_t* __restrict__ tables, T* __restrict__ out, int seqs, int kv_heads, int stride) {
    const int head = blockIdx.y, heads = gridDim.y;
    int s, base, end;
    if (!query_tile<16>(starts, seqs, blockIdx.x, s, base, end)) return;
    int past = int(contexts[s]) - (end - base);
    int limit = past + min(16, end - base);
    int kv_head = head / (heads/kv_heads);
    const int32_t* table = tables + size_t(s)*stride;
    tile(query + head*128, keys + kv_head*16*128, values + kv_head*16*128,
         out + head*128, base, end, past, limit, heads*128, table, kv_heads);
}

__device__ __forceinline__ int chunk_size(int length, int partitions) {
    return max(32, ((length-1)/partitions + 16) & ~15);
}

// Tree rows append a private path. Chain rows share a causal page table.
__device__ __forceinline__ int verified_length(int context, int row, int width, const TreePath* paths) {
    return paths ? context - 1 + paths[row].length : context - width + row % width + 1;
}

// Pack neighboring query heads sharing a K/V head into the same
// 16-row tile when a single sequence has fewer than 16 candidates.
template<int Group, class T>
__global__ void verify(const T* q, const T* k, const T* v, const uint32_t* contexts, const int32_t* table,
                       Partial* partials, int kv_heads, const TreePath* paths, int width, int stride) {
    int seq = blockIdx.z;
    int prefix = int(contexts[seq])-1;
    if (blockIdx.y > (prefix+15)/16) return;
    int head = blockIdx.x*Group, heads = gridDim.x*Group;
    size_t offset = size_t(head/(heads/kv_heads))*16*128;
    static_assert(TreePath::capacity == 16);
    size_t base = size_t(seq)*width*heads;
    tile<true, Group>(q + (base+head)*128, k + offset, v + offset, static_cast<T*>(nullptr),
                      0, width, 0, prefix, heads*128, table + size_t(seq)*stride, kv_heads,
                      paths + seq*width, partials + base*gridDim.y);
}

template<class T, bool Verify = false>
__global__ void merge(const Partial* partials, const uint32_t* contexts, T* out, int partitions,
                      int width = 1) {
    int tid = threadIdx.x;
    int length = contexts[blockIdx.y / width];
    int count = Verify ? min(partitions, (length+14)/16+1) : (length-1)/chunk_size(length, partitions) + 1;
    size_t head = size_t(blockIdx.y)*gridDim.x + blockIdx.x;
    const Partial* blocks = partials + head*partitions;
    __shared__ float weights[32];
    __shared__ float denominator;
    if (tid < 32) {
        float x = tid < count ? blocks[tid].maximum : -INFINITY;
        float sum = tid < count ? blocks[tid].sum : 0.f;
        float maximum = x;
        #pragma unroll
        for (int d = 16; d; d >>= 1) maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, d));
        float weight = __expf(x - maximum);
        weights[tid] = weight;
        sum = warp_reduce_sum(weight*sum);
        if (!tid) denominator = sum;
    }
    __syncthreads();
    float value = 0;
    #pragma unroll 4
    for (int i = 0; i < count; ++i) value += weights[i]*blocks[i].values[tid];
    out[head*128 + tid] = T(value / denominator);
}
} // namespace attention
