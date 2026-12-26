/*
Standalone verification suite for Qwen4 native INT4 KV cache (pkg/backend_cuda/csrc/qwen4_kv.cuh
and perfuse_cuda_configure_kv_cache_dtype C API).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target check_qwen4_kv
  flock /tmp/perfuse-4090.lock pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv
*/

#include "perfuse_cuda_ops.h"
#include "kv_transfer.cuh"
#include "qwen4_attn.cuh"
#include "qwen4_kv.cuh"
#include "qwen4_ngram.cuh"
#include "tiered_slot_cache.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using fp16 = __half;
using qwen4_kv::HEAD_DIM;
using qwen4_kv::NUM_GROUPS;
using qwen4_kv::Partial256;
using qwen4_kv::QuantTileD256;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

#include "speculative_graph.cuh"

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

std::string last_api_error() {
    char buf[512] = {};
    uint64_t n = perfuse_cuda_last_error(reinterpret_cast<uint8_t*>(buf), sizeof(buf) - 1);
    return std::string(buf, static_cast<size_t>(std::min<uint64_t>(n, sizeof(buf) - 1)));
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

void hadamard32_cpu(float v[32]) {
    for (int off = 1; off < 32; off <<= 1) {
        for (int i = 0; i < 32; i += off * 2) {
            for (int j = 0; j < off; ++j) {
                float a = v[i + j];
                float b = v[i + j + off];
                v[i + j] = a + b;
                v[i + j + off] = a - b;
            }
        }
    }
    for (int i = 0; i < 32; ++i) v[i] *= qwen4_kv::INV_SQRT32;
}

void dequant_tile_rot_cpu(const QuantTileD256& tile, float out[HEAD_DIM]) {
    for (int lane = 0; lane < 32; ++lane) {
        uint32_t w = tile.packed[lane];
        int g = lane >> 2;
        float step = __half2float(tile.scales[g]) * 0.125f;
        for (int k = 0; k < 8; ++k) {
            float q = static_cast<float>((w >> (k * 4)) & 0xFu);
            out[lane * 8 + k] = (q - 7.5f) * step;
        }
    }
}

void dequant_tile_cpu(const QuantTileD256& tile, float out[HEAD_DIM]) {
    dequant_tile_rot_cpu(tile, out);
    for (int g = 0; g < NUM_GROUPS; ++g) {
        hadamard32_cpu(out + g * 32);
    }
}

__global__ void test_h32_variants_kernel(
    const float* __restrict__ in,
    float* __restrict__ out_warp,
    float* __restrict__ out_8x4,
    float* __restrict__ out_4x8
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    // 1. Warp-32 variant (1 element per lane for group 0).
    if (tid < 32) {
        out_warp[lane] = qwen4_kv::hadamard32_warp(in[lane], lane);
    }
    // 2. 8x4 variant (4 lanes x 8 consecutive elements per group, 8 groups = 256 dims).
    if (tid < 32) {
        float v[8];
        for (int k = 0; k < 8; ++k) v[k] = in[lane * 8 + k];
        qwen4_kv::hadamard32_8x4(v, lane, qwen4_kv::INV_SQRT32);
        for (int k = 0; k < 8; ++k) out_8x4[lane * 8 + k] = v[k];
    }
    // 3. 4x8 variant (8 stride-4 lanes x 4 stride-8 elements per group, 8 groups = 256 dims).
    if (tid < 32) {
        const int g = lane >> 2;
        const int t = lane & 3;
        for (int grp = 0; grp < 8; ++grp) {
            const int base = grp * 32 + g;
            float v[4] = {in[base], in[base + 8], in[base + 16], in[base + 24]};
            qwen4_kv::hadamard32_4x8(v, lane, qwen4_kv::INV_SQRT32);
            if (t == 0) {
                out_4x8[base] = v[0];
                out_4x8[base + 8] = v[1];
                out_4x8[base + 16] = v[2];
                out_4x8[base + 24] = v[3];
            }
        }
    }
}

void build_rope_tables(int max_seq, int rotary_dim, float theta,
                       std::vector<fp16>& cos_h, std::vector<fp16>& sin_h) {
    int half_r = rotary_dim / 2;
    cos_h.resize(static_cast<size_t>(max_seq) * half_r);
    sin_h.resize(static_cast<size_t>(max_seq) * half_r);
    std::vector<double> inv(half_r);
    for (int j = 0; j < half_r; ++j) {
        inv[j] = 1.0 / std::pow(static_cast<double>(theta), static_cast<double>(2 * j) / rotary_dim);
    }
    for (int p = 0; p < max_seq; ++p) {
        for (int j = 0; j < half_r; ++j) {
            float a = static_cast<float>(static_cast<double>(p) * inv[j]);
            cos_h[static_cast<size_t>(p) * half_r + j] = __float2half(std::cos(a));
            sin_h[static_cast<size_t>(p) * half_r + j] = __float2half(std::sin(a));
        }
    }
}

void read_tile_cpu(const std::vector<QuantTileD256>& cache, size_t idx, float out[HEAD_DIM]) {
    dequant_tile_cpu(cache[idx], out);
}

void read_tile_cpu(const std::vector<fp16>& cache, size_t idx, float out[HEAD_DIM]) {
    for (int d = 0; d < HEAD_DIM; ++d) out[d] = __half2float(cache[idx * HEAD_DIM + d]);
}

template <typename KV>
std::vector<float> ref_attention(
    const std::vector<fp16>& q_buf,
    const std::vector<KV>& k_tiles,
    const std::vector<KV>& v_tiles,
    const std::vector<uint32_t>& query_starts,
    const std::vector<uint32_t>& context_lens,
    const std::vector<int32_t>& block_tables,
    const std::vector<int32_t>* sel_blocks,
    const std::vector<int32_t>* sel_counts,
    int NH, int NKV, int block_size, int max_blocks_per_seq,
    int cr, int block_topk
) {
    const int num_seqs = static_cast<int>(context_lens.size());
    const int T = static_cast<int>(query_starts.back());
    const int gqa = NH / NKV;
    constexpr float scale = 0.0625f;

    std::vector<float> out(static_cast<size_t>(T) * NH * HEAD_DIM, 0.0f);
    for (int s = 0; s < num_seqs; ++s) {
        int qs = static_cast<int>(query_starts[s]);
        int qe = static_cast<int>(query_starts[s + 1]);
        int ctx = static_cast<int>(context_lens[s]);
        const int32_t* bt = block_tables.data() + static_cast<size_t>(s) * max_blocks_per_seq;

        for (int t = qs; t < qe; ++t) {
            int attend_len = ctx - (qe - 1 - t);
            std::vector<int> positions;
            if (sel_counts && (*sel_counts)[t] >= 0) {
                int n_sel = (*sel_counts)[t];
                const int32_t* sb = sel_blocks->data() + static_cast<size_t>(t) * block_topk;
                positions.reserve(static_cast<size_t>(n_sel) * cr + cr);
                for (int i = 0; i < n_sel; ++i) {
                    for (int off = 0; off < cr; ++off) positions.push_back(sb[i] * cr + off);
                }
                int tail_start = (attend_len / cr) * cr;
                for (int p = tail_start; p < attend_len; ++p) positions.push_back(p);
            } else {
                positions.resize(attend_len);
                std::iota(positions.begin(), positions.end(), 0);
            }

            for (int h = 0; h < NH; ++h) {
                int kh = h / gqa;
                const fp16* qp = q_buf.data() + (static_cast<size_t>(t) * NH + h) * HEAD_DIM;
                float qf[HEAD_DIM];
                for (int d = 0; d < HEAD_DIM; ++d) qf[d] = __half2float(qp[d]) * scale;

                std::vector<float> logits(positions.size());
                float m = -INFINITY;
                float k_deq[HEAD_DIM];
                for (size_t i = 0; i < positions.size(); ++i) {
                    int kv_pos = positions[i];
                    int pb = bt[kv_pos / block_size];
                    int bo = kv_pos % block_size;
                    size_t tile_idx = (static_cast<size_t>(pb) * NKV + kh) * block_size + bo;
                    read_tile_cpu(k_tiles, tile_idx, k_deq);
                    double dot = 0.0;
                    for (int d = 0; d < HEAD_DIM; ++d) dot += static_cast<double>(qf[d]) * k_deq[d];
                    logits[i] = static_cast<float>(dot);
                    if (logits[i] > m) m = logits[i];
                }

                double l_sum = 0.0;
                double acc[HEAD_DIM] = {};
                float v_deq[HEAD_DIM];
                for (size_t i = 0; i < positions.size(); ++i) {
                    double w = std::exp(static_cast<double>(logits[i] - m));
                    l_sum += w;
                    int kv_pos = positions[i];
                    int pb = bt[kv_pos / block_size];
                    int bo = kv_pos % block_size;
                    size_t tile_idx = (static_cast<size_t>(pb) * NKV + kh) * block_size + bo;
                    read_tile_cpu(v_tiles, tile_idx, v_deq);
                    for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * v_deq[d];
                }
                float* dst = out.data() + (static_cast<size_t>(t) * NH + h) * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dst[d] = (l_sum > 0.0) ? static_cast<float>(acc[d] / l_sum) : 0.0f;
                }
            }
        }
    }
    return out;
}

float compare_fp16_to_ref(const std::vector<fp16>& got, const std::vector<float>& ref,
                          float* out_rel_rms = nullptr) {
    require(got.size() == ref.size(), "output size mismatch");
    float max_abs = 0.0f;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = __half2float(got[i]);
        require(std::isfinite(g), "non-finite GPU output");
        float e = std::fabs(g - ref[i]);
        if (e > max_abs) max_abs = e;
        sq_err += static_cast<double>(e) * e;
        sq_ref += static_cast<double>(ref[i]) * ref[i];
    }
    if (out_rel_rms) {
        *out_rel_rms = static_cast<float>(std::sqrt(sq_err / std::max(sq_ref, 1e-12)));
    }
    return max_abs;
}

// ============================================================================
// Test 1: Quantize / Dequantize Edge Cases & QK-Norm/RoPE Write Accuracy
// ============================================================================
void test_quantize_write_accuracy(bool vision) {
    // Craft diverse distributions across 7 tokens:
    // t=0: all zeros, t=1: constant non-zero, t=2: skewed positive, t=3: skewed negative,
    // t=4: normal + large outlier, t=5: tiny subnormal-scale values,
    // t=6: extreme FP16 boundary (min=-288, max=65504) that must not dequantize to Inf!
    const int T = 7;
    const int NH = 16, NKV = 2, rotary_dim = 64, block_size = 16, num_blocks = 4;
    const float eps = 1e-6f;
    std::mt19937 rng(12345);
    std::normal_distribution<float> norm(0.0f, 1.5f);

    std::vector<fp16> qg(static_cast<size_t>(T) * NH * 2 * HEAD_DIM);
    std::vector<fp16> k_raw(static_cast<size_t>(T) * NKV * HEAD_DIM);
    std::vector<fp16> v_raw(static_cast<size_t>(T) * NKV * HEAD_DIM);
    std::vector<fp16> q_norm(HEAD_DIM), k_norm(HEAD_DIM);
    for (auto& x : qg) x = __float2half(norm(rng));
    for (auto& x : q_norm) x = __float2half(0.1f * norm(rng));
    for (auto& x : k_norm) x = __float2half(0.1f * norm(rng));

    for (int t = 0; t < T; ++t) {
        for (int kh = 0; kh < NKV; ++kh) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                size_t idx = (static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + d;
                float kv = 0.0f, vv = 0.0f;
                if (t == 0) { kv = 0.0f; vv = 0.0f; }
                else if (t == 1) { kv = 2.25f; vv = -3.75f; }
                else if (t == 2) { kv = 5.0f + std::fabs(norm(rng)); vv = 10.0f + 2.0f * std::fabs(norm(rng)); }
                else if (t == 3) { kv = -8.0f - std::fabs(norm(rng)); vv = -15.0f - std::fabs(norm(rng)); }
                else if (t == 4) { kv = (d == 17) ? 45.0f : norm(rng); vv = (d == 200) ? -180.0f : 3.0f * norm(rng); }
                else if (t == 5) { kv = 1e-4f * norm(rng); vv = 1e-4f * norm(rng); }
                else { kv = (d % 32 == 0) ? -288.0f : 65504.0f; vv = (d % 32 == 0) ? -288.0f : 65504.0f; }
                k_raw[idx] = __float2half(kv);
                v_raw[idx] = __float2half(vv);
            }
        }
    }

    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(128, rotary_dim, 10000000.0f, cos_h, sin_h);
    std::vector<uint32_t> positions = {0, 1, 7, 15, 63, 127, 42};
    std::vector<ushort2> grid(T, make_ushort2(0, 0));
    DevBuf d_grid;
    if (vision) {
        // Three image tokens share a base position but use distinct rows and columns.
        positions[3] = positions[4] = positions[2];
        grid[2] = make_ushort2(0, 5);
        grid[3] = make_ushort2(2, 0);
        grid[4] = make_ushort2(3, 4);
        d_grid.upload(grid);
    }
    // Non-contiguous slots across blocks 3, 1, 0, 2, 1, 3, 2.
    std::vector<int32_t> slots = {51, 18, 0, 35, 31, 63, 40};

    DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_qn, d_kn, d_cos, d_sin, d_pos, d_slots, d_kc, d_vc;
    d_qg.upload(qg); d_kr.upload(k_raw); d_vr.upload(v_raw);
    d_qn.upload(q_norm); d_kn.upload(k_norm); d_cos.upload(cos_h); d_sin.upload(sin_h);
    d_pos.upload(positions); d_slots.upload(slots);
    d_qo.alloc(static_cast<size_t>(T) * NH * HEAD_DIM * sizeof(fp16));
    d_go.alloc(static_cast<size_t>(T) * NH * HEAD_DIM * sizeof(fp16));
    size_t n_tiles = static_cast<size_t>(num_blocks) * NKV * block_size;
    d_kc.alloc(n_tiles * sizeof(QuantTileD256));
    d_vc.alloc(n_tiles * sizeof(QuantTileD256));

    qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(T, NH + NKV), HEAD_DIM>>>(
        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
        d_qo.as<fp16>(), d_go.as<fp16>(),
        d_qn.as<fp16>(), d_kn.as<fp16>(),
        d_cos.as<fp16>(), d_sin.as<fp16>(),
        d_pos.as<uint32_t>(), d_slots.as<int32_t>(),
        d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
        NH, NKV, rotary_dim, block_size, eps, d_grid.as<ushort2>(), 11, 10);
    check_cuda(cudaGetLastError(), "qk_norm_rope_cache_int4_kernel");
    check_cuda(cudaDeviceSynchronize(), "sync test 1");

    auto h_qo = d_qo.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM);
    auto h_go = d_go.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM);
    auto h_kc = d_kc.download<QuantTileD256>(n_tiles);
    auto h_vc = d_vc.download<QuantTileD256>(n_tiles);

    // MTP priming and refill skip Q and must produce the same packed K/V rows.
    check_cuda(cudaMemset(d_kc.ptr, 0xff, n_tiles * sizeof(QuantTileD256)), "clear K");
    check_cuda(cudaMemset(d_vc.ptr, 0xff, n_tiles * sizeof(QuantTileD256)), "clear V");
    qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(T, NKV), HEAD_DIM>>>(
        nullptr, d_kr.as<fp16>(), d_vr.as<fp16>(), nullptr, nullptr,
        nullptr, d_kn.as<fp16>(), d_cos.as<fp16>(), d_sin.as<fp16>(),
        d_pos.as<uint32_t>(), d_slots.as<int32_t>(),
        d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
        0, NKV, rotary_dim, block_size, eps, d_grid.as<ushort2>(), 11, 10);
    check_cuda(cudaGetLastError(), "INT4 KV-only refill");
    auto refill_k = d_kc.download<QuantTileD256>(n_tiles);
    auto refill_v = d_vc.download<QuantTileD256>(n_tiles);

    auto norm_rope = [&](const fp16* x, const std::vector<fp16>& weights, int t) {
        double ss = 0.0;
        for (int d = 0; d < HEAD_DIM; ++d) {
            double v = __half2float(x[d]);
            ss += v * v;
        }
        const double rms = std::sqrt(ss / HEAD_DIM + eps);
        std::vector<double> y(HEAD_DIM);
        for (int d = 0; d < HEAD_DIM; ++d) {
            y[d] = __half2float(x[d]) * (1.0 + __half2float(weights[d])) / rms;
        }
        const int half = rotary_dim / 2;
        // Qwen4 interleaves time, row, column for 11, 11, 10 frequencies.
        const uint32_t base = positions[t];
        const uint32_t axes[] = {base, base + grid[t].x, base + grid[t].y};
        for (int j = 0; j < half; ++j) {
            const uint32_t pos = axes[j % 3];
            const double c = __half2float(cos_h[pos * half + j]);
            const double s = __half2float(sin_h[pos * half + j]);
            const double a = y[j], b = y[j + half];
            y[j] = a * c - b * s;
            y[j + half] = b * c + a * s;
        }
        return y;
    };
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < NH; ++h) {
            const size_t offset = (static_cast<size_t>(t) * NH + h) * HEAD_DIM;
            auto q = norm_rope(qg.data() + offset * 2, q_norm, t);
            for (int d = 0; d < HEAD_DIM; ++d) {
                fp16 exp_g = qg[offset * 2 + HEAD_DIM + d];
                fp16 got_g = h_go[offset + d];
                require(__half_as_ushort(exp_g) == __half_as_ushort(got_g), "gate mismatch");
                require(std::fabs(__half2float(h_qo[offset + d]) - q[d]) <= 1e-5 + 5e-4 * std::fabs(q[d]),
                        "Q norm/RoPE mismatch");
            }
        }
        int blk = slots[t] / block_size;
        int off = slots[t] % block_size;
        for (int kh = 0; kh < NKV; ++kh) {
            size_t tile_idx = (static_cast<size_t>(blk) * NKV + kh) * block_size + off;
            require(!std::memcmp(&h_kc[tile_idx], &refill_k[tile_idx], sizeof(QuantTileD256)), "refill K mismatch");
            require(!std::memcmp(&h_vc[tile_idx], &refill_v[tile_idx], sizeof(QuantTileD256)), "refill V mismatch");
            float v_deq[HEAD_DIM], k_deq[HEAD_DIM];
            float v_rot_deq[HEAD_DIM], k_rot_deq[HEAD_DIM];
            dequant_tile_rot_cpu(h_vc[tile_idx], v_rot_deq);
            dequant_tile_rot_cpu(h_kc[tile_idx], k_rot_deq);
            dequant_tile_cpu(h_vc[tile_idx], v_deq);
            dequant_tile_cpu(h_kc[tile_idx], k_deq);
            auto k = norm_rope(k_raw.data() + (t * NKV + kh) * HEAD_DIM, k_norm, t);

            // Verify midpoint symmetric H32 quantization bounds in rotated space and finiteness in spatial space.
            for (int g = 0; g < NUM_GROUPS; ++g) {
                float v_scale = __half2float(h_vc[tile_idx].scales[g]);
                float k_scale = __half2float(h_kc[tile_idx].scales[g]);
                require(std::isfinite(v_scale) && v_scale >= 0.0f && v_scale <= 65504.0f, "V scale out of range");
                require(std::isfinite(k_scale) && k_scale >= 0.0f && k_scale <= 65504.0f, "K scale out of range");
                float v_rot_orig[32], k_rot_orig[32];
                for (int i = 0; i < 32; ++i) {
                    int d = g * 32 + i;
                    v_rot_orig[i] = __half2float(v_raw[(static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + d]);
                    k_rot_orig[i] = static_cast<float>(k[d]);
                }
                hadamard32_cpu(v_rot_orig);
                hadamard32_cpu(k_rot_orig);
                float v_step = v_scale * 0.125f;
                float k_step = k_scale * 0.125f;
                float v_bound = 0.501f * v_step + 1e-3f * (1.0f + v_scale);
                float k_bound = 0.501f * k_step + 1e-3f * (1.0f + k_scale);
                double v_sq_err = 0.0;
                for (int i = 0; i < 32; ++i) {
                    int d = g * 32 + i;
                    require(std::isfinite(v_deq[d]) && std::isfinite(k_deq[d]), "dequantized KV non-finite");
                    float orig_v = __half2float(v_raw[(static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + d]);
                    double dv = static_cast<double>(v_deq[d] - orig_v);
                    v_sq_err += dv * dv;
                    if (t != 6) {
                        require(std::fabs(k_rot_deq[d] - k_rot_orig[i]) <= k_bound,
                                "K H32 quantization mismatch");
                        float err = std::fabs(v_rot_deq[d] - v_rot_orig[i]);
                        require(err <= v_bound, "V H32 quant error exceeds bound: err=" + std::to_string(err) + " bound=" + std::to_string(v_bound));
                    } else {
                        // t == 6 pushes H32 DC component > 65504; verify clamping keeps output finite without NaN/Inf.
                        require(std::fabs(v_rot_deq[d]) <= 65504.0f && std::fabs(k_rot_deq[d]) <= 65504.0f,
                                "clamped H32 tile exceeded FP16 max");
                    }
                    if (t == 0) {
                        require(v_deq[d] == 0.0f && k_deq[d] == 0.0f && v_scale == 0.0f && k_scale == 0.0f,
                                "all-zero tile must dequant to exact 0");
                    }
                }
                if (t != 6) {
                    // By Parseval's identity (orthogonality of H32), spatial RMS error <= rotated max bound.
                    double v_rms = std::sqrt(v_sq_err / 32.0);
                    require(v_rms <= v_bound, "spatial V RMS exceeds Parseval bound");
                }
            }
        }
    }
    std::printf("[PASS] Test 1: INT4 H32 %s write accuracy & edge cases\n", vision ? "MRoPE" : "RoPE");
}

void test_h32_orthogonality_and_outlier_accuracy() {
    std::mt19937 rng(202604);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // 1. Verify exact orthogonality (R^T = R, R^2 = I, dot preservation) and GPU/CPU equivalence
    //    across hadamard32_warp, hadamard32_8x4, and hadamard32_4x8.
    std::vector<float> x(HEAD_DIM), y(HEAD_DIM);
    for (int d = 0; d < HEAD_DIM; ++d) {
        x[d] = norm(rng);
        y[d] = norm(rng);
    }
    std::vector<float> rx = x, ry = y;
    for (int g = 0; g < NUM_GROUPS; ++g) {
        hadamard32_cpu(rx.data() + g * 32);
        hadamard32_cpu(ry.data() + g * 32);
    }
    double dot_orig = 0.0, dot_rot = 0.0;
    for (int d = 0; d < HEAD_DIM; ++d) {
        dot_orig += static_cast<double>(x[d]) * y[d];
        dot_rot += static_cast<double>(rx[d]) * ry[d];
    }
    require(std::fabs(dot_orig - dot_rot) < 1e-4, "H32 inner product not preserved");

    std::vector<float> rrx = rx;
    for (int g = 0; g < NUM_GROUPS; ++g) hadamard32_cpu(rrx.data() + g * 32);
    for (int d = 0; d < HEAD_DIM; ++d) {
        require(std::fabs(rrx[d] - x[d]) < 1e-5f, "H32 involution R^2 != I");
    }

    DevBuf d_in, d_warp, d_8x4, d_4x8;
    d_in.upload(x);
    d_warp.alloc(32 * sizeof(float));
    d_8x4.alloc(HEAD_DIM * sizeof(float));
    d_4x8.alloc(HEAD_DIM * sizeof(float));
    test_h32_variants_kernel<<<1, 32>>>(
        d_in.as<float>(), d_warp.as<float>(), d_8x4.as<float>(), d_4x8.as<float>());
    check_cuda(cudaGetLastError(), "test_h32_variants_kernel");
    auto h_warp = d_warp.download<float>(32);
    auto h_8x4 = d_8x4.download<float>(HEAD_DIM);
    auto h_4x8 = d_4x8.download<float>(HEAD_DIM);
    for (int i = 0; i < 32; ++i) {
        require(std::fabs(h_warp[i] - rx[i]) < 1e-5f, "hadamard32_warp mismatch vs CPU");
    }
    for (int d = 0; d < HEAD_DIM; ++d) {
        require(std::fabs(h_8x4[d] - rx[d]) < 1e-5f, "hadamard32_8x4 mismatch vs CPU");
        require(std::fabs(h_4x8[d] - rx[d]) < 1e-5f, "hadamard32_4x8 mismatch vs CPU");
    }

    // 2. Compare GPU H32 midpoint INT4 (144 B/tok) vs legacy raw per-group min-max INT4 (160 B/tok)
    //    on both Gaussian N(0,1) vectors and 50x single-channel outlier vectors.
    auto eval_dist = [&](const char* label, bool with_outlier, double& out_h32_mse, double& out_mm_mse,
                         double& out_h32_snr, double& out_mm_snr) {
        constexpr int T = 64, NKV = 2, BLOCK = 16, NUM_BLKS = 4;
        std::vector<fp16> v_raw(static_cast<size_t>(T) * NKV * HEAD_DIM);
        std::vector<fp16> k_raw(static_cast<size_t>(T) * NKV * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> k_norm(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(T, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> pos(T);
        std::vector<int32_t> slots(T);
        for (int t = 0; t < T; ++t) {
            pos[t] = t;
            slots[t] = t;
            for (int kh = 0; kh < NKV; ++kh) {
                for (int g = 0; g < NUM_GROUPS; ++g) {
                    int outlier_ch = (t * 7 + kh * 3 + g * 5) & 31;
                    for (int i = 0; i < 32; ++i) {
                        float val = norm(rng);
                        if (with_outlier && i == outlier_ch) {
                            val = ((t + g) & 1 ? 50.0f : -50.0f) + val;
                        }
                        v_raw[(static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + g * 32 + i] = __float2half(val);
                    }
                }
            }
        }
        DevBuf d_kr, d_vr, d_kn, d_cos, d_sin, d_pos, d_sl, d_kc, d_vc;
        d_kr.upload(k_raw); d_vr.upload(v_raw); d_kn.upload(k_norm);
        d_cos.upload(cos_h); d_sin.upload(sin_h); d_pos.upload(pos); d_sl.upload(slots);
        size_t n_tiles = static_cast<size_t>(NUM_BLKS) * NKV * BLOCK;
        d_kc.alloc(n_tiles * sizeof(QuantTileD256));
        d_vc.alloc(n_tiles * sizeof(QuantTileD256));
        qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(T, NKV), HEAD_DIM>>>(
            nullptr, d_kr.as<fp16>(), d_vr.as<fp16>(), nullptr, nullptr,
            nullptr, d_kn.as<fp16>(), d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            0, NKV, 64, BLOCK, 1e-6f);
        check_cuda(cudaGetLastError(), "H32 accuracy eval write");
        auto h_vc = d_vc.download<QuantTileD256>(n_tiles);

        double h32_err2 = 0.0, mm_err2 = 0.0, sig2 = 0.0;
        size_t total_elems = 0;
        for (int t = 0; t < T; ++t) {
            int blk = slots[t] / BLOCK;
            int off = slots[t] % BLOCK;
            for (int kh = 0; kh < NKV; ++kh) {
                size_t tile_idx = (static_cast<size_t>(blk) * NKV + kh) * BLOCK + off;
                float v_h32[HEAD_DIM];
                dequant_tile_cpu(h_vc[tile_idx], v_h32);
                const fp16* orig_row = v_raw.data() + (static_cast<size_t>(t) * NKV + kh) * HEAD_DIM;
                for (int g = 0; g < NUM_GROUPS; ++g) {
                    float mn = 1e30f, mx = -1e30f;
                    for (int i = 0; i < 32; ++i) {
                        float x0 = __half2float(orig_row[g * 32 + i]);
                        mn = std::min(mn, x0);
                        mx = std::max(mx, x0);
                    }
                    float min_f = __half2float(__float2half(mn));
                    float scale_f = __half2float(__float2half(std::max(mx - min_f, 0.0f) / 15.0f));
                    for (int i = 0; i < 32; ++i) {
                        int d = g * 32 + i;
                        float x0 = __half2float(orig_row[d]);
                        float q_mm = (scale_f > 0.0f)
                            ? std::min(15.0f, std::max(0.0f, std::rint((x0 - min_f) / scale_f)))
                            : 0.0f;
                        float v_mm = min_f + scale_f * q_mm;
                        double eh = static_cast<double>(v_h32[d] - x0);
                        double em = static_cast<double>(v_mm - x0);
                        h32_err2 += eh * eh;
                        mm_err2 += em * em;
                        sig2 += static_cast<double>(x0) * x0;
                        ++total_elems;
                    }
                }
            }
        }
        out_h32_mse = h32_err2 / static_cast<double>(total_elems);
        out_mm_mse = mm_err2 / static_cast<double>(total_elems);
        out_h32_snr = 10.0 * std::log10(sig2 / std::max(h32_err2, 1e-30));
        out_mm_snr = 10.0 * std::log10(sig2 / std::max(mm_err2, 1e-30));
        std::printf("[PASS] Test 1b (%s): H32-144B MSE=%.6f (SNR=%.2f dB) vs RawMinMax-160B MSE=%.6f (SNR=%.2f dB) [%.2fx lower MSE, %+.2f dB]\n",
                    label, out_h32_mse, out_h32_snr, out_mm_mse, out_mm_snr,
                    out_mm_mse / std::max(out_h32_mse, 1e-30), out_h32_snr - out_mm_snr);
    };

    double g_h32_mse, g_mm_mse, g_h32_snr, g_mm_snr;
    eval_dist("Gaussian N(0,1)", false, g_h32_mse, g_mm_mse, g_h32_snr, g_mm_snr);
    require(g_h32_snr > 18.0, "Gaussian H32 SNR unexpectedly low");

    double o_h32_mse, o_mm_mse, o_h32_snr, o_mm_snr;
    eval_dist("50x Channel Outlier", true, o_h32_mse, o_mm_mse, o_h32_snr, o_mm_snr);
    require(o_mm_mse / o_h32_mse > 5.0 && (o_h32_snr - o_mm_snr) > 7.0,
            "H32 must dramatically beat raw min-max on 50x outlier vectors");
}

void test_h32_edge_regression() {
    constexpr int NH = 8;
    constexpr int NKV = 1;
    constexpr int BLOCK = 16;

    // 1. P1: Inverse-H32 FP16 saturation across all 4 INT4 attention kernels (GQA8 non-Split,
    //    GQA8 Split-K + merge, generic, Tensor Core dense) for +/-[65504, 600, ..., 600].
    for (float sign : {1.0f, -1.0f}) {
        std::vector<fp16> qg(static_cast<size_t>(NH) * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> k_raw(HEAD_DIM, __float2half(0.5f));
        std::vector<fp16> v_raw(HEAD_DIM, __float2half(sign * 600.0f));
        for (int g = 0; g < NUM_GROUPS; ++g) {
            v_raw[g * 32] = __float2half(sign * 65504.0f);
        }
        std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(16, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> pos = {0};
        std::vector<int32_t> slot = {0};

        DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl, d_kc, d_vc;
        d_qg.upload(qg); d_kr.upload(k_raw); d_vr.upload(v_raw);
        d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
        d_pos.upload(pos); d_sl.upload(slot);
        d_qo.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_go.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_kc.alloc(BLOCK * sizeof(QuantTileD256));
        d_vc.alloc(BLOCK * sizeof(QuantTileD256));
        check_cuda(cudaMemset(d_kc.ptr, 0, BLOCK * sizeof(QuantTileD256)), "zero kc");
        check_cuda(cudaMemset(d_vc.ptr, 0, BLOCK * sizeof(QuantTileD256)), "zero vc");

        qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(1, NH + NKV), HEAD_DIM>>>(
            d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
            d_qo.as<fp16>(), d_go.as<fp16>(),
            d_nw.as<fp16>(), d_nw.as<fp16>(),
            d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            NH, NKV, 64, BLOCK, 1e-6f);
        check_cuda(cudaGetLastError(), "quantize overflow repro vector");

        std::vector<fp16> q_buf(NH * HEAD_DIM, __float2half(0.25f));
        std::vector<uint32_t> qs = {0, 1};
        std::vector<uint32_t> ctx = {1};
        std::vector<int32_t> bt = {0};
        std::vector<int32_t> sb(1, 0), sc(1, -1);
        DevBuf d_q, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out, d_partials;
        d_q.upload(q_buf); d_qs.upload(qs); d_ctx.upload(ctx);
        d_bt.upload(bt); d_sb.upload(sb); d_sc.upload(sc);
        d_out.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_partials.alloc(NH * 2 * sizeof(Partial256));

        auto check_finite_saturated = [&](const char* label) {
            check_cuda(cudaDeviceSynchronize(), label);
            auto h_out = d_out.download<fp16>(NH * HEAD_DIM);
            for (int h = 0; h < NH; ++h) {
                for (int d = 0; d < HEAD_DIM; ++d) {
                    float v = __half2float(h_out[h * HEAD_DIM + d]);
                    require(std::isfinite(v) && std::fabs(v) <= 65504.0f,
                            std::string(label) + " produced non-finite output: " + std::to_string(v));
                }
                require(__half2float(h_out[h * HEAD_DIM + 0]) == sign * 65504.0f,
                        std::string(label) + " expected saturated +-65504 at dim 0");
            }
        };

        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, false><<<dim3(1, 1, 1), 256>>>(
            d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), nullptr, 1, NH, NKV, BLOCK, 1, 4, 512);
        check_finite_saturated("GQA8 non-Split");

        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true><<<dim3(1, 1, 2), 256>>>(
            d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), d_partials.as<Partial256>(), 1, NH, NKV, BLOCK, 1, 4, 512);
        qwen4_kv::merge_d256_kernel<false, true><<<dim3(NH, 1), 256>>>(
            d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
            d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 2);
        check_finite_saturated("GQA8 Split-K merge");

        qwen4_kv::paged_attention_d256_generic_int4_kernel<false><<<dim3(1, NH), 32>>>(
            d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), 1, NH, NKV, BLOCK, 1, 4, 512);
        check_finite_saturated("Generic INT4");

        bool tc_ok = false;
        check_cuda(qwen4_attn::query_tc_prefill_supported<true>(tc_ok), "query TC");
        if (tc_ok) {
            check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true>(
                nullptr, d_q.as<fp16>(), d_kc.ptr, d_vc.ptr,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                1, 1, NH, NKV, BLOCK, 1, 4, 512, false), "TC overflow repro");
            check_finite_saturated("TC dense INT4");
        }
    }

    // 2. P2: Tensor Core subnormal scale dequantization (scale = 4 * 2^-24 and 12 * 2^-24)
    //    must preserve non-zero values and exact odd symmetry (q vs 15 - q).
    bool tc_ok = false;
    check_cuda(qwen4_attn::query_tc_prefill_supported<true>(tc_ok), "query TC subnormal");
    if (tc_ok) {
        for (uint16_t raw_scale : {uint16_t(4), uint16_t(12)}) {
            fp16 scale_h = *reinterpret_cast<const fp16*>(&raw_scale);
            auto run_tc_tile = [&](uint32_t packed_word) -> std::vector<fp16> {
                std::vector<QuantTileD256> kc(BLOCK), vc(BLOCK);
                std::memset(kc.data(), 0, kc.size() * sizeof(QuantTileD256));
                std::memset(vc.data(), 0, vc.size() * sizeof(QuantTileD256));
                for (int w = 0; w < qwen4_kv::WORDS_PER_TOKEN; ++w) vc[0].packed[w] = packed_word;
                for (int g = 0; g < NUM_GROUPS; ++g) vc[0].scales[g] = scale_h;

                std::vector<fp16> q_buf(NH * HEAD_DIM, __float2half(0.0f));
                std::vector<uint32_t> qs = {0, 1};
                std::vector<uint32_t> ctx = {1};
                std::vector<int32_t> bt = {0};
                std::vector<int32_t> sb(1, 0), sc(1, -1);
                DevBuf d_q, d_kc, d_vc, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out;
                d_q.upload(q_buf); d_kc.upload(kc); d_vc.upload(vc);
                d_qs.upload(qs); d_ctx.upload(ctx); d_bt.upload(bt);
                d_sb.upload(sb); d_sc.upload(sc);
                d_out.alloc(NH * HEAD_DIM * sizeof(fp16));

                check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true>(
                    nullptr, d_q.as<fp16>(), d_kc.ptr, d_vc.ptr,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                    1, 1, NH, NKV, BLOCK, 1, 4, 512, false), "TC subnormal launch");
                check_cuda(cudaDeviceSynchronize(), "TC subnormal sync");
                return d_out.download<fp16>(NH * HEAD_DIM);
            };

            // All rotated lanes q=15 (all-positive constant -> inverse H32 concentrates sqrt(32)*val at dim 0)
            // vs all rotated lanes q=0 (exact negation).
            auto out_pos = run_tc_tile(0xFFFFFFFFu);
            auto out_neg = run_tc_tile(0x00000000u);
            float v_pos = __half2float(out_pos[0]);
            float v_neg = __half2float(out_neg[0]);
            float expected = __half2float(__float2half_rn(
                std::sqrt(32.0f) * __half2float(__float2half_rn(__half2float(scale_h) * (7.5f / 8.0f)))));
            require(v_pos > 0.0f && v_pos == expected,
                    "TC subnormal scale underflowed or mismatched: got=" + std::to_string(v_pos) +
                    " expected=" + std::to_string(expected));
            require(v_neg == -v_pos,
                    "TC subnormal odd symmetry broken: pos=" + std::to_string(v_pos) +
                    " neg=" + std::to_string(v_neg));
        }
    }

    // 3. NaN propagation: a single NaN lane must propagate to scale (NaN) rather than clamping to 65504.
    {
        std::vector<fp16> qg(static_cast<size_t>(NH) * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> k_raw(HEAD_DIM, __float2half(1.0f));
        std::vector<fp16> v_raw(HEAD_DIM, __float2half(1.0f));
        v_raw[3] = __float2half(std::numeric_limits<float>::quiet_NaN());
        std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(16, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> pos = {0};
        std::vector<int32_t> slot = {0};

        DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl, d_kc, d_vc;
        d_qg.upload(qg); d_kr.upload(k_raw); d_vr.upload(v_raw);
        d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
        d_pos.upload(pos); d_sl.upload(slot);
        d_qo.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_go.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_kc.alloc(BLOCK * sizeof(QuantTileD256));
        d_vc.alloc(BLOCK * sizeof(QuantTileD256));

        qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(1, NH + NKV), HEAD_DIM>>>(
            d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
            d_qo.as<fp16>(), d_go.as<fp16>(),
            d_nw.as<fp16>(), d_nw.as<fp16>(),
            d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            NH, NKV, 64, BLOCK, 1e-6f);
        check_cuda(cudaDeviceSynchronize(), "NaN write sync");
        auto h_vc = d_vc.download<QuantTileD256>(BLOCK);
        require(std::isnan(__half2float(h_vc[0].scales[0])),
                "NaN input in group 0 must propagate to FP16 NaN scale");
        require(std::isfinite(__half2float(h_vc[0].scales[1])),
                "clean group 1 must remain finite");
    }

    std::printf("[PASS] Test 1c: H32 inverse-overflow clamping, TC subnormal dequant, and NaN propagation\n");
}

// ============================================================================
// Test 2: Attention Kernels (Dense/Sparse, Split/Non-Split, GQA8 & Generic,
//         Chunked Prefill, Mixed Batch, Permuted Pages, Cancel/Reuse, Graphs)
// ============================================================================
void run_attention_case(
    const char* name,
    int NH, int NKV, int block_size,
    const std::vector<uint32_t>& query_starts,
    const std::vector<uint32_t>& context_lens,
    const std::vector<int32_t>& block_tables,
    int max_blocks_per_seq,
    int num_phys_blocks,
    bool sparse,
    int partitions,
    bool use_generic,
    bool test_graph_replay,
    uint32_t seed,
    bool use_tc = false
) {
    const int num_seqs = static_cast<int>(context_lens.size());
    const int T = static_cast<int>(query_starts.back());
    const int cr = 4;
    const int block_topk = 512;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // Populate physical blocks via the real INT4 write kernel on random K/V values.
    const int total_slots = num_phys_blocks * block_size;
    std::vector<fp16> qg_init(static_cast<size_t>(total_slots) * NH * 2 * HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> k_raw(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
    std::vector<fp16> v_raw(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
    for (auto& x : k_raw) x = __float2half(dist(rng));
    for (auto& x : v_raw) x = __float2half(dist(rng));
    std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(std::max(total_slots, 64), 64, 10000000.0f, cos_h, sin_h);
    std::vector<uint32_t> pos_all(total_slots);
    std::vector<int32_t> slot_all(total_slots);
    for (int i = 0; i < total_slots; ++i) { pos_all[i] = i; slot_all[i] = i; }

    DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl, d_kc, d_vc;
    d_qg.upload(qg_init); d_kr.upload(k_raw); d_vr.upload(v_raw);
    d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
    d_pos.upload(pos_all); d_sl.upload(slot_all);
    d_qo.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));
    d_go.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));
    size_t n_tiles = static_cast<size_t>(num_phys_blocks) * NKV * block_size;
    d_kc.alloc(n_tiles * sizeof(QuantTileD256));
    d_vc.alloc(n_tiles * sizeof(QuantTileD256));

    qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(total_slots, NH + NKV), HEAD_DIM>>>(
        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
        d_qo.as<fp16>(), d_go.as<fp16>(),
        d_nw.as<fp16>(), d_nw.as<fp16>(),
        d_cos.as<fp16>(), d_sin.as<fp16>(),
        d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
        d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
        NH, NKV, 64, block_size, 1e-6f);
    check_cuda(cudaGetLastError(), "populate INT4 KV cache");

    std::vector<fp16> q_buf(static_cast<size_t>(T) * NH * HEAD_DIM);
    for (auto& x : q_buf) x = __float2half(dist(rng));

    std::vector<int32_t> sel_blocks(static_cast<size_t>(T) * block_topk, 0);
    std::vector<int32_t> sel_counts(T, -1);
    if (sparse) {
        for (int s = 0; s < num_seqs; ++s) {
            int qs = static_cast<int>(query_starts[s]);
            int qe = static_cast<int>(query_starts[s + 1]);
            int ctx = static_cast<int>(context_lens[s]);
            for (int t = qs; t < qe; ++t) {
                int attend_len = ctx - (qe - 1 - t);
                int nb_q = attend_len / cr;
                if (nb_q <= block_topk) {
                    sel_counts[t] = -1;
                } else {
                    sel_counts[t] = block_topk;
                    std::vector<int32_t> pools(nb_q);
                    std::iota(pools.begin(), pools.end(), 0);
                    std::shuffle(pools.begin(), pools.end(), rng);
                    for (int k = 0; k < block_topk; ++k) {
                        sel_blocks[static_cast<size_t>(t) * block_topk + k] = pools[k];
                    }
                }
            }
        }
    }

    DevBuf d_q, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out, d_partials;
    d_q.upload(q_buf); d_qs.upload(query_starts); d_ctx.upload(context_lens);
    d_bt.upload(block_tables); d_sb.upload(sel_blocks); d_sc.upload(sel_counts);
    d_out.alloc(static_cast<size_t>(T) * NH * HEAD_DIM * sizeof(fp16));
    if (partitions > 1) {
        d_partials.alloc(static_cast<size_t>(T) * NH * partitions * sizeof(Partial256));
    }

    check_cuda(cudaStreamSynchronize(nullptr), "finish attention fixture uploads");
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stream");

    auto launch = [&]() {
        if (use_tc) {
            check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true>(
                stream, d_q.as<fp16>(), d_kc.ptr, d_vc.ptr,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                T, num_seqs, NH, NKV, block_size, max_blocks_per_seq, cr, block_topk, sparse), name);
        } else if (use_generic) {
            auto kern = sparse
                ? qwen4_kv::paged_attention_d256_generic_int4_kernel<true>
                : qwen4_kv::paged_attention_d256_generic_int4_kernel<false>;
            kern<<<dim3(T, NH), 32, 0, stream>>>(
                d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out.as<fp16>(), num_seqs, NH, NKV, block_size, max_blocks_per_seq, cr, block_topk,
                nullptr, nullptr, nullptr);
        } else {
            const bool split = partitions > 1;
            auto kern = sparse
                ? (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true>
                         : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false>)
                : (split ? qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true>
                         : qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, false>);
            kern<<<dim3(T, NH / 8, partitions), 256, 0, stream>>>(
                d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out.as<fp16>(), d_partials.as<Partial256>(),
                num_seqs, NH, NKV, block_size, max_blocks_per_seq, cr, block_topk,
                nullptr, nullptr, nullptr);
            if (split) {
                auto merge = sparse ? qwen4_kv::merge_d256_kernel<true, true>
                                    : qwen4_kv::merge_d256_kernel<false, true>;
                merge<<<dim3(NH, T), 256, 0, stream>>>(
                    d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                    d_sc.as<int32_t>(), d_out.as<fp16>(), num_seqs, partitions);
            }
        }
        check_cuda(cudaGetLastError(), name);
    };

    if (test_graph_replay) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
        launch();
        check_cuda(cudaStreamEndCapture(stream, &graph), "end capture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");

        // Replay 1: original metadata
        check_cuda(cudaGraphLaunch(exec, stream), "graph replay 1");
        check_cuda(cudaStreamSynchronize(stream), "sync replay 1");
        auto h_kc = d_kc.download<QuantTileD256>(n_tiles, stream);
        auto h_vc = d_vc.download<QuantTileD256>(n_tiles, stream);
        auto h_out1 = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
        auto ref1 = ref_attention(
            q_buf, h_kc, h_vc, query_starts, context_lens, block_tables,
            sparse ? &sel_blocks : nullptr, sparse ? &sel_counts : nullptr,
            NH, NKV, block_size, max_blocks_per_seq, cr, block_topk);
        float rel1 = 0.0f;
        float max1 = compare_fp16_to_ref(h_out1, ref1, &rel1);
        require(max1 < 2e-3f, std::string(name) + " replay 1 max_err=" + std::to_string(max1));

        // Replay 2: grow context_lens by 1 (and mutate Q + sel_blocks if sparse) without re-capturing!
        std::vector<uint32_t> ctx2 = context_lens;
        for (auto& c : ctx2) {
            if (c + 1 <= static_cast<uint32_t>(max_blocks_per_seq * block_size)) c += 1;
        }
        for (auto& x : q_buf) x = __float2half(dist(rng));
        if (sparse) {
            for (int s = 0; s < num_seqs; ++s) {
                int qs = static_cast<int>(query_starts[s]);
                int qe = static_cast<int>(query_starts[s + 1]);
                for (int t = qs; t < qe; ++t) {
                    int attend_len = static_cast<int>(ctx2[s]) - (qe - 1 - t);
                    int nb_q = attend_len / cr;
                    if (nb_q <= block_topk) {
                        sel_counts[t] = -1;
                    } else {
                        sel_counts[t] = block_topk;
                        std::vector<int32_t> pools(nb_q);
                        std::iota(pools.begin(), pools.end(), 0);
                        std::shuffle(pools.begin(), pools.end(), rng);
                        for (int k = 0; k < block_topk; ++k) sel_blocks[static_cast<size_t>(t) * block_topk + k] = pools[k];
                    }
                }
            }
            d_sb.upload(sel_blocks, stream);
            d_sc.upload(sel_counts, stream);
        }
        d_q.upload(q_buf, stream);
        d_ctx.upload(ctx2, stream);
        check_cuda(cudaGraphLaunch(exec, stream), "graph replay 2");
        check_cuda(cudaStreamSynchronize(stream), "sync replay 2");

        auto h_out2 = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
        auto ref2 = ref_attention(
            q_buf, h_kc, h_vc, query_starts, ctx2, block_tables,
            sparse ? &sel_blocks : nullptr, sparse ? &sel_counts : nullptr,
            NH, NKV, block_size, max_blocks_per_seq, cr, block_topk);
        float rel2 = 0.0f;
        float max2 = compare_fp16_to_ref(h_out2, ref2, &rel2);
        require(max2 < 2e-3f, std::string(name) + " replay 2 max_err=" + std::to_string(max2));

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        std::printf("[PASS] %s (graph replay x2: max_err=%.5f/%.5f, rel_rms=%.6f/%.6f)\n",
                    name, max1, max2, rel1, rel2);
    } else {
        launch();
        check_cuda(cudaStreamSynchronize(stream), name);
        auto h_kc = d_kc.download<QuantTileD256>(n_tiles, stream);
        auto h_vc = d_vc.download<QuantTileD256>(n_tiles, stream);
        auto h_out = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
        auto ref = ref_attention(
            q_buf, h_kc, h_vc, query_starts, context_lens, block_tables,
            sparse ? &sel_blocks : nullptr, sparse ? &sel_counts : nullptr,
            NH, NKV, block_size, max_blocks_per_seq, cr, block_topk);
        float rel = 0.0f;
        float max_err = compare_fp16_to_ref(h_out, ref, &rel);
        require(max_err < 2e-3f, std::string(name) + " max_err=" + std::to_string(max_err));
        std::printf("[PASS] %s (max_err=%.5f, rel_rms=%.6f)\n", name, max_err, rel);
    }
    cudaStreamDestroy(stream);
}

void test_attention_matrix() {
    // 1. Small decode (ctx=1, 17, 129) with permuted physical blocks, split-K & graph replay
    {
        std::vector<int32_t> bt = {15, 2, 11, 0, 9, 4, 13, 7, 1, 14};
        run_attention_case("Test 2a: decode ctx=1 dense split=64 + graph",
                           16, 2, 16, {0, 1}, {1}, bt, 10, 16, false, 64, false, true, 101);
        run_attention_case("Test 2b: decode ctx=129 dense split=32 + graph",
                           16, 2, 16, {0, 1}, {129}, bt, 10, 16, false, 32, false, true, 102);
    }
    // 2. Mixed batch (chunked prefill + decode + fresh prefill) with non-contiguous block tables
    {
        std::vector<int32_t> bt = {
            // seq 0 (ctx=95, 6 blocks)
            19, 3, 14, 7, 22, 1, 0, 0,
            // seq 1 (ctx=37, 3 blocks)
            18, 5, 11, 0, 0, 0, 0, 0,
            // seq 2 (ctx=113, 8 blocks)
            23, 2, 17, 6, 20, 9, 12, 4
        };
        run_attention_case("Test 2c: mixed batch prefill+decode dense non-split",
                           16, 2, 16, {0, 31, 32, 49}, {95, 37, 113}, bt, 8, 24, false, 1, false, false, 103);
        run_attention_case("Test 2d: mixed batch prefill+decode dense split=4",
                           16, 2, 16, {0, 12, 13, 20}, {95, 37, 113}, bt, 8, 24, false, 4, false, false, 104);
    }
    // 3. Crossing QSA threshold: 2050 (dense fallback inside sparse kernel) -> 2051 -> 2052 (sparse) -> 2403 (sparse + tail)
    {
        const int num_blocks = 160; // 2560 slots
        std::vector<int32_t> bt(num_blocks);
        std::iota(bt.begin(), bt.end(), 0);
        std::mt19937 rng(777);
        std::shuffle(bt.begin(), bt.end(), rng);
        run_attention_case("Test 2e: QSA boundary ctx=2050 (dense fallback -> 2051) split=64 + graph",
                           16, 2, 16, {0, 1}, {2050}, bt, num_blocks, num_blocks, true, 64, false, true, 105);
        run_attention_case("Test 2f: QSA boundary ctx=2051 -> 2052 (crosses into sparse!) split=64 + graph",
                           16, 2, 16, {0, 1}, {2051}, bt, num_blocks, num_blocks, true, 64, false, true, 106);
        run_attention_case("Test 2g: QSA sparse ctx=2403 (tail=3) split=64 + graph",
                           16, 2, 16, {0, 1}, {2403}, bt, num_blocks, num_blocks, true, 64, false, true, 107);
        run_attention_case("Test 2h: QSA sparse mixed prefill crossing 2051..2060 non-split",
                           16, 2, 16, {0, 16}, {2060}, bt, num_blocks, num_blocks, true, 1, false, false, 108);
        bool tc = false;
        check_cuda(qwen4_attn::query_tc_prefill_supported<true>(tc), "query INT4 prefill support");
        if (tc) {
            run_attention_case("INT4 TC dense prefill with a decoding sequence",
                               8, 1, 16, {0, 131, 132}, {154, 58}, bt, 80, num_blocks, false, 1, false, false, 111, true);
            run_attention_case("INT4 TC sparse union crossing 2051 with a partial tile",
                               8, 1, 16, {0, 131}, {2119}, bt, num_blocks, num_blocks, true, 1, false, true, 112, true);
        }
    }
    // 4. Generic D256 kernel (GQA=2, not multiple of 8) dense & sparse
    {
        const int num_blocks = 140;
        std::vector<int32_t> bt(num_blocks);
        std::iota(bt.begin(), bt.end(), 0);
        std::reverse(bt.begin(), bt.end());
        run_attention_case("Test 2i: generic D256 GQA=2 dense",
                           4, 2, 16, {0, 5, 6}, {65, 33},
                           [&]() {
                               std::vector<int32_t> b2(2 * 8, 0);
                               for (int i = 0; i < 5; ++i) b2[i] = 15 - i;
                               for (int i = 0; i < 3; ++i) b2[8 + i] = i + 20;
                               return b2;
                           }(),
                           8, 32, false, 1, true, false, 109);
        run_attention_case("Test 2j: generic D256 GQA=2 QSA sparse ctx=2107",
                           4, 2, 16, {0, 4}, {2107}, bt, num_blocks, num_blocks, true, 1, true, false, 110);
    }
}

// ============================================================================
// Test 3: Cancel & Physical Block Reuse (Zero Stale Leakage)
// ============================================================================
void test_cancel_and_reuse() {
    const int NH = 16, NKV = 2, block_size = 16, num_blocks = 8;
    std::mt19937 rng(999);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(128, 64, 10000000.0f, cos_h, sin_h);
    DevBuf d_nw, d_cos, d_sin, d_kc, d_vc;
    d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
    size_t n_tiles = static_cast<size_t>(num_blocks) * NKV * block_size;
    d_kc.alloc(n_tiles * sizeof(QuantTileD256));
    d_vc.alloc(n_tiles * sizeof(QuantTileD256));

    // Phase A: Sequence A fills physical blocks {5, 2, 7} (48 slots) with large positive values (+20).
    auto write_seq = [&](const std::vector<int32_t>& phys_blocks, int len, float v_bias) {
        std::vector<fp16> qg(static_cast<size_t>(len) * NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr(static_cast<size_t>(len) * NKV * HEAD_DIM);
        std::vector<fp16> vr(static_cast<size_t>(len) * NKV * HEAD_DIM);
        std::vector<uint32_t> pos(len);
        std::vector<int32_t> slots(len);
        for (int i = 0; i < len; ++i) {
            pos[i] = i;
            slots[i] = phys_blocks[i / block_size] * block_size + (i % block_size);
        }
        for (auto& x : kr) x = __float2half(dist(rng));
        for (auto& x : vr) x = __float2half(v_bias + 0.25f * dist(rng));

        DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_pos, d_sl;
        d_qg.upload(qg); d_kr.upload(kr); d_vr.upload(vr);
        d_pos.upload(pos); d_sl.upload(slots);
        d_qo.alloc(static_cast<size_t>(len) * NH * HEAD_DIM * sizeof(fp16));
        d_go.alloc(static_cast<size_t>(len) * NH * HEAD_DIM * sizeof(fp16));
        qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(len, NH + NKV), HEAD_DIM>>>(
            d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
            d_qo.as<fp16>(), d_go.as<fp16>(),
            d_nw.as<fp16>(), d_nw.as<fp16>(),
            d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
            NH, NKV, 64, block_size, 1e-6f);
        check_cuda(cudaGetLastError(), "write_seq");
    };

    write_seq({5, 2, 7}, 48, +20.0f);
    // Cancel Sequence A; reuse exact same physical blocks in a different order {7, 5} for Sequence B (-10).
    write_seq({7, 5}, 29, -10.0f);
    check_cuda(cudaDeviceSynchronize(), "sync cancel_reuse");

    std::vector<fp16> q_buf(NH * HEAD_DIM);
    for (auto& x : q_buf) x = __float2half(dist(rng));
    std::vector<uint32_t> qs = {0, 1}, ctx = {29};
    std::vector<int32_t> bt = {7, 5};
    DevBuf d_q, d_qs, d_ctx, d_bt, d_out, d_partials;
    d_q.upload(q_buf); d_qs.upload(qs); d_ctx.upload(ctx); d_bt.upload(bt);
    d_out.alloc(NH * HEAD_DIM * sizeof(fp16));
    d_partials.alloc(NH * 32 * sizeof(Partial256));

    qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true><<<dim3(1, NH / 8, 32), 256>>>(
        d_q.as<fp16>(), d_kc.as<QuantTileD256>(), d_vc.as<QuantTileD256>(),
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        nullptr, nullptr, d_out.as<fp16>(), d_partials.as<Partial256>(),
        1, NH, NKV, block_size, 2, 4, 512);
    qwen4_kv::merge_d256_kernel<false, true><<<dim3(NH, 1), 256>>>(
        d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
        nullptr, d_out.as<fp16>(), 1, 32);
    check_cuda(cudaDeviceSynchronize(), "sync reuse attn");

    auto h_kc = d_kc.download<QuantTileD256>(n_tiles);
    auto h_vc = d_vc.download<QuantTileD256>(n_tiles);
    auto h_out = d_out.download<fp16>(NH * HEAD_DIM);
    auto ref = ref_attention(q_buf, h_kc, h_vc, qs, ctx, bt, nullptr, nullptr, NH, NKV, block_size, 2, 4, 512);
    float rel = 0.0f;
    float max_err = compare_fp16_to_ref(h_out, ref, &rel);
    require(rel < 1e-3f && max_err < 0.01f, "reuse attention mismatch: max=" + std::to_string(max_err) + " rel=" + std::to_string(rel));
    // Output must reflect Sequence B (mean ~ -10, all elements negative), never Sequence A (+20).
    double mean_b = 0.0;
    for (fp16 v : h_out) {
        float fv = __half2float(v);
        require(fv < 0.0f, "stale Sequence A value leaked after cancel/reuse: " + std::to_string(fv));
        mean_b += fv;
    }
    mean_b /= static_cast<double>(h_out.size());
    require(mean_b < -9.0 && mean_b > -11.0, "unexpected Sequence B mean: " + std::to_string(mean_b));
    std::printf("[PASS] Test 3: Cancel and physical page reuse (max_err=%.5f, rel_rms=%.6f)\n", max_err, rel);
}

// The attention gather visits all scores above the cutoff in pool order,
// then the lowest pool IDs tied at the cutoff. Check the exact order, not just the set.
void test_qsa_selection() {
    constexpr int offset = 3, rows = 9, stride = 65553, k = 512, cr = 4;
    const std::vector<uint32_t> starts{0, 5, 7, 9, 12};
    const std::vector<uint32_t> contexts{(k + 1) * cr, 2133 * cr, 8192 * cr, stride * cr};
    std::vector<uint32_t> scores(rows * stride);
    std::mt19937 rng(4819);
    for (int r = 0; r < rows; ++r) {
        for (int p = 0; p < stride; ++p) {
            uint32_t score = 0;
            if (r % 4 == 1) score = rng() % 4;
            if (r % 4 == 2) score = rng() >> 1;
            if (r % 4 == 3) score = 0x40000000u + (p & 1);
            scores[r * stride + p] = score;
        }
    }
    DevBuf qs, ctx, src, dst, cnt;
    qs.upload(starts);
    ctx.upload(contexts);
    src.upload(scores);
    dst.upload(std::vector<int32_t>((offset + rows) * k, -1));
    cnt.upload(std::vector<int32_t>(offset + rows, -2));
    qwen4_kv::qsa_select_topk_kernel<<<rows, 256>>>(
        qs.as<uint32_t>(), ctx.as<uint32_t>(), src.as<uint32_t>(), dst.as<int32_t>(),
        cnt.as<int32_t>(), offset, contexts.size(), stride, cr, k);
    check_cuda(cudaGetLastError(), "launch QSA selection");
    auto ids = dst.download<int32_t>((offset + rows) * k);
    auto counts = cnt.download<int32_t>(offset + rows);
    for (int t = 0; t < rows + offset; ++t) {
        int s = std::upper_bound(starts.begin(), starts.end(), t) - starts.begin() - 1;
        int n = (contexts[s] - (starts[s + 1] - 1 - t)) / cr;
        require(counts[t] == (t < offset ? -2 : n <= k ? -1 : k), "QSA count");
        if (t < offset || n <= k) continue;
        auto first = scores.begin() + (t - offset) * stride;
        std::vector<uint32_t> ranked(first, first + n);
        std::nth_element(ranked.begin(), ranked.begin() + k - 1, ranked.end(), std::greater<uint32_t>());
        const auto cutoff = ranked[k - 1];
        std::vector<int32_t> expected;
        for (int i = 0; i < n; ++i) if (first[i] > cutoff) expected.push_back(i);
        for (int i = 0; i < n && expected.size() < k; ++i) if (first[i] == cutoff) expected.push_back(i);
        require(std::equal(expected.begin(), expected.end(), ids.begin() + t * k), "QSA ordered selection");
    }
    std::printf("[PASS] QSA ordered top-k with mixed contexts, ties and offset\n");
}

// The first visual position of a pool may arrive before the remaining keys.
// A rejected draft may also complete that pool speculatively and wrap the history.
template<int T, int HIST, int VERIFY>
void test_qsa_history() {
    constexpr int DK = 128, CR = 4, BLOCK = 16, PAGES = T / BLOCK;
    constexpr int WIDTH = 2 * DK;  // One query head and one key.
    using qwen4_kv::QsaRopePos;
    DevBuf qk, pool, hist, coords, positions, grid, slots, starts, lengths, pages, seq, norm, cos, sin;
    std::vector<fp16> x(T * WIDTH), co, si;
    std::vector<uint32_t> p(T);
    std::vector<ushort2> hw(T);
    std::vector<int32_t> physical(T);
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (auto& v : x) v = __float2half(dist(rng));
    for (int t = 0; t < T; ++t) {
        p[t] = t / 8;
        hw[t] = make_ushort2(t / 4, t % 8);
        physical[t] = t ^ BLOCK;
    }
    build_rope_tables(T, 64, 10000.0f, co, si);
    cos.upload(co); sin.upload(si); positions.upload(p); grid.upload(hw); slots.upload(physical);
    norm.upload(std::vector<fp16>(DK, __float2half(0.0f)));
    std::vector<int32_t> blocks(PAGES);
    for (int i = 0; i < PAGES; ++i) blocks[i] = i ^ 1;
    pages.upload(blocks);
    seq.upload(std::vector<int32_t>{1});
    hist.alloc(2 * HIST * DK * sizeof(fp16));
    pool.alloc(T / CR * DK * sizeof(fp16));
    coords.alloc(T / CR * sizeof(QsaRopePos));
    auto step = [&](int pos, int count, bool reject_tail = false) {
        std::vector<fp16> rows(x.begin() + pos * WIDTH, x.begin() + (pos + count) * WIDTH);
        if (reject_tail) std::fill(rows.begin() + WIDTH, rows.end(), __float2half(1.0f));
        qk.upload(rows);
        starts.upload(std::vector<uint32_t>{0, static_cast<uint32_t>(count)});
        lengths.upload(std::vector<uint32_t>{static_cast<uint32_t>(pos + count)});
        qwen4_kv::qsa_record_positions_kernel<<<(count + 31) / 32, 32>>>(
            coords.as<QsaRopePos>(), slots.as<int32_t>() + pos, positions.as<uint32_t>() + pos,
            grid.as<ushort2>() + pos, count, CR);
        qwen4_kv::qsa_pool_update_kernel<<<dim3(count / CR + 1, 1), DK>>>(
            qk.as<fp16>(), hist.as<fp16>(), pool.as<fp16>(), coords.as<QsaRopePos>(), norm.as<fp16>(),
            cos.as<fp16>(), sin.as<fp16>(), starts.as<uint32_t>(), lengths.as<uint32_t>(),
            pages.as<int32_t>(), seq.as<int32_t>(), PAGES, BLOCK, CR, 1, DK, 64, HIST, 1e-6f, 11, 10);
        check_cuda(cudaDeviceSynchronize(), "QSA history step");
    };
    step(0, T);
    auto expected = pool.download<fp16>(T / CR * DK);
    check_cuda(cudaMemset(pool.ptr, 0, pool.bytes), "clear pooled keys");
    check_cuda(cudaMemset(coords.ptr, 0, coords.bytes), "clear pool positions");
    step(0, HIST - 2);
    step(HIST - 2, VERIFY, true);  // Only the anchor is committed.
    step(HIST - 1, 2);
    step(HIST + 1, T - HIST - 1);
    auto actual = pool.download<fp16>(T / CR * DK);
    require(std::memcmp(expected.data(), actual.data(), pool.bytes) == 0, "QSA pooled keys after rollback");
    auto saved = coords.download<QsaRopePos>(T / CR);
    for (int t = 0; t < T; t += CR) {
        const auto& r = saved[physical[t] / CR];
        require(r.pos == p[t] && r.row == hw[t].x && r.col == hw[t].y, "QSA visual pool start");
    }
    std::printf("[PASS] QSA visual positions, split pools and %d rejected draft tokens\n", VERIFY - 1);
}

#if CUDART_VERSION >= 12080
void test_ngram_lookup(int suffix_len, int window) {
    DevBuf history, pages, anchor, pos, slot, draft;
    history.alloc(160 * sizeof(uint32_t));
    pages.upload(std::vector<int32_t>{1, 0, 3, 2, 5, 4, 7, 6, 9, 8});
    pos.alloc(sizeof(uint32_t));
    anchor.alloc(sizeof(uint32_t));
    slot.alloc(sizeof(int32_t));
    constexpr int drafts = 7;
    draft.alloc(drafts * sizeof(uint32_t));
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check_cuda(cudaStreamCreate(&stream), "ngram stream");
    auto branch = speculative::capture_branch(stream, graph, 2, [&](cudaGraphConditionalHandle handle) {
        qwen4_ngram::propose_kernel<<<1, 512, 0, stream>>>(
            handle, history.as<uint32_t>(), pages.as<int32_t>(), slot.as<int32_t>(),
            anchor.as<uint32_t>(), pos.as<uint32_t>(), draft.as<uint32_t>(), 16, drafts, suffix_len, window, nullptr);
    });
    speculative::capture(stream, branch.arms[0], [&] {
        check_cuda(cudaMemsetAsync(draft.ptr, 0xff, draft.bytes, stream), "MTP fallback marker");
    });
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "ngram instantiate");

    auto replay = [&](uint32_t last, uint32_t period, bool hit) {
        std::vector<uint32_t> buf(160, 0);
        for (uint32_t i = 0; i < last; ++i) buf[i ^ 16] = 10 + i % period;
        history.upload(buf, stream);
        pos.upload(std::vector<uint32_t>{last}, stream);
        anchor.upload(std::vector<uint32_t>{10 + last % period}, stream);
        slot.upload(std::vector<int32_t>{static_cast<int32_t>(last ^ 16)}, stream);
        check_cuda(cudaGraphLaunch(exec, stream), "ngram replay");
        const auto got = draft.download<uint32_t>(drafts, stream);
        for (uint32_t i = 0; i < got.size(); ++i) {
            const uint32_t expected = hit ? 10 + (last + i + 1) % period : 0xffffffffu;
            require(got[i] == expected, "ngram suffix boundary or periodic continuation");
        }
    };
    replay(suffix_len - 1, 1, false);
    replay(suffix_len, 1, true);
    replay(suffix_len, 2, false);
    replay(suffix_len + 1, 2, window >= 2);
    replay(suffix_len + 7, 3, window >= 3);
    check_cuda(cudaGraphExecDestroy(exec), "destroy ngram exec");
    check_cuda(cudaGraphDestroy(graph), "destroy ngram graph");
    check_cuda(cudaStreamDestroy(stream), "destroy ngram stream");
    std::printf("[PASS] Qwen4 ngram graph replay, suffix=%d window=%d periods 1..3\n", suffix_len, window);
}

void test_ngram_history() {
    DevBuf history, tokens, slots, result;
    constexpr uint32_t unused = 0xffffffffu;
    history.upload(std::vector<uint32_t>(32, unused));
    // The first row belongs to another sequence. The text crosses a reversed page boundary.
    tokens.upload(std::vector<uint32_t>{99, 12, 13});
    slots.upload(std::vector<int32_t>{7, 30, 31, 0, 1, 2, 3});
    qwen4_ngram::record_step_history_kernel<<<1, 32>>>(
        tokens.as<uint32_t>() + 1, slots.as<int32_t>() + 1, 2,
        history.as<uint32_t>());

    // Two accepted drafts and a correction. The correction becomes the next anchor.
    result.upload(std::vector<uint32_t>{3, 14, 15, 27, 28, 29});
    qwen4_ngram::commit_kernel<<<1, 32>>>(
        history.as<uint32_t>(), slots.as<int32_t>() + 2, result.as<uint32_t>(), nullptr, nullptr, 16, 0, 0, 5);
    auto expected = std::vector<uint32_t>(32, unused);
    expected[30] = 12;
    expected[31] = 13;
    expected[0] = 14;
    expected[1] = 15;
    require(history.download<uint32_t>(32) == expected, "ngram history included a correction or rejected draft");
    std::printf("[PASS] Qwen4 ngram history across page boundaries and partial acceptance\n");
}

void test_suffix_lookahead() {
    // The bonus at position 32 has no page yet. Check the overlap and a
    // correction against the committed prefix, ignoring unaccepted tokens.
    DevBuf history, pages, pos, slots, result, draft;
    pages.upload(std::vector<int32_t>{1, 0});
    pos.upload(std::vector<uint32_t>{24});
    slots.upload(std::vector<int32_t>{8, 9, 10, 11, 12, 13, 14, 15});
    std::vector<uint32_t> text(48, 999);
    for (int i = 0; i <= 24; ++i) text[i ^ 16] = 10 + i % 3;
    history.upload(text);
    result.upload(std::vector<uint32_t>{8, 11, 12, 10, 11, 12, 10, 11, 12, 0});
    auto lookahead = [&] {
        qwen4_ngram::commit_kernel<<<1, 512>>>(
            history.as<uint32_t>(), slots.as<int32_t>(), result.as<uint32_t>(),
            pages.as<int32_t>(), pos.as<uint32_t>(), 16, 24, 32768, 8);
        return result.download<uint32_t>(10).back();
    };
    require(lookahead() == 3, "suffix crossing unallocated bonus page");
    draft.alloc(31 * sizeof(uint32_t));
    DevBuf next_slot, next_pos;
    next_slot.upload(std::vector<int32_t>{32});
    next_pos.upload(std::vector<uint32_t>{32});
    qwen4_ngram::propose_kernel<<<1, 32>>>(
        {}, history.as<uint32_t>(), pages.as<int32_t>(), next_slot.as<int32_t>(),
        result.as<uint32_t>() + 8, next_pos.as<uint32_t>(), draft.as<uint32_t>(),
        16, 31, 24, 32768, result.as<uint32_t>() + 9);
    const auto got = draft.download<uint32_t>(31);
    for (uint32_t i = 0; i < got.size(); ++i) require(got[i] == 10 + i % 3, "wide overlapping suffix");
    result.upload(std::vector<uint32_t>{2, 11, 777, 10, 11, 12, 10, 11, 12, 3});
    require(lookahead() == 0, "stale suffix after correction");
    std::printf("[PASS] Qwen4 suffix lookahead at page end, overlap and correction\n");
}
#endif

// ============================================================================
// Test 4: 256K Pool Allocation (10 full layers + QSA) & Long-Position Kernel Test
// (Explicitly tests pool allocation + sparse attention at pos=262143; NOT 256K generation.)
// ============================================================================
void test_256k_pool_and_long_positions() {
    constexpr uint32_t NUM_FULL_LAYERS = 10;
    constexpr uint32_t MAX_SEQ = 262144;
    constexpr uint32_t BLOCK_SIZE = 16;
    constexpr uint32_t NUM_BLOCKS = MAX_SEQ / BLOCK_SIZE; // 16384
    constexpr uint32_t NH = 16, NKV = 2, CR = 4, TOPK = 512;

    size_t fp16_layer_bytes = qwen4_kv::kv_layer_bytes(NUM_BLOCKS, NKV, BLOCK_SIZE, HEAD_DIM, false);
    size_t int4_layer_bytes = qwen4_kv::kv_layer_bytes(NUM_BLOCKS, NKV, BLOCK_SIZE, HEAD_DIM, true);
    require(fp16_layer_bytes == 268435456ULL, "FP16 256K plane must be 256 MiB");
    require(int4_layer_bytes == 75497472ULL, "INT4 256K plane must be 72 MiB");

    size_t free_before = 0, total_vram = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_vram), "cudaMemGetInfo before 256K");

    // Only pooled QSA keys scale with the page count. Raw history is per sequence.
    size_t qsa_pool_bytes = static_cast<size_t>(NUM_BLOCKS) * (BLOCK_SIZE / CR) * 128 * sizeof(fp16);
    size_t full_pool_need = static_cast<size_t>(NUM_FULL_LAYERS) * (2ULL * int4_layer_bytes + qsa_pool_bytes)
                          + 384ULL * 1024 * 1024;
    uint32_t alloc_layers = (free_before >= full_pool_need) ? NUM_FULL_LAYERS : 1u;
    std::vector<DevBuf> k_layers(alloc_layers), v_layers(alloc_layers);
    std::vector<DevBuf> qsa_pool(alloc_layers);
    for (uint32_t l = 0; l < alloc_layers; ++l) {
        k_layers[l].alloc(int4_layer_bytes);
        v_layers[l].alloc(int4_layer_bytes);
        qsa_pool[l].alloc(qsa_pool_bytes);
    }
    const uint32_t test_layer = alloc_layers - 1u;
    size_t free_after = 0;
    check_cuda(cudaMemGetInfo(&free_after, &total_vram), "cudaMemGetInfo after 256K");
    double kv_gib = static_cast<double>(alloc_layers * 2ULL * int4_layer_bytes) / (1024.0 * 1024.0 * 1024.0);
    double qsa_gib = static_cast<double>(alloc_layers * qsa_pool_bytes) / (1024.0 * 1024.0 * 1024.0);
    double delta_gib = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0 * 1024.0);

    // Build a reversed/permuted 16,384-block table spanning the entire 256K pool.
    std::vector<int32_t> bt(NUM_BLOCKS);
    for (uint32_t b = 0; b < NUM_BLOCKS; ++b) {
        bt[b] = static_cast<int32_t>((b * 4099u + 12345u) % NUM_BLOCKS);
    }
    // Select 512 pools spread across [0 .. 65534] (including 0, 16384, 32768, 49152, 65534) + tail [262140..262142].
    // Context length = 262143 (so tail = 3 tokens at 262140, 262141, 262142 -> max pos 262142; also test 262144 in replay!).
    const uint32_t ctx1 = 262143;
    const uint32_t ctx2 = 262144;
    std::vector<int32_t> sel_blocks(TOPK);
    for (uint32_t i = 0; i < TOPK; ++i) {
        uint32_t p = (i * 127u) % 65535u;
        if (i == TOPK - 1) p = 65534u;
        sel_blocks[i] = static_cast<int32_t>(p);
    }

    // Collect every logical position touched by sel_blocks + tail [262140..262143], and write real INT4 tiles there.
    std::vector<uint32_t> write_pos;
    std::vector<int32_t> write_slots;
    for (int32_t p : sel_blocks) {
        for (uint32_t off = 0; off < CR; ++off) {
            uint32_t pos = static_cast<uint32_t>(p) * CR + off;
            write_pos.push_back(pos);
            write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
        }
    }
    for (uint32_t pos = 262140; pos < 262144; ++pos) {
        write_pos.push_back(pos);
        write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
    }

    const int W = static_cast<int>(write_pos.size());
    std::mt19937 rng(256256);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<fp16> qg(static_cast<size_t>(W) * NH * 2 * HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> kr(static_cast<size_t>(W) * NKV * HEAD_DIM);
    std::vector<fp16> vr(static_cast<size_t>(W) * NKV * HEAD_DIM);
    for (auto& x : kr) x = __float2half(dist(rng));
    for (auto& x : vr) x = __float2half(dist(rng));
    std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(MAX_SEQ, 64, 10000000.0f, cos_h, sin_h);

    DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
    d_qg.upload(qg); d_kr.upload(kr); d_vr.upload(vr);
    d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
    d_pos.upload(write_pos); d_sl.upload(write_slots);
    d_qo.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));
    d_go.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));

    qwen4_kv::qk_norm_rope_cache_int4_kernel<<<dim3(W, NH + NKV), HEAD_DIM>>>(
        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
        d_qo.as<fp16>(), d_go.as<fp16>(),
        d_nw.as<fp16>(), d_nw.as<fp16>(),
        d_cos.as<fp16>(), d_sin.as<fp16>(),
        d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
        k_layers[test_layer].as<QuantTileD256>(), v_layers[test_layer].as<QuantTileD256>(),
        NH, NKV, 64, BLOCK_SIZE, 1e-6f);
    check_cuda(cudaGetLastError(), "256K long-position INT4 write");
    check_cuda(cudaDeviceSynchronize(), "sync 256K write");

    // Capture a sparse split-K graph at 256K and replay at ctx=262143 and ctx=262144 (with pool 65535!).
    std::vector<fp16> q_buf(NH * HEAD_DIM);
    for (auto& x : q_buf) x = __float2half(dist(rng));
    std::vector<uint32_t> qs = {0, 1}, ctx_v = {ctx1};
    std::vector<int32_t> sc_v = {static_cast<int32_t>(TOPK)};
    DevBuf d_q, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out, d_partials;
    d_q.upload(q_buf); d_qs.upload(qs); d_ctx.upload(ctx_v); d_bt.upload(bt);
    d_sb.upload(sel_blocks); d_sc.upload(sc_v);
    d_out.alloc(NH * HEAD_DIM * sizeof(fp16));
    d_partials.alloc(NH * 64 * sizeof(Partial256));

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create 256K stream");
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin 256K capture");
    qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true><<<dim3(1, NH / 8, 64), 256, 0, stream>>>(
        d_q.as<fp16>(), k_layers[test_layer].as<QuantTileD256>(), v_layers[test_layer].as<QuantTileD256>(),
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        d_out.as<fp16>(), d_partials.as<Partial256>(),
        1, NH, NKV, BLOCK_SIZE, NUM_BLOCKS, CR, TOPK);
    qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
        d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
        d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 64);
    check_cuda(cudaStreamEndCapture(stream, &graph), "end 256K capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate 256K graph");

    // Download only the tested layer cache (72 MiB each) for exact CPU dequantized reference verification.
    size_t n_tiles = static_cast<size_t>(NUM_BLOCKS) * NKV * BLOCK_SIZE;
    auto h_kc = k_layers[test_layer].download<QuantTileD256>(n_tiles, stream);
    auto h_vc = v_layers[test_layer].download<QuantTileD256>(n_tiles, stream);

    check_cuda(cudaGraphLaunch(exec, stream), "256K replay 1");
    check_cuda(cudaStreamSynchronize(stream), "sync 256K replay 1");
    auto out1 = d_out.download<fp16>(NH * HEAD_DIM, stream);
    auto ref1 = ref_attention(q_buf, h_kc, h_vc, qs, ctx_v, bt, &sel_blocks, &sc_v,
                                           NH, NKV, BLOCK_SIZE, NUM_BLOCKS, CR, TOPK);
    float err1 = compare_fp16_to_ref(out1, ref1);
    require(err1 < 2e-3f, "256K ctx=262143 err=" + std::to_string(err1));

    // Replay at ctx=262144 with pool 65535 (positions 262140..262143) selected!
    ctx_v[0] = ctx2;
    sel_blocks[0] = 65535;
    d_ctx.upload(ctx_v, stream);
    d_sb.upload(sel_blocks, stream);
    check_cuda(cudaGraphLaunch(exec, stream), "256K replay 2");
    check_cuda(cudaStreamSynchronize(stream), "sync 256K replay 2");
    auto out2 = d_out.download<fp16>(NH * HEAD_DIM, stream);
    auto ref2 = ref_attention(q_buf, h_kc, h_vc, qs, ctx_v, bt, &sel_blocks, &sc_v,
                                           NH, NKV, BLOCK_SIZE, NUM_BLOCKS, CR, TOPK);
    float err2 = compare_fp16_to_ref(out2, ref2);
    require(err2 < 2e-3f, "256K ctx=262144 err=" + std::to_string(err2));

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    std::printf("[PASS] Test 4: 256K pool allocation (%u/%u layers INT4 KV=%.3f GiB + QSA=%.3f GiB, GPU delta=%.3f GiB) & long-pos sparse graph (ctx=262143/262144 max_err=%.5f/%.5f)\n",
                alloc_layers, NUM_FULL_LAYERS, kv_gib, qsa_gib, delta_gib, err1, err2);
}

// ============================================================================
// Test 5: C API Validation & Explicit Rejections (No Silent Fallback)
// ============================================================================
void test_c_api_validation() {
    auto make_model_cfg = [](uint32_t head_dim) {
        PerfuseCudaModelConfig cfg{};
        cfg.vocab_size = 1024;
        cfg.hidden_size = 2048;
        cfg.intermediate_size = 512;
        cfg.num_hidden_layers = 4;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = head_dim;
        cfg.max_seq_len = 2048;
        cfg.rms_norm_eps = 1e-6f;
        cfg.rope_theta = 10000000.0f;
        return cfg;
    };
    auto make_q4_cfg = []() {
        PerfuseCudaQwen4Config q4{};
        q4.layer_is_full_mask = 8ULL;
        q4.hc_count = 4;
        q4.hc_lowrank = 256;
        q4.linear_conv_kernel_dim = 4;
        q4.linear_num_key_heads = 16;
        q4.linear_num_value_heads = 32;
        q4.linear_key_head_dim = 128;
        q4.linear_value_head_dim = 128;
        q4.num_experts = 8;
        q4.num_experts_per_tok = 2;
        q4.moe_intermediate_size = 512;
        q4.shared_expert_intermediate_size = 512;
        q4.rotary_dim = 64;
        q4.indexer_n_heads = 4;
        q4.indexer_kv_heads = 1;
        q4.indexer_head_dim = 128;
        q4.indexer_budget = 2048;
        q4.indexer_compress_ratio = 4;
        q4.ple_layer_idx = -1;
        q4.ple_embed_dim = 2048;
        q4.ple_conv_kernel_size = 4;
        q4.ngram_size = 3;
        q4.heads_per_ngram = 8;
        q4.ple_eos_token_id = 1;
        q4.output_gate_sigmoid = 1;
        return q4;
    };

    // 1. Non-Qwen4 model must reject INT4 KV
    {
        auto cfg = make_model_cfg(256);
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create non-qwen4");
        int32_t rc = perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4);
        std::string err = last_api_error();
        perfuse_cuda_destroy(h);
        require(rc != 0 && err.find("Qwen4") != std::string::npos,
                "expected non-Qwen4 rejection, got rc=" + std::to_string(rc) + " err=" + err);
    }
    // 2. Qwen4 with unsupported head_dim (128) must reject INT4 KV
    {
        auto cfg = make_model_cfg(128);
        auto q4 = make_q4_cfg();
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 d128");
        require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 d128");
        int32_t rc = perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4);
        std::string err = last_api_error();
        perfuse_cuda_destroy(h);
        require(rc != 0 && err.find("256") != std::string::npos,
                "expected head_dim rejection, got rc=" + std::to_string(rc) + " err=" + err);
    }
    // 3. Unknown dtype code must be rejected
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 d256");
        require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 d256");
        int32_t rc = perfuse_cuda_configure_kv_cache_dtype(h, 42u);
        perfuse_cuda_destroy(h);
        require(rc != 0, "expected unknown kv_cache_dtype rejection");
    }
    // 4. Qwen4 D256 accepts INT4 & FP16 before weights, and rejects after a weight is loaded
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 valid");
        require(perfuse_cuda_configure_exl3(h) == 0, "configure exl3");
        require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 valid");
        require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "accept qwen4 d256 int4");
        require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_FP16) == 0, "accept qwen4 d256 fp16");
        require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "re-select int4 before weights");
        require(perfuse_cuda_configure_qwen4_mtp_options(h, 129, 1, 0) != 0, "reject oversized suffix");
        require(perfuse_cuda_configure_qwen4_mtp_options(h, 0, 0, 0) != 0, "reject empty window");
        require(perfuse_cuda_configure_qwen4_mtp_options(h, 0, 1, cfg.vocab_size / 128) != 0, "reject untrimmed subset");
        require(perfuse_cuda_configure_qwen4_mtp_options(h, 0, 1, 0) == 0, "allow exact MTP without lookup");
        require(perfuse_cuda_configure_qwen4_mtp_rounds(h) == 0, "restore automatic MTP options");

        const char* wname = "dummy.weight";
        int64_t shape[1] = {4};
        uint16_t data[4] = {0, 0, 0, 0};
        require(perfuse_cuda_load_weight(h, reinterpret_cast<const uint8_t*>(wname), std::strlen(wname),
                                         1u, shape, 1, reinterpret_cast<const uint8_t*>(data), sizeof(data)) == 0,
                "load dummy weight");
        int32_t rc_late = perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_FP16);
        require(perfuse_cuda_configure_qwen4_mtp_options(h, 0, 1, 0) != 0, "reject late MTP options");
        perfuse_cuda_destroy(h);
        require(rc_late != 0, "expected rejection when configuring kv_cache_dtype after loading weights");
    }
    // 5. Duplicate configure_qwen4 and invalid rotary_dim must be rejected
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 dup test");
        require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "first configure_qwen4");
        require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "set int4");
        int32_t rc_dup = perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0);
        perfuse_cuda_destroy(h);
        require(rc_dup != 0, "duplicate configure_qwen4 must be rejected");
    }
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        q4.rotary_dim = 258;
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 bad rotary_dim");
        int32_t rc_rot = perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0);
        perfuse_cuda_destroy(h);
        require(rc_rot != 0, "rotary_dim > head_dim must be rejected");
    }
    // 6. Qwen4 offload expert order validation, mixed-bitrate budgeting, and bit-reversed layer spread
    {
        auto cfg = make_model_cfg(256); // vocab=1024, hidden=2048 -> embed_bytes = 4 MiB
        auto q4 = make_q4_cfg();        // 4 layers x 8 experts, moe_intermediate=512
        const size_t L = cfg.num_hidden_layers;
        const size_t E = q4.num_experts;
        const uint64_t MIB = 1024ULL * 1024ULL;
        // Distinct coldest expert and mixed-bitrate size per layer:
        //   l=0: coldest e=3 (1 MiB), l=1: coldest e=5 (2 MiB),
        //   l=2: coldest e=2 (2 MiB), l=3: coldest e=6 (1 MiB).
        const uint32_t coldest[4] = {3, 5, 2, 6};
        std::vector<uint64_t> bytes(L * E, MIB);
        bytes[E + 5] = 2 * MIB;
        bytes[2 * E + 2] = 2 * MIB;
        std::vector<uint32_t> order(L * E);
        for (size_t l = 0; l < L; ++l) {
            for (size_t e = 0; e < E; ++e) {
                order[l * E + e] = static_cast<uint32_t>((coldest[l] + e) % E);
            }
        }
        auto make_ready = [&]() {
            uint64_t h = 0;
            require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 offload test");
            require(perfuse_cuda_configure_exl3(h) == 0, "configure exl3 offload test");
            require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 offload test");
            return h;
        };

        // Embed-only budget (4 MiB) does not require expert_order.
        {
            uint64_t h = make_ready();
            require(perfuse_cuda_plan_qwen4_offload(h, 4, 2048, nullptr, 0, nullptr, 0) == 0,
                    "embed-only offload without expert order");
            perfuse_cuda_destroy(h);
        }
        // Expert offload without order must fail fast.
        {
            uint64_t h = make_ready();
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, bytes.data(), bytes.size(), nullptr, 0) == -1,
                    "reject missing expert order");
            perfuse_cuda_destroy(h);
        }
        // Bad order length, out-of-range expert id, and duplicate expert id must fail fast.
        {
            uint64_t h = make_ready();
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, bytes.data(), bytes.size(), order.data(), order.size() - 1) == -1,
                    "reject short expert order");
            auto bad_range = order;
            bad_range[0] = static_cast<uint32_t>(E);
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, bytes.data(), bytes.size(), bad_range.data(), bad_range.size()) == -1,
                    "reject out-of-range expert id");
            auto bad_dup = order;
            bad_dup[1] = bad_dup[0];
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, bytes.data(), bytes.size(), bad_dup.data(), bad_dup.size()) == -1,
                    "reject duplicate expert id");
            perfuse_cuda_destroy(h);
        }
        // Only planned host projections undergo offload shape validation at upload.
        auto try_bad = [](uint64_t h, const char* name) {
            int64_t bad_shape[1] = {4};
            uint16_t dummy[4] = {};
            return perfuse_cuda_load_weight(h, reinterpret_cast<const uint8_t*>(name), std::strlen(name),
                6u, bad_shape, 1, reinterpret_cast<const uint8_t*>(dummy), sizeof(dummy));
        };
        // Budget 7 MiB = 4 MiB embed + 3 MiB experts.
        // Bit-reversed order for L=4 visits layers 0, 2, 1, 3:
        //   (l=0, e=3) adds 1 MiB -> remaining=1 MiB
        //   (l=2, e=2) adds 2 MiB -> remaining=3 MiB (target reached)
        // Sequential layer order would have picked l=1 instead of l=2; uniform 1 MiB would not stop after 2 experts.
        {
            uint64_t h = make_ready();
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, nullptr, 0, nullptr, 0) == 1,
                    "request the expert plan without changing the handle");
            require(perfuse_cuda_plan_qwen4_offload(h, 7, 2048, bytes.data(), bytes.size(), order.data(), order.size()) == 0,
                    "accept valid offload order");
            require(try_bad(h, "model.layers.0.mlp.experts.3.gate_proj.trellis") != 0, "l=0 e=3 must be planned offloaded");
            require(try_bad(h, "model.layers.2.mlp.experts.2.gate_proj.trellis") != 0, "l=2 e=2 must be planned offloaded");
            require(try_bad(h, "model.layers.1.mlp.experts.5.gate_proj.trellis") == 0, "l=1 e=5 must stay on GPU (reverse6 skips l=1 after target met)");
            require(try_bad(h, "model.layers.3.mlp.experts.6.gate_proj.trellis") == 0, "l=3 e=6 must stay on GPU");
            require(try_bad(h, "model.layers.0.mlp.experts.7.gate_proj.trellis") == 0, "l=0 e=7 (legacy tail) must stay on GPU");
            perfuse_cuda_destroy(h);
        }
        // Four layers of 1 MiB experts: saving 8 MiB net needs 8 experts
        // without prefetch, or 19 with two 5 MiB buffers and pointer tables.
        std::fill(bytes.begin(), bytes.end(), MIB);
        auto check_plan = [&](uint32_t rows, uint32_t budget, int expected) {
            uint64_t h = make_ready();
            require(perfuse_cuda_plan_qwen4_offload(h, budget, rows, bytes.data(), bytes.size(),
                                                   order.data(), order.size()) == 0, "plan expert staging");
            int planned = 0;
            for (size_t l = 0; l < L; ++l) {
                for (int rank = 0; rank < static_cast<int>(E); ++rank) {
                    const auto name = "model.layers." + std::to_string(l) + ".mlp.experts." +
                        std::to_string(order[l * E + rank]) + ".gate_proj.trellis";
                    const int rc = try_bad(h, name.c_str());
                    if (rc != 0) ++planned;
                }
            }
            require(planned == expected, "unexpected expert count with staging");
            perfuse_cuda_destroy(h);
        };
        check_plan(512, 12, 8);
        check_plan(2048, 12, 19);
        check_plan(2048, 36, 32); // Full offload cannot pay for staging.
    }
    // 7. Tiered KV gpu_kv_blocks C API validation (fast-fail on non-Qwen4, FP16, or < 1024)
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        // Non-Qwen4 must reject explicit gpu_kv_blocks
        {
            uint64_t h = 0;
            require(perfuse_cuda_create(&cfg, &h) == 0, "create non-qwen4 tiered test");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 2048u) != 0, "reject non-Qwen4 gpu_kv_blocks");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 0u) == 0, "accept auto gpu_kv_blocks=0");
            perfuse_cuda_destroy(h);
        }
        // Qwen4 FP16 must reject explicit gpu_kv_blocks; Qwen4 INT4 rejects < 1024 and accepts >= 1024
        {
            uint64_t h = 0;
            require(perfuse_cuda_create(&cfg, &h) == 0, "create qwen4 tiered test");
            require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 tiered test");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 2048u) != 0, "reject FP16 gpu_kv_blocks");
            require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "set INT4");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 512u) != 0, "reject gpu_kv_blocks < 1024");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 1023u) != 0, "reject gpu_kv_blocks == 1023");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 1024u) == 0, "accept gpu_kv_blocks == 1024");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 4096u) == 0, "accept gpu_kv_blocks == 4096");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 0u) == 0, "reset gpu_kv_blocks == 0");
            perfuse_cuda_destroy(h);
        }
    }
    std::printf("[PASS] Test 5: C API validation & explicit rejections (non-Qwen4, head_dim!=256, unknown dtype, post-weight, dup qwen4, bad rotary_dim, offload order, gpu_kv_blocks)\n");
}

// ============================================================================
// Test 6: 1M-Context (1,048,576 tokens) Tiered KV Cache Verification & Microbench
//   - 65,536 virtual blocks (Host Mapped Pinned) + 2,048 GPU hot blocks (1 layer)
//   - Write-through coherence, Clock-LRU eviction & bijection invariant
//   - Exact attention verification across all 4 sparse windows (pool 0..262,143):
//       GQA8 Split-K (hot & mixed hot/cold), Generic D256, TC Sparse Union (4-win)
//   - CUDA Graph capture & replay (1,048,575 -> 1,048,576) with promote inside graph
//   - CoW copy_blocks + Strata offload/reload coherency with hot-slot invalidation
//   - RTX 4090 microbenchmark: hot 95% hit vs warm 90% hit vs cold 0% hit
// ============================================================================
void test_1m_tiered_kv_and_bench() {
    constexpr uint32_t MAX_SEQ = 1048576u;      // 1M tokens
    constexpr uint32_t BLOCK_SIZE = 16u;
    constexpr uint32_t NUM_VIRT_BLOCKS = MAX_SEQ / BLOCK_SIZE; // 65,536
    constexpr uint32_t GPU_HOT_BLOCKS = 2048u;  // 32K hot tokens on GPU
    constexpr uint32_t NH = 16u, NKV = 2u, CR = 4u, TOPK = 512u;
    constexpr uint32_t NUM_POOLS = MAX_SEQ / CR; // 262,144

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create 1M stream");

    size_t free_before = 0, total_vram = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_vram), "cudaMemGetInfo before 1M");

    tiered_cache::TieredKvLayer layer;
    layer.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream);
    tiered_cache::TieredPromoteScratch promote_scratch;
    promote_scratch.ensure(2048);

    // Also allocate 1 layer of GPU-resident QSA pooled K (64 MiB) to reflect real 1M per-layer VRAM.
    DevBuf d_qsa_pool;
    const size_t qsa_pool_bytes = static_cast<size_t>(NUM_VIRT_BLOCKS) * (BLOCK_SIZE / CR) * 128 * sizeof(fp16);
    d_qsa_pool.alloc(qsa_pool_bytes);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M tiered init");

    size_t free_after = 0;
    check_cuda(cudaMemGetInfo(&free_after, &total_vram), "cudaMemGetInfo after 1M");
    const double vram_delta_mib = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);
    const double host_mib = static_cast<double>(layer.host_bytes) / (1024.0 * 1024.0);
    const double gpu_kv_mib = static_cast<double>(layer.gpu_bytes) / (1024.0 * 1024.0);
    require(vram_delta_mib < 256.0, "1M single-layer VRAM delta exceeded budget: " + std::to_string(vram_delta_mib));

    const auto view = layer.view();

    // Helper: verify 1-to-1 bijection between virt_to_gpu and gpu_to_virt.
    auto verify_bijection = [&](const char* tag) {
        std::vector<int32_t> h_v2g(NUM_VIRT_BLOCKS);
        std::vector<int32_t> h_g2v(GPU_HOT_BLOCKS);
        check_cuda(cudaMemcpy(h_v2g.data(), view.virt_to_gpu, h_v2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl v2g");
        check_cuda(cudaMemcpy(h_g2v.data(), view.gpu_to_virt, h_g2v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl g2v");
        int hot_count = 0;
        for (uint32_t g = 0; g < GPU_HOT_BLOCKS; ++g) {
            int32_t v = h_g2v[g];
            if (v >= 0) {
                require(static_cast<uint32_t>(v) < NUM_VIRT_BLOCKS, std::string(tag) + ": g2v out of range");
                require(h_v2g[v] == static_cast<int32_t>(g), std::string(tag) + ": g2v/v2g mismatch");
                ++hot_count;
            } else {
                require(v == -1, std::string(tag) + ": invalid free g2v");
            }
        }
        int v_mapped = 0;
        for (uint32_t v = 0; v < NUM_VIRT_BLOCKS; ++v) {
            int32_t g = h_v2g[v];
            if (g >= 0) {
                require(static_cast<uint32_t>(g) < GPU_HOT_BLOCKS, std::string(tag) + ": v2g out of range");
                require(h_g2v[g] == static_cast<int32_t>(v), std::string(tag) + ": v2g/g2v mismatch");
                ++v_mapped;
            } else {
                require(g == -1, std::string(tag) + ": invalid cold v2g");
            }
        }
        require(hot_count == v_mapped, std::string(tag) + ": hot_count != v_mapped");
        return std::pair<std::vector<int32_t>, int>{std::move(h_v2g), hot_count};
    };

    // Build a bijective permuted 65,536-block page table across the entire 1M virtual space.
    std::vector<int32_t> bt(NUM_VIRT_BLOCKS);
    for (uint32_t b = 0; b < NUM_VIRT_BLOCKS; ++b) {
        bt[b] = static_cast<int32_t>((b * 16381u + 7919u) & (NUM_VIRT_BLOCKS - 1u));
    }

    // Select 512 pools spanning ALL 4 sparse windows [0..65535], [65536..131071], [131072..196607], [196608..262143]:
    // 128 pools per window including every window boundary (0, 65535, 65536, 131071, 131072, 196607, 196608, 262142).
    std::vector<int32_t> sel_blocks(TOPK);
    for (uint32_t w = 0; w < 4; ++w) {
        const uint32_t w_start = w * 65536u;
        sel_blocks[w * 128u + 0u] = static_cast<int32_t>(w_start);
        for (uint32_t i = 1; i < 127; ++i) {
            sel_blocks[w * 128u + i] = static_cast<int32_t>(w_start + i * 509u);
        }
        sel_blocks[w * 128u + 127u] = static_cast<int32_t>(w == 3 ? 262142u : (w_start + 65535u));
    }

    // Collect every logical position touched by sel_blocks + pool 262143 (positions 1,048,572..1,048,575).
    std::vector<uint32_t> write_pos;
    std::vector<int32_t> write_slots;
    for (int32_t p : sel_blocks) {
        for (uint32_t off = 0; off < CR; ++off) {
            uint32_t pos = static_cast<uint32_t>(p) * CR + off;
            write_pos.push_back(pos);
            write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
        }
    }
    for (uint32_t pos = MAX_SEQ - 4u; pos < MAX_SEQ; ++pos) {
        write_pos.push_back(pos);
        write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
    }

    const int W = static_cast<int>(write_pos.size());
    std::mt19937 rng(1048576);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<fp16> qg(static_cast<size_t>(W) * NH * 2 * HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> kr(static_cast<size_t>(W) * NKV * HEAD_DIM);
    std::vector<fp16> vr(static_cast<size_t>(W) * NKV * HEAD_DIM);
    for (auto& x : kr) x = __float2half(dist(rng));
    for (auto& x : vr) x = __float2half(dist(rng));
    std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));

    // Write tiles using tiered write-through kernel (positions normalized to [0..2047] via small RoPE table
    // or full 1M RoPE table; use full 1M RoPE table and release it immediately after writing!).
    {
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(static_cast<int>(MAX_SEQ), 64, 10000000.0f, cos_h, sin_h);
        DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
        d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
        d_nw.upload(norm_w, stream); d_cos.upload(cos_h, stream); d_sin.upload(sin_h, stream);
        d_pos.upload(write_pos, stream); d_sl.upload(write_slots, stream);
        d_qo.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));
        d_go.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));

        qwen4_kv::qk_norm_rope_cache_int4_kernel<true><<<dim3(W, NH + NKV), HEAD_DIM, 0, stream>>>(
            d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
            d_qo.as<fp16>(), d_go.as<fp16>(),
            d_nw.as<fp16>(), d_nw.as<fp16>(),
            d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            view.gpu_k, view.gpu_v,
            NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
            view.host_k, view.host_v, view.virt_to_gpu);
        check_cuda(cudaGetLastError(), "1M tiered write-through");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M tiered write");
    }

    // Helper: CPU reference reading directly from authoritative host mapped backing!
    const auto* host_k_tiles = static_cast<const QuantTileD256*>(layer.host_k_ptr);
    const auto* host_v_tiles = static_cast<const QuantTileD256*>(layer.host_v_ptr);
    auto ref_attention_host = [&](const std::vector<fp16>& q_buf,
                                  const std::vector<uint32_t>& qs,
                                  const std::vector<uint32_t>& ctx,
                                  const std::vector<int32_t>& sb,
                                  const std::vector<int32_t>& sc) {
        const int num_seqs = static_cast<int>(ctx.size());
        const int T = static_cast<int>(qs.back());
        const int gqa = static_cast<int>(NH / NKV);
        constexpr float scale = 0.0625f;
        std::vector<float> out(static_cast<size_t>(T) * NH * HEAD_DIM, 0.0f);
        for (int s = 0; s < num_seqs; ++s) {
            int q0 = static_cast<int>(qs[s]), q1 = static_cast<int>(qs[s + 1]);
            int cl = static_cast<int>(ctx[s]);
            for (int t = q0; t < q1; ++t) {
                int attend_len = cl - (q1 - 1 - t);
                int n_sel = sc[t];
                std::vector<int> positions;
                positions.reserve(static_cast<size_t>(n_sel) * CR + CR);
                for (int i = 0; i < n_sel; ++i) {
                    int p = sb[static_cast<size_t>(t) * TOPK + i];
                    for (uint32_t off = 0; off < CR; ++off) positions.push_back(p * static_cast<int>(CR) + static_cast<int>(off));
                }
                int tail_start = (attend_len / static_cast<int>(CR)) * static_cast<int>(CR);
                for (int pos = tail_start; pos < attend_len; ++pos) positions.push_back(pos);
                for (uint32_t h = 0; h < NH; ++h) {
                    int kh = static_cast<int>(h) / gqa;
                    const fp16* qp = q_buf.data() + (static_cast<size_t>(t) * NH + h) * HEAD_DIM;
                    float qf[HEAD_DIM];
                    for (int d = 0; d < HEAD_DIM; ++d) qf[d] = __half2float(qp[d]) * scale;
                    std::vector<float> logits(positions.size());
                    float m = -INFINITY;
                    float k_deq[HEAD_DIM];
                    for (size_t i = 0; i < positions.size(); ++i) {
                        int kv_pos = positions[i];
                        int pb = bt[kv_pos / BLOCK_SIZE];
                        int bo = kv_pos % BLOCK_SIZE;
                        size_t idx = (static_cast<size_t>(pb) * NKV + kh) * BLOCK_SIZE + bo;
                        dequant_tile_cpu(host_k_tiles[idx], k_deq);
                        double dot = 0.0;
                        for (int d = 0; d < HEAD_DIM; ++d) dot += static_cast<double>(qf[d]) * k_deq[d];
                        logits[i] = static_cast<float>(dot);
                        if (logits[i] > m) m = logits[i];
                    }
                    double l_sum = 0.0;
                    double acc[HEAD_DIM] = {};
                    float v_deq[HEAD_DIM];
                    for (size_t i = 0; i < positions.size(); ++i) {
                        double w = std::exp(static_cast<double>(logits[i] - m));
                        l_sum += w;
                        int kv_pos = positions[i];
                        int pb = bt[kv_pos / BLOCK_SIZE];
                        int bo = kv_pos % BLOCK_SIZE;
                        size_t idx = (static_cast<size_t>(pb) * NKV + kh) * BLOCK_SIZE + bo;
                        dequant_tile_cpu(host_v_tiles[idx], v_deq);
                        for (int d = 0; d < HEAD_DIM; ++d) acc[d] += w * v_deq[d];
                    }
                    float* dst = out.data() + (static_cast<size_t>(t) * NH + h) * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) dst[d] = (l_sum > 0.0) ? static_cast<float>(acc[d] / l_sum) : 0.0f;
                }
            }
        }
        return out;
    };

    // 1. Stress Clock-LRU eviction by promoting 6 waves of 512 distinct blocks (3072 > 2048 GPU hot slots!).
    DevBuf d_qs, d_ctx, d_bt, d_sb, d_sc, d_q, d_out, d_partials;
    d_bt.upload(bt, stream);
    d_qs.upload(std::vector<uint32_t>{0u, 1u}, stream);
    d_ctx.upload(std::vector<uint32_t>{MAX_SEQ - 1u}, stream);
    d_sc.upload(std::vector<int32_t>{static_cast<int32_t>(TOPK)}, stream);
    for (int wave = 0; wave < 6; ++wave) {
        std::vector<int32_t> wave_sb(TOPK);
        for (uint32_t i = 0; i < TOPK; ++i) {
            wave_sb[i] = static_cast<int32_t>((wave * 512u + i) * 4u); // 1 distinct virtual block per pool
        }
        d_sb.upload(wave_sb, stream);
        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
            NKV, BLOCK_SIZE, CR, TOPK, true);
    }
    check_cuda(cudaStreamSynchronize(stream), "sync clock-lru stress");
    auto [v2g_stress, hot_after_stress] = verify_bijection("post-Clock-LRU-eviction");
    require(hot_after_stress == static_cast<int>(GPU_HOT_BLOCKS),
            "expected full GPU hot pool after eviction stress, got " + std::to_string(hot_after_stress));

    // 2. Test write-through coherence on an already-hot GPU block:
    //    Promote `sel_blocks` so tail block `bt[65535]` is hot on GPU, then rewrite token 1,048,575
    //    and confirm GPU hot slot & Host backing match bit-for-bit!
    d_sb.upload(sel_blocks, stream);
    tiered_cache::launch_promote_kv(
        stream, view, promote_scratch,
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
        NKV, BLOCK_SIZE, CR, TOPK, true);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M promote");
    auto [v2g_prom, _hot_p] = verify_bijection("post-1M-promote");
    const int32_t tail_vb = bt[NUM_VIRT_BLOCKS - 1u];
    require(v2g_prom[tail_vb] >= 0, "tail block must be hot on GPU after promote");
    {
        const int32_t tail_gpu = v2g_prom[tail_vb];
        std::vector<fp16> qg1(NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr1(NKV * HEAD_DIM), vr1(NKV * HEAD_DIM);
        for (auto& x : kr1) x = __float2half(dist(rng));
        for (auto& x : vr1) x = __float2half(dist(rng));
        std::vector<fp16> cos1(32, __float2half(1.0f)), sin1(32, __float2half(0.0f));
        std::vector<uint32_t> pos1 = {0u};
        std::vector<int32_t> sl1 = {tail_vb * static_cast<int32_t>(BLOCK_SIZE) + 15};
        DevBuf d_qg1, d_kr1, d_vr1, d_qo1, d_go1, d_nw1, d_c1, d_s1, d_p1, d_sl1;
        d_qg1.upload(qg1, stream); d_kr1.upload(kr1, stream); d_vr1.upload(vr1, stream);
        d_nw1.upload(norm_w, stream); d_c1.upload(cos1, stream); d_s1.upload(sin1, stream);
        d_p1.upload(pos1, stream); d_sl1.upload(sl1, stream);
        d_qo1.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_go1.alloc(NH * HEAD_DIM * sizeof(fp16));
        qwen4_kv::qk_norm_rope_cache_int4_kernel<true><<<dim3(1, NH + NKV), HEAD_DIM, 0, stream>>>(
            d_qg1.as<fp16>(), d_kr1.as<fp16>(), d_vr1.as<fp16>(),
            d_qo1.as<fp16>(), d_go1.as<fp16>(),
            d_nw1.as<fp16>(), d_nw1.as<fp16>(),
            d_c1.as<fp16>(), d_s1.as<fp16>(),
            d_p1.as<uint32_t>(), d_sl1.as<int32_t>(),
            view.gpu_k, view.gpu_v,
            NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
            view.host_k, view.host_v, view.virt_to_gpu);
        check_cuda(cudaStreamSynchronize(stream), "sync hot write-through");
        const size_t blk_tiles = static_cast<size_t>(NKV) * BLOCK_SIZE;
        std::vector<QuantTileD256> gpu_k_blk(blk_tiles), gpu_v_blk(blk_tiles);
        check_cuda(cudaMemcpy(gpu_k_blk.data(), view.gpu_k + static_cast<size_t>(tail_gpu) * blk_tiles,
                              blk_tiles * sizeof(QuantTileD256), cudaMemcpyDeviceToHost), "dl gpu_k tail");
        check_cuda(cudaMemcpy(gpu_v_blk.data(), view.gpu_v + static_cast<size_t>(tail_gpu) * blk_tiles,
                              blk_tiles * sizeof(QuantTileD256), cudaMemcpyDeviceToHost), "dl gpu_v tail");
        require(std::memcmp(gpu_k_blk.data(), host_k_tiles + static_cast<size_t>(tail_vb) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "hot write-through K mismatch");
        require(std::memcmp(gpu_v_blk.data(), host_v_tiles + static_cast<size_t>(tail_vb) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "hot write-through V mismatch");
    }

    // 3. Exact numerical verification of GQA8 Split-K, Generic, and TC Sparse Union (4-window 1M)
    std::vector<fp16> q1(NH * HEAD_DIM);
    for (auto& x : q1) x = __float2half(dist(rng));
    d_q.upload(q1, stream);
    d_out.alloc(static_cast<size_t>(4) * NH * HEAD_DIM * sizeof(fp16));
    d_partials.alloc(static_cast<size_t>(NH) * 64 * sizeof(Partial256));

    // 3a. GQA8 Split-K (100% hot)
    qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true><<<dim3(1, NH / 8, 64), 256, 0, stream>>>(
        d_q.as<fp16>(), view.gpu_k, view.gpu_v,
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        d_out.as<fp16>(), d_partials.as<Partial256>(),
        1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
        view.host_k, view.host_v, view.virt_to_gpu);
    qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
        d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
        d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 64);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M gqa8 hot");
    auto out_hot = d_out.download<fp16>(NH * HEAD_DIM, stream);
    auto ref_1m = ref_attention_host(q1, {0u, 1u}, {MAX_SEQ - 1u}, sel_blocks, {static_cast<int32_t>(TOPK)});
    float err_gqa8_hot = compare_fp16_to_ref(out_hot, ref_1m);
    require(err_gqa8_hot < 2e-3f, "1M GQA8 Split-K hot max_err=" + std::to_string(err_gqa8_hot));

    // 3b. GQA8 Split-K + Generic with HALF blocks invalidated (forces mixed GPU hot + Host cold fallback!)
    std::vector<uint32_t> half_inv;
    for (uint32_t i = 0; i < TOPK; i += 2) {
        half_inv.push_back(static_cast<uint32_t>(bt[(static_cast<uint32_t>(sel_blocks[i]) * CR) / BLOCK_SIZE]));
    }
    tiered_cache::TieredKvInvalidator invalidator;
    invalidator.init({view});
    invalidator.invalidate_async(stream, half_inv.data(), half_inv.size());
    qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true><<<dim3(1, NH / 8, 64), 256, 0, stream>>>(
        d_q.as<fp16>(), view.gpu_k, view.gpu_v,
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        d_out.as<fp16>(), d_partials.as<Partial256>(),
        1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
        view.host_k, view.host_v, view.virt_to_gpu);
    qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
        d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
        d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 64);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M gqa8 mixed");
    float err_gqa8_mixed = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
    require(err_gqa8_mixed < 2e-3f, "1M GQA8 Split-K mixed hot/cold max_err=" + std::to_string(err_gqa8_mixed));

    // 3c. Generic D256 tiered (mixed hot+cold)
    qwen4_kv::paged_attention_d256_generic_int4_kernel<true, true><<<dim3(1, NH), 32, 0, stream>>>(
        d_q.as<fp16>(), view.gpu_k, view.gpu_v,
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        d_out.as<fp16>(), 1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
        view.host_k, view.host_v, view.virt_to_gpu);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M generic mixed");
    float err_generic = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
    require(err_generic < 2e-3f, "1M Generic mixed hot/cold max_err=" + std::to_string(err_generic));

    // 3d. Tensor Core Sparse Union across ALL 4 windows (T=4 tokens at ctx=1,048,575, mixed hot+cold!)
    float err_tc_4win = 0.0f;
    bool tc_tiered_ok = false;
    check_cuda(qwen4_attn::query_tc_prefill_supported<true, true>(tc_tiered_ok), "query TC tiered");
    if (tc_tiered_ok) {
        std::vector<fp16> q4(4 * NH * HEAD_DIM);
        for (auto& x : q4) x = __float2half(dist(rng));
        std::vector<int32_t> sb4(4 * TOPK);
        for (int t = 0; t < 4; ++t) {
            for (uint32_t i = 0; i < TOPK; ++i) {
                sb4[static_cast<size_t>(t) * TOPK + i] = sel_blocks[(i + t * 17u) % TOPK];
            }
        }
        std::vector<int32_t> sc4(4, static_cast<int32_t>(TOPK));
        DevBuf d_q4, d_qs4, d_sb4, d_sc4;
        d_q4.upload(q4, stream);
        d_qs4.upload(std::vector<uint32_t>{0u, 4u}, stream);
        d_sb4.upload(sb4, stream);
        d_sc4.upload(sc4, stream);
        check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, true>(
            stream, d_q4.as<fp16>(), view.gpu_k, view.gpu_v,
            d_qs4.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb4.as<int32_t>(), d_sc4.as<int32_t>(), d_out.as<fp16>(),
            4, 1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK, true,
            view.host_k, view.host_v, view.virt_to_gpu), "launch 1M TC sparse union");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M TC sparse union");
        auto ref_tc = ref_attention_host(q4, {0u, 4u}, {MAX_SEQ - 1u}, sb4, sc4);
        err_tc_4win = compare_fp16_to_ref(d_out.download<fp16>(4 * NH * HEAD_DIM, stream), ref_tc);
        require(err_tc_4win < 2e-3f, "1M TC 4-window sparse union max_err=" + std::to_string(err_tc_4win));
    }

    // 4. CUDA Graph capture & replay at 1,048,575 -> 1,048,576 with tiered promote inside the graph!
    float err_g1 = 0.0f, err_g2 = 0.0f;
    {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin 1M graph capture");
        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
            NKV, BLOCK_SIZE, CR, TOPK, true);
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true><<<dim3(1, NH / 8, 64), 256, 0, stream>>>(
            d_q.as<fp16>(), view.gpu_k, view.gpu_v,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), d_partials.as<Partial256>(),
            1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
            view.host_k, view.host_v, view.virt_to_gpu);
        qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
            d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
            d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 64);
        check_cuda(cudaStreamEndCapture(stream, &graph), "end 1M graph capture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate 1M graph");

        // Replay 1: ctx = 1,048,575 (promotes the invalidated half inside graph!)
        check_cuda(cudaGraphLaunch(exec, stream), "1M graph replay 1");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M graph replay 1");
        err_g1 = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
        require(err_g1 < 2e-3f, "1M graph replay 1 max_err=" + std::to_string(err_g1));

        // Replay 2: ctx = 1,048,576 + newly selected pool 262,143 (positions 1,048,572..1,048,575) + new Q!
        std::vector<int32_t> sb2 = sel_blocks;
        sb2[0] = static_cast<int32_t>(NUM_POOLS - 1u); // pool 262,143
        uint32_t inv_tail = static_cast<uint32_t>(bt[NUM_VIRT_BLOCKS - 1u]);
        invalidator.invalidate_async(stream, &inv_tail, 1);
        for (auto& x : q1) x = __float2half(dist(rng));
        d_q.upload(q1, stream);
        d_ctx.upload(std::vector<uint32_t>{MAX_SEQ}, stream);
        d_sb.upload(sb2, stream);
        check_cuda(cudaGraphLaunch(exec, stream), "1M graph replay 2");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M graph replay 2");
        auto ref2 = ref_attention_host(q1, {0u, 1u}, {MAX_SEQ}, sb2, {static_cast<int32_t>(TOPK)});
        err_g2 = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref2);
        require(err_g2 < 2e-3f, "1M graph replay 2 max_err=" + std::to_string(err_g2));
        auto [v2g_g2, _hot_g2] = verify_bijection("post-1M-graph-replay-2");
        require(v2g_g2[inv_tail] >= 0, "tail block must be promoted inside graph replay 2");

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // 5. CoW copy_kv_blocks + Strata offload/reload consistency with Tiered KV!
    {
        const uint32_t kv_page = static_cast<uint32_t>(qwen4_kv::kv_layer_bytes(1u, NKV, BLOCK_SIZE, HEAD_DIM, true));
        state_io::StrataKvPool kv_pool;
        kv_pool.init_geometry({{view.host_k, kv_page}, {view.host_v, kv_page}}, NUM_VIRT_BLOCKS, BLOCK_SIZE);
        kv_pool.configure_host_tokens(64u * BLOCK_SIZE);

        const uint32_t src_blk = static_cast<uint32_t>(bt[0]);
        const uint32_t dst_blk = static_cast<uint32_t>(bt[NUM_VIRT_BLOCKS - 2u]);
        require(src_blk != dst_blk, "CoW src and dst must be distinct");

        // Ensure dst_blk is currently HOT in GPU with DIFFERENT data before CoW copy!
        std::vector<int32_t> cow_bt(1, static_cast<int32_t>(dst_blk));
        DevBuf d_cow_bt, d_cow_ctx;
        d_cow_bt.upload(cow_bt, stream);
        d_cow_ctx.upload(std::vector<uint32_t>{BLOCK_SIZE}, stream);
        // Zero dst_blk host backing and promote it so GPU hot slot holds zeros.
        const size_t blk_tiles = static_cast<size_t>(NKV) * BLOCK_SIZE;
        std::memset(static_cast<uint8_t*>(layer.host_k_ptr) + static_cast<size_t>(dst_blk) * kv_page, 0, kv_page);
        std::memset(static_cast<uint8_t*>(layer.host_v_ptr) + static_cast<size_t>(dst_blk) * kv_page, 0, kv_page);
        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_qs.as<uint32_t>(), d_cow_ctx.as<uint32_t>(), d_cow_bt.as<int32_t>(),
            nullptr, nullptr, 1, 1, 1, NKV, BLOCK_SIZE, CR, TOPK, false);
        check_cuda(cudaStreamSynchronize(stream), "promote dst_blk before CoW");
        auto [v2g_pre_cow, _h0] = verify_bijection("pre-CoW");
        require(v2g_pre_cow[dst_blk] >= 0, "dst_blk must be GPU-hot before CoW");

        // CoW copy src_blk -> dst_blk + invalidate dst_blk GPU hot slot!
        kv_pool.copy_blocks(stream, &src_blk, &dst_blk, 1);
        invalidator.invalidate_async(stream, &dst_blk, 1);
        check_cuda(cudaStreamSynchronize(stream), "sync CoW + invalidate");
        auto [v2g_post_cow, _h1] = verify_bijection("post-CoW");
        require(v2g_post_cow[dst_blk] == -1, "CoW must invalidate stale GPU hot slot of dst_blk");
        require(std::memcmp(host_k_tiles + static_cast<size_t>(src_blk) * blk_tiles,
                            host_k_tiles + static_cast<size_t>(dst_blk) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "CoW K copy mismatch");
        require(std::memcmp(host_v_tiles + static_cast<size_t>(src_blk) * blk_tiles,
                            host_v_tiles + static_cast<size_t>(dst_blk) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "CoW V copy mismatch");

        // Strata offload src_blk -> zero dst_blk -> promote dst_blk -> invalidate -> Strata reload into dst_blk!
        uint32_t host_slot = 0u;
        uint64_t gen = 0ULL;
        uint64_t off_op = kv_pool.offload_async(stream, &src_blk, &host_slot, 1, &gen);
        require(kv_pool.sync_transfer(off_op), "Strata tiered offload failed");
        std::memset(static_cast<uint8_t*>(layer.host_k_ptr) + static_cast<size_t>(dst_blk) * kv_page, 0, kv_page);
        std::memset(static_cast<uint8_t*>(layer.host_v_ptr) + static_cast<size_t>(dst_blk) * kv_page, 0, kv_page);
        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_qs.as<uint32_t>(), d_cow_ctx.as<uint32_t>(), d_cow_bt.as<int32_t>(),
            nullptr, nullptr, 1, 1, 1, NKV, BLOCK_SIZE, CR, TOPK, false);
        invalidator.invalidate_async(stream, &dst_blk, 1);
        uint64_t load_op = kv_pool.load_async(stream, &host_slot, &gen, &dst_blk, 1);
        require(kv_pool.sync_transfer(load_op), "Strata tiered reload checksum failed");
        check_cuda(cudaStreamSynchronize(stream), "sync Strata reload");
        require(std::memcmp(host_k_tiles + static_cast<size_t>(src_blk) * blk_tiles,
                            host_k_tiles + static_cast<size_t>(dst_blk) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "Strata reload K mismatch");
        require(std::memcmp(host_v_tiles + static_cast<size_t>(src_blk) * blk_tiles,
                            host_v_tiles + static_cast<size_t>(dst_blk) * blk_tiles,
                            blk_tiles * sizeof(QuantTileD256)) == 0, "Strata reload V mismatch");
    }

    // 6. RTX 4090 Microbenchmark: 1M Tiered Promote Latency (Hot 95% vs Warm 90% vs Cold 0%)
    auto bench_promote = [&](int miss_count) -> float {
        // Warm base set = sel_blocks (512 distinct blocks across all 4 windows).
        d_sb.upload(sel_blocks, stream);
        d_ctx.upload(std::vector<uint32_t>{MAX_SEQ - 1u}, stream);
        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
            NKV, BLOCK_SIZE, CR, TOPK, true);
        check_cuda(cudaStreamSynchronize(stream), "warmup bench promote");

        std::vector<uint32_t> inv_list(static_cast<size_t>(miss_count));
        for (int i = 0; i < miss_count; ++i) {
            inv_list[i] = static_cast<uint32_t>(bt[(static_cast<uint32_t>(sel_blocks[i]) * CR) / BLOCK_SIZE]);
        }

        cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
        check_cuda(cudaEventCreate(&ev_start), "ev_start");
        check_cuda(cudaEventCreate(&ev_stop), "ev_stop");
        constexpr int ITERS = 30;
        float total_ms = 0.0f;
        for (int it = 0; it < ITERS; ++it) {
            if (miss_count > 0) {
                invalidator.invalidate_async(stream, inv_list.data(), inv_list.size());
            }
            check_cuda(cudaEventRecord(ev_start, stream), "record start");
            tiered_cache::launch_promote_kv(
                stream, view, promote_scratch,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
                NKV, BLOCK_SIZE, CR, TOPK, true);
            check_cuda(cudaEventRecord(ev_stop, stream), "record stop");
            check_cuda(cudaEventSynchronize(ev_stop), "sync stop");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev_start, ev_stop), "elapsed");
            total_ms += ms;
        }
        cudaEventDestroy(ev_start);
        cudaEventDestroy(ev_stop);
        return (total_ms * 1000.0f) / static_cast<float>(ITERS); // microseconds
    };

    const float us_hot95 = bench_promote(25);   // ~95% hit (25 misses)
    const float us_warm90 = bench_promote(51);  // ~90% hit (51 misses)
    const float us_cold0 = bench_promote(512);  // 0% hit (512 misses)

    cudaStreamDestroy(stream);
    std::printf(
        "[PASS] Test 6: 1M Tiered KV (65,536 virt / %u GPU hot, 1L VRAM=%.1f MiB [KV+meta=%.1f MiB + QSA=64.0 MiB], Host=%.1f MiB)\n"
        "       Accuracy: GQA8(hot/mixed)=%.5f/%.5f, Generic=%.5f, TC-4win=%.5f, Graph(1048575->1048576)=%.5f/%.5f\n"
        "       Promote Latency (1L): hot95(25m)=%.1f us, warm90(51m)=%.1f us, cold0(512m)=%.1f us\n",
        GPU_HOT_BLOCKS, vram_delta_mib, gpu_kv_mib, host_mib,
        err_gqa8_hot, err_gqa8_mixed, err_generic, err_tc_4win, err_g1, err_g2,
        us_hot95, us_warm90, us_cold0);
}

// Compare tensor-core prefill to the same reference as the single-token path.
template <bool Int4KV>
void test_tc_prefill_suite() {
    bool tc = false;
    check_cuda(qwen4_attn::query_tc_prefill_supported<Int4KV>(tc), "query TC prefill support");
    if (!tc) return;

    const char* dtype_name = Int4KV ? "INT4" : "FP16";
    constexpr int NH = 16, NKV = 2, BLOCK = 16, CR = 4, TOPK = 512;
    constexpr int PHYS_BLOCKS = 64; // 1024 physical slots reused across logical pages
    std::mt19937 rng(Int4KV ? 202601 : 202602);
    std::normal_distribution<float> dist(0.0f, 0.7f);

    using KV = std::conditional_t<Int4KV, QuantTileD256, fp16>;
    auto make_cache = [&]() {
        const size_t n = static_cast<size_t>(PHYS_BLOCKS) * NKV * BLOCK;
        std::vector<KV> cache(n * (Int4KV ? 1 : HEAD_DIM));
        for (auto& x : cache) {
            if constexpr (Int4KV) {
                for (auto& w : x.packed) w = rng();
                for (auto& sc : x.scales) {
                    float absmax = 1.2f + 0.4f * std::fabs(dist(rng));
                    sc = __float2half_rn(absmax);
                }
            } else {
                x = __float2half(dist(rng));
            }
        }
        return cache;
    };
    auto k = make_cache(), v = make_cache();
    DevBuf d_kc, d_vc;
    d_kc.upload(k);
    d_vc.upload(v);

    auto verify = [&](const char* label,
                      const std::vector<uint32_t>& qs,
                      const std::vector<uint32_t>& ctx,
                      const std::vector<int32_t>& bt,
                      int max_blks,
                      const std::vector<int32_t>& sb,
                      const std::vector<int32_t>& sc,
                      bool sparse,
                      int block_size,
                      const std::vector<uint32_t>* ctx2 = nullptr,
                      const std::vector<int32_t>* sb2 = nullptr,
                      const std::vector<int32_t>* sc2 = nullptr) {
        const int num_seqs = static_cast<int>(ctx.size());
        const int T = static_cast<int>(qs.back());
        std::vector<fp16> q_buf(static_cast<size_t>(T) * NH * HEAD_DIM);
        for (auto& x : q_buf) x = __float2half(dist(rng));

        DevBuf d_q, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out;
        d_q.upload(q_buf); d_qs.upload(qs); d_ctx.upload(ctx);
        d_bt.upload(bt); d_sb.upload(sb); d_sc.upload(sc);
        d_out.alloc(static_cast<size_t>(T) * NH * HEAD_DIM * sizeof(fp16));
        check_cuda(cudaStreamSynchronize(nullptr), "sync TC suite upload");

        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "TC stream");

        auto check_out = [&](const std::vector<uint32_t>& cur_ctx,
                             const std::vector<int32_t>& cur_sb,
                             const std::vector<int32_t>& cur_sc,
                             const char* tag) {
            auto got = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
            auto ref = ref_attention(q_buf, k, v, qs, cur_ctx, bt,
                                     sparse ? &cur_sb : nullptr, sparse ? &cur_sc : nullptr,
                                     NH, NKV, block_size, max_blks, CR, TOPK);
            float rel = 0.0f;
            float max_err = compare_fp16_to_ref(got, ref, &rel);
            require(max_err < 2e-3f, std::string(dtype_name) + " " + label + " " + tag +
                    " max_err=" + std::to_string(max_err));
            return std::pair<float, float>{max_err, rel};
        };

        auto launch = [&]() {
            check_cuda(qwen4_attn::launch_d256_gqa8_prefill<Int4KV>(
                stream, d_q.as<fp16>(), d_kc.ptr, d_vc.ptr,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                T, num_seqs, NH, NKV, block_size, max_blks, CR, TOPK, sparse), label);
        };
        if (ctx2) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin TC capture");
            launch();
            check_cuda(cudaStreamEndCapture(stream, &graph), "end TC capture");
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate TC graph");

            check_cuda(cudaGraphLaunch(exec, stream), "TC replay 1");
            check_cuda(cudaStreamSynchronize(stream), "sync TC replay 1");
            auto [e1, r1] = check_out(ctx, sb, sc, "replay1");

            for (auto& x : q_buf) x = __float2half(dist(rng));
            d_q.upload(q_buf, stream);
            d_ctx.upload(*ctx2, stream);
            d_sb.upload(*sb2, stream);
            d_sc.upload(*sc2, stream);
            check_cuda(cudaGraphLaunch(exec, stream), "TC replay 2");
            check_cuda(cudaStreamSynchronize(stream), "sync TC replay 2");
            auto [e2, r2] = check_out(*ctx2, *sb2, *sc2, "replay2");

            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
            std::printf("[PASS] TC %s %s (graph x2: max_err=%.5f/%.5f, rel_rms=%.6f/%.6f)\n",
                        dtype_name, label, e1, e2, r1, r2);
        } else {
            launch();
            check_cuda(cudaStreamSynchronize(stream), "sync TC direct");
            auto [e1, r1] = check_out(ctx, sb, sc, "direct");
            std::printf("[PASS] TC %s %s (max_err=%.5f, rel_rms=%.6f)\n", dtype_name, label, e1, r1);
        }
        cudaStreamDestroy(stream);
    };

    // Case A: Mixed dense prefill + decode with permuted pages.
    {
        const int max_blks = 16;
        std::vector<int32_t> bt(2 * max_blks, 0);
        for (int i = 0; i < max_blks; ++i) {
            bt[i] = (i * 17 + 5) % PHYS_BLOCKS;
            bt[max_blks + i] = (i * 23 + 11) % PHYS_BLOCKS;
        }
        std::vector<int32_t> sb(132 * TOPK, 0), sc(132, -1);
        verify("dense mixed prefill+decode", {0, 131, 132}, {154, 58}, bt, max_blks, sb, sc, false, BLOCK);
    }

    // Case B: Five sparse tiles, a dense-to-sparse transition, and empty selections.
    //   Tile 0 (t=0..3):   all 15 masks (m=1..15) + shuffled unique pool_ids
    //   Tile 1 (t=4..7):   all4 fast-path (every pool m=15)
    //   Tile 2 (t=8..11):  max disjoint (4 x 512 = 2048 distinct pools, u_total=2048!)
    //   Tile 3 (t=12..15): unbalanced private (512, 7, 0, 19)
    //   Tile 4 (t=16..18): partial 3-token tile crossing pool boundary (tail_span=5, attend_len%4={3,0,1})
    //   Seq 1  (t=19..21): crossing 2051 dense->sparse boundary within one tile
    //   Seq 2  (t=22..25): sel_counts=0 with no tail (attend_len%4==0 for last token -> exact 0 output)
    {
        const int max_blks = 640; // 10240 logical tokens mapped via non-periodic random pages
        std::vector<int32_t> bt(3 * max_blks, 0);
        for (int i = 0; i < 3 * max_blks; ++i) bt[i] = static_cast<int32_t>(rng() % PHYS_BLOCKS);
        const std::vector<uint32_t> qs = {0, 19, 22, 26};
        const std::vector<uint32_t> ctx = {9001, 2053, 2100};
        const int T = 26;
        std::vector<int32_t> sb(static_cast<size_t>(T) * TOPK, 0);
        std::vector<int32_t> sc(T, 0);

        // Tile 0 (t=0..3): all 15 masks with shuffled (unsorted) unique pool_ids
        {
            std::vector<int32_t> tp[4];
            int pid = 0;
            for (int m = 1; m <= 15; ++m) {
                int reps = (m == 1 || m == 2 || m == 4 || m == 8) ? 23 : ((m == 3 || m == 12 || m == 6 || m == 9) ? 19 : 13);
                for (int r = 0; r < reps; ++r) {
                    int p = pid++;
                    for (int w = 0; w < 4; ++w) {
                        if ((m >> w) & 1) tp[w].push_back(p);
                    }
                }
            }
            for (int w = 0; w < 4; ++w) {
                std::shuffle(tp[w].begin(), tp[w].end(), rng);
                sc[w] = std::min<int>(static_cast<int>(tp[w].size()), TOPK);
                for (int k = 0; k < sc[w]; ++k) sb[static_cast<size_t>(w) * TOPK + k] = tp[w][k];
            }
        }
        // Tile 1 (t=4..7): all4 fast path (512 identical pools)
        for (int w = 0; w < 4; ++w) {
            sc[4 + w] = TOPK;
            for (int k = 0; k < TOPK; ++k) sb[static_cast<size_t>(4 + w) * TOPK + k] = k * 3;
        }
        // Tile 2 (t=8..11): max disjoint u_total=2048
        for (int w = 0; w < 4; ++w) {
            sc[8 + w] = TOPK;
            for (int k = 0; k < TOPK; ++k) sb[static_cast<size_t>(8 + w) * TOPK + k] = w * TOPK + k;
        }
        // Tile 3 (t=12..15): unbalanced private (512, 7, 0, 19)
        const int unbal[4] = {TOPK, 7, 0, 19};
        for (int w = 0; w < 4; ++w) {
            sc[12 + w] = unbal[w];
            for (int k = 0; k < unbal[w]; ++k) sb[static_cast<size_t>(12 + w) * TOPK + k] = w * 512 + k;
        }
        // Tile 4 (t=16..18): partial 3-token tile spanning five tail positions
        for (int w = 0; w < 3; ++w) {
            sc[16 + w] = 35;
            for (int k = 0; k < 35; ++k) sb[static_cast<size_t>(16 + w) * TOPK + k] = 100 + k * 7 + w;
        }
        // Seq 1 (t=19..21): attend_len = 2051 (dense), 2052 (sparse, tail=0), 2053 (sparse, tail=1)
        sc[19] = -1;
        sc[20] = TOPK;
        sc[21] = TOPK;
        for (int k = 0; k < TOPK; ++k) {
            sb[static_cast<size_t>(20) * TOPK + k] = k;
            sb[static_cast<size_t>(21) * TOPK + k] = k + 1;
        }
        // Seq 2 (t=22..25): sel_counts = 0 for all 4 tokens; t=25 has attend_len=2100 (no tail -> 0 output)
        for (int w = 0; w < 4; ++w) sc[22 + w] = 0;
        verify("sparse union all-15-masks/disj2048/unbal/shuffled/zero-sel/mixed", qs, ctx, bt, max_blks, sb, sc, true, BLOCK);
    }

    // Case C: Two bitmap windows with different selections across graph replays.
    // Uses non-periodic random page table and explicitly asserts boundary pools map to distinct pages
    // so dropping w_base or misindexing Window 1 cannot silently alias Window 0 KV.
    {
        const int max_blks = 16400; // 262,400 logical tokens mapped to 64 physical pages
        std::vector<int32_t> bt(max_blks);
        for (int i = 0; i < max_blks; ++i) bt[i] = static_cast<int32_t>(rng() % PHYS_BLOCKS);
        // Ensure boundary pools across Window 0 / Window 1 hit distinct physical pages.
        bt[0] = 1;
        bt[65536 / 4] = 2;
        bt[32767 / 4] = 3;
        bt[65535 / 4] = 4;
        bt[15] = 5;           // relative block for pools 65597/65598 if w_base were dropped
        bt[65598 / 4] = 6;    // logical block 16399 (shared by pools 65597 and 65598)
        const std::vector<uint32_t> qs = {0, 8};
        const std::vector<uint32_t> ctx1 = {262399};
        const std::vector<uint32_t> ctx2 = {262400};
        const int T = 8;
        std::vector<int32_t> sb1(static_cast<size_t>(T) * TOPK, 0), sb2(static_cast<size_t>(T) * TOPK, 0);
        std::vector<int32_t> sc1(T, TOPK), sc2(T, TOPK);
        // Tile 0 (t=0..3): spans Window 0 [0..65535] AND Window 1 [65536..65597] (strictly distinct pools)
        for (int t = 0; t < 4; ++t) {
            sb1[static_cast<size_t>(t) * TOPK + 0] = 0;
            sb1[static_cast<size_t>(t) * TOPK + 1] = 65535;
            sb2[static_cast<size_t>(t) * TOPK + 0] = 32767;
            sb2[static_cast<size_t>(t) * TOPK + 1] = 65536;
            for (int k = 2; k < 460; ++k) {
                int p = 10 + (k - 2) * 140 + t; // in [10..64133], never hits 0, 32767, 65535
                if (p == 32767) p = 32766;
                sb1[static_cast<size_t>(t) * TOPK + k] = p;
                sb2[static_cast<size_t>(t) * TOPK + k] = p;
            }
            for (int k = 460; k < TOPK; ++k) {
                sb1[static_cast<size_t>(t) * TOPK + k] = 65536 + (k - 460) + (t & 1);
                sb2[static_cast<size_t>(t) * TOPK + k] = 65537 + (k - 460) + (t & 1);
            }
            // Replay 1 max attend_len for t=0..3 is 262392..262395 -> nb_q = 65598; replay 2 is 262393..262396 -> nb_q = 65598..65599
            sb1[static_cast<size_t>(t) * TOPK + (TOPK - 1)] = 65597;
            sb2[static_cast<size_t>(t) * TOPK + (TOPK - 1)] = (t == 3) ? 65598 : 65597;
        }
        // Tile 1 (t=4..7): only the second window has selected pools.
        for (int t = 4; t < 8; ++t) {
            sc1[t] = 32;
            sc2[t] = 33;
            for (int k = 0; k < 32; ++k) {
                sb1[static_cast<size_t>(t) * TOPK + k] = 65536 + k + (t - 4) * 4;
                sb2[static_cast<size_t>(t) * TOPK + k] = 65536 + k + (t - 4) * 3;
            }
            sb2[static_cast<size_t>(t) * TOPK + 32] = 65598;
        }
        verify("sparse union >256K multi-window (65535/65536/empty-win0)",
               qs, ctx1, bt, max_blks, sb1, sc1, true, BLOCK, &ctx2, &sb2, &sc2);
    }

    // Case D: Non-16 block_size (=32) sparse union verification.
    {
        constexpr int BLK32 = 32;
        constexpr int PBLK32 = 32; // 1024 slots (reuses same 1024 physical slots with block_size=32)
        const int max_blks = 80;
        std::vector<int32_t> bt(max_blks);
        for (int i = 0; i < max_blks; ++i) bt[i] = static_cast<int32_t>(rng() % PBLK32);
        const std::vector<uint32_t> qs = {0, 8};
        const std::vector<uint32_t> ctx = {2507};
        const int T = 8;
        std::vector<int32_t> sb(static_cast<size_t>(T) * TOPK, 0);
        std::vector<int32_t> sc(T, TOPK);
        for (int t = 0; t < T; ++t) {
            std::vector<int32_t> pools(620);
            std::iota(pools.begin(), pools.end(), 0);
            std::shuffle(pools.begin(), pools.end(), rng);
            for (int k = 0; k < TOPK; ++k) sb[static_cast<size_t>(t) * TOPK + k] = pools[k];
        }
        verify("sparse union block_size=32", qs, ctx, bt, max_blks, sb, sc, true, BLK32);
    }

    // Case E: 1-token-per-seq sparse path (T < num_seqs * 2), explicitly exercising
    // qwen4_prefill_d256_gqa8_sparse_kernel (4-warp FP32 merge + H32 unrotate for Int4KV).
    {
        const int max_blks = 160;
        std::vector<int32_t> bt(2 * max_blks);
        for (int i = 0; i < 2 * max_blks; ++i) bt[i] = static_cast<int32_t>(rng() % PHYS_BLOCKS);
        const std::vector<uint32_t> qs = {0, 1, 2};
        const std::vector<uint32_t> ctx = {2403, 2107};
        const int T = 2;
        std::vector<int32_t> sb(static_cast<size_t>(T) * TOPK, 0);
        std::vector<int32_t> sc(T, TOPK);
        for (int t = 0; t < T; ++t) {
            int nb_q = static_cast<int>(ctx[t]) / CR;
            std::vector<int32_t> pools(nb_q);
            std::iota(pools.begin(), pools.end(), 0);
            std::shuffle(pools.begin(), pools.end(), rng);
            for (int k = 0; k < TOPK; ++k) sb[static_cast<size_t>(t) * TOPK + k] = pools[k];
        }
        verify("sparse 1-tok/seq 4-warp-merge kernel", qs, ctx, bt, max_blks, sb, sc, true, BLOCK);
    }
}

} // namespace

int main() {
    try {
        test_quantize_write_accuracy(false);
        test_quantize_write_accuracy(true);
        test_h32_orthogonality_and_outlier_accuracy();
        test_h32_edge_regression();
        test_attention_matrix();
        test_cancel_and_reuse();
        test_qsa_selection();
        test_qsa_history<32, 16, 8>();
        test_qsa_history<96, 64, 32>();
#if CUDART_VERSION >= 12080
        test_ngram_lookup(24, 32768);
        test_ngram_lookup(1, 1);
        test_ngram_lookup(128, 2);
        test_ngram_history();
        test_suffix_lookahead();
#endif
        test_256k_pool_and_long_positions();
        test_1m_tiered_kv_and_bench();
        test_tc_prefill_suite<true>();
        test_tc_prefill_suite<false>();
        test_c_api_validation();
        std::printf("ALL QWEN4 INT4 KV TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
