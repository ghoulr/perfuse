/*
Standalone verification suite for Qwen4 native INT4 KV cache (pkg/backend_cuda/csrc/qwen4_kv.cuh
and perfuse_cuda_configure_kv_cache_dtype C API).

Build and run from repository root:
  cmake --build pkg/backend_cuda/csrc/build --target check_qwen4_kv
  flock /tmp/perfuse-4090.lock pkg/backend_cuda/csrc/build/test_cuda_qwen4_kv
*/

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"
#include "kv_transfer.cuh"
#include "qwen4_attn.cuh"
#include "qwen4_kv.cuh"
#include "qwen4_ngram.cuh"
#include "sparse_index.cuh"
#include "tiered_slot_cache.cuh"
#include "tiered_prefetch.cuh"
#include "grouped_prefill.cuh"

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
using namespace perfuse_test;
using qwen4_kv::HEAD_DIM;
using qwen4_kv::NUM_GROUPS;
using qwen4_kv::Partial256;
using qwen4_kv::QuantTileD256;

#include "speculative_graph.cuh"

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
    const int lane = threadIdx.x;
    // 1. Warp-32 variant (1 element per lane for group 0).
    out_warp[lane] = qwen4_kv::hadamard32_warp(in[lane], lane);
    // 2. 8x4 variant (4 lanes x 8 consecutive elements per group, 8 groups = 256 dims).
    float v8[8];
    for (int k = 0; k < 8; ++k) v8[k] = in[lane * 8 + k];
    qwen4_kv::hadamard32_8x4(v8, lane, qwen4_kv::INV_SQRT32);
    for (int k = 0; k < 8; ++k) out_8x4[lane * 8 + k] = v8[k];
    // 3. 4x8 variant (8 stride-4 lanes x 4 stride-8 elements per group, 8 groups = 256 dims).
    const int g = lane >> 2;
    const int t = lane & 3;
    for (int grp = 0; grp < 8; ++grp) {
        const int base = grp * 32 + g;
        float v4[4] = {in[base], in[base + 8], in[base + 16], in[base + 24]};
        qwen4_kv::hadamard32_4x8(v4, lane, qwen4_kv::INV_SQRT32);
        if (t == 0) {
            out_4x8[base] = v4[0];
            out_4x8[base + 8] = v4[1];
            out_4x8[base + 16] = v4[2];
            out_4x8[base + 24] = v4[3];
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

void read_tile_cpu(const QuantTileD256* cache, size_t idx, float out[HEAD_DIM]) {
    dequant_tile_cpu(cache[idx], out);
}

void read_tile_cpu(const fp16* cache, size_t idx, float out[HEAD_DIM]) {
    for (int d = 0; d < HEAD_DIM; ++d) out[d] = __half2float(cache[idx * HEAD_DIM + d]);
}

template <typename KV>
std::vector<float> ref_attention(
    const std::vector<fp16>& q_buf,
    const KV* k_tiles,
    const KV* v_tiles,
    const std::vector<uint32_t>& query_starts,
    const std::vector<uint32_t>& context_lens,
    const std::vector<int32_t>& block_tables,
    const std::vector<int32_t>* sel_blocks,
    const std::vector<int32_t>* sel_counts,
    int NH, int NKV, int block_size, int max_blocks_per_seq,
    int cr, int block_topk,
    int slot_tokens = 0
) {
    const int num_seqs = static_cast<int>(context_lens.size());
    const int T = static_cast<int>(query_starts.back());
    const int gqa = NH / NKV;
    const int eff_st = (slot_tokens > 0) ? slot_tokens : block_size;
    const int spb = block_size / eff_st;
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
                    int virt_sub = pb * spb + (bo / eff_st);
                    int in_sub = bo % eff_st;
                    size_t tile_idx = qwen4_kv::tiered_tile_index(virt_sub, kh, in_sub, NKV, eff_st);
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
                    int virt_sub = pb * spb + (bo / eff_st);
                    int in_sub = bo % eff_st;
                    size_t tile_idx = qwen4_kv::tiered_tile_index(virt_sub, kh, in_sub, NKV, eff_st);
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
    int cr, int block_topk,
    int slot_tokens = 0
) {
    return ref_attention(q_buf, k_tiles.data(), v_tiles.data(), query_starts, context_lens,
                         block_tables, sel_blocks, sel_counts, NH, NKV, block_size,
                         max_blocks_per_seq, cr, block_topk, slot_tokens);
}

float compare_fp16_to_ref(const std::vector<fp16>& got, const std::vector<float>& ref,
                          float* out_rel_rms = nullptr) {
    require(got.size() == ref.size(), "output size mismatch");
    float max_abs = 0.0f;
    double sq_err = 0.0;
    double sq_ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        float g = __half2float(got[i]);
        require(std::isfinite(g) && std::isfinite(ref[i]), "non-finite output or ref");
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
                require(perfuse_test::half_to_bits(exp_g) == perfuse_test::half_to_bits(got_g), "gate mismatch");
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

    // Verify GPU/CPU equivalence across hadamard32_warp, hadamard32_8x4, and hadamard32_4x8.
    std::vector<float> x(HEAD_DIM);
    for (int d = 0; d < HEAD_DIM; ++d) x[d] = norm(rng);
    std::vector<float> rx = x;
    for (int g = 0; g < NUM_GROUPS; ++g) hadamard32_cpu(rx.data() + g * 32);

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
    std::printf("[PASS] Test 1b: H32 GPU layouts (warp / 8x4 / 4x8) match reference\n");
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
    auto fill_sparse_selection = [&](const std::vector<uint32_t>& ctx_lens) {
        for (int s = 0; s < num_seqs; ++s) {
            int qs = static_cast<int>(query_starts[s]);
            int qe = static_cast<int>(query_starts[s + 1]);
            int ctx = static_cast<int>(ctx_lens[s]);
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
    };
    if (sparse) fill_sparse_selection(context_lens);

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
                nullptr, nullptr, nullptr, 0);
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
                nullptr, nullptr, nullptr, 0);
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
            fill_sparse_selection(ctx2);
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
        run_attention_case("Test 2f: QSA boundary ctx=2051 -> 2052 (crosses into sparse!) split=64 + graph",
                           16, 2, 16, {0, 1}, {2051}, bt, num_blocks, num_blocks, true, 64, false, true, 106);
        run_attention_case("Test 2g: QSA sparse ctx=2403 (tail=3) split=64 + graph",
                           16, 2, 16, {0, 1}, {2403}, bt, num_blocks, num_blocks, true, 64, false, true, 107);
        run_attention_case("Test 2h: QSA sparse mixed prefill crossing 2051..2060 non-split",
                           16, 2, 16, {0, 16}, {2060}, bt, num_blocks, num_blocks, true, 1, false, false, 108);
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
    DevBuf qk, hist, coords, positions, grid, slots, starts, lengths, pages, seq, norm, cos, sin;
    sparse_index::SparseIndexStore pool;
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
    pool.alloc(T / CR, DK);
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
            qk.as<fp16>(), hist.as<fp16>(), pool.data, pool.scales, coords.as<QsaRopePos>(), norm.as<fp16>(),
            cos.as<fp16>(), sin.as<fp16>(), starts.as<uint32_t>(), lengths.as<uint32_t>(),
            pages.as<int32_t>(), seq.as<int32_t>(), PAGES, BLOCK, CR, 1, DK, 64, HIST, 1e-6f, 11, 10);
        check_cuda(cudaDeviceSynchronize(), "QSA history step");
    };
    step(0, T);
    std::vector<uint8_t> expected_data(T / CR * DK);
    std::vector<fp16> expected_scales(T / CR);
    check_cuda(cudaMemcpy(expected_data.data(), pool.data, pool.data_bytes, cudaMemcpyDeviceToHost), "dl expected data");
    check_cuda(cudaMemcpy(expected_scales.data(), pool.scales, pool.scales_bytes, cudaMemcpyDeviceToHost), "dl expected scales");
    check_cuda(cudaMemset(pool.data, 0, pool.data_bytes), "clear pooled key data");
    check_cuda(cudaMemset(pool.scales, 0, pool.scales_bytes), "clear pooled key scales");
    check_cuda(cudaMemset(coords.ptr, 0, coords.bytes), "clear pool positions");
    step(0, HIST - 2);
    step(HIST - 2, VERIFY, true);  // Only the anchor is committed.
    step(HIST - 1, 2);
    step(HIST + 1, T - HIST - 1);
    std::vector<uint8_t> actual_data(T / CR * DK);
    std::vector<fp16> actual_scales(T / CR);
    check_cuda(cudaMemcpy(actual_data.data(), pool.data, pool.data_bytes, cudaMemcpyDeviceToHost), "dl actual data");
    check_cuda(cudaMemcpy(actual_scales.data(), pool.scales, pool.scales_bytes, cudaMemcpyDeviceToHost), "dl actual scales");
    require(std::memcmp(expected_data.data(), actual_data.data(), pool.data_bytes) == 0, "QSA pooled int8 data after rollback");
    require(std::memcmp(expected_scales.data(), actual_scales.data(), pool.scales_bytes) == 0, "QSA pooled scales after rollback");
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

    // Allocate a single layer (testing 256K addressing without burning 1.5 GiB on 9 unused layers).
    uint32_t alloc_layers = 1u;
    std::vector<DevBuf> k_layers(alloc_layers), v_layers(alloc_layers);
    for (uint32_t l = 0; l < alloc_layers; ++l) {
        k_layers[l].alloc(int4_layer_bytes);
        v_layers[l].alloc(int4_layer_bytes);
    }
    const uint32_t test_layer = alloc_layers - 1u;
    size_t free_after = 0;
    check_cuda(cudaMemGetInfo(&free_after, &total_vram), "cudaMemGetInfo after 256K");
    double kv_gib = static_cast<double>(alloc_layers * 2ULL * int4_layer_bytes) / (1024.0 * 1024.0 * 1024.0);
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
    build_rope_tables(2048, 64, 10000000.0f, cos_h, sin_h);
    std::vector<uint32_t> rope_pos(write_pos.size());
    for (size_t i = 0; i < write_pos.size(); ++i) rope_pos[i] = write_pos[i] & 2047u;

    DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
    d_qg.upload(qg); d_kr.upload(kr); d_vr.upload(vr);
    d_nw.upload(norm_w); d_cos.upload(cos_h); d_sin.upload(sin_h);
    d_pos.upload(rope_pos); d_sl.upload(write_slots);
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
    std::printf("[PASS] Test 4: 256K pool allocation (%u/%u layers INT4 KV=%.3f GiB, GPU delta=%.3f GiB) & long-pos sparse graph (ctx=262143/262144 max_err=%.5f/%.5f)\n",
                alloc_layers, NUM_FULL_LAYERS, kv_gib, delta_gib, err1, err2);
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

    // 1. Only Qwen4 supports INT4 KV with 256-wide heads.
    {
        auto cfg = make_model_cfg(256);
        uint64_t h = 0;
        require(perfuse_cuda_create(&cfg, &h) == 0, "create non-qwen4");
        int32_t rc = perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4);
        std::string err = last_api_error();
        perfuse_cuda_destroy(h);
        require(rc != 0 && err.find("128") != std::string::npos,
                "expected dense D256 rejection, got rc=" + std::to_string(rc) + " err=" + err);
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
        // Dedicated embed-only offload handles non-MiB-aligned embeddings without touching experts,
        // and pre-finalize memory_info reports live free VRAM + exact embed_bytes.
        {
            auto unaligned_cfg = cfg;
            unaligned_cfg.vocab_size = 1536;
            unaligned_cfg.hidden_size = 512; // 1.5 MiB (not MiB-aligned)
            uint64_t h = 0;
            require(perfuse_cuda_create(&unaligned_cfg, &h) == 0, "create unaligned embed offload test");
            require(perfuse_cuda_configure_exl3(h) == 0, "configure exl3 unaligned embed test");
            require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "configure qwen4 unaligned embed test");
            PerfuseCudaMemoryInfo pre{};
            require(perfuse_cuda_memory_info(h, &pre) == 0, "pre-finalize memory_info must succeed");
            require(pre.total_bytes > 0 && pre.embed_bytes == 0, "pre-plan memory_info reports device VRAM");
            require(perfuse_cuda_plan_qwen4_embed_offload(h) == 0, "plan unaligned embed-only offload");
            PerfuseCudaMemoryInfo planned{};
            require(perfuse_cuda_memory_info(h, &planned) == 0, "post-plan memory_info");
            require(planned.embed_bytes == 1536ULL * 512ULL * 2ULL, "exact unaligned embed_bytes");
            require(planned.vision_layers == 0 && planned.vision_bytes == 0 &&
                    planned.experts == 0 && planned.expert_bytes == 0 && planned.staging_bytes == 0,
                    "embed-only offload must not touch vision or experts");
            int64_t bad_shape[1] = {4};
            uint16_t dummy[4] = {};
            require(perfuse_cuda_load_weight(h, reinterpret_cast<const uint8_t*>("model.embed_tokens.weight"),
                    std::strlen("model.embed_tokens.weight"),
                    1u, bad_shape, 1, reinterpret_cast<const uint8_t*>(dummy), sizeof(dummy)) != 0,
                    "embed_tokens must be planned offloaded");
            require(perfuse_cuda_load_weight(h, reinterpret_cast<const uint8_t*>("model.layers.0.mlp.experts.0.gate_proj.trellis"),
                    std::strlen("model.layers.0.mlp.experts.0.gate_proj.trellis"),
                    6u, bad_shape, 1, reinterpret_cast<const uint8_t*>(dummy), sizeof(dummy)) == 0,
                    "experts must stay on GPU under embed-only offload");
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
    // 7. Tiered KV gpu_kv_blocks C API validation.
    {
        auto cfg = make_model_cfg(256);
        auto q4 = make_q4_cfg();
        // Dense INT4 uses the same hot-block minimum and requires 16-token pages.
        {
            auto dense = make_model_cfg(128);
            uint64_t h = 0;
            require(perfuse_cuda_create(&dense, &h) == 0, "create dense tiered test");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 2048u) != 0, "reject dense FP16 gpu_kv_blocks");
            require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "dense INT4");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 1023u) != 0, "reject undersized dense hot pool");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, 1024u) == 0, "accept dense hot pool");
            require(perfuse_cuda_finalize(h, 2048u, 8u) != 0 && last_api_error().find("16-token") != std::string::npos,
                    "dense INT4 must reject 8-token pages before loading weights");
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
        // Host pinned budget guard must fast-fail on obviously impossible allocations (1 PiB).
        if (tiered_cache::query_host_available_bytes() > 0ULL) {
            bool threw = false;
            try {
                tiered_cache::check_host_pinned_budget(1ULL << 50);
            } catch (const std::exception& e) {
                threw = std::string(e.what()).find("MemAvailable") != std::string::npos;
            }
            require(threw, "check_host_pinned_budget must fast-fail with MemAvailable message");
        }
    }
    // 8. Production perfuse_cuda_state_pool_info() & CoW/Strata FFI on a finalized tiny tiered Qwen4 INT4 model (M3 + P1)
    {
        auto build_q4_before_finalize = [&](uint32_t max_seq, uint32_t gpu_blocks) -> uint64_t {
            constexpr uint32_t V = 256, H = 256, NH = 8, NKV = 1, D = 256;
            constexpr uint32_t HC = 4, RANK = 64, E = 2, K = 1, MOE_I = 128, SH_I = 128;
            constexpr uint32_t IDX_H = 4, IDX_DK = 128, CR = 4;
            PerfuseCudaModelConfig mcfg{};
            mcfg.vocab_size = V;
            mcfg.hidden_size = H;
            mcfg.intermediate_size = SH_I;
            mcfg.num_hidden_layers = 1;
            mcfg.num_attention_heads = NH;
            mcfg.num_key_value_heads = NKV;
            mcfg.head_dim = D;
            mcfg.max_seq_len = max_seq;
            mcfg.rms_norm_eps = 1e-6f;
            mcfg.rope_theta = 10000000.0f;

            PerfuseCudaQwen4Config q4{};
            q4.layer_is_full_mask = 1ULL;
            q4.hc_count = HC;
            q4.hc_lowrank = RANK;
            q4.linear_conv_kernel_dim = 4;
            q4.linear_num_key_heads = 4;
            q4.linear_num_value_heads = 4;
            q4.linear_key_head_dim = 128;
            q4.linear_value_head_dim = 128;
            q4.num_experts = E;
            q4.num_experts_per_tok = K;
            q4.moe_intermediate_size = MOE_I;
            q4.shared_expert_intermediate_size = SH_I;
            q4.rotary_dim = 64;
            q4.indexer_n_heads = IDX_H;
            q4.indexer_kv_heads = 1;
            q4.indexer_head_dim = IDX_DK;
            q4.indexer_budget = 2048;
            q4.indexer_compress_ratio = CR;
            q4.ple_layer_idx = -1;
            q4.ple_embed_dim = 256;
            q4.ple_conv_kernel_size = 4;
            q4.ngram_size = 3;
            q4.heads_per_ngram = 8;
            q4.ple_eos_token_id = 1;
            q4.output_gate_sigmoid = 1;

            uint64_t h = 0;
            require(perfuse_cuda_create(&mcfg, &h) == 0, "create tiny qwen4");
            require(perfuse_cuda_configure_exl3(h) == 0, "exl3 tiny qwen4");
            require(perfuse_cuda_configure_qwen4(h, &q4, nullptr, 0) == 0, "cfg tiny qwen4");
            require(perfuse_cuda_configure_kv_cache_dtype(h, PERFUSE_CUDA_KV_CACHE_INT4) == 0, "int4 tiny qwen4");
            require(perfuse_cuda_configure_gpu_kv_blocks(h, gpu_blocks) == 0, "gpu_kv_blocks tiny qwen4");

            auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> dims) {
                std::vector<int64_t> sh(dims);
                size_t elems = 1;
                for (int64_t d : sh) elems *= static_cast<size_t>(d);
                std::vector<uint16_t> buf(elems, 0u);
                require(perfuse_cuda_load_weight(
                    h, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                    1u, sh.data(), sh.size(),
                    reinterpret_cast<const uint8_t*>(buf.data()), buf.size() * sizeof(uint16_t)) == 0,
                    "load_f16 " + name + ": " + last_api_error());
            };
            auto load_exl3_mat = [&](const std::string& prefix, int64_t in_dim, int64_t out_dim) {
                const int64_t words = 32; // 4-bit EXL3
                std::vector<int64_t> tsh = {in_dim / 16, out_dim / 16, words};
                std::vector<uint16_t> tbuf(static_cast<size_t>((in_dim / 16) * (out_dim / 16) * words), 0u);
                std::string tname = prefix + ".trellis";
                require(perfuse_cuda_load_weight(
                    h, reinterpret_cast<const uint8_t*>(tname.data()), tname.size(),
                    6u, tsh.data(), tsh.size(),
                    reinterpret_cast<const uint8_t*>(tbuf.data()), tbuf.size() * sizeof(uint16_t)) == 0,
                    "load trellis " + tname + ": " + last_api_error());
                load_f16(prefix + ".suh", {in_dim});
                load_f16(prefix + ".svh", {out_dim});
            };
            auto load_hc = [&](const std::string& prefix, bool with_inject) {
                load_f16(prefix + ".hc_norm.weight", {HC * H});
                load_f16(prefix + ".input_mix_weight_down.weight", {RANK, HC * H});
                load_f16(prefix + ".input_mix_weight_up.weight", {HC * H, RANK});
                if (with_inject) load_f16(prefix + ".block_inject_weight.weight", {HC, HC * H});
            };

            load_f16("model.embed_tokens.weight", {V, H});
            load_exl3_mat("lm_head", H, V);
            load_hc("model.hyper_connection_mixer", false);
            const std::string p = "model.layers.0.";
            load_hc(p + "attn_hyper_connection", true);
            load_hc(p + "mlp_hyper_connection", true);
            load_f16(p + "self_attn.q_norm.weight", {D});
            load_f16(p + "self_attn.k_norm.weight", {D});
            load_exl3_mat(p + "self_attn.q_proj", H, NH * 2 * D);
            load_exl3_mat(p + "self_attn.k_proj", H, NKV * D);
            load_exl3_mat(p + "self_attn.v_proj", H, NKV * D);
            load_exl3_mat(p + "self_attn.o_proj", NH * D, H);
            load_exl3_mat(p + "self_attn.indexer.index_qk_proj", H, (IDX_H + 1) * IDX_DK);
            load_f16(p + "self_attn.indexer.q_layernorm.weight", {IDX_DK});
            load_f16(p + "self_attn.indexer.k_layernorm.weight", {IDX_DK});
            load_f16(p + "mlp.gate.weight", {E, H});
            load_f16(p + "mlp.shared_expert_gate.weight", {1, H});
            load_exl3_mat(p + "mlp.shared_expert.gate_proj", H, SH_I);
            load_exl3_mat(p + "mlp.shared_expert.up_proj", H, SH_I);
            load_exl3_mat(p + "mlp.shared_expert.down_proj", SH_I, H);
            for (uint32_t e = 0; e < E; ++e) {
                std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
                load_exl3_mat(ep + "gate_proj", H, MOE_I);
                load_exl3_mat(ep + "up_proj", H, MOE_I);
                load_exl3_mat(ep + "down_proj", MOE_I, H);
            }
            return h;
        };

        // P1 regression: real perfuse_cuda_finalize (trunk-only, no MTP) with oversized num_kv_blocks
        // must count trunk full-attention layers and fast-fail with MemAvailable before pinning RAM!
        const uint64_t host_avail = tiered_cache::query_host_available_bytes();
        if (host_avail > 0ULL) {
            const uint64_t bytes_per_blk = 2ULL * qwen4_kv::kv_layer_bytes(1u, 1u, 16u, 256u, true); // 4608 B
            const uint64_t max_valid_blocks = static_cast<uint64_t>(INT32_MAX / 16);
            const uint64_t huge_blocks = std::min<uint64_t>(max_valid_blocks, (host_avail / bytes_per_blk) + 100000ULL);
            if (huge_blocks * bytes_per_blk > (host_avail / 100ULL) * 85ULL) {
                uint64_t h_huge = build_q4_before_finalize(32768u, 1024u);
                int32_t rc = perfuse_cuda_finalize(h_huge, static_cast<uint32_t>(huge_blocks), 16u);
                std::string err = last_api_error();
                perfuse_cuda_destroy(h_huge);
                require(rc != 0 && err.find("MemAvailable") != std::string::npos,
                        "production perfuse_cuda_finalize must reject oversized trunk host backing: rc=" +
                        std::to_string(rc) + " err=" + err);
            }
        }

        constexpr uint32_t VIRT_BLKS = 2048u;
        constexpr uint32_t HOT_BLKS = 1024u;
        uint64_t h_tiered = build_q4_before_finalize(VIRT_BLKS * 16u, HOT_BLKS);
        require(perfuse_cuda_finalize(h_tiered, VIRT_BLKS, 16u) == 0,
                "finalize tiny tiered qwen4: " + last_api_error());
        uint64_t h_full = build_q4_before_finalize(VIRT_BLKS * 16u, 0u);
        require(perfuse_cuda_finalize(h_full, VIRT_BLKS, 16u) == 0,
                "finalize tiny full qwen4: " + last_api_error());
        PerfuseCudaStatePoolInfo info_tiered{}, info_full{};
        require(perfuse_cuda_state_pool_info(h_tiered, &info_tiered) == 0, "state_pool_info tiered");
        require(perfuse_cuda_state_pool_info(h_full, &info_full) == 0, "state_pool_info full");

        // Exact GPU VRAM & Host page accounting check for production state_pool_info() (M3 + Phase 3 sub-blocks):
        //   1 layer, NKV=1, block_size=16, QSA active (cr=4 -> slot_tokens=4, sub_per_block=4):
        //     kv_page = 16 * 144 = 2304 B (K+V = 4608 B/blk)
        //     qsa_data_page = 4 * 128 * 1 = 512 B/blk (16B aligned)
        //     qsa_scales_page = 4 * 2 = 8 B/blk (padded to 16 B in Strata host page stride)
        //     host_page_stride = 2304 + 2304 + 512 + 16 = 5136 B/blk
        //     tiered GPU = 2 * (1024 * 2304) + (2048*4)*4 + (1024*4)*(4+4+4) + 8 + 4 + 2048*(512 + 8)
        constexpr uint32_t SUB_PER_BLK = 4u;
        const size_t kv_plane_gpu = qwen4_kv::kv_layer_bytes(HOT_BLKS, 1u, 16u, 256u, true);
        const size_t virt_slots = static_cast<size_t>(VIRT_BLKS) * SUB_PER_BLK;
        const size_t hot_slots = static_cast<size_t>(HOT_BLKS) * SUB_PER_BLK;
        const size_t meta_gpu = virt_slots * sizeof(int32_t)
                              + hot_slots * (sizeof(int32_t) + 2 * sizeof(uint32_t))
                              + 2 * sizeof(uint32_t) + sizeof(float);
        const size_t qsa_gpu = static_cast<size_t>(VIRT_BLKS) *
            (sparse_index::SparseIndexStore::data_page_bytes(4u, 128u) +
             sparse_index::SparseIndexStore::scales_page_bytes(4u));
        const size_t expected_total_gpu = 2 * kv_plane_gpu + meta_gpu + qsa_gpu;
        const uint64_t expected_per_virt = (expected_total_gpu + VIRT_BLKS - 1) / VIRT_BLKS;
        require(info_tiered.kv_page_bytes_gpu == expected_per_virt,
                "production state_pool_info kv_page_bytes_gpu mismatch: got=" +
                std::to_string(info_tiered.kv_page_bytes_gpu) + " expected=" + std::to_string(expected_per_virt));
        require(info_tiered.kv_page_bytes_gpu < info_full.kv_page_bytes_gpu,
                "tiered kv_page_bytes_gpu must be strictly smaller than full-GPU");
        require(info_tiered.kv_page_bytes_host == 5136u && info_tiered.kv_page_bytes_host == info_full.kv_page_bytes_host,
                "tiered Strata host page stride must be exact 5136 B and match full-GPU");

        // Production FFI CoW copy + Strata offload/reload + out-of-range fast-fail on finalized tiered model.
        require(perfuse_cuda_state_pool_configure(h_tiered, 64u * 16u, 2u, 2u) == 0, "configure state pool tiered");
        uint32_t s_blk = 0u, d_blk = 1u, bad_blk = VIRT_BLKS + 5u;
        require(perfuse_cuda_kv_copy_blocks(h_tiered, &s_blk, 1, &d_blk, 1) == 0, "FFI tiered kv_copy_blocks");
        require(perfuse_cuda_kv_copy_blocks(h_tiered, &bad_blk, 1, &d_blk, 1) != 0, "FFI tiered kv_copy_blocks bad src");
        uint32_t hslot = 0u;
        uint64_t gen = 0ULL, op_off = 0ULL, op_load = 0ULL;
        require(perfuse_cuda_kv_offload_async(h_tiered, &s_blk, 1, &hslot, 1, &gen, 1, &op_off) == 0, "FFI tiered offload");
        require(perfuse_cuda_kv_transfer_sync(h_tiered, op_off) == 1, "FFI tiered offload sync");
        require(perfuse_cuda_kv_load_async(h_tiered, &hslot, 1, &gen, 1, &bad_blk, 1, &op_load) != 0, "FFI tiered load bad dst");
        require(perfuse_cuda_kv_load_async(h_tiered, &hslot, 1, &gen, 1, &d_blk, 1, &op_load) == 0, "FFI tiered load");
        require(perfuse_cuda_kv_transfer_sync(h_tiered, op_load) == 1, "FFI tiered load sync");

        perfuse_cuda_destroy(h_full);
        perfuse_cuda_destroy(h_tiered);
    }
    std::printf("[PASS] Test 5: C API validation, host budget guard & production tiered state_pool_info() accounting\n");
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
    constexpr uint32_t SLOT_TOKENS = 4u;        // Sub-block granularity (1:1 with QSA cr=4)
    constexpr uint32_t SUB_PER_BLOCK = BLOCK_SIZE / SLOT_TOKENS; // 4
    constexpr uint32_t NUM_VIRT_BLOCKS = MAX_SEQ / BLOCK_SIZE;   // 65,536
    constexpr uint32_t GPU_HOT_BLOCKS = 2048u;                   // 32K hot tokens on GPU
    constexpr uint32_t NUM_VIRT_SLOTS = NUM_VIRT_BLOCKS * SUB_PER_BLOCK; // 262,144
    constexpr uint32_t GPU_HOT_SLOTS = GPU_HOT_BLOCKS * SUB_PER_BLOCK;   // 8,192
    constexpr uint32_t NH = 16u, NKV = 2u, CR = 4u, TOPK = 512u;
    constexpr uint32_t NUM_POOLS = MAX_SEQ / CR; // 262,144

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create 1M stream");

    size_t free_before = 0, total_vram = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_vram), "cudaMemGetInfo before 1M");

    tiered_cache::TieredKvLayer layer;
    layer.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
    require(layer.slot_tokens == static_cast<int>(SLOT_TOKENS) &&
            layer.sub_per_block == static_cast<int>(SUB_PER_BLOCK) &&
            layer.num_virt_slots == static_cast<int>(NUM_VIRT_SLOTS) &&
            layer.num_gpu_slots == static_cast<int>(GPU_HOT_SLOTS) &&
            layer.slot_bytes == NKV * SLOT_TOKENS * sizeof(QuantTileD256),
            "1M sub-block TieredKvLayer geometry mismatch");
    tiered_cache::TieredPromoteScratch promote_scratch;
    promote_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);

    // Also allocate 1 layer of GPU-resident 8-bit SparseIndexStore (32.5 MiB) to reflect real 1M per-layer VRAM.
    sparse_index::SparseIndexStore qsa_store;
    qsa_store.alloc(NUM_POOLS, 128);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M tiered init");

    size_t free_after = 0;
    check_cuda(cudaMemGetInfo(&free_after, &total_vram), "cudaMemGetInfo after 1M");
    const double vram_delta_mib = static_cast<double>(free_before - free_after) / (1024.0 * 1024.0);
    const double host_mib = static_cast<double>(layer.host_bytes) / (1024.0 * 1024.0);
    const double gpu_kv_mib = static_cast<double>(layer.gpu_bytes) / (1024.0 * 1024.0);
    const double gpu_qsa_mib = static_cast<double>(qsa_store.total_bytes()) / (1024.0 * 1024.0);
    require(vram_delta_mib < 256.0, "1M single-layer VRAM delta exceeded budget: " + std::to_string(vram_delta_mib));

    const auto view = layer.view();

    // Helper: verify 1-to-1 bijection between virt_to_gpu and gpu_to_virt at sub-slot granularity.
    auto verify_bijection = [&](const char* tag) {
        std::vector<int32_t> h_v2g(NUM_VIRT_SLOTS);
        std::vector<int32_t> h_g2v(GPU_HOT_SLOTS);
        check_cuda(cudaMemcpy(h_v2g.data(), view.virt_to_gpu, h_v2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl v2g");
        check_cuda(cudaMemcpy(h_g2v.data(), view.gpu_to_virt, h_g2v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl g2v");
        int hot_count = 0;
        for (uint32_t g = 0; g < GPU_HOT_SLOTS; ++g) {
            int32_t v = h_g2v[g];
            if (v >= 0) {
                require(static_cast<uint32_t>(v) < NUM_VIRT_SLOTS, std::string(tag) + ": g2v out of range");
                require(h_v2g[v] == static_cast<int32_t>(g), std::string(tag) + ": g2v/v2g mismatch");
                ++hot_count;
            } else {
                require(v == -1, std::string(tag) + ": invalid free g2v");
            }
        }
        for (uint32_t v = 0; v < NUM_VIRT_SLOTS; ++v) {
            int32_t g = h_v2g[v];
            if (g >= 0) {
                require(static_cast<uint32_t>(g) < GPU_HOT_SLOTS, std::string(tag) + ": v2g out of range");
                require(h_g2v[g] == static_cast<int32_t>(v), std::string(tag) + ": v2g/g2v mismatch");
            } else {
                require(g == -1, std::string(tag) + ": invalid cold v2g");
            }
        }
        return std::pair<std::vector<int32_t>, int>{std::move(h_v2g), hot_count};
    };

    // Build a bijective permuted 65,536-block page table across the entire 1M virtual space.
    std::vector<int32_t> bt(NUM_VIRT_BLOCKS);
    for (uint32_t b = 0; b < NUM_VIRT_BLOCKS; ++b) {
        bt[b] = static_cast<int32_t>((b * 16381u + 7919u) & (NUM_VIRT_BLOCKS - 1u));
    }
    auto pool_to_virt_sub = [&](int32_t p) -> int32_t {
        return (bt[static_cast<uint32_t>(p) >> 2] << 2) | (p & 3);
    };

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

    // Collect every unique pool touched by sel_blocks + pool 262143 + Graph thrash replays 2..5
    // + epoch-wraparound replay ((10000+i)*4) + multi-sequence shared prefix pools (0..511)*4.
    // Deduplicating pools eliminates concurrent writes to identical slots and ensures zero uninitialized KV reads.
    std::vector<int32_t> init_pools(sel_blocks.begin(), sel_blocks.end());
    for (int rep = 2; rep <= 5; ++rep) {
        for (uint32_t i = 0; i < TOPK; ++i) {
            init_pools.push_back(static_cast<int32_t>(((rep - 2) * 512u + i) * 4u + 1u));
        }
    }
    for (uint32_t i = 0; i < TOPK; ++i) init_pools.push_back(static_cast<int32_t>((10000u + i) * 4u));
    for (uint32_t i = 0; i < TOPK; ++i) init_pools.push_back(static_cast<int32_t>(i * 4u));
    init_pools.push_back(static_cast<int32_t>(MAX_SEQ / CR - 1u)); // pool 262143 (pos MAX_SEQ-4..MAX_SEQ-1)
    std::sort(init_pools.begin(), init_pools.end());
    init_pools.erase(std::unique(init_pools.begin(), init_pools.end()), init_pools.end());

    std::vector<uint32_t> write_pos;
    std::vector<int32_t> write_slots;
    write_pos.reserve(init_pools.size() * CR);
    write_slots.reserve(init_pools.size() * CR);
    for (int32_t p : init_pools) {
        for (uint32_t off = 0; off < CR; ++off) {
            uint32_t pos = static_cast<uint32_t>(p) * CR + off;
            write_pos.push_back(pos);
            write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
        }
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

    // Write tiles using tiered write-through kernel (compact 2048-entry RoPE table avoids 33M CPU trig calls).
    {
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(2048, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> rope_pos(write_pos.size());
        for (size_t i = 0; i < write_pos.size(); ++i) rope_pos[i] = write_pos[i] & 2047u;
        DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
        d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
        d_nw.upload(norm_w, stream); d_cos.upload(cos_h, stream); d_sin.upload(sin_h, stream);
        d_pos.upload(rope_pos, stream); d_sl.upload(write_slots, stream);
        d_qo.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));
        d_go.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));

        qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(W, NH + NKV), HEAD_DIM, 0, stream>>>(
            d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
            d_qo.as<fp16>(), d_go.as<fp16>(),
            d_nw.as<fp16>(), d_nw.as<fp16>(),
            d_cos.as<fp16>(), d_sin.as<fp16>(),
            d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
            view.gpu_k, view.gpu_v,
            NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
            view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
        check_cuda(cudaGetLastError(), "1M tiered write-through");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M tiered write");
    }

    // Helper: CPU reference reading directly from authoritative host mapped backing without copying the 1M cache.
    const auto* host_k_tiles = static_cast<const QuantTileD256*>(layer.host_k_ptr);
    const auto* host_v_tiles = static_cast<const QuantTileD256*>(layer.host_v_ptr);
    auto ref_attention_host = [&](const std::vector<fp16>& q_buf,
                                  const std::vector<uint32_t>& qs,
                                  const std::vector<uint32_t>& ctx,
                                  const std::vector<int32_t>& sb,
                                  const std::vector<int32_t>& sc) {
        return ref_attention(q_buf, host_k_tiles, host_v_tiles, qs, ctx, bt, &sb, &sc,
                             static_cast<int>(NH), static_cast<int>(NKV), static_cast<int>(BLOCK_SIZE),
                             static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(CR), static_cast<int>(TOPK),
                             static_cast<int>(SLOT_TOKENS));
    };

    // 1. Stress Clock-LRU eviction by promoting 17 waves of 512 distinct sub-slots (8,704 > 8,192 GPU hot slots!).
    DevBuf d_qs, d_ctx, d_bt, d_sb, d_sc, d_q, d_out, d_partials;
    d_bt.upload(bt, stream);
    d_qs.upload(std::vector<uint32_t>{0u, 1u}, stream);
    d_ctx.upload(std::vector<uint32_t>{MAX_SEQ - 1u}, stream);
    d_sc.upload(std::vector<int32_t>{static_cast<int32_t>(TOPK)}, stream);
    for (int wave = 0; wave < 17; ++wave) {
        std::vector<int32_t> wave_sb(TOPK);
        for (uint32_t i = 0; i < TOPK; ++i) {
            wave_sb[i] = static_cast<int32_t>(wave * 512u + i); // 1 distinct virtual sub-slot per pool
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
    require(hot_after_stress == static_cast<int>(GPU_HOT_SLOTS),
            "expected full GPU hot sub-slot pool after eviction stress, got " + std::to_string(hot_after_stress));

    // 2. Test write-through coherence on an already-hot GPU sub-slot:
    //    Promote `sel_blocks` so tail sub-slot `(bt[65535]<<2)|3` is hot on GPU, then rewrite token 1,048,575
    //    and confirm GPU hot sub-slot & Host backing match bit-for-bit!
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
    const int32_t tail_vs = (tail_vb << 2) | 3;
    require(v2g_prom[tail_vs] >= 0, "tail sub-slot must be hot on GPU after promote");
    {
        const int32_t tail_gpu = v2g_prom[tail_vs];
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
        qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(1, NH + NKV), HEAD_DIM, 0, stream>>>(
            d_qg1.as<fp16>(), d_kr1.as<fp16>(), d_vr1.as<fp16>(),
            d_qo1.as<fp16>(), d_go1.as<fp16>(),
            d_nw1.as<fp16>(), d_nw1.as<fp16>(),
            d_c1.as<fp16>(), d_s1.as<fp16>(),
            d_p1.as<uint32_t>(), d_sl1.as<int32_t>(),
            view.gpu_k, view.gpu_v,
            NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
            view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
        check_cuda(cudaStreamSynchronize(stream), "sync hot write-through");
        const size_t sub_tiles = static_cast<size_t>(NKV) * SLOT_TOKENS;
        std::vector<QuantTileD256> gpu_k_sub(sub_tiles), gpu_v_sub(sub_tiles);
        check_cuda(cudaMemcpy(gpu_k_sub.data(), view.gpu_k + static_cast<size_t>(tail_gpu) * sub_tiles,
                              sub_tiles * sizeof(QuantTileD256), cudaMemcpyDeviceToHost), "dl gpu_k tail");
        check_cuda(cudaMemcpy(gpu_v_sub.data(), view.gpu_v + static_cast<size_t>(tail_gpu) * sub_tiles,
                              sub_tiles * sizeof(QuantTileD256), cudaMemcpyDeviceToHost), "dl gpu_v tail");
        require(std::memcmp(gpu_k_sub.data(), host_k_tiles + static_cast<size_t>(tail_vs) * sub_tiles,
                            sub_tiles * sizeof(QuantTileD256)) == 0, "hot write-through K mismatch");
        require(std::memcmp(gpu_v_sub.data(), host_v_tiles + static_cast<size_t>(tail_vs) * sub_tiles,
                            sub_tiles * sizeof(QuantTileD256)) == 0, "hot write-through V mismatch");
    }

    // 3. Exact numerical verification of GQA8 Split-K, Generic, and TC Sparse Union (4-window 1M)
    std::vector<fp16> q1(NH * HEAD_DIM);
    for (auto& x : q1) x = __float2half(dist(rng));
    d_q.upload(q1, stream);
    d_out.alloc(static_cast<size_t>(4) * NH * HEAD_DIM * sizeof(fp16));
    d_partials.alloc(static_cast<size_t>(NH) * 64 * sizeof(Partial256));

    auto launch_gqa8_splitk = [&]() {
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, 4><<<dim3(1, NH / 8, 64), 256, 0, stream>>>(
            d_q.as<fp16>(), view.gpu_k, view.gpu_v,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), d_partials.as<Partial256>(),
            1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
            view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
        qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
            d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
            d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 64);
    };

    // 3a. GQA8 Split-K (100% hot)
    launch_gqa8_splitk();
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
    launch_gqa8_splitk();
    check_cuda(cudaStreamSynchronize(stream), "sync 1M gqa8 mixed");
    float err_gqa8_mixed = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
    require(err_gqa8_mixed < 2e-3f, "1M GQA8 Split-K mixed hot/cold max_err=" + std::to_string(err_gqa8_mixed));

    // 3c. Generic D256 tiered (mixed hot+cold)
    qwen4_kv::paged_attention_d256_generic_int4_kernel<true, true, 4><<<dim3(1, NH), 32, 0, stream>>>(
        d_q.as<fp16>(), view.gpu_k, view.gpu_v,
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
        d_out.as<fp16>(), 1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
        view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
    check_cuda(cudaStreamSynchronize(stream), "sync 1M generic mixed");
    float err_generic = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
    require(err_generic < 2e-3f, "1M Generic mixed hot/cold max_err=" + std::to_string(err_generic));

    // 3d. Tensor Core Sparse Union across ALL 4 windows with 4 DISTINCT query window sets (I5-c)
    //   t=0: Windows 0 & 1 only (private + shared)
    //   t=1: Windows 1 & 2 only (cross-window overlap + private)
    //   t=2: Windows 2 & 3 only (includes 262,142)
    //   t=3: ALL 4 windows (0, 65535, 65536, 131071, 131072, 196607, 196608, 262142) + tail
    float err_tc_4win = 0.0f;
    bool tc_tiered_ok = false;
    check_cuda(qwen4_attn::query_tc_prefill_supported<true, true>(tc_tiered_ok), "query TC tiered");
    if (tc_tiered_ok) {
        std::vector<fp16> q4(4 * NH * HEAD_DIM);
        for (auto& x : q4) x = __float2half(dist(rng));
        std::vector<int32_t> sb4(4 * TOPK, 0);
        std::vector<int32_t> sc4 = {256, 256, 256, static_cast<int32_t>(TOPK)};
        // t=0: Win 0 (sel_blocks[0..127]) + Win 1 (sel_blocks[128..255])
        for (uint32_t i = 0; i < 256; ++i) sb4[0 * TOPK + i] = sel_blocks[i];
        // t=1: Win 1 (128..255) + Win 2 (256..383), skipping every 4th to create private & 2-token masks
        for (uint32_t i = 0; i < 128; ++i) {
            sb4[1 * TOPK + i] = sel_blocks[128 + ((i * 3u) & 127u)];
            sb4[1 * TOPK + 128 + i] = sel_blocks[256 + i];
        }
        // t=2: Win 2 (256..383) + Win 3 (384..511, ending at 262,142)
        for (uint32_t i = 0; i < 256; ++i) sb4[2 * TOPK + i] = sel_blocks[256 + i];
        // t=3: ALL 4 windows (0..511)
        for (uint32_t i = 0; i < TOPK; ++i) sb4[3 * TOPK + i] = sel_blocks[i];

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
            view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS), "launch 1M TC sparse union");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M TC sparse union");
        auto ref_tc = ref_attention_host(q4, {0u, 4u}, {MAX_SEQ - 1u}, sb4, sc4);
        err_tc_4win = compare_fp16_to_ref(d_out.download<fp16>(4 * NH * HEAD_DIM, stream), ref_tc);
        require(err_tc_4win < 2e-3f, "1M TC 4-window distinct sparse union max_err=" + std::to_string(err_tc_4win));
    }

    // 4. CUDA Graph capture & multi-replay (x6 with sustained hot-slot eviction thrashing!) + M1 epoch wraparound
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
        launch_gqa8_splitk();
        check_cuda(cudaStreamEndCapture(stream, &graph), "end 1M graph capture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate 1M graph");

        uint32_t prev_epoch = 0u;
        check_cuda(cudaMemcpy(&prev_epoch, view.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read epoch 0");

        // Replay 1: ctx = 1,048,575 (promotes the invalidated half inside graph!)
        check_cuda(cudaGraphLaunch(exec, stream), "1M graph replay 1");
        check_cuda(cudaStreamSynchronize(stream), "sync 1M graph replay 1");
        err_g1 = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_1m);
        require(err_g1 < 2e-3f, "1M graph replay 1 max_err=" + std::to_string(err_g1));
        uint32_t ep1 = 0u;
        check_cuda(cudaMemcpy(&ep1, view.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read epoch 1");
        require(ep1 == prev_epoch + 1u, "graph replay 1 epoch did not advance");
        prev_epoch = ep1;

        // Replays 2..6: sustained eviction thrashing (5 additional distinct 512-block waves = 2560 > 2048 GPU slots!)
        // ending with replay 6 at ctx = 1,048,576 + pool 262,143.
        for (int rep = 2; rep <= 6; ++rep) {
            std::vector<int32_t> sb_rep(TOPK);
            uint32_t cur_ctx = (rep == 6) ? MAX_SEQ : (MAX_SEQ - 1u);
            if (rep == 6) {
                sb_rep = sel_blocks;
                sb_rep[0] = static_cast<int32_t>(NUM_POOLS - 1u); // pool 262,143
                uint32_t inv_tail = static_cast<uint32_t>(bt[NUM_VIRT_BLOCKS - 1u]);
                invalidator.invalidate_async(stream, &inv_tail, 1);
            } else {
                // Disjoint blocks across waves so GPU hot slots continuously thrash and evict inside the graph!
                for (uint32_t i = 0; i < TOPK; ++i) {
                    sb_rep[i] = static_cast<int32_t>(((rep - 2) * 512u + i) * 4u + 1u);
                }
            }
            for (auto& x : q1) x = __float2half(dist(rng));
            d_q.upload(q1, stream);
            d_ctx.upload(std::vector<uint32_t>{cur_ctx}, stream);
            d_sb.upload(sb_rep, stream);
            check_cuda(cudaGraphLaunch(exec, stream), "1M graph thrash replay");
            check_cuda(cudaStreamSynchronize(stream), "sync 1M graph thrash replay");

            uint32_t cur_ep = 0u;
            check_cuda(cudaMemcpy(&cur_ep, view.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read cur_epoch");
            require(cur_ep == prev_epoch + 1u, "graph replay epoch mismatch");
            prev_epoch = cur_ep;

            auto [v2g_r, _hr] = verify_bijection("graph-thrash-replay");
            std::vector<uint32_t> h_pin(GPU_HOT_SLOTS);
            check_cuda(cudaMemcpy(h_pin.data(), view.pin_epoch, GPU_HOT_SLOTS * sizeof(uint32_t), cudaMemcpyDeviceToHost), "dl pin");
            for (int32_t p : sb_rep) {
                int32_t vs = pool_to_virt_sub(p);
                require(v2g_r[vs] >= 0, "graph replay selected sub-slot not resident");
                require(h_pin[v2g_r[vs]] == cur_ep, "graph replay selected sub-slot not pinned at cur_epoch");
            }
            auto ref_r = ref_attention_host(q1, {0u, 1u}, {cur_ctx}, sb_rep, {static_cast<int32_t>(TOPK)});
            float err_r = compare_fp16_to_ref(d_out.download<fp16>(NH * HEAD_DIM, stream), ref_r);
            require(err_r < 2e-3f, "1M graph thrash replay max_err=" + std::to_string(err_r));
            if (rep == 6) err_g2 = err_r;
        }

        // M1: Epoch wraparound (0xFFFFFFFF -> 1) must clear stale pin_epoch == 1 so eviction has no ghost pins!
        {
            const uint32_t max_ep = 0xFFFFFFFFu;
            std::vector<uint32_t> ghost_pins(GPU_HOT_SLOTS, 1u);
            check_cuda(cudaMemcpyAsync(view.cur_epoch, &max_ep, sizeof(uint32_t), cudaMemcpyHostToDevice, stream), "set max epoch");
            check_cuda(cudaMemcpyAsync(view.pin_epoch, ghost_pins.data(), ghost_pins.size() * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, stream), "seed ghost pins");
            std::vector<int32_t> wrap_sb(TOPK);
            for (uint32_t i = 0; i < TOPK; ++i) wrap_sb[i] = static_cast<int32_t>((10000u + i) * 4u);
            d_sb.upload(wrap_sb, stream);
            check_cuda(cudaGraphLaunch(exec, stream), "epoch wraparound graph replay");
            check_cuda(cudaStreamSynchronize(stream), "sync epoch wraparound");
            uint32_t wrapped_ep = 0u;
            check_cuda(cudaMemcpy(&wrapped_ep, view.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "read wrapped epoch");
            require(wrapped_ep == 1u, "epoch must wrap from UINT32_MAX to 1");
            auto [v2g_w, _hw] = verify_bijection("post-epoch-wraparound");
            for (int32_t p : wrap_sb) {
                int32_t vs = pool_to_virt_sub(p);
                require(v2g_w[vs] >= 0, "ghost pins blocked eviction after epoch wraparound");
            }
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // 5. Multi-layer + MTP CoW copy_blocks & Strata offload/reload via SHARED PRODUCTION HELPERS + real attention + failure path (I4)
    {
        constexpr uint32_t SUB_VIRT = 128u, SUB_HOT = 32u;
        const uint32_t kv_page = static_cast<uint32_t>(qwen4_kv::kv_layer_bytes(1u, NKV, BLOCK_SIZE, HEAD_DIM, true));
        tiered_cache::TieredKvLayer l0, l1, l_mtp;
        l0.init(SUB_VIRT, SUB_HOT, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        l1.init(SUB_VIRT, SUB_HOT, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        l_mtp.init(SUB_VIRT, SUB_HOT, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        tiered_cache::TieredKvLayer* ml_layers[3] = {&l0, &l1, &l_mtp};

        std::vector<tiered_cache::TieredKvLayerView> ml_views = {l0.view(), l1.view(), l_mtp.view()};
        tiered_cache::TieredKvInvalidator ml_inv;
        ml_inv.init(ml_views);

        state_io::StrataKvPool ml_pool;
        ml_pool.init_geometry({
            {l0.host_k_dev, kv_page}, {l1.host_k_dev, kv_page}, {l_mtp.host_k_dev, kv_page},
            {l0.host_v_dev, kv_page}, {l1.host_v_dev, kv_page}, {l_mtp.host_v_dev, kv_page},
        }, SUB_VIRT, BLOCK_SIZE);
        ml_pool.configure_host_tokens(64u * BLOCK_SIZE);

        const uint32_t src_blk = 7u;
        const uint32_t dst_blk = 19u;
        auto write_block_bias = [&](tiered_cache::TieredKvLayer& ly, uint32_t blk, float v_bias) {
            std::vector<fp16> qg_b(BLOCK_SIZE * NH * 2 * HEAD_DIM, __float2half(0.0f));
            std::vector<fp16> kr_b(BLOCK_SIZE * NKV * HEAD_DIM, __float2half(0.25f));
            std::vector<fp16> vr_b(BLOCK_SIZE * NKV * HEAD_DIM, __float2half(v_bias));
            std::vector<fp16> c_b(BLOCK_SIZE * 32, __float2half(1.0f)), s_b(BLOCK_SIZE * 32, __float2half(0.0f));
            std::vector<uint32_t> p_b(BLOCK_SIZE);
            std::vector<int32_t> sl_b(BLOCK_SIZE);
            for (uint32_t i = 0; i < BLOCK_SIZE; ++i) { p_b[i] = i; sl_b[i] = static_cast<int32_t>(blk * BLOCK_SIZE + i); }
            DevBuf d_qgb, d_krb, d_vrb, d_qob, d_gob, d_nwb, d_cb, d_sb2, d_pb, d_slb;
            d_qgb.upload(qg_b, stream); d_krb.upload(kr_b, stream); d_vrb.upload(vr_b, stream);
            d_nwb.upload(norm_w, stream); d_cb.upload(c_b, stream); d_sb2.upload(s_b, stream);
            d_pb.upload(p_b, stream); d_slb.upload(sl_b, stream);
            d_qob.alloc(BLOCK_SIZE * NH * HEAD_DIM * sizeof(fp16));
            d_gob.alloc(BLOCK_SIZE * NH * HEAD_DIM * sizeof(fp16));
            auto v = ly.view();
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(BLOCK_SIZE, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qgb.as<fp16>(), d_krb.as<fp16>(), d_vrb.as<fp16>(),
                d_qob.as<fp16>(), d_gob.as<fp16>(),
                d_nwb.as<fp16>(), d_nwb.as<fp16>(),
                d_cb.as<fp16>(), d_sb2.as<fp16>(),
                d_pb.as<uint32_t>(), d_slb.as<int32_t>(),
                v.gpu_k, v.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                v.host_k, v.host_v, v.virt_to_gpu, SLOT_TOKENS);
        };
        auto eval_block_mean = [&](tiered_cache::TieredKvLayer& ly, uint32_t blk) -> float {
            DevBuf d_b1, d_c1;
            d_b1.upload(std::vector<int32_t>{static_cast<int32_t>(blk)}, stream);
            d_c1.upload(std::vector<uint32_t>{BLOCK_SIZE}, stream);
            auto v = ly.view();
            qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, true, true, 4><<<dim3(1, NH / 8, 4), 256, 0, stream>>>(
                d_q.as<fp16>(), v.gpu_k, v.gpu_v,
                d_qs.as<uint32_t>(), d_c1.as<uint32_t>(), d_b1.as<int32_t>(),
                nullptr, nullptr, d_out.as<fp16>(), d_partials.as<Partial256>(),
                1, NH, NKV, BLOCK_SIZE, 1, CR, TOPK,
                v.host_k, v.host_v, v.virt_to_gpu, SLOT_TOKENS);
            qwen4_kv::merge_d256_kernel<false, true><<<dim3(NH, 1), 256, 0, stream>>>(
                d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_c1.as<uint32_t>(),
                nullptr, d_out.as<fp16>(), 1, 4);
            check_cuda(cudaStreamSynchronize(stream), "sync ml eval attn");
            auto h = d_out.download<fp16>(NH * HEAD_DIM, stream);
            double sum = 0.0;
            for (fp16 x : h) sum += __half2float(x);
            return static_cast<float>(sum / static_cast<double>(h.size()));
        };
        auto read_v2g_sub = [&](tiered_cache::TieredKvLayer& ly, uint32_t blk, uint32_t sub) -> int32_t {
            int32_t g = -2;
            check_cuda(cudaMemcpy(&g, ly.virt_to_gpu + (blk * SUB_PER_BLOCK + sub), sizeof(int32_t), cudaMemcpyDeviceToHost), "read v2g");
            return g;
        };

        // Write +8.0 to src_blk and -8.0 to dst_blk across L0, L1, and MTP; promote ALL 4 sub-slots of dst_blk!
        DevBuf d_dst_bt, d_dst_ctx;
        d_dst_bt.upload(std::vector<int32_t>{static_cast<int32_t>(dst_blk)}, stream);
        d_dst_ctx.upload(std::vector<uint32_t>{BLOCK_SIZE}, stream);
        for (int li = 0; li < 3; ++li) {
            write_block_bias(*ml_layers[li], src_blk, +8.0f + li);
            write_block_bias(*ml_layers[li], dst_blk, -8.0f - li);
            tiered_cache::launch_promote_kv(
                stream, ml_layers[li]->view(), promote_scratch,
                d_qs.as<uint32_t>(), d_dst_ctx.as<uint32_t>(), d_dst_bt.as<int32_t>(),
                nullptr, nullptr, 1, 1, 1, NKV, BLOCK_SIZE, CR, TOPK, false);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync ml pre-CoW");
        for (int li = 0; li < 3; ++li) {
            for (uint32_t sub = 0; sub < SUB_PER_BLOCK; ++sub) {
                require(read_v2g_sub(*ml_layers[li], dst_blk, sub) >= 0,
                        "all 4 sub-slots of dst_blk must be GPU-hot on all 3 layers before CoW");
            }
            require(eval_block_mean(*ml_layers[li], dst_blk) < -7.0f, "pre-CoW dst_blk attention must read -8");
        }

        // Failure-path consistency tests (I4 + P2-c):
        //   (a) out-of-range src_blk fails before invalidating/copying;
        //   (b) valid src_blk/dst_blk with invalidator submission failure throws BEFORE kv_pool.copy_blocks
        //       runs, leaving Host backing bit-for-bit identical and GPU hot sub-slots intact!
        {
            const uint32_t bad_src = SUB_VIRT + 3u;
            bool threw_oob = false;
            try {
                tiered_cache::tiered_cow_copy_blocks(stream, ml_pool, ml_inv, SUB_VIRT, &bad_src, &dst_blk, 1);
            } catch (const std::exception&) {
                threw_oob = true;
            }
            require(threw_oob, "tiered_cow_copy_blocks must reject out-of-range src");

            struct FailingInvalidator {
                bool active() const { return true; }
                void invalidate_async(cudaStream_t, const uint32_t*, size_t) {
                    throw std::runtime_error("injected invalidator submission failure");
                }
            };
            FailingInvalidator fail_inv;
            std::vector<std::vector<uint8_t>> snap_k(3, std::vector<uint8_t>(kv_page));
            std::vector<std::vector<uint8_t>> snap_v(3, std::vector<uint8_t>(kv_page));
            int32_t pre_slots[3][SUB_PER_BLOCK] = {};
            for (int li = 0; li < 3; ++li) {
                std::memcpy(snap_k[li].data(),
                            static_cast<const uint8_t*>(ml_layers[li]->host_k_ptr) + static_cast<size_t>(dst_blk) * kv_page,
                            kv_page);
                std::memcpy(snap_v[li].data(),
                            static_cast<const uint8_t*>(ml_layers[li]->host_v_ptr) + static_cast<size_t>(dst_blk) * kv_page,
                            kv_page);
                for (uint32_t sub = 0; sub < SUB_PER_BLOCK; ++sub) {
                    pre_slots[li][sub] = read_v2g_sub(*ml_layers[li], dst_blk, sub);
                }
            }

            bool threw_inv = false;
            try {
                tiered_cache::tiered_cow_copy_blocks(stream, ml_pool, fail_inv, SUB_VIRT, &src_blk, &dst_blk, 1);
            } catch (const std::exception& e) {
                threw_inv = std::string(e.what()).find("injected invalidator") != std::string::npos;
            }
            require(threw_inv, "tiered_cow_copy_blocks must propagate invalidator failure for valid indices");
            check_cuda(cudaStreamSynchronize(stream), "sync after injected CoW invalidator failure");
            for (int li = 0; li < 3; ++li) {
                require(std::memcmp(snap_k[li].data(),
                                    static_cast<const uint8_t*>(ml_layers[li]->host_k_ptr) + static_cast<size_t>(dst_blk) * kv_page,
                                    kv_page) == 0,
                        "Host K at dst_blk must be untouched when invalidator fails before CoW copy");
                require(std::memcmp(snap_v[li].data(),
                                    static_cast<const uint8_t*>(ml_layers[li]->host_v_ptr) + static_cast<size_t>(dst_blk) * kv_page,
                                    kv_page) == 0,
                        "Host V at dst_blk must be untouched when invalidator fails before CoW copy");
                for (uint32_t sub = 0; sub < SUB_PER_BLOCK; ++sub) {
                    require(read_v2g_sub(*ml_layers[li], dst_blk, sub) == pre_slots[li][sub],
                            "GPU hot sub-slot mapping must stay intact when invalidator fails");
                }
                require(eval_block_mean(*ml_layers[li], dst_blk) < -7.0f,
                        "dst_blk attention must remain consistent after invalidator failure");
            }
        }

        // Production CoW copy (L0 + L1 + MTP): invalidates ALL 4 hot sub-slots FIRST, then copies Host planes.
        tiered_cache::tiered_cow_copy_blocks(stream, ml_pool, ml_inv, SUB_VIRT, &src_blk, &dst_blk, 1);
        check_cuda(cudaStreamSynchronize(stream), "sync ml CoW");
        for (int li = 0; li < 3; ++li) {
            for (uint32_t sub = 0; sub < SUB_PER_BLOCK; ++sub) {
                require(read_v2g_sub(*ml_layers[li], dst_blk, sub) == -1,
                        "production CoW must invalidate ALL 4 sub-slots of dst_blk across all layers+MTP");
            }
            float m = eval_block_mean(*ml_layers[li], dst_blk);
            require(m > 7.0f + li && m < 9.0f + li, "post-CoW attention must read new +8 data, got " + std::to_string(m));
        }

        // Production Strata offload src_blk -> overwrite dst_blk to -8 & promote -> reload via tiered_strata_load_async!
        uint32_t host_slot = 0u;
        uint64_t gen = 0ULL;
        uint64_t off_op = ml_pool.offload_async(stream, &src_blk, &host_slot, 1, &gen);
        require(ml_pool.sync_transfer(off_op), "ml Strata offload failed");
        for (int li = 0; li < 3; ++li) {
            write_block_bias(*ml_layers[li], dst_blk, -8.0f - li);
            tiered_cache::launch_promote_kv(
                stream, ml_layers[li]->view(), promote_scratch,
                d_qs.as<uint32_t>(), d_dst_ctx.as<uint32_t>(), d_dst_bt.as<int32_t>(),
                nullptr, nullptr, 1, 1, 1, NKV, BLOCK_SIZE, CR, TOPK, false);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync ml pre-reload");
        // Failure-path: bad dst_blk must fail before invalidating/loading.
        {
            uint32_t bad_dst = SUB_VIRT + 1u;
            bool threw = false;
            try {
                (void)tiered_cache::tiered_strata_load_async(stream, ml_pool, ml_inv, SUB_VIRT, &host_slot, &gen, &bad_dst, 1);
            } catch (const std::exception&) {
                threw = true;
            }
            require(threw, "tiered_strata_load_async must reject out-of-range dst");
        }
        uint64_t load_op = tiered_cache::tiered_strata_load_async(
            stream, ml_pool, ml_inv, SUB_VIRT, &host_slot, &gen, &dst_blk, 1);
        require(ml_pool.sync_transfer(load_op), "ml Strata reload checksum failed");
        check_cuda(cudaStreamSynchronize(stream), "sync ml post-reload");
        for (int li = 0; li < 3; ++li) {
            for (uint32_t sub = 0; sub < SUB_PER_BLOCK; ++sub) {
                require(read_v2g_sub(*ml_layers[li], dst_blk, sub) == -1,
                        "production reload must invalidate ALL 4 sub-slots of dst_blk across all layers+MTP");
            }
            float m = eval_block_mean(*ml_layers[li], dst_blk);
            require(m > 7.0f + li && m < 9.0f + li, "post-reload attention must read restored +8 data, got " + std::to_string(m));
        }
    }

    // 5b. Over-capacity single-step pin: 1,024 GPU hot sub-slots (256 blocks x 4), 1,500 distinct virtual sub-slots (I5-a)
    {
        constexpr uint32_t OV_VIRT_BLKS = 512u, OV_HOT_BLKS = 256u, OV_TOPK = 375u;
        constexpr uint32_t OV_VIRT_SLOTS = OV_VIRT_BLKS * SUB_PER_BLOCK; // 2,048
        constexpr uint32_t OV_HOT_SLOTS = OV_HOT_BLKS * SUB_PER_BLOCK;   // 1,024
        tiered_cache::TieredKvLayer ov_layer;
        ov_layer.init(OV_VIRT_BLKS, OV_HOT_BLKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        auto ov_view = ov_layer.view();

        // Populate 1,500 distinct sub-slots (6,000 tokens = blocks 0..374 completely filled) plus 4 tail tokens.
        const int NW = 1500 * 4 + 4;
        std::vector<fp16> qg_o(static_cast<size_t>(NW) * NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr_o(static_cast<size_t>(NW) * NKV * HEAD_DIM);
        std::vector<fp16> vr_o(static_cast<size_t>(NW) * NKV * HEAD_DIM);
        for (auto& x : kr_o) x = __float2half(dist(rng));
        for (auto& x : vr_o) x = __float2half(dist(rng));
        std::vector<uint32_t> pos_o(NW);
        std::vector<int32_t> sl_o(NW);
        for (int i = 0; i < NW; ++i) {
            pos_o[i] = static_cast<uint32_t>(i & 63);
            sl_o[i] = i;
        }
        std::vector<fp16> c_o, s_o;
        build_rope_tables(64, 64, 10000000.0f, c_o, s_o);
        {
            DevBuf d_qgo, d_kro, d_vro, d_qoo, d_goo, d_nwo, d_co, d_so, d_po, d_slo;
            d_qgo.upload(qg_o, stream); d_kro.upload(kr_o, stream); d_vro.upload(vr_o, stream);
            d_nwo.upload(norm_w, stream); d_co.upload(c_o, stream); d_so.upload(s_o, stream);
            d_po.upload(pos_o, stream); d_slo.upload(sl_o, stream);
            d_qoo.alloc(static_cast<size_t>(NW) * NH * HEAD_DIM * sizeof(fp16));
            d_goo.alloc(static_cast<size_t>(NW) * NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(NW, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qgo.as<fp16>(), d_kro.as<fp16>(), d_vro.as<fp16>(),
                d_qoo.as<fp16>(), d_goo.as<fp16>(),
                d_nwo.as<fp16>(), d_nwo.as<fp16>(),
                d_co.as<fp16>(), d_so.as<fp16>(),
                d_po.as<uint32_t>(), d_slo.as<int32_t>(),
                ov_view.gpu_k, ov_view.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                ov_view.host_k, ov_view.host_v, ov_view.virt_to_gpu, SLOT_TOKENS);
        }

        // T=4 queries each selecting 375 disjoint pools (4 * 375 = 1,500 unique virtual sub-slots > 1,024 hot slots!).
        std::vector<int32_t> ov_bt(OV_VIRT_BLKS);
        std::iota(ov_bt.begin(), ov_bt.end(), 0);
        std::vector<int32_t> ov_sb(4 * OV_TOPK);
        for (uint32_t t = 0; t < 4; ++t) {
            for (uint32_t i = 0; i < OV_TOPK; ++i) {
                ov_sb[t * OV_TOPK + i] = static_cast<int32_t>(t * OV_TOPK + i);
            }
        }
        std::vector<int32_t> ov_sc(4, static_cast<int32_t>(OV_TOPK));
        std::vector<fp16> ov_q(4 * NH * HEAD_DIM);
        for (auto& x : ov_q) x = __float2half(dist(rng));

        DevBuf d_ov_q, d_ov_qs, d_ov_ctx, d_ov_bt, d_ov_sb, d_ov_sc, d_ov_out;
        d_ov_q.upload(ov_q, stream);
        d_ov_qs.upload(std::vector<uint32_t>{0u, 4u}, stream);
        d_ov_ctx.upload(std::vector<uint32_t>{static_cast<uint32_t>(NW)}, stream);
        d_ov_bt.upload(ov_bt, stream);
        d_ov_sb.upload(ov_sb, stream);
        d_ov_sc.upload(ov_sc, stream);
        d_ov_out.alloc(4 * NH * HEAD_DIM * sizeof(fp16));

        tiered_cache::launch_promote_kv(
            stream, ov_view, promote_scratch,
            d_ov_qs.as<uint32_t>(), d_ov_ctx.as<uint32_t>(), d_ov_bt.as<int32_t>(),
            d_ov_sb.as<int32_t>(), d_ov_sc.as<int32_t>(),
            4, 1, static_cast<int>(OV_VIRT_BLKS), NKV, BLOCK_SIZE, CR, OV_TOPK, true);
        check_cuda(cudaStreamSynchronize(stream), "sync over-cap promote");

        std::vector<int32_t> ov_v2g(OV_VIRT_SLOTS), ov_g2v(OV_HOT_SLOTS);
        std::vector<uint32_t> ov_pin(OV_HOT_SLOTS);
        uint32_t ov_ep = 0u;
        check_cuda(cudaMemcpy(ov_v2g.data(), ov_view.virt_to_gpu, OV_VIRT_SLOTS * sizeof(int32_t), cudaMemcpyDeviceToHost), "ov v2g");
        check_cuda(cudaMemcpy(ov_g2v.data(), ov_view.gpu_to_virt, OV_HOT_SLOTS * sizeof(int32_t), cudaMemcpyDeviceToHost), "ov g2v");
        check_cuda(cudaMemcpy(ov_pin.data(), ov_view.pin_epoch, OV_HOT_SLOTS * sizeof(uint32_t), cudaMemcpyDeviceToHost), "ov pin");
        check_cuda(cudaMemcpy(&ov_ep, ov_view.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "ov ep");
        for (uint32_t g = 0; g < OV_HOT_SLOTS; ++g) {
            require(ov_g2v[g] >= 0 && ov_v2g[ov_g2v[g]] == static_cast<int32_t>(g), "ov sub-slot bijection broken");
            require(ov_pin[g] == ov_ep, "every claimed sub-slot in over-capacity step must stay pinned");
        }
        int cold_cnt = 0;
        for (int s = 0; s < 1500; ++s) {
            if (ov_v2g[s] == -1) ++cold_cnt;
        }
        require(cold_cnt >= 476, "remaining excess sub-slots must fall back to host mapped reads");

        // Run tiered GQA8 attention across all 4 queries (1024 GPU hot + 476 Host fallback!) and verify exactness!
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, true, 4><<<dim3(4, NH / 8, 1), 256, 0, stream>>>(
            d_ov_q.as<fp16>(), ov_view.gpu_k, ov_view.gpu_v,
            d_ov_qs.as<uint32_t>(), d_ov_ctx.as<uint32_t>(), d_ov_bt.as<int32_t>(),
            d_ov_sb.as<int32_t>(), d_ov_sc.as<int32_t>(),
            d_ov_out.as<fp16>(), nullptr,
            1, NH, NKV, BLOCK_SIZE, OV_VIRT_BLKS, CR, OV_TOPK,
            ov_view.host_k, ov_view.host_v, ov_view.virt_to_gpu, SLOT_TOKENS);
        check_cuda(cudaStreamSynchronize(stream), "sync over-cap attn");
        const auto* ov_hk = static_cast<const QuantTileD256*>(ov_layer.host_k_ptr);
        const auto* ov_hv = static_cast<const QuantTileD256*>(ov_layer.host_v_ptr);
        auto got_ov = d_ov_out.download<fp16>(4 * NH * HEAD_DIM, stream);
        auto ref_ov = ref_attention(ov_q, ov_hk, ov_hv, {0u, 4u}, {static_cast<uint32_t>(NW)}, ov_bt,
                                    &ov_sb, &ov_sc, NH, NKV, BLOCK_SIZE, OV_VIRT_BLKS, CR, OV_TOPK, SLOT_TOKENS);
        float err_ov = compare_fp16_to_ref(got_ov, ref_ov);
        require(err_ov < 2e-3f, "over-capacity 1500-subslot/1024-hot attention max_err=" + std::to_string(err_ov));
    }

    // 5c. Multi-sequence shared prefix + distinct tails concurrent promote & attention (I5-b + P2-a)
    {
        constexpr uint32_t MS_MAX_BLKS = 600u;
        std::vector<int32_t> ms_bt(2 * MS_MAX_BLKS, 0);
        for (uint32_t b = 0; b < 512u; ++b) {
            int32_t shared_vb = bt[b];
            ms_bt[b] = shared_vb;
            ms_bt[MS_MAX_BLKS + b] = shared_vb;
        }
        // Distinct tail blocks for seq 0 and seq 1 with explicitly written opposite-sign non-zero V (+1.5 vs -1.5)
        // and strongly aligned K so tail tokens dominate softmax and any block-table mixup fails immediately!
        const int32_t tail0_vb = bt[NUM_VIRT_BLOCKS - 3u];
        const int32_t tail1_vb = bt[NUM_VIRT_BLOCKS - 4u];
        ms_bt[512] = tail0_vb;
        ms_bt[MS_MAX_BLKS + 512] = tail1_vb;
        {
            std::vector<fp16> qg_t(6 * NH * 2 * HEAD_DIM, __float2half(0.0f));
            std::vector<fp16> kr_t(6 * NKV * HEAD_DIM, __float2half(2.5f));
            std::vector<fp16> vr_t(6 * NKV * HEAD_DIM);
            for (int i = 0; i < 3; ++i) {
                for (size_t j = 0; j < NKV * HEAD_DIM; ++j) vr_t[static_cast<size_t>(i) * NKV * HEAD_DIM + j] = __float2half(+1.5f);
            }
            for (int i = 3; i < 6; ++i) {
                for (size_t j = 0; j < NKV * HEAD_DIM; ++j) vr_t[static_cast<size_t>(i) * NKV * HEAD_DIM + j] = __float2half(-1.5f);
            }
            std::vector<fp16> c_t(32, __float2half(1.0f)), s_t(32, __float2half(0.0f));
            std::vector<uint32_t> p_t(6, 0u);
            std::vector<int32_t> sl_t = {
                tail0_vb * static_cast<int32_t>(BLOCK_SIZE) + 0,
                tail0_vb * static_cast<int32_t>(BLOCK_SIZE) + 1,
                tail0_vb * static_cast<int32_t>(BLOCK_SIZE) + 2,
                tail1_vb * static_cast<int32_t>(BLOCK_SIZE) + 0,
                tail1_vb * static_cast<int32_t>(BLOCK_SIZE) + 1,
                tail1_vb * static_cast<int32_t>(BLOCK_SIZE) + 2,
            };
            DevBuf d_qgt, d_krt, d_vrt, d_qot, d_got, d_nwt, d_ct, d_st, d_pt, d_slt;
            d_qgt.upload(qg_t, stream); d_krt.upload(kr_t, stream); d_vrt.upload(vr_t, stream);
            d_nwt.upload(norm_w, stream); d_ct.upload(c_t, stream); d_st.upload(s_t, stream);
            d_pt.upload(p_t, stream); d_slt.upload(sl_t, stream);
            d_qot.alloc(6 * NH * HEAD_DIM * sizeof(fp16));
            d_got.alloc(6 * NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(6, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qgt.as<fp16>(), d_krt.as<fp16>(), d_vrt.as<fp16>(),
                d_qot.as<fp16>(), d_got.as<fp16>(),
                d_nwt.as<fp16>(), d_nwt.as<fp16>(),
                d_ct.as<fp16>(), d_st.as<fp16>(),
                d_pt.as<uint32_t>(), d_slt.as<int32_t>(),
                view.gpu_k, view.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
            check_cuda(cudaStreamSynchronize(stream), "sync multi-seq distinct tail writes");
        }
        std::vector<uint32_t> ms_qs = {0u, 1u, 2u};
        std::vector<uint32_t> ms_ctx = {512u * BLOCK_SIZE + 3u, 512u * BLOCK_SIZE + 2u};
        std::vector<int32_t> ms_sb(2 * TOPK);
        for (uint32_t i = 0; i < TOPK; ++i) {
            ms_sb[i] = static_cast<int32_t>(i * 4u);            // shared prefix pools
            ms_sb[TOPK + i] = static_cast<int32_t>(i * 4u);     // same shared prefix pools!
        }
        std::vector<int32_t> ms_sc = {static_cast<int32_t>(TOPK), static_cast<int32_t>(TOPK)};
        // Use positive query aligned with tail K (+2.5) so both sequences attend strongly to their distinct tails!
        std::vector<fp16> ms_q(2 * NH * HEAD_DIM, __float2half(1.0f));

        DevBuf d_ms_q, d_ms_qs, d_ms_ctx, d_ms_bt, d_ms_sb, d_ms_sc, d_ms_out, d_ms_part;
        d_ms_q.upload(ms_q, stream);
        d_ms_qs.upload(ms_qs, stream);
        d_ms_ctx.upload(ms_ctx, stream);
        d_ms_bt.upload(ms_bt, stream);
        d_ms_sb.upload(ms_sb, stream);
        d_ms_sc.upload(ms_sc, stream);
        d_ms_out.alloc(2 * NH * HEAD_DIM * sizeof(fp16));
        d_ms_part.alloc(2 * NH * 32 * sizeof(Partial256));

        tiered_cache::launch_promote_kv(
            stream, view, promote_scratch,
            d_ms_qs.as<uint32_t>(), d_ms_ctx.as<uint32_t>(), d_ms_bt.as<int32_t>(),
            d_ms_sb.as<int32_t>(), d_ms_sc.as<int32_t>(),
            2, 2, static_cast<int>(MS_MAX_BLKS), NKV, BLOCK_SIZE, CR, TOPK, true);
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, 4><<<dim3(2, NH / 8, 32), 256, 0, stream>>>(
            d_ms_q.as<fp16>(), view.gpu_k, view.gpu_v,
            d_ms_qs.as<uint32_t>(), d_ms_ctx.as<uint32_t>(), d_ms_bt.as<int32_t>(),
            d_ms_sb.as<int32_t>(), d_ms_sc.as<int32_t>(),
            d_ms_out.as<fp16>(), d_ms_part.as<Partial256>(),
            2, NH, NKV, BLOCK_SIZE, MS_MAX_BLKS, CR, TOPK,
            view.host_k, view.host_v, view.virt_to_gpu, SLOT_TOKENS);
        qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 2), 256, 0, stream>>>(
            d_ms_part.as<Partial256>(), d_ms_qs.as<uint32_t>(), d_ms_ctx.as<uint32_t>(),
            d_ms_sc.as<int32_t>(), d_ms_out.as<fp16>(), 2, 32);
        check_cuda(cudaStreamSynchronize(stream), "sync multi-seq shared prefix");
        auto [v2g_ms, _hms] = verify_bijection("post-multi-seq-shared-prefix");
        require(v2g_ms[ms_bt[512] << 2] >= 0 && v2g_ms[ms_bt[MS_MAX_BLKS + 512] << 2] >= 0,
                "both sequences' distinct tail sub-slots must be promoted");

        // Verify both sequences match exact CPU reference AND actually reflect their distinct opposite tails!
        auto got_ms = d_ms_out.download<fp16>(2 * NH * HEAD_DIM, stream);
        auto ref_ms = ref_attention(ms_q, host_k_tiles, host_v_tiles, ms_qs, ms_ctx, ms_bt, &ms_sb, &ms_sc,
                                    static_cast<int>(NH), static_cast<int>(NKV), static_cast<int>(BLOCK_SIZE),
                                    static_cast<int>(MS_MAX_BLKS), static_cast<int>(CR), static_cast<int>(TOPK),
                                    static_cast<int>(SLOT_TOKENS));
        float seq_means[2] = {0.0f, 0.0f};
        for (int s = 0; s < 2; ++s) {
            std::vector<fp16> got_s(got_ms.begin() + static_cast<size_t>(s) * NH * HEAD_DIM,
                                    got_ms.begin() + static_cast<size_t>(s + 1) * NH * HEAD_DIM);
            std::vector<float> ref_s(ref_ms.begin() + static_cast<size_t>(s) * NH * HEAD_DIM,
                                     ref_ms.begin() + static_cast<size_t>(s + 1) * NH * HEAD_DIM);
            float rel_s = 0.0f;
            float err_s = compare_fp16_to_ref(got_s, ref_s, &rel_s);
            require(err_s < 2e-3f && rel_s < 1e-3f,
                    "multi-seq shared prefix seq " + std::to_string(s) +
                    " err=" + std::to_string(err_s) + " rel=" + std::to_string(rel_s));
            double sum = 0.0;
            for (fp16 x : got_s) sum += __half2float(x);
            seq_means[s] = static_cast<float>(sum / static_cast<double>(got_s.size()));
        }
        require(seq_means[0] > +1.0f && seq_means[1] < -1.0f,
                "multi-seq distinct tails must separate seq0/seq1 outputs: mean0=" +
                std::to_string(seq_means[0]) + " mean1=" + std::to_string(seq_means[1]));
    }

    // 5d. Production 1M (262,144 pools) QSA scoring + Top-K via qwen4_kv::qsa_score_pools_d128_h4_kernel
    //     & qwen4_kv::qsa_chunk_tokens() across boundaries T={63, 64, 65, 129} with genuinely distinct adjacent rows (I5-d + P2-b)
    {
        require(qwen4_kv::qsa_chunk_tokens(true, NUM_POOLS) == 64, "tiered 1M qsa_chunk_tokens must be 64");
        require(qwen4_kv::qsa_chunk_tokens(false, NUM_POOLS) == 256, "non-tiered qsa_chunk_tokens must remain 256");
        const int QSA_CHUNK = qwen4_kv::qsa_chunk_tokens(true, NUM_POOLS);
        constexpr int IDX_H = 4, IDX_DK = 128;

        // Plant 1,024 distinct pools across all 4 windows (0..262,143, including 262,143).
        // Each planted pool i has a unique spike at dim (i & 127) with distinct amplitude so
        // row-dependent dimension masks produce strictly different Top-512 sets across adjacent rows!
        std::vector<uint8_t> h_k_data(static_cast<size_t>(NUM_POOLS) * IDX_DK, 0);
        std::vector<fp16> h_k_scales(static_cast<size_t>(NUM_POOLS), __float2half_rn(0.0f));
        const uint8_t fp8_max = static_cast<uint8_t>(__nv_cvt_float_to_fp8(448.0f, __NV_SATFINITE, __NV_E4M3));
        std::vector<int> planted_pools(1024);
        for (int i = 0; i < 1024; ++i) {
            int p = (i * 251) % static_cast<int>(NUM_POOLS);
            if (i == 1023) p = static_cast<int>(NUM_POOLS - 1u);
            planted_pools[i] = p;
            int phys_blk = bt[p >> 2];
            size_t pool_slot = static_cast<size_t>(phys_blk) * 4 + (p & 3);
            float amp = 1.0f + 0.25f * static_cast<float>(i >> 7);
            h_k_scales[pool_slot] = __float2half_rn(amp / 448.0f);
            h_k_data[pool_slot * IDX_DK + (i & 127)] = fp8_max;
        }
        check_cuda(cudaMemcpyAsync(qsa_store.data, h_k_data.data(), qsa_store.data_bytes,
                                   cudaMemcpyHostToDevice, stream), "upload 1M qsa int8 data");
        check_cuda(cudaMemcpyAsync(qsa_store.scales, h_k_scales.data(), qsa_store.scales_bytes,
                                   cudaMemcpyHostToDevice, stream), "upload 1M qsa scales");
        DevBuf d_score_scratch;
        d_score_scratch.alloc(static_cast<size_t>(QSA_CHUNK) * NUM_POOLS * sizeof(uint32_t)); // 64 MiB

        for (int T_case : {63, 65, 129}) {
            std::vector<fp16> h_qsa_q(static_cast<size_t>(T_case) * IDX_H * IDX_DK, __float2half(0.0f));
            for (int t = 0; t < T_case; ++t) {
                for (int h = 0; h < IDX_H; ++h) {
                    for (int d = 0; d < IDX_DK; ++d) {
                        // Row-specific rotating 64-dim active window + head-specific slope -> distinct Top-512 per row!
                        int rot = (d - t * 13) & 127;
                        float v = (rot < 64) ? (4.0f + 0.125f * static_cast<float>((rot + h) & 7)) : 0.125f;
                        h_qsa_q[(static_cast<size_t>(t) * IDX_H + h) * IDX_DK + d] = __float2half(v);
                    }
                }
            }
            DevBuf d_qsa_q, d_qsa_qs, d_qsa_ctx, d_qsa_sb, d_qsa_sc;
            d_qsa_q.upload(h_qsa_q, stream);
            d_qsa_qs.upload(std::vector<uint32_t>{0u, static_cast<uint32_t>(T_case)}, stream);
            d_qsa_ctx.upload(std::vector<uint32_t>{MAX_SEQ}, stream);
            d_qsa_sb.alloc(static_cast<size_t>(T_case) * TOPK * sizeof(int32_t));
            d_qsa_sc.alloc(static_cast<size_t>(T_case) * sizeof(int32_t));

            for (int t0 = 0; t0 < T_case; t0 += QSA_CHUNK) {
                const int ct = std::min(QSA_CHUNK, T_case - t0);
                const int splits = std::min({512, (4096 + ct - 1) / ct, (static_cast<int>(NUM_POOLS) + 31) / 32});
                qwen4_kv::qsa_score_pools_d128_h4_kernel<<<dim3(splits, ct), 128, 0, stream>>>(
                    d_qsa_q.as<fp16>(), qsa_store.data, qsa_store.scales,
                    d_qsa_qs.as<uint32_t>(), d_qsa_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_score_scratch.as<uint32_t>(), t0, 1, static_cast<int>(NUM_VIRT_BLOCKS),
                    static_cast<int>(NUM_POOLS), BLOCK_SIZE, CR, TOPK);
                qwen4_kv::qsa_select_topk_kernel<<<ct, 256, 0, stream>>>(
                    d_qsa_qs.as<uint32_t>(), d_qsa_ctx.as<uint32_t>(),
                    d_score_scratch.as<uint32_t>(), d_qsa_sb.as<int32_t>(), d_qsa_sc.as<int32_t>(),
                    t0, 1, static_cast<int>(NUM_POOLS), CR, TOPK);
            }
            check_cuda(cudaStreamSynchronize(stream), "sync 1M production chunked QSA");
            auto got_sc = d_qsa_sc.download<int32_t>(T_case, stream);
            auto got_sb = d_qsa_sb.download<int32_t>(static_cast<size_t>(T_case) * TOPK, stream);
            for (int t = 0; t < T_case; ++t) {
                require(got_sc[t] == static_cast<int32_t>(TOPK), "1M QSA sel_count != 512");
            }
            // Assert adjacent rows across chunk=64 boundaries produce genuinely different Top-512 sets!
            auto rows_differ = [&](int a, int b) {
                return !std::equal(got_sb.begin() + static_cast<size_t>(a) * TOPK,
                                   got_sb.begin() + static_cast<size_t>(a + 1) * TOPK,
                                   got_sb.begin() + static_cast<size_t>(b) * TOPK);
            };
            if (T_case > 64) require(rows_differ(63, 64), "rows 63 and 64 across chunk=64 boundary must select distinct Top-512 sets");
            if (T_case > 128) require(rows_differ(127, 128), "rows 127 and 128 across chunk=64 boundary must select distinct Top-512 sets");

            // Verify exact Top-512 ordered list at every chunk boundary row against CPU FP32 reference.
            for (int check_t : {0, 62, 63, 64, 127, 128}) {
                if (check_t >= T_case) continue;
                const int attend_len = static_cast<int>(MAX_SEQ) - (T_case - 1 - check_t);
                const int nb_q = attend_len / static_cast<int>(CR);
                std::vector<uint32_t> cpu_scores(nb_q, 0u);
                constexpr float scale = 0.08838834764831845f;
                for (int p : planted_pools) {
                    if (p >= nb_q) continue;
                    int phys_blk = bt[p >> 2];
                    size_t pool_slot = static_cast<size_t>(phys_blk) * 4 + (p & 3);
                    const float k_scale = __half2float(h_k_scales[pool_slot]);
                    float tot = 0.0f;
                    for (int h = 0; h < IDX_H; ++h) {
                        float dot = 0.0f;
                        for (int d = 0; d < IDX_DK; ++d) {
                            const __half_raw hr = __nv_cvt_fp8_to_halfraw(
                                static_cast<__nv_fp8_storage_t>(h_k_data[pool_slot * IDX_DK + d]), __NV_E4M3);
                            dot += __half2float(h_qsa_q[(static_cast<size_t>(check_t) * IDX_H + h) * IDX_DK + d]) *
                                   __half2float(__half(hr));
                        }
                        tot += std::max(dot, 0.0f);
                    }
                    float sc = tot * (k_scale * scale);
                    uint32_t bits = 0u;
                    if (sc > 0.0f) std::memcpy(&bits, &sc, sizeof(uint32_t));
                    cpu_scores[p] = bits;
                }
                std::vector<uint32_t> ranked = cpu_scores;
                std::nth_element(ranked.begin(), ranked.begin() + TOPK - 1, ranked.end(), std::greater<uint32_t>());
                const uint32_t cutoff = ranked[TOPK - 1];
                std::vector<int32_t> expected;
                expected.reserve(TOPK);
                for (int p = 0; p < nb_q; ++p) if (cpu_scores[p] > cutoff) expected.push_back(p);
                for (int p = 0; p < nb_q && expected.size() < TOPK; ++p) if (cpu_scores[p] == cutoff) expected.push_back(p);
                require(std::equal(expected.begin(), expected.end(),
                                   got_sb.begin() + static_cast<size_t>(check_t) * TOPK),
                        "1M production QSA chunked Top-512 mismatch at T=" + std::to_string(T_case) +
                        " row=" + std::to_string(check_t));
            }
        }
    }

    cudaStreamDestroy(stream);
    std::printf(
        "[PASS] Test 6: 1M Sub-Block Tiered KV (slot_tokens=%u, %u virt / %u GPU hot sub-slots, 1L VRAM=%.1f MiB [KV+meta=%.1f MiB + QSA-fp8=%.1f MiB], Host=%.1f MiB)\n"
        "       Accuracy: GQA8(hot/mixed)=%.5f/%.5f, Generic=%.5f, TC-4win=%.5f, Graph(1048575->1048576)=%.5f/%.5f\n",
        SLOT_TOKENS, NUM_VIRT_SLOTS, GPU_HOT_SLOTS, vram_delta_mib, gpu_kv_mib, gpu_qsa_mib, host_mib,
        err_gqa8_hot, err_gqa8_mixed, err_generic, err_tc_4win, err_g1, err_g2);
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
        // Seq 2 (t=22..25): sel_counts stays 0 for all 4 tokens; t=25 has attend_len=2100 (no tail -> 0 output)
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

#if defined(__HIP_PLATFORM_AMD__)
    // Case C2: 128K sub-window (32768-pool) boundary + empty middle sub-window coverage.
    // Explicitly exercises 32767/32768 sub-pass merge into a 65536-pool logical window (AMD BMAP_WORDS=4096)
    // and a tile with pools in [0..32767] and [65536..65598] while [32768..65535] is completely empty.
    {
        std::mt19937 rng_c2(0x4332u);
        const int max_blks = 16400; // 262,400 logical tokens -> 65,600 pools
        std::vector<int32_t> bt(max_blks);
        for (int i = 0; i < max_blks; ++i) bt[i] = static_cast<int32_t>(rng_c2() % PHYS_BLOCKS);
        // Assign distinct physical pages to window boundaries so dropping w_base/sub_off cannot alias.
        bt[0] = 1;
        bt[32767 / 4] = 2;
        bt[32768 / 4] = 3;
        bt[32772 / 4] = 4;
        bt[65535 / 4] = 5;
        bt[65536 / 4] = 6;
        bt[65598 / 4] = 7;
        const std::vector<uint32_t> qs = {0, 8};
        const std::vector<uint32_t> ctx1 = {262399};
        const std::vector<uint32_t> ctx2 = {262400};
        const int T = 8;
        std::vector<int32_t> sb1(static_cast<size_t>(T) * TOPK, 0), sb2(static_cast<size_t>(T) * TOPK, 0);
        std::vector<int32_t> sc1(T, TOPK), sc2(T, TOPK);
        // Tile 0 (t=0..3): crosses 32767/32768 boundary across sub-windows [0..32767] and [32768..65535] (+ 65536 on replay 2).
        for (int t = 0; t < 4; ++t) {
            sb1[static_cast<size_t>(t) * TOPK + 0] = 0;
            sb1[static_cast<size_t>(t) * TOPK + 1] = 32767;
            sb1[static_cast<size_t>(t) * TOPK + 2] = 32768;
            sb2[static_cast<size_t>(t) * TOPK + 0] = 32766;
            sb2[static_cast<size_t>(t) * TOPK + 1] = 32767;
            sb2[static_cast<size_t>(t) * TOPK + 2] = 32768;
            for (int k = 3; k < 256; ++k) {
                int p = 8 + (k - 3) * 120 + t; // in [8..30371] (sub-window 0)
                sb1[static_cast<size_t>(t) * TOPK + k] = p;
                sb2[static_cast<size_t>(t) * TOPK + k] = p;
            }
            for (int k = 256; k < TOPK - 1; ++k) {
                int p = 32772 + (k - 256) * 120 + (t & 1); // in [32772..63253] (sub-window 1)
                sb1[static_cast<size_t>(t) * TOPK + k] = p;
                sb2[static_cast<size_t>(t) * TOPK + k] = p + 2;
            }
            sb1[static_cast<size_t>(t) * TOPK + (TOPK - 1)] = 65535;
            sb2[static_cast<size_t>(t) * TOPK + (TOPK - 1)] = 65536;
        }
        // Tile 1 (t=4..7): non-empty sub-window 0 [0..32767], EMPTY middle sub-window 1 [32768..65535], non-empty window 2 [65536..65598].
        for (int t = 4; t < 8; ++t) {
            sc1[t] = 48;
            sc2[t] = 49;
            for (int k = 0; k < 24; ++k) {
                sb1[static_cast<size_t>(t) * TOPK + k] = (k == 23) ? 32767 : (k * 4 + (t - 4));
                sb2[static_cast<size_t>(t) * TOPK + k] = (k == 23) ? 32767 : (k * 3 + (t - 4));
            }
            for (int k = 24; k < 48; ++k) {
                sb1[static_cast<size_t>(t) * TOPK + k] = 65536 + (k - 24) + (t - 4) * 4;
                sb2[static_cast<size_t>(t) * TOPK + k] = 65536 + (k - 24) + (t - 4) * 3;
            }
            sb2[static_cast<size_t>(t) * TOPK + 48] = 65598;
        }
        verify("sparse union 128K multi-window (32767/32768/empty-mid-win)",
               qs, ctx1, bt, max_blks, sb1, sc1, true, BLOCK, &ctx2, &sb2, &sc2);
    }
#endif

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

// ============================================================================
// Test 7: Phase 0 LayerTopologyDesc / KvPlaneSpec & Phase 2 64-bit Large-Pool Readiness
// ============================================================================
void test_phase0_and_phase2_geometry() {
    // 1. Qwen4 40-layer hybrid mask (full attention every 4th layer: 3, 7, ..., 39).
    uint64_t q4_mask = 0ULL;
    for (int l = 3; l < 40; l += 4) q4_mask |= (1ULL << l);
    const auto q4_topo = sparse_index::LayerTopologyDesc::from_mask(q4_mask, 40, 4u * 2048u * 4u);
    require(q4_topo.num_layers == 40 && q4_topo.num_kv_layers == 10, "Qwen4 topology counts");
    require(q4_topo.residual_bytes_per_token == 32768u, "Qwen4 residual bytes");
    for (int k = 0; k < 10; ++k) {
        require(q4_topo.layer_of_kv[k] == k * 4 + 3, "Qwen4 layer_of_kv");
        require(q4_topo.kv_layer_of[k * 4 + 3] == k, "Qwen4 kv_layer_of");
        require(q4_topo.prefetch_trigger_layer[k] == k * 4, "Qwen4 prefetch trigger start of GDN run");
    }
    for (int l = 0; l < 40; ++l) {
        if ((l & 3) != 3) require(q4_topo.kv_layer_of[l] == -1, "non-KV layer must map to -1");
    }

    // 2. Dense Transformer [1, 1, 1, 1]: each KV layer triggers at itself (no preceding non-KV run).
    const uint8_t dense_flags[4] = {1, 1, 1, 1};
    const auto dense_topo = sparse_index::LayerTopologyDesc::from_flags(dense_flags, 4, 4096u);
    require(dense_topo.num_kv_layers == 4, "dense num_kv_layers");
    for (int k = 0; k < 4; ++k) {
        require(dense_topo.prefetch_trigger_layer[k] == k, "dense trigger equals layer");
    }

    // 3. Asymmetric hybrid [1, 0, 0, 1, 0, 1] and empty-KV [0, 0, 0].
    const uint8_t asym_flags[6] = {1, 0, 0, 1, 0, 1};
    const auto asym_topo = sparse_index::LayerTopologyDesc::from_flags(asym_flags, 6, 8192u);
    require(asym_topo.num_kv_layers == 3, "asym num_kv_layers");
    require(asym_topo.prefetch_trigger_layer[0] == 0 &&
            asym_topo.prefetch_trigger_layer[1] == 1 &&
            asym_topo.prefetch_trigger_layer[2] == 4, "asym prefetch triggers");

    const uint8_t no_kv_flags[3] = {0, 0, 0};
    const auto no_kv_topo = sparse_index::LayerTopologyDesc::from_flags(no_kv_flags, 3, 2048u);
    require(no_kv_topo.num_kv_layers == 0, "no-KV topology");

    // 4. SparseIndexStore planes & 16-byte alignment + 64-bit 8M-token (524,288 blocks) geometry.
    sparse_index::SparseIndexStore tiny_store;
    tiny_store.alloc(64, 128);
    require((reinterpret_cast<uintptr_t>(tiny_store.data) & 15u) == 0u, "SparseIndexStore data must be 16B aligned");
    std::vector<sparse_index::KvPlaneSpec> specs;
    tiny_store.append_planes(specs, 4u);
    require(specs.size() == 2 && specs[0].page_bytes == 512u && specs[1].page_bytes == 8u &&
            specs[0].gpu_resident && specs[1].gpu_resident, "SparseIndexStore append_planes");

    constexpr uint32_t BLOCKS_8M = 524288u; // 8,388,608 tokens at block_size = 16
    const size_t kv_bytes_8m = qwen4_kv::kv_layer_bytes(BLOCKS_8M, 2u, 16u, 256u, true);
    require(kv_bytes_8m == static_cast<size_t>(BLOCKS_8M) * 2u * 16u * sizeof(QuantTileD256) &&
            kv_bytes_8m > static_cast<size_t>(INT32_MAX),
            "8M-token INT4 KV plane must exceed INT32_MAX without 32-bit overflow");
    require(qwen4_kv::qsa_chunk_tokens(true, 262144u) == 64, "1M tiered score chunk must stay 64");

    std::printf("[PASS] Test 7: Phase 0 LayerTopologyDesc/KvPlaneSpec & Phase 2 64-bit 8M-pool geometry\n");
}

// ============================================================================
// Test 8: Phase 1 8-bit SparseIndexStore Accuracy Gate & 3-Kernel Exact Parity
//   - Realistic RMSNorm(+1) + RoPE + 50x outlier channel weights vs exact FP16 ref
//   - Edge cases: zero pool, tiny subnormal pool, negative-dot pool
//   - Exact parity across all 3 kernels:
//       qsa_score_pools_d128_h4_mma_kernel == qsa_score_pools_d128_h4_kernel == qsa_select_blocks_kernel
//     on both single-seq, multi-seq BM=16 boundary tiles (sparse + dense fallback), and bit-exact dyadic inputs.
// ============================================================================
void test_sparse_index_int8_parity_and_accuracy() {
    constexpr int IDX_H = 4;
    constexpr int IDX_DK = 128;
    constexpr int ROTARY = 64;
    constexpr int BLOCK = 16;
    constexpr int CR = 4;
    constexpr int TOPK = 512;
    constexpr int NUM_POOLS = 4096;
    constexpr int NUM_BLOCKS = NUM_POOLS / (BLOCK / CR); // 1024
    constexpr int TOTAL_TOKS = NUM_POOLS * CR;           // 16384
    constexpr int HIST_LEN = 16;
    constexpr float EPS = 1e-6f;

    std::mt19937 rng(202607);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Realistic RMSNorm(+1) weights with 50x outlier channels to verify zero saturation/overflow!
    std::vector<fp16> k_norm(IDX_DK);
    for (int d = 0; d < IDX_DK; ++d) {
        float w = 0.15f * norm(rng);
        if (d == 7 || d == 73 || d == 119) w = 49.0f; // 1 + 49 = 50x channel outlier!
        k_norm[d] = __float2half(w);
    }

    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(TOTAL_TOKS, ROTARY, 10000000.0f, cos_h, sin_h);

    // Permuted block table across 1024 blocks.
    std::vector<int32_t> bt(NUM_BLOCKS);
    for (int i = 0; i < NUM_BLOCKS; ++i) bt[i] = (i * 257 + 13) & (NUM_BLOCKS - 1);

    // Populate raw idx_qk [TOTAL_TOKS, (IDX_H + 1) * IDX_DK], with edge cases in pools 0..2.
    const size_t qk_stride = static_cast<size_t>(IDX_H + 1) * IDX_DK;
    std::vector<fp16> h_idx_qk(static_cast<size_t>(TOTAL_TOKS) * qk_stride, __float2half(0.0f));
    for (int p = 0; p < NUM_POOLS; ++p) {
        for (int off = 0; off < CR; ++off) {
            const int t = p * CR + off;
            fp16* k_dst = h_idx_qk.data() + (static_cast<size_t>(t) * (IDX_H + 1) + IDX_H) * IDX_DK;
            for (int d = 0; d < IDX_DK; ++d) {
                float v = 0.0f;
                if (p == 0) {
                    v = 0.0f; // All-zero pool
                } else if (p == 1) {
                    v = 1e-4f * norm(rng); // Tiny subnormal-scale pool
                } else {
                    v = norm(rng);
                    if (d == (p & 127)) v += 4.0f; // structured semantic signal across pools
                }
                k_dst[d] = __float2half(v);
            }
        }
    }

    // Run GPU qsa_pool_update_kernel into 8-bit SparseIndexStore.
    sparse_index::SparseIndexStore store;
    store.alloc(NUM_POOLS, IDX_DK);
    DevBuf d_idx_qk, d_hist, d_kn, d_cos, d_sin, d_qs, d_ctx, d_bt, d_seq;
    d_idx_qk.upload(h_idx_qk);
    d_hist.alloc(static_cast<size_t>(HIST_LEN) * IDX_DK * sizeof(fp16));
    check_cuda(cudaMemset(d_hist.ptr, 0, d_hist.bytes), "zero hist");
    d_kn.upload(k_norm); d_cos.upload(cos_h); d_sin.upload(sin_h);
    d_qs.upload(std::vector<uint32_t>{0u, static_cast<uint32_t>(TOTAL_TOKS)});
    d_ctx.upload(std::vector<uint32_t>{static_cast<uint32_t>(TOTAL_TOKS)});
    d_bt.upload(bt);
    d_seq.upload(std::vector<int32_t>{0});

    qwen4_kv::qsa_pool_update_kernel<<<dim3(NUM_POOLS + 1, 1), IDX_DK>>>(
        d_idx_qk.as<fp16>(), d_hist.as<fp16>(),
        store.data, store.scales, nullptr,
        d_kn.as<fp16>(), d_cos.as<fp16>(), d_sin.as<fp16>(),
        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(), d_seq.as<int32_t>(),
        NUM_BLOCKS, BLOCK, CR, IDX_H, IDX_DK, ROTARY, HIST_LEN, EPS, 0, 0);
    check_cuda(cudaGetLastError(), "qsa_pool_update_kernel accuracy gate");
    check_cuda(cudaDeviceSynchronize(), "sync pool update");

    std::vector<uint8_t> h_k_data(static_cast<size_t>(NUM_POOLS) * IDX_DK);
    std::vector<fp16> h_k_scales(NUM_POOLS);
    check_cuda(cudaMemcpy(h_k_data.data(), store.data, store.data_bytes, cudaMemcpyDeviceToHost), "dl k_data");
    check_cuda(cudaMemcpy(h_k_scales.data(), store.scales, store.scales_bytes, cudaMemcpyDeviceToHost), "dl k_scales");

    // Verify pool 0 (all-zero) has exact 0 scale & data, and pool 1 (tiny non-zero) has strictly positive scale.
    {
        const size_t slot0 = static_cast<size_t>(bt[0]) * 4 + 0;
        const size_t slot1 = static_cast<size_t>(bt[0]) * 4 + 1;
        require(__half2float(h_k_scales[slot0]) == 0.0f, "zero pool must have exact 0 scale");
        for (int d = 0; d < IDX_DK; ++d) {
            require(h_k_data[slot0 * IDX_DK + d] == 0, "zero pool must have exact 0 int8 data");
        }
        require(__half2float(h_k_scales[slot1]) > 0.0f && std::isfinite(__half2float(h_k_scales[slot1])),
                "non-zero tiny pool must have strictly positive finite scale");
        for (int p = 0; p < NUM_POOLS; ++p) {
            float sc = __half2float(h_k_scales[p]);
            require(std::isfinite(sc) && sc >= 0.0f, "all pool scales must be finite non-negative");
        }
    }

    // Build exact FP16 reference pooled K on CPU (without int8 quantization).
    std::vector<fp16> ref_pooled_k(static_cast<size_t>(NUM_POOLS) * IDX_DK);
    const int half_r = ROTARY / 2;
    for (int p = 0; p < NUM_POOLS; ++p) {
        float kv[IDX_DK];
        double ss = 0.0;
        for (int d = 0; d < IDX_DK; ++d) {
            float m = 0.0f;
            for (int off = 0; off < CR; ++off) {
                const int t = p * CR + off;
                m += __half2float(h_idx_qk[(static_cast<size_t>(t) * (IDX_H + 1) + IDX_H) * IDX_DK + d]);
            }
            kv[d] = __half2float(__float2half(m / static_cast<float>(CR)));
            ss += static_cast<double>(kv[d]) * kv[d];
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / IDX_DK) + EPS);
        float normed[IDX_DK];
        for (int d = 0; d < IDX_DK; ++d) {
            normed[d] = kv[d] * inv_rms * (1.0f + __half2float(k_norm[d]));
        }
        const size_t slot = static_cast<size_t>(bt[p >> 2]) * 4 + (p & 3);
        const int rpos = p * CR;
        for (int d = 0; d < IDX_DK; ++d) {
            float out_k = normed[d];
            if (d < ROTARY) {
                int j = (d < half_r) ? d : (d - half_r);
                float c = __half2float(cos_h[static_cast<size_t>(rpos) * half_r + j]);
                float sn = __half2float(sin_h[static_cast<size_t>(rpos) * half_r + j]);
                float x0 = normed[j], x1 = normed[j + half_r];
                out_k = (d < half_r) ? (x0 * c - x1 * sn) : (x1 * c + x0 * sn);
            }
            ref_pooled_k[slot * IDX_DK + d] = __float2half(out_k);
        }
    }

    // Generate 22 queries so multi-seq boundary test (q22) stays in bounds while single-seq CPU ref checks T_Q = 16.
    constexpr int T_Q = 16;
    constexpr int H_Q_ROWS = 22;
    std::vector<fp16> h_q(static_cast<size_t>(H_Q_ROWS) * IDX_H * IDX_DK);
    for (int t = 0; t < H_Q_ROWS; ++t) {
        for (int h = 0; h < IDX_H; ++h) {
            for (int d = 0; d < IDX_DK; ++d) {
                float v = norm(rng);
                if (d == ((t * 5 + h * 17) & 127)) v += 3.0f;
                h_q[(static_cast<size_t>(t) * IDX_H + h) * IDX_DK + d] = __float2half(v);
            }
        }
    }

    // Helper: run all 3 kernels on arbitrary (query_starts, context_lens, block_tables) and verify exact parity!
    auto run_3kernel_parity = [&](
        const char* tag,
        const std::vector<fp16>& q_in,
        const sparse_index::SparseIndexView& idx_view,
        const std::vector<uint32_t>& qs,
        const std::vector<uint32_t>& ctx,
        const std::vector<int32_t>& btab,
        int max_blks_per_seq,
        int max_pools,
        bool require_bitwise,
        std::vector<uint32_t>* out_scores_mma = nullptr,
        std::vector<int32_t>* out_sb_mma = nullptr
    ) {
        const int T = static_cast<int>(qs.back());
        const int num_seqs = static_cast<int>(ctx.size());
        DevBuf dq, dqs, dctx, dbt;
        dq.upload(q_in); dqs.upload(qs); dctx.upload(ctx); dbt.upload(btab);

        DevBuf sc_mma, sc_hw, sc_gen;
        DevBuf sb_mma, sb_hw, sb_gen;
        DevBuf cnt_mma, cnt_hw, cnt_gen;
        const size_t score_elems = static_cast<size_t>(T) * max_pools;
        sc_mma.alloc(score_elems * sizeof(uint32_t));
        sc_hw.alloc(score_elems * sizeof(uint32_t));
        sc_gen.alloc(score_elems * sizeof(uint32_t));
        check_cuda(cudaMemset(sc_mma.ptr, 0, sc_mma.bytes), "zero sc_mma");
        check_cuda(cudaMemset(sc_hw.ptr, 0, sc_hw.bytes), "zero sc_hw");
        check_cuda(cudaMemset(sc_gen.ptr, 0, sc_gen.bytes), "zero sc_gen");

        sb_mma.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        sb_hw.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        sb_gen.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        cnt_mma.alloc(static_cast<size_t>(T) * sizeof(int32_t));
        cnt_hw.alloc(static_cast<size_t>(T) * sizeof(int32_t));
        cnt_gen.alloc(static_cast<size_t>(T) * sizeof(int32_t));

        // Kernel 1: Tensor Core MMA via QsaIndexedSelector (use_mma=true).
        sparse_index::QsaIndexedSelector::select(
            nullptr, dq.as<fp16>(), idx_view,
            dqs.as<uint32_t>(), dctx.as<uint32_t>(), dbt.as<int32_t>(),
            sc_mma.as<uint32_t>(), sb_mma.as<int32_t>(), cnt_mma.as<int32_t>(),
            T, num_seqs, max_blks_per_seq, max_pools, BLOCK, CR,
            IDX_H, IDX_DK, TOPK, T, true);

        // Kernel 2: Half-warp decode via QsaIndexedSelector (use_mma=false).
        sparse_index::QsaIndexedSelector::select(
            nullptr, dq.as<fp16>(), idx_view,
            dqs.as<uint32_t>(), dctx.as<uint32_t>(), dbt.as<int32_t>(),
            sc_hw.as<uint32_t>(), sb_hw.as<int32_t>(), cnt_hw.as<int32_t>(),
            T, num_seqs, max_blks_per_seq, max_pools, BLOCK, CR,
            IDX_H, IDX_DK, TOPK, T, false);

        // Kernel 3: Generic fallback qsa_select_blocks_kernel.
        sparse_index::qsa_select_blocks_kernel<<<T, 256>>>(
            dq.as<fp16>(), idx_view.data, idx_view.scales,
            dqs.as<uint32_t>(), dctx.as<uint32_t>(), dbt.as<int32_t>(),
            sc_gen.as<uint32_t>(), sb_gen.as<int32_t>(), cnt_gen.as<int32_t>(),
            0, num_seqs, max_blks_per_seq, max_pools, BLOCK, CR, IDX_H, IDX_DK, TOPK);
        check_cuda(cudaGetLastError(), "qsa_select_blocks_kernel parity");
        check_cuda(cudaDeviceSynchronize(), "sync 3-kernel parity");

        auto h_sc_mma = sc_mma.download<uint32_t>(score_elems);
        auto h_sc_hw = sc_hw.download<uint32_t>(score_elems);
        auto h_sc_gen = sc_gen.download<uint32_t>(score_elems);
        auto h_sb_mma = sb_mma.download<int32_t>(static_cast<size_t>(T) * TOPK);
        auto h_sb_hw = sb_hw.download<int32_t>(static_cast<size_t>(T) * TOPK);
        auto h_sb_gen = sb_gen.download<int32_t>(static_cast<size_t>(T) * TOPK);
        auto h_cnt_mma = cnt_mma.download<int32_t>(T);
        auto h_cnt_hw = cnt_hw.download<int32_t>(T);
        auto h_cnt_gen = cnt_gen.download<int32_t>(T);

        float max_score_diff_mma_hw = 0.0f;
        float max_score_diff_gen_hw = 0.0f;
        for (int t = 0; t < T; ++t) {
            require(h_cnt_mma[t] == h_cnt_hw[t] && h_cnt_gen[t] == h_cnt_hw[t],
                    std::string(tag) + ": sel_counts mismatch at t=" + std::to_string(t));
            int s = 0;
            while (s + 1 < num_seqs && static_cast<int>(qs[s + 1]) <= t) ++s;
            int attend_len = static_cast<int>(ctx[s]) - (static_cast<int>(qs[s + 1]) - 1 - t);
            int nb_q = attend_len / CR;
            if (nb_q <= TOPK) {
                require(h_cnt_mma[t] == -1, std::string(tag) + ": expected dense fallback -1");
                continue;
            }
            require(h_cnt_mma[t] == TOPK, std::string(tag) + ": expected TOPK count");
            for (int b = 0; b < nb_q; ++b) {
                const size_t idx = static_cast<size_t>(t) * max_pools + b;
                if (require_bitwise) {
                    require(h_sc_mma[idx] == h_sc_hw[idx] && h_sc_gen[idx] == h_sc_hw[idx],
                            std::string(tag) + ": bitwise score mismatch at t=" + std::to_string(t) +
                            " b=" + std::to_string(b));
                }
                float f_mma = 0.0f, f_hw = 0.0f, f_gen = 0.0f;
                std::memcpy(&f_mma, &h_sc_mma[idx], sizeof(float));
                std::memcpy(&f_hw, &h_sc_hw[idx], sizeof(float));
                std::memcpy(&f_gen, &h_sc_gen[idx], sizeof(float));
                float mag = std::max({std::fabs(f_mma), std::fabs(f_hw), std::fabs(f_gen), 1.0f});
                float d_mh = std::fabs(f_mma - f_hw);
                float d_gh = std::fabs(f_gen - f_hw);
                max_score_diff_mma_hw = std::max(max_score_diff_mma_hw, d_mh);
                max_score_diff_gen_hw = std::max(max_score_diff_gen_hw, d_gh);
                require(d_mh <= 1e-4f * mag && d_gh <= 1e-4f * mag,
                        std::string(tag) + ": 3-kernel score divergence at t=" + std::to_string(t) +
                        " b=" + std::to_string(b) + " mma=" + std::to_string(f_mma) +
                        " hw=" + std::to_string(f_hw) + " gen=" + std::to_string(f_gen));
            }
            if (require_bitwise) {
                require(std::equal(h_sb_mma.begin() + static_cast<size_t>(t) * TOPK,
                                   h_sb_mma.begin() + static_cast<size_t>(t + 1) * TOPK,
                                   h_sb_hw.begin() + static_cast<size_t>(t) * TOPK),
                        std::string(tag) + ": bitwise sel_blocks mma vs hw mismatch");
                require(std::equal(h_sb_gen.begin() + static_cast<size_t>(t) * TOPK,
                                   h_sb_gen.begin() + static_cast<size_t>(t + 1) * TOPK,
                                   h_sb_hw.begin() + static_cast<size_t>(t) * TOPK),
                        std::string(tag) + ": bitwise sel_blocks gen vs hw mismatch");
            } else {
                // Verify exact Top-512 set agreement (up to FP32 associativity ties at the 512th cutoff).
                auto set_overlap = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
                    std::vector<int32_t> sa(a.begin() + static_cast<size_t>(t) * TOPK,
                                            a.begin() + static_cast<size_t>(t + 1) * TOPK);
                    std::vector<int32_t> sb(b.begin() + static_cast<size_t>(t) * TOPK,
                                            b.begin() + static_cast<size_t>(t + 1) * TOPK);
                    std::sort(sa.begin(), sa.end());
                    std::sort(sb.begin(), sb.end());
                    std::vector<int32_t> inter;
                    std::set_intersection(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(inter));
                    return inter.size();
                };
                require(set_overlap(h_sb_mma, h_sb_hw) >= TOPK - 1 &&
                        set_overlap(h_sb_gen, h_sb_hw) >= TOPK - 1,
                        std::string(tag) + ": 3-kernel Top-512 parity broken at t=" + std::to_string(t));
            }
        }
        if (out_scores_mma) *out_scores_mma = std::move(h_sc_mma);
        if (out_sb_mma) *out_sb_mma = std::move(h_sb_mma);
        return std::pair<float, float>{max_score_diff_mma_hw, max_score_diff_gen_hw};
    };

    // A. Single-sequence realistic RMSNorm+RoPE+50x-outlier Accuracy & 3-Kernel Parity Gate.
    std::vector<fp16> q16(h_q.begin(), h_q.begin() + static_cast<size_t>(T_Q) * IDX_H * IDX_DK);
    std::vector<uint32_t> mma_scores;
    std::vector<int32_t> mma_sb;
    auto [d_mh1, d_gh1] = run_3kernel_parity(
        "single-seq-realistic", q16, store.view(),
        {0u, static_cast<uint32_t>(T_Q)}, {static_cast<uint32_t>(TOTAL_TOKS)},
        bt, NUM_BLOCKS, NUM_POOLS, false, &mma_scores, &mma_sb);

    // Compare 8-bit SparseIndexStore scores & Top-512 recall against exact FP16 reference!
    double min_recall = 1.0;
    double sum_recall = 0.0;
    double sq_err = 0.0, sq_ref = 0.0;
    float max_rel_err = 0.0f;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;
    for (int t = 0; t < T_Q; ++t) {
        const int attend_len = TOTAL_TOKS - (T_Q - 1 - t);
        const int nb_q = attend_len / CR;
        std::vector<std::pair<float, int>> fp16_ranked;
        fp16_ranked.reserve(nb_q);
        for (int b = 0; b < nb_q; ++b) {
            const size_t slot = static_cast<size_t>(bt[b >> 2]) * 4 + (b & 3);
            const fp16* kp = ref_pooled_k.data() + slot * IDX_DK;
            float tot = 0.0f;
            for (int h = 0; h < IDX_H; ++h) {
                const fp16* qp = h_q.data() + (static_cast<size_t>(t) * IDX_H + h) * IDX_DK;
                float dot = 0.0f;
                for (int d = 0; d < IDX_DK; ++d) {
                    dot += __half2float(qp[d]) * __half2float(kp[d]);
                }
                if (dot > 0.0f) tot += dot;
            }
            const float ref_sc = tot * INV_SQRT_DK;
            float got_sc = 0.0f;
            std::memcpy(&got_sc, &mma_scores[static_cast<size_t>(t) * NUM_POOLS + b], sizeof(float));
            if (b == 0) require(got_sc == 0.0f && ref_sc == 0.0f, "zero pool must score 0");
            const double diff = static_cast<double>(got_sc - ref_sc);
            sq_err += diff * diff;
            sq_ref += static_cast<double>(ref_sc) * ref_sc;
            if (ref_sc > 5.0f) {
                max_rel_err = std::max(max_rel_err, static_cast<float>(std::fabs(diff) / ref_sc));
            }
            fp16_ranked.emplace_back(ref_sc, b);
        }
        std::partial_sort(fp16_ranked.begin(), fp16_ranked.begin() + TOPK, fp16_ranked.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        std::vector<int32_t> ref_top(TOPK);
        for (int i = 0; i < TOPK; ++i) ref_top[i] = fp16_ranked[i].second;
        std::vector<int32_t> got_top(mma_sb.begin() + static_cast<size_t>(t) * TOPK,
                                     mma_sb.begin() + static_cast<size_t>(t + 1) * TOPK);
        std::sort(ref_top.begin(), ref_top.end());
        std::sort(got_top.begin(), got_top.end());
        std::vector<int32_t> inter;
        std::set_intersection(ref_top.begin(), ref_top.end(), got_top.begin(), got_top.end(),
                              std::back_inserter(inter));
        const double rec = static_cast<double>(inter.size()) / static_cast<double>(TOPK);
        min_recall = std::min(min_recall, rec);
        sum_recall += rec;
    }
    const double avg_recall = sum_recall / static_cast<double>(T_Q);
    const double rel_rms = std::sqrt(sq_err / std::max(sq_ref, 1e-12));
    require(avg_recall >= 0.985 && min_recall >= 0.975,
            "8-bit FP8 SparseIndexStore Top-512 recall below gate: avg=" +
            std::to_string(avg_recall * 100.0) + "% min=" + std::to_string(min_recall * 100.0) + "%");
    require(rel_rms < 0.015,
            "8-bit FP8 SparseIndexStore score rel_rms too high: rel_rms=" + std::to_string(rel_rms) +
            " max_rel=" + std::to_string(max_rel_err));

    // B. Multi-sequence boundary tile (straddling BM=16 boundary with sparse + dense fallback).
    {
        std::vector<int32_t> ms_bt(3 * NUM_BLOCKS);
        for (int s = 0; s < 3; ++s) {
            for (int i = 0; i < NUM_BLOCKS; ++i) {
                ms_bt[s * NUM_BLOCKS + i] = ((i * (257 + s * 16) + 13 + s * 7) & (NUM_BLOCKS - 1));
            }
        }
        std::vector<fp16> q22(h_q.begin(), h_q.begin() + static_cast<size_t>(22) * IDX_H * IDX_DK);
        (void)run_3kernel_parity(
            "multi-seq-boundary", q22, store.view(),
            {0u, 7u, 15u, 22u}, {12000u, 1600u, static_cast<uint32_t>(TOTAL_TOKS)},
            ms_bt, NUM_BLOCKS, NUM_POOLS, false);
    }

    // C. Bit-exact dyadic Q & int8 K test: ALL 3 kernels MUST match bit-for-bit!
    {
        constexpr int DY_POOLS = 1024;
        constexpr int DY_BLOCKS = DY_POOLS / 4;
        constexpr int DY_T = 20;
        sparse_index::SparseIndexStore dy_store;
        dy_store.alloc(DY_POOLS, IDX_DK);
        std::vector<uint8_t> dy_k(static_cast<size_t>(DY_POOLS) * IDX_DK, 0);
        std::vector<fp16> dy_s(DY_POOLS, __float2half_rn(0.5f));
        std::vector<int32_t> dy_bt(DY_BLOCKS);
        for (int i = 0; i < DY_BLOCKS; ++i) dy_bt[i] = (i * 19 + 5) & (DY_BLOCKS - 1);
        for (int p = 0; p < DY_POOLS; ++p) {
            // Small exact integers in [-8..8] with power-of-2 scales -> exact FP8 E4M3 & FP32 dot products regardless of reduction order!
            dy_s[p] = __float2half_rn((p & 1) ? 0.5f : 0.25f);
            for (int d = 0; d < IDX_DK; ++d) {
                const float val = static_cast<float>(((p * 7 + d * 3) % 17) - 8);
                dy_k[static_cast<size_t>(p) * IDX_DK + d] = static_cast<uint8_t>(
                    __nv_cvt_float_to_fp8(val, __NV_SATFINITE, __NV_E4M3));
            }
        }
        check_cuda(cudaMemcpy(dy_store.data, dy_k.data(), dy_store.data_bytes, cudaMemcpyHostToDevice), "ul dy_k");
        check_cuda(cudaMemcpy(dy_store.scales, dy_s.data(), dy_store.scales_bytes, cudaMemcpyHostToDevice), "ul dy_s");
        std::vector<fp16> dy_q(static_cast<size_t>(DY_T) * IDX_H * IDX_DK);
        for (size_t i = 0; i < dy_q.size(); ++i) {
            dy_q[i] = __float2half(static_cast<float>(static_cast<int>((i * 11) % 9) - 4) * 0.25f);
        }
        (void)run_3kernel_parity(
            "dyadic-bitwise", dy_q, dy_store.view(),
            {0u, static_cast<uint32_t>(DY_T)}, {static_cast<uint32_t>(DY_POOLS * CR)},
            dy_bt, DY_BLOCKS, DY_POOLS, true);
    }

    std::printf(
        "[PASS] Test 8: 8-bit SparseIndexStore Accuracy & 3-Kernel Parity Gate\n"
        "       Top-512 Recall vs FP16 (w/ 50x outliers): avg=%.2f%%, min=%.2f%%, rel_rms=%.4f%%, max_rel=%.4f%%\n"
        "       3-Kernel Parity (MMA==HalfWarp==Generic): max_diff(mma/hw)=%.2e, max_diff(gen/hw)=%.2e, dyadic=BIT-EXACT\n",
        avg_recall * 100.0, min_recall * 100.0, rel_rms * 100.0, max_rel_err * 100.0f, d_mh1, d_gh1);
}

// ============================================================================
// Test 9: Phase 3 — Fusion Point 1 Parity (sub_per_block=4 vs 1 vs non-tiered,
//         block_size=16 & 32) + Fusion Point 2 (WithCacheBonus 3-kernel parity
//         & GPU-autonomous adaptive cache_bonus closed-loop controller)
// ============================================================================
void test_fusion_point1_and_point2() {
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test9 stream");

    // ------------------------------------------------------------------------
    // Part A: Fusion Point 1 Parity (block_size=16 & 32, sub_per_block=1/4/8 vs non-tiered)
    // ------------------------------------------------------------------------
    {
        constexpr int NH = 16, NKV = 2, CR = 4, TOPK = 512, T = 4;
        constexpr int CTX = 2247; // > 2051 QSA threshold with 3-token unpooled tail
        std::mt19937 rng(303030);
        std::normal_distribution<float> dist(0.0f, 0.8f);

        auto run_block_size_parity = [&](int block_size, const std::vector<int>& slot_tokens_list) {
            const int num_blocks = (CTX + block_size - 1) / block_size;
            const int total_slots = num_blocks * block_size;
            std::vector<int32_t> bt(num_blocks);
            std::iota(bt.begin(), bt.end(), 0);
            std::shuffle(bt.begin(), bt.end(), rng);

            std::vector<fp16> qg(static_cast<size_t>(total_slots) * NH * 2 * HEAD_DIM, __float2half(0.0f));
            std::vector<fp16> kr(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
            std::vector<fp16> vr(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
            for (auto& x : kr) x = __float2half(dist(rng));
            for (auto& x : vr) x = __float2half(dist(rng));
            std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
            std::vector<fp16> cos_h, sin_h;
            build_rope_tables(total_slots, 64, 10000000.0f, cos_h, sin_h);
            std::vector<uint32_t> pos_all(total_slots);
            std::vector<int32_t> slot_all(total_slots);
            for (int p = 0; p < total_slots; ++p) {
                pos_all[p] = static_cast<uint32_t>(p);
                slot_all[p] = bt[p / block_size] * block_size + (p % block_size);
            }

            std::vector<fp16> q_buf(static_cast<size_t>(T) * NH * HEAD_DIM);
            for (auto& x : q_buf) x = __float2half(dist(rng));
            std::vector<uint32_t> qs = {0u, static_cast<uint32_t>(T)};
            std::vector<uint32_t> ctx = {static_cast<uint32_t>(CTX)};
            std::vector<int32_t> sb(static_cast<size_t>(T) * TOPK, 0);
            std::vector<int32_t> sc(T, TOPK);
            for (int t = 0; t < T; ++t) {
                int nb_q = (CTX - (T - 1 - t)) / CR;
                std::vector<int32_t> pools(nb_q);
                std::iota(pools.begin(), pools.end(), 0);
                std::shuffle(pools.begin(), pools.end(), rng);
                for (int k = 0; k < TOPK; ++k) sb[static_cast<size_t>(t) * TOPK + k] = pools[k];
            }

            DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
            d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
            d_nw.upload(norm_w, stream); d_cos.upload(cos_h, stream); d_sin.upload(sin_h, stream);
            d_pos.upload(pos_all, stream); d_sl.upload(slot_all, stream);
            d_qo.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));
            d_go.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));

            DevBuf d_q, d_qs, d_ctx, d_bt, d_sb, d_sc, d_out, d_partials;
            d_q.upload(q_buf, stream); d_qs.upload(qs, stream); d_ctx.upload(ctx, stream);
            d_bt.upload(bt, stream); d_sb.upload(sb, stream); d_sc.upload(sc, stream);
            d_out.alloc(static_cast<size_t>(T) * NH * HEAD_DIM * sizeof(fp16));
            d_partials.alloc(static_cast<size_t>(T) * NH * 16 * sizeof(Partial256));

            // 1. Non-tiered baseline (Tiered == false)
            const size_t n_tiles = static_cast<size_t>(num_blocks) * NKV * block_size;
            DevBuf d_kc_nt, d_vc_nt;
            d_kc_nt.alloc(n_tiles * sizeof(QuantTileD256));
            d_vc_nt.alloc(n_tiles * sizeof(QuantTileD256));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<false><<<dim3(total_slots, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                d_qo.as<fp16>(), d_go.as<fp16>(),
                d_nw.as<fp16>(), d_nw.as<fp16>(),
                d_cos.as<fp16>(), d_sin.as<fp16>(),
                d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
                d_kc_nt.as<QuantTileD256>(), d_vc_nt.as<QuantTileD256>(),
                NH, NKV, 64, block_size, 1e-6f);
            check_cuda(cudaGetLastError(), "test9 non-tiered write");

            qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, false><<<dim3(T, NH / 8, 16), 256, 0, stream>>>(
                d_q.as<fp16>(), d_kc_nt.as<QuantTileD256>(), d_vc_nt.as<QuantTileD256>(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out.as<fp16>(), d_partials.as<Partial256>(),
                1, NH, NKV, block_size, num_blocks, CR, TOPK);
            qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, T), 256, 0, stream>>>(
                d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 16);
            check_cuda(cudaStreamSynchronize(stream), "sync test9 non-tiered gqa8");
            auto nt_gqa8_sp = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);

            qwen4_kv::paged_attention_d256_generic_int4_kernel<true, false><<<dim3(T, NH), 32, 0, stream>>>(
                d_q.as<fp16>(), d_kc_nt.as<QuantTileD256>(), d_vc_nt.as<QuantTileD256>(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out.as<fp16>(), 1, NH, NKV, block_size, num_blocks, CR, TOPK);
            check_cuda(cudaStreamSynchronize(stream), "sync test9 non-tiered generic");
            auto nt_generic_sp = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);

            bool tc_ok = false;
            check_cuda(qwen4_attn::query_tc_prefill_supported<true, true>(tc_ok), "query test9 TC");
            std::vector<fp16> nt_tc_sp, nt_tc_dn;
            if (tc_ok) {
                check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, false>(
                    stream, d_q.as<fp16>(), d_kc_nt.ptr, d_vc_nt.ptr,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                    T, 1, NH, NKV, block_size, num_blocks, CR, TOPK, true), "test9 nt tc sparse");
                check_cuda(cudaStreamSynchronize(stream), "sync test9 nt tc sparse");
                nt_tc_sp = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);

                check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, false>(
                    stream, d_q.as<fp16>(), d_kc_nt.ptr, d_vc_nt.ptr,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    nullptr, nullptr, d_out.as<fp16>(),
                    T, 1, NH, NKV, block_size, num_blocks, CR, TOPK, false), "test9 nt tc dense");
                check_cuda(cudaStreamSynchronize(stream), "sync test9 nt tc dense");
                nt_tc_dn = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
            }

            auto h_kc_nt = d_kc_nt.download<QuantTileD256>(n_tiles, stream);
            auto h_vc_nt = d_vc_nt.download<QuantTileD256>(n_tiles, stream);
            auto ref_sp = ref_attention(q_buf, h_kc_nt, h_vc_nt, qs, ctx, bt, &sb, &sc,
                                        NH, NKV, block_size, num_blocks, CR, TOPK);
            auto ref_dn = ref_attention(q_buf, h_kc_nt, h_vc_nt, qs, ctx, bt, nullptr, nullptr,
                                        NH, NKV, block_size, num_blocks, CR, TOPK);

            auto assert_fp16_equal = [&](const std::vector<fp16>& a, const std::vector<fp16>& b, const std::string& tag) {
                require(a.size() == b.size(), tag + ": size mismatch");
                float max_d = 0.0f;
                for (size_t i = 0; i < a.size(); ++i) {
                    const float fa = __half2float(a[i]);
                    const float fb = __half2float(b[i]);
                    require(std::isfinite(fa) && std::isfinite(fb), tag + ": non-finite FP16 value");
                    max_d = std::max(max_d, std::fabs(fa - fb));
                }
                require(max_d <= 1e-4f, tag + ": parity diff vs non-tiered = " + std::to_string(max_d));
            };

            tiered_cache::TieredPromoteScratch p_scratch;
            p_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);

            // 2. Compare every tiered sub-block configuration (mixed ~50% GPU hot + ~50% Host cold!)
            for (int st : slot_tokens_list) {
                const int spb = block_size / st;
                const uint32_t hot_blks = static_cast<uint32_t>(std::max(1, num_blocks / 2));
                tiered_cache::TieredKvLayer t_layer;
                t_layer.init(static_cast<uint32_t>(num_blocks), hot_blks, NKV,
                             static_cast<uint32_t>(block_size), stream, static_cast<uint32_t>(st));
                auto tv = t_layer.view();

                auto dispatch_write = [&](auto spb_tag) {
                    constexpr int SPB = decltype(spb_tag)::value;
                    qwen4_kv::qk_norm_rope_cache_int4_kernel<true, SPB><<<dim3(total_slots, NH + NKV), HEAD_DIM, 0, stream>>>(
                        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                        d_qo.as<fp16>(), d_go.as<fp16>(),
                        d_nw.as<fp16>(), d_nw.as<fp16>(),
                        d_cos.as<fp16>(), d_sin.as<fp16>(),
                        d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
                        tv.gpu_k, tv.gpu_v, NH, NKV, 64, block_size, 1e-6f, nullptr, 0, 0,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, st);
                };
                if (spb == 4) dispatch_write(std::integral_constant<int, 4>{});
                else if (spb == 1) dispatch_write(std::integral_constant<int, 1>{});
                else dispatch_write(std::integral_constant<int, 0>{});
                check_cuda(cudaGetLastError(), "test9 tiered write");

                // Promote ONLY half the context (mixed GPU-hot + Host-cold reads!)
                tiered_cache::launch_promote_kv(
                    stream, tv, p_scratch,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                    T, 1, num_blocks, NKV, block_size, CR, TOPK, true);

                // GQA8 Split-K sparse
                auto dispatch_gqa8 = [&](auto spb_tag) {
                    constexpr int SPB = decltype(spb_tag)::value;
                    qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, SPB><<<dim3(T, NH / 8, 16), 256, 0, stream>>>(
                        d_q.as<fp16>(), tv.gpu_k, tv.gpu_v,
                        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                        d_out.as<fp16>(), d_partials.as<Partial256>(),
                        1, NH, NKV, block_size, num_blocks, CR, TOPK,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, st);
                };
                if (spb == 4) dispatch_gqa8(std::integral_constant<int, 4>{});
                else if (spb == 1) dispatch_gqa8(std::integral_constant<int, 1>{});
                else dispatch_gqa8(std::integral_constant<int, 0>{});
                qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, T), 256, 0, stream>>>(
                    d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                    d_sc.as<int32_t>(), d_out.as<fp16>(), 1, 16);
                check_cuda(cudaStreamSynchronize(stream), "sync test9 tiered gqa8");
                auto got_gqa8 = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
                const std::string cfg_tag = "blk=" + std::to_string(block_size) + ",st=" + std::to_string(st);
                assert_fp16_equal(got_gqa8, nt_gqa8_sp, "GQA8-sparse " + cfg_tag);
                require(compare_fp16_to_ref(got_gqa8, ref_sp) < 2e-3f, "GQA8-sparse ref " + cfg_tag);

                // Generic sparse
                auto dispatch_gen = [&](auto spb_tag) {
                    constexpr int SPB = decltype(spb_tag)::value;
                    qwen4_kv::paged_attention_d256_generic_int4_kernel<true, true, SPB><<<dim3(T, NH), 32, 0, stream>>>(
                        d_q.as<fp16>(), tv.gpu_k, tv.gpu_v,
                        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                        d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                        d_out.as<fp16>(), 1, NH, NKV, block_size, num_blocks, CR, TOPK,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, st);
                };
                if (spb == 4) dispatch_gen(std::integral_constant<int, 4>{});
                else if (spb == 1) dispatch_gen(std::integral_constant<int, 1>{});
                else dispatch_gen(std::integral_constant<int, 0>{});
                check_cuda(cudaStreamSynchronize(stream), "sync test9 tiered generic");
                auto got_gen = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
                assert_fp16_equal(got_gen, nt_generic_sp, "Generic-sparse " + cfg_tag);

                // TC prefill dense & sparse union
                if (tc_ok) {
                    check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, true>(
                        stream, d_q.as<fp16>(), tv.gpu_k, tv.gpu_v,
                        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                        d_sb.as<int32_t>(), d_sc.as<int32_t>(), d_out.as<fp16>(),
                        T, 1, NH, NKV, block_size, num_blocks, CR, TOPK, true,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, st), "test9 tiered tc sparse");
                    check_cuda(cudaStreamSynchronize(stream), "sync test9 tiered tc sparse");
                    auto got_tc_sp = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
                    assert_fp16_equal(got_tc_sp, nt_tc_sp, "TC-sparse " + cfg_tag);
                    require(compare_fp16_to_ref(got_tc_sp, ref_sp) < 2e-3f, "TC-sparse ref " + cfg_tag);

                    check_cuda(qwen4_attn::launch_d256_gqa8_prefill<true, true>(
                        stream, d_q.as<fp16>(), tv.gpu_k, tv.gpu_v,
                        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                        nullptr, nullptr, d_out.as<fp16>(),
                        T, 1, NH, NKV, block_size, num_blocks, CR, TOPK, false,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, st), "test9 tiered tc dense");
                    check_cuda(cudaStreamSynchronize(stream), "sync test9 tiered tc dense");
                    auto got_tc_dn = d_out.download<fp16>(static_cast<size_t>(T) * NH * HEAD_DIM, stream);
                    assert_fp16_equal(got_tc_dn, nt_tc_dn, "TC-dense " + cfg_tag);
                    require(compare_fp16_to_ref(got_tc_dn, ref_dn) < 2e-3f, "TC-dense ref " + cfg_tag);
                }
            }
        };

        run_block_size_parity(16, {4, 16});
        run_block_size_parity(32, {4, 8, 32});
    }

    // ------------------------------------------------------------------------
    // Part B: Fusion Point 2 — WithCacheBonus inline scoring across all 3 QSA kernels
    // ------------------------------------------------------------------------
    {
        constexpr int IDX_H = 4, IDX_DK = 128, BLOCK = 16, CR = 4, TOPK = 16, T = 20;
        constexpr int NUM_POOLS = 1024;
        constexpr int NUM_BLOCKS = NUM_POOLS / (BLOCK / CR); // 256

        sparse_index::SparseIndexStore store;
        store.alloc(NUM_POOLS, IDX_DK);
        std::vector<int32_t> bt(NUM_BLOCKS);
        for (int b = 0; b < NUM_BLOCKS; ++b) bt[b] = (b * 37 + 11) & (NUM_BLOCKS - 1);

        // Dyadic exact FP8 E4M3 keys + constant Q so scores are exact:
        //   pools 0..15   -> raw score = 4.0f (cold)
        //   pools 500..515 -> raw score = 3.0f (GPU-hot -> boosted to 5.0f when bonus=2.0f!)
        //   all others     -> raw score = 0.5f
        std::vector<uint8_t> h_k(static_cast<size_t>(NUM_POOLS) * IDX_DK, 0);
        std::vector<fp16> h_s(NUM_POOLS, __float2half_rn(0.0f));
        const uint8_t fp8_one = static_cast<uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
        // With Q[h, 0] = 1.0 (h=0..3) and all other dims 0, raw score = 4 * 1.0 * k_scale * rsqrt(128).
        // Set k_scale so raw scores are clean positive floats.
        for (int p = 0; p < NUM_POOLS; ++p) {
            const size_t slot = static_cast<size_t>(bt[p >> 2]) * 4 + (p & 3);
            float mult = 1.0f;
            if (p >= 0 && p < 16) mult = 8.0f;
            else if (p >= 500 && p < 516) mult = 6.0f;
            h_k[slot * IDX_DK + 0] = fp8_one;
            h_s[slot] = __float2half_rn(mult);
        }
        check_cuda(cudaMemcpyAsync(store.data, h_k.data(), store.data_bytes, cudaMemcpyHostToDevice, stream), "ul f2 k");
        check_cuda(cudaMemcpyAsync(store.scales, h_s.data(), store.scales_bytes, cudaMemcpyHostToDevice, stream), "ul f2 s");

        std::vector<fp16> h_q(static_cast<size_t>(T) * IDX_H * IDX_DK, __float2half(0.0f));
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < IDX_H; ++h) {
                h_q[(static_cast<size_t>(t) * IDX_H + h) * IDX_DK + 0] = __float2half(1.0f);
            }
        }
        DevBuf d_q, d_qs, d_ctx, d_bt;
        d_q.upload(h_q, stream);
        d_qs.upload(std::vector<uint32_t>{0u, static_cast<uint32_t>(T)}, stream);
        d_ctx.upload(std::vector<uint32_t>{static_cast<uint32_t>(NUM_POOLS * CR)}, stream);
        d_bt.upload(bt, stream);

        DevBuf sc_base, sc_b_mma, sc_b_hw, sc_b_gen;
        DevBuf sb_base, sb_b_mma, sb_b_hw, sb_b_gen;
        DevBuf cnt_base, cnt_b_mma, cnt_b_hw, cnt_b_gen;
        const size_t sc_elems = static_cast<size_t>(T) * NUM_POOLS;
        sc_base.alloc(sc_elems * sizeof(uint32_t));
        sc_b_mma.alloc(sc_elems * sizeof(uint32_t));
        sc_b_hw.alloc(sc_elems * sizeof(uint32_t));
        sc_b_gen.alloc(sc_elems * sizeof(uint32_t));
        sb_base.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        sb_b_mma.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        sb_b_hw.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        sb_b_gen.alloc(static_cast<size_t>(T) * TOPK * sizeof(int32_t));
        cnt_base.alloc(static_cast<size_t>(T) * sizeof(int32_t));
        cnt_b_mma.alloc(static_cast<size_t>(T) * sizeof(int32_t));
        cnt_b_hw.alloc(static_cast<size_t>(T) * sizeof(int32_t));
        cnt_b_gen.alloc(static_cast<size_t>(T) * sizeof(int32_t));

        constexpr uint8_t SENT_BASE = 0x11u, SENT_MMA = 0x22u, SENT_HW = 0x33u, SENT_GEN = 0x44u;
        auto fill_sentinel = [&](DevBuf& buf, uint8_t pat) {
            check_cuda(cudaMemsetAsync(buf.ptr, pat, sc_elems * sizeof(uint32_t), stream), "memset score sentinel");
        };
        auto scores_equal_valid = [&](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
            for (int t = 0; t < T; ++t) {
                const int nb_q = (NUM_POOLS * CR - (T - 1 - t)) / CR;
                const size_t row = static_cast<size_t>(t) * NUM_POOLS;
                if (!std::equal(a.begin() + row, a.begin() + row + nb_q, b.begin() + row)) return false;
            }
            return true;
        };
        auto verify_unwritten_tail = [&](const std::vector<uint32_t>& v, uint8_t pat, const char* tag) {
            const uint32_t word = static_cast<uint32_t>(pat) * 0x01010101u;
            for (int t = 0; t < T; ++t) {
                const int nb_q = (NUM_POOLS * CR - (T - 1 - t)) / CR;
                const size_t row = static_cast<size_t>(t) * NUM_POOLS;
                for (int b = nb_q; b < NUM_POOLS; ++b) {
                    require(v[row + b] == word, std::string(tag) + ": clobbered unwritten score tail");
                }
            }
        };

        // Baseline WithCacheBonus = false
        fill_sentinel(sc_base, SENT_BASE);
        sparse_index::QsaIndexedSelector::select(
            stream, d_q.as<fp16>(), store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            sc_base.as<uint32_t>(), sb_base.as<int32_t>(), cnt_base.as<int32_t>(),
            T, 1, NUM_BLOCKS, NUM_POOLS, BLOCK, CR, IDX_H, IDX_DK, TOPK, T, false);
        check_cuda(cudaStreamSynchronize(stream), "sync f2 base");
        auto h_sc_base = sc_base.download<uint32_t>(sc_elems, stream);
        verify_unwritten_tail(h_sc_base, SENT_BASE, "f2 base");
        auto h_sb_base = sb_base.download<int32_t>(static_cast<size_t>(T) * TOPK, stream);
        // Without bonus, pools 0..15 must be Top-16.
        for (int k = 0; k < TOPK; ++k) require(h_sb_base[k] == k, "base Top-16 must be pools 0..15");

        for (int spb : {4, 1}) {
            const int st = BLOCK / spb;
            std::vector<int32_t> h_v2g(static_cast<size_t>(NUM_BLOCKS) * spb, -1);
            // Mark pools 500..515 hot (for spb=4, exact sub-slots; for spb=1, their logical blocks),
            // plus single sub-slot pool 520 (only sub=0 of block 130) to verify sibling pools 521..523
            // are NOT boosted when spb=4!
            for (int p = 500; p < 516; ++p) {
                const int pb = bt[p >> 2];
                const int sub = (spb == 4) ? (p & 3) : 0;
                h_v2g[static_cast<size_t>(pb) * spb + sub] = 1;
            }
            if (spb == 4) {
                h_v2g[static_cast<size_t>(bt[520 >> 2]) * 4 + 0] = 1;
            }
            DevBuf d_v2g, d_bonus;
            d_v2g.upload(h_v2g, stream);
            d_bonus.alloc(sizeof(float));

            auto run_all_bonus_kernels = [&](float bonus_val) {
                fill_sentinel(sc_b_mma, SENT_MMA);
                fill_sentinel(sc_b_hw, SENT_HW);
                fill_sentinel(sc_b_gen, SENT_GEN);
                check_cuda(cudaMemcpyAsync(d_bonus.ptr, &bonus_val, sizeof(float), cudaMemcpyHostToDevice, stream), "set bonus");
                sparse_index::QsaIndexedSelector::select_with_bonus(
                    stream, d_q.as<fp16>(), store.view(),
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    sc_b_mma.as<uint32_t>(), sb_b_mma.as<int32_t>(), cnt_b_mma.as<int32_t>(),
                    T, 1, NUM_BLOCKS, NUM_POOLS, BLOCK, CR, IDX_H, IDX_DK, TOPK, T, true,
                    d_v2g.as<int32_t>(), d_bonus.as<float>(), spb, st);
                sparse_index::QsaIndexedSelector::select_with_bonus(
                    stream, d_q.as<fp16>(), store.view(),
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    sc_b_hw.as<uint32_t>(), sb_b_hw.as<int32_t>(), cnt_b_hw.as<int32_t>(),
                    T, 1, NUM_BLOCKS, NUM_POOLS, BLOCK, CR, IDX_H, IDX_DK, TOPK, T, false,
                    d_v2g.as<int32_t>(), d_bonus.as<float>(), spb, st);
                sparse_index::qsa_select_blocks_kernel<true><<<T, 256, 0, stream>>>(
                    d_q.as<fp16>(), store.data, store.scales,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    sc_b_gen.as<uint32_t>(), sb_b_gen.as<int32_t>(), cnt_b_gen.as<int32_t>(),
                    0, 1, NUM_BLOCKS, NUM_POOLS, BLOCK, CR, IDX_H, IDX_DK, TOPK,
                    d_v2g.as<int32_t>(), d_bonus.as<float>(), spb, st);
                check_cuda(cudaGetLastError(), "qsa_select_blocks_kernel<true>");
                check_cuda(cudaStreamSynchronize(stream), "sync f2 bonus");
            };

            // 1. bonus == 0.0f: bit-exact identical to WithCacheBonus == false across all 3 kernels!
            run_all_bonus_kernels(0.0f);
            auto m0 = sc_b_mma.download<uint32_t>(sc_elems, stream);
            auto h0 = sc_b_hw.download<uint32_t>(sc_elems, stream);
            auto g0 = sc_b_gen.download<uint32_t>(sc_elems, stream);
            verify_unwritten_tail(m0, SENT_MMA, "f2 mma bonus=0");
            verify_unwritten_tail(h0, SENT_HW, "f2 hw bonus=0");
            verify_unwritten_tail(g0, SENT_GEN, "f2 gen bonus=0");
            require(scores_equal_valid(m0, h_sc_base) && scores_equal_valid(h0, h_sc_base) &&
                    scores_equal_valid(g0, h_sc_base),
                    "WithCacheBonus=true with bonus=0 must be bit-exact to WithCacheBonus=false");

            // 2. bonus == 2.0f: exact +2.0f boost ONLY on GPU-hot pools across all 3 kernels!
            const float BONUS = 2.0f;
            run_all_bonus_kernels(BONUS);
            auto mb = sc_b_mma.download<uint32_t>(sc_elems, stream);
            auto hb = sc_b_hw.download<uint32_t>(sc_elems, stream);
            auto gb = sc_b_gen.download<uint32_t>(sc_elems, stream);
            verify_unwritten_tail(mb, SENT_MMA, "f2 mma bonus=2");
            verify_unwritten_tail(hb, SENT_HW, "f2 hw bonus=2");
            verify_unwritten_tail(gb, SENT_GEN, "f2 gen bonus=2");
            auto sbm = sb_b_mma.download<int32_t>(static_cast<size_t>(T) * TOPK, stream);
            auto sbh = sb_b_hw.download<int32_t>(static_cast<size_t>(T) * TOPK, stream);
            auto sbg = sb_b_gen.download<int32_t>(static_cast<size_t>(T) * TOPK, stream);
            require(scores_equal_valid(mb, hb) && scores_equal_valid(gb, hb),
                    "3-kernel WithCacheBonus scores must match bit-for-bit");
            require(sbm == sbh && sbg == sbh, "3-kernel WithCacheBonus sel_blocks must match bit-for-bit");

            for (int t = 0; t < T; ++t) {
                const int nb_q = (NUM_POOLS * CR - (T - 1 - t)) / CR;
                for (int b = 0; b < nb_q; ++b) {
                    const size_t idx = static_cast<size_t>(t) * NUM_POOLS + b;
                    float f_base = 0.0f, f_got = 0.0f;
                    std::memcpy(&f_base, &h_sc_base[idx], sizeof(float));
                    std::memcpy(&f_got, &hb[idx], sizeof(float));
                    const int pb = bt[b >> 2];
                    const int sub = (spb == 4) ? (b & 3) : 0;
                    const bool hot = h_v2g[static_cast<size_t>(pb) * spb + sub] >= 0;
                    const float exp_f = f_base + (hot ? BONUS : 0.0f);
                    require(std::fabs(f_got - exp_f) <= 1e-6f,
                            "WithCacheBonus score mismatch at b=" + std::to_string(b));
                }
                // Pools 500..515 (score ~2.12 + 2.0 = 4.12) must now beat pools 0..15 (~2.83)!
                for (int k = 0; k < TOPK; ++k) {
                    require(sbh[static_cast<size_t>(t) * TOPK + k] == 500 + k,
                            "boosted GPU-hot pools 500..515 must win Top-16 selection");
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Part C: Fusion Point 2 — GPU-Autonomous Closed-Loop Adaptive cache_bonus Controller
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t CL_VIRT_BLKS = 512u, CL_HOT_BLKS = 128u;
        constexpr uint32_t CL_NKV = 2u, CL_NH = 16u, CL_BLOCK = 16u, CL_ST = 4u, CL_CR = 4u;
        constexpr uint32_t CL_TARGET = 64u;
        constexpr int CL_TOPK = 128;
        constexpr int CL_MAX_POOLS = 512;

        tiered_cache::TieredKvLayer cl_layer;
        cl_layer.init(CL_VIRT_BLKS, CL_HOT_BLKS, CL_NKV, CL_BLOCK, stream, CL_ST, CL_TARGET);
        auto cl_view = cl_layer.view();
        tiered_cache::TieredPromoteScratch cl_scratch;
        cl_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);
        tiered_cache::TieredKvInvalidator cl_inv;
        cl_inv.init({cl_view});

        // Write real INT4 KV tiles into the first 128 pools (512 tokens = 32 logical blocks).
        const int NW = 512;
        std::mt19937 rng(98765);
        std::normal_distribution<float> dist(0.0f, 0.8f);
        std::vector<fp16> qg(static_cast<size_t>(NW) * CL_NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr(static_cast<size_t>(NW) * CL_NKV * HEAD_DIM);
        std::vector<fp16> vr(static_cast<size_t>(NW) * CL_NKV * HEAD_DIM);
        for (auto& x : kr) x = __float2half(dist(rng));
        for (auto& x : vr) x = __float2half(dist(rng));
        std::vector<fp16> nw(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> c_h, s_h;
        build_rope_tables(NW, 64, 10000000.0f, c_h, s_h);
        std::vector<uint32_t> pos(NW);
        std::vector<int32_t> sl(NW);
        for (int i = 0; i < NW; ++i) { pos[i] = static_cast<uint32_t>(i); sl[i] = i; }
        {
            DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_c, d_s, d_p, d_sl;
            d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
            d_nw.upload(nw, stream); d_c.upload(c_h, stream); d_s.upload(s_h, stream);
            d_p.upload(pos, stream); d_sl.upload(sl, stream);
            d_qo.alloc(static_cast<size_t>(NW) * CL_NH * HEAD_DIM * sizeof(fp16));
            d_go.alloc(static_cast<size_t>(NW) * CL_NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(NW, CL_NH + CL_NKV), HEAD_DIM, 0, stream>>>(
                d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                d_qo.as<fp16>(), d_go.as<fp16>(),
                d_nw.as<fp16>(), d_nw.as<fp16>(),
                d_c.as<fp16>(), d_s.as<fp16>(),
                d_p.as<uint32_t>(), d_sl.as<int32_t>(),
                cl_view.gpu_k, cl_view.gpu_v, CL_NH, CL_NKV, 64, CL_BLOCK, 1e-6f, nullptr, 0, 0,
                cl_view.host_k, cl_view.host_v, cl_view.virt_to_gpu, CL_ST);
        }

        std::vector<int32_t> bt(CL_VIRT_BLKS);
        std::iota(bt.begin(), bt.end(), 0);
        DevBuf d_qs, d_ctx, d_bt, d_sb, d_sc, d_scores;
        d_qs.upload(std::vector<uint32_t>{0u, 1u}, stream);
        d_ctx.upload(std::vector<uint32_t>{static_cast<uint32_t>(NW)}, stream);
        d_bt.upload(bt, stream);
        d_scores.alloc(static_cast<size_t>(CL_MAX_POOLS) * sizeof(uint32_t));

        auto read_bonus = [&]() -> float {
            float b = -1.0f;
            check_cuda(cudaMemcpy(&b, cl_view.cache_bonus, sizeof(float), cudaMemcpyDeviceToHost), "read cache_bonus");
            return b;
        };

        // Phase 1: Low miss load (16 misses <= target_promotes=64) -> cache_bonus must stay 0.0f!
        {
            std::vector<int32_t> sb16(CL_TOPK, 0);
            for (int i = 0; i < 16; ++i) sb16[i] = i;
            d_sb.upload(sb16, stream);
            d_sc.upload(std::vector<int32_t>{16}, stream);
            for (int step = 0; step < 5; ++step) {
                tiered_cache::launch_promote_kv(
                    stream, cl_view, cl_scratch,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                    1, 1, static_cast<int>(CL_VIRT_BLKS), CL_NKV, CL_BLOCK, CL_CR, CL_TOPK, true);
            }
            check_cuda(cudaStreamSynchronize(stream), "sync cl phase 1");
            require(read_bonus() == 0.0f, "cache_bonus must remain 0.0f under low miss load");
        }

        // Phase 2: Heavy miss load (128 cold misses > target_promotes=64 for 10 steps) -> rises monotonically!
        {
            std::vector<int32_t> sb128(CL_TOPK);
            std::iota(sb128.begin(), sb128.end(), 0);
            std::vector<uint32_t> inv_blks(32);
            std::iota(inv_blks.begin(), inv_blks.end(), 0u);
            d_sb.upload(sb128, stream);
            d_sc.upload(std::vector<int32_t>{128}, stream);
            float prev_b = 0.0f;
            for (int step = 0; step < 10; ++step) {
                cl_inv.invalidate_async(stream, inv_blks.data(), inv_blks.size());
                tiered_cache::launch_promote_kv(
                    stream, cl_view, cl_scratch,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                    1, 1, static_cast<int>(CL_VIRT_BLKS), CL_NKV, CL_BLOCK, CL_CR, CL_TOPK, true);
                check_cuda(cudaStreamSynchronize(stream), "sync cl phase 2");
                float cur_b = read_bonus();
                require(cur_b > prev_b && cur_b <= tiered_cache::CACHE_BONUS_MAX,
                        "cache_bonus must rise monotonically under heavy miss load");
                prev_b = cur_b;
            }
            require(std::fabs(prev_b - 10.0f * tiered_cache::CACHE_BONUS_STEP_UP) < 1e-5f,
                    "unexpected cache_bonus after 10 heavy steps: " + std::to_string(prev_b));
        }

        // Phase 3: Score-gated promotion with bonus=2.5f + exact Mapped Host fallback attention!
        //   pools  0..31: GPU-hot with score 5.0f -> row_hot_floor = 5.0f, threshold = 7.5f
        //   pools 32..63: cold with low score 6.0f (<= 7.5f) -> MUST be skipped (stay cold)!
        //   pools 64..95: cold with high score 9.0f (> 7.5f) -> MUST be promoted to GPU!
        {
            // Keep blocks 0..7 (pools 0..31) hot; invalidate blocks 8..23 (pools 32..95).
            std::vector<uint32_t> inv_cold;
            for (uint32_t b = 8u; b < 24u; ++b) inv_cold.push_back(b);
            cl_inv.invalidate_async(stream, inv_cold.data(), inv_cold.size());

            std::vector<uint32_t> h_scores(CL_MAX_POOLS, 0u);
            auto f2u = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
            for (int p = 0; p < 32; ++p) h_scores[p] = f2u(5.0f);
            for (int p = 32; p < 64; ++p) h_scores[p] = f2u(6.0f);
            for (int p = 64; p < 96; ++p) h_scores[p] = f2u(9.0f);
            d_scores.upload(h_scores, stream);

            std::vector<int32_t> sb96(CL_TOPK, 0);
            for (int i = 0; i < 96; ++i) sb96[i] = i;
            d_sb.upload(sb96, stream);
            d_sc.upload(std::vector<int32_t>{96}, stream);

            tiered_cache::launch_promote_kv(
                stream, cl_view, cl_scratch,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                1, 1, static_cast<int>(CL_VIRT_BLKS), CL_NKV, CL_BLOCK, CL_CR, CL_TOPK, true,
                d_scores.as<uint32_t>(), CL_MAX_POOLS, 0);
            check_cuda(cudaStreamSynchronize(stream), "sync cl phase 3");

            std::vector<int32_t> v2g(96);
            check_cuda(cudaMemcpy(v2g.data(), cl_view.virt_to_gpu, 96 * sizeof(int32_t), cudaMemcpyDeviceToHost), "dl cl v2g");
            for (int p = 0; p < 32; ++p) require(v2g[p] >= 0, "hot pools 0..31 must stay GPU-hot");
            for (int p = 32; p < 64; ++p) require(v2g[p] == -1, "low-score cold pools 32..63 must be skipped by cache_bonus");
            for (int p = 64; p < 96; ++p) require(v2g[p] >= 0, "high-score cold pools 64..95 must be promoted");

            // Attention over ALL 96 pools (hot + promoted + skipped cold) must be exact via zero-copy Host reads!
            std::vector<fp16> q1(CL_NH * HEAD_DIM);
            for (auto& x : q1) x = __float2half(dist(rng));
            DevBuf d_q1, d_out1;
            d_q1.upload(q1, stream);
            d_out1.alloc(CL_NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, true, 4><<<dim3(1, CL_NH / 8, 1), 256, 0, stream>>>(
                d_q1.as<fp16>(), cl_view.gpu_k, cl_view.gpu_v,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out1.as<fp16>(), nullptr,
                1, CL_NH, CL_NKV, CL_BLOCK, CL_VIRT_BLKS, CL_CR, CL_TOPK,
                cl_view.host_k, cl_view.host_v, cl_view.virt_to_gpu, CL_ST);
            check_cuda(cudaStreamSynchronize(stream), "sync cl phase 3 attn");
            auto got1 = d_out1.download<fp16>(CL_NH * HEAD_DIM, stream);
            std::vector<int32_t> sc96 = {96};
            auto ref1 = ref_attention(
                q1, static_cast<const QuantTileD256*>(cl_layer.host_k_ptr),
                static_cast<const QuantTileD256*>(cl_layer.host_v_ptr),
                {0u, 1u}, {static_cast<uint32_t>(NW)}, bt, &sb96, &sc96,
                CL_NH, CL_NKV, CL_BLOCK, CL_VIRT_BLKS, CL_CR, CL_TOPK, CL_ST);
            float err_cl = compare_fp16_to_ref(got1, ref1);
            require(err_cl < 2e-3f, "skipped-cold zero-copy attention max_err=" + std::to_string(err_cl));
        }

        // Phase 4: Recovery under low miss load (0 cold misses <= 64) -> decays cleanly back to 0.0f!
        {
            std::vector<int32_t> sb32(CL_TOPK, 0);
            for (int i = 0; i < 32; ++i) sb32[i] = i; // all 32 already GPU-hot
            d_sb.upload(sb32, stream);
            d_sc.upload(std::vector<int32_t>{32}, stream);
            for (int step = 0; step < 40; ++step) {
                tiered_cache::launch_promote_kv(
                    stream, cl_view, cl_scratch,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                    1, 1, static_cast<int>(CL_VIRT_BLKS), CL_NKV, CL_BLOCK, CL_CR, CL_TOPK, true);
            }
            check_cuda(cudaStreamSynchronize(stream), "sync cl phase 4");
            require(read_bonus() == 0.0f, "cache_bonus must decay cleanly back to 0.0f under low miss load");
        }
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS] Test 9: Fusion Point 1 Parity (block_size=16/32, spb=1/4/8) & Fusion Point 2 (WithCacheBonus 3-kernel parity + closed-loop adaptive cache_bonus)\n");
}

// ============================================================================
// Test 10: Topology-Driven Async Cross-Layer Prefetch & CUDA Graph Fork/Join
// ============================================================================
__global__ void test_prefetch_dummy_compute_kernel(float* __restrict__ buf, int n, int iters) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = buf[i];
    for (int k = 0; k < iters; ++k) {
        x = fmaf(x, 0.9999f, 0.0001f);
    }
    buf[i] = x;
}

void test_async_cross_layer_prefetch() {
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create test10 stream");

    // ------------------------------------------------------------------------
    // Part A: Topology-Driven Trigger Map (Hybrid 3:1 vs Uniform Full-Attention)
    // ------------------------------------------------------------------------
    {
        uint64_t qwen4_mask = 0ULL;
        for (int l = 0; l < 40; ++l) {
            if ((l % 4) == 3) qwen4_mask |= (1ULL << l);
        }
        const auto hybrid_topo = sparse_index::LayerTopologyDesc::from_mask(qwen4_mask, 40, 32768u);
        tiered_prefetch::TieredPrefetchEngine pf_hybrid;
        pf_hybrid.init(hybrid_topo, 4, 128, 512, 2051, 8192);
        require(pf_hybrid.active(), "hybrid 3:1 topology must activate TieredPrefetchEngine");
        require(pf_hybrid.prefetch_stream != nullptr, "prefetch_stream must be created for hybrid topology");
        for (int l = 0; l < 40; ++l) {
            const int expected = ((l % 4) == 0) ? (l / 4) : -1;
            require(pf_hybrid.trigger_kv_for_layer(l) == expected,
                    "hybrid trigger_kv_for_layer mismatch at layer " + std::to_string(l));
        }
        for (int k = 0; k < 10; ++k) {
            require(pf_hybrid.has_async_trigger_for_kv(k), "hybrid KV layer must have async trigger");
        }

        const uint8_t uniform_flags[4] = {1u, 1u, 1u, 1u};
        const auto uniform_topo = sparse_index::LayerTopologyDesc::from_flags(uniform_flags, 4, 32768u);
        tiered_prefetch::TieredPrefetchEngine pf_uniform;
        pf_uniform.init(uniform_topo, 4, 128, 512, 2051, 8192);
        require(!pf_uniform.active() && pf_uniform.prefetch_stream == nullptr,
                "uniform full-attention topology must cleanly no-op with zero overhead");
        for (int l = 0; l < 4; ++l) {
            require(pf_uniform.trigger_kv_for_layer(l) == -1, "uniform topology must return -1 trigger");
        }
    }

    // ------------------------------------------------------------------------
    // Part B & C: 1M Sub-Block Tiered Cache (slot_tokens=4) — Reset Safety,
    //             Overlapped Async Prefetch vs Sync Parity, and 4x CUDA Graph Fork/Join
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t MAX_SEQ = 1048576u;
        constexpr uint32_t BLOCK_SIZE = 16u;
        constexpr uint32_t SLOT_TOKENS = 4u;
        constexpr uint32_t SUB_PER_BLOCK = BLOCK_SIZE / SLOT_TOKENS; // 4
        constexpr uint32_t NUM_VIRT_BLOCKS = MAX_SEQ / BLOCK_SIZE;   // 65,536
        constexpr uint32_t GPU_HOT_BLOCKS = 2048u;                   // 32K hot tokens (8,192 sub-slots)
        constexpr uint32_t NUM_VIRT_SLOTS = NUM_VIRT_BLOCKS * SUB_PER_BLOCK; // 262,144
        constexpr uint32_t GPU_HOT_SLOTS = GPU_HOT_BLOCKS * SUB_PER_BLOCK;   // 8,192
        constexpr uint32_t NH = 16u, NKV = 2u, CR = 4u, TOPK = 512u;
        constexpr uint32_t NUM_POOLS = MAX_SEQ / CR;                 // 262,144
        constexpr int IDX_H = 4, IDX_DK = 128;
        constexpr int QSA_THRESH = static_cast<int>(CR * TOPK + CR - 1u); // 2051
        constexpr int PARTITIONS = 16;

        tiered_cache::TieredKvLayer layer_async, layer_sync;
        layer_async.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        layer_sync.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        const auto view_async = layer_async.view();
        const auto view_sync = layer_sync.view();

        tiered_cache::TieredPromoteScratch sync_scratch;
        sync_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);

        // 4-layer 3:1 hybrid block: layers 0..2 non-KV -> triggers KV layer 0 at layer 0, consumes at layer 3.
        const auto topo = sparse_index::LayerTopologyDesc::from_mask(0b1000ULL, 4, 32768u);
        tiered_prefetch::TieredPrefetchEngine pf;
        pf.init(topo, IDX_H, IDX_DK, static_cast<int>(TOPK), QSA_THRESH, static_cast<int>(GPU_HOT_SLOTS));
        pf.grow_pool(4, stream);
        pf.ensure_step_scratch(4, static_cast<int>(NUM_POOLS));
        require(pf.trigger_kv_for_layer(0) == 0 && pf.has_async_trigger_for_kv(0),
                "4-layer hybrid topology must trigger KV layer 0 at layer 0");

        // Permuted 65,536-block table spanning the entire 1M virtual space.
        std::vector<int32_t> bt(NUM_VIRT_BLOCKS);
        for (uint32_t b = 0; b < NUM_VIRT_BLOCKS; ++b) {
            bt[b] = static_cast<int32_t>((b * 16381u + 7919u) & (NUM_VIRT_BLOCKS - 1u));
        }
        auto pool_to_virt_sub = [&](int32_t p) -> int32_t {
            return (bt[static_cast<uint32_t>(p) >> 2] << 2) | (p & 3);
        };

        // Craft 4 disjoint 512-pool groups spanning all 4 quarters of the 1M pool space.
        // Group g encodes FP8 E4M3 1.0f at channel g (scale=8.0f), so query Q_g selects group g deterministically.
        std::vector<std::vector<int32_t>> groups(4, std::vector<int32_t>(TOPK));
        for (int g = 0; g < 4; ++g) {
            for (uint32_t i = 0; i < TOPK; ++i) {
                groups[g][i] = static_cast<int32_t>(g * 65536u + i * 125u + static_cast<uint32_t>(g));
            }
        }
        std::vector<int32_t> init_pools;
        init_pools.reserve(4 * TOPK + 8);
        for (int g = 0; g < 4; ++g) {
            init_pools.insert(init_pools.end(), groups[g].begin(), groups[g].end());
        }
        // Active tail pools near 1M end (contexts 1048565..1048575 -> pools 262141..262143).
        for (int32_t tp = 262140; tp <= 262143; ++tp) init_pools.push_back(tp);
        std::sort(init_pools.begin(), init_pools.end());
        init_pools.erase(std::unique(init_pools.begin(), init_pools.end()), init_pools.end());

        // Populate 8-bit FP8 E4M3 SparseIndexStore (262,144 pools x 128 dims).
        sparse_index::SparseIndexStore qsa_store;
        qsa_store.alloc(NUM_POOLS, IDX_DK);
        {
            std::vector<uint8_t> h_k(static_cast<size_t>(NUM_POOLS) * IDX_DK, 0u);
            std::vector<fp16> h_s(NUM_POOLS, __float2half_rn(0.0f));
            const uint8_t fp8_one = static_cast<uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
            for (int g = 0; g < 4; ++g) {
                for (int32_t p : groups[g]) {
                    const size_t slot = static_cast<size_t>(pool_to_virt_sub(p));
                    h_k[slot * IDX_DK + g] = fp8_one;
                    h_s[slot] = __float2half_rn(8.0f);
                }
            }
            check_cuda(cudaMemcpyAsync(qsa_store.data, h_k.data(), qsa_store.data_bytes, cudaMemcpyHostToDevice, stream), "ul t10 k");
            check_cuda(cudaMemcpyAsync(qsa_store.scales, h_s.data(), qsa_store.scales_bytes, cudaMemcpyHostToDevice, stream), "ul t10 s");
        }

        // Write identical real INT4 KV tiles into both layer_async and layer_sync.
        std::vector<uint32_t> write_pos;
        std::vector<int32_t> write_slots;
        write_pos.reserve(init_pools.size() * CR);
        write_slots.reserve(init_pools.size() * CR);
        for (int32_t p : init_pools) {
            for (uint32_t off = 0; off < CR; ++off) {
                const uint32_t pos = static_cast<uint32_t>(p) * CR + off;
                write_pos.push_back(pos);
                write_slots.push_back(bt[pos / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) + static_cast<int32_t>(pos % BLOCK_SIZE));
            }
        }
        const int W = static_cast<int>(write_pos.size());
        std::mt19937 rng(409010);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<fp16> qg(static_cast<size_t>(W) * NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr(static_cast<size_t>(W) * NKV * HEAD_DIM);
        std::vector<fp16> vr(static_cast<size_t>(W) * NKV * HEAD_DIM);
        for (auto& x : kr) x = __float2half(dist(rng));
        for (auto& x : vr) x = __float2half(dist(rng));
        std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(2048, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> rope_pos(write_pos.size());
        for (size_t i = 0; i < write_pos.size(); ++i) rope_pos[i] = write_pos[i] & 2047u;
        {
            DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
            d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
            d_nw.upload(norm_w, stream); d_cos.upload(cos_h, stream); d_sin.upload(sin_h, stream);
            d_pos.upload(rope_pos, stream); d_sl.upload(write_slots, stream);
            d_qo.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));
            d_go.alloc(static_cast<size_t>(W) * NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(W, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                d_qo.as<fp16>(), d_go.as<fp16>(),
                d_nw.as<fp16>(), d_nw.as<fp16>(),
                d_cos.as<fp16>(), d_sin.as<fp16>(),
                d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
                view_async.gpu_k, view_async.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                view_async.host_k, view_async.host_v, view_async.virt_to_gpu, SLOT_TOKENS);
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(W, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                d_qo.as<fp16>(), d_go.as<fp16>(),
                d_nw.as<fp16>(), d_nw.as<fp16>(),
                d_cos.as<fp16>(), d_sin.as<fp16>(),
                d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
                view_sync.gpu_k, view_sync.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                view_sync.host_k, view_sync.host_v, view_sync.virt_to_gpu, SLOT_TOKENS);
            check_cuda(cudaGetLastError(), "test10 write tiered kv");
        }

        auto make_idx_q = [&](int g) {
            std::vector<fp16> q(static_cast<size_t>(IDX_H) * IDX_DK, __float2half(0.0f));
            for (int h = 0; h < IDX_H; ++h) q[static_cast<size_t>(h) * IDX_DK + g] = __float2half(1.0f);
            return q;
        };

        auto verify_bijection = [&](const tiered_cache::TieredKvLayerView& v, const char* tag) {
            std::vector<int32_t> h_v2g(NUM_VIRT_SLOTS);
            std::vector<int32_t> h_g2v(GPU_HOT_SLOTS);
            check_cuda(cudaMemcpy(h_v2g.data(), v.virt_to_gpu, h_v2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "t10 dl v2g");
            check_cuda(cudaMemcpy(h_g2v.data(), v.gpu_to_virt, h_g2v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "t10 dl g2v");
            for (uint32_t g = 0; g < GPU_HOT_SLOTS; ++g) {
                int32_t vs = h_g2v[g];
                if (vs >= 0) {
                    require(static_cast<uint32_t>(vs) < NUM_VIRT_SLOTS && h_v2g[vs] == static_cast<int32_t>(g),
                            std::string(tag) + ": g2v/v2g bijection broken");
                } else {
                    require(vs == -1, std::string(tag) + ": invalid g2v sentinel");
                }
            }
            for (uint32_t vs = 0; vs < NUM_VIRT_SLOTS; ++vs) {
                int32_t g = h_v2g[vs];
                if (g >= 0) {
                    require(static_cast<uint32_t>(g) < GPU_HOT_SLOTS && h_g2v[g] == static_cast<int32_t>(vs),
                            std::string(tag) + ": v2g/g2v bijection broken");
                } else {
                    require(g == -1, std::string(tag) + ": invalid v2g sentinel");
                }
            }
            return h_v2g;
        };

        std::vector<fp16> attn_q(NH * HEAD_DIM);
        for (auto& x : attn_q) x = __float2half(dist(rng));

        DevBuf d_bt, d_qs, d_ctx, d_slots, d_resets, d_idx_q, d_attn_q;
        DevBuf d_scores, d_sb, d_sc, d_out_async, d_out_sync, d_partials, d_dummy;
        d_bt.upload(bt, stream);
        d_qs.upload(std::vector<uint32_t>{0u, 1u}, stream);
        d_ctx.upload(std::vector<uint32_t>{1048565u}, stream);
        d_slots.upload(std::vector<int32_t>{0}, stream);
        d_resets.upload(std::vector<uint8_t>{0u}, stream);
        d_idx_q.upload(make_idx_q(0), stream);
        d_attn_q.upload(attn_q, stream);
        d_scores.alloc(static_cast<size_t>(NUM_POOLS) * sizeof(uint32_t));
        d_sb.alloc(static_cast<size_t>(TOPK) * sizeof(int32_t));
        d_sc.alloc(sizeof(int32_t));
        d_out_async.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_out_sync.alloc(NH * HEAD_DIM * sizeof(fp16));
        d_partials.alloc(static_cast<size_t>(NH) * PARTITIONS * sizeof(Partial256));
        d_dummy.upload(std::vector<float>(4096, 1.0f), stream);

        // 1. Verify sequence reset clears prev_idx_q_valid (zero cross-request leak).
        pf.save_prev_idx_q(stream, 0, d_idx_q.as<fp16>(), d_qs.as<uint32_t>(), d_slots.as<int32_t>(), 1);
        check_cuda(cudaStreamSynchronize(stream), "sync t10 save");
        uint8_t valid_flag = 0u;
        check_cuda(cudaMemcpy(&valid_flag, pf.prev_idx_q_valid, sizeof(uint8_t), cudaMemcpyDeviceToHost), "dl valid 1");
        require(valid_flag == 1u, "save_prev_idx_q must mark prev_idx_q_valid=1");

        d_resets.upload(std::vector<uint8_t>{1u}, stream);
        pf.clear_reset_slots(stream, d_slots.as<int32_t>(), d_resets.as<uint8_t>(), 1);
        // Trigger prefetch while reset=1: must NOT promote group 0 cold sub-slots!
        pf.trigger_async_prefetch(
            stream, 0, view_async, qsa_store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_slots.as<int32_t>(), d_resets.as<uint8_t>(),
            1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
            NKV, BLOCK_SIZE, CR, false);
        pf.wait_ready(stream, 0);
        check_cuda(cudaStreamSynchronize(stream), "sync t10 reset");
        check_cuda(cudaMemcpy(&valid_flag, pf.prev_idx_q_valid, sizeof(uint8_t), cudaMemcpyDeviceToHost), "dl valid 0");
        require(valid_flag == 0u, "seq_reset must clear prev_idx_q_valid to 0");
        {
            auto v2g = verify_bijection(view_async, "after reset");
            for (int32_t p : groups[0]) {
                require(v2g[pool_to_virt_sub(p)] == -1, "reset sequence must not leak stale prev_idx_q prefetch");
            }
        }

        // 2. Step 1 populates prev_idx_q (group 0); Step 2 triggers async prefetch overlapped with
        //    dummy compute on compute_stream, joins at L_target, and matches sync promote + CPU ref.
        d_resets.upload(std::vector<uint8_t>{0u}, stream);
        d_idx_q.upload(make_idx_q(0), stream);
        pf.save_prev_idx_q(stream, 0, d_idx_q.as<fp16>(), d_qs.as<uint32_t>(), d_slots.as<int32_t>(), 1);

        // Step 2: test BOTH exact hit (Q_0) and shifted query (Q_1, lossless Mapped Host fallback!).
        for (int step_q : {0, 1}) {
            d_idx_q.upload(make_idx_q(step_q), stream);
            const uint32_t cur_ctx = 1048566u + static_cast<uint32_t>(step_q);
            d_ctx.upload(std::vector<uint32_t>{cur_ctx}, stream);

            // Async path: L_trigger fork -> dummy compute overlap -> L_target join -> unbiased select -> attention
            pf.clear_reset_slots(stream, d_slots.as<int32_t>(), d_resets.as<uint8_t>(), 1);
            pf.trigger_async_prefetch(
                stream, 0, view_async, qsa_store.view(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_slots.as<int32_t>(), d_resets.as<uint8_t>(),
                1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
                NKV, BLOCK_SIZE, CR, false);
            test_prefetch_dummy_compute_kernel<<<16, 256, 0, stream>>>(d_dummy.as<float>(), 4096, 64);
            pf.wait_ready(stream, 0);
            pf.save_prev_idx_q(stream, 0, d_idx_q.as<fp16>(), d_qs.as<uint32_t>(), d_slots.as<int32_t>(), 1);
            sparse_index::QsaIndexedSelector::select(
                stream, d_idx_q.as<fp16>(), qsa_store.view(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_scores.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                1, 1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
                BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, 1, false);
            qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, 4><<<dim3(1, NH / 8, PARTITIONS), 256, 0, stream>>>(
                d_attn_q.as<fp16>(), view_async.gpu_k, view_async.gpu_v,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out_async.as<fp16>(), d_partials.as<Partial256>(),
                1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
                view_async.host_k, view_async.host_v, view_async.virt_to_gpu, SLOT_TOKENS);
            qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
                d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                d_sc.as<int32_t>(), d_out_async.as<fp16>(), 1, PARTITIONS);

            // Sync baseline path on layer_sync
            tiered_cache::launch_promote_kv(
                stream, view_sync, sync_scratch,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                1, 1, static_cast<int>(NUM_VIRT_BLOCKS), NKV, BLOCK_SIZE, CR, TOPK, true);
            qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, 4><<<dim3(1, NH / 8, PARTITIONS), 256, 0, stream>>>(
                d_attn_q.as<fp16>(), view_sync.gpu_k, view_sync.gpu_v,
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                d_out_sync.as<fp16>(), d_partials.as<Partial256>(),
                1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
                view_sync.host_k, view_sync.host_v, view_sync.virt_to_gpu, SLOT_TOKENS);
            qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
                d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                d_sc.as<int32_t>(), d_out_sync.as<fp16>(), 1, PARTITIONS);
            check_cuda(cudaStreamSynchronize(stream), "sync t10 step parity");

            auto v2g = verify_bijection(view_async, "step2 async");
            if (step_q == 0) {
                for (int32_t p : groups[0]) {
                    require(v2g[pool_to_virt_sub(p)] >= 0, "group 0 pools must be promoted GPU-hot asynchronously");
                }
            }

            auto got_async = d_out_async.download<fp16>(NH * HEAD_DIM, stream);
            auto got_sync = d_out_sync.download<fp16>(NH * HEAD_DIM, stream);
            for (size_t i = 0; i < got_async.size(); ++i) {
                require(perfuse_test::half_to_bits(got_async[i]) == perfuse_test::half_to_bits(got_sync[i]),
                        "async prefetch attention must be bit-exact with synchronous promote");
            }
            auto sel_got = d_sb.download<int32_t>(TOPK, stream);
            std::vector<int32_t> sc_got = {static_cast<int32_t>(TOPK)};
            auto ref = ref_attention(
                attn_q,
                static_cast<const QuantTileD256*>(layer_async.host_k_ptr),
                static_cast<const QuantTileD256*>(layer_async.host_v_ptr),
                {0u, 1u}, {cur_ctx}, bt, &sel_got, &sc_got,
                NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK, SLOT_TOKENS);
            const float err = compare_fp16_to_ref(got_async, ref);
            require(err < 2e-3f, "step2 async prefetch ref max_err=" + std::to_string(err));
        }

        // 3. CUDA Graph capture & 4x multi-replay of full cross-stream fork/join!
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "t10 begin graph capture");
        pf.clear_reset_slots(stream, d_slots.as<int32_t>(), d_resets.as<uint8_t>(), 1);
        pf.trigger_async_prefetch(
            stream, 0, view_async, qsa_store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_slots.as<int32_t>(), d_resets.as<uint8_t>(),
            1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
            NKV, BLOCK_SIZE, CR, false);
        test_prefetch_dummy_compute_kernel<<<16, 256, 0, stream>>>(d_dummy.as<float>(), 4096, 64);
        pf.wait_ready(stream, 0);
        pf.save_prev_idx_q(stream, 0, d_idx_q.as<fp16>(), d_qs.as<uint32_t>(), d_slots.as<int32_t>(), 1);
        sparse_index::QsaIndexedSelector::select(
            stream, d_idx_q.as<fp16>(), qsa_store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_scores.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            1, 1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
            BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, 1, false);
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, true, true, 4><<<dim3(1, NH / 8, PARTITIONS), 256, 0, stream>>>(
            d_attn_q.as<fp16>(), view_async.gpu_k, view_async.gpu_v,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out_async.as<fp16>(), d_partials.as<Partial256>(),
            1, NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK,
            view_async.host_k, view_async.host_v, view_async.virt_to_gpu, SLOT_TOKENS);
        qwen4_kv::merge_d256_kernel<true, true><<<dim3(NH, 1), 256, 0, stream>>>(
            d_partials.as<Partial256>(), d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
            d_sc.as<int32_t>(), d_out_async.as<fp16>(), 1, PARTITIONS);
        check_cuda(cudaStreamEndCapture(stream, &graph), "t10 end graph capture (must have zero unjoined branches)");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "t10 instantiate fork/join graph");

        uint32_t prev_epoch = 0u;
        check_cuda(cudaMemcpy(&prev_epoch, view_async.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "dl ep0");

        // prev_idx_q currently holds Q_1 (saved at end of Part B).
        // Replays advance through Q_1 -> Q_2 -> Q_2 -> Q_3 while growing ctx_len 1048568..1048571.
        const int replay_groups[4] = {1, 2, 2, 3};
        for (int rep = 0; rep < 4; ++rep) {
            const uint32_t rep_ctx = 1048568u + static_cast<uint32_t>(rep);
            for (auto& x : attn_q) x = __float2half(dist(rng));
            d_attn_q.upload(attn_q, stream);
            d_idx_q.upload(make_idx_q(replay_groups[rep]), stream);
            d_ctx.upload(std::vector<uint32_t>{rep_ctx}, stream);

            check_cuda(cudaGraphLaunch(exec, stream), "t10 graph replay");
            check_cuda(cudaStreamSynchronize(stream), "t10 sync graph replay");

            uint32_t cur_ep = 0u;
            check_cuda(cudaMemcpy(&cur_ep, view_async.cur_epoch, sizeof(uint32_t), cudaMemcpyDeviceToHost), "dl ep");
            require(cur_ep == prev_epoch + 1u, "graph replay must advance tiered cur_epoch by +1");
            prev_epoch = cur_ep;

            auto v2g = verify_bijection(view_async, "graph replay");
            if (rep == 0 || rep == 2) {
                for (int32_t p : groups[replay_groups[rep]]) {
                    require(v2g[pool_to_virt_sub(p)] >= 0,
                            "predicted group must be GPU-hot after fork/join graph replay " + std::to_string(rep));
                }
            }
            auto got = d_out_async.download<fp16>(NH * HEAD_DIM, stream);
            auto sel_got = d_sb.download<int32_t>(TOPK, stream);
            std::vector<int32_t> sc_got = {static_cast<int32_t>(TOPK)};
            auto ref = ref_attention(
                attn_q,
                static_cast<const QuantTileD256*>(layer_async.host_k_ptr),
                static_cast<const QuantTileD256*>(layer_async.host_v_ptr),
                {0u, 1u}, {rep_ctx}, bt, &sel_got, &sc_got,
                NH, NKV, BLOCK_SIZE, NUM_VIRT_BLOCKS, CR, TOPK, SLOT_TOKENS);
            const float err = compare_fp16_to_ref(got, ref);
            require(err < 2e-3f, "graph replay " + std::to_string(rep) + " max_err=" + std::to_string(err));
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    // ------------------------------------------------------------------------
    // Part D: Multi-Sequence (B=4) Concurrent Prefetch with Mixed Dense/Sparse
    //         Contexts, Pool Growth, and Sequence Slot Reuse
    // ------------------------------------------------------------------------
    {
        constexpr int B = 4;
        constexpr uint32_t BLOCK_SIZE = 16u, SLOT_TOKENS = 4u, SUB_PER_BLOCK = 4u;
        constexpr uint32_t MAX_BLKS_PER_SEQ = 256u; // 4,096 tokens per seq
        constexpr uint32_t NUM_VIRT_BLOCKS = B * MAX_BLKS_PER_SEQ; // 1,024 blocks (disjoint per seq)
        constexpr uint32_t GPU_HOT_BLOCKS = 384u;                  // 1,536 GPU sub-slots
        constexpr uint32_t NUM_VIRT_SLOTS = NUM_VIRT_BLOCKS * SUB_PER_BLOCK;
        constexpr uint32_t GPU_HOT_SLOTS = GPU_HOT_BLOCKS * SUB_PER_BLOCK;
        constexpr uint32_t NH = 16u, NKV = 2u, CR = 4u, TOPK = 128u;
        constexpr int IDX_H = 4, IDX_DK = 128;
        constexpr int QSA_THRESH = static_cast<int>(CR * TOPK + CR - 1u); // 515
        constexpr int MAX_POOLS_PER_SEQ = static_cast<int>(MAX_BLKS_PER_SEQ * (BLOCK_SIZE / CR)); // 1024
        constexpr uint32_t TOTAL_POOLS = NUM_VIRT_BLOCKS * (BLOCK_SIZE / CR);

        tiered_cache::TieredKvLayer layer_b4;
        layer_b4.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream, SLOT_TOKENS);
        const auto tv = layer_b4.view();

        const auto topo = sparse_index::LayerTopologyDesc::from_mask(0b1000ULL, 4, 32768u);
        tiered_prefetch::TieredPrefetchEngine pf;
        pf.init(topo, IDX_H, IDX_DK, static_cast<int>(TOPK), QSA_THRESH, static_cast<int>(GPU_HOT_SLOTS));
        // Exercise dynamic grow_pool (2 -> 6) and ensure_step_scratch (1 -> 4).
        pf.grow_pool(2, stream);
        pf.ensure_step_scratch(1, MAX_POOLS_PER_SEQ);
        pf.grow_pool(6, stream);
        pf.ensure_step_scratch(B, MAX_POOLS_PER_SEQ);

        // Disjoint physical blocks per sequence so assertions per sequence are unambiguous.
        std::vector<int32_t> bt(static_cast<size_t>(B) * MAX_BLKS_PER_SEQ, 0);
        for (int s = 0; s < B; ++s) {
            for (uint32_t lb = 0; lb < MAX_BLKS_PER_SEQ; ++lb) {
                bt[static_cast<size_t>(s) * MAX_BLKS_PER_SEQ + lb] =
                    static_cast<int32_t>(s * MAX_BLKS_PER_SEQ + ((lb * 17u + 3u) & (MAX_BLKS_PER_SEQ - 1u)));
            }
        }
        auto seq_pool_virt_sub = [&](int s, int p) -> int32_t {
            const int pb = bt[static_cast<size_t>(s) * MAX_BLKS_PER_SEQ + static_cast<size_t>(p >> 2)];
            return (pb << 2) | (p & 3);
        };

        // Populate FP8 E4M3 SparseIndexStore: for each seq s, logical pools 200..327 score high on channel s.
        sparse_index::SparseIndexStore qsa_store;
        qsa_store.alloc(TOTAL_POOLS, IDX_DK);
        {
            std::vector<uint8_t> h_k(static_cast<size_t>(TOTAL_POOLS) * IDX_DK, 0u);
            std::vector<fp16> h_s(TOTAL_POOLS, __float2half_rn(0.0f));
            const uint8_t fp8_one = static_cast<uint8_t>(__nv_cvt_float_to_fp8(1.0f, __NV_SATFINITE, __NV_E4M3));
            for (int s = 0; s < B; ++s) {
                for (int p = 200; p < 200 + static_cast<int>(TOPK); ++p) {
                    const size_t vs = static_cast<size_t>(seq_pool_virt_sub(s, p));
                    h_k[vs * IDX_DK + s] = fp8_one;
                    h_s[vs] = __float2half_rn(8.0f);
                }
            }
            check_cuda(cudaMemcpyAsync(qsa_store.data, h_k.data(), qsa_store.data_bytes, cudaMemcpyHostToDevice, stream), "ul b4 k");
            check_cuda(cudaMemcpyAsync(qsa_store.scales, h_s.data(), qsa_store.scales_bytes, cudaMemcpyHostToDevice, stream), "ul b4 s");
        }

        // Write real INT4 KV tiles for all 4 sequences' physical blocks.
        const int total_slots = static_cast<int>(NUM_VIRT_BLOCKS * BLOCK_SIZE);
        std::mt19937 rng(40904);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<fp16> qg(static_cast<size_t>(total_slots) * NH * 2 * HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> kr(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
        std::vector<fp16> vr(static_cast<size_t>(total_slots) * NKV * HEAD_DIM);
        for (auto& x : kr) x = __float2half(dist(rng));
        for (auto& x : vr) x = __float2half(dist(rng));
        std::vector<fp16> norm_w(HEAD_DIM, __float2half(0.0f));
        std::vector<fp16> cos_h, sin_h;
        build_rope_tables(MAX_BLKS_PER_SEQ * BLOCK_SIZE, 64, 10000000.0f, cos_h, sin_h);
        std::vector<uint32_t> pos_all(static_cast<size_t>(total_slots));
        std::vector<int32_t> slot_all(static_cast<size_t>(total_slots));
        for (int i = 0; i < total_slots; ++i) {
            pos_all[i] = static_cast<uint32_t>(i % (MAX_BLKS_PER_SEQ * BLOCK_SIZE));
            slot_all[i] = i;
        }
        {
            DevBuf d_qg, d_kr, d_vr, d_qo, d_go, d_nw, d_cos, d_sin, d_pos, d_sl;
            d_qg.upload(qg, stream); d_kr.upload(kr, stream); d_vr.upload(vr, stream);
            d_nw.upload(norm_w, stream); d_cos.upload(cos_h, stream); d_sin.upload(sin_h, stream);
            d_pos.upload(pos_all, stream); d_sl.upload(slot_all, stream);
            d_qo.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));
            d_go.alloc(static_cast<size_t>(total_slots) * NH * HEAD_DIM * sizeof(fp16));
            qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(total_slots, NH + NKV), HEAD_DIM, 0, stream>>>(
                d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                d_qo.as<fp16>(), d_go.as<fp16>(),
                d_nw.as<fp16>(), d_nw.as<fp16>(),
                d_cos.as<fp16>(), d_sin.as<fp16>(),
                d_pos.as<uint32_t>(), d_sl.as<int32_t>(),
                tv.gpu_k, tv.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                tv.host_k, tv.host_v, tv.virt_to_gpu, SLOT_TOKENS);
            check_cuda(cudaGetLastError(), "b4 write kv");
        }

        // Mixed contexts:
        //   seq 0 (slot 4): long sparse ctx=3200, valid prev_idx_q -> async prefetches pools 200..327
        //   seq 1 (slot 1): short dense ctx=256 (<= 515)           -> dense fallback promotes sub-slots 0..63
        //   seq 2 (slot 2): long sparse ctx=3200, reset=1          -> cleared, NO dense scan, lossless Mapped Host
        //   seq 3 (slot 5): long sparse ctx=2400, valid prev_idx_q -> async prefetches pools 200..327
        const std::vector<uint32_t> qs = {0u, 1u, 2u, 3u, 4u};
        const std::vector<uint32_t> ctx = {3200u, 256u, 3200u, 2400u};
        const std::vector<int32_t> seq_slots = {4, 1, 2, 5};
        const std::vector<uint8_t> seq_resets = {0u, 0u, 1u, 0u};

        std::vector<fp16> h_idx_q(static_cast<size_t>(B) * IDX_H * IDX_DK, __float2half(0.0f));
        for (int s = 0; s < B; ++s) {
            for (int h = 0; h < IDX_H; ++h) {
                h_idx_q[(static_cast<size_t>(s) * IDX_H + h) * IDX_DK + s] = __float2half(1.0f);
            }
        }
        std::vector<fp16> h_attn_q(static_cast<size_t>(B) * NH * HEAD_DIM);
        for (auto& x : h_attn_q) x = __float2half(dist(rng));

        DevBuf d_bt, d_qs, d_ctx, d_slots, d_resets, d_idx_q, d_attn_q, d_scores, d_sb, d_sc, d_out;
        d_bt.upload(bt, stream); d_qs.upload(qs, stream); d_ctx.upload(ctx, stream);
        d_slots.upload(seq_slots, stream); d_resets.upload(seq_resets, stream);
        d_idx_q.upload(h_idx_q, stream); d_attn_q.upload(h_attn_q, stream);
        d_scores.alloc(static_cast<size_t>(B) * MAX_POOLS_PER_SEQ * sizeof(uint32_t));
        d_sb.alloc(static_cast<size_t>(B) * TOPK * sizeof(int32_t));
        d_sc.alloc(static_cast<size_t>(B) * sizeof(int32_t));
        d_out.alloc(static_cast<size_t>(B) * NH * HEAD_DIM * sizeof(fp16));

        // Seed prev_idx_q for ALL 4 slots first (including slot 2, which will be reset!).
        pf.save_prev_idx_q(stream, 0, d_idx_q.as<fp16>(), d_qs.as<uint32_t>(), d_slots.as<int32_t>(), B);

        // Run async prefetch + attention with B=4 (MMA path enabled on sm_80+!).
        pf.clear_reset_slots(stream, d_slots.as<int32_t>(), d_resets.as<uint8_t>(), B);
        pf.trigger_async_prefetch(
            stream, 0, tv, qsa_store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_slots.as<int32_t>(), d_resets.as<uint8_t>(),
            B, static_cast<int>(MAX_BLKS_PER_SEQ), MAX_POOLS_PER_SEQ,
            NKV, BLOCK_SIZE, CR, true);
        pf.wait_ready(stream, 0);

        sparse_index::QsaIndexedSelector::select(
            stream, d_idx_q.as<fp16>(), qsa_store.view(),
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_scores.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            B, B, static_cast<int>(MAX_BLKS_PER_SEQ), MAX_POOLS_PER_SEQ,
            BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, B, true);
        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, true, 4><<<dim3(B, NH / 8, 1), 256, 0, stream>>>(
            d_attn_q.as<fp16>(), tv.gpu_k, tv.gpu_v,
            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
            d_sb.as<int32_t>(), d_sc.as<int32_t>(),
            d_out.as<fp16>(), nullptr,
            B, NH, NKV, BLOCK_SIZE, MAX_BLKS_PER_SEQ, CR, TOPK,
            tv.host_k, tv.host_v, tv.virt_to_gpu, SLOT_TOKENS);
        check_cuda(cudaStreamSynchronize(stream), "sync b4 prefetch + attn");

        // Verify per-sequence residency invariants & bijection:
        std::vector<int32_t> h_v2g(NUM_VIRT_SLOTS), h_g2v(GPU_HOT_SLOTS);
        check_cuda(cudaMemcpy(h_v2g.data(), tv.virt_to_gpu, h_v2g.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "b4 v2g");
        check_cuda(cudaMemcpy(h_g2v.data(), tv.gpu_to_virt, h_g2v.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "b4 g2v");
        for (uint32_t g = 0; g < GPU_HOT_SLOTS; ++g) {
            if (h_g2v[g] >= 0) require(h_v2g[h_g2v[g]] == static_cast<int32_t>(g), "b4 bijection g2v");
        }
        // Seq 0 and Seq 3: predicted pools 200..327 must all be GPU-hot!
        for (int s : {0, 3}) {
            for (int p = 200; p < 200 + static_cast<int>(TOPK); ++p) {
                require(h_v2g[seq_pool_virt_sub(s, p)] >= 0, "b4 sparse seq predicted pool must be GPU-hot");
            }
        }
        // Seq 1 (short dense ctx=256): all 64 sub-slots must be promoted GPU-hot!
        for (int p = 0; p < 64; ++p) {
            require(h_v2g[seq_pool_virt_sub(1, p)] >= 0, "b4 dense seq sub-slots must be GPU-hot");
        }
        // Seq 2 (reset=1): pools 200..327 must stay cold (-1) because reset cleared prev_idx_q_valid!
        for (int p = 200; p < 200 + static_cast<int>(TOPK); ++p) {
            require(h_v2g[seq_pool_virt_sub(2, p)] == -1, "b4 reset seq must not prefetch stale pools");
        }

        // Verify exact attention accuracy across ALL 4 sequences (mix of GPU-hot & Mapped Host)!
        auto got_b4 = d_out.download<fp16>(static_cast<size_t>(B) * NH * HEAD_DIM, stream);
        auto sb_b4 = d_sb.download<int32_t>(static_cast<size_t>(B) * TOPK, stream);
        auto sc_b4 = d_sc.download<int32_t>(B, stream);
        auto ref_b4 = ref_attention(
            h_attn_q,
            static_cast<const QuantTileD256*>(layer_b4.host_k_ptr),
            static_cast<const QuantTileD256*>(layer_b4.host_v_ptr),
            qs, ctx, bt, &sb_b4, &sc_b4,
            NH, NKV, BLOCK_SIZE, MAX_BLKS_PER_SEQ, CR, TOPK, SLOT_TOKENS);
        const float err_b4 = compare_fp16_to_ref(got_b4, ref_b4);
        require(err_b4 < 2e-3f, "b4 mixed async prefetch attention max_err=" + std::to_string(err_b4));

        // Verify slot reuse invalidation (`invalidate_slot` clears prev_idx_q_valid for reused slot 4).
        pf.invalidate_slot(4, stream);
        check_cuda(cudaStreamSynchronize(stream), "sync invalidate_slot");
        std::vector<uint8_t> h_val(6, 0u);
        check_cuda(cudaMemcpy(h_val.data(), pf.prev_idx_q_valid, h_val.size() * sizeof(uint8_t), cudaMemcpyDeviceToHost), "dl b4 valid");
        require(h_val[4] == 0u && h_val[2] == 0u && h_val[5] == 1u,
                "invalidate_slot must clear reused slot 4 without disturbing slot 5");
    }

    cudaStreamDestroy(stream);
    std::printf("[PASS] Test 10: Topology-Driven Async Cross-Layer Prefetch, 4x CUDA Graph Fork/Join, and B=4 Mixed Sequence Reuse\n");
}

// ============================================================================
// Test 11: Phase 5 Model-Agnostic Adaptive Layer-Grouped Prefill
// ============================================================================

__global__ void t11_embed_streams_kernel(
    const uint32_t* __restrict__ tokens,
    float* __restrict__ streams,
    int T,
    int res_dim
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= res_dim) return;
    const uint32_t tok = tokens[t];
    const float phase = static_cast<float>((tok * 131u + static_cast<uint32_t>(d) * 17u) & 1023u) * 0.006135923f;
    streams[static_cast<size_t>(t) * res_dim + d] = 0.5f * sinf(phase) + 0.25f * cosf(phase * 1.7f);
}

__global__ void t11_ple_inject_kernel(
    const float* __restrict__ ple_delta,
    float* __restrict__ streams,
    int T,
    int res_dim
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= res_dim) return;
    streams[static_cast<size_t>(t) * res_dim + d] += ple_delta[static_cast<size_t>(t) * res_dim + d];
}

// Synthetic GDN recurrent layer: maintains per-channel exponential decay state across chunks.
__global__ void t11_gdn_layer_kernel(
    float* __restrict__ streams,
    float* __restrict__ rec_state,
    int T,
    int res_dim,
    int layer_idx,
    int seq_reset
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= res_dim) return;
    float st = (seq_reset != 0) ? 0.0f : rec_state[d];
    const float decay = 0.85f + 0.01f * static_cast<float>((layer_idx + d) & 7);
    const float gain = 0.12f * (1.0f + 0.05f * static_cast<float>((layer_idx * 3 + d) & 3));
    for (int t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * res_dim + d;
        const float x = streams[idx];
        st = decay * st + (1.0f - decay) * tanhf(x);
        streams[idx] = x + gain * st;
    }
    rec_state[d] = st;
}

// Synthetic linear projections for a QSA INT4 tiered KV attention layer.
__global__ void t11_kv_proj_inputs_kernel(
    const float* __restrict__ streams,
    fp16* __restrict__ qg,
    fp16* __restrict__ k_raw,
    fp16* __restrict__ v_raw,
    fp16* __restrict__ idx_qk,
    fp16* __restrict__ idx_q,
    int T,
    int res_dim,
    int NH,
    int NKV,
    int IDX_H,
    int IDX_DK,
    int layer_idx
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x; // 0..255 (HEAD_DIM)
    if (t >= T || d >= HEAD_DIM) return;
    const float* x = streams + static_cast<size_t>(t) * res_dim;
    const int base_idx = (d + layer_idx * 19) % res_dim;
    const int alt_idx = (d * 3 + layer_idx * 7 + 11) % res_dim;
    const float xv0 = x[base_idx];
    const float xv1 = x[alt_idx];

    for (int h = 0; h < NH; ++h) {
        const float s_q = 0.6f * xv0 + 0.3f * xv1 * (1.0f + 0.05f * static_cast<float>(h));
        const size_t qg_base = (static_cast<size_t>(t) * NH + h) * (2 * HEAD_DIM);
        qg[qg_base + d] = __float2half_rn(s_q);
        qg[qg_base + HEAD_DIM + d] = __float2half_rn(1.0f);
    }
    for (int kh = 0; kh < NKV; ++kh) {
        const size_t kv_off = (static_cast<size_t>(t) * NKV + kh) * HEAD_DIM + d;
        k_raw[kv_off] = __float2half_rn(0.55f * xv0 - 0.35f * xv1);
        v_raw[kv_off] = __float2half_rn(0.45f * xv1 + 0.25f * xv0);
    }
    if (d < IDX_DK) {
        for (int ih = 0; ih < IDX_H; ++ih) {
            const float iq = 0.7f * xv0 + 0.2f * static_cast<float>(ih + 1) * xv1;
            const fp16 iqh = __float2half_rn(iq);
            idx_qk[(static_cast<size_t>(t) * (IDX_H + 1) + ih) * IDX_DK + d] = iqh;
            idx_q[(static_cast<size_t>(t) * IDX_H + ih) * IDX_DK + d] = iqh;
        }
        idx_qk[(static_cast<size_t>(t) * (IDX_H + 1) + IDX_H) * IDX_DK + d] =
            __float2half_rn(0.65f * xv0 + 0.25f * xv1);
    }
}

__global__ void t11_attn_residual_kernel(
    const fp16* __restrict__ attn_out,
    float* __restrict__ streams,
    int T,
    int res_dim,
    int NH
) {
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    if (t >= T || d >= res_dim) return;
    float sum = 0.0f;
    for (int h = 0; h < NH; ++h) {
        sum += __half2float(attn_out[(static_cast<size_t>(t) * NH + h) * HEAD_DIM + (d % HEAD_DIM)]);
    }
    streams[static_cast<size_t>(t) * res_dim + d] += (0.20f / static_cast<float>(NH)) * sum;
}

__global__ void t11_final_logits_kernel(
    const float* __restrict__ last_stream,
    float* __restrict__ logits,
    int res_dim,
    int V
) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= V) return;
    float acc = 0.0f;
    for (int d = 0; d < res_dim; ++d) {
        const float w = 0.05f * sinf(static_cast<float>((v * 29 + d * 13) & 255) * 0.02454369f);
        acc = fmaf(last_stream[d], w, acc);
    }
    logits[v] = acc;
}

void test_adaptive_grouped_prefill() {
    // ------------------------------------------------------------------------
    // Part A: GroupedPrefillPlanner::plan Topology, K-Partitioning & RAM Budget
    // ------------------------------------------------------------------------
    {
        // 40-layer 3:1 hybrid (10 KV layers at 3,7,...,39), HC*H*4 = 32768 B/tok.
        uint64_t mask_3to1 = 0ULL;
        for (int l = 0; l < 40; ++l) {
            if ((l % 4) == 3) mask_3to1 |= (1ULL << l);
        }
        const auto topo_hybrid = sparse_index::LayerTopologyDesc::from_mask(mask_3to1, 40, 32768u);
        require(topo_hybrid.num_kv_layers == 10, "t11 hybrid topology kv count");

        constexpr int SINGLE_SLOTS = 16384; // 64K hot tokens at slot_tokens=4
        constexpr int SLOT_TOKENS = 4;
        constexpr uint64_t GIB = 1024ULL * 1024ULL * 1024ULL;

        // 1. Ineligible cases: non-tiered, non-QSA, fits in single-layer hot cache, or < 2 chunks.
        require(!grouped_prefill::GroupedPrefillPlanner::plan(
                    topo_hybrid, false, true, 0u, 262144u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB).eligible,
                "t11 non-tiered must be ineligible");
        require(!grouped_prefill::GroupedPrefillPlanner::plan(
                    topo_hybrid, true, false, 0u, 262144u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB).eligible,
                "t11 non-QSA must be ineligible");
        require(!grouped_prefill::GroupedPrefillPlanner::plan(
                    topo_hybrid, true, true, 0u, 65536u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB).eligible,
                "t11 prompt fitting single-layer GPU hot must be ineligible");
        require(!grouped_prefill::GroupedPrefillPlanner::plan(
                    topo_hybrid, true, true, 65536u, 512u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB).eligible,
                "t11 single chunk (< 2*chunk_size) must be ineligible");

        // 2. 256K tokens (need_slots = 65536, total_gpu_slots = 163840) -> K = 2, 5 groups, FP32 on 64 GiB RAM.
        const auto p_256k = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_hybrid, true, true, 0u, 262144u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB);
        require(p_256k.eligible, "t11 256K must be eligible");
        require(p_256k.max_kv_per_group == 2, "t11 256K K must be 2");
        require(p_256k.groups.size() == 5u, "t11 256K must partition into 5 groups");
        require(p_256k.staging_mode == grouped_prefill::ResidualStagingMode::Fp32, "t11 256K 64GiB selects FP32");
        for (size_t g = 0; g < p_256k.groups.size(); ++g) {
            require(p_256k.groups[g].l_start == g * 8u && p_256k.groups[g].l_end == (g + 1u) * 8u,
                    "t11 256K group layer range mismatch");
            require(p_256k.groups[g].kv_count == 2 && p_256k.groups[g].group_gpu_slots == 81920,
                    "t11 256K group kv slice mismatch");
        }

        // 3. 512K tokens (need_slots = 131072) -> K = 1, 10 groups; check FP32 / FP16 / tight-RAM decline.
        //    FP32 = 16 GiB, FP16 = 8 GiB.
        const auto p_512k_fp32 = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_hybrid, true, true, 0u, 524288u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 34ULL * GIB);
        require(p_512k_fp32.eligible && p_512k_fp32.max_kv_per_group == 1 &&
                p_512k_fp32.groups.size() == 10u &&
                p_512k_fp32.staging_mode == grouped_prefill::ResidualStagingMode::Fp32,
                "t11 512K 34GiB must pick K=1 FP32");

        const auto p_512k_fp16 = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_hybrid, true, true, 0u, 524288u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 32ULL * GIB + 1024);
        require(p_512k_fp16.eligible &&
                p_512k_fp16.staging_mode == grouped_prefill::ResidualStagingMode::Fp16 &&
                p_512k_fp16.staging_bytes == 8ULL * GIB + 3ULL * 512 * 16384,
                "t11 pinned chunks must push FP32 past the budget");

        const auto p_512k_oom = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_hybrid, true, true, 0u, 524288u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 10ULL * GIB);
        require(!p_512k_oom.eligible, "t11 512K 10GiB tight RAM must decline (eligible == false)");

        // 4. Trailing non-KV layers attach to the last group (10 layers, KV at 3 and 7, non-KV at 8,9).
        const auto topo_trail = sparse_index::LayerTopologyDesc::from_mask((1ULL << 3) | (1ULL << 7), 10, 32768u);
        const auto p_trail = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_trail, true, true, 0u, 100000u, 512u, SINGLE_SLOTS, SLOT_TOKENS, 64ULL * GIB);
        require(p_trail.eligible && p_trail.groups.size() == 2u, "t11 trailing non-KV groups");
        require(p_trail.groups[0].l_start == 0u && p_trail.groups[0].l_end == 4u &&
                p_trail.groups[1].l_start == 4u && p_trail.groups[1].l_end == 10u,
                "t11 trailing non-KV layers must attach to last group");

        // 5. Uniform all-KV topology (8 layers, all KV), K = 3 -> groups [0,3), [3,6), [6,8).
        const auto topo_uni = sparse_index::LayerTopologyDesc::from_mask(0xFFULL, 8, 16384u);
        const auto p_uni = grouped_prefill::GroupedPrefillPlanner::plan(
            topo_uni, true, true, 0u, 2048u, 256u, 200, 4, 64ULL * GIB);
        // total_gpu_slots = 1600, need_slots = 512 -> K = 1600 / 512 = 3.
        require(p_uni.eligible && p_uni.max_kv_per_group == 3 && p_uni.groups.size() == 3u,
                "t11 uniform topology K=3");
        require(p_uni.groups[0].l_start == 0u && p_uni.groups[0].l_end == 3u && p_uni.groups[0].kv_count == 3 &&
                p_uni.groups[1].l_start == 3u && p_uni.groups[1].l_end == 6u && p_uni.groups[1].kv_count == 3 &&
                p_uni.groups[2].l_start == 6u && p_uni.groups[2].l_end == 8u && p_uni.groups[2].kv_count == 2,
                "t11 uniform topology group boundaries mismatch");
    }

    // ------------------------------------------------------------------------
    // Part B: Multi-Layer Hybrid (GDN + QSA INT4 Tiered KV + PLE) Forward Parity
    // ------------------------------------------------------------------------
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "t11 stream");

    constexpr int NUM_LAYERS = 12;        // 3:1 hybrid: KV at layers 3, 7, 11; GDN at 0..2, 4..6, 8..10
    constexpr int NUM_KV_LAYERS = 3;
    constexpr int NUM_GDN_LAYERS = 9;
    constexpr int PLE_LAYER_IDX = 2;
    constexpr int NGRAM_SIZE = 3;
    constexpr int RES_DIM = 256;          // HC=4 * H=64
    constexpr int VOCAB_SIZE = 64;
    constexpr int NH = 8, NKV = 1, CR = 4, TOPK = 32;
    constexpr int IDX_H = 4, IDX_DK = 128;
    constexpr int QSA_THRESH = CR * TOPK + CR - 1; // 131
    constexpr uint32_t BLOCK_SIZE = 16u;
    constexpr uint32_t SLOT_TOKENS = 4u;
    constexpr uint32_t VIRT_BLOCKS = 32u;          // 512 virtual tokens
    constexpr uint32_t GPU_BLOCKS_PER_LAYER = 8u;  // 128 hot tokens / 32 sub-slots per layer -> 96 total sub-slots!
    constexpr uint32_t MAX_SEQ = VIRT_BLOCKS * BLOCK_SIZE;
    constexpr int MAX_POOLS = static_cast<int>(MAX_SEQ / CR);
    constexpr int QSA_HIST_LEN = 32;

    uint64_t kv_mask = 0ULL;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        if ((l % 4) == 3) kv_mask |= (1ULL << l);
    }
    const auto topo = sparse_index::LayerTopologyDesc::from_mask(kv_mask, NUM_LAYERS, RES_DIM * sizeof(float));

    std::vector<fp16> cos_h, sin_h;
    build_rope_tables(MAX_SEQ, 64, 10000000.0f, cos_h, sin_h);
    std::vector<fp16> norm_zero_d256(HEAD_DIM, __float2half(0.0f));
    std::vector<fp16> norm_zero_d128(IDX_DK, __float2half(0.0f));
    DevBuf d_cos, d_sin, d_norm256, d_norm128;
    d_cos.upload(cos_h, stream);
    d_sin.upload(sin_h, stream);
    d_norm256.upload(norm_zero_d256, stream);
    d_norm128.upload(norm_zero_d128, stream);

    // Non-trivial physical block permutation so block_table translation is genuinely tested.
    std::vector<int32_t> h_bt(VIRT_BLOCKS);
    for (uint32_t b = 0; b < VIRT_BLOCKS; ++b) {
        h_bt[b] = static_cast<int32_t>((b * 13u + 5u) & (VIRT_BLOCKS - 1u));
    }
    DevBuf d_bt;
    d_bt.upload(h_bt, stream);

    struct SyntheticHybridModel {
        const sparse_index::LayerTopologyDesc* topo_ptr = nullptr;
        const DevBuf* cos_ptr = nullptr;
        const DevBuf* sin_ptr = nullptr;
        const DevBuf* norm256_ptr = nullptr;
        const DevBuf* norm128_ptr = nullptr;
        const DevBuf* bt_ptr = nullptr;

        tiered_cache::TieredKvGpuPool kv_pool;
        std::vector<tiered_cache::TieredKvLayer> kv_layers;
        tiered_cache::TieredPromoteScratch promote_scratch;
        std::vector<sparse_index::SparseIndexStore> qsa_pooled_k;
        DevBuf qsa_raw_k_hist[NUM_KV_LAYERS];
        DevBuf gdn_states[NUM_GDN_LAYERS];
        std::vector<uint32_t> ple_hist;

        DevBuf d_streams, d_ple_delta, d_qg, d_kr, d_vr, d_qbuf, d_gate, d_attn_out;
        DevBuf d_idx_qk, d_idx_q, d_scores, d_sb, d_sc, d_logits;
        DevBuf d_tokens, d_pos, d_slots, d_qs, d_ctx, d_seq_slots;

        void init(
            cudaStream_t s,
            int max_chunk,
            const sparse_index::LayerTopologyDesc& topo_ref,
            const DevBuf& cos_ref,
            const DevBuf& sin_ref,
            const DevBuf& norm256_ref,
            const DevBuf& norm128_ref,
            const DevBuf& bt_ref
        ) {
            topo_ptr = &topo_ref;
            cos_ptr = &cos_ref;
            sin_ptr = &sin_ref;
            norm256_ptr = &norm256_ref;
            norm128_ptr = &norm128_ref;
            bt_ptr = &bt_ref;

            kv_pool.init(NUM_KV_LAYERS, GPU_BLOCKS_PER_LAYER, NKV, BLOCK_SIZE, SLOT_TOKENS);
            kv_layers.resize(NUM_KV_LAYERS);
            qsa_pooled_k.resize(NUM_KV_LAYERS);
            for (int k = 0; k < NUM_KV_LAYERS; ++k) {
                kv_layers[k].init_with_gpu_slices(
                    VIRT_BLOCKS, GPU_BLOCKS_PER_LAYER, NKV, BLOCK_SIZE, s,
                    kv_pool.slice_k(k), kv_pool.slice_v(k), SLOT_TOKENS);
                qsa_pooled_k[k].alloc(MAX_POOLS, IDX_DK);
                qsa_raw_k_hist[k].alloc(static_cast<size_t>(QSA_HIST_LEN) * IDX_DK * sizeof(fp16));
                check_cuda(cudaMemsetAsync(qsa_raw_k_hist[k].ptr, 0, qsa_raw_k_hist[k].bytes, s), "t11 zero raw_k");
            }
            promote_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);
            for (int g = 0; g < NUM_GDN_LAYERS; ++g) {
                gdn_states[g].alloc(RES_DIM * sizeof(float));
                check_cuda(cudaMemsetAsync(gdn_states[g].ptr, 0, RES_DIM * sizeof(float), s), "t11 zero gdn");
            }
            ple_hist.assign(NGRAM_SIZE - 1, 999u);

            d_streams.alloc(static_cast<size_t>(max_chunk) * RES_DIM * sizeof(float));
            d_ple_delta.alloc(static_cast<size_t>(max_chunk) * RES_DIM * sizeof(float));
            d_qg.alloc(static_cast<size_t>(max_chunk) * NH * 2 * HEAD_DIM * sizeof(fp16));
            d_kr.alloc(static_cast<size_t>(max_chunk) * NKV * HEAD_DIM * sizeof(fp16));
            d_vr.alloc(static_cast<size_t>(max_chunk) * NKV * HEAD_DIM * sizeof(fp16));
            d_qbuf.alloc(static_cast<size_t>(max_chunk) * NH * HEAD_DIM * sizeof(fp16));
            d_gate.alloc(static_cast<size_t>(max_chunk) * NH * HEAD_DIM * sizeof(fp16));
            d_attn_out.alloc(static_cast<size_t>(max_chunk) * NH * HEAD_DIM * sizeof(fp16));
            d_idx_qk.alloc(static_cast<size_t>(max_chunk) * (IDX_H + 1) * IDX_DK * sizeof(fp16));
            d_idx_q.alloc(static_cast<size_t>(max_chunk) * IDX_H * IDX_DK * sizeof(fp16));
            d_scores.alloc(static_cast<size_t>(max_chunk) * MAX_POOLS * sizeof(uint32_t));
            d_sb.alloc(static_cast<size_t>(max_chunk) * TOPK * sizeof(int32_t));
            d_sc.alloc(static_cast<size_t>(max_chunk) * sizeof(int32_t));
            d_logits.alloc(VOCAB_SIZE * sizeof(float));
            d_tokens.alloc(static_cast<size_t>(max_chunk) * sizeof(uint32_t));
            d_pos.alloc(static_cast<size_t>(max_chunk) * sizeof(uint32_t));
            d_slots.alloc(static_cast<size_t>(max_chunk) * sizeof(int32_t));
            d_qs.alloc(2 * sizeof(uint32_t));
            d_ctx.alloc(sizeof(uint32_t));
            d_seq_slots.upload(std::vector<int32_t>{0}, s);
        }

        void compute_ple_chunk(
            cudaStream_t s,
            const uint32_t* chunk_tokens,
            int ct,
            bool chunk_reset
        ) {
            if (chunk_reset) ple_hist.assign(NGRAM_SIZE - 1, 999u);
            std::vector<float> delta(static_cast<size_t>(ct) * RES_DIM, 0.0f);
            for (int t = 0; t < ct; ++t) {
                uint32_t h = 2166136261u;
                for (uint32_t p : ple_hist) h = (h ^ p) * 16777619u;
                h = (h ^ chunk_tokens[t]) * 16777619u;
                for (int d = 0; d < RES_DIM; ++d) {
                    const uint32_t mix = (h ^ (static_cast<uint32_t>(d) * 2654435761u)) & 1023u;
                    delta[static_cast<size_t>(t) * RES_DIM + d] =
                        0.08f * (static_cast<float>(mix) / 512.0f - 1.0f);
                }
                for (size_t j = 0; j + 1 < ple_hist.size(); ++j) ple_hist[j] = ple_hist[j + 1];
                ple_hist.back() = chunk_tokens[t];
            }
            d_ple_delta.upload(delta, s);
        }

        void run_layer_range(
            cudaStream_t s,
            const DevBuf& d_cos_ref,
            const DevBuf& d_sin_ref,
            const DevBuf& d_n256,
            const DevBuf& d_n128,
            const DevBuf& d_bt_ref,
            uint32_t l_start,
            uint32_t l_end,
            int ct,
            uint32_t chunk_ctx_len,
            bool chunk_reset,
            bool grouped_preclaimed,
            bool grouped_preclaim_chunk
        ) {
            const auto& topo_ref = *topo_ptr;
            const bool use_qsa_sparse = (chunk_ctx_len > static_cast<uint32_t>(QSA_THRESH));
            int gdn_counter = 0;
            for (uint32_t l = 0; l < l_start; ++l) {
                if (!topo_ref.needs_kv[l]) ++gdn_counter;
            }
            for (uint32_t l = l_start; l < l_end; ++l) {
                if (static_cast<int>(l) == PLE_LAYER_IDX) {
                    t11_ple_inject_kernel<<<ct, RES_DIM, 0, s>>>(
                        d_ple_delta.as<float>(), d_streams.as<float>(), ct, RES_DIM);
                    check_cuda(cudaGetLastError(), "t11_ple_inject_kernel");
                }
                if (!topo_ref.needs_kv[l]) {
                    const int g_idx = gdn_counter++;
                    t11_gdn_layer_kernel<<<(RES_DIM + 127) / 128, 128, 0, s>>>(
                        d_streams.as<float>(), gdn_states[g_idx].as<float>(),
                        ct, RES_DIM, static_cast<int>(l), chunk_reset ? 1 : 0);
                    check_cuda(cudaGetLastError(), "t11_gdn_layer_kernel");
                } else {
                    const int k = topo_ref.kv_layer_of[l];
                    const auto tv = kv_layers[k].view();
                    t11_kv_proj_inputs_kernel<<<ct, HEAD_DIM, 0, s>>>(
                        d_streams.as<float>(),
                        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                        d_idx_qk.as<fp16>(), d_idx_q.as<fp16>(),
                        ct, RES_DIM, NH, NKV, IDX_H, IDX_DK, static_cast<int>(l));
                    check_cuda(cudaGetLastError(), "t11_kv_proj_inputs_kernel");

                    if (grouped_preclaim_chunk) {
                        grouped_prefill::launch_claim_chunk_slots(
                            s, tv, d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(),
                            d_bt_ref.as<int32_t>(), static_cast<int>(VIRT_BLOCKS));
                    }

                    qwen4_kv::qk_norm_rope_cache_int4_kernel<true, 4><<<dim3(ct, NH + NKV), HEAD_DIM, 0, s>>>(
                        d_qg.as<fp16>(), d_kr.as<fp16>(), d_vr.as<fp16>(),
                        d_qbuf.as<fp16>(), d_gate.as<fp16>(),
                        d_n256.as<fp16>(), d_n256.as<fp16>(),
                        d_cos_ref.as<fp16>(), d_sin_ref.as<fp16>(),
                        d_pos.as<uint32_t>(), d_slots.as<int32_t>(),
                        tv.gpu_k, tv.gpu_v, NH, NKV, 64, BLOCK_SIZE, 1e-6f, nullptr, 0, 0,
                        tv.host_k, tv.host_v, tv.virt_to_gpu, SLOT_TOKENS);
                    check_cuda(cudaGetLastError(), "t11 qk_norm_rope_cache_int4_kernel");

                    const int max_new_pools = ct / CR + 1;
                    qwen4_kv::qsa_pool_update_kernel<<<dim3(max_new_pools, 1), IDX_DK, 0, s>>>(
                        d_idx_qk.as<fp16>(), qsa_raw_k_hist[k].as<fp16>(),
                        qsa_pooled_k[k].data, qsa_pooled_k[k].scales, nullptr,
                        d_n128.as<fp16>(), d_cos_ref.as<fp16>(), d_sin_ref.as<fp16>(),
                        d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt_ref.as<int32_t>(),
                        d_seq_slots.as<int32_t>(), static_cast<int>(VIRT_BLOCKS), BLOCK_SIZE, CR,
                        IDX_H, IDX_DK, 64, QSA_HIST_LEN, 1e-6f, 0, 0);
                    check_cuda(cudaGetLastError(), "t11 qsa_pool_update_kernel");

                    if (use_qsa_sparse) {
                        sparse_index::QsaIndexedSelector::select(
                            s, d_idx_q.as<fp16>(), qsa_pooled_k[k].view(),
                            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt_ref.as<int32_t>(),
                            d_scores.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                            ct, 1, static_cast<int>(VIRT_BLOCKS), MAX_POOLS,
                            BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, ct, true);
                    }

                    if (!grouped_preclaimed) {
                        tiered_cache::launch_promote_kv(
                            s, tv, promote_scratch,
                            d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt_ref.as<int32_t>(),
                            use_qsa_sparse ? d_sb.as<int32_t>() : nullptr,
                            use_qsa_sparse ? d_sc.as<int32_t>() : nullptr,
                            ct, 1, static_cast<int>(VIRT_BLOCKS),
                            NKV, BLOCK_SIZE, CR, TOPK, use_qsa_sparse);
                    }

                    if (use_qsa_sparse) {
                        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<true, false, true, 4>
                            <<<dim3(ct, NH / 8, 1), 256, 0, s>>>(
                                d_qbuf.as<fp16>(), tv.gpu_k, tv.gpu_v,
                                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt_ref.as<int32_t>(),
                                d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                                d_attn_out.as<fp16>(), nullptr,
                                1, NH, NKV, BLOCK_SIZE, VIRT_BLOCKS, CR, TOPK,
                                tv.host_k, tv.host_v, tv.virt_to_gpu, SLOT_TOKENS);
                    } else {
                        qwen4_kv::paged_attention_d256_gqa8_int4_kernel<false, false, true, 4>
                            <<<dim3(ct, NH / 8, 1), 256, 0, s>>>(
                                d_qbuf.as<fp16>(), tv.gpu_k, tv.gpu_v,
                                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt_ref.as<int32_t>(),
                                nullptr, nullptr,
                                d_attn_out.as<fp16>(), nullptr,
                                1, NH, NKV, BLOCK_SIZE, VIRT_BLOCKS, CR, TOPK,
                                tv.host_k, tv.host_v, tv.virt_to_gpu, SLOT_TOKENS);
                    }
                    check_cuda(cudaGetLastError(), "t11 paged_attention");

                    t11_attn_residual_kernel<<<ct, RES_DIM, 0, s>>>(
                        d_attn_out.as<fp16>(), d_streams.as<float>(), ct, RES_DIM, NH);
                    check_cuda(cudaGetLastError(), "t11_attn_residual_kernel");
                }
            }
        }

        void upload_chunk_meta(
            cudaStream_t s,
            const std::vector<uint32_t>& all_tokens,
            const std::vector<int32_t>& bt_host,
            uint32_t start_pos,
            uint32_t ct
        ) {
            std::vector<uint32_t> pos(ct);
            std::vector<int32_t> sl(ct);
            for (uint32_t i = 0; i < ct; ++i) {
                const uint32_t p = start_pos + i;
                pos[i] = p;
                sl[i] = bt_host[p / BLOCK_SIZE] * static_cast<int32_t>(BLOCK_SIZE) +
                        static_cast<int32_t>(p % BLOCK_SIZE);
            }
            d_tokens.upload(std::vector<uint32_t>(all_tokens.begin() + start_pos,
                                                  all_tokens.begin() + start_pos + ct), s);
            d_pos.upload(pos, s);
            d_slots.upload(sl, s);
            d_qs.upload(std::vector<uint32_t>{0u, ct}, s);
            d_ctx.upload(std::vector<uint32_t>{start_pos + ct}, s);
        }

        std::vector<float> compute_logits(cudaStream_t s, int ct) {
            t11_final_logits_kernel<<<(VOCAB_SIZE + 63) / 64, 64, 0, s>>>(
                d_streams.as<float>() + static_cast<size_t>(ct - 1) * RES_DIM,
                d_logits.as<float>(), RES_DIM, VOCAB_SIZE);
            check_cuda(cudaGetLastError(), "t11_final_logits_kernel");
            return d_logits.download<float>(VOCAB_SIZE, s);
        }

        std::vector<float> run_standard_span(
            cudaStream_t s,
            const std::vector<uint32_t>& all_tokens,
            const std::vector<int32_t>& bt_host,
            uint32_t start_ctx,
            uint32_t total_tokens,
            uint32_t chunk_size
        ) {
            std::vector<float> last_logits;
            for (uint32_t off = 0; off < total_tokens; off += chunk_size) {
                const uint32_t ct = std::min<uint32_t>(chunk_size, total_tokens - off);
                const uint32_t pos0 = start_ctx + off;
                const bool chunk_reset = (pos0 == 0u);
                upload_chunk_meta(s, all_tokens, bt_host, pos0, ct);
                compute_ple_chunk(s, all_tokens.data() + pos0, static_cast<int>(ct), chunk_reset);
                t11_embed_streams_kernel<<<ct, RES_DIM, 0, s>>>(
                    d_tokens.as<uint32_t>(), d_streams.as<float>(), static_cast<int>(ct), RES_DIM);
                check_cuda(cudaGetLastError(), "t11_embed_streams_kernel(std)");
                run_layer_range(s, *cos_ptr, *sin_ptr, *norm256_ptr, *norm128_ptr, *bt_ptr,
                                0u, NUM_LAYERS, static_cast<int>(ct), pos0 + ct,
                                chunk_reset, false, false);
                if (off + ct == total_tokens) {
                    last_logits = compute_logits(s, static_cast<int>(ct));
                }
            }
            check_cuda(cudaStreamSynchronize(s), "t11 sync std");
            return last_logits;
        }

        std::vector<float> run_grouped_span(
            cudaStream_t s,
            const std::vector<uint32_t>& all_tokens,
            const std::vector<int32_t>& bt_host,
            uint32_t start_ctx,
            uint32_t total_tokens,
            uint32_t chunk_size,
            grouped_prefill::ResidualStagingMode force_mode
        ) {
            const uint64_t avail_ram = (force_mode == grouped_prefill::ResidualStagingMode::Fp32)
                ? (64ULL * 1024ULL * 1024ULL * 1024ULL)
                : (((total_tokens + 3ULL * chunk_size) * RES_DIM * sizeof(float) * 100ULL) / 60ULL);
            const auto plan = grouped_prefill::GroupedPrefillPlanner::plan(
                *topo_ptr, true, true, start_ctx, total_tokens, chunk_size,
                kv_pool.single_layer_gpu_slots, static_cast<int>(SLOT_TOKENS), avail_ram);
            require(plan.eligible && plan.staging_mode == force_mode,
                    "t11 synthetic grouped plan must match requested staging mode");

            grouped_prefill::HostResidualStaging staging;
            require(staging.try_init(total_tokens, RES_DIM, chunk_size, plan.staging_mode),
                    "t11 HostResidualStaging::try_init");

            grouped_prefill::GroupedKvSession kv_session;
            kv_session.init(kv_layers, kv_pool, s);

            std::vector<float> last_logits;
            for (size_t g = 0; g < plan.groups.size(); ++g) {
                const auto& grp = plan.groups[g];
                const bool is_first = (g == 0);
                const bool is_last = (g + 1 == plan.groups.size());
                kv_session.bind_group(grp);
                const bool all_preclaimed = (plan.need_slots <= grp.group_gpu_slots);
                if (all_preclaimed) {
                    for (int j = 0; j < grp.kv_count; ++j) {
                        grouped_prefill::launch_preclaim_all_and_copy_prefix(
                            s, kv_layers[grp.kv_start + j].view(),
                            bt_ptr->as<int32_t>(), static_cast<int>(VIRT_BLOCKS),
                            plan.need_slots, start_ctx);
                    }
                }
                const bool has_ple_in_grp =
                    (static_cast<uint32_t>(PLE_LAYER_IDX) >= grp.l_start) &&
                    (static_cast<uint32_t>(PLE_LAYER_IDX) < grp.l_end);

                for (uint32_t c_idx = 0, off = 0; off < total_tokens; ++c_idx, off += chunk_size) {
                    const uint32_t ct = std::min<uint32_t>(chunk_size, total_tokens - off);
                    const uint32_t pos0 = start_ctx + off;
                    const bool chunk_reset = (pos0 == 0u);
                    upload_chunk_meta(s, all_tokens, bt_host, pos0, ct);
                    if (has_ple_in_grp) {
                        compute_ple_chunk(s, all_tokens.data() + pos0, static_cast<int>(ct), chunk_reset);
                    }
                    if (is_first) {
                        t11_embed_streams_kernel<<<ct, RES_DIM, 0, s>>>(
                            d_tokens.as<uint32_t>(), d_streams.as<float>(), static_cast<int>(ct), RES_DIM);
                        check_cuda(cudaGetLastError(), "t11_embed_streams_kernel(grp)");
                    } else {
                        staging.upload_chunk(s, off, ct, d_streams.as<float>());
                    }

                    run_layer_range(s, *cos_ptr, *sin_ptr, *norm256_ptr, *norm128_ptr, *bt_ptr,
                                    grp.l_start, grp.l_end, static_cast<int>(ct), pos0 + ct,
                                    chunk_reset, all_preclaimed, !all_preclaimed);

                    if (!is_last) {
                        staging.download_chunk(s, off, ct, d_streams.as<float>(), c_idx);
                    } else if (off + ct == total_tokens) {
                        last_logits = compute_logits(s, static_cast<int>(ct));
                    }
                }
                staging.flush_all();
            }

            kv_session.restore_all();
            // Verify normal GPU pool slices were restored to exact initial addresses.
            for (int k = 0; k < NUM_KV_LAYERS; ++k) {
                require(kv_layers[k].gpu_k == kv_pool.slice_k(k) &&
                        kv_layers[k].gpu_v == kv_pool.slice_v(k) &&
                        kv_layers[k].num_gpu_slots == kv_pool.single_layer_gpu_slots,
                        "t11 normal GPU slice not restored after grouped prefill");
            }
            return last_logits;
        }
    };

    std::vector<uint32_t> tokens(MAX_SEQ);
    for (uint32_t i = 0; i < MAX_SEQ; ++i) {
        tokens[i] = (i * 37u + 11u) % 500u;
    }

    auto verify_case = [&](const char* label, uint32_t start_ctx, uint32_t total_tokens,
                           uint32_t chunk_size, grouped_prefill::ResidualStagingMode mode,
                           float logit_tol, bool check_bit_exact_kv) {
        SyntheticHybridModel ref_m, grp_m;
        ref_m.init(stream, static_cast<int>(chunk_size), topo, d_cos, d_sin, d_norm256, d_norm128, d_bt);
        grp_m.init(stream, static_cast<int>(chunk_size), topo, d_cos, d_sin, d_norm256, d_norm128, d_bt);

        // If suffix continuation (start_ctx > 0), warm both models identically through [0..start_ctx).
        if (start_ctx > 0u) {
            (void)ref_m.run_standard_span(stream, tokens, h_bt, 0u, start_ctx, chunk_size);
            (void)grp_m.run_standard_span(stream, tokens, h_bt, 0u, start_ctx, chunk_size);
        }

        const auto ref_logits = ref_m.run_standard_span(stream, tokens, h_bt, start_ctx, total_tokens, chunk_size);
        const auto grp_logits = grp_m.run_grouped_span(stream, tokens, h_bt, start_ctx, total_tokens, chunk_size, mode);

        float max_logit_err = 0.0f;
        for (int v = 0; v < VOCAB_SIZE; ++v) {
            require(std::isfinite(ref_logits[v]) && std::isfinite(grp_logits[v]),
                    std::string(label) + " non-finite logit");
            max_logit_err = std::max(max_logit_err, std::fabs(ref_logits[v] - grp_logits[v]));
        }
        require(max_logit_err < logit_tol,
                std::string(label) + " logit max_err=" + std::to_string(max_logit_err) +
                " >= tol=" + std::to_string(logit_tol));

        // Verify GDN recurrent states and PLE history match across all layers.
        const float gdn_tol = (mode == grouped_prefill::ResidualStagingMode::Fp32) ? 1e-4f : 5e-3f;
        for (int g = 0; g < NUM_GDN_LAYERS; ++g) {
            auto r_st = ref_m.gdn_states[g].download<float>(RES_DIM, stream);
            auto g_st = grp_m.gdn_states[g].download<float>(RES_DIM, stream);
            float max_gdn_err = 0.0f;
            for (int d = 0; d < RES_DIM; ++d) {
                require(std::isfinite(r_st[d]) && std::isfinite(g_st[d]),
                        std::string(label) + " GDN layer " + std::to_string(g) + " non-finite state");
                max_gdn_err = std::max(max_gdn_err, std::fabs(r_st[d] - g_st[d]));
            }
            require(max_gdn_err < gdn_tol,
                    std::string(label) + " GDN layer " + std::to_string(g) +
                    " max_err=" + std::to_string(max_gdn_err));
        }
        require(ref_m.ple_hist == grp_m.ple_hist, std::string(label) + " PLE sliding history mismatch");

        // Verify authoritative Host Mapped KV backing contents across all KV layers.
        if (check_bit_exact_kv) {
            const uint32_t end_ctx = start_ctx + total_tokens;
            for (int k = 0; k < NUM_KV_LAYERS; ++k) {
                const auto* rk = static_cast<const QuantTileD256*>(ref_m.kv_layers[k].host_k_ptr);
                const auto* gk = static_cast<const QuantTileD256*>(grp_m.kv_layers[k].host_k_ptr);
                const auto* rv = static_cast<const QuantTileD256*>(ref_m.kv_layers[k].host_v_ptr);
                const auto* gv = static_cast<const QuantTileD256*>(grp_m.kv_layers[k].host_v_ptr);
                for (uint32_t pos = 0; pos < end_ctx; ++pos) {
                    const int pb = h_bt[pos / BLOCK_SIZE];
                    const int bo = static_cast<int>(pos % BLOCK_SIZE);
                    const int vs = pb * static_cast<int>(BLOCK_SIZE / SLOT_TOKENS) + (bo / static_cast<int>(SLOT_TOKENS));
                    const int in_sub = bo % static_cast<int>(SLOT_TOKENS);
                    const size_t tidx = qwen4_kv::tiered_tile_index(vs, 0, in_sub, NKV, SLOT_TOKENS);
                    require(std::memcmp(&rk[tidx], &gk[tidx], sizeof(QuantTileD256)) == 0,
                            std::string(label) + " host_k mismatch at layer " + std::to_string(k) +
                            " pos " + std::to_string(pos));
                    require(std::memcmp(&rv[tidx], &gv[tidx], sizeof(QuantTileD256)) == 0,
                            std::string(label) + " host_v mismatch at layer " + std::to_string(k) +
                            " pos " + std::to_string(pos));
                }
            }
        }

        // Verify clean post-prefill normal single-token decode across 4 steps!
        const uint32_t dec_start = start_ctx + total_tokens;
        for (uint32_t step = 0; step < 4u; ++step) {
            const auto r_dec = ref_m.run_standard_span(stream, tokens, h_bt, dec_start + step, 1u, 1u);
            const auto g_dec = grp_m.run_standard_span(stream, tokens, h_bt, dec_start + step, 1u, 1u);
            float max_dec_err = 0.0f;
            for (int v = 0; v < VOCAB_SIZE; ++v) {
                require(std::isfinite(r_dec[v]) && std::isfinite(g_dec[v]),
                        std::string(label) + " post-prefill decode step " + std::to_string(step) + " non-finite logit");
                max_dec_err = std::max(max_dec_err, std::fabs(r_dec[v] - g_dec[v]));
            }
            require(max_dec_err < logit_tol,
                    std::string(label) + " post-prefill decode step " + std::to_string(step) +
                    " max_err=" + std::to_string(max_dec_err));
        }

        std::printf("[PASS] Test 11 (%s): max_logit_err=%.6g (tol=%.4g), post-prefill normal decode clean\n",
                    label, max_logit_err, logit_tol);
    };

    verify_case("cold-256-FP32",     0u,  256u, 64u, grouped_prefill::ResidualStagingMode::Fp32, 1e-3f, true);
    verify_case("cold-256-FP16",     0u,  256u, 64u, grouped_prefill::ResidualStagingMode::Fp16, 5e-3f, false);
    verify_case("suffix-64+192-FP32", 64u, 192u, 64u, grouped_prefill::ResidualStagingMode::Fp32, 1e-3f, true);
    verify_case("suffix-64+192-FP16", 64u, 192u, 64u, grouped_prefill::ResidualStagingMode::Fp16, 5e-3f, false);
    verify_case("overflow-448-FP32",  0u,  448u, 64u, grouped_prefill::ResidualStagingMode::Fp32, 1e-3f, true);

    cudaStreamDestroy(stream);
    std::printf("[PASS] Test 11: Model-Agnostic Adaptive Layer-Grouped Prefill (Planner, FP32/FP16, Suffix, Overflow & Post-Decode)\n");
}

// ============================================================================
// Test 12: Parallel Clock-LRU Promote Plan Boundary Regression
// ============================================================================
void test_promote_plan_parallel_clock_lru() {
    constexpr int BLOCK = 16;
    constexpr int CR = 4;
    constexpr int TOPK = 512;

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "t12 stream");

    auto check_table_clean = [&](const tiered_cache::TieredKvLayerView& v, const char* tag) {
        std::vector<int32_t> hv(static_cast<size_t>(v.num_virt_slots));
        std::vector<int32_t> hg(static_cast<size_t>(v.num_gpu_slots));
        check_cuda(cudaMemcpy(hv.data(), v.virt_to_gpu, hv.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "t12 hv");
        check_cuda(cudaMemcpy(hg.data(), v.gpu_to_virt, hg.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "t12 hg");
        for (int vs = 0; vs < v.num_virt_slots; ++vs) {
            require(hv[vs] >= -1 && hv[vs] < v.num_gpu_slots,
                    std::string(tag) + ": stale or OOB virt_to_gpu sentinel");
            if (hv[vs] >= 0) require(hg[hv[vs]] == vs, std::string(tag) + ": v2g/g2v mismatch");
        }
        for (int g = 0; g < v.num_gpu_slots; ++g) {
            require(hg[g] >= -1 && hg[g] < v.num_virt_slots, std::string(tag) + ": invalid g2v");
            if (hg[g] >= 0) require(hv[hg[g]] == g, std::string(tag) + ": g2v/v2g mismatch");
        }
    };

    // 1. All-GPU-pinned + epoch UINT32_MAX wraparound -> 0 promotes, hand advances 1, zero -2 left.
    tiered_cache::TieredKvLayer sm_kv;
    sm_kv.init(16u, 4u, 2u, BLOCK, stream, 4u);
    tiered_cache::TieredPromoteScratch sm_sc;
    sm_sc.ensure(16);
    auto sv = sm_kv.view();
    std::vector<int32_t> bt16(16);
    std::iota(bt16.begin(), bt16.end(), 0);
    DevBuf d_bt16, d_qs1, d_ctx1;
    d_bt16.upload(bt16, stream);
    d_qs1.upload(std::vector<uint32_t>{0u, 2u}, stream);

    std::vector<int32_t> init_v2g(64, -1), init_g2v(16, -1);
    for (int g = 0; g < 16; ++g) { init_v2g[g] = g; init_g2v[g] = g; }
    std::vector<uint32_t> init_ref(16, 1u), init_pin(16, 1u);
    const uint32_t init_hand = 13u, init_ep = UINT32_MAX;
    check_cuda(cudaMemcpyAsync(sv.virt_to_gpu, init_v2g.data(), 64 * 4, cudaMemcpyHostToDevice, stream), "t12 v2g");
    check_cuda(cudaMemcpyAsync(sv.gpu_to_virt, init_g2v.data(), 16 * 4, cudaMemcpyHostToDevice, stream), "t12 g2v");
    check_cuda(cudaMemcpyAsync(sv.ref_bits, init_ref.data(), 16 * 4, cudaMemcpyHostToDevice, stream), "t12 ref");
    check_cuda(cudaMemcpyAsync(sv.pin_epoch, init_pin.data(), 16 * 4, cudaMemcpyHostToDevice, stream), "t12 pin");
    check_cuda(cudaMemcpyAsync(sv.clock_hand, &init_hand, 4, cudaMemcpyHostToDevice, stream), "t12 hand");
    check_cuda(cudaMemcpyAsync(sv.cur_epoch, &init_ep, 4, cudaMemcpyHostToDevice, stream), "t12 ep");

    d_ctx1.upload(std::vector<uint32_t>{104u}, stream);
    tiered_cache::launch_promote_kv(
        stream, sv, sm_sc, d_qs1.as<uint32_t>(), d_ctx1.as<uint32_t>(), d_bt16.as<int32_t>(),
        nullptr, nullptr, 2, 1, 16, 2, BLOCK, CR, TOPK, false);
    check_cuda(cudaStreamSynchronize(stream), "t12 all-pinned");
    uint32_t cnt = 99u, hand_after = 99u;
    check_cuda(cudaMemcpy(&cnt, sm_sc.d_count, 4, cudaMemcpyDeviceToHost), "t12 cnt");
    check_cuda(cudaMemcpy(&hand_after, sv.clock_hand, 4, cudaMemcpyDeviceToHost), "t12 hand_after");
    require(cnt == 0u && hand_after == 14u, "t12 all-pinned must promote 0 and advance hand by 1");
    check_table_clean(sv, "t12 all-pinned-epoch-wrap");

    // 2. 2-pass second-chance wrap-around from hand=14 on 8 cold sub-slots (blocks 8..9).
    DevBuf d_bt_cold;
    d_bt_cold.upload(std::vector<int32_t>{8, 9}, stream);
    d_ctx1.upload(std::vector<uint32_t>{32u}, stream);
    tiered_cache::launch_promote_kv(
        stream, sv, sm_sc, d_qs1.as<uint32_t>(), d_ctx1.as<uint32_t>(), d_bt_cold.as<int32_t>(),
        nullptr, nullptr, 2, 1, 2, 2, BLOCK, CR, TOPK, false);
    check_cuda(cudaStreamSynchronize(stream), "t12 2pass");
    check_cuda(cudaMemcpy(&cnt, sm_sc.d_count, 4, cudaMemcpyDeviceToHost), "t12 cnt2");
    require(cnt == 8u, "t12 2-pass wrap must promote all 8 cold slots");
    check_table_clean(sv, "t12 2pass-wrap");

    // 3. Partial promotion then exhaustion (n_gpu=4, hand=0, only slot 1 unpinned -> promotes 1, hand=3).
    tiered_cache::TieredKvLayer ex_kv;
    ex_kv.init(8u, 1u, 2u, BLOCK, stream, 4u);
    tiered_cache::TieredPromoteScratch ex_sc;
    ex_sc.ensure(4);
    auto ev = ex_kv.view();
    std::vector<int32_t> ex_v2g(32, -1), ex_g2v = {0, 20, 2, 3};
    ex_v2g[0] = 0; ex_v2g[20] = 1; ex_v2g[2] = 2; ex_v2g[3] = 3;
    std::vector<uint32_t> ex_ref(4, 0u), ex_pin(4, 1u);
    const uint32_t ex_hand0 = 0u, ex_ep0 = 5u;
    check_cuda(cudaMemcpyAsync(ev.virt_to_gpu, ex_v2g.data(), 32 * 4, cudaMemcpyHostToDevice, stream), "t12 ex v2g");
    check_cuda(cudaMemcpyAsync(ev.gpu_to_virt, ex_g2v.data(), 4 * 4, cudaMemcpyHostToDevice, stream), "t12 ex g2v");
    check_cuda(cudaMemcpyAsync(ev.ref_bits, ex_ref.data(), 4 * 4, cudaMemcpyHostToDevice, stream), "t12 ex ref");
    check_cuda(cudaMemcpyAsync(ev.pin_epoch, ex_pin.data(), 4 * 4, cudaMemcpyHostToDevice, stream), "t12 ex pin");
    check_cuda(cudaMemcpyAsync(ev.clock_hand, &ex_hand0, 4, cudaMemcpyHostToDevice, stream), "t12 ex hand");
    check_cuda(cudaMemcpyAsync(ev.cur_epoch, &ex_ep0, 4, cudaMemcpyHostToDevice, stream), "t12 ex ep");
    std::vector<int32_t> bt8(8);
    std::iota(bt8.begin(), bt8.end(), 0);
    DevBuf d_bt8, d_qs_ex, d_ctx_ex;
    d_bt8.upload(bt8, stream);
    d_qs_ex.upload(std::vector<uint32_t>{0u, 1u}, stream);
    d_ctx_ex.upload(std::vector<uint32_t>{20u}, stream);
    tiered_cache::launch_promote_kv(
        stream, ev, ex_sc, d_qs_ex.as<uint32_t>(), d_ctx_ex.as<uint32_t>(), d_bt8.as<int32_t>(),
        nullptr, nullptr, 1, 1, 8, 2, BLOCK, CR, TOPK, false);
    check_cuda(cudaStreamSynchronize(stream), "t12 ex sync");
    check_cuda(cudaMemcpy(&cnt, ex_sc.d_count, 4, cudaMemcpyDeviceToHost), "t12 ex cnt");
    check_cuda(cudaMemcpy(&hand_after, ev.clock_hand, 4, cudaMemcpyDeviceToHost), "t12 ex hand");
    require(cnt == 1u && hand_after == 3u, "t12 partial-then-exhaust must promote 1 and advance hand to 3");
    check_table_clean(ev, "t12 partial-then-exhaust");

    // 4. Cold queue overflow (> PROMOTE_MAX_COLD_QUEUE) -> caps at 8192 and restores all unpromoted -2 to -1.
    tiered_cache::TieredKvLayer ov_kv;
    ov_kv.init(2500u, 2048u, 2u, BLOCK, stream, 4u);
    tiered_cache::TieredPromoteScratch ov_sc;
    ov_sc.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);
    std::vector<int32_t> bt_ov(2500);
    std::iota(bt_ov.begin(), bt_ov.end(), 0);
    DevBuf d_bt_ov, d_ctx_ov;
    d_bt_ov.upload(bt_ov, stream);
    d_ctx_ov.upload(std::vector<uint32_t>{2500u * static_cast<uint32_t>(BLOCK)}, stream);
    tiered_cache::launch_promote_kv(
        stream, ov_kv.view(), ov_sc, d_qs1.as<uint32_t>(), d_ctx_ov.as<uint32_t>(), d_bt_ov.as<int32_t>(),
        nullptr, nullptr, 2, 1, 2500, 2, BLOCK, CR, TOPK, false);
    check_cuda(cudaStreamSynchronize(stream), "t12 overflow");
    check_cuda(cudaMemcpy(&cnt, ov_sc.d_count, 4, cudaMemcpyDeviceToHost), "t12 ov cnt");
    require(cnt == 8192u, "t12 overflow must promote exact cold queue cap 8192");
    check_table_clean(ov_kv.view(), "t12 cold-queue-overflow");

    cudaStreamDestroy(stream);
    std::printf("[PASS] Test 12: Parallel Clock-LRU Promote Plan Boundaries (Wrap, Exhaustion, Overflow)\n");
}

// ============================================================================
// Standalone --bench Microbenchmark: 1M-Pool 8-bit QSA Scoring + Tiered Promote
// ============================================================================
void bench_1m_sparse_index_and_promote() {
    constexpr uint32_t MAX_SEQ = 1048576u;
    constexpr uint32_t BLOCK_SIZE = 16u;
    constexpr uint32_t NUM_VIRT_BLOCKS = MAX_SEQ / BLOCK_SIZE; // 65,536
    constexpr uint32_t GPU_HOT_BLOCKS = 4096u;                 // 64K hot tokens on GPU
    constexpr uint32_t NKV = 2u, CR = 4u, TOPK = 512u;
    constexpr uint32_t NUM_POOLS = MAX_SEQ / CR;               // 262,144
    constexpr int IDX_H = 4, IDX_DK = 128;

    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "bench stream");

    sparse_index::SparseIndexStore qsa_store;
    qsa_store.alloc(NUM_POOLS, IDX_DK);
    check_cuda(cudaMemsetAsync(qsa_store.data, 0x38, qsa_store.data_bytes, stream), "init bench k_data");
    {
        std::vector<fp16> h_scales(NUM_POOLS, __float2half_rn(0.05f));
        check_cuda(cudaMemcpyAsync(qsa_store.scales, h_scales.data(), qsa_store.scales_bytes,
                                   cudaMemcpyHostToDevice, stream), "init bench scales");
    }

    std::vector<int32_t> bt(NUM_VIRT_BLOCKS);
    for (uint32_t b = 0; b < NUM_VIRT_BLOCKS; ++b) {
        bt[b] = static_cast<int32_t>((b * 16381u + 7919u) & (NUM_VIRT_BLOCKS - 1u));
    }
    DevBuf d_bt, d_score, d_sb, d_sc, d_q, d_qs, d_ctx;
    d_bt.upload(bt, stream);
    d_score.alloc(static_cast<size_t>(64) * NUM_POOLS * sizeof(uint32_t));
    d_sb.alloc(static_cast<size_t>(64) * TOPK * sizeof(int32_t));
    d_sc.alloc(static_cast<size_t>(64) * sizeof(int32_t));
    {
        std::mt19937 rng(4090);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<fp16> h_q(static_cast<size_t>(64) * IDX_H * IDX_DK);
        for (auto& x : h_q) x = __float2half(dist(rng));
        d_q.upload(h_q, stream);
    }

    auto bench_qsa = [&](const char* label, int T_bench, bool use_mma) {
        d_qs.upload(std::vector<uint32_t>{0u, static_cast<uint32_t>(T_bench)}, stream);
        d_ctx.upload(std::vector<uint32_t>{MAX_SEQ}, stream);
        // Warmup
        for (int w = 0; w < 5; ++w) {
            sparse_index::QsaIndexedSelector::select(
                stream, d_q.as<fp16>(), qsa_store.view(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_score.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                T_bench, 1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
                BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, 64, use_mma);
        }
        check_cuda(cudaStreamSynchronize(stream), "warmup qsa bench");

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        check_cuda(cudaEventCreate(&ev0), "ev0");
        check_cuda(cudaEventCreate(&ev1), "ev1");
        constexpr int ITERS = 30;
        check_cuda(cudaEventRecord(ev0, stream), "rec0");
        for (int it = 0; it < ITERS; ++it) {
            sparse_index::QsaIndexedSelector::select(
                stream, d_q.as<fp16>(), qsa_store.view(),
                d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                d_score.as<uint32_t>(), d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                T_bench, 1, static_cast<int>(NUM_VIRT_BLOCKS), static_cast<int>(NUM_POOLS),
                BLOCK_SIZE, CR, IDX_H, IDX_DK, TOPK, 64, use_mma);
        }
        check_cuda(cudaEventRecord(ev1, stream), "rec1");
        check_cuda(cudaEventSynchronize(ev1), "sync1");
        float ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        const float us = (ms * 1000.0f) / static_cast<float>(ITERS);
        const double bytes_scanned = static_cast<double>(qsa_store.total_bytes());
        const double gbps = (bytes_scanned / (us * 1e-6)) / 1e9;
        std::printf("[BENCH] 1M-pool (262,144 pools, %.1f MiB int8+fp16) QSA %s (T=%d): %.1f us (%.1f GB/s index scan)\n",
                    static_cast<double>(qsa_store.total_bytes()) / (1024.0 * 1024.0),
                    label, T_bench, us, gbps);
    };

    bench_qsa("decode-halfwarp", 1, false);
    bench_qsa("decode-halfwarp", 8, false);
    bench_qsa("prefill-mma", 64, true);

    // Tiered KV promote benchmark on synthetic 1M tiered KV (65,536 virt / 4,096 GPU hot):
    // compare sub-block (slot_tokens=4, 2,304 B/slot) vs full-block (slot_tokens=16, 9,216 B/slot).
    std::vector<int32_t> sel_blocks(TOPK);
    for (uint32_t i = 0; i < TOPK; ++i) sel_blocks[i] = static_cast<int32_t>(i * 509u);
    d_sb.upload(sel_blocks, stream);
    d_sc.upload(std::vector<int32_t>{static_cast<int32_t>(TOPK)}, stream);
    d_qs.upload(std::vector<uint32_t>{0u, 1u}, stream);
    d_ctx.upload(std::vector<uint32_t>{MAX_SEQ - 1u}, stream);

    tiered_cache::TieredPromoteScratch promote_scratch;
    promote_scratch.ensure(tiered_cache::PROMOTE_MAX_COLD_QUEUE);

    for (uint32_t bench_slot_tokens : {4u, 16u}) {
        tiered_cache::TieredKvLayer layer;
        layer.init(NUM_VIRT_BLOCKS, GPU_HOT_BLOCKS, NKV, BLOCK_SIZE, stream, bench_slot_tokens);
        const auto view = layer.view();
        tiered_cache::TieredKvInvalidator invalidator;
        invalidator.init({view});

        auto bench_promote = [&](const char* label, int miss_count) {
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
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            check_cuda(cudaEventCreate(&ev0), "ev0");
            check_cuda(cudaEventCreate(&ev1), "ev1");
            constexpr int ITERS = 30;
            float total_ms = 0.0f;
            for (int it = 0; it < ITERS; ++it) {
                if (miss_count > 0) invalidator.invalidate_async(stream, inv_list.data(), inv_list.size());
                check_cuda(cudaEventRecord(ev0, stream), "rec0");
                tiered_cache::launch_promote_kv(
                    stream, view, promote_scratch,
                    d_qs.as<uint32_t>(), d_ctx.as<uint32_t>(), d_bt.as<int32_t>(),
                    d_sb.as<int32_t>(), d_sc.as<int32_t>(),
                    1, 1, static_cast<int>(NUM_VIRT_BLOCKS),
                    NKV, BLOCK_SIZE, CR, TOPK, true);
                check_cuda(cudaEventRecord(ev1, stream), "rec1");
                check_cuda(cudaEventSynchronize(ev1), "sync1");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                total_ms += ms;
            }
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            std::printf("[BENCH] 1M Tiered KV launch_promote_kv (slot_tokens=%u, %uB/slot, %s, %d misses): %.1f us\n",
                        bench_slot_tokens, 2u * layer.slot_bytes, label, miss_count,
                        (total_ms * 1000.0f) / static_cast<float>(ITERS));
        };

        bench_promote("hot-95%", 25);
        bench_promote("warm-90%", 51);
        bench_promote("cold-0%", 512);
    }
    cudaStreamDestroy(stream);
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
            bench_1m_sparse_index_and_promote();
            return 0;
        }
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
        test_phase0_and_phase2_geometry();
        test_sparse_index_int8_parity_and_accuracy();
        test_fusion_point1_and_point2();
        test_async_cross_layer_prefetch();
        test_adaptive_grouped_prefill();
        test_promote_plan_parallel_clock_lru();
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
