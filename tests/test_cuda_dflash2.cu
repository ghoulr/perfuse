/*
Verification & benchmark suite for Native CUDA DFlash2 Backbone Engine (qwen4_dflash2.cuh):
  - Test 1A: Exact CPU FP32 reference vs GPU for individual kernels:
    * conv_prepare & conv_finish_add_rmsnorm (multi-block boundary reset & BF16 rounding)
    * qkv_norm_rope_block (per-head QK-Norm + full NeoX RoPE across large positions)
    * swa_causal_attn (D=128 fast path & D=64 generic path, ring wrap-around past sliding_window,
      sliding window truncation, and stale-ring guard)
    * extract_topk_candidates (FP16 & BF16, V=248320 + small/tail V, exact tie-breaking to lowest id,
      NaN/-inf immunity, output_multiplier + softcap)
    * selector_score_and_walk (greedy + stochastic with shared uniforms + Philox reproducibility & distribution)
  - Test 1B: Full 5-layer DFlash2Engine end-to-end vs CPU reference:
    * Weight loader validation (BF16/F16/F32 conversion + fast-fail on unknown/duplicate/mismatch/missing)
    * materialize_ctx_kv_ragged (long prefill > sliding_window truncation + multi-seq)
    * forward_block (pred_bf16, pred_fp16, full_bf16)
    * materialize_ctx_kv_verify_batch (GPU-resident conditional write & ring pointer advance)
    * CUDA Graph capture & bit-exact replay vs eager execution
  - Test 2: Elastic ring KV pool growth (1->2->4->6->8) & trim_pool_if_idle(2) VRAM reclamation + post-trim exactness
  - Test 3: Real incoai/Qwen4-35B-A3B-DFlash2 safetensors checkpoint load (81 BF16 tensors),
    finite checks for B=1 and B=4, and RTX 4090 latency benchmark (eager & CUDA Graph)

Build & run:
  cmake --build pkg/backend_cuda/csrc/build --target test_cuda_dflash2 -j
  flock /tmp/perfuse-gpu.lock pkg/backend_cuda/csrc/build/test_cuda_dflash2
*/

#include "qwen4_dflash2.cuh"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using namespace qwen4_dflash2;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

inline uint16_t f32_to_bf16(float f) { return host_f32_to_bf16_bits(f); }
inline float bf16_to_f32(uint16_t b) { return host_bf16_bits_to_f32(b); }
inline float bf16_round(float f) { return bf16_to_f32(f32_to_bf16(f)); }

uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_to_f32(uint16_t h) {
    return host_f16_bits_to_f32(h);
}

struct ErrorStats {
    float max_abs = 0.0f;
    double cos_sim = 1.0;
};

ErrorStats compare_f32(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "compare_f32 size mismatch");
    ErrorStats st{};
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        require(std::isfinite(got[i]), "non-finite GPU output at index " + std::to_string(i));
        float diff = std::fabs(got[i] - ref[i]);
        if (diff > st.max_abs) st.max_abs = diff;
        dot += static_cast<double>(got[i]) * static_cast<double>(ref[i]);
        ng += static_cast<double>(got[i]) * static_cast<double>(got[i]);
        nr += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    st.cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 1.0;
    return st;
}

std::vector<float> download_bf16_as_f32(const DFlash2Buf& buf, size_t n) {
    std::vector<uint16_t> raw(n);
    check_cuda(cudaMemcpy(raw.data(), buf.ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "download bf16");
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(raw[i]);
    return out;
}

std::vector<float> download_fp16_as_f32(const DFlash2Buf& buf, size_t n) {
    std::vector<uint16_t> raw(n);
    check_cuda(cudaMemcpy(raw.data(), buf.ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "download fp16");
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(raw[i]);
    return out;
}

DFlash2Buf upload_bf16_vec(const std::vector<uint16_t>& v) {
    DFlash2Buf b;
    b.alloc_exact(v.size() * sizeof(uint16_t));
    check_cuda(cudaMemcpy(b.ptr, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "upload bf16");
    return b;
}

template <typename T>
DFlash2Buf upload_vec(const std::vector<T>& v) {
    DFlash2Buf b;
    b.alloc_exact(v.size() * sizeof(T));
    if (!v.empty()) {
        check_cuda(cudaMemcpy(b.ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload vec");
    }
    return b;
}

template <typename T>
std::vector<T> download_vec(const DFlash2Buf& b, size_t n) {
    std::vector<T> out(n);
    if (n > 0) {
        check_cuda(cudaMemcpy(out.data(), b.ptr, n * sizeof(T), cudaMemcpyDeviceToHost), "download vec");
    }
    return out;
}

std::vector<uint16_t> random_bf16(std::mt19937& rng, size_t n, float scale = 0.25f) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(dist(rng));
    return out;
}

// ============================================================================
// CPU FP32 Reference Implementations
// ============================================================================

std::vector<float> cpu_gemm_bf16(const std::vector<uint16_t>& X, const std::vector<uint16_t>& W, int M, int N, int K) {
    std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += bf16_to_f32(X[static_cast<size_t>(m) * K + k]) *
                       bf16_to_f32(W[static_cast<size_t>(n) * K + k]);
            }
            Y[static_cast<size_t>(m) * N + n] = bf16_round(acc);
        }
    }
    return Y;
}

std::vector<uint16_t> f32_vec_to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = f32_to_bf16(v[i]);
    return out;
}

std::vector<uint16_t> cpu_rmsnorm(const std::vector<uint16_t>& X, const std::vector<uint16_t>& W,
                                  int M, int H, float eps) {
    std::vector<uint16_t> Y(static_cast<size_t>(M) * H);
    for (int m = 0; m < M; ++m) {
        double sq = 0.0;
        for (int c = 0; c < H; ++c) {
            float v = bf16_to_f32(X[static_cast<size_t>(m) * H + c]);
            sq += static_cast<double>(v) * v;
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
        for (int c = 0; c < H; ++c) {
            float v = bf16_to_f32(X[static_cast<size_t>(m) * H + c]);
            float w = bf16_to_f32(W[c]);
            Y[static_cast<size_t>(m) * H + c] = f32_to_bf16(v * rstd * w);
        }
    }
    return Y;
}

std::vector<uint16_t> cpu_conv_prepare(
    const std::vector<uint16_t>& C, const std::vector<uint16_t>& X, const std::vector<uint16_t>& base,
    int M, int H, int block_size, int taps, int num_groups, int group_size
) {
    const int nc = 2 * taps * num_groups;
    std::vector<uint16_t> Y(static_cast<size_t>(M) * H);
    for (int t = 0; t < M; ++t) {
        int pos = t % block_size;
        for (int c = 0; c < H; ++c) {
            int g = c / group_size;
            float acc = 0.0f;
            for (int j = 0; j < taps; ++j) {
                if (pos >= j) {
                    float coef = bf16_to_f32(base[static_cast<size_t>(j) * H + c]) +
                                 bf16_to_f32(C[static_cast<size_t>(t) * nc + j * num_groups + g]);
                    acc += coef * bf16_to_f32(X[static_cast<size_t>(t - j) * H + c]);
                }
            }
            Y[static_cast<size_t>(t) * H + c] = f32_to_bf16(acc);
        }
    }
    return Y;
}

void cpu_conv_finish_add_rmsnorm(
    const std::vector<uint16_t>& X, const std::vector<uint16_t>& C, const std::vector<uint16_t>& base,
    const std::vector<uint16_t>& res_in, const std::vector<uint16_t>& norm_w,
    int M, int H, int block_size, int taps, int num_groups, int group_size, float eps,
    std::vector<uint16_t>& res_out, std::vector<uint16_t>& y_out
) {
    const int nc = 2 * taps * num_groups;
    res_out.resize(static_cast<size_t>(M) * H);
    y_out.resize(static_cast<size_t>(M) * H);
    std::vector<float> s_row(H);
    for (int t = 0; t < M; ++t) {
        int pos = t % block_size;
        double sq = 0.0;
        for (int c = 0; c < H; ++c) {
            int g = c / group_size;
            float acc = 0.0f;
            for (int j = 0; j < taps; ++j) {
                if (pos >= j) {
                    float coef = bf16_to_f32(base[static_cast<size_t>(taps + j) * H + c]) +
                                 bf16_to_f32(C[static_cast<size_t>(t) * nc + (taps + j) * num_groups + g]);
                    acc += coef * bf16_to_f32(X[static_cast<size_t>(t - j) * H + c]);
                }
            }
            float s = bf16_round(acc) + bf16_to_f32(res_in[static_cast<size_t>(t) * H + c]);
            res_out[static_cast<size_t>(t) * H + c] = f32_to_bf16(s);
            s_row[c] = s;
            sq += static_cast<double>(s) * s;
        }
        float rstd = 1.0f / std::sqrt(static_cast<float>(sq / H) + eps);
        for (int c = 0; c < H; ++c) {
            y_out[static_cast<size_t>(t) * H + c] = f32_to_bf16(s_row[c] * rstd * bf16_to_f32(norm_w[c]));
        }
    }
}

void cpu_head_norm_rope(
    const uint16_t* src, const std::vector<uint16_t>& norm_w, const std::vector<double>& inv_freq,
    int head_dim, int pos, float eps, uint16_t* dst
) {
    const int half = head_dim / 2;
    double sq = 0.0;
    for (int i = 0; i < head_dim; ++i) {
        float v = bf16_to_f32(src[i]);
        sq += static_cast<double>(v) * v;
    }
    float rstd = 1.0f / std::sqrt(static_cast<float>(sq / head_dim) + eps);
    for (int i = 0; i < half; ++i) {
        float a = bf16_round(bf16_to_f32(src[i]) * rstd * bf16_to_f32(norm_w[i]));
        float b = bf16_round(bf16_to_f32(src[i + half]) * rstd * bf16_to_f32(norm_w[i + half]));
        double angle = static_cast<double>(pos) * inv_freq[static_cast<size_t>(i)];
        float cf = static_cast<float>(std::cos(angle));
        float sf = static_cast<float>(std::sin(angle));
        dst[i] = f32_to_bf16(a * cf - b * sf);
        dst[i + half] = f32_to_bf16(b * cf + a * sf);
    }
}

std::vector<uint16_t> cpu_swa_causal_attn(
    const std::vector<uint16_t>& Q,
    const std::vector<uint16_t>& K_local,
    const std::vector<uint16_t>& V_local,
    const std::vector<uint16_t>& K_ring,
    const std::vector<uint16_t>& V_ring,
    const std::vector<int32_t>& seq_slots,
    const std::vector<int32_t>& anchor_positions,
    const std::vector<int32_t>& valid_start,
    const std::vector<int32_t>& valid_end,
    int B, int block_size, int num_heads, int num_kv_heads, int head_dim, int sliding_window
) {
    const int M = B * block_size;
    const int gqa = num_heads / num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<uint16_t> O(static_cast<size_t>(M) * num_heads * head_dim);

    for (int b = 0; b < B; ++b) {
        int slot = seq_slots[b];
        int anchor = anchor_positions[b];
        for (int j = 0; j < block_size; ++j) {
            int t = b * block_size + j;
            int q_pos = anchor + j;
            int ctx_start = 0, ctx_end = 0;
            if (slot >= 0 && !K_ring.empty() && valid_end[slot] == anchor && valid_end[slot] > valid_start[slot]) {
                int win_lo = (q_pos >= sliding_window - 1) ? (q_pos - (sliding_window - 1)) : 0;
                ctx_start = std::max(valid_start[slot], win_lo);
                ctx_end = std::max(ctx_start, anchor);
            }
            int ctx_len = ctx_end - ctx_start;
            int local_len = j + 1;
            int total_kv = ctx_len + local_len;

            for (int qh = 0; qh < num_heads; ++qh) {
                int kvh = qh / gqa;
                const uint16_t* q_ptr = Q.data() + (static_cast<size_t>(t) * num_heads + qh) * head_dim;
                std::vector<float> scores(static_cast<size_t>(total_kv));
                float max_s = -std::numeric_limits<float>::infinity();
                for (int idx = 0; idx < total_kv; ++idx) {
                    const uint16_t* k_ptr = nullptr;
                    if (idx < ctx_len) {
                        int p = ctx_start + idx;
                        int rp = p % sliding_window;
                        k_ptr = K_ring.data() +
                                ((static_cast<size_t>(slot) * sliding_window + rp) * num_kv_heads + kvh) * head_dim;
                    } else {
                        int s = idx - ctx_len;
                        k_ptr = K_local.data() +
                                ((static_cast<size_t>(b) * block_size + s) * num_kv_heads + kvh) * head_dim;
                    }
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += bf16_to_f32(q_ptr[d]) * bf16_to_f32(k_ptr[d]);
                    }
                    scores[idx] = dot * scale;
                    if (scores[idx] > max_s) max_s = scores[idx];
                }
                double sum_e = 0.0;
                std::vector<float> probs(static_cast<size_t>(total_kv));
                for (int idx = 0; idx < total_kv; ++idx) {
                    probs[idx] = std::exp(scores[idx] - max_s);
                    sum_e += probs[idx];
                }
                uint16_t* o_ptr = O.data() + (static_cast<size_t>(t) * num_heads + qh) * head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    double acc = 0.0;
                    for (int idx = 0; idx < total_kv; ++idx) {
                        const uint16_t* v_ptr = nullptr;
                        if (idx < ctx_len) {
                            int p = ctx_start + idx;
                            int rp = p % sliding_window;
                            v_ptr = V_ring.data() +
                                    ((static_cast<size_t>(slot) * sliding_window + rp) * num_kv_heads + kvh) * head_dim;
                        } else {
                            int s = idx - ctx_len;
                            v_ptr = V_local.data() +
                                    ((static_cast<size_t>(b) * block_size + s) * num_kv_heads + kvh) * head_dim;
                        }
                        acc += (probs[idx] / sum_e) * bf16_to_f32(v_ptr[d]);
                    }
                    o_ptr[d] = f32_to_bf16(static_cast<float>(acc));
                }
            }
        }
    }
    return O;
}

// ============================================================================
// Test 1A: Individual Kernel Exactness vs CPU Reference
// ============================================================================

void test_conv_kernels(cudaStream_t stream) {
    std::mt19937 rng(1001);
    const int B = 3, block_size = 8, M = B * block_size, H = 256, taps = 2, GS = 16, G = H / GS;
    const float eps = 1e-6f;

    auto X = random_bf16(rng, static_cast<size_t>(M) * H);
    auto C = random_bf16(rng, static_cast<size_t>(M) * 2 * taps * G);
    auto base = random_bf16(rng, static_cast<size_t>(2) * taps * H);
    auto res_in = random_bf16(rng, static_cast<size_t>(M) * H);
    auto norm_w = random_bf16(rng, H, 1.0f);

    auto d_X = upload_bf16_vec(X);
    auto d_C = upload_bf16_vec(C);
    auto d_base = upload_bf16_vec(base);
    auto d_res = upload_bf16_vec(res_in);
    auto d_w = upload_bf16_vec(norm_w);
    DFlash2Buf d_Y, d_Y2;
    d_Y.alloc_exact(X.size() * 2);
    d_Y2.alloc_exact(X.size() * 2);

    conv_prepare_kernel<<<M, 256, 0, stream>>>(
        d_C.as<__nv_bfloat16>(), d_X.as<__nv_bfloat16>(), d_base.as<__nv_bfloat16>(),
        d_Y.as<__nv_bfloat16>(), H, block_size, taps, G, GS);
    check_cuda(cudaStreamSynchronize(stream), "sync conv_prepare");

    auto ref_prep_b = cpu_conv_prepare(C, X, base, M, H, block_size, taps, G, GS);
    std::vector<float> ref_prep(ref_prep_b.size());
    for (size_t i = 0; i < ref_prep.size(); ++i) ref_prep[i] = bf16_to_f32(ref_prep_b[i]);
    auto st_prep = compare_f32(download_bf16_as_f32(d_Y, ref_prep.size()), ref_prep);
    require(st_prep.max_abs == 0.0f, "conv_prepare mismatch: max_abs=" + std::to_string(st_prep.max_abs));

    // In-place residual alias test (d_res passed as both res_in and res_out).
    conv_finish_add_rmsnorm_kernel<<<M, 256, H * sizeof(float), stream>>>(
        d_X.as<__nv_bfloat16>(), d_C.as<__nv_bfloat16>(),
        d_base.as<__nv_bfloat16>() + static_cast<size_t>(taps) * H,
        d_res.as<__nv_bfloat16>(), d_w.as<__nv_bfloat16>(),
        d_res.as<__nv_bfloat16>(), d_Y2.as<__nv_bfloat16>(),
        H, block_size, taps, G, GS, eps, false);
    check_cuda(cudaStreamSynchronize(stream), "sync conv_finish");

    std::vector<uint16_t> ref_res_b, ref_y_b;
    cpu_conv_finish_add_rmsnorm(X, C, base, res_in, norm_w, M, H, block_size, taps, G, GS, eps, ref_res_b, ref_y_b);
    std::vector<float> ref_res(ref_res_b.size()), ref_y(ref_y_b.size());
    for (size_t i = 0; i < ref_res.size(); ++i) {
        ref_res[i] = bf16_to_f32(ref_res_b[i]);
        ref_y[i] = bf16_to_f32(ref_y_b[i]);
    }
    auto st_res = compare_f32(download_bf16_as_f32(d_res, ref_res.size()), ref_res);
    auto st_y = compare_f32(download_bf16_as_f32(d_Y2, ref_y.size()), ref_y);
    require(st_res.max_abs == 0.0f, "conv_finish residual mismatch: max_abs=" + std::to_string(st_res.max_abs));
    require(st_y.max_abs <= 1e-2f && st_y.cos_sim > 0.999999,
            "conv_finish rmsnorm mismatch: max_abs=" + std::to_string(st_y.max_abs));
    std::printf("[PASS] Test 1A.1 conv_prepare & conv_finish_add_rmsnorm (res max_abs=%.6f, y max_abs=%.6f, cos=%.7f)\n",
                st_res.max_abs, st_y.max_abs, st_y.cos_sim);
}

void test_qkv_norm_rope_and_swa_attn(cudaStream_t stream) {
    std::mt19937 rng(1002);
    for (int head_dim : {128, 64}) {
        const int B = 3, block_size = 8, M = B * block_size;
        const int NH = 8, NKV = 2, W = 32;
        const int Q_dim = NH * head_dim, KV_dim = NKV * head_dim;
        const float eps = 1e-6f;
        const double theta = 10000000.0;

        std::vector<double> inv_freq(head_dim / 2);
        for (int i = 0; i < head_dim / 2; ++i) {
            inv_freq[i] = 1.0 / std::pow(theta, static_cast<double>(2 * i) / head_dim);
        }

        auto qkv = random_bf16(rng, static_cast<size_t>(M) * (Q_dim + 2 * KV_dim));
        auto q_nw = random_bf16(rng, head_dim, 1.0f);
        auto k_nw = random_bf16(rng, head_dim, 1.0f);
        // Test 3 sequences:
        //   b=0: ring wrapped around past W=32 (valid_start=48, valid_end=80, anchor=80)
        //   b=1: partial ring (valid_start=0, valid_end=12, anchor=12)
        //   b=2: stale ring mismatch (valid_start=0, valid_end=10, anchor=100000 -> must attend 0 ctx!)
        std::vector<int32_t> anchor_pos = {80, 12, 100000};
        std::vector<int32_t> seq_slots = {0, 1, 2};
        std::vector<int32_t> valid_start = {48, 0, 0};
        std::vector<int32_t> valid_end = {80, 12, 10};

        auto d_qkv = upload_bf16_vec(qkv);
        auto d_qn = upload_bf16_vec(q_nw);
        auto d_kn = upload_bf16_vec(k_nw);
        auto d_inv = upload_vec(inv_freq);
        auto d_ap = upload_vec(anchor_pos);
        DFlash2Buf d_q, d_k, d_v;
        d_q.alloc_exact(static_cast<size_t>(M) * Q_dim * 2);
        d_k.alloc_exact(static_cast<size_t>(M) * KV_dim * 2);
        d_v.alloc_exact(static_cast<size_t>(M) * KV_dim * 2);

        qkv_norm_rope_block_kernel<<<dim3(NH + NKV, M), 32, 0, stream>>>(
            d_qkv.as<__nv_bfloat16>(), d_qn.as<__nv_bfloat16>(), d_kn.as<__nv_bfloat16>(),
            d_inv.as<double>(), d_ap.as<int32_t>(),
            d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
            NH, NKV, head_dim, block_size, eps, false);
        check_cuda(cudaStreamSynchronize(stream), "sync qkv_norm_rope");

        std::vector<uint16_t> ref_q(static_cast<size_t>(M) * Q_dim);
        std::vector<uint16_t> ref_k(static_cast<size_t>(M) * KV_dim);
        std::vector<uint16_t> ref_v(static_cast<size_t>(M) * KV_dim);
        for (int t = 0; t < M; ++t) {
            int pos = anchor_pos[t / block_size] + (t % block_size);
            const uint16_t* row = qkv.data() + static_cast<size_t>(t) * (Q_dim + 2 * KV_dim);
            for (int h = 0; h < NH; ++h) {
                cpu_head_norm_rope(row + h * head_dim, q_nw, inv_freq, head_dim, pos, eps,
                                   ref_q.data() + (static_cast<size_t>(t) * NH + h) * head_dim);
            }
            for (int kvh = 0; kvh < NKV; ++kvh) {
                cpu_head_norm_rope(row + Q_dim + kvh * head_dim, k_nw, inv_freq, head_dim, pos, eps,
                                   ref_k.data() + (static_cast<size_t>(t) * NKV + kvh) * head_dim);
                std::memcpy(ref_v.data() + (static_cast<size_t>(t) * NKV + kvh) * head_dim,
                            row + Q_dim + KV_dim + kvh * head_dim, head_dim * sizeof(uint16_t));
            }
        }
        std::vector<float> ref_qf(ref_q.size()), ref_kf(ref_k.size());
        for (size_t i = 0; i < ref_q.size(); ++i) ref_qf[i] = bf16_to_f32(ref_q[i]);
        for (size_t i = 0; i < ref_k.size(); ++i) ref_kf[i] = bf16_to_f32(ref_k[i]);
        auto st_q = compare_f32(download_bf16_as_f32(d_q, ref_qf.size()), ref_qf);
        auto st_k = compare_f32(download_bf16_as_f32(d_k, ref_kf.size()), ref_kf);
        require(st_q.max_abs <= 1e-2f && st_q.cos_sim > 0.99999, "q_norm_rope mismatch");
        require(st_k.max_abs <= 1e-2f && st_k.cos_sim > 0.99999, "k_norm_rope mismatch");

        // SWA causal attention over populated ring (3 slots x W=32).
        auto k_ring = random_bf16(rng, static_cast<size_t>(3) * W * KV_dim);
        auto v_ring = random_bf16(rng, static_cast<size_t>(3) * W * KV_dim);
        auto d_kr = upload_bf16_vec(k_ring);
        auto d_vr = upload_bf16_vec(v_ring);
        auto d_slots = upload_vec(seq_slots);
        auto d_vs = upload_vec(valid_start);
        auto d_ve = upload_vec(valid_end);
        DFlash2Buf d_o;
        d_o.alloc_exact(static_cast<size_t>(M) * Q_dim * 2);

        if (head_dim == 128) {
            swa_causal_attn_d128_kernel<<<dim3(NH, M), 256, 0, stream>>>(
                d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
                d_kr.as<__nv_bfloat16>(), d_vr.as<__nv_bfloat16>(),
                d_slots.as<int32_t>(), d_ap.as<int32_t>(), d_vs.as<int32_t>(), d_ve.as<int32_t>(),
                d_o.as<__nv_bfloat16>(), 3, NH, NKV, block_size, W, true);
        } else {
            swa_causal_attn_generic_kernel<<<dim3(NH, M), 128, 0, stream>>>(
                d_q.as<__nv_bfloat16>(), d_k.as<__nv_bfloat16>(), d_v.as<__nv_bfloat16>(),
                d_kr.as<__nv_bfloat16>(), d_vr.as<__nv_bfloat16>(),
                d_slots.as<int32_t>(), d_ap.as<int32_t>(), d_vs.as<int32_t>(), d_ve.as<int32_t>(),
                d_o.as<__nv_bfloat16>(), 3, NH, NKV, head_dim, block_size, W, true);
        }
        check_cuda(cudaStreamSynchronize(stream), "sync swa_attn");

        auto ref_o_b = cpu_swa_causal_attn(ref_q, ref_k, ref_v, k_ring, v_ring,
                                           seq_slots, anchor_pos, valid_start, valid_end,
                                           B, block_size, NH, NKV, head_dim, W);
        std::vector<float> ref_of(ref_o_b.size());
        for (size_t i = 0; i < ref_of.size(); ++i) ref_of[i] = bf16_to_f32(ref_o_b[i]);
        auto st_o = compare_f32(download_bf16_as_f32(d_o, ref_of.size()), ref_of);
        require(st_o.max_abs <= 5e-3f && st_o.cos_sim > 0.99999,
                "swa_attn D=" + std::to_string(head_dim) + " mismatch: max_abs=" + std::to_string(st_o.max_abs));
        std::printf("[PASS] Test 1A.2 qkv_norm_rope + swa_causal_attn (D=%d, max_abs=%.6f, cos=%.7f)\n",
                    head_dim, st_o.max_abs, st_o.cos_sim);
    }
}

void test_topk_candidates(cudaStream_t stream, cublasLtHandle_t lt) {
    // Minimal finalized engine just for extract_topk_candidates scratch.
    DFlash2Config cfg{};
    cfg.hidden_size = 32;
    cfg.intermediate_size = 64;
    cfg.num_hidden_layers = 1;
    cfg.vocab_size = 248320;
    cfg.num_attention_heads = 2;
    cfg.num_key_value_heads = 1;
    cfg.head_dim = 16;
    cfg.sliding_window = 16;
    cfg.block_size = 8;
    cfg.num_context_features = 1;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 16;
    cfg.selector_top_k = 16;
    cfg.max_batch = 2;

    // Test topk kernels directly across V = 248320 (FP16 + softcap), V = 4100 (tail chunk < K, BF16), V = 64 (all -inf/NaN).
    std::mt19937 rng(1003);
    auto run_case = [&](int N_rows, int V, bool use_bf16, float mult, float softcap, bool inject_all_ninf) {
        const int K = 16;
        const int num_chunks = (V + TOPK_CHUNK_ELEMS - 1) / TOPK_CHUNK_ELEMS;
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<uint16_t> raw(static_cast<size_t>(N_rows) * V);
        std::vector<float> f32(static_cast<size_t>(N_rows) * V);
        for (int r = 0; r < N_rows; ++r) {
            for (int c = 0; c < V; ++c) {
                float val = inject_all_ninf ? -std::numeric_limits<float>::infinity() : dist(rng);
                if (!inject_all_ninf && r == 0 && c % 777 == 0 && c < 20000) {
                    val = 7.5f; // Inject exact ties across multiple chunks!
                }
                if (!inject_all_ninf && r == 1 && (c == 5 || c == 4097 || c == V - 1)) {
                    val = std::numeric_limits<float>::quiet_NaN();
                }
                if (use_bf16) {
                    uint16_t b = f32_to_bf16(val);
                    raw[static_cast<size_t>(r) * V + c] = b;
                    f32[static_cast<size_t>(r) * V + c] = bf16_to_f32(b);
                } else {
                    uint16_t h = f32_to_f16(val);
                    raw[static_cast<size_t>(r) * V + c] = h;
                    f32[static_cast<size_t>(r) * V + c] = f16_to_f32(h);
                }
            }
        }
        auto d_logits = upload_vec(raw);
        DFlash2Buf d_s1v, d_s1i, d_ids, d_vals;
        d_s1v.alloc_exact(static_cast<size_t>(N_rows) * num_chunks * K * sizeof(float));
        d_s1i.alloc_exact(static_cast<size_t>(N_rows) * num_chunks * K * sizeof(uint32_t));
        d_ids.alloc_exact(static_cast<size_t>(N_rows) * K * sizeof(uint32_t));
        d_vals.alloc_exact(static_cast<size_t>(N_rows) * K * sizeof(float));

        if (use_bf16) {
            topk_stage1_kernel<__nv_bfloat16><<<dim3(num_chunks, N_rows), TOPK_STAGE1_THREADS, 0, stream>>>(
                d_logits.as<__nv_bfloat16>(), d_s1v.as<float>(), d_s1i.as<uint32_t>(), V, V, K, num_chunks);
        } else {
            topk_stage1_kernel<__half><<<dim3(num_chunks, N_rows), TOPK_STAGE1_THREADS, 0, stream>>>(
                d_logits.as<__half>(), d_s1v.as<float>(), d_s1i.as<uint32_t>(), V, V, K, num_chunks);
        }
        topk_stage2_kernel<<<N_rows, TOPK_STAGE1_THREADS, 0, stream>>>(
            d_s1v.as<float>(), d_s1i.as<uint32_t>(), d_ids.as<uint32_t>(), d_vals.as<float>(),
            num_chunks * K, K, mult, softcap);
        check_cuda(cudaStreamSynchronize(stream), "sync topk");

        auto got_ids = download_vec<uint32_t>(d_ids, static_cast<size_t>(N_rows) * K);
        auto got_vals = download_vec<float>(d_vals, static_cast<size_t>(N_rows) * K);

        for (int r = 0; r < N_rows; ++r) {
            std::vector<std::pair<float, uint32_t>> pairs(static_cast<size_t>(V));
            for (int c = 0; c < V; ++c) {
                float v = f32[static_cast<size_t>(r) * V + c];
                if (std::isnan(v)) v = -std::numeric_limits<float>::infinity();
                pairs[c] = {v, static_cast<uint32_t>(c)};
            }
            std::partial_sort(pairs.begin(), pairs.begin() + K, pairs.end(),
                              [](const auto& a, const auto& b) {
                                  if (a.first != b.first) return a.first > b.first;
                                  return a.second < b.second;
                              });
            for (int k = 0; k < K; ++k) {
                uint32_t exp_id = pairs[k].second;
                float exp_v = pairs[k].first * mult;
                if (softcap > 0.0f) exp_v = std::tanh(exp_v / softcap) * softcap;
                require(got_ids[r * K + k] == exp_id,
                        "topk id mismatch at row " + std::to_string(r) + " k=" + std::to_string(k) +
                        " got=" + std::to_string(got_ids[r * K + k]) + " exp=" + std::to_string(exp_id));
                if (std::isfinite(exp_v)) {
                    require(std::fabs(got_vals[r * K + k] - exp_v) < 1e-5f, "topk val mismatch");
                } else {
                    require(got_vals[r * K + k] == exp_v, "topk inf mismatch");
                }
            }
        }
    };

    (void)lt;
    (void)cfg;
    run_case(7, 248320, false, 0.85f, 30.0f, false); // Full Qwen4 vocab, FP16, ties, NaNs, mult+softcap
    run_case(4, 4100, true, 1.0f, 0.0f, false);      // Tail chunk with only 4 cols < K=16, BF16
    run_case(2, 64, false, 1.0f, 0.0f, true);        // All -inf -> must return distinct 0..15
    std::printf("[PASS] Test 1A.3 extract_topk_candidates (V=248320 FP16+softcap, V=4100 tail BF16, all-ninf ties)\n");
}

void test_selector_score_and_walk(cudaStream_t stream, cublasLtHandle_t lt) {
    std::mt19937 rng(1004);
    const int B = 4, S = 7, K = 16, R = 256, V = 512, H = 64;

    auto pred_cb = random_bf16(rng, static_cast<size_t>(V) * R, 0.2f);
    auto succ_cb = random_bf16(rng, static_cast<size_t>(V) * R, 0.2f);
    auto proj_h = random_bf16(rng, static_cast<size_t>(B * S) * R, 0.3f);
    std::vector<uint32_t> anchors(B), cand_ids(static_cast<size_t>(B * S * K));
    std::vector<float> unary(static_cast<size_t>(B * S * K));
    std::uniform_int_distribution<uint32_t> tok_dist(0, V - 1);
    std::uniform_real_distribution<float> u_dist(-2.0f, 2.0f);
    for (int b = 0; b < B; ++b) anchors[b] = tok_dist(rng);
    for (size_t i = 0; i < cand_ids.size(); ++i) {
        cand_ids[i] = tok_dist(rng);
        unary[i] = u_dist(rng);
    }

    auto d_pred = upload_bf16_vec(pred_cb);
    auto d_succ = upload_bf16_vec(succ_cb);
    auto d_proj_h = upload_bf16_vec(proj_h);
    auto d_anc = upload_vec(anchors);
    auto d_cands = upload_vec(cand_ids);
    auto d_unary = upload_vec(unary);
    DFlash2Buf d_scores;
    d_scores.alloc_exact(static_cast<size_t>(B * S * K * K) * sizeof(float));

    selector_score_lattice_kernel<<<dim3(S, B), 256, 0, stream>>>(
        d_pred.as<__nv_bfloat16>(), d_succ.as<__nv_bfloat16>(), d_proj_h.as<__nv_bfloat16>(),
        d_anc.as<uint32_t>(), d_cands.as<uint32_t>(), d_unary.as<float>(),
        d_scores.as<float>(), S, K, R, V);
    check_cuda(cudaStreamSynchronize(stream), "sync selector_score");

    // CPU reference lattice scores.
    std::vector<float> ref_scores(static_cast<size_t>(B * S * K * K), 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int e = 0; e < S; ++e) {
            int num_p = (e == 0) ? 1 : K;
            size_t be = static_cast<size_t>(b) * S + e;
            for (int p = 0; p < num_p; ++p) {
                uint32_t pid = (e == 0) ? anchors[b] : cand_ids[(be - 1) * K + p];
                for (int c = 0; c < K; ++c) {
                    uint32_t cid = cand_ids[be * K + c];
                    float acc = unary[be * K + c];
                    for (int r = 0; r < R; ++r) {
                        acc += bf16_to_f32(pred_cb[static_cast<size_t>(pid) * R + r]) *
                               bf16_to_f32(proj_h[be * R + r]) *
                               bf16_to_f32(succ_cb[static_cast<size_t>(cid) * R + r]);
                    }
                    ref_scores[(be * K + p) * K + c] = acc;
                }
            }
        }
    }

    auto got_scores = download_vec<float>(d_scores, ref_scores.size());
    float max_score_err = 0.0f;
    for (int b = 0; b < B; ++b) {
        for (int e = 0; e < S; ++e) {
            int num_p = (e == 0) ? 1 : K;
            size_t be = static_cast<size_t>(b) * S + e;
            for (int p = 0; p < num_p; ++p) {
                for (int c = 0; c < K; ++c) {
                    size_t idx = (be * K + p) * K + c;
                    max_score_err = std::max(max_score_err, std::fabs(got_scores[idx] - ref_scores[idx]));
                }
            }
        }
    }
    require(max_score_err < 1e-4f, "selector lattice score mismatch: " + std::to_string(max_score_err));

    // Walk test: mix greedy (b=0, 2) and stochastic (b=1, 3) with shared uniforms vs CPU reference.
    std::vector<float> temps = {0.0f, 0.8f, 1.0f, 0.6f};
    std::vector<uint8_t> greedy = {1, 0, 1, 0};
    std::vector<float> uniforms(B * S);
    std::uniform_real_distribution<float> uni01(0.0f, 0.9999f);
    for (auto& u : uniforms) u = uni01(rng);

    auto d_temps = upload_vec(temps);
    auto d_greedy = upload_vec(greedy);
    auto d_uni = upload_vec(uniforms);
    DFlash2Buf d_toks, d_qrows;
    d_toks.alloc_exact(B * S * sizeof(uint32_t));
    d_qrows.alloc_exact(B * S * K * sizeof(float));

    selector_walk_kernel<<<B, 32, 0, stream>>>(
        d_scores.as<float>(), d_cands.as<uint32_t>(), d_temps.as<float>(), d_greedy.as<uint8_t>(),
        nullptr, nullptr, d_uni.as<float>(), d_toks.as<uint32_t>(), d_qrows.as<float>(), S, K);
    check_cuda(cudaStreamSynchronize(stream), "sync selector_walk");

    auto got_toks = download_vec<uint32_t>(d_toks, B * S);
    auto got_q = download_vec<float>(d_qrows, B * S * K);

    for (int b = 0; b < B; ++b) {
        int prev = 0;
        for (int e = 0; e < S; ++e) {
            size_t base = (static_cast<size_t>(b) * S + e) * K;
            std::vector<float> row(K);
            for (int c = 0; c < K; ++c) row[c] = ref_scores[(base + prev) * K + c];
            int exp_idx = 0;
            std::vector<float> exp_q(K, 0.0f);
            if (greedy[b]) {
                float best = row[0];
                for (int c = 1; c < K; ++c) {
                    if (row[c] > best) { best = row[c]; exp_idx = c; }
                }
                exp_q[exp_idx] = 1.0f;
            } else {
                float max_s = -std::numeric_limits<float>::infinity();
                for (int c = 0; c < K; ++c) max_s = std::max(max_s, row[c] / temps[b]);
                float sum = 0.0f;
                for (int c = 0; c < K; ++c) { exp_q[c] = std::exp(row[c] / temps[b] - max_s); sum += exp_q[c]; }
                for (int c = 0; c < K; ++c) exp_q[c] /= sum;
                float u = uniforms[b * S + e], cdf = 0.0f;
                int cnt = 0;
                for (int c = 0; c < K; ++c) {
                    cdf += exp_q[c];
                    if (u >= cdf) ++cnt;
                }
                exp_idx = std::min(cnt, K - 1);
            }
            require(got_toks[b * S + e] == cand_ids[base + exp_idx], "selector_walk token mismatch");
            for (int c = 0; c < K; ++c) {
                require(std::fabs(got_q[base + c] - exp_q[c]) < 1e-5f, "selector_walk q_row mismatch");
            }
            prev = exp_idx;
        }
    }

    // Philox reproducibility + empirical distribution verification (2000 independent trials).
    const int N_TRIALS = 2000;
    std::vector<float> row_scores(K);
    for (int c = 0; c < K; ++c) row_scores[c] = -0.35f * static_cast<float>(c);
    std::vector<float> trial_scores(static_cast<size_t>(N_TRIALS) * K * K, 0.0f);
    std::vector<uint32_t> trial_cands(static_cast<size_t>(N_TRIALS) * K);
    std::vector<float> trial_temps(N_TRIALS, 0.7f);
    std::vector<uint8_t> trial_greedy(N_TRIALS, 0);
    std::vector<uint64_t> trial_seeds(N_TRIALS, 0xCAFEBABE12345678ULL);
    std::vector<uint64_t> trial_steps(N_TRIALS);
    for (int i = 0; i < N_TRIALS; ++i) {
        trial_steps[i] = static_cast<uint64_t>(i);
        for (int c = 0; c < K; ++c) {
            trial_scores[static_cast<size_t>(i) * K * K + c] = row_scores[c];
            trial_cands[static_cast<size_t>(i) * K + c] = static_cast<uint32_t>(c);
        }
    }
    auto d_ts = upload_vec(trial_scores);
    auto d_tc = upload_vec(trial_cands);
    auto d_tt = upload_vec(trial_temps);
    auto d_tg = upload_vec(trial_greedy);
    auto d_tseed = upload_vec(trial_seeds);
    auto d_tstep = upload_vec(trial_steps);
    DFlash2Buf d_out1, d_out2, d_tq;
    d_out1.alloc_exact(N_TRIALS * sizeof(uint32_t));
    d_out2.alloc_exact(N_TRIALS * sizeof(uint32_t));
    d_tq.alloc_exact(static_cast<size_t>(N_TRIALS) * K * sizeof(float));

    selector_walk_kernel<<<N_TRIALS, 32, 0, stream>>>(
        d_ts.as<float>(), d_tc.as<uint32_t>(), d_tt.as<float>(), d_tg.as<uint8_t>(),
        d_tseed.as<uint64_t>(), d_tstep.as<uint64_t>(), nullptr,
        d_out1.as<uint32_t>(), d_tq.as<float>(), 1, K);
    selector_walk_kernel<<<N_TRIALS, 32, 0, stream>>>(
        d_ts.as<float>(), d_tc.as<uint32_t>(), d_tt.as<float>(), d_tg.as<uint8_t>(),
        d_tseed.as<uint64_t>(), d_tstep.as<uint64_t>(), nullptr,
        d_out2.as<uint32_t>(), d_tq.as<float>(), 1, K);
    check_cuda(cudaStreamSynchronize(stream), "sync philox trials");

    auto draw1 = download_vec<uint32_t>(d_out1, N_TRIALS);
    auto draw2 = download_vec<uint32_t>(d_out2, N_TRIALS);
    require(draw1 == draw2, "Philox stochastic walk not reproducible");

    std::vector<int> counts(K, 0);
    for (uint32_t tok : draw1) {
        require(tok < static_cast<uint32_t>(K), "Philox token out of range");
        counts[tok]++;
    }
    auto q0 = download_vec<float>(d_tq, K);
    float max_dist_err = 0.0f;
    for (int c = 0; c < K; ++c) {
        float emp = static_cast<float>(counts[c]) / static_cast<float>(N_TRIALS);
        max_dist_err = std::max(max_dist_err, std::fabs(emp - q0[c]));
    }
    require(max_dist_err < 0.03f, "Philox distribution mismatch: max_err=" + std::to_string(max_dist_err));

    (void)lt;
    (void)H;
    std::printf("[PASS] Test 1A.4 selector_score_and_walk (score_err=%.2e, greedy+stoch exact, philox_dist_err=%.4f)\n",
                max_score_err, max_dist_err);
}

// ============================================================================
// Test 1B: Full 5-Layer End-to-End CPU Reference + Verify Batch + CUDA Graph
// ============================================================================

struct SyntheticModelWeights {
    std::vector<uint16_t> fc, hidden_norm, norm, sel_proj, sel_pred, sel_succ;
    struct Layer {
        std::vector<uint16_t> in_ln, post_ln, attn_base, attn_proj, mlp_base, mlp_proj;
        std::vector<uint16_t> q_proj, k_proj, v_proj, o_proj, q_norm, k_norm;
        std::vector<uint16_t> gate_proj, up_proj, down_proj;
    };
    std::vector<Layer> layers;
};

SyntheticModelWeights build_and_load_synthetic_engine(DFlash2Engine& eng, const DFlash2Config& cfg,
                                                      cudaStream_t stream, cublasLtHandle_t lt, uint32_t seed) {
    std::mt19937 rng(seed);
    eng.init(cfg);

    const int H = cfg.hidden_size, I = cfg.intermediate_size, V = cfg.vocab_size;
    const int Q = cfg.q_dim(), KV = cfg.kv_dim(), D = cfg.head_dim;
    const int K_ctx = cfg.num_context_features, taps = cfg.conv_kernel_size;
    const int conv_out = cfg.conv_proj_out(), R = cfg.selector_rank;

    SyntheticModelWeights w;
    w.fc = random_bf16(rng, static_cast<size_t>(H) * K_ctx * H, 0.06f);
    w.hidden_norm = random_bf16(rng, H, 1.0f);
    w.norm = random_bf16(rng, H, 1.0f);
    w.sel_proj = random_bf16(rng, static_cast<size_t>(R) * H, 0.08f);
    w.sel_pred = random_bf16(rng, static_cast<size_t>(V) * R, 0.1f);
    w.sel_succ = random_bf16(rng, static_cast<size_t>(V) * R, 0.1f);

    // Load using mixed dtypes (BF16, F16, F32) to verify all conversion paths, while keeping exact BF16 copy in w.
    auto load_bf16 = [&](const std::string& name, const std::vector<int64_t>& sh, const std::vector<uint16_t>& buf) {
        eng.load_weight(name, 0, sh, buf.data(), buf.size() * 2);
    };
    auto load_via_f32 = [&](const std::string& name, const std::vector<int64_t>& sh, const std::vector<uint16_t>& buf) {
        std::vector<float> tmp(buf.size());
        for (size_t i = 0; i < buf.size(); ++i) tmp[i] = bf16_to_f32(buf[i]);
        eng.load_weight(name, 2, sh, tmp.data(), tmp.size() * 4);
    };
    auto load_via_f16 = [&](const std::string& name, const std::vector<int64_t>& sh, std::vector<uint16_t>& buf) {
        std::vector<uint16_t> f16(buf.size());
        for (size_t i = 0; i < buf.size(); ++i) {
            f16[i] = f32_to_f16(bf16_to_f32(buf[i]));
            buf[i] = f32_to_bf16(f16_to_f32(f16[i])); // exact round-tripped BF16 value
        }
        eng.load_weight(name, 1, sh, f16.data(), f16.size() * 2);
    };

    load_bf16("fc.weight", {H, K_ctx * H}, w.fc);
    load_via_f32("hidden_norm.weight", {H}, w.hidden_norm);
    load_via_f16("norm.weight", {H}, w.norm);
    load_bf16("candidate_selector.hidden_projection.weight", {R, H}, w.sel_proj);
    load_bf16("candidate_selector.predecessor_codebook", {V, R}, w.sel_pred);
    load_bf16("candidate_selector.successor_codebook", {V, R}, w.sel_succ);

    // Verify fast-fail on duplicate, unknown, malformed layer index, and wrong-shape weights!
    bool caught_dup = false, caught_unk = false, caught_shape = false, caught_junk = false;
    try { load_bf16("fc.weight", {H, K_ctx * H}, w.fc); } catch (const std::runtime_error&) { caught_dup = true; }
    try { load_bf16("bogus.weight", {H}, w.norm); } catch (const std::runtime_error&) { caught_unk = true; }
    try { load_bf16("layers.0.input_layernorm.weight", {H + 1}, w.norm); } catch (const std::runtime_error&) { caught_shape = true; }
    try { load_bf16("layers.0junk.input_layernorm.weight", {H}, w.norm); } catch (const std::runtime_error&) { caught_junk = true; }
    require(caught_dup && caught_unk && caught_shape && caught_junk,
            "load_weight fast-fail checks did not trigger");

    w.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = w.layers[static_cast<size_t>(l)];
        std::string p = "layers." + std::to_string(l) + ".";
        lw.in_ln = random_bf16(rng, H, 1.0f);
        lw.post_ln = random_bf16(rng, H, 1.0f);
        lw.attn_base = random_bf16(rng, static_cast<size_t>(2) * taps * H, 0.25f);
        lw.attn_proj = random_bf16(rng, static_cast<size_t>(conv_out) * H, 0.08f);
        lw.mlp_base = random_bf16(rng, static_cast<size_t>(2) * taps * H, 0.25f);
        lw.mlp_proj = random_bf16(rng, static_cast<size_t>(conv_out) * H, 0.08f);
        lw.q_proj = random_bf16(rng, static_cast<size_t>(Q) * H, 0.08f);
        lw.k_proj = random_bf16(rng, static_cast<size_t>(KV) * H, 0.08f);
        lw.v_proj = random_bf16(rng, static_cast<size_t>(KV) * H, 0.08f);
        lw.o_proj = random_bf16(rng, static_cast<size_t>(H) * Q, 0.08f);
        lw.q_norm = random_bf16(rng, D, 1.0f);
        lw.k_norm = random_bf16(rng, D, 1.0f);
        lw.gate_proj = random_bf16(rng, static_cast<size_t>(I) * H, 0.08f);
        lw.up_proj = random_bf16(rng, static_cast<size_t>(I) * H, 0.08f);
        lw.down_proj = random_bf16(rng, static_cast<size_t>(H) * I, 0.08f);

        load_bf16(p + "input_layernorm.weight", {H}, lw.in_ln);
        load_bf16(p + "post_attention_layernorm.weight", {H}, lw.post_ln);
        load_bf16(p + "attention_conv.base_kernel", {2, taps, H}, lw.attn_base);
        load_bf16(p + "attention_conv.kernel_projection.weight", {conv_out, H}, lw.attn_proj);
        load_bf16(p + "mlp_conv.base_kernel", {2, taps, H}, lw.mlp_base);
        load_bf16(p + "mlp_conv.kernel_projection.weight", {conv_out, H}, lw.mlp_proj);
        load_bf16(p + "self_attn.q_proj.weight", {Q, H}, lw.q_proj);
        load_bf16(p + "self_attn.k_proj.weight", {KV, H}, lw.k_proj);
        load_bf16(p + "self_attn.v_proj.weight", {KV, H}, lw.v_proj);
        load_bf16(p + "self_attn.o_proj.weight", {H, Q}, lw.o_proj);
        load_bf16(p + "self_attn.q_norm.weight", {D}, lw.q_norm);
        load_bf16(p + "self_attn.k_norm.weight", {D}, lw.k_norm);
        load_bf16(p + "mlp.gate_proj.weight", {I, H}, lw.gate_proj);
        load_bf16(p + "mlp.up_proj.weight", {I, H}, lw.up_proj);
        load_bf16(p + "mlp.down_proj.weight", {H, I}, lw.down_proj);
    }

    require(eng.loaded_names.size() == eng.expected_weight_count(), "unexpected loaded weight count");
    eng.finalize(stream, lt);
    return w;
}

void test_full_5layer_end_to_end_and_graph(cudaStream_t stream, cublasLtHandle_t lt) {
    DFlash2Config cfg{};
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_hidden_layers = 5;
    cfg.vocab_size = 512;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128; // Exercises the fast D=128 SWA kernel!
    cfg.sliding_window = 32;
    cfg.block_size = 8;
    cfg.mask_token_id = 511;
    cfg.num_context_features = 5;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 64;
    cfg.selector_top_k = 16;
    cfg.max_batch = 4;

    DFlash2Engine eng;
    auto w = build_and_load_synthetic_engine(eng, cfg, stream, lt, 2026u);
    eng.ensure_pool_capacity(2, stream);

    const int H = cfg.hidden_size, I = cfg.intermediate_size, Q = cfg.q_dim(), KV = cfg.kv_dim();
    const int D = cfg.head_dim, W = cfg.sliding_window, L = cfg.num_hidden_layers;
    const int K_ctx = cfg.num_context_features, taps = cfg.conv_kernel_size;
    const int G = cfg.num_conv_groups(), GS = cfg.conv_group_size, conv_out = cfg.conv_proj_out();
    const float eps = cfg.rms_norm_eps;

    std::vector<double> inv_freq(D / 2);
    for (int i = 0; i < D / 2; ++i) {
        inv_freq[i] = 1.0 / std::pow(static_cast<double>(cfg.rope_theta), static_cast<double>(2 * i) / D);
    }

    // CPU mirror of ring KV buffers.
    std::vector<std::vector<uint16_t>> cpu_k_ring(L, std::vector<uint16_t>(static_cast<size_t>(2) * W * KV, 0));
    std::vector<std::vector<uint16_t>> cpu_v_ring(L, std::vector<uint16_t>(static_cast<size_t>(2) * W * KV, 0));
    std::vector<int32_t> cpu_vs = {0, 0};
    std::vector<int32_t> cpu_ve = {0, 0};

    auto cpu_write_ctx = [&](const std::vector<uint16_t>& aux, int slot, int pos0, int count) {
        auto fc_out = f32_vec_to_bf16(cpu_gemm_bf16(aux, w.fc, count, H, K_ctx * H));
        auto ctx_h = cpu_rmsnorm(fc_out, w.hidden_norm, count, H, eps);
        for (int l = 0; l < L; ++l) {
            auto k_raw = f32_vec_to_bf16(cpu_gemm_bf16(ctx_h, w.layers[l].k_proj, count, KV, H));
            auto v_raw = f32_vec_to_bf16(cpu_gemm_bf16(ctx_h, w.layers[l].v_proj, count, KV, H));
            for (int t = 0; t < count; ++t) {
                int pos = pos0 + t;
                int rp = pos % W;
                for (int kvh = 0; kvh < cfg.num_key_value_heads; ++kvh) {
                    size_t dst_off = ((static_cast<size_t>(slot) * W + rp) * cfg.num_key_value_heads + kvh) * D;
                    cpu_head_norm_rope(k_raw.data() + (static_cast<size_t>(t) * cfg.num_key_value_heads + kvh) * D,
                                       w.layers[l].k_norm, inv_freq, D, pos, eps,
                                       cpu_k_ring[l].data() + dst_off);
                    std::memcpy(cpu_v_ring[l].data() + dst_off,
                                v_raw.data() + (static_cast<size_t>(t) * cfg.num_key_value_heads + kvh) * D,
                                D * sizeof(uint16_t));
                }
            }
        }
        int start = (cpu_ve[slot] == pos0) ? cpu_vs[slot] : pos0;
        int end = pos0 + count;
        int min_v = (end > W) ? (end - W) : 0;
        cpu_vs[slot] = std::max(start, min_v);
        cpu_ve[slot] = end;
    };

    auto cpu_forward_block = [&](const std::vector<uint16_t>& embeds, int B,
                                 const std::vector<int32_t>& slots, const std::vector<int32_t>& anchors) {
        const int M = B * cfg.block_size;
        std::vector<uint16_t> res = embeds;
        std::vector<uint16_t> h = cpu_rmsnorm(res, w.layers[0].in_ln, M, H, eps);
        for (int l = 0; l < L; ++l) {
            const auto& lw = w.layers[l];
            auto c_att = f32_vec_to_bf16(cpu_gemm_bf16(h, lw.attn_proj, M, conv_out, H));
            auto h_att = cpu_conv_prepare(c_att, h, lw.attn_base, M, H, cfg.block_size, taps, G, GS);
            auto q_raw = f32_vec_to_bf16(cpu_gemm_bf16(h_att, lw.q_proj, M, Q, H));
            auto k_raw = f32_vec_to_bf16(cpu_gemm_bf16(h_att, lw.k_proj, M, KV, H));
            auto v_raw = f32_vec_to_bf16(cpu_gemm_bf16(h_att, lw.v_proj, M, KV, H));
            std::vector<uint16_t> q_rot(q_raw.size()), k_rot(k_raw.size());
            for (int t = 0; t < M; ++t) {
                int pos = anchors[t / cfg.block_size] + (t % cfg.block_size);
                for (int qh = 0; qh < cfg.num_attention_heads; ++qh) {
                    cpu_head_norm_rope(q_raw.data() + (static_cast<size_t>(t) * cfg.num_attention_heads + qh) * D,
                                       lw.q_norm, inv_freq, D, pos, eps,
                                       q_rot.data() + (static_cast<size_t>(t) * cfg.num_attention_heads + qh) * D);
                }
                for (int kvh = 0; kvh < cfg.num_key_value_heads; ++kvh) {
                    cpu_head_norm_rope(k_raw.data() + (static_cast<size_t>(t) * cfg.num_key_value_heads + kvh) * D,
                                       lw.k_norm, inv_freq, D, pos, eps,
                                       k_rot.data() + (static_cast<size_t>(t) * cfg.num_key_value_heads + kvh) * D);
                }
            }
            auto attn_o = cpu_swa_causal_attn(q_rot, k_rot, v_raw, cpu_k_ring[l], cpu_v_ring[l],
                                              slots, anchors, cpu_vs, cpu_ve,
                                              B, cfg.block_size, cfg.num_attention_heads, cfg.num_key_value_heads, D, W);
            auto o_out = f32_vec_to_bf16(cpu_gemm_bf16(attn_o, lw.o_proj, M, H, Q));
            std::vector<uint16_t> next_res, next_h;
            cpu_conv_finish_add_rmsnorm(o_out, c_att, lw.attn_base, res, lw.post_ln,
                                        M, H, cfg.block_size, taps, G, GS, eps, next_res, next_h);
            res = std::move(next_res);
            h = std::move(next_h);

            auto c_mlp = f32_vec_to_bf16(cpu_gemm_bf16(h, lw.mlp_proj, M, conv_out, H));
            auto h_mlp = cpu_conv_prepare(c_mlp, h, lw.mlp_base, M, H, cfg.block_size, taps, G, GS);
            auto gate = f32_vec_to_bf16(cpu_gemm_bf16(h_mlp, lw.gate_proj, M, I, H));
            auto up = f32_vec_to_bf16(cpu_gemm_bf16(h_mlp, lw.up_proj, M, I, H));
            std::vector<uint16_t> act(static_cast<size_t>(M) * I);
            for (size_t i = 0; i < act.size(); ++i) {
                float g = bf16_to_f32(gate[i]);
                float u = bf16_to_f32(up[i]);
                act[i] = f32_to_bf16((g / (1.0f + std::exp(-g))) * u);
            }
            auto down = f32_vec_to_bf16(cpu_gemm_bf16(act, lw.down_proj, M, H, I));
            const auto& next_w = (l + 1 == L) ? w.norm : w.layers[l + 1].in_ln;
            cpu_conv_finish_add_rmsnorm(down, c_mlp, lw.mlp_base, res, next_w,
                                        M, H, cfg.block_size, taps, G, GS, eps, next_res, next_h);
            res = std::move(next_res);
            h = std::move(next_h);
        }
        return h;
    };

    // Step 1: Ragged prefill materialize: slot 0 gets 50 tokens (> W=32!), slot 1 gets 10 tokens.
    std::mt19937 rng(3030);
    const int n0 = 50, n1 = 10, N_tot = n0 + n1;
    auto aux0 = random_bf16(rng, static_cast<size_t>(n0) * K_ctx * H, 0.2f);
    auto aux1 = random_bf16(rng, static_cast<size_t>(n1) * K_ctx * H, 0.2f);
    std::vector<uint16_t> aux_all;
    aux_all.insert(aux_all.end(), aux0.begin(), aux0.end());
    aux_all.insert(aux_all.end(), aux1.begin(), aux1.end());
    std::vector<int32_t> h_pos(N_tot), h_slot(N_tot);
    for (int i = 0; i < n0; ++i) { h_pos[i] = i; h_slot[i] = 0; }
    for (int i = 0; i < n1; ++i) { h_pos[n0 + i] = i; h_slot[n0 + i] = 1; }

    auto d_aux_all = upload_bf16_vec(aux_all);
    eng.materialize_ctx_kv_ragged(lt, stream, d_aux_all.as<__nv_bfloat16>(), N_tot, h_pos.data(), h_slot.data());
    check_cuda(cudaStreamSynchronize(stream), "sync ragged");

    cpu_write_ctx(aux0, 0, 0, n0);
    cpu_write_ctx(aux1, 1, 0, n1);

    auto gpu_vs = download_vec<int32_t>(eng.d_ring_valid_start, 2);
    auto gpu_ve = download_vec<int32_t>(eng.d_ring_valid_end, 2);
    require(gpu_vs[0] == 18 && gpu_ve[0] == 50, "slot 0 ring bounds after >W prefill wrong");
    require(gpu_vs[1] == 0 && gpu_ve[1] == 10, "slot 1 ring bounds after prefill wrong");

    // Step 2: forward_block (B = 2) vs CPU reference.
    const int B = 2;
    auto embeds = random_bf16(rng, static_cast<size_t>(B * cfg.block_size) * H, 0.25f);
    std::vector<int32_t> slots = {0, 1};
    std::vector<int32_t> anchors = {50, 10};
    auto d_emb = upload_bf16_vec(embeds);
    auto d_slots = upload_vec(slots);
    auto d_anchors = upload_vec(anchors);
    DFlash2Buf d_pred_bf16, d_pred_fp16, d_full_bf16;
    d_pred_bf16.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * H * 2);
    d_pred_fp16.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * H * 2);
    d_full_bf16.alloc_exact(static_cast<size_t>(B * cfg.block_size) * H * 2);

    eng.forward_block(lt, stream, B, d_emb.as<__nv_bfloat16>(), d_slots.as<int32_t>(), d_anchors.as<int32_t>(),
                      d_pred_bf16.as<__nv_bfloat16>(), d_pred_fp16.as<__half>(), d_full_bf16.as<__nv_bfloat16>());
    check_cuda(cudaStreamSynchronize(stream), "sync forward_block 1");

    auto ref_full_b = cpu_forward_block(embeds, B, slots, anchors);
    std::vector<float> ref_full(ref_full_b.size()), ref_pred(static_cast<size_t>(B * cfg.pred_slots()) * H);
    for (size_t i = 0; i < ref_full.size(); ++i) ref_full[i] = bf16_to_f32(ref_full_b[i]);
    for (int b = 0; b < B; ++b) {
        for (int e = 0; e < cfg.pred_slots(); ++e) {
            std::memcpy(ref_pred.data() + static_cast<size_t>(b * cfg.pred_slots() + e) * H,
                        ref_full.data() + static_cast<size_t>(b * cfg.block_size + e + 1) * H,
                        H * sizeof(float));
        }
    }
    auto st_full = compare_f32(download_bf16_as_f32(d_full_bf16, ref_full.size()), ref_full);
    auto st_pred_b = compare_f32(download_bf16_as_f32(d_pred_bf16, ref_pred.size()), ref_pred);
    auto st_pred_h = compare_f32(download_fp16_as_f32(d_pred_fp16, ref_pred.size()), ref_pred);
    require(st_full.max_abs < 0.05f && st_full.cos_sim > 0.9999,
            "5-layer forward_block mismatch: max_abs=" + std::to_string(st_full.max_abs) +
            " cos=" + std::to_string(st_full.cos_sim));
    require(st_pred_b.max_abs < 0.05f && st_pred_b.cos_sim > 0.9999, "pred_bf16 mismatch");
    require(st_pred_h.max_abs < 0.05f && st_pred_h.cos_sim > 0.9999, "pred_fp16 mismatch");

    // Step 3: Post-verify batched commit (GPU-resident, accept_counts = {5, 3}) + second forward_block!
    auto verify_aux = random_bf16(rng, static_cast<size_t>(B * cfg.block_size) * K_ctx * H, 0.2f);
    std::vector<uint32_t> acc_counts = {5u, 3u};
    auto d_vaux = upload_bf16_vec(verify_aux);
    auto d_acc = upload_vec(acc_counts);
    eng.materialize_ctx_kv_verify_batch(lt, stream, d_vaux.as<__nv_bfloat16>(), B,
                                        d_slots.as<int32_t>(), d_anchors.as<int32_t>(), d_acc.as<uint32_t>());
    check_cuda(cudaStreamSynchronize(stream), "sync verify_batch");

    // Apply exact accepted prefix on CPU.
    for (int b = 0; b < B; ++b) {
        size_t row_elems = static_cast<size_t>(K_ctx) * H;
        size_t base = static_cast<size_t>(b) * cfg.block_size * row_elems;
        std::vector<uint16_t> slice(verify_aux.begin() + base,
                                    verify_aux.begin() + base + acc_counts[b] * row_elems);
        cpu_write_ctx(slice, slots[b], anchors[b], static_cast<int>(acc_counts[b]));
    }
    gpu_vs = download_vec<int32_t>(eng.d_ring_valid_start, 2);
    gpu_ve = download_vec<int32_t>(eng.d_ring_valid_end, 2);
    require(gpu_vs[0] == 23 && gpu_ve[0] == 55, "slot 0 verify_batch ring bounds wrong");
    require(gpu_vs[1] == 0 && gpu_ve[1] == 13, "slot 1 verify_batch ring bounds wrong");

    // Second forward_block at updated anchors {55, 13}.
    anchors = {55, 13};
    check_cuda(cudaMemcpy(d_anchors.ptr, anchors.data(), anchors.size() * 4, cudaMemcpyHostToDevice), "upd anchors");
    auto embeds2 = random_bf16(rng, static_cast<size_t>(B * cfg.block_size) * H, 0.25f);
    check_cuda(cudaMemcpy(d_emb.ptr, embeds2.data(), embeds2.size() * 2, cudaMemcpyHostToDevice), "upd emb");
    eng.forward_block(lt, stream, B, d_emb.as<__nv_bfloat16>(), d_slots.as<int32_t>(), d_anchors.as<int32_t>(),
                      d_pred_bf16.as<__nv_bfloat16>(), d_pred_fp16.as<__half>(), d_full_bf16.as<__nv_bfloat16>());
    check_cuda(cudaStreamSynchronize(stream), "sync forward_block 2");

    auto ref_full2_b = cpu_forward_block(embeds2, B, slots, anchors);
    std::vector<float> ref_full2(ref_full2_b.size());
    for (size_t i = 0; i < ref_full2.size(); ++i) ref_full2[i] = bf16_to_f32(ref_full2_b[i]);
    auto st_full2 = compare_f32(download_bf16_as_f32(d_full_bf16, ref_full2.size()), ref_full2);
    require(st_full2.max_abs < 0.05f && st_full2.cos_sim > 0.9999,
            "post-verify forward_block mismatch: max_abs=" + std::to_string(st_full2.max_abs));

    // Step 4: CUDA Graph capture & bit-exact replay of forward_block + topk + selector_score_and_walk!
    auto fake_logits = random_bf16(rng, static_cast<size_t>(B * cfg.pred_slots()) * cfg.vocab_size, 3.0f);
    auto d_logits = upload_bf16_vec(fake_logits);
    std::vector<uint32_t> anc_toks = {17u, 42u};
    std::vector<float> temps = {0.0f, 0.75f};
    std::vector<uint8_t> gmask = {1, 0};
    std::vector<uint64_t> seeds = {12345ULL, 67890ULL};
    std::vector<uint64_t> steps = {9ULL, 11ULL};
    auto d_anc_toks = upload_vec(anc_toks);
    auto d_temps = upload_vec(temps);
    auto d_gmask = upload_vec(gmask);
    auto d_seeds = upload_vec(seeds);
    auto d_steps = upload_vec(steps);

    DFlash2Buf d_cids, d_uvals, d_dtoks_e, d_q_e, d_dtoks_g, d_q_g, d_pred_e, d_pred_g;
    d_cids.alloc_exact(static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k) * sizeof(uint32_t));
    d_uvals.alloc_exact(static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k) * sizeof(float));
    d_dtoks_e.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * sizeof(uint32_t));
    d_dtoks_g.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * sizeof(uint32_t));
    d_q_e.alloc_exact(static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k) * sizeof(float));
    d_q_g.alloc_exact(static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k) * sizeof(float));
    d_pred_e.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * H * 2);
    d_pred_g.alloc_exact(static_cast<size_t>(B * cfg.pred_slots()) * H * 2);

    auto run_pipeline = [&](DFlash2Buf& out_pred, DFlash2Buf& out_toks, DFlash2Buf& out_q) {
        eng.forward_block(lt, stream, B, d_emb.as<__nv_bfloat16>(), d_slots.as<int32_t>(), d_anchors.as<int32_t>(),
                          out_pred.as<__nv_bfloat16>(), nullptr, nullptr);
        eng.extract_topk_candidates(stream, d_logits.as<__nv_bfloat16>(), B * cfg.pred_slots(), cfg.vocab_size,
                                    d_cids.as<uint32_t>(), d_uvals.as<float>(), 1.0f, 0.0f);
        eng.selector_score_and_walk(lt, stream, B, out_pred.as<__nv_bfloat16>(), d_anc_toks.as<uint32_t>(),
                                    d_cids.as<uint32_t>(), d_uvals.as<float>(),
                                    d_temps.as<float>(), d_gmask.as<uint8_t>(),
                                    d_seeds.as<uint64_t>(), d_steps.as<uint64_t>(),
                                    out_toks.as<uint32_t>(), out_q.as<float>());
    };

    run_pipeline(d_pred_e, d_dtoks_e, d_q_e);
    check_cuda(cudaStreamSynchronize(stream), "sync eager pipeline");

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture");
    run_pipeline(d_pred_g, d_dtoks_g, d_q_g);
    check_cuda(cudaStreamEndCapture(stream, &graph), "end graph capture");
    check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
    check_cuda(cudaGraphLaunch(exec, stream), "launch graph");
    check_cuda(cudaStreamSynchronize(stream), "sync graph");
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);

    auto pred_e_raw = download_vec<uint16_t>(d_pred_e, static_cast<size_t>(B * cfg.pred_slots()) * H);
    auto pred_g_raw = download_vec<uint16_t>(d_pred_g, static_cast<size_t>(B * cfg.pred_slots()) * H);
    auto toks_e = download_vec<uint32_t>(d_dtoks_e, static_cast<size_t>(B * cfg.pred_slots()));
    auto toks_g = download_vec<uint32_t>(d_dtoks_g, static_cast<size_t>(B * cfg.pred_slots()));
    auto q_e = download_vec<float>(d_q_e, static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k));
    auto q_g = download_vec<float>(d_q_g, static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k));
    require(pred_e_raw == pred_g_raw, "CUDA Graph pred_hidden not bit-exact with eager");
    require(toks_e == toks_g, "CUDA Graph draft tokens not bit-exact with eager");
    require(q_e == q_g, "CUDA Graph q_rows not bit-exact with eager");

    std::printf("[PASS] Test 1B full 5-layer E2E + verify_batch + CUDA Graph bit-exact "
                "(step1 cos=%.6f max_abs=%.4f, step2 cos=%.6f max_abs=%.4f)\n",
                st_full.cos_sim, st_full.max_abs, st_full2.cos_sim, st_full2.max_abs);
}

// ============================================================================
// Test 2: Elastic Pool Growth (1->2->4->6->8) & Idle Trim VRAM Reclamation
// ============================================================================

void test_elastic_pool_grow_and_trim(cudaStream_t stream, cublasLtHandle_t lt) {
    DFlash2Config cfg{};
    // Full production ring geometry (10.0 MiB per slot!) with small MLP/vocab for fast test.
    cfg.hidden_size = 256;
    cfg.intermediate_size = 512;
    cfg.num_hidden_layers = 5;
    cfg.vocab_size = 512;
    cfg.num_attention_heads = 16;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.sliding_window = 2048;
    cfg.block_size = 8;
    cfg.mask_token_id = 511;
    cfg.num_context_features = 5;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 64;
    cfg.selector_top_k = 16;
    cfg.max_batch = 4;

    DFlash2Engine eng;
    build_and_load_synthetic_engine(eng, cfg, stream, lt, 4040u);

    require(eng.slot_bytes() == 10485760ULL, "slot_bytes must equal exactly 10,485,760 (10.0 MiB)");
    require(eng.grow_transient_bytes(8) == 8ULL * 10485760ULL,
            "grow_transient_bytes(8) must equal 80 MiB (8 * slot_bytes)");

    uint64_t prev_gen = eng.buf_gen;
    eng.ensure_pool_capacity(1, stream);
    require(eng.pool_capacity == 1 && eng.buf_gen == prev_gen + 1, "grow 0->1 failed");

    // Populate slot 0 with known ctx KV so we can verify preservation across 1->2->4->6->8!
    std::mt19937 rng(4041);
    const int n_ctx = 16;
    auto aux = random_bf16(rng, static_cast<size_t>(n_ctx) * cfg.num_context_features * cfg.hidden_size, 0.2f);
    std::vector<int32_t> pos(n_ctx), sl(n_ctx, 0);
    std::iota(pos.begin(), pos.end(), 0);
    auto d_aux = upload_bf16_vec(aux);
    eng.materialize_ctx_kv_ragged(lt, stream, d_aux.as<__nv_bfloat16>(), n_ctx, pos.data(), sl.data());

    auto emb = random_bf16(rng, static_cast<size_t>(cfg.block_size) * cfg.hidden_size, 0.2f);
    auto d_emb = upload_bf16_vec(emb);
    auto d_slot0 = upload_vec(std::vector<int32_t>{0});
    auto d_anc = upload_vec(std::vector<int32_t>{n_ctx});
    DFlash2Buf d_out_before, d_out_after_grow, d_out_after_trim;
    const size_t pred_elems = static_cast<size_t>(cfg.pred_slots()) * cfg.hidden_size;
    d_out_before.alloc_exact(pred_elems * 2);
    d_out_after_grow.alloc_exact(pred_elems * 2);
    d_out_after_trim.alloc_exact(pred_elems * 2);

    eng.forward_block(lt, stream, 1, d_emb.as<__nv_bfloat16>(), d_slot0.as<int32_t>(), d_anc.as<int32_t>(),
                      d_out_before.as<__nv_bfloat16>());
    check_cuda(cudaStreamSynchronize(stream), "sync before grow");
    auto ref_before = download_vec<uint16_t>(d_out_before, pred_elems);

    // Step capacity: 1 -> 2 -> 4 -> 6 -> 8
    const std::vector<std::pair<int, int>> steps = {{2, 2}, {3, 4}, {5, 6}, {7, 8}};
    for (auto [needed, expected] : steps) {
        prev_gen = eng.buf_gen;
        eng.ensure_pool_capacity(needed, stream);
        require(eng.pool_capacity == expected, "expected pool_capacity=" + std::to_string(expected) +
                                               ", got " + std::to_string(eng.pool_capacity));
        require(eng.buf_gen == prev_gen + 1, "buf_gen did not increment on grow");
    }

    // Verify slot 0 data survived 1->2->4->6->8 bit-exact!
    eng.forward_block(lt, stream, 1, d_emb.as<__nv_bfloat16>(), d_slot0.as<int32_t>(), d_anc.as<int32_t>(),
                      d_out_after_grow.as<__nv_bfloat16>());
    check_cuda(cudaStreamSynchronize(stream), "sync after grow");
    auto got_after_grow = download_vec<uint16_t>(d_out_after_grow, pred_elems);
    require(got_after_grow == ref_before, "slot 0 ctx KV corrupted across elastic pool growth!");

    // Measure GPU free memory before & after trim_pool_if_idle(2).
    size_t free_before = 0, total_vram = 0, free_after = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_vram), "cudaMemGetInfo before trim");
    prev_gen = eng.buf_gen;
    size_t freed = eng.trim_pool_if_idle(2, stream);
    check_cuda(cudaStreamSynchronize(stream), "sync after trim");
    check_cuda(cudaMemGetInfo(&free_after, &total_vram), "cudaMemGetInfo after trim");

    require(freed == 6ULL * eng.slot_bytes(), "trim freed bytes mismatch");
    require(eng.pool_capacity == 2, "pool_capacity after trim != 2");
    require(eng.buf_gen > prev_gen, "buf_gen did not increment on trim");
    int64_t vram_delta = static_cast<int64_t>(free_after) - static_cast<int64_t>(free_before);
    require(vram_delta >= static_cast<int64_t>(48ULL << 20),
            "expected >= 48 MiB real VRAM reclamation, got " + std::to_string(vram_delta / (1024 * 1024)) + " MiB");

    // Re-materialize slot 0 after trim and verify bit-exact match with pre-grow output!
    eng.reset_slot(0, 0, stream);
    eng.materialize_ctx_kv_ragged(lt, stream, d_aux.as<__nv_bfloat16>(), n_ctx, pos.data(), sl.data());
    eng.forward_block(lt, stream, 1, d_emb.as<__nv_bfloat16>(), d_slot0.as<int32_t>(), d_anc.as<int32_t>(),
                      d_out_after_trim.as<__nv_bfloat16>());
    check_cuda(cudaStreamSynchronize(stream), "sync after post-trim forward");
    auto got_after_trim = download_vec<uint16_t>(d_out_after_trim, pred_elems);
    require(got_after_trim == ref_before, "post-trim forward_block not bit-exact with pre-grow!");

    std::printf("[PASS] Test 2 elastic pool (1->2->4->6->8 bit-exact, trim_pool_if_idle(2) freed %.1f MiB, "
                "cudaMemGetInfo reclaimed +%.1f MiB, post-trim bit-exact)\n",
                static_cast<double>(freed) / (1024.0 * 1024.0),
                static_cast<double>(vram_delta) / (1024.0 * 1024.0));
}

// ============================================================================
// Test 2B: Review Regressions (Bounds Safety, Sentinel Preservation, Tail/Temp, Multi-Replay Graph)
// ============================================================================

void test_review_regressions(cudaStream_t stream, cublasLtHandle_t lt) {
    // 1. Config fast-fail checks: sliding_window < block_size and mask_token_id >= vocab_size.
    {
        DFlash2Config bad{};
        bad.sliding_window = 4;
        bad.block_size = 8;
        bool caught_sw = false;
        try { bad.validate(); } catch (const std::runtime_error&) { caught_sw = true; }
        require(caught_sw, "sliding_window < block_size did not fail validation");

        DFlash2Config bad2{};
        bad2.vocab_size = 512;
        bad2.mask_token_id = 512;
        bool caught_mask = false;
        try { bad2.validate(); } catch (const std::runtime_error&) { caught_mask = true; }
        require(caught_mask, "mask_token_id >= vocab_size did not fail validation");
    }

    // 2. Stochastic walk tail-rounding (never pick q == 0) + tiny temperature (no uniform collapse).
    {
        const int K = 16;
        // Row 0: scores = [0, -12, -inf, ..., -inf], T = 1.0, u = 0.99999999f -> must pick lane 0 or 1 (q > 0).
        // Row 1: scores = [1.5, 1.0, 0.5, ..., -6.0], T = 1e-7f, u = 0.5f -> must pick lane 0 with q[0] > 0.9999.
        std::vector<float> scores(static_cast<size_t>(2 * K * K), -std::numeric_limits<float>::infinity());
        scores[0] = 0.0f;
        scores[1] = -12.0f;
        for (int c = 0; c < K; ++c) scores[K * K + c] = 1.5f - 0.5f * static_cast<float>(c);

        std::vector<uint32_t> cands(2 * K);
        for (int i = 0; i < 2 * K; ++i) cands[i] = static_cast<uint32_t>(i % K);
        std::vector<float> temps = {1.0f, 1e-7f};
        std::vector<uint8_t> gmask = {0, 0};
        std::vector<float> unis = {0.99999999f, 0.5f};

        auto d_sc = upload_vec(scores);
        auto d_cd = upload_vec(cands);
        auto d_tp = upload_vec(temps);
        auto d_gm = upload_vec(gmask);
        auto d_un = upload_vec(unis);
        DFlash2Buf d_toks, d_q;
        d_toks.alloc_exact(2 * sizeof(uint32_t));
        d_q.alloc_exact(2 * K * sizeof(float));

        selector_walk_kernel<<<2, 32, 0, stream>>>(
            d_sc.as<float>(), d_cd.as<uint32_t>(), d_tp.as<float>(), d_gm.as<uint8_t>(),
            nullptr, nullptr, d_un.as<float>(), d_toks.as<uint32_t>(), d_q.as<float>(), 1, K);
        check_cuda(cudaStreamSynchronize(stream), "sync tail/temp walk");

        auto toks = download_vec<uint32_t>(d_toks, 2);
        auto qs = download_vec<float>(d_q, 2 * K);
        require(toks[0] == 1u && qs[toks[0]] > 0.0f,
                "tail rounding selected q==0 candidate: tok=" + std::to_string(toks[0]));
        for (int c = 2; c < K; ++c) require(qs[c] == 0.0f, "expected zero prob for -inf candidates");
        require(toks[1] == 0u && qs[K + 0] > 0.9999f,
                "tiny temperature collapsed to uniform or picked wrong token: tok=" +
                std::to_string(toks[1]) + " q0=" + std::to_string(qs[K + 0]));
    }

    // 3. Build engine for bounds safety, empty-pool, padded logits, sentinel preservation, and multi-replay Graph.
    DFlash2Config cfg{};
    cfg.hidden_size = 128;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.vocab_size = 256;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 128;
    cfg.sliding_window = 32;
    cfg.block_size = 8;
    cfg.mask_token_id = 255;
    cfg.num_context_features = 2;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 32;
    cfg.selector_top_k = 16;
    cfg.max_batch = 2;

    DFlash2Engine eng;
    build_and_load_synthetic_engine(eng, cfg, stream, lt, 5050u);
    std::mt19937 rng(5051);
    const int H = cfg.hidden_size, K_ctx = cfg.num_context_features, S = cfg.pred_slots(), K = cfg.selector_top_k;

    auto aux2 = random_bf16(rng, static_cast<size_t>(2 * cfg.block_size) * K_ctx * H, 0.2f);
    auto emb2 = random_bf16(rng, static_cast<size_t>(2 * cfg.block_size) * H, 0.2f);
    auto d_aux2 = upload_bf16_vec(aux2);
    auto d_emb2 = upload_bf16_vec(emb2);

    // 3a. Empty-pool safety: verify_batch & ragged throw; forward_block runs safely with 0 ctx!
    {
        auto d_sl = upload_vec(std::vector<int32_t>{0});
        auto d_ap = upload_vec(std::vector<int32_t>{0});
        auto d_ac = upload_vec(std::vector<uint32_t>{3u});
        bool caught_vb = false, caught_rg = false;
        try {
            eng.materialize_ctx_kv_verify_batch(lt, stream, d_aux2.as<__nv_bfloat16>(), 1,
                                                d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>());
        } catch (const std::runtime_error&) { caught_vb = true; }
        int32_t p0 = 0, s0 = 0;
        try {
            eng.materialize_ctx_kv_ragged(lt, stream, d_aux2.as<__nv_bfloat16>(), 1, &p0, &s0);
        } catch (const std::runtime_error&) { caught_rg = true; }
        require(caught_vb && caught_rg, "empty-pool materialize did not throw");

        DFlash2Buf d_p1, d_p2;
        d_p1.alloc_exact(static_cast<size_t>(S) * H * 2);
        d_p2.alloc_exact(static_cast<size_t>(S) * H * 2);
        auto d_sl_neg = upload_vec(std::vector<int32_t>{-1});
        eng.forward_block(lt, stream, 1, d_emb2.as<__nv_bfloat16>(), d_sl.as<int32_t>(), d_ap.as<int32_t>(),
                          d_p1.as<__nv_bfloat16>());
        eng.forward_block(lt, stream, 1, d_emb2.as<__nv_bfloat16>(), d_sl_neg.as<int32_t>(), d_ap.as<int32_t>(),
                          d_p2.as<__nv_bfloat16>());
        check_cuda(cudaStreamSynchronize(stream), "sync empty-pool forward");
        require(download_vec<uint16_t>(d_p1, S * H) == download_vec<uint16_t>(d_p2, S * H),
                "empty-pool forward_block did not match local-only forward");
    }

    // 3b. Padded logits (V > vocab_size) + oversized N_rows workspace stability check.
    {
        const int V_pad = cfg.vocab_size + 128;
        std::vector<uint16_t> pad_logits(static_cast<size_t>(S) * V_pad);
        for (int r = 0; r < S; ++r) {
            for (int c = 0; c < V_pad; ++c) {
                float val = (c >= cfg.vocab_size) ? 50.0f : (-1.0f + 0.01f * static_cast<float>(c));
                pad_logits[static_cast<size_t>(r) * V_pad + c] = f32_to_f16(val);
            }
        }
        auto d_pl = upload_vec(pad_logits);
        DFlash2Buf d_cids, d_uvals;
        d_cids.alloc_exact(static_cast<size_t>(S * K) * sizeof(uint32_t));
        d_uvals.alloc_exact(static_cast<size_t>(S * K) * sizeof(float));
        eng.extract_topk_candidates(stream, d_pl.as<__half>(), S, V_pad,
                                    d_cids.as<uint32_t>(), d_uvals.as<float>(), 1.0f, 0.0f);
        check_cuda(cudaStreamSynchronize(stream), "sync padded topk");
        auto ids = download_vec<uint32_t>(d_cids, S * K);
        for (uint32_t id : ids) {
            require(id < static_cast<uint32_t>(cfg.vocab_size),
                    "padded logits emitted out-of-vocab token id: " + std::to_string(id));
        }
        // Oversized N_rows must fast-fail without reallocating Top-K workspace!
        void* prev_ptr = eng.ws_topk_vals.ptr;
        bool caught_ovf = false;
        try {
            eng.extract_topk_candidates(stream, d_pl.as<__half>(), cfg.max_batch * S + 1, V_pad,
                                        d_cids.as<uint32_t>(), d_uvals.as<float>(), 1.0f, 0.0f);
        } catch (const std::runtime_error&) { caught_ovf = true; }
        require(caught_ovf && eng.ws_topk_vals.ptr == prev_ptr, "extract_topk_candidates overflow check failed");
    }

    // 3c. Out-of-vocab anchor/cand IDs in gather_block_embeds & selector_score_and_walk must not crash/OOB.
    {
        auto tbl = random_bf16(rng, static_cast<size_t>(cfg.vocab_size) * H, 0.2f);
        auto d_tbl = upload_bf16_vec(tbl);
        auto d_oob_anc = upload_vec(std::vector<uint32_t>{999999u});
        DFlash2Buf d_ge;
        d_ge.alloc_exact(static_cast<size_t>(cfg.block_size) * H * 2);
        eng.gather_block_embeds(stream, d_tbl.as<__nv_bfloat16>(), d_oob_anc.as<uint32_t>(), 1,
                                d_ge.as<__nv_bfloat16>());
        check_cuda(cudaStreamSynchronize(stream), "sync oob gather");
        auto ge_f = download_bf16_as_f32(d_ge, H);
        for (float v : ge_f) require(v == 0.0f, "OOB anchor token embedding was not zeroed");

        std::vector<uint32_t> oob_cands(S * K, 888888u);
        std::vector<float> unary(S * K, 1.0f);
        auto d_oc = upload_vec(oob_cands);
        auto d_un = upload_vec(unary);
        auto d_tp = upload_vec(std::vector<float>{0.0f});
        auto d_gm = upload_vec(std::vector<uint8_t>{1});
        DFlash2Buf d_dt, d_qr;
        d_dt.alloc_exact(S * sizeof(uint32_t));
        d_qr.alloc_exact(S * K * sizeof(float));
        eng.selector_score_and_walk(lt, stream, 1, d_emb2.as<__nv_bfloat16>(), d_oob_anc.as<uint32_t>(),
                                    d_oc.as<uint32_t>(), d_un.as<float>(), d_tp.as<float>(), d_gm.as<uint8_t>(),
                                    nullptr, nullptr, d_dt.as<uint32_t>(), d_qr.as<float>());
        check_cuda(cudaStreamSynchronize(stream), "sync oob selector");
    }

    // 3d. Negative pos / out-of-range slot / huge unsigned accept_counts / valid_end != anchor + sentinel preservation.
    eng.ensure_pool_capacity(2, stream);
    {
        int32_t neg_pos = -3, ok_slot = 0, bad_slot = 99;
        bool caught_neg = false, caught_slot = false;
        try { eng.materialize_ctx_kv_ragged(lt, stream, d_aux2.as<__nv_bfloat16>(), 1, &neg_pos, &ok_slot); }
        catch (const std::runtime_error&) { caught_neg = true; }
        int32_t ok_pos = 0;
        try { eng.materialize_ctx_kv_ragged(lt, stream, d_aux2.as<__nv_bfloat16>(), 1, &ok_pos, &bad_slot); }
        catch (const std::runtime_error&) { caught_slot = true; }
        require(caught_neg && caught_slot, "ragged bounds checks did not trigger");

        // Pre-fill layer 0 k_ring/v_ring slot 0 with known sentinel pattern 0x3C00 (BF16 0.0078125).
        const size_t slot_elems = static_cast<size_t>(cfg.sliding_window) * cfg.kv_dim();
        std::vector<uint16_t> sentinel(slot_elems, 0x3C00u);
        check_cuda(cudaMemcpy(eng.k_ring[0].ptr, sentinel.data(), slot_elems * 2, cudaMemcpyHostToDevice), "fill k sent");
        check_cuda(cudaMemcpy(eng.v_ring[0].ptr, sentinel.data(), slot_elems * 2, cudaMemcpyHostToDevice), "fill v sent");
        eng.reset_slot(0, 10, stream); // valid_start = valid_end = 10

        // Commit at mismatched anchor_pos = 20 with accept_count = 3, plus slot 1 with huge unsigned 0xFFFFFFFFu
        // and out-of-range/negative guards in a second call.
        auto d_sl = upload_vec(std::vector<int32_t>{0, 1});
        auto d_ap = upload_vec(std::vector<int32_t>{20, 5});
        auto d_ac = upload_vec(std::vector<uint32_t>{3u, 0xFFFFFFFFu});
        eng.reset_slot(1, 5, stream);
        eng.materialize_ctx_kv_verify_batch(lt, stream, d_aux2.as<__nv_bfloat16>(), 2,
                                            d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>());
        check_cuda(cudaStreamSynchronize(stream), "sync verify sentinel");

        auto vs = download_vec<int32_t>(eng.d_ring_valid_start, 2);
        auto ve = download_vec<int32_t>(eng.d_ring_valid_end, 2);
        require(vs[0] == 20 && ve[0] == 23, "valid_end != anchor_pos did not reset valid_start cleanly");
        require(vs[1] == 5 && ve[1] == 5 + cfg.block_size,
                "huge unsigned accept_count did not clamp cleanly to block_size");

        // Verify unaccepted lanes j = 3..7 (ring positions 23..27) retained sentinel 0x3C00 untouched!
        std::vector<uint16_t> k_after(slot_elems), v_after(slot_elems);
        check_cuda(cudaMemcpy(k_after.data(), eng.k_ring[0].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl k sent");
        check_cuda(cudaMemcpy(v_after.data(), eng.v_ring[0].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl v sent");
        for (int j = 3; j < cfg.block_size; ++j) {
            int rp = (20 + j) % cfg.sliding_window;
            for (int c = 0; c < cfg.kv_dim(); ++c) {
                require(k_after[static_cast<size_t>(rp) * cfg.kv_dim() + c] == 0x3C00u,
                        "unaccepted lane modified k_ring!");
                require(v_after[static_cast<size_t>(rp) * cfg.kv_dim() + c] == 0x3C00u,
                        "unaccepted lane modified v_ring!");
            }
        }

        // Verify out-of-range slot and negative anchor in verify_batch & forward_block do not crash or corrupt slot 0!
        auto d_bad_sl = upload_vec(std::vector<int32_t>{999, 0});
        auto d_bad_ap = upload_vec(std::vector<int32_t>{0, -7});
        eng.materialize_ctx_kv_verify_batch(lt, stream, d_aux2.as<__nv_bfloat16>(), 2,
                                            d_bad_sl.as<int32_t>(), d_bad_ap.as<int32_t>(), d_ac.as<uint32_t>());
        DFlash2Buf d_pf;
        d_pf.alloc_exact(static_cast<size_t>(2 * S) * H * 2);
        eng.forward_block(lt, stream, 2, d_emb2.as<__nv_bfloat16>(), d_bad_sl.as<int32_t>(), d_bad_ap.as<int32_t>(),
                          d_pf.as<__nv_bfloat16>());
        check_cuda(cudaStreamSynchronize(stream), "sync bad slot/neg anchor");
        auto vs2 = download_vec<int32_t>(eng.d_ring_valid_start, 2);
        auto ve2 = download_vec<int32_t>(eng.d_ring_valid_end, 2);
        require(vs2[0] == 20 && ve2[0] == 23, "negative anchor corrupted slot 0 ring state!");
    }

    // 4. Multi-replay CUDA Graph capturing materialize_ctx_kv_verify_batch + forward_block + topk + selector!
    {
        DFlash2Engine eng_g, eng_e;
        build_and_load_synthetic_engine(eng_g, cfg, stream, lt, 6060u);
        build_and_load_synthetic_engine(eng_e, cfg, stream, lt, 6060u);
        eng_g.ensure_pool_capacity(2, stream);
        eng_e.ensure_pool_capacity(2, stream);

        auto logits = random_bf16(rng, static_cast<size_t>(2 * S) * cfg.vocab_size, 3.0f);
        auto d_logits = upload_bf16_vec(logits);
        auto d_sl = upload_vec(std::vector<int32_t>{0, 1});
        auto d_v_anc = upload_vec(std::vector<int32_t>{0, 0});
        auto d_f_anc = upload_vec(std::vector<int32_t>{0, 0});
        auto d_acc = upload_vec(std::vector<uint32_t>{1u, 1u});
        auto d_anc_tok = upload_vec(std::vector<uint32_t>{10u, 20u});
        auto d_temps = upload_vec(std::vector<float>{0.0f, 0.7f});
        auto d_gmask = upload_vec(std::vector<uint8_t>{1, 0});
        auto d_seeds = upload_vec(std::vector<uint64_t>{77ULL, 88ULL});
        auto d_steps = upload_vec(std::vector<uint64_t>{0ULL, 0ULL});

        DFlash2Buf d_pred_g, d_cids_g, d_uvals_g, d_toks_g, d_q_g;
        DFlash2Buf d_pred_e, d_cids_e, d_uvals_e, d_toks_e, d_q_e;
        d_pred_g.alloc_exact(static_cast<size_t>(2 * S) * H * 2);
        d_pred_e.alloc_exact(static_cast<size_t>(2 * S) * H * 2);
        d_cids_g.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(uint32_t));
        d_cids_e.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(uint32_t));
        d_uvals_g.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(float));
        d_uvals_e.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(float));
        d_toks_g.alloc_exact(static_cast<size_t>(2 * S) * sizeof(uint32_t));
        d_toks_e.alloc_exact(static_cast<size_t>(2 * S) * sizeof(uint32_t));
        d_q_g.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(float));
        d_q_e.alloc_exact(static_cast<size_t>(2 * S * K) * sizeof(float));

        auto run_full = [&](DFlash2Engine& e, DFlash2Buf& pred, DFlash2Buf& cids, DFlash2Buf& uvals,
                            DFlash2Buf& toks, DFlash2Buf& qr) {
            e.materialize_ctx_kv_verify_batch(lt, stream, d_aux2.as<__nv_bfloat16>(), 2,
                                              d_sl.as<int32_t>(), d_v_anc.as<int32_t>(), d_acc.as<uint32_t>());
            e.forward_block(lt, stream, 2, d_emb2.as<__nv_bfloat16>(), d_sl.as<int32_t>(), d_f_anc.as<int32_t>(),
                            pred.as<__nv_bfloat16>());
            e.extract_topk_candidates(stream, d_logits.as<__nv_bfloat16>(), 2 * S, cfg.vocab_size,
                                      cids.as<uint32_t>(), uvals.as<float>(), 1.0f, 0.0f);
            e.selector_score_and_walk(lt, stream, 2, pred.as<__nv_bfloat16>(), d_anc_tok.as<uint32_t>(),
                                      cids.as<uint32_t>(), uvals.as<float>(), d_temps.as<float>(),
                                      d_gmask.as<uint8_t>(), d_seeds.as<uint64_t>(), d_steps.as<uint64_t>(),
                                      toks.as<uint32_t>(), qr.as<float>());
        };

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin multi-replay capture");
        run_full(eng_g, d_pred_g, d_cids_g, d_uvals_g, d_toks_g, d_q_g);
        check_cuda(cudaStreamEndCapture(stream, &graph), "end multi-replay capture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate multi-replay graph");

        // Replay 3 consecutive steps updating anchor, accept_counts, and RNG step!
        std::vector<int32_t> cur_pos = {0, 0};
        const std::vector<std::vector<uint32_t>> step_accs = {{4u, 2u}, {6u, 5u}, {3u, 8u}};
        std::vector<uint32_t> prev_stoch_toks;
        for (int step = 0; step < 3; ++step) {
            std::vector<int32_t> next_pos = {
                cur_pos[0] + static_cast<int32_t>(step_accs[step][0]),
                cur_pos[1] + static_cast<int32_t>(step_accs[step][1]),
            };
            std::vector<uint64_t> rng_steps = {static_cast<uint64_t>(step + 1), static_cast<uint64_t>(step + 100)};
            check_cuda(cudaMemcpy(d_v_anc.ptr, cur_pos.data(), 8, cudaMemcpyHostToDevice), "upd v_anc");
            check_cuda(cudaMemcpy(d_f_anc.ptr, next_pos.data(), 8, cudaMemcpyHostToDevice), "upd f_anc");
            check_cuda(cudaMemcpy(d_acc.ptr, step_accs[step].data(), 8, cudaMemcpyHostToDevice), "upd acc");
            check_cuda(cudaMemcpy(d_steps.ptr, rng_steps.data(), 16, cudaMemcpyHostToDevice), "upd steps");

            check_cuda(cudaGraphLaunch(exec, stream), "launch multi-replay");
            run_full(eng_e, d_pred_e, d_cids_e, d_uvals_e, d_toks_e, d_q_e);
            check_cuda(cudaStreamSynchronize(stream), "sync multi-replay");

            require(download_vec<int32_t>(eng_g.d_ring_valid_end, 2) == next_pos, "graph ring_valid_end wrong");
            require(download_vec<int32_t>(eng_g.d_ring_valid_start, 2) ==
                    download_vec<int32_t>(eng_e.d_ring_valid_start, 2), "graph ring_valid_start mismatch");
            require(download_vec<uint16_t>(d_pred_g, 2 * S * H) ==
                    download_vec<uint16_t>(d_pred_e, 2 * S * H), "multi-replay pred mismatch");
            auto tg = download_vec<uint32_t>(d_toks_g, 2 * S);
            auto te = download_vec<uint32_t>(d_toks_e, 2 * S);
            require(tg == te, "multi-replay draft tokens mismatch");
            require(download_vec<float>(d_q_g, 2 * S * K) ==
                    download_vec<float>(d_q_e, 2 * S * K), "multi-replay q_rows mismatch");
            cur_pos = next_pos;
        }

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }

    std::printf("[PASS] Test 2B review regressions (bounds, empty-pool, padded logits, sentinel untouched, "
                "tail/tiny-T walk, 3-step multi-replay verify+forward+selector CUDA Graph bit-exact)\n");
}

void test_verify_stride_and_overflow_guards(cudaStream_t stream, cublasLtHandle_t lt) {
    DFlash2Config cfg{};
    cfg.hidden_size = 64;
    cfg.intermediate_size = 128;
    cfg.num_hidden_layers = 2;
    cfg.vocab_size = 128;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 32;
    cfg.sliding_window = 64;
    cfg.block_size = 8;
    cfg.mask_token_id = 127;
    cfg.num_context_features = 2;
    cfg.conv_kernel_size = 2;
    cfg.conv_group_size = 16;
    cfg.selector_rank = 32;
    cfg.selector_top_k = 8;
    cfg.max_batch = 4;

    DFlash2Engine eng_v, eng_r;
    build_and_load_synthetic_engine(eng_v, cfg, stream, lt, 7777u);
    build_and_load_synthetic_engine(eng_r, cfg, stream, lt, 7777u);
    eng_v.ensure_pool_capacity(2, stream);
    eng_r.ensure_pool_capacity(2, stream);

    std::mt19937 rng(7778u);
    const int H = cfg.hidden_size;
    const int K_ctx = cfg.num_context_features;

    // 1. Partial verify_stride = 4 < block_size = 8, B = 2 (accepts {3, 4}).
    {
        constexpr int B = 2, STRIDE = 4;
        auto aux = random_bf16(rng, static_cast<size_t>(B * STRIDE * K_ctx) * H, 0.2f);
        auto d_aux = upload_bf16_vec(aux);
        eng_v.reset_slot(0, 0, stream);
        eng_v.reset_slot(1, 0, stream);
        eng_r.reset_slot(0, 0, stream);
        eng_r.reset_slot(1, 0, stream);

        // Fill slot 0 ring layer 0 with sentinel to verify lane j=3 is untouched when accept=3.
        const size_t slot_elems = static_cast<size_t>(cfg.sliding_window) * cfg.kv_dim();
        std::vector<uint16_t> sentinel(slot_elems, 0x3C00u);
        check_cuda(cudaMemcpy(eng_v.k_ring[0].ptr, sentinel.data(), slot_elems * 2, cudaMemcpyHostToDevice), "fill sent");

        auto d_sl = upload_vec(std::vector<int32_t>{0, 1});
        auto d_ap = upload_vec(std::vector<int32_t>{0, 0});
        auto d_ac = upload_vec(std::vector<uint32_t>{3u, 4u});
        eng_v.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), B,
                                              d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(), STRIDE);

        // Reference via ragged on exact accepted rows.
        std::vector<int32_t> r_pos = {0, 1, 2, 0, 1, 2, 3};
        std::vector<int32_t> r_sl = {0, 0, 0, 1, 1, 1, 1};
        std::vector<uint16_t> r_aux(7ULL * K_ctx * H);
        const size_t row_e = static_cast<size_t>(K_ctx) * H;
        std::memcpy(r_aux.data(), aux.data(), 3 * row_e * 2);
        std::memcpy(r_aux.data() + 3 * row_e, aux.data() + STRIDE * row_e, 4 * row_e * 2);
        auto d_raux = upload_bf16_vec(r_aux);
        eng_r.materialize_ctx_kv_ragged(lt, stream, d_raux.as<__nv_bfloat16>(), 7, r_pos.data(), r_sl.data());
        check_cuda(cudaStreamSynchronize(stream), "sync partial stride");

        require(download_vec<int32_t>(eng_v.d_ring_valid_end, 2) == std::vector<int32_t>({3, 4}),
                "partial verify_stride valid_end mismatch");
        std::vector<uint16_t> kv_v(2 * slot_elems), kv_r(2 * slot_elems);
        check_cuda(cudaMemcpy(kv_v.data(), eng_v.k_ring[0].ptr, 2 * slot_elems * 2, cudaMemcpyDeviceToHost), "dl kv_v");
        check_cuda(cudaMemcpy(kv_r.data(), eng_r.k_ring[0].ptr, 2 * slot_elems * 2, cudaMemcpyDeviceToHost), "dl kv_r");
        for (int p = 0; p < 3; ++p) {
            for (int c = 0; c < cfg.kv_dim(); ++c) {
                require(kv_v[p * cfg.kv_dim() + c] == kv_r[p * cfg.kv_dim() + c], "partial stride slot 0 k mismatch");
            }
        }
        for (int c = 0; c < cfg.kv_dim(); ++c) {
            require(kv_v[3 * cfg.kv_dim() + c] == 0x3C00u, "partial stride touched unaccepted lane 3!");
        }
        for (int p = 0; p < 4; ++p) {
            for (int c = 0; c < cfg.kv_dim(); ++c) {
                require(kv_v[slot_elems + p * cfg.kv_dim() + c] == kv_r[slot_elems + p * cfg.kv_dim() + c],
                        "partial stride slot 1 k mismatch");
            }
        }
    }

    // 2. Wide verify_stride = 32 > block_size = 8 (wide-suffix mode), B = 1, accept = 20.
    {
        constexpr int STRIDE = 32, ACC = 20;
        auto aux = random_bf16(rng, static_cast<size_t>(STRIDE * K_ctx) * H, 0.2f);
        auto d_aux = upload_bf16_vec(aux);
        eng_v.reset_slot(0, 10, stream);
        eng_r.reset_slot(0, 10, stream);
        auto d_sl = upload_vec(std::vector<int32_t>{0});
        auto d_ap = upload_vec(std::vector<int32_t>{10});
        auto d_ac = upload_vec(std::vector<uint32_t>{static_cast<uint32_t>(ACC)});
        eng_v.prewarm_ctx_gemm_plan(lt, STRIDE);
        eng_v.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), 1,
                                              d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(), STRIDE);

        std::vector<int32_t> r_pos(ACC), r_sl(ACC, 0);
        for (int i = 0; i < ACC; ++i) r_pos[i] = 10 + i;
        eng_r.materialize_ctx_kv_ragged(lt, stream, d_aux.as<__nv_bfloat16>(), ACC, r_pos.data(), r_sl.data());
        check_cuda(cudaStreamSynchronize(stream), "sync wide stride");

        require(download_vec<int32_t>(eng_v.d_ring_valid_start, 1)[0] == 10 &&
                download_vec<int32_t>(eng_v.d_ring_valid_end, 1)[0] == 30,
                "wide verify_stride ring bounds mismatch");
        const size_t slot_elems = static_cast<size_t>(cfg.sliding_window) * cfg.kv_dim();
        std::vector<uint16_t> kv_v(slot_elems), kv_r(slot_elems);
        check_cuda(cudaMemcpy(kv_v.data(), eng_v.k_ring[1].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl wv");
        check_cuda(cudaMemcpy(kv_r.data(), eng_r.k_ring[1].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl wr");
        for (int i = 0; i < ACC; ++i) {
            int rp = (10 + i) % cfg.sliding_window;
            for (int c = 0; c < cfg.kv_dim(); ++c) {
                require(kv_v[rp * cfg.kv_dim() + c] == kv_r[rp * cfg.kv_dim() + c], "wide stride k mismatch");
            }
        }
    }

    // 3. Invalid verify_stride fast-fail & anchor near INT_MAX signed-overflow guard.
    {
        auto aux = random_bf16(rng, static_cast<size_t>(4 * K_ctx) * H, 0.1f);
        auto d_aux = upload_bf16_vec(aux);
        auto d_sl = upload_vec(std::vector<int32_t>{0});
        auto d_ap = upload_vec(std::vector<int32_t>{INT_MAX - 2});
        auto d_ac = upload_vec(std::vector<uint32_t>{4u});
        bool caught_neg = false, caught_big = false;
        try {
            eng_v.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), 1,
                                                  d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(), -1);
        } catch (const std::runtime_error&) { caught_neg = true; }
        try {
            eng_v.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), 1,
                                                  d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(),
                                                  eng_v.ctx_chunk_rows + 1);
        } catch (const std::runtime_error&) { caught_big = true; }
        require(caught_neg && caught_big, "invalid verify_stride did not throw");

        eng_v.reset_slot(0, 7, stream);
        eng_v.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), 1,
                                              d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(), 4);
        check_cuda(cudaStreamSynchronize(stream), "sync INT_MAX guard");
        require(download_vec<int32_t>(eng_v.d_ring_valid_end, 1)[0] == 7,
                "anchor near INT_MAX overflowed ring state!");
    }

    // 4. Ring overwrite race guard when accepted count exceeds sliding_window (sliding_window=8, stride=32, ACC=20).
    {
        auto small_cfg = cfg;
        small_cfg.sliding_window = 8;
        small_cfg.block_size = 8;
        DFlash2Engine eng_ov, eng_ref32, eng_rag;
        build_and_load_synthetic_engine(eng_ov, small_cfg, stream, lt, 7779u);
        build_and_load_synthetic_engine(eng_ref32, small_cfg, stream, lt, 7779u);
        build_and_load_synthetic_engine(eng_rag, small_cfg, stream, lt, 7779u);
        eng_ov.ensure_pool_capacity(1, stream);
        eng_ref32.ensure_pool_capacity(1, stream);
        eng_rag.ensure_pool_capacity(1, stream);

        constexpr int STRIDE = 32, ACC = 20, ANCHOR = 10;
        const size_t row_elems = static_cast<size_t>(K_ctx) * H;
        auto aux = random_bf16(rng, static_cast<size_t>(STRIDE) * row_elems, 0.25f);
        // Poison superseded rows [0..11] with large magnitude so any race from j < ACC - sliding_window is loud.
        const uint16_t poison_bf16 = __bfloat16_as_ushort(__float2bfloat16(64.0f));
        std::fill(aux.begin(), aux.begin() + 12 * row_elems, poison_bf16);
        auto d_aux = upload_bf16_vec(aux);

        // Same M=32 GEMM batch containing only the surviving last 8 rows [12..19] at anchor=22, ACC=8 (no overlap).
        std::vector<uint16_t> aux_tail(static_cast<size_t>(STRIDE) * row_elems, 0u);
        std::memcpy(aux_tail.data(), aux.data() + 12 * row_elems, 8 * row_elems * sizeof(uint16_t));
        auto d_aux_tail = upload_bf16_vec(aux_tail);

        eng_ov.reset_slot(0, ANCHOR, stream);
        eng_ref32.reset_slot(0, ANCHOR + 12, stream);
        eng_rag.reset_slot(0, ANCHOR, stream);

        auto d_sl = upload_vec(std::vector<int32_t>{0});
        auto d_ap = upload_vec(std::vector<int32_t>{ANCHOR});
        auto d_ac = upload_vec(std::vector<uint32_t>{static_cast<uint32_t>(ACC)});
        eng_ov.prewarm_ctx_gemm_plan(lt, STRIDE);
        eng_ov.materialize_ctx_kv_verify_batch(lt, stream, d_aux.as<__nv_bfloat16>(), 1,
                                               d_sl.as<int32_t>(), d_ap.as<int32_t>(), d_ac.as<uint32_t>(), STRIDE);

        auto d_ap_tail = upload_vec(std::vector<int32_t>{ANCHOR + 12});
        auto d_ac_tail = upload_vec(std::vector<uint32_t>{8u});
        eng_ref32.prewarm_ctx_gemm_plan(lt, STRIDE);
        eng_ref32.materialize_ctx_kv_verify_batch(lt, stream, d_aux_tail.as<__nv_bfloat16>(), 1,
                                                  d_sl.as<int32_t>(), d_ap_tail.as<int32_t>(),
                                                  d_ac_tail.as<uint32_t>(), STRIDE);

        // Also compare against ragged materialization of all 20 sequential positions [10..29].
        std::vector<int32_t> r_pos(ACC), r_sl(ACC, 0);
        for (int i = 0; i < ACC; ++i) r_pos[i] = ANCHOR + i;
        eng_rag.materialize_ctx_kv_ragged(lt, stream, d_aux.as<__nv_bfloat16>(), ACC, r_pos.data(), r_sl.data());
        check_cuda(cudaStreamSynchronize(stream), "sync ring overwrite guard");

        const int exp_start = ANCHOR + ACC - small_cfg.sliding_window; // 22
        const int exp_end = ANCHOR + ACC;                              // 30
        require(download_vec<int32_t>(eng_ov.d_ring_valid_start, 1)[0] == exp_start &&
                download_vec<int32_t>(eng_ov.d_ring_valid_end, 1)[0] == exp_end,
                "ring overwrite valid bounds mismatch");
        require(download_vec<int32_t>(eng_rag.d_ring_valid_start, 1)[0] == exp_start &&
                download_vec<int32_t>(eng_rag.d_ring_valid_end, 1)[0] == exp_end,
                "ragged overwrite valid bounds mismatch");
        const size_t slot_elems = static_cast<size_t>(small_cfg.sliding_window) * small_cfg.kv_dim();
        for (int l = 0; l < small_cfg.num_hidden_layers; ++l) {
            std::vector<uint16_t> kv_v(slot_elems), kv_32(slot_elems), kv_r(slot_elems);
            std::vector<uint16_t> vv_v(slot_elems), vv_32(slot_elems), vv_r(slot_elems);
            check_cuda(cudaMemcpy(kv_v.data(), eng_ov.k_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl ov k");
            check_cuda(cudaMemcpy(kv_32.data(), eng_ref32.k_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl 32 k");
            check_cuda(cudaMemcpy(kv_r.data(), eng_rag.k_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl rag k");
            check_cuda(cudaMemcpy(vv_v.data(), eng_ov.v_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl ov v");
            check_cuda(cudaMemcpy(vv_32.data(), eng_ref32.v_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl 32 v");
            check_cuda(cudaMemcpy(vv_r.data(), eng_rag.v_ring[l].ptr, slot_elems * 2, cudaMemcpyDeviceToHost), "dl rag v");
            require(kv_v == kv_32 && vv_v == vv_32, "ring overwrite (ACC > sliding_window) bit-exact K/V mismatch!");
            for (size_t e = 0; e < slot_elems; ++e) {
                float dk = std::fabs(__bfloat162float(__ushort_as_bfloat16(kv_v[e])) -
                                     __bfloat162float(__ushort_as_bfloat16(kv_r[e])));
                float dv = std::fabs(__bfloat162float(__ushort_as_bfloat16(vv_v[e])) -
                                     __bfloat162float(__ushort_as_bfloat16(vv_r[e])));
                require(dk <= 0.05f && dv <= 0.05f, "ring overwrite diverged from materialize_ctx_kv_ragged!");
            }
        }
    }

    // 5. DFlash2Config::validate() 64-bit derived dimension overflow guards.
    {
        auto expect_overflow = [](DFlash2Config bad, const char* expected_substr, const char* msg) {
            bool threw = false;
            std::string err;
            try { bad.validate(); } catch (const std::runtime_error& e) { threw = true; err = e.what(); }
            require(threw && err.find(expected_substr) != std::string::npos,
                    std::string(msg) + " (got: " + err + ")");
        };
        auto b1 = cfg;
        b1.num_attention_heads = 33554433;
        b1.num_key_value_heads = 1;
        b1.head_dim = 128;
        expect_overflow(b1, "QKV dimensions overflow", "q_dim overflow was not rejected");

        auto b2 = cfg;
        b2.num_attention_heads = 8388608;
        b2.num_key_value_heads = 8388608;
        b2.head_dim = 128;
        expect_overflow(b2, "QKV dimensions overflow", "q_dim + 2*kv_dim overflow was not rejected");

        auto b3 = cfg;
        b3.intermediate_size = (INT_MAX / 2) + 1;
        expect_overflow(b3, "2 * intermediate_size overflows", "2*intermediate_size overflow was not rejected");

        auto b4 = cfg;
        b4.hidden_size = 8192;
        b4.num_context_features = 262144;
        b4.conv_group_size = 16;
        expect_overflow(b4, "num_context_features * hidden_size overflows",
                        "num_context_features*hidden_size overflow was not rejected");

        auto b5 = cfg;
        b5.hidden_size = 8192;
        b5.conv_group_size = 1;
        b5.block_size = 200000;
        b5.sliding_window = 200000;
        b5.conv_kernel_size = 131072;
        b5.max_batch = 1;
        expect_overflow(b5, "conv_proj_out overflows", "conv_proj_out overflow was not rejected");

        auto b6 = cfg;
        b6.block_size = 2048;
        b6.sliding_window = 2048;
        b6.max_batch = 1048576;
        expect_overflow(b6, "max_batch * block_size overflows", "max_batch*block_size overflow was not rejected");
    }

    std::printf("[PASS] Test 2C verify_stride (partial=4, wide=32, ACC>sliding_window overwrite guard, bounds fast-fail, INT_MAX & dim-overflow guards)\n");
}

// ============================================================================
// Minimal Safetensors Reader & Test 3 (Real Qwen4-35B-A3B-DFlash2 Checkpoint)
// ============================================================================

struct SafetensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    char peek() {
        skip_ws();
        require(i < s.size(), "unexpected EOF in safetensors JSON header");
        return s[i];
    }

    void expect(char c) {
        skip_ws();
        require(i < s.size() && s[i] == c, std::string("expected '") + c + "' in JSON header");
        ++i;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (i < s.size() && s[i] != '"') {
            if (s[i] == '\\') {
                ++i;
                require(i < s.size(), "unterminated escape in JSON");
            }
            out.push_back(s[i++]);
        }
        expect('"');
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        require(i > start, "expected integer in JSON");
        return std::stoll(s.substr(start, i - start));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            expect('{');
            if (peek() == '}') { expect('}'); return; }
            while (true) {
                parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            expect('[');
            if (peek() == ']') { expect(']'); return; }
            while (true) {
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect(']');
                break;
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
                   s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
                ++i;
            }
        }
    }
};

std::vector<SafetensorEntry> parse_safetensors_header(const std::string& path, uint64_t& data_start_offset) {
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "failed to open safetensors: " + path);
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    require(f.good() && header_len > 0 && header_len < (64ULL << 20), "invalid safetensors header_len");
    std::string hdr(static_cast<size_t>(header_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(header_len));
    require(f.good(), "failed to read safetensors header");
    data_start_offset = 8ULL + header_len;

    JsonCursor cur{hdr, 0};
    cur.expect('{');
    std::vector<SafetensorEntry> entries;
    if (cur.peek() == '}') return entries;
    while (true) {
        std::string key = cur.parse_string();
        cur.expect(':');
        if (key == "__metadata__") {
            cur.skip_value();
        } else {
            SafetensorEntry e;
            e.name = key;
            cur.expect('{');
            while (true) {
                std::string field = cur.parse_string();
                cur.expect(':');
                if (field == "dtype") {
                    e.dtype = cur.parse_string();
                } else if (field == "shape") {
                    cur.expect('[');
                    if (cur.peek() != ']') {
                        while (true) {
                            e.shape.push_back(cur.parse_int());
                            if (cur.peek() == ',') { cur.expect(','); continue; }
                            break;
                        }
                    }
                    cur.expect(']');
                } else if (field == "data_offsets") {
                    cur.expect('[');
                    e.off_begin = static_cast<uint64_t>(cur.parse_int());
                    cur.expect(',');
                    e.off_end = static_cast<uint64_t>(cur.parse_int());
                    cur.expect(']');
                } else {
                    cur.skip_value();
                }
                if (cur.peek() == ',') { cur.expect(','); continue; }
                cur.expect('}');
                break;
            }
            entries.push_back(std::move(e));
        }
        if (cur.peek() == ',') { cur.expect(','); continue; }
        cur.expect('}');
        break;
    }
    return entries;
}

void test_real_checkpoint_and_benchmark(cudaStream_t stream, cublasLtHandle_t lt) {
    const std::string ckpt_path =
        "/home/zhourui/.cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/"
        "snapshots/c5a9152602aa9af9165e518f1df3aa09688217fe/model.safetensors";
    struct stat st{};
    if (stat(ckpt_path.c_str(), &st) != 0) {
        std::printf("[SKIP] Test 3 real checkpoint not found at %s\n", ckpt_path.c_str());
        return;
    }

    size_t free_start = 0, total_vram = 0;
    check_cuda(cudaMemGetInfo(&free_start, &total_vram), "cudaMemGetInfo start");

    uint64_t data_base = 0;
    auto entries = parse_safetensors_header(ckpt_path, data_base);
    require(entries.size() == 81, "expected 81 tensors in real checkpoint, got " + std::to_string(entries.size()));

    DFlash2Config cfg{};
    cfg.max_batch = 4; // Keep scratch + pool well under 950 MiB while live qwen4.service is running.
    DFlash2Engine eng;
    eng.init(cfg);

    std::ifstream f(ckpt_path, std::ios::binary);
    require(f.good(), "failed to open real safetensors");
    std::vector<uint8_t> host_buf;
    uint64_t total_weight_bytes = 0;
    for (const auto& e : entries) {
        require(e.dtype == "BF16", "unexpected dtype in real checkpoint: " + e.dtype);
        uint64_t nbytes = e.off_end - e.off_begin;
        total_weight_bytes += nbytes;
        host_buf.resize(static_cast<size_t>(nbytes));
        f.seekg(static_cast<std::streamoff>(data_base + e.off_begin), std::ios::beg);
        f.read(reinterpret_cast<char*>(host_buf.data()), static_cast<std::streamsize>(nbytes));
        require(f.good(), "failed reading tensor " + e.name);
        eng.load_weight(e.name, 0, e.shape, host_buf.data(), static_cast<size_t>(nbytes));
    }
    host_buf.clear();
    host_buf.shrink_to_fit();

    require(eng.loaded_names.size() == 81, "expected 81 loaded weights");
    eng.finalize(stream, lt);
    eng.ensure_pool_capacity(4, stream); // 40 MiB ring pool

    size_t free_loaded = 0;
    check_cuda(cudaMemGetInfo(&free_loaded, &total_vram), "cudaMemGetInfo loaded");
    double loaded_mib = static_cast<double>(free_start - free_loaded) / (1024.0 * 1024.0);
    std::printf("[INFO] Loaded real Qwen4-35B-A3B-DFlash2 (%zu tensors, %.1f MiB weights, total GPU delta=%.1f MiB)\n",
                entries.size(), static_cast<double>(total_weight_bytes) / (1024.0 * 1024.0), loaded_mib);

    // Populate 4 sequence slots with ctx_len = 256 (then benchmark at ctx_len = 256 and 2048).
    std::mt19937 rng(9001);
    const int H = cfg.hidden_size;
    const int K_ctx = cfg.num_context_features;
    const int chunk_n = 256;
    auto aux_chunk = random_bf16(rng, static_cast<size_t>(chunk_n) * K_ctx * H, 0.1f);
    auto d_aux_chunk = upload_bf16_vec(aux_chunk);

    auto fill_ctx = [&](int target_ctx) {
        for (int slot = 0; slot < 4; ++slot) {
            eng.reset_slot(slot, 0, stream);
            for (int p0 = 0; p0 < target_ctx; p0 += chunk_n) {
                int cnt = std::min(chunk_n, target_ctx - p0);
                std::vector<int32_t> pos(cnt), sl(cnt, slot);
                std::iota(pos.begin(), pos.end(), p0);
                eng.materialize_ctx_kv_ragged(lt, stream, d_aux_chunk.as<__nv_bfloat16>(), cnt, pos.data(), sl.data());
            }
        }
        check_cuda(cudaStreamSynchronize(stream), "sync fill_ctx");
    };

    auto emb4 = random_bf16(rng, static_cast<size_t>(4 * cfg.block_size) * H, 0.1f);
    auto d_emb4 = upload_bf16_vec(emb4);
    DFlash2Buf d_pred_b, d_pred_h, d_cids, d_uvals, d_dtoks, d_qrows;
    d_pred_b.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots()) * H * 2);
    d_pred_h.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots()) * H * 2);
    d_cids.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots() * cfg.selector_top_k) * sizeof(uint32_t));
    d_uvals.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots() * cfg.selector_top_k) * sizeof(float));
    d_dtoks.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots()) * sizeof(uint32_t));
    d_qrows.alloc_exact(static_cast<size_t>(4 * cfg.pred_slots() * cfg.selector_top_k) * sizeof(float));

    // Synthetic FP16 logits [28, 248320] (~13.3 MiB) to test full vocab top-16 + selector walk.
    std::vector<uint16_t> h_logits(static_cast<size_t>(4 * cfg.pred_slots()) * cfg.vocab_size);
    std::uniform_real_distribution<float> ldist(-6.0f, 6.0f);
    for (auto& x : h_logits) x = f32_to_f16(ldist(rng));
    auto d_logits = upload_vec(h_logits);
    h_logits.clear();
    h_logits.shrink_to_fit();

    auto d_slots = upload_vec(std::vector<int32_t>{0, 1, 2, 3});
    auto d_anc_toks = upload_vec(std::vector<uint32_t>{100u, 200u, 300u, 400u});
    auto d_temps = upload_vec(std::vector<float>{0.0f, 0.7f, 0.0f, 0.8f});
    auto d_gmask = upload_vec(std::vector<uint8_t>{1, 0, 1, 0});
    auto d_seeds = upload_vec(std::vector<uint64_t>{11ULL, 22ULL, 33ULL, 44ULL});
    auto d_steps = upload_vec(std::vector<uint64_t>{1ULL, 2ULL, 3ULL, 4ULL});

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "eventCreate ev0");
    check_cuda(cudaEventCreate(&ev1), "eventCreate ev1");

    for (int ctx_len : {256, 2048}) {
        fill_ctx(ctx_len);
        auto d_anchors = upload_vec(std::vector<int32_t>{ctx_len, ctx_len, ctx_len, ctx_len});

        for (int B : {1, 4}) {
            // Functional correctness & finiteness verification (backbone + top-16 + selector).
            eng.forward_block(lt, stream, B, d_emb4.as<__nv_bfloat16>(), d_slots.as<int32_t>(),
                              d_anchors.as<int32_t>(), d_pred_b.as<__nv_bfloat16>(), d_pred_h.as<__half>());
            eng.extract_topk_candidates(stream, d_logits.as<__half>(), B * cfg.pred_slots(), cfg.vocab_size,
                                        d_cids.as<uint32_t>(), d_uvals.as<float>(),
                                        cfg.output_multiplier, cfg.final_logit_softcapping);
            eng.selector_score_and_walk(lt, stream, B, d_pred_b.as<__nv_bfloat16>(), d_anc_toks.as<uint32_t>(),
                                        d_cids.as<uint32_t>(), d_uvals.as<float>(),
                                        d_temps.as<float>(), d_gmask.as<uint8_t>(),
                                        d_seeds.as<uint64_t>(), d_steps.as<uint64_t>(),
                                        d_dtoks.as<uint32_t>(), d_qrows.as<float>());
            check_cuda(cudaStreamSynchronize(stream), "sync real check");

            auto pred_f = download_bf16_as_f32(d_pred_b, static_cast<size_t>(B * cfg.pred_slots()) * H);
            for (float v : pred_f) require(std::isfinite(v), "non-finite pred_hidden on real weights");
            auto pred_hf = download_fp16_as_f32(d_pred_h, static_cast<size_t>(B * cfg.pred_slots()) * H);
            for (float v : pred_hf) require(std::isfinite(v), "non-finite pred_fp16 on real weights");
            auto toks = download_vec<uint32_t>(d_dtoks, static_cast<size_t>(B * cfg.pred_slots()));
            for (uint32_t tk : toks) require(tk < static_cast<uint32_t>(cfg.vocab_size), "draft token out of range");
            auto qrows = download_vec<float>(d_qrows, static_cast<size_t>(B * cfg.pred_slots() * cfg.selector_top_k));
            for (int r = 0; r < B * cfg.pred_slots(); ++r) {
                float s = 0.0f;
                for (int k = 0; k < cfg.selector_top_k; ++k) {
                    float qv = qrows[r * cfg.selector_top_k + k];
                    require(std::isfinite(qv) && qv >= 0.0f && qv <= 1.0001f, "invalid q_row prob");
                    s += qv;
                }
                require(std::fabs(s - 1.0f) < 1e-4f, "q_row probs do not sum to 1");
            }

            // Benchmark eager forward_block.
            const int warmup = 5, iters = 30;
            for (int i = 0; i < warmup; ++i) {
                eng.forward_block(lt, stream, B, d_emb4.as<__nv_bfloat16>(), d_slots.as<int32_t>(),
                                  d_anchors.as<int32_t>(), d_pred_b.as<__nv_bfloat16>(), d_pred_h.as<__half>());
            }
            check_cuda(cudaEventRecord(ev0, stream), "rec ev0");
            for (int i = 0; i < iters; ++i) {
                eng.forward_block(lt, stream, B, d_emb4.as<__nv_bfloat16>(), d_slots.as<int32_t>(),
                                  d_anchors.as<int32_t>(), d_pred_b.as<__nv_bfloat16>(), d_pred_h.as<__half>());
            }
            check_cuda(cudaEventRecord(ev1, stream), "rec ev1");
            check_cuda(cudaEventSynchronize(ev1), "sync ev1");
            float eager_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&eager_ms, ev0, ev1), "elapsed eager");
            eager_ms /= static_cast<float>(iters);

            // Benchmark CUDA Graph forward_block.
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin bench capture");
            eng.forward_block(lt, stream, B, d_emb4.as<__nv_bfloat16>(), d_slots.as<int32_t>(),
                              d_anchors.as<int32_t>(), d_pred_b.as<__nv_bfloat16>(), d_pred_h.as<__half>());
            check_cuda(cudaStreamEndCapture(stream, &graph), "end bench capture");
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "inst bench graph");
            for (int i = 0; i < warmup; ++i) check_cuda(cudaGraphLaunch(exec, stream), "warmup graph");
            check_cuda(cudaEventRecord(ev0, stream), "rec g0");
            for (int i = 0; i < iters; ++i) check_cuda(cudaGraphLaunch(exec, stream), "bench graph");
            check_cuda(cudaEventRecord(ev1, stream), "rec g1");
            check_cuda(cudaEventSynchronize(ev1), "sync g1");
            float graph_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&graph_ms, ev0, ev1), "elapsed graph");
            graph_ms /= static_cast<float>(iters);
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);

            // Benchmark top-16 + selector_score_and_walk.
            for (int i = 0; i < warmup; ++i) {
                eng.extract_topk_candidates(stream, d_logits.as<__half>(), B * cfg.pred_slots(), cfg.vocab_size,
                                            d_cids.as<uint32_t>(), d_uvals.as<float>(), 1.0f, 0.0f);
                eng.selector_score_and_walk(lt, stream, B, d_pred_b.as<__nv_bfloat16>(), d_anc_toks.as<uint32_t>(),
                                            d_cids.as<uint32_t>(), d_uvals.as<float>(),
                                            d_temps.as<float>(), d_gmask.as<uint8_t>(),
                                            d_seeds.as<uint64_t>(), d_steps.as<uint64_t>(),
                                            d_dtoks.as<uint32_t>(), d_qrows.as<float>());
            }
            check_cuda(cudaEventRecord(ev0, stream), "rec s0");
            for (int i = 0; i < iters; ++i) {
                eng.extract_topk_candidates(stream, d_logits.as<__half>(), B * cfg.pred_slots(), cfg.vocab_size,
                                            d_cids.as<uint32_t>(), d_uvals.as<float>(), 1.0f, 0.0f);
                eng.selector_score_and_walk(lt, stream, B, d_pred_b.as<__nv_bfloat16>(), d_anc_toks.as<uint32_t>(),
                                            d_cids.as<uint32_t>(), d_uvals.as<float>(),
                                            d_temps.as<float>(), d_gmask.as<uint8_t>(),
                                            d_seeds.as<uint64_t>(), d_steps.as<uint64_t>(),
                                            d_dtoks.as<uint32_t>(), d_qrows.as<float>());
            }
            check_cuda(cudaEventRecord(ev1, stream), "rec s1");
            check_cuda(cudaEventSynchronize(ev1), "sync s1");
            float sel_ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&sel_ms, ev0, ev1), "elapsed sel");
            sel_ms /= static_cast<float>(iters);

            std::printf("[BENCH] Real Qwen4-DFlash2 ctx=%4d B=%d: backbone_eager=%.3f ms, backbone_graph=%.3f ms, "
                        "topk16+selector=%.3f ms\n",
                        ctx_len, B, eager_ms, graph_ms, sel_ms);
        }
    }

    size_t free_peak = 0;
    check_cuda(cudaMemGetInfo(&free_peak, &total_vram), "cudaMemGetInfo peak");
    double peak_mib = static_cast<double>(free_start - free_peak) / (1024.0 * 1024.0);
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    std::printf("[PASS] Test 3 real Qwen4-35B-A3B-DFlash2 checkpoint verified (0 NaN/Inf, peak VRAM delta=%.1f MiB)\n",
                peak_mib);
}

} // namespace

int main() {
    try {
        cudaDeviceProp prop{};
        check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
        std::printf("=== DFlash2 Native CUDA Verification Suite (%s, SM %d.%d) ===\n",
                    prop.name, prop.major, prop.minor);

        cudaStream_t stream = nullptr;
        cublasLtHandle_t lt = nullptr;
        check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");
        check_cublas(cublasLtCreate(&lt), "cublasLtCreate");

        {
            test_conv_kernels(stream);
            test_qkv_norm_rope_and_swa_attn(stream);
            test_topk_candidates(stream, lt);
            test_selector_score_and_walk(stream, lt);
        }
        {
            test_full_5layer_end_to_end_and_graph(stream, lt);
        }
        {
            test_elastic_pool_grow_and_trim(stream, lt);
            test_review_regressions(stream, lt);
            test_verify_stride_and_overflow_guards(stream, lt);
        }
        {
            test_real_checkpoint_and_benchmark(stream, lt);
        }

        cublasLtDestroy(lt);
        cudaStreamDestroy(stream);
        std::printf("=== ALL DFLASH2 CUDA TESTS PASSED ===\n");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: %s\n", ex.what());
        return 1;
    }
}
