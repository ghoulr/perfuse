/*
Standalone verification and benchmark harness for pkg/backend_cuda/csrc/q5_k.cuh.

Build and run from the repository root after configuring CMake:
  cmake --build pkg/backend_cuda/csrc/build --target check_q5_k
  pkg/backend_cuda/csrc/build/test_cuda_q5_k [--gguf <model.gguf>] [--ggml-lib <libggml-base.so.1>] [--bench]
*/

#include "q5_k.cuh"

#include <dlfcn.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using GgmlDequantQ5KFn = void (*)(const void* x, float* y, int64_t k);

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

void require(bool cond, const std::string& msg) {
    if (!cond) {
        throw std::runtime_error("Assertion failed: " + msg);
    }
}

float fp16_bits_to_float(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t fbits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fbits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03ffu;
            fbits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fbits = sign | 0x7f800000u | (mant << 13);
    } else {
        fbits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fbits, sizeof(out));
    return out;
}

uint16_t float_to_fp16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

void cpu_dequantize_row_q5_k_fallback(const void* src, float* dst, int64_t k) {
    const auto* blocks = reinterpret_cast<const q5_k::Block*>(src);
    const int64_t nb = k / q5_k::kBlockElements;
    for (int64_t b = 0; b < nb; ++b) {
        const q5_k::Block& blk = blocks[b];
        const float d = fp16_bits_to_float(blk.d);
        const float dmin = fp16_bits_to_float(blk.dmin);
        uint8_t sc[8];
        uint8_t mn[8];
        for (int j = 0; j < 4; ++j) {
            sc[j] = blk.scales[j] & 63u;
            mn[j] = blk.scales[j + 4] & 63u;
        }
        for (int j = 4; j < 8; ++j) {
            sc[j] = static_cast<uint8_t>((blk.scales[j + 4] & 0x0fu) | ((blk.scales[j - 4] >> 6) << 4));
            mn[j] = static_cast<uint8_t>((blk.scales[j + 4] >> 4) | ((blk.scales[j] >> 6) << 4));
        }
        for (int c = 0; c < 4; ++c) {
            const float d1 = d * static_cast<float>(sc[2 * c]);
            const float m1 = dmin * static_cast<float>(mn[2 * c]);
            const float d2 = d * static_cast<float>(sc[2 * c + 1]);
            const float m2 = dmin * static_cast<float>(mn[2 * c + 1]);
            const uint8_t u1 = static_cast<uint8_t>(1u << (2 * c));
            const uint8_t u2 = static_cast<uint8_t>(1u << (2 * c + 1));
            for (int l = 0; l < 32; ++l) {
                const uint8_t qbyte = blk.qs[c * 32 + l];
                const int q1 = (qbyte & 0x0fu) + ((blk.qh[l] & u1) ? 16 : 0);
                const int q2 = (qbyte >> 4) + ((blk.qh[l] & u2) ? 16 : 0);
                dst[b * 256 + c * 64 + l] = d1 * static_cast<float>(q1) - m1;
                dst[b * 256 + c * 64 + 32 + l] = d2 * static_cast<float>(q2) - m2;
            }
        }
    }
}

struct ErrorStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cosine = 1.0;
};

ErrorStats compare_vectors(const std::vector<float>& got, const std::vector<float>& ref) {
    require(got.size() == ref.size(), "size mismatch in compare_vectors");
    double max_abs = 0.0;
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double got_sq = 0.0;
    double dot = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        require(std::isfinite(g), "non-finite GPU output value");
        const double diff = std::abs(g - r);
        if (diff > max_abs) max_abs = diff;
        err_sq += diff * diff;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    ErrorStats st;
    st.max_abs = max_abs;
    st.rel_l2 = ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : std::sqrt(err_sq);
    st.cosine = (ref_sq > 0.0 && got_sq > 0.0) ? (dot / std::sqrt(ref_sq * got_sq)) : 1.0;
    return st;
}

template <typename T>
T host_from_float(float v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __float2half_rn(v);
    } else {
        return __float2bfloat16_rn(v);
    }
}

template <typename T>
float host_to_float(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else if constexpr (std::is_same_v<T, __half>) {
        return __half2float(v);
    } else {
        return __bfloat162float(v);
    }
}

std::vector<q5_k::Block> make_synthetic_blocks(int inputs, int outputs, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> scale_dist(0.0005f, 0.02f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    const int nb = inputs / q5_k::kBlockElements;
    std::vector<q5_k::Block> blocks(static_cast<size_t>(outputs) * nb);
    for (size_t i = 0; i < blocks.size(); ++i) {
        q5_k::Block& blk = blocks[i];
        if (i == 0) {
            // All-zero block edge case.
            std::memset(&blk, 0, sizeof(blk));
            continue;
        }
        if (i == 1) {
            // Saturated 6-bit scales/mins and alternating high/low bits.
            blk.d = float_to_fp16_bits(0.015625f);
            blk.dmin = float_to_fp16_bits(0.03125f);
            std::memset(blk.scales, 0xff, sizeof(blk.scales));
            for (int l = 0; l < 32; ++l) blk.qh[l] = static_cast<uint8_t>((l * 37) & 0xff);
            for (int l = 0; l < 128; ++l) blk.qs[l] = static_cast<uint8_t>((l * 53) & 0xff);
            continue;
        }
        blk.d = float_to_fp16_bits(scale_dist(rng));
        blk.dmin = float_to_fp16_bits(scale_dist(rng));
        for (uint8_t& s : blk.scales) s = static_cast<uint8_t>(byte_dist(rng));
        for (uint8_t& h : blk.qh) h = static_cast<uint8_t>(byte_dist(rng));
        for (uint8_t& q : blk.qs) q = static_cast<uint8_t>(byte_dist(rng));
    }
    return blocks;
}

template <typename InT, typename OutT>
ErrorStats run_projection_check(
    cudaStream_t stream,
    const q5_k::Matrix& mat,
    const std::vector<float>& w_ref,
    int rows,
    int x_stride_pad,
    int y_stride_pad,
    bool use_bias,
    bool add_residual,
    bool use_workspace,
    uint32_t seed,
    q5_k::ComputeMode compute_mode = q5_k::ComputeMode::kExactF32,
    size_t custom_workspace_bytes = 0) {
    const int inputs = mat.inputs;
    const int outputs = mat.outputs;
    const int x_stride = inputs + x_stride_pad;
    const int y_stride = outputs + y_stride_pad;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<InT> h_x(static_cast<size_t>(rows) * x_stride);
    std::vector<float> h_x_f32(static_cast<size_t>(rows) * inputs);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < x_stride; ++c) {
            float v = (c < inputs) ? dist(rng) : 999.0f;
            InT q = host_from_float<InT>(v);
            h_x[static_cast<size_t>(r) * x_stride + c] = q;
            if (c < inputs) {
                h_x_f32[static_cast<size_t>(r) * inputs + c] = host_to_float(q);
            }
        }
    }

    std::vector<float> h_bias(outputs, 0.0f);
    if (use_bias) {
        for (int n = 0; n < outputs; ++n) h_bias[n] = dist(rng) * 0.25f;
    }

    const float sentinel = -123.5f;
    std::vector<OutT> h_y_init(static_cast<size_t>(rows) * y_stride, host_from_float<OutT>(sentinel));
    std::vector<float> h_res_f32(static_cast<size_t>(rows) * outputs, 0.0f);
    if (add_residual) {
        for (int r = 0; r < rows; ++r) {
            for (int n = 0; n < outputs; ++n) {
                OutT q = host_from_float<OutT>(dist(rng) * 0.5f);
                h_y_init[static_cast<size_t>(r) * y_stride + n] = q;
                h_res_f32[static_cast<size_t>(r) * outputs + n] = host_to_float(q);
            }
        }
    }

    // Reference in FP64 on host using quantized-roundtrip activations.
    std::vector<float> h_ref(static_cast<size_t>(rows) * outputs, 0.0f);
    for (int r = 0; r < rows; ++r) {
        const float* xr = h_x_f32.data() + static_cast<size_t>(r) * inputs;
        for (int n = 0; n < outputs; ++n) {
            const float* wn = w_ref.data() + static_cast<size_t>(n) * inputs;
            double acc = 0.0;
            for (int k = 0; k < inputs; ++k) {
                acc += static_cast<double>(xr[k]) * static_cast<double>(wn[k]);
            }
            if (use_bias) acc += static_cast<double>(h_bias[n]);
            if (add_residual) acc += static_cast<double>(h_res_f32[static_cast<size_t>(r) * outputs + n]);
            h_ref[static_cast<size_t>(r) * outputs + n] = host_to_float(host_from_float<OutT>(static_cast<float>(acc)));
        }
    }

    InT* d_x = nullptr;
    OutT* d_y = nullptr;
    float* d_bias = nullptr;
    check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(InT)), "cudaMalloc d_x");
    check_cuda(cudaMalloc(&d_y, h_y_init.size() * sizeof(OutT)), "cudaMalloc d_y");
    if (use_bias) {
        check_cuda(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)), "cudaMalloc d_bias");
        check_cuda(cudaMemcpyAsync(d_bias, h_bias.data(), h_bias.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "copy bias");
    }
    check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(InT),
                               cudaMemcpyHostToDevice, stream), "copy x");
    check_cuda(cudaMemcpyAsync(d_y, h_y_init.data(), h_y_init.size() * sizeof(OutT),
                               cudaMemcpyHostToDevice, stream), "copy y_init");

    q5_k::Workspace ws;
    q5_k::ProjectionOptions opts;
    opts.bias = d_bias;
    opts.add_residual = add_residual;
    opts.x_stride = x_stride_pad > 0 ? x_stride : 0;
    opts.y_stride = y_stride_pad > 0 ? y_stride : 0;
    opts.compute_mode = compute_mode;
    if (use_workspace) {
        const size_t ws_bytes = custom_workspace_bytes > 0
            ? custom_workspace_bytes
            : q5_k::recommended_workspace_bytes(rows, inputs, outputs);
        check_cuda(ws.ensure(ws_bytes), "ensure workspace");
        opts.workspace = ws.view();
    }

    check_cuda(q5_k::project<InT, OutT>(stream, mat, rows, d_x, d_y, opts), "q5_k::project");

    std::vector<OutT> h_y(h_y_init.size());
    check_cuda(cudaMemcpyAsync(h_y.data(), d_y, h_y.size() * sizeof(OutT),
                               cudaMemcpyDeviceToHost, stream), "copy y");
    check_cuda(cudaStreamSynchronize(stream), "sync");

    cudaFree(d_bias);
    cudaFree(d_y);
    cudaFree(d_x);

    // Check padding columns untouched when y_stride > outputs.
    const float expected_sentinel = host_to_float(host_from_float<OutT>(sentinel));
    std::vector<float> h_got(static_cast<size_t>(rows) * outputs);
    for (int r = 0; r < rows; ++r) {
        for (int n = 0; n < outputs; ++n) {
            h_got[static_cast<size_t>(r) * outputs + n] =
                host_to_float(h_y[static_cast<size_t>(r) * y_stride + n]);
        }
        for (int n = outputs; n < y_stride; ++n) {
            const float pad_v = host_to_float(h_y[static_cast<size_t>(r) * y_stride + n]);
            require(pad_v == expected_sentinel, "y_stride padding column was overwritten");
        }
    }

    return compare_vectors(h_got, h_ref);
}

void test_api_validation(cudaStream_t stream) {
    q5_k::Matrix mat;
    std::vector<uint8_t> dummy(q5_k::kBlockBytes, 0);
    require(mat.upload(stream, dummy.data(), dummy.size(), 128, 1) == cudaErrorInvalidValue,
            "reject non-256 inputs");
    require(mat.upload(stream, dummy.data(), dummy.size() - 1, 256, 1) == cudaErrorInvalidValue,
            "reject mismatched byte_len");
    require(mat.upload(stream, nullptr, dummy.size(), 256, 1) == cudaErrorInvalidValue,
            "reject null host_blocks");
    check_cuda(mat.upload(stream, dummy.data(), dummy.size(), 256, 1), "valid upload");

    float* d_buf = nullptr;
    check_cuda(cudaMalloc(&d_buf, 256 * sizeof(float)), "cudaMalloc d_buf");

    // Zero rows is a valid no-op.
    check_cuda(q5_k::project<float, float>(stream, mat, 0, nullptr, nullptr), "rows==0 no-op");
    require(q5_k::project<float, float>(stream, mat, -1, d_buf, d_buf) == cudaErrorInvalidValue,
            "reject negative rows");
    require(q5_k::project<float, float>(stream, mat, 1, nullptr, d_buf) == cudaErrorInvalidValue,
            "reject null x");
    require(q5_k::project<float, float>(stream, mat, 1, d_buf, nullptr) == cudaErrorInvalidValue,
            "reject null y");

    q5_k::ProjectionOptions bad_stride;
    bad_stride.x_stride = 128;
    require(q5_k::project<float>(stream, mat, 1, d_buf, d_buf, bad_stride) == cudaErrorInvalidValue,
            "reject x_stride < inputs");

    q5_k::ProjectionOptions bad_ws;
    bad_ws.workspace.ptr = reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(d_buf) + 1);
    bad_ws.workspace.bytes = 1024;
    require(q5_k::project<float>(stream, mat, 16, d_buf, d_buf, bad_ws) == cudaErrorInvalidValue,
            "reject misaligned workspace");

    q5_k::ProjectionOptions bad_mode;
    bad_mode.compute_mode = static_cast<q5_k::ComputeMode>(99);
    require(q5_k::project<float>(stream, mat, 16, d_buf, d_buf, bad_mode) == cudaErrorInvalidValue,
            "reject invalid compute_mode");

    require(q5_k::dequantize_rows<float>(stream, mat, 0, 2, d_buf) == cudaErrorInvalidValue,
            "reject out-of-range dequantize_rows");

    check_cuda(cudaStreamSynchronize(stream), "sync validation");
    cudaFree(d_buf);
    std::printf("[PASS] API validation and fast-fail checks\n");
}

void test_synthetic_suite(cudaStream_t stream, GgmlDequantQ5KFn ggml_dequant) {
    GgmlDequantQ5KFn ref_deq = ggml_dequant ? ggml_dequant : cpu_dequantize_row_q5_k_fallback;

    // 1. Exact block-level dequantization check (including zero/saturated blocks).
    {
        const int inputs = 1024;
        const int outputs = 65;
        auto blocks = make_synthetic_blocks(inputs, outputs, 101);
        q5_k::Matrix mat;
        check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                   "upload synthetic");

        std::vector<float> ref(static_cast<size_t>(outputs) * inputs);
        for (int n = 0; n < outputs; ++n) {
            ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                    ref.data() + static_cast<size_t>(n) * inputs, inputs);
        }

        float* d_out = nullptr;
        check_cuda(cudaMalloc(&d_out, ref.size() * sizeof(float)), "cudaMalloc d_out");
        check_cuda(q5_k::dequantize_rows<float>(stream, mat, 0, outputs, d_out), "dequantize_rows");
        std::vector<float> got(ref.size());
        check_cuda(cudaMemcpyAsync(got.data(), d_out, got.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "copy deq");
        check_cuda(cudaStreamSynchronize(stream), "sync deq");
        cudaFree(d_out);

        ErrorStats st = compare_vectors(got, ref);
        require(st.max_abs == 0.0, "synthetic dequantize_rows max_abs != 0");

        // Also test non-zero row_offset and padded out_stride without clobbering padding.
        const int slice_off = 17;
        const int slice_rows = 19;
        const int pad_stride = inputs + 13;
        const float sentinel = -77.25f;
        std::vector<float> h_slice(static_cast<size_t>(slice_rows) * pad_stride, sentinel);
        float* d_slice = nullptr;
        check_cuda(cudaMalloc(&d_slice, h_slice.size() * sizeof(float)), "cudaMalloc d_slice");
        check_cuda(cudaMemcpyAsync(d_slice, h_slice.data(), h_slice.size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream), "copy slice init");
        check_cuda(q5_k::dequantize_rows<float>(stream, mat, slice_off, slice_rows, d_slice, pad_stride),
                   "dequantize_rows slice");
        check_cuda(cudaMemcpyAsync(h_slice.data(), d_slice, h_slice.size() * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream), "copy slice out");
        check_cuda(cudaStreamSynchronize(stream), "sync slice");
        cudaFree(d_slice);
        for (int r = 0; r < slice_rows; ++r) {
            for (int k = 0; k < inputs; ++k) {
                const float g = h_slice[static_cast<size_t>(r) * pad_stride + k];
                const float e = ref[static_cast<size_t>(slice_off + r) * inputs + k];
                require(std::isfinite(g) && std::isfinite(e) && g == e,
                        "sliced dequantize_rows mismatch");
            }
            for (int k = inputs; k < pad_stride; ++k) {
                require(h_slice[static_cast<size_t>(r) * pad_stride + k] == sentinel,
                        "dequantize_rows overwrote stride padding");
            }
        }
        std::printf("[PASS] Synthetic dequantize_rows exact match + slice/stride (max_abs=%.3e, oracle=%s)\n",
                    st.max_abs, ggml_dequant ? "libggml-base" : "cpu-fallback");
    }

    // 2. Multi-row & non-multiple output boundary sweep (with/without workspace,
    //    including WarpsPerRow=4 via {2048, 255} and partial-capacity workspace clamping).
    {
        const int row_cases[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 97, 129};
        const std::pair<int, int> shape_cases[] = {
            {256, 1}, {256, 17}, {512, 65}, {1024, 129}, {1280, 257}, {2048, 255}, {1024, 512}
        };
        double worst_rel = 0.0;
        double worst_abs = 0.0;
        for (auto [inputs, outputs] : shape_cases) {
            auto blocks = make_synthetic_blocks(inputs, outputs, static_cast<uint32_t>(inputs * 31 + outputs));
            std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
            for (int n = 0; n < outputs; ++n) {
                ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                        w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
            }
            q5_k::Matrix mat;
            check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                       "upload boundary");

            for (int rows : row_cases) {
                if (outputs == 512 && rows > 65 && rows != 129) continue;
                for (bool use_ws : {false, true}) {
                    if (use_ws && q5_k::recommended_workspace_bytes(rows, inputs, outputs) == 0) continue;
                    const bool bias = (rows % 2 == 1);
                    const bool res = (rows % 3 == 0);
                    const int x_pad = (rows % 5 == 0) ? 16 : 0;
                    const int y_pad = (rows % 7 == 0) ? 13 : 0;
                    ErrorStats st = run_projection_check<float, float>(
                        stream, mat, w_ref, rows, x_pad, y_pad, bias, res, use_ws,
                        static_cast<uint32_t>(rows * 997 + outputs * 13 + (use_ws ? 1 : 0)));
                    require(st.rel_l2 < 1e-5 && st.cosine > 0.9999999,
                            "FP32 boundary check exceeded tolerance");
                    worst_rel = std::max(worst_rel, st.rel_l2);
                    worst_abs = std::max(worst_abs, st.max_abs);
                }
            }
        }
        std::printf("[PASS] Multi-row & non-aligned boundary sweep (worst max_abs=%.3e, rel_l2=%.3e)\n",
                    worst_abs, worst_rel);

        // Partial-capacity workspace clamping test: workspace fits split_k=2 when desired split_k=8.
        {
            const int inputs = 2048;
            const int outputs = 255;
            const int rows = 17;
            auto blocks = make_synthetic_blocks(inputs, outputs, 2026);
            std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
            for (int n = 0; n < outputs; ++n) {
                ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                        w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
            }
            q5_k::Matrix mat;
            check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                       "upload partial ws");
            std::vector<float> h_x(static_cast<size_t>(rows) * inputs);
            std::mt19937 rng(4242);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (float& v : h_x) v = dist(rng);
            std::vector<float> h_ref(static_cast<size_t>(rows) * outputs, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < outputs; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < inputs; ++k) {
                        acc += static_cast<double>(h_x[static_cast<size_t>(r) * inputs + k]) *
                               static_cast<double>(w_ref[static_cast<size_t>(n) * inputs + k]);
                    }
                    h_ref[static_cast<size_t>(r) * outputs + n] = static_cast<float>(acc);
                }
            }
            float* d_x = nullptr;
            float* d_y = nullptr;
            check_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "partial ws d_x");
            check_cuda(cudaMalloc(&d_y, h_ref.size() * sizeof(float)), "partial ws d_y");
            check_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream), "partial ws copy x");
            const size_t full_ws = q5_k::recommended_workspace_bytes(rows, inputs, outputs);
            const size_t two_split_ws = static_cast<size_t>(2) * rows * outputs * sizeof(float);
            require(full_ws > two_split_ws, "expected desired split_k > 2 for partial workspace test");
            q5_k::Workspace ws;
            check_cuda(ws.ensure(two_split_ws), "ensure partial ws");
            q5_k::ProjectionOptions opts;
            opts.workspace = ws.view();
            check_cuda(q5_k::project<float>(stream, mat, rows, d_x, d_y, opts), "project partial ws");
            std::vector<float> h_got(h_ref.size());
            check_cuda(cudaMemcpyAsync(h_got.data(), d_y, h_got.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "partial ws copy y");
            check_cuda(cudaStreamSynchronize(stream), "sync partial ws");
            cudaFree(d_y);
            cudaFree(d_x);
            ErrorStats st = compare_vectors(h_got, h_ref);
            require(st.rel_l2 < 1e-5 && st.cosine > 0.9999999, "partial workspace projection failed");
            std::printf("[PASS] Partial-capacity workspace clamping (ws=%zu/%zu B, rel_l2=%.3e)\n",
                        two_split_ws, full_ws, st.rel_l2);
        }
    }

    // 3. Data-type matrix: FP16, BF16, and mixed FP16/BF16 -> FP32.
    {
        const int inputs = 1280;
        const int outputs = 193;
        auto blocks = make_synthetic_blocks(inputs, outputs, 777);
        std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
        for (int n = 0; n < outputs; ++n) {
            ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                    w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
        }
        q5_k::Matrix mat;
        check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                   "upload dtype");

        for (int rows : {1, 4, 17, 65}) {
            auto s_f16 = run_projection_check<__half, __half>(stream, mat, w_ref, rows, 0, 0, true, true, true, 11 + rows);
            auto s_bf16 = run_projection_check<__nv_bfloat16, __nv_bfloat16>(stream, mat, w_ref, rows, 0, 0, true, false, true, 22 + rows);
            auto s_f16_f32 = run_projection_check<__half, float>(stream, mat, w_ref, rows, 8, 5, true, false, true, 33 + rows);
            auto s_bf16_f32 = run_projection_check<__nv_bfloat16, float>(stream, mat, w_ref, rows, 8, 5, false, true, true, 44 + rows);
            require(s_f16.rel_l2 < 1e-3 && s_f16.cosine > 0.99999, "FP16->FP16 tolerance");
            require(s_bf16.rel_l2 < 5e-3 && s_bf16.cosine > 0.9999, "BF16->BF16 tolerance");
            require(s_f16_f32.rel_l2 < 1e-5 && s_f16_f32.cosine > 0.9999999, "FP16->FP32 tolerance");
            require(s_bf16_f32.rel_l2 < 1e-5 && s_bf16_f32.cosine > 0.9999999, "BF16->FP32 tolerance");
        }
        std::printf("[PASS] Dtype coverage (FP16, BF16, FP16->FP32, BF16->FP32)\n");
    }

    // 4. Opt-in Tensor Core fast mode (BF16 MMA + FP32 accumulation) boundary,
    //    stride alignment (Vec4X true/false), split-K, and dtype coverage.
    {
        const int tc_rows[] = {1, 8, 9, 13, 16, 17, 31, 32, 33, 63, 64, 65, 75, 138, 193, 257};
        const std::pair<int, int> tc_shapes[] = {
            {256, 1}, {256, 17}, {512, 65}, {1024, 129}, {1280, 257}, {2048, 255}
        };
        double worst_rel = 0.0;
        double min_cos = 1.0;
        for (auto [inputs, outputs] : tc_shapes) {
            auto blocks = make_synthetic_blocks(inputs, outputs, static_cast<uint32_t>(inputs * 53 + outputs));
            std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
            for (int n = 0; n < outputs; ++n) {
                ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                        w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
            }
            q5_k::Matrix mat;
            check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                       "upload tc boundary");

            for (int rows : tc_rows) {
                if (outputs >= 255 && rows > 138 && rows != 193) continue;
                const size_t full_ws = static_cast<size_t>(q5_k::kMaxSplitK) * rows * outputs * sizeof(float);
                for (size_t ws_cap : {size_t{0}, full_ws}) {
                    const bool bias = (rows % 2 == 1);
                    const bool res = (rows % 3 == 0);
                    // Exercise both 16B-aligned (x_pad=16) and unaligned (x_pad=5) paths.
                    const int x_pad = (rows % 4 == 0) ? 16 : ((rows % 5 == 0) ? 5 : 0);
                    const int y_pad = (rows % 7 == 0) ? 13 : 0;
                    ErrorStats st = run_projection_check<float, float>(
                        stream, mat, w_ref, rows, x_pad, y_pad, bias, res, ws_cap > 0,
                        static_cast<uint32_t>(rows * 1009 + outputs * 29 + (ws_cap > 0 ? 7 : 0)),
                        q5_k::ComputeMode::kTensorCore, ws_cap);
                    if (rows <= q5_k::kSmallBatchMaxRows) {
                        require(st.rel_l2 < 1e-5 && st.cosine > 0.9999999,
                                "TC small-batch GEMV path must preserve exact FP32 precision");
                    } else {
                        require(st.rel_l2 < 5e-3 && st.cosine > 0.9999,
                                "TC boundary check exceeded tolerance");
                        worst_rel = std::max(worst_rel, st.rel_l2);
                        min_cos = std::min(min_cos, st.cosine);
                    }
                }
            }
        }
        // Check TC workspace clamping boundaries (exact 2 splits, 2 splits - 1 byte,
        // non-integer split capacity) and misaligned base pointer (d_x + 1 with 4-multiple stride).
        {
            const int inputs = 1280; // nb = 5
            const int outputs = 193;
            const int rows = 38;
            auto blocks = make_synthetic_blocks(inputs, outputs, 909);
            std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
            for (int n = 0; n < outputs; ++n) {
                ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                        w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
            }
            q5_k::Matrix mat;
            check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                       "upload tc ws/align");

            const size_t one_split = static_cast<size_t>(rows) * outputs * sizeof(float);
            for (size_t ws_cap : {one_split * 2 - 1, one_split * 2, one_split * 2 + one_split / 2, one_split * 4}) {
                ErrorStats st = run_projection_check<float, float>(
                    stream, mat, w_ref, rows, 0, 0, true, false, true,
                    static_cast<uint32_t>(3000 + ws_cap % 997),
                    q5_k::ComputeMode::kTensorCore, ws_cap);
                require(st.rel_l2 < 5e-3 && st.cosine > 0.9999, "TC partial workspace clamping failed");
            }

            // Misaligned base pointer (d_x + 1, 4-byte aligned but not 16-byte aligned) with 4-multiple stride.
            std::mt19937 rng(9191);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> h_x(static_cast<size_t>(rows) * inputs + 4, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < inputs; ++k) {
                    h_x[1 + static_cast<size_t>(r) * inputs + k] = dist(rng);
                }
            }
            std::vector<float> h_ref(static_cast<size_t>(rows) * outputs, 0.0f);
            for (int r = 0; r < rows; ++r) {
                for (int n = 0; n < outputs; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < inputs; ++k) {
                        acc += static_cast<double>(h_x[1 + static_cast<size_t>(r) * inputs + k]) *
                               static_cast<double>(w_ref[static_cast<size_t>(n) * inputs + k]);
                    }
                    h_ref[static_cast<size_t>(r) * outputs + n] = static_cast<float>(acc);
                }
            }
            float* d_x_raw = nullptr;
            float* d_y = nullptr;
            check_cuda(cudaMalloc(&d_x_raw, h_x.size() * sizeof(float)), "misalign d_x");
            check_cuda(cudaMalloc(&d_y, h_ref.size() * sizeof(float)), "misalign d_y");
            check_cuda(cudaMemcpyAsync(d_x_raw, h_x.data(), h_x.size() * sizeof(float),
                                       cudaMemcpyHostToDevice, stream), "misalign copy x");
            q5_k::Workspace ws;
            check_cuda(ws.ensure(one_split * 3), "misalign ws");
            q5_k::ProjectionOptions opts;
            opts.workspace = ws.view();
            opts.compute_mode = q5_k::ComputeMode::kTensorCore;
            check_cuda(q5_k::project<float>(stream, mat, rows, d_x_raw + 1, d_y, opts), "misalign TC project");
            std::vector<float> h_got(h_ref.size());
            check_cuda(cudaMemcpyAsync(h_got.data(), d_y, h_got.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "misalign copy y");
            check_cuda(cudaStreamSynchronize(stream), "misalign sync");
            cudaFree(d_y);
            cudaFree(d_x_raw);
            ErrorStats st_ma = compare_vectors(h_got, h_ref);
            require(st_ma.rel_l2 < 5e-3 && st_ma.cosine > 0.9999,
                    "TC misaligned base pointer (d_x + 1) failed");
        }
        // Check non-FP32 I/O under kTensorCore.
        {
            const int inputs = 1280, outputs = 193;
            auto blocks = make_synthetic_blocks(inputs, outputs, 888);
            std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
            for (int n = 0; n < outputs; ++n) {
                ref_deq(blocks.data() + static_cast<size_t>(n) * (inputs / 256),
                        w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
            }
            q5_k::Matrix mat;
            check_cuda(mat.upload(stream, blocks.data(), blocks.size() * sizeof(q5_k::Block), inputs, outputs),
                       "upload tc dtype");
            for (int rows : {13, 75, 195}) {
                const size_t ws_cap = static_cast<size_t>(q5_k::kMaxSplitK) * rows * outputs * sizeof(float);
                auto s16 = run_projection_check<__half, __half>(
                    stream, mat, w_ref, rows, 0, 0, true, true, true, 71 + rows,
                    q5_k::ComputeMode::kTensorCore, ws_cap);
                auto sbf = run_projection_check<__nv_bfloat16, __nv_bfloat16>(
                    stream, mat, w_ref, rows, 8, 5, true, false, true, 82 + rows,
                    q5_k::ComputeMode::kTensorCore, ws_cap);
                auto sf32 = run_projection_check<__half, float>(
                    stream, mat, w_ref, rows, 5, 3, false, true, false, 93 + rows,
                    q5_k::ComputeMode::kTensorCore, 0);
                require(s16.rel_l2 < 5e-3 && s16.cosine > 0.9999, "TC FP16->FP16 tolerance");
                require(sbf.rel_l2 < 8e-3 && sbf.cosine > 0.9999, "TC BF16->BF16 tolerance");
                require(sf32.rel_l2 < 5e-3 && sf32.cosine > 0.9999, "TC FP16->FP32 tolerance");
            }
        }
        std::printf("[PASS] TensorCore fast mode boundary/stride/split-K/dtype sweep (worst rel_l2=%.3e, min_cos=%.7f)\n",
                    worst_rel, min_cos);
    }
}

// Minimal GGUF v3 reader for real-model Q5_K tensor verification.
struct GgufTensorInfo {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t type = 0;
    uint64_t offset = 0;
};

struct GgufFile {
    uint64_t data_offset = 0;
    std::vector<GgufTensorInfo> tensors;
};

template <typename T>
T read_le(std::ifstream& f) {
    T v{};
    f.read(reinterpret_cast<char*>(&v), sizeof(T));
    if (!f) throw std::runtime_error("unexpected EOF reading GGUF");
    return v;
}

std::string read_gguf_str(std::ifstream& f) {
    const uint64_t len = read_le<uint64_t>(f);
    std::string s(static_cast<size_t>(len), '\0');
    if (len > 0) {
        f.read(&s[0], static_cast<std::streamsize>(len));
        if (!f) throw std::runtime_error("unexpected EOF reading GGUF string");
    }
    return s;
}

void skip_gguf_val(std::ifstream& f, uint32_t vtype) {
    auto skip_bytes = [&](uint64_t n) {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        if (!f) throw std::runtime_error("seek failed skipping GGUF value");
    };
    switch (vtype) {
        case 0: case 1: case 7: skip_bytes(1); return;
        case 2: case 3: skip_bytes(2); return;
        case 4: case 5: case 6: skip_bytes(4); return;
        case 10: case 11: case 12: skip_bytes(8); return;
        case 8: (void)read_gguf_str(f); return;
        case 9: {
            const uint32_t et = read_le<uint32_t>(f);
            const uint64_t cnt = read_le<uint64_t>(f);
            if (et == 8 || et == 9) {
                for (uint64_t i = 0; i < cnt; ++i) skip_gguf_val(f, et);
            } else {
                const uint64_t esize = (et == 0 || et == 1 || et == 7) ? 1 :
                                       (et == 2 || et == 3) ? 2 :
                                       (et == 4 || et == 5 || et == 6) ? 4 : 8;
                skip_bytes(esize * cnt);
            }
            return;
        }
        default:
            throw std::runtime_error("unknown GGUF metadata type");
    }
}

GgufFile parse_gguf(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("failed to open GGUF: " + path);
    char magic[4];
    f.read(magic, 4);
    require(std::memcmp(magic, "GGUF", 4) == 0, "invalid GGUF magic");
    const uint32_t version = read_le<uint32_t>(f);
    require(version == 3, "expected GGUF v3");
    const uint64_t n_tensors = read_le<uint64_t>(f);
    const uint64_t n_kv = read_le<uint64_t>(f);

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = read_gguf_str(f);
        uint32_t vt = read_le<uint32_t>(f);
        if (key == "general.alignment" && vt == 4) {
            alignment = read_le<uint32_t>(f);
            require(alignment > 0, "invalid GGUF alignment == 0");
        } else {
            skip_gguf_val(f, vt);
        }
    }

    GgufFile out;
    out.tensors.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensorInfo info;
        info.name = read_gguf_str(f);
        const uint32_t ndims = read_le<uint32_t>(f);
        info.dims.resize(ndims);
        for (uint32_t d = 0; d < ndims; ++d) info.dims[d] = read_le<uint64_t>(f);
        info.type = read_le<uint32_t>(f);
        info.offset = read_le<uint64_t>(f);
        out.tensors.push_back(std::move(info));
    }
    const uint64_t pos = static_cast<uint64_t>(f.tellg());
    out.data_offset = ((pos + alignment - 1) / alignment) * alignment;
    return out;
}

void test_real_gguf(
    cudaStream_t stream,
    const std::string& gguf_path,
    GgmlDequantQ5KFn ggml_dequant,
    bool run_bench) {
    GgmlDequantQ5KFn ref_deq = ggml_dequant ? ggml_dequant : cpu_dequantize_row_q5_k_fallback;
    GgufFile gguf = parse_gguf(gguf_path);
    std::ifstream f(gguf_path, std::ios::binary);
    require(static_cast<bool>(f), "reopen GGUF failed");

    std::vector<const GgufTensorInfo*> q5k_tensors;
    std::map<std::pair<int, int>, const GgufTensorInfo*> shape_reps;
    size_t total_q5k_bytes = 0;

    int max_inputs = 0;
    for (const auto& t : gguf.tensors) {
        if (t.type != q5_k::kGgmlTypeQ5K) continue;
        require(t.dims.size() == 2, "expected 2D Q5_K tensor: " + t.name);
        require(t.dims[0] <= static_cast<uint64_t>(INT_MAX) &&
                t.dims[1] <= static_cast<uint64_t>(INT_MAX),
                "Q5_K tensor dimension exceeds INT_MAX: " + t.name);
        const int inputs = static_cast<int>(t.dims[0]);
        const int outputs = static_cast<int>(t.dims[1]);
        require(q5_k::valid_shape(inputs, outputs), "invalid Q5_K shape: " + t.name);
        max_inputs = std::max(max_inputs, inputs);
        total_q5k_bytes += q5_k::matrix_bytes(inputs, outputs);
        q5k_tensors.push_back(&t);
        auto key = std::make_pair(inputs, outputs);
        if (shape_reps.find(key) == shape_reps.end()) {
            shape_reps.emplace(key, &t);
        }
    }

    std::printf("[INFO] GGUF Q5_K tensors=%zu, unique_shapes=%zu, total_compressed=%.3f GiB (%zu bytes)\n",
                q5k_tensors.size(), shape_reps.size(),
                static_cast<double>(total_q5k_bytes) / (1024.0 * 1024.0 * 1024.0), total_q5k_bytes);

    // 1. Verify exact finite FP32 GPU dequantization against oracle on first+middle+last row of ALL Q5_K tensors.
    double worst_deq_diff = 0.0;
    size_t checked_rows = 0;
    float* d_row = nullptr;
    require(max_inputs > 0, "no Q5_K tensors found in GGUF");
    check_cuda(cudaMalloc(&d_row, static_cast<size_t>(max_inputs) * sizeof(float)), "cudaMalloc d_row");
    q5_k::Matrix row_mat;
    for (const auto* t : q5k_tensors) {
        const int inputs = static_cast<int>(t->dims[0]);
        const int outputs = static_cast<int>(t->dims[1]);
        const size_t rbytes = q5_k::row_bytes(inputs);
        std::vector<uint8_t> raw(rbytes);
        std::vector<float> ref(inputs);
        std::vector<float> got(inputs);
        const int sample_rows[3] = {0, outputs / 2, outputs - 1};
        for (int r : sample_rows) {
            f.seekg(static_cast<std::streamoff>(gguf.data_offset + t->offset + static_cast<uint64_t>(r) * rbytes));
            f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(rbytes));
            require(static_cast<bool>(f), "read Q5_K row failed");
            ref_deq(raw.data(), ref.data(), inputs);

            check_cuda(row_mat.upload(stream, raw.data(), rbytes, inputs, 1), "upload sample row");
            check_cuda(q5_k::dequantize_rows<float>(stream, row_mat, 0, 1, d_row), "dequantize sample row");
            check_cuda(cudaMemcpyAsync(got.data(), d_row, inputs * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream), "copy sample row");
            check_cuda(cudaStreamSynchronize(stream), "sync sample row");

            for (int k = 0; k < inputs; ++k) {
                require(std::isfinite(got[k]) && std::isfinite(ref[k]),
                        "non-finite dequantize_rows value in " + t->name);
                const double diff = std::abs(static_cast<double>(got[k]) - static_cast<double>(ref[k]));
                if (diff > worst_deq_diff) worst_deq_diff = diff;
            }
            ++checked_rows;
        }
    }
    cudaFree(d_row);
    require(worst_deq_diff == 0.0, "real GGUF dequantize_rows max_abs != 0");
    std::printf("[PASS] Real GGUF block dequantization across all %zu tensors (%zu rows): max_abs=%.3e (oracle=%s)\n",
                q5k_tensors.size(), checked_rows, worst_deq_diff,
                ggml_dequant ? "libggml-base" : "cpu-fallback");

    // 2. Verify full matrix projection across EVERY unique Cohere Q5_K shape.
    size_t max_ws_seen = 0;
    for (const auto& [shape, t] : shape_reps) {
        const int inputs = shape.first;
        const int outputs = shape.second;
        const size_t nbytes = q5_k::matrix_bytes(inputs, outputs);
        std::vector<uint8_t> raw(nbytes);
        f.seekg(static_cast<std::streamoff>(gguf.data_offset + t->offset));
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
        require(static_cast<bool>(f), "read full tensor failed: " + t->name);

        q5_k::Matrix mat;
        check_cuda(mat.upload(stream, raw.data(), nbytes, inputs, outputs), "upload real tensor");

        std::vector<float> w_ref(static_cast<size_t>(outputs) * inputs);
        const size_t rbytes = q5_k::row_bytes(inputs);
        for (int n = 0; n < outputs; ++n) {
            ref_deq(raw.data() + static_cast<size_t>(n) * rbytes,
                    w_ref.data() + static_cast<size_t>(n) * inputs, inputs);
        }

        // Choose representative decode & prefill row counts; cap huge N=16384 CPU ref cost cleanly.
        std::vector<int> row_tests = (outputs >= 16384)
            ? std::vector<int>{1, 4, 9, 17, 65}
            : std::vector<int>{1, 4, 8, 9, 17, 65, 130};

        double worst_abs = 0.0;
        double worst_rel = 0.0;
        double min_cos = 1.0;
        for (int rows : row_tests) {
            max_ws_seen = std::max(max_ws_seen, q5_k::recommended_workspace_bytes(rows, inputs, outputs));
            ErrorStats st = run_projection_check<float, float>(
                stream, mat, w_ref, rows, 0, 0, true, false, true,
                static_cast<uint32_t>(inputs + outputs + rows));
            require(st.rel_l2 < 1e-5 && st.cosine > 0.9999999,
                    "real GGUF FP32 projection failed on " + t->name);
            worst_abs = std::max(worst_abs, st.max_abs);
            worst_rel = std::max(worst_rel, st.rel_l2);
            min_cos = std::min(min_cos, st.cosine);

            // Also verify zero-workspace path agrees on split-K eligible shapes.
            if (q5_k::recommended_workspace_bytes(rows, inputs, outputs) > 0) {
                ErrorStats st0 = run_projection_check<float, float>(
                    stream, mat, w_ref, rows, 0, 0, true, false, false,
                    static_cast<uint32_t>(inputs + outputs + rows));
                require(st0.rel_l2 < 1e-5 && st0.cosine > 0.9999999,
                        "real GGUF zero-workspace projection failed on " + t->name);
            }
        }

        // Also check FP16 & BF16 on rows=1 and rows=33.
        for (int rows : {1, 33}) {
            auto s16 = run_projection_check<__half, __half>(
                stream, mat, w_ref, rows, 0, 0, true, true, true, 500 + rows);
            auto sbf = run_projection_check<__nv_bfloat16, __nv_bfloat16>(
                stream, mat, w_ref, rows, 0, 0, true, false, true, 600 + rows);
            require(s16.rel_l2 < 2e-3 && s16.cosine > 0.99999, "real GGUF FP16 failed: " + t->name);
            require(sbf.rel_l2 < 5e-3 && sbf.cosine > 0.9999, "real GGUF BF16 failed: " + t->name);
        }

        std::printf("[PASS] Real shape (%4d, %5d) %-28s FP32 max_abs=%.3e rel_l2=%.3e cos=%.9f\n",
                    inputs, outputs, t->name.c_str(), worst_abs, worst_rel, min_cos);

        // Verify opt-in Tensor Core fast mode across all 11 real Cohere shapes
        // (with bounded 7.5 MiB Cohere workspace and zero workspace).
        {
            constexpr size_t kCohereWsBytes =
                static_cast<size_t>(q5_k::kMaxSplitK) * q5_k::kMaxSplitKChunkRows * 3840u * sizeof(float);
            std::vector<int> tc_row_tests = (outputs >= 16384)
                ? std::vector<int>{9, 17, 65}
                : std::vector<int>{9, 13, 38, 75, 138, 200};
            double tc_worst_rel = 0.0;
            double tc_min_cos = 1.0;
            for (int rows : tc_row_tests) {
                for (size_t ws_cap : {size_t{0}, kCohereWsBytes}) {
                    ErrorStats st_tc = run_projection_check<float, float>(
                        stream, mat, w_ref, rows, 0, 0, true, false, ws_cap > 0,
                        static_cast<uint32_t>(inputs * 3 + outputs + rows + (ws_cap > 0 ? 1 : 0)),
                        q5_k::ComputeMode::kTensorCore, ws_cap);
                    require(st_tc.rel_l2 < 5e-3 && st_tc.cosine > 0.9999,
                            "real GGUF TensorCore projection failed on " + t->name);
                    tc_worst_rel = std::max(tc_worst_rel, st_tc.rel_l2);
                    tc_min_cos = std::min(tc_min_cos, st_tc.cosine);
                }
            }
            std::printf("[PASS] Real shape (%4d, %5d) %-28s TC   rel_l2=%.3e cos=%.7f\n",
                        inputs, outputs, t->name.c_str(), tc_worst_rel, tc_min_cos);
        }

        if (run_bench &&
            ((inputs == 1280 && outputs == 3840) ||
             (inputs == 3840 && outputs == 1280) ||
             (inputs == 1024 && outputs == 16384))) {
            const int bench_rows[] = {1, 4, 8, 16, 64, 440};
            for (int rows : bench_rows) {
                if (outputs == 16384 && rows > 16) continue;
                float* d_x = nullptr;
                float* d_y = nullptr;
                check_cuda(cudaMalloc(&d_x, static_cast<size_t>(rows) * inputs * sizeof(float)), "bench d_x");
                check_cuda(cudaMalloc(&d_y, static_cast<size_t>(rows) * outputs * sizeof(float)), "bench d_y");
                check_cuda(cudaMemsetAsync(d_x, 0, static_cast<size_t>(rows) * inputs * sizeof(float), stream), "memset");

                q5_k::Workspace ws;
                const size_t ws_bytes = q5_k::recommended_workspace_bytes(rows, inputs, outputs);
                check_cuda(ws.ensure(ws_bytes), "bench ws");
                q5_k::ProjectionOptions opts;
                opts.workspace = ws.view();

                for (int w = 0; w < 5; ++w) {
                    check_cuda(q5_k::project<float>(stream, mat, rows, d_x, d_y, opts), "warmup");
                }
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                check_cuda(cudaEventCreate(&ev0), "ev0");
                check_cuda(cudaEventCreate(&ev1), "ev1");
                const int iters = 30;
                check_cuda(cudaEventRecord(ev0, stream), "rec0");
                for (int it = 0; it < iters; ++it) {
                    check_cuda(q5_k::project<float>(stream, mat, rows, d_x, d_y, opts), "bench");
                }
                check_cuda(cudaEventRecord(ev1, stream), "rec1");
                check_cuda(cudaEventSynchronize(ev1), "sync ev1");
                float ms = 0.0f;
                check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
                const double avg_ms = static_cast<double>(ms) / iters;
                const double gflops = (2.0 * rows * inputs * outputs) / (avg_ms * 1e6);
                const double bw_gbs = (static_cast<double>(nbytes) +
                                       (static_cast<double>(rows) * (inputs + outputs) * sizeof(float))) /
                                      (avg_ms * 1e6);
                std::printf("  [BENCH] (%4d,%5d) M=%3d ws=%6.1f KiB  %7.3f ms  %6.1f GB/s  %6.2f TFLOPS\n",
                            inputs, outputs, rows, static_cast<double>(ws_bytes) / 1024.0,
                            avg_ms, bw_gbs, gflops / 1000.0);

                if (rows > q5_k::kSmallBatchMaxRows) {
                    constexpr size_t kCohereWsBytes =
                        static_cast<size_t>(q5_k::kMaxSplitK) * q5_k::kMaxSplitKChunkRows * 3840u * sizeof(float);
                    q5_k::Workspace tc_ws;
                    check_cuda(tc_ws.ensure(kCohereWsBytes), "bench tc_ws");
                    q5_k::ProjectionOptions tc_opts;
                    tc_opts.workspace = tc_ws.view();
                    tc_opts.compute_mode = q5_k::ComputeMode::kTensorCore;
                    for (int w = 0; w < 5; ++w) {
                        check_cuda(q5_k::project<float>(stream, mat, rows, d_x, d_y, tc_opts), "tc warmup");
                    }
                    check_cuda(cudaEventRecord(ev0, stream), "tc rec0");
                    for (int it = 0; it < iters; ++it) {
                        check_cuda(q5_k::project<float>(stream, mat, rows, d_x, d_y, tc_opts), "tc bench");
                    }
                    check_cuda(cudaEventRecord(ev1, stream), "tc rec1");
                    check_cuda(cudaEventSynchronize(ev1), "tc sync ev1");
                    float tc_ms = 0.0f;
                    check_cuda(cudaEventElapsedTime(&tc_ms, ev0, ev1), "tc elapsed");
                    const double tc_avg = static_cast<double>(tc_ms) / iters;
                    const double tc_gflops = (2.0 * rows * inputs * outputs) / (tc_avg * 1e6);
                    const double tc_bw = (static_cast<double>(nbytes) +
                                          (static_cast<double>(rows) * (inputs + outputs) * sizeof(float))) /
                                         (tc_avg * 1e6);
                    std::printf("  [TC   ] (%4d,%5d) M=%3d ws=%6.1f KiB  %7.3f ms  %6.1f GB/s  %6.2f TFLOPS\n",
                                inputs, outputs, rows, static_cast<double>(kCohereWsBytes) / 1024.0,
                                tc_avg, tc_bw, tc_gflops / 1000.0);
                }
                cudaEventDestroy(ev1);
                cudaEventDestroy(ev0);
                cudaFree(d_y);
                cudaFree(d_x);
            }
        }
    }
    std::printf("[INFO] Max recommended workspace across tested shapes: %.2f MiB (compressed model=%.2f MiB)\n",
                static_cast<double>(max_ws_seen) / (1024.0 * 1024.0),
                static_cast<double>(total_q5k_bytes) / (1024.0 * 1024.0));
}

} // namespace

int main(int argc, char** argv) {
    std::string gguf_path;
    std::string ggml_lib_path;
    bool run_bench = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--gguf" && i + 1 < argc && *argv[i + 1]) {
            gguf_path = argv[++i];
        } else if (arg == "--ggml-lib" && i + 1 < argc && *argv[i + 1]) {
            ggml_lib_path = argv[++i];
        } else if (arg == "--bench") {
            run_bench = true;
        } else {
            std::fprintf(stderr, "Usage: %s [--gguf <path>] [--ggml-lib <path>] [--bench]\n", argv[0]);
            return 2;
        }
    }

    void* ggml_handle = nullptr;
    GgmlDequantQ5KFn ggml_dequant = nullptr;
    if (!ggml_lib_path.empty()) {
        ggml_handle = dlopen(ggml_lib_path.c_str(), RTLD_NOW);
        if (!ggml_handle) {
            std::fprintf(stderr, "dlopen failed for %s: %s\n", ggml_lib_path.c_str(), dlerror());
            return 1;
        }
        ggml_dequant = reinterpret_cast<GgmlDequantQ5KFn>(dlsym(ggml_handle, "dequantize_row_q5_K"));
        if (!ggml_dequant) {
            std::fprintf(stderr, "dlsym(dequantize_row_q5_K) failed: %s\n", dlerror());
            dlclose(ggml_handle);
            return 1;
        }
    }

    try {
        cudaStream_t stream = nullptr;
        check_cuda(cudaStreamCreate(&stream), "cudaStreamCreate");

        test_api_validation(stream);
        test_synthetic_suite(stream, ggml_dequant);
        if (!gguf_path.empty()) {
            test_real_gguf(stream, gguf_path, ggml_dequant, run_bench);
        }

        check_cuda(cudaStreamDestroy(stream), "cudaStreamDestroy");
        if (ggml_handle) dlclose(ggml_handle);
        std::printf("[PASS] All Q5_K CUDA tests passed.\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[FAIL] %s\n", e.what());
        if (ggml_handle) dlclose(ggml_handle);
        return 1;
    }
}
