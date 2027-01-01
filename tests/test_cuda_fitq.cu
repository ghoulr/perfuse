/*
Unified FITQ 2.0 CUDA regression test covering:
  - fitq_codec.cuh: 15 trellis codes (fq0p5..fq6) + plain8 (W=64), 32x48 decode & centre()
  - fitq.cuh: dense project (MMA, dp4a-1/4/8, split-K, residual, stride, rot_out=1/128, fp16/fp32, plain8)
              and mixed-bit project_routed (repeat=2, fq2/fq3/fq5 on MoE shape [2048,512])
  - fitq_materialize.cuh: materialize<__half> (rot 128/128), materialize<__nv_bfloat16>
              vision non-128 tail block ([32,208], rot 16/1), and on-the-fly int8row
              embedding dequantization + Qwen4 FITQ (normal, MTP, DFlash2) bit-exact equivalence
  - qwen4_ple_table.cuh: sharded BF16 Engram mmap ordering, cross-shard head, EOS/chunked lookup, BF16->FP16
Golden values were generated with upstream FITQ 2.0 reader2 (fitq_codec.py + fitq_golden.py)
using splitmix32 seeds (0x1000+W codec FNV-1a 64; 0x2001 shared half X for block-128 A8 + FP64
FWHT; FP64 unrotate & FP16 int8row for materialize/embedding). Regenerate via reader2 on these seeds.
*/

#include "perfuse_cuda_ops.h"
#include "cuda_test_common.cuh"

using perfuse_test::check_cuda;
using DeviceBuf = perfuse_test::DevBuf;

#include "fitq_codec.cuh"
#include "fitq.cuh"
#include "fitq_grouped.cuh"
#include "fitq_routed_small.cuh"
#include "fitq_mtp_head.cuh"
#include "fitq_materialize.cuh"
#include "qwen4_ple_table.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Single-sequence MTP bypasses the batch graph counters. Observe both stages
// directly so re-creating a graph at a recycled address cannot count as replay.
static thread_local unsigned captures, launches;

extern "C" cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
    static auto end = reinterpret_cast<decltype(&cudaStreamEndCapture)>(dlsym(RTLD_NEXT, __func__));
    const auto rc = end(stream, graph);
    if (rc == cudaSuccess) ++captures;
    return rc;
}

extern "C" cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t stream) {
    static auto launch = reinterpret_cast<decltype(&cudaGraphLaunch)>(dlsym(RTLD_NEXT, __func__));
    const auto rc = launch(exec, stream);
    if (rc == cudaSuccess) ++launches;
    return rc;
}

namespace {

using perfuse_test::DevBuf;
using perfuse_test::bf16_to_bits;
using perfuse_test::half_to_bits;
using perfuse_test::require;
using perfuse_test::require_api;

uint32_t splitmix32(uint32_t& s) {
    s += 0x9E3779B9u;
    uint32_t z = (s ^ (s >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

std::vector<uint32_t> gen_u32(uint32_t seed, size_t n) {
    std::vector<uint32_t> out(n);
    for (auto& v : out) v = splitmix32(seed);
    return out;
}

std::vector<uint8_t> gen_u8(uint32_t seed, size_t n) {
    std::vector<uint8_t> out(n);
    uint32_t w = 0;
    for (size_t i = 0; i < n; ++i) {
        if ((i & 3) == 0) w = splitmix32(seed);
        out[i] = static_cast<uint8_t>(w >> ((i & 3) * 8));
    }
    return out;
}

float gen_value(uint32_t& seed, float lo, float span) {
    return lo + span * (static_cast<float>(splitmix32(seed) & 0xFFFFu) / 65535.0f);
}

std::vector<float> gen_scales(uint32_t seed, size_t n, float lo = 0.05f, float span = 0.20f) {
    std::vector<float> out(n);
    for (auto& v : out) v = gen_value(seed, lo, span);
    return out;
}

std::vector<__half> gen_half(uint32_t seed, size_t n, float lo = -1.5f, float span = 3.0f) {
    std::vector<__half> out(n);
    for (auto& v : out) v = __float2half_rn(gen_value(seed, lo, span));
    return out;
}

uint64_t fnv64(const std::vector<uint8_t>& data) {
    uint64_t h = 0xCBF29CE484222325ull;
    for (uint8_t b : data) h = (h ^ b) * 0x100000001B3ull;
    return h;
}

inline float to_f32(float v) { return v; }
inline float to_f32(__half v) { return __half2float(v); }
inline float to_f32(__nv_bfloat16 v) { return __bfloat162float(v); }

struct Sample { int r, c; float want; };

template <class T>
void check_samples(const std::vector<T>& buf, int stride, std::initializer_list<Sample> pts, float tol, const char* tag) {
    for (const auto& p : pts) {
        float got = to_f32(buf[static_cast<size_t>(p.r) * stride + p.c]);
        if (!std::isfinite(got) || std::fabs(got - p.want) > tol) {
            throw std::runtime_error(std::string(tag) + "[" + std::to_string(p.r) + "," + std::to_string(p.c) +
                                     "] got=" + std::to_string(got) + " want=" + std::to_string(p.want));
        }
    }
}

void upload_signs(DevBuf& dst, uint32_t seed, int n) {
    auto s = gen_u32(seed, static_cast<size_t>((n + 31) / 32));
    if (n % 32) s.back() &= (1u << (n % 32)) - 1u;
    dst.upload(s);
}

struct PackedMatrix {
    DevBuf data, scales, in_signs, out_signs;
    fitq::View view{};
    void build(int N, int K, int W, int rot_in, int rot_out, float unit,
               uint32_t s_data, uint32_t s_scale, uint32_t s_in, uint32_t s_out,
               float sc_lo = 0.05f, float sc_span = 0.20f) {
        if (W == 64) data.upload(gen_u8(s_data, static_cast<size_t>(N) * K));
        else data.upload(gen_u32(s_data, static_cast<size_t>(K / 16) * (N / 16) * W));
        scales.upload(gen_scales(s_scale, static_cast<size_t>(N), sc_lo, sc_span));
        if (rot_in > 1) upload_signs(in_signs, s_in, K);
        if (rot_out > 1) upload_signs(out_signs, s_out, N);
        view = {data.ptr, scales.as<float>(), in_signs.as<uint32_t>(), out_signs.as<uint32_t>(),
                K, N, W, rot_in, rot_out, unit};
    }
};

__global__ void decode_matrix_kernel(fitq::View v, uint8_t* out) {
    const int r = blockIdx.y * 16 + threadIdx.y, k4 = blockIdx.x * 4 + threadIdx.x;
    if (r >= v.outputs || k4 * 4 >= v.inputs) return;
    uint32_t q4 = (v.words == 64)
        ? reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(v.data) + size_t(r) * v.inputs)[k4]
        : fitq::decode4(static_cast<const uint32_t*>(v.data) + (size_t(k4 >> 2) * (v.outputs >> 4) + (r >> 4)) * v.words,
                        v.words, ((r & 15) << 4) | ((k4 & 3) << 2));
    reinterpret_cast<uint32_t*>(out + size_t(r) * v.inputs)[k4] = q4;
}

__global__ void centre_kernel(const int* w, float* out, int n) {
    int i = static_cast<int>(threadIdx.x);
    if (i < n) out[i] = fitq::centre(w[i]);
}

void test_codec_all_codes() {
    struct Entry { int W; float c; uint64_t fnv; };
    static constexpr Entry kCodes[16] = {
        { 4,   1.5f, 0x311E86B3DA8E8601ull}, { 6,   1.0f, 0x149BEED50707AFE3ull}, { 8,   7.5f, 0x64D63869F3502F21ull}, {10,  15.0f, 0x54C89AF228658261ull},
        {12,  15.0f, 0x4A861780DCFB3E9Eull}, {14,  15.0f, 0x9B3F8C222373509Dull}, {16,  22.5f, 0x462A12A85D91DAD7ull}, {20,  22.5f, 0x82EA3AD664E6E2A0ull},
        {24,  19.0f, 0x9F3B9220161955C9ull}, {28,  21.0f, 0x4D76D16A8397E62Full}, {32,  28.5f, 0x2B6BB2881B6EA1CEull}, {36,  28.5f, 0x41650EF5AB226098ull},
        {40, 114.5f, 0xCF920FAE8871FDB4ull}, {44,  97.5f, 0x4564802639055198ull}, {48, 120.0f, 0xC537A0AB397088C6ull}, {64, 128.0f, 0xAFEE8361346221CBull},
    };
    const int N = 32, K = 48;
    std::vector<int> q_w = {0, 18, 50};
    std::vector<float> q_c = {0.0f, 0.0f, 0.0f};
    DevBuf d_raw, d_out, d_w, d_c;
    d_out.alloc(N * K);
    for (const auto& e : kCodes) {
        q_w.push_back(e.W); q_c.push_back(e.c);
        if (e.W == 64) d_raw.upload(gen_u8(0x1000u + e.W, N * K));
        else d_raw.upload(gen_u32(0x1000u + e.W, size_t(K / 16) * (N / 16) * e.W));
        fitq::View v{d_raw.ptr, nullptr, nullptr, nullptr, K, N, e.W, 1, 1, 1.0f};
        decode_matrix_kernel<<<dim3(K / 16, N / 16), dim3(4, 16)>>>(v, d_out.as<uint8_t>());
        check_cuda(cudaGetLastError(), "decode_matrix_kernel");
        require(fnv64(d_out.download<uint8_t>(N * K)) == e.fnv, "codec FNV mismatch W=" + std::to_string(e.W));
    }
    d_w.upload(q_w); d_c.alloc(q_w.size() * sizeof(float));
    centre_kernel<<<1, static_cast<int>(q_w.size())>>>(d_w.as<int>(), d_c.as<float>(), static_cast<int>(q_w.size()));
    check_cuda(cudaGetLastError(), "centre_kernel");
    auto dev_c = d_c.download<float>(q_w.size());
    for (size_t i = 0; i < q_w.size(); ++i)
        require(fitq::centre(q_w[i]) == q_c[i] && dev_c[i] == q_c[i], "centre mismatch");
    std::printf("PASS codec (15 codes + plain8 32x48 FNV-64 + centre)\n");
}

template<class Project>
void require_alignment_error(Project project, const char* tag) {
    try {
        project();
    } catch (const std::runtime_error& e) {
        if (!std::strstr(e.what(), "align")) throw;
        return;
    }
    throw std::runtime_error(std::string("accepted misaligned ") + tag);
}

void test_project_and_routed() {
    DevBuf d_x, d_scratch, d_y, d_views, d_idx;
    d_x.upload(gen_half(0x2001u, 12 * 2048));
    d_scratch.alloc(12 * 2048 * 2);
    auto check_dense = [&](auto tag_type, const fitq::View& v, int rows, int stride, bool res,
                           std::initializer_list<Sample> pts, float tol, const char* tag) {
        using Out = decltype(tag_type);
        if (!res) d_y.alloc(static_cast<size_t>(rows) * stride * sizeof(Out));
        fitq::project<Out>(nullptr, v, rows, stride, d_x.as<__half>(), d_y.as<Out>(), d_scratch.ptr, d_scratch.bytes, res);
        auto out = d_y.download<Out>(static_cast<size_t>(rows) * stride);
        check_samples(out, stride, pts, tol, tag);
        return out;
    };

    // Dense fq4 [512, 2048] rot=128/128 (MMA float + stride=528; dp4a-1 half residual/padding),
    // fq5 [256, 512] rot=128/1 (lm_head MMA half; dp4a-4 float + stride=272), plain8 [256, 512].
    PackedMatrix d1, d2, d3, ex[3];
    d1.build(512, 2048, 32, 128, 128, 0.1201988384f, 0x3001u, 0x3002u, 0x3003u, 0x3004u);
    const auto dense = check_dense(float{}, d1.view, 12, 528, false,
                {{0, 0, -7.792116f}, {0, 257, -3.858504f}, {5, 511, -6.477633f}, {11, 128, 3.864870f}}, 2e-3f, "d1_mma");
    // A workspace large enough for one partial sum per 128 inputs enables split-K.
    DevBuf partial;
    partial.alloc(12 * 512 * (2048 / 128) * sizeof(int32_t));
    for (int rows : {1, 4, 8, 12}) {
        check_cuda(cudaMemset(d_y.ptr, 0, d_y.bytes), "clear dense output");
        fitq::project(nullptr, d1.view, rows, 528, d_x.as<__half>(), d_y.as<float>(),
                      d_scratch.ptr, d_scratch.bytes, false, partial.ptr, partial.bytes);
        const auto split = d_y.download<float>(rows * 528);
        for (int i = 0; i < rows * 528; ++i)
            require(split[i] == (i % 528 < 512 ? dense[i] : 0.0f), "split-K output or stride mismatch");
    }
    auto res0 = gen_half(0x3005u, 512); res0.resize(528, __float2half_rn(7.5f)); d_y.upload(res0);
    auto y1r = check_dense(__half{}, d1.view, 1, 528, true,
                           {{0, 0, -8.382812f}, {0, 257, -3.197266f}, {0, 511, 8.671875f}}, 2e-2f, "d1_res");
    require(__half2float(y1r[527]) == 7.5f, "d1_res stride padding clobbered");

    d2.build(256, 512, 40, 128, 1, 0.0330174901f, 0x3101u, 0x3102u, 0x3103u, 0u);
    check_dense(__half{}, d2.view, 12, 256, false,
                {{0, 0, 0.696993f}, {2, 131, -0.020860f}, {11, 255, -3.221265f}}, 1e-2f, "d2_mma");
    const auto head = check_dense(float{}, d2.view, 3, 272, false,
                                  {{0, 0, 0.696993f}, {2, 131, -0.020860f}}, 1e-3f, "d2_dp4a");
    // Offset a non-rotated output by one float. Scalar stores must preserve the
    // residual rounding of the aligned path without touching either guard.
    for (int rows : {1, 3}) {
        std::vector<float> offset(rows * 272 + 1, 0.75f);
        d_y.upload(offset);
        fitq::project(nullptr, d2.view, rows, 272, d_x.as<__half>(), d_y.as<float>() + 1,
                      d_scratch.ptr, d_scratch.bytes, true, partial.ptr, partial.bytes);
        for (int i = 0; i < rows * 272; ++i)
            if (i % 272 < 256) offset[i + 1] += head[i];
        require(d_y.download<float>(offset.size()) == offset, "unaligned residual or padding mismatch");
    }

    d3.build(256, 512, 64, 128, 128, 1.0f, 0x3201u, 0x3202u, 0x3103u, 0x3204u, 0.01f, 0.04f);
    check_dense(__half{}, d3.view, 10, 256, false,
                {{0, 3, -20.107035f}, {5, 128, 34.656563f}, {9, 255, 43.967358f}}, 8e-2f, "d3_p8");

    // Routed [2048, 512] mixed bits (fq2, fq3, fq5), repeat=2, 4 rows, shared d_x.
    ex[0].build(2048, 512, 16, 128, 128, 0.1252448559f, 0x4001u, 0x4002u, 0x4003u, 0x4004u);
    ex[1].build(2048, 512, 24, 128, 128, 0.1490482688f, 0x4101u, 0x4102u, 0x4103u, 0x4104u);
    ex[2].build(2048, 512, 40, 128, 128, 0.0330174901f, 0x4201u, 0x4202u, 0x4203u, 0x4204u);
    d_views.upload(std::vector<fitq::View>{ex[0].view, ex[1].view, ex[2].view});
    d_idx.upload(std::vector<int32_t>{2, 0, 1, 2});
    d_y.alloc(4 * 2048 * sizeof(float));
    fitq::project_routed<float>(nullptr, d_views.as<fitq::View>(), d_idx.as<int32_t>(),
                                4, 2, 512, 2048, d_x.as<__half>(), d_y.as<float>(), d_scratch.ptr, d_scratch.bytes);
    check_samples(d_y.download<float>(4 * 2048), 2048, {
        {0, 0, -4.937012f}, {0, 2047, -0.384174f}, {1, 0, -2.999277f}, {1, 2047, 2.707477f},
        {2, 0,  2.614766f}, {2, 2047, -0.685633f}, {3, 0,  9.210368f}, {3, 2047, 3.170485f},
    }, 2e-3f, "routed");

    // Two elements retain scalar and pair alignment, but not four-element alignment.
    const auto* x = d_x.as<__half>();
    auto dense_call = [&](fitq::View view, const __half* in, auto* out) {
        fitq::project(nullptr, view, 1, view.outputs, in, out, d_scratch.ptr, d_scratch.bytes, false);
    };
    auto routed_call = [&](const __half* in, auto* out) {
        fitq::project_routed(nullptr, d_views.as<fitq::View>(), d_idx.as<int32_t>(),
                             1, 1, 512, 2048, in, out, d_scratch.ptr, d_scratch.bytes);
    };
    require_alignment_error([&] { dense_call(d1.view, x + 2, d_y.as<float>()); }, "dense input");
    require_alignment_error([&] { routed_call(x + 2, d_y.as<float>()); }, "routed input");
    auto check_output = [&](auto* y) {
        require_alignment_error([&] { dense_call(d1.view, x, y + 2); }, "rotated output");
        require_alignment_error([&] { routed_call(x, y + 2); }, "routed output");
    };
    check_output(d_y.as<__half>());
    check_output(d_y.as<float>());
    for (auto view : {d1.view, d3.view}) {
        view.data = static_cast<const uint8_t*>(view.data) + (view.words == 64 ? 4 : 2);
        require_alignment_error([&] { dense_call(view, x, d_y.as<float>()); }, "dense weights");
    }
    std::printf("PASS project_and_routed (dense fq4/fq5/plain8 + routed mixed-bit repeat=2)\n");
}

__global__ void dequant_int8row_kernel(
    const uint8_t* __restrict__ q,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    int width
) {
    const size_t r = static_cast<size_t>(blockIdx.x);
    const float s = __half2float(scales[r]);
    const uint8_t* row_q = q + r * static_cast<size_t>(width);
    __half* row_out = out + r * static_cast<size_t>(width);
    for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
        row_out[c] = fitq::dequant_int8row(row_q[c], s);
    }
}

__global__ void pair_ref_silu_kernel(
    const __half* __restrict__ g, const __half* __restrict__ u, __half* __restrict__ out,
    int rows, int cols, int stride
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * cols) return;
    const size_t off = (idx / cols) * stride + (idx % cols);
    const float gv = __half2float(g[off]);
    out[off] = __float2half((gv / (1.0f + expf(-gv))) * __half2float(u[off]));
}

// Use the independent, non-split DP4A path as the reference for all row counts.
template<class T>
void reference_dense(fitq::View m, int rows, int stride, const __half* x, T* y, DevBuf& scratch,
                     bool residual = false) {
    auto* a = scratch.as<int8_t>();
    auto* meta = reinterpret_cast<float2*>(a + m.inputs);
    for (int r = 0; r < rows; ++r) {
        fitq::proj_detail::quantize_a8_kernel<false><<<dim3(m.inputs / 128), 128>>>(
            x + r * m.inputs, nullptr, nullptr, m.in_signs, 0, 1, 1, m.inputs, a, meta);
        check_cuda(cudaGetLastError(), "reference quantize");
        fitq::proj_detail::launch_dense_dp4a<1, false>(
            nullptr, dim3(m.outputs / 128), a, meta, m, 1, stride, y + r * stride, nullptr, residual);
    }
}

template<class T>
void check_bits(const DevBuf& got, const DevBuf& ref, int count, const char* tag) {
    const auto a = got.download<T>(count);
    const auto b = ref.download<T>(count);
    require(std::memcmp(a.data(), b.data(), count * sizeof(T)) == 0, tag);
}

void test_dense_paths() {
    constexpr int K = 2048, N = 512, S = N + 16;
    DevBuf x, scratch, partial, ref, got, y, z, act;
    x.upload(gen_half(0x8101u, 65 * K));
    scratch.alloc(65 * K * 2);
    partial.alloc(65 * N * (K / 128) * sizeof(int32_t));
    for (int w : {14, 20, 24, 28, 32, 36, 40, 44, 48, 64}) {
        PackedMatrix a, b;
        a.build(N, K, w, 128, 128, 0.035f, 1, 2, 3, 4);
        b.build(N, K, w, 128, 128, 0.035f, 5, 6, 3, 7);
        const auto init = gen_scales(8, 65 * S);
        ref.upload(init);
        reference_dense(a.view, 65, S, x.as<__half>(), ref.as<float>(), scratch, true);
        for (int rows : {1, 2, 3, 8, 9, 32, 33, 65}) {
            got.upload(init);
            fitq::project(nullptr, a.view, rows, S, x.as<__half>(), got.as<float>(),
                          scratch.ptr, scratch.bytes, true, partial.ptr, partial.bytes);
            check_bits<float>(got, ref, rows * S, "dense split-K, stride or residual mismatch");
        }
        if (w < 20 || w == 64) continue;

        const auto initial = gen_half(9, 8 * S);
        auto pair = [&](int rows, __half* second, int x_offset = 0, int y_offset = 0) {
            return fitq::project_pair(nullptr, a.view, b.view, rows, S, x.as<__half>() + x_offset,
                                      y.as<__half>() + y_offset, second, scratch.ptr, scratch.bytes, partial.ptr, partial.bytes);
        };
        y.upload(initial);
        z.upload(initial);
        require(!pair(1, z.as<__half>()), "pair must reject independent input signs");
        b.view.in_signs = a.view.in_signs;
        require(!pair(1, z.as<__half>(), 2), "pair accepted misaligned input");
        require(!pair(1, z.as<__half>(), 0, 2), "pair accepted misaligned first output");
        require(!pair(1, z.as<__half>() + 2), "pair accepted misaligned second output");
        ref.upload(initial);
        got.upload(initial);
        act.upload(initial);
        reference_dense(a.view, 8, S, x.as<__half>(), ref.as<__half>(), scratch);
        reference_dense(b.view, 8, S, x.as<__half>(), got.as<__half>(), scratch);
        pair_ref_silu_kernel<<<8 * N / 256, 256>>>(ref.as<__half>(), got.as<__half>(), act.as<__half>(), 8, N, S);
        check_cuda(cudaGetLastError(), "reference pair SiLU");
        for (int rows : {1, 2, 3, 8}) {
            y.upload(initial);
            z.upload(initial);
            require(pair(rows, z.as<__half>()), "K/V pair rejected");
            check_bits<__half>(y, ref, rows * S, "K mismatch");
            check_bits<__half>(z, got, rows * S, "V mismatch");
            y.upload(initial);
            require(pair(rows, nullptr), "gate/up pair rejected");
            check_bits<__half>(y, act, rows * S, "gate/up mismatch");
        }
    }

    // At least 64 output tiles select BM=64. Include a tail and an 8-byte scratch offset.
    constexpr int D = 4096, rows = 65, stride_d = D + 16;
    for (int w : {12, 24, 28, 40, 64}) {
        PackedMatrix m;
        m.build(D, 256, w, 128, 128, 0.035f, 21, 22, 23, 24);
        const auto init = gen_half(25, rows * stride_d);
        ref.upload(init);
        got.upload(init);
        reference_dense(m.view, rows, stride_d, x.as<__half>(), ref.as<__half>(), scratch, true);
        fitq::project(nullptr, m.view, rows, stride_d, x.as<__half>(), got.as<__half>(),
                      scratch.as<uint8_t>() + 8, scratch.bytes - 8, true);
        check_bits<__half>(got, ref, rows * stride_d, "dense 64-row tile mismatch");
    }

    // Non-rotated vocab head, including scalar-store fallback and an incomplete final tile.
    constexpr int V = 16384, stride = V + 4;
    for (int w : {32, 40, 48}) {
        PackedMatrix m;
        m.build(V, K, w, 128, 1, 0.035f, 11, 12, 13, 0);
        const auto init = gen_half(14, 17 * stride + 1);
        for (int offset : {0, 1}) {
            ref.upload(init);
            reference_dense(m.view, 17, stride, x.as<__half>(), ref.as<__half>() + offset, scratch, true);
            for (int rows : {1, 8, 9, 16, 17}) {
                got.upload(init);
                fitq::project(nullptr, m.view, rows, stride, x.as<__half>(), got.as<__half>() + offset,
                              scratch.ptr, scratch.bytes, true);
                check_bits<__half>(got, ref, rows * stride + offset, "vocab head mismatch");
            }
        }
    }
    std::printf("PASS dense, paired and vocab projections against DP4A\n");
}

// Reference kernels matching qwen4.cuh baseline run_moe_fitq exactly.
__global__ void ref_silu_mul_halves_f32_to_fp16(const float* __restrict__ gate_up, __half* __restrict__ act, int rows, int inter) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
    if (idx >= total) return;
    const size_t row = idx / static_cast<size_t>(inter);
    const size_t col = idx % static_cast<size_t>(inter);
    const size_t base = row * (static_cast<size_t>(inter) * 2u);
    const float g = gate_up[base + col];
    act[idx] = __float2half((g / (1.0f + expf(-g))) * gate_up[base + inter + col]);
}

__global__ void ref_moe_weighted_reduce(
    const float* __restrict__ down_out, const float* __restrict__ topk_w,
    float* __restrict__ out, int chunk_T, int t_offset, int K, int H
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(chunk_T) * static_cast<size_t>(H);
    if (idx >= total) return;
    const int lt = static_cast<int>(idx / H);
    const int d = static_cast<int>(idx % H);
    const int gt = t_offset + lt;
    float acc = 0.0f;
    const float* wt = topk_w + static_cast<size_t>(gt) * K;
    for (int k = 0; k < K; ++k) {
        acc += wt[k] * down_out[(static_cast<size_t>(lt) * K + k) * H + d];
    }
    out[static_cast<size_t>(gt) * H + d] = acc;
}

// Mirror of qwen4::moe_grouped_weighted_reduce_kernel.
__global__ void grouped_weighted_reduce(
    const float* __restrict__ down_out, const float* __restrict__ topk_w,
    float* __restrict__ out, int chunk_T, int t_offset, int K, int H, int h_offset, int H_slice
) {
    const int d4 = H_slice >> 2;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(chunk_T) * static_cast<size_t>(d4);
    if (idx >= total) return;
    const int lt = static_cast<int>(idx / d4);
    const int c4 = static_cast<int>(idx % d4);
    const int gt = t_offset + lt;
    const float* wt = topk_w + static_cast<size_t>(gt) * K;
    const float4* base = reinterpret_cast<const float4*>(down_out) + static_cast<size_t>(lt) * K * d4 + c4;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < K; ++k) {
        const float w = wt[k];
        const float4 v = base[static_cast<size_t>(k) * d4];
        acc.x += w * v.x;
        acc.y += w * v.y;
        acc.z += w * v.z;
        acc.w += w * v.w;
    }
    *reinterpret_cast<float4*>(out + static_cast<size_t>(gt) * H + h_offset + c4 * 4) = acc;
}

// Host-built bucket tiles matching qwen4::moe_bucket_scan_kernel layout exactly.
struct TestBuckets {
    DevBuf sorted_m, tile_expert, tile_start, tile_count, num_tiles;
    int max_tiles = 0;

    fitq::grouped::TileView build(const std::vector<int32_t>& topk_idx, int m_off, int cm, int E, cudaStream_t s) {
        constexpr int BM = fitq::grouped::kBM;
        std::vector<int32_t> counts(E, 0);
        for (int m = 0; m < cm; ++m) counts[topk_idx[static_cast<size_t>(m_off + m)]]++;
        std::vector<int32_t> row_off(E, 0);
        int cur = 0;
        for (int e = 0; e < E; ++e) { row_off[e] = cur; cur += counts[e]; }
        std::vector<int32_t> cursor = row_off;
        std::vector<int32_t> h_sorted(cm);
        for (int m = 0; m < cm; ++m) {
            int e = topk_idx[static_cast<size_t>(m_off + m)];
            h_sorted[cursor[e]++] = m;
        }
        std::vector<int32_t> h_te, h_ts, h_tc;
        int hot_tiles = 0;
        for (int tier = 1; tier <= 3; ++tier) {
            for (int e = 0; e < E; ++e) {
                int cnt = counts[e];
                if (cnt == 0) continue;
                int t = (cnt > BM) ? 1 : (cnt > BM / 2 ? 2 : 3);
                if (t != tier) continue;
                int nt = (cnt + BM - 1) / BM;
                for (int k = 0; k < nt; ++k) {
                    h_te.push_back(e);
                    h_ts.push_back(row_off[e] + k * BM);
                    h_tc.push_back(std::min(BM, cnt - k * BM));
                }
            }
            if (tier == 1) hot_tiles = static_cast<int>(h_te.size());
        }
        max_tiles = (cm <= E) ? cm : (E + (cm - E) / BM);
        std::vector<int32_t> h_nt = {static_cast<int32_t>(h_te.size()), hot_tiles};
        h_te.resize(max_tiles, 0);
        h_ts.resize(max_tiles, 0);
        h_tc.resize(max_tiles, 0);
        sorted_m.upload(h_sorted, s);
        tile_expert.upload(h_te, s);
        tile_start.upload(h_ts, s);
        tile_count.upload(h_tc, s);
        num_tiles.upload(h_nt, s);
        return {sorted_m.as<int32_t>(), tile_expert.as<int32_t>(), tile_start.as<int32_t>(),
                tile_count.as<int32_t>(), num_tiles.as<int32_t>()};
    }
};

// Compare every routed output against the unfused sequence, including mixed
// codebooks, both input-sign layouts and repeated routes spanning a warp.
void test_routed_fusion(bool uniform, bool plain8 = false) {
    constexpr int H = 2048, I = 512, E = 16, K = 8, max_t = 65, M = max_t * K;
    constexpr int codes[] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48, 64};
    PackedMatrix gate[E], down[E];
    std::vector<fitq::View> gu, dn;
    uint32_t gu_mask = 0, dn_mask = 0;
    for (int e = 0; e < E; ++e) {
        int a = uniform ? codes[6 + e % 4] : codes[e % (plain8 ? 16 : 15)];
        int b = uniform ? codes[4 + e % 4] : codes[(E - 1 - e) % (plain8 ? 16 : 15)];
        gate[e].build(2 * I, H, a, 128, 128, 0.04f, 20 + e, 40 + e, 60 + e, 80 + e);
        down[e].build(H, I, b, 128, 128, 0.05f, 90 + e, 110 + e, 130 + e, 150 + e);
        if (uniform) gate[e].view.in_signs = gate[0].view.in_signs;
        gu.push_back(gate[e].view);
        dn.push_back(down[e].view);
        gu_mask |= fitq::grouped::code_bit(a);
        dn_mask |= fitq::grouped::code_bit(b);
    }
    std::vector<int32_t> routes;
    for (int t = 0; t < max_t; ++t) {
        for (int k = 0; k < K; ++k) routes.push_back(k == 0 ? 0 : 1 + (k + t) % (E - 1));
    }
    DevBuf x, idx, weights, gu_views, dn_views, scratch, gate_buf, act, down_buf, ref, got;
    auto input = gen_half(0x10a, max_t * H);
    std::fill_n(input.begin() + H, H, __float2half(0.f));
    x.upload(input);
    idx.upload(routes);
    weights.upload(gen_scales(0x10b, M));
    gu_views.upload(gu);
    dn_views.upload(dn);
    scratch.alloc(M * H * sizeof(__half));
    gate_buf.alloc(M * 2 * I * sizeof(float));
    act.alloc(M * I * sizeof(__half));
    down_buf.alloc(M * H * sizeof(float));
    ref.alloc(max_t * H * sizeof(float));
    got.alloc(ref.bytes);
    fitq::project_routed(nullptr, gu_views.as<fitq::View>(), idx.as<int32_t>(), M, K, H, 2 * I,
                         x.as<__half>(), gate_buf.as<float>(), scratch.ptr, scratch.bytes);
    ref_silu_mul_halves_f32_to_fp16<<<M * I / 256, 256>>>(gate_buf.as<float>(), act.as<__half>(), M, I);
    check_cuda(cudaGetLastError(), "reference gate/up");
    fitq::project_routed(nullptr, dn_views.as<fitq::View>(), idx.as<int32_t>(), M, 1, I, H,
                         act.as<__half>(), down_buf.as<float>(), scratch.ptr, scratch.bytes);
    ref_moe_weighted_reduce<<<max_t * H / 256, 256>>>(
        down_buf.as<float>(), weights.as<float>(), ref.as<float>(), max_t, 0, K, H);
    check_cuda(cudaGetLastError(), "reference down");

    if (!plain8) {
        DevBuf counters, dn_counters, partial;
        counters.upload(std::vector<int32_t>(64 * (I / 128), 0));
        dn_counters.upload(std::vector<int32_t>(H / 128, 0));
        partial.alloc(64 * (2 * I * sizeof(int32_t) + I / 128 * sizeof(float2)) * (H / 128));
        cudaStream_t stream;
        check_cuda(cudaStreamCreate(&stream), "create routed stream");
        for (int t = 1; t <= 8; ++t) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture routed graph");
            require(fitq::routed_small::try_run_moe(
                        stream, x.as<__half>(), idx.as<int32_t>(), weights.as<float>(),
                        gu_views.as<fitq::View>(), dn_views.as<fitq::View>(),
                        partial.ptr, partial.bytes, scratch.ptr, scratch.bytes,
                        down_buf.as<float>(), got.as<float>(), counters.as<int32_t>(), counters.bytes,
                        dn_counters.as<int32_t>(), dn_counters.bytes, t, H, I, K,
                        uniform ? gu.front().in_signs : nullptr),
                    "small routed projection rejected");
            check_cuda(cudaStreamEndCapture(stream, &graph), "end routed graph capture");
            check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate routed graph");
            for (int replay = 0; replay < 3; ++replay) {
                check_cuda(cudaMemsetAsync(got.ptr, 0xff, got.bytes, stream), "reset routed output");
                check_cuda(cudaGraphLaunch(exec, stream), "replay routed graph");
                check_cuda(cudaStreamSynchronize(stream), "sync routed graph");
                check_bits<float>(got, ref, t * H, "small routed projection mismatch");
            }
            check_cuda(cudaGraphExecDestroy(exec), "destroy routed exec");
            check_cuda(cudaGraphDestroy(graph), "destroy routed graph");
        }
        check_cuda(cudaStreamDestroy(stream), "destroy routed stream");
        for (const auto* buf : {&counters, &dn_counters}) {
            for (int v : buf->download<int32_t>(buf->bytes / sizeof(int32_t)))
                require(v == 0, "routed graph left a nonzero counter");
        }
    }

    TestBuckets buckets;
    check_cuda(cudaMemset(got.ptr, 0xff, got.bytes), "reset grouped output");
    const auto tiles = buckets.build(routes, 0, M, E, nullptr);
    fitq::grouped::launch_gate_up_silu_a8(
        nullptr, x.as<__half>(), idx.as<int32_t>(), tiles, gu_views.as<fitq::View>(), dn_views.as<fitq::View>(),
        down_buf.ptr, down_buf.bytes, scratch.ptr, scratch.bytes, buckets.max_tiles, max_t, H, I, K,
        uniform ? gu.front().in_signs : nullptr, gu_mask);
    const int step = uniform ? 512 : H;
    for (int h = 0; h < H; h += step) {
        fitq::grouped::launch_down_slice(
            nullptr, scratch.ptr, tiles, dn_views.as<fitq::View>(), down_buf.as<float>(),
            buckets.max_tiles, M, I, H, h / 128, step, dn_mask);
        grouped_weighted_reduce<<<(max_t * step / 4 + 255) / 256, 256>>>(
            down_buf.as<float>(), weights.as<float>(), got.as<float>(), max_t, 0, K, H, h, step);
        check_cuda(cudaGetLastError(), "grouped weighted reduction");
    }
    check_bits<float>(got, ref, max_t * H, "grouped routed projection mismatch");
    std::printf("PASS routed projections (%s input signs, %s)\n",
                uniform ? "shared" : "per-expert", plain8 ? "plain8 + trellis" : "trellis");
}

void test_fitq_mtp_subset_head_kernels() {
    struct Case {
        const char* name;
        int K, N, W, rot_out, rows, M;
        float unit;
        bool single_slot;
    };
    const Case cases[] = {
        {"fq5_rot1_k2048_r1",  2048, 1024, 40,   1, 1, 3, 0.03301749f, true},
        {"fq5_rot1_k128_r1",    128,  512, 40,   1, 1, 2, 0.03301749f, true},
        {"fq5_rot1_k512_r4",    512, 1024, 40,   1, 4, 3, 0.03301749f, false},
        {"fq4_rot1_k512_r4",    512, 1024, 32,   1, 4, 3, 0.12019884f, false},
        {"fq6_rot1_k512_r1",    512,  512, 48,   1, 1, 2, 0.03549775f, true},
        {"fq2_rot1_k512_r1",    512,  512, 16,   1, 1, 2, 0.12524486f, true},
        {"p8_rot1_k512_r4",     512,  512, 64,   1, 4, 2, 1.0f,        false},
        {"fq5_rot128_k512_r4",  512,  512, 40, 128, 4, 2, 0.03301749f, false},
        {"fq4_rot128_k512_r1",  512,  512, 32, 128, 1, 2, 0.12019884f, true},
    };

    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto& c = cases[ci];
        const uint32_t base_seed = 0x8000u + static_cast<uint32_t>(ci * 16u);
        PackedMatrix pm;
        pm.build(c.N, c.K, c.W, 128, c.rot_out, c.unit,
                 base_seed + 1u, base_seed + 2u, base_seed + 3u, base_seed + 4u,
                 c.W == 64 ? 0.01f : 0.02f, c.W == 64 ? 0.04f : 0.08f);
        require(fitq_mtp_head::is_supported_head(pm.view, c.K, c.N),
                std::string("is_supported_head failed for ") + c.name);

        const int n128 = c.N / 128;
        const int cap = 5;
        std::vector<uint16_t> pool(static_cast<size_t>(cap) * c.M);
        for (int s = 0; s < cap; ++s) {
            for (int m = 0; m < c.M; ++m) {
                pool[static_cast<size_t>(s) * c.M + m] = static_cast<uint16_t>((s * 3 + m * 2 + 1) % n128);
            }
        }
        std::vector<int32_t> slots(c.rows);
        for (int r = 0; r < c.rows; ++r) slots[r] = c.single_slot ? 2 : ((r + 1) % cap);

        DevBuf d_x, d_scratch, d_ref, d_pool, d_slots, d_bval, d_bidx, d_sub;
        d_x.upload(gen_half(base_seed + 5u, static_cast<size_t>(c.rows) * c.K));
        d_scratch.alloc(static_cast<size_t>(c.rows) * c.K * 2 + 1024);
        d_ref.alloc(static_cast<size_t>(c.rows) * c.N * sizeof(__half));
        d_pool.upload(pool);
        d_slots.upload(slots);
        d_bval.alloc(static_cast<size_t>(c.rows) * c.M * sizeof(float));
        d_bidx.alloc(static_cast<size_t>(c.rows) * c.M * sizeof(uint32_t));
        d_sub.alloc(static_cast<size_t>(c.rows) * c.M * 128 * sizeof(__half));

        fitq::project<__half>(nullptr, pm.view, c.rows, c.N, d_x.as<__half>(),
                              d_ref.as<__half>(), d_scratch.ptr, d_scratch.bytes, false);
        fitq_mtp_head::launch_subset_head_argmax(
            nullptr, pm.view, d_x.as<__half>(), d_pool.as<uint16_t>(), d_slots.as<int32_t>(),
            d_bval.as<float>(), d_bidx.as<uint32_t>(), c.M, c.rows, c.single_slot);
        check_cuda(cudaGetLastError(), "launch_subset_head_argmax");
        fitq_mtp_head::launch_subset_head_logits(
            nullptr, pm.view, d_x.as<__half>(), d_pool.as<uint16_t>(), d_slots.as<int32_t>(),
            d_sub.as<__half>(), c.M, c.rows, c.single_slot);
        check_cuda(cudaGetLastError(), "launch_subset_head_logits");

        const auto ref = d_ref.download<__half>(static_cast<size_t>(c.rows) * c.N);
        const auto sub = d_sub.download<__half>(static_cast<size_t>(c.rows) * c.M * 128);
        const auto bval = d_bval.download<float>(static_cast<size_t>(c.rows) * c.M);
        const auto bidx = d_bidx.download<uint32_t>(static_cast<size_t>(c.rows) * c.M);

        for (int r = 0; r < c.rows; ++r) {
            const int slot = slots[c.single_slot ? 0 : r];
            for (int m = 0; m < c.M; ++m) {
                const int b128 = pool[static_cast<size_t>(slot) * c.M + m];
                float want_v = -INFINITY;
                uint32_t want_i = UINT32_MAX;
                for (int j = 0; j < 128; ++j) {
                    const uint32_t col = static_cast<uint32_t>(b128 * 128 + j);
                    const __half rh = ref[static_cast<size_t>(r) * c.N + col];
                    const __half sh = sub[(static_cast<size_t>(r) * c.M + m) * 128 + j];
                    require(half_to_bits(sh) == half_to_bits(rh),
                            std::string("subset logits 0-ULP mismatch: ") + c.name);
                    float fv = __half2float(rh);
                    if (std::isnan(fv)) fv = -INFINITY;
                    if (fv > want_v || (fv == want_v && col < want_i)) {
                        want_v = fv;
                        want_i = col;
                    }
                }
                const size_t oi = static_cast<size_t>(r) * c.M + m;
                require(bval[oi] == want_v && bidx[oi] == want_i,
                        std::string("subset argmax mismatch: ") + c.name);
            }
        }
    }

    // Exact tie-breaking (lowest ID wins) and all-NaN / all--Inf fallback safety.
    {
        constexpr int K = 128, N = 256, M = 1;
        PackedMatrix pm;
        pm.build(N, K, 40, 128, 1, 0.03301749f, 0x8901u, 0x8902u, 0x8903u, 0u);
        DevBuf d_x, d_pool, d_slot, d_bval, d_bidx;
        d_pool.upload(std::vector<uint16_t>{1u});
        d_slot.upload(std::vector<int32_t>{0});
        d_bval.alloc(sizeof(float));
        d_bidx.alloc(sizeof(uint32_t));

        // Zero scales -> all logits == +0.0 -> lowest ID in block 1 (128) must win.
        std::vector<float> zero_sc(N, 0.0f);
        pm.scales.upload(zero_sc);
        d_x.upload(gen_half(0x8905u, K));
        fitq_mtp_head::launch_subset_head_argmax(
            nullptr, pm.view, d_x.as<__half>(), d_pool.as<uint16_t>(), d_slot.as<int32_t>(),
            d_bval.as<float>(), d_bidx.as<uint32_t>(), M, 1, true);
        require(d_bval.download<float>(1)[0] == 0.0f && d_bidx.download<uint32_t>(1)[0] == 128u,
                "tie-break lowest ID mismatch");

        // NaN scales -> all logits NaN -> mapped to -inf, lowest ID in block 1 (128) must win.
        std::vector<float> nan_sc(N, std::nanf(""));
        pm.scales.upload(nan_sc);
        fitq_mtp_head::launch_subset_head_argmax(
            nullptr, pm.view, d_x.as<__half>(), d_pool.as<uint16_t>(), d_slot.as<int32_t>(),
            d_bval.as<float>(), d_bidx.as<uint32_t>(), M, 1, true);
        require(d_bval.download<float>(1)[0] == -INFINITY && d_bidx.download<uint32_t>(1)[0] == 128u,
                "all-NaN fallback mismatch");
    }

    std::printf("PASS fitq_mtp_subset_head_kernels (0-ULP fq5/fq4/fq6/fq2/plain8, rot1/128, ties & NaN)\n");
}

std::vector<__half> reference_int8row(const std::vector<uint8_t>& q, const std::vector<__half>& scales, size_t width) {
    std::vector<__half> out(q.size());
    for (size_t i = 0; i < q.size(); ++i)
        out[i] = __float2half(__half2float(scales[i / width]) * (int(q[i]) - 128));
    return out;
}

void test_materialize_and_embedding() {
    DevBuf d_out, d_q, d_sc;
    PackedMatrix m1, m2;

    // Text materialize<__half> plain8 [128, 256] rot=128/128; vision BF16 tail fq6 [32, 208] rot=16/1.
    m1.build(128, 256, 64, 128, 128, 1.0f, 0x5001u, 0x5002u, 0x5003u, 0x5004u, 0.01f, 0.04f);
    d_out.alloc(128 * 256 * sizeof(__half));
    fitq::materialize<__half>(nullptr, m1.view, d_out.as<__half>());
    check_samples(d_out.download<__half>(128 * 256), 256,
                  {{0, 0, 0.157665f}, {17, 133, -3.279748f}, {127, 255, -2.007872f}}, 5e-3f, "mat_fp16");

    m2.build(32, 208, 48, 16, 1, 0.0354977548f, 0x5101u, 0x5102u, 0x5103u, 0u);
    d_out.alloc(32 * 208 * sizeof(__nv_bfloat16));
    fitq::materialize<__nv_bfloat16>(nullptr, m2.view, d_out.as<__nv_bfloat16>());
    check_samples(d_out.download<__nv_bfloat16>(32 * 208), 208,
                  {{0, 0, -0.404289f}, {15, 128, -0.083117f}, {31, 191, -0.306997f}, {31, 207, 0.115848f}}, 5e-3f, "mat_bf16");

    auto h_q = gen_u8(0x6001u, 8 * 256);
    auto h_sc = gen_half(0x6002u, 8, 0.01f, 0.04f);
    d_q.upload(h_q);
    d_sc.upload(h_sc);
    d_out.alloc(8 * 256 * sizeof(__half));
    dequant_int8row_kernel<<<8, 256>>>(d_q.as<uint8_t>(), d_sc.as<__half>(), d_out.as<__half>(), 256);
    check_cuda(cudaGetLastError(), "dequant_int8row_kernel");
    auto emb_out = d_out.download<__half>(8 * 256);
    check_samples(emb_out, 256,
                  {{0, 0, 1.000977f}, {3, 129, -0.033997f}, {7, 255, -2.470703f}}, 2e-3f, "emb");
    const auto ref = reference_int8row(h_q, h_sc, 256);
    require(std::memcmp(ref.data(), emb_out.data(), ref.size() * sizeof(__half)) == 0, "dequant_int8row bit mismatch");
    std::printf("PASS materialize_and_embedding (FP16 rot128 + BF16 vision tail + int8row dequant)\n");
}

void test_wide_materialize() {
    // The last 128 columns require a second grid. Distinguish them from column zero.
    constexpr int K = 65536 * 128, N = 16;
    DevBuf q, scales, out;
    q.alloc(N * K);
    out.alloc(N * K * sizeof(__half));
    scales.upload(std::vector<float>(N, 1.0f));
    check_cuda(cudaMemset(q.ptr, 128, q.bytes), "clear wide plain8");
    check_cuda(cudaMemset(q.as<uint8_t>() + N * K - 128, 129, 128), "seed final plain8 tile");
    check_cuda(cudaMemset(out.ptr, 0xff, out.bytes), "poison wide output");
    const fitq::View view{q.ptr, scales.as<float>(), nullptr, nullptr, K, N, 64, 1, 1, 1.f};
    fitq::materialize(nullptr, view, out.as<__half>());
    __half tail[129];
    check_cuda(cudaMemcpy(tail, out.as<__half>() + N * K - 129, sizeof(tail), cudaMemcpyDeviceToHost),
               "read wide materialization boundary");
    for (int i = 0; i < 129; ++i)
        require(__half2float(tail[i]) == (i ? 1.f : 0.f), "wide materialization boundary mismatch");
}

void test_bf16_engram_table() {
    char tmpl[] = "/tmp/perfuse-fitq-engram-XXXXXX";
    char* dir = mkdtemp(tmpl);
    require(dir != nullptr, "mkdtemp failed");
    const std::string f1 = std::string(dir) + "/s1.safetensors", f0 = std::string(dir) + "/s0.safetensors";
    struct Cleanup {
        std::string a, b, d;
        ~Cleanup() { unlink(a.c_str()); unlink(b.c_str()); rmdir(d.c_str()); }
    } clean{f1, f0, dir};

    auto row_f32 = [](int r, int d) -> float {
        return d == 0 ? float(r) + 0.25f : d == 1 ? -(float(r) + 0.5f) : d == 2 ? float(r) * 0.125f : 0.333984375f;
    };
    uint16_t rows[16][4];
    for (int r = 0; r < 16; ++r)
        for (int d = 0; d < 4; ++d) rows[r][d] = bf16_to_bits(__float2bfloat16(row_f32(r, d)));

    const int64_t mults[3] = {1, 3, -5}, offs[4] = {0, 5, 9, 13}, vocab[4] = {5, 4, 4, 3};
    const uint8_t pad[8] = {};
    auto write_st = [](const std::string& path, const char* hdr,
                       std::initializer_list<std::pair<const void*, size_t>> parts) {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        uint64_t hlen = std::strlen(hdr);
        out.write(reinterpret_cast<const char*>(&hlen), 8);
        out.write(hdr, static_cast<std::streamsize>(hlen));
        for (auto [p, n] : parts) out.write(static_cast<const char*>(p), static_cast<std::streamsize>(n));
        require(out.good(), "write " + path);
    };
    write_st(f1,
        R"({"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight":{"dtype":"BF16","shape":[8,4],"data_offsets":[0,64]},"model.language_model.layers.1.ple.ple_embedding.layer_multipliers":{"dtype":"I64","shape":[3],"data_offsets":[64,88]},"__fitq_shard_pad":{"dtype":"U8","shape":[8],"data_offsets":[88,96]}})",
        {{&rows[8][0], 64}, {mults, 24}, {pad, 8}});
    write_st(f0,
        R"({"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight":{"dtype":"BF16","shape":[8,4],"data_offsets":[0,64]},"model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets":{"dtype":"I64","shape":[4],"data_offsets":[64,96]},"model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes":{"dtype":"I64","shape":[4],"data_offsets":[96,128]}})",
        {{&rows[0][0], 64}, {offs, 32}, {vocab, 32}});

    qwen4::NgramTable table;
    table.add_fitq_file(f1); // register shard_1 before shard_0 to verify ordering
    table.add_fitq_file(f0);
    table.open_fitq(1, 3, 2, 16, 9);
    require(table.is_bf16 && table.row_words == 4 && table.bits_k == 0 && !table.head_bias.ptr && table.total_rows == 16,
            "engram metadata");

    // Fixed expected row IDs (h0..1: 2-gram, h2..3: 3-gram; h1 straddles shard_0[5..7] & shard_1[8]).
    const uint32_t toks[6] = {2, 4, 9, 0, 6, 3};
    static constexpr int want_rows[6][4] = {
        {0, 6, 11, 13}, {2, 7, 10, 14}, {0, 6, 12, 15},
        {2, 8,  9, 14}, {1, 7, 10, 15}, {2, 6, 10, 15},
    };
    std::vector<int64_t> hist_full = {9, 9}, hist_chunk = {9, 9};
    std::vector<uint16_t> full(6 * 16), chunk(6 * 16);
    table.hash_and_gather_seq(toks, 6, hist_full, full.data());
    table.hash_and_gather_seq(toks, 2, hist_chunk, chunk.data());
    table.hash_and_gather_seq(toks + 2, 1, hist_chunk, chunk.data() + 2 * 16);
    table.hash_and_gather_seq(toks + 3, 3, hist_chunk, chunk.data() + 3 * 16);
    require(chunk == full && hist_full == std::vector<int64_t>({6, 3}) && hist_chunk == hist_full,
            "engram chunked/EOS history mismatch");

    DevBuf d_bf16, d_fp16;
    d_bf16.upload(full);
    d_fp16.alloc(full.size() * sizeof(__half));
    qwen4::launch_ple_bf16_to_fp16(nullptr, d_bf16.as<uint16_t>(), d_fp16.as<__half>(), full.size());
    auto fp16_out = d_fp16.download<__half>(full.size());
    for (int t = 0; t < 6; ++t) {
        for (int h = 0; h < 4; ++h) {
            const int r = want_rows[t][h];
            const size_t base = static_cast<size_t>(t * 16 + h * 4);
            require(std::memcmp(&full[base], rows[r], 8) == 0, "engram BF16 row mismatch");
            for (int d = 0; d < 4; ++d)
                require(to_f32(fp16_out[base + d]) == row_f32(r, d), "engram BF16->FP16 mismatch");
        }
    }
    std::printf("PASS bf16_engram_table (sharded mmap + cross-shard head + EOS/chunked + BF16->FP16)\n");
}

struct ScopedModel {
    uint64_t handle = 0;
    ~ScopedModel() { if (handle) perfuse_cuda_destroy(handle); }
};

// Builds a minimal 1-layer full-attention Qwen4 FITQ model with either resident
// int8row embeddings or bit-equivalent exact FP16 embeddings.
uint64_t build_tiny_fitq_qwen4(bool int8row_embed, bool mtp) {
    constexpr int64_t V = 256, H = 512, HC = 4, HC_H = HC * H, RANK = 64;
    constexpr int64_t NH = 4, NKV = 2, D = 128, E = 4, MOE_I = 128, SH_I = 128;

    PerfuseCudaModelConfig mcfg{};
    mcfg.vocab_size = V;
    mcfg.hidden_size = H;
    mcfg.intermediate_size = H;
    mcfg.num_hidden_layers = 1;
    mcfg.num_attention_heads = NH;
    mcfg.num_key_value_heads = NKV;
    mcfg.head_dim = D;
    mcfg.max_seq_len = 256;
    mcfg.rope_theta = 1000000.0f;
    mcfg.rms_norm_eps = 1e-6f;

    PerfuseCudaQwen4Config qcfg{};
    qcfg.layer_is_full_mask = 1ULL;
    qcfg.hc_count = HC;
    qcfg.hc_lowrank = RANK;
    qcfg.linear_conv_kernel_dim = 4;
    qcfg.linear_num_key_heads = 2;
    qcfg.linear_num_value_heads = 2;
    qcfg.linear_key_head_dim = 128;
    qcfg.linear_value_head_dim = 128;
    qcfg.num_experts = E;
    qcfg.num_experts_per_tok = 2;
    qcfg.moe_intermediate_size = MOE_I;
    qcfg.shared_expert_intermediate_size = SH_I;
    qcfg.rotary_dim = 64;
    qcfg.indexer_n_heads = 4;
    qcfg.indexer_kv_heads = 1;
    qcfg.indexer_head_dim = 128;
    qcfg.indexer_budget = 1280;
    qcfg.indexer_compress_ratio = 4;
    qcfg.ple_layer_idx = -1;
    qcfg.output_gate_sigmoid = 1;
    qcfg.mrope_t = 12;
    qcfg.mrope_h = 10;
    qcfg.mrope_w = 10;

    uint64_t h = 0;
    require_api(perfuse_cuda_create(&mcfg, &h), "fitq e2e create");
    require_api(perfuse_cuda_configure_qwen4(h, &qcfg, nullptr, 0), "fitq e2e qwen4");
    require_api(perfuse_cuda_configure_fitq(h), "fitq e2e fitq");
    if (mtp) {
        require_api(perfuse_cuda_configure_qwen4_mtp_policy(h, 0, 256, 0, 0), "fitq e2e mtp");
    } else {
        PerfuseCudaDFlash2Config df{};
        df.hidden_size = H;
        df.intermediate_size = H;
        df.num_hidden_layers = 1;
        df.vocab_size = V;
        df.num_attention_heads = NH;
        df.num_key_value_heads = NKV;
        df.head_dim = D;
        df.sliding_window = 64;
        df.block_size = 4;
        df.mask_token_id = 7;
        df.conv_kernel_size = 2;
        df.conv_group_size = 16;
        df.selector_rank = 32;
        df.selector_top_k = 8;
        df.num_target_layers = 1;
        df.target_layer_ids[0] = 0;
        df.rope_theta = 1000000.0f;
        df.rms_norm_eps = 1e-6f;
        df.output_multiplier = 1.0f;
        require_api(perfuse_cuda_configure_dflash2(h, &df, 0, 256, 0), "fitq e2e dflash2");
    }

    uint32_t seed = 0x7001u;
    auto load_raw = [&](const std::string& name, uint32_t dtype,
                        std::initializer_list<int64_t> sh, const void* ptr, size_t bytes) {
        require_api(perfuse_cuda_load_weight(
            h, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
            dtype, sh.begin(), sh.size(), reinterpret_cast<const uint8_t*>(ptr), bytes),
            "load " + name);
    };
    auto load_f16 = [&](const std::string& name, std::initializer_list<int64_t> sh,
                        float lo = -0.15f, float span = 0.30f) {
        size_t n = 1;
        for (int64_t d : sh) n *= static_cast<size_t>(d);
        auto v = gen_half(splitmix32(seed), n, lo, span);
        load_raw(name, 1u, sh, v.data(), v.size() * sizeof(__half));
    };
    auto load_sign = [&](const std::string& name, int64_t dim) {
        auto v = gen_u32(splitmix32(seed), static_cast<size_t>((dim + 31) / 32));
        load_raw(name, 9u, {static_cast<int64_t>(v.size())}, v.data(), v.size() * sizeof(uint32_t));
    };
    auto load_fitq_mat = [&](const std::string& key, const std::string& sign,
                             int64_t in_d, int64_t out_d, uint32_t words, uint32_t rot_out, float unit) {
        require_api(perfuse_cuda_fitq_matrix(
            h, reinterpret_cast<const uint8_t*>(key.data()), key.size(),
            reinterpret_cast<const uint8_t*>(sign.data()), sign.size(),
            static_cast<uint32_t>(in_d), static_cast<uint32_t>(out_d),
            words, 128u, rot_out, unit), "reg " + key);
        auto st = gen_u32(splitmix32(seed), static_cast<size_t>((in_d / 16) * (out_d / 16) * words));
        load_raw(key + ".streams", 9u, {in_d / 16, out_d / 16, static_cast<int64_t>(words)},
                 st.data(), st.size() * sizeof(uint32_t));
        auto sc = gen_scales(splitmix32(seed), static_cast<size_t>(out_d), 0.02f, 0.08f);
        load_raw(key + ".s_row", 2u, {out_d}, sc.data(), sc.size() * sizeof(float));
        if (rot_out > 1u) load_sign(key + ".out_signs", out_d);
    };
    auto load_hc = [&](const std::string& pfx, bool with_inject) {
        load_f16(pfx + ".hc_norm.weight", {HC_H}, -0.05f, 0.10f);
        load_f16(pfx + ".input_mix_weight_down.weight", {RANK, HC_H});
        load_f16(pfx + ".input_mix_weight_up.weight", {HC_H, RANK});
        if (with_inject) load_f16(pfx + ".block_inject_weight.weight", {HC, HC_H});
    };
    auto load_full_layer = [&](const std::string& p) {
        load_hc(p + "attn_hyper_connection", true);
        load_hc(p + "mlp_hyper_connection", true);
        load_f16(p + "self_attn.q_norm.weight", {D}, -0.05f, 0.10f);
        load_f16(p + "self_attn.k_norm.weight", {D}, -0.05f, 0.10f);
        load_fitq_mat(p + "self_attn.q_proj.weight", "S.H.signs", H, NH * 2 * D, 32u, 128u, 0.12019884f);
        load_fitq_mat(p + "self_attn.k_proj.weight", "S.H.signs", H, NKV * D, 32u, 128u, 0.12019884f);
        load_fitq_mat(p + "self_attn.v_proj.weight", "S.H.signs", H, NKV * D, 32u, 128u, 0.12019884f);
        load_fitq_mat(p + "self_attn.o_proj.weight", "S.H.signs", NH * D, H, 32u, 128u, 0.12019884f);
        load_f16(p + "mlp.gate.weight", {E, H});
        load_f16(p + "mlp.shared_expert_gate.weight", {1, H});
        load_fitq_mat(p + "mlp.shared_expert.gate_proj.weight", "S.H.signs", H, SH_I, 32u, 128u, 0.12019884f);
        load_fitq_mat(p + "mlp.shared_expert.up_proj.weight", "S.H.signs", H, SH_I, 32u, 128u, 0.12019884f);
        load_fitq_mat(p + "mlp.shared_expert.down_proj.weight", "S.I.signs", SH_I, H, 32u, 128u, 0.12019884f);
        for (int64_t e = 0; e < E; ++e) {
            std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            load_fitq_mat(ep + "gate_up", "S.H.signs", H, 2 * MOE_I, 16u, 128u, 0.12524486f);
            load_fitq_mat(ep + "down", "S.I.signs", MOE_I, H, 16u, 128u, 0.12524486f);
        }
    };

    // Identical underlying int8row embedding table for both variants.
    auto emb_q = gen_u8(0x6101u, static_cast<size_t>(V * H));
    auto emb_sc = gen_half(0x6102u, static_cast<size_t>(V), 0.01f, 0.05f);
    if (int8row_embed) {
        load_raw("model.embed_tokens.weight.q", 5u, {V, H}, emb_q.data(), emb_q.size());
        load_raw("model.embed_tokens.weight.scales", 1u, {V}, emb_sc.data(), emb_sc.size() * sizeof(__half));
    } else {
        const auto emb_f16 = reference_int8row(emb_q, emb_sc, H);
        load_raw("model.embed_tokens.weight", 1u, {V, H}, emb_f16.data(), emb_f16.size() * sizeof(__half));
    }

    load_sign("S.H.signs", H);
    load_sign("S.I.signs", MOE_I);
    load_fitq_mat("lm_head.weight", "S.H.signs", H, V, 40u, 1u, 0.03301749f);
    load_hc("model.hyper_connection_mixer", false);
    load_full_layer("model.layers.0.");

    if (mtp) {
        load_f16("mtp.pre_fc_norm_hidden.weight", {HC_H}, -0.05f, 0.10f);
        load_f16("mtp.pre_fc_norm_embedding.weight", {H}, -0.05f, 0.10f);
        load_f16("mtp.fc_hidden.weight", {H, H});
        load_fitq_mat("mtp.fc_embedding.weight", "S.H.signs", H, H, 48u, 128u, 0.03549775f);
        load_full_layer("mtp.layers.0.");
        load_hc("mtp.hyper_connection_mixer", false);
    } else {
        auto load_df = [&](const std::string& name, std::initializer_list<int64_t> sh,
                           float lo = -0.15f, float span = 0.30f) {
            size_t n = 1;
            for (int64_t d : sh) n *= static_cast<size_t>(d);
            std::vector<uint16_t> buf(n);
            uint32_t s = splitmix32(seed);
            for (auto& bits : buf) bits = bf16_to_bits(__float2bfloat16(gen_value(s, lo, span)));
            require_api(perfuse_cuda_load_dflash2_weight(
                h, reinterpret_cast<const uint8_t*>(name.data()), name.size(),
                0u, sh.begin(), sh.size(),
                reinterpret_cast<const uint8_t*>(buf.data()), buf.size() * sizeof(uint16_t)),
                "load df " + name);
        };
        load_df("model.fc.weight", {H, H});
        load_df("model.hidden_norm.weight", {H}, 0.9f, 0.2f);
        load_df("model.norm.weight", {H}, 0.9f, 0.2f);
        load_df("candidate_selector.hidden_projection.weight", {32, H});
        load_df("candidate_selector.predecessor_codebook", {V, 32});
        load_df("candidate_selector.successor_codebook", {V, 32});
        const std::string p = "model.layers.0.";
        load_df(p + "input_layernorm.weight", {H}, 0.9f, 0.2f);
        load_df(p + "post_attention_layernorm.weight", {H}, 0.9f, 0.2f);
        load_df(p + "attention_conv.base_kernel", {2, 2, H});
        load_df(p + "attention_conv.kernel_projection.weight", {128, H});
        load_df(p + "mlp_conv.base_kernel", {2, 2, H});
        load_df(p + "mlp_conv.kernel_projection.weight", {128, H});
        load_df(p + "self_attn.q_proj.weight", {NH * D, H});
        load_df(p + "self_attn.k_proj.weight", {NKV * D, H});
        load_df(p + "self_attn.v_proj.weight", {NKV * D, H});
        load_df(p + "self_attn.o_proj.weight", {H, NH * D});
        load_df(p + "self_attn.q_norm.weight", {D}, 0.9f, 0.2f);
        load_df(p + "self_attn.k_norm.weight", {D}, 0.9f, 0.2f);
        load_df(p + "mlp.gate_proj.weight", {H, H});
        load_df(p + "mlp.up_proj.weight", {H, H});
        load_df(p + "mlp.down_proj.weight", {H, H});
    }

    require_api(perfuse_cuda_finalize(h, 8, 16), "fitq e2e finalize");
    require_api(perfuse_cuda_qwen4_test_configure_hidden_export(h, 1ULL), "fitq e2e hidden export");
    return h;
}

void test_qwen4_int8row_embedding_e2e() {
    constexpr size_t kRowElems = 4u * 512u;
    const PerfuseCudaSamplingParams greedy{0.0f, 1.0f, 0u, 0u, 0.0f, 0.0f, 1.0f};
    const int32_t blocks[2] = {0, 1};

    auto read_hidden = [](uint64_t h, size_t expected_rows) {
        std::vector<uint16_t> buf(expected_rows * kRowElems, 0x7e00u);
        uint32_t rows = 0;
        require_api(perfuse_cuda_qwen4_test_copy_exported_hidden(h, 0u, buf.data(), buf.size(), &rows),
                    "copy_exported_hidden");
        require(rows == expected_rows, "unexpected exported hidden row count");
        for (uint16_t bits : buf)
            require((bits & 0x7c00u) != 0x7c00u, "non-finite exported hidden value");
        return buf;
    };

    const uint32_t mtp_prompt[] = {1, 42, 128, 255}, df_prompt[] = {3, 77, 144, 250};
    for (bool mtp : {true, false}) {
        const std::string name = mtp ? "MTP " : "DFlash2 ";
        ScopedModel q{build_tiny_fitq_qwen4(true, mtp)};
        ScopedModel f{build_tiny_fitq_qwen4(false, mtp)};
        const uint64_t id = 1;
        const uint32_t positions[] = {0, 1, 2, 3, 4};
        const int32_t slots[] = {0, 1, 2, 3, 4};
        uint32_t pos = 0;
        auto step = [&](const uint32_t* input, uint32_t rows, const std::string& tag) {
            const uint32_t starts[] = {0, rows}, ctx = pos + rows, sample = rows - 1;
            auto run = [&](uint64_t handle) {
                uint32_t token = UINT32_MAX;
                require_api(perfuse_cuda_execute_step(
                    handle, input, rows, positions + pos, rows, slots + pos, rows, starts, 2, &ctx, 1,
                    &id, 1, blocks, 2, 2, &sample, 1, &id, 1, &greedy, 1, &token, 1), tag);
                return token;
            };
            const auto token = run(q.handle);
            require(run(f.handle) == token && token < 256, tag + " token mismatch");
            require(read_hidden(q.handle, rows) == read_hidden(f.handle, rows), tag + " hidden bit mismatch");
            pos = ctx;
            return token;
        };
        uint32_t anchor = step(mtp ? mtp_prompt : df_prompt, 4, name + "prefill");
        if (mtp) anchor = step(&anchor, 1, name + "decode");

        for (int round = 0; round < 2; ++round) {
            const PerfuseCudaSpecSeq seq{id, anchor, pos, pos, 3, PERFUSE_CUDA_SPEC_PROPOSER_AUTO, 0, 2, 0, greedy};
            auto run = [&](uint64_t handle) {
                uint32_t slot, count = 0, suffix = UINT32_MAX;
                std::vector<uint32_t> tokens(4, UINT32_MAX);
                captures = launches = 0;
                require_api(perfuse_cuda_submit_speculative_round(handle, &seq, 1, blocks, 2, nullptr, 0, &slot),
                            name + "submit");
                require_api(perfuse_cuda_collect_speculative_round(handle, slot, tokens.data(), 4, &count, 1,
                            mtp ? nullptr : &suffix, mtp ? 0 : 1), name + "collect");
                require(launches >= 2 && (round == 0 ? captures >= 2 : captures == 0),
                        name + "expected draft and verify graph " + (round ? "replay" : "capture"));
                require(count >= 1 && count <= tokens.size(), name + "invalid round count");
                tokens.resize(count);
                for (auto token : tokens) require(token < 256, name + "invalid round token");
                if (!mtp) require(suffix == 0, name + "unexpected suffix");
                return tokens;
            };
            const auto tokens = run(q.handle);
            require(tokens == run(f.handle), name + "round tokens or count mismatch");
            require(read_hidden(q.handle, 4) == read_hidden(f.handle, 4), name + "verify hidden bit mismatch");
            pos += tokens.size();
            anchor = tokens.back();
        }
    }

    // Fast-fail validation: ambiguous exact + int8row, and missing scales.
    for (bool ambiguous : {true, false}) {
        PerfuseCudaModelConfig mcfg{};
        mcfg.vocab_size = 16; mcfg.hidden_size = 128; mcfg.intermediate_size = 128;
        mcfg.num_hidden_layers = 1; mcfg.num_attention_heads = 1; mcfg.num_key_value_heads = 1;
        mcfg.head_dim = 128; mcfg.max_seq_len = 64; mcfg.rope_theta = 1000000.0f; mcfg.rms_norm_eps = 1e-6f;
        PerfuseCudaQwen4Config qcfg{};
        qcfg.layer_is_full_mask = 1ULL; qcfg.hc_count = 4; qcfg.hc_lowrank = 64;
        qcfg.linear_conv_kernel_dim = 4; qcfg.linear_num_key_heads = 1; qcfg.linear_num_value_heads = 1;
        qcfg.linear_key_head_dim = 128; qcfg.linear_value_head_dim = 128;
        qcfg.num_experts = 1; qcfg.num_experts_per_tok = 1;
        qcfg.moe_intermediate_size = 128; qcfg.shared_expert_intermediate_size = 128;
        qcfg.rotary_dim = 64; qcfg.ple_layer_idx = -1; qcfg.mrope_t = 12; qcfg.mrope_h = 10; qcfg.mrope_w = 10;
        ScopedModel m{};
        require_api(perfuse_cuda_create(&mcfg, &m.handle), "bad emb create");
        require_api(perfuse_cuda_configure_qwen4(m.handle, &qcfg, nullptr, 0), "bad emb qwen4");
        require_api(perfuse_cuda_configure_fitq(m.handle), "bad emb fitq");
        int64_t sh2[2] = {16, 128};
        std::vector<uint8_t> q(16 * 128, 128u);
        const char* qk = "model.embed_tokens.weight.q";
        require_api(perfuse_cuda_load_weight(m.handle, reinterpret_cast<const uint8_t*>(qk), std::strlen(qk),
                                             5u, sh2, 2, q.data(), q.size()), "bad emb load q");
        if (ambiguous) {
            std::vector<uint16_t> ex(16 * 128, 0u);
            const char* ek = "model.embed_tokens.weight";
            require_api(perfuse_cuda_load_weight(m.handle, reinterpret_cast<const uint8_t*>(ek), std::strlen(ek),
                                                 1u, sh2, 2, reinterpret_cast<const uint8_t*>(ex.data()), ex.size() * 2),
                        "bad emb load exact");
        }
        require(perfuse_cuda_finalize(m.handle, 4, 16) != 0,
                ambiguous ? "ambiguous embed must fail" : "missing embed scales must fail");
        const auto error = perfuse_test::last_api_error();
        require(error.find(ambiguous ? "ambiguous exact and FITQ weight" : "model.embed_tokens.weight.scales") != std::string::npos,
                "unexpected embedding validation error: " + error);
    }

    std::printf("PASS qwen4_int8row_embedding_e2e (prefill/decode + MTP + DFlash2 bit-exact + fast-fail)\n");
}

} // namespace

int main() {
    try {
        test_codec_all_codes();
        test_project_and_routed();
        test_dense_paths();
        test_routed_fusion(false);
        test_routed_fusion(true);
        test_routed_fusion(false, true);
        test_fitq_mtp_subset_head_kernels();
        test_materialize_and_embedding();
        test_wide_materialize();
        test_bf16_engram_table();
        test_qwen4_int8row_embedding_e2e();
        std::printf("ALL FITQ TESTS PASSED\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
