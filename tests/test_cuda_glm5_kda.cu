// hipcc -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM -x hip -std=c++17 -O3 --offload-arch=gfx1151 -Ipkg/backend_cuda/csrc tests/test_cuda_glm5_kda.cu -o build/test_cuda_glm5_kda
// Optionally pass the first GLM-5.3 EXL3 shard for real gates, conv, norm and decay parameters.
#include "cuda_safetensors.cuh"
#include <cmath>
#include <cstdio>

namespace {
using namespace perfuse_test;
using DeviceBuf = DevBuf;
struct Linear {};
__device__ float warp_reduce_sum(float x) {
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(0xffffffffu, x, i);
    return x;
}
#include "glm5_kda.cuh"

using namespace glm5::kda;
constexpr int T = glm5::KdaScratch::chunk + 3;

// Supply QKV and capture all heads before the output projection.
struct Fixture {
    cudaStream_t stream;
    struct { glm5::KdaScratch kda_scratch; } glm;
    glm5::Kda kda;
    DevBuf input, result, raw, snapshots;
    int start = 0;
    std::vector<__half> forget, gate, beta;

    void copy(__half* dst, const __half* src, int count) {
        check_cuda(cudaMemcpyAsync(dst, src, count * sizeof(__half), cudaMemcpyDeviceToDevice, stream), "copy");
    }
    void glm_linear(Linear& layer, const __half* x, __half* dst, int n) {
        if (&layer == &kda.qkv_proj) {
            start = (x - input.as<__half>()) / H;
            copy(dst, raw.as<__half>() + start * C, n * C);
        } else {
            copy(result.as<__half>() + start * W, x, n * W);
        }
    }
    void glm_dense(const __half* w, const __half* x, __half* dst, int n, int inputs, int outputs) {
        // Reference for grouped KDA gates: five separate projections, one row at a time.
        for (int i = 0; i < n; ++i) {
            if (inputs == H)
                glm5::dense_gemv<1, H><<<outputs, 256, 0, stream>>>(w, x + i * H, dst + i * outputs, outputs);
            else
                glm5::dense_gemv<1, D><<<W / 4, 128, 0, stream>>>(w, x + i * D, dst + i * W, W);
        }
        check_cuda(cudaGetLastError(), "separate KDA projection");
        if (start == 0 && outputs != D) {
            auto& ref = outputs == N ? beta : w == kda.f_b.ptr ? forget : gate;
            ref.resize(12 * outputs);
            check_cuda(cudaMemcpyAsync(ref.data(), dst, ref.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream),
                       "read scalar reference gates");
        }
    }
    void run(int offset, int n, int slot, bool reset = false) {
        check_cuda(cudaMemsetAsync(result.as<__half>() + offset * W, 0xff, n * W * sizeof(__half), stream),
                   "poison KDA output");
        kda.forward(*this, input.as<__half>() + offset * H, result.as<__half>() + offset * H,
                    n, slot, reset ? 0 : offset);
    }
    void same_slot(const void* a, const void* b) {
        std::vector<uint8_t> x(kda.slot_bytes), y(kda.slot_bytes);
        check_cuda(cudaMemcpyAsync(x.data(), a, x.size(), cudaMemcpyDeviceToHost, stream), "read state");
        check_cuda(cudaMemcpyAsync(y.data(), b, y.size(), cudaMemcpyDeviceToHost, stream), "read reference");
        check_cuda(cudaStreamSynchronize(stream), "compare states");
        require(x == y, "different recurrent state or convolution history");
    }
};

std::mt19937 rng(485);
template<class A>
std::vector<A> values(int n) {
    std::vector<A> x(n);
    for (auto& a : x) a = A(std::uniform_real_distribution<float>(-1, 1)(rng));
    return x;
}

template<class A>
void load(std::ifstream& f, uint64_t base, const std::vector<SafetensorEntry>& entries,
          const std::string& key, std::vector<A>& x) {
    for (const auto& e : entries) {
        if (e.name != "model.language_model.layers.0.self_attn." + key) continue;
        require(e.off_end - e.off_begin == x.size() * sizeof(A), "size of " + key);
        f.seekg(base + e.off_begin);
        f.read(reinterpret_cast<char*>(x.data()), e.off_end - e.off_begin);
        require(f.good(), "read " + key);
        return;
    }
    throw std::runtime_error("missing " + key);
}

float logistic(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void test(const char* shard) {
    Fixture f;
    check_cuda(cudaStreamCreateWithFlags(&f.stream, cudaStreamNonBlocking), "create stream");
    auto raw = values<__half>(T * C);
    auto bias = values<float>(W), rate = values<float>(N);
    auto conv_w = values<__nv_bfloat16>(4 * C), norm = values<__nv_bfloat16>(D);
    uint64_t base = 0;
    std::vector<SafetensorEntry> entries;
    std::ifstream file;
    if (shard) {
        entries = parse_safetensors_header(shard, base);
        file.open(shard, std::ios::binary);
        load(file, base, entries, "conv1d.weight", conv_w);
        load(file, base, entries, "o_norm.weight", norm);
        load(file, base, entries, "dt_bias", bias);
        load(file, base, entries, "A_log", rate);
    }
    auto& kda = f.kda;
    kda.slots.ensure(4 * kda.slot_bytes);
    f.snapshots.alloc(3 * kda.slot_bytes);
    f.glm.kda_scratch.allocate();
    f.input.upload(values<__half>(T * H), f.stream);
    f.result.alloc(T * W * sizeof(__half));
    f.raw.upload(raw, f.stream);
    kda.conv_w.upload(conv_w, f.stream);
    kda.norm.upload(norm, f.stream);
    kda.dt_bias.upload(bias, f.stream);
    kda.a_log.upload(rate, f.stream);
    auto weights = [&](DevBuf& buf, const char* key, int inputs, int outputs) {
        std::vector<__half> w(inputs * outputs);
        if (shard) {
            load(file, base, entries, key, w);
        } else {
            const float bound = 1.f / std::sqrt(float(inputs));
            for (auto& v : w) v = __float2half(std::uniform_real_distribution<float>(-bound, bound)(rng));
        }
        buf.upload(w, f.stream);
    };
    weights(kda.b_proj, "b_proj.weight", H, N);
    weights(kda.f_a, "f_a_proj.weight", H, D);
    weights(kda.g_a, "g_a_proj.weight", H, D);
    weights(kda.f_b, "f_b_proj.weight", D, W);
    weights(kda.g_b, "g_b_proj.weight", D, W);

    // Keep the reference entirely on the ungrouped path.
    f.run(0, T - 6, 0);
    f.run(T - 6, 6, 0);
    auto actual = f.result.download<__half>(T * W, f.stream);
    require(std::all_of(actual.begin(), actual.end(), [](__half v) { return std::isfinite(float(v)); }),
            "non-finite KDA output");
    float max_error = 0, max_ref = 0;
    for (int h = 0; h < N; ++h) {
        float s[D][D] = {};
        for (int t = 0; t < 12; ++t) {
            const int off = t * W + h * D;
            auto filtered = [&](int c) {
                float z = 0;
                for (int j = 0; j < 4; ++j)
                    if (t + j >= 3) z += float(raw[(t + j - 3) * C + c]) * float(conv_w[c * 4 + j]);
                return float(__float2half(z * logistic(z)));
            };
            float q[D], k[D], v[D], qq = 1e-6f, kk = 1e-6f;
            for (int i = 0; i < D; ++i) {
                q[i] = filtered(h * D + i);
                k[i] = filtered(W + h * D + i);
                v[i] = filtered(2 * W + h * D + i);
                qq += q[i] * q[i];
                kk += k[i] * k[i];
                float g = float(f.forget[off + i]) + bias[h * D + i];
                float decay = std::exp(-5 * logistic(std::exp(rate[h]) * g));
                for (float& a : s[i]) a *= decay;
            }
            float y[D] = {}, sum = 0;
            for (int j = 0; j < D; ++j) {
                float dot = 0;
                for (int i = 0; i < D; ++i) dot += s[i][j] * k[i] / std::sqrt(kk);
                float delta = (v[j] - dot) * logistic(float(f.beta[t * N + h]));
                for (int i = 0; i < D; ++i) {
                    s[i][j] += k[i] / std::sqrt(kk) * delta;
                    y[j] += s[i][j] * q[i] / std::sqrt(D * qq);
                }
                sum += y[j] * y[j];
            }
            for (int j = 0; j < D; ++j) {
                float ref = y[j] / std::sqrt(sum / D + 1e-5f) * float(norm[j]) * logistic(float(f.gate[off + j]));
                float err = std::abs(ref - float(actual[off + j]));
                require(err < 0.002f * (1 + std::abs(ref)), "KDA differs from scalar recurrence");
                max_error = std::max(max_error, err);
                max_ref = std::max(max_ref, std::abs(ref));
            }
        }
    }

    // Cross the internal tile boundary, interleave slots and save every intermediate state.
    f.run(0, T - 4, 3);
    f.run(0, T - 4, 1);
    kda.snapshots = f.snapshots.as<uint8_t>();
    f.run(T - 4, 4, 3);
    kda.snapshots = nullptr;
    auto verified = f.result.download<__half>(T * W, f.stream);
    require(std::memcmp(actual.data(), verified.data(), T * W * sizeof(__half)) == 0, "verification outputs");
    for (int i = 0; i < 4; ++i) {
        f.run(T - 4 + i, 1, 1);
        if (i < 3) f.same_slot(kda.slot_data(1), f.snapshots.as<uint8_t>() + i * kda.slot_bytes);
    }
    f.same_slot(kda.slot_data(0), kda.slot_data(1));
    f.same_slot(kda.slot_data(0), kda.slot_data(3));
    auto split = f.result.download<__half>(T * W, f.stream);
    require(std::memcmp(actual.data(), split.data(), T * W * sizeof(__half)) == 0, "split outputs");
    f.run(0, T, 2);
    f.same_slot(kda.slot_data(0), kda.slot_data(2));
    auto chunked = f.result.download<__half>(T * W, f.stream);
    require(std::memcmp(actual.data(), chunked.data(), T * W * sizeof(__half)) == 0, "three-row tail outputs");
    f.run(0, T - 4, 2);
    f.run(T - 4, 2, 2);
    f.run(T - 2, 2, 2);
    f.same_slot(kda.slot_data(0), kda.slot_data(2));
    auto pairs = f.result.download<__half>(T * W, f.stream);
    require(std::memcmp(actual.data(), pairs.data(), T * W * sizeof(__half)) == 0, "two-row outputs");
    f.run(T - 1, 1, 3, true);
    f.run(T - 1, 1, 2, true);
    f.same_slot(kda.slot_data(3), kda.slot_data(2));
    check_cuda(cudaStreamDestroy(f.stream), "destroy stream");
    std::printf("KDA passed, peak reference %g, max absolute error %g\n", max_ref, max_error);
}
} // namespace

int main(int argc, char** argv) {
    test(argc > 1 ? argv[1] : nullptr);
}
