// hipcc -std=c++17 -O3 --offload-arch=gfx1151 -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM -Ipkg/backend_cuda/csrc -x hip tests/test_cuda_glm5_hc.cu -o test_cuda_glm5_hc
// flock /tmp/perfuse-gpu.lock ./test_cuda_glm5_hc /path/to/GLM-5.3-Flash-EXL3-2.5bpw

#include "cuda_safetensors.cuh"
#include <cmath>
#include <cstdio>
#include <numeric>

namespace {
using namespace perfuse_test;

struct DeviceBuf : DevBuf {
    DeviceBuf() = default;
    DeviceBuf(DeviceBuf&& other) noexcept { *this = std::move(other); }
    DeviceBuf& operator=(DeviceBuf&& other) {
        std::swap(ptr, other.ptr);
        std::swap(bytes, other.bytes);
        return *this;
    }
    void ensure(size_t n) { if (n > bytes) alloc(n); }
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(0xffffffff, v, i);
    return v;
}

#include "glm5_hc.cuh"

struct State {
    struct { glm5::HcScratch hc_scratch; } glm;
    cudaStream_t stream;
    std::string path;
    uint64_t start;
    std::vector<SafetensorEntry> entries;

    void open(const std::string& file) {
        path = file;
        entries = parse_safetensors_header(path, start);
    }

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> shape, uint32_t dtype) {
        for (const auto& e : entries) {
            if (e.name != "model.language_model." + key.substr(6)) continue;
            require(e.shape == std::vector<int64_t>(shape), key + " shape");
            require(e.dtype == (dtype == 0 ? "BF16" : "F32"), key + " dtype");
            std::ifstream f(path, std::ios::binary);
            f.seekg(start + e.off_begin);
            std::vector<char> data(e.off_end - e.off_begin);
            f.read(data.data(), data.size());
            require(f.good(), key + " read");
            DeviceBuf b;
            b.alloc(data.size());
            check_cuda(cudaMemcpy(b.ptr, data.data(), data.size(), cudaMemcpyHostToDevice), "weight");
            return b;
        }
        throw std::runtime_error("missing weight " + key);
    }
};

constexpr int D = 4096;

void check_norm(const double* src, const __nv_bfloat16* weight, const __half* got) {
    const double sq = std::inner_product(src, src + D, src, 0.);
    const double inv = 1. / std::sqrt(sq / D + 1e-5);
    for (int d = 0; d < D; ++d) {
        const double ref = src[d] * inv * __bfloat162float(weight[d]);
        require(std::abs(__half2float(got[d]) - ref) <= 5e-6 + 5e-4 * std::abs(ref), "RMSNorm");
    }
}

void check_hc(State& st, glm5::Hc& hc, int rows) {
    const auto fn = hc.fn.download<float>(24 * 4 * D);
    const auto base = hc.base.download<float>(24);
    const auto scale = hc.scale.download<float>(3);
    const auto norm = hc.norm.download<__nv_bfloat16>(D);
    std::mt19937 rng(42);
    std::normal_distribution<float> rand;
    std::vector<float> src(rows * 4 * D);
    std::vector<__half> y(rows * D);
    for (int i = 0; i < rows * 4 * D; ++i) src[i] = rand(rng) * (i < 4 * D ? 1.f : 0.001f);
    for (auto& v : y) v = __float2half(rand(rng));
    DevBuf streams, in, out;
    streams.upload(src, st.stream);
    in.alloc(rows * D * sizeof(__half));
    out.upload(y, st.stream);
    hc.pre(st, streams.as<float>(), in.as<__half>(), rows);
    hc.post(st, streams.as<float>(), out.as<__half>(), rows);
    check_cuda(cudaGetLastError(), "mHC");
    const auto x = in.download<__half>(rows * D, st.stream);
    const auto updated = streams.download<float>(rows * 4 * D, st.stream);
    double max_error = 0;
    for (int r = 0; r < rows; ++r) {
        const float* s = src.data() + r * 4 * D;
        double flat[4 * D], z[24], collapsed[D] = {};
        const double inv = 1. / std::sqrt(std::inner_product(s, s + 4 * D, s, 0.) / (4 * D) + 1e-5);
        for (int i = 0; i < 4 * D; ++i) flat[i] = s[i] * inv;
        for (int i = 0; i < 24; ++i) {
            const double dot = std::inner_product(flat, flat + 4 * D, fn.data() + i * 4 * D, 0.);
            z[i] = dot * scale[std::min(i / 4, 2)] + base[i];
        }
        double comb[4][4];
        for (int i = 0; i < 4; ++i) {
            for (int d = 0; d < D; ++d)
                collapsed[d] += s[i * D + d] * (1. / (1. + std::exp(-z[i])) + 1e-6);
            for (int j = 0; j < 4; ++j) comb[i][j] = std::exp(z[8 + i * 4 + j]);
        }
        check_norm(collapsed, norm.data(), x.data() + r * D);
        for (int pass = 0; pass < 20; ++pass) {
            for (auto& row : comb) {
                const double sum = std::accumulate(row, row + 4, pass ? 1e-6 : 0.);
                for (double& v : row) v = v / sum + (pass ? 0. : 1e-6);
            }
            for (int j = 0; j < 4; ++j) {
                double sum = 1e-6;
                for (auto& row : comb) sum += row[j];
                for (auto& row : comb) row[j] /= sum;
            }
        }
        for (int j = 0; j < 4; ++j) {
            for (int d = 0; d < D; ++d) {
                double ref = 2. * __half2float(y[r * D + d]) / (1. + std::exp(-z[4 + j]));
                for (int i = 0; i < 4; ++i) ref += comb[i][j] * s[i * D + d];
                const double error = std::abs(updated[(r * 4 + j) * D + d] - ref);
                require(error < 1e-5, "residual mixing");
                max_error = std::max(max_error, error);
            }
        }
    }
    std::printf("rows=%d max residual error %.3g\n", rows, max_error);
}

void check_head(State& st, glm5::HcHead& head) {
    std::vector<float> src(4 * D);
    double mean[D] = {};
    for (int i = 0; i < 4 * D; ++i) {
        src[i] = std::sin(i * .02) * .001;
        mean[i % D] += src[i] * .25;
    }
    DevBuf streams, x;
    streams.upload(src, st.stream);
    x.alloc(D * sizeof(__half));
    head.forward(st, streams.as<float>(), x.as<__half>(), 1);
    check_cuda(cudaGetLastError(), "mHC head");
    check_norm(mean, head.norm.download<__nv_bfloat16>(D).data(), x.download<__half>(D, st.stream).data());
}
} // namespace

int main(int argc, char** argv) {
    require(argc == 2, "expected GLM-5.3-Flash-EXL3-2.5bpw directory");
    const std::string path = argv[1];
    State st;
    check_cuda(cudaStreamCreateWithFlags(&st.stream, cudaStreamNonBlocking), "create stream");
    st.open(path + "/model-00007-of-00015.safetensors");
    for (bool ffn : {false, true}) {
        glm5::Hc hc;
        hc.load(st, "model.layers.22.", ffn);
        for (int rows : {1, 2, 7, 64}) check_hc(st, hc, rows);
    }
    st.open(path + "/model-00015-of-00015.safetensors");
    glm5::HcHead head;
    head.load(st);
    check_head(st, head);
    check_cuda(cudaStreamDestroy(st.stream), "destroy stream");
    std::puts("GLM-5 mHC passed");
}
