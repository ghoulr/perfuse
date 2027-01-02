// hipcc -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM -x hip -std=c++17 -O3 --offload-arch=gfx1151 -Ipkg/backend_cuda/csrc tests/test_cuda_glm5_mla.cu -o test_mla
#include "cuda_test_common.cuh"
#include "sparse_index.cuh"
#include <cmath>
#include <cstdio>
#include <numeric>

namespace {
using namespace perfuse_test;
using DeviceBuf = DevBuf;
struct Linear { int in, out; };

#include "glm5_mla.cuh"

// Substitute cyclic feature selection for the external EXL3 and dense GEMMs.
// The real MLA code still handles all normalizations, projections, caches and attention.
__global__ void gather(const __half* x, __half* y, int in, int out, int offset) {
    for (int i = threadIdx.x; i < out; i += blockDim.x)
        y[blockIdx.x * out + i] = x[blockIdx.x * in + offset + i % in];
}

struct State {
    struct { glm5::MlaScratch mla_scratch; } glm;
    struct { int max_seq_len = 524288; } cfg;
    cudaStream_t stream = nullptr;
    glm5::Mla layer;

    Linear load_linear(int in, std::initializer_list<std::pair<std::string, int>> parts) {
        return {in, parts.begin()->second};
    }

    DeviceBuf take_weight(const std::string& key, std::initializer_list<int64_t> shape, int dtype) {
        size_t n = std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
        DeviceBuf b;
        if (dtype == 0) b.upload(std::vector<__nv_bfloat16>(n, __float2bfloat16(1.f)));
        else if (dtype == 2) {
            std::vector<float> ape(n);
            for (size_t i = 0; i < n; ++i) ape[i] = float(i / 128) * .25f;
            b.upload(ape);
        } else if (key.find("kv_b_proj") != std::string::npos) {
            std::vector<__half> kv(n, __float2half(0.f));
            for (int h = 0; h < 64; ++h) {
                for (int d = 0; d < 256; ++d) {
                    kv[(512 * h + d) * 512 + (d * 3 + h) % 512] = __float2half(1.f);
                    kv[(512 * h + 256 + d) * 512 + (d * 5 + h + 1) % 512] = __float2half(-1.f);
                }
            }
            b.upload(kv);
        } else b.upload(std::vector<__half>(n, __float2half(key.find("bias") == std::string::npos ? 1.f : .25f)));
        return b;
    }

    void glm_linear(Linear& l, const __half* x, __half* y, int rows) {
        gather<<<rows, 256, 0, stream>>>(x, y, l.in, l.out, l.out == 512 ? 1536 : 0);
    }
    void glm_dense(const __half* w, const __half* x, __half* y, int rows, int in, int out) {
        int offset = w == layer.idx_k.ptr ? 2048 : w == layer.gate.ptr ? 2176 : 2304;
        gather<<<rows, 256, 0, stream>>>(x, y, in, out, offset);
    }
};

float rounded(float x) { return __half2float(__float2half(x)); }

std::vector<float> normalize(const __half* x, int n, bool center = false) {
    std::vector<float> v(n);
    for (int i = 0; i < n; ++i) v[i] = __half2float(x[i]);
    double mean = center ? std::accumulate(v.begin(), v.end(), 0.) / n : 0.;
    double var = 0;
    for (float a : v) var += (a - mean) * (a - mean);
    double inv = 1. / std::sqrt(var / n + (center ? 1e-6 : 1e-5));
    for (float& a : v) a = rounded((a - mean) * inv + (center ? .25 : 0.));
    return v;
}

std::vector<float> pool(const __half* x) {
    std::vector<float> num(128), den(128);
    for (int j = 0; j < 4; ++j, x += 4096) {
        auto k = normalize(x + 2048, 128, true);
        for (int d = 0; d < 128; ++d) {
            float w = std::exp(__half2float(x[2176 + d]) + j * .25f);
            num[d] += w * k[d];
            den[d] += w;
        }
    }
    for (int d = 0; d < 128; ++d) num[d] = rounded(num[d] / den[d]);
    return num;
}

// Independent causal selection and expanded K/V attention, before output projection.
void check_row(const __half* x, int n, const __half* y,
               std::initializer_list<int> heads = {0, 5, 15}) {
    const __half* last = x + (n - 1) * 4096;
    auto q = normalize(last, 1536);
    std::vector<std::pair<double, int>> scores;
    for (int i = 0; i < n / 4; ++i) {
        double s = 0;
        if (n / 4 > 512) {
            auto key = pool(x + i * 4 * 4096);
            for (int h = 0; h < 32; ++h) {
                double dot = std::inner_product(key.begin(), key.end(), q.begin() + (h * 128) % 1536, 0.);
                s += std::max(dot, 0.) * __half2float(last[2304 + h]);
            }
        }
        scores.emplace_back(-s, i);
    }
    std::sort(scores.begin(), scores.end());
    std::vector<std::vector<float>> kv;
    for (int i = 0; i < n; ++i) {
        if (i / 4 >= 512 && i < n / 4 * 4) continue;
        int t = i < n / 4 * 4 ? 4 * scores[i / 4].second + i % 4 : i;
        kv.push_back(normalize(x + 4096 * t + 1536, 512));
    }
    float error = 0;
    for (int h : heads) {
        std::vector<double> logits;
        for (auto& latent : kv) {
            double s = 0;
            for (int d = 0; d < 256; ++d) s += q[(h * 256 + d) % 1536] * latent[(d * 3 + h) % 512];
            logits.push_back(s / 16.);
        }
        double m = *std::max_element(logits.begin(), logits.end()), den = 0;
        for (double& v : logits) den += v = std::exp(v - m);
        for (int d = 0; d < 256; ++d) {
            double v = 0;
            for (size_t j = 0; j < kv.size(); ++j)
                v -= logits[j] / den * kv[j][(d * 5 + h + 1) % 512];
            float delta = std::abs(__half2float(y[h * 256 + d]) - v);
            require(delta < .002f, "expanded MLA mismatch at length " + std::to_string(n));
            error = std::max(error, delta);
        }
    }
    std::printf("length %d, max absolute error %.7g\n", n, error);
}

// Seed a sparse prefix to exercise 32-bit pool addresses without a 512K prefill.
void check_long_context(State& s, DeviceBuf& input, DeviceBuf& out) {
    auto& cache = s.layer.slots[1];
    int pos = s.cfg.max_seq_len - 4;
    cache.ensure(0, pos, s.cfg.max_seq_len, s.stream);
    check_cuda(cudaMemsetAsync(cache.kv.ptr, 0, cache.kv.bytes, s.stream), "clear latents");
    check_cuda(cudaMemsetAsync(cache.pools.ptr, 0, cache.pools.bytes, s.stream), "clear pools");
    std::vector<__half> key(128, __float2half(1.f)), value(512, __float2half(2.f));
    check_cuda(cudaMemcpyAsync(cache.pools.as<__half>() + (pos / 4 - 1) * 128, key.data(),
        128 * 2, cudaMemcpyHostToDevice, s.stream), "last complete pool");
    check_cuda(cudaMemcpyAsync(cache.kv.as<__half>() + (pos - 4) * 512, value.data(),
        512 * 2, cudaMemcpyHostToDevice, s.stream), "last complete latent");
    std::vector<__half> row(4096, __float2half(1.f));
    input.upload(row, s.stream);
    s.layer.forward(s, input.as<__half>(), out.as<__half>(), 1, 1, pos);
    for (auto v : out.download<__half>(4096, s.stream))
        require(__half2float(v) == -2.f, "high pool ID was lost");
    std::puts("512K sparse addressing passed");
}

// Exercise the 11 target MLA layers and NextN at the default shared limit.
void check_cache_growth(cudaStream_t stream) {
    glm5::mla::Cache caches[12];
    constexpr int limit = 262144, batch = 2048;
    for (int pos = 0; pos < limit; pos += batch) {
        int growing = 0;
        for (int i = 0; i < 12; ++i) {
            auto& c = caches[i];
            size_t old = c.kv.bytes;
            c.ensure(pos, batch, limit, stream, i);
            if (old != c.kv.bytes) ++growing;
            if (!pos) {
                check_cuda(cudaMemsetAsync(c.kv.ptr, i + 1, 1024, stream), "seed MLA prefix");
                check_cuda(cudaMemsetAsync(c.pools.ptr, i + 1, 256, stream), "seed index prefix");
            }
        }
        if (pos >= 65536) require(growing <= 1, "concurrent long-context MLA reallocations");
        check_cuda(cudaStreamSynchronize(stream), "finish prefill batch");
    }
    for (int i = 0; i < 12; ++i) {
        auto& c = caches[i];
        require(c.kv.bytes == size_t(limit) * glm5::mla::latent * 2, "MLA cache capacity");
        require(c.kv.download<uint8_t>(1024, stream) == std::vector<uint8_t>(1024, i + 1), "lost MLA prefix during growth");
        require(c.pools.download<uint8_t>(256, stream) == std::vector<uint8_t>(256, i + 1), "lost index prefix during growth");
        require(c.release(stream), "release grown MLA cache");
    }
    std::puts("256K staggered MLA cache growth passed");
}

template<bool NextN>
std::vector<__half> check_pages(State& s, DeviceBuf& input, DeviceBuf& out,
                                const std::vector<__half>& first, const std::vector<__half>& crossing) {
    struct Layout {
        std::vector<std::pair<DeviceBuf*, size_t>> planes;
        void add(DeviceBuf& buf, size_t bytes) { planes.emplace_back(&buf, bytes); }
    } layout;
    constexpr int blocks = 277, page = 16;
    const int split = first.size() / 4096, count = split + crossing.size() / 4096;
    auto& layer = s.layer;
    layer.init_pages(layout, blocks);
    require(layout.planes.size() == 2 && layout.planes[0].second == 16384 &&
            layout.planes[1].second == 1024, "MLA page layout");
    constexpr size_t recent_bytes = glm5::Mla::recent_bytes;
    require(layer.paged_recent.bytes == 4 * recent_bytes, "MLA checkpoint slots");
    std::vector<int32_t> ids(blocks);
    for (int i = 0; i < blocks; ++i) ids[i] = (97 * i + 11) % blocks;
    DeviceBuf table;
    table.upload(ids, s.stream);
    auto forward = [&](int slot, int pos, int rows, int src) {
        bool kv_only = NextN && rows > 1;
        layer.forward<NextN>(s, input.as<__half>() + src * 4096, out.as<__half>(), rows, slot, pos,
                             kv_only, table.as<int32_t>());
        if (kv_only) return std::vector<__half>{};
        return out.download<__half>(rows * 4096, s.stream);
    };
    auto prefix = forward(2, 0, split, 0);
    if (!NextN) require(prefix == first, "paged dense MLA mismatch");

    // Fork after 2047 rows. NextN's last pair already ends at the page boundary,
    // so the new token must leave the entire previous page unchanged.
    const int tail = (split + NextN) / page;
    if (!NextN) for (auto [buf, bytes] : layout.planes) {
        auto* base = buf->template as<uint8_t>();
        check_cuda(cudaMemcpyAsync(base + ids.back() * bytes, base + ids[tail] * bytes, bytes,
                                   cudaMemcpyDeviceToDevice, s.stream), "fork MLA page");
    }
    auto* recent = layer.paged_recent.as<uint8_t>();
    check_cuda(cudaMemcpyAsync(recent + recent_bytes, recent + 2 * recent_bytes, recent_bytes,
                               cudaMemcpyDeviceToDevice, s.stream), "restore MLA index tail");
    forward(2, split, 1, 0);
    std::swap(ids[tail], ids.back());
    table.upload(ids, s.stream);
    if (NextN) {
        forward(1, split, 3, 0); // Rejected drafts must be overwritten.
        auto dense = forward(1, split, 1, split);
        layer.forward(s, input.as<__half>() + split * 4096, out.as<__half>(), 1, 3, split);
        require(dense == out.download<__half>(4096, s.stream), "NextN page-boundary rewind mismatch");
    }
    auto suffix = forward(1, split, count - split, split);
    if (!NextN) require(suffix == crossing, "restored sparse MLA mismatch");
    const auto& cache = layer.slots[3];
    auto history = layer.paged_recent.download<uint8_t>(2 * recent_bytes, s.stream);
    auto expected_history = cache.recent.download<uint8_t>(recent_bytes, s.stream);
    require(!std::memcmp(history.data() + recent_bytes, expected_history.data(), recent_bytes),
            "restored MLA index history mismatch");
    auto compare = [&](DeviceBuf& buf, const DeviceBuf& ref, int rows, int width, int per_page) {
        auto data = buf.download<uint16_t>(buf.bytes / 2, s.stream);
        auto expected = ref.download<uint16_t>(rows * width, s.stream);
        for (int i = 0; i < rows; ++i) {
            int row = ids[(i + NextN) / per_page] * per_page + (i + NextN) % per_page;
            require(!std::memcmp(&data[row * width], &expected[i * width], width * 2), "MLA page content");
        }
    };
    compare(layer.paged_kv, cache.kv, count, 512, page);
    compare(layer.paged_pools, cache.pools, count / 4, 128, page / 4);
    return forward(1, count, 1, 0);
}

void run() {
    State s;
    s.layer.load(s, "model.layers.3.");
    check_cuda(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking), "create stream");
    constexpr int count = 2127;
    std::mt19937 rng(23);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<__half> x(count * 4096);
    for (auto& v : x) v = __float2half(dist(rng));
    DeviceBuf input, out;
    input.upload(x, s.stream);
    out.alloc(x.size() * 2);
    auto forward = [&](int slot, int pos, int rows) {
        s.layer.forward(s, input.as<__half>() + 4096 * pos, out.as<__half>(), rows, slot, pos);
        return out.download<__half>(rows * 4096, s.stream);
    };
    auto first = forward(3, 0, 2047);
    for (int n : {1, 13, 256, 257, 2047}) check_row(x.data(), n, first.data() + (n - 1) * 4096);
    auto crossing = forward(3, 2047, count - 2047);
    for (int n : {2051, 2052, count}) check_row(x.data(), n, crossing.data() + (n - 2048) * 4096);
    // The mock output projection exposes only the first 16 heads. Check every other
    // head tile before projection, including the incomplete group after sparse selection.
    constexpr int width = glm5::mla::heads * glm5::mla::dim;
    std::vector<__half> projected(width);
    check_cuda(cudaMemcpy(projected.data(), s.glm.mla_scratch.q + (count - 2048) * width,
                          width * sizeof(__half), cudaMemcpyDeviceToHost), "read MLA head tiles");
    check_row(x.data(), count, projected.data(), {16, 31, 32, 47, 48, 63});
    auto paged = check_pages<false>(s, input, out, first, crossing);
    require(check_pages<true>(s, input, out, first, crossing) == paged, "NextN sparse MLA mismatch");
    s.layer.forward(s, input.as<__half>(), out.as<__half>(), 1, 3, count);
    require(paged == out.download<__half>(4096, s.stream), "paged MLA decode mismatch");
    std::puts("MLA shuffled pages, partial-page fork, NextN and sparse decode passed");
    auto short_prefill = forward(0, 0, 9);
    check_row(x.data(), 9, short_prefill.data() + 8 * 4096);
    auto short_decode = forward(0, 9, 8);
    check_row(x.data(), 17, short_decode.data() + 7 * 4096);
    forward(0, 0, 6);
    for (int i = 2050 * 4096; i < count * 4096; ++i) x[i] = __float2half(dist(rng));
    input.upload(x, s.stream);
    forward(3, 2050, 3);
    auto decode = forward(3, 2053, 1);
    check_row(x.data(), 2054, decode.data());
    auto expected = pool(x.data() + 2048 * 4096);
    auto pools = s.layer.slots[3].pools.download<__half>(513 * 128, s.stream);
    for (int i = 0; i < 128; ++i)
        require(std::abs(expected[i] - __half2float(pools[512 * 128 + i])) < .002f, "stale pool tail");
    auto ref = forward(0, 0, 2054);
    for (int d = 0; d < 4096; ++d)
        require(std::abs(__half2float(decode[d]) - __half2float(ref[2053 * 4096 + d])) < .0005f,
                "speculative rewind did not match fresh prefill");
    auto& cache = s.layer.slots[3];
    require(cache.release(s.stream) && !cache.kv.bytes && !cache.pools.bytes, "release long MLA slot");
    auto fresh = forward(3, 0, 4);
    check_row(x.data(), 4, fresh.data() + 3 * 4096);
    check_long_context(s, input, out);
    check_cache_growth(s.stream);
    check_cuda(cudaStreamDestroy(s.stream), "destroy stream");
}
} // namespace

int main() {
    run();
    std::puts("GLM MLA passed");
}
