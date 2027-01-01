// Standalone, using a local GLM-5.3-Flash-EXL3-2.5bpw snapshot.
// hipcc -x hip -std=c++17 -O3 --offload-arch=gfx1151 -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM
//   -Ipkg/backend_cuda/csrc tests/test_cuda_glm5_moe.cu -lhipblaslt -o build/test_cuda_glm5_moe
#include "perfuse_cuda_ops.cu"
#include "cuda_safetensors.cuh"
#include <filesystem>

namespace {
#include "glm5_moe.cuh"

using namespace glm5::moe;
using perfuse_test::require;

template<class T>
std::vector<T> read_gpu(const T* data, size_t n) {
    std::vector<T> result(n);
    check_cuda(cudaMemcpy(result.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "read test output");
    return result;
}

struct TestState {
    struct { glm5::FfnScratch ffn_scratch; } glm;
    cudaStream_t stream = nullptr;
    exl3::Workspace scratch;
    std::unordered_map<std::string, LoadedWeight> weights;

    TestState(const char* dir) {
        for (const auto& file : std::filesystem::directory_iterator(dir)) {
            if (file.path().extension() != ".safetensors") continue;
            uint64_t base;
            std::ifstream in(file.path(), std::ios::binary);
            for (const auto& info : perfuse_test::parse_safetensors_header(file.path(), base)) {
                if (info.name.rfind("model.language_model.layers.3.mlp.", 0) &&
                    info.name.rfind("model.language_model.layers.0.mlp.", 0)) continue;
                if (info.dtype == "I32") continue;
                auto& w = weights[info.name];
                w.shape = info.shape;
                w.dtype = info.dtype == "F16" ? 1 : info.dtype == "F32" ? 2 : 6;
                std::vector<char> bytes(info.off_end - info.off_begin);
                in.seekg(base + info.off_begin);
                in.read(bytes.data(), bytes.size());
                require(in.good(), info.name);
                w.buf.ensure(bytes.size());
                check_cuda(cudaMemcpy(w.buf.ptr, bytes.data(), bytes.size(), cudaMemcpyHostToDevice), "load test weight");
            }
        }
        scratch.ensure(stream, 128 * DenseI, 128 * DenseI);
    }

    DeviceBuf take_weight(const std::string& name, std::vector<int64_t> shape, int dtype) {
        auto& w = weights.at(name);
        require(w.dtype == dtype && w.shape == shape, name);
        return std::move(w.buf);
    }

    Linear load_linear(int inputs, std::initializer_list<Projection> parts) {
        const auto& name = parts.begin()->name;
        Linear w;
        w.inputs = inputs;
        w.outputs = parts.begin()->outputs;
        auto& m = w.quantized.emplace_back();
        m.codebook = 2;
        m.outputs = w.outputs;
        m.rate2 = name.find(".experts.") == std::string::npos ? 10 : 5;
        m.trellis = take_weight(name + ".trellis", {inputs / 16, w.outputs / 16, 8 * m.rate2}, 6);
        m.suh = take_weight(name + ".suh", {inputs}, 1);
        m.svh = take_weight(name + ".svh", {w.outputs}, 1);
        return w;
    }

    void glm_linear(Linear& w, const __half* x, __half* y, int rows) {
        exl3::project(stream, w.quantized.front(), rows, w.inputs, w.outputs, x, y, scratch, false);
    }
};

// Use independent scalar routing and the generic EXL3 decoder for each selected expert.
std::vector<float> reference(TestState& st, const glm5::Ffn& f, const __half* x) {
    DeviceBuf tmp;
    tmp.ensure(DenseI * sizeof(float));
    auto project = [&](const exl3::Matrix& w, const __half* src, int inputs) {
        exl3::project(st.stream, w, 1, inputs, w.outputs, src, tmp.as<float>(), st.scratch, false);
        return read_gpu(tmp.as<float>(), w.outputs);
    };
    auto mlp = [&](const exl3::Matrix& gate, const exl3::Matrix& up, const exl3::Matrix& down) {
        auto g = project(gate, x, H);
        auto u = project(up, x, H);
        std::vector<__half> act(g.size());
        for (size_t i = 0; i < g.size(); ++i) {
            const float v = std::min(g[i], 10.f);
            act[i] = __float2half(v / (1 + std::exp(-v)) * std::clamp(u[i], -10.f, 10.f));
        }
        DeviceBuf input;
        input.ensure(act.size() * sizeof(__half));
        check_cuda(cudaMemcpy(input.ptr, act.data(), input.bytes, cudaMemcpyHostToDevice), "upload reference activation");
        return project(down, input.as<__half>(), gate.outputs);
    };
    auto y = mlp(f.gate.quantized[0], f.up.quantized[0], f.down.quantized[0]);
    if (!f.router.ptr) return y;

    const auto router = read_gpu(f.router.as<__half>(), E * H);
    const auto bias = read_gpu(f.bias.as<float>(), E);
    const auto src = read_gpu(x, H);
    float scores[E];
    int order[E];
    for (int e = 0; e < E; ++e) {
        double logit = 0;
        for (int i = 0; i < H; ++i) logit += float(src[i]) * float(router[e * H + i]);
        scores[e] = 1 / (1 + std::exp(-logit));
        order[e] = e;
    }
    std::stable_sort(order, order + E, [&](int a, int b) { return scores[a] + bias[a] > scores[b] + bias[b]; });
    float sum = 0;
    for (int k = 0; k < K; ++k) sum += scores[order[k]];
    for (int k = 0; k < K; ++k) {
        const int e = order[k];
        auto out = mlp(f.routed_gate.matrices[e], f.routed_up.matrices[e], f.routed_down.matrices[e]);
        for (int j = 0; j < H; ++j) y[j] += out[j] * scores[e] / sum * 2.5f;
    }
    return y;
}

#if defined(__HIP_PLATFORM_AMD__)
__global__ void init_prefill(__half* x) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2half(float(int((i * 2654435761u) >> 20) - 2048) / 2048.f);
}

// Compare every routed output against the original grouped WMMA implementation.
void verify_prefill(TestState& st, const glm5::Ffn& f) {
    auto& ws = st.glm.ffn_scratch;
    ws.ensure(Chunk);
    const int count = Chunk * K;
    auto& groups = ws.groups;
    std::vector<int> ids(count);
    std::mt19937 rng(5);
    for (auto& id : ids) id = rng() % E;
    check_cuda(cudaMemcpy(ws.ids.ptr, ids.data(), count * sizeof(int), cudaMemcpyHostToDevice), "upload ids");
    qwen4::launch_moe_buckets(st.stream, groups, ws.ids.as<int>(), count, 0, E);
    auto* x = ws.input.as<__half>();
    auto* y = ws.projected.as<float>();
    init_prefill<<<count * H / 256, 256, 0, st.stream>>>(x);
    auto measure = [&](auto project) {
        project();
        check_cuda(cudaStreamSynchronize(st.stream), "warm up prefill");
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) project();
        check_cuda(cudaStreamSynchronize(st.stream), "time prefill");
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 5;
    };
    auto compare = [&](const qwen4::ExpertPtrTable& table, int inputs, int outputs) {
        double old_ms = measure([&] {
            qwen4::launch_moe_grouped_down_slice(st.stream, x, groups, table, y,
                qwen4::moe_grouped_max_tiles(count, E), inputs, outputs, 0, outputs);
        });
        auto ref = read_gpu(y, count * outputs);
        check_cuda(cudaMemsetAsync(y, 0, count * outputs * sizeof(float), st.stream), "clear prefill output");
        double new_ms = measure([&] { launch_prefill(st.stream, x, groups, table, y, count, inputs, outputs); });
        auto got = read_gpu(y, count * outputs);
        double err = 0, norm = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            const float diff = ref[i] - got[i];
            err += diff * diff;
            norm += ref[i] * ref[i];
        }
        const double rel = std::sqrt(err / norm);
        std::printf("prefill rows=%d %d->%d old_ms=%.3f new_ms=%.3f speedup=%.3f relative_l2=%.6g\n",
                    Chunk, inputs, outputs, old_ms, new_ms, old_ms / new_ms, rel);
        require(rel < 0.0001, "grouped prefill mismatch");
    };
    compare(f.routed_gate.table, H, I);
    compare(f.routed_down.table, I, H);
}
#endif

void verify(TestState& st, int layer) {
    glm5::Ffn f;
    f.load(st, "model.language_model.layers." + std::to_string(layer) + ".", layer);
#if defined(__HIP_PLATFORM_AMD__)
    if (layer == 3) verify_prefill(st, f);
#endif
    std::mt19937 rng(53);
    std::normal_distribution<float> normal;
    const int max_rows = layer == 3 ? 289 : 65;
    std::vector<__half> input(max_rows * H);
    for (int i = 0; i < max_rows * H; ++i) input[i] = __float2half(normal(rng) * (i < H ? 8.f : 1.f));
    // Exercise a multi-tile expert and routing to other experts in the same chunk.
    for (int t = 2; t < max_rows; t += 2) std::copy_n(input.begin(), H, input.begin() + t * H);
    DeviceBuf x, y;
    x.ensure(input.size() * sizeof(__half));
    y.ensure(x.bytes);
    check_cuda(cudaMemcpy(x.ptr, input.data(), x.bytes, cudaMemcpyHostToDevice), "upload input");
    auto first = reference(st, f, x.as<__half>());
    auto second = reference(st, f, x.as<__half>() + H);
    for (int rows : {1, 2, 9, 65, 289}) {
        if (rows > max_rows) continue;
        f.forward(st, x.as<__half>(), y.as<__half>(), rows, 0, 0);
        auto output = read_gpu(y.as<__half>(), rows * H);
        if (rows == 1) {
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 32; ++i) f.forward(st, x.as<__half>(), y.as<__half>(), rows, 0, i);
            check_cuda(cudaStreamSynchronize(st.stream), "time FFN");
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::printf("layer=%d decode_us=%.2f\n", layer,
                        std::chrono::duration<double, std::micro>(elapsed).count() / 32);
        }
        for (int t : {0, 1, 64, 288}) {
            if (t >= rows) continue;
            auto& ref = t == 1 ? second : first;
            double err = 0, norm = 0;
            for (int i = 0; i < H; ++i) {
                float diff = ref[i] - float(output[t * H + i]);
                err += diff * diff;
                norm += ref[i] * ref[i];
            }
            const double rel = std::sqrt(err / norm);
            std::printf("layer=%d rows=%d token=%d relative_l2=%.6g\n", layer, rows, t, rel);
            require(rel < 0.003, "GLM5 FFN output mismatch");
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    require(argc == 2, "expected snapshot path");
    TestState st(argv[1]);
    verify(st, 0);
    verify(st, 3);
}
