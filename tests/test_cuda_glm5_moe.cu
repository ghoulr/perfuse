// Standalone, using a local GLM-5.3-Flash-EXL3-2.5bpw snapshot.
// hipcc -x hip -std=c++17 -O3 --offload-arch=gfx1151 -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM
//   -Ipkg/backend_cuda/csrc tests/test_cuda_glm5_moe.cu -lhipblaslt -o build/test_cuda_glm5_moe
#include "perfuse_cuda_ops.cu"
#include "cuda_safetensors.cuh"
#include <filesystem>

namespace {
using namespace glm5::moe;
using perfuse_test::require;

template<class T>
std::vector<T> read_gpu(const T* data, size_t n) {
    std::vector<T> result(n);
    check_cuda(cudaMemcpy(result.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "read test output");
    return result;
}

template<class T>
double relative_l2(const std::vector<float>& ref, const T* got) {
    double err = 0, norm = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float diff = ref[i] - float(got[i]);
        err += diff * diff;
        norm += ref[i] * ref[i];
    }
    return std::sqrt(err / norm);
}

struct TestState {
    struct { glm5::FfnScratch ffn_scratch; } glm;
    cudaStream_t stream = nullptr;
    exl3::Workspace exl_scratch;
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
        exl_scratch.ensure(stream, exl3::chunk_rows * H, exl3::chunk_rows * H);
    }

    DeviceBuf take_weight(const std::string& name, std::vector<int64_t> shape, uint32_t dtype) {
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
        exl3::project(stream, w.quantized.front(), rows, w.inputs, w.outputs, x, y, exl_scratch, false);
    }
};

// Use independent scalar routing and the generic EXL3 decoder for each selected expert.
std::vector<float> reference(TestState& st, const glm5::Ffn& f, const __half* x) {
    DeviceBuf tmp;
    tmp.ensure(DenseI * sizeof(float));
    auto project = [&](const exl3::Matrix& w, const __half* src, int inputs) {
        exl3::project(st.stream, w, 1, inputs, w.outputs, src, tmp.as<float>(), st.exl_scratch, false);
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
void verify_router(const glm5::Ffn& f) {
    std::mt19937 rng(53);
    std::normal_distribution<float> normal;
    std::vector<__half> data(Chunk * H);
    for (auto& v : data) v = __float2half(normal(rng));
    perfuse_test::DevBuf x, ref, got;
    x.upload(data);
    for (int rows : {1, 8, 9, 10, 11, 12, 287, 288, 512, 2047, 2048, Chunk - 1, Chunk}) {
        // Guard the final partial tile against extra stores.
        const int count = (rows + 3) * E;
        ref.alloc(count * sizeof(float));
        got.alloc(count * sizeof(float));
        check_cuda(cudaMemset(ref.ptr, 0xff, ref.bytes), "clear reference");
        check_cuda(cudaMemset(got.ptr, 0xff, got.bytes), "clear result");
        auto kernel = rows == 1 ? qwen4::moe_router_logits_kernel<1> : qwen4::moe_router_logits_kernel<8>;
        kernel<<<dim3(E, (rows + 7) / 8), 128>>>(x.as<__half>(), f.router.as<__half>(), ref.as<float>(), rows, H, E);
        check_cuda(cudaGetLastError(), "reference router");
        launch_router(nullptr, x.as<__half>(), f.router.as<__half>(), got.as<float>(), rows);
        check_cuda(cudaGetLastError(), "GLM5 router");
        perfuse_test::require(ref.download<uint32_t>(count) == got.download<uint32_t>(count),
                              "router logits differ at rows=" + std::to_string(rows));
    }
}

// Compute each output independently from the cyclic bitstream. Preserve both
// K halves, the two dot products per lane and the four-lane reduction tree.
template<int Inputs, int Outputs>
__global__ void reference_decode(const __half* x, const int* ids, const uint32_t* const* trellis,
                          const __half* const* scales, float* output) {
    using Pair = _Float16 __attribute__((ext_vector_type(2)));
    const int m = blockIdx.y, e = ids[m], lane = threadIdx.x;
    const int col = blockIdx.x * 128 + lane * 4;
    float v[4];
    for (int j = 0; j < 4; ++j) {
        const int c = col + j;
        float halves[2];
        for (int split = 0; split < 2; ++split) {
            float sum[4] = {};
            for (int l = 0; l < 4; ++l) {
                const int start = ((c & 7) * 4 + l) * 20 + ((c & 8) ? 10 : 0);
                for (int k = split * Inputs / 2; k < (split + 1) * Inputs / 2; k += 16) {
                    const auto* tile = trellis[e] + (k / 16 * (Outputs / 16) + c / 16) * 20;
                    for (int i = 0; i < 2; ++i) {
                        const int end = start + (i + 1) * 5;
                        const int word = (end - 1) / 32;
                        const auto window = __funnelshift_r(tile[word], tile[(word + 19) % 20], -end & 31);
                        const auto bits = qwen4::moe_decode_pair_mul1_amd(window, 3);
                        const auto a = *reinterpret_cast<const Pair*>(x + m * Inputs + k + i * 8 + l * 2);
                        sum[l] = __builtin_amdgcn_fdot2(a, __builtin_bit_cast(Pair, bits), sum[l], false);
                    }
                }
            }
            halves[split] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
        }
        v[j] = halves[0] + halves[1];
    }
    exl3::had128(v, lane);
    for (int j = 0; j < 4; ++j)
        output[m * Outputs + col + j] = v[j] * __half2float(scales[e][col + j]);
}

using perfuse_test::DevBuf;

void verify_decode(const glm5::Ffn& f, int rows) {
    const auto& gate = f.routed_gate.table;
    const auto& up = f.routed_up.table;
    const auto& down = f.routed_down.table;
    const int count = rows * K;
    std::mt19937 rng(53 + rows);
    std::vector<__half> src(rows * H);
    for (auto& a : src) a = __float2half(std::normal_distribution<float>()(rng));
    std::vector<int> routes(count);
    // Mixed fan-out, permuted slots and a shared expert at slot 31 for four rows.
    for (int i = 0; i < count; ++i) {
        const int row = i / K, k = (i + 4 * row) % K;
        routes[i] = row <= k % 4 ? E - 1 - k : i;
    }

    DevBuf input, indices, tmp, actual, expected;
    input.upload(src);
    indices.upload(routes);
    tmp.alloc(2 * count * H * sizeof(__half));
    actual.alloc(count * H * sizeof(float));
    expected.alloc(actual.bytes);
    auto* x = input.as<__half>();
    auto* ids = indices.as<int>();
    auto* rotated = tmp.as<__half>();
    auto* y = actual.as<float>();
    auto* ref = expected.as<float>();
    auto compare = [&](const char* stage) {
        const auto a = actual.download<float>(count * H);
        const auto b = expected.download<float>(count * H);
        require(!std::memcmp(a.data(), b.data(), actual.bytes), stage);
    };

    rotate_decode<<<dim3(H / 128, count, 2), 32>>>(
        x, ids, gate.suh.as<const __half*>(), up.suh.as<const __half*>(), rotated);
    launch_decode<H, I>(nullptr, count, rotated, ids, gate, y, &up);
    for (const auto* w : {&gate, &up}) {
        rotate<false><<<dim3(H / 128, count), 32>>>(x, nullptr, nullptr, ids, nullptr,
            w->suh.as<const __half*>(), rotated);
        reference_decode<H, I><<<dim3(I / 128, count), 32>>>(rotated, ids, w->trellis.as<const uint32_t*>(),
            w->svh.as<const __half*>(), ref + (w == &up ? count * I : 0));
    }
    compare("gate/up decode mismatch");

    rotate<true><<<dim3(I / 128, count), 32>>>(x, y, y + count * I, ids, nullptr,
        down.suh.as<const __half*>(), rotated);
    launch_decode<I, H>(nullptr, count, rotated, ids, down, y);
    reference_decode<I, H><<<dim3(H / 128, count), 32>>>(
        rotated, ids, down.trellis.as<const uint32_t*>(), down.svh.as<const __half*>(), ref);
    compare("down decode mismatch");
    std::printf("rows=%d gate/up/down bitwise match\n", rows);
}

__global__ void init_prefill(__half* x) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __float2half(float(int((i * 2654435761u) >> 20) - 2048) / 2048.f);
}

// Compare every routed output against the original grouped WMMA implementation.
void verify_prefill(TestState& st, const glm5::Ffn& f, int rows) {
    auto& ws = st.glm.ffn_scratch;
    ws.ensure(rows);
    const int count = rows * K;
    auto& groups = ws.groups;
    std::vector<int> ids(count);
    std::mt19937 rng(5);
    for (auto& id : ids) id = rng() % E;
    // Include a full tile and a partial second tile in the short projection path.
    if (rows < E) std::fill_n(ids.begin(), 49, 0);
    check_cuda(cudaMemcpy(ws.ids.ptr, ids.data(), count * sizeof(int), cudaMemcpyHostToDevice), "upload ids");
    qwen4::launch_moe_buckets(st.stream, groups, ws.ids.as<int>(), count, 0, E);
    auto* x = ws.input.as<__half>();
    init_prefill<<<count * H / 256, 256, 0, st.stream>>>(x);
    auto compare = [&](const qwen4::ExpertPtrTable& table, int inputs, int outputs, float* y) {
        qwen4::launch_moe_grouped_down_slice(st.stream, x, groups, table, y,
            qwen4::moe_grouped_max_tiles(count, E), inputs, outputs, 0, outputs);
        auto ref = read_gpu(y, count * outputs);
        check_cuda(cudaMemsetAsync(y, 0xff, count * outputs * sizeof(float), st.stream), "poison prefill output");
        if (rows >= E) {
            launch_prefill(st.stream, x, groups, table, y, count, inputs, outputs);
        } else {
            short_prefill<<<dim3(outputs / 128, qwen4::moe_grouped_max_tiles(count, E)), 256, 0, st.stream>>>(
                x, groups.sorted_m.as<int>(), groups.tile_expert.as<int>(), groups.tile_start.as<int>(),
                groups.tile_count.as<int>(), groups.num_tiles.as<int>(), table.trellis.as<const uint32_t*>(),
                table.svh.as<const __half*>(), y, inputs, outputs);
            check_cuda(cudaGetLastError(), "short prefill projection");
        }
        auto got = read_gpu(y, count * outputs);
        if (rows < E)
            require(!std::memcmp(ref.data(), got.data(), ref.size() * sizeof(float)), "short prefill mismatch");
        const double rel = relative_l2(ref, got.data());
        std::printf("prefill rows=%d %d->%d relative_l2=%.6g\n", rows, inputs, outputs, rel);
        require(rel < 0.0001, "grouped prefill mismatch");
    };
    auto* gate = ws.projected.as<float>();
    auto* up = gate + count * I;
    compare(f.routed_down.table, I, H, gate);
    compare(f.routed_gate.table, H, I, gate);
    compare(f.routed_up.table, H, I, up);

    if (rows < E) return;

    // Compare the entire fused Down input with the separate FP32 projection and rotation.
    DeviceBuf fused;
    fused.ensure(count * I * sizeof(__half));
    const auto* scales = f.routed_down.table.suh.as<const __half*>();
    launch_prefill<true>(st.stream, x, groups, f.routed_up.table, gate, count, H, I, scales, fused.as<__half>());
    rotate<true><<<dim3(I / 128, count), 32, 0, st.stream>>>(
        nullptr, gate, up, ws.ids.as<int>(), groups.sorted_m.as<int>(), scales, x);
    check_cuda(cudaGetLastError(), "rotate reference Down input");
    auto ref = read_gpu(x, count * I);
    auto got = read_gpu(fused.as<__half>(), count * I);
    require(std::memcmp(ref.data(), got.data(), fused.bytes) == 0, "fused Down input mismatch");
}
#endif

void verify(TestState& st, int layer) {
    glm5::Ffn f;
    f.load(st, "model.language_model.layers." + std::to_string(layer) + ".", layer);
#if defined(__HIP_PLATFORM_AMD__)
    if (layer == 3) {
        verify_router(f);
        for (int rows = 1; rows <= DecodeRows; ++rows) verify_decode(f, rows);
        for (int rows : {9, 32, 79, 128, 287, 288, 512, 1024, 2048, Chunk}) verify_prefill(st, f, rows);
    }
#endif
    std::mt19937 rng(53);
    std::normal_distribution<float> normal;
    const int max_rows = layer == 3 ? Chunk + 9 : 65;
    std::vector<__half> input(max_rows * H);
    for (int i = 0; i < max_rows * H; ++i) input[i] = __float2half(normal(rng) * (i < H ? 8.f : 1.f));
    // Exercise a multi-tile expert and routing to other experts in the same chunk.
    for (int t = 2; t < max_rows; t += 2) std::copy_n(input.begin(), H, input.begin() + t * H);
    DeviceBuf x, y;
    x.ensure(input.size() * sizeof(__half));
    y.ensure(x.bytes);
    check_cuda(cudaMemcpy(x.ptr, input.data(), x.bytes, cudaMemcpyHostToDevice), "upload input");
#if defined(__HIP_PLATFORM_AMD__)
    if (layer == 3) {
        for (int rows = 1; rows <= DecodeRows; ++rows) {
            auto* gate = y.as<__half>();
            auto* up = gate + rows * I;
            st.glm_linear(f.gate, x.as<__half>(), gate, rows);
            st.glm_linear(f.up, x.as<__half>(), up, rows);
            activate<<<rows * I / 256, 256>>>(gate, up);
            auto ref = read_gpu(gate, rows * I);
            require(project_shared(st.stream, f.gate, f.up, x.as<__half>(), gate, rows, st.exl_scratch),
                    "shared expert fusion unavailable");
            auto got = read_gpu(gate, rows * I);
            require(!std::memcmp(ref.data(), got.data(), rows * I * sizeof(__half)), "shared expert mismatch");
        }
    }
#endif
    auto first = reference(st, f, x.as<__half>());
    auto second = reference(st, f, x.as<__half>() + H);
    for (int rows : {1, 2, 8, 9, 16, 32, 33, 64, 65, 128, 256, 287, 288, 289, 512, 1024, 2048, 2057, Chunk, Chunk + 9}) {
        if (rows > max_rows) continue;
        check_cuda(cudaMemsetAsync(y.ptr, 0xff, rows * H * sizeof(__half), st.stream), "poison FFN output");
        f.forward(st, x.as<__half>(), y.as<__half>(), rows, 0, 0);
        auto output = read_gpu(y.as<__half>(), rows * H);
        for (int t : {0, 1, 64, 286, 288, 510, 1022, 2046, 2048, 2056, Chunk - 2, Chunk, Chunk + 8}) {
            if (t >= rows) continue;
            const double rel = relative_l2(t == 1 ? second : first, output.data() + t * H);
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
