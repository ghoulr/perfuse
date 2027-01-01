#include "perfuse_cuda_ops.cu"
#include "cuda_test_common.cuh"

namespace {
using perfuse_test::DevBuf;
using perfuse_test::require;

void check_projection(int inputs, int outputs, int words = 80) {
    Qwen3CudaState st{};
    st.use_glm5 = st.use_exl3 = true;
    std::mt19937 rng(42);
    perfuse_test::load_synthetic_exl3_weight(reinterpret_cast<uint64_t>(&st), rng, "proj", inputs, outputs, words);
    auto w = st.load_linear(inputs, {{"proj", outputs}});
    auto& ws = st.exl_scratch;
    ws.ensure(st.stream, 48 * inputs, 48 * outputs);

    std::vector<__half> values(33 * inputs);
    for (auto& v : values) v = __float2half((int(rng() % 8193) - 4096) / 4096.f);
    DevBuf x, y;
    x.upload(values);
    y.alloc(64 * outputs * sizeof(__half));
    for (int rows = 8; rows <= 33; ++rows) {
        const int n = rows * outputs;
        exl3::project(st.stream, w.quantized.front(), rows, inputs, outputs,
                      x.as<__half>(), y.as<__half>(), ws, false);
        const auto ref = y.download<uint16_t>(n);

        // Poison the unused rows and the previous projection's partials.
        check_cuda(cudaMemsetAsync(ws.input.ptr, 0xff, ws.input.bytes, st.stream), "poison inputs");
        check_cuda(cudaMemsetAsync(ws.partial.ptr, 0xff, ws.partial.bytes, st.stream), "poison partials");
        check_cuda(cudaMemsetAsync(y.ptr, 0xff, y.bytes, st.stream), "poison output");
        st.glm_linear(w, x.as<__half>(), y.as<__half>(), rows);
        const auto out = y.download<uint16_t>(64 * outputs);
        const auto label = std::to_string(rows) + "x" + std::to_string(inputs) + "x" + std::to_string(outputs);
        require(std::equal(ref.begin(), ref.end(), out.begin()), "projection mismatch " + label);
        require(std::all_of(out.begin() + n, out.end(), [](uint16_t v) { return v == 0xffff; }),
                "output tail overwritten " + label);
    }
}
}

int main() {
    // KDA, MLA (including the 6-bit indexer), dense and shared FFN.
    check_projection(4096, 24576);
    check_projection(8192, 4096);
    check_projection(4096, 1536);
    check_projection(1536, 16384);
    check_projection(4096, 512);
    check_projection(16384, 4096);
    check_projection(1536, 4096, 96);
    check_projection(4096, 12288);
    check_projection(12288, 4096);
    check_projection(4096, 2048);
    check_projection(2048, 4096);
    std::puts("GLM EXL3 projections passed");
}
