#include "cuda_test_common.cuh"
#include "sparse_index.cuh"
#include <functional>
#include <cstdio>
#include <numeric>

namespace index_test {
using namespace perfuse_test;
using DeviceBuf = DevBuf;
struct Linear { int in, out; };

#include "glm5_mla.cuh"

using namespace glm5::mla;

struct IndexTest {
    static constexpr int capacity = 256 * 1024;
    DevBuf q, w, pools, scores, ids, table;
    std::vector<int32_t> pages;
    std::mt19937 rng{42};

    void fill(DevBuf& buf, int n) {
        std::vector<__half> data(n);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        for (auto& x : data) x = __float2half(dist(rng));
        buf.upload(data);
    }

    IndexTest() : pages(capacity / page) {
        fill(q, chunk * idx_heads * idx_dim);
        fill(w, chunk * idx_heads);
        fill(pools, capacity / group * idx_dim);
        scores.alloc(size_t(chunk) * (capacity / group) * sizeof(uint32_t));
        ids.alloc(chunk * budget * sizeof(int));
        std::iota(pages.begin(), pages.end(), 0);
        std::shuffle(pages.begin(), pages.end(), rng);
        table.upload(pages);
    }

    void launch(int end, int rows, bool paged, bool reference) {
        int pos = end - rows, pitch = end / group;
        auto* tables = paged ? table.as<int32_t>() : nullptr;
        auto* out = scores.as<uint32_t>();
        // One tile per wave is the original score kernel and launch geometry.
        if (reference)
            score_index<1><<<dim3((pitch + 63) / 64, rows), 128>>>(q.as<__half>(),
                w.as<__half>(), pools.as<__half>(), out, pos, pitch, tables);
        else
            score_pools(q.as<__half>(), w.as<__half>(), pools.as<__half>(), out,
                        pos, pitch, rows, tables, nullptr);
        glm5::mla::select<<<rows, 256>>>(out, ids.as<int>(), pos, pitch, tables);
        check_cuda(cudaGetLastError(), "launch index kernels");
    }

    void check(int end, int rows, bool paged) {
        int pitch = end / group;
        auto run = [&](bool reference) {
            check_cuda(cudaMemset(scores.ptr, 0xff, rows * pitch * sizeof(uint32_t)), "clear scores");
            check_cuda(cudaMemset(ids.ptr, 0xff, ids.bytes), "clear IDs");
            launch(end, rows, paged, reference);
            return scores.download<uint32_t>(rows * pitch);
        };
        auto ref = run(true);
        require(run(false) == ref, "index score bits");
        auto selected = ids.download<int>(rows * budget);
        std::vector<int> expected(rows * budget, -1);
        for (int row = 0; row < rows; ++row) {
            int count = (end - rows + row + 1) / group;
            if (count <= budget) continue;
            const auto first = ref.begin() + row * pitch;
            std::vector<uint32_t> sorted(first, first + count);
            std::nth_element(sorted.begin(), sorted.begin() + budget - 1, sorted.end(),
                             std::greater<uint32_t>());
            uint32_t cutoff = sorted[budget - 1];
            int n = 0;
            constexpr int per_page = page / group;
            // Strict winners first, then ties. Both use logical order before mapping.
            for (bool tied : {false, true}) {
                for (int i = 0; i < count && n < budget; ++i) {
                    if (tied ? first[i] == cutoff : first[i] > cutoff)
                        expected[row * budget + n++] = paged
                            ? pages[i / per_page] * per_page + i % per_page : i;
                }
            }
        }
        require(selected == expected, "causal index selection or tie order");
    }
};
} // namespace index_test

int main() {
    using namespace index_test;
    IndexTest test;
    for (int end : {2048, 2051, 2052, 2111, 4096, 32768, 131072, 262144}) {
        test.check(end, chunk, true);
        test.check(end, chunk - 1, false);
    }
    for (int rows : {1, 2, 3, 8, 9, 15, 16, 33, 64, 127}) test.check(32765, rows, true);
    check_cuda(cudaMemset(test.pools.ptr, 0, 896 * idx_dim * sizeof(__half)), "force cutoff ties");
    test.check(4096, chunk, false);
    check_cuda(cudaMemset(test.w.ptr, 0, test.w.bytes), "force all scores equal");
    test.check(2177, 128, true);
    test.check(32765, 127, false);
    puts("GLM index checks passed");
}
