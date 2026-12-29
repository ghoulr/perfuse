// Offline Linux probe. Reuse the server weight loader, then score the trace
// on the finalized backend and exit before the HTTP service starts.
#include "perfuse_cuda_ops.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <vector>
extern "C" int32_t perfuse_cuda_qwen4_test_copy_logits(uint64_t, uint16_t*, size_t);
static void check(int rc) {
    if (!rc)
        return;
    uint8_t msg[2048] = {};
    perfuse_cuda_last_error(msg, sizeof(msg));
    fprintf(stderr, "probe: %s\n", msg);
    std::exit(1);
}
extern "C" int32_t perfuse_cuda_finalize(uint64_t handle, uint32_t blocks, uint32_t block_size) {
    auto finalize =
        reinterpret_cast<decltype(&perfuse_cuda_finalize)>(dlsym(RTLD_NEXT, "perfuse_cuda_finalize"));
    if (!finalize)
        std::exit(1);
    check(finalize(handle, blocks, block_size));
    std::ifstream in("ids.txt");
    if (!in) {
        std::fprintf(stderr, "Missing ids.txt\n");
        std::exit(1);
    }
    std::ofstream out("perfuse.f16", std::ios::binary);
    uint32_t prompt, count;
    uint64_t seq = 0;
    while (in >> prompt) {
        if (!(in >> count))
            std::exit(2);
        if (prompt == 0 || count == 0 || prompt > 4096 || count > 4096 - prompt)
            std::exit(2);
        ++seq;
        std::vector<uint32_t> ids(prompt + count);
        for (auto& token : ids)
            if (!(in >> token) || token >= 248320)
                std::exit(2);
        std::vector<int32_t> table((ids.size() + block_size - 1) / block_size);
        if (table.size() > blocks)
            std::exit(3);
        std::iota(table.begin(), table.end(), 0);
        for (uint32_t pos = 0; pos < ids.size() - 1;) {
            // Match the reference prefill split, then score one assistant position per step.
            uint32_t n = pos < prompt - 1 ? std::min(2048u, prompt - 1 - pos) : 1;
            uint32_t starts[] = {0, n}, ctx = pos + n, last = n - 1, slot, token;
            uint32_t ns = ctx >= prompt;
            std::vector<uint32_t> positions(n);
            std::vector<int32_t> slots(n);
            std::iota(positions.begin(), positions.end(), pos);
            std::iota(slots.begin(), slots.end(), pos);
            PerfuseCudaSamplingParams sp = {0, 1, 0, 0, 0, 0, 1};
            check(perfuse_cuda_submit_step(handle, ids.data() + pos, n, nullptr, 0, positions.data(), n,
                                           slots.data(), n, starts, 2, &ctx, 1, &seq, 1, table.data(),
                                           table.size(), table.size(), &last, ns, &seq, ns, &sp, ns, nullptr, 0,
                                           &slot));
            check(perfuse_cuda_collect_step(handle, slot, &token, ns));
            if (ns) {
                std::vector<uint16_t> logits(248320);
                check(perfuse_cuda_qwen4_test_copy_logits(handle, logits.data(), logits.size()));
                out.write(reinterpret_cast<const char*>(logits.data()), logits.size() * 2);
            }
            pos += n;
        }
        perfuse_cuda_release_seq(handle, seq);
        fprintf(stderr, "scored %u + %u\n", prompt, count);
    }
    out.close();
    std::_Exit(seq && in.eof() && out ? 0 : 4);
}
