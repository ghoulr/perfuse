// Usage: test_cuda_xasr PACKED_DIR AUDIO.pcm EXPECTED_TEXT
// The fixture is mono 16 kHz PCM16LE. Ignore token boundary spaces.
#include "cuda_test_common.cuh"
#include "perfuse_cuda_ops.h"

#include <cstring>
#include <thread>

using perfuse_test::require;

static std::string compact(std::string s) {
    s.erase(std::remove(s.begin(), s.end(), ' '), s.end());
    return s;
}

static void check(int status) {
    if (status >= 0) return;
    uint8_t error[1024];
    size_t n = perfuse_cuda_last_error(error, sizeof(error));
    throw std::runtime_error(std::string(reinterpret_cast<char*>(error), n));
}

static std::string finish(uint64_t model) {
    uint8_t text[16384];
    int32_t n = 0;
    int status;
    while ((status = perfuse_cuda_xasr_poll(model, text, sizeof(text), &n)) == 1)
        std::this_thread::yield();
    check(status);
    return compact(std::string(reinterpret_cast<char*>(text), n));
}

int main(int argc, char** argv) {
    require(argc == 4, "expected a model directory, raw PCM file and reference transcript");
    std::ifstream file(argv[2], std::ios::binary);
    std::vector<uint8_t> speech(std::istreambuf_iterator<char>(file), {});
    require(!speech.empty() && !compact(argv[3]).empty(), "missing speech or transcript");
    uint64_t model = 0;
    check(perfuse_cuda_xasr_load_cuda(reinterpret_cast<const uint8_t*>(argv[1]), std::strlen(argv[1]), &model));
    std::vector<uint8_t> silence(35 * 32000);
    check(perfuse_cuda_xasr_submit(model, silence.data(), silence.size()));
    check(perfuse_cuda_xasr_cancel(model));
    check(perfuse_cuda_xasr_submit(model, speech.data(), speech.size()));
    require(finish(model) == compact(argv[3]), "speech mismatch after cancellation");
    check(perfuse_cuda_xasr_submit(model, silence.data(), 320));
    require(finish(model).empty(), "previous tokens leaked into silence");
    check(perfuse_cuda_xasr_submit(model, silence.data(), silence.size()));
    require(finish(model).empty(), "maximum segment produced tokens for silence");
    perfuse_cuda_xasr_destroy_cuda(model);
}
