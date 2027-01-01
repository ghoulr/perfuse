// Usage: test_cuda_xasr PACKED_DIR AUDIO.pcm EXPECTED_TEXT [--stream]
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

// A new utterance resets only its slot. A peer can be cancelled or reused
// between two increments without changing the original stream.
static void check_stream(uint64_t model, std::vector<uint8_t> speech, const std::string& reference) {
    speech.resize(speech.size() + 51200, 0);
    std::vector<uint8_t> silence(9760);
    auto replay = [&](unsigned slot, bool interrupt) {
        std::vector<std::string> outputs;
        const unsigned peer = slot == 0 ? 7 : 0;
        for (size_t offset = 0; offset + 9520 <= speech.size(); offset += 5120) {
            if (interrupt) {
                check(perfuse_cuda_xasr_chunk(model, silence.data(), 9520, peer, 1));
                require(finish(model).empty(), "tokens leaked across peers");
                check(perfuse_cuda_xasr_chunk(model, silence.data(), 9760, peer, 0));
                check(perfuse_cuda_xasr_cancel(model));
            }
            auto prefix = offset ? 240 : 0;
            check(perfuse_cuda_xasr_chunk(model, speech.data() + offset - prefix, 9520 + prefix, slot, !offset));
            outputs.push_back(finish(model));
        }
        return outputs;
    };
    for (unsigned slot : {0u, 8u}) {
        auto baseline = replay(slot, false);
        require(baseline.back() == compact(reference), "stream transcription mismatch");
        require(replay(slot, true) == baseline, "stream history corrupted by another peer");
        check(perfuse_cuda_xasr_chunk(model, silence.data(), 9520, slot, 1));
        require(finish(model).empty(), "previous utterance leaked into silence");
    }
}

int main(int argc, char** argv) {
    require(argc == 4 || (argc == 5 && std::strcmp(argv[4], "--stream") == 0), "expected a model directory, raw PCM file and reference transcript");
    std::ifstream file(argv[2], std::ios::binary);
    std::vector<uint8_t> speech(std::istreambuf_iterator<char>(file), {});
    require(!speech.empty() && !compact(argv[3]).empty(), "missing speech or transcript");
    uint64_t model = 0;
    check(perfuse_cuda_xasr_load_cuda(reinterpret_cast<const uint8_t*>(argv[1]), std::strlen(argv[1]), &model));
    if (argc == 5) {
        check_stream(model, std::move(speech), argv[3]);
        perfuse_cuda_xasr_destroy_cuda(model);
        return 0;
    }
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
