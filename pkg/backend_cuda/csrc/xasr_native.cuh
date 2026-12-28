#pragma once

#include <fstream>
#include "xasr_fbank.cuh"
#include "xasr_encoder.cuh"
#include "xasr_decoder.cuh"

namespace xasr {

struct Engine {
    static constexpr int max_samples = 35 * 16000;
    static constexpr int token_bytes = (max_steps / 2 + 1) * sizeof(int);
    DeviceBuf weights, pcm, features, encoded, tokens;
    PinnedBuf audio, result;
    Encoder encoder;
    Decoder decoder;
    std::vector<std::string> vocabulary;
    bool active = false;

    ~Engine() {
        if (encoder.stream) {
            cudaStreamSynchronize(encoder.stream);
            cudaStreamDestroy(encoder.stream);
        }
    }

    void load(const std::string& dir) {
        std::ifstream file(dir + "/zipformer.fp32", std::ios::binary | std::ios::ate);
        constexpr size_t bytes = 612347200;
        char magic[8];
        if (file.tellg() != bytes + sizeof(magic) || !file.seekg(0).read(magic, sizeof(magic)) ||
            std::memcmp(magic, "XASR1921", 8))
            throw std::runtime_error("expected packed X-ASR 1920 ms weights in " + dir);
        std::ifstream vocab(dir + "/tokens.txt");
        std::string token;
        int id;
        while (vocab >> token >> id) {
            if (id != static_cast<int>(vocabulary.size())) throw std::runtime_error("invalid X-ASR token ID");
            if (token.compare(0, 3, "▁") == 0) token.replace(0, 3, " ");
            vocabulary.push_back(token);
        }
        if (vocabulary.size() != 5000) throw std::runtime_error("invalid X-ASR vocabulary");
        check_cuda(cudaStreamCreateWithFlags(&encoder.stream, cudaStreamNonBlocking), "X-ASR stream");
        weights.ensure(bytes);
        std::vector<char> buf(8 << 20);
        for (size_t off = 0; off < bytes; off += buf.size()) {
            size_t len = std::min(buf.size(), bytes - off);
            if (!file.read(buf.data(), len)) throw std::runtime_error("failed to read X-ASR weights");
            check_cuda(cudaMemcpy(weights.as<char>() + off, buf.data(), len, cudaMemcpyHostToDevice), "X-ASR weights");
        }
        Weights w{weights.as<float>(), weights.as<float>() + bytes / sizeof(float)};
        encoder.init(w);
        decoder = {w.take(5000 * 512), w.take(512 * 8), w.take(512 * 512), w.take(512),
                   w.take(5000 * 512), w.take(5000)};
        if (w.next != w.end) throw std::runtime_error("unexpected Zipformer weight layout");
        pcm.ensure(max_samples * 2);
        audio.ensure(max_samples * 2);
        features.ensure((max_steps * 2 + 13) * 80 * sizeof(float));
        encoded.ensure(max_steps / 2 * 512 * sizeof(float));
        tokens.ensure(token_bytes);
        result.ensure(token_bytes);
    }

    void submit(const uint8_t* src, size_t bytes) {
        if (active || !src || bytes < 320 || bytes > max_samples * 2 || bytes % 2)
            throw std::invalid_argument("invalid X-ASR submission");
        active = true;
        auto stream = encoder.stream;
        int samples = bytes / 2;
        // The streaming checkpoint consumes 205 frames per 192-frame advance.
        int frames = (samples + 80) / 160 + 300;
        int steps = ((frames - 205) / 192 + 1) * 96;
        std::memcpy(audio.ptr, src, bytes);
        check_cuda(cudaMemcpyAsync(pcm.ptr, audio.ptr, bytes, cudaMemcpyHostToDevice, stream), "X-ASR PCM");
        fbank(stream, pcm.as<int16_t>(), samples, features.as<float>(), steps * 2 + 13);
        encoder.encode(features.as<float>(), steps, encoded.as<float>());
        decode(stream, decoder, encoded.as<float>(), steps / 2, tokens.as<int>(), encoder.a);
        check_cuda(cudaGetLastError(), "X-ASR decode");
        check_cuda(cudaMemcpyAsync(result.ptr, tokens.ptr, token_bytes, cudaMemcpyDeviceToHost, stream), "X-ASR tokens");
    }

    int poll(uint8_t* out, size_t capacity, int32_t* written) {
        if (!active || !out || !written) throw std::invalid_argument("invalid X-ASR poll");
        cudaError_t status = cudaStreamQuery(encoder.stream);
        if (status == cudaErrorNotReady) return 1;
        check_cuda(status, "X-ASR completion");
        auto* ids = result.as<int>();
        if (ids[0] < 0 || ids[0] > max_steps / 2) throw std::runtime_error("invalid X-ASR token count");
        size_t n = 0;
        for (int i = 1; i <= ids[0]; ++i) {
            const auto& token = vocabulary.at(ids[i]);
            if (token.size() > capacity - n) throw std::runtime_error("X-ASR transcript too long");
            std::memcpy(out + n, token.data(), token.size());
            n += token.size();
        }
        *written = n;
        active = false;
        return 0;
    }
};

inline Engine& engine(uint64_t handle) {
    if (!handle) throw std::invalid_argument("invalid X-ASR handle");
    return *reinterpret_cast<Engine*>(handle);
}

} // namespace xasr

extern "C" int32_t perfuse_cuda_xasr_load_cuda(const uint8_t* path, size_t len, uint64_t* out) {
    return cohere::call([&] {
        if (!path || !len || !out) throw std::invalid_argument("invalid X-ASR model path");
        auto engine = std::make_unique<xasr::Engine>();
        engine->load(std::string(reinterpret_cast<const char*>(path), len));
        *out = reinterpret_cast<uintptr_t>(engine.release());
        return 0;
    });
}

extern "C" void perfuse_cuda_xasr_destroy_cuda(uint64_t handle) {
    delete reinterpret_cast<xasr::Engine*>(handle);
}

extern "C" int32_t perfuse_cuda_xasr_submit(uint64_t handle, const uint8_t* pcm, size_t bytes) {
    return cohere::call([&] {
        xasr::engine(handle).submit(pcm, bytes);
        return 0;
    });
}

extern "C" int32_t perfuse_cuda_xasr_poll(uint64_t handle, uint8_t* text, size_t capacity, int32_t* written) {
    return cohere::call([&] { return xasr::engine(handle).poll(text, capacity, written); });
}

extern "C" int32_t perfuse_cuda_xasr_cancel(uint64_t handle) {
    return cohere::call([&] {
        auto& engine = xasr::engine(handle);
        check_cuda(cudaStreamSynchronize(engine.encoder.stream), "X-ASR cancel");
        engine.active = false;
        return 0;
    });
}
