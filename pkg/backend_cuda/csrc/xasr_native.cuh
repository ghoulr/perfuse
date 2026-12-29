#pragma once

#include <fstream>
#include "xasr_fbank.cuh"
#include "xasr_encoder.cuh"
#include "xasr_decoder.cuh"

namespace xasr {

struct Engine {
    static constexpr int max_samples = 35 * 16000;
    static constexpr int max_live_chunks = 120 * 1000 / 160;
    static constexpr int token_bytes = (max_live_chunks * 4 + 1) * sizeof(int);
    static constexpr unsigned final_slot = 8;
    // CUDA Graph uses stable pointers. Park history on-device only when a peer
    // is interleaved with another stream. Weights and scratch are shared.
    struct History {
        DeviceBuf saved;
        int chunks = 0;
    } sessions[final_slot + 1];
    unsigned current = final_slot;
    DeviceBuf scratch, candidates, lexical;
    cudaGraphExec_t graph = nullptr;
    bool preview = false;
    DeviceBuf weights, pcm, features, encoded, tokens;
    PinnedBuf audio, result;
    Encoder encoder;
    Decoder<float> decoder;
    Decoder<half> live_decoder;
    std::vector<std::string> vocabulary;
    bool active = false;

    ~Engine() {
        if (encoder.stream) {
            cudaStreamSynchronize(encoder.stream);
            if (graph) cudaGraphExecDestroy(graph);
            cudaStreamDestroy(encoder.stream);
        }
    }

    void load(const std::string& dir) {
        std::ifstream file(dir + "/zipformer-160.fp8", std::ios::binary | std::ios::ate);
        const bool live = file.is_open();
        if (!live) file.open(dir + "/zipformer.fp32", std::ios::binary | std::ios::ate);
        size_t bytes = live ? 166499904 : 612347200;
        char magic[8];
        if (file.tellg() != bytes + sizeof(magic) || !file.seekg(0).read(magic, sizeof(magic)) ||
            std::memcmp(magic, live ? "XASR160Q" : "XASR1921", 8))
            throw std::runtime_error("invalid packed CUDA X-ASR weights in " + dir);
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
        Weights w{weights.as<float>(), weights.as<float>() + bytes / sizeof(float), live};
        encoder.init(w);
        if (live) {
            auto matrix = [&](int n) { return reinterpret_cast<const half*>(w.take(n / 2)); };
            live_decoder = {matrix(5000 * 512), w.take(512 * 8), matrix(512 * 512), w.take(512),
                            matrix(5000 * 512), w.take(5000)};
        } else decoder = {w.take(5000 * 512), w.take(512 * 8), w.take(512 * 512), w.take(512),
                   w.take(5000 * 512), w.take(5000)};
        if (w.next != w.end) throw std::runtime_error("unexpected Zipformer weight layout");
        int samples = live ? 4880 : max_samples;
        int limit = live ? 8 : max_steps;
        pcm.ensure(samples * 2);
        audio.ensure(samples * 2 + sizeof(int));
        features.ensure((limit * 2 + 13) * 80 * sizeof(float));
        encoded.ensure(limit / 2 * 512 * sizeof(float));
        tokens.ensure(token_bytes);
        result.ensure(token_bytes);
        if (live) prepare_stream();
    }

    void prepare_stream() {
        std::vector<uint8_t> mask;
        for (const auto& token : vocabulary) {
            size_t i = token.find_first_not_of(' ');
            mask.push_back(i != std::string::npos && ((token[i] > 0 && std::isalnum(static_cast<unsigned char>(token[i]))) ||
                (token.compare(i, 3, u8"\u3400") >= 0 && token.compare(i, 3, u8"\u9fff") <= 0)));
        }
        lexical.ensure(mask.size());
        check_cuda(cudaMemcpy(lexical.ptr, mask.data(), mask.size(), cudaMemcpyHostToDevice), "X-ASR lexical mask");
        scratch.ensure(8192);
        candidates.ensure(2 * decoder_detail::kVocab * sizeof(float));
        // Initialize the library plans before capture. Warm the decoder as well.
        uint8_t silence[9520] = {};
        chunk(silence, sizeof(silence), final_slot, true);
        auto stream = encoder.stream;
        check_cuda(cudaStreamSynchronize(stream), "X-ASR warmup");
        cudaGraph_t captured = nullptr;
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "X-ASR capture");
        try {
            encoder.encode(features.as<float>(), 8, encoded.as<float>());
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            if (captured) cudaGraphDestroy(captured);
            throw;
        }
        check_cuda(cudaStreamEndCapture(stream, &captured), "X-ASR capture");
        auto rc = cudaGraphInstantiate(&graph, captured, 0);
        cudaGraphDestroy(captured);
        check_cuda(rc, "X-ASR instantiate");
        active = false;
        chunk(silence, sizeof(silence), final_slot, true);
        check_cuda(cudaStreamSynchronize(stream), "X-ASR graph warmup");
        sessions[final_slot].chunks = 0;
        active = false;
    }

    void transfer(History& session, bool save) {
        auto& cache = encoder.history.data;
        session.saved.ensure(cache.bytes + scratch.bytes + tokens.bytes);
        auto* p = session.saved.as<char>();
        for (auto* part : {&cache, &scratch, &tokens}) {
            check_cuda(cudaMemcpyAsync(save ? p : part->ptr, save ? part->ptr : p,
                part->bytes, cudaMemcpyDeviceToDevice, encoder.stream), "X-ASR switch session");
            p += part->bytes;
        }
    }

    void chunk(const uint8_t* src, size_t bytes, uint64_t slot, bool first) {
        if (active || !encoder.history.enabled() || !src || slot > final_slot ||
            bytes != (first ? 9520u : 9760u))
            throw std::invalid_argument("invalid streaming X-ASR chunk");
        auto& state = sessions[slot];
        if (!first && (!state.chunks || state.chunks >= max_live_chunks))
            throw std::invalid_argument("invalid X-ASR history");
        active = true;
        auto stream = encoder.stream;
        if (slot != current) {
            if (current != final_slot && sessions[current].chunks) transfer(sessions[current], true);
            if (!first) transfer(state, false);
            current = slot;
        }
        if (first) {
            state.chunks = 0;
            auto& cache = encoder.history.data;
            check_cuda(cudaMemsetAsync(cache.ptr, 0, cache.bytes, stream), "X-ASR reset");
        }
        preview = slot != final_slot;
        std::memcpy(audio.ptr, src, bytes);
        auto* index = audio.as<int>() + 2440;
        *index = state.chunks++;
        check_cuda(cudaMemcpyAsync(pcm.ptr, audio.ptr, bytes, cudaMemcpyHostToDevice, stream), "X-ASR PCM");
        check_cuda(cudaMemcpyAsync(encoder.history.index(), index, sizeof(int), cudaMemcpyHostToDevice, stream), "X-ASR step");
        fbank(stream, pcm.as<int16_t>(), bytes / 2, features.as<float>(), 29, first ? 0 : 120);
        if (graph) check_cuda(cudaGraphLaunch(graph, stream), "X-ASR replay");
        else encoder.encode(features.as<float>(), 8, encoded.as<float>());
        decode(stream, live_decoder, encoded.as<float>(), 4, tokens.as<int>(), scratch.as<float>(), first,
               preview ? candidates.as<float>() : nullptr, lexical.as<uint8_t>());
        check_cuda(cudaGetLastError(), "X-ASR streaming decode");
        check_cuda(cudaMemcpyAsync(result.ptr, tokens.ptr, token_bytes, cudaMemcpyDeviceToHost, stream), "X-ASR tokens");
    }

    void submit(const uint8_t* src, size_t bytes) {
        if (active || encoder.history.enabled() || !src || bytes < 320 || bytes > max_samples * 2 || bytes % 2)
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
        if (ids[0] < 0 || ids[0] > (encoder.history.enabled() ? max_live_chunks * 4 : max_steps / 2)) throw std::runtime_error("invalid X-ASR token count");
        size_t n = 0;
        int count = ids[0];
        if (preview && !count && ids[1]) count = 1;
        for (int i = 1; i <= count; ++i) {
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

extern "C" int32_t perfuse_cuda_xasr_chunk(uint64_t handle, const uint8_t* pcm, size_t bytes, uint64_t slot, uint32_t first) {
    return cohere::call([&] {
        xasr::engine(handle).chunk(pcm, bytes, slot, first != 0);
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
