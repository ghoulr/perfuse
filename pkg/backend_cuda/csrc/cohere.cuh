#pragma once

#include "cohere_mel.cuh"
#include "cohere_encoder.cuh"
#include "cohere_decoder.cuh"

namespace cohere {

struct Weights {
    struct Tensor {
        uint32_t type;
        std::vector<uint64_t> dims;
        DeviceBuf data;
    };
    std::unordered_map<std::string, Tensor> tensors;

    void upload(const std::string& name, uint32_t type, const uint64_t* dims, size_t rank,
                const uint8_t* data, size_t bytes) {
        if (!dims || !rank || rank > 4 || !data || !bytes) throw std::invalid_argument("invalid tensor: " + name);
        if (tensors.count(name)) throw std::invalid_argument("duplicate tensor: " + name);
        Tensor t{type, std::vector<uint64_t>(dims, dims + rank), {}};
        t.data.ensure(bytes);
        check_cuda(cudaMemcpy(t.data.ptr, data, bytes, cudaMemcpyHostToDevice), "upload Cohere weight");
        tensors.emplace(name, std::move(t));
    }

    const DeviceBuf& get(const std::string& name, uint32_t type, std::initializer_list<int> dims,
                         size_t bytes) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::invalid_argument("missing Cohere tensor: " + name);
        const auto& t = it->second;
        if (t.type != type || t.data.bytes != bytes ||
            !std::equal(t.dims.begin(), t.dims.end(), dims.begin(), dims.end())) {
            throw std::invalid_argument("incompatible Cohere tensor: " + name);
        }
        return t.data;
    }

    const float* f32(const std::string& name, std::initializer_list<int> dims) const {
        const size_t bytes = std::accumulate(dims.begin(), dims.end(), sizeof(float), std::multiplies<size_t>());
        return get(name, 0, dims, bytes).as<float>();
    }

    q5_k::MatrixView q5(const std::string& name, int inputs, int outputs) const {
        const auto& buf = get(name, q5_k::kGgmlTypeQ5K, {inputs, outputs}, q5_k::matrix_bytes(inputs, outputs));
        return {buf.as<q5_k::Block>(), inputs, outputs};
    }
};

__global__ void pcm16_to_float(const int16_t* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i] * (1.0f / 32768.0f);
}

// The ASR worker owns one stream and one clip at a time. All intermediate features,
// attention caches and logits remain on the device, including between decode batches.
struct Engine {
    static constexpr int prompt_len = 6;
#if CUDART_VERSION < 12040
    static constexpr int batch = 8;
#endif
    static constexpr int limit = dec_detail::kMaxSeq - prompt_len;
    Weights weights;
    Mel mel;
    Encoder encoder;
    Decoder decoder;
    cudaStream_t stream = nullptr;
    DeviceBuf pcm16, pcm, features, bridge, scratch, ids;
    PinnedBuf upload, download;
    int32_t eos = -1;
#if CUDART_VERSION < 12040
    int submitted = 0;
    int checked = 0;
#endif
    bool busy = false;

    ~Engine() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    q5_k::WorkspaceView workspace() const { return {scratch.ptr, scratch.bytes}; }

    void finalize(const uint32_t* prompt, size_t n, uint32_t end) {
        if (stream || !prompt || n != prompt_len || end >= dec_detail::kVocab ||
            std::any_of(prompt, prompt + n, [](uint32_t id) { return id >= dec_detail::kVocab; })) {
            throw std::invalid_argument("invalid Cohere prompt or already finalized");
        }
        mel.load(weights);
        encoder.load(weights);
        decoder.load(weights);
        pcm16.ensure(Mel::kMaxSamples * sizeof(int16_t));
        upload.ensure(pcm16.bytes);
        pcm.ensure(Mel::kMaxSamples * sizeof(float));
        features.ensure(enc_detail::kMaxFrames * Mel::kNMels * sizeof(float));
        bridge.ensure(dec_detail::kMaxFrames * enc_detail::kBridgeDim * sizeof(float));
        scratch.ensure(q5_k::kMaxSplitK * q5_k::kMaxSplitKChunkRows * enc_detail::kFfnDim * sizeof(float));
        ids.ensure(dec_detail::kMaxSeq * sizeof(int32_t));
        download.ensure(limit * sizeof(int32_t));
        eos = static_cast<int32_t>(end);
        check_cuda(cudaMemcpy(ids.ptr, prompt, n * sizeof(uint32_t), cudaMemcpyHostToDevice), "upload ASR prompt");
        check_cuda(cudaStreamSynchronize(nullptr), "finish ASR weight uploads");
        cudaStream_t created = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking), "create ASR stream");
        try {
#if CUDART_VERSION >= 12040
            decoder.ensure_graph(created, ids.as<int32_t>(), prompt_len);
#endif
        } catch (...) {
            cudaStreamDestroy(created);
            throw;
        }
        stream = created;
    }

#if CUDART_VERSION < 12040
    void decode_batch() {
        int32_t* seq = ids.as<int32_t>();
        const int stop = std::min(checked + batch, limit);
        for (int i = checked; i < stop; ++i) {
            const int pos = prompt_len - 1 + i;
            decoder.step(stream, seq + pos, pos, seq + pos + 1, workspace());
        }
        check_cuda(cudaMemcpyAsync(download.as<int32_t>() + checked, seq + prompt_len + checked,
                                   (stop - checked) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                   "download ASR tokens");
        submitted = stop;
    }
#endif

    void submit(const uint8_t* audio, size_t bytes) {
        if (!stream || busy) throw std::runtime_error("ASR engine is not ready");
        if (!audio || (bytes & 1) || bytes < 2 * Mel::kHopLength || bytes > pcm16.bytes) {
            throw std::invalid_argument("invalid ASR PCM16 length");
        }
        busy = true;
#if CUDART_VERSION < 12040
        checked = 0;
#endif
        const int samples = static_cast<int>(bytes / sizeof(int16_t));
        const int frames = samples / Mel::kHopLength;
        std::memcpy(upload.ptr, audio, bytes);
        check_cuda(cudaMemcpyAsync(pcm16.ptr, upload.ptr, bytes, cudaMemcpyHostToDevice, stream), "upload ASR audio");
        pcm16_to_float<<<(samples + 255) / 256, 256, 0, stream>>>(pcm16.as<int16_t>(), pcm.as<float>(), samples);
        check_cuda(cudaGetLastError(), "convert PCM16");
        mel.run(stream, pcm.as<float>(), samples, features.as<float>());
        encoder.run(stream, features.as<float>(), frames, bridge.as<float>(), workspace());
        decoder.prepare(stream, bridge.as<float>(), (frames + 7) / 8, workspace());
#if CUDART_VERSION >= 12040
        decoder.decode(stream, ids.as<int32_t>(), prompt_len, limit, eos);
        check_cuda(cudaMemcpyAsync(download.ptr, ids.as<int32_t>() + prompt_len,
                                   limit * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
                   "download ASR tokens");
#else
        for (int pos = 0; pos < prompt_len - 1; ++pos) {
            decoder.step(stream, ids.as<int32_t>() + pos, pos, nullptr, workspace());
        }
        decode_batch();
#endif
    }

    int poll(uint32_t* out, size_t capacity, uint32_t* count) {
        if (!busy || !out || capacity < limit || !count) throw std::invalid_argument("invalid ASR poll");
        const auto status = cudaStreamQuery(stream);
        if (status == cudaErrorNotReady) return 1;
        check_cuda(status, "run ASR");
        const auto* tokens = download.as<int32_t>();
#if CUDART_VERSION >= 12040
        int n = 0;
        while (n < limit && tokens[n] != eos) ++n;
        std::memcpy(out, tokens, n * sizeof(uint32_t));
        *count = static_cast<uint32_t>(n);
#else
        while (checked < submitted && tokens[checked] != eos) ++checked;
        if (checked == submitted && checked < limit) {
            decode_batch();
            return 1;
        }
        std::memcpy(out, tokens, checked * sizeof(uint32_t));
        *count = static_cast<uint32_t>(checked);
#endif
        busy = false;
        return 0;
    }
};

template<class F>
int32_t call(F fn) {
    clear_error();
    try {
        return fn();
    } catch (const std::exception& e) {
        set_error(e.what());
        return -1;
    }
}

inline Engine& engine(uint64_t handle) {
    if (!handle) throw std::invalid_argument("invalid ASR handle");
    return *reinterpret_cast<Engine*>(static_cast<uintptr_t>(handle));
}

} // namespace cohere
