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
    static constexpr int batch = 8;
    static constexpr int limit = dec_detail::kMaxSeq - prompt_len;
    Weights weights;
    Mel mel;
    Encoder encoder;
    Decoder decoder;
    cudaStream_t stream = nullptr;
    DeviceBuf pcm, features, bridge, scratch, ids;
    PinnedBuf upload, download;
    uint32_t default_prompt[prompt_len];
    int32_t eos = -1;
    int submitted = 0;
    int checked = 0;
    bool busy = false;

    ~Engine() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }

    q5_k::WorkspaceView workspace() const { return {scratch.ptr, scratch.bytes}; }

    static void check_prompt(const uint32_t* prompt, size_t n) {
        if (!prompt || n != prompt_len ||
            std::any_of(prompt, prompt + n, [](uint32_t id) { return id >= dec_detail::kVocab; })) {
            throw std::invalid_argument("invalid Cohere prompt");
        }
    }

    void finalize(const uint32_t* prompt, size_t n, uint32_t end) {
        if (stream || end >= dec_detail::kVocab) throw std::invalid_argument("invalid ASR finalization");
        check_prompt(prompt, n);
        mel.load(weights);
        encoder.load(weights);
        decoder.load(weights);
        // Upload prompt and audio together. The decoder can overwrite PCM after conversion.
        upload.ensure(sizeof(default_prompt) + Mel::kMaxSamples * sizeof(int16_t));
        ids.ensure(std::max(upload.bytes, dec_detail::kMaxSeq * sizeof(int32_t)));
        pcm.ensure(Mel::kMaxSamples * sizeof(float));
        features.ensure(enc_detail::kMaxFrames * Mel::kNMels * sizeof(float));
        bridge.ensure(dec_detail::kMaxFrames * enc_detail::kBridgeDim * sizeof(float));
        scratch.ensure(q5_k::kMaxSplitK * q5_k::kMaxSplitKChunkRows * enc_detail::kFfnDim * sizeof(float));
        download.ensure(limit * sizeof(int32_t));
        eos = static_cast<int32_t>(end);
        std::memcpy(default_prompt, prompt, sizeof(default_prompt));
        check_cuda(cudaStreamSynchronize(nullptr), "finish ASR weight uploads");
        check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create ASR stream");
    }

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

    void submit(const uint8_t* audio, size_t bytes, const uint32_t* prompt, size_t n) {
        if (!stream || busy) throw std::runtime_error("ASR engine is not ready");
        check_prompt(prompt, n);
        if (!audio || (bytes & 1) || bytes < 2 * Mel::kHopLength || bytes > 2 * Mel::kMaxSamples) {
            throw std::invalid_argument("invalid ASR PCM16 length");
        }
        busy = true;
        checked = 0;
        const int samples = static_cast<int>(bytes / sizeof(int16_t));
        const int frames = samples / Mel::kHopLength;
        std::memcpy(upload.ptr, prompt, sizeof(default_prompt));
        std::memcpy(upload.as<uint8_t>() + sizeof(default_prompt), audio, bytes);
        check_cuda(cudaMemcpyAsync(ids.ptr, upload.ptr, sizeof(default_prompt) + bytes, cudaMemcpyHostToDevice,
                                   stream), "upload ASR prompt and audio");
        auto* audio_dev = reinterpret_cast<const int16_t*>(ids.as<int32_t>() + prompt_len);
        pcm16_to_float<<<(samples + 255) / 256, 256, 0, stream>>>(audio_dev, pcm.as<float>(), samples);
        check_cuda(cudaGetLastError(), "convert PCM16");
        mel.run(stream, pcm.as<float>(), samples, features.as<float>());
        encoder.run(stream, features.as<float>(), frames, bridge.as<float>(), workspace());
        decoder.prepare(stream, bridge.as<float>(), (frames + 7) / 8, workspace());
        for (int pos = 0; pos < prompt_len - 1; ++pos) {
            decoder.step(stream, ids.as<int32_t>() + pos, pos, nullptr, workspace());
        }
        decode_batch();
    }

    int poll(uint32_t* out, size_t capacity, uint32_t* count) {
        if (!busy || !out || capacity < limit || !count) throw std::invalid_argument("invalid ASR poll");
        const auto status = cudaStreamQuery(stream);
        if (status == cudaErrorNotReady) return 1;
        check_cuda(status, "run ASR");
        const auto* tokens = download.as<int32_t>();
        while (checked < submitted && tokens[checked] != eos) ++checked;
        if (checked == submitted && checked < limit) {
            decode_batch();
            return 1;
        }
        std::memcpy(out, tokens, checked * sizeof(uint32_t));
        *count = static_cast<uint32_t>(checked);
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
