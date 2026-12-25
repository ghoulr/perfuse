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

#if CUDART_VERSION >= 12040
// Publish only the generated prefix. The unused tail of ids still contains PCM.
__global__ void publish_tokens(const dec_detail::LoopState* state, const int32_t* ids, int32_t* result) {
    const int start = state->prompt_end + 1;
    const int count = state->pos - start + (ids[state->pos] != state->eos);
    if (threadIdx.x == 0) result[0] = count;
    for (int i = threadIdx.x; i < count; i += blockDim.x) result[i + 1] = ids[start + i];
}
#endif

template <class Kernel>
inline void preload_kernel(Kernel fn, const char* what) {
    cudaFuncAttributes attrs{};
    check_cuda(cudaFuncGetAttributes(&attrs, fn), what);
}

// Eagerly resolve all ASR CUDA kernels at startup so CUDA lazy module loading
// never serializes the first transcription behind concurrent LLM or vision work.
inline void preload_kernels() {
    preload_kernel(pcm16_to_float, "prepare ASR pcm16 kernel");
    preload_kernel(mel_detail::stft_log_mel_kernel, "prepare ASR stft kernel");
    preload_kernel(mel_detail::normalize_mel_kernel, "prepare ASR mel norm kernel");

    preload_kernel(enc_detail::enc_pre_conv02_kernel, "prepare ASR enc pre_conv02 kernel");
    preload_kernel(enc_detail::enc_pw_conv1x1_silu_kernel<false>, "prepare ASR enc pre_conv3 kernel");
    preload_kernel(enc_detail::enc_pre_conv5_kernel, "prepare ASR enc pre_conv5 kernel");
    preload_kernel(enc_detail::enc_pw_conv1x1_silu_kernel<true>, "prepare ASR enc pre_conv6 kernel");
    preload_kernel(enc_detail::enc_rms_norm_kernel, "prepare ASR enc rms_norm kernel");
    preload_kernel(enc_detail::enc_swiglu_kernel, "prepare ASR enc swiglu kernel");
    preload_kernel(enc_detail::enc_scaled_add_kernel, "prepare ASR enc scaled_add kernel");
    preload_kernel(enc_detail::enc_qk_norm_rope_kernel, "prepare ASR enc qk_norm_rope kernel");
    preload_kernel(enc_detail::enc_flash_attn_kernel, "prepare ASR enc flash_attn kernel");
    preload_kernel(enc_detail::enc_glu_kernel, "prepare ASR enc glu kernel");
    preload_kernel(enc_detail::enc_dw_conv1d_bn_silu_kernel, "prepare ASR enc dw_conv kernel");

    preload_kernel(dec_detail::dec_head_rmsnorm_kernel, "prepare ASR dec head_rmsnorm kernel");
    preload_kernel(dec_detail::dec_rmsnorm_kernel, "prepare ASR dec rmsnorm kernel");
    preload_kernel(dec_detail::dec_swiglu_kernel, "prepare ASR dec swiglu kernel");
    preload_kernel(dec_detail::dec_argmax_stage1_kernel, "prepare ASR dec argmax1 kernel");
#if CUDART_VERSION >= 12040
    preload_kernel(publish_tokens, "prepare ASR result kernel");
    preload_kernel(dec_detail::dec_init_state_kernel, "prepare ASR dec init_state kernel");
    preload_kernel(dec_detail::dec_embed_q5k_state_kernel, "prepare ASR dec embed_state kernel");
    preload_kernel(dec_detail::dec_qk_norm_rope_scatter_kernel, "prepare ASR dec qk_scatter kernel");
    preload_kernel(dec_detail::dec_self_attention_state_kernel, "prepare ASR dec self_attn kernel");
    preload_kernel(dec_detail::dec_cross_attention_state_kernel, "prepare ASR dec cross_attn kernel");
    preload_kernel(dec_detail::dec_prompt_advance_kernel, "prepare ASR dec prompt_advance kernel");
    preload_kernel(dec_detail::dec_argmax_stage2_loop_kernel, "prepare ASR dec argmax2_loop kernel");
#else
    preload_kernel(dec_detail::dec_embed_q5k_kernel, "prepare ASR dec embed kernel");
    preload_kernel(dec_detail::dec_qk_norm_rope_kernel, "prepare ASR dec qk_rope kernel");
    preload_kernel(dec_detail::dec_attention_kernel, "prepare ASR dec attn kernel");
    preload_kernel(dec_detail::dec_argmax_stage2_kernel, "prepare ASR dec argmax2 kernel");
#endif

    // Preload Q5_K kernels reachable across all valid clip lengths (10 ms .. 35 s).
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 1, 1>, "prepare ASR q5k gemv1x1");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 1, 2>, "prepare ASR q5k gemv1x2");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 2, 1>, "prepare ASR q5k gemv2x1");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 2, 2>, "prepare ASR q5k gemv2x2");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 4, 1>, "prepare ASR q5k gemv4x1");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 4, 2>, "prepare ASR q5k gemv4x2");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 8, 1>, "prepare ASR q5k gemv8x1");
    preload_kernel(q5_k::detail::q5k_gemv_kernel<float, float, 8, 2>, "prepare ASR q5k gemv8x2");
    preload_kernel(q5_k::detail::q5k_reduce_split_k_kernel<float>, "prepare ASR q5k split_k reduce");

    bool use_tc = false;
    check_cuda(q5_k::detail::query_tc_kernel_supported<float, float>(use_tc), "query ASR q5k tensor core");
    if (use_tc) {
        preload_kernel(q5_k::detail::q5k_gemm_tc_kernel<float, float, 32, 64, 2, 4, false, true>,
                       "prepare ASR q5k tc32");
        preload_kernel(q5_k::detail::q5k_gemm_tc_kernel<float, float, 32, 64, 2, 4, true, true>,
                       "prepare ASR q5k tc32_sk");
        preload_kernel(q5_k::detail::q5k_gemm_tc_kernel<float, float, 128, 64, 4, 2, false, true>,
                       "prepare ASR q5k tc128");
        preload_kernel(q5_k::detail::q5k_gemm_tc_kernel<float, float, 128, 64, 4, 2, true, true>,
                       "prepare ASR q5k tc128_sk");
    } else {
        preload_kernel(q5_k::detail::q5k_gemm_kernel<float, float, 32, false>, "prepare ASR q5k gemm32");
        preload_kernel(q5_k::detail::q5k_gemm_kernel<float, float, 32, true>, "prepare ASR q5k gemm32_sk");
        preload_kernel(q5_k::detail::q5k_gemm_kernel<float, float, 64, false>, "prepare ASR q5k gemm64");
        preload_kernel(q5_k::detail::q5k_gemm_kernel<float, float, 64, true>, "prepare ASR q5k gemm64_sk");
    }
}

// The ASR worker owns one stream and one clip at a time. All intermediate features,
// attention caches and logits remain on the device through the entire decode loop.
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
    DeviceBuf pcm, features, bridge, scratch, ids;
    PinnedBuf upload, download;
    uint32_t default_prompt[prompt_len];
    int32_t eos = -1;
#if CUDART_VERSION >= 12040
    void* mapped_result = nullptr;
#else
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
        download.ensure((limit + 1) * sizeof(int32_t));
#if CUDART_VERSION >= 12040
        check_cuda(cudaHostGetDevicePointer(&mapped_result, download.ptr, 0), "map ASR result");
#endif
        preload_kernels();
        eos = static_cast<int32_t>(end);
        std::memcpy(default_prompt, prompt, sizeof(default_prompt));
        check_cuda(cudaStreamSynchronize(nullptr), "finish ASR weight uploads");
        // Favor ASR compute when competing with long LLM prefill and vision work.
        int greatest_priority = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(nullptr, &greatest_priority),
                   "query ASR stream priority range");
        cudaStream_t created = nullptr;
        check_cuda(cudaStreamCreateWithPriority(&created, cudaStreamNonBlocking, greatest_priority),
                   "create ASR stream");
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

    void submit(const uint8_t* audio, size_t bytes, const uint32_t* prompt, size_t n) {
        if (!stream || busy) throw std::runtime_error("ASR engine is not ready");
        check_prompt(prompt, n);
        if (!audio || (bytes & 1) || bytes < 2 * Mel::kHopLength || bytes > 2 * Mel::kMaxSamples) {
            throw std::invalid_argument("invalid ASR PCM16 length");
        }
        busy = true;
#if CUDART_VERSION < 12040
        checked = 0;
#endif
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
#if CUDART_VERSION >= 12040
        decoder.decode(stream, ids.as<int32_t>(), prompt_len, limit, eos);
        publish_tokens<<<1, 128, 0, stream>>>(decoder.state_ptr(), ids.as<int32_t>(),
                                             static_cast<int32_t*>(mapped_result));
        check_cuda(cudaGetLastError(), "publish ASR tokens");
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
        const uint32_t n = static_cast<uint32_t>(tokens[0]);
        if (n > limit) throw std::runtime_error("invalid ASR token count");
        std::memcpy(out, tokens + 1, n * sizeof(uint32_t));
        *count = n;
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
