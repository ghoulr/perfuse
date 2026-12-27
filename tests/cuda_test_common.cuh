#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace perfuse_test {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

inline uint16_t half_to_bits(__half h) { return static_cast<__half_raw>(h).x; }
inline __half bits_to_half(uint16_t u) { return __half(__half_raw{u}); }
inline uint16_t bf16_to_bits(__nv_bfloat16 b) { return static_cast<__nv_bfloat16_raw>(b).x; }
inline __nv_bfloat16 bits_to_bf16(uint16_t u) { return __nv_bfloat16(__nv_bfloat16_raw{u}); }

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void reset() {
        if (ptr) { cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) { check_cuda(cudaMalloc(&ptr, n), "cudaMalloc"); bytes = n; }
    }
    template <typename T>
    void upload(const std::vector<T>& v, cudaStream_t s = nullptr) {
        size_t n = v.size() * sizeof(T);
        if (n > bytes) alloc(n);
        if (n > 0) check_cuda(cudaMemcpyAsync(ptr, v.data(), n, cudaMemcpyHostToDevice, s), "upload");
    }
    template <typename T>
    std::vector<T> download(size_t count, cudaStream_t s = nullptr) const {
        std::vector<T> out(count);
        if (count > 0) {
            check_cuda(cudaMemcpyAsync(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, s), "download");
            check_cuda(cudaStreamSynchronize(s), "sync download");
        }
        return out;
    }
    template <typename T>
    T* as() const { return reinterpret_cast<T*>(ptr); }
};

#ifdef PERFUSE_CUDA_KV_CACHE_FP16
inline std::string last_api_error() {
    char buf[512] = {};
    uint64_t n = perfuse_cuda_last_error(reinterpret_cast<uint8_t*>(buf), sizeof(buf) - 1);
    return std::string(buf, static_cast<size_t>(std::min<uint64_t>(n, sizeof(buf) - 1)));
}

inline void require_api(int32_t rc, const std::string& what) {
    if (rc != 0) {
        throw std::runtime_error("API FAILED (" + what + "): " + last_api_error());
    }
}

inline void write_synthetic_ngram_file(const std::string& dir, int ngram_size, int heads_per_ngram, int ple_dim) {
    const int num_heads = (ngram_size - 1) * heads_per_ngram;
    const int head_dim = ple_dim / num_heads;
    const int vocab_per_head = 64;
    const int total_rows = num_heads * vocab_per_head;
    const int bits_k = 4;
    const int row_words = 1 + (head_dim * bits_k) / 16;

    std::vector<int64_t> head_offsets(num_heads), head_vocab_sizes(num_heads, vocab_per_head);
    for (int h = 0; h < num_heads; ++h) head_offsets[h] = static_cast<int64_t>(h) * vocab_per_head;
    std::vector<int64_t> mults(ngram_size);
    for (int i = 0; i < ngram_size; ++i) mults[i] = 1315423911LL + i * 2654435761LL;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> head_bias(static_cast<size_t>(num_heads) * head_dim);
    for (auto& b : head_bias) b = half_to_bits(__float2half(dist(rng)));
    std::vector<uint16_t> trellis(static_cast<size_t>(total_rows) * row_words);
    for (int r = 0; r < total_rows; ++r) {
        trellis[static_cast<size_t>(r) * row_words + 0] = half_to_bits(__float2half(0.05f));
        for (int w = 1; w < row_words; ++w) {
            trellis[static_cast<size_t>(r) * row_words + w] = static_cast<uint16_t>(rng() & 0xFFFFu);
        }
    }

    struct Entry { std::string name, dtype; std::vector<int64_t> shape; const uint8_t* data; size_t bytes; };
    std::vector<Entry> entries = {
        {"ngram.head_offsets",      "I64", {num_heads}, reinterpret_cast<const uint8_t*>(head_offsets.data()), head_offsets.size() * 8},
        {"ngram.head_vocab_sizes",  "I64", {num_heads}, reinterpret_cast<const uint8_t*>(head_vocab_sizes.data()), head_vocab_sizes.size() * 8},
        {"ngram.layer_multipliers", "I64", {ngram_size}, reinterpret_cast<const uint8_t*>(mults.data()), mults.size() * 8},
        {"ngram.head_bias",         "F16", {num_heads, head_dim}, reinterpret_cast<const uint8_t*>(head_bias.data()), head_bias.size() * 2},
        {"ngram.shard_0.trellis",   "I16", {total_rows, row_words}, reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * 2},
    };

    std::string hdr = "{";
    size_t offset = 0;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (i) hdr += ",";
        hdr += "\"" + entries[i].name + "\":{\"dtype\":\"" + entries[i].dtype + "\",\"shape\":[";
        for (size_t j = 0; j < entries[i].shape.size(); ++j) {
            if (j) hdr += ",";
            hdr += std::to_string(entries[i].shape[j]);
        }
        hdr += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + entries[i].bytes) + "]}";
        offset += entries[i].bytes;
    }
    hdr += "}";

    std::string path = dir + "/ngram_embedding.safetensors";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    require(f.good(), "failed to create synthetic ngram_embedding.safetensors at " + path);
    uint64_t hlen = hdr.size();
    f.write(reinterpret_cast<const char*>(&hlen), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& e : entries) {
        f.write(reinterpret_cast<const char*>(e.data), static_cast<std::streamsize>(e.bytes));
    }
    f.close();
}
#endif

} // namespace perfuse_test
