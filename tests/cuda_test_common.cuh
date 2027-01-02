#pragma once

#include "gpu_compat.cuh"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

extern "C" int32_t perfuse_cuda_qwen4_test_configure_hidden_export(uint64_t, uint64_t);
extern "C" int32_t perfuse_cuda_qwen4_test_copy_exported_hidden(uint64_t, uint32_t, uint16_t*, size_t, uint32_t*);

namespace perfuse_test {

inline void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

inline bool gpu_supports_fp8() {
#if defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    int dev = 0, major = 0, minor = 0;
    check_cuda(cudaGetDevice(&dev), "fp8 test device");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "fp8 test cc major");
    check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev), "fp8 test cc minor");
    return major > 8 || (major == 8 && minor >= 9);
#endif
}

inline void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("FAILED: " + msg);
}

inline uint16_t half_to_bits(__half h) {
    uint16_t u;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}
inline __half bits_to_half(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return h;
}
inline uint16_t bf16_to_bits(__nv_bfloat16 b) {
    uint16_t u;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}
inline __nv_bfloat16 bits_to_bf16(uint16_t u) {
    __nv_bfloat16 b;
    std::memcpy(&b, &u, sizeof(b));
    return b;
}

struct DevBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& other) noexcept { *this = std::move(other); }
    DevBuf& operator=(DevBuf&& other) noexcept {
        std::swap(ptr, other.ptr);
        std::swap(bytes, other.bytes);
        return *this;
    }
    void reset() {
        if (ptr) { (void)cudaFree(ptr); ptr = nullptr; bytes = 0; }
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) { check_cuda(cudaMalloc(&ptr, n), "cudaMalloc"); bytes = n; }
    }
    void ensure(size_t n) { if (n > bytes) alloc(n); }
    template <typename T>
    void upload(const std::vector<T>& v, cudaStream_t s = nullptr) {
        size_t n = v.size() * sizeof(T);
        ensure(n);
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

inline void load_synthetic_exl3_weight(
    uint64_t handle, std::mt19937& rng, const std::string& name,
    int64_t in_dim, int64_t out_dim, int64_t words = 32, bool zero = false
) {
    std::vector<int64_t> tshape = {in_dim / 16, out_dim / 16, words};
    std::vector<uint16_t> trellis(static_cast<size_t>((in_dim / 16) * (out_dim / 16) * words));
    if (!zero) for (auto& w : trellis) w = static_cast<uint16_t>(rng() & 0xFFFFu);
    std::string tname = name + ".trellis";
    require_api(perfuse_cuda_load_weight(
        handle, reinterpret_cast<const uint8_t*>(tname.data()), tname.size(),
        6u, tshape.data(), tshape.size(), reinterpret_cast<const uint8_t*>(trellis.data()), trellis.size() * 2),
        "load_exl3 trellis " + name);

    std::vector<uint16_t> suh(static_cast<size_t>(in_dim)), svh(static_cast<size_t>(out_dim));
    if (!zero) {
        for (auto& v : suh) v = half_to_bits(__float2half((rng() & 1) ? 0.25f : -0.25f));
        for (auto& v : svh) v = half_to_bits(__float2half((rng() & 1) ? 0.15f : -0.15f));
    }
    int64_t in_s = in_dim, out_s = out_dim;
    std::string suname = name + ".suh", svname = name + ".svh";
    require_api(perfuse_cuda_load_weight(
        handle, reinterpret_cast<const uint8_t*>(suname.data()), suname.size(),
        1u, &in_s, 1, reinterpret_cast<const uint8_t*>(suh.data()), suh.size() * 2),
        "load_exl3 suh " + name);
    require_api(perfuse_cuda_load_weight(
        handle, reinterpret_cast<const uint8_t*>(svname.data()), svname.size(),
        1u, &out_s, 1, reinterpret_cast<const uint8_t*>(svh.data()), svh.size() * 2),
        "load_exl3 svh " + name);

    uint32_t marker = 0x83dcd12du;
    std::string mname = name + ".mul1";
    require_api(perfuse_cuda_load_weight(
        handle, reinterpret_cast<const uint8_t*>(mname.data()), mname.size(),
        8u, nullptr, 0, reinterpret_cast<const uint8_t*>(&marker), sizeof(marker)),
        "load_exl3 mul1 " + name);
}
#endif

} // namespace perfuse_test

namespace perfuse_test {

struct MappedPinnedBuf {
    void* host = nullptr;
    void* dev = nullptr;

    MappedPinnedBuf() = default;
    ~MappedPinnedBuf() { if (host && cudaFreeHost(host) != cudaSuccess) std::terminate(); }
    MappedPinnedBuf(const MappedPinnedBuf&) = delete;
    MappedPinnedBuf& operator=(const MappedPinnedBuf&) = delete;

    void alloc(size_t bytes) {
        require(!host, "mapped buffer already allocated");
        if (!bytes) return;
        check_cuda(cudaHostAlloc(&host, bytes, cudaHostAllocMapped), "cudaHostAllocMapped");
        check_cuda(cudaHostGetDevicePointer(&dev, host, 0), "cudaHostGetDevicePointer");
    }
};

} // namespace perfuse_test
