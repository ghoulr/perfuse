#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen4 {

using fp16 = __half;

// ============================================================================
// Host-side on-demand reader for PLE n-gram embedding tables
// Supports legacy EXL3 single-file trellis tables and FITQ 2.0 sharded BF16
// tables (host-mmapped on demand, zero GPU table allocation).
// ============================================================================

struct NgramMappedFile {
    std::string path;
    const uint8_t* mapped = nullptr;
    size_t file_size = 0;

    NgramMappedFile() = default;
    NgramMappedFile(const NgramMappedFile&) = delete;
    NgramMappedFile& operator=(const NgramMappedFile&) = delete;
    NgramMappedFile(NgramMappedFile&& o) noexcept
        : path(std::move(o.path)), mapped(o.mapped), file_size(o.file_size) {
        o.mapped = nullptr;
        o.file_size = 0;
    }
    NgramMappedFile& operator=(NgramMappedFile&& o) noexcept {
        if (this != &o) {
            close();
            path = std::move(o.path);
            mapped = o.mapped;
            file_size = o.file_size;
            o.mapped = nullptr;
            o.file_size = 0;
        }
        return *this;
    }
    ~NgramMappedFile() { close(); }

    void close() {
        if (mapped && mapped != MAP_FAILED) {
            munmap(const_cast<uint8_t*>(mapped), file_size);
        }
        mapped = nullptr;
        file_size = 0;
    }
};

struct NgramShard {
    int index = 0;
    const uint8_t* data = nullptr;
    int64_t num_rows = 0;
    int64_t row_words = 0;
};

struct NgramTable {
    std::vector<NgramMappedFile> files;
    bool is_bf16 = false;
    bool finalized = false;

    int ngram_size = 0;
    int heads_per_ngram = 0;
    int num_heads = 0;
    int head_dim = 0;
    int row_words = 0;
    int bits_k = 0;
    int64_t eos_token_id = 0;
    int64_t total_rows = 0;

    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<int64_t> multipliers;
    std::vector<NgramShard> shards;
    std::vector<int64_t> shard_row_starts;
    DeviceBuf head_bias; // [num_heads, head_dim] fp16 (EXL3 only; empty for FITQ BF16)

    NgramTable() = default;
    NgramTable(const NgramTable&) = delete;
    NgramTable& operator=(const NgramTable&) = delete;
    ~NgramTable() { close(); }

    bool has_fitq_files() const { return !files.empty(); }

    void close() {
        shards.clear();
        shard_row_starts.clear();
        head_offsets.clear();
        head_vocab_sizes.clear();
        multipliers.clear();
        files.clear();
        head_bias.reset();
        is_bf16 = false;
        finalized = false;
        ngram_size = 0;
        heads_per_ngram = 0;
        num_heads = 0;
        head_dim = 0;
        row_words = 0;
        bits_k = 0;
        eos_token_id = 0;
        total_rows = 0;
    }

    static bool ends_with(const std::string& s, const char* suf) {
        size_t n = std::strlen(suf);
        return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
    }

    static void skip_ws(const char* s, size_t len, size_t& i) {
        while (i < len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_json_str(const char* s, size_t len, size_t& i) {
        skip_ws(s, len, i);
        if (i >= len || s[i] != '"') throw std::runtime_error("ngram safetensors: expected string");
        ++i;
        std::string out;
        while (i < len && s[i] != '"') {
            if (s[i] == '\\') {
                if (i + 1 >= len) throw std::runtime_error("ngram safetensors: unterminated escape");
                ++i;
                out.push_back(s[i++]);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= len || s[i] != '"') throw std::runtime_error("ngram safetensors: unterminated string");
        ++i;
        return out;
    }

    static int64_t parse_json_i64(const char* s, size_t len, size_t& i) {
        skip_ws(s, len, i);
        bool neg = false;
        if (i < len && s[i] == '-') { neg = true; ++i; }
        if (i >= len || s[i] < '0' || s[i] > '9') throw std::runtime_error("ngram safetensors: expected int");
        uint64_t u = 0;
        const uint64_t limit = neg
            ? (static_cast<uint64_t>(INT64_MAX) + 1ULL)
            : static_cast<uint64_t>(INT64_MAX);
        while (i < len && s[i] >= '0' && s[i] <= '9') {
            uint64_t d = static_cast<uint64_t>(s[i] - '0');
            if (u > (limit - d) / 10ULL) throw std::runtime_error("ngram safetensors: integer overflow");
            u = u * 10ULL + d;
            ++i;
        }
        if (neg) {
            return u == static_cast<uint64_t>(INT64_MAX) + 1ULL ? INT64_MIN : -static_cast<int64_t>(u);
        }
        return static_cast<int64_t>(u);
    }

    static void skip_json_value(const char* s, size_t len, size_t& i) {
        skip_ws(s, len, i);
        if (i >= len) throw std::runtime_error("ngram safetensors: unexpected EOF");
        if (s[i] == '"') { (void)parse_json_str(s, len, i); return; }
        if (s[i] == '{') {
            ++i;
            skip_ws(s, len, i);
            if (i < len && s[i] == '}') { ++i; return; }
            while (i < len) {
                (void)parse_json_str(s, len, i);
                skip_ws(s, len, i);
                if (i >= len || s[i] != ':') throw std::runtime_error("ngram safetensors: expected :");
                ++i;
                skip_json_value(s, len, i);
                skip_ws(s, len, i);
                if (i < len && s[i] == ',') { ++i; continue; }
                if (i < len && s[i] == '}') { ++i; return; }
                throw std::runtime_error("ngram safetensors: malformed object");
            }
            throw std::runtime_error("ngram safetensors: unterminated object");
        }
        if (s[i] == '[') {
            ++i;
            skip_ws(s, len, i);
            if (i < len && s[i] == ']') { ++i; return; }
            while (i < len) {
                skip_json_value(s, len, i);
                skip_ws(s, len, i);
                if (i < len && s[i] == ',') { ++i; continue; }
                if (i < len && s[i] == ']') { ++i; return; }
                throw std::runtime_error("ngram safetensors: malformed array");
            }
            throw std::runtime_error("ngram safetensors: unterminated array");
        }
        while (i < len && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') ++i;
    }

    static NgramMappedFile mmap_file(const std::string& path) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("failed to open ngram safetensors: " + path);
        struct FdGuard {
            int fd;
            ~FdGuard() { if (fd >= 0) ::close(fd); }
        } guard{fd};

        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) {
            throw std::runtime_error("invalid ngram safetensors file: " + path);
        }
        const size_t file_size = static_cast<size_t>(st.st_size);
        void* p = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            throw std::runtime_error("mmap failed for ngram safetensors: " + path);
        }
        NgramMappedFile out;
        out.path = path;
        out.mapped = static_cast<const uint8_t*>(p);
        out.file_size = file_size;

        uint64_t header_len = 0;
        std::memcpy(&header_len, out.mapped, sizeof(header_len));
        if (header_len == 0 || header_len > static_cast<uint64_t>(file_size - 8)) {
            throw std::runtime_error("invalid header length in ngram safetensors: " + path);
        }
        (void)madvise(p, file_size, MADV_RANDOM);
        return out;
    }

    struct TensorMeta {
        std::string dtype;
        std::vector<int64_t> shape;
        size_t start = 0;
        size_t end = 0;
    };

    template <typename KeepKey, typename OnTensor>
    static void parse_safetensors_header(
        const NgramMappedFile& file, KeepKey&& keep_key, OnTensor&& on_tensor
    ) {
        uint64_t header_len = 0;
        std::memcpy(&header_len, file.mapped, sizeof(header_len));
        const size_t hlen = static_cast<size_t>(header_len);
        const size_t data_offset = 8 + hlen;
        const size_t data_size = file.file_size - data_offset;
        const char* hdr = reinterpret_cast<const char*>(file.mapped + 8);

        size_t i = 0;
        skip_ws(hdr, hlen, i);
        if (i >= hlen || hdr[i] != '{') throw std::runtime_error("ngram header must start with {");
        ++i;
        skip_ws(hdr, hlen, i);
        if (i < hlen && hdr[i] == '}') {
            ++i;
            skip_ws(hdr, hlen, i);
            if (i != hlen) throw std::runtime_error("ngram header trailing garbage");
            return;
        }
        while (true) {
            std::string key = parse_json_str(hdr, hlen, i);
            skip_ws(hdr, hlen, i);
            if (i >= hlen || hdr[i] != ':') throw std::runtime_error("ngram header expected :");
            ++i;
            if (key == "__metadata__" || !keep_key(key)) {
                skip_json_value(hdr, hlen, i);
            } else {
                skip_ws(hdr, hlen, i);
                if (i >= hlen || hdr[i] != '{') throw std::runtime_error("ngram entry expected {");
                ++i;
                TensorMeta m;
                bool seen_dtype = false;
                bool seen_shape = false;
                bool seen_offsets = false;
                skip_ws(hdr, hlen, i);
                if (i < hlen && hdr[i] == '}') {
                    ++i;
                } else {
                    while (true) {
                        std::string f = parse_json_str(hdr, hlen, i);
                        skip_ws(hdr, hlen, i);
                        if (i >= hlen || hdr[i] != ':') throw std::runtime_error("ngram field expected :");
                        ++i;
                        if (f == "dtype") {
                            m.dtype = parse_json_str(hdr, hlen, i);
                            seen_dtype = true;
                        } else if (f == "shape") {
                            skip_ws(hdr, hlen, i);
                            if (i >= hlen || hdr[i] != '[') throw std::runtime_error("ngram shape expected [");
                            ++i;
                            skip_ws(hdr, hlen, i);
                            if (i < hlen && hdr[i] == ']') {
                                ++i;
                            } else {
                                while (true) {
                                    m.shape.push_back(parse_json_i64(hdr, hlen, i));
                                    skip_ws(hdr, hlen, i);
                                    if (i >= hlen) throw std::runtime_error("ngram shape unterminated");
                                    if (hdr[i] == ']') { ++i; break; }
                                    if (hdr[i] != ',') throw std::runtime_error("ngram shape expected , or ]");
                                    ++i;
                                }
                            }
                            seen_shape = true;
                        } else if (f == "data_offsets") {
                            skip_ws(hdr, hlen, i);
                            if (i >= hlen || hdr[i] != '[') throw std::runtime_error("ngram offsets expected [");
                            ++i;
                            int64_t s_off = parse_json_i64(hdr, hlen, i);
                            skip_ws(hdr, hlen, i);
                            if (i >= hlen || hdr[i] != ',') throw std::runtime_error("ngram offsets expected ,");
                            ++i;
                            int64_t e_off = parse_json_i64(hdr, hlen, i);
                            skip_ws(hdr, hlen, i);
                            if (i >= hlen || hdr[i] != ']') throw std::runtime_error("ngram offsets expected ]");
                            ++i;
                            if (s_off < 0 || e_off < s_off || static_cast<uint64_t>(e_off) > data_size) {
                                throw std::runtime_error("ngram tensor offset out of range: " + key);
                            }
                            m.start = static_cast<size_t>(s_off);
                            m.end = static_cast<size_t>(e_off);
                            seen_offsets = true;
                        } else {
                            skip_json_value(hdr, hlen, i);
                        }
                        skip_ws(hdr, hlen, i);
                        if (i >= hlen) throw std::runtime_error("ngram entry unterminated");
                        if (hdr[i] == '}') { ++i; break; }
                        if (hdr[i] != ',') throw std::runtime_error("ngram entry expected , or }");
                        ++i;
                    }
                }
                if (!seen_dtype || !seen_shape || !seen_offsets) {
                    throw std::runtime_error("incomplete ngram tensor metadata: " + key);
                }
                on_tensor(key, m, data_offset);
            }
            skip_ws(hdr, hlen, i);
            if (i >= hlen) throw std::runtime_error("ngram header unterminated");
            if (hdr[i] == '}') { ++i; break; }
            if (hdr[i] != ',') throw std::runtime_error("ngram header expected , or }");
            ++i;
        }
        skip_ws(hdr, hlen, i);
        if (i != hlen) throw std::runtime_error("ngram header trailing garbage");
    }

    static void check_nbytes(
        const std::string& name, size_t actual, const std::vector<int64_t>& shape, size_t elem_bytes
    ) {
        uint64_t numel = 1;
        for (int64_t d : shape) {
            if (d < 0) throw std::runtime_error("negative shape in ngram tensor: " + name);
            uint64_t ud = static_cast<uint64_t>(d);
            if (ud != 0 && numel > UINT64_MAX / ud) {
                throw std::runtime_error("shape overflow in ngram tensor: " + name);
            }
            numel *= ud;
        }
        if (numel > UINT64_MAX / elem_bytes || numel * elem_bytes != actual) {
            throw std::runtime_error("byte size mismatch in ngram tensor: " + name);
        }
    }

    static bool parse_nonneg_int(const std::string& s, size_t pos, size_t len, int& out) {
        if (len == 0 || (len > 1 && s[pos] == '0')) return false;
        uint64_t v = 0;
        for (size_t i = 0; i < len; ++i) {
            char c = s[pos + i];
            if (c < '0' || c > '9') return false;
            v = v * 10ULL + static_cast<uint64_t>(c - '0');
            if (v > static_cast<uint64_t>(INT_MAX)) return false;
        }
        out = static_cast<int>(v);
        return true;
    }

    static bool extract_fitq_ple_suffix(
        const std::string& key, int ple_layer_idx, std::string& out_suffix
    ) {
        const std::string tag = "layers." + std::to_string(ple_layer_idx) + ".ple.ple_embedding.";
        const std::string p_vl = "model.language_model." + tag;
        const std::string p_txt = "model." + tag;
        if (key.size() > p_vl.size() && key.compare(0, p_vl.size(), p_vl) == 0) {
            out_suffix = key.substr(p_vl.size());
            return true;
        }
        if (key.size() > p_txt.size() && key.compare(0, p_txt.size(), p_txt) == 0) {
            out_suffix = key.substr(p_txt.size());
            return true;
        }
        return false;
    }

    void init_geometry(int n_size, int h_per_ngram, int ple_dim, int64_t eos_id) {
        if (n_size < 2 || h_per_ngram <= 0 || ple_dim <= 0) {
            throw std::runtime_error("invalid PLE ngram dimensions");
        }
        int64_t heads = static_cast<int64_t>(n_size - 1) * static_cast<int64_t>(h_per_ngram);
        if (heads <= 0 || heads > ple_dim || (ple_dim % heads) != 0) {
            throw std::runtime_error("invalid PLE ngram head layout");
        }
        ngram_size = n_size;
        heads_per_ngram = h_per_ngram;
        num_heads = static_cast<int>(heads);
        head_dim = static_cast<int>(ple_dim / heads);
        eos_token_id = eos_id;
    }

    void finalize_shards(bool require_contiguous_indices) {
        std::sort(shards.begin(), shards.end(), [](const NgramShard& a, const NgramShard& b) {
            return a.index < b.index;
        });
        if (require_contiguous_indices) {
            const int64_t expected_rows = shards[0].num_rows;
            for (size_t i = 0; i < shards.size(); ++i) {
                if (static_cast<size_t>(shards[i].index) != i) {
                    throw std::runtime_error("ngram shards must be contiguous 0..N-1 without duplicates or gaps");
                }
                if (shards[i].num_rows != expected_rows) {
                    throw std::runtime_error("FITQ ngram shards must have equal row counts");
                }
            }
        }
        shard_row_starts.clear();
        shard_row_starts.push_back(0);
        total_rows = 0;
        for (const auto& sh : shards) {
            if (sh.row_words != row_words) throw std::runtime_error("inconsistent ngram shard row_words");
            if (sh.num_rows <= 0 || sh.num_rows > INT64_MAX - total_rows) {
                throw std::runtime_error("ngram shard row count overflow");
            }
            total_rows += sh.num_rows;
            shard_row_starts.push_back(total_rows);
        }
        for (int h = 0; h < num_heads; ++h) {
            if (head_vocab_sizes[h] <= 0) {
                throw std::runtime_error("non-positive ngram head_vocab_size");
            }
            if (head_offsets[h] < 0 || head_vocab_sizes[h] > total_rows ||
                head_offsets[h] > total_rows - head_vocab_sizes[h]) {
                throw std::runtime_error("ngram head_offsets/head_vocab_sizes exceed total_rows");
            }
        }
    }

    // Registers one unique FITQ 2.0 safetensors file containing .ple.ple_embedding. tensors.
    // Order independent across shards; finalized later via open_fitq().
    void add_fitq_file(const std::string& path) {
        if (finalized) {
            throw std::runtime_error("cannot add FITQ ngram file after finalize");
        }
        if (path.empty()) {
            throw std::runtime_error("empty FITQ ngram file path");
        }
        for (const auto& f : files) {
            if (f.path == path) return;
        }
        files.push_back(mmap_file(path));
    }

    // Finalizes FITQ 2.0 sharded native BF16 PLE n-gram tables from registered files.
    // Keeps all BF16 rows host-mmapped with zero GPU table allocation and no EXL3 fallback.
    void open_fitq(int ple_layer_idx, int n_size, int h_per_ngram, int ple_dim, int64_t eos_id) {
        if (finalized) {
            throw std::runtime_error("FITQ ngram table already finalized");
        }
        if (ple_layer_idx < 0) {
            throw std::runtime_error("invalid PLE layer index for FITQ ngram table");
        }
        if (files.empty()) {
            throw std::runtime_error("missing FITQ ngram table files");
        }
        try {
            init_geometry(n_size, h_per_ngram, ple_dim, eos_id);
            head_offsets.clear();
            head_vocab_sizes.clear();
            multipliers.clear();
            shards.clear();
            shard_row_starts.clear();
            head_bias.reset();
            is_bf16 = true;
            row_words = head_dim;
            bits_k = 0;

            auto load_i64 = [&](std::vector<int64_t>& dst, int expected_len,
                                const std::string& k, const TensorMeta& m,
                                const uint8_t* ptr, size_t nbytes) {
                if (!dst.empty()) throw std::runtime_error("duplicate FITQ " + k);
                if (m.dtype != "I64" || m.shape.size() != 1 || m.shape[0] != expected_len) {
                    throw std::runtime_error("invalid FITQ I64 tensor: " + k);
                }
                check_nbytes(k, nbytes, m.shape, sizeof(int64_t));
                dst.resize(static_cast<size_t>(expected_len));
                std::memcpy(dst.data(), ptr, nbytes);
            };
            static constexpr const char* kShardPrefix = "ngram_embedding.shard_";
            static constexpr const char* kShardTail = ".weight";
            const size_t shard_prefix_len = std::strlen(kShardPrefix);
            const size_t shard_tail_len = std::strlen(kShardTail);

            for (const auto& file : files) {
                size_t matched_in_file = 0;
                parse_safetensors_header(
                    file,
                    [](const std::string& k) {
                        return k.find(".ple.ple_embedding.") != std::string::npos;
                    },
                    [&](const std::string& k, const TensorMeta& m, size_t data_offset) {
                        std::string suffix;
                        if (!extract_fitq_ple_suffix(k, ple_layer_idx, suffix)) {
                            throw std::runtime_error("unexpected FITQ PLE ngram tensor prefix/layer: " + k);
                        }
                        ++matched_in_file;
                        const uint8_t* ptr = file.mapped + data_offset + m.start;
                        const size_t nbytes = m.end - m.start;

                        if (suffix == "ngram_heads_offsets") {
                            load_i64(head_offsets, num_heads, k, m, ptr, nbytes);
                        } else if (suffix == "ngram_heads_vocab_sizes") {
                            load_i64(head_vocab_sizes, num_heads, k, m, ptr, nbytes);
                        } else if (suffix == "layer_multipliers") {
                            load_i64(multipliers, ngram_size, k, m, ptr, nbytes);
                        } else if (suffix.size() > shard_prefix_len + shard_tail_len &&
                                   suffix.compare(0, shard_prefix_len, kShardPrefix) == 0 &&
                                   suffix.compare(suffix.size() - shard_tail_len, shard_tail_len, kShardTail) == 0) {
                            int sidx = 0;
                            const size_t num_len = suffix.size() - shard_prefix_len - shard_tail_len;
                            if (!parse_nonneg_int(suffix, shard_prefix_len, num_len, sidx)) {
                                throw std::runtime_error("invalid FITQ ngram shard index: " + k);
                            }
                            if (m.dtype != "BF16" || m.shape.size() != 2 ||
                                m.shape[0] <= 0 || m.shape[1] != head_dim) {
                                throw std::runtime_error("invalid FITQ BF16 ngram shard: " + k);
                            }
                            check_nbytes(k, nbytes, m.shape, sizeof(uint16_t));
                            shards.push_back(NgramShard{sidx, ptr, m.shape[0], m.shape[1]});
                        } else {
                            throw std::runtime_error("unsupported FITQ PLE ngram tensor: " + k);
                        }
                    });
                if (matched_in_file == 0) {
                    throw std::runtime_error("no FITQ PLE ngram tensors found in file: " + file.path);
                }
            }

            if (head_offsets.empty() || head_vocab_sizes.empty() || multipliers.empty() || shards.empty()) {
                throw std::runtime_error("incomplete FITQ PLE ngram table");
            }
            finalize_shards(/*require_contiguous_indices=*/true);
            finalized = true;
        } catch (...) {
            close();
            throw;
        }
    }

    // Legacy EXL3 quantized single-file ngram_embedding.safetensors loader.
    void open(const std::string& path, int n_size, int h_per_ngram, int ple_dim, int64_t eos_id) {
        close();
        try {
            init_geometry(n_size, h_per_ngram, ple_dim, eos_id);
            files.push_back(mmap_file(path));
            const auto& file = files[0];

            parse_safetensors_header(
                file,
                [](const std::string&) { return true; },
                [&](const std::string& k, const TensorMeta& m, size_t data_offset) {
                    const uint8_t* ptr = file.mapped + data_offset + m.start;
                    const size_t nbytes = m.end - m.start;
                    if (ends_with(k, ".head_offsets")) {
                        if (m.dtype != "I64" || m.shape.size() != 1 || m.shape[0] != num_heads)
                            throw std::runtime_error("invalid ngram head_offsets");
                        check_nbytes(k, nbytes, m.shape, sizeof(int64_t));
                        head_offsets.resize(num_heads);
                        std::memcpy(head_offsets.data(), ptr, nbytes);
                    } else if (ends_with(k, ".head_vocab_sizes")) {
                        if (m.dtype != "I64" || m.shape.size() != 1 || m.shape[0] != num_heads)
                            throw std::runtime_error("invalid ngram head_vocab_sizes");
                        check_nbytes(k, nbytes, m.shape, sizeof(int64_t));
                        head_vocab_sizes.resize(num_heads);
                        std::memcpy(head_vocab_sizes.data(), ptr, nbytes);
                    } else if (ends_with(k, ".layer_multipliers")) {
                        if (m.dtype != "I64" || m.shape.size() != 1 || m.shape[0] != ngram_size)
                            throw std::runtime_error("invalid ngram layer_multipliers");
                        check_nbytes(k, nbytes, m.shape, sizeof(int64_t));
                        multipliers.resize(ngram_size);
                        std::memcpy(multipliers.data(), ptr, nbytes);
                    } else if (ends_with(k, ".head_bias")) {
                        if (m.dtype != "F16" || m.shape.size() != 2 ||
                            m.shape[0] != num_heads || m.shape[1] != head_dim)
                            throw std::runtime_error("invalid ngram head_bias");
                        check_nbytes(k, nbytes, m.shape, sizeof(fp16));
                        head_bias.ensure(nbytes);
                        check_cuda(cudaMemcpy(head_bias.ptr, ptr, nbytes, cudaMemcpyHostToDevice),
                                   "upload ngram head_bias");
                    } else if (ends_with(k, ".trellis")) {
                        auto pos = k.rfind(".shard_");
                        int sidx = 0;
                        if (pos != std::string::npos) {
                            size_t pnum = pos + 7;
                            size_t pend = k.find('.', pnum);
                            if (pend == std::string::npos ||
                                !parse_nonneg_int(k, pnum, pend - pnum, sidx)) {
                                throw std::runtime_error("invalid ngram shard index: " + k);
                            }
                        }
                        if (m.dtype != "I16" || m.shape.size() != 2 || m.shape[0] <= 0 || m.shape[1] <= 1)
                            throw std::runtime_error("invalid ngram shard trellis: " + k);
                        check_nbytes(k, nbytes, m.shape, sizeof(uint16_t));
                        shards.push_back(NgramShard{sidx, ptr, m.shape[0], m.shape[1]});
                    }
                });

            if (head_offsets.empty() || head_vocab_sizes.empty() || multipliers.empty() ||
                !head_bias.ptr || shards.empty()) {
                throw std::runtime_error("incomplete ngram_embedding.safetensors");
            }
            row_words = static_cast<int>(shards[0].row_words);
            bits_k = (row_words - 1) * 16 / head_dim;
            if (bits_k <= 0 || bits_k > 8 || (row_words - 1) * 16 != head_dim * bits_k) {
                throw std::runtime_error("unsupported ngram trellis packing");
            }
            is_bf16 = false;
            finalize_shards(/*require_contiguous_indices=*/false);
            finalized = true;
        } catch (...) {
            close();
            throw;
        }
    }

    void gather_row(int64_t row_id, uint16_t* dst) const {
        if (row_id < 0 || row_id >= total_rows) {
            throw std::runtime_error("ngram row id out of range: " + std::to_string(row_id));
        }
        auto it = std::upper_bound(shard_row_starts.begin(), shard_row_starts.end(), row_id);
        size_t sidx = static_cast<size_t>(it - shard_row_starts.begin()) - 1;
        int64_t local_row = row_id - shard_row_starts[sidx];
        const size_t row_bytes = static_cast<size_t>(row_words) * sizeof(uint16_t);
        const uint8_t* src = shards[sidx].data + static_cast<size_t>(local_row) * row_bytes;
        std::memcpy(dst, src, row_bytes);
    }

    // Hashes [hist | seq_tokens] and writes T * num_heads rows into dst_packed
    // (packed EXL3 trellis words or raw BF16 elements when is_bf16 is true).
    // Updates hist to hold the trailing (ngram_size - 1) tokens of the sequence.
    void hash_and_gather_seq(
        const uint32_t* seq_tokens,
        int q_len,
        std::vector<int64_t>& hist,
        uint16_t* dst_packed
    ) const {
        if (!finalized) {
            throw std::runtime_error("ngram table is not finalized");
        }
        if (q_len < 0) {
            throw std::runtime_error("negative q_len in ngram lookup");
        }
        const int ctx = ngram_size - 1;
        if (hist.size() != static_cast<size_t>(ctx)) {
            throw std::runtime_error("invalid ngram history length");
        }
        std::vector<int64_t> buf(static_cast<size_t>(ctx + q_len));
        for (int i = 0; i < ctx; ++i) buf[i] = hist[i];
        for (int i = 0; i < q_len; ++i) buf[ctx + i] = static_cast<int64_t>(seq_tokens[i]);

        int prev_eos = -1;
        for (int p = 0; p < ctx + q_len; ++p) {
            if (p > 0 && buf[p - 1] == eos_token_id) prev_eos = p - 1;
            if (p >= ctx) {
                const int t_rel = p - ctx;
                const int seg_start = prev_eos + 1;
                uint64_t mixed = static_cast<uint64_t>(buf[p]) * static_cast<uint64_t>(multipliers[0]);
                for (int s = 1; s < ngram_size; ++s) {
                    int64_t src = (p - s >= seg_start && p - s >= 0) ? buf[p - s] : eos_token_id;
                    mixed ^= static_cast<uint64_t>(src) * static_cast<uint64_t>(multipliers[s]);
                    int lo = (s - 1) * heads_per_ngram;
                    for (int h = lo; h < lo + heads_per_ngram; ++h) {
                        int64_t m = static_cast<int64_t>(mixed) % head_vocab_sizes[h];
                        if (m < 0) m += head_vocab_sizes[h];
                        int64_t row_id = m + head_offsets[h];
                        gather_row(row_id, dst_packed + (static_cast<size_t>(t_rel) * num_heads + h) * row_words);
                    }
                }
            }
        }
        for (int i = 0; i < ctx; ++i) {
            hist[i] = buf[q_len + i];
        }
    }
};

__global__ void ple_bf16_to_fp16_kernel(
    const uint16_t* __restrict__ src_bf16, // [T * num_heads * head_dim] raw bf16 bits
    fp16* __restrict__ out_emb,            // [T * num_heads * head_dim] fp16
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        __nv_bfloat16_raw raw{src_bf16[i]};
        out_emb[i] = __float2half(__bfloat162float(__nv_bfloat16(raw)));
    }
}

inline void launch_ple_bf16_to_fp16(
    cudaStream_t stream,
    const uint16_t* src_bf16,
    fp16* out_emb,
    size_t n
) {
    if (n == 0) return;
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    ple_bf16_to_fp16_kernel<<<blocks, 256, 0, stream>>>(src_bf16, out_emb, n);
    check_cuda(cudaGetLastError(), "ple_bf16_to_fp16_kernel");
}

} // namespace qwen4
