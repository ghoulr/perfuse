#pragma once

#include "cuda_test_common.cuh"
#include <charconv>
#include <string_view>

namespace perfuse_test {

struct SafetensorEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

struct JsonCursor {
    const std::string& s;
    size_t i = 0;

    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
    }

    char peek() {
        skip_ws();
        require(i < s.size(), "unexpected EOF in safetensors JSON header");
        return s[i];
    }

    void expect(char c) {
        skip_ws();
        require(i < s.size() && s[i] == c, std::string("expected '") + c + "' in JSON header");
        ++i;
    }

    uint32_t hex_quad() {
        require(s.size() - i >= 4, "truncated Unicode escape in JSON");
        uint32_t value = 0;
        const char* end = s.data() + i + 4;
        auto result = std::from_chars(s.data() + i, end, value, 16);
        require(result.ptr == end && result.ec == std::errc{}, "invalid Unicode escape in JSON");
        i += 4;
        return value;
    }

    void append_unicode(std::string& out) {
        uint32_t cp = hex_quad();
        if (cp >= 0xd800 && cp <= 0xdbff) {
            require(s.compare(i, 2, "\\u") == 0, "missing low surrogate in JSON");
            i += 2;
            const uint32_t low = hex_quad();
            require(low >= 0xdc00 && low <= 0xdfff, "invalid low surrogate in JSON");
            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
        }
        require(cp < 0xdc00 || cp > 0xdfff, "unpaired low surrogate in JSON");
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
            return;
        }
        const int shift = cp < 0x800 ? 6 : cp < 0x10000 ? 12 : 18;
        const int prefix = shift == 6 ? 0xc0 : shift == 12 ? 0xe0 : 0xf0;
        out.push_back(static_cast<char>(prefix | (cp >> shift)));
        for (int bit = shift - 6; bit >= 0; bit -= 6)
            out.push_back(static_cast<char>(0x80 | ((cp >> bit) & 63)));
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (i < s.size() && s[i] != '"') {
            const char c = s[i++];
            require(static_cast<unsigned char>(c) >= 0x20, "control character in JSON string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            require(i < s.size(), "unterminated escape in JSON");
            const char escape = s[i++];
            if (escape == 'u') {
                append_unicode(out);
            } else {
                const auto index = std::string_view("\"\\/bfnrt").find(escape);
                require(index != std::string_view::npos, "invalid escape in JSON");
                out.push_back("\"\\/\b\f\n\r\t"[index]);
            }
        }
        expect('"');
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        require(i > start, "expected integer in JSON");
        return std::stoll(s.substr(start, i - start));
    }

    void skip_value() {
        char c = peek();
        if (c == '"') {
            parse_string();
        } else if (c == '{') {
            expect('{');
            if (peek() == '}') { expect('}'); return; }
            while (true) {
                parse_string();
                expect(':');
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect('}');
                break;
            }
        } else if (c == '[') {
            expect('[');
            if (peek() == ']') { expect(']'); return; }
            while (true) {
                skip_value();
                if (peek() == ',') { expect(','); continue; }
                expect(']');
                break;
            }
        } else {
            while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
                   s[i] != ' ' && s[i] != '\n' && s[i] != '\r' && s[i] != '\t') {
                ++i;
            }
        }
    }
};

inline std::vector<SafetensorEntry> parse_safetensors_header(const std::string& path, uint64_t& data_start_offset) {
    std::ifstream f(path, std::ios::binary);
    require(f.good(), "failed to open safetensors: " + path);
    uint64_t header_len = 0;
    f.read(reinterpret_cast<char*>(&header_len), 8);
    require(f.good() && header_len > 0 && header_len < (64ULL << 20), "invalid safetensors header_len");
    std::string hdr(static_cast<size_t>(header_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(header_len));
    require(f.good(), "failed to read safetensors header");
    data_start_offset = 8ULL + header_len;

    JsonCursor cur{hdr, 0};
    cur.expect('{');
    std::vector<SafetensorEntry> entries;
    if (cur.peek() == '}') return entries;
    while (true) {
        std::string key = cur.parse_string();
        cur.expect(':');
        if (key == "__metadata__") {
            cur.skip_value();
        } else {
            SafetensorEntry e;
            e.name = key;
            cur.expect('{');
            while (true) {
                std::string field = cur.parse_string();
                cur.expect(':');
                if (field == "dtype") {
                    e.dtype = cur.parse_string();
                } else if (field == "shape") {
                    cur.expect('[');
                    if (cur.peek() != ']') {
                        while (true) {
                            e.shape.push_back(cur.parse_int());
                            if (cur.peek() == ',') { cur.expect(','); continue; }
                            break;
                        }
                    }
                    cur.expect(']');
                } else if (field == "data_offsets") {
                    cur.expect('[');
                    e.off_begin = static_cast<uint64_t>(cur.parse_int());
                    cur.expect(',');
                    e.off_end = static_cast<uint64_t>(cur.parse_int());
                    cur.expect(']');
                } else {
                    cur.skip_value();
                }
                if (cur.peek() == ',') { cur.expect(','); continue; }
                cur.expect('}');
                break;
            }
            entries.push_back(std::move(e));
        }
        if (cur.peek() == ',') { cur.expect(','); continue; }
        cur.expect('}');
        break;
    }
    return entries;
}

} // namespace perfuse_test
