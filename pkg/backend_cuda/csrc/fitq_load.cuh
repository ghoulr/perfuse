#pragma once

// FITQ 2.0 weight descriptor registry, backend-owned buffer store, and load-time
// materialization helpers. Included inside the anonymous namespace of perfuse_cuda_ops.cu.
namespace fitq_load {

inline bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::strlen(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// Classifies FITQ raw part tensors stored verbatim without float conversion.
inline bool classify_raw_part(const std::string& name, uint32_t dtype_code, size_t& elem_bytes) {
    if (ends_with(name, ".streams") || ends_with(name, ".out_signs") || ends_with(name, ".signs")) {
        if (dtype_code != 9u) throw std::runtime_error("FITQ packed/sign tensor must be U32: " + name);
        elem_bytes = sizeof(uint32_t);
        return true;
    }
    if (ends_with(name, ".s_row")) {
        if (dtype_code != 2u) throw std::runtime_error("FITQ s_row tensor must be F32: " + name);
        elem_bytes = sizeof(float);
        return true;
    }
    if (ends_with(name, ".q")) {
        if (dtype_code != 5u) throw std::runtime_error("FITQ quantized byte tensor must be U8: " + name);
        elem_bytes = sizeof(uint8_t);
        return true;
    }
    if (ends_with(name, ".scales")) {
        if (dtype_code != 1u) throw std::runtime_error("FITQ scales tensor must be F16: " + name);
        elem_bytes = sizeof(__half);
        return true;
    }
    return false;
}

// Only fixed HC mixers, PLE projections, and vision weights materialize via
// fitq::materialize; int8row embeddings stay compressed on GPU, and large
// linears, lm_head, and routed experts stay packed.
inline bool is_materializable_key(const std::string& key) {
    if (key.rfind("model.visual.", 0) == 0) return true;
    if ((ends_with(key, ".input_mix_weight_down.weight") || ends_with(key, ".input_mix_weight_up.weight")) &&
        key.find("hyper_connection") != std::string::npos) {
        return true;
    }
    return ends_with(key, ".ple.key_proj.weight") || ends_with(key, ".ple.value_proj.weight");
}

struct MatrixDesc {
    std::string sign; // sign_in + ".signs" when rot_in > 1, else empty
    int inputs = 0, outputs = 0, words = 0, rot_in = 1, rot_out = 1;
    float unit = 1.0f;
};

struct Store {
    std::unordered_map<std::string, MatrixDesc> descs;
    std::unordered_map<std::string, DeviceBuf> signs; // shared input signs, valid across graph lifetime
    std::vector<DeviceBuf> owned_bufs;                // persistent data/scales/out_signs buffers

    bool has_matrix(const std::string& key) const { return descs.count(key) != 0; }

    void register_matrix(const std::string& name, const std::string& sign,
                         uint32_t inputs, uint32_t outputs, uint32_t words,
                         uint32_t rot_in, uint32_t rot_out, float unit) {
        if (name.empty() || descs.count(name)) {
            throw std::runtime_error("empty or duplicate FITQ matrix descriptor: " + name);
        }
        if (!inputs || !outputs || inputs > static_cast<uint32_t>(INT_MAX) ||
            outputs > static_cast<uint32_t>(INT_MAX) || (inputs % 16u) || (outputs % 16u)) {
            throw std::runtime_error("FITQ matrix dimensions must be positive multiples of 16: " + name);
        }
        if (fitq::centre(static_cast<int>(words)) <= 0.0f) {
            throw std::runtime_error("unsupported FITQ words (" + std::to_string(words) + "): " + name);
        }
        if (!rot_in || (rot_in & (rot_in - 1u)) || (inputs % rot_in) ||
            !rot_out || (rot_out & (rot_out - 1u)) || (outputs % rot_out)) {
            throw std::runtime_error("invalid FITQ rotation factors: " + name);
        }
        if (rot_in > 1u ? (sign.empty() || !ends_with(sign, ".signs")) : !sign.empty()) {
            throw std::runtime_error("invalid FITQ sign key for rotation: " + name);
        }
        if (!std::isfinite(unit) || !(unit > 0.0f) || (words == 64u && unit != 1.0f)) {
            throw std::runtime_error("invalid FITQ unit: " + name);
        }
        descs.emplace(name, MatrixDesc{sign, static_cast<int>(inputs), static_cast<int>(outputs),
                                       static_cast<int>(words), static_cast<int>(rot_in),
                                       static_cast<int>(rot_out), unit});
    }

    struct Resolved {
        fitq::View view{};
        DeviceBuf data, scales, out_signs;
    };

    template <typename State>
    Resolved resolve(State& st, const std::string& key, int inputs, int outputs, bool for_vision_materialize) {
        auto dit = descs.find(key);
        if (dit == descs.end()) throw std::runtime_error("missing FITQ matrix descriptor: " + key);
        const MatrixDesc desc = dit->second;
        if (desc.inputs != inputs || desc.outputs != outputs) {
            throw std::runtime_error("FITQ matrix shape mismatch: " + key);
        }
        // Only Qwen4 native linear rotations (128/128, 128/1) and vision materialize (128/1, 16/1) are supported.
        const bool rot_ok = for_vision_materialize
            ? ((desc.rot_in == 128 || desc.rot_in == 16) && desc.rot_out == 1)
            : (desc.rot_in == 128 && (desc.rot_out == 128 || desc.rot_out == 1));
        if (!rot_ok) {
            throw std::runtime_error("unsupported FITQ rotation (" + std::to_string(desc.rot_in) + "/" +
                                     std::to_string(desc.rot_out) + "): " + key);
        }

        const bool plain8 = (desc.words == 64);
        if (st.raw_weights.count(key + (plain8 ? ".streams" : ".q"))) {
            throw std::runtime_error("conflicting FITQ payload part: " + key);
        }
        if (desc.rot_out == 1 && st.raw_weights.count(key + ".out_signs")) {
            throw std::runtime_error("unexpected out_signs for unrotated FITQ output: " + key);
        }

        Resolved r;
        r.data = plain8
            ? st.take_weight(key + ".q", {outputs, inputs}, 5u)
            : st.take_weight(key + ".streams", {inputs / 16, outputs / 16, desc.words}, 9u);
        r.scales = st.take_weight(key + ".s_row", {outputs}, 2u);

        const int64_t in_words = (static_cast<int64_t>(inputs) + 31) / 32;
        const uint32_t* in_signs_ptr = nullptr;
        auto sit = signs.find(desc.sign);
        if (sit != signs.end()) {
            if (sit->second.bytes != static_cast<size_t>(in_words) * sizeof(uint32_t)) {
                throw std::runtime_error("FITQ shared sign size mismatch: " + desc.sign);
            }
            in_signs_ptr = sit->second.as<uint32_t>();
        } else {
            DeviceBuf sbuf = st.take_weight(desc.sign, {in_words}, 9u);
            in_signs_ptr = sbuf.as<uint32_t>();
            signs.emplace(desc.sign, std::move(sbuf));
        }

        if (desc.rot_out > 1) {
            r.out_signs = st.take_weight(key + ".out_signs", {(static_cast<int64_t>(outputs) + 31) / 32}, 9u);
        }

        r.view = {r.data.ptr, r.scales.as<float>(), in_signs_ptr, r.out_signs.as<uint32_t>(),
                  desc.inputs, desc.outputs, desc.words, desc.rot_in, desc.rot_out, desc.unit};
        descs.erase(dit);
        return r;
    }

    template <typename State>
    exl3::Matrix load_matrix(State& st, const Projection& part, int inputs) {
        if (inputs <= 0 || part.outputs <= 0 || part.outputs > INT_MAX) {
            throw std::runtime_error("invalid FITQ projection dimensions: " + part.name);
        }
        const std::string key = (ends_with(part.name, ".gate_up") || ends_with(part.name, ".down"))
            ? part.name : (part.name + ".weight");
        Resolved r = resolve(st, key, inputs, static_cast<int>(part.outputs), false);
        owned_bufs.push_back(std::move(r.data));
        owned_bufs.push_back(std::move(r.scales));
        if (r.out_signs.ptr) owned_bufs.push_back(std::move(r.out_signs));

        exl3::Matrix m{};
        m.outputs = static_cast<int>(part.outputs);
        m.fitq = r.view;
        return m;
    }

    template <typename State>
    DeviceBuf materialize_matrix(State& st, const std::string& key, int rows, int cols, bool as_bf16) {
        if (!is_materializable_key(key)) {
            throw std::runtime_error("refusing to materialize packed FITQ weight: " + key);
        }
        Resolved r = resolve(st, key, cols, rows, as_bf16);
        DeviceBuf out;
        out.ensure(static_cast<size_t>(rows) * static_cast<size_t>(cols) *
                   (as_bf16 ? sizeof(__nv_bfloat16) : sizeof(__half)));
        if (as_bf16) fitq::materialize<__nv_bfloat16>(st.stream, r.view, out.as<__nv_bfloat16>());
        else fitq::materialize<__half>(st.stream, r.view, out.as<__half>());
        // Two-pass materialization already drains the stream before freeing its workspace.
        if (r.view.rot_out == 1) check_cuda(cudaStreamSynchronize(st.stream), "sync fitq::materialize");
        return out;
    }

    void clear_staging() { descs.clear(); }
    void clear_all() { descs.clear(); owned_bufs.clear(); signs.clear(); }
};

} // namespace fitq_load
