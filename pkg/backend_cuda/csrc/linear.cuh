#pragma once

struct LoadedWeight {
    DeviceBuf buf;
    std::vector<int64_t> shape;
};

struct Projection {
    std::string name;
    int64_t outputs;
};

// A logical projection group. Only the loader decides whether to pack its
// members. A tied output head borrows the embedding table for the model lifetime.
struct Linear {
    int inputs = 0;
    int outputs = 0;
    DeviceBuf weight;
    const __nv_bfloat16* dense = nullptr;
    Fp8Matrix fp8;
};

struct CudaLayerWeights {
    DeviceBuf input_layernorm;
    DeviceBuf q_norm;
    DeviceBuf k_norm;
    DeviceBuf post_attention_layernorm;
    Linear qkv;
    Linear o;
    Linear gate_up;
    Linear down;
};
