#pragma once

#include "gpu_compat.cuh"

struct LoadedWeight {
    DeviceBuf buf;
    std::vector<int64_t> shape;
    uint32_t dtype = 0;
    uint32_t marker = 0;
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
    std::vector<exl3::Matrix> quantized;
    lora::Group adapters;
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
