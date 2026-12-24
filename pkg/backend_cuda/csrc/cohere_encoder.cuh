#pragma once

// Native CUDA encoder for Cohere Transcribe 2.0 (GGUF Q5_K + FP32 activations).
//
// Designed to be included inside perfuse_cuda_ops.cu's anonymous namespace,
// after q5_k.cuh (global), check_cuda(), and DeviceBuf are defined.
// No system headers are included here.
namespace cohere {

namespace enc_detail {

constexpr int kNumLayers = 48;
constexpr int kNumMels = 128;
constexpr int kMaxFrames = 3500;
constexpr int kMaxT1 = (kMaxFrames + 1) / 2; // 1750
constexpr int kMaxT2 = (kMaxT1 + 1) / 2;     // 875
constexpr int kSubChannels = 256;
constexpr size_t kScratchHalfElems = static_cast<size_t>(kMaxT2) * 32u * kSubChannels;
constexpr size_t kScratchBytes = kScratchHalfElems * 2u * sizeof(float);
constexpr int kPreOutInputs = 4096; // 256 * 16
constexpr int kDModel = 1280;
constexpr int kNumHeads = 8;
constexpr int kHeadDim = 160;
constexpr int kFfnDim = 3840;
constexpr int kConvKernel = 9;
constexpr int kBridgeDim = 1024;

constexpr float kRmsNormEps = 2.441406243836042e-10f;
constexpr float kBnEps = 1e-5f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kFfResidualScale = 0.5f;
constexpr float kAttnScale = 0.07905694150420949f; // 1.0f / sqrtf(160.0f)

__device__ __forceinline__ float enc_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float enc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float enc_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Fused enc.pre.conv.0 (3x3 s2 p1, 1->256, bias + SiLU) and
// enc.pre.conv.2 (depthwise 3x3 s2 p1, 256, bias, no activation).
// Input:  mel [frames, 128] row-major.
// Output: out [T2, 32, 256] row-major (channels last).
__global__ void enc_pre_conv02_kernel(
    const float* __restrict__ mel,
    int frames,
    int t1_len,
    int t2_len,
    const float* __restrict__ w0,
    const float* __restrict__ b0,
    const float* __restrict__ w2,
    const float* __restrict__ b2,
    float* __restrict__ out) {
    constexpr int kT2Tile = 4;
    constexpr int kF2Tile = 8;
    constexpr int kCTile = 16;
    constexpr int kT1Tile = kT2Tile * 2 + 1; // 9
    constexpr int kF1Tile = kF2Tile * 2 + 1; // 17
    constexpr int kSpatial1 = kT1Tile * kF1Tile; // 153
    constexpr int kSpatial2 = kT2Tile * kF2Tile; // 32

    __shared__ float s_c0[kT1Tile][kF1Tile][kCTile];

    const int lc = threadIdx.x & (kCTile - 1);
    const int sp = threadIdx.x >> 4; // 0..15
    const int c_base = static_cast<int>(blockIdx.x) * kCTile;
    const int f2_base = static_cast<int>(blockIdx.y) * kF2Tile;
    const int t2_base = static_cast<int>(blockIdx.z) * kT2Tile;
    const int c = c_base + lc;

    float rw0[9];
    const float* w0_c = w0 + c * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        rw0[i] = w0_c[i];
    }
    const float rb0 = b0[c];

    const int t1_origin = t2_base * 2 - 1;
    const int f1_origin = f2_base * 2 - 1;

    for (int s = sp; s < kSpatial1; s += 16) {
        const int lt1 = s / kF1Tile;
        const int lf1 = s - lt1 * kF1Tile;
        const int t1 = t1_origin + lt1;
        const int f1 = f1_origin + lf1;
        float val = 0.0f;
        if (t1 >= 0 && t1 < t1_len && f1 >= 0 && f1 < 64) {
            float acc = rb0;
            const int t0_base = t1 * 2 - 1;
            const int f0_base = f1 * 2 - 1;
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                const int t0 = t0_base + kt;
                if (t0 >= 0 && t0 < frames) {
                    const float* mel_row = mel + static_cast<size_t>(t0) * kNumMels;
                    #pragma unroll
                    for (int kf = 0; kf < 3; ++kf) {
                        const int f0 = f0_base + kf;
                        if (f0 >= 0 && f0 < kNumMels) {
                            acc = fmaf(mel_row[f0], rw0[kt * 3 + kf], acc);
                        }
                    }
                }
            }
            val = enc_silu(acc);
        }
        s_c0[lt1][lf1][lc] = val;
    }

    __syncthreads();

    float rw2[9];
    const float* w2_c = w2 + c * 9;
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        rw2[i] = w2_c[i];
    }
    const float rb2 = b2[c];

    for (int s = sp; s < kSpatial2; s += 16) {
        const int lt2 = s / kF2Tile;
        const int lf2 = s - lt2 * kF2Tile;
        const int t2 = t2_base + lt2;
        if (t2 < t2_len) {
            const int f2 = f2_base + lf2;
            float acc2 = rb2;
            #pragma unroll
            for (int kt = 0; kt < 3; ++kt) {
                #pragma unroll
                for (int kf = 0; kf < 3; ++kf) {
                    acc2 = fmaf(s_c0[lt2 * 2 + kt][lf2 * 2 + kf][lc], rw2[kt * 3 + kf], acc2);
                }
            }
            out[(static_cast<size_t>(t2) * 32 + f2) * kSubChannels + c] = acc2;
        }
    }
}

// Pointwise 1x1 conv (256 -> 256) + bias + SiLU via register-tiled FP32 GEMM.
// Input:  x [rows, 256] row-major, w [256, 256] row-major (w[oc, ic]), bias [256].
// Output: if OutTCF == false: [rows, 256] row-major.
//         if OutTCF == true:  [rows / 16, 256, 16] row-major (for enc.pre.out).
template <bool OutTCF>
__global__ void enc_pw_conv1x1_silu_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    int rows,
    float* __restrict__ y) {
    constexpr int kBM = 64;
    constexpr int kBN = 64;
    constexpr int kBK = 16;

    __shared__ float sA[kBK][kBM + 2];
    __shared__ float sB[kBK][kBN + 2];

    const int tid = threadIdx.x; // 0..255
    const int ty = tid >> 4;     // 0..15
    const int tx = tid & 15;     // 0..15

    const int block_n = static_cast<int>(blockIdx.x) * kBN;
    const int block_m = static_cast<int>(blockIdx.y) * kBM;

    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int kb = 0; kb < kSubChannels; kb += kBK) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int lm = ty + r * 16;
            const int gm = block_m + lm;
            sA[tx][lm] = (gm < rows) ? x[static_cast<size_t>(gm) * kSubChannels + kb + tx] : 0.0f;

            const int ln = ty + r * 16;
            const int gn = block_n + ln;
            sB[tx][ln] = w[static_cast<size_t>(gn) * kSubChannels + kb + tx];
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float a_reg[4];
            float b_reg[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                a_reg[i] = sA[k][ty + i * 16];
                b_reg[i] = sB[k][tx + i * 16];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    float b_val[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        b_val[j] = bias[block_n + tx + j * 16];
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = block_m + ty + i * 16;
        if (gm >= rows) {
            continue;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = block_n + tx + j * 16;
            const float v = enc_silu(acc[i][j] + b_val[j]);
            if constexpr (OutTCF) {
                const int t3 = gm >> 4;
                const int f3 = gm & 15;
                y[(static_cast<size_t>(t3) * kSubChannels + gn) * 16 + f3] = v;
            } else {
                y[static_cast<size_t>(gm) * kSubChannels + gn] = v;
            }
        }
    }
}

// enc.pre.conv.5: depthwise 3x3 s2 p1 + bias (no activation).
// Input:  in  [T2, 32, 256] row-major.
// Output: out [T3, 16, 256] row-major.
__global__ void enc_pre_conv5_kernel(
    const float* __restrict__ in,
    int t2_len,
    int t3_len,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ out) {
    const int c = threadIdx.x; // 0..255
    const int f3 = static_cast<int>(blockIdx.x); // 0..15
    const int t3 = static_cast<int>(blockIdx.y); // 0..t3_len-1
    if (t3 >= t3_len) {
        return;
    }
    const float* wc = w + c * 9;
    float acc = b[c];
    const int t2_base = t3 * 2 - 1;
    const int f2_base = f3 * 2 - 1;
    #pragma unroll
    for (int kt = 0; kt < 3; ++kt) {
        const int t2 = t2_base + kt;
        if (t2 < 0 || t2 >= t2_len) {
            continue;
        }
        #pragma unroll
        for (int kf = 0; kf < 3; ++kf) {
            const int f2 = f2_base + kf;
            if (f2 >= 0 && f2 < 32) {
                acc = fmaf(in[(static_cast<size_t>(t2) * 32 + f2) * kSubChannels + c], wc[kt * 3 + kf], acc);
            }
        }
    }
    out[(static_cast<size_t>(t3) * 16 + f3) * kSubChannels + c] = acc;
}

// Row-wise RMSNorm for D = 1280 (256 threads/block => 5 elements/thread).
__global__ void enc_rms_norm_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows) {
    constexpr int kThreads = 256;
    constexpr int kElemsPerThread = kDModel / kThreads; // 5
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    const float* x_row = x + static_cast<size_t>(row) * kDModel;
    float* y_row = y + static_cast<size_t>(row) * kDModel;

    float vals[kElemsPerThread];
    float sum_sq = 0.0f;
    #pragma unroll
    for (int r = 0; r < kElemsPerThread; ++r) {
        const int col = threadIdx.x + r * kThreads;
        const float v = x_row[col];
        vals[r] = v;
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = enc_warp_reduce_sum(sum_sq);
    __shared__ float warp_sums[kThreads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp] = sum_sq;
    }
    __syncthreads();

    float total = 0.0f;
    if (warp == 0) {
        total = lane < (kThreads / 32) ? warp_sums[lane] : 0.0f;
        total = enc_warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total * (1.0f / static_cast<float>(kDModel)) + kRmsNormEps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    #pragma unroll
    for (int r = 0; r < kElemsPerThread; ++r) {
        const int col = threadIdx.x + r * kThreads;
        y_row[col] = vals[r] * inv_rms * w[col];
    }
}

// Elementwise SwiGLU in-place: gate[i] = silu(gate[i]) * up[i].
__global__ void enc_swiglu_kernel(
    float* __restrict__ gate,
    const float* __restrict__ up,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        gate[idx] = enc_silu(gate[idx]) * up[idx];
    }
}

// Residual update: dst[i] += scale * src[i].
__global__ void enc_scaled_add_kernel(
    float* __restrict__ dst,
    const float* __restrict__ src,
    float scale,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = fmaf(scale, src[idx], dst[idx]);
    }
}

// Fused per-head RMSNorm (head_dim=160) + NeoX RoPE on Q and K in-place.
// Grid: (T, 8, 2) where blockIdx.z == 0 => Q, blockIdx.z == 1 => K.
// Block: 160 threads (5 full warps).
__global__ void enc_qk_norm_rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int t_len) {
    const int t = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const bool is_k = blockIdx.z != 0;
    const int tid = threadIdx.x; // 0..159
    if (t >= t_len) {
        return;
    }

    float* vec = (is_k ? k : q) + (static_cast<size_t>(t) * kNumHeads + head) * kHeadDim;
    const float* norm_w = is_k ? k_norm_w : q_norm_w;

    const float v = vec[tid];
    float sq = enc_warp_reduce_sum(v * v);

    __shared__ float warp_sums[kHeadDim / 32]; // 5 warps
    __shared__ float s_norm[kHeadDim];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane == 0) {
        warp_sums[warp] = sq;
    }
    __syncthreads();

    if (warp == 0) {
        float total = lane < (kHeadDim / 32) ? warp_sums[lane] : 0.0f;
        total = enc_warp_reduce_sum(total);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total * (1.0f / static_cast<float>(kHeadDim)) + kRmsNormEps);
        }
    }
    __syncthreads();

    s_norm[tid] = v * warp_sums[0] * norm_w[tid];
    __syncthreads();

    constexpr int kHalf = kHeadDim / 2; // 80
    if (tid < kHalf) {
        const float x0 = s_norm[tid];
        const float x1 = s_norm[tid + kHalf];
        const float freq = powf(kRopeTheta, -static_cast<float>(2 * tid) / static_cast<float>(kHeadDim));
        const float angle = static_cast<float>(t) * freq;
        float s = 0.0f;
        float c = 0.0f;
        sincosf(angle, &s, &c);
        vec[tid] = x0 * c - x1 * s;
        vec[tid + kHalf] = x0 * s + x1 * c;
    }
}

// Bidirectional FP32 FlashAttention (online softmax) for head_dim = 160 = 32 * 5.
// Inputs:  q, k, v [T, 8, 160] row-major.
// Output:  out [T, 1280] row-major.
// Block: 128 threads (4 warps, 1 warp per query row), tile Bc = 16 keys/values.
__global__ void enc_flash_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int t_len) {
    constexpr int kWarps = 4;
    constexpr int kBc = 16;
    constexpr int kElemsPerLane = kHeadDim / 32; // 5

    __shared__ float sK[kBc][kHeadDim];
    __shared__ float sV[kBc][kHeadDim];

    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31
    const int head = static_cast<int>(blockIdx.y);
    const int tq = static_cast<int>(blockIdx.x) * kWarps + warp;
    const bool valid_q = tq < t_len;

    float q_reg[kElemsPerLane];
    float o_reg[kElemsPerLane];
    if (valid_q) {
        const float* q_row = q + (static_cast<size_t>(tq) * kNumHeads + head) * kHeadDim;
        #pragma unroll
        for (int r = 0; r < kElemsPerLane; ++r) {
            q_reg[r] = q_row[lane + r * 32] * kAttnScale;
            o_reg[r] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int r = 0; r < kElemsPerLane; ++r) {
            q_reg[r] = 0.0f;
            o_reg[r] = 0.0f;
        }
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int tk_base = 0; tk_base < t_len; tk_base += kBc) {
        const int tile_len = (tk_base + kBc <= t_len) ? kBc : (t_len - tk_base);

        // Cooperatively load sK[tile_len][160] and sV[tile_len][160] (coalesced along head_dim).
        for (int j = warp; j < tile_len; j += kWarps) {
            const size_t kv_off = (static_cast<size_t>(tk_base + j) * kNumHeads + head) * kHeadDim;
            const float* k_row = k + kv_off;
            const float* v_row = v + kv_off;
            #pragma unroll
            for (int r = 0; r < kElemsPerLane; ++r) {
                const int d = lane + r * 32;
                sK[j][d] = k_row[d];
                sV[j][d] = v_row[d];
            }
        }
        __syncthreads();

        if (valid_q) {
            float my_score = -INFINITY;
            float m_block = -INFINITY;
            for (int j = 0; j < tile_len; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < kElemsPerLane; ++r) {
                    dot = fmaf(q_reg[r], sK[j][lane + r * 32], dot);
                }
                dot = enc_warp_reduce_sum(dot);
                if (lane == j) {
                    my_score = dot;
                }
                m_block = fmaxf(m_block, dot);
            }

            const float m_new = fmaxf(m_i, m_block);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
            l_i *= alpha;
            #pragma unroll
            for (int r = 0; r < kElemsPerLane; ++r) {
                o_reg[r] *= alpha;
            }

            for (int j = 0; j < tile_len; ++j) {
                const float score_j = __shfl_sync(0xffffffffu, my_score, j);
                const float p = expf(score_j - m_new);
                l_i += p;
                #pragma unroll
                for (int r = 0; r < kElemsPerLane; ++r) {
                    o_reg[r] = fmaf(p, sV[j][lane + r * 32], o_reg[r]);
                }
            }
            m_i = m_new;
        }
        __syncthreads();
    }

    if (valid_q) {
        const float inv_l = 1.0f / l_i;
        float* out_row = out + (static_cast<size_t>(tq) * kNumHeads + head) * kHeadDim;
        #pragma unroll
        for (int r = 0; r < kElemsPerLane; ++r) {
            out_row[lane + r * 32] = o_reg[r] * inv_l;
        }
    }
}

// Conv module GLU: out[t, c] = in[t, c] * sigmoid(in[t, c + 1280]).
__global__ void enc_glu_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    int t_len) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= t_len || c >= kDModel) {
        return;
    }
    const float* row = in + static_cast<size_t>(t) * (kDModel * 2);
    out[static_cast<size_t>(t) * kDModel + c] = row[c] * enc_sigmoid(row[c + kDModel]);
}

// Conv module depthwise 1D conv (kernel=9, pad=4) + BatchNorm1d (eps=1e-5) + SiLU.
// Input/Output: [T, 1280] row-major; dw_w: [1280, 9] row-major.
__global__ void enc_dw_conv1d_bn_silu_kernel(
    const float* __restrict__ in,
    const float* __restrict__ dw_w,
    const float* __restrict__ dw_b,
    const float* __restrict__ bn_w,
    const float* __restrict__ bn_b,
    const float* __restrict__ bn_mean,
    const float* __restrict__ bn_var,
    float* __restrict__ out,
    int t_len) {
    const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= t_len || c >= kDModel) {
        return;
    }
    const float* wc = dw_w + static_cast<size_t>(c) * kConvKernel;
    float sum = dw_b[c];
    constexpr int kPad = kConvKernel / 2; // 4
    #pragma unroll
    for (int j = 0; j < kConvKernel; ++j) {
        const int ti = t + j - kPad;
        if (ti >= 0 && ti < t_len) {
            sum = fmaf(in[static_cast<size_t>(ti) * kDModel + c], wc[j], sum);
        }
    }
    const float bn_scale = bn_w[c] * rsqrtf(bn_var[c] + kBnEps);
    const float bn = fmaf(sum - bn_mean[c], bn_scale, bn_b[c]);
    out[static_cast<size_t>(t) * kDModel + c] = enc_silu(bn);
}

inline int enc_ceil_div(int a, int b) noexcept {
    return (a + b - 1) / b;
}

} // namespace enc_detail

// Cohere Transcribe 2.0 FastConformer encoder + bridge.
//
// Concurrency contract:
// - load() preallocates the bounded internal scratch buffer (54.69 MiB for up
//   to 3500 mel frames), so run() performs zero device allocations and submits
//   strictly asynchronous work on `stream`.
// - Each Encoder instance owns one scratch buffer and supports one serialized
//   stream of in-flight executions; cross-stream reuse requires caller-managed
//   CUDA events or stream synchronization.
struct Encoder {
    // Optional device-side taps for stage-by-stage verification (null pointers are skipped).
    struct DebugTaps {
        float* pre = nullptr;     // [T, 1280] after enc.pre.out (layer0)
        float* l0_ff1 = nullptr;  // [T, 1280] after block 0 ff1 (layer1)
        float* l0_attn = nullptr; // [T, 1280] after block 0 attn (layer2)
        float* l0_conv = nullptr; // [T, 1280] after block 0 conv (layer3)
        float* l0_ff2 = nullptr;  // [T, 1280] after block 0 ff2 (layer4 / layer5)
        float* l47_out = nullptr; // [T, 1280] after block 47 (layer52)
        float* encoded = nullptr; // [T, 1280] after enc.out_norm
    };

    template <class Weights>
    void load(const Weights& w) {
        loaded_ = false;

        auto req_f32 = [&](const std::string& name, std::initializer_list<int> dims) -> const float* {
            const float* p = w.f32(name, dims);
            if (p == nullptr) {
                throw std::runtime_error("cohere::Encoder missing f32 tensor: " + name);
            }
            return p;
        };
        auto req_q5 = [&](const std::string& name, int inputs, int outputs) -> q5_k::MatrixView {
            q5_k::MatrixView m = w.q5(name, inputs, outputs);
            if (!m.valid() || m.inputs != inputs || m.outputs != outputs) {
                throw std::runtime_error("cohere::Encoder invalid q5_k tensor: " + name);
            }
            return m;
        };

        pre_conv0_w_ = req_f32("enc.pre.conv.0.weight", {3, 3, 1, 256});
        pre_conv0_b_ = req_f32("enc.pre.conv.0.bias", {256});
        pre_conv2_w_ = req_f32("enc.pre.conv.2.weight", {3, 3, 1, 256});
        pre_conv2_b_ = req_f32("enc.pre.conv.2.bias", {256});
        pre_conv3_w_ = req_f32("enc.pre.conv.3.weight", {1, 1, 256, 256});
        pre_conv3_b_ = req_f32("enc.pre.conv.3.bias", {256});
        pre_conv5_w_ = req_f32("enc.pre.conv.5.weight", {3, 3, 1, 256});
        pre_conv5_b_ = req_f32("enc.pre.conv.5.bias", {256});
        pre_conv6_w_ = req_f32("enc.pre.conv.6.weight", {1, 1, 256, 256});
        pre_conv6_b_ = req_f32("enc.pre.conv.6.bias", {256});
        pre_out_w_ = req_q5("enc.pre.out.weight", enc_detail::kPreOutInputs, enc_detail::kDModel);
        pre_out_b_ = req_f32("enc.pre.out.bias", {enc_detail::kDModel});

        for (int il = 0; il < enc_detail::kNumLayers; ++il) {
            const std::string p = "enc.blk." + std::to_string(il) + ".";
            LayerWeights& L = layers_[il];

            L.ff1_norm = req_f32(p + "ff1.norm.weight", {enc_detail::kDModel});
            L.ff1_gate = req_q5(p + "ff1.gate.weight", enc_detail::kDModel, enc_detail::kFfnDim);
            L.ff1_gate_b = req_f32(p + "ff1.gate.bias", {enc_detail::kFfnDim});
            L.ff1_up = req_q5(p + "ff1.up.weight", enc_detail::kDModel, enc_detail::kFfnDim);
            L.ff1_up_b = req_f32(p + "ff1.up.bias", {enc_detail::kFfnDim});
            L.ff1_down = req_q5(p + "ff1.down.weight", enc_detail::kFfnDim, enc_detail::kDModel);
            L.ff1_down_b = req_f32(p + "ff1.down.bias", {enc_detail::kDModel});

            L.attn_norm = req_f32(p + "attn.norm.weight", {enc_detail::kDModel});
            L.attn_q = req_q5(p + "attn.q.weight", enc_detail::kDModel, enc_detail::kDModel);
            L.attn_k = req_q5(p + "attn.k.weight", enc_detail::kDModel, enc_detail::kDModel);
            L.attn_v = req_q5(p + "attn.v.weight", enc_detail::kDModel, enc_detail::kDModel);
            L.attn_q_norm = req_f32(p + "attn.q_norm.weight", {enc_detail::kHeadDim});
            L.attn_k_norm = req_f32(p + "attn.k_norm.weight", {enc_detail::kHeadDim});
            L.attn_out = req_q5(p + "attn.out.weight", enc_detail::kDModel, enc_detail::kDModel);
            L.attn_out_b = req_f32(p + "attn.out.bias", {enc_detail::kDModel});

            L.conv_norm = req_f32(p + "conv.norm.weight", {enc_detail::kDModel});
            L.conv_pw1 = req_q5(p + "conv.pw1.weight", enc_detail::kDModel, enc_detail::kDModel * 2);
            L.conv_pw1_b = req_f32(p + "conv.pw1.bias", {enc_detail::kDModel * 2});
            L.conv_dw_w = req_f32(p + "conv.dw.weight", {enc_detail::kConvKernel, 1, enc_detail::kDModel});
            L.conv_dw_b = req_f32(p + "conv.dw.bias", {enc_detail::kDModel});
            L.conv_bn_w = req_f32(p + "conv.bn.weight", {enc_detail::kDModel});
            L.conv_bn_b = req_f32(p + "conv.bn.bias", {enc_detail::kDModel});
            L.conv_bn_mean = req_f32(p + "conv.bn.mean", {enc_detail::kDModel});
            L.conv_bn_var = req_f32(p + "conv.bn.var", {enc_detail::kDModel});
            L.conv_pw2 = req_q5(p + "conv.pw2.weight", enc_detail::kDModel, enc_detail::kDModel);
            L.conv_pw2_b = req_f32(p + "conv.pw2.bias", {enc_detail::kDModel});

            L.ff2_norm = req_f32(p + "ff2.norm.weight", {enc_detail::kDModel});
            L.ff2_gate = req_q5(p + "ff2.gate.weight", enc_detail::kDModel, enc_detail::kFfnDim);
            L.ff2_gate_b = req_f32(p + "ff2.gate.bias", {enc_detail::kFfnDim});
            L.ff2_up = req_q5(p + "ff2.up.weight", enc_detail::kDModel, enc_detail::kFfnDim);
            L.ff2_up_b = req_f32(p + "ff2.up.bias", {enc_detail::kFfnDim});
            L.ff2_down = req_q5(p + "ff2.down.weight", enc_detail::kFfnDim, enc_detail::kDModel);
            L.ff2_down_b = req_f32(p + "ff2.down.bias", {enc_detail::kDModel});
        }

        out_norm_w_ = req_f32("enc.out_norm.weight", {enc_detail::kDModel});
        bridge_w_ = req_q5("enc.bridge.weight", enc_detail::kDModel, enc_detail::kBridgeDim);

        // Preallocate bounded scratch for the full supported range [1, kMaxFrames]
        // so run() never performs synchronous cudaMalloc/cudaFree calls.
        scratch_.ensure(enc_detail::kScratchBytes);
        loaded_ = true;
    }

    void run(
        cudaStream_t stream,
        const float* mel,
        int frames,
        float* bridge,
        q5_k::WorkspaceView workspace) {
        run_impl(stream, mel, frames, bridge, workspace, nullptr);
    }

    void run_with_taps(
        cudaStream_t stream,
        const float* mel,
        int frames,
        float* bridge,
        q5_k::WorkspaceView workspace,
        const DebugTaps& taps) {
        run_impl(stream, mel, frames, bridge, workspace, &taps);
    }

private:
    struct LayerWeights {
        const float* ff1_norm = nullptr;
        q5_k::MatrixView ff1_gate{};
        const float* ff1_gate_b = nullptr;
        q5_k::MatrixView ff1_up{};
        const float* ff1_up_b = nullptr;
        q5_k::MatrixView ff1_down{};
        const float* ff1_down_b = nullptr;

        const float* attn_norm = nullptr;
        q5_k::MatrixView attn_q{};
        q5_k::MatrixView attn_k{};
        q5_k::MatrixView attn_v{};
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;
        q5_k::MatrixView attn_out{};
        const float* attn_out_b = nullptr;

        const float* conv_norm = nullptr;
        q5_k::MatrixView conv_pw1{};
        const float* conv_pw1_b = nullptr;
        const float* conv_dw_w = nullptr;
        const float* conv_dw_b = nullptr;
        const float* conv_bn_w = nullptr;
        const float* conv_bn_b = nullptr;
        const float* conv_bn_mean = nullptr;
        const float* conv_bn_var = nullptr;
        q5_k::MatrixView conv_pw2{};
        const float* conv_pw2_b = nullptr;

        const float* ff2_norm = nullptr;
        q5_k::MatrixView ff2_gate{};
        const float* ff2_gate_b = nullptr;
        q5_k::MatrixView ff2_up{};
        const float* ff2_up_b = nullptr;
        q5_k::MatrixView ff2_down{};
        const float* ff2_down_b = nullptr;
    };

    const float* pre_conv0_w_ = nullptr;
    const float* pre_conv0_b_ = nullptr;
    const float* pre_conv2_w_ = nullptr;
    const float* pre_conv2_b_ = nullptr;
    const float* pre_conv3_w_ = nullptr;
    const float* pre_conv3_b_ = nullptr;
    const float* pre_conv5_w_ = nullptr;
    const float* pre_conv5_b_ = nullptr;
    const float* pre_conv6_w_ = nullptr;
    const float* pre_conv6_b_ = nullptr;
    q5_k::MatrixView pre_out_w_{};
    const float* pre_out_b_ = nullptr;

    LayerWeights layers_[enc_detail::kNumLayers]{};

    const float* out_norm_w_ = nullptr;
    q5_k::MatrixView bridge_w_{};

    bool loaded_ = false;
    DeviceBuf scratch_;
    void run_ffn(
        cudaStream_t stream,
        int t_len,
        float* x,
        float* norm_x,
        float* gate_buf,
        float* up_buf,
        const float* norm_w,
        const q5_k::MatrixView& gate_w,
        const float* gate_b,
        const q5_k::MatrixView& up_w,
        const float* up_b,
        const q5_k::MatrixView& down_w,
        const float* down_b,
        q5_k::WorkspaceView workspace) {
        using namespace enc_detail;

        enc_rms_norm_kernel<<<t_len, 256, 0, stream>>>(x, norm_w, norm_x, t_len);
        check_cuda(cudaGetLastError(), "cohere::Encoder ffn rms_norm");

        q5_k::ProjectionOptions gate_opts{};
        gate_opts.bias = gate_b;
        gate_opts.workspace = workspace;
        check_cuda(q5_k::project(stream, gate_w, t_len, norm_x, gate_buf, gate_opts), "cohere::Encoder ffn gate");

        q5_k::ProjectionOptions up_opts{};
        up_opts.bias = up_b;
        up_opts.workspace = workspace;
        check_cuda(q5_k::project(stream, up_w, t_len, norm_x, up_buf, up_opts), "cohere::Encoder ffn up");

        const size_t ffn_elems = static_cast<size_t>(t_len) * kFfnDim;
        enc_swiglu_kernel<<<static_cast<unsigned int>((ffn_elems + 255) / 256), 256, 0, stream>>>(
            gate_buf, up_buf, ffn_elems);
        check_cuda(cudaGetLastError(), "cohere::Encoder ffn swiglu");

        // norm_x is no longer needed; reuse it for down projection output before 0.5x residual add.
        q5_k::ProjectionOptions down_opts{};
        down_opts.bias = down_b;
        down_opts.workspace = workspace;
        check_cuda(q5_k::project(stream, down_w, t_len, gate_buf, norm_x, down_opts), "cohere::Encoder ffn down");

        const size_t model_elems = static_cast<size_t>(t_len) * kDModel;
        enc_scaled_add_kernel<<<static_cast<unsigned int>((model_elems + 255) / 256), 256, 0, stream>>>(
            x, norm_x, kFfResidualScale, model_elems);
        check_cuda(cudaGetLastError(), "cohere::Encoder ffn residual_add");
    }

    static void maybe_tap(cudaStream_t stream, float* dst, const float* src, int t_len) {
        if (dst != nullptr) {
            check_cuda(
                cudaMemcpyAsync(
                    dst,
                    src,
                    static_cast<size_t>(t_len) * enc_detail::kDModel * sizeof(float),
                    cudaMemcpyDeviceToDevice,
                    stream),
                "cohere::Encoder debug tap");
        }
    }

    void run_impl(
        cudaStream_t stream,
        const float* mel,
        int frames,
        float* bridge,
        q5_k::WorkspaceView workspace,
        const DebugTaps* taps) {
        using namespace enc_detail;

        if (!loaded_) {
            throw std::runtime_error("cohere::Encoder::run called before load()");
        }
        if (mel == nullptr || bridge == nullptr) {
            throw std::invalid_argument("cohere::Encoder::run received null device pointer");
        }
        if (frames < 1 || frames > kMaxFrames) {
            throw std::invalid_argument("cohere::Encoder::run frames out of range [1, 3500]");
        }

        const int t1 = (frames + 1) / 2;
        const int t2 = (t1 + 1) / 2;
        const int t3 = (t2 + 1) / 2; // == (frames + 7) / 8

        // Two equal preallocated halves of size kMaxT2 * 32 * 256 floats:
        // - Pre-encode uses buf_a and buf_b for conv.0+2 -> conv.3 -> conv.5 -> conv.6 -> pre.out.
        // - Conformer layers always fit because kMaxT2 >= T2 >= T3 and 8192 > max(2*1280, 2*3840, 4*1280).
        float* buf_a = scratch_.as<float>();
        float* buf_b = buf_a + kScratchHalfElems;

        // 1. Pre-encoder subsampling (8x time & frequency downsampling).
        {
            const dim3 grid02(kSubChannels / 16, 32 / 8, enc_ceil_div(t2, 4));
            enc_pre_conv02_kernel<<<grid02, 256, 0, stream>>>(
                mel, frames, t1, t2, pre_conv0_w_, pre_conv0_b_, pre_conv2_w_, pre_conv2_b_, buf_a);
            check_cuda(cudaGetLastError(), "cohere::Encoder pre_conv02");

            const int rows2 = t2 * 32;
            const dim3 grid3(kSubChannels / 64, enc_ceil_div(rows2, 64));
            enc_pw_conv1x1_silu_kernel<false><<<grid3, 256, 0, stream>>>(
                buf_a, pre_conv3_w_, pre_conv3_b_, rows2, buf_b);
            check_cuda(cudaGetLastError(), "cohere::Encoder pre_conv3");

            const dim3 grid5(16, t3);
            enc_pre_conv5_kernel<<<grid5, kSubChannels, 0, stream>>>(
                buf_b, t2, t3, pre_conv5_w_, pre_conv5_b_, buf_a);
            check_cuda(cudaGetLastError(), "cohere::Encoder pre_conv5");

            const int rows3 = t3 * 16;
            const dim3 grid6(kSubChannels / 64, enc_ceil_div(rows3, 64));
            enc_pw_conv1x1_silu_kernel<true><<<grid6, 256, 0, stream>>>(
                buf_a, pre_conv6_w_, pre_conv6_b_, rows3, buf_b);
            check_cuda(cudaGetLastError(), "cohere::Encoder pre_conv6");

            q5_k::ProjectionOptions pre_opts{};
            pre_opts.bias = pre_out_b_;
            pre_opts.workspace = workspace;
            check_cuda(q5_k::project(stream, pre_out_w_, t3, buf_b, buf_a, pre_opts), "cohere::Encoder pre_out");
        }

        const size_t x_elems = static_cast<size_t>(t3) * kDModel;
        float* x = buf_a;
        float* norm_x = buf_a + x_elems;

        if (taps != nullptr) {
            maybe_tap(stream, taps->pre, x, t3);
        }

        // 2. 48 FastConformer layers.
        for (int il = 0; il < kNumLayers; ++il) {
            const LayerWeights& L = layers_[il];

            // 2a. First feed-forward (0.5x residual).
            run_ffn(
                stream,
                t3,
                x,
                norm_x,
                buf_b,
                buf_b + static_cast<size_t>(t3) * kFfnDim,
                L.ff1_norm,
                L.ff1_gate,
                L.ff1_gate_b,
                L.ff1_up,
                L.ff1_up_b,
                L.ff1_down,
                L.ff1_down_b,
                workspace);
            if (taps != nullptr && il == 0) {
                maybe_tap(stream, taps->l0_ff1, x, t3);
            }

            // 2b. Bidirectional multi-head self-attention (QK-Norm + NeoX RoPE).
            {
                enc_rms_norm_kernel<<<t3, 256, 0, stream>>>(x, L.attn_norm, norm_x, t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder attn rms_norm");

                float* q_buf = buf_b;
                float* k_buf = buf_b + x_elems;
                float* v_buf = buf_b + x_elems * 2u;
                float* att_buf = buf_b + x_elems * 3u;

                q5_k::ProjectionOptions qkv_opts{};
                qkv_opts.workspace = workspace;
                check_cuda(q5_k::project(stream, L.attn_q, t3, norm_x, q_buf, qkv_opts), "cohere::Encoder attn q");
                check_cuda(q5_k::project(stream, L.attn_k, t3, norm_x, k_buf, qkv_opts), "cohere::Encoder attn k");
                check_cuda(q5_k::project(stream, L.attn_v, t3, norm_x, v_buf, qkv_opts), "cohere::Encoder attn v");

                const dim3 rope_grid(t3, kNumHeads, 2);
                enc_qk_norm_rope_kernel<<<rope_grid, kHeadDim, 0, stream>>>(
                    q_buf, k_buf, L.attn_q_norm, L.attn_k_norm, t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder qk_norm_rope");

                const dim3 attn_grid(enc_ceil_div(t3, 4), kNumHeads);
                enc_flash_attn_kernel<<<attn_grid, 128, 0, stream>>>(q_buf, k_buf, v_buf, att_buf, t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder flash_attn");

                q5_k::ProjectionOptions out_opts{};
                out_opts.bias = L.attn_out_b;
                out_opts.add_residual = true;
                out_opts.workspace = workspace;
                check_cuda(q5_k::project(stream, L.attn_out, t3, att_buf, x, out_opts), "cohere::Encoder attn out");
            }
            if (taps != nullptr && il == 0) {
                maybe_tap(stream, taps->l0_attn, x, t3);
            }

            // 2c. Conformer convolution module (pw1 -> GLU -> dw1d + BN + SiLU -> pw2).
            {
                enc_rms_norm_kernel<<<t3, 256, 0, stream>>>(x, L.conv_norm, norm_x, t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder conv rms_norm");

                float* pw1_buf = buf_b;
                float* glu_buf = buf_b + x_elems * 2u;
                float* dw_buf = buf_b + x_elems * 3u;

                q5_k::ProjectionOptions pw1_opts{};
                pw1_opts.bias = L.conv_pw1_b;
                pw1_opts.workspace = workspace;
                check_cuda(q5_k::project(stream, L.conv_pw1, t3, norm_x, pw1_buf, pw1_opts), "cohere::Encoder conv pw1");

                const dim3 conv_grid(enc_ceil_div(kDModel, 128), t3);
                enc_glu_kernel<<<conv_grid, 128, 0, stream>>>(pw1_buf, glu_buf, t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder conv glu");

                enc_dw_conv1d_bn_silu_kernel<<<conv_grid, 128, 0, stream>>>(
                    glu_buf,
                    L.conv_dw_w,
                    L.conv_dw_b,
                    L.conv_bn_w,
                    L.conv_bn_b,
                    L.conv_bn_mean,
                    L.conv_bn_var,
                    dw_buf,
                    t3);
                check_cuda(cudaGetLastError(), "cohere::Encoder conv dw_bn_silu");

                q5_k::ProjectionOptions pw2_opts{};
                pw2_opts.bias = L.conv_pw2_b;
                pw2_opts.add_residual = true;
                pw2_opts.workspace = workspace;
                check_cuda(q5_k::project(stream, L.conv_pw2, t3, dw_buf, x, pw2_opts), "cohere::Encoder conv pw2");
            }
            if (taps != nullptr && il == 0) {
                maybe_tap(stream, taps->l0_conv, x, t3);
            }

            // 2d. Second feed-forward (0.5x residual).
            run_ffn(
                stream,
                t3,
                x,
                norm_x,
                buf_b,
                buf_b + static_cast<size_t>(t3) * kFfnDim,
                L.ff2_norm,
                L.ff2_gate,
                L.ff2_gate_b,
                L.ff2_up,
                L.ff2_up_b,
                L.ff2_down,
                L.ff2_down_b,
                workspace);
            if (taps != nullptr && il == 0) {
                maybe_tap(stream, taps->l0_ff2, x, t3);
            }
            if (taps != nullptr && il == kNumLayers - 1) {
                maybe_tap(stream, taps->l47_out, x, t3);
            }
        }

        // 3. Final output RMSNorm and bridge projection [T, 1280] -> [T, 1024].
        enc_rms_norm_kernel<<<t3, 256, 0, stream>>>(x, out_norm_w_, norm_x, t3);
        check_cuda(cudaGetLastError(), "cohere::Encoder out_norm");

        if (taps != nullptr) {
            maybe_tap(stream, taps->encoded, norm_x, t3);
        }

        q5_k::ProjectionOptions bridge_opts{};
        bridge_opts.workspace = workspace;
        check_cuda(q5_k::project(stream, bridge_w_, t3, norm_x, bridge, bridge_opts), "cohere::Encoder bridge");
    }
};

} // namespace cohere
