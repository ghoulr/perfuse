#pragma once

// GPU-resident log-mel frontend for Cohere Transcribe 2.0 (16 kHz mono).
// Included inside perfuse_cuda_ops.cu's anonymous namespace (no system headers here).
namespace cohere {

namespace mel_detail {

constexpr int kSampleRate = 16000;
constexpr int kNMels = 128;
constexpr int kNFft = 512;
constexpr int kLog2NFft = 9;
constexpr int kHalfFft = kNFft / 2;
constexpr int kFreqBins = kNFft / 2 + 1;
constexpr int kHopLength = 160;
constexpr int kWinLength = 400;
constexpr int kPad = kNFft / 2;
constexpr int kWinOffset = (kNFft - kWinLength) / 2;
constexpr int kMaxSamples = 35 * kSampleRate;

constexpr float kPreemph = 0.97f;
constexpr float kLogZeroGuard = 1.0f / static_cast<float>(1 << 24);
constexpr double kNormEps = 1e-5;
constexpr double kTwoPi = 6.283185307179586476925286766559;

__device__ __forceinline__ double warp_reduce_sum_f64(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float load_windowed_sample(
    const float* __restrict__ pcm,
    int samples,
    const float* __restrict__ window,
    int frame_start,
    int j) {
    if (j < kWinOffset || j >= kWinOffset + kWinLength) {
        return 0.0f;
    }
    const int idx = frame_start + j;
    if (idx < 0 || idx >= samples) {
        return 0.0f;
    }
    const float x = pcm[idx];
    const float pe = (idx > 0) ? (x - kPreemph * pcm[idx - 1]) : x;
    return pe * window[j - kWinOffset];
}

// One 256-thread block per output frame: fused pre-emphasis, center zero-padding,
// windowing, 512-point radix-2 FFT, power spectrum, mel projection, and log.
__global__ void stft_log_mel_kernel(
    const float* __restrict__ pcm,
    int samples,
    int frames,
    const float* __restrict__ window,
    const float* __restrict__ mel_fb,
    float* __restrict__ mel) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= frames) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    __shared__ float s_re[kNFft];
    __shared__ float s_im[kNFft];
    __shared__ float s_tw_re[kHalfFft];
    __shared__ float s_tw_im[kHalfFft];

    // Exact FP64-rounded half-circle twiddle table for 512-point DIT FFT.
    double si = 0.0;
    double ci = 0.0;
    sincos((-kTwoPi / static_cast<double>(kNFft)) * static_cast<double>(tid), &si, &ci);
    s_tw_re[tid] = static_cast<float>(ci);
    s_tw_im[tid] = static_cast<float>(si);

    const int frame_start = t * kHopLength - kPad;
    const int j0 = tid;
    const int j1 = tid + kHalfFft;
    const int r0 = static_cast<int>(__brev(static_cast<unsigned int>(j0)) >> (32 - kLog2NFft));
    const int r1 = static_cast<int>(__brev(static_cast<unsigned int>(j1)) >> (32 - kLog2NFft));

    s_re[r0] = load_windowed_sample(pcm, samples, window, frame_start, j0);
    s_im[r0] = 0.0f;
    s_re[r1] = load_windowed_sample(pcm, samples, window, frame_start, j1);
    s_im[r1] = 0.0f;
    __syncthreads();

    #pragma unroll
    for (int stage = 0; stage < kLog2NFft; ++stage) {
        const int half = 1 << stage;
        const int k = tid & (half - 1);
        const int group = tid >> stage;
        const int i0 = (group << (stage + 1)) + k;
        const int i1 = i0 + half;

        const float ur = s_re[i0];
        const float ui = s_im[i0];
        const float br = s_re[i1];
        const float bi = s_im[i1];

        float vr = br;
        float vi = bi;
        if (stage > 0) {
            const int tw_idx = k << (kLog2NFft - 1 - stage);
            const float wr = s_tw_re[tw_idx];
            const float wi = s_tw_im[tw_idx];
            vr = br * wr - bi * wi;
            vi = br * wi + bi * wr;
        }

        s_re[i0] = ur + vr;
        s_im[i0] = ui + vi;
        s_re[i1] = ur - vr;
        s_im[i1] = ui - vi;
        __syncthreads();
    }

    // Power spectrum in-place into s_re[0..256].
    const float re = s_re[tid];
    const float im = s_im[tid];
    s_re[tid] = re * re + im * im;
    if (tid == 0) {
        const float re_nyq = s_re[kHalfFft];
        const float im_nyq = s_im[kHalfFft];
        s_re[kHalfFft] = re_nyq * re_nyq + im_nyq * im_nyq;
    }
    __syncthreads();

    // Coalesced mel filterbank projection across 8 warps (16 mel bins per warp).
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float* out_row = mel + static_cast<size_t>(t) * kNMels;
    for (int m = warp; m < kNMels; m += 8) {
        const float* fb_row = mel_fb + static_cast<size_t>(m) * kFreqBins;
        float sum = 0.0f;
        for (int k = lane; k < kFreqBins; k += 32) {
            sum = fmaf(s_re[k], fb_row[k], sum);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        }
        if (lane == 0) {
            out_row[m] = logf(fmaxf(sum, 0.0f) + kLogZeroGuard);
        }
    }
}

// One 256-thread block per mel feature: two-pass FP64 mean and sample std
// normalization in-place over [frames, 128].
__global__ void normalize_mel_kernel(float* __restrict__ mel, int frames) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= kNMels) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ double s_warp[8];
    __shared__ double s_scalar;

    double sum = 0.0;
    for (int t = tid; t < frames; t += 256) {
        sum += static_cast<double>(mel[static_cast<size_t>(t) * kNMels + m]);
    }
    sum = warp_reduce_sum_f64(sum);
    if (lane == 0) {
        s_warp[warp] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        double total = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_warp[w];
        }
        s_scalar = total / static_cast<double>(frames);
    }
    __syncthreads();
    const double mean = s_scalar;

    double sq = 0.0;
    for (int t = tid; t < frames; t += 256) {
        const double d = static_cast<double>(mel[static_cast<size_t>(t) * kNMels + m]) - mean;
        sq += d * d;
    }
    sq = warp_reduce_sum_f64(sq);
    if (lane == 0) {
        s_warp[warp] = sq;
    }
    __syncthreads();

    if (tid == 0) {
        double total_sq = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total_sq += s_warp[w];
        }
        const double var = (frames > 1) ? (total_sq / static_cast<double>(frames - 1)) : 0.0;
        s_scalar = 1.0 / (sqrt(var) + kNormEps);
    }
    __syncthreads();
    const double inv_std = s_scalar;

    for (int t = tid; t < frames; t += 256) {
        const size_t idx = static_cast<size_t>(t) * kNMels + m;
        mel[idx] = static_cast<float>((static_cast<double>(mel[idx]) - mean) * inv_std);
    }
}

}  // namespace mel_detail

struct Mel {
    static constexpr int kSampleRate = mel_detail::kSampleRate;
    static constexpr int kNMels = mel_detail::kNMels;
    static constexpr int kNFft = mel_detail::kNFft;
    static constexpr int kFreqBins = mel_detail::kFreqBins;
    static constexpr int kHopLength = mel_detail::kHopLength;
    static constexpr int kWinLength = mel_detail::kWinLength;
    static constexpr int kMaxSamples = mel_detail::kMaxSamples;

    const float* mel_fb = nullptr;
    const float* window = nullptr;

    template <class Weights>
    void load(const Weights& w) {
        const float* fb = w.f32("fe.mel_fb", {kFreqBins, kNMels});
        const float* win = w.f32("fe.window", {kWinLength});
        if (fb == nullptr || win == nullptr) {
            throw std::runtime_error("cohere::Mel::load: missing fe.mel_fb or fe.window");
        }
        mel_fb = fb;
        window = win;
    }

    void run(cudaStream_t stream, const float* pcm, int samples, float* mel) const {
        if (mel_fb == nullptr || window == nullptr) {
            throw std::runtime_error("cohere::Mel::run: frontend weights not loaded");
        }
        if (pcm == nullptr || mel == nullptr) {
            throw std::invalid_argument("cohere::Mel::run: null device buffer");
        }
        if (samples < kHopLength || samples > kMaxSamples) {
            throw std::invalid_argument(
                "cohere::Mel::run: samples must be in [160, 560000], got " + std::to_string(samples));
        }

        const int frames = samples / kHopLength;
        mel_detail::stft_log_mel_kernel<<<frames, mel_detail::kHalfFft, 0, stream>>>(
            pcm, samples, frames, window, mel_fb, mel);
        check_cuda(cudaGetLastError(), "cohere::Mel stft_log_mel_kernel");

        mel_detail::normalize_mel_kernel<<<kNMels, 256, 0, stream>>>(mel, frames);
        check_cuda(cudaGetLastError(), "cohere::Mel normalize_mel_kernel");
    }
};

}  // namespace cohere
