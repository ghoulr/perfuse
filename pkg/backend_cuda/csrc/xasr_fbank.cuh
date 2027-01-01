#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include "gpu_compat.cuh"
#include <stdexcept>
#include <string>

// GPU-resident Kaldi 80-bin log-mel fbank frontend for X-ASR (16 kHz mono).
// Matches sherpa-onnx OnlineRecognizer defaults:
//   samp_freq=16000, num_bins=80, frame_length_ms=25 (400), frame_shift_ms=10 (160),
//   padded_window_size=512, snip_edges=false, dither=0, normalize_samples=true,
//   remove_dc_offset=true, preemph_coeff=0.97, window_type="povey",
//   low_freq=20, high_freq=-400 (7600 Hz), use_power=true, use_log_fbank=true,
//   use_log_floor=true, eps=FLT_EPSILON (2^-23), is_librosa=false, use_energy=false.
namespace xasr {

namespace fbank_detail {

constexpr int kSampleRate = 16000;
constexpr int kNumMelBins = 80;
using asr_fft::kNFft;
using asr_fft::kHalfFft;
constexpr int kFrameShift = 160;
constexpr int kFrameLength = 400;
constexpr int kStartOffset = kFrameShift / 2 - kFrameLength / 2;  // -120 (snip_edges=false)

constexpr float kInvInt16Scale = 1.0f / 32768.0f;
constexpr float kPreemph = 0.97f;
constexpr float kLowFreq = 20.0f;
constexpr float kHighFreq = 0.5f * static_cast<float>(kSampleRate) - 400.0f;  // 7600 Hz
constexpr float kFftBinWidth = static_cast<float>(kSampleRate) / static_cast<float>(kNFft);
constexpr float kLogEps = 0x1p-23f;  // FLT_EPSILON

__device__ __forceinline__ float mel_scale(float freq) {
    return 1127.0f * logf(1.0f + freq / 700.0f);
}

__device__ __forceinline__ float load_pcm_sample(
    const int16_t* __restrict__ pcm,
    int samples,
    int64_t idx) {
    if (idx < 0) {
        idx = -idx - 1;
    }
    if (idx >= static_cast<int64_t>(samples)) {
        return 0.0f;
    }
    return static_cast<float>(pcm[idx]) * kInvInt16Scale;
}

__device__ __forceinline__ float povey_window(int j) {
    const double a = (asr_fft::kTwoPi / static_cast<double>(kFrameLength - 1)) * static_cast<double>(j);
    const double base = 0.5 - 0.5 * cos(a);
    return static_cast<float>(pow(base > 0.0 ? base : 0.0, 0.85));
}

// One 256-thread block per output frame: fused reflection/zero-padded int16 load,
// DC offset removal, in-frame pre-emphasis, Povey windowing, 512-point radix-2 FFT,
// power spectrum, Kaldi 80-bin triangular mel filterbank, and log floor.
static __global__ void kaldi_fbank_kernel(
    const int16_t* __restrict__ pcm,
    int samples,
    float* __restrict__ features, int offset) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wave[kFrameLength];
    __shared__ float s_re[kNFft];
    __shared__ float s_im[kNFft];
    __shared__ float s_warp[8];
    __shared__ float s_mean;

    // 1. Load 400 samples with leading reflection and zero padding past `samples`.
    const int64_t frame_start = static_cast<int64_t>(t) * kFrameShift + kStartOffset + offset;
    const float x0 = load_pcm_sample(pcm, samples, frame_start + tid);
    const int j1 = tid + kHalfFft;
    const float x1 = j1 < kFrameLength ? load_pcm_sample(pcm, samples, frame_start + j1) : 0.0f;

    // 2. Remove per-frame DC offset.
    const float sum = warp_reduce_sum(x0 + x1);
    if (lane == 0) {
        s_warp[warp] = sum;
    }
    __syncthreads();

    if (tid == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += s_warp[w];
        }
        s_mean = total / static_cast<float>(kFrameLength);
    }
    __syncthreads();

    const float mean = s_mean;
    s_wave[tid] = x0 - mean;
    if (j1 < kFrameLength) {
        s_wave[j1] = x1 - mean;
    }

    __syncthreads();

    // 3. In-frame pre-emphasis, Povey window and right zero-padding.
    const float prev0 = (tid > 0) ? s_wave[tid - 1] : s_wave[0];
    const float val0 = (s_wave[tid] - kPreemph * prev0) * povey_window(tid);

    float val1 = 0.0f;
    if (j1 < kFrameLength) {
        val1 = (s_wave[j1] - kPreemph * s_wave[j1 - 1]) * povey_window(j1);
    }

    // 4. Power spectrum for bins [0..255] in s_re and their mel frequencies in s_im.
    asr_fft::power_spectrum(val0, val1, s_re, s_im);
    s_im[tid] = mel_scale(kFftBinWidth * static_cast<float>(tid));
    __syncthreads();

    // 5. Kaldi 80-bin triangular mel filterbank projection and log floor.
    if (tid < kNumMelBins) {
        const float mel_low = mel_scale(kLowFreq);
        const float mel_high = mel_scale(kHighFreq);
        const float mel_delta = (mel_high - mel_low) / static_cast<float>(kNumMelBins + 1);

        const float left_mel = mel_low + static_cast<float>(tid) * mel_delta;
        const float center_mel = mel_low + static_cast<float>(tid + 1) * mel_delta;
        const float right_mel = mel_low + static_cast<float>(tid + 2) * mel_delta;

        const float left_hz = 700.0f * (expf(left_mel / 1127.0f) - 1.0f);
        const float right_hz = 700.0f * (expf(right_mel / 1127.0f) - 1.0f);

        int k_begin = static_cast<int>(floorf(left_hz / kFftBinWidth)) - 1;
        int k_end = static_cast<int>(ceilf(right_hz / kFftBinWidth)) + 1;
        if (k_begin < 0) k_begin = 0;
        if (k_end >= kHalfFft) k_end = kHalfFft - 1;

        float energy = 0.0f;
        for (int k = k_begin; k <= k_end; ++k) {
            const float mel = s_im[k];
            if (mel > left_mel && mel < right_mel) {
                const float w = (mel <= center_mel)
                    ? (mel - left_mel) / (center_mel - left_mel)
                    : (right_mel - mel) / (right_mel - center_mel);
                energy = fmaf(w, s_re[k], energy);
            }
        }

        features[static_cast<size_t>(t) * kNumMelBins + tid] = logf(fmaxf(energy, kLogEps));
    }
}

}  // namespace fbank_detail

inline void fbank(cudaStream_t stream, const int16_t* pcm, int samples, float* features, int frames, int offset = 0) {
    fbank_detail::kaldi_fbank_kernel<<<frames, fbank_detail::kHalfFft, 0, stream>>>(
        pcm, samples, features, offset);
}

}  // namespace xasr
