#pragma once

struct alignas(8) GpuSamplingParams {
    uint64_t seed;
    uint64_t step;
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t _pad;
};
static_assert(sizeof(GpuSamplingParams) == 32, "GpuSamplingParams must be 32 bytes");

__device__ __forceinline__ double philox_uniform_f64(uint64_t seed, uint64_t step) {
    uint32_t c0 = static_cast<uint32_t>(step);
    uint32_t c1 = static_cast<uint32_t>(step >> 32);
    uint32_t c2 = 0x9E3779B9u;
    uint32_t c3 = 0xBB67AE85u;
    uint32_t k0 = static_cast<uint32_t>(seed);
    uint32_t k1 = static_cast<uint32_t>(seed >> 32);
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint64_t p0 = static_cast<uint64_t>(M0) * c0;
        uint64_t p1 = static_cast<uint64_t>(M1) * c2;
        uint32_t hi0 = static_cast<uint32_t>(p0 >> 32);
        uint32_t lo0 = static_cast<uint32_t>(p0);
        uint32_t hi1 = static_cast<uint32_t>(p1 >> 32);
        uint32_t lo1 = static_cast<uint32_t>(p1);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    uint64_t u53 = (static_cast<uint64_t>(c0) << 21) | (c1 >> 11);
    return static_cast<double>(u53) * (1.0 / 9007199254740992.0);
}

template<class T>
__device__ __forceinline__ uint16_t to_ordered(T x) {
    constexpr bool half = std::is_same_v<T, __half>;
    constexpr uint16_t inf = half ? 0x7c00u : 0x7f80u;
    uint16_t raw;
    if constexpr (half) raw = __half_as_ushort(x);
    else raw = __bfloat16_as_ushort(x);
    if ((raw & 0x7FFFu) > inf) {
        raw = 0x8000u | inf; // map NaN to -inf
    } else if (raw == 0x8000u) {
        raw = 0x0000u; // normalize -0.0 to +0.0
    }
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

template<class T>
__device__ __forceinline__ float ordered_to_float(uint16_t ord) {
    uint16_t raw = (ord & 0x8000u) ? static_cast<uint16_t>(ord & 0x7FFFu) : static_cast<uint16_t>(~ord);
    if constexpr (std::is_same_v<T, __half>) return __half2float(__ushort_as_half(raw));
    else return __bfloat162float(__ushort_as_bfloat16(raw));
}

// Sample BF16 or FP16 logits in place. Only token IDs leave the device.
// - temperature <= 0: fast vectorized argmax (tie-break: lowest token id).
// - temperature > 0: exact 2-pass 256-bin 16-bit radix Top-K (inclusive ties) & Top-P + Philox RNG.
template<class T>
__global__ void sample_logits_kernel(
    const T* __restrict__ logits,
    const GpuSamplingParams* __restrict__ params,
    uint32_t* __restrict__ out_ids,
    int num_samples,
    int vocab_size
) {
    int s = blockIdx.x;
    if (s >= num_samples) return;
    const T* row = logits + static_cast<size_t>(s) * vocab_size;
    const GpuSamplingParams sp = params[s];

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];

    {
        float best_val = -INFINITY;
        uint32_t best_idx = 0;

        if ((vocab_size & 7) == 0) {
            int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
                Pack8<T> pack = rv[i];
                uint32_t base = static_cast<uint32_t>(i << 3);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float2 f = unpack2(pack.v[k]);
                    uint32_t idx0 = base + static_cast<uint32_t>(2 * k);
                    if (f.x > best_val) { best_val = f.x; best_idx = idx0; }
                    if (f.y > best_val) { best_val = f.y; best_idx = idx0 + 1u; }
                }
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                float v = float(row[i]);
                if (v > best_val) { best_val = v; best_idx = static_cast<uint32_t>(i); }
            }
        }

        s_vals[threadIdx.x] = best_val;
        s_idxs[threadIdx.x] = best_idx;
        __syncthreads();

        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (threadIdx.x < stride) {
                float ov = s_vals[threadIdx.x + stride];
                uint32_t oi = s_idxs[threadIdx.x + stride];
                if (ov > s_vals[threadIdx.x] || (ov == s_vals[threadIdx.x] && oi < s_idxs[threadIdx.x])) {
                    s_vals[threadIdx.x] = ov;
                    s_idxs[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        if (sp.temperature <= 0.0f) {
            if (threadIdx.x == 0) out_ids[s] = s_idxs[0];
            return;
        }
    }

    // Non-greedy GPU path (arbitrary temperature, top_k, top_p).
    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];   // 0: k_thresh, 1: target_hi, 2: need_in_hi, 3: p_thresh, 4: keep_eq, 5: win_tid
    __shared__ double s_dmeta[3];    // max logit, upper mass, cutoff or residual

    if (threadIdx.x == 0) {
        s_dmeta[0] = static_cast<double>(s_vals[0]);
        s_meta[0] = 0u; // k_thresh_ord
    }
    __syncthreads();
    const double max_logit = s_dmeta[0];
    const uint32_t fallback_id = s_idxs[0];
    if (!isfinite(max_logit)) {
        if (threadIdx.x == 0) out_ids[s] = fallback_id;
        return;
    }

    // 2. Exact Top-K threshold via 2-pass 256-bin 16-bit radix histogram (keeps all ties >= threshold).
    if (sp.top_k > 0u && sp.top_k < static_cast<uint32_t>(vocab_size)) {
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            uint16_t ord = to_ordered(row[i]);
            atomicAdd(&s_hist[ord >> 8], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t cum = 0u;
            uint32_t thi = 0u;
            uint32_t need = sp.top_k;
            for (int hi = 255; hi >= 0; --hi) {
                if (cum + s_hist[hi] >= sp.top_k) {
                    thi = static_cast<uint32_t>(hi);
                    need = sp.top_k - cum;
                    break;
                }
                cum += s_hist[hi];
            }
            s_meta[1] = thi;
            s_meta[2] = need;
        }
        __syncthreads();
        uint32_t target_hi = s_meta[1];
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            uint16_t ord = to_ordered(row[i]);
            if ((ord >> 8) == target_hi) {
                atomicAdd(&s_hist[ord & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t cum = 0u;
            uint32_t need = s_meta[2];
            uint32_t tlo = 0u;
            for (int lo = 255; lo >= 0; --lo) {
                if (cum + s_hist[lo] >= need) {
                    tlo = static_cast<uint32_t>(lo);
                    break;
                }
                cum += s_hist[lo];
            }
            s_meta[0] = (target_hi << 8) | tlo;
        }
        __syncthreads();
    }
    const uint32_t k_thresh_ord = s_meta[0];
    const double temp = static_cast<double>(sp.temperature);

    // 3. Exact probability mass & Top-P cutoff (if 0 < top_p < 1).
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        s_dsum[threadIdx.x] = 0.0;
        __syncthreads();
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            uint16_t ord = to_ordered(row[i]);
            if (ord >= k_thresh_ord) {
                double w = exp((static_cast<double>(ordered_to_float<T>(ord)) - max_logit) / temp);
                if (w > 0.0) {
                    atomicAdd(&s_dsum[ord >> 8], w);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            double total_p = 0.0;
            for (int hi = 0; hi < 256; ++hi) total_p += s_dsum[hi];
            double cutoff = static_cast<double>(sp.top_p) * total_p;
            double cum = 0.0;
            uint32_t phi = 0u;
            for (int hi = 255; hi >= 0; --hi) {
                if (cum + s_dsum[hi] >= cutoff) {
                    phi = static_cast<uint32_t>(hi);
                    break;
                }
                cum += s_dsum[hi];
            }
            s_meta[1] = phi;
            s_dmeta[1] = cum;    // mass strictly above phi
            s_dmeta[2] = cutoff; // target cutoff mass
        }
        __syncthreads();
        uint32_t p_hi = s_meta[1];
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            uint16_t ord = to_ordered(row[i]);
            if (ord >= k_thresh_ord && (ord >> 8) == p_hi) {
                atomicAdd(&s_hist[ord & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            double cum = s_dmeta[1];
            double cutoff = s_dmeta[2];
            uint32_t p_thresh = k_thresh_ord;
            uint32_t keep_eq = 0xFFFFFFFFu;
            for (int lo = 255; lo >= 0; --lo) {
                uint32_t cnt = s_hist[lo];
                if (cnt == 0u) continue;
                uint16_t ord = static_cast<uint16_t>((p_hi << 8) | lo);
                double w = exp((static_cast<double>(ordered_to_float<T>(ord)) - max_logit) / temp);
                if (w > 0.0 && cum + cnt * w >= cutoff) {
                    p_thresh = ord;
                    keep_eq = min(cnt, max(1u, static_cast<uint32_t>(ceil((cutoff - cum) / w))));
                    break;
                }
                cum += cnt * w;
            }
            s_meta[3] = p_thresh;
            s_meta[4] = keep_eq;
        }
    } else if (threadIdx.x == 0) {
        s_meta[3] = k_thresh_ord;
        s_meta[4] = 0xFFFFFFFFu;
    }
    __syncthreads();

    const uint32_t p_thresh_ord = s_meta[3];
    const uint32_t keep_eq = s_meta[4];
    // 4. Contiguous-chunk sampling pass in ascending token-id order.
    int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
    int c_start = static_cast<int>(threadIdx.x) * chunk;
    int c_end = min(c_start + chunk, vocab_size);

    uint32_t eq_offset = 0u;
    if (keep_eq != 0xFFFFFFFFu) {
        uint32_t eq_cnt = 0u;
        for (int i = c_start; i < c_end; ++i) {
            if (to_ordered(row[i]) == p_thresh_ord) ++eq_cnt;
        }
        s_hist[threadIdx.x] = eq_cnt;
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t acc = 0u;
            for (int t = 0; t < 256; ++t) {
                uint32_t v = s_hist[t];
                s_hist[t] = acc;
                acc += v;
            }
        }
        __syncthreads();
        eq_offset = s_hist[threadIdx.x];
    }

    double chunk_mass = 0.0;
    uint32_t eq_seen = eq_offset;
    for (int i = c_start; i < c_end; ++i) {
        uint16_t ord = to_ordered(row[i]);
        bool keep = false;
        if (ord > p_thresh_ord) {
            keep = true;
        } else if (ord == p_thresh_ord) {
            if (keep_eq == 0xFFFFFFFFu || eq_seen < keep_eq) keep = true;
            ++eq_seen;
        }
        if (keep) {
            chunk_mass += exp((static_cast<double>(ordered_to_float<T>(ord)) - max_logit) / temp);
        }
    }
    s_dsum[threadIdx.x] = chunk_mass;
    __syncthreads();

    if (threadIdx.x == 0) {
        double u = philox_uniform_f64(sp.seed, sp.step);
        double total = 0.0;
        for (int t = 0; t < 256; ++t) total += s_dsum[t];
        double target = u * total;
        double acc = 0.0;
        uint32_t win = 256u;
        double rem = 0.0;
        uint32_t last_nz = 0u;
        for (int t = 0; t < 256; ++t) {
            if (s_dsum[t] > 0.0) last_nz = static_cast<uint32_t>(t);
            if (acc + s_dsum[t] > target) {
                win = static_cast<uint32_t>(t);
                rem = target - acc;
                break;
            }
            acc += s_dsum[t];
        }
        if (win == 256u) {
            win = last_nz;
            rem = s_dsum[last_nz];
        }
        s_meta[5] = win;
        s_dmeta[2] = rem;
    }
    __syncthreads();

    if (threadIdx.x == s_meta[5]) {
        double rem = s_dmeta[2];
        double acc = 0.0;
        uint32_t eq_idx = eq_offset;
        uint32_t picked = fallback_id;
        for (int i = c_start; i < c_end; ++i) {
            uint16_t ord = to_ordered(row[i]);
            bool keep = false;
            if (ord > p_thresh_ord) {
                keep = true;
            } else if (ord == p_thresh_ord) {
                if (keep_eq == 0xFFFFFFFFu || eq_idx < keep_eq) keep = true;
                ++eq_idx;
            }
            if (keep) {
                double w = exp((static_cast<double>(ordered_to_float<T>(ord)) - max_logit) / temp);
                if (w > 0.0) {
                    picked = static_cast<uint32_t>(i);
                    acc += w;
                    if (acc > rem) break;
                }
            }
        }
        out_ids[s] = picked;
    }
}
