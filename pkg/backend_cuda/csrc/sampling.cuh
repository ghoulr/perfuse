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

struct StopTokenSet {
    static constexpr uint32_t MAX_EOS = 8u;
    uint32_t ids[MAX_EOS] = {};
    uint32_t count = 0u;

    __host__ __device__ __forceinline__ bool contains(uint32_t tok) const {
        for (uint32_t i = 0u; i < count; ++i) {
            if (ids[i] == tok) return true;
        }
        return false;
    }
};

struct UniformPairF64 {
    double u0;
    double u1;
};

__device__ __forceinline__ UniformPairF64 philox_uniform_f64_pair(uint64_t seed, uint64_t step) {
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
    constexpr double inv2p53 = 1.0 / 9007199254740992.0;
    uint64_t u53_0 = (static_cast<uint64_t>(c0) << 21) | (c1 >> 11);
    uint64_t u53_1 = (static_cast<uint64_t>(c2) << 21) | (c3 >> 11);
    return {static_cast<double>(u53_0) * inv2p53, static_cast<double>(u53_1) * inv2p53};
}

__device__ __forceinline__ double philox_uniform_f64(uint64_t seed, uint64_t step) {
    return philox_uniform_f64_pair(seed, step).u0;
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

struct FilteredDistState {
    double max_logit;
    double total_mass;
    double chunk_mass;
    uint32_t fallback_id;
    uint32_t p_thresh_ord;
    uint32_t keep_eq;
    uint32_t eq_offset;
    bool finite;
};

template<class T>
__device__ __forceinline__ void row_argmax_256(
    const T* __restrict__ row,
    int vocab_size,
    float* s_vals,
    uint32_t* s_idxs
) {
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

    for (unsigned stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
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
}

__device__ __forceinline__ bool is_greedy_temperature(float temperature) {
    if (!(temperature > 0.0f)) return true;
    return !isfinite(1.0f / temperature);
}

// Deterministic 40-bit unsigned fixed-point quantization of exp((x - max) / T) in [0, 1].
// 2^40 == 1099511627776.0f is an exact power-of-two FP32 constant (zero mantissa rounding),
// and max sum across vocab <= 2^20 * 2^40 = 2^60 < 2^64 (overflow-free uint64_t atomicAdd).
__device__ __forceinline__ uint64_t quantize_weight_u40(float w) {
    if (!(w > 0.0f)) return 0ULL;
    if (w >= 1.0f) return (1ULL << 40);
    return static_cast<uint64_t>(__float2ull_rn(w * 1099511627776.0f));
}

// Computes exact Top-K (inclusive ties) & Top-P filtered distribution parameters and
// per-thread contiguous chunk probability masses (unnormalized exp weights) in s_dsum[0..255].
template<class T>
__device__ __forceinline__ FilteredDistState prepare_filtered_dist(
    const T* __restrict__ row,
    const GpuSamplingParams& sp,
    int vocab_size,
    float* s_vals,
    uint32_t* s_idxs,
    uint32_t* s_hist,
    double* s_dsum,
    uint32_t* s_meta,
    double* s_dmeta,
    bool argmax_ready
) {
    if (!argmax_ready) {
        row_argmax_256<T>(row, vocab_size, s_vals, s_idxs);
    }

    if (threadIdx.x == 0) {
        s_dmeta[0] = static_cast<double>(s_vals[0]);
        s_meta[0] = 0u; // k_thresh_ord
    }
    __syncthreads();

    FilteredDistState st{};
    st.max_logit = s_dmeta[0];
    st.fallback_id = s_idxs[0];
    st.finite = isfinite(st.max_logit);
    if (!st.finite) {
        return st;
    }

    const float max_f = static_cast<float>(st.max_logit);
    const float inv_temp = 1.0f / sp.temperature;
    // expf(-30) ~= 9.35e-14: even summed across 256K tokens, contribution < 2.4e-8.
    const float cutoff_val = max_f - 30.0f * sp.temperature;
    const uint16_t min_nz_ord = (cutoff_val > -65504.0f) ? to_ordered(T(cutoff_val)) : 0u;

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
    const uint32_t eff_k_thresh = max(k_thresh_ord, static_cast<uint32_t>(min_nz_ord));

    // 3. Exact deterministic probability mass & Top-P cutoff (if 0 < top_p < 1).
    // Uses exact associative 64-bit fixed-point shared atomicAdd so coarse bin sums and
    // fine bucket sums match identically and are 100% deterministic across thread schedules.
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        unsigned long long* s_qsum = reinterpret_cast<unsigned long long*>(s_dsum);
        s_qsum[threadIdx.x] = 0ULL;
        __syncthreads();
        if ((vocab_size & 7) == 0) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
                Pack8<T> pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ord = to_ordered(elems[k]);
                    if (ord >= eff_k_thresh) {
                        float w = __expf((ordered_to_float<T>(ord) - max_f) * inv_temp);
                        uint64_t q = quantize_weight_u40(w);
                        if (q > 0ULL) atomicAdd(&s_qsum[ord >> 8], static_cast<unsigned long long>(q));
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                uint16_t ord = to_ordered(row[i]);
                if (ord >= eff_k_thresh) {
                    float w = __expf((ordered_to_float<T>(ord) - max_f) * inv_temp);
                    uint64_t q = quantize_weight_u40(w);
                    if (q > 0ULL) atomicAdd(&s_qsum[ord >> 8], static_cast<unsigned long long>(q));
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            uint64_t total_q = 0ULL;
            for (int hi = 0; hi < 256; ++hi) total_q += static_cast<uint64_t>(s_qsum[hi]);
            uint64_t cutoff_q = 1ULL;
            if (total_q > 0ULL) {
                double cutoff_d = static_cast<double>(sp.top_p) * static_cast<double>(total_q);
                cutoff_q = static_cast<uint64_t>(ceil(cutoff_d));
                if (cutoff_q == 0ULL) cutoff_q = 1ULL;
                if (cutoff_q > total_q) cutoff_q = total_q;
            }
            uint64_t cum_q = 0ULL;
            uint32_t phi = 0u;
            uint32_t last_nz_hi = 0u;
            uint64_t cum_before_last_nz = 0ULL;
            bool found_hi = false;
            for (int hi = 255; hi >= 0; --hi) {
                uint64_t bin_q = static_cast<uint64_t>(s_qsum[hi]);
                if (bin_q == 0ULL) continue;
                last_nz_hi = static_cast<uint32_t>(hi);
                cum_before_last_nz = cum_q;
                if (cum_q + bin_q >= cutoff_q) {
                    phi = static_cast<uint32_t>(hi);
                    found_hi = true;
                    break;
                }
                cum_q += bin_q;
            }
            if (!found_hi) {
                phi = last_nz_hi;
                cum_q = cum_before_last_nz;
            }
            uint64_t* s_qmeta = reinterpret_cast<uint64_t*>(s_dmeta);
            s_meta[1] = phi;
            s_qmeta[1] = cum_q;    // exact fixed-point mass strictly above phi
            s_qmeta[2] = cutoff_q; // exact fixed-point target cutoff mass
        }
        __syncthreads();
        uint32_t p_hi = s_meta[1];
        s_hist[threadIdx.x] = 0u;
        __syncthreads();
        if ((vocab_size & 7) == 0) {
            const int vecs = vocab_size >> 3;
            const Pack8<T>* rv = reinterpret_cast<const Pack8<T>*>(row);
            for (int vi = threadIdx.x; vi < vecs; vi += blockDim.x) {
                Pack8<T> pack = rv[vi];
                const T* elems = reinterpret_cast<const T*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint16_t ord = to_ordered(elems[k]);
                    if (ord >= eff_k_thresh && (ord >> 8) == p_hi) {
                        atomicAdd(&s_hist[ord & 0xFFu], 1u);
                    }
                }
            }
        } else {
            for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
                uint16_t ord = to_ordered(row[i]);
                if (ord >= eff_k_thresh && (ord >> 8) == p_hi) {
                    atomicAdd(&s_hist[ord & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint64_t* s_qmeta = reinterpret_cast<const uint64_t*>(s_dmeta);
            uint64_t cum_q = s_qmeta[1];
            const uint64_t cutoff_q = s_qmeta[2];
            uint32_t p_thresh = eff_k_thresh;
            uint32_t keep_eq = 0xFFFFFFFFu;
            uint32_t last_nz_ord = eff_k_thresh;
            uint32_t last_nz_cnt = 0u;
            bool found = false;
            for (int lo = 255; lo >= 0; --lo) {
                uint32_t cnt = s_hist[lo];
                if (cnt == 0u) continue;
                uint16_t ord = static_cast<uint16_t>((p_hi << 8) | lo);
                float wf = __expf((ordered_to_float<T>(ord) - max_f) * inv_temp);
                uint64_t q = quantize_weight_u40(wf);
                last_nz_ord = ord;
                last_nz_cnt = cnt;
                if (q > 0ULL) {
                    uint64_t bin_q = static_cast<uint64_t>(cnt) * q;
                    if (cum_q + bin_q >= cutoff_q) {
                        uint64_t need_q = (cutoff_q > cum_q) ? (cutoff_q - cum_q) : 1ULL;
                        uint64_t keep = (need_q + q - 1ULL) / q;
                        p_thresh = ord;
                        keep_eq = min(cnt, max(1u, static_cast<uint32_t>(keep)));
                        found = true;
                        break;
                    }
                    cum_q += bin_q;
                }
            }
            if (!found && last_nz_cnt > 0u) {
                p_thresh = last_nz_ord;
                keep_eq = last_nz_cnt;
            }
            s_meta[3] = p_thresh;
            s_meta[4] = keep_eq;
        }
    } else if (threadIdx.x == 0) {
        s_meta[3] = k_thresh_ord;
        s_meta[4] = 0xFFFFFFFFu;
    }
    __syncthreads();

    st.p_thresh_ord = s_meta[3];
    st.keep_eq = s_meta[4];

    // 4. Contiguous-chunk prefix counts and mass in ascending token-id order.
    int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
    int c_start = static_cast<int>(threadIdx.x) * chunk;
    int c_end = min(c_start + chunk, vocab_size);

    uint32_t eq_offset = 0u;
    if (st.keep_eq != 0xFFFFFFFFu) {
        uint32_t eq_cnt = 0u;
        for (int i = c_start; i < c_end; ++i) {
            if (to_ordered(row[i]) == st.p_thresh_ord) ++eq_cnt;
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
    st.eq_offset = eq_offset;

    double chunk_mass = 0.0;
    uint32_t eq_seen = eq_offset;
    for (int i = c_start; i < c_end; ++i) {
        uint16_t ord = to_ordered(row[i]);
        if (ord < st.p_thresh_ord) continue;
        bool keep = false;
        if (ord > st.p_thresh_ord) {
            keep = true;
        } else {
            if (st.keep_eq == 0xFFFFFFFFu || eq_seen < st.keep_eq) keep = true;
            ++eq_seen;
        }
        if (keep && ord >= min_nz_ord) {
            chunk_mass += static_cast<double>(__expf((ordered_to_float<T>(ord) - max_f) * inv_temp));
        }
    }
    st.chunk_mass = chunk_mass;
    s_dsum[threadIdx.x] = chunk_mass;
    __syncthreads();

    if (threadIdx.x == 0) {
        double total = 0.0;
        for (int t = 0; t < 256; ++t) total += s_dsum[t];
        s_dmeta[3] = total;
    }
    __syncthreads();
    st.total_mass = s_dmeta[3];
    return st;
}

// Evaluates exact unnormalized weight of `token_id` under `dist`, broadcast to all threads.
template<class T>
__device__ __forceinline__ double eval_filtered_token_weight(
    const T* __restrict__ row,
    uint32_t token_id,
    int vocab_size,
    const FilteredDistState& dist,
    double temp,
    double* s_dmeta
) {
    if (threadIdx.x == 0) s_dmeta[1] = 0.0;
    __syncthreads();
    if (token_id < static_cast<uint32_t>(vocab_size)) {
        int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
        int c_start = static_cast<int>(threadIdx.x) * chunk;
        int c_end = min(c_start + chunk, vocab_size);
        int tok = static_cast<int>(token_id);
        if (tok >= c_start && tok < c_end) {
            uint16_t ord = to_ordered(row[tok]);
            bool keep = false;
            if (ord > dist.p_thresh_ord) {
                keep = true;
            } else if (ord == dist.p_thresh_ord) {
                if (dist.keep_eq == 0xFFFFFFFFu) {
                    keep = true;
                } else {
                    uint32_t eq_seen = dist.eq_offset;
                    for (int i = c_start; i < tok; ++i) {
                        if (to_ordered(row[i]) == dist.p_thresh_ord) ++eq_seen;
                    }
                    keep = (eq_seen < dist.keep_eq);
                }
            }
            if (keep) {
                float inv_t = 1.0f / static_cast<float>(temp);
                s_dmeta[1] = static_cast<double>(__expf((ordered_to_float<T>(ord) - static_cast<float>(dist.max_logit)) * inv_t));
            }
        }
    }
    __syncthreads();
    return s_dmeta[1];
}

// Selects winning chunk from s_dsum[0..255] for uniform u in [0, 1).
__device__ __forceinline__ void select_chunk_from_dsum(
    double u, double total, const double* s_dsum, uint32_t* s_meta, double* s_dmeta
) {
    if (threadIdx.x == 0) {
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
}

// Samples a token from `dist` using chunk masses already loaded into `s_dsum[0..255]`,
// optionally excluding `exclude_id` (pass UINT32_MAX to include all tokens).
template<class T>
__device__ __forceinline__ void sample_from_dist_dsum(
    const T* __restrict__ row,
    int vocab_size,
    const FilteredDistState& dist,
    double temp,
    double u,
    double total,
    uint32_t exclude_id,
    const double* s_dsum,
    uint32_t* s_meta,
    double* s_dmeta,
    uint32_t* out_id
) {
    select_chunk_from_dsum(u, total, s_dsum, s_meta, s_dmeta);
    if (threadIdx.x == s_meta[5]) {
        int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
        int c_start = static_cast<int>(threadIdx.x) * chunk;
        int c_end = min(c_start + chunk, vocab_size);
        double rem = s_dmeta[2];
        double acc = 0.0;
        uint32_t eq_idx = dist.eq_offset;
        uint32_t picked = dist.fallback_id;
        for (int i = c_start; i < c_end; ++i) {
            uint16_t ord = to_ordered(row[i]);
            bool keep = false;
            if (ord > dist.p_thresh_ord) {
                keep = true;
            } else if (ord == dist.p_thresh_ord) {
                if (dist.keep_eq == 0xFFFFFFFFu || eq_idx < dist.keep_eq) keep = true;
                ++eq_idx;
            }
            if (keep && static_cast<uint32_t>(i) != exclude_id) {
                double w = static_cast<double>(__expf((ordered_to_float<T>(ord) - static_cast<float>(dist.max_logit)) * (1.0f / static_cast<float>(temp))));
                if (w > 0.0) {
                    picked = static_cast<uint32_t>(i);
                    acc += w;
                    if (acc > rem) break;
                }
            }
        }
        *out_id = picked;
    }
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

    row_argmax_256<T>(row, vocab_size, s_vals, s_idxs);
    if (is_greedy_temperature(sp.temperature)) {
        if (threadIdx.x == 0) out_ids[s] = s_idxs[0];
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];

    FilteredDistState dist = prepare_filtered_dist<T>(
        row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, true);
    if (!dist.finite || !(dist.total_mass > 0.0) || !isfinite(dist.total_mass)) {
        if (threadIdx.x == 0) out_ids[s] = dist.fallback_id;
        return;
    }

    double u = philox_uniform_f64(sp.seed, sp.step);
    sample_from_dist_dsum<T>(
        row, vocab_size, dist, static_cast<double>(sp.temperature), u, dist.total_mass,
        UINT32_MAX, s_dsum, s_meta, s_dmeta, &out_ids[s]);
}

// ============================================================================
// GPU-Resident Lossless Speculative Rejection Sampling & Residual Resampling
// ============================================================================

struct alignas(16) SpecVerifyRowDesc {
    int32_t seq_idx;          // 0 .. B - 1
    int32_t draft_slot;       // >= 0: index into draft_tokens; < 0: bonus row (k == W_s)
    int32_t draft_logit_slot; // >= 0: index into draft_logits/draft_params; < 0: one-hot q
    int32_t _pad;
};

// Verifies all rows of a B >= 1 speculative batch in parallel on GPU (zero logits D2H).
// - temperature <= 0: exact vectorized argmax greedy comparison.
// - temperature > 0: mathematically lossless rejection sampling:
//     * accept draft d with probability min(1, p(d) / q(d)) using Philox RNG
//     * on rejection, resample from normalized residual norm(max(0, p(x) - q(x)))
//     * on bonus row (draft_slot < 0), sample directly from p(x)
//     * when draft_logits is null or seq_onehot_flags[seq_idx] != 0, treats q as
//       degenerate one-hot delta(x == d) (exact for suffix or deterministic block proposals).
template<class T>
__global__ void speculative_verify_row_kernel(
    const T* __restrict__ target_logits,         // [total_rows, vocab_size]
    const GpuSamplingParams* __restrict__ params,// [total_rows]
    const SpecVerifyRowDesc* __restrict__ descs, // [total_rows]
    const uint32_t* __restrict__ draft_tokens,   // [total_drafts]
    const T* __restrict__ draft_logits,          // optional [total_drafts, vocab_size]
    const GpuSamplingParams* __restrict__ draft_params, // optional [total_drafts]
    const uint8_t* __restrict__ seq_onehot_flags,// optional [B]: nonzero => one-hot q
    uint32_t* __restrict__ out_row_tokens,       // [total_rows]
    uint8_t* __restrict__ out_accepted,          // [total_rows]
    int total_rows,
    int vocab_size
) {
    const int r = blockIdx.x;
    if (r >= total_rows) return;
    const T* t_row = target_logits + static_cast<size_t>(r) * vocab_size;
    const GpuSamplingParams sp = params[r];
    const SpecVerifyRowDesc desc = descs[r];

    __shared__ float s_vals[256];
    __shared__ uint32_t s_idxs[256];

    row_argmax_256<T>(t_row, vocab_size, s_vals, s_idxs);
    if (is_greedy_temperature(sp.temperature)) {
        if (threadIdx.x == 0) {
            uint32_t tok = s_idxs[0];
            out_row_tokens[r] = tok;
            out_accepted[r] = (desc.draft_slot >= 0 && tok == draft_tokens[desc.draft_slot]) ? 1u : 0u;
        }
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ double s_dsum[256];
    __shared__ uint32_t s_meta[8];
    __shared__ double s_dmeta[4];

    const double temp_p = static_cast<double>(sp.temperature);
    FilteredDistState dist_p = prepare_filtered_dist<T>(
        t_row, sp, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, true);

    if (!dist_p.finite || !(dist_p.total_mass > 0.0) || !isfinite(dist_p.total_mass)) {
        if (threadIdx.x == 0) {
            uint32_t tok = dist_p.fallback_id;
            out_row_tokens[r] = tok;
            out_accepted[r] = (desc.draft_slot >= 0 && tok == draft_tokens[desc.draft_slot]) ? 1u : 0u;
        }
        return;
    }

    const UniformPairF64 uv = philox_uniform_f64_pair(sp.seed, sp.step);

    // Bonus row (k == W_s): sample directly from p(x).
    if (desc.draft_slot < 0) {
        if (threadIdx.x == 0) out_accepted[r] = 0u;
        sample_from_dist_dsum<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
            UINT32_MAX, s_dsum, s_meta, s_dmeta, &out_row_tokens[r]);
        return;
    }

    const uint32_t d = draft_tokens[desc.draft_slot];
    const double w_p_d = eval_filtered_token_weight<T>(t_row, d, vocab_size, dist_p, temp_p, s_dmeta);
    const double p_d = w_p_d / dist_p.total_mass;

    const GpuSamplingParams sp_q_raw = (draft_params && desc.draft_logit_slot >= 0)
        ? draft_params[desc.draft_logit_slot] : sp;
    const bool is_onehot = (!draft_logits) || (desc.draft_logit_slot < 0) ||
        (seq_onehot_flags && seq_onehot_flags[desc.seq_idx] != 0u) ||
        is_greedy_temperature(sp_q_raw.temperature);

    if (is_onehot) {
        // One-hot draft distribution q(x) = 1[x == d]: accept with probability p(d).
        if (uv.u0 < p_d) {
            if (threadIdx.x == 0) {
                out_row_tokens[r] = d;
                out_accepted[r] = 1u;
            }
            return;
        }
        // Rejected: residual r(x) = p(x) for x != d, r(d) = 0.
        if (threadIdx.x == 0) out_accepted[r] = 0u;
        int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
        int c_start = static_cast<int>(threadIdx.x) * chunk;
        int c_end = min(c_start + chunk, vocab_size);
        double my_res = dist_p.chunk_mass;
        if (d < static_cast<uint32_t>(vocab_size) &&
            static_cast<int>(d) >= c_start && static_cast<int>(d) < c_end) {
            my_res = my_res > w_p_d ? (my_res - w_p_d) : 0.0;
        }
        s_dsum[threadIdx.x] = my_res;
        __syncthreads();
        if (threadIdx.x == 0) {
            double tot = 0.0;
            for (int t = 0; t < 256; ++t) tot += s_dsum[t];
            s_dmeta[3] = tot;
        }
        __syncthreads();
        const double total_res = s_dmeta[3];
        if (!(total_res > 0.0) || !isfinite(total_res)) {
            // Degenerate rounding guard: p(d) == 1.0, fall back to target dist.
            s_dsum[threadIdx.x] = dist_p.chunk_mass;
            __syncthreads();
            sample_from_dist_dsum<T>(
                t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
                UINT32_MAX, s_dsum, s_meta, s_dmeta, &out_row_tokens[r]);
            return;
        }
        sample_from_dist_dsum<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, total_res,
            d, s_dsum, s_meta, s_dmeta, &out_row_tokens[r]);
        return;
    }

    // Stochastic draft distribution q(x) from draft_logits[draft_logit_slot].
    const T* q_row = draft_logits + static_cast<size_t>(desc.draft_logit_slot) * vocab_size;
    const GpuSamplingParams sp_q = sp_q_raw;
    const double temp_q = static_cast<double>(sp_q.temperature);
    FilteredDistState dist_q = prepare_filtered_dist<T>(
        q_row, sp_q, vocab_size, s_vals, s_idxs, s_hist, s_dsum, s_meta, s_dmeta, false);

    double q_d = 0.0;
    const bool q_valid = dist_q.finite && (dist_q.total_mass > 0.0) && isfinite(dist_q.total_mass);
    if (q_valid) {
        double w_q_d = eval_filtered_token_weight<T>(q_row, d, vocab_size, dist_q, temp_q, s_dmeta);
        q_d = w_q_d / dist_q.total_mass;
    }

    // Accept iff q(d) > 0 and u_acc < min(1, p(d) / q(d)), written division-free as u_acc * q(d) < p(d).
    if (q_d > 0.0 && uv.u0 * q_d < p_d) {
        if (threadIdx.x == 0) {
            out_row_tokens[r] = d;
            out_accepted[r] = 1u;
        }
        return;
    }

    // Rejected: sample from normalized residual norm(max(0, p(x) - q(x))).
    if (threadIdx.x == 0) out_accepted[r] = 0u;
    if (!q_valid || q_d <= 0.0) {
        // Impossible/invalid draft support: fall back to direct target sample p(x).
        s_dsum[threadIdx.x] = dist_p.chunk_mass;
        __syncthreads();
        sample_from_dist_dsum<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
            UINT32_MAX, s_dsum, s_meta, s_dmeta, &out_row_tokens[r]);
        return;
    }

    const int chunk = (vocab_size + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
    const int c_start = static_cast<int>(threadIdx.x) * chunk;
    const int c_end = min(c_start + chunk, vocab_size);
    const double inv_total_p = 1.0 / dist_p.total_mass;
    const double inv_total_q = 1.0 / dist_q.total_mass;

    const float max_p_f = static_cast<float>(dist_p.max_logit);
    const float max_q_f = static_cast<float>(dist_q.max_logit);
    const float inv_temp_p = 1.0f / static_cast<float>(temp_p);
    const float inv_temp_q = 1.0f / static_cast<float>(temp_q);

    double chunk_res = 0.0;
    uint32_t eq_p = dist_p.eq_offset;
    uint32_t eq_q = dist_q.eq_offset;
    for (int i = c_start; i < c_end; ++i) {
        uint16_t ord_p = to_ordered(t_row[i]);
        double px = 0.0;
        if (ord_p >= dist_p.p_thresh_ord) {
            bool kp = (ord_p > dist_p.p_thresh_ord);
            if (!kp) {
                kp = (dist_p.keep_eq == 0xFFFFFFFFu || eq_p < dist_p.keep_eq);
                ++eq_p;
            }
            if (kp) {
                px = static_cast<double>(__expf((ordered_to_float<T>(ord_p) - max_p_f) * inv_temp_p)) * inv_total_p;
            }
        }

        uint16_t ord_q = to_ordered(q_row[i]);
        double qx = 0.0;
        if (ord_q >= dist_q.p_thresh_ord) {
            bool kq = (ord_q > dist_q.p_thresh_ord);
            if (!kq) {
                kq = (dist_q.keep_eq == 0xFFFFFFFFu || eq_q < dist_q.keep_eq);
                ++eq_q;
            }
            if (kq) {
                qx = static_cast<double>(__expf((ordered_to_float<T>(ord_q) - max_q_f) * inv_temp_q)) * inv_total_q;
            }
        }

        if (px > qx) chunk_res += (px - qx);
    }
    s_dsum[threadIdx.x] = chunk_res;
    __syncthreads();

    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int t = 0; t < 256; ++t) tot += s_dsum[t];
        s_dmeta[3] = tot;
    }
    __syncthreads();
    const double total_res = s_dmeta[3];
    if (!(total_res > 0.0) || !isfinite(total_res)) {
        s_dsum[threadIdx.x] = dist_p.chunk_mass;
        __syncthreads();
        sample_from_dist_dsum<T>(
            t_row, vocab_size, dist_p, temp_p, uv.u1, dist_p.total_mass,
            UINT32_MAX, s_dsum, s_meta, s_dmeta, &out_row_tokens[r]);
        return;
    }

    select_chunk_from_dsum(uv.u1, total_res, s_dsum, s_meta, s_dmeta);
    if (threadIdx.x == s_meta[5]) {
        double rem = s_dmeta[2];
        double acc = 0.0;
        uint32_t eq_p2 = dist_p.eq_offset;
        uint32_t eq_q2 = dist_q.eq_offset;
        uint32_t picked = dist_p.fallback_id;
        for (int i = c_start; i < c_end; ++i) {
            uint16_t ord_p = to_ordered(t_row[i]);
            double px = 0.0;
            if (ord_p >= dist_p.p_thresh_ord) {
                bool kp = (ord_p > dist_p.p_thresh_ord);
                if (!kp) {
                    kp = (dist_p.keep_eq == 0xFFFFFFFFu || eq_p2 < dist_p.keep_eq);
                    ++eq_p2;
                }
                if (kp) {
                    px = static_cast<double>(__expf((ordered_to_float<T>(ord_p) - max_p_f) * inv_temp_p)) * inv_total_p;
                }
            }

            uint16_t ord_q = to_ordered(q_row[i]);
            double qx = 0.0;
            if (ord_q >= dist_q.p_thresh_ord) {
                bool kq = (ord_q > dist_q.p_thresh_ord);
                if (!kq) {
                    kq = (dist_q.keep_eq == 0xFFFFFFFFu || eq_q2 < dist_q.keep_eq);
                    ++eq_q2;
                }
                if (kq) {
                    qx = static_cast<double>(__expf((ordered_to_float<T>(ord_q) - max_q_f) * inv_temp_q)) * inv_total_q;
                }
            }

            if (px > qx) {
                picked = static_cast<uint32_t>(i);
                acc += (px - qx);
                if (acc > rem) break;
            }
        }
        out_row_tokens[r] = picked;
    }
}

// Collapses per-row accept flags into prefix acceptance counts A_s (1..W_s+1),
// confirmed token slices, and carry_src indices for B >= 1 sequences.
// Grid: B blocks, Block: 1 thread.
__global__ void speculative_accept_batch_kernel(
    const uint32_t* __restrict__ row_tokens,    // [total_rows]
    const uint8_t* __restrict__ row_accepted,   // [total_rows]
    const uint32_t* __restrict__ query_starts,  // [B + 1]
    uint32_t* __restrict__ out_tokens,          // [total_rows] (compact per-seq at query_starts[s])
    uint32_t* __restrict__ out_counts,          // [B]
    int32_t* __restrict__ carry_src_out,        // [B]
    uint32_t* __restrict__ single_result_buf = nullptr, // optional B==1 [A, tok_0..tok_W] layout
    StopTokenSet stop_eos = {}
) {
    const int s = blockIdx.x;
    const uint32_t qs = query_starts[s];
    const uint32_t qe = query_starts[s + 1];
    const uint32_t W = qe - qs - 1u;

    uint32_t accepted = 0u;
    for (uint32_t k = 0u; k < W; ++k) {
        uint32_t tok = row_tokens[qs + k];
        if (out_tokens) out_tokens[qs + k] = tok;
        if (single_result_buf && s == 0) single_result_buf[1u + k] = tok;
        if (stop_eos.contains(tok)) {
            break;
        }
        if (row_accepted[qs + k] != 0u) {
            ++accepted;
        } else {
            break;
        }
    }
    if (accepted == W) {
        uint32_t bonus = row_tokens[qs + W];
        if (out_tokens) out_tokens[qs + W] = bonus;
        if (single_result_buf && s == 0) single_result_buf[1u + W] = bonus;
    }
    const uint32_t A = accepted + 1u;
    for (uint32_t k = A; k <= W; ++k) {
        if (out_tokens) out_tokens[qs + k] = 0u;
        if (single_result_buf && s == 0) single_result_buf[1u + k] = 0u;
    }
    if (out_counts) out_counts[s] = A;
    if (single_result_buf && s == 0) single_result_buf[0] = A;
    if (carry_src_out) carry_src_out[s] = static_cast<int32_t>(qs + A - 1u);
}
