#pragma once

// Format reference: FITQ 2.0, Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq).
// Independent CUDA decoder for the 15 unified FITQ 2.0 trellis codes
// (fq0p5..fq6, identified by W = uint32 words per 16x16 tile) and plain8 (W = 64).

#include "gpu_compat.cuh"
#include <cstdint>

namespace fitq {

// View of a FITQ 2.0 linear matrix (packed trellis streams or row-major plain8).
struct View {
    const void* data = nullptr; // U32 packed streams input major, or U8 plain8 row major
    const float* scales = nullptr;
    const uint32_t* in_signs = nullptr;
    const uint32_t* out_signs = nullptr;
    int inputs = 0, outputs = 0, words = 0, rot_in = 1, rot_out = 1;
    float unit = 1.f;
};

namespace codec_detail {

enum class CoarseMode : uint8_t {
    V16Lin = 0,
    V16Tern = 1,
    U4V8 = 2,
    Q2 = 3,
    Q3 = 4,
    Q4 = 5,
};

struct CodeSpec {
    uint8_t v_shift; // log2(V): 2 (V=4), 3 (V=8), 4 (V=16); 0 if invalid.
    uint8_t l;       // Coarse circular window width in bits (24 or 32).
    uint8_t ks_c;    // Coarse bits shifted in per step (6, 7, 8, 10, or 12).
    uint8_t w_c;     // Coarse uint32 words per 16x16 tile: (256 / V) * ks_c / 32.
    uint8_t f_bits;  // Planar fine bits per weight (0..4).
    uint8_t sc;      // Coarse multiplier in q = sc * c + delta * f.
    uint8_t delta;   // Fine multiplier in q = sc * c + delta * f.
    CoarseMode mode;
    float centre;
};

__host__ __device__ __forceinline__ constexpr CodeSpec code_spec(int words) {
    constexpr CodeSpec kInvalid{0, 0, 0, 0, 0, 0, 0, CoarseMode::V16Lin, 0.0f};
    constexpr CodeSpec kTable[23] = {
        {4, 32,  8,  4, 0, 1, 0, CoarseMode::V16Lin,    1.5f}, //  4: fq0p5
        {4, 32, 12,  6, 0, 1, 0, CoarseMode::V16Tern,   1.0f}, //  6: fq0p75
        {3, 32,  8,  8, 0, 1, 0, CoarseMode::U4V8,      7.5f}, //  8: fq1
        {3, 32, 10, 10, 0, 1, 0, CoarseMode::Q2,       15.0f}, // 10: fq1p25
        {3, 32, 12, 12, 0, 1, 0, CoarseMode::Q2,       15.0f}, // 12: fq1p5
        {2, 32,  7, 14, 0, 1, 0, CoarseMode::Q2,       15.0f}, // 14: fq1p75
        {2, 32,  8, 16, 0, 1, 0, CoarseMode::Q3,       22.5f}, // 16: fq2
        kInvalid,                                              // 18
        {2, 32, 10, 20, 0, 1, 0, CoarseMode::Q3,       22.5f}, // 20: fq2p5
        kInvalid,                                              // 22
        {2, 32,  8, 16, 1, 1, 8, CoarseMode::Q2,       19.0f}, // 24: fq3
        kInvalid,                                              // 26
        {2, 24,  6, 12, 2, 1, 4, CoarseMode::Q2,       21.0f}, // 28: fq3p5
        kInvalid,                                              // 30
        {2, 32,  8, 16, 2, 1, 4, CoarseMode::Q3,       28.5f}, // 32: fq4
        kInvalid,                                              // 34
        {2, 32, 10, 20, 2, 1, 4, CoarseMode::Q3,       28.5f}, // 36: fq4p5
        kInvalid,                                              // 38
        {2, 32,  8, 16, 3, 4, 7, CoarseMode::Q3,      114.5f}, // 40: fq5
        kInvalid,                                              // 42
        {2, 24,  6, 12, 4, 3, 4, CoarseMode::Q3,       97.5f}, // 44: fq5p5
        kInvalid,                                              // 46
        {2, 32,  8, 16, 4, 3, 4, CoarseMode::Q4,      120.0f}, // 48: fq6
    };
    if ((words & 1) != 0 || words < 4 || words > 48) {
        return kInvalid;
    }
    return kTable[(words >> 1) - 2];
}

// Bit-packed spec tables for all 15 trellis codes (dense index d = 0..14, invalid d = 15 -> 0).
// Pure-register immediate shifts (zero global/constant memory loads) allow LLVM LICM to hoist
// the entire decode4/decode8 address, shift, and hash plan above outer K-block loops.
// Storing v_shift - 2 in 2 bits ensures v_shift >= 2 even for d = 15 (no negative shift UB).
struct SpecBitTables {
    uint32_t v_shift_m2 = 0; // 2 bits/entry: v_shift - 2 in {0, 1, 2}
    uint64_t ks_c       = 0; // 4 bits/entry: ks_c in {6, 7, 8, 10, 12}
    uint64_t wc_half    = 0; // 4 bits/entry: w_c >> 1 in {2..10}
    uint32_t f_shift    = 0; // 2 bits/entry: 3 (f=1/3), 2 (f=2), 1 (f=4), 0 (f=0)
};

__host__ __device__ __forceinline__ constexpr SpecBitTables make_spec_bit_tables() {
    constexpr int kCodes[15] = {4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48};
    SpecBitTables t{};
    for (unsigned d = 0u; d < 15u; ++d) {
        const CodeSpec sp = code_spec(kCodes[d]);
        const uint32_t fs = (sp.f_bits == 1 || sp.f_bits == 3) ? 3u
                          : sp.f_bits == 2                     ? 2u
                          : sp.f_bits == 4                     ? 1u
                                                               : 0u;
        t.v_shift_m2 |= static_cast<uint32_t>(sp.v_shift - 2u) << (d * 2u);
        t.ks_c       |= static_cast<uint64_t>(sp.ks_c) << (d * 4u);
        t.wc_half    |= static_cast<uint64_t>(sp.w_c >> 1) << (d * 4u);
        t.f_shift    |= fs << (d * 2u);
    }
    return t;
}

constexpr SpecBitTables kSpecBits = make_spec_bit_tables();

// Map valid FITQ 2.0 word count to dense index d in [0..14], or 15 if invalid.
__host__ __device__ __forceinline__ constexpr unsigned code_index(int words) {
    const unsigned uw = static_cast<unsigned>(words);
    const bool ok = (uw >= 4u && uw <= 48u) &&
                    ((uw <= 16u) ? ((uw & 1u) == 0u) : ((uw & 3u) == 0u));
    return ok ? ((uw <= 16u) ? ((uw >> 1) - 2u) : ((uw >> 2) + 2u)) : 15u;
}

// Bit-select hash multipliers avoid LLVM SwitchToLookupTable emitting .global loads.
__host__ __device__ __forceinline__ constexpr uint32_t hash_k0_even(int t) {
    return (t & 2) ? 0x67BC822Du : 0xA4B0A0D3u;
}

__host__ __device__ __forceinline__ constexpr uint32_t hash_k0_odd(int t) {
    return (t & 2) ? 0xED744423u : 0x56A38BFBu;
}

__host__ __device__ __forceinline__ constexpr uint32_t hash_k1_even(int t) {
    return (t & 2) ? 0x30541CA5u : 0xCA260199u;
}

__host__ __device__ __forceinline__ constexpr uint32_t hash_k1_odd(int t) {
    return (t & 2) ? 0x6764AA37u : 0xE0A3BAE7u;
}

__host__ __device__ __forceinline__ constexpr uint32_t hash_k0(int ph) {
    return (ph & 1) ? hash_k0_odd(ph) : hash_k0_even(ph);
}

__host__ __device__ __forceinline__ constexpr uint32_t hash_k1(int ph) {
    return (ph & 1) ? hash_k1_odd(ph) : hash_k1_even(ph);
}

// Per-byte sum of low and high nibbles (0..30 per byte, no inter-byte carry/borrow).
__host__ __device__ __forceinline__ uint32_t q2_nibbles(uint32_t x) {
    return x - 15u * ((x >> 4) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t eval_q3(uint32_t state, uint32_t k0, uint32_t k1) {
    return q2_nibbles(state * k0) + ((state * k1) & 0x0F0F0F0Fu);
}

__device__ __forceinline__ uint32_t eval_q4(uint32_t state, uint32_t k0, uint32_t k1) {
    return q2_nibbles(state * k0) + q2_nibbles(state * k1);
}

// Extract fine word for f_bits == 3 (fq5) given group pointer grp = fine + 3 * (t >> 3) and s = t & 7.
__device__ __forceinline__ uint32_t read_fine3_quad_grp(const uint32_t* grp, int s) {
    if (s < 6) {
        return (grp[s >> 1] >> ((s & 1) ? 3 : 0)) & 0x07070707u;
    }
    if (s == 6) {
        return ((grp[0] >> 6) & 0x03030303u) | ((grp[1] >> 4) & 0x04040404u);
    }
    return ((grp[1] >> 7) & 0x01010101u) | ((grp[2] >> 5) & 0x06060606u);
}

// Extract fine pair (fw0, fw1) for f_bits == 3 (fq5) given group pointer grp = fine + 3 * (t0 >> 3)
// and even s0 = t0 & 7 in {0, 2, 4, 6}.
__device__ __forceinline__ void read_fine3_pair_grp(
    const uint32_t* grp, int s0, uint32_t& fw0, uint32_t& fw1
) {
    if (s0 < 6) {
        const uint32_t g = grp[s0 >> 1];
        fw0 = g & 0x07070707u;
        fw1 = (g >> 3) & 0x07070707u;
    } else {
        const uint32_t g0 = grp[0];
        const uint32_t g1 = grp[1];
        const uint32_t g2 = grp[2];
        fw0 = ((g0 >> 6) & 0x03030303u) | ((g1 >> 4) & 0x04040404u);
        fw1 = ((g1 >> 7) & 0x01010101u) | ((g2 >> 5) & 0x06060606u);
    }
}

} // namespace codec_detail

// Exact mathematical centre for each FITQ 2.0 code W (128 for plain8, 0 for unknown).
__host__ __device__ __forceinline__ constexpr float centre(int words) {
    return words == 64 ? 128.0f : codec_detail::code_spec(words).centre;
}

// Decode 4 consecutive input columns starting at logical row-major index i (multiple of 4,
// 0..252) inside a 16x16 tile. Returns 4 unsigned q bytes packed low byte first.
// Single CTA-uniform jump on dense code index d (0..14) with hoisted register-only spec plan;
// constant-folds cleanly to a single branchless arm when words is compile-time constant.
__device__ __forceinline__ uint32_t decode4(const uint32_t* tile, int words, int i) {
    if (words == 64) {
        return tile[i >> 2];
    }
    const unsigned d = codec_detail::code_index(words);
    const unsigned d2 = d * 2u;
    const unsigned d4 = d * 4u;
    const int v_shift_m2 = static_cast<int>((codec_detail::kSpecBits.v_shift_m2 >> d2) & 3u);
    const int ks_c = static_cast<int>((codec_detail::kSpecBits.ks_c >> d4) & 15u);
    const int w_c = static_cast<int>(((codec_detail::kSpecBits.wc_half >> d4) & 15u) << 1);
    const int f_shift = static_cast<int>((codec_detail::kSpecBits.f_shift >> d2) & 3u);

    const int t = i >> (v_shift_m2 + 2);
    const int q = (i >> 2) & ((1 << v_shift_m2) - 1);
    const int end_bit = (t + 1) * ks_c;
    const int wi = (end_bit - 1) >> 5;
    const unsigned shift = (0u - static_cast<unsigned>(end_bit)) & 31u;
    const int prev = (wi == 0) ? (w_c - 1) : (wi - 1);
    const int f_off = t >> f_shift;
    const int fine_idx = w_c + ((d == 12u) ? (3 * f_off) : f_off);
    const int ph = t & 3;
    const uint32_t k0 = codec_detail::hash_k0(ph);
    const uint32_t k1 = codec_detail::hash_k1(ph);
    if (d >= 15u) {
        return 0u;
    }
    // Branchless circular window: shf.r.wrap.b32 with shift == 0 returns tile[wi], prev in [0, w_c - 1].
    const uint32_t state = __funnelshift_r(tile[wi], tile[prev], shift);

    switch (d) {
        case 0u: // W=4 (fq0p5): V16Lin
            return ((state * k0) >> (2 * q)) & 0x03030303u;
        case 1u: { // W=6 (fq0p75): V16Tern
            const uint32_t a = state * k0;
            return ((a - ((a >> 1) & 0x55555555u)) >> (2 * q)) & 0x03030303u;
        }
        case 2u: // W=8 (fq1): U4V8
            return ((state * k0) >> (4 * q)) & 0x0F0F0F0Fu;
        case 3u: // W=10 (fq1p25): V8 Q2
        case 4u: // W=12 (fq1p5): V8 Q2
            return codec_detail::q2_nibbles(state * (q ? k1 : k0));
        case 5u: // W=14 (fq1p75): V4 Q2, f=0
            return codec_detail::q2_nibbles(state * k0);
        case 6u: // W=16 (fq2): V4 Q3, f=0
        case 7u: // W=20 (fq2p5): V4 Q3, f=0
            return codec_detail::eval_q3(state, k0, k1);
        case 8u: { // W=24 (fq3): V4 Q2, f=1
            const uint32_t fw = (tile[fine_idx] >> (t & 7)) & 0x01010101u;
            return codec_detail::q2_nibbles(state * k0) + (fw << 3);
        }
        case 9u: { // W=28 (fq3p5): V4 Q2, L=24, f=2
            const uint32_t fw = (tile[fine_idx] >> ((t & 3) << 1)) & 0x03030303u;
            return codec_detail::q2_nibbles((state & 0x00FFFFFFu) * k0) + (fw << 2);
        }
        case 10u: // W=32 (fq4): V4 Q3, f=2
        case 11u: { // W=36 (fq4p5): V4 Q3, f=2
            const uint32_t fw = (tile[fine_idx] >> ((t & 3) << 1)) & 0x03030303u;
            return codec_detail::eval_q3(state, k0, k1) + (fw << 2);
        }
        case 12u: { // W=40 (fq5): V4 Q3, f=3
            const uint32_t fw = codec_detail::read_fine3_quad_grp(tile + fine_idx, t & 7);
            return 4u * codec_detail::eval_q3(state, k0, k1) + 7u * fw;
        }
        case 13u: { // W=44 (fq5p5): V4 Q3, L=24, f=4
            const uint32_t fw = (tile[fine_idx] >> ((t & 1) << 2)) & 0x0F0F0F0Fu;
            return 3u * codec_detail::eval_q3(state & 0x00FFFFFFu, k0, k1) + (fw << 2);
        }
        case 14u: { // W=48 (fq6): V4 Q4, f=4
            const uint32_t fw = (tile[fine_idx] >> ((t & 1) << 2)) & 0x0F0F0F0Fu;
            return 3u * codec_detail::eval_q4(state, k0, k1) + (fw << 2);
        }
        default:
            __builtin_unreachable();
    }
}

// Decode 8 consecutive input columns starting at logical row-major index base_i (multiple of 8,
// 0..248) inside a 16x16 tile. Share address and hash calculations across both groups
// of four and let fixed-width kernels fold the codebook switch at compile time.
__device__ __forceinline__ void decode8(
    const uint32_t* tile, int words, int base_i, uint32_t& w0, uint32_t& w1
) {
    if (words == 64) {
        w0 = tile[base_i >> 2];
        w1 = tile[(base_i >> 2) + 1];
        return;
    }
    const unsigned d = codec_detail::code_index(words);
    const unsigned d2 = d * 2u;
    const unsigned d4 = d * 4u;
    const int v_shift_m2 = static_cast<int>((codec_detail::kSpecBits.v_shift_m2 >> d2) & 3u);
    const int ks_c = static_cast<int>((codec_detail::kSpecBits.ks_c >> d4) & 15u);
    const int w_c = static_cast<int>(((codec_detail::kSpecBits.wc_half >> d4) & 15u) << 1);
    const int f_shift = static_cast<int>((codec_detail::kSpecBits.f_shift >> d2) & 3u);

    // Loop-invariant indices, shifts, and hash constants hoisted above outer K-block loops.
    const int t0 = base_i >> (v_shift_m2 + 2);
    const int eb0 = (t0 + 1) * ks_c;
    const int wi0 = (eb0 - 1) >> 5;
    const unsigned sh0 = (0u - static_cast<unsigned>(eb0)) & 31u;
    const int prev0 = (wi0 == 0) ? (w_c - 1) : (wi0 - 1);

    const int eb1 = eb0 + ks_c;
    const bool cross = (((eb1 - 1) >> 5) != wi0);
    const unsigned sh1 = (0u - static_cast<unsigned>(eb1)) & 31u;

    const int f_off = t0 >> f_shift;
    const int fine_idx = w_c + ((d == 12u) ? (3 * f_off) : f_off);
    const int fsh = (f_shift == 3) ? (t0 & 7) : ((base_i >> 1) & 4);

    const int ph0 = t0 & 3;
    const uint32_t k0_0 = codec_detail::hash_k0(ph0);
    const uint32_t k1_0 = codec_detail::hash_k1(ph0);
    const uint32_t k0_1 = codec_detail::hash_k0_odd(t0);
    const uint32_t k1_1 = codec_detail::hash_k1_odd(t0);

    if (d >= 15u) {
        w0 = 0u;
        w1 = 0u;
        return;
    }

    const uint32_t w_prev0 = tile[prev0];
    const uint32_t w_cur = tile[wi0];
    const uint32_t s0 = __funnelshift_r(w_cur, w_prev0, sh0);

    auto read_s1_cross = [&]() __attribute__((always_inline)) -> uint32_t {
        uint32_t lo = w_cur;
        uint32_t hi = w_prev0;
        if (cross) {
            lo = tile[wi0 + 1];
            hi = w_cur;
        }
        return __funnelshift_r(lo, hi, sh1);
    };

    switch (d) {
        case 0u: { // W=4 (fq0p5): V16Lin
            const uint32_t a = (s0 * k0_0) >> fsh;
            w0 = a & 0x03030303u;
            w1 = (a >> 2) & 0x03030303u;
            return;
        }
        case 1u: { // W=6 (fq0p75): V16Tern
            uint32_t a = s0 * k0_0;
            a = (a - ((a >> 1) & 0x55555555u)) >> fsh;
            w0 = a & 0x03030303u;
            w1 = (a >> 2) & 0x03030303u;
            return;
        }
        case 2u: { // W=8 (fq1): U4V8
            const uint32_t a = s0 * k0_0;
            w0 = a & 0x0F0F0F0Fu;
            w1 = (a >> 4) & 0x0F0F0F0Fu;
            return;
        }
        case 3u:   // W=10 (fq1p25): V8 Q2
        case 4u: { // W=12 (fq1p5): V8 Q2
            w0 = codec_detail::q2_nibbles(s0 * k0_0);
            w1 = codec_detail::q2_nibbles(s0 * k1_0);
            return;
        }
        case 5u: { // W=14 (fq1p75): V4 Q2, ks=7, f=0
            w0 = codec_detail::q2_nibbles(s0 * k0_0);
            w1 = codec_detail::q2_nibbles(read_s1_cross() * k0_1);
            return;
        }
        case 6u: { // W=16 (fq2): V4 Q3, ks=8, f=0
            w0 = codec_detail::eval_q3(s0, k0_0, k1_0);
            w1 = codec_detail::eval_q3(__funnelshift_r(w_cur, w_prev0, sh1), k0_1, k1_1);
            return;
        }
        case 7u: { // W=20 (fq2p5): V4 Q3, ks=10, f=0
            w0 = codec_detail::eval_q3(s0, k0_0, k1_0);
            w1 = codec_detail::eval_q3(read_s1_cross(), k0_1, k1_1);
            return;
        }
        case 8u: { // W=24 (fq3): V4 Q2, ks=8, f=1
            const uint32_t f = tile[fine_idx] >> fsh;
            w0 = codec_detail::q2_nibbles(s0 * k0_0) + ((f << 3) & 0x08080808u);
            w1 = codec_detail::q2_nibbles(__funnelshift_r(w_cur, w_prev0, sh1) * k0_1) + ((f << 2) & 0x08080808u);
            return;
        }
        case 9u: { // W=28 (fq3p5): V4 Q2, L=24, ks=6, f=2
            const uint32_t f = tile[fine_idx] >> fsh;
            w0 = codec_detail::q2_nibbles((s0 & 0x00FFFFFFu) * k0_0) + ((f << 2) & 0x0C0C0C0Cu);
            w1 = codec_detail::q2_nibbles((read_s1_cross() & 0x00FFFFFFu) * k0_1) + (f & 0x0C0C0C0Cu);
            return;
        }
        case 10u: { // W=32 (fq4): V4 Q3, ks=8, f=2
            const uint32_t f = tile[fine_idx] >> fsh;
            w0 = codec_detail::eval_q3(s0, k0_0, k1_0) + ((f << 2) & 0x0C0C0C0Cu);
            w1 = codec_detail::eval_q3(__funnelshift_r(w_cur, w_prev0, sh1), k0_1, k1_1) + (f & 0x0C0C0C0Cu);
            return;
        }
        case 11u: { // W=36 (fq4p5): V4 Q3, ks=10, f=2
            const uint32_t f = tile[fine_idx] >> fsh;
            w0 = codec_detail::eval_q3(s0, k0_0, k1_0) + ((f << 2) & 0x0C0C0C0Cu);
            w1 = codec_detail::eval_q3(read_s1_cross(), k0_1, k1_1) + (f & 0x0C0C0C0Cu);
            return;
        }
        case 12u: { // W=40 (fq5): V4 Q3, ks=8, f=3
            uint32_t fw0, fw1;
            codec_detail::read_fine3_pair_grp(tile + fine_idx, fsh, fw0, fw1);
            w0 = 4u * codec_detail::eval_q3(s0, k0_0, k1_0) + 7u * fw0;
            w1 = 4u * codec_detail::eval_q3(__funnelshift_r(w_cur, w_prev0, sh1), k0_1, k1_1) + 7u * fw1;
            return;
        }
        case 13u: { // W=44 (fq5p5): V4 Q3, L=24, ks=6, f=4
            const uint32_t f = tile[fine_idx];
            w0 = 3u * codec_detail::eval_q3(s0 & 0x00FFFFFFu, k0_0, k1_0) + ((f << 2) & 0x3C3C3C3Cu);
            w1 = 3u * codec_detail::eval_q3(read_s1_cross() & 0x00FFFFFFu, k0_1, k1_1) + ((f >> 2) & 0x3C3C3C3Cu);
            return;
        }
        case 14u: { // W=48 (fq6): V4 Q4, ks=8, f=4
            const uint32_t f = tile[fine_idx];
            w0 = 3u * codec_detail::eval_q4(s0, k0_0, k1_0) + ((f << 2) & 0x3C3C3C3Cu);
            w1 = 3u * codec_detail::eval_q4(__funnelshift_r(w_cur, w_prev0, sh1), k0_1, k1_1) + ((f >> 2) & 0x3C3C3C3Cu);
            return;
        }
        default:
            __builtin_unreachable();
    }
}

} // namespace fitq
