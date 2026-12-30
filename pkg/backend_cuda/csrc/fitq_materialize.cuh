#pragma once

// Format reference: FITQ 2.0, Copyright 2026 Morrowmake (https://github.com/Morrowmake/fitq).
// Load-time GPU unrotation and materialization for FITQ 2.0 auxiliary matrices
// (HC mixers, PLE projections, optional vision linears), plus on-the-fly
// per-element int8row embedding dequantization.
// Expects DeviceBuf and check_cuda in the enclosing scope (perfuse_cuda_ops.cu).

#include "fitq_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace fitq {

namespace materialize_detail {

constexpr size_t kMaxTempBytes = 16u << 20; // 16 MiB bounded staging for rot_out > 1

inline bool valid_rot(int rot, int dim) {
    return (rot == 1 || rot == 16 || rot == 128) && (dim % rot) == 0;
}

template <class Out>
__device__ __forceinline__ Out from_float(float v) {
    if constexpr (std::is_same_v<Out, __half>) {
        return __float2half(v);
    } else if constexpr (std::is_same_v<Out, __nv_bfloat16>) {
        return __float2bfloat16(v);
    } else {
        return v;
    }
}

// Exact FP64 Sylvester FWHT / sqrt(rot) for rot in {16, 128}.
// Each lane in a (rot / 4)-lane aligned warp subgroup owns 4 contiguous elements.
__device__ __forceinline__ void fwht4_warp(double (&v)[4], int lane, int rot) {
    const double a = v[0] + v[1];
    const double b = v[0] - v[1];
    const double c = v[2] + v[3];
    const double d = v[2] - v[3];
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;

    const int lane_limit = rot >> 2;
    #pragma unroll
    for (int bit = 1; bit < 32; bit <<= 1) {
        if (bit < lane_limit) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const double other = __shfl_xor_sync(0xffffffffu, v[e], bit);
                v[e] = (lane & bit) ? (other - v[e]) : (v[e] + other);
            }
        }
    }

    const double denom = (rot == 16) ? 4.0 : 0x1.6a09e667f3bcdp+3; // exact binary64 sqrt(rot)
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        v[e] = __ddiv_rn(v[e], denom);
    }
}

// Pass 1: decode packed/plain8 tiles to exact FP32 w_tilde, apply optional
// input-side FP64 FWHT + in_signs, and write either FP64 staging (when
// rot_out > 1) or final Out directly (when rot_out == 1).
template <class Dst>
__global__ void materialize_rows_kernel(
    View m,
    int r0,
    int c0,
    int rows_this,
    int cols_this,
    Dst* __restrict__ dst,
    size_t dst_stride
) {
    const int r_local = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x >> 5);
    if (r_local >= rows_this) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int c_local = static_cast<int>(blockIdx.y) * 128 + lane * 4;
    const bool in_bounds = (c_local < cols_this);

    const int r_abs = r0 + r_local;
    const int c_abs = c0 + c_local;
    double v[4] = {0.0, 0.0, 0.0, 0.0};

    if (in_bounds) {
        uint32_t q4 = 0u;
        if (m.words == 64) {
            const auto* p = static_cast<const uint8_t*>(m.data) +
                static_cast<size_t>(r_abs) * static_cast<size_t>(m.inputs) +
                static_cast<size_t>(c_abs);
            q4 = *reinterpret_cast<const uint32_t*>(p);
        } else {
            const size_t tile_idx =
                static_cast<size_t>(c_abs >> 4) * static_cast<size_t>(m.outputs >> 4) +
                static_cast<size_t>(r_abs >> 4);
            const uint32_t* tile =
                static_cast<const uint32_t*>(m.data) + tile_idx * static_cast<size_t>(m.words);
            q4 = decode4(tile, m.words, ((r_abs & 15) << 4) | (c_abs & 15));
        }

        const float s_row = m.scales[r_abs];
        const float c_val = centre(m.words);
        const float unit = m.unit;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float qf = static_cast<float>((q4 >> (8 * e)) & 0xFFu);
            v[e] = static_cast<double>(((qf - c_val) * unit) * s_row);
        }
    }

    if (m.rot_in > 1) {
        fwht4_warp(v, lane, m.rot_in);
        if (in_bounds) {
            const uint32_t s4 = (m.in_signs[c_abs >> 5] >> (c_abs & 31)) & 0xFu;
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if ((s4 >> e) & 1u) v[e] = -v[e];
            }
        }
    }

    if (in_bounds) {
        Dst* out_ptr = dst + static_cast<size_t>(r_local) * dst_stride + static_cast<size_t>(c_local);
        if constexpr (std::is_same_v<Dst, double>) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) out_ptr[e] = v[e];
        } else {
            #pragma unroll
            for (int e = 0; e < 4; ++e) out_ptr[e] = from_float<Dst>(__double2float_rn(v[e]));
        }
    }
}

// Pass 2: apply output-side FP64 FWHT + out_signs along rot_out rows for each
// [rot_out, 16] tile, round once to FP32, and store row-major Out.
template <class Out>
__global__ void materialize_cols_kernel(
    const double* __restrict__ tmp,
    const uint32_t* __restrict__ out_signs,
    Out* __restrict__ out,
    int r0,
    int c0,
    int cols_this,
    int inputs,
    int rot_out
) {
    __shared__ double smem[16][129];

    const int r_blk = static_cast<int>(blockIdx.x) * rot_out;
    const int c_blk = static_cast<int>(blockIdx.y) * 16;
    const int r_abs = r0 + r_blk;
    const int c_abs = c0 + c_blk;

    const int col_ld = static_cast<int>(threadIdx.x & 15);
    const int row_ld = static_cast<int>(threadIdx.x >> 4);
    for (int r = row_ld; r < rot_out; r += 8) {
        smem[col_ld][r] = tmp[static_cast<size_t>(r_blk + r) * static_cast<size_t>(cols_this) +
                              static_cast<size_t>(c_blk + col_ld)];
    }
    __syncthreads();

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int lanes_per_col = rot_out >> 2;
    const int cols_per_warp = 32 / lanes_per_col;
    const int col_in_warp = lane / lanes_per_col;
    const int row4 = (lane & (lanes_per_col - 1)) * 4;
    const int cols_per_iter = 4 * cols_per_warp;

    for (int base_col = warp_id * cols_per_warp; base_col < 16; base_col += cols_per_iter) {
        const int col = base_col + col_in_warp;
        double v[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) v[e] = smem[col][row4 + e];

        fwht4_warp(v, lane, rot_out);

        const int r_row4 = r_abs + row4;
        const uint32_t s4 = (out_signs[r_row4 >> 5] >> (r_row4 & 31)) & 0xFu;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            if ((s4 >> e) & 1u) v[e] = -v[e];
            smem[col][row4 + e] = v[e];
        }
    }
    __syncthreads();

    for (int r = row_ld; r < rot_out; r += 8) {
        const float f32 = __double2float_rn(smem[col_ld][r]);
        out[static_cast<size_t>(r_abs + r) * static_cast<size_t>(inputs) +
            static_cast<size_t>(c_abs + col_ld)] = from_float<Out>(f32);
    }
}

inline void validate_view(const View& m, const void* out) {
    if (!m.data || !m.scales || !out) {
        throw std::runtime_error("fitq::materialize: null buffer pointer");
    }
    if (m.outputs <= 0 || m.inputs <= 0 || (m.outputs & 15) != 0 || (m.inputs & 15) != 0) {
        throw std::runtime_error("fitq::materialize: outputs and inputs must be positive multiples of 16");
    }
    if (centre(m.words) <= 0.0f) {
        throw std::runtime_error("fitq::materialize: unsupported FITQ 2.0 word count");
    }
    if (m.words == 64 ? (m.unit != 1.0f) : (!std::isfinite(m.unit) || m.unit <= 0.0f)) {
        throw std::runtime_error("fitq::materialize: invalid unit");
    }
    if (!valid_rot(m.rot_in, m.inputs) || !valid_rot(m.rot_out, m.outputs)) {
        throw std::runtime_error("fitq::materialize: unsupported rotation block size");
    }
    if ((m.rot_in > 1 && !m.in_signs) || (m.rot_out > 1 && !m.out_signs)) {
        throw std::runtime_error("fitq::materialize: missing sign vector for rotation");
    }
}

} // namespace materialize_detail

// Load-time GPU unrotation and materialization of a FITQ 2.0 packed or plain8
// matrix into row-major [outputs, inputs] device storage.
template <class Out>
inline void materialize(cudaStream_t stream, View m, Out* out) {
    static_assert(
        std::is_same_v<Out, __half> ||
        std::is_same_v<Out, __nv_bfloat16> ||
        std::is_same_v<Out, float>,
        "fitq::materialize supports __half, __nv_bfloat16, and float outputs");

    using namespace materialize_detail;
    validate_view(m, out);

    if (m.rot_out == 1) {
        const dim3 grid(
            static_cast<unsigned>(m.outputs / 4),
            static_cast<unsigned>((static_cast<size_t>(m.inputs) + 127u) / 128u));
        materialize_rows_kernel<Out><<<grid, 128, 0, stream>>>(
            m, 0, 0, m.outputs, m.inputs, out, static_cast<size_t>(m.inputs));
        check_cuda(cudaGetLastError(), "fitq::materialize rows");
        return;
    }

    const int col_unit = (m.rot_in > 16) ? m.rot_in : 16;
    const size_t max_cols = kMaxTempBytes / (static_cast<size_t>(m.rot_out) * sizeof(double));
    int chunk_cols = m.inputs;
    if (static_cast<size_t>(chunk_cols) > max_cols) {
        const size_t aligned = (max_cols / static_cast<size_t>(col_unit)) * static_cast<size_t>(col_unit);
        chunk_cols = static_cast<int>(aligned > 0 ? aligned : static_cast<size_t>(col_unit));
    }
    const size_t max_rows = kMaxTempBytes / (static_cast<size_t>(chunk_cols) * sizeof(double));
    int chunk_rows = m.outputs;
    if (static_cast<size_t>(chunk_rows) > max_rows) {
        const size_t aligned = (max_rows / static_cast<size_t>(m.rot_out)) * static_cast<size_t>(m.rot_out);
        chunk_rows = static_cast<int>(aligned > 0 ? aligned : static_cast<size_t>(m.rot_out));
    }

    DeviceBuf tmp;
    tmp.ensure(static_cast<size_t>(chunk_rows) * static_cast<size_t>(chunk_cols) * sizeof(double));

    for (int r0 = 0; r0 < m.outputs; r0 += chunk_rows) {
        const int rows_this = (m.outputs - r0 < chunk_rows) ? (m.outputs - r0) : chunk_rows;
        for (int c0 = 0; c0 < m.inputs; c0 += chunk_cols) {
            const int cols_this = (m.inputs - c0 < chunk_cols) ? (m.inputs - c0) : chunk_cols;
            const dim3 grid_rows(
                static_cast<unsigned>(rows_this / 4),
                static_cast<unsigned>((static_cast<size_t>(cols_this) + 127u) / 128u));
            materialize_rows_kernel<double><<<grid_rows, 128, 0, stream>>>(
                m, r0, c0, rows_this, cols_this, tmp.as<double>(), static_cast<size_t>(cols_this));
            check_cuda(cudaGetLastError(), "fitq::materialize rows");

            const dim3 grid_cols(
                static_cast<unsigned>(rows_this / m.rot_out),
                static_cast<unsigned>(cols_this / 16));
            materialize_cols_kernel<Out><<<grid_cols, 128, 0, stream>>>(
                tmp.as<double>(), m.out_signs, out, r0, c0, cols_this, m.inputs, m.rot_out);
            check_cuda(cudaGetLastError(), "fitq::materialize cols");
        }
    }

    // Drain stream before DeviceBuf releases temporary staging memory.
    check_cuda(cudaStreamSynchronize(stream), "fitq::materialize sync");
}

// Dequantize one FITQ 2.0 int8row embedding element to exact FP16:
// fp16(fp32(scale) * fp32(q - 128)).
__device__ __forceinline__ __half dequant_int8row(uint8_t q, float row_scale) {
    return __float2half(row_scale * static_cast<float>(static_cast<int>(q) - 128));
}

} // namespace fitq
