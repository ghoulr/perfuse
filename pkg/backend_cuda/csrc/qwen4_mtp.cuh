#pragma once

#include "qwen4_mtp_head.cuh"

namespace qwen4_mtp {

using fp16 = __half;

// ============================================================================
// Qwen4 Single-Layer MTP Input / Export Kernels
// ============================================================================

// Preserve the original 256-thread FP32 reduction order for every input shape.
template<int Width = 0>
__device__ __forceinline__ float mtp_inv_rms(
    const fp16* src, int size, float eps
) {
    static_assert(Width % 256 == 0);
    const int tid = threadIdx.x;
    const int dim = Width ? Width : size;
    // Fixed widths give every thread the same trip count. The fallback may have a tail.
    const int count = Width ? Width : size - tid;
    float sq = 0.0f;
    for (int d = 0; d < count; d += 256) {
        int i = tid + d;
        float x = __half2float(src[i]);
        sq += x * x;
    }
    sq = warp_reduce_sum(sq);
    __shared__ float sums[8];
    int lane = tid & 31;
    if (lane == 0) sums[tid >> 5] = sq;
    __syncthreads();
    float total = warp_reduce_sum(lane < 8 ? sums[lane] : 0.0f);
    return rsqrtf(total / static_cast<float>(dim) + eps);
}

// Stage vector loads in the original row order for the stride-256 reduction.
// Each 2048-wide stream uses the same projection scales.
template<int Width>
__device__ __forceinline__ void mtp_norm_transform(
    const fp16* src, const fp16* w, const fp16* suh, fp16* dst, float eps
) {
    static_assert(Width == 2048 || Width == 8192);
    constexpr int N = Width / 1024;
    using Pack = exl3::Pack<fp16>;
    alignas(16) __shared__ fp16 row[Width];
    Pack x[N], weight[N];
    const int col = threadIdx.x * 4;
    float inv = 0.0f;
    if (src) {
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            const int offset = col + i * 1024;
            x[i] = *reinterpret_cast<const Pack*>(src + offset);
            weight[i] = *reinterpret_cast<const Pack*>(w + offset);
            *reinterpret_cast<Pack*>(row + offset) = x[i];
        }
        __syncthreads();
        inv = mtp_inv_rms<Width>(row, Width, eps);
    }
    #pragma unroll
    for (int i = 0; i < N; ++i) {
        Pack y;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            y.v[j] = src ? fp16(float(x[i].v[j]) * inv * (1.0f + float(weight[i].v[j]))) : fp16(0.0f);
        }
        const int offset = col + i * 1024;
        exl3::write_tile(y, suh, dst + (offset / 2048) * 2048, 2048, 1, offset % 2048, 0);
    }
}

// Gathers raw FP16 token embeddings into a contiguous [T, H] buffer so vision slices can
// overwrite image placeholder rows before MTP input normalization.
__global__ void mtp_gather_embed_kernel(
    const fp16* __restrict__ embed_table,
    const uint32_t* __restrict__ tokens,
    const uint32_t* __restrict__ prev_tokens,
    fp16* __restrict__ out,
    int H
) {
    const int t = blockIdx.x;
    int32_t id = static_cast<int32_t>(tokens[t]);
    uint32_t token = (id < 0 && prev_tokens) ? prev_tokens[~id] : static_cast<uint32_t>(id);
    const fp16* src = embed_table + static_cast<size_t>(token) * H;
    fp16* dst = out + static_cast<size_t>(t) * H;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// One pair of independent blocks per token. The embedding can use GPU token relay
// or a pre-materialized [T, H] embedding buffer (for vision prefill priming).
// Hidden rows: -1 for zero, nonnegative for a target row, <= -2 for a carry slot.
__global__ void mtp_norm_inputs_kernel(
    const fp16* __restrict__ target,
    const fp16* __restrict__ carry,
    const fp16* __restrict__ direct,
    const int32_t* __restrict__ hidden_src,
    const fp16* __restrict__ embed_table,
    const fp16* __restrict__ direct_emb,
    const uint32_t* __restrict__ tokens,
    const uint32_t* __restrict__ prev_tokens,
    const fp16* __restrict__ hidden_w,
    const fp16* __restrict__ embed_w,
    const fp16* __restrict__ hidden_suh,
    const fp16* __restrict__ embed_suh,
    fp16* __restrict__ out_hidden,
    fp16* __restrict__ out_emb,
    int flat_dim, int H, float eps
) {
    const int t = blockIdx.x >> 1;
    const bool emb = blockIdx.x & 1;
    const fp16* src = nullptr;
    if (emb) {
        if (direct_emb) {
            src = direct_emb + static_cast<size_t>(t) * H;
        } else {
            int32_t id = static_cast<int32_t>(tokens[t]);
            uint32_t token = id < 0 ? prev_tokens[~id] : static_cast<uint32_t>(id);
            src = embed_table + static_cast<size_t>(token) * H;
        }
    } else if (!hidden_src) {
        src = direct + static_cast<size_t>(t) * flat_dim;
    } else {
        int code = hidden_src[t];
        if (code != -1) {
            src = code >= 0 ? target + static_cast<size_t>(code) * flat_dim
                            : carry + static_cast<size_t>(-(code + 2)) * flat_dim;
        }
    }
    const int dim = emb ? H : flat_dim;
    fp16* dst = (emb ? out_emb : out_hidden) + static_cast<size_t>(t) * dim;
    const fp16* w = emb ? embed_w : hidden_w;
    const fp16* suh = emb ? embed_suh : hidden_suh;
    if (suh) {
        if (emb) mtp_norm_transform<2048>(src, w, suh, dst, eps);
        else mtp_norm_transform<8192>(src, w, suh, dst, eps);
        return;
    }
    float inv = 0.0f;
    if (src) {
        if (dim == 8192) inv = mtp_inv_rms<8192>(src, dim, eps);
        else if (dim == 2048) inv = mtp_inv_rms<2048>(src, dim, eps);
        else inv = mtp_inv_rms(src, dim, eps);
    }
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = src ? fp16(float(src[i]) * inv * (1.0f + float(w[i]))) : fp16(0.0f);
    }
}

// Combine the two rounded projections without materializing them in global memory.
__global__ void finish_mtp_inputs(const float* partial, const fp16* svh_hidden, const fp16* svh_embed,
                                  float* streams) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int t = blockIdx.y;
    const int col = blockIdx.x * 128 + lane * 4;
    const int row = warp == 4 ? 4 * gridDim.y + t : t * 4 + warp;
    const int group = blockIdx.x * 5 * gridDim.y + row;
    const auto* scale = (warp == 4 ? svh_embed : svh_hidden) + col;
    float v[4] = {};
    exl3::reduce_ordered_f4<32, false>(partial + group * 32 * 128 + lane * 4, 32, v);
    exl3::Pack<fp16> y;
    exl3::finish_column_group(v, *reinterpret_cast<const exl3::Pack<fp16>*>(scale), y.v, lane, false);

    __shared__ exl3::Pack<fp16> emb[32];
    if (warp == 4) emb[lane] = y;
    __syncthreads();
    if (warp < 4) {
        exl3::Pack<float> result;
        #pragma unroll
        for (int j = 0; j < 4; ++j) result.v[j] = float(y.v[j]) + float(emb[lane].v[j]);
        *reinterpret_cast<exl3::Pack<float>*>(streams + row * 2048 + col) = result;
    }
}

inline bool can_project_mtp_4bit(const exl3::Matrix& hidden, const exl3::Matrix& emb,
                                 int T, int HC, int H, const exl3::Workspace& scratch) {
    return T >= 1 && T <= 8 && HC == 4 && H == 2048 &&
        hidden.outputs == H && emb.outputs == H &&
        hidden.parts() == 1 && emb.parts() == 1 &&
        hidden.codebook == 2 && emb.codebook == 2 &&
        hidden.rate2 == 8 && emb.rate2 == 8 &&
        scratch.partial.bytes >= size_t(T) * 5 * H * 32 * sizeof(float);
}

inline void project_mtp_4bit(cudaStream_t stream, const exl3::Matrix& hidden, const exl3::Matrix& emb,
                             int T, int H, const fp16* x, float* streams, const exl3::Workspace& scratch) {
    float* p = scratch.partial.as<float>();
    // Four hidden rows per token, plus one plane for all embedding rows.
    const dim3 grid(H / 128, 1 + (4 * T + 7) / 8, 32);
    exl3::SplitPair pair{{emb, p}, {hidden, p}};
    exl3::project_mul1_4bit<4, false, 4><<<grid, 256, 0, stream>>>(x, pair, T, H);
    finish_mtp_inputs<<<dim3(H / 128, T), 160, 0, stream>>>(
        p, hidden.svh.as<fp16>(), emb.svh.as<fp16>(), streams);
    check_cuda(cudaGetLastError(), "finish_mtp_inputs");
}

// Stream-tap combine: streams[t, h, d] = float(fc_hidden[t, h, d]) + float(fc_emb[t, d]).
__global__ void mtp_combine_streams_kernel(
    const fp16* __restrict__ fc_hidden_out, // [T, HC, H]
    const fp16* __restrict__ fc_emb_out,    // [T, H]
    float* __restrict__ streams,            // [T, HC, H]
    int T, int HC, int H
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(T) * HC * H;
    if (idx >= total) return;
    int d = static_cast<int>(idx % H);
    int t = static_cast<int>(idx / (static_cast<size_t>(HC) * H));
    streams[idx] = __half2float(fc_hidden_out[idx]) + __half2float(fc_emb_out[static_cast<size_t>(t) * H + d]);
}

// Exports MTP pre-mixer stream stack in FP16 for autoregressive carry and optionally rounds
// streams in-place to match FP16 handoff into the terminal mixer.
__global__ void mtp_export_stack_kernel(
    float* __restrict__ streams,
    fp16* __restrict__ out_hidden,
    size_t n,
    bool round_in_place
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    fp16 hv = __float2half(streams[i]);
    if (out_hidden) out_hidden[i] = hv;
    if (round_in_place) streams[i] = __half2float(hv);
}

// Updates per-sequence carry_hidden slots from target_hidden rows exported by the trunk.
__global__ void mtp_copy_carry_kernel(
    const fp16* __restrict__ target_hidden,
    const int32_t* __restrict__ src_rows,
    const int32_t* __restrict__ dst_slots,
    fp16* __restrict__ carry_hidden,
    int flat_dim
) {
    int s = blockIdx.x;
    int src_row = src_rows[s];
    if (src_row < 0) return;
    int dst_slot = dst_slots[s];
    const fp16* src = target_hidden + static_cast<size_t>(src_row) * flat_dim;
    fp16* dst = carry_hidden + static_cast<size_t>(dst_slot) * flat_dim;
    for (int i = threadIdx.x; i < flat_dim; i += blockDim.x) {
        dst[i] = src[i];
    }
}

// ============================================================================
// Single-Layer Qwen4 MTP Draft Engine
// ============================================================================
//
// Reuses the target model's shared embed_tokens, lm_head, partial RoPE cos/sin
// cache, and qwen4::Engine full-attention/MoE/HC helpers and scratchpads.
//
// Draft KV Rollback Contract (for target batch verification):
//   - MTP has a single full_attention layer with no GDN/PLE recurrent state.
//   - Its KV cache (and optional QSA pooled-K plane) mirrors the target's paged
//     layout (num_kv_blocks * block_size) using the same block_tables and slots,
//     while QSA raw-K tails are kept in a per-sequence position-indexed ring buffer.
//   - After target verification of [anchor, d_0, ..., d_{W-1}] accepts A tokens
//     (1 <= A <= W + 1) for sequence s whose target batch starts at row
//     base = target_query_starts[s]:
//       1) Logical rollback of rejected draft positions [L + A .. L + W - 1]
//          requires zero GPU work: callers simply reset context_len to L + A.
//          Subsequent writes overwrite those slots directly, and QSA pooled-K
//          blocks are recomputed automatically when a 4-token pool completes.
//       2) Call sync_from_target() BEFORE the next target submit_step:
//          - If A > 1: refill accepted draft positions [L + 1 .. L + A - 1]
//            with tokens [d_0 .. d_{A-2}] and hidden_indices
//            [base .. base + A - 2] from the latest trunk forward's exported
//            mtp_target_hidden.
//          - Always: update sequence s's carry_hidden from
//            next_carry_indices[s] = base + A - 1 (even when T == 0 for A == 1).
//   - Lifetime: mtp_target_hidden and target out_tokens_dev (used by
//     initial_prev_slots) hold only the most recently submitted target step;
//     callers must issue mtp_sync / mtp_draft before submitting the next target step.

struct Engine {
    DeviceBuf pre_fc_norm_hidden;    // [HC * H] fp16
    DeviceBuf pre_fc_norm_embedding; // [H] fp16
    exl3::Matrix fc_hidden;          // H -> H (applied per stream)
    exl3::Matrix fc_embedding;       // H -> H
    qwen4::Qwen4Layer layer;         // mtp.layers.0 (full_attention + MoE)
    qwen4::GatedResidualWeights final_mixer; // mtp.hyper_connection_mixer (use_combine = false)

    // Single-layer draft KV cache + optional QSA indexer side planes.
    static constexpr int MAX_DRAFT_STEPS = 32;
    DeviceBuf k_cache;
    DeviceBuf v_cache;
    tiered_cache::TieredKvLayer tiered_kv;
    DeviceBuf qsa_raw_k_hist;      // [carry_capacity, qsa_hist_len, qsa_idx_dk] fp16
    DeviceBuf qsa_pooled_k_cache;
    int qsa_hist_len = 0;
    int qsa_idx_dk = 0;

    // Per-sequence carry hidden states indexed by qwen4::Engine::seq_map slot_idx.
    int carry_capacity = 0;
    DeviceBuf carry_hidden;        // [carry_capacity, HC * H] fp16
    std::vector<uint8_t> carry_valid;

    // Event tracking completion of prior async H2D copies from pinned staging buffers.
    cudaEvent_t h2d_done = nullptr;
    bool h2d_pending = false;
    bool poisoned = false;

    struct StagingGuard {
        Engine& eng;
        cudaStream_t stream;
        bool active = false;
        ~StagingGuard() {
            if (active) {
                if (cudaStreamSynchronize(stream) != cudaSuccess) {
                    eng.poisoned = true;
                }
                eng.h2d_pending = false;
            }
        }
        void arm() { active = true; }
        void finish_recorded() { active = false; }
    };

    // MTP-local scratchpads (input projections and streams_buf reuse qwen4::Engine's
    // single-stream stage_scratch and streams_buf, which are dead between target steps).
    DeviceBuf out_hidden[2];   // [B, HC * H] fp16 ping-pong buffers for multi-step drafting
    DeviceBuf d_hidden_src;    // [T] int32
    DeviceBuf d_carry_src;     // [num_seqs] int32
    DeviceBuf d_carry_dst;     // [num_seqs] int32
    DeviceBuf d_meta_packed;   // isolated from target st.d_meta_packed
    DeviceBuf d_draft_tokens;  // [num_steps * B] uint32 (step-major on device)
    PinnedBuf h_meta_packed;
    PinnedBuf h_hidden_src;
    PinnedBuf h_carry_src;
    PinnedBuf h_carry_dst;
    PinnedBuf h_draft_tokens;
    // Double-buffered pinned staging for overlapped non-speculative submit_step priming.
    PinnedBuf h_step_meta_packed[2];
    PinnedBuf h_step_hidden_src[2];
    PinnedBuf h_step_carry_src[2];
    PinnedBuf h_step_carry_dst[2];

    bool initialized = false;
    uint64_t buf_gen = 0;

    ~Engine() {
        if (h2d_done) {
            cudaEventDestroy(h2d_done);
            h2d_done = nullptr;
        }
    }

    void wait_staging() {
        if (h2d_pending && h2d_done) {
            check_cuda(cudaEventSynchronize(h2d_done), "wait mtp staging H2D");
            h2d_pending = false;
        }
    }

    void record_staging(cudaStream_t stream) {
        check_cuda(cudaEventRecord(h2d_done, stream), "record mtp staging H2D");
        h2d_pending = true;
    }

    void invalidate_seq(int slot) {
        if (slot >= 0 && static_cast<size_t>(slot) < carry_valid.size()) {
            carry_valid[slot] = 0;
        }
    }

    static std::vector<int32_t> sequence_slots(const qwen4::Engine& q4, const uint64_t* ids, size_t n) {
        if (n > q4.seq_map.size()) throw std::runtime_error("MTP batch has an unknown sequence or duplicate id");
        std::vector<int32_t> slots;
        slots.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            const int slot = q4.find_seq_slot(ids[i]);
            if (slot < 0) throw std::runtime_error("MTP batch has an unknown sequence");
            if (std::find(slots.begin(), slots.end(), slot) != slots.end()) {
                throw std::runtime_error("MTP batch has a duplicate sequence id");
            }
            slots.push_back(slot);
        }
        return slots;
    }

    void ensure_carry_capacity(int needed, int flat_dim, cudaStream_t stream) {
        if (needed <= carry_capacity) return;
        size_t slot_bytes = static_cast<size_t>(flat_dim) * sizeof(fp16);
        DeviceBuf next;
        next.ensure(static_cast<size_t>(needed) * slot_bytes);
        if (carry_capacity > 0) {
            check_cuda(cudaMemcpyAsync(next.ptr, carry_hidden.ptr,
                                       static_cast<size_t>(carry_capacity) * slot_bytes,
                                       cudaMemcpyDeviceToDevice, stream), "grow mtp carry_hidden");
        }
        check_cuda(cudaMemsetAsync(next.as<uint8_t>() + static_cast<size_t>(carry_capacity) * slot_bytes,
                                   0, static_cast<size_t>(needed - carry_capacity) * slot_bytes, stream),
                   "zero mtp carry_hidden");
        DeviceBuf next_qsa;
        if (qsa_hist_len > 0) {
            size_t hist_slot_bytes = static_cast<size_t>(qsa_hist_len) * qsa_idx_dk * sizeof(fp16);
            next_qsa.ensure(static_cast<size_t>(needed) * hist_slot_bytes);
            if (carry_capacity > 0) {
                check_cuda(cudaMemcpyAsync(next_qsa.ptr, qsa_raw_k_hist.ptr,
                                           static_cast<size_t>(carry_capacity) * hist_slot_bytes,
                                           cudaMemcpyDeviceToDevice, stream), "grow mtp qsa_raw_k_hist");
            }
            check_cuda(cudaMemsetAsync(next_qsa.as<uint8_t>() + static_cast<size_t>(carry_capacity) * hist_slot_bytes,
                                       0, static_cast<size_t>(needed - carry_capacity) * hist_slot_bytes, stream),
                       "zero mtp qsa_raw_k_hist");
        }
        carry_hidden = std::move(next);
        if (qsa_hist_len > 0) qsa_raw_k_hist = std::move(next_qsa);
        carry_valid.resize(static_cast<size_t>(needed), 0);
        carry_capacity = needed;
        ++buf_gen;
    }

    size_t carry_slot_bytes(int flat_dim) const {
        size_t bytes = static_cast<size_t>(flat_dim) * sizeof(fp16);
        if (qsa_hist_len > 0) {
            bytes += static_cast<size_t>(qsa_hist_len) * qsa_idx_dk * sizeof(fp16);
        }
        return bytes;
    }

    void trim_carry_pool_if_idle(int keep_slots, int flat_dim, cudaStream_t stream) {
        if (!initialized || carry_capacity <= keep_slots) return;
        wait_staging();
        carry_hidden.reset();
        qsa_raw_k_hist.reset();
        carry_valid.clear();
        carry_capacity = 0;
        ++buf_gen;
        if (keep_slots > 0) {
            ensure_carry_capacity(keep_slots, flat_dim, stream);
        }
    }

    template <typename State>
    void finalize(State& st, qwen4::Engine& q4, uint32_t num_kv_blocks, uint32_t block_size) {
        const int64_t H = q4.model_cfg.hidden_size;
        const int64_t HC = q4.cfg.hc_count;
        const int64_t HC_H = HC * H;
        const int64_t RANK = q4.cfg.hc_lowrank;

        pre_fc_norm_hidden = st.take_weight("mtp.pre_fc_norm_hidden.weight", {HC_H});
        pre_fc_norm_embedding = st.take_weight("mtp.pre_fc_norm_embedding.weight", {H});
        fc_hidden = st.load_exl3({"mtp.fc_hidden", H}, static_cast<int>(H));
        fc_embedding = st.load_exl3({"mtp.fc_embedding", H}, static_cast<int>(H));

        bool saw_indexer = false;
        layer = qwen4::Qwen4Layer{};
        layer.full_idx = 0;
        q4.load_full_layer_weights(st, "mtp.layers.0.", layer, saw_indexer);
        final_mixer = qwen4::Engine::load_hc_weights(st, "mtp.hyper_connection_mixer", false, HC, HC_H, RANK);

        if (q4.qsa_active && !layer.has_indexer) {
            throw std::runtime_error("long-context Qwen4 MTP requires mtp.layers.0.self_attn.indexer weights");
        }

        if (q4.tiered_kv_active()) {
            k_cache.reset();
            v_cache.reset();
            tiered_kv.init(num_kv_blocks, q4.tiered_kv_blocks,
                           q4.model_cfg.num_key_value_heads, block_size, st.stream);
        } else {
            tiered_kv.reset();
            size_t kv_bytes = q4.kv_layer_bytes(num_kv_blocks, block_size);
            k_cache.ensure(kv_bytes);
            v_cache.ensure(kv_bytes);
        }
        if (q4.qsa_active) {
            qsa_hist_len = qwen4::Engine::next_pow2_int(MAX_DRAFT_STEPS + static_cast<int>(q4.cfg.indexer_compress_ratio));
            qsa_idx_dk = static_cast<int>(q4.cfg.indexer_head_dim);
            size_t pool_bytes = static_cast<size_t>(num_kv_blocks) *
                (block_size / q4.cfg.indexer_compress_ratio) * q4.cfg.indexer_head_dim * sizeof(fp16);
            qsa_pooled_k_cache.ensure(pool_bytes);
        }

        if (!h2d_done) {
            check_cuda(cudaEventCreateWithFlags(&h2d_done, cudaEventDisableTiming), "create mtp h2d event");
        }
        q4.capture_mtp_hidden = true;
        ensure_carry_capacity(std::max(1, q4.pool_capacity), static_cast<int>(HC_H), st.stream);
        check_cuda(cudaStreamSynchronize(st.stream), "finalize qwen4 mtp");
        initialized = true;
    }

    template <typename State>
    void ensure_scratchpads(State& st, qwen4::Engine& q4, size_t T, size_t NS, size_t num_seqs, size_t bt_elems) try {
        q4.ensure_scratchpads(st, std::max<size_t>(T, 1), NS, num_seqs, bt_elems);

        bool moved = false;
        moved |= d_hidden_src.ensure(std::max<size_t>(T, 1) * sizeof(int32_t));
        moved |= d_meta_packed.ensure(StepMetadata::bytes(std::max<size_t>(T, 1), NS, num_seqs, bt_elems));
        if (moved) ++buf_gen;
    } catch (...) {
        ++buf_gen;
        throw;
    }

    struct DraftPenaltyArgs {
        const uint32_t* gen_counts_pool = nullptr;
        const uint32_t* prompt_seen_pool = nullptr;
        const int32_t* row_seq_slots = nullptr;
        const uint32_t* inline_tokens = nullptr;
        const uint32_t* row_inline_offsets = nullptr;
        const uint32_t* row_inline_counts = nullptr;
        int mask_words = 0;
        bool single_seq_slot = true;
        int single_inline_count = 0;
        int inline_stride = 1;
    };

    template <typename State>
    void run_layer_forward_explicit(
        State& st,
        qwen4::Engine& q4,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        int T,
        int num_seqs,
        int max_blocks_stride,
        bool use_qsa_sparse,
        uint32_t max_q_len,
        const uint32_t* prev_tokens_dev,
        const int32_t* hidden_src_dev,
        const fp16* direct_hidden_dev,
        fp16* out_hidden_dev,
        int sample_count,
        uint32_t* sample_out_tokens_dev,
        const DraftHeadView* draft_head = nullptr,
        const fp16* direct_emb_dev = nullptr,
        const ushort2* image_grid = nullptr,
        fp16* save_logits_dst = nullptr,
        const SamplingWorkspaceView* sample_ws = nullptr,
        const DraftPenaltyArgs* penalty_args = nullptr
    ) {
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC = static_cast<int>(q4.cfg.hc_count);
        const int HC_H = HC * H;
        const int V = static_cast<int>(q4.model_cfg.vocab_size);
        const float eps = q4.model_cfg.rms_norm_eps;
        float* streams = q4.streams_buf.as<float>();
        const auto in_view = q4.mtp_input_view(static_cast<size_t>(T), q4.stage_scratch.ptr);

        const size_t total_stream_elems = static_cast<size_t>(T) * HC_H;
        const bool fused_4bit = can_project_mtp_4bit(fc_hidden, fc_embedding, T, HC, H, st.exl_scratch);

        // Both normalized (or pre-transformed) FP16 inputs fit in the idle FP32 stream stack.
        // The projections finish reading them before the combine overwrites the stack.
        fp16* normed_hidden = q4.streams_buf.as<fp16>();
        fp16* normed_emb = normed_hidden + total_stream_elems;
        mtp_norm_inputs_kernel<<<2u * T, 256, 0, st.stream>>>(
            q4.mtp_target_hidden.as<fp16>(), carry_hidden.as<fp16>(), direct_hidden_dev,
            hidden_src_dev, st.embed_tokens.template as<fp16>(), direct_emb_dev,
            meta.tokens, prev_tokens_dev,
            pre_fc_norm_hidden.as<fp16>(), pre_fc_norm_embedding.as<fp16>(),
            fused_4bit ? fc_hidden.suh.as<fp16>() : nullptr,
            fused_4bit ? fc_embedding.suh.as<fp16>() : nullptr,
            normed_hidden, normed_emb, HC_H, H, eps);
        check_cuda(cudaGetLastError(), "mtp_norm_inputs_kernel");

        if (fused_4bit) {
            project_mtp_4bit(st.stream, fc_hidden, fc_embedding, T, H, normed_hidden, streams, st.exl_scratch);
        } else {
            exl3::project(st.stream, fc_hidden, T * HC, H, H, normed_hidden,
                          in_view.fc_hidden_out, st.exl_scratch, false);
            exl3::project(st.stream, fc_embedding, T, H, H, normed_emb,
                          in_view.fc_emb_out, st.exl_scratch, false);

            mtp_combine_streams_kernel<<<(total_stream_elems + 255) / 256, 256, 0, st.stream>>>(
                in_view.fc_hidden_out, in_view.fc_emb_out, streams, T, HC, H);
            check_cuda(cudaGetLastError(), "mtp_combine_streams_kernel");
        }

        const auto* qsa_pos_ptr = q4.qsa_pos_cache.template as<qwen4_kv::QsaRopePos>();
        const bool is_tiered = q4.tiered_kv_active();
        const auto tiered_view = is_tiered ? tiered_kv.view() : tiered_cache::TieredKvLayerView{};
        void* layer_k_ptr = is_tiered ? static_cast<void*>(tiered_view.gpu_k) : k_cache.ptr;
        void* layer_v_ptr = is_tiered ? static_cast<void*>(tiered_view.gpu_v) : v_cache.ptr;
        const tiered_cache::TieredKvLayerView* tiered_ptr = is_tiered ? &tiered_view : nullptr;

        // Fast KV-only path when neither hidden export nor sampling is requested (prefill priming / post-verify refill).
        if (!out_hidden_dev && sample_count <= 0) {
            q4.run_full_attention_kv_only(
                st, layer,
                layer_k_ptr, layer_v_ptr,
                q4.qsa_active ? qsa_raw_k_hist.as<fp16>() : nullptr,
                qsa_hist_len,
                q4.qsa_active ? qsa_pooled_k_cache.as<fp16>() : nullptr,
                streams, meta, seq_slots_dev, T, num_seqs, max_blocks_stride, max_q_len,
                image_grid, qsa_pos_ptr, tiered_ptr);
            return;
        }

        // 2. Single Qwen4 full-attention + MoE decoder layer (reusing qwen4::Engine helpers)
        q4.run_full_attention_sublayer(
            st, layer,
            layer_k_ptr, layer_v_ptr,
            q4.qsa_active ? qsa_raw_k_hist.as<fp16>() : nullptr,
            qsa_hist_len,
            q4.qsa_active ? qsa_pooled_k_cache.as<fp16>() : nullptr,
            streams, meta, seq_slots_dev, T, num_seqs, max_blocks_stride,
            use_qsa_sparse, max_q_len, qwen4::Engine::AttentionPass::Draft,
            image_grid, qsa_pos_ptr, false, false, false, false, tiered_ptr);

        q4.run_moe_sublayer(st, layer, streams, T);

        // 3. Export pre-mixer FP16 stream stack (and round streams to FP16 when feeding mixer)
        if (out_hidden_dev || sample_count > 0) {
            mtp_export_stack_kernel<<<(total_stream_elems + 255) / 256, 256, 0, st.stream>>>(
                streams, out_hidden_dev, total_stream_elems, sample_count > 0);
            check_cuda(cudaGetLastError(), "mtp_export_stack_kernel");
        }

        if (sample_count <= 0) return;

        // 4. Terminal MTP mixer collapse + shared target lm_head + GPU sampling
        const float* mixer_in = streams;
        if (sample_count != T) {
            qwen4::gather_streams_kernel<<<sample_count, 256, 0, st.stream>>>(
                streams, meta.indices, q4.sample_streams.as<float>(), HC_H);
            check_cuda(cudaGetLastError(), "gather_streams_kernel(mtp)");
            mixer_in = q4.sample_streams.as<float>();
        }
        q4.run_hc_mix(st, final_mixer, mixer_in, sample_count,
                      st.sample_hidden_buf.template as<fp16>(), nullptr);

        const bool has_penalties = (penalty_args && penalty_args->gen_counts_pool && penalty_args->prompt_seen_pool);
        if (draft_head && draft_head->active_blocks > 0) {
            // Unpenalized greedy draft fast path: fused block argmax with zero logits write.
            if (!save_logits_dst && !has_penalties) {
                DraftHeadState::launch_draft_head(
                    st.stream, st.lm_head.quantized[0], st.lm_head.inputs,
                    st.sample_hidden_buf.template as<fp16>(), *draft_head, sample_out_tokens_dev,
                    sample_count);
                return;
            }
            // Lossless subset draft head for T > 0 or penalized drafting: project ONLY
            // active_blocks * 128 logits per row, apply penalties in-place on the compact
            // subset, and sample with per-row sequence-slot remapping.
            const int S = draft_head->active_blocks * 128;
            fp16* sub_logits = save_logits_dst ? save_logits_dst : st.logits_buf.template as<fp16>();
            DraftHeadState::launch_draft_head_logits(
                st.stream, st.lm_head.quantized[0], st.lm_head.inputs,
                st.sample_hidden_buf.template as<fp16>(), *draft_head, sub_logits, sample_count);
            if (has_penalties) {
                apply_penalties_kernel<fp16><<<dim3((S + 1023) / 1024, sample_count), 256, 0, st.stream>>>(
                    sub_logits, meta.sampling,
                    penalty_args->gen_counts_pool, penalty_args->prompt_seen_pool,
                    penalty_args->row_seq_slots, penalty_args->inline_tokens,
                    penalty_args->row_inline_offsets, penalty_args->row_inline_counts,
                    draft_head->active_blocks_pool,
                    sample_count, S, V, penalty_args->mask_words,
                    penalty_args->single_seq_slot, penalty_args->single_inline_count,
                    penalty_args->inline_stride, draft_head->active_blocks);
                check_cuda(cudaGetLastError(), "apply_penalties_kernel(mtp,subset)");
            }
            check_cuda(launch_sample_logits<fp16>(
                st.stream, sub_logits, meta.sampling, sample_out_tokens_dev, sample_count, S,
                sample_ws, draft_head->active_blocks_pool, draft_head->seq_slot_ptr,
                draft_head->active_blocks, draft_head->single_seq_slot), "launch_sample_logits(mtp,subset)");
            return;
        }

        if (save_logits_dst) {
            DeviceBuf logits_view = DeviceBuf::view(save_logits_dst, static_cast<size_t>(sample_count) * V * sizeof(fp16));
            st.project(st.lm_head, sample_count, st.sample_hidden_buf, logits_view, false, false);
            if (has_penalties) {
                apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, sample_count), 256, 0, st.stream>>>(
                    save_logits_dst, meta.sampling,
                    penalty_args->gen_counts_pool, penalty_args->prompt_seen_pool,
                    penalty_args->row_seq_slots, penalty_args->inline_tokens,
                    penalty_args->row_inline_offsets, penalty_args->row_inline_counts,
                    nullptr,
                    sample_count, V, V, penalty_args->mask_words,
                    penalty_args->single_seq_slot, penalty_args->single_inline_count,
                    penalty_args->inline_stride, 0);
                check_cuda(cudaGetLastError(), "apply_penalties_kernel(mtp,save_logits)");
            }
            check_cuda(launch_sample_logits<fp16>(
                st.stream, save_logits_dst, meta.sampling, sample_out_tokens_dev, sample_count, V,
                sample_ws), "launch_sample_logits(mtp,save_logits)");
            return;
        }

        st.project(st.lm_head, sample_count, st.sample_hidden_buf, st.logits_buf, false, false);
        if (has_penalties) {
            apply_penalties_kernel<fp16><<<dim3((V + 1023) / 1024, sample_count), 256, 0, st.stream>>>(
                st.logits_buf.template as<fp16>(), meta.sampling,
                penalty_args->gen_counts_pool, penalty_args->prompt_seen_pool,
                penalty_args->row_seq_slots, penalty_args->inline_tokens,
                penalty_args->row_inline_offsets, penalty_args->row_inline_counts,
                nullptr,
                sample_count, V, V, penalty_args->mask_words,
                penalty_args->single_seq_slot, penalty_args->single_inline_count,
                penalty_args->inline_stride, 0);
            check_cuda(cudaGetLastError(), "apply_penalties_kernel(mtp)");
        }
        check_cuda(launch_sample_logits<fp16>(
            st.stream, st.logits_buf.template as<fp16>(), meta.sampling, sample_out_tokens_dev,
            sample_count, V, sample_ws), "launch_sample_logits(mtp)");
    }

    template <typename State>
    void run_layer_forward(
        State& st,
        qwen4::Engine& q4,
        const StepMetadata& meta,
        const int32_t* seq_slots_dev,
        int T,
        int num_seqs,
        int max_blocks_stride,
        uint32_t max_ctx_len,
        uint32_t max_q_len,
        const uint32_t* prev_tokens_dev,
        const int32_t* hidden_src_dev,
        const fp16* direct_hidden_dev,
        fp16* out_hidden_dev,
        int sample_count,
        uint32_t* sample_out_tokens_dev
    ) {
        bool use_qsa_sparse = q4.qsa_active && max_ctx_len > static_cast<uint32_t>(q4.qsa_sparse_threshold);
        run_layer_forward_explicit(
            st, q4, meta, seq_slots_dev, T, num_seqs, max_blocks_stride, use_qsa_sparse, max_q_len,
            prev_tokens_dev, hidden_src_dev, direct_hidden_dev, out_hidden_dev,
            sample_count, sample_out_tokens_dev);
    }

    // Syncs MTP KV cache from trunk hidden states (prefill, chunked prefill, or post-verify refill)
    // and updates each sequence's carry_hidden for the next draft round.
    //
    // hidden_indices[i] for i in [0, T):
    //   -2   : zero hidden (for pos == 0)
    //   -1   : sequence's existing carry_hidden
    //   >= 0 : row index into q4.mtp_target_hidden from the last trunk forward
    //
    // next_carry_indices[s] for s in [0, num_seqs):
    //   < 0  : leave sequence carry_hidden unchanged
    //   >= 0 : row index into q4.mtp_target_hidden to copy into carry_hidden[seq_slot]
    template <typename State>
    void sync_from_target(
        State& st,
        qwen4::Engine& q4,
        const uint32_t* token_ids_ptr, size_t token_ids_len,
        const int32_t* hidden_indices_ptr, size_t hidden_indices_len,
        const uint32_t* positions_ptr, size_t positions_len,
        const int32_t* slot_mapping_ptr, size_t slot_mapping_len,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const uint64_t* seq_ids_ptr, size_t seq_ids_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const int32_t* next_carry_indices_ptr, size_t next_carry_indices_len
    ) {
        if (!initialized) throw std::runtime_error("Qwen4 MTP engine is not finalized");
        if (poisoned) throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        if (seq_ids_len == 0 || !seq_ids_ptr) throw std::runtime_error("mtp_sync requires non-empty seq_ids");
        if (next_carry_indices_len != seq_ids_len || !next_carry_indices_ptr) {
            throw std::runtime_error("mtp_sync next_carry_indices length mismatch");
        }
        const size_t num_seqs = seq_ids_len;
        const size_t T = token_ids_len;
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);

        const auto seq_slots = sequence_slots(q4, seq_ids_ptr, num_seqs);
        for (size_t s = 0; s < num_seqs; ++s) {
            int nc = next_carry_indices_ptr[s];
            if (nc >= q4.mtp_target_hidden_rows) {
                throw std::runtime_error("mtp_sync next_carry_index out of range");
            }
        }

        uint32_t max_ctx_len = 0, max_q_len = 0;
        std::vector<int32_t> hidden_src_host;
        if (T > 0) {
            if (!token_ids_ptr || !hidden_indices_ptr || !positions_ptr || !slot_mapping_ptr ||
                !query_starts_ptr || !context_lens_ptr || !block_tables_ptr) {
                throw std::runtime_error("mtp_sync null input pointer for T > 0");
            }
            if (T > INT_MAX || max_blocks_per_seq > INT_MAX) {
                throw std::runtime_error("mtp_sync dimensions out of range");
            }
            if (hidden_indices_len != T || positions_len != T || slot_mapping_len != T) {
                throw std::runtime_error("mtp_sync token-aligned array length mismatch");
            }
            if (query_starts_len != num_seqs + 1 || context_lens_len != num_seqs) {
                throw std::runtime_error("mtp_sync query_starts/context_lens length mismatch");
            }
            if (query_starts_ptr[0] != 0 || query_starts_ptr[num_seqs] != T) {
                throw std::runtime_error("mtp_sync query_starts must span [0, T]");
            }
            if (block_tables_len != num_seqs * static_cast<size_t>(max_blocks_per_seq)) {
                throw std::runtime_error("mtp_sync block_tables length mismatch");
            }

            for (size_t s = 0; s < num_seqs; ++s) {
                uint32_t qs = query_starts_ptr[s];
                uint32_t qe = query_starts_ptr[s + 1];
                if (qe < qs || qe > T) throw std::runtime_error("mtp_sync invalid query_starts range");
                uint32_t q_len = qe - qs;
                uint32_t ctx_len = context_lens_ptr[s];
                if (ctx_len < q_len || ctx_len > q4.model_cfg.max_seq_len || ctx_len > st.total_kv_slots) {
                    throw std::runtime_error("mtp_sync invalid context_len");
                }
                if (ctx_len > max_ctx_len) max_ctx_len = ctx_len;
                if (q_len > max_q_len) max_q_len = q_len;
                uint32_t needed_blocks = (ctx_len + st.block_size - 1) / st.block_size;
                if (needed_blocks > max_blocks_per_seq) {
                    throw std::runtime_error("mtp_sync block table too small for context_len");
                }
                const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
                for (uint32_t b = 0; b < needed_blocks; ++b) {
                    if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= st.num_kv_blocks) {
                        throw std::runtime_error("mtp_sync invalid physical block id");
                    }
                }
            }

            hidden_src_host.resize(T);
            for (size_t s = 0; s < num_seqs; ++s) {
                int slot = seq_slots[s];
                for (uint32_t i = query_starts_ptr[s]; i < query_starts_ptr[s + 1]; ++i) {
                    if (token_ids_ptr[i] >= q4.model_cfg.vocab_size) {
                        throw std::runtime_error("mtp_sync token id out of range");
                    }
                    if (positions_ptr[i] >= q4.model_cfg.max_seq_len) {
                        throw std::runtime_error("mtp_sync position out of range");
                    }
                    if (slot_mapping_ptr[i] < 0 || static_cast<int64_t>(slot_mapping_ptr[i]) >= st.total_kv_slots) {
                        throw std::runtime_error("mtp_sync kv slot out of range");
                    }
                    int32_t hi = hidden_indices_ptr[i];
                    if (hi == -2) {
                        hidden_src_host[i] = -1; // zero hidden
                    } else if (hi == -1) {
                        if (static_cast<size_t>(slot) >= carry_valid.size() || !carry_valid[slot]) {
                            throw std::runtime_error("mtp_sync requested carry_hidden for uninitialized sequence");
                        }
                        hidden_src_host[i] = -(slot + 2); // sequence carry_hidden
                    } else if (hi >= 0 && hi < q4.mtp_target_hidden_rows) {
                        hidden_src_host[i] = hi;
                    } else {
                        throw std::runtime_error("mtp_sync hidden_index out of range");
                    }
                }
            }
        }

        // All inputs validated; now synchronize any in-flight staging DMA before mutating staging buffers.
        ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        wait_staging();
        StagingGuard staging_guard{*this, st.stream};
        bool staged_h2d = false;

        bool any_carry = false;
        for (size_t s = 0; s < num_seqs; ++s) {
            if (next_carry_indices_ptr[s] >= 0) { any_carry = true; break; }
        }
        if ((T > 0 && q4.qsa_active) || any_carry) {
            h_carry_dst.ensure(num_seqs * sizeof(int32_t));
            if (d_carry_dst.ensure(num_seqs * sizeof(int32_t))) ++buf_gen;
            std::memcpy(h_carry_dst.ptr, seq_slots.data(), num_seqs * sizeof(int32_t));
            staging_guard.arm();
            check_cuda(cudaMemcpyAsync(d_carry_dst.ptr, h_carry_dst.ptr, num_seqs * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp seq slots");
            staged_h2d = true;
        }

        if (T > 0) {
            size_t meta_bytes = StepMetadata::bytes(T, 0, num_seqs, block_tables_len);
            ensure_scratchpads(st, q4, T, 0, num_seqs, block_tables_len);
            h_meta_packed.ensure(meta_bytes);
            h_hidden_src.ensure(T * sizeof(int32_t));
            std::memcpy(h_hidden_src.ptr, hidden_src_host.data(), T * sizeof(int32_t));
            StepMetadata hmeta(h_meta_packed.ptr, T, 0, num_seqs);
            std::memcpy(hmeta.tokens, token_ids_ptr, T * sizeof(uint32_t));
            std::memcpy(hmeta.positions, positions_ptr, T * sizeof(uint32_t));
            std::memcpy(hmeta.slots, slot_mapping_ptr, T * sizeof(int32_t));
            std::memcpy(hmeta.contexts, context_lens_ptr, num_seqs * sizeof(uint32_t));
            std::memcpy(hmeta.starts, query_starts_ptr, (num_seqs + 1) * sizeof(uint32_t));
            std::memcpy(hmeta.tables, block_tables_ptr, block_tables_len * sizeof(int32_t));

            staging_guard.arm();
            check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, h_meta_packed.ptr, meta_bytes,
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp sync metadata");
            check_cuda(cudaMemcpyAsync(d_hidden_src.ptr, h_hidden_src.ptr, T * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp hidden_src");
            staged_h2d = true;

            StepMetadata dmeta(d_meta_packed.ptr, T, 0, num_seqs);
            run_layer_forward(st, q4, dmeta, q4.qsa_active ? d_carry_dst.as<int32_t>() : nullptr,
                              static_cast<int>(T), static_cast<int>(num_seqs),
                              static_cast<int>(max_blocks_per_seq), max_ctx_len, max_q_len,
                              nullptr, d_hidden_src.as<int32_t>(), nullptr, nullptr, 0, nullptr);
        }

        // Update carry_hidden AFTER any T > 0 sync has consumed the previous carry_hidden.
        if (any_carry) {
            h_carry_src.ensure(num_seqs * sizeof(int32_t));
            if (d_carry_src.ensure(num_seqs * sizeof(int32_t))) ++buf_gen;
            std::memcpy(h_carry_src.ptr, next_carry_indices_ptr, num_seqs * sizeof(int32_t));
            staging_guard.arm();
            check_cuda(cudaMemcpyAsync(d_carry_src.ptr, h_carry_src.ptr, num_seqs * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp carry src");
            staged_h2d = true;
            mtp_copy_carry_kernel<<<static_cast<uint32_t>(num_seqs), 256, 0, st.stream>>>(
                q4.mtp_target_hidden.as<fp16>(), d_carry_src.as<int32_t>(), d_carry_dst.as<int32_t>(),
                carry_hidden.as<fp16>(), HC_H);
            check_cuda(cudaGetLastError(), "mtp_copy_carry_kernel");
            for (size_t s = 0; s < num_seqs; ++s) {
                if (next_carry_indices_ptr[s] >= 0) {
                    carry_valid[seq_slots[s]] = 1;
                }
            }
        }
        if (staged_h2d) {
            record_staging(st.stream);
            staging_guard.finish_recorded();
        }
    }

    // Overlapped non-speculative step priming: uses double-buffered pinned staging indexed by
    // `slot_idx` (0 or 1) so consecutive submit_step calls never stall on host staging events.
    // Supports GPU token relay (`prev_sample_slots` + `prev_tokens_dev`) and vision slices (`media`).
    template <typename State>
    void sync_from_target_step(
        State& st,
        qwen4::Engine& q4,
        uint32_t slot_idx,
        const uint32_t* token_ids_ptr, size_t T,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        const uint32_t* prev_tokens_dev,
        const int32_t* hidden_indices_ptr,
        const uint32_t* positions_ptr,
        const int32_t* slot_mapping_ptr,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr, size_t num_seqs,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const int32_t* next_carry_indices_ptr,
        const vision::Batch* media
    ) {
        if (!initialized) throw std::runtime_error("Qwen4 MTP engine is not finalized");
        if (poisoned) throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const auto seq_slots = sequence_slots(q4, seq_ids_ptr, num_seqs);

        uint32_t max_ctx_len = 0, max_q_len = 0;
        std::vector<int32_t> hidden_src_host(T);
        for (size_t s = 0; s < num_seqs; ++s) {
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            if (context_lens_ptr[s] > max_ctx_len) max_ctx_len = context_lens_ptr[s];
            if (q_len > max_q_len) max_q_len = q_len;
            int slot = seq_slots[s];
            for (uint32_t i = qs; i < qe; ++i) {
                int32_t hi = hidden_indices_ptr[i];
                if (hi == -2) {
                    hidden_src_host[i] = -1;
                } else if (hi == -1) {
                    if (static_cast<size_t>(slot) >= carry_valid.size() || !carry_valid[slot]) {
                        throw std::runtime_error("mtp_sync_step requested carry_hidden for uninitialized sequence");
                    }
                    hidden_src_host[i] = -(slot + 2);
                } else {
                    hidden_src_host[i] = hi;
                }
            }
        }

        ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        const uint32_t buf_slot = slot_idx & 1u;

        // Upload seq_slots and next_carry_indices using double-buffered pinned staging (no wait_staging).
        h_step_carry_dst[buf_slot].ensure(num_seqs * sizeof(int32_t));
        h_step_carry_src[buf_slot].ensure(num_seqs * sizeof(int32_t));
        if (d_carry_dst.ensure(num_seqs * sizeof(int32_t))) ++buf_gen;
        if (d_carry_src.ensure(num_seqs * sizeof(int32_t))) ++buf_gen;
        std::memcpy(h_step_carry_dst[buf_slot].ptr, seq_slots.data(), num_seqs * sizeof(int32_t));
        std::memcpy(h_step_carry_src[buf_slot].ptr, next_carry_indices_ptr, num_seqs * sizeof(int32_t));
        check_cuda(cudaMemcpyAsync(d_carry_dst.ptr, h_step_carry_dst[buf_slot].ptr, num_seqs * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp step seq slots");
        check_cuda(cudaMemcpyAsync(d_carry_src.ptr, h_step_carry_src[buf_slot].ptr, num_seqs * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp step carry src");

        if (T > 0) {
            size_t meta_bytes = StepMetadata::bytes(T, 0, num_seqs, block_tables_len);
            ensure_scratchpads(st, q4, T, 0, num_seqs, block_tables_len);
            h_step_meta_packed[buf_slot].ensure(meta_bytes);
            h_step_hidden_src[buf_slot].ensure(T * sizeof(int32_t));
            std::memcpy(h_step_hidden_src[buf_slot].ptr, hidden_src_host.data(), T * sizeof(int32_t));
            StepMetadata hmeta(h_step_meta_packed[buf_slot].ptr, T, 0, num_seqs);
            for (size_t i = 0; i < T; ++i) {
                int32_t prev = prev_sample_slots_len ? prev_sample_slots_ptr[i] : -1;
                hmeta.tokens[i] = prev < 0 ? token_ids_ptr[i] : static_cast<uint32_t>(~prev);
            }
            std::memcpy(hmeta.positions, positions_ptr, T * sizeof(uint32_t));
            std::memcpy(hmeta.slots, slot_mapping_ptr, T * sizeof(int32_t));
            std::memcpy(hmeta.contexts, context_lens_ptr, num_seqs * sizeof(uint32_t));
            std::memcpy(hmeta.starts, query_starts_ptr, (num_seqs + 1) * sizeof(uint32_t));
            std::memcpy(hmeta.tables, block_tables_ptr, block_tables_len * sizeof(int32_t));

            check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, h_step_meta_packed[buf_slot].ptr, meta_bytes,
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp step metadata");
            check_cuda(cudaMemcpyAsync(d_hidden_src.ptr, h_step_hidden_src[buf_slot].ptr, T * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp step hidden_src");

            StepMetadata dmeta(d_meta_packed.ptr, T, 0, num_seqs);
            const fp16* direct_emb = nullptr;
            const ushort2* img_grid = nullptr;
            if (media && media->count > 0) {
                fp16* emb_buf = q4.sublayer_in.as<fp16>();
                mtp_gather_embed_kernel<<<static_cast<uint32_t>(T), 256, 0, st.stream>>>(
                    st.embed_tokens.template as<fp16>(), dmeta.tokens, prev_tokens_dev, emb_buf, H);
                check_cuda(cudaGetLastError(), "mtp_gather_embed_kernel");
                media->apply(st.stream, emb_buf, H, 0);
                direct_emb = emb_buf;
                img_grid = media->grid;
            }
            bool use_qsa_sparse = q4.qsa_active && max_ctx_len > static_cast<uint32_t>(q4.qsa_sparse_threshold);
            run_layer_forward_explicit(
                st, q4, dmeta, q4.qsa_active ? d_carry_dst.as<int32_t>() : nullptr,
                static_cast<int>(T), static_cast<int>(num_seqs),
                static_cast<int>(max_blocks_per_seq), use_qsa_sparse, max_q_len,
                prev_tokens_dev, d_hidden_src.as<int32_t>(), nullptr, nullptr, 0, nullptr,
                nullptr, direct_emb, img_grid, nullptr);
        }

        mtp_copy_carry_kernel<<<static_cast<uint32_t>(num_seqs), 256, 0, st.stream>>>(
            q4.mtp_target_hidden.as<fp16>(), d_carry_src.as<int32_t>(), d_carry_dst.as<int32_t>(),
            carry_hidden.as<fp16>(), HC_H);
        check_cuda(cudaGetLastError(), "mtp_copy_carry_kernel(step)");
        for (size_t s = 0; s < num_seqs; ++s) {
            if (next_carry_indices_ptr[s] >= 0) {
                carry_valid[seq_slots[s]] = 1;
            }
        }
    }

    // Runs `num_steps` autoregressive single-layer MTP draft steps for `num_seqs` sequences.
    // Step 0 consumes (initial_token_or_prev_slot[s], carry_hidden[seq_slot[s]]) at initial_positions[s].
    // Step k >= 1 relays the previous step's greedy token and pre-mixer hidden state entirely on GPU.
    // If draft_slot_mapping_ptr is null (len == 0), physical KV slots are derived from block_tables.
    // If out_draft_tokens_ptr is non-null, writes [num_seqs, num_steps] (seq-major) to host.
    template <typename State>
    void draft_steps(
        State& st,
        qwen4::Engine& q4,
        uint32_t num_steps,
        const uint32_t* initial_tokens_ptr, size_t initial_tokens_len,
        const int32_t* initial_prev_slots_ptr, size_t initial_prev_slots_len,
        const uint32_t* initial_positions_ptr, size_t initial_positions_len,
        const uint32_t* initial_context_lens_ptr, size_t initial_context_lens_len,
        const uint64_t* seq_ids_ptr, size_t seq_ids_len,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const int32_t* draft_slot_mapping_ptr, size_t draft_slot_mapping_len,
        uint32_t* out_draft_tokens_ptr, size_t out_draft_tokens_len
    ) {
        if (!initialized) throw std::runtime_error("Qwen4 MTP engine is not finalized");
        if (poisoned) throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        if (num_steps == 0 || num_steps > static_cast<uint32_t>(MAX_DRAFT_STEPS)) {
            throw std::runtime_error("mtp_draft num_steps must be in 1..32");
        }
        if (seq_ids_len == 0 || seq_ids_len > INT_MAX || max_blocks_per_seq > INT_MAX) {
            throw std::runtime_error("mtp_draft invalid batch dimensions");
        }
        const size_t B = seq_ids_len;
        if (!seq_ids_ptr || !initial_tokens_ptr || !initial_positions_ptr ||
            !initial_context_lens_ptr || !block_tables_ptr) {
            throw std::runtime_error("mtp_draft null input pointer");
        }
        if (initial_tokens_len != B || initial_positions_len != B || initial_context_lens_len != B) {
            throw std::runtime_error("mtp_draft per-sequence array length mismatch");
        }
        if (initial_prev_slots_len && (initial_prev_slots_len != B || !initial_prev_slots_ptr)) {
            throw std::runtime_error("mtp_draft initial_prev_slots length mismatch");
        }
        if (block_tables_len != B * static_cast<size_t>(max_blocks_per_seq)) {
            throw std::runtime_error("mtp_draft block_tables length mismatch");
        }
        if (draft_slot_mapping_len && (draft_slot_mapping_len != B * num_steps || !draft_slot_mapping_ptr)) {
            throw std::runtime_error("mtp_draft draft_slot_mapping length mismatch");
        }
        if (out_draft_tokens_ptr && out_draft_tokens_len != B * num_steps) {
            throw std::runtime_error("mtp_draft out_draft_tokens length mismatch");
        }

        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const auto seq_slots = sequence_slots(q4, seq_ids_ptr, B);
        for (size_t s = 0; s < B; ++s) {
            const int slot = seq_slots[s];
            if (static_cast<size_t>(slot) >= carry_valid.size() || !carry_valid[slot]) {
                throw std::runtime_error("mtp_draft called for sequence without initialized MTP carry_hidden");
            }
            int32_t prev = initial_prev_slots_len ? initial_prev_slots_ptr[s] : -1;
            if (prev < -1 || (prev >= 0 && static_cast<size_t>(prev) >= st.last_count)) {
                throw std::runtime_error("mtp_draft initial_prev_slot out of range");
            }
            if (prev < 0 && initial_tokens_ptr[s] >= q4.model_cfg.vocab_size) {
                throw std::runtime_error("mtp_draft initial token id out of range");
            }
            uint64_t end_pos = static_cast<uint64_t>(initial_positions_ptr[s]) + num_steps;
            uint64_t end_ctx = static_cast<uint64_t>(initial_context_lens_ptr[s]) + num_steps - 1;
            if (end_pos > q4.model_cfg.max_seq_len || initial_context_lens_ptr[s] == 0 ||
                end_ctx > q4.model_cfg.max_seq_len || end_ctx > static_cast<uint64_t>(st.total_kv_slots)) {
                throw std::runtime_error("mtp_draft position or context_len exceeds limit");
            }
            uint32_t needed_blocks = static_cast<uint32_t>((end_ctx + st.block_size - 1) / st.block_size);
            if (needed_blocks > max_blocks_per_seq) {
                throw std::runtime_error("mtp_draft block table too small for draft horizon");
            }
            const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
            for (uint32_t b = 0; b < needed_blocks; ++b) {
                if (row[b] < 0 || static_cast<uint32_t>(row[b]) >= st.num_kv_blocks) {
                    throw std::runtime_error("mtp_draft invalid physical block id");
                }
            }
            if (draft_slot_mapping_len) {
                for (uint32_t k = 0; k < num_steps; ++k) {
                    int32_t kv_slot = draft_slot_mapping_ptr[s * num_steps + k];
                    if (kv_slot < 0 || static_cast<int64_t>(kv_slot) >= st.total_kv_slots) {
                        throw std::runtime_error("mtp_draft kv slot out of range");
                    }
                }
            }
        }
        ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        wait_staging();

        size_t meta_bytes = StepMetadata::bytes(B, B, B, block_tables_len);
        size_t meta_stride = (meta_bytes + 15) & ~static_cast<size_t>(15);
        ensure_scratchpads(st, q4, B, B, B, block_tables_len);
        bool draft_moved = false;
        draft_moved |= out_hidden[0].ensure(B * HC_H * sizeof(fp16));
        draft_moved |= out_hidden[1].ensure(B * HC_H * sizeof(fp16));
        draft_moved |= d_draft_tokens.ensure(static_cast<size_t>(num_steps) * B * sizeof(uint32_t));
        if (draft_moved) ++buf_gen;
        h_meta_packed.ensure(static_cast<size_t>(num_steps) * meta_stride);
        h_hidden_src.ensure(B * sizeof(int32_t));

        int32_t* h_src = h_hidden_src.as<int32_t>();
        for (size_t s = 0; s < B; ++s) {
            h_src[s] = -(seq_slots[s] + 2);
        }
        if (q4.qsa_active) {
            h_carry_dst.ensure(B * sizeof(int32_t));
            if (d_carry_dst.ensure(B * sizeof(int32_t))) ++buf_gen;
            std::memcpy(h_carry_dst.ptr, seq_slots.data(), B * sizeof(int32_t));
        }
        StagingGuard staging_guard{*this, st.stream};
        staging_guard.arm();
        check_cuda(cudaMemcpyAsync(d_hidden_src.ptr, h_src, B * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload mtp draft hidden_src");
        if (q4.qsa_active) {
            check_cuda(cudaMemcpyAsync(d_carry_dst.ptr, h_carry_dst.ptr, B * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp draft seq slots");
        }

        for (uint32_t k = 0; k < num_steps; ++k) {
            uint8_t* stage = h_meta_packed.as<uint8_t>() + static_cast<size_t>(k) * meta_stride;
            StepMetadata hmeta(stage, B, B, B);
            uint32_t max_ctx_len = 0;
            for (size_t s = 0; s < B; ++s) {
                hmeta.sampling[s] = {0ULL, 0ULL, 0.0f, 1.0f, 0U, 0.0f, 0.0f, 1.0f}; // greedy draft argmax
                if (k == 0) {
                    int32_t prev = initial_prev_slots_len ? initial_prev_slots_ptr[s] : -1;
                    hmeta.tokens[s] = prev < 0 ? initial_tokens_ptr[s] : static_cast<uint32_t>(~prev);
                } else {
                    hmeta.tokens[s] = static_cast<uint32_t>(~static_cast<int32_t>(s));
                }
                uint32_t pos = initial_positions_ptr[s] + k;
                uint32_t ctx = initial_context_lens_ptr[s] + k;
                hmeta.positions[s] = pos;
                hmeta.contexts[s] = ctx;
                hmeta.starts[s] = static_cast<uint32_t>(s);
                hmeta.indices[s] = static_cast<uint32_t>(s);
                if (ctx > max_ctx_len) max_ctx_len = ctx;

                int32_t kv_slot = 0;
                if (draft_slot_mapping_len) {
                    kv_slot = draft_slot_mapping_ptr[s * num_steps + k];
                } else {
                    const int32_t* row = block_tables_ptr + s * static_cast<size_t>(max_blocks_per_seq);
                    uint32_t kv_pos = ctx - 1;
                    kv_slot = row[kv_pos / st.block_size] * static_cast<int32_t>(st.block_size) +
                              static_cast<int32_t>(kv_pos % st.block_size);
                }
                hmeta.slots[s] = kv_slot;
            }
            hmeta.starts[B] = static_cast<uint32_t>(B);
            std::memcpy(hmeta.tables, block_tables_ptr, block_tables_len * sizeof(int32_t));

            check_cuda(cudaMemcpyAsync(d_meta_packed.ptr, stage, meta_bytes,
                                       cudaMemcpyHostToDevice, st.stream), "upload mtp draft metadata");

            const uint32_t* prev_toks = (k == 0)
                ? st.out_tokens_dev.template as<uint32_t>()
                : (d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k - 1) * B);
            const int32_t* hsrc_dev = (k == 0) ? d_hidden_src.as<int32_t>() : nullptr;
            const fp16* direct_in = (k == 0) ? nullptr : out_hidden[(k - 1) & 1].as<fp16>();
            fp16* next_out = out_hidden[k & 1].as<fp16>();
            uint32_t* step_tokens_out = d_draft_tokens.as<uint32_t>() + static_cast<size_t>(k) * B;

            StepMetadata dmeta(d_meta_packed.ptr, B, B, B);
            run_layer_forward(st, q4, dmeta, q4.qsa_active ? d_carry_dst.as<int32_t>() : nullptr,
                              static_cast<int>(B), static_cast<int>(B),
                              static_cast<int>(max_blocks_per_seq), max_ctx_len, 1,
                              prev_toks, hsrc_dev, direct_in, next_out,
                              static_cast<int>(B), step_tokens_out);
        }

        if (out_draft_tokens_ptr) {
            size_t total_toks = static_cast<size_t>(num_steps) * B;
            h_draft_tokens.ensure(total_toks * sizeof(uint32_t));
            check_cuda(cudaMemcpyAsync(h_draft_tokens.ptr, d_draft_tokens.ptr,
                                       total_toks * sizeof(uint32_t), cudaMemcpyDeviceToHost, st.stream),
                       "download mtp draft tokens");
            check_cuda(cudaStreamSynchronize(st.stream), "sync mtp draft tokens");
            staging_guard.finish_recorded();
            const uint32_t* src = h_draft_tokens.as<uint32_t>();
            for (size_t s = 0; s < B; ++s) {
                for (uint32_t k = 0; k < num_steps; ++k) {
                    out_draft_tokens_ptr[s * num_steps + k] = src[static_cast<size_t>(k) * B + s];
                }
            }
        } else {
            record_staging(st.stream);
            staging_guard.finish_recorded();
        }
    }
};

} // namespace qwen4_mtp
