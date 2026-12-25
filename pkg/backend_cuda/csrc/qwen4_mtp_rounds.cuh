#pragma once

#include "qwen4_ngram.cuh"

namespace qwen4_mtp {

static constexpr uint32_t MAX_ROUND_DRAFTS = 7;
static constexpr uint32_t MAX_ROUND_VERIFY = MAX_ROUND_DRAFTS + 1;
static_assert(MAX_ROUND_VERIFY <= qwen4::MOE_SMALL_MAX_T && MAX_ROUND_VERIFY <= qwen4::Engine::HC_FAST_MAX_ROWS,
              "Verification must use small-row projections with the single-token reduction order");
static_assert(MAX_ROUND_DRAFTS <= static_cast<uint32_t>(qwen4::Engine::QSA_MAX_ROLLBACK),
              "QSA trunk history must cover MAX_ROUND_DRAFTS rollback depth");

// ============================================================================
// Solo Speculative Round Verification & State-Commit Kernels
// ============================================================================

// Greedy verification on GPU: compares target argmax [0..W-1] against draft tokens [0..W-1].
// Writes result_buf[0] = A (1..W+1), result_buf[1..A] = confirmed tokens, and carry_src[0] = A - 1.
__global__ void mtp_verify_accept_kernel(
    const uint32_t* __restrict__ target_tokens, // [W + 1]
    const uint32_t* __restrict__ draft_tokens,  // [W]
    uint32_t* __restrict__ result_buf,          // [W + 2]: [A, tok_0, ..., tok_W]
    int32_t* __restrict__ carry_src_out,        // [1]: A - 1
    int W
) {
    int accepted_drafts = 0;
    for (int i = 0; i < W; ++i) {
        uint32_t t = target_tokens[i];
        result_buf[1 + i] = t;
        if (t == draft_tokens[i]) {
            ++accepted_drafts;
        } else {
            break;
        }
    }
    if (accepted_drafts == W) {
        result_buf[1 + W] = target_tokens[W];
    }
    int A = accepted_drafts + 1;
    result_buf[0] = static_cast<uint32_t>(A);
    carry_src_out[0] = A - 1;
}

// Replays A accepted tokens (A read from device) across all GDN layers in one launch.
// Numerically bit-for-bit identical to qwen4::gdn_recurrent_scan_d128_kernel state updates.
// Grid: (4, NV, num_gdn_layers), Block: (32, 4).
__global__ void gdn_commit_replay_d128_kernel(
    const fp16* __restrict__ saved_qkv_conv, // [num_gdn_layers, max_k, qkv_stride]
    const float* __restrict__ saved_beta,    // [num_gdn_layers, max_k, NV]
    const float* __restrict__ saved_g,       // [num_gdn_layers, max_k, NV]
    float* const* __restrict__ state_pools,  // [num_gdn_layers] each [cap, NV, 128, 128]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf, // result_buf[0] = A
    int max_k, int NK, int NV
) {
    constexpr int TILE_T = 8;
    const int v_chunk = blockIdx.x; // 0..3
    const int hv = blockIdx.y;
    const int g = static_cast<int>(gridDim.z) - 1 - static_cast<int>(blockIdx.z);
    const int tx = threadIdx.x;     // 0..31
    const int ty = threadIdx.y;     // 0..3

    const int A = static_cast<int>(result_buf[0]);
    const int slot = seq_slot_ptr[0];
    const int hk = hv / (NV / NK);
    const int k_dim = NK * 128;
    const int v_dim = NV * 128;
    const int qkv_stride = 2 * k_dim + v_dim;
    const int dv = v_chunk * 32 + tx;

    float* st_base = state_pools[g] + ((static_cast<size_t>(slot) * NV + hv) * 128 + ty * 32) * 128 + dv;
    float st[32];
    #pragma unroll
    for (int e = 0; e < 32; ++e) st[e] = st_base[e * 128];

    __shared__ alignas(16) float sh_k[TILE_T][128];
    __shared__ float sh_v[TILE_T][32];
    __shared__ float sh_decay[TILE_T];
    __shared__ float sh_beta[TILE_T];
    __shared__ float sh_dot[2][4][32];

    const fp16* layer_qkv = saved_qkv_conv + static_cast<size_t>(g) * max_k * qkv_stride;
    const float* layer_beta = saved_beta + static_cast<size_t>(g) * max_k * NV;
    const float* layer_g = saved_g + static_cast<size_t>(g) * max_k * NV;

    for (int tb = 0; tb < A; tb += TILE_T) {
        const int n_steps = (A - tb < TILE_T) ? (A - tb) : TILE_T;
        for (int lt = ty; lt < n_steps; lt += 4) {
            const int t = tb + lt;
            const fp16* row = layer_qkv + static_cast<size_t>(t) * qkv_stride;
            qwen4::gdn_warp_l2norm_d128<false>(row + k_dim + hk * 128, sh_k[lt], tx);
            sh_v[lt][tx] = __half2float(row[2 * k_dim + hv * 128 + dv]);
            if (tx == 0) {
                sh_decay[lt] = expf(layer_g[static_cast<size_t>(t) * NV + hv]);
                sh_beta[lt] = layer_beta[static_cast<size_t>(t) * NV + hv];
            }
        }
        __syncthreads();

        for (int lt = 0; lt < n_steps; ++lt) {
            const int b = lt & 1;
            const float* k_ptr = sh_k[lt] + ty * 32;
            sh_dot[b][ty][tx] = qwen4::gdn_d128_decay_kv_step(st, k_ptr, sh_decay[lt]);
            __syncthreads();

            const float kv_mem =
                ((sh_dot[b][0][tx] + sh_dot[b][1][tx]) + sh_dot[b][2][tx]) + sh_dot[b][3][tx];
            const float delta = (sh_v[lt][tx] - kv_mem) * sh_beta[lt];
            qwen4::gdn_d128_update_step<false>(st, k_ptr, nullptr, delta);
        }
        if (tb + TILE_T < A) __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < 32; ++e) {
        st_base[e * 128] = st[e];
    }
}

// Advances all GDN conv1d states by A accepted tokens in one launch.
// Grid: (num_gdn_layers, (CH + 255) / 256), Block: 256.
__global__ void gdn_conv_commit_kernel(
    const fp16* __restrict__ saved_qkv_raw, // [num_gdn_layers, max_k, CH]
    fp16* const* __restrict__ conv_pools,   // [num_gdn_layers] each [cap, CH, state_len]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf,
    int max_k, int CH, int state_len
) {
    int g = blockIdx.x;
    int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    int A = static_cast<int>(result_buf[0]);
    int slot = seq_slot_ptr[0];
    fp16* st = conv_pools[g] + (static_cast<size_t>(slot) * CH + c) * state_len;
    const fp16* inp = saved_qkv_raw + static_cast<size_t>(g) * max_k * CH;

    fp16 old_st[8];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : inp[static_cast<size_t>(idx) * CH + c];
    }
}

// Advances PLE dilated conv1d state by A accepted tokens.
// Grid: ((CH + 255) / 256), Block: 256.
__global__ void ple_conv_commit_kernel(
    const fp16* __restrict__ normed_conv, // [K, CH]
    fp16* __restrict__ conv_state,        // [cap, CH, state_len]
    const int32_t* __restrict__ seq_slot_ptr,
    const uint32_t* __restrict__ result_buf,
    int CH, int state_len
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;

    int A = static_cast<int>(result_buf[0]);
    int slot = seq_slot_ptr[0];
    fp16* st = conv_state + (static_cast<size_t>(slot) * CH + c) * state_len;

    fp16 old_st[16];
    for (int j = 0; j < state_len; ++j) old_st[j] = st[j];
    for (int j = 0; j < state_len; ++j) {
        int idx = A - state_len + j;
        st[j] = (idx < 0) ? old_st[state_len + idx]
                          : normed_conv[static_cast<size_t>(idx) * CH + c];
    }
}

// ============================================================================
// Fixed-Layout Round Metadata & Async PLE Host Callback
// ============================================================================

struct alignas(16) RoundMetaPod {
    GpuSamplingParams draft_sampling[MAX_ROUND_DRAFTS];
    GpuSamplingParams verify_sampling[MAX_ROUND_VERIFY];

    uint32_t draft_tokens[MAX_ROUND_DRAFTS];
    uint32_t draft_positions[MAX_ROUND_DRAFTS];
    int32_t draft_slots[MAX_ROUND_DRAFTS];
    uint32_t draft_contexts[MAX_ROUND_DRAFTS];
    uint32_t draft_starts[2];
    uint32_t draft_indices[1];

    uint32_t verify_tokens[MAX_ROUND_VERIFY];
    uint32_t verify_positions[MAX_ROUND_VERIFY];
    int32_t verify_slots[MAX_ROUND_VERIFY];
    uint32_t verify_contexts[1];
    uint32_t verify_starts[2];
    uint32_t verify_indices[MAX_ROUND_VERIFY];

    uint32_t refill_tokens[MAX_ROUND_DRAFTS];
    uint32_t refill_positions[MAX_ROUND_DRAFTS];
    int32_t refill_slots[MAX_ROUND_DRAFTS];
    uint32_t refill_contexts[1];
    uint32_t refill_starts[2];

    int32_t draft_hidden_src[1];
    int32_t seq_slot[1];
    uint8_t seq_reset[1];
    uint8_t _pad[3];
};

struct RoundPleWorkItem {
    const qwen4::NgramTable* ngram = nullptr;
    const std::vector<std::vector<int64_t>>* ple_hists = nullptr;
    const uint32_t* h_drafts = nullptr;
    uint16_t* dst_packed = nullptr;
    size_t dst_bytes = 0;
    int seq_slot = 0;
    uint32_t anchor = 0;
    uint32_t drafts = 0;
    bool failed = false;
};

inline void CUDART_CB ple_round_gather_cb(void* userdata) {
    auto* w = static_cast<RoundPleWorkItem*>(userdata);
    w->failed = false;
    try {
        uint32_t toks[MAX_ROUND_VERIFY];
        toks[0] = w->anchor;
        for (uint32_t i = 0; i < w->drafts; ++i) {
            toks[1 + i] = w->h_drafts[i];
        }
        // Hash against a local copy; host history is committed only after A is known in collect_round.
        std::vector<int64_t> hist_copy = (*w->ple_hists)[w->seq_slot];
        w->ngram->hash_and_gather_seq(toks, static_cast<int>(w->drafts + 1), hist_copy, w->dst_packed);
    } catch (...) {
        w->failed = true;
        if (w->dst_packed && w->dst_bytes) {
            std::memset(w->dst_packed, 0, w->dst_bytes);
        }
    }
}

// ============================================================================
// Solo Qwen4 MTP Speculative Rounds Engine
// ============================================================================

struct RoundsEngine {
    bool require_subset_head = false;
    // Fixed device buffers for CUDA Graph stability (allocated once at finalize).
    PinnedBuf h_meta;
    DeviceBuf d_meta;
    PinnedBuf h_block_table;
    DeviceBuf d_block_table;

    DeviceBuf d_result;    // [MAX_ROUND_VERIFY + 1] uint32: [A, tok_0..tok_W]
    PinnedBuf h_result;    // [MAX_ROUND_VERIFY + 1] uint32
    DeviceBuf d_carry_src; // [1] int32: A - 1

    // Per-GDN-layer saved verification inputs (K <= MAX_ROUND_VERIFY).
    DeviceBuf saved_gdn_qkv_raw;  // [num_gdn_layers, MAX_ROUND_VERIFY, fdim_qkv] fp16
    DeviceBuf saved_gdn_qkv_conv; // [num_gdn_layers, MAX_ROUND_VERIFY, fdim_qkv] fp16
    DeviceBuf saved_gdn_beta;     // [num_gdn_layers, MAX_ROUND_VERIFY, NV] fp32
    DeviceBuf saved_gdn_g;        // [num_gdn_layers, MAX_ROUND_VERIFY, NV] fp32
    PinnedBuf h_gdn_rec_ptrs;     // [num_gdn_layers] float* (staged on compute stream)
    PinnedBuf h_gdn_conv_ptrs;    // [num_gdn_layers] fp16*
    DeviceBuf d_gdn_rec_ptrs;     // [num_gdn_layers] float*
    DeviceBuf d_gdn_conv_ptrs;    // [num_gdn_layers] fp16*

    // Per-sequence committed context lengths indexed by qwen4::Engine::seq_map slot_idx.
    std::vector<uint32_t> seq_committed_len;

#if CUDART_VERSION >= 12080
    // Token history uses the same physical slots as KV.
    int ngram_size = 24;
    int ngram_window = 32768;
    DeviceBuf d_history;      // [total_kv_slots] uint32
#endif

    // Dedicated PLE staging for speculative rounds (isolated from submit_step double buffers).
    PinnedBuf h_drafts;     // [MAX_ROUND_DRAFTS] uint32
    PinnedBuf h_ple_packed; // [MAX_ROUND_VERIFY, num_heads, row_words] uint16
    DeviceBuf d_ple_packed; // [MAX_ROUND_VERIFY, num_heads, row_words] uint16
    RoundPleWorkItem ple_work;

    cudaEvent_t ev_draft_done = nullptr;
    cudaEvent_t ev_ple_ready = nullptr;
    cudaEvent_t ev_computed = nullptr;
    cudaEvent_t ev_copied = nullptr;

    // Lazily captured CUDA graphs indexed by [drafts - 1][sparse].
    GraphEntry draft_graphs_exact[MAX_ROUND_DRAFTS][2];
    GraphEntry draft_graphs_dyn[MAX_ROUND_DRAFTS][2];
    GraphEntry verify_graphs[MAX_ROUND_DRAFTS][2];
    DraftHeadState draft_head;
    uint64_t captured_q4_gen = UINT64_MAX;
    uint64_t captured_mtp_gen = UINT64_MAX;
    uint64_t captured_head_gen = UINT64_MAX;

    // Single in-flight ticket state.
    bool initialized = false;
    bool pending = false;
    uint32_t next_slot_id = 0;
    uint32_t active_slot_id = 0;
    uint64_t pending_seq_id = 0;
    int pending_seq_slot = -1;
    uint32_t pending_drafts = 0;
    uint32_t pending_anchor = 0;
    uint32_t pending_position = 0;

    void invalidate_seq(int slot) {
        if (slot >= 0 && static_cast<size_t>(slot) < seq_committed_len.size()) {
            seq_committed_len[slot] = 0;
        }
        draft_head.invalidate_seq(slot);
    }

    ~RoundsEngine() {
        invalidate_graphs();
        if (ev_draft_done) { cudaEventDestroy(ev_draft_done); ev_draft_done = nullptr; }
        if (ev_ple_ready) { cudaEventDestroy(ev_ple_ready); ev_ple_ready = nullptr; }
        if (ev_computed) { cudaEventDestroy(ev_computed); ev_computed = nullptr; }
        if (ev_copied) { cudaEventDestroy(ev_copied); ev_copied = nullptr; }
    }

    void invalidate_graphs() {
        for (auto& row : draft_graphs_exact) {
            for (auto& g : row) g.destroy();
        }
        for (auto& row : draft_graphs_dyn) {
            for (auto& g : row) g.destroy();
        }
        for (auto& row : verify_graphs) {
            for (auto& g : row) g.destroy();
        }
    }

    template <typename State>
    void finalize(State& st, qwen4::Engine& q4, Engine& mtp) {
        const size_t H = q4.model_cfg.hidden_size;
        const size_t HC = q4.cfg.hc_count;
        const size_t HC_H = HC * H;
        const size_t NV = q4.cfg.linear_num_value_heads;
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);

        h_meta.ensure(sizeof(RoundMetaPod));
        d_meta.ensure(sizeof(RoundMetaPod));
        h_block_table.ensure(static_cast<size_t>(st.graph_max_blocks) * sizeof(int32_t));
        d_block_table.ensure(static_cast<size_t>(st.graph_max_blocks) * sizeof(int32_t));
        d_result.ensure((MAX_ROUND_VERIFY + 1) * sizeof(uint32_t));
        h_result.ensure((MAX_ROUND_VERIFY + 1) * sizeof(uint32_t));
        d_carry_src.ensure(sizeof(int32_t));

        if (ngdn > 0) {
            saved_gdn_qkv_raw.ensure(ngdn * MAX_ROUND_VERIFY * q4.fdim_qkv * sizeof(fp16));
            saved_gdn_qkv_conv.ensure(ngdn * MAX_ROUND_VERIFY * q4.fdim_qkv * sizeof(fp16));
            saved_gdn_beta.ensure(ngdn * MAX_ROUND_VERIFY * NV * sizeof(float));
            saved_gdn_g.ensure(ngdn * MAX_ROUND_VERIFY * NV * sizeof(float));
            h_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            h_gdn_conv_ptrs.ensure(ngdn * sizeof(fp16*));
            d_gdn_rec_ptrs.ensure(ngdn * sizeof(float*));
            d_gdn_conv_ptrs.ensure(ngdn * sizeof(fp16*));
        }

        if (q4.has_ple) {
            h_drafts.ensure(MAX_ROUND_DRAFTS * sizeof(uint32_t));
            size_t ple_bytes = MAX_ROUND_VERIFY * q4.ngram.num_heads * q4.ngram.row_words * sizeof(uint16_t);
            h_ple_packed.ensure(ple_bytes);
            d_ple_packed.ensure(ple_bytes);
        }

        if (q4.uses_d256_gqa8()) {
            const int heads = static_cast<int>(q4.model_cfg.num_attention_heads);
            const size_t parts = q4.attn_d256_partitions(1, heads / 8);
            q4.attn_partials_d256.ensure(MAX_ROUND_VERIFY * parts * heads * sizeof(qwen4::Partial256));
        }

        // Pre-allocate scratchpads so round capture pointers are stable from the first round.
        q4.ensure_scratchpads(st, 64, MAX_ROUND_VERIFY, 1, static_cast<size_t>(st.graph_max_blocks));
        if (q4.mtp_target_hidden.ensure(MAX_ROUND_VERIFY * HC_H * sizeof(fp16))) {
            q4.invalidate_decode();
        }
        mtp.ensure_scratchpads(st, q4, MAX_ROUND_VERIFY, MAX_ROUND_VERIFY, 1, static_cast<size_t>(st.graph_max_blocks));
        bool mtp_moved = false;
        mtp_moved |= mtp.out_hidden[0].ensure(HC_H * sizeof(fp16));
        mtp_moved |= mtp.out_hidden[1].ensure(HC_H * sizeof(fp16));
        mtp_moved |= mtp.d_draft_tokens.ensure(MAX_ROUND_DRAFTS * sizeof(uint32_t));
        if (mtp_moved) ++mtp.buf_gen;

        check_cuda(cudaEventCreateWithFlags(&ev_draft_done, cudaEventDisableTiming), "create round draft event");
        check_cuda(cudaEventCreateWithFlags(&ev_ple_ready, cudaEventDisableTiming), "create round ple event");
        check_cuda(cudaEventCreateWithFlags(&ev_computed, cudaEventDisableTiming), "create round computed event");
        check_cuda(cudaEventCreateWithFlags(&ev_copied, cudaEventDisableTiming), "create round copied event");

        refresh_gdn_ptrs(q4, st.stream);
        draft_head.finalize(st, static_cast<int>(MAX_ROUND_VERIFY), std::max(1, q4.pool_capacity));
        if (require_subset_head && !draft_head.enabled) {
            throw std::runtime_error("--mtp-vocab-blocks requires a compatible 6-bit mul1 output head");
        }
        seq_committed_len.assign(static_cast<size_t>(std::max(1, q4.pool_capacity)), 0);
#if CUDART_VERSION >= 12080
        if (ngram_size > 0) {
            const size_t hist_bytes = static_cast<size_t>(st.total_kv_slots) * sizeof(uint32_t);
            d_history.ensure(hist_bytes);
            check_cuda(cudaMemsetAsync(d_history.ptr, 0, hist_bytes, st.stream), "zero qwen4 ngram history");
        }
#endif
        captured_q4_gen = q4.graph_gen;
        captured_mtp_gen = mtp.buf_gen;
        captured_head_gen = draft_head.buf_gen;
        check_cuda(cudaStreamSynchronize(st.stream), "finalize qwen4 mtp rounds");
        initialized = true;
    }

    void refresh_gdn_ptrs(const qwen4::Engine& q4, cudaStream_t stream) {
        const size_t ngdn = static_cast<size_t>(q4.num_gdn_layers);
        if (ngdn == 0) return;
        auto** rec_ptrs = h_gdn_rec_ptrs.as<float*>();
        auto** conv_ptrs = h_gdn_conv_ptrs.as<fp16*>();
        for (size_t g = 0; g < ngdn; ++g) {
            rec_ptrs[g] = q4.gdn_rec_states[g].as<float>();
            conv_ptrs[g] = q4.gdn_conv_states[g].as<fp16>();
        }
        check_cuda(cudaMemcpyAsync(d_gdn_rec_ptrs.ptr, h_gdn_rec_ptrs.ptr, ngdn * sizeof(float*),
                                   cudaMemcpyHostToDevice, stream), "upload round gdn rec ptrs");
        check_cuda(cudaMemcpyAsync(d_gdn_conv_ptrs.ptr, h_gdn_conv_ptrs.ptr, ngdn * sizeof(fp16*),
                                   cudaMemcpyHostToDevice, stream), "upload round gdn conv ptrs");
    }

    template <typename State>
    void warm_cublas_plans(State& st, const qwen4::Engine& q4, int W) {
        const int H = static_cast<int>(q4.model_cfg.hidden_size);
        const int HC_H = static_cast<int>(q4.cfg.hc_count) * H;
        const int RANK = static_cast<int>(q4.cfg.hc_lowrank);
        const int K = W + 1;
        for (int m : {1, W, K}) {
            (void)st.get_or_create_plan(m, RANK, HC_H, false);
            (void)st.get_or_create_plan(m, HC_H, RANK, false);
        }
        if (q4.has_ple) {
            const int ple_dim = static_cast<int>(q4.cfg.ple_embed_dim);
            (void)st.get_or_create_plan(1, HC_H, ple_dim, false);
            (void)st.get_or_create_plan(1, H, ple_dim, false);
        }
    }

    static StepMetadata make_draft_meta(RoundMetaPod* pod, int32_t* bt, uint32_t k) {
        StepMetadata m{};
        m.sampling = &pod->draft_sampling[k];
        m.tokens = &pod->draft_tokens[k];
        m.positions = &pod->draft_positions[k];
        m.slots = &pod->draft_slots[k];
        m.contexts = &pod->draft_contexts[k];
        m.starts = pod->draft_starts;
        m.indices = pod->draft_indices;
        m.tables = bt;
        return m;
    }

    static StepMetadata make_verify_meta(RoundMetaPod* pod, int32_t* bt) {
        StepMetadata m{};
        m.sampling = pod->verify_sampling;
        m.tokens = pod->verify_tokens;
        m.positions = pod->verify_positions;
        m.slots = pod->verify_slots;
        m.contexts = pod->verify_contexts;
        m.starts = pod->verify_starts;
        m.indices = pod->verify_indices;
        m.tables = bt;
        return m;
    }

    static StepMetadata make_refill_meta(RoundMetaPod* pod, int32_t* bt) {
        StepMetadata m{};
        m.sampling = nullptr;
        m.tokens = pod->refill_tokens;
        m.positions = pod->refill_positions;
        m.slots = pod->refill_slots;
        m.contexts = pod->refill_contexts;
        m.starts = pod->refill_starts;
        m.indices = nullptr;
        m.tables = bt;
        return m;
    }

    // Validates submit_step invariants in rounds mode BEFORE target execution mutates state.
    void validate_submit_step(
        const qwen4::Engine& q4,
        const Engine& mtp,
        bool any_step_pending,
        const int32_t* prev_sample_slots_ptr, size_t prev_sample_slots_len,
        size_t T,
        const uint32_t* positions_ptr,
        const uint32_t* query_starts_ptr,
        const uint32_t* context_lens_ptr,
        const uint64_t* seq_ids_ptr, size_t num_seqs,
        const std::vector<uint8_t>& vision_seqs
    ) const {
        if (!initialized) throw std::runtime_error("Qwen4 MTP rounds engine is not finalized");
        if (mtp.poisoned) throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        if (pending || any_step_pending) {
            throw std::runtime_error("MTP rounds mode allows at most one in-flight ticket");
        }
        if (prev_sample_slots_len) {
            for (size_t i = 0; i < T; ++i) {
                if (prev_sample_slots_ptr[i] >= 0) {
                    throw std::runtime_error("MTP rounds mode requires explicit token_ids in submit_step");
                }
            }
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            if (!vision_seqs.empty() && vision_seqs[s]) continue;
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            uint32_t q_len = qe - qs;
            uint32_t start_pos = positions_ptr[qs];
            for (uint32_t i = qs; i < qe; ++i) {
                if (positions_ptr[i] != start_pos + (i - qs)) {
                    throw std::runtime_error("submit_step in MTP rounds mode requires contiguous token positions");
                }
            }
            if (context_lens_ptr[s] != start_pos + q_len) {
                throw std::runtime_error("submit_step in MTP rounds mode requires context_len == start_pos + q_len");
            }
            if (start_pos > 0) {
                int slot = q4.find_seq_slot(seq_ids_ptr[s]);
                if (slot < 0 || static_cast<size_t>(slot) >= mtp.carry_valid.size() || !mtp.carry_valid[slot]) {
                    throw std::runtime_error("submit_step in MTP rounds mode received unprimed sequence at position > 0");
                }
                if (static_cast<size_t>(slot) >= seq_committed_len.size() || seq_committed_len[slot] != start_pos) {
                    throw std::runtime_error("submit_step in MTP rounds mode position does not match committed length");
                }
            }
        }
    }

    // Only text sequences participate in MTP. Hidden indices always address the full target batch.
    template <typename State>
    void auto_prime_after_step(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        const uint32_t* token_ids_ptr, size_t T,
        const uint32_t* positions_ptr,
        const int32_t* slot_mapping_ptr,
        const uint32_t* query_starts_ptr, size_t query_starts_len,
        const uint32_t* context_lens_ptr, size_t context_lens_len,
        const uint64_t* seq_ids_ptr, size_t num_seqs,
        const int32_t* block_tables_ptr, size_t block_tables_len,
        uint32_t max_blocks_per_seq,
        const StepMetadata& target,
        const std::vector<uint8_t>& vision_seqs
    ) {
        if (!vision_seqs.empty() && num_seqs == 1) return;
        draft_head.ensure_capacity(q4.pool_capacity, st.stream);
        std::vector<int32_t> hidden_indices(T);
        std::vector<int32_t> next_carry(num_seqs);
        for (size_t s = 0; s < num_seqs; ++s) {
            if (!vision_seqs.empty() && vision_seqs[s]) continue;
            uint32_t qs = query_starts_ptr[s];
            uint32_t qe = query_starts_ptr[s + 1];
            // Target metadata spans the original batch. MTP may only see a text subrange.
            const int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (slot < 0) throw std::runtime_error("missing Qwen4 sequence for MTP priming");
            draft_head.record_prefill_tokens(target.tokens, slot, qs, qe, positions_ptr[qs] == 0, st.stream);
#if CUDART_VERSION >= 12080
            if (ngram_size > 0) {
                qwen4_ngram::record_step_history_kernel<<<(qe - qs + 255) / 256, 256, 0, st.stream>>>(
                    target.tokens + qs, target.slots + qs, static_cast<int>(qe - qs),
                    d_history.as<uint32_t>());
                check_cuda(cudaGetLastError(), "qwen4_ngram::record_step_history_kernel");
            }
#endif
            hidden_indices[qs] = (positions_ptr[qs] == 0) ? -2 : -1;
            for (uint32_t i = qs + 1; i < qe; ++i) {
                hidden_indices[i] = static_cast<int32_t>(i - 1);
            }
            next_carry[s] = static_cast<int32_t>(qe - 1);
        }
        if (vision_seqs.empty()) {
            mtp.sync_from_target(
                st, q4,
                token_ids_ptr, T,
                hidden_indices.data(), T,
                positions_ptr, T,
                slot_mapping_ptr, T,
                query_starts_ptr, query_starts_len,
                context_lens_ptr, context_lens_len,
                seq_ids_ptr, num_seqs,
                block_tables_ptr, block_tables_len,
                max_blocks_per_seq,
                next_carry.data(), num_seqs
            );
        } else {
            // Solo can pair an image sequence with a text sequence in either order.
            for (size_t s = 0; s < num_seqs; ++s) {
                if (vision_seqs[s]) continue;
                uint32_t start = query_starts_ptr[s];
                uint32_t count = query_starts_ptr[s + 1] - start;
                uint32_t starts[] = {0, count};
                mtp.sync_from_target(
                    st, q4, token_ids_ptr + start, count, hidden_indices.data() + start, count,
                    positions_ptr + start, count, slot_mapping_ptr + start, count,
                    starts, 2, context_lens_ptr + s, 1, seq_ids_ptr + s, 1,
                    block_tables_ptr + s * max_blocks_per_seq, max_blocks_per_seq,
                    max_blocks_per_seq, next_carry.data() + s, 1);
            }
        }
        if (seq_committed_len.size() < static_cast<size_t>(q4.pool_capacity)) {
            seq_committed_len.resize(static_cast<size_t>(q4.pool_capacity), 0);
        }
        for (size_t s = 0; s < num_seqs; ++s) {
            int slot = q4.find_seq_slot(seq_ids_ptr[s]);
            if (slot >= 0 && (vision_seqs.empty() || !vision_seqs[s])) {
                seq_committed_len[slot] = context_lens_ptr[s];
            }
        }
    }

    template <typename State>
    uint32_t submit_round(
        State& st,
        qwen4::Engine& q4,
        Engine& mtp,
        bool any_step_pending,
        uint64_t seq_id,
        uint32_t anchor,
        uint32_t position,
        const int32_t* blocks,
        size_t blocks_len,
        uint32_t drafts,
        bool& mutated_gpu,
        int& mutated_seq_slot
    ) {
        if (!initialized || !mtp.initialized) {
            throw std::runtime_error("Qwen4 MTP rounds engine is not finalized");
        }
        if (mtp.poisoned) {
            throw std::runtime_error("Qwen4 MTP engine is poisoned after a CUDA stream failure");
        }
        if (pending || any_step_pending) {
            throw std::runtime_error("MTP rounds mode allows at most one in-flight ticket");
        }
        if (drafts == 0 || drafts > MAX_ROUND_DRAFTS) {
            throw std::runtime_error("submit_mtp_round drafts must be in 1..7");
        }
        if (anchor >= q4.model_cfg.vocab_size) {
            throw std::runtime_error("submit_mtp_round anchor token id out of range");
        }
        if (position == 0) {
            throw std::runtime_error("submit_mtp_round requires position >= 1 (prefill first)");
        }
        if (q4.seq_has_vision(seq_id)) {
            throw std::runtime_error("Qwen4 MTP rounds are not supported with image inputs");
        }
        const int seq_slot = q4.find_seq_slot(seq_id);
        if (seq_slot < 0) {
            throw std::runtime_error("submit_mtp_round unknown sequence id");
        }
        if (static_cast<size_t>(seq_slot) >= mtp.carry_valid.size() || !mtp.carry_valid[seq_slot]) {
            throw std::runtime_error("submit_mtp_round sequence lacks initialized MTP carry_hidden");
        }
        if (static_cast<size_t>(seq_slot) >= seq_committed_len.size() || seq_committed_len[seq_slot] != position) {
            throw std::runtime_error("submit_mtp_round position does not match sequence committed length");
        }
        const uint32_t K = drafts + 1;
        const uint64_t end_ctx = static_cast<uint64_t>(position) + K;
        if (end_ctx > q4.model_cfg.max_seq_len || end_ctx > static_cast<uint64_t>(st.total_kv_slots)) {
            throw std::runtime_error("submit_mtp_round position + drafts + 1 exceeds context or KV limit");
        }
        const uint32_t needed_blocks = static_cast<uint32_t>((end_ctx + st.block_size - 1) / st.block_size);
        if (!blocks || blocks_len < needed_blocks || blocks_len > INT_MAX) {
            throw std::runtime_error("submit_mtp_round block table too small or null");
        }
        for (size_t b = 0; b < blocks_len; ++b) {
            if (blocks[b] < 0 || static_cast<uint32_t>(blocks[b]) >= st.num_kv_blocks) {
                throw std::runtime_error("submit_mtp_round invalid physical block id");
            }
        }

        // All argument validations passed; from here on any failure must clean up GPU streams/state.
        mutated_gpu = true;
        mutated_seq_slot = seq_slot;

        const int HC_H = static_cast<int>(q4.cfg.hc_count * q4.model_cfg.hidden_size);
        const int NV = static_cast<int>(q4.cfg.linear_num_value_heads);
        const int NK = static_cast<int>(q4.cfg.linear_num_key_heads);
        const bool sparse = q4.qsa_active && end_ctx > static_cast<uint64_t>(q4.qsa_sparse_threshold);

        // Ensure all shared buffers exist and sync graph generation before capture/launch.
        mtp.wait_staging();
        mtp.ensure_carry_capacity(q4.pool_capacity, HC_H, st.stream);
        draft_head.ensure_capacity(q4.pool_capacity, st.stream);
        q4.ensure_scratchpads(st, K, K, 1, static_cast<size_t>(st.graph_max_blocks));
        if (q4.mtp_target_hidden.ensure(static_cast<size_t>(K) * HC_H * sizeof(fp16))) {
            q4.invalidate_decode();
        }
        mtp.ensure_scratchpads(st, q4, K, K, 1, static_cast<size_t>(st.graph_max_blocks));
        bool mtp_moved = false;
        mtp_moved |= mtp.out_hidden[0].ensure(static_cast<size_t>(HC_H) * sizeof(fp16));
        mtp_moved |= mtp.out_hidden[1].ensure(static_cast<size_t>(HC_H) * sizeof(fp16));
        mtp_moved |= mtp.d_draft_tokens.ensure(MAX_ROUND_DRAFTS * sizeof(uint32_t));
        if (mtp_moved) ++mtp.buf_gen;

        if (captured_q4_gen != q4.graph_gen || captured_mtp_gen != mtp.buf_gen ||
            captured_head_gen != draft_head.buf_gen) {
            invalidate_graphs();
            refresh_gdn_ptrs(q4, st.stream);
            captured_q4_gen = q4.graph_gen;
            captured_mtp_gen = mtp.buf_gen;
            captured_head_gen = draft_head.buf_gen;
        }

        auto slot_for = [&](uint32_t pos) -> int32_t {
            return blocks[pos / st.block_size] * static_cast<int32_t>(st.block_size) +
                   static_cast<int32_t>(pos % st.block_size);
        };

        // Populate pinned round metadata and block table.
        auto* pod = h_meta.as<RoundMetaPod>();
        std::memset(pod, 0, sizeof(RoundMetaPod));
        for (uint32_t k = 0; k < drafts; ++k) {
            pod->draft_sampling[k] = {0ULL, 0ULL, 0.0f, 1.0f, 0U, 0U};
            pod->draft_tokens[k] = (k == 0) ? anchor : static_cast<uint32_t>(~static_cast<int32_t>(0));
            pod->draft_positions[k] = position + k;
            pod->draft_slots[k] = slot_for(position + k);
            pod->draft_contexts[k] = position + 1 + k;
        }
        pod->draft_starts[0] = 0;
        pod->draft_starts[1] = 1;
        pod->draft_indices[0] = 0;

        for (uint32_t i = 0; i < K; ++i) {
            pod->verify_sampling[i] = {0ULL, 0ULL, 0.0f, 1.0f, 0U, 0U};
            pod->verify_tokens[i] = (i == 0) ? anchor : static_cast<uint32_t>(~static_cast<int32_t>(i - 1));
            pod->verify_positions[i] = position + i;
            pod->verify_slots[i] = slot_for(position + i);
            pod->verify_indices[i] = i;
        }
        pod->verify_contexts[0] = static_cast<uint32_t>(end_ctx);
        pod->verify_starts[0] = 0;
        pod->verify_starts[1] = K;

        for (uint32_t i = 0; i < drafts; ++i) {
            pod->refill_tokens[i] = static_cast<uint32_t>(~static_cast<int32_t>(i));
            pod->refill_positions[i] = position + 1 + i;
            pod->refill_slots[i] = slot_for(position + 1 + i);
        }
        pod->refill_contexts[0] = static_cast<uint32_t>(end_ctx);
        pod->refill_starts[0] = 0;
        pod->refill_starts[1] = drafts;

        pod->draft_hidden_src[0] = -(seq_slot + 2);
        pod->seq_slot[0] = seq_slot;
        pod->seq_reset[0] = 0;
        std::memcpy(h_block_table.ptr, blocks, static_cast<size_t>(needed_blocks) * sizeof(int32_t));
        check_cuda(cudaMemcpyAsync(d_meta.ptr, h_meta.ptr, sizeof(RoundMetaPod),
                                   cudaMemcpyHostToDevice, st.stream), "upload round meta");
        check_cuda(cudaMemcpyAsync(d_block_table.ptr, h_block_table.ptr,
                                   static_cast<size_t>(needed_blocks) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, st.stream), "upload round block_table");

        auto* d_pod = d_meta.as<RoundMetaPod>();
        int32_t* d_bt = d_block_table.as<int32_t>();
        const int w_idx = static_cast<int>(drafts - 1);

        // 1. Try history lookup before running the autoregressive MTP draft graph.
        // Round 0 for a sequence uses exact full-vocab head; subsequent rounds use dynamic block subset.
        const bool use_dyn_head = draft_head.enabled &&
            static_cast<size_t>(seq_slot) < draft_head.seq_ready.size() &&
            draft_head.seq_ready[seq_slot] != 0;
        GraphEntry& dgraph = use_dyn_head
            ? draft_graphs_dyn[w_idx][sparse ? 1 : 0]
            : draft_graphs_exact[w_idx][sparse ? 1 : 0];
        if (!dgraph.exec) {
            warm_cublas_plans(st, q4, static_cast<int>(drafts));
            DraftHeadView head_view = use_dyn_head ? draft_head.make_view(d_pod->seq_slot) : DraftHeadView{};
            const DraftHeadView* head_ptr = use_dyn_head ? &head_view : nullptr;
            auto record_mtp_draft = [&] {
                for (uint32_t k = 0; k < drafts; ++k) {
                    StepMetadata dm = make_draft_meta(d_pod, d_bt, k);
                    const uint32_t* prev_toks = (k == 0)
                        ? nullptr
                        : (mtp.d_draft_tokens.as<uint32_t>() + (k - 1));
                    const int32_t* hsrc_dev = (k == 0) ? d_pod->draft_hidden_src : nullptr;
                    const fp16* direct_in = (k == 0) ? nullptr : mtp.out_hidden[(k - 1) & 1].as<fp16>();
                    fp16* next_out = (k + 1 < drafts) ? mtp.out_hidden[k & 1].as<fp16>() : nullptr;
                    uint32_t* step_out = mtp.d_draft_tokens.as<uint32_t>() + k;
                    mtp.run_layer_forward_explicit(
                        st, q4, dm, d_pod->seq_slot, 1, 1, st.graph_max_blocks, sparse, 1,
                        prev_toks, hsrc_dev, direct_in, next_out, 1, step_out, head_ptr);
                }
            };
#if CUDART_VERSION >= 12080
            if (ngram_size > 0) {
                GraphEntry entry;
                auto branch = speculative::capture_branch(st.stream, entry.graph, 2, [&](cudaGraphConditionalHandle handle) {
                    qwen4_ngram::propose_kernel<<<1, 512, 0, st.stream>>>(
                        handle, d_history.as<uint32_t>(), d_bt, d_pod->verify_slots, d_pod->verify_tokens,
                        d_pod->verify_positions, mtp.d_draft_tokens.as<uint32_t>(),
                        static_cast<int>(st.block_size), static_cast<int>(drafts), ngram_size, ngram_window);
                    check_cuda(cudaGetLastError(), "qwen4_ngram::propose_kernel");
                });
                // Arm 0: n-gram miss -> standard autoregressive MTP drafting.
                speculative::capture(st.stream, branch.arms[0], record_mtp_draft);
                // Arm 1: n-gram hit -> proposals already populated; populate MTP anchor KV only.
                speculative::capture(st.stream, branch.arms[1], [&] {
                    StepMetadata dm0 = make_draft_meta(d_pod, d_bt, 0);
                    mtp.run_layer_forward_explicit(
                        st, q4, dm0, d_pod->seq_slot, 1, 1, st.graph_max_blocks, false, 1,
                        nullptr, d_pod->draft_hidden_src, nullptr, nullptr, 0, nullptr);
                });
                check_cuda(cudaGraphInstantiate(&entry.exec, entry.graph, nullptr, nullptr, 0),
                           "instantiate mtp round draft graph");
                dgraph = std::move(entry);
            } else
#endif
            {
                dgraph = GraphEntry::capture(st.stream, record_mtp_draft);
            }
        }
        check_cuda(cudaGraphLaunch(dgraph.exec, st.stream), "launch mtp round draft graph");
        check_cuda(cudaEventRecord(ev_draft_done, st.stream), "record round draft done");

        // 2. Async PLE host gather on ple_stream (overlapped with target layer 0).
        if (q4.has_ple) {
            const size_t ple_bytes = static_cast<size_t>(K) * q4.ngram.num_heads * q4.ngram.row_words * sizeof(uint16_t);
            ple_work.ngram = &q4.ngram;
            ple_work.ple_hists = &q4.ple_hist_pool;
            ple_work.h_drafts = h_drafts.as<uint32_t>();
            ple_work.dst_packed = h_ple_packed.as<uint16_t>();
            ple_work.dst_bytes = ple_bytes;
            ple_work.seq_slot = seq_slot;
            ple_work.anchor = anchor;
            ple_work.drafts = drafts;
            ple_work.failed = false;

            check_cuda(cudaStreamWaitEvent(q4.ple_stream, ev_draft_done, 0), "ple wait round draft");
            check_cuda(cudaMemcpyAsync(h_drafts.ptr, mtp.d_draft_tokens.ptr,
                                       static_cast<size_t>(drafts) * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, q4.ple_stream), "download round drafts for ple");
            check_cuda(cudaLaunchHostFunc(q4.ple_stream, ple_round_gather_cb, &ple_work), "launch round ple gather");
            check_cuda(cudaMemcpyAsync(d_ple_packed.ptr, h_ple_packed.ptr, ple_bytes,
                                       cudaMemcpyHostToDevice, q4.ple_stream), "upload round ple packed");
            check_cuda(cudaEventRecord(ev_ple_ready, q4.ple_stream), "record round ple ready");
        }

        // 3. Capture/launch target verify + greedy accept + GDN/conv/PLE commit + MTP KV refill + carry update.
        GraphEntry& vgraph = verify_graphs[w_idx][sparse ? 1 : 0];
        if (!vgraph.exec) {
            warm_cublas_plans(st, q4, static_cast<int>(drafts));
            qwen4::VerifyCapture vc;
            vc.max_k = static_cast<int>(MAX_ROUND_VERIFY);
            vc.draft_tokens = mtp.d_draft_tokens.as<uint32_t>();
            vc.ple_packed = q4.has_ple ? d_ple_packed.as<uint16_t>() : nullptr;
            vc.ple_ready_event = ev_ple_ready;
            vc.seq_slots = d_pod->seq_slot;
            vc.seq_resets = d_pod->seq_reset;
            vc.saved_gdn_qkv_raw = saved_gdn_qkv_raw.as<fp16>();
            vc.saved_gdn_qkv_conv = saved_gdn_qkv_conv.as<fp16>();
            vc.saved_gdn_beta = saved_gdn_beta.as<float>();
            vc.saved_gdn_g = saved_gdn_g.as<float>();
            vc.meta = make_verify_meta(d_pod, d_bt);

            StepMetadata rm = make_refill_meta(d_pod, d_bt);
            const int gdn_conv_state_len = static_cast<int>(q4.cfg.linear_conv_kernel_dim - 1);

            vgraph = GraphEntry::capture(st.stream, [&] {
                // Target verification forward (K tokens, does not mutate GDN/conv/PLE states in place).
                q4.launch(st, 0, static_cast<int>(K), 1, st.graph_max_blocks, static_cast<int>(K),
                          sparse, K, true, &vc);

                draft_head.launch_verify(st.logits_buf.template as<fp16>(), vc.meta.sampling,
                                         st.out_tokens_dev.template as<uint32_t>(), K, st.stream);

                // GPU greedy acceptance & confirmed token extraction.
                mtp_verify_accept_kernel<<<1, 1, 0, st.stream>>>(
                    st.out_tokens_dev.template as<uint32_t>(),
                    mtp.d_draft_tokens.as<uint32_t>(),
                    d_result.as<uint32_t>(),
                    d_carry_src.as<int32_t>(),
                    static_cast<int>(drafts));
                check_cuda(cudaGetLastError(), "mtp_verify_accept_kernel");

                draft_head.launch_update_from_verify(d_result.as<uint32_t>(), d_pod->seq_slot, K, st.stream);
#if CUDART_VERSION >= 12080
                if (ngram_size > 0) {
                    qwen4_ngram::commit_kernel<<<1, 1, 0, st.stream>>>(
                        d_history.as<uint32_t>(), d_pod->verify_slots, d_result.as<uint32_t>());
                    check_cuda(cudaGetLastError(), "qwen4_ngram::commit_kernel");
                }
#endif

                // Commit exact A-step GDN recurrent & conv states across all GDN layers.
                if (q4.num_gdn_layers > 0) {
                    gdn_commit_replay_d128_kernel<<<dim3(4, NV, q4.num_gdn_layers), dim3(32, 4), 0, st.stream>>>(
                        saved_gdn_qkv_conv.as<fp16>(), saved_gdn_beta.as<float>(), saved_gdn_g.as<float>(),
                        d_gdn_rec_ptrs.as<float* const>(), d_pod->seq_slot, d_result.as<uint32_t>(),
                        static_cast<int>(MAX_ROUND_VERIFY), NK, NV);
                    check_cuda(cudaGetLastError(), "gdn_commit_replay_d128_kernel");

                    gdn_conv_commit_kernel<<<dim3(q4.num_gdn_layers, (q4.fdim_qkv + 255) / 256), 256, 0, st.stream>>>(
                        saved_gdn_qkv_raw.as<fp16>(), d_gdn_conv_ptrs.as<fp16* const>(),
                        d_pod->seq_slot, d_result.as<uint32_t>(),
                        static_cast<int>(MAX_ROUND_VERIFY), q4.fdim_qkv, gdn_conv_state_len);
                    check_cuda(cudaGetLastError(), "gdn_conv_commit_kernel");
                }

                // Commit exact A-step PLE dilated conv state.
                if (q4.has_ple) {
                    ple_conv_commit_kernel<<<(HC_H + 255) / 256, 256, 0, st.stream>>>(
                        q4.ple_normed_conv.as<fp16>(), q4.ple_conv_state.as<fp16>(),
                        d_pod->seq_slot, d_result.as<uint32_t>(), HC_H, q4.ple_conv_state_len);
                    check_cuda(cudaGetLastError(), "ple_conv_commit_kernel");
                }

                // KV-only MTP refill for positions [L+1 .. L+W] using target hidden states [0 .. W-1].
                // Causal slots beyond L+A are logically discarded and overwritten on subsequent steps.
                mtp.run_layer_forward_explicit(
                    st, q4, rm, d_pod->seq_slot, static_cast<int>(drafts), 1, st.graph_max_blocks, false, drafts,
                    mtp.d_draft_tokens.as<uint32_t>(), nullptr, q4.mtp_target_hidden.as<fp16>(),
                    nullptr, 0, nullptr);

                // Update carry_hidden[seq_slot] from target_hidden[A - 1].
                mtp_copy_carry_kernel<<<1, 256, 0, st.stream>>>(
                    q4.mtp_target_hidden.as<fp16>(), d_carry_src.as<int32_t>(),
                    d_pod->seq_slot, mtp.carry_hidden.as<fp16>(), HC_H);
                check_cuda(cudaGetLastError(), "mtp_copy_carry_kernel(round)");
            });
        }
        check_cuda(cudaGraphLaunch(vgraph.exec, st.stream), "launch mtp round verify graph");
        if (draft_head.enabled && static_cast<size_t>(seq_slot) < draft_head.seq_ready.size()) {
            draft_head.seq_ready[seq_slot] = 1;
        }

        q4.mtp_target_hidden_rows = static_cast<int>(K);
        st.last_count = K;

        check_cuda(cudaEventRecord(ev_computed, st.stream), "record round computed");
        check_cuda(cudaStreamWaitEvent(st.copy_stream, ev_computed, 0), "copy_stream wait round");
        check_cuda(cudaMemcpyAsync(h_result.ptr, d_result.ptr,
                                   static_cast<size_t>(K + 1) * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, st.copy_stream), "download round result");
        check_cuda(cudaEventRecord(ev_copied, st.copy_stream), "record round copied");

        active_slot_id = next_slot_id;
        next_slot_id ^= 1U;
        pending = true;
        pending_seq_id = seq_id;
        pending_seq_slot = seq_slot;
        pending_drafts = drafts;
        pending_anchor = anchor;
        pending_position = position;
        return active_slot_id;
    }

    void collect_round(
        qwen4::Engine& q4,
        Engine& mtp,
        uint32_t slot,
        uint32_t* tokens,
        size_t tokens_len,
        uint32_t* count
    ) {
        if (!pending || slot != active_slot_id) {
            throw std::runtime_error("invalid or idle MTP round slot");
        }
        const uint32_t W = pending_drafts;
        const uint32_t max_out = W + 1;
        const uint64_t seq_id = pending_seq_id;
        const int seq_slot = pending_seq_slot;
        const uint32_t anchor = pending_anchor;
        const uint32_t start_pos = pending_position;

        // Release ticket slot before waiting so any validation/CUDA error cannot wedge the engine.
        pending = false;
        if (cudaEventSynchronize(ev_copied) != cudaSuccess) {
            mtp.invalidate_seq(seq_slot);
            invalidate_seq(seq_slot);
            mtp.poisoned = true;
            throw std::runtime_error("collect mtp round CUDA sync failed");
        }

        if (q4.has_ple && ple_work.failed) {
            mtp.invalidate_seq(seq_slot);
            invalidate_seq(seq_slot);
            throw std::runtime_error("PLE n-gram host gather failed during MTP round");
        }

        const uint32_t* res = h_result.as<uint32_t>();
        const uint32_t A = res[0];
        if (A == 0 || A > max_out) {
            mtp.invalidate_seq(seq_slot);
            invalidate_seq(seq_slot);
            throw std::runtime_error("MTP round returned invalid accept count");
        }
        const uint32_t* out_toks = res + 1;

        // Commit host n-gram history in-place (no heap allocation) and update committed length.
        if (q4.find_seq_slot(seq_id) == seq_slot) {
            if (q4.has_ple) {
                auto& hist = q4.ple_hist_pool[seq_slot];
                const size_t ctx = hist.size();
                if (ctx > 0) {
                    for (uint32_t step = 0; step < A; ++step) {
                        const int64_t tok = (step == 0) ? static_cast<int64_t>(anchor)
                                                        : static_cast<int64_t>(out_toks[step - 1]);
                        for (size_t i = 0; i + 1 < ctx; ++i) hist[i] = hist[i + 1];
                        hist[ctx - 1] = tok;
                    }
                }
            }
            if (static_cast<size_t>(seq_slot) < seq_committed_len.size()) {
                seq_committed_len[seq_slot] = start_pos + A;
            }
        }

        if (!tokens || !count || tokens_len < max_out) {
            throw std::runtime_error("collect_mtp_round output buffer null or smaller than drafts + 1");
        }
        std::memcpy(tokens, out_toks, static_cast<size_t>(A) * sizeof(uint32_t));
        *count = A;
    }
};

} // namespace qwen4_mtp
