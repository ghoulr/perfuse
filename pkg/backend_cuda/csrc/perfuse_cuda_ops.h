#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Native CUDA X-ASR 1920 ms transcription or 160 ms streaming. Submit mono PCM16LE at 16 kHz.
// Poll returns 1 (pending), 0 (done, UTF-8 byte count in *written), or < 0 (error).
// Cancel any abandoned or failed submission before reuse.
int32_t perfuse_cuda_xasr_load_cuda(const uint8_t* path, size_t len, uint64_t* out);
void perfuse_cuda_xasr_destroy_cuda(uint64_t model);
int32_t perfuse_cuda_xasr_submit(uint64_t model, const uint8_t* pcm, size_t bytes);
// Streaming slots 0..7 are independent peers. Slot 8 is reserved for final transcription.
// Each chunk has 9520 bytes initially and 9760 thereafter, with a 5120-byte stride.
int32_t perfuse_cuda_xasr_chunk(uint64_t model, const uint8_t* pcm, size_t bytes, uint64_t slot, uint32_t first);
int32_t perfuse_cuda_xasr_poll(uint64_t model, uint8_t* text, size_t capacity, int32_t* written);
int32_t perfuse_cuda_xasr_cancel(uint64_t model);

// Single-owner Cohere Transcribe 2.0 engine. Upload GGUF tensors, then finalize once.
int32_t perfuse_cuda_asr_create(uint64_t* out);
int32_t perfuse_cuda_asr_load(uint64_t handle, const uint8_t* name, size_t len, uint32_t type,
                              const uint64_t* dims, size_t rank, const uint8_t* data, size_t bytes);
int32_t perfuse_cuda_asr_finalize(uint64_t handle, const uint32_t* prompt, size_t len, uint32_t eos);
// Submit mono PCM16LE at 16 kHz. Poll until 0 (done), 1 (pending), or -1 (error).
// Capacity must hold 506 generated tokens. Cancel any abandoned or failed submission before reuse.
int32_t perfuse_cuda_asr_submit(uint64_t handle, const uint8_t* audio, size_t bytes);
// Override the default prompt for one clip, without changing the next submission.
int32_t perfuse_cuda_asr_submit_prompt(uint64_t handle, const uint8_t* audio, size_t bytes,
                                       const uint32_t* prompt, size_t len);
int32_t perfuse_cuda_asr_poll(uint64_t handle, uint32_t* tokens, size_t capacity, uint32_t* count);
int32_t perfuse_cuda_asr_cancel(uint64_t handle);
void perfuse_cuda_asr_destroy(uint64_t handle);

typedef struct PerfuseCudaModelConfig {
    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t max_seq_len;
    float rms_norm_eps;
    float rope_theta;
    uint8_t tie_word_embeddings;
    uint8_t int8_prefill;
    uint8_t use_fp8;
    uint8_t _pad;
} PerfuseCudaModelConfig;

typedef struct PerfuseCudaVisionConfig {
    uint32_t depth, hidden_size, intermediate_size, num_heads, num_position_embeddings;
    uint32_t patch_size, merge_size, image_token_id, deepstack[3], deepstack_count;
} PerfuseCudaVisionConfig;

typedef struct PerfuseCudaQwen4Config {
    uint64_t layer_is_full_mask;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t linear_conv_kernel_dim;
    uint32_t linear_num_key_heads;
    uint32_t linear_num_value_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_value_head_dim;
    uint32_t num_experts;
    uint32_t num_experts_per_tok;
    uint32_t moe_intermediate_size;
    uint32_t shared_expert_intermediate_size;
    uint32_t rotary_dim;
    uint32_t indexer_n_heads;
    uint32_t indexer_kv_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_budget;
    uint32_t indexer_compress_ratio;
    int32_t ple_layer_idx;
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ngram_size;
    uint32_t heads_per_ngram;
    uint32_t ple_eos_token_id;
    uint8_t output_gate_sigmoid;
    uint8_t mrope_t, mrope_h, mrope_w;
} PerfuseCudaQwen4Config;

#define PERFUSE_CUDA_DFLASH2_MAX_TARGET_LAYERS 8u

typedef struct PerfuseCudaDFlash2Config {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;
    uint32_t vocab_size;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t block_size;
    uint32_t mask_token_id;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t num_target_layers;
    uint8_t use_block_verification;
    uint8_t _pad0;
    uint8_t _pad1;
    uint8_t _pad2;
    float rope_theta;
    float rms_norm_eps;
    float output_multiplier;
    float final_logit_softcapping;
    uint32_t target_layer_ids[PERFUSE_CUDA_DFLASH2_MAX_TARGET_LAYERS];
} PerfuseCudaDFlash2Config;

typedef struct PerfuseCudaVisionSlice {
    uint64_t id;
    uint32_t batch_offset, image_offset, count, _pad;
} PerfuseCudaVisionSlice;

typedef struct PerfuseCudaSamplingParams {
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t seed;
    float presence_penalty;
    float frequency_penalty;
    float repetition_penalty;
} PerfuseCudaSamplingParams;

uint64_t perfuse_cuda_last_error(uint8_t* out_buf, size_t out_cap);

int32_t perfuse_cuda_create(const PerfuseCudaModelConfig* cfg, uint64_t* out_handle);

#define PERFUSE_CUDA_KV_CACHE_FP16 0u
#define PERFUSE_CUDA_KV_CACHE_INT4 1u

int32_t perfuse_cuda_configure_draft(uint64_t handle, uint32_t vocab_size);
int32_t perfuse_cuda_configure_exl3(uint64_t handle);
int32_t perfuse_cuda_configure_qwen4(uint64_t handle, const PerfuseCudaQwen4Config* config,
                                     const uint8_t* model_dir_ptr, size_t model_dir_len);
int32_t perfuse_cuda_configure_fitq(uint64_t handle);
int32_t perfuse_cuda_fitq_matrix(uint64_t handle, const uint8_t* name, size_t name_len,
                                 const uint8_t* sign, size_t sign_len,
                                 uint32_t inputs, uint32_t outputs, uint32_t words,
                                 uint32_t rot_in, uint32_t rot_out, float unit);
int32_t perfuse_cuda_fitq_table(uint64_t handle, const uint8_t* path, size_t path_len);
/* Pass empty slices first. Returns 1 (state unchanged) when per-expert
 * trellis sizes and cold-to-hot order are needed, 0 on success, -1 on error. */
int32_t perfuse_cuda_plan_qwen4_offload(
    uint64_t handle, uint32_t offload_mib, uint32_t max_batched_tokens,
    const uint64_t* expert_bytes_ptr, size_t expert_bytes_len,
    const uint32_t* expert_order_ptr, size_t expert_order_len);
/* Offloads only model.embed_tokens.weight into mapped pinned host memory
 * (exact vocab_size * hidden_size * 2 bytes, without touching vision or experts). */
int32_t perfuse_cuda_plan_qwen4_embed_offload(uint64_t handle);
/* Returns 1 if finalized Qwen4 model has staged offloaded experts eligible for
 * layer-grouped macro-chunk prefill (and no incompatible speculative drafter), 0 otherwise. */
int32_t perfuse_cuda_supports_grouped_prefill(uint64_t handle);
int32_t perfuse_cuda_configure_qwen4_mtp(uint64_t handle);
int32_t perfuse_cuda_configure_qwen4_mtp_rounds(uint64_t handle);
/* UINT32_MAX selects automatic n-gram size or draft vocab blocks. Zero disables
 * that optimization. The window bounds the distance between matching suffixes. */
#define PERFUSE_CUDA_MTP_MAX_SUFFIX 128u
int32_t perfuse_cuda_configure_qwen4_mtp_options(uint64_t handle, uint32_t ngram_size,
                                               uint32_t ngram_window, uint32_t vocab_blocks);
int32_t perfuse_cuda_configure_qwen4_mtp_policy(uint64_t handle, uint32_t ngram_size,
                                              uint32_t ngram_window, uint32_t vocab_blocks,
                                              uint32_t wide_suffix);
int32_t perfuse_cuda_configure_dflash2(uint64_t handle, const PerfuseCudaDFlash2Config* config,
                                       uint32_t ngram_size, uint32_t ngram_window,
                                       uint32_t wide_suffix);
int32_t perfuse_cuda_load_dflash2_weight(
    uint64_t handle,
    const uint8_t* name_ptr,
    size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr,
    size_t shape_len,
    const uint8_t* data_ptr,
    size_t data_len
);
int32_t perfuse_cuda_configure_kv_cache_dtype(uint64_t handle, uint32_t kv_cache_dtype);
/* Optional GPU hot-block budget for Qwen4 INT4 tiered KV cache.
 * 0 = auto (non-tiered up to 16,384 blocks; auto-tiered with 4,096 GPU hot blocks above 16,384).
 * Explicit N > 0 requires Qwen4 INT4 KV and 1024 <= N <= num_kv_blocks. */
int32_t perfuse_cuda_configure_gpu_kv_blocks(uint64_t handle, uint32_t gpu_kv_blocks);
int32_t perfuse_cuda_configure_eos_tokens(uint64_t handle, const uint32_t* eos_ids_ptr, size_t eos_ids_len);
int32_t perfuse_cuda_configure_vision(uint64_t handle, const PerfuseCudaVisionConfig* config);
int32_t perfuse_cuda_supports_images(uint64_t handle);
uint64_t perfuse_cuda_vision_workspace_growth(uint64_t handle, uint32_t tokens);
/* One in-flight encode per model. Check capacity before submitting. The input
 * is copied before return. Poll ready (0 pending, 1 complete, -1 error) or
 * consume directly in a forward pass. Releasing a pending lease never waits. */
int32_t perfuse_cuda_can_encode_image(uint64_t handle);
int32_t perfuse_cuda_encode_image(uint64_t handle, const uint8_t* data, size_t len,
                                  uint32_t rows, uint32_t cols, uint64_t* out_id);
int32_t perfuse_cuda_image_ready(uint64_t handle, uint64_t id);
void perfuse_cuda_release_image(uint64_t handle, uint64_t id);

int32_t perfuse_cuda_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr,
    size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr,
    size_t shape_len,
    const uint8_t* data_ptr,
    size_t data_len
);

int32_t perfuse_cuda_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size);
int32_t perfuse_cuda_is_healthy(uint64_t handle);

// Device-wide memory and finalized weight placement, in bytes.
typedef struct PerfuseCudaMemoryInfo {
    uint64_t free_bytes, total_bytes;
    uint64_t embed_bytes, vision_bytes, staging_bytes, expert_bytes;
    uint64_t vision_layers, experts;
} PerfuseCudaMemoryInfo;
int32_t perfuse_cuda_memory_info(uint64_t handle, PerfuseCudaMemoryInfo* out);

// Working-pool concurrency state and live device VRAM headroom for elastic scheduling.
// telemetry_state: 0 = unsupported/mock, 1 = valid VRAM telemetry, 2 = telemetry query error.
typedef struct PerfuseCudaWorkingPoolInfo {
    uint32_t active_slots;
    uint32_t pool_capacity;
    uint32_t max_graph_batch;
    uint32_t telemetry_state;
    uint64_t slot_bytes;
    uint64_t grow_overhead_bytes;
    uint64_t free_vram_bytes;
    uint64_t total_vram_bytes;
    // Upper bound on old storage per slot while replacing one sub-pool.
    uint64_t grow_overlap_bytes;
} PerfuseCudaWorkingPoolInfo;
int32_t perfuse_cuda_working_pool_budget(uint64_t handle, PerfuseCudaWorkingPoolInfo* out);
int32_t perfuse_cuda_trim_working_pool(uint64_t handle, uint32_t keep_slots, uint64_t* out_freed_bytes);

int32_t perfuse_cuda_submit_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    const int32_t* prev_sample_slots_ptr,
    size_t prev_sample_slots_len,
    const uint32_t* positions_ptr,
    size_t positions_len,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const uint32_t* query_starts_ptr,
    size_t query_starts_len,
    const uint32_t* context_lens_ptr,
    size_t context_lens_len,
    const uint64_t* seq_ids_ptr,
    size_t seq_ids_len,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr,
    size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr,
    size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr,
    size_t sampling_len,
    const PerfuseCudaVisionSlice* vision_ptr,
    size_t vision_len,
    uint32_t* out_slot
);

int32_t perfuse_cuda_submit_batch(
    uint64_t handle,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    const int32_t* prev_sample_slots_ptr,
    size_t prev_sample_slots_len,
    const uint32_t* positions_ptr,
    size_t positions_len,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const uint32_t* query_starts_ptr,
    size_t query_starts_len,
    const uint32_t* context_lens_ptr,
    size_t context_lens_len,
    const uint64_t* seq_ids_ptr,
    size_t seq_ids_len,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr,
    size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr,
    size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr,
    size_t sampling_len,
    const PerfuseCudaVisionSlice* vision_ptr,
    size_t vision_len,
    const uint32_t* vocab_masks_ptr,
    size_t vocab_masks_len,
    uint32_t vocab_mask_words,
    const int32_t* mask_seq_offsets_ptr,
    size_t mask_seq_offsets_len,
    uint32_t has_prefill,
    uint32_t* out_slot
);

int32_t perfuse_cuda_collect_step(
    uint64_t handle,
    uint32_t slot,
    uint32_t* out_tokens_ptr,
    size_t out_tokens_len
);

uint64_t perfuse_cuda_last_step_gpu_us(uint64_t handle);

int32_t perfuse_cuda_execute_step(
    uint64_t handle,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    const uint32_t* positions_ptr,
    size_t positions_len,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const uint32_t* query_starts_ptr,
    size_t query_starts_len,
    const uint32_t* context_lens_ptr,
    size_t context_lens_len,
    const uint64_t* seq_ids_ptr,
    size_t seq_ids_len,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr,
    size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr,
    size_t sample_seq_ids_len,
    const PerfuseCudaSamplingParams* sampling_ptr,
    size_t sampling_len,
    uint32_t* out_tokens_ptr,
    size_t out_tokens_len
);

/*
 * Model-Agnostic Adaptive Layer-Grouped Prefill fast path for ultra-long single-sequence
 * pure-text tiered-KV prefill (eliminating PCIe cold KV readbacks when context exceeds
 * single-layer GPU hot KV capacity).
 *
 * Returns:
 *   0  on success (sampled token written to *out_sampled_token; all KV/QSA/GDN/PLE/penalty/
 *      speculative history states updated identically to standard chunked prefill),
 *   1  if not eligible (caller cleanly falls back to standard chunked prefill with zero
 *      mutated backend state),
 *  -1  on fatal validation or CUDA error (message available via perfuse_cuda_last_error).
 */
int32_t perfuse_cuda_try_grouped_prefill(
    uint64_t handle,
    uint64_t seq_id,
    uint8_t seq_reset,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    uint32_t start_pos,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const int32_t* block_table_ptr,
    size_t block_table_len,
    uint32_t chunk_size,
    uint8_t do_sample,
    const PerfuseCudaSamplingParams* sampling_params,
    uint32_t* out_sampled_token
);

void perfuse_cuda_release_seq(uint64_t handle, uint64_t seq_id);

/*
 * Qwen4 single-layer MTP draft API (opt-in via perfuse_cuda_configure_qwen4_mtp).
 *
 * Sync / refill contract:
 *   - seq_ids must already be active in the target model (created by submit_step).
 *   - hidden_indices[i]: -2 = zero hidden (pos 0), -1 = sequence carry_hidden,
 *     >= 0 = global row index into the latest trunk forward's exported pre-collapse hidden states.
 *   - next_carry_indices[s]: < 0 = keep unchanged, >= 0 = trunk row to store as carry_hidden.
 *   - Rollback after target batch verification accepting A tokens (1 <= A <= W + 1) for
 *     sequence s starting at row base = target_query_starts[s]:
 *     rejected draft KV slots need no GPU rewind (reset context_len to L + A);
 *     pass T = A - 1 accepted draft tokens with hidden_indices [base .. base + A - 2] and
 *     next_carry_indices[s] = base + A - 1 (or T = 0 when A == 1 to update carry only).
 *   - Lifetime: exported trunk hidden states and out_tokens_dev (referenced by
 *     initial_prev_slots) belong to the most recently submitted target step only;
 *     issue mtp_sync / mtp_draft before submitting the next target step.
 */
int32_t perfuse_cuda_qwen4_mtp_sync(
    uint64_t handle,
    const uint32_t* token_ids_ptr,
    size_t token_ids_len,
    const int32_t* hidden_indices_ptr,
    size_t hidden_indices_len,
    const uint32_t* positions_ptr,
    size_t positions_len,
    const int32_t* slot_mapping_ptr,
    size_t slot_mapping_len,
    const uint32_t* query_starts_ptr,
    size_t query_starts_len,
    const uint32_t* context_lens_ptr,
    size_t context_lens_len,
    const uint64_t* seq_ids_ptr,
    size_t seq_ids_len,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const int32_t* next_carry_indices_ptr,
    size_t next_carry_indices_len
);

/*
 * Runs num_steps autoregressive single-layer MTP draft steps per sequence.
 * Step 0 consumes initial_tokens (or trunk out_tokens_dev when initial_prev_slots[s] >= 0)
 * paired with each sequence's carry_hidden; subsequent steps relay token and hidden on GPU.
 * If draft_slot_mapping_ptr is null (len == 0), slots are derived from block_tables.
 * If out_draft_tokens_ptr is non-null, writes [num_seqs, num_steps] in seq-major order.
 */
int32_t perfuse_cuda_qwen4_mtp_draft(
    uint64_t handle,
    uint32_t num_steps,
    const uint32_t* initial_tokens_ptr,
    size_t initial_tokens_len,
    const int32_t* initial_prev_slots_ptr,
    size_t initial_prev_slots_len,
    const uint32_t* initial_positions_ptr,
    size_t initial_positions_len,
    const uint32_t* initial_context_lens_ptr,
    size_t initial_context_lens_len,
    const uint64_t* seq_ids_ptr,
    size_t seq_ids_len,
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const int32_t* draft_slot_mapping_ptr,
    size_t draft_slot_mapping_len,
    uint32_t* out_draft_tokens_ptr,
    size_t out_draft_tokens_len
);

/*
 * Solo greedy Qwen4 MTP speculative rounds API (opt-in via perfuse_cuda_configure_qwen4_mtp_rounds).
 *
 * In rounds mode:
 *   - Regular submit_step calls must provide explicit token_ids (prev_sample_slots empty or all -1)
 *     with at most one ticket in flight. CUDA primes MTP KV and carry state for text sequences.
 *     Sequences containing images use regular steps and cannot submit speculative rounds.
 *   - submit_mtp_round drafts `drafts` (1..7) tokens from (anchor, position), verifies [anchor, d_0..d_{W-1}]
 *     with the target model, rolls back/commits GDN, conv, PLE, QSA, and MTP state to position + A,
 *     and returns a single ticket slot.
 *   - collect_mtp_round waits for the round, writes the A confirmed target-verified tokens (1..drafts+1)
 *     into `tokens` (tokens_len >= drafts + 1), and sets *count = A.
 *   - With wide suffixes enabled, collect_mtp_round_info also sets *suffix_ready. When nonzero,
 *     the next round for this sequence may submit 31 drafts at the new position using the
 *     final returned token as its anchor. An ordinary step invalidates that match.
 */
int32_t perfuse_cuda_submit_mtp_round(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t anchor,
    uint32_t position,
    const int32_t* blocks,
    size_t blocks_len,
    uint32_t drafts,
    uint32_t* slot
);

int32_t perfuse_cuda_collect_mtp_round(
    uint64_t handle,
    uint32_t slot,
    uint32_t* tokens,
    size_t tokens_len,
    uint32_t* count
);

int32_t perfuse_cuda_collect_mtp_round_info(
    uint64_t handle,
    uint32_t slot,
    uint32_t* tokens,
    size_t tokens_len,
    uint32_t* count,
    uint32_t* suffix_ready
);

/*
 * Multi-layer target hidden state export hook (e.g. for DFlash2 parallel block drafters).
 * Bit i of layer_mask exports post-layer-i pre-collapse stream states [T, HC * H] fp16.
 * When layer_mask == 0 (default), incurs zero extra VRAM and zero extra kernel launches.
 */
int32_t perfuse_cuda_configure_qwen4_hidden_export(uint64_t handle, uint64_t layer_mask);
int32_t perfuse_cuda_qwen4_copy_exported_hidden(
    uint64_t handle,
    uint32_t layer_idx,
    uint16_t* dst,
    size_t dst_elems,
    uint32_t* out_rows
);

/*
 * General speculative decoding round API (B >= 1 sequences, greedy T <= 0 and GPU-resident
 * lossless rejection sampling T > 0, post-vision pure-text decode via explicit rope_position,
 * and caller-supplied parallel block proposals for DFlash2).
 *
 * When num_seqs == 1 and proposer_kind == PERFUSE_CUDA_SPEC_PROPOSER_AUTO, automatically uses
 * the pure CUDA Graph fast path.
 */
#define PERFUSE_CUDA_SPEC_PROPOSER_AUTO  0u
#define PERFUSE_CUDA_SPEC_PROPOSER_MTP   1u
#define PERFUSE_CUDA_SPEC_PROPOSER_BLOCK 2u

typedef struct PerfuseCudaSpecSeq {
    uint64_t seq_id;
    uint32_t anchor;
    uint32_t kv_position;
    uint32_t rope_position;
    uint32_t drafts;
    uint32_t proposer_kind;
    uint32_t block_offset;
    uint32_t block_count;
    uint32_t proposal_offset;
    PerfuseCudaSamplingParams sampling;
} PerfuseCudaSpecSeq;

int32_t perfuse_cuda_submit_speculative_round(
    uint64_t handle,
    const PerfuseCudaSpecSeq* seqs,
    size_t num_seqs,
    const int32_t* block_tables,
    size_t block_tables_len,
    const uint32_t* external_draft_tokens,
    size_t external_draft_tokens_len,
    uint32_t* out_slot
);

// Read back packed proposals while the target runs. Pass an empty span for unconstrained rounds.
int32_t perfuse_cuda_submit_speculative_round_masked(
    uint64_t handle,
    const PerfuseCudaSpecSeq* seqs,
    size_t num_seqs,
    const int32_t* block_tables,
    size_t block_tables_len,
    const uint32_t* external_draft_tokens,
    size_t external_draft_tokens_len,
    uint32_t* out_drafts, size_t out_drafts_len,
    uint32_t* out_slot
);

int32_t perfuse_cuda_collect_speculative_round(
    uint64_t handle,
    uint32_t slot,
    uint32_t* out_tokens,
    size_t out_tokens_len,
    uint32_t* out_counts,
    size_t out_counts_len,
    uint32_t* out_suffix_ready,
    size_t out_suffix_ready_len
);

// One packed vocabulary mask per verification row, including each sequence's bonus row.
int32_t perfuse_cuda_collect_speculative_round_masked(
    uint64_t handle,
    uint32_t slot,
    const uint32_t* masks, size_t masks_len,
    uint32_t* out_tokens,
    size_t out_tokens_len,
    uint32_t* out_counts,
    size_t out_counts_len,
    uint32_t* out_suffix_ready,
    size_t out_suffix_ready_len
);

/*
 * Single reusable Qwen4 text prefix snapshot API (for Solo single-stream text reuse).
 *
 * - save_prefix_snapshot copies the active text sequence's non-paged recurrent state
 *   (GDN rec/conv, PLE conv/history, MTP carry, prompt mask and committed length) into
 *   a lazily allocated GPU snapshot slot on the compute stream. Only save at a pure
 *   prefill boundary aligned to both KV pages and QSA pools. The caller must retain
 *   the same unchanged physical pages for the entire prefix, including MTP history.
 *   Returns 1 if saved, 0 if skipped due to tight VRAM headroom (without disturbing any
 *   existing snapshot), or -1 on validation/CUDA error.
 * - restore_prefix_snapshot allocates a recurrent slot for a new `seq_id` and restores
 *   the saved state via D2D copy on the compute stream. Requires no in-flight step or round.
 * - clear_prefix_snapshot invalidates the saved snapshot and releases its GPU buffers.
 */
int32_t perfuse_cuda_qwen4_save_prefix_snapshot(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t prefix_len,
    const uint32_t* tail_tokens_ptr,
    size_t tail_tokens_len
);

int32_t perfuse_cuda_qwen4_restore_prefix_snapshot(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t prefix_len
);

void perfuse_cuda_qwen4_clear_prefix_snapshot(uint64_t handle);

/*
 * Unified L1 (GPU) + L2 (Host Pinned) State Cache & Strata GPU-Assisted KV I/O API.
 *
 * - state_pool_configure sets the Host Pinned L2 KV token budget (lazy slab allocation)
 *   and checkpoint slot limits on GPU L1 and Host Pinned L2.
 * - checkpoint_save / restore manage multiple independent Exact-End recurrent checkpoints
 *   (any prefix_len, with or without vision/MTP, supporting PLE Bounded Replay via tail_tokens).
 * - checkpoint_offload_async / load_async perform async non-blocking D2H write-back and
 *   checksum-verified H2D reload on a dedicated low-priority IO stream.
 * - kv_offload_async / kv_load_async gather/scatter paged GPU KV + QSA + MTP planes into
 *   page-first Host Pinned slabs via SM-capped CUDA kernels with per-page 64-bit integrity checks.
 */
typedef struct PerfuseCudaStatePoolInfo {
    uint64_t kv_page_bytes_gpu;
    uint64_t kv_page_bytes_host;
    uint64_t checkpoint_bytes;
    uint32_t host_kv_capacity_pages;
    uint32_t host_kv_allocated_pages;
    uint32_t gpu_checkpoints_used;
    uint32_t host_checkpoints_used;
} PerfuseCudaStatePoolInfo;

#define PERFUSE_CUDA_CKPT_PENDING    0
#define PERFUSE_CUDA_CKPT_READY_GPU  1
#define PERFUSE_CUDA_CKPT_READY_HOST 2
#define PERFUSE_CUDA_CKPT_FAILED     3

int32_t perfuse_cuda_state_pool_configure(
    uint64_t handle,
    uint64_t host_kv_tokens,
    uint32_t max_gpu_checkpoints,
    uint32_t max_host_checkpoints
);

int32_t perfuse_cuda_state_pool_info(
    uint64_t handle,
    PerfuseCudaStatePoolInfo* out_info
);

int32_t perfuse_cuda_checkpoint_save(
    uint64_t handle,
    uint64_t seq_id,
    uint32_t prefix_len,
    const uint32_t* tail_tokens_ptr,
    size_t tail_tokens_len,
    uint64_t* out_ckpt_id
);

int32_t perfuse_cuda_checkpoint_restore(
    uint64_t handle,
    uint64_t ckpt_id,
    uint64_t seq_id,
    uint32_t prefix_len,
    const uint32_t* tail_tokens_ptr,
    size_t tail_tokens_len
);

/* Returns 1 if offloaded/queued, 0 if skipped due to Host L2 unavailability, -1 on error. */
int32_t perfuse_cuda_checkpoint_offload_async(uint64_t handle, uint64_t ckpt_id);
int32_t perfuse_cuda_checkpoint_load_async(uint64_t handle, uint64_t ckpt_id);
int32_t perfuse_cuda_checkpoint_poll(uint64_t handle, uint64_t ckpt_id);
int32_t perfuse_cuda_checkpoint_sync(uint64_t handle, uint64_t ckpt_id);
void perfuse_cuda_checkpoint_free(uint64_t handle, uint64_t ckpt_id);
/* Frees pooled GPU checkpoint buffers back to CUDA driver, keeping at most `keep_free`.
 * Returns bytes actually returned to CUDA. */
uint64_t perfuse_cuda_checkpoint_trim_gpu_pool(uint64_t handle, uint32_t keep_free);

int32_t perfuse_cuda_kv_copy_blocks(
    uint64_t handle,
    const uint32_t* src_blocks_ptr,
    size_t src_blocks_len,
    const uint32_t* dst_blocks_ptr,
    size_t dst_blocks_len
);

int32_t perfuse_cuda_kv_offload_async(
    uint64_t handle,
    const uint32_t* gpu_blocks_ptr,
    size_t gpu_blocks_len,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    uint64_t* out_gens_ptr,
    size_t out_gens_len,
    uint64_t* out_op_id
);

int32_t perfuse_cuda_kv_load_async(
    uint64_t handle,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    const uint64_t* expected_gens_ptr,
    size_t expected_gens_len,
    const uint32_t* gpu_blocks_ptr,
    size_t gpu_blocks_len,
    uint64_t* out_op_id
);

/* Returns 0 = pending, 1 = done ok, 2 = done failed/corrupt, -1 = error. */
int32_t perfuse_cuda_kv_transfer_poll(uint64_t handle, uint64_t op_id);
/* Returns 1 = verified ok, 0 = failed/corrupt, -1 = error. Consumes op_id. */
int32_t perfuse_cuda_kv_transfer_sync(uint64_t handle, uint64_t op_id);
void perfuse_cuda_kv_host_free(
    uint64_t handle,
    const uint32_t* host_slots_ptr,
    size_t host_slots_len,
    const uint64_t* expected_gens_ptr,
    size_t expected_gens_len
);

void perfuse_cuda_preempt_seq(uint64_t handle, uint64_t seq_id);
/*
 * Seeds GPU-resident sampling penalty state for a sequence (used on dense KV prefix cache hits
 * and post-preemption re-entry so prompt_seen and gen_counts remain exact).
 * - reset_first != 0 resets both prompt_seen and gen_counts before seeding.
 * - seen_tokens_ptr marks non-vision tokens into prompt_seen (tokens >= vocab_size ignored).
 * - gen_tokens_ptr increments gen_counts for previously generated tokens.
 */
int32_t perfuse_cuda_seed_penalty_state(
    uint64_t handle,
    uint64_t seq_id,
    const uint32_t* seen_tokens_ptr,
    size_t seen_tokens_len,
    const uint32_t* gen_tokens_ptr,
    size_t gen_tokens_len,
    uint8_t reset_first
);
void perfuse_cuda_destroy(uint64_t handle);

#ifdef __cplusplus
}
#endif
