#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PerfuseModelConfig {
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
    uint8_t use_cuda;
    uint8_t use_fp8;
    uint8_t _pad;
} PerfuseModelConfig;

typedef struct PerfuseSamplingParams {
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t seed;
} PerfuseSamplingParams;

// Copies the last thread-local error message into out_buf and returns byte count copied.
uint64_t perfuse_torch_last_error(uint8_t* out_buf, size_t out_cap);

int32_t perfuse_torch_create(const PerfuseModelConfig* cfg, uint64_t* out_handle);

// dtype_code: 0 = BF16, 1 = F16, 2 = F32
int32_t perfuse_torch_load_weight(
    uint64_t handle,
    const uint8_t* name_ptr,
    size_t name_len,
    uint32_t dtype_code,
    const int64_t* shape_ptr,
    size_t shape_len,
    const uint8_t* data_ptr,
    size_t data_len
);

int32_t perfuse_torch_finalize(uint64_t handle, uint32_t num_kv_blocks, uint32_t block_size);

int32_t perfuse_torch_submit_step(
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
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr,
    size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr,
    size_t sample_seq_ids_len,
    const PerfuseSamplingParams* sampling_ptr,
    size_t sampling_len,
    uint32_t* out_slot
);

int32_t perfuse_torch_collect_step(
    uint64_t handle,
    uint32_t slot,
    uint32_t* out_tokens_ptr,
    size_t out_tokens_len
);

int32_t perfuse_torch_execute_step(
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
    const int32_t* block_tables_ptr,
    size_t block_tables_len,
    uint32_t max_blocks_per_seq,
    const uint32_t* sample_token_indices_ptr,
    size_t sample_token_indices_len,
    const uint64_t* sample_seq_ids_ptr,
    size_t sample_seq_ids_len,
    const PerfuseSamplingParams* sampling_ptr,
    size_t sampling_len,
    uint32_t* out_tokens_ptr,
    size_t out_tokens_len
);

void perfuse_torch_release_seq(uint64_t handle, uint64_t seq_id);

void perfuse_torch_destroy(uint64_t handle);

#ifdef __cplusplus
}
#endif
