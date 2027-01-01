// Standalone HIP test of the internal loader without adding test-only FFI.
// flock /tmp/perfuse-compile.lock hipcc -std=c++17 -O1 --offload-arch=gfx1151 -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM -Wno-unused-value -Ipkg/backend_cuda/csrc -x hip tests/test_cuda_glm5_uma.cu -lhipblaslt -o build/test_cuda_glm5_uma
// flock /tmp/perfuse-gpu.lock build/test_cuda_glm5_uma
#include "perfuse_cuda_ops.cu"
#include "cuda_test_common.cuh"

using perfuse_test::require;

// Exercise validation before any forward pass, without loading the model.
void check_sequence_limits() {
    Qwen3CudaState state{};
    const auto handle = reinterpret_cast<uint64_t>(&state);
    state.use_exl3 = state.use_glm5 = state.finalized = true;
    state.cfg.vocab_size = glm5::vocab;
    state.cfg.max_seq_len = state.total_kv_slots = state.block_size = 16;
    state.num_kv_blocks = 1;
    state.glm.layers.resize(glm5::layer_count);
    auto& pool = state.penalty_state;
    pool.finalize(glm5::vocab, glm5::max_sequences, state.stream, glm5::max_sequences);
    auto seed = [&](uint64_t id) {
        return perfuse_cuda_seed_penalty_state(handle, id, nullptr, 0, nullptr, 0, 1);
    };
    for (uint64_t id = 1; id <= 4; ++id) perfuse_test::require_api(seed(id), "seed GLM slot");
    const auto active = pool.standalone_seq_map;
    require(seed(5) == -1 && perfuse_test::last_api_error().find("slot limit") != std::string::npos,
            "fifth GLM seed was not rejected");
    require(pool.standalone_seq_map == active && !pool.seq_seeded.count(5), "failed GLM seed retained a slot");

    std::vector<uint32_t> mask(glm5::vocab / 32);
    auto reject = [&](uint64_t id, uint64_t sample_id, const char* error) {
        const uint32_t token = 1, pos = 0, starts[] = {0, 1}, ctx = 1;
        const int32_t zero = 0;
        const PerfuseCudaSamplingParams greedy{0.f, 1.f, 0, 0, 0.f, 0.f, 1.f};
        uint32_t ticket;
        const auto rc = perfuse_cuda_submit_batch(
            handle, &token, 1, nullptr, 0, &pos, 1, &zero, 1, starts, 2, &ctx, 1, &id, 1, &zero, 1, 1,
            &pos, 1, &sample_id, 1, &greedy, 1, nullptr, 0, mask.data(), mask.size(), mask.size(),
            &zero, 1, 0, nullptr, 0, 0, &ticket);
        require(rc == -1 && perfuse_test::last_api_error().find(error) != std::string::npos,
                std::string("expected GLM rejection: ") + error);
        require(pool.standalone_seq_map == active, "rejected GLM batch changed active slots");
    };
    mask.back() = 1u << (glm5::token_count % 32);
    reject(5, 5, "zero allowed tokens");
    mask.back() >>= 1; // Last valid token passes mask validation and reaches the slot limit.
    reject(5, 5, "GLM sequence slot limit");
    reject(1, 5, "GLM sequence slot limit");
    perfuse_cuda_release_seq(handle, 5);
    perfuse_cuda_release_seq(handle, 2);
    perfuse_test::require_api(seed(5), "reuse released GLM slot");
    require(pool.standalone_seq_map.at(5) == active.at(2), "GLM slot was not reused");
}

__global__ void check_trellis(const uint8_t* data, size_t bytes, uint8_t value, unsigned* errors) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += gridDim.x * blockDim.x) {
        if (data[i] != value) atomicAdd(errors, 1u);
    }
}

int main() {
    check_sequence_limits();
    Qwen3CudaState state{};
    state.use_exl3 = state.use_glm5 = true;
    const auto handle = reinterpret_cast<uint64_t>(&state);
    auto upload = [&](const std::string& key, uint32_t dtype, std::initializer_list<int64_t> shape,
                      const void* ptr, size_t bytes) {
        if (perfuse_cuda_load_weight(handle, reinterpret_cast<const uint8_t*>(key.data()), key.size(),
                                     dtype, shape.begin(), shape.size(), static_cast<const uint8_t*>(ptr), bytes))
            throw std::runtime_error(g_last_error);
    };

    // Reuse and overwrite the source after every upload, as when a shard is unmapped.
    std::vector<uint8_t> data(256 * 128 * 40 * 2);
    std::vector<exl3::Matrix> matrices;
    const uint32_t marker = 0x83dcd12d;
    for (int i = 0; i < 99; ++i) {
        const int layer = i == 98 ? 10 : (i == 97 ? 9 : 3);
        const auto key = "model.layers." + std::to_string(layer) + ".mlp.experts." + std::to_string(i) + ".gate_proj";
        std::fill(data.begin(), data.end(), uint8_t(i + 1));
        upload(key + ".trellis", 6, {256, 128, 40}, data.data(), data.size());
        upload(key + ".suh", 1, {4096}, data.data(), 8192);
        upload(key + ".svh", 1, {2048}, data.data(), 4096);
        upload(key + ".mul1", 8, {}, &marker, sizeof(marker));
        matrices.push_back(state.load_exl3({key, 2048}, 4096));
        hipPointerAttribute_t attr{};
        check_cuda(hipPointerGetAttributes(&attr, matrices.back().trellis.ptr), "expert pointer type");
        require(attr.type == (layer < 10 ? hipMemoryTypeHost : hipMemoryTypeDevice), "wrong expert placement");
    }
    std::fill(data.begin(), data.end(), 0);
    DeviceBuf errors;
    errors.ensure(sizeof(unsigned));
    check_cuda(hipMemset(errors.ptr, 0, errors.bytes), "clear errors");
    for (size_t i = 0; i < matrices.size(); ++i) {
        const auto& buf = matrices[i].trellis;
        check_trellis<<<256, 256>>>(buf.as<uint8_t>(), buf.bytes, i + 1, errors.as<unsigned>());
    }
    unsigned count;
    check_cuda(hipMemcpy(&count, errors.ptr, sizeof(count), hipMemcpyDeviceToHost), "read errors");
    require(count == 0, "GPU read incorrect bytes after slab rollover");

    PerfuseCudaMemoryInfo info{};
    require(perfuse_cuda_memory_info(handle, &info) == 0 && info.expert_bytes == 98 * data.size(),
            "wrong mapped byte count");
    const uint32_t bits = 0x3f800001;
    for (uint32_t dtype : {0u, 1u, 2u}) {
        const int64_t n = dtype == 2 ? 1 : 2;
        upload("scale", dtype, {n}, &bits, sizeof(bits));
        auto buf = state.take_weight("scale", {n}, dtype);
        uint32_t got;
        check_cuda(hipMemcpy(&got, buf.ptr, sizeof(got), hipMemcpyDeviceToHost), "read raw weight");
        require(got == bits, "GLM weight precision changed");
    }
    state.use_glm5 = false;
    upload("qwen.suh", 1, {2}, &bits, sizeof(bits));
    require(state.take_scale("qwen.su", 2).bytes == 4, "Qwen EXL3 scale");
    std::puts("GLM UMA expert and raw weight checks passed");
}
