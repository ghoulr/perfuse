#pragma once

void try_gemm_tile(cublasLtHandle_t lt, GemmPlan& plan, size_t workspace, uint32_t tile, uint32_t stages) {
    auto candidate = plan.algo;
    cublasLtMatmulHeuristicResult_t result{};
    if (cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_TILE_ID,
                                            &tile, sizeof(tile)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoConfigSetAttribute(&candidate, CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                            &stages, sizeof(stages)) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatmulAlgoCheck(lt, plan.op_desc, plan.a_desc, plan.b_desc,
                                plan.c_desc, plan.c_desc, &candidate, &result) == CUBLAS_STATUS_SUCCESS &&
        result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize <= workspace)
        plan.algo = candidate;
}

int gemm_attribute(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
    int value;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &value, sizeof(value), nullptr)
        != CUBLAS_STATUS_SUCCESS) return -1;
    return value;
}

void tune_stable_prefill(cublasLtHandle_t lt, GemmPlan& plan, size_t workspace,
                         const GemmKey& key, int sms) {
    if (key.k < 4096 || key.k < key.n || ((key.n | key.k) & 127)) return;
    const bool fp8 = key.kind == GemmKey::Fp8;
    const int tile = gemm_attribute(plan.algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
    if (key.m < 1024) {
        // Once 64x64 supplies enough blocks, reuse each weight for twice as many rows.
        if (fp8 && key.m >= 256 && tile == CUBLASLT_MATMUL_TILE_64x32 &&
            int64_t(key.m) * key.n >= int64_t(sms) * 64 * 64 &&
            gemm_attribute(plan.algo, CUBLASLT_ALGO_CONFIG_ID) == 35)
            try_gemm_tile(lt, plan, workspace, CUBLASLT_MATMUL_TILE_64x64, CUBLASLT_MATMUL_STAGES_64x4);
        return;
    }
    if (fp8 && key.k < 3LL * key.n) return;
    // cuBLASLt tiles cover N x M. Count 128x64 blocks in groups of one per SM.
    const int64_t blocks = ((int64_t(key.m) + 63) / 64) * (key.n / 128);
    if (blocks <= 2 * sms || blocks > 13 * sms) return;
    if (fp8) {
        // Widen 64x64 only when the last group is at least three quarters full.
        if (tile != CUBLASLT_MATMUL_TILE_64x64 || blocks <= 3 * sms || (blocks - 1) % sms < 3 * sms / 4) return;
    } else {
        // An odd group count saves half a wave over the usual 128x128 tile.
        if (tile != CUBLASLT_MATMUL_TILE_128x128 && tile != CUBLASLT_MATMUL_TILE_16x16) return;
        if (((blocks - 1) / sms) % 2) return;
    }
    try_gemm_tile(lt, plan, workspace, CUBLASLT_MATMUL_TILE_128x64,
                  fp8 ? CUBLASLT_MATMUL_STAGES_64x4 : CUBLASLT_MATMUL_STAGES_32x6);
}

// cuBLASLt does not expose its FP32 promotion interval. Restrict this path
// to the non-split plans and library builds verified against K=128 groups.
bool matches_fp8(const cublasLtMatmulAlgo_t& algo, int n, int k) {
    if (n < 1024 || n > 32768 || n % 8 || k < 1024 || k > 12288 || k % 512 ||
        std::min(n, k) > 2816) return false;
    return gemm_attribute(algo, CUBLASLT_ALGO_CONFIG_ID) == 35 &&
           gemm_attribute(algo, CUBLASLT_ALGO_CONFIG_TILE_ID) == CUBLASLT_MATMUL_TILE_64x32 &&
           gemm_attribute(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID) == CUBLASLT_MATMUL_STAGES_64x5 &&
           gemm_attribute(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM) == 1 &&
           gemm_attribute(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME) == CUBLASLT_REDUCTION_SCHEME_NONE;
}

void tune_stable_gemm(cublasLtHandle_t lt, GemmPlan& plan, size_t workspace, const GemmKey& key) {
    const bool fp8 = key.kind == GemmKey::Fp8;
    // Narrow down projections need more independent blocks even at decode.
    if (fp8 && key.m <= 64 && key.k >= 3LL * key.n)
        try_gemm_tile(lt, plan, workspace, CUBLASLT_MATMUL_TILE_64x32, CUBLASLT_MATMUL_STAGES_64x5);
    if (key.m > 64 && key.m < (fp8 ? 256 : 1024)) return;

    const auto version = cublasLtGetVersion();
    if (version != 120804 && version != 130100) return;
    int device;
    cudaDeviceProp prop;
    check_cuda(cudaGetDevice(&device), "projection device");
    check_cuda(cudaGetDeviceProperties(&prop, device), "projection device properties");
    if (prop.major != 8 || prop.minor != 9) return;
    if (key.m > 64) return tune_stable_prefill(lt, plan, workspace, key, prop.multiProcessorCount);

    if (fp8) {
        if (key.m == 16 && !key.accum && matches_fp8(plan.algo, key.n, key.k))
            plan.kernel = GemmPlan::SmallFp8;
        return;
    }
    if (key.n < 1536 || key.k < 2048 || ((key.n | key.k) & 127) ||
        gemm_attribute(plan.algo, CUBLASLT_ALGO_CONFIG_ID) != 21) return;
    if (key.accum && (key.m == 16 || key.m == 32) && key.n <= 3072 && key.k >= key.n) {
        plan.kernel = GemmPlan::ResidualBf16;
    } else if (key.m > 16) {
        // Keep the library pipeline if it already chose this tile.
        const int tile = key.m <= 32 ? CUBLASLT_MATMUL_TILE_32x32 : CUBLASLT_MATMUL_TILE_64x64;
        const int current = gemm_attribute(plan.algo, CUBLASLT_ALGO_CONFIG_TILE_ID);
        if (current < 0 || current == tile) return;
        try_gemm_tile(lt, plan, workspace, tile,
                      key.m <= 32 ? CUBLASLT_MATMUL_STAGES_128x2 : CUBLASLT_MATMUL_STAGES_64x6);
    }
}
