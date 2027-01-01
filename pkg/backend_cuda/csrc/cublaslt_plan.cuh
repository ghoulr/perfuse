#pragma once

#include "gpu_compat.cuh"

namespace perfuse {

struct CublasLtPlan {
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};

    CublasLtPlan() = default;
    ~CublasLtPlan() {
        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
    }
    CublasLtPlan(const CublasLtPlan&) = delete;
    CublasLtPlan& operator=(const CublasLtPlan&) = delete;
    CublasLtPlan(CublasLtPlan&& o) noexcept
        : op_desc(o.op_desc), a_desc(o.a_desc), b_desc(o.b_desc), c_desc(o.c_desc), algo(o.algo) {
        o.op_desc = nullptr;
        o.a_desc = nullptr;
        o.b_desc = nullptr;
        o.c_desc = nullptr;
    }
};

} // namespace perfuse
