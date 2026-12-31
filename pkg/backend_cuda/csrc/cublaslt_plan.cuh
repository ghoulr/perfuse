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
    ~CublasLtPlan() { destroy(); }
    CublasLtPlan(const CublasLtPlan&) = delete;
    CublasLtPlan& operator=(const CublasLtPlan&) = delete;
    CublasLtPlan(CublasLtPlan&& o) noexcept
        : op_desc(o.op_desc), a_desc(o.a_desc), b_desc(o.b_desc), c_desc(o.c_desc), algo(o.algo) {
        o.op_desc = nullptr;
        o.a_desc = nullptr;
        o.b_desc = nullptr;
        o.c_desc = nullptr;
    }
    CublasLtPlan& operator=(CublasLtPlan&& o) noexcept {
        if (this != &o) {
            destroy();
            op_desc = o.op_desc;
            a_desc = o.a_desc;
            b_desc = o.b_desc;
            c_desc = o.c_desc;
            algo = o.algo;
            o.op_desc = nullptr;
            o.a_desc = nullptr;
            o.b_desc = nullptr;
            o.c_desc = nullptr;
        }
        return *this;
    }

    void destroy() noexcept {
        if (c_desc) { cublasLtMatrixLayoutDestroy(c_desc); c_desc = nullptr; }
        if (b_desc) { cublasLtMatrixLayoutDestroy(b_desc); b_desc = nullptr; }
        if (a_desc) { cublasLtMatrixLayoutDestroy(a_desc); a_desc = nullptr; }
        if (op_desc) { cublasLtMatmulDescDestroy(op_desc); op_desc = nullptr; }
    }
};

} // namespace perfuse
