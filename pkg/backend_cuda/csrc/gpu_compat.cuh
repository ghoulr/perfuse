#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-pragma"
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "Perfuse ROCm backend requires wave32 mode (__AMDGCN_WAVEFRONT_SIZE == 32)"
#endif
#pragma clang diagnostic pop
#endif

// ============================================================================
// Runtime API Types, Enums, and Constants (CUDA -> HIP)
// ============================================================================

using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaGraphNodeParams = hipGraphNodeParams;
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaStreamCaptureMode = hipStreamCaptureMode;
using cudaStreamAttrValue = hipStreamAttrValue;
using cudaDataType_t = hipDataType;
using cudaDataType = hipDataType;

#define cudaSuccess hipSuccess
#define CUDART_VERSION 0
#define CUDART_CB
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorHostMemoryNotRegistered hipErrorHostMemoryNotRegistered

#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice

#define cudaHostAllocDefault hipHostAllocDefault
#define cudaHostAllocMapped hipHostAllocMapped
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaHostRegisterMapped hipHostRegisterMapped

#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaStreamPerThread hipStreamPerThread
#define cudaStreamAttributePriority hipStreamAttributePriority
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamAddCaptureDependencies hipStreamAddCaptureDependencies
#define cudaStreamSetCaptureDependencies hipStreamSetCaptureDependencies

#define cudaEventDefault hipEventDefault
#define cudaEventBlockingSync hipEventBlockingSync
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventWaitExternal hipEventWaitExternal

#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100

#define cudaDevAttrCanMapHostMemory hipDeviceAttributeCanMapHostMemory
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor

#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_32I HIP_R_32I
#define CUDA_R_8I HIP_R_8I
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3

// ============================================================================
// Runtime API Functions (CUDA -> HIP)
// ============================================================================

#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocAsync hipMallocAsync
#define cudaFreeAsync hipFreeAsync
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostAlloc
#define cudaFreeHost hipFreeHost
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync

#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString

#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

template <typename T>
inline hipError_t cudaHostGetDevicePointer(T** devPtr, void* hstPtr, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(devPtr), hstPtr, flags);
}

template <typename T>
inline hipError_t cudaFuncSetAttribute(T func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

template <typename T>
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes* attr, T func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}

#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamSetAttribute hipStreamSetAttribute
#define cudaLaunchHostFunc hipLaunchHostFunc

// ROCm 7.1 hipStreamWaitEvent(..., hipEventWaitExternal) segfaults inside
// hipStreamEndCapture. During active stream capture, add an explicit graph
// event-wait node and advance capture dependencies instead.
inline hipError_t cudaStreamWaitEvent(
    hipStream_t stream, hipEvent_t event, unsigned int flags = 0) {
    if ((flags & hipEventWaitExternal) != 0u) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        hipGraph_t graph = nullptr;
        const hipGraphNode_t* deps = nullptr;
        size_t num_deps = 0;
        hipError_t rc = hipStreamGetCaptureInfo_v2(
            stream, &status, nullptr, &graph, &deps, &num_deps);
        if (rc != hipSuccess) return rc;
        if (status == hipStreamCaptureStatusActive && graph != nullptr) {
            hipGraphNode_t wait_node = nullptr;
            rc = hipGraphAddEventWaitNode(&wait_node, graph, deps, num_deps, event);
            if (rc != hipSuccess) return rc;
            return hipStreamUpdateCaptureDependencies(
                stream, &wait_node, 1, hipStreamSetCaptureDependencies);
        }
    }
    return hipStreamWaitEvent(stream, event, flags);
}

#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime

#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamBeginCaptureToGraph hipStreamBeginCaptureToGraph
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamUpdateCaptureDependencies hipStreamUpdateCaptureDependencies

#define cudaGraphCreate hipGraphCreate
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphGetRootNodes hipGraphGetRootNodes
#define cudaGraphAddNode hipGraphAddNode
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags

inline hipError_t cudaGraphInstantiate(
    hipGraphExec_t* pGraphExec, hipGraph_t graph, unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
}

inline hipError_t cudaGraphInstantiate(
    hipGraphExec_t* pGraphExec, hipGraph_t graph, hipGraphNode_t* pErrorNode,
    char* pLogBuffer, size_t bufferSize) {
    return hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}

inline hipError_t cudaStreamGetCaptureInfo(
    hipStream_t stream, hipStreamCaptureStatus* pCaptureStatus,
    unsigned long long* pId = nullptr, hipGraph_t* pGraph = nullptr,
    const hipGraphNode_t** pDependencies = nullptr, size_t* pNumDependencies = nullptr) {
    return hipStreamGetCaptureInfo_v2(
        stream, pCaptureStatus, pId, pGraph, pDependencies, pNumDependencies);
}

// ============================================================================
// cuBLASLt -> hipBLASLt Mappings
// ============================================================================

using cublasStatus_t = hipblasStatus_t;
using cublasOperation_t = hipblasOperation_t;
using cublasLtHandle_t = hipblasLtHandle_t;
using cublasLtMatmulDesc_t = hipblasLtMatmulDesc_t;
using cublasLtMatrixLayout_t = hipblasLtMatrixLayout_t;
using cublasLtMatmulAlgo_t = hipblasLtMatmulAlgo_t;
using cublasLtMatmulPreference_t = hipblasLtMatmulPreference_t;
using cublasLtMatmulHeuristicResult_t = hipblasLtMatmulHeuristicResult_t;
using cublasLtEpilogue_t = hipblasLtEpilogue_t;

#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I

#define CUBLASLT_EPILOGUE_BIAS HIPBLASLT_EPILOGUE_BIAS
#define CUBLASLT_EPILOGUE_GELU_BIAS HIPBLASLT_EPILOGUE_GELU_BIAS

#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
#define CUBLASLT_MATMUL_DESC_EPILOGUE HIPBLASLT_MATMUL_DESC_EPILOGUE
#define CUBLASLT_MATMUL_DESC_BIAS_POINTER HIPBLASLT_MATMUL_DESC_BIAS_POINTER
#define CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE
#define CUBLASLT_MATMUL_DESC_A_SCALE_POINTER HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER
#define CUBLASLT_MATMUL_DESC_B_SCALE_POINTER HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER

#define CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT
#define CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES

#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatrixLayoutSetAttribute hipblasLtMatrixLayoutSetAttribute
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul

// ============================================================================
// BF16 / FP16 / FP8 Type Aliases and Conversion Helpers
// ============================================================================

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using __nv_bfloat16_raw = __hip_bfloat16_raw;
using __nv_bfloat162_raw = __hip_bfloat162_raw;

__host__ __device__ static inline __hip_bfloat16 __float2bfloat16_rn(float f) {
    return __float2bfloat16(f);
}

__host__ __device__ static inline __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __float22bfloat162_rn(make_float2(a, b));
}

using __nv_fp8_e4m3 = __hip_fp8_e4m3;
using __nv_fp8_storage_t = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;

#define __NV_E4M3 __HIP_E4M3
#define __NV_SATFINITE __HIP_SATFINITE
#define __nv_cvt_float_to_fp8 __hip_cvt_float_to_fp8
#define __nv_cvt_float2_to_fp8x2 __hip_cvt_float2_to_fp8x2
#define __nv_cvt_fp8_to_halfraw __hip_cvt_fp8_to_halfraw
#define __nv_cvt_fp8x2_to_halfraw2 __hip_cvt_fp8x2_to_halfraw2

// ============================================================================
// Wave32 Warp-Sync & Device Intrinsic Compatibility (32-bit CUDA Masks)
// ============================================================================
// ROCm 7.1 warp-sync templates require a 64-bit mask (static_assert(sizeof == 8)).
// On wave32 AMD GPUs (e.g. RDNA 3.5 / gfx1151), lanes execute in lockstep under the
// hardware EXEC mask, so 32-bit mask overloads map directly onto wave32 primitives.

__device__ __forceinline__ void __trap() {
    __builtin_trap();
}

__device__ __forceinline__ void __syncwarp(unsigned int mask) {
    (void)mask;
    ::__syncwarp();
}

__device__ __forceinline__ void __syncwarp(int mask) {
    (void)mask;
    ::__syncwarp();
}

__device__ __forceinline__ unsigned int __ballot_sync(unsigned int mask, int pred) {
    return static_cast<unsigned int>(__ballot(pred)) & mask;
}

__device__ __forceinline__ unsigned int __ballot_sync(int mask, int pred) {
    return __ballot_sync(static_cast<unsigned int>(mask), pred);
}

__device__ __forceinline__ int __all_sync(unsigned int mask, int pred) {
    return (static_cast<unsigned int>(__ballot(pred)) & mask) == mask;
}

__device__ __forceinline__ int __all_sync(int mask, int pred) {
    return __all_sync(static_cast<unsigned int>(mask), pred);
}

__device__ __forceinline__ int __any_sync(unsigned int mask, int pred) {
    return (static_cast<unsigned int>(__ballot(pred)) & mask) != 0u;
}

__device__ __forceinline__ int __any_sync(int mask, int pred) {
    return __any_sync(static_cast<unsigned int>(mask), pred);
}

template <typename T>
__device__ __forceinline__ unsigned int __match_any_sync(unsigned int mask, T val) {
    return static_cast<unsigned int>(__match_any(val)) & mask;
}

template <typename T>
__device__ __forceinline__ unsigned int __match_any_sync(int mask, T val) {
    return __match_any_sync(static_cast<unsigned int>(mask), val);
}

template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned int mask, T var, int src_lane, int width = 32) {
    (void)mask;
    return __shfl(var, src_lane, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_sync(int mask, T var, int src_lane, int width = 32) {
    (void)mask;
    return __shfl(var, src_lane, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_up_sync(
    unsigned int mask, T var, unsigned int delta, int width = 32) {
    (void)mask;
    return __shfl_up(var, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_up_sync(
    int mask, T var, unsigned int delta, int width = 32) {
    (void)mask;
    return __shfl_up(var, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(
    unsigned int mask, T var, unsigned int delta, int width = 32) {
    (void)mask;
    return __shfl_down(var, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_down_sync(
    int mask, T var, unsigned int delta, int width = 32) {
    (void)mask;
    return __shfl_down(var, delta, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(
    unsigned int mask, T var, int lane_mask, int width = 32) {
    (void)mask;
    return __shfl_xor(var, lane_mask, width);
}

template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(
    int mask, T var, int lane_mask, int width = 32) {
    (void)mask;
    return __shfl_xor(var, lane_mask, width);
}

__device__ __forceinline__ int __reduce_add_sync(unsigned int mask, int val) {
    return ::__reduce_add_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ unsigned int __reduce_add_sync(unsigned int mask, unsigned int val) {
    return ::__reduce_add_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ int __reduce_add_sync(int mask, int val) {
    return ::__reduce_add_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ unsigned int __reduce_add_sync(int mask, unsigned int val) {
    return ::__reduce_add_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ int __reduce_min_sync(unsigned int mask, int val) {
    return ::__reduce_min_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ unsigned int __reduce_min_sync(unsigned int mask, unsigned int val) {
    return ::__reduce_min_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ int __reduce_min_sync(int mask, int val) {
    return ::__reduce_min_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ unsigned int __reduce_min_sync(int mask, unsigned int val) {
    return ::__reduce_min_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ int __reduce_max_sync(unsigned int mask, int val) {
    return ::__reduce_max_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ unsigned int __reduce_max_sync(unsigned int mask, unsigned int val) {
    return ::__reduce_max_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ int __reduce_max_sync(int mask, int val) {
    return ::__reduce_max_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ unsigned int __reduce_max_sync(int mask, unsigned int val) {
    return ::__reduce_max_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

__device__ __forceinline__ unsigned int __reduce_or_sync(unsigned int mask, unsigned int val) {
    return ::__reduce_or_sync(static_cast<unsigned long long>(mask), val);
}

__device__ __forceinline__ unsigned int __reduce_or_sync(int mask, unsigned int val) {
    return ::__reduce_or_sync(static_cast<unsigned long long>(static_cast<unsigned int>(mask)), val);
}

// ============================================================================
// Cache-Coherent / Streaming Load & Store Intrinsics (CUDA -> HIP)
// ============================================================================

template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
    if constexpr ((std::is_integral_v<T> || std::is_floating_point_v<T>) &&
                  (sizeof(T) == 4 || sizeof(T) == 8)) {
        return __hip_atomic_load(const_cast<T*>(ptr), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else if constexpr (sizeof(T) >= 4 && (sizeof(T) % 4) == 0) {
        constexpr size_t kWords = sizeof(T) / 4;
        uint32_t words[kWords];
        const auto* src = reinterpret_cast<const uint32_t*>(ptr);
        #pragma unroll
        for (size_t i = 0; i < kWords; ++i) {
            words[i] = __hip_atomic_load(
                const_cast<uint32_t*>(src + i), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        T out;
        __builtin_memcpy(&out, words, sizeof(T));
        return out;
    } else {
        return *ptr;
    }
}

template <typename T>
__device__ __forceinline__ void __stcg(T* ptr, T val) {
    if constexpr ((std::is_integral_v<T> || std::is_floating_point_v<T>) &&
                  (sizeof(T) == 4 || sizeof(T) == 8)) {
        __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    } else if constexpr (sizeof(T) >= 4 && (sizeof(T) % 4) == 0) {
        constexpr size_t kWords = sizeof(T) / 4;
        uint32_t words[kWords];
        __builtin_memcpy(words, &val, sizeof(T));
        auto* dst = reinterpret_cast<uint32_t*>(ptr);
        #pragma unroll
        for (size_t i = 0; i < kWords; ++i) {
            __hip_atomic_store(dst + i, words[i], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        *ptr = val;
    }
}

template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

template <typename T>
__device__ __forceinline__ T __ldlu(const T* ptr) {
    return *ptr;
}

#else // NVIDIA CUDA

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#endif // defined(__HIP_PLATFORM_AMD__)

// ============================================================================
// Portable Inline Device Memory & Atomic Helpers (Shared Across CUDA / ROCm)
// ============================================================================

__device__ __forceinline__ uint4 perfuse_ld_global_cs_u4(const uint4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ uint4 perfuse_ld_global_ca_u4(const uint4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    uint4 v;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ uint16_t perfuse_ld_global_ca_u16(const uint16_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return *p;
#else
    uint16_t v;
    asm volatile("ld.global.ca.u16 %0, [%1];"
                 : "=h"(v)
                 : "l"(p));
    return v;
#endif
}

__device__ __forceinline__ float4 perfuse_ld_global_cg_f4(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __ldcg(reinterpret_cast<const float4*>(p));
#else
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ float4 perfuse_ld_global_cg_f4(const float4* p) {
    return perfuse_ld_global_cg_f4(reinterpret_cast<const float*>(p));
}

__device__ __forceinline__ void perfuse_st_global_cg_f4(float* p, float4 v) {
#if defined(__HIP_PLATFORM_AMD__)
    __stcg(reinterpret_cast<float4*>(p), v);
#else
    asm volatile("st.global.cg.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#endif
}

__device__ __forceinline__ void perfuse_st_global_cg_f4(float4* p, float4 v) {
    perfuse_st_global_cg_f4(reinterpret_cast<float*>(p), v);
}

__device__ __forceinline__ uint32_t perfuse_ld_relaxed_cta_u32(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(
        const_cast<uint32_t*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint32_t raw;
    asm volatile("ld.relaxed.cta.u32 %0, [%1];" : "=r"(raw) : "l"(p));
    return raw;
#else
    return *p;
#endif
}

__device__ __forceinline__ int32_t perfuse_atomic_add_acq_rel_i32(int32_t* p, int32_t val = 1) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_fetch_add(p, val, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
    int32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                 : "=r"(prev)
                 : "l"(p), "r"(val)
                 : "memory");
    return prev;
#endif
}
