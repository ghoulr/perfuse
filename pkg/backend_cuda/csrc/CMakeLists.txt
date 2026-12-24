cmake_minimum_required(VERSION 3.20)
project(perfuse_cuda_ops LANGUAGES CXX)

if(NOT DEFINED CUDA_ROOT)
    message(FATAL_ERROR "Please pass -DCUDA_ROOT=/path/to/cuda (containing include/ and lib/)")
endif()

if(NOT DEFINED CUDA_ARCH)
    set(CUDA_ARCH "sm_89")
endif()

find_program(CLANGXX_BIN clang++ REQUIRED)
find_library(PERFUSE_CUDART_LIB NAMES cudart libcudart.so.13 libcudart.so.12 PATHS "${CUDA_ROOT}/lib" "${CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
find_library(PERFUSE_CUBLASLT_LIB NAMES cublasLt libcublasLt.so.13 libcublasLt.so.12 PATHS "${CUDA_ROOT}/lib" "${CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)

set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/libperfuse_cuda_ops.so")

add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${CLANGXX_BIN}" -std=c++17 -O3 -fPIC -shared
        "--cuda-gpu-arch=${CUDA_ARCH}"
        "--cuda-path=${CUDA_ROOT}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}"
        "-I${CUDA_ROOT}/include"
        -x cuda "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        -x none "${PERFUSE_CUDART_LIB}" "${PERFUSE_CUBLASLT_LIB}"
        "-Wl,-rpath,${CUDA_ROOT}/lib"
        -o "${OUT_SO}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/sampling.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/linear.cuh"
    COMMENT "Compiling libperfuse_cuda_ops.so (${CUDA_ARCH})"
)

add_custom_target(perfuse_cuda_ops ALL DEPENDS "${OUT_SO}")
