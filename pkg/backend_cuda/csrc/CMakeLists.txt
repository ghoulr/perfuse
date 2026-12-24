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

set(NVJPEG_ROOT "${CUDA_ROOT}" CACHE PATH "Root of nvJPEG (optional for text-only builds)")
find_path(NVJPEG_INCLUDE_DIR nvjpeg.h HINTS "${NVJPEG_ROOT}/include")
find_library(NVJPEG_LIBRARY NAMES nvjpeg libnvjpeg.so.13 libnvjpeg.so.12 HINTS "${NVJPEG_ROOT}/lib" "${NVJPEG_ROOT}/lib64")
if(NVJPEG_INCLUDE_DIR AND NVJPEG_LIBRARY)
    find_library(CUBLAS_LIBRARY NAMES cublas libcublas.so.13 libcublas.so.12 PATHS "${CUDA_ROOT}/lib" "${CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
    get_filename_component(NVJPEG_LIB_DIR "${NVJPEG_LIBRARY}" DIRECTORY)
    set(VISION_FLAGS "-DPERFUSE_NVJPEG" "-I${NVJPEG_INCLUDE_DIR}")
    set(VISION_LIBS "${NVJPEG_LIBRARY}" "${CUBLAS_LIBRARY}" "-Wl,-rpath,${NVJPEG_LIB_DIR}")
    message(STATUS "CUDA image input enabled with ${NVJPEG_LIBRARY}")
else()
    message(STATUS "Building text-only CUDA backend (set NVJPEG_ROOT to enable images)")
endif()

set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/libperfuse_cuda_ops.so")

add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${CLANGXX_BIN}" -std=c++17 -O3 -fPIC -shared
        "--cuda-gpu-arch=${CUDA_ARCH}"
        "--cuda-path=${CUDA_ROOT}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}"
        "-I${CUDA_ROOT}/include"
        ${VISION_FLAGS}
        -x cuda "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        -x none "${PERFUSE_CUDART_LIB}" "${PERFUSE_CUBLASLT_LIB}"
        ${VISION_LIBS} "-Wl,-rpath,${CUDA_ROOT}/lib"
        -o "${OUT_SO}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/sampling.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/speculative.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/draft_linear.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/eagle.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/linear.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/exl3.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/attention.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/vision.cuh"
    COMMENT "Compiling libperfuse_cuda_ops.so (${CUDA_ARCH})"
)

add_custom_target(perfuse_cuda_ops ALL DEPENDS "${OUT_SO}")
