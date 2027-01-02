cmake_minimum_required(VERSION 3.20)
project(perfuse_cuda_ops LANGUAGES CXX)

option(PERFUSE_ROCM "Build AMD ROCm/HIP backend instead of NVIDIA CUDA" OFF)
set(ROCM_ARCH "gfx1151" CACHE STRING "AMD GPU offload target")

if(PERFUSE_ROCM)
    find_program(HIPCC_BIN hipcc REQUIRED)
    set(GPU_COMPILER "${HIPCC_BIN}")
    find_library(PERFUSE_HIP_LIB NAMES amdhip64 libamdhip64.so.7 libamdhip64.so.6 REQUIRED)
    find_library(PERFUSE_HIPBLASLT_LIB NAMES hipblaslt libhipblaslt.so.1 libhipblaslt.so.0 REQUIRED)

    find_path(LIBJPEG_INCLUDE_DIR jpeglib.h)
    find_library(LIBJPEG_LIBRARY NAMES jpeg)
    if(LIBJPEG_INCLUDE_DIR AND LIBJPEG_LIBRARY)
        set(VISION_FLAGS "-pthread" "-DPERFUSE_LIBJPEG" "-I${LIBJPEG_INCLUDE_DIR}")
        set(VISION_LIBS "${LIBJPEG_LIBRARY}")
        message(STATUS "ROCm image input enabled with ${LIBJPEG_LIBRARY}")
    else()
        message(STATUS "Building text-only ROCm backend (install libjpeg-dev to enable images)")
    endif()

    set(GPU_LANG_FLAG -x hip)
    set(GPU_FLAGS -std=c++17 -O3 "--offload-arch=${ROCM_ARCH}"
        -D__HIP_PLATFORM_AMD__ -DPERFUSE_ROCM -Wno-unused-value
        "-I${CMAKE_CURRENT_SOURCE_DIR}")
    set(GPU_ARCH_LABEL "${ROCM_ARCH}")
    get_filename_component(HIP_LIB_DIR "${PERFUSE_HIP_LIB}" DIRECTORY)
    get_filename_component(HIPBLASLT_LIB_DIR "${PERFUSE_HIPBLASLT_LIB}" DIRECTORY)
    if(HIP_LIB_DIR STREQUAL HIPBLASLT_LIB_DIR)
        set(GPU_RUNTIME "${PERFUSE_HIP_LIB}" "-Wl,-rpath,${HIP_LIB_DIR}")
    else()
        set(GPU_RUNTIME "${PERFUSE_HIP_LIB}" "-Wl,-rpath,${HIP_LIB_DIR}:${HIPBLASLT_LIB_DIR}")
    endif()
    set(GPU_BLASLT_LIB "${PERFUSE_HIPBLASLT_LIB}")
else()
    if(NOT DEFINED CUDA_ROOT)
        message(FATAL_ERROR "Please pass -DCUDA_ROOT=/path/to/cuda (containing include/ and lib/)")
    endif()

    if(NOT DEFINED CUDA_ARCH)
        set(CUDA_ARCH "sm_89")
    endif()

    find_program(CLANGXX_BIN clang++ REQUIRED)
    set(GPU_COMPILER "${CLANGXX_BIN}")
    find_library(PERFUSE_CUDART_LIB NAMES cudart libcudart.so.13 libcudart.so.12 PATHS "${CUDA_ROOT}/lib" "${CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)
    find_library(PERFUSE_CUBLASLT_LIB NAMES cublasLt libcublasLt.so.13 libcublasLt.so.12 PATHS "${CUDA_ROOT}/lib" "${CUDA_ROOT}/lib64" NO_DEFAULT_PATH REQUIRED)

    set(NVJPEG_ROOT "${CUDA_ROOT}" CACHE PATH "Root of nvJPEG (optional for text-only builds)")
    find_path(NVJPEG_INCLUDE_DIR nvjpeg.h HINTS "${NVJPEG_ROOT}/include")
    find_library(NVJPEG_LIBRARY NAMES nvjpeg libnvjpeg.so.13 libnvjpeg.so.12 HINTS "${NVJPEG_ROOT}/lib" "${NVJPEG_ROOT}/lib64")
    if(NVJPEG_INCLUDE_DIR AND NVJPEG_LIBRARY)
        get_filename_component(NVJPEG_LIB_DIR "${NVJPEG_LIBRARY}" DIRECTORY)
        set(VISION_FLAGS "-pthread" "-DPERFUSE_NVJPEG" "-I${NVJPEG_INCLUDE_DIR}")
        set(VISION_LIBS "${NVJPEG_LIBRARY}" "-Wl,-rpath,${NVJPEG_LIB_DIR}")
        message(STATUS "CUDA image input enabled with ${NVJPEG_LIBRARY}")
    else()
        message(STATUS "Building text-only CUDA backend (set NVJPEG_ROOT to enable images)")
    endif()

    set(GPU_LANG_FLAG -x cuda)
    set(GPU_FLAGS -std=c++17 -O3 "--cuda-gpu-arch=${CUDA_ARCH}" "--cuda-path=${CUDA_ROOT}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${CUDA_ROOT}/include")
    if(CUDA_ARCH STREQUAL "sm_89")
        list(APPEND GPU_FLAGS -DPERFUSE_SM89)
    endif()
    set(GPU_ARCH_LABEL "${CUDA_ARCH}")
    set(GPU_RUNTIME "${PERFUSE_CUDART_LIB}" "-Wl,-rpath,${CUDA_ROOT}/lib:${CUDA_ROOT}/lib64")
    set(GPU_BLASLT_LIB "${PERFUSE_CUBLASLT_LIB}")
endif()

if(VISION_FLAGS)
    find_path(LIBPNG_INCLUDE_DIR png.h)
    find_library(LIBPNG_LIBRARY NAMES png16 png)
    find_path(LIBWEBP_INCLUDE_DIR webp/decode.h)
    find_library(LIBWEBP_LIBRARY NAMES webp)
    foreach(codec IN ITEMS PNG WEBP)
        if(LIB${codec}_INCLUDE_DIR AND LIB${codec}_LIBRARY)
            list(APPEND VISION_FLAGS "-DPERFUSE_LIB${codec}" "-I${LIB${codec}_INCLUDE_DIR}")
            list(APPEND VISION_LIBS "${LIB${codec}_LIBRARY}")
            message(STATUS "${codec} image decode enabled with ${LIB${codec}_LIBRARY}")
        endif()
    endforeach()
endif()

set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/libperfuse_cuda_ops.so")

add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -fPIC -shared -Wl,-soname,libperfuse_cuda_ops.so
        ${VISION_FLAGS} -MMD -MF "${OUT_SO}.d"
        ${GPU_LANG_FLAG} "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        -x none ${GPU_RUNTIME} "${GPU_BLASLT_LIB}" ${VISION_LIBS}
        -o "${OUT_SO}"
    DEPENDS perfuse_cuda_ops.cu "${CMAKE_BINARY_DIR}/CMakeCache.txt"
    DEPFILE "${OUT_SO}.d"
    VERBATIM
    COMMENT "Compiling libperfuse_cuda_ops.so (${GPU_ARCH_LABEL})"
)

add_custom_target(perfuse_cuda_ops ALL DEPENDS "${OUT_SO}")

# Release builds link the backend into the Blood executable.
add_custom_target(perfuse_cuda_archive
    COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -fPIC ${VISION_FLAGS}
        ${GPU_LANG_FLAG} -c "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu" -o ops.o
    COMMAND "${CMAKE_AR}" rcs libperfuse_cuda_ops.a ops.o
    VERBATIM
)

function(add_gpu_test name)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_${name}.cu")
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_${name}")
    add_custom_command(
        OUTPUT "${bin}"
        COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -Wall -Wextra -MMD -MF "${bin}.d"
            ${GPU_LANG_FLAG} "${src}" -x none ${GPU_RUNTIME} ${ARGN}
            "-Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}" -o "${bin}"
        DEPENDS "${src}" ${ARGN} "${CMAKE_BINARY_DIR}/CMakeCache.txt"
        DEPFILE "${bin}.d"
        VERBATIM
    )
    add_custom_target("check_${name}" DEPENDS "${bin}")
endfunction()

add_gpu_test(q5_k)
add_gpu_test(logit_mask)
add_gpu_test(dflash2 "${GPU_BLASLT_LIB}")
foreach(name IN ITEMS fitq qwen4_kv moe_cache moe_prefetch speculative state_cache xasr concurrent prefix pooling grouped_prefill)
    add_gpu_test(${name} "${OUT_SO}")
endforeach()

if(PERFUSE_ROCM)
    add_gpu_test(glm5_hc)
    add_gpu_test(glm5_kda)
    add_gpu_test(glm5_mla)
    add_gpu_test(glm5_index)
    add_gpu_test(glm5_checkpoint "${GPU_BLASLT_LIB}")
    add_gpu_test(glm5_exl3 "${GPU_BLASLT_LIB}")
    add_gpu_test(glm5_moe "${GPU_BLASLT_LIB}")
    add_gpu_test(glm5_uma "${GPU_BLASLT_LIB}")
endif()
