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
    find_library(LIBJPEG_LIBRARY NAMES jpeg turbojpeg)
    if(LIBJPEG_INCLUDE_DIR AND LIBJPEG_LIBRARY)
        set(VISION_FLAGS "-pthread" "-DPERFUSE_LIBJPEG" "-I${LIBJPEG_INCLUDE_DIR}")
        set(VISION_LIBS "${LIBJPEG_LIBRARY}")
        find_path(LIBPNG_INCLUDE_DIR png.h)
        find_library(LIBPNG_LIBRARY NAMES png16 png)
        if(LIBPNG_INCLUDE_DIR AND LIBPNG_LIBRARY)
            list(APPEND VISION_FLAGS "-DPERFUSE_LIBPNG" "-I${LIBPNG_INCLUDE_DIR}")
            list(APPEND VISION_LIBS "${LIBPNG_LIBRARY}")
            message(STATUS "ROCm PNG image decode enabled with ${LIBPNG_LIBRARY}")
        endif()
        find_path(LIBWEBP_INCLUDE_DIR webp/decode.h)
        find_library(LIBWEBP_LIBRARY NAMES webp)
        if(LIBWEBP_INCLUDE_DIR AND LIBWEBP_LIBRARY)
            list(APPEND VISION_FLAGS "-DPERFUSE_LIBWEBP" "-I${LIBWEBP_INCLUDE_DIR}")
            list(APPEND VISION_LIBS "${LIBWEBP_LIBRARY}")
            message(STATUS "ROCm WebP image decode enabled with ${LIBWEBP_LIBRARY}")
        endif()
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
        find_path(LIBPNG_INCLUDE_DIR png.h)
        find_library(LIBPNG_LIBRARY NAMES png16 png)
        if(LIBPNG_INCLUDE_DIR AND LIBPNG_LIBRARY)
            list(APPEND VISION_FLAGS "-DPERFUSE_LIBPNG" "-I${LIBPNG_INCLUDE_DIR}")
            list(APPEND VISION_LIBS "${LIBPNG_LIBRARY}")
            message(STATUS "CUDA PNG image decode enabled with ${LIBPNG_LIBRARY}")
        endif()
        find_path(LIBWEBP_INCLUDE_DIR webp/decode.h)
        find_library(LIBWEBP_LIBRARY NAMES webp)
        if(LIBWEBP_INCLUDE_DIR AND LIBWEBP_LIBRARY)
            list(APPEND VISION_FLAGS "-DPERFUSE_LIBWEBP" "-I${LIBWEBP_INCLUDE_DIR}")
            list(APPEND VISION_LIBS "${LIBWEBP_LIBRARY}")
            message(STATUS "CUDA WebP image decode enabled with ${LIBWEBP_LIBRARY}")
        endif()
        message(STATUS "CUDA image input enabled with ${NVJPEG_LIBRARY}")
    else()
        message(STATUS "Building text-only CUDA backend (set NVJPEG_ROOT to enable images)")
    endif()

    set(GPU_LANG_FLAG -x cuda)
    set(GPU_FLAGS -std=c++17 -O3 "--cuda-gpu-arch=${CUDA_ARCH}" "--cuda-path=${CUDA_ROOT}"
        "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${CUDA_ROOT}/include")
    if(CUDA_ARCH STREQUAL "sm_89")
        list(APPEND GPU_FLAGS -DPERFUSE_SM89)
    elseif(CUDA_ARCH STREQUAL "sm_120")
        list(APPEND GPU_FLAGS -DPERFUSE_SM120)
    endif()
    set(GPU_ARCH_LABEL "${CUDA_ARCH}")
    set(GPU_RUNTIME "${PERFUSE_CUDART_LIB}" "-Wl,-rpath,${CUDA_ROOT}/lib:${CUDA_ROOT}/lib64")
    set(GPU_BLASLT_LIB "${PERFUSE_CUBLASLT_LIB}")
endif()

set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/libperfuse_cuda_ops.so")

add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -fPIC -shared -Wl,-soname,libperfuse_cuda_ops.so
        ${VISION_FLAGS}
        ${GPU_LANG_FLAG} "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        -x none ${GPU_RUNTIME} "${GPU_BLASLT_LIB}" ${VISION_LIBS}
        -o "${OUT_SO}"
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/gpu_compat.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/xasr_native.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/xasr_fbank.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/xasr_encoder.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/xasr_stream.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/xasr_decoder.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/cublaslt_plan.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fp8_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/logit_mask.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/philox.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/sampling.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/speculative.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/speculative_graph.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/draft_linear.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/eagle.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/eagle_rounds.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/linear.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/lora.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_codec.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_routed_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_grouped.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_head.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_mtp_head.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_materialize.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/fitq_load.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/exl3.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/exl3_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/exl3_wide_verify.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/attention.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/stable_gemm.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/bf16_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/dense_kv.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_attn.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_int8.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_prefetch.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_kv.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/sparse_index.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/tiered_slot_cache.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/tiered_prefetch.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/grouped_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_cache.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_offload.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_grouped_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_ple_table.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_rounds.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_mtp.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_hc.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_kda.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_mla.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/glm5_moe.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_hc_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_common.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_wide.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/mma.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mma.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mma_amd.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_gdn_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_hc_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_int8_prefill.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mtp_head.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mtp.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_ngram.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/speculative_proposer.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mtp_rounds.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_dflash2.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_dflash2_rounds.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/kv_transfer.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/state_cache.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/q5_k.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cohere.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cohere_mel.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cohere_encoder.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cohere_decoder.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/vision.cuh"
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

set(CUDA_TEST_COMMON "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/cuda_test_common.cuh")

function(add_perfuse_cuda_standalone_test name)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_${name}.cu")
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_${name}")
    set(deps "${src}" "${CUDA_TEST_COMMON}" "${CMAKE_CURRENT_SOURCE_DIR}/gpu_compat.cuh")
    foreach(hdr IN LISTS ARGN)
        list(APPEND deps "${CMAKE_CURRENT_SOURCE_DIR}/${hdr}")
    endforeach()
    add_custom_command(
        OUTPUT "${bin}"
        COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -Wall -Wextra ${GPU_LANG_FLAG} "${src}"
            -x none ${GPU_RUNTIME} -o "${bin}"
        DEPENDS ${deps}
        VERBATIM
    )
    add_custom_target("check_${name}" DEPENDS "${bin}")
endfunction()

add_perfuse_cuda_standalone_test(q5_k q5_k.cuh)
add_perfuse_cuda_standalone_test(logit_mask logit_mask.cuh philox.cuh sampling.cuh)

function(add_perfuse_cuda_so_test name)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_${name}.cu")
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_${name}")
    set(deps "${src}" "${CUDA_TEST_COMMON}" "${CMAKE_CURRENT_SOURCE_DIR}/gpu_compat.cuh" "${OUT_SO}")
    foreach(hdr IN LISTS ARGN)
        list(APPEND deps "${CMAKE_CURRENT_SOURCE_DIR}/${hdr}")
    endforeach()
    add_custom_command(
        OUTPUT "${bin}"
        COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -Wall -Wextra ${GPU_LANG_FLAG} "${src}"
            -x none ${GPU_RUNTIME} "${OUT_SO}" "-Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}"
            -o "${bin}"
        DEPENDS ${deps}
        VERBATIM
    )
    add_custom_target("check_${name}" DEPENDS "${bin}")
endfunction()

add_perfuse_cuda_so_test(fitq
    fitq_codec.cuh fitq.cuh fitq_small.cuh fitq_prefill.cuh fitq_grouped.cuh fitq_routed_small.cuh
    fitq_head.cuh fitq_mtp_head.cuh fitq_materialize.cuh qwen4_moe_common.cuh mma.cuh qwen4_mma.cuh qwen4_mma_amd.cuh qwen4_ple_table.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(qwen4_kv
    sparse_index.cuh qwen4_kv.cuh tiered_slot_cache.cuh tiered_prefetch.cuh grouped_prefill.cuh mma.cuh qwen4_mma.cuh qwen4_mma_amd.cuh qwen4_attn.cuh qwen4_ngram.cuh speculative_graph.cuh)
add_perfuse_cuda_so_test(moe_cache
    qwen4_moe_cache.cuh tiered_slot_cache.cuh qwen4_kv.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(moe_prefetch
    qwen4_moe_prefetch.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(speculative
    philox.cuh sampling.cuh qwen4_ngram.cuh speculative_proposer.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(state_cache
    ../../../tests/cuda_safetensors.cuh kv_transfer.cuh state_cache.cuh sparse_index.cuh qwen4_kv.cuh tiered_slot_cache.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(xasr perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(concurrent ../../../tests/cuda_synthetic_qwen4.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(prefix perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(pooling perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(grouped_prefill ../../../tests/cuda_synthetic_qwen4.cuh qwen4_grouped_prefill.cuh qwen4_offload.cuh tiered_slot_cache.cuh perfuse_cuda_ops.h)

set(DFLASH2_TEST "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_dflash2.cu")
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2"
    COMMAND "${GPU_COMPILER}" ${GPU_FLAGS} -Wall -Wextra ${GPU_LANG_FLAG} "${DFLASH2_TEST}"
        -x none ${GPU_RUNTIME} "${GPU_BLASLT_LIB}"
        -o "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2"
    DEPENDS "${DFLASH2_TEST}" "${CUDA_TEST_COMMON}" "${CMAKE_CURRENT_SOURCE_DIR}/gpu_compat.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/cuda_safetensors.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_dflash2.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cublaslt_plan.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/philox.cuh"
    VERBATIM
)
add_custom_target(check_dflash2 DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2")
