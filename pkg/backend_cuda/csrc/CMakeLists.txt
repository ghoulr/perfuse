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

set(OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/libperfuse_cuda_ops.so")
set(CUDA_FLAGS -std=c++17 -O3 "--cuda-gpu-arch=${CUDA_ARCH}" "--cuda-path=${CUDA_ROOT}"
    "-I${CMAKE_CURRENT_SOURCE_DIR}" "-I${CUDA_ROOT}/include")
if(CUDA_ARCH STREQUAL "sm_89")
    list(APPEND CUDA_FLAGS -DPERFUSE_SM89)
elseif(CUDA_ARCH STREQUAL "sm_120")
    list(APPEND CUDA_FLAGS -DPERFUSE_SM120)
endif()
set(CUDA_RUNTIME "${PERFUSE_CUDART_LIB}" "-Wl,-rpath,${CUDA_ROOT}/lib:${CUDA_ROOT}/lib64")

add_custom_command(
    OUTPUT "${OUT_SO}"
    COMMAND "${CLANGXX_BIN}" ${CUDA_FLAGS} -fPIC -shared -Wl,-soname,libperfuse_cuda_ops.so
        ${VISION_FLAGS}
        -x cuda "${CMAKE_CURRENT_SOURCE_DIR}/perfuse_cuda_ops.cu"
        -x none ${CUDA_RUNTIME} "${PERFUSE_CUBLASLT_LIB}" ${VISION_LIBS}
        -o "${OUT_SO}"
    DEPENDS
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
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_hc_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_common.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_small.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_moe_wide.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/mma.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_mma.cuh"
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
    COMMENT "Compiling libperfuse_cuda_ops.so (${CUDA_ARCH})"
)

add_custom_target(perfuse_cuda_ops ALL DEPENDS "${OUT_SO}")

set(CUDA_TEST_COMMON "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/cuda_test_common.cuh")

set(Q5_TEST "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_q5_k.cu")
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_q5_k"
    COMMAND "${CLANGXX_BIN}" ${CUDA_FLAGS} -Wall -Wextra -x cuda "${Q5_TEST}"
        -x none ${CUDA_RUNTIME} -o "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_q5_k"
    DEPENDS "${Q5_TEST}" "${CUDA_TEST_COMMON}" "${CMAKE_CURRENT_SOURCE_DIR}/q5_k.cuh"
    VERBATIM
)
add_custom_target(check_q5_k DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_q5_k")

function(add_perfuse_cuda_so_test name)
    set(src "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_${name}.cu")
    set(bin "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_${name}")
    set(deps "${src}" "${CUDA_TEST_COMMON}" "${OUT_SO}")
    foreach(hdr IN LISTS ARGN)
        list(APPEND deps "${CMAKE_CURRENT_SOURCE_DIR}/${hdr}")
    endforeach()
    add_custom_command(
        OUTPUT "${bin}"
        COMMAND "${CLANGXX_BIN}" ${CUDA_FLAGS} -Wall -Wextra -x cuda "${src}"
            -x none ${CUDA_RUNTIME} "${OUT_SO}" "-Wl,-rpath,${CMAKE_CURRENT_BINARY_DIR}"
            -o "${bin}"
        DEPENDS ${deps}
        VERBATIM
    )
    add_custom_target("check_${name}" DEPENDS "${bin}")
endfunction()

add_perfuse_cuda_so_test(fitq
    fitq_codec.cuh fitq.cuh fitq_small.cuh fitq_prefill.cuh fitq_grouped.cuh fitq_routed_small.cuh
    fitq_head.cuh fitq_mtp_head.cuh fitq_materialize.cuh qwen4_moe_common.cuh mma.cuh qwen4_mma.cuh qwen4_ple_table.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(qwen4_kv
    sparse_index.cuh qwen4_kv.cuh tiered_slot_cache.cuh tiered_prefetch.cuh grouped_prefill.cuh mma.cuh qwen4_mma.cuh qwen4_attn.cuh qwen4_ngram.cuh speculative_graph.cuh)
add_perfuse_cuda_so_test(moe_cache
    qwen4_moe_cache.cuh tiered_slot_cache.cuh qwen4_kv.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(moe_prefetch
    qwen4_moe_prefetch.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(speculative
    philox.cuh sampling.cuh qwen4_ngram.cuh speculative_proposer.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(logit_mask logit_mask.cuh philox.cuh sampling.cuh)
add_perfuse_cuda_so_test(state_cache
    ../../../tests/cuda_safetensors.cuh kv_transfer.cuh state_cache.cuh sparse_index.cuh qwen4_kv.cuh tiered_slot_cache.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(xasr perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(concurrent ../../../tests/cuda_synthetic_qwen4.cuh perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(prefix perfuse_cuda_ops.h)
add_perfuse_cuda_so_test(grouped_prefill ../../../tests/cuda_synthetic_qwen4.cuh qwen4_grouped_prefill.cuh qwen4_offload.cuh tiered_slot_cache.cuh perfuse_cuda_ops.h)

set(DFLASH2_TEST "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/test_cuda_dflash2.cu")
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2"
    COMMAND "${CLANGXX_BIN}" ${CUDA_FLAGS} -Wall -Wextra -x cuda "${DFLASH2_TEST}"
        -x none ${CUDA_RUNTIME} "${PERFUSE_CUBLASLT_LIB}"
        -o "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2"
    DEPENDS "${DFLASH2_TEST}" "${CUDA_TEST_COMMON}" "${CMAKE_CURRENT_SOURCE_DIR}/../../../tests/cuda_safetensors.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/qwen4_dflash2.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/cublaslt_plan.cuh"
        "${CMAKE_CURRENT_SOURCE_DIR}/philox.cuh"
    VERBATIM
)
add_custom_target(check_dflash2 DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/test_cuda_dflash2")
