cmake_minimum_required(VERSION 3.20)
project(perfuse_torch_shim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED TORCH_ROOT)
    message(FATAL_ERROR "Please pass -DTORCH_ROOT=/path/to/torch (containing include/ and lib/)")
endif()

add_library(perfuse_torch_shim SHARED
    perfuse_torch_shim.cpp
)

target_include_directories(perfuse_torch_shim PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${TORCH_ROOT}/include
    ${TORCH_ROOT}/include/torch/csrc/api/include
)

target_link_directories(perfuse_torch_shim PRIVATE
    ${TORCH_ROOT}/lib
)

# Keep libtorch_cuda linked even without direct CUDA symbol references so static CUDA hooks register.
target_link_libraries(perfuse_torch_shim PRIVATE
    -Wl,--no-as-needed
    torch
    torch_cuda
    torch_cpu
    c10_cuda
    c10
    -Wl,--as-needed
)

set(_rpaths "${TORCH_ROOT}/lib")
if(DEFINED CUDA_LIB_DIR AND NOT "${CUDA_LIB_DIR}" STREQUAL "")
    list(APPEND _rpaths "${CUDA_LIB_DIR}")
    target_link_directories(perfuse_torch_shim PRIVATE "${CUDA_LIB_DIR}")
endif()
string(REPLACE ";" ":" _rpath_str "${_rpaths}")

set_target_properties(perfuse_torch_shim PROPERTIES
    BUILD_RPATH "${_rpath_str}"
    INSTALL_RPATH "${_rpath_str}"
)
