cmake_minimum_required(VERSION 3.24)
project(quant_regress_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

set(LLAMA_CPP_DIR "$ENV{HOME}/llama.cpp" CACHE PATH "Path to llama.cpp checkout")
set(LLAMA_BUILD_BIN "${LLAMA_CPP_DIR}/build/bin")

find_package(CUDAToolkit REQUIRED)

add_library(quant_regress_core STATIC
    src/gguf_inspect.cpp
    src/kl_divergence.cu
    src/llama_runner.cpp
)

target_include_directories(quant_regress_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${LLAMA_CPP_DIR}/include
    ${LLAMA_CPP_DIR}/ggml/include
)

target_link_directories(quant_regress_core PUBLIC ${LLAMA_BUILD_BIN})
target_link_libraries(quant_regress_core PUBLIC
    llama
    ggml
    ggml-base
    CUDA::cudart
)

set_target_properties(quant_regress_core PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

# Standalone CLI executable
add_executable(quant-regress-gguf src/cli_main.cpp)
target_link_libraries(quant-regress-gguf PRIVATE quant_regress_core)
set_target_properties(quant-regress-gguf PROPERTIES
    BUILD_RPATH "${LLAMA_BUILD_BIN}"
    INSTALL_RPATH "${LLAMA_BUILD_BIN}"
)

# Python extension via pybind11
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE PYBIND11_RES
)
if(PYBIND11_RES EQUAL 0)
    list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_quant_regress_cuda src/bindings.cpp)
    target_link_libraries(_quant_regress_cuda PRIVATE quant_regress_core)
    set_target_properties(_quant_regress_cuda PROPERTIES
        BUILD_RPATH "${LLAMA_BUILD_BIN}"
        INSTALL_RPATH "${LLAMA_BUILD_BIN}"
    )
else()
    message(WARNING "pybind11 not found for ${Python3_EXECUTABLE}; skipping _quant_regress_cuda module")
endif()
