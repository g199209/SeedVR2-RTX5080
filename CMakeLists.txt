cmake_minimum_required(VERSION 3.25)
project(seedvr2 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# CMake 4.1 predates nvcc 13.3's CUDA C++23 support.
set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION "-std=c++23")
set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 120)

find_package(CUDAToolkit 13.3 REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(AV REQUIRED IMPORTED_TARGET libavformat>=63 libavcodec>=63 libavutil>=61)
find_path(JSON_INCLUDE yyjson.h REQUIRED)
find_library(JSON_LIBRARY yyjson REQUIRED)
find_library(CUDNN_LIBRARY cudnn PATHS "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}" NO_DEFAULT_PATH REQUIRED)
set(CMAKE_BUILD_RPATH "/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE};${CUDAToolkit_LIBRARY_DIR}")

include(FetchContent)
FetchContent_Declare(cutlass_headers
    URL https://codeload.github.com/NVIDIA/cutlass/tar.gz/refs/tags/v4.9.0
    URL_HASH SHA256=9d64fe4f29d02b040ee43907b20710e2951c75a9e42c0353fff3428d160ed3a5
    SOURCE_SUBDIR headers_only)
FetchContent_MakeAvailable(cutlass_headers)

add_library(seedvr_core STATIC
    src/weights.cpp src/gpu.cu src/device_budget.cu
    src/vae.cu src/conv.cu src/expand.cu src/winograd.cu src/winograd6.cu
    src/quant.cu src/int8_gemm.cu src/dit.cu src/sdpa.cu src/flash.cu
    src/video.cpp src/image.cu src/pipeline.cu)
target_include_directories(seedvr_core PUBLIC src PRIVATE ${JSON_INCLUDE})
target_include_directories(seedvr_core SYSTEM PRIVATE
    ${cutlass_headers_SOURCE_DIR}/include
    ${cutlass_headers_SOURCE_DIR}/examples/41_fused_multi_head_attention)
target_compile_options(seedvr_core PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
target_link_libraries(seedvr_core PUBLIC
    CUDA::cudart CUDA::nvml CUDA::cublas CUDA::cublasLt ${CUDNN_LIBRARY} ${JSON_LIBRARY} PkgConfig::AV)

add_executable(seedvr2 src/main.cpp)
target_link_libraries(seedvr2 PRIVATE seedvr_core)
foreach(tool IN ITEMS validate_vae validate_dit validate_resize validate_fp4 bench_vae bench_roofline bench_nvfp4_gemm)
    add_executable(${tool} EXCLUDE_FROM_ALL tests/${tool}.cu)
    target_link_libraries(${tool} PRIVATE seedvr_core)
endforeach()

add_executable(validate_budget EXCLUDE_FROM_ALL tests/validate_budget.cpp)
target_include_directories(validate_budget PRIVATE src)
