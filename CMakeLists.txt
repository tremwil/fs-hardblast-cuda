cmake_minimum_required(VERSION 4.0)

project(fs-hardblast LANGUAGES CUDA CXX)

find_package(CUDAToolkit REQUIRED)
enable_language(CUDA)

set(CMAKE_BUILD_TYPE Release)
set(CMAKE_CXX_FLAGS "-Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

add_executable(fs-hardblast src/main.cu)

target_compile_features(fs-hardblast PRIVATE cxx_std_20 cuda_std_20)
target_include_directories(fs-hardblast PRIVATE "/usr/local/cuda/include/cccl")
target_compile_options(fs-hardblast PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)
