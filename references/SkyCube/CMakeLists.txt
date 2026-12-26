cmake_minimum_required(VERSION 3.18)
include(../../src/outputs.cmake)
project(SkyAlign LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
set_source_files_properties(bench.cpp PROPERTIES LANGUAGE CUDA)
add_executable(skyalign bench.cpp src/utilities/kernels.cu
  src/utilities/gpu_utilities.cpp)
target_include_directories(skyalign PRIVATE ../../include src)
target_link_libraries(skyalign PRIVATE CUDA::cudart)
set_target_properties(skyalign PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED YES CXX_STANDARD 17)
