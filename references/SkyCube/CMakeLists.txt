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


set_source_files_properties(improved/bench.cpp PROPERTIES LANGUAGE CUDA)
add_executable(skyalign-improved improved/bench.cpp improved/src/utilities/kernels.cu
  improved/src/utilities/gpu_utilities.cpp)
target_include_directories(skyalign-improved PRIVATE ../../include improved/src)
target_link_libraries(skyalign-improved PRIVATE CUDA::cudart)
set_target_properties(skyalign-improved PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED YES CXX_STANDARD 17)

option(SKYALIGN_ASSERTIONS "Enable libstdc++ bounds checks for both SkyAlign targets" OFF)
if(SKYALIGN_ASSERTIONS)
  foreach(target skyalign skyalign-improved)
    target_compile_definitions(${target} PRIVATE _GLIBCXX_ASSERTIONS)
  endforeach()
endif()
