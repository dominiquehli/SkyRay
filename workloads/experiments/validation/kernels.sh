#!/usr/bin/env bash
# Standalone tests use their own launches and never change either operator.
set -euo pipefail
out=${1:?Expected an empty build directory}
root=$(cd "$(dirname "$0")/../../.." && pwd)
src="$root/references/SkyCube/improved"
mkdir -p "$out"
flags=(-std=c++17 -arch="sm_${CUDA_ARCH:-89}" -rdc=true -O3 -DNDEBUG -DSKYRAY_TIMING
       -ccbin="${CUDAHOSTCXX:-${CXX:-g++}}" -I"$src/src" -I"$src/src/utilities")
compiler=${NVCC:-${CUDA_HOME:-/usr/local/cuda}/bin/nvcc}
"$compiler" "${flags[@]}" -c "$src/src/utilities/kernels.cu" -o "$out/kernels.o"
"${CXX:-g++}" -std=c++17 -O3 -DNDEBUG -I"${CUDA_HOME:-/usr/local/cuda}/include" -c "$src/src/utilities/gpu_utilities.cpp" -o "$out/utility.o"
for test in mask_pitch levels;do
  "$compiler" "${flags[@]}" "$src/tests/$test.cu" "$out/kernels.o" "$out/utility.o" -o "$out/$test"
  "$out/$test"
done
