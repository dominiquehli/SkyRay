# SkyRay: Accelerating Skyline Queries with Hardware Ray Tracing

SkyRay computes exact skylines using NVIDIA hardware ray tracing. It minimizes all coordinates and returns zero-based input row IDs. Equal undominated rows retain their individual IDs.

The source is in `src/`, shared headers are in `include/`, and the synthetic data generator is in `workloads/syndata/`.

## Requirements

Building SkyRay requires a C++17 compiler, CUDA Toolkit with NVCC, the OptiX SDK, and CMake 3.18 or newer or GNU Make. Running it requires a compatible NVIDIA GPU and driver with OptiX support. The synthetic data generator requires a C++17 compiler.

Set `CUDA_HOME` and `OPTIX_ROOT` to the installed toolkit and SDK. The examples use GPU architecture 89. Select the architecture supported by your GPU.

## Build

From the release root, using CMake:

```sh
export CUDA_HOME=/path/to/cuda
export OPTIX_ROOT=/path/to/optix-sdk
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DOPTIX_ROOT="$OPTIX_ROOT"
cmake --build build/cmake --parallel
```

Alternatively, compile directly with Make:

```sh
export CUDA_HOME=/path/to/cuda
export OPTIX_ROOT=/path/to/optix-sdk
make -j4 CUDA_ARCH=89
```

Both builds place `skyray` and `synthdata` in `bin/` by default. Make accepts `BIN`, `BUILD`, `CXX`, `NVCC`, `CUDAHOSTCXX`, `CUDA_LIBDIR`, `OPTIX_INCLUDE`, `CUDA_ARCH`, `SKYRAY_COMPUTE` and `HOST_FLAGS`. CMake accepts `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, `CMAKE_CUDA_HOST_COMPILER`, `SKYRAY_COMPUTE` and `SKYRAY_HOST_FLAGS`.

## Generate data and run

The generator writes headerless CSV to standard output. It supports the `UI`, `CO` and `AC` distributions and `double`, `float`, `int64`, `int32` and `int16` representations.

```sh
bin/synthdata UI 3 1000000 float > points.csv
bin/skyray points.csv --output first.ids --warm-output retained.ids
```

The second command runs the first query and a fresh query on the retained index. Each ID file contains one original row ID per line. The default method for three-dimensional data is Sample-GPU using binary32 Direct Encoding. Run `bin/skyray --help` for method and input options. The generator's [batch script](workloads/syndata/gen.sh) produces the specified matrix of synthetic datasets under `workloads/syndata/<precision>/`.

## License

See [LICENSE](LICENSE).

## Reproduce the benchmark

Follow the [experiment instructions](workloads/experiments/README.md) to select the GPU architecture and run
`make -j6 reproduce-quick`. The two inputs are generated on demand. Use
`python3 workloads/experiments/benchmark.py --full --dry-run` to inspect the full schedule.

See [Timing and diagnostic builds](workloads/experiments/PROFILES.md) for the isolated Release targets and field contracts.
