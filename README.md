# SkyRay: Accelerating Skyline Queries with Hardware Ray Tracing

SkyRay computes exact skylines using NVIDIA hardware ray tracing. It minimizes all coordinates and returns zero-based input row IDs. Equal undominated rows retain their individual IDs.

The source is in `src/`, shared headers are in `include/`, and the synthetic data generator is in `workloads/syndata/`.

## Run a query

Pass a headerless CSV of finite numeric coordinates. The CLI detects the
width and uses the main experimental settings for binary32 input.

```sh
bin/skyray points.csv
```

| Input width | Method | Defaults |
| --- | --- | --- |
| 3 | Adaptive | `--sample-size 4096 --cutoff 64` |
| 4 and above | Sample-Selective with Grouped Ray Tracing | `--sample-size 256 --prune single --bundle 16 --projections 8 --refine` |

Both use seed 15485863. Explicit `--method adaptive` and
`--method sample-selective` select the same defaults. The input must have
at least three columns. An empty file defaults to the 3D method unless a
high-dimensional method or grouping option is supplied.

Explicit options take precedence. In Sample-Selective, `--bundle 0` selects
point traversal, which can be much slower on high-dimensional inputs.
`--sample-size 0` skips sampling. `--no-refine` disables the refinement
stage. Refinement defaults to on for single pruning and is incompatible
with the other pruning modes. To request the previous point configuration,
use `--method sample-selective --sample-size 4096 --bundle 0 --no-refine`.
For high-dimensional rank, double or IQR input, select a compatible method
explicitly, for example `--method selective --double`.

## C++ API input contract

Callers of both `SkyRay<T>::build` overloads must supply finite coordinates in
every dimension of every row. The same precondition applies to the low-level
SkyRay routines. NaNs and infinities are outside the contract. The library
does not check for them and provides no result guarantee for such inputs.
Signed zeros compare equal. Finite negative values, subnormals, repeated
coordinates and identical rows are supported. Shape, index and size checks
still apply. The CSV loader rejects non-finite fields during parsing.

### Adaptive and sample refinement

The C++ API retains its defaults of Sample-GPU with a sample cap of 4096,
seed 15485863, an Adaptive cutoff of 11 and refinement off. The CLI uses
the width-dependent settings above. CPU Floyd sampling
preserves draw order. If a completed prefix first has more than 96 skyline
points, Direct Adaptive recomputes the whole sample skyline on the GPU
using one warp per target. IQR keeps the CPU sweep. Only the final sample
skyline size determines the pruning branch. Values above the selected
cutoff use RT and all other sizes use CUDA. Both feed an exact OptiX
residual query. User-specified sizes, seeds and cutoffs remain available.

For float Direct Sample-Selective with single pruning, C++ callers
can enable refinement by setting `Options::refine` to true. Point and grouped queries
share the same front end. A positive bundle additionally enables grouped
geometry and exact uniform-tile verification. A zero sample skips both
witness stages. Supplied-sample audits are incompatible with refinement.
Only Diagnostic with a positive bundle supports `--check-tiles`.

## Requirements

Building SkyRay requires a C++17 compiler, CUDA Toolkit with NVCC, the OptiX SDK, and CMake 3.18 or newer or GNU Make. Running it requires a compatible NVIDIA GPU and driver with OptiX support. The synthetic data generator requires a C++17 compiler.

Set `CUDA_HOME` and `OPTIX_ROOT` to the installed toolkit and SDK. The examples use GPU architecture 89. Select the architecture supported by your GPU.

## Build

From the release root, using CMake:

```sh
export CUDA_HOME
export OPTIX_ROOT
cmake -S . -B build/cmake -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DOPTIX_ROOT="$OPTIX_ROOT"
cmake --build build/cmake --parallel
```

Alternatively, compile directly with Make:

```sh
export CUDA_HOME
export OPTIX_ROOT
make -j4 CUDA_ARCH=89
```

Both builds place `skyray` and `synthdata` in `bin/` by default. Make accepts `BIN`, `BUILD`, `CXX`, `NVCC`, `CUDAHOSTCXX`, `CUDA_LIBDIR`, `OPTIX_INCLUDE`, `CUDA_ARCH`, `SKYRAY_COMPUTE` and `HOST_FLAGS`. CMake accepts `CMAKE_RUNTIME_OUTPUT_DIRECTORY`, `CMAKE_CUDA_HOST_COMPILER`, `SKYRAY_COMPUTE` and `SKYRAY_HOST_FLAGS`.

## Generate data and run

The generator writes headerless CSV to standard output. It supports the `UI`, `CO` and `AC` distributions and `double`, `float`, `int64`, `int32` and `int16` representations.

```sh
bin/synthdata UI 3 1000000 float > points.csv
bin/skyray points.csv --output first.ids --warm-output retained.ids
```

The second command runs the first query and a fresh query on the retained index. Each ID file contains one original row ID per line. The default 3D method is Adaptive using binary32 Direct Encoding. Run `bin/skyray --help` for method and input options. The generator's [batch script](workloads/syndata/gen.sh) produces the specified matrix of synthetic datasets under `workloads/syndata/<precision>/`.

## Code and licensing

The [project license](LICENSE) applies to the first-party code. The author-maintained
SDI implementations are in [references/SDI](references/SDI/). External operators
retain their original authorship and applicable terms. See the source notes for
[BSkyTree](references/BSkyTree/README.md), [SkyBench](references/SkyBench/README.md),
[SkyCell](references/SkyCell/README.md) and [SkyCube](references/SkyCube/README.md).
SkyAlign-Improved is a separate local derivative. Upstream limitations are documented
per project. A failed ID comparison never enters timing statistics.

## Reproduce the experiments

Run `make replay` from the repository root with Python 3.11 or newer.
It checks the six included [measurement files](workloads/measurements/),
reconstructs `results/SkyRay_RUNS_FINAL.csv` and verifies the output digest.
Offline replay requires no compiler, GPU, network or original datasets.
Use `make figures` with Matplotlib to render the combined report in a
fresh directory.

The [experiment scripts](workloads/experiments/), [registry and CSV schema](workloads/registry/),
[validation sources and fixtures](workloads/validation/) and
[measurement records](workloads/measurements/) are separate directories.

For new measurements, follow [the collection instructions](workloads/docs/README.md#collect-new-measurements).
The full matrix includes 24-thread parallel CPU workloads and requires
24 distinct physical CPU cores. New measurements retain their own elapsed
times, binary identities and failure outcomes.

Follow the [experiment guide](workloads/docs/README.md) for the five-process
protocol, [input preparation](workloads/docs/DATA.md), [build profiles](workloads/docs/PROFILES.md)
and [verification](workloads/docs/VALIDATION.md). To inspect the synthetic
configuration matrix without running any solver, use
`python3 -B workloads/experiments/benchmark.py --full --dry-run`.

The formal 3D arguments are `--method adaptive --sample-size 4096 --seed 15485863 --cutoff 64`.
Grouped Ray Tracing uses `--method sample-selective --sample-size 256 --seed 15485863 --prune single --bundle 16 --projections 8 --refine`.
Both use `--threads 1 --input-type binary32` and Direct Encoding.
