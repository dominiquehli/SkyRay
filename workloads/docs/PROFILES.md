# Build profiles

The reference build uses GNU Make Timing and GNU Make Diagnostic.
CMake Release provides an independent reproduction build. Each invocation
requires a new destination. Keep the two binary directories separate.
The default build at the repository root is an interactive build.

## Environment

The tested environment uses Fedora 44, GNU C++ 16.2.1, GNU Make 4.4.1,
CMake 4.4.2, CUDA Toolkit 13.5.79, OptiX SDK 9.1 headers, NVIDIA driver
620.85.02, RTX 4000 Ada Generation and a Xeon w7-2495X. The scripts use
Python 3.11 or newer, Linux taskset, OpenMP, Git and GNU binutils. The
verification environment uses Python 3.14.11 and Matplotlib 3.10.7.
See the [data dependencies](DATA.md) for reconstruction.

Set `CUDA_HOME` and `OPTIX_ROOT` to the toolkit and SDK directories on
your machine. The SDK directory must contain `include/optix.h`.
Run the following Bash commands from the repository root.

```bash
set -eo pipefail
export CUDA_HOME OPTIX_ROOT
export CXX="${CXX:-$(command -v g++)}" CCACHE_DISABLE=1
export NVCC="$CUDA_HOME/bin/nvcc" CUDAHOSTCXX="$CXX"
export CUDA_ARCH=89 SKYRAY_COMPUTE=75 OMP_DYNAMIC=FALSE CUDA_MODULE_LOADING=EAGER
export CUDA_VISIBLE_DEVICES=0 LC_ALL=C JOBS=6
X=workloads/experiments
mkdir -p build/logs
python3 -B "$X/build_profiles.py" make build/profiles-make 2>&1 | tee build/logs/make.log
python3 -B "$X/build_profiles.py" cmake build/profiles-cmake 2>&1 | tee build/logs/cmake.log
make -j2 SkyCube oracle SKYRAY_PROFILE=timing SKYALIGN_ASSERTIONS=1 \
  BIN="$PWD/build/checked/bin" BUILD="$PWD/build/checked/obj" 2>&1 | tee build/logs/assert.log
```

Append `timing` or `diagnostic` to a build_profiles command to build a single
profile. The output path is `BUILD_ROOT/PROFILE/native/bin`. There are
37 reference operator executables, SkyRay, synthdata and skyline-oracle per
profile. The additional skyray-embed program is a build helper. SkyBench
instantiates four methods at seven widths. The other nine references are
four SDI variants, two BSkyTree variants, SkyCell and both SkyAlign variants.

Both systems use C++17 and optimized Release code. CUDA machine code targets
the selected GPU architecture. OptiX uses separately generated PTX with
the configured virtual architecture and flush-to-zero disabled. The SIMD
operators keep their host ISA flags. The generator and Oracle use
`-fno-fast-math -ffp-contract=off`. The two SkyAlign builds use independent
include roots and relocatable device code. Make uses NVCC for the mixed
translation units. CMake compiles host-only helper units with the C++
compiler. SkyCell uses Thrust and extended CUDA lambdas.

Both versions of SkyAlign use the same Release assertion settings.
`NDEBUG` controls ordinary assertions. `_GLIBCXX_ASSERTIONS` independently
enables libstdc++ container checks. The extra checked Make build enables
both SkyAlign container checks while retaining Release optimization.
CMake offers `-DSKYALIGN_ASSERTIONS=ON` for the same purpose. Never use
the assertion build as a source of measured results.

Only the Timing build supplies the three primary elapsed times. It excludes
the diagnostic OpenMP observer, detailed timers and diagnostic counters.
Data-dependent algorithm feedback remains in place. The point-batch path
uses elapsed time to choose a subsequent batch. Diagnostic builds report
separate stages. Only Diagnostic and a positive bundle accept the grouped
`--check-tiles` audit. A successful audit emits `tiles_checked=1`.
The optional `controls.py` helper builds a separate Diagnostic executable
from verified unmodified sources. It does not change the comparison
matrix.


The `skyalign` and `skyalign-improved` targets compile separate code and
include roots under `references/SkyCube/src` and
`references/SkyCube/improved/src`. Both retain the same Release flags.
The two SkyRay profiles use identical refinement and sample decisions.
Diagnostic reports `bytes_uniform` separately from `bytes_masks` and
`bytes_tile_hits`. Only the latter two describe the bitmaps.
