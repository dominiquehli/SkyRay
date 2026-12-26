# Timing and diagnostic builds

The normal Make and CMake targets keep their default behavior. To build both extra profiles from the release root, set CUDA_HOME, OPTIX_ROOT, CUDA_ARCH, CXX and CUDAHOSTCXX for the local toolchain. Choose a new output directory for each build system.

```sh
JOBS=6 python3 -B workloads/experiments/build_profiles.py cmake build/profiles-cmake
JOBS=6 python3 -B workloads/experiments/build_profiles.py make build/profiles-make
```

Append `timing` or `diagnostic` to build one profile. Never reuse a build tree for a different profile. The entry point refuses an existing profile directory. In either build system SKYRAY_PROFILE accepts default, timing or diagnostic. The wrapper supplies separate directories for all objects, static libraries, generated code, embedded PTX and executables. Each profile has 37 operator executables under `PROFILE/native/bin`, including SkyRay and the 36 reference executables. The same bin directory contains synthdata and the independent skyline-oracle. It takes FILE, input type, width and output path.

Only use timing executables for the Build, first Query and Total measurements. The three elapsed fields use milliseconds and share the same steady clock boundaries. The host input adapter runs after the start. The first query ends after materializing all original IDs on the host. Sorting for file output, formatting and verification follow the end timestamp. Optional deadlines still apply. The limit-free grouped and three-dimensional paths need no internal traversal duration. Point batches use the measured duration to choose the next batch, including for the aggregate methods. No time for a final batch is needed to choose a successor.

Both profiles identify themselves in their own output. Use `--check-tiles` only with a diagnostic executable and a positive bundle. A passing check returns `tiles_checked=1`. The optional counters generator is for separate diagnostics only. A timing build rejects its source. Detailed times and counts from diagnostic jobs must not enter timing aggregates.

Example with an existing binary32 file of at least four dimensions, from the CMake output.

```sh
build/profiles-cmake/timing/native/bin/skyray points.csv --method sample-selective --sample-size 256 --bundle 16 --projections 8 --output rt.ids
build/profiles-cmake/diagnostic/native/bin/skyray points.csv --method sample-selective --sample-size 256 --bundle 16 --projections 8 --check-tiles --output diagnostic.ids
cmp rt.ids diagnostic.ids
```

The example compares the original IDs returned by the timing and diagnostic builds. Compare both outputs against an independent CPU answer before using a result. The validation helpers under validation/ check full ID bytes, profile and operator identity, time boundaries, audit dimensions and plan resolution without running a formal batch.
