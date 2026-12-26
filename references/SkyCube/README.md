# SkyCube

Template Skycube 1.0 by Darius Šidlauskas, Sean Chester and Kenneth S. Bøgh.
Bøgh et al., [SkyAlign](https://doi.org/10.1007/s00778-016-0438-1). See LICENSE.md.

The standalone SkyAlign adapter issues one full-space query over finite binary32
coordinates. Dimensions 1–20 restore upstream dispatch. Dimensions 21–32
extend the same unrolled comparisons locally. Both partition levels use unsigned
32-bit masks. The minimum reduction starts at positive infinity. Guarded
partition accesses and wide pitched offsets cover boundaries.

Build with `make SkyCube` from the release root or the CMake `skyalign` target.
Use `skyalign INPUT --input-type binary32 --threads 1 --output IDS`.
Build Time includes registration, allocation, pitched upload and unregistration.
Query Time includes partitioning and complete original ID materialization.
The diagnostic build reports host stages separately. The timing build reports
the selected template as `compiled_d` and only the three primary clocks.

See [source hashes](../sources.sha256).
