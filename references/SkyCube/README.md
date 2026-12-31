# SkyCube

Template Skycube 1.0 by Darius Šidlauskas, Sean Chester and Kenneth S. Bøgh.
Bøgh et al., [SkyAlign](https://doi.org/10.1007/s00778-016-0438-1).
See [LICENSE.md](LICENSE.md).

[Upstream source](https://github.com/sean-chester/skycube-templates/tree/3cbfd67205cd76bcb7e2f5a1012f8cfa71a464a0) at `3cbfd67205cd76bcb7e2f5a1012f8cfa71a464a0`
([download ZIP](https://codeload.github.com/sean-chester/skycube-templates/zip/3cbfd67205cd76bcb7e2f5a1012f8cfa71a464a0)).
Archive SHA-256: `ca364b34e361b80b1a8688c2ee808f15e714ed04a1b6e7c064f79abf628f3df5`.

Build both operators with `make SkyCube` or the two CMake targets
`skyalign` and `skyalign-improved`. Both accept
`INPUT --input-type binary32 --threads 1 --output IDS`. Build Time includes
allocation, registration, upload and unregistration. Query Time includes
pruning, partitioning and complete original ID materialization.

## Source modifications

The source files in this directory already incorporate the modifications described below. The accompanying patches are provided for inspection and reconstruction from the original source code.

**SkyAlign** uses the upstream 1–20D templates, 16-bit intermediate masks,
original reduction seed and pitched rows. The adapter adds dispatch,
checked CUDA calls and diagnostic events. Three bounds checks guard the
upstream traversal. It returns immediately if max pruning leaves no rows,
checks the partition index before reading the current mask and reads the
next mask only when another partition exists. The CUDA kernels are unchanged.

The original reduction starts at `10000.0f`. If every coordinate of every
row exceeds this value, pruning can remove all rows and return an empty
result. The 16-bit intermediate masks also discard upper partition bits
in dimensions 17–20.

The original kernel also overwrites row IDs as deletion markers while
peers may still read those slots. The concurrent accesses are retained.
The [chain](../../workloads/validation/fixtures/skyalign_chain.csv)
and high-axis inputs exercise these paths. A matching output does not rule
out a race. On [the extreme-coordinate case](../../workloads/validation/fixtures/over_10000.csv)
the bounded original returned no rows while the reference contained 0 and 2.
Both targets use the same release assertion policy. Set `SKYALIGN_ASSERTIONS=1`
in Make or `-DSKYALIGN_ASSERTIONS=ON` in CMake for a separate checked build.

**SkyAlign-Improved** is a separate implementation in [improved](improved/)
derived by this project from the same upstream 1–20D SkyAlign templates.
The 21–32D extension and the following corrections and optimizations
belong to this project. The two operators have independent executables
and separate result columns. The derivative uses 32-bit masks, wide offsets, an infinite minimum
seed and a bounded level traversal. Immutable row IDs and device-scope
atomic status words distinguish strict deletion from an extended candidate.
It uploads contiguous rows, compacts on the GPU and reuses a radix sort
workspace for exact quartiles. It sorts by level and mask, keeps the two
masks paired with the original ID, and skips impossible partitions using
the same subset predicate applied to 32 masks at once. Both versions use
max pruning, two-level partitioning and level-wise dominance tests.

Apply either patch independently at the upstream source root. The original
uses `src/`. For SkyAlign-Improved, put the independently patched `src/` in `improved/`.
Both use the separately supplied [stages.h](stages.h) and their own adapter.

Each patch covers modifications to the original algorithm sources only.
Benchmark adapters, supporting instrumentation and build configurations
are maintained separately.

[Original source patch](PATCH.diff) · [Improved source patch](PATCH.improved.diff)
