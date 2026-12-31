# SkyCell

Chuanwen Li, Yu Gu, Jianzhong Qi and Ge Yu, [SkyCell](https://arxiv.org/abs/2107.09993).

[Upstream source](https://github.com/chiewen/SkyCell/tree/63ed9d0ce094d3d1cb5dd8204eaa1e932b19529a) at `63ed9d0ce094d3d1cb5dd8204eaa1e932b19529a`
([download ZIP](https://codeload.github.com/chiewen/SkyCell/zip/63ed9d0ce094d3d1cb5dd8204eaa1e932b19529a)).
Archive SHA-256: `0092aa0d0a561fe3567f36482a587adf9e971da4f5c272d53aea6f1d152ab69e`.

Build the 3D GPU operator with `make SkyCell` from the repository root.
The default grid depth is 7. Use the diagnostic build with `--gates` or
`--oracle FILE N OUTPUT` for independent validation.
The CSV operator accepts binary32 coordinates. The diagnostic commands
`--oracle FILE N OUTPUT` and `--audit-grid FILE N` read N packed triples
of native-endian binary32 values with no header or padding. Binary oracle
output contains native-endian 64-bit row IDs. CSV queries write text IDs.
See [source hashes](../sources.sha256).

## Source modifications

The source files in this directory already incorporate the modifications described below. The accompanying patches are provided for inspection and reconstruction from the original source code.

The supplied GPU path handles three dimensions. Other widths are unsupported.
Coordinates use float in place of short. The adapter carries original IDs
and maps each axis separately for grid addressing. At depth 7, let L be the
minimum of zero and the axis minimum, and H the maximum of one and the
axis maximum. The leaf is `min(127, floor(128 * (x - L) / (H - L)))`.
CPU refinement uses the original float values. Conversion runs inside Build.

The upstream cell generation, filtering, leaf intervals and refinement
rules remain in effect. In a check on CO03D04M the output had 37 IDs,
with ID 2904457 missing and ID 806312 added. This is a failed ID check.

The upstream constructor for a 3D cell can write a fourth initializer
into a three-element array. The leaf offset sentinel also shares zero with
a valid start position. The original child occupancy lookups, both input
sorts, comparison on exact ties, weak refinement predicate and scans are
retained. A host bounds sanitizer detected the initializer overrun.
Device initialization checks reported uninitialized reads in the grid
fixture. The exact origin of every device read has not been established.
The original sort comparator can return true on equality and the solver
can lose tied IDs. Completing a process does not establish memory safety.
The [small checks](../../workloads/docs/VALIDATION.md) record the
actual output and preserve failures. No higher-dimensional solver is supplied.

Apply the patch in the archive's `SkyCell/` directory containing `DataSet3.cpp`.
The port includes C++ and Thrust compatibility changes. Both profiles
require [metrics.h](metrics.h). Diagnostic checkpoints use [main.cpp](main.cpp).

The patch covers modifications to the original algorithm sources only.
Benchmark adapters, supporting instrumentation and build configurations
are maintained separately.

[Source patch](PATCH.diff)
