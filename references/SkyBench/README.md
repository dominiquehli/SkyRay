# SkyBench

SkyBench 1.1 by Darius Šidlauskas, Sean Chester and Kenneth S. Bøgh.
Chester et al., Scalable parallelization of skyline computation for multi-core
processors (ICDE 2015). See [LICENSE.md](LICENSE.md).

[Upstream source](https://github.com/sean-chester/SkyBench/tree/fbec7e78cef502ef4c348f33c5b0fc1739f8cade) at `fbec7e78cef502ef4c348f33c5b0fc1739f8cade`
([download ZIP](https://codeload.github.com/sean-chester/SkyBench/zip/fbec7e78cef502ef4c348f33c5b0fc1739f8cade)).
Archive SHA-256: `ae3f64d027a69166027c286af76ce9d6c32cd20e14bd3ef2b5d1fb5434d72654`.

Build PSkyline, Q-Flow, Hybrid and PBSkyTree with `make SkyBench` from the
repository root. Each executable uses binary32 coordinates and a fixed
dimension count. See [source hashes](../sources.sha256).

## Source modifications

The source files in this directory already incorporate the modifications described below. The accompanying patches are provided for inspection and reconstruction from the original source code.

Six implementation issues were addressed. Hybrid uses a reserved pruning
marker, exclusive partition endpoints, atomic peer markers and scoped queue
storage. PBSkyTree rechecks a moved row after removal and synchronizes
shared deletion flags. PSkyline and Q-Flow retain their original code.

Hybrid and Q-Flow retain upstream score ordering. For the rows
`(1, 1e-8, 0)` and `(1, 0, 0)`, both returned IDs 0 and 1 instead of
ID 1. Such outputs are recorded as `WRONG_ID`.

Hybrid keeps the original same-partition score stop. Q-Flow retains the
Manhattan secondary key. In [a second tie case](../../workloads/validation/fixtures/hybrid_tie.csv)
both returned an additional ID 1. The checks compare both ID streams
with an independent answer on each execution.

The adapter accepts compiled widths 3–26. The supplied builds instantiate
3, 4, 6, 8, 12, 16 and 24. A 28D input is unsupported. The original sorting,
SIMD and work decomposition are retained. The corrected Hybrid marker
sorts beyond every legal key while keeping its low bits zero. On CO03D04M,
the 37 reference IDs include 133840. The PBSkyTree swapped-tail checks
at 3D and 16D require IDs 0 and 4. The standalone adapter includes
[bench.h](../../include/bench.h). The diagnostic build uses the
[OpenMP observer](../bench/teams.cpp) on supported GNU toolchains.

Apply the patch at the root of the extracted SkyBench source tree.
Run [the regression checks](tests/regression.py) with the binary directory.

The patch covers modifications to the original algorithm sources only.
Benchmark adapters, supporting instrumentation and build configurations
are maintained separately.

[Source patch](PATCH.diff)
