# BSkyTree

J. Lee and S. Hwang, [Scalable skyline computation using a balanced pivot selection technique](https://doi.org/10.1016/j.is.2013.05.005).

We thank Jongwuk Lee for sharing the original BSkyTree source code.

Build with `make BSkyTree` from the repository root. The adapter widens
binary32 input to binary64 during Build and supports up to 24 dimensions.
See [source hashes](../sources.sha256).

## Source modifications

The source files in this directory already incorporate the modifications described below. The accompanying patches are provided for inspection and reconstruction from the original source code.

The shared COS pivot test requires strict improvement before dropping a
candidate. The [four-row case](../../workloads/validation/fixtures/cos.csv)
returns IDs 1, 2 and 3. The unmodified pivot test omitted ID 3.
The BSkyTree-P filter also requires a strict improvement. This second
check is defensive. Equal rows normally follow the same lattice path,
and no independent end-to-end failure was reproduced for this branch. Both BSkyTree-S and
BSkyTree-P retain the original double-precision coordinates, COS pivot
selection strategy and respective skyline computation procedures.
The timing build disables comparison counters. The scan receives a fresh
copy of its row pointers on each query.

Apply the patch in the author-supplied directory containing `BSkyTreeP.cpp`.
The original files are identified by their [individual hashes](../upstream.sha256).
The two targets share the common [benchmark interface](../../include/bench.h).

The patch covers modifications to the original algorithm sources only.
Benchmark adapters, supporting instrumentation and build configurations
are maintained separately.

[Source patch](PATCH.diff)
