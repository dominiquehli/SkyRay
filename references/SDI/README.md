# SDI

Rui Liu and Dominique Li, [An Efficient Skyline Computation Framework](https://arxiv.org/abs/1908.04083).
Dimension-index and subset implementations by Dominique H. Li.

The four executables are `sdi`, `sdi-omp`, `sdi-subset` and `sdi-subset-omp`.
They minimize all coordinates, accept finite rectangular input of width 1–32
and return every undominated row ID, including duplicates. The CLI defaults
to binary32. Use `--input-type binary32 --double` for the comparison runs.
Conversion to double is exact and included in Build Time.

## Index and query

The index holds sorted columns with pointers into the original rows. Keep
the input alive and unchanged until the last query. For at least 4,096 rows,
the [column sorter](sdix/column.h) uses radix passes on IEEE binary32 or
binary64 keys and 32-bit row IDs when the input fits. Equal keys use
lexicographic row order. Signed zeros share a key and retain their original
signs in the index.

The [SDI scan](sdix/scan.h) selects the first row reached in all columns
and completes each equal-coordinate run at its stopping position. It groups
identical rows for comparison and emits each surviving original ID once.
A fresh generation separates the decisions of successive queries.
AVX comparisons use scalar tails.

[SDI-Subset](sdix/subset.h) processes pivots in sum and lexicographic order.
Blocks of up to 4,096 survivors compute local minima and compact their live
rows. Per-column [tries](sdix/subtree.h) store subset masks using contiguous
node and entry pools. Exact coordinate comparisons determine dominance.
The OpenMP scans assign whole columns to workers. The timing profile omits
dominance-test counters. The diagnostic profile reports them per query.

## Build and test

From the repository root, build the four programs and run the complete-ID
regressions with Make or CMake. Neither route requires a GPU.

```sh
make -j4 SDI
make -C references/SDI -j4 test
bin/sdi-subset-omp data.csv --threads 8 --input-type binary32 --double --output first.ids --warm-output retained.ids
```

```sh
cmake -S references/SDI -B build/sdi -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/sdi --parallel 4
ctest --test-dir build/sdi --output-on-failure
```

See the [source checksums](../sources.sha256) and [profile instructions](../../workloads/docs/PROFILES.md).
