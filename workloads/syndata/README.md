# synthdata

Generate headerless numeric CSV on standard output. Each row has exactly D coordinates. The generator is a standalone C++17 program. It uses no CUDA, OpenMP or third-party libraries.

From the release root:

```sh
make synthdata
bin/synthdata AC 6 1000000 float > ac.csv
bin/synthdata CO 3 1000 int16 > co.csv
bin/synthdata UI 4 1000 double --seed 20261204 > ui.csv
```

The syntax is `synthdata AC|CO|UI D N [double|float|int64|int32|int16] [--seed SEED]`. D is a positive dimension count. N is a nonnegative row count. The defaults are double and seed 20261203. The short form `-i -d 3 -n 100 -s 20261203` and the corresponding `-a` and `-c` selectors also work. Diagnostics go to standard error. There are no IDs, headers, SQL statements or summary rows in the stream.

## Distributions

Each U consumes the upper 53 bits of one `std::mt19937_64` word, scaled by 2⁻⁵³. All formulas use binary64 and disable floating-point contraction. Coordinate order and draw order are significant.

| Name | Minimum D | Construction |
|---|---:|---|
| UI | 1 | Each coordinate is an independent U. |
| CO | 2 | Draw a shared U per row. Add independent 0.05 U noise to it for each coordinate. |
| AC | 2 | Draw D−1 independent coordinates. Starting at D−1, subtract each in order and add independent 0.05 U noise for the last coordinate. |

CO can exceed one. AC has a nearly constant sum and the last coordinate can reach values near D−1. Neither distribution is clipped or normalized before floating-point output.

## Numeric representation

- `double` preserves the generated values. `float` rounds the same values once to binary32. Decimal strings round-trip when parsed in the specified type. For comparison with a double operator on float data, use `--input-type binary32` on that operator.
- `int16`, `int32` and `int64` map the global minimum and maximum of the entire dataset to 0 and the maximum positive signed integer of the requested width. A constant dataset maps to zero. The first pass finds the extrema. The second pass repeats the same stream and rounds the scaled values to nearest with ties to even. Integer prefixes can depend on N because the range is data-dependent.
- The int64 mapping separates the integer part of the power-of-two product from its correction to avoid rounding the upper bound to 2⁶³. The source stream still has binary64 precision. Read integer fields with an integer parser. Rounding them through double can lose low bits. Current comparison programs expose binary32, binary64 and int16 input tracks only. Generating int32 or int64 files does not enable those tracks.
- Storage grows with D and remains independent of N. Quantization can introduce equal values. Each row keeps its original position, including duplicates.

## Batch generation

[gen.sh](gen.sh) takes one precision per invocation, defaulting to double. It creates 105 files for three distributions, seven dimensions and five sizes under `workloads/syndata/<precision>/` using seed 20260224. It skips existing files and discards incomplete writes. Each batch can require substantial disk space. To reproduce a current float file directly, use e.g. `bin/synthdata UI 3 1000000 float --seed 20260224`. The standalone default seed remains 20261203.

Both root builds provide the `synthdata` target. For a standalone CMake build use the following commands. Set `SYNTHDATA` to an absolute executable path when using a nondefault build location with the batch script.

```sh
cmake -S workloads/syndata -B build/synthdata -DCMAKE_BUILD_TYPE=Release
cmake --build build/synthdata
```
