# Reproducing SkyRay

Run from the repository root on Linux. Use the root build prerequisites,
GNU Make, GCC with OpenMP and AVX, Python 3.11+, taskset, lscpu, Git,
nvidia-smi, one NVIDIA GPU (device 0) and eight physical CPU cores.
Figure generation also uses Matplotlib and NumPy.

## Inspect and run

```sh
export OPTIX_ROOT=/path/to/optix-sdk CUDA_HOME=/path/to/cuda CUDA_ARCH=89
sha256sum -c references/sources.sha256
python3 -B workloads/experiments/test_protocol.py
python3 -B workloads/experiments/benchmark.py --full --dry-run
make -j6 reproduce-quick
make figures
```

A dry run writes the resolved plan to `results/formal-plan.csv` or
`results/quick-plan.csv` without building programs or reading point data.
Quick includes 25 eligible timing configurations on two inputs, with 75
processes if all succeed. Use `make -j6 reproduce-full` for the full sweep.
The synthetic plan has 78 inputs and 870 configurations. Of these, 735 are
eligible timing configurations, 72 are diagnostic audits and 63 request
unsupported SkyCell widths. With no failures this gives 2,205 timing
processes and 72 diagnostic processes. The schedule checks the generated
plan against `cells.csv` and `datasets.csv` before applying any filters.

## Measurement protocol

* Run three fresh processes per timing configuration with no warmup.
  Use the arithmetic mean and sample standard deviation of the three valid
  timings. Each process has a wall-clock limit of 600 seconds.
* Measure Build, first Query and Total in milliseconds using the timing
  profile. Input parsing and runtime initialization precede Build. Build
  includes input adaptation, upload and index construction where applicable.
  Total ends when the full set of original point IDs is available on the host.
  Output formatting, file writes and correctness checks follow measurement.
* All inputs are binary32. The SDI family uses `--input-type binary32 --double`
  with exact widening in Build. Reference implementations use their configured
  coordinate types. The adapter file records the required SkyCell precision.
  SkyCell runs only in 3D with rho 7. SkyAlign supports widths 1 through 32.
  Other unsupported widths are identified by the adapter table.
* Parallel CPU methods use eight physical cores. Single-thread CPU methods
  can run concurrently on distinct cores, up to 16 jobs by default.
  `--serial-jobs N` sets this limit from 1 to 16. The runner schedules each
  parallel CPU, GPU and diagnostic job separately. Run one campaign at a time.
* Use the diagnostic profile for one independent check of each audit cell.
  Check hit matrices and prefix bitmaps for six group sizes at the 12
  high-dimensional anchors. Diagnostic times and counters do not enter
  timing averages. Structural digests and available hit digests are checked
  against `anchors.csv`.
* Compare every successful process with the independent reference by count
  and SHA-256 of the entire ordered ID file. IDs are unique, zero-based
  and increasing, one decimal number per LF-terminated line.

## Existing inputs and custom selections

```sh
make -j6 SKYRAY_PROFILE=timing all references oracle
make -j6 SKYRAY_PROFILE=diagnostic skyray
python3 -B workloads/experiments/benchmark.py --full --datasets CO06D02M --roles main,audit --out results/example
```

The runner uses `bin/timing` and `bin/diagnostic`. For separate Make or
CMake builds see [PROFILES.md](PROFILES.md) and pass the two native bin
directories via `--timing-bin` and `--diagnostic-bin`. The directory for
synthdata and skyline-oracle defaults to the timing directory and can be
set with `--tools-bin`.

Use `--data-dir DIR` to read existing files in place. The default directory
is `workloads/syndata/float`. Only missing synthetic files are generated,
using seed 20260224. All synthetic files must match `inputs.sha256`.
Use `--reference-dir DIR` for independent answers named `DATASET.ids`.
The runner validates their format and checks any registered reference
digest and count. Without these files it uses registered answers where
available and computes the others once with the independent CPU oracle.

For additional preprocessed all-minimization inputs, pass `--real CSV`
with a populated copy of `real.template.csv`. Enable each row with 1,
give it a unique identifier beginning with `R_`, and specify a file path
(absolute or relative to the data directory), n, d, source, directions,
input and reference SHA-256 digests and reference count. Keep the same
registration when selecting and running these cells.

Use comma-separated values with `--datasets`, `--algorithms` and `--roles`.
For exact selections, copy just the `cell` column with its header from
the resolved plan, retain the desired rows and pass `--cells-file CSV`.
A selection may only reference unique keys in the filtered plan. It cannot
change arguments, profiles or repetitions. Inspect with `--dry-run` and
remove this flag to execute. Keep selections and outputs outside the source
directories. Use a separate `--out DIR` for each plan export.

## Results and resumption

Reissue the same command with the same build and inputs to resume a
campaign. Keep the ledger, receipts and raw outputs together. The runner
checks the identity of the source, binaries, environment and selected plan.
An interrupted process without a receipt is archived and retried. Recorded
errors remain visible and stop the remaining repetitions of that cell.

A timeout also skips larger cardinalities in the same synthetic series
(algorithm, role, distribution, dimensionality, threads and arguments).
A skip is recorded separately from an observed timeout. Independent inputs
and other series continue. An ID error never propagates to another cell.
Exit code 3 reports incomplete coverage. Planned unsupported cases alone
do not cause this exit. Configuration and input failures exit nonzero.

The campaign's `report/` directory contains `RUNS.csv`, `SUMMARY.csv`,
`EXCEPTIONS.csv`, `WINNERS.csv` and the applicable analysis tables.
Comparisons include only completed valid measurements. Coverage is reported
alongside the best completed result. Run `make figures OUT=results/example`
to redraw vector panels from the selected output directory.
