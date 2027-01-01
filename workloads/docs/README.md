# Reproducible Skyline experiments

Use Python 3.11 or newer. Run the commands below from the source root.
The final file contains one row per recorded round or exclusion, in
synthetic then external registry order. The matrix has 1,035 cells across
84 inputs. A cell identifies a dataset, algorithm and role. A round
identifies one process in that cell.

## Rebuild the recorded CSV offline

The six JSON Lines receipt files are included in
[workloads/measurements](../measurements/). Run `make replay` from the source
root, or use the Python command below. Offline replay uses the Python
standard library and requires no GPU, dataset, compiler or network access.

```sh
X=workloads/experiments
python3 -B "$X/reproduce.py" --replay results/SkyRay_RUNS_FINAL.csv
```

For an alternate receipt directory, use `make replay MEASUREMENTS=DIR`.
[replay.sha256](../measurements/replay.sha256) identifies the six inputs and the expected
output. The replay verifies each input, reconstructs the registered roles,
checks round continuity, scope, commands, solver metadata, recorded ID
digests and timeout lineage, then checks the exact CSV bytes before writing.
A different existing output is preserved. Recorded results have 4,159
rows and 160 columns in [schema order](../registry/run_columns.txt), with a UTF-8 BOM
and LF line endings.

| Receipt group | Synthetic cells | External cells | Selection |
|---|---:|---:|---|
| references | 294 | 42 | Serial CPU and comparison GPU methods |
| skyray | 375 | 9 | Main, ablations and diagnostic audits |
| parallel | 279 | 36 | Six parallel CPU methods with a 24-thread budget |

The records come from independent collections. Their campaign IDs,
public release identifiers and executable hashes remain distinct.
The archived SkyAlign-Improved process emitted the earlier solver name
`skyalign-fixed`. The table uses the current display label and preserves
the original `cli_algorithm` and `cli_variant`. Receipt files omit host
paths. Only the selected batches enter the table. No earlier parallel CPU
rounds supply missing values.

The recorded file has 3,905 successful measured rounds, 58 timeouts,
15 ID mismatches, one process error, 75 successful diagnostic runs and
105 exclusions (90 unsupported cases and 15 timeout skips). Run 0 denotes
an exclusion, run −1 a diagnostic, and runs 1–5 independent timing attempts.
`cli_time_build`, `cli_time_query_first` and `cli_time_total` are in
milliseconds. Process wall intervals are in seconds. Use the status and
phase fields when reading timings. A valid timing group needs five OK
rounds. The replay checks stored ID digests. Fresh collection also checks
the entire original ID sequence.

## Collect new measurements

Use Linux with a single NVIDIA GPU and at least 24 available physical CPU
cores. [Build both profiles](PROFILES.md), [prepare inputs and answers](DATA.md)
and [run verification](VALIDATION.md). Keep generated workloads and
measurements outside the source subdirectories. Use a fresh result root.

```sh
X=workloads/experiments
python3 -B "$X/reproduce.py" --collect "$DATA_ROOT" build/profiles-make results/fresh
```

The equivalent Make command is
`make reproduce-final DATA_ROOT="$DATA_ROOT" OUT=results/fresh`.
The driver expects `synthetic/`, `external/` and `ids/` under DATA_ROOT,
and `timing/native/bin/` and `diagnostic/native/bin/` under the profile root.
It holds one coordinator lock and runs the three groups above in table
order, synthetic then external within each group. Each scope has an
independent campaign under `results/fresh/GROUP/SCOPE/`. It assembles
`results/fresh/SkyRay_RUNS_FINAL.csv` only after all cells reach a terminal
state. Status 3 from an individual scope can indicate recorded failures.
The driver retains them and checks closure before advancing.

To resume, repeat the same command with the original paths, environment
and topology. The driver refuses a different identity in an existing
scope. To combine completed current campaigns separately, give the output
path and every campaign directory containing an identity.json. For example,
use the two complete scopes from separate full and external collections.

```sh
python3 -B "$X/reproduce.py" --merge results/merged.csv "$FORMAL_CAMPAIGN" "$EXTERNAL_CAMPAIGN"
```

The same command accepts all six split directories. A complete, disjoint
selection is required. Each method group in each scope must come from one
campaign. The merger verifies original receipts and ID files. It rejects
Quick, missing rounds, duplicates, mixed identities and incompatible
settings. The full collection uses the same schema as replay. Runtime,
timestamps, compilation, failures and timeouts can change the values,
row count and file digest. No recorded timings are used in a fresh run.

## Inspect the plans

```sh
X=workloads/experiments
OUT=build/plans
python3 -B "$X/benchmark.py" --quick --dry-run --out "$OUT"
python3 -B "$X/benchmark.py" --full --dry-run --out "$OUT"
python3 -B "$X/benchmark.py" --external --dry-run --out "$OUT"
python3 -B "$X/validation/profile_plan.py" "$OUT" build/profiles-make build/profiles-cmake
```

| Scope | Inputs | Cells | Timing | Diagnostic | Unsupported | Timing processes | Maximum processes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quick | 2 | 28 | 27 | 0 | 1 | 135 | 135 |
| Synthetic | 78 | 948 | 798 | 72 | 78 | 3,990 | 4,062 |
| External | 6 | 87 | 72 | 3 | 12 | 360 | 363 |
| Synthetic plus external | 84 | 1,035 | 870 | 75 | 90 | 4,350 | 4,425 |

Quick is a synthetic subset. Its results are separate. The exports are
`quick-plan.csv`, `formal-plan.csv` and `external-plan.csv`. The external
mode selects only [the six registered projections](../registry/external.csv). NYC and
EEG are observed. HIGGS is simulated. The external projections contribute
six SkyRay, 12 eligible comparison GPU, 32 parallel CPU and 22 serial CPU timing cells.
The 12 unsupported cells comprise six width exclusions across the two
limited GPU operators and six CPU exclusions at 28D. A known wrong answer
never changes the declared width support.

The synthetic scope contains 303 SkyRay, 156 third-party GPU and 339 CPU
timing cells. The GPU references contribute 63 SkyAlign, 78 SkyAlign-Improved
and 15 SkyCell cells. Of the CPU cells, 279 request 24 threads and 60
request one. The plan includes 15 excluded SkyAlign and 63 excluded SkyCell
widths. See [cells.csv](../registry/cells.csv) and [adapter settings](../registry/adapters.example.json).
The independent [plan checker](../experiments/validation/profile_plan.py) tests role, input,
profile, executable, arguments, precision and coverage.

## Main methods

| Width | Explicit main configuration |
|---|---|
| 3D | `--method adaptive --sample-size 4096 --seed 15485863 --cutoff 64` |
| 4D and above | `--method sample-selective --sample-size 256 --seed 15485863 --prune single --bundle 16 --projections 8 --refine` |

Both use one host thread and `--input-type binary32`. The CLI chooses
these methods and parameters from the input width when invoked as
`bin/skyray FILE`. The benchmark still passes all main settings explicitly.
Use `--bundle 0` for the point ablation or `--no-refine` to disable refinement. Neither main method requests
Rank, double or IQR. Ablation and diagnostic roles cannot replace the main
method. The four SDI operators use `--input-type binary32 --double` with
exact widening in Build. BSkyTree uses double coordinates. SkyBench,
both SkyAlign versions and the 3D SkyCell operator use float. SkyCell uses
`--rho 7`. All results must contain complete original IDs.

[The release settings](../experiments/settings.py) supply the generator and runner with
the same arguments. Adaptive retains its API default cutoff of 11 for
callers that do not override it. The CLI defaults to 64 and the benchmark specifies it explicitly.
The independent prefix limit of 96 controls only sample skyline computation.
The Direct-CUDA ablation still queries the survivors with OptiX.

All sample-selective rows include `--refine`. The size sweep varies the
initial sample budget. Later probes may read additional points. With a
zero initial sample no witnesses are drawn, every row survives and
grouped uniform-tile verification remains available. Group size 1 still
uses the grouped index and masks. The point baseline uses bundle 0 and
the same pruning stages without grouping, masks or a geometry audit.
The main-to-point comparison covers the two complete query schemes.

SkyAlign and SkyAlign-Improved share an upstream source. The latter is
this project's extended implementation. Summaries, legends and speedups
keep their identities separate. Use `--algorithms SkyRay` to select only
SkyRay. This selection has 309 timing and 75 diagnostic cells across
both scopes. It creates its own campaign.

## Collection interface

A dry run requires no input files or executables. To choose part of a plan,
pass comma-separated names to `--datasets`, `--roles` or `--algorithms`.
For an exact subset, supply `--cells-file CSV` with one header named
`cell` and unique cell keys. Filters cannot change parameters. For
custom external inputs, use `--external --real CSV` with the schema of
`external.csv`, a unique R_ identifier, a relative filename, minimized
binary32 coordinates and the registered file and ID hashes. Custom
registries are outside the fixed coverage table.

Use the following pattern to resolve the paths. Set `DATA_ROOT` to the
prepared data directory and `RESULT_ROOT` to a separate writable output
directory. Use `--external` with the external data directory for the external
scope. Only removing `--dry-run` launches collection.

```sh
X=workloads/experiments
B=build/profiles-make
python3 -B "$X/benchmark.py" --full --dry-run \
  --timing-bin "$B/timing/native/bin" --diagnostic-bin "$B/diagnostic/native/bin" \
  --tools-bin "$B/timing/native/bin" --data-dir "$DATA_ROOT/synthetic" \
  --reference-dir "$DATA_ROOT/ids" --out "$RESULT_ROOT"
```

The root Make targets `reproduce-quick`, `reproduce-full` and
`reproduce-external` build and **run** their corresponding scopes using
the default profile directories. They require prepared data. Pass
`DATA_DIR`, `REFERENCE_DIR` and `OUT` as Make variables. Use the explicit
Python entry above when binding prebuilt executables. A missing input is
an error. Omitting `--reference-dir` selects the registered full-file
answer digest and count. A specified directory must hold every required ID
file. The runner verifies inputs before any timing process.

## Protocol and recovery

- Each timing cell has zero warmups and five independent processes, numbered
  1 through 5. All five ID files must match the independent answer. Each
  Diagnostic cell uses one separate process. Unsupported cells launch none.
- Build Time includes algorithm-specific conversion, preparation, allocation,
  sorting, upload and index construction. Query Time includes the first
  complete host materialization of original IDs. Total Time spans Build and
  the first query. Common loading, runtime initialization, validation sorting,
  answer comparison and file output are excluded. Report milliseconds and bytes.
- The process deadline is 600 seconds. On timeout, kill the process group,
  reap the child and stop the cell. Even a fifth-round timeout invalidates
  all three group metrics. Only a smaller timed-out size in the same campaign,
  distribution, dimension, implementation, role, thread count, profile and
  argument series can cause `SKIP_AFTER_TIMEOUT`. Its reason identifies the
  source cell. External inputs are independent. `WRONG_ID`, `ERROR`, `OOM`
  and `INVALID` stop their own cell without propagating.
- The coordinator filters the permitted CPU set and keeps one logical
  CPU per physical core. It runs one GPU process, one 24-core parallel
  CPU process, up to 16 single-core processes or one diagnostic process.
  The classes are mutually exclusive. `--serial-jobs N` may reduce the
  serial limit. The parallel slot uses the first 24 distinct physical
  cores with explicit places, close OpenMP binding and dynamic teams
  disabled. The solver receives `--threads 24` and `OMP_NUM_THREADS=24`.
  Dimension-parallel stages may use fewer threads.
- [Parallel CPU order](../registry/parallel_order.csv) lists cell keys in dispatch
  priority order. Priority was fixed using earlier eight-thread mean
  Total times, shortest first, with unavailable times last and ties
  resolved by registry order. Only the smallest pending size in each
  series is eligible. Finish each selected parallel cell in consecutive
  fresh processes before advancing. Reuse this order for subsets and
  after interruptions. Custom external cells follow in registry order.
  Other resource classes retain their original series rotation.
- One coordinator appends the ledger. Repeat the identical invocation to
  resume. The campaign digest covers the checkout, source files, selection,
  parameters, data and reference identities, binary hashes, profile settings,
  scheduling options and topology. Different identities yield separate
  directories. Per-process receipts recover interrupted ledger appends.
  Duplicate rounds, damaged receipts and changed outputs are rejected.
  Unfinished attempts remain under a separate partial directory.

## Tables and figures

To regenerate the combined tables from the final CSV, use a fresh output
directory. Choose the second command to include PDF plots with Matplotlib.

```sh
python3 -B workloads/experiments/results.py --final results/SkyRay_RUNS_FINAL.csv results/tables
python3 -B workloads/experiments/redraw.py --final results/SkyRay_RUNS_FINAL.csv results/plots
```

Both commands populate a `report/` directory. The combined view validates
the plan before aggregation. In `WINNERS.csv`, filter `family=AllExternal`
for the fastest eligible competitor or `family=Par6` for the fastest
scheduled parallel CPU method. A blank ratio indicates missing coverage.
The recorded data yield 781 valid timing groups and 75 completed audits.

For one campaign, set `CAMPAIGN` to the directory printed by the runner.

```sh
python3 -B workloads/experiments/results.py "$CAMPAIGN"
python3 -B workloads/experiments/redraw.py "$CAMPAIGN/report/RUNS.csv"
```

The first command validates saved receipts and regenerates tables. The
second reads one campaign and recreates vector PDF figures. Each valid
group reports arithmetic means and sample standard deviations with divisor
four for Build, first Query and Total. Process wall time is separate.
`RUNS.csv` preserves individual values. `SUMMARY.csv`, `COVERAGE.csv` and
`EXCEPTIONS.csv` retain failures, exclusions and partial coverage.
`SPEEDUPS.csv` divides each eligible comparator's mean Total by the fixed
main SkyRay mean Total. `WINNERS.csv` reports the fastest completed member
of each family together with its coverage. `PAIRS.csv` describes ablations.
Missing measurements stay blank. The external tables separate observed and
simulated inputs. Both SkyAlign roles remain distinct in tables and plots.
