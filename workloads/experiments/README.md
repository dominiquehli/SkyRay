# Reproducing SkyRay

Run from the release root on Linux. Use the root build prerequisites plus
GNU Make, GCC with OpenMP and AVX, Python 3.11+, taskset, lscpu, Git and
nvidia-smi. Use one available NVIDIA GPU and eight physical cores.
NumPy and Matplotlib are needed only for figures. All times are milliseconds,
transfer and memory fields are bytes. Run one campaign at a time.

## Source availability

All five reference projects and the CPU oracle are included. From the
release root, verify the working sources with `sha256sum -c references/sources.sha256`.
The build uses local sources and installed tools only.

```sh
export OPTIX_ROOT=/path/to/optix-sdk CUDA_HOME=/path/to/cuda CUDA_ARCH=89
make -j6 reproduce-quick
make figures
```

The Make targets SDI, BSkyTree, SkyBench, SkyCube and SkyCell work separately.
Use `make -j6 references` for all 36 binaries. The root CMake option
`-DSKYRAY_REFERENCES=ON` adds all projects and the CPU oracle.
Set SKYBENCH_WIDTHS to a space-separated Make list or a CMake list for extra
widths through 26. SkyCell supports 3D. SkyAlign dispatches one full-space query at widths 1–32.

## Experiments

```sh
python3 workloads/experiments/benchmark.py --full --dry-run
make -j6 all references oracle
python3 workloads/experiments/benchmark.py --full --datasets CO06D02M --roles main,audit --out results/subset
make -j6 reproduce-full
```

The last command starts the entire experiment. For existing files use
`--data-dir /absolute/path/to/float` with the Python entry. The default is
workloads/syndata/float. Only missing files are generated with float and
seed 20260224. Existing files must match inputs.sha256. The 15 anchors have
independent reference counts and SHA-256 digests. Remaining references are
computed locally using the independent CPU range tree on exactly widened
binary32 coordinates. On large antichains this may take substantial time.
Outputs use ascending unique original IDs, one decimal number per LF line.

The SDI, SDI-OMP, SDI-Subset and SDI-Subset-OMP comparison entries use
`--input-type binary32 --double`. They widen the parsed coordinates exactly
inside Build Time.

Quick selects the two main configurations and every supported external
method from cells.csv. Expect 25 warmups and 75 measurements. Full has 78
synthetic inputs across 870 configurations, with 798 timing cells and 72 audits.
63 SkyCell cells above 3D are unsupported. Each of the 735 eligible timing cells runs one
warmup and three fresh processes in rotating order with a 600 second wall
deadline per process. Full audits the hit matrices and prefix bitmaps for
six group sizes on each of the 12 high-dimensional anchors.
The default group size also checks a SHA-256 digest of the integer structure
fields in the order listed in checks.py. The optional audit digest adds hit
and pair counts. These checks complement the complete ordered ID comparison.
The counter build uses build/controls/counters.
Audits and warmups are excluded from means and sample standard deviations.
Use comma-separated dataset stems, algorithm names or role labels from
cells.csv with --datasets, --algorithms or --roles. Use --real with a populated
real.template.csv copy for preprocessed, all-minimization real inputs.
The template is disabled by default.

Reissue the same command to resume. Each results directory is keyed by
mode and run identity including checkout, sources, binaries, environment,
input directory and selected cells. Preserve the directory and raw files.
Failures stay in the ledger. Exit 3 indicates incomplete coverage or missing
real registrations. Input or identity errors also produce a nonzero exit.
CLI Total spans resident input and initialized runtime through build and
first complete host IDs. File output and validation follow the clocks.

## Tables and figures

Run `make figures OUT=results` on a CPU machine with a copied run directory.
The command reads report/RUNS.csv to regenerate timings.csv and per-dataset
PDFs. The following vector panels consume report/SUMMARY.csv from the same
run and appear under report/figures. Missing observations stay blank.

| Outputs | Source cells |
| --- | --- |
| card_CO, card_UI, card_AC, card_SkyRay | cardinality series |
| dim_1M, dim_2M | dimension series and skyline fractions |
| breakdown_2M | build, query and tile hit fractions |
| groups_2M | group size |
| peak_SkyRay | device allocation peaks |

The runner writes THREE, HIGH_2M, ANCHORS15, FACTORS, SEEDS, WINNERS, GROUPS,
PAIRS, COUNTERS, REAL and COVERAGE CSVs when applicable. Full also exports
three_2M.tex, anchors.tex and real_totals.tex (booktabs) when applicable.
Quick validates the reporting pipeline.
