# Correctness and protocol verification

Run the following from the checkout root after the [profile builds](PROFILES.md).
Use fresh output directories. These checks do not start a timing campaign.
The full input and ID checks are in [DATA.md](DATA.md).

## Recorded measurements

The [offline replay](README.md#rebuild-the-recorded-csv-offline) verifies
the six included receipt files and the exact output digest. It does not
require the build or data checks below. The combined summary and plotting
commands independently check the final schema and round eligibility.

## Protocol and build checks

```bash
set -eo pipefail
X=workloads/experiments
V="$X/validation"
python3 -B "$X/test_protocol.py"
python3 -B "$V/affinity.py"
for scope in quick full external
do
  python3 -B "$X/benchmark.py" --"$scope" --dry-run --out build/plans
done
python3 -B "$V/profile_plan.py" build/plans build/profiles-make build/profiles-cmake
python3 -B "$V/builds.py" build build/logs/make.log build/logs/cmake.log build/logs/assert.log
python3 -B "$V/patches.py"
```

The build checker accepts `profiles-make` and `profiles-cmake` or `make`
and `cmake` below the supplied root. It reads actual compiler commands,
include response files, PTX and linked symbols. The timing and diagnostic
binary identities and shader hashes go to the build directories.

The protocol tests use temporary inputs and process doubles. They exercise
the full matrix without invoking solvers. They compare five-round arithmetic
means and sample deviations, test early and late timeouts, recovery,
mixed identities, invalid IDs, coverage and PDF generation. The affinity
test compiles a small OpenMP probe, checks each worker placement, exercises
independent slot release and terminates a short-lived process group under
a test deadline.

## Complete ID checks

```bash
ulimit -c 0
for tool in make cmake
do
  for profile in timing diagnostic
  do
    bin="build/profiles-$tool/$profile/native/bin"
    out="build/checks/$tool-$profile"
    python3 -B "$V/regression.py" "$bin" "$profile" "$out-cpu" cpu
    python3 -B references/SkyBench/tests/regression.py "$bin"
    python3 -B "$V/regression.py" "$bin" "$profile" "$out-gpu" gpu
  done
done
python3 -B "$V/regression.py" build/checked/bin timing build/checks/assert assert
bash "$V/kernels.sh" build/checks/kernels
```

To run only the CLI default and override checks with the Timing build,
use `python3 -B workloads/experiments/validation/regression.py build/profiles-make/timing/native/bin timing build/checks/cli cli` with a fresh output directory.
These checks compare first and retained IDs with the independent oracle
on small inputs, including the 3D and 4D boundary, a 15D method-only
invocation and explicit zeros for sample size and bundle.

The GPU checks cover the formal Adaptive cutoff of 64, a manual cutoff
of 11, and refined grouped queries. Diagnostic verifies every hit word,
including empty slots, tails and exact identical-row flags. The protocol
suite covers the six-part export, 24-core priority order, timeout
propagation, ID failures and recovery without duplicate launches. It
uses process doubles for wrong profile, wrong identity, missing
refinement, malformed layouts, incomplete rounds and incompatible recovery.
The optional last argument of a CPU regression points to the synthetic
CSV directory. It enables the full 37-ID CO03D04M check, including 133840.
These correctness processes are independent of timing results. The
[fixtures](../validation/fixtures/) include the COS pivot, score ties, grid,
single-axis dominance, tail and chain cases. For small inputs, a scalar
pairwise calculation checks the independent Oracle. Each operator is compared
with the ordered answer file on both first and retained queries. The direct
kernel programs use separate launches to exercise reversed IDs, multi-block
comparisons, wide masks, exact quartiles and level compaction. They never
change production kernel launch configurations.

Every check directory contains the outputs and a checks.csv with the binary
and ID hashes. An observed mismatch stays `WRONG_ID` in the file even when
the case exercises a documented limitation. The test process may finish
successfully for these observations. Review the actual discrepancies.
A process error, metadata mismatch or unexpected ID difference requires
investigation.

- [BSkyTree](../../references/BSkyTree/README.md) keeps both strict tests.
  The four-row COS case must return 1, 2 and 3.
- [SkyBench](../../references/SkyBench/README.md) retains the score-tie behavior
  in Hybrid and Q-Flow. The regression logs extra, missing and repeated IDs
  separately. PBSkyTree verifies both deletion branches.
- [SkyCell](../../references/SkyCell/README.md) retains the original 3D
  candidate generation and CPU refinement. The diagnostic `--gates` command
  can stop on the first discrepancy and write a reproducer. Run it in an
  isolated writable directory. To check the initializer with Clang and
  UBSan, use the commands below. The unmodified initializer can trigger an
  out-of-bounds diagnostic. Treat this as a finding and preserve the log.
- [SkyAlign](../../references/SkyCube/README.md) preserves the finite
  reduction seed and the original high-bit and ID-access limitations.
  The three protected boundary sites must not abort. The high-axis cases
  at 16, 17 and 20 dimensions do not prove the absence of a race.
  SkyAlign-Improved also checks 21, 24, 28, 31 and 32 dimensions.

```bash
clang++ -std=c++17 -Ireferences/SkyCell -I"$CUDA_HOME/include" \
  -I"$CUDA_HOME/include/cccl" -DTHRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_CPP \
  -fsanitize=undefined -fno-sanitize-recover=all workloads/validation/cell_init.cpp -o build/checks/cell-init
build/checks/cell-init
```

## Independent patch reconstruction

Obtain the original source archives from the four project READMEs.
Set `UPSTREAM` to the parent of the following clean directories.
The author-provided BSkyTree files must be supplied separately.

| Directory | Expected contents |
|---|---|
| BSkyTree | Original directory containing BSkyTreeP.cpp |
| SkyBench | Project root containing src |
| SkyCell | Inner directory containing DataSet3.cpp |
| SkyCube | Template project root containing src |

```bash
python3 -B workloads/experiments/validation/patches.py "$UPSTREAM" build/patch-checks.csv
```

The [upstream file digests](../../references/upstream.sha256) identify the
52 distinct original files. The verifier applies the two SkyCube patches
to independent copies. It checks applicability, exact forward bytes and
reverse restoration on 59 file instances. The upstream copies are required
only to inspect patches. Normal builds use the integrated sources directly.
