# Inputs and independent answers

[synthetic.csv](../registry/synthetic.csv) and [external.csv](../registry/external.csv) give the expected input
SHA-256, full reference ID SHA-256 and cardinality. The independent
[CPU Oracle](../validation/oracle.cpp) reads the same binary32 values as the
operators before widening to double. It tests minimization in every axis.
A dominator must be no worse in every coordinate and strictly better in at
least one. Equal coordinates keep distinct row IDs.

Each input is a headerless, comma-separated sequence of finite coordinates.
Internal ID zero is the first row. Answers contain one unsigned decimal ID per
line with an LF terminator, strictly increasing and in range. Serialization
is outside the measured interval. The verification command checks every ID
and both full-file digests. A reference file can be reused only for its
matching input, precision, preference directions and row order.

## Preparation commands

Run from the checkout root after the [Make profile build](PROFILES.md).
Set `DATA_ROOT` to a writable data directory outside the checkout.
The example uses NumPy 2.3.5, PyArrow 27.0.0 and PyEDFlib 0.1.42.
Only the external reconstruction step needs those data packages.
The generator, Oracle and verification scripts do not need them.

```sh
X=workloads/experiments
BIN=build/profiles-make/timing/native/bin
python3 -B "$X/inputs.py" prepare synthetic "$DATA_ROOT/synthetic" "$DATA_ROOT/ids" "$BIN"
python3 -B "$X/projections.py" fetch "$DATA_ROOT/source"
for family in NYC EEG HIGGS
do
  python3 -B "$X/projections.py" "$family" "$DATA_ROOT/source" "$DATA_ROOT/external"
done
python3 -B "$X/inputs.py" prepare external "$DATA_ROOT/external" "$DATA_ROOT/ids" "$BIN"
python3 -B "$X/inputs.py" verify synthetic "$DATA_ROOT/synthetic" "$DATA_ROOT/ids"
python3 -B "$X/inputs.py" verify external "$DATA_ROOT/external" "$DATA_ROOT/ids"
```

`prepare` generates missing synthetic inputs and calls the Oracle for
missing ID files. Existing inputs and answers must match their registered
identities. `verify` reads files in place. If the two collections live in
different directories, pass each root separately. To generate a single answer,
use `"$BIN/skyline-oracle" INPUT.csv binary32 D OUTPUT.ids` with the actual
column count in place of D. Reconstructing external projections writes into
a temporary directory and compares the serialized files and row maps before
installing any new outputs. Large archives, projections, maps and ID files
are kept outside Git.

## Synthetic inputs

Use [synthdata](../syndata/README.md) with `float` and seed 20260224.
For example, `"$BIN/synthdata" CO 3 4000000 float --seed 20260224 > CO03D04M.csv`.
The same UI, CO and AC distributions use 1, 2, 4, 6 and 8 million rows at
3, 6, 12 and 24 dimensions, and 1 and 2 million rows at 4, 8 and 16 dimensions.
The 78 unique files are listed in [datasets.csv](../registry/datasets.csv). The 15
full comparison points use 2 million rows at 3, 6, 8, 12 and 24 dimensions.
[inputs.sha256](../registry/inputs.sha256) identifies the original CSV bytes.

## External projections

Every file contains 11,000,000 rows. The [reconstruction script](../experiments/projections.py)
pins the download URLs, filenames and original file checksums. The two
observational collections each draw a sorted sample without replacement using
`numpy.random.Generator(numpy.random.PCG64(15485863)).choice(count, 11000000, replace=False)`.
Selection is over valid rows of the complete source population. Each projection
of a source uses the same sample and the same row order. The original source
row maps are separate from the solver input.

### NYC, observed

Use [NYC TLC high-volume for-hire trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page)
for January 2024, `fhvhv_tripdata_2024-01.parquet`, in physical row-group and
row order. Omit null fields, negative waits, nonpositive fares or distances
and nonfinite values, including values that overflow binary32. Zero waits are
valid. Of 19,663,930 source rows, 19,465,763 qualify. The minimized columns
are pickup minus request time in seconds, base passenger fare and negative
trip miles, in that order. Subtract timestamps in integer source units first.
The final two fields come from `base_passenger_fare` and `trip_miles`.
Cast to float32 and write nine significant digits. Each line in
`R_NYC_ids.csv` contains the source filename and zero-based physical row.

### EEG, observed

Use the [PhysioNet EEG Motor Movement/Imagery Dataset 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/).
Validate the ZIP and every EDF file against the publisher manifest. Traverse
the 1,526 EDF members by lexicographic path, then by time sample. Strip
trailing dots and normalize label case. Require one copy of each channel
and equal lengths and sampling rates within the recording. Convert physical
signals to microvolts, take absolute values and convert to float32. Keep
only rows finite on all 24 channels. The registered population has
27,813,376 valid rows. Write nine significant digits.

The 24D order is `C3 CZ C4 FP1 FP2 F3 FZ F4 F7 F8 FC3 FCZ FC4 T7 T8 CP3 CPZ CP4 P3 PZ P4 O1 OZ O2`.
The 3D projection keeps the first three channels. The mapping file
`R_EEG_ids.csv` stores subject, recording and zero-based sample index.

### HIGGS, simulated

Use [Daniel Whiteson, HIGGS, UCI, 2014](https://doi.org/10.24432/C5V312).
The [UCI variable dictionary](https://archive.ics.uci.edu/dataset/280/higgs)
describes the Monte Carlo source and column order. Read the original
`HIGGS.csv.gz` in line order. Column 0 is the label. Require 29 finite
fields and exactly 11 million rows. Preserve the selected original decimal
tokens with LF line endings. Conversion to binary32 occurs in the common
CSV reader. There is no subsampling or row removal. The original line number
starting at zero is the row ID.

| Projection | Selected columns of the original file |
|---|---|
| 28D | 1–28 in order |
| 24D | 1–28 excluding jet b-tag columns 9, 13, 17 and 21 |
| 3D | 26, 27 and 28, corresponding to m_bb, m_wbb and m_wwbb |

Columns 1–5 are lepton transverse momentum, pseudorapidity, azimuth,
missing-energy magnitude and azimuth. Columns 6–21 contain four jets in
order, each with transverse momentum, pseudorapidity, azimuth and b-tag.
Columns 22–28 are m_jj, m_jjj, m_lv, m_jlv, m_bb, m_wbb and m_wwbb.
All projected values are minimized.

## Input and geometry identities

The CSV reader checks finite values when parsing each coordinate.
The input digests, independent original-ID counts and answer digests in
the registries apply to all configurations. The layout hashes in
`anchors.csv` describe only the unrefined, single-stage 2M configurations
with initial size 256, seed 15485863, bundle 16 and projection cap 8.
They are kept for verification of that layout. For refined groups the
diagnostic CPU checker independently reconstructs thresholds, Morton
orders, projection assignments, envelopes and complete hit and prefix
images for the actual survivors. No solver-emitted layout hash serves
as its own reference.
