"""Validate profile output against an independent, ordered ID sequence."""
import hashlib
import math
from pathlib import Path

TIMES = ("time_build", "time_query_first", "time_total")
AUDIT = ("candidate_n", "rays_done", "tiles", "slots", "projection_count",
         "bytes_masks", "bytes_tile_hits", "tile_hits", "tile_pairs")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fields(text):
    pairs = [line.split("=", 1) for line in text.splitlines() if "=" in line]
    result = dict(pairs)
    require(len(pairs) == len(result), "Duplicate field")
    return result


def integer(row, name):
    value = float(row[name])
    require(value.is_integer() and value >= 0, name)
    return int(value)


def validate_fields(row, profile, backend, expected=None, audit=False):
    require(profile in ("timing", "diagnostic") and row["build_profile"] == profile, "Wrong profile")
    require(backend in ("native", "cpu", "gpu"), "Invalid backend")
    for key in ("algorithm", "variant", "n", "d", "input_type", "coordinate_type", "threads_requested", "skyline_n"):
        require(row.get(key), key)
    if row["algorithm"] in ("sdi", "sdi-omp", "sdi-subset", "sdi-subset-omp"):
        require(row["input_type"] == "binary32" and row["coordinate_type"] == "binary64", "SDI precision")
        if profile == "diagnostic":
            require(integer(row, "bytes_input_adapter") == 8 * integer(row, "n") * integer(row, "d"),
                    "SDI adapter size")
    if row["algorithm"] == "skycell":
        require(row["input_type"] == row["coordinate_type"] == "binary32", "SkyCell precision")
        require(row["variant"] == "skycell" and integer(row, "rho") == 7, "SkyCell parameters")
        require(integer(row, "d") == 3 or (integer(row, "n") == 0 and integer(row, "d") == 0), "SkyCell dimension")
        if profile == "diagnostic":
            require(integer(row, "bytes_input_adapter") == 0, "SkyCell unexpected conversion")
    if row["algorithm"] in ("skyalign", "skyalign-improved"):
        limit = 20 if row["algorithm"] == "skyalign" else 32
        require(row["variant"] == row["algorithm"] and row["input_type"] == "binary32", "SkyAlign identity")
        require(integer(row, "compiled_d") == integer(row, "d") <= limit, "SkyAlign dispatch")
        require(integer(row, "d") > 0 or integer(row, "n") == 0, "Empty width")
        require(row["coordinate_type"] == "binary32", "SkyAlign precision")
    for key, value in (expected or {}).items():
        if isinstance(value, int):
            require(integer(row, key) == value, key)
        else:
            require(row[key] == value, key)
    if profile == "timing":
        require(not audit, "Audit requested with timing")
        require({k for k in row if k.startswith("time_")} == set(TIMES), "Unexpected timers")
        require(not any(k.startswith(("dt_", "count_", "bytes_")) for k in row), "Diagnostic counters")
        require("tiles_checked" not in row and "rays_done" not in row, "Unexpected audit")
        build, query, total = (float(row[t]) for t in TIMES)
        require(all(math.isfinite(x) and x >= 0 for x in (build, query, total)), "Invalid timer")
        require(total > 0 and abs(build + query - total) <= 0.00001, "Inconsistent Total Time")
    if audit:
        require(row["tiles_checked"] == "1", "Audit incomplete")
        for key in AUDIT:
            integer(row, key)
        n = integer(row, "candidate_n")
        slots = integer(row, "slots")
        count = integer(row, "rays_done")
        tiles = integer(row, "tiles")
        bands = integer(row, "projection_count")
        bundle = integer(row, "bundle")
        require(n > 0 and bundle > 0 and 0 < count <= slots and tiles == (n + 1023) // 1024, "Tile dimensions")
        require(slots == (n + bundle - 1) // bundle + bands - 1, "Slot count")
        require(integer(row, "tile_pairs") == count * tiles, "Pair count")
        require(0 < integer(row, "tile_hits") <= count * tiles, "Hit count")
        require(integer(row, "bytes_masks") == 128 * bands * integer(row, "d") * ((n + 31) // 32), "Mask size")
        require(integer(row, "bytes_tile_hits") == 4 * slots * ((tiles + 31) // 32), "Hit buffer size")


def validate(row, profile, backend, output, reference, expected=None, audit=False):
    validate_fields(row, profile, backend, expected, audit)
    require(Path(output).read_bytes() == reference, "Complete IDs differ")
    require(integer(row, "skyline_n") == reference.count(b"\n"), "Reported ID count")
