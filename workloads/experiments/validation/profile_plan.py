"""Validate a completed local profile handoff without starting a workload."""
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path
from profile_check import digest, require

PROTOCOL = os.environ.get("SKYRAY_PROFILE_PROTOCOL", "skyray-td-v1")


GPU_WIDTHS = {"skyalign": tuple(range(1, 33)), "skycell": (3,)}


def check_gpu(row, executables):
    key, width = row["exe_key"], int(row["d"])
    require(key in GPU_WIDTHS and row["algorithm"].lower() == key, row["cell"])
    entry = executables["timing"][key]
    declared = tuple(entry["widths"]) if "widths" in entry else (entry.get("width"),)
    require(declared == GPU_WIDTHS[key], "Unexpected supported dimensions for " + key)
    require(int(row["supported"]) == int(width in declared), row["cell"])


def check_precision(row, args):
    sdi = row["exe_key"] in ("sdi", "sdi-omp", "sdi-subset", "sdi-subset-omp")
    require(sdi == row["algorithm"].startswith("SDI"), "Inconsistent SDI entry")
    require(args.count("--double") == int(sdi), "Unexpected precision flags")
    require(args.count("--input-type") == 1 and args[args.index("--input-type") + 1] == "binary32", row["cell"])


def check(root, plan, inputs):
    root = Path(root).resolve()
    manifest = json.loads((root / "MANIFEST.json").read_text())
    require(manifest["protocol"] == PROTOCOL and root.name == manifest["freeze_id"], "Release identity mismatch")
    require(digest(plan) == manifest["plan_sha256"], "Plan identity")
    require(digest(root / "inputs.sha256") == manifest["inputs_sha256"], "Input manifest identity")
    table = {}
    for line in (root / "inputs.sha256").read_text().splitlines():
        sha, name = line.split("  ")
        require(Path(name).name == name and name not in table, name)
        require(len(sha) == 64 and sha == sha.lower(), name)
        table[name] = sha
    checked = set()
    hashes = set()
    for profile, entries in manifest["executables"].items():
        for key, entry in entries.items():
            path = Path(entry["path"])
            target = (root / path).resolve()
            require(not path.is_absolute() and root in target.parents and target.is_file(), path)
            require(target not in checked and entry["sha256"] not in hashes and digest(target) == entry["sha256"], key)
            require(entry["profile"] == profile and entry["key"] == key, key)
            require(path.parts == ("bin", profile, key), path)
            checked.add(target)
            hashes.add(entry["sha256"])
    oracle = manifest["oracle"]
    target = (root / oracle["path"]).resolve()
    require(not Path(oracle["path"]).is_absolute() and root in target.parents and target not in checked, "Oracle path")
    require(digest(target) == oracle["sha256"] and digest(target) not in hashes, "Oracle identity")
    with open(plan, encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == len({row["cell"] for row in rows}) == 870, "Configuration keys")
    require({row["file"] for row in rows} == set(table) and len(table) == 78, "Input set")
    expected_gpu = {(name[:-4], key) for name in table for key in GPU_WIDTHS}
    actual_gpu = [(r["dataset"], r["exe_key"]) for r in rows if r["worker"] == "gpu"]
    require(len(actual_gpu) == len(expected_gpu) and set(actual_gpu) == expected_gpu, "GPU coverage")
    if inputs:
        for name, sha in table.items():
            require(digest(Path(inputs) / name) == sha, name)
    require(Counter(r["exe_key"] for r in rows if r["algorithm"].startswith("SDI")) ==
            Counter({"sdi": 15, "sdi-omp": 15, "sdi-subset": 15, "sdi-subset-omp": 78}), "SDI coverage")
    used = set()
    groups = Counter()
    main = Counter()
    audits = Counter()
    unsupported = []
    processes = 0
    for row in rows:
        key, worker = row["exe_key"], row["worker"]
        n, d = int(row["n"]), int(row["d"])
        audit, supported = int(row["audit"]), int(row["supported"])
        require(audit in (0, 1) and supported in (0, 1), row["cell"])
        require(not row["input_sha256"] or row["input_sha256"] == table[row["file"]], row["file"])
        require(row["file"] == row["dataset"] + ".csv" and n > 0 and d >= 3, row["cell"])
        if worker == "gpu":
            check_gpu(row, manifest["executables"])
        if not supported:
            require(worker == "gpu" and key == "skycell" and d > 3, row["cell"])
            require(int(row["processes"]) == 0, row["cell"])
            unsupported.append((row["cell"], key, d, "SkyCell 3D only"))
            continue
        profile = "diagnostic" if audit else "timing"
        entry = manifest["executables"][profile][key]
        args = json.loads(row["args_json"])
        require(isinstance(args, list) and all(isinstance(a, str) for a in args), row["cell"])
        require(args.count("--check-tiles") == audit, row["cell"])
        require(args.count("{input}") == args.count("{output}") == 1, row["cell"])
        require(args[0] == "{input}" and args[args.index("--output") + 1] == "{output}", row["cell"])
        require(worker in ("native", "cpu", "gpu"), row["cell"])
        require(worker != "native" or key == "skyray", row["cell"])
        require(entry.get("width", d) == d, row["cell"])
        require(int(row["processes"]) == (1 if audit else 3) and int(row["warmups"]) == 0, row["cell"])
        require(int(row["measured"]) == (0 if audit else 3), row["cell"])
        require(args[args.index("--threads") + 1] == row["threads"], row["cell"])
        check_precision(row, args)
        if key == "skycell":
            require(args[args.index("--rho") + 1] == "7", row["cell"])
        if worker == "native":
            for name, col in [("method", "method"), ("sample-size", "sample_size"), ("seed", "seed"),
                              ("bundle", "bundle"), ("projections", "cap")]:
                if row[col] != "":
                    require(args[args.index("--" + name) + 1] == row[col], row["cell"])
            if row["method"] == "adaptive":
                require(args[args.index("--cutoff") + 1] == "11", row["cell"])
            if row["method"] == "sample-selective":
                require(args[args.index("--prune") + 1] == "single", row["cell"])
                if row["effective_a"]:
                    require(int(row["effective_a"]) == min(int(row["cap"]), (d + 2) // 3), row["cell"])
            if row["role"] == "main" and not audit:
                main[(row["file"], tuple(args))] += 1
            if row["role"] == "audit" and audit:
                audits[(row["file"], tuple(a for a in args if a != "--check-tiles"))] += 1
        used.add((profile, key))
        groups[(profile, worker)] += 1
        processes += int(row["processes"])
    require(groups == Counter({("timing", "cpu"): 339, ("timing", "gpu"): 93,
                               ("timing", "native"): 303, ("diagnostic", "native"): 72}), groups)
    require(len(unsupported) == 63 and processes == 2277, "Process counts")
    require(len(used) == 34 and len({k for p, k in used if p == "timing"}) == 33, "Key coverage")
    require(len(main) == 78 and len(audits) == 12, "Main and audit coverage")
    for run, count in audits.items():
        require(count == main[run] == 1, ("Audit parameters differ from main", run))
    return unsupported


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit("Expected RELEASE_DIR INPUT_DIR [PLAN_CSV]")
    path = Path(sys.argv[1])
    plan = Path(sys.argv[3]) if len(sys.argv) == 4 else path / "SkyRay_870.csv"
    excluded = check(path, plan, sys.argv[2])
    print("870 configurations validated, unsupported", len(excluded))
