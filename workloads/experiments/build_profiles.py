"""Build the two isolated release trees. This script never runs benchmark jobs."""
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys

scripts = Path(__file__).resolve().parent
root = scripts.parents[1]


def run(*args):
    print("build", *args, flush=True)
    subprocess.run(args, check=True, cwd=root)


def build(base, tool, profile, jobs):
    folder = base / profile
    folder.mkdir(parents=True, exist_ok=False)
    subset = folder / "subset.sha256"
    files = sorted(p for directory in ("src", "include") for p in (root / directory).rglob("*") if p.is_file())
    subset.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(root)}\n" for p in files))
    objects = folder / "native"
    dest = objects / "bin"
    if tool == "cmake":
        cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
        run("cmake", "-S", root, "-B", objects, "-DCMAKE_BUILD_TYPE=Release",
            "-DCMAKE_CXX_STANDARD=17", "-DCMAKE_CXX_STANDARD_REQUIRED=ON",
            "-DCMAKE_CXX_EXTENSIONS=OFF", "-DCMAKE_CUDA_EXTENSIONS=OFF",
            "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={dest}",
            f"-DCMAKE_CUDA_ARCHITECTURES={os.environ.get('CUDA_ARCH', '89')}",
            f"-DCMAKE_CUDA_COMPILER={os.environ.get('NVCC', cuda / 'bin/nvcc')}",
            f"-DCMAKE_CUDA_HOST_COMPILER={shutil.which(os.environ.get('CUDAHOSTCXX', os.environ.get('CXX', 'c++')))}",
            f"-DOPTIX_ROOT={os.environ['OPTIX_ROOT']}", f"-DSKYRAY_PROFILE={profile}",
            "-DSKYRAY_REFERENCES=ON")
        run("cmake", "--build", objects, "--parallel", jobs, "--verbose", "--target", "profile-references", "skyray", "synthdata")
    else:
        run("make", "-C", root, "-j", jobs, f"SKYRAY_PROFILE={profile}",
            f"BUILD={objects / 'obj'}", f"BIN={dest}", "skyray", "references", "oracle", "synthdata")


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] not in ("cmake", "make"):
        raise SystemExit("Usage: build_profiles.py cmake|make NEW_OUTPUT [timing|diagnostic]")
    output = Path(sys.argv[2]).resolve()
    profiles = sys.argv[3:] or ["timing", "diagnostic"]
    for name in profiles:
        if name not in ("timing", "diagnostic"):
            raise SystemExit("Unknown profile")
        build(output, sys.argv[1], name, os.environ.get("JOBS", "6"))
