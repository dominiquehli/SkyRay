"""Prepare the verified source subset for the separate Diagnostic build."""
from pathlib import Path
import shutil
import sys

from source_subset import validated


def prepare(root, out, manifest):
    files = validated(root, manifest)
    out.mkdir(parents=True, exist_ok=False)
    for name in files:
        (out / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, out / name)


if __name__ == '__main__':
    if len(sys.argv) != 4:
        sys.exit('make_counters.py SOURCE_DIR NEW_DIRECTORY SOURCE.sha256')
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3])
