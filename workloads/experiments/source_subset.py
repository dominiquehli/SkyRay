from pathlib import Path
from checks import digest, need

def validated(root, manifest):
    files = []
    for line in Path(manifest).read_text().splitlines():
        sha, name = line.split()
        need(Path(name).parts[0] in ('src', 'include') and '..' not in Path(name).parts, 'invalid source')
        need(digest(root / name) == sha, 'source changed: ' + name)
        files.append(name)
    return files
