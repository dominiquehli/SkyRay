"""Build the separate Diagnostic executable from the current source."""
import os
from pathlib import Path
import subprocess as sp
import sys
import hashlib
from checks import digest

scripts = Path(__file__).resolve().parent
root = scripts.parents[1]


def build_counters():
    files = sorted(p for directory in ('include','src') for p in (root/directory).rglob('*') if p.is_file())
    manifest = ''.join(f'{digest(p)}  {p.relative_to(root)}\n' for p in files)
    script = scripts/'make_counters.py'
    settings = [os.getenv(k,'') for k in ('CXX','CUDA_ARCH','CUDA_HOME','CUDAHOSTCXX','OPTIX_ROOT','HOST_FLAGS','NVCCFLAGS','SKYRAY_COMPUTE')]
    key = hashlib.sha256((manifest + digest(script) + repr(settings)).encode()).hexdigest()[:16]
    base = root/'build'/'controls'/'counters'/key
    base.mkdir(parents=True,exist_ok=True)
    source = base/'source'
    if not source.exists():
        (base/'source.sha256').write_text(manifest)
        sp.run([sys.executable,script,root,base/'new',base/'source.sha256'],check=True)
        (base/'new').rename(source)
    with (base/'build.log').open('a') as log:
        sp.run(['make','-C',source/'src','-j6','SKYRAY_PROFILE=diagnostic','skyray'],stdout=log,stderr=sp.STDOUT,check=True)
    return source/'bin/diagnostic/skyray'

if __name__ == '__main__':
    print(build_counters())
