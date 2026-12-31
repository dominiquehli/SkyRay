"""Replay each algorithm patch against its own clean, unmodified upstream files."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checks import digest, need
from plan import ROOT, write

BASE=ROOT.parents[1]
REFS=BASE/'references'


def verify(root, name, actual):
    entries={}
    for line in (root/name).read_text().splitlines():
        h,f=line.split('  ')
        need(f not in entries and f in actual and digest(root/f)==h,'Digest mismatch '+f)
        entries[f]=h
    need(entries.keys()==actual,actual-entries.keys())


def sources():
    files={p.relative_to(BASE).as_posix() for p in REFS.rglob('*') if p.is_file() and
           (p.suffix in ('.h','.cpp','.cu','.cuh','.py') or p.name in ('PATCH.diff','PATCH.improved.diff'))}
    verify(BASE,'references/sources.sha256',files)
    for project in ('BSkyTree','SkyCell'):
        required={Path(f).name for f in files if Path(f).parent==Path('references')/project}
        verify(REFS/project,'required.sha256',required)
    print(len(files),'reference files and both project manifests verified')


def replay(bases,report):
    originals={}
    for line in (REFS/'upstream.sha256').read_text().splitlines():
        h,key=line.split('  ')
        project,name=key.split('/',1)
        need(name not in originals.setdefault(project,{}),'Duplicate upstream file')
        originals[project][name]=h
    need(sum(map(len,originals.values()))==52,'Upstream file coverage')
    records=[]
    for label in ('BSkyTree','SkyBench','SkyCell','SkyCube','SkyCube-Improved'):
        project=label.removesuffix('-Improved')
        improved=label!=project
        patch=REFS/project/('PATCH.improved.diff' if improved else 'PATCH.diff')
        final=REFS/project/('improved' if improved else '')
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            for name,h in originals[project].items():
                src=bases/project/name
                need(digest(src)==h,'Wrong upstream file '+str(src))
                (work/name).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(src,work/name)
            def apply(*args):
                subprocess.run(['git','-c','core.autocrlf=false','apply','--no-index',
                                '--whitespace=nowarn',*args,patch],cwd=work,check=True)
            apply('--check')
            apply()
            expected=originals[project]
            need({str(p.relative_to(work)) for p in work.rglob('*') if p.is_file()}==expected.keys(),
                 'Unexpected patch scope')
            rows=[]
            for name,h in expected.items():
                target=(final/name).read_bytes()
                need((work/name).read_bytes()==target,'Patch output differs '+name)
                rows.append(dict(project=label,file=name,original=h,forward=digest(work/name)))
            apply('--check','--reverse')
            apply('--reverse')
            for row in rows:
                row['reverse']=digest(work/row['file'])
                need(row['reverse']==row['original'],'Reverse mismatch')
            records.extend(rows)
    need(len(records)==59,'Patch coverage')
    write(report,records)
    print(len(records),'file instances verified in both directions')


if __name__=='__main__':
    if len(sys.argv) not in (1,3):
        sys.exit('patches.py [UPSTREAM_DIRECTORIES OUTPUT_CSV]')
    sources()
    if len(sys.argv)==3:
        replay(Path(sys.argv[1]),Path(sys.argv[2]))
