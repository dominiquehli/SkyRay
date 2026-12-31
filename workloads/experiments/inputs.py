"""Generate or verify registered input and independent answer files outside the source tree."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from checks import digest, need, refcheck
from plan import ROOT, REGISTRY, read


def registry(scope):
    if scope == 'external':
        return read(REGISTRY / 'external.csv')
    need(scope == 'synthetic', 'Expected synthetic or external')
    answers = {r['dataset']:r for r in read(REGISTRY / 'synthetic.csv')}
    data = read(REGISTRY / 'datasets.csv')
    need(len(answers) == len(data) == 78, 'Incomplete synthetic registry')
    return [dict(row, **answers[row['dataset']]) for row in data]


def produce(path, write, verify):
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            write(part)
            verify(part)
            os.link(part, path)
    else:
        verify(path)


def process(row, directory, answers, tools, generate):
    tag = row['dataset']
    source = directory / row['file']
    ids = answers / (tag + '.ids')

    def check_source(path):
        need(digest(path) == row['input_sha256'], tag + ' input mismatch')

    def check_ids(path):
        need(refcheck(path, int(row['n'])) == (row['ref_sha256'], int(row['ref_n'])), tag + ' ID mismatch')

    def create(path):
        with path.open('xb') as f:
            subprocess.run([tools/'synthdata',row['dist'],row['d'],row['n'],'float','--seed',row['seed']],
                           stdout=f, check=True, env=dict(os.environ, LC_ALL='C'))

    def oracle(path):
        subprocess.run([tools/'skyline-oracle',source,'binary32',row['d'],path], check=True,
                       env=dict(os.environ, OMP_NUM_THREADS='8', OMP_DYNAMIC='FALSE', LC_ALL='C'))

    if generate and 'dist' in row:
        produce(source, create, check_source)
    else:
        check_source(source)
    if row.get('id_map_sha256'):
        need(digest(directory/row['id_map']) == row['id_map_sha256'], tag + ' source ID map mismatch')
    if generate:
        produce(ids, oracle, check_ids)
    else:
        check_ids(ids)
    print(tag, row['ref_n'], row['input_sha256'], row['ref_sha256'], flush=True)


if __name__ == '__main__':
    if len(sys.argv) not in (5, 6) or sys.argv[1] not in ('verify','prepare'):
        sys.exit('inputs.py verify|prepare synthetic|external DATA_DIR REFERENCE_DIR [TOOLS_BIN]')
    action, scope, data, refs = sys.argv[1:5]
    tools = Path(sys.argv[5]) if len(sys.argv) == 6 else ROOT.parents[1]/'bin/timing'
    for entry in registry(scope):
        process(entry, Path(data), Path(refs), tools, action == 'prepare')
