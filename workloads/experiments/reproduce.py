"""Collect the full matrix or reconstruct the per-process CSV from saved receipts."""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import benchmark
from checks import binding, check, digest, need
from plan import MEASUREMENTS, REGISTRY, GPU, SEQ, PAR, MORE, read
from protocol import FAILURES, parallel_order, restore, rounds, series, topology
from results import run_row
from settings import PARALLEL_THREADS

SCOPES = ('formal', 'external')
GROUPS = {'references': SEQ+GPU, 'skyray': ['SkyRay'], 'parallel': PAR+MORE}
FINAL = 'SkyRay_RUNS_FINAL.csv'
COLUMNS = (REGISTRY/'run_columns.txt').read_text().splitlines()


def registry():
    cells = {}
    for mode in SCOPES:
        planned, inputs = benchmark.schedule(dict(mode=mode))
        data = {x['dataset']: x for x in inputs}
        for c in planned:
            cells[c['cell']] = (mode, c, data[c['dataset']])
    need(len(cells)==1035, 'Incomplete registry')
    return cells


def validate_rounds(c, records, groups):
    key = c['cell']
    seq = rounds(c)
    runs = [int(x['run']) for x in records]
    if binding(c)[0]=='unsupported':
        need(runs==[0] and records[0]['status']=='UNSUPPORTED', 'Unsupported width '+key)
    elif runs==[0]:
        skipped = records[0]
        source = groups.get(skipped['reason'], [])
        need(skipped['status']=='SKIP_AFTER_TIMEOUT' and source and source[-1]['status']=='TIMEOUT'
             and source[-1]['campaign']==skipped['campaign'] and c['dist']!='REAL'
             and series(source[-1])==series(c) and int(source[-1]['n'])<int(c['n']),
             'Invalid skip '+key)
    else:
        need(runs and runs==list(seq[:len(runs)]), 'Missing or duplicate round '+key)
        need(all(r['status']=='OK' for r in records[:-1]) and
             (records[-1]['status'] in FAILURES or (records[-1]['status']=='OK' and len(runs)==len(seq))),
             'Incomplete cell or attempt after failure '+key)


def validated(rows, cells):
    """Enforce one source per scope and algorithm group, including excluded cells."""
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r['cell']].append(r)
    need(by_cell.keys()==cells.keys(), 'Expected exactly the registered cells')
    campaigns, releases, binaries = {}, {}, {}
    parallel = defaultdict(list)
    result = []
    for key,(mode,c,data) in cells.items():
        records = sorted(by_cell[key],key=lambda r:int(r['run']))
        validate_rounds(c,records,by_cell)
        part = next(p for p,names in GROUPS.items() if c['algorithm'] in names)
        for r in records:
            need(all(r[k]==v for k,v in c.items()) and r['kind']==data.get('kind','synthetic'),
                 'Changed parameters '+key)
            batch = r['campaign']
            need(batch and campaigns.setdefault((mode,part),batch)==batch, 'Mixed campaigns '+key)
            if int(r['run'])==0:
                need(r['phase']=='excluded' and not r['binary'], 'Invalid exclusion '+key)
            else:
                exe = binding(c)[0]
                need(r['mode']==mode and r['phase']==('audit' if int(c['audit']) else 'measured'),
                     'Invalid scope or phase '+key)
                need(r['binary'] and binaries.setdefault((batch,exe),r['binary'])==r['binary'] and
                     r['release'] and releases.setdefault(batch,r['release'])==r['release'],
                     'Changed binary or release '+key)
                need(r['input_sha256']==data['input_sha256'] and r['ref_sha256']==data['ref_sha256'],
                     'Changed input or answer '+key)
                if part=='parallel':
                    cpus = json.loads(r['cpu_list'])
                    need(len(cpus)==len(set(cpus))==PARALLEL_THREADS and r['batch_size']=='1',
                         'Wrong parallel CPU slot '+key)
                    parallel[mode].append(r)
                if r['status']=='OK':
                    need(r['exit_code']=='0' and r['ids_sha256']==data['ref_sha256'], 'Wrong IDs '+key)
                    metrics = {k[4:]:v for k,v in r.items() if k.startswith('cli_') and v!=''}
                    # The archived executable reported its earlier public name.
                    if c['algorithm']=='SkyAlign-Improved' and metrics.get('algorithm')=='skyalign-fixed':
                        need(metrics['variant']=='skyalign-fixed', 'Wrong variant '+key)
                        metrics.update(algorithm='skyalign-improved',variant='skyalign-improved')
                    check(c,metrics,int(data['ref_n']))
            result.append(r)
    priority = parallel_order()
    for rr in parallel.values():
        rr.sort(key=lambda r:r['started'])
        need(all(a['finished']<=b['started'] and
                 (priority[a['cell']],int(a['run'])) < (priority[b['cell']],int(b['run']))
                 for a,b in zip(rr,rr[1:])), 'Parallel CPU overlap or order mismatch')
    return result


def recorded(folder, cells, hashes):
    for mode in SCOPES:
        for part,names in GROUPS.items():
            path = folder/(mode+'-'+part+'.jsonl')
            need(digest(path)==hashes[path.name], 'Measurement checksum mismatch '+path.name)
            with path.open(encoding='utf-8') as stream:
                for line in stream:
                    r = json.loads(line)
                    key = r['cell'].replace('SkyAlign-Fixed','SkyAlign-Improved')
                    scope,c,data = cells[key]
                    need(mode==scope and c['algorithm'] in names, 'Unexpected measurement '+key)
                    if r['run']:
                        ident = r['identity']
                        spec = dict(ident['spec'])
                        for field in ('cell','role','algorithm'):
                            spec[field] = spec[field].replace('SkyAlign-Fixed','SkyAlign-Improved')
                        need(spec==c and r['options']==binding(c)[1] and ident['campaign']==r['campaign']
                             and int(ident['ref_n'])==int(data['ref_n']), 'Changed receipt '+key)
                    yield run_row(c,r,data.get('kind','synthetic'))


def measured(folders):
    for folder in folders:
        # Keep each source ledger separate and use the normal receipt and ID checks.
        info = json.loads((folder/'identity.json').read_text())
        need(digest(folder/'identity.json')==folder.name and info['mode'] in SCOPES,
             'Invalid campaign '+str(folder))
        records = restore(folder,info,folder.name)
        kinds = {d['dataset']:d.get('kind','synthetic') for d in info['datasets']}
        for c in info['plan']:
            for r in records[c['cell']].values():
                yield run_row(c,r,kinds[c['dataset']])


def export(rows, cells, target, expected=None):
    # The canonical schema includes optional fields absent from some profiles.
    buf = io.StringIO(newline='')
    writer = csv.DictWriter(buf,fieldnames=COLUMNS,lineterminator='\n')
    writer.writeheader()
    flat = [{k:str(v) for k,v in r.items()} for r in rows]
    ordered = validated(flat,cells)
    writer.writerows(ordered)
    data = buf.getvalue().encode('utf-8-sig')
    sha = hashlib.sha256(data).hexdigest()
    need(expected is None or sha==expected, 'Final CSV checksum mismatch')
    if target.exists():
        need(digest(target)==sha, 'Refusing to overwrite '+str(target))
    else:
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as f:
            f.write(data)
    print(target,len(cells),'cells',len(ordered),'records',len(COLUMNS),'columns')
    print(Counter((r['phase'],r['status']) for r in ordered))
    print('SHA-256',sha)


def collect(data,build,out):
    need(len(topology())>=PARALLEL_THREADS, 'The full study requires 24 physical CPU cores')
    timing = build/'timing/native/bin'
    diagnostic = build/'diagnostic/native/bin'
    folders = []
    for part,names in GROUPS.items():
        for mode in SCOPES:
            opt = dict(mode=mode,algorithms=names,out=out/part,single_campaign=True,
                       timing_bin=timing,diagnostic_bin=diagnostic,tools_bin=timing,serial_jobs=16,
                       data_dir=data/('synthetic' if mode=='formal' else 'external'),reference_dir=data/'ids')
            planned, inputs = benchmark.schedule(opt)
            # Status 3 can represent a closed scope with failed or timed-out cells.
            code = benchmark.run(opt,planned,inputs)
            need(code in (0,3),'Collection failed')
            folder, = (opt['out']/mode).iterdir()
            summary = read(folder/'report/SUMMARY.csv')
            need(len(summary)==len(planned) and {r['cell'] for r in summary}=={c['cell'] for c in planned}
                 and all(r['status'] not in ('PENDING','INCOMPLETE') for r in summary),
                 'Unfinished scope '+str(folder))
            folders.append(folder)
    return folders


def main(args):
    if len(args) in (2,3) and args[0]=='--replay':
        folder = MEASUREMENTS if len(args)==2 else Path(args[1])
        cells = registry()
        hashes = {name:h for h,name in (s.split() for s in (MEASUREMENTS/'replay.sha256').read_text().splitlines())}
        export(recorded(folder,cells,hashes),cells,Path(args[-1]),hashes[FINAL])
    elif len(args)==4 and args[0]=='--collect':
        data,build,out = [Path(p).resolve() for p in args[1:]]
        with benchmark.coordinator_lock():
            folders = collect(data,build,out)
            export(measured(folders),registry(),out/FINAL)
    elif len(args)>=4 and args[0]=='--merge':
        export(measured([Path(p).resolve() for p in args[2:]]),registry(),Path(args[1]))
    else:
        sys.exit('Usage: reproduce.py --replay [MEASUREMENTS] OUTPUT.csv\n'
                 '       reproduce.py --collect DATA_ROOT PROFILE_ROOT OUTPUT_ROOT\n'
                 '       reproduce.py --merge OUTPUT.csv CAMPAIGN_DIR CAMPAIGN_DIR ...')


if __name__=='__main__':
    main(sys.argv[1:])

