"""Run the release benchmark on Linux. All algorithm processes run serially."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess as sp
import sys
import tempfile
from collections import defaultdict, Counter

from checks import check, digest, metrics, need, refcheck
from plan import ROOT, make, read, write
import controls
import results

BASE = ROOT.parents[1]
BIN = Path(os.getenv('SKYRAY_BENCH_BIN', BASE / 'bin')).resolve()
ADAPTERS = json.loads((ROOT / 'adapters.example.json').read_text())
HASHES = {name: h for h, name in (line.split() for line in (ROOT / 'inputs.sha256').read_text().splitlines())}


def arguments():
    options = dict(data_dir=BASE/'workloads/syndata/float', out=BASE/'results', dry_run=False)
    args = iter(sys.argv[1:])
    for arg in args:
        if arg in ('--quick', '--full'):
            need('mode' not in options, 'Choose one mode')
            options['mode'] = 'quick' if arg == '--quick' else 'formal'
        elif arg == '--dry-run':
            options['dry_run'] = True
        elif arg in ('--datasets','--algorithms','--roles','--data-dir','--out','--real'):
            value = next(args, '')
            need(value and not value.startswith('--'), 'Missing value for ' + arg)
            key = arg[2:].replace('-', '_')
            options[key] = Path(value).resolve() if key in ('data_dir','out','real') else value.split(',')
        else:
            print('benchmark.py --quick|--full [--dry-run] [--datasets ID,...] [--algorithms NAME,...] '
                  '[--roles ROLE,...] [--data-dir DIR] [--out DIR] [--real CSV]')
            sys.exit(0 if arg == '--help' else 2)
    need('mode' in options, 'Specify --quick or --full')
    return options


def schedule(opt):
    def stringify(rows):
        return [{k: '' if v is None else str(v) for k,v in x.items()} for x in rows]
    data, cells = make(opt.get('real'))
    data = stringify(x for x in data if x['scope'] != 'reserve')
    cells = stringify(cells)
    need([x for x in cells if x['dist'] != 'REAL'] == read(ROOT/'cells.csv'), 'Plan mismatch')
    need([x for x in data if x['scope'] != 'real'] == read(ROOT/'datasets.csv'), 'Dataset mismatch')
    if opt['mode'] == 'quick':
        quick = {x['dataset']:x for x in read(ROOT/'quick.csv')}
        for row in data:
            if row['file'] in quick:
                q = quick[row['file']]
                need((row['input_sha256'],row['ref_sha256'],row['ref_n']) ==
                     (q['input_sha256'],q['ids_sha256'],q['skyline_n']), 'Quick anchor mismatch')
        cells = [x for x in cells if x['dataset']+'.csv' in quick and
                 (x['role']=='main' or x['worker'] in ('cpu','gpu'))]
    selected = cells
    for key, field in [('datasets','dataset'),('algorithms','algorithm'),('roles','role')]:
        if key in opt:
            names = {v.removesuffix('.csv').lower() for v in opt[key]}
            need(names <= {c[field].lower() for c in cells}, 'Unknown '+field)
            selected = [c for c in selected if c[field].lower() in names]
    need(selected, 'Empty selection')
    return selected, [x for x in data if any(c['dataset']==x['dataset'] for c in selected)]


def binding(c):
    adapter = ADAPTERS.get(c['algorithm'])
    if adapter:
        if int(c['d']) not in adapter['widths']:
            return 'unsupported', []
        if adapter['name'].startswith('sdi'):
            need(adapter['args']==['--double'], 'SDI requires exact binary32 widening')
            return adapter['file'], ['--input-type','binary32',*adapter['args'],'--threads',c['threads']]
        return adapter['file'].format(d=c['d']), ['--input-type','binary32','--threads',c['threads'],*adapter['args']]
    name = 'counters' if int(c['audit']) else 'skyray'
    return name, json.loads(c['argv'])


def prepare(row, directory, folder):
    path = directory/row['file']
    expected = row['input_sha256'] or HASHES[path.name]
    if not path.exists():
        need(row['scope']!='real', 'Missing real input')
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory,delete=False) as f:
            tmp = Path(f.name)
            try:
                sp.run([BIN/'synthdata',row['dist'],row['d'],row['n'],'float','--seed',row['seed']],stdout=f,check=True)
                need(digest(tmp)==expected, 'Generated input mismatch')
                os.link(tmp,path)
            finally:
                tmp.unlink(missing_ok=True)
    need(digest(path)==expected, 'Input checksum mismatch: '+str(path))
    if row['ref_sha256']:
        return path, expected, row['ref_sha256'], int(row['ref_n'])
    ids = folder/(row['dataset']+'.oracle')
    receipt = ids.with_suffix('.sha256')
    if ids.exists():
        need(receipt.exists() and receipt.read_text()==digest(ids), 'Oracle identity mismatch')
    else:
        tmp = ids.with_suffix('.partial')
        sp.run([BIN/'skyline-oracle',path,'binary32',row['d'],tmp],check=True,
               env=dict(os.environ,OMP_NUM_THREADS='8'))
        refcheck(tmp,int(row['n']))
        receipt.write_text(digest(tmp))
        tmp.replace(ids)
    sha,count = refcheck(ids,int(row['n']))
    return path,expected,sha,count


def capture(*cmd):
    try:
        p = sp.run(cmd,capture_output=True,text=True,cwd=BASE)
        return p.stdout.strip() if not p.returncode else 'unavailable'
    except FileNotFoundError:
        return 'unavailable'


def identity(cells, data, bins, opt, cores):
    sources = {}
    for directory in ('include','references','src','workloads/experiments','workloads/syndata'):
        for p in sorted((BASE/directory).rglob('*')):
            if p.is_file() and p.suffix not in ('.pyc','.ids') and not (directory=='workloads/syndata' and p.parent!=BASE/directory):
                sources[str(p.relative_to(BASE))] = digest(p)
    for name in ('Makefile','CMakeLists.txt'):
        sources[name] = digest(BASE/name)
    cuda = Path(os.getenv('CUDA_HOME','/usr/local/cuda'))
    return dict(commit=capture('git','rev-parse','HEAD'),diff=capture('git','diff','HEAD'),
                status=capture('git','status','--porcelain'),sources=sources,cores=cores,
                binaries={k:digest(v) if v.is_file() else None for k,v in bins.items()},
                paths={k:str(v) for k,v in bins.items()},mode=opt['mode'],inputs=str(opt['data_dir']),
                cpu=capture('lscpu','-p=CPU,CORE,SOCKET'),gpu=capture('nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv'),
                arch=os.getenv('CUDA_ARCH','89'),compiler=capture(os.getenv('CXX','g++'),'--version'),
                cuda=capture(str(cuda/'bin/nvcc'),'--version'),plan=cells,datasets=data)


def launch(c, index, info, folder, ident, data):
    name, flags = binding(c)
    exe = Path(info['paths'][name])
    path, sha, ref, count = data
    cpus = info['cores'][:int(c['threads'])]
    need(len(cpus)==int(c['threads']), 'Insufficient physical cores')
    need(digest(exe)==info['binaries'][name], 'Binary changed')
    ids = folder/'first.ids'
    cmd = ['taskset','--cpu-list',','.join(map(str,cpus)),str(exe),str(path),*flags,'--output',str(ids)]
    ident.update(command=cmd,identity=dict(spec=c,mode=info['mode'],release=info['commit'],
                 campaign=ident['campaign'],binary=info['binaries'][name],input_sha256=sha,ref_sha256=ref,ref_n=count))
    env = dict(os.environ,OMP_NUM_THREADS=c['threads'],OMP_PLACES='cores',OMP_PROC_BIND='close',
               OMP_DYNAMIC='FALSE',LC_ALL='C',CUDA_MODULE_LOADING='EAGER',CUDA_VISIBLE_DEVICES='0')
    with (folder/'stdout').open('wb') as stdout, (folder/'stderr').open('wb') as stderr:
        proc = sp.run(cmd,stdout=stdout,stderr=stderr,env=env,timeout=int(c['deadline_s']))
    ident['exit_code'] = proc.returncode
    err = (folder/'stderr').read_text(errors='replace')
    if proc.returncode:
        ident['reason'] = err[-500:]
        if 'out of memory' in err.lower() or 'bad_alloc' in err or 'MemoryAllocation' in err:
            return 'OOM'
        if name == 'skyalign' and proc.returncode == 2:
            return 'ERROR'  # A bound width was rejected at runtime.
        return {124:'TIMEOUT',2:'UNSUPPORTED'}.get(proc.returncode,'ERROR')
    m = metrics((folder/'stdout').read_text())
    ident['metrics'] = m
    try:
        got,n = refcheck(ids,int(c['n']))
    except (ValueError,OSError) as exc:
        ident['reason'] = str(exc)
        return 'WRONG_ID'
    ident['ids_sha256'] = got
    if got!=ref or n!=count:
        return 'WRONG_ID'
    check(c,m,count)
    need(digest(exe)==info['binaries'][name], 'Binary changed during execution')
    adapter = ADAPTERS.get(c['algorithm'])
    if adapter:
        need(m['algorithm']==m['variant']==adapter['name'], 'Algorithm mismatch')
        need(m['coordinate_type']==('binary64' if name.startswith(('bskytree','sdi')) or name=='skycell' else 'binary32'), 'Precision mismatch')
        if adapter['matrix'] or name=='skyalign':
            need(int(m['compiled_d'])==int(c['d']), 'Width mismatch')
        if name=='skycell':
            need(m['rho']=='7','SkyCell depth')
    else:
        need(float(m.get('iqr',0))==0 and ('count_dominated' in m)==(name=='counters'), 'Build or encoding mismatch')
    return 'OK'


def order(cells):
    groups = defaultdict(list)
    for c in cells:
        groups[c['stage'],c['dataset']].append(c)
    for (stage,ds),group in groups.items():
        base = sorted(group,key=lambda c:c['cell'])
        random.Random('20260224/'+stage+'/'+ds).shuffle(base)
        for i in (-1,0,1,2,3):
            subset = [c for c in base if (i==-1)==bool(int(c['audit']))]
            if subset:
                k = max(0,i)%len(subset)
                for c in subset[k:]+subset[:k]:
                    yield c,i


def run(opt,cells,rows):
    import datetime
    import time
    physical = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        physical.setdefault((topology/'thread_siblings_list').read_text(),cpu)
    names = {binding(c)[0] for c in cells} - {'unsupported'}
    if any(not x['ref_sha256'] for x in rows):
        names.add('skyline-oracle')
    names.add('synthdata')
    bins = {name:controls.build_counters() if name=='counters' else BIN/name for name in sorted(names)}
    info = identity(cells,rows,bins,opt,list(physical.values())[:8])
    info['build_options'] = {key:os.environ.get(key,'') for key in
        ('CXX','CXXFLAGS','CUDA_HOME','CUDAHOSTCXX','NVCC','NVCCFLAGS','CUDA_ARCH','OPTIX_ROOT','SKYRAY_COMPUTE','HOST_FLAGS')}
    info['host'] = capture('uname','-a')
    encoded = json.dumps(info,sort_keys=True,indent=2)
    campaign = hashlib.sha256(encoded.encode()).hexdigest()
    root = opt['out']/opt['mode']/campaign
    root.mkdir(exist_ok=True,parents=True)
    print('Output',root,flush=True)
    (root/'identity.json').write_text(encoded)
    write(root/'plan.csv',cells)
    write(root/'datasets.csv',rows)
    ledger = root/'ledger.jsonl'
    previous = defaultdict(dict)
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            record = json.loads(line)
            key,i = record['cell'],record['run']
            need(record['campaign']==campaign and i not in previous[key],'Ledger mismatch')
            previous[key][i] = record
            if record['status']=='OK':
                raw = root/'raw'/key/str(i)
                need(digest(raw/'first.ids')==record['ids_sha256']==record['identity']['ref_sha256'],'Saved ID mismatch')
                need(metrics((raw/'stdout').read_text())==record['metrics'],'Log mismatch')
    ready = {}
    for row in rows:
        try:
            ready[row['dataset']] = prepare(row,opt['data_dir'],root)
        except (OSError,ValueError,sp.CalledProcessError) as exc:
            print(row['dataset'],exc,flush=True)

    for c,i in order(cells):
        key,ds = c['cell'],c['dataset']
        old = previous[key]
        if i in old or any(r['status']!='OK' for r in old.values()):
            continue
        name,_ = binding(c)
        rec = dict(cell=key,run=i,phase='audit' if i<0 else 'warmup' if i==0 else 'measured',
                   campaign=campaign,started=datetime.datetime.now(datetime.timezone.utc).isoformat())
        folder = root/'raw'/key/str(i)
        start = time.monotonic()
        try:
            if name=='unsupported':
                rec.update(status='UNSUPPORTED',reason=ADAPTERS[c['algorithm']]['reason'])
            elif not info['binaries'][name] or ds not in ready:
                rec.update(status='MISSING',reason='Missing executable or unverified input')
            elif c['stage'] in ('03_gpu','07_cpu') and c['anchor']=='0' and any(
                other['stage']==c['stage'] and other['role']==c['role'] and other['dist']==c['dist']
                and other['d']==c['d'] and int(other['n'])<int(c['n']) and
                any(r['status']=='TIMEOUT' for r in previous[other['cell']].values()) for other in cells):
                rec.update(status='SKIP_AFTER_TIMEOUT')
            else:
                folder.mkdir(parents=True)
                rec['status'] = launch(c,i,info,folder,rec,ready[ds])
        except sp.TimeoutExpired:
            rec['status']='TIMEOUT'
        except (ValueError,OSError,KeyError) as exc:
            rec.update(status='INVALID',reason=str(exc))
        rec['wall_s']=time.monotonic()-start
        with ledger.open('a') as f:
            print(json.dumps(rec),file=f,flush=True)
            os.fsync(f.fileno())
        old[i]=rec
        print(key,i,rec['status'],rec.get('reason',''),flush=True)
    results.build(root,opt['mode'])
    table=read(root/'report/SUMMARY.csv')
    print('Dataset Algorithm Role Threads IDs Build(ms) Query(ms) Total(ms) ID-checks Status')
    for row in table:
        print(*(row.get(k,'') for k in ('dataset','algorithm','role','threads','skyline_n','time_build','time_query_first','time_total','id_checks','status')))
    counts=Counter(r['status'] for r in table)
    print('Coverage',counts)
    if opt['mode']=='formal' and not any(k in opt for k in ('datasets','roles','algorithms')) and not any(x['scope']=='real' for x in rows):
        print('Missing real dataset registrations')
        return 3
    complete=all(row['status'] in ('OK','AUDITED') or (row['status']=='UNSUPPORTED' and binding(row)[0]=='unsupported') for row in table)
    return 0 if complete else 3


def main():
    opt=arguments()
    cells,rows=schedule(opt)
    print(len(rows),'datasets',len(cells),'cells',sum(int(c['audit']) for c in cells),'audits',
          sum(binding(c)[0]=='unsupported' for c in cells),'unsupported')
    opt['out'].mkdir(parents=True,exist_ok=True)
    if opt['dry_run']:
        write(opt['out']/(opt['mode']+'-plan.csv'),[dict(c,executable=binding(c)[0],options=json.dumps(binding(c)[1])) for c in cells])
        return 0
    (BASE/'build').mkdir(exist_ok=True)
    with (BASE/'build/benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run(opt,cells,rows)

if __name__=='__main__':
    sys.exit(main())
