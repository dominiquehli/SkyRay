"""Run the release benchmark on Linux. Separate timing, validation and diagnostic work."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess as sp
import sys
import tempfile
from collections import defaultdict, Counter

from checks import ADAPTERS, check, digest, metrics, need, refcheck
from plan import ROOT, make, read, write
import results

BASE = ROOT.parents[1]
HASHES = {name: h for h, name in (line.split() for line in (ROOT / 'inputs.sha256').read_text().splitlines())}


def arguments():
    options = dict(data_dir=BASE/'workloads/syndata/float', out=BASE/'results', dry_run=False,
                   timing_bin=BASE/'bin/timing', diagnostic_bin=BASE/'bin/diagnostic', serial_jobs=16)
    args = iter(sys.argv[1:])
    for arg in args:
        if arg in ('--quick', '--full'):
            need('mode' not in options, 'Choose one mode')
            options['mode'] = 'quick' if arg == '--quick' else 'formal'
        elif arg == '--dry-run':
            options['dry_run'] = True
        elif arg == '--serial-jobs':
            options['serial_jobs'] = int(next(args, '0'))
            need(1 <= options['serial_jobs'] <= 16, 'Use 1 to 16 single-thread jobs')
        elif arg in ('--timing-bin','--diagnostic-bin','--tools-bin','--cells-file','--reference-dir','--datasets','--algorithms','--roles','--data-dir','--out','--real'):
            value = next(args, '')
            need(value and not value.startswith('--'), 'Missing value for ' + arg)
            key = arg[2:].replace('-', '_')
            options[key] = Path(value).resolve() if key not in ('datasets','algorithms','roles') else value.split(',')
        else:
            print('benchmark.py --quick|--full [--dry-run] [--datasets ID,...] [--algorithms NAME,...] '
                  '[--roles ROLE,...] [--cells-file CSV] [--data-dir DIR] [--out DIR] [--real CSV] '
                  '[--timing-bin DIR] [--diagnostic-bin DIR] [--tools-bin DIR] [--reference-dir DIR] [--serial-jobs N]')
            sys.exit(0 if arg == '--help' else 2)
    need('mode' in options, 'Specify --quick or --full')
    options.setdefault('tools_bin', options['timing_bin'])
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
    if 'cells_file' in opt:
        selection = read(opt['cells_file'])
        need(selection and all(set(x)=={'cell'} for x in selection), 'Expected one CSV column named cell')
        keys = [x['cell'] for x in selection]
        need(len(keys) == len(set(keys)), 'Duplicate cell')
        wanted = set(keys)
        need(wanted <= {c['cell'] for c in selected}, 'Unknown or filtered cell')
        selected = [c for c in selected if c['cell'] in wanted]
    need(selected, 'Empty selection')
    need(len({c['cell'] for c in selected}) == len(selected), 'Duplicate plan entry')
    for c in selected:
        need(c['warmups']=='0' and c['measured']==('0' if int(c['audit']) else '3')
             and c['deadline_s']=='600', 'Unexpected measurement protocol')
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
    name = 'diagnostic/skyray' if int(c['audit']) else 'skyray'
    return name, json.loads(c['argv'])


def prepare(row, directory, folder, tools, reference_dir=None):
    path = directory/row['file']
    expected = row['input_sha256'] or HASHES[path.name]
    if not path.exists():
        need(row['scope']!='real', 'Missing real input')
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory,delete=False) as f:
            tmp = Path(f.name)
            try:
                sp.run([tools/'synthdata',row['dist'],row['d'],row['n'],'float','--seed',row['seed']],stdout=f,check=True)
                need(digest(tmp)==expected, 'Generated input mismatch')
                os.link(tmp,path)
            finally:
                tmp.unlink(missing_ok=True)
    need(digest(path)==expected, 'Input checksum mismatch: '+str(path))
    if reference_dir is not None:
        external = reference_dir / (row['dataset'] + '.ids')
        if external.is_file():
            sha, count = refcheck(external, int(row['n']))
            if row['ref_sha256']:
                need((sha,count) == (row['ref_sha256'],int(row['ref_n'])), 'Reference mismatch')
            return path, expected, sha, count
    if row['ref_sha256']:
        return path, expected, row['ref_sha256'], int(row['ref_n'])
    ids = folder/(row['dataset']+'.oracle')
    receipt = ids.with_suffix('.sha256')
    if ids.exists():
        need(receipt.exists() and receipt.read_text()==digest(ids), 'Oracle identity mismatch')
    else:
        tmp = ids.with_suffix('.partial')
        sp.run([tools/'skyline-oracle',path,'binary32',row['d'],tmp],check=True,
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
            if directory == 'workloads/experiments' and p.parent not in (ROOT,ROOT/'validation'):
                continue
            if p.is_file() and p.suffix not in ('.pyc','.ids') and not (directory=='workloads/syndata' and p.parent!=BASE/directory):
                sources[str(p.relative_to(BASE))] = digest(p)
    for name in ('Makefile','CMakeLists.txt'):
        sources[name] = digest(BASE/name)
    cuda = Path(os.getenv('CUDA_HOME','/usr/local/cuda'))
    return dict(commit=capture('git','rev-parse','HEAD'),sources=sources,cores=cores,
                serial_jobs=opt['serial_jobs'],
                binaries={k:digest(v) if v.is_file() else None for k,v in bins.items()},
                paths={k:str(v) for k,v in bins.items()},mode=opt['mode'],inputs=str(opt['data_dir']),
                cpu=capture('lscpu','-p=CPU,CORE,SOCKET'),gpu=capture('nvidia-smi','--query-gpu=name,uuid,driver_version','--format=csv'),
                arch=os.getenv('CUDA_ARCH','89'),compiler=capture(os.getenv('CXX','g++'),'--version'),
                cuda=capture(str(cuda/'bin/nvcc'),'--version'),plan=cells,datasets=data)


def launch(c, info, folder, ident, data, cpus):
    name, flags = binding(c)
    exe = Path(info['paths'][name])
    path, sha, ref, count = data
    need(len(cpus)==int(c['threads']), 'Insufficient physical cores')
    need(digest(exe)==info['binaries'][name], 'Binary changed')
    ids = folder/'first.ids'
    cmd = ['taskset','--cpu-list',','.join(map(str,cpus)),str(exe),str(path),*flags,'--output',str(ids)]
    ident.update(command=cmd,identity=dict(spec=c,mode=info['mode'],release=info['commit'],
                 campaign=ident['campaign'],binary=info['binaries'][name],input_sha256=sha,ref_sha256=ref,ref_n=count))
    env = dict(os.environ,OMP_NUM_THREADS=c['threads'],OMP_PLACES='cores',OMP_PROC_BIND='close',
               OMP_DYNAMIC='FALSE',LC_ALL='C',CUDA_MODULE_LOADING='EAGER',CUDA_VISIBLE_DEVICES='0')
    with (folder/'stdout').open('wb') as stdout, (folder/'stderr').open('wb') as stderr:
        proc = sp.Popen(cmd, stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        try:
            proc.wait(timeout=int(c['deadline_s']))
        except BaseException:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
            raise
    ident['exit_code'] = proc.returncode
    err = (folder/'stderr').read_text(errors='replace')
    if proc.returncode:
        ident['reason'] = err[-500:]
        if 'out of memory' in err.lower() or 'bad_alloc' in err or 'MemoryAllocation' in err:
            return 'OOM'
        return 'TIMEOUT' if proc.returncode == 124 else 'ERROR'
    return verify_output(c, info, folder, ident)


def verify_output(c, info, folder, ident):
    name, _ = binding(c)
    exe = Path(info['paths'][name])
    ids = folder / 'first.ids'
    ref, count = ident['identity']['ref_sha256'], ident['identity']['ref_n']
    m = metrics((folder/'stdout').read_text())
    ident['metrics'] = m
    try:
        got,n = refcheck(ids,int(c['n']))
    except (ValueError,OSError) as exc:
        ident['reason'] = str(exc)
        return 'WRONG_ID'
    ident['ids_sha256'] = got
    if got!=ref or n!=count:
        ident['reason'] = f'Expected {count} IDs ({ref}), received {n} ({got})'
        return 'WRONG_ID'
    check(c,m,count)
    need(digest(exe)==info['binaries'][name], 'Binary changed during execution')
    return 'OK'


def series(c):
    # There is no ordering relation between independently registered inputs.
    source = c['dataset'] if c['dist'] == 'REAL' else c['dist']
    return (source, c['d'], c['algorithm'], c['role'], c['threads'], c['argv'])


def batches(cells, jobs):
    # No overlap between devices, multithreaded operators, and diagnostics.
    groups = defaultdict(list)
    for c in cells:
        queue = 3 if int(c['audit']) else 0 if c['worker'] != 'cpu' else 1 if c['threads'] == '8' else 2
        groups[queue, int(c['n'])].append(c)
    for queue, n in sorted(groups):
        rows = groups[queue, n]
        width = jobs if queue == 2 else 1
        for i in range(0, len(rows), width):
            yield rows[i:i+width]


def atomic(path, text):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def run(opt,cells,rows):
    import datetime
    import time
    physical = {}
    allowed = sorted(os.sched_getaffinity(0))
    try:
        for cpu in allowed:
            topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
            physical.setdefault((topology/'thread_siblings_list').read_text().strip(),cpu)
    except FileNotFoundError:
        physical.clear()
        for block in Path('/proc/cpuinfo').read_text().strip().split('\n\n'):
            attrs = dict(tuple(map(str.strip,line.split(':',1))) for line in block.splitlines() if ':' in line)
            cpu = int(attrs['processor'])
            if cpu in allowed:
                physical.setdefault((attrs['physical id'],attrs['core id']),cpu)
    names = {binding(c)[0] for c in cells} - {'unsupported'}
    cores = list(physical.values())
    need(len(cores) >= max(int(c['threads']) for c in cells), 'Insufficient physical cores')
    bins = {name:(opt['diagnostic_bin']/'skyray' if name == 'diagnostic/skyray'
                  else opt['timing_bin']/name) for name in sorted(names)}
    for name, exe in bins.items():
        need(exe.is_file() and os.access(exe,os.X_OK), 'Missing executable: '+str(exe))
    if 'diagnostic/skyray' in bins and 'skyray' in bins:
        need(digest(bins['diagnostic/skyray']) != digest(bins['skyray']), 'Identical profiles')
    required = {c['dataset'] for c in cells if binding(c)[0] != 'unsupported'}
    for tool in ('skyline-oracle','synthdata'):
        if (opt['tools_bin']/tool).is_file():
            bins[tool] = opt['tools_bin']/tool
    info = identity(cells,rows,bins,opt,cores)
    info['references'] = {ds:digest(opt['reference_dir']/(ds+'.ids')) for ds in sorted(required)
                          if 'reference_dir' in opt and (opt['reference_dir']/(ds+'.ids')).is_file()}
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
        # A partial last append can be recovered from the per-process receipt.
        buf = ledger.read_bytes()
        if buf and not buf.endswith(b'\n'):
            atomic(ledger, buf[:buf.rfind(b'\n')+1].decode())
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
        ds = row['dataset']
        if ds not in required:
            continue
        ready[ds] = prepare(row,opt['data_dir'],root,opt['tools_bin'],opt.get('reference_dir'))
        if ds in info['references']:
            need(ready[ds][2] == info['references'][ds], 'Reference changed')
    timeouts = {}
    for c in cells:
        for record in previous[c['cell']].values():
            if record['status'] == 'TIMEOUT':
                timeouts[series(c)] = (int(c['n']),c['cell'])

    def execute(c, i, cpus, concurrency):
        key,ds = c['cell'],c['dataset']
        name,_ = binding(c)
        rec = dict(cell=key,run=i,phase='audit' if i<0 else 'measured',cpu_list=cpus,
                   batch_size=concurrency,campaign=campaign,started=datetime.datetime.now(datetime.timezone.utc).isoformat())
        folder = root/'raw'/key/str(i)
        receipt = folder/'record.json'
        if receipt.is_file():
            saved = json.loads(receipt.read_text())
            need((saved['campaign'],saved['cell'],saved['run'])==(campaign,key,i),'Receipt mismatch')
            if saved['status']=='OK':
                before = saved['metrics'],saved['ids_sha256']
                need(verify_output(c,info,folder,saved)=='OK','Invalid saved output')
                need(before==(saved['metrics'],saved['ids_sha256']),'Saved output changed')
            return saved
        if folder.exists():
            # Never overwrite output from an interrupted process.
            folder.rename(folder.with_name(f'{i}.partial.{time.time_ns()}'))
        folder.mkdir(parents=True)
        start = time.monotonic()
        try:
            if name=='unsupported':
                rec.update(status='UNSUPPORTED',reason=ADAPTERS[c['algorithm']]['reason'])
            elif series(c) in timeouts and timeouts[series(c)][0] < int(c['n']):
                rec.update(status='SKIP_AFTER_TIMEOUT', reason=timeouts[series(c)][1])
            else:
                rec['status'] = launch(c,info,folder,rec,ready[ds],cpus)
        except sp.TimeoutExpired:
            rec.update(status='TIMEOUT',reason='Process deadline')
        except (ValueError,OSError,KeyError) as exc:
            rec.update(status='INVALID',reason=str(exc))
        rec['wall_s']=time.monotonic()-start
        rec['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        atomic(receipt,json.dumps(rec))
        return rec

    def save(rec):
        key,i = rec['cell'],rec['run']
        with ledger.open('a') as f:
            print(json.dumps(rec),file=f,flush=True)
            os.fsync(f.fileno())
        previous[key][i]=rec
        print(key,i,rec['status'],rec.get('reason',''),flush=True)

    jobs = min(opt['serial_jobs'],len(cores))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for batch in batches(cells, jobs):
            for i in ([-1] if int(batch[0]['audit']) else [1,2,3]):
                active = [(c,pos) for pos,c in enumerate(batch) if i not in previous[c['cell']]
                          and all(r['status']=='OK' for r in previous[c['cell']].values())]
                tasks = [pool.submit(execute,c,i,cores[pos:pos+int(c['threads'])],len(active)) for c,pos in active]
                for job in as_completed(tasks):
                    save(job.result())
            for c in batch:
                if any(r['status']=='TIMEOUT' for r in previous[c['cell']].values()):
                    timeouts[series(c)] = (int(c['n']),c['cell'])
    results.build(root,opt['mode'])
    table=read(root/'report/SUMMARY.csv')
    print('Dataset Algorithm Role Threads IDs Build(ms) Query(ms) Total(ms) ID-checks Status')
    for row in table:
        print(*(row.get(k,'') for k in ('dataset','algorithm','role','threads','skyline_n','time_build','time_query_first','time_total','id_checks','status')))
    counts=Counter(r['status'] for r in table)
    print('Coverage',counts)
    complete=all(row['status'] in ('OK','AUDITED') or (row['status']=='UNSUPPORTED' and binding(row)[0]=='unsupported') for row in table)
    return 0 if complete else 3


def main():
    opt=arguments()
    cells,rows=schedule(opt)
    print(len(rows),'datasets',len(cells),'cells',sum(int(c['audit']) for c in cells),'audits',
          sum(binding(c)[0]=='unsupported' for c in cells),'unsupported')
    opt['out'].mkdir(parents=True,exist_ok=True)
    if opt['dry_run']:
        plan = []
        inputs = {r['dataset']:r for r in rows}
        for c in cells:
            name, args = binding(c)
            audit = int(c['audit'])
            row = inputs[c['dataset']]
            key = ADAPTERS[c['algorithm']]['name'] if name == 'unsupported' else Path(name).name
            argv = ['{input}', *args, '--output','{output}'] if name!='unsupported' else []
            plan.append(dict(c, file=row['file'], input_sha256=row['input_sha256'] or HASHES[row['file']],
                             exe_key=key, args_json=json.dumps(argv), executable=name, profile='diagnostic' if audit else 'timing',
                             supported=int(name!='unsupported'), processes=0 if name=='unsupported' else 1 if audit else 3,
                             options=json.dumps(args)))
        write(opt['out']/(opt['mode']+'-plan.csv'),plan)
        return 0
    (BASE/'build').mkdir(exist_ok=True)
    with (BASE/'build/benchmark.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return run(opt,cells,rows)

if __name__=='__main__':
    sys.exit(main())
