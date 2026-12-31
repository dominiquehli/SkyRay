"""Execution slots and receipt invariants shared by the runner and reports."""
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path

from checks import binding, check, digest, metrics, need
from plan import DEADLINE, REPETITIONS, REGISTRY, ROUNDS, read
from settings import PARALLEL_THREADS

FAILURES = {'TIMEOUT','ERROR','WRONG_ID','INVALID','OOM'}
EXCLUDED = {'UNSUPPORTED','SKIP_AFTER_TIMEOUT'}


def series(cell):
    source = cell['dataset'] if cell['dist']=='REAL' else cell['dist']
    name, args = binding(cell)
    return (source, cell['d'], cell['algorithm'], cell['role'], cell['threads'],
            cell['audit'], name, tuple(args))


def rounds(cell):
    need(int(cell['deadline_s'])==DEADLINE and cell['warmups']=='0', 'Unexpected deadline or warmup')
    audit = cell['audit']=='1'
    need(cell['audit'] in ('0','1') and int(cell['measured'])==(0 if audit else REPETITIONS),
         'Wrong repetition policy')
    return (-1,) if audit else ROUNDS


def resources(cell):
    if cell['audit']=='1':
        return 'diagnostic'
    if cell['worker']!='cpu':
        return 'gpu'
    need(cell['threads'] in ('1',str(PARALLEL_THREADS)), 'Invalid CPU team')
    return 'parallel' if cell['threads']==str(PARALLEL_THREADS) else 'serial'


def slots(group, cores, serial_jobs):
    width, count = {'parallel':(PARALLEL_THREADS,1), 'serial':(1,serial_jobs),
                    'gpu':(1,1), 'diagnostic':(1,1)}[group]
    need(1<=serial_jobs<=16 and len(set(cores))==len(cores) and len(cores)>=count*width,
         'Insufficient distinct physical cores for ' + group)
    return [cores[i*width:(i+1)*width] for i in range(count)]


def topology():
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        node = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list')
        siblings = node.read_text().strip()
        need(siblings, 'Cannot identify SMT siblings')
        cores.setdefault(siblings, cpu)
    return cores


def parallel_order():
    # The registered sequence is independent of the current run's timings.
    rows=read(REGISTRY/'parallel_order.csv')
    rank={r['cell']:i for i,r in enumerate(rows)}
    need(len(rank)==len(rows)==315, 'Invalid parallel order')
    return rank


def dispatch(cells, cores, serial_jobs, previous, execute, save):
    """One writer, one outstanding process per series, no barrier between independent slots."""
    groups = defaultdict(lambda:defaultdict(list))
    rank = parallel_order()
    for cell in cells:
        rounds(cell)
        group = resources(cell)
        if group=='parallel' and cell['cell'] not in rank:
            need(cell['dist']=='REAL', 'Missing parallel priority '+cell['cell'])
            rank[cell['cell']] = len(rank)
        groups[group][series(cell)].append(cell)
    available = {g:slots(g,cores,serial_jobs) for g in groups}
    for group, queues in groups.items():
        pending = deque(deque(sorted(rows,key=lambda c:int(c['n']))) for rows in queues.values())
        free = deque(available[group])
        running = {}
        with ThreadPoolExecutor(max_workers=len(free)) as pool:
            while pending or running:
                while pending and free:
                    if group=='parallel':
                        # Reconsider only the smallest pending size in each series.
                        # The single slot stays on its current cell through all rounds.
                        # Unregistered external inputs retain plan order.
                        queue = min(pending, key=lambda q:rank[q[0]['cell']])
                        pending.remove(queue)
                    else:
                        queue = pending.popleft()
                    cell = queue[0]
                    trials = previous[cell['cell']]
                    timeout = next((r for r in trials.values() if r['status']=='TIMEOUT'),None)
                    if timeout:
                        for later in list(queue)[1:]:
                            need(int(later['n']) > int(cell['n']), 'Non-increasing timeout series')
                            saved = previous[later['cell']]
                            if saved:
                                need(len(saved)==1 and saved[0]['status']=='SKIP_AFTER_TIMEOUT'
                                     and saved[0]['reason']==cell['cell'], 'Invalid timeout lineage')
                            else:
                                save(execute(later,0,[],0,cell['cell']))
                        continue
                    if trials and any(r['status']!='OK' for r in trials.values()):
                        need(all(r['status']!='SKIP_AFTER_TIMEOUT' for r in trials.values()), 'Orphan skip')
                        queue.popleft()
                    elif binding(cell)[0]=='unsupported':
                        save(execute(cell,0,[],0,None))
                        queue.popleft()
                    else:
                        todo = [i for i in rounds(cell) if i not in trials]
                        if todo:
                            cpus = free.popleft()
                            future = pool.submit(execute,cell,todo[0],cpus,len(running)+1,None)
                            running[future] = cpus,queue
                            continue
                        queue.popleft()
                    if queue:
                        pending.append(queue)
                if running:
                    done,_ = wait(running, return_when=FIRST_COMPLETED)
                    for future in done:
                        cpus,queue = running.pop(future)
                        save(future.result())
                        free.append(cpus)
                        pending.append(queue)


def restore(root, info, campaign, repair=False):
    """A durable per-process receipt takes precedence over an interrupted ledger append."""
    need(info['repetitions']==REPETITIONS,'Different protocol')
    ledger = root/'ledger.jsonl'
    plan = {c['cell']:c for c in info['plan']}
    data = {x['dataset']:x for x in info['datasets']}
    need(len(plan)==len(info['plan']) and len(data)==len(info['datasets']), 'Duplicate identity')
    records = defaultdict(dict)
    buf = ledger.read_bytes() if ledger.exists() else b''
    if buf and not buf.endswith(b'\n'):
        need(repair,'Truncated ledger')
        buf = buf[:buf.rfind(b'\n')+1]
        with ledger.open('r+b') as f:
            f.truncate(len(buf))
            os.fsync(f.fileno())
    paths = {}
    for path in (root/'raw').glob('*/*/record.json'):
        if '.partial.' in path.parent.name:
            continue
        key = path.parent.parent.name
        i = int(path.parent.name)
        need(key in plan and str(i)==path.parent.name, 'Unexpected receipt path')
        paths[key,i] = path
    for line in buf.splitlines():
        r = json.loads(line)
        key,i = r['cell'],r['run']
        need((key,i) in paths and i not in records[key], 'Missing or duplicate receipt')
        need(json.loads(paths.pop((key,i)).read_text())==r, 'Ledger and receipt differ')
        records[key][i] = r
    need(repair or not paths, 'Recover interrupted ledger before reporting')
    recovered = []
    for (key,i),path in sorted(paths.items()):
        r = json.loads(path.read_text())
        need((key,i)==(r['cell'],r['run']), 'Misplaced receipt')
        records[key][i]=r
        recovered.append(r)
    for c in info['plan']:
        rounds(c)
    for key,trials in records.items():
        c = plan[key]
        seq = rounds(c)
        ids = sorted(trials)
        name,args = binding(c)
        need(ids==[0] or ids==list(seq[:len(ids)]), 'Missing or unexpected round')
        for i in ids:
            r = trials[i]
            state = r['status']
            need(r['campaign']==campaign and type(i) is int, 'Receipt identity mismatch')
            if i==0:
                need(r['phase']=='excluded' and state in EXCLUDED and 'command' not in r, 'Invalid exclusion')
                need((state=='UNSUPPORTED')==(name=='unsupported'),'Support mismatch')
                if state=='SKIP_AFTER_TIMEOUT':
                    source=plan[r['reason']]
                    need(series(source)==series(c) and int(source['n'])<int(c['n']) and
                         any(x['status']=='TIMEOUT' for x in records.get(source['cell'],{}).values()),
                         'Skip without qualifying timeout')
                continue
            need(name!='unsupported' and r['phase']==('audit' if i==-1 else 'measured'), 'Phase mismatch')
            need(state=='OK' or (state in FAILURES and i==ids[-1]), 'Unexpected state or trial after failure')
            ident = r['identity']
            row = data[c['dataset']]
            need(ident['campaign']==campaign and ident['mode']==info['mode'] and
                 ident['release']==info['commit'] and ident['spec']==c, 'Wrong campaign or parameters')
            need(ident['binary']==info['binaries'][name] and r['command'][3]==info['paths'][name],
                 'Wrong binary for cell')
            need(r['cpu_list'] in slots(resources(c),info['cores'],info['serial_jobs']) and
                 r['command'][0:3]==['taskset','--cpu-list',','.join(map(str,r['cpu_list']))] and
                 r['command'][4]==str(Path(info['inputs'])/row['file']) and
                 r['command'][5:-2]==args and r['command'][-2:]==['--output',str(root/'raw'/key/str(i)/'first.ids')], 'Invalid affinity or arguments')
            need((ident['input_sha256'],ident['ref_sha256'],int(ident['ref_n']))==
                 (row['input_sha256'],row['ref_sha256'],int(row['ref_n'])), 'Input or reference changed')
            need(r['phase']==('audit' if name.startswith('diagnostic/') else 'measured'), 'Wrong profile')
            if state=='OK':
                folder = root/'raw'/key/str(i)
                need(r['exit_code']==0 and r['ids_sha256']==ident['ref_sha256']==digest(folder/'first.ids'),
                     'Complete IDs changed')
                need(r['metrics']==metrics((folder/'stdout').read_text()), 'Saved output changed')
                check(c,r['metrics'],ident['ref_n'])
    if recovered:
        with ledger.open('a') as f:
            for r in recovered:
                print(json.dumps(r),file=f)
            f.flush()
            os.fsync(f.fileno())
    return records
