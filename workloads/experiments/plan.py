"""SkyRay. Deterministic plan, no measurements or data copies."""
import csv, json, math, sys, itertools
from pathlib import Path
from collections import Counter
from settings import PARALLEL_THREADS, BUNDLE, DIRECT_SAMPLE, GROUP_SAMPLE, PROJECTIONS, SEED, arguments

ROOT=Path(__file__).resolve().parent
REGISTRY=ROOT.parent/'registry'
MEASUREMENTS=ROOT.parent/'measurements'
VALIDATION=ROOT.parent/'validation'
REPETITIONS = 5
ROUNDS = tuple(range(1, REPETITIONS + 1))
DEADLINE = 600
SEQ=['BSkyTree-S','BSkyTree-P','SDI','SDI-Subset']
PAR=['PSkyline','Hybrid','SDI-Subset-OMP']
MORE=['Q-Flow','PBSkyTree','SDI-OMP']
GPU=['SkyAlign','SkyAlign-Improved','SkyCell']
def read(p):
    with open(p,encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,rows,keys=None):
    with open(p,'w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys or list(rows[0]),extrasaction='ignore',lineterminator='\n')
        w.writeheader();w.writerows(rows)
def make(real=None):
    references = {r['dataset']:r for r in read(REGISTRY/'synthetic.csv')}
    inputs = {name:h for h,name in (line.split() for line in (REGISTRY/'inputs.sha256').read_text().splitlines())}
    if len(references) != 78 or len(inputs) != 78:
        raise ValueError('Incomplete synthetic registry')
    anchors={x['file']:x for x in read(REGISTRY/'anchors.csv')}
    data=[]; tasks=[]
    for dist,d,m in itertools.product(('CO','UI','AC'),(3,4,6,8,12,16,24),(1,2,4,6,8)):
        card=d in (3,6,12,24)
        dim=m in (1,2)
        tag=f'{dist}{d:02}D{m:02}M'; name=tag+'.csv'
        z=anchors.get(name,{})
        ref=references.get(tag,{})
        if card or dim:
            if ref['input_sha256'] != inputs[name] or (z and
                    (z['reference_sha256'],z['reference_n'],z['input_sha256']) !=
                    (ref['ref_sha256'],ref['ref_n'],ref['input_sha256'])):
                raise ValueError('Reference mismatch for '+tag)
        data.append(dict(dataset=tag,file=name,dist=dist,d=d,n=m*10**6,anchor=int(bool(z)),card=int(card),dim=int(dim),
                         scope='main' if card or dim else 'reserve',seed=20260224,input_sha256=ref.get('input_sha256',''),
                         ref_sha256=ref.get('ref_sha256',''),ref_n=ref.get('ref_n','')))
    assert sum(r['scope']=='main' for r in data)==78 and sum(r['anchor'] for r in data)==15
    if real:
        data = []
        for x in read(real):
            if x['enable']!='1': continue
            import re
            if not re.fullmatch(r'R_[a-zA-Z0-9_]+', x['dataset']):
                raise ValueError('Invalid dataset identifier')
            if not (x['directions']=='minimize all' and Path(x['file']).name==x['file']):
                raise ValueError('Require a relative filename and minimized coordinates')
            if not (int(x['d']) >= 3 and int(x['n']) > 0 and x['file'] and x['source'] and x['directions']):
                raise ValueError('Incomplete dataset registration')
            if not (all(re.fullmatch('[a-f0-9]{64}',x[k]) for k in ('input_sha256','ref_sha256'))
                    and 0 < int(x['ref_n']) <= int(x['n'])):
                raise ValueError('Invalid input or reference identity')
            data.append(dict(dataset=x['dataset'],file=x['file'],dist='REAL',d=int(x['d']),n=int(x['n']),anchor=0,
                     card=0,dim=0,scope='real',family=x['family'],kind=x['kind'],directions=x['directions'],seed='',input_sha256=x['input_sha256'],ref_sha256=x['ref_sha256'],ref_n=x['ref_n']))
    assert len({x['dataset'] for x in data})==len(data)
    for x in data:
        if x['scope']=='reserve':continue
        realcase=x['scope']=='real'
        tag=x['dataset']; d=x['d']; n=x['n']; a=min(PROJECTIONS,math.ceil(d/3))
        three=d==3; focus=x['anchor']
        def job(stage,contrast,method='',*,algo='SkyRay',size=None,seed=SEED,g=None,cap=PROJECTIONS,audit=False,worker='native',threads=1):
            opt=arguments(method,size,seed,g,cap,audit) if worker=='native' else []
            key=f'{stage}__{tag}__{contrast}'
            tasks.append(dict(cell=key,stage=stage,dataset=tag,dist=x['dist'],n=n,d=d,anchor=focus,algorithm=algo,
                 role=contrast,worker=worker,threads=threads,method=method,sample_size=size,seed=seed if size is not None else '',
                 bundle=g,cap=cap if g is not None else '',effective_a=min(a,cap) if g else '',
                 warmups=0,measured=0 if audit else REPETITIONS,audit=int(audit),
                 deadline_s=DEADLINE,argv=json.dumps(opt,separators=(',',':'))))
        def gr(stage,name,sz=GROUP_SAMPLE,**kw):
            job(stage,name,'sample-selective',size=sz,**({'g':BUNDLE}|kw))
        stage='01_anchor' if focus else ('11_real' if realcase else '02_scale')
        if three:job(stage,'main','adaptive',size=DIRECT_SAMPLE)
        else:gr(stage,'main')
        for alg in GPU+PAR+(SEQ+MORE if focus or realcase else []):
            cpu=alg not in GPU
            t=1 if alg in SEQ or not cpu else PARALLEL_THREADS
            stage=('11_real' if realcase else '03_gpu' if not cpu else '07_cpu' if alg in PAR else '08_cpu_full')
            job(stage,alg,algo=alg,threads=t,worker='cpu' if cpu else 'gpu')
        if realcase:
            if not three:gr('11_real','audit',audit=True)
            continue
        if three and n in (1000000,2000000,8000000):
            for meth in ('basic-gpu','sample-gpu','direct-cuda'):
                job('04_3d',meth,meth,size=None if meth=='basic-gpu' else DIRECT_SAMPLE)
        if not focus:continue
        for seed in [15485867,15485873,15485879]:
            if three:job('09_seed',f'seed_{seed}','adaptive',size=DIRECT_SAMPLE,seed=seed)
            else:gr('09_seed',f'seed_{seed}',seed=seed)
        if three:
            for size in (256,1024,16384):
                job('09_seed',f'size_{size}','adaptive',size=size)
            continue
        gr('05_audit','audit',audit=True)
        for g in (1,4,8,32,64):
            gr('06_factor',f'group_{g}',g=g)
            gr('05_audit',f'audit_{g}',g=g,audit=True)
        for cap in sorted({min(a,k) for k in (1,2,4)}-{a}):
            gr('06_factor',f'cap_{cap}',cap=cap)
        for size in (0,64,1024,4096):
            gr('06_factor',f'size_{size}',sz=size)
        gr('10_point','point',g=0)
    assert len({u['cell'] for u in tasks})==len(tasks)
    return data, sorted(tasks,key=lambda x:(x['stage'],-x['anchor'],x['n'],x['d'],x['dist'],x['role']))
