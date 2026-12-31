"""Check resolved dry-run plans and local profile binaries without running solvers."""
from collections import Counter
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import binding, schedule
from checks import ADAPTERS, digest, need
from plan import REPETITIONS, ROOT, read, write
from protocol import parallel_order, series

# Inputs, cells, eligible timing, diagnostics, unsupported.
COVERAGE = {'quick':(2,28,27,0,1), 'formal':(78,948,798,72,78), 'external':(6,87,72,3,12)}
WIDTHS = (3,4,6,8,12,16,24)


def programs():
    result={'skyray'}
    for adapter in ADAPTERS.values():
        for d in WIDTHS if adapter['matrix'] else [3]:
            result.add(adapter['file'].format(d=d))
    need(len(result)==38,'Expected SkyRay and 37 reference operators')
    return result | {'skyline-oracle','synthdata'}


def binaries(build):
    records=[]
    for profile in ('timing','diagnostic'):
        folder=build/profile/'native/bin'
        for key in sorted(programs()):
            target=folder/key
            need(target.is_file() and os.access(target,os.X_OK),str(target))
            records.append(dict(profile=profile,executable=key,sha256=digest(target)))
    for key in programs()-{'synthdata','skyline-oracle'}:
        need(len({r['sha256'] for r in records if r['executable']==key})==2,'Identical profiles '+key)
    return records


def verify(mode, rows):
    cells, data=schedule(dict(mode=mode))
    planned={r['cell']:r for r in cells}
    inputs={r['dataset']:r for r in data}
    need(len(rows)==len(planned) and {r['cell'] for r in rows}==planned.keys(),'Missing or duplicate cells')
    used=set()
    counts=Counter()
    excluded=Counter()
    for r in rows:
        k=r['cell']
        cell=planned[k]
        need(all(r[name]==value for name,value in cell.items()),'Changed cell '+k)
        src=inputs[r['dataset']]
        need(all(r[name]==src[name] for name in ('file','input_sha256','ref_n','ref_sha256')),k)
        need(r['kind']==src.get('kind','synthetic') and 0<int(r['ref_n'])<=int(r['n']),k)
        need(all(re.fullmatch('[0-9a-f]{64}',r[name]) for name in ('ref_sha256','input_sha256')),k)
        exe,args=binding(cell)
        supported=exe!='unsupported'
        audit=int(r['audit'])
        profile='diagnostic' if audit else 'timing'
        key=Path(exe).name if supported else ADAPTERS[r['algorithm']]['name']
        need((r['profile'],r['executable'],r['exe_key'])==(profile,exe,key), k+' executable')
        need(r['supported']==str(int(supported)) and int(r['warmups'])==0 and int(r['deadline_s'])==600,k)
        need(int(r['measured'])==(0 if audit else REPETITIONS) and
             int(r['processes'])==(0 if not supported else 1 if audit else REPETITIONS), k+' rounds')
        cmd=['{input}',*args,'--output','{output}'] if supported else []
        need(json.loads(r['args_json'])==cmd and json.loads(r['options'])==args, k+' command')
        if not supported:
            excluded[r['algorithm']]+=1
            continue
        need(key in programs(),key)
        used.add((profile,key))
        need(args[args.index('--input-type')+1]=='binary32' and
             args[args.index('--threads')+1]==r['threads'] and
             args.count('--double')==int(r['algorithm'].startswith('SDI')),k+' input')
        need(args.count('--check-tiles')==audit and '--rank' not in args and '--iqr' not in args,k)
        need(args.count('--refine')==int(r['method']=='sample-selective'),k+' refinement')
        if r['method']=='adaptive':
            need(args[args.index('--cutoff')+1]=='64',k+' cutoff')
        if key=='skycell':
            need(r['d']=='3' and args[args.index('--rho')+1]=='7',k)
        if r['role'] in ('main','audit'):
            primary=['--threads','1','--input-type','binary32','--method']
            if int(r['d'])==3:
                primary+=['adaptive','--sample-size','4096','--seed','15485863','--cutoff','64']
            else:
                primary+=['sample-selective','--sample-size','256','--seed','15485863',
                          '--prune','single','--bundle','16','--projections','8','--refine']
            need(args==primary+(['--check-tiles'] if audit else []),k+' main parameters')
        counts['diagnostic' if audit else r['worker']+r['threads']]+=1
    coverage=(len(data),len(rows),sum(counts.values())-counts['diagnostic'],counts['diagnostic'],sum(excluded.values()))
    need(coverage==COVERAGE[mode],coverage)
    if mode=='formal':
        need(counts==Counter(native1=303,gpu1=156,cpu24=279,cpu1=60,diagnostic=72),counts)
        need(excluded==Counter(SkyAlign=15,SkyCell=63),excluded)
        need(len(used)==35 and sum(a=='timing' for a,_ in used)==34, 'Profile coverage')
    if mode=='external':
        need(counts==Counter(native1=6,gpu1=12,cpu24=32,cpu1=22,diagnostic=3),counts)
        need(excluded==Counter({'SkyAlign':3,'SkyCell':3,'BSkyTree-S':1,'BSkyTree-P':1,
                                'PSkyline':1,'Hybrid':1,'Q-Flow':1,'PBSkyTree':1}),excluded)
        need(Counter(r['kind'] for r in data)==Counter(observed=3,simulated=3),'External data classes')
    print(mode,coverage,'process ceiling',sum(int(r['processes']) for r in rows))
    return used


if __name__=='__main__':
    if len(sys.argv)<2:
        sys.exit('profile_plan.py DRY_RUN_DIR [PROFILE_BUILD_ROOT ...]')
    folder=Path(sys.argv[1])
    keys=set()
    for mode in COVERAGE:
        keys.update(verify(mode,read(folder/(mode+'-plan.csv'))))
    parallel=[c for mode in ('formal','external') for c in schedule(dict(mode=mode))[0]
              if c['worker']=='cpu' and c['threads']=='24']
    order=parallel_order()
    need(set(order)=={c['cell'] for c in parallel}, 'Parallel schedule mismatch')
    sizes={}
    for c in sorted(parallel,key=lambda c:order[c['cell']]):
        key=series(c)
        need(int(c['n'])>sizes.get(key,0), 'Invalid size order '+c['cell'])
        sizes[key]=int(c['n'])
    for arg in sys.argv[2:]:
        build=Path(arg)
        records=binaries(build)
        need(keys<={(r['profile'],r['executable']) for r in records},'Missing executable')
        write(build/'binaries.csv',records)
        print(build.name,len(records),'operator and tool identities')
