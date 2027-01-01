"""Replay complete IDs on small fixtures. Known discrepancies stay in the output."""
from collections import Counter
import csv
import os
from pathlib import Path
import struct
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from checks import digest, metrics, need, refcheck
from plan import REGISTRY, VALIDATION, read, write
from settings import BUNDLE, CUTOFF, DIRECT_SAMPLE, GROUP_SAMPLE, PARALLEL_THREADS, PROJECTIONS, SEED
from validation.profile_check import validate_fields

FIXTURES = VALIDATION/'fixtures'
WIDTHS = (3,4,6,8,12,16,24)


def scalar(path):
    def single(v):
        return struct.unpack('=f',struct.pack('=f',float(v)))[0]
    with path.open() as f:
        rows = [tuple(map(single,r)) for r in csv.reader(f)]
    return [i for i,p in enumerate(rows) if not any(
        p!=q and all(y<=x for x,y in zip(p,q)) for q in rows)]


def run(binaries, profile, out, group, synthetic):
    out.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ,OMP_NUM_THREADS='1',OMP_DYNAMIC='FALSE',LC_ALL='C')
    answers = {}
    records = []
    hashes = {}
    checked = set()

    def fixture(tag, d):
        if tag in answers:
            return answers[tag]
        src = FIXTURES/(tag+'.csv')
        ans = out/(tag+'.ids')
        if tag=='CO03D04M':
            src=synthetic/'CO03D04M.csv'
            record=next(x for x in read(REGISTRY/'synthetic.csv') if x['dataset']==tag)
            need(digest(src)==record['input_sha256'],'CO input changed')
            ans=FIXTURES/'CO03D04M.ids'
            need(refcheck(ans,4000000)==(record['ref_sha256'],37) and 133840 in
                 list(map(int,ans.read_text().split())),'Wrong CO reference')
        else:
            if not src.is_file():
                src=out/(tag+'.csv')
                points=[[i]*d for i in range(129)] if tag.startswith('chain') else [
                    [((i+1)*(2*j+5)+j*j)%307 for j in range(d)] for i in range(300)]
                if tag.startswith('chain'):
                    points.append(points[0])
                with src.open('w') as f:
                    csv.writer(f,lineterminator='\n').writerows(points)
            sp.run([binaries/'skyline-oracle',src,'binary32',str(d),ans],check=True,
                   stdout=sp.DEVNULL,env=env)
            need(ans.read_bytes()==b''.join(b'%d\n'%i for i in scalar(src)), 'Oracle mismatch '+tag)
        answers[tag]=(src,ans)
        return src,ans

    def trial(exe,tag,d,threads=1,flags=(),observed=False,options=None):
        program=binaries/exe
        key=exe.rsplit('-',1)[0] if exe.rsplit('-',1)[-1].isdigit() else exe
        checked.add(exe)
        if exe not in hashes:
            hashes[exe]=digest(program)
        src,ans=fixture(tag,d)
        case=out/(exe+'-'+tag)
        case.mkdir()
        first,repeat=case/'first.ids',case/'retained.ids'
        cmd=[program,src,'--threads',str(threads),'--input-type','binary32',*flags,
             '--output',first,'--warm-output',repeat]
        with (case/'stdout').open('wb') as stdout,(case/'stderr').open('wb') as stderr:
            code=sp.run(cmd,env=dict(env,OMP_NUM_THREADS=str(threads)),cwd=case,
                        stdout=stdout,stderr=stderr,timeout=600).returncode
        status='ERROR' if code else 'OK'
        info={}
        reason=''
        if not code:
            try:
                info=metrics((case/'stdout').read_text())
                expected=dict(algorithm=key,coordinate_type='binary64' if key.startswith(('sdi','bskytree')) else 'binary32',
                              input_type='binary32',threads_requested=threads,d=d)
                if exe!=key or key.startswith('skyalign'):
                    expected['compiled_d']=d
                if key=='skyray':
                    expected['encoding']='direct'
                    if options is not None:
                        expected.update(options)
                        if '--no-refine' in flags:
                            need(info.get('refine','0')=='0','Refinement override ignored')
                    else:
                        expected['variant']=flags[1]
                        if d==3:
                            expected['cutoff']=int(flags[flags.index('--cutoff')+1])
                            expected['rt_prune']=int(float(info['sample_skyline_n'])>expected['cutoff'])
                        else:
                            expected['refine']=1
                validate_fields(info,profile,'native' if key=='skyray' else ('gpu' if group=='assert' else group),expected,'--check-tiles' in flags)
            except (KeyError,ValueError) as exc:
                reason=str(exc)
                status='INVALID'
        record=dict(executable=exe,binary=hashes[exe],case=tag,threads=threads,exit=code,
                    reference=digest(ans),status=status,reason=reason)
        expected=Counter(map(int,ans.read_bytes().split()))
        for label,path in [('first',first),('retained',repeat)]:
            if not path.is_file():
                record['status']='ERROR'
                continue
            record[label]=digest(path)
            if path.read_bytes()!=ans.read_bytes():
                if record['status']=='OK':
                    record['status']='WRONG_ID'
                got=Counter(map(int,path.read_bytes().split()))
                record[label+'_missing']=sorted(expected.keys()-got.keys())
                record[label+'_extra']=sorted(got.keys()-expected.keys())
                record[label+'_repeated']=sorted(k for k,n in got.items() if n>1)
        if info and int(info.get('skyline_n',-1))!=len(expected) and record['status']=='OK':
            record['status']='INVALID'
        record['review']='documented case' if observed else 'exact required'
        records.append(record)

    if group in ('cli','gpu'):
        adaptive=dict(variant='adaptive',sample_size=DIRECT_SAMPLE,sample_seed=SEED,cutoff=CUTOFF)
        grouped=dict(variant='sample-selective',sample_size=GROUP_SAMPLE,sample_seed=SEED,
                     prune='single',bundle=BUNDLE,projection_cap=PROJECTIONS,refine=1)
        trial('skyray','default_3d',3,options=adaptive)
        trial('skyray','default_4d',4,options=grouped)
        trial('skyray','default_15d',15,flags=['--method','sample-selective'],options=grouped)
        trial('skyray','override_3d',3,flags=['--cutoff','0','--sample-size','17','--seed','7'],
              options=dict(adaptive,cutoff=0,sample_size=17,sample_seed=7))
        trial('skyray','point_4d',4,flags=['--bundle','0','--method','sample-selective',
              '--sample-size','0','--no-refine'],options=dict(variant='sample-selective',bundle=0,
              sample_size=0,query_policy='retained_geometry'))
    if group=='cpu':
        for alg in ('bskytree-s','bskytree-p'):
            trial(alg,'cos',3)
            trial(alg,'same_values',3)
        for alg in ('sdi','sdi-omp','sdi-subset','sdi-subset-omp'):
            trial(alg,'same_values',3,PARALLEL_THREADS if alg.endswith('-omp') else 1,['--double'])
        for d in WIDTHS:
            for alg in ('pskyline','hybrid','pbskytree','q-flow'):
                trial(alg+'-'+str(d),'grid'+str(d),d,PARALLEL_THREADS)
        for alg in ('hybrid-3','q-flow-3'):
            for tag in ('rounded_score','hybrid_tie'):
                trial(alg,tag,3,observed=True)
        for d in (3,16):
            for name in ('p','parallel'):
                trial(f'pbskytree-{d}',name+str(d),d,PARALLEL_THREADS)
        if synthetic:
            trial('hybrid-3','CO03D04M',3,PARALLEL_THREADS)
    elif group in ('gpu','assert'):
        if group=='gpu':
            for tag in ('same_values','skycell_grid','rounded_score','skyalign_chain','over_10000'):
                trial('skycell',tag,3,flags=['--rho','7'],observed=True)
            for d in (3,6,8,12,16,24,28,32):
                args=['--method','adaptive' if d==3 else 'sample-selective','--sample-size',
                      '4096' if d==3 else '256','--seed','15485863']
                args+=['--cutoff','64'] if d==3 else ['--prune','single','--bundle','16','--projections','8','--refine']
                if d>3 and profile=='diagnostic':
                    args+=['--check-tiles']
                trial('skyray','grid'+str(d),d,flags=args)
                trial('skyray','chain'+str(d),d,flags=args)
            trial('skyray','manual_cutoff',3,flags=['--method','adaptive','--sample-size','4096','--seed','15485863','--cutoff','11'])
            for tag in ('same_values','rounded_score','skyalign_chain'):
                trial('skyray',tag,3,flags=['--method','adaptive','--sample-size','4096','--seed','15485863','--cutoff','64'])
        for exe in ('skyalign','skyalign-improved'):
            for tag in ('same_values','rounded_score','skyalign_chain','over_10000','skycell_grid'):
                trial(exe,tag,3,observed=exe=='skyalign' and tag=='over_10000')
            for d in (16,17,20,21,24,28,31,32):
                if d<=20 or exe.endswith('-improved'):
                    trial(exe,'axis_'+str(d),d)
            if exe.endswith('-improved'):
                trial(exe,'boundary32',32)
            bad=out/(exe+'-rejected.csv')
            bad.write_text(('0,'*(20 if exe=='skyalign' else 32)+'0\n')*2)
            result=sp.run([binaries/exe,bad,'--input-type','binary32'],capture_output=True,env=env)
            need(result.returncode!=0 and b'UNSUPPORTED' in result.stderr,exe+' width not rejected')
    elif group!='cli':
        raise ValueError('Expected cpu, gpu, cli or assert')
    write(out/'checks.csv',records,list(dict.fromkeys(k for row in records for k in row)))
    print(profile,group,len(checked),'operators',Counter(r['status'] for r in records))
    unexpected=[(r['executable'],r['case'],r['status'],r['reason']) for r in records
                if r['status']!='OK' and (r['review']=='exact required' or r['status']!='WRONG_ID')]
    if unexpected:
        raise ValueError(unexpected)


if __name__=='__main__':
    if len(sys.argv) not in (5,6):
        sys.exit('regression.py BIN PROFILE OUTPUT cpu|gpu|cli|assert [SYNTHETIC_DIR]')
    run(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve(),sys.argv[4],
        Path(sys.argv[5]).resolve() if len(sys.argv)==6 else None)
