"""Aggregate completed, verified cells only. All status rows are preserved."""
from plan import ROOT,read,write,PAR,SEQ,MORE,GPU
from checks import need,digest as filehash
from protocol import restore, rounds

import json,sys,statistics as st,math
from pathlib import Path
from collections import defaultdict, Counter



def run_row(c,r,kind):
    ident=r.get('identity',{})
    record={**c,**{j:r.get(j,'') for j in ('run','phase','started','status','reason','finished','cpu_list','batch_size','process_wall_s','wall_s','ids_sha256','exit_code')},
            **{j:ident.get(j,'') for j in ('input_sha256','ref_sha256','binary','campaign','release','mode')}}
    record.update(campaign=r['campaign'],kind=kind)
    record.update({'cli_'+j:v for j,v in r.get('metrics',{}).items()})
    return record


def build(folder,mode=None):
    folder=Path(folder).resolve(); out=folder/'report';out.mkdir(exist_ok=True,parents=True)
    records=defaultdict(list); raw=[]; seen={}
    mode_given=mode
    cells=read(folder/'plan.csv')
    all_data=read(folder/'datasets.csv')
    info=json.loads((folder/'identity.json').read_text())
    mode=info['mode']
    need(mode_given in (None,mode),'Wrong scope')
    ACCEPTED=info['commit']
    need(info['plan']==cells and info['datasets']==all_data, 'Changed input or plan')
    campaign=filehash(folder/'identity.json')
    need(campaign==folder.name,'Campaign identity changed')
    receipts=restore(folder,info,campaign)
    plan={c['cell']:c for c in cells}
    kinds={d['dataset']:d.get('kind','synthetic') for d in all_data}
    commands=[]
    for r in (r for k in plan for r in receipts[k].values()):
        k=r['cell'];c=plan[k]

        need(r['campaign']==campaign, 'Changed campaign identity')
        if 'identity' in r:need(r['identity']['mode']==mode and r['identity']['release']==ACCEPTED,'wrong run')
        commands.append({k:r.get(k) for k in ('cell','run','status','started','command','identity','ids_sha256')})
        records[k].append(r)
        ident=r.get('identity',{})
        raw.append(run_row(c,r,kinds[c['dataset']]))
        if r['status']=='OK':
            identity=(ident['input_sha256'],ident['ref_sha256'],ident['ref_n'])
            need(seen.setdefault(c['dataset'],identity)==identity,'input mismatch')
    (out/'COMMANDS.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in commands))
    need(len({r['campaign'] for r in raw if r.get('campaign')})<=1,'mixed campaigns')
    write(out/'RUNS.csv',raw,list(dict.fromkeys(k for r in raw for k in r)) or list(cells[0])+['run','phase','started','status'])
    tables(out,mode,cells,all_data,kinds,records,seen)


def tables(out,mode,cells,all_data,kinds,records,seen):
    summary=[]
    for c in cells:
        rs=records[c['cell']]
        valid=[x for x in rs if x['status']=='OK'];failed=[x for x in rs if x['status']!='OK']
        timing=[x['metrics'] for x in valid if x['phase']=='measured']
        audit=bool(int(c['audit']));required=list(rounds(c))
        status=(failed[0]['status'] if failed else 'PENDING' if not rs else 'INCOMPLETE' if
                sorted(x['run'] for x in valid)!=required else 'AUDITED' if audit else 'OK')
        z=dict(c,kind=kinds[c['dataset']],status=status,measured_ok=len(timing),reason=failed[0].get('reason','') if failed else '')
        if status in ('OK','AUDITED'):
            ms=[r['metrics'] for r in valid]
            ident=valid[0]['identity']
            need(all(v['identity']==ident for v in valid),'mixed configuration '+c['cell'])
            z.update(commit=ident['release'],campaign=ident['campaign'],binary_sha256=ident['binary'],input_sha256=ident['input_sha256'],
                     reference_sha256=ident['ref_sha256'],id_checks=len(valid))
            for field in ('input_type','coordinate_type','algorithm','variant','query_policy','rho','threads_solver','compiled_d'):
                values={m.get(field,'') for m in ms}
                need(len(values)==1,'mixed '+field)
                z['cli_'+field]=values.pop()
            for f in ('skyline_n','candidate_n','sample_n','sample_skyline_n','compact_n','witness_first_n','rt_prune','projection_count','queries',
                      'rays_done','tiles','slots','bytes_masks','bytes_tile_hits','bytes_uniform','tile_hits','tile_pairs','cutoff','refine'):
                vs={str(m.get(f,'')) for m in ms}
                need(len(vs)==1,'structural drift '+c['cell']+' '+f)
                v=vs.pop();z[f]=int(float(v)) if v else ''
            z['skyline_fraction']=z['skyline_n']/int(c['n'])
            if z['candidate_n']!='':z['residual_fraction']=z['candidate_n']/int(c['n'])
            if timing:
                for f in sorted(set.intersection(*(set(m) for m in timing))):
                    if f in ('time_build','time_query_first','time_total'):
                        vals=[float(m[f]) for m in timing]
                        z[f]=st.mean(vals);z[f+'_sd']=st.stdev(vals)
                        if f=='time_total':z.update(time_total_min=min(vals),time_total_max=max(vals),time_total_median=st.median(vals))

            if audit:
                for key in ('time_traversal','time_verify','bytes_allocation_device_peak'):
                    if key in ms[0]:
                        z['diagnostic_'+key]=float(ms[0][key])
                I=z['tile_hits'];n=z['candidate_n']
                z.update(hit_fraction=I/z['tile_pairs'],hits_per_group=I/z['rays_done'],
                         pairs_excluded_lower=max(0,1-(1024*int(c['bundle'])*I)/(n*n)))
        summary.append(z)
    def report(name,rows,keys=None):
        keys=keys or list(dict.fromkeys(k for r in rows for k in r))
        target=out/(name+'.csv')
        if keys:write(target,rows,keys)
        else:target.unlink(missing_ok=True)
    report('SUMMARY',summary)
    count_keys=['count_point_blocks','count_block_members','count_nonempty_words','count_survivor_bits','count_strict_tests','count_dominated']
    crows=[]
    for z in summary:
        if z['status']!='AUDITED':continue
        m=records[z['cell']][0]['metrics']
        if 'count_dominated' not in m:continue
        cr={k:z[k] for k in ['dataset','bundle','candidate_n','skyline_n','rays_done','tile_hits','tile_pairs']}
        cr.update({k:int(float(m[k])) for k in count_keys})
        cr['post_mask_fraction']=cr['count_survivor_bits']/cr['count_block_members']
        cr['tests_per_residual']=cr['count_strict_tests']/cr['candidate_n']
        crows.append(cr)
    report('COUNTERS',crows)
    fixed=list(dict.fromkeys(k for r in summary for k in r))
    for title,keep in [
         ('THREE',lambda c:c['d']=='3' and c['dist']!='REAL' and c['stage'][:2] in ('01','02','03','04','07','08')),
         ('HIGH_2M',lambda c:c['anchor']=='1' and c['d']!='3' and c['stage'][:2] in ('01','03','07','08')),
         ('FACTORS',lambda c:c['anchor']=='1' and c['stage'][:2] in ('01','06','09')),
         ('SEEDS',lambda c:c['anchor']=='1' and (c['role']=='main' or c['role'].startswith('seed_')))]:
        report(title,[c for c in summary if keep(c)],fixed)

    report('EXCEPTIONS',[r for r in summary if r['status'] not in ('OK','AUDITED')],list(cells[0])+['kind','status','measured_ok','reason'])
    by={(r['dataset'],r['role']):r for r in summary}
    need(len(by)==len(summary),'ambiguous role names')
    def ok(x,y):return by.get((x,y),{}).get('status')=='OK'
    def val(x,y,k='time_total'):return by.get((x,y),{}).get(k,'')
    comparisons=[];paired=[];effects=[]
    for x in all_data:
        if x['scope']=='reserve' or mode in ('counters','context'):continue
        tag=x['dataset'];base=val(tag,'main');meta={j:x[j] for j in ('dataset','n','d','dist','scope','anchor','dim','card')}
        meta['kind']=kinds[tag]
        for lab,methods in [('Seq',SEQ),('Par3',PAR),('Par6',PAR+MORE),('GPU',GPU),('AllExternal',SEQ+PAR+MORE+GPU)]:
            planned=[y for y in methods if (tag,y) in by and val(tag,y,'status')!='UNSUPPORTED']
            if not any((tag,y) in by for y in methods):continue
            passed=[y for y in planned if ok(tag,y)]
            winner=min(passed,key=lambda y:val(tag,y)) if passed else ''
            comparisons.append(dict(**meta,family=lab,planned=len(planned),ok=len(passed),complete=int(bool(planned) and len(passed)==len(planned)),
                         winner=winner,time_total_best=val(tag,winner),time_total_main=base,
                         unsupported='|'.join(y for y in methods if val(tag,y,'status')=='UNSUPPORTED'),
                         speedup_vs_completed=val(tag,winner)/base if winner and base else '',
                         remaining='|'.join(y+'='+val(tag,y,'status') for y in planned if y not in passed)))
        for den,num in [('main','point'),('main','group_1'),('main','size_0'),('main','basic-gpu'),('main','aggregate')]:
            if (tag,num) not in by:continue
            a,b=val(tag,den),val(tag,num)
            ready=bool(a and b)
            if ready and num in ('group_1','point'):
                need(val(tag,den,'candidate_n')==val(tag,num,'candidate_n'),'residual mismatch')
                for k in ('sample_size','seed','cap','refine'):
                    need(val(tag,den,k)==val(tag,num,k),'pruning mismatch '+tag+'/'+k)
            paired.append(dict(**meta,denominator=den,numerator=num,time_total_denominator=a,time_total_numerator=b,speedup=b/a if ready else '',
                         time_query_first_denominator=val(tag,den,'time_query_first'),time_query_first_numerator=val(tag,num,'time_query_first'),
                         time_build_denominator=val(tag,den,'time_build'),time_build_numerator=val(tag,num,'time_build'),
                         den_status=val(tag,den,'status'),num_status=val(tag,num,'status')))
        if any(t==tag and role.startswith('audit') for t,role in by):
            for g in [1,4,8,16,32,64]:
                y='main' if g==16 else 'group_'+str(g)
                au='audit' if g==16 else 'audit_'+str(g)
                if (tag,au) not in by:continue
                if ok(tag,y) and val(tag,au,'status')=='AUDITED':
                    for k in ('candidate_n','projection_count','skyline_n','input_sha256','reference_sha256',
                              'sample_size','seed','bundle','cap','refine'):
                        need(val(tag,y,k)==val(tag,au,k),'audit mismatch '+tag+'/'+k)
                effects.append(dict(**meta,g=g,timing=val(tag,y,'status'),audit=val(tag,au,'status'),
                    **{k:val(tag,y,k) for k in ('time_total','time_build','time_query_first')},
                    **{k:val(tag,au,k) for k in ('diagnostic_time_traversal','diagnostic_time_verify','diagnostic_bytes_allocation_device_peak','candidate_n','rays_done','slots','tiles','tile_hits','tile_pairs','hit_fraction','hits_per_group','pairs_excluded_lower','bytes_masks','bytes_tile_hits','bytes_uniform')}))
    report('WINNERS',comparisons);report('PAIRS',paired);report('GROUPS',effects)
    read_data=all_data
    for name,q in [('MAIN','main'),('CARDINALITY','card'),('DIMENSIONALITY','dim')]:
        rows=[r for r in summary if (r['role']=='main' or r['worker'] in ('cpu','gpu')) and
              (q=='main' or (q in ('card','dim') and next(x[q] for x in read_data if x['dataset']==r['dataset'])=='1'))]
        report(name,rows,list(dict.fromkeys(k for r in summary for k in r)))
    for kind in ('observed','simulated'):
        report(kind.upper(),[r for r in summary if r['kind']==kind],fixed)
    report('INPUTS',[dict(dataset=tag,input_sha256=v[0],reference_sha256=v[1],reference_n=v[2]) for tag,v in sorted(seen.items())],['dataset','input_sha256','reference_sha256','reference_n'])
    heads=['dataset','role','d','n','method','status','skyline_n','candidate_n','sample_skyline_n','rt_prune','rays_done','time_build','time_query_first','time_total','time_total_sd','id_checks']
    first=[z for z in summary if z['anchor']=='1' and z['stage'][:2] in ('01','04')]
    if mode in ('formal','combined'):report('FIRST24',first,heads)
    report('ANCHORS15',[z for z in first if z['role']=='main'],heads)
    if mode in ('formal','combined'):
        table=['% Requires booktabs. Each entry is mean Total in ms.','\\begin{tabular}{lrrrr}','\\toprule',r'Data & Basic & Sample & CUDA & Adaptive \\','\\midrule']
        for w in ['CO','UI','AC']:
            tag=w+'03D02M'
            row=[val(tag,y) for y in ('basic-gpu','sample-gpu','direct-cuda','main')]
            table.append(' & '.join([w]+[f'{x:.3f}' if x!='' else '--' for x in row])+r' \\')
        table+=['\\bottomrule','\\end{tabular}']
        (out/'three_2M.tex').write_text('\n'.join(table)+'\n')
    counts=Counter((r['stage'],r['status']) for r in summary)
    report('COVERAGE',[dict(stage=k[0],status=k[1],cells=v) for k,v in sorted(counts.items())])
    if mode in ('formal','external','combined'):
        for name,rows in [('observed',[z for z in all_data if z.get('kind')=='observed']),
                          ('simulated',[z for z in all_data if z.get('kind')=='simulated']),
                          ('anchors',[z for z in all_data if z['anchor']=='1'])]:
            L=['% Requires booktabs. Best completed total times in ms. See WINNERS.csv for coverage.',
               r'\begin{tabular}{lrrrrrrr}',r'\toprule',r'Data & $d$ & $N$ & SkyRay & CPU & SkyAlign & SkyAlign-Improved & SkyCell \\',r'\midrule']
            for row in rows:
                t=row['dataset']
                labs=[t.replace('_',r'\_'),str(row['d']),str(row['n'])]
                cpu=[val(t,k) for k in SEQ+PAR+MORE]
                times=[val(t,'main'),min((v for v in cpu if v!=''),default=''),*[val(t,k) for k in GPU]]
                L.append(' & '.join(labs+[f'{v:.3f}' if v!='' else '--' for v in times])+r' \\')
            L+=[r'\bottomrule',r'\end{tabular}']
            if rows:(out/(name+'.tex')).write_text('\n'.join(L)+'\n')
    ratios=[]
    for r in summary:
        if r['worker'] not in ('cpu','gpu'):continue
        tag=r['dataset']
        base=val(tag,'main')
        total=r.get('time_total','')
        ratios.append(dict(dataset=tag,kind=r['kind'],role=r['role'],status=r['status'],
                           main_status=val(tag,'main','status'),time_total=total,time_total_main=base,
                           speedup=total/base if total and base else ''))
    report('SPEEDUPS',ratios,['dataset','kind','role','status','main_status','time_total','time_total_main','speedup'])
    print(out,Counter(r['status'] for r in summary))

    return summary


def final_tables(source, destination):
    from reproduce import COLUMNS, registry, validated
    cells=registry()
    rows=read(source)
    need(rows and list(rows[0])==COLUMNS, 'Unexpected combined CSV schema')
    data={d['dataset']:d for _,_,d in cells.values()}
    kinds={tag:d.get('kind','synthetic') for tag,d in data.items()}
    records=defaultdict(list)
    seen={}
    for row in validated(rows,cells):
        r={k:row[k] for k in ('status','phase','reason')}
        r['run']=int(row['run'])
        r['metrics']={k[4:]:v for k,v in row.items() if k.startswith('cli_') and v!=''}
        if r['status']=='OK':
            r['identity']={k:row[k] for k in ('release','campaign','binary','input_sha256','ref_sha256')}
            seen[row['dataset']]=(row['input_sha256'],row['ref_sha256'],row['cli_skyline_n'])
        records[row['cell']].append(r)
    out=destination/'report'
    out.mkdir(parents=True,exist_ok=False)
    return tables(out,'combined',[c for _,c,_ in cells.values()],list(data.values()),kinds,records,seen)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--final':
        final_tables(Path(sys.argv[2]),Path(sys.argv[3]))
    else:
        build(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
