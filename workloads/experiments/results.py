"""Aggregate completed, verified cells only. All status rows are preserved."""
from plan import ROOT,read,write,PAR,SEQ,MORE,GPU
from checks import need,check,metrics,digest as filehash

import json,sys,statistics as st,math
from pathlib import Path
from collections import defaultdict, Counter



def build(folder,mode='formal'):
    folder=Path(folder); out=folder/'report';out.mkdir(exist_ok=True,parents=True)
    records=defaultdict(list); raw=[]; summary=[]; seen={}; binaries={}
    src=folder/'ledger.jsonl'
    cells=read(folder/'plan.csv')
    all_data=read(folder/'datasets.csv')
    info=json.loads((folder/'identity.json').read_text())
    ACCEPTED=info['commit']
    need(info['plan']==cells and info['datasets']==all_data, 'Changed input or plan')
    campaign=filehash(folder/'identity.json')
    plan={c['cell']:c for c in cells}
    commands=[]
    for l in src.read_text().splitlines() if src.exists() else []:
        r=json.loads(l);k=r['cell'];c=plan[k]

        need(r['campaign']==campaign, 'Changed campaign identity')
        if 'identity' in r:need(r['identity']['mode']==mode and r['identity']['release']==ACCEPTED,'wrong run')
        commands.append({k:r.get(k) for k in ('cell','run','status','started','command','identity','ids_sha256')})
        records[k].append(r)
        ident=r.get('identity',{})
        record={**c,**{j:r.get(j,'') for j in ('run','phase','started','status','reason','finished','cpu_list','batch_size','wall_s','ids_sha256','exit_code')},
                **{j:ident.get(j,'') for j in ('input_sha256','ref_sha256','binary','campaign','release','mode')}}
        record.update({'cli_'+j:v for j,v in r.get('metrics',{}).items()});raw.append(record)
        if r['status']=='OK':
            need(ident['campaign']==campaign and ident['binary'] in info['binaries'].values(),'Unknown binary')
            need(all(ident['spec'].get(j)==v for j,v in c.items()),'plan changed: '+k)
            need(r['ids_sha256']==ident['ref_sha256'],'ID check failed')
            need((int(c['audit']) and r['phase']=='audit' and r['run']==-1) or
                 (not int(c['audit']) and r['phase']=='measured' and r['run'] in (1,2,3)),'wrong phase')
            need(filehash(folder/'raw'/k/str(r['run'])/'first.ids')==r['ids_sha256'],'retained ID output changed')
            need(r['metrics']==metrics((folder/'raw'/k/str(r['run'])/'stdout').read_text()),'saved output changed')
            check(ident['spec'],r['metrics'],ident['ref_n'])
            identity=(ident['input_sha256'],ident['ref_sha256'],ident['ref_n'])
            need(seen.setdefault(c['dataset'],identity)==identity,'input mismatch')
            # Adapters can dispatch by width. Use one SkyRay binary per profile.
            if c['worker']=='native':
                need(binaries.setdefault((c['worker'],c['audit']),ident['binary'])==ident['binary'],'binary mismatch')
    (out/'COMMANDS.jsonl').write_text(''.join(json.dumps(x,sort_keys=True)+'\n' for x in commands))
    need(len({r['campaign'] for r in raw if r.get('campaign')})<=1,'mixed campaigns')
    write(out/'RUNS.csv',raw,list(dict.fromkeys(k for r in raw for k in r)) or list(cells[0])+['run','phase','started','status'])
    for c in cells:
        rs=records[c['cell']]
        valid=[x for x in rs if x['status']=='OK'];failed=[x for x in rs if x['status']!='OK']
        timing=[x['metrics'] for x in valid if x['phase']=='measured']
        audit=bool(int(c['audit']));required=[-1] if audit else [1,2,3]
        status=(failed[0]['status'] if failed else 'PENDING' if not rs else 'INCOMPLETE' if
                sorted(x['run'] for x in valid)!=required else 'AUDITED' if audit else 'OK')
        z=dict(c,status=status,measured_ok=len(timing),reason=failed[0].get('reason','') if failed else '')
        if status in ('OK','AUDITED'):
            ms=[r['metrics'] for r in valid]
            ident=valid[0]['identity']
            need(all(v['identity']==ident for v in valid),'mixed configuration '+c['cell'])
            z.update(commit=ACCEPTED,campaign=ident['campaign'],binary_sha256=ident['binary'],input_sha256=ident['input_sha256'],
                     reference_sha256=ident['ref_sha256'],id_checks=len(valid))
            for field in ('input_type','coordinate_type','algorithm','variant','query_policy','rho','threads_solver','compiled_d'):
                values={m.get(field,'') for m in ms}
                need(len(values)==1,'mixed '+field)
                z['cli_'+field]=values.pop()
            for f in ('skyline_n','candidate_n','sample_n','sample_skyline_n','compact_n','witness_first_n','rt_prune','projection_count','queries',
                      'rays_done','tiles','slots','bytes_masks','bytes_tile_hits','tile_hits','tile_pairs'):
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
                        if f=='time_total':z.update(total_min=min(vals),total_max=max(vals),total_median=st.median(vals))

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
        if keys:write(out/(name+'.csv'),rows,keys)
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
    if crows:report('COUNTERS',crows)
    fixed=list(dict.fromkeys(k for r in summary for k in r))
    for title,keep in [
         ('THREE',lambda c:c['d']=='3' and c['dist']!='REAL' and c['stage'][:2] in ('01','02','03','04','07','08')),
         ('HIGH_2M',lambda c:c['anchor']=='1' and c['d']!='3' and c['stage'][:2] in ('01','03','07','08')),
         ('FACTORS',lambda c:c['anchor']=='1' and c['stage'][:2] in ('01','06','09')),
         ('SEEDS',lambda c:c['anchor']=='1' and (c['role']=='main' or c['role'].startswith('seed_')))]:
        report(title,[c for c in summary if keep(c)],fixed)

    report('EXCEPTIONS',[r for r in summary if r['status'] not in ('OK','AUDITED')],list(cells[0])+['status','measured_ok','reason'])
    by={(r['dataset'],r['role']):r for r in summary}
    need(len(by)==len(summary),'ambiguous role names')
    def ok(x,y):return by.get((x,y),{}).get('status')=='OK'
    def val(x,y,k='time_total'):return by.get((x,y),{}).get(k,'')
    comparisons=[];paired=[];effects=[];checks=[]
    for x in all_data:
        if x['scope']=='reserve' or mode in ('counters','context'):continue
        tag=x['dataset'];base=val(tag,'main');meta={j:x[j] for j in ('dataset','n','d','dist','scope','anchor','dim','card')}
        for lab,methods in [('Seq',SEQ),('Par3',PAR),('Par6',PAR+MORE),('GPU',GPU),('AllExternal',SEQ+PAR+MORE+GPU)]:
            planned=[y for y in methods if (tag,y) in by and val(tag,y,'status')!='UNSUPPORTED']
            if not planned:continue
            passed=[y for y in planned if ok(tag,y)]
            winner=min(passed,key=lambda y:val(tag,y)) if passed else ''
            comparisons.append(dict(**meta,family=lab,planned=len(planned),ok=len(passed),complete=int(len(passed)==len(planned)),
                         winner=winner,best_completed_ms=val(tag,winner),sky_ms=base,
                         speedup_vs_completed=val(tag,winner)/base if winner and base else '',
                         remaining='|'.join(y+'='+val(tag,y,'status') for y in planned if y not in passed)))
        for den,num in [('main','point'),('main','group_1'),('main','size_0'),('main','basic-gpu'),('main','aggregate')]:
            if (tag,num) not in by:continue
            a,b=val(tag,den),val(tag,num)
            ready=bool(a and b)
            if ready and num in ('group_1','point'):
                need(val(tag,den,'candidate_n')==val(tag,num,'candidate_n'),'residual mismatch')
            paired.append(dict(**meta,denominator=den,numerator=num,den_ms=a,num_ms=b,speedup=b/a if ready else '',
                         den_query=val(tag,den,'time_query_first'),num_query=val(tag,num,'time_query_first'),
                         den_build=val(tag,den,'time_build'),num_build=val(tag,num,'time_build'),
                         den_status=val(tag,den,'status'),num_status=val(tag,num,'status')))
        if (tag,'audit') in by:
            for g in [1,4,8,16,32,64]:
                y='main' if g==16 else 'group_'+str(g)
                au='audit' if g==16 else 'audit_'+str(g)
                if (tag,au) not in by:continue
                if ok(tag,y) and val(tag,au,'status')=='AUDITED':
                    for k in ('candidate_n','projection_count','skyline_n','input_sha256','reference_sha256'):
                        need(val(tag,y,k)==val(tag,au,k),'audit mismatch '+tag+'/'+k)
                effects.append(dict(**meta,g=g,timing=val(tag,y,'status'),audit=val(tag,au,'status'),
                    **{k:val(tag,y,k) for k in ('time_total','time_build','time_query_first')},
                    **{k:val(tag,au,k) for k in ('diagnostic_time_traversal','diagnostic_time_verify','diagnostic_bytes_allocation_device_peak','candidate_n','rays_done','slots','tiles','tile_hits','tile_pairs','hit_fraction','hits_per_group','pairs_excluded_lower','bytes_masks','bytes_tile_hits')}))
    report('WINNERS',comparisons);report('PAIRS',paired);report('GROUPS',effects)
    read_data=all_data
    for name,q in [('MAIN','main'),('CARDINALITY','card'),('DIMENSIONALITY','dim')]:
        rows=[r for r in summary if (r['role']=='main' or r['worker'] in ('cpu','gpu')) and
              (q=='main' or (q in ('card','dim') and next(x[q] for x in read_data if x['dataset']==r['dataset'])=='1'))]
        report(name,rows,list(dict.fromkeys(k for r in summary for k in r)))
    report('REAL',[r for r in summary if r['dist']=='REAL'],fixed)
    report('INPUTS',[dict(dataset=tag,input_sha256=v[0],reference_sha256=v[1],reference_n=v[2]) for tag,v in sorted(seen.items())],['dataset','input_sha256','reference_sha256','reference_n'])
    heads=['dataset','role','d','n','method','status','skyline_n','candidate_n','sample_skyline_n','rt_prune','rays_done','time_build','time_query_first','time_total','time_total_sd','id_checks']
    first=[z for z in summary if z['anchor']=='1' and z['stage'][:2] in ('01','04')]
    if mode=='formal':report('FIRST24',first,heads)
    report('ANCHORS15',[z for z in first if z['role']=='main'],heads)
    if mode=='formal':
        table=['% Requires booktabs. Each entry is mean Total in ms.','\\begin{tabular}{lrrrr}','\\toprule',r'Data & Basic & Sample & CUDA & Adaptive \\','\\midrule']
        for w in ['CO','UI','AC']:
            tag=w+'03D02M'
            row=[val(tag,y) for y in ('basic-gpu','sample-gpu','direct-cuda','main')]
            table.append(' & '.join([w]+[f'{x:.3f}' if x!='' else '--' for x in row])+r' \\')
        table+=['\\bottomrule','\\end{tabular}']
        (out/'three_2M.tex').write_text('\n'.join(table)+'\n')
    counts=Counter((r['stage'],r['status']) for r in summary)
    report('COVERAGE',[dict(stage=k[0],status=k[1],cells=v) for k,v in sorted(counts.items())])
    if mode=='formal':
        for name,rows in [('real_totals',[z for z in all_data if z['scope']=='real']),('anchors',[z for z in all_data if z['anchor']=='1'])]:
            L=['% Requires booktabs. Best completed total times in ms. See WINNERS.csv for coverage.',
               r'\begin{tabular}{lrrrrr}',r'\toprule',r'Data & $d$ & $N$ & SkyRay & CPU & GPU \\',r'\midrule']
            for row in rows:
                t=row['dataset']
                def best(family):
                    trial=[v for v in comparisons if v['dataset']==t and v['family']==family and v['ok']]
                    return trial[0]['best_completed_ms'] if trial else ''
                labs=[t.replace('_',r'\_'),str(row['d']),str(row['n'])]
                cpu=[val(t,k) for k in SEQ+PAR+MORE]
                times=[val(t,'main'),min((v for v in cpu if v!=''),default=''),best('GPU')]
                L.append(' & '.join(labs+[f'{v:.3f}' if v!='' else '--' for v in times])+r' \\')
            L+=[r'\bottomrule',r'\end{tabular}']
            if rows:(out/(name+'.tex')).write_text('\n'.join(L)+'\n')
    print(out,Counter(r['status'] for r in summary))
if __name__=='__main__':build(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'formal')
