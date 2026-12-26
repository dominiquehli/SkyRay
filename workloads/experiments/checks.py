from plan import ROOT, read
import re, hashlib, math

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()
def need(x,msg):
    if not x: raise ValueError(msg)
def refcheck(path,n):
    last=-1; count=0; h=hashlib.sha256()
    with open(path,'rb') as f:
        for buf in f:
            i=int(buf)
            need(last<i<n and buf==b'%d\n'%i,'reference ID format/order/range')
            count+=1; last=i; h.update(buf)
    need(0<count<=n,'reference cardinality')
    return h.hexdigest(),count
def metrics(buf):
    return dict(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)=([^\r\n]*)',buf,re.M))
def num(m,k):
    x=float(m[k]);need(math.isfinite(x) and x>=0,k);return x
def check(c,m,numids):
    n,d=int(c['n']),int(c['d'])
    def eq(k,v): need(num(m,k)==v,f'{k} expected {v}, got {m.get(k)}')
    eq('n',n);eq('d',d);eq('skyline_n',numids)
    eq('threads_requested',int(c['threads']))
    need(m['input_type']=='binary32','input_type')
    t=num(m,'time_total');need(t>0 and abs(t-num(m,'time_build')-num(m,'time_query_first'))<0.00001,'clock mismatch')
    if c['worker']!='native':
        need(m.get('coordinate_type') in ('binary32','binary64'),'missing baseline coordinate_type')
        if c['algorithm'].startswith('SDI'):
            need(m['algorithm']==c['algorithm'].lower() and m['coordinate_type']=='binary64','SDI path or precision')
        if c['algorithm']=='SkyAlign':
            need(m['algorithm']=='skyalign' and m['coordinate_type']=='binary32','SkyAlign path or precision')
        if c['algorithm']=='SkyAlign' or 'compiled_d' in m:eq('compiled_d',d)
        if 'threads_solver' in m:eq('threads_solver',int(c['threads']))
        return
    need(m['algorithm']=='skyray' and m['variant']==c['method'],'path')
    need(m['coordinate_type']=='binary32' and m['encoding']==('integer-aggregate' if c['method']=='aggregate' else 'direct'),'encoding')
    if c['sample_size']!='':
        eq('sample_size',int(c['sample_size']));eq('sample_seed',int(c['seed']))
        eq('sample_n',min(n,int(c['sample_size'])))
        need(numids<=num(m,'candidate_n')<=n,'candidate_n')
        if not int(c['sample_size']):eq('candidate_n',n)
    if c['method']=='adaptive':
        eq('cutoff',11);eq('rt_prune',int(num(m,'sample_skyline_n')>11))
    if c['method']=='sample-selective':
        need(m['prune']=='single','prune');eq('nested',0);eq('ordered',0)
    if d==3 and c['method'] in ('adaptive','sample-gpu','direct-cuda','basic-gpu'):
        expected=int(num(m,'candidate_n')) if c['method']!='basic-gpu' else n
        eq('compact_n',expected);eq('batches',1);eq('rays_done',expected)
        if c['method'] in ('direct-cuda','sample-gpu'):eq('rt_prune',int(c['method']=='sample-gpu'))
    if not int(c['bundle'] or 0):
        if c['method']=='sample-selective':need(not int(float(m.get('bundle',0))),'wrong point mode')
        return
    g=int(c['bundle']); a=min(int(c['cap']),(d+2)//3)
    r=int(num(m,'candidate_n'));h=(r+1023)//1024;v=(r+g-1)//g
    slots=v+a-1;s=int(num(m,'rays_done'))
    eq('bundle',g);eq('tiles',h);eq('projection_count',a);eq('queries',r);eq('slots',slots)
    need(v<=s<=slots,'active slots')
    eq('bytes_masks',4*a*d*32*((r+31)//32));eq('bytes_tile_hits',4*slots*((h+31)//32))
    if int(c['audit']):
        eq('tiles_checked',1);eq('tile_pairs',s*h);need(s<=num(m,'tile_hits')<=s*h,'hits outside range')
        if 'count_dominated' in m:
            eq('count_dominated',r-numids)
            visits,raw,words,bits,dt=[num(m,k) for k in ('count_point_blocks','count_block_members',
                'count_nonempty_words','count_survivor_bits','count_strict_tests')]
            need(r<=visits<=g*num(m,'tile_hits') and visits<=raw<=1024*visits,'block counts')
            need(words<=bits<=32*words and r-numids<=dt<=bits<=raw,'filter counts')
    else:need('tile_hits' not in m and 'count_dominated' not in m,'audit in measured job')
    if c['anchor']=='1' and c['role'] in ('main','audit'):
        anchor=next(x for x in read(ROOT/'anchors.csv') if x['file']==c['dataset']+'.csv')
        fields=['candidate_n','rays_done','tiles','slots','projection_count','bytes_masks','bytes_tile_hits']
        expected=anchor['structure_sha256']
        if int(c['audit']) and anchor['audit_sha256']:
            fields.extend(['tile_hits','tile_pairs'])
            expected=anchor['audit_sha256']
        values=[num(m,k) for k in fields]
        need(all(v.is_integer() for v in values),'non-integer structure field')
        encoded=','.join(str(int(v)) for v in values).encode('ascii')
        need(hashlib.sha256(encoded).hexdigest()==expected,'structure mismatch for '+c['dataset'])
