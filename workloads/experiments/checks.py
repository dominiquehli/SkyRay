from plan import ROOT, read
import json, hashlib, math
from validation.profile_check import fields as metrics, validate_fields

ADAPTERS = json.loads((ROOT / 'adapters.example.json').read_text())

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
def num(m,k):
    x=float(m[k]);need(math.isfinite(x) and x>=0,k);return x
def check(c,m,numids):
    n,d=int(c['n']),int(c['d'])
    def eq(k,v): need(num(m,k)==v,f'{k} expected {v}, got {m.get(k)}')
    audit = bool(int(c['audit']))
    profile = 'diagnostic' if audit else 'timing'
    expected = dict(n=n, d=d, skyline_n=numids, threads_requested=int(c['threads']), input_type='binary32')
    adapter = ADAPTERS.get(c['algorithm'])
    if adapter:
        name = adapter['name']
        precision = 'binary64' if name.startswith(('sdi','bskytree')) else 'binary32'
        expected.update(algorithm=name, variant=name, coordinate_type=adapter.get('coordinate_type', precision))
        if adapter['matrix'] or name == 'skyalign':
            expected['compiled_d'] = d
        if name == 'skycell':
            need(d == 3, 'SkyCell requires 3D')
            expected['rho'] = 7
        if 'threads_solver' in m:
            expected['threads_solver'] = int(c['threads'])
    else:
        expected.update(algorithm='skyray',variant=c['method'],coordinate_type='binary32',encoding='direct')
    validate_fields(m, profile, c['worker'], expected, audit)
    if adapter:
        return
    need('iqr' not in m or num(m,'iqr') == 0, 'Unexpected coordinate mapping')
    if c['sample_size']!='':
        eq('sample_size',int(c['sample_size']));eq('sample_seed',int(c['seed']))
        if d == 3 or audit: eq('sample_n',min(n,int(c['sample_size'])))
        need(numids<=num(m,'candidate_n')<=n,'candidate_n')
        if not int(c['sample_size']):eq('candidate_n',n)
    if c['method']=='adaptive':
        eq('cutoff',11);eq('rt_prune',int(num(m,'sample_skyline_n')>11))
    if c['method']=='sample-selective':
        need(m['prune']=='single','prune');eq('nested',0);eq('ordered',0)
        eq('bundle', int(c['bundle']))
        eq('projection_cap', int(c['cap']))
        if int(c['bundle']): eq('projection_count', int(c['effective_a']))
    if not audit:
        if c['method'] in ('direct-cuda','sample-gpu'):
            eq('rt_prune',int(c['method']=='sample-gpu'))
        return
    need(d > 3 and int(c['bundle']) > 0, 'Invalid audit')
    g=int(c['bundle']); a=min(int(c['cap']),(d+2)//3)
    r=int(num(m,'candidate_n'));h=(r+1023)//1024;v=(r+g-1)//g
    slots=v+a-1;s=int(num(m,'rays_done'))
    eq('bundle',g);eq('tiles',h);eq('projection_count',a);eq('queries',r);eq('slots',slots)
    need(v<=s<=slots,'active slots')
    eq('bytes_masks',4*a*d*32*((r+31)//32));eq('bytes_tile_hits',4*slots*((h+31)//32))
    eq('tiles_checked',1);eq('tile_pairs',s*h);need(s<=num(m,'tile_hits')<=s*h,'hits outside range')
    if 'count_dominated' in m:
        eq('count_dominated',r-numids)
        visits,raw,words,bits,dt=[num(m,k) for k in ('count_point_blocks','count_block_members',
            'count_nonempty_words','count_survivor_bits','count_strict_tests')]
        need(r<=visits<=g*num(m,'tile_hits') and visits<=raw<=1024*visits,'block counts')
        need(words<=bits<=32*words and r-numids<=dt<=bits<=raw,'filter counts')
    if c['anchor']=='1' and c['role']=='audit':
        anchor=next(x for x in read(ROOT/'anchors.csv') if x['file']==c['dataset']+'.csv')
        fields=['candidate_n','rays_done','tiles','slots','projection_count','bytes_masks','bytes_tile_hits']
        expected=anchor['structure_sha256']
        if anchor['audit_sha256']:
            fields.extend(['tile_hits','tile_pairs'])
            expected=anchor['audit_sha256']
        values=[num(m,k) for k in fields]
        need(all(v.is_integer() for v in values),'non-integer structure field')
        encoded=','.join(str(int(v)) for v in values).encode('ascii')
        need(hashlib.sha256(encoded).hexdigest()==expected,'structure mismatch for '+c['dataset'])
