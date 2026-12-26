"""Deterministic binary32 fixtures for full-space SkyAlign. No performance jobs."""
import csv
import hashlib
import itertools
from pathlib import Path
import random
import struct
import subprocess
import sys


def f32(x):
    return struct.unpack('=f', struct.pack('=f', x))[0]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open() as stream:
        return [tuple(map(f32, map(float, row))) for row in csv.reader(stream)]


def enumerate_ids(rows):
    return [i for i, p in enumerate(rows) if not any(
        p != q and all(x <= y for x, y in zip(q, p)) for q in rows)]


def ids(path, n):
    raw = [int(x) for x in path.read_text().splitlines()]
    if any(i < 0 or i >= n for i in raw) or len(raw) != len(set(raw)):
        raise ValueError(f"Invalid or duplicate ID in {path}")
    return sorted(raw)


def prepare(work, generator, original, real):
    folder = work / 'input'
    folder.mkdir(parents=True, exist_ok=True)
    records = []
    def add(name, width, rows, expected=None, source='fixture'):
        tag = f'd{width:02}-{name}'
        path = folder / (tag+'.csv')
        if rows is not None:
            with path.open('w') as stream:
                for row in rows:
                    assert len(row) == width
                    stream.write(','.join(map(str, row))+'\n')
        rows = read_rows(path)
        assert all(len(row) == width for row in rows)
        records.append(dict(key=tag,d=width,n=len(rows),kind=name.split('-')[0],
                            sha256=digest(path),source=source))
        if expected is not None:
            assert enumerate_ids(rows) == expected
        return path
    for d in range(1,33):
        rng = random.Random(20260224+d)
        zero = [0]*d
        add('single',d,[zero])
        add('pair',d,[zero, [1]*d])
        add('equal',d,[zero]*13)
        add('chain',d,[[i]*d for i in range(32,-1,-1)]+[zero])
        add('constant',d,[[i%6-2]+[0]*(d-1) for i in range(31)])
        add('adjacent',d,[[v]+[0]*(d-1) for v in (1,1+2**-23,1,1+2**-23)])
        add('signedzero',d,[[v]+[1]*(d-1) for v in (0.,-0.,0.,1.,-0.)])
        add('ties',d,[[3]*d,[1]*d,[2]*d,[1]*d,[3]*d])
        large = f32((2-2**-23)*2**127)
        add('large',d,[[x]+[0]*(d-1) for x in (large, -large, 10000., -large, 0.)])
        add('small',d,[[x]+[0]*(d-1) for x in (-2**-149, 2**-149, 0., -0., -2**-149)])
        add('sentinel',d,[[x]+[10000.]*(d-1) for x in (10001.,10000.,9999.,9999.)])
        if d>1:
            add('anti',d,[[i,32-i]+[0]*(d-2) for i in range(32)])
        for j in range(d):
            k=(j+1)%d
            for tag,sign,block,expected in [('up',1,False,[0,2]),('down',-1,False,[1]),('block',1,True,[0,1,2])]:
                if block and d==1:
                    continue
                q=zero.copy()
                q[j]=sign
                if block:
                    q[k]=-1
                add(f'axis-{j}-{tag}',d,[zero,q,zero],expected)
                if d>1:
                    extra=[]
                    for i in range(32):
                        p=[rng.choice([-1,0,1]) for _ in range(d)]
                        x,y=rng.sample(range(d),2)
                        p[x],p[y]=-3,3
                        extra.append(p)
                    add(f'embedded-{j}-{tag}',d,[zero,*extra[:16],q,*extra[16:],zero])
        for n in (31,32,33,127,128,129,255,256,257,1023,1024,1025):
            if d not in (3,4,6,8,12,16,17,18,19,20,21,22,23,24,28,30,31,32) and n!=129:
                continue
            rows=[[rng.randrange(-7,8) for _ in range(d)] for i in range(n)]
            rows[1],rows[-1]=rows[0],rows[0]
            add('tail-'+str(n),d,rows)
        a=[[rng.randrange(-3,4) for _ in range(d)] for _ in range(129)]
        a[25],a[99]=a[3],a[3]
        add('permutation',d,a)
        order=list(range(len(a)))
        axes=list(range(d))
        rng.shuffle(order)
        rng.shuffle(axes)
        add('roworder',d,[a[i] for i in order])
        add('colorder',d,[[p[j] for j in axes] for p in a])
        (folder/f'd{d:02}.order').write_text(' '.join(map(str,order)))
        for dist in ('UI','CO','AC'):
            if d==1 and dist!='UI':
                continue
            name=f'd{d:02}-{dist}.csv'
            parent=original/f'{dist}{d:02}D02M.csv'
            if parent.exists():
                with parent.open('rb') as src, (folder/name).open('wb') as out:
                    out.writelines(itertools.islice(src,137))
                source=parent.name+' first 137 rows'
            else:
                with (folder/name).open('wb') as out:
                    subprocess.run([generator,dist,str(d),'137','float','--seed','20260224'],
                                   stdout=out,stderr=subprocess.DEVNULL,check=True)
                source='synthdata seed 20260224'
            add(dist,d,None,source=source)
    for name in ['HIGGS','EEG','GAIA']:
        for d in ([24] if name=='EEG' else [24,28]):
            csvfile=f'R_{name}_{d}D.csv'
            path=real/('HIGGS' if name=='HIGGS' else 'real11m/'+('Gaia' if name=='GAIA' else name))/csvfile
            ready=path.parent/'preparation.json'
            if path.exists() and (name=='HIGGS' or ready.exists()):
                with path.open('rb') as src,(folder/f'd{d:02}-{name}.csv').open('wb') as out:
                    out.writelines(itertools.islice(src,129))
                add(name,d,None,source=csvfile+' first 129 rows')
    add('empty',0,[])
    for d in [33,64,343]:
        path=folder/f'reject{d}.csv'
        path.write_text(','.join(['1']*d)+'\n')
    (folder/'lossy.csv').write_text('1e30,0,1\n1e-35,1,0\n')
    (folder/'bad.csv').write_text('1,2,nan\n')
    with (work/'cases.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    for label,selected in [('all',records),
        ('sanitize',[r for r in records if r['key'].endswith(('-tail-129','-equal')) or
                    (r['d']==32 and (r['key'].startswith('d32-embedded-31') or r['key'].endswith('-tail-1025')))]),
        ('legacy',[r for r in records if 17<=r['d']<=20])]:
        (work/(label+'.txt')).write_text(''.join(r['key']+'\n' for r in selected))
    print(len(records),'cases')


def answer(work, oracle):
    folder=work/'expected'
    folder.mkdir(exist_ok=True)
    cases=list(csv.DictReader((work/'cases.csv').open()))
    for r in cases:
        tag=r['key']
        f=work/'input'/(tag+'.csv')
        points=read_rows(f)
        path=folder/(tag+'.ids')
        if points:
            subprocess.run([oracle,f,'binary32',r['d'],path],check=True,stdout=subprocess.DEVNULL)
        else:
            path.write_bytes(b'')
        expected=ids(path,len(points))
        if len(points)<=257:
            actual=enumerate_ids(points)
            assert actual==expected,(tag,actual,expected)
        if r['kind'] in ('roworder','colorder'):
            order=list(map(int,(f.parent/(tag[:3]+'.order')).read_text().split()))
            back=sorted(order[i] for i in expected) if r['kind']=='roworder' else expected
            assert back==ids(folder/(tag[:3]+'-permutation.ids'),len(points)),tag
        r.update(reference_sha256=digest(path),skyline_n=len(expected))
    with (work/'expected.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,cases[0].keys())
        writer.writeheader()
        writer.writerows(cases)
    print(len(cases),'complete answers')


if __name__=='__main__':
    mode,location,*args=sys.argv[1:]
    if mode=='prepare':
        prepare(Path(location),*map(Path,args))
    elif mode=='answer':
        answer(Path(location),*map(Path,args))
    else:
        raise SystemExit('Expected prepare or answer')
