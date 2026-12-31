"""Validate exact output bytes and metadata on generated SkyAlign cases."""
import csv
from pathlib import Path
import math
import sys
from fixtures import digest, ids


def check(row, fields, out, oracle, profile):
    n, d = int(row['n']), int(row['d'])
    expected = ids(oracle, n)
    got = ids(out, n)
    if len(got) != len(expected) or got != expected or out.read_bytes() != oracle.read_bytes():
        raise ValueError(f"{row['key']} missing {sorted(set(expected)-set(got))[:5]}, extra {sorted(set(got)-set(expected))[:5]}")
    for key, value in dict(build_profile=profile, algorithm='skyalign-improved', variant='skyalign-improved',
                           input_type='binary32', coordinate_type='binary32', n=n, d=d,
                           compiled_d=d, threads_requested=1, skyline_n=len(expected)).items():
        if fields.get(key) != str(value):
            raise ValueError(f'{key} expected {value}, got {fields.get(key)}')
    times = ('time_build','time_query_first','time_total')
    build, query, total = [float(fields[k]) for k in times]
    if not all(math.isfinite(x) and x >= 0 for x in (build, query, total)) or total <= 0 or abs(total-build-query) > 1e-5:
        raise ValueError('Timing interval')
    if profile == 'timing':
        if any((k.startswith('time_') and k not in times) or k.startswith('bytes_') for k in fields):
            raise ValueError('Timing instrumentation')
    elif n > 1:
        if int(fields['bytes_host_device_build']) != n*d*4 or int(fields['pitch']) < d*4:
            raise ValueError('Upload size or pitch')
        for k in ('register_input','unregister_input','copy_rows','wait_upload','wait_build'):
            if not math.isfinite(float(fields['time_'+k])):
                raise ValueError(k)


def validate(cases, result, profile, selection):
    table={r['key']:r for r in csv.DictReader((cases/'expected.csv').open())}
    groups={}
    for line in (result/'stdout').read_text().splitlines():
        if '=' not in line:
            continue
        key,value=line.split('=',1)
        if key=='case':
            name=value
            if name in groups:
                raise ValueError(name)
            group=groups[name]={}
        elif key in group:
            raise ValueError((name,key))
        else:
            group[key]=value
    rows=[]
    for key in (cases/(selection+'.txt')).read_text().splitlines():
        row=table[key]
        path=result/(key+'.ids')
        retained=result/(key+'.retained.ids')
        try:
            check(row,groups[key],path,cases/'expected'/(key+'.ids'),profile)
            if retained.read_bytes()!=path.read_bytes():
                raise ValueError('Retained IDs differ')
            status,reason='PASS',''
        except Exception as e:
            status,reason='FAIL',str(e)
        rows.append(dict(**row,profile=profile,status=status,error=reason,
                         retained_sha256=digest(retained) if retained.exists() else '',
                         actual_sha256=digest(path) if path.exists() else ''))
    with (result/'ID_CHECKS.csv').open('w',newline='') as out:
        writer=csv.DictWriter(out,rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    bad=[r for r in rows if r['status']!='PASS']
    print(result,selection,len(rows),len(bad),'failures')
    for r in bad[:4]:
        print(r['key'],r['error'])
    if bad or len(groups)!=len(rows):
        raise SystemExit(1)


if __name__=='__main__':
    validate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
