"""Verify the Linux CPU topology, slot reuse and process watchdog using only short-lived probes."""
from collections import defaultdict
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import threading
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmark import taskset, wait_process, worker_environment
from checks import need
from protocol import dispatch, resources, slots, topology
from settings import PARALLEL_THREADS
from plan import VALIDATION


def exercise(program):
    cores=list(topology().values())
    parallel=slots('parallel',cores,16)
    serial=slots('serial',cores,16)
    need(parallel==[cores[:PARALLEL_THREADS]],'Expected one parallel CPU slot')
    print('Physical cores',cores,'parallel CPU slot',parallel)
    for teams in (parallel,serial):
        children=[sp.Popen(taskset(team)+[program],env=worker_environment(team),stdout=sp.PIPE,text=True)
                  for team in teams]
        for team,child in zip(teams,children):
            lines=child.communicate(timeout=10)[0].splitlines()
            rows=[tuple(map(int,x.split())) for x in lines]
            need(child.returncode==0 and len(rows)==len(team),'Missing worker')
            need(all(size==len(team) and team[i]==cpu and width==1 and err==0
                     for i,size,cpu,width,err in rows),'Unexpected binding '+repr(rows))
            need({r[2] for r in rows}==set(team),'Worker overlap')
        print('Actual bindings verified',len(teams),'x',len(teams[0]))
    active={}
    lock=threading.Lock()
    first=threading.Barrier(2)
    sequence=[]
    cells=[]
    for i,worker in enumerate(['cpu','cpu','cpu','native','cpu','cpu','native']):
        audit=int(i==6)
        cells.append(dict(n='5',cell=str(i),role=str(i),algorithm='SkyRay',worker=worker,
                          dist='REAL',dataset=str(i),d='6',threads=str(PARALLEL_THREADS) if i<3 else '1',argv='[]',audit=str(audit),
                          deadline_s='600',warmups='0',measured='0' if audit else '5'))
    previous=defaultdict(dict)
    def execute(c,i,cpus,count,trigger):
        group=resources(c)
        with lock:
            need(all(g==group and not set(cpus).intersection(t) for g,t in active.values()),'Overlap')
            active[c['cell']]=(group,cpus)
        if group=='parallel':
            need(cpus==parallel[0] and count==1, 'Unexpected parallel placement')
            sequence.append((c['cell'],i))
        if c['cell'] in ('4','5'):
            first.wait(timeout=10)
        sp.run(taskset(cpus)+[sys.executable,'-c','pass'],check=True)
        with lock:
            del active[c['cell']]
        return dict(cell=c['cell'],run=i,status='OK' if group=='parallel' else 'ERROR')
    def save(row):
        need(threading.current_thread() is threading.main_thread(),'Not the coordinator')
        previous[row['cell']][row['run']]=row
    dispatch(cells,cores,16,previous,execute,save)
    need(len(previous)==len(cells) and not active,'Incomplete resource checks')
    need(sequence==[(key,i) for key in ('0','1','2') for i in range(1,6)], 'Parallel rotation')
    print('Parallel CPU order, serial slots and class exclusion verified')


def watchdog(tmp):
    file=tmp/'pid'
    child='import time; time.sleep(20)'
    script=('import subprocess,sys,time,pathlib\n'
            'p=subprocess.Popen([sys.executable,"-c",sys.argv[1]])\n'
            'pathlib.Path(sys.argv[2]).write_text(str(p.pid))\n'
            'time.sleep(20)')
    rec={}
    try:
        wait_process([sys.executable,'-c',script,child,str(file)],tmp,rec,os.environ,1)
    except sp.TimeoutExpired:
        pass
    else:
        raise RuntimeError('Watchdog failed')
    need(rec['exit_code']<0,'Parent still running')
    child=Path('/proc')/file.read_text()/'stat'
    for _ in range(20):
        try:
            if child.read_text().rsplit(')',1)[1].split()[0]=='Z':
                break
        except FileNotFoundError:
            break
        time.sleep(.05)
    else:
        raise RuntimeError('Descendant survived timeout')
    print('Short process group timeout verified')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as work:
        tmp=Path(work)
        exe=tmp/'probe'
        sp.run([os.environ.get('CXX','g++'),'-std=c++17','-fopenmp',VALIDATION/'affinity.cpp',
                '-o',exe],check=True)
        exercise(exe)
        watchdog(tmp)
