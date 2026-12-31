"""Disposable, deterministic process doubles. Never launch an operator or open a workload."""
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import benchmark
from checks import ADAPTERS, binding
from plan import ROOT, ROUNDS, read, write
from redraw import aggregate, draw
import results


class Interrupted(Exception):
    pass


def output(cell, number):
    adapter=ADAPTERS.get(cell['algorithm'])
    key=adapter['name'] if adapter else 'skyray'
    d=int(cell['d'])
    audit=int(cell['audit'])
    m=dict(build_profile='diagnostic' if audit else 'timing',algorithm=key,variant=key,
           n=cell['n'],d=d,compiled_d=d,skyline_n=2,input_type='binary32',threads_requested=cell['threads'],
           coordinate_type='binary64' if key.startswith(('sdi','bskytree')) else 'binary32',
           time_build=number/4,time_query_first=number*3/4,time_total=number)
    if adapter:
        if adapter['matrix']:
            m.update(threads_solver=cell['threads'])
        if key=='skycell':
            m.update(rho=7)
        return m
    m.update(variant=cell['method'],encoding='direct',candidate_n=int(cell['n']) if cell['sample_size']=='0' else 3)
    if cell['sample_size']:
        m.update(sample_size=cell['sample_size'],sample_seed=cell['seed'],sample_n=min(int(cell['n']),int(cell['sample_size'])))
    if cell['method']=='adaptive':
        m.update(sample_skyline_n=2,cutoff=64,rt_prune=0)
    if cell['method'] in ('direct-cuda','sample-gpu'):
        m.update(rt_prune=int(cell['method']=='sample-gpu'))
    if cell['method']=='sample-selective':
        g,a=int(cell['bundle']),int(cell['effective_a'] or min((d+2)//3,8))
        m.update(refine=1,prune='single',nested=0,ordered=0,bundle=g,projection_cap=cell['cap'],projection_count=a)
        if audit:
            v=(3+g-1)//g
            m.update(tiles_checked=1,queries=3,tiles=1,rays_done=v,slots=v+a-1,tile_pairs=v,tile_hits=v,
                     bytes_uniform=4*a if d>=8 else 0,bytes_masks=128*a*d,bytes_tile_hits=4*(v+a-1),bytes_allocation_device_peak=4096)
    return m


class Campaign(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp=Path(tmp.name)
        self.start=[]
        self.events={}
        self.exes={}

    def fixture(self, mode='formal', select=None):
        data=self.tmp/'data'
        data.mkdir(exist_ok=True)
        self.opt=dict(mode=mode,data_dir=data,timing_bin=self.tmp/'timing',diagnostic_bin=self.tmp/'diagnostic',
                      tools_bin=self.tmp/'timing',serial_jobs=16,out=self.tmp/'simulated')
        cells,rows=benchmark.schedule(self.opt)
        self.cells=[c for c in cells if select is None or select(c)]
        self.key={c['cell']:c for c in self.cells}
        tags={c['dataset'] for c in self.cells}
        self.data=[r for r in rows if r['dataset'] in tags]
        for c in self.cells:
            # Keep the actual plan keys but use a tiny artificial population. Anchor hashes
            # belong only to the real 2M inputs and cannot validate a mock tile.
            c['anchor']='0'
            c['n']=str(3+int(c['n'])//1000000)
            name,_=binding(c)
            if name=='unsupported':
                continue
            path=self.opt['diagnostic_bin' if c['audit']=='1' else 'timing_bin']/Path(name).name
            path.parent.mkdir(exist_ok=True)
            path.write_text('Non-executable fixture content '+name)
            path.chmod(0o700)
            self.exes[name]=path
        for r in self.data:
            content=(r['dataset']+'\n').encode()
            (data/r['file']).write_bytes(content)
            r.update(n=str(3+int(r['n'])//1000000),input_sha256=hashlib.sha256(content).hexdigest(),
                     ref_sha256=hashlib.sha256(b'0\n2\n').hexdigest(),ref_n='2')

    def fake(self, cmd, stdout, stderr, **kwargs):
        path=Path(cmd[-1])
        key, index=path.parent.parent.name,int(path.parent.name)
        c=self.key[key]
        self.start.append((key,index))
        event=self.events.get((key,index),'OK')
        if event=='interrupt':
            raise Interrupted()
        if event=='OOM':
            stderr.write(b'out of memory')
        ids={'WRONG_ID':b'0\n1\n','repeat':b'0\n0\n','range':b'0\n999\n'}.get(event,b'0\n2\n')
        path.write_bytes(ids)
        m=output(c,max(1,index))
        if event=='different_residual':
            m['candidate_n']=4
        if event=='INVALID':
            m['build_profile']='invalid'
        stdout.write(''.join(f'{k}={v}\n' for k,v in m.items()).encode())

        class Trial:
            returncode={'TIMEOUT':124,'ERROR':1,'OOM':2}.get(event,0)
            def wait(self,timeout=None):
                return self.returncode
        return Trial()

    def execute(self):
        with patch.object(benchmark,'capture',return_value='mock'), \
             patch.object(benchmark,'topology',return_value={str(i):i for i in range(24)}), \
             patch.object(benchmark.sp,'Popen',side_effect=self.fake),contextlib.redirect_stdout(io.StringIO()):
            benchmark.run(self.opt,self.cells,self.data)
        self.root=next((self.opt['out']/self.opt['mode']).iterdir())
        self.report=self.root/'report'
        self.summary=read(self.report/'SUMMARY.csv')
        return read(self.report/'RUNS.csv')

    def one(self):
        self.fixture('quick',lambda c:c['dataset']=='UI03D02M' and c['role']=='main')
        return self.cells[0]['cell']

    def test_stats_recovery(self):
        k=self.one()
        self.events[k,3]='interrupt'
        with self.assertRaises(Interrupted):
            self.execute()
        self.events.clear()
        self.start.clear()
        records=self.execute()
        self.assertEqual(self.start,[(k,3),(k,4),(k,5)])
        self.assertEqual(len(records),5)
        for t in (self.summary[0],aggregate(records)[0]):
            self.assertEqual(float(t['time_total']),3)
            self.assertAlmostEqual(float(t['time_total_sd']),1.58113883)
        self.assertEqual(aggregate(records[:3]),[])
        self.assertEqual(aggregate(records[:2]+records[3:]),[])
        self.assertEqual(aggregate(records+[records[0]]),[])
        for field in ('binary','ref_sha256','campaign','input_sha256'):
            forged=[dict(row) for row in records]
            forged[-1][field]='wrong'
            if field=='ref_sha256':
                forged[-1]['ids_sha256']='wrong'
            with self.assertRaises(ValueError):
                aggregate(forged)
        draw(self.report/'RUNS.csv')
        self.assertTrue((self.report/'UI03D02M.pdf').is_file())
        # A truncated tail is recoverable from the immutable receipt.
        ledger=self.root/'ledger.jsonl'
        ledger.write_bytes(ledger.read_bytes()[:-7])
        self.start.clear()
        self.execute()
        self.assertFalse(self.start)
        last=self.root/'raw'/k/'5'
        saved=last.with_name('5.partial.fixture')
        last.rename(saved)
        lines=ledger.read_bytes().splitlines(keepends=True)
        ledger.write_bytes(b''.join(lines[:3]))
        (self.root/'raw'/k/'4').rename(last.with_name('4.partial.fixture'))
        results.build(self.root)
        draw(self.report/'RUNS.csv')
        self.assertFalse((self.report/'UI03D02M.pdf').exists())
        self.assertFalse(read(self.report/'timings.csv'))
        self.assertEqual(read(self.report/'SUMMARY.csv')[0]['status'],'INCOMPLETE')

    def test_failure_and_lineage(self):
        for state,rnd in [('TIMEOUT',1),('TIMEOUT',3),('TIMEOUT',5),('WRONG_ID',2),('OOM',2),
                          ('ERROR',2),('INVALID',2),('repeat',2),('range',2)]:
            with self.subTest(state=state,round=rnd),tempfile.TemporaryDirectory() as tmp:
                self.tmp=Path(tmp)
                self.start.clear()
                self.fixture(select=lambda c:c['role']=='SkyAlign' and c['d']=='3' and c['dist']=='UI'
                             and c['n'] in ('1000000','2000000'))
                a,b=sorted(self.cells,key=lambda c:int(c['n']))
                self.events={(a['cell'],rnd):state}
                self.execute()
                states={r['cell']:r for r in self.summary}
                self.assertEqual(states[a['cell']]['status'],'WRONG_ID' if state in ('repeat','range') else state)
                self.assertFalse(states[a['cell']].get('time_total'))
                self.assertEqual(len(self.start),rnd+(0 if state=='TIMEOUT' else 5))
                self.assertEqual(states[b['cell']]['status'],'SKIP_AFTER_TIMEOUT' if state=='TIMEOUT' else 'OK')
                if state=='TIMEOUT':
                    self.assertEqual(states[b['cell']]['reason'],a['cell'])
                    ledger=self.root/'ledger.jsonl'
                    ledger.write_bytes(b''.join(ledger.read_bytes().splitlines(keepends=True)[:-1]))
                    (self.root/'raw'/b['cell']/'0').rename(self.tmp/'excluded')
                self.start.clear()
                self.execute()
                self.assertFalse(self.start)

    def test_old_identity(self):
        from protocol import restore
        self.one()
        self.execute()
        info=json.loads((self.root/'identity.json').read_text())
        with self.assertRaises(ValueError):
            restore(self.root,info,'different')
        for field in ('binary','algorithm','variant','role'):
            rows=read(self.report/'RUNS.csv')
            rows[-1]['cli_'+field if field=='variant' else field]='other'
            with self.subTest(field=field), self.assertRaises(ValueError):
                aggregate(rows)

    def test_incomplete_rounds(self):
        self.one()
        rows=self.execute()
        for i in range(5):
            bad=[dict(row) for row in rows]
            bad[i]['status']='WRONG_ID'
            self.assertEqual(aggregate(bad),[])

    def test_audit_mismatch(self):
        self.fixture(select=lambda c:c['dataset']=='CO06D02M' and c['role'] in ('main','audit'))
        key=next(c['cell'] for c in self.cells if c['role']=='main')
        for i in ROUNDS:
            self.events[key,i]='different_residual'
        with self.assertRaisesRegex(ValueError,'audit mismatch'):
            self.execute()

    def test_no_success(self):
        k=self.one()
        self.events[k,1]='OOM'
        self.execute()
        draw(self.report/'RUNS.csv')
        self.assertFalse(list(self.report.rglob('*.pdf')))
        self.assertFalse(read(self.report/'timings.csv'))
        self.assertNotIn('time_total',self.summary[0])

    def test_ledger(self):
        k=self.one()
        self.execute()
        ledger=self.root/'ledger.jsonl'
        orig=ledger.read_bytes()
        ledger.write_bytes(orig+orig.splitlines(keepends=True)[0])
        with self.assertRaises(ValueError):
            self.execute()
        ledger.write_bytes(orig)
        receipt=self.root/'raw'/k/'1'/'record.json'
        old=receipt.read_bytes()
        receipt.write_bytes(b'{')
        with self.assertRaises(ValueError):
            self.execute()
        receipt.write_bytes(old)
        lines=orig.splitlines(keepends=True)
        for field in ('binary','input_sha256','ref_sha256','campaign'):
            r=json.loads(old)
            r['identity'][field]='changed'
            receipt.write_text(json.dumps(r))
            ledger.write_bytes(receipt.read_bytes()+b'\n'+b''.join(lines[1:]))
            with self.assertRaises(ValueError):
                self.execute()
        receipt.write_bytes(old)
        ledger.write_bytes(orig)
        (receipt.parent/'first.ids').write_text('0\n1\n')
        with self.assertRaises(ValueError):
            self.execute()

    def test_mixed(self):
        self.fixture(select=lambda c:c['dist']=='UI' and c['d']=='24' and c['n'] in ('1000000','2000000')
                     and c['role'] in ('main','SkyCell','Hybrid','PSkyline','SkyAlign-Improved'))
        for c in self.cells:
            if c['n']=='4' and c['role'] in ('Hybrid','PSkyline'):
                self.events[c['cell'],1]='TIMEOUT' if c['role']=='Hybrid' else 'ERROR'
        self.execute()
        self.assertEqual({r['status'] for r in self.summary},{'OK','UNSUPPORTED','TIMEOUT','ERROR','SKIP_AFTER_TIMEOUT'})
        draw(self.report/'RUNS.csv')
        self.assertTrue(all(r['winner']!='Hybrid' for r in read(self.report/'WINNERS.csv')))
        self.assertTrue(all(not r['speedup'] for r in read(self.report/'SPEEDUPS.csv') if r['status']!='OK'))

    def test_diagnostic_only(self):
        self.fixture(select=lambda c:c['audit']=='1' and c['role']=='audit')
        records=self.execute()
        self.assertEqual(len(records),12)
        self.assertEqual({r['status'] for r in self.summary},{'AUDITED'})
        self.assertFalse(aggregate(records))
        draw(self.report/'RUNS.csv')
        self.assertFalse(read(self.report/'timings.csv'))

    def test_full_simulation(self):
        for mode, counts in [('formal',Counter(OK=798,AUDITED=72,UNSUPPORTED=78)),
                             ('external',Counter(OK=72,AUDITED=3,UNSUPPORTED=12))]:
            self.fixture(mode)
            self.start.clear()
            records=self.execute()
            self.assertEqual(Counter(r['status'] for r in self.summary),counts)
            self.assertEqual(len(self.start),5*counts['OK']+counts['AUDITED'])
            self.assertEqual(len(aggregate(records)),counts['OK'])
            self.assertTrue(all(float(r['speedup'])==1 for r in read(self.report/'SPEEDUPS.csv') if r['status']=='OK'))
            draw(self.report/'RUNS.csv')
            self.assertTrue(any(self.report.glob('*.pdf')))
            if mode=='formal':
                tex=(self.report/'anchors.tex').read_text()
                self.assertIn('SkyAlign & SkyAlign-Improved',tex)
                self.assertTrue((self.report/'figures/card_UI.pdf').is_file())
            if mode=='external':
                for kind in ('observed','simulated'):
                    self.assertTrue((self.report/(kind+'.tex')).exists())
                    self.assertEqual({r['kind'] for r in read(self.report/(kind.upper()+'.csv'))},{kind})

    def test_collection_export(self):
        # Share the tiny input and process doubles with the original protocol tests.
        import reproduce
        from plan import PAR, MORE
        registry = {}
        all_keys = {}
        for mode in ('formal','external'):
            self.fixture(mode)
            registry[mode] = self.cells,self.data
            all_keys.update(self.key)
        self.key = all_keys
        def select(opt):
            cells,rows=registry[opt['mode']]
            if 'algorithms' in opt:
                cells=[c for c in cells if c['algorithm'] in opt['algorithms']]
            return cells,rows
        for scope in ('synthetic','external'):
            (self.tmp/scope).symlink_to(self.tmp/'data',target_is_directory=True)
        for profile in ('timing','diagnostic'):
            dest=self.tmp/'build'/profile/'native'
            dest.mkdir(parents=True)
            (dest/'bin').symlink_to(self.tmp/profile,target_is_directory=True)
        (self.tmp/'ids').mkdir()
        for tag in {c['dataset'] for c in self.key.values()}:
            (self.tmp/'ids'/(tag+'.ids')).write_bytes(b'0\n2\n')
        target=self.tmp/'combined.csv'
        key='07_cpu__CO03D01M__PSkyline'
        self.events[key,2]='TIMEOUT'
        self.events['11_real__R_EEG_03D__Hybrid',1]='WRONG_ID'
        with patch.object(benchmark,'schedule',side_effect=select), \
             patch.object(benchmark,'capture',return_value='mock'), \
             patch.object(benchmark,'topology',return_value={str(i):i for i in range(24)}), \
             patch.object(benchmark.sp,'Popen',side_effect=self.fake),contextlib.redirect_stdout(io.StringIO()):
            folders=reproduce.collect(self.tmp,self.tmp/'build',self.tmp/'study')
            cells=reproduce.registry()
            reproduce.export(reproduce.measured(folders),cells,target)
            self.assertEqual(len(folders),6)
            rows=read(target)
            self.assertEqual(len({r['cell'] for r in rows}),1035)
            self.assertEqual(Counter(r['status'] for r in rows),
                             Counter(OK=4425-24-5,TIMEOUT=1,WRONG_ID=1,SKIP_AFTER_TIMEOUT=4,UNSUPPORTED=90))
            self.assertEqual(list(rows[0]),reproduce.COLUMNS)
            active=[(k,i) for k,i in self.start if self.key[k]['algorithm'] in PAR+MORE]
            self.assertEqual(len(active),1555-23-4)
            self.assertEqual(active[:5],[('07_cpu__CO04D01M__PSkyline',i) for i in ROUNDS])
            self.assertEqual(active[5:7],[(key,1),(key,2)])
            self.assertEqual(active[7][0],'07_cpu__UI03D01M__PSkyline')
            for bad in (rows[:-1],rows+[rows[0]],[dict(rows[0],threads='8')]+rows[1:],
                        [dict(rows[0],campaign='other')]+rows[1:]):
                with self.assertRaises(ValueError):
                    reproduce.validated(bad,cells)
            summary=results.final_tables(target,self.tmp/'combined')
            self.assertEqual(len(summary),1035)
            self.assertEqual(sum(r['status']=='OK' for r in summary),870-6)
            self.start.clear()
            reproduce.collect(self.tmp,self.tmp/'build',self.tmp/'study')
            self.assertEqual(self.start,[])
