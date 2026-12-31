"""Small protocol checks without a GPU, a build or experimental inputs."""
from pathlib import Path
import json
import tempfile
import unittest

from benchmark import binding, schedule
from protocol import series
from protocol import slots, rounds
from validation.test_campaign import Campaign
from checks import check, ADAPTERS


class Protocol(unittest.TestCase):
    def test_schedule(self):
        for mode, counts in [('formal',(78,948,798,72,78)),('quick',(2,28,27,0,1)),('external',(6,87,72,3,12))]:
            cells, inputs = schedule(dict(mode=mode))
            unsupported = sum(binding(c)[0]=='unsupported' for c in cells)
            audits = sum(int(c['audit']) for c in cells)
            self.assertEqual((len(inputs),len(cells),len(cells)-unsupported-audits,audits,unsupported),counts)
            for cell in cells:
                self.assertEqual(rounds(cell),(-1,) if cell['audit']=='1' else (1,2,3,4,5))
            self.assertEqual(slots('parallel',list(range(24)),16),[list(range(24))])
            with self.assertRaises(ValueError):
                slots('parallel',list(range(23)),16)

    def test_timeout_keys(self):
        cell=schedule(dict(mode='formal',algorithms=['SkyAlign'],datasets=['CO03D02M']))[0][0]
        self.assertNotEqual(series(cell),series(dict(cell,dist='AC')))
        self.assertNotEqual(series(cell),series(dict(cell,d='6')))
        self.assertNotEqual(series(cell),series(dict(cell,algorithm='SkyAlign-Improved')))
        self.assertNotEqual(series(cell),series(dict(cell,threads='24')))
        self.assertNotEqual(series(cell),series(dict(cell,role='other')))
        self.assertNotEqual(series(cell),series(dict(cell,audit='1')))
        observed=dict(cell,dist='REAL',dataset='R_NYC_03D')
        self.assertNotEqual(series(observed),series(dict(observed,dataset='R_EEG_03D')))

    def test_exact_selection(self):
        target = schedule(dict(mode='quick'))[0][0]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'keys.csv'
            p.write_text('cell\n'+target['cell']+'\n')
            self.assertEqual(schedule(dict(mode='formal',cells_file=p))[0],[target])
            for bad in ['bad','cell\nno_such_key','cell\n'+(target['cell']+'\n')*2]:
                p.write_text(bad)
                with self.assertRaises(ValueError):
                    schedule(dict(mode='formal',cells_file=p))

    def test_profile(self):
        c = schedule(dict(mode='quick',roles=['main'],datasets=['CO06D02M']))[0][0]
        row = dict(build_profile='timing',algorithm='skyray',variant=c['method'],encoding='direct',
                   n=c['n'],d=c['d'],threads_requested=1,input_type='binary32',coordinate_type='binary32',
                   skyline_n=1,candidate_n=2,sample_size=c['sample_size'],sample_seed=c['seed'],
                   refine=1,prune='single',nested=0,ordered=0,bundle=c['bundle'],projection_cap=c['cap'],
                   projection_count=c['effective_a'],time_build=1,time_query_first=2,time_total=3)
        check(c,row,1)
        for override in [dict(build_profile='diagnostic'),dict(time_total=1),dict(bytes_masks=0),
                         dict(count_tests=1),dict(rays_done=1),dict(bundle=1),dict(sample_seed=0),dict(refine=0)]:
            with self.assertRaises(ValueError):
                check(c,{**row,**override},1)

    def test_refined(self):
        from validation.test_campaign import output
        c = schedule(dict(mode='formal', roles=['audit'], datasets=['CO12D02M']))[0][0]
        row = {k:str(v) for k,v in output(c,1).items()}
        check(c,row,2)
        for key in ('tiles_checked','bytes_uniform','slots','bytes_masks','bytes_tile_hits',
                    'projection_count','sample_size','refine','tile_pairs','tile_hits'):
            bad = dict(row)
            bad[key] = str(int(row[key])+1)
            with self.subTest(field=key), self.assertRaises(ValueError):
                check(c,bad,2)
        missing = dict(row)
        del missing['refine']
        with self.assertRaises((ValueError, KeyError)):
            check(c,missing,2)
        args=json.loads(c['argv'])
        args.remove('--refine')
        with self.assertRaises(ValueError):
            binding(dict(c,argv=json.dumps(args)))
        # A legacy, unrefined row still needs its independently registered layout.
        with self.assertRaisesRegex(ValueError,'structure mismatch'):
            check(dict(c,argv=json.dumps(args)),missing,2)

    def test_cutoff(self):
        from validation.test_campaign import output
        c=schedule(dict(mode='quick',roles=['main'],datasets=['UI03D02M']))[0][0]
        m=output(c,1)
        for k in (64,65):
            row=dict(m,sample_skyline_n=k,rt_prune=int(k>64))
            check(c,row,2)
            for changed in [dict(cutoff=11),dict(rt_prune=int(k<=64))]:
                with self.assertRaises(ValueError):
                    check(c,{**row,**changed},2)

    def test_selection_only(self):
        for mode, count in [('formal',375),('external',9)]:
            selected,_=schedule(dict(mode=mode,algorithms=['SkyRay']))
            self.assertEqual(len(selected),count)
            self.assertEqual({binding(c)[0] for c in selected},{'skyray','diagnostic/skyray'})

    def test_skyalign(self):
        for name,limit,other in [('SkyAlign',20,'skyalign-improved'),('SkyAlign-Improved',32,'skyalign')]:
            c = schedule(dict(mode='quick',algorithms=[name],datasets=['UI03D02M']))[0][0]
            key = ADAPTERS[name]['name']
            row = dict(build_profile='timing',algorithm=key,variant=key,n=c['n'],d=3,compiled_d=3,
                       threads_requested=1,input_type='binary32',coordinate_type='binary32',skyline_n=1,
                       time_build=1,time_query_first=2,time_total=3)
            check(c,row,1)
            for change in [dict(algorithm=other,variant=other), dict(compiled_d=4), dict(coordinate_type='binary64')]:
                with self.assertRaises(ValueError):
                    check(c,{**row,**change},1)
            high = dict(c,d=str(limit+1))
            self.assertEqual(binding(high)[0],'unsupported')
            with self.assertRaises(ValueError):
                check(high,dict(row,d=limit+1,compiled_d=limit+1),1)

    def test_skycell(self):
        c = schedule(dict(mode='quick',algorithms=['SkyCell'],datasets=['UI03D02M']))[0][0]
        precision = ADAPTERS['SkyCell']['coordinate_type']
        self.assertEqual(precision, 'binary32')
        row = dict(build_profile='timing',algorithm='skycell',variant='skycell',rho=7,n=c['n'],d=3,
                   threads_requested=1,input_type='binary32',coordinate_type=precision,skyline_n=1,
                   time_build=1,time_query_first=2,time_total=3)
        check(c,row,1)
        other = 'binary64' if precision=='binary32' else 'binary32'
        for override in [dict(coordinate_type=other), dict(rho=6), dict(d=4)]:
            with self.assertRaises(ValueError):
                check(c,{**row,**override},1)


if __name__ == '__main__':
    unittest.main()
