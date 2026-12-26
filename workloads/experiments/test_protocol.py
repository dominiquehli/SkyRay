"""Small protocol checks without a GPU, a build or experimental inputs."""
from pathlib import Path
import tempfile
import unittest

from benchmark import batches, binding, schedule, series
from checks import check, ADAPTERS


class Protocol(unittest.TestCase):
    def test_schedule(self):
        for mode, counts in [('formal',(78,870,735,72,63)),('quick',(2,26,25,0,1))]:
            cells, inputs = schedule(dict(mode=mode))
            unsupported = sum(binding(c)[0]=='unsupported' for c in cells)
            audits = sum(int(c['audit']) for c in cells)
            self.assertEqual((len(inputs),len(cells),len(cells)-unsupported-audits,audits,unsupported),counts)
            ordered = list(batches(cells,16))
            self.assertEqual(sum(map(len, ordered)), len(cells))
            seen = {}
            for batch in ordered:
                self.assertLessEqual(len(batch),16)
                for c in batch:
                    self.assertEqual(c['warmups'],'0')
                    if len(batch)>1:
                        self.assertEqual((c['worker'],c['threads']), ('cpu','1'))
                    key = series(c)
                    self.assertGreater(int(c['n']),seen.get(key,0))
                    seen[key] = int(c['n'])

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
                   prune='single',nested=0,ordered=0,bundle=c['bundle'],projection_cap=c['cap'],
                   projection_count=c['effective_a'],time_build=1,time_query_first=2,time_total=3)
        check(c,row,1)
        for override in [dict(build_profile='diagnostic'),dict(time_total=1),dict(bytes_masks=0),
                         dict(count_tests=1),dict(rays_done=1),dict(bundle=1),dict(sample_seed=0)]:
            with self.assertRaises(ValueError):
                check(c,{**row,**override},1)

    def test_skycell(self):
        c = schedule(dict(mode='quick',algorithms=['SkyCell'],datasets=['UI03D02M']))[0][0]
        precision = ADAPTERS['SkyCell']['coordinate_type']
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
