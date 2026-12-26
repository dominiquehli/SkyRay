"""Recompute the display table and vector panels from CSV alone."""
import csv
from pathlib import Path
import subprocess
import sys
import statistics
from collections import defaultdict
from plan import ROOT, read, write

base = Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
files = [base] if base.is_file() else list(base.rglob('RUNS.csv'))
if not files:
    raise SystemExit('No RUNS.csv under '+str(base))
for source in files:
    report = source.parent
    rows = read(source)
    cells = defaultdict(list)
    for row in rows:
        cells[row['cell']].append(row)
    table = []
    for key, records in cells.items():
        records.sort(key=lambda r:int(r['run']))
        if [r['run'] for r in records]!=['1','2','3']:
            continue
        if any(r['phase']!='measured' or r.get('cli_build_profile')!='timing' or r['status']!='OK' or r['ref_sha256']!=r['ids_sha256'] for r in records):
            continue
        if any(len({r[k] for r in records})!=1 for k in ('campaign','binary','input_sha256','ref_sha256')):
            raise ValueError('Mixed identities '+key)
        item = {k:records[0][k] for k in ('dataset','algorithm','role','threads')}
        for field in ('time_build','time_query_first','time_total'):
            values=[float(r['cli_'+field]) for r in records]
            item[field]=statistics.mean(values)
            item[field+'_sd']=statistics.stdev(values)
        table.append(item)
    if not table:
        continue
    write(report/'timings.csv',table)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for ds in sorted({x['dataset'] for x in table}):
        subset=[x for x in table if x['dataset']==ds and (x['role']=='main' or x['role']==x['algorithm'])]
        if not subset:
            continue
        fig,ax=plt.subplots(figsize=(7, max(2,0.32*len(subset)+1)))
        ax.barh([x['algorithm'] for x in subset],[x['time_total'] for x in subset],
                xerr=[x['time_total_sd'] for x in subset],color='#226788')
        ax.set(xlabel='Mean total time (ms), sample SD',title=ds)
        fig.tight_layout()
        fig.savefig(report/(ds+'.pdf'))
        plt.close(fig)
    if (report/'SUMMARY.csv').exists():
        subprocess.run([sys.executable,ROOT/'figures.py',report.parent],check=True)
