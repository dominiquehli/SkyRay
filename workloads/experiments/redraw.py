"""Render a single campaign or an explicitly validated final CSV."""
from collections import defaultdict
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

from checks import ADAPTERS, need
from plan import ROOT, ROUNDS, read, write


def aggregate(rows):
    groups = defaultdict(list)
    need(len({r['campaign'] for r in rows}) <= 1, 'Mixed campaigns')
    for row in rows:
        groups[row['cell']].append(row)
    table = []
    for key, records in groups.items():
        records.sort(key=lambda r:int(r['run']))
        if [r['run'] for r in records] != list(map(str,ROUNDS)):
            continue
        if any(r['phase']!='measured' or r.get('cli_build_profile')!='timing' or r['status']!='OK'
               or r['ref_sha256']!=r['ids_sha256'] for r in records):
            continue
        for field in ('binary','input_sha256','ref_sha256','dataset','algorithm','role','threads','argv','cli_variant'):
            need(len({r[field] for r in records})==1,'Mixed identities '+key)
        label = records[0]['algorithm']
        need(label=='SkyRay' or label in ADAPTERS, 'Unknown operator '+label)
        key_name = 'skyray' if label=='SkyRay' else ADAPTERS[label]['name']
        if label!='SkyRay':
            need(records[0]['role']==label and records[0]['cli_variant']==key_name, 'Wrong operator identity '+key)
        need(all(r['cli_algorithm']==key_name for r in records),'Wrong solver for '+key)
        item = {k:records[0][k] for k in ('dataset','algorithm','role','threads','kind')}
        for field in ('time_build','time_query_first','time_total'):
            values=[float(r['cli_'+field]) for r in records]
            need(all(math.isfinite(x) and x>=0 for x in values),'Invalid duration')
            item[field]=statistics.mean(values)
            item[field+'_sd']=statistics.stdev(values)
        table.append(item)
    return table


def draw(source):
    report = source.parent
    rows = read(source)
    table = aggregate(rows)
    previous = report/'timings.csv'
    if previous.is_file():
        for item in read(previous):
            if re.fullmatch('[a-zA-Z0-9_]+',item['dataset']):
                (report/(item['dataset']+'.pdf')).unlink(missing_ok=True)
    write(previous,table,['dataset','algorithm','role','threads','kind','time_build','time_build_sd',
                          'time_query_first','time_query_first_sd','time_total','time_total_sd'])
    summary = report/'SUMMARY.csv'
    if summary.exists():
        valid = {(x['dataset'],x['role']):x for x in read(summary) if x['status']=='OK'}
        need(set(valid)=={(x['dataset'],x['role']) for x in table},'Summary and runs disagree')
        for x in table:
            item = valid[x['dataset'],x['role']]
            need(item['campaign']==rows[0]['campaign'] and all(float(item[k])==v for k,v in x.items()
                 if k.startswith('time_')), 'Summary identity or statistic mismatch')
        subprocess.run([sys.executable,'-B',ROOT/'figures.py',report.parent],check=True)
    draw_inputs(table,report)


def draw_inputs(table,report):
    if not table:
        print('No complete timing cells in',report)
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for ds in sorted({x['dataset'] for x in table}):
        need(re.fullmatch('[a-zA-Z0-9_]+',ds),'Invalid dataset')
        subset=[x for x in table if x['dataset']==ds and (x['role']=='main' or x['role']==x['algorithm'])]
        if not subset:
            continue
        fig,ax=plt.subplots(figsize=(7,max(2,0.32*len(subset)+1)))
        ax.barh([x['algorithm'] for x in subset],[x['time_total'] for x in subset],
                xerr=[x['time_total_sd'] for x in subset],color='#226788')
        ax.set(xlabel='Mean Total Time (ms), sample SD',title=ds+' ('+subset[0]['kind']+')')
        fig.tight_layout()
        fig.savefig(report/(ds+'.pdf'))
        plt.close(fig)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--final':
        from results import final_tables
        destination=Path(sys.argv[3])
        summary=final_tables(Path(sys.argv[2]),destination)
        subprocess.run([sys.executable,'-B',ROOT/'figures.py',destination],check=True)
        draw_inputs([r for r in summary if r['status']=='OK'],destination/'report')
        sys.exit(0)
    base = Path(sys.argv[1]) if len(sys.argv)>1 else Path('results')
    files = [base] if base.is_file() else list(base.rglob('RUNS.csv'))
    if len(files)!=1:
        sys.exit('Specify one campaign folder or its RUNS.csv')
    draw(files[0])
