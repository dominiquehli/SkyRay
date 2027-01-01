"""Separate 20M x 12D GPU comparison. All solver times are milliseconds.

From the repository root with Python 3.11 or newer, set
X=workloads/experiments/gpu_20m_12d.py and run one of these commands.

    python3 -B "$X"                           # Summarize the included CSV
    python3 -B "$X" --dry-run                 # Show the nine configurations
    python3 -B "$X" --run build/profiles-make/timing/native/bin results/gpu_20m_12d

Fresh collection requires the Make Timing binaries described in
workloads/docs/PROFILES.md. Use a new output directory and repeat the same
command to resume. The generator and independent oracle run outside timing.
All five rounds are retained, including the recorded fifth round during
which concurrent host CPU work was observed.
"""
from pathlib import Path
import sys

import benchmark
from checks import binding, need
from inputs import process
from plan import MEASUREMENTS, read
from reproduce import export, validated

FILENAME = 'SkyRay_RUNS_20M_12D.csv'
# Input SHA-256, independent ordered ID SHA-256 and number of IDs.
REFERENCES = {
    'CO': ('61f40e7248bda93f53c2b061012ba7d02dce200dc4aa1a62faa1363f58988b95',
           '2b41175ed7d78fcbeec019cee7cb661e5b5b2cf7429719b1b45cea75ea496671', 37302),
    'UI': ('9cb8d53343869d104f7cee4660c0db28771ecaa36ef1419a9db8be639348ff02',
           '0dc6a44cbdec6c421200a97728172e73fb3e517ea0ef9eb1ff98132a801029ca', 1537060),
    'AC': ('c90e3396ed0982d62445d8d4d6e14981c271734d5397749650370cd27e3313c3',
           '08cc4d280cc44feadb4defe17394fde42d2a07945b8cf4d785a006c46f9666db', 20000000),
}


def schedule():
    # Keep the existing 12D scaling roles, arguments and round-robin order.
    cells, data = benchmark.schedule(dict(mode='formal', roles=['main','SkyAlign','SkyAlign-Improved'],
                                          datasets=[dist+'12D08M' for dist in REFERENCES]))
    need(len(cells)==9 and len(data)==3, 'Unexpected GPU comparison matrix')
    for row in data:
        dist = row['dist']
        sha, answer, count = REFERENCES[dist]
        row.update(dataset=dist+'12D20M', file=dist+'12D20M.csv', n='20000000', seed='20260224',
                   input_sha256=sha, ref_sha256=answer, ref_n=str(count))
    for c in cells:
        tag = c['dist']+'12D20M'
        c.update(dataset=tag, n='20000000', cell=c['stage']+'__'+tag+'__'+c['role'])
        need(c['threads']=='1' and c['measured']=='5' and c['audit']==c['warmups']=='0'
             and c['deadline_s']=='600', 'Changed timing protocol')
    return cells, data


def collect(binaries, out, cells, data):
    inputs, answers = out/'synthetic', out/'ids'
    opts = dict(mode='supplement', timing_bin=binaries, tools_bin=binaries, data_dir=inputs,
                reference_dir=answers, serial_jobs=16, single_campaign=True, out=out)
    with benchmark.coordinator_lock():
        for row in data:
            process(row, inputs, answers, binaries, True)
        code = benchmark.run(opts, cells, data)
        need(code in (0,3), 'Collection failed')
        campaign, = (out/'supplement').iterdir()
        rows = read(campaign/'report'/'RUNS.csv')
        export(rows, registry(cells,data), out/FILENAME)
    return code


def registry(cells, data):
    inputs = {x['dataset']:x for x in data}
    return {c['cell']:('supplement',c,inputs[c['dataset']]) for c in cells}


def main(args):
    cells, data = schedule()
    if args==['--dry-run']:
        for c in cells:
            exe, flags = binding(c)
            print(c['dataset'], exe, *flags)
        return 0
    if len(args)==3 and args[0]=='--run':
        return collect(Path(args[1]).resolve(), Path(args[2]).resolve(), cells, data)
    if args:
        sys.exit(__doc__)
    from statistics import mean, stdev
    rows = validated(read(MEASUREMENTS/FILENAME), registry(cells,data))
    print('Dataset     Algorithm           Build (ms)   Query (ms)   Total (ms)   SD (ms)')
    for c in cells:
        rounds = [r for r in rows if r['cell']==c['cell']]
        if any(r['status']!='OK' for r in rounds):
            print(c['dataset'], c['algorithm'], rounds[-1]['status'])
            continue
        def values(field):
            return [float(r['cli_time_'+field]) for r in rounds]
        total = values('total')
        print(f"{c['dataset']:<11} {c['algorithm']:<18} {mean(values('build')):11.3f} "
              f"{mean(values('query_first')):12.3f} {mean(total):12.3f} {stdev(total):9.3f}")
    return 0


if __name__=='__main__':
    sys.exit(main(sys.argv[1:]))
