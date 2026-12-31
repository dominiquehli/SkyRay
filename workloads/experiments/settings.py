"""SkyRay parameters shared by the registry generator and process binding."""
SEED = 15485863
CUTOFF = 64
DIRECT_SAMPLE = 4096
GROUP_SAMPLE = 256
BUNDLE = 16
PROJECTIONS = 8
PARALLEL_THREADS = 24


def arguments(method, size, seed, bundle, cap, audit):
    args = ['--threads', '1', '--input-type', 'binary32', '--method', method]
    if size not in ('', None):
        args += ['--sample-size', str(size), '--seed', str(seed)]
    if method == 'adaptive':
        args += ['--cutoff', str(CUTOFF)]
    if method == 'sample-selective':
        args += ['--prune', 'single', '--bundle', str(bundle), '--projections', str(cap), '--refine']
    if audit:
        args.append('--check-tiles')
    return args
