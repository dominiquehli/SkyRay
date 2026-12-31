"""Reconstruct the six registered 11M projections from published source files."""
import gzip
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
import urllib.request
import zipfile

from checks import digest, need
from plan import REGISTRY, read

ROWS = 11_000_000
SEED = 15485863
SOURCES = {
    'fhvhv_tripdata_2024-01.parquet': (
        '9897de352aa52cea36b70348cc6721b8d4494327ce39c85f0dba83d86ecaa098',
        'https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2024-01.parquet'),
    'SHA256SUMS.txt': (
        '7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208',
        'https://physionet.org/files/eegmmidb/1.0.0/SHA256SUMS.txt'),
    'eegmmidb-1.0.0.zip': (
        '0ff5f7f38d1d14b8e485581ad4cf5b327e6494bc2ac7c7d7d4f7e9518a950cbe',
        'https://physionet.org/content/eegmmidb/get-zip/1.0.0/'),
    'HIGGS.csv.gz': (
        'ea302c18164d4e3d916a1e2e83a9a8d07069fa6ebc7771e4c0540d54e593b698',
        'https://archive.ics.uci.edu/ml/machine-learning-databases/00280/HIGGS.csv.gz',
        'https://mlphysics.ics.uci.edu/data/higgs/HIGGS.csv.gz'),
}


def source(directory, name, fetch=False):
    expected, *urls = SOURCES[name]
    path = directory / name
    if fetch and not path.exists():
        directory.mkdir(parents=True, exist_ok=True)
        for url in urls:
            try:
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    part = Path(tmp)/name
                    with urllib.request.urlopen(url, timeout=180) as src, part.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 4 << 20)
                    need(digest(part) == expected, 'Unexpected source hash')
                    part.rename(path)
                break
            except (OSError, ValueError) as exc:
                print(url, exc, file=sys.stderr)
    need(path.is_file() and digest(path) == expected, 'Missing or changed source ' + name)
    return path


def select(count):
    import numpy as np
    return np.sort(np.random.Generator(np.random.PCG64(SEED)).choice(count, ROWS, replace=False))


def nyc(data, out):
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    path = source(data, 'fhvhv_tripdata_2024-01.parquet')
    reader = pq.ParquetFile(path)
    cols = ['request_datetime','pickup_datetime','base_passenger_fare','trip_miles']

    def batches():
        for group in range(reader.num_row_groups):
            for batch in reader.read_row_group(group, columns=cols).to_batches(max_chunksize=131072):
                a = [batch.column(i) for i in range(4)]
                duration = pc.subtract(a[1], a[0])
                unit = duration.type.unit
                delta = duration.to_numpy(zero_copy_only=False).astype('timedelta64['+unit+']').astype(np.int64)
                fare, miles = [v.to_numpy(zero_copy_only=False) for v in a[2:]]
                scale = {'s':1, 'ms':1000, 'us':10**6, 'ns':10**9}[unit]
                points = np.column_stack((delta.astype(np.float64)/scale, fare, -miles)).astype(np.float32)
                valid = np.logical_and.reduce([~np.asarray(v.is_null()) for v in a])
                valid &= (delta >= 0) & (fare > 0) & (miles > 0) & np.isfinite(points).all(axis=1)
                yield points, np.flatnonzero(valid)

    count = sum(len(ix) for _,ix in batches())
    need(count == 19465763, 'NYC population changed')
    chosen = select(count)
    base = physical = 0
    with (out/'R_NYC_03D.csv').open('x') as table, (out/'R_NYC_ids.csv').open('x') as ids:
        for points,ix in batches():
            lo,hi = np.searchsorted(chosen, [base,base+len(ix)])
            picked = ix[chosen[lo:hi]-base]
            np.savetxt(table, points[picked], fmt='%.9g', delimiter=',')
            ids.writelines(f'{path.name},{physical+int(i)}\n' for i in picked)
            physical += len(points)
            base += len(ix)


def eeg(data, out):
    import numpy as np
    import pyedflib
    archive = source(data, 'eegmmidb-1.0.0.zip')
    manifest = source(data, 'SHA256SUMS.txt')
    expected = {p:h for h,p in (s.split() for s in manifest.read_text().splitlines() if s.endswith('.edf'))}
    cols = next(r['columns'].split(',') for r in read(REGISTRY/'external.csv') if r['dataset']=='R_EEG_24D')
    scale = {'uv':1.,'µv':1.,'μv':1.,'mv':1000.,'v':1000000.}

    def load(path):
        with pyedflib.EdfReader(str(path)) as reader:
            labels = [x.strip().rstrip('.').strip().upper() for x in reader.getSignalLabels()]
            need(all(labels.count(c)==1 for c in cols), 'Missing or ambiguous channel')
            axes = [labels.index(c) for c in cols]
            need(len({reader.getSampleFrequency(i) for i in axes}) == 1, 'Sample rates differ')
            channels = [reader.readSignal(i)*scale[reader.getPhysicalDimension(i).strip().lower()] for i in axes]
            points = np.abs(np.stack(channels, axis=1)).astype(np.float32)
            return points, np.flatnonzero(np.isfinite(points).all(axis=1))

    with tempfile.TemporaryDirectory(dir=out) as tmp, zipfile.ZipFile(archive) as z:
        names = sorted(n for n in z.namelist() if re.search(r'(?:^|/)S\d{3}/S\d{3}R\d{2}\.edf$', n))
        need(len(names)==len(expected)==1526,'Unexpected EEG file count')
        paths = []
        count = 0
        for name in names:
            key = '/'.join(Path(name).parts[-2:])
            path = Path(tmp)/Path(name).name
            with z.open(name) as a, path.open('xb') as b:
                shutil.copyfileobj(a,b)
            need(expected[key]==digest(path),'Recording changed ' + key)
            paths.append(path)
            count += len(load(path)[1])
        need(count == 27813376, 'EEG population changed')
        chosen = select(count)
        base = 0
        with (out/'R_EEG_03D.csv').open('x') as short, (out/'R_EEG_24D.csv').open('x') as full, \
             (out/'R_EEG_ids.csv').open('x') as ids:
            for path in paths:
                points,ix = load(path)
                lo,hi = np.searchsorted(chosen, [base,base+len(ix)])
                picked = ix[chosen[lo:hi]-base]
                np.savetxt(short,points[picked,:3],fmt='%.9g',delimiter=',')
                np.savetxt(full,points[picked],fmt='%.9g',delimiter=',')
                ids.writelines(f'{path.stem[:4]},{path.stem[4:]},{int(i)}\n' for i in picked)
                base += len(ix)


def higgs(data, out):
    path = source(data, 'HIGGS.csv.gz')
    selected = [i for i in range(1,29) if i not in (9,13,17,21)]
    with gzip.open(path, 'rb') as src, (out/'R_HIGGS_03D.csv').open('xb') as short, \
         (out/'R_HIGGS_24D.csv').open('xb') as middle, (out/'R_HIGGS_28D.csv').open('xb') as full:
        count = 0
        for line in src:
            parts = line.rstrip(b'\r\n').split(b',')
            need(len(parts)==29 and all(math.isfinite(float(x)) for x in parts), 'Invalid HIGGS row')
            short.write(b','.join(parts[26:29])+b'\n')
            middle.write(b','.join(parts[i] for i in selected)+b'\n')
            full.write(b','.join(parts[1:])+b'\n')
            count += 1
        need(count==ROWS, 'HIGGS population changed')


def main():
    if len(sys.argv)==3 and sys.argv[1]=='fetch':
        for name in SOURCES:
            source(Path(sys.argv[2]),name,True)
        return
    if len(sys.argv)!=4 or sys.argv[1] not in ('NYC','EEG','HIGGS'):
        sys.exit('projections.py fetch SOURCE_DIR | NYC|EEG|HIGGS SOURCE_DIR OUTPUT_DIR')
    family, data, out = sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3])
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        {'NYC':nyc,'EEG':eeg,'HIGGS':higgs}[family](data,folder)
        outputs = {}
        for row in read(REGISTRY/'external.csv'):
            if row['family']==family:
                outputs[row['file']] = row['input_sha256']
                if row['id_map_sha256']:
                    outputs[row['id_map']] = row['id_map_sha256']
        for name,h in outputs.items():
            need(digest(folder/name)==h, 'Reconstruction differs ' + name)
            if (out/name).exists():
                need(digest(out/name)==h, 'Refuse to replace an existing file ' + name)
        for name,h in outputs.items():
            if not (out/name).exists():
                (folder/name).rename(out/name)
            print(name,h)


if __name__=='__main__':
    main()
