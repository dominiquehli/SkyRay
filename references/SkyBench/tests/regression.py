"""Check both ID streams of the Hybrid and PBSkyTree executables."""
from pathlib import Path
import subprocess
import sys
import tempfile


def verify(binary, points, expected, threads):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        data = root / 'points.csv'
        first = root / 'first.ids'
        repeat = root / 'repeat.ids'
        data.write_text(''.join(','.join(map(str, row)) + '\n' for row in points))
        result = subprocess.run([binary, data, '--input-type', 'binary32', '--threads', str(threads),
                                 '--output', first, '--warm-output', repeat],
                                text=True, stdout=subprocess.PIPE, check=True)
        fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        if int(fields['threads_solver']) != min(threads, len(points)):
            raise ValueError(f'Unexpected solver thread count for {binary}')
        answer = ''.join(f'{i}\n' for i in expected).encode()
        if first.read_bytes() != answer or repeat.read_bytes() != answer:
            raise ValueError(f'Incorrect original IDs for {binary} with {threads} threads')


def main(directory):
    # The all-ones partition must survive both sorted prefix compactions.
    points = [(4,74,8), (5,73,7), (6,72,6), (7,71,5), (75,4,4), (74,5,3),
              (73,6,2), (72,7,1), (2,2,200), (3,3,210), (1,1,222), (40,40,40)]
    for threads in (1, 8):
        verify(directory / 'hybrid-3', points, [*range(9), 10, 11], threads)
        verify(directory / 'hybrid-3', [(1, 1, 1)] * 2051, range(2051), threads)

    # The last row replaces a discarded row and must itself be partitioned.
    rows = [(0.1,0.28999999,0.44), (0.40000001,0.89999998,0.38999999),
            (0.89999998,0.38,0.40000001), (0.41,0.91000003,0.37), (0.31,0.31999999,0.33000001)]
    for width in (3, 16):
        binary = directory / f'pbskytree-{width}'
        extra = (0.28, 0.38999999, 0.38, 0.37, 0.31999999)
        lifted = [row + (v,) * (width - 3) for row, v in zip(rows, extra)]
        for threads in (1, 4, 8):
            verify(binary, lifted, [0, 4], threads)
        verify(binary, lifted + [(1,) * width] * 3, [0, 4], 8)
    print('Hybrid and PBSkyTree ID checks passed')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('Expected the directory containing the compiled executables')
    main(Path(sys.argv[1]).resolve())
