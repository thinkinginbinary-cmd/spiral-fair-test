"""Independently audit the held-out counts and require identical denominators."""
import csv
import json
from pathlib import Path
import sys

KEYS = ('/same_windings.json', '/fibers/', '/relative_windings.json')
ARMS = ('none-30000-1','none-35000-1','all-35000-1','adaptive-35000-1')


def measure(rows):
    counts = []
    for key in KEYS:
        group = [r for r in rows if key in r['source_file']]
        if not group:
            raise ValueError(f'No rows for {key}')
        for r in group:
            if not 0 <= r['satisfied_points'] <= r['total_points']:
                raise ValueError('Invalid count')
        counts.append((len(group), sum(r['satisfied_points'] for r in group),
                       sum(r['total_points'] for r in group)))
    if sum(c[0] for c in counts) != len(rows):
        raise ValueError('Unexpected or overlapping categories')
    return counts, sum(n/d for _, n, d in counts)/3


def report(root):
    late = (root/'all-35000-1').exists()
    arms = ARMS if late else sorted(p.parent.parent.name for p in root.glob('*-*-*/eval_pcls/satisfied_fitted.json'))
    arcs = (8,273) if int((root/'window.txt').read_text())==13400 else (35,1229)
    signature = None
    writer = csv.writer(sys.stdout)
    writer.writerow(['arm','arcs_ok','arcs_n','fibers_ok','fibers_n','wind_ok','wind_n','macro_pct'])
    for arm in arms:
        d = root / arm
        rows = json.loads((d/'eval_pcls/satisfied_fitted.json').read_text())['pcls']
        counts, score = measure(rows)
        current = [(k, n) for k, _, n in counts]
        if current[0] != arcs or (signature and current != signature):
            raise ValueError(f'Unexpected evaluation set {current}')
        signature = current
        if arm.rsplit('-', 2)[1] == '35000':
            log = (d/'fit.log').read_text()
            if 'none-30000-1/checkpoint_fitted.ckpt at iteration 30000' not in log:
                raise ValueError(f'Check resume path for {arm}')
        writer.writerow([arm,*[x for c in counts for x in c[1:]],score*100])


if __name__ == '__main__':
    report(Path(sys.argv[1]))
