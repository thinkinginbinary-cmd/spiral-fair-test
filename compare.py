"""Fair test for a change to Villa's spiral fitter: same machine, same seeds, same held-out points.

New fits (needs a GPU; --dry-run checks everything else without one):
  python compare.py run --region 13400 --seeds 1,2,3 --baseline configs/every-track.json \
      --candidate configs/every-track-adaptive.json --patch adaptive.patch --out my-test

Report from finished folders or saved counts (no GPU, plain Python):
  python compare.py report my-test
  python compare.py report results/region2-seed1.csv results/region2-seed2.csv --arms all adaptive
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
import re
import statistics
import subprocess
import sys

import uuid

import score
from provenance import annotations, digest, receipt

HERE = Path(__file__).resolve().parent
KINDS = ('Human arcs', 'Fibers', 'Winding annotations')
COLUMNS = (('arcs_ok', 'arcs_n'), ('fibers_ok', 'fibers_n'), ('wind_ok', 'wind_n'))
ARC_POINTS = {9900: 1229, 13400: 273}
MIN_SEEDS = 3
STEPS, SMOKE_STEPS = 30000, 500
RULE = (f'A clear verdict requires complete run evidence, all planned seeds (at least {MIN_SEEDS}), '
        f'{STEPS:,} or more steps and a paired 95% interval excluding zero. '
        'Noise checks are reported separately.')
# Two-sided 95% points of Student's t for 1 to 29 degrees of freedom. The last one is used beyond that.
# Rounded upward to keep the test conservative near zero.
T95 = (
    12.706204737, 4.302652730, 3.182446306, 2.776445106, 2.570581836,
    2.446911852, 2.364624252, 2.306004136, 2.262157163, 2.228138852,
    2.200985161, 2.178812830, 2.160368657, 2.144786688, 2.131449546,
    2.119905300, 2.109815578, 2.100922041, 2.093024055, 2.085963448,
    2.079613845, 2.073873068, 2.068657611, 2.063898562, 2.059538553,
    2.055529439, 2.051830517, 2.048407142, 2.045229643,
)
# Settings that would change the test itself or show the fit the held-out annotations.
LOCKED = re.compile(r'z_begin|z_end|optimizer_random_seed|optimizer_num_training_steps|'
                    r'input_use_fiber.*|input_use_pcl_.*|pcl_.*')
# Scoring always runs unpatched code, so a patch must not change how a model maps points.
SCORING_FILES = ('transforms.py', 'flow_fields.py', 'gap_parameterization.py', 'satisfaction_metrics.py')


class Refused(Exception):
    """The comparison would not be fair, so there is no report."""


@dataclass
class Fit:
    region: int
    arm: str
    steps: int
    seed: int
    counts: list          # (points on the right winding, points) for each kind
    score: float
    setup: object         # anything that names the machine and code; compared for equality
    source: str
    test: object = None   # overrides and patch, when compare.py made the fit
    planned: tuple = ()   # every seed that was planned, when compare.py made the fit
    batch: tuple = ()      # seeds assigned to this launch, a subset of planned
    launch: str = None
    points: object = None  # each held-out collection with its size, when the folder is there


# ---------------------------------------------------------------- reading

def make_fit(row, region, setup, source, **extra):
    try:
        arm, steps, seed = re.fullmatch(r'(.+)-(\d+)-(\d+)', row['arm']).groups()
        counts = [(int(row[ok]), int(row[n])) for ok, n in COLUMNS]
        rows = [dict(source_file=k, satisfied_points=ok, total_points=n)
                for k, (ok, n) in zip(score.KEYS, counts)]
        value = score.measure(rows)[1] * 100
        saved = float(row['macro_pct'])
    except (KeyError, TypeError, AttributeError, ValueError, ZeroDivisionError) as e:
        raise Refused(f'{source}: needs the count columns that score.py writes ({e!r})')
    if not math.isfinite(saved) or abs(value - saved) > 1e-6:
        raise Refused(f'{source}: {row["arm"]} says {saved}, but its counts give {value}')
    if counts[0][1] != ARC_POINTS.get(region):
        raise Refused(f'{source}: {counts[0][1]} arc points do not belong to region {region}')
    return Fit(region, arm, int(steps), int(seed), counts, value, setup, source, **extra)


def read_csv(path):
    """Saved counts. setups.json beside the file says where each fit ran."""
    notes = path.parent / 'setups.json'
    meta = json.loads(notes.read_text()).get(path.name) if notes.exists() else None
    if not meta:
        raise Refused(f'{path.name}: nothing says which machine made these fits. Add it to {notes}')
    fits = []
    rows = list(csv.DictReader(path.read_text().splitlines()))
    if ('launch' in meta or 'checksum' in meta) and not meta.get('evidence'):
        raise Refused(f'{path}: missing evidence')
    if 'evidence' in meta:
        payload = {k: v for k, v in meta.items() if k != 'checksum'}
        if digest([payload, rows]) != meta.get('checksum'):
            raise Refused(f'{path}: exported counts or metadata changed')
    for row in rows:
        arm = (row.get('arm') or '').rsplit('-', 2)[0]
        setup = meta.get('setup') or meta.get('setup_by_arm', {}).get(arm)
        if not setup:
            raise Refused(f'{path.name}: no setup is given for {arm}')
        fit = make_fit(row, meta['z_begin'], setup, path.name, test=meta.get('test'),
                       planned=tuple(meta.get('planned_seeds', ())))
        if 'evidence' in meta:
            fit.points = meta['evidence'][row['arm']]
            fit.launch = meta['launch']
            fit.batch = tuple(meta['batch'])
        fits.append(fit)
    return fits


def read_folder(root):
    """Finished fits, counted by score.py."""
    out = io.StringIO()
    try:
        region = int((root / 'window.txt').read_text())
        with contextlib.redirect_stdout(out):
            score.report(root)
    except (OSError, ValueError) as e:
        raise Refused(f'{root}: {e}')
    fits = []
    inputs = None
    for row in csv.DictReader(io.StringIO(out.getvalue())):
        d = root / row['arm']
        if not (d / 'compare.json').exists():
            raise Refused(f'{d}: no compare.json, so nothing says which machine made this fit')
        info = json.loads((d / 'compare.json').read_text())
        config = json.loads((d / 'config.json').read_text())
        rows = json.loads((d / 'eval_pcls/satisfied_fitted.json').read_text())['pcls']
        points = sorted([Path(r['source_file']).name, str(r.get('id')), r['total_points']] for r in rows)
        fit = make_fit(row, region, info['setup'], root.name, test=info['test'],
                       planned=tuple(info['planned_seeds']), points=points)
        if config['optimizer_random_seed'] != fit.seed or config['z_begin'] != region:
            raise Refused(f'{d}: config.json has another seed or region than the folder name')
        if config.get('optimizer_num_training_steps') != fit.steps or config.get('z_end') != region + 1000:
            raise Refused(f'{d}: training steps or region end disagree with the report')
        if 'launch' in info:
            if not info['launch']:
                raise Refused(f'{d}: missing launch ID')
            if inputs is None:
                inputs = annotations(root)
            evaluation = json.loads((d / 'eval_pcls/compare.json').read_text())
            if evaluation.get('setup') != info['setup']:
                raise Refused(f'{d}: scoring metadata records another setup')
            if json.loads((d / 'completed.json').read_text()) != receipt(d, inputs):
                raise Refused(f'{d}: training, scoring or annotation evidence changed')
            if evaluation != info:
                raise Refused(f'{d}: scoring metadata differs from training')
            fit.points = digest([inputs, points])
            fit.launch = info['launch']
            fit.batch = tuple(info['batch'])
        fits.append(fit)
    return fits


def load(paths):
    fits = []
    for path in map(Path, paths):
        if not path.exists():
            raise Refused(f'{path} does not exist')
        try:
            fits += read_folder(path) if path.is_dir() else read_csv(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError) as e:
            raise Refused(f'{path}: incomplete or invalid evidence ({e})') from e
    return fits


# --------------------------------------------------------------- checking

def pair(fits, arms, seeds=None):
    """{(region, steps): {'pairs': [(baseline, candidate)], 'left_out': seeds}}, or Refused."""
    if arms[0] == arms[1]:
        raise Refused('baseline and candidate are the same arm')
    groups = {}
    for f in fits:
        if f.arm in arms:
            side = groups.setdefault((f.region, f.steps), ({}, {}))[arms.index(f.arm)]
            if f.seed in side:
                raise Refused(f'{f.arm} seed {f.seed} appears twice for region {f.region}')
            side[f.seed] = f
    if not groups:
        raise Refused(f'no fits called {arms[0]} or {arms[1]}')
    result = {}
    for key, sides in sorted(groups.items()):
        everyone = [f for side in sides for f in side.values()]
        seen = set(sides[0]) | set(sides[1]) | {s for f in everyone for s in f.planned}
        use = seen & set(seeds) if seeds else set(sides[0]) | set(sides[1])
        base, cand = (sorted(use & set(side)) for side in sides)
        if base != cand or not base:
            raise Refused(f'different seeds in region {key[0]}, {key[1]} steps: '
                          f'{arms[0]} has {base}, {arms[1]} has {cand}')
        chosen = [f for f in everyone if f.seed in use]
        for name, value in (('held-out set', lambda f: [n for _, n in f.counts]),
                            ('settings or patch', lambda f: f.test)):
            if any(value(f) != value(chosen[0]) for f in chosen):
                raise Refused(f'different {name} within region {key[0]}')
        if any(f.launch for f in everyone):
            plan = everyone[0].planned
            owners = {}
            for f in everyone:
                if (not f.launch or not f.points or not f.test or f.planned != plan or
                        f.seed not in f.batch or not set(f.batch) <= set(plan)):
                    raise Refused('incomplete evidence or different seed plans; use a shared --plan')
                for seed in f.batch:
                    if owners.setdefault(seed, f.launch) != f.launch:
                        raise Refused(f'seed {seed} assigned to separate launches')
        listed = [f.points for f in chosen if f.points is not None]
        if any(p != listed[0] for p in listed):
            raise Refused(f'different held-out set within region {key[0]}: same totals, other collections')
        pairs = [(sides[0][s], sides[1][s]) for s in base]
        for b, c in pairs:
            if b.setup != c.setup:
                raise Refused(f'baseline from another setup, seed {b.seed}: '
                              f'{b.arm} ran on {b.setup}, {c.arm} on {c.setup}')
        result[key] = {'pairs': pairs, 'left_out': sorted((seen | set(seeds or ())) - set(base))}
    return result


# -------------------------------------------------------------- reporting

def interval(diffs):
    """95% range of the average difference, or None for one seed."""
    if len(diffs) < 2:
        return None
    half = T95[min(len(diffs) - 1, len(T95)) - 1] * statistics.stdev(diffs) / math.sqrt(len(diffs))
    mean = statistics.fmean(diffs)
    return mean - half, mean + half


def verdict(diffs, left_out=(), steps=STEPS):
    """(verdict, reason) under RULE. Leaving out a planned or finished seed can never be 'clear'."""
    if steps < STEPS:
        return 'not proven', 'smoke test: far too few steps, ignore the scores'
    if len(diffs) < MIN_SEEDS:
        return 'not proven', f'{len(diffs)} seed{"s" * (len(diffs) > 1)}, the rule needs {MIN_SEEDS}'
    if left_out:
        return 'not proven', 'some seeds were left out'
    low, high = interval(diffs)
    if low > 0:
        return 'clear gain', 'the 95% range is above zero'
    if high < 0:
        return 'clear loss', 'the 95% range is below zero'
    return 'not proven', 'the 95% range includes zero'


def pct(count):
    return 100 * count[0] / count[1]


def report(groups, arms):
    lines = ['# Fair test report', '', f'Baseline: `{arms[0]}`. Candidate: `{arms[1]}`.', '',
             f'Rule: {RULE}', '', 'Regions are judged one by one and never averaged together.']
    for (region, steps), group in groups.items():
        pairs = group['pairs']
        diffs = [c.score - b.score for b, c in pairs]
        word, why = verdict(diffs, group['left_out'], steps)
        first = pairs[0][0]
        test = first.test or {}
        if not isinstance(test, dict):
            raise Refused("invalid test metadata")
        noise = test.get('noise_check') or (test.get('baseline') == test.get('candidate')
                                             and not test.get('patch') and 'baseline' in test)
        if noise:
            if not first.launch:
                why = 'unverified historical data'
            elif word.startswith('clear'):
                why = 'systematic difference detected'
            else:
                why = f'no systematic difference established ({why})'
            word = 'noise check'
        elif not first.launch and word.startswith('clear'):
            word, why = 'unverified', 'historical counts lack complete run evidence'
        lines += ['', f'## z {region}-{region + 1000}, {steps:,} steps', '',
                  f'**Verdict: {word}** ({why})', '',
                  '| Seed | Baseline score | Candidate score | Difference |', '|---:|---:|---:|---:|']
        lines += [f'| {b.seed} | {b.score:.2f}% | {c.score:.2f}% | {d:+.2f} |'
                  for (b, c), d in zip(pairs, diffs)]
        if len(pairs) > 1:
            low, high = interval(diffs)
            base = [b.score for b, _ in pairs]
            lines += ['', f'Average difference {statistics.fmean(diffs):+.2f} points, '
                      f'95% range {low:+.2f} to {high:+.2f}.',
                      f'The baseline alone moves {max(base) - min(base):.2f} points between seeds.']
        if not first.launch:
            lines += ['', 'Historical data: setup and held-out identity are unverified.']
        else:
            lines += ['', f'Planned seeds: {list(first.planned)}. Held-out fingerprint: `{first.points}`.']
        lines += ['', '| Annotation type | Seed | Baseline | Candidate | Difference |', '|---|---:|---:|---:|---:|']
        for i, kind in enumerate(KINDS):
            for b, c in pairs:
                (bk, n), (ck, _) = b.counts[i], c.counts[i]
                lines.append(f'| {kind} | {b.seed} | {bk:,} of {n:,} ({pct(b.counts[i]):.2f}%) | '
                             f'{ck:,} of {n:,} ({pct(c.counts[i]):.2f}%) | {pct(c.counts[i]) - pct(b.counts[i]):+.2f} |')
        lines.append('')
        if group['left_out']:
            lines.append(f'Seeds left out: {", ".join(map(str, group["left_out"]))}.')
        for b, _ in pairs:
            setup = b.setup if isinstance(b.setup, str) else json.dumps(b.setup, sort_keys=True)
            lines.append(f'- Seed {b.seed}: {b.source}, setup: {setup}')
        if test:
            lines += ['', f'Test: `{json.dumps(test, sort_keys=True)}`']
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------ running fits

def overrides(text):
    """A JSON file, or JSON typed on the command line."""
    try:
        value = json.loads(text if text.lstrip().startswith('{') else Path(text).read_text())
    except (OSError, ValueError) as e:
        raise Refused(f'cannot read overrides from {text}: {e}')
    if not isinstance(value, dict):
        raise Refused(f'{text}: overrides must be a JSON object')
    return value


def same_type(value, default):
    if default is None or value is None:
        return True
    if isinstance(default, float):
        return type(value) in (int, float)
    return type(value) is type(default)


def check_test(base, cand, patch_text, noise_check=False):
    """Catch bad settings before any GPU time is spent."""
    known = json.loads((HERE / 'configs/villa-defaults.json').read_text())
    if known.pop('commit') not in (HERE / 'run.py').read_text():
        raise Refused('configs/villa-defaults.json is for another Villa commit than run.py')
    added = set(re.findall(r'^\+\s+self\.(\w+) = ', patch_text, re.M))
    files = re.findall(r'^(?:---|\+\+\+) (?!/dev/null)(?:[ab]/)?(\S+)', patch_text, re.M)
    if patch_text and not files:
        raise Refused('the patch changes no files')
    for name in files:
        if not name.startswith('spiral-fitting/'):
            raise Refused(f'the patch must be a git diff inside spiral-fitting/, not {name}')
        if Path(name).name in SCORING_FILES:
            raise Refused(f'the patch changes {name}, but scoring runs unpatched code')
    if any(key.startswith('model_') for key in added):
        raise Refused('the patch adds a model_ setting, but scoring runs unpatched code')
    for arm, config in (('baseline', base), ('candidate', cand)):
        for key, value in config.items():
            if LOCKED.fullmatch(key):
                raise Refused(f'{arm}: {key} would change the test itself')
            if key in added and arm == 'baseline':
                raise Refused(f'{key} comes from the patch, and the baseline runs without it')
            if key not in known and key not in added:
                raise Refused(f'{arm}: Villa has no setting called {key}')
            if key in known and not same_type(value, known[key]):
                raise Refused(f'{arm}: {key} should look like {known[key]!r}, not {value!r}')
    # compare.py starts both arms with tracks off, even if Villa defaults change.
    from fit import BASE
    defaults = known | BASE | {'input_use_tracks': False, 'input_use_verified_patches': True}
    same = (defaults | base) == (defaults | cand) and not patch_text
    if same and not noise_check:
        raise Refused('baseline and candidate are the same; use --noise-check if you mean it')
    if noise_check and (not same or base != cand):
        raise Refused('--noise-check needs the same settings twice and no patch')


def machine():
    """What must match inside a pair: the physical GPU, its driver and this kit's code."""
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,uuid', '--format=csv,noheader'],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise Refused(f'no NVIDIA GPU found: {e}')
    gpus = [[part.strip() for part in line.split(',')] for line in out.strip().splitlines()]
    code = b''.join((HERE / f).read_bytes() for f in ('run.py', 'fit.py', 'score.py', 'provenance.py', 'compare.py'))
    digest = lambda data: hashlib.sha256(data).hexdigest()[:12]
    return {'gpu': [g[0] for g in gpus], 'driver': gpus[0][1],
            'gpu_id': digest(''.join(g[2] for g in gpus).encode()), 'code': digest(code)}


def seed_plan(path, region, seeds):
    if not path:
        return sorted(seeds)
    try:
        plan = json.loads(Path(path).read_text())
        planned = plan['seeds']
        if (plan['region'] != region or not isinstance(planned, list) or
                any(type(n) is not int or n < 0 for n in planned) or
                len(set(planned)) != len(planned) or not set(seeds) <= set(planned)):
            raise ValueError('check region, unique seeds and requested subset')
        return sorted(planned)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f'invalid plan: {e}') from e


def export_counts(root, info, region, fits):
    # Serialize only the counts that passed the folder checks.
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['arm', *(key for columns in COLUMNS for key in columns), 'macro_pct'])
    for f in fits:
        writer.writerow([f'{f.arm}-{f.steps}-{f.seed}', *(x for pair in f.counts for x in pair), f.score])
    counts = out.getvalue()
    evidence = {f'{f.arm}-{f.steps}-{f.seed}': f.points for f in fits}
    meta = dict(info, z_begin=region, evidence=evidence)
    meta['checksum'] = digest([meta, list(csv.DictReader(io.StringIO(counts)))])
    (root / 'counts.csv').write_text(counts)
    (root / 'setups.json').write_text(json.dumps({'counts.csv': meta}, indent=1))


def run(args):
    seeds = args.seeds
    planned = seed_plan(args.plan, args.region, seeds)
    base, cand = overrides(args.baseline), overrides(args.candidate)
    patch = Path(args.patch).resolve() if args.patch else None
    if patch and not patch.is_file():
        raise Refused(f'{patch} does not exist')
    data = patch.read_bytes() if patch else b''
    check_test(base, cand, data.decode(), args.noise_check)
    test = {'noise_check': args.noise_check, 'baseline': base, 'candidate': cand,
            'patch': {'file': patch.name, 'sha256': hashlib.sha256(data).hexdigest()} if patch else None}
    print(f'{2 * len(seeds)} fits: seeds {seeds}, baseline then candidate for each, region {args.region}')
    print('Planned seeds:', planned)
    print(json.dumps(test, indent=1))
    if args.smoke_test:
        print(f'Smoke test: {SMOKE_STEPS} steps per fit. The scores mean nothing.')
    elif len(seeds) < MIN_SEEDS:
        print(f'Note: with {len(seeds)} seed(s) the verdict can only be "not proven".')
    if args.dry_run:
        print('Dry run: settings are fine, nothing was started.')
        return
    root = Path(args.out).resolve()
    info = {'setup': machine(), 'planned_seeds': planned, 'batch': seeds,
            'test': test, 'launch': uuid.uuid4().hex}
    env = dict(os.environ, FIT_ROOT=str(root), EXPERIMENT={9900: 'early1', 13400: 'early2'}[args.region],
               STEPS=str(SMOKE_STEPS if args.smoke_test else STEPS),
               SEEDS=','.join(map(str, seeds)), ARMS='baseline,candidate', PATCH=str(patch or ''),
               COMPARE_INFO=json.dumps(info), COMPARE_ARMS=json.dumps({
                   'baseline': {'config': base, 'patched': False},
                   'candidate': {'config': cand, 'patched': bool(patch)}}))
    subprocess.run([sys.executable, str(HERE / 'run.py')], env=env, check=True)
    fits = load([root])
    arms = ('baseline', 'candidate')
    text = report(pair(fits, arms), arms)
    export_counts(root, info, args.region, fits)
    (root / 'report.md').write_text(text)
    print(text)


def seed_list(text):
    seeds = [int(s) for s in text.split(',')]
    if any(n < 0 for n in seeds):
        raise argparse.ArgumentTypeError('negative seed')
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('a seed is listed twice')
    return seeds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('run', help='run both arms on this machine, then report')
    p.add_argument('--region', type=int, choices=sorted(ARC_POINTS), required=True, help='first z slice')
    p.add_argument('--seeds', type=seed_list, required=True, help='for example 1,2,3')
    p.add_argument('--plan', help='shared JSON region and seed list across launches')
    p.add_argument('--baseline', required=True, help='JSON file or text with config overrides')
    p.add_argument('--candidate', required=True, help='JSON file or text with config overrides')
    p.add_argument('--patch', help='git diff for the candidate only')
    p.add_argument('--out', default='fair-test', help='a new, empty folder')
    p.add_argument('--noise-check', action='store_true',
                   help='run the same settings twice, to see how far a score moves by itself')
    p.add_argument('--smoke-test', action='store_true',
                   help=f'{SMOKE_STEPS} steps only, to check that everything works on your GPU')
    p.add_argument('--dry-run', action='store_true', help='check the settings and stop')
    p = commands.add_parser('report', help='report on finished folders or saved counts, no GPU')
    p.add_argument('paths', nargs='+')
    p.add_argument('--arms', nargs=2, metavar=('BASELINE', 'CANDIDATE'), default=('baseline', 'candidate'))
    p.add_argument('--seeds', type=seed_list, help='select seeds; omitted or missing seeds prevent a clear verdict')
    p.add_argument('--out', help='also write the report to this file')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            run(args)
        else:
            text = report(pair(load(args.paths), tuple(args.arms), args.seeds), args.arms)
            if args.out:
                Path(args.out).write_text(text)
            print(text)
    except Refused as e:
        sys.exit(f'REFUSED: {e}')


if __name__ == '__main__':
    main()
