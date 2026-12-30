"""compare.py on the CPU: the refusals, the verdict rule, the real results, and one whole run with a stand-in Villa."""
import contextlib
import csv
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import compare
from compare import Refused, check_test, load, pair, verdict
import fit

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
TRACKS = {'input_use_tracks': True, 'track_exclusion_radius': 0.0}
ADAPTIVE = TRACKS | {'track_adaptive_weighting': True}
PATCH = (HERE / 'adaptive.patch').read_text()


def row(arm, seed, arcs=200, fibers=6400, wind=97, fibers_n=13047):
    macro = (arcs / 273 + fibers / fibers_n + wind / 144) / 3 * 100
    return dict(arm=f'{arm}-30000-{seed}', arcs_ok=arcs, arcs_n=273, fibers_ok=fibers, fibers_n=fibers_n,
                wind_ok=wind, wind_n=144, macro_pct=macro)


def fits(*rows, setup='machine A', **extra):
    return [compare.make_fit(r, 13400, setup, 'test', **extra) for r in rows]


class Refusals(unittest.TestCase):
    arms = ('baseline', 'candidate')

    def refused(self, text, data, **options):
        with self.assertRaisesRegex(Refused, text):
            pair(data, self.arms, **options)

    def test_different_seeds(self):
        self.refused('different seeds', fits(row('baseline', 1), row('baseline', 2), row('candidate', 1)))
        self.refused('different seeds', fits(row('baseline', 1), row('candidate', 2)))

    def test_different_held_out_sets(self):
        self.refused('different held-out set', fits(row('baseline', 1), row('candidate', 1, fibers_n=13000)))
        # Same totals, but other collections.
        self.refused('other collections', fits(row('baseline', 1), held_out='aa')
                     + fits(row('candidate', 1), held_out='bb'))

    def test_baseline_from_another_setup(self):
        self.refused('another setup', fits(row('baseline', 1)) + fits(row('candidate', 1), setup='machine B'))
        # Whole pairs may come from different machines.
        data = fits(row('baseline', 1), row('candidate', 1))
        data += fits(row('baseline', 2), row('candidate', 2), setup='machine B')
        self.assertEqual(len(pair(data, self.arms)[13400, 30000]['pairs']), 2)

    def test_different_settings_and_duplicates(self):
        self.refused('settings or patch', fits(row('baseline', 1), row('candidate', 1), test='x')
                     + fits(row('baseline', 2), row('candidate', 2), test='y'))
        self.refused('twice', fits(row('baseline', 1), row('baseline', 1), row('candidate', 1)))

    def test_bad_counts(self):
        for change in ({'arcs_ok': 201}, {'arcs_ok': 999}, {'arcs_n': 1229}, {'fibers_ok': None}, {'arm': 'x'}):
            with self.assertRaises(Refused):
                fits(row('baseline', 1) | change)

    def test_unknown_setup(self):
        with TemporaryDirectory() as tmp:
            shutil.copy(RESULTS / 'late.csv', tmp)
            with self.assertRaisesRegex(Refused, 'which machine'):
                load([Path(tmp) / 'late.csv'])

    def test_bad_settings_before_any_gpu_time(self):
        check_test(TRACKS, ADAPTIVE, PATCH)
        check_test({}, TRACKS, '')
        check_test(TRACKS, TRACKS, '', noise_check=True)
        with self.assertRaises(Refused):
            check_test(TRACKS, ADAPTIVE, PATCH, noise_check=True)
        diff = '--- a/{0}\n+++ b/{0}\n'
        for base, cand, text in (
                (TRACKS, TRACKS, ''),                                  # nothing to compare
                ({}, {'input_use_tracks': False}, ''),                 # the same, spelled out
                (ADAPTIVE, ADAPTIVE, PATCH),                           # baseline uses the patch
                (TRACKS, ADAPTIVE, ''),                                # setting without its patch
                (TRACKS, TRACKS | {'track_radius': 1}, ''),            # no such setting
                (TRACKS, TRACKS | {'loss_weight_track_dt': '5'}, ''),  # wrong type
                (TRACKS, TRACKS | {'optimizer_random_seed': 7}, ''),   # changes the test
                (TRACKS, TRACKS | {'input_use_fibers': True}, ''),     # sees held-out annotations
                (TRACKS, TRACKS | {'input_use_pcl_relative': True}, ''),
                (TRACKS, TRACKS, diff.format('spiral-fitting/transforms.py')),
                (TRACKS, TRACKS, diff.format('vesuvius/x.py')),
                (TRACKS, TRACKS, 'not a patch')):
            with self.subTest(cand=cand, text=text[:30]), self.assertRaises(Refused):
                check_test(base, cand, text)


class Rule(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(verdict([50.0])[0], 'not proven')
        self.assertEqual(verdict([5.0, 5.0])[0], 'not proven')
        self.assertEqual(verdict([5.0, 5.1, 4.9])[0], 'clear gain')
        self.assertEqual(verdict([-5.0, -5.1, -4.9])[0], 'clear loss')
        self.assertEqual(verdict([5.0, 0.1, 0.2])[0], 'not proven')
        self.assertEqual(verdict([0.0, 0.0, 0.0])[0], 'not proven')

    def test_left_out_seeds_are_never_clear(self):
        data = fits(*(row(a, s, arcs=n + s % 2) for s in (1, 2, 3, 4) for a, n in (('baseline', 200), ('candidate', 230))))
        def answer(data, **options):
            group = pair(data, Refusals.arms, **options)[13400, 30000]
            return verdict([c.score - b.score for b, c in group['pairs']], group['left_out'])[0], group['left_out']
        self.assertEqual(answer(data), ('clear gain', []))
        self.assertEqual(answer(data, seeds=[1, 2, 3]), ('not proven', [4]))
        for f in data:
            f.planned = (1, 2, 3, 4, 5)
        self.assertEqual(answer(data), ('not proven', [5]))

    def test_asking_for_a_missing_seed_does_not_hide_it(self):
        rows = [row(a, s, arcs=n + s % 2) for s in (1, 2, 3) for a, n in (('baseline', 200), ('candidate', 230))]
        for planned, seeds, missing in (((1, 2, 3, 4), None, [4]), ((1, 2, 3, 4), [1, 2, 3, 4], [4]),
                                        ((1, 2, 3, 4), [1, 2, 3], [4]), ((), [1, 2, 3, 9], [9]),
                                        ((1, 2, 3), [1, 2, 3], [])):
            with self.subTest(planned=planned, seeds=seeds):
                group = pair(fits(*rows, planned=planned), Refusals.arms, seeds)[13400, 30000]
                self.assertEqual(group['left_out'], missing)
                diffs = [c.score - b.score for b, c in group['pairs']]
                self.assertEqual(verdict(diffs, group['left_out'])[0], 'not proven' if missing else 'clear gain')

    def test_only_missing_seeds(self):
        data = fits(row('baseline', 1), row('candidate', 1), planned=(1, 2))
        with self.assertRaisesRegex(Refused, 'different seeds'):
            pair(data, Refusals.arms, [2])

    def test_noise_check_never_wins(self):
        same = {'baseline': TRACKS, 'candidate': TRACKS, 'patch': None}
        rows = [row(a, s, arcs=n + s % 2) for s in (1, 2, 3) for a, n in (('baseline', 200), ('candidate', 230))]
        text = compare.report(pair(fits(*rows, test=same), Refusals.arms), Refusals.arms)
        self.assertIn('**Verdict: noise check**', text)
        self.assertNotIn('**Verdict: clear', text)

    def test_table(self):
        try:
            from scipy.stats import t
        except ImportError:
            self.skipTest('needs scipy')
        for df, value in enumerate(compare.T95, 1):
            self.assertGreaterEqual(value, t.ppf(.975, df))
            self.assertLess(value - t.ppf(.975, df), 2e-6)
        # Found in review: a table with 3 decimals called this one clear.
        diffs = [100 * n / 13047 / 3 for n in (317, 317, 317, 898)]
        self.assertEqual(verdict(diffs)[0], 'not proven')

    def test_false_alarms(self):
        """With pure noise, about 1 verdict in 20 is 'clear'."""
        rng = random.Random(0)
        clear = sum(verdict([rng.gauss(0, 2) for _ in range(3)])[0] != 'not proven' for _ in range(20000))
        self.assertAlmostEqual(clear / 20000, .05, delta=.007)


class RealResults(unittest.TestCase):
    """The author's GPU results."""

    def differences(self, *names, arms=('all', 'adaptive')):
        groups = pair(load(RESULTS / n for n in names), arms)
        return {key[0]: [round(c.score - b.score, 2) for b, c in g['pairs']] for key, g in groups.items()}

    def test_saved_report_is_current(self):
        names = ('region1-seed1.csv', 'region2-seed1.csv', 'region2-seed2.csv')
        self.assertEqual(self.differences(*names), {9900: [-.66], 13400: [3.14, -.14]})
        groups = pair(load(RESULTS / n for n in names), ('all', 'adaptive'))
        self.assertEqual(compare.report(groups, ('all', 'adaptive')), (RESULTS / 'report.md').read_text())

    def test_real_gains_are_found(self):
        data = load([RESULTS / 'onesheet-region1.csv'])
        for arms, answer in ((('none', 'all'), 'clear gain'), (('sixteen', 'all'), 'clear gain'),
                             (('all', 'none'), 'clear loss'), (('none', 'sixteen'), 'not proven')):
            pairs = pair(data, arms)[9900, 30000]['pairs']
            self.assertEqual(verdict([c.score - b.score for b, c in pairs])[0], answer)
        # The same fits as the published side of the first runs.
        first = {f.seed: f.counts for f in load([RESULTS / 'first-runs-region1.csv']) if f.arm == 'published'}
        self.assertEqual(first, {f.seed: f.counts for f in data if f.arm == 'all'})

    def test_first_win_is_refused(self):
        arms = ('published', 'adaptive')
        data = load([RESULTS / 'first-runs-region1.csv'])
        with self.assertRaisesRegex(Refused, 'another setup'):
            pair(data, arms)
        # Without the setup check, the rule alone would have called it a clear gain.
        for f in data:
            f.setup = 'same'
        diffs = [c.score - b.score for b, c in pair(data, arms)[9900, 30000]['pairs']]
        self.assertEqual([round(d, 2) for d in diffs], [.86, .55, .69])
        self.assertEqual(verdict(diffs)[0], 'clear gain')

    def test_first_counts_match_the_saved_percentages(self):
        saved = {(int(r['z_begin']), r['method'], int(r['seed'])): r
                 for r in csv.DictReader((RESULTS / 'first-runs-other-baseline.csv').read_text().splitlines())}
        found = load([RESULTS / 'first-runs-region1.csv', RESULTS / 'first-runs-region2.csv'])
        self.assertEqual(len(found), len(saved))
        for f in found:
            r = saved[f.region, f.arm, f.seed]
            for count, key in zip(f.counts, ('arc_pct', 'fiber_pct', 'winding_pct')):
                self.assertAlmostEqual(compare.pct(count), float(r[key]), places=9)

    def test_new_path_makes_the_same_settings_as_the_real_runs(self):
        """fit.py must write the config.json of the finished GPU fits, by the old and the new way."""
        own = {'baseline': {'config': TRACKS, 'patched': False}, 'candidate': {'config': ADAPTIVE, 'patched': True}}
        same = {'all': 'baseline', 'adaptive': 'candidate'}
        files = sorted((RESULTS / 'run-configs').glob('*.json'))
        self.assertEqual(len(files), 7)
        for file in files:
            real = json.loads(file.read_text())
            _, arm, steps, seed = file.stem.split('-')
            window = {k: real[k] for k in ('z_begin', 'z_end')}
            for name in filter(None, (arm, same.get(arm))):
                with self.subTest(file=file.name, arm=name), TemporaryDirectory() as tmp, \
                        patch.object(fit, 'R', Path(tmp)), patch.object(fit, 'ARMS', own), \
                        patch.dict(fit.BASE, window), patch.dict(os.environ, COMPARE_INFO='{}'), \
                        patch.object(fit.subprocess, 'run') as invoke, contextlib.redirect_stdout(io.StringIO()):
                    fit.run(name, int(steps), int(seed))
                    self.assertEqual(json.loads((Path(tmp) / f'{name}-{steps}-{seed}/config.json').read_text()), real)
                    folder = Path(invoke.call_args.kwargs['cwd']).name
                    self.assertEqual(folder, 'adaptive-fit' if arm == 'adaptive' else 'spiral-fitting')


# A stand-in for everything run.py downloads. It "fits" in no time: the score depends on the seed and the arm.
FAKE_VILLA = {
    'torch.py': 'class cuda:\n    get_device_name = staticmethod(lambda i: "none")\n',
    'config.py': 'class Config:\n    def __init__(self):\n        self.track_dt_loss_margin = 0.025\n',
    'fit_spiral.py': '''
import json, os
from pathlib import Path
from config import Config
if __name__ == '__main__':
    cfg = json.loads(os.environ['FIT_SPIRAL_CONFIG_OVERRIDES'])
    if 'track_adaptive_weighting' in cfg and not hasattr(Config(), 'track_adaptive_weighting'):
        raise KeyError('unpatched code was given the setting of the patch')
    out, model = Path(os.environ['FIT_SPIRAL_RUN_DIR']), os.environ.get('FIT_SPIRAL_RESUME_PATH')
    if not model:
        assert not (cfg['input_use_fibers'] or cfg['input_use_pcl_relative'] or cfg['input_use_pcl_same_winding'])
        gain = 30 if cfg.get('track_adaptive_weighting') else 0
        (out/'checkpoint_fitted.ckpt').write_text(str(200 + gain + cfg['optimizer_random_seed']))
    else:
        assert cfg['input_use_fibers'] and not cfg['input_use_tracks']
        arcs = int(Path(model).read_text())
        rows = [('same_windings.json', arcs, 273), ('fibers/a.json', 50, 100), ('relative_windings.json', 90, 144)]
        rows = [dict(id=i, source_file='/x/eval/' + s, satisfied_points=k, total_points=n)
                for i, (s, k, n) in enumerate(rows)]
        # score.py expects 8 arcs.
        arc = rows.pop(0)
        rows += [arc | dict(id=10 + i, satisfied_points=arcs if i == 0 else 0, total_points=266 if i == 0 else 1)
                 for i in range(8)]
        (out/'satisfied_fitted.json').write_text(json.dumps({'pcls': rows}))
''',
}
FAKE_FETCH = '''
import json, sys
from pathlib import Path
def main():
    Path('data').mkdir(exist_ok=True)
    if 'normals' in sys.argv:
        arc = lambda n: {'points': {str(i): {'p': [i, 0, 13500.0]} for i in range(n)}}
        Path('data/same_windings.json').write_text(json.dumps({'vc_pointcollections_json_version': '1',
            'collections': {str(i): arc(35 if i == 0 else 34) for i in range(8)}}))
if __name__ == '__main__':
    main()
'''
FAKE_PATCH = '''diff --git a/spiral-fitting/config.py b/spiral-fitting/config.py
--- a/spiral-fitting/config.py
+++ b/spiral-fitting/config.py
@@ -1,3 +1,4 @@
 class Config:
     def __init__(self):
         self.track_dt_loss_margin = 0.025
+        self.track_adaptive_weighting = False
'''


@unittest.skipUnless(all(map(shutil.which, ('bash', 'patch'))), 'needs bash and patch')
class WholeRun(unittest.TestCase):
    """The real compare.py, run.py, fit.py and score.py. Only the GPU, the downloads and Villa are stand-ins."""

    def test_run_and_report(self):
        try:
            import requests  # noqa: F401  run.py's downloader needs it
        except ImportError:
            self.skipTest('needs requests')
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp).resolve()
            for name, text in FAKE_VILLA.items():
                (tmp / 'src').mkdir(exist_ok=True)
                (tmp / 'src' / name).write_text(text)
            (tmp / 'fetch.py').write_text(FAKE_FETCH)
            (tmp / 'small.patch').write_text(FAKE_PATCH)
            commands = {
                'nvidia-smi': 'echo "Fake GPU, 1.0, GPU-1234"',
                'curl': f'cp {tmp}/fetch.py fetch.py',
                'git': f'case $1 in clone) mkdir villa;; checkout) cp -r {tmp}/src spiral-fitting; mkdir vesuvius;; esac',
                'uv': f'mkdir -p .venv/bin; cp {tmp}/bin/python .venv/bin/python',
                'python': f'exec {sys.executable} "$@"',
            }
            (tmp / 'bin').mkdir()
            for name, text in commands.items():
                (tmp / 'bin' / name).write_text(f'#!/bin/bash\n{text}\n')
                (tmp / 'bin' / name).chmod(0o755)
            env = dict(os.environ, PATH=f'{tmp}/bin:{os.environ["PATH"]}')
            for name in ('EXPERIMENT', 'SEEDS', 'ARMS', 'PATCH', 'FIT_SEED', 'FIT_ROOT', 'STEPS'):
                env.pop(name, None)
            root = tmp / 'out'
            done = subprocess.run(
                [sys.executable, HERE / 'compare.py', 'run', '--region', '13400', '--seeds', '1,2,3',
                 '--baseline', json.dumps(TRACKS), '--candidate', json.dumps(ADAPTIVE),
                 '--patch', tmp / 'small.patch', '--out', root], cwd=tmp, env=env, capture_output=True, text=True)
            logs = '\n'.join(p.read_text() for p in root.glob('*.log'))
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr + logs)
            text = (root / 'report.md').read_text()
            self.assertIn('**Verdict: clear gain**', text)
            self.assertIn('| 201 of 273 (73.63%) | 231 of 273 (84.62%) | +10.99 |', text)
            # The folder and the saved counts give the same differences.
            for path in (root, root / 'counts.csv'):
                group = pair(load([path]), Refusals.arms)[13400, 30000]
                self.assertEqual([c.counts[0][0] - b.counts[0][0] for b, c in group['pairs']], [30, 30, 30])
            # A baseline swapped in from another machine is refused.
            file = root / 'baseline-30000-2/compare.json'
            saved = file.read_text()
            file.write_text(json.dumps(json.loads(saved) | {'setup': {'gpu_id': 'other'}}))
            with self.assertRaisesRegex(Refused, 'another setup'):
                pair(load([root]), Refusals.arms)
            file.write_text(saved)
            # So is a fit renamed to another seed.
            shutil.copytree(root / 'baseline-30000-1', root / 'baseline-30000-4')
            with self.assertRaisesRegex(Refused, 'another seed'):
                load([root])
            shutil.rmtree(root / 'baseline-30000-4')
            # So are counts whose held-out annotations differ, also after export to CSV.
            notes = root / 'setups.json'
            saved = notes.read_text()
            meta = json.loads(saved)
            meta['counts.csv']['held_out']['baseline-30000-2'] = 'other'
            notes.write_text(json.dumps(meta))
            with self.assertRaisesRegex(Refused, 'other collections'):
                pair(load([root / 'counts.csv']), Refusals.arms)
            notes.write_text(saved)
            # And a fit that trained for fewer steps than its folder says.
            file = root / 'baseline-30000-1/config.json'
            saved = file.read_text()
            file.write_text(json.dumps(json.loads(saved) | {'optimizer_num_training_steps': 500}))
            with self.assertRaisesRegex(Refused, 'number of steps'):
                load([root])
            file.write_text(saved)
            # An interrupted run is refused, and its finished pairs are never "clear".
            (root / 'candidate-30000-3/eval_pcls/satisfied_fitted.json').unlink()
            with self.assertRaisesRegex(Refused, 'different seeds'):
                pair(load([root]), Refusals.arms)
            self.assertEqual(pair(load([root]), Refusals.arms, [1, 2])[13400, 30000]['left_out'], [3])
            # A smoke test goes the same way with few steps, and can never be "clear".
            done = subprocess.run(
                [sys.executable, HERE / 'compare.py', 'run', '--region', '13400', '--seeds', '1,2,3', '--smoke-test',
                 '--baseline', json.dumps(TRACKS), '--candidate', json.dumps(ADAPTIVE),
                 '--patch', tmp / 'small.patch', '--out', tmp / 'smoke'], cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn('**Verdict: not proven** (smoke test', (tmp / 'smoke/report.md').read_text())
            self.assertTrue((tmp / 'smoke/candidate-500-3').is_dir())


if __name__ == '__main__':
    unittest.main()
