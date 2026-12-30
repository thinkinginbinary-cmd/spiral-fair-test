"""Adversarial cases for paired reports. No GPU or downloads required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import compare as c
from test_compare import RESULTS, fits, row

ARMS = ('baseline', 'candidate')


def sample(seeds=(1, 2, 3), plan=(1, 2, 3), launch='A'):
    test = dict(baseline={}, candidate={'input_use_tracks': True}, patch=None)
    return fits(*(row(arm, s, arcs=n) for s in seeds for arm, n in zip(ARMS, (200, 220))),
                test=test, planned=plan, batch=tuple(seeds), launch=launch, points='a' * 64)


def render(data, seeds=None):
    return c.report(c.pair(data, ARMS, seeds), ARMS)


class Fairness(unittest.TestCase):
    def test_missing_requested_seed(self):
        for plan in ((1, 2, 3), (1, 2, 3, 4)):
            text = render(sample(plan=plan), [1, 2, 3, 4])
            self.assertIn('Seeds left out: 4', text)
            self.assertIn('Verdict: not proven', text)

    def test_only_missing_seed(self):
        with self.assertRaises(c.Refused):
            render(sample(plan=(1, 2, 3, 4)), [4])

    def test_split_plan(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / 'plan.json'
            file.write_text('{"region":13400,"seeds":[1,2,3,4]}')
            plan = tuple(c.seed_plan(file, 13400, [1, 2, 3]))
            with self.assertRaises(c.Refused):
                c.seed_plan(file, 9900, [1])
            with self.assertRaises(c.Refused):
                c.seed_plan(file, 13400, [5])
            file.write_text('{"region":13400,"seeds":[1,1]}')
            with self.assertRaises(c.Refused):
                c.seed_plan(file, 13400, [1])
        first = sample(plan=plan)
        self.assertIn('Verdict: not proven', render(first))
        second = sample([4], plan, 'B')
        self.assertIn('Verdict: clear gain', render(first + second))
        with self.assertRaisesRegex(c.Refused, 'seed plans'):
            render(sample() + second)
        second[1].launch = 'C'
        with self.assertRaisesRegex(c.Refused, 'separate launches'):
            render(first + second)

    def test_cherry_picking_overlapping_reruns(self):
        data = sample([1, 2]) + sample([3], launch='B')
        for f in data:
            f.batch = (1, 2, 3)
        with self.assertRaisesRegex(c.Refused, 'separate launches'):
            render(data)

    def test_noise_is_never_a_method_gain(self):
        for explicit in (True, False):
            data = sample()
            for fit in data:
                fit.test = dict(baseline={}, candidate={}, patch=None, noise_check=explicit)
            self.assertIn('Verdict: noise check', render(data))
            self.assertNotIn('clear gain', render(data))
        with self.assertRaises(c.Refused):
            c.check_test({}, {'input_use_tracks': False}, '')

    def test_t_boundary_both_directions(self):
        diffs = [n * 100 / (3 * 13047) for n in (317, 317, 317, 898)]
        for sign in (-1, 1):
            self.assertEqual(c.verdict([sign * d for d in diffs])[0], 'not proven')
        self.assertEqual(c.verdict([317, 317, 317, 897])[0], 'clear gain')

    def test_historical_data_cannot_certify_gains(self):
        data = c.load([RESULTS / 'onesheet-region1.csv'])
        arms = ('none', 'all')
        text = c.report(c.pair(data, arms), arms)
        self.assertIn('Verdict: unverified', text)
        self.assertIn('+9.84 points', text)

    def test_csv_identity_and_integrity(self):
        data = sample()
        data[-1].points = 'b' * 64
        info = dict(test=data[0].test, setup='machine A', launch='A', batch=[1, 2, 3], planned_seeds=[1, 2, 3])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'counts.csv'
            c.export_counts(path.parent, info, 13400, data)
            original = path.read_text()
            with self.assertRaisesRegex(c.Refused, 'other collections'):
                render(c.load([path]))
            path.write_text(original.replace('220,', '219,'))
            with self.assertRaisesRegex(c.Refused, 'metadata changed'):
                c.load([path])
            path.write_text(original)
            meta = path.with_name('setups.json')
            edited = json.loads(meta.read_text())
            del edited[path.name]['evidence']
            meta.write_text(json.dumps(edited))
            with self.assertRaisesRegex(c.Refused, 'missing evidence'):
                c.load([path])

    def test_invalid_scores(self):
        with self.assertRaises(c.Refused):
            fits(row('baseline', 1) | {'macro_pct': 'NaN'})
