"""Exhaustive small seed sets and numerical checks against an independent reference."""
from itertools import product
import math
import random
import statistics
import unittest

import compare
from test_fairness import ARMS, render, sample


class Stress(unittest.TestCase):
    def test_all_four_seed_combinations(self):
        # Equal positive effects. A clear verdict requires a complete plan.
        sets = [{s for s in range(1, 5) if mask & (1 << (s - 1))} for mask in range(16)]
        for baseline, candidate, plan in product(sets, repeat=3):
            data = [f for f in sample(sorted(baseline | candidate), tuple(sorted(plan)))
                    if f.seed in (baseline if f.arm == ARMS[0] else candidate)]
            for requested in [None] + sets[1:]:
                expected = (baseline == candidate == plan and len(plan) >= 3 and
                            (requested is None or requested == plan))
                try:
                    text = render(data, sorted(requested) if requested else None)
                except compare.Refused:
                    self.assertFalse(expected, (baseline, candidate, plan, requested))
                else:
                    self.assertEqual('Verdict: clear gain' in text, expected,
                                     (baseline, candidate, plan, requested))

    def test_intervals_near_cutoff(self):
        try:
            from scipy.stats import t
        except ImportError:
            self.skipTest('needs scipy')
        rng = random.Random(99)
        for n in range(3, 54):
            critical = t.ppf(.975, n - 1)
            for i in range(200):
                xs = [rng.gauss(0, 1) for _ in range(n)]
                mu = statistics.mean(xs)
                margin = critical * statistics.stdev(xs) / math.sqrt(n)
                ys = [x - mu + (-1)**i * margin * (1 + rng.uniform(-1e-6, 1e-6)) for x in xs]
                word, _ = compare.verdict(ys)
                if word.startswith('clear'):
                    cutoff = critical * statistics.stdev(ys) / math.sqrt(n)
                    self.assertGreater(abs(statistics.mean(ys)), cutoff)
                    self.assertEqual(word, 'clear gain' if statistics.mean(ys) > 0 else 'clear loss')
