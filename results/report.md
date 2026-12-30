# Fair test report

Baseline: `all`. Candidate: `adaptive`.

Rule: "Clear" needs at least 3 seeds and a 95% range (paired t) for the average difference that stays on one side of zero; everything else is "not proven".

Regions are judged one by one and never averaged together.

## z 9900-10900, 30,000 steps

**Verdict: not proven** (1 seed, the rule needs 3)

| Seed | Baseline score | Candidate score | Difference |
|---:|---:|---:|---:|
| 1 | 66.75% | 66.10% | -0.66 |

| Annotation type | Seed | Baseline | Candidate | Difference |
|---|---:|---:|---:|---:|
| Human arcs | 1 | 1,029 of 1,229 (83.73%) | 1,035 of 1,229 (84.21%) | +0.49 |
| Fibers | 1 | 5,618 of 13,628 (41.22%) | 5,612 of 13,628 (41.18%) | -0.04 |
| Winding annotations | 1 | 125 of 166 (75.30%) | 121 of 166 (72.89%) | -2.41 |

Held-out set: only the totals match. These saved counts do not say which annotations were used, so that part is taken on trust.

- Seed 1: region1-seed1.csv, setup: author's Colab, 30 December 2026, fits made together (region 1, seed 1)

## z 13400-14400, 30,000 steps

**Verdict: not proven** (2 seeds, the rule needs 3)

| Seed | Baseline score | Candidate score | Difference |
|---:|---:|---:|---:|
| 1 | 63.67% | 66.81% | +3.14 |
| 2 | 66.41% | 66.27% | -0.14 |

Average difference +1.50 points, 95% range -19.31 to +22.32.
The baseline alone moves 2.74 points between seeds.

| Annotation type | Seed | Baseline | Candidate | Difference |
|---|---:|---:|---:|---:|
| Human arcs | 1 | 206 of 273 (75.46%) | 227 of 273 (83.15%) | +7.69 |
| Human arcs | 2 | 224 of 273 (82.05%) | 222 of 273 (81.32%) | -0.73 |
| Fibers | 1 | 6,377 of 13,047 (48.88%) | 6,331 of 13,047 (48.52%) | -0.35 |
| Fibers | 2 | 6,409 of 13,047 (49.12%) | 6,361 of 13,047 (48.75%) | -0.37 |
| Winding annotations | 1 | 96 of 144 (66.67%) | 99 of 144 (68.75%) | +2.08 |
| Winding annotations | 2 | 98 of 144 (68.06%) | 99 of 144 (68.75%) | +0.69 |

Held-out set: only the totals match. These saved counts do not say which annotations were used, so that part is taken on trust.

- Seed 1: region2-seed1.csv, setup: author's Colab, 30 December 2026, fits made together (region 2, seed 1)
- Seed 2: region2-seed2.csv, setup: author's Colab, 30 December 2026, fits made together (region 2, seed 2)
