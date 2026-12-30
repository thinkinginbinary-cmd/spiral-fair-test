# Smoke test on a real GPU

31 December 2026, Colab L4. `compare.py run --region 13400 --seeds 1 --smoke-test` with every track kept against the patch.

**Verdict: not proven** (smoke test: far too few steps, ignore the scores)

| Seed 1, 500 steps | Baseline | Candidate |
|---|---:|---:|
| Human arcs | 123 of 273 | 125 of 273 |
| Fibers | 4,075 of 13,047 | 4,075 of 13,047 |
| Winding annotations | 42 of 144 | 42 of 144 |
| Score | 35.15% | 35.40% |

The patch does nothing before step 5,000, so both arms had the same job here. The 2 arc points between them are noise between two runs with the same seed.

Setup: NVIDIA L4, driver 580.82.07, code eb2956953a2d, patch sha256 66ef4bc1da7f.
