# A fair test kit for Villa's spiral fitter

You change the fitter and the score goes up. Was it your change? I got this wrong twice.

- **Another setup misled me.** I compared my patched fits with published scores and won on all three seeds in one region. Then I ran the baseline myself. On seed 1 it scored 2.01 points higher than the published one, and my win was gone.
- **One seed misled me.** In another region my patch won by 3.14 points on seed 1. On seed 2 it lost by 0.14.

`compare.py` runs a baseline and a candidate on the same machine with the same seeds. It scores them on human annotations the fit never saw, then says **clear gain**, **clear loss** or **not proven**.

The practical decision was to leave adaptive weighting off. The second seed reversed the first seed’s result. Here are four comparisons from z 9900–10900 or z 13400–14400 of PHercParis4:

| Change tested | Seeds | Average difference | Verdict |
|---|---:|---:|---|
| Keep every track, against no tracks † | 3 | +9.84 | **unverified** |
| Keep every track, against dropping those within 16 voxels of a patch † | 3 | +11.22 | **unverified** |
| My patch, against published scores from another setup | 3 | – | **refused** |
| My patch, against every track kept (z 13400–14400) | 2 | +1.50 | **not proven** |

† [onesheet's](https://github.com/praysimanjuntak/onesheet) fits and finding, not mine. Both paired intervals are above zero in their [published counts](results/onesheet-region1.csv). The historical files lack launch records and held-out fingerprints, so the tool reports the differences as unverified.

## Use it

See a report from my saved results. No GPU, no installs:

```bash
python compare.py report results/region2-seed1.csv results/region2-seed2.csv --arms all adaptive
```

Recompute the two historical differences (use `sixteen` instead of `none` for the second):

```bash
python compare.py report results/onesheet-region1.csv --arms none all
```

Test your own change on a GPU:

```bash
python compare.py run --region 13400 --seeds 1,2,3 \
    --baseline configs/every-track.json --candidate configs/every-track-adaptive.json \
    --patch adaptive.patch --out my-test
```

The two JSON files hold fitter settings. The patch is optional and only the candidate gets it. Add `--smoke-test` for a quick trial (500 steps, scores mean nothing), or `--dry-run` to check the settings without a GPU.

**Decision rule.** A clear result requires complete run records, at least 30,000 steps, all planned seeds (at least three) and a paired 95% t interval strictly on one side of zero. This interval describes one comparison. Trying many changes and reporting only the best one can still produce a false positive.

**It refuses** different seeds, different held-out sets, and a baseline from another setup. My first "win" is refused:

```bash
python compare.py report results/first-runs-region1.csv --arms published adaptive
```

The paired interval alone would have suggested a gain.

## My results

My patch, `track_adaptive_weighting`, makes the fitter listen less to surface tracks whose points disagree. Here it is against every track kept, 30,000 steps:

| Region | Seed | Every track | With patch | Difference |
|---|---:|---:|---:|---:|
| z 9900–10900 | 1 | 66.75% | 66.10% | −0.66 |
| z 13400–14400 | 1 | 63.67% | 66.81% | +3.14 |
| z 13400–14400 | 2 | 66.41% | 66.27% | −0.14 |

**Verdict: not proven in both regions.** [Full report](results/report.md)

What failed:

- The patch is not a proven gain. Leave it off.
- In the second region the baseline alone moved 2.74 points between seeds.
- Fibers, the largest group, got slightly worse in all three pairs.
- With tracks added late, the patch scored 1.09 points below plain tracks (one seed).

## What ran on a GPU, and what did not

- `compare.py run` finished a [short test](results/smoke-test.md) on a Colab L4: 500 steps, one seed. It has not done a full 3-seed run yet.
- My full results came from `run.py`, before I added a few lines to it and to `fit.py`. Tests show the fit settings still match the [saved ones](results/run-configs).
- The patch for current Villa passes its unit tests, but has never run a full fit.

---

# Details

## How the test stays fair

- Both arms run in one launch, seed by seed: baseline, then candidate. Each fit saves the GPU, driver and code version it ran on. Pairs must match.
- The candidate cannot change the region, seed, steps or held-out inputs. Misspelled settings are refused before any GPU time.
- Both arms are scored by the same unpatched Villa code. So a patch may change how the fit learns, but not how the model maps points.
- Each completed fit records the held-out file hashes in a combined fingerprint. Scoring must load the expected checkpoint at the requested iteration. The folder reader checks the region, seed, training steps, configuration and scoring records.
- Keep `counts.csv` and `setups.json` together. The export includes the held-out fingerprint, collection signature, experiment settings, launch ID and seed plan. Editing the counts or metadata invalidates the checksum.
- Missing requested or planned seeds block a clear verdict. Selecting only absent seeds produces a refusal. Identical settings under `--noise-check` receive a separate noise report.
- Regions are judged one by one and never averaged.

One fit with scoring took about 55 to 80 minutes in my Colab runs, so three seeds take 6 to 8 hours. Three is the minimum, not a promise. In z 13400–14400 my two seeds were so far apart that small gains would need many more.

If a run stops early, `compare.py report my-test --seeds 1,2` still shows the finished pairs, as "not proven".

### Split a run across GPU sessions

Before starting, save `plan.json` with the full seed list and region. Publish it alongside the experiment so others can see what you intended to run.

```json
{"region": 13400, "seeds": [1, 2, 3, 4]}
```

```bash
for batch in 1,2 3,4; do
    python compare.py run --region 13400 --plan plan.json --seeds "$batch" \
        --baseline configs/every-track.json --candidate configs/every-track-adaptive.json \
        --patch adaptive.patch --out "run-$batch"
done
python compare.py report run-1,2/counts.csv run-3,4/counts.csv
```

Each launch records the whole plan. Both arms of a seed must come from the same launch. Separate launches must cover disjoint seed batches. Without `--plan`, the launch's own seeds form its plan. The tool cannot discover undisclosed experiments or authenticate deliberately fabricated files. Checksums detect ordinary edits and mismatches. Review patches separately for data leakage.

**Limits.** The kit knows two regions of one scroll and one Villa version, 5a4388f. A patch written for newer Villa must be ported to it first. For my own saved results, [setups.json](results/setups.json) is my word: those runs did not record the machine. New runs do.

## Scores against another setup

| Every track kept | Published | My setup | Difference |
|---|---:|---:|---:|
| z 9900–10900, seed 1 | 64.74% | 66.75% | +2.01 |
| z 13400–14400, seed 1 | 63.78% | 63.67% | −0.11 |

So the gap appeared in one region, not in both. I do not know its cause. Part of it may be plain run-to-run noise: even in the 500-step test, two runs with the same seed and the same job differed by 2 arc points. `compare.py run --noise-check` runs the same settings twice to measure that. I have not run it at full length.

My first patched runs beat the published scores by 0.86, 0.55 and 0.69 points in the first region and by 2.96 in the second. [Percentages](results/first-runs-other-baseline.csv), and the same runs as counts for [region 1](results/first-runs-region1.csv) and [region 2](results/first-runs-region2.csv). Do not read them as evidence.

## Where the +3.14 came from

| z 13400–14400, points on the right winding | Seed | Every track | With patch |
|---|---:|---:|---:|
| 8 human arcs | 1 | 206 of 273 | 227 of 273 |
| 8 human arcs | 2 | 224 of 273 | 222 of 273 |
| Fibers | 1 | 6,377 of 13,047 | 6,331 of 13,047 |
| Fibers | 2 | 6,409 of 13,047 | 6,361 of 13,047 |
| Winding annotations | 1 | 96 of 144 | 99 of 144 |
| Winding annotations | 2 | 98 of 144 | 99 of 144 |

Most of it is 21 points on 8 arcs. The three groups count equally in the score, so a few arc points weigh a lot.

## What the fits look like

![Fitted sheets at z 10343](results/view-10343.jpg)

![Fitted sheets at z 10604](results/view-10604.jpg)

*z 9900–10900, seed 1. Top: the scan sampled on one fitted sheet. Bottom: the same place in cross-section, with fitted sheets in cyan and a human arc the fit never saw in orange. "Every track kept" and "Adaptive" (the patch) look almost the same, like their scores. These are local crops and do not prove the absence of sheet jumps.*

## Tracks or no tracks?

In z 9900–10900, every track kept scored 66.75% and no tracks 57.55% (seed 1, same session). One seed, so even that gap is "not proven" here.

In z 13400–14400 the only no-track fit is from an earlier session: 74.10%, against 63.67% with every track. That is not a fair pair by the rules above. [onesheet](https://github.com/praysimanjuntak/onesheet/blob/main/docs/unwrapping.md#surface-tracks-in-a-spiral-fit) found the same pattern first: tracks help in one region and hurt in the other.

## When tracks come in late

![Matched continuation scores](results/late.png)

onesheet also proposed adding tracks only for the last 5,000 steps. I continued one no-track fit three ways in z 13400–14400: plain late tracks 78.29%, late tracks with the patch 77.20%, no tracks 75.90%. One seed. [Counts](results/late.csv), views at [z 13500](results/view-13500.jpg) and [z 14068](results/view-14068.jpg).

## How the patch works

The fitter samples a track with the tracks that cross it as one group, and pulls the whole group to one radius. If a track jumps to the next sheet, that pull bends the fit the wrong way.

For each group, take its radius loss `e` in units of one winding, without gradient:

    w = 0.25 + 0.75 / (1 + (e / 0.5)²)

Weights are divided by their mean and used in both track losses. They phase in between steps 5,000 and 10,000. A large `e` can also mean that the fit is wrong and the track is right. That is the risk of this method. I have not tested a lower fixed track weight.

- `adaptive.patch` is for [Villa 5a4388f](https://github.com/ScrollPrize/villa/tree/5a4388f08cc547e6a1a037f949173e731a3e7aa2/spiral-fitting), the version this kit uses.
- `adaptive-current-villa.patch` is for Villa main at 521da2e, 29 Dec 2026. Apply it with `git apply`; `compare.py` does not use it.

The late-track runs and my first runs used an earlier version of the patch, without the on/off setting. The formula is the same.

## Reproduce

You need Linux, an NVIDIA GPU, Python 3.11+, uv, git, patch, curl and 90 GB of free disk. I used Colab with 53 GB of memory. Data and code are downloaded; no account is needed.

```bash
python -m pip install -r requirements.txt
python -m unittest        # CPU only
python -m unittest test_stress  # 65,536 seed combinations and 10,200 near-cutoff checks

# My runs, as I made them
EXPERIMENT=early1 SEEDS=1 FIT_ROOT="$PWD/region1" python run.py
EXPERIMENT=early2 SEEDS=1 ARMS=all,adaptive FIT_ROOT="$PWD/region2" python run.py    # then SEEDS=2, new folder
FIT_ROOT="$PWD/hybrid3174" python run.py                                             # late tracks
python score.py region1
python export.py region1 && python render.py region1    # images, for run.py folders only
```

**Scoring.** The fit sees checked patches, normals, winding inference and the outer shell. Human arcs, fibers and winding annotations are held back. A score is the share of held-back points on the right winding, by Villa's own evaluator, averaged over the three kinds. It measures geometry, not readable text.

## Credits

- [onesheet](https://github.com/praysimanjuntak/onesheet) and [windcon](https://github.com/praysimanjuntak/windcon) by praysimanjuntak: the finding that every track should be kept ([issue 3174](https://github.com/ScrollPrize/villa/issues/3174)), the late-track idea, the test protocol, the published baselines and the data fetcher.
- [Villa](https://github.com/ScrollPrize/villa) and the [PHercParis4 data](https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/): Vesuvius Challenge. `configs/villa-defaults.json` lists the default settings of Villa 5a4388f.
- New here: `compare.py` and its tests, the weighting, the patches, the late-weighting test. AI assistants helped write the code, run the experiments and draft this page.
- MIT licence. The licences of [windcon](licenses/windcon.txt) and [Villa](licenses/villa.txt) are included.
