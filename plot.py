"""Plot the late-track benchmark and the verdict picture in the README."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent / 'results'
ink, teal, grey = '#142e41','#00776b','#64778b'
plt.rcParams.update({'font.size':11,'text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':grey,'ytick.color':ink,'axes.spines.top':False,
                     'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
if (root/'late.csv').exists():
    data=list(csv.DictReader((root/'late.csv').open()))
    fig,ax=plt.subplots(figsize=(11,5.8))
    fig.subplots_adjust(left=.23,right=.94,bottom=.24,top=.75)
    fig.text(.05,.89,'What changed in the final 5,000 steps?',fontsize=20,weight='bold')
    fig.text(.05,.81,'PHercParis4    /    Region 2    /    Seed 1    /    Shared 30,000-step checkpoint',color=grey)
    for y,row in enumerate(data[::-1]):
        value=float(row['macro_pct'])
        ax.barh(y,value,height=.51,color=[teal,ink,grey,'#b2bfc8'][y])
        ax.text(value+1,y,f'{value:.2f}%',va='center',weight='bold')
    ax.set_xlim(0,100)
    ax.set_yticks(range(4),['Adaptive late','Uniform late','No tracks · 35k','Starting fit · 30k'])
    ax.set_xlabel('Held-out score (%)')
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e2eaed')
    ax.tick_params(length=0,pad=8)
    fig.text(.05,.055,'All three continuations use the same fitting data and evaluator. Only the track treatment changes.',color=grey)
    fig.savefig(root/'late.png',dpi=160)

# The picture at the top of the README: every number is recomputed from results/ by compare.py.
import compare

green, amber, red = '#00776b', '#a86400', '#b3372f'
tests = [
    ('Keep every track, against no tracks', "onesheet's runs, 3 seeds", ['onesheet-region1.csv'], ('none', 'all')),
    ('Keep every track, against dropping some', "onesheet's runs, 3 seeds", ['onesheet-region1.csv'], ('sixteen', 'all')),
    ('My patch, against every track', 'my runs, z 13400–14400, 2 seeds', ['region2-seed1.csv', 'region2-seed2.csv'], ('all', 'adaptive')),
    ('My patch, against published scores', 'another setup, 3 seeds', ['first-runs-region1.csv'], ('published', 'adaptive')),
]
fig, ax = plt.subplots(figsize=(12, 6))
fig.subplots_adjust(left=.36, right=.82, bottom=.2, top=.76)
fig.text(.035, .9, 'Did the change help, or was it luck?', fontsize=23, weight='bold')
fig.text(.035, .835, 'Four changes to the scroll-unrolling software, judged by compare.py', color=grey, fontsize=13)
ax.axvline(0, color=grey, lw=1.2)
for y, (name, note, files, arms) in zip(range(len(tests) - 1, -1, -1), tests):
    fits = compare.load([root / f for f in files])
    try:
        (key, group), = compare.pair(fits, arms).items()
        diffs = [c.score - b.score for b, c in group['pairs']]
        word = compare.verdict(diffs, group['left_out'], key[1])[0]
        low, high = compare.interval(diffs)
        color = {'clear gain': green, 'clear loss': red}.get(word, amber)
        ax.plot([low, high], [y, y], color=color, lw=9, alpha=.25, solid_capstyle='round')
        ax.scatter(diffs, [y + .13 * (i - (len(diffs) - 1) / 2) for i in range(len(diffs))], s=62, color=color, edgecolor='white', lw=1, zorder=3)
    except compare.Refused:
        word, color = 'refused', red
        ax.text(1, y, 'not a fair pair, so no result', va='center', color=grey, style='italic')
    ax.text(-.03, y + .13, name, transform=ax.get_yaxis_transform(), ha='right', va='center', weight='bold', fontsize=12)
    ax.text(-.03, y - .17, note, transform=ax.get_yaxis_transform(), ha='right', va='center', color=grey, fontsize=11)
    ax.text(1.03, y, word.upper(), transform=ax.get_yaxis_transform(), va='center', weight='bold', color=color, fontsize=13)
ax.set_xlim(-22, 25)
ax.set_ylim(-.5, len(tests) - .5)
ax.set_yticks([])
ax.set_xticks(range(-20, 21, 10), ['−20', '−10', '0', '+10', '+20'])
ax.set_xlabel('Change in held-out score (percentage points)', labelpad=8)
ax.grid(axis='x', color='#e2eaed')
ax.set_axisbelow(True)
ax.tick_params(length=0, pad=6)
fig.text(.035, .035, 'Dot: one seed. Bar: 95% range for the average. A clear gain needs 3 or more seeds and a bar fully right of zero.', color=grey)
fig.savefig(root / 'verdicts.png', dpi=130)
