"""Plot the late-track benchmark."""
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
