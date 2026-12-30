"""Sample CT at exported coordinates and overlay fitted sheets on matched XY views."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import sys, time
import requests
import numpy as np
from export import SLICES, steps
from scipy.ndimage import map_coordinates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
       "PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/")
ARMS = ['none','all','adaptive']


def fetch(idx):
    path = cache/('_'.join(map(str,idx))+'.raw')
    if path.exists() and path.stat().st_size==128**3:
        return
    for attempt in range(5):
        try:
            r = requests.get(URL+'/'.join(map(str,idx)), timeout=40)
            r.raise_for_status()
            assert len(r.content)==128**3
            path.write_bytes(r.content)
            return
        except (AssertionError,requests.RequestException):
            if attempt==4:
                raise
            time.sleep(2**attempt)


def sample(grid):
    lo = np.floor(grid.min(axis=(0,1))-1).astype(int)//128
    hi = np.ceil(grid.max(axis=(0,1))+2).astype(int)//128+1
    assert np.prod(hi-lo)<600,(lo,hi)
    indices = list(product(*(range(a,b) for a,b in zip(lo,hi))))
    with ThreadPoolExecutor(12) as pool:
        list(pool.map(fetch,indices))
    vol = np.empty(tuple(128*(hi-lo)),dtype='u1')
    for idx in indices:
        part = np.fromfile(cache/('_'.join(map(str,idx))+'.raw'),dtype='u1')
        pos = 128*(np.array(idx)-lo)
        vol[tuple(slice(i,i+128) for i in pos)] = part.reshape(128,128,128)
    return map_coordinates(vol,np.moveaxis(grid-128*lo,2,0),order=1)


def panel(z):
    data = [np.load(root/(arm+'.npz')) for arm in ARMS]
    k = str(z)+'_'
    xy = data[0][k+'xy']
    ct = sample(xy)
    views = [sample(d[k+'surface']) for d in data]
    a,b = np.percentile(ct[ct>0],[0.5,99.8])
    print(z,'contrast',a,b,'surface means',[round(m.mean(),2) for m in views],flush=True)
    fig,axes=plt.subplots(2,3,figsize=(13,9.6),gridspec_kw={'height_ratios':[440,640]})
    fig.subplots_adjust(left=.035,right=.985,top=.865,bottom=.085,wspace=.04,hspace=.05)
    fig.text(.035,.951,f'PHercParis4   /   Sheet comparison near z = {z}',size=18,weight='bold',color='#142e41')
    fig.text(.035,.915,'Top   CT sampled on a fitted sheet     •     Bottom   Same XY crop with fitted contours in cyan and a human arc in orange',size=11,color='#445971')
    late = steps(root)==35000
    names = ['No tracks','Uniform late','Adaptive late'] if late else ['No tracks','Every track kept','Adaptive']
    for j,d in enumerate(data):
        assert np.allclose(xy,d[k+'xy'])
        ax=axes[0,j]
        ax.imshow(views[j],cmap='gray',vmin=a,vmax=b)
        ax.set_title(names[j],fontsize=13,weight='bold',color='#132d41')
        ax=axes[1,j]
        ax.imshow(ct,cmap='gray',vmin=a,vmax=b)
        phase=d[k+'phase']
        # Draw zero crossings at integer windings only. Periodic phase avoids branch-cut lines.
        p=np.ma.masked_where(np.cos(2*np.pi*phase)<0,np.sin(2*np.pi*phase))
        ax.contour(p,levels=[0],colors=['#31f3fc'],linewidths=.48,alpha=.74)
        arc=d[k+'arc'][:,1:]-xy[0,0,1:]
        ax.plot(arc[:,1],arc[:,0],color='#ff9930',lw=1.4)
        ax.set(xlim=(0,639),ylim=(639,0))
        ax.plot([22,126],[612,612],lw=2,color='white')
        ax.text(23,595,'1 mm',fontsize=9,color='white',bbox=dict(facecolor='black',alpha=.5,pad=1))
    for ax in axes.ravel():
        ax.axis('off')
    fig.text(.035,.035,f'Seed 1   /   {steps(root):,} steps   /   9.6 µm scan grid   /   Common intensity limits within each figure. Surface coordinates vary by fit.',color='#445971',size=10)
    fig.savefig(root/f'view-{z}.jpg',dpi=145,pil_kwargs={'quality':92})
    plt.close(fig)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    cache=root/'ct-cache'
    cache.mkdir(exist_ok=True)
    meta=requests.get(URL+'.zarray',timeout=30).json()
    assert meta['shape']==[18946,8174,8174] and meta['chunks']==[128]*3
    assert meta['compressor'] is None and meta['dtype']=='|u1'
    for z in map(int,SLICES[int((root/'window.txt').read_text())].split(',')):
        panel(z)

