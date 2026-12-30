"""Reconstruct fitted coordinates in the original scan frame, without training."""
import os
import subprocess
import sys
from pathlib import Path
import json

HOOK = r'''
        import numpy as np
        import torch
        from pathlib import Path
        import os
        import json
        root = Path(os.environ["VIEW_ROOT"])
        cols = json.loads((root/"eval/same_windings.json").read_text())["collections"]
        with torch.no_grad():
            tr = self.slice_to_spiral_transform
            dr = self.dr_per_winding.detach().reshape(())
            def apply(fn, x):
                return torch.cat([fn(q) for q in x.reshape(-1,3).split(16384)]).reshape(x.shape)
            def phase(y):
                return y[...,1:].norm(dim=-1)/dr - torch.atan2(y[...,1],y[...,2])/(2*np.pi)
            out = {}
            for z in map(int,os.environ['VIEW_SLICES'].split(',')):
                # Fixed location chosen by length, independently of model scores.
                arcs = [np.array([p["p"][::-1] for p in a["points"].values()]) for a in cols.values()]
                arc = max((a for a in arcs if round(a[0,0])==z),key=len)
                ref = torch.tensor(arc,dtype=torch.float32,device=self.device)
                mid = ref[len(ref)//2]
                q = apply(tr,ref)
                v = q[len(q)//2]
                angle = torch.atan2(v[1],v[2])
                w = phase(v).round()
                radius = (w+angle/(2*np.pi))*dr
                # Invert a rectangular crop of the same winding at the central arc point.
                u = torch.arange(-320,320,device=self.device)
                a = angle + u[None,:]/radius
                r = (w+a/(2*np.pi))*dr
                zz = v[0]+torch.arange(-220,220,device=self.device)[:,None]
                grid = torch.stack(torch.broadcast_tensors(zz,r*a.sin(),r*a.cos()),-1)
                xyz = apply(tr.inv,grid)
                assert torch.isfinite(xyz).all()
                xy = torch.arange(-320,320,device=self.device)
                xyg = torch.stack(torch.broadcast_tensors(torch.full_like(xy,float(z)),mid[1]+xy[:,None],mid[2]+xy[None,:]),-1).float()
                xyphase = phase(apply(tr,xyg))
                delta = torch.linalg.norm(xyz[220,320]-mid)
                print('Anchor',z,mid.tolist(),'dr',dr.item(),'distance',delta.item(),flush=True)
                out[str(z)+'_surface'] = xyz.cpu().numpy()
                out[str(z)+'_xy'] = xyg.cpu().numpy()
                out[str(z)+'_phase'] = xyphase.cpu().numpy()
                out[str(z)+'_arc'] = arc
                out[str(z)+'_w'] = w.item()
            np.savez(root/(os.environ['VIEW_ARM']+'.npz'),**out)
        return
'''

SLICES = {9900: '10343,10604', 13400: '13500,14068'}

def steps(root):
    """35000 for the late-track runs, 30000 for tracks from the start."""
    return 35000 if (root/'all-35000-1').exists() else 30000

def export(root, arm):
    fit = root / 'villa/spiral-fitting'
    path = root / f'{arm}-{steps(root)}-1'
    cfg = json.loads((path/'eval_pcls/config.json').read_text())
    src = (fit/'fit_spiral.py').read_text()
    marker = '        self.build_device_state()\n'
    assert src.count(marker) == 1
    entry = fit / 'inspect_surfaces.py'
    entry.write_text(src.replace(marker, marker + HOOK))
    env = dict(os.environ, VIEW_ROOT=str(root), VIEW_ARM=arm,
               VIEW_SLICES=SLICES[int((root/'window.txt').read_text())],
               FIT_SPIRAL_RUN_DIR=str(path/'views'),
               FIT_SPIRAL_CONFIG_OVERRIDES=json.dumps(cfg),
               FIT_SPIRAL_RESUME_PATH=str(path/'checkpoint_fitted.ckpt'),
               WANDB_MODE='disabled', OMP_NUM_THREADS='2')
    (path/'views').mkdir(exist_ok=True)
    with (path/'views/log').open('w') as log:
        subprocess.run([fit/'.venv/bin/python',entry,'--dataset',root/'eval'],
                       cwd=fit,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__ == '__main__':
    for arm in ('none','all','adaptive'):
        export(Path(sys.argv[1]).resolve(),arm)
        print('Exported',arm,flush=True)

