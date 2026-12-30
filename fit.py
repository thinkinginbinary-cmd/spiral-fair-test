"""Dataset split, Villa invocation and held-out scorer for PHercParis4."""
SCROLL_SPEC = {'schema_version': 1, 'name': 'PHercParis4', 'voxel_size_um': 9.6, 'spiral_outward_sense': 'CW', 'normal_zarr_group': '4', 'lasagna_scale': 4, 'base_shape_zyx': [18946, 8174, 8174]}
BASE = {'z_begin': 13400, 'z_end': 14400, 'optimizer_num_training_steps': 30000, 'input_use_tracks': False, 'input_use_fibers': False, 'input_use_fiber_directions': False, 'input_use_normals': True, 'input_use_gradient_magnitude': False, 'input_use_winding_inference': True, 'input_use_outer_shell': True}
import os, json, sys, subprocess, time
from pathlib import Path
R = Path.cwd()
S = R / 'villa/spiral-fitting'
D = R / 'data'
VERSION = '1'
WINDOW = int((R/'window.txt').read_text()) if (R/'window.txt').exists() else 13400
SLICES, NARCS, NPTS = {9900: ((10343,10604),35,1229),13400: ((13500,14068),8,273)}[WINDOW]
BASE.update(z_begin=WINDOW,z_end=WINDOW+1000)
# Set by compare.py only: {arm: {'config': overrides, 'patched': bool}}. Empty for every other run.
ARMS = json.loads(os.environ.get('COMPARE_ARMS', '{}'))

def load(path: Path) -> list[dict]:
    doc = json.loads(path.read_text())
    assert doc.get('vc_pointcollections_json_version') == VERSION, path
    return [doc['collections'][k] for k in sorted(doc['collections'], key=int)]

def flat_z(col: dict) -> int | None:
    """Rounded z if the collection is drawn within one slice and has no winding annotations."""
    pts = list(col.get('points', {}).values())
    if len(pts) < 2 or any((p.get('wind_a') is not None for p in pts)):
        return None
    zs = [p['p'][2] for p in pts]
    return round(zs[0]) if max(zs) - min(zs) <= 0.5 else None

def write(path: Path, cols: list[dict]) -> int:
    out, next_point = ({}, 0)
    for cid, col in enumerate(cols):
        items = sorted(col.get('points', {}).items(), key=lambda kv: int(kv[0]))
        points = {}
        for _, pt in items:
            points[str(next_point)] = pt
            next_point += 1
        out[str(cid)] = {k: v for k, v in col.items() if k != 'points'} | {'points': points}
    path.write_text(json.dumps({'vc_pointcollections_json_version': VERSION, 'collections': out}))
    return next_point

def roots():
    for name in ['train', 'eval']:
        path = R / name
        path.mkdir(exist_ok=True)
        (path / 'spiral-scroll.json').write_text(json.dumps(SCROLL_SPEC))
        for key in ['umbilicus.json', 'verified_patches', 'outer_shell', 'lasagna_inputs', 'winding_inference'] + (['relative_windings.json', 'fibers'] if name == 'eval' else ['tracks']):
            dst = path / key
            if not dst.is_symlink():
                dst.symlink_to(D / ('eval_fibers' if key == 'fibers' else key))
    arcs = [a for a in load(D / 'same_windings.json') if flat_z(a) in SLICES]
    print('Test arcs', len(arcs), write(R / 'eval/same_windings.json', arcs))
    assert len(arcs) == NARCS and sum((len(a['points']) for a in arcs)) == NPTS

def run(arm, steps, seed=1, score=False):
    out = R / f'{arm}-{steps}-{seed}'
    path = out / 'eval_pcls' if score else out
    path.mkdir(exist_ok=True, parents=True)
    cfg = BASE | dict(optimizer_random_seed=seed, optimizer_num_training_steps=steps, input_use_pcl_absolute=False, input_use_pcl_drawn_control_points=False, input_use_pcl_relative=score, input_use_pcl_same_winding=score, input_use_fibers=score, input_use_verified_patches=not score, input_use_tracks=not score and arm != 'none')
    own = ARMS.get(arm)
    if own:
        # Scoring gets the same settings for both arms, plus the model shape its checkpoint needs.
        cfg['input_use_tracks'] = False
        cfg.update({k: v for k, v in own['config'].items() if not score or k.startswith('model_')})
        (path / 'compare.json').write_text(os.environ['COMPARE_INFO'])
    elif not score:
        cfg['track_exclusion_radius'] = {'adaptive': 0.0, 'none': 16.0, 'all': 0.0, 'four': 4.0, 'sixteen': 16.0}[arm]
        if arm == 'adaptive':
            cfg['track_adaptive_weighting'] = True
    env = dict(os.environ, FIT_SPIRAL_RUN_DIR=str(path), FIT_SPIRAL_CONFIG_OVERRIDES=json.dumps(cfg), FIT_SPIRAL_SKIP_SAVE_MESH='1', WANDB_MODE='disabled', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2')
    env.pop('FIT_SPIRAL_RESUME_PATH', None)
    if score and own:
        from provenance import annotations, receipt
        inputs = annotations(R)
        if not (out / 'checkpoint_fitted.ckpt').stat().st_size:
            raise ValueError('empty checkpoint')
    if score:
        env['FIT_SPIRAL_RESUME_PATH'] = str(out / 'checkpoint_fitted.ckpt')
    elif steps == 35000:
        env['FIT_SPIRAL_RESUME_PATH'] = str(R / 'none-30000-1/checkpoint_fitted.ckpt')
    cwd = R / 'adaptive-fit' if (own['patched'] if own else arm == 'adaptive') and (not score) else S
    (path / 'config.json').write_text(json.dumps(cfg))
    print('Starting', path, time.ctime(), flush=True)
    with open(path / 'fit.log', 'w') as log:
        subprocess.run([S / '.venv/bin/python', 'fit_spiral.py', '--dataset', R / ('eval' if score else 'train')], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if score:
        rows = json.loads((path / 'satisfied_fitted.json').read_text())['pcls']
        scores = []
        for key in ['/same_windings.json', '/fibers/', '/relative_windings.json']:
            group = [r for r in rows if key in str(r['source_file'])]
            scores.append(sum((r['satisfied_points'] for r in group)) / sum((r['total_points'] for r in group)))
            print(key, len(group), scores[-1], sum((r['satisfied_points'] for r in group)), sum((r['total_points'] for r in group)))
        print('mean', sum(scores) / 3)
        if own:
            expected = f"resuming from {env['FIT_SPIRAL_RESUME_PATH']} at iteration {steps}"
            if expected not in (path / 'fit.log').read_text().splitlines():
                raise ValueError(f'scoring did not confirm checkpoint at iteration {steps}')
            if annotations(R) != inputs:
                raise ValueError('annotations changed during scoring')
            (out / 'completed.json').write_text(json.dumps(receipt(out, inputs)))


if __name__ == '__main__':
    roots()
    for arm in sys.argv[2:]:
        for score in [False, True]:
            run(arm, int(sys.argv[1]), seed=int(os.environ.get('FIT_SEED',1)), score=score)
