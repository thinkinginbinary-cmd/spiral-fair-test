"""One base fit and three continuations. Use a dedicated GPU workspace."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
import os, subprocess as sp, json
R = Path(os.environ.get('FIT_ROOT', 'hybrid3174')).resolve()
R.mkdir(parents=True, exist_ok=True)
if any(R.iterdir()):
    raise FileExistsError('Select a fresh FIT_ROOT to preserve previous results')
os.chdir(R)
MODE = os.environ.get('EXPERIMENT','late')
if MODE not in ('late','early1','early2'):
    raise ValueError('EXPERIMENT must be late, early1 or early2')
Z = 9900 if MODE == 'early1' else 13400
(R/'window.txt').write_text(str(Z))
sp.run(['nvidia-smi'], check=True)
import concurrent.futures as cf, time
pool = cf.ThreadPoolExecutor(4)

def task(name, cmd):
    with open(name + '.log', 'w') as f:
        sp.run(['bash', '-ec', cmd], stdout=f, stderr=sp.STDOUT, check=True)

def shell(cmd):
    sp.run(['bash', '-ec', cmd], check=True)
shell('curl -fsSL https://raw.githubusercontent.com/praysimanjuntak/windcon/f8f20418da602dd1c4a83c181fef6c6ebc5c5018/experiments/spiral_fit/fetch_dataset.py -o fetch.py')
setup = pool.submit(task, 'setup', 'if [ ! -d villa ]; then git clone --filter=blob:none --no-checkout --depth 1 https://github.com/ScrollPrize/villa.git; fi\ncd villa\ngit fetch --depth 1 --filter=blob:none origin 5a4388f08cc547e6a1a037f949173e731a3e7aa2\ngit checkout FETCH_HEAD -- spiral-fitting vesuvius/src/vc3d_fiber_format\ntest -e ../vesuvius || ln -s villa/vesuvius ../vesuvius\ncd spiral-fitting\nuv sync --frozen --no-dev\n.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0));import fit_spiral"')
Path('fast.py').write_text("import fetch,threading,requests\nfrom requests.adapters import HTTPAdapter\nfrom urllib3.util.retry import Retry\nlocal=threading.local()\ndef http(url):\n if not hasattr(local,'s'):\n  local.s=requests.Session()\n  local.s.mount('https://',HTTPAdapter(max_retries=Retry(total=5,backoff_factor=1,status_forcelist=[429,500,502,503,504])))\n r=local.s.get(url,timeout=90)\n if r.status_code==404:return None\n r.raise_for_status()\n return r.content\nfetch.http=http\nfetch.main()\n")
tasks = {'setup': setup}
for name, workers, parts in [('patches', 24, 'patches'), ('tracks', 6, 'tracks'), ('base', 6, 'small normals')]:
    script = 'fast' if name == 'patches' else 'fetch'
    tasks[name] = pool.submit(task, name, f'python -u {script}.py --out data --workers {workers} --z-begin {Z} --z-end {Z + 1000} --parts {parts}')

def check():
    for k, v in tasks.items():
        print(k, v.exception() or 'OK' if v.done() else 'running', Path(k + '.log').read_text()[-93:])
print('Started', time.ctime())
for f in tasks.values():
    f.result()
import shutil
shutil.copy2(HERE / 'fit.py', R / 'adaptive.py')
shutil.copy2(HERE / 'provenance.py', R / 'provenance.py')
shutil.copytree(R / 'villa/spiral-fitting', R / 'adaptive-fit', ignore=shutil.ignore_patterns('.venv', '__pycache__', '.git'))
PATCH = os.environ.get('PATCH', str(HERE / 'adaptive.patch'))  # compare.py may pass another patch, or none
if PATCH:
    sp.run(['patch', '-p2', '-i', PATCH], cwd=R / 'adaptive-fit', check=True)
if MODE=='late':
    runs = [('none',30000,1), ('adaptive',35000,1), ('all',35000,1), ('none',35000,1)]
else:
    default = '1,2,3' if MODE=='early1' else '1'
    seeds = [int(i) for i in os.environ.get('SEEDS',default).split(',')]
    steps = int(os.environ.get('STEPS','30000'))  # shorter only for compare.py --smoke-test
    runs = [(arm,steps,i) for i in seeds for arm in os.environ.get('ARMS','none,all,adaptive').split(',')]
for arm, steps, seed in runs:
    os.environ['FIT_SEED'] = str(seed)
    label = f'{arm}-{steps}-{seed}'
    job = pool.submit(task, label, f'python -u adaptive.py {steps} {arm}')
    while not job.done():
        cf.wait([job], timeout=240)
        for name in ('fit.log', 'eval_pcls/fit.log'):
            p = Path(label) / name
            if p.exists():
                print(time.ctime(), label, p.read_text()[-186:], flush=True)
    print(Path(label + '.log').read_text()[-700:], flush=True)
    print([l for l in (Path(label) / 'fit.log').read_text().splitlines() if 'resuming from' in l])
    job.result()
