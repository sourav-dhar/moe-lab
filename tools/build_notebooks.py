"""Build notebooks/NN_*.ipynb from tools/cells/NN_*.md.

Cell markers (each on its own line):  %%md  |  %%code  |  %%setup   (the shared setup cell)
"""
import re
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
MARK = re.compile(r'^%%(md|code|setup)\s*$')

SETUP = r'''# --- setup: works on Modal, on Colab (clones the repo) and locally -------------------------
import os, sys, json, math
from pathlib import Path
if 'google.colab' in sys.modules and not Path('/content/era-v5-s14-moe').exists():
    !git clone -q https://github.com/sourav-dhar/era-v5-s14-moe /content/era-v5-s14-moe
    !pip -q install tiktoken datasets
    os.environ.setdefault('S14_PROFILE', 'colab')
    os.chdir('/content/era-v5-s14-moe/notebooks')
ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np, torch, matplotlib.pyplot as plt
from s14 import store, viz, theory, experiments as X
from s14.profiles import P
from s14.train import run, gpu_name, device
from s14.data import prepare, data_dir
viz.style()
GiB = 2**30
PROF = store.profile()
CUDA = torch.cuda.is_available()

def R(name, cfg=None):
    """A run's result: from the cache if it was trained already (on Modal, in parallel), otherwise trained now."""
    if cfg is None:
        pool = dict(X.all_runs())
        for b in ('up-copy', 'up-copy-switch', 'up-slice', 'up-partition', 'up-drop', 'up-shared'):
            pool.update(X.seed_runs(b))
        cfg = pool[name]
    if store.load(f'run_{name}') is None and not CUDA and PROF == 'full':
        raise RuntimeError(f'{name} is not trained yet: run it on a GPU (tools/modal_app.py) or use S14_PROFILE=quick')
    return store.cached(f'run_{name}', lambda: run(cfg))

def A(key):
    """An analysis result (s14/analysis.py), computed now if missing."""
    from s14 import analysis
    k = key.replace(':', '_')
    return store.cached(f'ana_{k}', lambda: analysis.run(key))

print(f'profile = {PROF} | device = {gpu_name(device())} | torch {torch.__version__}')
if CUDA or PROF != 'full':
    print('data   :', prepare(data_dir(), **P()['data']))
else:
    print('data   : not needed here; every result is read from results/', PROF)'''


def build(src: Path) -> Path:
    nb = nbf.v4.new_notebook()
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    nb.metadata['language_info'] = {'name': 'python'}
    nb.metadata['accelerator'] = 'GPU'
    kind, buf = None, []

    def flush():
        body = '\n'.join(buf).strip('\n')
        if kind == 'setup':
            nb.cells.append(nbf.v4.new_code_cell(SETUP))
        elif kind and body:
            nb.cells.append(nbf.v4.new_markdown_cell(body) if kind == 'md' else nbf.v4.new_code_cell(body))

    for line in src.read_text(encoding='utf-8').splitlines():
        m = MARK.match(line)
        if m:
            flush()
            kind, buf = m.group(1), []
        else:
            buf.append(line)
    flush()
    out = ROOT / 'notebooks' / (src.stem + '.ipynb')
    nbf.write(nb, out)
    return out


if __name__ == '__main__':
    for s in sorted((ROOT / 'tools' / 'cells').glob('*.md')):
        if len(sys.argv) == 1 or any(a in s.stem for a in sys.argv[1:]):
            print(build(s))
