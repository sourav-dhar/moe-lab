"""EP placement + serving studies on saved checkpoints, one small GPU function (eval only, ~minutes).

    modal run tools/modal_studies.py --task ls                       # which checkpoints exist on the volume
    modal run tools/modal_studies.py --task all                      # every study on every checkpoint that exists
    modal run tools/modal_studies.py --task ep --names bal-bias-s1   # one study, chosen checkpoints
    modal volume get moe-lab-data studies results/studies_raw        # fetch (volume-side JSON)

Results land in /vol/studies/<study>_<name>.json.  Uses `modal run` only (nothing is deployed).
"""
import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MOELAB_GPU', 'L4')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'numpy', 'tiktoken')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces',
                                                     'docs', 'figures', 'papers', 'notebooks', 'references',
                                                     '**/__pycache__']))
app = modal.App('moe-lab-studies', image=image)
vol = modal.Volume.from_name('moe-lab-data')
ENV = {'MOELAB_DATA': '/vol/data/fwe', 'MOELAB_RESULTS': '/vol/results', 'MOELAB_CKPT': '/vol/ckpt', 'MOELAB_PROFILE': 'full',
       'PYTHONPATH': '/root/repo'}

# EP placement: E=64,k=8 unless noted
EP_MODELS = ['bal-none', 'bal-aux', 'bal-aux-g4', 'bal-bias', 'bal-bias-seq', 'bal-aux-1e-3', 'up-shared', 'moe-scratch',
             'bal-bias-s1', 'bal-bias-seq-s1', 'bal-aux-1e-3-s1']
K8_MODELS = ['bal-bias', 'bal-aux-1e-3', 'bal-bias-s1', 'bal-aux-1e-3-s1']


def _setup():
    os.environ.update(ENV)
    sys.path.insert(0, '/root/repo')


@app.function(timeout=300, volumes={'/vol': vol})
def ls():
    return sorted(p.stem for p in Path('/vol/ckpt/full').glob('*.pt'))


def _save(key, obj):
    os.makedirs('/vol/studies', exist_ok=True)
    Path(f'/vol/studies/{key}.json').write_text(json.dumps(obj))
    vol.commit()


@app.function(gpu=GPU, timeout=3600, volumes={'/vol': vol})
def study(kind: str, name: str):
    _setup()
    vol.reload()
    if kind == 'ep':
        from moelab import ep_study
        r = ep_study.run(name)
    else:
        from moelab import serving_study as ss
        r = {'k': ss.study_k, 'quant': ss.study_quant, 'flips': ss.study_flips}[kind](name)
    import torch
    r['gpu'] = torch.cuda.get_device_name(0)
    _save(f'{kind}_{name}', r)
    return kind, name


@app.local_entrypoint()
def main(task: str = 'ls', names: str = ''):
    avail = set(ls.remote())
    print('checkpoints on volume:', len(avail))
    kinds = {'ep': EP_MODELS, 'k': K8_MODELS, 'quant': K8_MODELS, 'flips': K8_MODELS}
    todo = []
    for kind, default in kinds.items():
        if task in (kind, 'all'):
            for n in ([x for x in names.split(',') if x] or default):
                if n in avail:
                    todo.append((kind, n))
                else:
                    print('MISSING checkpoint, skipped:', kind, n)
    for res in study.starmap(todo, order_outputs=False, return_exceptions=True):
        print(res if not isinstance(res, Exception) else f'FAILED: {res!r}'[:2000], flush=True)
