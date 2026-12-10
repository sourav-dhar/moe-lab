"""Sinkhorn follow-up checks on Modal (eval-only / short A-B; nothing is deployed).

    modal run tools/modal_sinkhorn.py --task evalpath   # router balance of saved checkpoints on the EVAL path (plain top-k)
    modal run tools/modal_sinkhorn.py --task ab         # same-host step-time A/B: sinkhorn_iters=8 vs 0, one container

Output JSON goes to /vol/studies/sinkhorn_<task>.json (fetch with `modal volume get moe-lab-data studies/... <local>`).
"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'numpy', 'tiktoken')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces',
                                                     'docs', 'figures', 'papers', 'notebooks', 'references', '**/__pycache__']))
app = modal.App('moe-lab-sinkhorn', image=image)
vol = modal.Volume.from_name('moe-lab-data')
ENV = {'MOELAB_DATA': '/vol/data/fwe', 'MOELAB_RESULTS': '/vol/results', 'MOELAB_CKPT': '/vol/ckpt', 'MOELAB_PROFILE': 'full',
       'PYTHONPATH': '/root/repo'}
MODELS = ['rt-sinkhorn', 'rt-sinkhorn-s1', 'bal-aux-1e-3', 'bal-aux-1e-3-s1']


def _setup():
    os.environ.update(ENV)
    sys.path.insert(0, '/root/repo')


def _save(key, obj):
    os.makedirs('/vol/studies', exist_ok=True)
    Path(f'/vol/studies/{key}.json').write_text(json.dumps(obj))
    vol.commit()


@app.function(gpu='L4', timeout=1800, volumes={'/vol': vol})
def evalpath():
    _setup()
    vol.reload()
    import numpy as np
    import torch
    from moelab import analysis as A
    from moelab.train import device, load_ckpt
    dev = device()
    out = {'gpu': torch.cuda.get_device_name(0), 'tokens': A.N_SEQ * 1024, 'models': {}}
    for name in MODELS:
        model, c = load_ckpt(name, dev)
        x, _ = A._held_out(A.N_SEQ, c['seq'])
        idx, _ = A.capture(model, x.numpy(), dev)                      # eval mode: plain top-k on the raw scores
        L, _, k = idx.shape
        E = model.moes()[0].c.n_experts
        cnt = np.stack([np.bincount(idx[l].reshape(-1), minlength=E) for l in range(L)]).astype(float)
        mv = (cnt.max(1) - cnt.mean(1)) / cnt.mean(1)
        out['models'][name] = {'maxvio_per_layer': mv.round(4).tolist(), 'maxvio_mean': float(mv.mean()),
                               'maxvio_max': float(mv.max()), 'dead_per_layer': (cnt == 0).sum(1).tolist(),
                               'dead_mean': float((cnt == 0).sum(1).mean()), 'E': E, 'k': k}
        print(name, round(float(mv.mean()), 3), flush=True)
        del model
        torch.cuda.empty_cache()
    _save('sinkhorn_evalpath', out)
    return out


@app.function(gpu='H100', timeout=1500, volumes={'/vol': vol})
def ab(steps: int = 100, repeats: int = 3):
    _setup()
    import torch
    from moelab.experiments import all_runs
    from moelab.train import autocast, build, device, full_cfg, make_opt
    dev = device()
    c = full_cfg(all_runs()['rt-sinkhorn'])
    model = build(c, dev)
    opt = make_opt(model, c, dev)
    x = torch.randint(0, 50257, (c['batch'], c['seq']), device=dev)

    def step():
        with autocast(dev):
            loss = model(x, x) + model.aux_loss()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); model.update_bias()

    def set_iters(n):
        for m in model.moes():
            m.c.sinkhorn_iters = n

    for it in (8, 0):                                                  # warm both paths
        set_iters(it)
        for _ in range(5):
            step()
    torch.cuda.synchronize()
    t = {8: [], 0: []}
    for r in range(repeats):
        for it in ((8, 0) if r % 2 == 0 else (0, 8)):                  # alternate, flipping the order each repeat
            set_iters(it)
            torch.cuda.synchronize(); t0 = time.time()
            for _ in range(steps):
                step()
            torch.cuda.synchronize()
            t[it].append((time.time() - t0) / steps)
    m8, m0 = sum(t[8]) / repeats, sum(t[0]) / repeats
    out = {'gpu': torch.cuda.get_device_name(0), 'steps': steps, 'repeats': repeats, 'tokens_per_step': c['batch'] * c['seq'],
           'step_s_iters8': t[8], 'step_s_iters0': t[0], 'ratio_mean': m8 / m0, 'ratio_per_repeat': [a / b for a, b in zip(t[8], t[0])]}
    _save('sinkhorn_ab', out)
    return out


@app.local_entrypoint()
def main(task: str = 'evalpath'):
    print(json.dumps((evalpath if task == 'evalpath' else ab).remote(), indent=1))
