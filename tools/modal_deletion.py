"""Deletion tuning on a trained MoE checkpoint, one GPU (ephemeral, never deployed).

    MODAL_PROFILE=<profile> modal run tools/modal_deletion.py --task tag                      # CPU: tag documents by topic
    MODAL_PROFILE=<profile> modal run tools/modal_deletion.py --task smoke                    # a few steps, base + one DT arm
    MODAL_PROFILE=<profile> modal run --detach tools/modal_deletion.py --task run --ckpt moe-scratch --topic health
    modal volume get moe-lab-data deletion results/deletion_raw                              # fetch

Results are written per arm to /vol/deletion/<tag>/<arm>.json as each arm finishes (and committed to the volume), so a
cancelled job keeps what it produced.  The experiment itself lives in moelab/deletion_exp.py.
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
                                                     'docs', 'figures', 'papers', 'notebooks', 'references', 'transfer',
                                                     '**/__pycache__']))
app = modal.App('moe-lab-deletion', image=image)
vol = modal.Volume.from_name('moe-lab-data')
ENV = {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'MOELAB_DATA': '/vol/data/fwe', 'MOELAB_RESULTS': '/vol/results', 'MOELAB_CKPT': '/vol/ckpt', 'MOELAB_PROFILE': 'full',
       'PYTHONPATH': '/root/repo'}
OUT = Path('/vol/deletion')
N_PART = 8

CFG = dict(steps=400, batch=24, T=1024, eta=1 / 32, noise=0.01, dt_lr=5e-4, alpha=(1e2, 1e3), lam=1e-5, fft_lr=5e-5,
           eval_batch=16, eval_every=100, calib_windows=128, scope='expert', seed=0, thresholds=[0.05, 0.1, 0.25, 0.5],
           micro=8, n_val_target=256, n_val_off=512)


def _setup():
    os.environ.update(ENV)
    sys.path.insert(0, '/root/repo')


def _tokens(split):
    import numpy as np
    return np.memmap(f'/vol/data/fwe/{split}.bin', dtype=np.uint16, mode='r')


@app.function(cpu=2, timeout=1800, volumes={'/vol': vol})
def tag_part(split: str, i: int, n: int):
    """Topic label of every document of ``split`` whose index falls in part i of n."""
    _setup()
    import numpy as np
    from moelab import deletion_exp as ex
    tok = _tokens(split)
    s, e = ex.doc_spans(tok)
    lo, hi = len(s) * i // n, len(s) * (i + 1) // n
    labels, names = [], None
    for a in range(lo, hi, 2000):
        b = min(hi, a + 2000)
        lab, names = ex.label_spans(tok, s[a:b], e[a:b])
        labels.append(lab)
    return s[lo:hi], e[lo:hi], (np.concatenate(labels) if labels else np.zeros(0, np.int16)), names


@app.function(cpu=1, timeout=3600, volumes={'/vol': vol})
def tag_all():
    _setup()
    import numpy as np
    out = {}
    for split, n in (('val', 1), ('train', N_PART)):
        parts = list(tag_part.starmap([(split, i, n) for i in range(n)]))
        out[f'{split}_starts'] = np.concatenate([p[0] for p in parts])
        out[f'{split}_ends'] = np.concatenate([p[1] for p in parts])
        out[f'{split}_labels'] = np.concatenate([p[2] for p in parts])
        names = parts[0][3]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / 'tags.npz', topics=np.array(names), **out)
    vol.commit()
    return {'topics': names, 'train_tokens_per_topic': [int(((out['train_ends'] - out['train_starts'])[out['train_labels'] == k]).sum())
                                                         for k in range(len(names))],
            'val_tokens_per_topic': [int(((out['val_ends'] - out['val_starts'])[out['val_labels'] == k]).sum()) for k in range(len(names))],
            'docs': {'train': len(out['train_starts']), 'val': len(out['val_starts'])}}


@app.function(gpu=GPU, timeout=3600, volumes={'/vol': vol})
def run(ckpt: str, topic: str, tag: str, steps: int = 0, only: str = ''):
    _setup()
    vol.reload()
    import numpy as np
    import torch
    from moelab import deletion_exp as ex, store
    from moelab.model import GPT
    from moelab.train import autocast, device, full_cfg, model_cfg
    dev = device()
    cfg = dict(CFG)
    if steps:
        cfg['steps'] = steps
        cfg['eval_every'] = max(1, steps // 4)
    z = np.load(OUT / 'tags.npz')
    names = [str(x) for x in z['topics']]
    k = names.index(topic)
    tr, va = _tokens('train'), _tokens('val')
    data = ex.build_domain_data(tr, (z['train_starts'], z['train_ends'], z['train_labels']), va,
                                (z['val_starts'], z['val_ends'], z['val_labels']), k, cfg['T'],
                                cfg['steps'] * cfg['batch'], cfg['n_val_target'], cfg['n_val_off'])
    blob = torch.load(store.ckpt(ckpt), map_location='cpu', weights_only=False)
    c = full_cfg(blob['cfg'])
    c['ce_chunk'] = 4096          # chunked cross-entropy: same loss, no 5 GB logits tensor at batch 24 x 1024

    def load_model():
        m = GPT(model_cfg(c)).to(dev)
        m.load_state_dict(blob['state'])
        return m.eval()

    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)

    def save(name, res):
        res = dict(res, ckpt=ckpt, topic=topic, topics=names, target_tokens_available=data['target_tokens_available'],
                   seed=cfg['seed'], torch=torch.__version__, n_experts=c['n_experts'], top_k=c['top_k'],
                   n_layer=c['n_layer'], backend=c['backend'])
        (d / f'{name}.json').write_text(json.dumps(res))
        vol.commit()

    out = ex.run_arms(load_model, data, cfg, save, ac=lambda: autocast(dev), log=lambda *a: print(*a, flush=True),
                      only=[x for x in only.split(',') if x] or None)
    return {k: {m: v for m, v in r.items() if m in ('target', 'off', 'removed_fraction', 'wall_s', 'gpu')} for k, r in out.items()}


@app.local_entrypoint()
def main(task: str = 'run', ckpt: str = 'moe-scratch', topic: str = 'health', tag: str = 'seed0', steps: int = 0,
         only: str = ''):
    if task == 'tag':
        print(json.dumps(tag_all.remote(), indent=1))
    elif task == 'smoke':
        print(json.dumps(run.remote(ckpt, topic, 'smoke', 12, 'base,dt_routed'), indent=1))
    elif task == 'run':
        print(json.dumps(run.remote(ckpt, topic, tag, steps, only), indent=1))
    else:
        raise SystemExit(f'unknown task {task!r}')
