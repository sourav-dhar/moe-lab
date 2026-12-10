"""Deletion tuning v2: unseen target corpus (WikiText-103) and a sparsity regime closer to the paper.  One GPU, ephemeral.

    MODAL_PROFILE=<profile> modal run tools/modal_deletion_v2.py --task prep                   # CPU: tokenise WikiText-103
    MODAL_PROFILE=<profile> modal run tools/modal_deletion_v2.py --task smoke                  # a few steps of every arm kind
    MODAL_PROFILE=<profile> modal run --detach tools/modal_deletion_v2.py --task run --budget 2800
    modal volume get moe-lab-data deletion/v2 results/deletion/v2_raw

Each arm is written to /vol/deletion/v2/<arm>.json (and committed) the moment it ends.  ``budget`` is the GPU seconds after
which no further arm is started (an arm is skipped when the previous arm of its kind says it would overrun).
The corpus is Salesforce/wikitext 'wikitext-103-raw-v1' (CC BY-SA 3.0); only token statistics and a fingerprint leave the volume.
"""
import json
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MOELAB_GPU', 'L4')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'numpy', 'tiktoken', 'pyarrow')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces',
                                                     'docs', 'figures', 'papers', 'notebooks', 'references', 'transfer',
                                                     '**/__pycache__']))
app = modal.App('moe-lab-deletion-v2', image=image)
vol = modal.Volume.from_name('moe-lab-data')
ENV = {'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'MOELAB_DATA': '/vol/data/fwe', 'MOELAB_RESULTS': '/vol/results',
       'MOELAB_CKPT': '/vol/ckpt', 'MOELAB_PROFILE': 'full', 'PYTHONPATH': '/root/repo'}
OUT = Path('/vol/deletion/v2')
WT = Path('/vol/deletion/wt103')
BASE = 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/'
TRAIN_TOKENS, VAL_TOKENS = 6_000_000, 500_000

CFG = dict(steps=400, batch=24, T=1024, noise=0.01, alpha=(1e2, 1e3), lam=1e-5, eval_batch=16, eval_every=100,
           calib_windows=128, scope='expert', clip=1.0, thresholds=[0.05, 0.1, 0.25, 0.5], micro=8, n_val_target=256,
           n_val_off=256)
E32, E2048 = 1 / 32, 1 / 2048


def specs():
    """Ordered by information value: cheap one-shots, the optimisation test, the paper's sparsity, the like-for-like
    baselines, then replicate seeds."""
    return [
        dict(name='wanda_e32', kind='wanda', eta=E32), dict(name='wanda_e2048', kind='wanda', eta=E2048),
        dict(name='expert_reap_oneshot', kind='expert', eta=E32),
        dict(name='dt_e32_mlr2e-3_s0', kind='dt', eta=E32, mask_lr=2e-3, seed=0),
        dict(name='dt_e2048_mlr5e-4_s0', kind='dt', eta=E2048, mask_lr=5e-4, seed=0),
        dict(name='fft_lr2e-4_s0', kind='fft', lr=2e-4, seed=0),
        dict(name='expert_reap_trained_lr5e-5_s0', kind='expert', eta=E32, trained=True, lr=5e-5, seed=0),
        dict(name='dt_e32_mlr5e-4_s0', kind='dt', eta=E32, mask_lr=5e-4, seed=0),
        dict(name='fft_lr5e-5_s0', kind='fft', lr=5e-5, seed=0),
        dict(name='dt_e2048_mlr5e-4_s1', kind='dt', eta=E2048, mask_lr=5e-4, seed=1),
        dict(name='fft_lr2e-4_s1', kind='fft', lr=2e-4, seed=1),
        dict(name='dt_e32_mlr5e-4_s1', kind='dt', eta=E32, mask_lr=5e-4, seed=1),
        dict(name='fft_lr5e-5_s1', kind='fft', lr=5e-5, seed=1),
    ]


def _setup():
    os.environ.update(ENV)
    sys.path.insert(0, '/root/repo')


@app.function(cpu=2, timeout=3600, volumes={'/vol': vol})
def prep():
    """Tokenise WikiText-103 with the repo's GPT-2 BPE: ~6M training tokens (first articles of the train split) and ~0.5M
    validation tokens (validation split, then the test split: articles disjoint from the training ones)."""
    _setup()
    import urllib.request
    import numpy as np
    import pyarrow.parquet as pq
    import tiktoken
    from moelab import deletion_exp as ex
    enc = tiktoken.get_encoding('gpt2')
    WT.mkdir(parents=True, exist_ok=True)

    def lines(fn, limit=None):
        p = WT / fn
        if not p.exists():
            urllib.request.urlretrieve(BASE + fn, p)
        t = pq.read_table(p, columns=['text']).column('text').to_pylist()
        return t[:limit] if limit else t
    encode = lambda ds: enc.encode_ordinary_batch(ds, num_threads=2)       # noqa: E731
    tr_docs = ex.wikitext_docs(lines('train-00000-of-00002.parquet', 400_000))
    va_docs = ex.wikitext_docs(lines('validation-00000-of-00001.parquet')) + ex.wikitext_docs(lines('test-00000-of-00001.parquet'))
    tr, mt = ex.token_stream(tr_docs, encode, enc.eot_token, TRAIN_TOKENS)
    va, mv = ex.token_stream(va_docs, encode, enc.eot_token, VAL_TOKENS)
    tr.tofile(WT / 'train.bin')
    va.tofile(WT / 'val.bin')
    for f in WT.glob('*.parquet'):
        f.unlink()
    meta = {'corpus': 'Salesforce/wikitext wikitext-103-raw-v1', 'license': 'CC BY-SA 3.0', 'tokenizer': 'gpt2 (tiktoken)',
            'train': dict(mt, source='train split, first articles in file order (first 400k lines read)'),
            'val': dict(mv, source='validation split then test split, articles in file order'),
            'train_docs_disjoint_from_val': True}
    (WT / 'meta.json').write_text(json.dumps(meta, indent=1))
    vol.commit()
    return meta


@app.function(gpu=GPU, timeout=7200, volumes={'/vol': vol})
def run(ckpt: str, tag: str, steps: int, budget: float, only: str):
    _setup()
    vol.reload()
    import numpy as np
    import torch
    from moelab import deletion_exp as ex, store
    from moelab.model import GPT
    from moelab.train import autocast, device, full_cfg, model_cfg
    dev = device()
    cfg = dict(CFG)
    sp = specs()
    if only:
        keep = set(only.split(','))
        sp = [s for s in sp if s['name'] in keep]
    if steps:
        cfg.update(steps=steps, eval_every=max(1, steps // 4), n_val_target=32, n_val_off=32)
    T = cfg['T']
    wtr, wva = np.fromfile(WT / 'train.bin', dtype=np.uint16), np.fromfile(WT / 'val.bin', dtype=np.uint16)
    fva = np.memmap('/vol/data/fwe/val.bin', dtype=np.uint16, mode='r')
    ts, te = ex.doc_spans(wtr)
    vs, ve = ex.doc_spans(wva)
    fs, fe = ex.doc_spans(fva)
    data = {'train': ex.windows_from_spans(wtr, ts, te, T),
            'val_target': ex.windows_from_spans(wva, vs, ve, T, cfg['n_val_target']),
            'val_off': ex.windows_from_spans(fva, fs, fe, T, cfg['n_val_off'])}
    blob = torch.load(store.ckpt(ckpt), map_location='cpu', weights_only=False)
    c = full_cfg(blob['cfg'])
    c['ce_chunk'] = 4096

    def load_model():
        m = GPT(model_cfg(c)).to(dev)
        m.load_state_dict(blob['state'])
        return m.eval()

    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)

    def save(name, res):
        res = dict(res, ckpt=ckpt, torch=torch.__version__, n_experts=c['n_experts'], top_k=c['top_k'], n_layer=c['n_layer'],
                   target_corpus='wikitext-103', off_domain='fineweb-edu val.bin')
        (d / f'{name}.json').write_text(json.dumps(res))
        vol.commit()

    out = ex.run_specs(load_model, data, cfg, sp, save, ac=lambda: autocast(dev), log=lambda *a: print(*a, flush=True),
                       budget_s=budget or None)
    return {k: {m: v for m, v in r.items() if m in ('target', 'off', 'removed_fraction', 'wall_s', 'gpu', 'skipped')}
            for k, r in out.items()}


@app.local_entrypoint()
def main(task: str = 'run', ckpt: str = 'moe-scratch', tag: str = 'full', steps: int = 0, budget: float = 2800.0,
         only: str = ''):
    if task == 'prep':
        print(json.dumps(prep.remote(), indent=1))
    elif task == 'smoke':
        print(json.dumps(run.remote(ckpt, 'smoke', 6, 0.0, 'wanda_e32,expert_reap_trained_lr5e-5_s0,dt_e32_mlr2e-3_s0'), indent=1))
    elif task == 'run':
        print(json.dumps(run.remote(ckpt, tag, steps, budget, only), indent=1))
    else:
        raise SystemExit(f'unknown task {task!r}')
