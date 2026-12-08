"""Everything that needs a GPU runs here, on Modal.

    modal run tools/modal_app.py --task prep                         # FineWeb-Edu -> 105M + 2M GPT-2 tokens (CPU)
    modal run tools/modal_app.py --task smoke                        # every code path on the GPU in a few minutes
    modal run tools/modal_app.py --task bench                        # throughput of dense / MoE backends
    modal run tools/modal_app.py --task train --names dense,dense-s1 # train runs (each in its own container)
    modal run tools/modal_app.py --task wave --names seam            # a whole experiment group, dependencies first
    modal run tools/modal_app.py --task nb --names 01,02             # execute notebooks
    modal run tools/modal_app.py --task pull                         # results, logs, traces, notebooks -> repo

The volume holds data, checkpoints, results, logs and traces under /vol.  Every GPU job checks the card it was
given: memory limits and tokens/s are only comparable on the card that was asked for (Modal
sometimes serves an 80GB A100 for a 40GB request).
"""
import os
import sys
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GPU = os.environ.get('MOELAB_GPU', 'H100')
TORCH = os.environ.get('MOELAB_TORCH', '2.8.0')
image = (modal.Image.debian_slim(python_version='3.11')
         .env({'MOELAB_GPU': GPU})
         .pip_install(f'torch=={TORCH}', 'numpy', 'tiktoken', 'datasets', 'matplotlib', 'pandas', 'pillow',
                      'nbformat', 'nbconvert', 'ipykernel', 'matplotlib-inline')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs',
                                                     'traces', 'docs', 'figures', 'runlogs', 'transfer', 'scratch_figures', '**/__pycache__', 'notebooks/*.ipynb']))

app = modal.App('moe-lab', image=image)
vol = modal.Volume.from_name('moe-lab-data', create_if_missing=True)
ENV = {'MOELAB_DATA': '/vol/data/fwe', 'MOELAB_RESULTS': '/vol/results', 'MOELAB_CKPT': '/vol/ckpt', 'MOELAB_LOGS': '/vol/logs',
       'MOELAB_TRACES': '/vol/traces', 'MOELAB_FIGURES': '/vol/figures',
       'PYTHONPATH': '/root/repo', 'HF_HUB_DISABLE_PROGRESS_BARS': '1'}
RETRY = modal.Retries(max_retries=4, initial_delay=2.0, backoff_coefficient=1.0)


def _env(profile='full'):
    os.environ.update(ENV)
    os.environ['MOELAB_PROFILE'] = profile
    sys.path.insert(0, '/root/repo')


def committer(every=60):
    """Commit the volume every minute while a job runs, so logs of running jobs are visible to `--task status`."""
    import threading
    import time

    def loop():
        while True:
            time.sleep(every)
            try:
                vol.commit()
            except Exception:
                pass
    threading.Thread(target=loop, daemon=True).start()


def wrong_gpu():
    import torch
    return GPU.startswith('A100-40') and torch.cuda.get_device_properties(0).total_memory > 45 * 2 ** 30


@app.function(cpu=8, memory=16384, timeout=4 * 3600, volumes={'/vol': vol})
def prep(profile: str = 'full'):
    _env(profile)
    from moelab.data import prepare
    from moelab.profiles import P
    meta = prepare('/vol/data/fwe', **P()['data'])
    vol.commit()
    return meta


@app.function(gpu=GPU, timeout=6 * 3600, volumes={'/vol': vol}, retries=RETRY)
def train(name: str, profile: str = 'full', force: bool = False):
    if wrong_gpu():
        raise RuntimeError('served an 80GB card; retrying')
    _env(profile)
    vol.reload()
    from moelab import store
    from moelab.experiments import all_runs, seed_runs
    from moelab.train import run
    committer()
    runs = dict(all_runs())
    for b in ('up-copy', 'up-copy-switch', 'up-slice', 'up-partition', 'up-drop', 'up-shared'):
        runs.update(seed_runs(b))                     # '<conversion>-s1' and 'dense-cont-s1'
    cfg = runs[name]
    key = f'run_{name}'
    if force and store.path(key).exists():
        store.path(key).unlink()
    r = store.cached(key, lambda: run(cfg))
    vol.commit()
    return name, r['final_val'], r['tok_per_s'], r['cost_usd']


@app.function(timeout=300, volumes={'/vol': vol})
def status(profile: str = 'full'):
    """The last line of every run's console log, and which runs have finished."""
    vol.reload()
    out = []
    done = {p.stem[4:] for p in Path(f'/vol/results/{profile}').glob('run_*.json')}
    for p in sorted(Path(f'/vol/logs/{profile}').glob('*.log')):
        lines = p.read_text().strip().splitlines()
        out.append(('DONE ' if p.stem in done else '.... ') + (lines[-1][:150] if lines else p.stem))
    return out


@app.function(gpu=GPU, timeout=1800, volumes={'/vol': vol})
def smoke():
    """Tiny model on the real data and GPU: every run type, plus a check that the grouped-mm backend agrees."""
    _env('smoke')
    import torch
    from moelab.moe import MoE, MoECfg, grouped_mm_ok
    out = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'grouped_mm': grouped_mm_ok(torch.device('cuda'))}
    torch.manual_seed(0)
    m = MoE(384, MoECfg(n_experts=64, top_k=8, d_expert=128, router_init=0.05), 12).cuda()
    x = torch.randn(4, 256, 384, device='cuda')
    with torch.autocast('cuda', dtype=torch.bfloat16):
        y1 = m(x)
        m.c.backend = 'gmm'
        y2 = m(x)
    out['gmm_vs_loop_maxerr'] = float((y1 - y2).abs().max())
    return out


@app.function(gpu=GPU, timeout=3600, volumes={'/vol': vol})
def bench(profile: str = 'full'):
    _env(profile)
    vol.reload()
    from moelab import probe
    r = probe.throughput()
    vol.commit()
    return r


@app.function(gpu=GPU, timeout=1800, volumes={'/vol': vol})
def profile_step(cfg: dict):
    """torch.profiler over two training steps: where an MoE step's time goes."""
    _env('full')
    import torch
    from torch.profiler import profile, ProfilerActivity
    from moelab.train import autocast, build, device, full_cfg, make_opt
    dev = device()
    c = full_cfg(cfg)
    model = build(c, dev)
    opt = make_opt(model, c, dev)
    x = torch.randint(0, 50257, (c['batch'], c['seq']), device=dev)

    def step():
        with autocast(dev):
            loss = model(x, x) + model.aux_loss()
        loss.backward(); opt.step(); opt.zero_grad(set_to_none=True); model.update_bias()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(2):
            step()
        torch.cuda.synchronize()
    a = prof.key_averages().table(sort_by='cuda_time_total', row_limit=22, max_name_column_width=60)
    b = prof.key_averages().table(sort_by='cpu_time_total', row_limit=12, max_name_column_width=60)
    return a + chr(10) + b


@app.function(gpu=GPU, timeout=6 * 3600, volumes={'/vol': vol}, retries=RETRY)
def analyze(what: str, profile: str = 'full'):
    if wrong_gpu():
        raise RuntimeError('served an 80GB card; retrying')
    _env(profile)
    vol.reload()
    from moelab import analysis
    r = analysis.run(what)
    vol.commit()
    return what, sorted(r) if isinstance(r, dict) else r


@app.function(gpu=GPU, timeout=6 * 3600, volumes={'/vol': vol}, retries=RETRY)
def notebook(name: str, profile: str = 'full'):
    import subprocess
    _env(profile)
    vol.reload()
    os.makedirs('/vol/notebooks', exist_ok=True)
    src = next(Path('/root/repo/notebooks').glob(f'{name}*.ipynb'))
    out = Path('/vol/notebooks') / src.name
    cmd = ['jupyter', 'nbconvert', '--to', 'notebook', '--execute', str(src), '--output', str(out),
           '--ExecutePreprocessor.timeout=-1', '--ExecutePreprocessor.kernel_name=python3']
    p = subprocess.run(cmd, cwd='/root/repo/notebooks', capture_output=True, text=True)
    vol.commit()
    return {'name': src.name, 'returncode': p.returncode, 'stderr': p.stderr[-4000:]}


WAVES = {
    'dense': ['dense', 'dense-s1', 'dense-full', 'dense-wide'],
    'seam': ['dense-cont', 'up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop',
             'up-shared', 'moe-scratch'],
    'balance': ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-aux-1e-3', 'bal-aux-1e-1', 'bal-aux-seq', 'bal-aux-g4',
                'bal-bias', 'bal-bias-seq', 'bal-bias-fast', 'bal-bias-softmax', 'bal-cf1', 'bal-cf125', 'bal-zloss',
                'bal-bf16-router', 'bal-init-big', 'bal-dense'],
    'lr': ['dense-cont-lr0.001', 'up-slice-lr0.001', 'up-shared-lr0.001', 'dense-cont-lr0.0005', 'up-slice-lr0.0005',
           'up-shared-lr0.0005'],
    'balance-seeds': ['bal-bias-s1', 'bal-bias-seq-s1', 'bal-aux-1e-3-s1'],
    'stageA': ['stageA'],
    'growth': ['stageA-cont', 'grow-clone', 'grow-clone-prob', 'grow-drop', 'grow-drop-prob', 'grow-noise',
               'grow-clone-nobal', 'grow-clone-prob-nobal', 'grow-clone-k32'],
}

sys.path.insert(0, '/root/repo')              # inside the container the repo is mounted here, not at ROOT
from moelab import arms as _arms          # waves contributed by moelab/arms/*.py
WAVES.update(_arms.waves())


def _train_many(names, profile, force=False):
    for res in train.starmap([(n, profile, force) for n in names], order_outputs=False, return_exceptions=True):
        if isinstance(res, Exception):
            print('FAILED:', repr(res)[:2000])
        else:
            n, v, tps, usd = res
            print(f'{n:<24} val {v:.4f}   {tps:>9,.0f} tok/s   ${usd:.3f}', flush=True)


@app.local_entrypoint()
def main(task: str = 'smoke', names: str = '', profile: str = 'full', force: bool = False):
    import json
    todo = [n.strip() for n in names.split(',') if n.strip()]
    if task == 'prep':
        print(json.dumps(prep.remote(profile), indent=1))
    elif task == 'smoke':
        print(json.dumps(smoke.remote(), indent=1, default=float))
    elif task == 'status':
        print(chr(10).join(status.remote(profile)))
    elif task == 'profile':
        import ast
        print(profile_step.remote(ast.literal_eval(names or "{'ffn': 'moe'}")))
    elif task == 'bench':
        print(json.dumps(bench.remote(profile), indent=1, default=float))
    elif task == 'train':
        _train_many(todo, profile, force)
    elif task == 'wave':
        for w in todo:
            print(f'=== wave {w}: {WAVES[w]}', flush=True)
            _train_many(WAVES[w], profile, force)
    elif task == 'analyze':
        for r in analyze.starmap([(n, profile) for n in todo], order_outputs=False, return_exceptions=True):
            print(r if not isinstance(r, Exception) else f'FAILED: {r!r}'[:3000])
    elif task == 'nb':
        for r in notebook.starmap([(n, profile) for n in todo], order_outputs=False):
            print(f"{r['name']}: rc={r['returncode']}")
            if r['returncode']:
                print(r['stderr'])
