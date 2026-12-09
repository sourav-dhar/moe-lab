"""Multi-GPU expert-parallel jobs on Modal (single node).  Ephemeral only:  modal run tools/modal_ep.py --task smoke

    --task smoke    H100:2 : GPU correctness check (EP == single-GPU reference) + a short benchmark.  Hard cap ~$2.
    --task bench    H100:8 : the benchmark (--shape tier0|large), internal budget stops the sweep, hard timeout above it.
    --task bench4   H100:4 / bench2 H100:2 : fallbacks when 8 GPUs are not available.

Results are returned to the caller and written to results/ep/<name>.json (new files only).  No volume is mounted.
Cost is tracked from wall clock x the per-GPU price below and printed after every job.
"""
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PRICE_PER_GPU_HOUR = 3.95            # Modal H100 list price, USD
TORCH = os.environ.get('MOELAB_TORCH', '2.8.0')
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install(f'torch=={TORCH}', 'numpy')
         .env({'PYTHONPATH': '/root/repo', 'NCCL_DEBUG': 'WARN'})
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces',
                                                     'docs', 'figures', 'papers', 'references', 'notebooks', 'transfer',
                                                     '**/__pycache__']))
app = modal.App('moe-lab-ep', image=image)


def _run(world, job, tag):
    sys.path.insert(0, '/root/repo')
    sys.path.insert(0, '/root/repo/tools')
    import ep_bench
    out = f'/tmp/{tag}.json'
    t0 = time.time()
    res = ep_bench.launch(world, job, out)
    res['meta']['container_wall_s'] = time.time() - t0
    return res


@app.function(gpu='H100:2', timeout=540)
def smoke(job: dict):
    return _run(2, job, 'smoke')


@app.function(gpu='H100:8', timeout=int(os.environ.get('MOELAB_EP_TIMEOUT', 3000)))
def bench8(job: dict):
    return _run(8, job, 'bench8')


@app.function(gpu='H100:4', timeout=int(os.environ.get('MOELAB_EP_TIMEOUT', 3000)))
def bench4(job: dict):
    return _run(4, job, 'bench4')


@app.function(gpu='H100:2', timeout=int(os.environ.get('MOELAB_EP_TIMEOUT', 3000)))
def bench2(job: dict):
    return _run(2, job, 'bench2')


@app.local_entrypoint()
def main(task: str = 'smoke', shape: str = 'tier0', name: str = '', steps: int = 20, budget_min: float = 40.0,
         eps: str = '1,2,4,8', routings: str = 'natural,even,collapsed', overlap: bool = True,
         repeats: int = 1, loop_arms: bool = True):
    gpus = {'smoke': 2, 'bench': 8, 'bench8': 8, 'bench4': 4, 'bench2': 2}[task]
    fn = {'smoke': smoke, 'bench': bench8, 'bench8': bench8, 'bench4': bench4, 'bench2': bench2}[task]
    job = dict(device='cuda', shapes=shape.split(','), eps=[int(e) for e in eps.split(',') if int(e) <= gpus],
               routings=routings.split(','), steps=steps, warm=5, budget_s=budget_min * 60, overlap=overlap,
               check=True, loop_arms=loop_arms, repeats=repeats, port=29533, nccl_timeout=300, backend=os.environ.get('MOELAB_EP_BACKEND', 'bmm'))
    if task == 'smoke':
        job.update(shapes=['tier0'], eps=[1, 2], steps=6, budget_s=200, nccl_timeout=90, debug_s=70)
    t0 = time.time()
    res = fn.remote(job)
    wall = time.time() - t0
    cost = wall / 3600 * gpus * PRICE_PER_GPU_HOUR
    res['meta'].update(local_wall_s=wall, est_cost_usd=cost, price_per_gpu_hour=PRICE_PER_GPU_HOUR, gpus=gpus)
    out = ROOT / 'results' / 'ep' / (name or f'{task}_{shape.replace(",", "+")}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    assert not out.exists(), f'{out} exists; pick a new --name'
    out.write_text(json.dumps(res, indent=1))
    print(f'wrote {out}  wall {wall:.0f}s  est cost ${cost:.2f}')
    if 'correctness' in res:
        print('correctness pass:', res['correctness']['pass'], json.dumps(res['correctness']['per_rank'][0]))
