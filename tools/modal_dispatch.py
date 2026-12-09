"""Single-GPU dispatch benchmark on Modal (ephemeral):  MODAL_PROFILE=<profile> modal run tools/modal_dispatch.py --tag run1

Writes /vol/dispatch/<tag>.jsonl on the volume (one JSON line per measurement) and returns a small header with the
GPU model.  gmm availability is probed in a subprocess with a timeout (torch._grouped_mm hung once in the EP benchmark);
the sweep itself also runs in a subprocess with a hard timeout, so a hang records 'unavailable' / a partial file
instead of burning the job.  Fetch with:  modal volume get moe-lab-data dispatch/<tag>.jsonl results/dispatch/
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MOELAB_GPU', 'H100')
TORCH = os.environ.get('MOELAB_TORCH', '2.8.0')
PRICE_PER_HOUR = 3.95                     # H100 list price, USD (an H200 would cost more: reported in the header)
image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install(f'torch=={TORCH}', 'numpy')
         .env({'PYTHONPATH': '/root/repo'})
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces',
                                                     'docs', 'figures', 'papers', 'references', 'notebooks', 'transfer',
                                                     '**/__pycache__']))
app = modal.App('moe-lab-dispatch', image=image)
vol = modal.Volume.from_name('moe-lab-data', create_if_missing=True)

CHILD = ('import json,sys;from moelab import dispatch_bench as d;'
         'a=json.loads(sys.argv[1]);'
         'print(d.sweep(a["path"],repeats=a["repeats"],budget_s=a["budget_s"],gmm=a["gmm"],steps=a["steps"]))')


@app.function(gpu=GPU, timeout=900, volumes={'/vol': vol})
def run(tag: str, repeats: int = 3, budget_s: int = 600, steps: int = 10):
    import json
    import torch
    os.makedirs('/vol/dispatch', exist_ok=True)
    path = f'/vol/dispatch/{tag}.jsonl'
    t0 = time.time()
    head = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'repeats': repeats, 'steps': steps}
    try:
        r = subprocess.run([sys.executable, '-c', 'from moelab import dispatch_bench as d;print(d.gmm_probe())'],
                           capture_output=True, text=True, timeout=90, cwd='/root/repo')
        gmm = r.returncode == 0 and r.stdout.strip().endswith('True')
        head['gmm_probe'] = 'ok' if gmm else 'failed: ' + (r.stderr or r.stdout)[-300:]
    except subprocess.TimeoutExpired:
        gmm, head['gmm_probe'] = False, 'timeout (hang) after 90 s'
    args = json.dumps(dict(path=path, repeats=repeats, budget_s=budget_s, gmm=gmm, steps=steps))
    head['sweep'] = []
    for attempt in range(6):                      # exit code 3 = watchdog caught a hang: resume with the rest
        left = budget_s + 120 - (time.time() - t0)
        if left < 30:
            head['sweep'].append('out of time')
            break
        try:
            r = subprocess.run([sys.executable, '-c', CHILD, args], capture_output=True, text=True, timeout=left,
                               cwd='/root/repo')
        except subprocess.TimeoutExpired:
            head['sweep'].append('timeout: partial file kept')
            break
        head['sweep'].append(f'exit {r.returncode}' + ('' if r.returncode in (0, 3) else ': ' + r.stderr[-400:]))
        if r.returncode != 3:
            break
    head['wall_s'] = time.time() - t0
    with open(path, 'a') as f:
        f.write(json.dumps({'status': 'header', **head}) + '\n')
    vol.commit()
    return head


@app.local_entrypoint()
def main(tag: str, repeats: int = 3, budget_s: int = 600, steps: int = 10):
    t0 = time.time()
    head = run.remote(tag, repeats, budget_s, steps)
    wall = time.time() - t0
    print(head)
    print(f'local wall {wall:.0f}s  est cost ${wall / 3600 * PRICE_PER_HOUR:.2f} (H100 list price)')
