"""Single-GPU dispatch benchmark on Modal (ephemeral):  MODAL_PROFILE=<profile> modal run tools/modal_dispatch.py --tag run1

Writes /vol/dispatch/<tag>.jsonl on the volume (one JSON line per measurement) and returns a small header with the
GPU model.  gmm availability is probed in a subprocess with a timeout (torch._grouped_mm hung once in the EP benchmark);
the sweep itself also runs in a subprocess with a hard timeout, so a hang records 'unavailable' / a partial file
instead of burning the job.  The header line is written first; the time budget is bounded so that the probe (90 s),
the sweep (budget_s + 120 s) and the final bookkeeping fit inside the 900 s function timeout.  Fetch with:  modal volume get moe-lab-data dispatch/<tag>.jsonl results/dispatch/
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

PROBE_S, SLACK_S, TIMEOUT_S = 90, 120, 900
MAX_BUDGET_S = TIMEOUT_S - PROBE_S - SLACK_S - 1          # 90 + budget_s + 120 < 900
assert PROBE_S + MAX_BUDGET_S + SLACK_S < TIMEOUT_S

CHILD = ('import json,sys;from moelab import dispatch_bench as d;'
         'a=json.loads(sys.argv[1]);'
         'print(d.sweep(a["path"],repeats=a["repeats"],budget_s=a["budget_s"],gmm=a["gmm"],steps=a["steps"]))')


@app.function(gpu=GPU, timeout=TIMEOUT_S, volumes={'/vol': vol})
def run(tag: str, repeats: int = 3, budget_s: int = 600, steps: int = 10):
    import json
    import torch
    os.makedirs('/vol/dispatch', exist_ok=True)
    path = f'/vol/dispatch/{tag}.jsonl'
    budget_s = min(budget_s, MAX_BUDGET_S)
    t0 = time.time()
    head = {'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'repeats': repeats, 'steps': steps,
            'budget_s': budget_s}
    with open(path, 'a') as f:                    # header first: a killed job still records the GPU
        f.write(json.dumps({'status': 'header', **head}) + '\n')
    vol.commit()
    try:
        r = subprocess.run([sys.executable, '-c', 'import json;from moelab import dispatch_bench as d;'
                            'print(json.dumps(d.gmm_compare()))'],
                           capture_output=True, text=True, timeout=PROBE_S, cwd='/root/repo')
        info = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and r.stdout.strip() else None
        gmm = bool(info and info['ok'])
        head['gmm_probe'] = info if info else 'failed: ' + (r.stderr or r.stdout)[-300:]
    except subprocess.TimeoutExpired:
        gmm, head['gmm_probe'] = False, f'timeout (hang) after {PROBE_S} s'
    args = json.dumps(dict(path=path, repeats=repeats, budget_s=budget_s, gmm=gmm, steps=steps))
    head['sweep'] = []
    for attempt in range(24):                      # exit code 3 = watchdog caught a hang: resume with the rest
        left = budget_s + SLACK_S - (time.time() - t0)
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
        f.write(json.dumps({'status': 'footer', **head}) + '\n')
    vol.commit()
    return head


@app.local_entrypoint()
def main(tag: str, repeats: int = 3, budget_s: int = 600, steps: int = 10):
    t0 = time.time()
    head = run.remote(tag, repeats, budget_s, steps)
    wall = time.time() - t0
    print(head)
    print(f'local wall {wall:.0f}s  est cost ${wall / 3600 * PRICE_PER_HOUR:.2f} (H100 list price)')


@app.function(gpu=GPU, timeout=420)
def verify(repeats: int = 3, steps: int = 10):
    """Small check that gmm rows are real grouped-mm: E=64 balanced gmm (and bmm for reference), the effective path and
    the gmm-vs-loop output comparison; one collapsed E=64 gmm attempt under a 40 s watchdog (1 repeat)."""
    import json
    import torch
    code = ('import json,sys;from moelab import dispatch_bench as d;a=json.loads(sys.argv[1]);'
            'print(json.dumps(d.run_config(a["E"],a["b"],a["r"],0.0,False,steps=a["steps"],profile=False,guard=None)))')
    out = {'gpu': torch.cuda.get_device_name(0), 'torch': str(torch.__version__), 'rows': []}
    try:
        r = subprocess.run([sys.executable, '-c', 'import json;from moelab import dispatch_bench as d;'
                            'print(json.dumps(d.gmm_compare()))'], capture_output=True, text=True, timeout=90,
                           cwd='/root/repo')
        out['gmm_compare'] = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else r.stderr[-300:]
    except subprocess.TimeoutExpired:
        out['gmm_compare'] = 'timeout after 90 s'
    for E, b, rt, reps in ((64, 'gmm', 'balanced', repeats), (64, 'bmm', 'balanced', repeats),
                           (64, 'gmm', 'collapsed', 1)):
        for rep in range(reps):
            a = json.dumps(dict(E=E, b=b, r=rt, steps=steps))
            try:
                p = subprocess.run([sys.executable, '-c', code, a], capture_output=True, text=True, timeout=60,
                                   cwd='/root/repo')
                row = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else \
                    {'E': E, 'backend': b, 'routing': rt, 'status': 'error', 'stderr': p.stderr[-300:]}
            except subprocess.TimeoutExpired:
                row = {'E': E, 'backend': b, 'routing': rt, 'status': 'timeout_60s'}
            row['rep'] = rep
            out['rows'].append(row)
    return out


@app.local_entrypoint()
def verify_main(out: str = 'results/dispatch/verify_gmm.json'):
    import json
    t0 = time.time()
    res = verify.remote()
    wall = time.time() - t0
    res['local_wall_s'] = wall
    res['est_cost_usd'] = round(wall / 3600 * PRICE_PER_HOUR, 3)
    Path(out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res)[:1500])
