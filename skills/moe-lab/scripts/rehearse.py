#!/usr/bin/env python3
"""CPU rehearsal of the whole pipeline at zero cost: stub tokens -> 20-step train -> results JSON -> site export.

Uses the tiny `ci` profile in a temporary directory; nothing in the repo is written.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        env = {**os.environ, 'MOELAB_PROFILE': 'ci', 'PYTHONPATH': str(ROOT)}
        for k, v in dict(DATA='data', RESULTS='results', CKPT='ckpt', LOGS='logs', TRACES='traces').items():
            env[f'MOELAB_{k}'] = str(td / v)
        os.environ.update({k: v for k, v in env.items() if k.startswith('MOELAB_')})
        sys.path.insert(0, str(ROOT))
        import numpy as np
        import torch
        from moelab import store, train
        from moelab.profiles import PROFILES
        d = td / 'data'
        d.mkdir()
        rng = np.random.default_rng(0)
        rng.integers(0, 512, 200_000, dtype=np.uint16).tofile(d / 'train.bin')
        rng.integers(0, 512, 20_000, dtype=np.uint16).tofile(d / 'val.bin')
        print('1/4 stub data written (512-token vocab)')
        torch.set_default_dtype(torch.float32)
        for name, extra in (('rehearse-dense', {}), ('rehearse-moe', dict(ffn='moe', n_experts=16, top_k=4))):
            cfg = dict(PROFILES['ci']['base'], name=name, **extra)
            r = train.run(cfg, verbose=False)
            store.save(f'run_{name}', r)
            print(f"2/4 trained {name}: final val {r['final_val']:.3f}")
        print(f"3/4 results JSON: {sorted(p.name for p in store.results_dir().glob('run_*.json'))}")
        out = td / 'site' / 'data.js'
        p = subprocess.run([sys.executable, str(ROOT / 'tools' / 'export_site.py'), 'ci', '--out', str(out)],
                           env=env, cwd=ROOT, capture_output=True, text=True)
        if p.returncode:
            print(p.stderr[-2000:])
            return 1
        print(f'4/4 export ok ({out.stat().st_size // 1024} KiB)')
    print('rehearsal complete: zero Modal calls, zero spend')
    return 0


if __name__ == '__main__':
    sys.exit(main())
