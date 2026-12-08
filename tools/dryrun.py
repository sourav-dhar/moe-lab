"""Execute a notebook's code cells in-process, headless, to catch errors before spending GPU time on it.

    python tools/dryrun.py 01 03       (reads results/ only; the notebooks refuse to train on a CPU)
"""
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import nbformat

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT / 'notebooks')
os.environ.setdefault('MOELAB_FIGURES', str(ROOT / 'scratch_figures'))

for arg in sys.argv[1:]:
    nb = nbformat.read(next((ROOT / 'notebooks').glob(f'{arg}*.ipynb')), 4)
    ns = {'__name__': '__main__'}
    t0 = time.time()
    for i, c in enumerate(nb.cells):
        if c.cell_type != 'code':
            continue
        src = '\n'.join(l for l in c.source.splitlines() if not l.strip().startswith('!'))
        try:
            exec(compile(src, f'{arg}:cell{i}', 'exec'), ns)
        except Exception as e:
            print(f'[{arg}] cell {i} FAILED: {type(e).__name__}: {e}')
            print(src[:600])
            break
    else:
        print(f'[{arg}] all cells ok ({time.time() - t0:.0f}s)')
    import matplotlib.pyplot as plt
    plt.close('all')
