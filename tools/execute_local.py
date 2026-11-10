"""Execute the notebooks in place with nbclient (no GPU needed once results/ holds every run)."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
for arg in sys.argv[1:]:
    p = next((ROOT / 'notebooks').glob(f'{arg}*.ipynb'))
    nb = nbformat.read(p, 4)
    NotebookClient(nb, timeout=1800, kernel_name='python3', resources={'metadata': {'path': str(ROOT / 'notebooks')}}).execute()
    nbformat.write(nb, p)
    errs = [o for c in nb.cells if c.cell_type == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error']
    print(p.name, 'executed', 'with errors' if errs else 'ok')
