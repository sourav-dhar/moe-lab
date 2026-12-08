"""Notebooks are valid nbformat and their code/markdown source still equals tools/cells/*.md as built by build_notebooks.

    python tools/check_notebooks.py        (outputs are ignored: the committed notebooks are executed, the build is not)
"""
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import build_notebooks  # noqa: E402


def built(src):
    """The notebook build_notebooks would write for `src`, without writing it."""
    got = {}
    real = build_notebooks.nbf.write
    build_notebooks.nbf.write = lambda nb, path: got.update(nb=nb)
    try:
        build_notebooks.build(src)
    finally:
        build_notebooks.nbf.write = real
    return got['nb']


def problems():
    bad = []
    for src in sorted((ROOT / 'tools' / 'cells').glob('*.md')):
        path = ROOT / 'notebooks' / (src.stem + '.ipynb')
        if not path.exists():
            bad.append(f'{path.name}: missing')
            continue
        nb = nbformat.read(path, 4)
        try:
            nbformat.validate(nb)
        except nbformat.ValidationError as e:
            bad.append(f'{path.name}: invalid nbformat: {str(e)[:120]}')
        want = [(c.cell_type, c.source) for c in built(src).cells]
        have = [(c.cell_type, c.source) for c in nb.cells]
        if want != have:
            bad.append(f'{path.name}: differs from tools/cells/{src.name}; run python tools/build_notebooks.py {src.stem[:2]} and re-execute')
    return bad


if __name__ == '__main__':
    bad = problems()
    print('\n'.join(bad) or 'notebooks ok')
    sys.exit(1 if bad else 0)
