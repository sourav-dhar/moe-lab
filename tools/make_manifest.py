"""results/MANIFEST.sha256: the sha256 of every published result, log and figure.

    python tools/make_manifest.py            write (only ever adds lines; refuses to change or drop one)
    python tools/make_manifest.py --check    exit 1 if a listed file changed or disappeared (additions are fine)

The manifest is the immutability contract for published numbers: new files may be added, listed ones never change.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'results' / 'MANIFEST.sha256'
DIRS = ('results/full', 'logs/full', 'figures')


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def current():
    return {str(p.relative_to(ROOT)): sha(p) for d in DIRS for p in sorted((ROOT / d).rglob('*')) if p.is_file()}


def listed():
    out = {}
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            if line.strip():
                h, name = line.split('  ', 1)
                out[name] = h
    return out


def verify():
    """Problems with the listed files: changed or missing.  New files are not a problem."""
    cur, bad = current(), []
    for name, h in listed().items():
        if name not in cur:
            bad.append(f'removed: {name}')
        elif cur[name] != h:
            bad.append(f'modified: {name}')
    return bad


def write():
    bad = verify()
    if bad:
        sys.exit('refusing to rewrite the manifest:\n' + '\n'.join(bad))
    merged = {**current(), **listed()}
    MANIFEST.write_text(''.join(f'{h}  {n}\n' for n, h in sorted(merged.items())))
    print(f'{MANIFEST.relative_to(ROOT)}: {len(merged)} files')


if __name__ == '__main__':
    if '--check' in sys.argv:
        bad = verify()
        print('\n'.join(bad) or f'manifest ok ({len(listed())} files)')
        sys.exit(1 if bad else 0)
    write()
