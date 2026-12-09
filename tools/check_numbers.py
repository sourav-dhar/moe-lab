"""README numbers == results JSON.

    python tools/check_numbers.py

docs/claims.yaml lists numbers quoted in README.md with the results file and key behind each.  For every claim the
README must contain the text, and prefix + format(value * scale, fmt) + suffix must equal that text.
"""
import glob
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def dig(obj, key):
    for part in key.split('.'):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def value(c):
    if 'list_file' in c:       # pinned set of files: later runs must not change a claim about the original study
        files = [str(ROOT / f) for f in (ROOT / c['list_file']).read_text().split() if f]
        if c['agg'] == 'count':
            return len(files)
        return sum(dig(json.loads(Path(f).read_text()), c['key']) for f in files)
    if 'glob' in c:
        files = sorted(glob.glob(str(ROOT / c['glob'])))
        if c['agg'] == 'count':
            return len(files)
        return sum(dig(json.loads(Path(f).read_text()), c['key']) for f in files)
    return dig(json.loads((ROOT / c['file']).read_text()), c['key'])


def shown(c):
    v = value(c) * c.get('scale', 1)
    v = int(v) if c['fmt'] == 'd' else v
    return c.get('prefix', '') + format(v, c['fmt']) + c.get('suffix', '')


def check(readme=None, claims=None):
    readme = readme if readme is not None else (ROOT / 'README.md').read_text(encoding='utf-8')
    claims = claims if claims is not None else yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    bad = []
    for c in claims:
        if c['text'] not in readme:
            bad.append(f"{c['id']}: README does not contain {c['text']!r}")
        try:
            got = shown(c)
        except (KeyError, IndexError, FileNotFoundError) as e:
            bad.append(f"{c['id']}: cannot read {c.get('file') or c.get('glob')}: {e!r}")
            continue
        if got != c['text']:
            bad.append(f"{c['id']}: results give {got!r}, README says {c['text']!r}")
    return bad


if __name__ == '__main__':
    n = len(yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims'])
    bad = check()
    print('\n'.join(bad) or f'{n} README numbers match the results')
    sys.exit(1 if bad else 0)
