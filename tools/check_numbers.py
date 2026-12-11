"""README numbers == results JSON.

    python tools/check_numbers.py

docs/claims.yaml lists numbers quoted in README.md with the results file and key behind each.  For every claim the
README must contain the text, and prefix + format(value * scale, fmt) + suffix must equal that text.

A text shorter than SHORT characters (such as '2' or '30.0') occurs everywhere by chance, so it must name a `context`:
a README heading line (starts with '#'; the claim must occur in that section) or any other anchor string (the claim must
occur as a stand-alone token inside the anchor itself, a phrase quoted from the README; an anchor starting with '|' is
a table-row label and the whole row counts).  Longer texts need no context
and behave as before.
"""
import glob
import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHORT = 4
LEGACY = ('p2-', 'p2b-')   # short claims added before the context rule (phases 2a and 2b); every newer one needs a context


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


def context_text(readme, anchor):
    """The README text a short claim must sit in: the section under a heading, or the lines containing an anchor."""
    lines = readme.split('\n')
    if anchor.startswith('#'):
        level = len(anchor) - len(anchor.lstrip('#'))
        for i, ln in enumerate(lines):
            if ln.strip() == anchor.strip():
                out = []
                for nxt in lines[i + 1:]:
                    m = re.match(r'(#+) ', nxt)
                    if m and len(m.group(1)) <= level:
                        break
                    out.append(nxt)
                return '\n'.join(out)
        return ''
    if anchor.startswith('|'):
        return '\n'.join(ln for ln in lines if anchor in ln)
    return anchor if anchor in readme else ''


def in_context(readme, c):
    ctx = context_text(readme, c['context'])
    return re.search(r'(?<![\w.+\-])' + re.escape(c['text']) + r'(?![\w.])', ctx) is not None


def check(readme=None, claims=None):
    readme = readme if readme is not None else (ROOT / 'README.md').read_text(encoding='utf-8').replace('\\$', '$')
    claims = claims if claims is not None else yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    bad = []
    for c in claims:
        if c['text'] not in readme:
            bad.append(f"{c['id']}: README does not contain {c['text']!r}")
        elif len(c['text']) < SHORT:
            if not c.get('context'):
                if c['id'].startswith(LEGACY):
                    continue
                bad.append(f"{c['id']}: short claim {c['text']!r} needs a `context`")
            elif not in_context(readme, c):
                bad.append(f"{c['id']}: {c['text']!r} not found in context {c['context']!r}")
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
