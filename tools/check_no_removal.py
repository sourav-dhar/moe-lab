"""Nothing the README or the companion page already shows may disappear.

    python tools/check_no_removal.py [--base origin/main]

Compared with the base branch: README headings, README image links (figures/*.png|gif), and the section ids of
docs/findings.js (the methods of window.MOELAB_TEXT) must all still exist.  Additions are fine.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def headings(md):
    return {re.sub(r'\s+', ' ', m.group(0)).strip() for m in re.finditer(r'^#{1,6} .+$', md, re.M)}


def images(md):
    return set(re.findall(r'<img[^>]*src="([^"]+)"', md)) | set(re.findall(r'!\[[^\]]*\]\(([^)\s]+)', md))


def finding_ids(js):
    return set(re.findall(r'^    (\w+)\(.*?\) \{', js, re.M))


def removed(old, new):
    """{'headings': [...], 'images': [...], 'findings': [...]} that were in `old` but not in `new`."""
    (om, oj), (nm, nj) = old, new
    out = {'headings': headings(om) - headings(nm), 'images': images(om) - images(nm),
           'findings': finding_ids(oj) - finding_ids(nj)}
    return {k: sorted(v) for k, v in out.items() if v}


def git_show(ref, path):
    r = subprocess.run(['git', 'show', f'{ref}:{path}'], cwd=ROOT, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ''


if __name__ == '__main__':
    base = sys.argv[sys.argv.index('--base') + 1] if '--base' in sys.argv else 'origin/main'
    old = (git_show(base, 'README.md'), git_show(base, 'docs/findings.js'))
    new = ((ROOT / 'README.md').read_text(encoding='utf-8'), (ROOT / 'docs' / 'findings.js').read_text(encoding='utf-8'))
    gone = removed(old, new)
    for k, v in gone.items():
        print(f'removed {k}: ' + '; '.join(v))
    print('nothing removed' if not gone else '')
    sys.exit(1 if gone else 0)
