"""The editorial page and README art stay reproducible, self-hosted and consistent with the README's numbers."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / 'docs'
HTML = (DOCS / 'index.html').read_text(encoding='utf-8')
README = (ROOT / 'README.md').read_text(encoding='utf-8')


def test_headline_stats_are_in_the_readme():
    stats = re.findall(r'<div class="stat"><b>([^<]+)</b>', HTML)
    assert len(stats) == 4
    for s in stats:
        assert s.replace('\u2212', '-') in README, f'headline stat {s} is not stated in the README'


def test_explainers_are_up_to_date():
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'make_explainers.py'), '--check'], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, 'docs/index.html explainers are stale: run `python tools/make_explainers.py`'


def test_no_external_fonts_and_local_assets_exist():
    assert 'fonts.googleapis' not in HTML and 'fonts.gstatic' not in HTML
    for ref in re.findall(r'(?:src|href|poster)="((?!https?:|#|data:|mailto:)[^"]+)"', HTML):
        assert (DOCS / ref).exists(), f'docs/index.html references a missing file: {ref}'
    css = (DOCS / 'editorial.css').read_text(encoding='utf-8')
    for ref in re.findall(r'url\(([^)]+)\)', css):
        assert (DOCS / ref.strip('"\'')).exists(), ref
    lic = (DOCS / 'fonts' / 'LICENSES.md').read_text(encoding='utf-8')
    for f in (DOCS / 'fonts').glob('*.woff2'):
        family = 'newsreader' if f.name.startswith('newsreader') else 'ibm plex'
        assert family in lic.lower() and 'SIL Open Font License' in lic, f.name


def test_readme_art_exists_and_assets_are_small():
    for ref in re.findall(r'(?:src|srcset)="(docs/(?:art|media)/[^"]+)"', README):
        assert (ROOT / ref).exists(), ref
    new = [p for d in ('media', 'fonts', 'art') for p in (DOCS / d).glob('*') if p.is_file()] + [ROOT / 'figures' / 'motion_balancers.gif']
    assert sum(p.stat().st_size for p in new) < 12 * 2**20


def test_reduced_motion_is_honoured():
    css = (DOCS / 'editorial.css').read_text(encoding='utf-8')
    assert 'prefers-reduced-motion' in css and 'prefers-reduced-motion' in (DOCS / 'editorial.js').read_text(encoding='utf-8')
