"""The moe-lab skill: frontmatter, scripts, wave registry coverage, replicate.sh guards, CPU rehearsal."""
import os
import re
import stat
import subprocess
import sys
import textwrap
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SK = ROOT / 'skills' / 'moe-lab'
SCRIPTS = ['replicate.sh', 'list-studies.py', 'estimate.py', 'rehearse.py']
sys.path.insert(0, str(SK / 'scripts'))


def sh(args, env_extra=None, **kw):
    env = {**os.environ, 'PYTHON': sys.executable, 'PYTHONPATH': str(ROOT), **(env_extra or {})}
    return subprocess.run(args, capture_output=True, text=True, cwd=ROOT, env=env, **kw)


def test_frontmatter():
    t = (SK / 'SKILL.md').read_text(encoding='utf-8')
    m = re.match(r'---\nname: (.+)\ndescription: (.+)\n---\n', t)
    assert m, 'SKILL.md needs name and one-line description frontmatter'
    assert m.group(1) == 'moe-lab' and m.group(2).startswith('Use when')
    assert len(m.group(2)) < 1024


@pytest.mark.parametrize('name', SCRIPTS)
def test_scripts_exist_and_are_executable(name):
    p = SK / 'scripts' / name
    assert p.is_file() and p.stat().st_mode & stat.S_IXUSR


def test_references_and_readme_exist_without_local_paths():
    for f in ('STUDIES.md', 'PASS_RULE.md', 'ADDING_A_TECHNIQUE.md', 'TROUBLESHOOTING.md'):
        assert (SK / 'references' / f).is_file()
    for p in list(SK.rglob('*.md')) + list(SK.rglob('*.sh')) + list(SK.rglob('*.py')):
        assert '/Users/' not in p.read_text(encoding='utf-8'), p


def test_list_studies_covers_every_wave_and_arm_names_unique():
    import _lib
    from moelab import arms
    out = sh([sys.executable, str(SK / 'scripts' / 'list-studies.py')])
    assert out.returncode == 0, out.stderr
    ws = _lib.waves()
    for w, names in ws.items():
        row = next(line for line in out.stdout.splitlines() if line.split()[:1] == [w])
        assert str(len(names)) in row.split()
    mod_runs = [n for m in arms._modules() if hasattr(m, 'runs') for n in m.runs()]
    assert len(mod_runs) == len(set(mod_runs)) and set(mod_runs) <= set(_lib.all_runs())
    assert set(arms.waves()) <= set(ws)
    md = (SK / 'references' / 'STUDIES.md').read_text(encoding='utf-8')
    assert all(f'`{w}`' in md for w in ws), 'regenerate STUDIES.md with list-studies.py --markdown'
    for info in _lib.INFO.values():
        assert not info[2] or (ROOT / 'docs' / 'learn' / info[2]).is_file()


@pytest.fixture
def modal_shim(tmp_path):
    """A `modal` that fails the test if anything calls it."""
    b, marker = tmp_path / 'bin', tmp_path / 'modal_called'
    b.mkdir()
    shim = b / 'modal'
    shim.write_text(f'#!/bin/sh\necho "$@" > {marker}\nexit 99\n')
    shim.chmod(0o755)
    return dict(PATH=f'{b}:{os.environ["PATH"]}', MOELAB_RESULTS=str(tmp_path / 'res')), marker


def test_dry_run_prints_plan_without_modal(modal_shim):
    env, marker = modal_shim
    r = sh(['bash', str(SK / 'scripts' / 'replicate.sh'), 'hash', '--dry-run'], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'rt-hash' in r.stdout and 'estimated $' in r.stdout and 'dry-run' in r.stdout
    assert not marker.exists()


def test_over_cap_is_refused(modal_shim):
    env, marker = modal_shim
    r = sh(['bash', str(SK / 'scripts' / 'replicate.sh'), 'hash', '--dry-run', '--max-usd', '0.01'], env)
    assert r.returncode == 1 and 'REFUSED: estimate above --max-usd' in r.stdout
    assert not marker.exists()


def test_name_collision_is_refused(modal_shim, tmp_path):
    env, marker = modal_shim
    d = tmp_path / 'res' / 'full'
    d.mkdir(parents=True)
    (d / 'run_rt-hash.json').write_text('{}')
    r = sh(['bash', str(SK / 'scripts' / 'replicate.sh'), 'hash'], env)
    assert r.returncode == 1 and 'name collision' in r.stdout and 'rt-hash' in r.stdout
    assert not marker.exists()


def test_unknown_wave_is_refused(modal_shim):
    env, _ = modal_shim
    r = sh(['bash', str(SK / 'scripts' / 'replicate.sh'), 'nope', '--dry-run'], env)
    assert r.returncode == 1 and 'unknown' in r.stdout


def test_toy_example_in_docs_is_valid(tmp_path):
    from moelab import experiments
    doc = (SK / 'references' / 'ADDING_A_TECHNIQUE.md').read_text(encoding='utf-8')
    code, test = re.findall(r'```python\n(.*?)```', doc, re.S)[:2]
    toy = types.ModuleType('moelab.arms.toy')
    exec(code, toy.__dict__)
    ns = {}
    exec(textwrap.dedent(test), ns)
    ns['test_toy_arm'](toy)
    assert set(toy.runs()) & set(experiments.all_runs()) == set()      # names are new
    assert toy.waves()['toy'] == list(toy.runs())


@pytest.mark.e2e
def test_rehearse_runs_on_cpu_under_90s():
    t = time.time()
    r = sh(['bash', str(SK / 'scripts' / 'replicate.sh'), '--rehearse'], timeout=90)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'zero Modal calls' in r.stdout and time.time() - t < 90
