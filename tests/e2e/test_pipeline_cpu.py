import json
import subprocess
import sys
from pathlib import Path

import pytest

from moelab import store, train

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.e2e


def test_stub_data_to_site_data(ci_env, f32, ci_cfg):
    for name, extra in (('e2e-dense', {}), ('e2e-moe', dict(ffn='moe', n_experts=16, top_k=4))):
        store.save(f'run_{name}', train.run(ci_cfg(name=name, **extra), verbose=False))
    assert {p.stem for p in store.results_dir().glob('run_*.json')} == {'run_e2e-dense', 'run_e2e-moe'}

    out = ci_env / 'site' / 'data.js'
    env = {**__import__('os').environ, 'PYTHONPATH': str(ROOT)}
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'export_site.py'), 'ci', '--out', str(out)],
                       env=env, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    txt = out.read_text(encoding='utf-8')
    assert txt.startswith('window.MOELAB = ') and txt.rstrip().endswith(';')
    d = json.loads(txt[len('window.MOELAB = '):].rstrip().rstrip(';'))
    assert d['profile'] == 'ci' and set(d['runs']) == {'e2e-dense', 'e2e-moe'}
    for v in d['runs'].values():
        assert v['final_val'] > 0 and v['curve']['tokens']
    assert d['runs']['e2e-moe']['counts']['total'] > d['runs']['e2e-moe']['counts']['active']
