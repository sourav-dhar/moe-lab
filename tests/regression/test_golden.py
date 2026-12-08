import json
import re
import sys
from pathlib import Path

import pytest
import torch

from moelab import train
from moelab.model import GPT

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.regression


def counts(**kw):
    with torch.device('meta'):
        return GPT(train.model_cfg(train.full_cfg(kw))).counts()


def test_dense_parameter_counts():
    c = counts()
    assert 21.0e6 <= c['non_embedding_total'] <= 21.5e6
    assert c['total'] == c['active']


def test_moe_parameter_counts():
    c = counts(ffn='moe', n_experts=64, top_k=8, d_expert=128)
    assert round(c['total'] / 1e6, 1) == 139.9 and round(c['active'] / 1e6, 1) == 40.9
    assert round(counts(ffn='moe', n_experts=8, top_k=1, d_expert=1024)['total'] / 1e6, 1) == 139.7
    assert round(counts(ffn='moe', n_experts=60, top_k=4, d_expert=128, d_shared=512)['total'] / 1e6, 1) == 139.9
    assert round(counts(d_ff=8192)['total'] / 1e6, 1) == 139.7


def test_step0_seam_losses_match_readme():
    readme = (ROOT / 'README.md').read_text(encoding='utf-8')
    sec = readme.split('## 2 · The seam')[1].split('### What I learned')[0]     # the seam table
    checked = 0
    for line in sec.splitlines():
        m = re.match(r'\| `(up-[\w-]+)` \|[^|]*\| ([\d.]+) \|', line)
        if not m:
            continue
        name, quoted = m.groups()
        r = json.loads((ROOT / 'results' / 'full' / f'run_{name}.json').read_text())
        assert r['seam']['step'][0] == 0
        assert f"{r['seam']['val'][0]:.4f}" == quoted, name
        checked += 1
    assert checked >= 6


def test_bias_trace_matches_golden():
    sys.path.insert(0, str(ROOT / 'tools'))
    import make_golden
    gold = json.loads((ROOT / 'tests' / 'golden' / 'bias_trace.json').read_text())
    got = make_golden.trace()
    assert len(got) == len(gold) == 5
    for g, x in zip(gold, got):
        assert x['maxvio'] == pytest.approx(g['maxvio'], abs=1e-8)
        assert x['bias'] == pytest.approx(g['bias'], abs=1e-8)
    assert any(any(b != 0 for b in s['bias']) for s in got)      # the balancer actually moved


def test_results_manifest_intact():
    sys.path.insert(0, str(ROOT / 'tools'))
    import make_manifest
    assert make_manifest.verify() == []
