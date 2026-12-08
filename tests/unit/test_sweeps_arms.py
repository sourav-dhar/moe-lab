import pytest
import torch
from moelab import arms, experiments, train
from moelab.arms import sweeps
from moelab.model import GPT
from moelab.moe import MoE, MoECfg


def _model(cfg):
    return GPT(train.model_cfg(train.full_cfg(cfg))).counts()


GRAN = {'8x1024': (8, 1, 1024), '16x512': (16, 2, 512), '32x256': (32, 4, 256),
        '128x64': (128, 16, 64), '256x32': (256, 32, 32)}


def test_names_unique_and_waves():
    r = sweeps.runs()
    w = sweeps.waves()
    assert set(w) == {'gran', 'shared', 'densefirst'}
    for names in w.values():
        assert set(names) <= set(r)
    assert not set(r) & (set(experiments.balance_runs()))
    assert len(experiments.all_runs()) >= len(r)


def test_granularity_arms_match_total_and_active_width():
    r = sweeps.runs()
    for tag, (e, k, d) in GRAN.items():
        for suf in ('', '-s1'):
            c = r[f'gran-{tag}{suf}']
            assert (c['n_experts'], c['top_k'], c['d_expert']) == (e, k, d)
            assert c['n_experts'] * c['d_expert'] == 8192 and c['top_k'] * c['d_expert'] == 1024
            assert c['seed'] == (1 if suf else 0)
    assert r['gran-8x1024']['norm_topk'] is False and r['gran-8x1024']['score'] == 'softmax'


def test_granularity_param_counts_regression():
    r = sweeps.runs()
    base = _model(experiments.balance_runs()['bal-bias-seq'])
    for tag in GRAN:
        n = _model(r[f'gran-{tag}'])
        assert n['ffn_total'] == base['ffn_total']
        assert n['ffn_active'] == base['ffn_active']
        # only the router differs
        assert n['total'] - n['router'] == base['total'] - base['router']


def test_shared_arms_replace_one_routed_slot():
    r = sweeps.runs()
    base = _model(experiments.balance_runs()['bal-bias-seq'])
    for rs in ('2.5', '1'):
        for suf in ('', '-s1'):
            c = r[f'shared-rs{rs}{suf}']
            assert (c['n_experts'], c['top_k'], c['d_shared']) == (63, 7, 128)
            assert c['route_scale'] == float(rs)
            n = _model(c)
            assert n['ffn_total'] == base['ffn_total'] and n['ffn_active'] == base['ffn_active']


@pytest.mark.parametrize('rs,share', [(2.5, 1 / 3.5), (1.0, 0.5)])
def test_shared_weight_share_equals_prediction(rs, share):
    torch.manual_seed(0)
    m = MoE(32, MoECfg(n_experts=15, top_k=3, d_expert=8, d_shared=8, route_scale=rs))
    w = m.route(torch.randn(64, 32))[3]
    routed = w.sum(-1)
    assert torch.allclose(routed, torch.full_like(routed, rs), atol=1e-5)
    assert torch.allclose(1 / (1 + routed), torch.full_like(routed, share), atol=1e-3)


def test_densefirst_active_params_equal_and_layout():
    r = sweeps.runs()
    base = _model(experiments.balance_runs()['bal-bias-seq'])
    layouts = {'df-1': set(range(1, 12)), 'df-3': set(range(3, 12)), 'df-alt': set(range(1, 12, 2))}
    for name, ml in layouts.items():
        for suf in ('', '-s1'):
            c = r[name + suf]
            assert set(c['moe_layers']) == ml
            n = _model(c)
            assert n['ffn_active'] == base['ffn_active'] and n['active'] - n['router'] == base['active'] - base['router']
            assert n['total'] < base['total']
            m = GPT(train.model_cfg(train.full_cfg(c)))
            assert [isinstance(b.ffn, MoE) for b in m.blocks] == [i in ml for i in range(12)]
