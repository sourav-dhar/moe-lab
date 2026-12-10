import pytest
import torch
from hypothesis import given, settings, strategies as st

from moelab.moe import MoE, MoECfg, sinkhorn_balance
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)


def layer(E=8, k=2, C=16, seed=0, **kw):
    torch.manual_seed(seed)
    kw = dict(dict(router='sinkhorn', balance='none', seq_aux=0.0, score='softmax', route_scale=1.0), **kw)
    return MoE(C, MoECfg(n_experts=E, top_k=k, d_expert=8, **kw), 1)


def maxvio(idx, E):
    cnt = torch.bincount(idx.reshape(-1), minlength=E).double()
    return float((cnt.max() - cnt.mean()) / cnt.mean())


@settings(deadline=None, max_examples=25)
@given(N=st.integers(16, 64), E=st.sampled_from([2, 4, 8]), seed=st.integers(0, 1000))
def test_marginals_converge(N, E, seed):
    g = torch.Generator().manual_seed(seed)
    S = (torch.randn(N, E, generator=g) * 2).softmax(-1)
    P = sinkhorn_balance(S, 500)
    torch.testing.assert_close(P.sum(1), torch.ones(N), atol=1e-9, rtol=0)           # ends on the row step
    torch.testing.assert_close(P.sum(0), torch.full((E,), N / E), atol=1e-6, rtol=0)


def test_iters_zero_is_identity():
    S = torch.rand(10, 4)
    assert torch.equal(sinkhorn_balance(S, 0), S)


def test_selection_only_weights_from_raw_scores():
    m = layer().train()
    x = torch.randn(64, 16) * 3
    _, scores, idx, w = m.route(x)
    raw = scores.gather(1, idx)
    torch.testing.assert_close(w, raw / raw.sum(-1, keepdim=True))
    plain = scores.topk(2, -1).indices
    assert not torch.equal(idx.sort(-1).values, plain.sort(-1).values)              # balancing changed some choices


def test_eval_is_plain_topk_and_causal():
    m = layer().eval()
    x = torch.randn(3, 8, 16)
    _, scores, idx, _ = m.route(x.reshape(-1, 16))
    assert torch.equal(idx.sort(-1).values, scores.topk(2, -1).indices.sort(-1).values)
    assert_causal(m, x, 3)


def test_iters_zero_equals_plain_topk_in_training():
    m = layer(sinkhorn_iters=0).train()
    _, scores, idx, _ = m.route(torch.randn(50, 16))
    assert torch.equal(idx, scores.topk(2, -1).indices)


def test_maxvio_decreases_with_iterations():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(512, 8, generator=g) + torch.tensor([3., 2., 1., 0, 0, 0, -1, -2])    # skewed towards expert 0
    S = logits.softmax(-1)
    vio = [maxvio(sinkhorn_balance(S, it).topk(2, -1).indices, 8) for it in (0, 1, 4, 16, 64)]
    assert vio[0] > 1.0 and vio[-1] < 0.25 * vio[0] and vio[-1] <= vio[1] <= vio[0], vio


@pytest.mark.parametrize('kw', [dict(n_group=2, topk_group=1), dict(balance='quantile'), dict(balance='quantile_oracle')])
def test_incompatible_combos_rejected(kw):
    with pytest.raises(ValueError):
        layer(**kw)


def test_unknown_router_rejected():
    with pytest.raises(ValueError):
        MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, router='nope'), 1)


@pytest.mark.parametrize('kw', [dict(), dict(score='softmax', balance='aux'), dict(balance='none', score='softmax'),
                                dict(balance='quantile'), dict(n_group=2, topk_group=1)])
def test_defaults_bit_identical(kw):
    """sinkhorn_iters is inert unless router='sinkhorn'."""
    kw = dict(dict(n_experts=8, top_k=2, d_expert=8), **kw)
    torch.manual_seed(0)
    a = MoE(16, MoECfg(**kw), 1)
    torch.manual_seed(0)
    b = MoE(16, MoECfg(**kw, sinkhorn_iters=99), 1)
    x = torch.randn(2, 6, 16)
    assert MoECfg().router == 'learned' and MoECfg().sinkhorn_iters == 8
    assert torch.equal(a(x), b(x))


def test_arms_registered():
    from moelab import arms, experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    assert arms.waves()['sinkhorn'] == ['rt-sinkhorn', 'rt-sinkhorn-s1']
    c = dict(DEFAULTS, **r['rt-sinkhorn'])
    mc = model_cfg(c).moe
    assert (mc.router, mc.balance, mc.score, mc.sinkhorn_iters) == ('sinkhorn', 'none', 'softmax', 8)
    assert dict(DEFAULTS, **r['rt-sinkhorn-s1'])['seed'] == 1
