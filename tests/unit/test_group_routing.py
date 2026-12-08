import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from moelab.moe import MoE, MoECfg
from tests.test_moe import reference_moe


def _m(E=8, k=2, **kw):
    torch.manual_seed(0)
    return MoE(16, MoECfg(n_experts=E, top_k=k, d_expert=8, router_init=0.5, **kw), 2)


@pytest.mark.parametrize('kw', [{}, {'score': 'softmax', 'balance': 'aux'}, {'top_k': 3, 'd_shared': 8},
                                {'score': 'softmax', 'top_k': 1, 'norm_topk': False}, {'capacity_factor': 1.0}])
def test_off_is_bit_identical(kw):
    kw = {'n_experts': 8, 'top_k': 2, 'd_expert': 8, 'router_init': 0.5, **kw}
    torch.manual_seed(0)
    a = MoE(16, MoECfg(**kw), 2)
    b = MoE(16, MoECfg(**kw, n_group=0, topk_group=0), 2)
    b.load_state_dict(a.state_dict())
    xf = torch.randn(40, 16)
    for u, v in zip(a.route(xf), b.route(xf)):
        assert torch.equal(u, v)
    x = torch.randn(2, 20, 16)
    assert torch.equal(a(x), b(x))


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 10_000), ng=st.sampled_from([2, 4, 8]), data=st.data())
def test_span_at_most_topk_group(seed, ng, data):
    E = 16
    per = E // ng
    tg = data.draw(st.integers(1, ng))
    k = data.draw(st.integers(1, min(8, tg * per)))
    m = _m(E, k, n_group=ng, topk_group=tg)
    m.bias.data = torch.randn(E) * 0.3
    torch.manual_seed(seed)
    _, _, idx, _ = m.route(torch.randn(30, 16))
    for r in (idx // per).tolist():
        assert len(set(r)) <= tg
    assert all(len(set(r)) == k for r in idx.tolist())


def test_respects_keep_mask():
    m = _m(8, 2, n_group=4, topk_group=2)
    m.keep = torch.tensor([True, True, False, False, True, True, True, True])
    _, _, idx, _ = m.route(torch.randn(50, 16))
    assert not ((idx == 2) | (idx == 3)).any()


def test_worked_example():
    # 8 experts, 4 groups of 2, keep best 2 groups, k=2.  selection scores (s + bias) set via a zero router + bias.
    m = _m(8, 2, n_group=4, topk_group=2, score='sigmoid')
    m.router.data.zero_()                              # scores = 0.5 everywhere, so selection = 0.5 + bias
    m.bias.data = torch.tensor([.9, .0, .5, .5, .8, .7, .1, .1]) - 0.5
    # group scores (top-2 sum): g0 1.4+... compute reference by hand: s=[.9,.0 | .5,.5 | .8,.7 | .1,.1]+0.5
    # sums: g0=.9+.0+1.0=1.9, g1=2.0, g2=2.5, g3=1.2 -> keep g2,g1 ; best two inside: .8,.7 (g2)
    _, _, idx, _ = m.route(torch.randn(3, 16))
    assert (idx.sort(-1).values == torch.tensor([4, 5])).all()
    # with k=3 the third expert comes from g1 (0.5, ties by index) rather than the lone-high g0 expert (.9)
    m2 = _m(8, 3, n_group=4, topk_group=2)
    m2.router.data.zero_()
    m2.bias.data = m.bias.data.clone()
    _, _, idx, _ = m2.route(torch.randn(3, 16))
    assert set(idx[0].tolist()) <= {2, 3, 4, 5} and {4, 5} <= set(idx[0].tolist())


def test_dispatch_equals_reference():
    m = _m(8, 3, n_group=2, topk_group=1)
    x = torch.randn(2, 5, 16)
    assert torch.allclose(m(x), reference_moe(m, x), atol=1e-12)


def test_invalid_configs_rejected():
    with pytest.raises(AssertionError):
        _m(8, 2, n_group=3, topk_group=1)
    with pytest.raises(AssertionError):
        _m(8, 5, n_group=4, topk_group=2)      # 5 > 2*2
    with pytest.raises(AssertionError):
        _m(8, 2, n_group=4, topk_group=5)


def test_group_arms_registered():
    from moelab import experiments
    r = experiments.all_runs()
    names = [f'rt-group-g8-m{m}{s}' for m in (1, 2, 4) for s in ('', '-s1')]
    assert all(n in r for n in names)
    assert r['rt-group-g8-m2-s1']['seed'] == 1 and r['rt-group-g8-m2']['topk_group'] == 2
    # same recipe as the baseline apart from the group fields
    b, g = dict(r['bal-bias']), dict(r['rt-group-g8-m2'])
    for k in ('name', 'save', 'n_group', 'topk_group'):
        b.pop(k, None)
        g.pop(k, None)
    assert b == g
