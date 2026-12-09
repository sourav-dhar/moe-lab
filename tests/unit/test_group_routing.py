import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from moelab.moe import MoE, MoECfg
from tests.test_moe import reference_moe


def _m(E=8, k=2, **kw):
    torch.manual_seed(0)
    return MoE(16, MoECfg(n_experts=E, top_k=k, d_expert=8, router_init=0.5, **kw), 2)


def _ref_plain(m, xf):
    """independent pre-change routing: plain top-k of (score + bias), weights from the unbiased scores"""
    c = m.c
    logits = xf @ m.router.t()
    sc = logits.softmax(-1) if c.score == 'softmax' else torch.sigmoid(logits)
    idx = (sc + m.bias).topk(c.top_k, dim=-1).indices
    w = sc.gather(1, idx)
    if c.norm_topk:
        w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
    return idx, w * c.route_scale


@pytest.mark.parametrize('kw', [{}, {'score': 'softmax', 'balance': 'aux'}, {'top_k': 3, 'd_shared': 8},
                                {'score': 'softmax', 'top_k': 1, 'norm_topk': False}, {'capacity_factor': 1.0}])
def test_off_matches_plain_reference(kw):
    kw = {'n_experts': 8, 'top_k': 2, 'd_expert': 8, 'router_init': 0.5, **kw}
    torch.manual_seed(0)
    m = MoE(16, MoECfg(**kw), 2)
    m.bias.data = torch.randn(8) * 0.2
    xf = torch.randn(60, 16)
    _, _, idx, w = m.route(xf)
    ri, rw = _ref_plain(m, xf)
    assert torch.equal(idx, ri) and torch.allclose(w, rw, atol=1e-6)


def _ref_group(m, xf):
    c, E = m.c, m.c.n_experts
    per = E // c.n_group
    sc = torch.sigmoid(xf @ m.router.t()) if c.score == 'sigmoid' else (xf @ m.router.t()).softmax(-1)
    sel = sc + m.bias
    out = []
    for row in sel:
        g = row.view(c.n_group, per).topk(min(2, per)).values.sum(-1)
        keepg = set(g.topk(c.topk_group).indices.tolist())
        r = row.clone()
        for e in range(E):
            if e // per not in keepg:
                r[e] = float('-inf')
        out.append(r.topk(c.top_k).indices)
    return torch.stack(out)


def test_grouped_indices_match_reference_without_keep():
    for seed in range(5):
        m = _m(16, 4, n_group=4, topk_group=2)
        torch.manual_seed(seed)
        m.bias.data = torch.randn(16) * 0.3
        xf = torch.randn(50, 16)
        assert torch.equal(m.route(xf)[2], _ref_group(m, xf))


def test_grouped_weights_are_renormalised_unbiased_scores():
    m = _m(8, 3, n_group=4, topk_group=2)
    m.bias.data = torch.randn(8) * 0.5
    _, sc, idx, w = m.route(torch.randn(20, 16))
    ref = sc.gather(1, idx)
    assert torch.allclose(w, ref / ref.sum(-1, keepdim=True), atol=1e-6)


def test_keep_mask_with_wide_groups_never_picks_masked():
    m = _m(16, 4, n_group=2, topk_group=1)           # 8 experts per group
    m.keep = torch.tensor([True] * 4 + [False] * 4 + [True] * 8)
    _, _, idx, _ = m.route(torch.randn(40, 16))
    assert m.keep[idx].all()
    m.keep = torch.tensor([True] * 2 + [False] * 14)  # only 2 allowed < k=4: must fail loudly
    with pytest.raises(AssertionError):
        m.route(torch.randn(4, 16))


def test_topk_group_without_n_group_rejected():
    with pytest.raises(AssertionError):
        _m(8, 2, n_group=0, topk_group=2)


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
    # selection scores = [.9,.0 | .5,.5 | .8,.7 | .1,.1] + 0.5 offset cancels in ordering; group top-2 sums
    # (without offset): g0=.9, g1=1.0, g2=1.5, g3=.2 -> keep g2,g1; best two inside: .8,.7 (g2)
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
