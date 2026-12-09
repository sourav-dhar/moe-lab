"""CPU tests for the serving studies: exact reproduction at k'=K, quantiser error bounds, replay determinism."""
import numpy as np
import pytest
import torch

from moelab import serving_study as ss
from moelab.model import GPT, ModelCfg
from moelab.moe import MoECfg


def tiny(score='sigmoid', K=4, fp32=True):
    c = ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn='moe', d_ff=64,
                 moe=MoECfg(n_experts=16, top_k=K, d_expert=32, score=score, balance='bias', seq_aux=0.0,
                            router_init=0.5, router_fp32=fp32, route_scale=1.0))
    torch.manual_seed(0)
    m = GPT(c).double().eval()
    for b in m.moes():
        b.bias.copy_(torch.randn(16) * 0.01)
    return m


def data(n=4, T=16):
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, 97, (n, T), generator=g)
    return x, torch.roll(x, -1, 1)


@pytest.mark.parametrize('score', ['sigmoid', 'softmax'])
def test_k_equals_K_reproduces_baseline_exactly(score):
    m = tiny(score)
    x, y = data()
    with torch.no_grad():
        base = m(x, y).item()
        with ss.patched(m, k_serve=4, denom='renorm'):
            assert m(x, y).item() == base                                 # bit-identical, not just close


@pytest.mark.parametrize('denom', ss.DENOMS)
def test_full_k_all_denominators_agree_when_normalised(denom):
    # at k'=K, orig_mass == renorm (same sum); 'none' differs unless scores sum to 1
    m = tiny('sigmoid')
    x, y = data()
    with torch.no_grad():
        base = m(x, y).item()
        with ss.patched(m, k_serve=4, denom=denom):
            v = m(x, y).item()
    if denom in ('renorm', 'orig_mass'):
        assert v == pytest.approx(base, abs=1e-12)
    else:
        assert v != base


def test_denominators_differ_for_small_k_and_weights_sum():
    m = tiny('softmax')
    xf = torch.randn(50, 32).double()
    mo = m.moes()[0]
    _, sc, i4, _ = ss.serve_route(mo, xf, k_serve=4)
    _, _, i2, w_r = ss.serve_route(mo, xf, k_serve=2, denom='renorm')
    _, _, _, w_o = ss.serve_route(mo, xf, k_serve=2, denom='orig_mass')
    _, _, _, w_n = ss.serve_route(mo, xf, k_serve=2, denom='none')
    assert torch.equal(i2, i4[:, :2])
    assert torch.allclose(w_r.sum(-1), torch.ones(50).double())
    assert (w_o.sum(-1) <= 1 + 1e-12).all() and (w_o.sum(-1) < w_r.sum(-1)).any()
    assert torch.allclose(w_n, sc.gather(1, i2))


@pytest.mark.parametrize('scheme', ['int8', 'int4', 'mxfp4'])
def test_quantiser_error_bound_and_idempotence(scheme):
    torch.manual_seed(0)
    w = torch.randn(3, 64, 40) * torch.rand(3, 64, 1) * 5
    q = ss.fake_quant(w, scheme, dim=1, group=32)
    assert q.shape == w.shape
    g = ss._groups(w, 1, 32)
    err = ss._groups(q - w, 1, 32).abs().amax(-1)
    amax = g.abs().amax(-1)
    lim = torch.tensor(np.vectorize(lambda a: ss.bound(scheme, a))(amax.numpy().astype(np.float64)))
    assert (err.double() <= lim + 1e-7).all()
    assert torch.allclose(ss.fake_quant(q, scheme, dim=1, group=32), q, atol=1e-6)       # idempotent
    assert (ss.fake_quant(torch.zeros(1, 32), scheme, dim=1) == 0).all()


def test_quantiser_error_ordering_and_grid():
    w = torch.randn(8, 128)
    e = {s: (ss.fake_quant(w, s, dim=1) - w).norm() for s in ('int8', 'int4', 'mxfp4')}
    assert e['int8'] < e['int4'] and e['int8'] < e['mxfp4']
    q = ss.fake_quant(w, 'mxfp4', dim=1)
    g = ss._groups(w, 1, 32)
    s = torch.exp2(torch.floor(torch.log2(g.abs().amax(-1, keepdim=True))) - 2)
    r = (ss._groups(q, 1, 32).abs() / s).flatten()
    assert all(any(abs(v - gv) < 1e-4 for gv in ss.FP4_GRID.tolist()) for v in r[:200].tolist())


def test_quantise_model_touches_only_requested_weights():
    m = tiny()
    att0, rt0 = m.blocks[0].qkv.weight.clone(), m.moes()[0].router.clone()
    gu0 = m.moes()[0].w_gu.clone()
    ss.quantise_model(m, 'int4', attention=False)
    assert torch.equal(m.blocks[0].qkv.weight, att0) and torch.equal(m.moes()[0].router, rt0)
    assert not torch.equal(m.moes()[0].w_gu, gu0)
    ss.quantise_model(m, 'int4', attention=True)
    assert not torch.equal(m.blocks[0].qkv.weight, att0)


def test_replay_gives_zero_flips_and_identical_output():
    m = tiny('sigmoid', fp32=True)
    x, y = data(6, 16)
    rec = [[] for _ in m.moes()]
    moes = m.moes()
    for l, mo in enumerate(moes):                                          # reference run, recording used indices
        mo.route = (lambda xf, mo=mo, l=l: ss.serve_route(mo, xf, layer=l, record=rec[l]))
    with torch.no_grad():
        ref = m(x, y).item()
    for mo in moes:
        del mo.__dict__['route']
    ref_idx = [torch.cat([u for u, _ in r]) for r in rec]
    # a second run with a different batch split and forced indices (both runs use the fp32 router)
    rec2 = [[] for _ in moes]
    rp = ss.Replay(ref_idx)
    for l, mo in enumerate(moes):
        mo.route = (lambda xf, mo=mo, l=l: ss.serve_route(mo, xf, layer=l, replay=rp, record=rec2[l]))
    with torch.no_grad():
        l2 = sum(m(x[i:i + 2], y[i:i + 2]).item() for i in range(0, 6, 2)) / 3
    for mo in moes:
        del mo.__dict__['route']
    used2 = [torch.cat([u for u, _ in r]) for r in rec2]
    for a, b in zip(ref_idx, used2):
        assert ss.flip_fraction(a, b) == 0.0
        assert torch.equal(a, b)
    assert l2 == pytest.approx(ref, abs=1e-5)


def test_spearman_averages_ties_and_matches_scipy_formula():
    assert ss._rank([3, 1, 1, 2]).tolist() == [3.0, 0.5, 0.5, 2.0]
    assert ss._spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert ss._spearman([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)


def test_serve_route_rejects_keep_mask():
    m = tiny()
    mo = m.moes()[0]
    mo.keep = torch.ones(16, dtype=torch.bool)
    with pytest.raises(AssertionError):
        ss.serve_route(mo, torch.randn(4, 32).double())


def test_mxfp4_tie_goes_to_smaller_magnitude():
    # group absmax 6 -> scale 2^(2-2)=1; 2.5 is exactly between grid points 2 and 3 -> 2 (smaller)
    w = torch.zeros(1, 32); w[0, 0] = 6.0; w[0, 1] = 2.5
    q = ss.fake_quant(w, 'mxfp4', dim=1)
    assert q[0, 1].item() == 2.0


def test_eval_args_follow_stored_config():
    assert ss._eval_args({'eval_batch': 16, 'final_eval_tokens': 2_097_152, 'seq': 1024}) == (2048, 16)
    assert ss._eval_args({'eval_batch': 8, 'final_eval_tokens': 1000, 'seq': 1024}) == (8, 8)


def test_flip_fraction_basics():
    a = torch.tensor([[1, 2], [3, 4]])
    assert ss.flip_fraction(a, a) == 0.0
    assert ss.flip_fraction(a, torch.tensor([[2, 1], [3, 5]])) == 0.5
