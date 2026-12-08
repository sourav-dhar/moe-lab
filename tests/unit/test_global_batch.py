import torch
from moelab.moe import MoE, MoECfg, _switch_loss


def _m(w, E=8, k=2):
    c = MoECfg(n_experts=E, top_k=k, d_expert=8, score='softmax', balance='aux', aux_alpha=1.0, seq_aux=0.0,
               aux_window=w)
    return MoE(16, c)


def _inputs(N=32, E=8, k=2, seed=0, req=False):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(N, E, generator=g)
    P = torch.softmax(logits, -1).requires_grad_(req)
    idx = logits.topk(k, -1).indices
    return P, idx


def test_window1_equals_switch_loss():
    m = _m(1)
    P, idx = _inputs()
    a = m.balance_loss(P.log(), P, idx, 4, 8)
    ref = _switch_loss(P.reshape(1, -1, 8), idx.reshape(1, -1, 2), 8, 2)
    assert torch.allclose(a, ref)


def test_window_uses_history_counts():
    m = _m(3)
    m.hist = torch.zeros(2, 8)
    m.hist[0, 0] = 10.
    m.hist[1, 1] = 6.
    P, idx = _inputs(N=4)
    cur = torch.bincount(idx.reshape(-1), minlength=8).float()
    f = (cur + torch.tensor([10., 6, 0, 0, 0, 0, 0, 0])) / (cur.sum() + 16)
    want = 8 * (f * P.mean(0)).sum()
    got = m.balance_loss(P.log(), P, idx, 1, 4)
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.equal(m.hist[1], cur) and m.hist[0, 1] == 6.     # shifted, newest last


def test_window_grad_only_through_P():
    m = _m(4)
    m.hist = torch.rand(3, 8) * 10
    P, idx = _inputs(req=True)
    loss = m.balance_loss(P.log(), P, idx, 4, 8)
    (gP,) = torch.autograd.grad(loss, P)
    assert gP.abs().sum() > 0 and not m.hist.requires_grad


def test_grad_matches_hand_formula():
    m = _m(2)
    old = torch.rand(1, 8) * 5
    m.hist = old.clone()
    P, idx = _inputs(N=16, req=True)
    cur = torch.bincount(idx.reshape(-1), minlength=8).float()
    f = (cur + old[0]) / (cur.sum() + old.sum())
    (gP,) = torch.autograd.grad(m.balance_loss(P.log(), P, idx, 1, 16), P)
    assert torch.allclose(gP, (8 * f / 16).expand(16, 8), atol=1e-6)


def test_no_history_update_in_eval():
    m = _m(3).eval()
    m.hist = torch.rand(2, 8)
    before = m.hist.clone()
    P, idx = _inputs()
    m.balance_loss(P.log(), P, idx, 4, 8)
    assert torch.equal(m.hist, before)


def test_history_not_persistent_and_arms_registered():
    assert 'hist' not in _m(3).state_dict()
    from moelab import arms
    assert set(arms.runs()) >= {'bal-gb-w8', 'bal-gb-w64', 'bal-gb-w8-s1', 'bal-gb-w64-s1'}
    assert arms.waves()['gb']


def test_train_defaults_cover_aux_window():
    from moelab import train
    assert train.DEFAULTS['aux_window'] == 1
