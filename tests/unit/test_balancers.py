import pytest
import torch

from moelab import experiments, train
from moelab.arms import shootout
from moelab.moe import MoE, MoECfg


def _m(E=16, k=2, C=16, **kw):
    torch.manual_seed(0)
    return MoE(C, MoECfg(n_experts=E, top_k=k, d_expert=8, router_init=0.5, **kw), 2)


def _x(N=2048, C=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(1, N, C, generator=g)


def _vio(idx, E):
    c = torch.bincount(idx.reshape(-1), minlength=E).float()
    return float((c.max() - c.mean()) / c.mean()), int(c.min())


def test_quantile_balances_a_skewed_batch():
    plain = _m(balance='none', seq_aux=0.0)
    q = _m(balance='quantile', seq_aux=0.0)
    with torch.no_grad():
        plain.router.add_(torch.randn(16, 1) * 0.0 + torch.linspace(-1, 1, 16)[:, None] * 0.5)
        q.router.copy_(plain.router)
    x = _x().reshape(-1, 16)
    v0, _ = _vio(plain.route(x)[2], 16)
    v1, mn = _vio(q.route(x)[2], 16)
    assert v0 > 0.5
    assert v1 < 0.05 and mn > 0           # exact up to the finite alternating solve; residual measured, not assumed


def test_quantile_weights_use_unshifted_scores():
    q = _m(balance='quantile', seq_aux=0.0)
    x = _x(256).reshape(-1, 16)
    _, scores, idx, w = q.route(x)
    ref = scores.gather(1, idx)
    ref = ref / ref.sum(-1, keepdim=True)
    assert torch.allclose(w, ref, atol=1e-6)


def test_quantile_ema_smooths_thresholds():
    a = _m(balance='quantile', seq_aux=0.0, quantile_ema=0.9)
    x1, x2 = _x(512, seed=1).reshape(-1, 16), _x(512, seed=2).reshape(-1, 16)
    a.route(x1); b1 = a.bias.clone()
    a.route(x2); b2 = a.bias.clone()
    assert b1.abs().max() > 0
    c = _m(balance='quantile', seq_aux=0.0, quantile_ema=0.0)
    c.route(x1); c.route(x2)
    assert not torch.allclose(b2, c.bias)        # EMA keeps memory of batch 1


def test_quantile_eval_uses_stored_thresholds_and_does_not_move_them():
    q = _m(balance='quantile', seq_aux=0.0)
    q.route(_x(512).reshape(-1, 16))
    b = q.bias.clone()
    q.eval()
    q.route(_x(512, seed=5).reshape(-1, 16))
    assert torch.equal(q.bias, b)


def test_linear_bias_step_proportional_to_error():
    m = _m(balance='bias', bias_update='linear', bias_gamma=0.01)
    m.step_counts.copy_(torch.tensor([30.] + [10.] * 15))
    mean = m.step_counts.mean()
    m.update_bias()
    exp = 0.01 * (mean - torch.tensor([30.] + [10.] * 15)) / mean
    assert torch.allclose(m.bias, exp, atol=1e-7)
    s = _m(balance='bias', bias_gamma=0.01)
    s.step_counts.copy_(torch.tensor([30.] + [10.] * 15))
    s.update_bias()
    assert s.bias[0] == pytest.approx(-0.01) and s.bias[1] == pytest.approx(0.01)   # default is still sign


def test_forced_even_is_even_and_router_gets_no_gradient():
    m = _m(balance='none', seq_aux=0.0, force_even=True)
    x = _x(4096).reshape(-1, 16)
    v, mn = _vio(m.route(x)[2], 16)
    assert v < 0.15 and mn > 0
    y = m(_x(256).requires_grad_())
    y.sum().backward()
    assert m.router.grad is None or float(m.router.grad.abs().sum()) == 0


def test_defaults_off_bit_identical():
    a, b = _m(), _m()
    x = _x(128).reshape(-1, 16)
    ra, rb = a.route(x), b.route(x)
    assert all(torch.equal(p, q) for p, q in zip(ra, rb))
    c = MoECfg()
    assert (c.bias_update, c.force_even, c.quantile_ema) == ('sign', False, 0.0)


def test_unknown_options_rejected():
    with pytest.raises(ValueError):
        _m(bias_update='nope')


def test_arms_registered():
    r = shootout.runs()
    want = {f'sh-{n}{s}' for n in ('quantile', 'quantile-ema', 'linear-bias', 'aux-sigmoid', 'zloss-softmax')
            for s in ('', '-s1')} | {'sh-forced-even'}
    assert set(r) == want
    assert set(shootout.waves()['shootout']) == want
    assert not set(r) & set(experiments.balance_runs())
    assert r['sh-quantile']['balance'] == 'quantile' and r['sh-forced-even']['force_even'] is True
    assert r['sh-quantile-s1']['seed'] == 1 and r['sh-quantile']['tokens'] == 30_000_000
    for cfg in r.values():
        assert set(cfg) <= set(train.DEFAULTS) | {'name'}
