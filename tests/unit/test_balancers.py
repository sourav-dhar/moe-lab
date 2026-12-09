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


def _skew(m, ref):
    with torch.no_grad():
        ref.router.add_(torch.linspace(-1, 1, 16)[:, None] * 1.0)
        m.router.copy_(ref.router)


def test_quantile_oracle_balances_a_skewed_batch():
    plain = _m(balance='none', seq_aux=0.0)
    q = _m(balance='quantile_oracle', seq_aux=0.0)
    _skew(q, plain)
    x = _x().reshape(-1, 16)
    v0, _ = _vio(plain.route(x)[2], 16)
    v1, mn = _vio(q.route(x)[2], 16)
    assert v0 > 0.5
    assert v1 < 0.05 and mn > 0           # same-batch solve: exact up to the finite alternation; residual measured


def test_quantile_lagged_is_causal_and_balances_over_steps():
    plain = _m(balance='none', seq_aux=0.0)
    q = _m(balance='quantile', seq_aux=0.0)
    _skew(q, plain)
    x = _x().reshape(-1, 16)
    assert torch.equal(q.route(x)[2], plain.route(x)[2])       # step 1 selects with the zero bias: no same-batch solve
    v_first, _ = _vio(plain.route(x)[2], 16)
    for _ in range(30):
        i = q.route(x)[2]
    v, mn = _vio(i, 16)
    assert v < v_first / 2 and mn > 0
    # causality: a token's route does not depend on the other tokens of the batch
    q2 = _m(balance='quantile', seq_aux=0.0)
    q2.router.data.copy_(q.router)
    q.bias.zero_()
    x2 = x.clone(); x2[1:] = _x(2048, seed=9).reshape(-1, 16)[1:]
    assert torch.equal(q.route(x)[2][0], q2.route(x2)[2][0])


def test_oracle_is_not_causal():
    q = _m(balance='quantile_oracle', seq_aux=0.0)
    x = _x(512).reshape(-1, 16)
    x2 = x.clone(); x2[1:] = _x(512, seed=9).reshape(-1, 16)[1:]
    q2 = _m(balance='quantile_oracle', seq_aux=0.0)
    r1, r2 = q.route(x)[2], q2.route(x2)[2]
    assert q.bias.abs().max() > 0 and not torch.allclose(q.bias, q2.bias)   # the solve depends on the whole batch


@pytest.mark.parametrize('mode', ['quantile', 'quantile_oracle'])
def test_quantile_weights_use_unshifted_scores(mode):
    q = _m(balance=mode, seq_aux=0.0)
    x = _x(256).reshape(-1, 16)
    q.route(x)
    assert q.bias.abs().max() > 0                              # a threshold shift is in force for the next route
    _, scores, idx, w = q.route(x)
    plain_idx = scores.topk(2, dim=-1).indices
    assert not torch.equal(idx.sort(-1).values, plain_idx.sort(-1).values)    # the shift changed the selection
    ref = scores.gather(1, idx)
    ref = ref / ref.sum(-1, keepdim=True)
    assert torch.allclose(w, ref, atol=1e-6)


def test_quantile_ema_pins_exact_formula():
    from moelab.moe import quantile_bias
    a = _m(balance='quantile', seq_aux=0.0, quantile_ema=0.9)
    x1, x2 = _x(512, seed=1).reshape(-1, 16), _x(512, seed=2).reshape(-1, 16)
    s1 = a.route(x1)[1]
    b1 = -quantile_bias(s1, 2, 1, torch.zeros(16))
    b1 = b1 - b1.mean()
    assert torch.allclose(a.bias, b1, atol=1e-6)               # seeded with the first solve, not 0.1 * solve
    s2 = a.route(x2)[1]
    raw = -quantile_bias(s2, 2, 1, -b1)
    exp = 0.9 * b1 + 0.1 * raw
    assert torch.allclose(a.bias, exp - exp.mean(), atol=1e-6)


def test_quantile_oracle_ema_seeded_then_smoothed():
    from moelab.moe import quantile_bias
    a = _m(balance='quantile_oracle', seq_aux=0.0, quantile_ema=0.9)
    x1, x2 = _x(512, seed=1).reshape(-1, 16), _x(512, seed=2).reshape(-1, 16)
    s1 = a.route(x1)[1]
    b1 = -quantile_bias(s1, 2, 20)
    assert torch.allclose(a.bias, b1 - b1.mean(), atol=1e-6)
    s2 = a.route(x2)[1]
    exp = 0.9 * (b1 - b1.mean()) + 0.1 * -quantile_bias(s2, 2, 20)
    assert torch.allclose(a.bias, exp - exp.mean(), atol=1e-6)


@pytest.mark.parametrize('mode', ['quantile', 'quantile_oracle'])
def test_quantile_eval_uses_stored_thresholds_and_does_not_move_them(mode):
    q = _m(balance=mode, seq_aux=0.0)
    q.route(_x(512).reshape(-1, 16))
    b = q.bias.clone()
    q.eval()
    q.route(_x(512, seed=5).reshape(-1, 16))
    assert torch.equal(q.bias, b)


@pytest.mark.parametrize('mode', ['quantile', 'quantile_oracle'])
def test_thresholds_survive_state_dict_round_trip(mode):
    q = _m(balance=mode, seq_aux=0.0)
    for s in (1, 2, 3):
        q.route(_x(512, seed=s).reshape(-1, 16))
    assert q.bias.abs().max() > 0
    r = _m(balance=mode, seq_aux=0.0)
    r.load_state_dict(q.state_dict())
    assert torch.equal(r.bias, q.bias)
    q.eval(); r.eval()
    x = _x(256, seed=7).reshape(-1, 16)
    assert torch.equal(q.route(x)[2], r.route(x)[2])


def test_invalid_combinations_rejected():
    with pytest.raises(ValueError):
        _m(balance='quantile', router='hash')
    with pytest.raises(ValueError):
        _m(balance='quantile_oracle', n_group=4, topk_group=2)
    with pytest.raises(ValueError):
        _m(force_even=True, router='hash')
    with pytest.raises(ValueError):
        _m(balance='quantile-lag')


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


def test_linear_bias_error_is_unclamped_and_bounded_by_E_minus_1():
    m = _m(balance='bias', bias_update='linear', bias_gamma=1.0)
    m.step_counts.copy_(torch.tensor([160.] + [0.] * 15))
    m.update_bias()
    assert m.bias[0].item() == pytest.approx(-15.0)           # documented: error reaches -(E-1) for one hot expert


def test_forced_even_is_even_in_expectation_and_router_gets_no_gradient():
    m = _m(balance='none', seq_aux=0.0, force_even=True)
    x = _x(4096).reshape(-1, 16)
    v, mn = _vio(m.route(x)[2], 16)
    assert v < 0.15 and mn > 0
    y = m(_x(256).requires_grad_())
    y.sum().backward()
    assert m.router.grad is None or float(m.router.grad.abs().sum()) == 0


def test_defaults_match_independent_reference_router():
    m = _m()
    x = _x(128).reshape(-1, 16)
    _, scores, idx, w = m.route(x)
    ref = torch.sigmoid(x @ m.router.t())                    # sigmoid scores, no bias, no quantile, no forced routing
    ridx = ref.topk(2, dim=-1).indices
    assert torch.equal(idx, ridx)
    rw = ref.gather(1, ridx)
    assert torch.allclose(w, rw / rw.sum(-1, keepdim=True) * m.c.route_scale, atol=1e-5)
    assert torch.count_nonzero(m.bias) == 0
    c = MoECfg()
    assert (c.balance, c.bias_update, c.bias_gamma, c.force_even, c.quantile_ema) == ('bias', 'sign', 1e-3, False, 0.0)


def test_unknown_options_rejected():
    with pytest.raises(ValueError):
        _m(bias_update='nope')


def test_arms_registered():
    r = shootout.runs()
    want = {f'sh-{n}{s}' for n in ('quantile', 'quantile-ema', 'quantile-lag', 'linear-bias', 'linear-bias-g1e-3', 'aux-sigmoid', 'zloss-softmax')
            for s in ('', '-s1')} | {'sh-forced-even'}
    assert set(r) == want
    assert set(shootout.waves()['shootout']) == want
    assert not set(r) & set(experiments.balance_runs())
    assert r['sh-quantile']['balance'] == 'quantile_oracle' and r['sh-quantile-lag']['balance'] == 'quantile'
    assert r['sh-linear-bias-g1e-3']['bias_gamma'] == 1e-3 and r['sh-linear-bias']['bias_gamma'] == 3e-3
    assert r['sh-forced-even']['force_even'] is True
    assert r['sh-quantile-s1']['seed'] == 1 and r['sh-quantile']['tokens'] == 30_000_000
    for cfg in r.values():
        assert set(cfg) <= set(train.DEFAULTS) | {'name'}
