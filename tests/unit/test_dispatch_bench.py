"""Dispatch benchmark helpers (CPU, float64): backends agree, capacity drops fall with cf, forced-even routing balances."""
import pytest
import torch

from moelab import dispatch_bench as db


def _x(N=256, C=16, seed=0):
    torch.manual_seed(seed)
    return torch.randn(1, N, C)


@pytest.mark.parametrize('routing', ['balanced', 'collapsed', 'even'])
def test_backends_agree_float64(f64, routing):
    x = _x()
    ys = {}
    for b in ('loop', 'bmm', 'gmm'):
        torch.manual_seed(1)
        m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend=b)
        db.set_routing(m, routing)
        ys[b] = m(x)
        if b == 'bmm':          # the bmm layout must really have run, not the loop fallback
            assert db.bmm_effective(db.measure_balance(m, x)['kept']) == 'bmm'
    torch.testing.assert_close(ys['bmm'], ys['loop'], atol=1e-9, rtol=1e-9)
    torch.testing.assert_close(ys['gmm'], ys['loop'], atol=1e-9, rtol=1e-9)   # gmm falls back to loop off-GPU


@pytest.mark.parametrize('routing', ['balanced', 'collapsed'])
def test_backends_agree_under_capacity(f64, routing):
    x = _x(N=2048)          # large enough that bmm does not take the loop fallback under collapsed + cf
    ys = []
    for b in ('loop', 'bmm'):
        torch.manual_seed(1)
        m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend=b, cf=1.25)
        db.set_routing(m, routing)
        ys.append(m(x))
        if b == 'bmm':
            assert db.bmm_effective(db.measure_balance(m, x)['kept']) == 'bmm'
    torch.testing.assert_close(ys[0], ys[1], atol=1e-9, rtol=1e-9)


def test_recompute_matches_plain(f64):
    x = _x().requires_grad_()
    gs = []
    for rc in (False, True):
        torch.manual_seed(1)
        m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend='bmm', recompute=rc)
        gs.append(torch.autograd.grad(m(x).square().sum(), [x, m.w_gu]))
    for a, b in zip(gs[0], gs[1]):               # x gradient and w_gu gradient
        assert a.abs().max() > 0
        torch.testing.assert_close(a, b, atol=1e-9, rtol=1e-9)


def test_dropped_share_monotone_in_cf(f64):
    x = _x(N=512)
    shares = []
    for cf in (0.0, 2.0, 1.5, 1.25, 1.0):
        torch.manual_seed(1)
        m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend='loop', cf=cf)
        db.set_routing(m, 'collapsed')
        shares.append(db.measure_balance(m, x)['dropped_share'])
    assert shares[0] == 0.0
    assert all(a <= b + 1e-12 for a, b in zip(shares, shares[1:]))
    assert shares[-1] > shares[1] > 0.0


def test_forced_even_has_zero_maxvio_and_no_drops_at_cf1(f64):
    x = _x(N=512)
    m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend='loop', cf=1.0)
    db.set_routing(m, 'even')
    r = db.measure_balance(m, x)
    assert r['maxvio'] == pytest.approx(0.0, abs=1e-12)
    assert r['dropped_share'] == 0.0


def test_collapsed_is_skewed_balanced_is_not(f64):
    x = _x(N=2048)
    out = {}
    for mode in ('balanced', 'collapsed'):
        torch.manual_seed(1)
        m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend='loop')
        db.set_routing(m, mode)
        out[mode] = db.measure_balance(m, x)['maxvio']
    assert out['collapsed'] > 2 * out['balanced']


def test_padding_factor_exact():
    # [10]*4: cpad 64, 4 * 64 = 256 > 6 * 40 = 240 -> bmm takes the loop fallback, no padding
    assert db.bmm_effective([10] * 4) == 'loop'
    assert db.padding_factor([10] * 4, 'bmm') == 1.0
    # [100]*4: cpad 256, 1,024 rows over 400 kept -> 2.56
    assert db.bmm_effective([100] * 4) == 'bmm'
    assert db.padding_factor([100] * 4, 'bmm') == pytest.approx(1024 / 400)
    # [1000, 1, 1, 1]: cpad 1,024, 4,096 rows over 1,003 kept
    assert db.padding_factor([1000, 1, 1, 1], 'bmm') == pytest.approx(4096 / 1003)
    assert db.padding_factor([1000] * 64, 'bmm') == pytest.approx(64 * 1024 / 64000)
    assert db.padding_factor([40, 0, 0, 0], 'loop') == 1.0
    assert db.padding_factor([100] * 4, 'gmm') == 1.0


def test_bmm_falls_back_to_loop_when_padding_explodes():
    assert db.bmm_effective([5000] + [1] * 63) == 'loop'
    assert db.bmm_effective([1000] * 64) == 'bmm'


def test_effective_backend_never_reports_gmm_off_gpu(f64):
    m = db.make_layer(E=16, k=4, d_expert=8, C=16, backend='gmm')
    m(_x())                                       # CPU: grouped-mm is not usable, the loop runs
    assert not m._gmm
    assert db.effective_backend(m, 'gmm', [10] * 16) == 'loop'
    assert db.effective_backend(m, 'bmm', [10] * 4) == 'loop'
    assert db.effective_backend(m, 'loop', [10] * 4) == 'loop'


def test_classify_kernel():
    assert db.classify_kernel('void at::native::index_elementwise_kernel') == 'permute'
    assert db.classify_kernel('void at_cuda_detail::cub::DeviceRadixSortKernel') == 'permute'
    assert db.classify_kernel('void at::native::vectorized_gather_kernel') == 'permute'
    assert db.classify_kernel('sm90_xmma_gemm_bf16') == 'gemm'
    assert db.classify_kernel('cutlass_80_tensorop_grouped') == 'gemm'
    assert db.classify_kernel('void at::native::elementwise_kernel mul') == 'other'


def test_spread_and_noise_rule():
    s = db.spread([100.0, 104.0, 98.0])
    assert s['median'] == 100.0 and s['min'] == 98.0 and s['max'] == 104.0
    assert s['rel_spread'] == pytest.approx(0.06)
    assert db.within_noise([100, 104, 98], [101, 103, 99])
    assert not db.within_noise([100, 101, 99], [150, 151, 149])


def _line(E, b, r, cf, rc, status, **kw):
    return dict(E=E, backend=b, routing=r, cf=cf, recompute=rc, status=status, **kw)


def test_pending_hang_is_terminal_for_that_config_only():
    cfgs = db.configs()
    lines = [_line(64, 'gmm', 'collapsed', 0.0, False, 'hang'),
             _line(16, 'loop', 'balanced', 0.0, False, 'ok', rep=0),
             _line(16, 'loop', 'balanced', 0.0, False, 'ok', rep=1),
             _line(16, 'loop', 'balanced', 0.0, False, 'ok', rep=2),
             _line(16, 'loop', 'even', 2.0, False, 'hang'),                  # a non-gmm hang is terminal too
             _line(64, 'gmm', 'collapsed', 2.0, False, 'unavailable_hang'),
             _line(16, 'bmm', 'even', 0.0, False, 'skipped_budget')]
    todo, _ = db.pending(cfgs, lines, repeats=3)
    assert (16, 'loop', 'balanced', 0.0, False) not in todo
    assert (64, 'gmm', 'collapsed', 0.0, False) not in todo
    assert (16, 'loop', 'even', 2.0, False) not in todo
    assert (64, 'gmm', 'collapsed', 2.0, False) not in todo
    assert (64, 'gmm', 'collapsed', 1.0, False) in todo                       # not skipped because a neighbour hung
    assert (16, 'bmm', 'even', 0.0, False) in todo                           # budget skips are retried


def test_pending_counts_partial_repeats():
    todo, _ = db.pending([(16, 'loop', 'balanced', 0.0, False)],
                         [_line(16, 'loop', 'balanced', 0.0, False, 'ok', rep=0)], repeats=3)
    assert todo == [(16, 'loop', 'balanced', 0.0, False)]
