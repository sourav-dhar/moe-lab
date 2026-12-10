import copy

import pytest
import torch

from moelab import train
from moelab.model import GPT
from moelab.muon import muon_step_, newton_schulz, split_params

D = torch.float64


def _sv(x):
    return torch.linalg.svdvals(x)


def test_newton_schulz_is_near_orthogonal():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(32, 96, generator=g, dtype=D)
    y = newton_schulz(x)
    s0, s1 = _sv(x), _sv(y)
    assert s1.min() >= 0.5 and s1.max() <= 1.5
    cond0, cond1 = (s0.max() / s0.min()).item(), (s1.max() / s1.min()).item()
    assert cond1 < 2.0 and cond0 > 1.5 * cond1             # much closer to orthogonal than the input
    s0n = s0 / s0.mean()                                     # input rescaled to the same mean singular value
    assert (s1 - 1).norm() < 0.8 * (s0n - 1).norm()


def test_newton_schulz_tall_matrix_and_zero_input():
    x = torch.randn(96, 32, generator=torch.Generator().manual_seed(1), dtype=D)
    s = _sv(newton_schulz(x))
    assert s.min() >= 0.5 and s.max() <= 1.5
    z = newton_schulz(torch.zeros(4, 8, dtype=D))
    assert torch.isfinite(z).all() and z.abs().max() == 0


def test_batched_equals_per_expert():
    g = torch.Generator().manual_seed(2)
    x = torch.randn(5, 16, 24, generator=g, dtype=D)
    a = newton_schulz(x)
    b = torch.stack([newton_schulz(x[e]) for e in range(5)])
    assert torch.allclose(a, b, atol=1e-12)


def _step(p, grad, buf, lr=0.1, wd=0.0):
    p.grad = grad
    muon_step_(p, buf, lr=lr, wd=wd, mu=0.95)


def test_per_expert_step_equals_2d_step_on_each_expert():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(4, 16, 24, generator=g, dtype=D)
    gr = torch.randn(4, 16, 24, generator=g, dtype=D)
    p3, b3 = torch.nn.Parameter(w.clone()), torch.zeros_like(w)
    _step(p3, gr, b3, wd=0.1)
    for e in range(4):
        p2, b2 = torch.nn.Parameter(w[e].clone()), torch.zeros_like(w[e])
        _step(p2, gr[e], b2, wd=0.1)
        assert torch.allclose(p3[e], p2, atol=1e-12) and torch.allclose(b3[e], b2, atol=1e-12)


def test_update_rms_matches_moonlight_scale():
    g = torch.Generator().manual_seed(4)
    p = torch.nn.Parameter(torch.zeros(16, 64, dtype=D))
    _step(p, torch.randn(16, 64, generator=g, dtype=D), torch.zeros(16, 64, dtype=D), lr=1.0)
    rms = p.detach().pow(2).mean().sqrt().item()
    # an orthogonal 16x64 matrix has RMS 1/8 (Frobenius norm 4 over 1024 entries); times 0.2*sqrt(64) = 1.6 gives 0.2
    assert 0.2 * 0.5 < rms < 0.2 * 1.5


def test_idle_expert_untouched_and_no_nan():
    g = torch.Generator().manual_seed(5)
    w = torch.randn(4, 8, 12, generator=g, dtype=D)
    gr = torch.randn(4, 8, 12, generator=g, dtype=D)
    gr[2] = 0
    buf = torch.randn(4, 8, 12, generator=g, dtype=D)
    p, b0 = torch.nn.Parameter(w.clone()), buf.clone()
    _step(p, gr, buf, wd=0.1)
    assert torch.equal(p[2], w[2]) and torch.equal(buf[2], b0[2])
    assert torch.isfinite(p).all() and torch.isfinite(buf).all()
    assert not torch.equal(p[1], w[1]) and not torch.equal(buf[1], b0[1])


def test_idle_2d_matrix_untouched():
    p = torch.nn.Parameter(torch.ones(4, 6, dtype=D))
    buf = torch.ones(4, 6, dtype=D)
    _step(p, torch.zeros(4, 6, dtype=D), buf, wd=0.5)
    assert torch.equal(p.detach(), torch.ones(4, 6, dtype=D)) and torch.equal(buf, torch.ones(4, 6, dtype=D))


def test_expert_with_some_zero_gradient_rows_is_still_updated():
    g = torch.Generator().manual_seed(6)
    w = torch.randn(3, 8, 12, generator=g, dtype=D)
    gr = torch.randn(3, 8, 12, generator=g, dtype=D)
    gr[1, :5] = 0                                  # only some rows of expert 1 are zero
    p = torch.nn.Parameter(w.clone())
    _step(p, gr, torch.zeros_like(w))
    assert not torch.equal(p[1], w[1]) and torch.isfinite(p).all()


def _opt_pair():
    m = GPT(train.model_cfg(_tiny()))
    return m, train.make_opt(m, _tiny(optimizer='muon'), torch.device('cpu'))


def test_lr_change_on_param_groups_reaches_inner_adamw():
    _, opt = _opt_pair()
    for g in opt.param_groups:
        g['lr'] = 0.123
    assert all(g['lr'] == 0.123 for g in opt.inner.param_groups)


def test_state_dict_is_explicitly_unsupported():
    _, opt = _opt_pair()
    with pytest.raises(NotImplementedError):
        opt.state_dict()
    with pytest.raises(NotImplementedError):
        opt.load_state_dict({})


def _tiny(**kw):
    c = train.full_cfg(dict(name='t', ffn='moe', n_layer=2, width=32, n_head=2, vocab=64, seq=32, batch=4, n_experts=4,
                            top_k=2, d_expert=16, moe_layers=(), backend='bmm', **kw))
    return c


def test_groups_cover_every_parameter_once():
    c = _tiny(optimizer='muon')
    m = GPT(train.model_cfg(c))
    mu, ad = split_params(m)
    ids = [id(p) for p in mu + ad]
    assert len(ids) == len(set(ids)) == len(list(m.parameters()))
    names = {id(p): n for n, p in m.named_parameters()}
    assert all(p.dim() in (2, 3) for p in mu)
    assert not any(('wte' in names[id(p)] or 'router' in names[id(p)] or 'ln' in names[id(p)]) for p in mu)
    assert any(names[id(p)].endswith('w_gu') for p in mu) and any(names[id(p)].endswith('qkv.weight') for p in mu)
    assert all(('wte' in names[id(p)] or 'router' in names[id(p)] or 'ln' in names[id(p)]) for p in ad)


def test_adamw_default_is_bit_identical_to_legacy():
    c = _tiny()
    assert c['optimizer'] == 'adamw'
    dev = torch.device('cpu')
    torch.manual_seed(0)
    m1 = GPT(train.model_cfg(c))
    m2 = copy.deepcopy(m1)
    decay = [p for p in m2.parameters() if p.dim() >= 2]
    other = [p for p in m2.parameters() if p.dim() < 2]
    ref = torch.optim.AdamW([{'params': decay, 'weight_decay': c['wd']}, {'params': other, 'weight_decay': 0.0}],
                            lr=c['lr'], betas=(c['beta1'], c['beta2']), eps=1e-8, fused=False)
    opt = train.make_opt(m1, c, dev)
    assert type(opt) is torch.optim.AdamW
    x = torch.randint(0, 64, (4, 32))
    for m, o in ((m1, opt), (m2, ref)):
        m(x, x).backward()
        o.step()
    for a, b in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(a, b)
    for pa, pb in zip(opt.state.values(), ref.state.values()):
        for k in pa:
            assert torch.equal(pa[k], pb[k])


def test_unknown_optimizer_rejected():
    with pytest.raises(ValueError):
        train.make_opt(GPT(train.model_cfg(_tiny())), _tiny(optimizer='sgd'), torch.device('cpu'))


def test_muon_run_decreases_loss_on_cpu():
    c = _tiny(optimizer='muon', lr=2e-2)
    torch.manual_seed(0)
    m = GPT(train.model_cfg(c))
    opt = train.make_opt(m, c, torch.device('cpu'))
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 64, (4, 32), generator=g)
    losses = []
    for _ in range(20):
        loss = m(x, x)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        m.update_bias()
        losses.append(loss.item())
    assert all(map(lambda v: v == v, losses)) and losses[-1] < losses[0] - 0.1
