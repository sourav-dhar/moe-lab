"""CPU checks, float64 where exactness is claimed.  python -m pytest -q tests"""
import math

import pytest
import torch
import torch.nn.functional as F

from moelab import theory
from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg, SwiGLU, _switch_loss
from moelab.upcycle import dense_to_moe, grow_experts

torch.set_default_dtype(torch.float64)
LOGITS = [2.0, 0.5, 1.2, -0.3, 0.9, 1.8, -1.0, 0.1]          # worked router example, token A


def tiny(ffn='dense', **moe):
    base = dict(n_experts=16, top_k=8, d_expert=8, score='sigmoid', balance='bias', seq_aux=0.0, router_init=0.02)
    base.update(moe)
    return ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn=ffn, d_ff=64, moe=MoECfg(**base))


def router_layer(score, k=2):
    m = MoE(1, MoECfg(n_experts=8, top_k=k, d_expert=4, score=score, balance='bias', seq_aux=0.0), 1)
    with torch.no_grad():
        m.router.copy_(torch.tensor(LOGITS).view(8, 1))
    return m


# ---------------------------------------------------------------- published numbers
def test_router_worked_example_softmax():
    m = router_layer('softmax')
    _, scores, idx, w = m.route(torch.ones(1, 1))
    assert [round(float(v), 3) for v in scores[0]] == [0.320, 0.071, 0.144, 0.032, 0.107, 0.262, 0.016, 0.048]
    assert sorted(idx[0].tolist()) == [0, 5]
    assert [round(float(v), 2) for v in w[0]] == [0.55, 0.45]


def test_router_worked_example_sigmoid_and_bias():
    m = router_layer('sigmoid')
    _, scores, idx, w = m.route(torch.ones(1, 1))
    assert [round(float(v), 3) for v in scores[0]] == [0.881, 0.622, 0.769, 0.426, 0.711, 0.858, 0.269, 0.525]
    assert [round(float(v), 3) for v in w[0]] == [0.507, 0.493]
    # DeepSeek-V3: a bias of -0.5 on expert 5 lowers its selection score to 0.358, so expert 2 is chosen in its place,
    # and the weights still come from the original scores
    m.bias[5] = -0.5
    _, scores, idx, w = m.route(torch.ones(1, 1))
    assert sorted(idx[0].tolist()) == [0, 2]
    assert abs(float(w[0][0]) - 0.881 / (0.881 + 0.769)) < 1e-3


def test_published_parameter_counts():
    c = theory.counts()
    assert round(c['attention_layer'] / 1e6, 2) == 18.87
    assert round(c['expert'] / 1e6, 2) == 4.72
    assert round(c['experts_layer'] / 1e6, 1) == 604.0
    assert round(c['total'] / 1e9, 2) == 30.53
    assert round(c['active_layer'] / 1e6, 1) == 56.9
    assert round(c['active'] / 1e9, 2) == 3.35
    assert round(c['train_state_gib']) == 455
    assert round(c['flops_per_token'] / 1e9, 1) == 20.1


def test_published_capacity_aux_combinations():
    assert theory.capacity(8192, 8, 128, 1.25) == 640
    assert round(theory.switch_aux(0.01, 128), 4) == 0.01
    assert round(theory.switch_aux(0.01, 128, collapsed=True), 2) == 1.28
    assert theory.combinations(128, 8) == 1_429_702_652_400
    assert theory.combinations(64, 8) == 4_426_165_368
    assert theory.combinations(16, 2) == 120 and theory.combinations(8, 2) == 28


def test_published_communication_and_memory():
    assert round(theory.all_to_all_bytes(8192, 8, 2048, 8, 48) / 1e9, 1) == 45.1
    m = theory.ep_memory()
    assert round(m['experts_gib'], 1) == 54.0 and round(m['dense_gib'], 1) == 7.9
    assert round(m['state_gib'], 1) == 61.9 and round(m['activations_gib'], 1) == 25.5
    assert round(m['total_gib'], 1) == 87.4
    assert round(theory.ep_memory(ep=16, dp=16)['state_gib'], 1) == 33.8


def test_switch_loss_extremes_match_formula():
    E, k, n = 16, 2, 64
    even = torch.full((1, n, E), 1.0 / E)
    idx = torch.stack([torch.arange(n) % E, (torch.arange(n) + 1) % E], -1).view(1, n, k)
    assert abs(float(_switch_loss(even, idx, E, k)) - 1.0) < 1e-12
    col = torch.zeros(1, n, E); col[..., 0] = 1
    assert abs(float(_switch_loss(col, torch.zeros(1, n, k, dtype=torch.long), E, k)) - E) < 1e-12


def test_maxvio():
    assert theory.maxvio([1, 1, 1, 1]) == 0
    assert theory.maxvio([2, 0, 1, 1]) == 1.0


# ---------------------------------------------------------------- the layer is what it says it is
def reference_moe(m: MoE, x):
    """Token by token, expert by expert: the gated-expert formula, no sorting, no grouping."""
    xf = x.reshape(-1, x.shape[-1])
    _, _, idx, w = m.route(xf)
    h = m.c.d_expert
    out = torch.zeros_like(xf)
    for t in range(xf.shape[0]):
        for j in range(m.c.top_k):
            e = int(idx[t, j])
            g = xf[t] @ m.w_gu[e]
            out[t] += w[t, j] * ((F.silu(g[:h]) * g[h:]) @ m.w_d[e])
    y = out.view_as(x)
    return y + m.shared(x) if m.shared is not None else y


@pytest.mark.parametrize('score,k,shared', [('softmax', 1, 0), ('sigmoid', 3, 0), ('softmax', 4, 16)])
def test_grouped_dispatch_equals_reference(score, k, shared):
    torch.manual_seed(0)
    m = MoE(32, MoECfg(n_experts=8, top_k=k, d_expert=16, d_shared=shared, score=score, router_init=0.5,
                       route_scale=1.7), 2)
    x = torch.randn(2, 5, 32, requires_grad=True)
    y = m(x)
    yr = reference_moe(m, x)
    assert torch.allclose(y, yr, atol=1e-12)
    g = torch.randn_like(y)
    ga = torch.autograd.grad((y * g).sum(), [x, m.w_gu, m.w_d, m.router])
    gb = torch.autograd.grad((yr * g).sum(), [x, m.w_gu, m.w_d, m.router])
    for a, b in zip(ga, gb):
        assert torch.allclose(a, b, atol=1e-11)


def test_top1_renormalised_router_gets_no_lm_gradient():
    """With renormalised top-1 the chosen weight is exactly 1, so the language loss cannot reach the router."""
    torch.manual_seed(0)
    for norm, expect_zero in ((True, True), (False, False)):
        m = MoE(16, MoECfg(n_experts=4, top_k=1, d_expert=8, score='softmax', norm_topk=norm, seq_aux=0, router_init=0.5), 2)
        m(torch.randn(1, 6, 16)).pow(2).sum().backward()
        assert (m.router.grad.abs().max() < 1e-15) == expect_zero


def test_capacity_drops_overflow_first_choices_kept():
    torch.manual_seed(0)
    m = MoE(8, MoECfg(n_experts=4, top_k=1, d_expert=4, score='softmax', capacity_factor=1.0, router_init=0.0,
                      balance='none', seq_aux=0), 1)
    m.bias[0] = 1.0                                         # every token picks expert 0
    x = torch.randn(1, 16, 8)
    m(x)
    st = m.read_stats()
    assert st['counts'][0] == 16
    assert abs(st['dropped'] - (16 - theory.capacity(16, 1, 4, 1.0)) / 16) < 1e-12   # 12 of 16 dropped


def test_bias_update_sign_rule():
    m = MoE(8, MoECfg(n_experts=4, top_k=1, d_expert=4, bias_gamma=1e-3), 1)
    m.step_counts.copy_(torch.tensor([10.0, 2.0, 4.0, 4.0]))
    m.update_bias()
    assert m.bias.tolist() == pytest.approx([-1e-3, 1e-3, 1e-3, 1e-3])
    assert float(m.step_counts.sum()) == 0


def test_probabilistic_selection_reaches_every_expert_without_duplicates():
    torch.manual_seed(0)
    m = MoE(16, MoECfg(n_experts=16, top_k=4, d_expert=4, router_init=0.02), 1)
    m.bias[:4] = 10.0                                      # hard top-k would always pick experts 0-3
    m.train(); m.prob_tau = 1.0
    _, _, idx, _ = m.route(torch.randn(512, 16))
    assert len(set(idx.flatten().tolist())) == 16
    assert all(len(set(r.tolist())) == 4 for r in idx)
    m.prob_tau = 0.0
    _, _, idx, _ = m.route(torch.randn(512, 16))
    assert set(idx.flatten().tolist()) == {0, 1, 2, 3}


# ---------------------------------------------------------------- upcycling
def _same_function(a, b, atol=1e-10):
    torch.manual_seed(1)
    idx = torch.randint(0, 97, (2, 12))
    a.eval(); b.eval()
    return torch.allclose(a(idx), b(idx), atol=atol)


@pytest.mark.parametrize('k', [1, 2, 4])
def test_copy_upcycling_is_exact(k):
    torch.manual_seed(0)
    dense = GPT(tiny())
    moe = dense_to_moe(dense, tiny('moe', n_experts=4, top_k=k, d_expert=64, router_init=0.3), 'copy')
    assert _same_function(dense, moe)


def test_slice_upcycling_is_exact_with_route_scale_k():
    torch.manual_seed(0)
    dense = GPT(tiny())
    moe = dense_to_moe(dense, tiny('moe', n_experts=16, top_k=8, d_expert=8, route_scale=8.0, router_init=0.0), 'slice')
    assert _same_function(dense, moe)
    # without the routed scaling factor every slice counts 1/8: the reason for the routed scaling factor (DeepSeek-V3)
    weak = dense_to_moe(dense, tiny('moe', n_experts=16, top_k=8, d_expert=8, route_scale=1.0, router_init=0.0), 'slice')
    assert not _same_function(dense, weak, atol=1e-3)


def test_partition_and_drop_are_not_exact_but_close_in_scale():
    torch.manual_seed(0)
    dense = GPT(tiny())
    for method in ('partition', 'drop'):
        moe = dense_to_moe(dense, tiny('moe', n_experts=16, top_k=8, d_expert=8, route_scale=8.0), method)
        assert not _same_function(dense, moe, atol=1e-6)


def test_shared_upcycling_shapes_and_counts():
    torch.manual_seed(0)
    dense = GPT(tiny())
    moe = dense_to_moe(dense, tiny('moe', n_experts=8, top_k=4, d_expert=8, d_shared=32, route_scale=4.0), 'shared')
    n = moe.blocks[0].ffn.n_params()
    assert n['shared'] == 3 * 32 * 32 and n['active'] - n['router'] == 3 * 32 * 32 + 4 * 3 * 32 * 8


def test_growth_with_k_times_m_is_exact():
    torch.manual_seed(0)
    small = GPT(tiny('moe', n_experts=4, top_k=2, d_expert=16, router_init=0.5, route_scale=1.3))
    big = grow_experts(small, tiny('moe', n_experts=16, top_k=8, d_expert=16, route_scale=1.3), 'clone')
    assert _same_function(small, big, atol=1e-9)
    assert big.blocks[0].ffn.family.tolist() == [f for f in range(4) for _ in range(4)]


def test_parameter_counts_of_the_study_models():
    d = GPT(ModelCfg()).counts()
    assert 21.0e6 < d['non_embedding_total'] < 21.5e6           # the 21.2M baseline
    m = GPT(ModelCfg(ffn='moe', moe=MoECfg(n_experts=64, top_k=8, d_expert=128))).counts()
    assert m['ffn_total'] == 8 * d['ffn_total'] and m['ffn_active'] == d['ffn_active']


def test_recompute_matches():
    torch.manual_seed(0)
    a = MoE(32, MoECfg(n_experts=8, top_k=3, d_expert=16, router_init=0.5), 2)
    b = MoE(32, MoECfg(n_experts=8, top_k=3, d_expert=16, router_init=0.5, recompute=True), 2)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 5, 32, requires_grad=True)
    ga = torch.autograd.grad(a(x).pow(2).sum(), [x, a.w_gu, a.router])
    gb = torch.autograd.grad(b(x).pow(2).sum(), [x, b.w_gu, b.router])
    for u, v in zip(ga, gb):
        assert torch.allclose(u, v, atol=1e-12)


@pytest.mark.parametrize('backend', ['bmm'])
def test_padded_bmm_backend_equals_loop(backend):
    torch.manual_seed(0)
    a = MoE(32, MoECfg(n_experts=8, top_k=3, d_expert=16, router_init=0.5, d_shared=8), 2)
    b = MoE(32, MoECfg(n_experts=8, top_k=3, d_expert=16, router_init=0.5, d_shared=8, backend=backend), 2)
    b.load_state_dict(a.state_dict())
    x = torch.randn(4, 40, 32, requires_grad=True)
    ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, atol=1e-12)
    ga = torch.autograd.grad(ya.pow(2).sum(), [x, a.w_gu, a.w_d, a.router])
    gb = torch.autograd.grad(yb.pow(2).sum(), [x, b.w_gu, b.w_d, b.router])
    for u, v in zip(ga, gb):
        assert torch.allclose(u, v, atol=1e-11)
