"""CPU float64 tests for deletion tuning on an MoE (moelab/deletion.py)."""
import numpy as np
import pytest
import torch

from moelab import deletion as dl
from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg

E, C, H, K = 4, 8, 6, 2


def tiny_moe(unused=None):
    torch.manual_seed(0)
    m = MoE(C, MoECfg(n_experts=E, top_k=K, d_expert=H, score='softmax', balance='none', seq_aux=0.0, backend='loop',
                      router_init=0.5)).double().eval()
    if unused is not None:
        keep = torch.ones(E, dtype=torch.bool)
        keep[unused] = False
        m.keep = keep
    return m


def tiny_gpt(L=2):
    c = ModelCfg(vocab=61, n_layer=L, width=16, n_head=2, ffn='moe', d_ff=32,
                 moe=MoECfg(n_experts=E, top_k=K, d_expert=H, score='softmax', balance='none', seq_aux=0.0,
                            backend='loop', router_init=0.5))
    torch.manual_seed(1)
    return GPT(c).double().eval()


def batch(n=4, T=12, V=61, seed=2):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, V, (n, T), generator=g)
    return x, torch.roll(x, -1, 1)


# ------------------------------------------------------------------ Wanda
def test_wanda_score_picks_known_smallest_weights():
    W = torch.tensor([[[1.0, 0.1], [0.2, 4.0], [3.0, 0.3]]]).double()          # [E=1, in=3, out=2]
    st = dl.LayerStats(sq_in=torch.tensor([[1.0, 100.0, 4.0]]).double(), sq_act=torch.zeros(1, 1).double(),
                       n=torch.tensor([5]))
    s = dl.wanda_score(W, st.sq_in, st.n, routed=True)
    # |W| * sqrt(sq_in) per input row: row norms 1, 10, 2
    exp = torch.tensor([[[1.0, 0.1], [2.0, 40.0], [6.0, 0.6]]]).double()
    torch.testing.assert_close(s, exp)
    keep = dl.keep_mask(s, 1 / 3)                                              # the 2 smallest scores: 0.1 and 0.6
    assert int((~keep).sum()) == 2
    assert not keep[0, 0, 1] and not keep[0, 2, 1]


def test_routed_calibration_uses_only_routed_tokens_and_flags_unused_expert():
    m = tiny_moe(unused=3)
    layer = torch.nn.ModuleList([m])
    x = torch.randn(3, 10, C, dtype=torch.float64)
    xf = x.reshape(-1, C)
    with torch.no_grad():
        _, _, idx, _ = m.route(xf)
    assert not (idx == 3).any()
    routed = dl.calibrate_moe(m, [x], routed=True)
    blind = dl.calibrate_moe(m, [x], routed=False)
    # per-expert token counts equal the routing counts; the unused expert saw nothing
    cnt = torch.bincount(idx.reshape(-1), minlength=E)
    assert torch.equal(routed.n, cnt) and int(routed.n[3]) == 0
    # sq_in of expert e is the summed squared input of exactly the tokens routed to it
    for e in range(3):
        toks = (idx == e).any(-1)
        torch.testing.assert_close(routed.sq_in[e], (xf[toks] ** 2).sum(0))
    # blind: every expert is calibrated on every token
    for e in range(E):
        torch.testing.assert_close(blind.sq_in[e], (xf ** 2).sum(0))
    assert int(blind.n.min()) == xf.shape[0]
    assert not routed.has_data[3] and routed.has_data[:3].all() and blind.has_data.all()
    # unused expert: routed score falls back to weight magnitude only; blind gives a meaningless activation-scaled score
    sr = dl.expert_scores(m, routed, routed=True)
    sb = dl.expert_scores(m, blind, routed=False)
    torch.testing.assert_close(sr['w_gu'][3], m.w_gu[3].abs())
    torch.testing.assert_close(sr['w_d'][3], m.w_d[3].abs())
    assert not torch.allclose(sb['w_gu'][3], m.w_gu[3].abs())
    assert not torch.allclose(sb['w_d'][3], m.w_d[3].abs())
    # the routed and the blind variant disagree on which weights of a used expert to delete
    kr = dl.keep_mask(sr['w_gu'], 0.3)
    kb = dl.keep_mask(sb['w_gu'], 0.3)
    assert not torch.equal(kr, kb)
    del layer


def test_calibration_restores_the_layer():
    m = tiny_moe()
    x = torch.randn(2, 8, C, dtype=torch.float64)
    y0 = m(x)
    dl.calibrate_moe(m, [x], routed=True)
    dl.calibrate_moe(m, [x], routed=False)
    assert 'experts' not in m.__dict__ and not m._forward_pre_hooks
    torch.testing.assert_close(m(x), y0)


# ------------------------------------------------------------------ masks
@pytest.mark.parametrize('scope', ['expert', 'layer'])
def test_keep_mask_deletes_exactly_requested_fraction(scope):
    s = torch.rand(E, C, 2 * H, dtype=torch.float64)
    keep = dl.keep_mask(s, 0.25, scope=scope)
    assert keep.dtype == torch.bool
    n = round(0.25 * s.numel() / (E if scope == 'expert' else 1))
    per = (~keep).reshape(E, -1).sum(1) if scope == 'expert' else (~keep).sum()
    assert (per == n).all() if scope == 'expert' else int(per) == n


def test_mask_init_deletes_exactly_requested_fraction_without_noise():
    m = tiny_gpt()
    x, y = batch()
    stats = dl.calibrate(m, [x], routed=True)
    dt = dl.DeletionTuner(m, stats, frac=0.25, routed=True, noise=0.0)
    d = dt.deleted_fraction()
    assert abs(d['all'] - 0.25) < 1e-12
    assert (np.abs(np.array(d['w_gu']) - 0.25) < 1e-12).all() and (np.abs(np.array(d['w_d']) - 0.25) < 1e-12).all()


def test_noisy_init_follows_the_two_gaussians():
    m = tiny_gpt()
    stats = dl.calibrate(m, [batch()[0]], routed=True)
    dt = dl.DeletionTuner(m, stats, frac=0.25, routed=True, noise=0.01, seed=0)
    G = torch.cat([g.flatten() for g in dt.logits()])
    assert 0.2 < float((G.detach() < 0).double().mean()) < 0.3           # ~ frac, not exact (Eq. 8: a Gaussian tail crosses zero)
    assert abs(float(G.detach()[G.detach() > 0].mean()) - 0.03) < 0.002


def test_hard_mask_is_binary_and_idempotent():
    m = tiny_gpt()
    x, y = batch()
    dt = dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=0.3, noise=0.0)
    dt.set_hard(True)
    w1 = [p.detach().clone() for p in dt.effective_weights()]
    for w, mk in zip(w1, dt.hard_keep()):
        base = (w != 0)
        assert torch.equal(base, base & mk)                                       # zeros only where mask says
    # applying the mask to the already-masked weights changes nothing
    w2 = [w * mk.to(w.dtype) for w, mk in zip(w1, dt.hard_keep())]
    for a, b in zip(w1, w2):
        assert torch.equal(a, b)
    for mk in dt.hard_keep():
        assert mk.dtype == torch.bool
    # baking the hard mask in leaves the same weights and forward
    l0 = float(m(x, y).detach())
    dt.bake()
    assert abs(float(m(x, y).detach()) - l0) < 1e-12
    assert not hasattr(m.moes()[0], 'parametrizations')


def test_soft_mask_approaches_hard_as_alpha_grows():
    m = tiny_gpt()
    x, y = batch()
    dt = dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=0.3, noise=0.0)
    dt.set_alpha(1e7)
    soft = float(m(x, y))
    dt.set_hard(True)
    assert abs(soft - float(m(x, y))) < 1e-9


# ------------------------------------------------------------------ training
def test_frozen_weights_identical_and_gradient_only_reaches_logits():
    m = tiny_gpt()
    x, y = batch()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    dt = dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=0.2, noise=0.01, seed=0)
    G0 = [g.detach().clone() for g in dt.logits()]
    for p in m.parameters():
        assert not p.requires_grad or any(p is g for g in dt.logits())
    dt.set_alpha(50.0)
    loss = m(x, y)
    loss.backward()
    assert all(g.grad is not None and g.grad.abs().sum() > 0 for g in dt.logits())
    dl.train_deletion(m, dt, [(x, y)] * 3, micro=2, lr=1e-2, alpha=(50.0, 500.0), lam=1e-5, steps=3, autocast_fn=None)
    after = {n: p.detach() for n, p in m.named_parameters() if 'original' in n or 'parametrizations' not in n}
    for n, p in after.items():
        key = n.replace('parametrizations.', '').replace('.original', '')
        assert torch.equal(p, before[key]), key                                    # bit-identical
    assert any(not torch.equal(a, b) for a, b in zip(G0, dt.logits()))               # logits did move


def test_deletion_tuning_lowers_loss_on_the_tuning_batch():
    m = tiny_gpt()
    x, y = batch()
    dt = dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=0.1, noise=0.0)
    dt.set_alpha(20.0)
    l0 = float(m(x, y))
    dl.train_deletion(m, dt, [(x, y)] * 30, lr=5e-2, alpha=(20.0, 200.0), lam=0.0, steps=30, autocast_fn=None)
    dt.set_alpha(200.0)
    assert float(m(x, y)) < l0


# ------------------------------------------------------------------ budget accounting
def test_budget_accounting_matches_between_expert_deletion_and_masking():
    m = tiny_gpt()
    width = m.wte.embedding_dim
    per = width * 2 * H + H * width                                              # params per expert (w_gu + w_d)
    L = len(m.moes())
    assert dl.expert_params(m) == per * E * L
    n_total = 3
    counts = dl.drop_counts(n_total, L)
    assert sum(counts) == n_total and max(counts) - min(counts) <= 1
    removed_e = n_total * per
    frac = removed_e / dl.expert_params(m)
    stats = dl.calibrate(m, [batch()[0]], routed=True)
    dt = dl.DeletionTuner(m, stats, frac=frac, noise=0.0, scope='layer')
    assert dt.removed_params() == removed_e
    assert dl.removed_by_experts(m, counts) == removed_e


def test_drop_experts_marks_lowest_scores():
    score = np.arange(2 * E, dtype=float).reshape(2, E)
    keep = dl.expert_keep(score, [2, 1])
    assert keep[0].tolist() == [False, False, True, True] and keep[1].tolist() == [False, True, True, True]


# ------------------------------------------------------------------ the experiment driver (tiny, CPU)
def test_doc_spans_and_windows():
    from moelab import deletion_exp as ex
    t = np.array([5, 6, 50256, 7, 50256, 8, 9, 10], dtype=np.uint16)
    s, e = ex.doc_spans(t)
    assert s.tolist() == [0, 3, 5] and e.tolist() == [3, 5, 8]
    w = ex.windows_from_spans(t, s[[0, 2]], e[[0, 2]], T=3)            # docs 0 and 2 -> 6 tokens -> 1 window of 4
    assert w.shape == (1, 4) and w.tolist() == [[5, 6, 50256, 8]]


def test_build_domain_data_separates_target_and_off_domain():
    from moelab import deletion_exp as ex
    tr = np.arange(40, dtype=np.uint16)
    tags = (np.array([0, 10, 20, 30]), np.array([10, 20, 30, 40]), np.array([1, 0, 1, -1]))
    vtags = (np.array([0, 10]), np.array([10, 20]), np.array([1, 0]))
    d = ex.build_domain_data(tr, tags, tr, vtags, topic_idx=1, T=4, n_train=100, n_val_target=100, n_val_off=100)
    assert set(d['train'].flatten().tolist()) <= set(range(0, 10)) | set(range(20, 30))
    assert d['val_target'].flatten().tolist() == list(range(0, 10))[:10 // 5 * 5]
    assert set(d['val_off'].flatten().tolist()) <= set(range(10, 20))
    assert d['target_tokens_available'] == 20


def test_run_arms_end_to_end_on_a_tiny_model(tmp_path):
    from moelab import deletion_exp as ex
    base = tiny_gpt()
    state = {k: v.clone() for k, v in base.state_dict().items()}

    def load():
        m = tiny_gpt()
        m.load_state_dict(state)
        return m
    g = torch.Generator().manual_seed(3)
    mk = lambda n: torch.randint(0, 61, (n, 13), generator=g)       # noqa: E731
    data = {'train': mk(40), 'val_target': mk(6), 'val_off': mk(6)}
    cfg = dict(steps=4, batch=4, eta=0.1, noise=0.01, dt_lr=5e-2, alpha=(20.0, 200.0), lam=1e-5, fft_lr=1e-3, eval_batch=4,
               eval_every=2, calib_windows=8, scope='expert', seed=0, thresholds=[0.05, 0.1])
    saved = {}
    out = ex.run_arms(load, data, cfg, lambda n, r: saved.__setitem__(n, r), log=lambda *a: None)
    assert set(saved) == {'base', 'dt_routed', 'dt_blind', 'wanda_routed', 'wanda_blind', 'expert_reap', 'expert_freq',
                          'expert_random', 'fft'}
    for r in out.values():
        assert np.isfinite(r['target']) and np.isfinite(r['off'])
    # frozen-weights arm edits nothing but the mask; matched budgets: the wanda arm removes what DT ended with
    f = out['dt_routed']['removed_fraction']
    assert abs(out['wanda_routed']['removed_fraction'] - f) < 0.02
    assert abs(out['expert_reap']['removed_fraction'] - f) <= 1 / (E * 2) + 1e-9       # at most half an expert-slot per layer-set
    import json
    json.dumps(out)


def test_micro_batching_gives_the_same_gradient():
    x, y = batch(n=4)
    grads = []
    for micro in (None, 2):
        m = tiny_gpt()
        dt = dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=0.2, noise=0.01, seed=0)
        dt.set_alpha(30.0)
        dl._accumulate(m, x, y, micro, None)
        grads.append(torch.cat([g.grad.flatten() for g in dt.logits()]))
    torch.testing.assert_close(grads[0], grads[1], atol=1e-10, rtol=1e-8)
