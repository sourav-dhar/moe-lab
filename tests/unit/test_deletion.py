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


# ------------------------------------------------------------------ v2: mask dynamics, clipping, jaccard, new arms
def _tuner(frac=0.3, noise=0.0):
    m = tiny_gpt()
    x, y = batch()
    return m, dl.DeletionTuner(m, dl.calibrate(m, [x], routed=True), frac=frac, noise=noise, seed=0), x, y


def test_mask_dynamics_start_at_zero_and_count_flips_in_both_directions():
    m, t, x, y = _tuner()
    snap = t.snapshot()
    t.set_alpha(2.0)
    d0 = t.dynamics(snap)
    assert d0['flips_0to1'] == 0 and d0['flips_1to0'] == 0 and d0['mean_abs_dlogit'] == 0.0
    assert d0['deleted_fraction'] == pytest.approx(0.3, abs=0.01)
    # |alpha G| = 0.06 < 5 everywhere at alpha 2: the whole mask is still trainable
    assert d0['share_trainable'] == 1.0
    # alpha s(1-s) at G = +-0.03, alpha 2: s ~ 0.515, scale ~ 2 * 0.25 = 0.5
    assert d0['eff_grad_scale'] == pytest.approx(0.5, abs=0.01)
    gs = t.logits()
    with torch.no_grad():
        gs[0][0, 0, 0] = -0.03 if gs[0][0, 0, 0] > 0 else 0.03          # exactly one flip, direction decided by the init
        was_kept = bool(snap['keep'][0][0, 0, 0])
    d = t.dynamics(snap)
    assert d['flips_1to0'] + d['flips_0to1'] == 1
    assert d['flips_1to0'] == int(was_kept) and d['flips_0to1'] == int(not was_kept)
    assert d['mean_abs_dlogit'] > 0
    t.set_alpha(1000.0)
    assert t.dynamics(snap)['share_trainable'] == 0.0                    # saturated: |alpha G| = 30 >> 5


def test_train_deletion_logs_dynamics_at_every_eval_and_clips():
    m, t, x, y = _tuner(noise=0.01)
    hist = dl.train_deletion(m, t, [(x, y)], lr=1e-2, alpha=(2.0, 50.0), lam=0.0, steps=4, eval_fn=lambda s: {'v': 1.0},
                             eval_every=2, clip=1e-6)
    ev = [h for h in hist if 'eval' in h]
    assert [h['step'] for h in ev] == [0, 2, 4]
    for h in ev:
        assert {'flips_0to1', 'flips_1to0', 'mean_abs_dlogit', 'share_trainable', 'deleted_fraction',
                'eff_grad_scale', 'alpha'} <= set(h['dynamics'])
    assert ev[0]['dynamics']['mean_abs_dlogit'] == 0.0 and ev[-1]['dynamics']['alpha'] == pytest.approx(50.0)
    # Adam normalises the step, so tiny clipping must not change what the logits do beyond the update direction
    assert all(np.isfinite(h['loss']) for h in hist if 'loss' in h)


def test_clip_is_applied_to_the_logits():
    m, t, x, y = _tuner(noise=0.01)
    seen = []
    orig = torch.nn.utils.clip_grad_norm_
    torch.nn.utils.clip_grad_norm_ = lambda p, c, *a, **k: (seen.append(c), orig(p, c, *a, **k))[1]
    try:
        dl.train_deletion(m, t, [(x, y)], lr=1e-2, alpha=(2.0, 5.0), lam=0.0, steps=2, clip=1.0)
    finally:
        torch.nn.utils.clip_grad_norm_ = orig
    assert seen == [1.0, 1.0]


def test_deleted_jaccard_and_keep_masks():
    a = [torch.tensor([[True, False, False, True]])]
    b = [torch.tensor([[True, False, True, False]])]
    assert dl.deleted_jaccard(a, a) == 1.0
    assert dl.deleted_jaccard(a, b) == pytest.approx(1 / 3)          # deleted {1,2} vs {1,3}: inter 1, union 3
    assert dl.deleted_jaccard([torch.ones(2, dtype=torch.bool)], [torch.ones(2, dtype=torch.bool)]) == 1.0   # nothing deleted
    m = tiny_gpt()
    x, _ = batch()
    ks = dl.wanda_keeps(m, dl.calibrate(m, [x], routed=True), 0.25, routed=True)
    assert len(ks) == 2 * 2 and all(k.dtype == torch.bool for k in ks)
    j = dl.deleted_jaccard(ks, dl.wanda_keeps(m, dl.calibrate(m, [x], routed=False), 0.25, routed=False))
    assert 0.0 <= j <= 1.0


def test_trained_expert_arm_and_fft_lr_list_end_to_end():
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
    cfg = dict(steps=4, batch=4, eta=0.25, noise=0.01, dt_lr=5e-2, alpha=(20.0, 200.0), lam=1e-5, fft_lr=[1e-3, 3e-3],
               eval_batch=4, eval_every=2, calib_windows=8, scope='expert', seed=0, thresholds=[0.05], clip=1.0)
    saved = {}
    out = ex.run_arms(load, data, cfg, lambda n, r: saved.__setitem__(n, r), log=lambda *a: None,
                      only=['dt_routed', 'dt_blind', 'fft', 'expert_reap', 'expert_reap_trained'])
    assert {'fft_lr0.001', 'fft_lr0.003', 'expert_reap', 'expert_reap_trained'} <= set(saved)
    assert out['expert_reap_trained']['experts_removed'] == out['expert_reap']['experts_removed']
    assert out['expert_reap_trained']['trained_steps'] == 4
    assert 0.0 <= out['dt_blind']['jaccard_init_routed_vs_blind'] <= 1.0
    assert any('dynamics' in h for h in out['dt_routed']['hist'])


def test_run_specs_orders_and_stops_at_the_budget():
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
    cfg = dict(steps=3, batch=4, noise=0.01, alpha=(20.0, 200.0), lam=1e-5, eval_batch=4, eval_every=3, calib_windows=8,
               scope='expert', thresholds=[0.05], clip=1.0)
    specs = [dict(name='wanda_e8', kind='wanda', eta=1 / 8), dict(name='dt_a', kind='dt', eta=1 / 8, mask_lr=1e-2, seed=0),
             dict(name='fft_a', kind='fft', lr=1e-3, seed=0), dict(name='exp_t', kind='expert', eta=1 / 8, trained=True, lr=1e-3)]
    saved = {}
    ex.run_specs(load, data, cfg, specs, lambda n, r: saved.__setitem__(n, r), log=lambda *a: None)
    assert list(saved) == ['base', 'wanda_e8', 'dt_a', 'fft_a', 'exp_t']
    assert saved['exp_t']['experts_removed'] == 1 and saved['dt_a']['spec']['mask_lr'] == 1e-2
    saved.clear()
    ex.run_specs(load, data, cfg, specs, lambda n, r: saved.__setitem__(n, r), log=lambda *a: None, budget_s=0.0)
    assert list(saved) == ['base']                                   # the base is always measured, then the budget stops it


def test_wikitext_documents_split_on_level_one_titles():
    from moelab import deletion_exp as ex
    lines = [' = A = \n', '\n', ' text a \n', ' = = sec = = \n', ' more a \n', ' = B = \n', ' text b \n']
    docs = ex.wikitext_docs(lines)
    assert len(docs) == 2 and docs[0].startswith(' = A = ') and 'more a' in docs[0] and docs[1] == ' = B = \n text b \n'
    assert ex.wikitext_docs([]) == []


def test_token_stream_from_docs_fingerprints_and_stops_at_the_budget():
    from moelab import deletion_exp as ex
    docs = ['aa bb', 'cc dd ee', 'ff', 'gg hh']
    enc = lambda ds: [[ord(d[0]) for _ in d.split()] for d in ds]          # noqa: E731  (1 id per word)
    arr, meta = ex.token_stream(docs, enc, eot=9, max_tokens=7)
    assert arr.dtype == np.uint16 and arr.tolist() == [97, 97, 9, 99, 99, 99, 9]       # docs 0,1 (3 + 4 tokens) reach the budget
    assert meta['docs'] == 2 and meta['tokens'] == 7 and len(meta['sha256']) == 64
    arr2, meta2 = ex.token_stream(docs, enc, eot=9, max_tokens=7)
    assert meta2['sha256'] == meta['sha256']
