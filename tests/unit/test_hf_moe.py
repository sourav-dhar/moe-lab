"""CPU tests for the Hugging Face MoE hooks: a tiny randomly initialised OLMoE, no downloads."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

pytest.importorskip('transformers')
from transformers import OlmoeConfig, OlmoeForCausalLM  # noqa: E402

from moelab import hf_moe  # noqa: E402

E, K, L, V = 8, 2, 3, 64


def _olmoe(norm, n_experts=E):
    cfg = OlmoeConfig(vocab_size=V, hidden_size=32, intermediate_size=16, num_hidden_layers=L, num_attention_heads=4,
                      num_key_value_heads=4, num_experts=n_experts, num_experts_per_tok=K, max_position_embeddings=64,
                      experts_implementation='eager', norm_topk_prob=norm)
    return OlmoeForCausalLM(cfg).float().eval()


def _make(norm):
    torch.manual_seed(0)
    m = _olmoe(norm)
    for g in hf_moe.gates(m):                       # the zero-initialised router would make every routing a tie
        torch.nn.init.normal_(g.weight, std=0.5)
    return m


@pytest.fixture(scope='module')
def model():
    return _make(False)


@pytest.fixture
def ids():
    return torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(1))


def test_family_and_layers(model):
    assert hf_moe.family_of(model).name == 'olmoe'
    assert len(hf_moe.gates(model)) == L
    assert hf_moe.n_experts_topk(model) == (E, K)


def test_registry_rejects_unknown_family():
    class M:
        class config:  # noqa: N801
            model_type = 'nope'
    with pytest.raises(KeyError):
        hf_moe.family_of(M)


def test_hooked_topk_equals_model_routing(model, ids):
    """The recorded top-k is the model's own: recomputed independently from each gate's input and weight."""
    seen = []
    hs = [g.register_forward_pre_hook(lambda m, a, l=l: seen.append((l, a[0].detach().reshape(-1, m.weight.shape[1]))))
          for l, g in enumerate(hf_moe.gates(model))]
    with hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
        model(ids)
    for h in hs:
        h.remove()
    assert len(seen) == L
    for l, x in seen:
        p = F.softmax(F.linear(x, hf_moe.gates(model)[l].weight), dim=-1)
        w, i = torch.topk(p, K, dim=-1)
        assert torch.equal(rec.idx[l][0], i)
        assert torch.allclose(rec.w[l][0].float(), w, atol=1e-6)
        assert (rec.idx[l][0][:, 0] == p.argmax(-1)).all()


def test_outputs_bit_identical_with_and_without_hooks(model, ids):
    with torch.no_grad():
        base = model(ids).logits
        with hf_moe.Recorder(model, store=True):
            a = model(ids).logits
        with hf_moe.Recorder(model), hf_moe.ReapScorer(model):
            b = model(ids).logits
        with hf_moe.Pruner(model, np.ones((L, E), dtype=bool)):
            c = model(ids).logits
        after = model(ids).logits
    for t in (a, b, c, after):
        assert torch.equal(base, t)
    assert not any(g._forward_hooks or g._forward_pre_hooks for g in hf_moe.gates(model))      # hooks removed


def test_stats_match_numpy_reference(model, ids):
    with hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
        rec.set_shape(*ids.shape)
        model(ids)
    s = rec.stats()
    N = ids.numel()
    for l in range(L):
        idx = rec.idx[l][0].numpy()
        assert (np.array(s['counts'][l]) == np.bincount(idx.reshape(-1), minlength=E)).all()
        assert sum(s['counts'][l]) == N * K
        top1 = idx[:, 0].reshape(ids.shape)
        assert s['first_choice_repeat'][l] == pytest.approx((top1[:, 1:] == top1[:, :-1]).mean())
        assert 0 < s['entropy'][l] <= np.log(E) + 1e-6


def test_pruner_never_selects_pruned_and_renormalises(model, ids):
    keep = np.ones((L, E), dtype=bool)
    keep[:, [1, 4, 6]] = False
    with hf_moe.Pruner(model, keep), hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
        model(ids)
    for l in range(L):
        used = set(rec.idx[l][0].reshape(-1).tolist())
        assert not used & {1, 4, 6}
    with hf_moe.Pruner(model, keep), torch.no_grad():
        pruned = model(ids).logits
    assert not torch.equal(pruned, model(ids).logits)


def _physically_pruned(m, keep):
    """A copy of ``m`` whose router rows and expert tensors of the dropped experts are physically removed."""
    kept = torch.as_tensor(keep)
    small = _olmoe(m.config.norm_topk_prob, n_experts=int(kept[0].sum()))
    sd, new = m.state_dict(), {}
    for name, t in sd.items():
        if '.mlp.gate.' in name or '.mlp.experts.' in name:
            l = int(name.split('.layers.')[1].split('.')[0])
            t = t[kept[l]]
        new[name] = t
    small.load_state_dict(new)
    return small


@pytest.mark.parametrize('norm', [False, True])
def test_pruner_equals_physically_deleted_router_rows(norm):
    m = _make(norm)
    keep = np.ones((L, E), dtype=bool)
    keep[:, [1, 4, 6]] = False
    keep[1] = True                                                      # layers may drop different experts, same count
    keep[1, [0, 3, 7]] = False
    assert keep.sum(1).tolist() == [E - 3] * L
    small = _physically_pruned(m, keep)
    x = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(7))
    with hf_moe.Pruner(m, keep), torch.no_grad():
        pruned = m(x).logits
    with torch.no_grad():
        ref = small(x).logits
    assert torch.allclose(pruned, ref, atol=1e-5)
    assert not torch.allclose(pruned, m(x).logits, atol=1e-3)


def test_recorder_must_attach_after_pruner(model):
    keep = np.ones((L, E), dtype=bool)
    with hf_moe.Recorder(model):
        with pytest.raises(RuntimeError, match='before Recorder'):
            hf_moe.Pruner(model, keep).attach()
    with hf_moe.Pruner(model, keep), hf_moe.Recorder(model):               # the documented order works
        pass
    with hf_moe.Pruner(model, keep):                                       # and a recorder's exit re-allows pruners
        pass


def test_no_moe_blocks_is_a_clear_error():
    class Dense(torch.nn.Module):
        class config:  # noqa: N801
            model_type = 'olmoe'
    with pytest.raises(RuntimeError, match='no MoE block found'):
        hf_moe.blocks(Dense())


def test_set_shape_mismatch_asserts(model, ids):
    with hf_moe.Recorder(model) as rec, torch.no_grad():
        rec.set_shape(4, 10)                                               # the batch is 3 x 10
        with pytest.raises(AssertionError, match='set_shape'):
            model(ids)


def test_use_cache_false_does_not_change_logits(model, ids):
    with torch.no_grad():
        assert torch.equal(model(ids).logits, model(ids, use_cache=False).logits)


def test_reap_score_matches_loop_reference(model, ids):
    with hf_moe.ReapScorer(model) as sc, torch.no_grad():
        model(ids)
    score, n = sc.result()
    assert score.shape == (L, E) and (n.sum(1) == ids.numel() * K).all()
    # reference for layer 0: expert outputs from the layer's own weights, routing from the recorder
    blk = hf_moe.blocks(model)[0]
    with hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
        h = {}
        hh = blk.experts.register_forward_pre_hook(lambda m, a: h.update(x=a[0]))
        model(ids)
        hh.remove()
    x, idx, w = h['x'], rec.idx[0][0], rec.w[0][0]
    ex = blk.experts
    for e in range(E):
        tok, pos = torch.where(idx == e)
        if len(tok) == 0:
            assert n[0, e] == 0
            continue
        g, u = F.linear(x[tok], ex.gate_up_proj[e]).chunk(2, -1)
        out = F.linear(ex.act_fn(g) * u, ex.down_proj[e])
        ref = (w[tok, pos] * out.norm(dim=-1)).sum() / len(tok)
        assert score[0, e] == pytest.approx(ref.item(), rel=1e-4)


def test_prune_keep_masks():
    score = np.array([[5., 1., 3., 2., 4., 0., 9., 8.]])
    keep = hf_moe.keep_mask(score, 0.25)                 # drop 2 of 8: the lowest scores (index 5 and 1)
    assert keep.sum() == 6 and not keep[0, 5] and not keep[0, 1]
    assert hf_moe.keep_mask(score, 0.0).all()
    assert hf_moe.keep_mask(score, 0.99, min_keep=3).sum() == 3


def test_summaries_from_counts():
    counts = np.array([[10, 10, 10, 10], [40, 0, 0, 0]])
    s = hf_moe.load_summary(counts)
    assert s['maxvio'] == pytest.approx([0.0, 3.0])      # (max - mean) / mean
    assert s['dead'] == [0, 3]


def test_perplexity_matches_manual_nll(model):
    seqs = torch.randint(0, V, (5, 12), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        lg = model(seqs).logits[:, :-1].float()
    ref = F.cross_entropy(lg.reshape(-1, V), seqs[:, 1:].reshape(-1)).item()
    nll, n = hf_moe.nll(model, seqs, batch=2)
    assert n == 5 * 11 and nll / n == pytest.approx(ref, rel=1e-5)


def test_collect_counts_every_token(model):
    seqs = torch.randint(0, V, (5, 12), generator=torch.Generator().manual_seed(4))
    with hf_moe.Recorder(model) as rec, hf_moe.ReapScorer(model) as sc:
        hf_moe.run_batches(model, seqs, batch=2, rec=rec)
    s = rec.stats()
    assert s['tokens'] == 60 and all(sum(c) == 60 * K for c in s['counts'])
    assert sc.result()[1].sum() == L * 60 * K


def test_ep_summary_greedy_beats_inorder_on_skewed_counts():
    rng = np.random.default_rng(0)
    fit = rng.zipf(1.6, (4, 64)).clip(1, 5000) * 10
    ev = fit + rng.integers(0, 5, fit.shape)
    s = hf_moe.ep_summary(fit, ev, G=8)
    assert set(s) >= {'inorder', 'greedy'} and s['greedy']['mean'] < s['inorder']['mean']
    assert len(s['greedy']['layers']) == 4 and s['greedy']['mean'] >= 1.0
    assert s['greedy_oracle']['mean'] <= s['greedy']['mean'] + 1e-9
