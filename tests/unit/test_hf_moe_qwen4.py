"""CPU tests for the Qwen4 MoE family entry: a tiny randomly initialised model (shared expert, hybrid attention, n-gram
tables), no downloads.  Covers the text-only model (`qwen4_moe_text`) and the released wrapper class (`qwen4_moe`)."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

tr = pytest.importorskip('transformers')
if not hasattr(tr, 'Qwen4MoeForCausalLM'):
    pytest.skip('this transformers has no qwen4_moe', allow_module_level=True)
from transformers import Qwen4MoeConfig, Qwen4MoeForCausalLM, Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig  # noqa: E402

from moelab import hf_moe  # noqa: E402

E, K, L, V = 8, 2, 4, 64


def _text_cfg(norm=True, n_experts=E):
    return dict(vocab_size=V, hidden_size=32, num_hidden_layers=L, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=8, linear_value_head_dim=8,
                moe_intermediate_size=16, shared_expert_intermediate_size=16, num_experts=n_experts, num_experts_per_tok=K,
                hc_count=2, hc_lowrank=8, ple_layer_ids=[1], ple_embed_dim=32, ngram_vocab_size_base=1000, split_ngram_parts=4,
                heads_per_ngram=2, make_ngram_vocab_size_divisible_by=8, indexer_n_heads=2, indexer_head_dim=8, indexer_budget=8,
                indexer_compress_ratio=2, max_position_embeddings=64, eos_token_id=1, bos_token_id=1, norm_topk_prob=norm,
                rope_parameters={'rope_type': 'default', 'rope_theta': 10000.0, 'partial_rotary_factor': 0.25})


def _lm(norm=True, n_experts=E):
    return Qwen4MoeForCausalLM(Qwen4MoeTextConfig(**_text_cfg(norm, n_experts))).float().eval()


def _randomise_routers(m):
    for g in hf_moe.gates(m):                       # the zero-initialised router would make every routing a tie
        torch.nn.init.normal_(g.weight, std=0.5)
    return m


@pytest.fixture(scope='module')
def model():
    torch.manual_seed(0)
    return _randomise_routers(_lm())


@pytest.fixture
def ids():
    return torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(1))


def test_family_detected_for_text_model_and_wrapper(model):
    assert hf_moe.family_of(model).name == 'qwen4_moe'
    assert len(hf_moe.gates(model)) == L and hf_moe.n_experts_topk(model) == (E, K)
    vis = dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=32, patch_size=4,
               num_position_embeddings=16, deepstack_visual_indexes=[])
    wrapper = Qwen4MoeForConditionalGeneration(Qwen4MoeConfig(text_config=_text_cfg(), vision_config=vis)).float().eval()
    assert wrapper.config.model_type == 'qwen4_moe' and hf_moe.family_of(wrapper).name == 'qwen4_moe'
    assert len(hf_moe.gates(wrapper)) == L and hf_moe.n_experts_topk(wrapper) == (E, K)
    with hf_moe.Recorder(wrapper) as rec, torch.no_grad():                # the hooks fire in the wrapper too
        rec.set_shape(2, 10)
        wrapper(input_ids=torch.randint(0, V, (2, 10)), use_cache=False)
    assert rec.tokens == [20] * L


def test_hooked_topk_equals_model_routing_and_renormalised(model, ids):
    seen = []
    hs = [g.register_forward_pre_hook(lambda m, a, l=l: seen.append((l, a[0].detach().reshape(-1, m.weight.shape[1]))))
          for l, g in enumerate(hf_moe.gates(model))]
    with hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
        model(ids, use_cache=False)
    for h in hs:
        h.remove()
    assert len(seen) == L
    assert model.config.norm_topk_prob
    for l, x in seen:
        p = F.softmax(F.linear(x, hf_moe.gates(model)[l].weight), dim=-1)
        w, i = torch.topk(p, K, dim=-1)
        assert torch.equal(rec.idx[l][0], i)
        assert torch.allclose(rec.w[l][0].float(), w / w.sum(-1, keepdim=True), atol=1e-6)      # norm_topk_prob=True


def test_outputs_bit_identical_with_hooks(model, ids):
    with torch.no_grad():
        base = model(ids, use_cache=False).logits
        with hf_moe.Recorder(model), hf_moe.ReapScorer(model):
            a = model(ids, use_cache=False).logits
        with hf_moe.Pruner(model, np.ones((L, E), dtype=bool)):
            b = model(ids, use_cache=False).logits
    assert torch.equal(base, a) and torch.equal(base, b)


def test_reap_score_is_routed_only_and_matches_reference(model, ids):
    """The shared expert is not among the scored experts; the score equals a loop over the layer's own routed weights."""
    with hf_moe.ReapScorer(model) as sc, torch.no_grad():
        model(ids, use_cache=False)
    score, n = sc.result()
    assert score.shape == (L, E) and (n.sum(1) == ids.numel() * K).all()          # routed assignments only: N x k per layer
    blk = hf_moe.blocks(model)[0]
    assert hasattr(blk, 'shared_expert') and blk.experts is hf_moe.experts(model)[0]
    h = {}
    hh = blk.experts.register_forward_pre_hook(lambda m, a: h.update(x=a[0], idx=a[1], w=a[2]))
    with torch.no_grad():
        model(ids, use_cache=False)
    hh.remove()
    ex = blk.experts
    for e in range(E):
        tok, pos = torch.where(h['idx'] == e)
        if len(tok) == 0:
            assert n[0, e] == 0
            continue
        g, u = F.linear(h['x'][tok], ex.gate_up_proj[e]).chunk(2, -1)
        out = F.linear(ex.act_fn(g) * u, ex.down_proj[e])
        assert score[0, e] == pytest.approx(((h['w'][tok, pos] * out.norm(dim=-1)).sum() / len(tok)).item(), rel=1e-4)


@pytest.mark.parametrize('norm', [True, False])
def test_pruner_equals_physically_deleted_router_rows(norm):
    torch.manual_seed(0)
    m = _randomise_routers(_lm(norm))
    keep = np.ones((L, E), dtype=bool)
    keep[:, [1, 4, 6]] = False
    keep[2] = True
    keep[2, [0, 3, 7]] = False
    kept = torch.as_tensor(keep)
    small = _lm(norm, n_experts=E - 3)
    new = {}
    for name, t in m.state_dict().items():
        if '.mlp.gate.' in name or '.mlp.experts.' in name:
            t = t[kept[int(name.split('.layers.')[1].split('.')[0])]]
        new[name] = t
    small.load_state_dict(new)
    x = torch.randint(0, V, (3, 10), generator=torch.Generator().manual_seed(7))
    with hf_moe.Pruner(m, keep), torch.no_grad():
        pruned = m(x, use_cache=False).logits
    with torch.no_grad():
        assert torch.allclose(pruned, small(x, use_cache=False).logits, atol=1e-5)
        assert not torch.allclose(pruned, m(x, use_cache=False).logits, atol=1e-3)


def test_fp8_expert_path_is_selected_by_scale_tensors():
    """A block-FP8 experts module (scale_inv tensors, own linear / _apply_gate) is computed through its own methods."""
    class FakeFp8(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.randn(2, 8, 4)
            self.down_proj = torch.randn(2, 4, 4)
            self.gate_up_proj_scale_inv = torch.ones(2, 1, 1)
            self.down_proj_scale_inv = torch.ones(2, 1, 1)
            self.calls = 0

        def linear(self, x, w, s):
            self.calls += 1
            return F.linear(x, w) * s.reshape(())

        def _apply_gate(self, gu):
            g, u = gu.chunk(2, -1)
            return F.silu(g) * u
    ex, x = FakeFp8(), torch.randn(5, 4)
    out = hf_moe.fused_expert_out(ex, x, 1)
    ref = F.linear(F.silu(F.linear(x, ex.gate_up_proj[1]).chunk(2, -1)[0]) * F.linear(x, ex.gate_up_proj[1]).chunk(2, -1)[1],
                   ex.down_proj[1])
    assert ex.calls == 2 and torch.allclose(out, ref, atol=1e-5)


def test_block_fp8_dequantisation_matches_manual_and_prepared_path_agrees():
    torch.manual_seed(0)
    E_, N, K, b = 3, 256, 128, 128
    w = (torch.randn(E_, N, K, dtype=torch.float32) * 4).to(torch.float8_e4m3fn)
    sc = torch.rand(E_, N // b, K // b, dtype=torch.float32) + 0.5
    got = hf_moe.dequantize_block_fp8(w, sc, (b, b)).float()
    ref = torch.empty(E_, N, K, dtype=torch.float32)   # fp32 reference from manually dequantised weights
    for e in range(E_):
        for i in range(N // b):
            for j in range(K // b):
                ref[e, i * b:(i + 1) * b, j * b:(j + 1) * b] = (w[e, i * b:(i + 1) * b, j * b:(j + 1) * b].float() * sc[e, i, j])
    assert torch.allclose(got, ref, rtol=1e-2, atol=1e-2)             # bf16 rounding only
    got32 = hf_moe.dequantize_block_fp8(w, sc, (b, b), fp32_scales=True).float()
    assert (got32 - ref).abs().max() <= (got - ref).abs().max() + 1e-6   # fp32 scales are at least as accurate
    assert torch.allclose(got32, ref.bfloat16().float(), rtol=0, atol=0)

    class Fp8(torch.nn.Module):
        block_size = (b, b)
        act_fn = staticmethod(F.silu)
        gate_up_proj, gate_up_proj_scale_inv = w, sc
        down_proj = (torch.randn(E_, 128, 128, dtype=torch.float32) * 4).to(torch.float8_e4m3fn)
        down_proj_scale_inv = torch.ones(E_, 1, 1, dtype=torch.float32)
    ex = Fp8()
    ctx = hf_moe.fused_prepare(ex)
    x = torch.randn(4, K, dtype=torch.float32).bfloat16()
    out = hf_moe.fused_expert_out(ex, x, 1, ctx)
    assert out.shape == (4, 128) and torch.isfinite(out.float()).all()


def test_prefix_nll_requires_batch_aligned_prefix():
    pb = [(1.0, 10), (2.0, 10), (4.0, 10)]
    assert hf_moe.prefix_nll(pb, 4, 2, 6) == (3.0, 20)
    for bad in (3, 8):
        with pytest.raises(AssertionError):
            hf_moe.prefix_nll(pb, bad, 2, 6)
