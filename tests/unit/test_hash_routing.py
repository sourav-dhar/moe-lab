import torch

from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg
from tests.helpers import assert_causal

torch.set_default_dtype(torch.float64)


def layer(E=16, k=4, seed=0, vocab=50, **kw):
    c = MoECfg(n_experts=E, top_k=k, d_expert=8, router='hash', hash_seed=seed, hash_vocab=vocab, route_scale=1.0, **kw)
    return MoE(16, c, 1)


def test_same_token_same_experts():
    m = layer()
    tok = torch.tensor([3, 7, 3, 3, 7])
    _, _, idx, _ = m.route(torch.randn(5, 16), tok)
    assert torch.equal(idx[0], idx[2]) and torch.equal(idx[0], idx[3]) and torch.equal(idx[1], idx[4])


def test_distinct_experts_and_weights():
    m = layer()
    _, _, idx, w = m.route(torch.randn(50, 16), torch.arange(50))
    assert all(len(set(r.tolist())) == 4 for r in idx)
    assert torch.allclose(w, torch.full_like(w, 0.25))


def test_seed_changes_table_and_is_deterministic():
    assert torch.equal(layer(seed=1).hash_table, layer(seed=1).hash_table)
    assert not torch.equal(layer(seed=1).hash_table, layer(seed=2).hash_table)


def test_router_gets_no_gradient_and_no_aux():
    m = layer(seq_aux=1e-4)
    m.train()
    x = torch.randn(2, 5, 16, requires_grad=True)
    m(x, torch.randint(0, 50, (2, 5))).sum().backward()
    assert m.router.grad is None or float(m.router.grad.abs().max()) == 0
    assert float(m.aux) == 0
    assert m.w_gu.grad is not None


def test_uniform_tokens_uniform_load():
    m = layer(E=16, k=4, vocab=1600)
    m.eval()
    m(torch.randn(1, 1600, 16), torch.arange(1600).view(1, -1))
    cnt = torch.tensor(m.read_stats()['counts'], dtype=torch.float64)
    assert float((cnt.max() - cnt.mean()) / cnt.mean()) < 0.25 and int((cnt == 0).sum()) == 0


def test_causal_model_and_layer():
    cfg = ModelCfg(vocab=97, n_layer=2, width=32, n_head=4, ffn='moe', d_ff=64,
                   moe=MoECfg(n_experts=8, top_k=2, d_expert=8, router='hash', hash_vocab=97))
    m = GPT(cfg)
    assert_causal(m, torch.randint(0, 97, (2, 12)), 5)
    ml = layer()
    toks = torch.randint(0, 50, (2, 8))
    assert_causal(lambda x: ml(x, toks), torch.randn(2, 8, 16), 3)


def test_other_routers_unchanged_by_token_arg():
    c = MoECfg(n_experts=8, top_k=2, d_expert=8, balance='none', seq_aux=0.0)
    m = MoE(16, c, 1)
    x = torch.randn(2, 5, 16)
    assert torch.equal(m(x), m(x, torch.zeros(2, 5, dtype=torch.long)))


def test_arms_registered_and_configurable():
    from moelab import arms, experiments
    from moelab.train import DEFAULTS, model_cfg
    r = experiments.all_runs()
    assert set(arms.waves()['hash']) <= set(r)
    c = dict(DEFAULTS, **r['rt-hash'])
    assert model_cfg(c).moe.router == 'hash' and c['balance'] == 'none'
