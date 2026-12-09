"""Worker side of the expert-parallel tests: every case runs inside each spawned rank (gloo, float64) and compares
the EP result with a single-device reference computed from the same seed on the full batch."""
import copy
import os

import torch
import torch.distributed as dist

from moelab import ep
from moelab.model import GPT, ModelCfg
from moelab.moe import MoE, MoECfg

TOL = 1e-10


def _cfg(**kw):
    base = dict(n_experts=8, top_k=2, d_expert=6, score='sigmoid', balance='bias', seq_aux=0.0, router_init=0.3,
                backend='loop')
    base.update(kw)
    return MoECfg(**base)


def _ref_and_ep(c, C, group, seed=0):
    torch.manual_seed(seed)
    ref = MoE(C, c, 2)
    ref.router.data.normal_(0, 0.5)
    ref.bias.normal_(0, 0.1)
    e = ep.EPMoE.from_moe(ref, group)
    return ref, e


def _close(a, b, what):
    d = (a - b).abs().max().item() if a.numel() else 0.0
    assert d < TOL, f'{what}: max diff {d}'


def uneven(world):
    """Token counts per rank that differ, with a rank at 0 and a rank at 1 (every rank knows the whole list)."""
    return {2: [[0, 9], [1, 9]], 4: [[0, 1, 7, 12], [12, 0, 1, 5]]}[world]


def _batch(rank, world, ns=None, C=16, seed=1):
    ns = ns or [12] * world
    torch.manual_seed(seed)
    x = torch.randn(sum(ns), C)
    a = sum(ns[:rank])
    return x, x[a:a + ns[rank]]


def layer_case(c, group, rank, world, mask=None, bias=None, overlap=False, ns=None):
    """Forward output, input grads, router grad and the expert-gradient slices all equal the single device."""
    C = 16
    ref, e = _ref_and_ep(c, C, group)
    if mask is not None:
        ref.keep = e.keep = mask
    if bias is not None:
        ref.bias.copy_(bias)
        e.bias.copy_(bias)
    e.overlap = overlap
    ns = ns or [12] * world
    xg, xl = _batch(rank, world, ns, C=C)
    xr = xg.clone().requires_grad_(True)
    yr = ref(xr[None]).reshape(-1, C)
    w = torch.randn(xg.shape[0], C, generator=torch.Generator().manual_seed(5))
    (yr * w).sum().backward()                          # global loss = sum over ranks of the local sums
    n, a = ns[rank], sum(ns[:rank])
    xe = xl.clone().requires_grad_(True)
    ye = e(xe[None]).reshape(-1, C)
    _close(ye, yr[a:a + n], 'forward')
    (ye * w[a:a + n]).sum().backward()
    _close(xe.grad, xr.grad[a:a + n], 'input grad')
    # no averaging here (sum loss): replicated grads need a plain sum, expert grads are already the full sum
    r = e.router.grad.clone()
    dist.all_reduce(r, group=group)
    _close(r, ref.router.grad, 'router grad')
    El = c.n_experts // world
    sl = slice(rank * El, (rank + 1) * El)
    _close(e.w_gu.grad, ref.w_gu.grad[sl], 'w_gu grad')
    _close(e.w_d.grad, ref.w_d.grad[sl], 'w_d grad')
    return e, ref


def case_forward_backward(group, rank, world):
    for backend in ('loop', 'bmm'):
        layer_case(_cfg(backend=backend), group, rank, world)
    layer_case(_cfg(score='softmax', norm_topk=False, d_shared=0), group, rank, world)


def case_uneven_and_empty(group, rank, world):
    E = 8
    # all experts of the last rank (and one more) are forbidden: that rank receives zero tokens, an expert has zero tokens
    keep = torch.ones(E, dtype=torch.bool)
    keep[E - E // world:] = False
    keep[0] = False
    layer_case(_cfg(), group, rank, world, mask=keep)
    # heavy skew onto expert 1: one rank is hot
    bias = torch.zeros(E)
    bias[1] = 50.0
    layer_case(_cfg(), group, rank, world, bias=bias)
    # only one expert's worth of token capacity: top_k = 1 collapsed on expert 1
    layer_case(_cfg(top_k=1), group, rank, world, bias=bias)


def case_uneven_tokens(group, rank, world):
    """Different N per rank, including a rank with 0 tokens and one with 1: dropless, capacity, overlap, both."""
    bias = torch.zeros(8)
    bias[2] = 3.0
    for ns in uneven(world):
        layer_case(_cfg(), group, rank, world, ns=ns)
        layer_case(_cfg(), group, rank, world, ns=ns, overlap=True)
        for cf in (0.5, 1.25):
            e, ref = layer_case(_cfg(capacity_factor=cf), group, rank, world, bias=bias, ns=ns)
            d = e.log_dropped.clone()
            dist.all_reduce(d, group=group)
            assert float(d) == float(ref.log_dropped), (ns, cf, float(d), float(ref.log_dropped))


def case_bias_update(group, rank, world):
    """update_bias on uneven batches: the replicated bias equals the single-device bias on every rank."""
    c = _cfg(bias_gamma=0.05)
    for ns in uneven(world):
        for overlap in (False, True):
            e, ref = layer_case(c, group, rank, world, ns=ns, overlap=overlap)
            assert float(ref.step_counts.sum()) > 0
            e.update_bias()
            ref.update_bias()
            _close(e.bias, ref.bias, 'bias after update')
            assert float(e.bias.abs().sum()) > 0
            assert float(e.step_counts.sum()) == 0


def case_capacity(group, rank, world):
    for cf in (0.5, 1.0, 1.25):
        bias = torch.zeros(8)
        bias[2] = 3.0
        e, ref = layer_case(_cfg(capacity_factor=cf), group, rank, world, bias=bias)
        d_ep = e.log_dropped.clone()
        dist.all_reduce(d_ep, group=group)
        assert float(ref.log_dropped) > 0, 'capacity case must drop something'
        assert float(d_ep) == float(ref.log_dropped), (cf, float(d_ep), float(ref.log_dropped))


def case_overlap(group, rank, world):
    layer_case(_cfg(), group, rank, world, overlap=True)
    layer_case(_cfg(), group, rank, world, overlap=True,
               mask=torch.tensor([True, False, True, True, False, True, True, True]))


def case_from_moe_guards(group, rank, world):
    ref = MoE(16, _cfg(), 2)
    ref.track = {}
    try:
        ep.EPMoE.from_moe(ref, group)
    except AssertionError:
        pass
    else:
        raise AssertionError('from_moe must refuse a layer with track set')


def _tiny_gpt(c):
    torch.manual_seed(3)
    return GPT(ModelCfg(vocab=61, n_layer=2, width=16, n_head=2, ffn='moe', moe=c))


def case_gpt_step(group, rank, world):
    c = _cfg(n_experts=8, top_k=2, seq_aux=0.01, balance='bias')
    ref = _tiny_gpt(c)
    for m in ref.moes():
        m.router.data.normal_(0, 0.4)
    model = copy.deepcopy(ref)
    ep.shard_model(model, group)
    g = torch.Generator().manual_seed(9)
    B = 2 * world
    idx = torch.randint(0, 61, (B, 8), generator=g)
    tgt = torch.randint(0, 61, (B, 8), generator=g)
    lr = ref(idx, tgt) + ref.aux_loss()
    lr.backward()
    b = B // world
    sl = slice(rank * b, (rank + 1) * b)
    le = model(idx[sl], tgt[sl]) + model.aux_loss()
    le.backward()
    lg = le.detach().clone()
    dist.all_reduce(lg, group=group)
    _close(lg / world, lr.detach(), 'loss')
    ep.sync_replicated_grads(model, ep_group=group)
    El = 8 // world
    pe = dict(model.named_parameters())
    for n, p in ref.named_parameters():
        q = pe[n].grad
        if getattr(pe[n], '_ep_sharded', False):
            p = p.grad[rank * El:(rank + 1) * El]
        else:
            p = p.grad
        _close(q, p, n)
    # one optimiser step keeps the two models identical
    o1 = torch.optim.SGD(ref.parameters(), lr=0.1)
    o2 = torch.optim.SGD(model.parameters(), lr=0.1)
    o1.step()
    o2.step()
    for n, p in ref.named_parameters():
        q = pe[n]
        _close(q, p[rank * El:(rank + 1) * El] if getattr(q, '_ep_sharded', False) else p, 'after step ' + n)


def case_grid(group, rank, world):
    """DP x EP grid on 4 ranks (EP=2, DP=2), uneven tokens: grads after sync equal the single-device reference of
    the global loss (mean over ranks of the per-rank sums), so a wrong DP or world scale fails."""
    if world != 4:
        return
    grid = ep.make_grid(2)
    c = _cfg()
    C = 16
    for ns in ([12, 12, 12, 12], [0, 5, 3, 7]):
        torch.manual_seed(0)
        ref = MoE(C, c, 2)
        ref.router.data.normal_(0, 0.5)
        e = ep.EPMoE.from_moe(ref, grid.ep_group)
        xg, xl = _batch(rank, world, ns, C=C)
        w = torch.randn(sum(ns), C, generator=torch.Generator().manual_seed(5))
        a = sum(ns[:rank])
        (ref(xg[None]).reshape(-1, C) * w).sum().div(world).backward()
        (e(xl[None]).reshape(-1, C) * w[a:a + ns[rank]]).sum().backward()
        ep.sync_replicated_grads(e, grid=grid)
        El = 8 // grid.ep
        sl = slice(grid.ep_rank * El, (grid.ep_rank + 1) * El)
        _close(e.router.grad, ref.router.grad, f'grid router grad {ns}')
        _close(e.w_gu.grad, ref.w_gu.grad[sl], f'grid w_gu grad {ns}')
        _close(e.w_d.grad, ref.w_d.grad[sl], f'grid w_d grad {ns}')


CASES = [case_forward_backward, case_uneven_and_empty, case_uneven_tokens, case_bias_update, case_capacity,
         case_overlap, case_from_moe_guards, case_gpt_step, case_grid]


def worker(rank, world, port):
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    ep.init_process_group(rank, world, backend='gloo', port=port, timeout_s=60)
    group = dist.group.WORLD
    try:
        for fn in CASES:
            fn(group, rank, world)
            dist.barrier()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    finally:
        pass
    dist.destroy_process_group()
