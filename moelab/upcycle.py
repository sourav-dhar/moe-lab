"""Growing a mixture-of-experts model from one that already works (Sparse Upcycling).

Dense -> MoE.  The dense SwiGLU has H = 1,024 neurons; neuron j is (gate row j, up row j, down column j), so any
set S of neurons is itself a smaller SwiGLU, and an expert is simply "the network restricted to S".

    copy       every expert = all H neurons (sparse upcycling, Komatsuzaki et al. 2022).  Needs d_expert = H.
               With renormalised weights the chosen copies' weights sum to 1, so the MoE computes exactly the
               dense function, for any router and any k.
    slice      cut H into S = H/h slices; expert e = slice e mod S, so there are E/S clones of every slice.  With
               a zero router every score is equal, every chosen weight is 1/k, and route_scale = k restores each
               slice's weight to 1.  A tiny tie-break in the selection bias (-1e-6 x clone index) makes every
               token choose clone 0 of each slice, so with k = S the MoE is *exactly* the dense network.
    partition  every expert takes a random h of the H neurons (Qwen1.5-MoE / Lightning LM style, overlapping).
               With route_scale = H/h the expected output equals the dense output, but not each token's.
    drop       slice, then redraw a fraction r of every expert's neurons from N(mean, std) of the dense matrix
               (Drop-upcycling, Nakamura et al. 2025; r = 0.5 was their best).  Deliberately not exact.
    shared     a random half of the neurons becomes an always-on shared expert; the routed experts take random
               h-subsets of the other half (the Lightning LM 5B recipe: dense network -> shared + partitioned routed).

MoE -> more experts.  Every expert f becomes m clones f*m + c, which form "family f".

    clone      exact copies; router rows and selection bias copied (+1e-4 noise on the bias to break ties)
    drop       clones c >= 1 redraw a fraction r of their neurons
    noise      exact copies, router rows of the clones perturbed (Amazon's expert upcycling adds noise to the copies)
"""
from __future__ import annotations

import torch

from .model import GPT, ModelCfg
from .moe import MoE, SwiGLU


def _copy_shared_weights(src: GPT, dst: GPT):
    sd = {k: v for k, v in src.state_dict().items() if '.ffn.' not in k}
    missing, unexpected = dst.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all('.ffn.' in k for k in missing), missing


def _neurons(ffn: SwiGLU, S: torch.Tensor):
    """The SwiGLU restricted to neurons S, in the MoE layer's layout: w_gu [C, 2h] (gate | up), w_d [h, C]."""
    H = ffn.H
    W = ffn.gate_up.weight
    g, u = W[:H][S], W[H:][S]
    return torch.cat([g, u], 0).t().contiguous(), ffn.down.weight[:, S].t().contiguous()


def _redraw(w_gu, w_d, ffn: SwiGLU, r: float, gen: torch.Generator):
    """Re-initialise a fraction r of an expert's neurons from N(mean, std) of the dense matrices (Drop-upcycling)."""
    h = w_d.shape[0]
    n = int(round(r * h))
    if n == 0:
        return w_gu, w_d
    j = torch.randperm(h, generator=gen)[:n]
    H = ffn.H
    W = ffn.gate_up.weight
    stats = [(W[:H].mean(), W[:H].std()), (W[H:].mean(), W[H:].std()), (ffn.down.weight.mean(), ffn.down.weight.std())]
    w_gu, w_d = w_gu.clone(), w_d.clone()
    C = w_gu.shape[0]
    (mg, sg), (mu, su), (md, sd) = stats
    w_gu[:, j] = (torch.randn(C, n, generator=gen, dtype=torch.float64) * float(sg) + float(mg)).to(w_gu.dtype)
    w_gu[:, h + j] = (torch.randn(C, n, generator=gen, dtype=torch.float64) * float(su) + float(mu)).to(w_gu.dtype)
    w_d[j, :] = (torch.randn(n, C, generator=gen, dtype=torch.float64) * float(sd) + float(md)).to(w_d.dtype)
    return w_gu, w_d


@torch.no_grad()
def dense_to_moe(dense: GPT, cfg: ModelCfg, method: str, r: float = 0.5, seed: int = 0) -> GPT:
    assert cfg.ffn == 'moe'
    moe = GPT(cfg).to(dense.wte.weight.device, dense.wte.weight.dtype)
    _copy_shared_weights(dense, moe)
    gen = torch.Generator().manual_seed(seed)
    mc = cfg.moe
    E, h, H = mc.n_experts, mc.d_expert, dense.cfg.d_ff
    for bd, bm in zip(dense.blocks, moe.blocks):
        ffn, m = bd.ffn, bm.ffn
        assert isinstance(ffn, SwiGLU) and isinstance(m, MoE)
        dev = m.w_gu.device
        if method == 'copy':
            assert h == H, 'copy upcycling keeps the full width'
            wg, wd = _neurons(ffn, torch.arange(H, device=dev))
            m.w_gu.copy_(wg.expand(E, -1, -1))
            m.w_d.copy_(wd.expand(E, -1, -1))
            m.family.fill_(0)
        elif method in ('slice', 'drop'):
            S = H // h
            assert S * h == H and E % S == 0
            for e in range(E):
                j = e % S
                wg, wd = _neurons(ffn, torch.arange(j * h, (j + 1) * h, device=dev))
                if method == 'drop':
                    wg, wd = _redraw(wg.cpu(), wd.cpu(), _cpu(ffn), r, gen)
                m.w_gu[e].copy_(wg)
                m.w_d[e].copy_(wd)
                m.family[e] = j
                m.bias[e] = -1e-6 * (e // S)
            m.router.zero_()
        elif method == 'partition':
            for e in range(E):
                S = torch.randperm(H, generator=gen)[:h].sort().values.to(dev)
                wg, wd = _neurons(ffn, S)
                m.w_gu[e].copy_(wg)
                m.w_d[e].copy_(wd)
        elif method == 'shared':
            perm = torch.randperm(H, generator=gen)
            hs = mc.d_shared
            assert hs and hs < H
            sh, rest = perm[:hs].sort().values.to(dev), perm[hs:]
            wg, wd = _neurons(ffn, sh)
            m.shared.gate_up.weight.copy_(torch.cat([wg[:, :hs], wg[:, hs:]], 1).t())
            m.shared.down.weight.copy_(wd.t())
            for e in range(E):
                S = rest[torch.randperm(len(rest), generator=gen)[:h]].sort().values.to(dev)
                wg, wd = _neurons(ffn, S)
                m.w_gu[e].copy_(wg)
                m.w_d[e].copy_(wd)
        else:
            raise ValueError(method)
    return moe


def _cpu(ffn: SwiGLU) -> SwiGLU:
    if ffn.gate_up.weight.device.type == 'cpu':
        return ffn
    c = SwiGLU(ffn.gate_up.weight.shape[1], ffn.H).to(ffn.gate_up.weight.dtype)
    c.load_state_dict({k: v.cpu() for k, v in ffn.state_dict().items()})
    return c


@torch.no_grad()
def grow_experts(src: GPT, cfg: ModelCfg, method: str = 'clone', r: float = 0.5, noise: float = 1e-2,
                 seed: int = 0) -> GPT:
    """E experts -> m*E experts: expert f*m + c is clone c of expert f (family f)."""
    dst = GPT(cfg).to(src.wte.weight.device, src.wte.weight.dtype)
    _copy_shared_weights(src, dst)
    gen = torch.Generator().manual_seed(seed)
    for bs, bd in zip(src.blocks, dst.blocks):
        a, b = bs.ffn, bd.ffn
        E0, E1 = a.c.n_experts, b.c.n_experts
        m_ = E1 // E0
        assert m_ * E0 == E1 and a.c.d_expert == b.c.d_expert
        if a.shared is not None:
            b.shared.load_state_dict(a.shared.state_dict())
        rstd = float(a.router.std())
        for f in range(E0):
            for c in range(m_):
                e = f * m_ + c
                wg, wd = a.w_gu[f], a.w_d[f]
                if method == 'drop' and c > 0:
                    wg, wd = _redraw_expert(wg, wd, a, r, gen)
                b.w_gu[e].copy_(wg)
                b.w_d[e].copy_(wd)
                row = a.router[f].clone()
                if method == 'noise' and c > 0:
                    row += (torch.randn(row.shape, generator=gen, dtype=torch.float64) * noise * rstd).to(row)
                b.router[e].copy_(row)
                b.bias[e] = a.bias[f] + float(torch.randn((), generator=gen)) * 1e-4
                b.family[e] = f
    return dst


def _redraw_expert(wg, wd, moe: MoE, r, gen):
    """Drop-upcycling for an expert: redraw a fraction r of its neurons from the layer's expert-weight statistics."""
    h = wd.shape[0]
    n = int(round(r * h))
    j = torch.randperm(h, generator=gen)[:n]
    wg, wd = wg.detach().cpu().clone(), wd.detach().cpu().clone()
    G, U, D = moe.w_gu[..., :h], moe.w_gu[..., h:], moe.w_d
    C = wg.shape[0]
    for cols, M in ((j, G), (h + j, U)):
        wg[:, cols] = (torch.randn(C, n, generator=gen, dtype=torch.float64) * float(M.std()) + float(M.mean())).to(wg.dtype)
    wd[j, :] = (torch.randn(n, C, generator=gen, dtype=torch.float64) * float(D.std()) + float(D.mean())).to(wd.dtype)
    return wg.to(moe.w_gu.device), wd.to(moe.w_d.device)
