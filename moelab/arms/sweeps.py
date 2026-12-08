"""Config-only ablations from the MoE handbook: expert granularity, shared experts, dense-first layers.

Every arm uses the ``bal-bias-seq`` recipe of experiments.balance_runs (sigmoid scores, aux-free bias balancing plus a
1e-4 sequence loss, 30M tokens), so the 64 x 128 top-8 reference is ``bal-bias-seq`` / ``bal-bias-seq-s1`` (not rerun).

    gran-*     total FFN width 8,192 and active width 1,024 held fixed; experts x width = 8x1024 ... 256x32.
               The top-1 arm uses softmax scores with norm_topk=False (Switch): with renormalisation a single kept
               score is always 1 and the router would get no gradient.  All other arms keep sigmoid + norm_topk.
    shared-*   one routed slot becomes a shared expert of the same width: 63 routed (top-7) + 1 shared x 128, so
               total 8,192 and active 1,024 are unchanged.  The shared expert has weight 1, the routed ones sum to
               route_scale, so its predicted share of the FFN output weight is 1/(1+route_scale): 29% and 50%.
    df-*       first layers dense (d_ff = 1,024 = the active expert width, so active parameters are equal in every
               arm); df-0 is the existing baseline.  Total parameters shrink as layers go dense.
"""
from __future__ import annotations

from ..experiments import _bal

GRAN = {'8x1024': (8, 1, 1024), '16x512': (16, 2, 512), '32x256': (32, 4, 256),
        '128x64': (128, 16, 64), '256x32': (256, 32, 32)}
SHARED = {'rs2.5': 2.5, 'rs1': 1.0}
DENSE_FIRST = {'df-1': tuple(range(1, 12)), 'df-3': tuple(range(3, 12)), 'df-alt': tuple(range(1, 12, 2))}
SEEDS = {'': 0, '-s1': 1}


def runs():
    out = {}
    for suf, seed in SEEDS.items():
        for tag, (e, k, d) in GRAN.items():
            kw = dict(score='softmax', norm_topk=False) if k == 1 else {}
            if k >= 16:             # 16-32 copies per token: recompute expert activations, chunk the LM head (80 GB)
                kw.update(recompute=True, ce_chunk=4096)
            n = f'gran-{tag}{suf}'
            out[n] = _bal(n, n_experts=e, top_k=k, d_expert=d, balance='bias', seq_aux=1e-4, seed=seed, save='', **kw)
        for tag, rs in SHARED.items():
            n = f'shared-{tag}{suf}'
            out[n] = _bal(n, n_experts=63, top_k=7, d_expert=128, d_shared=128, route_scale=rs, balance='bias',
                          seq_aux=1e-4, seed=seed, save='')
        for tag, ml in DENSE_FIRST.items():
            n = f'{tag}{suf}'
            out[n] = _bal(n, moe_layers=ml, balance='bias', seq_aux=1e-4, seed=seed, save='')
    return out


def waves():
    r = runs()
    return {'gran': [n for n in r if n.startswith('gran-')],
            'shared': [n for n in r if n.startswith('shared-')],
            'densefirst': [n for n in r if n.startswith('df-')]}
