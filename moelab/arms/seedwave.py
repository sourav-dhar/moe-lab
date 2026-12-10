"""Pre-registered seed wave (docs/PREREGISTRATION_seedwave.md): seeds 2, 3, 4 of the arms whose two-seed result was
inconclusive, plus the two baselines.  Each new run is the seed-0 original with only ``name``, ``seed`` and ``save`` changed
(``save=''``: no checkpoint); hash routing also moves ``hash_seed`` with ``seed``, as ``rt-hash-s1`` does.  The seed sets the
initialisation; the data order is the fixed one used by every run in the repo."""
from __future__ import annotations

NEW_SEEDS = (2, 3, 4)
TIER_A = ('bal-bias', 'bal-bias-seq', 'rt-group-g8-m4', 'rt-hash', 'shared-rs1', 'shared-rs2.5', 'df-1', 'df-3')
TIER_B = ('df-alt', 'gran-256x32', 'gran-128x64', 'rt-sinkhorn')


def originals():
    from ..experiments import balance_runs
    from . import group, hash as hash_, sinkhorn, sweeps
    out = {}
    for f in (balance_runs, group.runs, hash_.runs, sinkhorn.runs, sweeps.runs):
        out.update(f())
    return out


def derive(cfg, name, seed):
    c = dict(cfg, name=name, seed=seed, save='')
    if c.get('router') == 'hash':
        c['hash_seed'] = seed
    return c


def runs():
    base = originals()
    return {f'{n}-s{s}': derive(base[n], f'{n}-s{s}', s) for n in TIER_A + TIER_B for s in NEW_SEEDS}


def waves():
    return {'seedwave-a': [f'{n}-s{s}' for n in TIER_A for s in NEW_SEEDS],
            'seedwave-b': [f'{n}-s{s}' for n in TIER_B for s in NEW_SEEDS]}
