"""Muon vs AdamW at tier-0 (issue #22).  Same recipe, data and schedule as ``bal-bias-seq`` / ``bal-bias-seq-s1``
(not rerun: they are the AdamW arms, peak LR 2e-3, which the README's tune-both-sides section tuned for AdamW);
only ``optimizer`` and ``lr`` differ.  Muon gets two peak learning rates and no further tuning.  See moelab/muon.py.
"""
from __future__ import annotations

from ..experiments import _bal

LRS = {'opt-muon': 2e-3, 'opt-muon-lr1e-3': 1e-3}


def runs():
    out = {}
    for base, lr in LRS.items():
        for suf, seed in (('', 0), ('-s1', 1)):
            n = base + suf
            out[n] = _bal(n, balance='bias', seq_aux=1e-4, seed=seed, optimizer='muon', lr=lr, save='')
    return out


def waves():
    return {'muon': list(runs())}
