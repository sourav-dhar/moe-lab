"""Sinkhorn balanced selection (BASE Layers 2103.16716, S-BASE 2202.01169): training picks experts from a Sinkhorn-balanced
copy of the softmax scores, gate weights stay the raw scores.  Same recipe as the ``_bal`` arms with softmax scores, no
balance loss and 8 iterations.  Baselines on main: bal-aux-1e-3(-s1) (softmax + Switch aux 1e-3) and bal-bias(-s1)
(sigmoid + bias update; its score function differs from this arm)."""
from ..experiments import _bal


def runs():
    h = dict(router='sinkhorn', sinkhorn_iters=8, score='softmax', balance='none', seq_aux=0.0)
    return {'rt-sinkhorn': _bal('rt-sinkhorn', **h), 'rt-sinkhorn-s1': _bal('rt-sinkhorn-s1', **h, seed=1)}


def waves():
    return {'sinkhorn': ['rt-sinkhorn', 'rt-sinkhorn-s1']}
