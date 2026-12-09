"""Balancer shootout (issue #20): per-batch quantile balancing (+EMA), linear-step bias, sigmoid+aux, softmax+z-loss,
and a forced-even control (random logits; throughput ceiling only, its loss is not a quality result).
Protocol = the balance runs (30M tokens, ``_bal``).  Baselines already on main: bal-bias, bal-aux-1e-3 (+ -s1)."""
from moelab.experiments import _bal

_ARMS = {
    'quantile':     dict(balance='quantile', seq_aux=0.0),
    'quantile-ema': dict(balance='quantile', seq_aux=0.0, quantile_ema=0.9),
    'linear-bias':  dict(balance='bias', bias_update='linear', bias_gamma=3e-3, seq_aux=0.0),
    'aux-sigmoid':  dict(balance='aux', aux_alpha=0.001, seq_aux=0.0),
    'zloss-softmax': dict(score='softmax', balance='aux', aux_alpha=0.001, seq_aux=0.0, z_loss=1e-3),
}


def runs():
    out = {}
    for tag, kw in _ARMS.items():
        for s in (0, 1):
            n = f'sh-{tag}' + ('' if s == 0 else f'-s{s}')
            out[n] = _bal(n, **kw, seed=s)
    out['sh-forced-even'] = _bal('sh-forced-even', balance='none', seq_aux=0.0, force_even=True, seed=0)
    return out


def waves():
    return {'shootout': list(runs())}
