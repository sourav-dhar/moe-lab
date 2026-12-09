"""Balancer shootout (issue #20): quantile balancing, linear-step bias, sigmoid+aux, softmax+z-loss, and a forced-even
control (random logits; throughput ceiling only, its loss is not a quality result).
Protocol = the balance runs (30M tokens, ``_bal``).  Baselines already on main: bal-bias, bal-aux-1e-3 (+ -s1).
Arm names are fixed by the runs already on disk.  sh-quantile and sh-quantile-ema were run first as the same-batch
solve, which is now balance='quantile_oracle' (non-causal ceiling, NOT the cited method; sh-quantile-ema ran with the
EMA starting from zero, before it was seeded with the first solve).  sh-quantile-lag is the paper-faithful lagged
single update.  sh-linear-bias changes bias_update AND bias_gamma (3e-3); sh-linear-bias-g1e-3 is the matched-gamma arm."""
from moelab.experiments import _bal

_ARMS = {
    'quantile':     dict(balance='quantile_oracle', seq_aux=0.0),                      # oracle (non-causal), see docstring
    'quantile-ema': dict(balance='quantile_oracle', seq_aux=0.0, quantile_ema=0.9),    # oracle (non-causal)
    'quantile-lag': dict(balance='quantile', seq_aux=0.0),                             # lagged single update, causal
    'linear-bias':  dict(balance='bias', bias_update='linear', bias_gamma=3e-3, seq_aux=0.0),
    'linear-bias-g1e-3': dict(balance='bias', bias_update='linear', bias_gamma=1e-3, seq_aux=0.0),   # matched gamma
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
