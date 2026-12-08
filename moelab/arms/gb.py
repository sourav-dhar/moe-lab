"""Global-batch load balancing (issue #8): Switch loss with f_i counted over the last W forward passes."""
from moelab.experiments import _bal

_SM = dict(score='softmax', balance='aux', seq_aux=0.0, aux_alpha=0.001)


def runs():
    return {f'bal-gb-w{w}' + ('' if s == 0 else f'-s{s}'): _bal(f'bal-gb-w{w}' + ('' if s == 0 else f'-s{s}'),
                                                                 **_SM, aux_window=w, seed=s)
            for w in (8, 64) for s in (0, 1)}


def waves():
    return {'gb': list(runs())}
