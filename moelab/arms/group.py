"""Group/node-limited routing (issue #9): 64 experts in 8 groups of 8 (one group = one GPU or node in the EP sim);
every token may use experts from at most m groups.  Same recipe as bal-bias (sigmoid + bias), seeds 0 and 1."""
from ..experiments import _bal


def runs():
    out = {}
    for m in (1, 2, 4):
        for seed in (0, 1):
            n = f'rt-group-g8-m{m}' + ('' if seed == 0 else f'-s{seed}')
            extra = {'seed': seed} if seed else {}
            out[n] = _bal(n, balance='bias', seq_aux=0.0, n_group=8, topk_group=m, **extra)
    return out


def waves():
    return {'group': list(runs())}
