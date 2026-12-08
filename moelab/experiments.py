"""Every training run in the study, in one place.  The notebooks and the Modal launcher both read this file,
so a run's result key, its config and the notebook that reports it can never drift apart.

The design holds two things fixed across the core comparison (notebook 02):

    active FFN width  = 1,024    the dense SwiGLU, or 8 experts x 128, or 1 expert x 1,024, or shared 512 + 4 x 128
    total FFN width   = 8,192    eight times the dense network

so the arms differ only in *how the experts start*, and the dense control differs only in *total parameters*.

    stage      tokens (clock)     runs
    dense      0 -> 50M           dense (saves dense50), dense-s1 (a second seed, saves dense50-s1)
    seam       50M -> 100M        dense-cont + seven conversions of dense50 into an MoE      (notebook 02)
    scratch    0 -> 100M          moe-scratch, dense-full (no restart), dense-wide (8x FFN, 8x active)
    balance    0 -> 30M           16 balancing / router / capacity variants from scratch       (notebook 03)
    growth     50M -> 75M -> 100M dense -> 16 experts -> 64 experts, nine ways                 (notebook 04)
"""
from __future__ import annotations

from .profiles import P

M50, M100 = 50_000_000, 100_000_000


def S(x):
    return int(x * P()['scale'])


def _cfg(**kw):
    """Profile base, then the run's own keys; token amounts written here are scaled to the profile."""
    for k in ('t0', 'tokens', 'horizon', 'prob_tokens', 'eval_every'):
        if k in kw:
            kw[k] = S(kw[k])
    c = dict(P()['base'])
    c.update(kw)
    if P()['scale'] != 1.0 and 'horizon' in kw and kw['horizon'] < 2_000_000:
        c.setdefault('warmup', max(1, kw['horizon'] // 50))
    return c


def H():
    return P()['base'].get('d_ff', 1024)


def HE():
    return P()['base'].get('d_expert', 128)


MOE = dict(ffn='moe', n_experts=64, top_k=8)


# ------------------------------------------------------------------ 01 dense
def dense_runs():
    return {
        'dense':      _cfg(name='dense', ffn='dense', t0=0, tokens=M50, horizon=M100, save='dense50'),
        'dense-s1':   _cfg(name='dense-s1', ffn='dense', t0=0, tokens=M50, horizon=M100, save='dense50-s1', seed=1),
        'dense-full': _cfg(name='dense-full', ffn='dense', t0=0, tokens=M100, horizon=M100),
        'dense-wide': _cfg(name='dense-wide', ffn='dense', d_ff=8 * H(), t0=0, tokens=M100, horizon=M100),
    }


# ------------------------------------------------------------------ 02 the seam
def _cont(name, src='dense50', **kw):
    return _cfg(name=name, t0=M50, tokens=M50, horizon=M100, seam=True, **kw)


def up(name, method, src='dense50', **kw):
    init = {'from': src, 'kind': 'upcycle', 'method': method, 'r': kw.pop('r', 0.5)}
    return _cont(name, init=init, trace=True, save=name, **{**MOE, **kw})


def seam_runs():
    h, he = H(), HE()
    return {
        'dense-cont':       _cont('dense-cont', ffn='dense', init={'from': 'dense50', 'kind': 'resume'}, save='dense-cont'),
        # sparse upcycling: 8 full copies, top-1 (exact), and Switch's un-normalised gate (router can learn)
        'up-copy':          up('up-copy', 'copy', n_experts=8, top_k=1, d_expert=h, route_scale=1.0),
        'up-copy-switch':   up('up-copy-switch', 'copy', n_experts=8, top_k=1, d_expert=h, score='softmax',
                               norm_topk=False, route_scale=8.0, balance='aux', aux_alpha=0.01, seq_aux=0.0),
        # fine-grained: 64 experts of 128 = 8 clones of each 128-neuron slice, top-8
        'up-slice':         up('up-slice', 'slice', d_expert=he, route_scale=8.0, router_init=0.0),
        'up-slice-noscale': up('up-slice-noscale', 'slice', d_expert=he, route_scale=1.0, router_init=0.0),
        'up-partition':     up('up-partition', 'partition', d_expert=he, route_scale=h / he),
        'up-drop':          up('up-drop', 'drop', d_expert=he, route_scale=8.0, router_init=0.0, r=0.5),
        'up-shared':        up('up-shared', 'shared', n_experts=60, top_k=4, d_expert=he, d_shared=h // 2,
                               route_scale=(h // 2) / he),
        'moe-scratch':      _cfg(name='moe-scratch', t0=0, tokens=M100, horizon=M100, trace=True, d_expert=he, save='moe-scratch', **MOE),
    }


def lr_runs():
    """Tune both sides: is 2e-3, the dense model's learning rate, right for a freshly upcycled MoE?
    The no-scale conversion behaves like a lower expert learning rate; these runs test that directly."""
    S_ = seam_runs()
    out = {}
    for n in ('dense-cont', 'up-slice', 'up-shared'):
        for lr in (1e-3, 5e-4):
            k = f'{n}-lr{lr:g}'
            out[k] = dict(S_[n], name=k, lr=lr, save=k if S_[n].get('save') else '', trace=False)
    return out


def seed_runs(best='up-drop'):
    """The key comparison again from a second dense seed: the noise floor for every gap in notebook 02."""
    r = seam_runs()[best]
    r = dict(r, name=f'{best}-s1', init=dict(r['init'], **{'from': 'dense50-s1'}), trace=False)
    return {'dense-cont-s1': _cont('dense-cont-s1', ffn='dense', init={'from': 'dense50-s1', 'kind': 'resume'}),
            f'{best}-s1': r}


# ------------------------------------------------------------------ 03 balance
def _bal(name, **kw):
    base = dict(MOE, d_expert=HE(), t0=0, tokens=30_000_000, horizon=30_000_000, trace=True, samples=False,
                eval_every=1_500_000, save=name)
    base.update(kw)
    return _cfg(name=name, **base)


def balance_runs():
    sm = dict(score='softmax', balance='aux', seq_aux=0.0)
    return {
        'bal-none':          _bal('bal-none', score='softmax', balance='none', seq_aux=0.0),
        'bal-none-sigmoid':  _bal('bal-none-sigmoid', balance='none', seq_aux=0.0),
        'bal-aux':           _bal('bal-aux', **sm, aux_alpha=0.01),                    # Switch
        'bal-aux-1e-3':      _bal('bal-aux-1e-3', **sm, aux_alpha=0.001),              # Qwen3's config value
        'bal-aux-1e-1':      _bal('bal-aux-1e-1', **sm, aux_alpha=0.1),                # too strong?
        'bal-aux-seq':       _bal('bal-aux-seq', **sm, aux_alpha=0.01, aux_scope=1),   # scope: each sequence
        'bal-aux-g4':        _bal('bal-aux-g4', **sm, aux_alpha=0.01, aux_scope=4),    # scope: 4 sequences
        'bal-bias':          _bal('bal-bias', balance='bias', seq_aux=0.0),
        'bal-bias-seq':      _bal('bal-bias-seq', balance='bias', seq_aux=1e-4),       # DeepSeek-V3 recipe
        'bal-bias-fast':     _bal('bal-bias-fast', balance='bias', bias_gamma=1e-2),
        'bal-bias-softmax':  _bal('bal-bias-softmax', score='softmax', balance='bias'),
        'bal-cf1':           _bal('bal-cf1', **sm, aux_alpha=0.01, capacity_factor=1.0),
        'bal-cf125':         _bal('bal-cf125', **sm, aux_alpha=0.01, capacity_factor=1.25),
        'bal-zloss':         _bal('bal-zloss', z_loss=1e-3),
        'bal-bf16-router':   _bal('bal-bf16-router', router_fp32=False),
        'bal-init-big':      _bal('bal-init-big', router_init=0.02),
        # noise floor for the from-scratch comparisons: the same two recipes from a second initialisation
        'bal-bias-s1':       _bal('bal-bias-s1', balance='bias', seq_aux=0.0, seed=1),
        'bal-bias-seq-s1':   _bal('bal-bias-seq-s1', balance='bias', seq_aux=1e-4, seed=1),
        'bal-aux-1e-3-s1':   _bal('bal-aux-1e-3-s1', **sm, aux_alpha=0.001, seed=1),
        'bal-dense':         _cfg(name='bal-dense', ffn='dense', t0=0, tokens=30_000_000, horizon=30_000_000,
                                  samples=False, eval_every=1_500_000),
    }


# ------------------------------------------------------------------ 04 growth
def growth_runs():
    he = HE()
    stage_a = _cfg(name='stageA', init={'from': 'dense50', 'kind': 'upcycle', 'method': 'slice'}, ffn='moe',
                   n_experts=16, top_k=8, d_expert=he, route_scale=8.0, router_init=0.0, t0=M50, tokens=25_000_000,
                   horizon=M100, seam=True, trace=True, save='stageA')

    def grow(name, method, k=8, **kw):
        return _cfg(name=name, init={'from': 'stageA', 'kind': 'grow', 'method': method, 'r': 0.5,
                                     'noise': kw.pop('noise', 0.1)},
                    ffn='moe', n_experts=64, top_k=k, d_expert=he, route_scale=8.0, t0=75_000_000,
                    tokens=25_000_000, horizon=M100, seam=True, trace=True, save=name, **kw)

    prob = dict(prob_select=1.0, prob_tokens=5_000_000)
    nobal = dict(balance='none', seq_aux=0.0)
    return {
        'stageA':               stage_a,
        'stageA-cont':          _cfg(name='stageA-cont', init={'from': 'stageA', 'kind': 'resume'}, ffn='moe',
                                     n_experts=16, top_k=8, d_expert=he, route_scale=8.0, t0=75_000_000,
                                     tokens=25_000_000, horizon=M100, seam=True, trace=True, save='stageA-cont'),
        'grow-clone':           grow('grow-clone', 'clone'),
        'grow-clone-prob':      grow('grow-clone-prob', 'clone', **prob),
        'grow-drop':            grow('grow-drop', 'drop'),
        'grow-drop-prob':       grow('grow-drop-prob', 'drop', **prob),
        'grow-noise':           grow('grow-noise', 'noise'),
        'grow-clone-nobal':     grow('grow-clone-nobal', 'clone', **nobal),
        'grow-clone-prob-nobal': grow('grow-clone-prob-nobal', 'clone', **nobal, **prob),
        # 4x the (token, expert) copies: recompute the expert activations in backward and chunk the LM head to fit 80 GB
        'grow-clone-k32':       grow('grow-clone-k32', 'clone', k=32, recompute=True, ce_chunk=4096),
    }


def all_runs():
    out = {}
    for f in (dense_runs, seam_runs, lr_runs, balance_runs, growth_runs):
        out.update(f())
    from . import arms                     # plugin modules: moelab/arms/*.py (names must not collide)
    out.update(arms.runs(existing=out))
    return out


# dependencies: a run can start once the checkpoint it reads exists
def needs(cfg):
    return (cfg.get('init') or {}).get('from')
