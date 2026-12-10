"""The deletion-tuning experiment on one trained MoE checkpoint: data selection and the arms (see ``deletion``).

Target domain  = documents whose keyword topic (``analysis.TOPICS`` / ``analysis.doc_topics``) is ``topic``.
Off-domain     = every other document (including untagged ones).  Training and calibration use train.bin documents,
validation uses val.bin documents, so the validation documents are disjoint from everything the arms saw.

Arms (one seed): base | dt_routed (mask logits only, Wanda init on routed tokens) | dt_blind (same, router-blind
init) | wanda_routed / wanda_blind (one-shot masking at the sparsity dt_routed ended with) | expert_{reap,freq,random}
(whole experts removed, the same number of parameters) | fft (full fine-tuning, same batches and steps).
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import deletion as dl

EOT = 50256


# ------------------------------------------------------------------ documents
def doc_spans(tokens, eot=EOT):
    """(starts, ends) of the documents of a token stream; a document ends after its <|endoftext|>."""
    t = np.asarray(tokens)
    ends = np.nonzero(t == eot)[0] + 1
    if len(ends) == 0 or ends[-1] != len(t):
        ends = np.append(ends, len(t))
    starts = np.concatenate([[0], ends[:-1]])
    return starts.astype(np.int64), ends.astype(np.int64)


def label_spans(tokens, starts, ends, offset=0):
    """Topic index per document (-1 = untagged), by the keyword scheme of ``analysis.doc_topics``."""
    from .analysis import doc_topics
    x = np.asarray(tokens[starts[0] + offset: ends[-1] + offset])
    lab, names = doc_topics(x[None, :])
    lab = lab[0]
    base = starts[0]
    return np.array([lab[s - base] for s in starts], dtype=np.int16), names


def windows_from_spans(tokens, starts, ends, T, max_windows=None):
    """Concatenate the given documents and cut non-overlapping windows of T+1 tokens: LongTensor [N, T+1]."""
    parts = [np.asarray(tokens[s:e]) for s, e in zip(starts, ends)]
    if not parts:
        return torch.zeros(0, T + 1, dtype=torch.long)
    flat = np.concatenate(parts).astype(np.int64)
    n = len(flat) // (T + 1)
    if max_windows is not None:
        n = min(n, max_windows)
    return torch.from_numpy(flat[:n * (T + 1)].reshape(n, T + 1))


def build_domain_data(train_tokens, train_tags, val_tokens, val_tags, topic_idx, T, n_train, n_val_target, n_val_off):
    """train_tags / val_tags: (starts, ends, labels).  Returns windows for train (target), val target, val off-domain."""
    ts, te, tl = train_tags
    vs, ve, vl = val_tags
    sel = tl == topic_idx
    tr = windows_from_spans(train_tokens, ts[sel], te[sel], T, n_train)
    vt = windows_from_spans(val_tokens, vs[vl == topic_idx], ve[vl == topic_idx], T, n_val_target)
    vo = windows_from_spans(val_tokens, vs[vl != topic_idx], ve[vl != topic_idx], T, n_val_off)
    return {'train': tr, 'val_target': vt, 'val_off': vo, 'target_tokens_available': int((te - ts)[sel].sum())}


# ------------------------------------------------------------------ the arms
def _eval_both(model, data, cfg, ac):
    t = dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac)
    o = dl.evaluate(model, data['val_off'], cfg['eval_batch'], ac)
    return {'target': t['loss'], 'off': o['loss'], 'maxvio_target': t['maxvio_mean'], 'maxvio_off': o['maxvio_mean']}


def _batches(data, B):
    w = data['train']

    def get(t):
        i = (t * B) % max(1, len(w) - B + 1)
        b = w[i:i + B]
        return b[:, :-1], b[:, 1:]
    return get


def _cuda_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _cuda_peak_gib():
    return torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0.0


def _to(dev, get):
    def g(t):
        x, y = get(t)
        return x.to(dev), y.to(dev)
    return g


def run_arms(load_model, data, cfg, save, ac=None, log=print, only=None):
    """``load_model()`` -> a fresh copy of the checkpoint on the device; ``save(name, dict)`` is called as each arm ends.

    cfg keys: steps, batch, eta, noise, dt_lr, alpha (a0, a1), lam, fft_lr, eval_batch, eval_every, calib_windows,
    scope, seed, thresholds."""
    only = set(only) if only else None

    def want(a):
        return only is None or a in only
    dev = next(load_model().parameters()).device
    get = _to(dev, _batches(data, cfg['batch']))
    calib = [data['train'][i:i + cfg['eval_batch'], :-1].to(dev) for i in range(0, cfg['calib_windows'], cfg['eval_batch'])]
    calib_xy = [(c, torch.roll(c, -1, 1)) for c in calib]
    out = {}

    def base_info():
        return {'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', 'cfg': cfg,
                'train_windows': int(len(data['train'])), 'val_target_windows': int(len(data['val_target'])),
                'val_off_windows': int(len(data['val_off']))}

    def finish(name, res, t0):
        res.update(base_info())
        res['wall_s'] = time.perf_counter() - t0
        res['peak_mem_gib'] = _cuda_peak_gib()
        out[name] = res
        save(name, res)
        log(name, {k: res[k] for k in ('target', 'off') if k in res}, f"{res['wall_s']:.0f}s")

    def counts_report(model):
        c = []
        for m in model.moes():
            c.append(m.read_stats(reset=True)['counts'])
        return c

    # ---- base
    model = load_model()
    _cuda_reset()
    t0 = time.perf_counter()
    r = _eval_both(model, data, cfg, ac)
    L, E = len(model.moes()), model.moes()[0].c.n_experts
    finish('base', r, t0)
    per_exp = dl.per_expert_params(model)
    total_expert = dl.expert_params(model)

    # ---- deletion tuning (routed init, then router-blind init)
    deleted = {}
    for name, routed in (('dt_routed', True), ('dt_blind', False)):
        if not want(name):
            continue
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        stats = dl.calibrate(model, calib, routed=routed, autocast_fn=ac)
        tuner = dl.DeletionTuner(model, stats, cfg['eta'], routed=routed, noise=cfg['noise'], seed=cfg['seed'], scope=cfg['scope'])
        del stats
        init_frac = tuner.deleted_fraction()
        tuner.set_hard(True)
        init_eval = _eval_both(model, data, cfg, ac)
        tuner.set_hard(False)
        ev = lambda t: _eval_both(model, data, cfg, ac)       # noqa: E731
        hist = dl.train_deletion(model, tuner, get, cfg['dt_lr'], cfg['alpha'], cfg['lam'], cfg['steps'], ac,
                                 eval_fn=ev, eval_every=cfg['eval_every'], log=lambda t, l: log(name, t, round(l, 4)),
                                 micro=cfg.get('micro'))
        tuner.set_alpha(cfg['alpha'][1])
        soft_target = dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac, with_load=False)['loss']
        tuner.set_hard(True)
        r = _eval_both(model, data, cfg, ac)
        r['soft_target'] = soft_target
        counts = _target_counts(model, data, cfg, ac)
        fr = tuner.deleted_fraction()
        r.update(_deletion_report(fr, counts, cfg['thresholds']))
        r.update({'init_deleted_all': init_frac['all'], 'init_hard_eval': init_eval, 'removed_params': tuner.removed_params(),
                  'removed_fraction': fr['all'], 'hist': hist, 'mask_logit_bytes': 12 * total_expert,
                  'expert_params': total_expert})
        deleted[name] = fr['all']
        del tuner, model
        finish(name, r, t0)
    f = deleted.get('dt_routed', cfg['eta'])

    # ---- matched-budget one-shot baselines
    n_drop = int(round(f * total_expert / per_exp))
    counts_drop = dl.drop_counts(n_drop, L)
    removed_experts = sum(counts_drop) * per_exp
    for name, routed in (('wanda_routed', True), ('wanda_blind', False)):
        if not want(name):
            continue
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        stats = dl.calibrate(model, calib, routed=routed, autocast_fn=ac)
        removed = dl.wanda_prune(model, stats, f, routed=routed, scope=cfg['scope'])
        r = _eval_both(model, data, cfg, ac)
        r.update({'removed_params': removed, 'removed_fraction': removed / total_expert, 'matched_to': 'dt_routed'})
        finish(name, r, t0)
    if any(want(a) for a in ('expert_reap', 'expert_freq', 'expert_random')):
        model = load_model()
        reap, freq = dl.expert_importance(model, calib_xy, ac)
        rnd = np.random.default_rng(cfg['seed']).random(freq.shape)
        for name, sc in (('expert_reap', reap), ('expert_freq', freq), ('expert_random', rnd)):
            if not want(name):
                continue
            _cuda_reset()
            t0 = time.perf_counter()
            dl.set_expert_keep(model, dl.expert_keep(sc, counts_drop))
            r = _eval_both(model, data, cfg, ac)
            r.update({'removed_params': removed_experts, 'removed_fraction': removed_experts / total_expert,
                      'experts_removed': n_drop, 'matched_to': 'dt_routed'})
            finish(name, r, t0)
        dl.set_expert_keep(model, None)

    # ---- full fine-tuning, same batches and steps
    if want('fft'):
        model = load_model()
        _cuda_reset()
        t0 = time.perf_counter()
        ev = lambda t: _eval_both(model, data, cfg, ac)       # noqa: E731
        hist = dl.full_finetune(model, get, cfg['fft_lr'], cfg['steps'], ac, eval_fn=ev, eval_every=cfg['eval_every'],
                                log=lambda t, l: log('fft', t, round(l, 4)), micro=cfg.get('micro'))
        r = _eval_both(model, data, cfg, ac)
        r.update({'hist': hist, 'removed_params': 0, 'trainable_params': sum(p.numel() for p in model.parameters())})
        finish('fft', r, t0)
    return out


def _target_counts(model, data, cfg, ac):
    """Tokens per expert [L][E] on the target validation windows (the router is unchanged by deletion tuning)."""
    for m in model.moes():
        m.read_stats(reset=True)
    dl.evaluate(model, data['val_target'], cfg['eval_batch'], ac, with_load=False)
    return [m.read_stats(reset=True)['counts'] for m in model.moes()]


def _deletion_report(fr, counts, thresholds):
    """Per-expert deleted fractions, the share of experts losing more than X, and how the deletions follow the router."""
    gu, d = np.array(fr['w_gu']), np.array(fr['w_d'])
    tot = (gu * 2 + d) / 3                                    # w_gu holds 2/3 of an expert's weights
    cnt = np.array(counts, dtype=float)
    rho = [dl.spearman(tot[l], cnt[l]) for l in range(len(cnt))]
    rho = [r for r in rho if r == r]
    return {'deleted_per_expert_w_gu': gu.tolist(), 'deleted_per_expert_w_d': d.tolist(),
            'deleted_fraction_w_gu': float(gu.mean()), 'deleted_fraction_w_d': float(d.mean()),
            'share_experts_over': {str(x): float((tot > x).mean()) for x in thresholds},
            'expert_deleted_min_max': [float(tot.min()), float(tot.max())],
            'spearman_deleted_vs_target_load': float(np.mean(rho)) if rho else None,
            'target_counts': cnt.astype(int).tolist()}
