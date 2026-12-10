"""Deletion Tuning on a mixture-of-experts: learn which expert weights to zero, write no new values.

Clean-room implementation from "The Surprising Effectiveness of Deleting Weights in LLM Post-Training" (2611.10866),
adapted to the expert tensors of ``moe.MoE`` (``w_gu`` [E, C, 2h] and ``w_d`` [E, h, C]; every expert matrix is stored
input-major, so axis 1 is the input channel).

What the paper specifies (Section 4) and what this module does with it
    * every targeted weight W gets one trainable logit G, W stays frozen, the layer uses  W * sigmoid(alpha(t) * G)
      during training and  W * [G > 0]  at evaluation.  alpha rises linearly over training: alpha(t) = a0 + t/T (a1 - a0).
    * G starts from the Wanda score s_ij = |W_ij| * ||X_j||_2:  G ~ N(+0.03, 0.01^2) for the weights above the
      eta-quantile of s, N(-0.03, 0.01^2) below it (Eq. 8), so a fraction ~eta starts deleted.
    * loss = task loss  -  lambda * ||W~||_2^2  (the MaskLLM sparse-weight regulariser: it favours keeping large weights);
      the sparsity is NOT constrained, training decides it.  AdamW on the logits only.

What is new here (the MoE part): ``||X_j||_2`` is calibrated per expert on the tokens the router actually sent to that
expert (input of ``w_gu`` = the layer input, input of ``w_d`` = the SwiGLU activation).  ``routed=False`` is the
router-blind control: every expert is calibrated on every token, as if it were a dense MLP.  An expert that received no
calibration token has no activation statistic: its score falls back to weight magnitude alone (``has_data`` is False);
the blind variant instead gives it a score scaled by activations it would never see.

Assumptions (not confirmed by the paper)
    * the paper masks the gate projection only; here ``w_gu`` (gate AND up) and ``w_d`` are masked, as the task asks.
      ``targets`` can restrict to one tensor.
    * the paper's ||W~||^2 is a sum; the sum over all targeted weights is used.  weight decay of the logits optimiser is 0.
    * the Wanda quantile is taken per expert matrix (scope='expert': every expert matrix loses exactly eta, which keeps
      budgets comparable); scope='layer' takes it over the whole stacked tensor of a layer instead, so a low-traffic
      expert (small summed input norm) loses more.
    * the paper keeps the router untouched and so does this module (the router and its bias are frozen).

Deviations from the paper (all deliberate, all to be stated next to any result)
    * masked tensors: ``w_gu`` (gate AND up) and ``w_d``; the paper masks the gate projection only.
    * granularity: unstructured (one logit per weight); issue #13 asked for neuron (structured) masking.
    * eta: the experiment driver defaults to 1/32; the paper's 1/2048 is 64x smaller (``eta`` is an argument; v2 runs both).
    * gradient clipping (global norm 1.0 by default) is applied to the logits here, and to the weights in the
      full-fine-tuning and trained-expert arms, so all trained arms are clipped alike.  The paper does not state clipping.
    * one-shot Wanda uses the same per-expert-matrix quantile as the DT initialisation.

Cost: one fp32 logit per targeted weight, plus AdamW's two moments: 12 bytes per masked weight on top of the model
(the frozen weights need no gradient or optimiser state).  The boolean hard mask is 1 byte per weight; stored as bits
it is 1/8.

Baselines at a matched number of removed expert parameters live here too: whole-expert deletion (REAP, frequency,
random: the same scores as ``analysis.model_study``), one-shot Wanda masking, and full fine-tuning.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import parametrize

TARGETS = ('w_gu', 'w_d')


# ------------------------------------------------------------------ calibration
@dataclass
class LayerStats:
    """Per-expert input statistics of one MoE layer: summed squares per input channel and the token count."""
    sq_in: torch.Tensor          # [E, C]   input of w_gu (the layer input)
    sq_act: torch.Tensor         # [E, h]   input of w_d (the SwiGLU activation)
    n: torch.Tensor              # [E]      calibration tokens per expert

    @property
    def has_data(self):
        return self.n > 0


def _act(x, wgu):
    h = wgu.shape[-1] // 2
    hg = x @ wgu
    return F.silu(hg[:, :h]) * hg[:, h:]


def _acc_dtype(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class _Collector:
    """Hooks one MoE layer for the duration of a ``with`` block and accumulates a ``LayerStats``."""

    def __init__(s, m, routed):
        s.m, s.routed = m, routed
        E, C, h = m.c.n_experts, m.C, m.c.d_expert
        dt = m.w_gu.dtype if m.w_gu.dtype == torch.float64 else torch.float32
        dev = m.w_gu.device
        s.st = LayerStats(torch.zeros(E, C, dtype=dt, device=dev), torch.zeros(E, h, dtype=dt, device=dev),
                          torch.zeros(E, dtype=torch.long, device=dev))
        s.handle = None

    def _routed(s, xs, counts_list, kept_counts):
        with torch.no_grad():
            wgu = s.m.w_gu.detach().to(s.st.sq_in.dtype)
            x = xs.detach().to(s.st.sq_in.dtype)
            o = 0
            for e, n in enumerate(counts_list):
                if n:
                    seg = x[o:o + n]
                    s.st.sq_in[e] += (seg ** 2).sum(0)
                    s.st.sq_act[e] += (_act(seg, wgu[e]) ** 2).sum(0)
                    s.st.n[e] += n
                    o += n
        return type(s.m).experts(s.m, xs, counts_list, kept_counts)

    def _blind(s, mod, args):
        with torch.no_grad():
            x = args[0].detach().reshape(-1, args[0].shape[-1]).to(s.st.sq_in.dtype)
            wgu = s.m.w_gu.detach().to(x.dtype)
            s.st.sq_in += (x ** 2).sum(0)[None]
            s.st.n += x.shape[0]
            for e in range(wgu.shape[0]):
                s.st.sq_act[e] += (_act(x, wgu[e]) ** 2).sum(0)

    def __enter__(s):
        if s.routed:
            s.m.experts = s._routed
        else:
            s.handle = s.m.register_forward_pre_hook(s._blind)
        return s.st

    def __exit__(s, *a):
        if s.routed:
            del s.m.experts
        else:
            s.handle.remove()


@torch.no_grad()
def calibrate_moe(m, xs, routed=True):
    """Statistics of one MoE layer over layer-input batches ``xs`` (each [B, T, C])."""
    with _Collector(m, routed) as st:
        for x in xs:
            m(x)
    return st


@torch.no_grad()
def calibrate(model, xs, routed=True, autocast_fn=None):
    """Per-layer ``LayerStats`` (in ``model.moes()`` order) from token batches ``xs`` (each [B, T] ids)."""
    moes = model.moes()
    cols = [_Collector(m, routed) for m in moes]
    stats = [c.__enter__() for c in cols]
    try:
        ctx = autocast_fn() if autocast_fn else contextlib.nullcontext()
        with ctx:
            for x in xs:
                model.hidden(x)
    finally:
        for c in cols:
            c.__exit__()
    return stats


# ------------------------------------------------------------------ scores and masks
def wanda_score(W, sq, n, routed=True):
    """|W_ij| * ||X_j||_2 for W [E, in, out], sq [E, in] (summed squared inputs), n [E] tokens.

    routed=True: an expert with n == 0 has no statistic, so its rows use norm 1, i.e. weight magnitude alone."""
    norm = sq.sqrt()
    if routed:
        norm = torch.where((n > 0)[:, None], norm, torch.ones_like(norm))
    return W.abs() * norm[:, :, None].to(W.dtype)


def expert_scores(m, st, routed=True):
    W = {'w_gu': m.w_gu.detach(), 'w_d': m.w_d.detach()}
    return {'w_gu': wanda_score(W['w_gu'], st.sq_in, st.n, routed), 'w_d': wanda_score(W['w_d'], st.sq_act, st.n, routed)}


def keep_mask(score, frac, scope='expert'):
    """Bool mask, False on the ``round(frac * size)`` lowest scores: per expert matrix (scope='expert') or over the
    whole stacked tensor (scope='layer').  Exactly that many, ties broken by position."""
    E = score.shape[0]
    if scope not in ('expert', 'layer'):
        raise ValueError(f'unknown scope {scope!r}')
    flat = score.reshape(E, -1) if scope == 'expert' else score.reshape(1, -1)
    n = int(round(frac * flat.shape[1]))
    keep = torch.ones_like(flat, dtype=torch.bool)
    if n:
        keep.scatter_(1, flat.topk(n, dim=1, largest=False).indices, False)
    return keep.reshape(score.shape)


# ------------------------------------------------------------------ the learnable mask
class _Mask(nn.Module):
    """Parametrization of one expert tensor: W -> W * sigmoid(alpha G) (soft) or W * [G > 0] (hard)."""

    def __init__(s, G):
        super().__init__()
        s.G = nn.Parameter(G)
        s.register_buffer('alpha', torch.tensor(1.0))
        s.hard = False

    def forward(s, W):
        if s.hard:
            return W * (s.G > 0).to(W.dtype)
        return W * torch.sigmoid(s.alpha.to(s.G.dtype) * s.G).to(W.dtype)


class DeletionTuner:
    """Freezes the model and attaches one mask-logit tensor to every targeted expert tensor.

    frac     fraction deleted at initialisation (the paper's eta)
    noise    std of the init Gaussians (0.01 in the paper; 0 gives exactly ``frac``, used by the tests)
    mag      mean |logit| at init (0.03)
    routed   Wanda calibration on routed tokens only (True) or on every token (False, the router-blind control)
    stats    per-layer ``LayerStats`` from ``calibrate``
    """

    def __init__(s, model, stats, frac, routed=True, noise=0.01, mag=0.03, seed=0, scope='expert', targets=TARGETS):
        s.model, s.targets, s.routed, s.frac = model, tuple(targets), routed, frac
        s.moes = model.moes()
        for p in model.parameters():
            p.requires_grad_(False)
        g = torch.Generator().manual_seed(seed)
        for m, st in zip(s.moes, stats):
            sc = expert_scores(m, st, routed)
            for name in s.targets:
                keep = keep_mask(sc[name], frac, scope)
                dt = getattr(m, name).dtype
                G = keep.to(dt) * (2 * mag) - mag
                if noise:
                    G = G + noise * torch.randn(G.shape, generator=g, dtype=dt).to(G.device)
                parametrize.register_parametrization(m, name, _Mask(G))
            del sc

    def _masks(s):
        return [getattr(m.parametrizations, n)[0] for m in s.moes for n in s.targets]

    def logits(s):
        return [mk.G for mk in s._masks()]

    def set_alpha(s, a):
        for mk in s._masks():
            mk.alpha.fill_(a)

    def set_hard(s, hard=True):
        for mk in s._masks():
            mk.hard = hard

    @torch.no_grad()
    def snapshot(s):
        """The initial logits and hard keep-mask, the reference for ``dynamics`` (4 + 1 bytes per masked weight)."""
        return {'G': [mk.G.detach().clone() for mk in s._masks()], 'keep': [mk.G.detach() > 0 for mk in s._masks()]}

    @torch.no_grad()
    def dynamics(s, snap, band=5.0):
        """How the mask moved since ``snap``: hard-mask flips in both directions (kept->deleted ``flips_1to0``, deleted->kept
        ``flips_0to1``, counts and fractions of all masked weights), mean |delta logit|, the share of logits still in the
        trainable band |alpha G| < ``band``, the current deleted fraction, and the effective gradient scale
        mean(alpha sigmoid'(alpha G)) = the factor between dLoss/dMask and dLoss/dG."""
        n = f10 = f01 = band_n = dele = 0
        dl_sum = gs_sum = 0.0
        for mk, g0, k0 in zip(s._masks(), snap['G'], snap['keep']):
            G = mk.G.detach()
            a = float(mk.alpha)
            k = G > 0
            n += G.numel()
            f10 += int((k0 & ~k).sum())
            f01 += int((~k0 & k).sum())
            dele += int((~k).sum())
            band_n += int(((a * G).abs() < band).sum())
            dl_sum += float((G - g0).abs().double().sum())
            sg = torch.sigmoid(a * G.float())
            gs_sum += float((a * sg * (1 - sg)).double().sum())
        return {'alpha': a, 'flips_1to0': f10, 'flips_0to1': f01, 'flips_1to0_frac': f10 / n, 'flips_0to1_frac': f01 / n,
                'mean_abs_dlogit': dl_sum / n, 'share_trainable': band_n / n, 'deleted_fraction': dele / n,
                'eff_grad_scale': gs_sum / n}

    def effective_weights(s):
        return [getattr(m, n) for m in s.moes for n in s.targets]

    @torch.no_grad()
    def hard_keep(s):
        return [mk.G > 0 for mk in s._masks()]

    @torch.no_grad()
    def removed_params(s):
        return int(sum((~k).sum() for k in s.hard_keep()))

    @torch.no_grad()
    def deleted_fraction(s):
        """Hard-mask deleted fractions: overall, and per (layer, expert) for each targeted tensor as [L][E] lists."""
        out, tot, dele = {}, 0, 0
        masks = s.hard_keep()
        L, nt = len(s.moes), len(s.targets)
        for j, name in enumerate(s.targets):
            rows = []
            for l in range(L):
                k = masks[l * nt + j]
                rows.append((~k).reshape(k.shape[0], -1).double().mean(1).cpu().tolist())
                tot += k.numel()
                dele += int((~k).sum())
            out[name] = rows
        out['all'] = dele / tot
        return out

    def bake(s):
        """Leave the hard-masked weights in place and drop the parametrisations (the model is a plain MoE again)."""
        s.set_hard(True)
        for m in s.moes:
            for n in s.targets:
                parametrize.remove_parametrizations(m, n, leave_parametrized=True)
        for p in s.model.parameters():
            p.requires_grad_(True)


def _accumulate(model, x, y, micro, autocast_fn):
    """Backward over (x, y) in micro-batches (gradient accumulation: the same mean-loss gradient, less memory)."""
    n = len(x)
    micro = micro or n
    tot = 0.0
    for i in range(0, n, micro):
        with (autocast_fn() if autocast_fn else contextlib.nullcontext()):
            loss = model(x[i:i + micro], y[i:i + micro])
        (loss * (len(x[i:i + micro]) / n)).backward()
        tot += float(loss.detach()) * len(x[i:i + micro]) / n
    return tot


def train_deletion(model, tuner, batches, lr, alpha, lam, steps, autocast_fn=None, eval_fn=None, eval_every=0, log=None,
                   micro=None, clip=None):
    """Train the logits only.  ``batches``: a list of (x, y) or a callable step -> (x, y).  ``alpha``: (a0, a1).
    Language loss only (the router keeps its weights and its balance bias).  ``clip``: global grad-norm clip on the
    logits (None = off).  At every eval the history entry also carries ``dynamics`` (see ``DeletionTuner.dynamics``).
    Returns the loss history."""
    get = batches if callable(batches) else (lambda t: batches[t % len(batches)])
    opt = torch.optim.AdamW(tuner.logits(), lr=lr, weight_decay=0.0)
    model.eval()
    hist = []
    a0, a1 = alpha
    snap = tuner.snapshot()

    def evaluate(t):
        if eval_fn is None:
            return
        tuner.set_hard(True)
        with torch.no_grad():
            r = eval_fn(t)
        tuner.set_hard(False)
        hist.append({'step': t, 'eval': r, 'dynamics': tuner.dynamics(snap)})

    for t in range(steps):
        if eval_every and t % eval_every == 0:
            evaluate(t)
        tuner.set_alpha(a0 + t / steps * (a1 - a0))
        tuner.set_hard(False)
        x, y = get(t)
        opt.zero_grad(set_to_none=True)
        loss = _accumulate(model, x, y, micro, autocast_fn)
        if lam:                                   # -lambda ||W~||^2, a separate small graph (the sum over the masked tensors)
            (-lam * sum((w.float() ** 2).sum() for w in tuner.effective_weights())).backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(tuner.logits(), clip)
        opt.step()
        hist.append({'step': t, 'loss': loss})
        if log and t % 50 == 0:
            log(t, loss)
    tuner.set_alpha(a1)
    if eval_every:
        evaluate(steps)
    return hist


def full_finetune(model, batches, lr, steps, autocast_fn=None, clip=1.0, eval_fn=None, eval_every=0, log=None, micro=None):
    """Baseline: every parameter trainable, AdamW, language loss only, same batches and steps as deletion tuning."""
    get = batches if callable(batches) else (lambda t: batches[t % len(batches)])
    for p in model.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    model.eval()
    hist = []
    for t in range(steps):
        if eval_every and t % eval_every == 0 and eval_fn:
            with torch.no_grad():
                hist.append({'step': t, 'eval': eval_fn(t)})
        x, y = get(t)
        opt.zero_grad(set_to_none=True)
        loss = _accumulate(model, x, y, micro, autocast_fn)
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        hist.append({'step': t, 'loss': loss})
        if log and t % 50 == 0:
            log(t, loss)
    if eval_every and eval_fn:
        with torch.no_grad():
            hist.append({'step': steps, 'eval': eval_fn(steps)})
    return hist


@torch.no_grad()
def wanda_prune(model, stats, frac, routed=True, scope='expert', targets=TARGETS):
    """One-shot within-expert masking, in place: zero the ``frac`` lowest Wanda scores.  Returns removed parameters."""
    removed = 0
    for m, st in zip(model.moes(), stats):
        sc = expert_scores(m, st, routed)
        for name in targets:
            keep = keep_mask(sc[name], frac, scope)
            getattr(m, name).mul_(keep.to(getattr(m, name).dtype))
            removed += int((~keep).sum())
    return removed


@torch.no_grad()
def wanda_keeps(model, stats, frac, routed=True, scope='expert', targets=TARGETS):
    """The bool keep-masks one-shot Wanda would apply (layer-major, then ``targets``), without changing the model."""
    out = []
    for m, st in zip(model.moes(), stats):
        sc = expert_scores(m, st, routed)
        out += [keep_mask(sc[name], frac, scope) for name in targets]
    return out


@torch.no_grad()
def deleted_jaccard(keeps_a, keeps_b):
    """Jaccard overlap of the DELETED sets of two lists of keep-masks: |A and B| / |A or B| (1.0 if both delete nothing)."""
    inter = union = 0
    for a, b in zip(keeps_a, keeps_b):
        inter += int((~a & ~b).sum())
        union += int((~a | ~b).sum())
    return inter / union if union else 1.0


# ------------------------------------------------------------------ whole-expert baselines and the budget
def expert_params(model, targets=TARGETS):
    return sum(getattr(m, n).numel() for m in model.moes() for n in targets)


def per_expert_params(model, targets=TARGETS):
    m = model.moes()[0]
    return sum(getattr(m, n)[0].numel() for n in targets)


def drop_counts(n_total, L):
    """Spread ``n_total`` whole experts over L layers as evenly as possible (earlier layers take the remainder)."""
    q, r = divmod(n_total, L)
    return [q + (1 if l < r else 0) for l in range(L)]


def removed_by_experts(model, counts, targets=TARGETS):
    return sum(counts) * per_expert_params(model, targets)


def expert_keep(score, counts):
    """bool [L, E]: in each layer the ``counts[l]`` lowest-scoring experts are removed (False)."""
    score = np.asarray(score)
    keep = np.ones(score.shape, dtype=bool)
    for l, n in enumerate(counts):
        if n:
            keep[l, np.argsort(score[l], kind='stable')[:n]] = False
    return keep


def set_expert_keep(model, keep):
    for m, k in zip(model.moes(), keep if keep is not None else [None] * len(model.moes())):
        m.keep = None if k is None else torch.as_tensor(k, dtype=torch.bool, device=m.w_gu.device)


@torch.no_grad()
def expert_importance(model, batches, autocast_fn=None):
    """REAP score (router weight x expert output norm, mean over the tokens an expert receives) and token frequency,
    both [L, E], measured exactly as in ``analysis.model_study``."""
    moes = model.moes()
    dev = moes[0].w_gu.device
    for m in moes:
        E = m.c.n_experts
        m.track = {'reap': torch.zeros(E, device=dev), 'n': torch.zeros(E, device=dev), 'maxabs': torch.zeros(E, device=dev)}
    model.eval()
    for x, y in batches:
        with (autocast_fn() if autocast_fn else contextlib.nullcontext()):
            model(x, y)
    reap = np.stack([(m.track['reap'] / m.track['n'].clamp_min(1)).cpu().numpy() for m in moes])
    freq = np.stack([m.track['n'].cpu().numpy() for m in moes])
    for m in moes:
        m.track = None
        m.read_stats(reset=True)
    return reap, freq


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def evaluate(model, windows, batch=16, autocast_fn=None, with_load=True):
    """Mean loss over ``windows`` ([N, T+1] token ids) and, per MoE layer, the expert counts and MaxVio over the experts
    still allowed by ``keep``  (max load - mean load) / mean load."""
    model.eval()
    moes = model.moes()
    for m in moes:
        m.read_stats(reset=True)
    dev = moes[0].w_gu.device
    tot = 0.0
    for i in range(0, len(windows), batch):
        w = windows[i:i + batch].to(dev)
        with (autocast_fn() if autocast_fn else contextlib.nullcontext()):
            tot += float(model(w[:, :-1], w[:, 1:])) * len(w)
    out = {'loss': tot / len(windows)}
    if with_load:
        mv, dead = [], []
        for m in moes:
            cnt = m.read_stats(reset=True)['counts']
            cnt = torch.tensor(cnt, dtype=torch.double)
            alive = m.keep.cpu() if m.keep is not None else torch.ones(len(cnt), dtype=torch.bool)
            c = cnt[alive]
            mean = c.mean().clamp_min(1e-9)
            mv.append(float((c.max() - mean) / mean))
            dead.append(int((c == 0).sum()))
        out['maxvio'] = mv
        out['maxvio_mean'] = float(np.mean(mv))
        out['dead_alive'] = dead
    return out


def spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float('nan')
    return float(np.corrcoef(ra, rb)[0, 1])


def timed(fn):
    t = time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t
