"""Read-only routing hooks for released Hugging Face MoE models (inference-only studies of public models).

Everything here attaches PyTorch hooks to the router (gate) of each MoE block.  ``Recorder`` and ``ReapScorer`` only observe:
the model's outputs are bit-identical with and without them (tested on a tiny random OLMoE on CPU).  ``Pruner`` is the one
intervention: it deletes experts the way a pruned checkpoint would, by removing their router rows (their logits become -inf
before the softmax), so the remaining experts share the probability mass and the top-k is taken among them.

A model family is one entry in ``FAMILIES``: how to find its MoE blocks, and how to read / rebuild its gate's output.
Adding a family means adding one ``Family``; nothing else in this file or in the Modal driver changes.

Definitions used by the summaries (counts[l, e] = (token, expert) assignments received by expert e in layer l)
    MaxVio   (max_e count - mean_e count) / mean_e count, over the whole sample (0 = perfectly even)
    dead     experts with zero assignments over the sample;  near-dead = fewer than 10% of the mean
    entropy  mean over tokens of the entropy (nats) of the router's softmax over all experts; max is ln(E)
    repeat   share of consecutive token pairs (same sequence) whose first-choice expert is the same; the baseline is the
             chance rate sum_e share_e^2 of the first-choice marginal, i.e. what independent tokens would give.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F


# ------------------------------------------------------------------ families
@dataclass(frozen=True)
class Family:
    name: str
    block_classes: tuple          # class names of the sparse MoE blocks
    parse: Callable               # (gate_output) -> (logits [N,E], weights [N,k], idx [N,k])
    reroute: Callable             # (gate, logits [N,E], keep [E] bool) -> same triple, with experts where ~keep removed


def _olmoe_parse(out):
    logits, weights, idx = out
    return logits, weights, idx


def _olmoe_reroute(gate, logits, keep):
    masked = logits.masked_fill(~keep.to(logits.device), float('-inf'))
    probs = F.softmax(masked, dtype=torch.float, dim=-1)
    w, idx = torch.topk(probs, gate.top_k, dim=-1)
    if gate.norm_topk_prob:
        w = w / w.sum(dim=-1, keepdim=True)
    return logits, w.to(logits.dtype), idx


FAMILIES = {'olmoe': Family('olmoe', ('OlmoeSparseMoeBlock',), _olmoe_parse, _olmoe_reroute)}


def family_of(model):
    return FAMILIES[model.config.model_type]


def blocks(model):
    fam = family_of(model)
    return [m for m in model.modules() if type(m).__name__ in fam.block_classes]


def gates(model):
    return [b.gate for b in blocks(model)]


def n_experts_topk(model):
    g = gates(model)[0]
    return int(g.num_experts), int(g.top_k)


class _Hooked:
    """Context manager owning a list of hook handles."""

    def __init__(self, model):
        self.model, self.fam, self.handles = model, family_of(model), []

    def __enter__(self):
        self.attach()
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []


# ------------------------------------------------------------------ observers
class Recorder(_Hooked):
    """Top-k expert ids, gate weights and router entropy of every MoE layer.  ``store=True`` also keeps the raw per-batch
    ``idx[l]`` / ``w[l]`` lists (tests, small samples).  Call ``set_shape(B, T)`` before each forward so that consecutive-token
    statistics stay inside a sequence."""

    def __init__(self, model, store=False):
        super().__init__(model)
        self.store = store
        self.E, self.k = n_experts_topk(model)
        self.L = len(gates(model))
        self.shape = None
        self.counts = [torch.zeros(self.E, dtype=torch.float64) for _ in range(self.L)]
        self.top1 = [torch.zeros(self.E, dtype=torch.float64) for _ in range(self.L)]
        self.ent = [0.0] * self.L
        self.rep = [0] * self.L
        self.pairs = [0] * self.L
        self.tokens = [0] * self.L
        self.idx = [[] for _ in range(self.L)]
        self.w = [[] for _ in range(self.L)]

    def set_shape(self, B, T):
        self.shape = (B, T)

    def attach(self):
        for l, g in enumerate(gates(self.model)):
            self.handles.append(g.register_forward_hook(lambda m, a, out, l=l: self._see(l, out)))

    @torch.no_grad()
    def _see(self, l, out):
        logits, w, idx = self.fam.parse(out)
        N = idx.shape[0]
        self.counts[l] += torch.bincount(idx.reshape(-1), minlength=self.E).double().cpu()
        self.top1[l] += torch.bincount(idx[:, 0], minlength=self.E).double().cpu()
        p = F.softmax(logits.float(), dim=-1)
        self.ent[l] += float(-(p * torch.log(p.clamp_min(1e-30))).sum())
        self.tokens[l] += N
        B, T = self.shape if self.shape and self.shape[0] * self.shape[1] == N else (1, N)
        t1 = idx[:, 0].reshape(B, T)
        self.rep[l] += int((t1[:, 1:] == t1[:, :-1]).sum())
        self.pairs[l] += B * (T - 1)
        if self.store:
            self.idx[l].append(idx.detach().cpu())
            self.w[l].append(w.detach().cpu())

    def stats(self):
        share = [(t / t.sum()).numpy() for t in self.top1]
        return {'counts': [c.long().tolist() for c in self.counts],
                'tokens': self.tokens[0],
                'entropy': [e / max(n, 1) for e, n in zip(self.ent, self.tokens)],
                'first_choice_repeat': [r / max(p, 1) for r, p in zip(self.rep, self.pairs)],
                'first_choice_repeat_chance': [float((s ** 2).sum()) for s in share],
                'top1_counts': [t.long().tolist() for t in self.top1]}


class ReapScorer(_Hooked):
    """REAP-style expert saliency: the mean over the tokens routed to an expert of  gate weight x ||expert output||_2
    (the expert's own output before it is scaled by the gate weight).  Observes the experts' inputs; recomputes each routed
    expert once more for the norm, so it costs about one extra expert forward."""

    def __init__(self, model):
        super().__init__(model)
        self.E, _ = n_experts_topk(model)
        L = len(gates(model))
        self.sum = torch.zeros(L, self.E, dtype=torch.float64)
        self.n = torch.zeros(L, self.E, dtype=torch.float64)

    def attach(self):
        for l, b in enumerate(blocks(self.model)):
            self.handles.append(b.experts.register_forward_pre_hook(lambda m, a, l=l: self._see(l, m, a)))

    @torch.no_grad()
    def _see(self, l, ex, args):
        x, idx, w = args
        for e in torch.unique(idx).tolist():
            tok, pos = torch.where(idx == e)
            g, u = F.linear(x[tok], ex.gate_up_proj[e]).chunk(2, dim=-1)
            out = F.linear(ex.act_fn(g) * u, ex.down_proj[e])
            self.sum[l, e] += float((w[tok, pos].float() * out.float().norm(dim=-1)).sum())
            self.n[l, e] += len(tok)

    def result(self):
        return (self.sum / self.n.clamp_min(1)).numpy(), self.n.numpy()


# ------------------------------------------------------------------ intervention
class Pruner(_Hooked):
    """Remove experts: ``keep`` is a bool array [L, E]; a False entry deletes that expert's router row in that layer."""

    def __init__(self, model, keep):
        super().__init__(model)
        self.keep = torch.as_tensor(np.asarray(keep, dtype=bool))
        assert self.keep.shape[0] == len(gates(model))

    def attach(self):
        for l, g in enumerate(gates(self.model)):
            self.handles.append(g.register_forward_hook(lambda m, a, out, l=l: self._route(l, m, out)))

    def _route(self, l, gate, out):
        logits, _, _ = self.fam.parse(out)
        return self.fam.reroute(gate, logits, self.keep[l])


# ------------------------------------------------------------------ numpy summaries
def keep_mask(score, frac, min_keep=1):
    """bool [L, E]: per layer drop the round(frac * E) experts with the lowest score (ties: lower index first)."""
    score = np.asarray(score)
    L, E = score.shape
    n_drop = min(int(round(frac * E)), E - min_keep)
    keep = np.ones((L, E), dtype=bool)
    for l in range(L):
        keep[l, np.argsort(score[l], kind='stable')[:n_drop]] = False
    return keep


def load_summary(counts):
    """Per-layer MaxVio, dead and near-dead experts from counts [L, E]."""
    c = np.asarray(counts, dtype=float)
    mean = c.mean(1)
    return {'maxvio': ((c.max(1) - mean) / mean).tolist(), 'dead': (c == 0).sum(1).tolist(),
            'near_dead': (c < 0.1 * mean[:, None]).sum(1).tolist()}


# ------------------------------------------------------------------ running a token sample
@torch.no_grad()
def run_batches(model, seqs, batch=8, rec=None, dev=None):
    """Forward ``seqs`` [S, T] (int token ids) in batches of whole sequences; the hooks do the observing."""
    dev = dev or next(model.parameters()).device
    for i in range(0, len(seqs), batch):
        x = seqs[i:i + batch].to(dev)
        if rec is not None:
            rec.set_shape(*x.shape)
        model(x)


@torch.no_grad()
def nll(model, seqs, batch=8, dev=None):
    """(sum of next-token negative log-likelihood in nats, number of predicted tokens) over seqs [S, T]."""
    dev = dev or next(model.parameters()).device
    tot, n = 0.0, 0
    for i in range(0, len(seqs), batch):
        x = seqs[i:i + batch].to(dev)
        lg = model(x).logits[:, :-1].float()
        tot += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction='sum'))
        n += x[:, 1:].numel()
    return tot, n


def ep_summary(fit_counts, eval_counts, G=8):
    """Expert-parallel balance at G virtual GPUs from per-layer counts [L, E] (max/mean GPU load, 1.0 = perfect), using the
    placements of ``ep_study``.  Placements are fitted on ``fit_counts`` and measured on ``eval_counts``; ``greedy_oracle``
    fits on the evaluation counts themselves (the best the greedy packing can do)."""
    from . import ep_study
    out = {}
    for kind in ep_study.PLACEMENTS:
        v = ep_study.evaluate_layers(fit_counts, eval_counts, G, kind)
        out[kind] = {'layers': v, 'mean': float(np.mean(v)), 'worst': float(np.max(v))}
    v = ep_study.evaluate_layers(eval_counts, eval_counts, G, 'greedy')
    out['greedy_oracle'] = {'layers': v, 'mean': float(np.mean(v)), 'worst': float(np.max(v))}
    return out
