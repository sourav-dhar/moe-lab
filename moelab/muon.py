"""Muon (Jordan et al. 2024; Liu et al. 2025, "Muon is Scalable", 2502.16982) for the MoE model.

**Update.**  For a weight matrix W with gradient G:  buf = mu * buf + G;  U = G + mu * buf (Nesterov);
O = NewtonSchulz5(U) (every singular value pushed towards 1);  W <- (1 - lr * wd) * W - lr * s * O  with the
Moonlight RMS-matching scale  s = 0.2 * sqrt(max(fan_in, fan_out)),  which makes the update RMS about 0.2, the RMS
AdamW updates have, so the AdamW peak learning rate is a sensible starting point.

**Tensor layout.**  Dense and attention weights are ``nn.Linear`` (out, in) matrices.  Expert weights are 3-D
(moe.py): ``w_gu`` (E, C, 2*h) and ``w_d`` (E, h, C), applied as ``x @ W[e]``, so expert e owns the matrix
``w[e]``.  They are orthogonalised **per expert**: Newton-Schulz is batched over the leading expert dimension
(``w_gu[e]`` is the fused gate|up matrix of one expert, treated as one matrix).  So gate and up are orthogonalised
**jointly** (one Newton-Schulz on the concatenated gate|up matrix, not one per half), and likewise the attention ``qkv``
weight is orthogonalised as one fused matrix, not as separate q, k and v.

**Idle experts.**  An expert that received no token this step has an all-zero gradient slice.  It is skipped: its
weight, weight decay and momentum are left exactly as they were (AdamW, by contrast, keeps moving it on its momentum).

**Not Muon (AdamW):** the tied embedding / LM head, the router, norm gains and any other tensor that is not a
hidden-layer matrix.
"""
from __future__ import annotations

import math

import torch

NS_COEF = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Quintic Newton-Schulz orthogonalisation of the last two dims (batched).  All-zero in -> all-zero out."""
    a, b, c = NS_COEF
    x = g.to(torch.bfloat16) if g.is_cuda else g
    tall = x.shape[-2] > x.shape[-1]
    if tall:
        x = x.transpose(-2, -1)
    x = x / (x.flatten(-2).norm(dim=-1)[..., None, None] + eps)
    for _ in range(steps):
        A = x @ x.transpose(-2, -1)
        x = a * x + (b * A + c * (A @ A)) @ x
    if tall:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


@torch.no_grad()
def muon_step_(p: torch.Tensor, buf: torch.Tensor, lr: float, wd: float, mu: float = 0.95) -> None:
    """One Muon update of p (2-D, or 3-D = a stack of independent matrices), in place."""
    g = p.grad
    g3, p3, b3 = (t if t.dim() == 3 else t[None] for t in (g, p, buf))      # views: writes reach p and buf
    active = (g3 != 0).flatten(1).any(1)[:, None, None]                    # idle expert: all-zero gradient slice
    b3.copy_(torch.where(active, mu * b3 + g3, b3))
    o = newton_schulz(g3 + mu * b3)
    scale = 0.2 * math.sqrt(max(p3.shape[-2:]))
    p3.copy_(torch.where(active, p3 * (1 - lr * wd) - lr * scale * o.to(p3.dtype), p3))


def split_params(model):
    """(muon, adamw) parameter lists: hidden-layer matrices (2-D, or 3-D expert stacks) vs the rest."""
    muon, adam = [], []
    for n, p in model.named_parameters():
        is_mat = p.dim() in (2, 3) and not any(k in n for k in ('wte', 'router', 'lm_head'))
        (muon if is_mat else adam).append(p)
    return muon, adam


class HybridMuon(torch.optim.Optimizer):
    """Muon on the hidden matrices, AdamW (the arms' hyper-parameters) on everything else; one param_groups list,
    so the learning-rate schedule and GradScaler treat it like any optimizer."""

    def __init__(self, model, lr, wd, betas, mu=0.95, fused=False):
        muon, adam = split_params(model)
        self.inner = torch.optim.AdamW(
            [{'params': [p for p in adam if p.dim() >= 2], 'weight_decay': wd},
             {'params': [p for p in adam if p.dim() < 2], 'weight_decay': 0.0}],
            lr=lr, betas=betas, eps=1e-8, fused=fused)
        self.mu = mu
        groups = [{'params': muon, 'weight_decay': wd, 'lr': lr, 'muon': True}] + self.inner.param_groups
        super().__init__(groups, dict(lr=lr))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            if not g.get('muon'):
                continue
            for p in g['params']:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault('buf', torch.zeros_like(p))
                muon_step_(p, buf, g['lr'], g['weight_decay'], self.mu)
        self.inner.step()

    def state_dict(self):
        raise NotImplementedError('HybridMuon does not support state_dict(): the inner AdamW state is held separately and '
                                  'checkpointing optimizer state is not implemented (train.py saves model weights only)')

    def load_state_dict(self, state_dict):
        raise NotImplementedError('HybridMuon does not support load_state_dict(); see state_dict()')
