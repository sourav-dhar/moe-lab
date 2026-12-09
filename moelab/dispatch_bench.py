"""Single-GPU benchmark of the dispatch backends (loop / bmm / gmm), routing regimes, capacity factors and
recompute, on one MoE layer at the training batch (32 x 1,024 tokens).

Routing regimes (all set without touching ``moe.py``):
    balanced    the layer as built: a near-uniform random router, imbalance only from sampling noise
    collapsed   a Zipf-like selection bias, so a few low-index experts take most assignments
    even        forced round-robin assignment: expert (t*k + j) mod E for slot j of token t, load exactly N*k/E

Reported per configuration: tokens/s, step ms (forward + backward), peak GiB, dropped share, MaxVio, padding factor of
the padded-bmm layout, TFLOP/s on kept assignments, and (profiled subset) the share of CUDA time in permute/gather/scatter.
"""
from __future__ import annotations

import json
import math
import statistics
import time

import torch

from .moe import MoE, MoECfg, grouped_mm_ok
from .theory import maxvio

ROUTINGS = ('balanced', 'collapsed', 'even')
BACKENDS = ('loop', 'bmm', 'gmm')
EXPERTS = (16, 64, 256)
CFS = (0.0, 2.0, 1.5, 1.25, 1.0)          # 0 = dropless
N_TOKENS = 32 * 1024
WIDTH, TOP_K, D_EXPERT = 384, 8, 128      # matched active width k * d_expert = 1,024 for every E


def make_layer(E, k=TOP_K, d_expert=D_EXPERT, C=WIDTH, backend='bmm', cf=0.0, recompute=False):
    c = MoECfg(n_experts=E, top_k=k, d_expert=d_expert, backend=backend, capacity_factor=cf, recompute=recompute,
               balance='none', seq_aux=0.0)
    return MoE(C, c, 1)


def set_routing(m, mode):
    if mode not in ROUTINGS:
        raise ValueError(mode)
    E, k = m.c.n_experts, m.c.top_k
    m.bias.zero_()
    m.__dict__.pop('route', None)
    if mode == 'collapsed':
        m.bias.copy_(-0.02 * torch.log1p(torch.arange(E, dtype=m.bias.dtype)))
    elif mode == 'even':
        orig = MoE.route

        def route(xf, tokens=None):
            logits, scores, _, _ = orig(m, xf, tokens)
            N = xf.shape[0]
            t = torch.arange(N, device=xf.device)[:, None] * k + torch.arange(k, device=xf.device)[None]
            idx = t % E
            w = scores.gather(1, idx)
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-20) * m.c.route_scale
            return logits, scores, idx, w
        m.route = route
    return m


@torch.no_grad()
def measure_balance(m, x):
    """One forward: MaxVio of the pre-drop load, dropped share of assignments, per-expert kept counts."""
    m.log_dropped.zero_()
    m.log_assign.zero_()
    m.log_counts.zero_()
    m(x)
    load = m.log_counts.double().tolist()
    N, k = x.shape[0] * x.shape[1], m.c.top_k
    dropped = float(m.log_dropped)
    cap = math.ceil(N * k / m.c.n_experts * m.c.capacity_factor) if m.c.capacity_factor > 0 else None
    kept = [min(n, cap) if cap is not None else n for n in load]
    return {'maxvio': maxvio(load), 'dropped_share': dropped / (N * k), 'load': load, 'kept': kept}


def bmm_effective(counts):
    """Which layout the bmm backend actually runs: it falls back to the per-expert loop when padding would
    exceed 6x the rows (same rule as MoE.experts)."""
    M, E = sum(counts), len(counts)
    cpad = max(64, -(-max(counts) // 256) * 256) if counts else 64
    return 'bmm' if E * cpad <= 6 * max(M, 1) else 'loop'


def padding_factor(counts, backend):
    """Rows the expert matmuls process / kept rows.  Only the bmm layout pads (and only when it does not fall back)."""
    M = sum(counts)
    if backend != 'bmm' or M == 0 or bmm_effective(counts) == 'loop':
        return 1.0
    cpad = max(64, -(-max(counts) // 256) * 256)
    return len(counts) * cpad / M


# ---------------------------------------------------------------- stats
def spread(vals):
    v = [float(a) for a in vals]
    med = statistics.median(v)
    return {'median': med, 'min': min(v), 'max': max(v), 'rel_spread': (max(v) - min(v)) / med if med else 0.0,
            'n': len(v)}


def within_noise(a, b):
    """Two sets of repeats are indistinguishable when their [min, max] ranges overlap."""
    return min(a) <= max(b) and min(b) <= max(a)


# ---------------------------------------------------------------- profiler classification
PERMUTE = ('index', 'gather', 'scatter', 'sort', 'radixsort', 'repeat_interleave', 'cumsum', 'scan', 'catarray',
           'bincount', 'histogram')
GEMM = ('gemm', 'cutlass', 'cublas', 'xmma', 'grouped', 'nvjet', 'sgemm', 'bmm')


def classify_kernel(name):
    n = name.lower()
    if any(g in n for g in GEMM):
        return 'gemm'
    if any(p in n for p in PERMUTE):
        return 'permute'
    return 'other'


def profile_shares(step, n=2):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(n):
            step()
        torch.cuda.synchronize()
    tot = {'gemm': 0.0, 'permute': 0.0, 'other': 0.0}
    for e in prof.key_averages():
        t = getattr(e, 'self_device_time_total', None)
        if t is None:
            t = getattr(e, 'self_cuda_time_total', 0)
        if t and e.device_type == torch.autograd.DeviceType.CUDA:
            tot[classify_kernel(e.key)] += t
    s = sum(tot.values()) or 1.0
    return {k: v / s for k, v in tot.items()}


# ---------------------------------------------------------------- one configuration
def run_config(E, backend, routing, cf, recompute, steps=10, warm=3, N=N_TOKENS, profile=False, device='cuda'):
    dev = torch.device(device)
    torch.manual_seed(0)
    m = make_layer(E, backend=backend, cf=cf, recompute=recompute).to(dev)
    set_routing(m, routing)
    x = torch.randn(1, N, WIDTH, device=dev, requires_grad=True)
    bal = measure_balance(m, x.detach())
    k, h, C = m.c.top_k, m.c.d_expert, WIDTH
    kept = sum(bal['kept'])

    def step():
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y = m(x)
        y.float().square().mean().backward()
        x.grad = None
        m.zero_grad(set_to_none=True)
    for _ in range(warm):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ts = []
    for _ in range(steps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        step()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) / 1000)
    dt = sorted(ts)[len(ts) // 2]
    out = {'E': E, 'backend': backend, 'routing': routing, 'cf': cf, 'recompute': recompute,
           'step_ms': dt * 1e3, 'tok_per_s': N / dt, 'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
           'peak_over_resident_gib': (torch.cuda.max_memory_allocated() - base) / 2**30,
           'dropped_share': bal['dropped_share'], 'maxvio': bal['maxvio'],
           'padding_factor': padding_factor(bal['kept'], backend), 'bmm_layout': bmm_effective(bal['kept'])
           if backend == 'bmm' else None,
           'tflops': 6 * kept * 3 * C * h / dt / 1e12}
    if profile:
        out['shares'] = profile_shares(step)
    del m, x
    torch.cuda.empty_cache()
    return out


def configs():
    """Base grid, capacity sweep, recompute: (E, backend, routing, cf, recompute), no duplicates."""
    out = []
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                for cf in CFS:
                    out.append((E, b, r, cf, False))
                out.append((E, b, r, 0.0, True))
    return out


def gmm_probe(device='cuda'):
    """Run in a subprocess with a timeout by the caller: the EP benchmark saw torch._grouped_mm hang once."""
    ok = grouped_mm_ok(torch.device(device))
    if ok:
        m = make_layer(64, backend='gmm').to(device)
        x = torch.randn(1, N_TOKENS, WIDTH, device=device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            m(x).float().sum().backward()
        torch.cuda.synchronize()
    return ok


def _key(r):
    return (r['E'], r['backend'], r['routing'], r['cf'], r['recompute'])


def pending(cfgs, lines, repeats):
    """Configurations still to run, given the JSON lines already written.  A 'hang' line marks every gmm
    configuration of that (E, routing) as skipped: they would hang the same way.  Returns (todo, skipped)."""
    done = {}
    hung = set()
    for r in lines:
        if r.get('status') == 'header' or 'E' not in r:
            continue
        if r['status'] == 'hang' and r['backend'] == 'gmm':
            hung.add((r['E'], r['routing']))
        elif r['status'] == 'oom':
            done[_key(r)] = repeats
        elif r['status'] == 'ok':
            done[_key(r)] = done.get(_key(r), 0) + 1
    todo, skipped = [], []
    for c in cfgs:
        if c[1] == 'gmm' and (c[0], c[2]) in hung:
            skipped.append(c)
        elif done.get(c, 0) < repeats:
            todo.append(c)
    return todo, skipped


def sweep(path, repeats=3, budget_s=900, gmm=True, steps=10, warm=3, profile_balanced=True, hang_s=40):
    """Run every configuration `repeats` times, appending one JSON line per measurement.  Resumable: configurations
    already in `path` are skipped.  A watchdog writes a 'hang' line and exits the process (code 3) when one
    measurement exceeds `hang_s` seconds (torch._grouped_mm hung once in the EP benchmark); call again to resume."""
    import os
    import threading
    t0 = time.time()
    try:
        lines = [json.loads(x) for x in open(path)]
    except FileNotFoundError:
        lines = []
    todo, skipped = pending(configs(), lines, repeats)
    with open(path, 'a') as f:
        for E, b, r, cf, rc in skipped:
            f.write(json.dumps({'E': E, 'backend': b, 'routing': r, 'cf': cf, 'recompute': rc,
                                'status': 'unavailable_hang'}) + '\n')
        for cfg in todo:
            E, b, r, cf, rc = cfg
            row = {'E': E, 'backend': b, 'routing': r, 'cf': cf, 'recompute': rc}
            if b == 'gmm' and not gmm:
                f.write(json.dumps(dict(row, status='unavailable')) + '\n')
                continue
            if time.time() - t0 > budget_s:
                f.write(json.dumps(dict(row, status='skipped_budget')) + '\n')
                continue
            have = sum(1 for x in lines if x.get('status') == 'ok' and _key(x) == cfg)
            for rep in range(have, repeats):
                prof = profile_balanced and rep == 0 and cf == 0.0 and not rc and r != 'even'

                def die(row=row, rep=rep):
                    with open(path, 'a') as g:
                        g.write(json.dumps(dict(row, status='hang', rep=rep, hang_s=hang_s)) + '\n')
                    os._exit(3)
                timer = threading.Timer(hang_s, die)
                timer.start()
                try:
                    res = run_config(E, b, r, cf, rc, steps=steps, warm=warm, profile=prof)
                    res.update(status='ok', rep=rep)
                except torch.OutOfMemoryError:
                    res = dict(row, rep=rep, status='oom')
                    torch.cuda.empty_cache()
                finally:
                    timer.cancel()
                f.write(json.dumps(res) + '\n')
                f.flush()
    return len(todo)
