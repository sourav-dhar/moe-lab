"""Expert-parallel step benchmark (multi-process, one node).  Used by tools/modal_ep.py; runs on CPU/gloo for tests.

    for every (shape, EP, overlap, routing): build a GPT, shard its MoE layers EP-ways (DP = world / EP), run
    warm-up + measured training steps (fwd + bwd + gradient sync + AdamW) and record

        step time, tokens/s per GPU, time per stage (CUDA events), all-to-all share, peak GiB,
        rows received per rank (max / mean over the EP group), off-rank bytes per step vs theory.all_to_all_bytes

    routing  natural    router as initialised (tokens are random ids)
             even       forced exactly even: expert of assignment (t*k+j) is ((t*k+j)*5 + layer) mod E
             collapsed  selection bias +100 on the first 2k experts: every token picks only from them

Stage times: router / permute (incl. count exchange) / a2a_fwd / expert / combine (scatter-add) come from events around
each stage in the forward; a2a_bwd from the backward all-to-all; 'backward_other' = backward - a2a_bwd.
With overlap on, communication runs on a side stream, so a2a_* are not measured (None): use the step-time delta.
a2a_* include the time a rank waits for slower ranks (a straggler shows up as communication).
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moelab import ep, theory  # noqa: E402
from moelab.model import GPT, ModelCfg  # noqa: E402
from moelab.moe import MoECfg, grouped_mm_ok  # noqa: E402

SHAPES = {
    'tier0': dict(n_layer=12, width=384, n_head=6, n_experts=64, d_expert=128, top_k=8, seq=1024, mb=8),
    'large': dict(n_layer=8, width=1024, n_head=16, n_experts=64, d_expert=512, top_k=8, seq=1024, mb=4),
    'tiny': dict(n_layer=2, width=32, n_head=2, n_experts=8, d_expert=16, top_k=2, seq=16, mb=2),
}
ROUTINGS = ('natural', 'even', 'collapsed')
STAGES = ('router', 'permute', 'a2a_fwd', 'expert', 'combine', 'a2a_bwd')
TRACE = [False]
SCHEMA_RUN = ('shape', 'ep', 'dp', 'overlap', 'routing', 'step_ms', 'tokens_per_s_per_gpu', 'breakdown_ms', 'a2a_share',
              'peak_gib', 'rows_max_over_mean', 'bytes_measured', 'bytes_theory')


def build(shape, backend, grid, ep_size, overlap, routing, dev):
    s = SHAPES[shape]
    torch.manual_seed(0)
    m = MoECfg(n_experts=s['n_experts'], top_k=s['top_k'], d_expert=s['d_expert'], balance='none', seq_aux=0.0,
               score='sigmoid', backend=backend)
    model = GPT(ModelCfg(vocab=50304 if dev.type == 'cuda' else 257, n_layer=s['n_layer'], width=s['width'],
                         n_head=s['n_head'], ffn='moe', moe=m)).to(dev)
    if ep_size > 1:
        ep.shard_model(model, grid.ep_group, overlap)
    for li, mo in enumerate(model.moes()):
        _routing(mo, routing, li)
    return model


def _routing(m, routing, layer):
    E, k = m.c.n_experts, m.c.top_k
    if routing == 'collapsed':
        m.bias[:2 * k] = 100.0
    elif routing == 'even':
        base = type(m).route

        def route(xf, m=m, base=base):
            logits, scores, _, _ = base(m, xf)
            N = xf.shape[0]
            a = torch.arange(N, device=xf.device)[:, None] * k + torch.arange(k, device=xf.device)[None]
            idx = (a * 5 + layer) % E
            w = scores.gather(1, idx)
            if m.c.norm_topk:
                w = w / w.sum(-1, keepdim=True).clamp_min(1e-20)
            return logits, scores, idx, w * m.c.route_scale
        m.route = route


def _gather_obj(o, world):
    out = [None] * world
    dist.all_gather_object(out, o)
    return out


_WARMED = set()


def run_config(shape, ep_size, overlap, routing, grids, rank, world, dev, steps, warm, backend):
    if (shape, ep_size, overlap) not in _WARMED:   # first use pays allocator / cuBLAS / NCCL set-up: discard one run
        _WARMED.add((shape, ep_size, overlap))
        run_config(shape, ep_size, overlap, 'even', grids, rank, world, dev, 2, 3, backend)
    s = SHAPES[shape]
    cuda = dev.type == 'cuda'
    grid = grids.get(ep_size)
    model = build(shape, backend, grid, ep_size, overlap, routing, dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=cuda)
    N = s['mb'] * s['seq']
    g = torch.Generator().manual_seed(1000 + rank)
    vocab = model.cfg.vocab
    idx = torch.randint(0, vocab, (s['mb'], s['seq']), generator=g).to(dev)
    tgt = torch.randint(0, vocab, (s['mb'], s['seq']), generator=g).to(dev)
    timer = ep.StageTimer(cuda)
    moes = model.moes()
    ev = []
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    dist.barrier()

    def tr(msg):
        if TRACE[0]:
            torch.cuda.synchronize()
            print(f'[r{rank} {time.time() % 1000:.1f}] {msg}', flush=True)

    def step(measure):
        tr('step start')
        for m in moes:
            m.stat_rows = m.stat_off = 0
        if measure:
            e = [torch.cuda.Event(enable_timing=True) for _ in range(5)] if cuda else [time.perf_counter()]
        if measure and cuda:
            e[0].record()
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
            loss = model(idx, tgt) + model.aux_loss().to(dev)
        if measure and cuda:
            e[1].record()
        tr('fwd done')
        loss.backward()
        tr('bwd done')
        if measure and cuda:
            e[2].record()
        if ep_size > 1:
            ep.sync_replicated_grads(model, grid=grid)
        else:
            ep._flat_allreduce(list(model.parameters()), None, 1.0 / world)
        if measure and cuda:
            e[3].record()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if measure and cuda:
            e[4].record()
        if measure:
            ev.append(e if cuda else (e[0], time.perf_counter()))

    for _ in range(warm):
        step(False)
    for m in moes:
        m.step_counts.zero_()
    if cuda:
        torch.cuda.synchronize()
    dist.barrier()
    ep.set_timer(timer)
    rows = off = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        step(True)
        rows += sum(m.stat_rows for m in moes) if ep_size > 1 else len(moes) * N * s['top_k']
        off += sum(m.stat_off for m in moes) if ep_size > 1 else 0
    if cuda:
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    ep.set_timer(None)
    if cuda:
        tot = [e[0].elapsed_time(e[4]) for e in ev]
        parts = {'forward': sum(e[0].elapsed_time(e[1]) for e in ev), 'backward': sum(e[1].elapsed_time(e[2]) for e in ev),
                 'grad_sync': sum(e[2].elapsed_time(e[3]) for e in ev), 'optimizer': sum(e[3].elapsed_time(e[4]) for e in ev)}
        step_ms = sum(tot) / steps
    else:
        step_ms = wall / steps * 1e3
        parts = {'forward': 0.0, 'backward': 0.0, 'grad_sync': 0.0, 'optimizer': 0.0}
    st = timer.summary()
    bd = {k: v / steps for k, v in parts.items()}                 # events are already in ms
    for k in STAGES:
        bd[k] = st.get(k, 0.0) * 1e3 / steps
    if overlap:
        bd['a2a_fwd'] = bd['a2a_bwd'] = None
        bd['backward_other'] = None
    else:
        bd['backward_other'] = max(0.0, bd['backward'] - bd['a2a_bwd'])
    a2a = None if overlap or ep_size == 1 else (bd['a2a_fwd'] + bd['a2a_bwd']) / max(step_ms, 1e-9)
    peak = (torch.cuda.max_memory_allocated() if cuda else 0) / 2 ** 30
    emm = float(sum((m.step_counts.max() / m.step_counts.mean().clamp_min(1e-9)) for m in moes) / len(moes))
    mine = dict(expert_mm=emm, step_ms=step_ms, bd=bd, peak=peak, rows=rows / steps / len(moes), off=off / steps, a2a=a2a)
    allr = _gather_obj(mine, world)
    mean = lambda f: sum(f(r) for r in allr) / world  # noqa: E731
    keys = [k for k in bd if all(r['bd'][k] is not None for r in allr)]
    ep_rows = torch.tensor([r['rows'] for r in allr]).view(world // ep_size, ep_size)
    bytes_per = 2 if cuda else 4
    meas = mean(lambda r: r['off']) * model.cfg.width * bytes_per * 2 * 2         # dispatch+combine, fwd+bwd
    th = theory.all_to_all_bytes(N, s['top_k'], model.cfg.width, ep_size, len(moes), bytes_per, True) if ep_size > 1 else 0.0
    a2a_t = None if a2a is None else mean(lambda r: r['bd']['a2a_fwd'] + r['bd']['a2a_bwd'])
    out = dict(shape=shape, ep=ep_size, dp=world // ep_size, overlap=overlap, routing=routing, world=world,
               step_ms=mean(lambda r: r['step_ms']), step_ms_max=max(r['step_ms'] for r in allr),
               tokens_per_s_per_gpu=N / (mean(lambda r: r['step_ms']) / 1e3),
               breakdown_ms={k: (mean(lambda r, k=k: r['bd'][k]) if k in keys else None) for k in bd},
               a2a_share=None if a2a is None else a2a_t / mean(lambda r: r['step_ms']),
               peak_gib=max(r['peak'] for r in allr), peak_gib_per_rank=[r['peak'] for r in allr],
               rows_per_rank_layer=ep_rows.mean(0).tolist(),
               rows_max_over_mean=float((ep_rows.max(1).values / ep_rows.mean(1)).mean()),
               bytes_measured=meas, bytes_theory=th, bytes_ratio=(meas / th if th else None),
               a2a_gb_per_s=(meas / (a2a_t / 1e3) / 1e9 if a2a_t else None),
               expert_max_over_mean=mean(lambda r: r['expert_mm']), backend=backend, tokens_per_gpu=N, steps=steps)
    model = opt = None
    if cuda:
        torch.cuda.empty_cache()
    return out


def correctness(rank, world, dev, group):
    """EP layer on this device vs a single-device layer over the whole batch: fp32 (tight) and bf16 autocast."""
    from moelab.moe import MoE
    cuda = dev.type == 'cuda'
    out = {}
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
    for tag, dt, backend, ovl in (('fp32', None, 'loop', False), ('bf16', torch.bfloat16, 'gmm', False),
                                  ('fp32_overlap', None, 'loop', True), ('bf16_overlap', torch.bfloat16, 'gmm', True)):
        if dt is not None and not cuda:
            continue
        torch.manual_seed(0)
        c = MoECfg(n_experts=64 if cuda else 8, top_k=8 if cuda else 2, d_expert=128 if cuda else 16, balance='none',
                   seq_aux=0.0, backend=backend)
        C = 384 if cuda else 32
        ref = MoE(C, c, 4).to(dev)
        ref.router.data.normal_(0, 0.5)
        n = 4096 if cuda else 16
        base = type(ref).route

        def chunked(xf, ref=ref, base=base, n=n):      # route in blocks of n rows, like each EP rank does: with one big
            parts = [base(ref, xf[i:i + n]) for i in range(0, xf.shape[0], n)]     # GEMM a near-tie can flip an expert
            return tuple(torch.cat(t) for t in zip(*parts))
        ref.route = chunked
        e = ep.EPMoE.from_moe(ref, group)
        e.overlap = ovl
        del e.__dict__['route']                        # from_moe copies the instance dict: EP uses the class route
        g = torch.Generator().manual_seed(7)
        xg = torch.randn(world * n, C, generator=g).to(dev)
        wt = torch.randn(world * n, C, generator=g).to(dev)
        xr = xg.clone().requires_grad_(True)
        xe = xg[rank * n:(rank + 1) * n].clone().requires_grad_(True)
        with torch.autocast(dev.type, dtype=dt or torch.float32, enabled=dt is not None):
            yr = ref(xr[None]).reshape(-1, C)
            ye = e(xe[None]).reshape(-1, C)
        (yr.float() * wt).sum().backward()
        (ye.float() * wt[rank * n:(rank + 1) * n]).sum().backward()
        El = c.n_experts // world
        sl = slice(rank * El, (rank + 1) * El)
        rel = lambda a, b: float((a.detach().float() - b.detach().float()).norm() / b.detach().float().norm().clamp_min(1e-12))  # noqa: E731
        out[tag] = dict(out=rel(ye, yr[rank * n:(rank + 1) * n]), dx=rel(xe.grad, xr.grad[rank * n:(rank + 1) * n]),
                        dw_gu=rel(e.w_gu.grad, ref.w_gu.grad[sl]), dw_d=rel(e.w_d.grad, ref.w_d.grad[sl]))
    tol = {'fp32': 1e-4, 'bf16': 5e-2, 'fp32_overlap': 1e-4, 'bf16_overlap': 5e-2}
    allr = _gather_obj(out, world)
    res = {'per_rank': allr, 'tolerance': tol}
    res['pass'] = all(v <= tol[t] for r in allr for t, d in r.items() for v in d.values())
    return res


def worker(rank, world, job, outfile):
    cuda = job.get('device', 'cuda') == 'cuda'
    dev = torch.device('cuda', rank) if cuda else torch.device('cpu')
    ep.init_process_group(rank, world, backend='nccl' if cuda else 'gloo', port=job.get('port', 29533),
                          timeout_s=job.get('nccl_timeout', 600))
    TRACE[0] = bool(job.get('trace'))
    if job.get('debug_s'):
        import faulthandler
        faulthandler.dump_traceback_later(job['debug_s'], exit=False)
    try:
        res = {'meta': dict(world=world, device=torch.cuda.get_device_name(0) if cuda else 'cpu', torch=torch.__version__,
                            grouped_mm=bool(cuda and grouped_mm_ok(dev)), job={k: v for k, v in job.items() if k != 'port'}),
               'runs': []}
        if job.get('check', True):
            res['correctness'] = correctness(rank, world, dev, dist.group.WORLD)
            if rank == 0:
                print('correctness', json.dumps(res['correctness']), flush=True)
        if rank == 0:
            print('grids', flush=True)
        grids = {e: ep.make_grid(e) for e in job['eps'] if e > 1}
        t0 = time.time()
        budget = job.get('budget_s', 1e9)
        for rep_i in range(job.get('repeats', 1)):      # repeats outermost: off/on of one config are never far apart in time
            for shape in job['shapes']:
                for e in job['eps']:
                    for routing in job['routings']:
                        for overlap in ([False, True] if e > 1 else [False]):
                            if overlap and not job.get('overlap', True):
                                continue
                            stop = torch.tensor([float(time.time() - t0 > budget)], device=dev)
                            dist.broadcast(stop, 0)
                            if stop.item():
                                res['meta']['stopped_by_budget'] = True
                                continue
                            backend = job.get('backend') or ('bmm' if cuda else 'loop')
                            r = run_config(shape, e, overlap, routing, grids, rank, world, dev, job['steps'], job['warm'], backend)
                            r['repeat'] = rep_i
                            res['runs'].append(r)
                            if rank == 0:
                                print(f"[{time.time() - t0:6.0f}s] {shape} ep={e} ov={overlap} {routing}: {r['step_ms']:.1f} ms "
                                      f"a2a={r['a2a_share']} max/mean={r['rows_max_over_mean']:.2f} peak={r['peak_gib']:.1f}GiB", flush=True)
        if job.get('loop_arms'):             # overlap without the padding of 'bmm' (half micro-batches pad badly)
            for shape in job['shapes']:
                for e in [x for x in job['eps'] if x > 1]:
                    for overlap in (False, True):
                        stop = torch.tensor([float(time.time() - t0 > budget)], device=dev)
                        dist.broadcast(stop, 0)
                        if stop.item():
                            res['meta']['stopped_by_budget'] = True
                            continue
                        r = run_config(shape, e, overlap, 'even', grids, rank, world, dev, job['steps'], job['warm'], 'loop')
                        res['runs'].append(r)
                        if rank == 0:
                            print(f"[{time.time() - t0:6.0f}s] LOOP {shape} ep={e} ov={overlap}: {r['step_ms']:.1f} ms", flush=True)
        res['meta']['wall_s'] = time.time() - t0
        if rank == 0:
            with open(outfile, 'w') as f:
                json.dump(res, f)
    finally:
        dist.destroy_process_group()


def launch(world, job, outfile):
    import torch.multiprocessing as mp
    mp.spawn(worker, args=(world, job, outfile), nprocs=world, join=True)
    with open(outfile) as f:
        return json.load(f)


if __name__ == '__main__':
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument('--world', type=int, default=2)
    a.add_argument('--cpu', action='store_true')
    a.add_argument('--shapes', default='tiny')
    a.add_argument('--eps', default='1,2')
    a.add_argument('--steps', type=int, default=3)
    a.add_argument('--out', default='/tmp/ep_bench.json')
    a = a.parse_args()
    job = dict(device='cpu' if a.cpu else 'cuda', shapes=a.shapes.split(','), eps=[int(x) for x in a.eps.split(',')],
               routings=list(ROUTINGS), steps=a.steps, warm=1)
    print(json.dumps(launch(a.world, job, a.out))[:400])
