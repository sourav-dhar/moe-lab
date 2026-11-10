"""What an MoE step costs on one GPU: tokens/s and peak memory for the dense model and the MoE variants, at the
training batch (32 x 1,024).  Lesson §6 says compute follows the active parameters and memory follows the
total; this measures how far a single-GPU PyTorch implementation is from that ideal, and why."""
from __future__ import annotations

import time

import torch

from .train import DEFAULTS, autocast, build, device, free, full_cfg, gpu_name, make_opt

CONFIGS = {
    'dense':             dict(ffn='dense'),
    'dense-wide (8x)':   dict(ffn='dense', d_ff=8192),
    'moe 64x128 k8, loop': dict(ffn='moe', backend='loop'),
    'moe 64x128 k8, padded bmm': dict(ffn='moe', backend='bmm'),
    'moe 64x128 k8, grouped mm': dict(ffn='moe', backend='gmm'),
    'moe 64x128 k8, cf 1.25': dict(ffn='moe', backend='bmm', capacity_factor=1.25),
    'moe 64x128 k8, grouped mm + recompute': dict(ffn='moe', backend='gmm', recompute=True),
    'moe 64x128 k8, bmm + recompute': dict(ffn='moe', backend='bmm', recompute=True),
    'moe 64x128 k8, grouped mm + chunked head': dict(ffn='moe', backend='gmm', ce_chunk=4096),
    'moe 8x1024 k1 (copy)': dict(ffn='moe', n_experts=8, top_k=1, d_expert=1024, backend='bmm'),
    'moe 60x128 k4 + shared 512': dict(ffn='moe', n_experts=60, top_k=4, d_shared=512, backend='bmm'),
}


def step_stats(cfg, batch=32, steps=8, warm=3):
    dev = device()
    c = full_cfg(dict(cfg, batch=batch))
    free()
    torch.cuda.reset_peak_memory_stats()
    model = build(c, dev)
    opt = make_opt(model, c, dev)
    counts = model.counts()
    x = torch.randint(0, 50257, (batch, c['seq']), device=dev)
    times = []
    try:
        for i in range(steps + warm):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with autocast(dev):
                loss = model(x, x) + (model.aux_loss() if model.moes() else 0)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.update_bias()
            torch.cuda.synchronize()
            if i >= warm:
                times.append(time.perf_counter() - t0)
        dt = sorted(times)[len(times) // 2]
        out = {'tok_per_s': batch * c['seq'] / dt, 'step_s': dt, 'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
               'oom': False}
    except torch.OutOfMemoryError:
        out = {'tok_per_s': None, 'step_s': None, 'peak_gib': None, 'oom': True}
    out.update({'total': counts['total'], 'active': counts['active'], 'flops_per_token': counts['flops_per_token']})
    if out['tok_per_s']:
        out['tflops'] = out['tok_per_s'] * counts['flops_per_token'] / 1e12
    del model, opt
    free()
    return out


def throughput():
    from . import store
    from .moe import grouped_mm_ok
    res = {'gpu': gpu_name(device()), 'torch': torch.__version__, 'grouped_mm': grouped_mm_ok(device()), 'configs': {}}
    for name, cfg in CONFIGS.items():
        res['configs'][name] = step_stats(cfg)
        print(name, res['configs'][name], flush=True)
    return store.save('bench_throughput_' + res['gpu'].replace(' ', '_'), res)
