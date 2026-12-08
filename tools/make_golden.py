"""Regenerate tests/golden/bias_trace.json  (only via `make golden`).

A 5-step float64 CPU trace of one bias-balanced MoE layer on fixed inputs: per step the bias vector and MaxVio.
"""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moelab.moe import MoE, MoECfg  # noqa: E402

OUT = ROOT / 'tests' / 'golden' / 'bias_trace.json'


def trace():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(0)
        m = MoE(16, MoECfg(n_experts=8, top_k=2, d_expert=8, balance='bias', bias_gamma=1e-2, seq_aux=0.0,
                           router_init=0.5), 1)
        g = torch.Generator().manual_seed(1)
        out = []
        for _ in range(5):
            m(torch.randn(2, 16, 16, generator=g))
            st = m.read_stats()
            m.update_bias()
            out.append({'maxvio': round(float(st['maxvio']), 10), 'bias': [round(v, 10) for v in m.bias.tolist()]})
        return out
    finally:
        torch.set_default_dtype(prev)


if __name__ == '__main__':
    OUT.write_text(json.dumps(trace(), indent=1) + '\n')
    print(f'wrote {OUT}')
