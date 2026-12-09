"""Rebuild results/full/ana_gb_summary.json and print the issue #8 tables from committed files.  python tools/gb_report.py

MaxVio = mean of the last 20 logged values of the layer-averaged MaxVio (run_*.json curve['maxvio']); dead = final logged value.
Scope entropy = mean over layers of results/full/ana_scope_gb.json (seed-0 aux/seq rows: ana_scope.json).
MI = mean over layers of mi_class in results/full/ana_model_<run>.json.
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / 'results' / 'full'
L = Path(__file__).resolve().parents[1] / 'logs' / 'full'
RUNS = ['bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-aux-seq', 'bal-gb-w8', 'bal-gb-w8-s1', 'bal-gb-w64', 'bal-gb-w64-s1']
NEW = [n for n in RUNS if n.startswith('bal-gb')]


def load(p):
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    sc = {**load(R / 'ana_scope.json'), **load(R / 'ana_scope_gb.json')}
    out = {}
    for n in RUNS:
        r = load(R / f'run_{n}.json')
        c = r['curve']
        m = load(R / f'ana_model_{n}.json')
        out[n] = dict(val=r['final_val'], scope=float(np.mean(sc[n])) if n in sc else None,
                      mi=float(np.mean(m['mi_class'])) if m else None,
                      maxvio=round(float(np.mean(c['maxvio'][-20:])), 2), dead=c['dead'][-1])
    (R / 'ana_gb_summary.json').write_text(json.dumps(out, indent=1))
    print('| run | val | MaxVio (last-20 mean) | dead | scope entropy | MI |\n|---|---|---|---|---|---|')
    for n, x in out.items():
        print(f"| {n} | {x['val']:.4f} | {x['maxvio']:.2f} | {x['dead']} | {x['scope'] and round(x['scope'], 4)} | {x['mi'] and round(x['mi'], 4)} |")
    print('\ntransient, 3M-27M tokens (layer-averaged MaxVio peak; most dead experts in one layer):')
    for n in RUNS:
        rows = [x for x in (json.loads(t) for t in (L / f'{n}.jsonl').read_text().splitlines()) if 3e6 <= x['tokens'] <= 27e6]
        print(f"  {n}: MaxVio peak {max(np.mean([l['maxvio'] for l in x['layers']]) for x in rows):.1f}, "
              f"dead in one layer {max(max(l['dead'] for l in x['layers']) for x in rows)}")
    print('\ncost of the four new runs: $%.3f' % sum(load(R / f'run_{n}.json')['cost_usd'] for n in NEW))


if __name__ == '__main__':
    main()
