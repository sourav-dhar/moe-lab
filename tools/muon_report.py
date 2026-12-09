"""Muon vs AdamW summary (issue #22): reads results/<profile>/run_*.json, writes results/<profile>/muon_summary.json.

    python tools/muon_report.py [--profile full]

Verdict rule: a loss difference counts if |dval| > 0.09 and both seeds agree in sign; a mechanism metric (MaxVio,
dead experts) counts if it changes >= 2x on both seeds; otherwise inconclusive.  dval = muon - adamw (negative = Muon better).
MaxVio = mean of the last 20 logged values (mean over layers per log).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = {'opt-muon': 'bal-bias-seq', 'opt-muon-lr1e-3': 'bal-bias-seq'}     # seed 1 arms add '-s1' on both sides


def stats(r):
    cv = r['curve']
    mv = [v for v in cv['maxvio'][-20:] if v is not None]
    dead = [v for v in cv['dead'][-20:] if v is not None]
    return {'val': r['final_val'], 'maxvio_last20': float(np.mean(mv)), 'dead_last': dead[-1], 'dead_max_last20': max(dead),
            'tok_per_s': r['tok_per_s'], 'peak_gib': r['peak_mem_bytes'] / 2 ** 30, 'gpu': r['gpu'], 'lr': r['cfg']['lr'],
            'optimizer': r['cfg'].get('optimizer', 'adamw'), 'steps': r['steps'], 'diverged': r['diverged']}


def verdict(d_val, mv_ratio):
    loss = ('pass' if all(abs(d) > 0.09 for d in d_val) and len({np.sign(d) for d in d_val}) == 1 else 'inconclusive')
    mech = ('pass' if all(r >= 2 or r <= 0.5 for r in mv_ratio) and len({r >= 2 for r in mv_ratio}) == 1
            else 'inconclusive')
    return loss, mech


def main(profile='full'):
    d = ROOT / 'results' / profile
    out = {'rule': __doc__.split('Verdict rule:')[1].strip().splitlines()[0], 'arms': {}}
    for arm, base in ARMS.items():
        rows = {}
        for s in ('', '-s1'):
            a, b = json.load(open(d / f'run_{base}{s}.json')), json.load(open(d / f'run_{arm}{s}.json'))
            sa, sb = stats(a), stats(b)
            rows['seed1' if s else 'seed0'] = {
                'adamw': sa, 'muon': sb, 'dval': sb['val'] - sa['val'], 'maxvio_ratio': sb['maxvio_last20'] / sa['maxvio_last20'],
                'slowdown_pct': 100 * (1 - sb['tok_per_s'] / sa['tok_per_s']), 'same_gpu': sa['gpu'] == sb['gpu']}
        loss, mech = verdict([r['dval'] for r in rows.values()], [r['maxvio_ratio'] for r in rows.values()])
        out['arms'][arm] = {'seeds': rows, 'loss_verdict': loss, 'maxvio_verdict': mech}
    (d / 'muon_summary.json').write_text(json.dumps(out, indent=1))
    for arm, o in out['arms'].items():
        for sd, r in o['seeds'].items():
            print(f"{arm:<17}{sd}: val adamw {r['adamw']['val']:.4f} muon {r['muon']['val']:.4f} dval {r['dval']:+.4f} | maxvio "
                  f"{r['adamw']['maxvio_last20']:.3f} -> {r['muon']['maxvio_last20']:.3f} | dead {r['adamw']['dead_last']}->"
                  f"{r['muon']['dead_last']} (max20 {r['adamw']['dead_max_last20']}->{r['muon']['dead_max_last20']}) | tok/s "
                  f"{r['adamw']['tok_per_s']:,.0f}->{r['muon']['tok_per_s']:,.0f} ({r['slowdown_pct']:+.1f}% slower) | peak GiB "
                  f"{r['adamw']['peak_gib']:.1f}->{r['muon']['peak_gib']:.1f} | {r['adamw']['gpu']} / {r['muon']['gpu']}")
        print(f"  => loss: {o['loss_verdict']}  maxvio: {o['maxvio_verdict']}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--profile', default='full')
    main(p.parse_args().profile)
