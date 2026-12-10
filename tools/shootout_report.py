"""Summarise the balancer shootout (issue #20) from results/full/run_*.json into results/studies/shootout.{json,md}.

MaxVio = (max_i n_i - mean n) / mean n over the 64 experts of one layer, counted over one logging interval, then
averaged over the 12 MoE layers; the table reports the mean of the last 20 logging intervals.
Verdicts: |dval| > 0.09 and both seeds agree in sign; mechanism (MaxVio) >= 2x on both seeds; else inconclusive."""
import json
from pathlib import Path

R = Path('results/full')
ARMS = {'bal-bias': 'sign bias (baseline)', 'bal-aux-1e-3': 'softmax + aux 1e-3 (baseline)',
        'sh-quantile-lag': 'quantile, lagged single update (causal; the cited method)',
        'sh-quantile': 'quantile ORACLE, same-batch solve (non-causal ceiling)',
        'sh-quantile-ema': 'quantile ORACLE + EMA 0.9 (non-causal; EMA started from zero)',
        'sh-linear-bias': 'linear bias (gamma 3e-3)', 'sh-linear-bias-g1e-3': 'linear bias (gamma 1e-3, matched to baseline)',
        'sh-aux-sigmoid': 'sigmoid + aux 1e-3', 'sh-zloss-softmax': 'softmax + aux 1e-3 + z-loss 1e-3'}


def load(n):
    r = json.loads((R / f'run_{n}.json').read_text())
    c = r['curve']
    mv = c['maxvio'][-20:]
    return {'val': r['final_val'], 'maxvio': sum(mv) / len(mv), 'dead': c['dead'][-1], 'dead_max_last20': max(c['dead'][-20:]), 'tok_s': r['tok_per_s'],
            'peak_gib': r['peak_mem_bytes'] / 2 ** 30, 'gpu': r['gpu'], 'cost': r['cost_usd']}


def main():
    out, rows = {}, {}
    for a in ARMS:
        for s in (0, 1):
            n = a + ('' if s == 0 else '-s1')
            rows[n] = load(n)
    rows['sh-forced-even'] = load('sh-forced-even')
    ceil = rows['sh-forced-even']
    for n, r in rows.items():
        r['tok_s_vs_forced_even'] = r['tok_s'] / ceil['tok_s'] if r['gpu'] == ceil['gpu'] else None
    base = ('bal-bias', 'bal-aux-1e-3')
    for a in ARMS:
        if a in base:
            continue
        v = {}
        for b in base:
            d = [rows[a + sfx]['val'] - rows[b + sfx]['val'] for sfx in ('', '-s1')]
            m = [rows[b + sfx]['maxvio'] / max(rows[a + sfx]['maxvio'], 1e-9) for sfx in ('', '-s1')]
            loss = 'inconclusive' if not (all(x > 0.09 for x in d) or all(x < -0.09 for x in d)) else ('better' if d[0] < 0 else 'worse')
            mech = 'maxvio lower >=2x' if all(x >= 2 for x in m) else ('maxvio higher >=2x' if all(x <= .5 for x in m) else 'inconclusive')
            v[f'vs {b}'] = {'dval_seed0_seed1': [round(x, 4) for x in d], 'loss_verdict': loss,
                            'maxvio_baseline_over_arm': [round(x, 2) for x in m], 'maxvio_arm_over_baseline': [round(1 / max(x, 1e-9), 2) for x in m], 'mechanism_verdict': mech}
        out[a] = v
    total = sum(r['cost'] for n, r in rows.items() if n.startswith('sh-'))
    res = {'definition': __doc__.split('\n')[2:4], 'rows': rows, 'verdicts': out, 'shootout_cost_usd': round(total, 3)}
    Path('results/studies').mkdir(exist_ok=True)
    Path('results/studies/shootout.json').write_text(json.dumps(res, indent=1))
    L = ['| run | val | MaxVio (last 20 logs) | dead experts (last log / max of last 20) | tok/s | tok/s vs forced-even | peak GiB | GPU |', '|---|---|---|---|---|---|---|---|']
    for n, r in rows.items():
        rel = '' if r['tok_s_vs_forced_even'] is None else f"{r['tok_s_vs_forced_even']:.2f}"
        L.append(f"| {n} | {r['val']:.4f} | {r['maxvio']:.3f} | {r['dead']} / {r['dead_max_last20']} | {r['tok_s']:,.0f} | {rel} | {r['peak_gib']:.1f} | {r['gpu']} |")
    L += ['', 'forced-even is a control (random routing): its val is not a quality result.', '', '| arm | baseline | dval seed0, seed1 | loss verdict | MaxVio base/arm | mechanism |', '|---|---|---|---|---|---|']
    for a, v in out.items():
        for b, x in v.items():
            L.append(f"| {a} | {b[3:]} | {x['dval_seed0_seed1']} | {x['loss_verdict']} | {x['maxvio_baseline_over_arm']} | {x['mechanism_verdict']} |")
    L.append(f'\nShootout spend (JSON cost fields): ${total:.2f}')
    Path('results/studies/shootout.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


main()
