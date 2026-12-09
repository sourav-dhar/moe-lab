"""Phase-2 results -> docs/phase2.json (numbers quoted in README.md, see docs/claims.yaml) and docs/phase2.js (the companion page).

    python tools/export_phase2.py            write both files
    python tools/export_phase2.py --check    exit 1 if either file differs from what the results files give

Sources: results/full/run_*.json (+ ana_gb_summary.json, ana_ep_*.json, ana_model_*.json), results/ep/*.json,
results/studies/*_v2.json.  Nothing here is typed in: every value is read from those files or computed from them by the
rules below.

  pass rule      a loss difference counts if |dval| > 0.09 and both seeds agree in sign; a mechanism metric counts if it
                 changes at least 2x on both seeds.
  MaxVio         mean of the last 20 logged values of the layer-averaged MaxVio (run_*.json curve['maxvio']).
  dead           dead experts at the last log (curve['dead'][-1]).
  excess         max/mean GPU load minus 1.
  cost           container seconds x GPUs x price per GPU-hour / 3600 for benchmarks; sum of cost_usd for training runs.
"""
import glob
import json
import statistics as S
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
R = ROOT / 'results' / 'full'
EP = ROOT / 'results' / 'ep'
ST = ROOT / 'results' / 'studies'
THRESH = 0.09


def J(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def r6(x):
    return None if x is None or (isinstance(x, float) and x != x) else round(float(x), 6)


def run(n):
    d = J(R / f'run_{n}.json')
    c = d['curve']
    return dict(name=n, val=r6(d['final_val']), maxvio=r6(np.mean(c['maxvio'][-20:])), dead=int(c['dead'][-1]),
                tok_s=r6(d['tok_per_s']), peak_gib=r6(d['peak_mem_bytes'] / 2 ** 30), gpu=d['gpu'], cost_usd=r6(d['cost_usd']),
                wall_s=r6(d['wall_s']), n_experts=d['cfg']['n_experts'], top_k=d['cfg']['top_k'], d_expert=d['cfg']['d_expert'],
                recompute=bool(d['cfg'].get('recompute')))


def loss_verdict(d0, d1):
    if d0 > THRESH and d1 > THRESH:
        return 'loses'
    if d0 < -THRESH and d1 < -THRESH:
        return 'wins'
    return 'inconclusive'


def mech(base, arm):
    """Ratio base/arm of a lower-is-better metric on each seed; counts if >= 2x or <= 0.5x on both seeds."""
    rs = [b / a if a else None for b, a in zip(base, arm)]
    if None in rs:
        return dict(ratio=[r6(x) for x in rs], counts=False)
    return dict(ratio=[r6(x) for x in rs], counts=all(x >= 2 for x in rs) or all(x <= 0.5 for x in rs))


def sweep(base, arms, extra=None):
    """base = (run seed0, run seed1); arms = [(id, label, run0, run1)]; returns the study block."""
    b = [run(base[0]), run(base[1])]
    out = dict(baseline=dict(seeds=b, seed_gap=r6(b[1]['val'] - b[0]['val'])), arms={}, order=[a[0] for a in arms])
    for aid, label, n0, n1 in arms:
        s = [run(n0), run(n1)] if n1 else [run(n0)]
        a = dict(label=label, seeds=s)
        if n1:
            a['dval'] = [r6(x['val'] - y['val']) for x, y in zip(s, b)]
            a['loss_verdict'] = loss_verdict(*a['dval'])
            a['maxvio_mech'] = mech([x['maxvio'] for x in b], [x['maxvio'] for x in s])
        else:
            a['dval'] = [r6(s[0]['val'] - b[0]['val'])]
        if extra:
            extra(a, n0, n1)
        out['arms'][aid] = a
    return out


def build_training():
    t = {}
    # ---- #8 global-batch balancing
    gbs = J(R / 'ana_gb_summary.json')
    t['gb'] = sweep(('bal-aux-1e-3', 'bal-aux-1e-3-s1'), [
        ('w8', 'W=8', 'bal-gb-w8', 'bal-gb-w8-s1'), ('w64', 'W=64', 'bal-gb-w64', 'bal-gb-w64-s1'),
        ('seq', 'per sequence', 'bal-aux-seq', None)],
        extra=lambda a, n0, n1: a.update(scope=[r6(gbs[n]['scope']) for n in (n0, n1) if n],
                                         mi=[r6(gbs[n]['mi']) for n in (n0, n1) if n]))
    t['gb']['baseline']['scope'] = [r6(gbs[n]['scope']) for n in ('bal-aux-1e-3', 'bal-aux-1e-3-s1')]
    t['gb']['baseline']['mi'] = [r6(gbs['bal-aux-1e-3']['mi']), r6(gbs['bal-aux-1e-3-s1']['mi'])]
    # transient imbalance (3M-27M tokens) from the training logs
    tr = {}
    for n in ('bal-aux-1e-3', 'bal-aux-1e-3-s1', 'bal-gb-w8', 'bal-gb-w8-s1', 'bal-gb-w64', 'bal-gb-w64-s1'):
        rows = [json.loads(x) for x in (ROOT / 'logs' / 'full' / f'{n}.jsonl').read_text().splitlines()]
        rows = [x for x in rows if 3e6 <= x['tokens'] <= 27e6]
        tr[n] = dict(maxvio_peak=r6(max(np.mean([l['maxvio'] for l in x['layers']]) for x in rows)),
                     dead_peak=int(max(max(l['dead'] for l in x['layers']) for x in rows)))
    t['gb']['transient'] = tr
    # ---- #9 group-limited routing
    import group_report as G

    def ep_extra(a, n0, n1):
        rows = [G.row(n) for n in (n0, n1)]
        a['gpus_per_token'] = [r6(x['span']) for x in rows]
        a['a2a_mib'] = [r6(x['mb']) for x in rows]
    t['group'] = sweep(('bal-bias', 'bal-bias-s1'), [
        ('m4', 'm=4 of 8 groups', 'rt-group-g8-m4', 'rt-group-g8-m4-s1'), ('m2', 'm=2 of 8 groups', 'rt-group-g8-m2', 'rt-group-g8-m2-s1'),
        ('m1', 'm=1 of 8 groups', 'rt-group-g8-m1', 'rt-group-g8-m1-s1')], extra=ep_extra)
    base_rows = [G.row('bal-bias'), G.row('bal-bias-s1')]
    # bal-bias (seed 0) has no checkpoint, so its placement row is missing: the seed-1 value stands in for both seeds
    sp, mb = base_rows[1]['span'], base_rows[1]['mb']
    t['group']['baseline']['gpus_per_token'] = [r6(sp), r6(sp)]
    t['group']['baseline']['a2a_mib'] = [r6(mb), r6(mb)]
    for a in t['group']['arms'].values():
        a['gpus_mech'] = mech(t['group']['baseline']['gpus_per_token'], a['gpus_per_token'])
    # ---- #10 hash routing
    def hash_extra(a, n0, n1):
        a['topic_mi'] = [r6(np.mean(J(R / f'ana_model_{n}.json')['mi_topic'])) for n in (n0, n1)]
        a['tok_s_ratio'] = [r6(x['tok_s'] / y['tok_s']) for x, y in zip(a['seeds'], t['hash_base'])]
    t['hash_base'] = [run('bal-bias'), run('bal-bias-s1')]
    t['hash'] = sweep(('bal-bias', 'bal-bias-s1'), [('hash', 'hash routing', 'rt-hash', 'rt-hash-s1')], extra=hash_extra)
    del t['hash_base']
    # ---- #17 granularity, #18 shared, #19 dense-first (baseline bal-bias-seq, 64 x 128, top-8)
    bs = ('bal-bias-seq', 'bal-bias-seq-s1')
    t['gran'] = sweep(bs, [(f'e{e}', f'{e}x{8192 // e}', f'gran-{e}x{8192 // e}', f'gran-{e}x{8192 // e}-s1')
                           for e in (8, 16, 32, 128, 256)])
    t['gran']['arms']['e8']['label'] = '8x1024 (top-1)'
    for e in (16, 32, 128, 256):
        t['gran']['arms'][f'e{e}']['label'] = f'{e}x{8192 // e}'
    t['shared'] = sweep(bs, [('rs1', 'shared, scale 1', 'shared-rs1', 'shared-rs1-s1'), ('rs2p5', 'shared, scale 2.5', 'shared-rs2.5', 'shared-rs2.5-s1')])
    t['densefirst'] = sweep(bs, [('df1', 'first layer dense', 'df-1', 'df-1-s1'), ('df3', 'first 3 dense', 'df-3', 'df-3-s1'),
                                 ('dfalt', 'alternating dense / MoE', 'df-alt', 'df-alt-s1')])
    return t


# ---------------------------------------------------------------- expert parallelism (results/ep)
def pick(d, shape, ep, routing, overlap=False, backend='bmm'):
    m = [r for r in d['runs'] if (r['shape'], r['ep'], r['routing'], r['overlap'], r['backend']) == (shape, ep, routing, overlap, backend)]
    return m


def build_ep():
    d = J(EP / 'bench_h100x8.json')
    v2 = J(EP / 'overlap_v2_h100x8.json')
    out = dict(device=d['meta']['device'], world=d['meta']['world'], torch=d['meta']['torch'], rows={}, shapes=['tier0', 'large'], eps=[1, 2, 4, 8])
    for sh in out['shapes']:
        for e in out['eps']:
            for rt in ('even', 'collapsed', 'natural'):
                r = pick(d, sh, e, rt)[0]
                b = r['breakdown_ms']
                out['rows'][f'{sh}_ep{e}_{rt}'] = dict(
                    step_ms=r6(r['step_ms']), tok_s=r6(r['tokens_per_s_per_gpu']), a2a_share=r6(r['a2a_share']), peak_gib=r6(r['peak_gib']),
                    rank_max_mean=r6(r['rows_max_over_mean']), bytes_ratio=r6(r.get('bytes_ratio')), a2a_gb_s=r6(r.get('a2a_gb_per_s')),
                    forward=r6(b['forward']), backward=r6(b['backward']), grad_sync=r6(b['grad_sync']), optimizer=r6(b['optimizer']),
                    a2a_fwd=r6(b['a2a_fwd']), a2a_bwd=r6(b['a2a_bwd']), permute=r6(b['permute']), expert=r6(b['expert']))
    rw = out['rows']
    out['dp_vs_ep8_even'] = {sh: dict(ep1_tok_s=rw[f'{sh}_ep1_even']['tok_s'], ep8_tok_s=rw[f'{sh}_ep8_even']['tok_s'],
                                      pct=r6(100 * (rw[f'{sh}_ep8_even']['tok_s'] / rw[f'{sh}_ep1_even']['tok_s'] - 1)))
                             for sh in out['shapes']}
    out['collapse_slowdown_ep8'] = {sh: r6(rw[f'{sh}_ep8_collapsed']['step_ms'] / rw[f'{sh}_ep8_even']['step_ms']) for sh in out['shapes']}
    bal = [r for r in d['runs'] if r['routing'] == 'even' and r['ep'] > 1 and not r['overlap'] and r['backend'] == 'bmm']
    out['bytes_ratio_even'] = dict(min=r6(min(r['bytes_ratio'] for r in bal)), max=r6(max(r['bytes_ratio'] for r in bal)))
    out['a2a_gb_s_even_ep2_ep8'] = dict(min=r6(min(r['a2a_gb_per_s'] for r in bal if r['ep'] in (2, 8))),
                                        max=r6(max(r['a2a_gb_per_s'] for r in bal if r['ep'] in (2, 8))))
    # overlap: v1 = every off/on pair in bench_h100x8 (bmm and loop backends); v2 = interleaved repeats in overlap_v2
    pairs = []
    for sh in out['shapes']:
        for e in (2, 4, 8):
            for rt in ('even', 'collapsed', 'natural'):
                for be in ('bmm', 'loop'):
                    off, on = pick(d, sh, e, rt, False, be), pick(d, sh, e, rt, True, be)
                    if off and on:
                        pairs.append(on[0]['step_ms'] / off[0]['step_ms'])
    out['overlap_v1'] = dict(pairs=len(pairs), slower=sum(p > 1 for p in pairs), min_ratio=r6(min(pairs)), max_ratio=r6(max(pairs)))
    ov = {}
    for sh in out['shapes']:
        for e in (4, 8):
            off = [r['step_ms'] for r in pick(v2, sh, e, 'even', False)]
            on = [r['step_ms'] for r in pick(v2, sh, e, 'even', True)]
            v1off, v1on = pick(d, sh, e, 'even', False)[0]['step_ms'], pick(d, sh, e, 'even', True)[0]['step_ms']

            def comp(flag):
                rs = pick(v2, sh, e, 'even', flag)
                keys = ('forward', 'backward', 'grad_sync', 'optimizer', 'permute', 'expert', 'a2a_fwd')
                return {k: (None if rs[0]['breakdown_ms'][k] is None else r6(np.mean([r['breakdown_ms'][k] for r in rs]))) for k in keys}
            ov[f'{sh}_ep{e}'] = dict(off=[r6(x) for x in off], on=[r6(x) for x in on], ratio=r6(S.median(on) / S.median(off)),
                                     v1_off=r6(v1off), v1_on=r6(v1on), v1_ratio=r6(v1on / v1off), off_mean=r6(np.mean(off)), on_mean=r6(np.mean(on)),
                                     comp_off=comp(False), comp_on=comp(True), spread=r6(max(max(on) / min(on), max(off) / min(off)) - 1))
    out['overlap_v2'] = ov
    out['overlap_v2_slower'] = dict(pairs=sum(len(v['off']) for v in ov.values()),
                                    slower=sum(a > b for v in ov.values() for a, b in zip(v['on'], v['off'])))
    # cost of the benchmark files: container seconds x GPUs x table rate
    files = sorted(p for p in glob.glob(str(EP / '*.json')))
    cost = {}
    for p in files:
        m = J(p)['meta']
        cost[Path(p).stem] = r6(m['container_wall_s'] * m['world'] * m['price_per_gpu_hour'] / 3600)
    out['cost'] = dict(files=cost, total=r6(sum(cost.values())), rate_usd_h=J(p)['meta']['price_per_gpu_hour'],
                       h200_rate_usd_h=_h200_rate())
    out['cost']['total_h200_rate'] = r6(sum(c * out['cost']['h200_rate_usd_h'] / out['cost']['rate_usd_h'] for c in cost.values()))
    out['cost']['overlap_v2_billed_note'] = r6(J(EP / 'overlap_v2_h100x8.json')['meta']['est_cost_usd'])
    err = lambda f, prec: max(v for r in J(EP / f)['correctness']['per_rank'] for k, x in r.items() if k == prec for v in x.values())  # noqa: E731
    out['correct'] = dict(pass_x8=bool(d['correctness']['pass']), pass_v2=bool(v2['correctness']['pass']),
                          fp32_max_err=float(err('bench_h100x8.json', 'fp32')), bf16_max_err=float(err('bench_h100x8.json', 'bf16')))
    return out


def _h200_rate():
    import re
    m = re.search(r"'NVIDIA H200': ([0-9.]+)", (ROOT / 'moelab' / 'train.py').read_text(encoding='utf-8'))
    return float(m.group(1))


# ---------------------------------------------------------------- placement and serving studies (results/studies, v2)
TWO_SEED = [('bal-bias', 'bal-bias-s1'), ('bal-aux-1e-3', 'bal-aux-1e-3-s1'), ('bal-bias-seq', 'bal-bias-seq-s1')]


def build_studies():
    out = dict(gpu=J(ST / 'ep_bal-bias_v2.json')['gpu'], labelled_share=r6(J(ST / 'ep_bal-bias_v2.json')['labelled_share']), placement={}, k={}, quant={}, flips={})
    names = [Path(p).stem[len('ep_'):-len('_v2')] for p in sorted(glob.glob(str(ST / 'ep_*_v2.json')))]
    for n in names:
        e = J(ST / f'ep_{n}_v2.json')
        out['placement'][n] = {G: {kd: {k: r6(v) for k, v in e['result'][G][kd]['summary'].items()} for kd in ('inorder', 'greedy', 'rep_m_G', 'rep_m_2G')} for G in ('8', '16')}
    red = {}
    for a, b in TWO_SEED:
        for n in (a, b):
            p = out['placement'][n]['8']
            red[n] = dict(inorder_excess=r6(p['inorder']['same_mean'] - 1),
                          same_ratio=r6((p['inorder']['same_mean'] - 1) / (p['greedy']['same_mean'] - 1)),
                          cross_ratio=r6((p['inorder']['cross_mean'] - 1) / (p['greedy']['cross_mean'] - 1)))
            q = out['placement'][n]['16']
            red[n].update(rep_same_ratio=r6((q['greedy']['same_mean'] - 1) / (q['rep_m_G']['same_mean'] - 1)),
                          rep_cross_ratio=r6((q['greedy']['cross_mean'] - 1) / (q['rep_m_G']['cross_mean'] - 1)))
    out['placement_ratios'] = red
    out['placement_pass'] = dict(same=all(v['same_ratio'] >= 2 for v in red.values()), cross=all(v['cross_ratio'] >= 2 for v in red.values()),
                                 replicas=all(v['rep_same_ratio'] >= 2 and v['rep_cross_ratio'] >= 2 for v in red.values()))
    for p in sorted(glob.glob(str(ST / 'k_*_v2.json'))):
        k = J(p)
        n = k['name']
        g = k['grid']['renorm']
        out['k'][n] = dict(val={kk: r6(v) for kk, v in g.items()}, delta={kk: r6(g[kk] - g['8']) for kk in ('6', '4', '2')},
                           orig_mass_delta2=r6(k['grid']['orig_mass']['2'] - g['2']))
    for p in sorted(glob.glob(str(ST / 'quant_*_v2.json'))):
        q = J(p)
        out['quant'][q['name']] = dict(baseline=r6(q['baseline']), delta={s: round(float(v - q['baseline']), 9) for s, v in q['loss'].items()})  # 9 places: 4-decimal tables must not double-round
    for p in sorted(glob.glob(str(ST / 'flips_*_v2.json'))):
        f = J(p)
        out['flips'][f['name']] = dict(flip={v: r6(f['variants'][v]['flip_mean']) for v in f['variants']},
                                       loss_delta={v: r6(f['variants'][v]['loss_delta']) for v in f['variants']},
                                       replay_delta={v: r6(f['variants'][v]['replay_loss_delta']) for v in f['variants']},
                                       isolated_bf16=r6(f['isolated_router_precision']['flip_mean']))
    kd = [x['delta'] for x in out['k'].values()]
    out['k_summary'] = {k: dict(min=r6(min(d[k] for d in kd)), max=r6(max(d[k] for d in kd))) for k in ('6', '4', '2')}
    qs = [v for x in out['quant'].values() for s, v in x['delta'].items()]
    out['quant_summary'] = dict(max_abs=r6(max(abs(v) for v in qs)),
                                int8_max_abs=r6(max(abs(v) for x in out['quant'].values() for s, v in x['delta'].items() if s.startswith('int8'))),
                                lowbit_min=r6(min(v for x in out['quant'].values() for s, v in x['delta'].items() if not s.startswith('int8'))),
                                lowbit_max=r6(max(v for x in out['quant'].values() for s, v in x['delta'].items() if not s.startswith('int8'))))
    fl = list(out['flips'].values())
    out['flips_summary'] = dict(bf16_min=r6(min(f['flip']['bf16_router'] for f in fl)), bf16_max=r6(max(f['flip']['bf16_router'] for f in fl)),
                                batch_min=r6(min(f['flip'][b] for f in fl for b in ('batch1', 'batch4'))),
                                batch_max=r6(max(f['flip'][b] for f in fl for b in ('batch1', 'batch4'))),
                                loop_max=r6(max(f['flip']['backend_loop'] for f in fl)),
                                loss_max_abs=r6(max(abs(v) for f in fl for v in f['loss_delta'].values())))
    return out


# ---------------------------------------------------------------- cost of the phase-2 training runs
def build_cost():
    orig = {Path(x).stem[len('run_'):] for x in (ROOT / 'results' / 'ORIGINAL_STUDY.txt').read_text().split() if x}
    new = [run(Path(p).stem[len('run_'):]) for p in sorted(glob.glob(str(R / 'run_*.json'))) if Path(p).stem[len('run_'):] not in orig]
    h200 = [r for r in new if 'H200' in r['gpu']]
    rate = _h200_rate()
    return dict(runs=len(new), cost_usd=r6(sum(r['cost_usd'] for r in new)), gpu_hours=r6(sum(r['wall_s'] for r in new) / 3600),
                h200_runs=len(h200), h200_wall_s=r6(sum(r['wall_s'] for r in h200)), h200_cost_logged=r6(sum(r['cost_usd'] for r in h200)),
                h200_logged_rate=r6(sum(r['cost_usd'] for r in h200) / (sum(r['wall_s'] for r in h200) / 3600)),
                h200_rate=rate, h200_cost_at_rate=r6(sum(r['wall_s'] for r in h200) * rate / 3600),
                cost_with_h200_at_rate=r6(sum(r['cost_usd'] for r in new if r not in h200) + sum(r['wall_s'] for r in h200) * rate / 3600))


# ---------------------------------------------------------------- scoreboard
def build_scoreboard(t, ep, st):
    f = lambda v, d=3: f'{v:+.{d}f}'  # noqa: E731
    A = lambda k, a: t[k]['arms'][a]  # noqa: E731
    rows = []

    def add(rid, issue, question, verdict, headline, study):
        rows.append(dict(id=rid, issue=issue, question=question, verdict=verdict, headline=headline, study=study))
    add('gb', '#8', 'Does balancing over the last W batches beat per-batch balancing?',
        'inconclusive' if A('gb', 'w8')['loss_verdict'] == A('gb', 'w64')['loss_verdict'] == 'inconclusive' else 'check',
        f"dval W=8 {f(A('gb', 'w8')['dval'][0])} / {f(A('gb', 'w8')['dval'][1])}; W=64 {f(A('gb', 'w64')['dval'][0])} / {f(A('gb', 'w64')['dval'][1])}", 'gb')
    for m in ('m4', 'm2', 'm1'):
        a = A('group', m)
        add(f'group-{m}', '#9', f'Limit each token to {m[1]} of 8 expert groups: is the loss cost small?', a['loss_verdict'],
            f"dval {f(a['dval'][0])} / {f(a['dval'][1])}; GPUs per token {a['gpus_per_token'][0]:.2f} vs {t['group']['baseline']['gpus_per_token'][0]:.2f}", 'group')
    h = A('hash', 'hash')
    add('hash', '#10', 'Does a fixed hash of the token id match a learned router?', h['loss_verdict'],
        f"dval {f(h['dval'][0])} / {f(h['dval'][1])}; {h['tok_s_ratio'][0]:.1f}x / {h['tok_s_ratio'][1]:.1f}x tok/s", 'hash')
    g8 = A('gran', 'e8')
    add('gran-top1', '#17', 'Is top-1 with 8 big experts as good as top-8 of 64 small ones?', g8['loss_verdict'],
        f"dval {f(g8['dval'][0])} / {f(g8['dval'][1])}", 'gran')
    mid = [A('gran', k)['loss_verdict'] for k in ('e16', 'e32', 'e128', 'e256')]
    add('gran-rest', '#17', 'Does cutting the same width into 16 to 256 experts change loss?', 'inconclusive' if set(mid) == {'inconclusive'} else 'check',
        'all four within seed noise of 64 x 128', 'gran')
    sv = [A('shared', k)['loss_verdict'] for k in ('rs1', 'rs2p5')]
    add('shared', '#18', 'Does one always-on shared expert help?', 'inconclusive' if set(sv) == {'inconclusive'} else 'check',
        f"dval {f(A('shared', 'rs1')['dval'][0])} / {f(A('shared', 'rs1')['dval'][1])} (scale 1), {f(A('shared', 'rs2p5')['dval'][0])} / {f(A('shared', 'rs2p5')['dval'][1])} (2.5)", 'shared')
    dv = [A('densefirst', k)['loss_verdict'] for k in ('df1', 'df3', 'dfalt')]
    add('densefirst', '#19', 'Should the first layers be dense?', 'inconclusive' if set(dv) == {'inconclusive'} else 'check',
        f"dval {f(A('densefirst', 'df1')['dval'][0])} / {f(A('densefirst', 'df1')['dval'][1])} (first layer dense)", 'densefirst')
    sl = ep['dp_vs_ep8_even']
    add('ep-speed', '#24', 'Does expert parallelism speed up a model that fits on one GPU?',
        'loses' if sl['tier0']['pct'] < -10 else 'inconclusive', f"EP=8 vs EP=1 tok/s/GPU: {sl['tier0']['pct']:+.0f}% (small shape), {sl['large']['pct']:+.0f}% (large shape)", 'ep')
    cs = ep['collapse_slowdown_ep8']
    add('ep-balance', '#25', 'Does balanced routing make the EP step faster than a collapsed router?', 'wins' if min(cs.values()) >= 1.5 else 'check',
        f"collapsed step {cs['tier0']:.2f}x / {cs['large']:.2f}x the balanced step at EP=8", 'ep')
    o2 = ep['overlap_v2_slower']
    add('ep-overlap', '#25', 'Does overlapping all-to-all with compute (2 micro-batches) cut step time?', 'loses' if o2['slower'] == o2['pairs'] else 'check',
        f"slower in {o2['slower']} of {o2['pairs']} paired v2 runs", 'ep')
    pp = st['placement_pass']
    r = st['placement_ratios']
    add('place-greedy', '#26', 'Greedy (EPLB-style) placement vs in-order, same-domain traffic?', 'wins' if pp['same'] else 'check',
        f"excess imbalance cut {min(v['same_ratio'] for v in r.values()):.1f}x to {max(v['same_ratio'] for v in r.values()):.1f}x", 'placement')
    add('place-cross', '#26', 'Does the greedy placement still hold under a domain shift?', 'inconclusive' if not pp['cross'] else 'wins',
        f"cut only {min(v['cross_ratio'] for v in r.values()):.2f}x to {max(v['cross_ratio'] for v in r.values()):.2f}x", 'placement')
    add('place-replicas', '#26', 'Do replicas of the hottest experts cut imbalance a further 2×?', 'inconclusive' if not pp['replicas'] else 'wins',
        f"extra cut {min(v['rep_same_ratio'] for v in r.values()):.2f}x to {max(v['rep_same_ratio'] for v in r.values()):.2f}x (same domain)", 'placement')
    ks = st['k_summary']
    add('serve-k6', '#27', "Serve k'=6 of 8 experts without a counted loss?", 'inconclusive' if ks['6']['max'] < THRESH else 'loses',
        f"cost {ks['6']['min']:+.3f} to {ks['6']['max']:+.3f}, below 0.09", 'serving')
    add('serve-k2', '#27', "Serve k'=2 of 8 experts without a counted loss?", 'loses' if ks['2']['min'] > THRESH else 'inconclusive',
        f"cost {ks['2']['min']:+.2f} to {ks['2']['max']:+.2f} on every checkpoint", 'serving')
    q = st['quant_summary']
    add('quant', '#27', 'Do 4-bit experts cost counted loss?', 'inconclusive' if q['lowbit_max'] < THRESH else 'loses',
        f"int4 / MXFP4 cost {q['lowbit_min']:+.4f} to {q['lowbit_max']:+.4f}; int8 at most {q['int8_max_abs']:.4f}", 'serving')
    fs = st['flips_summary']
    add('flips', '#27', 'Do routing flips (bf16 router, batch size) change loss?', 'inconclusive' if fs['loss_max_abs'] < THRESH else 'loses',
        f"{100 * fs['bf16_min']:.1f}% to {100 * fs['bf16_max']:.1f}% of tokens flip; loss moves at most {fs['loss_max_abs']:.5f}", 'serving')
    assert all(x['verdict'] != 'check' for x in rows), [x for x in rows if x['verdict'] == 'check']
    return rows


def build():
    t = build_training()
    ep = build_ep()
    st = build_studies()
    return dict(
        rule=dict(threshold=THRESH, text='A loss difference counts if |dval| > 0.09 and both seeds agree in sign; a mechanism metric counts if it changes at least 2x on both seeds.',
                  maxvio='mean of the last 20 logged values of the layer-averaged MaxVio'),
        train=t, ep=ep, studies=st, cost=build_cost(), scoreboard=build_scoreboard(t, ep, st))


def main():
    data = build()
    js = 'window.MOELAB_P2 = ' + json.dumps(data, separators=(',', ':')) + ';\n'
    js_json = json.dumps(data, indent=1) + '\n'
    out = {ROOT / 'docs' / 'phase2.json': js_json, ROOT / 'docs' / 'phase2.js': js}
    if '--check' in sys.argv:
        bad = [p.name for p, v in out.items() if not p.exists() or p.read_text(encoding='utf-8') != v]
        print('docs/phase2 files stale: ' + ', '.join(bad) if bad else 'phase2 ok')
        sys.exit(1 if bad else 0)
    for p, v in out.items():
        p.write_text(v, encoding='utf-8')
        print('wrote', p.relative_to(ROOT))


if __name__ == '__main__':
    main()
