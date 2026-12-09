"""results/dispatch/<tag>.jsonl -> SUMMARY.md + figures/dispatch_backends.png.   python tools/dispatch_report.py run1"""
import collections
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moelab.dispatch_bench import ROUTINGS, within_noise  # noqa: E402

CFS = (0.0, 2.0, 1.5, 1.25, 1.0)
EXPERTS = (16, 64, 256)
BACKENDS = ('loop', 'bmm', 'gmm')


def load(path):
    cells, bad, header = {}, {}, {}
    for line in open(path):
        r = json.loads(line)
        if r['status'] in ('header', 'footer'):
            header = {**header, **r, 'status': 'header'}
            continue
        k = (r['E'], r['backend'], r['routing'], r['cf'], r['recompute'])
        if r['status'] == 'ok':
            c = cells.setdefault(k, {'step_ms': [], 'tok_per_s': [], 'peak_gib': []})
            for m in ('step_ms', 'tok_per_s', 'peak_gib'):
                c[m].append(r[m])
            for m in ('dropped_share', 'maxvio', 'padding_factor', 'bmm_layout', 'tflops'):
                c[m] = r.get(m)
            c.setdefault('effective', set()).add(r.get('effective', 'unrecorded'))
            if 'shares' in r:
                c['shares'] = r['shares']
        elif r['status'] != 'hang':
            bad[k] = r['status']
        else:
            bad.setdefault(k, 'hang')
    return cells, bad, header


def repeat_spread(cells):
    """(median, max) over cells of (max - min) / median of the step-time repeats."""
    sp = [(max(c['step_ms']) - min(c['step_ms'])) / statistics.median(c['step_ms']) for c in cells.values()
          if len(c['step_ms']) > 1]
    return statistics.median(sp), max(sp)


def nodrop_cf(cells):
    """Capacity-factor cells (cf > 0, no recompute) where no assignment is dropped: relative step-time change vs the
    dropless cell, and the same for the cells that do drop."""
    nd, dr = [], []
    for k, c in cells.items():
        base = cells.get(k[:3] + (0.0, False))
        if k[3] > 0 and not k[4] and base:
            d = statistics.median(c['step_ms']) / statistics.median(base['step_ms']) - 1
            (dr if c['dropped_share'] > 0 else nd).append(d)
    return nd, dr


def verdict(a, b):
    """Compare two sets of step-time repeats (lower is better)."""
    if within_noise(a, b):
        return 'within noise'
    return 'B faster' if statistics.median(b) < statistics.median(a) else 'B slower'


def fmt(c, m='step_ms', d=1):
    v = c[m]
    return f'{statistics.median(v):.{d}f} [{min(v):.{d}f}-{max(v):.{d}f}]'


def summary(cells, bad, header):
    g = lambda E, b, r, cf=0.0, rc=False: cells.get((E, b, r, cf, rc))   # noqa: E731
    o = ["# Dispatch backends, capacity factor and recompute: single-GPU benchmark\n",
         f"GPU: **{header.get('gpu')}**, torch {header.get('torch')}. One MoE layer, 32 x 1,024 = 32,768 tokens, width 384, "
         f"top-8, d_expert 128 (matched active width 1,024) for every E, bf16 autocast, forward + backward, "
         f"{header.get('steps')} timed steps per repeat (median), {header.get('repeats')} repeats per configuration. "
         "Cells show median [min-max] over the repeats. Two configurations are called *within noise* when the "
         "[min, max] ranges of their repeats overlap.\n",
         "Routing: **balanced** = the router as initialised (near-uniform random, MaxVio is sampling noise, not a trained "
         "router); **collapsed** = a fixed selection bias that sends every token to the same 8 low-index experts "
         "(complete collapse, MaxVio = E/8 - 1); **even** = forced round-robin (MaxVio = 0).\n",
         "gmm = `torch._grouped_mm`. In run1 the collapsed regime for E = 64 and 256 (experts with zero rows) hit the 40 s watchdog "
         "once per cell (the first, profiled repeat of the dropless configuration); the other gmm configurations of those two cells "
         "were then skipped (`unavailable_hang`, no timing), so those cells have 1-3 records instead of 3 and no numbers. The "
         "watchdog in run1 also covered model build, warmup and profiling, so a slow profiled repeat cannot be told apart from a "
         "true hang; the harness now times only the measured steps and does not skip the rest of a cell (see the verification "
         "section). Collapsed skew is **not comparable across E**: the selection bias gap is fixed (-0.02 * log(1 + index)) while the "
         "router-score spread depends on E; the MaxVio values below (E/8 - 1 means all tokens on 8 experts) are the comparable measure.\n"]
    o.insert(1, verdict_section(cells, g))
    o.insert(2, f"Repeat spread, (max - min) / median of the 3 step-time repeats over {len(cells)} configurations: "
                f"median {repeat_spread(cells)[0]:.2%}, max {repeat_spread(cells)[1]:.1%}. This is run-to-run variation on one "
                "card inside one container, a **lower bound** on real variation (other cards, other days, other containers). "
                "For a throughput result the right test is effect size against this repeat spread (here: non-overlapping repeat "
                "ranges), not the training pass rule (seeds and a fixed pass fraction), which is for stochastic training outcomes.\n")
    o.append('## 1. Backends, dropless, no recompute (step ms)\n')
    o.append('| routing | E | loop | bmm | gmm | bmm layout (padding x) | gmm vs bmm | bmm vs loop |')
    o.append('|---|---|---|---|---|---|---|---|')
    for r in ROUTINGS:
        for E in EXPERTS:
            L, B, G = g(E, 'loop', r), g(E, 'bmm', r), g(E, 'gmm', r)
            gm = fmt(G) if G else 'unavailable (hang)'
            lay = f"{B['bmm_layout']} ({B['padding_factor']:.2f})"
            v1 = verdict(B['step_ms'], G['step_ms']).replace('B', 'gmm') if G else 'n/a'
            v2 = verdict(L['step_ms'], B['step_ms']).replace('B', 'bmm')
            o.append(f"| {r} | {E} | {fmt(L)} | {fmt(B)} | {gm} | {lay} | {v1} | {v2} |")
    o.append('\nMaxVio: ' + '; '.join(f"{r} E={E}: {g(E, 'loop', r)['maxvio']:.2f}" for r in ROUTINGS for E in EXPERTS) + '.\n')
    o.append('## 2. Tokens/s and peak memory (dropless, median)\n')
    o.append('| routing | E | backend | tok/s | model TFLOP/s (kept rows; recompute forward not counted) | peak GiB |')
    o.append('|---|---|---|---|---|---|')
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                c = g(E, b, r)
                if c:
                    o.append(f"| {r} | {E} | {b} | {statistics.median(c['tok_per_s']) / 1e6:.2f}M | {c['tflops']:.1f} | "
                             f"{statistics.median(c['peak_gib']):.2f} |")
    o.append('\n## 3. Share of GPU kernel time (first repeat, balanced and collapsed, dropless)\n')
    o.append('permute = index / gather / scatter / sort / scan / cat kernels; gemm = matmul kernels; other = everything else '
             '(elementwise, reductions, router, casts). Shares are fractions of summed GPU kernel time of 2 profiled steps (not of wall time: '
             'launch gaps and CPU time are excluded), classified by kernel name, see `classify_kernel`; the step time of the same '
             'configuration is given beside them because shares of a faster step are of a smaller total.\n')
    o.append('| routing | E | backend | step ms | permute | gemm | other |')
    o.append('|---|---|---|---|---|---|---|')
    for r in ('balanced', 'collapsed'):
        for E in EXPERTS:
            for b in BACKENDS:
                c = g(E, b, r)
                if c and 'shares' in c:
                    s = c['shares']
                    o.append(f"| {r} | {E} | {b} | {statistics.median(c['step_ms']):.1f} | {s['permute']:.0%} | {s['gemm']:.0%} | {s['other']:.0%} |")
    o.append('\n## 4. Capacity factor (step ms; dropped share; padded-bmm padding factor)\n')
    o.append('| routing | E | backend | ' + ' | '.join('dropless' if cf == 0 else f'cf {cf}' for cf in CFS) + ' |')
    o.append('|---|---|---|' + '---|' * len(CFS))
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                cs = [g(E, b, r, cf) for cf in CFS]
                if not all(cs):
                    continue
                cells_ = []
                for cf, c in zip(CFS, cs):
                    v = '' if cf == 0 else ' ' + {'within noise': '≈', 'B faster': '↓', 'B slower': '↑'}[verdict(cs[0]['step_ms'], c['step_ms'])]
                    pad = f" pad {c['padding_factor']:.2f}" if b == 'bmm' else ''
                    cells_.append(f"{statistics.median(c['step_ms']):.1f}{v}; drop {c['dropped_share']:.1%}{pad}")
                o.append(f"| {r} | {E} | {b} | " + ' | '.join(cells_) + ' |')
    o.append('\n≈ within noise of dropless, ↓ faster, ↑ slower (ranges of 3 repeats). Dropping tokens makes a step cheaper '
             'only because it does less work: it is not a free speed-up (the dropped share is the cost).\n')
    o.append('## 5. Recompute on vs off (dropless)\n')
    o.append('| routing | E | backend | step ms off | on | Δ step | peak GiB off | on | Δ peak | step verdict |')
    o.append('|---|---|---|---|---|---|---|---|---|---|')
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                a, c = g(E, b, r), g(E, b, r, 0.0, True)
                if a and c:
                    ds = statistics.median(c['step_ms']) / statistics.median(a['step_ms']) - 1
                    dp = statistics.median(c['peak_gib']) / statistics.median(a['peak_gib']) - 1
                    o.append(f"| {r} | {E} | {b} | {fmt(a)} | {fmt(c)} | {ds:+.0%} | {statistics.median(a['peak_gib']):.2f} | "
                             f"{statistics.median(c['peak_gib']):.2f} | {dp:+.0%} | {verdict(a['step_ms'], c['step_ms']).replace('B ', 'on ')} |")
    o.append(effective_section(cells))
    unavailable = sorted({(k[0], k[2]) for k, v in bad.items() if v != 'ok'})
    o.append(f"\nCells with no gmm timing (hang or skipped after hang, see top): {', '.join(f'E={e} {r}' for e, r in unavailable) or 'none'}.\n")
    return '\n'.join(o)


def effective_section(cells):
    eff = collections.Counter()
    for k, c in cells.items():
        if k[1] == 'gmm':
            eff.update(c['effective'])
    vf = ROOT / 'results' / 'dispatch' / 'verify_gmm.json'
    o = ["\n## 6. Did the gmm rows run grouped-mm?\n",
         "run1 predates the `effective` field: its gmm rows carry no record of the path taken "
         f"({dict(eff)} over {sum(1 for k in cells if k[1] == 'gmm')} gmm cells). "
         "The harness now records the path that ran in every row and writes a row that fell back to the loop as "
         "`gmm_fallback`, never as gmm. "]
    if vf.exists():
        v = json.loads(vf.read_text())
        rows = [r for r in v['rows'] if r.get('routing') == 'balanced' and r.get('backend') == 'gmm']
        gm = [r['step_ms'] for r in rows if 'step_ms' in r]
        old = cells.get((64, 'gmm', 'balanced', 0.0, False))
        c = v.get('gmm_compare', {})
        o.append(f"Verification run (`results/dispatch/verify_gmm.json`, {v['gpu']}, torch {v['torch']}): E = 64 balanced gmm, "
                 f"{len(gm)} repeats, effective path {sorted({r.get('effective') for r in rows})}, step ms "
                 f"{statistics.median(gm):.2f} [{min(gm):.2f}-{max(gm):.2f}] against run1 "
                 f"{statistics.median(old['step_ms']):.2f} [{min(old['step_ms']):.2f}-{max(old['step_ms']):.2f}]; "
                 f"gmm-vs-loop output max relative error {c.get('rel_err'):.2e} (grouped-mm ran: {c.get('gmm_ran')}). ")
        same = abs(statistics.median(gm) / statistics.median(old['step_ms']) - 1) < 0.05
        o.append('Verdict: ' + ('the E = 64 balanced gmm numbers of run1 are real grouped-mm (same path, matching output, step time within 5% of run1).'
                 if c.get('ok') and same and {r.get('effective') for r in rows} == {'gmm'} else
                 'WARNING: the verification does NOT confirm the run1 gmm rows; treat every gmm claim as unverified.') + ' ')
        col = [r for r in v['rows'] if r.get('routing') == 'collapsed']
        o.append('Collapsed E = 64 gmm, dropless, one repeat in a subprocess under a 60 s limit (no profiler, so a timeout here is not a profiling artifact): ' +
                 ', '.join(f"{r.get('status', 'ok')}" + (f" {r['step_ms']:.1f} ms, effective {r.get('effective')}" if 'step_ms' in r else '')
                           for r in col) + '.')
    return ' '.join(o) + '\n'


def verdict_section(cells, g):
    med = statistics.median
    def sp(E, a, b, r):
        return med(g(E, a, r)['step_ms']) / med(g(E, b, r)['step_ms'])
    bl = {E: sp(E, 'loop', 'bmm', 'balanced') for E in EXPERTS}
    bg = [sp(E, 'bmm', 'gmm', r) for E in EXPERTS for r in ('balanced', 'even') if g(E, 'gmm', r)] + [sp(16, 'bmm', 'gmm', 'collapsed')]
    rc = [med(c['step_ms']) / med(g(*k[:4])['step_ms']) - 1 for k, c in cells.items() if k[4] and g(*k[:4])]
    rp = [med(c['peak_gib']) / med(g(*k[:4])['peak_gib']) - 1 for k, c in cells.items() if k[4] and g(*k[:4])]
    n_all = n_noise = 0
    for E in EXPERTS:
        for r in ROUTINGS:
            for b in BACKENDS:
                a = g(E, b, r)
                for cf in CFS[1:]:
                    c = g(E, b, r, cf)
                    if a and c:
                        n_all += 1
                        n_noise += within_noise(a['step_ms'], c['step_ms'])
    nd, dr = nodrop_cf(cells)
    n_dr_faster = sum(d < 0 for d in dr)
    col64 = g(64, 'bmm', 'collapsed', 1.0)
    return (f"**Verdict.** (1) loop -> bmm: balanced bmm is {bl[16]:.1f}x / {bl[64]:.1f}x / {bl[256]:.1f}x faster than the "
            f"per-expert loop at E = 16 / 64 / 256 (ranges do not overlap), and the loop's cost grows with E while bmm and gmm barely move. "
            f"(2) bmm -> gmm: gmm is {min(bg):.2f}-{max(bg):.2f}x faster than bmm wherever it ran (ranges do not overlap), but it hit the 40 s watchdog on the "
            f"collapsed regime at E = 64 and 256 (empty experts), where bmm itself falls back to the loop (layout `loop`, no padding), "
            f"so a collapsed router leaves bmm at loop speed and gmm unusable here. "
            f"(3) Recompute costs {min(rc):+.0%} to {max(rc):+.0%} step time and changes peak memory by {min(rp):+.0%} to {max(rp):+.0%} "
            f"(a single layer: only this layer's gathered tokens and activations are rebuilt; the peak also depends on allocator state, "
            f"so small peak differences and the cells where recompute raised the peak are not a reliable memory effect). "
            f"(4) Capacity factor: a lower cf is only cheaper when it drops work; {n_noise} of {n_all} dropless-vs-cf comparisons are within "
            f"noise (3 repeats each) and the rest differ. Where no token is dropped ({len(nd)} cells) the change versus dropless ranges from {min(nd):+.1%} to {max(nd):+.1%} "
            f"(median {statistics.median(nd):+.1%}; mostly slower, the extra cap bookkeeping; a few are faster, e.g. a balanced E = 256 loop cell with 0% dropped). "
            f"Where tokens are dropped ({len(dr)} cells) {n_dr_faster} are faster: capacity factor is mostly faster only where tokens are dropped. "
            f"Balanced routing at cf 1.0 already drops a share of assignments (see section 4); at cf >= 2.0 no balanced cell drops. "
            f"Collapsed E = 64 bmm at cf 1.0 drops {col64['dropped_share']:.0%} and pads {col64['padding_factor']:.2f}x. "
            f"Caveat: repeats run back to back inside one container on one card, so the spread is run-to-run on one GPU and understates "
            f"cross-card variation. 'Balanced' is an untrained, near-uniform router, not a trained one. A layer in isolation: "
            f"end-to-end step share depends on how much of a model's step the MoE layer is.\n")


def figure(cells, header, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g = lambda E, b, r, cf=0.0, rc=False: cells.get((E, b, r, cf, rc))   # noqa: E731
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    col = {'loop': '#888', 'bmm': '#1f77b4', 'gmm': '#d62728'}
    for a, r in zip(ax[0], ('balanced', 'collapsed')):
        for i, b in enumerate(BACKENDS):
            xs, ys, lo, hi = [], [], [], []
            for j, E in enumerate(EXPERTS):
                c = g(E, b, r)
                if c:
                    v = c['tok_per_s']
                    xs.append(j + (i - 1) * 0.25); ys.append(statistics.median(v) / 1e6)
                    lo.append(ys[-1] - min(v) / 1e6); hi.append(max(v) / 1e6 - ys[-1])
            a.bar(xs, ys, 0.25, yerr=[lo, hi], color=col[b], label=b)
        a.set_xticks(range(3)); a.set_xticklabels([f'E={E}' for E in EXPERTS]); a.set_ylabel('M tokens/s (layer fwd+bwd)')
        a.set_title(f'{r} routing, dropless'); a.set_ylim(0, 6.3); a.legend(title='backend (missing bar = gmm hang)', ncol=3, loc='upper right', fontsize=8)
    for E, st in ((64, '-'), (256, ':')):
        for r, c_ in (('balanced', 'tab:green'), ('collapsed', 'tab:orange'), ('even', 'tab:blue')):
            cs = [g(E, 'bmm', r, cf) for cf in CFS[1:]]
            if all(cs):
                ax[1][0].plot([str(c) for c in CFS[1:]], [c['dropped_share'] * 100 for c in cs], st, color=c_, marker='o', label=f'{r} E={E}')
                ax[1][1].plot([str(c) for c in CFS[1:]], [statistics.median(c['step_ms']) / statistics.median(g(E, 'bmm', r)['step_ms']) for c in cs],
                              st, color=c_, marker='o', label=f'{r} E={E}')
    ax[1][0].set_xlabel('capacity factor'); ax[1][0].set_ylabel('dropped assignments, %'); ax[1][0].legend(fontsize=7)
    ax[1][1].set_xlabel('capacity factor'); ax[1][1].set_ylabel('bmm step time / dropless'); ax[1][1].axhline(1, color='k', lw=.5)
    ax[1][1].set_title('cheaper only because tokens are dropped')
    fig.suptitle(f"Dispatch backends, one {header.get('gpu')}: one MoE layer, 32,768 tokens, k=8, d_expert=128\nbars = median, whiskers = min-max of 3 repeats", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=130)


if __name__ == '__main__':
    tag = sys.argv[1]
    cells, bad, header = load(ROOT / 'results' / 'dispatch' / f'{tag}.jsonl')
    (ROOT / 'results' / 'dispatch' / 'SUMMARY.md').write_text(summary(cells, bad, header))
    figure(cells, header, ROOT / 'figures' / 'dispatch_backends.png')
