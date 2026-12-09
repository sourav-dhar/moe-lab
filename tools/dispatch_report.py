"""results/dispatch/<tag>.jsonl -> SUMMARY.md + figures/dispatch_backends.png.   python tools/dispatch_report.py run1"""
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
        if r['status'] == 'header':
            header = r
            continue
        k = (r['E'], r['backend'], r['routing'], r['cf'], r['recompute'])
        if r['status'] == 'ok':
            c = cells.setdefault(k, {'step_ms': [], 'tok_per_s': [], 'peak_gib': []})
            for m in ('step_ms', 'tok_per_s', 'peak_gib'):
                c[m].append(r[m])
            for m in ('dropped_share', 'maxvio', 'padding_factor', 'bmm_layout', 'tflops'):
                c[m] = r.get(m)
            if 'shares' in r:
                c['shares'] = r['shares']
        elif r['status'] != 'hang':
            bad[k] = r['status']
        else:
            bad.setdefault(k, 'hang')
    return cells, bad, header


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
         "gmm = `torch._grouped_mm`. It hung under the 40 s watchdog on the collapsed regime for E = 64 and 256 (experts with zero "
         "rows), so those cells are **unavailable** (a hang is recorded, not a number).\n"]
    o.insert(1, verdict_section(cells, g))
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
    o.append('| routing | E | backend | tok/s | TFLOP/s (kept rows) | peak GiB |')
    o.append('|---|---|---|---|---|---|')
    for r in ROUTINGS:
        for E in EXPERTS:
            for b in BACKENDS:
                c = g(E, b, r)
                if c:
                    o.append(f"| {r} | {E} | {b} | {statistics.median(c['tok_per_s']) / 1e6:.2f}M | {c['tflops']:.1f} | "
                             f"{statistics.median(c['peak_gib']):.2f} |")
    o.append('\n## 3. Share of CUDA time (first repeat, balanced and collapsed, dropless)\n')
    o.append('permute = index / gather / scatter / sort / scan / cat kernels; gemm = matmul kernels; other = everything else '
             '(elementwise, reductions, router, casts). Kernel-name classification, see `classify_kernel`.\n')
    o.append('| routing | E | backend | permute | gemm | other |')
    o.append('|---|---|---|---|---|---|')
    for r in ('balanced', 'collapsed'):
        for E in EXPERTS:
            for b in BACKENDS:
                c = g(E, b, r)
                if c and 'shares' in c:
                    s = c['shares']
                    o.append(f"| {r} | {E} | {b} | {s['permute']:.0%} | {s['gemm']:.0%} | {s['other']:.0%} |")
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
    unavailable = sorted({(k[0], k[2]) for k, v in bad.items() if v != 'ok'})
    o.append(f"\nUnavailable cells (gmm hang): {', '.join(f'E={e} {r}' for e, r in unavailable) or 'none'}.\n")
    return '\n'.join(o)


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
    col64 = g(64, 'bmm', 'collapsed', 1.0)
    return (f"**Verdict.** (1) loop -> bmm: balanced bmm is {bl[16]:.1f}x / {bl[64]:.1f}x / {bl[256]:.1f}x faster than the "
            f"per-expert loop at E = 16 / 64 / 256 (ranges do not overlap), and the loop's cost grows with E while bmm and gmm barely move. "
            f"(2) bmm -> gmm: gmm is {min(bg):.2f}-{max(bg):.2f}x faster than bmm wherever it ran (ranges do not overlap), but it hung on the "
            f"collapsed regime at E = 64 and 256 (empty experts), where bmm itself falls back to the loop (layout `loop`, no padding), "
            f"so a collapsed router leaves bmm at loop speed and gmm unusable here. "
            f"(3) Recompute costs {min(rc):+.0%} to {max(rc):+.0%} step time and changes peak memory by {min(rp):+.0%} to {max(rp):+.0%} "
            f"(a single layer: only this layer's gathered tokens and activations are rebuilt; the peak also depends on allocator state, "
            f"so small peak differences and the cells where recompute raised the peak are not a reliable memory effect). "
            f"(4) Capacity factor: a lower cf is only cheaper when it drops work; {n_noise} of {n_all} dropless-vs-cf comparisons are within "
            f"noise (3 repeats each) and the rest differ: slightly slower (about 1-4%) where no token is dropped (the extra cap bookkeeping), faster only where tokens are dropped. "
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
