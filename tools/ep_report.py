"""results/ep/bench_*.json -> results/ep/SUMMARY.md (tables) and figures/ep_step_breakdown.png.  Numbers come only from the JSON."""
import glob
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
f1 = lambda v: '-' if v is None else f'{v:.1f}'  # noqa: E731
pct = lambda v: '-' if v is None else f'{100 * v:.0f}%'  # noqa: E731


def load():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'results', 'ep', 'bench_*.json'))):
        out.append((os.path.basename(p), json.load(open(p))))
    return out


def table(runs, backend):
    rows = ['| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        if r['backend'] != backend:
            continue
        rows.append(f"| {r['shape']} | {r['ep']} | {r['dp']} | {r['routing']} | {'on' if r['overlap'] else 'off'} | {r['step_ms']:.1f} | "
                    f"{r['tokens_per_s_per_gpu']:.0f} | {pct(r['a2a_share'])} | {r['peak_gib']:.1f} | {r['rows_max_over_mean']:.2f} | "
                    f"{r['expert_max_over_mean']:.2f} | {'-' if r['bytes_ratio'] is None else format(r['bytes_ratio'], '.2f')} |")
    return '\n'.join(rows)


def breakdown_table(runs):
    rows = ['| shape | EP | routing | step | forward | backward | grad sync | optimizer | router | permute | a2a fwd | expert | combine | a2a bwd |',
            '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in runs:
        if r['overlap'] or r['backend'] != 'bmm':
            continue
        b = r['breakdown_ms']
        rows.append(f"| {r['shape']} | {r['ep']} | {r['routing']} | {r['step_ms']:.1f} | {f1(b['forward'])} | {f1(b['backward'])} | "
                    f"{f1(b['grad_sync'])} | {f1(b['optimizer'])} | {f1(b['router'])} | {f1(b['permute'])} | {f1(b['a2a_fwd'])} | "
                    f"{f1(b['expert'])} | {f1(b['combine'])} | {f1(b['a2a_bwd'])} |")
    return '\n'.join(rows)


def overlap_lines(runs):
    out = []
    for backend in ('bmm', 'loop'):
        for r in runs:
            if r['overlap'] or r['backend'] != backend or r['ep'] == 1:
                continue
            o = [x for x in runs if x['overlap'] and x['backend'] == backend and (x['shape'], x['ep'], x['routing']) ==
                 (r['shape'], r['ep'], r['routing'])]
            if o:
                out.append(f"- {r['shape']} EP={r['ep']} {r['routing']} ({backend}): {r['step_ms']:.1f} ms -> {o[0]['step_ms']:.1f} ms "
                           f"with overlap ({100 * (r['step_ms'] / o[0]['step_ms'] - 1):+.0f}% throughput)")
    return '\n'.join(out)


def figure(files):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pick = [f for f in files if f[0] == 'bench_h100x8.json'] or files[-1:]
    name, res = pick[0]
    shapes = [s for s in ('tier0', 'large') if any(r['shape'] == s for r in res['runs'])]
    fig, axs = plt.subplots(len(shapes), 2, figsize=(11, 3.6 * len(shapes)), squeeze=False)
    cats = [('router', '#9ecae1'), ('permute', '#6baed6'), ('a2a_fwd', '#d62728'), ('expert', '#2ca02c'),
            ('combine', '#98df8a'), ('a2a_bwd', '#ff9896'), ('other', '#bdbdbd'), ('grad_sync', '#9467bd'), ('optimizer', '#c5b0d5')]
    for i, s in enumerate(shapes):
        for j, routing in enumerate(('even', 'collapsed')):
            ax = axs[i][j]
            rs = [r for r in res['runs'] if r['shape'] == s and r['routing'] == routing and not r['overlap'] and r['backend'] == 'bmm']
            rs.sort(key=lambda r: r['ep'])
            bottoms = [0.0] * len(rs)
            for c, col in cats:
                vals = []
                for r in rs:
                    b = r['breakdown_ms']
                    if c == 'other':
                        known = sum(b[k] or 0 for k in ('router', 'permute', 'a2a_fwd', 'expert', 'combine', 'a2a_bwd', 'grad_sync', 'optimizer'))
                        vals.append(max(0.0, r['step_ms'] - known))
                    else:
                        vals.append(b[c] or 0.0)
                ax.bar([f"EP{r['ep']}\nDP{r['dp']}" for r in rs], vals, bottom=bottoms, color=col, label=c.replace('_', ' '))
                bottoms = [a + b for a, b in zip(bottoms, vals)]
            ax.set_title(f'{s}, {routing} routing', fontsize=10)
            ax.set_ylabel('ms / step')
    h, l = axs[0][0].get_legend_handles_labels()
    dev = res['meta']['device']
    fig.suptitle(f"Measured step-time breakdown, {res['meta']['world']} x {dev} ({name})", fontsize=10)
    fig.legend(h, l, loc='lower center', ncol=9, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    os.makedirs(os.path.join(ROOT, 'figures'), exist_ok=True)
    path = os.path.join(ROOT, 'figures', 'ep_step_breakdown.png')
    assert not os.path.exists(path) or '--force' in sys.argv, 'figure exists'
    fig.savefig(path, dpi=140)


def main():
    files = load()
    md = ['# Measured expert parallelism (results/ep)', '',
          'Every number below comes from the JSON files in this directory (`tools/ep_bench.py`, run by `tools/modal_ep.py`). '
          'Stage times are CUDA events; a2a times include waiting for slower ranks; with overlap on, a2a is not separable and is shown as "-".', '',
          '**Hardware: Modal was asked for H100 cards; all runs below except `smoke_bmm_h100x2.json` (NVIDIA H100 80GB HBM3) report NVIDIA H200 (file names say h100). '
          'Absolute numbers are H200 numbers.** No trained checkpoint is used anywhere in this benchmark and none was substituted: layers are freshly initialised (seed 0) and tokens are random ids; '
          '"natural" routing is the router as initialised, "even" and "collapsed" force the routing.',
          'Costs use the 3.95 USD/h H100 rate of the price table for every card; the H200 rate currently published by Modal is 4.99 USD/h, so H200 costs are about 26% higher than printed.', '']
    for name, res in files:
        m = res['meta']
        md += [f"## {name}: {m['world']} x {m['device']}, torch {m['torch']}", '',
               f"GPU correctness (EP == single-GPU reference): {'PASS' if res['correctness']['pass'] else 'FAIL'}; "
               f"GPU-time cost ${m['container_wall_s'] * m['world'] * m['price_per_gpu_hour'] / 3600:.2f} (container time x {m['world']} GPUs x ${m['price_per_gpu_hour']}/h; queueing excluded); wall {m.get('wall_s', 0):.0f} s; budget stop: {m.get('stopped_by_budget', False)}", '',
               '### Step table (backend bmm)', '', table(res['runs'], 'bmm'), '',
               '### Step table (backend loop; overlap comparison without bmm padding, even routing)', '', table(res['runs'], 'loop'), '',
               '### Stage breakdown, ms per step (overlap off, bmm)', '', breakdown_table(res['runs']), '',
               '### Overlap off -> on', '', overlap_lines(res['runs']), '']
    v2 = os.path.join(ROOT, 'results', 'ep', 'OVERLAP_V2.md')
    if os.path.exists(v2):
        md += [open(v2).read()]
    verdict = os.path.join(ROOT, 'results', 'ep', 'VERDICT.md')
    if os.path.exists(verdict):
        md += [open(verdict).read()]
    open(os.path.join(ROOT, 'results', 'ep', 'SUMMARY.md'), 'w').write('\n'.join(md))
    if files:
        figure(files)


if __name__ == '__main__':
    main()
