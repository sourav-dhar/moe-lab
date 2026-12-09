"""results/ep/overlap_v2_h100x8.json (+ the v1 numbers in bench_h100x8.json) -> results/ep/OVERLAP_V2.md and
figures/ep_overlap_v2.png.  Every number comes from the JSON files."""
import json
import os
import statistics as S

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda n: json.load(open(os.path.join(ROOT, 'results', 'ep', n)))  # noqa: E731
STAGES = ('forward', 'backward', 'grad_sync', 'optimizer')


def pick(d, sh, e, ov):
    return [r for r in d['runs'] if (r['shape'], r['ep'], r['overlap'], r['routing'], r['backend']) == (sh, e, ov, 'even', 'bmm')]


def main():
    v1, v2 = J('bench_h100x8.json'), J('overlap_v2_h100x8.json')
    rows = ['| shape | EP | version | off ms (each repeat) | on ms (each repeat) | median on / median off |', '|---|---|---|---|---|---|']
    ratios, comp = {}, ['| shape | EP | overlap | forward | backward | grad sync | optimizer | sum | measured step | permute | expert |',
                        '|---|---|---|---|---|---|---|---|---|---|---|']
    for sh in ('tier0', 'large'):
        for e in (4, 8):
            for lab, d in (('v1 (event queue, 1 repeat)', v1), ('v2 (this fix, 3 repeats)', v2)):
                off = [r['step_ms'] for r in pick(d, sh, e, False)]
                on = [r['step_ms'] for r in pick(d, sh, e, True)]
                ratio = S.median(on) / S.median(off)
                ratios[(sh, e, lab[:2])] = ratio
                rows.append(f"| {sh} | {e} | {lab} | {', '.join(f'{x:.1f}' for x in off)} | {', '.join(f'{x:.1f}' for x in on)} | {ratio:.2f} |")
            for ov in (False, True):
                rs = pick(v2, sh, e, ov)
                m = {k: S.mean(r['breakdown_ms'][k] for r in rs) for k in STAGES + ('permute', 'expert')}
                tot = S.mean(r['step_ms'] for r in rs)
                comp.append(f"| {sh} | {e} | {'on' if ov else 'off'} | " + ' | '.join(f'{m[k]:.1f}' for k in STAGES) +
                            f" | {sum(m[k] for k in STAGES):.1f} | {tot:.1f} | {m['permute']:.1f} | {m['expert']:.1f} |")
    gpu = v2['meta']['device']
    out = [f'## Overlap re-measurement (v2), GPU model reported by the node: {gpu}', '',
           'Same harness (`tools/ep_bench.py`), balanced (forced-even) routing, `bmm` backend, bf16, 20 measured steps per run, 5 warm-up '
           'steps (plus one discarded warm-up config), 3 repeats with off/on interleaved. v1 = the earlier single-repeat numbers in '
           '`bench_h100x8.json` (side-stream waits through a global event queue, 4 host syncs per micro-batch); v2 = after the review '
           'fixes (rank-uniform split, one event per all-to-all, 2 host syncs per micro-batch).', '', *rows, '',
           'Step-time components (v2, mean over the repeats, ms). forward + backward + grad sync + optimizer are consecutive CUDA events, '
           'so they must sum to the measured step: the largest relative difference over all runs in the file is '
           f"{max(abs(sum(r['breakdown_ms'][k] for k in STAGES) - r['step_ms']) / r['step_ms'] for r in v2['runs']):.1e}.", '', *comp, '']
    open(os.path.join(ROOT, 'results', 'ep', 'OVERLAP_V2.md'), 'w').write('\n'.join(out))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cfg = [(sh, e) for sh in ('tier0', 'large') for e in (4, 8)]
    for i, (sh, e) in enumerate(cfg):
        for j, (lab, c) in enumerate((('v1', '#bbbbbb'), ('v2', '#3b6ea8'))):
            ax.bar(i + (j - .5) * .38, ratios[(sh, e, lab)], .36, color=c, label=lab if i == 0 else None)
    ax.axhline(1, color='k', lw=.8)
    ax.set_xticks(range(4), [f'{s} EP={e}' for s, e in cfg])
    ax.set_ylabel('step time, overlap on / off')
    ax.set_title('Overlap vs no overlap (below 1 = overlap helps)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, 'figures', 'ep_overlap_v2.png'), dpi=140)


if __name__ == '__main__':
    main()
