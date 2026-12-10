"""SUMMARY.md for the deletion-tuning v2 results:  python tools/deletion_v2_report.py results/deletion/v2 > SUMMARY.md

Pass rule (the repo's): a loss difference counts only if |delta| > 0.09 and both seeds agree in sign; with one seed the
verdict is 'inconclusive (one seed)'.  Deltas are against the base model on the same windows."""
import json
import re
import sys
from pathlib import Path

THRESH = 0.09


def load(d):
    return {p.stem: json.loads(p.read_text()) for p in sorted(Path(d).glob('*.json'))}


def family(name):
    return re.sub(r'_s\d+$', '', name)


def verdict(deltas):
    if len(deltas) < 2:
        return 'inconclusive (one seed)'
    if all(abs(x) > THRESH for x in deltas) and (all(x < 0 for x in deltas) or all(x > 0 for x in deltas)):
        return 'effect: ' + ('improves' if deltas[0] < 0 else 'worsens')
    return 'inconclusive'


def table(res):
    base = res['base']
    fams = {}
    for n, r in res.items():
        if n != 'base' and 'target' in r:
            fams.setdefault(family(n), []).append(r)
    rows = ['| arm | seeds | removed | d target | d off-domain | verdict (target) |', '|---|---|---|---|---|---|']
    for f, rs in fams.items():
        dt = [r['target'] - base['target'] for r in rs]
        do = [r['off'] - base['off'] for r in rs]
        rem = rs[0].get('removed_fraction')
        fmt = lambda xs: ' / '.join(f'{x:+.4f}' for x in xs)       # noqa: E731
        rows.append(f"| {f} | {len(rs)} | {'-' if rem is None else format(rem, '.4%')} | {fmt(dt)} | {fmt(do)} | {verdict(dt)} |")
    return rows


def dynamics(res):
    rows = ['| arm | step | alpha | flips 1->0 | flips 0->1 | mean abs dlogit | share |alpha G|<5 | deleted | eff. grad scale |',
            '|---|---|---|---|---|---|---|---|---|']
    for n, r in res.items():
        for h in r.get('hist', []):
            if 'dynamics' in h:
                d = h['dynamics']
                rows.append(f"| {n} | {h['step']} | {d['alpha']:.0f} | {d['flips_1to0']} | {d['flips_0to1']} | "
                            f"{d['mean_abs_dlogit']:.2e} | {d['share_trainable']:.3f} | {d['deleted_fraction']:.5f} | "
                            f"{d['eff_grad_scale']:.3g} |")
    return rows


def main(d):
    res = load(d)
    base = res['base']
    out = [f"# Deletion tuning v2 - {base.get('gpu', '?')}", '',
           f"Base: target (WikiText-103 held-out) {base['target']:.4f}, off-domain (FineWeb-Edu val) {base['off']:.4f}.", '',
           '## Arms (delta vs base; negative = better)', '', *table(res), '', '## Mask dynamics (deletion-tuning arms)', '',
           *dynamics(res), '']
    j = {n: r['jaccard_routed_vs_blind_oneshot'] for n, r in res.items() if 'jaccard_routed_vs_blind_oneshot' in r}
    if j:
        out += ['## Jaccard of deleted sets, routed vs router-blind Wanda masks', ''] + [f'- {n}: {v:.4f}' for n, v in j.items()] + ['']
    skipped = [n for n, r in res.items() if 'skipped' in r]
    if skipped:
        out += ['## Not run (budget)', ''] + [f'- {n}' for n in skipped]
    print('\n'.join(out))


if __name__ == '__main__':
    main(sys.argv[1])
