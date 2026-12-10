"""Seed-to-seed noise from the committed runs, and how many seeds a comparison would need.

    python tools/seed_noise.py            print the table

Used by tools/export_phase2.py (docs/phase2.json 'noise').  Nothing is typed in: every pair is a result file
results/full/run_<name>.json and its seed-1 twin run_<name>-s1.json, same recipe and horizon, different seed.

  per-run SD     sqrt(mean(d^2 / 2)) over the pairs, d = val(seed 1) - val(seed 0).  A crude estimate from few pairs:
                 its own relative standard error is about 1 / sqrt(2 n).
  seeds needed   n per arm = 2 * (2.8 * sigma / delta)^2, the two-sample rule for 80% power at a two-sided 5% level
                 (2.8 = 1.96 + 0.84).  Assumes independent runs with equal SD sigma, normal noise, and delta equal to the
                 observed mean difference (itself noisy: an estimate, not a guarantee).
  rule power     chance that both per-seed differences pass the repo's rule (|d| > 0.09, same sign) for a true gap
                 delta, if each per-seed difference is normal with SD sigma * sqrt(2).
"""
import glob
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Z = 2.8
THRESH = 0.09
USD_PER_RUN = 0.4


def pooled_sd(diffs):
    """sqrt(mean(d^2 / 2)): the per-run SD implied by seed-pair differences."""
    return math.sqrt(sum(d * d / 2 for d in diffs) / len(diffs))


def seeds_needed(sigma, delta, z=Z):
    """Estimated runs per arm to resolve a true gap `delta` (80% power, 5% two-sided)."""
    return 2 * (z * sigma / abs(delta)) ** 2


def _phi(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def rule_power(sigma, delta, thresh=THRESH):
    """P(both seeds pass the rule in the right direction) = P(d > thresh)^2 with d ~ N(delta, 2 sigma^2)."""
    p = 1 - _phi((thresh - abs(delta)) / (sigma * math.sqrt(2)))
    return p * p


def pairs(results_dir=None):
    d = Path(results_dir) if results_dir else ROOT / 'results' / 'full'
    runs = {os.path.basename(p)[4:-5]: json.loads(Path(p).read_text()) for p in glob.glob(str(d / 'run_*.json'))}
    out = []
    for n in sorted(runs):
        if n.endswith('-s1') or n + '-s1' not in runs:
            continue
        a, b = runs[n], runs[n + '-s1']
        tok = a['steps'] * a['tokens_per_step']
        assert tok == b['steps'] * b['tokens_per_step'], n          # same horizon
        out.append(dict(name=n, val=[round(a['final_val'], 6), round(b['final_val'], 6)], d=round(b['final_val'] - a['final_val'], 6),
                        tokens_m=round(tok / 1e6, 2)))
    return out


def summary(ps):
    def blk(rows):
        ds = [r['d'] for r in rows]
        return dict(n=len(rows), sd=round(pooled_sd(ds), 6), rel_se=round(1 / math.sqrt(2 * len(rows)), 4), mean_abs_d=round(sum(abs(x) for x in ds) / len(ds), 6),
                    max_abs_d=round(max(abs(x) for x in ds), 6), over_thresh=sum(abs(x) > THRESH for x in ds))
    main = [r for r in ps if r['tokens_m'] < 40]
    other = [r for r in ps if r['tokens_m'] >= 40]
    return dict(all=blk(ps), horizon30m=blk(main), horizon50m=blk(other), pairs_30m=[r['name'] for r in main], pairs_50m=[r['name'] for r in other])


if __name__ == '__main__':
    ps = pairs()
    s = summary(ps)
    for r in ps:
        print(f"{r['name']:24s} {r['val'][0]:.4f} {r['val'][1]:.4f} d={r['d']:+.4f} ({r['tokens_m']}M)")
    print(json.dumps({k: v for k, v in s.items() if not k.startswith('pairs')}, indent=1))
