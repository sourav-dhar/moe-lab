#!/usr/bin/env python3
"""Plan and cost guard for a wave (or a single run name).

    estimate.py <wave|run> [--max-usd N] [--profile full]

Prints the runs and the estimated cost.  Exit 1 and 'REFUSED' if any run already has a result in the results
directory (MOELAB_RESULTS, default results/): store.cached would return the old result under a reused name.
Exit 1 and 'REFUSED' if the estimate is above --max-usd (default 25).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _lib  # noqa: E402


def main(argv):
    if not argv or argv[0].startswith('-'):
        print(__doc__)
        return 2
    target = argv[0]
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d  # noqa: E731
    profile, cap = opt('--profile', 'full'), float(opt('--max-usd', 25))
    ws = _lib.waves()
    if target in ws:
        names, kind = ws[target], 'wave'
    elif target in _lib.all_runs():
        names, kind = [target], 'run'
    else:
        print(f'REFUSED: unknown wave or run {target!r}; see list-studies.py')
        return 1
    usd, tokens, unknown = _lib.estimate(names, profile)
    print(f'{kind} {target}: {len(names)} run(s), {tokens:,} tokens, estimated ${usd:.2f} (cap ${cap:.2f})')
    print('runs: ' + ', '.join(names))
    if unknown:
        print('not estimated (no config): ' + ', '.join(unknown))
    rdir = _lib.results_dir(profile)
    clash = [n for n in names if (rdir / f'run_{n}.json').exists()]
    if clash:
        print(f"REFUSED: name collision, result already exists in {rdir.name}/: {', '.join(clash)}. Reusing a run name "
              'returns the old result. Replicate into an empty results directory (MOELAB_RESULTS=<dir>) or pick new names.')
        return 1
    if usd > cap:
        print('REFUSED: estimate above --max-usd')
        return 1
    print('cost guard ok')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
