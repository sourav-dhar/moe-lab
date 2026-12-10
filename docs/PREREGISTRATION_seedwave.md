# Pre-registration: seed wave to resolve the inconclusive two-seed results

Written before any run of this wave. The commit that adds this file and the creation time of its pull request are the
evidence of that order. Part of #7.

## Design

Seeds 2, 3 and 4 are added to the arms below, so every arm and baseline has 5 seeds (0 to 4; seeds 0 and 1 already exist).
Each new run trains from scratch on 30M tokens with the same recipe as its seed-0 original. Only `name`, `seed` and `save`
differ (`save=''`: no checkpoint); hash routing also sets `hash_seed` to the seed, as `rt-hash-s1` does.
`tests/unit/test_seedwave_arms.py` loads every pair and asserts this. New names are `<original-name>-s2`, `-s3`, `-s4`.
The seed sets the initialisation; the training-window order is the fixed order used by every run in the repo.

- Tier A (priority 1, 24 runs): baselines `bal-bias` and `bal-bias-seq`; arms `rt-group-g8-m4`, `rt-hash`, `shared-rs1`,
  `shared-rs2.5`, `df-1`, `df-3`.
- Tier B (priority 2, 12 runs): `df-alt`, `gran-256x32`, `gran-128x64`, `rt-sinkhorn`.

Waves: `seedwave-a` (Tier A), `seedwave-b` (Tier B).

## Pre-registered analysis

Primary measure = the Welch two-sample 95% confidence interval of the mean difference in final validation loss (arm minus
baseline), 5 seeds per arm. Verdicts: 'effect' if the interval excludes 0; 'no effect larger than 0.05' if the whole
interval lies inside [-0.05, +0.05]; otherwise 'inconclusive'.

Which baseline: group-m4, hash and Sinkhorn compare with `bal-bias`; shared experts, dense-first and the granularity arms
compare with `bal-bias-seq`. The earlier two-seed pass rule (|dval|>0.09 and both seeds same sign) is reported alongside
and unchanged.

Expectation stated in advance: at sigma ~0.029 the half-width of the interval at 5 seeds is about 0.04, so only effects of
~0.05 or more can be detected and smaller gaps will probably remain inconclusive; observed two-seed gaps may be inflated by
selection.

No other comparisons, no stopping rule other than the budget guard, analysed once when all runs that fit the budget are
done; runs not completed because of the budget guard are reported as not run.

The analysis is implemented in `tools/seedwave_report.py` (tests in `tests/unit/test_seedwave_report.py`).

## Addendum (after the runs, 2026-12-10)

The pre-registered text above is unchanged. Outcome notes for the completed runs (budget-guard stop, runs not run, seed semantics, observed interval widths) are in `results/seedwave/SUMMARY.md` on the results branch `abl/seedwave-results`.
