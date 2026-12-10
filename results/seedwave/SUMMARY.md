# Seed wave summary

Welch 95% CI of arm minus baseline; effect: excludes 0; no effect larger than 0.05: inside [-0.05, +0.05]; else inconclusive.

GPUs seen: NVIDIA H100 80GB HBM3, NVIDIA H200.

| arm | baseline | seeds (arm/base) | mean delta | 95% CI | verdict | two-seed rule (dval s0, s1) |
|---|---|---|---|---|---|---|
| rt-group-g8-m4 | bal-bias | 5/5 | +0.036 | [-0.005, +0.076] | inconclusive | does not pass (+0.096, +0.057) |
| rt-hash | bal-bias | 5/5 | +0.045 | [+0.010, +0.080] | effect | does not pass (+0.070, +0.045) |
| rt-sinkhorn | bal-bias | 2/5 |  |  | not run | does not pass (+0.109, +0.067) |
| shared-rs1 | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.024, -0.089) |
| shared-rs2.5 | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.055, -0.105) |
| df-1 | bal-bias-seq | 5/5 | -0.088 | [-0.125, -0.051] | effect | does not pass (-0.078, -0.129) |
| df-3 | bal-bias-seq | 5/5 | +0.009 | [-0.087, +0.106] | inconclusive | does not pass (-0.065, -0.088) |
| df-alt | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.051, -0.075) |
| gran-256x32 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.091, +0.022) |
| gran-128x64 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.028, +0.067) |

## Outcome notes

- **Stopped at the budget guard.** Credits used 26.18 against the planned 26.00 stop line; billed cost $0.00. 18 of 36 runs completed.
- **Not run (18 runs).** `shared-rs1` and `shared-rs2.5` (Tier A, 6 runs) and all of Tier B (`df-alt`, `gran-256x32`, `gran-128x64`, `rt-sinkhorn`: 12 runs). They are reported as NOT RUN, not as results.
- **Why the budget did not stretch.** Two batches (14 runs, about $5.6 of credit) were cancelled by local tooling errors: a stray process kill and a tool timeout killed the client, which cancelled the running jobs.
- **Seed semantics.** `seed` changes initialisation only. The data window order is fixed for every run (`Windows(..., seed=1234)` in `train.py`, a fixed permutation in `data.py`), so the five seeds share the data order and the interval treats them as independent initialisations.
- **Throughput.** tok/s is not comparable across these runs (bal-bias seed 0 62.8k vs bal-bias-s2 84.5k on the same GPU model). Do not quote throughput from this wave.
- **df-3 interval.** Wide because of one outlier. Final validation loss by seed 0-4: 4.592, 4.597, 4.774, 4.619, 4.697. Seed 2 (4.774) is the outlier against 4.59-4.70 for the other four.
- **Half-width vs pre-registration.** Expected about 0.04. Observed (recomputed from the result files): 0.037 (df-1), 0.041 (group-m4), 0.035 (hash), 0.096 (df-3).
- **Hardware.** All new runs (seeds 2-4) ran on an H100 80GB. The seed-0/1 runs of the granularity arms (not part of any completed comparison) ran on an H200.
