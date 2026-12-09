# Dispatch backends, capacity factor and recompute: single-GPU benchmark

**Verdict.** (1) loop -> bmm: balanced bmm is 1.4x / 3.5x / 10.2x faster than the per-expert loop at E = 16 / 64 / 256 (ranges do not overlap), and the loop's cost grows with E while bmm and gmm barely move. (2) bmm -> gmm: gmm is 1.28-1.57x faster than bmm wherever it ran (ranges do not overlap), but it hit the 40 s watchdog on the collapsed regime at E = 64 and 256 (empty experts), where bmm itself falls back to the loop (layout `loop`, no padding), so a collapsed router leaves bmm at loop speed and gmm unusable here. (3) Recompute costs +14% to +37% step time and changes peak memory by -21% to +25% (a single layer: only this layer's gathered tokens and activations are rebuilt; the peak also depends on allocator state, so small peak differences and the cells where recompute raised the peak are not a reliable memory effect). (4) Capacity factor: a lower cf is only cheaper when it drops work; 6 of 100 dropless-vs-cf comparisons are within noise (3 repeats each) and the rest differ. Where no token is dropped (63 cells) the change versus dropless ranges from -0.9% to +7.3% (median +2.9%; mostly slower, the extra cap bookkeeping; a few are faster, e.g. a balanced E = 256 loop cell with 0% dropped). Where tokens are dropped (37 cells) 31 are faster: capacity factor is mostly faster only where tokens are dropped. Balanced routing at cf 1.0 already drops a share of assignments (see section 4); at cf >= 2.0 no balanced cell drops. Collapsed E = 64 bmm at cf 1.0 drops 73% and pads 3.75x. Caveat: repeats run back to back inside one container on one card, so the spread is run-to-run on one GPU and understates cross-card variation. 'Balanced' is an untrained, near-uniform router, not a trained one. A layer in isolation: end-to-end step share depends on how much of a model's step the MoE layer is.

Repeat spread, (max - min) / median of the 3 step-time repeats over 150 configurations: median 0.34%, max 4.9%. This is run-to-run variation on one card inside one container, a **lower bound** on real variation (other cards, other days, other containers). For a throughput result the right test is effect size against this repeat spread (here: non-overlapping repeat ranges), not the training pass rule (seeds and a fixed pass fraction), which is for stochastic training outcomes.

GPU: **NVIDIA H100 80GB HBM3**, torch 2.8.0+cu128. One MoE layer, 32 x 1,024 = 32,768 tokens, width 384, top-8, d_expert 128 (matched active width 1,024) for every E, bf16 autocast, forward + backward, 10 timed steps per repeat (median), 3 repeats per configuration. Cells show median [min-max] over the repeats. Two configurations are called *within noise* when the [min, max] ranges of their repeats overlap.

Routing: **balanced** = the router as initialised (near-uniform random, MaxVio is sampling noise, not a trained router); **collapsed** = a fixed selection bias that sends every token to the same 8 low-index experts (complete collapse, MaxVio = E/8 - 1); **even** = forced round-robin (MaxVio = 0).

gmm = `torch._grouped_mm`. In run1 the collapsed regime for E = 64 and 256 (experts with zero rows) hit the 40 s watchdog once per cell (the first, profiled repeat of the dropless configuration); the other gmm configurations of those two cells were then skipped (`unavailable_hang`, no timing), so those cells have 1-3 records instead of 3 and no numbers. The watchdog in run1 also covered model build, warmup and profiling, so a slow profiled repeat cannot be told apart from a true hang; the harness now times only the measured steps and does not skip the rest of a cell (see the verification section). Collapsed skew is **not comparable across E**: the selection bias gap is fixed (-0.02 * log(1 + index)) while the router-score spread depends on E; the MaxVio values below (E/8 - 1 means all tokens on 8 experts) are the comparable measure.

## 1. Backends, dropless, no recompute (step ms)

| routing | E | loop | bmm | gmm | bmm layout (padding x) | gmm vs bmm | bmm vs loop |
|---|---|---|---|---|---|---|---|
| balanced | 16 | 12.1 [11.8-12.1] | 8.6 [8.6-8.6] | 6.5 [6.5-6.5] | bmm (1.02) | gmm faster | bmm faster |
| balanced | 64 | 31.3 [31.3-31.4] | 9.0 [9.0-9.1] | 6.6 [6.6-6.6] | bmm (1.19) | gmm faster | bmm faster |
| balanced | 256 | 106.1 [105.4-106.3] | 10.4 [10.4-10.5] | 7.5 [7.5-7.5] | bmm (1.50) | gmm faster | bmm faster |
| collapsed | 16 | 12.2 [12.1-12.2] | 10.4 [10.4-10.4] | 6.6 [6.6-6.6] | bmm (2.00) | gmm faster | bmm faster |
| collapsed | 64 | 29.0 [28.9-29.0] | 29.0 [28.9-29.0] | unavailable (hang) | loop (1.00) | n/a | within noise |
| collapsed | 256 | 31.1 [30.4-31.3] | 31.4 [31.3-31.5] | unavailable (hang) | loop (1.00) | n/a | within noise |
| even | 16 | 11.8 [11.8-11.9] | 8.5 [8.5-8.6] | 6.5 [6.5-6.5] | bmm (1.00) | gmm faster | bmm faster |
| even | 64 | 30.0 [29.9-30.1] | 8.7 [8.6-8.8] | 6.4 [6.4-6.4] | bmm (1.00) | gmm faster | bmm faster |
| even | 256 | 101.5 [101.3-101.5] | 9.4 [9.4-9.4] | 7.3 [7.3-7.3] | bmm (1.00) | gmm faster | bmm faster |

MaxVio: balanced E=16: 0.01; balanced E=64: 0.16; balanced E=256: 0.49; collapsed E=16: 1.00; collapsed E=64: 7.00; collapsed E=256: 31.00; even E=16: 0.00; even E=64: 0.00; even E=256: 0.00.

## 2. Tokens/s and peak memory (dropless, median)

| routing | E | backend | tok/s | model TFLOP/s (kept rows; recompute forward not counted) | peak GiB |
|---|---|---|---|---|---|
| balanced | 16 | loop | 2.72M | 19.2 | 1.60 |
| balanced | 16 | bmm | 3.80M | 26.9 | 1.61 |
| balanced | 16 | gmm | 5.07M | 35.9 | 1.60 |
| balanced | 64 | loop | 1.05M | 7.4 | 1.65 |
| balanced | 64 | bmm | 3.63M | 25.8 | 1.73 |
| balanced | 64 | gmm | 4.97M | 35.1 | 1.65 |
| balanced | 256 | loop | 0.31M | 2.2 | 1.83 |
| balanced | 256 | bmm | 3.14M | 22.0 | 2.05 |
| balanced | 256 | gmm | 4.37M | 30.9 | 1.83 |
| collapsed | 16 | loop | 2.69M | 19.1 | 1.60 |
| collapsed | 16 | bmm | 3.16M | 22.4 | 2.04 |
| collapsed | 16 | gmm | 4.95M | 35.1 | 1.60 |
| collapsed | 64 | loop | 1.13M | 8.0 | 1.65 |
| collapsed | 64 | bmm | 1.13M | 8.0 | 1.65 |
| collapsed | 256 | loop | 1.05M | 7.4 | 1.83 |
| collapsed | 256 | bmm | 1.04M | 7.4 | 1.83 |
| even | 16 | loop | 2.77M | 19.4 | 1.60 |
| even | 16 | bmm | 3.84M | 27.0 | 1.64 |
| even | 16 | gmm | 5.07M | 35.9 | 1.67 |
| even | 64 | loop | 1.09M | 7.7 | 1.74 |
| even | 64 | bmm | 3.75M | 26.6 | 1.69 |
| even | 64 | gmm | 5.13M | 36.3 | 1.93 |
| even | 256 | loop | 0.32M | 2.3 | 2.04 |
| even | 256 | bmm | 3.48M | 24.7 | 1.97 |
| even | 256 | gmm | 4.47M | 31.6 | 2.25 |

## 3. Share of GPU kernel time (first repeat, balanced and collapsed, dropless)

permute = index / gather / scatter / sort / scan / cat kernels; gemm = matmul kernels; other = everything else (elementwise, reductions, router, casts). Shares are fractions of summed GPU kernel time of 2 profiled steps (not of wall time: launch gaps and CPU time are excluded), classified by kernel name, see `classify_kernel`; the step time of the same configuration is given beside them because shares of a faster step are of a smaller total.

| routing | E | backend | step ms | permute | gemm | other |
|---|---|---|---|---|---|---|
| balanced | 16 | loop | 12.1 | 18% | 11% | 70% |
| balanced | 16 | bmm | 8.6 | 50% | 10% | 40% |
| balanced | 16 | gmm | 6.5 | 31% | 16% | 53% |
| balanced | 64 | loop | 31.3 | 8% | 9% | 83% |
| balanced | 64 | bmm | 9.0 | 47% | 11% | 41% |
| balanced | 64 | gmm | 6.6 | 31% | 16% | 53% |
| balanced | 256 | loop | 106.1 | 3% | 7% | 90% |
| balanced | 256 | bmm | 10.4 | 42% | 15% | 43% |
| balanced | 256 | gmm | 7.5 | 29% | 19% | 52% |
| collapsed | 16 | loop | 12.2 | 18% | 11% | 71% |
| collapsed | 16 | bmm | 10.4 | 40% | 15% | 44% |
| collapsed | 16 | gmm | 6.6 | 30% | 18% | 52% |
| collapsed | 64 | loop | 29.0 | 9% | 8% | 83% |
| collapsed | 64 | bmm | 29.0 | 9% | 8% | 83% |
| collapsed | 256 | loop | 31.1 | 10% | 8% | 81% |
| collapsed | 256 | bmm | 31.4 | 10% | 8% | 81% |

## 4. Capacity factor (step ms; dropped share; padded-bmm padding factor)

| routing | E | backend | dropless | cf 2.0 | cf 1.5 | cf 1.25 | cf 1.0 |
|---|---|---|---|---|---|---|---|
| balanced | 16 | loop | 12.1; drop 0.0% | 12.4 ↑; drop 0.0% | 12.4 ↑; drop 0.0% | 12.4 ↑; drop 0.0% | 12.3 ↑; drop 0.2% |
| balanced | 16 | bmm | 8.6; drop 0.0% pad 1.02 | 8.9 ↑; drop 0.0% pad 1.02 | 8.9 ↑; drop 0.0% pad 1.02 | 8.9 ↑; drop 0.0% pad 1.02 | 8.9 ↑; drop 0.2% pad 1.00 |
| balanced | 16 | gmm | 6.5; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.2% |
| balanced | 64 | loop | 31.3; drop 0.0% | 31.7 ↑; drop 0.0% | 31.6 ↑; drop 0.0% | 31.7 ↑; drop 0.0% | 31.0 ↓; drop 2.5% |
| balanced | 64 | bmm | 9.0; drop 0.0% pad 1.19 | 9.3 ↑; drop 0.0% pad 1.19 | 9.4 ↑; drop 0.0% pad 1.19 | 9.3 ↑; drop 0.0% pad 1.19 | 8.8 ↓; drop 2.5% pad 1.03 |
| balanced | 64 | gmm | 6.6; drop 0.0% | 6.9 ↑; drop 0.0% | 6.8 ↑; drop 0.0% | 6.8 ↑; drop 0.0% | 6.8 ↑; drop 2.5% |
| balanced | 256 | loop | 106.1; drop 0.0% | 105.2 ≈; drop 0.0% | 105.2 ↓; drop 0.0% | 106.0 ≈; drop 0.4% | 100.5 ↓; drop 6.0% |
| balanced | 256 | bmm | 10.4; drop 0.0% pad 1.50 | 10.7 ↑; drop 0.0% pad 1.50 | 10.7 ↑; drop 0.0% pad 1.50 | 10.3 ↓; drop 0.4% pad 1.25 | 9.5 ↓; drop 6.0% pad 1.06 |
| balanced | 256 | gmm | 7.5; drop 0.0% | 7.8 ↑; drop 0.0% | 7.8 ↑; drop 0.0% | 7.8 ↑; drop 0.4% | 7.5 ≈; drop 6.0% |
| collapsed | 16 | loop | 12.2; drop 0.0% | 12.5 ↑; drop 0.0% | 11.5 ↓; drop 11.8% | 10.7 ↓; drop 20.9% | 9.9 ↓; drop 31.5% |
| collapsed | 16 | bmm | 10.4; drop 0.0% pad 2.00 | 10.6 ↑; drop 0.0% pad 2.00 | 9.2 ↓; drop 11.8% pad 1.70 | 8.3 ↓; drop 20.9% pad 1.58 | 7.4 ↓; drop 31.5% pad 1.46 |
| collapsed | 16 | gmm | 6.6; drop 0.0% | 6.9 ↑; drop 0.0% | 6.3 ↓; drop 11.8% | 5.9 ↓; drop 20.9% | 5.4 ↓; drop 31.5% |
| collapsed | 64 | loop | 29.0; drop 0.0% | 20.0 ↓; drop 56.2% | 19.9 ↓; drop 64.2% | 20.5 ↓; drop 68.6% | 20.1 ↓; drop 73.4% |
| collapsed | 64 | bmm | 29.0; drop 0.0% pad 1.00 | 8.0 ↓; drop 56.2% pad 4.56 | 6.8 ↓; drop 64.2% pad 4.19 | 6.1 ↓; drop 68.6% pad 3.98 | 5.4 ↓; drop 73.4% pad 3.75 |
| collapsed | 256 | loop | 31.1; drop 0.0% | 24.3 ↓; drop 84.5% | 24.4 ↓; drop 87.6% | 24.0 ↓; drop 89.2% | 24.4 ↓; drop 91.0% |
| collapsed | 256 | bmm | 31.4; drop 0.0% pad 1.00 | 24.4 ↓; drop 84.5% pad 1.00 | 24.3 ↓; drop 87.6% pad 1.00 | 24.1 ↓; drop 89.2% pad 1.00 | 24.1 ↓; drop 91.0% pad 1.00 |
| even | 16 | loop | 11.8; drop 0.0% | 12.0 ↑; drop 0.0% | 12.1 ↑; drop 0.0% | 12.0 ↑; drop 0.0% | 12.0 ↑; drop 0.0% |
| even | 16 | bmm | 8.5; drop 0.0% pad 1.00 | 8.8 ↑; drop 0.0% pad 1.00 | 8.8 ↑; drop 0.0% pad 1.00 | 8.7 ↑; drop 0.0% pad 1.00 | 8.7 ↑; drop 0.0% pad 1.00 |
| even | 16 | gmm | 6.5; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.0% | 6.7 ↑; drop 0.0% |
| even | 64 | loop | 30.0; drop 0.0% | 30.3 ↑; drop 0.0% | 30.2 ↑; drop 0.0% | 30.2 ≈; drop 0.0% | 32.2 ↑; drop 0.0% |
| even | 64 | bmm | 8.7; drop 0.0% pad 1.00 | 8.8 ↑; drop 0.0% pad 1.00 | 8.9 ↑; drop 0.0% pad 1.00 | 9.0 ↑; drop 0.0% pad 1.00 | 8.7 ≈; drop 0.0% pad 1.00 |
| even | 64 | gmm | 6.4; drop 0.0% | 6.6 ↑; drop 0.0% | 6.6 ↑; drop 0.0% | 6.6 ↑; drop 0.0% | 6.6 ↑; drop 0.0% |
| even | 256 | loop | 101.5; drop 0.0% | 101.5 ≈; drop 0.0% | 101.6 ↑; drop 0.0% | 101.7 ↑; drop 0.0% | 101.9 ↑; drop 0.0% |
| even | 256 | bmm | 9.4; drop 0.0% pad 1.00 | 9.6 ↑; drop 0.0% pad 1.00 | 9.6 ↑; drop 0.0% pad 1.00 | 9.6 ↑; drop 0.0% pad 1.00 | 9.6 ↑; drop 0.0% pad 1.00 |
| even | 256 | gmm | 7.3; drop 0.0% | 7.6 ↑; drop 0.0% | 7.7 ↑; drop 0.0% | 7.7 ↑; drop 0.0% | 7.7 ↑; drop 0.0% |

≈ within noise of dropless, ↓ faster, ↑ slower (ranges of 3 repeats). Dropping tokens makes a step cheaper only because it does less work: it is not a free speed-up (the dropped share is the cost).

## 5. Recompute on vs off (dropless)

| routing | E | backend | step ms off | on | Δ step | peak GiB off | on | Δ peak | step verdict |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 16 | loop | 12.1 [11.8-12.1] | 13.8 [13.7-13.8] | +14% | 1.60 | 1.39 | -13% | on slower |
| balanced | 16 | bmm | 8.6 [8.6-8.6] | 11.0 [11.0-11.1] | +28% | 1.61 | 1.40 | -13% | on slower |
| balanced | 16 | gmm | 6.5 [6.5-6.5] | 7.4 [7.4-7.4] | +14% | 1.60 | 1.39 | -13% | on slower |
| balanced | 64 | loop | 31.3 [31.3-31.4] | 40.1 [39.9-41.1] | +28% | 1.65 | 1.44 | -13% | on slower |
| balanced | 64 | bmm | 9.0 [9.0-9.1] | 11.6 [11.6-11.6] | +29% | 1.73 | 1.56 | -10% | on slower |
| balanced | 64 | gmm | 6.6 [6.6-6.6] | 7.6 [7.6-7.6] | +16% | 1.65 | 1.44 | -13% | on slower |
| balanced | 256 | loop | 106.1 [105.4-106.3] | 140.4 [139.6-141.4] | +32% | 1.83 | 1.62 | -11% | on slower |
| balanced | 256 | bmm | 10.4 [10.4-10.5] | 13.7 [13.6-13.7] | +31% | 2.05 | 1.93 | -6% | on slower |
| balanced | 256 | gmm | 7.5 [7.5-7.5] | 9.0 [8.9-9.0] | +19% | 1.83 | 1.62 | -11% | on slower |
| collapsed | 16 | loop | 12.2 [12.1-12.2] | 13.9 [13.9-14.0] | +14% | 1.60 | 1.39 | -13% | on slower |
| collapsed | 16 | bmm | 10.4 [10.4-10.4] | 13.4 [13.4-13.4] | +29% | 2.04 | 2.02 | -1% | on slower |
| collapsed | 16 | gmm | 6.6 [6.6-6.6] | 7.5 [7.5-7.5] | +14% | 1.60 | 1.39 | -13% | on slower |
| collapsed | 64 | loop | 29.0 [28.9-29.0] | 36.1 [36.0-36.1] | +24% | 1.65 | 1.44 | -13% | on slower |
| collapsed | 64 | bmm | 29.0 [28.9-29.0] | 36.1 [36.0-36.3] | +24% | 1.65 | 1.44 | -13% | on slower |
| collapsed | 256 | loop | 31.1 [30.4-31.3] | 38.9 [38.8-39.5] | +25% | 1.83 | 1.62 | -11% | on slower |
| collapsed | 256 | bmm | 31.4 [31.3-31.5] | 39.0 [39.0-39.1] | +24% | 1.83 | 1.62 | -11% | on slower |
| even | 16 | loop | 11.8 [11.8-11.9] | 13.6 [13.5-13.8] | +15% | 1.60 | 1.40 | -13% | on slower |
| even | 16 | bmm | 8.5 [8.5-8.6] | 10.9 [10.9-10.9] | +28% | 1.64 | 1.45 | -12% | on slower |
| even | 16 | gmm | 6.5 [6.5-6.5] | 7.4 [7.4-7.4] | +14% | 1.67 | 1.45 | -13% | on slower |
| even | 64 | loop | 30.0 [29.9-30.1] | 41.0 [40.5-41.9] | +37% | 1.74 | 1.47 | -15% | on slower |
| even | 64 | bmm | 8.7 [8.6-8.8] | 10.9 [10.9-10.9] | +25% | 1.69 | 1.62 | -4% | on slower |
| even | 64 | gmm | 6.4 [6.4-6.4] | 7.4 [7.4-7.4] | +16% | 1.93 | 1.75 | -9% | on slower |
| even | 256 | loop | 101.5 [101.3-101.5] | 134.4 [132.3-135.2] | +32% | 2.04 | 1.62 | -21% | on slower |
| even | 256 | bmm | 9.4 [9.4-9.4] | 12.3 [12.3-12.3] | +30% | 1.97 | 2.47 | +25% | on slower |
| even | 256 | gmm | 7.3 [7.3-7.3] | 9.2 [9.0-9.3] | +25% | 2.25 | 2.61 | +16% | on slower |

## 6. Did the gmm rows run grouped-mm?
 run1 predates the `effective` field: its gmm rows carry no record of the path taken ({'unrecorded': 42} over 42 gmm cells). The harness now records the path that ran in every row and writes a row that fell back to the loop as `gmm_fallback`, never as gmm.  Verification run (`results/dispatch/verify_gmm.json`, NVIDIA H100 80GB HBM3, torch 2.8.0+cu128): E = 64 balanced gmm, 3 repeats, effective path ['gmm'], step ms 6.53 [6.53-6.56] against run1 6.60 [6.58-6.60]; gmm-vs-loop output max relative error 8.57e-09 (grouped-mm ran: True).  Verdict: the E = 64 balanced gmm numbers of run1 are real grouped-mm (same path, matching output, step time within 5% of run1).  Collapsed E = 64 gmm, dropless, one repeat in a subprocess under a 60 s limit (no profiler, so a timeout here is not a profiling artifact): timeout_60s.


Cells with no gmm timing (hang or skipped after hang, see top): E=64 collapsed, E=256 collapsed.
