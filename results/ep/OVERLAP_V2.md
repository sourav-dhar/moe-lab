## Overlap re-measurement (v2), GPU model reported by the node: NVIDIA H200

Same harness (`tools/ep_bench.py`), balanced (forced-even) routing, `bmm` backend, bf16, 20 measured steps per run, 5 warm-up steps (plus one discarded warm-up config), 3 repeats with off/on interleaved. v1 = the earlier single-repeat numbers in `bench_h100x8.json` (side-stream waits through a global event queue, 4 host syncs per micro-batch); v2 = after the review fixes (rank-uniform split, one event per all-to-all, 2 host syncs per micro-batch).

| shape | EP | version | off ms (each repeat) | on ms (each repeat) | median on / median off |
|---|---|---|---|---|---|
| tier0 | 4 | v1 (event queue, 1 repeat) | 111.6 | 119.1 | 1.07 |
| tier0 | 4 | v2 (this fix, 3 repeats) | 73.0, 73.5, 72.3 | 90.7, 97.1, 90.1 | 1.24 |
| tier0 | 8 | v1 (event queue, 1 repeat) | 87.8 | 134.8 | 1.54 |
| tier0 | 8 | v2 (this fix, 3 repeats) | 72.1, 72.2, 72.5 | 92.7, 90.5, 90.7 | 1.26 |
| large | 4 | v1 (event queue, 1 repeat) | 72.6 | 89.8 | 1.24 |
| large | 4 | v2 (this fix, 3 repeats) | 67.2, 66.5, 66.8 | 77.1, 77.2, 78.1 | 1.16 |
| large | 8 | v1 (event queue, 1 repeat) | 71.8 | 100.3 | 1.40 |
| large | 8 | v2 (this fix, 3 repeats) | 62.5, 62.2, 62.6 | 72.1, 72.5, 72.1 | 1.15 |

Step-time components (v2, mean over the repeats, ms). forward + backward + grad sync + optimizer are consecutive CUDA events, so they must sum to the measured step: the largest relative difference over all runs in the file is 4.9e-09.

| shape | EP | overlap | forward | backward | grad sync | optimizer | sum | measured step | permute | expert |
|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 4 | off | 39.9 | 30.3 | 2.2 | 0.5 | 72.9 | 72.9 | 8.4 | 7.0 |
| tier0 | 4 | on | 55.1 | 34.7 | 2.4 | 0.5 | 92.6 | 92.6 | 15.1 | 9.5 |
| tier0 | 8 | off | 40.0 | 30.7 | 1.2 | 0.4 | 72.3 | 72.3 | 8.3 | 6.9 |
| tier0 | 8 | on | 54.6 | 35.1 | 1.2 | 0.4 | 91.3 | 91.3 | 16.1 | 9.5 |
| large | 4 | off | 30.5 | 27.2 | 6.5 | 2.6 | 66.8 | 66.8 | 5.1 | 6.9 |
| large | 4 | on | 36.8 | 31.5 | 6.6 | 2.6 | 77.4 | 77.4 | 9.6 | 8.9 |
| large | 8 | off | 30.6 | 27.2 | 2.9 | 1.7 | 62.4 | 62.4 | 5.1 | 6.7 |
| large | 8 | on | 36.7 | 31.0 | 2.9 | 1.7 | 72.3 | 72.3 | 9.8 | 8.6 |
