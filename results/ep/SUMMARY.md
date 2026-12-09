# Measured expert parallelism (results/ep)

Every number below comes from the JSON files in this directory (`tools/ep_bench.py`, run by `tools/modal_ep.py`). Stage times are CUDA events; a2a times include waiting for slower ranks; with overlap on, a2a is not separable and is shown as "-".

**Hardware: Modal was asked for H100 cards; all runs below except `smoke_bmm_h100x2.json` (NVIDIA H100 80GB HBM3) report NVIDIA H200 (file names say h100). Absolute numbers are H200 numbers.** No trained checkpoint is used anywhere in this benchmark and none was substituted: layers are freshly initialised (seed 0) and tokens are random ids; "natural" routing is the router as initialised, "even" and "collapsed" force the routing.
Costs use the 3.95 USD/h H100 rate of the price table for every card; the H200 rate currently published by Modal is 4.99 USD/h, so H200 costs are about 26% higher than printed.

## bench_h100x4.json: 4 x NVIDIA H200, torch 2.8.0+cu128

GPU correctness (EP == single-GPU reference): PASS; GPU-time cost $1.36 (container time x 4 GPUs x $3.95/h; queueing excluded); wall 292 s; budget stop: False

### Step table (backend bmm)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | 4 | natural | off | 64.2 | 127626 | - | 14.1 | 1.00 | 2.30 | - |
| tier0 | 1 | 4 | even | off | 57.0 | 143689 | - | 11.3 | 1.00 | 1.00 | - |
| tier0 | 1 | 4 | collapsed | off | 497.7 | 16461 | - | 16.1 | 1.00 | 5.59 | - |
| tier0 | 2 | 2 | natural | off | 79.2 | 103444 | 9% | 13.0 | 1.02 | 2.31 | 1.01 |
| tier0 | 2 | 2 | natural | on | 105.0 | 78018 | - | 14.0 | 1.02 | 2.31 | 1.01 |
| tier0 | 2 | 2 | even | off | 75.1 | 109115 | 8% | 11.3 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 2 | even | on | 99.7 | 82168 | - | 11.7 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 2 | collapsed | off | 105.3 | 77825 | 30% | 18.6 | 2.00 | 5.59 | 1.00 |
| tier0 | 2 | 2 | collapsed | on | 122.8 | 66695 | - | 19.2 | 2.00 | 5.59 | 1.00 |
| tier0 | 4 | 1 | natural | off | 81.0 | 101191 | 12% | 12.7 | 1.02 | 2.31 | 1.00 |
| tier0 | 4 | 1 | natural | on | 116.3 | 70437 | - | 13.1 | 1.02 | 2.30 | 1.00 |
| tier0 | 4 | 1 | even | off | 81.9 | 99994 | 14% | 11.4 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 1 | even | on | 105.2 | 77856 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 1 | collapsed | off | 130.5 | 62792 | 51% | 18.0 | 4.00 | 5.58 | 1.00 |
| tier0 | 4 | 1 | collapsed | on | 148.1 | 55298 | - | 18.4 | 4.00 | 5.59 | 1.00 |
| large | 1 | 4 | natural | off | 202.8 | 20197 | - | 26.6 | 1.00 | 3.40 | - |
| large | 1 | 4 | even | off | 75.6 | 54207 | - | 23.2 | 1.00 | 1.00 | - |
| large | 1 | 4 | collapsed | off | 449.7 | 9109 | - | 26.2 | 1.00 | 6.30 | - |
| large | 2 | 2 | natural | off | 86.4 | 47434 | 8% | 23.1 | 1.01 | 3.36 | 1.02 |
| large | 2 | 2 | natural | on | 135.8 | 30152 | - | 23.8 | 1.01 | 3.40 | 1.02 |
| large | 2 | 2 | even | off | 73.8 | 55465 | 7% | 18.5 | 1.00 | 1.00 | 1.00 |
| large | 2 | 2 | even | on | 88.4 | 46325 | - | 20.8 | 1.00 | 1.00 | 1.00 |
| large | 2 | 2 | collapsed | off | 117.0 | 34999 | 31% | 25.5 | 2.00 | 6.28 | 1.00 |
| large | 2 | 2 | collapsed | on | 135.1 | 30321 | - | 27.4 | 2.00 | 6.28 | 1.00 |
| large | 4 | 1 | natural | off | 76.6 | 53464 | 13% | 21.3 | 1.06 | 3.42 | 0.99 |
| large | 4 | 1 | natural | on | 106.4 | 38505 | - | 22.2 | 1.05 | 3.38 | 0.99 |
| large | 4 | 1 | even | off | 68.1 | 60171 | 10% | 18.9 | 1.00 | 1.00 | 1.00 |
| large | 4 | 1 | even | on | 82.5 | 49621 | - | 20.0 | 1.00 | 1.00 | 1.00 |
| large | 4 | 1 | collapsed | off | 130.9 | 31299 | 54% | 20.4 | 4.00 | 6.30 | 1.00 |
| large | 4 | 1 | collapsed | on | 142.8 | 28679 | - | 21.4 | 4.00 | 6.26 | 1.00 |

### Step table (backend loop; overlap comparison without bmm padding, even routing)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 2 | 2 | even | off | 158.0 | 51860 | 9% | 12.2 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 2 | even | on | 300.9 | 27228 | - | 12.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 1 | even | off | 124.0 | 66086 | 15% | 10.6 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 1 | even | on | 206.3 | 39715 | - | 10.7 | 1.00 | 1.00 | 1.00 |
| large | 2 | 2 | even | off | 118.0 | 34711 | 5% | 13.6 | 1.00 | 1.00 | 1.00 |
| large | 2 | 2 | even | on | 209.3 | 19573 | - | 15.9 | 1.00 | 1.00 | 1.00 |
| large | 4 | 1 | even | off | 84.3 | 48587 | 9% | 12.3 | 1.00 | 1.00 | 1.00 |
| large | 4 | 1 | even | on | 132.1 | 31003 | - | 13.4 | 1.00 | 1.00 | 1.00 |

### Stage breakdown, ms per step (overlap off, bmm)

| shape | EP | routing | step | forward | backward | grad sync | optimizer | router | permute | a2a fwd | expert | combine | a2a bwd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | natural | 64.2 | 29.2 | 29.5 | 4.2 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | even | 57.0 | 27.0 | 24.8 | 3.9 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | collapsed | 497.7 | 107.0 | 307.4 | 81.9 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 2 | natural | 79.2 | 43.1 | 32.7 | 2.5 | 0.8 | 1.2 | 10.4 | 3.7 | 9.1 | 3.8 | 3.2 |
| tier0 | 2 | even | 75.1 | 41.8 | 29.3 | 3.1 | 0.8 | 1.7 | 10.5 | 3.4 | 7.5 | 3.8 | 2.7 |
| tier0 | 2 | collapsed | 105.3 | 53.1 | 47.8 | 3.4 | 0.9 | 1.2 | 8.3 | 14.6 | 10.2 | 3.8 | 16.9 |
| tier0 | 4 | natural | 81.0 | 46.4 | 32.7 | 1.3 | 0.5 | 1.2 | 12.9 | 5.2 | 8.4 | 3.8 | 4.4 |
| tier0 | 4 | even | 81.9 | 49.9 | 30.2 | 1.3 | 0.5 | 1.7 | 13.3 | 7.8 | 8.4 | 3.8 | 3.7 |
| tier0 | 4 | collapsed | 130.5 | 69.3 | 59.3 | 1.3 | 0.5 | 1.2 | 8.2 | 33.1 | 7.8 | 3.8 | 33.3 |
| large | 1 | natural | 202.8 | 43.9 | 55.5 | 95.4 | 8.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | even | 75.6 | 22.4 | 24.6 | 20.6 | 8.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | collapsed | 449.7 | 130.4 | 252.6 | 58.2 | 8.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 2 | natural | 86.4 | 36.3 | 35.0 | 10.7 | 4.4 | 0.6 | 6.8 | 3.4 | 11.2 | 3.3 | 3.2 |
| large | 2 | even | 73.8 | 31.9 | 27.0 | 10.5 | 4.4 | 0.9 | 6.7 | 2.7 | 7.5 | 3.3 | 2.3 |
| large | 2 | collapsed | 117.0 | 48.2 | 53.1 | 11.0 | 4.7 | 0.7 | 5.5 | 15.7 | 11.9 | 3.2 | 20.6 |
| large | 4 | natural | 76.6 | 37.1 | 33.1 | 3.8 | 2.6 | 0.6 | 8.1 | 4.7 | 9.4 | 3.3 | 5.0 |
| large | 4 | even | 68.1 | 34.5 | 27.2 | 3.8 | 2.6 | 0.9 | 8.1 | 3.9 | 7.3 | 3.3 | 3.1 |
| large | 4 | collapsed | 130.9 | 61.7 | 62.6 | 3.8 | 2.7 | 0.7 | 5.7 | 32.4 | 8.1 | 3.2 | 37.8 |

### Overlap off -> on

- tier0 EP=2 natural (bmm): 79.2 ms -> 105.0 ms with overlap (-25% throughput)
- tier0 EP=2 even (bmm): 75.1 ms -> 99.7 ms with overlap (-25% throughput)
- tier0 EP=2 collapsed (bmm): 105.3 ms -> 122.8 ms with overlap (-14% throughput)
- tier0 EP=4 natural (bmm): 81.0 ms -> 116.3 ms with overlap (-30% throughput)
- tier0 EP=4 even (bmm): 81.9 ms -> 105.2 ms with overlap (-22% throughput)
- tier0 EP=4 collapsed (bmm): 130.5 ms -> 148.1 ms with overlap (-12% throughput)
- large EP=2 natural (bmm): 86.4 ms -> 135.8 ms with overlap (-36% throughput)
- large EP=2 even (bmm): 73.8 ms -> 88.4 ms with overlap (-16% throughput)
- large EP=2 collapsed (bmm): 117.0 ms -> 135.1 ms with overlap (-13% throughput)
- large EP=4 natural (bmm): 76.6 ms -> 106.4 ms with overlap (-28% throughput)
- large EP=4 even (bmm): 68.1 ms -> 82.5 ms with overlap (-18% throughput)
- large EP=4 collapsed (bmm): 130.9 ms -> 142.8 ms with overlap (-8% throughput)
- tier0 EP=2 even (loop): 158.0 ms -> 300.9 ms with overlap (-47% throughput)
- tier0 EP=4 even (loop): 124.0 ms -> 206.3 ms with overlap (-40% throughput)
- large EP=2 even (loop): 118.0 ms -> 209.3 ms with overlap (-44% throughput)
- large EP=4 even (loop): 84.3 ms -> 132.1 ms with overlap (-36% throughput)

## bench_h100x8.json: 8 x NVIDIA H200, torch 2.8.0+cu128

GPU correctness (EP == single-GPU reference): PASS; GPU-time cost $4.10 (container time x 8 GPUs x $3.95/h; queueing excluded); wall 435 s; budget stop: False

### Step table (backend bmm)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | 8 | natural | off | 66.4 | 123430 | - | 14.1 | 1.00 | 2.43 | - |
| tier0 | 1 | 8 | even | off | 59.0 | 138820 | - | 11.3 | 1.00 | 1.00 | - |
| tier0 | 1 | 8 | collapsed | off | 599.6 | 13662 | - | 16.7 | 1.00 | 5.58 | - |
| tier0 | 2 | 4 | natural | off | 83.2 | 98474 | 9% | 13.0 | 1.01 | 2.44 | 1.00 |
| tier0 | 2 | 4 | natural | on | 113.7 | 72076 | - | 13.9 | 1.01 | 2.44 | 1.00 |
| tier0 | 2 | 4 | even | off | 79.2 | 103405 | 8% | 11.3 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | even | on | 113.3 | 72274 | - | 11.7 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | collapsed | off | 107.2 | 76412 | 29% | 18.3 | 2.00 | 5.59 | 1.00 |
| tier0 | 2 | 4 | collapsed | on | 127.9 | 64027 | - | 19.1 | 2.00 | 5.59 | 1.00 |
| tier0 | 4 | 2 | natural | off | 84.7 | 96710 | 12% | 12.6 | 1.02 | 2.43 | 1.00 |
| tier0 | 4 | 2 | natural | on | 160.8 | 50943 | - | 13.0 | 1.02 | 2.43 | 1.00 |
| tier0 | 4 | 2 | even | off | 111.6 | 73431 | 16% | 11.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | on | 119.1 | 68779 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | collapsed | off | 133.6 | 61297 | 50% | 17.8 | 4.00 | 5.58 | 1.00 |
| tier0 | 4 | 2 | collapsed | on | 152.2 | 53837 | - | 18.3 | 4.00 | 5.58 | 1.00 |
| tier0 | 8 | 1 | natural | off | 93.0 | 88053 | 15% | 11.1 | 1.02 | 2.43 | 1.00 |
| tier0 | 8 | 1 | natural | on | 130.6 | 62726 | - | 11.4 | 1.02 | 2.43 | 1.00 |
| tier0 | 8 | 1 | even | off | 87.8 | 93340 | 11% | 10.4 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | on | 134.8 | 60776 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | collapsed | off | 143.1 | 57237 | 53% | 17.3 | 4.03 | 5.58 | 1.00 |
| tier0 | 8 | 1 | collapsed | on | 173.2 | 47285 | - | 17.5 | 4.03 | 5.59 | 1.00 |
| large | 1 | 8 | natural | off | 94.4 | 43383 | - | 27.0 | 1.00 | 3.26 | - |
| large | 1 | 8 | even | off | 74.9 | 54679 | - | 23.4 | 1.00 | 1.00 | - |
| large | 1 | 8 | collapsed | off | 518.1 | 7905 | - | 26.4 | 1.00 | 6.23 | - |
| large | 2 | 4 | natural | off | 89.5 | 45740 | 8% | 20.0 | 1.02 | 3.27 | 1.00 |
| large | 2 | 4 | natural | on | 176.4 | 23214 | - | 20.1 | 1.03 | 3.29 | 1.00 |
| large | 2 | 4 | even | off | 77.5 | 52829 | 7% | 14.9 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | on | 94.9 | 43160 | - | 17.2 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | collapsed | off | 119.4 | 34298 | 30% | 24.9 | 2.00 | 6.26 | 1.00 |
| large | 2 | 4 | collapsed | on | 139.1 | 29451 | - | 26.8 | 2.00 | 6.27 | 1.00 |
| large | 4 | 2 | natural | off | 80.5 | 50900 | 11% | 16.7 | 1.04 | 3.29 | 0.99 |
| large | 4 | 2 | natural | on | 100.4 | 40778 | - | 17.7 | 1.04 | 3.27 | 0.99 |
| large | 4 | 2 | even | off | 72.6 | 56413 | 10% | 14.6 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | on | 89.8 | 45605 | - | 15.7 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | collapsed | off | 132.9 | 30809 | 52% | 23.6 | 4.00 | 6.26 | 1.00 |
| large | 4 | 2 | collapsed | on | 153.2 | 26744 | - | 25.0 | 4.00 | 6.26 | 1.00 |
| large | 8 | 1 | natural | off | 78.3 | 52307 | 15% | 15.7 | 1.04 | 3.27 | 0.99 |
| large | 8 | 1 | natural | on | 98.7 | 41495 | - | 16.3 | 1.04 | 3.28 | 0.99 |
| large | 8 | 1 | even | off | 71.8 | 57019 | 11% | 14.7 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | on | 100.3 | 40836 | - | 14.9 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | collapsed | off | 139.4 | 29382 | 54% | 22.7 | 4.01 | 6.27 | 1.00 |
| large | 8 | 1 | collapsed | on | 156.2 | 26227 | - | 22.9 | 4.00 | 6.24 | 1.00 |

### Step table (backend loop; overlap comparison without bmm padding, even routing)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 2 | 4 | even | off | 190.1 | 43092 | 12% | 14.8 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | even | on | 356.4 | 22986 | - | 11.8 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | off | 138.2 | 59292 | 15% | 10.6 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | on | 237.4 | 34501 | - | 10.7 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | off | 117.9 | 69507 | 14% | 10.6 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | on | 182.7 | 44837 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | off | 139.2 | 29424 | 8% | 13.6 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | on | 242.0 | 16927 | - | 15.9 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | off | 98.9 | 41415 | 10% | 14.0 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | on | 156.2 | 26223 | - | 15.0 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | off | 76.7 | 53372 | 11% | 14.0 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | on | 117.2 | 34951 | - | 14.6 | 1.00 | 1.00 | 1.00 |

### Stage breakdown, ms per step (overlap off, bmm)

| shape | EP | routing | step | forward | backward | grad sync | optimizer | router | permute | a2a fwd | expert | combine | a2a bwd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | natural | 66.4 | 31.1 | 29.7 | 4.3 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | even | 59.0 | 28.7 | 24.9 | 4.1 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | collapsed | 599.6 | 102.3 | 298.7 | 197.4 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 2 | natural | 83.2 | 45.9 | 32.8 | 3.6 | 0.8 | 1.2 | 11.6 | 3.9 | 9.4 | 3.8 | 3.2 |
| tier0 | 2 | even | 79.2 | 45.5 | 29.4 | 3.5 | 0.8 | 2.8 | 11.5 | 3.5 | 7.8 | 3.8 | 2.7 |
| tier0 | 2 | collapsed | 107.2 | 55.6 | 46.7 | 4.0 | 0.9 | 1.3 | 9.2 | 14.7 | 10.5 | 3.8 | 16.3 |
| tier0 | 4 | natural | 84.7 | 49.2 | 33.0 | 2.0 | 0.5 | 1.2 | 14.1 | 5.3 | 8.8 | 3.8 | 4.6 |
| tier0 | 4 | even | 111.6 | 63.9 | 30.5 | 16.7 | 0.5 | 2.5 | 14.8 | 14.1 | 12.4 | 3.8 | 3.8 |
| tier0 | 4 | collapsed | 133.6 | 71.9 | 59.1 | 2.2 | 0.6 | 1.3 | 9.0 | 33.6 | 8.1 | 3.8 | 33.1 |
| tier0 | 8 | natural | 93.0 | 55.5 | 35.5 | 1.6 | 0.4 | 1.2 | 19.6 | 6.5 | 8.4 | 3.8 | 7.4 |
| tier0 | 8 | even | 87.8 | 55.4 | 30.8 | 1.2 | 0.4 | 2.6 | 19.4 | 5.6 | 7.8 | 3.8 | 4.2 |
| tier0 | 8 | collapsed | 143.1 | 79.7 | 61.7 | 1.2 | 0.5 | 1.2 | 10.2 | 40.5 | 7.8 | 3.8 | 36.0 |
| large | 1 | natural | 94.4 | 29.5 | 36.2 | 20.6 | 8.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | even | 74.9 | 23.4 | 24.6 | 18.8 | 8.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | collapsed | 518.1 | 143.8 | 277.0 | 88.8 | 8.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 2 | natural | 89.5 | 37.7 | 34.6 | 12.8 | 4.5 | 0.6 | 7.5 | 3.4 | 11.2 | 3.3 | 3.3 |
| large | 2 | even | 77.5 | 33.6 | 27.1 | 12.4 | 4.5 | 0.9 | 7.4 | 2.8 | 7.7 | 3.3 | 2.3 |
| large | 2 | collapsed | 119.4 | 49.3 | 52.6 | 12.8 | 4.8 | 0.7 | 6.0 | 15.6 | 12.0 | 3.2 | 20.3 |
| large | 4 | natural | 80.5 | 38.9 | 32.4 | 6.5 | 2.6 | 0.6 | 9.2 | 4.7 | 9.5 | 3.3 | 4.6 |
| large | 4 | even | 72.6 | 36.3 | 27.3 | 6.4 | 2.6 | 0.9 | 9.2 | 3.8 | 7.5 | 3.3 | 3.1 |
| large | 4 | collapsed | 132.9 | 62.0 | 61.7 | 6.5 | 2.7 | 0.7 | 5.9 | 32.3 | 7.9 | 3.2 | 37.2 |
| large | 8 | natural | 78.3 | 42.2 | 31.5 | 2.9 | 1.7 | 0.6 | 12.4 | 5.7 | 8.4 | 3.3 | 5.8 |
| large | 8 | even | 71.8 | 39.9 | 27.3 | 2.9 | 1.7 | 0.9 | 12.3 | 4.5 | 7.3 | 3.3 | 3.5 |
| large | 8 | collapsed | 139.4 | 72.4 | 62.3 | 2.9 | 1.8 | 0.7 | 12.2 | 36.8 | 7.5 | 3.2 | 38.5 |

### Overlap off -> on

- tier0 EP=2 natural (bmm): 83.2 ms -> 113.7 ms with overlap (-27% throughput)
- tier0 EP=2 even (bmm): 79.2 ms -> 113.3 ms with overlap (-30% throughput)
- tier0 EP=2 collapsed (bmm): 107.2 ms -> 127.9 ms with overlap (-16% throughput)
- tier0 EP=4 natural (bmm): 84.7 ms -> 160.8 ms with overlap (-47% throughput)
- tier0 EP=4 even (bmm): 111.6 ms -> 119.1 ms with overlap (-6% throughput)
- tier0 EP=4 collapsed (bmm): 133.6 ms -> 152.2 ms with overlap (-12% throughput)
- tier0 EP=8 natural (bmm): 93.0 ms -> 130.6 ms with overlap (-29% throughput)
- tier0 EP=8 even (bmm): 87.8 ms -> 134.8 ms with overlap (-35% throughput)
- tier0 EP=8 collapsed (bmm): 143.1 ms -> 173.2 ms with overlap (-17% throughput)
- large EP=2 natural (bmm): 89.5 ms -> 176.4 ms with overlap (-49% throughput)
- large EP=2 even (bmm): 77.5 ms -> 94.9 ms with overlap (-18% throughput)
- large EP=2 collapsed (bmm): 119.4 ms -> 139.1 ms with overlap (-14% throughput)
- large EP=4 natural (bmm): 80.5 ms -> 100.4 ms with overlap (-20% throughput)
- large EP=4 even (bmm): 72.6 ms -> 89.8 ms with overlap (-19% throughput)
- large EP=4 collapsed (bmm): 132.9 ms -> 153.2 ms with overlap (-13% throughput)
- large EP=8 natural (bmm): 78.3 ms -> 98.7 ms with overlap (-21% throughput)
- large EP=8 even (bmm): 71.8 ms -> 100.3 ms with overlap (-28% throughput)
- large EP=8 collapsed (bmm): 139.4 ms -> 156.2 ms with overlap (-11% throughput)
- tier0 EP=2 even (loop): 190.1 ms -> 356.4 ms with overlap (-47% throughput)
- tier0 EP=4 even (loop): 138.2 ms -> 237.4 ms with overlap (-42% throughput)
- tier0 EP=8 even (loop): 117.9 ms -> 182.7 ms with overlap (-35% throughput)
- large EP=2 even (loop): 139.2 ms -> 242.0 ms with overlap (-42% throughput)
- large EP=4 even (loop): 98.9 ms -> 156.2 ms with overlap (-37% throughput)
- large EP=8 even (loop): 76.7 ms -> 117.2 ms with overlap (-35% throughput)

## bench_h100x8_run1.json: 8 x NVIDIA H200, torch 2.8.0+cu128

GPU correctness (EP == single-GPU reference): FAIL; GPU-time cost $4.05 (container time x 8 GPUs x $3.95/h; queueing excluded); wall 432 s; budget stop: False

### Step table (backend bmm)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | 8 | natural | off | 67.7 | 121086 | - | 14.1 | 1.00 | 2.43 | - |
| tier0 | 1 | 8 | even | off | 59.1 | 138659 | - | 11.3 | 1.00 | 1.00 | - |
| tier0 | 1 | 8 | collapsed | off | 584.9 | 14006 | - | 17.0 | 1.00 | 5.59 | - |
| tier0 | 2 | 4 | natural | off | 82.8 | 98925 | 9% | 13.0 | 1.01 | 2.43 | 1.01 |
| tier0 | 2 | 4 | natural | on | 112.7 | 72710 | - | 13.9 | 1.01 | 2.43 | 1.01 |
| tier0 | 2 | 4 | even | off | 78.6 | 104160 | 8% | 11.3 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | even | on | 112.6 | 72749 | - | 11.7 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | collapsed | off | 106.8 | 76719 | 29% | 18.3 | 2.00 | 5.59 | 1.00 |
| tier0 | 2 | 4 | collapsed | on | 129.1 | 63446 | - | 19.1 | 2.00 | 5.58 | 1.00 |
| tier0 | 4 | 2 | natural | off | 84.4 | 97025 | 12% | 12.5 | 1.01 | 2.43 | 1.00 |
| tier0 | 4 | 2 | natural | on | 141.0 | 58079 | - | 13.0 | 1.02 | 2.44 | 1.00 |
| tier0 | 4 | 2 | even | off | 99.9 | 82000 | 15% | 11.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | on | 118.6 | 69073 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | collapsed | off | 133.9 | 61162 | 50% | 17.8 | 4.00 | 5.59 | 1.00 |
| tier0 | 4 | 2 | collapsed | on | 152.9 | 53563 | - | 18.3 | 4.00 | 5.58 | 1.00 |
| tier0 | 8 | 1 | natural | off | 92.3 | 88740 | 15% | 11.1 | 1.02 | 2.43 | 1.00 |
| tier0 | 8 | 1 | natural | on | 127.7 | 64168 | - | 11.4 | 1.02 | 2.44 | 1.00 |
| tier0 | 8 | 1 | even | off | 86.5 | 94712 | 11% | 10.4 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | on | 137.3 | 59665 | - | 10.5 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | collapsed | off | 143.8 | 56983 | 53% | 17.3 | 4.03 | 5.59 | 1.00 |
| tier0 | 8 | 1 | collapsed | on | 176.5 | 46411 | - | 17.5 | 4.03 | 5.58 | 1.00 |
| large | 1 | 8 | natural | off | 94.8 | 43216 | - | 26.9 | 1.00 | 3.27 | - |
| large | 1 | 8 | even | off | 75.0 | 54577 | - | 23.4 | 1.00 | 1.00 | - |
| large | 1 | 8 | collapsed | off | 512.4 | 7994 | - | 26.4 | 1.00 | 6.26 | - |
| large | 2 | 4 | natural | off | 90.4 | 45306 | 7% | 21.2 | 1.02 | 3.26 | 1.00 |
| large | 2 | 4 | natural | on | 196.5 | 20849 | - | 23.0 | 1.02 | 3.26 | 1.00 |
| large | 2 | 4 | even | off | 77.7 | 52686 | 7% | 16.5 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | on | 95.5 | 42902 | - | 18.7 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | collapsed | off | 120.1 | 34093 | 30% | 27.7 | 2.00 | 6.25 | 1.00 |
| large | 2 | 4 | collapsed | on | 139.5 | 29365 | - | 29.7 | 2.00 | 6.26 | 1.00 |
| large | 4 | 2 | natural | off | 80.7 | 50766 | 11% | 19.7 | 1.05 | 3.33 | 0.99 |
| large | 4 | 2 | natural | on | 100.1 | 40904 | - | 20.5 | 1.04 | 3.32 | 0.99 |
| large | 4 | 2 | even | off | 72.4 | 56581 | 10% | 17.6 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | on | 89.5 | 45753 | - | 18.0 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | collapsed | off | 133.1 | 30781 | 52% | 26.7 | 4.00 | 6.24 | 1.00 |
| large | 4 | 2 | collapsed | on | 147.6 | 27744 | - | 28.1 | 4.00 | 6.24 | 1.00 |
| large | 8 | 1 | natural | off | 81.8 | 50074 | 18% | 18.5 | 1.04 | 3.29 | 0.99 |
| large | 8 | 1 | natural | on | 97.9 | 41844 | - | 16.9 | 1.04 | 3.27 | 0.99 |
| large | 8 | 1 | even | off | 76.1 | 53793 | 16% | 14.7 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | on | 94.8 | 43211 | - | 15.3 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | collapsed | off | 134.6 | 30434 | 56% | 22.4 | 4.00 | 6.26 | 1.00 |
| large | 8 | 1 | collapsed | on | 160.9 | 25460 | - | 22.9 | 4.00 | 6.28 | 1.00 |

### Step table (backend loop; overlap comparison without bmm padding, even routing)

| shape | EP | DP | routing | overlap | step ms | tok/s/GPU | a2a share | peak GiB | rank load max/mean | expert load max/mean | a2a bytes meas/theory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 2 | 4 | even | off | 187.8 | 43613 | 11% | 16.0 | 1.00 | 1.00 | 1.00 |
| tier0 | 2 | 4 | even | on | 352.6 | 23235 | - | 11.8 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | off | 131.5 | 62299 | 15% | 10.6 | 1.00 | 1.00 | 1.00 |
| tier0 | 4 | 2 | even | on | 237.9 | 34437 | - | 10.7 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | off | 122.6 | 66826 | 14% | 10.6 | 1.00 | 1.00 | 1.00 |
| tier0 | 8 | 1 | even | on | 177.3 | 46192 | - | 10.4 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | off | 139.0 | 29470 | 7% | 13.6 | 1.00 | 1.00 | 1.00 |
| large | 2 | 4 | even | on | 248.0 | 16514 | - | 15.9 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | off | 100.2 | 40893 | 11% | 14.0 | 1.00 | 1.00 | 1.00 |
| large | 4 | 2 | even | on | 153.5 | 26677 | - | 15.0 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | off | 76.3 | 53664 | 11% | 14.0 | 1.00 | 1.00 | 1.00 |
| large | 8 | 1 | even | on | 120.6 | 33961 | - | 14.6 | 1.00 | 1.00 | 1.00 |

### Stage breakdown, ms per step (overlap off, bmm)

| shape | EP | routing | step | forward | backward | grad sync | optimizer | router | permute | a2a fwd | expert | combine | a2a bwd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tier0 | 1 | natural | 67.7 | 31.2 | 29.9 | 5.2 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | even | 59.1 | 28.8 | 25.1 | 3.9 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 1 | collapsed | 584.9 | 101.3 | 294.3 | 188.0 | 1.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| tier0 | 2 | natural | 82.8 | 45.9 | 33.0 | 3.0 | 0.8 | 1.2 | 11.5 | 3.9 | 9.5 | 3.9 | 3.2 |
| tier0 | 2 | even | 78.6 | 44.8 | 29.6 | 3.4 | 0.8 | 2.3 | 11.3 | 3.5 | 7.9 | 3.9 | 2.7 |
| tier0 | 2 | collapsed | 106.8 | 55.6 | 47.0 | 3.3 | 0.9 | 1.2 | 9.0 | 14.9 | 10.6 | 3.9 | 16.4 |
| tier0 | 4 | natural | 84.4 | 48.8 | 33.2 | 2.0 | 0.5 | 1.2 | 13.7 | 5.3 | 8.8 | 3.9 | 4.6 |
| tier0 | 4 | even | 99.9 | 57.7 | 30.6 | 11.1 | 0.5 | 2.2 | 14.7 | 10.9 | 9.9 | 3.9 | 3.7 |
| tier0 | 4 | collapsed | 133.9 | 71.9 | 59.5 | 2.1 | 0.5 | 1.2 | 8.8 | 34.0 | 8.1 | 3.9 | 33.3 |
| tier0 | 8 | natural | 92.3 | 54.9 | 35.6 | 1.4 | 0.4 | 1.2 | 19.0 | 6.5 | 8.4 | 3.9 | 7.3 |
| tier0 | 8 | even | 86.5 | 53.9 | 31.0 | 1.2 | 0.4 | 2.0 | 18.6 | 5.7 | 7.8 | 3.9 | 4.2 |
| tier0 | 8 | collapsed | 143.8 | 79.9 | 62.1 | 1.2 | 0.5 | 1.3 | 10.3 | 40.6 | 7.8 | 3.9 | 36.2 |
| large | 1 | natural | 94.8 | 29.4 | 36.4 | 20.8 | 8.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | even | 75.0 | 23.3 | 24.8 | 18.9 | 8.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 1 | collapsed | 512.4 | 142.2 | 276.1 | 85.5 | 8.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| large | 2 | natural | 90.4 | 37.8 | 34.8 | 13.3 | 4.5 | 0.7 | 7.4 | 3.4 | 11.3 | 3.3 | 3.3 |
| large | 2 | even | 77.7 | 33.6 | 27.3 | 12.4 | 4.5 | 0.9 | 7.3 | 2.8 | 7.8 | 3.3 | 2.3 |
| large | 2 | collapsed | 120.1 | 49.6 | 52.8 | 13.0 | 4.8 | 0.7 | 6.0 | 15.8 | 12.0 | 3.3 | 20.4 |
| large | 4 | natural | 80.7 | 38.6 | 32.6 | 6.8 | 2.6 | 0.6 | 8.9 | 4.6 | 9.5 | 3.3 | 4.5 |
| large | 4 | even | 72.4 | 36.0 | 27.4 | 6.4 | 2.6 | 0.9 | 8.9 | 3.8 | 7.5 | 3.3 | 3.2 |
| large | 4 | collapsed | 133.1 | 62.1 | 61.7 | 6.5 | 2.8 | 0.7 | 5.9 | 32.5 | 7.9 | 3.3 | 37.1 |
| large | 8 | natural | 81.8 | 45.6 | 31.6 | 2.9 | 1.7 | 0.7 | 12.5 | 9.1 | 8.5 | 3.3 | 5.7 |
| large | 8 | even | 76.1 | 44.1 | 27.4 | 2.9 | 1.7 | 0.9 | 12.5 | 8.5 | 7.4 | 3.3 | 3.5 |
| large | 8 | collapsed | 134.6 | 67.3 | 62.6 | 2.9 | 1.8 | 0.7 | 6.7 | 37.3 | 7.5 | 3.3 | 38.7 |

### Overlap off -> on

- tier0 EP=2 natural (bmm): 82.8 ms -> 112.7 ms with overlap (-26% throughput)
- tier0 EP=2 even (bmm): 78.6 ms -> 112.6 ms with overlap (-30% throughput)
- tier0 EP=2 collapsed (bmm): 106.8 ms -> 129.1 ms with overlap (-17% throughput)
- tier0 EP=4 natural (bmm): 84.4 ms -> 141.0 ms with overlap (-40% throughput)
- tier0 EP=4 even (bmm): 99.9 ms -> 118.6 ms with overlap (-16% throughput)
- tier0 EP=4 collapsed (bmm): 133.9 ms -> 152.9 ms with overlap (-12% throughput)
- tier0 EP=8 natural (bmm): 92.3 ms -> 127.7 ms with overlap (-28% throughput)
- tier0 EP=8 even (bmm): 86.5 ms -> 137.3 ms with overlap (-37% throughput)
- tier0 EP=8 collapsed (bmm): 143.8 ms -> 176.5 ms with overlap (-19% throughput)
- large EP=2 natural (bmm): 90.4 ms -> 196.5 ms with overlap (-54% throughput)
- large EP=2 even (bmm): 77.7 ms -> 95.5 ms with overlap (-19% throughput)
- large EP=2 collapsed (bmm): 120.1 ms -> 139.5 ms with overlap (-14% throughput)
- large EP=4 natural (bmm): 80.7 ms -> 100.1 ms with overlap (-19% throughput)
- large EP=4 even (bmm): 72.4 ms -> 89.5 ms with overlap (-19% throughput)
- large EP=4 collapsed (bmm): 133.1 ms -> 147.6 ms with overlap (-10% throughput)
- large EP=8 natural (bmm): 81.8 ms -> 97.9 ms with overlap (-16% throughput)
- large EP=8 even (bmm): 76.1 ms -> 94.8 ms with overlap (-20% throughput)
- large EP=8 collapsed (bmm): 134.6 ms -> 160.9 ms with overlap (-16% throughput)
- tier0 EP=2 even (loop): 187.8 ms -> 352.6 ms with overlap (-47% throughput)
- tier0 EP=4 even (loop): 131.5 ms -> 237.9 ms with overlap (-45% throughput)
- tier0 EP=8 even (loop): 122.6 ms -> 177.3 ms with overlap (-31% throughput)
- large EP=2 even (loop): 139.0 ms -> 248.0 ms with overlap (-44% throughput)
- large EP=4 even (loop): 100.2 ms -> 153.5 ms with overlap (-35% throughput)
- large EP=8 even (loop): 76.3 ms -> 120.6 ms with overlap (-37% throughput)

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

## Verdict (measured on NVIDIA H200; replaces the simulated numbers for these two shapes only)

**Hardware: Modal was asked for H100 cards and the nodes report NVIDIA H200 for every run here except `smoke_bmm_h100x2.json` (H100 80GB HBM3). Absolute numbers are H200 numbers; file names containing `h100` are the requested type.** No trained checkpoint is used and none is substituted: the layers are freshly initialised (seed 0), tokens are random ids, and the routing modes are `natural` (router as initialised), `even` and `collapsed` (forced).

Setup: one node, 8 GPUs (`bench_h100x8.json`; Modal was asked for `H100:8` and the cards report themselves as NVIDIA H200),
bf16 autocast, 8 sequences x 1024 tokens per GPU (tier0) or 4 x 1024 (large), weak scaling: every GPU always processes the
same local batch, DP = 8 / EP. Expert GEMM backend `bmm` (padded buckets); the torch grouped-mm backend stalled on this
setup in a first attempt and was not used. A second 8-GPU run with identical code except the correctness check
(`bench_h100x8_run1.json`) agrees with the main run to a median of 0.9% per configuration (max 14%), so differences below
about 10% are noise. The 4-GPU run is `bench_h100x4.json`.

1. **Correctness on GPU.** EP output, input gradient and expert-gradient slices equal the single-GPU layer (fp32 relative error
   <= 3.6e-7, bf16 <= 1.2e-4). The first 8-GPU run (`..._run1`) reported FAIL for 3 of 8 ranks (0.5-0.9% error): with one big router
   GEMM a near-tie flipped an expert for a few tokens, i.e. a reference artefact; the check now routes in per-rank blocks.
2. **Balanced routing: EP did not speed this model up.** tier0 (12 x 384): EP=1 138.8k tok/s/GPU vs EP=8 93.3k (-33%).
   large (8 x 1024): 54.7k vs 57.0k (+4%, inside noise). The model fits on one GPU and the gradient all-reduce over NVLink
   is cheap (tier0: 4 ms per step), so DP alone wins when nothing forces EP; EP is for memory (peak per GPU, large, balanced:
   23.4 GiB at EP=1 vs 14.7 GiB at EP=8) and for models that do not fit.
3. **All-to-all share of the step (EP=8):** balanced 11% (tier0) and 11% (large); collapsed 53% and 54%. This is the
   handbook's "half of the step is all-to-all" pattern, reproduced only when the router is unbalanced. The measured share
   includes waiting for the hottest rank.
4. **Imbalance is the dominant cost.** Collapsed routing (all tokens to 16 experts, rank load max/mean = 4.0 at EP=8) makes the
   step 1.63x (tier0) and 1.94x (large) slower than forced-even routing at EP=8; the handbook reports 1.67x (40% faster).
5. **The all-to-all volume matches theory:** measured off-rank bytes / `theory.all_to_all_bytes` = 1.00 for every balanced
   configuration at EP=2/4/8 (it is the same formula, now confirmed on real routing). Effective all-to-all throughput
   194-234 GB/s per GPU at balanced load (EP=2 and 8) (bytes / measured all-to-all time; tier0 EP=4 balanced is the outlier at 101 GB/s, the same run flagged below).
6. **Overlap did not help, before or after the review fix.**
   - v1 (before the review fix of PR #41; side-stream waits through a global event queue, one measurement per
     configuration): the 2-micro-batch overlap was slower in all 24 paired comparisons (+7% to +97% step time), with `bmm` and
     with the unpadded `loop` backend, balanced or collapsed. These numbers are kept as measured.
   - Review of PR #41 found the overlap path was not rank-uniform and (in the code as first reviewed) the compute of one
     micro-batch waited for ALL side-stream work, so v1 could be an artefact. The code now (a) chooses the path from the
     group, not from the local token count, (b) waits on one event per all-to-all, (c) needs 2 host syncs per micro-batch
     instead of 4 and builds the expert ids on the device.
   - v2 (re-measured on 8 x NVIDIA H200 as reported by the node, EP=4 and 8, both shapes, balanced routing, 3 repeats
     with off/on interleaved; `overlap_v2_h100x8.json`, table in `OVERLAP_V2.md`, `figures/ep_overlap_v2.png`): overlap is
     still slower in all 12 paired comparisons: median on/off step time 1.24 / 1.26 (tier0 EP=4 / 8) and 1.16 / 1.15
     (large EP=4 / 8), repeat-to-repeat spread under 8%. The no-overlap step itself got faster than in v1
     (tier0 EP=8: 72 ms vs 88 ms in the single v1 run; v1 had one run per configuration and tier0 EP=4 was a noted outlier).
   - Where the time goes (v2): with overlap on, forward grows by 6 to 15 ms because the permute stage (which holds the count
     exchange and its host syncs) runs once per micro-batch (tier0: 8 -> 15-16 ms) and the expert kernels run on half-size
     inputs (7 -> 9.5 ms), while the all-to-all that could be hidden is only 3.6 to 4.9 ms of forward (the `a2a_fwd` stage, off-mode runs). The backward all-to-alls are
     issued by autograd on the compute stream and are not overlapped at all, and backward gets slower too (+4 ms). So the
     implementation has little to hide and pays a per-micro-batch cost; this says nothing about a fused schedule on two nodes
     (the handbook's +35%), and a version that removes the host syncs and overlaps the backward is not built.
7. **Not measured:** more than one node, group-limited routing, grouped-mm backend, an end-to-end loss curve.

Notes on the table and figure: EP=1 uses the plain MoE layer, which has no stage timers, so its router/permute/expert time is
inside "other". "other" is attention, norms, embedding, LM head, expert backward and everything not timed separately.
tier0 EP=4 balanced (111.6 ms here, 99.9 ms in the first 8-GPU run) is the largest run-to-run outlier (grad-sync wait for a slow rank).

Measurement notes: the step components forward + backward + grad sync + optimizer are consecutive CUDA events, so their sum equals the step time by construction (checked: max relative difference 5e-9 over all runs in `overlap_v2_h100x8.json`); the stage timers (permute, expert, ...) are separate event pairs and include GPU idle gaps while the host launches work. Each configuration is preceded by a discarded warm-up configuration and 5 warm-up steps, the clock is CUDA events with a device synchronize and a barrier before and after the measured steps. `smoke_*_h100x2.json` were written before the breakdown unit fix (their component fields are in microseconds, not milliseconds); their step times are valid. Billed GPU time of the v2 8-GPU run: container 194 s x 8 GPUs x $3.95/h = $1.71 at the 3.95 USD/h table rate (about $2.15 at the 4.99 USD/h H200 rate currently published by Modal; the file's `est_cost_usd` counts 970 s of queueing and is not a bill); the v2 smoke run $0.20.
