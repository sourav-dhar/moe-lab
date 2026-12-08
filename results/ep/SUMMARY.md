# Measured expert parallelism (results/ep)

Every number below comes from the JSON files in this directory (`tools/ep_bench.py`, run by `tools/modal_ep.py`). Stage times are CUDA events; a2a times include waiting for slower ranks; with overlap on, a2a is not separable and is shown as "-".

## bench_h100x4.json: 4 x NVIDIA H200, torch 2.8.0+cu128

GPU correctness (EP == single-GPU reference): PASS; est. cost $2.23; wall 292 s; budget stop: False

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
