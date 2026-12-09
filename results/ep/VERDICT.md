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
