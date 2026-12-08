## Verdict (measured; replaces the simulated numbers for these two shapes only)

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
   194-234 GB/s per GPU at balanced load (EP=2 and 8) (bytes / measured all-to-all time).
6. **Overlap did NOT help.** The 2-micro-batch overlap was slower in all 24 paired comparisons (+7% to +97% step time), with
   `bmm` and with the unpadded `loop` backend, balanced or collapsed. Reasons visible in the stage table: the
   permute stage (which contains the count exchange and the host syncs for split sizes) doubles because it runs once per
   micro-batch (tier0 EP=8: 19 -> 39-43 ms), expert kernels run on half-size inputs, and with balanced routing the all-to-all
   is only 7-16% of the step so there is little to hide. This is a statement about this implementation (host-synchronised
   split sizes, one side stream), not about overlap in general; the handbook's +35% is for a fused schedule on two nodes.
7. **Not measured:** more than one node, group-limited routing, grouped-mm backend, an end-to-end loss curve.

Notes on the table and figure: EP=1 uses the plain MoE layer, which has no stage timers, so its router/permute/expert time is
inside "other". "other" is attention, norms, embedding, LM head, expert backward and everything not timed separately.
tier0 EP=4 balanced (111.6 ms here, 99.9 ms in the first 8-GPU run) is the largest run-to-run outlier (grad-sync wait for a slow rank).
