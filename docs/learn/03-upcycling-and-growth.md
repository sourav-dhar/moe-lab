# Upcycling and growth

*Primer.*

## The idea in one paragraph

Training an MoE from scratch is expensive, but you may already own a trained dense model. **Upcycling** converts that checkpoint into an MoE by turning its FFN into experts (copies or slices of the original weights), so the new model starts exactly where the dense one stopped and keeps training. **Growth** does the same step again inside an MoE, for example turning 16 experts into 64 by cloning.

## How it works

Two ways to build experts from a dense FFN of width $H$:

- *Copy*: every expert is a full copy of the dense FFN (top-1 as in Sparse Upcycling).
- *Slice*: cut the FFN's hidden units into pieces of width $h$; each expert is one piece. A SwiGLU FFN (a gated FFN with a SiLU activation, see [page 00](00-what-is-an-moe-layer.md)) is a sum over hidden units, so the dense output is the sum of the slices' outputs. With $S=H/h$ slices all chosen and equal weights $`1/S`$, you need $\gamma=S$ to recover the dense output.

(The **seam** is the point where training switches from the dense model to the converted MoE; "val at the seam" is the loss right after the switch.)

Worked example (verified): eight slice outputs for one token $[0.5,-1.0,2.0,0.25,1.0,-0.5,0.75,0.5]$. The dense output is their sum, $`3.5`$. An MoE that picks all eight at weights $`1/8`$ without the scaling factor gives $`0.4375`$; with $\gamma=8$ it gives $`3.5`$ again. This is the "+4.04 at the seam" of the `up-slice-noscale` arm, one of the study's most informative mistakes.

With 64 experts of width 128 (8 slices times 8 copies) and top-8, exactness also needs the router not to break ties against the slices; the repo uses a zero-initialised router so all scores are equal.

*Growth* (16 → 64) with top-8 breaks exactness: each of the 4 clones of a family can be picked together, so a token sees only about 2 distinct families instead of 8 (README: 2.01). Keeping the function exact needs top-32.

## Why it might help and when it fails

It keeps what the dense model already learned (README seam table: two conversions are exact, `up-copy` and `up-slice`, both ±0.0000; every conversion kept training). The hard part is making identical clones become different experts: fine-grained conversions spent 23 to 45M of 50M tokens at MaxVio above 1 while clones separated. The handbook warns that copies tie under top-2 and lists the usual fixes: perturb copies, random re-init, Drop-Upcycling half re-init (digest 03, 3.6). At equal compute from scratch can win: here upcycled at 2x the dense budget only ties (+0.0057, +0.0054), while from scratch beat dense by 0.027.

## What moe-lab tests

Seven conversions (`up-*`), growth arms (`grow-*`) and a from-scratch control (`moe-scratch`), all with seeds in the README. `analysis`-side studies that start from these checkpoints: deletion and masking [#13](https://github.com/sourav-dhar/moe-lab/issues/13), EP placement [#26](https://github.com/sourav-dhar/moe-lab/issues/26), serving studies [#27](https://github.com/sourav-dhar/moe-lab/issues/27).

## How to read the result

A conversion is exact if the step-0 loss equals the dense loss to four decimals (4.4555 to 4.4555). After that, rank conversions by the loss at 100M tokens and the pass rule: $|\Delta|>0.09$ on both seeds.

## Status

Primer; arms already run (results in the main README).

## Read further

- Sparse Upcycling [2212.05055](https://arxiv.org/abs/2212.05055), Drop-Upcycling [2502.19261](https://arxiv.org/abs/2502.19261), Skywork-MoE [2406.06563](https://arxiv.org/abs/2406.06563) (see [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md)); Megatron upcycle scaling [2410.07524](https://arxiv.org/abs/2410.07524).
- Handbook section 3.6 "Training: upcycling" (digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md)).
