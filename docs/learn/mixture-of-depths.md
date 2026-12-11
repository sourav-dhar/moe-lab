# Mixture-of-Depths

*Study [#14](https://github.com/sourav-dhar/moe-lab/issues/14). Part of the [technique guide](README.md).*

## The idea in one paragraph

MoE saves compute by sending each token to few experts. Mixture-of-Depths saves compute along another axis, depth: in a block, a small router picks a fixed fraction of the tokens to run through attention and the FFN, and the other tokens skip the block entirely (the residual stream carries them unchanged). FLOPs per sequence are fixed and known in advance, and the idea composes with MoE.

## How it works

A router gives each token a score; the top $`c`$ tokens per sequence (capacity, e.g. 12.5%) are processed and the rest keep their input. The output of processed tokens is multiplied by their router score so the router receives gradient.

Worked example (verified): four tokens with scores $[0.9,0.2,0.6,0.1]$ and capacity 50% (c = 2) process tokens 0 and 2; tokens 1 and 3 are copied through. The block costs half its FLOPs.

Causality: picking the top $`c`$ of a sequence needs the whole sequence, so section 3.5 of the paper adds a small predictor trained to guess the top-$`c`$ decision from a single token and used at evaluation.

## Why it might help and when it fails

Equal quality at lower FLOPs is the claim; the loss is measured at equal FLOPs. Failure modes: the non-causal top-$`c`$ at training time, a predictor mismatch at evaluation, and the speed benefit being smaller than the FLOP saving because gathered tokens make irregular shapes.

## What moe-lab tests

Arms `mod-c125` and `mod-moe-c125` (capacity 12.5%, dense-FFN and MoE variants) × 2 seeds, about USD 1.6. Fields `ModelCfg.mod_capacity`, `mod_every`. Study [#14](https://github.com/sourav-dhar/moe-lab/issues/14).

## How to read the result

Win: loss at equal FLOPs not worse than 0.09 and throughput up. Loss: val (with the causal predictor) worse by more than 0.09 on both seeds. Inconclusive: gains appear only with the non-causal top-$`c`$.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #14](https://github.com/sourav-dhar/moe-lab/issues/14)).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- Mixture-of-Depths [2404.02258](https://arxiv.org/abs/2404.02258) sections 3.1 to 3.5; Mixture-of-Recursions [2507.10524](https://arxiv.org/abs/2507.10524). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*03_architectures_and_model_reports*).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
