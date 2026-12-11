# Soft MoE and ReMoE

*Study [#15](https://github.com/sourav-dhar/moe-lab/issues/15). Part of the [technique guide](README.md).*

## The idea in one paragraph

Top-k selection is a hard, non-differentiable choice. Two ways around it. Soft MoE never selects: each expert slot receives a weighted average of all tokens, which is fully smooth but mixes tokens together and so cannot be used for causal language modelling. ReMoE replaces the softmax-then-top-k with a ReLU: an expert is active when its logit is positive and silent otherwise, so the choice is smooth, per-token and causal.

## How it works

Soft MoE: slot inputs are softmax-over-*tokens* mixtures of the input; each token's output mixes slot outputs. ReMoE: $g_i=\text{ReLU}(\ell_i)$, with an adaptive L1 penalty that raises or lowers the number of active experts toward a target.

Worked example (verified). ReMoE: logits $[1.2,-0.4,0.3,-2.0,0.8]$ give gates $[1.2,0,0.3,0,0.8]$, 3 active of 5. Soft MoE leak (two slots whose parameters are the identity, slot 0 scoring tokens by their first coordinate and slot 1 by their second): three tokens $[1,0],[0,1],[1,1]$ and two slots. Changing only token 3 from $[1,1]$ to $[5,-3]$ changes slot 0's input from $[0.845,0.578]$ to $[4.896,-2.920]$ and slot 1's from $[0.578,0.845]$ to $[0.331,0.682]$: every slot depends on every token, later ones included, so earlier positions' outputs depend on the future. The test in this study demonstrates this leakage.

## Why it might help and when it fails

ReMoE is reported (paper) to be fully differentiable and to scale better than top-k routing. Failure modes: the number of active experts per token varies and must be controlled (the sparsity controller), and ReLU gates can all die. Soft MoE is excluded from decoding by construction; this repo demonstrates why rather than training it.

## What moe-lab tests

Soft MoE: a test that shows future-token leakage plus a write-up (no training arm). ReMoE: `rt-relu`, `rt-relu-s1` with `router='relu'` and an adaptive-L1 controller, about USD 0.8. Metrics: val, achieved sparsity, MaxVio. Study [#15](https://github.com/sourav-dhar/moe-lab/issues/15).

## How to read the result

Win: causal test passes, achieved sparsity within a few percent of target, val within 0.09 or better than `bal-bias`. Loss: val worse by more than 0.09 on both seeds. Inconclusive: sparsity never reaches target.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #15](https://github.com/sourav-dhar/moe-lab/issues/15)).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- From Sparse to Soft Mixtures of Experts [2308.00951](https://arxiv.org/abs/2308.00951); ReMoE [2412.14711](https://arxiv.org/abs/2412.14711) section 3; DSelect-k [2106.03760](https://arxiv.org/abs/2106.03760). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*02_routing_and_balancing*).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
