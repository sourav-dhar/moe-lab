# Muon optimizer

*Study [#22](https://github.com/sourav-dhar/moe-lab/issues/22). Part of the [technique guide](README.md).*

## The idea in one paragraph

AdamW rescales each parameter by its own gradient history. Muon treats a whole weight matrix as one object: it takes the momentum matrix, makes it *orthogonal* (all its singular values become 1, so no direction dominates), and uses that as the step. For MoE the interesting question is whether per-expert orthogonalisation changes how rarely-picked experts and the router behave.

## How it works

If the momentum matrix is $G=USV^\top$, the Muon direction is $UV^\top$, computed in practice with a few Newton-Schulz iterations instead of an SVD; these make the singular values approximately 1 (not exactly), which is enough. Matrices use Muon; the router, norms and scalars stay on AdamW.

Worked example (verified with numpy): $G=[[3,1],[0.5,0.2]]$ has singular values $`3.208`$ and $`0.031`$ (one dominant direction). $UV^\top=[[0.988,0.154],[-0.154,0.988]]$ has singular values $`1`$ and $`1`$: the tiny direction now moves as far as the big one.

Per expert: DeepSeek-V4 orthogonalises each expert's matrix separately so a rarely-picked expert moves as far as a busy one, but with few tokens per step its update is low-rank and noisy, and it keeps moving by momentum with zero tokens (handbook 3.6).

## Why it might help and when it fails

Moonlight (3B active / 16B total) found Muon significantly better than AdamW at about 1.2T tokens (handbook). Caveats from the same section: experts can collapse, too large a scale diverges, bf16 orthogonalisation is unstable, and one report moved the router back to AdamW after early destabilisation. Moonlight-scale gains are not guaranteed at 30M tokens.

## What moe-lab tests

`opt-adamw` against `opt-muon` × 2 seeds, about USD 3: Muon for 2-D matrices, AdamW for router and scalars; per-expert versus stacked orthogonalisation; skip experts that got no tokens. Tests: Muon orthogonalises a known matrix; idle experts are untouched. Metrics: val, dead experts, MaxVio. Study [#22](https://github.com/sourav-dhar/moe-lab/issues/22).

## How to read the result

Win: val lower by more than 0.09 on both seeds. Mechanism: dead experts or MaxVio changing at least 2x on both seeds. Otherwise inconclusive; changing optimizer also changes the tuned learning rate, so a loss gap needs the LR to be the same or swept.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Results in Part II of the README.** Muon beats AdamW on loss at both learning rates (Δval -0.310 / -0.337 at 2e-3, -0.173 / -0.208 at 1e-3; 6× to 12× the seed spread and 1.9× to 3.7× the 0.09 threshold); MaxVio is inconclusive and throughput is lower.

## Read further

- Muon is Scalable [2502.16982](https://arxiv.org/abs/2502.16982); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.6 (optimizer); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*06_training_stability_and_optimizers*).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
