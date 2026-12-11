# Public-MoE analyses

*Study [#30](https://github.com/sourav-dhar/moe-lab/issues/30). Part of the [technique guide](README.md).*

## The idea in one paragraph

Everything else in this guide trains small models. This study asks the same questions of real released MoEs, without training: router statistics, specialisation, expert-parallel simulation, REAP / frequency / random pruning, super experts and Wanda masking against expert deletion. The point is to check which small-scale findings survive at scale.

## How it works

A new module `moelab/hf_moe.py` hooks the gate of each model family and records the chosen experts. Models in scope: OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite and Qwen3-30B-A3B. From the repo and digests: Qwen3-30B-A3B has 30.53B total and 3.35B active parameters in this repo's accounting (README section 1, checked by tests); OLMoE-1B-7B is trained with top-8 (digest 04). I did not verify expert counts or sizes of the other models here; read each model card.

Example test: the hook must return the same top-k as the model itself on a tiny sample.

## Why it might help and when it fails

Small-scale findings may not transfer: the README already flags several as scale-dependent (bf16 router, routing settling early, REAP). Mixtral-8x7B does not fit one H100 so it is not run yet. Licences must be checked before publishing numbers: only statistics are published.

## What moe-lab tests

4 models × analyses A to F, about USD 6 to 8, weights cached on a Modal volume. Test: the hook equals the model's top-k. Study [#30](https://github.com/sourav-dhar/moe-lab/issues/30), related: deletion tuning [#13](https://github.com/sourav-dhar/moe-lab/issues/13).

## How to read the result

Tables per model. A claim carries over when the same sign and at least the same order of magnitude appear in at least two public models; one-model findings are reported as model-specific.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Partial results in Part II of the README; issue #30 stays open.** OLMoE-1B-7B and Qwen4-35B-A3B (FP8) router statistics, simulated 8-GPU placement (excess cut 4.24× and 6.12×) and pruning at 12.5% / 25% / 50% (OLMoE) and 25% (Qwen4). The pruning ordering reverses between the two models: an observation with a stated confound, not a finding.

## Read further

- OLMoE [2409.02060](https://arxiv.org/abs/2409.02060); Qwen3 report [2505.09388](https://arxiv.org/abs/2505.09388); DeepSeek-V2 [2405.04434](https://arxiv.org/abs/2405.04434); Mixtral [2401.04088](https://arxiv.org/abs/2401.04088). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) (*03_architectures_and_model_reports*), [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
