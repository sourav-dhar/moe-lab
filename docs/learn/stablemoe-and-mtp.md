# StableMoE and multi-token prediction

*Study [#16](https://github.com/sourav-dhar/moe-lab/issues/16). Part of the [technique guide](README.md).*

## The idea in one paragraph

Two cheap additions bundled in one study. StableMoE observes that a token's expert keeps changing early in training, which is wasteful; it freezes the router after some number of tokens so the experts can settle. Multi-token prediction (MTP) adds a small extra head that predicts the token after next, giving the model a denser training signal at an extra training cost (the handbook quotes about 37% longer early steps on large runs and 7% on a 14B MoE, see below).

## How it works

StableMoE (Dai et al.) has two stages: stage 1 learns routing with a balance loss and distils it into a lightweight router; stage 2 freezes that router. moe-lab tests the freeze only, not the distillation stage (`router_freeze_tokens`): after $N$ tokens the router weights stop updating (a test checks they are unchanged). MTP (DeepSeek-V3): one extra transformer layer takes the hidden state and the next token's embedding and predicts one token further; total loss $=L_{main}+\lambda L_{mtp}$ with $\lambda=0.3$ for the first 10T tokens then 0.1 in DeepSeek-V3, and 0.1 in Mellum2 (handbook 3.6).

Worked example: with $L_{main}=4.00$ and $L_{mtp}=4.60$, $\lambda=0.3$ gives a total of $`4.00+0.3\cdot4.60=5.38`$ and $\lambda=0.1$ gives $`4.46`$. The MTP term is a training aid; only $L_{main}$ is compared.

## Why it might help and when it fails

StableMoE targets routing churn; MTP is reported to improve most benchmarks in DeepSeek-V3 at both scales. Costs: the handbook quotes about 37% longer early steps for one MTP layer on large runs and 7% for Mellum2 on a 14B MoE. A frozen router cannot adapt to a data shift.

## What moe-lab tests

Arms not fixed yet ("TBD after top techniques" in the issue). Fields `router_freeze_tokens`; an MTP head with a loss weight. Metrics: val, routing churn. Study [#16](https://github.com/sourav-dhar/moe-lab/issues/16).

## How to read the result

Churn: the fraction of tokens whose top-$`k`$ changes between evaluations should fall to zero after freezing. Win: val within 0.09 or better. Loss: worse by more than 0.09 on both seeds. Because arms are not final, treat any numbers here as placeholders until the results PR.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #16](https://github.com/sourav-dhar/moe-lab/issues/16); help wanted).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- StableMoE [2204.08396](https://arxiv.org/abs/2204.08396); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) section 2.2; [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.6 (MTP); digest [`03_experts_layout_training.md`](../../references/hf-moe-blogpost-digest/03_experts_layout_training.md). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md), [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
