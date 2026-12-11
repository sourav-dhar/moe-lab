# What is an MoE layer?

*Primer. Everything else in this guide assumes this page.*

## The idea in one paragraph

A transformer block has two halves: attention, which mixes information between tokens, and a feed-forward network (FFN), which transforms each token on its own. In a dense model the FFN is one big block of weights that every token uses. A mixture-of-experts (MoE) layer replaces that one block by many smaller FFNs, called **experts**, plus a small **router** that looks at each token and picks only a few experts for it. The model therefore holds many more weights (more *capacity*) than any single token ever touches (the *active* weights), so total parameters can grow without the per-token compute growing with them.

## How it works

For one token vector $x$, the router computes one score per expert, keeps the best $`k`$, and the layer output is the weighted sum of those experts' outputs:

$$y = \text{shared}(x) + \text{route\_scale}\cdot\sum_{i\in \text{TopK}} w_i\,E_i(x),\qquad E_i(x)=W^{down}_i\big(\text{SiLU}(W^{gate}_i x)\odot W^{up}_i x\big)$$

This is the formula in the docstring of [`moelab/moe.py`](../../moelab/moe.py). $E$ is the number of experts, $`k`$ the number chosen per token ("top-k"), $w_i$ the router's weight for expert $i$, and the optional *shared* expert runs for every token.

Worked example (verified with Python): four experts, $k=2$, router logits $[2, 1, 0, -1]$. Softmax scores are $[0.644, 0.237, 0.087, 0.032]$; the top two are experts 0 and 1; renormalised to sum to one they get weights $`0.731`$ and $`0.269`$. The token's output is $`0.731\,E_0(x)+0.269\,E_1(x)`$; experts 2 and 3 never run for this token.

Here SiLU is the smooth activation $x\,\sigma(x)$, and a **SwiGLU** FFN multiplies a SiLU-activated gate projection elementwise by an up projection before projecting back down.

Counting the arithmetic at this repo's scale (README section 1): the dense model has a SwiGLU FFN of width 1,024. The MoE has 64 experts of width 128 with top-8, so a token still uses $`8\times128=1{,}024`$ hidden units (the same FFN work per token), while the layer stores $`64\times128=8{,}192`$ (8x the FFN weights). Total parameters go from 40.6M to 139.9M and the active ones stay near 40.9M.

Two things make this harder than it sounds. First, the router must learn *which* expert suits which token while being trained by the same loss as everything else. Second, tokens must be physically moved to wherever their experts live, which on many GPUs is the expensive part ([expert parallelism](expert-parallelism.md)).

## Why it might help and when it fails

More capacity at fixed compute is the whole promise (Shazeer et al. 2017; GShard; Switch Transformer). It fails in three recurring ways: the router sends everything to a few experts ("collapse", see [load balancing](02-load-balancing.md)); the memory and communication bill is higher than the FLOP count suggests; and the extra capacity only pays when there is enough training data to use it. In this repo's README the same MoE trained from scratch beat the dense model by 0.027 in loss, whereas an upcycled one only tied it at 2x the dense budget.

## What moe-lab tests

Every design choice is a field of `MoECfg` in `moelab/moe.py` (`n_experts`, `top_k`, `d_expert`, `d_shared`, `score`, `route_scale`, `norm_topk`, `balance`, ...). The technique studies in this guide each change one of those fields (or add one) and train a 12-layer, 384-wide model for 30M tokens. See the [index](README.md) for the list; issue [#4](https://github.com/sourav-dhar/moe-lab/issues/4) tracks this guide.

## How to read the result

This page is a primer, not a study, so it has no verdict. The rule every study uses: a loss difference counts only if $|\Delta\text{val}|>0.09$ and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token) counts if it changes by at least 2x on both seeds; anything else is reported as *inconclusive*.

## Status

Primer (no experiment).

## Read further

- Shazeer et al., *Outrageously Large Neural Networks* ([1701.06538](https://arxiv.org/abs/1701.06538)); GShard ([2006.16668](https://arxiv.org/abs/2006.16668)); Switch Transformers ([2101.03961](https://arxiv.org/abs/2101.03961)). All in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md) under *01_foundations*.
- DeepSeekMoE ([2401.06066](https://arxiv.org/abs/2401.06066)); the DeepSeek papers are indexed in [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md).
- Hugging Face MoE handbook, [section 3 "Training an MoE"](https://huggingface.co/spaces/huggingface/moe-blogpost); digests in [`references/hf-moe-blogpost-digest/`](../../references/hf-moe-blogpost-digest/).
