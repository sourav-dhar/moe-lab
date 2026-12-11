# Router scoring: softmax versus sigmoid

*Primer.*

## The idea in one paragraph

The router turns each token into one number per expert (a *logit*) and then has to decide how strongly each expert "wants" the token. **Softmax** makes the experts compete: scores sum to one, so raising one lowers the others. **Sigmoid** scores each expert independently between 0 and 1, so several experts can all be confident at once. The choice matters because the scores become the mixing weights, and because the balancing method you can use depends on it: the aux-loss-free *bias* method of DeepSeek-V3 is built for sigmoid scores.

## How it works

With logits $\ell=W_r x$ over $E$ experts (from the handbook digest, section 3.1):

- softmax: $s_i = e^{\ell_i}/\sum_j e^{\ell_j}$
- sigmoid: $s_i = 1/(1+e^{-\ell_i})$
- keep the top $`k`$, then optionally *renormalise* so the kept weights sum to one: $w_i=s_i/\sum_{j\in\text{TopK}}s_j$, then multiply by a *routed scaling factor* $\gamma$ (`route_scale`).

Worked example (verified): logits $[2,1,0,-1]$, $k=2$.

| | scores | top-2 raw | renormalised |
|---|---|---|---|
| softmax | 0.644, 0.237, 0.087, 0.032 | 0.644, 0.237 | 0.731, 0.269 |
| sigmoid | 0.881, 0.731, 0.500, 0.269 | 0.881, 0.731 | 0.546, 0.454 |

The same logits give a sharper split under softmax (0.73 / 0.27) than under sigmoid (0.55 / 0.45). The README's `0.55 / 0.45` and `0.507 / 0.493` figures come from the repo's test with different logits.

**Bias for selection only.** DeepSeek-V3 adds a per-expert bias $b_i$ when *choosing* experts (top-k of $s_i+b_i$) but computes the weights from $s_i$ alone. Example (sigmoid scores of logits $[2,1,0,-1]$, so $s_1=0.731$): add $b=0.5$ to expert 2; its adjusted score $`1.0`$ beats expert 1 ($`0.731`$), so the chosen pair becomes experts 2 and 0, with weights $`0.362`$ and $`0.638`$ (renormalised $s$). The language-modelling gradient never sees the bias.

**Why a scaling factor.** If $`k`$ experts of similar output size are averaged with weights $`1/k`$, the layer output is smaller than a single expert's, roughly by $`1/\sqrt{k}`$ for uncorrelated outputs. $\gamma$ restores the size; practice varies from 1.0 to 3.0 and there is no settled value (digest 02, rules of thumb). Upcycling uses $\gamma=k$ to keep a sliced dense FFN exact ([upcycling](03-upcycling-and-growth.md)).

## Why it might help and when it fails

Softmax is the classic choice and pairs with auxiliary losses and z-loss (ST-MoE's penalty on the squared log of the softmax normaliser, which keeps router logits from growing). Sigmoid with a bias gives a balancer that does not touch the loss. They interact badly in one measured case: in this repo ST-MoE's z-loss, designed for softmax, collapsed a sigmoid-plus-bias router (loss +0.29, README section 3). Renormalising top-k matters too: a handbook-quoted ablation (Krajewski et al.) reports validation loss 2.183 with renormalisation against 2.219 without; and renormalised top-1 gives the router exactly zero language gradient, which this repo's tests check (the weight is always 1).

## What moe-lab tests

Fields: `score` (`softmax` | `sigmoid`), `norm_topk`, `route_scale`, `router_fp32`. Existing arms: `bal-bias` (sigmoid) vs `bal-bias-softmax`, `bal-none` vs `bal-none-sigmoid`. Further numeric variants (renormalisation, scale sweep, soft-capping) are study [#21](https://github.com/sourav-dhar/moe-lab/issues/21), see [router numerics](router-numerics.md); the balancer comparisons are [#20](https://github.com/sourav-dhar/moe-lab/issues/20).

## How to read the result

Apply the pass rule from the [index](README.md#the-pass-rule). A softmax-versus-sigmoid loss gap smaller than 0.09 is noise at 30M tokens; the existing runs (4.6623 softmax vs 4.6569 sigmoid with the bias recipe) are inside it.

## Status

Primer; arms already run (results in the main README).

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437) (sigmoid scores, bias, scaling factor); ST-MoE [2202.08906](https://arxiv.org/abs/2202.08906) (z-loss).
- Handbook section 3.1 "Router scoring" (digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md)). Papers: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
