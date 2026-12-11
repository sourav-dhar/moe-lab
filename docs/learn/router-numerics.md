# Router numerics

*Study [#21](https://github.com/sourav-dhar/moe-lab/issues/21). Part of the [technique guide](README.md).*

## The idea in one paragraph

The router is a small matrix, but its numerical details are big levers: whether the kept top-k scores are renormalised, how large the routed scale is, whether very large logits are squashed by a soft cap, and whether the router runs in bf16 or fp32. In bf16, two nearly equal logits can round to the same value, flipping which expert is chosen compared with fp32.

## How it works

Soft-cap (Grok 2 style, digest 02): $\ell\leftarrow c\tanh(\ell/c)$ with $c=30$. Worked example (verified): logits 5, 30, 100 become 4.954, 22.848, 29.924, so large logits are bounded by 30 without changing small ones much.

bf16 rounding: bf16 keeps about 8 bits of precision; near 3.14 the spacing is 0.0156. Two logits 3.1415 and 3.1416 both round to 3.140625 in bf16 (verified with torch), so the router can no longer rank them, whereas fp32 distinguishes them. The study logs the *flip rate*: the share of tokens whose expert set differs between a bf16 and an fp32 router on the same input and weights.

Renormalisation: $w_i=s_i/\sum_{j\in TopK}s_j$ (see [router scoring](01-router-scoring.md)).

## Why it might help and when it fails

The handbook quotes validation loss 2.183 with renormalised top-k against 2.219 without (Krajewski et al., granularity 8); Switch Transformer reported bf16 routers diverging, fp32 at bf16 speed; Skywork's gating-logit normalisation fixes a flat gate. In this repo a bf16 router did not diverge (4.6248 against 4.6569, inside the noise) and router init at the usual scale did not hurt: the large-model instability may simply not appear at 30M tokens.

## What moe-lab tests

6 to 8 arms × 2 seeds (about USD 6): `norm_topk` on/off, `route_scale` sweep, logit soft-cap, input/logit normalisation; log the fp32-versus-bf16 flip rate. A test checks the soft-cap bounds the logits. Study [#21](https://github.com/sourav-dhar/moe-lab/issues/21).

## How to read the result

Loss: a difference above 0.09 on both seeds. The handbook's 0.036 renormalisation gap is below this pass rule, so expect *inconclusive* unless the effect is larger here. Mechanism: flip rate changing at least 2x on both seeds counts.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #21](https://github.com/sourav-dhar/moe-lab/issues/21); help wanted).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); ST-MoE [2202.08906](https://arxiv.org/abs/2202.08906); Skywork-MoE [2406.06563](https://arxiv.org/abs/2406.06563); [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.1; digest [`02_router_routing_balancing.md`](../../references/hf-moe-blogpost-digest/02_router_routing_balancing.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
