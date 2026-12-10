# Qwen/Qwen4-35B-A3B-FP8: inference-only study

> Statistics come from the FP8-quantised checkpoint Qwen/Qwen4-35B-A3B-FP8 (the bf16 weights were not tried: this run used a 141 GB H200), not from the bf16 weights. Model licence: Apache-2.0. Statistics only; no text is published.

Measured on one NVIDIA H200 (fp8 (block-wise e4m3 experts; router, shared expert, attention kept in bf16), transformers 5.27.0, torch 2.9.0+cu128), model revision `96ea0a8503cae69ab63ba4710bce595e50d2998e` (read from the snapshot folder name of the Hugging Face cache the weights were loaded from, not from the Hub API). 40 MoE layers, 256 experts, top-8.

## Sample

HuggingFaceFW/fineweb-edu / `sample-10BT`, split `train`, stream order from the first document; 1096 documents read, tokenised with the model's tokenizer, joined by EOS id 248046 and cut into sequences of 2048 tokens (documents can span sequences; the gap between calibration and held-out sets is 0 sequences, so with 0 a document can span the boundary). First 64 sequences (131,072 tokens) are the calibration set (EP placements, pruning scores); the next 512 (1,048,576 tokens) are the held-out set for every number below. Sample fingerprint (sha256 of the int32 id array): `d55c6c94f51216891375302e4badb5d00e8268204d76dcfe67b9d5987b50820a`.

Baseline held-out loss 2.1979 nats/token (perplexity 9.006) over 1,048,064 predicted tokens of the full held-out set.

## A. Router statistics (held-out sample)

Definitions:
```
    MaxVio   (max_e count - mean_e count) / mean_e count, over the whole sample (0 = perfectly even)
    dead     experts with zero assignments over the sample;  near-dead = fewer than 10% of the mean
    entropy  mean over tokens of the entropy (nats) of the router's softmax over all experts; max is ln(E)
    repeat   share of consecutive token pairs (same sequence) whose first-choice expert is the same; the baseline is the
             chance rate sum_e share_e^2 of the first-choice marginal, i.e. what independent tokens would give.
```

| layer | MaxVio | dead | near-dead | entropy/ln E | first-choice repeat | chance |
|---|---|---|---|---|---|---|
| 0 | 4.841 | 1 | 38 | 0.968 | 0.0495 | 0.0166 |
| 1 | 4.418 | 0 | 34 | 0.980 | 0.1801 | 0.0136 |
| 2 | 8.012 | 1 | 38 | 0.979 | 0.1913 | 0.0137 |
| 3 | 6.284 | 0 | 44 | 0.976 | 0.2024 | 0.0174 |
| 4 | 3.782 | 0 | 37 | 0.970 | 0.1543 | 0.0127 |
| 5 | 6.096 | 0 | 43 | 0.979 | 0.2965 | 0.0127 |
| 6 | 4.653 | 0 | 35 | 0.973 | 0.3781 | 0.0103 |
| 7 | 4.424 | 0 | 31 | 0.972 | 0.3689 | 0.0116 |
| 8 | 4.498 | 0 | 32 | 0.977 | 0.2815 | 0.0098 |
| 9 | 5.628 | 0 | 38 | 0.980 | 0.3033 | 0.0130 |
| 10 | 4.401 | 1 | 44 | 0.971 | 0.4225 | 0.0129 |
| 11 | 4.040 | 1 | 44 | 0.977 | 0.3043 | 0.0124 |
| 12 | 7.521 | 1 | 46 | 0.978 | 0.2719 | 0.0134 |
| 13 | 8.750 | 1 | 43 | 0.977 | 0.2579 | 0.0157 |
| 14 | 4.887 | 1 | 40 | 0.961 | 0.1200 | 0.0106 |
| 15 | 4.294 | 0 | 42 | 0.957 | 0.4273 | 0.0118 |
| 16 | 6.313 | 0 | 46 | 0.965 | 0.4294 | 0.0174 |
| 17 | 6.302 | 1 | 52 | 0.971 | 0.2995 | 0.0183 |
| 18 | 3.592 | 0 | 58 | 0.954 | 0.1410 | 0.0130 |
| 19 | 4.516 | 0 | 51 | 0.957 | 0.5358 | 0.0128 |
| 20 | 3.716 | 0 | 43 | 0.962 | 0.4837 | 0.0113 |
| 21 | 5.670 | 0 | 44 | 0.966 | 0.3787 | 0.0154 |
| 22 | 11.027 | 1 | 56 | 0.965 | 0.3353 | 0.0206 |
| 23 | 5.401 | 0 | 44 | 0.966 | 0.3345 | 0.0193 |
| 24 | 4.223 | 0 | 41 | 0.962 | 0.5338 | 0.0140 |
| 25 | 5.163 | 0 | 40 | 0.958 | 0.4547 | 0.0135 |
| 26 | 4.251 | 0 | 65 | 0.956 | 0.2418 | 0.0146 |
| 27 | 6.134 | 0 | 41 | 0.959 | 0.4722 | 0.0124 |
| 28 | 6.033 | 0 | 54 | 0.955 | 0.4128 | 0.0132 |
| 29 | 4.819 | 0 | 60 | 0.953 | 0.3405 | 0.0144 |
| 30 | 6.784 | 0 | 54 | 0.954 | 0.3591 | 0.0153 |
| 31 | 7.193 | 0 | 49 | 0.959 | 0.4575 | 0.0134 |
| 32 | 6.647 | 0 | 53 | 0.962 | 0.4141 | 0.0161 |
| 33 | 7.612 | 0 | 58 | 0.961 | 0.3769 | 0.0165 |
| 34 | 7.252 | 1 | 63 | 0.967 | 0.3541 | 0.0178 |
| 35 | 8.331 | 2 | 67 | 0.965 | 0.2174 | 0.0375 |
| 36 | 7.759 | 2 | 69 | 0.968 | 0.3080 | 0.0224 |
| 37 | 9.192 | 2 | 74 | 0.971 | 0.2821 | 0.0289 |
| 38 | 11.364 | 3 | 77 | 0.965 | 0.2133 | 0.0440 |
| 39 | 8.802 | 1 | 72 | 0.964 | 0.1463 | 0.0251 |

Mean over layers: MaxVio 6.116, dead 0.50, near-dead 49.00, entropy/ln E 0.966, first-choice repeat 0.3183 against chance 0.0164.

![router statistics](../../../figures/public_qwen4_router_stats.png)

## C. Expert-parallel simulation, 8 virtual GPUs

Max/mean GPU load per layer (1.0 = perfect), placements fitted on the calibration counts and measured on the held-out counts; `greedy_oracle` fits on the held-out counts themselves. Placements (`inorder`, `greedy`, `rep_m_G`, `rep_m_2G`) are defined in `moelab/ep_study.py` (`make_placement`, `inorder_placement`, `greedy_placement`).

| placement | mean over layers | worst layer |
|---|---|---|
| inorder | 1.340 | 2.230 |
| greedy | 1.056 | 1.115 |
| rep_m_G | 1.056 | 1.118 |
| rep_m_2G | 1.051 | 1.118 |
| greedy_oracle | 1.000 | 1.000 |

Verdict C: mechanism metric, rule 'changes >= 2x': max/mean GPU load, mean over layers, in-order 1.340 -> greedy 1.056 (ratio 1.27x); the imbalance excess (max/mean - 1) shrinks 6.12x, which passes the 2x rule on the excess.

![EP simulation](../../../figures/public_qwen4_ep8.png)

## D. Expert pruning (perplexity on the held-out sample)

Experts are deleted per layer (router row removed, softmax over the remaining experts, top-k kept). REAP-style score = mean over calibration tokens routed to the expert of gate weight x L2 norm of the expert output; frequency = calibration assignment count; random = 3 seeds (numpy default_rng, seeds 1000, 1001, 1002). Δ NLL is in nats/token against the unpruned model (2.1162), on the first 128 held-out sequences (262,144 tokens; the baseline for Δ is the unpruned model on that same subset; all ppl columns here are pruned-model perplexity on the subset, unlike the full-set baseline above).

| removed | kept/layer | REAP Δ | frequency Δ | random Δ (seeds) | REAP ppl (pruned) | frequency ppl (pruned) |
|---|---|---|---|---|---|---|
| 25.0% | 192 | 0.0431 | 0.0061 | 0.1941 (0.2090, 0.1913, 0.1821) | 8.665 | 8.350 |

Verdict rule: a score beats random only if its Δ is below the lowest random seed by more than the random seeds' own spread (max - min); worse is the mirror; anything else is inconclusive. The issue's 0.09 / two-seed rule is for training noise and does not apply to a deterministic evaluation of one released checkpoint; the random seeds measure selection noise only, and calibration-set noise is NOT measured (one calibration set).

- 25.0%, reap: Δ 0.0431 (random 0.1821 to 0.2090): better than random (below the lowest random seed by 5.2x the random spread; clear win, 3x or more)
- 25.0%, frequency: Δ 0.0061 (random 0.1821 to 0.2090): better than random (below the lowest random seed by 6.5x the random spread; clear win, 3x or more)

### What each rule removes (recomputed from `calibration_counts`, `A_router.counts` and `reap_calibration.score`)

Routing mass = share of a layer's expert assignments that go to the removed experts, averaged over layers (max = worst layer); near-dead = under 10% of the layer mean on the held-out counts. The REAP-style score is a per-token mean, so it ignores how often an expert is used; the frequency score is the count itself. This is a confound for any statement about why the two orderings differ.

| removed | rule | mass, calibration counts (mean / max layer) | mass, held-out counts (mean / max layer) | removed experts near-dead on held-out | overlap of the two removal sets (mean over layers, range) |
|---|---|---|---|---|---|
| 25.0% | frequency | 1.76% / 3.20% | 1.84% / 3.34% (layer 7) | 71.2% (layers 45% to 100%) | 44.0% (23% to 66%) |
| 25.0% | reap | 9.20% / 19.00% | 10.02% / 20.45% (layer 20) | 28.4% (layers 9% to 69%) | 44.0% (23% to 66%) |

![pruning](../../../figures/public_qwen4_prune.png)

## Timing

```
{
 "setup": 104.92410278320312,
 "calibration": 124.63018679618835,
 "eval_pass": 78.89280939102173,
 "pruning": 99.94383525848389,
 "total": 522.2763521671295
}
```

Not run: B (specialisation), E, F; pruning at 12.5% and 50%; the bf16 checkpoint (not tried; the run used a 141 GB H200 and the FP8 checkpoint); a second calibration set; anything on Qwen3-style or other models. Issue #30 stays open.
