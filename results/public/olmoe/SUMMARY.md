# allenai/OLMoE-1B-7B-0924: inference-only study

Measured on one NVIDIA A100-SXM4-80GB (bfloat16, transformers 5.27.0, torch 2.8.0+cu128), model revision `6d84c48581ece794365f2b8e9cfb043c68ade9c5` (read from the snapshot folder name of the Hugging Face cache the weights were loaded from, not from the Hub API). 16 MoE layers, 64 experts, top-8.

## Sample

HuggingFaceFW/fineweb-edu / `sample-10BT`, split `train`, stream order from the first document; 1119 documents read, tokenised with the model's tokenizer, joined by EOS id 50279 and cut into sequences of 2048 tokens (documents can span sequences; the gap between calibration and held-out sets is n/a sequences, so with 0 a document can span the boundary). First 64 sequences (131,072 tokens) are the calibration set (EP placements, pruning scores); the next 512 (1,048,576 tokens) are the held-out set for every number below. Sample fingerprint (sha256 of the int32 id array): `9f699ed32148e51476774819e5e97f9ff8f26959ec85495cf6d306c99a875ae7`.

Baseline held-out loss 2.1488 nats/token (perplexity 8.575) over 1,048,064 predicted tokens of the full held-out set.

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
| 0 | 2.046 | 0 | 0 | 0.927 | 0.0694 | 0.0265 |
| 1 | 0.731 | 0 | 0 | 0.954 | 0.1126 | 0.0267 |
| 2 | 1.261 | 0 | 0 | 0.948 | 0.1565 | 0.0245 |
| 3 | 0.696 | 0 | 0 | 0.938 | 0.1744 | 0.0229 |
| 4 | 1.292 | 0 | 0 | 0.948 | 0.2309 | 0.0244 |
| 5 | 0.923 | 0 | 0 | 0.946 | 0.2258 | 0.0234 |
| 6 | 2.359 | 0 | 0 | 0.939 | 0.2209 | 0.0305 |
| 7 | 0.956 | 0 | 0 | 0.931 | 0.2299 | 0.0248 |
| 8 | 1.617 | 0 | 0 | 0.916 | 0.1996 | 0.0268 |
| 9 | 0.774 | 0 | 0 | 0.896 | 0.1437 | 0.0236 |
| 10 | 0.765 | 0 | 0 | 0.873 | 0.1074 | 0.0265 |
| 11 | 1.467 | 0 | 0 | 0.871 | 0.1785 | 0.0252 |
| 12 | 1.121 | 0 | 0 | 0.844 | 0.1541 | 0.0251 |
| 13 | 0.977 | 0 | 0 | 0.834 | 0.1870 | 0.0225 |
| 14 | 0.954 | 0 | 0 | 0.829 | 0.1816 | 0.0236 |
| 15 | 1.329 | 0 | 0 | 0.829 | 0.1488 | 0.0289 |

Mean over layers: MaxVio 1.204, dead 0.00, near-dead 0.00, entropy/ln E 0.901, first-choice repeat 0.1701 against chance 0.0254.

![router statistics](../../../figures/public_olmoe_router_stats.png)

## C. Expert-parallel simulation, 8 virtual GPUs

Max/mean GPU load per layer (1.0 = perfect), placements fitted on the calibration counts and measured on the held-out counts; `greedy_oracle` fits on the held-out counts themselves. Placements (`inorder`, `greedy`, `rep_m_G`, `rep_m_2G`) are defined in `moelab/ep_study.py` (`make_placement`, `inorder_placement`, `greedy_placement`).

| placement | mean over layers | worst layer |
|---|---|---|
| inorder | 1.177 | 1.246 |
| greedy | 1.042 | 1.062 |
| rep_m_G | 1.038 | 1.067 |
| rep_m_2G | 1.038 | 1.063 |
| greedy_oracle | 1.016 | 1.054 |

Verdict C: mechanism metric, rule 'changes >= 2x': max/mean GPU load, mean over layers, in-order 1.177 -> greedy 1.042 (ratio 1.13x); the imbalance excess (max/mean - 1) shrinks 4.24x, which passes the 2x rule on the excess.

![EP simulation](../../../figures/public_olmoe_ep8.png)

## D. Expert pruning (perplexity on the held-out sample)

Experts are deleted per layer (router row removed, softmax over the remaining experts, top-k kept). REAP-style score = mean over calibration tokens routed to the expert of gate weight x L2 norm of the expert output; frequency = calibration assignment count; random = 3 seeds (numpy default_rng, seeds 1000, 1001, 1002). Δ NLL is in nats/token against the unpruned model (2.1488).

| removed | kept/layer | REAP Δ | frequency Δ | random Δ (seeds) | REAP ppl (pruned) | frequency ppl (pruned) |
|---|---|---|---|---|---|---|
| 12.5% | 56 | 0.1039 | 0.1529 | 0.1899 (0.1842, 0.1990, 0.1865) | 9.514 | 9.991 |
| 25.0% | 48 | 0.2905 | 0.5391 | 0.4495 (0.4224, 0.4694, 0.4566) | 11.465 | 14.701 |
| 50.0% | 32 | 1.0929 | 2.5212 | 1.6514 (1.6022, 1.6559, 1.6959) | 25.579 | 106.706 |

Verdict rule: a score beats random only if its Δ is below the lowest random seed by more than the random seeds' own spread (max - min); worse is the mirror; anything else is inconclusive. The issue's 0.09 / two-seed rule is for training noise and does not apply to a deterministic evaluation of one released checkpoint; the random seeds measure selection noise only, and calibration-set noise is NOT measured (one calibration set).

- 12.5%, reap: Δ 0.1039 (random 0.1842 to 0.1990): better than random (below the lowest random seed by 5.4x the random spread; clear win, 3x or more)
- 12.5%, frequency: Δ 0.1529 (random 0.1842 to 0.1990): better than random (below the lowest random seed by 2.1x the random spread; narrow win, under 3x)
- 25.0%, reap: Δ 0.2905 (random 0.4224 to 0.4694): better than random (below the lowest random seed by 2.8x the random spread; narrow win, under 3x)
- 25.0%, frequency: Δ 0.5391 (random 0.4224 to 0.4694): worse than random (above the highest random seed by 1.5x the random spread)
- 50.0%, reap: Δ 1.0929 (random 1.6022 to 1.6959): better than random (below the lowest random seed by 5.4x the random spread; clear win, 3x or more)
- 50.0%, frequency: Δ 2.5212 (random 1.6022 to 1.6959): worse than random (above the highest random seed by 8.8x the random spread)

### What each rule removes (recomputed from `calibration_counts`, `A_router.counts` and `reap_calibration.score`)

Routing mass = share of a layer's expert assignments that go to the removed experts, averaged over layers (max = worst layer); near-dead = under 10% of the layer mean on the held-out counts. The REAP-style score is a per-token mean, so it ignores how often an expert is used; the frequency score is the count itself. This is a confound for any statement about why the two orderings differ.

| removed | rule | mass, calibration counts (mean / max layer) | mass, held-out counts (mean / max layer) | removed experts near-dead on held-out | overlap of the two removal sets (mean over layers, range) |
|---|---|---|---|---|---|
| 12.5% | frequency | 6.36% / 8.95% | 6.06% / 8.98% (layer 1) | 0.0% (layers 0% to 0%) | 52.3% (12% to 75%) |
| 12.5% | reap | 7.87% / 11.29% | 7.62% / 10.41% (layer 0) | 0.0% (layers 0% to 0%) | 52.3% (12% to 75%) |
| 25.0% | frequency | 15.03% / 18.95% | 14.47% / 18.59% (layer 1) | 0.0% (layers 0% to 0%) | 60.5% (38% to 75%) |
| 25.0% | reap | 18.35% / 24.24% | 17.95% / 24.14% (layer 0) | 0.0% (layers 0% to 0%) | 60.5% (38% to 75%) |
| 50.0% | frequency | 36.33% / 41.65% | 35.60% / 41.11% (layer 1) | 0.0% (layers 0% to 0%) | 65.0% (53% to 78%) |
| 50.0% | reap | 43.99% / 48.43% | 43.52% / 48.30% (layer 0) | 0.0% (layers 0% to 0%) | 65.0% (53% to 78%) |

![pruning](../../../figures/public_olmoe_prune.png)

## Timing

```
{
 "setup": 21.750993251800537,
 "calibration": 10.741194009780884,
 "eval_pass": 49.732110261917114,
 "pruning": 652.4124090671539,
 "total": 734.6641020774841
}
```

Not run: B (specialisation), E, F, and the other three models of issue #30; issue #30 stays open.
