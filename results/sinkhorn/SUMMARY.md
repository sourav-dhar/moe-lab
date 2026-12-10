# Sinkhorn routing: follow-up measurements (issue #12)

Arms `rt-sinkhorn`, `rt-sinkhorn-s1` (30M tokens, H100). Raw data: `sinkhorn_evalpath.json`, `sinkhorn_ab.json`; code: `tools/modal_sinkhorn.py`.

**Headline: the balance Sinkhorn reaches in training does not carry to inference.** The deployed router (plain top-k, no Sinkhorn) is about 2.6x and 2.9x *less* balanced than the softmax + aux baseline and leaves 4 and 2 experts dead. The training-time selection is also non-causal: it sees the whole batch, future tokens included. Loss is inconclusive against both baselines. Single-seed pairs, 30M tokens.

## 1. Which router the MaxVio comes from
The MaxVio reported for the training runs (0.533 / 0.519 in the PR; final logged points 0.559 / 0.526) is the **training-path** router:
Sinkhorn sees the whole batch, future tokens included, and is never used at inference. Inference uses plain top-k on the raw scores.
Eval-path balance, measured on 196,608 held-out tokens (192 x 1024), eval mode, per-layer MaxVio then mean over the 12 layers (L4 GPU):

| checkpoint | training-path MaxVio (final logged) | eval-path MaxVio mean | eval-path max layer | dead experts per layer (mean) |
|---|---|---|---|---|
| rt-sinkhorn | 0.559 | 2.291 | 4.414 | 0.33 (layers 3, 4 have 1 and 3) |
| rt-sinkhorn-s1 | 0.526 | 2.117 | 3.416 | 0.17 (2 layers with 1) |
| bal-aux-1e-3 | 0.902 | 0.898 | 3.654 | 0 |
| bal-aux-1e-3-s1 | 0.730 | 0.739 | 2.524 | 0 |

(For the aux-loss baselines the two paths are the same router, so the numbers agree up to batch size: 32,768 tokens in training, 196,608 here.)
**The Sinkhorn arms are 2.6x (seed 0) and 2.9x (seed 1) *less* balanced than the aux baseline on the path that serves traffic** (2.291 / 0.898 and 2.117 / 0.739; dead experts 4 and 2 against 0). The training-path improvement does not carry over to inference, and a few experts die on the eval path.

## 2. Step-time overhead (same host A/B)
The earlier "no overhead visible" claim is replaced by this A/B: baselines ran at different tok/s (62k to 163k), so throughputs are not comparable across runs.
One H100 container, one model (`rt-sinkhorn` config, random tokens, 32,768 tokens/step), alternating 100 steps each with `sinkhorn_iters=8` and `=0`, 3 repeats (order flipped on odd repeats):

| | repeat 1 | repeat 2 | repeat 3 |
|---|---|---|---|
| iters=8, s/step | 0.2040 | 0.1979 | 0.1948 |
| iters=0, s/step | 0.2280 | 0.2325 | 0.2348 |
| ratio 8/0 | 0.895 | 0.851 | 0.830 |

Mean ratio 0.858: no slowdown from the 8 iterations was measured; the iters=8 step was shorter in all three repeats. One untested explanation is that more even expert loads shorten the batched expert matmuls (backend `bmm`); this used random tokens and an untrained router, so it says nothing about trained-router speed, and it is one host and one model.

## 3. Loss and verdict
Val minus final train loss: Sinkhorn 0.099 / 0.085 against 0.054 to 0.056 for bal-aux-1e-3 and bal-bias (both seeds). The eval router differs from the training router, so this is a train/eval mismatch cost: train losses are not comparable across arms, and val loss measures a router the model was not trained with.

- Mechanism: the training-path MaxVio (0.533 / 0.519) is lower than bal-bias (1.215 / 1.707) by 2.28x / 3.29x, recomputed from the run files, and the router that produced it is non-causal. The comparison also changes the score function (softmax vs sigmoid), and the figure is training-path only. On the eval path, which is what serves traffic, the Sinkhorn arms are worse than bal-aux-1e-3 (table above).
- Loss: inconclusive against both baselines. Against bal-aux-1e-3 (val 4.639 / 4.727) the differences are +0.076 / -0.062 (signs disagree); against bal-bias (4.607 / 4.597) +0.109 / +0.067 (seed 1 is under 0.09). Val 4.716 / 4.665 for Sinkhorn. The train/eval router mismatch confounds all of these.
