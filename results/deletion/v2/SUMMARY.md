# Deletion tuning on a MoE, v2 (unseen target text, paper-scale sparsity)

Checkpoint `moe-scratch` (12 layers, 64 experts, top-8). One NVIDIA L4. 400 steps, batch 24 x 1024 tokens, global grad-norm clip 1.0 on every trained arm (DT logits, FFT weights, trained-expert weights). Seed 0 only for every arm (see "what the cap lost"). Billing was not read back; the estimate from billed GPU seconds (smoke 90 s, one cancelled start 270 s, the full run about 2400 s) is about $0.65-0.70 including CPU preparation, under the $0.8 cap.

## What changed from v1

- **v1 is superseded and was a flawed design.** It tuned on data the checkpoint had already seen in pretraining (seen data, 3% deletion): DT moved the target loss by -0.008 and plateaued, so "no effect" in v1 was an artefact of the setup, not a finding. Its files stay under `seed0/` for the record.
- **Unseen target text.** v1 tuned on `train.bin`, which the checkpoint had mostly trained on. Target here: WikiText-103 (CC BY-SA 3.0; statistics only are published), tokenised with the repo's GPT-2 BPE. Train: the first 1,588 articles of the train split in file order, exactly 6,000,000 tokens (about 1.6 epochs at 400 x 24 x 1024 = 9.8M tokens). Validation: the validation then test split, 116 articles, exactly 500,000 tokens (articles disjoint from training; the last one is cut at the budget); the first 256 windows of 1025 tokens are scored. Off-domain: the first 256 windows of the repo's FineWeb-Edu held-out `val.bin`. Fingerprints (sha256 of the uint16 token bytes) in `corpus_wikitext103.json`. Base loss on the target is 4.88 against 3.96 off-domain, so the shift is real.
- **Sparsity.** eta 1/32 and the paper's 1/2048. **Caveat found in the logs:** the logit init N(+-0.03, 0.01^2) puts 0.135% of the *kept* weights below zero, so the DT hard mask starts at 0.184% deleted for eta 1/2048 (nominal 0.049%, 3.8x) and 3.25% for eta 1/32 (nominal 3.125%). At the paper's eta the init noise, not the Wanda quantile, sets the starting sparsity.
- Deviations from the paper (also in the `moelab/deletion.py` docstring): the mask learning rate of the eta 1/32 arm is 2e-3, not the paper's 5e-4 (only the eta 1/2048 arm used 5e-4; eta 1/32 at 5e-4 was not run, the budget ran out); `w_gu` (gate and up) and `w_d` masked, the paper masks the gate projection only; unstructured, issue #13 asked for neuron masking; eta 1/32 is 64x the paper's 1/2048; clip 1.0 everywhere (not stated by the paper).

## Result (seed 0; every verdict is "inconclusive (one seed)" by the repo's pass rule)

Loss delta vs base, negative is better. The pass-rule threshold is 0.09; the effects below are 7-11x that, but they are single-seed and so formally inconclusive.

| arm | removed | d target | d off-domain |
|---|---|---|---|
| one-shot Wanda, routed, eta 1/32 | 3.125% | -0.0000 | +0.0000 |
| one-shot Wanda, routed, eta 1/2048 | 0.049% | -0.0000 | +0.0001 |
| REAP whole-expert deletion, one-shot (24 of 768 experts) | 3.125% | +0.0018 | +0.0030 |
| DT eta 1/32, mask lr 2e-3 | 4.63% (init 3.25%) | -0.699 | +0.204 |
| DT eta 1/2048, mask lr 5e-4 | 1.23% (init 0.18%) | -0.663 | +0.161 |
| REAP deletion then all survivors trained, lr 5e-5 | 3.125% | -0.844 | +0.264 |
| FFT lr 2e-4 | 0 | -1.010 | +0.535 |

What this shows and what it does not:
- The v1 "no effect" was a design flaw. On unseen text DT lowers the target loss by about 0.7 (a 14% drop) with at most 4.6% of expert weights deleted, while one-shot Wanda and one-shot expert deletion at the same budget do nothing measurable (|d| <= 0.003 on both sets). DT and one-shot masking are not equivalent: the learned mask is what adapts the model.
- DT at the paper's eta 1/2048 gets nearly the same gain as eta 1/32 (-0.66 vs -0.70), starting from almost no deletion: the mask moved far from its init (1.3M kept-to-deleted and 0.12M deleted-to-kept flips, 1.23% deleted at the end). The gain is not a property of the Wanda init sparsity.
- Off-domain loss rises with every trained arm (+0.16 to +0.54; +0.160 for DT at eta 1/2048): this is domain adaptation with forgetting, not a free gain. DT forgets the least per unit of target gain among the trained arms (off-domain cost per unit target gain: DT 0.29 / 0.24, trained-expert 0.31, FFT 0.53), single seed.
- The trained-expert and FFT arms used different learning rates (5e-5 and 2e-4) and were still improving at step 400, while DT had stopped at about step 100. These runs therefore do not rank DT against FFT or trained expert deletion: a like-for-like learning-rate sweep for FFT and trained-expert was cut by the cap (FFT 5e-5 not run).
- Optimisation-artefact hypothesis: **the dynamics log confirms the plateau.** The share of logits still in the trainable band |alpha G| < 5 falls from 1.00 (step 0) to 0.011 at step 100 and 0.000 at step 200 (eta 1/32, mask lr 2e-3), and the effective gradient scale (mean alpha sigma'(alpha G)) from 0.25 to 0.19, 0.0095, 0.0003; for eta 1/2048 / lr 5e-4 the share is 0.035 at step 100 and 0.007 at 200. The hard-mask eval loss is flat from step 200 (4.178) for lr 2e-3. So the alpha ramp 1e2 to 1e3 freezes the mask after roughly 100-200 steps in both regimes. Not tested: whether a gentler alpha ramp, or mask lr 5e-4 at eta 1/32 (that arm was cut), changes the final loss; the plateau is confirmed, its cost is not measured.
- Routed vs router-blind masks: Jaccard of the deleted sets is 0.84 (eta 1/32) and 0.83 (eta 1/2048): about 16% of one-shot Wanda deletions depend on calibrating by routed tokens. The blind arm itself was not trained in v2.
- The deleted fraction correlates with target expert load (mean per-layer Spearman 0.47 at eta 1/32, 0.42 at 1/2048).

## What the cap lost

Not run: DT eta 1/32 at mask lr 5e-4 (the direct test of the lr artefact), FFT lr 5e-5, and every seed 1 replicate. Everything above is therefore one seed, and no arm can carry a pass-rule verdict. A hit-the-cap outcome could show: the effect sizes are far above the 0.09 seed-noise scale, one-shot masking does nothing at these budgets, the mask saturates early. It could not show: seed variance, a ranking among DT, FFT and trained expert deletion (learning rates differ), the effect of the mask learning rate, or anything about router-blind training.

## Files

`*.json`: one per arm (per-eval history with mask dynamics at steps 0/100/200/300/400, cfg, GPU, wall time, peak memory); `corpus_wikitext103.json`: corpus split and fingerprint. Code: PR #69, `tools/modal_deletion_v2.py`; tables regenerate with `tools/deletion_v2_report.py`.

## Generated tables


Base: target (WikiText-103 held-out) 4.8765, off-domain (FineWeb-Edu val) 3.9649.

## Arms (delta vs base; negative = better)

| arm | seeds | removed | d target | d off-domain | verdict (target) |
|---|---|---|---|---|---|
| dt_e2048_mlr5e-4 | 1 | 1.2311% | -0.6631 | +0.1605 | inconclusive (one seed) |
| dt_e32_mlr2e-3 | 1 | 4.6272% | -0.6988 | +0.2038 | inconclusive (one seed) |
| expert_reap_oneshot | 1 | 3.1250% | +0.0018 | +0.0030 | inconclusive (one seed) |
| expert_reap_trained_lr5e-5 | 1 | 3.1250% | -0.8437 | +0.2640 | inconclusive (one seed) |
| fft_lr2e-4 | 1 | - | -1.0097 | +0.5352 | inconclusive (one seed) |
| wanda_e2048 | 1 | 0.0488% | -0.0000 | +0.0001 | inconclusive (one seed) |
| wanda_e32 | 1 | 3.1250% | -0.0000 | +0.0000 | inconclusive (one seed) |

## Mask dynamics (deletion-tuning arms)

| arm | step | alpha | flips 1->0 | flips 0->1 | mean abs dlogit | share |alpha G|<5 | deleted | eff. grad scale |
|---|---|---|---|---|---|---|---|---|
| dt_e2048_mlr5e-4_s0 | 0 | 1 | 0 | 0 | 0.00e+00 | 1.000 | 0.00184 | 0.25 |
| dt_e2048_mlr5e-4_s0 | 100 | 323 | 1017082 | 115063 | 8.50e-03 | 0.035 | 0.00980 | 0.791 |
| dt_e2048_mlr5e-4_s0 | 200 | 548 | 1248403 | 119012 | 8.57e-03 | 0.007 | 0.01181 | 0.203 |
| dt_e2048_mlr5e-4_s0 | 300 | 773 | 1294400 | 119592 | 8.58e-03 | 0.001 | 0.01221 | 0.0457 |
| dt_e2048_mlr5e-4_s0 | 400 | 1000 | 1305831 | 119706 | 8.58e-03 | 0.000 | 0.01231 | 0.0103 |
| dt_e32_mlr2e-3_s0 | 0 | 1 | 0 | 0 | 0.00e+00 | 1.000 | 0.03252 | 0.25 |
| dt_e32_mlr2e-3_s0 | 100 | 323 | 1957083 | 415650 | 2.15e-02 | 0.011 | 0.04613 | 0.186 |
| dt_e32_mlr2e-3_s0 | 200 | 548 | 2000574 | 442792 | 2.16e-02 | 0.000 | 0.04627 | 0.00949 |
| dt_e32_mlr2e-3_s0 | 300 | 773 | 2003795 | 445840 | 2.16e-02 | 0.000 | 0.04627 | 0.00116 |
| dt_e32_mlr2e-3_s0 | 400 | 1000 | 2004049 | 446289 | 2.16e-02 | 0.000 | 0.04627 | 0.000305 |

## Jaccard of deleted sets, routed vs router-blind Wanda masks

- dt_e2048_mlr5e-4_s0: 0.8305
- dt_e32_mlr2e-3_s0: 0.8408

