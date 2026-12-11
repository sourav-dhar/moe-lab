# Digest 02: router scoring, routing strategy, load balancing
Source: HF "Ultimate MoE Training Handbook", ch. 3, sections 3.0-3.3 (`references/hf-moe-blogpost-md/3-anatomy-of-moe-training.md`, lines 1-570). All text below is paraphrase. "Figure only" = interactive figure, no number in the text. Footnote numbers ([^N]) are not resolvable in the markdown (no footnote bodies in the file), so arXiv ids in section 8 come from my memory and are flagged.

Their reference run: Megatron, 64 experts, top-8, several GPUs, TFLOP/s as speed metric. Ours (moe-lab): 12L x384, 64x128 top-8, 30M tokens, 1 H100, tokens/s, loss noise 0.03-0.09 between seeds.

---
## 1. Per-subsection summary

### 3.0 Monitoring
- Turn on once: `--moe-per-layer-logging` (per-layer router losses), `--save-tokens-per-expert-interval` (tokens per expert per layer, feeds MaxVio), `--log-throughput`, `--log-params-norm`, `--log-num-zeros-in-grad`, `--log-max-attention-logit`, NaN check.
- Bounded captures: routing trace (which experts each token chose, optionally logits; needs CUDA graphs off, bound by max iterations) and an activation dump (per-expert activation norms, for 3.4).
- Conclusion: decide metrics before changing settings; each section later names the signal for its failure mode.

### 3.1 Router scoring
Four knobs between logits and mixing weights: gating function, output scale, sharpness, precision. Only precision (and a bias/group-limited routing interaction) changes which experts win.
- **Gating function.** softmax / sigmoid / sqrt(softplus) rank experts identically; they differ in weight given to each chosen expert. Softmax: top expert's weight keeps growing with confidence. Sigmoid saturates, so chosen experts end up with equal weights when all logits are large positive. sqrt(softplus) sits between (ratio of two weights tends to sqrt of ratio of logits at large scale). DeepSeek-V4 moved from sigmoid to sqrt(softplus). Bias-selection (3.3) adds the bias to the *scores*, so the gating function changes how far a bias moves an expert; Megatron refuses expert bias with softmax. Wang et al. say softmax normalisation makes pairwise gaps depend on all other experts, so the bias is harder to tune, yet they did balance a softmax router with it. Aux loss works with all three. Rule: sigmoid/sqrt(softplus) with bias, otherwise softmax. Watch: top expert's weight and routing entropy per layer.
- **Output scale.** (a) Renormalise the k chosen weights to sum 1: without it the layer output size follows the top-k probability mass per token. Krajewski et al.: validation loss 2.219 -> 2.183 at granularity 8 (8x smaller, 8x more experts, 8x larger k, same params/FLOPs). Softmax at top-1 needs the "pre-softmax" (no renormalisation) option or gradient is zero. (b) Routed scaling factor: output RMS is one expert's RMS if all weight on one expert, 1/sqrt(k) of it if equal weights on k uncorrelated experts of equal RMS, so factor ~sqrt(k) restores it. Shipped values: DeepSeek-V3 2.5 at k=8, Kimi K2 2.827 (~sqrt 8), GLM-5.3 2.5, Step-5-Preview 3.0 at k=8, DeepSeek-V4.1-Flash 1.5 at k=6 (sqrt k=2.45), MiMo none at k=8, Qwen3.8-Flash-Next none at k=10, Kimi K3 1.0 at k=16 of 896 (sqrt=4). Only GLM and Step stay near sqrt(k) among the ten models tabulated. Scaling the routed output also shifts its weight against a shared expert. Llama 4 scales the expert *input* by sigmoid score at top-1 (output shrinks ~ score^2). Watch: per-token routed-output size sqrt(sum w^2). Verdict: keep renormalisation at k>1; scaling factor has no settled value.
- **Sharpness.** Linear softmax router sharpens as token norm or router weights grow. Options: logit soft-capping (Grok 2 cap 30, no renormalisation; only bites near the cap), router-input normalisation (Gemma 4: RMSNorm, learned scale, 1/sqrt d; ablated only together with expert embeddings), gating logit normalisation (standardise logits across experts; Skywork-MoE used it against a flat gate; training loss "moderately lower", no number in text). Flat gate symptom: Max1/Max2 (top weight / second weight) falls toward 1. Megatron has only multiplicative input jitter (Switch-style). Verdict: if gate goes flat use gating logit normalisation.
- **Precision.** bf16 can round near-tied logits and change winners; top-k tie order unspecified. Their simulation (64 experts, top-8, shared upward offset): rising offset -> more tokens routed differently from fp32; with z-loss the 8th logit ends ~-2.2, without ~+3.6 (8th logit sits ~3.5 below logsumexp), bf16 flips about equally often in both because grid spacing is same size at those magnitudes; fp32 router has none (fp32 is 65,536x finer). Evidence for fp32 is stability: Switch (bf16 router diverged, fp32 router trained at bf16 speed), ST-MoE (z-loss kept every run stable). Only 2 of 10 reports state training router precision; 5 of 10 run router matmul in bf16 in inference code. Their own run logged z-loss/coeff = 20.9, i.e. RMS logsumexp ~4.6. Rule: always fp32 router; add z-loss 1e-3 (ST-MoE) to a softmax router whose logits drift; DeepSeek-V3 report never mentions z-loss for its sigmoid router.

### 3.2 Routing strategy
- **Who selects.** Token choice (default): loads skew. Expert choice (Zhou et al.): perfectly even load, but whether a token gets an expert depends on later tokens (future leakage; train/inference mismatch). Expert threshold: cutoffs from earlier batches, near-even load, no leakage, variable experts per token; in a 575M model loss 2.844 vs about 2.89 for token choice, with or without balancing. Megatron trains token choice only. MaxVio = (max load - mean)/mean, 0 even, 1 = busiest gets 2x mean (Wang et al. definition).
- **Hash layers.** DeepSeek-V4-Pro: first 3 MoE layers use fixed token-id -> experts table, router only supplies weights; V4.1-Flash dropped hash routing and kept Engram (hashed 2-4-gram embedding lookup) at 2 layers. Hash layers matched Switch and BASE up to 4.5B (Roller). Clark et al.: with a single MoE layer hash was best of the routing methods compared, but stopped improving as more layers were MoE, learned router kept improving. No bias can rebalance a hash table. Roller on table construction: random table ~ greedy frequency-balanced table on perplexity (latter better balanced); clustering embeddings clearly worse. Their own probe: DeepSeek's table spreads frequent tokens no better than random. Megatron: `--moe-num-hash-layers`, default placeholder is round-robin (token_id + j) mod E. Rule: only to reproduce V4; use fixed or frequency-balanced table; check tokens/expert in hash layers vs learned layers.

### 3.3 Load balancing
- **Cost of imbalance.** Same model, three routings, one run each: forced-even (random logits, `--moe-router-force-load-balancing`) 149.4 TFLOP/s (best case, control only). Forced-biased worst end 100.5 TFLOP/s, MaxVio 7 (busiest expert got every token = max possible at top-8 of 64); busiest *GPU* only ~2x mean because the hot experts spread over GPUs. Fresh learned router: first 40 iterations as slow as the worst forced case; aux 1e-3 learned router reached 125 TFLOP/s by iteration 120. Headline: forced-even ~1.5x faster at init. Mechanism: all-to-all waits for GPU with most tokens; GPU load is sum over its experts. DeepSeekMoE device-level loss pools each GPU's experts (device 0.05 vs expert 0.003 in DeepSeek-V2); toy: device loss pulls router less but within-GPU experts stay uneven. DeepSeek-V3 dropped device loss. DeepSeek-V4.1-Flash serving: slowest GPU <= 1.09x mean.
- **Aux loss.** coeff * E * sum_i f_i P_i (per micro-batch). Numbers: Yuan3.0 (10B, DeepSeek-V3 sequence-wise loss): test loss rises with coeff from 1e-3 to 0.1; 1e-4 slightly better than no aux but busiest expert in a layer ~13.6x the least used. Wang et al. (1B, 64 routed, top-6, validation set): aux 1e-3 MaxVio 0.72, ppl 9.56; loss-free bias MaxVio 0.04, ppl 9.50; no aux MaxVio ~5.1; aux 1e-2 MaxVio ~0.1, ppl ~9.69. Aux value can look perfectly balanced with flat router probabilities while load is skewed (Sigma-MoE-Tiny lower layers). Motif 3: first MoE layers more imbalance-prone, given larger aux weights. Rule: aux_loss ~1e-3 first; raise if load uneven, lower if LM loss suffers.
- **Scope.** Micro-batch packed from one domain: per-micro-batch loss forces code tokens over all experts, blocks domain specialisation. Qiu et al.: domain specialisation and lower perplexity only with global-batch balance; cost: 43B model step ~6% slower (5.8% in watch table), ~1% of that from communication, rest from uneven load. Per-sequence: tightest (DeepSeek-V2-Lite expert-level loss per sequence; V3 keeps small one). Megatron types: `aux_loss` micro-batch, `seq_aux_loss`, `global_aux_loss`; combinable with per-type coefficients. Rule: micro-batch default; `global_aux_loss` only for domain-specialised experts.
- **Loss-free bias.** Bias added to scores for selection only; weights use unbiased scores; once per step b_i moves by fixed step (sign update). DeepSeek-V3 ablation: matches batch-wise aux in validation loss at 1B and 3B. Li et al. sweep of expert count: update 1e-3, busiest expert load grows with E, ~50x mean at 1,024 experts (~20x at 128 per watch table), aux 1e-2 alone stays under ~7x; above 128 experts bias also hurt LM quality (authors suspect step too coarse). Training-batch MaxVio from the 1B runs: ~0.72 aux 1e-3 vs ~0.1 bias. Update rules: sign (Megatron, DeepSeek-V3), linear in load error (LongCat-Flash, PID-controlled), AdamW on load error (ZAYA1-8B), centred sign (Moonlight, Trinity Mini). Mean drift of biases changes no selection (top-k shift invariant) but hurts bf16 storage (Megatron keeps fp32). Released biases: DeepSeek-V3 per-layer mean 2.2-8.0; Moonlight and ZAYA1-8B mean 0. Toy: sign and centred sign balance equally well. Sequence level: batch-wide bias can leave single sequences piled up; DeepSeek-V3 adds sequence-wise aux 1e-4; Chang's causal bias (per-sequence, built from already-routed tokens, resets each sequence) evidence is small scale (nanochat, TinyStories), sends more picks outside router's own top-k. Modality: one bias per modality (DeepSeek-V4.1-Flash, update speed 0.001) vs shared (DeepSeek-VL2, Kimi-VL); split balances each modality but pushes against image specialisation. Rule: use when balancer must barely pull on LM loss, sigmoid scores, tune step to E.
- **Quantile balancing.** Solve for the bias from the batch: each expert's bias = score only its target share of tokens beats; average over micro-batches, optional EMA. Jin et al. (19B, 768 experts): balanced sooner than sign update at about same LM loss, average MaxVio halved, last-1k-steps MaxVio slightly higher. Cost: extra per-expert top-k over micro-batch tokens. Kimi K3 uses it with a global histogram (896 experts); left sign update because balancing got harder at that count (K2 used sign). Neitemeier et al. (7.5B, one seed): rank-averaged quantile global MaxVio 0.92 but worst-layer local (EP micro-batch) MaxVio 5.96 (~7x fair share); exact global quantile lowered both; local MaxVio read as dispatch-cost proxy. Their five-way, one seed, same model, median of last 20 of 120 iterations: quantile 139 TFLOP/s, aux 125, bias-only (sigmoid, 1e-3) 99, quantile with EMA 0.9 121 (the fifth run is not named in text beyond "four used softmax"); quantile has highest training LM loss of the five, so speed lead is not quality. Megatron constraints: no aux loss, no router fusion, no group-limited routing; needs N*k divisible by E. Rule: use when sign-update bias balances too slowly.

---
## 2. Table of ablations / experiments in the slice

| setting varied | arms | scale | metric | result | their verdict | sec |
|---|---|---|---|---|---|---|
| renormalise top-k | with vs without | Krajewski et al., granularity 8 (size not in text) | val loss | 2.183 vs 2.219 | keep renormalisation | 3.1 |
| gating logit normalisation | with vs without | Skywork-MoE | train loss, Max1/Max2 | "moderately lower" (figure/ no number) | fixes flat gate | 3.1 |
| router precision | bf16 vs fp32 | Switch Transformer | divergence | bf16 diverged; fp32 at bf16 speed | always fp32 | 3.1 |
| z-loss | with vs without | ST-MoE | stability | with z-loss all runs stable | add 1e-3 on softmax | 3.1 |
| bf16 flips (toy sim, not training) | bf16/fp32 x z-loss on/off | 64E top-8 synthetic | tokens with different experts | 8th logit -2.2 (z) vs +3.6; flips similar; fp32 zero | fp32 router | 3.1 |
| expert threshold vs token choice | 2 routings x balanced/unbalanced | 575M | loss | 2.844 vs ~2.89 | threshold better, variable k | 3.2 |
| hash vs Switch / BASE | hash, Switch, BASE | up to 4.5B (Roller) | perplexity | hash matched | no need to learn selection at few layers | 3.2 |
| number of MoE layers x routing | hash vs learned etc. | Clark et al. | loss | hash best at 1 MoE layer, stops improving with more; learned keeps improving | hash scales worse | 3.2 |
| hash table construction | random / frequency-greedy / embedding clustering | Roller | perplexity, balance | random ~ greedy; clustering clearly worse; greedy better balanced | use fixed or frequency-balanced | 3.2 |
| forced routing dial | forced-even; forced-biased dial; learned router | their Megatron model, 1 seed | TFLOP/s | 149.4; worst 100.5 (MaxVio 7); learned starts at worst, 125 by iter 120 (aux 1e-3) | even load ~1.5x faster at init; control only | 3.3 |
| device vs expert balance loss | DeepSeekMoE coeffs | DeepSeek-V2 | coefficients | device 0.05, expert 0.003 | device loss cheaper on quality | 3.3 |
| aux coeff sweep | 1e-4, 1e-3, 1e-2, 0.1 (sequence-wise) | Yuan3.0, 10B | test loss, max/min load | loss rises 1e-3 -> 0.1; 1e-4 slightly better than none, 13.6x skew | tradeoff, tune coeff | 3.3 |
| aux vs bias | aux 1e-3 / aux 1e-2 / none / bias | Wang, 1B, 64E top-6 | val MaxVio, ppl | 0.72/9.56; ~0.1/~9.69; ~5.1; 0.04/9.50 | bias better balance and ppl | 3.3 |
| training-batch MaxVio | aux 1e-3 vs bias | same 1B | MaxVio | ~0.72 vs ~0.1 | bias balances more | 3.3 |
| bias vs batch-wise aux | bias vs aux | DeepSeek-V3, 1B and 3B | val loss | matched | bias = no-gradient balancer | 3.3 |
| bias step vs expert count | bias 1e-3 vs aux 1e-2, E up to 1,024 | Li et al., small MoEs | max/mean load | bias ~50x at 1,024 (~20x at 128); aux 1e-2 <~7x; quality hurt above 128 | step must suit E | 3.3 |
| balance scope | micro-batch vs global-batch | Qiu et al., 43B | specialisation, ppl, step time | specialisation + lower ppl only global; +5.8% step | global only for specialisation | 3.3 |
| quantile vs sign bias | quantile / sign | Jin, 19B, 768E | MaxVio, loss | ~half average MaxVio, same loss, slightly higher late MaxVio | quantile balances faster | 3.3 |
| global vs local MaxVio | rank-averaged vs exact global quantile | Neitemeier, 7.5B, 1 seed | MaxVio | 0.92 global; 5.96 local worst layer; exact lowered both | beware hidden local imbalance | 3.3 |
| five balancers | quantile / quantile EMA0.9 / aux / bias-only (+1 unnamed) | their 120-iter runs, 1 seed | median TFLOP/s last 20 its | 139 / 121 / 125 / 99 | quantile fastest, highest train loss | 3.3 |
| quantile EMA | stronger smoothing | Jin | steadiness vs lag | steadier between checkpoints, slower early correction | trade off | 3.3 |

---
## 3. Formulas (precise)

Notation: x token, W_r router, l = W_r x in R^E, E experts, k chosen, N tokens in the scope, T_i = #assignments to expert i.
- Scores: softmax s_i = exp(l_i)/sum_j exp(l_j); sigmoid s_i = 1/(1+exp(-l_i)); sqrt-softplus s_i = sqrt(log(1+exp(l_i))).
- Softmax placement (Megatron): pre-softmax = softmax over all E then top-k (weights sum <1 unless renormalised); post-softmax = top-k logits then softmax over those k (sums to 1).
- Renormalisation (k>1): w_i = s_i / (sum_{j in TopK} s_j + 1e-20). Routed scaling: w_i <- gamma * w_i.
- Layer: y = sum_{i in TopK} w_i E_i(x) (+ shared). Output size per token ~ sqrt(sum_i w_i^2) (RMS proxy). Equal weights on k uncorrelated equal-RMS experts: RMS = 1/sqrt(k) of one expert, so gamma ~ sqrt(k).
- Bias selection: top-k taken on s_i + b_i; weights use s_i alone (renormalised over the chosen). Applies to sigmoid/sqrt-softplus.
- z-loss: L_z = c_z * mean_tokens (logsumexp(l))^2; ST-MoE c_z = 1e-3. Logged value/c_z has square root = RMS logsumexp (20.9 -> ~4.6).
- Aux (Switch form, Megatron): L_aux = c * E / (k * N^2) * sum_i (sum_t s_{t,i}) * T_i, i.e. c*E*sum_i f_i P_i with f_i = T_i/(k N), P_i = mean score (probabilities normalised for sigmoid in our code; Megatron uses scores for aux).
- Scopes: micro-batch (N = micro-batch tokens), sequence-wise (loss per sequence, averaged), global-batch (T_i accumulated over micro-batches of the global batch and ga_steps, loss on the running average).
- Sequence-wise aux next to bias (DeepSeek-V3): alpha = 1e-4.
- Device-level loss (DeepSeekMoE): f and P pooled over the experts on each device, then the same sum over devices; coefficients device 0.05, expert 0.003 (V2).
- MaxVio = (max_i T_i - mean T) / mean T. Local MaxVio: same per micro-batch / EP rank. Per-sequence MaxVio from routing trace.
- Sign bias update (every step, global counts): b_i <- b_i + u * sign((total - E * T_i)/E), i.e. sign(mean - T_i); u = update rate (1e-3 default; V4.1-Flash 0.001). Centred: subtract mean of steps. Linear: step proportional to (mean - T_i) (LongCat; target loads from compute budget). AdamW: feed the load error to Adam (ZAYA1-8B). Bias kept in fp32, counts int64.
- Causal sequence bias (Chang): per sequence, reset at start; after each token, lower b for the chosen experts and raise for the others, so b_i tracks (picks so far - k/N per token share). Exact step size not in text.
- Quantile balancing: per micro-batch, alpha_t = (k+1)-th largest of (s_t - beta) over experts (token's selection threshold); beta_i^local = (col_target+1)-th largest over tokens of (s_{t,i} - alpha_t), col_target = N*k/E; average beta over data-parallel ranks, then beta <- ema*beta_old + (1-ema)*beta_avg, re-centre to mean 0. Selection = top-k of (s - beta). Needs N*k % E == 0.
- Expert threshold / expert choice: expert choice = each expert takes its top (N*k/E) tokens by score; threshold = fixed per-expert cutoff estimated from earlier batches (formula not given in text).
- Gating logit normalisation (Skywork): standardise logits across experts per token (mean 0, scaled spread); exact scale constant not in text. Router-input normalisation (Gemma 4): RMSNorm, learned scale, 1/sqrt(d). Soft-cap: l <- cap*tanh(l/cap), cap=30 (Grok 2, standard form; text states the cap only).
- Hash routing: experts = table[token_id] (tid2eid), weights from router scores gathered at those indices. Megatron placeholder: table[t][j] = (t + j) mod E.
- Router fp32 flip rate: share of tokens whose expert set differs between bf16-router and fp32-router on the same input and weights.

---
## 4. Rules of thumb (section ids)
- Always fp32 router (3.1). z-loss 1e-3 on softmax routers whose logits drift (3.1).
- Sigmoid or sqrt-softplus with loss-free bias; softmax otherwise (3.1, 3.3).
- Renormalise top-k at k>1; no-renorm softmax top-1 only with pre-softmax variant (3.1).
- Scaling factor: sqrt(k) restores equal-weight RMS but practice varies (1.0 to 3.0); no settled value (3.1).
- Gate too flat (Max1/Max2 -> 1): logit normalisation (3.1).
- Token choice by default; expert threshold promising but not trained by Megatron (3.2). Hash layers only to mimic V4; use fixed/frequency-balanced table (3.2).
- Run a forced-even control once per setup; never train with it (3.3).
- Aux ~1e-3 first, micro-batch scope; raise if MaxVio high, lower if loss hurts (3.3). Do not read balance from the aux loss value; read MaxVio (3.3).
- Global-batch aux only for domain-specialised experts (+5.8% step) (3.3).
- Bias: step must be tuned to E; 1e-3 can be too coarse above 128 experts; pair with tiny sequence-wise loss 1e-4 (3.3).
- Quantile if sign bias is too slow; plan around no aux/no fusion/no group limits; watch micro-batch vs global MaxVio gap (3.3).

---
## 5. Comparison with moe-lab

Our arm names (30M tokens, from scratch, `balance_runs()` in `moelab/experiments.py`): bal-none, bal-none-sigmoid, bal-aux (a=0.01), bal-aux-1e-3, bal-aux-1e-1, bal-aux-seq (scope=1 seq), bal-aux-g4, bal-bias, bal-bias-seq, bal-bias-fast (g=1e-2), bal-bias-softmax, bal-cf1, bal-cf125, bal-zloss, bal-bf16-router, bal-init-big, seeds -s1, bal-dense. Seam arms: up-* (upcycling).
Our code (`moelab/moe.py`): score softmax|sigmoid, norm_topk, route_scale, balance none|aux|bias, aux_scope, seq_aux, bias_gamma (sign update only), z_loss, capacity_factor, router_fp32, router_init, prob_tau. Missing: hash, expert choice, quantile, linear/AdamW bias, input/logit norm, soft cap, device-level loss, causal bias, forced-even.

| their claim | status | evidence in our repo |
|---|---|---|
| Gating function ranks same, weights differ; bias harder with softmax (3.1) | partly covered, not contradicted | bal-bias-softmax: MaxVio 0.16, entropy 2.77, val 4.6623 vs sigmoid bias 4.6067 (within noise); our code lets softmax + bias run |
| sqrt(softplus) (3.1) | not covered | only softmax / sigmoid in `route` |
| Renormalisation lowers loss 2.219 -> 2.183 (3.1) | not covered from scratch at top-8 | only top-1 renorm tested: up-copy vs up-copy-switch, 1,000x less router gradient (README at-a-glance c). A 0.036 effect is below our 0.03-0.09 noise |
| Top-1 softmax needs no renormalisation or gradient is zero (3.1) | covered, agrees | up-copy-switch (norm_topk=False) |
| Routed scaling ~ sqrt(k) restores output size (3.1) | covered in upcycling only, agrees | up-slice (8.0) vs up-slice-noscale: +4.04 jump at seam; no from-scratch arm |
| Sharpness / logit norm / soft-cap / input norm (3.1) | not covered | none; no router norm field |
| fp32 router always; bf16 diverged in Switch (3.1) | covered, not contradicted but weaker | bal-bf16-router 4.6248 vs ~4.6 fp32, no divergence; README attributes to scale. Flip rate not logged |
| z-loss 1e-3 stabilises (ST-MoE) (3.1) | contradicts on a sigmoid+bias router, softmax untested | bal-zloss +0.29, z 17 -> 0.2, bias dominated selection. Their rule says "softmax router", so partly consistent: need softmax+aux+z arm |
| Expert choice / expert threshold (3.2) | not covered | none |
| Hash layers (3.2) | not covered | none |
| Imbalance costs throughput: forced even best case (3.3) | covered qualitatively, bigger gap | bal-none 47.7k tok/s vs 103-137k balanced (2.1-2.9x), vs their 1.5x; ours is 1 GPU + padded per-expert loop, different mechanism; no forced-even control |
| Learned router starts slow, aux 1e-3 reaches 125/149 of ceiling (3.3) | consistent ordering | bias 62.8k vs aux 133k tok/s over whole run |
| Aux coeff: too high hurts, too low leaves skew; Wang's aux 1e-3 MaxVio 0.72, 1e-2 ~0.1, none ~5.1 (3.3) | covered, MaxVio agrees, loss inconclusive | aux 1e-3 MaxVio 0.92; 1e-2 0.21; 1e-1 0.11; none 5.75-6.19. Loss 4.639/4.707/4.719 with seed spread 0.087 at 1e-3 |
| Aux 1e-4 leaves ~13.6x skew (Yuan3.0) (3.3) | not covered | smallest α is 1e-3 |
| Aux-loss value can hide skew when probabilities flat (Sigma-MoE-Tiny) (3.3) | free check possible | we log aux, MaxVio, entropy; needs a look at bal-aux curves |
| Bias matches batch aux in loss; MaxVio ~0.04-0.1 (3.3) | loss agrees; MaxVio contradicts at 30M | bal-bias MaxVio 1.07 (2 dead). Likely short horizon (915 steps x 1e-3), unconfirmed |
| Bias step must suit E; too coarse above 128 (3.3) | partly covered | bal-bias-fast (1e-2): MaxVio 0.08 but +0.13 to +0.18 loss, above noise: over-steering at E=64; no 3e-3 point |
| Sign/centred/linear/AdamW update rules (3.3) | not covered | only sign in `update_bias`; centred is selection-identical, no run needed |
| Sequence-wise 1e-4 complements bias (3.3) | covered | bal-bias-seq MaxVio 0.39 vs 1.07 (loss within noise: 4.6569/4.6852 vs 4.6067/4.5974) |
| Per-sequence / micro-batch balancing blocks specialisation; global-batch helps (3.3) | mechanism covered, quality claim not testable | bal-aux-seq within-sequence entropy 0.993 vs 0.984 batch vs 0.72 none; +0.089 loss at noise edge. Our batch is one micro-batch of 32 sequences, no domain-packed micro-batches, no cross-step accumulation |
| Device-level loss (3.3) | not covered | section 6 maps experts to EP ranks offline but no loss |
| Causal sequence bias, modality bias (3.3) | not covered (modality N/A, text only) | none |
| Quantile balancing and EMA (3.3) | not covered | none |
| Global vs local MaxVio gap (3.3) | not covered | one batch = one scope |
| Capacity factor etc. (3.7, outside slice) | skipped | bal-cf1, bal-cf125 |

---
## 6. NEW experiments for moe-lab (tier-0, ~\$0.4/run, noise 0.03-0.09)

Defaults for all arms: the `bal-*` base (`_bal`, 64x128 top-8, 30M tokens, WSD schedule, seed 0). Loss differences below 0.09 need >=2 seeds each to be called; mechanics (MaxVio, dead, tok/s, entropy) are the main readouts. Ordered by value/cost.

| # | arm names | config (existing / new) | what the handbook predicts | metric / pass-fail |
|---|---|---|---|---|
| 1 | `bal-forced-even` (3M tokens only) | NEW `force_even: bool` -> `logits = randn_like(logits)` in `route` | gives the throughput ceiling (their 149.4 TFLOP/s vs 100.5 worst, 1.5x) | tok/s ceiling; divide every bal-* arm's tok/s by it. Pass: ceiling >= best balanced arm (cf1.0 186k excepted) and reproduces ratio 1.3-2.9x over bal-none. Cost ~\$0.05, run first |
| 2 | `bal-quantile`, `bal-quantile-ema9` | NEW `balance='quantile'`, `quantile_ema=0|0.9`; beta solved per forward from scores, selection top-k(s-beta), recentred; seq_aux=0, aux off; N*k/E = 4096 integer at batch 32x1024 | faster balancing than sign bias, similar loss; with EMA slower early (3.3 Jin, 5-way) | Pass: MaxVio mean < 0.3 by 5M tokens (bal-bias 1.07 at end), tok/s >= 1.5x bal-bias (62.8k), val within +0.09 of bal-bias (2 seeds); the EMA arm should be slower early and steadier. Fail if val worse than bal-bias by >0.09 on both seeds |
| 3 | `bal-bias-linear`, `bal-bias-g3e-3` | NEW `bias_rule='sign'|'linear'`; linear: b += g*(mean-T_i)/mean; plus existing `bias_gamma=3e-3` with sign | speed of convergence depends on rule; 1e-3 slow at large E, 1e-2 over-steers | Pass: linear (g=1e-3) reaches MaxVio < 0.5 earlier than sign 1e-3 with val within noise; g=3e-3 sits between bal-bias (1.07) and bal-bias-fast (0.08) in MaxVio and has loss within 0.05 of bal-bias. Tells whether the 1e-3 slowness is horizon-limited |
| 4 | `bal-aux-sigmoid` | existing: `score='sigmoid', balance='aux', aux_alpha=1e-3, seq_aux=0.0` | aux works for all scores (3.1) | Pass: MaxVio < 1.5, dead = 0, val within 0.09 of bal-aux-1e-3 (4.639/4.727). Cheap fill-in |
| 5 | `bal-aux-1e-3-z`, `bal-zloss-1e-4` | existing: softmax+aux 1e-3 + `z_loss=1e-3`; and sigmoid+bias with `z_loss=1e-4` | ST-MoE: z-loss neutral/stabilising on softmax; our +0.29 may be sigmoid-specific | Pass (claim holds): arm A within +-0.09 of bal-aux-1e-3 seeds and z falls; arm B shows z-loss breakage is coefficient-dependent (loss < +0.1 and bias_absmax not larger than scores). Fail (extends our refutation): arm A > +0.15 |
| 6 | `bal-rs-283`, `bal-rs-25`, `bal-nonorm` | existing: `route_scale=2.83` / `2.5` with sigmoid+bias; `norm_topk=False` (sigmoid, route_scale 1) | scale roughly sqrt(k) restores RMS; no renorm -> higher loss (Krajewski 0.036); practice disagrees | Likely null at our scale (Adam rescales). Pass for "no settled value": all within 0.09 of bal-bias (2 seeds). Mechanism readout needs new metric 7a (output RMS spread). 3 runs x 2 seeds = \$2.4 |
| 7 | `bal-dev-aux`, `bal-dev-aux-exp` | NEW `aux_level='device'`, `n_dev=8` (8 contiguous experts per device); f,P pooled per device; combined variant adds expert-level 0.003 and device 0.05 | device loss gives even device load while experts inside stay uneven (3.3 toy) | metrics: device MaxVio (offline from counts) and expert MaxVio, val. Pass: device MaxVio <= that of bal-aux-1e-3 (0.92 expert-level) while expert MaxVio higher; loss <= bal-aux-1e-3. Relevant for notebook 06 EP section |
| 8 | `bal-hash2`, `bal-hash2-freq` | NEW `hash_layers=2`, `hash_table='random'|'freq'`; plumb token ids into MoE; table [vocab, k] fixed; weights from router scores gathered | V4-style; learned routers beat hash with more MoE layers (Clark); random ~ freq-greedy ppl, freq better balanced (Roller) | metrics: MaxVio of hash layers vs learned layers, tok/s, val. Pass: hash-layer MaxVio larger than learned layers (no bias possible); random vs freq val within noise; hash arms >= bal-bias - 0.09. Medium code (~40 lines) |
| 9 | `bal-gln`, `bal-rin` | NEW `router_norm='logit'|'input'`, on softmax+aux 1e-3 base | logit norm cures flat gate (Skywork), input norm changes sharpness (Gemma 4) | metrics: Max1/Max2 and top-weight (7b), entropy, val. Pass: Max1/Max2 higher with logit norm; loss lower than baseline by >0.05 on both seeds (weak; "moderately lower"). Likely mostly a mechanism check |
| 10 | `bal-aux-1e-4` | existing: softmax aux, `aux_alpha=1e-4` | small coeff leaves big skew (Yuan3.0 13.6x max/min) | Pass: MaxVio between bal-none (6.19) and bal-aux-1e-3 (0.92), monotone in alpha. Fills the sweep |
| 11 | `bal-aux-1e-3-s2` etc. | existing, `seed=2` | needed to say anything about 0.03-0.09 effects | extends noise floor for arms 2, 5, 6, 9 |
| skip | causal sequence bias, expert choice, modality bias | - | small-scale evidence only / leakage / text-only | not worth tier-0 |

---
## 7. Monitoring metrics they recommend that we do not log yet

Already logged (per README/train.py): MaxVio (mean/max over layers), dead, entropy, z (mean logsumexp^2), dropped, bias_absmax, loss, aux, grad norms, tok/s, probe trace (idx only, uint8, 16k tokens).
Not logged:
- a) per-token routed-output size sqrt(sum w^2) and its spread (3.1 Output scale).
- b) top expert's weight and Max1/Max2 per layer (3.1 Gating, Sharpness); the probe capture holds w only in `capture`, not saved in the trace.
- c) fp32 vs bf16 router flip rate on the same inputs (3.1 Precision); would be a bounded eval hook.
- d) RMS logsumexp = sqrt(z) (trivial from existing z).
- e) per-sequence MaxVio, per-micro-batch vs global-batch MaxVio, local vs global gap (3.2, 3.3 Scope/Quantile); we have one batch only, so global needs accumulation across steps.
- f) per-device MaxVio under an expert-to-device map (3.3 Cost of imbalance); computable offline from logged counts.
- g) bias spread per layer across checkpoints, bias mean drift (we have only bias_absmax) (3.3 Loss-free bias).
- h) tokens per expert in hash layers vs learned layers (3.2).
- i) throughput relative to forced-even control (3.3).
- j) aux-value vs MaxVio disagreement check (both logged; add an alarm) (3.3 Aux).
- k) per-layer MaxVio kept (jsonl has per-layer; curves aggregate), first-layer imbalance (Motif 3).
- l) activation norms per expert (3.0 activation dump; our `track` partly covers).

---
## 8. Papers cited in the slice (arXiv ids: from memory, NOT in the file; "?" = unsure/unknown)
- Switch Transformers (Fedus et al.): 2101.03961 (bf16 router divergence, aux loss, top-1)
- ST-MoE (Zoph et al.): 2202.08906 (z-loss, stability)
- Expert Choice routing (Zhou et al.): 2202.09368
- Hash Layers (Roller et al.): 2106.04426
- BASE Layers (Lewis et al.): 2103.16716
- Unified scaling laws for routed LMs (Clark et al.): 2202.01169
- DeepSeekMoE: 2401.06066 (device-level balance loss)
- DeepSeek-V2: 2405.04434 (0.05 device / 0.003 expert)
- DeepSeek-V3: 2412.19437 (bias, sequence-wise 1e-4, 2.5 scale)
- Loss-free balancing (Wang et al.): 2408.15664
- Global-batch balancing / "Demons in the detail" (Qiu et al., Qwen): 2501.11873
- Skywork-MoE: 2406.06563 (gating logit normalisation)
- Scaling laws for fine-grained MoE (Krajewski et al.): 2402.07871
- LongCat-Flash: 2509.01322 (?)
- Kimi K2: 2507.20534 (?)
- Not identifiable from the text (no id given): Yuan3.0 ablation, Li et al. (bias vs expert count), Jin et al. (quantile balancing, 768 experts), Neitemeier et al., Su Jianlin blog, Chang causal bias, Sigma-MoE-Tiny, Motif 3, Moonlight, Trinity Mini, ZAYA1-8B, Gemma 4, Llama 4, DeepSeek-V4/V4.1-Flash, Engram, expert-threshold paper (575M), Kimi K3, GLM-5.x, Step-5, MiMo, Qwen3 / Qwen3.8, Grok 2, DeepSeek-VL2, Kimi-VL, DeepSeek-V2-Lite.
