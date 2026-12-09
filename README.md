<div align="center">

# One Becomes Many

**Dense → sparse** · *A dense GPT, cut open and rebuilt as experts eight ways, then balanced, grown and dissected*

I trained a dense 21M-active GPT on 50M FineWeb-Edu tokens, turned its feed-forward network into a mixture-of-experts eight different ways, and kept every one of them training on the next 50M tokens. Then I made routers collapse and stopped them sixteen ways, grew 16 experts into 64 nine ways, and took the trained experts apart. Every number below comes from a training log in this repo.

[**🕹️ Companion site**](https://sourav-dhar.github.io/moe-lab/) · [**📓 Notebooks**](notebooks/) · [**Training logs**](logs/full/) · [Results JSON](results/full/) · [The MoE layer](moelab/moe.py) · [The conversions](moelab/upcycle.py)

</div>

<p align="center"><img src="figures/02_takeover.gif" width="100%"></p>

---

## At a glance

| Research question | What I measured |
|---|---|
| **Train a dense model** | A dense GPT (a pre-norm RoPE GPT whose FFN is a SwiGLU expert: 12 layers × 384, 21.2M non-embedding, 40.6M total), 50M FineWeb-Edu tokens on an H100: validation loss **4.4555**. A second seed: 4.4472. |
| **…and convert it into an MoE** | Eight conversions of the same checkpoint, all with **the same total (139.9M) and active (40.9M) size**: sparse upcycling (copy, top-1), Switch's gate, exact slicing (64 × 128, top-8), slicing without the routed scaling factor, random partition, drop-upcycling (r = 0.5), and shared + routed. Exact conversions reproduce the dense loss **to the fourth decimal** at step 0 (4.4555 → 4.4555). |
| **Show they continue to train and reduce loss** | **Every one of them did.** From 4.4555 at the seam to **4.037–4.140** at 100M tokens ([curves](#2--the-seam-every-conversion-keeps-training)). Even the conversion that jumped to **8.50** at step 0 was back under the dense loss within 100 steps. |
| **Your call on model size and data** | FineWeb-Edu `sample-10BT`, GPT-2 BPE, 105M training tokens, every token seen once. Dense 21M active; MoE 21.5M active / 120.6M non-embedding total (5.6× sparse, between Mixtral's 3.6 and Qwen3's 9.1). |
| **Further findings** | (a) Upcycled at 2× the dense budget, the best MoE **ties** the dense model (+0.0057, +0.0054 on two seeds), while the same MoE **from scratch beats it** (−0.027): Skywork-MoE's budget rule in my own runs. (b) **An exact seam is not what wins**: the no-scale conversion (jump +4.04) finishes ahead of the exact one. (c) Renormalised top-1 starves the router: **1,000× less gradient**. (d) No balancing: **246 of 768 experts dead** and half the speed, yet within the seed noise (0.03–0.09) on loss; over-steering the balancer costs more. (e) The **z-loss broke a sigmoid router** that uses the bias method (+0.29). (f) Growing 16 → 64 experts with top-8 drops every token to **2.01 distinct families**, exactly as predicted; top-32 keeps the function exact and was the best upcycled run, at 4× compute. (g) Experts carry **4.5–12× more information about the kind of token than about the subject**, and a few of them produce extreme activations that matter 8× more than random ones. |

> The usual account of growing an MoE (Sparse Upcycling, Drop-Upcycling) is that it keeps what the smaller model already learned, and that the hard part is making the copies become different. I found the second half to be the whole story. Keeping what the dense model knew was easy: two of the conversions are exact (`up-copy` and `up-slice`, both ±0.0000 at the seam). Getting 64 identical-looking experts to divide the work took most of the 50M continuation tokens, and that, not the seam, decided which conversion won.

---

## Setup

| | |
|---|---|
| **Model** | GPT, 12 layers × 384 wide × 6 heads, pre-norm **RMSNorm**, RoPE, no biases, LM head tied to the 50,304 × 384 embedding. The FFN is the standard gated expert, $E(x) = W^{down}(\text{SiLU}(W^{gate}x) \odot W^{up}x)$, **SwiGLU of width 1,024** = 8 slices of 128, the way Qwen3-30B-A3B's 6,144 = 8 × 768. 3 × 384 × 1,024 = 1.18M weights per layer, exactly a standard 4×-wide GELU MLP. |
| **MoE** | 64 experts × 128 wide, top-8 (or 8 × 1,024 top-1, or shared 512 + 60 × 128 top-4): **8× the FFN weights, the same FFN work per token**. Sigmoid scores, top-k rescaled to sum to 1, routed scaling factor where the conversion needs it, auxiliary-loss-free bias balancing (γ = 0.001) + a 1e-4 sequence-level loss, **router in fp32**, **dropless** grouped dispatch. Every choice is a config field in [`moelab/moe.py`](moelab/moe.py). |
| **Data** | FineWeb-Edu `sample-10BT`, GPT-2 BPE: **105M training tokens** and 2M held-out tokens from separate documents, cut into 1,025-token windows and shuffled once with a fixed seed. |
| **The token clock** | Every run lives on one clock from 0 to 100M. Dense: 0 → 50M. Every conversion: 50M → 100M, **on the windows that come next**, so no token is ever seen twice and every arm sees the same tokens. LR: warmup-stable-decay (2M warmup, flat 2e-3, linear decay over 85–100M to 10%); a continuation re-warms over 1M tokens because it starts with a fresh AdamW. The dense control restarts the same way (and `dense-full`, trained straight through, shows the restart costs **0.002**). |
| **Training** | AdamW (0.9, 0.95), clip 1.0, batch 32 × 1,024, bf16 autocast with an fp32 residual stream, weight decay 0, dropout 0. |
| **Evaluation** | 0.5M held-out tokens every 2.5M; 2M held-out tokens at the end and **at the seam before the first update**; and at steps 1, 2, 5, 10, 20, 50, 100, 200, 400 after the seam. |
| **Hardware** | Modal **H100 80GB**, torch 2.8. The fine-grained MoE needs 55–59 GiB at batch 32; an A100-40GB ran out of memory (see [what went wrong](#what-went-wrong-on-the-way)). |
| **Notebooks** | [01 dense and the arithmetic](notebooks/01_dense_and_the_arithmetic.ipynb) · [02 the seam](notebooks/02_the_seam.ipynb) · [03 balance](notebooks/03_balance.ipynb) · [04 growing](notebooks/04_growing.ipynb) · [05 inside the experts](notebooks/05_inside_the_experts.ipynb), executed, with outputs |
| **Training logs** | [`logs/full/`](logs/full/): for every run, the console log (`.log`) and one JSON line per 10 steps (`.jsonl`) with the loss, auxiliary loss, LR, grad norm, router grad norm, and **for every MoE layer the load of every expert**, MaxVio, dead experts, router entropy, z and dropped share. |

---

## 1 · The dense model, and the arithmetic

The Qwen3-30B-A3B accounting (total vs active parameters, training state, FLOPs, all-to-all), as functions in [`moelab/theory.py`](moelab/theory.py) and checked by the tests (30.53B total, 3.35B active, 455 GiB of training state, 20.1 GFLOP per token, 45.1 GB of all-to-all, 87.4 GiB per B200), and the same arithmetic at this repo's scale:

| | total | active | non-embedding total ÷ active | FLOP / token | training state |
|---|--:|--:|--:|--:|--:|
| dense (SwiGLU 1,024) | 40.6M | 40.6M | 1.0 | 300M | 0.60 GiB |
| **MoE 64 × 128, top-8** | **139.9M** | **40.9M** | **5.6** | 302M | 2.09 GiB |
| MoE 8 × 1,024, top-1 | 139.7M | 40.6M | 5.6 | 300M | 2.08 GiB |
| MoE shared 512 + 60 × 128, top-4 | 139.9M | 40.8M | 5.6 | 302M | 2.09 GiB |
| dense 8× wide (SwiGLU 8,192) | 139.7M | 139.7M | 1.0 | 894M | 2.08 GiB |

<p align="center"><img src="figures/01_accounting.png" width="85%"></p>

**What a step costs.** On paper the MoE does the dense model's FLOPs. On one H100 it trains at **72–150k tokens/s against the dense model's 350k**. The difference is the dispatch machinery (MegaBlocks-style grouped dispatch, expert-parallel all-to-all) run on one GPU: route 32,768 tokens, sort 262,144 (token, expert) assignments, gather, run 64 small matmuls, scatter back. None of that is matrix math. And when the load is uneven, every padded expert block grows to the busiest expert's size: the collapsed runs ran at **48k**, the capacity-factor runs, whose shapes never change, at **186k**.

<p align="center"><img src="figures/01_dense.png" width="90%"></p>

---

## 2 · The seam: every conversion keeps training

At 50M tokens the dense model scores **4.4555**. Each conversion starts from that checkpoint:

| arm | how the experts start | val at the seam | jump | val at 100M | vs dense continued |
|---|---|--:|--:|--:|--:|
| `dense-cont` | no conversion, the control | 4.4555 | — | **4.0308** | — |
| `up-copy` | 8 full copies, top-1, renormalised | 4.4555 | **±0.0000** | 4.1404 | +0.110 |
| `up-copy-switch` | 8 copies, Switch's un-normalised gate | 4.4582 | +0.0026 | 4.1199 | +0.089 |
| `up-slice` | 8 clones of each 128-neuron slice, top-8, scale ×8 | 4.4555 | **±0.0000** | 4.0913 | +0.060 |
| `up-slice-noscale` | the same, **without** the routed scaling factor | 8.4994 | **+4.0439** | 4.0439 | +0.013 |
| `up-partition` | every expert a random 128 of the 1,024 neurons | 4.8430 | +0.3875 | 4.0499 | +0.019 |
| `up-drop` | slice, then half of every expert redrawn (r = 0.5) | 5.4908 | +1.0353 | 4.0681 | +0.037 |
| `up-shared` | random half → shared expert; other half → 60 routed, top-4 | 4.6207 | +0.1651 | **4.0365** | **+0.006** |
| `moe-scratch` | the same 64 × 128 MoE from random weights, 0 → 100M | — | — | **4.0022** | −0.029 vs `dense-full` |
| `dense-full` | dense, 0 → 100M, no restart | — | — | 4.0288 | |
| `dense-wide` | dense with an 8× wider FFN (= the MoE's total, 3.4× its compute) | — | — | 3.9686 | |

<p align="center"><img src="figures/02_seam.png" width="100%"></p>
<p align="center"><img src="figures/02_curves.png" width="100%"></p>

**Answer.** Every conversion kept training, and every one reduced the loss: from 4.4555 at the seam to between **4.0365 and 4.1404** at 100M. The conversions that broke the function healed fast: drop-upcycling was back to 4.58 after 100 steps, the no-scale slice from 8.50 to 4.54.

### What I learned at the seam

**1 · Exactness at step 0 does not decide the outcome.** The two exact fine-grained arms finished *behind* the inexact ones. `up-slice` (exact) ended at 4.0913; the same experts without the scaling factor, starting four nats worse, ended at **4.0439**. The ranking at 100M is almost the reverse of the ranking at step 0.

**2 · Why: the clones have to be pulled apart, and the bias balancer is slow at it.** In `up-slice` all 8 clones of a slice are identical and the router starts at zero, so a tie-break sends every token to clone 0 of each slice. 56 of the 64 experts start with no tokens. The bias method raises an idle expert's selection score by 0.001 per step, and it took **23–45M of the 50M continuation tokens** for the fine-grained conversions to bring MaxVio below 1 (no-scale slice at 73M, drop at 84M, partition at 86M, exact slice at 87M, shared at 95M). For most of the continuation the MoE was effectively a dense model with spare parts. The no-scale arm's experts start at 1/8 strength, and its whole network relearns faster from the shock.

<p align="center"><img src="figures/02_inside.png" width="100%"></p>

**3 · Renormalised top-1 cuts the router off from the language loss.** With one expert per token and weights rescaled to sum to 1, that weight is always exactly 1, so the language loss has no path to the router ([test](tests/test_moe.py)). The `up-copy` router gradient sat at **10⁻⁴, a thousand times below** the Switch-gated copy's 10⁻¹; only the tiny sequence-level balance loss moved it. The exact copy was the worst arm (+0.110). Switch Transformer's un-normalised gate gives up exactness (+0.0026 at the seam) and lets the router learn (+0.089).

**4 · Copies diverge on their own.** Even the router-starved copies did not stay identical: their mean cosine similarity fell from 0.96 to **0.71**, because each copy was trained on different tokens. Drop-upcycled clones started at 0.25 and stayed low (0.17).

**5 · The upcycling budget rule, in my runs.** This setup sits exactly on Skywork-MoE's line: the MoE phase costs as much as the whole dense phase, 2×. There the best upcycled MoE only **ties** the dense model trained on the same tokens, while the **same MoE trained from scratch beats the dense model by 0.027** at the same active compute. It is not ahead all the way: it trails the dense model by up to 0.16 for most of the run, draws level at 72.5M tokens, overtakes it at 75M, and widens the lead through the learning-rate decay (−0.012 at 85M, −0.027 at 100M). The MoE's extra capacity pays only once it has seen enough tokens, which is OLMoE's catch-up observation at small scale. The total-parameter-matched dense model, at 3.4× the compute, reaches 3.9686; the from-scratch MoE recovers **44% of that gap at 1× compute**.

<p align="center"><img src="figures/02_scratch.png" width="80%"></p>

**6 · Is the gap real?** The best conversion and the dense control were repeated from a second dense seed:

| | seed 0 | seed 1 |
|---|--:|--:|
| `up-shared` | 4.0365 | 4.0370 |
| `dense-cont` | 4.0308 | 4.0316 |
| **gap** | **+0.0057** | **+0.0054** |

The dense control differs by 0.0007 between seeds, and the gap is the same to within 0.0003. The tie is real: at this budget the upcycled MoE is 0.005 behind, not ahead.

**7 · Tune both sides.** Every arm above re-warmed to the dense model's peak learning rate, 2e-3. The no-scale slice, whose experts move the output 8× less per update, beat the exact slice, which suggested the upcycled experts want a smaller step. A comparison means nothing until both sides are tuned, so the dense control and two conversions were rerun at 1e-3 and 5e-4:

| arm | lr 2e-3 | lr 1e-3 | lr 5e-4 |
|---|--:|--:|--:|
| `dense-cont` | **4.0308** | 4.0502 | 4.0922 |
| `up-slice` | 4.0913 | **4.0552** | 4.0893 |
| `up-shared` | **4.0365** | 4.0376 | 4.0831 |

The hypothesis was half right. A smaller step helped exactly the arm whose clones were stuck: the exact slice gained **0.036** at 1e-3, and at 5e-4 its MaxVio fell below 1 almost at once and it trained 2.4× faster (169k vs 72k tok/s), because the bias balancer outpaced a slower-learning router. The dense model and the best conversion both wanted 2e-3. **Tuned against tuned, the best upcycled MoE still ties the dense model (+0.0057)**, so the conclusion of point 5 stands.

<p align="center"><img src="figures/02_lr.png" width="60%"></p>

---

## 3 · Balance: collapse, and what stops it

Seventeen MoEs trained **from scratch for 30M tokens**, changing one thing at a time.

<p align="center"><img src="figures/03_collapse.gif" width="100%"></p>

| run | val | MaxVio | dead (of 768) | router entropy | dropped | tok/s |
|---|--:|--:|--:|--:|--:|--:|
| no balancing, softmax | 4.6670 | **6.19** | **246** | 2.41 | — | 47,650 |
| no balancing, sigmoid | 4.6540 | 5.75 | 112 | 3.33 | — | 48,486 |
| Switch aux α = 0.1 | 4.7187 | 0.11 | 0 | 3.81 | — | 128,088 |
| Switch aux **α = 0.01** | 4.7074 | 0.21 | 0 | 3.22 | — | 137,185 |
| Switch aux α = 0.001 (Qwen3's value) | 4.6393 | 0.92 | 0 | 3.14 | — | 132,935 |
| aux, counted per sequence | 4.7959 | 0.23 | 0 | 3.48 | — | 139,320 |
| aux, counted per 4 sequences | 4.6699 | 0.27 | 0 | 3.54 | — | 142,246 |
| bias γ = 1e-3 | 4.6067 | 1.07 | 2 | 3.62 | — | 62,802 |
| **bias γ = 1e-3 + seq 1e-4** (DeepSeek-V3 recipe) | 4.6569 | 0.39 | 0 | 3.69 | — | 103,028 |
| bias γ = 1e-2 | 4.7899 | 0.08 | 0 | 3.60 | — | 134,320 |
| bias, softmax scores | 4.6623 | 0.16 | 0 | 2.77 | — | 121,848 |
| capacity factor 1.0 | 4.6748 | 0.23 | 0 | 3.45 | 4.6% | 186,079 |
| capacity factor 1.25 | 4.6556 | 0.22 | 0 | 3.42 | 0.3% | 177,950 |
| + z-loss 1e-3 | **4.9426** | 0.21 | 0 | 2.99 | — | 97,831 |
| router in bf16 | 4.6248 | 0.34 | 0 | 3.71 | — | 123,305 |
| router init at 0.02 (not Switch's ⅒) | 4.6004 | 0.30 | 0 | 3.68 | — | 123,406 |
| *dense, same tokens* | *4.6724* | | | | | *349,330* |

**First, the noise floor.** Three recipes were trained again from a second initialisation (same data order):

| recipe | seed 0 | seed 1 | spread |
|---|--:|--:|--:|
| bias γ = 1e-3 | 4.6067 | 4.5974 | 0.009 |
| bias + seq 1e-4 | 4.6569 | 4.6852 | 0.028 |
| aux α = 0.001 | 4.6393 | 4.7265 | **0.087** |

A from-scratch MoE at 30M tokens moves by **0.03–0.09 between seeds alone**, so most of the loss differences in the table above are not evidence, and I only read the large effects from the losses. The routing mechanics (dead experts, MaxVio, entropy, drops, speed) differ by far more than their noise, and they are where this section's findings are.

<p align="center"><img src="figures/03_collapse.png" width="100%"></p>

**Collapse is real, and it keeps going.** With no balancing the softmax router left **246 of 768 experts dead**, and the count was *still rising* at 30M tokens (from about 145 at 13M); the sigmoid router left 112. Their losses sit inside the noise band of the balanced runs. At this budget collapse costs **parameters and throughput** (48k vs 103–137k tokens/s, because the busiest expert sets the size of every padded block), not measurable quality: the 8 experts a token still gets are enough for 30M tokens.

**Balancing too hard costs quality, and it is the one balancing effect above the noise.** A bias step of 1e-2 over-steers: MaxVio 0.08, and **+0.13 to +0.18** against γ = 1e-3. Switch's auxiliary loss at α = 0.01 and 0.1 sits at the bad end of the balanced runs (4.707, 4.719), but α = 0.001's two seeds (4.639, 4.727) straddle it, so Switch's "large α hurts perplexity" is suggested here, not shown.

**The z-loss broke the router.** On a sigmoid router with the bias method, ST-MoE's z-loss (designed for softmax routers) pushed every logit strongly negative (z from 17 to **0.2**). The scores shrank to about 0.02, the bias balancer's fixed 0.001 steps became comparable to the scores themselves, and **the bias, not the router, chose the experts**. Loss **+0.29**, three times the seed spread and the worst run in the study. Two recipes that each work alone do not compose.

**Scope (global-batch balancing, Qwen).** Counting the Switch loss over each sequence forces every sequence to use every expert: within-sequence expert entropy **0.993**, against 0.988 over groups of 4 sequences, 0.984 over the whole batch, and 0.72 with no balancing. That is the mechanism the Qwen team blamed for blocking specialisation, measured directly. Its loss (+0.089 against whole-batch) is at the edge of the noise.

**Capacity (GShard, Switch, MegaBlocks).** Factor 1.0 still dropped 4.6% of (token, expert) assignments at the end of training and factor 1.25 dropped 0.3%; neither ended worse than dropless (−0.033, −0.052, inside the noise), so MegaBlocks' quality gain from dropless routing does not show at 30M tokens. What capacity bought was speed: fixed shapes ran **1.35× faster** than dropless on one GPU.

**Router precision (Switch).** A bf16 router did not diverge at this scale (4.6248) and router init at the usual scale did not hurt (4.6004). Switch's instability came from a far larger model; both are within noise here.

---

## 4 · Growing: 16 experts into 64, and the clone families

Stage A converts the dense model into **16 experts × 128, top-8** (exact slicing) and trains to 75M (val **4.2894**). Then every expert is cloned 4 times into a **family**, nine ways, and trained to 100M.

| run | clones start as | selection for 5M tokens | balancing | val at growth | jump | val at 100M | dead at end |
|---|---|---|---|--:|--:|--:|--:|
| `stageA-cont` | no growth: 16 experts continue | — | bias | 4.2894 | — | **4.0363** | 0 |
| `grow-clone` | exact copies | hard top-8 | bias | 5.8749 | +1.586 | 4.0961 | 0 |
| `grow-clone-prob` | exact copies | **probabilistic** | bias | 5.8749 | +1.586 | 4.1136 | 0 |
| `grow-drop` | clones 1–3 half redrawn | hard | bias | 6.2181 | +1.929 | 4.1462 | 0 |
| `grow-drop-prob` | the same | probabilistic | bias | 6.2181 | +1.929 | 4.1280 | 0.5 |
| `grow-noise` | exact, router rows perturbed | hard | bias | 5.7812 | +1.492 | 4.0899 | 0 |
| `grow-clone-nobal` | exact copies | hard | **none** | 5.8749 | +1.586 | **4.0451** | **105** |
| `grow-clone-prob-nobal` | exact copies | probabilistic | **none** | 5.8749 | +1.586 | 4.0600 | **42** |
| `grow-clone-k32` | exact copies, **top-k 8 → 32** | hard | bias | **4.2894** | **±0.0000** | **4.0238** (4× active) | |

**The prediction, before running.** With identical clones a token's top-8 no longer means "8 different experts". The 4 clones of its favourite family tie, so top-8 takes **the 4 clones of each of its 2 best families**. A token that used 8 slices of knowledge now uses 2. Measured on the probe batch right after growth: **2.01 distinct families per token** in every k = 8 run, and a jump of +1.5 to +1.9 in loss. Only top-32 (= 8 × 4) keeps every old choice, and it reproduced stage A **exactly**: 4.28943 → 4.28943. (Microsoft's Orthogonal Growth study doubled top-k when it doubled the experts; this is why.)

<p align="center"><img src="figures/04_families.png" width="100%"></p>

**Families spread out again, but never fully.** Distinct families per token recovered to **5–6 within 5M tokens** and ended at 5.9–6.6, never back to 8.

**Probabilistic selection protects clones from dying, not the loss.** Without balancing, hard top-k left **105 experts dead**; sampling the top-8 from the router's softmax for the first 5M tokens cut that to **42**: the staged-growth effect at small scale. With the bias balancer on, no expert died either way, and probabilistic selection *slowed* the families' recovery during its window (3.3 vs 5.6 families per token at 80M) and ended 0.018 worse.

**Switching probabilistic selection off is a cliff.** With the bias balancer on, the step at which sampling gives way to hard top-k (80M tokens) **killed 70 clones at once**; the balancer revived them within about 5M tokens. Without balancing, dead clones kept climbing to the end (120 hard, 45 probabilistic). A sampling window needs a ramp down, not a switch.

**At equal compute, growing did not pay at this budget.** No top-8 growth beat simply continuing the 16 experts (4.0363), and none beat converting the dense model straight into 64 experts. 25M tokens is not enough to heal a +1.6 jump and then use the new capacity. The best top-8 growth was the one without balancing (4.0451), whose collapse let a few clones per family take the tokens and train as the 16 experts had. **Top-32**, which kept the function exact and let every token spread over 8.85 families, was the best upcycled run of the study (**4.0238**, −0.0125 against no growth), but it pays 4× the active compute for that.

Stage A also says something about the direct conversions: with 16 experts it was **ahead of both 64-expert conversions for the whole 50–75M stretch**. Fewer, bigger experts get going faster after a conversion; the extra experts pay later, if at all.

<p align="center"><img src="figures/04_family_loads.png" width="100%"></p>

---

## 5 · Inside the experts

All on held-out text, from the trained models of section 2 (`up-shared`, the best conversion, and `moe-scratch`).

**Kind of token, not subject (OLMoE).** The mutual information between a token's class (punctuation, digit, newline, function word, capitalised word, word start, word piece) and its experts is **4.5× (upcycled) to 12× (scratch)** the mutual information between its document's topic (math, biology, history, health, computing, physics/chemistry) and its experts. The first layer of the upcycled model carries the most (0.41). **Topic information rises in the last two layers** (to 0.10–0.13), consistent with reports that later layers route by what the model is about to predict.

<p align="center"><img src="figures/05_type_vs_topic.png" width="100%"></p>

**Neighbouring tokens share experts.** The first-choice expert of token t+1 equals token t's **3% of the time in layer 1 and 18–19% in layer 12**, against 1.6% by chance; Mixtral's middle layers measured 24–28% against 12.5% for 8 experts. The trend with depth is the same.

**A few experts matter far more than the rest (Super Experts).** In the from-scratch MoE, three experts produce activations up to **2,464**. Masking those three costs **+0.0195**; masking three random experts costs +0.0023 (range +0.0017 to +0.0030): **8×**.

**Pruning (REAP).** Removing the half of every layer's experts with the lowest REAP score (router-weighted output norm) costs the upcycled model **+0.022 (0.5%)**: the REAP report that half the experts can be removed with under 2% loss holds for it. The from-scratch MoE loses **+0.227**: its experts are less redundant. In both, REAP beats random, and in the from-scratch model removing the *least-used* experts first is **worse than random** (+0.600 vs +0.405): rarely chosen experts are not unimportant ones.

<p align="center"><img src="figures/05_pruning.png" width="100%"></p>

**Where the MoE wins.** Per token against the dense control, the upcycled MoE is better on the **rarest targets** (tokens seen fewer than 10 times in 20M training tokens: −0.064) and on newlines and digits, and worse on common word starts (+0.024): extra capacity spent on memorising the tail.

**Routing settles slowly here.** At the first evaluation (2.5M tokens, 2.5–5% of a run) only 4–22% of the routing (above chance) matches the final routing; it reaches 0.8–0.9 just before the end. OLMoE's "60% after 1%" was 1% of 5T tokens, 50B tokens, 500× this whole run; counted in tokens, the two are consistent.

---

## 6 · Placing the experts: expert parallelism with real routing

Qwen3-30B-A3B places 128 experts on 8 GPUs under expert parallelism. The same layout for the 64-expert `up-partition` model, **8 experts per GPU**, with its **real routing** on 131k held-out tokens:

| | measured |
|---|--:|
| (token, expert) copies that stay on their home GPU | **12.5%** (= 1/8: the routing is not GPU-local at all) |
| GPUs one token's 8 experts live on | 5–6 for 77% of tokens |
| GPU-level MaxVio, experts placed in order | 0.042 mean, 0.087 worst layer |
| GPU-level MaxVio, experts placed by measured load (EPLB-style greedy) | **0.004** mean, 0.015 worst |
| all-to-all per 1,024-token sequence (dispatch + combine, fwd + bwd) | 264 MB: **0.59 ms** on NVLink 4, 5.3 ms on one 50 GB/s network card |

Expert-level balance (MaxVio 0.37 in this model) mostly averages out across 8 experts per GPU, and placing by measured load removes 90% of what is left. That is DeepSeek's EPLB idea working on a model 10⁴× smaller.

<p align="center"><img src="figures/05_ep.png" width="90%"></p>

---

## Published claims, checked

| Source | The literature says | What I measured | |
|---|---|---|:-:|
| Sparse Upcycling | Growing keeps what the smaller model already learned | Exact conversions reproduce the dense loss at step 0 to 4 decimals; every conversion kept training to 4.04–4.14 | ✅ |
| Skywork-MoE | Upcycling pays only below ~2× the dense budget (Skywork) | At exactly 2×: upcycled +0.0057/+0.0054 (two seeds) vs dense; from scratch −0.027 | ✅ |
| Drop-Upcycling | The hard part is making copies different | Fine-grained conversions spent 23–45M of 50M tokens at MaxVio > 1 while clones separated; that, not the seam, set the ranking | ✅ |
| Growth literature | Clones need probabilistic selection early, or they die | Without balancing: 105 → 42 dead. With the bias method nobody died, and it did not help the loss | ⚠️ depends on balancing |
| Orthogonal Growth | Keeping top-k fixed when growing performs worse | Top-8 after ×4 cloning: 2.01 families per token, +1.59 jump. Top-32: exact | ✅ and why |
| Switch · GLaM | An MoE reaches a bigger dense model's quality for a small one's compute | From scratch, after overtaking at 75M: 44% of the way to the 8× FFN dense model at 1× compute (3.4× less) | ✅ partly |
| DeepSeek-V3 | The routed scaling factor restores the layer's output size | Without it: +4.04 at the seam (each slice counts 1/8) | ✅ |
| Switch Transformer | Switch diverged with a bf16 router | No divergence at this scale (4.6248 vs 4.6569 fp32) | ⚠️ scale |
| OLMoE | Experts specialise by kind of token, not subject | Token class MI 4.5–12× topic MI; topic rises only in the last layers | ✅ |
| OLMoE · Mixtral | Consecutive tokens share experts above chance | First choice repeated 3–19% vs 1.6%, rising with depth | ✅ |
| Super Experts | A few experts matter far more (Super Experts) | Top-3 by activation: +0.0195 vs +0.0023 random | ✅ |
| REAP | Half the experts can be removed with <2% loss (REAP) | Upcycled: +0.5%. From scratch: +5.7% | ⚠️ model-dependent |
| OLMoE | Routing is 60% settled after 1% of training (OLMoE) | 4–22% at 2.5–5% here; OLMoE's 1% is 500× this run | ⚠️ scale |
| Shazeer 2017 · Switch | A router left alone favours a few; the rest stop learning | 246 dead of 768, still rising at 30M | ✅ |
| MegaBlocks | Dropping tokens costs quality | Capacity 1.0 (4.6% dropped) and 1.25 ended 0.033 / 0.052 *better* than dropless; 1.35× faster | ❌ not at this scale |
| Switch Transformer | Small α collapses, large α hurts perplexity | α 0.001 → 0.01 → 0.1: 4.639 → 4.707 → 4.719, but α = 0.001's second seed is 4.727: inside the 0.03–0.09 seed spread | ⚠️ within noise |
| ST-MoE | The z-loss keeps the router stable | On a sigmoid + bias router it destroyed routing (+0.29) | ❌ for this recipe |
| DeepSeek-V3 | The bias balances without touching the language gradient | γ = 1e-3: 2 dead, MaxVio 1.07; γ = 1e-2 over-steers (+0.13–0.18, above the noise) | ✅ |
| Qwen global-batch balancing | Balancing small groups blocks specialisation | Per-sequence: the most uniform use inside each sequence (entropy 0.993 vs 0.984); loss +0.089, at the edge of the noise | ✅ mechanism |
| DeepSeek-V3 · Qwen3 | Every token travels; keep EP inside a node | 12.5% of copies stay home; 0.59 ms NVLink vs 5.3 ms network per sequence | ✅ |

---

## Technique guide

Each technique and study in this repo has a plain-English page in [`docs/learn/`](docs/learn/README.md): the idea, how it works with a small worked example (computed and checked with Python), why it might help and when it fails, what moe-lab tests, and how to read the result. The [companion page](https://sourav-dhar.github.io/moe-lab/#guide) has the same entries with an animated diagram each. Statuses are updated as studies move from queued to results, and nothing above is removed when they do.

**How to read this repo.** The sections above are finished results: every number comes from a training log in `logs/` or a JSON in `results/`. The table below is the roadmap for what comes next ([epic #7](https://github.com/sourav-dhar/moe-lab/issues/7)): each row is a study that is queued, in review or finished, and will add its result to a section of this README when it lands. A loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

| Technique | In one line | Issue | Status | Guide |
|---|---|---|---|---|
| **What is an MoE layer?** | Many small feed-forward experts and a router that picks a few per token. | – | primer (arms in this README) | [`00-what-is-an-moe-layer.md`](docs/learn/00-what-is-an-moe-layer.md) |
| **Router scoring: softmax vs sigmoid** | Softmax makes experts compete; sigmoid scores each independently, which suits bias balancing. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) | primer (arms in this README) | [`01-router-scoring.md`](docs/learn/01-router-scoring.md) |
| **Load balancing: aux loss vs bias** | Penalise uneven load in the loss, or nudge a per-expert bias after each step. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) | primer (arms in this README) | [`02-load-balancing.md`](docs/learn/02-load-balancing.md) |
| **Upcycling and growth** | Turn a trained dense FFN into experts, or clone experts to grow, and keep training. | – | primer (arms in this README) | [`03-upcycling-and-growth.md`](docs/learn/03-upcycling-and-growth.md) |
| **Global-batch load balancing** | Count expert load over many micro-batches instead of one, so balance is enforced on the average and experts may specialise. | [#8](https://github.com/sourav-dhar/moe-lab/issues/8) | results in [PR #44](https://github.com/sourav-dhar/moe-lab/pull/44): inconclusive | [`global-batch-balancing.md`](docs/learn/global-batch-balancing.md) |
| **Group / node-limited routing** | Restrict each token to experts in at most M groups (nodes), capping how many devices it reaches (bytes fall only with a per-node dispatcher). | [#9](https://github.com/sourav-dhar/moe-lab/issues/9) | results in [PR #37](https://github.com/sourav-dhar/moe-lab/pull/37): m=1, m=2 cost loss; m=4 inconclusive | [`group-limited-routing.md`](docs/learn/group-limited-routing.md) |
| **Hash routing** | Pick each token's experts from a fixed table indexed by token id; nothing is learned. | [#10](https://github.com/sourav-dhar/moe-lab/issues/10) | results in [PR #38](https://github.com/sourav-dhar/moe-lab/pull/38): inconclusive on loss, 2.4-2.8x faster | [`hash-routing.md`](docs/learn/hash-routing.md) |
| **Expert-choice routing** | Invert the choice: each expert picks its top-c tokens, so load is perfectly even by construction. | [#11](https://github.com/sourav-dhar/moe-lab/issues/11) | queued | [`expert-choice.md`](docs/learn/expert-choice.md) |
| **Sinkhorn / BASE balanced assignment** | Solve routing as a balanced assignment so every expert gets an equal share, then use plain top-k at inference. | [#12](https://github.com/sourav-dhar/moe-lab/issues/12) | queued | [`sinkhorn-base.md`](docs/learn/sinkhorn-base.md) |
| **Soft MoE and ReMoE** | Make routing differentiable: Soft MoE mixes all tokens into slots (and leaks the future); ReMoE uses ReLU gates and stays causal. | [#15](https://github.com/sourav-dhar/moe-lab/issues/15) | queued | [`soft-moe-and-remoe.md`](docs/learn/soft-moe-and-remoe.md) |
| **Mixture-of-Depths** | Let only a fraction of tokens go through each block; the rest skip it on the residual path. | [#14](https://github.com/sourav-dhar/moe-lab/issues/14) | queued | [`mixture-of-depths.md`](docs/learn/mixture-of-depths.md) |
| **StableMoE and multi-token prediction** | Freeze the router after a while so routing stops churning; add a head that predicts a further token. | [#16](https://github.com/sourav-dhar/moe-lab/issues/16) | queued | [`stablemoe-and-mtp.md`](docs/learn/stablemoe-and-mtp.md) |
| **Deletion tuning and masking on MoE** | Compare removing whole experts, zeroing weights inside experts, and merging experts at the same parameter budget. | [#13](https://github.com/sourav-dhar/moe-lab/issues/13) | queued | [`deletion-tuning-and-masking.md`](docs/learn/deletion-tuning-and-masking.md) |
| **Expert granularity** | Hold total and active FFN width fixed and vary how many experts it is cut into: 8×1024 down to 256×32. | [#17](https://github.com/sourav-dhar/moe-lab/issues/17) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): only top-1 worse; rest inconclusive | [`expert-granularity.md`](docs/learn/expert-granularity.md) |
| **Shared experts** | One expert that always runs: how much of the layer's output should it carry? | [#18](https://github.com/sourav-dhar/moe-lab/issues/18) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): inconclusive | [`shared-experts.md`](docs/learn/shared-experts.md) |
| **Dense-first layers and layer placement** | Should the first layers be ordinary dense FFNs, and where should MoE layers go? | [#19](https://github.com/sourav-dhar/moe-lab/issues/19) | results in [PR #46](https://github.com/sourav-dhar/moe-lab/pull/46): inconclusive | [`dense-first-layers.md`](docs/learn/dense-first-layers.md) |
| **Balancer shootout** | Quantile, linear and sign bias, sigmoid+aux and softmax+z-loss against a forced-even speed ceiling. | [#20](https://github.com/sourav-dhar/moe-lab/issues/20) | queued | [`balancer-shootout.md`](docs/learn/balancer-shootout.md) |
| **Router numerics** | Renormalisation, routed scale, soft-capping and bf16 versus fp32 routers: small details that can move loss. | [#21](https://github.com/sourav-dhar/moe-lab/issues/21) | queued | [`router-numerics.md`](docs/learn/router-numerics.md) |
| **Muon optimizer** | Orthogonalise each weight-matrix update so every step has the same size in every direction. | [#22](https://github.com/sourav-dhar/moe-lab/issues/22) | queued | [`muon.md`](docs/learn/muon.md) |
| **Monitoring metrics** | Fourteen cheap signals from the handbook that say whether routing is healthy. | [#23](https://github.com/sourav-dhar/moe-lab/issues/23) | queued | [`monitoring-metrics.md`](docs/learn/monitoring-metrics.md) |
| **Expert parallelism** | Shard the experts over GPUs and move tokens with an all-to-all; then balance, place, overlap and cap. | [#24](https://github.com/sourav-dhar/moe-lab/issues/24), [#25](https://github.com/sourav-dhar/moe-lab/issues/25), [#26](https://github.com/sourav-dhar/moe-lab/issues/26) | results in [PR #43](https://github.com/sourav-dhar/moe-lab/pull/43) and [PR #47](https://github.com/sourav-dhar/moe-lab/pull/47) | [`expert-parallelism.md`](docs/learn/expert-parallelism.md) |
| **Serving studies** | Evaluate trained checkpoints with fewer experts per token, 4-bit experts, and routing replay. | [#27](https://github.com/sourav-dhar/moe-lab/issues/27) | results in [PR #43](https://github.com/sourav-dhar/moe-lab/pull/43) | [`serving-studies.md`](docs/learn/serving-studies.md) |
| **Dispatch backends and capacity** | How tokens are grouped for the experts: loop, padded bmm or grouped GEMM, and what capacity padding costs. | [#28](https://github.com/sourav-dhar/moe-lab/issues/28) | queued | [`dispatch-backends.md`](docs/learn/dispatch-backends.md) |
| **FP8 / FP4 expert matmuls** | Run the expert multiplies in 8-bit or 4-bit floating point with block scales; keep router, norms and attention in bf16. | [#29](https://github.com/sourav-dhar/moe-lab/issues/29) | queued | [`fp8-fp4-experts.md`](docs/learn/fp8-fp4-experts.md) |
| **Public-MoE analyses** | Run this repo's analyses on released MoEs to see whether what we find at 20M active holds at scale. | [#30](https://github.com/sourav-dhar/moe-lab/issues/30) | queued | [`public-moe-analyses.md`](docs/learn/public-moe-analyses.md) |

**Reading order for newcomers.**

1. [What is an MoE layer?](docs/learn/00-what-is-an-moe-layer.md), then [router scoring](docs/learn/01-router-scoring.md), [load balancing](docs/learn/02-load-balancing.md) and [upcycling and growth](docs/learn/03-upcycling-and-growth.md): the four primers the sections above assume.
2. Sections 1 to 3 of this README (the arithmetic, the seam, balance), now that the vocabulary is familiar.
3. [Global-batch balancing](docs/learn/global-batch-balancing.md), [group-limited routing](docs/learn/group-limited-routing.md) and [hash routing](docs/learn/hash-routing.md): the first three studies.
4. [Expert parallelism](docs/learn/expert-parallelism.md), then section 6 of this README (placing the experts).
5. Everything else in any order; the [guide index](docs/learn/README.md) groups the pages.

---

## What it cost

All on Modal H100 80GB at $3.95/GPU-hour, including evaluation: ****$20.73 for 51 training runs, 5.2 GPU-hours**, plus about $1 of analysis, benchmarks and failed attempts**. Per run: [`results/full/run_*.json`](results/full/) (`cost_usd`, `wall_s`). The MoE runs cost 2–5× the dense runs per token for the reasons in section 1.

---

## What went wrong on the way

* **The A100 ran out of memory.** An earlier baseline ran on an A100-40GB. The fine-grained MoE at batch 32 needs 55–59 GiB: the (token, expert) copies are 8× a dense FFN's input, and the 50k-vocabulary logits alone take 16 GiB. I moved everything to an H100 80GB rather than shrink the batch and break comparability with that baseline.
* **My expert loop was 25× too slow, twice.** The first profile showed 2.4 s per step against the dense model's 0.09. First bug: indexing `w_gu[e]` inside the loop made autograd allocate a full-size zero gradient for all 64 experts in every expert's backward; `unbind` fixed that. That did not help, though: the real culprit, found with `torch.profiler`, was **0.5 ms of CPU time inside every `aten::mm`**, because every expert got a different number of tokens every step and cuBLAS searched for an algorithm on almost every call. A padded batched backend (one `bmm` for all experts, padded to a 256-row bucket) brought the step to 0.26 s. `torch._grouped_mm` would be the real fix, but in torch 2.8 it does not run on the A100.
* **Uneven load makes the padded backend slow.** When one expert takes most tokens, padding every expert to its size wastes too much, so the layer falls back to the loop. The collapsed and freshly upcycled runs therefore ran 2–3× slower: imbalance is a throughput problem before it is a quality problem.
* **The scaling factor I nearly forgot.** My first slice conversion was exact only in the tests' float64 world with the factor set; without it, the jump is +4.04. I kept that mistake as an arm of the study, and it turned out to be one of the most informative.
* **A z-loss that destroyed routing.** I added it as a "stability" control expecting no change. It was the worst run in the study, and the reason (above) is an interaction I had not thought about.
* **Modal caps an account at 10 concurrent GPUs**, my logs were invisible until a job ended (fixed with a thread that commits the volume every minute), a repo folder that was being written broke an image build, warm containers from a previous deployment picked up new jobs and failed on run names they did not know, the k = 32 growth ran out of memory on 80 GB (fixed with expert recomputation and a chunked head), and **the first account ran out of credit** before the last ten runs. Those ran in a second Modal workspace from the same checkpoints and data, uploaded from this machine, on the same GPU type and code.

---

## The MoE layer, in brief

[`moelab/moe.py`](moelab/moe.py) is one module; every design choice discussed here is a field of `MoECfg`:

```python
logits = x @ W_router.T                          # fp32 (router_fp32) or bf16
scores = softmax(logits) | sigmoid(logits)       # score
choice = topk(scores + bias, k)                  # bias only for choosing (DeepSeek-V3); Gumbel top-k if probabilistic
w      = scores[choice] / sum(scores[choice]) * route_scale     # norm_topk, routed scaling factor (DeepSeek-V3)
# dispatch: sort the N·k (token, expert) assignments by expert (k-major, so first choices win capacity),
# optionally drop beyond capacity (GShard / Switch), run every expert's SwiGLU, weight, scatter back, + shared expert
y      = shared(x) + Σ w_i · E_i(x)
aux    = α·Switch(f, P) at scope g  +  seq_aux·Switch per sequence  +  z_loss·logsumexp²
after each step:  bias_i += γ · sign(mean load − load_i)
```

**Tests** ([`tests/test_moe.py`](tests/test_moe.py), 24 tests, CPU, float64): a worked router example (0.55 / 0.45 softmax, 0.507 / 0.493 sigmoid) and a bias example; the Qwen3-30B-A3B accounting, capacity, balance-loss and expert-parallel arithmetic (30.53B, 3.35B, 640 slots, 0.01 / 1.28, 45.1 GB, 61.9 / 87.4 GiB); grouped dispatch equal to a token-by-token reference, gradients included, for all backends; copy and slice upcycling exact; growth with k × m exact; renormalised top-1 giving the router exactly zero language gradient; capacity dropping; the bias sign rule; probabilistic selection reaching every expert without duplicates.

## Repository

```
moelab/                 moe.py (the layer) · model.py (GPT, dense or MoE) · upcycle.py (8 conversions, 3 growths)
                     train.py (one run = one dict; writes the logs) · experiments.py (every run of the study)
                     analysis.py (specialisation, pruning, super experts, EP simulation) · theory.py (parameter / FLOP / memory arithmetic)
                     probe.py (step cost) · gif.py (animated loads) · viz.py · data.py · store.py · profiles.py
notebooks/           01 dense · 02 the seam · 03 balance · 04 growing · 05 inside   (executed, with outputs)
logs/full/           every run: <name>.log (console) + <name>.jsonl (per 10 steps, per layer, per expert)
results/full/        every run and analysis as JSON
figures/             every figure and GIF in this README · docs/  the companion site
tools/               modal_app.py (all GPU work) · spawn.py · cells/*.md → build_notebooks.py · export_site.py · dryrun.py
tests/               test_moe.py
```

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q tests                                    # 24 tests, CPU, ~30 s

MOELAB_GPU=H100 modal deploy tools/modal_app.py
modal run tools/modal_app.py --task prep                     # 105M + 2M FineWeb-Edu tokens
python tools/spawn.py wave:dense                             # then, once dense50 exists:
python tools/spawn.py wave:seam wave:balance wave:stageA     # then, once stageA exists:
python tools/spawn.py wave:growth wave:lr wave:balance-seeds
python tools/spawn.py analyze:model:up-shared analyze:model:moe-scratch analyze:wins:up-shared analyze:ep:up-partition analyze:settle analyze:scope
python tools/spawn.py nb:01 nb:02 nb:03 nb:04 nb:05          # notebooks read the cached results
python tools/export_site.py                                  # docs/data.js for the site
```

`MOELAB_PROFILE=quick` runs every code path on a CPU in minutes; `colab` runs the main comparisons at a fifth of the tokens.

## References

* N. Shazeer et al. *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, 2017
* W. Fedus, B. Zoph, N. Shazeer. *Switch Transformers*, 2021 (aux loss, capacity, fp32 router, ⅒ init)
* B. Zoph et al. *ST-MoE*, 2022 (router z-loss)
* A. Komatsuzaki et al. *Sparse Upcycling*, 2022 · T. Nakamura et al. *Drop-Upcycling*, 2025
* D. Dai et al. *DeepSeekMoE*, 2024 (fine-grained and shared experts) · DeepSeek-V3 report, 2024 (bias balancing)
* L. Wang et al. *Auxiliary-Loss-Free Load Balancing*, 2024 · Qwen team, *Global-batch load balancing*, 2025
* N. Muennighoff et al. *OLMoE*, 2024 · Mixtral routing analysis, 2024 · *Super Experts*, 2025 · *REAP*, 2025
* T. Gale et al. *MegaBlocks*, 2022 (dropless) · Komatsuzaki et al. *Sparse Upcycling*, 2022 · Qwen Team, *Qwen1.5-MoE*, 2024 (partitioned upcycling); clone-family collapse and probabilistic selection are examined in this repo
* The papers behind every claim: [`papers/moe/INDEX.md`](papers/moe/INDEX.md) and [`papers/deepseek/INDEX.md`](papers/deepseek/INDEX.md)
