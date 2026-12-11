# Digest 03 — HF MoE handbook §3.4 Experts, §3.5 Block layout, §3.6 Training
Source: `references/hf-moe-blogpost-md/3-anatomy-of-moe-training.md` lines 571–1092. Own words; short quotes only. Footnote bodies ([^n]) are NOT in the markdown, so arXiv ids exist only where the text gives a link; otherwise paper is named by author/model. "figure only" = number not printed in prose.

---
## 1. Per-subsection summary (all concrete numbers)

### 3.4 Experts
**Reference table (3.4).** routed-of-total, expert width, shared: DeepSeek-V4.1-Flash 6/384 w2304 +1 shared w2304 (SwiGLU clip 10); GLM-5.3 8/256 w2048 +1 w2048; Kimi K3 16/896 w3072, 2 shared w3072, latent 7168→3584, SiTU-GLU caps 4 and 25; LongCat-Flash 12 of 768 (256 of 768 are identity experts) w2048, no shared, 18.6B–31.3B active, avg 27B; MiMo-V2.6-Pro-RL 8/384 w2048 none; Nemotron 3 Ultra 22/512 w5120, latent 8192→2048, 1 shared w10240, ReLU²; Qwen3.8 2.4T-A95B 10/512 w2048 +1 w2048; Step 5 Preview 8/352 w1536 +1 w1536, SwiGLU clip 7.

**Count and size (granularity).** Halve width, double count and top-k → same total & active params (ladder: coarse → 16×d/2 top-4 → 32×d/4 top-8). Liew et al., 18-layer model, total/active fixed: loss fell each finer cut up to 128 experts of d/4 top-8, 2.334 → 2.297 (gap 0.037); finer gave nothing more. [3.4] Released shapes: gpt-oss-120b top-4/128 and Trinity Large top-4/256 (full-width); Mistral Small 4 top-4/128 (half width); Qwen3.5-35B-A3B top-8/256 (quarter width). Costs: smaller GEMMs → lower TFLOP/s; more token copies dispatched.
**Sparsity (more params, fixed active).** LongCat n-gram-embedding-table vs more experts at 280M active: tables beat extra experts by ~0.01 (at ~17× active params) once experts already held ~12× active; tables added when experts were only ~4× lost from the start. On English val loss experts won again once tables held a bit over 40% of params; LongCat rule: ≤50% of params in tables. Kimi K2: 384 experts top-8; LongCat-Flash-Lite 31.4B of 68.5B params in n-gram tables.
**Cluster-optimal sparsity (Sarkar et al.).** Fitted loss law + throughput model: choosing by FLOPs → sparsest grid point; choosing by cluster time → less sparse, predicted loss 0.031 nats below the sparsest. (Specific sparsity values: figure only.)
**Latent MoE.** Project token d→ℓ before dispatch, experts run on ℓ, project up after combine. At same expert params/compute/traffic you afford α=d/ℓ times more experts and α× larger top-k. NVIDIA 73B-A8B ablation: +4.6 MMLU-Pro vs standard MoE at equal total/active; small-scale replication lowered perplexity (number not given). Cost: two d×ℓ projections; serving throughput from 12% lower (concurrency 1) to slightly higher. Shipped: Nemotron 3 Super/Ultra, Kimi K3. Kimi K3 saw activation blow-ups in routed branch at 2.8T params; fix = RMSNorm before up-projection, routed scaling factor 1.0.
**Shared experts.** DeepSeekMoE idea: shared expert absorbs common knowledge, routed ones specialise; improved most benchmarks at equal compute. Qwen3 dropped it, Qwen3-Next re-added behind sigmoid gate, Qwen3.5 kept. From-scratch loss at equal compute: Pangu Ultra MoE and Sun et al. expert-threshold models −0.01 to −0.02 with shared; OLMoE and Li et al. small-MoE sweep: nothing/slightly worse. Router-freedom cost: 32 experts, 4 active: 4,495 choices of 3 vs 35,960 choices of 4. Mellum2: shared added without lowering routed top-k → no quality gain, slower inference. Share of output weight (Megatron, weight-1 add, routed weights sum to factor f): 1/(1+f) → 29% at f=2.5, 50% at f=1 (GLM-4.5-Air, Mistral Large 3 use 1). Qwen gate moves share between 0 and 50%; parallel dense FFN (Grok 2) holds >½. Recommended comparison: give shared the routed width and replace one routed slot.
**Variable compute.** LongCat zero-computation experts: router picks 12 from 512 FFN + 256 identity; a bias targets avg 8 FFN experts/token; std of count rose to ~2.5 in pre-training; ablation: lower loss at matched compute. MoDSE (Xiaomi) and Wang et al.: mixed-width experts gain in small models; Li et al. no gain (two fixed-top-k pools → uniform compute). GroveMoE: ~30% slower than Qwen3-30B-A3B (separate kernels). Default advice: one width, fixed top-k.
**Activation.** SwiGLU (DeepSeek-V3, Qwen3, Kimi K2) or ReLU². Step 3.5 Flash: 1–2 experts developed fast-growing output norms while loss barely moved; rogue expert norm 14× → ~5,700× median (layer 45). SwiGLU/ReLU² outputs grow ∝ scale²; Expert-Specific PolyNorm grows linearly. Ling 7.9B MoE: clipped SwiGLU matched plain SwiGLU's 17-benchmark average; Ling FP8 run: clipping delayed but didn't remove spikes, one at ~step 77,000. Step 3.5 Flash clipping held norms at indistinguishable loss (branch started mid-run). K-EXAONE 2.0 plain SwiGLU hidden-unit peak 6,862 at last layer (clamp off). Figure setting: clamp 10 or SiTU-GLU gate cap 4 + up cap 25 both stop a unit at ~100. PolyNorm: −0.02 avg val loss vs SwiGLU in OLMoE-1B-7B (Zhuo et al.); Motif 3 only effective rank. Clip values in use: Step 5 7, DeepSeek V4.1 Flash/GigaChat 3.5/Hy4-preview 10, Kimi K3 smooth caps. Megatron SwiGLU clamp: gate clamped max-only, linear clamped ±val; SiTU = s·tanh(x/s)·sigmoid(x); gated-GLU upcycle uses `glu_linear_offset`=0 with clamp.
**Watch signals:** grouped-GEMM time & TFLOP/s/GPU, tokens/expert, `fc2_latent_proj` output norm, shared-vs-routed branch ratio, mean/spread of compute per token, max/median expert output norm per layer.

### 3.5 Block layout
Table: DeepSeek-V3 first 3 dense + 58 MoE; DeepSeek-V4.1-Flash all 40 MoE (mHC residuals); GLM-5.3 first 3 dense + 75 MoE; Kimi K3 first 1 dense + 92 MoE; Llama 4 Maverick alternating (dense first); LongCat-Flash shortcut-connected macro-blocks; MiMo-V2.6-Pro first 1 dense + 69 MoE. All-MoE: Qwen3, gpt-oss, MiniMax M2, Llama 4 Scout.
**Dense layers.** Fewer all-to-alls, fewer params. Ling 60-layer models: first 1–3 layers dense barely changed efficiency at matched FLOPs (efficiency leverage ≈1). Balance argument is weakly evidenced: DeepSeekMoE saw first layer balance converge slower; Ling says dense-first eases it but only reports loss. Counter-evidence: Nucleus-Image (image MoE) diverged without 3 leading dense layers; DeepSeek-V4 hashes its first 3 MoE layers; Solar Open all-MoE + sequence-wise aux loss; Sigma-MoE-Tiny (1 of 96 experts) lower layers collapsed with aux only (router probs → uniform while experts starved), fixed by activating more experts in first 8 layers early then dropping to 1; Motif 3 (2 dense first) still saw first MoE layers balance worst; ERNIE 5.0 text: no severe first-layer imbalance. Megatron: `--moe-layer-freq` list, e.g. `([0]+[1]*15)`.
**Block wiring.** Parallel block (North Mini Code, Moondream 3): dispatch overlaps attention, combine stays exposed. Shortcut-connected MoE (LongCat-Flash, ScMoE Pos-2 preferred) hides combine too; router reads stream from before the overlapped compute. Illustrative figure: exposed all-to-all share 33% → 7% (illustrative only). Quality: Cai et al. ScMoE Pos-1 slightly higher zero-shot avg than top-2 MoE; LongCat loss curves with/without shortcut virtually indistinguishable; AMD FarSkip-Collective/Instella-MoE matched MoE-block average after 200B tokens though lost on MMLU & HumanEval+. Speed: ScMoE 1.12–1.14× faster on one 8-GPU NVLink node; Instella-MoE +12.7% pretrain throughput; LongCat exposed comms 25.3% → 8.4% (EP groups of 32). Megatron: `--moe-shortcut-connection` + `--moe-shortcut-parallel` (both needed), incompatible with FSDP, CUDA graphs, full recompute, `--moe-shared-expert-overlap`.

### 3.6 Training
Failure history: Switch Transformer diverged in bf16; 2 of 6 ST-MoE baseline runs unstable; routing collapse is self-feeding.
**Table:** DeepSeek-V3 AdamW, 1 MTP, clip 1.0, embedding/head/gating/norm/attention BF16-or-FP32 under FP8; V4.1-Flash Muon (linear) + AdamW (norm, non-matrix), SwiGLU clip 10; Kimi K3 Muon (per-head attention updates), weight clipping, attention output FP32, 1 MTP; LongCat-Flash 14-layer model stacked to 28, Adam-family with hyperparameter transfer, hidden-state z-loss, router-gradient monitoring, **Adam eps 1e-16**, deterministic compute; Step 3.5 Flash Muon w/ Polar Express in FP16, 3 MTP heads, clip 1.0, expert activation clipping.
**Upcycling.** Expert as wide as dense MLP = full copy, narrower = slice (Megatron example: dense 8192, experts 1024 → 8 slices copied into 8 each of 64 experts). Megatron saves at iteration 1 with no optimizer state → fresh optimizer & schedule. Komatsuzaki: continued dense schedule; reused optimizer state only for vision (no gain on language). From-scratch catch-up: OLMoE after 500B tokens (25% of dense's 2T); Komatsuzaki 120% of dense checkpoint compute; OLMoE: HellaSwag/MMLU level ~500B, train/val loss slightly higher until ~600B. Copies tie under top-2 (token picks expert + copy equal weight); fixes: perturb copies, random new experts (untrained weight), Expert Upcycling 32→64 copying router rows, K-EXAONE 2.0 random rotation 128→256, Drop-Upcycling half re-init, EMO Gaussian. Megatron upcycle scale (arXiv 2410.07524): pre-softmax: act_scale = expansion·g²/topk, else g; weight scale = act_scale^(1/3) for gated/ReLU², ^(1/2) otherwise.
**Optimizer.** Muon: orthogonalise update, shape-only scale → step independent of gradient size. Megatron/DeepSeek-V4 orthogonalise each expert matrix separately, so a rarely-picked expert moves as far as busy ones (but with few tokens per step the update is low-rank/noisy; keeps moving along momentum with zero tokens). Moonlight (3B active/16B total): significantly better with Muon vs AdamW, compared at ~1.2T tokens. Router: DeepSeek-V4 router on Muon; Qwen3.8-Next moved router to AdamW after early destabilisation; Lau & Su (OLMoE-1B-7B-shaped + downsized gpt-oss): AdamW router slightly worse than row-normalised/left-spectral updates under Muon. Recipe: `--optimizer muon`, `--muon-extra-scale-factor 0.2` (default 1.0 diverged on dense 7B in Mellum2), `--moe-router-skip-muon` optional. Muon: experts can collapse, too-large scale diverges, bf16 orthogonalisation unstable. Not with FSDP; undefined for stacked [E,N,K] weight under layerwise dist optimizer.
**MTP.** One extra transformer layer per extra token; hidden + next embedding, two RMSNorms, concat 2d→d projection, shared head. DeepSeek-V3 better on most benchmarks at both scales. Cost: ~37% longer early steps with 1 MTP layer on 256-node runs (PP 8 didn't fix); Mellum2 7% on 14B MoE; Ling 2.0 MTP layer ≈1.7× a MoE layer's compute, pipeline repartition gained 40% E2E. Loss factor: DeepSeek-V3 0.3 for first 10T tokens then 0.1; Mellum2 0.1. OOM: 53 layers on 4 PP stages with MTP.
**Stability.** Loud (spike/NaN) vs quiet (routing collapse, dead/rogue expert; loss flat). Megatron: NaN check + `--rerun-mode validate_results`; `--check-for-spiky-loss` / `--check-for-large-grads` flag value ≥10× max of first 100 seen. Guards: grad clip (V3, Step 3.5 at 1.0), SwiGLU clamp, expert-activation clip, FP32 for sensitive ops, hidden-state z-loss (LongCat). Simulated loss alarm: 0.1 above best loss so far (Qwen3.8-Next criterion). Signals: MaxVio (collapse), min expert norm/median (dead), max/median (rogue), router z-loss.

---
## 2. Ablation / experiment table
| Setting varied | Arms | Scale | Metric | Result | Verdict | § |
|---|---|---|---|---|---|---|
| Expert granularity (Liew) | coarse → … → 128 experts d/4 top-8 → finer | 18 layers, total/active fixed | loss | 2.334 → 2.297; finer no gain | go finer to a point | 3.4 |
| Spend of extra params (LongCat) | more routed experts vs n-gram tables | 280M active | val loss | tables −0.01 better at ~17× active params once experts ≈12×; worse if experts ≈4×; experts win again >~40% of params in tables | tables ≤50% params | 3.4 |
| Cluster-optimal sparsity (Sarkar) | fixed FLOPs vs fixed cluster time | fitted law, one cluster | predicted loss | time-optimal is less sparse; 0.031 nats below sparsest | model-based, not measured | 3.4 |
| LatentMoE (NVIDIA) | LatentMoE vs standard | 73B-A8B | MMLU-Pro | +4.6 pts | helps; small replication lowered ppl | 3.4 |
| LatentMoE serving | latent vs std | serving | throughput | −12% @conc 1 … slightly higher at some | cost | 3.4 |
| Shared expert (DeepSeekMoE) | +1 shared vs none | equal compute | benchmarks | improved on most | helps | 3.4 |
| Shared expert (Pangu, Sun et al.) | with/without | from scratch, equal compute | loss | −0.01 to −0.02 | small gain | 3.4 |
| Shared expert (OLMoE, Li et al.) | with/without | small MoEs | loss | none / slightly worse | no gain | 3.4 |
| Shared w/o lowering top-k (Mellum2) | +shared | ? | quality, inference | no gain, slower | avoid | 3.4 |
| Zero-computation experts (LongCat) | with vs without identity experts | matched compute | loss | lower with | helps | 3.4 |
| Mixed-width experts (MoDSE, Wang) | mixed vs equal | small | quality | gain | helps (cost: kernels) | 3.4 |
| Mixed-width (Li et al.) | two pools fixed top-k | small | quality | none | no uniform compute | 3.4 |
| GroveMoE | mixed sizes | vs Qwen3-30B-A3B | inference speed | ~30% slower | cost | 3.4 |
| SwiGLU clip (Ling) | clip vs none | 7.9B MoE | 17-bench avg | match | neutral | 3.4 |
| SwiGLU clip, FP8 (Ling) | clip | FP8 run | spikes | delayed, spike ~step 77k | not a cure | 3.4 |
| Activation clip (Step 3.5) | clip vs unclipped (mid-run branch) | large | loss, outlier norms | norms held, loss same | works (weak design) | 3.4 |
| PolyNorm vs SwiGLU (Zhuo) | 2 | OLMoE-1B-7B | val loss | −0.02 | thin evidence | 3.4 |
| Dense-first layers (Ling) | 1–3 dense vs all MoE | 60-layer | efficiency @FLOPs | leverage ≈1 | cheap, harmless | 3.5 |
| First dense removed (Nucleus-Image) | 3 dense vs none | image MoE | stability | diverged without | domain-specific | 3.5 |
| Early-layer fixes (Sigma-MoE-Tiny) | aux-only vs more experts early | 1-of-96 | collapse | aux-only collapsed lower layers; fix worked | — | 3.5 |
| ScMoE Pos-1 (Cai) | shortcut vs std top-2 | LLaMA2-style | zero-shot avg | slightly higher; 1.12–1.14× faster | ok | 3.5 |
| LongCat shortcut | with/without | large | loss curve | indistinguishable; exposed comm 25.3→8.4% | ok | 3.5 |
| FarSkip / Instella-MoE | vs MoE block | 200B tok | bench avg | matched; +12.7% throughput; loses MMLU, HumanEval+ | mixed | 3.5 |
| Upcycle vs scratch (OLMoE) | upcycled OLMo-1B(2T) vs scratch | 610B tok | HellaSwag/MMLU/loss | catch-up ~500B (25% of 2T); loss ~600B | init only | 3.6 |
| Upcycle vs scratch (Komatsuzaki) | sparse upcycling | vision/LM | compute | catch-up at 120% dense compute | — | 3.6 |
| Optimizer state on upcycle | reuse vs fresh | Komatsuzaki | quality | vision only helped | fresh OK for LM | 3.6 |
| Muon vs AdamW (Moonlight) | 2 | 3B/16B, 1.2T tok | quality | Muon significantly better | helps | 3.6 |
| Router optimizer (Lau & Su) | AdamW vs row-norm vs left-spectral under Muon | OLMoE-1B-7B-like, mini gpt-oss | loss | AdamW slightly worse | contested (Qwen3.8-Next opposite) | 3.6 |
| Muon scale (Mellum2) | 1.0 vs 0.2 | dense 7B | divergence | 1.0 diverged | use 0.2 | 3.6 |
| MTP (DeepSeek-V3) | MTP vs none | two scales | benchmarks | better on most | helps; cost 7–37% step | 3.6 |
| Ling MTP pipeline | repartition | — | E2E | +40% | systems | 3.6 |
| bf16 router (Switch, ST-MoE) | bf16 | — | stability | Switch diverged; 2/6 ST-MoE unstable | keep fp32 | 3.6 |

---
## 3. Formulas / recipes
- **Granularity ladder:** (E, k, h) → (mE, mk, h/m); total FFN = E·h·3C and active = k·h·3C constant. Total params up at fixed active = sparsity. Router weight N×d fp32.
- **Latent:** ℓ=d/α → α× experts and α× top-k at same expert params/traffic; norm before up-proj; routed scale 1.0 (K3). Kimi 7168→3584 (α=2), Nemotron 8192→2048 (α=4).
- **Shared:** keep routed width, replace 1 routed slot. Shared weight share = 1/(1+f) (f = route scale, sum of routed weights); with sigmoid gate share ∈[0,50%]. Shared reduces router combos (32 choose 4 = 35,960 vs 32 choose 3 = 4,495).
- **Variable compute:** zero-comp experts 256 identity of 768 pool; bias to hit mean 8 FFN experts; track mean and std of count.
- **Activation:** SwiGLU, clamp gate max ≤val, linear ±val, val 7–10; SiTU(x,s)=s·tanh(x/s)·σ(x); SiTU-GLU gate s=4, up cap 25 (K3). Signal: max/median expert output norm per layer.
- **Layer placement:** first 1–3 dense (DeepSeek-V3 3, GLM 3, Kimi/MiMo 1), or alternate. Megatron `([0]+[1]*15)`.
- **Block wiring:** parallel/shortcut (router reads pre-attention input); expected comm-overlap benefit only at multi-GPU.
- **Upcycle:** slice (h=H/S), weight scale act_scale^(1/3) (gated), router row copy/perturb; fresh optimizer/schedule; compare to dense continued for same tokens; monitor MaxVio per layer.
- **Optimizer:** AdamW (V3) vs Muon for 2D matrices + AdamW for norms/embeddings/non-matrix; Muon extra scale 0.2; per-expert orthogonalisation; router on Muon or AdamW; Adam eps 1e-16 (LongCat); grad clip 1.0; hidden-state z-loss (LongCat); router fp32 + router z-loss (§3.1, outside slice).
- **MTP:** loss weight 0.3 → 0.1 (DeepSeek-V3), 0.1 (Mellum2); one layer.
- **Stability checks:** NaN/inf check; large value = ≥10× max of first 100; loss alarm best+0.1; MaxVio, min/median & max/median norms.
- No LR/warmup numeric recipe for MoE is given in this slice (only "hyperparameter transfer by Adam scaling" for LongCat).

---
## 4. Rules of thumb
1. Finer experts at equal active/total help until ~128 experts of d/4 top-8 in one 18-layer test (3.4). 2. Stop finer when GEMMs/token copies dominate step (3.4). 3. Extra params: experts first, then ≤50% in n-gram tables (3.4). 4. Time-optimal sparsity is lower than FLOP-optimal (3.4). 5. Latent when you need α× experts without more traffic (3.4). 6. Shared expert gain small (0–0.02 loss); if used, replace a routed slot, same width (3.4). 7. Start with one expert width and fixed top-k (3.4). 8. SwiGLU baseline; clip only if expert norms diverge, and judge by loss too (3.4). 9. 1–3 leading dense layers cost little but don't count on them to fix early balance (3.5). 10. Watch first MoE layers after the dense block (3.5). 11. Parallel/shortcut only helps if all-to-all exposed (3.5). 12. Upcycle only if a dense checkpoint exists and run is short; init-only, first run (3.6). 13. Use Muon if you can tune it; scale 0.2 (3.6). 14. Always keep NaN checks; track MaxVio and expert norm ratios for quiet failures (3.6).

---
## 5. Comparison with moe-lab
moe-lab fixed facts: 12L×384, d_ff=1024 dense; MoE 64×128 top-8, sigmoid+bias router, `MoECfg` fields: n_experts, top_k, d_expert, d_shared, score, route_scale, norm_topk, balance, aux_alpha, aux_scope, seq_aux, bias_gamma, z_loss, capacity_factor, router_fp32, router_init, backend (loop/bmm/gmm), recompute. `ModelCfg`: n_layer, width, n_head, ffn, d_ff, `moe_layers` (tuple; empty=all), ce_chunk, rope_base. Train: AdamW lr 2e-3, warmup 2M tokens, WSD decay_frac 0.15, min_lr_frac 0.1, wd 0.0, β=(0.9,0.95), eps hard-coded 1e-8, clip 1.0, seed. Fixed init std 0.02, down/proj 0.02/√(2L). Shared output added at weight 1; routed sums to route_scale. Tracking: `track` (REAP, max-abs per expert), maxvio, dead, entropy, z.

| Claim | Status | Notes |
|---|---|---|
| Granularity helps up to ~128 experts d/4 | **Not covered** | Only 64×128 (and 16 intermediate in growth, 8×1024 in `up-copy`); fields exist (n_experts, top_k, d_expert); no matched-compute sweep. |
| Sparsity vs time-optimal | Not covered | No throughput-aware comparison; README measured only dense-wide 8× FFN. |
| N-gram tables | Not covered, needs code | |
| Latent MoE | Not covered | no field. |
| Shared expert gain small | **Partly** | `up-shared` (60 routed top-4 + shared 512) is an upcycling arm; no from-scratch shared vs none. `d_shared` exists. |
| Shared output share 1/(1+f) | Not covered | route_scale exists; shared gate absent. |
| Variable compute | Not covered | no identity experts. |
| Activation clamp / rogue experts | **Partly** | README "Super Experts": three experts up to 2,464 activation; masking them +0.0195 vs +0.0023 random (8×). `track['maxabs']` exists; no clamp, no max/median ratio, no PolyNorm/SiTU. Consistent with rogue-expert claim. |
| Dense-first layers | **Not covered but no code needed** | `moe_layers=(1..11)`. |
| Block wiring | Not covered | structural change in `Block`. |
| Upcycling catch-up | **Covered** | README: Skywork row (2×: +0.0057/+0.0054), scratch overtakes by 75M clock; Drop-Upcycling r=0.5 `up-drop`; `up-slice` router_init=0, route_scale=k (scale argument matches the blog's slice rescale; 2410.07524 formula not implemented, route_scale used instead). Fresh optimizer: `rewarm`. Resume/optimizer-state reuse: not covered. |
| Expert-clone tie / perturbation | **Covered** | grow-clone/drop/noise, prob selection, family tie-break. |
| Optimizer (Muon) | **Not covered** | AdamW only; no Muon; eps fixed 1e-8; no router optimizer separation. |
| Muon per-expert / router skip | Not covered | |
| MTP | Not covered | |
| bf16 router diverges | **Covered/contradicted at scale** | `bal-bf16-router` 4.6248 vs 4.6569 fp32, no divergence. |
| Router z-loss stabilises | **Contradicted for sigmoid+bias** | `bal-zloss` +0.29 (README). |
| Grad clip 1.0 | default arm | clip field; not swept. |
| Stability monitoring (MaxVio, dead) | **Covered** | read_stats. Min/median expert norm not logged. |
| Router init | Covered | `bal-init-big`. |
| Expert init scale | Not covered | hard-coded. |

---
## 6. New tier-0 experiments (12L×384, 64×128 top-8, 30M tokens, ≈\$0.4/run; noise floor 0.03–0.09 → any claimed effect ≤0.03 needs ≥3 seeds or is "inconclusive"). Base = `_bal(...)` style: sigmoid+bias, `trace=True`, eval_every 1.5M. Baseline for all: `bal-bias` (seed 0,1,2).

Priority = value/cost. A = config only; B = small code; C = larger code.

**P1 `gran-*` (A): granularity sweep at matched total (E·h=8192) and active (k·h=1024).** Arms: `gran-8x1024-k1`, `gran-16x512-k2`, `gran-32x256-k4`, `gran-64x128-k8` (=bal-bias), `gran-128x64-k16`, `gran-256x32-k32`. Fields: n_experts, top_k, d_expert (existing); use backend 'bmm'/'gmm' (loop slow at 256). Keep route_scale=1, bias_gamma 1e-3 (maybe scale with E; log). Metric: final val loss, + tok/s, dead count, MaxVio. Claim predicts: loss monotonic down to 128×64 (Liew 2.334→2.297, gap 0.037 ≈ noise) then flat; tok/s down. Pass: 128×64 and 256×32 vs 64×128 within ±0.03 with 3 seeds ⇒ "not detectable at this scale"; confirm if 8×1024 vs 64×128 gap > 0.06 and ordering monotone across ≥4 arms (trend across arms is stronger than single gap). Note top-1 with norm_topk=True gives router no gradient: set norm_topk=False/softmax for k=1, flag.

**P2 `shared-*` (A): shared expert at equal compute.** Arms: `shared-none` (64, k8), `shared-1slot` (64 routed, k7, d_shared=128), `shared-plus` (k8 + d_shared=128; extra compute, control), `shared-4slot` (k4, d_shared=512 — mirrors up-shared from scratch), `shared-f2.5` (1slot with route_scale=2.5, predicts shared share 29%), `shared-f1` (route_scale=1, 50%). Metric: val loss, shared:routed output norm ratio (needs a hook; B). Prediction: Δ ∈ [−0.02, 0] (Pangu/Sun), possibly 0 (OLMoE). Pass: ≥0.02 gain consistent across 3 seeds; otherwise "no effect" (the predicted effect is below noise, report as such).

**P3 `dense-first-*` (A, no code):** `moe_layers` tuples: `df-0` (all MoE), `df-1` (1..11), `df-3` (3..11), `df-alt` (odd layers 1,3,…,11). Dense layer width d_ff=1024 equals active expert width so active params match; total shrinks. Metric: val loss, tok/s, MaxVio/dead in the first MoE layer (analysis already per-layer). Prediction: df-1/df-3 ≈ df-0 within 0.03 (Ling leverage≈1); first MoE layer after dense has worst MaxVio (Motif 3). Pass/fail: loss within noise and per-layer MaxVio ranks first-MoE worst.

**P4 `init-*` (B: add `expert_init` std field to `MoECfg`/MoE init; 5 lines):** expert w_gu std ∈ {0.01, 0.02, 0.04}; down scaling with/without 1/√(2L). Predicts (handbook gives no numbers) nothing; value low-medium. Metric loss and early-step gnorm, rgnorm.

**P5 `opt-*` LR/eps/clip (A + 1 B line):** `opt-lr1e-3`, `opt-lr4e-3`, `opt-clip0` (clip huge) for MoE vs dense on `bal-dense`; eps field 1e-8 vs 1e-16 (B: add `eps` to make_opt). Claim: LongCat uses eps 1e-16 to avoid tiny-gradient truncation in rarely used experts. Metric: val loss, dead, expert-wise update stats. Predicts eps matters mostly for rare experts; here predicted effect < noise → low priority except as cheap check. Also `opt-wd0.1` (wd field exists, default 0).

**P6 `muon-*` (C: new optimizer):** `muon-all` (2D matrices Muon, extra scale 0.2; AdamW for norms/embedding), `muon-expert-flat` (Muon on E-stacked as one matrix) vs `muon-expert-per` (per-expert orthogonalise: loop over `w_gu[e]`, `w_d[e]`), `muon-router-adamw`. torch.optim.Muon (if available) accepts only 2D; per-expert needs a custom wrapper over unbind(0). Metric: val loss, tokens/expert vs update norm (replicate Fig 3.6.3), dead experts, min/median expert output norm. Predicts per-expert Muon moves rare experts more; Moonlight: Muon better at 1.2T tokens (scale gap; at 30M expect small). Pass: Muon ≥0.03 better with 3 seeds, no extra dead experts; fail if dead>baseline (collapse claim). Expensive to implement; run after P1–P3.

**P7 `clamp-*` / rogue-expert monitor (B):** add `act_clamp` field to `MoE.experts` (clamp gate max val, linear ±val) with val ∈ {none, 10, 7}, plus log per-layer max/median expert output norm in `read_stats` using `track`. Predicts at 12L×384 outputs rarely reach 100+ so clamp inert (loss equal). Value: logging only, cheap; reuse README Super Experts (2,464). Pass: clamp loss equal within noise, ratio logged.

**P8 `zc-*` zero-computation experts (C):** add n_zero identity columns to router; select top-k over E+Z; identity output=0 contribution; bias targets average FFN count 6. Arms: `zc-0`, `zc-16` (64 FFN + 16 identity, k=10 vs avg 8). Metric loss at matched average FLOPs; std of FFN count/token. Predicts lower loss (LongCat) and std→~2.5. Medium cost; sub-noise effect likely.

**P9 `parallel-block` (B/C):** in `Block.forward`: `x + attn(ln1(x)) + ffn(ln2(x))`-type parallel variant (router input = same ln'd x) vs standard; `block='parallel'` field. Predicts quality ≈ equal (ScMoE Pos-1 / LongCat) — tier-0 can't show speed. Cheap code (few lines), low value.

**P10 `latent-*` (C):** projections d→ℓ=192 (α=2) up/down around experts, double E (128) and k (16); d_expert=128. Predicts better quality at same traffic; noise-level at this scale; skip unless P1 shows finer helps.

**P11 `mtp-*` (C):** one extra layer + aux weight 0.3→0.1; skip (step-time claim not testable).

**P12 `upcycle-opt` (A-ish):** seam runs with optimizer state reuse vs fresh (need to save opt state; B). Low priority.

Recommended order: P1, P3, P2 (all config-only, 3 seeds each ≈ \$0.4×~30 runs ≈ \$12) → P7 logging, P5 → P6.

---
## 7. Papers cited (arXiv ids only where given in text)
- GLU variants (Shazeer) — arXiv 2002.05202 (Megatron comment).
- Upcycling scaling / weight-scale derivation — arXiv 2410.07524 (Megatron comment).
- Named but ids not given in slice: Liew et al. expert granularity; LongCat-Flash (n-gram embeddings, zero-computation experts); Sarkar et al. cluster-optimal sparsity; LatentMoE (NVIDIA Nemotron 3); DeepSeekMoE; DeepSeek-V3/V4; Pangu Ultra MoE; Sun et al. expert-threshold; OLMoE; Li et al. small MoE sweep; Mellum2; MoDSE (Xiaomi); Wang et al.; GroveMoE; Ling (7.9B MoE, Ling 2.0); Step 3.5 Flash; Zhuo et al. PolyNorm; Motif 3; K-EXAONE 2.0; Kimi K2/K3; Qwen3/3-Next/3.5/3.8-Next; Solar Open; Sigma-MoE-Tiny; ERNIE 5.0; Nucleus-Image; ScMoE (Cai et al.); FarSkip-Collective / Instella-MoE (AMD); Komatsuzaki et al. sparse upcycling; Drop-Upcycling; Expert Upcycling; EMO; Moonlight; Lau & Su; Switch Transformer; ST-MoE.
