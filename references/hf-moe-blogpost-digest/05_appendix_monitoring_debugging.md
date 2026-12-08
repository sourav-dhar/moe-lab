# Digest 05 — Appendix A (monitoring + debugging index) and the end-of-post flag/bibliography block

Source slice: `A-appendix.md` (A.1, A.2, "Code, configs and data") and `5-conclusion.md` (flag block). Written in my own words; recipes target Megatron commit `d6316eb45` per the source. Where the source gives no number, I say "no threshold given" rather than invent one; my own suggested thresholds are labelled **[mine]**.

moe-lab status legend: **LOGGED** = already produced by `moelab/moe.py::read_stats` / `train.py` row; **PARTIAL** = something close exists; **NEW** = absent. What moe-lab logs today (verified in code): per layer `counts`, `maxvio` (= (max-mean)/mean of the logging window's counts), `dead` (# experts with zero count), `entropy` (mean entropy of the *full normalised router distribution*), `z` (mean logsumexp² of logits), `dropped` (fraction when capacity_factor>0), `bias_absmax`; per step `loss`, `aux`, `lr`, `gnorm` (global post-unscale, pre-clip norm), `rgnorm` (router-grad norm); run-level tok/s, peak GiB; `analysis.py` has `capture` (top-k ids+weights via `s.capture`), `mutual_info` (expert × token-class/topic), REAP/maxabs per-expert tracking (`s.track`), `ep_sim` (rank load simulation), `family_similarity`.

---

## 1. Monitoring metrics the appendix recommends

Section ids: A.1 sub-headings are given as "A.1/<name>"; "(3.x)" are the main-text chapters the appendix points back to (not in my slice; I cite them as the appendix does).

### 1.1 Router statistics

| # | Metric | Definition / formula | How to compute (own words + pseudo-code) | Healthy vs unhealthy | Section | moe-lab |
|---|---|---|---|---|---|---|
| R1 | Per-layer aux loss | Balancing loss logged with its coefficient divided out, one slot per layer (`--moe-per-layer-logging`) | Megatron records `aux_loss/coeff` into a metrics tracker indexed by layer number, then writes `moe/<name>_layer_<i>` scalars. `rec(name, aux/coeff, layer)` | Equals 1 for flat router probabilities **regardless of load**, so 1 does NOT mean balanced (A.1, 3.3). Use MaxVio instead. No other threshold given | A.1/Router stats/Per-layer losses | **PARTIAL**: `aux` is logged as one *summed* scalar over layers, coefficient included; no per-layer split |
| R2 | Per-layer z-loss | `z = mean_t logsumexp(logits_t)^2`, logged / coeff | Same tracker. sqrt(z) = RMS of logsumexp over tokens | Rising z before a spike → logit growth (3.1). A *flat* z before a NaN points at a hardware/backward problem instead (A.2). No numeric threshold | same | **LOGGED** per layer (`z` in `layers[i]`, mean over window; unscaled by coeff) |
| R3 | Expert token counts `c` | Tokens per expert after dispatch (post-capacity/padding) | Hook on grouped-GEMM writes jsonl `tpe` vectors every N iters (`--save-tokens-per-expert-interval`). Keep zero experts. | — | A.1/Expert counts | **LOGGED** (`counts`, window-summed) |
| R4 | MaxVio | `max(c)/mean(c) − 1`; 0 = even; undefined if all zero | `mv = c.max()/c.mean() - 1`. Must include zero-count experts in mean. Choose scope: *micro-batch* (join local vectors across one EP group), *global batch* (sum counts over micro-batches AND data replicas first), *sequence* (per-sequence counts). Averaging micro-batch MaxVio ≠ global MaxVio. Keep PP stages / MTP depths / interleaved chunks separate | 0 = ideal; example: [2,2,4,0] → 1.0. No "alarm" value given; relate to step time via 3.3 | A.1/Router stats/Expert counts and MaxVio | **LOGGED** but *scope = log window (≈ global-batch × log_every)*, not per micro-batch / per sequence. moe-lab formula: (max−mean)/mean — identical |
| R5 | Load per EP rank | Sum counts of experts placed on each rank; busiest rank vs mean | `rank_load[r]=sum(c[experts_of(r)]); mv_rank = max/mean-1` | Several busy experts on one GPU concentrate work; read with R4 (3.3, 3.7). With capacity/padding the grouped counts are post-drop; use unpadded router assignments for true demand | A.1/Load per rank | **PARTIAL**: `analysis.ep_sim` simulates GPU load offline from captures; not in the training log |
| R6 | Per-sequence MaxVio | MaxVio of expert-count vector within each sequence, summarised per layer | Needs token→sequence map: for `[S,B,H]` layout row `s*B+b` is sequence b. Per sequence: `bincount(idx[seq]).` incl. zeros → MaxVio; then mean/percentiles per layer. Packed sequences need true boundaries; CP/SP need token positions | No threshold given. Relevant when using seq-level aux loss / domain specialisation (3.3 Scope) | A.1/Routing diagnostics/Per-sequence balance | **NEW** (moe-lab has `seq_aux` *loss* but never reports per-sequence MaxVio) |
| R7 | Dead experts | (my gloss of "empty expert") counts==0 | `sum(c==0)` | Appendix only says empty experts must be listed separately and stay in the mean; A.2: dead experts despite aux loss → coefficient too small | A.1 (expert counts / output norms), A.2 | **LOGGED** (`dead`) |

### 1.2 Routing diagnostics (trace-based, short capture runs)

| # | Metric | Definition | Compute | Healthy vs unhealthy | Section | moe-lab |
|---|---|---|---|---|---|---|
| T1 | Expert-selection trace | Selected expert ids per token per layer before dispatch (`--moe-routing-trace-path`, needs eager mode: `--cuda-graph-impl none`) | Forward hook on every router; if 2nd output is a bool routing map, `nonzero` it and reshape to `[N, topk]`; copy to CPU async. Ids follow map order, so sort by reconstructed weight to find "leading expert". Dropped assignments can cause a record to be skipped → treat as missing, not zero | n/a (infrastructure) | A.1/Capturing expert selections | **LOGGED on demand**: `s.capture` stores `(idx int16, w)`; `analysis.capture()` |
| T2 | Counts/MaxVio from trace | Same as R3/R4 but from ids, no logits needed; per-call plus per-(layer,rank,step) sums | `counts=bincount(ids)` | Summaries cover only captured tokens; a global-batch figure needs all forwards + replicas, TP duplicates removed | same | derivable from capture; **NEW as a stored stream** |
| T3 | Mixture weights (reconstructed) | From logits: apply the run's score fn (softmax/sigmoid/sqrt-softplus), normalisation and scale, on the *selected* experts; bias affects selection only, exclude from weights. `w`=final weights incl. scale, `q=w/sum(w)` | Logits recomputed by hook under `no_grad`, saved bf16 → *approximate* (also omits router linear bias, snapshot of weights at first call) | see sub-metrics below | A.1/Mixture weights | moe-lab has exact `w` in capture (fp32) |
| T3a | Largest weight | `max(w)` (use `max(q)` to compare across scale factors) | per token → per-layer summary | Concentration indicator; no threshold given | same | **PARTIAL** derivable from capture; **NEW** as logged scalar |
| T3b | Selected-weight entropy | `H=-Σ q log q`, range 0..log k; 0 at top-1 | per token | Higher = more equal weights; A.2: "top-k weights all equal (flat gate)" → learns badly, see 3.1 sharpness. Example: [0.75,0.25] → 0.562 nats | same | **NEW** (moe-lab `entropy` is over the *full-E* distribution, a different quantity) |
| T3c | Max1/Max2 | largest weight / second largest; undefined at top-1 | per token | ≈1 = near-tie among leaders (fragile ordering); example [0.75,0.25] → 3 | same | **NEW** |
| T3d | Estimated mixture RMS | `sqrt(Σ q²)` (or with `w`, incl. scale) — RMS of the mixed output relative to one expert, assuming equal-RMS, uncorrelated expert outputs (3.1) | per token | Ties routed-scale to residual-stream magnitude; no threshold | same | **NEW** |
| T3e | Top-k probability mass | For pre-softmax routing: sum of full-softmax probs of the chosen k, before scaling. Not meaningful for raw sigmoid/sqrt-softplus scores | per token | no threshold given | same | **NEW** (cheap; moe-lab has `scores` in `route`) |
| T4 | Nodes reached per token | distinct destination nodes among a token's k experts; mean & max per layer; needs expert→node map (and source node, to exclude local) | `len(set(node_of[e] for e in ids[t]))`; bytes need hidden width × dtype × dispatcher copy policy (per expert vs per destination node) | Drives all-to-all fan-out (3.7); A.2: "every token's all-to-all reaches every node" → group-limited routing | A.1/Nodes reached per token | **NEW** (only relevant if simulating multi-node; `ep_sim` could be extended) |
| T5 | Dropped fraction | `1 − K/(N·topk)`, K = surviving assignments, N = valid tokens (exclude masks/quant-padding rows). Counts lost token-expert pairs, not lost tokens | Use a live hook on the final routing map (saved traces can skip drop records) | A.2: with a capacity factor and a loss lag vs dropless, drops are "not logged" by default — so measure it | A.1/Dropped assignments | **LOGGED** (`dropped`, same formula) |
| T6 | fp32 flip rate | Fraction of tokens whose selected *set* changes when router is computed in fp32 vs the run's precision; compare sets, not order | `install_fp32_flip_hook(router)` for one eager forward, TF32 off, on a bounded token sample; supports plain token-choice only; both paths start from the same live input precision, so it measures routing disagreement, not loss impact (3.1) | No threshold given; high flips motivate `--moe-router-dtype fp32` | A.1/Precision flips | **NEW**. moe-lab already has `router_fp32` flag, so the experiment is `topk(bf16 logits) vs topk(fp32 logits)` on one batch: **cheap** |

### 1.3 Expert-activation metrics

| # | Metric | Definition | Compute | Healthy vs unhealthy | Section | moe-lab |
|---|---|---|---|---|---|---|
| E1 | Per-expert mean output L2 norm | mean over that expert's tokens of ‖out‖₂ (fp32); token RMS = norm/√width for cross-width comparison | Dump fc2 outputs + per-expert counts (`--save-activations-interval`, last micro-batch only, copies to CPU → short runs, no CUDA graphs / recompute). Split rows by counts, norm per row, mean per expert. Do NOT norm the concatenated rows (mixes magnitude with count). Merge observations via `sum_l2` and `rows`. With expert-TP>1 combine partial vectors first. Exclude padding | See E2. Caveat: fc2 outputs may already include routing weight → small norm can just be small weight; keep weight placement fixed across comparisons | A.1/Expert activations/Per-expert output norms | **PARTIAL**: `s.track` records REAP score (Σ w·‖o‖), count and max-abs per expert (`moe._track`), only on the loop backend; unweighted mean norm is derivable (reap uses weighted) |
| E2 | Max-to-median / min-to-median of mean norms | `max_e mean_norm / median_e mean_norm` and min analogue, over experts that got tokens; undefined if median 0 | median must be over the whole layer (join EP shards) | A.2: climbing max/median before a spike → clamp activation (3.4); drift from layer median with flat loss → collapse/dead/rogue expert (3.6/3.3). No numeric threshold given | same; A.2 | **NEW** |
| E3 | Latent up-projection RMS in/out | RMS of `fc2_latent_proj` input vs output (RMS handles width change); optionally also pre-norm sample with `--moe-use-norm-before-up-proj` | dump input/output0 | Growth across the up-projection locates blow-up source (3.4); A.2: exploding activations with latent MoE → norm before up-projection | A.1/Latent up-projection | **none** (moe-lab has no latent MoE) |
| E4 | Shared vs routed ratio | per token `‖shared‖/‖routed‖`, shared after optional gate, routed after unpermute+combine (+latent up-proj); keep zero denominators separate | `ExpertWatch` context manager around one eager forward (all-to-all dispatcher, TP=ETP=1, no shared-expert overlap, unpadded, no quant). Routed recovered as total − shared (rounding noise: capture directly if routed ≪ shared) | Compares magnitude only; branches can still cancel/reinforce. No threshold given | A.1/Shared and routed contributions | **NEW**. Easy in moe-lab: `y_shared` and routed `y` are separate tensors in `MoE.forward` |

### 1.4 Run health

| # | Metric | Definition / compute | Healthy vs unhealthy | Section | moe-lab |
|---|---|---|---|---|---|
| H1 | LM loss + grad norm | keep next to router metrics | A.2: grad norm + load-balancing loss jumping a few iters before NaN (their 7B-A1B) | A.1/Run health | **LOGGED** (`loss`, `gnorm`, `rgnorm`) |
| H2 | Throughput (`--log-throughput`) | TFLOP/s | drop → 3.3/3.7 profile | same | **PARTIAL** tok/s end-of-run, timing per step excluded warm-up |
| H3 | Parameter norm (`--log-params-norm`) | cross-rank L2 of all params; blocking all-reduce (~1.5 s cold, ~10 ms steady per source comment) | Flat param norm before NaN is a symptom of hardware/backward-born NaN (A.2) | same | **NEW** (trivial single-GPU: `sqrt(sum p²)`) |
| H4 | Zeros in grad (`--log-num-zeros-in-grad`) | count of exact zeros across grads (exclude structural padding). For expert-specific underflow, count zeros in expert-weight grads *after accumulation, before optimizer*, and compare against a BF16 run of same config | Higher zero fraction than BF16 baseline = underflow (3.7). No threshold | same | **NEW** (cheap-medium: `(g==0).sum()` per tensor, needs a sync only on log steps) |
| H5 | Max attention logit (`--log-max-attention-logit`, needs TE ≥ 2.9) | all-reduce MAX over DP×CP of per-layer running max of pre-softmax attention scores; global max | Growth = attention-logit blow-up (the QK-clip use case). No threshold | same | **NEW** (needs hook in attention; medium) |
| H6 | NaN/Inf check on grad norm | per-bucket `grad.norm()` before DP all-reduce; NaN → fatal rerun (0.1% tolerance for non-deterministic FA backward); disable via `--no-check-for-nan-in-loss-and-grad` | Default on. Rerun on another GPU distinguishes faulty GPU from reproducible NaN (3.6) | same; A.2 | **PARTIAL**: moe-lab detects non-finite *loss* (`diverged`) and stops; no grad-norm check / rerun |
| H7 | Per-rank forward/backward timing (`--timing-log-level 2 --timing-log-option all`) | group ranks by PP stage to find slow stage (incl. MTP stage) | then profile stage (3.7) | A.1/Timing and memory | n/a (single device); step time logged |
| H8 | Peak memory per rank | reset CUDA peak stats at start of a warmed interval; read `max_memory_allocated()` at end; max over ranks | A.2: Megatron logs DP rank 0 only → one rank can OOM while logged peak looks fine | same | **LOGGED** (peak GiB) |

Practical rule from the appendix: collect traces/activation dumps in **short diagnostic runs separate from throughput runs**; record config + rank layout with each capture; disable interleaved PP and activation recompute during count capture (they alias layer ids / double hook calls).

---

## 2. Debugging index (A.2) — 42 rows, symptom → cause → check → fix

The appendix's table has columns Tag | Symptom | Read. "Likely cause / check / fix" below are my compression of the pointer text (the appendix itself only names the section to read plus a few parenthetical reasons); items not stated by the source are left as "see section".  Tags: slow, OOM, blows up, learns badly, won't start.

| # | Tag | Symptom | Likely cause (per source) | Check | Fix / where to read |
|---|---|---|---|---|---|
| 1 | slow | throughput drop | imbalance, comms, general | MaxVio; profile | 3.3, 3.7 profiling |
| 2 | slow | half the single-node step is all-to-all | imbalance first, then unhidden comms | MaxVio, then overlap in profile | 3.3 balance, then 3.7 overlap |
| 3 | slow | aux loss ≈1 but one GPU slow | aux loss = 1 for flat probs regardless of load | MaxVio (not aux) | 3.3 Cost of imbalance |
| 4 | slow, learns badly | loss-free bias run still unbalanced after many steps | fixed bias step lags | MaxVio trend | 3.3 loss-free bias (step size; quantile balancing) |
| 5 | slow, learns badly | few experts overloaded only in first layers | early-layer routing instability | per-layer MaxVio | 3.2 hash layers; 3.5 dense layers |
| 6 | slow | each token's all-to-all reaches every node | unconstrained top-k across nodes | nodes-reached (T4) | 3.7 group-limited routing |
| 7 | slow | throughput drops after more, smaller experts | smaller GEMMs / more traffic | profile | 3.4 count and size |
| 8 | slow, OOM | much slower after MTP, or OOM with more layers under PP | MTP layer placement on a PP stage | per-stage timing (H7) | 3.6 MTP (`--pipeline-model-parallel-layout`) |
| 9 | slow | all-to-all exposed in profile | no overlap | profile | 3.5 block wiring; 3.7 overlap |
| 10 | slow | multi-node ≈25× slower on EP16 proxy; NCCL log "Using network Socket" | EFA libs not loaded → sockets | NCCL_DEBUG=INFO | 3.7 interconnect / 2.2 |
| 11 | slow | step slower after `global_aux_loss` | extra comms for global counts | step time | 3.3 Scope (+5.8% per flag list) |
| 12 | slow | quantile balancing: MaxVio per global batch low, per micro-batch high | balance enforced at batch scope | MaxVio at both scopes | 3.3 Quantile |
| 13 | slow | slower with `--moe-latent-size` | two d×ℓ projections, smaller GEMMs (serving throughput gain is separate) | profile | 3.4 Latent MoE |
| 14 | slow | slower inference after adding shared expert on top of routed top-k | extra always-on compute | — | 3.4 Shared experts |
| 15 | slow | full recompute still on | — | config | 3.7 Memory |
| 16 | slow | TFLOP/s short after balance/overlap/fusions | precision | — | 3.7 Precision |
| 17 | OOM | OOM on one rank | imbalance | MaxVio, per-rank load | 3.3, 3.7 memory |
| 18 | OOM | peak looks fine but one rank OOMs | logged memory is DP rank 0 only | per-rank peak (H8) | 3.7 memory |
| 19 | blows up | NaN with nothing moving before (grad norm, params norm, z-loss flat) | NaN born in backward of grouped expert GEMM / faulty GPU | rerun on another GPU | 3.6 stability |
| 20 | blows up | exit code 16 twice on one node | rerun needs a different GPU | — | 3.6 stability |
| 21 | blows up | Muon diverges in first steps | update scale | `--muon-extra-scale-factor` | 3.6 optimizer |
| 22 | blows up | z-loss / router logits climbing before spike | logit growth | z (R2) | 3.1 precision (flat z → 3.6 instead) |
| 23 | blows up | expert output norms or max/median ratio climbing | unbounded expert activations | E1/E2 | 3.4 activation clamp |
| 24 | blows up | exploding activations with latent MoE | up-projection growth | E3 | 3.4 norm before up-proj |
| 25 | blows up | grad norm and load-balancing loss jump a few iters before NaN | precursor seen in their 7B-A1B | H1 | 3.6 stability, 3.3 |
| 26 | blows up | Muon loss spikes that resuming from nearby checkpoint avoids | bf16 orthogonalisation | — | 3.6 optimizer |
| 27 | learns badly | RL reward stalls/collapses while train–inference probability gap grows | rollout vs trainer routing mismatch | probability gap | 4 RL routing (`--moe-enable-routing-replay`) |
| 28 | learns badly | loss flat but MaxVio or expert norm drifting from layer median | collapse / dead / rogue expert | R4, E2 | 3.6 stability, 3.3 |
| 29 | learns badly | top-k weights all equal (flat gate) | gate not sharp | T3b | 3.1 sharpness |
| 30 | learns badly | dead experts with aux loss on | aux coefficient too small | R7 | 3.3 aux loss |
| 31 | learns badly | `global_aux_loss` with >256 micro-batches per global batch | bf16 counter precision | — | 3.3 Scope flags |
| 32 | learns badly, blows up | routing collapse/divergence in first MoE layers | early MoE layers unstable | per-layer MaxVio | 3.5 dense layers (`--moe-layer-freq`) |
| 33 | learns badly | capacity factor set, loss lags dropless | drops not logged | T5 | 3.7 capacity & replicas |
| 34 | learns badly | experts collapse layer by layer under Muon | optimizer / router | — | 3.6 optimizer (`--moe-router-skip-muon`) |
| 35 | learns badly | `--moe-router-pre-softmax` (no top-k renorm), loss above renormalised run | output scale | — | 3.1 output scale |
| 36 | learns badly | experts don't specialise by domain | balancing scope | MI expert×domain | 3.3 Scope |
| 37 | learns badly | LM loss rising with aux coefficient | aux too strong | loss vs coeff | 3.3 aux loss |
| 38 | learns badly | loss no longer improving as experts get smaller | too fine-grained | — | 3.4 count and size |
| 39 | learns badly | expert-choice-trained model behaves differently at inference | EC is non-causal | — | 3.2 who selects |
| 40 | learns badly | upcycled MoE learns slowly after head start | — | — | 3.6 upcycling |
| 41 | won't start | `--moe-use-upcycling` fails ("unexpected keyword argument 'model'", missing `pre_mlp_layernorm`) | two upstream bugs | — | 3.6 / 2.5 fixes |
| 42 | won't start | assert about full recomputation after `--overlap-moe-expert-parallel-comm` | overlap incompatible with full recompute | — | 3.7 overlap and memory |

Two narrative points from A.2: (a) the *signal that moved first* matters more than the symptom; before their NaNs the grad norm, params norm and z-loss all stayed flat; (b) rule out the stack first with "the two checks at end of 2.5" (not in my slice; see digest 01).

---

## 3. Flag/config list (5-conclusion block)

"moe-lab equivalent" is a field in `MoECfg` / `train.py` config where one exists; "none" otherwise (mostly distributed-systems flags that don't apply on a single device).

| Flag | Meaning | Section | moe-lab equivalent |
|---|---|---|---|
| `--gpu-sniff-test-interval <n>` | periodic GPU and EP all-to-all health check | 2.1 | none |
| `LD_LIBRARY_PATH` EFA/ofi-nccl, `NCCL_NET_PLUGIN=ofi`, `FI_PROVIDER=efa`, `FI_EFA_USE_DEVICE_RDMA=1`, `NCCL_SOCKET_IFNAME`, `NCCL_DEBUG=INFO` | AWS EFA networking so NCCL doesn't fall back to sockets | 2.2, 3.7 | none |
| `--deterministic-mode` (+`NVTE_ALLOW_NONDETERMINISTIC_ALGO=0`, drop `--cross-entropy-loss-fusion`) | reproducible runs to compare/chase NaN | 2.5 | none (seed only: `seed`) |
| `--moe-per-layer-logging` | per-layer aux/z-loss | 3.0, 3.5 | partially: `layers[i]['z']`; aux not per layer |
| `--save <dir> --save-interval <m>` | checkpoint/dump location | 3.0 | `save` in train cfg |
| `--save-tokens-per-expert-interval <n>` | tokens per expert, MaxVio | 3.0, 3.3 | `log_every` (counts always logged) |
| `--log-throughput --log-params-norm` | TFLOP/s, param norm | 3.0 | tok/s yes; param norm none |
| `--log-num-zeros-in-grad --log-max-attention-logit` | grad zeros, max attn logit | 3.0 | none |
| `--moe-routing-trace-path/-max-training-iters`, `--cuda-graph-impl none` | bounded routing trace | 3.0 | `trace` (route_probe), `MoE.capture` |
| `--save-activations-interval <n>` | expert output dumps | 3.0, 3.4 | `MoE.track` |
| `--moe-router-dtype fp32` | fp32 router | 3.1 | `router_fp32` |
| `--moe-router-score-function sigmoid` | sigmoid scoring (needed for expert bias) | 3.1, 3.3 | `score` |
| `--moe-router-pre-softmax` | softmax at top-1 else no router gradient | 3.1 | `norm_topk=False` (documented in moe.py) |
| `--moe-z-loss-coeff 1e-3` | z-loss | 3.1 | `z_loss` |
| `--moe-num-hash-layers <n>` | hash routing layers (DeepSeek-V4 repro) | 3.2 | none |
| `--moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3` | Switch-style aux loss | 3.3 | `balance='aux'`, `aux_alpha` |
| `--moe-router-force-load-balancing` | uniform fake routing, control run only | 3.3, 3.7 | none (cheap to add) |
| `...type global_aux_loss` | batch-scope aux (domain experts; +5.8% step) | 3.3 | `aux_scope` |
| `--moe-router-enable-expert-bias`, `--moe-router-bias-update-rate` | loss-free bias | 3.3 | `balance='bias'`, `bias_gamma` |
| `...type seq_aux_loss --moe-aux-loss-coeff 1e-4` | DeepSeek-V3 sequence loss | 3.3 | `seq_aux` |
| `...type quantile_balancing` | exact balancing, no aux loss (no router fusion/group-limited routing) | 3.3 | none |
| `--num-experts 64 --moe-ffn-hidden-size 1024 --moe-router-topk 8` | 2.5 reference shape | 2.5, 3.4 | `n_experts`, `d_expert`, `top_k` |
| `--moe-latent-size <l>`, `--moe-use-norm-before-up-proj` | LatentMoE | 3.4 | none |
| `--moe-shared-expert-intermediate-size 1024` | shared expert | 3.4 | `d_shared` |
| `--activation-func-clamp-value 10`, tanh-clamp scales | expert activation clamping / Kimi K3 SiTU-GLU | 3.4 | none |
| `--moe-layer-freq "([0]+[1]*15)"` | leading dense layer | 3.5 | none per-layer (`ffn` in model.py is model-wide 'dense'/MoE) |
| `--moe-shortcut-connection --moe-shortcut-parallel` | shortcut block wiring | 3.5 | none |
| `--moe-use-upcycling --moe-upcycling-granularity 8` | dense→MoE init | 3.6 | `upcycle.py` |
| `--optimizer muon --muon-extra-scale-factor 0.2`, `--moe-router-skip-muon` | Muon (scale 1.0 diverged), router on Adam | 3.6 | none |
| `--mtp-num-layers 1 --mtp-loss-scaling-factor 0.1`, `--pipeline-model-parallel-layout` | multi-token prediction | 3.6 | none |
| `--timing-log-level 2 --timing-log-option all` | per-rank timing | 3.6 | none |
| `--rerun-mode validate_results` | NaN rerun default | 3.6 | none |
| `--profile --profile-step-start/-end --profile-ranks` | profiling | 3.7 | none |
| `--moe-permute-fusion` | fused permute | 3.7 | none |
| `--expert-model-parallel-size 8` | EP within one node | 3.7 | none (`ep_sim(gpus=8)` simulates) |
| `--overlap-moe-expert-parallel-comm --delay-wgrad-compute` | overlap all-to-all | 3.7 | none |
| `--recompute-granularity selective --recompute-modules layernorm moe_act` | selective recompute | 3.7 | `recompute` (per-MoE-block checkpoint) |
| `--fine-grained-activation-offloading`, `--offload-modules`, `--activation-offload-fraction` | offload | 3.7 | none |
| `--moe-token-dispatcher-type flex`, `--moe-router-num-groups`, `--moe-router-group-topk` | DeepEP, group-limited routing | 3.7 | none |
| `--moe-expert-capacity-factor <cf> --moe-pad-expert-input-to-capacity` | capacity/drops | 3.7 | `capacity_factor` |
| `--fp8-format`, `--fp8-recipe blockwise`, `--moe-router-padding-for-quantization` | FP8 | 3.7 | none (`backend='gmm'`/bf16 autocast only) |
| `--moe-dispatch-fwd-dtype mxfp8 --moe-combine-bwd-dtype mxfp8` | MXFP8 dispatch (ncclep, Blackwell) | 3.7 | none |
| `--fp4-format e2m1` | NVFP4 (Blackwell) | 4 | none |
| `--rl-inference-expert-model-parallel-size <n>` | rollout engine EP size | 4 | none |
| `--moe-enable-routing-replay` | replay rollout routing in trainer | 4 | none |
| `--batch-invariant-mode` | batch-invariant kernels (slow) | 4 | none |

Source advice: add flag groups one at a time and measure each; gains need not add up. Several are commented out = conditional or alternatives to a line above.

---

## 4. Prioritised monitoring/diagnostics to add to moe-lab

Hook points reference `moelab/moe.py` (`MoE.forward`, `read_stats`), `train.py` (log block at ~L327), `analysis.py`.

| Pri | Name | Where to hook | Cost |
|---|---|---|---|
| 1 | Per-layer MaxVio at *micro-batch* scope and *per-sequence* scope (R4, R6) next to existing window MaxVio; log mean / p95 / max | `MoE.forward`: counts already computed; add running sums of per-call `max/mean-1` into new buffers (`log_mv_mb`); per-sequence via `bincount` over `idx.view(B,T*k)` offsets, reduce on device | **cheap** (device-side buffers, read on log step) |
| 2 | Selected-weight stats: max(q), entropy of q, Max1/Max2, mixture RMS √Σq², top-k mass (T3a–e) | `MoE.forward` after `route()`: `w`, `scores` in hand; accumulate means in buffers like `log_entropy` | **cheap** |
| 3 | Param norm + grad-zero fraction (H3, H4), plus expert-only zero fraction | `train.py` log step, after `unscale_` before `clip_grad_norm_`; only on `log_every` steps | **cheap** (one sync per log) |
| 4 | Per-layer aux loss (R1) | store `s.aux` per layer in `read_stats` instead of only global sum | **cheap** |
| 5 | Shared/routed norm ratio (E4) | `MoE.forward`: compute `norm(shared(x))/norm(y_routed)` before the add, mean-accumulate; zero-denominator count | **cheap** |
| 6 | fp32-vs-bf16 router flip rate (T6) | probe in `analysis.py`: run `route()` twice with `router_fp32` True/False on one val batch, compare topk *sets*; run at eval time | **cheap-medium** (2 router passes at eval only) |
| 7 | Per-expert mean output norm + max/median, min/median ratios (E1, E2) | extend `MoE.track` to record unweighted ‖o‖ (it has weighted REAP and maxabs); loop backend only today, so gmm/bmm path needs per-block norms via segment reduction | **medium** (tracking disabled on fast backends) |
| 8 | Per-rank (simulated) load logged in training (R5) | reuse `analysis.ep_sim` placement on `counts` each log step | **cheap** |
| 9 | Non-finite grad-norm guard before step (H6) | `train.py` after `clip_grad_norm_`: if `gn` non-finite, skip step + log (currently only loss triggers divergence, after the update) | **cheap** |
| 10 | Max attention logit (H5) | needs attention module hook computing `q·k` max, or a diagnostic forward on one batch | **medium** (extra compute if on every step; do on diagnostic batch) |
| 11 | Routing-trace stream (T1/T2) with token ids + step, written to disk at sparse interval | existing `capture` + `route_probe`; add token identity to follow tokens across steps | **medium** (CPU copy; keep short windows) |
| 12 | Nodes-reached/fan-out under a simulated node map (T4) | extend `ep_sim` | **medium** (analysis-only) |
| 13 | Control run with forced uniform routing (`router-force-load-balancing` analogue) to separate router cost from systems cost | new `MoECfg` option replacing `idx` with round-robin | **cheap** |
| 14 | Dropped-assignment metric stays; ensure also reported for *intended demand* when capacity on | already `dropped` | done |

---

## 5. Bibliography (grouped by topic; 'missing PDF' = arXiv id not found in `papers/` filenames, `papers/moe/INDEX.md` or `papers/deepseek/INDEX.md`)

Counts: 104 entries recorded in the JSON (91 with an arXiv id, 13 without), 28 in library, 63 arXiv entries missing. Includes the arXiv-bearing items from the "Code, configs and data" list; its ~100 other lines are config.json files, code line permalinks, blog posts and Hub revisions (not individually listed; none are papers). Many ids are 2026 dates beyond my own knowledge: I cannot verify them, taken as given in the source (**UNVERIFIED**). Source-truncated titles flagged in the table.


#### RL for MoE (5)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2609.13058 | 2026 | Expert-Space Exploration in MoE Reinforcement Learning | **YES - missing** |
| arXiv:2510.11370 | 2025 | Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers | **YES - missing** |
| arXiv:2507.18071 | 2025 | Group Sequence Policy Optimization | **YES - missing** |
| arXiv:2512.01374 | 2025 | Stabilizing Reinforcement Learning with LLMs: Formulation and Practices | **YES - missing** |
| arXiv:2607.15810 | 2026 | QUADS: Stabilizing NVFP4 Reinforcement Learning for MoE via QUantization-error Alignment across Dual Sides | **YES - missing** |

#### architecture/expert design (10)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2609.04575 | 2026 | Training-Free Halving of Activated Experts in Fine-Grained Mixture-of-Experts Models | **YES - missing** |
| arXiv:2602.04870 | 2026 | Multi-Head LatentMoE and Head Parallel: Communication-Efficient and Deterministic MoE Parallelism | **YES - missing** |
| arXiv:2601.18089 | 2026 | LatentMoE: Toward Optimal Accuracy per FLOP and Parameter in Mixture of Experts | **YES - missing** |
| arXiv:2509.21892 | 2025 | Elastic MoE: Unlocking the Inference-Time Scalability of Mixture-of-Experts | **YES - missing** |
| arXiv:2506.02890 | 2025 | Scaling Fine-Grained MoE Beyond 50B Parameters: Empirical Evaluation and Practical Insights | **YES - missing** |
| arXiv:2605.11689 | 2026 | Slicing and Dicing: Configuring Optimal Mixtures of Experts |  |
| arXiv:2601.08215 | 2026 | Towards Principled Design of Mixture-of-Experts Language Models under Memory and Inference Constraints | **YES - missing** |
| arXiv:2601.07372 | 2026 | Conditional Memory via Scalable Lookup |  |
| arXiv:2509.02753 | 2025 | LExI: Layer-Adaptive Active Experts for Efficient MoE Model Inference | **YES - missing** |
| arXiv:2412.10302 | 2024 | DeepSeek-VL2 (source text truncated to "DeepSeek-V"; arXiv id matches DeepSeek-VL2 - UNVERIFIED title) |  |

#### foundations/routing classics (6)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2204.09179 | 2022 | On the Representation Collapse of Sparse Mixture of Experts |  |
| arXiv:2202.01169 | 2022 | Unified Scaling Laws for Routed Language Models |  |
| arXiv:2101.03961 | 2021 | Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity |  |
| arXiv:2106.04426 | 2021 | Hash Layers For Large Sparse Models |  |
| arXiv:1701.06538 | 2017 | Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer |  |
| arXiv:2202.09368 | 2022 | Mixture-of-Experts with Expert Choice Routing |  |

#### load balancing (4)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2609.28053 | 2026 | Exact Quantile Balancing and Load-Error Injection for Mixture-of-Experts | **YES - missing** |
| arXiv:2501.11873 | 2025 | Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models |  |
| arXiv:2603.11535 | 2026 | Expert Threshold Routing for Autoregressive Language Modeling with Dynamic Computation Allocation and Load Balancing | **YES - missing** |
| arXiv:2408.15664 | 2024 | Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts |  |

#### model reports (43)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2605.27605 | 2026 | Laguna M.1/XS.2 Technical Report | **YES - missing** |
| arXiv:2604.12163 | 2026 | Nucleus-Image: Sparse MoE for Image Generation | **YES - missing** |
| arXiv:2605.27358 | 2026 | MobileMoE: Scaling On-Device Mixture of Experts | **YES - missing** |
| arXiv:2401.06066 | 2024 | DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models |  |
| arXiv:2405.04434 | 2024 | DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model |  |
| arXiv:2412.19437 | 2024 | DeepSeek-V3 Technical Report |  |
| arXiv:2606.19348 | 2026 | DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence | **YES - missing** |
| arXiv:2609.19969 | 2026 | DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression | **YES - missing** |
| arXiv:2602.15763 | 2026 | GLM-5: from Vibe Coding to Agentic Engineering | **YES - missing** |
| arXiv:2512.16248 | 2025 | Sigma-MoE-Tiny Technical Report | **YES - missing** |
| arXiv:2602.10604 | 2026 | Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters | **YES - missing** |
| arXiv:2605.31268 | 2026 | Mellum2 Technical Report | **YES - missing** |
| arXiv:2608.09119 | 2026 | Motif 3: Technical Report | **YES - missing** |
| arXiv:2609.00791 | 2026 | Instella-MoE Technical Report | **YES - missing** |
| arXiv:2409.02060 | 2024 | OLMoE: Open Mixture-of-Experts Language Models |  |
| arXiv:2604.12374 | 2026 | Nemotron 3 Super: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning | **YES - missing** |
| arXiv:2606.15007 | 2026 | Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning | **YES - missing** |
| arXiv:2508.10925 | 2025 | gpt-oss-120b & gpt-oss-20b Model Card |  |
| arXiv:2601.07022 | 2026 | Solar Open Technical Report | **YES - missing** |
| arXiv:2608.30320 | 2026 | On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability | **YES - missing** |
| arXiv:2507.19427 | 2025 | Step-3 is Large yet Affordable: Model-system Co-design for Cost-effective Decoding |  |
| arXiv:2409.12210 | 2024 | Mixture of Diverse Size Experts | **YES - missing** |
| arXiv:2505.04519 | 2025 | Pangu Ultra MoE: How to Train Your Big MoE on Ascend NPUs | **YES - missing** |
| arXiv:2505.21411 | 2025 | Pangu Pro MoE: Mixture of Grouped Experts for Efficient Sparsity | **YES - missing** |
| arXiv:2509.01322 | 2025 | LongCat-Flash Technical Report |  |
| arXiv:2510.22115 | 2025 | Every Activation Boosted: Scaling General Reasoner to 1 Trillion Open Language Foundation |  |
| arXiv:2607.24653 | 2026 | Kimi K3: Open Frontier Intelligence | **YES - missing** |
| arXiv:2610.11959 | 2026 | MiMo-V2.6: Scaling Reinforcement Learning Towards Self-Improvement | **YES - missing** |
| arXiv:2408.10681 | 2024 | HMoE: Heterogeneous Mixture of Experts for Language Modeling | **YES - missing** |
| arXiv:2602.04705 | 2026 | ERNIE 5.0 Technical Report | **YES - missing** |
| arXiv:2406.06563 | 2024 | Skywork-MoE: A Deep Dive into Training Techniques for Mixture-of-Experts Language Models |  |
| arXiv:2508.07785 | 2025 | Grove MoE: Towards Efficient and Superior MoE LLMs with Adjugate Experts | **YES - missing** |
| arXiv:2505.09388 | 2025 | Qwen3 Technical Report |  |
| arXiv:2601.14327 | 2026 | Yuan3.0 Ultra: A Trillion-Parameter Enterprise-Oriented MoE LLM | **YES - missing** |
| arXiv:2602.17004 | 2026 | Arcee Trinity Large Technical Report | **YES - missing** |
| arXiv:2512.02556 | 2025 | DeepSeek-V3.2 |  |
| arXiv:2605.13247 | 2026 | EMO (title not given in source; cited as "EMO, 2026") | **YES - missing** |
| arXiv:2603.25040 | 2026 | Intern-S1-Pro: Scientific Multimodal Foundation Model at Trillion Scale | **YES - missing** |
| arXiv:2602.02276 | 2026 | Kimi K2.5: Visual Agentic Intelligence | **YES - missing** |
| arXiv:2608.04505 | 2026 | K-EXAONE 2.0 Technical Report | **YES - missing** |
| arXiv:2601.21204 | 2026 | Scaling Embeddings Outperforms Scaling Experts in Language Models | **YES - missing** |
| arXiv:2601.02780 | 2026 | MiMo-V2-Flash Technical Report | **YES - missing** |
| arXiv:2605.05365 | 2026 | ZAYA1-8B Technical Report | **YES - missing** |

#### scaling laws (3)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2203.15556 | 2022 | Training Compute-Optimal Large Language Models | **YES - missing** |
| arXiv:2608.10605 | 2026 | Compute-Optimal Is Not Cluster-Optimal: Systems-Aware Scaling for Sparse Mixture-of-Experts | **YES - missing** |
| arXiv:2507.17702 | 2025 | Towards Greater Leverage: Scaling Laws for Efficient Mixture-of-Experts Language Models |  |

#### stability (6)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2605.25704 | 2026 | PowLU: An Activation Function for Stable Pre-Training of LLMs | **YES - missing** |
| arXiv:2609.39137 | 2026 | ID Balancing: Stable Training of Extremely Sparse MoE via PID-Based Load Control | **YES - missing** |
| arXiv:2605.18106 | 2026 | Symmetry-Compatible Principle for Optimizer Design: Embeddings, LM Heads, SwiGLU MLPs, and MoE Routers | **YES - missing** |
| arXiv:2502.16982 | 2025 | Muon is Scalable for LLM Training |  |
| arXiv:2411.03884 | 2024 | Polynomial Composition Activations: Unleashing the Dynamics of Large Language Models | **YES - missing** |
| arXiv:2202.08906 | 2022 | ST-MoE: Designing Stable and Transferable Sparse Expert Models |  |

#### systems/kernels/comm (10)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2404.05019 | 2024 | Shortcut-connected Expert Parallelism for Accelerating Mixture-of-Experts | **YES - missing** |
| arXiv:2511.11505 | 2025 | FarSkip-Collective: Unhobbling Blocking Communication in Mixture of Experts Models | **YES - missing** |
| arXiv:2211.15841 | 2022 | MegaBlocks: Efficient Sparse Training with Mixture-of-Experts |  |
| arXiv:2509.25149 | 2025 | Pretraining Large Language Models with NVFP4 | **YES - missing** |
| arXiv:2608.04502 | 2026 | AFD-Ledger: Deployment Provisioning for Attention--FFN Disaggregation | **YES - missing** |
| arXiv:2608.27874 | 2026 | TerraceMoE: A Cost Model for Hierarchical MoE All-to-All Communication | **YES - missing** |
| arXiv:2603.07685 | 2026 | Scalable Training of Mixture-of-Experts Models with Megatron Core | **YES - missing** |
| arXiv:2603.02731 | 2026 | Practical FP4 Training for Large-Scale MoE Models on Hopper GPUs | **YES - missing** |
| arXiv:2504.02263 | 2025 | MegaScale-Infer: Serving Mixture-of-Experts at Scale with Disaggregated Expert Parallelism | **YES - missing** |
| arXiv:2606.04101 | 2026 | UltraEP (Wei et al., 2026) | **YES - missing** |

#### upcycling (4)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| arXiv:2212.05055 | 2022 | Sparse Upcycling: Training Mixture-of-Experts from Dense Checkpoints |  |
| arXiv:2412.09952 | 2024 | Llama 3 Meets MoE: Efficient Upcycling | **YES - missing** |
| arXiv:2604.19835 | 2026 | Expert Upcycling (title as given in source) | **YES - missing** |
| arXiv:2502.19261 | 2025 | Drop-Upcycling |  |

#### web/code/config (13)

| arXiv / URL | Year | Title / entry | We do not yet have this PDF |
|---|---|---|---|
| web / no arXiv |  | Causal Routing Bias for Aux-Loss-Free MoE Training. blog | n/a |
| web / no arXiv |  | DeepSeek V4.1 Flash 大规模推理部署实践 (the DeepInfer release post). Zhihu | n/a |
| web / no arXiv |  | DeepSeek V4.1 Flash Inference Deployment Q&A. GitHub, deepseek-ai/DeepInfer | n/a |
| web / no arXiv |  | DeepInfer. GitHub | n/a |
| web / no arXiv | 2025 | The Smol Training Playbook | n/a |
| web / no arXiv |  | awsome-distributed-ai, NCCL test recipes. GitHub | n/a |
| web / no arXiv |  | enroot. GitHub | n/a |
| web / no arXiv |  | nccl-tests. GitHub | n/a |
| web / no arXiv |  | Megatron-LM PR #1913, feat(moe): Fine-grained activation offloading. GitHub | n/a |
| web / no arXiv |  | DCGM Diagnostics. DCGM documentation | n/a |
| web / no arXiv |  | pyxis. GitHub | n/a |
| web / no arXiv |  | Inside Step 5 Preview. blog | n/a |
| web / no arXiv |  | Kimi K3 tech report. GitHub, MoonshotAI/Kimi-K3 | n/a |

### Highest-value missing PDFs for moe-lab (my judgement)
- 2609.28053 Exact Quantile Balancing, 2609.39137 ID Balancing (PID load control), 2603.11535 Expert Threshold Routing: balancing alternatives to compare with moe-lab `bias`/`aux`.
- 2601.18089 LatentMoE, 2506.02890 fine-grained MoE >50B, 2203.15556 Chinchilla (baseline scaling), 2605.18106 optimizer symmetry (routers).
- 2604.19835 Expert Upcycling, 2412.09952 Llama-3 upcycling: relate to `upcycle.py`.
- 2510.11370 / 2507.18071 / 2512.01374: only if RL routing replay becomes relevant.
- Entries listed as 2026 reports (Kimi K3, DeepSeek-V4, GLM-5 ...) are UNVERIFIED and may not resolve.

Machine-readable list: `handbook_refs.json` (fields: id, title, year, topic, source, raw, in_library). Web-only entries have `id: null`.
