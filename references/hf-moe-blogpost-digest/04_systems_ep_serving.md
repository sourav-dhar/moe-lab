# Digest 04 — Systems / expert parallelism (§3.7) and serving (§4)

Source: HF "Ultimate MoE Training Handbook" — `3-anatomy-of-moe-training.md` from `### 3.7` (line 1093) to end, and `4-from-training-to-serving.md` (all). Own words; short quotes only. "fig only" = value exists only in an interactive figure (not in text). Footnote ids `[^N]` are as in the source; the final bibliography is unnumbered in the appendix, so papers are matched by name (see §8).

Section ids used here: 3.7.P = Profiling, 3.7.I = Interconnect, 3.7.O = Overlap, 3.7.M = Memory, 3.7.G = Group-limited routing, 3.7.C = Capacity and replicas, 3.7.Q = Precision, 3.7.W = What to watch; 4.1 = Serving a different k, 4.2 = Low-bit experts, 4.3 = EP at serving, 4.4 = Attention-FFN disaggregation, 4.5 = RL routing.

---
## 1. Per-subsection summaries (with all numbers)

### 3.7 intro (model table)
- In the one traced step (single node), **half of step time was exposed all-to-all** while the router was still unbalanced. Dispatch (out) and combine (back) run on NVLink in-node, fabric across nodes. Levers (placement, overlap, memory, node cap, drop/precision) come from separate setups: **do not add gains; test as alternatives**.
- Table of reported systems choices:
  - DeepSeek-V3 [^203]: EP64 over 8 nodes; DualPipe overlaps compute/comm; FP8 mixed precision; recompute RMSNorm, MLA up-projections, SwiGLU outputs; ≤4 target nodes/token; no token dropping.
  - DeepSeek-V4 [^204]: fused MoE pipeline schedules expert groups in waves (overlaps dispatch, GEMMs, combine); tensor-level checkpointing + selective recompute; removes V3's node limit.
  - Kimi K3 [^205,21]: optimizer fetches only locally owned shards, comm pipelined; no full-parameter gather buffer; SFT/RL use MXFP4 expert weights + MXFP8 activations; one expert group in released config.
  - LongCat-Flash [^178,207]: EP groups of 32 accelerators; pipelined all-gather/reduce-scatter + shortcut-connected MoE; BF16 w/ deterministic kernels; identity (zero-compute) experts need no expert comm.

### 3.7.P Profiling
- Megatron: `--profile` (nsys) or `--use-pytorch-profiler`; `--profile-step-start/-end`, `--profile-ranks`. Trace cost: one short job (iteration 4, done ~6 min after launch).
- Traced model: **7B-A1B**, 16 layers, 64 experts/layer, top-8, **1 node × 8 H100**. Figures 3.7.1/3.7.2 (breakdown, annotated trace) = figure only except the headline: **all-to-all = 50% of the step**.
- Part of that is *waiting*, not transfer: hottest-rank straggler makes others wait at sync points (NVIDIA Megatron Core report [^208]). Traced run had load-balance loss **3.2** (1 = balanced). Same config with **forced even routing ran the same iteration 40% faster**.
- Diagnosis flow: MaxVio from `--save-tokens-per-expert-interval` counts → sum per GPU's experts to find the busiest rank → re-trace with `--moe-router-force-load-balancing` (random logits) → if all-to-all shrinks, fix balancing (3.3); otherwise work on interconnect/overlap.
- Kernel fusion: `--moe-permute-fusion` cut permute/copy kernels from **11.45% → 7.14% of step**, step time **−3.3%**. (Permute before dispatch groups tokens per expert; unpermute after combine.)
- Judge changes by step time / TFLOP/s; the trace only explains why.

### 3.7.I Interconnect
- NCCL can silently fall back to TCP sockets: two runs set `FI_PROVIDER=efa` + named an OFI plugin, NCCL still logged "Using network Socket", ran **~25× slower than the EP16-on-EFA run** (**1.7 vs 42.0 TFLOP/s**, §3.7.W). Fix = host RDMA libraries first on library path (fig 3.7.3; naming plugin by path/name did not work).
- EP size = `--expert-model-parallel-size`. With expert-TP=1 and default order, EP groups are **consecutive ranks**, so EP size dividing GPUs-per-node keeps all-to-all on NVLink.
- **EP16 across two nodes ran 59% below EP8 in one node** (8×H100 nodes) even with EFA working; caveat: nodes and micro-batches per step also differed (fig 3.7.4).
- Check: `NCCL_DEBUG=INFO` ("Using network": IB or Libfabric = good, Socket = bad); nccl-tests alltoall bus-BW in vs across nodes; TFLOP/s per GPU for in-node vs cross-node EP.
- Rule: EP inside a node when the model fits; scale out with DP replicas.

### 3.7.O Overlap
- Block rewiring (3.5: parallel block, shortcut MoE) can hide all-to-all but changes what the router sees. Alternative without rewiring: `--overlap-moe-expert-parallel-comm` runs one micro-batch's forward beside another's backward (1F1B "combined" schedule; same pairing as DeepSeek-V3's DualPipe [^209]). Per-layer schedule: comm stream = combine_bwd | dispatch_fwd→dispatch_bwd | combine_fwd; compute stream = pre_dispatch_fwd | mlp_bwd→mlp_bwd_dw→mlp_fwd | pre_dispatch_bwd.
- Without overlap all four all-to-alls (dispatch/combine × fwd/bwd) are exposed. `--delay-wgrad-compute` defers expert weight-grads so backward dispatch hides under them; the other three hide under the other micro-batch.
- **Result: overlap flag alone raised throughput by up to 35% on two nodes.** Cost: rank 0 **reserved +5 to 10 GB** (peak *allocated* barely moved).
- Requirements: Transformer Engine layers for delay-wgrad; with PP needs virtual pipeline stages; full recompute must be off. Recommended pair instead of `--moe-shared-expert-overlap`. Keep only if TFLOP/s (`--log-throughput`) improves.

### 3.7.M Memory
- MoE memory: weights hold all experts (EP spreads them); activations grow with top-k since the dispatcher copies each token k times and a hot rank holds more.
- Full recompute: at micro-batch 2 **cost 24% throughput** and blocks overlap.
- Fine-grained: recompute cheap tensors (`--recompute-granularity selective --recompute-modules layernorm moe_act`) + offload large ones (`--fine-grained-activation-offloading --offload-modules core_attn attn_proj expert_fc1`) to pinned CPU on a separate stream; reload on a second stream at group backward start; last group per name stays on GPU. Constraints: `attn_proj` needs `core_attn`; no offload of moe_act/expert_fc1/fused_group_mlp if `moe` is recomputed; not with `cpu_offloading`; recompute of layernorm/moe_act does not run with FP8 delayed recipe; with `ncclep` backend overlap does not run with `expert_fc1` offload.
- **NVIDIA measure [^211]: H100, 14-layer model with DeepSeek-V3 layer shapes, offloading norm inputs + both expert inputs → −18% peak reserved memory, −2% throughput.**
- Knobs: `--activation-offload-fraction` (offload first share of eligible groups), `--min-offloaded-tensor-size` (default skips <1M elements), `--delta-offload-bytes-across-pp-ranks` (later PP stages hold fewer microbatches, offload less).
- CUDA graphs need static buffers: dropless layers reserve `capacity-factor × balanced load` (`--moe-expert-rank-capacity-factor`, HybridEP/NCCL-EP) but actual saved activations are often **>10× smaller** [^212]. Experimental **paged stash** (`--moe-paged-stash`) computes in a shared buffer of reserved size, then copies only real tokens into fixed pages; needs `--use-transformer-engine-op-fuser` and FP8/NVFP4 experts; cannot be combined with offloading `expert_fc1`/`moe_act`.
- Watch busiest-rank peak memory (max `torch.cuda.max_memory_allocated()` across ranks); Megatron prints DP rank 0 only.

### 3.7.G Group-limited (node-limited) routing
- DeepSeek-V3 [^42]: 8 nodes; score each node = sum of token's top-2 expert scores there (incl. balance bias); keep best **4** nodes; top-k among those. MoGE (Pangu Pro MoE [^213]): one equal group per device, same number of experts from each. Intern-S1-Pro [^214]: EP over 8 GPUs, 1 expert from each of 8 groups. Group-limit caps devices a token reaches; MoGE equalises device load but reaches all.
- **Dispatcher matters** [^215,216]: Megatron `alltoall` sends one copy per expert → cap only relocates copies, same average bytes (with a router that ignores token location); `flex` + **DeepEP** sends **one copy per node**, forwards over NVLink → capping nodes caps bytes. Fig 3.7.9 (fig only) counts bytes for the 7B-A1B layer: 64 experts, top-8, hidden 2,048, bf16, 2–8 nodes.
- Quality cost small: Xue et al. 13B with group limit had only slightly higher loss [^217] (no number).
- Trend: DeepSeek V4 dropped it [^27]; GLM, Kimi, Nemotron, MiMo, Hy4 allow any expert; Ling/Ring keep V3 style (8 groups, keep 4); A.X-K2 looser form.
- Flags: `--moe-router-num-groups` = #nodes, `--moe-router-group-topk` = nodes allowed; incompatible with `quantile_balancing`. Use only if multi-node EP and DeepEP-style dispatcher; otherwise no benefit. Watch: nodes reached per token, tokens received per EP rank.

### 3.7.C Capacity and replicas
- Default dropless (`--moe-expert-capacity-factor` unset). A capacity factor keeps top-prob tokens up to capacity (policy `probs` or `position`), caps memory; static shapes need `--moe-pad-expert-input-to-capacity`.
- **Vavre et al. (NVIDIA, Llama-3-8B upcycled, 8 experts top-2, 128 GPUs): CF=1 w/o TP → 463 TFLOP/s/GPU vs 392 for dropless with TP=2** (+18%), credited to smaller footprint [^220].
- Pangu [^218] at CF 1.5: **~6% tokens dropped (20B MoE), ~8% (718B)**; dropless kept lower loss, gap growing with expert count. MegaBlocks [^224]: lowest loss with no drops. Vavre MMLU within 1 point at all CFs [^225]. MobileMoE: CF in pretraining, dropless in finetuning [^226]. ST-MoE: higher CF at eval than train improved every model [^227]. DeepSeek-V2: drops during training but ~10% of sequences never dropped so inference can choose [^228].
- Replicas: ECHO (Megatron Core report [^208], still an open PR) copies hot experts per forward: counts tokens above mean per rank, packs overflow onto spare ranks, discards copies; copy costs weight send fwd + grad reduce bwd. **UltraEP [^221]** (per-micro-batch per-layer replan): busiest rank over mean load **1.30–2.86× (plain Megatron-LM) → 1.01–1.03×** on DeepSeek-V3, Qwen3-235B, GLM-4.5-Air training runs.
- Serving replicas [^223,71]: DeepSeek-V3 re-chooses redundant experts every ~10 min; DeepInfer (V4.1-Flash) gives each GPU spare slots, replaces every **1,000 steps (prefill) / 10,000 (decode)**; slowest GPU ≤ **1.09×** mean.
- Watch drop share per layer: `1 − kept/(tokens·topk)`; `--moe-routing-trace-path` skips dropped records.

### 3.7.Q Precision
- FP8: halves GEMM-input and saved-activation bytes vs bf16; Megatron Core report: **~10–25% end-to-end** for large MoE [^229]. FP8 linear layers (fwd + both bwd GEMMs); embeddings, head, norms, attention core, router stay BF16/FP32 [^230]. Saved-input FP8 ≈ **16 GB activation/GPU** for DeepSeek-V3 [^231]. Master weights/grads/optimizer in higher precision.
- Router stays FP32 [^232] (`--moe-router-dtype fp32`); quantized grouped GEMM needs per-expert token counts padded: `--moe-router-padding-for-quantization`.
- Recipes: DeepSeek-V3/Ling 2.0: activations/grads per 1×128 tile, weights per 128×128 block [^233,234]; recommendation: blockwise on Hopper (TE ≥2.3), **MXFP8 (1 scale/32 elems) on Blackwell** [^235]. `--fp8-format`, `--fp8-recipe`.
- FP8 dispatch: V3 quantizes tokens to FP8 before dispatch; combine stays BF16 [^236]. Megatron: `--moe-dispatch-fwd-dtype mxfp8`, `--moe-combine-bwd-dtype mxfp8`; need `ncclep` flex backend + Blackwell.
- Loss: DeepSeek 16B and 230B MoE FP8 ~1T tokens each: **<0.25% relative** to BF16 [^237]. Ling-1T 900B tokens: **~0.1% avg, MFU +~15%** [^234].
- NVFP4: Nemotron 3 Super 120B-A12B, **25T tokens**, NVFP4 (FP8 scale per 16 + FP32 per-tensor); last **15%** of net, attention projections, embeddings, MTP in BF16; Mamba out-proj MXFP8 (underflow); 2D block weight scaling, random Hadamard on wgrad inputs, stochastic rounding [^238]. Nemotron 3 Ultra 550B-A55B, **20T tokens**, loss gap vs BF16 branches **<0.4% avg** [^239]. FP4 saved inputs = ¼ of bf16 [^231]; native needs Blackwell [^240].
- Hopper emulation [^241] (Zhang et al., 671B MoE): MXFP4 activation + forward-dispatch storage, GEMMs FP8 → **−14.8% peak activation memory, +12.5% speed** vs best fitting FP8 setting, matched FP8 convergence.
- Monitor: relative loss gap vs BF16 (>0.25% or growing = recipe issue); under NVFP4 count exact-zero expert wgrad elements — reached **7% of all parameters** in Nemotron 3 Super; BF16 restored baseline in a Nano ablation [^242].

### 3.7.W What to watch (table, condensed)
Profiling: step time/TFLOP/s, exposed all-to-all share. Interconnect: "Using network" log; 1.7 vs 42.0 TFLOP/s. Overlap: TFLOP/s before/after. Memory: busiest-rank peak, step time. Group-limited: nodes/token, tokens/EP-rank. Capacity: drop share. Precision: loss gap, zero wgrads.

### 4 intro
MoE is cheap in compute per token but expensive in memory; decode makes each expert see few tokens/step, so EP width becomes a serving decision; attention vs experts have different hardware demands.

### 4.1 Serving a different k
- Fewer experts at serve: compute drops, memory unchanged [^243]. With renormalized routers, survivors get larger weights → two simultaneous effects (which experts, how much weight). Chen & Yao: keep top-k1 experts, divide by softmax mass of top-k2 (k2=k1: usual renorm, as in LExI [^244]; k2=E: no renorm; k2=trained k: anchored gain).
- Qwen3.6-35B-A3B (256 experts, trained top-8; flat router: top-8 hold avg **0.182** mass over WikiText [^245]). MMLU trained top-8 **81.65%**. Top-4: renorm over 4 survivors **−4.65**; divide by top-8 mass **−3.10**; divide by top-16 mass **−0.35 (p=0.66, n.s.)**; top-6 no renorm **−27.45**. Top-4 halves activated routed params **1.006B → 0.503B**, **−17%** of all per-token params [^246,243].
- Gemma-4-26B-A4B (top-8 of 128 holds **0.302** mass): dropping renorm at top-6 → +0.7% perplexity vs **+356%** on Qwen [^247].
- k up at serve: OLMoE-1B-7B (trained top-8) serving top-16 → 9-benchmark mean **41.35 → 41.09**, within error [^248]. Perplexity and MMLU can disagree about best denominator (top-6: PPL best with top-8 mass, MMLU best with top-16 mass) [^249].
- Megatron: `--moe-router-topk`; softmax router renorms over top-k by default; `--moe-router-pre-softmax` no renorm; sigmoid divides by top-k sum if k>1; `--moe-router-topk-scaling-factor`. Transformers Qwen3-MoE: `num_experts_per_tok`, `norm_topk_prob`.

### 4.2 Low-bit experts
- gpt-oss: MoE weights MXFP4 (**4.25 bits/param**), >90% of params, 120b fits one 80 GB GPU [^250]. Kimi K3 routed experts MXFP4 via SFT+RL [^21]; DeepSeek-V4 MXFP4 QAT in post-training [^251]; GLM-5 INT4 QAT in SFT [^252]. Quantization done post-pretraining.
- gpt-oss-20b (fig 4.2): bf16 **39.0 GiB** → experts 4-bit **12.8 GiB** (3× smaller), but weight bytes read per decoded token only **6.72 → 3.45 GiB** (~½) because batch-1 decode reads 4/32 experts but all attention/unembedding (bf16 = ⅔ of reads). Attention in 4 bits: reads −¼ more, memory only −0.9 GiB.
- Checkpoints: experts-only: ZAYA1-8B MXFP4, Kimi K2 Thinking, Qwen3.5 GPTQ-Int4 [^253]; attention too: Qwen3-30B GPTQ-Int4, Hunyuan-A13B [^254].
- Megatron: ModelOpt `quantize.py --export-quant-cfg` (e.g. `FP8_DEFAULT_CFG`), `--weight-only`, `--sync-expert-weight-amax`; train 4-bit `--fp4-format e2m1` (NVFP4, TE ≥2.7, Blackwell, not with fp8). Diagnostic: per-expert quantization error vs token count (rare experts suffer?).

### 4.3 EP at serving
- Prefill up to **32,768 tokens/GPU/step** [^255]; decode tiny. DeepSeek V4.1-Flash: prefill **EP2–EP8** (smallest that fits memory), decode **EP64–EP128**; attention is DP, no TP/CP [^256].
- Decode comparison (fig 4.3, [^257]): at **64 req/GPU**: EP64 (7 routed experts/GPU) ≈ **15,700 tok/s/GPU, 246 tok/s/user**; EP8 (52 experts/GPU) ≈ **12,600, 198** → ~25% better both. At **256 req/GPU**: ≈ **26,300 vs 24,900** tok/s/GPU (nearly equal).
- Costs: prefill:decode GPUs ≈ 1:1 so minimum deployment **64 + 64 GPUs** [^258]; one EP instance = one comm domain, a failure kills it; restart re-sizes EP to healthy GPUs [^259]. Credit partly "good EPLB support"; `moe_lb` = slowest rank/mean = **1.090** in decode [^71].
- Megatron: EP>1 needs coordinator mode; CUDA graphs only if all EP ranks are decoding (any prefill → eager); `--rl-inference-expert-model-parallel-size` for separate rollout EP.

### 4.4 Attention-FFN disaggregation (AFD)
- Attention holds few params but KV cache; experts hold most params, no per-request state [^260]. MegaScale-Infer: up to **1.90×** per-GPU throughput vs prior systems [^261]. Megatron's own "disaggregation" is prefill→decode KV handoff, not AFD.
- FastAFD (Qwen3-235B-A22B, **28 attention GPUs + 4 expert GPUs** vs colocated EP4): published **1.41×** per-GPU; Qiu et al. (Meituan) analytic reproduction, re-provisioned both at **72 GPUs** → **0.99×**; homogeneous AFD wins in only a minority of modelled settings [^262]. Colocated can also overlap with 2 micro-batches (vLLM dual-batch overlap [^263]).
- Step-3: **4,039 vs 2,324** tok/GPU/s (vs DeepSeek-V3, decode target 20 tok/s) — different models, not layout-isolating [^264]. Sparsity bound (activated incl. shared / routed experts) for compute-bound expert pool: **0.058** at DeepSeek-V3 width/depth on H800; Step-3 trained at **~0.08** [^265]. Sparser → large EP or group-limited routing [^266].

### 4.5 RL routing
- Rollout engine vs trainer disagree on experts (kernels, stale weights) [^267,268]. Ma et al. (SGLang → Megatron, Qwen3-30B-A3B): **~10% of routers differ, 94% of tokens differ in ≥1 layer** [^267,269]. Zheng et al. (GSPO): after 1 update **~10% of activated experts change** [^268].
- R3 (record + replay): train-inference KL **1.5e-3 → 7.5e-4** (dense Qwen3-8B: 6.4e-4) [^270].
- Megatron: `--moe-enable-routing-replay` (records per-request top-k; `set_replay_data`, `REPLAY_FORWARD`, `REPLAY_BACKWARD` for recompute); not with async scheduling; replay gathers current scores at replayed indices (grad flows through chosen experts).
- Who replays: DeepSeek-V3.2, MiMo-V2-Flash, Instella-MoE [^271–273]. No replay (mask drifting-ratio tokens): Kimi K2.5, Mellum 2 [^274,275]. Contested benefit: Ma: GRPO w/o replay crashed in **3/3** settings, GRPO+truncated IS **1/2**, no replay-run crashed [^276]; Qwen on-policy study no gain [^277]; He et al.: replay below plain GRPO on Moonlight-16B-A3B, not on Qwen 30B-A3B [^278]. Overhead **<3% added latency** for rollout storage [^279]. GSPO authors dropped replay (memory/comm, capacity limit) for sequence-level ratios [^268]. TRL: `importance_sampling_level="sequence"`, `vllm_importance_sampling_correction` [^280].
- `--batch-invariant-mode`: bitwise-identical regardless of batching; needs FA3/4, BF16, alltoall dispatcher for MoE; "significantly" slower. Authors' test: 64-expert MoE, 2 runs with it identical losses & grad norms at all **12 iterations**; speed cost not separable from noise. DeepInfer `DEEPINFER_BATCH_INVARIANT=1` [^281].
- StepFun Step 5 Preview [^282]: bitwise-aligned operators at **<10% overhead** for on-policy; stale rollouts replay indices *and* coefficients with frozen router. NeMo-RL for Nemotron 3 Super/Ultra freeze router matrix (async lag ≤1 update) but keep bias updating [^283]. QUADS/Zhuge (Qwen): NVFP4 rollouts vs BF16 trainer collapsed after **~150 steps**, traced to quantized activations not weights [^284].
- Signals: `mean_inf_train_prob_abs_diff`, `max_piold_to_inf_prob`; compare recorded `routing_indices` with trainer top-k.

---
## 2. Experiment / measurement table

| Setting | Arms | Hardware / scale | Metric | Result | Verdict | § |
|---|---|---|---|---|---|---|
| 7B-A1B step profile (16L, 64E, k8) | single trace | 1 node, 8×H100 | all-to-all share | 50% of step (exposed) | all-to-all dominant when unbalanced | 3.7.P |
| Same config, balance loss 3.2 vs forced even routing | natural vs `--moe-router-force-load-balancing` | same | iteration time | forced even 40% faster | imbalance = big share of "comm" | 3.7.P |
| Permute fusion | off vs `--moe-permute-fusion` | same | permute/copy kernel share; step time | 11.45%→7.14%; −3.3% | small win, use | 3.7.P |
| NCCL fabric | sockets fallback vs EFA | 2 nodes EP16 | TFLOP/s/GPU | 1.7 vs 42.0 (~25×) | check "Using network" | 3.7.I, 3.7.W |
| EP placement | EP8 in-node vs EP16 across 2 nodes | 8×H100 nodes | throughput | EP16 59% lower (confounded: nodes, microbatches) | keep EP in-node | 3.7.I |
| Overlap | off vs `--overlap-moe-expert-parallel-comm` | 2 nodes | throughput; memory | up to +35%; +5–10 GB reserved on rank 0 | win if memory fits | 3.7.O |
| Full recompute | off vs on | micro-batch 2 | throughput | −24% | expensive; blocks overlap | 3.7.M |
| Fine-grained offload (NVIDIA [^211]) | none vs offload norm inputs + expert inputs | H100, 14L DSV3-shaped | peak reserved mem; throughput | −18%; −2% | good trade | 3.7.M |
| Group-limited bytes (fig 3.7.9) | alltoall vs DeepEP × cap vs none | 2–8 nodes, 64E k8 d2048 bf16 | bytes across network | fig only; text: alltoall unchanged avg, DeepEP capped | cap only helps with per-node dispatch | 3.7.G |
| Group limit quality (Xue [^217]) | with/without limit | 13B | loss | "slightly higher" (no number) | small cost | 3.7.G |
| CF vs dropless TFLOP/s (Vavre [^220]) | CF=1, no TP vs dropless TP=2 | 128 GPUs, Llama3-8B→8E top-2 | TFLOP/s/GPU | 463 vs 392 | CF wins via less model parallel | 3.7.C |
| Drop rate (Pangu [^218]) | CF 1.5 | 20B / 718B MoE | dropped % | ~6% / ~8% | | 3.7.C |
| CF vs dropless loss | CF1.5 vs dropless | Pangu 20B; MegaBlocks | loss | dropless lower, gap grows with E | dropless default | 3.7.C |
| Capacity vs MMLU (Vavre [^225]) | various CF, dropless | upcycled Llama3 | MMLU | within 1 pt | benchmarks hide gap | 3.7.C |
| Replica balancing (UltraEP [^221]) | Megatron-LM vs UltraEP | DSV3, Qwen3-235B, GLM-4.5-Air | max/mean rank load | 1.30–2.86 → 1.01–1.03 | replicas balance almost exactly | 3.7.C |
| Serving redundancy [^71] | DeepInfer replicas | V4.1-Flash | max/mean | ≤1.09 | | 3.7.C, 4.3 |
| FP8 end-to-end [^229] | bf16 vs FP8 | large MoE | throughput | ~+10–25% | | 3.7.Q |
| FP8 loss (DeepSeek [^237]) | bf16 vs FP8 | 16B, 230B, ~1T tok each | rel. loss error | <0.25% | | 3.7.Q |
| Ling-1T FP8 [^234] | bf16 vs FP8 | 900B tok | rel. loss; MFU | ~0.1%; +~15% | | 3.7.Q |
| NVFP4 (Nemotron 3 Super [^238]) | NVFP4 recipe | 120B-A12B, 25T tok | — | trained; 7% exact-zero wgrad by end [^242] | works w/ BF16 exceptions | 3.7.Q |
| Nemotron 3 Ultra [^239] | NVFP4 vs BF16 branches | 550B-A55B, 20T tok | loss gap | <0.4% avg | | 3.7.Q |
| FP4 emulated on Hopper [^241] | MXFP4 act+dispatch vs FP8 | 671B MoE | peak act mem; speed | −14.8%; +12.5% | | 3.7.Q |
| Serve smaller k (Chen&Yao [^246]) | top-4 ÷ survivors / ÷top-8 / ÷top-16; top-6 no renorm | Qwen3.6-35B-A3B | MMLU (base 81.65) | −4.65 / −3.10 / −0.35 (n.s.) / −27.45 | denominator matters; use larger mass | 4.1 |
| Router flatness [^247] | no-renorm top-6 | Gemma-4-26B-A4B vs Qwen | PPL | +0.7% vs +356% | flatter router = more sensitive | 4.1 |
| Serve larger k [^248] | top-8 vs top-16 | OLMoE-1B-7B | 9-bench avg | 41.35→41.09 | no gain | 4.1 |
| Low-bit scope (fig 4.2) | bf16 / experts 4b / all linear 4b | gpt-oss-20b | size; bytes/token | 39.0→12.8 GiB; 6.72→3.45 GiB | quantize experts first | 4.2 |
| Wide EP decode [^257] | EP8 vs EP64 | V4.1-Flash | tok/s/GPU, /user | 64 req: 12.6k/198 vs 15.7k/246; 256 req: 24.9k vs 26.3k | wide EP helps most at small batch | 4.3 |
| AFD (FastAFD vs colocated) | AFD 28+4 vs EP4; re-provisioned 72 GPUs | Qwen3-235B-A22B | per-GPU throughput | 1.41× → 0.99× | gain mostly an artefact | 4.4 |
| MegaScale-Infer [^261] | AFD vs prior | — | per-GPU throughput | up to 1.90× | | 4.4 |
| Step-3 vs DSV3 [^264] | different models | H800 | tok/GPU/s | 4,039 vs 2,324 | not layout-isolating | 4.4 |
| Router mismatch (Ma [^267]) | SGLang rollout vs Megatron | Qwen3-30B-A3B | routers differing | ~10% routers; 94% tokens ≥1 layer | | 4.5 |
| One-update drift (GSPO [^268]) | after 1 update | Qwen3-30B-A3B-Base | experts changed | ~10% | | 4.5 |
| R3 replay [^270] | none vs replay | Qwen3-30B-A3B | train-inf KL | 1.5e-3→7.5e-4 (dense 6.4e-4) | partial fix | 4.5 |
| RL crashes [^276] | GRPO / +TIS / +replay | Qwen3-30B-A3B | crashes | 3/3; 1/2; 0 with replay | replay stabilizes (contested) | 4.5 |
| Batch-invariant (authors) | on vs on | 64E MoE, 12 iters | loss/grad-norm | identical; speed cost unresolvable | | 4.5 |
| NVFP4 rollouts [^284] | W-only vs A-only quant | Qwen, BF16 trainer | collapse | after ~150 steps; activations to blame | quantize weights only | 4.5 |

---
## 3. Formulas
Source text gives no closed formulas except these; derived ones marked (mine).
- Capacity per expert: `capacity = ⌊N·k/E · CF⌋` (Megatron `get_capacity`; moe-lab `theory.capacity`). Under HybridEP/NCCL-EP static buffer: reserved tokens/rank = `CF_rank × balanced load` (3.7.M).
- Dropped share: `1 − kept/(tokens·topk)` (3.7.C).
- Load imbalance per rank: `max_rank_load / mean_rank_load` (UltraEP 1.30–2.86→1.01–1.03; `moe_lb` 1.090); MaxVio = (max−mean)/mean (3.2/3.3).
- Group-limited node score: `score(node) = Σ top-2 expert scores on node`; keep best `group_topk` nodes (3.7.G). Megatron: `topk // group_topk` experts scored per group.
- Bytes crossing network (concept, 3.7.G): alltoall ≈ one copy per selected off-node expert; DeepEP ≈ one copy per distinct node reached. (mine) per layer per direction: `N · k_eff · d · b · (1 − 1/nodes)` for alltoall vs `N · E[#nodes reached] · d · b · …` for DeepEP, b = 2 bytes bf16, d = hidden.
- moe-lab's all_to_all_bytes (for comparison): `2·(k·d·b)·N·(G−1)/G·L·(2 if bwd)`.
- Serving k reweighting (Chen&Yao): `w_i = g_i / Σ_{j∈top-k2} g_j` for i∈top-k1.
- Sparsity bound (Step-3): sparsity = (activated experts incl. shared)/(routed experts); bound **0.058** at DSV3 shape on H800, formula itself in Step-3 paper (not in text).
- Memory per rank: no explicit formula in this slice; narrative: expert weights/EP, activations ∝ k and ∝ tokens received.
- Low-bit bytes (fig 4.2): MXFP4 = 4.25 bits/param (4 bits + 8-bit scale per 32).

---
## 4. Rules of thumb
1. Profile one step at target node count first; read exposed all-to-all share (3.7.P).
2. If all-to-all large: check MaxVio, re-trace with forced balance; if it shrinks, fix balancing before systems work (3.7.P).
3. Always confirm NCCL "Using network" is the fabric; sockets = ~25× slower (3.7.I).
4. EP size must divide GPUs per node; keep EP in-node, scale with DP (3.7.I).
5. Don't add gains from different levers; test one at a time (3.7).
6. Use `--overlap-moe-expert-parallel-comm --delay-wgrad-compute` when comm exposed and +5–10 GB fits (3.7.O).
7. Prefer selective recompute (norms, moe_act) + offload large inputs over full recompute (−24% throughput) (3.7.M).
8. Node-limited routing only with multi-node EP and per-node dispatch (DeepEP); otherwise zero byte saving (3.7.G).
9. Default dropless; capacity factor only when memory-bound; return to dropless for fine-tuning (3.7.C). Replicas balance without touching loss.
10. FP8: blockwise on Hopper, MXFP8 Blackwell; router, norms, attention core high-precision; expect 10–25% and <0.25% loss gap (3.7.Q).
11. Serve smaller k by dividing the survivors' weights by a bigger mass (top-16 for top-4), check on your own router flatness; eval on a task, not only PPL (4.1).
12. Quantize routed experts first (>90% of params); attention matters for per-token reads (4.2).
13. Decode: widest EP the GPUs allow with redundant experts; prefill: narrowest that fits (4.3).
14. AFD: compare against colocated EP re-provisioned at equal GPUs (4.4).
15. RL: measure router disagreement first; replay benefit contested; quantize rollout weights, not activations (4.5).

---
## 5. (Section 4 detail) — see §1 4.1–4.5 for all numbers

## 6. moe-lab comparison (read: moelab/analysis.py, theory.py, moe.py, tools/modal_app.py, README §6, probe.py)

**What moe-lab implements**
- **EP is only SIMULATED, in numpy, on one GPU.** `analysis.ep_sim(name, gpus=8)` captures the model's real routing (`capture`) for 128 held-out sequences, assigns tokens to 8 "home" GPUs (contiguous blocks) and experts to GPUs (`contiguous` = in order, `greedy` = EPLB-style heaviest-expert-to-lightest-GPU with equal expert count per GPU, `per=E//gpus`), then computes per-layer GPU load, GPU-level MaxVio, fraction of (token,expert) copies staying on the home GPU (12.5% = 1/8), distinct GPUs per token (5–6 for 77%), plus `all_to_all_bytes` and flops/seq. No `torch.distributed`, no NCCL, no process groups anywhere in `moelab/` (grep found none for distributed/world_size/DDP/fp8/float8).
- README §6 results: 12.5% stay home; GPU-level MaxVio 0.042 mean (0.087 worst layer) contiguous vs **0.004 mean (0.015 worst)** greedy; 264 MB all-to-all per 1,024-token sequence = 0.59 ms NVLink4 vs 5.3 ms on 50 GB/s NIC; expert MaxVio 0.37.
- `theory.all_to_all_bytes(tokens,k,d,gpus,layers,bytes_per=2,backward=True)` = dispatch+combine, ×2 for backward, with (G−1)/G off-GPU factor (uniform routing). `theory.ep_memory` = per-GPU memory under EP + ZeRO-1: experts ×16 B / EP, dense 4+12/dp B, activations seq·d·34·L (Qwen3-30B-A3B → 87.4 GiB/B200 in README). `maxvio`, `capacity` (floor(N k/E CF)).
- `moe.py` dispatch: single-GPU, **dropless grouped**: argsort of k-major flattened assignments by expert; backends `loop` (one matmul per expert, `unbind` fix), `bmm` (pad each expert to 256-row bucket, fallback if E·cpad > 6M), `gmm` (`torch._grouped_mm`, bf16 CUDA, gated by `grouped_mm_ok`). `capacity_factor>0` drops (k-major priority, position policy; no prob policy) and logs dropped share; `recompute` = checkpoint of gather+experts. Router fp32, sigmoid/softmax, bias/aux balancing. Per-layer stats buffers (counts, entropy, z, dropped) without host sync. `train.py` has `autocast` only (bf16); no FP8.
- `probe.py`/`tools/modal_app.py bench`: tokens/s + peak memory for dense, dense-wide, loop, bmm, gmm, cf1.25, +recompute, chunked head. README: MoE 72–150k tok/s vs dense 350k on one H100; collapsed runs 48k; capacity-factor runs 186k; bmm brought step 2.4s→0.26 s; `_grouped_mm` did not run on A100 under torch 2.8. `profile_step` = torch.profiler over 2 steps. Modal: single GPU per function (`gpu=GPU`, default H100 at \$3.95/GPU-h; 51 training runs = \$20.73).

**Missing for real EP**
- Real all-to-all (`dist.all_to_all_single`) dispatch/combine, process groups, EP-sharded expert weights, ranks' local token permutation, expert-grad reduction semantics (experts not DP-reduced across EP), DP/EP grid.
- Measured (not formula) comm time, comm/compute overlap (no streams/microbatch interleave), DeepEP-style per-node dedup, node-limited routing (not in router: no group top-k in `route()`), padding to quantization multiples, FP8/MXFP8 GEMMs, NCCL fabric checks, multi-node.
- Router `keep` mask and `prob_tau` exist but not group-limited selection. No per-rank load in the training loop (only simulation post hoc), no replicas/redundant experts, no serving code (no k-at-serve, no quantization, no routing replay/RL).

## 7. Feasible moe-lab experiments

Prices: Modal H100 ≈ \$3.95/GPU-h (README); multi-GPU ≈ n× that (assumption: `gpu="H100:n"`). The current 40.9M-active, 139.9M-total, 64×128 k8 model is tiny; wall-clock per job is minutes, so costs below are small. Estimates are mine.

| # | Experiment | Arms | Metrics | Expected (per handbook claims) | Cost (1×H100) |
|---|---|---|---|---|---|
| 1 | Dispatch-backend throughput (extends `probe.throughput`) | loop / bmm / gmm × (balanced vs collapsed vs forced-even routing, `--moe-router-force-load-balancing` analogue: random logits) | tok/s, step ms, % in permute/gather/scatter via `profile_step` | Forced-even faster (handbook: 40% on its node); gmm ≥ bmm > loop; permute/unpermute ≈ 7–11% of step (3.7.P) | ~\$0.5 |
| 2 | Capacity-factor padding cost | CF ∈ {dropless, 2.0, 1.5, 1.25, 1.0} × {bmm, gmm+pad} | tok/s, peak GiB, dropped %, val loss at fixed tokens | CF gives static shapes + speed + lower memory; dropless lowest loss, gap grows with experts; drop ~6–8% at CF1.5 on real runs (3.7.C) | ~\$1 bench + 5×~\$0.4 short training = ~\$3 |
| 3 | Grouped-GEMM vs loop vs bmm kernel microbench | E∈{16,64,256}, k, skew (Zipf), d_expert | TFLOP/s per kernel path, padding waste | gmm best, bmm padding waste grows with skew | ~\$0.3 |
| 4 | Node-limited routing comm-volume (simulated, no training) | Add group-limited top-k to `route` (groups=nodes of 8 GPUs, e.g. 2/4/8 virtual nodes, group_topk=1..4) vs plain; two accounting modes: per-expert copies (alltoall) and per-node copies (DeepEP) | bytes crossing nodes per token (extend `ep_sim` to count distinct nodes), val loss (short train, 3 seeds) | alltoall bytes ~unchanged, DeepEP bytes ∝ nodes reached; small loss cost (3.7.G) | sim: \$0; training arms 3×~\$0.5 |
| 5 | Load-per-rank under balancing methods | existing runs `bal-none`, `bal-aux`, `bal-bias-seq`, `bal-aux-g4` → `ep_sim` with contiguous vs greedy EPLB vs +replicas of top-m hot experts (UltraEP-like) at 8 and 16 virtual GPUs | max/mean rank load, per-layer worst, at train and eval | Unbalanced router → large rank skew; replicas bring toward 1.0x (1.01–1.03 in UltraEP); greedy placement already ≈0.004 (README) | ~\$0 (CPU on saved checkpoints) |
| 6 | EPLB under shift | placement from domain A routing, evaluate on domain B; re-place every n steps (cf. DeepInfer 1,000/10,000 steps) | max/mean vs staleness | Staleness raises max/mean; ~1.09 bound in prod | ~\$0.2 |
| 7 | Real 2–8 GPU EP prototype (new code) | torch.distributed all_to_all_single dispatch/combine, EP=1/2/4/8 within one 8×H100 node; ± 2-microbatch overlap | step time, all-to-all share of step, TFLOP/s/GPU, overlap gain | A2A share large at small model; overlap up to +35% (2 nodes) — in-node NVLink at this scale likely smaller | 8×H100 ≈ \$31.6/h; 1 h dev+run ≈ \$32 (EP2/4: \$8–16). Biggest engineering effort |
| 8 | FP8 expert matmul | bf16 vs `torch._scaled_mm` / TE fp8 blockwise (1×128/128×128) experts; router/norm/attn bf16 | tok/s, peak GiB, loss gap at 100M tokens | +10–25% on large MoE only; tiny d_expert=128 likely no speedup (GEMMs too small); loss gap <0.25% | ~\$2 (needs TE or hand scaled_mm; H100 supports) |
| 9 | k-at-serving ablation | train k=8 (existing up-partition etc. 64×128): serve k'∈{8,6,4,2} × denominator {survivors, top-8 mass, top-16 mass (needs k2>k, sigmoid mass), none} (needs weight renorm patch in `route`) | val loss/PPL + a downstream eval; per-token routed FLOPs | Renorm over survivors worst; larger denominator mass best; flatter router → more sensitive; k'=2k no gain (4.1) | ~\$0.3 (eval only on saved ckpts) |
| 10 | Low-bit expert quantization sensitivity | PTQ experts only (int4/MXFP4 fake-quant groups of 32, per-expert) vs attention-too vs none, on saved ckpts | val loss delta, per-expert error vs token count, bytes/token read (formula) | Experts-only small loss; rare experts suffer more error (4.2) | ~\$0.3 |
| 11 | Routing replay determinism | rollout engine = bf16 `gmm`/`bmm` with different batch composition vs trainer `loop` fp32 router; sweep batch size, backend, one SGD step stale | % tokens with different top-k per layer; with replay → 0; KL | Differences ~10%-scale after one step; batch composition alone shifts routers; replay → 0 by construction (4.5) | ~\$0.3 |
| 12 | Serving-batch EP-width sim | for decode batches B∈{1..256}: tokens/expert/GPU under EP∈{8,16,64}, using real routing | tokens per expert-GPU, weight bytes read per step | Wide EP helps at small batch, gap closes at large (4.3, 64 vs 256 req) | \$0 |
| 13 | Recompute/offload memory | existing `recompute` flag vs selective(moe_act only) variant | peak GiB, tok/s | full recompute −24% tok/s in their setting; cheap-module recompute cheaper (3.7.M) | ~\$0.5 |

Priority: 5, 9, 10, 11, 12, 4-sim (CPU/eval only, ~free), then 1–3 (single H100 bench), then 8; 7 only if real EP is a goal.

## 8. Papers / repos cited (arXiv ids from the handbook appendix; match by name)
- DeepSeek-V3 Technical Report, arXiv:2412.19437 (group-limited routing, EP64, FP8, DualPipe) [^203,42,236]
- DeepSeek-V4, arXiv:2606.19348; DeepSeek-V4.1-Flash, arXiv:2609.19969; DeepInfer (github.com/deepseek-ai/DeepInfer, plus Q&A and Zhihu release post)
- DeepSeek-V2, arXiv:2405.04434 (drop policy with ~10% undropped sequences) [^228]
- Kimi K3, arXiv:2607.24653; Kimi K2.5, arXiv:2602.02276
- Scalable Training of MoE with Megatron Core, arXiv:2603.07685 (ECHO, paged stash, FP8 10–25%) [^208,212,229]
- Megatron-LM PR #1913 fine-grained activation offloading [^211]
- Pangu Pro MoE (MoGE) arXiv:2505.21411; Pangu Ultra MoE arXiv:2505.04519 (drop rates) [^213,218]
- Intern-S1-Pro, arXiv:2603.25040 [^214]
- Llama 3 Meets MoE, arXiv:2412.09952 [^220,225]; MegaBlocks, arXiv:2211.15841 [^224]; ST-MoE arXiv:2202.08906 [^227]; MobileMoE arXiv:2605.27358 [^226]
- UltraEP, arXiv:2606.04101 [^221]; TerraceMoE arXiv:2608.27874 (hierarchical A2A cost model)
- Ling 2.0 / "Every Activation Boosted" arXiv:2510.22115 [^234]; Nemotron 3 Super arXiv:2604.12374, Ultra arXiv:2606.15007; Pretraining with NVFP4 arXiv:2509.25149; Practical FP4 on Hopper arXiv:2603.02731 [^241]
- Chen & Yao, Training-Free Halving of Activated Experts, arXiv:2609.04575; LExI arXiv:2509.02753; Elastic MoE arXiv:2509.21892 [^248]
- gpt-oss, GLM-5 arXiv:2602.15763, ZAYA1-8B arXiv:2605.05365
- MegaScale-Infer arXiv:2504.02263; Step-3 arXiv:2507.19427; AFD-Ledger (Qiu et al.) arXiv:2608.04502 (FastAFD critique); FarSkip-Collective arXiv:2511.11505
- RL: R3 (Ma et al.) arXiv:2510.11370; GSPO arXiv:2507.18071; Zheng et al. Stabilizing RL arXiv:2512.01374; He et al. Expert-Space Exploration arXiv:2609.13058; Instella-MoE arXiv:2609.00791; Mellum2 arXiv:2605.31268; MiMo-V2-Flash arXiv:2601.02780; QUADS arXiv:2607.15810 [^284]; NeMo-RL (stage1_rlvr.yaml); TRL GRPOConfig
- Others: DeepEP, vLLM dual-batch overlap, Transformer Engine, ModelOpt (no ids in text).
