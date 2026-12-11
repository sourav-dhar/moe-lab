# Digest 01 — Introduction, Setup & first run (HF "Ultimate MoE Training Handbook")
Slice: 1-introduction.md (§1), 2-setup-and-your-first-run.md (§2.0–2.5), 5-conclusion.md (head + flag list skimmed).
Convention: [§x.y] = section id. "figure only" = number not in the text. Everything is paraphrased.

**Big caveat up front:** §2 contains NO loss curves, no val loss, no tokens/s, no MFU, no cost, no total token budget, no seeds/noise floor. The first-run chapter is a *setup/plumbing* chapter (120-iteration sanity runs). The only quantitative "results" are parameter counts, an all-to-all bandwidth baseline, and determinism/parity checks. Results live in ch.3 (other digests).

## 1. What the handbook is; map of sections
- A practitioner guide to training MoE LLMs with Megatron-LM on GPU clusters; sequel to the Smol Training Playbook (dense SmolLM3), which only touched MoE design (sparsity, granularity, shared experts, balancing) [§1]. Reading time 1–2 days [§1].
- Motivation: 18 of top-20 open-weight models on the Artificial Analysis index are MoE (the two dense exceptions at ranks 12–13) [§1].
- Three new things vs dense: a router, balanced expert load, and a token all-to-all between GPUs each MoE layer [§1]. Triage flowchart (symptom → first signal → section) is Fig 1.2 (interactive, figure only) [§1].
- Audience: people who already trained a dense model on a GPU cluster; ch.2 trains a small MoE on one node; ch.3 can be read without hardware [§1, §2.0].
- Map:
  - §1 Introduction.
  - §2 Setup and first run: 2.0 What you need · 2.1 Test your hardware · 2.2 Build your image · 2.3 Tokenize · 2.4 Dense baseline · 2.5 Your first MoE.
  - §3 Anatomy of MoE training: 3.0 Monitoring, 3.1 Router scoring, 3.2 Routing strategy, 3.3 Load balancing, 3.4 Experts, 3.5 Block layout, 3.6 Training (upcycling, Muon, MTP, stability), 3.7 Systems (profiling, interconnect, overlap, memory, group-limited routing, capacity, precision) (ids inferred from flag list [§5]).
  - §4 From training to serving (low-bit, RL, routing replay).
  - §5 Conclusion (all flags by section; closing call to publish negative results and rerun ablations at other scales — many recs rest on one ablation in one lab's setup [§5]). A.2 = symptom→config appendix [§5].
- Advice in §5: bring flag groups in one at a time and measure each vs the run before; gains need not add [§5].

## 2. THE TRAINING SETUP (every number in the slice)
**Hardware / infra [§2.0]:** Slurm, 8-GPU nodes, Enroot+Pyxis containers, AWS P5 (8×H100 80GB per node) with EFA. Dense baseline and first MoE each use ONE node (8 GPUs). Network checks use 2/4/8 nodes. Alternative: HF Jobs `h200x8` (8×H200 141GB), 30-min default timeout [§2.0].
**Software [§2.0, §2.2]:** NGC PyTorch image `26.06-py3` (reported torch 2.13.0a0+8145d630e8.nv26.06, Transformer Engine 2.16.0+4220403e). Megatron-LM pinned at commit `d6316eb45` (full hash d6316eb45bf1bfbb6f1f848c0b56e55166564d80), mounted not baked in. EFA installer 1.49.0, aws-ofi-nccl v1.19.2. Trackio 0.42.0 for logging. datatrove pinned at commit 2c895af7a9.
**Data [§2.3]:** FineWeb-Edu; Llama 3.2 tokenizer (`meta-llama/Llama-3.2-1B`, ungated copy `unsloth/Llama-3.2-1B`, identical ids); vocab 128,256 [§2.4]; `<|end_of_text|>` (id 128001) appended per document. Megatron .bin/.idx via datatrove `MegatronDocumentTokenizer`. 100 Slurm array tasks (12 CPUs, 24 GB each), random 7.4% document sample (`--sample-rate 0.074`); resulting token count NOT stated (7.4% doc fraction does not fix tokens) [§2.3]. `--split 100,0,0` (no held-out split in first runs; "reserve a held-out split before comparing quality") [§2.3]. `--data-args-path`, persistent `--data-cache-path`.
**Dense model [§2.4]:** 16 layers, hidden 2,048, FFN 8,192, vocab 128,256, ≈1.22B params (1.219B per §2.5). Head count, GQA, norm, rope settings: not in this slice.
**MoE model [§2.5]:** same trunk; FFN layers replaced by 64 experts, expert width (`--moe-ffn-hidden-size`) 1,024, top-8. Bias-free SwiGLU expert = 3×2048×1024 = 6,291,456 params; 8 active = 50,331,648 = dense FFN (3×2048×8192). Total 6.86B, active 1.221B (dense 1.219B) → ≈5.6× total/active ratio. Extra: small router matrix per layer. `--ffn-hidden-size 8192` stays in script (dense), MoE width from `--moe-ffn-hidden-size`. All 16 layers MoE in this run (layer-freq knob appears only in §3.5 flag list).
**Parallelism [§2.4, §2.5]:** dense TP=PP=EP=CP=1, DP 8, `--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather`. MoE: `--expert-model-parallel-size 8 --expert-tensor-parallel-size 1` (8 experts/GPU).
**Batching [§2.4]:** micro-batch 8/GPU, global batch 512 seqs (8 GPUs × 8 = 64/microbatch, 8 grad-accum steps), seq len 4,096 → 2,097,152 tokens/step (~2.1M). Run length: 120 iterations (≈251.7M tokens, derived) ending in LR stable phase; checkpointing and validation off.
**LR schedule [§2.4]:** `--lr-decay-style WSD` (warmup–stable–decay), peak 5e-4; decay only near the end of the configured token budget (warmup length, decay length, min LR, total budget: not in text). Optimizer name/betas/WD/clip: not in slice (Muon appears as an option in §3.6 flags, `--muon-extra-scale-factor 0.2`).
**Precision / memory [§2.4, §2.5]:** bf16 implied, not stated in slice; full activation recompute (`--recompute-granularity full --recompute-method uniform --recompute-num-layers 1`) in BOTH models — without it mb=8 OOMed in native CE loss; `--cross-entropy-loss-fusion --cross-entropy-fusion-impl native`.
**MoE flags [§2.5]:** `--num-experts 64 --moe-ffn-hidden-size 1024 --moe-router-topk 8 --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 1e-3 --moe-router-dtype fp32 --moe-per-layer-logging`.
**Hardware network baseline [§2.1]:** DCGM `dcgmi diag -r 1 --fail-early` per node (a level-2 diag once showed thermal + PCIe + memory failures on 3 GPUs). nccl-tests `alltoall_perf -b 8G -e 8G -g 1 -c 1 -n 20`, 8 GiB/rank: busbw 77.14 GB/s on 2 nodes (#wrong 0), 39.25 on 4, 30.91 on 8. A separate 2-node run with NCCL tuning vars: all-to-all 39.84 GB/s but all-reduce 398.52 GB/s (different node pairs → effect of tuning not identifiable). Policy: ≥90% of same-node-count baseline (≈69 GB/s for the 2-node case); a fixed 33 GB/s threshold would wrongly pass the slow 2-node and reject the 8-node.  Runtime check: `--gpu-sniff-test-interval <n>` (includes EP all-to-all) [§2.1].
**NCCL/EFA env [§2.2]:** LD_LIBRARY_PATH to /opt/amazon/{ofi-nccl,efa}/lib; `NCCL_NET_PLUGIN=ofi` (by name; a path broke it); `FI_PROVIDER=efa`; `FI_EFA_USE_DEVICE_RDMA=1`; `NCCL_SOCKET_IFNAME='^lo,docker0,veth_def_agent'`; `NCCL_DEBUG=INFO`; success line "Using network Libfabric" (vs Socket = fallback).
**Throughput / MFU / cost / time:** none in slice (figure only / absent). **Evaluation protocol:** none in slice (validation disabled; only train loss, grad norm, step time vs dense reference in Trackio) [§2.4]. **Seeds / noise floor / "is a gap real":** no statistical protocol; the only repeatability tool is deterministic mode (below) [§2.5].

## 3. First-run walkthrough [§2.3–2.5]
1. Tokenize once so dense and MoE read identical tokens (model change ≠ data change) [§2.3]. Smoke-test 1,000 docs, verify via Megatron's `IndexedDataset` that each sequence ends in token 128001 [§2.3].
2. Dense baseline: launch `first_run.sbatch dense`, 120 iters, keep loss / grad-norm / step-time as reference [§2.4].
3. MoE: `first_run.sbatch moe`; same data, batch, optimizer, recompute so only the FFN changes [§2.5]. Active params match (1.221B vs 1.219B) but step time does not automatically match: dispatch + communication [§2.5].
4. Sanity checks (all in §2.5):
   - 1-expert top-1 MoE ≡ dense. Upcycled from dense checkpoint, it stayed within 0.00087 over 15 aligned steps; from its own init the runs are 2.72 apart at iteration 4. Telltales: load-balance loss exactly 1; ≈32,770 zeros in the MoE grad vs ≤17 dense (router weights get no gradient with one expert).
   - Pitfall: at the pin, upcycling needed two local patches to `training.py` (kwarg `model` vs `ddp_model` in load_checkpoint; dense model built from stale MoE config → missing `pre_mlp_layernorm` key).
   - Deterministic mode: `--deterministic-mode` requires turning OFF CE loss fusion, TP comm overlap, fused aux-loss kernel; `NVTE_ALLOW_NONDETERMINISTIC_ALGO` only 0; it sets NCCL_ALGO=Ring, NCCL_EP_HT_EM_AG_SCAN_MODE=1, CUBLAS_WORKSPACE_CONFIG=:4096:8. Test: MoE at mb 2, GB 64, 12 iters, two runs identical in lm loss / balance loss / grad norm / grad zeros every step; without it lm loss differed from step 1, up to 0.00063.
   - Debug rule: problem in both dense and MoE → shared setup; only in MoE → routing/expert execution [§2.5].
5. Pitfalls: missing EFA libs → silent socket fallback; NCCL picking `veth_def_agent` → Connection refused [§2.2]; `latest` nccl-tests image drifts [§2.1]; full recompute needed at mb 8 [§2.4]; all-reduce healthy ≠ all-to-all healthy [§2.1]; don't read a bandwidth delta across different node pairs [§2.1].

## 4. Rules of thumb / recommendations (with ids)
- Test hardware with the all-to-all you'll use, not only all-reduce [§2.1]; baseline per node count; require ≥90% of baseline + `#wrong`=0 [§2.1]; keep node list with baselines [§2.1].
- Run DCGM level 1 before training; levels 3/4 are for maintenance windows [§2.1].
- Pin image, Megatron commit, versions; record image + net settings with every measurement [§2.2].
- Verify "Using network Libfabric" in NCCL log on first multi-node run [§2.2].
- Tokenize once; dense and MoE share data; reserve a held-out split before comparing quality [§2.3].
- Same data, batch, optimizer, recompute across dense and MoE so the first comparison isolates one change [§2.4, §2.5].
- Choose expert width so active FFN params equal the dense FFN (8×1024 = 8192) [§2.5].
- Keep a dense reference and diff step time/loss/grad norm against it [§2.5].
- Use a 1-expert/top-1 upcycled parity run as a correctness test of the MoE path [§2.5].
- Turn on deterministic mode before comparing two runs or chasing a NaN [§2.5].
- Flags recommended in §5 for the first MoE: aux_loss 1e-3, router fp32 (bf16 ties can flip experts) [§5/3.1], per-layer logging [§5/3.0], EP=8 inside one node [§5/3.7], `--rerun-mode validate_results` (default, keep) [§5/3.6].
- Add recommended flag groups one at a time; gains may not be additive [§5].

## 5. Comparison vs moe-lab (README Setup, moelab/moe.py MoECfg, model.py ModelCfg)
| Aspect | HF handbook (§2) | moe-lab | Status / implication |
|---|---|---|---|
| Active params | 1.22B (dense 1.219B) | 40.6M dense / 40.9M MoE | Differ ~30×; qualitative effects only |
| Total/active | 6.86B/1.221B = 5.6× | 139.9M/40.9M = 5.6× (README) | **Match ratio** |
| Layers × width | 16 × 2048 | 12 × 384, 6 heads | Differ |
| Experts / top-k | 64 / 8, width 1024 (=8×1024 dense) | 64 / 8, width 128 (8×128 = 1024) | **Match 64/top-8 and "active FFN = dense FFN" rule**; our experts 8× narrower |
| MoE layers | all 16 | all 12 (`moe_layers=()`) | Match |
| Expert type | bias-free SwiGLU | bias-free SwiGLU | Match |
| Balancing | aux_loss, coeff 1e-3 (Switch-style) | default `bias` γ=1e-3 + seq_aux 1e-4, sigmoid; Switch aux α sweep exists (README §3) | Differ in default; **we already run their 1e-3 aux arm** ("Qwen3's value") → directly comparable arm |
| Router dtype | fp32 | `router_fp32=True` | Match |
| Dispatch | alltoall + grouped GEMM, EP=8 | dropless grouped dispatch on 1 GPU (`backend`) | Differ (no comms); throughput not comparable |
| Data | FineWeb-Edu, Llama-3.2 tokenizer (128,256) | FineWeb-Edu sample-10BT, GPT-2 BPE (50,304) | Same corpus family; different tokenizer → loss in nats/token NOT comparable |
| Seq / batch | 4,096 × 512 = 2.1M tok/step | 1,025-window × 32 (32k tok/step) | Differ ~64× |
| Tokens | ≥~252M by 120 iters (setup check); budget unspecified | 105M (100M clock), 30M for scratch runs | Not comparable |
| LR | WSD, peak 5e-4 | WSD, peak 2e-3, 10% floor, tuned {2e-3,1e-3,5e-4} | Both WSD; we sweep LR, they don't (in slice) |
| Optimizer | not in slice (Adam implied; Muon in §3.6) | AdamW(0.9,0.95), clip 1, wd 0 | Unknown |
| Precision | bf16 + fp32 router; recompute full | bf16 autocast, fp32 residual; optional recompute | ~Match |
| Eval | none yet (train loss, grad norm) | held-out val every 2.5M, final 2M tokens, seeds | We are stricter |
| Noise floor | deterministic mode only | 2nd seed, dense ctrl varies 0.0007 | **We can adopt determinism check; they lack a noise floor in §2** |
| Hardware | 8×H100/node, EFA | 1×H100 | Differ |
Implication: our results are mechanism-level replications at 1/30 active scale with different tokenizer; compare *directions and ratios* (e.g. aux 1e-3 vs others, total/active 5.6×), never absolute loss/throughput. Their §2 gives no loss to compare against anyway.

## 6. Proposals for moe-lab tier-0 (12×384, 64×128 top-8, 30M tokens, ~\$0.4/run)
Per-run metric: final held-out val loss (2M tok) ± seed noise; plus MaxVio, grad zeros.
1. **`parity-1e-top1`** (§2.5): 1 expert, width 1024, top-1, upcycled from the dense checkpoint (or loaded dense weights, router frozen/ignored); compare to dense over ≥15 steps. Expect |Δloss| < ~1e-3 (their 0.00087), balance loss ≡ 1, router grad zeros = router param count. From-scratch MoE init should be far off (they saw 2.72 at iter 4 at 1.2B scale; magnitude at our scale untested). Cheap unit test; maybe already in tests/.
2. **`determinism`** (§2.5): same config twice, tiny batch, 12 steps; expect bit-identical loss/aux/grad-norm with deterministic algorithms (`torch.use_deterministic_algorithms`, fixed CUBLAS_WORKSPACE_CONFIG=:4096:8) and divergence ~6e-4 without. Use it to measure our own nondeterminism floor from the loop/grouped-mm backends before trusting small gaps.
3. **`aux1e-3-vs-bias`** from-scratch 30M tokens: arms Switch aux α=1e-3 (their §2.5 default), bias γ=1e-3 + seq 1e-4 (ours). Hyperparameters otherwise identical; ≥2 seeds. Their claim in §2: aux 1e-3 is a sane start only; ranking is a §3.3 claim (not in this slice) — no expected outcome from §2. (README already has α=1e-3 run at 4.6393.)
4. **`dense-ref-diff`** (§2.5 rule): log step time, loss, grad norm for dense vs MoE at identical batch; confirm active-matched MoE has *higher* step time (their warning). We already measured 72–150k vs 350k tok/s (README §1).
5. **`router-bf16`** (flag §3.1, cited in §5): `router_fp32=False` vs True, 2 seeds; their claim: bf16 ties can flip expert choices (effect size not given here).
6. **`recompute-on/off`** (`recompute` field): confirm no loss change and the memory/throughput delta; matches their "keep it in both so comparison isolates one change" [§2.4].
7. Scale/WSD note: use WSD (they do, §2.4); keep common clock/tokens across arms [§2.3].

## 7. Papers cited in this slice
None with arXiv ids appear in §1, §2 or the §5 head. Footnotes [^1]–[^14] are bare markers whose text was not converted into the markdown (the footnote list is absent); their content looks like web docs (Artificial Analysis index, Smol Training Playbook, Slurm/Pyxis/Enroot docs, DCGM, AWS NCCL-tests recipe, HF Jobs docs, Trackio, Megatron source lines), not papers. The Smol Training Playbook [^2] is an HF blog, not arXiv. Papers named in the flag list for later slices: DeepSeek-V3 (seq_aux_loss), DeepSeek-V4 (hash layers), Kimi K3 (SiTU-GLU), Muon — ids to be taken from the other digests.
