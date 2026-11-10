%%md
# 01 · The dense model, and the arithmetic of the MoE it will become

> **Brief.** *Train a Linear model and convert that into an MoE! Your call on model size and data trained on, but must show they continue to train and reduce loss!*
>
> In class, "linear model" meant a **dense** transformer: the one whose feed-forward block is plain linear layers, before any of it is turned into experts.

This notebook does three things.

1. It builds the dense model and the MoE it will become, and counts both the way lesson §1 counts Qwen3-30B-A3B: **total** parameters (what memory pays for) and **active** parameters (what compute pays for).
2. It measures what one MoE training step actually costs on one GPU, against the dense step. The lesson's rule (§6) is that compute follows the active parameters; a single-GPU PyTorch implementation has to earn that.
3. It trains the dense model for the first 50M tokens of the token clock. Every MoE in this repo starts from that checkpoint.

%%setup

%%md
## 1 · Two sizes, at the lesson's scale and at ours

First the lesson's own model. `s14/theory.py` holds §1's arithmetic as functions, and the test suite checks every number it prints.

%%code
q = theory.counts()
rows = [('attention, per layer', q['attention_layer']), ('one expert, 3 × 2048 × 768', q['expert']),
        ('128 experts, per layer', q['experts_layer']), ('router, per layer', q['router']),
        ('embeddings (input + output)', q['embeddings']), ('TOTAL', q['total']),
        ('ACTIVE per layer', q['active_layer']), ('ACTIVE', q['active'])]
for k, v in rows:
    print(f'{k:<30} {v/1e6:>12,.2f} M')
print(f"\ntraining state at 16 B/param: {q['train_state_gib']:.0f} GiB   |   work per token, 6 × active: {q['flops_per_token']/1e9:.1f} GFLOP")
print(f'total ÷ active = {q["total"]/q["active"]:.1f}')

%%md
Now ours. The dense model is the Session 13 GPT (12 layers × 384, 6 heads, RoPE, tied 50k embedding), with its MLP replaced by the lesson's expert formula (§3), a **SwiGLU of width 1,024**:

$$E(x) = W^{\text{down}}\big(\text{SiLU}(W^{\text{gate}}x) \odot W^{\text{up}}x\big)$$

That is 3 × 384 × 1,024 = 1.18M weights per layer, exactly as many as S13's 2 × 384 × 1,536 GELU MLP. And 1,024 = 8 × 128, the way the lesson's 6,144 = 8 × 768: **the dense network is eight slices of 128 neurons**, and that is the unit every conversion in notebook 02 works with.

The main MoE has **64 experts of width 128, top-8**. One token uses 8 × 128 = 1,024 of width, so it does the dense model's work. The layer stores 64 × 128 = 8,192 of width, eight times as much.

%%code
from s14.model import GPT, ModelCfg
from s14.moe import MoECfg
shapes = {
    'dense (SwiGLU 1,024)':          ModelCfg(),
    'MoE 64 × 128, top-8':           ModelCfg(ffn='moe', moe=MoECfg(n_experts=64, top_k=8, d_expert=128)),
    'MoE 8 × 1,024, top-1 (copy)':   ModelCfg(ffn='moe', moe=MoECfg(n_experts=8, top_k=1, d_expert=1024)),
    'MoE shared 512 + 60 × 128, top-4': ModelCfg(ffn='moe', moe=MoECfg(n_experts=60, top_k=4, d_expert=128, d_shared=512)),
    'dense 8× wide (SwiGLU 8,192)':  ModelCfg(d_ff=8192),
}
table = {}
for name, mc in shapes.items():
    with torch.device('meta'):
        c = GPT(mc).counts()
    table[name] = c
    print(f"{name:<34} total {c['total']/1e6:7.1f}M   active {c['active']/1e6:6.1f}M   "
          f"non-emb total {c['non_embedding_total']/1e6:6.1f}M   active {c['non_embedding_active']/1e6:5.1f}M   "
          f"{c['flops_per_token']/1e6:6.1f} MFLOP/token   state {c['total']*16/GiB:5.2f} GiB")

%%md
Every MoE here has **the same total (139.7–139.9M) and the same active size (40.6–40.9M), to within 0.7%**. That is deliberate: the conversions in notebook 02 differ only in how their experts start, never in how big they are.

| | total ÷ active | non-embedding total ÷ active |
|---|--:|--:|
| Mixtral 8x7B | 3.6 | |
| **this repo's MoE** | **3.4** | **5.6** |
| Qwen3-30B-A3B (the lesson's model) | 9.1 | |
| DeepSeek-V3 | 18.1 | |

The tied 50k × 384 embedding (19.3M) is a fifth of the active model here, so it pulls the overall ratio down; the transformer itself is 5.6× sparse, between Mixtral and Qwen3.

%%code
fig, ax = plt.subplots(figsize=(9, 3.6))
names = list(table)
parts = [('embedding', 'embedding', '#c9c5d3'), ('attention', 'attention', '#8a8695'), ('ffn_active', 'FFN, active', '#1baf7a')]
y = np.arange(len(names))
for i, n in enumerate(names):
    c, left = table[n], 0
    for key, lab, col in parts:
        ax.barh(i, c[key] / 1e6, left=left, color=col, height=0.62, label=lab if i == 0 else None)
        left += c[key] / 1e6
    idle = c['ffn_total'] - c['ffn_active']
    ax.barh(i, idle / 1e6, left=left, color='#1baf7a', alpha=0.22, height=0.62, hatch='////', edgecolor='#1baf7a',
            linewidth=0, label='FFN, stored but idle for this token' if i == 1 else None)
    ax.text(left + idle / 1e6 + 1.5, i, f"{c['total']/1e6:.0f}M stored · {c['active']/1e6:.0f}M used", va='center', fontsize=8.5, color=viz.INK2)
ax.set_yticks(y, names); ax.invert_yaxis(); ax.set_xlabel('parameters (M)'); ax.set_xlim(0, 200)
ax.set_title('Same work per token, eight times the feed-forward weights')
ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=4, fontsize=8.5); ax.grid(axis='y', visible=False)
viz.save(fig, '01_accounting'); plt.show()

%%md
## 2 · What one step costs on one GPU

Lesson §6: *compute follows the active parameters, memory follows the total.* On paper the 64-expert MoE does the dense model's FLOPs. In practice the step has to **sort 262,144 (token, expert) assignments by expert, gather the tokens, run 64 small matmuls, and scatter the results back** (§11, §16 steps 2–9, all on one GPU). This is the cost of that machinery, at the training batch of 32 × 1,024 tokens.

`backend='loop'` runs one matmul per expert; `backend='gmm'` runs all 64 in one `torch._grouped_mm` call, which PyTorch 2.8 supports on Hopper (sm90) but not on the A100.

%%code
import glob
bench = {}
for p in sorted(glob.glob(str(store.results_dir() / 'bench_throughput_*.json'))):
    d = json.load(open(p)); bench[d['gpu']] = d
for g, d in bench.items():
    print(f"== {g} (torch {d.get('torch')}, grouped mm: {d.get('grouped_mm')})")
    for n, r in d['configs'].items():
        if r['oom']:
            print(f'   {n:<30} out of memory'); continue
        print(f"   {n:<30} {r['tok_per_s']:>9,.0f} tok/s   {r['peak_gib']:5.1f} GiB   {r['tflops']:5.1f} TFLOP/s of model FLOPs")

%%md
That is the A100-40GB: the dense model fits at 26.9 GiB, every fine-grained MoE runs out of memory at batch 32 (see the README's *What went wrong*). Everything in this repo therefore trained on an **H100 80GB**, and the honest measure of step cost is the throughput of the real training runs, all at batch 32 × 1,024 on the same card:

%%code
TP = ['dense', 'dense-wide', 'moe-scratch', 'up-copy', 'up-shared', 'up-slice', 'bal-cf1', 'bal-cf125', 'bal-aux', 'bal-bias-seq', 'bal-none']
rows = [(n, store.load(f'run_{n}')) for n in TP]
for n, r in rows:
    if r:
        print(f"{n:<14} {r['tok_per_s']:>9,.0f} tok/s   peak {r['peak_mem_bytes']/GiB:5.1f} GiB   "
              f"{r['tok_per_s'] * r['counts']['flops_per_token'] / 1e12:6.1f} TFLOP/s of model FLOPs   final MaxVio {np.mean([v for v in r['curve']['maxvio'][-20:] if v is not None]) if r['cfg']['ffn'] == 'moe' else 0:.2f}")
fig, ax = plt.subplots(figsize=(9, 3.8))
ok = [(n, r) for n, r in rows if r]
ax.barh([n for n, _ in ok], [r['tok_per_s'] / 1e3 for _, r in ok], color=[viz.DENSE if r['cfg']['ffn'] == 'dense' else '#e87ba4' for _, r in ok])
ax.invert_yaxis(); ax.set_xlabel('training throughput, thousand tokens/s (H100, batch 32 × 1,024)')
ax.set_title('Same FLOPs per token, very different speed'); ax.grid(axis='y', visible=False)
viz.save(fig, '01_throughput'); plt.show()

%%md
The numbers say three things.

* **The MoE is about 2.7× slower per token than the dense model** on one H100, although it does the same FLOPs. The extra time is the dispatch machinery (§11): routing, sorting 262k assignments, gathering, scattering, and the balance statistics. None of it is matrix math, so the matrix units sit partly idle.
* **The per-expert loop was the slowest by far** until I split the expert weights with `unbind` and, more importantly, stopped giving cuBLAS a new matrix shape for every expert at every step. The padded batched backend (one `bmm` for all 64 experts, padded to a 256-row bucket) is the one every run uses. See *What went wrong on the way* in the README.
* **Memory follows the total, plus the dispatch buffers.** The MoE holds 3.4× the dense model's weights, and the (token, expert) copies are 8× the token activations of a dense FFN input.

## 3 · Training the dense model

The model trains on the first 50M tokens of the clock: warmup over 2M tokens, then a flat 2e-3. The schedule is warmup-stable-decay over a 100M horizon, so the dense checkpoint at 50M is taken **mid-plateau, before any decay**. That is the honest place to cut a model open: none of the comparisons in notebook 02 gets a model that has already been annealed.

A second dense model (`dense-s1`) with a different initialisation, and a dense model trained straight through to 100M (`dense-full`), are the references for seed noise and for the cost of restarting. A dense model with an **8× wider** FFN (`dense-wide`, SwiGLU 8,192) has the same total parameters as the MoE but 3.4× its active compute: the ceiling for what the extra weights could buy.

%%code
D = {n: R(n) for n in ['dense', 'dense-s1', 'dense-full', 'dense-wide']}
for n, r in D.items():
    print(f"{n:<12} val {r['final_val']:.4f} at {r['t_end']/1e6:.0f}M tokens | {r['tok_per_s']:>9,.0f} tok/s | peak {r['peak_mem_bytes']/GiB:5.1f} GiB | ${r['cost_usd']:.3f}")
print(f"\nseed spread at 50M: {abs(D['dense']['final_val'] - D['dense-s1']['final_val']):.4f}")
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for n, r in D.items():
    c = r['curve']
    axes[0].plot(c['tokens'], viz.ema(c['loss'], 0.95), color=viz.color(n), label=viz.label(n), lw=1.4)
    axes[1].plot(r['evals']['tokens'], r['evals']['val'], 'o-', ms=3, color=viz.color(n), label=f"{viz.label(n)}: {r['final_val']:.4f}")
for ax, t in zip(axes, ['training loss (EMA)', 'validation loss']):
    viz.mtok(ax); ax.set_ylim(3.8, 6.0); ax.set_xlabel('tokens'); ax.set_title(t); ax.legend(fontsize=8)
axes[1].axvline(50e6, color=viz.GRID, lw=5, zorder=0); axes[1].text(51e6, 5.8, 'the cut', fontsize=8, color=viz.MUTED)
fig.tight_layout(); viz.save(fig, '01_dense'); plt.show()

%%code
for s in D['dense'].get('samples', []):
    print('·', s.replace('\n', ' '), '\n')
