%%md
# 05 · Inside the experts: what they learned, which ones matter, and where they would live

The OLMoE and Super-Experts papers make four claims about trained experts, and DeepSeek-V3 and Qwen3 say where they run. Every one of them is checked here on the trained models from notebook 02:

1. *"Most experts specialize by the kind of token, and only some by the subject of the text."*
2. *Consecutive tokens share an expert far more often than chance* (Mixtral: 24–28% vs 12.5%).
3. *A few experts matter far more than the rest* (Super Experts), and *half the experts can be removed with little loss* (REAP).
4. *Routing settles early* (OLMoE: 60% settled after 1% of training).
5. And, as in DeepSeek-V3 and Qwen3: what the routing means for **expert parallelism** on 8 GPUs: how much traffic stays home, and how uneven the GPUs are.

One more question the papers do not ask: **which tokens does the MoE actually win on?**

%%setup

%%code
MAIN = 'up-drop'        # the conversion analysed in depth (the best of notebook 02 is filled in below)
seam = {n: store.load(f'run_{n}') for n in ['up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared']}
seam = {n: r for n, r in seam.items() if r}
if seam:
    MAIN = min(seam, key=lambda n: seam[n]['final_val'])
print('model analysed in depth:', MAIN)
M = A(f'model:{MAIN}')
S = A('model:moe-scratch')
L, E, k = M['L'], M['E'], M['k']

%%md
## 1 · Token type or subject?

For every layer: the mutual information between a token's **class** (punctuation, digit, newline, function word, capitalised word, word start, word piece) and the experts it is sent to, against the mutual information between the **topic** of its document (math, biology, history, health, computing, physics/chemistry, from a keyword lexicon) and its experts. Both are divided by the entropy of the label, so they are on one scale. The grey line is the same token-class measure with the labels shuffled: what the marginals give by chance.

%%code
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, (m, name) in zip(axes, [(M, MAIN), (S, 'moe-scratch')]):
    ax.plot(range(1, L + 1), m['mi_class'], 'o-', color='#e87ba4', label='token class')
    ax.plot(range(1, L + 1), m['mi_topic'], 's-', color='#2a78d6', label='document topic')
    ax.plot(range(1, L + 1), m['mi_class_shuffled'], ':', color=viz.MUTED, label='token class, shuffled')
    ax.set_xlabel('layer'); ax.set_ylabel('I(label; expert) ÷ H(label)'); ax.set_title(f'{name}: what the router reads'); ax.legend(fontsize=8)
fig.tight_layout(); viz.save(fig, '05_type_vs_topic'); plt.show()
print('class share of the probe tokens:', dict(zip(M['classes'], M['class_share'])))
print('topic share (tagged tokens):   ', dict(zip(M['topics'], M['topic_share'])))

%%code
mid = L // 2
fig, axes = plt.subplots(2, 1, figsize=(15, 6.2))
for ax, key, labels, t in [(axes[0], 'class_expert', M['classes'], 'token class'), (axes[1], 'topic_expert', M['topics'], 'document topic')]:
    P_ = np.array(M[key][mid])
    lift = P_ / P_.mean(0, keepdims=True).clip(1e-9)
    im = ax.imshow(np.log2(lift.clip(1 / 8, 8)), cmap='PuOr_r', vmin=-3, vmax=3, aspect='auto', interpolation='nearest')
    ax.set_yticks(range(len(labels)), labels); ax.set_xlabel('expert'); ax.grid(False)
    ax.set_title(f'layer {mid + 1}: how much more often each {t} goes to each expert than the average token (log₂ lift)')
fig.colorbar(im, ax=axes, shrink=0.8); viz.save(fig, '05_heatmaps'); plt.show()

%%md
## 2 · Do neighbouring tokens share experts?

%%code
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(range(1, L + 1), M['first_repeat'], 'o-', color='#e87ba4', label=f'{MAIN}: same first-choice expert as the previous token')
ax.plot(range(1, L + 1), M['overlap'], 's-', color='#6250d6', label=f'{MAIN}: any of its 8 experts reused')
ax.axhline(M['chance_first'], ls=':', color='#e87ba4'); ax.axhline(M['chance_overlap'], ls=':', color='#6250d6')
ax.set_xlabel('layer'); ax.set_ylabel('share of tokens'); ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.set_title('Consecutive tokens and their experts (dotted: chance)'); ax.legend(fontsize=8); viz.save(fig, '05_consecutive'); plt.show()

%%md
## 3 · Which experts matter? Pruning and super experts

Every expert gets two scores on held-out text: how often it is chosen (frequency), and **REAP**'s router-weighted output norm (how much it changes the residual stream when chosen). The lowest-scoring experts in every layer are masked out of the router's choice, and the loss is measured on 262k held-out tokens.

%%code
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
for ax, (m, name) in zip(axes, [(M, MAIN), (S, 'moe-scratch')]):
    p = m['prune']
    for crit, col in (('frequency', '#2a78d6'), ('reap', '#e87ba4'), ('random', viz.MUTED)):
        ax.plot([f * 100 for f in p['fracs']], np.array(p[crit]) - m['base_loss'], 'o-', color=col, label=crit)
    ax.set_xlabel('experts removed from every layer (%)'); ax.set_ylabel('loss increase'); ax.set_title(f'{name}: pruning'); ax.legend()
fig.tight_layout(); viz.save(fig, '05_pruning'); plt.show()
for m, name in [(M, MAIN), (S, 'moe-scratch')]:
    s = m['super']
    print(f"{name}: removing the 3 experts with the largest activations {s['experts']} (max |out| {', '.join(f'{v:.1f}' for v in s['maxabs'])}) "
          f"→ +{s['loss_removed'] - s['base']:.4f};  3 random experts → +{np.mean(s['loss_random']) - s['base']:.4f} "
          f"(range {min(s['loss_random']) - s['base']:+.4f} … {max(s['loss_random']) - s['base']:+.4f})")

%%code
fig, ax = plt.subplots(figsize=(9, 3.6))
mx = np.array(M['maxabs'])
for l in range(L):
    ax.scatter(np.full(E, l + 1) + np.random.default_rng(l).uniform(-0.25, 0.25, E), mx[l], s=9, color=viz.SLOTS[l % 8], alpha=0.7)
ax.set_yscale('log'); ax.set_xlabel('layer'); ax.set_ylabel('largest |output| of the expert'); ax.set_title(f'{MAIN}: every expert\'s largest activation')
viz.save(fig, '05_super'); plt.show()

%%md
## 4 · Top-k at inference

The router was trained with k = 8. Asking it for fewer or more experts at inference shows how much each extra expert is worth.

%%code
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for m, name, col in [(M, MAIN, '#e87ba4'), (S, 'moe-scratch', '#e34948')]:
    t = m['topk_infer']; ax.plot(t['k'], t['loss'], 'o-', color=col, label=name)
ax.axvline(k, ls=':', color=viz.INK2); ax.set_xlabel('experts per token at inference'); ax.set_ylabel('loss'); ax.set_xscale('log', base=2)
ax.set_title('k at inference (trained with k = 8)'); ax.legend(); viz.save(fig, '05_topk'); plt.show()

%%md
## 5 · Routing settles early

From the routing traces: at every evaluation, the share of a probe token's experts that are still among its experts at the end of training, rescaled so chance (k/E = 12.5%) is 0 and identical is 1.

%%code
st = A('settle')
fig, ax = plt.subplots(figsize=(9, 4))
for i, (n, d) in enumerate(st.items()):
    t = np.array(d['tokens']); frac = (t - t[0]) / max(1, t[-1] - t[0])
    ax.plot(frac * 100, d['settled'], 'o-', ms=3, color=viz.color(n, i), label=n)
ax.axhline(0.6, ls=':', color=viz.INK2); ax.text(70, 0.62, "OLMoE: 60% after 1%", fontsize=8)
ax.set_xlabel('share of the run (%)'); ax.set_ylabel('agreement with final routing (0 = chance)'); ax.set_xscale('symlog', linthresh=1)
ax.legend(fontsize=7.5); ax.set_title('How fast routing stops changing'); viz.save(fig, '05_settle'); plt.show()

%%md
## 6 · Where does the MoE win?

Per-token loss of the MoE minus the dense control on the same 131k held-out tokens, grouped by the class of the token being predicted, and by how frequent that token is in the training data.

%%code
W = A(f'wins:{MAIN}')
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
bc = W['by_class']; names = list(bc)
axes[0].barh(names, [bc[n][0] for n in names], color=['#e87ba4' if bc[n][0] < 0 else viz.MUTED for n in names])
axes[0].axvline(0, color=viz.INK2, lw=0.8); axes[0].set_xlabel('loss(MoE) − loss(dense), per token'); axes[0].invert_yaxis()
axes[0].set_title('by the class of the token being predicted')
bf = W['by_freq']; fn = list(bf)
axes[1].bar(fn, [bf[n][0] for n in fn], color='#6250d6'); axes[1].axhline(0, color=viz.INK2, lw=0.8)
axes[1].set_xlabel('how often the target token appears in 20M training tokens'); axes[1].set_title('by target-token frequency')
fig.tight_layout(); viz.save(fig, '05_wins'); plt.show()
print(f"mean Δ {W['mean_delta']:+.4f}; MoE better on {W['frac_better']:.1%} of tokens")

%%md
## 7 · Placing the experts: expert parallelism with real routing

Qwen3-30B-A3B puts 128 experts on 8 GPUs, 16 each. The same layout for this model: 64 experts, **8 per GPU**, each GPU holding 1/8 of the batch's tokens. The routing is the model's real routing on held-out text, so the imbalance is the real one, not a uniform assumption. (The shared-expert model has 60 routed experts, which do not divide over 8 GPUs, so this section uses the 64-expert `up-partition` model.)

%%code
EP_MODEL = 'up-partition'
ep = A(f'ep:{EP_MODEL}')
c, b = ep['contiguous'], ep['balanced']
print(f"assignments that stay on their home GPU: {np.mean(c['stay_home']):.1%} (uniform routing: {1/8:.1%})")
print(f"GPU-level MaxVio, experts placed in order (0-7 on GPU 0, …): mean {np.mean(c['maxvio']):.2f}, worst layer {max(c['maxvio']):.2f}")
print(f"GPU-level MaxVio, experts placed by measured load (EPLB-style): mean {np.mean(b['maxvio']):.3f}, worst {max(b['maxvio']):.3f}")
span = np.array(c['gpus_per_token']).sum(0); span = span / span.sum()
print('GPUs one token\'s 8 experts live on:', {i: f'{v:.1%}' for i, v in enumerate(span) if v > 0.001})
bw = {'NVLink 4 (H100, 450 GB/s)': 450e9, 'NVLink 5 (B200, 900 GB/s)': 900e9, 'network card (50 GB/s)': 50e9}
print(f"\nall-to-all per 1,024-token sequence (dispatch + combine, fwd + bwd, 7/8 leaves the GPU): {ep['bytes_per_seq']/1e6:.1f} MB")
for k_, v in bw.items():
    print(f'   {k_:<28} {ep["bytes_per_seq"] / v * 1e3:7.3f} ms')
print(f"compute for the same sequence: {ep['flops_per_seq']/1e12:.3f} TFLOP; at the measured {S['name']} step rate this is the yardstick")

%%code
fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, d, t in [(axes[0], c, 'experts placed in order'), (axes[1], b, 'experts placed by load')]:
    g = np.array(d['gpu_load']); g = g / g.mean(1, keepdims=True)
    im = ax.imshow(g, cmap='RdBu_r', vmin=0.5, vmax=1.5, aspect='auto'); ax.set_xlabel('GPU'); ax.set_ylabel('layer'); ax.grid(False)
    ax.set_title(f'{t}: tokens per GPU ÷ mean (MaxVio {np.mean(d["maxvio"]):.2f})')
fig.colorbar(im, ax=axes, shrink=0.8); viz.save(fig, '05_ep'); plt.show()
