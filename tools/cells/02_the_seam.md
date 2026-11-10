%%md
# 02 · The seam: turning the dense model into an MoE, and showing it keeps learning

> **Brief.** *…convert that into an MoE! … must show they continue to train and reduce loss!*

At 50M tokens the dense model is cut open and its feed-forward network is rebuilt as experts. Every arm below starts from **the same dense checkpoint**, trains on **the same next 50M tokens in the same order**, and has **the same total and active size** (notebook 01). The only thing that differs is **how the experts start** (lesson §15):

| arm | how the experts start | exact at the seam? |
|---|---|---|
| `dense-cont` | no conversion: the dense model keeps training (the control) | — |
| `up-copy` | 8 full copies of the dense FFN, top-1 (sparse upcycling, Google 2022) | yes, for any router |
| `up-copy-switch` | the same copies, but Switch's un-normalised gate (so the router can learn) | approximately |
| `up-slice` | 64 experts = 8 clones of each of the 8 slices of 128 neurons, top-8, scaling factor 8 | **yes** |
| `up-slice-noscale` | the same, without the routed scaling factor | no: every slice counts 1/8 |
| `up-partition` | every expert a random 128 of the 1,024 neurons (overlapping) | in expectation only |
| `up-drop` | slice, then half of every expert's neurons redrawn (Drop-upcycling, r = 0.5) | no, by design |
| `up-shared` | a random half of the neurons → shared expert; the other half → 60 routed experts, top-4 | in expectation only |
| `moe-scratch` | the same 64 × 128 MoE trained from random weights for all 100M tokens | — |

All MoE arms use the lesson's V5 recipe (§20): sigmoid scores, auxiliary-loss-free bias balancing (γ = 0.001) with a 1e-4 sequence-level loss, router in fp32, dropless.

%%setup

%%code
SEAM = ['dense-cont', 'up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared']
dense = R('dense')
runs = {n: R(n) for n in SEAM + ['moe-scratch', 'dense-full', 'dense-wide']}
print(f"dense model at 50M tokens: val {dense['final_val']:.4f} (2M held-out tokens)")

%%md
## 1 · The seam itself

The first number every conversion produces is its validation loss **before a single update**, on the same 2M held-out tokens the dense model was scored on. A function-preserving conversion should reproduce the dense loss to within bf16 rounding.

%%code
print(f"{'arm':<18}{'val at the seam':>16}{'Δ vs dense':>12}{'after 1 step':>14}{'after 10':>10}{'after 100':>11}{'after 400':>11}")
seam_rows = {}
for n in SEAM:
    s = runs[n]['seam']
    v = dict(zip(s['step'], s['val']))
    seam_rows[n] = v
    print(f"{n:<18}{v[0]:>16.4f}{v[0]-dense['final_val']:>+12.4f}{v.get(1, float('nan')):>14.4f}{v.get(10, float('nan')):>10.4f}"
          f"{v.get(100, float('nan')):>11.4f}{v.get(400, float('nan')):>11.4f}")

%%code
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={'width_ratios': [1.15, 1]})
ax = axes[0]
for i, n in enumerate(SEAM):
    s = runs[n]['seam']
    st = np.array(s['step']); v = np.array(s['val'])
    ax.plot(np.maximum(st, 0.5), v, 'o-', ms=3.5, color=viz.color(n, i), label=viz.label(n))
ax.axhline(dense['final_val'], color=viz.INK2, ls=':', lw=1)
ax.text(0.55, dense['final_val'], ' dense at 50M', va='bottom', fontsize=8, color=viz.INK2)
ax.set_xscale('log'); ax.set_xlabel('optimizer steps after the conversion (0 drawn at ½)'); ax.set_ylabel('validation loss')
ax.set_title('The seam, zoomed: the spike and how fast it heals')
ax.legend(ncol=2, fontsize=7.5)
ax = axes[1]
for i, n in enumerate(SEAM):
    v = runs[n]['seam']['val'][0] - dense['final_val']
    ax.barh(i, v, color=viz.color(n, i))
    ax.text(max(v, 0) + 0.04, i, f'{v:+.4f}' if abs(v) >= 5e-5 else '±0.0000  exact', va='center', ha='left', fontsize=8)
ax.set_yticks(range(len(SEAM)), [viz.label(n) for n in SEAM]); ax.invert_yaxis()
ax.axvline(0, color=viz.INK2, lw=0.8); ax.set_xlabel('loss jump at the conversion (before any update)')
ax.set_title('What each conversion forgets at step 0'); ax.grid(axis='y', visible=False)
fig.tight_layout(); viz.save(fig, '02_seam'); plt.show()

%%md
## 2 · Does it keep training? The whole token clock

The brief's test. The dense curve runs from 0 to 50M; every arm continues from there to 100M. The learning rate is warmup-stable-decay on one clock (flat 2e-3, linear decay over 85M–100M), and every continuation, the dense control included, re-warms over its first 1M tokens with a fresh optimizer, so the restart costs every arm the same. `dense-full` trains straight through with no restart, to show what the restart itself costs.

%%code
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, (lo, hi) in zip(axes, [(0, 100e6), (50e6, 100e6)]):
    e = dense['evals']
    ax.plot(e['tokens'], e['val'], color=viz.DENSE, lw=2.2, label='dense (0 → 50M)')
    for i, n in enumerate(SEAM + ['moe-scratch', 'dense-wide', 'dense-full']):
        r = runs[n]; e = r['evals']
        t = [r['t0']] + e['tokens'] if r['seam']['val'] else e['tokens']
        v = [r['seam']['val'][0]] + e['val'] if r['seam']['val'] else e['val']
        ls = '--' if n in ('moe-scratch', 'dense-wide', 'dense-full') else '-'
        ax.plot(t, v, ls, color=viz.color(n, i), label=viz.label(n), lw=1.5)
    ax.set_xlim(lo, hi); viz.mtok(ax)
    ax.set_xlabel('tokens on the clock'); ax.set_ylabel('validation loss')
    if lo:
        lo_v = min(min(runs[n]['evals']['val']) for n in runs) - 0.03
        ax.set_ylim(lo_v, lo_v + 0.75)
        ax.axvspan(85e6, 100e6, color=viz.GRID, alpha=0.6, zorder=0); ax.text(85.6e6, lo_v + 0.02, 'LR decay', fontsize=8, color=viz.MUTED)
axes[0].set_title('Dense for 50M tokens, then every conversion keeps going'); axes[1].set_title('After the seam, zoomed')
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.08))
fig.tight_layout(); viz.save(fig, '02_curves'); plt.show()

%%code
base = runs['dense-cont']['final_val']
print(f"{'arm':<18}{'val @100M':>10}{'Δ vs dense-cont':>17}{'train @100M':>13}{'tok/s':>10}{'peak GiB':>10}{'cost $':>8}")
final = {}
for n in SEAM + ['moe-scratch', 'dense-full', 'dense-wide']:
    r = runs[n]
    final[n] = r['final_val']
    print(f"{n:<18}{r['final_val']:>10.4f}{r['final_val']-base:>+17.4f}{r['final_train']:>13.4f}{r['tok_per_s']:>10,.0f}"
          f"{r['peak_mem_bytes']/GiB:>10.1f}{r['cost_usd']:>8.2f}")

%%md
## 3 · Is the gap real? A second dense seed

Every comparison above is one seed. To get a noise floor, the dense model was trained again from a different initialisation (`dense-s1`, same data order), and the control and the best conversion were repeated from it.

%%code
best = min((n for n in SEAM if n != 'dense-cont'), key=lambda n: final[n])
print('best conversion:', best)
sd = {k: R(k, cfg) for k, cfg in X.seed_runs(best).items()}
gap0 = final[best] - final['dense-cont']
gap1 = sd[f'{best}-s1']['final_val'] - sd['dense-cont-s1']['final_val']
print(f"seed 0: {best} {final[best]:.4f} vs dense-cont {final['dense-cont']:.4f}   gap {gap0:+.4f}")
print(f"seed 1: {best} {sd[f'{best}-s1']['final_val']:.4f} vs dense-cont {sd['dense-cont-s1']['final_val']:.4f}   gap {gap1:+.4f}")
print(f"seed spread of the dense control: {abs(final['dense-cont'] - sd['dense-cont-s1']['final_val']):.4f}")

%%md
## 4 · Loss per unit of compute

The lesson's claim (§5) is that an MoE buys quality with total parameters while paying compute for active ones. Plotting each run's loss against the **training FLOPs it actually spent** (6 × active parameters × tokens, dense phase included) puts the dense model, the 8× wide dense model and the MoEs on one axis.

%%code
fig, ax = plt.subplots(figsize=(8.5, 4.6))
fd = dense['counts']['flops_per_token']
for i, n in enumerate(['dense-cont', best, 'moe-scratch', 'dense-wide', 'up-slice', 'up-copy']):
    r = runs[n]; e = r['evals']; f = r['counts']['flops_per_token']
    pre = 0 if r['t0'] == 0 else r['t0'] * fd
    x = [pre + (t - r['t0']) * f for t in e['tokens']]
    ax.plot(x, e['val'], '-', color=viz.color(n, i), label=viz.label(n))
ax.set_xscale('log'); ax.set_xlabel('training FLOPs spent (dense phase included)'); ax.set_ylabel('validation loss')
ax.set_title('Same loss, how much compute?'); ax.legend(fontsize=8)
lo_v = min(final.values()) - 0.03; ax.set_ylim(lo_v, lo_v + 1.0)
viz.save(fig, '02_flops'); plt.show()

%%md
## 5 · Inside the arms: does the router learn, and do the clones separate?

Two things decide whether an upcycled MoE becomes more than a copy of the dense model.

* **The router must get a gradient.** With renormalised top-1, the one chosen weight is always exactly 1, so the language loss cannot reach the router at all (`tests/test_moe.py::test_top1_renormalised_router_gets_no_lm_gradient`). Only the tiny sequence-level balance loss moves it. Switch Transformer's un-normalised gate is the fix, at the price of an inexact seam.
* **Clones must become different.** Every clone of a slice starts identical (cosine 1.0). The lesson's warning (§15): *"the hard part is making the copies become different from each other."*

%%code
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ax = axes[0]
for i, n in enumerate(['up-copy', 'up-copy-switch', 'up-slice', 'up-drop']):
    c = runs[n]['curve']
    ax.plot(c['tokens'], viz.ema(c['rgnorm'], 0.95), color=viz.color(n, i), label=viz.label(n))
ax.set_yscale('log'); viz.mtok(ax); ax.set_title('Router gradient norm'); ax.set_xlabel('tokens'); ax.legend(fontsize=7.5)
ax = axes[1]
for i, n in enumerate(['up-copy', 'up-slice', 'up-drop', 'up-copy-switch']):
    e = runs[n]['evals']
    fs = [np.mean([v for v in f if v is not None]) if f else None for f in e['family_sim']]
    ax.plot(e['tokens'], fs, 'o-', ms=3, color=viz.color(n, i), label=viz.label(n))
ax.set_ylim(0, 1.02); viz.mtok(ax); ax.set_title('Clones of one slice: mean cosine similarity'); ax.set_xlabel('tokens'); ax.legend(fontsize=7.5)
ax = axes[2]
for i, n in enumerate(SEAM[1:] + ['moe-scratch']):
    c = runs[n]['curve']
    ax.plot(c['tokens'], viz.ema(c['maxvio'], 0.9), color=viz.color(n, i), label=viz.label(n))
viz.mtok(ax); ax.set_title('MaxVio (mean over layers)'); ax.set_xlabel('tokens'); ax.set_yscale('log'); ax.legend(fontsize=6.5, ncol=2)
fig.tight_layout(); viz.save(fig, '02_inside'); plt.show()

%%md
## 6 · How the slice clones take over: the selection bias, the router and the load

`up-slice` starts with every token choosing clone 0 of every slice (the tie-break), so 56 of its 64 experts receive no tokens at first. The bias balancer raises the bias of every idle expert by 0.001 per step until it wins selections. These are the loads per layer and expert at the start and at the end.

%%code
from s14.gif import read_loads, load_gif
rows = read_loads('up-slice')
fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
for ax, j, t in zip(axes, [0, min(30, len(rows) - 1), len(rows) - 1], ['first logged step', 'after ~300 steps', 'end']):
    tok, loss, L = rows[j]
    share = L / L.sum(1, keepdims=True) * L.shape[1]
    im = ax.imshow(np.log2(np.clip(share, 1 / 16, 16)), cmap='RdBu_r', vmin=-4, vmax=4, aspect='auto', interpolation='nearest')
    ax.set_title(f'up-slice · {t} ({tok/1e6:.1f}M) · dead {int((L == 0).sum())}'); ax.set_xlabel('expert (clone c of slice j = 8c + j)'); ax.set_ylabel('layer'); ax.grid(False)
fig.colorbar(im, ax=axes, label='log₂(load ÷ even share)', shrink=0.8)
viz.save(fig, '02_slice_loads'); plt.show()
print(load_gif(['up-slice', 'up-drop'], viz.fig_path('02_takeover.gif'), titles=['slice (exact start)', 'drop-upcycling r = 0.5']))

%%md
## 7 · From scratch against upcycled: the lesson's budget rule

Lesson §15: *"Upcycling saves compute only up to a point… Skywork's rule is to train from scratch once the mixture-of-experts budget reaches twice the cost of the standard model."* This repo sits exactly on that line: 50M dense tokens, then 50M MoE tokens at the same active compute, so the MoE phase costs as much as the whole dense phase. The same 64 × 128 MoE trained from scratch on all 100M tokens, and the dense model trained straight through, are the two references.

%%code
fig, ax = plt.subplots(figsize=(10, 4.4))
for n, lw, ls in [('dense-full', 2.2, '-'), ('moe-scratch', 2.2, '-'), ('dense-wide', 1.6, '--'), (best, 1.6, '-'), ('dense-cont', 1.4, ':')]:
    r = runs[n] if n in runs else R(n); e = r['evals']
    t = ([r['t0']] + e['tokens']) if r['seam']['val'] else e['tokens']
    v = ([r['seam']['val'][0]] + e['val']) if r['seam']['val'] else e['val']
    ax.plot(t, v, ls, lw=lw, color=viz.color(n), label=f'{viz.label(n)}: {r["final_val"]:.4f}')
viz.mtok(ax); ax.set_ylim(3.9, 4.9); ax.set_xlabel('tokens'); ax.set_ylabel('validation loss'); ax.legend(fontsize=8)
ax.set_title('Same data, same active compute: from scratch the MoE wins, upcycled at 2× it ties')
viz.save(fig, '02_scratch'); plt.show()
ms, dfull = runs['moe-scratch']['evals'], runs['dense-full']['evals']
gap = [a - b for a, b in zip(ms['val'], dfull['val'])]
last_behind = max((t for t, g in zip(ms['tokens'], gap) if g >= 0), default=None)
print(f"largest deficit of the MoE: {max(gap):+.4f}; it is behind the dense model until {last_behind/1e6:.1f}M tokens, ahead after")
print(f"at 100M: MoE scratch {runs['moe-scratch']['final_val']:.4f}  dense {runs['dense-full']['final_val']:.4f}  "
      f"({runs['moe-scratch']['final_val'] - runs['dense-full']['final_val']:+.4f})   dense 8× wide {runs['dense-wide']['final_val']:.4f}")

%%md
## 8 · Tune both sides: is the dense learning rate right for an upcycled MoE?

Every arm above re-warmed to the dense model's peak learning rate, 2e-3. The no-scale slice conversion, whose experts move the output 8× less per update, ended *better* than the exact one, which hints that the upcycled experts want a smaller step. Session 11's rule was that a comparison means nothing until both sides are tuned, so the dense control and two conversions were rerun at 1e-3 and 5e-4.

%%code
LR = X.lr_runs()
lr_res = {n: R(n, cfg) for n, cfg in LR.items()}
print(f"{'arm':<14}{'lr 2e-3':>10}{'lr 1e-3':>10}{'lr 5e-4':>10}{'best':>10}")
best_lr = {}
for n in ('dense-cont', 'up-slice', 'up-shared'):
    vals = [runs[n]['final_val'], lr_res[f'{n}-lr0.001']['final_val'], lr_res[f'{n}-lr0.0005']['final_val']]
    best_lr[n] = min(vals)
    print(f"{n:<14}" + ''.join(f'{v:>10.4f}' for v in vals) + f'{best_lr[n]:>10.4f}')
print(f"\ntuned against tuned: up-shared {best_lr['up-shared']:.4f} vs dense-cont {best_lr['dense-cont']:.4f} "
      f"({best_lr['up-shared'] - best_lr['dense-cont']:+.4f});  up-slice {best_lr['up-slice'] - best_lr['dense-cont']:+.4f}")

%%code
fig, ax = plt.subplots(figsize=(7.5, 4))
for n in ('dense-cont', 'up-slice', 'up-shared'):
    xs = [5e-4, 1e-3, 2e-3]
    ys = [lr_res[f'{n}-lr0.0005']['final_val'], lr_res[f'{n}-lr0.001']['final_val'], runs[n]['final_val']]
    ax.plot(xs, ys, 'o-', color=viz.color(n), label=viz.label(n))
ax.set_xscale('log'); ax.set_xlabel('peak learning rate of the continuation'); ax.set_ylabel('validation loss at 100M')
ax.set_title('Learning rate after the seam'); ax.legend(); viz.save(fig, '02_lr'); plt.show()
