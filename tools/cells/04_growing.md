%%md
# 04 · Growing: from 16 experts to 64, and the clone families

Notebook 02 converted the dense model straight into 64 experts. Staged upcycling grows in **stages**: dense → a few experts → many experts. This notebook does that at small scale and asks the questions the literature raises about the second step.

```
token clock   0 ──────── 50M ──────────── 75M ──────────── 100M
              dense       │ stage A: 16 × 128, top-8   │ grown: 64 × 128, top-8   (9 ways)
                          │ (slice upcycling, exact)   │ or stage A continued (control)
```

At 75M every one of the 16 experts is cloned 4 times, so expert *f* becomes the **family** {4f, 4f+1, 4f+2, 4f+3}. The grown model has the same shape as notebook 02's `up-slice` and `up-drop`, so the end point can also be compared with converting directly.

| run | clones start as | selection for the first 5M tokens | balancing |
|---|---|---|---|
| `grow-clone` | exact copies | hard top-k | bias |
| `grow-clone-prob` | exact copies | **probabilistic** (sample 8 from softmax of the logits) | bias |
| `grow-drop` | copies, clones 1–3 with half their neurons redrawn | hard | bias |
| `grow-drop-prob` | the same | probabilistic | bias |
| `grow-noise` | exact copies, router rows of the clones perturbed (Amazon's expert upcycling) | hard | bias |
| `grow-clone-nobal` | exact copies | hard | **none** |
| `grow-clone-prob-nobal` | exact copies | probabilistic | **none** |
| `grow-clone-k32` | exact copies, **top-k 8 → 32** (Microsoft's "double top-k") | hard | bias |
| `stageA-cont` | no growth: 16 experts continue | — | bias |

**A prediction before running.** With identical clones, a token's top-8 no longer means "8 different experts". The 4 clones of its favourite family all score the same, so top-8 picks **the 4 clones of each of its 2 best families**. A token that used 8 different slices of knowledge before the growth now uses 2, and the families that were nobody's top-2 receive no tokens at all. Only top-32 (= 8 × 4) keeps every token's old choice intact. That is why the seam of every k = 8 growth jumps, and the known failure mode of *collapse along clone families* (Orthogonal Growth) is the question of whether the families ever spread out again.

%%setup

%%code
G = X.growth_runs()
runs = {n: R(n) for n in G}
direct = {n: R(n) for n in ('up-slice', 'up-drop')}
sa = runs['stageA']
print(f"stage A (16 experts) at 75M: val {sa['final_val']:.4f}")
print(f"{'run':<24}{'seam':>9}{'Δ seam':>9}{'val @100M':>11}{'Δ vs stageA-cont':>18}{'dead @end':>11}{'tok/s':>10}")
ref = runs['stageA-cont']['final_val']
for n, r in runs.items():
    if n == 'stageA':
        continue
    s0 = r['seam']['val'][0] if r['seam']['val'] else float('nan')
    print(f"{n:<24}{s0:>9.4f}{s0 - sa['final_val']:>+9.4f}{r['final_val']:>11.4f}{r['final_val'] - ref:>+18.4f}"
          f"{np.mean(r['curve']['dead'][-20:]):>11.1f}{r['tok_per_s']:>10,.0f}")
for n, r in direct.items():
    print(f"{n + ' (direct, nb 02)':<24}{'':>9}{'':>9}{r['final_val']:>11.4f}{r['final_val'] - ref:>+18.4f}")

%%md
## 1 · The growth seam

%%code
fig, ax = plt.subplots(figsize=(9, 4.4))
for i, n in enumerate([k for k in G if k not in ('stageA',)]):
    s = runs[n]['seam']
    ax.plot(np.maximum(np.array(s['step']), 0.5), s['val'], 'o-', ms=3, color=viz.color(n, i), label=n)
ax.axhline(sa['final_val'], ls=':', color=viz.INK2, lw=1); ax.text(0.55, sa['final_val'], ' stage A at 75M', va='bottom', fontsize=8)
ax.set_xscale('log'); ax.set_xlabel('steps after growth (0 drawn at ½)'); ax.set_ylabel('validation loss'); ax.legend(fontsize=7.5, ncol=2)
ax.set_title('Growing 16 → 64 experts: the jump and the recovery'); viz.save(fig, '04_seam'); plt.show()

%%md
## 2 · Do the families spread out? Distinct families per token, and dead clones per family

From the routing traces: for every token of the fixed probe batch, how many **different families** its 8 experts come from (8 = as diverse as stage A; 2 = the identical-clone prediction above), and how many clones of each family receive no token at all.

%%code
FAM = A('families')                 # moelab/analysis.py: distinct families among each token's experts, per snapshot

fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
GROW = [k for k in G if k.startswith('grow')]
for i, n in enumerate(GROW):
    t, f = FAM[n]['tokens'], FAM[n]['families_per_token']
    axes[0].plot(t, f, 'o-', ms=3, color=viz.color(n, i), label=n)
    c = runs[n]['curve']
    axes[1].plot(c['tokens'], viz.ema(c['dead'], 0.8), color=viz.color(n, i), label=n)
axes[0].axhline(8, ls=':', color=viz.INK2); axes[0].set_ylabel('distinct families among a token\'s 8 experts')
axes[0].set_title('Does a token use 8 kinds of expert again?'); axes[1].set_title('dead experts (of 768)')
axes[0].axvspan(75e6, 80e6, color=viz.GRID, zorder=0); axes[1].axvspan(75e6, 80e6, color=viz.GRID, zorder=0)
for ax in axes:
    viz.mtok(ax); ax.set_xlabel('tokens')
axes[0].legend(fontsize=7.5); fig.tight_layout(); viz.save(fig, '04_families'); plt.show()
print('grey band: the probabilistic-selection window of the *-prob runs')

%%code
from moelab.gif import read_loads
fig, axes = plt.subplots(2, 4, figsize=(16, 6), sharey=True)
for ax, n in zip(axes.flat, GROW):
    rows = read_loads(n)
    L = sum(r[2] for r in rows[-20:])             # the last 200 steps
    share = (L / L.sum(1, keepdims=True) * L.shape[1]).mean(0)
    cols = viz.family_colors([e // 4 for e in range(64)])
    ax.bar(range(64), share, color=cols, width=0.9)
    ax.axhline(1, color=viz.INK2, lw=0.7, ls=':')
    ax.set_title(f"{n}\ndead in the last 200 steps: {int((L == 0).sum())}", fontsize=9); ax.set_xticks([])
axes[0, 0].set_ylabel('load ÷ even share'); axes[1, 0].set_ylabel('load ÷ even share')
fig.suptitle('Load per expert at the end, mean over layers. Colours = families; shades = clones', y=1.0)
fig.tight_layout(); viz.save(fig, '04_family_loads'); plt.show()

%%md
## 3 · How fast do clones become different?

Mean cosine similarity between clones of the same family (all four start at 1.0, or at about 0.5 for the drop-upcycled ones).

%%code
fig, ax = plt.subplots(figsize=(8.5, 4))
for i, n in enumerate(GROW):
    e = runs[n]['evals']
    fs = [np.mean([v for v in f if v is not None]) for f in e['family_sim']]
    ax.plot(e['tokens'], fs, 'o-', ms=3, color=viz.color(n, i), label=n)
viz.mtok(ax); ax.set_ylim(0, 1.02); ax.set_xlabel('tokens'); ax.set_ylabel('mean cosine within a family')
ax.set_title('Clones drifting apart'); ax.legend(fontsize=7.5); viz.save(fig, '04_divergence'); plt.show()

%%md
## 4 · Was growing worth it?

%%code
fig, ax = plt.subplots(figsize=(10, 4.6))
for i, n in enumerate(['stageA-cont'] + GROW):
    e = runs[n]['evals']
    ax.plot([runs[n]['t0']] + e['tokens'], [runs[n]['seam']['val'][0]] + e['val'], color=viz.color(n, i), label=f"{n}: {runs[n]['final_val']:.4f}",
            lw=2.4 if n == 'stageA-cont' else 1.4)
e = sa['evals']; ax.plot(e['tokens'], e['val'], color='#2a78d6', lw=2.4)
for n, r in direct.items():
    e = r['evals']; ax.plot(e['tokens'], e['val'], '--', color=viz.color(n), label=f'{n} (direct 64): {r["final_val"]:.4f}')
viz.mtok(ax); ax.set_xlim(50e6, 100e6); lo = min(r['final_val'] for r in runs.values()) - 0.03; ax.set_ylim(lo, lo + 0.6)
ax.set_xlabel('tokens'); ax.set_ylabel('validation loss'); ax.legend(fontsize=7.5, ncol=2); ax.set_title('Stage A, then grown nine ways, against converting straight to 64')
viz.save(fig, '04_curves'); plt.show()
