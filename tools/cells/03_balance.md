%%md
# 03 · Balance: collapse, and the four ways to stop it

Known failure (Shazeer 2017, Switch): *a router left alone favours a few experts, and the rest stop learning.* This notebook trains the same 64 × 128, top-8 MoE **from scratch for 30M tokens, 17 ways**, and changes one thing at a time:

| group | runs | source |
|---|---|---|
| no balancing | `bal-none` (softmax), `bal-none-sigmoid` | Shazeer 2017 · Switch |
| Switch auxiliary loss | α = 0.1, **0.01** (Switch), 0.001 (Qwen3's config) | Switch |
| aux-loss-free bias | γ = 0.001 alone, + 1e-4 sequence loss (the DeepSeek-V3 recipe), γ = 0.01, with softmax scores | DeepSeek-V3 |
| balancing scope | Switch loss counted over **each sequence**, **groups of 4 sequences**, **the whole batch** | Qwen global-batch |
| capacity | capacity factor **1.0**, **1.25**, and dropless | GShard · Switch |
| router stability | z-loss 1e-3, router in **bf16**, router init at the usual scale (0.02) instead of Switch's ⅒ | Switch · ST-MoE |
| reference | the dense model on the same 30M tokens | Switch · GLaM |

Everything else (data order, learning rate, schedule over a 30M horizon) is shared.

%%setup

%%code
B = {n: c for n, c in X.balance_runs().items() if not n.endswith('-s1')}
SEEDS = {n: c for n, c in X.balance_runs().items() if n.endswith('-s1')}
runs = {n: R(n) for n in B}
dense30 = runs['bal-dense']['final_val']

def tail(r, key, frac=0.1):
    v = [x for x in r['curve'][key] if x is not None]
    return float(np.mean(v[-max(1, int(len(v) * frac)):]))

print(f"{'run':<18}{'val':>8}{'Δ vs bias-seq':>15}{'MaxVio':>9}{'dead':>6}{'router H':>10}{'z':>8}{'dropped':>9}{'tok/s':>10}")
ref = runs['bal-bias-seq']['final_val']
for n, r in runs.items():
    if n == 'bal-dense':
        continue
    print(f"{n:<18}{r['final_val']:>8.4f}{r['final_val']-ref:>+15.4f}{tail(r,'maxvio'):>9.2f}{tail(r,'dead'):>6.0f}"
          f"{tail(r,'entropy'):>10.2f}{tail(r,'z'):>8.1f}{tail(r,'dropped'):>9.1%}{r['tok_per_s']:>10,.0f}")
print(f"{'bal-dense':<18}{dense30:>8.4f}{dense30-ref:>+15.4f}   (dense model, same tokens, same active compute)")

%%md
## 1 · Collapse, and what each method does to it

MaxVio (DeepSeek-V3's measure): (busiest expert − average) ÷ average, so 0 is perfectly even and 7 means one expert takes 8× its share. A *dead* expert received no token in a 10-step window.

%%code
show = ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-aux-1e-3', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast']
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.1))
for i, n in enumerate(show):
    c = runs[n]['curve']
    axes[0].plot(c['tokens'], viz.ema(c['maxvio'], 0.9), color=viz.SLOTS[i], label=n)
    axes[1].plot(c['tokens'], viz.ema(c['dead'], 0.9), color=viz.SLOTS[i], label=n)
    e = runs[n]['evals']
    axes[2].plot(e['tokens'], e['val'], color=viz.SLOTS[i], label=n)
e = runs['bal-dense']['evals']; axes[2].plot(e['tokens'], e['val'], '--', color=viz.DENSE, label='dense')
axes[0].set_yscale('log'); axes[0].set_title('MaxVio, mean over 12 layers'); axes[1].set_title('dead experts (of 12 × 64 = 768)')
axes[2].set_title('validation loss'); lo = min(r['final_val'] for r in runs.values()) - 0.05; axes[2].set_ylim(lo, lo + 1.2)
for ax in axes:
    viz.mtok(ax); ax.set_xlabel('tokens')
axes[2].legend(fontsize=7.5)
fig.tight_layout(); viz.save(fig, '03_collapse'); plt.show()

%%code
from moelab.gif import load_gif, read_loads
print(load_gif(['bal-none', 'bal-aux', 'bal-bias-seq'], viz.fig_path('03_collapse.gif'),
               titles=['no balancing', 'Switch aux loss α = 0.01', 'bias γ = 0.001 + seq 1e-4']))
fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.3))
for ax, n in zip(axes, ['bal-none', 'bal-aux', 'bal-bias-seq']):
    tok, loss, L = read_loads(n)[-1]
    share = L / L.sum(1, keepdims=True) * L.shape[1]
    im = ax.imshow(np.log2(np.clip(share, 1 / 16, 16)), cmap='RdBu_r', vmin=-4, vmax=4, aspect='auto', interpolation='nearest')
    ax.set_title(f'{n}: last window · dead {int((L == 0).sum())}'); ax.set_xlabel('expert'); ax.set_ylabel('layer'); ax.grid(False)
fig.colorbar(im, ax=axes, label='log₂(load ÷ even share)', shrink=0.8)
viz.save(fig, '03_loads_end'); plt.show()

%%md
## 2 · The auxiliary loss pulls against the language loss

Switch Transformer: *a small α lets the load collapse, and a large α makes the model's perplexity worse.* The gradient of the balance loss flows into the same router weights as the language loss. Three values of α, and the bias method, which never touches the gradient, on one plot of loss against imbalance:

%%code
fig, ax = plt.subplots(figsize=(7.5, 4.6))
pts = [('bal-none', 'none'), ('bal-aux-1e-3', 'α = 0.001'), ('bal-aux', 'α = 0.01'), ('bal-aux-1e-1', 'α = 0.1'),
       ('bal-bias', 'bias γ=1e-3'), ('bal-bias-seq', 'bias + seq 1e-4'), ('bal-bias-fast', 'bias γ=1e-2'), ('bal-bias-softmax', 'bias, softmax')]
for i, (n, lab) in enumerate(pts):
    r = runs[n]; x, y = tail(r, 'maxvio'), r['final_val']
    ax.scatter(x, y, s=60, color=viz.SLOTS[i % 8], zorder=3)
    ax.annotate(lab, (x, y), xytext=(6, 4), textcoords='offset points', fontsize=8.5)
ax.set_xscale('log'); ax.set_xlabel('MaxVio over the last 10% of training (log)'); ax.set_ylabel('validation loss at 30M')
ax.set_title('Balance against quality'); viz.save(fig, '03_tradeoff'); plt.show()
for n in ('bal-aux-1e-3', 'bal-aux', 'bal-aux-1e-1'):
    r = runs[n]
    print(f"{n:<14} final aux term {tail(r,'aux'):.5f}   router grad norm {tail(r,'rgnorm'):.4f}")

%%md
## 3 · Scope: over how many tokens is "balanced" counted?

Global-batch balancing (Qwen, *Demons in the Detail*): balancing each small group forces every group to use every expert, which blocks experts from specializing. Same Switch loss (α = 0.01), counted over each sequence, over groups of 4 sequences (Qwen's micro-batch case), and over the whole batch of 32. If that is right, the narrow scopes should look *more* balanced inside each sequence and *less* specialised: each sequence spreads its tokens over more experts. The routing traces (the experts chosen for a fixed 16k-token probe batch) measure exactly that.

%%code
SC = A('scope')                                   # moelab/analysis.py: entropy of expert use inside each sequence
fig, ax = plt.subplots(figsize=(8, 4))
for i, (n, lab) in enumerate([('bal-aux-seq', 'each sequence'), ('bal-aux-g4', '4 sequences'), ('bal-aux', 'whole batch (32)')]):
    h = SC[n]
    ax.plot(range(1, 13), h, 'o-', color=viz.SLOTS[i], label=f'{lab}: val {runs[n]["final_val"]:.4f}')
ax.set_xlabel('layer'); ax.set_ylabel('expert-use entropy inside one sequence\n(1 = every expert equally)')
ax.set_title('Narrow scopes force every sequence to use every expert'); ax.legend()
viz.save(fig, '03_scope'); plt.show()

%%md
## 4 · Capacity: what dropping costs

Capacity factor (GShard, Switch): each expert gets N·k/E × factor slots, and a token that arrives late skips that expert through the residual. Capacity 1.0 and 1.25 against dropless, all with the Switch loss so the load is comparable.

%%code
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
for i, n in enumerate(['bal-aux', 'bal-cf125', 'bal-cf1']):
    c = runs[n]['curve']
    axes[0].plot(c['tokens'], viz.ema(c['dropped'], 0.9), color=viz.SLOTS[i], label=f"{n}: {tail(runs[n], 'dropped'):.1%} at the end")
    e = runs[n]['evals']; axes[1].plot(e['tokens'], e['val'], color=viz.SLOTS[i], label=f"{n}: {runs[n]['final_val']:.4f}")
axes[0].set_title('share of (token, expert) assignments dropped'); axes[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
axes[1].set_title('validation loss'); lo = runs['bal-aux']['final_val'] - 0.05; axes[1].set_ylim(lo, lo + 0.8)
for ax in axes:
    viz.mtok(ax); ax.legend(fontsize=8); ax.set_xlabel('tokens')
fig.tight_layout(); viz.save(fig, '03_capacity'); plt.show()

%%md
## 5 · Router stability: z-loss, bf16, and the size of the first step

Switch Transformer: it diverged with a bf16 router and was stabilised by casting only the router to fp32 and by initialising at one tenth of the usual scale. ST-MoE: the z-loss penalises large logits. At this scale and learning rate, none of these may be *needed*; what they change is measurable anyway: the size of the router logits (z = mean of logsumexp²) and the loss.

%%code
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
for i, n in enumerate(['bal-bias-seq', 'bal-zloss', 'bal-bf16-router', 'bal-init-big']):
    c = runs[n]['curve']
    axes[0].plot(c['tokens'], viz.ema(c['z'], 0.9), color=viz.SLOTS[i], label=n)
    axes[1].plot(c['tokens'], viz.ema(c['loss'], 0.97), color=viz.SLOTS[i], label=f"{n}: val {runs[n]['final_val']:.4f}")
axes[0].set_yscale('log'); axes[0].set_title('router z = mean (logsumexp of logits)²'); axes[1].set_title('training loss')
lo = runs['bal-bias-seq']['final_train'] - 0.1; axes[1].set_ylim(lo, lo + 1.5)
for ax in axes:
    viz.mtok(ax); ax.legend(fontsize=8); ax.set_xlabel('tokens')
fig.tight_layout(); viz.save(fig, '03_stability'); plt.show()

%%md
## 6 · How much of this is noise?

Every from-scratch MoE above is one seed. Three recipes were trained again from a second initialisation (same data order), to put a number on the run-to-run spread before reading anything into gaps of a few hundredths.

%%code
print(f"{'recipe':<16}{'seed 0':>9}{'seed 1':>9}{'spread':>9}")
spreads = []
for n in SEEDS:
    a, b = runs[n[:-3]]['final_val'], R(n)['final_val']
    spreads.append(abs(a - b))
    print(f"{n[:-3]:<16}{a:>9.4f}{b:>9.4f}{abs(a - b):>9.4f}")
print(f"mean seed spread: {np.mean(spreads):.4f}. Gaps between recipes smaller than about twice this are not evidence.")
vals = sorted((r['final_val'], n) for n, r in runs.items() if n != 'bal-dense')
print()
print('all 16 MoE recipes, best to worst:', ', '.join(f'{n} {v:.3f}' for v, n in vals))
print(f"dense on the same tokens: {runs['bal-dense']['final_val']:.4f}")
