"""Figures and SUMMARY.md for the public-model study, computed only from results/public/<name>/<name>_study.json.

    python tools/public_report.py olmoe
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from moelab import hf_moe  # noqa: E402


NOT_RUN = {'qwen4': 'Not run: B (specialisation), E, F; pruning at 12.5% and 50%; the bf16 checkpoint (not tried; the run used a 141 GB H200 and the FP8 checkpoint); '
                    'a second calibration set; anything on Qwen3-style or other models. Issue #30 stays open.'}


def verdicts(r):
    """Rule-based verdict strings; every threshold is stated in the text it returns."""
    ep = r['C_ep']
    ratio = ep['inorder']['mean'] / ep['greedy']['mean']
    v = {}
    excess = (ep['inorder']['mean'] - 1) / max(ep['greedy']['mean'] - 1, 1e-9)
    v['C'] = (f"mechanism metric, rule 'changes >= 2x': max/mean GPU load, mean over layers, in-order {ep['inorder']['mean']:.3f} -> "
              f"greedy {ep['greedy']['mean']:.3f} (ratio {ratio:.2f}x); the imbalance excess (max/mean - 1) shrinks {excess:.2f}x, "
              + ('which passes' if excess >= 2 else 'which does not pass') + ' the 2x rule on the excess.')
    D = r['D_prune']
    lines, raw = [], []
    for f in D['fracs']:
        row = D['results'][str(f)]
        rnd = [row[k]['delta_nll'] for k in row if k.startswith('random')]
        spread = max(rnd) - min(rnd)
        for crit in ('reap', 'frequency'):
            d = row[crit]['delta_nll']
            kind, m = 'inconclusive', None
            if d < min(rnd) - spread:
                kind, m = 'wins', (min(rnd) - d) / max(spread, 1e-12)
                w = (f'better than random (below the lowest random seed by {m:.1f}x the random spread; ' +
                     ('narrow win, under 3x' if m < 3 else 'clear win, 3x or more') + ')')
            elif d > max(rnd) + spread:
                kind, m = 'loses', (d - max(rnd)) / max(spread, 1e-12)
                w = f'worse than random (above the highest random seed by {m:.1f}x the random spread)'
            else:
                w = 'inconclusive (within the random spread)'
            lines.append((f, crit, d, min(rnd), max(rnd), w))
            raw.append(dict(frac=f, crit=crit, delta=d, random_min=min(rnd), random_max=max(rnd), spread=spread, kind=kind, margin=m))
    v['D'] = lines
    v['D_raw'] = raw
    return v


def removal_stats(r, frac):
    """What each pruning rule removes at one share: routing mass (calibration and held-out counts), the share of removed experts
    that are near-dead (< 10% of the layer mean) on the held-out counts, and the overlap of the two removal sets."""
    cc = np.array(r['calibration_counts'], dtype=float)
    ho = np.array(r['A_router']['counts'], dtype=float)
    k = r['top_k']
    rm = {'frequency': ~hf_moe.keep_mask(cc, frac, min_keep=k), 'reap': ~hf_moe.keep_mask(np.array(r['reap_calibration']['score']), frac, min_keep=k)}
    near = ho < 0.1 * ho.mean(1, keepdims=True)
    out = {}
    for c, m in rm.items():
        cal, hel = (cc * m).sum(1) / cc.sum(1), (ho * m).sum(1) / ho.sum(1)
        nd = (m & near).sum(1) / m.sum(1)
        out[c] = {'mass_cal_mean': float(cal.mean()), 'mass_cal_max': float(cal.max()), 'mass_held_mean': float(hel.mean()),
                  'mass_held_max': float(hel.max()), 'mass_held_worst_layer': int(hel.argmax()),
                  'near_dead_share': float((m & near).sum() / m.sum()), 'near_dead_min': float(nd.min()), 'near_dead_max': float(nd.max())}
    ov = (rm['frequency'] & rm['reap']).sum(1) / rm['frequency'].sum(1)
    out['overlap_mean'] = float(ov.mean())
    out['overlap_min'], out['overlap_max'] = float(ov.min()), float(ov.max())
    return out


def figures(r, name, out):
    L = r['layers']
    x = np.arange(L)
    a = r['A_router']
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
    ax[0].plot(x, a['maxvio'], 'o-'); ax[0].set_title('MaxVio per layer')
    ax[1].plot(x, a['near_dead'], 'o-', label='<10% of mean'); ax[1].plot(x, a['dead'], 's-', label='zero'); ax[1].legend()
    ax[1].set_title('under-used experts per layer')
    ax[2].plot(x, np.array(a['entropy']) / np.log(r['experts']), 'o-'); ax[2].set_title('router entropy / ln E')
    ax[3].plot(x, a['first_choice_repeat'], 'o-', label='measured'); ax[3].plot(x, a['first_choice_repeat_chance'], 's--', label='chance')
    ax[3].legend(); ax[3].set_title('first-choice repeat, consecutive tokens')
    for t in ax:
        t.set_xlabel('layer')
    fig.suptitle(f"{r['model']} router statistics, {r['sample']['evaluation_tokens']:,} held-out tokens ({r['gpu']})", fontsize=9)
    fig.tight_layout(); fig.savefig(out / f'public_{name}_router_stats.png', dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    for kind, st in (('inorder', 'o-'), ('greedy', 's-'), ('greedy_oracle', '^:')):
        ax.plot(x, r['C_ep'][kind]['layers'], st, label=kind)
    ax.axhline(1, color='gray', lw=.5); ax.set_xlabel('layer'); ax.set_ylabel('max / mean GPU load'); ax.legend()
    ax.set_title(f"EP simulation, {r['C_ep']['G']} virtual GPUs, {name}")
    fig.tight_layout(); fig.savefig(out / f'public_{name}_ep8.png', dpi=130); plt.close(fig)

    D = r['D_prune']
    fr = D['fracs']
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    for crit in ('reap', 'frequency'):
        ax.plot(fr, [D['results'][str(f)][crit]['delta_nll'] for f in fr], 'o-', label=crit)
    rnd = np.array([[v['delta_nll'] for k, v in D['results'][str(f)].items() if k.startswith('random')] for f in fr])
    ax.plot(fr, rnd.mean(1), 's--', color='gray', label='random (mean of seeds)')
    ax.fill_between(fr, rnd.min(1), rnd.max(1), color='gray', alpha=.2)
    if len(fr) == 1:                                   # a single removal share: show the random-seed range as an error bar
        ax.errorbar(fr, rnd.mean(1), yerr=[rnd.mean(1) - rnd.min(1), rnd.max(1) - rnd.mean(1)], color='gray', capsize=4)
    ax.set_xlabel('share of experts removed per layer'); ax.set_ylabel('Δ NLL (nats/token)'); ax.legend()
    ax.set_title(f'Expert pruning, {name}: held-out loss increase')
    fig.tight_layout(); fig.savefig(out / f'public_{name}_prune.png', dpi=130); plt.close(fig)


def summary(r, name):
    a, s = r['A_router'], r['sample']
    ep, D, v = r['C_ep'], r['D_prune'], verdicts(r)
    m = lambda k: float(np.mean(a[k]))  # noqa: E731
    o = [f"# {r['model']}: inference-only study\n"] + [f"> {n.replace('(the bf16 model does not fit one 80 GB card)', '(the bf16 weights were not tried: this run used a 141 GB H200)')}\n" for n in r.get('notes', [])] + [
         f"Measured on one {r['gpu']} ({r['dtype']}, transformers {r['transformers']}, torch {r['torch']}), model revision `{r['revision']}` (read from the snapshot folder name of the Hugging Face cache the weights were loaded from, not from the Hub API). "
         f"{r['layers']} MoE layers, {r['experts']} experts, top-{r['top_k']}.\n",
         '## Sample\n',
         f"{s['dataset']} / `{s['config']}`, split `{s['split']}`, {s['order']}; {s['documents_read']} documents read, tokenised with the model's "
         f"tokenizer, joined by EOS id {s['eos_id']} and cut into sequences of {s['seq_len']} tokens (documents can span sequences; the gap between calibration and held-out sets is {s.get('gap_sequences', 'n/a')} sequences, so with 0 a document can span the boundary). "
         f"First {s['calibration_sequences']} sequences ({s['calibration_tokens']:,} tokens) are the calibration set (EP placements, "
         f"pruning scores); the next {s['evaluation_sequences']} ({s['evaluation_tokens']:,} tokens) are the held-out set for every number below. "
         f"Sample fingerprint (sha256 of the int32 id array): `{s['sample_fingerprint_sha256']}`.\n",
         f"Baseline held-out loss {r['base']['nll']:.4f} nats/token (perplexity {r['base']['ppl']:.3f}) over {r['base']['predicted_tokens']:,} predicted tokens of the full held-out set.\n",
         '## A. Router statistics (held-out sample)\n',
         'Definitions:\n```\n' + hf_moe.__doc__.split('Definitions used by the summaries')[1].split('\n', 1)[1].strip('\n') + '\n```\n',
         '| layer | MaxVio | dead | near-dead | entropy/ln E | first-choice repeat | chance |', '|---|---|---|---|---|---|---|']
    for l in range(r['layers']):
        o.append(f"| {l} | {a['maxvio'][l]:.3f} | {a['dead'][l]} | {a['near_dead'][l]} | {a['entropy'][l] / np.log(r['experts']):.3f} | "
                 f"{a['first_choice_repeat'][l]:.4f} | {a['first_choice_repeat_chance'][l]:.4f} |")
    o += [f"\nMean over layers: MaxVio {m('maxvio'):.3f}, dead {m('dead'):.2f}, near-dead {m('near_dead'):.2f}, entropy/ln E "
          f"{m('entropy') / np.log(r['experts']):.3f}, first-choice repeat {m('first_choice_repeat'):.4f} against chance {m('first_choice_repeat_chance'):.4f}.\n",
          f"![router statistics](../../../figures/public_{name}_router_stats.png)\n",
          f"## C. Expert-parallel simulation, {ep['G']} virtual GPUs\n",
          'Max/mean GPU load per layer (1.0 = perfect), placements fitted on the calibration counts and measured on the held-out counts; '
          '`greedy_oracle` fits on the held-out counts themselves. Placements (`inorder`, `greedy`, `rep_m_G`, `rep_m_2G`) are defined in '
          '`moelab/ep_study.py` (`make_placement`, `inorder_placement`, `greedy_placement`).\n',
          '| placement | mean over layers | worst layer |', '|---|---|---|']
    o += [f"| {k} | {ep[k]['mean']:.3f} | {ep[k]['worst']:.3f} |" for k in ep if k != 'G']
    o += [f"\nVerdict C: {v['C']}\n", f"![EP simulation](../../../figures/public_{name}_ep8.png)\n",
          '## D. Expert pruning (perplexity on the held-out sample)\n',
          'Experts are deleted per layer (router row removed, softmax over the remaining experts, top-k kept). REAP-style score = mean over '
          'calibration tokens routed to the expert of gate weight x L2 norm of the expert output; frequency = calibration assignment count; '
          f"random = {len(D['seeds_random'])} seeds (numpy default_rng, seeds {', '.join(str(1000 + x) for x in D['seeds_random'])}). Δ NLL is in nats/token against the unpruned model ({D['base_nll']:.4f})"
          + (f", on the first {D['eval_sequences']} held-out sequences ({D['eval_tokens']:,} tokens; the baseline for Δ is the unpruned model on that same subset; all ppl columns here are pruned-model perplexity on the subset, unlike the full-set baseline above)." if 'eval_sequences' in D else '.') + '\n',
          '| removed | kept/layer | REAP Δ | frequency Δ | random Δ (seeds) | REAP ppl (pruned) | frequency ppl (pruned) |', '|---|---|---|---|---|---|---|']
    for f in D['fracs']:
        row = D['results'][str(f)]
        rnd = [row[k]['delta_nll'] for k in row if k.startswith('random')]
        o.append(f"| {f:.1%} | {row['reap']['experts_kept_per_layer']} | {row['reap']['delta_nll']:.4f} | {row['frequency']['delta_nll']:.4f} | "
                 f"{np.mean(rnd):.4f} ({', '.join(f'{x:.4f}' for x in rnd)}) | {row['reap']['ppl']:.3f} | {row['frequency']['ppl']:.3f} |")
    o += ['\nVerdict rule: a score beats random only if its Δ is below the lowest random seed by more than the random seeds\' own spread '
          '(max - min); worse is the mirror; anything else is inconclusive. The issue\'s 0.09 / two-seed rule is for training noise and does '
          'not apply to a deterministic evaluation of one released checkpoint; the random seeds measure selection noise only, and calibration-set '
          'noise is NOT measured (one calibration set).\n']
    o += [f"- {f:.1%}, {c}: Δ {d:.4f} (random {lo:.4f} to {hi:.4f}): {w}" for f, c, d, lo, hi, w in v['D']]
    o += ['\n### What each rule removes (recomputed from `calibration_counts`, `A_router.counts` and `reap_calibration.score`)\n',
          'Routing mass = share of a layer\'s expert assignments that go to the removed experts, averaged over layers (max = worst layer); '
          'near-dead = under 10% of the layer mean on the held-out counts. The REAP-style score is a per-token mean, so it ignores how often '
          'an expert is used; the frequency score is the count itself. This is a confound for any statement about why the two orderings differ.\n',
          '| removed | rule | mass, calibration counts (mean / max layer) | mass, held-out counts (mean / max layer) | removed experts near-dead on held-out | '
          'overlap of the two removal sets (mean over layers, range) |', '|---|---|---|---|---|---|']
    for f in D['fracs']:
        st = removal_stats(r, f)
        for c in ('frequency', 'reap'):
            x = st[c]
            o.append(f"| {f:.1%} | {c} | {x['mass_cal_mean']:.2%} / {x['mass_cal_max']:.2%} | {x['mass_held_mean']:.2%} / {x['mass_held_max']:.2%} "
                     f"(layer {x['mass_held_worst_layer']}) | {x['near_dead_share']:.1%} (layers {x['near_dead_min']:.0%} to {x['near_dead_max']:.0%}) | "
                     f"{st['overlap_mean']:.1%} ({st['overlap_min']:.0%} to {st['overlap_max']:.0%}) |")
    o += [f"\n![pruning](../../../figures/public_{name}_prune.png)\n",
          '## Timing\n', '```', json.dumps(r['timing_s'], indent=1), '```\n',
          r.get('not_run', NOT_RUN.get(name, 'Not run: B (specialisation), E, F, and the other three models of issue #30; issue #30 stays open.')) + '\n']
    return '\n'.join(o)


def main(name):
    d = ROOT / 'results' / 'public' / name
    r = json.loads((d / f'{name}_study.json').read_text())
    figures(r, name, ROOT / 'figures')
    (d / 'SUMMARY.md').write_text(summary(r, name))


if __name__ == '__main__':
    main(sys.argv[1])
