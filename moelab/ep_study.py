"""Expert-parallel placement study (additive to ``analysis.ep_sim``, which is left untouched).

Everything here works on per-layer expert token counts ``load[E]`` (how many (token, expert) assignments each expert
received), so it is plain numpy and testable on CPU.  The model-facing entry point is ``run(name)``.

Placements of E experts on G virtual GPUs
    in-order      expert e lives on GPU floor(e*G/E)  (the usual default layout: contiguous blocks)
    greedy        EPLB-style: heaviest expert first, onto the lightest GPU that still has a free slot
    greedy+rep(m) the m hottest experts get one extra copy (E+m items), then the same greedy packing, a GPU
                  never holds two copies of one expert, slots per GPU = ceil((E+m)/G)

Replicated experts split their traffic evenly across their copies (the idealised dispatcher), so a GPU's load is the
expected number of token copies it receives:   load_g = sum_e count_e * [e on g] / copies_e.
The metric is max/mean GPU load per layer (1.0 = perfectly balanced).  A placement is *fitted* on counts from one
domain and *evaluated* on counts from another.
"""
from __future__ import annotations

import numpy as np

PLACEMENTS = ('inorder', 'greedy', 'rep_m_G', 'rep_m_2G')


def inorder_placement(E, G):
    """list (len G) of expert lists."""
    gpu = (np.arange(E) * G) // E
    return [np.nonzero(gpu == g)[0].tolist() for g in range(G)]


def greedy_placement(load, G, replicas=0, return_loads=False):
    """EPLB-style packing.  ``replicas`` = number of hottest experts that get a second copy.  Returns list of expert lists
    (and the running per-GPU loads when ``return_loads``)."""
    load = np.asarray(load, dtype=float)
    E = len(load)
    hot = set(np.argsort(-load, kind='stable')[:replicas].tolist())
    items = [(e, load[e] / (2 if e in hot else 1)) for e in range(E)] + [(e, load[e] / 2) for e in hot]
    items.sort(key=lambda t: -t[1])
    cap = -(-len(items) // G)
    gpus = [[] for _ in range(G)]
    gw = [{} for _ in range(G)]                      # per GPU: expert -> weight of that copy
    gl = np.zeros(G)                                 # running load per GPU == sum(gw[g].values())
    for e, w in items:
        ok = [g for g in range(G) if len(gpus[g]) < cap and e not in gpus[g]]
        if ok:
            j = min(ok, key=lambda g: gl[g])
            gpus[j].append(e); gw[j][e] = w
            gl[j] += w
            continue
        # stuck: only GPUs holding e have room.  Move some item f from a GPU j without e to a roomy GPU i without f.
        done = False
        for i in range(G):
            if len(gpus[i]) >= cap:
                continue
            for j in range(G):
                if j == i or e in gpus[j]:
                    continue
                for f in gpus[j]:
                    if f not in gpus[i]:
                        wf = gw[j].pop(f)
                        gpus[j].remove(f); gpus[i].append(f); gw[i][f] = wf
                        gpus[j].append(e); gw[j][e] = w
                        gl[j] += w - wf
                        gl[i] += wf
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if not done:
            raise RuntimeError(f'cannot place expert {e}')
    if return_loads:
        return gpus, gl
    return gpus


def validate_placement(gpus, E, G, replicated=False):
    """Raises AssertionError unless every expert is on >= 1 GPU, no GPU repeats an expert, and (unless replicated)
    every expert is on exactly one GPU."""
    assert len(gpus) == G
    seen = np.zeros(E, dtype=int)
    for g in gpus:
        assert len(set(g)) == len(g), 'duplicate expert on one GPU'
        for e in g:
            seen[e] += 1
    assert (seen >= 1).all(), 'unplaced expert'
    if not replicated:
        assert (seen == 1).all(), 'not a partition'
    return seen


def gpu_loads(gpus, count):
    """Expected token copies per GPU under an even split across replicas (sums to count.sum())."""
    count = np.asarray(count, dtype=float)
    copies = np.zeros(len(count))
    for g in gpus:
        for e in g:
            copies[e] += 1
    out = np.zeros(len(gpus))
    for j, g in enumerate(gpus):
        for e in g:
            out[j] += count[e] / copies[e]
    return out


def max_over_mean(loads):
    loads = np.asarray(loads, dtype=float)
    return float(loads.max() / max(loads.mean(), 1e-12))


def make_placement(kind, load, G):
    E = len(load)
    if kind == 'inorder':
        return inorder_placement(E, G)
    if kind == 'greedy':
        return greedy_placement(load, G)
    if kind == 'rep_m_G':
        return greedy_placement(load, G, replicas=G)
    if kind == 'rep_m_2G':
        return greedy_placement(load, G, replicas=2 * G)
    raise ValueError(kind)


def evaluate_layers(fit_counts, eval_counts, G, kind):
    """fit_counts, eval_counts: [L, E].  max/mean per layer of the placement fitted on fit_counts, measured on eval_counts."""
    fit_counts, eval_counts = np.asarray(fit_counts), np.asarray(eval_counts)
    return [max_over_mean(gpu_loads(make_placement(kind, fit_counts[l], G), eval_counts[l])) for l in range(len(fit_counts))]


def domain_counts(idx, labels, parity, E, n_dom):
    """idx [L, N, k] chosen experts; labels [N] domain id (-1 = unlabelled); parity [N] 0/1 split flag.
    Returns counts[d, p, L, E] (d = domain, p = parity) and the same for all labelled-or-not tokens as counts_all[p, L, E]."""
    L = idx.shape[0]
    cd = np.zeros((n_dom, 2, L, E), dtype=np.int64)
    ca = np.zeros((2, L, E), dtype=np.int64)
    for l in range(L):
        for p in (0, 1):
            sel = parity == p
            ca[p, l] = np.bincount(idx[l][sel].reshape(-1), minlength=E)
            for d in range(n_dom):
                s = sel & (labels == d)
                if s.any():
                    cd[d, p, l] = np.bincount(idx[l][s].reshape(-1), minlength=E)
    return cd, ca


def doc_parity(xs, eot=50256):
    """0/1 flag per token so that every document (a run ending in <eot>, counted over the flattened stream) falls
    wholly into one half."""
    flat = np.asarray(xs).reshape(-1)
    is_eot = (flat == eot).astype(np.int64)
    doc = np.cumsum(is_eot) - is_eot                         # the <eot> token belongs to the document it ends
    return (doc % 2).astype(int)


def study_from_counts(cd, ca, topics, Gs=(8, 16), min_tokens=20000, k=8):
    """Full result dict from domain counts.  Domain with fewer than min_tokens assignments/layer are skipped."""
    n_dom = cd.shape[0]
    L = cd.shape[2]
    tokens = (cd.sum(axis=3)[:, :, 0] / k).round().astype(int)          # tokens per domain, per parity half, layer 0
    # tokens[d, p] = tokens of domain d in half p
    ok = [d for d in range(n_dom) if cd[d, 0, 0].sum() / k >= min_tokens and cd[d, 1, 0].sum() / k >= min_tokens]
    out = {'topics': [topics[d] for d in ok], 'Gs': list(Gs), 'placements': list(PLACEMENTS), 'layers': L,
           'tokens_parity0': [int(tokens[d, 0]) for d in ok], 'tokens_parity1': [int(tokens[d, 1]) for d in ok], 'result': {}}
    for G in Gs:
        r = {}
        for kind in PLACEMENTS:
            # same-domain: fit on parity-0 half of domain d, evaluate on its parity-1 half
            same = [evaluate_layers(cd[d, 0], cd[d, 1], G, kind) for d in ok]
            # cross-domain: fit on all of domain a (parity 0), evaluate on domain b (parity 1)
            cross = [[evaluate_layers(cd[a, 0], cd[b, 1], G, kind) for b in ok] for a in ok]
            unl = [evaluate_layers(ca[0], cd[b, 1], G, kind) for b in ok]      # fitted on everything, evaluated on domain b
            r[kind] = {'same_domain_layers': same, 'cross_layers': cross, 'fit_all_layers': unl,
                       'same_mean': [float(np.mean(x)) for x in same],
                       'cross_mean': [[float(np.mean(x)) for x in row] for row in cross],
                       'fit_all_mean': [float(np.mean(x)) for x in unl]}
            offd = [r[kind]['cross_mean'][a][b] for a in range(len(ok)) for b in range(len(ok)) if a != b]
            r[kind]['summary'] = {'same_mean': float(np.mean(r[kind]['same_mean'])),
                                  'cross_mean': float(np.mean(offd)) if offd else None,
                                  'fit_all_mean': float(np.mean(r[kind]['fit_all_mean'])),
                                  'same_worst_layer': float(np.max(same)) if same else None}
        out['result'][str(G)] = r
    return out


# ------------------------------------------------------------------ model-facing (Modal / GPU)
def run(name, n_seq=1024):
    """Capture the model's routing on held-out text, label documents by topic, run the placement study."""
    import torch

    from . import analysis
    from .train import device, load_ckpt
    dev = device()
    model, c = load_ckpt(name, dev)
    moes = model.moes()
    E, k = moes[0].c.n_experts, moes[0].c.top_k
    x, _ = analysis._held_out(n_seq, c['seq'])
    xs = x.numpy()
    with torch.no_grad():
        idx, _ = analysis.capture(model, xs, dev)
    topic, topic_names = analysis.doc_topics(xs)
    T = c['seq']
    labels = topic.reshape(-1).astype(int)
    parity = doc_parity(xs)                                  # split by document, not by window
    cd, ca = domain_counts(idx.astype(np.int64), labels, parity, E, len(topic_names))
    out = study_from_counts(cd, ca, topic_names, k=k)
    out.update({'name': name, 'E': E, 'k': k, 'n_tokens': int(len(xs) * T),
                'labelled_share': float((labels >= 0).mean()), 'split': 'by document'})
    return out
