"""Inference-only study of a public MoE on one GPU (issue #30).  Weights are cached on their own volume.

    MODAL_PROFILE=<profile> modal run tools/modal_public.py --smoke          # 16 sequences, measures speed
    MODAL_PROFILE=<profile> modal run tools/modal_public.py                  # the full study, writes results/public/olmoe/

Uses `modal run` only (nothing is deployed).  No Hugging Face token is needed or passed: the model and the text sample are
public.  Analyses: A router statistics, C expert-parallel simulation at 8 virtual GPUs, D expert pruning (REAP-style score vs
frequency vs random).  The text is a fixed prefix of the FineWeb-Edu `sample-10BT` stream, tokenised with the model's own
tokenizer (documents joined by the EOS id and cut into sequences of SEQ tokens); the first CALIB_SEQ sequences fit the
placements and the pruning scores, the next EVAL_SEQ sequences are the held-out sample every number is measured on.  An
optional `--gap-seq N` skips N sequences between the two slices (default 0: the slices are adjacent, as in the committed
OLMoE results).  Each stage is written to the volume as soon as it finishes (`/cache/results/<tag>.json`, fetch with
`modal volume get`), so a timeout loses only the stage that was running.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
GPU = os.environ.get('MOELAB_GPU', 'A100-80GB')
MODEL = os.environ.get('MOELAB_HF_MODEL', 'allenai/OLMoE-1B-7B-0924')
SEQ, CALIB_SEQ, EVAL_SEQ = 2048, 64, 512            # 131,072 calibration tokens, 1,048,576 evaluation tokens
FRACS = (0.125, 0.25, 0.5)
RANDOM_SEEDS = (0, 1, 2)
DATASET, DATASET_CONFIG = 'HuggingFaceFW/fineweb-edu', 'sample-10BT'

image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.8.0', 'transformers==5.27.0', 'datasets', 'numpy', 'accelerate')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces', 'docs',
                                                     'figures', 'papers', 'notebooks', 'references', '**/__pycache__']))
app = modal.App('moe-lab-public', image=image)
cache = modal.Volume.from_name('moe-lab-hf-cache', create_if_missing=False)


def build_sample(tok, n_seq_total, seq):
    """Fixed prefix of the stream -> int32 array [n_seq_total, seq] and a description of exactly what was taken."""
    import numpy as np
    from datasets import load_dataset
    ds = load_dataset(DATASET, DATASET_CONFIG, split='train', streaming=True)
    eos = tok.eos_token_id
    need = n_seq_total * seq
    buf, docs = [], 0
    for row in ds:
        buf.extend(tok(row['text'], add_special_tokens=False)['input_ids'] + [eos])
        docs += 1
        if len(buf) >= need:
            break
    arr = np.array(buf[:need], dtype=np.int32).reshape(n_seq_total, seq)
    return arr, {'dataset': DATASET, 'config': DATASET_CONFIG, 'split': 'train', 'order': 'stream order from the first document',
                 'documents_read': docs, 'eos_id': int(eos), 'seq_len': seq, 'sequences': int(n_seq_total),
                 'sample_fingerprint_sha256': hashlib.sha256(arr.tobytes()).hexdigest()}


@app.function(gpu=GPU, timeout=3600, volumes={'/cache': cache},
              env={'HF_HOME': '/cache/hf', 'PYTHONPATH': '/root/repo', 'HF_HUB_DISABLE_TELEMETRY': '1'})
def study(smoke: bool = False, gap_seq: int = 0):
    import numpy as np
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from moelab import hf_moe

    t0 = time.time()
    n_calib, n_eval = (4, 16) if smoke else (CALIB_SEQ, EVAL_SEQ)
    tag = 'smoke' if smoke else 'full'
    stages = []

    def save(stage):
        """Write what exists so far; a later timeout then loses nothing already measured."""
        stages.append(stage)
        out['stages_done'] = list(stages)
        Path('/cache/results').mkdir(exist_ok=True)
        Path(f'/cache/results/{tag}.json').write_text(json.dumps(json.loads(json.dumps(out))))
        cache.commit()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, experts_implementation='eager').cuda().eval()
    cache.commit()
    gpu = torch.cuda.get_device_name(0)
    seqs_np, sample = build_sample(tok, n_calib + gap_seq + n_eval, SEQ)
    seqs = torch.from_numpy(seqs_np).long()
    calib, ev = seqs[:n_calib], seqs[n_calib + gap_seq:]
    sample.update({'gap_sequences': gap_seq, 'calibration_sequences': n_calib, 'evaluation_sequences': n_eval,
                   'calibration_tokens': int(calib.numel()),
                   'evaluation_tokens': int(ev.numel())})
    E, k = hf_moe.n_experts_topk(model)
    L = len(hf_moe.gates(model))
    out = {'model': MODEL, 'revision': getattr(model.config, '_commit_hash', None), 'family': hf_moe.family_of(model).name,
           'gpu': gpu, 'dtype': 'bfloat16', 'torch': str(torch.__version__), 'transformers': transformers.__version__,
           'layers': L, 'experts': E, 'top_k': k, 'smoke': smoke, 'sample': sample, 'timing_s': {}}
    out['timing_s']['setup'] = time.time() - t0
    save('setup')

    # calibration: routing counts + REAP-style scores
    t = time.time()
    with hf_moe.Recorder(model) as rec, hf_moe.ReapScorer(model) as sc:
        hf_moe.run_batches(model, calib, rec=rec)
    calib_counts = np.array(rec.stats()['counts'])
    reap, reap_n = sc.result()
    out['timing_s']['calibration'] = time.time() - t
    out['reap_calibration'] = {'score': reap.tolist(), 'assignments': reap_n.astype(int).tolist(), 'definition':
                               'mean over calibration tokens routed to the expert of gate weight x L2 norm of the expert output'}
    out['calibration_counts'] = calib_counts.tolist()
    save('calibration')

    # A: router statistics on the held-out sample (also gives the baseline NLL in the same pass)
    t = time.time()
    with hf_moe.Recorder(model) as rec:
        base_nll, n_tok = 0.0, 0
        for i in range(0, len(ev), 8):
            x = ev[i:i + 8]
            rec.set_shape(*x.shape)
            a, b = hf_moe.nll(model, x, batch=8)
            base_nll, n_tok = base_nll + a, n_tok + b
    st = rec.stats()
    ev_counts = np.array(st['counts'])
    out['timing_s']['eval_pass'] = time.time() - t
    out['A_router'] = {**st, **hf_moe.load_summary(ev_counts), 'definitions': hf_moe.__doc__.split('Definitions used')[1].strip()}
    out['A_router']['tokens_per_s_eval_pass'] = n_tok / out['timing_s']['eval_pass']
    out['base'] = {'nll': base_nll / n_tok, 'ppl': float(np.exp(base_nll / n_tok)), 'predicted_tokens': n_tok}
    save('A_router')

    # C: expert-parallel simulation at 8 virtual GPUs (fit on calibration counts, measured on evaluation counts)
    out['C_ep'] = {'G': 8, **hf_moe.ep_summary(calib_counts, ev_counts, G=8)}
    save('C_ep')

    # D: expert pruning, perplexity on the held-out sample
    t = time.time()
    rng_scores = {s: np.random.default_rng(1000 + s).random(reap.shape) for s in RANDOM_SEEDS}
    D = {'fracs': list(FRACS), 'seeds_random': list(RANDOM_SEEDS), 'base_nll': out['base']['nll'], 'results': {}}
    for f in FRACS:
        row = {}
        for crit, score in [('reap', reap), ('frequency', calib_counts.astype(float))] + \
                           [(f'random_s{s}', rng_scores[s]) for s in RANDOM_SEEDS]:
            keep = hf_moe.keep_mask(score, f, min_keep=k)
            with hf_moe.Pruner(model, keep):
                a, b = hf_moe.nll(model, ev, batch=8)
            row[crit] = {'nll': a / b, 'ppl': float(np.exp(a / b)), 'delta_nll': a / b - out['base']['nll'],
                         'experts_kept_per_layer': int(keep[0].sum())}
        D['results'][str(f)] = row
        print('prune', f, {c: round(v['delta_nll'], 4) for c, v in row.items()}, flush=True)
        out['D_prune'] = D
        out['timing_s']['pruning'] = time.time() - t
        save(f'D_prune_{f}')
    out['D_prune'] = D
    out['timing_s']['pruning'] = time.time() - t
    out['timing_s']['total'] = time.time() - t0
    save('done')
    return json.loads(json.dumps(out))                 # plain JSON types only


@app.local_entrypoint()
def main(smoke: bool = False, gap_seq: int = 0):
    t = time.time()
    r = study.remote(smoke, gap_seq)
    d = ROOT / 'results' / 'public' / ('olmoe_smoke' if smoke else 'olmoe')
    d.mkdir(parents=True, exist_ok=True)
    (d / ('smoke.json' if smoke else 'olmoe_study.json')).write_text(json.dumps(r))
    print(json.dumps({k: r[k] for k in ('gpu', 'base', 'timing_s')}, indent=1), 'wall', round(time.time() - t, 1), file=sys.stderr)
