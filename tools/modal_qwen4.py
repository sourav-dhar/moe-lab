"""Inference-only study of Qwen/Qwen4-35B-A3B on ONE H200, from the FP8 checkpoint (issue #30).

    MODAL_PROFILE=<profile> modal run tools/modal_qwen4.py::fetch                      # CPU only: weights -> volume
    MODAL_PROFILE=<profile> modal run tools/modal_qwen4.py --smoke                     # load, 2 sequences, hooks, top-k check
    MODAL_PROFILE=<profile> modal run --detach tools/modal_qwen4.py --n-calib 64 --n-eval 512 --prune-eval 128

The bf16 checkpoint (56.8 B parameters in safetensors: 35 B routed + 20 B n-gram embedding + 2 B MTP) does not fit one 80 GB
card, so the FP8 variant `Qwen/Qwen4-35B-A3B-FP8` (68 GB, block-wise FP8 experts) is used.  EVERY number comes from that
FP8-quantised checkpoint, not from the bf16 weights.  Uses `modal run` only (nothing is deployed); no token is needed or passed.
Text: a fixed prefix of the FineWeb-Edu `sample-10BT` stream tokenised with the model's own tokenizer (same protocol as
tools/modal_public.py).  Each stage is written to the volume as soon as it ends, so a timeout loses only the running stage.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
MODEL = 'Qwen/Qwen4-35B-A3B-FP8'
GPU = 'H200'
SEQ = 2048
FRAC = 0.25
RANDOM_SEEDS = (0, 1, 2)
DATASET, DATASET_CONFIG = 'HuggingFaceFW/fineweb-edu', 'sample-10BT'

image = (modal.Image.debian_slim(python_version='3.11')
         .pip_install('torch==2.9.0', 'transformers==5.27.0', 'datasets', 'numpy', 'accelerate', 'kernels',
                      'flash-linear-attention', 'huggingface_hub', 'tiktoken', 'sentencepiece', 'protobuf')
         .add_local_dir(ROOT, '/root/repo', ignore=['.venv', '.git', 'data', 'checkpoints', 'results', 'logs', 'traces', 'docs',
                                                     'figures', 'papers', 'notebooks', 'references', '**/__pycache__']))
app = modal.App('moe-lab-public-qwen4', image=image)
cache = modal.Volume.from_name('moe-lab-hf-cache', create_if_missing=False)
ENV = {'HF_HOME': '/cache/hf', 'PYTHONPATH': '/root/repo', 'HF_HUB_DISABLE_TELEMETRY': '1'}


@app.function(cpu=4, timeout=3 * 3600, volumes={'/cache': cache}, env=ENV)
def fetch():
    """Download the checkpoint onto the volume on a CPU container (no GPU is billed while downloading)."""
    from huggingface_hub import snapshot_download
    t = time.time()
    path = snapshot_download(MODEL, max_workers=16)
    cache.commit()   # persist the downloaded files to the volume so GPU containers see them
    size = sum(f.stat().st_size for f in Path(path).rglob('*') if f.is_file())
    return {'path': path, 'bytes': size, 'seconds': time.time() - t}


def build_sample(tok, n_seq_total, seq):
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


@app.function(gpu=GPU, timeout=2400, volumes={'/cache': cache}, env=ENV)
def study(smoke: bool = False, n_calib: int = 64, n_eval: int = 512, prune_eval: int = 128, do_prune: bool = True,
          batch: int = 2):
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from transformers import Qwen4MoeForConditionalGeneration as Qwen4Model

    from moelab import hf_moe

    t0 = time.time()
    if smoke:
        n_calib, n_eval, prune_eval = 2, 2, 2
    tag = 'smoke' if smoke else 'full'
    stages = []
    out = {}

    def save(stage):
        stages.append(stage)
        out['stages_done'] = list(stages)
        Path('/cache/results').mkdir(exist_ok=True)
        Path(f'/cache/results/qwen4_{tag}.json').write_text(json.dumps(json.loads(json.dumps(out))))
        cache.commit()

    tok = AutoTokenizer.from_pretrained(MODEL, subfolder='tokenizer-compat')   # tokenizers-format copy of the tiktoken vocabulary (same ids)
    model = Qwen4Model.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={'': 0},
                                                             use_kernels=False,
                                                             experts_implementation='grouped_mm').eval()
    cache.commit()
    gpu = torch.cuda.get_device_name(0)
    seqs_np, sample = build_sample(tok, n_calib + n_eval, SEQ)
    seqs = torch.from_numpy(seqs_np).long()
    calib, ev = seqs[:n_calib], seqs[n_calib:]
    sample.update({'gap_sequences': 0, 'calibration_sequences': n_calib, 'evaluation_sequences': n_eval,
                   'calibration_tokens': int(calib.numel()), 'evaluation_tokens': int(ev.numel())})
    E, k = hf_moe.n_experts_topk(model)
    L = len(hf_moe.gates(model))
    ex0 = hf_moe.experts(model)[0]
    txt = model.config.get_text_config()
    out.update({'model': MODEL, 'revision': Path(snapshot_download(MODEL, local_files_only=True)).name, 'family': hf_moe.family_of(model).name,
                'gpu': gpu, 'dtype': 'fp8 (block-wise e4m3 experts; router, shared expert, attention kept in bf16)',
                'torch': str(torch.__version__), 'transformers': transformers.__version__, 'layers': L, 'experts': E, 'top_k': k,
                'smoke': smoke, 'sample': sample, 'timing_s': {},
                'notes': ['Statistics come from the FP8-quantised checkpoint Qwen/Qwen4-35B-A3B-FP8 (the bf16 model does not fit '
                          'one 80 GB card), not from the bf16 weights. Model licence: Apache-2.0. Statistics only; no text is '
                          'published.'],
                'expert_weight_dtype': str(ex0.gate_up_proj.dtype), 'experts_module': type(ex0).__name__,
                'experts_implementation': str(getattr(txt, '_experts_implementation', None)),
                'norm_topk_prob': bool(txt.norm_topk_prob),
                'shared_expert': 'one per MoE layer, outside the routed experts: not scored, not prunable here',
                'peak_mem_after_load_gb': torch.cuda.max_memory_allocated() / 1e9})
    out['timing_s']['setup'] = time.time() - t0
    save('setup')

    if smoke:                                           # hooks fire and the recorded top-k is the model's own routing
        gates = hf_moe.gates(model)
        seen = {}
        hs = [gates[l].register_forward_pre_hook(lambda m, a, l=l: seen.update({l: a[0].detach().reshape(-1, m.weight.shape[1])}))
              for l in (0, L // 2, L - 1)]
        t = time.time()
        with hf_moe.Recorder(model, store=True) as rec, torch.no_grad():
            rec.set_shape(1, SEQ)
            model(seqs[:1].cuda(), use_cache=False)
        torch.cuda.synchronize()
        out['smoke_forward_s_per_2048_tokens'] = time.time() - t
        for h in hs:
            h.remove()
        chk = {}
        for l, x in seen.items():
            p = F.softmax(F.linear(x, gates[l].weight).float(), dim=-1)
            w, i = torch.topk(p, k, dim=-1)
            if txt.norm_topk_prob:
                w = w / w.sum(-1, keepdim=True)
            chk[str(l)] = {'idx_equal': bool(torch.equal(rec.idx[l][0].to(i.device), i)),
                           'weight_max_abs_diff': float((rec.w[l][0].to(w.device).float() - w).abs().max())}
        out['smoke_topk_check'] = chk
        out['smoke_hooks_fired_layers'] = int(sum(1 for t_ in rec.tokens if t_ > 0))
        save('smoke_forward')
        t = time.time()
        with hf_moe.Recorder(model) as rec, hf_moe.ReapScorer(model) as sc:
            hf_moe.run_batches(model, calib, batch=batch, rec=rec)
        out['smoke_calibration_s_for_2_sequences'] = time.time() - t
        reap, reap_n = sc.result()
        out['smoke_reap'] = {'finite': bool(np.isfinite(reap).all()), 'assignments_per_layer_first3': reap_n.sum(1).astype(int).tolist()[:3],
                             'expected_per_layer': int(calib.numel() * k)}
        keep = hf_moe.keep_mask(np.array(rec.stats()['counts'], dtype=float), FRAC, min_keep=k)
        t = time.time()
        a0, n0 = hf_moe.nll(model, ev[:1], batch=1)
        with hf_moe.Pruner(model, keep):
            a1, n1 = hf_moe.nll(model, ev[:1], batch=1)
        out['smoke_prune'] = {'nll_unpruned': a0 / n0, 'nll_pruned_25pct': a1 / n1, 'seconds': time.time() - t}
        out['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
        out['timing_s']['total'] = time.time() - t0
        save('smoke_done')
        return json.loads(json.dumps(out))

    # the REAP score recomputes experts from dequantised bf16 weights; compare with the model's own FP8 linear on one expert
    xs = {}
    hh = hf_moe.experts(model)[0].register_forward_pre_hook(lambda m, a: xs.update(x=a[0].detach(), idx=a[1].detach()))
    with torch.no_grad():
        model(calib[:1].cuda(), use_cache=False)
    hh.remove()
    e_hit = int(torch.bincount(xs['idx'].reshape(-1), minlength=E).argmax())
    tok_hit = torch.where(xs['idx'] == e_hit)[0]
    with torch.no_grad():
        ref = hf_moe.fused_expert_out(ex0, xs['x'][tok_hit], e_hit).float()
        alt = hf_moe.fused_expert_out(ex0, xs['x'][tok_hit], e_hit, hf_moe.fused_prepare(ex0)).float()
    out['reap_path_check'] = {'layer': 0, 'expert': e_hit, 'tokens': int(len(tok_hit)),
                              'relative_l2_diff_dequantised_vs_fp8_linear': float((ref - alt).norm() / ref.norm()),
                              'norm_ratio': float(alt.norm() / ref.norm())}
    save('reap_path_check')

    # calibration: routing counts + REAP-style scores (routed experts only)
    t = time.time()
    with hf_moe.Recorder(model) as rec, hf_moe.ReapScorer(model) as sc:
        hf_moe.run_batches(model, calib, batch=batch, rec=rec)
    calib_counts = np.array(rec.stats()['counts'])
    reap, reap_n = sc.result()
    out['timing_s']['calibration'] = time.time() - t
    out['reap_calibration'] = {'score': reap.tolist(), 'assignments': reap_n.astype(int).tolist(), 'definition':
                               'mean over calibration tokens routed to the expert of gate weight x L2 norm of the routed expert output'
                               ' (routed experts only, shared expert excluded; experts recomputed from the FP8 weights dequantised to bf16, bf16 activations)'}
    out['calibration_counts'] = calib_counts.tolist()
    save('calibration')

    # A: router statistics on the held-out sample (also the baseline NLL, per batch so a prefix can be reused for D)
    t = time.time()
    per_batch = []
    with hf_moe.Recorder(model) as rec:
        for i in range(0, len(ev), batch):
            x = ev[i:i + batch]
            rec.set_shape(*x.shape)
            per_batch.append(hf_moe.nll(model, x, batch=batch))
    base_nll, n_tok = sum(a for a, _ in per_batch), sum(b for _, b in per_batch)
    st = rec.stats()
    ev_counts = np.array(st['counts'])
    out['timing_s']['eval_pass'] = time.time() - t
    out['A_router'] = {**st, **hf_moe.load_summary(ev_counts), 'definitions': hf_moe.__doc__.split('Definitions used')[1].strip()}
    out['A_router']['tokens_per_s_eval_pass'] = n_tok / out['timing_s']['eval_pass']
    out['base'] = {'nll': base_nll / n_tok, 'ppl': float(np.exp(base_nll / n_tok)), 'predicted_tokens': n_tok}
    save('A_router')

    # C: expert-parallel simulation at 8 virtual GPUs (32 experts each)
    out['C_ep'] = {'G': 8, **hf_moe.ep_summary(calib_counts, ev_counts, G=8)}
    save('C_ep')

    # D: pruning 25% of the experts per layer, on the first `prune_eval` held-out sequences
    if do_prune:
        t = time.time()
        sub = ev[:prune_eval]
        sub_nll, sub_n = hf_moe.prefix_nll(per_batch, len(sub), batch, len(ev))
        base_sub = sub_nll / sub_n
        rng_scores = {s: np.random.default_rng(1000 + s).random(reap.shape) for s in RANDOM_SEEDS}
        D = {'fracs': [FRAC], 'seeds_random': list(RANDOM_SEEDS), 'base_nll': base_sub, 'eval_sequences': len(sub),
             'eval_tokens': int(sub.numel()), 'results': {}}
        out['D_prune'] = D
        row = {}
        D['results'][str(FRAC)] = row
        for crit, score in [('reap', reap), ('frequency', calib_counts.astype(float))] + \
                           [(f'random_s{s}', rng_scores[s]) for s in RANDOM_SEEDS]:
            keep = hf_moe.keep_mask(score, FRAC, min_keep=k)
            with hf_moe.Pruner(model, keep):
                a, b = hf_moe.nll(model, sub, batch=batch)
            row[crit] = {'nll': a / b, 'ppl': float(np.exp(a / b)), 'delta_nll': a / b - base_sub,
                         'experts_kept_per_layer': int(keep[0].sum())}
            out['timing_s']['pruning'] = time.time() - t
            save(f'D_prune_{crit}')
            print('prune', crit, round(row[crit]['delta_nll'], 4), flush=True)
    out['timing_s']['total'] = time.time() - t0
    out['peak_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
    save('done')
    return json.loads(json.dumps(out))


@app.local_entrypoint()
def main(smoke: bool = False, n_calib: int = 64, n_eval: int = 512, prune_eval: int = 128, do_prune: bool = True, batch: int = 2):
    t = time.time()
    r = study.remote(smoke, n_calib, n_eval, prune_eval, do_prune, batch)
    d = ROOT / 'results' / 'public' / ('qwen4_smoke' if smoke else 'qwen4')
    d.mkdir(parents=True, exist_ok=True)
    (d / ('smoke.json' if smoke else 'qwen4_study.json')).write_text(json.dumps(r))
    print(json.dumps({k: r.get(k) for k in ('gpu', 'base', 'timing_s')}, indent=1), 'wall', round(time.time() - t, 1), file=sys.stderr)
