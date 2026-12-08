"""FineWeb-Edu, GPT-2 BPE, flat uint16 token files.

    prepare('/data/fwe')    ->  /data/fwe/{train,val}.bin  +  meta.json

The first documents of the stream become the validation set and are never trained on.  The training file
holds 105M tokens: the dense phase reads the first 50M of the fixed window order, every continuation reads
the next 50M, so **the MoE never sees a token the dense model saw**, and every run that covers the same span
of the token clock sees exactly the same tokens in the same order.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch


def prepare(out_dir, train_tokens=105_000_000, val_tokens=2_000_000,
            repo='HuggingFaceFW/fineweb-edu', subset='sample-10BT', batch_docs=512):
    import tiktoken
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'meta.json').exists():
        return json.loads((out / 'meta.json').read_text())
    from datasets import load_dataset
    enc = tiktoken.get_encoding('gpt2')
    eot = enc.eot_token
    ds = load_dataset(repo, name=subset, split='train', streaming=True)
    t0 = time.time()
    meta, it, buf = {'repo': repo, 'subset': subset, 'tokenizer': 'gpt2', 'eot': eot}, iter(ds), []
    for split, want in [('val', val_tokens), ('train', train_tokens)]:
        arr, n, docs = np.empty(want, dtype=np.uint16), 0, 0
        while n < want:
            if not buf:
                buf = [next(it)['text'] for _ in range(batch_docs)]
            toks = enc.encode_ordinary_batch(buf)
            buf = []
            for t in toks:
                t = t + [eot]
                k = min(len(t), want - n)
                arr[n:n + k] = t[:k]
                n += k
                docs += 1
                if n >= want:
                    break
        arr.tofile(out / f'{split}.bin')
        meta[split] = {'tokens': int(n), 'docs': docs}
        print(f'[data] {split}: {n:,} tokens from {docs:,} documents ({time.time() - t0:.0f}s)', flush=True)
    (out / 'meta.json').write_text(json.dumps(meta, indent=1))
    return meta


class Windows:
    """Non-overlapping windows of T+1 tokens, visited in one fixed seeded order.

    ``get(offset, B)`` returns windows [offset, offset+B) of that order, so a run that starts at token
    clock t0 (offset = t0 // T) sees the same windows as any other run at the same clock."""

    def __init__(self, path, T, seed=1234):
        self.data = np.memmap(path, dtype=np.uint16, mode='r')
        self.T = T
        self.n = (len(self.data) - 1) // T
        self.order = np.random.default_rng(seed).permutation(self.n)

    def get(self, offset, B, device):
        idx = self.order[(offset + np.arange(B)) % self.n]
        w = np.stack([self.data[i * self.T: i * self.T + self.T + 1] for i in idx]).astype(np.int64)
        w = torch.from_numpy(w)
        w = w.pin_memory().to(device, non_blocking=True) if device.type == 'cuda' else w.to(device)
        return w[:, :-1], w[:, 1:]


def data_dir():
    from .store import profile
    return Path(os.environ.get('MOELAB_DATA', Path(__file__).resolve().parents[1] / 'data' / f'fwe-{profile()}'))
