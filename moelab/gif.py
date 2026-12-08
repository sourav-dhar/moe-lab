"""Animated figures from the training logs: the load of every expert in every layer, frame by frame.

    load_gif(['bal-none', 'bal-bias-seq'], 'figures/03_collapse.gif')

Each frame is one logged step (10 optimizer steps).  Rows are layers, columns are experts, colour is the share
of the layer's assignments that went to that expert, relative to an even share: white = even, deep = overloaded,
black = dead (no token in that window).
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from . import store, viz


def read_loads(name, every=1):
    rows = []
    with open(store.logs_dir() / f'{name}.jsonl', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i % every:
                continue
            d = json.loads(line)
            if 'layers' in d:
                rows.append((d['tokens'], d['loss'], np.array([l['counts'] for l in d['layers']], dtype=float)))
    return rows


CMAP = LinearSegmentedColormap.from_list('load', ['#14121a', '#3b3550', '#f4f2f8', '#f0a6c4', '#e87ba4', '#9c1f5a'])


def load_gif(names, out, frames=60, titles=None, fps=10):
    from PIL import Image
    viz.style()
    runs = [read_loads(n) for n in names]
    n = min(len(r) for r in runs)
    picks = np.unique(np.geomspace(1, n, frames).astype(int) - 1)
    imgs = []
    for p in picks:
        fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 2.9), squeeze=False)
        for ax, name, r, t in zip(axes[0], names, runs, titles or names):
            tok, loss, L = r[p]
            share = L / L.sum(1, keepdims=True).clip(1) * L.shape[1]          # 1 = even
            share = np.where(L == 0, -0.5, share)
            ax.imshow(np.log2(np.clip(share, 0.03, None)) * (share > 0) + (share <= 0) * -6, cmap=CMAP, vmin=-6, vmax=4,
                      aspect='auto', interpolation='nearest')
            dead = int((L == 0).sum())
            mv = float(np.mean((L.max(1) - L.mean(1)) / L.mean(1).clip(1e-9)))
            ax.set_title(f'{t}\n{tok / 1e6:5.1f}M tokens · loss {loss:.2f} · MaxVio {mv:.1f} · dead {dead}', fontsize=9)
            ax.set_xlabel('expert'); ax.set_ylabel('layer'); ax.grid(False)
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=90)
        plt.close(fig)
        imgs.append(Image.open(buf).convert('P', palette=Image.ADAPTIVE))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs[0].save(out, save_all=True, append_images=imgs[1:] + [imgs[-1]] * fps, duration=int(1000 / fps), loop=0)
    return out
