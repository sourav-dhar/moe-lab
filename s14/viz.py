"""One look for every figure: thin marks, recessive grid, colour fixed to the *entity*, never its rank.

Every run owns one colour for the whole repo and the companion site.  Expert families (the clones of one
dense slice, or of one parent expert) are drawn as shades of one hue, the way lesson widget 6 draws them.
"""
from __future__ import annotations

import colorsys
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, MUTED, GRID, SURFACE = '#14121a', '#4f4b59', '#8a8695', '#e8e6ee', '#fcfbfe'
DENSE = '#57606a'

COLOR = {
    'dense': DENSE, 'dense-cont': DENSE, 'dense-full': '#9aa3ab', 'dense-wide': '#008300', 'bal-dense': DENSE,
    'up-copy': '#eb6834', 'up-copy-switch': '#c2410c', 'up-slice': '#1baf7a', 'up-slice-noscale': '#7fd8b5',
    'up-partition': '#eda100', 'up-drop': '#e87ba4', 'up-shared': '#6250d6', 'moe-scratch': '#e34948',
    'stageA': '#2a78d6', 'stageA-cont': '#2a78d6', 'grow-clone': '#e34948', 'grow-clone-prob': '#1baf7a',
    'grow-drop': '#e87ba4', 'grow-drop-prob': '#6250d6', 'grow-noise': '#eda100', 'grow-clone-nobal': '#8f1d1c',
    'grow-clone-prob-nobal': '#0e6b4a', 'grow-clone-k32': '#eb6834',
}
LABEL = {
    'dense': 'dense', 'dense-cont': 'dense, continued', 'dense-full': 'dense, no restart', 'dense-wide': 'dense 8× wide (8× active)',
    'up-copy': 'copy · 8×1024, top-1', 'up-copy-switch': 'copy · Switch gate', 'up-slice': 'slice · 64×128, top-8',
    'up-slice-noscale': 'slice, no scaling factor', 'up-partition': 'random partition', 'up-drop': 'drop-upcycling r=0.5',
    'up-shared': 'shared 512 + 60×128 top-4', 'moe-scratch': 'MoE from scratch',
}
FAMILY_HUES = SLOTS


def style():
    mpl.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'figure.dpi': 110, 'savefig.dpi': 160, 'savefig.bbox': 'tight',
        'font.size': 10, 'axes.titlesize': 11.5, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.labelcolor': INK2, 'axes.edgecolor': GRID, 'axes.linewidth': 0.8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.major.size': 0, 'ytick.major.size': 0,
        'lines.linewidth': 1.8, 'lines.solid_capstyle': 'round',
        'legend.frameon': False, 'legend.fontsize': 8.5, 'text.color': INK,
        'axes.prop_cycle': mpl.cycler(color=SLOTS),
    })


def color(name, i=0):
    return COLOR.get(name, SLOTS[i % len(SLOTS)])


def label(name):
    return LABEL.get(name, name)


def shade(hex_, k, n):
    """Clone k of n in a family: from the family's hue (k = 0) towards lighter tints."""
    r, g, b = mcolors.to_rgb(hex_)
    t = 0.62 * k / max(1, n - 1)
    return (r + (1 - r) * t, g + (1 - g) * t, b + (1 - b) * t)


def family_colors(family, n_fam=None):
    family = list(family)
    fams = sorted({f for f in family if f >= 0})
    out, seen = [], {}
    for f in family:
        if f < 0:
            out.append(SLOTS[len(out) % len(SLOTS)])
            continue
        size = family.count(f)
        k = seen.get(f, 0)
        seen[f] = k + 1
        out.append(shade(FAMILY_HUES[fams.index(f) % len(FAMILY_HUES)], k, size))
    return out


def save(fig, name, root=None):
    root = Path(root or os.environ.get('S14_FIGURES') or Path(__file__).resolve().parents[1] / 'figures')
    root.mkdir(parents=True, exist_ok=True)
    fig.savefig(root / f'{name}.png')
    return root / f'{name}.png'


def ema(xs, a=0.9):
    out, m = [], None
    for x in xs:
        if x is None:
            out.append(None)
            continue
        m = x if m is None else a * m + (1 - a) * x
        out.append(m)
    return out


def mtok(ax, axis='x'):
    f = mpl.ticker.FuncFormatter(lambda v, _: f'{v / 1e6:.0f}M')
    (ax.xaxis if axis == 'x' else ax.yaxis).set_major_formatter(f)


def fig_path(name):
    """Where a figure file goes: $S14_FIGURES (the Modal volume) or figures/ in the repo."""
    root = Path(os.environ.get('S14_FIGURES') or Path(__file__).resolve().parents[1] / 'figures')
    root.mkdir(parents=True, exist_ok=True)
    return root / name
