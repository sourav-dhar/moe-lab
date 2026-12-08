"""Results live as one JSON file per run, so a re-executed notebook never retrains a finished run.

Paths are set by environment variables so the same code runs on Modal (a shared volume), on Colab and locally:

    MOELAB_RESULTS   results/<profile>/<key>.json
    MOELAB_CKPT      checkpoints/<profile>/<name>.pt
    MOELAB_LOGS      logs/<profile>/<name>.jsonl + .log    (the per-step training logs)
    MOELAB_TRACES    traces/<profile>/<name>.npz            (routing snapshots of a fixed probe batch)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def profile() -> str:
    return os.environ.get('MOELAB_PROFILE', 'full')


def _dir(env: str, default: str) -> Path:
    p = Path(os.environ.get(env, ROOT / default)) / profile()
    p.mkdir(parents=True, exist_ok=True)
    return p


def results_dir() -> Path:
    return _dir('MOELAB_RESULTS', 'results')


def ckpt_dir() -> Path:
    return _dir('MOELAB_CKPT', 'checkpoints')


def logs_dir() -> Path:
    return _dir('MOELAB_LOGS', 'logs')


def traces_dir() -> Path:
    return _dir('MOELAB_TRACES', 'traces')


def path(key: str) -> Path:
    return results_dir() / f'{key}.json'


def load(key: str):
    p = path(key)
    return json.loads(p.read_text()) if p.exists() else None


def save(key: str, obj):
    p = path(key)
    p.write_text(json.dumps(obj, indent=1, default=float))
    return obj


def cached(key: str, fn):
    r = load(key)
    if r is None:
        r = save(key, fn())
    else:
        print(f'[cache] {key}: loaded')
    return r


def ckpt(name: str) -> Path:
    return ckpt_dir() / f'{name}.pt'
