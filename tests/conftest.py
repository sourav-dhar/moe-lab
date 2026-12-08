"""Shared fixtures and markers.

``tests/test_moe.py`` sets float64 as the default dtype at import time; ``f64`` sets it explicitly for a test and
restores the previous value, so tests that need float32 behave the same whatever order they run in.
"""
import numpy as np
import pytest
import torch

MARKERS = ('unit', 'integration', 'e2e', 'regression', 'gpu')


def pytest_configure(config):
    for m in MARKERS:
        config.addinivalue_line('markers', f'{m}: {m} tests')


def pytest_collection_modifyitems(config, items):
    for it in items:
        parts = it.path.parts
        for m in ('unit', 'integration', 'e2e', 'regression'):
            if m in parts and not it.get_closest_marker(m):
                it.add_marker(getattr(pytest.mark, m))
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason='needs a GPU')
        for it in items:
            if 'gpu' in it.keywords:
                it.add_marker(skip)


@pytest.fixture
def f64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


@pytest.fixture
def f32():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(prev)


def write_stub_tokens(d, vocab=512, train=200_000, val=20_000, seed=0):
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rng.integers(0, vocab, train, dtype=np.uint16).tofile(d / 'train.bin')
    rng.integers(0, vocab, val, dtype=np.uint16).tofile(d / 'val.bin')


@pytest.fixture
def ci_env(tmp_path, monkeypatch):
    """The `ci` profile with stub token files and every output path inside tmp_path."""
    write_stub_tokens(tmp_path / 'data')
    monkeypatch.setenv('MOELAB_PROFILE', 'ci')
    for k, v in dict(DATA='data', RESULTS='results', CKPT='ckpt', LOGS='logs', TRACES='traces').items():
        monkeypatch.setenv(f'MOELAB_{k}', str(tmp_path / v))
    return tmp_path


@pytest.fixture
def ci_cfg():
    """Run config on the tiny ci profile (2 layers x 32 wide, vocab 512, seq 64, 20 steps)."""
    from moelab.profiles import PROFILES

    def make(**kw):
        c = dict(PROFILES['ci']['base'])
        c.update(kw)
        return c
    return make
