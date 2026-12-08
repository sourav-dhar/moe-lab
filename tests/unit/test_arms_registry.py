import types
import pytest
from moelab import arms, experiments


def test_registry_is_empty_by_default_and_all_runs_unchanged():
    base = set(experiments.dense_runs()) | set(experiments.seam_runs()) | set(experiments.lr_runs()) \
        | set(experiments.balance_runs()) | set(experiments.growth_runs())
    assert base <= set(experiments.all_runs())


def test_duplicate_name_with_existing_run_is_rejected(monkeypatch):
    mod = types.SimpleNamespace(__name__='moelab.arms.fake', runs=lambda: {'bal-aux': {}})
    monkeypatch.setattr(arms, '_modules', lambda: [mod])
    with pytest.raises(ValueError, match='duplicate run name'):
        arms.runs(existing={'bal-aux': {}})


def test_duplicate_name_between_modules_is_rejected(monkeypatch):
    a = types.SimpleNamespace(__name__='a', runs=lambda: {'x': {}})
    b = types.SimpleNamespace(__name__='b', runs=lambda: {'x': {}})
    monkeypatch.setattr(arms, '_modules', lambda: [a, b])
    with pytest.raises(ValueError, match='duplicate run name'):
        arms.runs()


def test_waves_merge_and_reject_duplicates(monkeypatch):
    a = types.SimpleNamespace(__name__='a', waves=lambda: {'w': ['x']})
    b = types.SimpleNamespace(__name__='b', waves=lambda: {'w': ['y']})
    monkeypatch.setattr(arms, '_modules', lambda: [a])
    assert arms.waves() == {'w': ['x']}
    monkeypatch.setattr(arms, '_modules', lambda: [a, b])
    with pytest.raises(ValueError, match='duplicate wave name'):
        arms.waves()
