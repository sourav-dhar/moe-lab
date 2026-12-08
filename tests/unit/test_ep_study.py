"""CPU tests for the EP placement study."""
import numpy as np
import pytest

from moelab import ep_study as ep


def rand_load(E, seed=0):
    return np.random.default_rng(seed).zipf(1.5, E).clip(1, 10000) * 10


@pytest.mark.parametrize('E,G', [(64, 8), (64, 16), (60, 8), (60, 16), (16, 16)])
def test_inorder_and_greedy_are_partitions(E, G):
    load = rand_load(E)
    for gpus in (ep.inorder_placement(E, G), ep.greedy_placement(load, G)):
        ep.validate_placement(gpus, E, G)
        assert max(len(g) for g in gpus) <= -(-E // G)


@pytest.mark.parametrize('m', [0, 4, 8, 16, 40])
@pytest.mark.parametrize('G', [8, 16])
def test_replicated_placement_valid_and_conserves(m, G):
    for seed in range(20):
        E = 64
        load = rand_load(E, seed)
        gpus = ep.greedy_placement(load, G, replicas=m)
        seen = ep.validate_placement(gpus, E, G, replicated=True)
        assert seen.sum() == E + m
        assert max(len(g) for g in gpus) <= -(-(E + m) // G)
        assert ep.gpu_loads(gpus, load).sum() == pytest.approx(load.sum())    # token copies conserved


def test_replicas_of_all_experts_give_one():
    E, G = 32, 8
    load = rand_load(E, 3)
    gpus = [list(range(E)) for _ in range(G)]                  # every expert on every GPU
    assert ep.max_over_mean(ep.gpu_loads(gpus, load)) == pytest.approx(1.0)


def test_greedy_beats_inorder_on_skew():
    E, G = 64, 8
    load = np.arange(E, 0, -1) ** 2                              # hot experts packed at low indices
    a = ep.max_over_mean(ep.gpu_loads(ep.inorder_placement(E, G), load))
    b = ep.max_over_mean(ep.gpu_loads(ep.greedy_placement(load, G), load))
    assert b < a and b >= 1.0


def test_replicas_do_not_hurt():
    E, G = 64, 8
    load = np.zeros(E); load[0] = 1000; load[1:] = 10          # one hot expert: unreplicated max/mean is large
    plain = ep.max_over_mean(ep.gpu_loads(ep.greedy_placement(load, G), load))
    rep = ep.max_over_mean(ep.gpu_loads(ep.greedy_placement(load, G, replicas=1), load))
    assert rep < plain


def test_domain_counts_and_conservation():
    rng = np.random.default_rng(0)
    L, N, k, E = 3, 400, 4, 16
    idx = rng.integers(0, E, (L, N, k))
    labels = rng.integers(-1, 2, N)
    parity = (np.arange(N) // 10) % 2
    cd, ca = ep.domain_counts(idx, labels, parity, E, 2)
    assert (ca.sum(axis=(0, 2)) == N * k).all()                  # every assignment counted once per layer
    assert cd.sum() <= ca.sum() and cd.sum(axis=(0, 1, 3))[0] == (labels >= 0).sum() * k


def test_study_from_counts_shapes():
    rng = np.random.default_rng(1)
    L, E = 2, 16
    cd = rng.integers(500, 800, (3, 2, L, E)); ca = cd.sum(0)
    r = ep.study_from_counts(cd, ca, ['a', 'b', 'c'], Gs=(4, 8), min_tokens=10, k=4)
    for G in ('4', '8'):
        for kind in ep.PLACEMENTS:
            assert len(r['result'][G][kind]['same_mean']) == 3
            assert r['result'][G][kind]['summary']['same_mean'] >= 1.0 - 1e-9
