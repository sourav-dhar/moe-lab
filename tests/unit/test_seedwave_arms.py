"""moelab/arms/seedwave.py: every new run equals its seed-0 original except name, seed, save (and hash_seed for hash)."""
from moelab import arms
from moelab.arms import seedwave as S
from moelab.experiments import all_runs


def test_counts_and_names():
    r = S.runs()
    assert len(r) == 36 and len(S.TIER_A) == 8 and len(S.TIER_B) == 4
    assert all(n in all_runs() for n in r)
    assert S.waves()['seedwave-a'] == [f'{n}-s{s}' for n in S.TIER_A for s in S.NEW_SEEDS] and len(S.waves()['seedwave-b']) == 12
    assert all(n in arms.waves().get('seedwave-a', []) + arms.waves().get('seedwave-b', []) for n in r)


def test_every_pair_differs_only_in_name_seed_save():
    allr, orig = all_runs(), S.originals()
    for n in S.TIER_A + S.TIER_B:
        for s in S.NEW_SEEDS:
            new, old = allr[f'{n}-s{s}'], orig[n]
            skip = {'name', 'seed', 'save'} | ({'hash_seed'} if old.get('router') == 'hash' else set())
            assert {k: v for k, v in new.items() if k not in skip} == {k: v for k, v in old.items() if k not in skip}, n
            assert new['name'] == f'{n}-s{s}' and new['seed'] == s and new['save'] == ''
            assert new['tokens'] == 30_000_000 and old.get('seed', 0) == 0
            if old.get('router') == 'hash':
                assert new['hash_seed'] == s


def test_original_seed1_arms_follow_the_same_rule():
    allr = all_runs()
    for n in S.TIER_A + S.TIER_B:
        a, b = allr[n], allr[f'{n}-s1']
        diff = {k for k in set(a) | set(b) if a.get(k) != b.get(k)}
        assert diff <= {'name', 'seed', 'save', 'hash_seed'}, (n, diff)
