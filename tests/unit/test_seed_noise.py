"""tools/seed_noise.py: the pooled SD, the seeds-needed formula and the rule-power model on hand-made numbers."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import seed_noise as N  # noqa: E402


def test_pooled_sd_is_sqrt_mean_d_squared_over_two():
    assert N.pooled_sd([0.1, -0.1]) == pytest.approx(math.sqrt(0.01 / 2))
    assert N.pooled_sd([0.0, 0.0, 0.2]) == pytest.approx(math.sqrt((0.04 / 2) / 3))


def test_seeds_needed_formula():
    assert N.seeds_needed(0.03, 0.06) == pytest.approx(2 * (2.8 * 0.5) ** 2)       # = 3.92
    assert N.seeds_needed(0.03, -0.06) == N.seeds_needed(0.03, 0.06)               # sign does not matter
    assert N.seeds_needed(0.03, 0.03) == pytest.approx(4 * N.seeds_needed(0.03, 0.06))   # halving the gap needs 4x the seeds


def test_rule_power_is_between_zero_and_one_and_grows_with_the_gap():
    ps = [N.rule_power(0.03, d) for d in (0.0, 0.05, 0.09, 0.15, 0.4)]
    assert ps == sorted(ps) and 0 <= ps[0] < 0.01 and ps[-1] > 0.99
    assert N.rule_power(0.03, 0.09) == pytest.approx(0.25)                         # at the threshold each seed passes half the time


def test_pairs_need_matching_horizons_and_ignore_unpaired_runs(tmp_path):
    import json

    def run(v, steps=10):
        return json.dumps(dict(final_val=v, steps=steps, tokens_per_step=100))
    (tmp_path / 'run_a.json').write_text(run(4.0))
    (tmp_path / 'run_a-s1.json').write_text(run(4.1))
    (tmp_path / 'run_b.json').write_text(run(4.0))                                 # no seed-1 twin: ignored
    (tmp_path / 'run_c-s1.json').write_text(run(4.0))                              # no seed-0 twin: ignored
    ps = N.pairs(tmp_path)
    assert [p['name'] for p in ps] == ['a'] and ps[0]['d'] == pytest.approx(0.1)
    (tmp_path / 'run_a-s1.json').write_text(run(4.1, steps=11))
    with pytest.raises(AssertionError):
        N.pairs(tmp_path)
