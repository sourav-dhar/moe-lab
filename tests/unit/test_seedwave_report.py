"""tools/seedwave_report.py on hand-made numbers."""
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip('scipy')
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import seedwave_report as R  # noqa: E402


def test_welch_matches_scipy_and_known_values():
    from scipy import stats
    a, b = [4.0, 4.1, 3.9, 4.05, 3.95], [4.2, 4.3, 4.1, 4.25, 4.15]
    m, lo, hi, df = R.welch(a, b)
    t = stats.ttest_ind(a, b, equal_var=False)
    assert m == pytest.approx(-0.2) and df == pytest.approx(t.df)
    assert lo < m < hi


def test_verdicts():
    assert R.verdict(0.01, 0.09) == 'effect' and R.verdict(-0.09, -0.01) == 'effect'
    assert R.verdict(-0.04, 0.04) == 'no effect larger than 0.05'
    assert R.verdict(-0.03, 0.06) == 'inconclusive'


def _write(d, name, v, gpu='H100'):
    (d / f'run_{name}.json').write_text(json.dumps(dict(final_val=v, gpu=gpu)))


def test_analyse_not_run_and_full(tmp_path):
    for s in range(2):
        for n, v in (('bal-bias', 4.5), ('rt-hash', 4.7)):
            _write(tmp_path, R.rname(n, s), v + 0.001 * s)
    res = R.analyse(tmp_path)
    h = next(r for r in res['comparisons'] if r['arm'] == 'rt-hash')
    assert h['verdict'] == 'not run' and h['two_seed_rule'] == 'passes' and h['n_arm'] == 2
    for s in range(2, 5):
        _write(tmp_path, R.rname('bal-bias', s), 4.5 + 0.002 * s)
        _write(tmp_path, R.rname('rt-hash', s), 4.7 + 0.002 * s)
    h = next(r for r in R.analyse(tmp_path)['comparisons'] if r['arm'] == 'rt-hash')
    assert h['verdict'] == 'effect' and h['mean_delta'] == pytest.approx(0.2) and h['n_arm'] == 5
    assert 'rt-hash' in R.markdown(R.analyse(tmp_path))


def test_two_seed_rule_needs_same_sign_and_size():
    A = {0: (4.8, 'g'), 1: (4.8, 'g')}
    assert R.two_seed_rule(A, {0: (4.5, 'g'), 1: (4.5, 'g')})[0] is True
    assert R.two_seed_rule(A, {0: (4.5, 'g'), 1: (4.75, 'g')})[0] is False
