import json

from tools import dispatch_report as rep


def _row(step, **kw):
    r = dict(E=16, backend='loop', routing='balanced', cf=0.0, recompute=False, status='ok', step_ms=step,
             tok_per_s=32768 / step * 1e3, peak_gib=1.0, dropped_share=0.0, maxvio=0.0, padding_factor=1.0)
    r.update(kw)
    return r


def test_load_groups_repeats_and_dedups_unavailable(tmp_path):
    p = tmp_path / 'r.jsonl'
    rows = [_row(10.0), _row(10.2), _row(9.9),
            dict(E=64, backend='gmm', routing='collapsed', cf=0.0, recompute=False, status='unavailable_hang'),
            dict(E=64, backend='gmm', routing='collapsed', cf=0.0, recompute=False, status='unavailable_hang'),
            {'status': 'header', 'gpu': 'X'}]
    p.write_text('\n'.join(json.dumps(r) for r in rows))
    cells, bad, header = rep.load(p)
    assert header['gpu'] == 'X'
    assert cells[(16, 'loop', 'balanced', 0.0, False)]['step_ms'] == [10.0, 10.2, 9.9]
    assert list(bad.values()) == ['unavailable_hang']


def test_compare_flags_noise():
    a, b = [10.0, 10.2, 9.9], [10.1, 10.3, 10.0]
    assert rep.verdict(a, b) == 'within noise'
    assert rep.verdict([10.0, 10.1, 10.0], [20.0, 20.1, 20.0]) == 'B slower'
