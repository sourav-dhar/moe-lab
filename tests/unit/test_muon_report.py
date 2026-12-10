import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('muon_report', Path(__file__).resolve().parents[2] / 'tools' / 'muon_report.py')
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def test_verdict_rule():
    assert mr.verdict([-0.31, -0.34], [1.7, 1.6]) == ('pass', 'inconclusive')
    assert mr.verdict([-0.31, 0.2], [2.5, 2.0]) == ('inconclusive', 'pass')
    assert mr.verdict([-0.05, -0.2], [0.4, 0.5]) == ('inconclusive', 'pass')
