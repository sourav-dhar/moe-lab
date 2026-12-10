import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))

import check_attribution  # noqa: E402
import check_no_removal  # noqa: E402
import check_numbers  # noqa: E402
import cost_guard  # noqa: E402
import make_manifest  # noqa: E402


def test_readme_numbers_match_results_and_there_are_at_least_30():
    import yaml
    claims = yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    assert len(claims) >= 30
    assert check_numbers.check() == []


def test_check_numbers_catches_a_wrong_readme_number(tmp_path, monkeypatch):
    monkeypatch.setattr(check_numbers, 'ROOT', tmp_path)
    (tmp_path / 'r.json').write_text(json.dumps({'a': {'v': [1.23456]}}))
    c = dict(id='x', text='1.2346', file='r.json', key='a.v.0', fmt='.4f')
    assert check_numbers.check('val 1.2346', [c]) == []
    assert 'does not contain' in check_numbers.check('val 1.2345', [c])[0]
    assert 'results give' in check_numbers.check('val 1.2345', [dict(c, text='1.2345')])[0]


def test_short_claims_must_match_inside_their_context(tmp_path, monkeypatch):
    monkeypatch.setattr(check_numbers, 'ROOT', tmp_path)
    (tmp_path / 'r.json').write_text(json.dumps({'n': 4}))
    c = dict(id='s', text='4', file='r.json', key='n', fmt='d')
    readme = '# T\n\n## A\nthe count is 4 here\n\n## B\nnothing\n\n## C\n| row one | 4 |\n| row two | 9 |\n'
    assert 'needs a `context`' in check_numbers.check(readme, [c])[0]
    assert check_numbers.check(readme, [dict(c, context='the count is 4')]) == []
    assert check_numbers.check(readme, [dict(c, context='## A')]) == []
    assert check_numbers.check(readme, [dict(c, context='| row one |')]) == []
    assert 'not found in context' in check_numbers.check(readme, [dict(c, context='## B')])[0]
    assert 'not found in context' in check_numbers.check(readme, [dict(c, context='| row two |')])[0]
    assert 'not found in context' in check_numbers.check(readme, [dict(c, context='the count is 44')])[0]
    assert check_numbers.check('x 4.000 y', [dict(c, text='4.000', fmt='.3f')]) == []   # long texts need no context


def test_manifest_flags_changes_and_removals_but_not_additions(tmp_path, monkeypatch):
    monkeypatch.setattr(make_manifest, 'ROOT', tmp_path)
    monkeypatch.setattr(make_manifest, 'MANIFEST', tmp_path / 'results' / 'MANIFEST.sha256')
    monkeypatch.setattr(make_manifest, 'DIRS', ('results/full',))
    d = tmp_path / 'results' / 'full'
    d.mkdir(parents=True)
    (d / 'a.json').write_text('1')
    make_manifest.write()
    (d / 'new.json').write_text('2')
    assert make_manifest.verify() == []
    (d / 'a.json').write_text('changed')
    assert make_manifest.verify() == ['modified: results/full/a.json']
    (d / 'a.json').unlink()
    assert make_manifest.verify() == ['removed: results/full/a.json']
    with pytest.raises(SystemExit):
        make_manifest.write()


def test_no_removal_detects_lost_headings_images_and_findings():
    md = '# T\n## A\n<img src="figures/a.png">\n![x](figures/b.png)\n'
    js = '  return {\n    seam(c, R) {\n    },\n    grow(c, R) {\n    }\n'
    assert check_no_removal.removed((md, js), (md + '## B\n', js)) == {}
    gone = check_no_removal.removed((md, js), ('# T\n![x](figures/b.png)\n', js.replace('grow', 'other')))
    assert gone == {'headings': ['## A'], 'images': ['figures/a.png'], 'findings': ['grow']}


def test_attribution_guard():
    assert check_attribution.offending('feat(moe): add thing\n\nbody') == []
    assert check_attribution.offending('x\n\nCo-Authored-By: someone') != []
    assert check_attribution.offending('Generated with a tool') != []
    assert check_attribution.offending('# Co-authored-by in a git comment line') == []
    assert check_attribution.offending('use the gpt2 tokenizer') == []


def test_cost_guard_formula_and_nearest_result():
    assert cost_guard.estimate_usd(50_000_000, 50_000) == pytest.approx(50e6 / 5e4 * 3.95 / 3600 * 1.3)
    moe = dict(ffn='moe', n_experts=64, top_k=8, d_expert=128)
    res = [(dict(ffn='dense'), 350_000), (dict(moe, balance='bias'), 60_000)]
    assert cost_guard.closest_tok_per_s(dict(moe, balance='bias'), res) == 60_000
    assert cost_guard.closest_tok_per_s(dict(ffn='dense'), res) == 350_000
    assert cost_guard.closest_tok_per_s(moe, []) == 50_000


def test_cost_guard_refuses_a_reused_name_and_a_big_run(capsys):
    assert cost_guard.main(['bal-aux']) == 1
    assert 'already has a result' in capsys.readouterr().out
    assert cost_guard.main(['nonexistent-run']) == 1


def test_notebooks_are_valid_and_match_their_cell_sources():
    import check_notebooks
    assert check_notebooks.problems() == []


def test_check_numbers_pinned_list_ignores_new_runs(tmp_path):
    """A claim about the original study must not change when later runs add result files."""
    import json
    import sys
    sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'tools'))
    import check_numbers
    for i, cost in enumerate([1.0, 2.0, 4.0]):
        (tmp_path / f'run_{i}.json').write_text(json.dumps({'cost_usd': cost}))
    (tmp_path / 'LIST.txt').write_text('\n'.join(f'run_{i}.json' for i in range(2)))
    old_root = check_numbers.ROOT
    check_numbers.ROOT = tmp_path
    try:
        c = {'list_file': 'LIST.txt', 'key': 'cost_usd', 'agg': 'sum', 'fmt': '.2f'}
        assert check_numbers.value(c) == 3.0                    # the third file is not in the pinned list
        assert check_numbers.value({**c, 'agg': 'count'}) == 2
    finally:
        check_numbers.ROOT = old_root
