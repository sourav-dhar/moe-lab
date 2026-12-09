"""docs/phase2.json (the numbers quoted in README Part II and drawn on the companion page) equals the source results."""
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import export_phase2  # noqa: E402

J = lambda p: json.loads((ROOT / p).read_text())  # noqa: E731


@pytest.fixture(scope='module')
def P():
    return J('docs/phase2.json')


def test_committed_files_are_fresh():
    data = export_phase2.build()
    assert json.loads(json.dumps(data)) == J('docs/phase2.json')
    js = (ROOT / 'docs' / 'phase2.js').read_text()
    assert json.loads(js[len('window.MOELAB_P2 = '):].rstrip().rstrip(';')) == J('docs/phase2.json')


def test_training_values_equal_the_run_files(P):
    for study, arm, n0, n1, base in [('group', 'm2', 'rt-group-g8-m2', 'rt-group-g8-m2-s1', ('bal-bias', 'bal-bias-s1')),
                                     ('gran', 'e256', 'gran-256x32', 'gran-256x32-s1', ('bal-bias-seq', 'bal-bias-seq-s1')),
                                     ('hash', 'hash', 'rt-hash', 'rt-hash-s1', ('bal-bias', 'bal-bias-s1'))]:
        for i, n in enumerate((n0, n1)):
            r = J(f'results/full/run_{n}.json')
            b = J(f'results/full/run_{base[i]}.json')
            s = P['train'][study]['arms'][arm]
            assert s['seeds'][i]['val'] == pytest.approx(r['final_val'], abs=1e-6)
            assert s['seeds'][i]['maxvio'] == pytest.approx(np.mean(r['curve']['maxvio'][-20:]), abs=1e-6)
            assert s['seeds'][i]['gpu'] == r['gpu']
            assert s['dval'][i] == pytest.approx(r['final_val'] - b['final_val'], abs=2e-6)
            assert P['train'][study]['baseline']['seeds'][i]['val'] == pytest.approx(b['final_val'], abs=1e-6)


def test_pass_rule_verdicts(P):
    assert export_phase2.loss_verdict(0.1, 0.2) == 'loses'
    assert export_phase2.loss_verdict(-0.1, -0.2) == 'wins'
    assert export_phase2.loss_verdict(0.2, -0.2) == 'inconclusive'
    assert export_phase2.loss_verdict(0.2, 0.05) == 'inconclusive'
    assert P['train']['group']['arms']['m1']['loss_verdict'] == 'loses'
    assert P['train']['gran']['arms']['e8']['loss_verdict'] == 'loses'
    assert P['train']['shared']['arms']['rs2p5']['loss_verdict'] == 'inconclusive'
    assert export_phase2.mech([2, 2], [1, 1])['counts'] and not export_phase2.mech([2, 2], [1, 1.5])['counts']


def test_ep_values_equal_the_benchmark_file(P):
    d = J('results/ep/bench_h100x8.json')
    for sh in ('tier0', 'large'):
        for e in (1, 2, 4, 8):
            r = [x for x in d['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap'], x['backend']) == (sh, e, 'collapsed', False, 'bmm')][0]
            got = P['ep']['rows'][f'{sh}_ep{e}_collapsed']
            assert got['step_ms'] == pytest.approx(r['step_ms'], abs=1e-5)
            assert got['a2a_bwd'] == pytest.approx(r['breakdown_ms']['a2a_bwd'], abs=1e-5)
    v2 = J('results/ep/overlap_v2_h100x8.json')
    off = [x['step_ms'] for x in v2['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap']) == ('large', 8, 'even', False)]
    on = [x['step_ms'] for x in v2['runs'] if (x['shape'], x['ep'], x['routing'], x['overlap']) == ('large', 8, 'even', True)]
    assert len(off) == len(on) == 3
    assert P['ep']['overlap_v2']['large_ep8']['ratio'] == pytest.approx(statistics.median(on) / statistics.median(off), abs=1e-6)
    assert P['ep']['overlap_v2_slower'] == dict(pairs=12, slower=12)


def test_ep_cost_is_container_seconds_times_gpus_times_rate(P):
    m = J('results/ep/bench_h100x8.json')['meta']
    assert P['ep']['cost']['files']['bench_h100x8'] == pytest.approx(m['container_wall_s'] * m['world'] * m['price_per_gpu_hour'] / 3600, abs=1e-5)


def test_study_values_equal_the_study_files(P):
    e = J('results/studies/ep_bal-bias_v2.json')['result']['8']
    assert P['studies']['placement']['bal-bias']['8']['greedy']['same_mean'] == pytest.approx(e['greedy']['summary']['same_mean'], abs=1e-6)
    k = J('results/studies/k_bal-bias_v2.json')['grid']['renorm']
    assert P['studies']['k']['bal-bias']['delta']['4'] == pytest.approx(k['4'] - k['8'], abs=1e-6)
    q = J('results/studies/quant_bal-bias_v2.json')
    assert P['studies']['quant']['bal-bias']['delta']['int4/experts'] == pytest.approx(q['loss']['int4/experts'] - q['baseline'], abs=1e-6)
    f = J('results/studies/flips_bal-bias_v2.json')['variants']['bf16_router']
    assert P['studies']['flips']['bal-bias']['flip']['bf16_router'] == pytest.approx(f['flip_mean'], abs=1e-6)


def test_cost_counts_only_runs_outside_the_original_study(P):
    orig = {Path(x).stem for x in (ROOT / 'results' / 'ORIGINAL_STUDY.txt').read_text().split()}
    new = [p for p in (ROOT / 'results' / 'full').glob('run_*.json') if p.stem not in orig]
    assert P['cost']['runs'] == len(new)
    assert P['cost']['cost_usd'] == pytest.approx(sum(json.loads(p.read_text())['cost_usd'] for p in new), abs=1e-5)


def test_readme_quotes_at_least_forty_phase2_numbers_from_the_derived_file():
    import yaml
    claims = yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    assert sum(c.get('file') == 'docs/phase2.json' for c in claims) >= 40


def test_companion_page_keeps_every_old_section_and_adds_part_ii():
    html = (ROOT / 'docs' / 'index.html').read_text()
    for sec in ('seam', 'balance', 'grow', 'inside', 'place', 'claims', 'guide', 'part2'):
        assert f'<section id="{sec}"' in html
    assert '<script src="phase2.js"></script>' in html and html.index('phase2.js') < html.index('app.js')
    assert 'href="#guide"' in html.split('id="part2"')[1]


def _readme():
    return (ROOT / 'README.md').read_text(encoding='utf-8')


def _sections(text):
    """README split on '## ' and '### ' headings: {heading: body}."""
    import re
    parts = re.split(r'^(#{2,3} .*)$', text, flags=re.M)
    return {parts[i].lstrip('# ').strip(): parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def _nums(s):
    import re
    return re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?', s.replace('−', '-'))


def test_readme_scoreboard_rows_match_the_derived_scoreboard(P):
    sec = _sections(_readme())['Scoreboard']
    rows = [[c.strip() for c in ln.strip().strip('|').split('|')] for ln in sec.splitlines()
            if ln.startswith('|') and not ln.startswith('|---') and not ln.startswith('| Question')]
    assert len(rows) == len(P['scoreboard'])
    for got, want in zip(rows, P['scoreboard']):
        assert got[0] == want['question']
        assert got[1] == want['issue']
        assert got[2].replace('*', '') == want['verdict'], want['question']
        # every exported headline number appears in the README row (wording and order may differ, e.g. '+4%' is spelled out)
        from collections import Counter
        missing = Counter(_nums(want['headline'])) - Counter(_nums(got[3]))
        assert not missing, (want['question'], got[3], want['headline'])


def test_each_phase2_claim_text_sits_in_its_own_section():
    import yaml
    own = [('train.gb', ['Global-batch balancing (#8)']), ('train.group', ['Group-limited routing (#9)']), ('train.hash', ['Hash routing (#10)']),
           ('train.gran', ['Expert granularity (#17)']), ('train.shared', ['Shared experts (#18)']), ('train.densefirst', ['Dense-first layers (#19)']),
           ('ep.', ['Real expert parallelism: measured vs simulated', 'What it cost']), ('studies.', ['Placement and serving studies (#26, #27)']),
           ('cost.', ['What it cost'])]
    secs = _sections(_readme())
    claims = yaml.safe_load((ROOT / 'docs' / 'claims.yaml').read_text())['claims']
    bad = []
    for c in claims:
        if c.get('file') != 'docs/phase2.json':
            continue
        names = next(n for k, n in own if c['key'].startswith(k))
        names = names + ['Scoreboard', 'Honest limitations']
        if not any(c['text'] in secs[n] for n in names):
            bad.append((c['id'], c['text'], names[0]))
    assert not bad, bad[:10]
