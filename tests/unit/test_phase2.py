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
    # data.js and phase2.js are loaded after first paint by editorial.js, which starts app.js's charts once they have arrived
    ed = (ROOT / 'docs' / 'editorial.js').read_text()
    assert '<script src="app.js" defer></script>' in html and "'phase2.js'" in ed and ed.index("'data.js'") < ed.index("'phase2.js'")
    assert 'MOELAB_START' in ed and 'MOELAB_START' in (ROOT / 'docs' / 'app.js').read_text()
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
           ('cost.', ['What it cost']), ('shootout.', ['Balancer shootout (#20)']), ('muon.', ['Muon against AdamW (#22)']),
           ('dispatch.', ['Dispatch backends and capacity factor (#28)']), ('public.', ['Public models (#30)'])]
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


# ---------------------------------------------------------------- phase-2b: shootout, Muon, dispatch, public models
def test_shootout_equals_the_shootout_report(P):
    rep = J('results/studies/shootout.json')
    for n, r in rep['rows'].items():
        if n == 'sh-forced-even':
            got = P['shootout']['forced_even']
        elif n.startswith('bal-'):
            b = n[:-3] if n.endswith('-s1') else n
            got = P['shootout']['baselines'][b]['seeds'][n.endswith('-s1')]
        else:
            a = n[:-3] if n.endswith('-s1') else n
            got = P['shootout']['arms'][a]['seeds'][n.endswith('-s1')]
        assert got['val'] == pytest.approx(r['val'], abs=1e-6) and got['maxvio'] == pytest.approx(r['maxvio'], abs=1e-6)
        assert got['dead_max_last20'] == r['dead_max_last20'] and got['dead'] == r['dead']
        if r['tok_s_vs_forced_even'] is None:
            assert got['tok_s_vs_forced_even'] is None
        else:
            assert got['tok_s_vs_forced_even'] == pytest.approx(r['tok_s_vs_forced_even'], abs=1e-6)
    assert P['shootout']['cost_usd'] == pytest.approx(rep['shootout_cost_usd'], abs=1e-3)
    for a, v in rep['verdicts'].items():
        for b, x in v.items():
            mine = P['shootout']['arms'][a]['vs'][b[3:]]
            assert mine['dval'] == pytest.approx(x['dval_seed0_seed1'], abs=1e-4)
            assert {'inconclusive': 'inconclusive', 'worse': 'loses', 'better': 'wins'}[x['loss_verdict']] == mine['loss_verdict']
            assert (x['mechanism_verdict'] == 'maxvio lower >=2x') == (mine['mechanism'] == 'lower')


def test_shootout_zloss_runs_are_on_another_gpu_model_so_no_throughput_ratio(P):
    z = P['shootout']['arms']['sh-zloss-softmax']
    assert all('H200' in s['gpu'] for s in z['seeds']) and all(s['tok_s_vs_forced_even'] is None for s in z['seeds'])
    assert P['shootout']['arms']['sh-zloss-softmax']['vs']['bal-bias']['loss_verdict'] == 'loses'
    assert P['shootout']['arms']['sh-quantile-lag']['vs']['bal-bias']['mechanism'] == 'lower'


def test_muon_equals_the_muon_summary_and_effect_sizes(P):
    m = J('results/full/muon_summary.json')
    for arm, k in (('opt-muon', 'lr2e-3'), ('opt-muon-lr1e-3', 'lr1e-3')):
        got = P['muon']['arms'][k]
        for i, sd in enumerate(('seed0', 'seed1')):
            x = m['arms'][arm]['seeds'][sd]
            assert got['dval'][i] == pytest.approx(x['dval'], abs=2e-6)
            assert got['seeds'][i]['maxvio'] == pytest.approx(x['muon']['maxvio_last20'], abs=1e-6)
            assert got['dead_max_last20'][i] == x['muon']['dead_max_last20']
            assert got['slowdown_pct'][i] == pytest.approx(x['slowdown_pct'], abs=1e-4)
        assert got['loss_verdict'] == 'wins' and not got['maxvio_mech']['counts']
    e = P['muon']['effect']
    assert e['seed_gap'] == pytest.approx(0.028334, abs=1e-6)
    assert e['over_seed_gap'][0] == pytest.approx(e['gain_min'] / e['seed_gap'], abs=1e-4)
    assert e['over_threshold'][1] == pytest.approx(e['gain_max'] / 0.09, abs=1e-4)
    assert P['muon']['cost_usd'] == pytest.approx(sum(J(f'results/full/run_{n}.json')['cost_usd'] for n in
                                                      ('opt-muon', 'opt-muon-s1', 'opt-muon-lr1e-3', 'opt-muon-lr1e-3-s1')), abs=1e-5)


def test_dispatch_equals_the_benchmark_rows(P):
    rows = [json.loads(x) for x in (ROOT / 'results' / 'dispatch' / 'run1.jsonl').read_text().splitlines()]

    def step(E, b, r, cf=0.0, rc=False):
        return statistics.median(x['step_ms'] for x in rows if x.get('status') == 'ok' and (x['E'], x['backend'], x['routing'], x['cf'], x['recompute']) == (E, b, r, cf, rc))
    d = P['dispatch']
    for E in (16, 64, 256):
        assert d['loop_over_bmm'][str(E)] == pytest.approx(step(E, 'loop', 'balanced') / step(E, 'bmm', 'balanced'), abs=1e-5)
    assert d['gmm_unavailable'] == [['collapsed', 64], ['collapsed', 256]]
    assert d['cf']['compared'] == 100 and d['cf']['nodrop']['cells'] == 63 and d['cf']['dropped'] == dict(cells=37, faster=31)
    assert d['recompute']['cells'] == 25 and d['recompute']['step_all_slower']
    assert d['cost_usd'] is None and d['container_wall_s'] == pytest.approx(281.079376, abs=1e-5)
    assert d['verify']['effective'] == ['gmm'] and d['verify']['within_5pct']


def test_public_models_equal_the_study_files(P):
    for name in ('olmoe', 'qwen4'):
        r = J(f'results/public/{name}/{name}_study.json')
        o = P['public'][name]
        assert o['base_nll'] == pytest.approx(r['base']['nll'], abs=1e-6)
        assert o['router']['maxvio_mean'] == pytest.approx(np.mean(r['A_router']['maxvio']), abs=1e-6)
        assert o['router']['dead_total'] == sum(r['A_router']['dead'])
        assert o['ep']['greedy']['mean'] == pytest.approx(r['C_ep']['greedy']['mean'], abs=1e-6)
        for row in o['prune']['rows'].values():
            res = r['D_prune']['results'][str(row['frac'])]
            assert row['reap'] == pytest.approx(res['reap']['delta_nll'], abs=1e-6)
            assert row['frequency'] == pytest.approx(res['frequency']['delta_nll'], abs=1e-6)
    q = P['public']['qwen4']
    assert q['ep']['slots_per_gpu'] == dict(greedy=32, rep_m_G=33, rep_m_2G=34)
    assert P['public']['olmoe']['ep']['slots_per_gpu'] == dict(greedy=8, rep_m_G=9, rep_m_2G=10)
    # the removed-routing-mass finding (recomputed from calibration_counts, A_router.counts and the REAP score)
    rm = q['prune']['rows']['p250']
    assert rm['removed']['frequency']['mass_held_mean'] < 0.02 < 0.09 < rm['removed']['reap']['mass_held_mean']
    assert rm['removed']['frequency']['near_dead_share'] > 0.7 > 0.3 > rm['removed']['reap']['near_dead_share']
    assert rm['overlap']['mean'] == pytest.approx(0.44, abs=0.01)
    # the verdict rule (below the lowest random seed by more than the random spread) on hand-made numbers
    assert P['public']['olmoe']['prune']['rows']['p250']['verdict']['frequency']['kind'] == 'loses'
    assert P['public']['olmoe']['prune']['rows']['p125']['verdict']['frequency']['margin'] < 3
    assert q['prune']['rows']['p250']['verdict']['frequency']['kind'] == 'wins'


def test_cost_groups_add_up_and_unrecorded_costs_stay_null(P):
    c = P['cost']
    assert sum(g['runs'] for g in c['by_group'].values()) == c['runs'] == 51
    assert sum(g['cost_usd'] for g in c['by_group'].values()) == pytest.approx(c['cost_usd'], abs=1e-5)
    assert all(j['cost_usd'] is None for j in c['jobs_without_recorded_cost'].values())
    assert c['h200_runs'] == 7


def test_scoreboard_is_ordered_by_issue_and_covers_the_new_studies(P):
    issues = [int(r['issue'][1:]) for r in P['scoreboard']]
    assert issues == sorted(issues)
    assert {'#20', '#22', '#28', '#30'} <= {r['issue'] for r in P['scoreboard']}
    assert all(r['verdict'] in ('wins', 'loses', 'inconclusive') for r in P['scoreboard'])
