from moelab import arms, experiments
from moelab.train import full_cfg
from moelab.arms.muon import runs, waves


def test_arms_differ_from_the_adamw_baseline_only_in_optimizer_and_lr():
    allr = experiments.all_runs()
    for n, cfg in runs().items():
        base = allr['bal-bias-seq' + ('-s1' if n.endswith('-s1') else '')]
        base, cfg = full_cfg(base.get('cfg', base)), full_cfg(cfg.get('cfg', cfg))
        diff = {k for k in set(base) | set(cfg) if base.get(k) != cfg.get(k)}
        assert diff <= {'name', 'optimizer', 'lr', 'save'}, diff
        assert cfg['optimizer'] == 'muon'


def test_four_arms_in_the_muon_wave_and_registered():
    assert sorted(waves()['muon']) == ['opt-muon', 'opt-muon-lr1e-3', 'opt-muon-lr1e-3-s1', 'opt-muon-s1']
    assert set(runs()) <= set(experiments.all_runs()) and 'muon' in arms.waves()
