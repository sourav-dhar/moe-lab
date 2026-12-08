import torch

from moelab import profiles, store, train


def test_ci_profile_is_tiny_and_valid():
    b = profiles.PROFILES['ci']['base']
    assert (b['n_layer'], b['width'], b['seq'], b['vocab']) == (2, 32, 64, 512)
    assert b['tokens'] // (b['batch'] * b['seq']) == 20
    assert set(b) <= set(train.DEFAULTS)


def test_ci_profile_selected_by_env(monkeypatch):
    monkeypatch.setenv('MOELAB_PROFILE', 'ci')
    assert store.profile() == 'ci' and profiles.P() is profiles.PROFILES['ci']


def test_default_vocab_keeps_every_existing_number():
    assert train.DEFAULTS['vocab'] == 50304
    c = train.full_cfg({})
    assert train.model_cfg(c).vocab == 50304
    for r in ({}, {'ffn': 'moe'}):
        with torch.device('meta'):
            from moelab.model import GPT, ModelCfg
            a = GPT(train.model_cfg(train.full_cfg(r))).counts()
            b = GPT(ModelCfg(ffn=r.get('ffn', 'dense'), moe=train.model_cfg(train.full_cfg(r)).moe)).counts()
        assert a == b


def test_vocab_key_changes_embedding_only():
    with torch.device('meta'):
        from moelab.model import GPT
        a = GPT(train.model_cfg(train.full_cfg({'vocab': 512}))).counts()
    assert a['embedding'] == 512 * 384
