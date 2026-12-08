import json

import pytest
import torch

from moelab import store, train
from moelab.data import Windows, data_dir

pytestmark = pytest.mark.integration


@pytest.mark.parametrize('ffn', ['dense', 'moe'])
def test_train_20_steps_then_checkpoint_roundtrip(ci_env, f32, ci_cfg, ffn):
    extra = dict(ffn='moe', n_experts=16, top_k=4) if ffn == 'moe' else {}
    cfg = ci_cfg(name=f'rt-{ffn}', save=f'rt-{ffn}', **extra)
    out = train.run(cfg, verbose=False)
    assert out['steps'] == 20 and not out['diverged']
    assert out['final_val'] == out['final_val'] and out['final_val'] < 8   # ln(512) = 6.24 at chance

    dev = torch.device('cpu')
    model, c = train.load_ckpt(f'rt-{ffn}', dev)
    val = Windows(data_dir() / 'val.bin', c['seq'], seed=99)
    again = train.evaluate(model, val, c, dev, c['final_eval_tokens'])
    assert again == pytest.approx(out['final_val'], abs=1e-4)
    model2, _ = train.load_ckpt(f'rt-{ffn}', dev)
    assert again == train.evaluate(model2, val, c, dev, c['final_eval_tokens'])   # identical, not just close
    store.save(f'run_rt-{ffn}', out)
    assert json.loads(store.path(f'run_rt-{ffn}').read_text())['steps'] == 20
