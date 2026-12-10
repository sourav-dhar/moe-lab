# Adding a technique

A technique is one file, `moelab/arms/<name>.py`. Every module there may define `runs()` (`{run_name: run_dict}`) and `waves()` (`{wave: [run_name]}`); `tools/modal_app.WAVES` merges the waves automatically. Run names must be unique repo-wide.

## Recipe (tests first)

1. Write `tests/unit/test_<name>.py` that fails: the arm names exist, are unique, belong to the wave, and set the config fields you expect.
2. If the technique needs new model code, put it in `moelab/` with its own unit tests (shape, causality, CPU, tiny sizes) before any GPU spend.
3. Add `moelab/arms/<name>.py` until the tests pass. Reuse `_bal` for the 30M-token recipe; add a seed-1 twin (`-s1`) for every arm.
4. `python skills/moe-lab/scripts/list-studies.py` shows the new wave; `replicate.sh <wave> --dry-run` shows its plan and cost.
5. Add the learn page and, after running, apply the pass rule.

## Worked toy example (this code is executed by `tests/unit/test_skill.py`)

```python
from moelab.experiments import _bal


def runs():
    h = dict(router='hash', balance='none', seq_aux=0.0)
    return {'toy-hash': _bal('toy-hash', **h), 'toy-hash-s1': _bal('toy-hash-s1', **h, seed=1)}


def waves():
    return {'toy': ['toy-hash', 'toy-hash-s1']}
```

Its test, written first:

```python
def test_toy_arm(toy_module):
    assert set(toy_module.runs()) == {'toy-hash', 'toy-hash-s1'}
    assert toy_module.waves() == {'toy': ['toy-hash', 'toy-hash-s1']}
    assert toy_module.runs()['toy-hash-s1']['seed'] == 1
```
