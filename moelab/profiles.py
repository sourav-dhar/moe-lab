"""Three sizes of the same study.

    full   the reported runs: the 21M-active GPT, 50M dense tokens + 50M continuation tokens, Modal A100
    colab  the same experiments at a fifth of the tokens, so the main comparisons fit a free Colab session
    ci     2 layers x 32 wide, vocab 512, 20 steps on stub token files (the test suite)
    quick  a 2-layer, 64-wide model on ~1M tokens; every code path runs on a CPU in minutes (smoke test)

Token amounts in experiments.py are written for the full profile and multiplied by ``scale``.
"""
from .store import profile

_FULL = dict(scale=1.0, base=dict(), data=dict(train_tokens=105_000_000, val_tokens=2_000_000))

_COLAB = dict(scale=0.2, base=dict(eval_every=1_000_000, warmup=500_000, rewarm=250_000),
              data=dict(train_tokens=21_000_000, val_tokens=2_000_000))

_QUICK = dict(scale=0.01, base=dict(n_layer=2, width=64, n_head=4, seq=128, batch=8, d_ff=256, d_expert=32,
                                    warmup=20_000, rewarm=10_000, eval_every=100_000, eval_tokens=16_384,
                                    final_eval_tokens=32_768, eval_batch=8, log_every=5, samples=False),
              data=dict(train_tokens=1_100_000, val_tokens=100_000))

# ci: what the test suite trains on stub token files: 20 steps of 4 x 64 tokens, in a couple of seconds on a CPU
_CI = dict(scale=0.0001, base=dict(n_layer=2, width=32, n_head=4, seq=64, batch=4, d_ff=64, d_expert=8, vocab=512,
                                   n_experts=16, top_k=4, tokens=5_120, horizon=5_120, warmup=512, rewarm=256,
                                   eval_every=2_560, eval_tokens=512, final_eval_tokens=1_024, eval_batch=4,
                                   log_every=5, samples=False),
           data=dict(train_tokens=200_000, val_tokens=20_000))

PROFILES = {'full': _FULL, 'colab': _COLAB, 'quick': _QUICK, 'smoke': _QUICK, 'ci': _CI}


def P():
    return PROFILES[profile()]
