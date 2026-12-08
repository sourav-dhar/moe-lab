"""Shared test helpers."""
import torch


def assert_causal(layer_or_model, x, t, atol=1e-9, seed=0):
    """Outputs at positions <= t must not change when inputs at positions > t are perturbed (eval mode).

    x is [B, T, ...]: float features or integer token ids.  Works for any module mapping x -> [B, T, ...]."""
    if hasattr(layer_or_model, 'eval'):
        layer_or_model.eval()
    g = torch.Generator().manual_seed(seed)
    x2 = x.clone()
    if x.is_floating_point():
        x2[:, t + 1:] = torch.randn(x2[:, t + 1:].shape, generator=g, dtype=x.dtype)
    else:
        hi = int(x.max()) + 1
        x2[:, t + 1:] = (x[:, t + 1:] + 1 + torch.randint(0, max(hi - 1, 1), x[:, t + 1:].shape, generator=g)) % hi
    assert not torch.equal(x, x2)
    with torch.no_grad():
        a, b = layer_or_model(x), layer_or_model(x2)
    assert torch.allclose(a[:, :t + 1], b[:, :t + 1], atol=atol), 'output at a position <= t depends on the future'
