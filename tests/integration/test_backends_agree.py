import pytest
import torch

from moelab.moe import MoE, MoECfg

pytestmark = pytest.mark.integration


def make(backend, **kw):
    torch.manual_seed(0)
    base = dict(n_experts=8, top_k=2, d_expert=8, backend=backend, balance='aux', router_init=0.1)
    base.update(kw)
    return MoE(16, MoECfg(**base), 1)


@pytest.mark.parametrize('extra', [dict(), dict(capacity_factor=1.0), dict(d_shared=8)])
def test_loop_and_bmm_agree_in_forward_and_backward(f64, extra):
    a, b = make('loop', **extra), make('bmm', **extra)
    b.load_state_dict(a.state_dict())
    x = torch.randn(2, 12, 16)
    xa, xb = x.clone().requires_grad_(), x.clone().requires_grad_()
    ya, yb = a(xa), b(xb)
    torch.testing.assert_close(ya, yb, atol=1e-10, rtol=1e-10)
    ya.square().sum().backward()
    yb.square().sum().backward()
    torch.testing.assert_close(xa.grad, xb.grad, atol=1e-10, rtol=1e-10)
    for (n, pa), (_, pb) in zip(a.named_parameters(), b.named_parameters()):
        if pa.grad is None:
            assert pb.grad is None, n
        else:
            torch.testing.assert_close(pa.grad, pb.grad, atol=1e-9, rtol=1e-9)
