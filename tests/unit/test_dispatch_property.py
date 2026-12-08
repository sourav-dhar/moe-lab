import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from moelab.moe import MoE, MoECfg


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(E=st.integers(2, 12), k=st.integers(1, 4), N=st.integers(1, 40), seed=st.integers(0, 10_000))
def test_sorted_dispatch_equals_per_expert_reference(f64, E, k, N, seed):
    k = min(k, E)
    torch.manual_seed(seed)
    m = MoE(8, MoECfg(n_experts=E, top_k=k, d_expert=4, backend='bmm', balance='aux', router_init=0.3), 1)
    x = torch.randn(1, N, 8)
    y = m(x)
    xf = x.reshape(N, 8)
    _, _, idx, w = m.route(xf)
    ref = torch.zeros_like(xf)
    for t in range(N):
        for j in range(k):
            e = int(idx[t, j])
            h = xf[t] @ m.w_gu[e]
            a, b = h.chunk(2, -1)
            ref[t] += w[t, j] * ((torch.nn.functional.silu(a) * b) @ m.w_d[e])
    torch.testing.assert_close(y.reshape(N, 8), ref, atol=1e-9, rtol=1e-9)
