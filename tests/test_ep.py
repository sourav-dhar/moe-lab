"""Real expert parallelism on CPU (gloo, float64): EP == single device to 1e-10.  python -m pytest -m ep tests"""
import os
import socket
import sys

import pytest
import torch.multiprocessing as mp

sys.path.insert(0, os.path.dirname(__file__))
import ep_cases  # noqa: E402

pytestmark = pytest.mark.ep


def _port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


@pytest.mark.parametrize('world', [2, 4])
def test_ep_equals_single_device(world):
    mp.spawn(ep_cases.worker, args=(world, _port()), nprocs=world, join=True)


def test_ep_helpers_single_process():
    from moelab import ep
    assert ep.expert_owner(5, 8, 2) == 1 and ep.expert_owner(3, 8, 2) == 0
    s = ep.split_sizes([0, 2, 1, 3, 0, 0, 4, 1], 4)
    assert s == [2, 4, 0, 5]
