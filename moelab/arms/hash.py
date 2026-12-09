"""Hash routing (Hash Layers, 2106.04426): expert choice is a fixed function of the token id."""
from ..experiments import _bal


def runs():
    h = dict(router='hash', balance='none', seq_aux=0.0)
    return {'rt-hash': _bal('rt-hash', **h), 'rt-hash-s1': _bal('rt-hash-s1', **h, seed=1, hash_seed=1)}


def waves():
    return {'hash': ['rt-hash', 'rt-hash-s1']}
