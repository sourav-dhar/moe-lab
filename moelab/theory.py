"""The parameter, FLOP and memory arithmetic as functions, so the tests can check every number it prints and the notebooks can
apply the same formulas to the model trained here.

    counts(shape)            total / active parameters (Qwen3 report)
    capacity(...)            expert capacity
    switch_aux(...)          the auxiliary loss at the even and the collapsed extreme (Switch)
    combinations(E, k)       number of expert groups a token can use (DeepSeekMoE)
    all_to_all_bytes(...)    dispatch + combine traffic of one sequence (DeepSeek-V3)
    ep_memory(...)           per-GPU training memory under expert parallelism + ZeRO-1
    maxvio(load)             maximum violation (DeepSeek-V3)
"""
from __future__ import annotations

import math

GiB = 2 ** 30

QWEN3_30B_A3B = dict(layers=48, hidden=2048, q_heads=32, kv_heads=4, head_dim=128, experts=128, top_k=8,
                     d_expert=768, vocab=151936, shared=0, tied=False)


def counts(s=QWEN3_30B_A3B):
    d, L = s['hidden'], s['layers']
    attn = d * s['q_heads'] * s['head_dim'] * 2 + d * s['kv_heads'] * s['head_dim'] * 2   # q, o and k, v
    expert = 3 * d * s['d_expert']
    router = d * s['experts']
    shared = 3 * d * s['shared'] if s['shared'] else 0
    emb = s['vocab'] * d * (1 if s['tied'] else 2)
    total = L * (attn + expert * s['experts'] + router + shared) + emb
    active_layer = attn + expert * s['top_k'] + router + shared
    active = L * active_layer + emb
    return {'attention_layer': attn, 'expert': expert, 'experts_layer': expert * s['experts'], 'router': router,
            'embeddings': emb, 'total': total, 'active_layer': active_layer, 'active': active,
            'dense_parts': total - L * expert * s['experts'],
            'train_state_gib': total * 16 / GiB, 'flops_per_token': 6 * active}


def capacity(tokens, k, experts, factor):
    return math.floor(tokens * k / experts * factor)


def switch_aux(alpha, E, collapsed=False):
    s = 1.0 if collapsed else 1.0 / E          # sum_i f_i P_i
    return alpha * E * s


def combinations(E, k):
    return math.comb(E, k)


def all_to_all_bytes(tokens, k, d, gpus, layers, bytes_per=2, backward=True):
    per_token = k * d * bytes_per
    return 2 * per_token * tokens * (gpus - 1) / gpus * layers * (2 if backward else 1)


def ep_memory(s=QWEN3_30B_A3B, ep=8, dp=8, seq=8192, act_bytes=34):
    c = counts(s)
    experts_total = c['total'] - c['dense_parts']
    expert_state = experts_total / ep * 16
    dense_state = c['dense_parts'] * (4 + 12 / dp)
    act = seq * s['hidden'] * act_bytes * s['layers']
    return {'experts_gib': expert_state / GiB, 'dense_gib': dense_state / GiB,
            'state_gib': (expert_state + dense_state) / GiB, 'activations_gib': act / GiB,
            'total_gib': (expert_state + dense_state + act) / GiB}


def maxvio(load):
    m = sum(load) / len(load)
    return (max(load) - m) / m
