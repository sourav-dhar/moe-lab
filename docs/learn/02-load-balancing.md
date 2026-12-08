# Load balancing: auxiliary loss versus bias

*Primer.*

## The idea in one paragraph

A router trained alone drifts toward a few favourite experts: they get more tokens, so they learn faster, so the router likes them more. The rest starve ("dead experts") and the model wastes the capacity it paid for. There are two standard cures. An **auxiliary loss** adds a penalty to the training loss whenever load is uneven. The **bias method** (also called *auxiliary-loss-free*) leaves the loss alone and, after every step, nudges a per-expert bias up for under-used experts and down for over-used ones.

## How it works

Let $T_i$ be the tokens sent to expert $i$, $f_i=T_i/(kN)$ the fraction of assignments it gets, and $P_i$ the mean router probability for it.

- Switch auxiliary loss: $L_{aux}=\alpha\,E\sum_i f_iP_i$. It equals $\alpha$ when everything is uniform and grows when high load meets high probability.
- Bias update after each step: $b_i \leftarrow b_i+\gamma\cdot\text{sign}(\bar T-T_i)$, with $\bar T$ the mean load and $\gamma$ the step.
- Imbalance metric, used everywhere in this repo: $\text{MaxVio}=(\max_iT_i-\bar T)/\bar T$.

Worked example (verified), $E=4$: loads $T=[40,30,20,10]$ give $\bar T=25$ and $\text{MaxVio}=0.6$. With $f=P=[0.4,0.3,0.2,0.1]$, $E\sum f_iP_i=1.2$; uniform gives 1.0; total collapse with $f=[1,0,0,0]$, $P=[0.7,0.1,0.1,0.1]$ gives 2.8 (collapse makes the penalty large, which is the gradient that pushes back). One bias step with $\gamma=0.001$ moves the four biases by $[-0.001,-0.001,+0.001,+0.001]$.

Other balancers (global-batch scope, quantile, linear update, Sinkhorn, expert choice, hash) are separate pages; see the [index](README.md).

## Why it might help and when it fails

Balance is a speed problem before a quality problem. In README section 3 an unbalanced softmax router left 246 of 768 experts dead and ran at 47,650 tokens/s against 103,000 to 137,000 balanced, yet its loss stayed inside the seed noise at 30M tokens. The failure modes of each cure: an auxiliary loss pulls on the language-modelling objective (too strong costs quality), and a bias with too large a step over-steers (here $\gamma=10^{-2}$ cost +0.13 to +0.18 against $10^{-3}$). The handbook adds that the right bias step depends on the number of experts: 1e-3 gets coarse above 128 experts (digest 02, section 3.3).

## What moe-lab tests

Fields: `balance` (`none`, `aux`, `bias`), `aux_alpha`, `aux_scope`, `seq_aux`, `bias_gamma`, `z_loss`, `capacity_factor`. Seventeen arms already ran (`bal-*`, README section 3). New studies: global-batch scope [#8](https://github.com/sourav-dhar/moe-lab/issues/8), the balancer shootout [#20](https://github.com/sourav-dhar/moe-lab/issues/20), and the cost of imbalance on real GPUs [#25](https://github.com/sourav-dhar/moe-lab/issues/25).

## How to read the result

Read MaxVio and dead experts, not the auxiliary-loss value: a flat router can show a perfect aux loss with skewed load (handbook, 3.3). Mechanism changes count at 2x on both seeds; loss changes need $|\Delta|>0.09$ on both seeds.

## Status

Primer; arms already run (results in the main README).

## Read further

- Switch Transformers [2101.03961](https://arxiv.org/abs/2101.03961); Auxiliary-loss-free balancing, DeepSeek [2408.15664](https://arxiv.org/abs/2408.15664) (papers in [`papers/deepseek/INDEX.md`](../../papers/deepseek/INDEX.md)); DeepSeek-V3 [2412.19437](https://arxiv.org/abs/2412.19437); Demons in the Detail [2501.11873](https://arxiv.org/abs/2501.11873).
- Handbook section 3.3 "Load balancing". Library: [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
