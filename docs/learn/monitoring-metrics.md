# Monitoring metrics

*Study [#23](https://github.com/sourav-dhar/moe-lab/issues/23). Part of the [technique guide](README.md).*

## The idea in one paragraph

Loss alone hides MoE failures: routing can collapse or an expert can die while the loss stays flat. The handbook lists what to log instead, and this study adds the missing ones to the training loop without slowing it (no host synchronisation).

## How it works

Examples from the issue: per-layer MaxVio at micro-batch and per-sequence scope; statistics of the selected weights (max, entropy, Max1/Max2 (largest over second-largest selected weight), top-k mass, mixture RMS); parameter norm; fraction of zero gradients; shared/routed norm ratio; fp32-versus-bf16 router flip rate; a non-finite-gradient guard. Each metric gets a test on a synthetic example with a known value.

Example (verified): loads $[40,30,20,10]$ have mean 25 and MaxVio 0.6.

## Why it might help and when it fails

Quiet failures (routing collapse, dead or rogue experts) look like a flat loss, not a spike (handbook 3.6): MaxVio detects collapse, min expert norm over median detects dead experts, max over median detects rogue ones. The cost is bookkeeping and the risk of a metric that forces a GPU-to-host sync.

## What moe-lab tests

Metrics are added to buffers in `moe.py` and `train.py`, no arms; they appear in logs and are exported to the page. Study [#23](https://github.com/sourav-dhar/moe-lab/issues/23). The metrics feed the debugging index.

## How to read the result

A metric passes its test when it equals a hand-computed value on a synthetic input. There is no loss verdict.

Pass rule (all studies): a loss difference counts only if |Δval| > 0.09 and both seeds agree in sign (seed noise at 30M tokens is 0.03 to 0.09); a mechanism metric (MaxVio, dead experts, GPUs per token, …) counts if it changes at least 2× on both seeds; anything else is reported as *inconclusive*.

## Status

**Not run yet ([open issue #23](https://github.com/sourav-dhar/moe-lab/issues/23); help wanted).** No code or results yet; this page is the pre-registration of what will be tested. To be updated with the results PR.

## Read further

- [Hugging Face MoE handbook](https://huggingface.co/spaces/huggingface/moe-blogpost) section 3.0 and appendix A.1 to A.2; digest [`05_appendix_monitoring_debugging.md`](../../references/hf-moe-blogpost-digest/05_appendix_monitoring_debugging.md).
- Papers: local library in [`papers/moe/INDEX.md`](../../papers/moe/INDEX.md).
