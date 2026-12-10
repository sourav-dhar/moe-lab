# Seed wave summary

Welch 95% CI of arm minus baseline; effect: excludes 0; no effect larger than 0.05: inside [-0.05, +0.05]; else inconclusive.

GPUs seen: NVIDIA H100 80GB HBM3, NVIDIA H200.

| arm | baseline | seeds (arm/base) | mean delta | 95% CI | verdict | two-seed rule (dval s0, s1) |
|---|---|---|---|---|---|---|
| rt-group-g8-m4 | bal-bias | 5/5 | +0.036 | [-0.005, +0.076] | inconclusive | does not pass (+0.096, +0.057) |
| rt-hash | bal-bias | 5/5 | +0.045 | [+0.010, +0.080] | effect | does not pass (+0.070, +0.045) |
| rt-sinkhorn | bal-bias | 2/5 |  |  | not run | does not pass (+0.109, +0.067) |
| shared-rs1 | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.024, -0.089) |
| shared-rs2.5 | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.055, -0.105) |
| df-1 | bal-bias-seq | 5/5 | -0.088 | [-0.125, -0.051] | effect | does not pass (-0.078, -0.129) |
| df-3 | bal-bias-seq | 5/5 | +0.009 | [-0.087, +0.106] | inconclusive | does not pass (-0.065, -0.088) |
| df-alt | bal-bias-seq | 2/5 |  |  | not run | does not pass (-0.051, -0.075) |
| gran-256x32 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.091, +0.022) |
| gran-128x64 | bal-bias-seq | 2/5 |  |  | not run | does not pass (+0.028, +0.067) |
