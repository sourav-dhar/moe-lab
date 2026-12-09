| run | val | MaxVio (last 20 logs) | dead experts (last log / max of last 20) | tok/s | tok/s vs forced-even | peak GiB | GPU |
|---|---|---|---|---|---|---|---|
| bal-bias | 4.6067 | 1.215 | 1 / 6 | 62,802 | 0.33 | 55.2 | NVIDIA H100 80GB HBM3 |
| bal-bias-s1 | 4.5974 | 1.707 | 1 / 17 | 75,012 | 0.40 | 54.3 | NVIDIA H100 80GB HBM3 |
| bal-aux-1e-3 | 4.6393 | 0.947 | 0 / 0 | 132,935 | 0.70 | 58.7 | NVIDIA H100 80GB HBM3 |
| bal-aux-1e-3-s1 | 4.7265 | 0.790 | 0 / 1 | 122,341 | 0.65 | 57.2 | NVIDIA H100 80GB HBM3 |
| sh-quantile-lag | 4.6469 | 0.128 | 0 / 0 | 132,988 | 0.70 | 58.1 | NVIDIA H100 80GB HBM3 |
| sh-quantile-lag-s1 | 4.6294 | 0.151 | 0 / 0 | 133,091 | 0.70 | 58.2 | NVIDIA H100 80GB HBM3 |
| sh-quantile | 4.6105 | 0.009 | 0 / 0 | 111,237 | 0.59 | 40.1 | NVIDIA H100 80GB HBM3 |
| sh-quantile-s1 | 4.5868 | 0.006 | 0 / 0 | 111,667 | 0.59 | 39.4 | NVIDIA H100 80GB HBM3 |
| sh-quantile-ema | 4.6722 | 0.173 | 0 / 0 | 89,838 | 0.47 | 57.3 | NVIDIA H100 80GB HBM3 |
| sh-quantile-ema-s1 | 4.6399 | 0.181 | 0 / 0 | 86,007 | 0.45 | 58.1 | NVIDIA H100 80GB HBM3 |
| sh-linear-bias | 4.6497 | 0.380 | 0 / 0 | 121,952 | 0.64 | 59.3 | NVIDIA H100 80GB HBM3 |
| sh-linear-bias-s1 | 4.6170 | 0.393 | 0 / 0 | 123,560 | 0.65 | 58.2 | NVIDIA H100 80GB HBM3 |
| sh-linear-bias-g1e-3 | 4.7544 | 0.930 | 3 / 11 | 102,301 | 0.54 | 55.0 | NVIDIA H100 80GB HBM3 |
| sh-linear-bias-g1e-3-s1 | 4.6586 | 0.874 | 5 / 15 | 110,237 | 0.58 | 58.1 | NVIDIA H100 80GB HBM3 |
| sh-aux-sigmoid | 4.6603 | 0.783 | 0 / 0 | 125,673 | 0.66 | 58.2 | NVIDIA H100 80GB HBM3 |
| sh-aux-sigmoid-s1 | 4.5987 | 0.736 | 0 / 0 | 128,652 | 0.68 | 56.7 | NVIDIA H100 80GB HBM3 |
| sh-zloss-softmax | 4.7925 | 1.494 | 0 / 6 | 97,774 |  | 53.8 | NVIDIA H200 |
| sh-zloss-softmax-s1 | 4.7713 | 1.630 | 0 / 5 | 97,459 |  | 54.1 | NVIDIA H200 |
| sh-forced-even | 5.0854 | 0.013 | 0 / 0 | 189,653 | 1.00 | 35.1 | NVIDIA H100 80GB HBM3 |

forced-even is a control (random routing): its val is not a quality result.

| arm | baseline | dval seed0, seed1 | loss verdict | MaxVio base/arm | mechanism |
|---|---|---|---|---|---|
| sh-quantile-lag | bal-bias | [0.0402, 0.032] | inconclusive | [9.52, 11.33] | maxvio lower >=2x |
| sh-quantile-lag | bal-aux-1e-3 | [0.0076, -0.0971] | inconclusive | [7.42, 5.24] | maxvio lower >=2x |
| sh-quantile | bal-bias | [0.0038, -0.0106] | inconclusive | [136.4, 278.71] | maxvio lower >=2x |
| sh-quantile | bal-aux-1e-3 | [-0.0288, -0.1397] | inconclusive | [106.32, 129.01] | maxvio lower >=2x |
| sh-quantile-ema | bal-bias | [0.0655, 0.0425] | inconclusive | [7.04, 9.45] | maxvio lower >=2x |
| sh-quantile-ema | bal-aux-1e-3 | [0.0329, -0.0866] | inconclusive | [5.48, 4.37] | maxvio lower >=2x |
| sh-linear-bias | bal-bias | [0.043, 0.0195] | inconclusive | [3.2, 4.34] | maxvio lower >=2x |
| sh-linear-bias | bal-aux-1e-3 | [0.0104, -0.1096] | inconclusive | [2.49, 2.01] | maxvio lower >=2x |
| sh-linear-bias-g1e-3 | bal-bias | [0.1477, 0.0611] | inconclusive | [1.31, 1.95] | inconclusive |
| sh-linear-bias-g1e-3 | bal-aux-1e-3 | [0.1151, -0.0679] | inconclusive | [1.02, 0.9] | inconclusive |
| sh-aux-sigmoid | bal-bias | [0.0536, 0.0012] | inconclusive | [1.55, 2.32] | inconclusive |
| sh-aux-sigmoid | bal-aux-1e-3 | [0.021, -0.1278] | inconclusive | [1.21, 1.07] | inconclusive |
| sh-zloss-softmax | bal-bias | [0.1858, 0.1738] | worse | [0.81, 1.05] | inconclusive |
| sh-zloss-softmax | bal-aux-1e-3 | [0.1533, 0.0448] | inconclusive | [0.63, 0.48] | inconclusive |

Shootout spend (JSON cost fields): $5.37
