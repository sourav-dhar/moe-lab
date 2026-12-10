# The pass rule

One rule for every Part II study, stated in the repo README and `docs/learn/README.md`:

- **Loss:** a difference in `final_val` against the baseline of the *same seed* counts only if |Δval| > 0.09 **and** both seeds agree in sign. Seed noise at 30M tokens is 0.03 to 0.09.
- **Mechanism metrics** (MaxVio, dead experts, GPUs per token): count only if the metric changes at least 2x on both seeds.
- Anything else is **inconclusive**: it may be real, but the runs cannot tell it from seed noise.

Baselines for the 30M-token recipe are `bal-bias-seq` and `bal-bias-seq-s1`. Do not rerun baselines; compare to the ones on disk. Speed (tokens/s) is a measurement, not a quality result; compare it only on the same GPU type.
