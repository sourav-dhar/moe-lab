## Summary

## Math

## Tests

## Results

## Risks

## Checklist
- [ ] Tests written first, `make check` green
- [ ] No existing file under `results/full`, `logs/full`, `figures/`, `papers/`, `notebooks/` changed or removed
- [ ] New run names are unique; new arms are in `moelab/arms/<name>.py`
- [ ] README numbers added to `docs/claims.yaml`
- [ ] Verdict follows the pass rule (|dval| > 0.09 and both seeds agree in sign, or mechanism metric >= 2x on both seeds; otherwise "inconclusive")
- [ ] No secrets, local paths, private-model details or AI attribution

Part of #
