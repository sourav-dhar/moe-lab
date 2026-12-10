# Changelog

All notable changes. Published results under `results/full`, `logs/full` and `figures/` are never edited; new work adds new files.

## Unreleased
- Test pyramid (unit, integration, e2e, regression) with a tiny `ci` profile that trains on stub token files.
- CI: lint, tests on Python 3.10-3.12, e2e job, site checks, notebook checks, guards (secrets, audit, attribution,
  results immutability, no removal), owner-only manual Modal workflow behind a cost guard.
- `results/MANIFEST.sha256`, `docs/claims.yaml` (README numbers tied to results), `tools/cost_guard.py`.
- Packaging (`pyproject.toml`, extras `dev`, `modal`, `hf`), Makefile, license, citation, contributing and security notes.
- `vocab` is now a training config key (default 50304, so every existing number is unchanged).
- `tools/export_site.py` accepts `--out FILE` and reads `MOELAB_RESULTS` / `MOELAB_LOGS`.

- Part II adds Sinkhorn routing (#12), deletion tuning on an MoE (#13) and a note on why many results are inconclusive (`tools/seed_noise.py`, `docs/phase2.json` `noise`).
- `docs/GLOSSARY.md`: a glossary of every term, metric and benchmark (112 entries, each with the formula as implemented, a worked example, how to read it and where it is used), a Glossary chapter on the companion page (`docs/glossary.js` built by `tools/make_glossary.py`, `docs/glossary-page.js`), and `tests/unit/test_glossary.py`.

## 0.1.0
- One Becomes Many: eight dense-to-MoE conversions, balancing study, growth study, expert analysis, expert-parallel placement.
