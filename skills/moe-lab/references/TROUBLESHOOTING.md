# Troubleshooting

**Modal gave an H200 for an H100 request.** Modal may upgrade a GPU request. The card changes tokens/s and memory headroom, so a result is comparable only to results from the same card. Record the card; the repo tables name it in a column. Throughput numbers from different cards must not be mixed.

**Cached results under a reused run name.** `store.cached` returns the stored result when `run_<name>.json` exists, so a reused name silently returns the old numbers and trains nothing. `estimate.py` and `replicate.sh` refuse on a collision. Pick a new name; do not use `--force`.

**8-GPU jobs queue for a long time.** Expert-parallel benchmarks ask for 8 GPUs at once, which can wait in the queue. Do not resubmit while one is pending (you would pay twice once both start); check `modal app list`.

**Volume names.** Training uses the Modal volume `moe-lab-data` (data, checkpoints, `results/`, logs, traces under `/vol`). A fresh account starts with an empty volume, so run `modal run tools/modal_app.py --task prep` once to build the data (CPU job) before the first wave. Public Hugging Face weights for the public-model studies sit in `moe-lab-hf-cache`, which must already exist.

**A grouped-matmul (gmm) backend step hangs.** This is recorded in the repo: in the dispatch benchmark, `torch._grouped_mm` hung under collapsed routing at 64 and 256 experts, and the harness's watchdog marked those cells *unavailable* (no number) instead of waiting (`results/dispatch/`, `docs/learn/dispatch-backends.md`). If a job logs nothing for many minutes with the grouped-matmul backend, stop the app (`modal app stop`) and rerun with the `bmm` backend. Do not rely on automatic retries to fix a hang.

**`docs/data.js` freshness.** `docs/data.js` must equal what `tools/export_site.py` builds from `results/full` and `logs/full`; `python tools/check_site.py` fails if it is stale. Replication scripts write to `replication-site/data.js` instead and never touch `docs/`.

**`modal` not found / no profile.** `pip install modal && modal setup`; choose another account with `MODAL_PROFILE=<name>`.
