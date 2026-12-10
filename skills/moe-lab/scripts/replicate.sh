#!/usr/bin/env bash
# Replicate a moe-lab wave (study) on Modal, with a cost guard first.
#   replicate.sh <wave|run> [--dry-run] [--max-usd N]
#   replicate.sh --rehearse            CPU-only, zero cost, tiny `ci` profile end to end
# Env: MODAL_PROFILE (Modal profile), MOELAB_RESULTS (results dir; default results/), PYTHON (default python)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../../.." && pwd)"
PY="${PYTHON:-python}"
TARGET=""; DRY=0; CAP=25; REHEARSE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --rehearse) REHEARSE=1 ;;
    --max-usd) CAP="${2:?--max-usd needs a number}"; shift ;;
    -h|--help) sed -n 2,6p "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) TARGET="$1" ;;
  esac
  shift
done
if [ "$REHEARSE" = 1 ]; then exec "$PY" "$HERE/rehearse.py"; fi
[ -n "$TARGET" ] || { echo "usage: replicate.sh <wave|run> [--dry-run] [--max-usd N] | --rehearse" >&2; exit 2; }

# 1. plan + cost guard (refuses over the cap or on a name collision); never touches modal
"$PY" "$HERE/estimate.py" "$TARGET" --max-usd "$CAP" || exit 1
if [ "$DRY" = 1 ]; then
  KIND=wave; "$PY" -c "import sys; sys.path.insert(0,'$HERE'); import _lib; sys.exit(0 if '$TARGET' in _lib.waves() else 1)" || KIND=run
  echo "dry-run: would run  modal run tools/modal_app.py --task $([ $KIND = wave ] && echo wave || echo train) --names $TARGET"
  echo "dry-run: then       modal volume get moe-lab-data /results/full <tmp>; copy new files only; tools/export_site.py"
  exit 0
fi

# 2. modal auth for the chosen profile
command -v modal >/dev/null || { echo "modal CLI not found: pip install modal && modal setup" >&2; exit 1; }
[ -z "${MODAL_PROFILE:-}" ] || export MODAL_PROFILE
PROFILE_NOW="$(modal profile current 2>/dev/null || true)"
[ -n "$PROFILE_NOW" ] || { echo "no Modal profile/auth: run 'modal setup' (or set MODAL_PROFILE)" >&2; exit 1; }
echo "modal profile: $PROFILE_NOW"

# 3. run, fetch (never overwrite existing files), export
cd "$ROOT"
TASK=train; "$PY" -c "import sys; sys.path.insert(0,'$HERE'); import _lib; sys.exit(0 if '$TARGET' in _lib.waves() else 1)" && TASK=wave
modal run tools/modal_app.py --task "$TASK" --names "$TARGET"
RES="${MOELAB_RESULTS:-$ROOT/results}/full"; mkdir -p "$RES"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
modal volume get moe-lab-data /results/full "$TMP/results"
cp -n "$TMP"/results/* "$RES"/ 2>/dev/null || true
MOELAB_RESULTS="${MOELAB_RESULTS:-$ROOT/results}" "$PY" tools/export_site.py full --out "${MOELAB_SITE_OUT:-$ROOT/replication-site/data.js}"
echo "done. results in $RES ; site data in ${MOELAB_SITE_OUT:-replication-site/data.js}"
