#!/bin/bash
# Run on your MAC.  Pushes the files the Table S5 re-run needs:
#   - the modified runner (adds --features-from)
#   - the ten feature lists from tools/build_published_features.py
#   - the submit script
#
# ONE ssh connection, so Duo prompts once.  rsync -R keeps each file's path
# relative to EHP_tox21_dili/, so python/, data/published_features/ and
# tools/ all land in the right place and are created if missing.
#
# Wahab's login shell is tcsh, so no remote shell syntax is used here at all;
# BUNDLE defaults to ~/ehp_protocol (override with BUNDLE=... if it moves).
#   bash tools/wahab_push_published_features.sh
set -euo pipefail
HOST=ychit001@wahab.hpc.odu.edu
BUNDLE=
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

[ -d data/published_features ] || {
  echo "missing data/published_features -- run tools/build_published_features.py first"; exit 1; }
n=$(ls data/published_features/*.csv 2>/dev/null | wc -l | tr -d ' ')
[ "$n" = 10 ] || { echo "expected 10 feature lists, found $n"; exit 1; }
echo "pushing to $HOST:$BUNDLE/EHP_tox21_dili/  ($n feature lists)"

rsync -azR \
  python/run_ehp_models.py \
  python/ehp_common.py \
  data/published_features/ \
  tools/wahab_submit_E_published.sh \
  "$HOST:$BUNDLE/EHP_tox21_dili/"

echo "done"
