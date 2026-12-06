#!/bin/bash
# Run this ON YOUR MAC.  Pulls the 80 rung-E runs built on Xu et al.'s
# Table S5 feature lists into a SEPARATE staging directory, so the
# results tree the manuscript currently reports is left untouched.
#   bash tools/wahab_pull_published.sh
set -euo pipefail
HOST=ychit001@wahab.hpc.odu.edu
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGE="$(cd "$HERE/.." && pwd)/results/rungE_tableS5"
# a re-pull replaces the folder, so it is not removed without being asked
if [ -d "$STAGE" ] && [ -n "$(ls -A "$STAGE" 2>/dev/null)" ]; then
  if [ "${1:-}" != "--force" ]; then
    echo "$STAGE already holds $(find "$STAGE" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ') run dir(s)."
    echo "Re-run with --force to discard it and pull again."
    exit 1
  fi
  echo "--force given: discarding the existing $STAGE"
fi
rm -rf "$STAGE"; mkdir -p "$STAGE"

echo "pulling Table S5 runs from $HOST ..."
# run dirs sit at EHP_tox21_dili/results/<sub>/E_... -> strip 3 to land flat
ssh "$HOST" bash < "$HERE/_pull_published_remote.sh" \
  | tar xzf - -C "$STAGE" --strip-components=3

echo
echo "staged in  : $STAGE"
echo "run dirs   : $(find "$STAGE" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ')  (expected 80)"
echo "test csvs  : $(find "$STAGE" -name 'repeat_*_test.csv' | wc -l | tr -d ' ')  (expected 1600)"
echo "size       : $(du -sh "$STAGE" | awk '{print $1}')"
echo
echo "--- feature composition per run (from meta.json) ---"
python3 -I - "$STAGE" <<'PY'
import json, os, sys, collections
stage = sys.argv[1]
agg = collections.defaultdict(list)
for d in sorted(os.listdir(stage)):
    p = os.path.join(stage, d)
    mp = os.path.join(p, "meta.json")
    if not os.path.isdir(p) or not os.path.exists(mp):
        continue
    m = json.load(open(mp))
    reps = len([f for f in os.listdir(p) if f.endswith("_test.csv")])
    cell = "_".join(d.split("_")[1:-1])
    agg[cell].append((m.get("n_features"), m.get("n_assay_features"),
                      m.get("n_bit_features"), reps,
                      os.path.basename(str(m.get("features_from")))))
for cell, rows in agg.items():
    comp = {r[:3] for r in rows}
    reps = {r[3] for r in rows}
    src  = {r[4] for r in rows}
    print(f"  {cell:28s} n={len(rows):2d}  tot/assay/bit={comp}  repeats={reps}  src={src}")
PY
