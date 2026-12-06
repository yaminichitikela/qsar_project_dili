#!/bin/bash
# Run on your MAC.  Pushes only the four analysis/runner scripts -- no data,
# no results.  Needed because the bundle's run_ehp_comparison.py predates
# --no-early-stop, which is why every rung E job exited 2 immediately.
#   bash tools/wahab_push_scripts.sh
set -euo pipefail
HOST=ychit001@wahab.hpc.odu.edu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
rsync -az \
  "$ROOT/python/run_ehp_comparison.py" \
  "$ROOT/python/ehp_common.py" \
  "$ROOT/python/consensus_ehp.py" \
  "$ROOT/python/aggregate_ehp.py" \
  "$HOST:ehp_runs/EHP_tox21_dili/python/"
rsync -az "$ROOT/tools/compare_to_published.py" \
  "$HOST:ehp_runs/EHP_tox21_dili/tools/"
echo "pushed 5 scripts"
