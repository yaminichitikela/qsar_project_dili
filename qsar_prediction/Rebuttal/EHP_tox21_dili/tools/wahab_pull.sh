#!/bin/bash
# Run this ON YOUR MAC.  Pulls per-compound predictions and metadata for
# every finished run into the local results tree.
#
# The remote half is piped to bash on stdin: Wahab's login shell is tcsh,
# which cannot parse $(...) and fails with "Illegal variable name."  Feeding
# the script on stdin means tcsh never sees it.  stdout is the tar stream,
# so the remote script writes all its messages to stderr.
#   bash tools/wahab_pull.sh
set -euo pipefail
HOST=ychit001@wahab.hpc.odu.edu
HERE="$(cd "$(dirname "$0")" && pwd)"
LOCAL="$(cd "$HERE/.." && pwd)/results/rungE_paper"
mkdir -p "$LOCAL"

echo "pulling predictions from $HOST ..."
ssh "$HOST" bash < "$HERE/_pull_remote.sh" | tar xzf - -C "$LOCAL"

echo
echo "run dirs   : $(find "$LOCAL" -maxdepth 1 -mindepth 1 -type d | wc -l | tr -d ' ')"
echo "test csvs  : $(find "$LOCAL" -name 'repeat_*_test.csv' | wc -l | tr -d ' ')"
echo "size       : $(du -sh "$LOCAL" | awk '{print $1}')"
