# Piped to Wahab. Dry-runs rung E, verifies the count, submits only if it
# matches. One ssh, so one Duo push.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_submit_E.sh
cd ~/ehp_runs || { echo "no ~/ehp_runs"; exit 1; }
EXPECT=80
echo "=== dry run ==="
out=$(./submit_all.sh --dry-run --rungs E 2>&1) || { echo "$out"; exit 1; }
echo "$out" | tail -3
n=$(echo "$out" | grep -oE '^[0-9]+ runs$' | awk '{print $1}')
if [ "$n" != "$EXPECT" ]; then
  echo
  echo "ABORT: dry run says '$n runs', expected $EXPECT. Nothing submitted."
  exit 1
fi
echo
echo "=== one sample command, to confirm the flags ==="
echo "$out" | grep ' :: ' | head -1
echo
echo "=== submitting rung E ==="
./submit_all.sh --rungs E 2>&1 | tail -5
echo
echo "running $(squeue -u "$USER" -t RUNNING -h | wc -l)  pending $(squeue -u "$USER" -t PENDING -h | wc -l)"
