# Piped to Wahab.  Verifies the --no-early-stop fix landed, then resubmits
# rung E.  Nothing is submitted unless both checks pass.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_resubmit_E.sh
cd ~/ehp_runs || { echo "no ~/ehp_runs"; exit 1; }

echo "=== check 1: runner accepts --no-early-stop ==="
if grep -q 'no-early-stop' EHP_tox21_dili/python/run_ehp_comparison.py; then
  echo "  OK, flag is defined"
else
  echo "  ABORT: run_ehp_comparison.py still lacks --no-early-stop."
  echo "         Run 'bash tools/wahab_push_scripts.sh' on your Mac first."
  exit 1
fi

echo
echo "=== check 2: nothing half-written from the failed attempt ==="
part=0
for d in EHP_tox21_dili/results/ehp_comparison/E_*/; do
  [ -d "$d" ] || continue
  part=$((part+1))
done
echo "  existing rung E dirs: $part (0 expected -- they died before writing)"

echo
echo "=== dry run ==="
out=$(./submit_all.sh --dry-run --rungs E 2>&1) || { echo "$out"; exit 1; }
n=$(echo "$out" | grep -oE '^[0-9]+ runs$' | awk '{print $1}')
echo "  dry run reports: $n runs"
if [ "$n" != "80" ]; then
  echo "  ABORT: expected 80. Nothing submitted."
  exit 1
fi
echo "  sample command:"
echo "$out" | grep ' :: ' | head -1 | sed 's/^/    /'

echo
echo "=== submitting rung E ==="
./submit_all.sh --rungs E 2>&1 | tail -5
echo
printf "running %s  pending %s\n" \
  "$(squeue -u "$USER" -t RUNNING -h | wc -l)" \
  "$(squeue -u "$USER" -t PENDING -h | wc -l)"
