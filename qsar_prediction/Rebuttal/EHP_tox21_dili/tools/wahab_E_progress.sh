# Piped to Wahab: rung E only, including runs still in progress.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_E_progress.sh
module load python3/2025.1-py312 >/dev/null 2>&1
source ~/qsar_env/bin/activate
cd ~/ehp_runs/EHP_tox21_dili || exit 1

echo "########## queue ##########"
printf "running %s   pending %s\n" \
  "$(squeue -u "$USER" -t RUNNING -h | wc -l)" \
  "$(squeue -u "$USER" -t PENDING -h | wc -l)"
echo "rung E still queued/running: $(squeue -u "$USER" -h -o '%j' | grep -c '^ehp_E_')"

echo
echo "########## rung E progress (repeats written / 20) ##########"
tot=0; full=0
for d in results/ehp_comparison/E_*/; do
  [ -d "$d" ] || continue
  c=$(ls "$d" 2>/dev/null | grep -c '_test.csv$')
  tot=$((tot+1)); [ "$c" -ge 20 ] && full=$((full+1))
  printf "  %-46s %2d/20\n" "$(basename "$d")" "$c"
done
echo "  ---"
echo "  $tot run dirs, $full at 20/20  (80 expected in total)"
[ "$tot" -eq 0 ] && { echo; echo "No rung E output at all yet."; }

echo
echo "########## rung E failures since resubmit ##########"
sacct -u "$USER" -X --format=JobName%40,State,ExitCode --starttime=today \
  | grep '^ *ehp_E_' | grep -E "FAILED|TIMEOUT|OUT_OF_ME" | head -10 \
  || echo "  none"

echo
echo "########## first error from any rung E log, if any ##########"
grep -hm1 -E "Error|Traceback|error:" ../logs/*E_*.err 2>/dev/null | head -5 \
  || echo "  none"

echo
echo "########## per-run AUC so far (rung E section) ##########"
python3 python/aggregate_ehp.py --root results/ehp_comparison 2>/dev/null \
  | awk '/=== D(ILI|ICT) \| rung E/{p=1} /=== D(ILI|ICT) \| rung [ABCD]/{p=0} p'

echo
echo "########## eight-model consensus, rung E ##########"
python3 python/consensus_ehp.py --root results/ehp_comparison \
  --groups consensus_full --rungs E --require-complete 2>&1 \
  | grep -vE '^\s+\[skip unparseable' \
  || echo "  (needs the pushed consensus_ehp.py: bash tools/wahab_push_scripts.sh)"
