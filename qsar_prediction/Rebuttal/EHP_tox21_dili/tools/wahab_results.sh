# Piped to Wahab: results so far.  Eight-model consensus only.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_results.sh
# Rung defaults to E (their protocol only); override:  RUNGS="B E" ... < this
module load python3/2025.1-py312 >/dev/null 2>&1
source ~/qsar_env/bin/activate
cd ~/ehp_runs/EHP_tox21_dili || exit 1
RUNGS="${RUNGS:-A B C D E}"

echo "########## queue ##########"
printf "running %s   pending %s\n" \
  "$(squeue -u "$USER" -t RUNNING -h | wc -l)" \
  "$(squeue -u "$USER" -t PENDING -h | wc -l)"

echo
echo "########## complete runs by rung (need 20/20 repeats) ##########"
for r in A B C D E; do
  n=0; p=0
  for d in results/ehp_comparison/${r}_*/; do
    [ -d "$d" ] || continue
    c=$(ls "$d" 2>/dev/null | grep -c '_test.csv$')
    [ "$c" -ge 20 ] && n=$((n+1)) || p=$((p+1))
  done
  echo "  rung $r : $n complete, $p partial"
done

echo
echo "########## per-run AUC (recomputed from saved probabilities) ##########"
python3 python/aggregate_ehp.py --root results/ehp_comparison

echo
echo "########## eight-model consensus ##########"
python3 python/consensus_ehp.py --root results/ehp_comparison \
  --groups consensus_full --rungs $RUNGS --require-complete 2>&1 \
  | grep -vE '^\s+\[skip unparseable'

echo
echo "########## failures ##########"
sacct -u "$USER" -X --format=JobName%34,State,ExitCode \
  | grep -E "FAILED|TIMEOUT|OUT_OF_ME" | head -20 || echo "  none"
