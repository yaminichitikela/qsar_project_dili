# Piped to Wahab: every finished run, every rung, plus the published
# comparison.  Writes CSVs under results/ehp_comparison/ for pulling down.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_all_results.sh
module load python3/2025.1-py312 >/dev/null 2>&1
source ~/qsar_env/bin/activate
cd ~/ehp_runs/EHP_tox21_dili || exit 1
export PYTHONWARNINGS=ignore

echo "########## 1. queue ##########"
printf "running %s   pending %s\n" \
  "$(squeue -u "$USER" -t RUNNING -h | wc -l)" \
  "$(squeue -u "$USER" -t PENDING -h | wc -l)"
for r in A B C D E; do
  q=$(squeue -u "$USER" -h -o '%j' | grep -c "^ehp_${r}_")
  [ "$q" -gt 0 ] && echo "  rung $r still in queue: $q"
done

echo
echo "########## 2. completeness by rung and endpoint ##########"
printf "  %-6s %-6s %8s %8s\n" rung ep "20/20" partial
for r in A B C D E; do
  for ep in dili dict; do
    n=0; p=0
    for d in results/ehp_comparison/${r}_${ep}_*/; do
      [ -d "$d" ] || continue
      c=$(ls "$d" 2>/dev/null | grep -c '_test.csv$')
      if [ "$c" -ge 20 ]; then n=$((n+1)); else p=$((p+1)); fi
    done
    [ $((n+p)) -gt 0 ] && printf "  %-6s %-6s %8d %8d\n" "$r" "$ep" "$n" "$p"
  done
done

echo
echo "########## 3. every run, AUC recomputed from saved probabilities ##########"
python3 python/aggregate_ehp.py --root results/ehp_comparison

echo
echo "########## 4. eight-model consensus, all rungs, complete only ##########"
python3 python/consensus_ehp.py --root results/ehp_comparison \
  --groups consensus_full --rungs A B C D E --require-complete 2>&1 \
  | grep -vE '^\s+\[skip unparseable|RuntimeWarning|ret = |^\s+$'

echo
echo "########## 5. rung E vs published (the apples-to-apples table) ##########"
python3 tools/compare_to_published.py --rung E --root results/ehp_comparison 2>&1 | tail -30

echo
echo "########## 6. rung A, honest, for the same arms ##########"
python3 tools/compare_to_published.py --rung A --root results/ehp_comparison 2>&1 | tail -20

echo
echo "########## 7. failures (this batch only) ##########"
sacct -u "$USER" -X --format=JobName%40,State,ExitCode --starttime=now-1day \
  | grep -E "FAILED|TIMEOUT|OUT_OF_ME" | head -15 || echo "  none in the last day"

echo
echo "########## CSVs written ##########"
ls -la results/ehp_comparison/*.csv 2>/dev/null | awk '{print "  "$NF" ("$5" bytes)"}'
