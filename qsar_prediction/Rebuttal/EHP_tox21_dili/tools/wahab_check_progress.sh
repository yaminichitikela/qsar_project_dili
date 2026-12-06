# ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_check_progress.sh
for d in ~/ehp_protocol ~/ehp_runs; do
  [ -f "$d/submit_all.sh" ] && { cd "$d"; break; }
done
R=EHP_tox21_dili/results
echo "=== our 10 target categories: live run dirs (must be THIS batch only) ==="
tot=0
for t in dili_structure dili_assay_new_only dili_assay_old_only \
         dili_assay_new_structure dili_assay_old_structure \
         dict_structure dict_assay_new_only dict_assay_old_only \
         dict_assay_new_structure dict_assay_old_structure; do
  n=0; reps=0
  for rd in $(find "$R" -maxdepth 2 -type d -name "E_${t}_*" -not -path '*_superseded_*' 2>/dev/null); do
    n=$((n+1)); reps=$((reps + $(ls "$rd" 2>/dev/null | grep -c '_test.csv$')))
  done
  printf "  %-28s %2d dirs  %4d repeats done\n" "$t" "$n" "$reps"
  tot=$((tot+n))
done
echo "  total target run dirs: $tot (of 80 expected when all have started)"
echo
# The remote results subdirectory name has varied over the project
# (it has varied over the project; rungE_incoming for runs submitted after
# the runner default changed), so every subdirectory is scanned.
echo "=== other run dirs on the remote, by results subdirectory (not our targets) ==="
find "$R" -mindepth 2 -maxdepth 2 -type d -name '[A-E]_*' \
  -not -path '*_superseded_*' 2>/dev/null \
  | awk -F/ '{print $(NF-1)}' | sort | uniq -c | sort -rn | head -12
echo
echo "=== a currently RUNNING job: is it doing real work? ==="
j=$(squeue -u "$USER" -h -t RUNNING -o "%i %j" | head -1)
echo "  job: $j"
id=${j%% *}
f=$(ls logs/*_${id}.out 2>/dev/null | head -1)
[ -n "$f" ] && { echo "  --- $f ---"; grep -E "features |searching|winner|repeat +[0-9]|config " "$f" | head -12; } \
             || echo "  (no .out yet)"
