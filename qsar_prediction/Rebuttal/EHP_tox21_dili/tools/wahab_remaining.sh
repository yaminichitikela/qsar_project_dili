# Piped to Wahab: exactly what is still running or queued, grouped.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_remaining.sh
cd ~/ehp_runs || exit 1
echo "=== counts ==="
printf "running %s   pending %s\n" \
  "$(squeue -u "$USER" -t RUNNING -h | wc -l)" \
  "$(squeue -u "$USER" -t PENDING -h | wc -l)"
echo
echo "=== still in the queue, by rung and endpoint ==="
squeue -u "$USER" -h -o "%j %T" | sed 's/^ehp_//' \
  | awk '{split($1,a,"_"); print a[1]"_"a[2], $2}' \
  | sort | uniq -c | sort -k2
echo
echo "=== by model family (the slow ones last) ==="
squeue -u "$USER" -h -o "%j" | sed 's/^ehp_//' \
  | sed -E 's/^[ABCDE]_(dili|dict)_//' \
  | sed -E 's/^(structure|assay_new_structure|assay_old_structure|assay_new_only|assay_old_only)_//' \
  | sort | uniq -c | sort -rn
echo
echo "=== runs with all 20 repeats, by rung ==="
for r in A B C D E; do
  n=0
  for d in EHP_tox21_dili/results/ehp_comparison/${r}_*/; do
    [ -d "$d" ] || continue
    [ "$(ls "$d" | grep -c '_test.csv$')" -ge 20 ] && n=$((n+1))
  done
  echo "  rung $r : $n complete"
done
