# Progress + sanity check for the Table S5 re-run, safe to run repeatedly.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_check_values.sh
for d in ~/ehp_protocol ~/ehp_runs; do
  [ -f "$d/submit_all.sh" ] && { cd "$d"; break; }
done
R=EHP_tox21_dili/results
echo "running $(squeue -u "$USER" -h -t RUNNING | wc -l)   pending $(squeue -u "$USER" -h -t PENDING | wc -l)"
echo
# endpoint_arm : expected total : expected assays : expected bits
SPEC="dili_structure:140:0:140 dili_assay_new_only:40:40:0 dili_assay_old_only:60:60:0
      dili_assay_new_structure:160:71:89 dili_assay_old_structure:160:67:93
      dict_structure:100:0:100 dict_assay_new_only:20:20:0 dict_assay_old_only:60:60:0
      dict_assay_new_structure:60:23:37 dict_assay_old_structure:60:18:42"

echo "=== feature composition actually used (from meta.json) ==="
printf "  %-28s %-22s %s\n" "category" "want tot/assay/bit" "got (runs reporting)"
for s in $SPEC; do
  IFS=: read -r t tot na nb <<<"$s"
  got=""; n=0
  for m in $(find "$R" -maxdepth 3 -name meta.json -path "*E_${t}_*" -not -path '*_superseded_*' 2>/dev/null); do
    v=$(python3 - "$m" <<'PY' 2>/dev/null
import json,sys
d=json.load(open(sys.argv[1]))
print(f"{d.get('n_features')}/{d.get('n_assay_features')}/{d.get('n_bit_features')}")
PY
)
    [ -n "$v" ] && { got="$got $v"; n=$((n+1)); }
  done
  u=$(echo $got | tr ' ' '\n' | sort -u | tr '\n' ' ')
  if [ "$n" = 0 ]; then ok="not finished yet"
  elif [ "$(echo $u)" = "$tot/$na/$nb" ]; then ok="OK"
  else ok="MISMATCH"; fi
  printf "  %-28s %-22s %s (%d runs) %s\n" "$t" "$tot/$na/$nb" "${u:-none yet}" "$n" "$ok"
done

echo
echo "=== repeats finished, and mean AUC so far (from the newest log per run) ==="
for s in $SPEC; do
  IFS=: read -r t tot na nb <<<"$s"
  line=""
  for m in gcn gat gin sage mvgnn graphormer gps_lap; do
    f=$(ls -t logs/ehp_E_${t}_${m}_*.out 2>/dev/null | head -1)
    [ -n "$f" ] || continue
    read -r cnt mean <<<"$(grep -oE 'repeat +[0-9]+ +AUC +0\.[0-9]+' "$f" \
      | awk '{s+=$NF;n++} END{if(n)printf "%d %.3f",n,s/n; else printf "0 -"}')"
    line="$line $m:$cnt/$mean"
  done
  printf "  %-28s%s\n" "$t" "$line"
done
echo
echo "(format model:repeats_done/mean_AUC ; 20 repeats = finished)"
