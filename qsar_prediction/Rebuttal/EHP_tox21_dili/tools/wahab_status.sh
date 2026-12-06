# Piped to Wahab over ssh; runs under a login shell so Slurm is on PATH.
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_status.sh
# the bundle lives in ~/ehp_protocol; ~/ehp_runs is an older copy, kept as fallback
for d in ~/ehp_protocol ~/ehp_runs; do
  [ -f "$d/submit_all.sh" ] && { cd "$d"; break; }
done
[ -f submit_all.sh ] || { echo "no bundle in ~/ehp_protocol or ~/ehp_runs (rename it on Wahab first)"; exit 1; }
echo "bundle   : $PWD"
echo "host     : $(hostname)"
echo "running  : $(squeue -u "$USER" -t RUNNING -h | wc -l)"
echo "pending  : $(squeue -u "$USER" -t PENDING -h | wc -l)"
# the output subdirectory name has varied over the project, so
# report every one that holds run folders
done_n=0; all_n=0
for sub in EHP_tox21_dili/results/*/; do
  [ -d "$sub" ] || continue
  case "$sub" in *_superseded_*) continue ;; esac
  sub_n=0
  for d in "$sub"*/; do
    [ -d "$d" ] || continue
    case "$d" in *_superseded_*) continue ;; esac
    sub_n=$((sub_n+1)); all_n=$((all_n+1))
    n=$(ls "$d" 2>/dev/null | grep -c '_test.csv$')
    [ "$n" -ge 20 ] && done_n=$((done_n+1))
  done
  echo "results  : $sub -> $sub_n run dirs"
done
echo "run dirs : $all_n"
echo "complete : $done_n runs with all 20 repeats"
echo
echo "--- finished jobs (state, elapsed, peak RSS) ---"
sacct -u "$USER" -X --format=JobName%34,State,Elapsed,MaxRSS,ExitCode \
  | grep -vE "RUNNING|PENDING" | head -12
echo
echo "--- any failures? ---"
sacct -u "$USER" -X --format=JobName%34,State,ExitCode \
  | grep -E "FAILED|TIMEOUT|OUT_OF_ME|CANCELLED" | head -10 || echo "none"
echo
echo "--- errors in logs (excluding the benign networkx warning) ---"
grep -lE "Error|Traceback|out of memory" logs/*.err 2>/dev/null \
  | head -5 || echo "none"
