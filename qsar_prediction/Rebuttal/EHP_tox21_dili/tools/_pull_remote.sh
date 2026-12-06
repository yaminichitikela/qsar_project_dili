# Runs ON WAHAB, fed to bash on stdin so tcsh never parses it.
# stdout carries ONLY the tar stream; every message goes to stderr.
# The bundle lives in ~/ehp_protocol (~/ehp_runs is an older copy) and the output
# subdirectory name has varied over the project, so pick whichever
# one actually holds run directories.
src=""
for d in ~/ehp_protocol ~/ehp_runs; do
  for sub in "$d"/EHP_tox21_dili/results/*/; do
    [ -d "$sub" ] || continue
    case "$sub" in *_superseded_*) continue ;; esac
    if ls -d "$sub"[ABCDE]_* >/dev/null 2>&1; then src="$sub"; break 2; fi
  done
done
[ -n "$src" ] || { echo "no results dir with run folders found" >&2; exit 1; }
cd "$src" || exit 1
echo "remote: $(pwd)" >&2
echo "remote run dirs: $(ls -d */ 2>/dev/null | wc -l)" >&2
tar czf - --exclude='*.pt' --exclude='*.pkl' .
