# Runs ON WAHAB, fed to bash on stdin so tcsh never parses it.
# stdout carries ONLY the tar stream; every message goes to stderr.
# Collects the 80 rung-E runs built on Xu et al.'s Table S5 feature lists,
# identified by meta.json carrying a "features_from" field.
for d in ~/ehp_protocol ~/ehp_runs; do
  [ -f "$d/submit_all.sh" ] && { cd "$d"; break; }
done
[ -f submit_all.sh ] || { echo "no bundle in ~/ehp_protocol or ~/ehp_runs (rename it on Wahab first)" >&2; exit 1; }
echo "bundle: $PWD" >&2

list=$(mktemp)
for sub in EHP_tox21_dili/results/*/; do
  [ -d "$sub" ] || continue
  case "$sub" in *_superseded_*) continue ;; esac
  for rd in "$sub"E_*; do
    [ -d "$rd" ] || continue
    case "$rd" in *_superseded_*) continue ;; esac
    [ -f "$rd/meta.json" ] || continue
    # only the Table S5 runs declare features_from
    grep -q '"features_from"' "$rd/meta.json" || continue
    grep -q '"features_from": *null' "$rd/meta.json" && continue
    n=$(ls "$rd" 2>/dev/null | grep -c '_test.csv$')
    echo "  $rd  repeats=$n" >&2
    echo "$rd" >> "$list"
  done
done
cnt=$(wc -l < "$list" | tr -d ' ')
echo "collecting $cnt run dir(s)" >&2
[ "$cnt" -gt 0 ] || { echo "nothing to pull" >&2; exit 1; }
# NOTE: --strip-components is an EXTRACT-time flag; the local half strips.
tar czf - --exclude='*.pt' --exclude='*.pkl' -T "$list"
