# Rung E, re-run on Xu et al.'s own feature sets (their Excel Table S5).
#
# What changes from the previous rung E: the tabular block is no longer
# re-derived by running their selector on our data.  It is now
#   - their assay readouts, verbatim from Table S5, and
#   - the same NUMBER of ECFP4 bits they report, chosen by their selector
#     from our fingerprints, because their V<n> indices belong to the
#     CDK/KNIME fingerprint and are not reproducible (their selector run on
#     CDK fingerprints we generated recovers 20 of their 140 DILI bits,
#     against 19 expected by chance, hypergeometric p = 0.45).
# Everything else -- splits, protocol, epochs, search -- is unchanged.
#
#   ssh ychit001@wahab.hpc.odu.edu bash -l < tools/wahab_submit_E_published.sh
set -eo pipefail
for d in ~/ehp_protocol ~/ehp_runs; do
  [ -f "$d/submit_all.sh" ] && { cd "$d"; break; }
done
[ -f submit_all.sh ] || { echo "no bundle found in ~/ehp_protocol or ~/ehp_runs (rename it on Wahab first)"; exit 1; }
echo "bundle: $PWD"

MODELS="gcn gat gin sage mvgnn graphormer gps_lap gps_rwse"
HP_TRIALS=8; HP_FOLDS=3; SEEDS=3; EXPECT=80
FEAT=EHP_tox21_dili/data/published_features
# the job runs with cwd = $PWD/EHP_tox21_dili (jobs/protocol.slurm calls
# python/run_ehp_models.py, and ROOT = that file's parent.parent), while
# this script runs from the bundle root -- so --features-from is passed
# as an ABSOLUTE path, which is correct from either directory
FEAT_ABS="$PWD/EHP_tox21_dili/data/published_features"
RESULTS=EHP_tox21_dili/results

# endpoint:arm:expected-total-features   (Excel Table S4)
TARGETS="DILI:structure:140 DILI:assay_new_only:40 DILI:assay_old_only:60
         DILI:assay_new_structure:160 DILI:assay_old_structure:160
         DICT:structure:100 DICT:assay_new_only:20 DICT:assay_old_only:60
         DICT:assay_new_structure:60 DICT:assay_old_structure:60"

echo "=== checking the ten feature lists ==="
for t in $TARGETS; do
  IFS=: read -r ep arm want <<<"$t"
  f="$FEAT/${ep}_${arm}.csv"
  [ -s "$f" ] || { echo "ABORT: missing $f"; exit 1; }
  n=$(($(wc -l < "$f") - 1))
  [ "$n" = "$want" ] || { echo "ABORT: $f has $n features, expected $want"; exit 1; }
  echo "  $ep/$arm  $n features  OK"
done

submit () {
  local tag="$1"; shift
  printf '%s\n' "$@" > "runs/${tag}.args"
  local out; out=$(sbatch --job-name="ehp_$tag" \
    --export="ALL,TAG=$tag,SEEDS=$SEEDS" jobs/protocol.slurm)
  echo "  submitted $tag as ${out##* }"
}

STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs runs "$RESULTS"

# a stale run dir makes run_ehp_models.py skip its repeats and reuse search.json,
# so every target run dir is moved aside first, in whichever results
# subdirectory holds it, and the sweep is then asserted to be complete
echo
echo "=== sweeping stale run dirs aside ==="
for t in $TARGETS; do
  IFS=: read -r ep arm want <<<"$t"
  lc=$(echo "$ep" | tr 'A-Z' 'a-z')
  moved=0
  for sub in "$RESULTS"/*/; do
    [ -d "$sub" ] || continue
    case "$sub" in *_superseded_*) continue ;; esac
    for rd in "$sub"E_${lc}_${arm}_*; do
      [ -d "$rd" ] || continue
      mkdir -p "$sub/_superseded_$STAMP"; mv "$rd" "$sub/_superseded_$STAMP"/
      moved=$((moved+1))
    done
  done
  left=$(find "$RESULTS" -maxdepth 2 -type d -name "E_${lc}_${arm}_*" \
         -not -path '*_superseded_*' | wc -l | tr -d ' ')
  [ "$left" = 0 ] || { echo "ABORT: $left run dir(s) remain for $ep/$arm"; exit 1; }
  echo "  $ep/$arm: moved $moved"
done

n=0
for t in $TARGETS; do
  IFS=: read -r ep arm want <<<"$t"
  lc=$(echo "$ep" | tr 'A-Z' 'a-z')
  echo
  echo "=== $ep / $arm  ($want features from Table S5) ==="
  for m in $MODELS; do
    submit "E_${lc}_${arm}_${m}" \
      --model "$m" --arm "$arm" --endpoint "$ep" \
      --tabular selected --select-scope full \
      --sel-method xgboost --cutoff "$want" \
      --features-from "$FEAT_ABS/${ep}_${arm}.csv" \
      --extra-encoder 128 \
      --protocol threshold --no-early-stop \
      --hp-mode once --hp-trials "$HP_TRIALS" --hp-folds "$HP_FOLDS"
    n=$((n+1))
  done
done

echo
echo "submitted $n runs (expected $EXPECT)"
echo "running $(squeue -u "$USER" -t RUNNING -h | wc -l)  pending $(squeue -u "$USER" -t PENDING -h | wc -l)"
