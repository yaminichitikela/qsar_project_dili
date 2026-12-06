# `EHP_tox21_dili/results/`

Runs on the expanded Tox21 DILI and DICT data sets of Xu et al., under their
evaluation protocol (rung E: full-data feature selection and a Youden
threshold read off the test fold — their two protocol steps, reproduced deliberately
so the comparison is like-for-like).

Nothing in this directory is tracked by git.

## The two comparison folders

| Folder | What it is | Feature block | Status |
|---|---|---|---|
| `rungE_paper/` | **The runs reported in the manuscript** and in the response to reviewers. | Their selection *method and cutoff*, re-derived by running their selector on our own data. DILI structure-only = 160 ECFP4 bits; DICT assay-only (new) = 20 assays. | Reported. Figures, both comparison tables and the manuscript text are built from this. |
| `rungE_tableS5/` | **80 Wahab runs** pulled 2026-12-06, using Xu et al.'s *own* feature lists from their Excel Table S5. | Their assay readouts **verbatim** from Table S5, plus ECFP4 bits at their reported counts chosen by their selector from our fingerprints (their `V<n>` bit indices belong to the CDK/KNIME fingerprint and are not reproducible — their selector run on CDK fingerprints we generated recovers 20 of their 140 DILI bits, against 19 expected by chance, hypergeometric p = 0.45). DILI structure-only = 140 bits; DICT assay-only (new) = 20 assays. | **Staged, not adopted.** Conclusion is unchanged (9/10 cells still above their baseline, DILI still 4/5, no cell changes sides), but DILI margins shrink and all four DILI wins fall within one standard deviation. |

Both folders hold one directory per `E_<endpoint>_<arm>_<model>` run, each with
`meta.json`, `per_repeat.csv` and `repeat_NN_test.csv` per-compound
predictions, plus a `metrics_full_rungE.csv` written by `python/metrics_full.py`.

A run built from a fixed Table S5 list is identifiable by the
`features_from`, `n_assay_features` and `n_bit_features` fields in its
`meta.json`; runs in `rungE_paper/` have no `features_from`.

The paper's tables and text use **`consensus_7`**, not `consensus_8`:
`metrics_full.py` drops `gps_rwse` by default.

## Other folders

| Folder | What it is |
|---|---|
| `nested/`, `nested_wahab/` | Nested hyperparameter tuning, to test whether tuning changes the picture. It does not — the comparison is noise-limited. |
| `reproduce_published/` | Attempts to reproduce Xu et al.'s published numbers, including the honest (per-fold selection) rungs. |

## Deleted

An earlier batch of 16 runs put DILI structure-only at **80** bits, from
reading the cutoff column of their Table S3 rather than Table S5. Those runs
were rejected (the manuscript reports 160) and have been deleted. The DICT
assay-only (new) 20-assay runs from that same batch were merged into
`rungE_paper/` before deletion, so nothing unique was lost. `tools/wahab_pull_s4_fix.sh`
pulled that batch and is now unused.

## Naming

Both runners (`run_ehp_models.py`) default to `results/rungE_incoming/`, a
neutral landing zone, so a fresh run can never write into `rungE_paper/`.
Pulls from Wahab stage into an explicitly named folder instead.

The steps of the authors' evaluation protocol that a run reproduces are
selected with `--protocol` (`earlystop`, `threshold`) and recorded under the
`protocol` key in each run's `meta.json`, alongside `inflated`, which is true
whenever a run reproduces any of them or uses full-data selection. Earlier
runs wrote that key under a different name; every `meta.json` on disk has
been migrated, so the two are not mixed.

**On Wahab the bundle is expected at `~/ehp_protocol`** (with `~/ehp_runs` as
a fallback). The `wahab_*.sh` scripts that are piped to the cluster use that
path; if the cluster directory has not been renamed yet they will report
`no bundle`. Scripts that scan `results/*/` for run dirs work under any
layout.

## Regenerating from `rungE_paper/`

    cd EHP_tox21_dili
    python3 python/metrics_full.py --rung E                  # metrics_full_rungE.csv
    python3 tools/compare_to_published.py --rung E           # vs their Table S3
    python3 tools/make_fig_ehp.py                            # both figures
    python3 tools/make_tex.py                                # both comparison tables

To look at the Table S5 runs instead, pass `--root results/rungE_tableS5`
(the figure and table scripts hard-code `results/rungE_paper`, so change the
path there rather than relying on a flag).

## Pulling the Table S5 runs again

    bash tools/wahab_pull_published.sh            # -> results/rungE_tableS5
    bash tools/wahab_pull_published.sh --force    # discard and re-pull
