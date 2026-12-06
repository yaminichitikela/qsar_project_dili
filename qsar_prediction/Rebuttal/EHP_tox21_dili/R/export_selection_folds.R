# ==============================================================================
# HONEST selection statistics: the authors' four selectors run inside each
# training fold separately, never on the full dataset.
#
# This is the counterpart of export_selection_pool.R.  Output from this script
# is honest -- fold k's statistics see only fold k's training compounds --
# so a model using them is honestly evaluated and directly comparable to the
# authors' own per-fold variant (feature_selection_on_training_data.R).
#
# Usage:
#   Rscript R/export_selection_folds.R <data.csv> <pool> <split_root> <out_dir>
# ==============================================================================

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4)
  stop("usage: export_selection_folds.R <data.csv> <pool> <split_root> <out_dir>")
DATA <- args[1]; POOL <- args[2]; SPLITS <- args[3]; OUT <- args[4]
N_REPEATS <- if (length(args) >= 5) as.integer(args[5]) else 20L
stopifnot(POOL %in% c("bits", "assay", "both"))

self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
source(file.path(dirname(normalizePath(self)), "selection_core.R"))

dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
d <- read.csv(DATA, check.names = FALSE)
all_feats <- setdiff(colnames(d), c("Mapping.ID", "endpoint"))
bits  <- grep("^V[0-9]+$", all_feats, value = TRUE)
assay <- grep("^tox21\\.", all_feats, value = TRUE)
pool <- switch(POOL, bits = bits, assay = assay, both = c(assay, bits))
stopifnot(length(pool) > 1)

cat("data   :", DATA, "\n")
cat("pool   :", POOL, "->", length(pool), "features\n")
cat("splits :", SPLITS, "\n")
cat("out    :", OUT, "\n\n")

for (k in seq_len(N_REPEATS)) {
  f <- file.path(OUT, sprintf("fold_%02d.csv", k))
  if (file.exists(f) && file.info(f)$size > 0) {
    cat(sprintf("fold %2d already done, skipping\n", k)); next
  }
  ids <- read.csv(file.path(SPLITS, paste0("repeat_", k),
                            paste0("repeat_", k, "-test_ids.csv")))$Mapping.ID
  tr <- d[!d$Mapping.ID %in% ids, , drop = FALSE]
  stopifnot(nrow(tr) > 0, !any(tr$Mapping.ID %in% ids))
  X <- as.matrix(tr[, pool]); storage.mode(X) <- "double"
  y <- as.numeric(tr$endpoint)
  st <- selection_stats(X, y, seed = 2020 + k)
  write.csv(stats_to_df(st), f, row.names = FALSE)
  cat(sprintf("fold %2d | train %4d compounds | wrote %s\n", k, nrow(tr), basename(f)))
}
cat("\ndone:", length(list.files(OUT, pattern = "^fold_.*csv$")), "folds in", OUT, "\n")
