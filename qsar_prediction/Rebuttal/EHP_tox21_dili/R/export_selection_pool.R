# ==============================================================================
# Full-dataset selection statistics for one arm's feature pool, as CSV for the
# Python side.
#
# !! These statistics see every compound, test folds included.  They exist to
# !! reproduce the authors' protocol, and anything computed from them is
# !! inflated by construction.
#
# Usage:
#   Rscript R/export_selection_pool.R <data.csv> <pool> <out.csv>
# where <pool> is one of:
#   bits    V1..V1024 only                  (Structure only)
#   assay   tox21.* only                    (Assay only arms)
#   both    tox21.* and V1..V1024           (Assay + Structure arms)
# ==============================================================================

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("usage: export_selection_pool.R <data.csv> <pool> <out.csv>")
DATA <- args[1]; POOL <- args[2]; OUT <- args[3]
stopifnot(POOL %in% c("bits", "assay", "both"))

# locate selection_core.R relative to this script, however it was invoked
self <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
core <- file.path(dirname(normalizePath(self)), "selection_core.R")
source(core)

d <- read.csv(DATA, check.names = FALSE)
all_feats <- setdiff(colnames(d), c("Mapping.ID", "endpoint"))
bits  <- grep("^V[0-9]+$", all_feats, value = TRUE)
assay <- grep("^tox21\\.", all_feats, value = TRUE)
pool <- switch(POOL, bits = bits, assay = assay, both = c(assay, bits))
if (length(pool) == 0) stop("pool '", POOL, "' matched no columns in ", DATA)

X <- as.matrix(d[, pool]); storage.mode(X) <- "double"
y <- as.numeric(d$endpoint)
cat("data :", DATA, "\n")
cat("pool :", POOL, "->", length(pool), "features (",
    length(intersect(pool, assay)), "assay,", length(intersect(pool, bits)), "bits )\n")
cat("rows :", nrow(X), "compounds |", sum(y == 1), "positive\n")
cat("computing full-dataset selection statistics (sees the test folds) ...\n")

st <- selection_stats(X, y)
df <- stats_to_df(st)
write.csv(df, OUT, row.names = FALSE)
cat("wrote", OUT, "|", nrow(df), "features |",
    sum(!is.na(df$gain_rank)), "with nonzero Gain |",
    sum(!is.na(df$gini_rank)), "with nonzero Gini\n")
