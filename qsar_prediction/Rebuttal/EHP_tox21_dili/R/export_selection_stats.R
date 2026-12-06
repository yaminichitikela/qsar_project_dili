# Dump the cached full-dataset selection statistics to CSV so the Python side
# can apply the authors' own feature ranking without recomputing it.
args <- commandArgs(trailingOnly = TRUE)
rds <- args[1]; out <- args[2]
st <- readRDS(rds)
feats <- names(st$pvalue)
d <- data.frame(
  feature    = feats,
  pvalue     = as.numeric(st$pvalue[feats]),
  auc        = as.numeric(st$auc[feats]),
  gain_rank  = match(feats, st$gain_rank),
  gini_rank  = match(feats, st$gini_rank),
  stringsAsFactors = FALSE)
write.csv(d, out, row.names = FALSE)
cat("wrote", out, "|", nrow(d), "features |",
    sum(!is.na(d$gain_rank)), "with nonzero Gain\n")
