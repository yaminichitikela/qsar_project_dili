# ==============================================================================
# The authors' four feature selectors, in one place.
#
# Transcribed from their deposited Feature selection.R and verified against
# Table S3's published "Number of structures"/"Number of assays" columns.  This
# file is the single source of truth: export_selection_pool.R sources it, and
# its output is checked against the statistics reproduce_published_cells.R
# cached, so the two cannot silently diverge.
#
# XGB_PARAMS / XGB_NROUNDS are their values, not ours.
# ==============================================================================

suppressPackageStartupMessages({
  library(randomForest); library(xgboost); library(ROCR)
})

XGB_PARAMS  <- list(objective = "binary:logistic", eval_metric = "error",
                    max_depth = 3, eta = 0.01, gamma = 1,
                    colsample_bytree = 0.5, min_child_weight = 1)
XGB_NROUNDS <- 1000

# their safe_auc: a single-feature ROC, flipped when it lands below 0.5
safe_auc <- function(fv, ep) {
  if (length(unique(fv)) < 2) return(0.5)
  a <- ROCR::performance(ROCR::prediction(fv, ep), "auc")@y.values[[1]]
  if (is.na(a)) return(0.5)
  if (a < 0.5) a <- 1 - a
  a
}

# X must be a numeric matrix of 0/1 columns; y a 0/1 vector.
# NOTE the Gain and Gini rankings depend on which columns are in X, so X must
# be exactly the feature pool the arm selects from -- restricting a ranking
# computed on a larger pool afterwards is NOT equivalent.
selection_stats <- function(X, y, seed = 2020) {
  set.seed(seed)
  pv <- apply(X, 2, function(v) {
    if (length(unique(v)) < 2) return(1)
    fisher.test(table(factor(v, 0:1), factor(y, 0:1)),
                alternative = "two.sided")$p.value })
  au <- apply(X, 2, safe_auc, ep = y)
  bst <- xgb.train(params = XGB_PARAMS, data = xgb.DMatrix(X, label = y),
                   nrounds = XGB_NROUNDS, verbose = 0)
  imp <- xgb.importance(colnames(X), model = bst)
  gain_rank <- imp$Feature[order(imp$Gain, decreasing = TRUE)]
  rf <- randomForest(x = X, y = as.factor(y), importance = TRUE)
  gi <- randomForest::importance(rf)[, "MeanDecreaseGini"]
  list(pvalue = pv, auc = au, gain_rank = gain_rank,
       gini_rank = names(sort(gi, decreasing = TRUE)))
}

stats_to_df <- function(st) {
  feats <- names(st$pvalue)
  data.frame(feature   = feats,
             pvalue    = as.numeric(st$pvalue[feats]),
             auc       = as.numeric(st$auc[feats]),
             gain_rank = match(feats, st$gain_rank),
             gini_rank = match(feats, st$gini_rank),
             stringsAsFactors = FALSE)
}
