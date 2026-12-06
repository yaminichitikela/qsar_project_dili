# ==============================================================================
# Stage 1 of the reproduction check.
#
# Table S3 reports, for every published cell, a "Number of structures" column:
# how many ECFP4 bits that cell's feature-selection cutoff kept. Those counts
# are a cheap, exact test of the selection step on its own, before any model is
# fitted. A single count per cutoff also implies selection was done once on the
# whole dataset -- per-fold selection would give 20 different counts.
#
# Methods implemented exactly as in their Feature selection.R:
#   fisher  fisher.test(2x2, two.sided)$p.value, keep p <= cutoff
#   auc     ROCR AUC per bit, with their 1-auc flip for auc<0.5, keep >= cutoff
#   xgboost xgb.importance Gain, their params, take top N
#   rf      randomForest(num ~ ., importance=TRUE) MeanDecreaseGini, top N
# ==============================================================================
suppressPackageStartupMessages({library(xgboost); library(randomForest); library(ROCR)})
set.seed(2020)

XGB_PARAMS <- list(objective="binary:logistic", eval_metric="error", max_depth=3,
                   eta=0.01, gamma=1, colsample_bytree=0.5, min_child_weight=1)
XGB_NROUNDS <- 1000

safe_auc <- function(fv, ep) {            # verbatim logic from their safe_auc
  if (length(unique(fv)) < 2) return(0.5)
  a <- ROCR::performance(ROCR::prediction(fv, ep), "auc")@y.values[[1]]
  if (is.na(a)) return(0.5)
  if (a < 0.5) a <- 1 - a
  a
}

for (ep_name in c("DILI","DICT")) {
  f <- if (ep_name=="DILI") "data/structure_only_1063.csv" else "data/structure_only_dict.csv"
  d <- read.csv(f, check.names=FALSE)
  y <- as.numeric(d$endpoint)
  feats <- setdiff(colnames(d), c("Mapping.ID","endpoint"))
  X <- as.matrix(d[, feats]); storage.mode(X) <- "double"
  cat("\n=====", ep_name, ":", nrow(d), "compounds,", length(feats), "bits,",
      sum(y), "positives =====\n")

  pv <- apply(X, 2, function(v) {
    if (length(unique(v)) < 2) return(1)
    fisher.test(table(factor(v, 0:1), factor(y, 0:1)), alternative="two.sided")$p.value })
  au <- apply(X, 2, safe_auc, ep=y)

  bst <- xgb.train(params=XGB_PARAMS, data=xgb.DMatrix(X, label=y),
                   nrounds=XGB_NROUNDS, verbose=0)
  imp <- xgb.importance(colnames(X), model=bst)
  gain_rank <- imp$Feature[order(imp$Gain, decreasing=TRUE)]

  rf <- randomForest(x=X, y=as.factor(y), importance=TRUE)
  gi <- randomForest::importance(rf)[, "MeanDecreaseGini"]
  gini_rank <- names(sort(gi, decreasing=TRUE))

  cat(sprintf("  fisher: p<=0.01 %d | 0.02 %d | 0.05 %d | 0.08 %d | 0.09 %d | 0.10 %d\n",
      sum(pv<=0.01), sum(pv<=0.02), sum(pv<=0.05), sum(pv<=0.08), sum(pv<=0.09), sum(pv<=0.10)))
  cat(sprintf("  auc   : >=0.51 %d | >=0.52 %d | >=0.55 %d\n",
      sum(au>=0.51), sum(au>=0.52), sum(au>=0.55)))
  cat(sprintf("  xgb   : bits with nonzero Gain %d (so top-N is capped at that)\n", length(gain_rank)))
  cat(sprintf("  rf    : bits with nonzero Gini %d\n", sum(gi>0)))

  saveRDS(list(pvalue=pv, auc=au, gain_rank=gain_rank, gini_rank=gini_rank,
               features=feats),
          file.path("results/reproduce_published", paste0("selection_", ep_name, ".rds")))
}
cat("\nsaved selection statistics to results/reproduce_published/\n")
