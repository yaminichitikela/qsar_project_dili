# ==============================================================================
# Random Forest on the structure-only DILI arm, following the authors' deposited
# pipeline (machine_learning_models.R + feature_selection_on_training_data.R).
#
# Per repeat k = 1..20:
#   1. read their repeat_k train/test matrices
#   2. XGBoost-Gain feature selection ON THE TRAINING FOLD ONLY, with their
#      exact params, take the top N features by Gain (default N = 40, the
#      cutoff Table S3 reports for the best structure-only RF)
#   3. randomForest at package defaults (ntree = 500, mtry = floor(sqrt(p))),
#      y as a factor so this is classification
#   4. write out probabilities only -- no metrics.
#
# Metrics are computed by python/score.py so that every model family in this
# comparison is scored by one piece of code.
#
# Two probability files per repeat:
#   *_test.csv      P(class 1) on the held-out 30%
#   *_trainoob.csv  out-of-bag P(class 1) on the training 70%, used by the
#                   clean scoring column to pick a decision threshold without
#                   ever touching the test set
# ==============================================================================

rm(list = ls())
suppressPackageStartupMessages({
  library(randomForest)
  library(xgboost)
})

args <- commandArgs(trailingOnly = TRUE)
split_root <- if (length(args) >= 1) args[1] else "splits/structure_only"
out_root   <- if (length(args) >= 2) args[2] else "results/structure_only/rf"
TOP_N      <- if (length(args) >= 3) as.integer(args[3]) else 40L
# "train" = select inside each training fold, per feature_selection_on_training_data.R
# "full"  = select once on the whole data set, per the older Feature selection.R,
#           which reads flat whole-data CSVs via dir(dir_path, pattern="\\.csv$")
#           and therefore lets test compounds inform which features are kept.
SEL_SCOPE  <- if (length(args) >= 4) args[4] else "train"
FULL_DATA  <- if (length(args) >= 5) args[5] else "data/structure_only_1063.csv"

stopifnot(SEL_SCOPE %in% c("train", "full"))

cat("splits :", split_root, "\n")
cat("output :", out_root, "\n")
cat("top N  :", TOP_N, "(XGBoost Gain)\n")
cat("scope  :", SEL_SCOPE,
    if (SEL_SCOPE == "full") "<-- full-data selection, as the older script" else "", "\n")
cat("R      :", R.version.string, "\n\n")

dir.create(out_root, recursive = TRUE, showWarnings = FALSE)

# their exact XGBoost configuration, used here only to rank features by Gain
XGB_PARAMS <- list(
  objective = "binary:logistic",
  eval_metric = "error",
  max_depth = 3,
  eta = 0.01,
  gamma = 1,
  colsample_bytree = 0.5,
  min_child_weight = 1
)
XGB_NROUNDS <- 1000

feature_cols <- function(d) setdiff(colnames(d), c("Mapping.ID", "endpoint"))

xgb_gain_rank <- function(d, feats, seed) {
  set.seed(seed)
  dm <- xgb.DMatrix(data = as.matrix(d[, feats, drop = FALSE]), label = d$endpoint)
  bst <- xgb.train(params = XGB_PARAMS, data = dm, nrounds = XGB_NROUNDS, verbose = 0)
  imp <- xgb.importance(feature_names = feats, model = bst)
  imp[order(imp$Gain, decreasing = TRUE), ]$Feature
}

# Under the "full" scope the ranking is computed once, on every compound, and
# the same feature set is then reused for all 20 repeats.
feats_full <- NULL
if (SEL_SCOPE == "full") {
  dfull <- read.csv(FULL_DATA, header = TRUE, check.names = FALSE)
  ff <- feature_cols(dfull)
  feats_full <- head(xgb_gain_rank(dfull, ff, seed = 1L), TOP_N)
  cat("selected", length(feats_full), "features on all", nrow(dfull), "compounds\n\n")
}

sel_log <- list()

for (k in 1:20) {
  rk <- file.path(split_root, paste0("repeat_", k))
  tr <- read.csv(file.path(rk, paste0("repeat_", k, "-traindata.csv")),
                 header = TRUE, check.names = FALSE)
  te <- read.csv(file.path(rk, paste0("repeat_", k, "-testdata.csv")),
                 header = TRUE, check.names = FALSE)

  feats_all <- feature_cols(tr)

  # ---- 1. XGBoost-Gain feature selection ----------------------------------
  # colsample_bytree draws on the RNG, so seed for reproducibility. The authors'
  # feature-selection script sets no seed here; this is the one addition.
  feats <- if (SEL_SCOPE == "full") feats_full
           else head(xgb_gain_rank(tr, feats_all, seed = k), TOP_N)

  # ---- 2. Random Forest, package defaults ---------------------------------
  tr$num <- as.factor(as.character(tr$endpoint))
  set.seed(k)
  fit <- randomForest(x = tr[, feats, drop = FALSE], y = tr$num)

  pos <- if ("1" %in% colnames(fit$votes)) "1" else colnames(fit$votes)[ncol(fit$votes)]

  pr_te <- predict(fit, te[, feats, drop = FALSE], type = "prob")
  p_te <- if (pos %in% colnames(pr_te)) pr_te[, pos] else pr_te[, ncol(pr_te)]

  p_oob <- fit$votes[, pos]   # out-of-bag P(class 1) on the training fold

  write.csv(data.frame(Mapping.ID = te$Mapping.ID, y = te$endpoint, p = as.numeric(p_te)),
            file.path(out_root, sprintf("repeat_%02d_test.csv", k)), row.names = FALSE)
  write.csv(data.frame(Mapping.ID = tr$Mapping.ID, y = tr$endpoint, p = as.numeric(p_oob)),
            file.path(out_root, sprintf("repeat_%02d_trainoob.csv", k)), row.names = FALSE)

  sel_log[[k]] <- data.frame(repeat_id = k, n_selected = length(feats),
                             features = paste(feats, collapse = " "))

  cat(sprintf("repeat %2d | train %4d | test %4d | %d feats | mean p(test) %.3f\n",
              k, nrow(tr), nrow(te), length(feats), mean(p_te)))
}

write.csv(do.call(rbind, sel_log),
          file.path(out_root, "selected_features.csv"), row.names = FALSE)
cat("\nwrote probabilities + selected_features.csv to", out_root, "\n")
