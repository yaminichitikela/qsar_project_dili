# ==============================================================================
# Graph neural networks as additional model families inside the authors' own
# R pipeline.
#
# This is written as an EXTENSION of machine_learning_models.R (deposited at
# github.com/TX-2017/machine-learning), not as a replacement. It keeps:
#
#   * their repeat_* folder layout and their train/test CSVs, produced by
#     split_training_test.R with set.seed(k) + splitstackshape::stratified
#   * their metric definitions -- calc_binary_metrics() below is copied verbatim
#     from machine_learning_models.R lines 200-250, including the decision that
#     the threshold is Youden's index taken on the TEST set
#   * their output shape: one metrics row per (repeat, model)
#
# and adds:
#
#   * RUN_GRAPH_MODELS -- gcn, gat, gin, sage, gps_lap, gps_rwse, graphormer
#
# Their five classifiers read the fingerprint columns V1..V1024. A graph network
# cannot: it needs the molecule. So each graph family is scored by handing the
# repeat's Mapping.IDs to python/graph_bridge.py, which looks up the SMILES,
# builds the molecular graphs, trains on the training fold and returns a
# probability for every test compound -- exactly the contract their own model
# scorers satisfy (a probability vector for class "1" on the test set).
#
# Everything the bridge sees is the training fold plus the test Mapping.IDs.
# Test labels are never passed to it.
#
# Usage:
#   Rscript R/graph_models_extension.R splits/structure_only \
#           data/structure_only_1063.csv results/r_extension
# ==============================================================================

rm(list = ls())

args <- commandArgs(trailingOnly = TRUE)
split_root <- if (length(args) >= 1) args[1] else "splits/structure_only"
data_file  <- if (length(args) >= 2) args[2] else "data/structure_only_1063.csv"
out_root   <- if (length(args) >= 3) args[3] else "results/r_extension"
endpoint   <- if (length(args) >= 4) args[4] else "DILI"

RUN_GRAPH_MODELS <- strsplit(Sys.getenv("RUN_GRAPH_MODELS",
                   unset = "gcn,gat,gin,sage,gps_lap,gps_rwse,graphormer"), ",")[[1]]
N_REPEATS <- as.integer(Sys.getenv("N_REPEATS", unset = "20"))
PYTHON <- Sys.getenv("PYTHON_BIN", unset = "python3")
BRIDGE <- file.path("python", "graph_bridge.py")

suppressPackageStartupMessages(library(pROC))

dir.create(out_root, recursive = TRUE, showWarnings = FALSE)
cat("splits   :", split_root, "\n")
cat("data     :", data_file, "\n")
cat("output   :", out_root, "\n")
cat("models   :", paste(RUN_GRAPH_MODELS, collapse = ", "), "\n")
cat("R        :", R.version.string, "\n\n")

################################################################################
# Metrics -- copied verbatim from their machine_learning_models.R (lines 200-250)
# so that a graph model and their Random Forest are scored by identical code.
# mltools is archived on CRAN, so mcc() is implemented inline from the standard
# formula; it agrees with mltools::mcc to floating-point precision.
################################################################################

mcc <- function(preds, actuals) {
  tp <- sum(actuals == 1 & preds == 1); tn <- sum(actuals == 0 & preds == 0)
  fp <- sum(actuals == 0 & preds == 1); fn <- sum(actuals == 1 & preds == 0)
  denom <- sqrt(as.numeric(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
  if (denom == 0) return(0)
  (as.numeric(tp) * tn - as.numeric(fp) * fn) / denom
}

calc_binary_metrics <- function(scores, actuals) {
  actuals <- as.numeric(as.character(actuals))
  scores  <- as.numeric(scores)

  ok <- complete.cases(scores, actuals)
  scores  <- scores[ok]
  actuals <- actuals[ok]

  na_row <- data.frame(auc = NA_real_, threshold = NA_real_, sensitivity = NA_real_,
                       specificity = NA_real_, accuracy = NA_real_,
                       balanced_accuracy = NA_real_, mcc = NA_real_,
                       n_test = length(actuals))

  if (length(scores) == 0 || length(unique(actuals)) < 2 || length(unique(scores)) < 2) {
    return(na_row)
  }

  modelroc <- roc(actuals, scores, levels = c(0, 1), direction = "<", quiet = TRUE)
  auc_value <- as.numeric(auc(modelroc))

  # Youden's J, taken on the test set -- their choice, preserved here so the
  # comparison is like for like. The clean alternative is reported separately
  # by python/score.py.
  cutoff <- as.numeric(coords(modelroc, "best", ret = "threshold", transpose = FALSE)$threshold)
  cutoff <- cutoff[is.finite(cutoff)]
  cutoff <- if (length(cutoff) == 0) stats::median(scores, na.rm = TRUE) else cutoff[1]

  predicted <- ifelse(scores >= cutoff, 1, 0)
  tp <- sum(actuals == 1 & predicted == 1); tn <- sum(actuals == 0 & predicted == 0)
  fp <- sum(actuals == 0 & predicted == 1); fn <- sum(actuals == 1 & predicted == 0)

  sensitivity <- ifelse((tp + fn) == 0, NA_real_, tp / (tp + fn))
  specificity <- ifelse((tn + fp) == 0, NA_real_, tn / (tn + fp))

  data.frame(
    auc = auc_value,
    threshold = cutoff,
    sensitivity = sensitivity,
    specificity = specificity,
    accuracy = mean(actuals == predicted),
    balanced_accuracy = mean(c(sensitivity, specificity), na.rm = TRUE),
    mcc = mcc(as.numeric(predicted), as.numeric(actuals)),
    n_test = length(actuals)
  )
}

################################################################################
# Graph model scorer -- the same contract as their nb/svm/rf/nnet/xgboost
# scorers: given a repeat, return P(class 1) for every test compound.
################################################################################

graph_scorer <- function(arch, repeat_dir, k, prob_dir) {
  train_file <- file.path(repeat_dir, paste0("repeat_", k, "-traindata.csv"))
  test_file  <- file.path(repeat_dir, paste0("repeat_", k, "-testdata.csv"))
  if (!file.exists(train_file) || !file.exists(test_file)) {
    stop("missing split files in ", repeat_dir)
  }

  tr <- read.csv(train_file, header = TRUE, check.names = FALSE)
  te <- read.csv(test_file,  header = TRUE, check.names = FALSE)

  tmp_tr <- tempfile(fileext = ".csv")
  tmp_te <- tempfile(fileext = ".csv")
  tmp_out <- tempfile(fileext = ".csv")
  on.exit(unlink(c(tmp_tr, tmp_te, tmp_out)), add = TRUE)

  # training fold goes over with its labels; the test fold goes over as IDs only
  write.csv(tr[, c("Mapping.ID", "endpoint")], tmp_tr, row.names = FALSE)
  write.csv(te[, "Mapping.ID", drop = FALSE], tmp_te, row.names = FALSE)

  status <- system2(PYTHON, c(BRIDGE,
                              "--arch", arch,
                              "--train", shQuote(tmp_tr),
                              "--test", shQuote(tmp_te),
                              "--data", shQuote(data_file),
                              "--seed", k,
                              "--out", shQuote(tmp_out)),
                    stdout = TRUE, stderr = TRUE)
  if (!file.exists(tmp_out)) {
    cat(paste(status, collapse = "\n"), "\n")
    stop("graph_bridge.py produced no output for ", arch, " repeat ", k)
  }

  p <- read.csv(tmp_out, header = TRUE)
  # align the returned probabilities to the test rows, by ID
  idx <- match(te$Mapping.ID, p$Mapping.ID)
  if (any(is.na(idx))) stop("bridge did not score every test compound")
  list(scores = p$p[idx], actuals = te$endpoint)
}

################################################################################
# Driver
################################################################################

all_rows <- list()

for (arch in RUN_GRAPH_MODELS) {
  prob_dir <- file.path(out_root, arch)
  dir.create(prob_dir, recursive = TRUE, showWarnings = FALSE)
  cat("==== ", arch, " ====\n", sep = "")

  for (k in 1:N_REPEATS) {
    repeat_dir <- file.path(split_root, paste0("repeat_", k))
    res <- tryCatch(graph_scorer(arch, repeat_dir, k, prob_dir),
                    error = function(e) { message("  repeat ", k, " -> ",
                                                  conditionMessage(e)); NULL })
    if (is.null(res)) next

    m <- calc_binary_metrics(res$scores, res$actuals)
    m$model <- arch
    m$repeat_id <- k
    m$endpoint <- endpoint
    all_rows[[length(all_rows) + 1]] <- m

    # also persist probabilities so python/score.py can report the clean column
    write.csv(data.frame(Mapping.ID = read.csv(
                  file.path(repeat_dir, paste0("repeat_", k, "-testdata.csv")),
                  check.names = FALSE)$Mapping.ID,
                         y = res$actuals, p = res$scores),
              file.path(prob_dir, sprintf("repeat_%02d_test.csv", k)),
              row.names = FALSE)

    cat(sprintf("  repeat %2d | AUC %.3f | BA %.3f | MCC %.3f | n %d\n",
                k, m$auc, m$balanced_accuracy, m$mcc, m$n_test))
  }
}

metrics <- do.call(rbind, all_rows)
write.csv(metrics, file.path(out_root, "graph_metrics_per_repeat.csv"), row.names = FALSE)

# their summary form: mean +/- SD across repeats, per model
summary_df <- do.call(rbind, lapply(split(metrics, metrics$model), function(d) {
  d <- d[!is.na(d$auc), ]
  data.frame(model = d$model[1], n_repeats = nrow(d),
             auc = sprintf("%.3f+/-%.3f", mean(d$auc), sd(d$auc)),
             ba  = sprintf("%.3f+/-%.3f", mean(d$balanced_accuracy), sd(d$balanced_accuracy)),
             mcc = sprintf("%.3f+/-%.3f", mean(d$mcc), sd(d$mcc)))
}))
write.csv(summary_df, file.path(out_root, "graph_summary.csv"), row.names = FALSE)

cat("\n==== summary, scored by their calc_binary_metrics ====\n")
print(summary_df, row.names = FALSE)
cat("\nwrote", file.path(out_root, "graph_metrics_per_repeat.csv"), "and graph_summary.csv\n")
