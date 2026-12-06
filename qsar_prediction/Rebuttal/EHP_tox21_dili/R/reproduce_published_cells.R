# ==============================================================================
# Stage 2: re-run the authors' own five classifiers on their own splits, under
# their own feature selection, and put the result next to every published
# structure-only cell of Excel Table S3.
#
# Nothing here is our method. The classifier calls are transcribed from
# machine_learning_models.R section 5 (model_scorers), including the details
# that matter:
#   nb      e1071::naiveBayes(x = numeric 0/1 columns, y = factor, laplace = 1)
#           -- numeric columns mean e1071 uses a GAUSSIAN density, not Bernoulli
#   svm     e1071::svm(scale = FALSE, probability = TRUE)  -- radial, cost 1
#   rf      randomForest(x, y = factor) at package defaults (ntree 500)
#   nnet    nnet(size = 10, maxit = 200, linout = FALSE) on a 0/1 numeric y
#   xgboost xgb.train(their params, nrounds = 1000)
# and the metrics come from calc_binary_metrics(), copied from their lines
# 200-250, which takes the decision threshold as Youden's J ON THE TEST SET.
#
# --scope full   selection computed once on the whole dataset  (what their
#                Feature selection.R does, and what the published cells need)
# --scope train  the same selection confined to each training fold (honest)
#
# Usage: Rscript R/reproduce_published_cells.R DILI full
# ==============================================================================
rm(list = ls())
suppressPackageStartupMessages({
  library(e1071); library(randomForest); library(nnet)
  library(xgboost); library(ROCR); library(pROC)
})

args     <- commandArgs(trailingOnly = TRUE)
ENDPOINT <- if (length(args) >= 1) args[1] else "DILI"
SCOPE    <- if (length(args) >= 2) args[2] else "full"
N_REPEATS<- if (length(args) >= 3) as.integer(args[3]) else 20L
# ARM selects which of Table S3's feature arms to reproduce:
#   structure -> "Structure only"            (1024 fingerprint bits)
#   new       -> "Assay (new) + Structure"   (262 expanded-panel assays + bits)
#   old       -> "Assay (old) + Structure"   (227 legacy-panel assays + bits)
#   new_only  -> "Assay only (new)"        (262 expanded-panel assays, no bits)
#   old_only  -> "Assay only (old)"        (227 legacy-panel assays, no bits)
ARM      <- if (length(args) >= 4) args[4] else "structure"
stopifnot(SCOPE %in% c("full", "train"))
stopifnot(ARM %in% c("structure", "new", "old", "new_only", "old_only"))

lc <- tolower(ENDPOINT)
POOL <- "all"
if (ARM == "structure") {
  DATA_FILE  <- if (ENDPOINT == "DILI") "data/structure_only_1063.csv" else "data/structure_only_dict.csv"
  SPLIT_ROOT <- if (ENDPOINT == "DILI") "splits/structure_only" else "splits/structure_only_dict"
  CELL_FILE  <- "data/published_cells.csv"
} else if (ARM %in% c("new", "old")) {
  DATA_FILE  <- sprintf("data/assay_%s_structure_%s.csv", ARM, lc)
  SPLIT_ROOT <- sprintf("splits/assay_%s_%s", ARM, lc)
  CELL_FILE  <- "data/published_cells_assay.csv"
} else {
  # the assay-only arms share the matrices and splits of their "+ Structure"
  # counterparts; only the feature POOL differs -- the fingerprint bits are
  # excluded, so selection ranks assay readouts alone.  That matters for the
  # RF-Gini and XGBoost-Gain selectors, whose rankings depend on the pool.
  panel      <- sub("_only$", "", ARM)
  DATA_FILE  <- sprintf("data/assay_%s_structure_%s.csv", panel, lc)
  SPLIT_ROOT <- sprintf("splits/assay_%s_%s", panel, lc)
  CELL_FILE  <- "data/published_cells_all_arms.csv"
  POOL       <- "assay"
}
LABEL   <- paste0(ENDPOINT, "_", ARM)
OUT_DIR <- "results/reproduce_published"
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

XGB_PARAMS  <- list(objective="binary:logistic", eval_metric="error", max_depth=3,
                    eta=0.01, gamma=1, colsample_bytree=0.5, min_child_weight=1)
XGB_NROUNDS <- 1000
NNET_CFG    <- list(size=10, MaxNWts=100000, maxit=200)

# ---- their metrics, verbatim -------------------------------------------------
mcc <- function(preds, actuals) {
  tp <- sum(actuals==1 & preds==1); tn <- sum(actuals==0 & preds==0)
  fp <- sum(actuals==0 & preds==1); fn <- sum(actuals==1 & preds==0)
  den <- sqrt(as.numeric(tp+fp)*(tp+fn)*(tn+fp)*(tn+fn))
  if (den == 0) return(0)
  (as.numeric(tp)*tn - as.numeric(fp)*fn)/den
}
calc_binary_metrics <- function(scores, actuals) {
  actuals <- as.numeric(as.character(actuals)); scores <- as.numeric(scores)
  ok <- complete.cases(scores, actuals); scores <- scores[ok]; actuals <- actuals[ok]
  if (length(scores)==0 || length(unique(actuals))<2 || length(unique(scores))<2)
    return(data.frame(auc=NA_real_, ba=NA_real_, mcc=NA_real_))
  r <- roc(actuals, scores, levels=c(0,1), direction="<", quiet=TRUE)
  cut <- as.numeric(coords(r, "best", ret="threshold", transpose=FALSE)$threshold)
  cut <- cut[is.finite(cut)]; cut <- if (!length(cut)) median(scores) else cut[1]
  pred <- ifelse(scores >= cut, 1, 0)
  tp <- sum(actuals==1 & pred==1); tn <- sum(actuals==0 & pred==0)
  fp <- sum(actuals==0 & pred==1); fn <- sum(actuals==1 & pred==0)
  sn <- if ((tp+fn)==0) NA_real_ else tp/(tp+fn)
  sp <- if ((tn+fp)==0) NA_real_ else tn/(tn+fp)
  data.frame(auc=as.numeric(auc(r)), ba=mean(c(sn,sp), na.rm=TRUE),
             mcc=mcc(pred, actuals))
}

# ---- their four selection statistics ----------------------------------------
safe_auc <- function(fv, ep) {
  if (length(unique(fv)) < 2) return(0.5)
  a <- ROCR::performance(ROCR::prediction(fv, ep), "auc")@y.values[[1]]
  if (is.na(a)) return(0.5)
  if (a < 0.5) a <- 1 - a
  a
}
selection_stats <- function(X, y, seed = 2020) {
  set.seed(seed)
  pv <- apply(X, 2, function(v) {
    if (length(unique(v)) < 2) return(1)
    fisher.test(table(factor(v,0:1), factor(y,0:1)), alternative="two.sided")$p.value })
  au <- apply(X, 2, safe_auc, ep = y)
  bst <- xgb.train(params=XGB_PARAMS, data=xgb.DMatrix(X, label=y),
                   nrounds=XGB_NROUNDS, verbose=0)
  imp <- xgb.importance(colnames(X), model=bst)
  gain_rank <- imp$Feature[order(imp$Gain, decreasing=TRUE)]
  rf <- randomForest(x=X, y=as.factor(y), importance=TRUE)
  gi <- randomForest::importance(rf)[, "MeanDecreaseGini"]
  list(pvalue=pv, auc=au, gain_rank=gain_rank,
       gini_rank=names(sort(gi, decreasing=TRUE)))
}
pick <- function(st, method, cutoff, all_feats) {
  f <- switch(method,
    fisher  = names(st$pvalue)[st$pvalue <= cutoff],
    auc     = names(st$auc)[st$auc >= cutoff],
    xgboost = head(st$gain_rank, as.integer(cutoff)),
    rf      = head(st$gini_rank, as.integer(cutoff)))
  intersect(f, all_feats)
}

# ---- their five classifiers, transcribed ------------------------------------
score_model <- function(model, tr, te, feats, seed) {
  trx <- tr[, feats, drop=FALSE]; tex <- te[, feats, drop=FALSE]
  yf  <- as.factor(tr$endpoint)
  set.seed(seed)
  switch(model,
    nb = { fit <- naiveBayes(x=trx, y=yf, laplace=1)
           predict(fit, tex, type="raw")[, "1"] },
    svm = { fit <- svm(x=trx, y=yf, scale=FALSE, probability=TRUE)
            p <- predict(fit, tex, probability=TRUE)
            pr <- attr(p, "probabilities")
            if ("1" %in% colnames(pr)) pr[, "1"] else as.numeric(p) },
    rf = { fit <- randomForest(x=trx, y=yf)
           pr <- predict(fit, tex, type="prob")
           if ("1" %in% colnames(pr)) pr[, "1"] else pr[, ncol(pr)] },
    nnet = { fit <- nnet(x=as.matrix(trx), y=as.numeric(as.character(tr$endpoint)),
                         size=NNET_CFG$size, MaxNWts=NNET_CFG$MaxNWts,
                         maxit=NNET_CFG$maxit, linout=FALSE, trace=FALSE)
             as.numeric(predict(fit, as.matrix(tex), type="raw")) },
    xgboost = { bst <- xgb.train(params=XGB_PARAMS,
                  data=xgb.DMatrix(as.matrix(trx),
                                   label=as.numeric(as.character(tr$endpoint))),
                  nrounds=XGB_NROUNDS, verbose=0)
                predict(bst, xgb.DMatrix(as.matrix(tex))) })
}

# ---- driver ------------------------------------------------------------------
cells <- read.csv(CELL_FILE)
cells <- cells[cells$endpoint == ENDPOINT, ]
if (ARM %in% c("new", "old")) {
  cells <- cells[cells$arm == ARM, ]
} else if (ARM %in% c("new_only", "old_only")) {
  cells <- cells[cells$arm == paste0("assay_", ARM), ]
  cells$pub_nfeat <- cells$pub_nassay
}
stopifnot(nrow(cells) > 0)
d <- read.csv(DATA_FILE, check.names=FALSE)
all_feats <- setdiff(colnames(d), c("Mapping.ID","endpoint"))
if (POOL == "assay") all_feats <- grep("^tox21\\.", all_feats, value = TRUE)
stopifnot(length(all_feats) > 1)
Xfull <- as.matrix(d[, all_feats]); storage.mode(Xfull) <- "double"
yfull <- as.numeric(d$endpoint)

cat("endpoint :", ENDPOINT, "| arm", ARM, "|", nrow(d), "compounds |",
    length(all_feats), "features\n")
cat("data     :", DATA_FILE, "\n")
cat("splits   :", SPLIT_ROOT, "\n")
cat("scope    :", SCOPE, if (SCOPE=="full") "<-- selection sees every compound" else "<-- honest", "\n")
cat("cells    :", nrow(cells), "\n\n")

st_full <- NULL
if (SCOPE == "full") {
  rds <- file.path(OUT_DIR, paste0("selection_", LABEL, ".rds"))
  if (file.exists(rds)) { st_full <- readRDS(rds)
    cat("reusing cached full-data selection statistics\n")
  } else { cat("computing full-data selection statistics ...\n")
    st_full <- selection_stats(Xfull, yfull)
    saveRDS(st_full, rds)
    cat("cached full-data selection statistics to", rds, "\n") }
}

splits <- lapply(1:N_REPEATS, function(k) {
  tr <- read.csv(file.path(SPLIT_ROOT, paste0("repeat_",k),
                           paste0("repeat_",k,"-traindata.csv")), check.names=FALSE)
  te <- read.csv(file.path(SPLIT_ROOT, paste0("repeat_",k),
                           paste0("repeat_",k,"-testdata.csv")), check.names=FALSE)
  list(tr=tr, te=te)
})

st_train <- NULL
if (SCOPE == "train") {
  cat("computing per-fold selection statistics (20 folds) ...\n")
  st_train <- lapply(1:N_REPEATS, function(k) {
    tr <- splits[[k]]$tr
    Xk <- as.matrix(tr[, all_feats]); storage.mode(Xk) <- "double"
    s <- selection_stats(Xk, as.numeric(tr$endpoint), seed=2020+k)
    cat("  fold", k, "done\n"); s })
}

rows <- list()
for (i in seq_len(nrow(cells))) {
  cl <- cells[i, ]
  per <- list()
  nf <- integer(0)
  for (k in 1:N_REPEATS) {
    st <- if (SCOPE == "full") st_full else st_train[[k]]
    feats <- pick(st, cl$sel_method, cl$cutoff, all_feats)
    if (length(feats) < 2) next
    nf <- c(nf, length(feats))
    p <- tryCatch(score_model(cl$model, splits[[k]]$tr, splits[[k]]$te, feats, 2020+k),
                  error=function(e) { message("   repeat ",k," -> ",conditionMessage(e)); NULL })
    if (is.null(p)) next
    m <- calc_binary_metrics(p, splits[[k]]$te$endpoint)
    m$repeat_id <- k; per[[length(per)+1]] <- m
  }
  pm <- do.call(rbind, per)
  # their own summary code drops repeats whose metrics came back NA
  # (machine_learning_models.R does d <- d[!is.na(d$auc), ]); an all-constant
  # nnet output is such a repeat -- a failed optimisation, not a prediction.
  n_na <- sum(is.na(pm$auc))
  pm <- pm[!is.na(pm$auc), , drop = FALSE]
  r <- data.frame(endpoint=ENDPOINT, arm=ARM, scope=SCOPE, sel_method=cl$sel_method,
    cutoff=cl$cutoff, model=cl$model,
    pub_nfeat=cl$pub_nfeat, our_nfeat=if (length(nf)) round(mean(nf)) else NA,
    n_repeats=nrow(pm), n_dropped=n_na,
    pub_auc=cl$pub_auc, our_auc=mean(pm$auc), our_auc_sd=sd(pm$auc),
    pub_ba=cl$pub_ba,  our_ba=mean(pm$ba),
    pub_mcc=cl$pub_mcc, our_mcc=mean(pm$mcc))
  rows[[length(rows)+1]] <- r
  cat(sprintf("%-8s %-7s %6g %-8s | feats pub %4d ours %4s | AUC pub %.2f ours %.3f (%+.3f) | %2d reps%s\n",
      ENDPOINT, cl$sel_method, cl$cutoff, cl$model, cl$pub_nfeat,
      ifelse(is.na(r$our_nfeat),"NA",r$our_nfeat), cl$pub_auc, r$our_auc,
      r$our_auc - cl$pub_auc, r$n_repeats,
      if (n_na > 0) sprintf(", %d dropped", n_na) else ""))
}
out <- do.call(rbind, rows)
f <- file.path(OUT_DIR, paste0("cells_", LABEL, "_", SCOPE, ".csv"))
write.csv(out, f, row.names=FALSE)
cat("\nmean signed difference in AUC (ours - published): ",
    sprintf("%+.4f", mean(out$our_auc - out$pub_auc)), "\n")
cat("cells within +/-0.02: ", sum(abs(out$our_auc - out$pub_auc) <= 0.02), "/", nrow(out), "\n")
cat("wrote", f, "\n")
