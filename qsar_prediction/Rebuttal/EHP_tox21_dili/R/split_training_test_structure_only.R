# ==============================================================================
# 20 x stratified 70/30 splits for the EHP 2026 structure-only DILI arm.
#
# This is the authors' own split_training_test.R (deposited at
# github.com/TX-2017/machine-learning) with three changes and nothing else:
#   1. the hardcoded Windows input path replaced by a POSIX path
#   2. the file loop collapsed to our single input file (their loop body began
#      with a stray `i = 1`, so it only ever processed the first file anyway)
#   3. an extra, compact test-ID list written per repeat so the Python side can
#      read the same splits without parsing 20 full feature matrices
#
# Everything that determines the splits is untouched:
#   set.seed(k) for k = 1..20, then splitstackshape::stratified(df1, "endpoint", .3)
#
# R's sample() RNG stream last changed in R 3.6.0, so any R >= 3.6 reproduces
# the seeds used by the paper (R 4.2.1) exactly.
# ==============================================================================

rm(list = ls())
library(splitstackshape)

args <- commandArgs(trailingOnly = TRUE)
in_file <- if (length(args) >= 1) args[1] else "data/structure_only_1063.csv"
out_root <- if (length(args) >= 2) args[2] else "splits/structure_only"

cat("input :", in_file, "\n")
cat("output:", out_root, "\n")
cat("R     :", R.version.string, "\n\n")

dir.create(out_root, recursive = TRUE, showWarnings = FALSE)
repeat_folders <- file.path(out_root, paste0("repeat_", 1:20))
invisible(lapply(repeat_folders, dir.create, recursive = TRUE, showWarnings = FALSE))

df1 <- read.csv(in_file, header = TRUE, stringsAsFactors = FALSE)
cat("last column (endpoint):", colnames(df1)[ncol(df1)], "\n")
colnames(df1)[ncol(df1)] <- "endpoint"
df1[, -1] <- sapply(df1[, -1], as.numeric)
cat("dim:", dim(df1), "\n")
df1 <- unique(df1)
cat("dim after unique():", dim(df1), "\n")
cat("overall balance:\n"); print(table(df1$endpoint)); cat("\n")

summary_rows <- list()
test_id_list <- list()

for (k in 1:length(repeat_folders)) {
  set.seed(k)
  test_id <- stratified(df1, "endpoint", .3)$Mapping.ID
  test_id_list[[k]] <- sort(unique(test_id))

  test_data  <- unique(df1[df1$Mapping.ID %in% test_id, ])
  train_data <- unique(df1[!df1$Mapping.ID %in% test_id, ])

  overlap <- length(intersect(unique(test_data$Mapping.ID),
                              unique(train_data$Mapping.ID)))
  tt <- table(test_data$endpoint)
  tr <- table(train_data$endpoint)

  cat(sprintf("repeat %2d | train %4d (%3d/%3d) | test %4d (%3d/%3d) | overlap %d\n",
              k, nrow(train_data), tr[["0"]], tr[["1"]],
              nrow(test_data), tt[["0"]], tt[["1"]], overlap))

  if (overlap != 0) stop("train/test ID overlap in repeat ", k)

  # compact test-ID list (what the Python models read)
  write.csv(data.frame(Mapping.ID = test_id_list[[k]]),
            file.path(repeat_folders[k], paste0("repeat_", k, "-test_ids.csv")),
            row.names = FALSE)

  # full matrices, named as their machine_learning_models.R expects
  write.csv(test_data,
            file.path(repeat_folders[k], paste0("repeat_", k, "-testdata.csv")),
            row.names = FALSE)
  write.csv(train_data,
            file.path(repeat_folders[k], paste0("repeat_", k, "-traindata.csv")),
            row.names = FALSE)

  summary_rows[[k]] <- data.frame(
    repeat_id = k,
    n_train = nrow(train_data), train_neg = tr[["0"]], train_pos = tr[["1"]],
    n_test = nrow(test_data),  test_neg = tt[["0"]],  test_pos = tt[["1"]]
  )
}

n_distinct <- length(unique(sapply(test_id_list, paste, collapse = "_")))
cat("\ndistinct test sets across the 20 repeats:", n_distinct, "/ 20\n")

write.csv(do.call(rbind, summary_rows),
          file.path(out_root, "split_summary.csv"), row.names = FALSE)
cat("wrote", file.path(out_root, "split_summary.csv"), "\n")
