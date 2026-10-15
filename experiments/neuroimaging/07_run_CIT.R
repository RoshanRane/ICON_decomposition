#!/usr/bin/env Rscript
# Conditional independence test (CIT) of the brain-age model (Table 1, last column).
# For each of the 5 trials and each of the 8 selected concepts c_k, tests
#     y_hat _|_ c_k | age, {other 7 selected concepts}
# with the Generalized Covariance Measure (GCM; Shah & Peters, 2020) as implemented by
# the R package `comets` (comets::gcm). Both nuisance regressions (y_hat ~ Z and
# c_k ~ Z) are random forests (comets' "rf", i.e. ranger with 500 trees), which take
# the mixed continuous / ordinal / binary variables in Z directly. gcm() regresses
# y_hat on Z and c_k on Z and then tests whether the two sets of residuals are
# uncorrelated; its nuisance fits are in-sample, as in the package.
#
# A categorical concept enters through dummy coding (k levels -> k-1 columns), so the
# chi-squared statistic has df = number of columns: df = 1 for the six continuous or
# ordinal concepts and for binary Sex, df = 2 for the 3-level Employment status.
#
# Each (trial, concept) test sets its own deterministic seed, so the random forests
# are reproducible independent of call order.
#
# Input:  <in_dir>/cit_input.csv     (written by 07_export_cit_input.py)
#         <in_dir>/column_types.json
# Output: <in_dir>/cit_results.csv   one row per (trial, concept), columns:
#         trial, concept, n_used, df, statistic, p_value, num_trees, seed
suppressPackageStartupMessages({
  library(comets)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
in_dir <- if (length(args) >= 1) args[[1]] else "output/ukbb-n10k_age__SFCN__age/cit"

NUM_TREES <- 500L

input_csv <- file.path(in_dir, "cit_input.csv")
types_json <- file.path(in_dir, "column_types.json")
out_csv <- file.path(in_dir, "cit_results.csv")

#' Deterministic integer seed from (trial, concept_idx), so every gcm() call is
#' reproducible instead of relying on a single global set.seed() and the call order.
cit_seed <- function(trial, concept_idx) {
  as.integer(1e6 + trial * 1e5 + concept_idx * 1e4)
}

#' A one-dimensional concept passes through as numeric; a factor with k levels is
#' dummy coded into k-1 columns (gcm() then regresses each column on Z separately).
as_design <- function(x) {
  if (!is.factor(x)) return(as.numeric(x))
  stats::model.matrix(~x)[, -1, drop = FALSE]
}

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

cat(sprintf("Reading %s\n", input_csv))
df <- read.csv(input_csv, stringsAsFactors = FALSE, check.names = FALSE)
types <- fromJSON(types_json)
concepts <- types$concepts
col_type <- types$types

for (col in concepts) {
  if (identical(col_type[[col]], "factor")) {
    df[[col]] <- as.factor(df[[col]])
  } else {
    df[[col]] <- as.numeric(df[[col]])
  }
}
df$age <- as.numeric(df$age)
df$y_hat <- as.numeric(df$y_hat)

cat(sprintf("Loaded n=%d rows, %d trials, %d concepts: %s\n",
            nrow(df), length(unique(df$trial)), length(concepts), paste(concepts, collapse = ", ")))

results <- list()
row_i <- 1

for (trial_id in sort(unique(df$trial))) {
  df_t <- df[df$trial == trial_id, ]
  n_used <- nrow(df_t)
  Y <- df_t[["y_hat"]]

  for (concept_idx in seq_along(concepts)) {
    ck <- concepts[concept_idx]
    Z <- df_t[, c("age", setdiff(concepts, ck)), drop = FALSE]
    X <- as_design(df_t[[ck]])

    seed <- cit_seed(trial_id, concept_idx)
    set.seed(seed)
    res <- tryCatch(
      comets::gcm(Y = Y, X = X, Z = Z,
                   reg_YonZ = "rf", reg_XonZ = "rf",
                   args_YonZ = list(num.trees = NUM_TREES),
                   args_XonZ = list(num.trees = NUM_TREES),
                   type = "quadratic"),
      error = function(e) {
        message(sprintf("[FAIL] trial=%s concept=%s: %s", trial_id, ck, conditionMessage(e)))
        NULL
      }
    )

    results[[row_i]] <- data.frame(
      trial = trial_id, concept = ck, n_used = n_used,
      df = if (!is.null(res)) as.numeric(res$parameter) else NA_real_,
      statistic = if (!is.null(res)) as.numeric(res$statistic) else NA_real_,
      p_value = if (!is.null(res)) res$p.value else NA_real_,
      num_trees = NUM_TREES, seed = seed,
      stringsAsFactors = FALSE
    )
    row_i <- row_i + 1

    r <- results[[row_i - 1]]
    cat(sprintf("trial=%s concept=%-28s df=%s stat=%8s p=%8s n=%d\n",
                trial_id, ck, ifelse(is.na(r$df), "NA", r$df),
                ifelse(is.na(r$statistic), "NA", sprintf("%.4f", r$statistic)),
                ifelse(is.na(r$p_value), "NA", sprintf("%.4f", r$p_value)),
                n_used))
  }
}

df_out <- do.call(rbind, results)
write.csv(df_out, out_csv, row.names = FALSE)
cat(sprintf("\nWrote %s  (%d rows)\n", out_csv, nrow(df_out)))
