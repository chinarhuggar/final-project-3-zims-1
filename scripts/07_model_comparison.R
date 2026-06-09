# STAT 301-3 Final Project
# Script 07 Model Comparison (Initial Models Stage)
#
# Builds the model-selection table for the Model Building & Selection section:
# every initial-stage model's best cross-validated performance in one table.
#
# TWO THINGS THE REPORT MUST DISCLOSE (both surfaced as columns below):
#   1. resample_basis — lm/lasso/en/MARS were tuned on the FULL folds, while
#      rf/bt/svm/nn were tuned on a 30% SUBSAMPLE's folds (for compute reasons).
#      CV RMSE from a subsample is systematically higher/noisier, so models on
#      different bases are NOT strictly comparable. Note this when ranking.
#   2. comp_time_sec — computation time was not captured during the original
#      tuning runs (tune objects don't store elapsed time), so it must be filled
#      in manually from run logs or by re-timing. Left as NA otherwise.

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load fitted / tuned objects ---------------------------------------------------
load("results/fitted_results/lm_fit.rda")             # fit_resamples object
load("results/tuned_results/lasso_tuned.rda")
load("results/tuned_results/en_tuned.rda")
load("results/tuned_results/mars_tuned.rda")
load("results/tuned_results/rf_tuned.rda")
load("results/tuned_results/bt_tuned.rda")
load("results/tuned_results/svm_poly_tuned.rda")
load("results/tuned_results/svm_radial_tuned.rda")
load("results/tuned_results/nn_tuned.rda")

# helpers -----------------------------------------------------------------------
# For a tuned object: find the config with the lowest mean RMSE, then report that
# same config's RMSE and MAE (so both metrics describe the SELECTED model).
summarise_tuned <- function(tuned, model_name, basis) {
  m <- collect_metrics(tuned)
  best_cfg <- m |>
    filter(.metric == "rmse") |>
    slice_min(mean, n = 1, with_ties = FALSE) |>
    pull(.config)
  sel <- m |> filter(.config == best_cfg)
  tibble(
    model          = model_name,
    rmse           = sel$mean[sel$.metric == "rmse"],
    rmse_se        = sel$std_err[sel$.metric == "rmse"],
    mae            = sel$mean[sel$.metric == "mae"],
    mae_se         = sel$std_err[sel$.metric == "mae"],
    resample_basis = basis
  )
}

# For a fit_resamples object (no tuning): one model, pull its metrics directly.
summarise_resamples <- function(res, model_name, basis) {
  m <- collect_metrics(res)
  tibble(
    model          = model_name,
    rmse           = m$mean[m$.metric == "rmse"],
    rmse_se        = m$std_err[m$.metric == "rmse"],
    mae            = m$mean[m$.metric == "mae"],
    mae_se         = m$std_err[m$.metric == "mae"],
    resample_basis = basis
  )
}

# assemble per-model rows -------------------------------------------------------
full     <- "Full CV (5x3)"
subsamp  <- "30% subsample CV (5x3)"

model_results <- bind_rows(
  summarise_resamples(lm_fit,            "Baseline OLS",       full),
  summarise_tuned(lasso_tuned,           "Lasso",              full),
  summarise_tuned(en_tuned,              "Elastic Net",        full),
  summarise_tuned(mars_tuned,            "MARS",               full),
  summarise_tuned(rf_tuned,              "Random Forest",      subsamp),
  summarise_tuned(bt_tuned,              "Boosted Tree",       subsamp),
  summarise_tuned(svm_poly_tuned,        "SVM (Polynomial)",   subsamp),
  summarise_tuned(svm_radial_tuned,      "SVM (Radial)",       subsamp),
  summarise_tuned(nn_tuned,              "Neural Network",     subsamp)
)

# computation time --------------------------------------------------------------
# FILL THESE IN from your tuning run logs (or set via system.time re-runs).
# Leave as NA to omit the column from the report table.
model_times <- tribble(
  ~model,              ~comp_time_sec,
  "Baseline OLS",       "42 seconds",
  "Lasso",              "1.21 minutes",
  "Elastic Net",        "6.33 minutes",
  "MARS",               "22.75 minutes",
  "Random Forest",      "29.13 minutes",
  "Boosted Tree",       "24.22 minutes",
  "SVM (Polynomial)",   "33.84 minutes",
  "SVM (Radial)",       "11.21 minutes",
  "Neural Network",     "17.38 minutes"
)

# combined comparison table -----------------------------------------------------
model_comparison <- model_results |>
  left_join(model_times, by = "model") |>
  arrange(rmse) |>
  mutate(across(c(rmse, rmse_se, mae, mae_se), \(x) round(x, 4)))

print(model_comparison, n = Inf)

# write out (overwrites the old 2-model version) --------------------------------
save(model_comparison, file = "results/model_comparison.rda")
