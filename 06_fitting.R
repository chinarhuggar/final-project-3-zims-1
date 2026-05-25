# STAT 301-3 Final Project
# Script 06 Model Fitting

# load libraries
library(tidyverse)
library(tidymodels)
library(future)

tidymodels_prefer()

# implement parallel processing
set.seed(30)
num_cores <- parallel::detectCores(logical = FALSE) / 2
plan(multisession, workers = num_cores)

# load training data
load("data/processed/housing_folds.rda")

# load workflows
load("results/workflows/baseline_wflow.rda")

# fit models
fit_folds_baseline <- fit_resamples(
  baseline_wflow,
  resamples = housing_folds,
  control = control_resamples(save_workflow = TRUE)
)

# write out fitted objects
save(fit_folds_baseline, file = "results/fitted_results/fold_fits_baseline.rda")