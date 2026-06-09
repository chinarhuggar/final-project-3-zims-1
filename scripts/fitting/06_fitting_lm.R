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
load("results/workflows/lm_wflow.rda")

# fit models
lm_fit <- fit_resamples(
  lm_wflow,
  resamples = housing_folds,
  control = control_resamples(save_workflow = TRUE),
  metrics = metric_set(rmse, mae)
)

# write out fitted objects
save(lm_fit, file = "results/fitted_results/lm_fit.rda")