# STAT 301-3 Final Project
# Script 05 Hyperparameter Tuning

# load libraries
library(tidyverse)
library(tidymodels)
library(future)

tidymodels_prefer()

# implement parallel processing
num_cores <- parallel::detectCores(logical = FALSE) / 2
plan(multisession, workers = num_cores)

# seed
set.seed(32)

# load data
load("data/processed/housing_folds.rda")

# load model workflows
load("results/workflows/lasso_wflow.rda")

# create metric set
housing_metrics <- metric_set(rmse, mae)

# set tuning grids
lasso_grid <- grid_regular(penalty(range = c(-4,0)), levels = 50)

lasso_tuned <- tune_grid(
  lasso_wflow,
  resamples = housing_folds,
  grid = lasso_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

# write out tuned objects
save(lasso_tuned, file = "results/tuned_results/lasso_tuned.rda")

