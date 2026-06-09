# STAT 301-3 Final Project
# Script 05 Elastic Net Tuning

# load libraries
library(tidyverse)
library(tidymodels)
library(future)

tidymodels_prefer()

# implement parallel processing
num_cores <- parallel::detectCores(logical = FALSE) / 2
plan(multisession, workers = num_cores)

# load data
load("data/processed/housing_folds.rda")

# load model workflow
load("results/workflows/en_wflow.rda")

# create metric set
housing_metrics <- metric_set(rmse, mae)

# set tuning grid
en_grid <- grid_regular(
  penalty(range = c(-4, 0)),
  mixture(range = c(0, 1)),
  levels = 10
)

# tune
set.seed(320)
en_tuned <- tune_grid(
  en_wflow,
  resamples = housing_folds,
  grid = en_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

# write out tuned object
save(en_tuned, file = "results/tuned_results/en_tuned.rda")
