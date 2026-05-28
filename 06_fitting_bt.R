# STAT 301-3 Final Project
# Script 06 Boosted Tree Fitting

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
load("data/processed/housing_train.rda")

# load tuned results
load("results/tuned_results/bt_tuned.rda")

# select best hyperparameters and finalize workflow
best_bt <- select_best(bt_tuned, metric = "rmse")

bt_final_wflow <- finalize_workflow(
  extract_workflow(bt_tuned),
  best_bt
)

# fit finalized workflow on full training set
bt_fit <- fit(bt_final_wflow, data = housing_train)

# write out
save(bt_fit, file = "results/fitted_results/bt_fit.rda")