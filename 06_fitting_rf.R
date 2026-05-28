# STAT 301-3 Final Project
# Script 06 Random Forest Fitting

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
load("results/tuned_results/rf_tuned.rda")

# select best hyperparameters and finalize workflow
best_rf <- select_best(rf_tuned, metric = "rmse")

rf_final_wflow <- finalize_workflow(
  extract_workflow(rf_tuned),
  best_rf
)

# fit finalized workflow on full training set
rf_fit <- fit(rf_final_wflow, data = housing_train)

# write out
save(rf_fit, file = "results/fitted_results/rf_fit.rda")