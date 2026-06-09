# STAT 301-3 Final Project
# Script 06 Neural Network Fitting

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
load("results/tuned_results/nn_tuned.rda")

# select best hyperparameters and finalize workflow
best_nn <- select_best(nn_tuned, metric = "rmse")

nn_final_wflow <- finalize_workflow(
  extract_workflow(nn_tuned),
  best_nn
)

# fit finalized workflow on full training set
nn_fit <- fit(nn_final_wflow, data = housing_train)

# write out
save(nn_fit, file = "results/fitted_results/nn_fit.rda")
