# STAT 301-3 Final Project
# Script 06 Lasso Fitting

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
load("results/tuned_results/lasso_tuned.rda")

# select best penalty/mixture and finalize workflow
best_lasso <- select_best(lasso_tuned, metric = "rmse")

lasso_final_wflow <- finalize_workflow(
  extract_workflow(lasso_tuned),
  best_lasso
)

# fit finalized workflow on full training set
lasso_fit <- fit(lasso_final_wflow, data = housing_train)

# write out
save(lasso_fit, file = "results/fitted_results/lasso_fit.rda")
