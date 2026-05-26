# STAT 301-3 Final Project
# Script 06 Elastic Net Fitting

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
load("results/tuned_results/en_tuned.rda")

# select best penalty/mixture and finalize workflow
best_en <- select_best(en_tuned, metric = "rmse")

en_final_wflow <- finalize_workflow(
  extract_workflow(en_tuned),
  best_en
)

# fit finalized workflow on full training set
en_fit <- fit(en_final_wflow, data = housing_train)

# write out
save(en_fit, file = "results/fitted_results/en_fit.rda")
