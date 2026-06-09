# STAT 301-3 Final Project
# Script 06 SVM Fitting

# load libraries
library(tidyverse)
library(tidymodels)
library(future)

tidymodels_prefer()

# implement parallel processing
num_cores <- parallel::detectCores(logical = FALSE) / 2
plan(multisession, workers = num_cores)

# load training data
load("data/processed/housing_train.rda")

# load tuned results
load("results/tuned_results/svm_poly_tuned.rda")
load("results/tuned_results/svm_radial_tuned.rda")

# select best hyperparameters and finalize workflow
best_svm_poly <- select_best(svm_poly_tuned, metric = "rmse")

svm_poly_final_wflow <- finalize_workflow(
  extract_workflow(svm_poly_tuned),
  best_svm_poly
)

# fit finalized workflow on full training set
svm_poly_fit <- fit(svm_poly_final_wflow, data = housing_train)

# write out
save(svm_poly_fit, file = "results/fitted_results/svm_poly_fit.rda")


# select best hyperparameters and finalize workflow
best_svm_radial <- select_best(svm_radial_tuned, metric = "rmse")

svm_radial_final_wflow <- finalize_workflow(
  extract_workflow(svm_radial_tuned),
  best_svm_radial
)

# fit finalized workflow on full training set
svm_radial_fit <- fit(svm_radial_final_wflow, data = housing_train)

# write out
save(svm_radial_fit, file = "results/fitted_results/svm_radial_fit.rda")
