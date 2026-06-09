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
load("data/processed/housing_train.rda")

# subsample for tuning only — final fit still uses full housing_train
set.seed(320)
tune_split <- initial_split(housing_train, prop = 0.3, strata = sale_price)
housing_tune <- training(tune_split)
housing_folds_tune <- vfold_cv(housing_tune, v = 5, repeats = 3, strata = sale_price)

# load model workflows
load("results/workflows/svm_poly_wflow.rda")
load("results/workflows/svm_radial_wflow.rda")

# create metric set
housing_metrics <- metric_set(rmse, mae)

# set tuning grids

poly_grid <- grid_regular(
  cost(range = c(-2, 1)),             
  degree(range = c(1, 3)),            
  scale_factor(range = c(-3, -1)),
  levels = c(cost = 5, degree = 3, scale_factor = 3)
)

rbf_grid <- grid_regular(
  cost(range = c(-2, 2)),       
  rbf_sigma(range = c(-4, -1)), 
  levels = 5
)

svm_poly_tuned <- tune_grid(
  svm_poly_wflow,
  resamples = housing_folds_tune,
  grid = poly_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

svm_radial_tuned <- tune_grid(
  svm_radial_wflow,
  resamples = housing_folds_tune,
  grid = rbf_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

# write out tuned objects
save(svm_poly_tuned, file = "results/tuned_results/svm_poly_tuned.rda")
save(svm_radial_tuned, file = "results/tuned_results/svm_radial_tuned.rda")
