# STAT 301-3 Final Project
# Script 05 Neural Network Tuning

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

# subsample for tuning only — final fit still uses full housing_train
set.seed(320)
tune_split <- initial_split(housing_train, prop = 0.3, strata = sale_price)
housing_tune <- training(tune_split)
housing_folds_tune <- vfold_cv(housing_tune, v = 5, repeats = 3, strata = sale_price)

# load model workflow
load("results/workflows/nn_wflow.rda")

# update model spec within workflow to set MaxNWts = 5000 to prevent weight-limit crashes
nn_wflow <- nn_wflow |>
  update_model(
    mlp(
      mode = "regression",
      hidden_units = tune(),
      penalty = tune(),      
      epochs = tune()
    ) |>
      set_engine("nnet", MaxNWts = 5000)
  )

# create metric set
housing_metrics <- metric_set(rmse, mae)

# set tuning grid parameters
nn_params <- extract_parameter_set_dials(nn_wflow) |>
  update(
    hidden_units = hidden_units(range = c(2, 10)),
    penalty = penalty(range = c(-5, -1)), 
    epochs = epochs(range = c(50, 300))
  )

# 5 x 5 x 3 = 75 total candidate configurations
nn_grid <- grid_regular(
  nn_params,
  levels = c(hidden_units = 5, penalty = 5, epochs = 3)
)

# tune
set.seed(320)
nn_tuned <- tune_grid(
  nn_wflow,
  resamples = housing_folds_tune,
  grid = nn_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

# write out tuned object
save(nn_tuned, file = "results/tuned_results/nn_tuned.rda")
