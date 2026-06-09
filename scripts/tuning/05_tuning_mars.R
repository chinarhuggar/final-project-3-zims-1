# STAT 301-3 Final Project
# Script 05 MARS Tuning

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
load("results/workflows/mars_wflow.rda")

# create metric set
housing_metrics <- metric_set(rmse, mae)

# set tuning grid
mars_params <- extract_parameter_set_dials(mars_wflow) |>
  update(
    num_terms = num_terms(range = c(1, 20)),
    prod_degree = prod_degree()
  )

mars_grid <- grid_regular(mars_params, levels = c(num_terms = 10, prod_degree = 2))

# tune
set.seed(320)
mars_tuned <- tune_grid(
  mars_wflow,
  resamples = housing_folds,
  grid = mars_grid,
  control = control_grid(save_workflow = TRUE),
  metrics = housing_metrics
)

# write out tuned object
save(mars_tuned, file = "results/tuned_results/mars_tuned.rda")
