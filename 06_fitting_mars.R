# STAT 301-3 Final Project
# Script 06 MARS Fitting

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load data
load("data/processed/housing_train.rda")

# load tuned results
load("results/tuned_results/mars_tuned.rda")

# select best params and finalize workflow
best_mars <- select_best(mars_tuned, metric = "rmse")

mars_final_wflow <- finalize_workflow(
  extract_workflow(mars_tuned),
  best_mars
)

# fit finalized workflow on full training set
mars_fit <- fit(mars_final_wflow, data = housing_train)

# write out
save(mars_fit, file = "results/fitted_results/mars_fit.rda")
