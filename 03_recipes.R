# STAT 301-3 Final Project
# Script 03 Recipes Setup

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load training data
load("data/processed/housing_train.rda")

# baseline recipe
baseline_rec <- recipe(sale_price ~ ., data = housing_train) |>
  step_rm() |>
  step_impute_mode(all_nominal_predictors()) |>
  step_impute_mean(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors()) |>
  step_zv(all_predictors()) |>
  step_normalize(all_predictors())

baseline_rec_check <- baseline_rec |>
  prep() |>
  bake(new_data = NULL)

# # complex recipe
# complex_rec <- recipe(sale_price ~., data = housing_train) |>
#   
# complex_rec_check <- complex_rec |>
#   prep() |>
#   bake(new_data = NULL)

# baseline tree recipe
baseline_tree_rec <- recipe(sale_price ~ ., data = housing_train) |>
  step_rm() |>
  step_impute_mode(all_nominal_predictors()) |>
  step_impute_mean(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors(), one_hot = TRUE) |>
  step_zv(all_predictors())

baseline_tree_rec_check <- baseline_tree_rec |>
  prep() |>
  bake(new_data = NULL)

# # complex tree recipe
# complex_tree_rec <- recipe(sale_price ~., data = housing_train) |>
#   
# complex_tree_rec_check <- complex_tree_rec |>
#   prep() |>
#   bake(new_data = NULL)

# write out recipes
save(baseline_rec, file = "recipes/baseline_rec.rda")
# save(complex_rec, file = "recipes/complex_rec.rda")
save(baseline_tree_rec, file = "recipes/baseline_tree_rec.rda")
# save(complex_tree_rec, file = "recipes/complex_tree_rec.rda")