# STAT 301-3 Final Project
# Script 04 Model Specs & Workflows

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load recipes
lapply(list.files("recipes", full.names = TRUE), load, .GlobalEnv) 

# model specifications
lm_spec <- linear_reg() |>
  set_mode("regression") |>
  set_engine("lm")

lasso_spec <- linear_reg(penalty = tune(), mixture = 1) |>
  set_mode("regression") |>
  set_engine("glmnet")

# model workflows
lm_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lm_spec)

lasso_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lasso_spec)


# write out model workflows
save(lm_wflow, file = "results/workflows/lm_wflow.rda")
save(lasso_wflow, file = "results/workflows/lasso_wflow.rda")