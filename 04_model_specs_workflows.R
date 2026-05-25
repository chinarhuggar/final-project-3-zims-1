# STAT 301-3 Final Project
# Script 04 Model Specs & Workflows

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load recipes
lapply(list.files("recipes", full.names = TRUE), load, .GlobalEnv) 

# model specifications
baseline_spec <- linear_reg() |>
  set_mode("regression") |>
  set_engine("lm")

# model workflows
baseline_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(baseline_spec)

# write out model workflows
save(baseline_wflow, file = "results/workflows/baseline_wflow.rda")