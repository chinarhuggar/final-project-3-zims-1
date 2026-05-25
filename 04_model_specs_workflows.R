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

# model workflows
lm_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lm_spec)

# write out model workflows
save(lm_wflow, file = "results/workflows/lm_wflow.rda")