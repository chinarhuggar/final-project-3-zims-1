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

en_spec <- linear_reg(penalty = tune(), mixture = tune()) |>
  set_mode("regression") |>
  set_engine("glmnet")

mars_spec <- mars(num_terms = tune(), prod_degree = tune()) |>
  set_mode("regression") |>
  set_engine("earth") 

rf_spec <- rand_forest(
  mtry  = tune(),   # number of predictors randomly sampled at each split
  trees = tune(),   # number of trees in the ensemble
  min_n = tune()    # minimum node size
) |>
  set_mode("regression") |>
  set_engine("ranger")

bt_spec <- boost_tree(
  mtry          = tune(),   # fraction of predictors sampled per tree
  trees         = tune(),   # number of boosting rounds
  min_n         = tune(),   # minimum node size
  tree_depth    = tune(),   # max tree depth
  learn_rate    = tune(),   # shrinkage / step size
  loss_reduction = tune()   # min loss reduction to split (gamma)
) |>
  set_mode("regression") |>
  set_engine("xgboost")

svm_poly_spec <- svm_poly(
  mode = "regression",
  degree = tune(),   
  cost   = tune(),   
  scale_factor = tune()
) |>
  set_engine("kernlab")

svm_radial_spec <- svm_rbf(
  mode = "regression",
  cost = tune(),     
  rbf_sigma = tune() 
) |>
  set_engine("kernlab")

nn_spec <- mlp(
  mode = "regression",
  hidden_units = tune(),
  penalty = tune(),      
  epochs = tune()
) |>
  set_engine("nnet", MaxNWts = 5000)

# model workflows
lm_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lm_spec)

lasso_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lasso_spec)

en_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(en_spec)

mars_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(mars_spec) 

rf_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(rf_spec)

bt_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(bt_spec)

svm_poly_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(svm_poly_spec)

svm_radial_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(svm_radial_spec)

nn_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(nn_spec)

# write out model workflows
save(lm_wflow, file = "results/workflows/lm_wflow.rda")
save(lasso_wflow, file = "results/workflows/lasso_wflow.rda")
save(en_wflow, file = "results/workflows/en_wflow.rda")
save(mars_wflow, file = "results/workflows/mars_wflow.rda")
save(rf_wflow, file = "results/workflows/rf_wflow.rda")
save(bt_wflow, file = "results/workflows/bt_wflow.rda")
save(svm_poly_wflow, file = "results/workflows/svm_poly_wflow.rda")
save(svm_radial_wflow, file = "results/workflows/svm_radial_wflow.rda")
save(nn_wflow, file = "results/workflows/nn_wflow.rda")