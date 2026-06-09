# STAT 301-3 Final Project
# Script 09 Stacked Ensemble — Candidate Members
#
# Refinement-stage model: a stacked ensemble (model stacking) built with the
# {stacks} package. Stacking trains a meta-learner (a penalized linear model)
# on the out-of-sample predictions of several base learners ("members"),
# letting it weight each member by how much it helps the blend.
#
# IMPORTANT — two hard requirements of {stacks}:
#   1. Every candidate MUST be resampled on the SAME rset. We therefore build
#      one shared `stack_folds` object here and reuse it for all members.
#      (This is also why we can't reuse the 05_* tuned objects: they were tuned
#       on different resamples — full folds vs. a 30% subsample.)
#   2. Every candidate MUST be tuned/resampled with save_pred = TRUE and
#      save_workflow = TRUE. control_stack_grid()/control_stack_resamples()
#      set these automatically.

# load libraries
library(tidyverse)
library(tidymodels)
library(stacks)        # install.packages("stacks") if needed
library(future)

tidymodels_prefer()

# parallel setup ----------------------------------------------------------------
# trees use single-threaded engines so future handles parallelism cleanly
plan(multisession, workers = max(1, floor(parallel::detectCores(logical = FALSE) / 2)))

# make sure output directory exists
dir.create("results/stack", recursive = TRUE, showWarnings = FALSE)

# load recipes & data -----------------------------------------------------------
lapply(list.files("recipes", full.names = TRUE), load, .GlobalEnv)
load("data/processed/housing_train.rda")

# shared resamples for ALL members ----------------------------------------------
# single (non-repeated) 5-fold CV: stacks builds its training data from the
# out-of-sample predictions, and repeated CV would produce multiple holdout
# rows per observation. One pass keeps the data stack clean and lighter to run.
set.seed(320)
stack_folds <- vfold_cv(housing_train, v = 5, strata = sale_price)
save(stack_folds, file = "results/stack/stack_folds.rda")

# metric set (rmse is the selection metric; mae for context)
housing_metrics <- metric_set(rmse, mae)

# stacks control objects (handle save_pred + save_workflow)
ctrl_grid <- control_stack_grid()
ctrl_res  <- control_stack_resamples()

# predictor count for mtry upper bounds (one-hot tree recipe)
n_pred <- baseline_tree_rec |>
  prep() |>
  bake(new_data = NULL) |>
  select(-sale_price) |>
  ncol()

# member specs & workflows ------------------------------------------------------
# A diverse member set helps a stack most: an unregularized linear model,
# penalized linear, splines, bagging, and boosting.

# (1) baseline OLS — no tuning, added via fit_resamples
lm_spec <- linear_reg() |>
  set_mode("regression") |>
  set_engine("lm")
lm_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(lm_spec)

# (2) elastic net (covers ridge -> lasso through the mixture grid)
en_spec <- linear_reg(penalty = tune(), mixture = tune()) |>
  set_mode("regression") |>
  set_engine("glmnet")
en_wflow <- workflow() |>
  add_recipe(baseline_rec) |>
  add_model(en_spec)
en_grid <- grid_regular(
  penalty(range = c(-4, 0)),
  mixture(range = c(0, 1)),
  levels = c(penalty = 10, mixture = 5)
)

# (3) MARS — captures nonlinearity / interactions via hinge functions
mars_spec <- mars(num_terms = tune(), prod_degree = tune()) |>
  set_mode("regression") |>
  set_engine("earth")
mars_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(mars_spec)
mars_grid <- grid_regular(
  num_terms(range = c(1, 20)),
  prod_degree(),
  levels = c(num_terms = 8, prod_degree = 2)
)

# (4) random forest — bagging ensemble
rf_spec <- rand_forest(mtry = tune(), trees = tune(), min_n = tune()) |>
  set_mode("regression") |>
  set_engine("ranger", num.threads = 1)   # let future handle parallelism
rf_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(rf_spec)
rf_grid <- grid_latin_hypercube(
  mtry(range  = c(2, floor(sqrt(n_pred)))),
  trees(range = c(500, 2000)),
  min_n(range = c(2, 40)),
  size = 20
)

# (5) boosted tree — boosting ensemble
bt_spec <- boost_tree(
  mtry = tune(), trees = tune(), min_n = tune(),
  tree_depth = tune(), learn_rate = tune(), loss_reduction = tune()
) |>
  set_mode("regression") |>
  set_engine("xgboost", nthread = 1)       # let future handle parallelism
bt_wflow <- workflow() |>
  add_recipe(baseline_tree_rec) |>
  add_model(bt_spec)
bt_grid <- grid_latin_hypercube(
  mtry(range           = c(2, floor(n_pred / 2))),
  trees(range          = c(500, 2000)),
  min_n(range          = c(2, 30)),
  tree_depth(range     = c(3, 8)),
  learn_rate(range     = c(-3, -1)),
  loss_reduction(range = c(-5, 0)),
  size = 25
)

# OPTIONAL extra members (slow on large data — uncomment to include, then add
# matching add_candidates() lines in 10_stack_build.R):
#
# library(kernlab)
# svm_spec <- svm_rbf(cost = tune(), rbf_sigma = tune()) |>
#   set_mode("regression") |> set_engine("kernlab")
# svm_wflow <- workflow() |> add_recipe(baseline_rec) |> add_model(svm_spec)
# svm_grid  <- grid_regular(cost(range = c(-2, 2)), rbf_sigma(range = c(-4, -1)), levels = 5)

# tune / resample each member ---------------------------------------------------
# system.time() wrappers capture computation time for the comparison tables the
# report requires. Timings are saved alongside the results.
timings <- list()

set.seed(320)
timings$lm <- system.time(
  lm_res <- fit_resamples(
    lm_wflow, resamples = stack_folds,
    metrics = housing_metrics, control = ctrl_res
  )
)

set.seed(320)
timings$en <- system.time(
  en_res <- tune_grid(
    en_wflow, resamples = stack_folds, grid = en_grid,
    metrics = housing_metrics, control = ctrl_grid
  )
)

set.seed(320)
timings$mars <- system.time(
  mars_res <- tune_grid(
    mars_wflow, resamples = stack_folds, grid = mars_grid,
    metrics = housing_metrics, control = ctrl_grid
  )
)

set.seed(320)
timings$rf <- system.time(
  rf_res <- tune_grid(
    rf_wflow, resamples = stack_folds, grid = rf_grid,
    metrics = housing_metrics, control = ctrl_grid
  )
)

set.seed(320)
timings$bt <- system.time(
  bt_res <- tune_grid(
    bt_wflow, resamples = stack_folds, grid = bt_grid,
    metrics = housing_metrics, control = ctrl_grid
  )
)

# tidy timing table (elapsed seconds) for the report's computation-time column
stack_candidate_times <- tibble(
  member       = names(timings),
  elapsed_sec  = map_dbl(timings, ~ unname(.x[["elapsed"]]))
)

# write out candidate results ---------------------------------------------------
save(lm_res,   file = "results/stack/lm_res.rda")
save(en_res,   file = "results/stack/en_res.rda")
save(mars_res, file = "results/stack/mars_res.rda")
save(rf_res,   file = "results/stack/rf_res.rda")
save(bt_res,   file = "results/stack/bt_res.rda")
save(stack_candidate_times, file = "results/stack/stack_candidate_times.rda")