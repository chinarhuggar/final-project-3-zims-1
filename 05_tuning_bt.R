# script 05 Boosted Tree Tuning

# load libraries
library(tidyverse)
library(tidymodels)
library(future)

tidymodels_prefer()

# ── Parallel setup ────────────────────────────────────────────────────────────

plan(multisession, workers = 8)

# load data
load("data/processed/housing_folds.rda")
load("data/processed/housing_train.rda")

# subsample for tuning only — final fit in 06_fitting_bt.R still uses full housing_train
set.seed(320)
tune_split <- initial_split(housing_train, prop = 0.3, strata = sale_price)
housing_tune <- training(tune_split)
housing_folds_tune <- vfold_cv(housing_tune, v = 5, repeats = 3, strata = sale_price)

# load model workflow — update engine to fix threads at 1
load("results/workflows/bt_wflow.rda")

bt_wflow <- bt_wflow |>
  update_model(
    boost_tree(
      mtry           = tune(),
      trees          = tune(),
      min_n          = tune(),
      tree_depth     = tune(),
      learn_rate     = tune(),
      loss_reduction = tune()
    ) |>
      set_mode("regression") |>
      set_engine("xgboost", nthread = 1)  # disable XGBoost's internal threading
  )

# create metric set
housing_metrics <- metric_set(rmse, mae)

# pull predictor count for mtry upper bound
n_pred <- bt_wflow |>
  extract_preprocessor() |>
  prep() |>
  bake(new_data = NULL) |>
  select(-sale_price) |>
  ncol()

# latin hypercube with size = 50: 50 × 15 = 750 XGBoost fits total
# vs 4,096 × 15 = 61,440 with the original grid_regular
bt_grid <- grid_latin_hypercube(
  mtry(range           = c(2, floor(n_pred / 2))),
  trees(range          = c(500, 2000)),
  min_n(range          = c(2, 30)),
  tree_depth(range     = c(3, 8)),
  learn_rate(range     = c(-3, -1)),
  loss_reduction(range = c(-5, 0)),
  size = 50
)

# tune
set.seed(320)
bt_tuned <- tune_grid(
  bt_wflow,
  resamples = housing_folds_tune,
  grid      = bt_grid,
  control   = control_grid(
    save_workflow = TRUE,
    parallel_over = "everything"
  ),
  metrics   = housing_metrics
)

# write out tuned object
save(bt_tuned, file = "results/tuned_results/bt_tuned.rda") 
