# script 05 Random Forest Tuning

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

# subsample for tuning only — final fit in 06_fitting_rf.R still uses full housing_train
set.seed(320)
tune_split <- initial_split(housing_train, prop = 0.3, strata = sale_price)
housing_tune <- training(tune_split)
housing_folds_tune <- vfold_cv(housing_tune, v = 5, repeats = 3, strata = sale_price)

# load model workflow — update engine to fix threads at 1
load("results/workflows/rf_wflow.rda")

rf_wflow <- rf_wflow |>
  update_model(
    rand_forest(mtry = tune(), trees = tune(), min_n = tune()) |>
      set_mode("regression") |>
      set_engine("ranger", num.threads = 1)  # disable ranger's internal threading
  )

# create metric set
housing_metrics <- metric_set(rmse, mae)

# pull predictor count for mtry upper bound
n_pred <- rf_wflow |>
  extract_preprocessor() |>
  prep() |>
  bake(new_data = NULL) |>
  select(-sale_price) |>
  ncol()

# latin hypercube covers the space better than grid_regular at a fraction
# of the combinations: 75 fits × 15 resamples = 1,125 ranger fits total
rf_grid <- grid_latin_hypercube(
  mtry(range  = c(2, floor(sqrt(n_pred)))),
  trees(range = c(500, 2000)),
  min_n(range = c(2, 40)),
  size = 75
)

# tune

set.seed(320)
rf_tuned <- tune_grid(
  rf_wflow,
  resamples = housing_folds_tune,
  grid      = rf_grid,
  control   = control_grid(
    save_workflow  = TRUE,
    parallel_over  = "everything"
  ),
  metrics   = housing_metrics
)

# write out tuned object
save(rf_tuned, file = "results/tuned_results/rf_tuned.rda") 

