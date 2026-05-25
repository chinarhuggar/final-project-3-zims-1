# STAT 301-3 Final Project
# Script 07 Model Comparison

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load fitted and tuned objects
load("results/fitted_results/fold_fits_lm.rda")
load("results/tuned_results/lasso_tuned.rda")

# OLS Metrics
lm_metrics <- collect_metrics(fit_folds_lm)

lm_rmse_info <- lm_metrics |> 
  filter(.metric == "rmse")

lm_rmse <- lm_rmse_info |> pull(mean)
lm_se <- lm_rmse_info |> pull(std_err)

# Lasso metrics
lasso_best_rmse <- lasso_tuned |> 
  show_best(metric = "rmse", n = 1)

lasso_rmse <- lasso_best_rmse |> pull(mean)
lasso_se <- lasso_best_rmse |> pull(std_err)

# combined tibble
model_comparison <- tibble(
  Model = c("Baseline OLS", "Lasso Regression (Tuned)"),
  `RMSE` = c(lm_rmse, lasso_rmse),
  `Standard Error` = c(lm_se, lasso_se)
) |> 
  arrange(`RMSE`) |> 
  mutate(
    `Standard Error` = round(`Standard Error`, 5)
  )

save(model_comparison, file = "results/model_comparison.rda")
