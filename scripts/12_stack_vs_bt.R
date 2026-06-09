# STAT 301-3 Final Project
# Script 12 Refinement Check — Stacked Ensemble vs. Best Single Boosted Tree
#
# The stack is dominated by boosted-tree members, so the honest question for the
# refinement section is: does stacking actually beat the single tuned boosted
# tree, or is it a wash? This scores bt_fit (already fitted on full training in
# 06_fitting_bt.R) on the SAME test set and same scales, then drops it into the
# same comparison table as the stack and the null model.

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load fitted single model, data, and the existing stack/null metrics -----------
load("results/fitted_results/bt_fit.rda")          # tuned boosted tree, full-train fit
load("data/processed/housing_test.rda")
load("results/stack/stack_eval_metrics.rda")        # Null + Stacked Ensemble rows

# boosted-tree predictions on the test set --------------------------------------
bt_preds <- predict(bt_fit, housing_test) |>
  bind_cols(housing_test |> select(sale_price)) |>
  rename(.pred_log = .pred, truth_log = sale_price) |>
  mutate(
    .pred_usd = exp(.pred_log),   # same median-target caveat as the stack
    truth_usd = exp(truth_log)
  )

# metrics (identical metric set + scales as script 11) --------------------------
reg_metrics <- metric_set(rmse, mae, rsq)

bt_metrics <- bind_rows(
  reg_metrics(bt_preds, truth = truth_log, estimate = .pred_log) |>
    mutate(scale = "log(sale_price)"),
  reg_metrics(bt_preds, truth = truth_usd, estimate = .pred_usd) |>
    mutate(scale = "dollars")
) |>
  mutate(model = "Boosted Tree (single)") |>
  select(model, scale, .metric, .estimate)

# combined table: null vs single BT vs stack ------------------------------------
final_comparison <- stack_eval_metrics |>
  bind_rows(bt_metrics) |>
  arrange(scale, .metric, .estimate)

# wide view for the report (one row per model, metrics as columns) --------------
final_comparison_wide <- final_comparison |>
  pivot_wider(names_from = .metric, values_from = .estimate) |>
  arrange(scale, rmse)

print(final_comparison_wide, n = Inf)

# write out ---------------------------------------------------------------------
save(final_comparison,      file = "results/stack/final_comparison.rda")
save(final_comparison_wide, file = "results/stack/final_comparison_wide.rda")