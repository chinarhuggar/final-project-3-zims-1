# STAT 301-3 Final Project
# Script 11 Stacked Ensemble — Test-Set Evaluation
#
# Evaluates the fitted stack on the held-out test set (touched exactly once).
# Because sale_price was log-transformed in script 01, results are reported on
# BOTH the log scale (the modeling/selection scale) and the original dollar
# scale (the interpretable scale), and compared against a null/mean model so we
# can judge whether the modeling effort actually pays off.

# load libraries
library(tidyverse)
library(tidymodels)
library(stacks)

tidymodels_prefer()

dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)

# load fitted stack & data ------------------------------------------------------
load("results/fitted_results/housing_stack_fit.rda")
load("data/processed/housing_train.rda")
load("data/processed/housing_test.rda")

# predictions on the test set ---------------------------------------------------
stack_preds <- predict(housing_stack_fit, housing_test) |>
  bind_cols(housing_test |> select(sale_price)) |>
  rename(.pred_log = .pred, truth_log = sale_price) |>
  mutate(
    # back-transform from natural log to dollars.
    # NOTE: exp() of a predicted log-mean targets the conditional median, so
    # this slightly under-predicts the conditional mean; fine for project-level
    # comparison, but worth noting in the report.
    .pred_usd = exp(.pred_log),
    truth_usd = exp(truth_log)
  )

# metrics -----------------------------------------------------------------------
reg_metrics <- metric_set(rmse, mae, rsq)

log_scale_metrics <- reg_metrics(stack_preds, truth = truth_log, estimate = .pred_log) |>
  mutate(scale = "log(sale_price)")

usd_scale_metrics <- reg_metrics(stack_preds, truth = truth_usd, estimate = .pred_usd) |>
  mutate(scale = "dollars")

# null / baseline model: predict the training mean (log scale) for every row ----
null_pred_log <- mean(housing_train$sale_price)
null_preds <- housing_test |>
  transmute(
    truth_log = sale_price,
    .pred_log = null_pred_log,
    truth_usd = exp(truth_log),
    .pred_usd = exp(null_pred_log)
  )

null_log <- reg_metrics(null_preds, truth = truth_log, estimate = .pred_log) |>
  mutate(scale = "log(sale_price)")
null_usd <- reg_metrics(null_preds, truth = truth_usd, estimate = .pred_usd) |>
  mutate(scale = "dollars")

# combined comparison table -----------------------------------------------------
stack_eval_metrics <- bind_rows(
  log_scale_metrics |> mutate(model = "Stacked Ensemble"),
  usd_scale_metrics |> mutate(model = "Stacked Ensemble"),
  null_log          |> mutate(model = "Null (training mean)"),
  null_usd          |> mutate(model = "Null (training mean)")
) |>
  select(model, scale, .metric, .estimate) |>
  arrange(scale, .metric, model)

# predictions-vs-actual plot (dollar scale) -------------------------------------
pred_plot <- ggplot(stack_preds, aes(x = truth_usd, y = .pred_usd)) +
  geom_point(alpha = 0.25) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  scale_x_log10(labels = scales::dollar) +
  scale_y_log10(labels = scales::dollar) +
  labs(
    x = "Actual sale price",
    y = "Predicted sale price",
    title = "Stacked ensemble: predicted vs. actual sale price (test set)"
  ) +
  theme_minimal()

ggsave(
  "results/figures/stack_pred_vs_actual.png",
  pred_plot, width = 7, height = 6, dpi = 300
)

# write out ---------------------------------------------------------------------
save(stack_preds,        file = "results/stack/stack_test_predictions.rda")
save(stack_eval_metrics, file = "results/stack/stack_eval_metrics.rda")