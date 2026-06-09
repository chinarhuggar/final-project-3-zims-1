# STAT 301-3 Final Project
# Script 10 Stacked Ensemble — Assemble, Blend, Fit
#
# Steps:
#   1. Initialize an empty data stack and add each candidate's out-of-sample
#      predictions with add_candidates().
#   2. blend_predictions() fits a LASSO meta-model over a penalty grid; this
#      selects which candidates earn a nonzero weight (most are dropped) and
#      how the survivors are combined.
#   3. fit_members() refits the retained members on the FULL training data so
#      the stack can predict on new observations.

# load libraries
library(tidyverse)
library(tidymodels)
library(stacks)

tidymodels_prefer()

dir.create("results/fitted_results", recursive = TRUE, showWarnings = FALSE)
dir.create("results/stack", recursive = TRUE, showWarnings = FALSE)

# load candidate results --------------------------------------------------------
load("results/stack/lm_res.rda")
load("results/stack/en_res.rda")
load("results/stack/mars_res.rda")
load("results/stack/rf_res.rda")
load("results/stack/bt_res.rda")

# assemble the data stack -------------------------------------------------------
# (add an add_candidates() line for any optional member you enabled in script 09)
housing_data_stack <- stacks() |>
  add_candidates(lm_res,   name = "lm") |>
  add_candidates(en_res,   name = "elastic_net") |>
  add_candidates(mars_res, name = "mars") |>
  add_candidates(rf_res,   name = "rand_forest") |>
  add_candidates(bt_res,   name = "boost_tree")

# blend: meta-learner selects + weights members ---------------------------------
# search a penalty grid so the LASSO meta-model can be tuned rather than left
# at its default; rmse is our selection metric.
set.seed(320)
housing_stack_blend <- blend_predictions(
  housing_data_stack,
  penalty = 10^seq(-6, -0.5, length.out = 20),
  metric  = metric_set(rmse)
)

# fit the retained members on the full training set -----------------------------
housing_stack_fit <- fit_members(housing_stack_blend)

# inspect which members the stack kept --------------------------------------------
# The blended object carries the member coefficients (weights). For the report:
#   print(housing_stack_blend)                       # text summary of members/weights
#   autoplot(housing_stack_blend)                    # penalty vs. performance
#   autoplot(housing_stack_blend, type = "weights")  # stacking coefficients per member
#   autoplot(housing_stack_blend, type = "members")  # members retained vs. penalty
# These run in the report (or interactively); nothing extra needs saving here.

# write out ---------------------------------------------------------------------
# save the blended (pre-fit) object too — needed for autoplot() in the report
save(housing_stack_blend, file = "results/stack/housing_stack_blend.rda")
save(housing_stack_fit,   file = "results/fitted_results/housing_stack_fit.rda")