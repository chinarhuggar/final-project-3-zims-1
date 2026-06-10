# Predicting NYC Residential Sale Prices from Property and Transit Features

Final Project — Data Science 3 with R (STAT 301-3)

Authors: Steven Yang, Zalal Ahmad, Mathieu Rojas Egoavil, Isaac Rhee

[Final Project GitHub Repo](https://github.com/stat301-3-2026-spring/final-project-3-zims-1)

## Overview

This project builds a regression model that predicts the sale price of a New York City residential property from its physical characteristics, location, and access to public transit, and examines which features drive price variation across the five boroughs. It is a supervised regression problem on a continuous outcome, modeled on the log scale because sale price is heavily right-skewed.

Nine models were trained and compared, ranging from ordinary least squares to tree ensembles, kernel methods, and a neural network. The most promising and most diverse candidates were then combined into a stacked ensemble, which serves as the final model. The stacked ensemble explains roughly 58 percent of the variance in log price and substantially outperforms a baseline that predicts the average price for every property.

## Data

The analysis joins two datasets:

- **NYC Housing Prices** (Kaggle): 34,439 property sale records across all five boroughs, with building characteristics, geolocation, and sale price. This is the primary dataset and the source of the response variable.
- **MTA Subway Stations** (data.ny.gov): all 496 subway and Staten Island Railway stations with coordinates. This external dataset is joined spatially to engineer two transit-accessibility features for every property: the distance to the nearest station and the number of stations within a half mile.

Raw data lives in `data/`, and the cleaned, split, and resampled objects used for modeling live in `data/processed/`.

## Repository structure

```
final-project-3-zims-1/
├── final-project-3-zims-1.Rproj
├── README.md                          <- this file
│
├── data/
│   ├── nyc_housing_base.csv           <- primary data: NYC property sales
│   ├── subway_stations.csv            <- external data: MTA subway stations
│   ├── README.md
│   └── processed/
│       ├── housing_cleaned.rda        <- cleaned full dataset (log sale price)
│       ├── housing_train.rda          <- training split (80%)
│       ├── housing_test.rda           <- test split (20%)
│       └── housing_folds.rda          <- cross-validation resamples
│
├── recipes/
│   ├── baseline_rec.rda               <- recipe for linear, SVM, and NN models
│   └── baseline_tree_rec.rda          <- recipe for tree-based and MARS models
│
├── scripts/
│   ├── 01_initial_setup.R             <- load, clean, join transit features, split
│   ├── 02_eda.R                       <- exploratory analysis (training set)
│   ├── 03_recipes.R                   <- feature-engineering recipes
│   ├── 04_model_specs_workflows.R     <- model specifications and workflows
│   ├── tuning/
│   │   ├── 05_tuning_lasso.R
│   │   ├── 05_tuning_en.R
│   │   ├── 05_tuning_mars.R
│   │   ├── 05_tuning_rf.R
│   │   ├── 05_tuning_bt.R
│   │   ├── 05_tuning_svm.R
│   │   └── 05_tuning_nn.R
│   ├── fitting/
│   │   ├── 06_fitting_lm.R
│   │   ├── 06_fitting_lasso.R
│   │   ├── 06_fitting_en.R
│   │   ├── 06_fitting_mars.R
│   │   ├── 06_fitting_rf.R
│   │   ├── 06_fitting_bt.R
│   │   ├── 06_fitting_svm.R
│   │   └── 06_fitting_nn.R
│   ├── 07_model_comparison.R          <- compare all nine models (cross-validated)
│   ├── 08_final_model.R               <- fit and evaluate the winning model on the test set
│   ├── 09_stack_candidates.R          <- re-resample candidates for stacking
│   ├── 10_stack_build.R               <- build the stacked ensemble (LASSO meta-learner)
│   ├── 11_stack_eval.R                <- evaluate the stack on the test set
│   └── 12_stack_vs_bt.R               <- compare the stack to the best single boosted tree
│
├── results/
│   ├── eda/                           <- EDA summary objects (.rda)
│   │   └── figures/                   <- EDA plots (.png)
│   ├── figures/                       <- model and stacking figures (.png)
│   ├── tuned_results/                 <- tuning objects (*_tuned.rda)
│   ├── workflows/                     <- fitted workflows (*_wflow.rda)
│   ├── fitted_results/                <- fitted models (*_fit.rda, incl. housing_stack_fit.rda)
│   ├── model_comparison.rda           <- cross-validated comparison of all models
│   └── stack/                         <- stacking objects: blend, members, metrics, predictions
│
└── memos/reports/
    ├── ZIMS_final_report.qmd / .html       <- full written report
    ├── ZIMS_executive_summary.qmd / .html  <- one-page summary of conclusions
    ├── ZIMS_progress_memo_1.qmd / .html
    ├── ZIMS_progress_memo_2.qmd / .html
    ├── progress_memo_1.html
    └── README.md
```

## Reproducing the analysis

Open `final-project-3-zims-1.Rproj` in RStudio and run the scripts in `scripts/` in numbered order. The pipeline is:

1. `01_initial_setup.R` through `04_model_specs_workflows.R` prepare the data, recipes, and workflows.
2. The seven scripts in `scripts/tuning/` (step 05) tune the models with hyperparameters. Ordinary least squares has no tuning step.
3. The eight scripts in `scripts/fitting/` (step 06) fit each model on the training set.
4. `07_model_comparison.R` and `08_final_model.R` compare the nine models and evaluate the best single model on the held-out test set.
5. `09_stack_candidates.R` through `12_stack_vs_bt.R` build, evaluate, and benchmark the stacked ensemble.

Each script writes its outputs to the matching folder under `results/`, so later scripts read the saved objects rather than recomputing earlier steps. The most expensive models were tuned on a stratified subsample for tractability and then refit on the full training set; see the report appendix for details.

The reports and memos in `memos/reports/` read these saved result objects through relative paths, so they can be rendered once the pipeline has produced its outputs.

## Notes

The fitted stacked-ensemble object (`results/fitted_results/housing_stack_fit.rda`) is large (about 119 MB) and may be excluded from version control; it can be regenerated by running the stacking scripts.
