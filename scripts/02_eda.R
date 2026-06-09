# STAT 301-3 Final Project
# Script 02 Exploratory Data Analysis
#
# Rubric note on the train/test boundary:
#   - Response variable, missingness, and categorical class-imbalance checks are
#     run on the ENTIRE dataset (allowed and expected).
#   - Relationship / transformation exploration is run on the TRAINING set ONLY.
#     The test set (housing_test) is never loaded or touched here.
#
# Outputs (tables + figures) are written to results/eda/ for use in the report.

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

dir.create("results/eda/figures", recursive = TRUE, showWarnings = FALSE)

# load data ---------------------------------------------------------------------
load("data/processed/housing_cleaned.rda")   # full cleaned data (sale_price is logged)
load("data/processed/housing_train.rda")      # training only — for relationships

# small helper: sample skewness (avoids an extra package dependency)
skewness <- function(x) {
  x <- x[is.finite(x)]
  n <- length(x)
  if (n < 3) return(NA_real_)
  m <- mean(x); s <- sd(x)
  if (s == 0) return(0)
  (sum((x - m)^3) / n) / s^3
}

# ── 1. RESPONSE VARIABLE (full data, both scales) ─────────────────────────────
# sale_price was log-transformed in script 01, so we examine both the modeling
# scale (log) and the interpretable scale (dollars).

response_summary <- housing |>
  summarise(
    n        = n(),
    min_log  = min(sale_price),  max_log  = max(sale_price),
    mean_log = mean(sale_price), median_log = median(sale_price),
    sd_log   = sd(sale_price),   skew_log = skewness(sale_price)
  )

response_summary_usd <- housing |>
  transmute(price_usd = exp(sale_price)) |>
  summarise(
    min_usd = min(price_usd),  median_usd = median(price_usd),
    mean_usd = mean(price_usd), max_usd = max(price_usd),
    skew_usd = skewness(price_usd)
  )

# distribution on the log scale (what we model)
p_resp_log <- ggplot(housing, aes(x = sale_price)) +
  geom_histogram(bins = 50) +
  labs(x = "log(sale price)", y = "Count",
       title = "Distribution of the response on the log scale") +
  theme_minimal()

# distribution on the dollar scale (raw skew — motivates the log transform)
p_resp_usd <- ggplot(housing, aes(x = exp(sale_price))) +
  geom_histogram(bins = 50) +
  scale_x_log10(labels = scales::dollar) +
  labs(x = "Sale price (log10 axis)", y = "Count",
       title = "Distribution of the response on the dollar scale") +
  theme_minimal()

ggsave("results/eda/figures/response_log.png",  p_resp_log, width = 7, height = 5, dpi = 300)
ggsave("results/eda/figures/response_usd.png",  p_resp_usd, width = 7, height = 5, dpi = 300)

# ── 2. MISSINGNESS (full data) ────────────────────────────────────────────────
missing_summary <- housing |>
  summarise(across(everything(), ~ sum(is.na(.)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_missing") |>
  mutate(pct_missing = n_missing / nrow(housing)) |>
  arrange(desc(n_missing))

# non-finite check on numeric columns (catches Inf/NaN, e.g. div-by-zero in
# commercial_share) — these are NOT caught by is.na() and won't be fixed by
# mean imputation in the recipe, so flag them now.
nonfinite_summary <- housing |>
  summarise(across(where(is.numeric), ~ sum(!is.finite(.)))) |>
  pivot_longer(everything(), names_to = "variable", values_to = "n_nonfinite") |>
  filter(n_nonfinite > 0)

p_missing <- missing_summary |>
  filter(n_missing > 0) |>
  slice_head(n = 20) |>
  ggplot(aes(x = pct_missing, y = fct_reorder(variable, pct_missing))) +
  geom_col() +
  scale_x_continuous(labels = scales::percent) +
  labs(x = "Proportion missing", y = NULL,
       title = "Missingness by variable (full data)") +
  theme_minimal()

ggsave("results/eda/figures/missingness.png", p_missing, width = 7, height = 5, dpi = 300)

# ── 3. CATEGORICAL PREDICTORS / CLASS IMBALANCE (full data) ───────────────────
# cardinality + dominant-level share flags both high-cardinality factors (a
# dummy-encoding concern) and severe imbalance.
cat_vars <- housing |> select(where(is.factor)) |> names()

cat_cardinality <- map_dfr(cat_vars, function(v) {
  counts <- housing |> count(.data[[v]], sort = TRUE)
  tibble(
    variable        = v,
    n_levels        = nrow(counts),
    top_level       = as.character(counts[[1]][1]),
    top_level_share = counts$n[1] / sum(counts$n)
  )
}) |>
  arrange(desc(top_level_share))

# bar plots of each categorical (top 15 levels, rest lumped) on full data
for (v in cat_vars) {
  p_cat <- housing |>
    mutate(lvl = fct_lump_n(.data[[v]], n = 15)) |>
    count(lvl) |>
    ggplot(aes(x = n, y = fct_reorder(lvl, n))) +
    geom_col() +
    labs(x = "Count", y = NULL, title = paste("Level frequencies:", v)) +
    theme_minimal()
  ggsave(paste0("results/eda/figures/cat_", v, ".png"),
         p_cat, width = 7, height = 5, dpi = 300)
}

# ── 4. NUMERIC PREDICTORS: distributions & skewness (TRAINING only) ──────────
num_vars <- housing_train |>
  select(where(is.numeric), -sale_price) |>
  names()

numeric_skew <- map_dfr(num_vars, function(v) {
  x <- housing_train[[v]]
  tibble(variable = v, skewness = skewness(x),
         pct_zero = mean(x == 0, na.rm = TRUE))
}) |>
  arrange(desc(abs(skewness)))

# faceted histograms of numeric predictors
p_num_dist <- housing_train |>
  select(all_of(num_vars)) |>
  pivot_longer(everything(), names_to = "variable", values_to = "value") |>
  filter(is.finite(value)) |>
  ggplot(aes(x = value)) +
  geom_histogram(bins = 40) +
  facet_wrap(~ variable, scales = "free") +
  labs(title = "Numeric predictor distributions (training set)") +
  theme_minimal()

ggsave("results/eda/figures/numeric_distributions.png",
       p_num_dist, width = 10, height = 7, dpi = 300)

# correlation heatmap among numeric predictors (multicollinearity check)
cor_mat <- housing_train |>
  select(all_of(num_vars)) |>
  mutate(across(everything(), ~ ifelse(is.finite(.), ., NA))) |>
  cor(use = "pairwise.complete.obs")

p_cor <- as_tibble(cor_mat, rownames = "var1") |>
  pivot_longer(-var1, names_to = "var2", values_to = "corr") |>
  ggplot(aes(var1, var2, fill = corr)) +
  geom_tile() +
  scale_fill_gradient2(limits = c(-1, 1)) +
  labs(x = NULL, y = NULL, title = "Predictor correlations (training set)") +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave("results/eda/figures/correlations.png", p_cor, width = 8, height = 7, dpi = 300)

# ── 5. RELATIONSHIPS WITH THE TARGET (TRAINING only) ─────────────────────────
# numeric predictors vs log(sale_price)
p_num_vs_y <- housing_train |>
  select(sale_price, all_of(num_vars)) |>
  pivot_longer(-sale_price, names_to = "variable", values_to = "value") |>
  filter(is.finite(value)) |>
  ggplot(aes(x = value, y = sale_price)) +
  geom_point(alpha = 0.1) +
  geom_smooth(se = FALSE) +
  facet_wrap(~ variable, scales = "free_x") +
  labs(y = "log(sale price)",
       title = "Numeric predictors vs. response (training set)") +
  theme_minimal()

ggsave("results/eda/figures/numeric_vs_response.png",
       p_num_vs_y, width = 10, height = 7, dpi = 300)

# categorical predictors vs log(sale_price) (top 15 levels each)
for (v in cat_vars) {
  p_box <- housing_train |>
    mutate(lvl = fct_lump_n(.data[[v]], n = 15)) |>
    ggplot(aes(x = fct_reorder(lvl, sale_price), y = sale_price)) +
    geom_boxplot() +
    coord_flip() +
    labs(x = v, y = "log(sale price)",
         title = paste("Response by", v, "(training set)")) +
    theme_minimal()
  ggsave(paste0("results/eda/figures/box_", v, ".png"),
         p_box, width = 7, height = 6, dpi = 300)
}

# ── 6. WRITE OUT SUMMARY TABLES (for report tables) ──────────────────────────
save(response_summary,     file = "results/eda/response_summary.rda")
save(response_summary_usd, file = "results/eda/response_summary_usd.rda")
save(missing_summary,      file = "results/eda/missing_summary.rda")
save(nonfinite_summary,    file = "results/eda/nonfinite_summary.rda")
save(cat_cardinality,      file = "results/eda/cat_cardinality.rda")
save(numeric_skew,         file = "results/eda/numeric_skew.rda")

# quick console readout
print(response_summary)
print(missing_summary, n = Inf)
print(cat_cardinality)
print(numeric_skew, n = Inf)