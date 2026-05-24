# STAT 301-3 Final Project
# Script 01: Initial Setup

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load data
housing <- read_csv("data/nyc_housing_base.csv") |>
  janitor::clean_names()


subway <- read_csv("data/subway_stations.csv") |>
  janitor::clean_names()

# data cleaning

housing <- housing |>
  mutate(
    price = log_price,
    borough_y = as.factor(borough_y),
    landuse = as.factor(landuse),
    bldgclass = as.factor(bldgclass)
  ) |>
  select(-borough_x, yearbuilt, unitstotal, resarea) # multicollinearity
