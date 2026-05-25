# STAT 301-3 Final Project
# Script 01: Initial Setup

# load libraries
library(tidyverse)
library(tidymodels)
library(geosphere)

tidymodels_prefer()

# load data
housing <- read_csv("data/nyc_housing_base.csv") |>
  janitor::clean_names()


stations <- read_csv("data/subway_stations.csv")

# data cleaning

housing <- housing |>
  mutate(
    sale_price = log(sale_price),
    borough_y = as.factor(borough_y),
    landuse = as.factor(landuse),
    bldgclass = as.factor(bldgclass),
    commercial_share = comarea / bldgarea
  ) |>
  select(-borough_x, -building_age, -unitstotal, -resarea, -comarea) # multicollinearity

# integrating housing & subway data (from PM1)

station_coords <- stations |>
  select(lon = gtfs_longitude, lat = gtfs_latitude) |>
  as.matrix()

housing <- housing |>
  mutate(
    dist_to_nearest_subway_mi = map2_dbl(longitude, latitude, \(lon, lat) {
      dists <- distHaversine(c(lon, lat), station_coords)
      min(dists) * 0.000621371
    }),
    n_stations_within_half_mi = map2_int(longitude, latitude, \(lon, lat) {
      dists <- distHaversine(c(lon, lat), station_coords)
      sum(dists * 0.000621371 <= 0.5)
    })
  )

set.seed(320)

housing_split <- initial_split(housing, prop = 0.8, strata = sale_price)

housing_train <- training(housing_split)
housing_test <- testing(housing_split)

housing_folds <- vfold_cv(housing_train, v = 5, repeats = 3, strata = sale_price)

# write to processed data folder
save(housing, file = "data/processed/housing_cleaned.rda")
save(housing_train, file = "data/processed/housing_train.rda")
save(housing_test, file = "data/processed/housing_test.rda")
save(housing_folds, file = "data/processed/housing_folds.rda")