# STAT 301-3 Final Project
# Script 01: Initial Setup

# load libraries
library(tidyverse)
library(tidymodels)

tidymodels_prefer()

# load data
housing <- read_csv("data/nyc_housing_base.csv") |>
  janitor::clean_names()