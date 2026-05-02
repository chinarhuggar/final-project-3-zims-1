# STAT 301-3 Final Project
# Script 01: Initial Setup and EDA

# load libraries
library(tidyverse)

# load data
housing <- read_csv("data/nyc_housing_base.csv") |>
  janitor::clean_names()