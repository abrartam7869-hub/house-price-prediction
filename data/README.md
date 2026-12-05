# California Housing Dataset

## Overview
This directory contains data files and caching documentation for the **California Housing Dataset**, derived from the 1990 U.S. Census. The dataset is used to develop a supervised regression model predicting regional median residential property values across California block groups (census districts).

## Source and Provenance
- **Original Source**: Pace, R. Kelley, and Ronald Barry. *"Sparse Spatial Autoregressions."* Statistics & Probability Letters 33.3 (1997): 291-297.
- **Distribution**: Available via StatLib and bundled through `sklearn.datasets.fetch_california_housing`.
- **Local Cache**: `data/raw/california_housing.csv` (contains all 20,640 records across 9 attributes).

## Dataset Characteristics
- **Total Instances**: 20,640 block groups
- **Total Attributes**: 8 continuous predictor features + 1 continuous target variable
- **Missing Values**: 0 in original raw data (median and most frequent imputers are included in preprocessing pipelines for operational robustness).

## Attribute Descriptions

| Attribute | Type | Description | Unit / Scale |
| :--- | :--- | :--- | :--- |
| `MedInc` | Continuous (Numeric) | Median income in block group | Tens of thousands of USD (e.g., 3.87 = $38,700) |
| `HouseAge` | Continuous (Numeric) | Median house age in block group | Years (capped at 52 years) |
| `AveRooms` | Continuous (Numeric) | Average number of rooms per household | Rooms / Household |
| `AveBedrms` | Continuous (Numeric) | Average number of bedrooms per household | Bedrooms / Household |
| `Population` | Continuous (Numeric) | Block group population | Number of people |
| `AveOccup` | Continuous (Numeric) | Average number of household members | Occupants / Household |
| `Latitude` | Continuous (Numeric) | Block group latitude coordinate | Degrees North |
| `Longitude` | Continuous (Numeric) | Block group longitude coordinate | Degrees West |
| **`MedHouseVal`** | **Target (Continuous)** | **Median house value for California districts** | **Hundreds of thousands of USD ($100,000s, capped at 5.0 = $500,000)** |

## Important Domain Disclaimer
The target variable (`MedHouseVal`) represents the **median house value of an entire geographical census block group**, not the transaction sale price of an individual single-family home. A census block group typically contains between 600 and 3,000 residents. Predictions should be interpreted as district-level real estate benchmarks.

