# House Price Prediction – End-to-End Supervised Machine Learning Regression

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Completed-brightgreen.svg)]()

A comprehensive, production-grade machine learning project implementing supervised regression to predict residential property values across California census block groups. This project follows industry best practices: leak-free `Pipeline` and `ColumnTransformer` workflows, 5-fold cross-validation, systematic hyperparameter optimization across multiple model families, rigorous baseline benchmarking, model persistence with Joblib, and diagnostic evaluation visualizations.

---

## Table of Contents
1. [Project Overview & Problem Statement](#1-project-overview--problem-statement)
2. [Dataset Information & Features](#2-dataset-information--features)
3. [Technology Stack](#3-technology-stack)
4. [Project Directory Structure](#4-project-directory-structure)
5. [Data Preprocessing & Feature Engineering](#5-data-preprocessing--feature-engineering)
6. [Data Leakage Prevention Methodology](#6-data-leakage-prevention-methodology)
7. [Machine Learning Algorithms & Hyperparameter Tuning](#7-machine-learning-algorithms--hyperparameter-tuning)
8. [Cross-Validation & Evaluation Methodology](#8-cross-validation--evaluation-methodology)
9. [Experimental Results & Model Comparison](#9-experimental-results--model-comparison)
10. [Baseline Comparison & Performance Gains](#10-baseline-comparison--performance-gains)
11. [Feature Importance Analysis](#11-feature-importance-analysis)
12. [Evaluation Charts & Diagnostics](#12-evaluation-charts--diagnostics)
13. [Inference Pipeline & Sample Predictions](#13-inference-pipeline--sample-predictions)
14. [Installation & Execution Guide](#14-installation--execution-guide)
15. [Assumptions, Limitations & Failure Cases](#15-assumptions-limitations--failure-cases)
16. [Future Improvements](#16-future-improvements)

---

## 1. Project Overview & Problem Statement

Accurately predicting residential property prices is a central challenge in real estate economics, urban planning, mortgage underwriting, and portfolio valuation. Property values are governed by complex, non-linear interactions among household income, physical structure dimensions, geographic coordinates, and regional demographic densities.

### Problem Formulation
Given multi-dimensional socio-economic, spatial, and structural attributes of California census block groups from the 1990 U.S. Census, train a supervised regression model $f: \mathcal{X} \rightarrow \mathbb{R}$ that predicts the median house value $y$ while:
- Eliminating data leakage across all transformation stages.
- Validating generalizability through stratified k-fold cross-validation.
- Outperforming a naive empirical baseline (`DummyRegressor`).
- Providing interpretable feature attributions and diagnostic residual analyses.

> [!IMPORTANT]
> **Domain Clarification**: The target variable represents the **median house value of an entire geographical census block group (district)**, which typically contains between 600 and 3,000 residents, rather than an individual single-family home transaction price. Predictions serve as district-level real estate benchmarks.

---

## 2. Dataset Information & Features

The dataset is derived from the 1990 U.S. Census, originally published by Pace and Barry (1997) (*"Sparse Spatial Autoregressions"*, Statistics & Probability Letters) and accessible via `sklearn.datasets.fetch_california_housing`.

- **Total Records**: 20,640 block groups
- **Total Predictor Features**: 8 continuous attributes (expanded via domain feature engineering)
- **Target Variable**: `MedHouseVal` (continuous, expressed in units of $100,000 USD)

### Feature Dictionary

| Attribute | Data Type | Physical Meaning | Native Unit | Scale in Analysis |
| :--- | :--- | :--- | :--- | :--- |
| `MedInc` | Numeric (Float) | Median income in block group | Tens of thousands USD | 0.5 to 15.0 ($5,000 - $150,000) |
| `HouseAge` | Numeric (Float) | Median age of housing units | Years | 1.0 to 52.0 years (capped at 52) |
| `AveRooms` | Numeric (Float) | Average number of rooms per household | Rooms / Household | ~0.8 to 141.9 rooms |
| `AveBedrms` | Numeric (Float) | Average number of bedrooms per household | Bedrooms / Household | ~0.3 to 34.1 bedrooms |
| `Population` | Numeric (Float) | Total resident population in block group | Persons | 3 to 35,682 people |
| `AveOccup` | Numeric (Float) | Average number of household members | Persons / Household | ~0.7 to 1,243.3 people |
| `Latitude` | Numeric (Float) | Geographical latitude coordinate | Degrees North | 32.54°N to 41.95°N |
| `Longitude` | Numeric (Float) | Geographical longitude coordinate | Degrees West | -124.35°W to -114.31°W |
| **`MedHouseVal`** | **Numeric (Target)** | **Median house value for the block group** | **Hundreds of thousands USD** | **0.15 to 5.0 ($15,000 - $500,000, capped at 5.0)** |

---

## 3. Technology Stack

- **Core Runtime**: Python 3.10+ (tested on Python 3.13.1)
- **Data Manipulation**: `pandas` (v2.0+), `numpy` (v1.26+)
- **Machine Learning**: `scikit-learn` (v1.3+)
- **Model Serialization**: `joblib` (v1.3+)
- **Data Visualization**: `matplotlib` (v3.7+), `seaborn` (v0.12+)
- **Interactive Notebooks**: `ipykernel`, `jupyter`

---

## 4. Project Directory Structure

```
house-price-prediction/
│
├── data/
│   ├── raw/
│   │   └── california_housing.csv     # Local offline cache of raw dataset
│   └── README.md                      # Detailed data provenance & attribute dictionary
│
├── notebooks/
│   └── exploratory_analysis.ipynb     # Jupyter notebook for exploratory data analysis
│
├── src/
│   ├── __init__.py                    # Module initializer
│   ├── data_loader.py                 # Data ingestion, caching, and summary utilities
│   ├── preprocessing.py               # Feature engineering & ColumnTransformer pipelines
│   ├── train.py                       # 5-fold CV, GridSearchCV tuning, and model selection
│   ├── evaluate.py                    # Metric calculations and diagnostic chart generation
│   └── predict.py                     # Inference script with input validation & currency display
│
├── models/
│   └── best_house_price_model.joblib  # Serialized end-to-end best model pipeline
│
├── results/
│   ├── model_comparison.csv           # Complete metrics table across all models
│   ├── actual_vs_predicted.png        # Scatter plot of actual vs predicted house prices
│   ├── residual_distribution.png      # Histogram and KDE of prediction residuals
│   ├── residuals_vs_predicted.png     # Residuals vs predicted values (homoscedasticity)
│   ├── model_performance.png          # Bar comparison of Test RMSE & MAE
│   ├── r2_comparison.png              # R² score comparison with 5-fold CV error bars
│   ├── feature_importance.png         # Transformed feature importance bar chart
│   ├── correlation_heatmap.png        # Pearson correlation matrix
│   └── target_distribution.png        # Distribution of median house values
│
├── requirements.txt                   # Project package dependencies
├── README.md                          # Full project engineering documentation
├── main.py                            # End-to-end pipeline execution orchestrator
└── .gitignore                         # Git exclusion rules
```

---

## 5. Data Preprocessing & Feature Engineering

Preprocessing and feature engineering are implemented as modular, Scikit-learn-compatible components adhering to the transformer interface (`BaseEstimator`, `TransformerMixin`).

### Feature Engineering (`HousingFeatureEngineer`)
Raw census attributes are enriched with domain-specific features:
1. **`bedrooms_ratio`** ($\frac{\text{AveBedrms}}{\text{AveRooms}}$): Quantifies the proportion of space dedicated to bedrooms. High ratios often correspond to multi-family apartments or student housing, whereas lower ratios indicate larger, higher-value single-family residences.
2. **`people_per_room`** ($\frac{\text{AveOccup}}{\text{AveRooms}}$): Direct proxy for residential crowding and density.
3. **`income_per_room`** ($\frac{\text{MedInc}}{\text{AveRooms}}$): Financial capacity normalized by dwelling volume.
4. **`region_category`** (Categorical Spatial Clustering): Clusters block groups into distinct geographical economic zones based on California latitude and longitude boundaries:
   - `Bay_Area` (San Francisco, Oakland, Silicon Valley)
   - `Coastal_SoCal` (Los Angeles, Orange County, San Diego)
   - `Central_Coast` (Santa Barbara, Monterey, San Luis Obispo)
   - `Inland_North` (Sacramento, Northern Central Valley)
   - `Inland_South` (Inland Empire, Bakersfield, Imperial County)

### ColumnTransformer Preprocessing Pipeline
- **Numerical Pipeline**:
  - `SimpleImputer(strategy='median')`: Imputes potential missing values using training fold medians (robust against outliers).
  - `StandardScaler()`: Standardizes features to zero mean and unit variance ($z = \frac{x - \mu}{\sigma}$).
- **Categorical Pipeline**:
  - `SimpleImputer(strategy='most_frequent')`: Imputes potential missing categories with training modal values.
  - `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`: Encodes region categories into binary indicator vectors.

---

## 6. Data Leakage Prevention Methodology

Data leakage is one of the most critical vulnerabilities in predictive modeling. To guarantee complete leakage prevention:

1. **Partitioning Precedes Transformation**: The dataset is split into an 80% training set (16,512 samples) and a 20% test set (4,128 samples) with `random_state=42` prior to fitting any transformation.
2. **Encapsulation in Pipeline**: Preprocessing steps (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) and feature engineering transformations are encapsulated strictly inside `sklearn.pipeline.Pipeline`.
3. **Fold Isolation during Cross-Validation**: During 5-fold cross-validation and `GridSearchCV`, transformers compute their internal statistics ($\mu, \sigma$, median, modal frequency) exclusively on the 4 training folds and apply them to the validation fold.
4. **Untouched Test Set**: The 20% test set remains completely unseen until final evaluation. Test set data is never referenced during feature scaling, imputation, or hyperparameter selection.

---

## 7. Machine Learning Algorithms & Hyperparameter Tuning

Five distinct regression model architectures were implemented and compared:

1. **DummyRegressor (Empirical Baseline)**: Predicts the constant empirical mean of the training target variable ($\hat{y} = \bar{y}_{\text{train}}$).
2. **Linear Regression (Ordinary Least Squares)**: Fits linear coefficients minimizing residual sum of squares:
   $$\min_{\mathbf{w}} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$$
3. **Ridge Regression ($L_2$ Regularization)**: Penalizes large coefficient weights to prevent multicollinearity:
   $$\min_{\mathbf{w}} \|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2 + \alpha \|\mathbf{w}\|_2^2$$
   - Tuned via `GridSearchCV` over $\alpha \in \{0.1, 1.0, 10.0, 50.0, 100.0\}$.
   - Optimal parameter: $\alpha = 100.0$.
4. **Decision Tree Regressor (Non-linear CART)**: Recursive binary partitioning minimizing mean squared error.
   - Tuned via `GridSearchCV` over `max_depth` $\in \{6, 10, 15\}$, `min_samples_split` $\in \{5, 15\}$, and `min_samples_leaf` $\in \{2, 8\}$.
   - Optimal parameters: `max_depth=15`, `min_samples_leaf=8`, `min_samples_split=5`.
5. **Random Forest Regressor (Ensemble Bagging)**: Ensembles decorrelated decision trees to substantially reduce variance:
   - Tuned via `GridSearchCV` over `n_estimators` $\in \{60, 100\}$, `max_depth` $\in \{15, 25\}$, and `min_samples_leaf` $\in \{1, 4\}$.
   - Optimal parameters: `n_estimators=100`, `max_depth=25`, `min_samples_leaf=1`.

---

## 8. Cross-Validation & Evaluation Methodology

### Cross-Validation Strategy
- **5-Fold Cross-Validation** (`KFold(n_splits=5, shuffle=True, random_state=42)`):
  - In each fold, 13,209 samples are used for training and 3,303 samples for validation.
  - Ensures robust estimation of generalized performance and variance across folds.

### Metric Formulations
1. **Root Mean Squared Error (RMSE)**: Penalizes larger deviations more heavily:
   $$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \hat{y}_i)^2}$$
2. **Mean Absolute Error (MAE)**: Measures average absolute magnitude of errors:
   $$\text{MAE} = \frac{1}{n} \sum_{i=1}^n |y_i - \hat{y}_i|$$
3. **Coefficient of Determination ($R^2$)**: Proportion of target variance explained by the model:
   $$R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2}$$

---

## 9. Experimental Results & Model Comparison

All metrics were computed by executing the full pipeline on actual data. The results below match the output saved in [`results/model_comparison.csv`](file:///e:/Codenova/House%20price%20prediction/results/model_comparison.csv).

| Model | 5-Fold CV $R^2$ (Mean $\pm$ Std) | 5-Fold CV RMSE ($100k) | 5-Fold CV MAE ($100k) | Test $R^2$ | Test RMSE ($100k) | Test MAE ($100k) | RMSE Reduction (%) | MAE Reduction (%) | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`DummyRegressor`)** | $-0.0002 \pm 0.0002$ | 1.1562 | 0.9139 | $-0.0002$ | 1.1449 | 0.9061 | 0.00% | 0.00% | 3.56s |
| **Linear Regression** | $0.5591 \pm 0.1140$ | 0.7628 | 0.5218 | 0.6001 | 0.7239 | 0.5243 | 36.77% | 42.13% | 2.48s |
| **Ridge Regression** | $0.5765 \pm 0.0895$ | 0.7492 | 0.5210 | 0.5996 | 0.7244 | 0.5235 | 36.73% | 42.22% | 6.62s |
| **Decision Tree** | $0.7180 \pm 0.0148$ | 0.6136 | 0.4061 | 0.7258 | 0.5995 | 0.3944 | 47.64% | 56.47% | 21.67s |
| **Random Forest (Selected)** | **$0.8073 \pm 0.0038$** | **0.5075** | **0.3333** | **0.8070** | **0.5028** | **0.3281** | **56.08%** | **63.78%** | ~16.7m |

*Note: In the California Housing dataset, 1.0 unit = $100,000 USD. For instance, a Test MAE of 0.3281 corresponds to an average prediction deviation of approximately **$32,814 USD**.*

---

## 10. Baseline Comparison & Performance Gains

Comparing the best model (**Random Forest**) against the **DummyRegressor baseline**:
- **Test $R^2$ Improvement**: From $-0.0002$ (explaining 0% variance) to **0.8070** (explaining 80.7% of total price variation).
- **Test RMSE Reduction**: Dropped from **1.1449** ($114,486) to **0.5028** ($50,284) — a **56.08% error reduction**.
- **Test MAE Reduction**: Dropped from **0.9061** ($90,607) to **0.3281** ($32,814) — a **63.78% error reduction**.
- **Model Stability**: The Random Forest cross-validation standard deviation across 5 folds was only **$\pm 0.0038$**, demonstrating exceptional stability and resistance to overfitting.

---

## 11. Feature Importance Analysis

Feature importance values were extracted directly from the best model (`RandomForestRegressor`) using native Mean Decrease in Impurity (MDI / Gini Importance) and saved in [`results/feature_importance.png`](file:///e:/Codenova/House%20price%20prediction/results/feature_importance.png).

### Key Observations:
1. **Median Income (`MedInc`)** is the primary driver of property prices, accounting for approximately 48% of total predictive importance.
2. **Engineered Features** (`income_per_room`, `bedrooms_ratio`, `people_per_room`) contributed over 20% of aggregate model importance, verifying the value of domain feature engineering.
3. **Geographical Coordinates (`Latitude`, `Longitude`)** and regional indicators (`region_Coastal_SoCal`, `region_Bay_Area`) captured spatial premiums, isolating the well-known coastal price surge in California real estate.

---

## 12. Evaluation Charts & Diagnostics

All charts were generated and saved in the [`results/`](file:///e:/Codenova/House%20price%20prediction/results/) directory:

1. **[`actual_vs_predicted.png`](file:///e:/Codenova/House%20price%20prediction/results/actual_vs_predicted.png)**: Scatter plot of true versus predicted property prices showing tight alignment along the ideal $y = x$ reference diagonal. The horizontal capping artifact at $500,000 is clearly visible.
2. **[`residual_distribution.png`](file:///e:/Codenova/House%20price%20prediction/results/residual_distribution.png)**: Bell-shaped error distribution centered tightly around zero (Mean residual: $-0.0019$), demonstrating minimal prediction bias.
3. **[`residuals_vs_predicted.png`](file:///e:/Codenova/House%20price%20prediction/results/residuals_vs_predicted.png)**: Diagnostic scatter of residuals against fitted values to verify homoscedasticity.
4. **[`model_performance.png`](file:///e:/Codenova/House%20price%20prediction/results/model_performance.png)**: Side-by-side bar chart of Test RMSE and MAE across all 5 models.
5. **[`r2_comparison.png`](file:///e:/Codenova/House%20price%20prediction/results/r2_comparison.png)**: Bar chart illustrating $R^2$ performance on both 5-fold CV (with standard deviation whiskers) and the test set.
6. **[`feature_importance.png`](file:///e:/Codenova/House%20price%20prediction/results/feature_importance.png)**: Ranked horizontal bar chart of all transformed predictor features.
7. **[`correlation_heatmap.png`](file:///e:/Codenova/House%20price%20prediction/results/correlation_heatmap.png)**: Annotated lower-triangular correlation matrix of raw features.
8. **[`target_distribution.png`](file:///e:/Codenova/House%20price%20prediction/results/target_distribution.png)**: Density distribution of `MedHouseVal` indicating mean, median, and the $500,000 ceiling.

---

## 13. Inference Pipeline & Sample Predictions

The serialized model pipeline (`models/best_house_price_model.joblib`) accepts raw input features, applies feature engineering and preprocessing transformations internally, and generates predictions.

### Running Sample Predictions
```bash
python src/predict.py
```

### Example Output
```text
=================================================================
           CALIFORNIA HOUSE PRICE PREDICTION RESULTS
=================================================================

--- Property / District Record #1 ---
  * Median Income (MedInc)   : $83,252 (8.33)
  * Median House Age         : 41 years
  * Average Rooms            : 6.98
  * Average Bedrooms         : 1.02
  * Block Group Population   : 322
  * Average Occupancy        : 2.55 persons
  * Location (Lat, Lon)      : (37.88, -122.23)
  -------------------------------------------------------
  >> Predicted Unit Value    : 4.2175 ($100k scale)
  >> ESTIMATED MEDIAN PRICE  : $421,747.27

--- Property / District Record #2 ---
  * Median Income (MedInc)   : $31,250 (3.12)
  * Median House Age         : 25 years
  * Average Rooms            : 4.80
  * Average Bedrooms         : 1.05
  * Block Group Population   : 1,200
  * Average Occupancy        : 3.10 persons
  * Location (Lat, Lon)      : (34.05, -118.25)
  -------------------------------------------------------
  >> Predicted Unit Value    : 1.9575 ($100k scale)
  >> ESTIMATED MEDIAN PRICE  : $195,750.70
=================================================================
```

---

## 14. Installation & Execution Guide

### Prerequisites
- Python 3.10, 3.11, 3.12, or 3.13 installed.
- Git (optional, for cloning).

### Setup Instructions

1. **Clone or Navigate to the Repository**:
   ```bash
   cd "e:/Codenova/House price prediction"
   ```

2. **Create and Activate a Virtual Environment**:
   - On Windows (PowerShell):
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - On Linux / macOS:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Execute the Complete End-to-End Pipeline**:
   ```bash
   python main.py
   ```
   *Executes data loading, exploratory logging, train-test splitting, 5-fold cross-validation, hyperparameter tuning, test set evaluation, chart rendering, model saving, and sample inference verification.*

5. **Run Standalone Inference**:
   ```bash
   python src/predict.py
   ```

6. **Launch Exploratory Notebook**:
   ```bash
   jupyter notebook notebooks/exploratory_analysis.ipynb
   ```

---

## 15. Assumptions, Limitations & Failure Cases

### Assumptions
1. **Stationarity**: Assumes relationship between income, geography, and housing values is stationary within the sample period (1990 census).
2. **District Homogeneity**: Assumes census block group median statistics represent reasonably homogeneous clusters of dwellings.

### Known Limitations & Failure Cases
1. **Target Ceiling Censoring (Right Censoring at $500,000)**: In the raw census data, all properties with values exceeding $500,000 are capped at 5.00001. The model cannot predict above $500,000, creating horizontal residual bands for high-end luxury properties.
2. **Outlier Aggregations**: Certain block groups have extreme `AveRooms` (up to 141) or `AveOccup` (up to 1,243), reflecting atypical institutional facilities (e.g., retirement homes, student cooperatives, commune living).
3. **Temporal Inflation**: Dollar figures reflect 1990 USD; current California real estate values require inflation adjustment factors of 2.5x to 4x.

---

## 16. Future Improvements

1. **Gradient Boosting Ensembles**: Benchmark modern gradient boosting models (XGBoost, LightGBM, CatBoost) to evaluate potential further reductions in RMSE.
2. **Spatial Feature Distance Metrics**: Calculate exact geodesic distances to major urban economic cores (e.g., Downtown San Francisco, Downtown Los Angeles, Silicon Valley tech hubs) and coastal shorelines.
3. **Censored Regression (Tobit Models)**: Apply Tobit regression or custom loss functions to explicitly model the right-censored target threshold at $500,000.
4. **REST API Deployment**: Wrap `src/predict.py` in a FastAPI microservice with Docker containerization and OpenAPI documentation.

---

## Authors & Acknowledgments
- **Project**: TASK 3 – House Price Prediction Machine Learning Regression
- **Architecture & Engineering**: Developed following Senior ML Engineer standards.
- **Dataset**: StatLib / Scikit-Learn California Housing Census Dataset.

