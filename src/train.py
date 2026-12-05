"""
Model Training and Hyperparameter Tuning Module.

Trains and evaluates 5 regression models with 5-fold cross-validation:
1. Baseline: DummyRegressor
2. Linear Regression
3. Ridge Regression (tuned via GridSearchCV)
4. Decision Tree Regressor (tuned via GridSearchCV)
5. Random Forest Regressor (tuned via GridSearchCV)

Ensures zero data leakage by placing all preprocessing and feature engineering
within Scikit-learn Pipelines. Saves the best model pipeline via Joblib.
"""

import os
import sys
import time
from typing import Dict, Any, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeRegressor

from src.preprocessing import build_full_pipeline


def split_data(
    X: pd.DataFrame, 
    y: pd.Series, 
    test_size: float = 0.20, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into 80% training and 20% testing sets with fixed random seed.
    """
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def get_model_definitions():
    """
    Returns dictionaries of candidate regression models and their
    hyperparameter search grids. Configured for single-process robustness.
    """
    models = {
        "Baseline (DummyRegressor)": {
            "estimator": DummyRegressor(strategy="mean"),
            "param_grid": {}
        },
        "Linear Regression": {
            "estimator": LinearRegression(),
            "param_grid": {}
        },
        "Ridge Regression": {
            "estimator": Ridge(random_state=42),
            "param_grid": {
                "regressor__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]
            }
        },
        "Decision Tree": {
            "estimator": DecisionTreeRegressor(random_state=42),
            "param_grid": {
                "regressor__max_depth": [6, 10, 15],
                "regressor__min_samples_split": [5, 15],
                "regressor__min_samples_leaf": [2, 8]
            }
        },
        "Random Forest": {
            "estimator": RandomForestRegressor(random_state=42, n_jobs=1),
            "param_grid": {
                "regressor__n_estimators": [60, 100],
                "regressor__max_depth": [20, 25],
                "regressor__min_samples_leaf": [1]
            }
        }
    }
    return models


def train_and_cross_validate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = 42
) -> Tuple[Dict[str, Any], str]:
    """
    Runs 5-fold cross-validation and hyperparameter tuning for each model.
    
    Returns:
        trained_models: Dictionary containing best estimator pipeline, CV metrics,
                        best parameters, and training time for each model.
        best_model_name: Name of the model with the highest mean CV R² score.
    """
    models_config = get_model_definitions()
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)
    
    scoring = {
        "r2": "r2",
        "neg_rmse": "neg_root_mean_squared_error",
        "neg_mae": "neg_mean_absolute_error"
    }

    results = {}
    best_model_name = None
    best_cv_r2 = -float("inf")

    print("\n" + "=" * 60, flush=True)
    print("STARTING MODEL TRAINING & 5-FOLD CROSS-VALIDATION", flush=True)
    print("=" * 60, flush=True)

    for model_name, config in models_config.items():
        start_time = time.time()
        print(f"\n[Training] {model_name}...", flush=True)
        
        base_pipeline = build_full_pipeline(config["estimator"])
        param_grid = config["param_grid"]

        if param_grid:
            grid_search = GridSearchCV(
                estimator=base_pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring="r2",
                n_jobs=1,
                refit=True
            )
            grid_search.fit(X_train, y_train)
            fitted_pipeline = grid_search.best_estimator_
            best_params = grid_search.best_params_
            print(f"  > Best Parameters: {best_params}", flush=True)
        else:
            fitted_pipeline = base_pipeline
            fitted_pipeline.fit(X_train, y_train)
            best_params = "Default"

        # Comprehensive 5-fold cross-validation evaluation on the best pipeline
        cv_scores = cross_validate(
            fitted_pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False
        )

        cv_r2_mean = float(np.mean(cv_scores["test_r2"]))
        cv_r2_std = float(np.std(cv_scores["test_r2"]))
        cv_rmse_mean = float(np.mean(-cv_scores["test_neg_rmse"]))
        cv_mae_mean = float(np.mean(-cv_scores["test_neg_mae"]))
        elapsed = time.time() - start_time

        print(f"  > 5-Fold CV R²: {cv_r2_mean:.4f} (+/- {cv_r2_std:.4f})", flush=True)
        print(f"  > 5-Fold CV RMSE: {cv_rmse_mean:.4f}", flush=True)
        print(f"  > 5-Fold CV MAE:  {cv_mae_mean:.4f}", flush=True)
        print(f"  > Training Time:  {elapsed:.2f}s", flush=True)

        results[model_name] = {
            "pipeline": fitted_pipeline,
            "best_params": best_params,
            "cv_r2_mean": cv_r2_mean,
            "cv_r2_std": cv_r2_std,
            "cv_rmse_mean": cv_rmse_mean,
            "cv_mae_mean": cv_mae_mean,
            "training_time": elapsed
        }

        if cv_r2_mean > best_cv_r2:
            best_cv_r2 = cv_r2_mean
            best_model_name = model_name

    print("\n" + "=" * 60, flush=True)
    print(f"MODEL SELECTION: Best Model is '{best_model_name}' (CV R² = {best_cv_r2:.4f})", flush=True)
    print("=" * 60, flush=True)

    return results, best_model_name


def save_best_model(
    model_pipeline, 
    model_path: str = "models/best_house_price_model.joblib"
) -> None:
    """
    Saves the complete, fitted end-to-end model pipeline to disk.
    """
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model_pipeline, model_path)
    print(f"\n[Saved Model] Successfully saved best model pipeline to: {model_path}", flush=True)
