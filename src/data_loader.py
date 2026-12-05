"""
Data Loader Module for House Price Prediction.

Handles dataset loading from local cache or scikit-learn, provides dataset
exploration utilities, and cleanly separates features from the target variable.
"""

import os
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing


def load_housing_data(data_path: str = "data/raw/california_housing.csv") -> pd.DataFrame:
    """
    Load the California Housing dataset.
    
    Checks if a local CSV copy exists first; if not, fetches the dataset
    from scikit-learn and caches it locally.
    
    Args:
        data_path: Filepath to the raw CSV file.
        
    Returns:
        pd.DataFrame containing the 8 features and the target variable 'MedHouseVal'.
    """
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
    else:
        # Fallback to fetching via scikit-learn
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        housing = fetch_california_housing(as_frame=True)
        df = housing.frame
        df.to_csv(data_path, index=False)
        
    return df


def explore_dataset(df: pd.DataFrame, target_col: str = "MedHouseVal") -> Dict[str, Any]:
    """
    Perform comprehensive dataset exploration and return key metrics.
    
    Args:
        df: Input DataFrame.
        target_col: Name of the target variable column.
        
    Returns:
        Dictionary containing shapes, column types, statistics, missing counts,
        and duplicate counts.
    """
    dimensions = df.shape
    columns = list(df.columns)
    dtypes = df.dtypes.to_dict()
    missing_values = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_count = int(df.duplicated().sum())
    stats_summary = df.describe().T
    
    target_summary = {
        "mean": float(df[target_col].mean()),
        "std": float(df[target_col].std()),
        "median": float(df[target_col].median()),
        "min": float(df[target_col].min()),
        "max": float(df[target_col].max()),
        "skewness": float(df[target_col].skew())
    }
    
    return {
        "dimensions": dimensions,
        "columns": columns,
        "dtypes": dtypes,
        "missing_values": missing_values,
        "total_missing": total_missing,
        "duplicate_count": duplicate_count,
        "stats_summary": stats_summary,
        "target_summary": target_summary
    }


def split_features_target(
    df: pd.DataFrame, 
    target_col: str = "MedHouseVal"
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate input features (X) and target variable (y).
    
    Args:
        df: Input DataFrame.
        target_col: Name of the target column.
        
    Returns:
        Tuple of (X, y) where X is a DataFrame and y is a Series.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in dataframe columns: {df.columns.tolist()}")
        
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    
    return X, y


if __name__ == "__main__":
    data = load_housing_data()
    summary = explore_dataset(data)
    print("=== California Housing Dataset Summary ===")
    print(f"Dataset Shape: {summary['dimensions'][0]} rows x {summary['dimensions'][1]} columns")
    print(f"Total Missing Values: {summary['total_missing']}")
    print(f"Duplicate Rows: {summary['duplicate_count']}")
    print("\nTarget Variable (MedHouseVal) Summary ($100,000s):")
    for k, v in summary['target_summary'].items():
        print(f"  {k}: {v:.4f}")
    X, y = split_features_target(data)
    print(f"\nFeatures shape: {X.shape}, Target shape: {y.shape}")

