"""
House Price Prediction Inference Module.

Loads the saved Joblib pipeline, validates user inputs, and performs house price
inference returning both raw unit values ($100,000s) and formatted USD currency.
"""

import os
import sys

# Ensure repository root is on sys.path for unpickling custom transformers
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
from typing import Dict, Any, Union, List
import joblib
import numpy as np
import pandas as pd


# Required raw input features expected by the pipeline
EXPECTED_FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]

# Physical and statistical validation bounds for California
VALIDATION_BOUNDS = {
    "MedInc": (0.1, 20.0),       # $1,000 to $200,000 annual income
    "HouseAge": (0.5, 100.0),    # 0.5 to 100 years
    "AveRooms": (0.5, 150.0),    # Average rooms per house
    "AveBedrms": (0.2, 50.0),    # Average bedrooms per house
    "Population": (1.0, 50000.0),# Census block population
    "AveOccup": (0.5, 100.0),    # Household size
    "Latitude": (32.0, 42.5),    # California latitude range
    "Longitude": (-125.0, -114.0)# California longitude range
}


def load_model(model_path: str = "models/best_house_price_model.joblib"):
    """
    Loads serialized machine learning pipeline from disk.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Saved model pipeline not found at '{model_path}'. "
            f"Please run model training (main.py or src/train.py) first."
        )
    return joblib.load(model_path)


def validate_input(input_data: Union[Dict[str, Any], pd.DataFrame]) -> pd.DataFrame:
    """
    Validates input features for presence, numeric data types, and reasonable physical boundaries.
    
    Args:
        input_data: Single dictionary or DataFrame containing required features.
        
    Returns:
        pd.DataFrame formatted and validated for model inference.
    """
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise TypeError(f"Expected input_data as dict or pd.DataFrame, received: {type(input_data)}")

    # 1. Feature existence check
    missing = [feat for feat in EXPECTED_FEATURES if feat not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required features: {missing}. Expected all: {EXPECTED_FEATURES}")

    # 2. Type and numerical conversion check
    for col in EXPECTED_FEATURES:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception as e:
            raise ValueError(f"Column '{col}' must contain numeric values. Error: {e}")

        # Check for NaN or Inf
        if df[col].isnull().any() or np.isinf(df[col]).any():
            raise ValueError(f"Column '{col}' contains NaN or Infinite values.")

    # 3. Domain boundary checks (warnings / error bounds)
    for col, (min_val, max_val) in VALIDATION_BOUNDS.items():
        out_of_bounds = df[(df[col] < min_val) | (df[col] > max_val)]
        if not out_of_bounds.empty:
            print(
                f"[Warning] Value for '{col}' is outside standard historical California bounds "
                f"[{min_val}, {max_val}]. Model will extrapolate."
            )

    return df[EXPECTED_FEATURES]


def predict_price(
    input_data: Union[Dict[str, Any], pd.DataFrame, List[Dict[str, Any]]],
    model_path: str = "models/best_house_price_model.joblib"
) -> List[Dict[str, Any]]:
    """
    Performs end-to-end house price prediction.
    
    Args:
        input_data: Input feature dictionary, list of dicts, or DataFrame.
        model_path: Path to serialized Joblib pipeline.
        
    Returns:
        List of prediction result dictionaries with unit price ($100k) and formatted USD.
    """
    model = load_model(model_path)
    
    if isinstance(input_data, list):
        df = pd.DataFrame(input_data)
    else:
        df = input_data

    validated_df = validate_input(df)
    raw_predictions = model.predict(validated_df)

    results = []
    for idx, raw_val in enumerate(raw_predictions):
        # Clip negative predictions at zero for physical validity
        adjusted_val = max(0.0, float(raw_val))
        usd_price = adjusted_val * 100000.0

        res = {
            "record_index": idx,
            "predicted_unit_value": round(adjusted_val, 4),
            "predicted_usd_formatted": f"${usd_price:,.2f}",
            "raw_value_100k": adjusted_val
        }
        results.append(res)

    return results


def format_prediction_output(predictions: List[Dict[str, Any]], input_df: pd.DataFrame):
    """
    Renders user-friendly formatted CLI prediction output.
    """
    print("\n" + "=" * 65)
    print("           CALIFORNIA HOUSE PRICE PREDICTION RESULTS")
    print("=" * 65)
    for p in predictions:
        idx = p["record_index"]
        row = input_df.iloc[idx]
        print(f"\n--- Property / District Record #{idx + 1} ---")
        print(f"  * Median Income (MedInc)   : ${row['MedInc']*10000:,.0f} ({row['MedInc']:.2f})")
        print(f"  * Median House Age         : {row['HouseAge']:.0f} years")
        print(f"  * Average Rooms            : {row['AveRooms']:.2f}")
        print(f"  * Average Bedrooms         : {row['AveBedrms']:.2f}")
        print(f"  * Block Group Population   : {row['Population']:,.0f}")
        print(f"  * Average Occupancy        : {row['AveOccup']:.2f} persons")
        print(f"  * Location (Lat, Lon)      : ({row['Latitude']:.2f}, {row['Longitude']:.2f})")
        print("  " + "-" * 55)
        print(f"  >> Predicted Unit Value    : {p['predicted_unit_value']:.4f} ($100k scale)")
        print(f"  >> ESTIMATED MEDIAN PRICE  : {p['predicted_usd_formatted']}")
    print("=" * 65)


if __name__ == "__main__":
    # Sample realistic scenarios for testing
    sample_records = [
        {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.98,
            "AveBedrms": 1.02,
            "Population": 322.0,
            "AveOccup": 2.55,
            "Latitude": 37.88,
            "Longitude": -122.23
        },
        {
            "MedInc": 3.1250,
            "HouseAge": 25.0,
            "AveRooms": 4.80,
            "AveBedrms": 1.05,
            "Population": 1200.0,
            "AveOccup": 3.10,
            "Latitude": 34.05,
            "Longitude": -118.25
        },
        {
            "MedInc": 1.7500,
            "HouseAge": 15.0,
            "AveRooms": 3.80,
            "AveBedrms": 1.15,
            "Population": 2400.0,
            "AveOccup": 4.20,
            "Latitude": 36.75,
            "Longitude": -119.75
        }
    ]

    sample_df = pd.DataFrame(sample_records)
    try:
        preds = predict_price(sample_df)
        format_prediction_output(preds, sample_df)
    except Exception as exc:
        print(f"Prediction execution notice: {exc}")

