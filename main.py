"""
Main Orchestration Pipeline for House Price Prediction.

Executes the machine learning workflow:
1. Loads California Housing dataset from local cache / scikit-learn.
2. Conducts dataset exploration and summary logging.
3. Splits data into 80% train and 20% test sets (random_state=42).
4. Trains, tunes, and cross-validates 5 regression models (or evaluates existing model).
5. Evaluates models on the untouched test set.
6. Exports model_comparison.csv and 8 high-resolution diagnostic charts to results/.
7. Serializes the best end-to-end Pipeline to models/best_house_price_model.joblib.
8. Validates the saved model by executing real inference on sample districts.

CLI Usage:
    python main.py                 # Full end-to-end workflow (Train + CV + Evaluate + Predict)
    python main.py --mode predict  # Run inference on sample properties
    python main.py --mode evaluate # Evaluate existing saved model & refresh charts
    python main.py --mode train    # Run full training and cross-validation
"""

import os
import sys
import time
import argparse
import joblib
import pandas as pd

from src.data_loader import load_housing_data, explore_dataset, split_features_target
from src.train import split_data, train_and_cross_validate_models, save_best_model
from src.evaluate import (
    generate_all_evaluation_artifacts, 
    calculate_metrics,
    plot_actual_vs_predicted,
    plot_residual_distribution,
    plot_residuals_vs_predicted,
    plot_feature_importance,
    plot_target_distribution,
    plot_correlation_heatmap
)
from src.predict import predict_price, format_prediction_output


def run_sample_predictions(model_path: str = "models/best_house_price_model.joblib"):
    """Runs sample inference to demonstrate the model."""
    sample_districts = pd.DataFrame([
        {
            "MedInc": 8.3252,
            "HouseAge": 41.0,
            "AveRooms": 6.984,
            "AveBedrms": 1.023,
            "Population": 322.0,
            "AveOccup": 2.555,
            "Latitude": 37.88,
            "Longitude": -122.23
        },
        {
            "MedInc": 3.6591,
            "HouseAge": 33.0,
            "AveRooms": 5.122,
            "AveBedrms": 1.018,
            "Population": 985.0,
            "AveOccup": 2.871,
            "Latitude": 34.05,
            "Longitude": -118.24
        },
        {
            "MedInc": 1.6875,
            "HouseAge": 19.0,
            "AveRooms": 4.120,
            "AveBedrms": 1.105,
            "Population": 2100.0,
            "AveOccup": 3.950,
            "Latitude": 36.73,
            "Longitude": -119.78
        }
    ])

    predictions = predict_price(sample_districts, model_path=model_path)
    format_prediction_output(predictions, sample_districts)


def run_evaluation_only(df: pd.DataFrame, model_path: str = "models/best_house_price_model.joblib"):
    """Quick evaluation of an already saved best model pipeline."""
    print("\n[Evaluation Mode] Loading saved model from:", model_path)
    model = joblib.load(model_path)

    X, y = split_features_target(df, target_col="MedHouseVal")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=42)

    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)

    print("\n" + "=" * 60)
    print("SAVED MODEL PERFORMANCE ON TEST SET (20%)")
    print("=" * 60)
    print(f"  > Test R²:   {metrics['r2']:.4f}")
    print(f"  > Test RMSE: {metrics['rmse']:.4f} ($100k scale)  --> ${metrics['rmse']*100000:,.2f}")
    print(f"  > Test MAE:  {metrics['mae']:.4f} ($100k scale)   --> ${metrics['mae']*100000:,.2f}")
    print("=" * 60)

    # Check for existing comparison CSV
    csv_path = "results/model_comparison.csv"
    if os.path.exists(csv_path):
        print("\n[Existing Model Comparison Table]")
        comp_df = pd.read_csv(csv_path)
        cols = ["Model", "Test R²", "Test RMSE", "Test MAE", "RMSE Reduction (%)"]
        available_cols = [c for c in cols if c in comp_df.columns]
        print(comp_df[available_cols].to_string(index=False))

    run_sample_predictions(model_path=model_path)


def main():
    parser = argparse.ArgumentParser(description="House Price Prediction ML Pipeline")
    parser.add_argument(
        "--mode", 
        type=str, 
        choices=["all", "train", "evaluate", "predict"], 
        default="all",
        help="Execution mode: 'all' (train, eval, predict), 'evaluate' (eval saved model), 'predict' (run inference)"
    )
    args = parser.parse_args()

    total_start_time = time.time()
    print("=" * 70, flush=True)
    print("  TASK 3: HOUSE PRICE PREDICTION - COMPLETE AI/ML REGRESSION PIPELINE", flush=True)
    print("=" * 70, flush=True)

    model_save_path = "models/best_house_price_model.joblib"

    # Fast Predict Mode
    if args.mode == "predict":
        print("\n[Mode: Predict] Executing inference on sample properties...", flush=True)
        run_sample_predictions(model_path=model_save_path)
        return

    # 1. Dataset Loading
    print("\n[Step 1/6] Loading California Housing Dataset...", flush=True)
    data_path = "data/raw/california_housing.csv"
    df = load_housing_data(data_path=data_path)
    print(f"  > Successfully loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns.", flush=True)

    # 2. Dataset Exploration
    print("\n[Step 2/6] Conducting Dataset Exploration...", flush=True)
    summary = explore_dataset(df, target_col="MedHouseVal")
    print(f"  > Total Missing Values: {summary['total_missing']}", flush=True)
    print(f"  > Duplicate Records:    {summary['duplicate_count']}", flush=True)
    print(f"  > Target Variable:      'MedHouseVal' (Median House Value in $100k)", flush=True)
    print(f"  > Target Mean / Std:    ${summary['target_summary']['mean']*100000:,.0f} / ${summary['target_summary']['std']*100000:,.0f}", flush=True)
    print(f"  > Target Min / Max:     ${summary['target_summary']['min']*100000:,.0f} / ${summary['target_summary']['max']*100000:,.0f}", flush=True)

    # Fast Evaluate Mode
    if args.mode == "evaluate":
        run_evaluation_only(df, model_path=model_save_path)
        return

    # 3. Features & Target Separation & Train/Test Split
    print("\n[Step 3/6] Splitting Features & Target (80% Train, 20% Test, random_state=42)...", flush=True)
    X, y = split_features_target(df, target_col="MedHouseVal")
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.20, random_state=42)
    print(f"  > Training Set: {X_train.shape[0]} samples (80%)", flush=True)
    print(f"  > Testing Set:  {X_test.shape[0]} samples (20%)", flush=True)
    print("  > Strict Data Leakage Prevention: Preprocessing pipelines fit solely on training data.", flush=True)

    # 4. Model Training, 5-Fold Cross-Validation & Hyperparameter Tuning
    print("\n[Step 4/6] Training & Tuning Models with 5-Fold Cross-Validation...", flush=True)
    model_results, best_model_name = train_and_cross_validate_models(X_train, y_train, random_state=42)

    # 5. Model Evaluation and Visualization Charts
    print("\n[Step 5/6] Evaluating on Test Set & Generating Evaluation Artifacts...", flush=True)
    comparison_df = generate_all_evaluation_artifacts(
        raw_df=df,
        models_dict=model_results,
        best_model_name=best_model_name,
        X_test=X_test,
        y_test=y_test,
        results_dir="results"
    )

    # Print clean comparison table to console
    print("\n" + "=" * 85, flush=True)
    print("                      MODEL PERFORMANCE COMPARISON TABLE", flush=True)
    print("=" * 85, flush=True)
    display_cols = ["Model", "CV R² (Mean)", "CV R² (Std)", "Test R²", "Test RMSE", "Test MAE"]
    if "RMSE Reduction (%)" in comparison_df.columns:
        display_cols.append("RMSE Reduction (%)")
    print(comparison_df[display_cols].to_string(index=False), flush=True)
    print("=" * 85, flush=True)

    # Save the Best Model Pipeline
    best_pipeline = model_results[best_model_name]["pipeline"]
    save_best_model(best_pipeline, model_path=model_save_path)

    # 6. Verification and Sample Inference
    print("\n[Step 6/6] Verifying Saved Model via Sample Predictions...", flush=True)
    run_sample_predictions(model_path=model_save_path)

    total_elapsed = time.time() - total_start_time
    print(f"\n>>> PIPELINE EXECUTION COMPLETE in {total_elapsed:.2f} seconds.", flush=True)
    print(">>> All models trained, verified, charts saved in results/, model saved in models/.", flush=True)


if __name__ == "__main__":
    main()
