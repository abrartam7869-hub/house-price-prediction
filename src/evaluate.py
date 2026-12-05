"""
Model Evaluation and Visualization Module.

Computes comprehensive regression metrics (MAE, RMSE, R², 5-Fold CV metrics),
generates comparison summaries against baseline, and exports all required
high-resolution visual evaluation charts into the results/ directory:
1. actual_vs_predicted.png
2. residual_distribution.png
3. residuals_vs_predicted.png
4. model_performance.png
5. r2_comparison.png
6. feature_importance.png
7. correlation_heatmap.png
8. target_distribution.png
"""

import os
os.environ["MPLCONFIGDIR"] = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results", ".mplconfig"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
from typing import Dict, Any, List, Tuple
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless plotting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Styling configurations for professional publication-quality figures
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 16,
    "figure.dpi": 300
})


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes regression metrics: MAE, RMSE, and R².
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def evaluate_all_models(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series
) -> pd.DataFrame:
    """
    Evaluates every trained pipeline on the untouched test set and compiles
    a structured comparison DataFrame.
    """
    rows = []
    baseline_metrics = None

    for model_name, data in models_dict.items():
        pipeline = data["pipeline"]
        y_pred = pipeline.predict(X_test)
        metrics = calculate_metrics(y_test, y_pred)
        data["test_predictions"] = y_pred
        data["test_metrics"] = metrics

        row = {
            "Model": model_name,
            "CV R² (Mean)": data["cv_r2_mean"],
            "CV R² (Std)": data["cv_r2_std"],
            "CV RMSE": data["cv_rmse_mean"],
            "CV MAE": data["cv_mae_mean"],
            "Test R²": metrics["r2"],
            "Test RMSE": metrics["rmse"],
            "Test MAE": metrics["mae"],
            "Training Time (s)": data["training_time"],
            "Best Parameters": str(data["best_params"])
        }
        rows.append(row)
        
        if "Baseline" in model_name:
            baseline_metrics = metrics

    comparison_df = pd.DataFrame(rows)

    # Compute improvement percentages relative to baseline
    if baseline_metrics and baseline_metrics["rmse"] > 0:
        base_rmse = baseline_metrics["rmse"]
        base_mae = baseline_metrics["mae"]
        comparison_df["RMSE Reduction (%)"] = comparison_df["Test RMSE"].apply(
            lambda x: ((base_rmse - x) / base_rmse) * 100
        )
        comparison_df["MAE Reduction (%)"] = comparison_df["Test MAE"].apply(
            lambda x: ((base_mae - x) / base_mae) * 100
        )

    return comparison_df


def get_transformed_feature_names(fitted_pipeline) -> List[str]:
    """
    Extracts the human-readable transformed feature names from the fitted Pipeline.
    """
    try:
        preprocessor = fitted_pipeline.named_steps["preprocessor"]
        names = preprocessor.get_feature_names_out()
        clean_names = [
            n.replace("num__", "").replace("cat__", "") for n in names
        ]
        return clean_names
    except Exception:
        # Fallback to feature list
        return [
            "MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population",
            "AveOccup", "Latitude", "Longitude", "bedrooms_ratio",
            "people_per_room", "income_per_room", "region_Bay_Area",
            "region_Central_Coast", "region_Coastal_SoCal",
            "region_Inland_North", "region_Inland_South"
        ]


# =====================================================================
# CHART GENERATION FUNCTIONS
# =====================================================================

def plot_target_distribution(
    df: pd.DataFrame, 
    target_col: str = "MedHouseVal", 
    output_path: str = "results/target_distribution.png"
):
    """
    1. Visualizes target variable distribution (in $100,000s and equivalent USD).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 6))

    sns.histplot(df[target_col], kde=True, color="#1f77b4", bins=50, ax=ax, edgecolor="black", alpha=0.6)
    
    mean_val = df[target_col].mean()
    median_val = df[target_col].median()
    
    ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=2, label=f"Mean: ${mean_val*100000:,.0f} ({mean_val:.2f})")
    ax.axvline(median_val, color="#2ca02c", linestyle="-.", linewidth=2, label=f"Median: ${median_val*100000:,.0f} ({median_val:.2f})")
    
    # Cap indicator at $500,000
    ax.axvline(5.0, color="#ff7f0e", linestyle=":", linewidth=1.5, label="Dataset Upper Cap: $500,000 (5.0)")

    ax.set_title("California Housing Target Distribution (Median House Value)", pad=15)
    ax.set_xlabel("Median House Value ($100,000s)")
    ax.set_ylabel("Block Group Frequency")
    ax.legend(frameon=True, facecolor="white", loc="upper right")
    
    # Secondary x-axis label for real USD
    sec_ax = ax.secondary_xaxis("top", functions=(lambda x: x * 100, lambda x: x / 100))
    sec_ax.set_xlabel("Equivalent Price ($1,000 USD)")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_correlation_heatmap(
    df: pd.DataFrame, 
    output_path: str = "results/correlation_heatmap.png"
):
    """
    2. Heatmap displaying Pearson correlation matrix for original features + target.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))

    corr_matrix = df.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr_matrix, 
        mask=mask, 
        cmap=cmap, 
        vmax=1.0, 
        vmin=-1.0, 
        center=0,
        annot=True, 
        fmt=".2f", 
        square=True, 
        linewidths=0.75, 
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        ax=ax
    )
    
    ax.set_title("Feature & Target Pearson Correlation Matrix", pad=15)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_actual_vs_predicted(
    y_test: pd.Series, 
    y_pred: np.ndarray, 
    model_name: str, 
    output_path: str = "results/actual_vs_predicted.png"
):
    """
    3. Scatter plot of Actual vs Predicted House Prices with ideal line y=x.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_test, y_pred, alpha=0.25, color="#1f77b4", edgecolors="none", s=25, label="Test Predictions")
    
    # Perfect fit line
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    ax.plot([min_val, max_val], [min_val, max_val], color="#d62728", linestyle="--", linewidth=2, label="Ideal (y = x)")

    metrics = calculate_metrics(y_test, y_pred)
    text_str = (
        f"Model: {model_name}\n"
        f"R² Score: {metrics['r2']:.4f}\n"
        f"RMSE: {metrics['rmse']:.4f} ($100k)\n"
        f"MAE:  {metrics['mae']:.4f} ($100k)"
    )
    props = dict(boxstyle="round,pad=0.6", facecolor="white", alpha=0.9, edgecolor="#cccccc")
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=11, verticalalignment="top", bbox=props)

    ax.set_title(f"Actual vs Predicted House Values\n({model_name})", pad=15)
    ax.set_xlabel("Actual Median House Value ($100,000s)")
    ax.set_ylabel("Predicted Median House Value ($100,000s)")
    ax.set_xlim([0, 5.5])
    ax.set_ylim([0, 5.5])
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_residual_distribution(
    y_test: pd.Series, 
    y_pred: np.ndarray, 
    model_name: str, 
    output_path: str = "results/residual_distribution.png"
):
    """
    4. Distribution of regression residuals (errors = y_true - y_pred).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    residuals = y_test - y_pred
    mean_res = float(residuals.mean())
    std_res = float(residuals.std())

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.histplot(residuals, kde=True, color="#2ca02c", bins=60, ax=ax, edgecolor="black", alpha=0.55)
    
    ax.axvline(0, color="#d62728", linestyle="--", linewidth=2, label="Zero Error Reference")
    ax.axvline(mean_res, color="#1f77b4", linestyle=":", linewidth=2, label=f"Mean Error: {mean_res:+.4f}")

    text_str = f"Residual Mean: {mean_res:+.4f}\nResidual Std: {std_res:.4f}"
    props = dict(boxstyle="round,pad=0.5", facecolor="white", alpha=0.9, edgecolor="#cccccc")
    ax.text(0.05, 0.95, text_str, transform=ax.transAxes, fontsize=11, verticalalignment="top", bbox=props)

    ax.set_title(f"Residuals Distribution (Errors: Actual - Predicted)\nModel: {model_name}", pad=15)
    ax.set_xlabel("Residual ($100,000s)")
    ax.set_ylabel("Frequency")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_residuals_vs_predicted(
    y_test: pd.Series, 
    y_pred: np.ndarray, 
    model_name: str, 
    output_path: str = "results/residuals_vs_predicted.png"
):
    """
    5. Residuals vs Predicted Values plot for homoscedasticity diagnosis.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    residuals = y_test - y_pred

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(y_pred, residuals, alpha=0.25, color="#9467bd", edgecolors="none", s=25)
    ax.axhline(0, color="#d62728", linestyle="--", linewidth=2, label="Zero Residual Line")

    ax.set_title(f"Residuals vs Predicted Values\nModel: {model_name}", pad=15)
    ax.set_xlabel("Predicted Median House Value ($100,000s)")
    ax.set_ylabel("Residual (Actual - Predicted) ($100,000s)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_model_performance(
    comparison_df: pd.DataFrame, 
    output_path: str = "results/model_performance.png"
):
    """
    6. Grouped bar chart comparing RMSE and MAE across all models.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(comparison_df))
    width = 0.35

    rects1 = ax.bar(x - width/2, comparison_df["Test RMSE"], width, label="Test RMSE ($100k)", color="#1f77b4", edgecolor="black")
    rects2 = ax.bar(x + width/2, comparison_df["Test MAE"], width, label="Test MAE ($100k)", color="#ff7f0e", edgecolor="black")

    ax.set_title("Regression Error Metrics Comparison (Lower is Better)", pad=15)
    ax.set_ylabel("Error ($100,000s)")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["Model"], rotation=15, ha="right")
    ax.legend(frameon=True, facecolor="white")

    # Add numeric labels on bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_r2_comparison(
    comparison_df: pd.DataFrame, 
    output_path: str = "results/r2_comparison.png"
):
    """
    7. Bar chart of Test R² scores alongside 5-Fold Cross-Validation R² with error bars.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 6))

    x = np.arange(len(comparison_df))
    width = 0.35

    rects1 = ax.bar(
        x - width/2, 
        comparison_df["CV R² (Mean)"], 
        width, 
        yerr=comparison_df["CV R² (Std)"], 
        capsize=5, 
        label="5-Fold CV R² (Mean ± Std)", 
        color="#2ca02c", 
        edgecolor="black"
    )
    rects2 = ax.bar(
        x + width/2, 
        comparison_df["Test R²"], 
        width, 
        label="Test Set R²", 
        color="#17becf", 
        edgecolor="black"
    )

    ax.set_title("Model Coefficient of Determination (R² Score - Higher is Better)", pad=15)
    ax.set_ylabel("R² Score")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison_df["Model"], rotation=15, ha="right")
    ax.set_ylim([-0.05, 1.0])
    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.legend(frameon=True, facecolor="white", loc="upper left")

    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, max(h, 0)),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f"{h:.3f}", xy=(rect.get_x() + rect.get_width()/2, max(h, 0)),
                    xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def plot_feature_importance(
    best_pipeline, 
    model_name: str, 
    output_path: str = "results/feature_importance.png"
):
    """
    8. Horizontal bar chart displaying feature importance (Gini importances for trees
       or standardized coefficients for linear models).
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    regressor = best_pipeline.named_steps["regressor"]
    feature_names = get_transformed_feature_names(best_pipeline)

    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
        method_title = "Tree-based Feature Importances (MDI / Gini Importance)"
        xlabel = "Relative Importance"
    elif hasattr(regressor, "coef_"):
        importances = np.abs(regressor.coef_)
        method_title = "Standardized Regression Coefficients (|Beta|)"
        xlabel = "Absolute Coefficient Magnitude"
    else:
        print("  [Warning] Regressor does not have feature_importances_ or coef_.")
        return

    # Match lengths safely
    min_len = min(len(feature_names), len(importances))
    feature_names = feature_names[:min_len]
    importances = importances[:min_len]

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    }).sort_values(by="Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(importance_df["Feature"], importance_df["Importance"], color="#3b528b", edgecolor="black")

    ax.set_title(f"Feature Importance Analysis\nModel: {model_name}\nMethod: {method_title}", pad=15)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Transformed Feature")

    # Annotate values
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f" {w:.4f}", xy=(w, bar.get_y() + bar.get_height()/2),
                    va="center", ha="left", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"  [Chart Generated] {output_path}")


def generate_all_evaluation_artifacts(
    raw_df: pd.DataFrame,
    models_dict: Dict[str, Any],
    best_model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    results_dir: str = "results"
) -> pd.DataFrame:
    """
    Orchestrates test set evaluation, generates comparison table CSV, and produces
    all 8 required visual charts.
    """
    os.makedirs(results_dir, exist_ok=True)

    print("\n" + "=" * 60)
    print("EVALUATING MODELS ON UNTOUCHED TEST SET (20%)")
    print("=" * 60)

    comparison_df = evaluate_all_models(models_dict, X_test, y_test)
    csv_path = os.path.join(results_dir, "model_comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"\n[Saved Table] Model comparison saved to: {csv_path}")

    # Best model predictions and pipeline
    best_pipeline = models_dict[best_model_name]["pipeline"]
    y_pred_best = models_dict[best_model_name]["test_predictions"]

    print("\n" + "=" * 60)
    print("GENERATING EVALUATION CHARTS")
    print("=" * 60)

    plot_target_distribution(raw_df, target_col="MedHouseVal", output_path=os.path.join(results_dir, "target_distribution.png"))
    plot_correlation_heatmap(raw_df, output_path=os.path.join(results_dir, "correlation_heatmap.png"))
    plot_actual_vs_predicted(y_test, y_pred_best, best_model_name, output_path=os.path.join(results_dir, "actual_vs_predicted.png"))
    plot_residual_distribution(y_test, y_pred_best, best_model_name, output_path=os.path.join(results_dir, "residual_distribution.png"))
    plot_residuals_vs_predicted(y_test, y_pred_best, best_model_name, output_path=os.path.join(results_dir, "residuals_vs_predicted.png"))
    plot_model_performance(comparison_df, output_path=os.path.join(results_dir, "model_performance.png"))
    plot_r2_comparison(comparison_df, output_path=os.path.join(results_dir, "r2_comparison.png"))
    plot_feature_importance(best_pipeline, best_model_name, output_path=os.path.join(results_dir, "feature_importance.png"))

    print("\n" + "=" * 60)
    print("ALL 8 CHARTS SUCCESSFULLY GENERATED & SAVED IN results/")
    print("=" * 60)

    return comparison_df
