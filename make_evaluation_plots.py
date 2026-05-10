"""
Generate model comparison plots from evaluation results.

Reads evaluation/model_evaluation_results.csv and creates a grouped
bar chart comparing RF, XGBoost, and LSTM on MAE, RMSE, and R².

Usage:
    python make_evaluation_plots.py
"""

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "evaluation")
RESULTS_PATH = os.path.join(EVAL_DIR, "model_evaluation_results.csv")
OUTPUT_PATH = os.path.join(EVAL_DIR, "model_comparison.png")


def main() -> None:
    if not os.path.exists(RESULTS_PATH):
        print(f"ERROR: {RESULTS_PATH} not found.")
        print("Run model training first: python -m property_advisor.modules.price_predictor")
        sys.exit(1)

    df = pd.read_csv(RESULTS_PATH)
    print(f"Loaded {len(df)} model results from {RESULTS_PATH}")
    print(df.to_string(index=False))

    models = df["model"].tolist()
    n = len(models)
    x = np.arange(n)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Model Comparison — Property Price Prediction", fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]

    # MAE
    ax = axes[0]
    bars = ax.bar(x, df["MAE"], color=colors[:n], width=0.6)
    ax.set_title("Mean Absolute Error (MAE)", fontsize=11)
    ax.set_ylabel("MAE ($)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    for bar, val in zip(bars, df["MAE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"${val:,.0f}", ha="center", va="bottom", fontsize=9)

    # RMSE
    ax = axes[1]
    bars = ax.bar(x, df["RMSE"], color=colors[:n], width=0.6)
    ax.set_title("Root Mean Squared Error (RMSE)", fontsize=11)
    ax.set_ylabel("RMSE ($)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    for bar, val in zip(bars, df["RMSE"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"${val:,.0f}", ha="center", va="bottom", fontsize=9)

    # R²
    ax = axes[2]
    bars = ax.bar(x, df["R2"], color=colors[:n], width=0.6)
    ax.set_title("R² Score", fontsize=11)
    ax.set_ylabel("R²")
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    for bar, val in zip(bars, df["R2"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    os.makedirs(EVAL_DIR, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
    print(f"\nChart saved to {OUTPUT_PATH}")
    plt.close()


if __name__ == "__main__":
    main()
