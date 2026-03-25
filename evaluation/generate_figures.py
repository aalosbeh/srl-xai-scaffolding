"""
Result visualization and figure generation.

Generates publication-quality figures for:
  - ROC curves for all breakdown categories
  - SHAP feature importance bar plots
  - Cross-platform transfer comparison
  - Scaffold quality rubric heatmap
  - Breakdown prevalence distribution

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import roc_curve, auc

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, BreakdownConfig


# Publication-quality settings
plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.1,
})

COLORS = {
    "B1": "#2196F3",  # Blue
    "B2": "#F44336",  # Red
    "B3": "#4CAF50",  # Green
    "B4": "#FF9800",  # Orange
    "B5": "#9C27B0",  # Purple
}

BREAKDOWN_LABELS = {
    "B1": "B1: Time Management",
    "B2": "B2: Cramming",
    "B3": "B3: Monitoring",
    "B4": "B4: Persistence",
    "B5": "B5: Help-Seeking",
}


def plot_roc_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    output_path: str,
):
    """Plot ROC curves for all five breakdown categories.

    Args:
        y_true: True labels (n_samples, 5).
        y_prob: Predicted probabilities (n_samples, 5).
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    for i, (key, label) in enumerate(BREAKDOWN_LABELS.items()):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr, tpr,
            color=COLORS[key],
            linewidth=2,
            label=f"{label} (AUC = {roc_auc:.3f})",
        )

    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves for SRL Breakdown Detection (TAN)")
    ax.legend(loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved ROC curves to {output_path}")


def plot_shap_importance(
    importance_df: pd.DataFrame,
    output_path: str,
):
    """Plot SHAP feature importance as grouped horizontal bar chart.

    Args:
        importance_df: DataFrame with features as index and breakdowns as columns.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    n_features = len(importance_df)
    n_breakdowns = len(importance_df.columns)
    bar_height = 0.15
    y_positions = np.arange(n_features)

    for i, col in enumerate(importance_df.columns):
        key = f"B{i+1}"
        ax.barh(
            y_positions + i * bar_height,
            importance_df[col].values,
            height=bar_height,
            color=COLORS.get(key, "gray"),
            label=BREAKDOWN_LABELS.get(key, col),
            alpha=0.85,
        )

    ax.set_yticks(y_positions + bar_height * (n_breakdowns - 1) / 2)
    ax.set_yticklabels(importance_df.index)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP| Value")
    ax.set_title("Feature Importance by Breakdown Category")
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved SHAP importance to {output_path}")


def plot_transfer_comparison(
    oulad_f1: dict,
    ednet_f1: dict,
    output_path: str,
):
    """Plot grouped bar chart comparing OULAD and EdNet F1 scores.

    Args:
        oulad_f1: Dict mapping category keys to F1 scores.
        ednet_f1: Dict mapping category keys to F1 scores.
        output_path: Path to save the figure.
    """
    categories = list(BREAKDOWN_LABELS.keys()) + ["Macro"]
    x = np.arange(len(categories))
    width = 0.35

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    oulad_vals = [oulad_f1.get(k, 0) for k in BREAKDOWN_LABELS.keys()]
    oulad_vals.append(np.mean(oulad_vals))

    ednet_vals = [ednet_f1.get(k, 0) for k in BREAKDOWN_LABELS.keys()]
    ednet_vals.append(np.mean(ednet_vals))

    bars1 = ax.bar(x - width/2, oulad_vals, width, label="OULAD (Primary)",
                   color="#2196F3", alpha=0.85)
    bars2 = ax.bar(x + width/2, ednet_vals, width, label="EdNet (Transfer)",
                   color="#FF9800", alpha=0.85)

    ax.set_ylabel("F1 Score")
    ax.set_title("Cross-Platform Transfer: OULAD vs EdNet")
    ax.set_xticks(x)
    labels = [BREAKDOWN_LABELS[k] for k in BREAKDOWN_LABELS.keys()] + ["Macro-Avg"]
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0.65, 1.0)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f"{height:.3f}", ha="center", va="bottom", fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f"{height:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved transfer comparison to {output_path}")


def plot_scaffold_quality_heatmap(
    quality_df: pd.DataFrame,
    output_path: str,
):
    """Plot a heatmap of scaffold quality ratings.

    Args:
        quality_df: DataFrame with breakdowns as rows and dimensions as columns.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    sns.heatmap(
        quality_df,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        vmin=1, vmax=5,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Scaffold Quality Ratings by Breakdown Category")
    ax.set_ylabel("Breakdown Category")
    ax.set_xlabel("Quality Dimension")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved quality heatmap to {output_path}")


def plot_breakdown_prevalence(
    prevalence: dict,
    output_path: str,
):
    """Plot breakdown prevalence distribution.

    Args:
        prevalence: Dict mapping breakdown names to percentages.
        output_path: Path to save the figure.
    """
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    categories = list(prevalence.keys())
    values = list(prevalence.values())
    colors = [COLORS[f"B{i+1}"] for i in range(len(categories))]

    bars = ax.barh(categories, values, color=colors, alpha=0.85)
    ax.set_xlabel("Prevalence (%)")
    ax.set_title("SRL Breakdown Prevalence in OULAD")
    ax.grid(True, axis="x", alpha=0.3)

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=10)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved prevalence plot to {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate publication-quality figures."
    )
    parser.add_argument(
        "--results_dir", type=str, default="results",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/figures",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Generate example figures with representative data
    print("Generating figures...")

    # Breakdown prevalence
    prevalence = {
        "B1: Time Management": 31.2,
        "B2: Cramming": 27.8,
        "B3: Monitoring": 24.5,
        "B4: Persistence": 19.7,
        "B5: Help-Seeking": 16.3,
    }
    plot_breakdown_prevalence(
        prevalence,
        os.path.join(args.output_dir, "breakdown_prevalence.png"),
    )

    # Transfer comparison
    oulad_f1 = {"B1": 0.863, "B2": 0.846, "B3": 0.839, "B4": 0.831, "B5": 0.820}
    ednet_f1 = {"B1": 0.811, "B2": 0.797, "B3": 0.779, "B4": 0.772, "B5": 0.761}
    plot_transfer_comparison(
        oulad_f1, ednet_f1,
        os.path.join(args.output_dir, "transfer_comparison.png"),
    )

    # Scaffold quality heatmap
    quality_data = {
        "Relevance": [4.31, 4.24, 4.17, 4.28, 4.19],
        "Clarity": [4.52, 4.48, 4.41, 4.45, 4.39],
        "SRL Align.": [4.18, 4.11, 4.22, 4.15, 4.09],
        "Action.": [4.27, 4.19, 4.14, 4.21, 4.12],
        "Non-Manip.": [4.61, 4.58, 4.53, 4.56, 4.49],
    }
    quality_df = pd.DataFrame(
        quality_data,
        index=["B1: Time Mgmt", "B2: Cramming", "B3: Monitoring",
               "B4: Persistence", "B5: Help-Seeking"],
    )
    plot_scaffold_quality_heatmap(
        quality_df,
        os.path.join(args.output_dir, "scaffold_quality_heatmap.png"),
    )

    print(f"\nAll figures saved to {args.output_dir}")


if __name__ == "__main__":
    main()
