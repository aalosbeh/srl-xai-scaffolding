"""
Classification metrics computation for SRL breakdown detection.

Computes precision, recall, F1, AUC-ROC per breakdown category and
aggregate metrics (macro/micro F1, mean AUC).

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
import json
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from typing import Dict, List

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BreakdownConfig


BREAKDOWN_NAMES = BreakdownConfig().breakdown_labels
BREAKDOWN_SHORTS = ["B1", "B2", "B3", "B4", "B5"]


def compute_per_category_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
) -> Dict[str, Dict[str, float]]:
    """Compute precision, recall, F1, and AUC-ROC per breakdown category.

    Args:
        y_true: True binary labels (n_samples, n_classes).
        y_pred: Predicted binary labels (n_samples, n_classes).
        y_prob: Predicted probabilities (n_samples, n_classes), optional.

    Returns:
        Nested dict: {category_name: {metric_name: value}}.
    """
    metrics = {}
    n_classes = y_true.shape[1]

    for i in range(n_classes):
        cat_name = f"{BREAKDOWN_SHORTS[i]}: {BREAKDOWN_NAMES[i]}"
        cat_metrics = {
            "precision": float(precision_score(
                y_true[:, i], y_pred[:, i], zero_division=0
            )),
            "recall": float(recall_score(
                y_true[:, i], y_pred[:, i], zero_division=0
            )),
            "f1": float(f1_score(
                y_true[:, i], y_pred[:, i], zero_division=0
            )),
        }

        if y_prob is not None:
            try:
                cat_metrics["auc_roc"] = float(roc_auc_score(
                    y_true[:, i], y_prob[:, i]
                ))
            except ValueError:
                cat_metrics["auc_roc"] = 0.0

        # Confusion matrix
        cm = confusion_matrix(y_true[:, i], y_pred[:, i])
        cat_metrics["true_positives"] = int(cm[1, 1]) if cm.shape[0] > 1 else 0
        cat_metrics["false_positives"] = int(cm[0, 1]) if cm.shape[0] > 1 else 0
        cat_metrics["true_negatives"] = int(cm[0, 0])
        cat_metrics["false_negatives"] = int(cm[1, 0]) if cm.shape[0] > 1 else 0

        metrics[cat_name] = cat_metrics

    return metrics


def compute_aggregate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray = None,
) -> Dict[str, float]:
    """Compute aggregate multi-label classification metrics.

    Args:
        y_true: True binary labels (n_samples, n_classes).
        y_pred: Predicted binary labels (n_samples, n_classes).
        y_prob: Predicted probabilities (optional).

    Returns:
        Dict of aggregate metric values.
    """
    metrics = {
        "macro_f1": float(f1_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "micro_f1": float(f1_score(
            y_true, y_pred, average="micro", zero_division=0
        )),
        "macro_precision": float(precision_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
        "macro_recall": float(recall_score(
            y_true, y_pred, average="macro", zero_division=0
        )),
    }

    if y_prob is not None:
        try:
            metrics["mean_auc_roc"] = float(roc_auc_score(
                y_true, y_prob, average="macro"
            ))
        except ValueError:
            metrics["mean_auc_roc"] = 0.0

    return metrics


def format_results_table(
    per_category: Dict,
    aggregate: Dict,
) -> str:
    """Format results as a printable table.

    Args:
        per_category: Per-category metrics dict.
        aggregate: Aggregate metrics dict.

    Returns:
        Formatted string table.
    """
    lines = []
    header = f"{'Category':<40} {'Prec':>8} {'Rec':>8} {'F1':>8} {'AUC':>8}"
    lines.append(header)
    lines.append("-" * len(header))

    for cat_name, cat_metrics in per_category.items():
        line = (
            f"{cat_name:<40} "
            f"{cat_metrics['precision']:>8.3f} "
            f"{cat_metrics['recall']:>8.3f} "
            f"{cat_metrics['f1']:>8.3f} "
            f"{cat_metrics.get('auc_roc', 0):>8.3f}"
        )
        lines.append(line)

    lines.append("-" * len(header))
    lines.append(
        f"{'Macro-Average':<40} "
        f"{aggregate['macro_precision']:>8.3f} "
        f"{aggregate['macro_recall']:>8.3f} "
        f"{aggregate['macro_f1']:>8.3f} "
        f"{aggregate.get('mean_auc_roc', 0):>8.3f}"
    )
    lines.append(
        f"{'Micro-Average F1':<40} {'':<8} {'':<8} "
        f"{aggregate['micro_f1']:>8.3f}"
    )

    return "\n".join(lines)


def compare_models(
    results: Dict[str, Dict],
) -> pd.DataFrame:
    """Create a comparison table across multiple models.

    Args:
        results: Dict mapping model_name -> {metric_name: [fold_values]}.

    Returns:
        DataFrame with model comparison.
    """
    rows = []
    for model_name, metrics in results.items():
        row = {"Model": model_name.upper()}
        for metric_name, values in metrics.items():
            row[f"{metric_name}_mean"] = np.mean(values)
            row[f"{metric_name}_std"] = np.std(values)
        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compute detection metrics."
    )
    parser.add_argument("--predictions_dir", type=str, default="results")
    parser.add_argument("--output_dir", type=str, default="results/metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load CV results if available
    cv_path = os.path.join(args.predictions_dir, "cv_results.json")
    if os.path.exists(cv_path):
        with open(cv_path, "r") as f:
            cv_results = json.load(f)

        comparison = compare_models(cv_results)
        comparison.to_csv(
            os.path.join(args.output_dir, "model_comparison.csv"), index=False
        )
        print("Model Comparison:")
        print(comparison.to_string(index=False))

    print(f"\nMetrics saved to {args.output_dir}")


if __name__ == "__main__":
    main()
