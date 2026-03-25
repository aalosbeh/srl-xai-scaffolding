"""
Cross-platform transfer evaluation from OULAD to EdNet.

Applies the trained Temporal Attention Network to EdNet-derived features
without retraining (zero-shot transfer) and computes detection metrics.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import json
from typing import Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config
from models.temporal_attention import TemporalAttentionNetwork
from labeling.breakdown_labeler import label_all_breakdowns
from evaluation.detection_metrics import (
    compute_per_category_metrics,
    compute_aggregate_metrics,
    format_results_table,
)


def load_trained_model(
    model_path: str,
    config=None,
    device: str = "cpu",
) -> TemporalAttentionNetwork:
    """Load a trained TAN model from disk.

    Args:
        model_path: Path to the saved model state dict.
        config: Pipeline configuration.
        device: Torch device.

    Returns:
        Loaded TemporalAttentionNetwork.
    """
    if config is None:
        config = get_config()

    model = TemporalAttentionNetwork(
        n_features=config.features.n_features_per_window,
        tcn_channels=config.model.tcn_channels,
        tcn_kernel_sizes=config.model.tcn_kernel_sizes,
        tcn_dilations=config.model.tcn_dilations,
        attention_heads=config.model.attention_heads,
        attention_dim=config.model.attention_dim,
        fc_hidden_dim=config.model.fc_hidden_dim,
        dropout=config.model.dropout_rate,
        n_classes=config.model.n_output_classes,
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model


def evaluate_transfer(
    model: TemporalAttentionNetwork,
    ednet_features: np.ndarray,
    device: str = "cpu",
    threshold: float = 0.5,
) -> Dict:
    """Evaluate transfer performance on EdNet data.

    Args:
        model: Trained TAN model (from OULAD).
        ednet_features: EdNet feature array (n_samples, seq_len, n_features).
        device: Torch device.
        threshold: Classification threshold.

    Returns:
        Dictionary of transfer evaluation metrics.
    """
    model = model.to(device)
    model.eval()

    # Generate EdNet breakdown labels using adapted rules
    ednet_labels = label_all_breakdowns(ednet_features)

    # Get model predictions
    with torch.no_grad():
        features_tensor = torch.FloatTensor(ednet_features).to(device)

        # Process in batches
        batch_size = 256
        all_probs = []
        for start in range(0, len(features_tensor), batch_size):
            end = min(start + batch_size, len(features_tensor))
            batch = features_tensor[start:end]
            probs = model.predict_proba(batch)
            all_probs.append(probs.cpu().numpy())

        all_probs = np.concatenate(all_probs, axis=0)
        all_preds = (all_probs >= threshold).astype(np.float32)

    # Compute metrics
    per_category = compute_per_category_metrics(
        ednet_labels, all_preds, all_probs
    )
    aggregate = compute_aggregate_metrics(
        ednet_labels, all_preds, all_probs
    )

    return {
        "per_category": per_category,
        "aggregate": aggregate,
        "n_samples": len(ednet_features),
    }


def compare_oulad_ednet(
    oulad_metrics: Dict,
    ednet_metrics: Dict,
) -> pd.DataFrame:
    """Create a side-by-side comparison of OULAD and EdNet results.

    Args:
        oulad_metrics: Primary OULAD evaluation results.
        ednet_metrics: EdNet transfer evaluation results.

    Returns:
        Comparison DataFrame.
    """
    rows = []
    categories = ["B1", "B2", "B3", "B4", "B5"]
    cat_names = [
        "Poor Time Management", "Assessment Cramming",
        "Weak Metacognitive Monitoring", "Low Persistence After Errors",
        "Insufficient Help-Seeking"
    ]

    for cat_short, cat_name in zip(categories, cat_names):
        oulad_key = f"{cat_short}: {cat_name}"
        ednet_key = f"{cat_short}: {cat_name}"

        oulad_cat = oulad_metrics.get("per_category", {}).get(oulad_key, {})
        ednet_cat = ednet_metrics.get("per_category", {}).get(ednet_key, {})

        row = {
            "Category": f"{cat_short}: {cat_name}",
            "OULAD_Precision": oulad_cat.get("precision", 0),
            "OULAD_Recall": oulad_cat.get("recall", 0),
            "OULAD_F1": oulad_cat.get("f1", 0),
            "EdNet_Precision": ednet_cat.get("precision", 0),
            "EdNet_Recall": ednet_cat.get("recall", 0),
            "EdNet_F1": ednet_cat.get("f1", 0),
            "Delta_F1": ednet_cat.get("f1", 0) - oulad_cat.get("f1", 0),
        }
        rows.append(row)

    # Add macro average
    oulad_agg = oulad_metrics.get("aggregate", {})
    ednet_agg = ednet_metrics.get("aggregate", {})
    rows.append({
        "Category": "Macro-Average",
        "OULAD_Precision": oulad_agg.get("macro_precision", 0),
        "OULAD_Recall": oulad_agg.get("macro_recall", 0),
        "OULAD_F1": oulad_agg.get("macro_f1", 0),
        "EdNet_Precision": ednet_agg.get("macro_precision", 0),
        "EdNet_Recall": ednet_agg.get("macro_recall", 0),
        "EdNet_F1": ednet_agg.get("macro_f1", 0),
        "Delta_F1": (
            ednet_agg.get("macro_f1", 0) - oulad_agg.get("macro_f1", 0)
        ),
    })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate cross-platform transfer from OULAD to EdNet."
    )
    parser.add_argument(
        "--model_path", type=str, required=True,
        help="Path to trained TAN model."
    )
    parser.add_argument(
        "--ednet_features_path", type=str,
        default="data/processed/ednet/features.npy",
    )
    parser.add_argument(
        "--oulad_results_path", type=str, default=None,
        help="Path to OULAD evaluation results for comparison."
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/transfer",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = get_config()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load model
    print("Loading trained model...")
    model = load_trained_model(args.model_path, config, device)

    # Load EdNet features
    print("Loading EdNet features...")
    ednet_features = np.load(args.ednet_features_path)
    print(f"EdNet features shape: {ednet_features.shape}")

    # Evaluate transfer
    print("Evaluating transfer performance...")
    ednet_results = evaluate_transfer(model, ednet_features, device)

    # Save results
    results_path = os.path.join(args.output_dir, "transfer_results.json")
    with open(results_path, "w") as f:
        json.dump(ednet_results, f, indent=2, default=str)

    # Print results
    print("\nEdNet Transfer Results:")
    table = format_results_table(
        ednet_results["per_category"],
        ednet_results["aggregate"],
    )
    print(table)

    # Compare with OULAD if available
    if args.oulad_results_path and os.path.exists(args.oulad_results_path):
        with open(args.oulad_results_path, "r") as f:
            oulad_results = json.load(f)

        comparison = compare_oulad_ednet(oulad_results, ednet_results)
        comparison.to_csv(
            os.path.join(args.output_dir, "oulad_ednet_comparison.csv"),
            index=False,
        )
        print("\nOULAD vs EdNet Comparison:")
        print(comparison.to_string(index=False))

    print(f"\nTransfer results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
