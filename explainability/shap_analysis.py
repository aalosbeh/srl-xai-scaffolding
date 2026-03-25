"""
SHAP explainability analysis for SRL breakdown detection.

Generates per-student, per-breakdown SHAP attribution values using
DeepExplainer for the Temporal Attention Network and TreeExplainer
for tree-based baselines.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import shap
import json
from typing import Dict, List, Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, FeatureConfig
from models.temporal_attention import TemporalAttentionNetwork


FEATURE_NAMES = [
    "Content Page Clicks", "Forum Clicks", "Quiz Clicks",
    "Resource Clicks", "Glossary Clicks", "Subpage Clicks",
    "Homepage Clicks", "CV Daily Clicks", "Max Inactive Gap",
    "Prop. Active Days", "Days to Next Assessment",
    "Submitted Last Assessment", "Submission Timing Deviation",
    "Running Mean Score", "Running SD Scores"
]

BREAKDOWN_NAMES = [
    "B1: Poor Time Management",
    "B2: Assessment Cramming",
    "B3: Weak Metacognitive Monitoring",
    "B4: Low Persistence After Errors",
    "B5: Insufficient Help-Seeking"
]


def compute_shap_values_tan(
    model: TemporalAttentionNetwork,
    features: np.ndarray,
    background_size: int = 100,
    device: str = "cpu",
) -> np.ndarray:
    """Compute SHAP values for the Temporal Attention Network.

    Uses DeepExplainer with a background sample for efficiency.

    Args:
        model: Trained TAN model.
        features: Test features of shape (n_samples, seq_len, n_features).
        background_size: Number of background samples for DeepExplainer.
        device: Torch device.

    Returns:
        SHAP values of shape (n_samples, seq_len, n_features, n_classes).
    """
    model = model.to(device)
    model.eval()

    # Select background samples
    bg_indices = np.random.choice(
        len(features), size=min(background_size, len(features)), replace=False
    )
    background = torch.FloatTensor(features[bg_indices]).to(device)

    # Create a wrapper that returns logits only
    class ModelWrapper(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, x):
            logits, _ = self.model(x)
            return logits

    wrapper = ModelWrapper(model)

    # Initialize DeepExplainer
    explainer = shap.DeepExplainer(wrapper, background)

    # Compute SHAP values in batches
    batch_size = 32
    all_shap_values = []

    for start in range(0, len(features), batch_size):
        end = min(start + batch_size, len(features))
        batch = torch.FloatTensor(features[start:end]).to(device)
        shap_vals = explainer.shap_values(batch)
        # shap_vals is a list of arrays, one per output class
        # Each array has shape (batch, seq_len, n_features)
        stacked = np.stack(shap_vals, axis=-1)  # (batch, seq_len, n_features, n_classes)
        all_shap_values.append(stacked)

    return np.concatenate(all_shap_values, axis=0)


def aggregate_shap_temporal(
    shap_values: np.ndarray,
) -> np.ndarray:
    """Aggregate SHAP values across the temporal dimension.

    Args:
        shap_values: (n_samples, seq_len, n_features, n_classes).

    Returns:
        Temporally aggregated values of shape (n_samples, n_features, n_classes).
    """
    return np.mean(np.abs(shap_values), axis=1)


def aggregate_shap_features(
    shap_values: np.ndarray,
) -> np.ndarray:
    """Aggregate SHAP values across features.

    Args:
        shap_values: (n_samples, seq_len, n_features, n_classes).

    Returns:
        Feature-aggregated values of shape (n_samples, seq_len, n_classes).
    """
    return np.mean(np.abs(shap_values), axis=2)


def get_top_features_for_breakdown(
    shap_values: np.ndarray,
    breakdown_idx: int,
    top_k: int = 3,
) -> List[Dict]:
    """Get the top-k most important features for a specific breakdown.

    Args:
        shap_values: (n_samples, seq_len, n_features, n_classes).
        breakdown_idx: Index of the breakdown category (0-4).
        top_k: Number of top features to return.

    Returns:
        List of dicts with feature_name, mean_abs_shap, and peak_week.
    """
    # Mean absolute SHAP per feature for this breakdown
    mean_abs = np.mean(np.abs(shap_values[:, :, :, breakdown_idx]), axis=(0, 1))
    top_indices = np.argsort(mean_abs)[::-1][:top_k]

    results = []
    for idx in top_indices:
        # Find the week where this feature has peak importance
        temporal_importance = np.mean(
            np.abs(shap_values[:, :, idx, breakdown_idx]), axis=0
        )
        peak_week = int(np.argmax(temporal_importance))

        results.append({
            "feature_name": FEATURE_NAMES[idx],
            "feature_index": int(idx),
            "mean_abs_shap": float(mean_abs[idx]),
            "peak_week": peak_week,
        })

    return results


def generate_shap_context_for_student(
    shap_values: np.ndarray,
    student_idx: int,
    breakdown_idx: int,
    top_k: int = 3,
) -> str:
    """Generate a natural language context string from SHAP values.

    This context is injected into the scaffold generation prompt.

    Args:
        shap_values: (n_samples, seq_len, n_features, n_classes).
        student_idx: Index of the student.
        breakdown_idx: Index of the breakdown category.
        top_k: Number of top features to include.

    Returns:
        Context string describing the top contributing features.
    """
    student_shap = shap_values[student_idx, :, :, breakdown_idx]
    mean_abs = np.mean(np.abs(student_shap), axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:top_k]

    context_parts = []
    for idx in top_indices:
        feat_name = FEATURE_NAMES[idx]
        importance = mean_abs[idx]
        temporal = np.abs(student_shap[:, idx])
        peak_week = int(np.argmax(temporal))

        context_parts.append(
            f"{feat_name} (importance: {importance:.3f}, "
            f"strongest signal in week {peak_week + 1})"
        )

    context = (
        f"The top contributing behavioral indicators for this "
        f"{BREAKDOWN_NAMES[breakdown_idx]} detection are: "
        + "; ".join(context_parts) + "."
    )
    return context


def compute_global_feature_importance(
    shap_values: np.ndarray,
) -> pd.DataFrame:
    """Compute global feature importance across all breakdowns.

    Args:
        shap_values: (n_samples, seq_len, n_features, n_classes).

    Returns:
        DataFrame with mean absolute SHAP per feature per breakdown.
    """
    n_features = shap_values.shape[2]
    n_classes = shap_values.shape[3]

    importance_data = {}
    for b in range(n_classes):
        col_name = BREAKDOWN_NAMES[b]
        importance_data[col_name] = [
            float(np.mean(np.abs(shap_values[:, :, f, b])))
            for f in range(n_features)
        ]

    df = pd.DataFrame(importance_data, index=FEATURE_NAMES)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate SHAP explanations for SRL breakdown detection."
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default="data/labeled")
    parser.add_argument("--output_dir", type=str, default="results/shap")
    parser.add_argument("--background_size", type=int, default=100)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = get_config()

    # Load data
    features = np.load(os.path.join(args.data_dir, "features.npy"))
    labels = np.load(os.path.join(args.data_dir, "labels.npy"))
    metadata = pd.read_csv(os.path.join(args.data_dir, "metadata.csv"))

    # Filter to test set
    test_mask = metadata["split"] == "test"
    test_features = features[test_mask.values]
    test_labels = labels[test_mask.values]

    print(f"Test set: {test_features.shape[0]} students")

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    model.load_state_dict(torch.load(args.model_path, map_location=device))

    # Compute SHAP values
    print("Computing SHAP values...")
    shap_values = compute_shap_values_tan(
        model, test_features, args.background_size, device
    )
    print(f"SHAP values shape: {shap_values.shape}")

    # Save SHAP values
    np.save(os.path.join(args.output_dir, "shap_values.npy"), shap_values)

    # Compute and save global feature importance
    importance_df = compute_global_feature_importance(shap_values)
    importance_df.to_csv(os.path.join(args.output_dir, "feature_importance.csv"))
    print("\nGlobal Feature Importance:")
    print(importance_df.to_string())

    # Compute top features per breakdown
    top_features = {}
    for b in range(5):
        top = get_top_features_for_breakdown(shap_values, b, top_k=3)
        top_features[BREAKDOWN_NAMES[b]] = top
        print(f"\n{BREAKDOWN_NAMES[b]}:")
        for feat in top:
            print(f"  {feat['feature_name']}: {feat['mean_abs_shap']:.4f} "
                  f"(peak week {feat['peak_week'] + 1})")

    with open(os.path.join(args.output_dir, "top_features.json"), "w") as f:
        json.dump(top_features, f, indent=2)

    # Generate context strings for scaffold generation
    contexts = []
    for i in range(len(test_features)):
        student_contexts = {}
        for b in range(5):
            if test_labels[i, b] > 0:
                ctx = generate_shap_context_for_student(shap_values, i, b)
                student_contexts[BREAKDOWN_NAMES[b]] = ctx
        contexts.append(student_contexts)

    with open(os.path.join(args.output_dir, "student_contexts.json"), "w") as f:
        json.dump(contexts, f, indent=2)

    print(f"\nSHAP analysis saved to {args.output_dir}")


if __name__ == "__main__":
    main()
