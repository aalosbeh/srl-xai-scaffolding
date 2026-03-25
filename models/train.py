"""
Training and cross-validation for SRL breakdown detection models.

Supports training the Temporal Attention Network and all baselines
with 5-fold cross-validation, early stopping, and class-imbalanced
loss weighting.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from tqdm import tqdm
from typing import Dict, List, Tuple
import json
import copy

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import get_config, ModelConfig, BaselineConfig
from models.temporal_attention import TemporalAttentionNetwork
from models.baselines import (
    LogisticRegressionBaseline,
    RandomForestBaseline,
    XGBoostBaseline,
    LSTMBaseline,
)


def compute_class_weights(labels: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights for multi-label classification.

    Args:
        labels: Binary label array of shape (n_samples, n_classes).

    Returns:
        Weight tensor of shape (n_classes,).
    """
    n_samples = labels.shape[0]
    pos_counts = labels.sum(axis=0)
    neg_counts = n_samples - pos_counts
    weights = neg_counts / (pos_counts + 1e-8)
    return torch.FloatTensor(weights)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> float:
    """Train for one epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for batch in dataloader:
        features, labels = batch[0].to(device), batch[1].to(device)
        optimizer.zero_grad()

        if isinstance(model, TemporalAttentionNetwork):
            logits, _ = model(features)
        else:
            logits = model(features)

        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Evaluate model and return classification metrics.

    Returns:
        Dictionary with per-class and aggregate metrics.
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for batch in dataloader:
            features, labels = batch[0].to(device), batch[1].to(device)

            if isinstance(model, TemporalAttentionNetwork):
                logits, _ = model(features)
            else:
                logits = model(features)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_probs = np.concatenate(all_probs, axis=0)

    metrics = {}
    breakdown_names = ["B1", "B2", "B3", "B4", "B5"]

    for i, name in enumerate(breakdown_names):
        metrics[f"{name}_precision"] = precision_score(
            all_labels[:, i], all_preds[:, i], zero_division=0
        )
        metrics[f"{name}_recall"] = recall_score(
            all_labels[:, i], all_preds[:, i], zero_division=0
        )
        metrics[f"{name}_f1"] = f1_score(
            all_labels[:, i], all_preds[:, i], zero_division=0
        )
        try:
            metrics[f"{name}_auc"] = roc_auc_score(
                all_labels[:, i], all_probs[:, i]
            )
        except ValueError:
            metrics[f"{name}_auc"] = 0.0

    # Aggregate metrics
    metrics["macro_f1"] = f1_score(
        all_labels, all_preds, average="macro", zero_division=0
    )
    metrics["micro_f1"] = f1_score(
        all_labels, all_preds, average="micro", zero_division=0
    )
    try:
        metrics["mean_auc"] = roc_auc_score(
            all_labels, all_probs, average="macro"
        )
    except ValueError:
        metrics["mean_auc"] = 0.0

    return metrics


def train_neural_model(
    model: nn.Module,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    config: ModelConfig,
) -> Tuple[nn.Module, Dict]:
    """Train a neural network model with early stopping.

    Args:
        model: The neural network (TAN or LSTM).
        train_features: (n_train, seq_len, n_features).
        train_labels: (n_train, n_classes).
        val_features: (n_val, seq_len, n_features).
        val_labels: (n_val, n_classes).
        config: Model configuration.

    Returns:
        Tuple of (best_model, best_metrics).
    """
    device = config.device if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    # Compute class weights
    class_weights = compute_class_weights(train_labels).to(device)

    # Create loss function with class weights
    criterion = nn.BCEWithLogitsLoss(pos_weight=class_weights)

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    # Create dataloaders
    train_dataset = TensorDataset(
        torch.FloatTensor(train_features),
        torch.FloatTensor(train_labels),
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(val_features),
        torch.FloatTensor(val_labels),
    )
    train_loader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False
    )

    # Training loop with early stopping
    best_val_f1 = 0.0
    best_model_state = None
    patience_counter = 0

    for epoch in range(config.max_epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, device)

        val_f1 = val_metrics["macro_f1"]

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0:
            print(
                f"  Epoch {epoch + 1}/{config.max_epochs}: "
                f"train_loss={train_loss:.4f}, val_macro_f1={val_f1:.4f}, "
                f"best={best_val_f1:.4f}"
            )

        if patience_counter >= config.early_stopping_patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    # Load best model
    model.load_state_dict(best_model_state)
    final_metrics = evaluate(model, val_loader, device)

    return model, final_metrics


def cross_validate(
    features: np.ndarray,
    labels: np.ndarray,
    model_name: str,
    config=None,
    n_folds: int = 5,
) -> Dict[str, List[float]]:
    """Run k-fold cross-validation for a given model.

    Args:
        features: (n_samples, seq_len, n_features).
        labels: (n_samples, n_classes).
        model_name: One of 'tan', 'lstm', 'lr', 'rf', 'xgb'.
        config: Pipeline configuration.
        n_folds: Number of CV folds.

    Returns:
        Dictionary mapping metric names to lists of per-fold values.
    """
    if config is None:
        config = get_config()

    # Create stratification label (use the first breakdown for stratification)
    strat_labels = labels[:, 0].astype(int)

    kf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_results = {}

    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(features, strat_labels)):
        print(f"\n--- Fold {fold_idx + 1}/{n_folds} ---")

        train_X = features[train_idx]
        train_y = labels[train_idx]
        val_X = features[val_idx]
        val_y = labels[val_idx]

        if model_name in ("lr", "rf", "xgb"):
            # Sklearn baselines
            if model_name == "lr":
                model = LogisticRegressionBaseline(config.baselines)
            elif model_name == "rf":
                model = RandomForestBaseline(config.baselines)
            else:
                model = XGBoostBaseline(config.baselines)

            model.fit(train_X, train_y)
            preds = model.predict(val_X)
            probs = model.predict_proba(val_X)

            # Compute metrics
            metrics = {}
            for i, name in enumerate(["B1", "B2", "B3", "B4", "B5"]):
                metrics[f"{name}_f1"] = f1_score(val_y[:, i], preds[:, i], zero_division=0)
                metrics[f"{name}_precision"] = precision_score(val_y[:, i], preds[:, i], zero_division=0)
                metrics[f"{name}_recall"] = recall_score(val_y[:, i], preds[:, i], zero_division=0)
            metrics["macro_f1"] = f1_score(val_y, preds, average="macro", zero_division=0)
            metrics["micro_f1"] = f1_score(val_y, preds, average="micro", zero_division=0)

        elif model_name == "lstm":
            model = LSTMBaseline(
                n_features=features.shape[2],
                hidden_dim=config.baselines.lstm_hidden_dim,
                n_layers=config.baselines.lstm_n_layers,
                dropout=config.baselines.lstm_dropout,
                n_classes=labels.shape[1],
            )
            model, metrics = train_neural_model(
                model, train_X, train_y, val_X, val_y, config.model
            )

        elif model_name == "tan":
            model = TemporalAttentionNetwork(
                n_features=features.shape[2],
                tcn_channels=config.model.tcn_channels,
                tcn_kernel_sizes=config.model.tcn_kernel_sizes,
                tcn_dilations=config.model.tcn_dilations,
                attention_heads=config.model.attention_heads,
                attention_dim=config.model.attention_dim,
                fc_hidden_dim=config.model.fc_hidden_dim,
                dropout=config.model.dropout_rate,
                n_classes=labels.shape[1],
            )
            model, metrics = train_neural_model(
                model, train_X, train_y, val_X, val_y, config.model
            )

        # Accumulate fold results
        for key, value in metrics.items():
            if key not in fold_results:
                fold_results[key] = []
            fold_results[key].append(value)

        print(f"  Fold {fold_idx + 1} macro_f1: {metrics.get('macro_f1', 0):.4f}")

    # Print summary
    print(f"\n=== {model_name.upper()} Cross-Validation Summary ===")
    for key in sorted(fold_results.keys()):
        values = fold_results[key]
        print(f"  {key}: {np.mean(values):.4f} +/- {np.std(values):.4f}")

    return fold_results


def main():
    parser = argparse.ArgumentParser(
        description="Train SRL breakdown detection models."
    )
    parser.add_argument("--data_dir", type=str, default="data/labeled")
    parser.add_argument(
        "--model", type=str, default="tan",
        choices=["tan", "lstm", "lr", "rf", "xgb", "all"]
    )
    parser.add_argument("--output_dir", type=str, default="models/saved")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    config = get_config()

    # Load data
    features = np.load(os.path.join(args.data_dir, "features.npy"))
    labels = np.load(os.path.join(args.data_dir, "labels.npy"))
    print(f"Loaded features: {features.shape}, labels: {labels.shape}")

    models_to_train = (
        ["tan", "lstm", "lr", "rf", "xgb"] if args.model == "all"
        else [args.model]
    )

    all_results = {}
    for model_name in models_to_train:
        print(f"\n{'='*60}")
        print(f"Training: {model_name.upper()}")
        print(f"{'='*60}")
        results = cross_validate(features, labels, model_name, config)
        all_results[model_name] = results

    # Save results
    results_path = os.path.join(args.output_dir, "cv_results.json")
    serializable = {
        model: {k: [float(v) for v in vals] for k, vals in res.items()}
        for model, res in all_results.items()
    }
    with open(results_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    main()
