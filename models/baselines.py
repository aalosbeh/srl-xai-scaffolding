"""
Baseline models for SRL breakdown detection.

Implements four baselines:
  1. Logistic Regression (LR) with L2 regularization
  2. Random Forest (RF)
  3. XGBoost (XGB)
  4. LSTM network

For LR, RF, and XGB, temporal sequences are aggregated into fixed-length
vectors using mean and standard deviation across time steps.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional, Dict, Any
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BaselineConfig


def aggregate_temporal_features(features: np.ndarray) -> np.ndarray:
    """Aggregate temporal feature sequences into fixed-length vectors.

    Computes mean and standard deviation of each feature across time steps,
    yielding a 2 * n_features dimensional vector per student.

    Args:
        features: Array of shape (n_students, seq_len, n_features).

    Returns:
        Aggregated features of shape (n_students, 2 * n_features).
    """
    means = features.mean(axis=1)        # (n_students, n_features)
    stds = features.std(axis=1)          # (n_students, n_features)
    return np.concatenate([means, stds], axis=1)  # (n_students, 2 * n_features)


class LogisticRegressionBaseline:
    """Multi-label logistic regression baseline."""

    def __init__(self, config: BaselineConfig = None):
        if config is None:
            config = BaselineConfig()
        self.model = MultiOutputClassifier(
            LogisticRegression(
                C=config.lr_C,
                penalty=config.lr_penalty,
                max_iter=1000,
                solver="lbfgs",
                random_state=42,
            )
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        """Train on aggregated features."""
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        self.model.fit(X_agg, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict binary labels."""
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        return self.model.predict(X_agg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities for each breakdown category."""
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        probas = []
        for estimator in self.model.estimators_:
            p = estimator.predict_proba(X_agg)[:, 1]
            probas.append(p)
        return np.stack(probas, axis=1)


class RandomForestBaseline:
    """Multi-label random forest baseline."""

    def __init__(self, config: BaselineConfig = None):
        if config is None:
            config = BaselineConfig()
        self.model = MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=config.rf_n_estimators,
                max_depth=config.rf_max_depth,
                random_state=42,
                n_jobs=-1,
            )
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        self.model.fit(X_agg, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        return self.model.predict(X_agg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        probas = []
        for estimator in self.model.estimators_:
            p = estimator.predict_proba(X_agg)[:, 1]
            probas.append(p)
        return np.stack(probas, axis=1)


class XGBoostBaseline:
    """Multi-label XGBoost baseline."""

    def __init__(self, config: BaselineConfig = None):
        if config is None:
            config = BaselineConfig()
        self.model = MultiOutputClassifier(
            XGBClassifier(
                n_estimators=config.xgb_n_estimators,
                max_depth=config.xgb_max_depth,
                learning_rate=config.xgb_learning_rate,
                use_label_encoder=False,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            )
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        self.model.fit(X_agg, y)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        return self.model.predict(X_agg)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_agg = aggregate_temporal_features(X) if X.ndim == 3 else X
        probas = []
        for estimator in self.model.estimators_:
            p = estimator.predict_proba(X_agg)[:, 1]
            probas.append(p)
        return np.stack(probas, axis=1)


class LSTMBaseline(nn.Module):
    """LSTM baseline for temporal SRL breakdown detection."""

    def __init__(
        self,
        n_features: int = 15,
        hidden_dim: int = 64,
        n_layers: int = 2,
        dropout: float = 0.3,
        n_classes: int = 5,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0,
            bidirectional=False,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Input of shape (batch, seq_len, n_features).
            mask: Optional padding mask (batch, seq_len).

        Returns:
            Logits of shape (batch, n_classes).
        """
        output, (hidden, cell) = self.lstm(x)
        # Use the last hidden state from the top layer
        last_hidden = hidden[-1]  # (batch, hidden_dim)
        logits = self.classifier(last_hidden)
        return logits

    def predict_proba(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict probabilities."""
        logits = self.forward(x, mask)
        return torch.sigmoid(logits)
