"""
Configuration and hyperparameters for the SRL-XAI-Scaffolding framework.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
Utah Valley University
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict


@dataclass
class DataConfig:
    """Configuration for data paths and preprocessing."""
    oulad_url: str = "https://analyse.kmi.open.ac.uk/open_dataset/download"
    ednet_repo: str = "https://github.com/riiid/ednet"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    features_dir: str = "data/features"
    labeled_dir: str = "data/labeled"
    ednet_sample_size: int = 50000
    random_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    max_sequence_length: int = 30  # weeks, padded/truncated


@dataclass
class FeatureConfig:
    """Configuration for temporal feature extraction."""
    # VLE activity types for click disaggregation
    vle_activity_types: List[str] = field(default_factory=lambda: [
        "oucontent", "forumng", "quiz", "resource",
        "glossary", "subpage", "homepage"
    ])
    # Number of click count features (one per activity type)
    n_click_features: int = 7
    # Number of temporal regularity features
    n_temporal_features: int = 3  # CV daily clicks, max gap, prop active days
    # Number of assessment proximity features
    n_assessment_features: int = 3  # days to next, submitted last, timing dev
    # Number of cumulative performance features
    n_performance_features: int = 2  # running mean score, running SD
    # Total features per weekly window
    n_features_per_window: int = 15


@dataclass
class BreakdownConfig:
    """Configuration for SRL breakdown labeling thresholds."""
    # B1: Poor Time Management
    b1_late_access_quartile: float = 0.75  # latest quartile
    b1_cv_threshold: float = 1.5  # coefficient of variation threshold
    # B2: Assessment Cramming
    b2_cramming_ratio_threshold: float = 0.70  # 70% clicks in final 20%
    b2_min_cramming_assessments: int = 2  # at least 2 assessments
    # B3: Weak Metacognitive Monitoring
    b3_min_quiz_attempts_without_review: int = 3
    b3_post_attempt_resource_threshold: int = 0  # zero resource access
    # B4: Low Persistence After Errors
    b4_click_drop_threshold: float = 0.50  # 50% reduction
    b4_post_failure_window_days: int = 3
    # B5: Insufficient Help-Seeking
    b5_post_low_score_window_days: int = 5
    b5_score_percentile_threshold: float = 0.50  # below cohort median

    # Category names
    breakdown_names: List[str] = field(default_factory=lambda: [
        "B1_time_management",
        "B2_cramming",
        "B3_monitoring",
        "B4_persistence",
        "B5_help_seeking"
    ])

    breakdown_labels: List[str] = field(default_factory=lambda: [
        "Poor Time Management",
        "Assessment Cramming",
        "Weak Metacognitive Monitoring",
        "Low Persistence After Errors",
        "Insufficient Help-Seeking"
    ])


@dataclass
class ModelConfig:
    """Configuration for the Temporal Attention Network."""
    # Temporal Convolutional layers
    tcn_channels: List[int] = field(default_factory=lambda: [64, 64])
    tcn_kernel_sizes: List[int] = field(default_factory=lambda: [3, 5])
    tcn_dilations: List[int] = field(default_factory=lambda: [1, 2])
    # Multi-head attention
    attention_heads: int = 4
    attention_dim: int = 64
    # Classification head
    fc_hidden_dim: int = 64
    dropout_rate: float = 0.3
    n_output_classes: int = 5  # five breakdown categories
    # Training
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 128
    max_epochs: int = 200
    early_stopping_patience: int = 10
    n_cv_folds: int = 5
    # Device
    device: str = "cuda"


@dataclass
class BaselineConfig:
    """Configuration for baseline models."""
    # Logistic Regression
    lr_C: float = 1.0
    lr_penalty: str = "l2"
    # Random Forest
    rf_n_estimators: int = 500
    rf_max_depth: int = 12
    # XGBoost
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.1
    # LSTM
    lstm_hidden_dim: int = 64
    lstm_n_layers: int = 2
    lstm_dropout: float = 0.3


@dataclass
class ScaffoldConfig:
    """Configuration for LLM-based scaffold generation."""
    model_name: str = "gpt-4o-2024-05-13"
    temperature: float = 0.3
    max_tokens: int = 80
    max_retries: int = 3
    top_shap_features: int = 3  # inject top 3 SHAP features as context
    # Non-manipulation filter keywords
    banned_phrases: List[str] = field(default_factory=lambda: [
        "other students", "your peers", "everyone else",
        "you should be ashamed", "you're falling behind",
        "hurry up", "time is running out", "don't disappoint",
        "compared to", "unlike others", "most students"
    ])
    # SRL phase mapping per breakdown
    phase_mapping: Dict[str, str] = field(default_factory=lambda: {
        "B1_time_management": "forethought",
        "B2_cramming": "performance",
        "B3_monitoring": "performance",
        "B4_persistence": "self-reflection",
        "B5_help_seeking": "self-reflection"
    })
    # Scaffold type mapping per breakdown
    scaffold_type_mapping: Dict[str, str] = field(default_factory=lambda: {
        "B1_time_management": "planning_prompt",
        "B2_cramming": "monitoring_prompt",
        "B3_monitoring": "reflection_prompt",
        "B4_persistence": "planning_prompt",
        "B5_help_seeking": "help_seeking_prompt"
    })


@dataclass
class EvaluationConfig:
    """Configuration for evaluation."""
    n_scaffold_samples: int = 600  # total scaffolds for expert evaluation
    n_per_category: int = 120  # samples per breakdown category
    rubric_dimensions: List[str] = field(default_factory=lambda: [
        "relevance", "clarity", "srl_alignment",
        "actionability", "non_manipulativeness"
    ])
    likert_scale: int = 5
    output_dir: str = "results"
    figures_dir: str = "results/figures"


@dataclass
class PipelineConfig:
    """Top-level configuration aggregating all sub-configs."""
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    breakdowns: BreakdownConfig = field(default_factory=BreakdownConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    scaffold: ScaffoldConfig = field(default_factory=ScaffoldConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def get_config() -> PipelineConfig:
    """Return the default pipeline configuration."""
    return PipelineConfig()
