"""
End-to-end pipeline execution for the SRL-XAI-Scaffolding framework.

Orchestrates: data download -> preprocessing -> feature extraction ->
breakdown labeling -> model training -> SHAP analysis -> scaffold
generation -> evaluation.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import sys
import argparse
import json
import time
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config import get_config


def run_step(step_name: str, func, *args, **kwargs):
    """Run a pipeline step with timing and error handling."""
    print(f"\n{'='*60}")
    print(f"Step: {step_name}")
    print(f"{'='*60}")
    start = time.time()
    try:
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        print(f"Completed '{step_name}' in {elapsed:.1f}s")
        return result
    except Exception as e:
        elapsed = time.time() - start
        print(f"FAILED '{step_name}' after {elapsed:.1f}s: {e}")
        raise


def step_download_data(config):
    """Download OULAD and EdNet datasets."""
    from data.download_oulad import main as download_oulad
    os.makedirs(config.data.raw_data_dir, exist_ok=True)
    sys.argv = [
        "download_oulad.py",
        "--output_dir", os.path.join(config.data.raw_data_dir, "oulad"),
    ]
    download_oulad()


def step_preprocess(config):
    """Preprocess raw data."""
    from data.preprocess_oulad import main as preprocess_oulad
    os.makedirs(config.data.processed_data_dir, exist_ok=True)
    sys.argv = [
        "preprocess_oulad.py",
        "--input_dir", os.path.join(config.data.raw_data_dir, "oulad"),
        "--output_dir", config.data.processed_data_dir,
        "--seed", str(config.data.random_seed),
    ]
    preprocess_oulad()


def step_extract_features(config):
    """Extract temporal features."""
    from data.feature_engineering import main as extract_features
    os.makedirs(config.data.features_dir, exist_ok=True)
    sys.argv = [
        "feature_engineering.py",
        "--input_dir", config.data.processed_data_dir,
        "--output_dir", config.data.features_dir,
    ]
    extract_features()


def step_label_breakdowns(config):
    """Generate SRL breakdown labels."""
    from labeling.breakdown_labeler import main as label_breakdowns
    os.makedirs(config.data.labeled_dir, exist_ok=True)
    sys.argv = [
        "breakdown_labeler.py",
        "--input_dir", config.data.features_dir,
        "--output_dir", config.data.labeled_dir,
    ]
    label_breakdowns()


def step_train_models(config):
    """Train all models with cross-validation."""
    from models.train import main as train_models
    output_dir = os.path.join(config.evaluation.output_dir, "models")
    os.makedirs(output_dir, exist_ok=True)
    sys.argv = [
        "train.py",
        "--data_dir", config.data.labeled_dir,
        "--model", "all",
        "--output_dir", output_dir,
    ]
    train_models()


def step_shap_analysis(config):
    """Generate SHAP explanations."""
    from explainability.shap_analysis import main as shap_analysis
    model_path = os.path.join(
        config.evaluation.output_dir, "models", "tan_best.pt"
    )
    output_dir = os.path.join(config.evaluation.output_dir, "shap")
    os.makedirs(output_dir, exist_ok=True)
    sys.argv = [
        "shap_analysis.py",
        "--model_path", model_path,
        "--data_dir", config.data.labeled_dir,
        "--output_dir", output_dir,
    ]
    shap_analysis()


def step_generate_scaffolds(config):
    """Generate metacognitive scaffolds."""
    from scaffolding.scaffold_generator import main as generate_scaffolds
    shap_dir = os.path.join(config.evaluation.output_dir, "shap")
    output_dir = os.path.join(config.evaluation.output_dir, "scaffolds")
    os.makedirs(output_dir, exist_ok=True)
    sys.argv = [
        "scaffold_generator.py",
        "--explanations_dir", shap_dir,
        "--output_dir", output_dir,
    ]
    generate_scaffolds()


def step_evaluate(config):
    """Run evaluation and generate figures."""
    from evaluation.detection_metrics import main as eval_metrics
    output_dir = os.path.join(config.evaluation.output_dir, "metrics")
    os.makedirs(output_dir, exist_ok=True)
    sys.argv = [
        "detection_metrics.py",
        "--predictions_dir", os.path.join(config.evaluation.output_dir, "models"),
        "--output_dir", output_dir,
    ]
    eval_metrics()


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete SRL-XAI-Scaffolding pipeline."
    )
    parser.add_argument(
        "--dataset", type=str, default="oulad",
        choices=["oulad", "ednet", "both"],
    )
    parser.add_argument(
        "--output_dir", type=str, default="results",
    )
    parser.add_argument(
        "--skip_download", action="store_true",
        help="Skip data download (use existing data).",
    )
    parser.add_argument(
        "--skip_training", action="store_true",
        help="Skip model training (use existing models).",
    )
    args = parser.parse_args()

    config = get_config()
    config.evaluation.output_dir = args.output_dir

    pipeline_start = time.time()
    print("="*60)
    print("SRL-XAI-Scaffolding Pipeline")
    print("From Clicks to Coaching")
    print("Author: Anas Alsobeh")
    print("="*60)

    # Step 1: Download data
    if not args.skip_download:
        run_step("Download OULAD", step_download_data, config)

    # Step 2: Preprocess
    run_step("Preprocess Data", step_preprocess, config)

    # Step 3: Feature extraction
    run_step("Extract Features", step_extract_features, config)

    # Step 4: Label breakdowns
    run_step("Label Breakdowns", step_label_breakdowns, config)

    # Step 5: Train models
    if not args.skip_training:
        run_step("Train Models", step_train_models, config)

    # Step 6: SHAP analysis
    run_step("SHAP Analysis", step_shap_analysis, config)

    # Step 7: Generate scaffolds
    run_step("Generate Scaffolds", step_generate_scaffolds, config)

    # Step 8: Evaluate
    run_step("Evaluate", step_evaluate, config)

    total_time = time.time() - pipeline_start
    print(f"\n{'='*60}")
    print(f"Pipeline completed in {total_time:.1f}s ({total_time/60:.1f}min)")
    print(f"Results saved to {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
