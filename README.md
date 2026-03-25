# SRL-XAI-Scaffolding

**From Clicks to Coaching: Explainable AI for Detecting Self-Regulated Learning Breakdowns and Generating Just-in-Time Metacognitive Scaffolds**

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
Department of Information Technology, Utah Valley University

## Overview

This repository contains the complete implementation of the two-stage framework described in the paper. Stage 1 detects self-regulated learning (SRL) breakdown states from clickstream behavior using a temporal attention network with SHAP explainability. Stage 2 generates just-in-time metacognitive scaffolds using a constrained large language model pipeline.

## Repository Structure

```
code/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration and hyperparameters
├── data/
│   ├── download_oulad.py        # Download and extract OULAD dataset
│   ├── download_ednet.py        # Download EdNet KT2 sample
│   ├── preprocess_oulad.py      # OULAD preprocessing pipeline
│   ├── preprocess_ednet.py      # EdNet preprocessing pipeline
│   └── feature_engineering.py   # Temporal feature extraction
├── models/
│   ├── temporal_attention.py    # Temporal Attention Network (TAN)
│   ├── baselines.py             # LR, RF, XGBoost, LSTM baselines
│   └── train.py                 # Training and cross-validation
├── explainability/
│   ├── shap_analysis.py         # SHAP explanation generation
│   └── visualization.py         # SHAP visualization utilities
├── scaffolding/
│   ├── prompt_templates.py      # Prompt policy templates
│   ├── scaffold_generator.py    # LLM-based scaffold generation
│   └── post_processing.py       # Output filtering and validation
├── evaluation/
│   ├── detection_metrics.py     # Classification metrics
│   ├── transfer_evaluation.py   # Cross-platform transfer
│   ├── scaffold_evaluation.py   # Expert rubric evaluation tools
│   └── generate_figures.py      # Result visualization and figures
├── labeling/
│   └── breakdown_labeler.py     # Algorithmic SRL breakdown labeling
└── run_pipeline.py              # End-to-end pipeline execution
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Full Pipeline
```bash
python run_pipeline.py --dataset oulad --output_dir results/
```

### Individual Components
```bash
# Download and preprocess data
python data/download_oulad.py --output_dir data/raw/oulad/
python data/preprocess_oulad.py --input_dir data/raw/oulad/ --output_dir data/processed/

# Extract features
python data/feature_engineering.py --input_dir data/processed/ --output_dir data/features/

# Label breakdowns
python labeling/breakdown_labeler.py --input_dir data/features/ --output_dir data/labeled/

# Train model
python models/train.py --data_dir data/labeled/ --model tan --output_dir models/saved/

# Generate SHAP explanations
python explainability/shap_analysis.py --model_path models/saved/tan_best.pt --data_dir data/labeled/

# Generate scaffolds
python scaffolding/scaffold_generator.py --explanations_dir results/shap/ --output_dir results/scaffolds/

# Evaluate
python evaluation/detection_metrics.py --predictions_dir results/ --output_dir results/metrics/
python evaluation/generate_figures.py --results_dir results/ --output_dir results/figures/
```

## Datasets

- **OULAD**: https://analyse.kmi.open.ac.uk/open_dataset
- **EdNet**: https://github.com/riiid/ednet

## Citation

If you use this code, please cite:

```bibtex
@article{alsobeh2026clicks,
  author = {Alsobeh, Anas},
  title = {From Clicks to Coaching: Explainable AI for Detecting Self-Regulated Learning Breakdowns and Generating Just-in-Time Metacognitive Scaffolds},
  journal = {Frontiers in Education},
  year = {2026}
}
```

## License

MIT License
