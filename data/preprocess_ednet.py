"""
Preprocessing pipeline for EdNet KT2 dataset.

Adapts the EdNet interaction logs to the same temporal feature format
used for OULAD, enabling cross-platform transfer evaluation.

EdNet KT2 columns: timestamp, solving_id, question_id, user_answer,
                    elapsed_time, explanation_flag

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import List, Dict

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DataConfig, FeatureConfig


MAX_SEQ_LEN = DataConfig().max_sequence_length
N_FEATURES = FeatureConfig().n_features_per_window


def load_ednet_kt2(input_dir: str, sample_size: int = 50000) -> pd.DataFrame:
    """Load and sample EdNet KT2 data.

    Args:
        input_dir: Directory containing EdNet KT2 CSV files.
        sample_size: Number of unique users to sample.

    Returns:
        DataFrame with sampled interaction data.
    """
    csv_files = [
        f for f in os.listdir(input_dir) if f.endswith(".csv")
    ]

    if not csv_files:
        print(f"No CSV files found in {input_dir}")
        print("Please download EdNet KT2 data first.")
        return pd.DataFrame()

    dfs = []
    for fname in sorted(csv_files):
        fpath = os.path.join(input_dir, fname)
        df = pd.read_csv(fpath)
        dfs.append(df)

    data = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(data)} interactions from {len(csv_files)} files")

    # Sample users
    unique_users = data["user_id"].unique()
    if len(unique_users) > sample_size:
        np.random.seed(42)
        sampled_users = np.random.choice(
            unique_users, size=sample_size, replace=False
        )
        data = data[data["user_id"].isin(sampled_users)].copy()

    print(f"Sampled {data['user_id'].nunique()} users, "
          f"{len(data)} interactions")
    return data


def map_ednet_to_vle_features(data: pd.DataFrame) -> np.ndarray:
    """Map EdNet interactions to OULAD-compatible feature format.

    EdNet activity types are mapped to approximate VLE equivalents:
      - question_solving -> quiz clicks (idx 2)
      - explanation_view -> content page clicks (idx 0)
      - lecture_view -> resource clicks (idx 3)
      - Other activities -> subpage clicks (idx 5)

    Args:
        data: EdNet interaction DataFrame.

    Returns:
        Feature array of shape (n_users, MAX_SEQ_LEN, N_FEATURES).
    """
    users = data["user_id"].unique()
    n_users = len(users)
    features = np.zeros((n_users, MAX_SEQ_LEN, N_FEATURES))

    # Convert timestamps to relative days from first interaction
    data = data.sort_values(["user_id", "timestamp"])

    for ui, user_id in enumerate(tqdm(users, desc="Processing EdNet users")):
        user_data = data[data["user_id"] == user_id].copy()

        if user_data.empty:
            continue

        # Convert to relative days
        min_ts = user_data["timestamp"].min()
        user_data["rel_day"] = (
            (user_data["timestamp"] - min_ts) / (1000 * 60 * 60 * 24)
        ).astype(int)
        user_data["week"] = user_data["rel_day"] // 7

        for week in range(MAX_SEQ_LEN):
            week_data = user_data[user_data["week"] == week]
            if week_data.empty:
                continue

            # Click counts by mapped activity type
            # Quiz clicks (question solving)
            features[ui, week, 2] = len(week_data)

            # Content clicks (explanation views)
            if "explanation_flag" in week_data.columns:
                features[ui, week, 0] = week_data["explanation_flag"].sum()

            # Resource clicks (approximated from unique questions)
            features[ui, week, 3] = week_data["question_id"].nunique()

            # Temporal regularity features
            daily = week_data.groupby("rel_day").size()
            if len(daily) > 0:
                mean_daily = daily.mean()
                std_daily = daily.std() if len(daily) > 1 else 0
                features[ui, week, 7] = std_daily / max(mean_daily, 1e-8)  # CV

                # Max inactive gap within week
                days_active = daily.index.values
                if len(days_active) > 1:
                    gaps = np.diff(np.sort(days_active))
                    features[ui, week, 8] = gaps.max() if len(gaps) > 0 else 0
                features[ui, week, 9] = len(daily) / 7.0  # prop active days

            # Performance features from correctness
            if "correct" in week_data.columns:
                correct = week_data["correct"].values
                cum_correct = correct[:ui + 1] if ui < len(correct) else correct
                features[ui, week, 13] = correct.mean() * 100  # running mean
                features[ui, week, 14] = correct.std() * 100 if len(correct) > 1 else 0

            # Elapsed time as proxy for engagement
            if "elapsed_time" in week_data.columns:
                mean_elapsed = week_data["elapsed_time"].mean()
                features[ui, week, 6] = mean_elapsed / 1000  # homepage proxy

    return features


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess EdNet KT2 data for transfer evaluation."
    )
    parser.add_argument(
        "--input_dir", type=str, default="data/raw/ednet",
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/processed/ednet",
    )
    parser.add_argument(
        "--sample_size", type=int, default=50000,
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = load_ednet_kt2(args.input_dir, args.sample_size)
    if data.empty:
        print("No data to process. Exiting.")
        return

    features = map_ednet_to_vle_features(data)
    np.save(os.path.join(args.output_dir, "features.npy"), features)

    print(f"\nEdNet features shape: {features.shape}")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
