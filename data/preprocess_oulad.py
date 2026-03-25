"""
Preprocessing pipeline for the OULAD dataset.

Loads the seven OULAD CSV tables, merges them into a unified student-level
dataframe, removes records with missing registration data, and partitions
into train/validation/test splits stratified by course module and final result.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def load_oulad_tables(input_dir: str) -> dict:
    """Load all seven OULAD CSV files into a dictionary of DataFrames."""
    table_names = [
        "studentInfo", "studentRegistration", "studentAssessment",
        "assessments", "courses", "studentVle", "vle"
    ]
    tables = {}
    for name in table_names:
        fpath = os.path.join(input_dir, f"{name}.csv")
        tables[name] = pd.read_csv(fpath)
        print(f"Loaded {name}: {tables[name].shape}")
    return tables


def merge_student_data(tables: dict) -> pd.DataFrame:
    """Merge student info, registration, and assessment tables."""
    student_info = tables["studentInfo"]
    student_reg = tables["studentRegistration"]
    student_assess = tables["studentAssessment"]
    assessments = tables["assessments"]

    # Create unique student-presentation key
    student_info["student_key"] = (
        student_info["id_student"].astype(str) + "_" +
        student_info["code_module"] + "_" +
        student_info["code_presentation"]
    )

    # Merge registration dates
    merged = student_info.merge(
        student_reg[["id_student", "code_module", "code_presentation",
                      "date_registration", "date_unregistration"]],
        on=["id_student", "code_module", "code_presentation"],
        how="left"
    )

    # Filter: keep Distinction, Pass, Fail, Withdrawn
    valid_results = ["Distinction", "Pass", "Fail", "Withdrawn"]
    merged = merged[merged["final_result"].isin(valid_results)].copy()

    # Remove records with missing registration date
    merged = merged.dropna(subset=["date_registration"]).copy()

    # Merge assessment scores
    assess_with_meta = student_assess.merge(
        assessments[["id_assessment", "code_module", "code_presentation",
                      "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="left"
    )

    # Compute per-student assessment statistics
    assess_stats = assess_with_meta.groupby(
        ["id_student", "code_module", "code_presentation"]
    ).agg(
        mean_score=("score", "mean"),
        std_score=("score", "std"),
        n_assessments=("id_assessment", "nunique"),
        mean_submission_day=("date_submitted", "mean"),
    ).reset_index()
    assess_stats["std_score"] = assess_stats["std_score"].fillna(0)

    merged = merged.merge(
        assess_stats,
        on=["id_student", "code_module", "code_presentation"],
        how="left"
    )

    print(f"Merged student data: {merged.shape[0]} records")
    return merged


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> pd.DataFrame:
    """Create stratified train/val/test splits."""
    np.random.seed(random_seed)

    # Stratification key: module + final_result
    df["strat_key"] = df["code_module"] + "_" + df["final_result"]

    # Assign splits
    unique_keys = df["strat_key"].unique()
    indices = np.arange(len(df))
    np.random.shuffle(indices)

    # Use stratified splitting
    from sklearn.model_selection import train_test_split

    train_idx, temp_idx = train_test_split(
        indices, test_size=(val_ratio + test_ratio),
        stratify=df.iloc[indices]["strat_key"],
        random_state=random_seed
    )
    relative_test = test_ratio / (val_ratio + test_ratio)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=relative_test,
        stratify=df.iloc[temp_idx]["strat_key"],
        random_state=random_seed
    )

    df["split"] = "train"
    df.iloc[val_idx, df.columns.get_loc("split")] = "val"
    df.iloc[test_idx, df.columns.get_loc("split")] = "test"

    for split in ["train", "val", "test"]:
        n = (df["split"] == split).sum()
        print(f"  {split}: {n} records ({n / len(df) * 100:.1f}%)")

    return df


def preprocess_vle_data(tables: dict) -> pd.DataFrame:
    """Preprocess VLE interaction data with activity type labels."""
    student_vle = tables["studentVle"]
    vle = tables["vle"]

    # Merge activity type information
    vle_merged = student_vle.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left"
    )

    print(f"VLE interactions: {vle_merged.shape[0]} records")
    print(f"Activity types: {vle_merged['activity_type'].nunique()}")
    return vle_merged


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess OULAD dataset."
    )
    parser.add_argument(
        "--input_dir", type=str, default="data/raw/oulad",
        help="Directory containing raw OULAD CSV files."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/processed",
        help="Directory to store processed data."
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load tables
    tables = load_oulad_tables(args.input_dir)

    # Merge and clean student data
    student_df = merge_student_data(tables)

    # Create train/val/test splits
    student_df = create_splits(student_df, random_seed=args.seed)

    # Process VLE data
    vle_df = preprocess_vle_data(tables)

    # Save processed data
    student_path = os.path.join(args.output_dir, "students.csv")
    vle_path = os.path.join(args.output_dir, "vle_interactions.csv")
    assess_path = os.path.join(args.output_dir, "assessments.csv")

    student_df.to_csv(student_path, index=False)
    vle_df.to_csv(vle_path, index=False)
    tables["studentAssessment"].merge(
        tables["assessments"],
        on="id_assessment",
        how="left"
    ).to_csv(assess_path, index=False)

    print(f"\nSaved processed data to {args.output_dir}")
    print(f"  Students: {student_path}")
    print(f"  VLE: {vle_path}")
    print(f"  Assessments: {assess_path}")


if __name__ == "__main__":
    main()
