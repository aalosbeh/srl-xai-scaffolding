"""
Temporal feature extraction from OULAD and EdNet preprocessed data.

Extracts 15-dimensional weekly feature vectors for each student:
  - 7 click count features (per VLE activity type)
  - 3 temporal regularity features
  - 3 assessment proximity features
  - 2 cumulative performance features

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FeatureConfig, DataConfig


ACTIVITY_TYPES = FeatureConfig().vle_activity_types
MAX_SEQ_LEN = DataConfig().max_sequence_length


def compute_weekly_click_features(
    vle_df: pd.DataFrame,
    student_id: int,
    code_module: str,
    code_presentation: str,
) -> np.ndarray:
    """Compute weekly click counts per activity type for one student."""
    mask = (
        (vle_df["id_student"] == student_id) &
        (vle_df["code_module"] == code_module) &
        (vle_df["code_presentation"] == code_presentation)
    )
    student_vle = vle_df.loc[mask].copy()

    if student_vle.empty:
        return np.zeros((MAX_SEQ_LEN, len(ACTIVITY_TYPES)))

    # Convert date (days relative to course start) to week number
    student_vle["week"] = student_vle["date"] // 7

    # Pivot by week and activity type
    click_counts = np.zeros((MAX_SEQ_LEN, len(ACTIVITY_TYPES)))
    for i, act_type in enumerate(ACTIVITY_TYPES):
        act_data = student_vle[student_vle["activity_type"] == act_type]
        weekly = act_data.groupby("week")["sum_click"].sum()
        for week, clicks in weekly.items():
            if 0 <= week < MAX_SEQ_LEN:
                click_counts[int(week), i] = clicks

    return click_counts


def compute_temporal_regularity_features(
    vle_df: pd.DataFrame,
    student_id: int,
    code_module: str,
    code_presentation: str,
) -> np.ndarray:
    """Compute temporal regularity features per week.

    Features:
      - Coefficient of variation of daily clicks within the week
      - Maximum consecutive inactive days within the week
      - Proportion of active days within the week
    """
    mask = (
        (vle_df["id_student"] == student_id) &
        (vle_df["code_module"] == code_module) &
        (vle_df["code_presentation"] == code_presentation)
    )
    student_vle = vle_df.loc[mask].copy()

    features = np.zeros((MAX_SEQ_LEN, 3))

    if student_vle.empty:
        return features

    student_vle["week"] = student_vle["date"] // 7
    student_vle["day_of_week"] = student_vle["date"] % 7

    for week in range(MAX_SEQ_LEN):
        week_data = student_vle[student_vle["week"] == week]
        if week_data.empty:
            features[week] = [0.0, 7.0, 0.0]  # no activity
            continue

        # Daily click totals within this week
        daily_clicks = week_data.groupby("day_of_week")["sum_click"].sum()
        all_days = np.zeros(7)
        for day, clicks in daily_clicks.items():
            all_days[int(day)] = clicks

        # Coefficient of variation
        mean_clicks = all_days.mean()
        std_clicks = all_days.std()
        cv = std_clicks / mean_clicks if mean_clicks > 0 else 0.0

        # Maximum consecutive inactive days
        active_mask = all_days > 0
        max_gap = 0
        current_gap = 0
        for active in active_mask:
            if not active:
                current_gap += 1
                max_gap = max(max_gap, current_gap)
            else:
                current_gap = 0

        # Proportion of active days
        prop_active = active_mask.sum() / 7.0

        features[week] = [cv, max_gap, prop_active]

    return features


def compute_assessment_proximity_features(
    assess_df: pd.DataFrame,
    student_id: int,
    code_module: str,
    code_presentation: str,
) -> np.ndarray:
    """Compute assessment proximity features per week.

    Features:
      - Days until next assessment due date
      - Whether the student submitted the most recent assessment (0/1)
      - Deviation of submission timing from cohort median (days)
    """
    mask = (
        (assess_df["id_student"] == student_id) &
        (assess_df["code_module"] == code_module) &
        (assess_df["code_presentation"] == code_presentation)
    )
    student_assess = assess_df.loc[mask].sort_values("date").copy()

    features = np.zeros((MAX_SEQ_LEN, 3))

    if student_assess.empty:
        return features

    # Get all assessment due dates for this course
    course_assess = assess_df[
        (assess_df["code_module"] == code_module) &
        (assess_df["code_presentation"] == code_presentation)
    ]
    due_dates = course_assess["date"].dropna().unique()
    due_dates = np.sort(due_dates)

    # Cohort median submission times per assessment
    cohort_medians = course_assess.groupby("id_assessment")[
        "date_submitted"
    ].median().to_dict()

    submitted_assessments = set()
    for _, row in student_assess.iterrows():
        if pd.notna(row.get("date_submitted")):
            submitted_assessments.add(row["id_assessment"])

    for week in range(MAX_SEQ_LEN):
        week_start_day = week * 7
        week_end_day = week_start_day + 7

        # Days until next assessment
        future_due = due_dates[due_dates >= week_start_day]
        if len(future_due) > 0:
            days_to_next = future_due[0] - week_start_day
        else:
            days_to_next = 30  # no upcoming assessment

        # Most recent assessment submission status
        past_assess = student_assess[
            student_assess["date"] <= week_end_day
        ]
        if not past_assess.empty:
            last_assess_id = past_assess.iloc[-1]["id_assessment"]
            submitted_last = 1.0 if last_assess_id in submitted_assessments else 0.0

            # Submission timing deviation
            if pd.notna(past_assess.iloc[-1].get("date_submitted")):
                median_time = cohort_medians.get(last_assess_id, 0)
                timing_dev = past_assess.iloc[-1]["date_submitted"] - median_time
            else:
                timing_dev = 0.0
        else:
            submitted_last = 0.0
            timing_dev = 0.0

        features[week] = [days_to_next, submitted_last, timing_dev]

    return features


def compute_cumulative_performance_features(
    assess_df: pd.DataFrame,
    student_id: int,
    code_module: str,
    code_presentation: str,
) -> np.ndarray:
    """Compute cumulative performance features per week.

    Features:
      - Running mean assessment score
      - Running standard deviation of assessment scores
    """
    mask = (
        (assess_df["id_student"] == student_id) &
        (assess_df["code_module"] == code_module) &
        (assess_df["code_presentation"] == code_presentation)
    )
    student_assess = assess_df.loc[mask].sort_values("date_submitted").copy()

    features = np.zeros((MAX_SEQ_LEN, 2))

    if student_assess.empty:
        return features

    scores = []
    score_dates = []
    for _, row in student_assess.iterrows():
        if pd.notna(row.get("score")) and pd.notna(row.get("date_submitted")):
            scores.append(row["score"])
            score_dates.append(row["date_submitted"])

    for week in range(MAX_SEQ_LEN):
        week_end_day = (week + 1) * 7
        # Collect all scores submitted up to this week
        cumulative_scores = [
            s for s, d in zip(scores, score_dates) if d <= week_end_day
        ]
        if cumulative_scores:
            features[week, 0] = np.mean(cumulative_scores)
            features[week, 1] = np.std(cumulative_scores) if len(cumulative_scores) > 1 else 0.0
        elif week > 0:
            # Carry forward previous values
            features[week] = features[week - 1]

    return features


def extract_features_for_student(
    student_row: pd.Series,
    vle_df: pd.DataFrame,
    assess_df: pd.DataFrame,
) -> np.ndarray:
    """Extract the full 15-dimensional weekly feature sequence for one student."""
    sid = student_row["id_student"]
    mod = student_row["code_module"]
    pres = student_row["code_presentation"]

    click_feats = compute_weekly_click_features(vle_df, sid, mod, pres)
    temporal_feats = compute_temporal_regularity_features(vle_df, sid, mod, pres)
    assess_feats = compute_assessment_proximity_features(assess_df, sid, mod, pres)
    perf_feats = compute_cumulative_performance_features(assess_df, sid, mod, pres)

    # Concatenate: (MAX_SEQ_LEN, 15)
    features = np.concatenate(
        [click_feats, temporal_feats, assess_feats, perf_feats],
        axis=1
    )
    return features


def main():
    parser = argparse.ArgumentParser(
        description="Extract temporal features from preprocessed OULAD data."
    )
    parser.add_argument(
        "--input_dir", type=str, default="data/processed",
        help="Directory with preprocessed CSV files."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/features",
        help="Directory to store extracted features."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load preprocessed data
    students = pd.read_csv(os.path.join(args.input_dir, "students.csv"))
    vle = pd.read_csv(os.path.join(args.input_dir, "vle_interactions.csv"))
    assess = pd.read_csv(os.path.join(args.input_dir, "assessments.csv"))

    print(f"Extracting features for {len(students)} students...")

    all_features = []
    all_keys = []
    all_splits = []

    for idx, row in tqdm(students.iterrows(), total=len(students),
                         desc="Feature extraction"):
        feats = extract_features_for_student(row, vle, assess)
        all_features.append(feats)
        all_keys.append(row["student_key"])
        all_splits.append(row["split"])

    # Stack into array: (n_students, MAX_SEQ_LEN, 15)
    features_array = np.stack(all_features, axis=0)

    # Save
    np.save(os.path.join(args.output_dir, "features.npy"), features_array)
    pd.DataFrame({
        "student_key": all_keys,
        "split": all_splits
    }).to_csv(os.path.join(args.output_dir, "metadata.csv"), index=False)

    print(f"Features shape: {features_array.shape}")
    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
