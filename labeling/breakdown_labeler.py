"""
Algorithmic labeling of SRL breakdown categories from behavioral features.

Implements the five breakdown operationalizations:
  B1: Poor Time Management
  B2: Assessment Cramming
  B3: Weak Metacognitive Monitoring
  B4: Low Persistence After Errors
  B5: Insufficient Help-Seeking

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import numpy as np
import pandas as pd
from typing import Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BreakdownConfig, FeatureConfig


def label_poor_time_management(
    features: np.ndarray,
    students_df: pd.DataFrame,
    vle_df: pd.DataFrame,
    config: BreakdownConfig,
) -> np.ndarray:
    """Label B1: Poor Time Management.

    Criteria:
      - First VLE access falls in the latest quartile of the course period.
      - Coefficient of variation of daily clicks exceeds threshold.

    Args:
        features: (n_students, seq_len, n_features).
        students_df: Student metadata DataFrame.
        vle_df: VLE interaction DataFrame.
        config: Breakdown configuration.

    Returns:
        Binary labels of shape (n_students,).
    """
    n_students = features.shape[0]
    labels = np.zeros(n_students, dtype=np.float32)

    # Feature indices (from FeatureConfig)
    cv_idx = 7   # CV of daily clicks
    prop_active_idx = 9  # Proportion of active days

    for i in range(n_students):
        # Check if first access is in the latest quartile
        # Use the first week with non-zero total clicks
        weekly_total = features[i, :, :7].sum(axis=1)  # sum of all click types
        active_weeks = np.where(weekly_total > 0)[0]

        if len(active_weeks) == 0:
            labels[i] = 1.0  # no activity at all
            continue

        first_active_week = active_weeks[0]
        total_weeks = features.shape[1]
        late_threshold = total_weeks * config.b1_late_access_quartile

        # Mean CV across active weeks
        active_cv_values = features[i, active_weeks, cv_idx]
        mean_cv = active_cv_values.mean() if len(active_cv_values) > 0 else 0.0

        if first_active_week >= late_threshold and mean_cv >= config.b1_cv_threshold:
            labels[i] = 1.0

    return labels


def label_assessment_cramming(
    features: np.ndarray,
    assess_df: pd.DataFrame,
    students_df: pd.DataFrame,
    config: BreakdownConfig,
) -> np.ndarray:
    """Label B2: Assessment Cramming.

    Criteria:
      - More than 70% of assessment-related clicks occur in the final 20%
        of the period between assessment release and due date.
      - This pattern occurs for at least 2 assessments.

    Args:
        features: (n_students, seq_len, n_features).
        assess_df: Assessment DataFrame with due dates and submissions.
        students_df: Student metadata DataFrame.
        config: Breakdown configuration.

    Returns:
        Binary labels of shape (n_students,).
    """
    n_students = features.shape[0]
    labels = np.zeros(n_students, dtype=np.float32)

    # Use assessment proximity features
    # Submission timing deviation index = 12
    timing_dev_idx = 12
    # Days to next assessment index = 10
    days_to_next_idx = 10

    for i in range(n_students):
        # Count weeks with high cramming signal:
        # low days_to_next and high click concentration
        weekly_total = features[i, :, :7].sum(axis=1)
        total_clicks = weekly_total.sum()

        if total_clicks == 0:
            continue

        # Identify assessment weeks (days_to_next <= 7)
        assessment_weeks = np.where(features[i, :, days_to_next_idx] <= 7)[0]
        if len(assessment_weeks) < 2:
            continue

        cramming_count = 0
        for aw in assessment_weeks:
            # Look at the 5 weeks leading to this assessment week
            window_start = max(0, aw - 4)
            window = features[i, window_start:aw + 1, :7].sum(axis=1)
            window_total = window.sum()
            if window_total == 0:
                continue

            # Clicks in the last 20% of the window (last week)
            final_portion = window[-1] if len(window) > 0 else 0
            cramming_ratio = final_portion / window_total

            if cramming_ratio >= config.b2_cramming_ratio_threshold:
                cramming_count += 1

        if cramming_count >= config.b2_min_cramming_assessments:
            labels[i] = 1.0

    return labels


def label_weak_monitoring(
    features: np.ndarray,
    config: BreakdownConfig,
) -> np.ndarray:
    """Label B3: Weak Metacognitive Monitoring.

    Criteria:
      - Student has quiz attempts without consulting review materials.
      - Post-attempt resource access count is zero or near-zero.

    Args:
        features: (n_students, seq_len, n_features).
        config: Breakdown configuration.

    Returns:
        Binary labels of shape (n_students,).
    """
    n_students = features.shape[0]
    labels = np.zeros(n_students, dtype=np.float32)

    # Feature indices
    content_idx = 0   # oucontent clicks
    quiz_idx = 2      # quiz clicks
    resource_idx = 3  # resource clicks

    for i in range(n_students):
        # Weeks with quiz activity
        quiz_weeks = np.where(features[i, :, quiz_idx] > 0)[0]

        if len(quiz_weeks) < config.b3_min_quiz_attempts_without_review:
            continue

        # Count quiz weeks without content/resource review
        no_review_count = 0
        for qw in quiz_weeks:
            # Check if content or resources were accessed in the same week
            # or the week after
            content_access = features[i, qw, content_idx]
            resource_access = features[i, qw, resource_idx]

            # Also check next week
            if qw + 1 < features.shape[1]:
                content_access += features[i, qw + 1, content_idx]
                resource_access += features[i, qw + 1, resource_idx]

            if (content_access <= config.b3_post_attempt_resource_threshold and
                    resource_access <= config.b3_post_attempt_resource_threshold):
                no_review_count += 1

        if no_review_count >= config.b3_min_quiz_attempts_without_review:
            labels[i] = 1.0

    return labels


def label_low_persistence(
    features: np.ndarray,
    config: BreakdownConfig,
) -> np.ndarray:
    """Label B4: Low Persistence After Errors.

    Criteria:
      - Activity drops sharply (>50% reduction in daily clicks) within
        the week following a low assessment score.

    Args:
        features: (n_students, seq_len, n_features).
        config: Breakdown configuration.

    Returns:
        Binary labels of shape (n_students,).
    """
    n_students = features.shape[0]
    labels = np.zeros(n_students, dtype=np.float32)

    # Feature indices
    running_mean_idx = 13   # Running mean score
    running_sd_idx = 14     # Running SD of scores

    for i in range(n_students):
        weekly_total = features[i, :, :7].sum(axis=1)

        # Detect score drops (running mean decreases significantly)
        for w in range(1, features.shape[1] - 1):
            prev_score = features[i, w - 1, running_mean_idx]
            curr_score = features[i, w, running_mean_idx]

            # Score drop detected
            if prev_score > 0 and curr_score < prev_score * 0.7:
                # Check activity drop in the following week
                pre_clicks = weekly_total[max(0, w - 1)]
                post_clicks = weekly_total[min(w + 1, features.shape[1] - 1)]

                if pre_clicks > 0:
                    drop_ratio = 1.0 - (post_clicks / pre_clicks)
                    if drop_ratio >= config.b4_click_drop_threshold:
                        labels[i] = 1.0
                        break

    return labels


def label_insufficient_help_seeking(
    features: np.ndarray,
    config: BreakdownConfig,
) -> np.ndarray:
    """Label B5: Insufficient Help-Seeking.

    Criteria:
      - Student does not access forums, glossary, or supplementary resources
        within the week after receiving a score below the cohort median.

    Args:
        features: (n_students, seq_len, n_features).
        config: Breakdown configuration.

    Returns:
        Binary labels of shape (n_students,).
    """
    n_students = features.shape[0]
    labels = np.zeros(n_students, dtype=np.float32)

    # Feature indices
    forum_idx = 1      # forumng clicks
    glossary_idx = 4   # glossary clicks
    resource_idx = 3   # resource clicks
    running_mean_idx = 13

    # Compute cohort median score per week
    median_scores = np.median(features[:, :, running_mean_idx], axis=0)

    for i in range(n_students):
        for w in range(features.shape[1] - 1):
            student_score = features[i, w, running_mean_idx]
            week_median = median_scores[w]

            # Below median score
            if student_score > 0 and student_score < week_median:
                # Check help-seeking in the following week
                next_w = min(w + 1, features.shape[1] - 1)
                forum_access = features[i, next_w, forum_idx]
                glossary_access = features[i, next_w, glossary_idx]
                resource_access = features[i, next_w, resource_idx]

                total_help = forum_access + glossary_access + resource_access

                if total_help == 0:
                    labels[i] = 1.0
                    break

    return labels


def label_all_breakdowns(
    features: np.ndarray,
    students_df: pd.DataFrame = None,
    vle_df: pd.DataFrame = None,
    assess_df: pd.DataFrame = None,
    config: BreakdownConfig = None,
) -> np.ndarray:
    """Generate all five breakdown labels for each student.

    Args:
        features: (n_students, seq_len, n_features).
        students_df: Optional student metadata.
        vle_df: Optional VLE interactions.
        assess_df: Optional assessment data.
        config: Breakdown configuration.

    Returns:
        Multi-label array of shape (n_students, 5).
    """
    if config is None:
        config = BreakdownConfig()

    b1 = label_poor_time_management(features, students_df, vle_df, config)
    b2 = label_assessment_cramming(features, assess_df, students_df, config)
    b3 = label_weak_monitoring(features, config)
    b4 = label_low_persistence(features, config)
    b5 = label_insufficient_help_seeking(features, config)

    labels = np.stack([b1, b2, b3, b4, b5], axis=1)

    # Print prevalence statistics
    n_students = features.shape[0]
    print("\nBreakdown Prevalence:")
    for i, name in enumerate(config.breakdown_labels):
        count = int(labels[:, i].sum())
        pct = count / n_students * 100
        print(f"  {name}: {count} ({pct:.1f}%)")

    any_breakdown = (labels.sum(axis=1) > 0).sum()
    multi_breakdown = (labels.sum(axis=1) > 1).sum()
    print(f"  Any breakdown: {any_breakdown} ({any_breakdown / n_students * 100:.1f}%)")
    print(f"  Multiple breakdowns: {multi_breakdown} ({multi_breakdown / n_students * 100:.1f}%)")

    return labels


def main():
    parser = argparse.ArgumentParser(
        description="Generate SRL breakdown labels from features."
    )
    parser.add_argument("--input_dir", type=str, default="data/features")
    parser.add_argument("--output_dir", type=str, default="data/labeled")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    features = np.load(os.path.join(args.input_dir, "features.npy"))
    metadata = pd.read_csv(os.path.join(args.input_dir, "metadata.csv"))

    print(f"Features shape: {features.shape}")
    labels = label_all_breakdowns(features)

    # Save
    np.save(os.path.join(args.output_dir, "features.npy"), features)
    np.save(os.path.join(args.output_dir, "labels.npy"), labels)
    metadata.to_csv(os.path.join(args.output_dir, "metadata.csv"), index=False)

    print(f"\nLabeled data saved to {args.output_dir}")


if __name__ == "__main__":
    main()
