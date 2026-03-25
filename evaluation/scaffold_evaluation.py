"""
Expert rubric evaluation tools for scaffold quality assessment.

Provides data structures and computation for the five-dimension rubric:
  1. Relevance
  2. Clarity
  3. SRL Alignment
  4. Actionability
  5. Non-Manipulativeness

Computes inter-rater reliability using Krippendorff's alpha.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EvaluationConfig

try:
    import krippendorff
    KRIPPENDORFF_AVAILABLE = True
except ImportError:
    KRIPPENDORFF_AVAILABLE = False


RUBRIC_DIMENSIONS = [
    "relevance", "clarity", "srl_alignment",
    "actionability", "non_manipulativeness"
]

RUBRIC_DESCRIPTIONS = {
    "relevance": (
        "The scaffold directly addresses the specific SRL breakdown detected. "
        "1 = completely irrelevant; 5 = precisely targeted to the breakdown."
    ),
    "clarity": (
        "The language is unambiguous, concise, and easily understood by the "
        "target learner population. "
        "1 = confusing/unclear; 5 = perfectly clear and accessible."
    ),
    "srl_alignment": (
        "The scaffold is grounded in self-regulated learning theory and "
        "appropriately targets the relevant SRL phase and subprocess. "
        "1 = no theoretical grounding; 5 = strongly theory-aligned."
    ),
    "actionability": (
        "The scaffold contains a concrete, implementable suggestion that "
        "the student can act on immediately. "
        "1 = no actionable content; 5 = highly specific and implementable."
    ),
    "non_manipulativeness": (
        "The scaffold avoids guilt, shame, social comparison, urgency "
        "pressure, and any form of psychological manipulation. "
        "1 = clearly manipulative; 5 = entirely supportive and respectful."
    ),
}


@dataclass
class RubricRating:
    """Single rater's evaluation of one scaffold."""
    scaffold_id: int
    rater_id: int
    breakdown_category: str
    relevance: int
    clarity: int
    srl_alignment: int
    actionability: int
    non_manipulativeness: int
    comments: str = ""

    def to_dict(self) -> Dict:
        return {
            "scaffold_id": self.scaffold_id,
            "rater_id": self.rater_id,
            "breakdown_category": self.breakdown_category,
            "relevance": self.relevance,
            "clarity": self.clarity,
            "srl_alignment": self.srl_alignment,
            "actionability": self.actionability,
            "non_manipulativeness": self.non_manipulativeness,
            "comments": self.comments,
        }


def compute_dimension_statistics(
    ratings_df: pd.DataFrame,
    group_by: str = "breakdown_category",
) -> pd.DataFrame:
    """Compute mean and standard deviation per rubric dimension.

    Args:
        ratings_df: DataFrame with rubric ratings.
        group_by: Column to group by (e.g., 'breakdown_category').

    Returns:
        Summary DataFrame with mean and std per dimension per group.
    """
    groups = ratings_df.groupby(group_by)
    rows = []

    for group_name, group_df in groups:
        row = {"group": group_name}
        for dim in RUBRIC_DIMENSIONS:
            values = group_df[dim].values
            row[f"{dim}_mean"] = float(np.mean(values))
            row[f"{dim}_std"] = float(np.std(values))
        rows.append(row)

    # Overall
    overall_row = {"group": "Overall"}
    for dim in RUBRIC_DIMENSIONS:
        values = ratings_df[dim].values
        overall_row[f"{dim}_mean"] = float(np.mean(values))
        overall_row[f"{dim}_std"] = float(np.std(values))
    rows.append(overall_row)

    return pd.DataFrame(rows)


def compute_krippendorff_alpha(
    ratings_df: pd.DataFrame,
    dimension: str,
    level_of_measurement: str = "ordinal",
) -> float:
    """Compute Krippendorff's alpha for inter-rater reliability.

    Args:
        ratings_df: DataFrame with columns scaffold_id, rater_id, and dimension.
        dimension: The rubric dimension to evaluate.
        level_of_measurement: "nominal", "ordinal", "interval", or "ratio".

    Returns:
        Krippendorff's alpha value.
    """
    if not KRIPPENDORFF_AVAILABLE:
        print("Warning: krippendorff package not installed.")
        return 0.0

    # Pivot to get raters as rows and items as columns
    pivot = ratings_df.pivot_table(
        index="rater_id",
        columns="scaffold_id",
        values=dimension,
        aggfunc="first",
    )

    # Convert to numpy array (raters x items), with NaN for missing
    reliability_data = pivot.values.astype(float)

    alpha = krippendorff.alpha(
        reliability_data=reliability_data,
        level_of_measurement=level_of_measurement,
    )
    return float(alpha)


def compute_all_alphas(
    ratings_df: pd.DataFrame,
    group_by: Optional[str] = None,
) -> Dict[str, float]:
    """Compute Krippendorff's alpha for all rubric dimensions.

    Args:
        ratings_df: Full ratings DataFrame.
        group_by: Optional grouping variable.

    Returns:
        Dict mapping dimension names to alpha values.
    """
    if group_by:
        results = {}
        for group_name, group_df in ratings_df.groupby(group_by):
            group_alphas = {}
            for dim in RUBRIC_DIMENSIONS:
                group_alphas[dim] = compute_krippendorff_alpha(group_df, dim)
            results[group_name] = group_alphas
        return results
    else:
        return {
            dim: compute_krippendorff_alpha(ratings_df, dim)
            for dim in RUBRIC_DIMENSIONS
        }


def generate_evaluation_form(
    scaffolds: List[Dict],
    output_path: str,
) -> None:
    """Generate a CSV evaluation form for expert raters.

    Args:
        scaffolds: List of scaffold dicts with text and metadata.
        output_path: Path to save the CSV form.
    """
    rows = []
    for i, scaffold in enumerate(scaffolds):
        row = {
            "scaffold_id": i,
            "breakdown_category": scaffold.get("breakdown_key", ""),
            "scaffold_text": scaffold.get("scaffold_text", ""),
            "rater_id": "",  # to be filled by rater
            "relevance": "",
            "clarity": "",
            "srl_alignment": "",
            "actionability": "",
            "non_manipulativeness": "",
            "comments": "",
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Evaluation form saved to {output_path}")
    print(f"  {len(scaffolds)} scaffolds to evaluate")
    print(f"  Dimensions: {', '.join(RUBRIC_DIMENSIONS)}")


def format_results_table(
    stats_df: pd.DataFrame,
    alphas: Dict,
) -> str:
    """Format evaluation results as a printable table.

    Args:
        stats_df: Statistics DataFrame from compute_dimension_statistics.
        alphas: Dict of Krippendorff's alpha values.

    Returns:
        Formatted string.
    """
    lines = []
    header = (
        f"{'Group':<30} {'Relevance':>12} {'Clarity':>12} "
        f"{'SRL Align.':>12} {'Action.':>12} {'Non-Manip.':>12} {'Alpha':>8}"
    )
    lines.append(header)
    lines.append("-" * len(header))

    for _, row in stats_df.iterrows():
        group = row["group"]
        alpha_val = alphas.get(group, {})
        mean_alpha = np.mean(list(alpha_val.values())) if alpha_val else 0.0

        line = (
            f"{group:<30} "
            f"{row['relevance_mean']:.2f}+/-{row['relevance_std']:.2f} "
            f"{row['clarity_mean']:.2f}+/-{row['clarity_std']:.2f} "
            f"{row['srl_alignment_mean']:.2f}+/-{row['srl_alignment_std']:.2f} "
            f"{row['actionability_mean']:.2f}+/-{row['actionability_std']:.2f} "
            f"{row['non_manipulativeness_mean']:.2f}+/-{row['non_manipulativeness_std']:.2f} "
            f"{mean_alpha:.3f}"
        )
        lines.append(line)

    return "\n".join(lines)
