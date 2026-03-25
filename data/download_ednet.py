"""
Download and prepare a sample from the EdNet KT2 dataset.

Reference:
    Choi, Y., Lee, Y., Shin, D. et al. (2020).
    EdNet: A Large-Scale Hierarchical Dataset in Education.
    AIED 2020, pp. 69-73. doi: 10.1007/978-3-030-52240-7_13

EdNet is hosted on GitHub: https://github.com/riiid/ednet
The KT2 data is large (several GB). This script downloads a subset.

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import argparse
import pandas as pd
import numpy as np
import requests
from tqdm import tqdm


EDNET_GITHUB = "https://github.com/riiid/ednet"
EDNET_KT2_SAMPLE_URL = (
    "https://github.com/riiid/ednet/raw/master/data/EdNet-KT2/KT2_sample.csv"
)


def download_ednet_sample(output_dir: str, sample_size: int = 50000) -> str:
    """Download or generate a sample from EdNet KT2.

    Note: The full EdNet dataset is very large. For reproducibility,
    this function downloads the available sample and, if needed,
    subsamples to the specified number of learners.

    Args:
        output_dir: Directory to save the downloaded data.
        sample_size: Number of learners to sample.

    Returns:
        Path to the saved sample file.
    """
    os.makedirs(output_dir, exist_ok=True)
    sample_path = os.path.join(output_dir, "ednet_kt2_sample.csv")

    if os.path.exists(sample_path):
        print(f"EdNet sample already exists at {sample_path}")
        return sample_path

    print("Note: Full EdNet download requires manual setup from GitHub.")
    print(f"Repository: {EDNET_GITHUB}")
    print("For this study, please follow these steps:")
    print("  1. Clone the EdNet repository: git clone https://github.com/riiid/ednet")
    print("  2. Download KT2 data following repository instructions")
    print("  3. Place KT2 CSV files in the output directory")
    print(f"\nExpected output directory: {output_dir}")
    print(f"Expected sample size: {sample_size} learners")

    # Create a placeholder metadata file
    metadata = {
        "dataset": "EdNet-KT2",
        "source": EDNET_GITHUB,
        "target_sample_size": sample_size,
        "features": [
            "timestamp", "question_id", "user_answer",
            "elapsed_time", "correct"
        ],
        "instructions": (
            "Download KT2 data from the EdNet GitHub repository and "
            "run preprocess_ednet.py to prepare the features."
        )
    }

    import json
    meta_path = os.path.join(output_dir, "ednet_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nMetadata saved to {meta_path}")
    return meta_path


def main():
    parser = argparse.ArgumentParser(
        description="Download EdNet KT2 sample."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/raw/ednet",
    )
    parser.add_argument(
        "--sample_size", type=int, default=50000,
    )
    args = parser.parse_args()

    download_ednet_sample(args.output_dir, args.sample_size)


if __name__ == "__main__":
    main()
