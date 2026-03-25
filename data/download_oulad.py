"""
Download and extract the Open University Learning Analytics Dataset (OULAD).

Reference:
    Kuzilek, J., Hlosta, M., and Zdrahal, Z. (2017).
    Open University Learning Analytics dataset. Scientific Data, 4, 170171.
    https://doi.org/10.1038/sdata.2017.171

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import os
import zipfile
import argparse
import requests
from tqdm import tqdm


OULAD_URL = "https://analyse.kmi.open.ac.uk/open_dataset/download"
EXPECTED_FILES = [
    "studentInfo.csv",
    "studentRegistration.csv",
    "studentAssessment.csv",
    "assessments.csv",
    "courses.csv",
    "studentVle.csv",
    "vle.csv",
]


def download_file(url: str, dest_path: str, chunk_size: int = 8192) -> None:
    """Download a file from a URL with progress indication."""
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))
    with open(dest_path, "wb") as f:
        with tqdm(total=total_size, unit="B", unit_scale=True,
                  desc="Downloading OULAD") as pbar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                pbar.update(len(chunk))


def extract_zip(zip_path: str, extract_dir: str) -> None:
    """Extract a ZIP archive to the specified directory."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    print(f"Extracted to {extract_dir}")


def verify_oulad(data_dir: str) -> bool:
    """Verify that all expected OULAD CSV files are present."""
    missing = []
    for fname in EXPECTED_FILES:
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            missing.append(fname)
    if missing:
        print(f"Missing files: {missing}")
        return False
    print("All OULAD files verified successfully.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Download and extract the OULAD dataset."
    )
    parser.add_argument(
        "--output_dir", type=str, default="data/raw/oulad",
        help="Directory to store downloaded and extracted files."
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    zip_path = os.path.join(args.output_dir, "oulad.zip")

    if not os.path.isfile(zip_path):
        print(f"Downloading OULAD from {OULAD_URL}...")
        download_file(OULAD_URL, zip_path)
    else:
        print(f"ZIP file already exists at {zip_path}, skipping download.")

    if not verify_oulad(args.output_dir):
        print("Extracting ZIP archive...")
        extract_zip(zip_path, args.output_dir)
        # Check if files are in a subdirectory
        for root, dirs, files in os.walk(args.output_dir):
            for f in files:
                if f in EXPECTED_FILES and root != args.output_dir:
                    src = os.path.join(root, f)
                    dst = os.path.join(args.output_dir, f)
                    os.rename(src, dst)

    verify_oulad(args.output_dir)
    print("OULAD dataset ready.")


if __name__ == "__main__":
    main()
