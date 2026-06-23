"""
refresh_data.py
----------------
Downloads the latest OpenIPF dataset, extracts it, filters it down to Irish
lifters BEFORE anything touches pandas, drop duplicates and drop a few unused columns.

This is the only script that touches the large raw file. The dashboard
(app.py) only ever reads the small, already-clean data/filtered_data.csv.

Filter kept (same logic as download_and_filter_openipf.py):
    Federation == "IrishPF"
    OR (Country == "Ireland" AND Federation in ("EPF", "IPF"))

Why filter before pandas:
    Filtering with the csv module streams the file row-by-row and writes
    matches straight to a new, much smaller CSV. The only thing pandas
    ever sees is that small filtered file, so there's no risk of a million
    row monster being mishandled by read_csv.

Intended to run once every 24 hours via a scheduled task (see README).

Usage:
    python refresh_data.py
"""

import csv
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

# ---- Configuration ---------------------------------------------------------

ZIP_URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openipf-latest.zip"

BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "data"

RAW_CSV_NAME = "openipf_raw.csv"
FILTERED_CSV_NAME = "openipf_filtered.csv"

# This is the file app.py reads. Cleaned = filtered + deduped + columns dropped,
# matching the steps done manually in IrishPFStats.ipynb.
CLEANED_CSV_NAME = "filtered_data.csv"

ALLOWED_FEDERATIONS_WITH_COUNTRY_CHECK = ("EPF", "IPF")

# Same drop list as the "Dataset Evaluation" section of IrishPFStats.ipynb
COLUMNS_TO_DROP = ["Squat4Kg", "Bench4Kg", "Deadlift4Kg", "State", "Tested", 
                   "ParentFederation", "MeetCountry", "MeetState", "Sanctioned"]


# ---- Pipeline steps ---------------------------------------------------------

def download_zip(url: str, dest_path: Path) -> None:
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, dest_path)
    size_mb = dest_path.stat().st_size / (1024 * 1024)
    print(f"Downloaded {size_mb:.1f} MB -> {dest_path}")


def extract_csv(zip_path: Path, extract_to: Path) -> Path:
    with zipfile.ZipFile(zip_path, "r") as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise FileNotFoundError("No CSV file found inside the zip archive.")
        csv_name = csv_names[0]
        zf.extract(csv_name, path=extract_to)
        extracted_path = extract_to / csv_name
        print(f"Extracted '{csv_name}' -> {extracted_path}")
        return extracted_path


def move_csv_to_datasets(csv_path: Path, datasets_dir: Path, new_name: str) -> Path:
    datasets_dir.mkdir(parents=True, exist_ok=True)
    destination = datasets_dir / new_name
    shutil.move(str(csv_path), str(destination))
    print(f"Moved raw CSV to {destination}")
    return destination


def keep_row(row: dict) -> bool:
    federation = row.get("Federation", "")
    country = row.get("Country", "")
    if federation == "IrishPF":
        return True
    if country == "Ireland" and federation in ALLOWED_FEDERATIONS_WITH_COUNTRY_CHECK:
        return True
    return False


def filter_csv(source_path: Path, dest_path: Path) -> tuple[int, int]:
    kept = 0
    total = 0
    with source_path.open("r", encoding="utf-8", newline="") as infile, \
         dest_path.open("w", encoding="utf-8", newline="") as outfile:
        reader = csv.DictReader(infile)
        writer = csv.DictWriter(outfile, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            total += 1
            if keep_row(row):
                writer.writerow(row)
                kept += 1
    print(f"Filtered {total:,} source rows down to {kept:,} matching rows.")
    return total, kept


def clean_filtered_csv(filtered_path: Path, cleaned_path: Path) -> None:
    """
    Mirrors the cleanup cells in IrishPFStats.ipynb:
      - drop exact duplicate rows
      - drop a handful of columns the dashboard doesn't need
    This is the only step where pandas touches the data, and by this point
    it's already small (thousands of rows, not millions).
    """
    df = pd.read_csv(filtered_path)
    before = len(df)

    df.drop_duplicates(inplace=True, keep="first")
    df.drop(columns=COLUMNS_TO_DROP, inplace=True, errors="ignore")

    df.to_csv(cleaned_path, index=False)
    print(f"Cleaned: {before:,} -> {len(df):,} rows after de-duplication.")
    print(f"Dropped columns (if present): {COLUMNS_TO_DROP}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / "openipf-latest.zip"

        download_zip(ZIP_URL, zip_path)
        extracted_csv = extract_csv(zip_path, tmp_dir)
        raw_csv_path = move_csv_to_datasets(extracted_csv, DATASETS_DIR, RAW_CSV_NAME)

    filtered_path = DATASETS_DIR / FILTERED_CSV_NAME
    total, kept = filter_csv(raw_csv_path, filtered_path)

    cleaned_path = DATASETS_DIR / CLEANED_CSV_NAME
    clean_filtered_csv(filtered_path, cleaned_path)

    # Raw file is no longer needed once filtering is done — remove it so it
    # doesn't sit around taking up space until tomorrow's refresh.
    raw_csv_path.unlink(missing_ok=True)

    print("\nDone.")
    print(f"Filtered CSV (Federation/Country filter only): {filtered_path}  ({kept:,} rows)")
    print(f"Cleaned CSV (used by the dashboard):            {cleaned_path}")


if __name__ == "__main__":
    main()
