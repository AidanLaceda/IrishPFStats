"""
Downloads the latest OpenIPF dataset, extracts it, moves the raw CSV into
the local 'datasets' folder, and pre-filters it down to only the rows we
care about BEFORE anything touches pandas.

Filter kept:
    Federation == "IrishPF"
    OR (Country == "Ireland" AND Federation in ("EPF", "IPF"))

Why filter before pandas:
    Filtering with the csv module streams the file row-by-row and writes
    matches straight to a new, much smaller CSV. The only thing pandas
    ever sees is that small filtered file, so there's no risk of a million
    row monster being mishandled by read_csv.

Usage:
    python download_and_filter_openipf.py
"""

import csv
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# ---- Configuration --------------------------------------------------------

ZIP_URL = "https://openpowerlifting.gitlab.io/opl-csv/files/openipf-latest.zip"

# 'datasets' folder is created next to this script, regardless of which
# directory you run the script from. Move this file into your project root
# (e.g. IrishPFStats/) if it isn't already there.
BASE_DIR = Path(__file__).resolve().parent
DATASETS_DIR = BASE_DIR / "datasets"

RAW_CSV_NAME = "openipf_raw.csv"
FILTERED_CSV_NAME = "openipf_filtered.csv"

ALLOWED_FEDERATIONS_WITH_COUNTRY_CHECK = ("EPF", "IPF")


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


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        zip_path = tmp_dir / "openipf-latest.zip"

        download_zip(ZIP_URL, zip_path)
        extracted_csv = extract_csv(zip_path, tmp_dir)
        raw_csv_path = move_csv_to_datasets(extracted_csv, DATASETS_DIR, RAW_CSV_NAME)

    filtered_path = DATASETS_DIR / FILTERED_CSV_NAME
    total, kept = filter_csv(raw_csv_path, filtered_path)

    print("\nDone.")
    print(f"Raw CSV:      {raw_csv_path}  ({total:,} rows)")
    print(f"Filtered CSV: {filtered_path}  ({kept:,} rows)")
    print("\nLoad the filtered file into pandas with:")
    print(f'    df = pd.read_csv(r"{filtered_path}")')


if __name__ == "__main__":
    main()
