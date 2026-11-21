"""
One-time data setup: copy the WHO ATC reference tables out of the hackathon "Datasets" zip.

    python -m recommender.catalog.setup_data path/to/Datasets-*.zip

Writes data/reference/who_atc_hierarchy.csv and data/reference/atc_index.csv. The product catalog itself
(Sample_Catalog.csv, 317,407 rows) goes in the repository root, or set CATALOG_CSV.
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

from recommender.config import REFERENCE_DIR

WANTED = {"WHO_ATC_Hierarchy.csv": "who_atc_hierarchy.csv", "atc_index_without_ddd.csv": "atc_index.csv"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("zip_path", type=Path)
    a = ap.parse_args()
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    found = set()
    with zipfile.ZipFile(a.zip_path) as z:
        for name in z.namelist():
            base = name.rsplit("/", 1)[-1]
            if base in WANTED:
                (REFERENCE_DIR / WANTED[base]).write_bytes(z.read(name))
                found.add(base)
                print(f"{name} -> {REFERENCE_DIR / WANTED[base]}")
    missing = set(WANTED) - found
    if missing:
        sys.exit(f"not found in the zip: {', '.join(sorted(missing))}")


if __name__ == "__main__":
    main()
