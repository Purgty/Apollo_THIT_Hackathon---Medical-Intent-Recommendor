"""Paths and constants for the recommender. Override any path via environment variable."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CATALOG_CSV = Path(os.getenv("CATALOG_CSV", ROOT / "Sample_Catalog.csv"))
REFERENCE_DIR = Path(os.getenv("REFERENCE_DIR", ROOT / "data" / "reference"))
BUILD_DIR = Path(os.getenv("BUILD_DIR", ROOT / "data" / "build"))

ATC_HIERARCHY_CSV = REFERENCE_DIR / "who_atc_hierarchy.csv"
ATC_INDEX_CSV = REFERENCE_DIR / "atc_index.csv"

PRODUCTS_PARQUET = BUILD_DIR / "products.parquet"
PRODUCT_INGREDIENTS_PARQUET = BUILD_DIR / "product_ingredients.parquet"
INGREDIENTS_PARQUET = BUILD_DIR / "ingredients.parquet"
BRANDS_PARQUET = BUILD_DIR / "brands.parquet"
UNMAPPED_REPORT_CSV = BUILD_DIR / "unmapped_ingredients.csv"

EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
EMBED_VECTORS_NPY = BUILD_DIR / "embed_vectors.npy"
EMBED_IDS_NPY = BUILD_DIR / "embed_product_ids.npy"
