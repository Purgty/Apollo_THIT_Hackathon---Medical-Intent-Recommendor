"""
Build the semantic (sentence-embedding) index for the text-search channel.

    python -m recommender.retrieval.embed_build

Only non-Rx products are embedded (supplements, skin, hair, personal care, OTC): that's where
free-text needs like "anti-dandruff shampoo" or "biotin for hair fall" must be matched by
meaning. Rx medicines are found structurally (salt / ATC class), not by text similarity.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from recommender.config import EMBED_IDS_NPY, EMBED_MODEL, EMBED_VECTORS_NPY, PRODUCTS_PARQUET


def product_text(df: pd.DataFrame) -> pd.Series:
    """Compact, clean text per product: what it is + what it's for."""
    parts = [df["name"], df["product_type"], df["category_l2"], df["category_l3"], df["key_ingredient"],
             df["benefits"].str.slice(0, 300)]
    return pd.Series([" | ".join(p for p in row if p) for row in zip(*parts)], index=df.index)


def build() -> None:
    from sentence_transformers import SentenceTransformer

    t0 = time.perf_counter()
    p = pd.read_parquet(PRODUCTS_PARQUET)
    p = p[~p["is_rx"]].reset_index(drop=True)
    texts = product_text(p).tolist()
    print(f"embedding {len(texts):,} non-Rx products with {EMBED_MODEL} ...", flush=True)
    model = SentenceTransformer(EMBED_MODEL)
    vecs = model.encode(texts, batch_size=128, show_progress_bar=True, convert_to_numpy=True,
                        normalize_embeddings=True).astype("float32")
    np.save(EMBED_VECTORS_NPY, vecs)
    np.save(EMBED_IDS_NPY, p["product_id"].to_numpy())
    print(f"saved {vecs.shape} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    build()
