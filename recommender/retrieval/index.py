"""In-memory catalog index: products + inverted indexes + text search (TF-IDF and embeddings)."""

from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender.config import (EMBED_IDS_NPY, EMBED_MODEL, EMBED_VECTORS_NPY, PRODUCT_INGREDIENTS_PARQUET,
                                PRODUCTS_PARQUET)
from recommender.retrieval.embed_build import product_text

KEYWORD_MIN_SIM = 0.12    # TF-IDF cosine
SEMANTIC_MIN_SIM = 0.45   # MiniLM cosine


def parse_strength(s: str | None) -> tuple[float, str] | None:
    """'40 mg' -> (40.0, 'MG'); '2%' -> (2.0, '%'); None -> None."""
    if not s:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mcg|mg|gm|g|ml|%|iu)", s.lower())
    if not m:
        return None
    unit = {"gm": "G"}.get(m.group(2), m.group(2).upper())
    return float(m.group(1)), unit


def base_unit(unit: str) -> str:
    """'%W/V' -> '%', 'MG/5ML' -> 'MG', 'GM' -> 'G' (percentages first: '%W/V' is not a ratio)."""
    u = re.sub(r"^%(?:W/W|W/V|V/V)$", "%", unit.upper()).split("/")[0]
    return {"GM": "G"}.get(u, u)


def same_strength(a: tuple[float, str], value: float | None, unit: str | None) -> bool:
    if value is None or not unit:
        return False
    base = base_unit(unit)
    if base == "G" and a[1] == "MG":
        value, base = value * 1000, "MG"
    return abs(a[0] - value) < 1e-6 and base == a[1]


class CatalogIndex:
    def __init__(self) -> None:
        p = pd.read_parquet(PRODUCTS_PARQUET)
        for col in ("ingredients", "atc_codes"):
            p[col] = p[col].map(list)
        self.products = p
        self.pid_to_row = pd.Series(np.arange(len(p)), index=p["product_id"])

        self.ing_rows: dict[str, list[int]] = defaultdict(list)
        self.code_rows: dict[str, list[int]] = defaultdict(list)
        for row, (ings, codes) in enumerate(zip(p["ingredients"], p["atc_codes"])):
            for i in ings:
                self.ing_rows[i].append(row)
            for c in codes:
                self.code_rows[c].append(row)
        self.all_codes = sorted(self.code_rows)

        pi = pd.read_parquet(PRODUCT_INGREDIENTS_PARQUET,
                             columns=["product_id", "ingredient", "strength_value", "strength_unit"])
        pi = pi.dropna(subset=["strength_value"]).drop_duplicates(["product_id", "ingredient"])
        self.strength = {(pid, ing): (v, u) for pid, ing, v, u in
                         zip(pi["product_id"], pi["ingredient"], pi["strength_value"], pi["strength_unit"])}

        # text search over non-Rx products (same rows as the embedding index)
        self.text_rows = np.flatnonzero(~p["is_rx"].to_numpy())
        texts = product_text(p.iloc[self.text_rows]).str.lower()
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
        self.tfidf_matrix = self.tfidf.fit_transform(texts)
        self._emb = None
        self._emb_rows = None
        self._model = None

    # ---- structured lookups -----------------------------------------------------------
    def rows_with_ingredient(self, ingredient: str) -> list[int]:
        return self.ing_rows.get(ingredient, [])

    def rows_with_atc_prefix(self, prefixes: tuple[str, ...]) -> list[int]:
        rows: set[int] = set()
        for c in self.all_codes:
            if c.startswith(prefixes):
                rows.update(self.code_rows[c])
        return sorted(rows)

    # ---- text search --------------------------------------------------------------------
    def _load_embeddings(self) -> bool:
        if self._emb is None:
            if not EMBED_VECTORS_NPY.exists():
                return False
            self._emb = np.load(EMBED_VECTORS_NPY)
            ids = np.load(EMBED_IDS_NPY)
            self._emb_rows = self.pid_to_row.loc[ids].to_numpy()
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMBED_MODEL)
        return True

    def text_search(self, query: str, k: int = 60) -> list[tuple[int, float]]:
        """Hybrid keyword + semantic search; reciprocal-rank fusion. Returns [(row, score 0..1)]."""
        q = self.tfidf.transform([query.lower()])
        kw = (self.tfidf_matrix @ q.T).toarray().ravel()
        kw_top = np.argsort(-kw)[:k]
        # absolute quality floors, so weak matches don't get promoted by rank fusion
        ranked_lists = [[int(self.text_rows[i]) for i in kw_top if kw[i] >= KEYWORD_MIN_SIM]]
        if self._load_embeddings():
            qv = self._model.encode([query], normalize_embeddings=True)[0].astype("float32")
            sims = self._emb @ qv
            top = np.argsort(-sims)[:k]
            ranked_lists.append([int(self._emb_rows[i]) for i in top if sims[i] >= SEMANTIC_MIN_SIM])
        fused: dict[int, float] = defaultdict(float)
        for lst in ranked_lists:
            for rank, row in enumerate(lst):
                fused[row] += 1.0 / (60 + rank)
        if not fused:
            return []
        best = max(fused.values())
        return sorted(((r, s / best) for r, s in fused.items()), key=lambda x: -x[1])[:k]
