"""
End-to-end recommender:
  request -> extract (LLM + rules) -> merge with user context -> candidates -> safety gate
          -> score -> select 5-10 with diversity/price spread -> explained JSON
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict

import pandas as pd

from recommender.catalog.normalize import IngredientNormalizer
from recommender.intent.extract import IntentExtractor
from recommender.intent.merge import merge
from recommender.intent.schema import RecommendRequest
from recommender.ranking.rank import W_ADVICE, W_FORM, W_PATIENT, W_TIER, score, select
from recommender.retrieval.candidates import Candidate, CandidateGenerator
from recommender.retrieval.index import CatalogIndex
from recommender.safety.gate import apply_safety

MAX_CANDIDATES = 4000


def _breakdown(r: pd.Series) -> dict:
    """Weighted parts of the score (see ranking/rank.py), so every number is reviewable."""
    parts = {
        "relevance": round(W_TIER * float(r["tier"]), 3),        # exact salt 1.0 ... symptom 0.55
        "dosage_form": round(W_FORM * float(r["form_fit"]), 3),
        "patient_fit": round(W_PATIENT * float(r["patient_fit"]), 3),
        "advice_fit": round(W_ADVICE * float(r["advice_fit"]), 3),
    }
    parts["penalties"] = round(float(r["score"]) - sum(parts.values()), 3)
    return parts


class Recommender:
    def __init__(self) -> None:
        self.norm = IngredientNormalizer()
        self.index = CatalogIndex()
        self.index._load_embeddings()   # load the sentence-embedding model now, not on first query
        # the same model also powers colloquial symptom matching in extraction
        self.extractor = IntentExtractor(self.norm, encoder=self.index._model)
        self.generator = CandidateGenerator(self.index, self.norm)

    def _frame(self, cands: list[Candidate]) -> pd.DataFrame:
        if not cands:
            return pd.DataFrame()
        df = pd.DataFrame([vars(c) for c in cands])
        # one row per product: keep its strongest reason
        df = df.sort_values(["tier", "priority"], ascending=[False, True]).drop_duplicates("row")
        df = df.head(MAX_CANDIDATES)
        prods = self.index.products.iloc[df["row"].to_numpy()].reset_index(drop=True)
        return pd.concat([prods, df.reset_index(drop=True).drop(columns=["row"])], axis=1)

    def recommend(self, req: RecommendRequest) -> dict:
        t0 = time.perf_counter()
        it, meta = self.extractor.extract(req.user_query, req.doctor_response)
        profile = merge(req.context, it, self.norm)

        vegetarian = bool({"vegetarian", "vegan"} & set(profile.conditions))
        cands = self._frame(self.generator.generate(it, vegetarian=vegetarian))
        safe = apply_safety(cands, profile, self.norm) if not cands.empty else cands
        excluded = safe[safe["excluded"]] if not safe.empty else safe
        safe = safe[~safe["excluded"]] if not safe.empty else safe

        if len(safe) < req.top_k * 3:   # thin pool: add symptom-based self-care options
            more = self._frame(self.generator.fill(it))
            if not more.empty:
                seen = set(cands["product_id"]) if not cands.empty else set()
                more = more[~more["product_id"].isin(seen)]
                more = apply_safety(more, profile, self.norm)
                excluded = pd.concat([excluded, more[more["excluded"]]])
                safe = pd.concat([safe, more[~more["excluded"]]], ignore_index=True)

        picked = select(score(safe, it, profile), req.top_k) if not safe.empty else safe
        recs = [self._explain(r, it) for _, r in picked.iterrows()] if not picked.empty else []

        reasons = Counter(x for rs in excluded.get("exclude_reasons", []) for x in rs) if len(excluded) else Counter()
        return {
            "recommendations": recs,
            "advice_not_followed": self._blocked_advice(cands, safe, excluded),
            "patient_profile": profile.model_dump(exclude_defaults=True),
            "extracted_intent": it.model_dump(exclude_defaults=True),
            "audit": {
                "extraction": asdict(meta),
                "candidates_considered": int(len(safe) + len(excluded)),
                "excluded_by_safety": int(len(excluded)),
                "top_exclusion_reasons": dict(reasons.most_common(8)),
                "latency_ms": round((time.perf_counter() - t0) * 1000),
            },
        }

    @staticmethod
    def _blocked_advice(cands: pd.DataFrame, safe: pd.DataFrame, excluded: pd.DataFrame) -> list[dict]:
        """Doctor-named salts/classes where EVERY matching product was excluded for this patient.
        This must be shown to the user, not silently replaced by other products."""
        if cands.empty or excluded.empty:
            return []
        out = []
        safe_intents = set(safe["intent"]) if not safe.empty else set()
        for intent in dict.fromkeys(i for i in cands["intent"] if i.startswith(("med:", "class:"))):
            if intent in safe_intents:
                continue
            ex = excluded[excluded["intent"] == intent]
            if ex.empty:
                continue
            top = Counter(x for rs in ex["exclude_reasons"] for x in rs).most_common(1)[0][0]
            out.append({"advice": intent.split(":", 1)[1], "kind": "salt" if intent.startswith("med:") else "class",
                        "excluded_products": int(len(ex)), "reason": top,
                        "message": f"Conflict flagged for review: every product matching the advice "
                                   f"({intent.split(':', 1)[1]}) conflicts with this patient ({top}). It is held back "
                                   f"for the doctor to confirm; safe alternatives are shown meanwhile."})
        return out

    @staticmethod
    def _explain(r: pd.Series, it) -> dict:
        reasons = [r["match"]]
        if r["form_fit"] == 1.0 and (it.preferred_forms or any(m.form for m in it.advised_medicines)):
            reasons.append(f"Preferred dosage form: {r['form_group']}")
        reasons += list(r["fit_reasons"])
        reasons.append(f"{r['price_band'].capitalize()} option among matches (Rs {r['price']:g})")
        if r["is_rx"]:
            reasons.append("Prescription required to purchase")
        return {
            "product_id": int(r["product_id"]),
            "name": r["name"],
            "score": float(r["score"]),
            "score_breakdown": _breakdown(r),
            "price": float(r["price"]),
            "price_band": r["price_band"],
            "form": r["form_group"],
            "ingredients": list(r["ingredients"]),
            "requires_prescription": bool(r["is_rx"]),
            "is_substitute": bool(r["substitute"]),
            "matched_intent": r["intent"],
            "reasons": reasons,
            "warnings": list(r["warnings"]),
        }
